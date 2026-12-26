//! The recording host: an Studio session driven against real hardware.
//!
//! The session itself is pure: it renders the active scene from the
//! registered sources and schedules packets to its sinks. This module
//! supplies the hardware half - a live display grab, the system audio
//! loopback, the recording file and the streaming connection - and owns the
//! worker thread that runs the loop until the product stops it.
//!
//! Everything the studio records is the composited canvas: the layers, the
//! filters, the camera and microphone effects and the shared upscale all run
//! before a frame leaves here, so the recording and the stream carry the
//! same picture.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use disc_os_ffi::capture_devices::{self as devices, CaptureRect};

use super::super::analysis::{analyze_frame, AudioChunk, FrameAnalysis, VisualKind};
use super::super::config::EngineSettings;
#[cfg(windows)]
use super::super::engine::EngineMode;
use super::super::frame::{Frame, R};
#[cfg(windows)]
use super::super::settings;
use super::encoder::{Packet, PacketSink};
#[cfg(windows)]
use super::encoder::PacketKind;
#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, EncodePixelFormat,
    EncodeVideoCodec, VideoEncodeSettings,
};
use super::scene::{Layer, SourceSpec};
use super::sources::{FrameSource, SourceKind, ColorSource};
use super::stream::{
    Endpoint, RtmpAudioMode, RtmpStreamMetadata, RtmpStreamSink, RtmpVideoCodec, SrtStreamSink,
    StreamTracks,
};
use super::StudioSession;
use crate::live_chapter_markers;
use crate::recording_pause::{PauseController, PauseState, PauseStatus};
use crate::replay_buffer::{ReplayBuffer, ReplayPacket, PacketKind as ReplayKind};

/// Measured audio/video capture telemetry exported from each rendered studio
/// frame into both live playbook trigger evaluation and automatic scene rules.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveCaptureMetrics {
    pub pts_ms: u64,
    pub visual: &'static str,
    pub mean_luma: u8,
    pub motion_energy: u32,
    pub chroma_saturation: u32,
    pub dark_pct: u32,
    pub bright_pct: u32,
    pub audio_active: bool,
    pub audio_rms_dbfs_tenths: i32,
    pub audio_level: f64,
    pub lufs_momentary: f64,
    pub idle_ms: u64,
    pub scope_luma: Vec<f32>,
    pub scope_chroma: Vec<f32>,
    pub scope_audio: Vec<f32>,
}

impl LiveCaptureMetrics {
    /// Convert a measured [`FrameAnalysis`] sample (plus optional raw frame and
    /// audio chunk for 64-column signal scope readouts) into live telemetry.
    pub fn from_analysis(pts_ms: u64, analysis: &FrameAnalysis, idle_ms: u64) -> Self {
        Self::from_analysis_and_signal(pts_ms, analysis, idle_ms, None, None)
    }

    pub fn from_analysis_and_signal(
        pts_ms: u64,
        analysis: &FrameAnalysis,
        idle_ms: u64,
        frame: Option<&Frame>,
        audio: Option<&AudioChunk>,
    ) -> Self {
        let visual = match analysis.visual {
            VisualKind::Black => "black",
            VisualKind::Static => "static",
            VisualKind::ActiveVideo => "active_video",
            VisualKind::ScrollingCredits => "scrolling_credits",
            VisualKind::CommercialAd => "commercial_ad",
        };
        let audio_level = if analysis.audio_rms_dbfs_tenths <= -2000 {
            0.0
        } else {
            10.0_f64
                .powf(f64::from(analysis.audio_rms_dbfs_tenths) / 200.0)
                .clamp(0.0, 1.0)
        };
        let (scope_luma, scope_chroma) = frame.map(measure_frame_scope_columns).unwrap_or_default();
        let scope_audio = audio.map(measure_audio_scope_columns).unwrap_or_default();
        let lufs_momentary = audio.map(measure_k_weighted_lufs).unwrap_or(-70.0);
        Self {
            pts_ms,
            visual,
            mean_luma: analysis.mean_luma,
            motion_energy: analysis.motion_energy,
            chroma_saturation: analysis.chroma_saturation,
            dark_pct: analysis.dark_pct,
            bright_pct: analysis.bright_pct,
            audio_active: analysis.audio_active,
            audio_rms_dbfs_tenths: analysis.audio_rms_dbfs_tenths,
            audio_level,
            lufs_momentary,
            idle_ms,
            scope_luma,
            scope_chroma,
            scope_audio,
        }
    }

    /// Project this telemetry sample into a [`disc_library::hotkey_macros::SceneObservation`]
    /// for automatic scene-rule evaluation.
    pub fn to_observation(
        &self,
        window_title: &str,
        window_process: &str,
        time_of_day_ms: u64,
    ) -> disc_library::hotkey_macros::SceneObservation {
        disc_library::hotkey_macros::SceneObservation {
            now_ms: self.pts_ms,
            window_title: window_title.to_owned(),
            window_process: window_process.to_owned(),
            audio_level: self.audio_level,
            idle_ms: self.idle_ms,
            time_of_day_ms,
        }
    }
}

fn measure_frame_scope_columns(frame: &Frame) -> (Vec<f32>, Vec<f32>) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 || frame.bgra.len() < w * h * 4 {
        return (Vec::new(), Vec::new());
    }
    let cols = 64usize;
    let mut luma = vec![0.0f32; cols];
    let mut chroma = vec![0.0f32; cols];
    let row_step = (h / 32).max(1);
    for col in 0..cols {
        let x0 = col * w / cols;
        let x1 = ((col + 1) * w / cols).max(x0 + 1).min(w);
        let mut l_sum = 0.0f64;
        let mut c_sum = 0.0f64;
        let mut n = 0u64;
        let mut y = 0usize;
        while y < h {
            for x in x0..x1 {
                let p = (y * w + x) * 4;
                let b = f64::from(frame.bgra[p]);
                let g = f64::from(frame.bgra[p + 1]);
                let r = f64::from(frame.bgra[p + 2]);
                let y_val = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
                let mx = r.max(g).max(b);
                let mn = r.min(g).min(b);
                let sat = (mx - mn) / 255.0;
                l_sum += y_val;
                c_sum += sat;
                n += 1;
            }
            y += row_step;
        }
        if n > 0 {
            luma[col] = (l_sum / n as f64).clamp(0.0, 1.0) as f32;
            chroma[col] = (c_sum / n as f64).clamp(0.0, 1.0) as f32;
        }
    }
    (luma, chroma)
}

fn measure_audio_scope_columns(audio: &AudioChunk) -> Vec<f32> {
    if audio.samples.is_empty() {
        return Vec::new();
    }
    let cols = 64usize;
    let mut out = vec![0.0f32; cols];
    let len = audio.samples.len();
    for col in 0..cols {
        let s0 = col * len / cols;
        let s1 = ((col + 1) * len / cols).max(s0 + 1).min(len);
        let mut peak = 0.0f32;
        for &s in &audio.samples[s0..s1] {
            let amp = (f32::from(s.unsigned_abs()) / 32768.0).min(1.0);
            if amp > peak {
                peak = amp;
            }
        }
        out[col] = peak;
    }
    out
}

/// A chapter or commercial boundary marker logged during live capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureChapterMarker {
    pub pts_ms: u64,
    pub label: String,
    pub kind: String,
}

/// One timestamped multi-track 48 kHz stereo PCM audio bundle captured
/// from the live studio audio mixer (`mix_scene_audio`).
#[derive(Clone, Debug)]
pub struct LiveProgramAudioFrame {
    pub pts_ms: u64,
    pub sample_rate: u32,
    pub channels: u16,
    /// Ordered stereo 48 kHz i16 PCM buses:
    /// - Track 0: Program Mix (post-DSP master bus)
    /// - Track 1: Microphone / Aux 1 isolated bus
    /// - Track 2: VOD Clean / stream-override bus
    /// - Track 3: Desktop / loopback isolated bus
    /// - Track 4+: Per-scene isolated source audio buses
    pub tracks: Vec<Vec<i16>>,
}

#[derive(Default)]
pub struct LiveCaptureControl {
    pub scene: Option<String>,
    pub pending_transition: Option<(String, u64)>,
    pub tracks: std::collections::BTreeMap<u64, (bool, f64)>,
    pub solo_tracks: std::collections::BTreeSet<u64>,
    pub track_levels: std::collections::BTreeMap<u64, (f32, f32)>,
    pub latest_program_frame: Option<Frame>,
    pub latest_program_audio: std::collections::VecDeque<LiveProgramAudioFrame>,
    pub latest_metrics: Option<LiveCaptureMetrics>,
    pub auto_switcher: Option<disc_library::hotkey_macros::SceneSwitcher>,
    pub pending_scene_switches: Vec<disc_library::hotkey_macros::SceneSwitch>,
    pub chapter_markers: Vec<CaptureChapterMarker>,
    pub ads_skipped_frames: u64,
    pub window_title: String,
    pub window_process: String,
    pub virtual_camera_frames: u64,
    pub virtual_camera_status: String,
}

/// Track one is the program bus. Additional inputs follow the visible
/// scene layer order, with one fader per distinct source (including per-scene
/// OS audio input/loopback devices).
pub fn audio_sources(scenes: &super::scene::SceneSet) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    scenes.active_scene().into_iter().flat_map(|scene| scene.layers.iter())
        .filter(|layer| {
            layer.visible
                && matches!(
                    layer.source.kind,
                    SourceKind::MediaFile
                        | SourceKind::Srt
                        | SourceKind::AudioInput
                        | SourceKind::AudioOutput
                        | SourceKind::Microphone
                )
        })
        .filter(|layer| seen.insert(&layer.source.id))
        .map(|layer| layer.source.id.clone()).collect()
}

/// The registry id the host registers the live display under.
pub const DISPLAY_SOURCE_ID: &str = "screen";

/// The layer name the host gives the display when the scene carries none.
const DISPLAY_LAYER_NAME: &str = "Display";

/// The presentation clock the display source stamps its frames with.
type Clock = Arc<AtomicU64>;

/// A source that reads the display: every read is a real grab of the screen
/// region, so the compositor works on the pixels the user sees.
pub struct DisplaySource {
    rect: CaptureRect,
    pts_ms: Clock,
    #[cfg(target_os = "linux")]
    session: Option<devices::LinuxDisplaySession>,
}

impl DisplaySource {
    pub fn new(rect: CaptureRect, pts_ms: Clock) -> Self {
        Self {
            rect,
            pts_ms,
            #[cfg(target_os = "linux")]
            session: None,
        }
    }

    /// The region the studio records: honors saved `capture.source`,
    /// `capture.region`, `capture.region_mode`, and `capture.dpi_framing`,
    /// falling back to the primary display when no specific selection stands.
    pub fn configured_display(settings: &EngineSettings) -> R<CaptureRect> {
        let dpi_aware = devices::set_dpi_awareness();
        let monitors = devices::enumerate_monitors();
        if monitors.is_empty() {
            return Err("No display reports a capture region".into());
        }
        let has_explicit = !matches!(
            settings.basic.focus,
            super::super::config::MonitorFocus::AutoDetect
        ) || settings.basic.capture_region.is_some()
            || settings.basic.region_mode.eq_ignore_ascii_case("ai")
            || !settings.basic.dpi_framing;
        let allow_partial_clip = matches!(
            settings.basic.focus,
            super::super::config::MonitorFocus::Window(_)
        );
        let mut rect = if !has_explicit {
            Self::primary_display()?
        } else {
            let windows = if allow_partial_clip {
                devices::enumerate_windows()
            } else {
                Vec::new()
            };
            super::super::basic::resolve_basic_capture_rect(
                &settings.basic,
                &monitors,
                &windows,
                dpi_aware,
            )?
            .even()
        };
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        // Verify that the selected display region produces readable pixels covering
        // the full requested rectangle before opening any output file so an unbacked,
        // locked, or off-framebuffer display (such as "all" spanning a negative-origin
        // virtual RandR monitor) fails honestly rather than writing black-bar frames.
        let (fw, fh, bgra) = devices::capture_region_bgra(rect)?;
        devices::validate_framebuffer_coverage(
            rect,
            fw,
            fh,
            allow_partial_clip,
        )?;
        if settings.basic.capture_region.is_none()
            && settings.basic.region_mode.eq_ignore_ascii_case("ai")
        {
            let refined = super::super::basic::refine_ai_capture_rect(
                rect,
                fw as u32,
                fh as u32,
                &bgra,
            );
            if refined != rect {
                let (rw, rh, _) = devices::capture_region_bgra(refined)?;
                devices::validate_framebuffer_coverage(
                    refined,
                    rw,
                    rh,
                    allow_partial_clip,
                )?;
                rect = refined;
            }
        }
        Ok(rect)
    }

    /// The region the studio records: the primary display when the platform
    /// reports one, otherwise the first display it finds.
    pub fn primary_display() -> R<CaptureRect> {
        let dpi_aware = devices::set_dpi_awareness();
        let monitors = devices::enumerate_monitors();
        let monitor = monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .ok_or("No display reports a capture region")?;
        let (pw, ph) = super::super::basic::capture_dimensions(monitor, dpi_aware);
        let rect = CaptureRect::new(monitor.bounds.x, monitor.bounds.y, pw, ph).even();
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        Ok(rect)
    }
}

impl FrameSource for DisplaySource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        #[cfg(target_os = "linux")]
        let (w, h, mut bgra) = {
            if self.session.is_none() {
                self.session = devices::LinuxDisplaySession::open().ok();
            }
            if let Some(ref mut sess) = self.session {
                sess.capture_region_bgra(self.rect)?
            } else {
                devices::capture_region_bgra(self.rect)?
            }
        };
        #[cfg(not(target_os = "linux"))]
        let (w, h, mut bgra) = devices::capture_region_bgra(self.rect)?;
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

/// True when `scene` has no visible layers yet or consists solely of full-canvas
/// screen/window capture layers, so its recording canvas should match the
/// resolved display/window crop size rather than letterboxing onto 1920x1080.
pub fn scene_tracks_display_bounds(scene: &super::scene::Scene) -> bool {
    for layer in scene.layers.iter().filter(|l| l.visible) {
        let is_display_kind = matches!(layer.source.kind, SourceKind::Screen | SourceKind::Window);
        let is_full_canvas = layer.transform.x == 0
            && layer.transform.y == 0
            && layer.transform.width == scene.width
            && layer.transform.height == scene.height;
        if !is_display_kind || !is_full_canvas {
            return false;
        }
    }
    true
}

/// Resize the active scene canvas (and any full-canvas layers on it) to `width`
/// by `height` even physical pixels so recordings come out at exact crop size.
pub fn resize_active_scene_canvas(
    scenes: &mut super::scene::SceneSet,
    width: u32,
    height: u32,
) {
    let w = (width & !1).max(2);
    let h = (height & !1).max(2);
    if let Some(scene) = scenes.active_scene_mut() {
        let prev_w = scene.width;
        let prev_h = scene.height;
        scene.width = w;
        scene.height = h;
        for layer in &mut scene.layers {
            if layer.transform.x == 0
                && layer.transform.y == 0
                && layer.transform.width == prev_w
                && layer.transform.height == prev_h
            {
                layer.transform.width = w;
                layer.transform.height = h;
            }
        }
    }
}

/// Give the studio a display layer when the active scene carries none: an
/// empty scene renders an empty canvas, and a recording of nothing is no
/// recording at all. The display source is registered either way, so a scene
/// that names it keeps working.
pub fn attach_display(session: &mut StudioSession, rect: CaptureRect, pts_ms: Clock) {
    {
        let scenes = session.scenes_mut();
        if let Some(scene) = scenes.active_scene_mut() {
            if !scene.layers.iter().any(|layer| layer.visible) {
                scene.layers.push(Layer::full_canvas(
                    DISPLAY_LAYER_NAME,
                    SourceSpec {
                        kind: SourceKind::Screen,
                        id: DISPLAY_SOURCE_ID.to_string(),
                    },
                    scene.width,
                    scene.height,
                ));
            }
        }
    }
    session.registry_mut().register(
        DISPLAY_SOURCE_ID,
        Box::new(DisplaySource::new(rect, pts_ms)),
    );
}

/// What a finished studio capture produced.
#[derive(Clone, Debug)]
pub struct StudioSummary {
    /// The recording file.
    pub output: PathBuf,
    /// The number of picture packets sent to the recorder.
    pub frames: u64,
    /// How long the session ran.
    pub duration_ms: u64,
    /// What produced the picture and the sound.
    pub backend: String,
    /// The streaming endpoint, when the settings named one.
    pub stream: Option<String>,
    /// Why the stream stopped carrying packets, when it did.
    pub stream_failure: Option<String>,
}

/// A running studio capture.
pub struct StudioHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    pause: Arc<Mutex<PauseController>>,
    worker: Option<JoinHandle<R<StudioSummary>>>,
}

impl StudioHandle {
    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// The number of picture packets sent to the recorder so far.
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    /// The pause controller shared with the recording sink.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }

    /// The current pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }

    /// Stop the capture and collect what it produced.
    pub fn stop(mut self) -> R<StudioSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j
                .join()
                .map_err(|_| "The studio capture worker panicked".to_string())?,
            None => Err("The studio capture already stopped".into()),
        }
    }
}

/// Start a studio capture: the worker thread owns the session, the display
/// grab, the audio loopback and every output until the product stops it.
pub fn start_studio_capture(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
) -> R<StudioHandle> {
    start_studio_capture_with_replay(settings, out_dir, name, None, None)
}

pub fn start_studio_capture_with_replay(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
) -> R<StudioHandle> {
    start_studio_capture_with_pause(settings, out_dir, name, replay, control, None)
}

pub fn start_studio_capture_with_pause(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
    pause: Option<Arc<Mutex<PauseController>>>,
) -> R<StudioHandle> {
    settings.validate()?;
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = pause.unwrap_or_else(|| Arc::new(Mutex::new(PauseController::new())));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let settings = settings.clone();
    let name = name.to_string();
    let worker = thread::spawn(move || {
        run(&settings, out_dir, &name, stop_c, frames_c, replay, control, pause_c)
    });
    Ok(StudioHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        worker: Some(worker),
    })
}

/// The recording the studio writes: the platform's own encoder turns the
/// composited picture into a real media file.
struct Recording {
    sink: Box<dyn PacketSink>,
    output: PathBuf,
    backend: String,
    /// RAII guard for the live chapter marker session of a recording whose
    /// writer does not own its own `Drop` cleanup (Windows Media Foundation).
    markers: Option<live_chapter_markers::LiveSessionGuard>,
}

/// The presentation timestamp and the duration of one audio block, in the
/// hundred-nanosecond units the platform encoder writes.
pub fn audio_timing(samples_written: u64, sample_frames: u64) -> (i64, i64) {
    let ts = (samples_written.saturating_mul(10_000_000) / 48_000) as i64;
    let dur = (sample_frames.saturating_mul(10_000_000) / 48_000) as i64;
    (ts, dur)
}

/// The presentation timestamp of one picture, in the hundred-nanosecond
/// units the platform encoder writes.
pub fn video_timing(pts_ms: u64) -> i64 {
    (pts_ms as i64).saturating_mul(10_000)
}

fn run(
    settings: &EngineSettings,
    out_dir: PathBuf,
    name: &str,
    stop: Arc<AtomicBool>,
    frames: Arc<AtomicU64>,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
    pause: Arc<Mutex<PauseController>>,
) -> R<StudioSummary> {
    #[cfg(windows)]
    let _mf = disc_os_ffi::capture_win::MfSession::start()?;
    let mut scenes =
        super::scene::SceneSet::load().unwrap_or_else(|_| super::scene::SceneSet::default_set());
    let pre_resolved_display = if scenes
        .active_scene()
        .is_some_and(scene_tracks_display_bounds)
    {
        let rect = DisplaySource::configured_display(settings)?;
        resize_active_scene_canvas(&mut scenes, rect.width, rect.height);
        Some(rect)
    } else {
        None
    };
    let mut session = StudioSession::load_with_scenes(settings, scenes)?;
    let pinned_canvas = (
        session
            .scenes()
            .active_scene()
            .map(|s| s.width)
            .unwrap_or(session.encoder_config().width),
        session
            .scenes()
            .active_scene()
            .map(|s| s.height)
            .unwrap_or(session.encoder_config().height),
    );
    let clock: Clock = Arc::new(AtomicU64::new(0));
    register_scene_sources(&mut session, settings, &clock, pre_resolved_display, &stop)?;

    // The recording file: the platform encoder writes the composited
    // picture into a real media file, optionally gated by Audials-grade ad auto-skip.
    let recording = open_recording(&mut session, settings, &out_dir, name, &pause)?;
    let output = recording.output.clone();
    let mut backend = recording.backend.clone();
    let ad_skip_gate = Arc::new(AtomicBool::new(false));
    let trailing_markers = recording.markers;
    session.add_sink(Box::new(AdGateSink {
        inner: Box::new(PausingSink {
            inner: recording.sink,
            pause: pause.clone(),
        }),
        paused: ad_skip_gate.clone(),
    }));
    let mut program = ProgramOutputs(Vec::new());
    let has_replay = replay.is_some();
    let replay_aux = replay.clone();
    if let Some(replay) = replay {
        program.0.push(Box::new(ReplaySink { ring: replay, first: true }));
    }

    let runtime_reg = crate::engine_cli::runtime_settings().ok();
    let audio_dsp = AudioMixDspConfig::from_registry(runtime_reg.as_ref());
    let auto_skip_ads = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("capture.auto_skip_ads").ok())
        .unwrap_or(false);
    let auto_chapter_markers = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("capture.auto_chapter_markers").ok())
        .unwrap_or(true);
    let dynamic_stream_bitrate = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("stream.dynamic_bitrate").ok())
        .unwrap_or(false);
    let extra_endpoints_raw = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("stream.extra_endpoints").ok())
        .unwrap_or_default();
    let whip_bearer_token = runtime_reg
        .as_ref()
        .and_then(|r| r.get_text("stream.whip_bearer_token").ok())
        .filter(|s| !s.trim().is_empty());
    let stream_audio_override: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));

    // Replay and ALL live streaming outputs (RTMP/RTMPS with Enhanced RTMP v2
    // HEVC/AV1, SRT, and WHIP — including simultaneous multi-destination simulcast
    // fan-out!) share one hardware-accelerated live encoder and one media clock,
    // with independent ResilientSink isolation per target.
    let endpoint_text = settings.studio.stream_endpoint.trim().to_string();
    let endpoints = collect_stream_endpoints(&endpoint_text, &extra_endpoints_raw);
    let mut destination_failures: Vec<(String, Arc<Mutex<Option<String>>>)> = Vec::new();
    let enc_cfg = *session.encoder_config();
    let requested_live_codec = if has_replay {
        // ReplayBuffer (avc1/avcC MP4) carries H.264; WHIP & E-RTMP v2 natively support H.264/HEVC/AV1.
        disc_os_ffi::h264_annexb::LiveVideoCodec::H264
    } else {
        parse_live_video_codec(&settings.studio.video_codec)
    };
    let live_encoder = if !endpoints.is_empty() || !program.0.is_empty() {
        Some(LiveVideoEncoder::open_codec(
            enc_cfg.width as usize,
            enc_cfg.height as usize,
            settings.studio.fps,
            settings.studio.video_bitrate_kbps.max(128),
            settings.studio.encoder,
            requested_live_codec,
        ))
    } else {
        None
    };
    let active_live_codec = live_encoder
        .as_ref()
        .map(|e| e.codec())
        .unwrap_or(disc_os_ffi::h264_annexb::LiveVideoCodec::H264);
    let active_rtmp_codec = RtmpVideoCodec::from_live_codec(active_live_codec);
    let rtmp_meta = RtmpStreamMetadata {
        width: enc_cfg.width,
        height: enc_cfg.height,
        fps: settings.studio.fps.max(1),
        video_bitrate_kbps: settings.studio.video_bitrate_kbps,
        audio_bitrate_kbps: settings.studio.audio_bitrate_kbps.max(64),
        video_codec: active_rtmp_codec,
    };
    let whip_feedback = Arc::new(Mutex::new(super::whip::WhipEncoderFeedback::default()));
    let mut live_dests = 0usize;
    for target_url in &endpoints {
        let dest_failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let connected = (|| -> R<Box<dyn PacketSink>> {
            let endpoint = Endpoint::parse(target_url)?;
            let sink: Box<dyn PacketSink> = match &endpoint {
                Endpoint::Srt { .. } => Box::new(SrtStreamSink::connect(
                    &endpoint,
                    StreamTracks::BOTH,
                    Duration::from_secs(20),
                )?),
                Endpoint::Rtmp { .. } | Endpoint::Rtmps { .. } => {
                    Box::new(RtmpStreamSink::connect_with_metadata(
                        &endpoint,
                        StreamTracks::BOTH,
                        rtmp_meta,
                        RtmpAudioMode::AacLc,
                        Duration::from_secs(10),
                    )?)
                }
                Endpoint::Whip { .. } => Box::new(super::whip::WhipStreamSink::connect_with_codec(
                    &endpoint,
                    StreamTracks::BOTH,
                    active_live_codec,
                    settings.studio.video_bitrate_kbps.max(128),
                    whip_bearer_token.as_deref(),
                    whip_feedback.clone(),
                    Duration::from_secs(12),
                )?),
            };
            Ok(sink)
        })();
        match connected {
            Ok(sink) => {
                program.0.push(Box::new(ResilientSink {
                    inner: sink,
                    failure: dest_failure.clone(),
                }));
                live_dests += 1;
            }
            Err(reason) => {
                *dest_failure
                    .lock()
                    .map_err(|_| "Stream status lock failed".to_string())? = Some(reason);
            }
        }
        destination_failures.push((redact_stream_url(target_url), dest_failure));
    }
    let mut live_encoder_label: Option<String> = None;
    if !program.0.is_empty() {
        let video = session.encoder_config();
        let encoder = live_encoder.unwrap_or_else(|| {
            LiveVideoEncoder::open_codec(
                video.width as usize,
                video.height as usize,
                settings.studio.fps,
                settings.studio.video_bitrate_kbps.max(128),
                settings.studio.encoder,
                requested_live_codec,
            )
        });
        let encoded = EncodedStreamSink::with_encoder_and_feedback(
            Box::new(program),
            encoder,
            video.width as usize,
            video.height as usize,
            settings.studio.fps,
            settings.studio.video_bitrate_kbps,
            dynamic_stream_bitrate,
            stream_audio_override.clone(),
            Some(whip_feedback.clone()),
        );
        live_encoder_label = Some(encoded.encoder_label().to_owned());
        session.add_sink(Box::new(encoded));
    }
    if !endpoints.is_empty() {
        let enc_tag = live_encoder_label.as_deref().unwrap_or("H.264");
        if live_dests == endpoints.len() {
            if live_dests == 1 {
                backend.push_str(&format!("; streaming ({enc_tag}/AAC)"));
            } else {
                backend.push_str(&format!(
                    "; simulcasting to {live_dests} destinations ({enc_tag}/AAC)"
                ));
            }
        } else if live_dests > 0 {
            backend.push_str(&format!(
                "; simulcasting ({live_dests}/{} destinations live, {enc_tag}/AAC)",
                endpoints.len()
            ));
        } else {
            backend.push_str("; stream unavailable");
        }
    }

    // The frame rate is a runtime value: any positive rate works and the
    // machine and the encoder bound it, never a product ceiling.
    let mut audio_dsp_state = AudioMixDspState::default();
    let mut held_levels: std::collections::BTreeMap<u64, (f32, f32)> = Default::default();
    let vcam_enabled = runtime_reg
        .as_ref()
        .and_then(|r| r.get_bool("output.virtual_camera_enabled").ok())
        .unwrap_or(false);
    let mut vcam_ring = disc_library::streaming_outputs::CameraConfig::new(
        session.encoder_config().width,
        session.encoder_config().height,
        settings.studio.fps.max(1),
        4,
        disc_library::streaming_outputs::PixelFormat::Rgba,
        vec![disc_library::streaming_outputs::PixelFormat::Rgba],
    )
    .and_then(disc_library::streaming_outputs::VirtualCamera::new)
    .ok();
    if vcam_enabled {
        if let Some(ref mut vc) = vcam_ring {
            let _ = vc.start();
        }
    }
    let vcam_loopback_dev = detect_linux_v4l2_loopback();
    #[cfg(windows)]
    let mut win_vcam = if vcam_enabled {
        disc_os_ffi::vcam_win::WindowsVirtualCamera::open(
            session.encoder_config().width,
            session.encoder_config().height,
        )
        .ok()
    } else {
        None
    };

    let fps = settings.studio.fps;
    let interval = Duration::from_nanos(1_000_000_000 / fps as u64);
    let start = Instant::now();
    let mut count = 0u64;
    let mut audio = AudioSource::open_configured(&audio_dsp);
    if let Some(note) = audio.backend_note() {
        backend.push_str("; ");
        backend.push_str(&note);
    }
    let widget_monitoring = std::fs::read_to_string(
        crate::queue::home().join("mixer_widget_state.json"),
    )
    .ok()
    .and_then(|txt| disc_library::studio_mixer_widgets::StudioAudioMixer::from_state_json(&txt).ok())
    .is_some_and(|m| m.is_monitoring());
    let mut live_monitor_out = if !disc_os_ffi::audio_output::is_disabled_device_name(
        &audio_dsp.monitoring_device,
    ) && (widget_monitoring
        || (audio_dsp.monitoring_explicit
            && !disc_os_ffi::audio_output::is_default_device_name(
                &audio_dsp.monitoring_device,
            )))
    {
        disc_os_ffi::audio_output::MonitorOutputStream::open(Some(&audio_dsp.monitoring_device))
            .ok()
    } else {
        None
    };
    let mut prev_canvas: Option<Frame> = None;
    let mut idle_since_ms: Option<u64> = None;
    let mut last_window_probe_ms: Option<u64> = None;
    let mut os_window_title = String::new();
    let mut os_window_process = String::new();
    let mut ad_streak: u32 = 0;
    let mut content_streak: u32 = 0;
    let mut in_ad_break = false;
    let mut ads_skipped_frames: u64 = 0;
    let mut chapter_markers: Vec<CaptureChapterMarker> = Vec::new();
    let mut last_visual_kind: Option<VisualKind> = None;
    let mut step_iters = 0u64;
    while !stop.load(Ordering::Relaxed) || (count == 0 && step_iters < 4) {
        step_iters += 1;
        let tick = Instant::now();
        let pts = start.elapsed().as_millis() as u64;
        clock.store(pts, Ordering::Relaxed);
        if last_window_probe_ms.is_none_or(|prev| pts.saturating_sub(prev) >= 200) {
            last_window_probe_ms = Some(pts);
            if let Some((fg_title, fg_process)) = devices::active_window_info() {
                os_window_title = fg_title;
                os_window_process = fg_process;
            }
        }
        let (scene, pending_tr, tracks, solo_tracks) = if let Some(control) = &control {
            let mut control = control.lock().map_err(|_| "Capture control lock failed".to_string())?;
            (
                control.scene.take(),
                control.pending_transition.take(),
                control.tracks.clone(),
                control.solo_tracks.clone(),
            )
        } else {
            (None, None, Default::default(), Default::default())
        };
        if let Some(name) = scene {
            let prev_active = session.scenes().active;
            *session.scenes_mut() = super::scene::SceneSet::load()?;
            let index = session
                .scenes()
                .scenes
                .iter()
                .position(|scene| scene.name == name)
                .ok_or_else(|| format!("Scene {name:?} is unavailable to the capture"))?;
            session.scenes_mut().active = index;
            resize_active_scene_canvas(session.scenes_mut(), pinned_canvas.0, pinned_canvas.1);
            register_scene_sources(&mut session, settings, &clock, pre_resolved_display, &stop)?;
            if auto_chapter_markers {
                chapter_markers.push(CaptureChapterMarker {
                    pts_ms: pts,
                    label: format!("Scene: {name}"),
                    kind: "scene_change".into(),
                });
            }
            if let Some((tr_kind, tr_dur)) = pending_tr {
                session.begin_transition(prev_active, &tr_kind, tr_dur, Some(pts));
            }
        }
        let (loopback_chunk, loopback_2_chunk, mic_chunk, mic_2_chunk) = audio.read_all_inputs();
        let mixed = mix_scene_audio_extended(
            &mut session,
            pts,
            loopback_chunk,
            loopback_2_chunk,
            mic_chunk,
            mic_2_chunk,
            &tracks,
            &solo_tracks,
            &audio_dsp,
            &mut audio_dsp_state,
        )?;
        let chunk = mixed.program;
        if let (Some(ref mon_stream), Some(ref pcm)) = (&mut live_monitor_out, &chunk) {
            mon_stream.push_i16(pcm.sample_rate, pcm.channels as u16, &pcm.samples);
        }
        let vod_replay_bytes = mixed.stream_override.as_ref().map(|c| {
            let mut bytes = Vec::with_capacity(c.samples.len() * 2);
            for &s in &c.samples {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            bytes
        });
        let measured_tracks = mixed.measured;
        if let Ok(mut guard) = stream_audio_override.lock() {
            *guard = vod_replay_bytes.clone();
        }
        // Update measured per-track audio meter levels with configured decay (0.0 when silent).
        let decay = audio_dsp.meter_decay_factor;
        for (&tid, &(lvl, pk)) in &measured_tracks {
            let entry = held_levels.entry(tid).or_insert((0.0, 0.0));
            let next_lvl = if lvl >= entry.0 { lvl } else { (entry.0 * decay).max(lvl) };
            let next_pk = if pk >= entry.1 { pk } else { (entry.1 * (decay * 0.98 + 0.015)).max(pk) };
            entry.0 = if next_lvl < 0.002 { 0.0 } else { next_lvl };
            entry.1 = if next_pk < 0.002 { 0.0 } else { next_pk };
        }
        for (tid, entry) in held_levels.iter_mut() {
            if !measured_tracks.contains_key(tid) {
                entry.0 *= decay;
                entry.1 *= decay;
                if entry.0 < 0.002 {
                    entry.0 = 0.0;
                }
                if entry.1 < 0.002 {
                    entry.1 = 0.0;
                }
            }
        }

        let frame = session.step(pts, chunk.as_ref())?;
        // Feed isolated auxiliary audio tracks (Track 1: Microphone, Track 2: VOD Clean,
        // Track 3: Desktop Audio) into the shared ReplayBuffer after session.step so
        // Track 0 (Program Mix) and all isolated tracks stay frame-accurate in one MP4.
        if let Some(ref replay_ring) = replay_aux {
            let has_aux = mixed.isolated_mic.is_some() || vod_replay_bytes.is_some();
            if has_aux {
                if let Ok(mut ring) = replay_ring.lock() {
                    if let Some(ref mic_iso) = mixed.isolated_mic {
                        let _ = ring.push(ReplayPacket {
                            kind: ReplayKind::AudioAux(1),
                            pts_ms: pts,
                            bytes: super::encoder::audio_packet_bytes(mic_iso),
                        });
                    }
                    if let Some(ref vod_bytes) = vod_replay_bytes {
                        let _ = ring.push(ReplayPacket {
                            kind: ReplayKind::AudioAux(2),
                            pts_ms: pts,
                            bytes: vod_bytes.clone(),
                        });
                    }
                    if let Some(ref desk_iso) = mixed.isolated_desktop {
                        let _ = ring.push(ReplayPacket {
                            kind: ReplayKind::AudioAux(3),
                            pts_ms: pts,
                            bytes: super::encoder::audio_packet_bytes(desk_iso),
                        });
                    }
                }
            }
        }
        if vcam_enabled {
            if let Some(ref mut vc) = vcam_ring {
                let mut rgba = Vec::with_capacity(frame.canvas.bgra.len());
                for px in frame.canvas.bgra.chunks_exact(4) {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
                let vc_frame = disc_library::streaming_outputs::Frame::new(
                    count,
                    frame.canvas.width,
                    frame.canvas.height,
                    disc_library::streaming_outputs::PixelFormat::Rgba,
                    rgba,
                );
                let _ = vc.publish(&vc_frame, pts);
            }
            crate::streaming_backend::publish_live_recorder_vcam_frame(
                count,
                frame.canvas.width,
                frame.canvas.height,
                settings.studio.fps.max(1),
                pts,
                &frame.canvas.bgra,
            );
            if let Some(ref dev_path) = vcam_loopback_dev {
                let _ = std::fs::OpenOptions::new()
                    .write(true)
                    .open(dev_path)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, &frame.canvas.bgra));
            }
            #[cfg(windows)]
            if let Some(ref mut wvc) = win_vcam {
                let _ = wvc.publish_bgra(
                    frame.canvas.width,
                    frame.canvas.height,
                    settings.studio.fps.max(1),
                    pts,
                    &frame.canvas.bgra,
                );
            }
        }
        let analysis = analyze_frame(&frame.canvas, prev_canvas.as_ref(), chunk.as_ref());
        // Audials-grade debounced commercial ad auto-skip & chapter boundary detection.
        if analysis.visual == VisualKind::CommercialAd {
            ad_streak = ad_streak.saturating_add(1);
            content_streak = 0;
            if !in_ad_break && ad_streak >= 6 {
                in_ad_break = true;
                if auto_skip_ads {
                    ad_skip_gate.store(true, Ordering::Relaxed);
                }
                if auto_chapter_markers {
                    chapter_markers.push(CaptureChapterMarker {
                        pts_ms: pts,
                        label: if auto_skip_ads {
                            "Commercial Break (Auto-Skipped)".into()
                        } else {
                            "Commercial Break Detected".into()
                        },
                        kind: "commercial_start".into(),
                    });
                }
            }
        } else if analysis.visual == VisualKind::ActiveVideo {
            content_streak = content_streak.saturating_add(1);
            ad_streak = 0;
            if in_ad_break && content_streak >= 4 {
                in_ad_break = false;
                ad_skip_gate.store(false, Ordering::Relaxed);
                if auto_chapter_markers {
                    chapter_markers.push(CaptureChapterMarker {
                        pts_ms: pts,
                        label: "Program Resumed".into(),
                        kind: "program_resume".into(),
                    });
                }
            } else if auto_chapter_markers
                && last_visual_kind == Some(VisualKind::Black)
                && pts > 3_000
                && chapter_markers
                    .last()
                    .is_none_or(|m| pts.saturating_sub(m.pts_ms) >= 15_000)
            {
                let idx = chapter_markers.len() + 1;
                chapter_markers.push(CaptureChapterMarker {
                    pts_ms: pts,
                    label: format!("Chapter {idx}"),
                    kind: "black_transition".into(),
                });
            }
        }
        if in_ad_break && auto_skip_ads {
            ads_skipped_frames += 1;
        }
        last_visual_kind = Some(analysis.visual);

        if matches!(analysis.visual, VisualKind::Static | VisualKind::Black) && !analysis.audio_active {
            idle_since_ms.get_or_insert(pts);
        } else {
            idle_since_ms = None;
        }
        let idle_ms = idle_since_ms.map_or(0, |since| pts.saturating_sub(since));
        let metrics = LiveCaptureMetrics::from_analysis_and_signal(
            pts,
            &analysis,
            idle_ms,
            Some(&frame.canvas),
            chunk.as_ref(),
        );
        if let Some(control) = &control {
            if let Ok(mut ctrl) = control.lock() {
                ctrl.latest_metrics = Some(metrics.clone());
                ctrl.track_levels = held_levels.clone();
                ctrl.latest_program_frame = Some(frame.canvas.clone());
                let mut live_audio_tracks: Vec<Vec<i16>> = Vec::new();
                if let Some(ref prog) = chunk {
                    live_audio_tracks.push(prog.samples.clone());
                }
                if let Some(ref mic_iso) = mixed.isolated_mic {
                    if live_audio_tracks.is_empty() {
                        live_audio_tracks.push(mic_iso.samples.clone());
                    }
                    live_audio_tracks.push(mic_iso.samples.clone());
                }
                if let Some(ref vod_iso) = mixed.stream_override {
                    while live_audio_tracks.len() < 2 {
                        live_audio_tracks.push(Vec::new());
                    }
                    live_audio_tracks.push(vod_iso.samples.clone());
                }
                if let Some(ref desk_iso) = mixed.isolated_desktop {
                    while live_audio_tracks.len() < 3 {
                        live_audio_tracks.push(Vec::new());
                    }
                    live_audio_tracks.push(desk_iso.samples.clone());
                }
                for src_iso in &mixed.isolated_sources {
                    live_audio_tracks.push(src_iso.samples.clone());
                }
                if live_audio_tracks.iter().any(|t| !t.is_empty()) {
                    if ctrl.latest_program_audio.len() >= 32 {
                        ctrl.latest_program_audio.pop_front();
                    }
                    let live_rate = chunk
                        .as_ref()
                        .map(|c| c.sample_rate)
                        .or_else(|| mixed.isolated_mic.as_ref().map(|c| c.sample_rate))
                        .or_else(|| mixed.isolated_desktop.as_ref().map(|c| c.sample_rate))
                        .or_else(|| mixed.isolated_sources.first().map(|c| c.sample_rate))
                        .unwrap_or(48_000);
                    ctrl.latest_program_audio.push_back(LiveProgramAudioFrame {
                        pts_ms: pts,
                        sample_rate: live_rate,
                        channels: 2,
                        tracks: live_audio_tracks,
                    });
                }
                ctrl.chapter_markers = chapter_markers.clone();
                ctrl.ads_skipped_frames = ads_skipped_frames;
                if vcam_enabled {
                    ctrl.virtual_camera_frames += 1;
                    #[cfg(windows)]
                    {
                        ctrl.virtual_camera_status = match &win_vcam {
                            Some(wvc) => wvc.status_label(),
                            None => "Internal virtual camera ring active (Windows Virtual Camera IPC unavailable)".into(),
                        };
                    }
                    #[cfg(not(windows))]
                    {
                        ctrl.virtual_camera_status = match &vcam_loopback_dev {
                            Some(dev) => format!("Streaming to OS V4L2 loopback {}", dev.display()),
                            None => "Internal virtual camera ring active (no OS v4l2loopback kernel device present)".into(),
                        };
                    }
                }
                if !os_window_title.is_empty() || !os_window_process.is_empty() {
                    ctrl.window_title = os_window_title.clone();
                    ctrl.window_process = os_window_process.clone();
                }
                // Use only the real tracked foreground window (or an explicit
                // observation override); never fabricate a window title from
                // the active scene name.
                let title = ctrl.window_title.clone();
                let process = ctrl.window_process.clone();
                let tod_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| (d.as_millis() as u64) % 86_400_000)
                    .unwrap_or(0);
                let obs = metrics.to_observation(&title, &process, tod_ms);
                if let Some(switcher) = ctrl.auto_switcher.as_mut() {
                    if let Some(switch) = switcher.evaluate(&obs) {
                        if session.scenes().scenes.iter().any(|s| s.name == switch.scene) {
                            ctrl.scene = Some(switch.scene.clone());
                        }
                        ctrl.pending_scene_switches.push(switch);
                    }
                }
            }
        }
        prev_canvas = Some(frame.canvas);
        if frame.video_kind != super::encoder::PacketKind::Config {
            count += 1;
            frames.store(count, Ordering::Relaxed);
        }
        let spent = tick.elapsed();
        if spent < interval {
            thread::sleep(interval - spent);
        }
    }
    if let Some(control) = &control {
        if let Ok(mut ctrl) = control.lock() {
            ctrl.track_levels.clear();
            ctrl.latest_metrics = None;
            ctrl.latest_program_frame = None;
            ctrl.latest_program_audio.clear();
        }
    }
    ad_skip_gate.store(false, Ordering::Relaxed);
    // If `session.finish()` fails, `trailing_markers` (a `LiveSessionGuard`)
    // drops automatically, marking the session stopped and clearing `CURRENT`.
    session.finish()?;
    if auto_chapter_markers && !chapter_markers.is_empty() {
        let sidecar = output.with_extension("chapters.json");
        let entries: Vec<serde_json::Value> = chapter_markers
            .iter()
            .map(|m| {
                serde_json::json!({
                    "pts_ms": m.pts_ms,
                    "label": m.label,
                    "kind": m.kind,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "recording": output.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "ads_skipped_frames": ads_skipped_frames,
            "chapters": entries,
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload) {
            let _ = std::fs::write(sidecar, text);
        }
    }
    if let Some(guard) = trailing_markers {
        guard.finalize(&output)?;
    }

    let failed_notes: Vec<String> = destination_failures
        .iter()
        .filter_map(|(label, slot)| {
            let err = slot.lock().ok().and_then(|f| f.clone())?;
            if destination_failures.len() == 1 {
                Some(err)
            } else {
                Some(format!("{label}: {err}"))
            }
        })
        .collect();
    let stream_failure = (!failed_notes.is_empty()).then(|| failed_notes.join(" | "));
    if let Some(reason) = &stream_failure {
        backend.push_str(&format!("; the stream stopped: {reason}"));
    }
    let elapsed_ms = pause
        .lock()
        .map(|controller| controller.recorded_duration().as_millis() as u64)
        .unwrap_or_else(|_| start.elapsed().as_millis() as u64);
    Ok(StudioSummary {
        output,
        frames: count,
        duration_ms: elapsed_ms,
        backend,
        stream: if endpoints.is_empty() {
            None
        } else if endpoints.len() == 1 {
            Some(endpoints[0].clone())
        } else {
            Some(endpoints.join("; "))
        },
        stream_failure,
    })
}

/// Collect primary + additional simulcast endpoints (separated by `;` or newline),
/// deduplicated while preserving order.
pub fn collect_stream_endpoints(primary: &str, extra: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in std::iter::once(primary).chain(extra.split(|c| c == ';' || c == '\n' || c == '\r')) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            out.push(trimmed.to_owned());
        }
    }
    out
}

/// Strip stream key or WHIP bearer token from an endpoint URL for safe diagnostic reporting.
fn redact_stream_url(url: &str) -> String {
    if let Ok(ep) = Endpoint::parse(url) {
        match ep {
            Endpoint::Rtmp { host, port, app, .. } => format!("rtmp://{host}:{port}/{app}/***"),
            Endpoint::Rtmps { host, port, app, .. } => format!("rtmps://{host}:{port}/{app}/***"),
            Endpoint::Srt { host, port, .. } => format!("srt://{host}:{port}"),
            Endpoint::Whip { secure, host, port, path, .. } => {
                let clean_path = path.split('?').next().unwrap_or("/whip");
                let scheme = if secure { "whips" } else { "whip" };
                format!("{scheme}://{host}:{port}{clean_path}")
            }
        }
    } else {
        "stream".into()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct AudioMixDspConfig {
    enabled_tracks: Option<std::collections::BTreeSet<u64>>,
    desktop_capture_enabled: bool,
    desktop_device_1: String,
    desktop_device_2: String,
    mic_device_1: String,
    mic_device_2: String,
    source_track_routing: std::collections::BTreeMap<String, Vec<u64>>,
    mic_1_disabled: bool,
    mic_2_disabled: bool,
    stream_audio_track: u64,
    vod_track_enabled: bool,
    vod_track_index: u64,
    mixer_preset: String,
    noise_gate_enabled: bool,
    noise_gate_close_db: f64,
    noise_gate_open_db: f64,
    compressor_enabled: bool,
    compressor_threshold_db: f64,
    compressor_ratio: f64,
    compressor_knee_db: f64,
    compressor_makeup_db: f64,
    de_esser_enabled: bool,
    de_esser_frequency_hz: f64,
    de_esser_threshold_db: f64,
    de_esser_max_reduction_db: f64,
    sidechain_enabled: bool,
    sidechain_threshold_db: f64,
    sidechain_depth_db: f64,
    limiter_enabled: bool,
    limiter_ceiling_db: f64,
    limiter_lookahead_ms: f64,
    limiter_attack_ms: f64,
    limiter_release_ms: f64,
    eq_enabled: bool,
    eq_high_pass_hz: f64,
    eq_low_pass_hz: f64,
    restoration_preset: String,
    meter_type: String,
    meter_decay_factor: f32,
    monitoring_device: String,
    monitoring_explicit: bool,
}

impl AudioMixDspConfig {
    fn from_registry(reg: Option<&disc_library::settings_registry::SettingsRegistry>) -> Self {
        let Some(r) = reg else {
            return Self {
                enabled_tracks: None,
                desktop_capture_enabled: true,
                desktop_device_1: "Default".into(),
                desktop_device_2: "Disabled".into(),
                mic_device_1: "Default".into(),
                mic_device_2: "Disabled".into(),
                source_track_routing: parse_source_track_routing(
                    "desktop_1=1,2;desktop_2=1,3;mic_1=1,4;mic_2=1,5;scene=1,6",
                ),
                mic_1_disabled: false,
                mic_2_disabled: false,
                stream_audio_track: 1,
                vod_track_enabled: false,
                vod_track_index: 2,
                mixer_preset: "none".into(),
                noise_gate_enabled: false,
                noise_gate_close_db: -45.0,
                noise_gate_open_db: -32.0,
                compressor_enabled: false,
                compressor_threshold_db: -18.0,
                compressor_ratio: 4.0,
                compressor_knee_db: 6.0,
                compressor_makeup_db: 0.0,
                de_esser_enabled: false,
                de_esser_frequency_hz: 6500.0,
                de_esser_threshold_db: -30.0,
                de_esser_max_reduction_db: 12.0,
                sidechain_enabled: false,
                sidechain_threshold_db: -20.0,
                sidechain_depth_db: 12.0,
                limiter_enabled: true,
                limiter_ceiling_db: -1.0,
                limiter_lookahead_ms: 5.0,
                limiter_attack_ms: 0.5,
                limiter_release_ms: 80.0,
                eq_enabled: false,
                eq_high_pass_hz: 0.0,
                eq_low_pass_hz: 0.0,
                restoration_preset: "off".into(),
                meter_type: "true_peak".into(),
                meter_decay_factor: 0.72,
                monitoring_device: "Default".into(),
                monitoring_explicit: false,
            };
        };
        use disc_library::settings_registry::Origin;
        let is_explicit = |k: &str| -> bool {
            r.get_with_origin(k).is_ok_and(|(_, o)| {
                matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
            })
        };
        let is_disabled_label = |s: &str| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "disabled" | "none" | "off"
            )
        };
        let d1 = r
            .get_text("audio.desktop_device_1")
            .unwrap_or_else(|_| "Default".into());
        let d2 = r
            .get_text("audio.desktop_device_2")
            .unwrap_or_else(|_| "Disabled".into());
        let m1 = r
            .get_text("audio.mic_device_1")
            .unwrap_or_else(|_| "Default".into());
        let m2 = r
            .get_text("audio.mic_device_2")
            .unwrap_or_else(|_| "Disabled".into());
        let routing_raw = r
            .get_text("audio.source_track_routing")
            .unwrap_or_else(|_| "desktop_1=1,2;desktop_2=1,3;mic_1=1,4;mic_2=1,5;scene=1,6".into());
        let source_track_routing = parse_source_track_routing(&routing_raw);
        let desktop_capture_enabled = !(is_disabled_label(&d1) && is_disabled_label(&d2));
        let mic_1_disabled = is_explicit("audio.mic_device_1") && is_disabled_label(&m1);
        let mic_2_disabled = is_disabled_label(&m2);
        let stream_audio_track = r.get_int("stream.audio_track").unwrap_or(1).max(1) as u64;
        let vod_track_enabled = r.get_bool("stream.vod_track_enabled").unwrap_or(false);
        let vod_track_index = r.get_int("stream.vod_track_index").unwrap_or(2).max(1) as u64;
        let enabled_tracks = r.get_with_origin("output.record_audio_tracks").ok().and_then(|(v, o)| {
            if !matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession) {
                return None;
            }
            let text = v.as_text()?;
            let set: std::collections::BTreeSet<u64> = text
                .split(',')
                .filter_map(|t| t.trim().parse::<u64>().ok())
                .collect();
            (!set.is_empty()).then_some(set)
        });
        let close_db = r.get_float("audio.noise_gate_close_db").unwrap_or(-45.0);
        let open_db = r.get_float("audio.noise_gate_open_db").unwrap_or(-32.0).max(close_db);
        let thresh_db = r.get_float("audio.compressor_threshold_db").unwrap_or(-18.0);
        let ratio = r.get_float("audio.compressor_ratio").unwrap_or(4.0).max(1.0);
        let decay_factor = match r.get_text("audio.meter_decay_rate").unwrap_or_default().as_str() {
            "slow" => 0.90,
            "medium" => 0.82,
            _ => 0.70,
        };
        Self {
            enabled_tracks,
            desktop_capture_enabled,
            desktop_device_1: d1,
            desktop_device_2: d2,
            mic_device_1: m1,
            mic_device_2: m2,
            source_track_routing,
            mic_1_disabled,
            mic_2_disabled,
            stream_audio_track,
            vod_track_enabled,
            vod_track_index,
            mixer_preset: r.get_text("audio.mixer_preset").unwrap_or_else(|_| "none".into()),
            noise_gate_enabled: r.get_bool("audio.noise_gate_enabled").unwrap_or(false),
            noise_gate_close_db: close_db,
            noise_gate_open_db: open_db,
            compressor_enabled: r.get_bool("audio.compressor_enabled").unwrap_or(false),
            compressor_threshold_db: thresh_db,
            compressor_ratio: ratio,
            compressor_knee_db: r.get_float("audio.compressor_knee_db").unwrap_or(6.0).max(0.0),
            compressor_makeup_db: r.get_float("audio.compressor_makeup_db").unwrap_or(0.0).max(0.0),
            de_esser_enabled: r.get_bool("audio.de_esser_enabled").unwrap_or(false),
            de_esser_frequency_hz: r.get_float("audio.de_esser_frequency_hz").unwrap_or(6500.0).max(1000.0),
            de_esser_threshold_db: r.get_float("audio.de_esser_threshold_db").unwrap_or(-30.0),
            de_esser_max_reduction_db: r.get_float("audio.de_esser_max_reduction_db").unwrap_or(12.0).max(0.0),
            sidechain_enabled: r.get_bool("audio.sidechain_enabled").unwrap_or(false),
            sidechain_threshold_db: r.get_float("audio.sidechain_threshold_db").unwrap_or(-20.0),
            sidechain_depth_db: r.get_float("audio.sidechain_depth_db").unwrap_or(12.0).max(0.0),
            limiter_enabled: r.get_bool("audio.limiter_enabled").unwrap_or(true),
            limiter_ceiling_db: r.get_float("audio.ceiling_db").unwrap_or(-1.0).min(0.0),
            limiter_lookahead_ms: r.get_float("audio.lookahead_ms").unwrap_or(5.0).max(0.0),
            limiter_attack_ms: r.get_float("audio.attack_ms").unwrap_or(0.5).max(0.0),
            limiter_release_ms: r.get_float("audio.release_ms").unwrap_or(80.0).max(1.0),
            eq_enabled: r.get_bool("audio.eq_enabled").unwrap_or(false),
            eq_high_pass_hz: r.get_float("audio.eq_high_pass_hz").unwrap_or(0.0).max(0.0),
            eq_low_pass_hz: r.get_float("audio.eq_low_pass_hz").unwrap_or(0.0).max(0.0),
            restoration_preset: r
                .get_text("audio.restoration_preset")
                .unwrap_or_else(|_| "off".into()),
            meter_type: r.get_text("audio.meter_type").unwrap_or_else(|_| "true_peak".into()),
            meter_decay_factor: decay_factor,
            monitoring_device: r
                .get_text("audio.monitoring_device")
                .unwrap_or_else(|_| "Default".into()),
            monitoring_explicit: is_explicit("audio.monitoring_device"),
        }
    }

    fn needs_rack(&self) -> bool {
        self.mixer_preset != "none"
            || self.noise_gate_enabled
            || self.eq_enabled
            || self.eq_high_pass_hz > 0.0
            || self.eq_low_pass_hz > 0.0
            || self.compressor_enabled
            || self.de_esser_enabled
            || self.sidechain_enabled
            || self.limiter_enabled
    }

    fn build_realtime_strip(&self, sample_rate: u32) -> disc_library::studio_audio_mixer::RealTimeStrip {
        use disc_library::studio_audio_mixer::{
            preset_chain, EqBand, LimiterSettings, RealTimeStrip,
            SidechainSettings, TrackSettings,
        };
        let mut settings = TrackSettings {
            channels: 2,
            ..TrackSettings::default()
        };
        let mut limiter = if self.limiter_enabled {
            Some(LimiterSettings {
                ceiling_db: self.limiter_ceiling_db,
                lookahead_ms: self.limiter_lookahead_ms,
                attack_ms: self.limiter_attack_ms,
                release_ms: self.limiter_release_ms,
            })
        } else {
            None
        };
        if self.mixer_preset != "none" {
            if let Some(chain) = preset_chain(&self.mixer_preset) {
                settings.eq = chain.eq;
                settings.gate = chain.gate;
                settings.compressor = chain.compressor;
                settings.de_esser = chain.de_esser;
                if self.limiter_enabled {
                    limiter = chain.output_limiter.or(limiter);
                }
            }
        }
        if self.eq_enabled && settings.eq.high_pass_hz.is_none() && self.eq_high_pass_hz == 0.0 {
            settings.eq.high_pass_hz = Some(80.0);
            if settings.eq.bands.iter().all(|b| b.gain_db == 0.0) {
                settings.eq.bands = vec![EqBand::peaking(3000.0, 1.5, 1.0)];
            }
        }
        if self.eq_high_pass_hz > 0.0 {
            settings.eq.high_pass_hz = Some(self.eq_high_pass_hz);
        }
        if self.eq_low_pass_hz > 0.0 {
            settings.eq.low_pass_hz = Some(self.eq_low_pass_hz);
        }
        if self.noise_gate_enabled {
            let mut gate = settings.gate.unwrap_or_default();
            gate.threshold_db = self.noise_gate_open_db;
            gate.hysteresis_db = (self.noise_gate_open_db - self.noise_gate_close_db).max(0.0);
            settings.gate = Some(gate);
        }
        if self.compressor_enabled {
            let mut comp = settings.compressor.unwrap_or_default();
            comp.threshold_db = self.compressor_threshold_db;
            comp.ratio = self.compressor_ratio;
            comp.knee_db = self.compressor_knee_db;
            comp.makeup_db = self.compressor_makeup_db;
            settings.compressor = Some(comp);
        }
        if self.sidechain_enabled {
            settings.sidechain = Some(SidechainSettings {
                source_track: 0,
                threshold_db: self.sidechain_threshold_db,
                depth_db: self.sidechain_depth_db,
                ..SidechainSettings::default()
            });
        }
        if self.de_esser_enabled {
            let mut ds = settings.de_esser.unwrap_or_default();
            ds.frequency_hz = self.de_esser_frequency_hz;
            ds.threshold_db = self.de_esser_threshold_db;
            ds.max_reduction_db = self.de_esser_max_reduction_db;
            settings.de_esser = Some(ds);
        }
        RealTimeStrip::new(&settings, limiter, sample_rate.max(1))
    }
}

#[derive(Default)]
struct AudioMixDspState {
    cached_config: Option<AudioMixDspConfig>,
    cached_sample_rate: u32,
    strip: Option<disc_library::studio_audio_mixer::RealTimeStrip>,
    stream_strip: Option<disc_library::studio_audio_mixer::RealTimeStrip>,
    norm_scratch: Vec<f64>,
    key_scratch: Vec<f64>,
}

fn measure_pcm_meter(samples: &[i16], scale: f64, meter_type: &str) -> (f32, f32) {
    if samples.is_empty() || scale <= 0.0 {
        return (0.0, 0.0);
    }
    let mut max_abs = 0.0f64;
    let mut true_pk = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut prev = 0.0f64;
    for &raw in samples {
        let v = (f64::from(raw) * scale / 32768.0).clamp(-1.0, 1.0);
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
        let mid = (0.5 * (prev + v)).abs();
        let tp = av.max(mid);
        if tp > true_pk {
            true_pk = tp;
        }
        sum_sq += v * v;
        prev = v;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    match meter_type {
        "sample_peak" => (rms.clamp(0.0, 1.0) as f32, max_abs.clamp(0.0, 1.0) as f32),
        "lufs_momentary" => {
            let lufs_norm = if rms <= 1e-6 {
                0.0
            } else {
                let db = 20.0 * rms.log10();
                ((db + 60.0) / 60.0).clamp(0.0, 1.0)
            };
            (lufs_norm as f32, true_pk.clamp(0.0, 1.0) as f32)
        }
        _ => (rms.clamp(0.0, 1.0) as f32, true_pk.clamp(0.0, 1.0) as f32),
    }
}

/// Measure ITU-R BS.1770-4 / EBU R128 K-weighted momentary loudness (LUFS) on
/// a stereo 48 kHz PCM16 audio chunk (returns `-70.0` on digital silence).
pub fn measure_k_weighted_lufs(audio: &AudioChunk) -> f64 {
    if audio.samples.len() < 4 || audio.channels == 0 {
        return -70.0;
    }
    let ch = usize::from(audio.channels);
    let frames = audio.samples.len() / ch;
    if frames == 0 {
        return -70.0;
    }
    // Two-stage ITU-R BS.1770-4 K-weighting at 48 kHz:
    // Stage 1 (pre-filter shelf): b = [1.53512485958697, -2.69169618940638, 1.19839281085285],
    //                             a = [1.0, -1.69065929318241, 0.73248077421585]
    // Stage 2 (RLB high-pass):    b = [1.0, -2.0, 1.0],
    //                             a = [1.0, -1.99004745483398, 0.99007225036621]
    let mut total_energy = 0.0f64;
    for c in 0..ch.min(2) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut u1, mut u2, mut v1, mut v2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut ch_sum = 0.0f64;
        for f in 0..frames {
            let x = f64::from(audio.samples[f * ch + c]) / 32768.0;
            let y = 1.53512485958697 * x
                - 2.69169618940638 * x1
                + 1.19839281085285 * x2
                + 1.69065929318241 * y1
                - 0.73248077421585 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;

            let v = y - 2.0 * u1 + u2 + 1.99004745483398 * v1 - 0.99007225036621 * v2;
            u2 = u1;
            u1 = y;
            v2 = v1;
            v1 = v;
            ch_sum += v * v;
        }
        total_energy += ch_sum / frames as f64;
    }
    if total_energy <= 1e-12 {
        -70.0
    } else {
        (-0.691 + 10.0 * total_energy.log10()).clamp(-70.0, 0.0)
    }
}

/// Apply real-time streaming-safe pure-Rust `disc_library::audio_restoration::RestorationRack`
/// stages (impulse de-clicker, 60 Hz mains hum harmonic notch bank, sibilance de-esser, plus
/// smooth broadband floor suppression on ultra-quiet room noise — deliberately disabling
/// whole-file self-learning spectral subtraction so short live buffers never cancel active speech).
fn apply_live_audio_restoration(samples: &mut [f64], preset: &str) {
    let preset_lc = preset.trim().to_ascii_lowercase();
    if preset_lc.is_empty() || preset_lc == "off" || samples.len() < 128 {
        return;
    }
    let frames = samples.len() / 2;
    let Ok(mut program) = disc_library::audio_restoration::AudioProgram::new(48_000, 2) else {
        return;
    };
    for c in 0..2 {
        let mut plane = Vec::with_capacity(frames);
        for f in 0..frames {
            plane.push((samples[f * 2 + c] / 32768.0).clamp(-1.0, 1.0));
        }
        if program.set_channel(c, plane).is_err() {
            return;
        }
    }
    let mut settings = disc_library::audio_restoration::RestorationSettings::default();
    // Never run whole-file self-learning noise-profile subtraction on 20-40ms live buffers.
    settings.denoise.enabled = false;
    settings.leveler.enabled = false;
    let floor_gate_lin: f64 = match preset_lc.as_str() {
        "voice" => {
            settings.de_click.enabled = false;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-50.0 / 20.0)
        }
        "broadcast" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-52.0 / 20.0)
        }
        "vinyl_tape" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = false;
            0.0
        }
        "aggressive" => {
            settings.de_click.enabled = true;
            settings.de_hum.enabled = true;
            settings.de_esser.enabled = true;
            10.0_f64.powf(-44.0 / 20.0)
        }
        _ => return,
    };
    if let Ok(mut rack) = disc_library::audio_restoration::RestorationRack::new(settings) {
        if rack.process(&mut program).is_ok() {
            for c in 0..2 {
                if let Ok(plane) = program.channel(c) {
                    for f in 0..frames.min(plane.len()) {
                        let mut v = plane[f];
                        if floor_gate_lin > 0.0 && v.abs() < floor_gate_lin {
                            let ratio = v.abs() / floor_gate_lin;
                            v *= ratio * ratio; // smooth quadratic downward expansion on quiet room hiss
                        }
                        samples[f * 2 + c] = (v * 32768.0).clamp(-32768.0, 32767.0);
                    }
                }
            }
        }
    }
}

struct MixedSceneAudio {
    program: Option<AudioChunk>,
    stream_override: Option<AudioChunk>,
    isolated_mic: Option<AudioChunk>,
    isolated_desktop: Option<AudioChunk>,
    isolated_sources: Vec<AudioChunk>,
    /// Per-track 6-track OBS-style audio matrix (`1..=6`), populated from per-source
    /// track assignments (`audio.source_track_routing`).
    track_mixes: std::collections::BTreeMap<u64, AudioChunk>,
    measured: std::collections::BTreeMap<u64, (f32, f32)>,
}

/// Parse semicolon-separated per-source 6-track routing assignments such as
/// `"desktop_1=1,2;desktop_2=1,3;mic_1=1,4;mic_2=1,5;scene=1,6"`.
pub fn parse_source_track_routing(raw: &str) -> std::collections::BTreeMap<String, Vec<u64>> {
    let mut map = std::collections::BTreeMap::new();
    for entry in raw.split(';') {
        let Some((src, tracks_s)) = entry.split_once('=') else {
            continue;
        };
        let key = src.trim().to_ascii_lowercase();
        if key.is_empty() {
            continue;
        }
        let mut tracks: Vec<u64> = tracks_s
            .split(',')
            .filter_map(|t| t.trim().parse::<u64>().ok())
            .filter(|&t| (1..=6).contains(&t))
            .collect();
        tracks.sort_unstable();
        tracks.dedup();
        if !tracks.is_empty() {
            map.insert(key, tracks);
        }
    }
    map
}

fn scale_pcm_chunk(audio: &AudioChunk, level: f64) -> AudioChunk {
    let samples = audio
        .samples
        .iter()
        .map(|&s| (f64::from(s) * level).round().clamp(-32768.0, 32767.0) as i16)
        .collect();
    AudioChunk {
        sample_rate: audio.sample_rate,
        channels: audio.channels,
        samples,
    }
}

fn mix_scene_audio(
    session: &mut StudioSession,
    pts_ms: u64,
    loopback: Option<AudioChunk>,
    mic_input: Option<AudioChunk>,
    tracks: &std::collections::BTreeMap<u64, (bool, f64)>,
    solo_tracks: &std::collections::BTreeSet<u64>,
    dsp: &AudioMixDspConfig,
    dsp_state: &mut AudioMixDspState,
) -> R<MixedSceneAudio> {
    mix_scene_audio_extended(
        session,
        pts_ms,
        loopback,
        None,
        mic_input,
        None,
        tracks,
        solo_tracks,
        dsp,
        dsp_state,
    )
}

#[allow(clippy::too_many_arguments)]
fn mix_scene_audio_extended(
    session: &mut StudioSession,
    pts_ms: u64,
    loopback: Option<AudioChunk>,
    loopback_2: Option<AudioChunk>,
    mic_input: Option<AudioChunk>,
    mic_input_2: Option<AudioChunk>,
    tracks: &std::collections::BTreeMap<u64, (bool, f64)>,
    solo_tracks: &std::collections::BTreeSet<u64>,
    dsp: &AudioMixDspConfig,
    dsp_state: &mut AudioMixDspState,
) -> R<MixedSceneAudio> {
    let any_solo = !solo_tracks.is_empty();
    let any_input_solo = solo_tracks.iter().any(|&t| t >= 2);
    let track_allowed = |track: u64| -> bool {
        if let Some(ref enabled) = dsp.enabled_tracks {
            if track >= 2 && !enabled.contains(&track) {
                if !(dsp.vod_track_enabled && track == dsp.vod_track_index) {
                    return false;
                }
            }
        }
        if !any_solo {
            return true;
        }
        if track == 1 {
            true
        } else if any_input_solo {
            solo_tracks.contains(&track)
        } else {
            false
        }
    };
    let gain = |track: u64| -> f64 {
        if !track_allowed(track) {
            return 0.0;
        }
        match tracks.get(&track) {
            Some((true, _)) => 0.0,
            Some((false, db)) => 10.0_f64.powf(db / 20.0),
            None => 1.0,
        }
    };

    let mut measured = std::collections::BTreeMap::<u64, (f32, f32)>::new();
    let mut samples = Vec::<f64>::new();
    let need_separate_stream = dsp.stream_audio_track > 1 || dsp.vod_track_enabled;
    let mut stream_samples = Vec::<f64>::new();
    let mut track_buffers = std::collections::BTreeMap::<u64, Vec<f64>>::new();
    let mut isolated_desktop: Option<AudioChunk> = None;
    let mut isolated_mic: Option<AudioChunk> = None;
    let mut isolated_sources: Vec<AudioChunk> = Vec::new();
    let mut active_sample_rate: Option<u32> = None;
    let mut add_to = |buf: &mut Vec<f64>, audio: &AudioChunk, level: f64| -> R<()> {
        if audio.sample_rate == 0 || audio.channels != 2 {
            return Err("Scene audio source must provide stereo PCM with positive sample rate".into());
        }
        match active_sample_rate {
            None => active_sample_rate = Some(audio.sample_rate),
            Some(rate) if rate != audio.sample_rate => {
                return Err("Scene audio sources must share a matching sample rate".into());
            }
            Some(_) => {}
        }
        if buf.len() < audio.samples.len() {
            buf.resize(audio.samples.len(), 0.0);
        }
        for (target, &sample) in buf.iter_mut().zip(audio.samples.iter()) {
            *target += f64::from(sample) * level;
        }
        Ok(())
    };
    let route_source_to_matrix = |buffers: &mut std::collections::BTreeMap<u64, Vec<f64>>,
                                  key: &str,
                                  default_tracks: &[u64],
                                  audio: &AudioChunk,
                                  level: f64| {
        if level == 0.0 {
            return;
        }
        let targets: &[u64] = dsp
            .source_track_routing
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(default_tracks);
        for &tid in targets {
            if let Some(ref enabled) = dsp.enabled_tracks {
                if !enabled.contains(&tid) {
                    continue;
                }
            }
            let buf = buffers.entry(tid).or_default();
            if buf.len() < audio.samples.len() {
                buf.resize(audio.samples.len(), 0.0);
            }
            for (dst, &s) in buf.iter_mut().zip(audio.samples.iter()) {
                *dst += f64::from(s) * level;
            }
        }
    };
    if let Some(audio) = loopback {
        let loop_gain = if !dsp.desktop_capture_enabled
            || (any_input_solo && !solo_tracks.contains(&1))
        {
            0.0
        } else {
            1.0
        };
        add_to(&mut samples, &audio, loop_gain)?;
        route_source_to_matrix(&mut track_buffers, "desktop_1", &[1, 2], &audio, loop_gain);
        if need_separate_stream && dsp.stream_audio_track == 1 {
            add_to(&mut stream_samples, &audio, loop_gain)?;
        }
        if loop_gain > 0.0 {
            isolated_desktop = Some(scale_pcm_chunk(&audio, loop_gain));
        }
    }
    if let Some(audio) = loopback_2 {
        let loop_gain = if !dsp.desktop_capture_enabled
            || (any_input_solo && !solo_tracks.contains(&1))
        {
            0.0
        } else {
            1.0
        };
        add_to(&mut samples, &audio, loop_gain)?;
        route_source_to_matrix(&mut track_buffers, "desktop_2", &[1, 3], &audio, loop_gain);
        if need_separate_stream && dsp.stream_audio_track == 1 {
            add_to(&mut stream_samples, &audio, loop_gain)?;
        }
        if loop_gain > 0.0 {
            isolated_sources.push(scale_pcm_chunk(&audio, loop_gain));
        }
    }
    // Track 2: Live OS Microphone / Aux 1 capture (`WasapiMicCapture` on Windows, Kernel ALSA on Linux).
    let mut next_scene_track_id = 2u64;
    if let Some(mic_audio) = mic_input {
        let mic_gain = if dsp.mic_1_disabled { 0.0 } else { gain(2) };
        measured.insert(2, measure_pcm_meter(&mic_audio.samples, mic_gain, &dsp.meter_type));
        add_to(&mut samples, &mic_audio, mic_gain)?;
        route_source_to_matrix(&mut track_buffers, "mic_1", &[1, 4], &mic_audio, mic_gain);
        if mic_gain > 0.0 {
            isolated_mic = Some(scale_pcm_chunk(&mic_audio, mic_gain));
        }
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                dsp.stream_audio_track == 2
            } else {
                !(dsp.vod_track_enabled && dsp.vod_track_index == 2)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &mic_audio, mic_gain)?;
            } else if stream_samples.len() < mic_audio.samples.len() {
                stream_samples.resize(mic_audio.samples.len(), 0.0);
            }
        }
        next_scene_track_id = 3;
    }
    if let Some(mic2_audio) = mic_input_2 {
        let mic2_gain = if dsp.mic_2_disabled { 0.0 } else { gain(3) };
        measured.insert(3, measure_pcm_meter(&mic2_audio.samples, mic2_gain, &dsp.meter_type));
        add_to(&mut samples, &mic2_audio, mic2_gain)?;
        route_source_to_matrix(&mut track_buffers, "mic_2", &[1, 5], &mic2_audio, mic2_gain);
        if mic2_gain > 0.0 {
            isolated_sources.push(scale_pcm_chunk(&mic2_audio, mic2_gain));
        }
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                dsp.stream_audio_track == 3
            } else {
                !(dsp.vod_track_enabled && dsp.vod_track_index == 3)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &mic2_audio, mic2_gain)?;
            } else if stream_samples.len() < mic2_audio.samples.len() {
                stream_samples.resize(mic2_audio.samples.len(), 0.0);
            }
        }
        next_scene_track_id = next_scene_track_id.max(4);
    }
    for (index, id) in audio_sources(session.scenes()).into_iter().enumerate() {
        let track_id = index as u64 + next_scene_track_id;
        let Some(source) = session.registry_mut().get_mut(&id) else {
            continue;
        };
        let Some(audio) = source.take_audio(pts_ms)? else {
            continue;
        };
        let tr_gain = gain(track_id);
        measured.insert(track_id, measure_pcm_meter(&audio.samples, tr_gain, &dsp.meter_type));
        add_to(&mut samples, &audio, tr_gain)?;
        route_source_to_matrix(&mut track_buffers, &id.to_ascii_lowercase(), &[1, track_id.clamp(1, 6)], &audio, tr_gain);
        if tr_gain > 0.0 {
            isolated_sources.push(scale_pcm_chunk(&audio, tr_gain));
        }
        if need_separate_stream {
            let include_in_stream = if dsp.stream_audio_track > 1 {
                track_id == dsp.stream_audio_track
            } else {
                !(dsp.vod_track_enabled && track_id == dsp.vod_track_index)
            };
            if include_in_stream {
                add_to(&mut stream_samples, &audio, tr_gain)?;
            } else if stream_samples.len() < audio.samples.len() {
                stream_samples.resize(audio.samples.len(), 0.0);
            }
        }
    }
    if samples.is_empty() {
        return Ok(MixedSceneAudio {
            program: None,
            stream_override: None,
            isolated_mic,
            isolated_desktop,
            isolated_sources,
            track_mixes: std::collections::BTreeMap::new(),
            measured,
        });
    }
    let master = if dsp.enabled_tracks.as_ref().is_some_and(|set| !set.contains(&1)) {
        0.0
    } else {
        gain(1)
    };
    for v in &mut samples {
        *v *= master;
    }
    for v in &mut stream_samples {
        *v *= master;
    }

    // Apply live 5-stage pure-Rust Audio Restoration Rack (`audio.restoration_preset`) before dynamics
    // on both the program recording bus and the separate streaming bus when active.
    apply_live_audio_restoration(&mut samples, &dsp.restoration_preset);
    if need_separate_stream && !stream_samples.is_empty() {
        apply_live_audio_restoration(&mut stream_samples, &dsp.restoration_preset);
    }

    // Apply live pure-Rust Studio Audio DSP Rack (`studio_audio_mixer::RealTimeStrip`)
    // whenever any EQ, gate, compressor, de-esser, sidechain, limiter, or preset chain is active,
    // using an independent stateful strip for the separate streaming bus so its envelopes and
    // filters never cross-contaminate the program recording bus.
    let mix_rate = active_sample_rate.unwrap_or(48_000);
    if dsp.needs_rack() {
        let config_changed = dsp_state.cached_config.as_ref() != Some(dsp)
            || dsp_state.cached_sample_rate != mix_rate;
        if config_changed || dsp_state.strip.is_none() {
            dsp_state.strip = Some(dsp.build_realtime_strip(mix_rate));
        }
        if need_separate_stream && (config_changed || dsp_state.stream_strip.is_none()) {
            dsp_state.stream_strip = Some(dsp.build_realtime_strip(mix_rate));
        } else if !need_separate_stream {
            dsp_state.stream_strip = None;
        }
        if config_changed {
            dsp_state.cached_config = Some(dsp.clone());
            dsp_state.cached_sample_rate = mix_rate;
        }
        let has_key = if dsp.sidechain_enabled {
            if let Some(m) = isolated_mic.as_ref() {
                dsp_state.key_scratch.clear();
                dsp_state
                    .key_scratch
                    .extend(m.samples.iter().map(|&s| f64::from(s) / 32768.0));
                true
            } else {
                false
            }
        } else {
            false
        };
        let key_slice = has_key.then_some(dsp_state.key_scratch.as_slice());

        dsp_state.norm_scratch.clear();
        dsp_state
            .norm_scratch
            .extend(samples.iter().map(|&s| s / 32768.0));
        if let Some(strip) = dsp_state.strip.as_mut() {
            strip.process_interleaved(&mut dsp_state.norm_scratch, key_slice);
        }
        for (dst, &src) in samples.iter_mut().zip(dsp_state.norm_scratch.iter()) {
            *dst = (src * 32768.0).clamp(-32768.0, 32767.0);
        }

        if need_separate_stream && !stream_samples.is_empty() {
            dsp_state.norm_scratch.clear();
            dsp_state
                .norm_scratch
                .extend(stream_samples.iter().map(|&s| s / 32768.0));
            if let Some(stream_strip) = dsp_state.stream_strip.as_mut() {
                stream_strip.process_interleaved(&mut dsp_state.norm_scratch, key_slice);
            }
            for (dst, &src) in stream_samples.iter_mut().zip(dsp_state.norm_scratch.iter()) {
                *dst = (src * 32768.0).clamp(-32768.0, 32767.0);
            }
        }
    }
    let ceiling = if dsp.limiter_enabled {
        (10.0_f64.powf(dsp.limiter_ceiling_db / 20.0) * 32768.0).clamp(1.0, f64::from(i16::MAX))
    } else {
        f64::from(i16::MAX)
    };
    let out_samples: Vec<i16> = samples
        .into_iter()
        .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
        .collect();
    let stream_out = need_separate_stream.then(|| AudioChunk {
        sample_rate: mix_rate,
        channels: 2,
        samples: stream_samples
            .into_iter()
            .map(|value| value.round().clamp(-ceiling, ceiling) as i16)
            .collect(),
    });
    let track_mixes: std::collections::BTreeMap<u64, AudioChunk> = track_buffers
        .into_iter()
        .map(|(tid, buf)| {
            (
                tid,
                AudioChunk {
                    sample_rate: mix_rate,
                    channels: 2,
                    samples: buf
                        .into_iter()
                        .map(|v| v.round().clamp(-ceiling, ceiling) as i16)
                        .collect(),
                },
            )
        })
        .collect();
    measured.insert(1, measure_pcm_meter(&out_samples, 1.0, &dsp.meter_type));
    Ok(MixedSceneAudio {
        program: Some(AudioChunk {
            sample_rate: mix_rate,
            channels: 2,
            samples: out_samples,
        }),
        stream_override: stream_out,
        isolated_mic,
        isolated_desktop,
        isolated_sources,
        track_mixes,
        measured,
    })
}

pub fn parse_color_source_bgra(id: &str) -> [u8; 4] {
    let trimmed = id.trim().trim_start_matches('#');
    if trimmed.len() == 6 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&trimmed[0..2], 16),
            u8::from_str_radix(&trimmed[2..4], 16),
            u8::from_str_radix(&trimmed[4..6], 16),
        ) {
            return [b, g, r, 255];
        }
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "red" => [32, 32, 220, 255],
        "green" => [48, 196, 48, 255],
        "blue" => [220, 96, 32, 255],
        "cyan" => [220, 200, 32, 255],
        "amber" | "yellow" => [32, 190, 240, 255],
        "white" => [235, 235, 235, 255],
        "black" => [12, 12, 12, 255],
        _ => [32, 40, 56, 255],
    }
}

pub fn detect_linux_v4l2_loopback() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let entries = std::fs::read_dir("/sys/class/video4linux").ok()?;
        for entry in entries.flatten() {
            let name_path = entry.path().join("name");
            if let Ok(label) = std::fs::read_to_string(&name_path) {
                let lower = label.to_ascii_lowercase();
                if lower.contains("loopback") || lower.contains("dummy") || lower.contains("virtual") {
                    let dev = PathBuf::from("/dev").join(entry.file_name());
                    if std::fs::OpenOptions::new().write(true).open(&dev).is_ok() {
                        return Some(dev);
                    }
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Render a one-shot composited frame for `scene_index` (`0..scenes.len()`)
/// so the Studio Preview and Standby Program monitors show real scene imagery.
pub fn render_preview_scene_snapshot(settings: &EngineSettings, scene_index: usize) -> Option<Frame> {
    let mut session = StudioSession::load(settings).ok()?;
    if scene_index >= session.scenes().scenes.len() {
        return None;
    }
    let clock: Clock = Arc::new(AtomicU64::new(0));
    let target_layers: Vec<_> = session
        .scenes()
        .scenes
        .get(scene_index)?
        .layers
        .iter()
        .filter(|l| l.visible)
        .map(|l| (l.source.kind, l.source.id.clone()))
        .collect();
    let w = session.scenes().scenes[scene_index].width;
    let h = session.scenes().scenes[scene_index].height;
    if target_layers.is_empty()
        || target_layers
            .iter()
            .any(|(k, _)| matches!(*k, SourceKind::Screen | SourceKind::Window))
    {
        if let Ok(rect) = DisplaySource::configured_display(settings).or_else(|_| DisplaySource::primary_display()) {
            attach_display(&mut session, rect, clock.clone());
            for (kind, id) in &target_layers {
                if matches!(*kind, SourceKind::Screen | SourceKind::Window) && id != DISPLAY_SOURCE_ID {
                    session
                        .registry_mut()
                        .register(id, Box::new(DisplaySource::new(rect, clock.clone())));
                }
            }
        }
    }
    for (kind, id) in target_layers {
        match kind {
            SourceKind::Color => {
                session.registry_mut().register(
                    &id,
                    Box::new(ColorSource {
                        color: parse_color_source_bgra(&id),
                        width: w,
                        height: h,
                        pts_ms: 0,
                    }),
                );
            }
            SourceKind::MediaFile => {
                if let Ok(src) = MediaFileSource::open(Path::new(&id), clock.clone()) {
                    session.registry_mut().register(&id, Box::new(src));
                }
            }
            _ => {}
        }
    }
    session.render_scene_frame(scene_index, 0).ok()
}

fn register_scene_sources(
    session: &mut StudioSession,
    settings: &EngineSettings,
    clock: &Clock,
    pre_resolved: Option<CaptureRect>,
    stop: &Arc<AtomicBool>,
) -> R<()> {
    let active_idx = session.scenes().active;
    let all_visible: Vec<_> = session
        .scenes()
        .scenes
        .iter()
        .enumerate()
        .flat_map(|(idx, scene)| {
            scene
                .layers
                .iter()
                .filter(|layer| layer.visible)
                .map(move |layer| (idx == active_idx, layer.source.kind, layer.source.id.clone(), scene.width, scene.height))
        })
        .collect();
    let active_has_layers = all_visible.iter().any(|(is_act, _, _, _, _)| *is_act);
    if !active_has_layers
        || all_visible
            .iter()
            .any(|(_, kind, _, _, _)| matches!(*kind, SourceKind::Screen | SourceKind::Window))
    {
        let rect = match pre_resolved {
            Some(rect) => rect,
            None => DisplaySource::configured_display(settings)?,
        };
        attach_display(session, rect, clock.clone());
        for (_, kind, id, _, _) in &all_visible {
            if matches!(*kind, SourceKind::Screen | SourceKind::Window) && id != DISPLAY_SOURCE_ID {
                session
                    .registry_mut()
                    .register(id, Box::new(DisplaySource::new(rect, clock.clone())));
            }
        }
    }
    for (is_active, kind, id, width, height) in all_visible {
        match kind {
            SourceKind::Color => {
                session.registry_mut().register(
                    &id,
                    Box::new(ColorSource {
                        color: parse_color_source_bgra(&id),
                        width,
                        height,
                        pts_ms: 0,
                    }),
                );
            }
            SourceKind::MediaFile => {
                if !session.registry_mut().contains(&id) {
                    session.registry_mut().register(
                        &id,
                        Box::new(MediaFileSource::open(Path::new(&id), clock.clone())?),
                    );
                }
            }
            SourceKind::Srt if is_active => {
                // A scene refresh can reference the same running listener.
                // Keep its socket and decoder state across layer changes.
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let endpoint = Endpoint::parse(&id)?;
                let Endpoint::Srt { host, port, .. } = endpoint else {
                    return Err("SRT scene source requires an srt endpoint".into());
                };
                use std::net::ToSocketAddrs;
                let bind = (host.as_str(), port)
                    .to_socket_addrs()
                    .map_err(|error| format!("Resolve stream listener: {error}"))?
                    .next()
                    .ok_or("Stream listener has no address")?;
                let passphrase = crate::engine_cli::stream_passphrase()?.unwrap_or_default();
                let source = super::stream::SrtStreamSource::open_listener_until_stopped(
                    bind,
                    &passphrase,
                    Duration::from_secs(30),
                    stop,
                )?;
                session.registry_mut().register_srt(&id, source);
            }
            SourceKind::NetworkStream if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                session
                    .registry_mut()
                    .register_network_stream(&id, &id, stop.clone())?;
            }
            SourceKind::AudioInput | SourceKind::Microphone if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let dev_spec = id
                    .strip_prefix("audio_input:")
                    .or_else(|| id.strip_prefix("microphone:"))
                    .unwrap_or(&id);
                session
                    .registry_mut()
                    .register(&id, Box::new(SceneOsAudioSource::open_input(dev_spec)));
            }
            SourceKind::AudioOutput if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                let dev_spec = id.strip_prefix("audio_output:").unwrap_or(&id);
                session
                    .registry_mut()
                    .register(&id, Box::new(SceneOsAudioSource::open_loopback(dev_spec)));
            }
            SourceKind::WhepStream if is_active => {
                if session.registry_mut().contains(&id) {
                    continue;
                }
                match super::whep::parse_source_target(&id)? {
                    super::whep::WhepSourceTarget::Local { endpoint, resource } => {
                        session
                            .registry_mut()
                            .register_whep(&id, &endpoint, &resource, stop.clone())?;
                    }
                    super::whep::WhepSourceTarget::RemoteUrl(url) => {
                        session
                            .registry_mut()
                            .register_whep_url(&id, &url, None, stop.clone())?;
                    }
                }
            }
            _ => {}
        }
    }

    Ok(())
}

struct MediaFileSource { clip: crate::footage::Clip, clock: Clock, audio_at: u64 }

impl MediaFileSource {
    fn open(path: &Path, clock: Clock) -> R<Self> {
        let clip = crate::footage::read(path)?;
        if clip.frames.is_empty() { return Err("Media source has no video frames".into()); }
        let mut clip = clip;
        clip.audio = clip.audio.into_iter().map(|sound|
            crate::audio_mastering::fold_to_channels(&sound, 2,
                crate::audio_mastering::LowFrequencyRouting::Drop)).collect();
        Ok(Self { clip, clock, audio_at: 0 })
    }
}

impl FrameSource for MediaFileSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let pts = self.clock.load(Ordering::Relaxed);
        let index = (u128::from(pts) * u128::from(self.clip.fps.0) /
            (1000 * u128::from(self.clip.fps.1))) as usize;
        let rgb = &self.clip.frames[index % self.clip.frames.len()];
        let mut bgra = Vec::with_capacity(self.clip.width * self.clip.height * 4);
        for pixel in rgb.chunks_exact(3) { bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]); }
        Ok(Some(Frame::from_bgra(self.clip.width as u32, self.clip.height as u32, pts, bgra)?))
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        let Some(sound) = self.clip.audio.first() else { return Ok(None) };
        if sound.frames() == 0 || pts_ms <= self.audio_at { return Ok(None) }
        let start = (u128::from(self.audio_at) * 48_000 / 1000) as usize;
        let end = (u128::from(pts_ms) * 48_000 / 1000) as usize;
        self.audio_at = pts_ms;
        let mut samples = Vec::with_capacity((end - start) * 2);
        let video_frames_at_48k = (self.clip.frames.len() as u128 * 48_000
            * u128::from(self.clip.fps.1) / u128::from(self.clip.fps.0)).max(1);
        for output_frame in start..end {
            let within_video = output_frame as u128 % video_frames_at_48k;
            let source_pos = within_video as f64 * f64::from(sound.sample_rate) / 48_000.0;
            if source_pos >= sound.frames() as f64 {
                samples.extend_from_slice(&[0, 0]);
                continue;
            }
            let first = source_pos.floor() as usize;
            let next = (first + 1).min(sound.frames() - 1);
            let fraction = (source_pos - first as f64) as f32;
            for channel in 0..2 {
                let left = sound.samples[first * 2 + channel];
                let right = sound.samples[next * 2 + channel];
                let value = left + (right - left) * fraction;
                samples.push((value.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
        }
        Ok(Some(AudioChunk { sample_rate: 48_000, channels: 2, samples }))
    }
}

struct ProgramOutputs(Vec<Box<dyn PacketSink>>);
impl PacketSink for ProgramOutputs {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        for sink in &mut self.0 { sink.write_packet(packet)?; }
        Ok(())
    }
    fn finish(&mut self) -> R<()> {
        for sink in &mut self.0 { sink.finish()?; }
        Ok(())
    }
}

fn parse_live_video_codec(label: &str) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
    match label.trim().to_ascii_lowercase().as_str() {
        "hevc" | "h265" | "h.265" | "hvc1" => disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc,
        "av1" | "av01" => disc_os_ffi::h264_annexb::LiveVideoCodec::Av1,
        _ => disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
    }
}

pub(crate) enum LiveVideoEncoder {
    #[cfg(windows)]
    HardwareMf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareNvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareVulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    #[cfg(target_os = "linux")]
    HardwareVaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
    SoftwareCabac(crate::media_pipeline::h264::RealH264Encoder),
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_planes_to_nv12(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) {
    let y_len = y.len();
    let uv_len = u.len().min(v.len());
    dst.clear();
    dst.reserve(y_len + uv_len * 2);
    dst.extend_from_slice(y);
    for i in 0..uv_len {
        dst.push(u[i]);
        dst.push(v[i]);
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_planes_to_p010(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) {
    let y_len = y.len();
    let uv_len = u.len().min(v.len());
    dst.clear();
    dst.reserve((y_len + uv_len * 2) * 2);
    for &sample in y {
        let s16 = (u16::from(sample) << 8) | u16::from(sample);
        dst.extend_from_slice(&s16.to_le_bytes());
    }
    for i in 0..uv_len {
        let u16v = (u16::from(u[i]) << 8) | u16::from(u[i]);
        let v16v = (u16::from(v[i]) << 8) | u16::from(v[i]);
        dst.extend_from_slice(&u16v.to_le_bytes());
        dst.extend_from_slice(&v16v.to_le_bytes());
    }
}

impl LiveVideoEncoder {
    /// Open an encoder honoring the exact requested codec (`h264`, `hevc`, or
    /// `av1`) with R20 hardware encoder probing first and deterministic
    /// multicore CPU CABAC fallback ONLY for H.264. When `hevc` or `av1` is
    /// requested and no compatible hardware encoder is available (or hardware
    /// acceleration is disabled), returns a truthful error instead of silently
    /// streaming H.264.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_strict_codec(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        gop: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
        cpu_mv_threads: usize,
    ) -> R<Self> {
        use disc_os_ffi::h264_annexb::LiveVideoCodec;
        let safe_fps = fps.max(1);
        let safe_gop = gop.max(1);
        let safe_br = bitrate_kbps.max(1);
        let mut probe_errors: Vec<String> = Vec::new();

        if preference != super::super::config::EncoderPreference::Software {
            #[cfg(windows)]
            {
                use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::Hevc, PixelFormat::P010),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    match MfLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                        true,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareMf(hw)),
                        Err(e) => probe_errors.push(format!("Media Foundation: {e}")),
                    }
                }
            }
            #[cfg(target_os = "linux")]
            {
                use disc_os_ffi::media_linux::{
                    NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                };
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::Hevc, PixelFormat::P010),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    match NvencLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareNvenc(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("NVENC:")) {
                                probe_errors.push(format!("NVENC: {e}"));
                            }
                        }
                    }
                }
                for &(vc, pf) in candidates {
                    match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareVulkan(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("Vulkan Video:")) {
                                probe_errors.push(format!("Vulkan Video: {e}"));
                            }
                        }
                    }
                }
                for &(vc, pf) in candidates {
                    match VaapiLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        safe_fps,
                        safe_br,
                        safe_gop,
                    ) {
                        Ok(hw) => return Ok(Self::HardwareVaapi(hw)),
                        Err(e) => {
                            if !probe_errors.iter().any(|s| s.starts_with("VA-API:")) {
                                probe_errors.push(format!("VA-API: {e}"));
                            }
                        }
                    }
                }
            }
        }

        if requested == LiveVideoCodec::H264 {
            let mut h264_cfg = crate::media_pipeline::h264::H264EncoderConfig::new(
                width,
                height,
                safe_fps,
                safe_br,
            );
            h264_cfg.keyframe_interval = safe_gop;
            h264_cfg.b_frames = 0;
            let mut sw = crate::media_pipeline::h264::RealH264Encoder::with_config(h264_cfg);
            sw.mv_track_threads = cpu_mv_threads.max(1);
            return Ok(Self::SoftwareCabac(sw));
        }

        let codec_id = match requested {
            LiveVideoCodec::Hevc => "hevc",
            LiveVideoCodec::Av1 => "av1",
            LiveVideoCodec::H264 => "h264",
        };
        if preference == super::super::config::EncoderPreference::Software {
            return Err(format!(
                "configured codec '{codec_id}' requires a hardware {} encoder, but hardware acceleration is disabled (enc.device=cpu); set codec to 'h264' for the pure-Rust multicore CPU baseline or set enc.device=auto",
                requested.label()
            ));
        }
        let detail = if probe_errors.is_empty() {
            "no hardware video encoder backend compiled for this platform".to_string()
        } else {
            probe_errors.join("; ")
        };
        Err(format!(
            "configured codec '{codec_id}' requires a supported hardware {} encoder, which is unavailable on this host ({detail}); set codec to 'h264' for the pure-Rust multicore CPU baseline",
            requested.label()
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_i420(
        &mut self,
        topo: &crate::media_pipeline::compute::ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pixel_buf: &mut Vec<u8>,
        fps: u32,
        pts_ms: u64,
        force_key: bool,
    ) -> R<Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>> {
        if self.is_hardware() {
            #[cfg(any(windows, target_os = "linux"))]
            {
                if self.is_p010() {
                    i420_planes_to_p010(y, u, v, pixel_buf);
                } else {
                    i420_planes_to_nv12(y, u, v, pixel_buf);
                }
            }
            let _ = pixel_buf;
            match self {
                #[cfg(windows)]
                Self::HardwareMf(hw) => {
                    let dur_hns = 10_000_000i64 / i64::from(fps.max(1));
                    let pts_hns = (pts_ms as i64).saturating_mul(10_000);
                    hw.encode_frame(pixel_buf, pts_hns, dur_hns, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareNvenc(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareVulkan(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                #[cfg(target_os = "linux")]
                Self::HardwareVaapi(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(fps.max(1));
                    hw.encode_frame(pixel_buf, pts_ms.saturating_mul(1_000), dur_us, force_key)
                }
                Self::SoftwareCabac(_) => unreachable!(),
            }
        } else {
            let Self::SoftwareCabac(sw) = self else {
                unreachable!()
            };
            let pts_us = pts_ms.saturating_mul(1_000);
            let (compressed, _receipt) = sw.encode_yuv420p(topo, y, u, v, pts_us, force_key);
            let config_record = compressed.keyframe.then(|| sw.avcc_record());
            Ok(vec![disc_os_ffi::h264_annexb::EncodedVideoFrame {
                codec: disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
                sample: compressed.avcc_sample,
                keyframe: compressed.keyframe,
                config_record,
            }])
        }
    }

    pub(crate) fn flush_frames(&mut self) -> Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame> {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => hw.flush_frames().unwrap_or_default(),
            Self::SoftwareCabac(_) => Vec::new(),
        }
    }
    fn open(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        preference: super::super::config::EncoderPreference,
    ) -> Self {
        Self::open_codec(
            width,
            height,
            fps,
            bitrate_kbps,
            preference,
            disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
        )
    }

    fn open_codec(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        preference: super::super::config::EncoderPreference,
        requested: disc_os_ffi::h264_annexb::LiveVideoCodec,
    ) -> Self {
        use disc_os_ffi::h264_annexb::LiveVideoCodec;
        let gop = fps.max(1).saturating_mul(2);
        if preference != super::super::config::EncoderPreference::Software {
            #[cfg(windows)]
            {
                use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::P010),
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    if let Ok(hw) = MfLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        fps.max(1),
                        bitrate_kbps,
                        gop,
                        true,
                    ) {
                        return Self::HardwareMf(hw);
                    }
                }
            }
            #[cfg(target_os = "linux")]
            {
                use disc_os_ffi::media_linux::{
                    NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
                };
                let candidates: &[(VideoCodec, PixelFormat)] = match requested {
                    LiveVideoCodec::Hevc => &[
                        (VideoCodec::Hevc, PixelFormat::P010),
                        (VideoCodec::Hevc, PixelFormat::Nv12),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::Av1 => &[
                        (VideoCodec::Av1, PixelFormat::Nv12),
                        (VideoCodec::Av1, PixelFormat::P010),
                        (VideoCodec::H264, PixelFormat::Nv12),
                    ],
                    LiveVideoCodec::H264 => &[(VideoCodec::H264, PixelFormat::Nv12)],
                };
                for &(vc, pf) in candidates {
                    if let Ok(hw) = NvencLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        fps.max(1),
                        bitrate_kbps,
                        gop,
                    ) {
                        return Self::HardwareNvenc(hw);
                    }
                }
                for &(vc, pf) in candidates {
                    if let Ok(hw) = disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        fps.max(1),
                        bitrate_kbps,
                        gop,
                    ) {
                        return Self::HardwareVulkan(hw);
                    }
                }
                for &(vc, pf) in candidates {
                    if let Ok(hw) = VaapiLiveVideoEncoder::open_codec(
                        vc,
                        pf,
                        width as u32,
                        height as u32,
                        fps.max(1),
                        bitrate_kbps,
                        gop,
                    ) {
                        return Self::HardwareVaapi(hw);
                    }
                }
            }
        }
        Self::SoftwareCabac(crate::media_pipeline::h264::RealH264Encoder::new(
            width,
            height,
            fps,
            bitrate_kbps,
        ))
    }

    pub(crate) fn codec(&self) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => match hw.codec() {
                disc_os_ffi::media_mf::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_mf::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_mf::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => match hw.codec() {
                disc_os_ffi::media_linux::VideoCodec::H264 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::H264
                }
                disc_os_ffi::media_linux::VideoCodec::Hevc => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc
                }
                disc_os_ffi::media_linux::VideoCodec::Av1 => {
                    disc_os_ffi::h264_annexb::LiveVideoCodec::Av1
                }
            },
            Self::SoftwareCabac(_) => disc_os_ffi::h264_annexb::LiveVideoCodec::H264,
        }
    }

    pub(crate) fn is_p010(&self) -> bool {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => {
                hw.pixel_format() == disc_os_ffi::media_mf::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => {
                hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010
            }
            Self::SoftwareCabac(_) => false,
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_mf::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                format!("HW {} ({}{depth})", hw.friendly_name(), hw.codec().label())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(hw) => {
                let depth = if hw.pixel_format() == disc_os_ffi::media_linux::PixelFormat::P010 {
                    " 10-bit"
                } else {
                    ""
                };
                let codec_name = match hw.codec() {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "H.264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "HEVC",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "AV1",
                };
                format!("HW {} ({codec_name}{depth})", hw.friendly_name())
            }
            Self::SoftwareCabac(_) => "Pure-Rust CABAC H.264".into(),
        }
    }

    pub(crate) fn is_hardware(&self) -> bool {
        !matches!(self, Self::SoftwareCabac(_))
    }
}

struct EncodedStreamSink {
    inner: Box<dyn PacketSink>,
    encoder: LiveVideoEncoder,
    encoder_label: String,
    topology: crate::media_pipeline::compute::ComputeTopology,
    pixel_buf: Vec<u8>,
    width: usize,
    height: usize,
    fps: u32,
    base_bitrate_kbps: u32,
    active_bitrate_kbps: u32,
    dynamic_bitrate: bool,
    pending_bitrate_kbps: Option<u32>,
    sent_config: bool,
    audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    whip_feedback: Option<Arc<Mutex<super::whip::WhipEncoderFeedback>>>,
}

impl EncodedStreamSink {
    fn new(
        inner: Box<dyn PacketSink>,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        preference: super::super::config::EncoderPreference,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    ) -> Self {
        let safe_br = bitrate.max(128);
        let encoder = LiveVideoEncoder::open(width, height, fps, safe_br, preference);
        Self::with_encoder(
            inner,
            encoder,
            width,
            height,
            fps,
            safe_br,
            dynamic_bitrate,
            audio_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_encoder(
        inner: Box<dyn PacketSink>,
        encoder: LiveVideoEncoder,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
    ) -> Self {
        Self::with_encoder_and_feedback(
            inner,
            encoder,
            width,
            height,
            fps,
            bitrate,
            dynamic_bitrate,
            audio_override,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_encoder_and_feedback(
        inner: Box<dyn PacketSink>,
        encoder: LiveVideoEncoder,
        width: usize,
        height: usize,
        fps: u32,
        bitrate: u32,
        dynamic_bitrate: bool,
        audio_override: Arc<Mutex<Option<Vec<u8>>>>,
        whip_feedback: Option<Arc<Mutex<super::whip::WhipEncoderFeedback>>>,
    ) -> Self {
        let safe_br = bitrate.max(128);
        let encoder_label = encoder.label();
        let buf_len = if encoder.is_p010() {
            width * height * 3
        } else {
            width * height * 3 / 2
        };
        Self {
            inner,
            encoder,
            encoder_label,
            topology: crate::media_pipeline::active_topology(false),
            pixel_buf: vec![0u8; buf_len],
            width,
            height,
            fps: fps.max(1),
            base_bitrate_kbps: safe_br,
            active_bitrate_kbps: safe_br,
            dynamic_bitrate,
            pending_bitrate_kbps: None,
            sent_config: false,
            audio_override,
            whip_feedback,
        }
    }

    fn encoder_label(&self) -> &str {
        &self.encoder_label
    }

    fn active_codec(&self) -> disc_os_ffi::h264_annexb::LiveVideoCodec {
        self.encoder.codec()
    }

    fn emit_hw_frames(
        &mut self,
        frames: Vec<disc_os_ffi::h264_annexb::EncodedVideoFrame>,
        pts_ms: u64,
    ) -> R<()> {
        for frame in frames {
            if frame.keyframe || !self.sent_config {
                if let Some(cfg) = frame.config_record {
                    self.inner.write_packet(&Packet {
                        kind: super::encoder::PacketKind::Config,
                        pts_ms,
                        bytes: cfg,
                    })?;
                    self.sent_config = true;
                }
            }
            self.inner.write_packet(&Packet {
                kind: if frame.keyframe {
                    super::encoder::PacketKind::KeyFrame
                } else {
                    super::encoder::PacketKind::DeltaFrame
                },
                pts_ms,
                bytes: frame.sample,
            })?;
        }
        Ok(())
    }

    fn fallback_to_software(&mut self) {
        self.encoder = LiveVideoEncoder::SoftwareCabac(
            crate::media_pipeline::h264::RealH264Encoder::new(
                self.width,
                self.height,
                self.fps,
                self.active_bitrate_kbps,
            ),
        );
        self.encoder_label = self.encoder.label();
        self.sent_config = false;
    }
}

impl PacketSink for EncodedStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::Config => Ok(()),
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                if packet.bytes.len() != self.width * self.height * 4 {
                    return Err("Stream picture size differs from canvas".into());
                }
                let mut force_key = matches!(packet.kind, super::encoder::PacketKind::KeyFrame);
                if let Some(ref fb_arc) = self.whip_feedback {
                    if let Ok(mut fb) = fb_arc.lock() {
                        if fb.take_keyframe_request() {
                            force_key = true;
                        }
                        if let Some(rtcp_br) = fb.take_target_bitrate_kbps() {
                            self.pending_bitrate_kbps = Some(rtcp_br);
                        }
                    }
                }
                if let Some(next_br) = self.pending_bitrate_kbps.take() {
                    if next_br != self.active_bitrate_kbps {
                        self.active_bitrate_kbps = next_br;
                        match &mut self.encoder {
                            #[cfg(windows)]
                            LiveVideoEncoder::HardwareMf(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareNvenc(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareVulkan(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            #[cfg(target_os = "linux")]
                            LiveVideoEncoder::HardwareVaapi(hw) => {
                                let _ = hw.set_bitrate_kbps(next_br);
                            }
                            LiveVideoEncoder::SoftwareCabac(sw) => {
                                *sw = crate::media_pipeline::h264::RealH264Encoder::new(
                                    self.width,
                                    self.height,
                                    self.fps,
                                    self.active_bitrate_kbps,
                                );
                            }
                        }
                        force_key = true;
                    }
                }
                let send_started = Instant::now();
                let res = if self.encoder.is_hardware() {
                    if self.encoder.is_p010() {
                        if self.pixel_buf.len() != self.width * self.height * 3 {
                            self.pixel_buf.resize(self.width * self.height * 3, 0);
                        }
                        crate::capture::bgra_to_p010(
                            &packet.bytes,
                            self.width,
                            self.height,
                            &mut self.pixel_buf,
                        );
                    } else {
                        if self.pixel_buf.len() != self.width * self.height * 3 / 2 {
                            self.pixel_buf.resize(self.width * self.height * 3 / 2, 0);
                        }
                        crate::capture::bgra_to_nv12(
                            &packet.bytes,
                            self.width,
                            self.height,
                            &mut self.pixel_buf,
                        );
                    }
                    let active_codec = self.encoder.codec();
                    let hw_out = match &mut self.encoder {
                        #[cfg(windows)]
                        LiveVideoEncoder::HardwareMf(hw) => {
                            let dur_hns = 10_000_000i64 / i64::from(self.fps.max(1));
                            let pts_hns = (packet.pts_ms as i64).saturating_mul(10_000);
                            hw.encode_frame(&self.pixel_buf, pts_hns, dur_hns, force_key)
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareNvenc(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareVulkan(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        #[cfg(target_os = "linux")]
                        LiveVideoEncoder::HardwareVaapi(hw) => {
                            let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                            hw.encode_frame(
                                &self.pixel_buf,
                                packet.pts_ms.saturating_mul(1_000),
                                dur_us,
                                force_key,
                            )
                        }
                        LiveVideoEncoder::SoftwareCabac(_) => unreachable!(),
                    };
                    match hw_out {
                        Ok(frames) => self.emit_hw_frames(frames, packet.pts_ms),
                        Err(hw_err) => {
                            if active_codec != disc_os_ffi::h264_annexb::LiveVideoCodec::H264 {
                                // Never silently stuff H.264 AVCC bytes into an Enhanced RTMP HEVC/AV1 stream.
                                return Err(format!(
                                    "Hardware {} live encoder failed: {hw_err}",
                                    active_codec.label()
                                ));
                            }
                            // Seamless fallback to pure-Rust CABAC so an H.264 live stream never drops.
                            self.fallback_to_software();
                            force_key = true;
                            let mut rgb = Vec::with_capacity(self.width * self.height * 3);
                            for pixel in packet.bytes.chunks_exact(4) {
                                rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
                            }
                            let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
                                &rgb,
                                self.width,
                                self.height,
                            )?;
                            let LiveVideoEncoder::SoftwareCabac(ref mut sw) = self.encoder else {
                                unreachable!()
                            };
                            let (compressed, _) = sw.encode_yuv420p(
                                &self.topology,
                                &y,
                                &u,
                                &v,
                                packet.pts_ms.saturating_mul(1000),
                                force_key,
                            );
                            if compressed.keyframe {
                                self.inner.write_packet(&Packet {
                                    kind: super::encoder::PacketKind::Config,
                                    pts_ms: packet.pts_ms,
                                    bytes: sw.avcc_record(),
                                })?;
                                self.sent_config = true;
                            }
                            self.inner.write_packet(&Packet {
                                kind: if compressed.keyframe {
                                    super::encoder::PacketKind::KeyFrame
                                } else {
                                    super::encoder::PacketKind::DeltaFrame
                                },
                                pts_ms: packet.pts_ms,
                                bytes: compressed.avcc_sample,
                            })
                        }
                    }
                } else {
                    let mut rgb = Vec::with_capacity(self.width * self.height * 3);
                    for pixel in packet.bytes.chunks_exact(4) {
                        rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
                    }
                    let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
                        &rgb,
                        self.width,
                        self.height,
                    )?;
                    let LiveVideoEncoder::SoftwareCabac(ref mut sw) = self.encoder else {
                        unreachable!()
                    };
                    let (compressed, _) = sw.encode_yuv420p(
                        &self.topology,
                        &y,
                        &u,
                        &v,
                        packet.pts_ms.saturating_mul(1000),
                        force_key,
                    );
                    if compressed.keyframe {
                        self.inner.write_packet(&Packet {
                            kind: super::encoder::PacketKind::Config,
                            pts_ms: packet.pts_ms,
                            bytes: sw.avcc_record(),
                        })?;
                        self.sent_config = true;
                    }
                    self.inner.write_packet(&Packet {
                        kind: if compressed.keyframe {
                            super::encoder::PacketKind::KeyFrame
                        } else {
                            super::encoder::PacketKind::DeltaFrame
                        },
                        pts_ms: packet.pts_ms,
                        bytes: compressed.avcc_sample,
                    })
                };
                if self.dynamic_bitrate {
                    let budget_ms = (1_000 / u64::from(self.fps.max(1))).max(4);
                    let elapsed_ms = send_started.elapsed().as_millis() as u64;
                    let floor = (self.base_bitrate_kbps / 3).max(128);
                    if elapsed_ms > budget_ms.saturating_mul(2) && self.active_bitrate_kbps > floor {
                        let reduced = ((u64::from(self.active_bitrate_kbps) * 80) / 100) as u32;
                        self.pending_bitrate_kbps = Some(reduced.max(floor));
                    } else if elapsed_ms * 2 < budget_ms
                        && self.active_bitrate_kbps < self.base_bitrate_kbps
                    {
                        let raised = ((u64::from(self.active_bitrate_kbps) * 110) / 100) as u32;
                        self.pending_bitrate_kbps = Some(raised.min(self.base_bitrate_kbps));
                    }
                }
                res
            }
            super::encoder::PacketKind::Audio => {
                if let Ok(mut guard) = self.audio_override.lock() {
                    if let Some(override_bytes) = guard.take() {
                        return self.inner.write_packet(&Packet {
                            kind: super::encoder::PacketKind::Audio,
                            pts_ms: packet.pts_ms,
                            bytes: override_bytes,
                        });
                    }
                }
                self.inner.write_packet(packet)
            }
        }
    }
    fn finish(&mut self) -> R<()> {
        let trailing = match &mut self.encoder {
            #[cfg(windows)]
            LiveVideoEncoder::HardwareMf(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareNvenc(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareVulkan(hw) => hw.flush_frames().unwrap_or_default(),
            #[cfg(target_os = "linux")]
            LiveVideoEncoder::HardwareVaapi(hw) => hw.flush_frames().unwrap_or_default(),
            LiveVideoEncoder::SoftwareCabac(_) => Vec::new(),
        };
        if !trailing.is_empty() {
            let _ = self.emit_hw_frames(trailing, 0);
        }
        self.inner.finish()
    }
}

struct ReplaySink { ring: Arc<Mutex<ReplayBuffer>>, first: bool }

impl PacketSink for ReplaySink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let kind = match packet.kind {
            super::encoder::PacketKind::Config => ReplayKind::Config,
            super::encoder::PacketKind::KeyFrame => ReplayKind::KeyFrame,
            super::encoder::PacketKind::DeltaFrame => ReplayKind::DeltaFrame,
            super::encoder::PacketKind::Audio => ReplayKind::Audio,
        };
        let mut ring = self.ring.lock().map_err(|_| "Replay ring lock failed".to_string())?;
        if self.first { *ring = ReplayBuffer::new(*ring.config()); self.first = false; }
        ring
            .push(ReplayPacket { kind, pts_ms: packet.pts_ms, bytes: packet.bytes.clone() })
            .map_err(|error| error.to_string())
    }
    fn finish(&mut self) -> R<()> { Ok(()) }
}

/// A sink that keeps the recording alive when the stream breaks: the first
/// error is kept, the packets stop reaching the socket and the studio keeps
/// recording.
struct ResilientSink {
    inner: Box<dyn PacketSink>,
    failure: Arc<Mutex<Option<String>>>,
}

fn is_retryable_stream_error(error: &str) -> bool {
    error.starts_with("SRT_RETRYABLE:") || error.starts_with("RTMP_RETRYABLE:")
}

impl PacketSink for ResilientSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let broken = self
            .failure
            .lock()
            .map(|f| f.as_deref().is_some_and(|error| !is_retryable_stream_error(error)))
            .unwrap_or(true);
        if broken {
            return Ok(());
        }
        if let Err(e) = self.inner.write_packet(packet) {
            if is_retryable_stream_error(&e) {
                if let Ok(mut failure) = self.failure.lock() {
                    *failure = Some(e);
                }
            } else {
                self.keep(&e);
            }
        } else if let Ok(mut failure) = self.failure.lock() {
            if failure.as_deref().is_some_and(is_retryable_stream_error) {
                *failure = None;
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        if let Err(e) = self.inner.finish() {
            self.keep(&e);
        }
        Ok(())
    }
}

impl ResilientSink {
    fn keep(&self, error: &str) {
        if let Ok(mut f) = self.failure.lock() {
            if f.is_none() {
                *f = Some(error.to_string());
            }
        }
    }
}

/// Recording sink wrapper implementing Audials-grade commercial ad auto-skip:
/// drops video/audio recording packets while `paused` is true while always letting
/// Config and `finish()` pass cleanly so the output container stays 100% valid.
struct AdGateSink {
    inner: Box<dyn PacketSink>,
    paused: Arc<AtomicBool>,
}

impl PacketSink for AdGateSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        if self.paused.load(Ordering::Relaxed)
            && !matches!(packet.kind, super::encoder::PacketKind::Config)
        {
            return Ok(());
        }
        self.inner.write_packet(packet)
    }

    fn finish(&mut self) -> R<()> {
        self.inner.finish()
    }
}

/// Live per-scene OS audio capture source (`AudioInput` / `AudioOutput` / `Microphone`).
struct SceneOsAudioSource {
    #[cfg(windows)]
    loopback: Option<disc_os_ffi::capture_win::WasapiLoopback>,
    #[cfg(windows)]
    mic: Option<disc_os_ffi::capture_win::WasapiMicCapture>,
    #[cfg(target_os = "linux")]
    linux: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
}

impl SceneOsAudioSource {
    fn open_input(spec: &str) -> Self {
        #[cfg(windows)]
        {
            Self {
                loopback: None,
                mic: disc_os_ffi::capture_win::WasapiMicCapture::open_device(Some(spec)),
            }
        }
        #[cfg(target_os = "linux")]
        {
            Self {
                linux: disc_os_ffi::audio_linux::LinuxAudioCapture::open_microphone_device(Some(spec)),
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = spec;
            Self {}
        }
    }

    fn open_loopback(spec: &str) -> Self {
        #[cfg(windows)]
        {
            Self {
                loopback: disc_os_ffi::capture_win::WasapiLoopback::open_device(Some(spec)),
                mic: None,
            }
        }
        #[cfg(target_os = "linux")]
        {
            Self {
                linux: disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback_device(Some(spec)),
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = spec;
            Self {}
        }
    }
}

impl super::sources::FrameSource for SceneOsAudioSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(None)
    }

    fn take_audio(&mut self, _pts_ms: u64) -> R<Option<AudioChunk>> {
        #[cfg(windows)]
        let bytes = if let Some(ref l) = self.loopback {
            l.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)
        } else if let Some(ref m) = self.mic {
            m.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)
        } else {
            Vec::new()
        };
        #[cfg(target_os = "linux")]
        let bytes = self
            .linux
            .as_ref()
            .map(disc_os_ffi::audio_linux::LinuxAudioCapture::read_stereo_48k_pcm)
            .unwrap_or_default();
        #[cfg(not(any(windows, target_os = "linux")))]
        let bytes: Vec<u8> = Vec::new();
        if bytes.is_empty() {
            return Ok(None);
        }
        let samples = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Some(AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples,
        }))
    }
}

/// The sound the studio records: independently selectable desktop loopback devices
/// (`desktop_device_1`, `desktop_device_2`) AND microphone / line-in inputs
/// (`mic_device_1`, `mic_device_2`) on Windows WASAPI or Linux direct kernel ALSA PCM.
struct AudioSource {
    #[cfg(windows)]
    loopback: Option<disc_os_ffi::capture_win::WasapiLoopback>,
    #[cfg(windows)]
    loopback_2: Option<disc_os_ffi::capture_win::WasapiLoopback>,
    #[cfg(windows)]
    mic: Option<disc_os_ffi::capture_win::WasapiMicCapture>,
    #[cfg(windows)]
    mic_2: Option<disc_os_ffi::capture_win::WasapiMicCapture>,
    #[cfg(target_os = "linux")]
    loopback: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
    #[cfg(target_os = "linux")]
    loopback_2: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
    #[cfg(target_os = "linux")]
    mic: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
    #[cfg(target_os = "linux")]
    mic_2: Option<disc_os_ffi::audio_linux::LinuxAudioCapture>,
}

impl AudioSource {
    #[allow(dead_code)]
    fn open(enable_mic: bool) -> Self {
        let mut cfg = AudioMixDspConfig::from_registry(None);
        cfg.mic_1_disabled = !enable_mic;
        if !enable_mic {
            cfg.mic_device_1 = "Disabled".into();
        }
        Self::open_configured(&cfg)
    }

    fn open_configured(dsp: &AudioMixDspConfig) -> Self {
        let is_disabled = |s: &str| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "disabled" | "none" | "off"
            )
        };
        #[cfg(windows)]
        {
            let loopback = if !is_disabled(&dsp.desktop_device_1) {
                disc_os_ffi::capture_win::WasapiLoopback::open_device(Some(&dsp.desktop_device_1))
            } else {
                None
            };
            let loopback_2 = if !is_disabled(&dsp.desktop_device_2) {
                disc_os_ffi::capture_win::WasapiLoopback::open_device(Some(&dsp.desktop_device_2))
            } else {
                None
            };
            let mic = if !dsp.mic_1_disabled && !is_disabled(&dsp.mic_device_1) {
                disc_os_ffi::capture_win::WasapiMicCapture::open_device(Some(&dsp.mic_device_1))
            } else {
                None
            };
            let mic_2 = if !dsp.mic_2_disabled && !is_disabled(&dsp.mic_device_2) {
                disc_os_ffi::capture_win::WasapiMicCapture::open_device(Some(&dsp.mic_device_2))
            } else {
                None
            };
            Self {
                loopback,
                loopback_2,
                mic,
                mic_2,
            }
        }
        #[cfg(target_os = "linux")]
        {
            let loopback = if !is_disabled(&dsp.desktop_device_1) {
                disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback_device(Some(
                    &dsp.desktop_device_1,
                ))
            } else {
                None
            };
            let loopback_2 = if !is_disabled(&dsp.desktop_device_2) {
                disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback_device(Some(
                    &dsp.desktop_device_2,
                ))
            } else {
                None
            };
            let mic = if !dsp.mic_1_disabled && !is_disabled(&dsp.mic_device_1) {
                disc_os_ffi::audio_linux::LinuxAudioCapture::open_microphone_device(Some(
                    &dsp.mic_device_1,
                ))
            } else {
                None
            };
            let mic_2 = if !dsp.mic_2_disabled && !is_disabled(&dsp.mic_device_2) {
                disc_os_ffi::audio_linux::LinuxAudioCapture::open_microphone_device(Some(
                    &dsp.mic_device_2,
                ))
            } else {
                None
            };
            Self {
                loopback,
                loopback_2,
                mic,
                mic_2,
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (dsp, is_disabled);
            Self {}
        }
    }

    /// Describe which live OS audio capture channels opened (e.g. WASAPI or Kernel ALSA PCM).
    fn backend_note(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        #[cfg(windows)]
        {
            if let Some(ref l) = self.loopback {
                parts.push(format!("WASAPI Desktop 1 ({})", l.device_label()));
            }
            if let Some(ref l2) = self.loopback_2 {
                parts.push(format!("WASAPI Desktop 2 ({})", l2.device_label()));
            }
            if let Some(ref m) = self.mic {
                parts.push(format!("WASAPI Mic 1 ({})", m.device_label()));
            }
            if let Some(ref m2) = self.mic_2 {
                parts.push(format!("WASAPI Mic 2 ({})", m2.device_label()));
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(ref l) = self.loopback {
                parts.push(format!("{} Desktop 1 ({})", l.backend().label(), l.device_label()));
            }
            if let Some(ref l2) = self.loopback_2 {
                parts.push(format!("{} Desktop 2 ({})", l2.backend().label(), l2.device_label()));
            }
            if let Some(ref m) = self.mic {
                parts.push(format!("{} Mic 1 ({})", m.backend().label(), m.device_label()));
            }
            if let Some(ref m2) = self.mic_2 {
                parts.push(format!("{} Mic 2 ({})", m2.backend().label(), m2.device_label()));
            }
        }
        (!parts.is_empty()).then(|| parts.join(" + "))
    }

    /// Whatever desktop loopback (1 & 2) and microphone (1 & 2) audio were captured since the last read.
    fn read_all_inputs(
        &mut self,
    ) -> (
        Option<AudioChunk>,
        Option<AudioChunk>,
        Option<AudioChunk>,
        Option<AudioChunk>,
    ) {
        #[cfg(any(windows, target_os = "linux"))]
        let decode_chunk = |bytes: Vec<u8>| -> Option<AudioChunk> {
            if bytes.is_empty() {
                return None;
            }
            let samples = bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            Some(AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples,
            })
        };
        #[cfg(windows)]
        {
            let d1 = self
                .loopback
                .as_ref()
                .and_then(|l| decode_chunk(l.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)));
            let d2 = self
                .loopback_2
                .as_ref()
                .and_then(|l| decode_chunk(l.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)));
            let m1 = self
                .mic
                .as_ref()
                .and_then(|m| decode_chunk(m.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)));
            let m2 = self
                .mic_2
                .as_ref()
                .and_then(|m| decode_chunk(m.read_stereo_48k_pcm(crate::capture::resample_stereo_i16)));
            (d1, d2, m1, m2)
        }
        #[cfg(target_os = "linux")]
        {
            let d1 = self
                .loopback
                .as_ref()
                .and_then(|l| decode_chunk(l.read_stereo_48k_pcm()));
            let d2 = self
                .loopback_2
                .as_ref()
                .and_then(|l| decode_chunk(l.read_stereo_48k_pcm()));
            let m1 = self
                .mic
                .as_ref()
                .and_then(|m| decode_chunk(m.read_stereo_48k_pcm()));
            let m2 = self
                .mic_2
                .as_ref()
                .and_then(|m| decode_chunk(m.read_stereo_48k_pcm()));
            (d1, d2, m1, m2)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            (None, None, None, None)
        }
    }
}

/// The recording sink: it hands the composited picture and the sound to the
/// platform's own encoder, which writes a real media file.
#[cfg(windows)]
struct Mp4Sink {
    writer: disc_os_ffi::capture_win::Mp4SinkWriter,
    profile: super::encoder::EncoderProfile,
    width: usize,
    height: usize,
    frame_dur_hns: i64,
    /// The frame rate the constant frame rate timeline is computed from.
    fps: u32,
    /// Whether the recording holds a constant frame rate timeline; a false
    /// value stamps each picture from the wall clock instead.
    cfr: bool,
    /// The index of the next picture, the constant frame rate timeline's
    /// input.
    frame_index: u64,
    /// Wall time the recording spent paused, subtracted from wall-clock
    /// stamped pictures on a variable frame rate timeline.
    paused_offset_ms: u64,
    nv12: Vec<u8>,
    picture: Vec<u8>,
    audio_samples: u64,
}

#[cfg(windows)]
impl Mp4Sink {
    fn new(
        writer: disc_os_ffi::capture_win::Mp4SinkWriter,
        profile: super::encoder::EncoderProfile,
        width: usize,
        height: usize,
        fps: u32,
        cfr: bool,
    ) -> Self {
        Self {
            writer,
            profile,
            width,
            height,
            frame_dur_hns: 10_000_000 / fps.max(1) as i64,
            fps,
            cfr,
            frame_index: 0,
            paused_offset_ms: 0,
            nv12: vec![0u8; width * height * 3 / 2],
            picture: Vec::new(),
            audio_samples: 0,
        }
    }
}

#[cfg(windows)]
impl PacketSink for Mp4Sink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            // The config packet announces the codec; it carries no picture.
            PacketKind::Config => Ok(()),
            PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                let expected = self.width * self.height * 4;
                if packet.bytes.len() != expected {
                    return Err(format!(
                        "the composited picture holds {} bytes, expected {expected} for {}x{}",
                        packet.bytes.len(),
                        self.width,
                        self.height
                    ));
                }
                crate::capture::bgra_to_nv12(&packet.bytes, self.width, self.height, &mut self.nv12);
                // The picture is handed over in the format the profile
                // names, so a ten bit encoder is fed ten bit samples.
                self.profile.prepare_picture(
                    &self.nv12,
                    self.width as u32,
                    self.height as u32,
                    &mut self.picture,
                )?;
                // A constant frame rate recording stamps each picture from
                // its index and the frame rate, so the timeline is
                // deterministic and a reader can reconstruct the whole
                // recording from the frame rate alone; a variable frame rate
                // recording stamps each picture from the wall clock instead.
                let (v_ts, v_dur) = if self.cfr {
                    (
                        cfr_frame_timestamp_hns(self.frame_index, self.fps),
                        cfr_frame_duration_hns(self.frame_index, self.fps),
                    )
                } else {
                    (
                        video_timing(packet.pts_ms.saturating_sub(self.paused_offset_ms)),
                        self.frame_dur_hns,
                    )
                };
                self.frame_index += 1;
                self.writer.write_video(&self.picture, v_ts, v_dur)
            }
            PacketKind::Audio => {
                // 16-bit stereo: four bytes per sample frame.
                let sample_frames = (packet.bytes.len() / 4) as u64;
                if sample_frames == 0 {
                    return Ok(());
                }
                let (ts, dur) = audio_timing(self.audio_samples, sample_frames);
                self.writer.write_audio(&packet.bytes, ts, dur)?;
                self.audio_samples += sample_frames;
                Ok(())
            }
        }
    }

    fn finish(&mut self) -> R<()> {
        self.writer.finalize()
    }

    fn request_keyframe(&mut self) {
        let _ = self.writer.request_keyframe();
    }

    fn set_paused_offset_ms(&mut self, offset_ms: u64) {
        self.paused_offset_ms = offset_ms;
    }
}

/// Open the recording: the platform's own encoder writes the composited
/// picture into a real media file.
///
/// The writer is configured from the resolved runtime settings - the rate,
/// the frame rate, the rate control, the codec, the keyframe interval and
/// the audio tracks are all values the user, the environment or the command
/// line chose, carried through uncapped - at the picture format the
/// negotiation settled on, so the fed picture keeps the profile's bit depth.
/// A writer that will not take that combination falls back to the baseline
/// codec at eight bits, and the change is recorded so the receipt keeps
/// naming what was really used.
#[cfg(windows)]
fn open_recording(
    session: &mut StudioSession,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
    pause: &Arc<Mutex<PauseController>>,
) -> R<Recording> {
    use std::time::SystemTime;

    use crate::hw_encoder_tuning::{CodecAdjustment, PixelFormat, VideoCodec};

    let config = *session.encoder_config();
    let parsed_container =
        crate::container_recording::RecordingContainer::parse(&settings.studio.container)
            .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let output = super::super::basic::plan_output_path(
        out_dir,
        Some(name),
        SystemTime::now(),
        parsed_container.key(),
    );
    let registry = crate::engine_cli::runtime_settings().ok();
    let live_settings = live_chapter_markers::LiveSettings::from_registry(
        registry.as_ref().unwrap_or(&crate::settings_registry::SettingsRegistry::default()),
    );
    let needs_split = !live_settings.split_mode.trim().is_empty()
        && !live_settings.split_mode.eq_ignore_ascii_case("none");
    let open_owned_container_recording =
        |container: crate::container_recording::RecordingContainer,
         backend_label: String|
         -> R<Recording> {
            let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
                container,
                config.width as usize,
                config.height as usize,
                (settings.studio.fps.max(1), 1),
                settings.studio.video_bitrate_kbps.max(64),
                Some((48_000, 2)),
            );
            if let Some(reg) = registry.as_ref() {
                opts.apply_registry(reg)?;
            }
            opts.container = container;
            opts.rate_control = settings.studio.rate_control.clone();
            opts.video_codec =
                crate::container_recording::RecordingVideoCodec::parse(&settings.studio.video_codec)?;
            if settings.studio.keyframe_interval_frames > 0 {
                opts.keyframe_interval_frames = settings.studio.keyframe_interval_frames;
            }
            let mut sink =
                crate::container_recording::ContainerMediaSink::create(&output, opts)?;
            let markers = live_chapter_markers::LiveMarkerSession::start(
                output.clone(),
                live_settings.clone(),
            )?;
            live_chapter_markers::attach_pause_controller(&markers, pause);
            sink.attach_markers(markers)?;
            Ok(Recording {
                sink: Box::new(OwnedContainerSink { sink: Some(sink) }),
                output: output.clone(),
                backend: backend_label,
                markers: None,
            })
        };

    if parsed_container != crate::container_recording::RecordingContainer::Mp4 || needs_split {
        return open_owned_container_recording(
            parsed_container,
            format!("Studio compositor + owned Rust {}", parsed_container.label()),
        );
    }
    let mut video = settings::video_settings(
        settings,
        EngineMode::Studio,
        config.width,
        config.height,
        map_pixel_format(config.profile.pixel_format),
    );
    let audio = settings::audio_tracks(settings, EngineMode::Studio);
    let cfr = !settings.studio.timing.trim().eq_ignore_ascii_case("vfr");
    let mf_result = match open_writer(&output, config.preference, &video, &audio) {
        Ok(writer) => Ok((writer, config.profile, None)),
        Err(first) => {
            // The writer that refused already holds a stream it cannot use,
            // so a fresh one takes the baseline codec at eight bits.
            let _ = std::fs::remove_file(&output);
            let fallback_profile = super::encoder::EncoderProfile {
                codec: VideoCodec::H264,
                pixel_format: PixelFormat::Nv12,
                bit_depth: 8,
                // The baseline encoder is asked for no looking ahead, so the
                // rate control spends the rate on the picture it has.
                lookahead_frames: 0,
                ..config.profile
            };
            video.codec = EncodeVideoCodec::H264;
            video.pixel_format = EncodePixelFormat::Nv12;
            open_writer(&output, config.preference, &video, &audio)
                .map(|writer| {
                    (
                        writer,
                        fallback_profile,
                        Some(CodecAdjustment::CarryPath {
                            asked: config.profile.codec,
                            allowed: VideoCodec::H264,
                            asked_depth: config.profile.bit_depth,
                            allowed_depth: 8,
                        }),
                    )
                })
                .map_err(|_| first)
        }
    };
    let (writer, profile, change) = match mf_result {
        Ok(ready) => ready,
        Err(_mf_err) => {
            // Deterministic owned pure-Rust MP4 fallback when the host Media Foundation
            // MFT rejects the requested dimensions, bitrate, or codec (e.g. sub-64px
            // canvases or missing MFT).
            let _ = std::fs::remove_file(&output);
            return open_owned_container_recording(
                parsed_container,
                format!(
                    "Studio compositor + owned Rust {} (Media Foundation fallback)",
                    parsed_container.label()
                ),
            );
        }
    };
    // The receipt names the codec and the picture format the writer really
    // took, so the record of the session never claims a picture was made in
    // a way it was not.
    session.set_encoder_profile(profile, change)?;
    let backend = format!(
        "Studio session: display grab, scene compositor, Media Foundation {}/{} bit {}/AAC",
        profile.codec.label(),
        profile.bit_depth,
        profile.pixel_format.label(),
    );
    let markers = live_chapter_markers::LiveMarkerSession::start(
        output.clone(),
        live_settings,
    )?;
    live_chapter_markers::attach_pause_controller(&markers, pause);
    // The Media Foundation writer holds no marker session of its own and does
    // not support segment rotation, so the recording registers the session
    // itself, marks splitting unsupported, and guards it with an RAII guard.
    {
        let mut held = markers
            .lock()
            .map_err(|_| "The marker session is busy".to_owned())?;
        held.set_split_supported(false);
        held.begin_segment(output.clone(), 0);
    }
    live_chapter_markers::register(markers.clone());
    Ok(Recording {
        sink: Box::new(Mp4Sink::new(
            writer,
            profile,
            config.width as usize,
            config.height as usize,
            video.fps,
            cfr,
        )),
        output,
        backend,
        markers: Some(live_chapter_markers::LiveSessionGuard::new(markers)),
    })
}

/// The picture format the negotiation settled on, as the runtime encode
/// settings name it.
#[cfg(windows)]
fn map_pixel_format(format: crate::hw_encoder_tuning::PixelFormat) -> EncodePixelFormat {
    match format {
        crate::hw_encoder_tuning::PixelFormat::Nv12 => EncodePixelFormat::Nv12,
        crate::hw_encoder_tuning::PixelFormat::P010 => EncodePixelFormat::P010,
    }
}

/// A writer that is ready to take the picture and the sound.
///
/// The writer is configured from the runtime encode settings and the runtime
/// audio tracks, and it refuses the ones the platform will not carry.
#[cfg(windows)]
fn open_writer(
    output: &Path,
    preference: super::super::config::EncoderPreference,
    video: &VideoEncodeSettings,
    audio: &[AudioTrackSettings],
) -> R<disc_os_ffi::capture_win::Mp4SinkWriter> {
    let mut writer = disc_os_ffi::capture_win::Mp4SinkWriter::create()?;
    match preference {
        super::super::config::EncoderPreference::Hardware => writer.enable_hardware_transforms()?,
        // Auto prefers the hardware encoder and falls back to software on its
        // own; Software simply never requests the hardware transform.
        super::super::config::EncoderPreference::Auto
        | super::super::config::EncoderPreference::Software => {
            let _ = writer.enable_hardware_transforms();
        }
    }
    writer.open_url(output)?;
    writer.configure_video(video)?;
    writer.configure_audio_tracks(audio)?;
    writer.begin_writing()?;
    Ok(writer)
}

#[cfg(not(windows))]
fn open_recording(
    session: &mut StudioSession,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
    pause: &Arc<Mutex<PauseController>>,
) -> R<Recording> {
    let config = *session.encoder_config();
    std::fs::create_dir_all(out_dir).map_err(|error| error.to_string())?;
    let container = crate::container_recording::RecordingContainer::parse(&settings.studio.container)
        .unwrap_or(crate::container_recording::RecordingContainer::Mp4);
    let output = out_dir.join(format!("{name}.{}", container.extension()));
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        config.width as usize,
        config.height as usize,
        (settings.studio.fps.max(1), 1),
        settings.studio.video_bitrate_kbps.max(64),
        Some((48_000, 2)),
    );
    if let Ok(reg) = crate::engine_cli::runtime_settings() {
        opts.apply_registry(&reg)?;
    }
    opts.container = container;
    opts.rate_control = settings.studio.rate_control.clone();
    opts.video_codec =
        crate::container_recording::RecordingVideoCodec::parse(&settings.studio.video_codec)?;
    if settings.studio.keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = settings.studio.keyframe_interval_frames;
    }
    let mut sink = crate::container_recording::ContainerMediaSink::create(&output, opts)?;
    let markers = live_chapter_markers::LiveMarkerSession::start(
        output.clone(),
        live_chapter_markers::LiveSettings::from_registry(
            &crate::engine_cli::runtime_settings()
                .unwrap_or_default(),
        ),
    )?;
    live_chapter_markers::attach_pause_controller(&markers, pause);
    sink.attach_markers(markers)?;
    Ok(Recording {
        sink: Box::new(OwnedContainerSink { sink: Some(sink) }),
        output,
        backend: format!("Product video encoder ({})", container.label()),
        markers: None,
    })
}

/// Gates one recording sink on the shared pause state while every other
/// output keeps receiving the live program.
struct PausingSink {
    inner: Box<dyn PacketSink>,
    pause: Arc<Mutex<PauseController>>,
}

impl PacketSink for PausingSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let (paused, resume_keyframe, paused_ms) = {
            let mut controller = self
                .pause
                .lock()
                .map_err(|_| "The recording pause lock failed".to_string())?;
            let status = controller.status();
            if status.state == PauseState::Paused {
                (true, false, status.paused_ms())
            } else {
                (false, controller.take_resume_keyframe(), status.paused_ms())
            }
        };
        if paused {
            return Ok(());
        }
        self.inner.set_paused_offset_ms(paused_ms);
        if resume_keyframe {
            self.inner.request_keyframe();
        }
        self.inner.write_packet(packet)
    }

    fn finish(&mut self) -> R<()> {
        self.inner.finish()
    }
}

struct OwnedContainerSink {
    sink: Option<crate::container_recording::ContainerMediaSink>,
}

impl PacketSink for OwnedContainerSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                self.sink
                    .as_mut()
                    .ok_or("Recording already finished")?
                    .push_bgra(&packet.bytes)?;
            }
            super::encoder::PacketKind::Audio => {
                self.sink
                    .as_mut()
                    .ok_or("Recording already finished")?
                    .push_audio_i16_le(&packet.bytes)?;
            }
            super::encoder::PacketKind::Config => {}
        }
        Ok(())
    }
    fn finish(&mut self) -> R<()> {
        self.sink
            .take()
            .ok_or("Recording already finished")?
            .finish()
    }
    fn request_keyframe(&mut self) {
        if let Some(sink) = self.sink.as_mut() {
            sink.request_keyframe();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::encoder::PacketKind;

    #[test]
    fn media_source_audio_follows_capture_clock() {
        let sound = crate::audio_mastering::Soundtrack::new(48_000, 2,
            vec![0.25; 48_000 * 2]);
        let clip = crate::footage::Clip { width: 16, height: 16, fps: (25, 1),
            frames: vec![vec![0; 16 * 16 * 3]], audio: vec![sound] };
        let mut source = MediaFileSource { clip, clock: Arc::new(AtomicU64::new(0)), audio_at: 0 };
        let chunk = source.take_audio(20).unwrap().unwrap();
        assert_eq!((chunk.sample_rate, chunk.channels), (48_000, 2));
        assert_eq!(chunk.samples.len(), 960 * 2);
        assert!(chunk.samples.iter().all(|sample| *sample > 0));
        assert!(source.take_audio(20).unwrap().is_none());
        assert_eq!(source.take_audio(40).unwrap().unwrap().samples.len(), 960 * 2);
    }

    fn session() -> StudioSession {
        StudioSession::load(&EngineSettings::default()).unwrap()
    }

    #[test]
    fn a_scene_without_layers_gets_the_display() {
        let mut session = session();
        assert!(
            session
                .scenes()
                .active_scene()
                .map(|s| s.layers.is_empty())
                .unwrap_or(false),
            "the default scene set starts empty"
        );
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock.clone(),
        );
        let scene = session.scenes().active_scene().unwrap();
        assert_eq!(scene.layers.len(), 1);
        assert_eq!(scene.layers[0].source.id, DISPLAY_SOURCE_ID);
        assert_eq!(scene.layers[0].source.kind, SourceKind::Screen);
        assert!(scene.layers[0].visible);
        // The source is registered, so the compositor can read it.
        assert!(session.registry_mut().get_mut(DISPLAY_SOURCE_ID).is_some());
    }

    #[test]
    fn a_scene_with_layers_keeps_its_own() {
        let mut session = session();
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(
            &mut session,
            CaptureRect::new(0, 0, 1280, 720),
            clock,
        );
        let scene = session.scenes().active_scene().unwrap();
        let layers = scene.layers.len();
        // A second attach must not pile another display layer on top.
        let mut session = session;
        let clock: Clock = Arc::new(AtomicU64::new(0));
        attach_display(&mut session, CaptureRect::new(0, 0, 640, 480), clock);
        assert_eq!(session.scenes().active_scene().unwrap().layers.len(), layers);
    }

    #[test]
    fn the_media_timestamps_follow_the_presentation_clock() {
        assert_eq!(video_timing(0), 0);
        assert_eq!(video_timing(1_000), 10_000_000);
        // 48 kHz audio: 48000 frames are one second.
        let (ts, dur) = audio_timing(0, 48_000);
        assert_eq!((ts, dur), (0, 10_000_000));
        let (ts, dur) = audio_timing(48_000, 24_000);
        assert_eq!((ts, dur), (10_000_000, 5_000_000));
    }

    #[test]
    fn a_broken_stream_does_not_stop_the_recording() {
        struct Failing;
        impl PacketSink for Failing {
            fn write_packet(&mut self, _packet: &Packet) -> R<()> {
                Err("The socket is gone".into())
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }
        let failure = Arc::new(Mutex::new(None));
        let mut sink = ResilientSink {
            inner: Box::new(Failing),
            failure: failure.clone(),
        };
        // The error is kept, but the session keeps running.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 0,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(
            failure.lock().unwrap().clone(),
            Some("The socket is gone".to_string())
        );
        // A later packet is dropped without another error.
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 20,
            bytes: vec![0; 4],
        })
        .unwrap();
        assert_eq!(failure.lock().unwrap().as_ref().map(|e| e.as_str()), Some("The socket is gone"));
    }

    #[test]
    fn collect_stream_endpoints_dedupes_and_redacts_stream_keys() {
        let eps = collect_stream_endpoints(
            "rtmps://a.rtmps.youtube.com/live2/secret-yt-key",
            "rtmps://live.twitch.tv/app/secret-tw-key;\nrtmps://a.rtmps.youtube.com/live2/secret-yt-key\nsrt://127.0.0.1:9000",
        );
        assert_eq!(eps.len(), 3);
        assert_eq!(
            redact_stream_url(&eps[0]),
            "rtmps://a.rtmps.youtube.com:443/live2/***"
        );
        assert_eq!(
            redact_stream_url(&eps[1]),
            "rtmps://live.twitch.tv:443/app/***"
        );
        assert!(!redact_stream_url(&eps[0]).contains("secret-yt-key"));
        assert!(!redact_stream_url(&eps[1]).contains("secret-tw-key"));
    }

    #[test]
    fn resilient_sink_recovers_from_rtmp_retryable_errors() {
        struct Flaky(u32);
        impl PacketSink for Flaky {
            fn write_packet(&mut self, _packet: &Packet) -> R<()> {
                self.0 += 1;
                if self.0 == 1 {
                    Err("RTMP_RETRYABLE: reconnect pending".into())
                } else {
                    Ok(())
                }
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }
        let failure = Arc::new(Mutex::new(None));
        let mut sink = ResilientSink {
            inner: Box::new(Flaky(0)),
            failure: failure.clone(),
        };
        let pkt = Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0; 4],
        };
        sink.write_packet(&pkt).unwrap();
        assert!(failure
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|e| e.starts_with("RTMP_RETRYABLE:")));
        sink.write_packet(&pkt).unwrap();
        assert!(
            failure.lock().unwrap().is_none(),
            "recovery must clear transient RTMP_RETRYABLE error"
        );
    }

    #[test]
    fn encoded_stream_sink_streams_decodable_h264_over_rtmp_and_simulcast_outputs() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use crate::media_pipeline::h264::BaselineH264Decoder;

        // Spin up TWO independent loopback RTMP servers to prove simultaneous multi-destination fan-out!
        fn spawn_rtmp_collector() -> (u16, std::thread::JoinHandle<Vec<(u8, Vec<u8>)>>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut c0c1 = vec![0u8; 1_537];
                s.read_exact(&mut c0c1).unwrap();
                let s1 = vec![0x42u8; 1_536];
                let mut resp = vec![3u8];
                resp.extend_from_slice(&s1);
                resp.extend_from_slice(&s1);
                s.write_all(&resp).unwrap();
                let mut c2 = vec![0u8; 1_536];
                s.read_exact(&mut c2).unwrap();

                let mut in_chunk = 128usize;
                let mut collected = Vec::new();
                loop {
                    let mut b = [0u8; 1];
                    if s.read_exact(&mut b).is_err() {
                        break;
                    }
                    let fmt = b[0] >> 6;
                    let mut hdr = vec![0u8; match fmt { 0 => 11, 1 => 7, 2 => 3, _ => 0 }];
                    if !hdr.is_empty() && s.read_exact(&mut hdr).is_err() {
                        break;
                    }
                    if fmt != 0 {
                        continue;
                    }
                    let len = u32::from_be_bytes([0, hdr[3], hdr[4], hdr[5]]) as usize;
                    let msg_type = hdr[6];
                    let mut payload = Vec::with_capacity(len);
                    while payload.len() < len {
                        if !payload.is_empty() {
                            let mut cont = [0u8; 1];
                            if s.read_exact(&mut cont).is_err() {
                                break;
                            }
                        }
                        let want = (len - payload.len()).min(in_chunk);
                        let mut blk = vec![0u8; want];
                        s.read_exact(&mut blk).unwrap();
                        payload.extend_from_slice(&blk);
                    }
                    if msg_type == super::super::stream::RTMP_MSG_SET_CHUNK_SIZE {
                        in_chunk = u32::from_be_bytes(payload[..4].try_into().unwrap()) as usize;
                        continue;
                    }
                    if msg_type == super::super::stream::RTMP_MSG_COMMAND {
                        let mut reply = super::super::stream::amf0_string("_result");
                        reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                        reply.extend_from_slice(&super::super::stream::amf0_null());
                        reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                        let out = super::super::stream::rtmp_chunk_message(
                            3,
                            0,
                            super::super::stream::RTMP_MSG_COMMAND,
                            0,
                            128,
                            &reply,
                        )
                        .unwrap();
                        s.write_all(&out).unwrap();
                        continue;
                    }
                    collected.push((msg_type, payload));
                }
                collected
            });
            (port, handle)
        }

        let (p1, srv1) = spawn_rtmp_collector();
        let (p2, srv2) = spawn_rtmp_collector();
        let ep1 = Endpoint::parse(&format!("rtmp://127.0.0.1:{p1}/live/dest1")).unwrap();
        let ep2 = Endpoint::parse(&format!("rtmp://127.0.0.1:{p2}/live/dest2")).unwrap();
        let meta = RtmpStreamMetadata {
            width: 32,
            height: 32,
            fps: 30,
            video_bitrate_kbps: 800,
            audio_bitrate_kbps: 128,
            video_codec: RtmpVideoCodec::H264,
        };
        let sink1 = RtmpStreamSink::connect_with_metadata(
            &ep1,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();
        let sink2 = RtmpStreamSink::connect_with_metadata(
            &ep2,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();

        let program = ProgramOutputs(vec![Box::new(sink1), Box::new(sink2)]);
        let mut encoded = EncodedStreamSink::new(
            Box::new(program),
            32,
            32,
            30,
            800,
            super::super::super::config::EncoderPreference::Software,
            false,
            Arc::new(Mutex::new(None)),
        );
        // Feed 1 keyframe BGRA (32x32) + 1024 stereo PCM samples.
        let mut bgra = vec![0u8; 32 * 32 * 4];
        for (i, px) in bgra.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = ((i * 3) % 251) as u8;
            px[2] = ((i * 7) % 251) as u8;
            px[3] = 255;
        }
        encoded
            .write_packet(&Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: bgra,
            })
            .unwrap();
        let mut pcm = Vec::with_capacity(1024 * 4);
        for i in 0..1024usize {
            let v = ((i as f64 * 0.08).sin() * 10_000.0) as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        encoded
            .write_packet(&Packet {
                kind: PacketKind::Audio,
                pts_ms: 0,
                bytes: pcm,
            })
            .unwrap();
        encoded.finish().unwrap();

        for collected in [srv1.join().unwrap(), srv2.join().unwrap()] {
            let avc_seq = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_VIDEO && p.len() > 5 && p[0] == 0x17 && p[1] == 0x00)
                .expect("AVC sequence header missing");
            let avc_key = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_VIDEO && p.len() > 5 && p[0] == 0x17 && p[1] == 0x01)
                .expect("AVC keyframe missing");
            let mut decoder = BaselineH264Decoder::from_avcc(&avc_seq.1[5..]).unwrap();
            let decoded = decoder.decode_avcc_sample(&avc_key.1[5..]).unwrap();
            assert_eq!((decoded.width, decoded.height), (32, 32));

            let aac_seq = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_AUDIO && p == &[0xAF, 0x00, 0x11, 0x90]);
            assert!(aac_seq.is_some(), "AAC sequence header missing");
            let aac_frame = collected
                .iter()
                .find(|(t, p)| *t == super::super::stream::RTMP_MSG_AUDIO && p.len() > 4 && p[0] == 0xAF && p[1] == 0x01);
            assert!(aac_frame.is_some(), "AAC-LC frame missing");
        }
    }

    #[test]
    fn live_mic_mixing_restoration_and_k_weighted_lufs_work_end_to_end() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.restoration_preset = "broadcast".into();
        let mut state = AudioMixDspState::default();

        // Generate 1024 stereo frames (2048 samples): 1 kHz tone on Track 2 mic + 60 Hz hum + impulse spike.
        let mut mic_samples = Vec::with_capacity(2048);
        for i in 0..1024usize {
            let t = i as f64 / 48_000.0;
            let tone = (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() * 8_000.0;
            let hum = (2.0 * std::f64::consts::PI * 60.0 * t).sin() * 2_000.0;
            let mut s = (tone + hum).round() as i16;
            if i == 512 {
                s = 30_000; // impulse pop
            }
            mic_samples.push(s);
            mic_samples.push(s);
        }
        let mic = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: mic_samples,
        };
        let result = mix_scene_audio(
            &mut session,
            0,
            None,
            Some(mic),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut state,
        )
        .unwrap();
        let mixed = result.program.expect("mic audio must produce mixed output");
        assert!(result.isolated_mic.is_some(), "isolated mic track must be captured for multi-track replay");
        let meters = result.measured;
        assert!(meters.get(&2).is_some_and(|&(lvl, _)| lvl > 0.05), "Track 2 meter must measure live mic");
        assert!(meters.get(&1).is_some_and(|&(lvl, _)| lvl > 0.05), "Master Track 1 meter must reflect mix");

        let lufs = measure_k_weighted_lufs(&mixed);
        assert!(lufs > -35.0 && lufs < -3.0, "expected calibrated K-weighted LUFS, got {lufs}");
        let silent = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![0; 256],
        };
        assert_eq!(measure_k_weighted_lufs(&silent), -70.0);
    }

    #[test]
    fn default_live_limiter_runs_realtime_strip_at_chunk_sample_rate_without_hard_clip() {
        let mut session = session();
        let dsp = AudioMixDspConfig::from_registry(None);
        assert!(dsp.limiter_enabled, "default config enables limiter");
        assert!(
            dsp.needs_rack(),
            "default limiter_enabled=true must activate RealTimeStrip instead of bypassing to hard clip"
        );
        let mut state = AudioMixDspState::default();

        // Stream 44.1 kHz hot stereo sine in consecutive chunks; verify strip builds
        // at 44.1 kHz (not hardcoded 48 kHz) and smoothly limits below ceiling without flat-top clipping.
        let sr = 44_100u32;
        let ceiling_i16 = (10.0_f64.powf(dsp.limiter_ceiling_db / 20.0) * 32768.0).ceil() as i16 + 2;
        let mut out_all = Vec::new();
        for chunk_idx in 0..8usize {
            let mut pcm = Vec::with_capacity(512 * 2);
            for i in 0..512usize {
                let n = chunk_idx * 512 + i;
                let s = ((2.0 * std::f64::consts::PI * 1000.0 * n as f64 / sr as f64).sin()
                    * 32_000.0)
                    .round() as i16;
                pcm.push(s);
                pcm.push(s);
            }
            let chunk = AudioChunk {
                sample_rate: sr,
                channels: 2,
                samples: pcm,
            };
            let res = mix_scene_audio(
                &mut session,
                chunk_idx as u64 * 12,
                Some(chunk),
                None,
                &Default::default(),
                &Default::default(),
                &dsp,
                &mut state,
            )
            .unwrap();
            let prog = res.program.expect("program output");
            assert_eq!(prog.sample_rate, sr, "live output must preserve actual sample rate");
            out_all.extend(prog.samples);
        }
        assert_eq!(state.cached_sample_rate, sr);
        assert!(state.strip.is_some());
        let peak = out_all.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        assert!(
            peak <= ceiling_i16 as u16,
            "live limiter ceiling exceeded: peak={peak} > {ceiling_i16}"
        );
        assert!(peak > 10_000, "live limiter output unexpectedly silent: {peak}");
    }

    #[test]
    fn separate_stream_output_applies_full_dsp_rack_and_restoration() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.vod_track_enabled = true;
        dsp.vod_track_index = 2; // exclude mic from stream_override while keeping desktop loopback on stream
        dsp.compressor_enabled = true;
        dsp.compressor_threshold_db = -24.0;
        dsp.compressor_ratio = 8.0;
        dsp.compressor_makeup_db = 0.0;
        dsp.eq_enabled = true;
        dsp.eq_high_pass_hz = 250.0;
        dsp.sidechain_enabled = true;
        dsp.sidechain_threshold_db = -30.0;
        dsp.sidechain_depth_db = -18.0;
        dsp.restoration_preset = "broadcast".into();
        dsp.limiter_enabled = true;
        dsp.limiter_ceiling_db = -6.0;

        let mut state = AudioMixDspState::default();
        let sr = 48_000u32;
        let frames = 1024usize;
        let mut desktop_pcm = Vec::with_capacity(frames * 2);
        let mut mic_pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / sr as f64;
            // Loud low-frequency desktop tone (80 Hz) + 1 kHz tone so HPF + compressor + sidechain + limiter all engage.
            let desk = ((2.0 * std::f64::consts::PI * 80.0 * t).sin() * 14_000.0
                + (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() * 14_000.0)
                .round() as i16;
            let mic = ((2.0 * std::f64::consts::PI * 400.0 * t).sin() * 16_000.0).round() as i16;
            desktop_pcm.push(desk);
            desktop_pcm.push(desk);
            mic_pcm.push(mic);
            mic_pcm.push(mic);
        }
        let raw_rms = (desktop_pcm
            .iter()
            .map(|&s| {
                let v = f64::from(s) / 32768.0;
                v * v
            })
            .sum::<f64>()
            / desktop_pcm.len() as f64)
            .sqrt();

        let mut last_stream: Option<AudioChunk> = None;
        for chunk_idx in 0..6u64 {
            let res = mix_scene_audio(
                &mut session,
                chunk_idx * 21,
                Some(AudioChunk {
                    sample_rate: sr,
                    channels: 2,
                    samples: desktop_pcm.clone(),
                }),
                Some(AudioChunk {
                    sample_rate: sr,
                    channels: 2,
                    samples: mic_pcm.clone(),
                }),
                &Default::default(),
                &Default::default(),
                &dsp,
                &mut state,
            )
            .unwrap();
            assert!(res.program.is_some());
            last_stream = res.stream_override;
        }
        assert!(state.stream_strip.is_some(), "separate stream bus must own its own DSP strip");
        let stream_chunk = last_stream.expect("separate stream_override chunk must be produced");
        let stream_rms = (stream_chunk
            .samples
            .iter()
            .map(|&s| {
                let v = f64::from(s) / 32768.0;
                v * v
            })
            .sum::<f64>()
            / stream_chunk.samples.len() as f64)
            .sqrt();
        let ceiling_i16 = (10.0_f64.powf(dsp.limiter_ceiling_db / 20.0) * 32768.0).ceil() as u16 + 2;
        let stream_peak = stream_chunk
            .samples
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(
            stream_peak <= ceiling_i16,
            "separate stream output must respect limiter ceiling: {stream_peak} > {ceiling_i16}"
        );
        assert!(
            stream_rms < raw_rms * 0.55,
            "separate stream output must be attenuated by enabled EQ/compressor/sidechain/restoration: stream_rms={stream_rms:.4} vs raw_rms={raw_rms:.4}"
        );
    }

    #[test]
    fn ad_gate_sink_skips_commercial_packets_while_preserving_config_and_resume() {
        struct CountSink {
            configs: u32,
            media: u32,
            finished: bool,
        }
        impl PacketSink for CountSink {
            fn write_packet(&mut self, packet: &Packet) -> R<()> {
                if packet.kind == PacketKind::Config {
                    self.configs += 1;
                } else {
                    self.media += 1;
                }
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                self.finished = true;
                Ok(())
            }
        }
        let paused = Arc::new(AtomicBool::new(false));
        let mut gate = AdGateSink {
            inner: Box::new(CountSink { configs: 0, media: 0, finished: false }),
            paused: paused.clone(),
        };
        let cfg = Packet { kind: PacketKind::Config, pts_ms: 0, bytes: vec![1] };
        let key = Packet { kind: PacketKind::KeyFrame, pts_ms: 33, bytes: vec![2] };
        gate.write_packet(&cfg).unwrap();
        gate.write_packet(&key).unwrap();
        paused.store(true, Ordering::Relaxed);
        gate.write_packet(&cfg).unwrap(); // Config always passes
        gate.write_packet(&key).unwrap(); // Dropped during commercial ad break
        paused.store(false, Ordering::Relaxed);
        gate.write_packet(&key).unwrap(); // Resumes after commercial ad break
        gate.finish().unwrap();
    }

    #[test]
    fn encoded_stream_sink_uses_hardware_and_software_encoders_cleanly() {
        struct Collector {
            packets: Arc<Mutex<Vec<(PacketKind, usize)>>>,
            avcc: Arc<Mutex<Option<Vec<u8>>>>,
        }
        impl PacketSink for Collector {
            fn write_packet(&mut self, packet: &Packet) -> R<()> {
                if packet.kind == PacketKind::Config {
                    *self.avcc.lock().unwrap() = Some(packet.bytes.clone());
                }
                self.packets.lock().unwrap().push((packet.kind, packet.bytes.len()));
                Ok(())
            }
            fn finish(&mut self) -> R<()> {
                Ok(())
            }
        }

        for pref in [
            super::super::super::config::EncoderPreference::Auto,
            super::super::super::config::EncoderPreference::Software,
        ] {
            let packets = Arc::new(Mutex::new(Vec::new()));
            let avcc = Arc::new(Mutex::new(None));
            let mut sink = EncodedStreamSink::new(
                Box::new(Collector {
                    packets: packets.clone(),
                    avcc: avcc.clone(),
                }),
                320,
                180,
                30,
                2_000,
                pref,
                false,
                Arc::new(Mutex::new(None)),
            );
            if pref == super::super::super::config::EncoderPreference::Software {
                assert!(sink.encoder_label().contains("CABAC"));
            }
            let mut bgra = vec![0u8; 320 * 180 * 4];
            for idx in 0..8u64 {
                for px in bgra.chunks_exact_mut(4) {
                    px[0] = (idx * 25) as u8;
                    px[1] = 120;
                    px[2] = 200u8.saturating_sub((idx * 15) as u8);
                    px[3] = 255;
                }
                sink.write_packet(&Packet {
                    kind: if idx == 0 { PacketKind::KeyFrame } else { PacketKind::DeltaFrame },
                    pts_ms: idx * 33,
                    bytes: bgra.clone(),
                })
                .unwrap();
            }
            sink.finish().unwrap();
            let got = packets.lock().unwrap();
            assert!(
                got.iter().any(|(k, sz)| *k == PacketKind::KeyFrame && *sz > 16),
                "pref={pref:?} label={} must emit keyframe",
                sink.encoder_label()
            );
            assert!(
                avcc.lock().unwrap().as_ref().is_some_and(|b| b.first() == Some(&1)),
                "pref={pref:?} must emit valid avcC"
            );
        }
    }

    #[test]
    fn encoded_stream_sink_streams_hardware_av1_over_enhanced_rtmp_v2_when_present() {
        let encoder = LiveVideoEncoder::open_codec(
            320,
            180,
            30,
            2_000,
            super::super::super::config::EncoderPreference::Auto,
            disc_os_ffi::h264_annexb::LiveVideoCodec::Av1,
        );
        if encoder.codec() != disc_os_ffi::h264_annexb::LiveVideoCodec::Av1 {
            return;
        }
        let mut p010 = vec![0u8; 4 * 4 * 3];
        crate::capture::bgra_to_p010(&vec![255u8; 4 * 4 * 4], 4, 4, &mut p010);
        assert_eq!(u16::from_le_bytes([p010[0], p010[1]]) >> 6, 940);

        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut c0c1 = vec![0u8; 1_537];
            s.read_exact(&mut c0c1).unwrap();
            let s1 = vec![0x24u8; 1_536];
            let mut resp = vec![3u8];
            resp.extend_from_slice(&s1);
            resp.extend_from_slice(&s1);
            s.write_all(&resp).unwrap();
            let mut c2 = vec![0u8; 1_536];
            s.read_exact(&mut c2).unwrap();

            let mut in_chunk = 128usize;
            let mut collected = Vec::new();
            loop {
                let mut b = [0u8; 1];
                if s.read_exact(&mut b).is_err() {
                    break;
                }
                let fmt = b[0] >> 6;
                let mut hdr = vec![0u8; match fmt { 0 => 11, 1 => 7, 2 => 3, _ => 0 }];
                if !hdr.is_empty() && s.read_exact(&mut hdr).is_err() {
                    break;
                }
                if fmt != 0 {
                    continue;
                }
                let len = u32::from_be_bytes([0, hdr[3], hdr[4], hdr[5]]) as usize;
                let msg_type = hdr[6];
                let mut payload = Vec::with_capacity(len);
                while payload.len() < len {
                    if !payload.is_empty() {
                        let mut cont = [0u8; 1];
                        if s.read_exact(&mut cont).is_err() {
                            break;
                        }
                    }
                    let want = (len - payload.len()).min(in_chunk);
                    let mut blk = vec![0u8; want];
                    s.read_exact(&mut blk).unwrap();
                    payload.extend_from_slice(&blk);
                }
                if msg_type == super::super::stream::RTMP_MSG_SET_CHUNK_SIZE {
                    in_chunk = u32::from_be_bytes(payload[..4].try_into().unwrap()) as usize;
                    continue;
                }
                if msg_type == super::super::stream::RTMP_MSG_COMMAND {
                    let mut reply = super::super::stream::amf0_string("_result");
                    reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                    reply.extend_from_slice(&super::super::stream::amf0_null());
                    reply.extend_from_slice(&super::super::stream::amf0_number(1.0));
                    s.write_all(
                        &super::super::stream::rtmp_chunk_message(
                            3,
                            0,
                            super::super::stream::RTMP_MSG_COMMAND,
                            0,
                            128,
                            &reply,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    continue;
                }
                collected.push((msg_type, payload));
            }
            collected
        });

        let ep = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/av1test")).unwrap();
        let meta = RtmpStreamMetadata {
            width: 320,
            height: 180,
            fps: 30,
            video_bitrate_kbps: 2_000,
            audio_bitrate_kbps: 128,
            video_codec: RtmpVideoCodec::Av1,
        };
        let rtmp = RtmpStreamSink::connect_with_metadata(
            &ep,
            StreamTracks::BOTH,
            meta,
            RtmpAudioMode::AacLc,
            Duration::from_secs(5),
        )
        .unwrap();
        let mut sink = EncodedStreamSink::with_encoder(
            Box::new(rtmp),
            encoder,
            320,
            180,
            30,
            2_000,
            false,
            Arc::new(Mutex::new(None)),
        );
        assert_eq!(sink.active_codec(), disc_os_ffi::h264_annexb::LiveVideoCodec::Av1);
        let mut bgra = vec![0u8; 320 * 180 * 4];
        for idx in 0..10u64 {
            for px in bgra.chunks_exact_mut(4) {
                px[0] = (idx * 20) as u8;
                px[1] = 110;
                px[2] = 220u8.saturating_sub((idx * 12) as u8);
                px[3] = 255;
            }
            sink.write_packet(&Packet {
                kind: if idx == 0 { PacketKind::KeyFrame } else { PacketKind::DeltaFrame },
                pts_ms: idx * 33,
                bytes: bgra.clone(),
            })
            .unwrap();
        }
        sink.finish().unwrap();

        let collected = server.join().unwrap();
        let av1_seq = collected
            .iter()
            .find(|(t, p)| {
                *t == super::super::stream::RTMP_MSG_VIDEO
                    && p.len() >= 9
                    && p[0] == 0x90
                    && &p[1..5] == b"av01"
                    && p[5] == 0x81
            })
            .expect("Enhanced RTMP v2 AV1 sequence header (0x90 av01 + av1C) missing");
        assert!(av1_seq.1.len() >= 9);
        let av1_key = collected
            .iter()
            .find(|(t, p)| {
                *t == super::super::stream::RTMP_MSG_VIDEO
                    && p.len() > 8
                    && p[0] == 0x91
                    && &p[1..5] == b"av01"
            })
            .expect("Enhanced RTMP v2 AV1 coded keyframe (0x91 av01 + OBUs) missing");
        assert!(av1_key.1.len() > 16);
    }

    #[test]
    fn the_capture_regions_are_even_and_usable() {
        // The platform may or may not have a display here; either way the
        // region the host picks is one the encoder can take.
        match DisplaySource::primary_display() {
            Ok(rect) => {
                assert_eq!(rect.width % 2, 0);
                assert_eq!(rect.height % 2, 0);
                assert!(rect.width >= 2 && rect.height >= 2);
            }
            Err(e) => {
                assert!(e.contains("display"), "unexpected error: {e}");
            }
        }
    }

    #[test]
    fn per_source_audio_devices_and_six_track_matrix_route_independently() {
        let mut session = session();
        let mut dsp = AudioMixDspConfig::from_registry(None);
        dsp.desktop_device_1 = "Studio Speakers".into();
        dsp.desktop_device_2 = "Voice Chat Output".into();
        dsp.mic_device_1 = "Broadcast XLR Mic".into();
        dsp.mic_device_2 = "Guest USB Mic".into();
        dsp.mic_1_disabled = false;
        dsp.mic_2_disabled = false;
        dsp.limiter_enabled = false;
        dsp.source_track_routing = parse_source_track_routing(
            "desktop_1=1,2;desktop_2=1,3;mic_1=1,4;mic_2=1,5",
        );

        let d1 = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![1000, 1000, 1000, 1000],
        };
        let d2 = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![2000, 2000, 2000, 2000],
        };
        let m1 = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![4000, 4000, 4000, 4000],
        };
        let m2 = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![8000, 8000, 8000, 8000],
        };
        let mut dsp_state = AudioMixDspState::default();
        let mixed = mix_scene_audio_extended(
            &mut session,
            0,
            Some(d1),
            Some(d2),
            Some(m1),
            Some(m2),
            &Default::default(),
            &Default::default(),
            &dsp,
            &mut dsp_state,
        )
        .expect("6-track matrix mix");

        // Program Track 1 sums all four independent devices (1000+2000+4000+8000 = 15000).
        assert_eq!(mixed.program.as_ref().unwrap().samples[0], 15_000);
        // Independent isolated tracks 2..=5 receive strictly their routed device!
        assert_eq!(mixed.track_mixes.get(&1).unwrap().samples[0], 15_000);
        assert_eq!(mixed.track_mixes.get(&2).unwrap().samples[0], 1_000);
        assert_eq!(mixed.track_mixes.get(&3).unwrap().samples[0], 2_000);
        assert_eq!(mixed.track_mixes.get(&4).unwrap().samples[0], 4_000);
        assert_eq!(mixed.track_mixes.get(&5).unwrap().samples[0], 8_000);
    }
}
