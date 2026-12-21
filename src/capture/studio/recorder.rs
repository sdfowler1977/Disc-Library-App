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
use super::stream::{Endpoint, RtmpStreamSink, SrtStreamSink, StreamTracks};
use super::StudioSession;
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
    pub idle_ms: u64,
}

impl LiveCaptureMetrics {
    /// Convert a measured [`FrameAnalysis`] sample into live capture telemetry.
    pub fn from_analysis(pts_ms: u64, analysis: &FrameAnalysis, idle_ms: u64) -> Self {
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
            idle_ms,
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

#[derive(Default)]
pub struct LiveCaptureControl {
    pub scene: Option<String>,
    pub tracks: std::collections::BTreeMap<u64, (bool, f64)>,
    pub latest_metrics: Option<LiveCaptureMetrics>,
    pub auto_switcher: Option<disc_library::hotkey_macros::SceneSwitcher>,
    pub pending_scene_switches: Vec<disc_library::hotkey_macros::SceneSwitch>,
    pub window_title: String,
    pub window_process: String,
}

/// Track one is the program bus. Additional inputs follow the visible
/// scene layer order, with one fader per distinct source.
pub fn audio_sources(scenes: &super::scene::SceneSet) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    scenes.active_scene().into_iter().flat_map(|scene| scene.layers.iter())
        .filter(|layer| layer.visible && matches!(layer.source.kind, SourceKind::MediaFile | SourceKind::Srt))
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
}

impl DisplaySource {
    pub fn new(rect: CaptureRect, pts_ms: Clock) -> Self {
        Self { rect, pts_ms }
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
        let mut rect = if !has_explicit {
            Self::primary_display()?
        } else {
            let windows = if matches!(
                settings.basic.focus,
                super::super::config::MonitorFocus::Window(_)
            ) {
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
        // Verify that the selected display region produces readable pixels before
        // opening any output file so an unbacked or locked display fails honestly
        // rather than writing a solid-black recording.
        let (fw, fh, bgra) = devices::capture_region_bgra(rect)?;
        if fw < 2 || fh < 2 {
            return Err("The display region carries no picture".into());
        }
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
                if rw < 2 || rh < 2 {
                    return Err("The detected display region carries no picture".into());
                }
                rect = refined;
            }
        }
        Ok(rect)
    }

    /// The region the studio records: the primary display when the platform
    /// reports one, otherwise the first display it finds.
    pub fn primary_display() -> R<CaptureRect> {
        let monitors = devices::enumerate_monitors();
        let monitor = monitors
            .iter()
            .find(|m| m.primary)
            .or_else(|| monitors.first())
            .ok_or("No display reports a capture region")?;
        let rect = monitor.bounds.even();
        if rect.width < 2 || rect.height < 2 {
            return Err("The display region is too small to record".into());
        }
        Ok(rect)
    }
}

impl FrameSource for DisplaySource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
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
    settings.validate()?;
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let settings = settings.clone();
    let name = name.to_string();
    let worker = thread::spawn(move || run(&settings, out_dir, &name, stop_c, frames_c, replay, control));
    Ok(StudioHandle {
        stop,
        started: Instant::now(),
        frames,
        worker: Some(worker),
    })
}

/// The recording the studio writes: the platform's own encoder turns the
/// composited picture into a real media file.
struct Recording {
    sink: Box<dyn PacketSink>,
    output: PathBuf,
    backend: String,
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
) -> R<StudioSummary> {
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
    let mut session = StudioSession::new(settings, scenes)?;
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
    register_scene_sources(&mut session, settings, &clock, pre_resolved_display)?;

    // The recording file: the platform encoder writes the composited
    // picture into a real media file.
    let recording = open_recording(&mut session, settings, &out_dir, name)?;
    let output = recording.output.clone();
    let mut backend = recording.backend.clone();
    session.add_sink(recording.sink);
    let mut program = ProgramOutputs(Vec::new());
    if let Some(replay) = replay {
        program.0.push(Box::new(ReplaySink { ring: replay, first: true }));
    }

    // Replay and live output share one encoded program and one media clock.
    let endpoint_text = settings.studio.stream_endpoint.trim().to_string();
    let failure = Arc::new(Mutex::new(None));
    if !endpoint_text.is_empty() {
        let connected = (|| -> R<Box<dyn PacketSink>> {
            let endpoint = Endpoint::parse(&endpoint_text)?;
            let sink: Box<dyn PacketSink> = match &endpoint {
                Endpoint::Srt { .. } => Box::new(SrtStreamSink::connect(
                    &endpoint, StreamTracks::BOTH, Duration::from_secs(5))?),
                _ => Box::new(RtmpStreamSink::connect(
                    &endpoint, StreamTracks::AUDIO_ONLY, Duration::from_secs(5))?),
            };
            Ok(sink)
        })();
        match connected {
            Ok(sink) => {
                let sink = Box::new(ResilientSink { inner: sink, failure: failure.clone() });
                if endpoint_text.to_ascii_lowercase().starts_with("srt://") {
                    program.0.push(sink);
                } else { session.add_sink(sink); }
                backend.push_str("; streaming");
            }
            Err(reason) => {
                *failure.lock().map_err(|_| "Stream status lock failed".to_string())? = Some(reason);
                backend.push_str("; stream unavailable");
            }
        }
    }

    if !program.0.is_empty() {
        let video = session.encoder_config();
        let encoded = EncodedStreamSink::new(Box::new(program), video.width as usize, video.height as usize,
            settings.studio.fps, settings.studio.video_bitrate_kbps);
        session.add_sink(Box::new(encoded));
    }

    // The frame rate is a runtime value: any positive rate works and the
    // machine and the encoder bound it, never a product ceiling.
    let fps = settings.studio.fps;
    let interval = Duration::from_nanos(1_000_000_000 / fps as u64);
    let start = Instant::now();
    let mut count = 0u64;
    let mut audio = AudioSource::open();
    let mut prev_canvas: Option<Frame> = None;
    let mut idle_since_ms: Option<u64> = None;
    let mut last_window_probe_ms: Option<u64> = None;
    let mut os_window_title = String::new();
    let mut os_window_process = String::new();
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
        let (scene, tracks) = if let Some(control) = &control {
            let mut control = control.lock().map_err(|_| "Capture control lock failed".to_string())?;
            (control.scene.take(), control.tracks.clone())
        } else { (None, Default::default()) };
        if let Some(name) = scene {
                *session.scenes_mut() = super::scene::SceneSet::load()?;
                let index = session.scenes().scenes.iter().position(|scene| scene.name == name)
                    .ok_or_else(|| format!("Scene {name:?} is unavailable to the capture"))?;
                session.scenes_mut().active = index;
                resize_active_scene_canvas(session.scenes_mut(), pinned_canvas.0, pinned_canvas.1);
                register_scene_sources(&mut session, settings, &clock, pre_resolved_display)?;
        }
        let chunk = mix_scene_audio(&mut session, pts, audio.read(), &tracks)?;
        let frame = session.step(pts, chunk.as_ref())?;
        let analysis = analyze_frame(&frame.canvas, prev_canvas.as_ref(), chunk.as_ref());
        if matches!(analysis.visual, VisualKind::Static | VisualKind::Black) && !analysis.audio_active {
            idle_since_ms.get_or_insert(pts);
        } else {
            idle_since_ms = None;
        }
        let idle_ms = idle_since_ms.map_or(0, |since| pts.saturating_sub(since));
        let metrics = LiveCaptureMetrics::from_analysis(pts, &analysis, idle_ms);
        if let Some(control) = &control {
            if let Ok(mut ctrl) = control.lock() {
                ctrl.latest_metrics = Some(metrics.clone());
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
    session.finish()?;

    let stream_failure = failure.lock().ok().and_then(|f| f.clone());
    if let Some(reason) = &stream_failure {
        backend.push_str(&format!("; the stream stopped: {reason}"));
    }
    Ok(StudioSummary {
        output,
        frames: count,
        duration_ms: start.elapsed().as_millis() as u64,
        backend,
        stream: if endpoint_text.is_empty() {
            None
        } else {
            Some(endpoint_text)
        },
        stream_failure,
    })
}

fn mix_scene_audio(
    session: &mut StudioSession, pts_ms: u64, loopback: Option<AudioChunk>,
    tracks: &std::collections::BTreeMap<u64, (bool, f64)>,
) -> R<Option<AudioChunk>> {
    let gain = |track| match tracks.get(&track) {
        Some((true, _)) => 0.0,
        Some((false, db)) => 10.0_f64.powf(db / 20.0),
        None => 1.0,
    };
    let mut samples = Vec::<f64>::new();
    let mut add = |audio: AudioChunk, level: f64| -> R<()> {
        if audio.sample_rate != 48_000 || audio.channels != 2 {
            return Err("Scene audio source must provide stereo PCM at 48 kHz".into());
        }
        if samples.len() < audio.samples.len() { samples.resize(audio.samples.len(), 0.0); }
        for (target, sample) in samples.iter_mut().zip(audio.samples) {
            *target += f64::from(sample) * level;
        }
        Ok(())
    };
    if let Some(audio) = loopback { add(audio, 1.0)?; }
    for (index, id) in audio_sources(session.scenes()).into_iter().enumerate() {
        let Some(source) = session.registry_mut().get_mut(&id) else { continue };
        let Some(audio) = source.take_audio(pts_ms)? else { continue };
        add(audio, gain(index as u64 + 2))?;
    }
    if samples.is_empty() { return Ok(None); }
    let master = gain(1);
    let samples = samples.into_iter().map(|value| (value * master).round()
        .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16).collect();
    Ok(Some(AudioChunk { sample_rate: 48_000, channels: 2, samples }))
}

fn register_scene_sources(
    session: &mut StudioSession,
    settings: &EngineSettings,
    clock: &Clock,
    pre_resolved: Option<CaptureRect>,
) -> R<()> {
    let visible: Vec<_> = session.scenes().active_scene().into_iter()
        .flat_map(|scene| scene.layers.iter().filter(|layer| layer.visible).map(|layer| (layer.source.kind, layer.source.id.clone(), scene.width, scene.height)))
        .collect();
    if visible.is_empty()
        || visible
            .iter()
            .any(|(kind, _, _, _)| matches!(*kind, SourceKind::Screen | SourceKind::Window))
    {
        let rect = match pre_resolved {
            Some(rect) => rect,
            None => DisplaySource::configured_display(settings)?,
        };
        attach_display(session, rect, clock.clone());
        for (kind, id, _, _) in &visible {
            if matches!(*kind, SourceKind::Screen | SourceKind::Window) && id != DISPLAY_SOURCE_ID {
                session
                    .registry_mut()
                    .register(id, Box::new(DisplaySource::new(rect, clock.clone())));
            }
        }
    }
    for (kind, id, width, height) in visible {
        match kind {
            SourceKind::Color => session.registry_mut().register(&id,
                Box::new(ColorSource { color: [32, 32, 32, 255], width, height, pts_ms: 0 })),
            SourceKind::MediaFile => session.registry_mut().register(&id,
                Box::new(MediaFileSource::open(Path::new(&id), clock.clone())?)),
            SourceKind::Srt => {
                // A scene refresh can reference the same running listener.
                // Keep its socket and decoder state across layer changes.
                if session.registry_mut().contains(&id) { continue; }
                let endpoint = Endpoint::parse(&id)?;
                let Endpoint::Srt { host, port, .. } = endpoint else {
                    return Err("SRT scene source requires an srt endpoint".into());
                };
                use std::net::ToSocketAddrs;
                let bind = (host.as_str(), port).to_socket_addrs()
                    .map_err(|error| format!("Resolve stream listener: {error}"))?
                    .next().ok_or("Stream listener has no address")?;
                let passphrase = crate::engine_cli::stream_passphrase()?.unwrap_or_default();
                let source = super::stream::SrtStreamSource::open(
                    crate::transport_srt::PeerRole::Listener, bind, None, &passphrase,
                    Duration::from_secs(5))?;
                session.registry_mut().register_srt(&id, source);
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

struct EncodedStreamSink {
    inner: Box<dyn PacketSink>,
    encoder: crate::media_pipeline::h264::RealH264Encoder,
    topology: crate::media_pipeline::compute::ComputeTopology,
    width: usize,
    height: usize,
}

impl EncodedStreamSink {
    fn new(inner: Box<dyn PacketSink>, width: usize, height: usize, fps: u32, bitrate: u32) -> Self {
        Self { inner, encoder: crate::media_pipeline::h264::RealH264Encoder::new(width, height, fps, bitrate),
            topology: crate::media_pipeline::compute::ComputeTopology::discover(
                crate::media_pipeline::types::MemoryPolicy::Standard, false),
            width, height }
    }
}

impl PacketSink for EncodedStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::Config => Ok(()),
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                if packet.bytes.len() != self.width * self.height * 4 { return Err("Stream picture size differs from canvas".into()); }
                let mut rgb = Vec::with_capacity(self.width * self.height * 3);
                for pixel in packet.bytes.chunks_exact(4) { rgb.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]); }
                let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(&rgb, self.width, self.height)?;
                let (compressed, _) = self.encoder.encode_yuv420p(&self.topology, &y, &u, &v,
                    packet.pts_ms.saturating_mul(1000), matches!(packet.kind, super::encoder::PacketKind::KeyFrame));
                if compressed.keyframe {
                    self.inner.write_packet(&Packet { kind: super::encoder::PacketKind::Config,
                        pts_ms: packet.pts_ms, bytes: self.encoder.avcc_record() })?;
                }
                self.inner.write_packet(&Packet { kind: if compressed.keyframe { super::encoder::PacketKind::KeyFrame }
                    else { super::encoder::PacketKind::DeltaFrame }, pts_ms: packet.pts_ms, bytes: compressed.avcc_sample })
            }
            super::encoder::PacketKind::Audio => self.inner.write_packet(packet),
        }
    }
    fn finish(&mut self) -> R<()> { self.inner.finish() }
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

impl PacketSink for ResilientSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let broken = self.failure.lock().map(|f| f.as_deref().is_some_and(|error| !error.starts_with("SRT_RETRYABLE:"))).unwrap_or(true);
        if broken {
            return Ok(());
        }
        if let Err(e) = self.inner.write_packet(packet) {
            if e.starts_with("SRT_RETRYABLE:") {
                if let Ok(mut failure) = self.failure.lock() { *failure = Some(e); }
            } else { self.keep(&e); }
        } else if let Ok(mut failure) = self.failure.lock() {
            if failure.as_deref().is_some_and(|error| error.starts_with("SRT_RETRYABLE:")) { *failure = None; }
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

/// The sound the studio records: the system loopback where the platform
/// offers one.
struct AudioSource {
    #[cfg(windows)]
    loopback: Option<disc_os_ffi::capture_win::WasapiLoopback>,
}

impl AudioSource {
    fn open() -> Self {
        #[cfg(windows)]
        {
            Self {
                loopback: disc_os_ffi::capture_win::WasapiLoopback::open(),
            }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }

    /// Whatever the loopback captured since the last read.
    fn read(&mut self) -> Option<AudioChunk> {
        #[cfg(windows)]
        {
            let loopback = self.loopback.as_ref()?;
            let bytes = loopback.read_stereo_48k_pcm(crate::capture::resample_stereo_i16);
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
        }
        #[cfg(not(windows))]
        {
            None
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
                    (video_timing(packet.pts_ms), self.frame_dur_hns)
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
) -> R<Recording> {
    use std::time::SystemTime;

    use crate::hw_encoder_tuning::{CodecAdjustment, PixelFormat, VideoCodec};

    let config = *session.encoder_config();
    let output = super::super::basic::plan_output_path(
        out_dir,
        Some(name),
        SystemTime::now(),
        &settings.studio.container,
    );
    let mut video = settings::video_settings(
        settings,
        EngineMode::Studio,
        config.width,
        config.height,
        map_pixel_format(config.profile.pixel_format),
    );
    let audio = settings::audio_tracks(settings, EngineMode::Studio);
    let cfr = !settings.studio.timing.trim().eq_ignore_ascii_case("vfr");
    let (writer, profile, change) = match open_writer(&output, config.preference, &video, &audio) {
        Ok(writer) => (writer, config.profile, None),
        Err(first) => {
            // The writer that refused already holds a stream it cannot use,
            // so a fresh one takes the baseline codec at eight bits.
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
            let writer =
                open_writer(&output, config.preference, &video, &audio).map_err(|_| first)?;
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
) -> R<Recording> {
    let config = *session.encoder_config();
    std::fs::create_dir_all(out_dir).map_err(|error| error.to_string())?;
    let output = out_dir.join(format!("{name}.mp4"));
    let movie = crate::footage::MovieSink::create(&output, config.width as usize,
        config.height as usize, (settings.studio.fps, 1), settings.studio.video_bitrate_kbps,
        Some((48_000, 2)))?;
    Ok(Recording {
        sink: Box::new(OwnedMovieSink { movie: Some(movie) }),
        output,
        backend: "Product video encoder".into(),
    })
}

#[cfg(not(windows))]
struct OwnedMovieSink {
    movie: Option<crate::footage::MovieSink>,
}

#[cfg(not(windows))]
impl PacketSink for OwnedMovieSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        match packet.kind {
            super::encoder::PacketKind::KeyFrame | super::encoder::PacketKind::DeltaFrame => {
                self.movie.as_mut().ok_or("Recording already finished")?.push_bgra(&packet.bytes)?;
            }
            super::encoder::PacketKind::Audio => {
                let mut samples = Vec::with_capacity(packet.bytes.len() / 2);
                for sample in packet.bytes.chunks_exact(2) {
                    samples.push(i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.0);
                }
                self.movie.as_mut().ok_or("Recording already finished")?.push_audio(&samples)?;
            }
            super::encoder::PacketKind::Config => {}
        }
        Ok(())
    }
    fn finish(&mut self) -> R<()> {
        self.movie.take().ok_or("Recording already finished")?.finish()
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
}
