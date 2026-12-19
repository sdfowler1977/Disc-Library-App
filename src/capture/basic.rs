//! The Basic (Automatic) capture mode: hands-free local recording of played
//! video.
//!
//! One monitor focus choice, one DPI-aware capture geometry and one
//! frame-by-frame pipeline stand between the desktop and an MP4 file:
//!
//! - `resolve_capture_region` turns the persisted `MonitorFocus` into the
//!   virtual-screen rectangle to grab - a pinned monitor, or the union of
//!   every monitor when the focus follows the playback.
//! - `capture_dimensions` / `physical_region_dimensions` convert the grabbed
//!   bounds into physical pixels. Per-monitor DPI awareness makes the
//!   enumerated bounds physical, which is what removes the black box a scaled
//!   desktop would otherwise letterbox the capture with; where no awareness
//!   API exists the desktop scale compensates instead.
//! - `BasicSession` runs the shared automation policy, the frame classifier
//!   and the picture locator over every captured frame: auto-start on a
//!   content streak, auto-stop on picture silence, auto-crop to the located
//!   picture, overlay reconstruction through `find_overlay_region` plus
//!   `frame::inpaint_rect`, and the shared upscaling hook on the way out.
//! - `plan_output_path` names one file per recording inside the capture
//!   folder: a sanitised episode slug plus a wall-clock stamp, collision
//!   suffix included.
//!
//! The recording loop itself lives behind `start_basic_capture`: on Windows
//! it drives a GDI region grab, WASAPI loopback audio and the Media
//! Foundation MP4 writer; every other platform reports an honest capability
//! error instead of failing mid-session. The session pipeline above is pure,
//! so the whole automation story is tested against synthetic frames without
//! a display.

use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::{Duration, Instant, SystemTime},
};

use disc_os_ffi::capture_devices::{CaptureRect, MonitorInfo};

use super::analysis::{analyze_frame, find_playing_content, AudioChunk, FrameAnalysis, VisualKind};
use super::automation::{
    AutomationController, AutomationEvent, AutomationPolicy, CapturePhase, StopReason,
};
use super::config::{BasicSettings, EngineSettings, MonitorFocus};
#[cfg(windows)]
use super::config::EncoderPreference;
use super::frame::{self, channel_delta, Frame, Rect, R};
use super::upscale;
use crate::sr_engine::SrModel;

/// Smallest stationary block that counts as an overlay. A few pixels are
/// sensor noise or encoder artefacts; a logo or a subtitle fragment is not.
pub const MIN_OVERLAY_PIXELS: u64 = 16;

/// An overlay may not cover more than half the picture. Beyond that the
/// "overlay" is a frozen scene and reconstruction would erase real content.
pub const MAX_OVERLAY_FRACTION: f32 = 0.5;

/// Resolve the monitor focus choice to a monitor index. AutoDetect returns
/// None: the engine then captures the union of all monitors and the motion
/// detector decides which display carries the playback.
pub fn resolve_focus(focus: &MonitorFocus, monitors: &[MonitorInfo]) -> R<Option<usize>> {
    if monitors.is_empty() {
        return Err("No monitors were enumerated".into());
    }
    match focus {
        MonitorFocus::AutoDetect => Ok(None),
        MonitorFocus::Primary => monitors
            .iter()
            .position(|m| m.primary)
            .map(Some)
            .ok_or_else(|| "The desktop reports no primary monitor".to_string()),
        MonitorFocus::Index(index) => {
            let i = *index as usize;
            if i < monitors.len() {
                Ok(Some(i))
            } else {
                Err(format!(
                    "Monitor {index} is not among the {} enumerated",
                    monitors.len()
                ))
            }
        }
    }
}

/// The virtual-screen rectangle the Basic mode grabs for one focus choice.
/// A pinned focus resolves to that monitor's bounds; AutoDetect takes the
/// union of every monitor so the detector can follow playback anywhere.
pub fn resolve_capture_region(
    focus: &MonitorFocus,
    monitors: &[MonitorInfo],
) -> R<CaptureRect> {
    match resolve_focus(focus, monitors)? {
        Some(index) => {
            let b = &monitors[index].bounds;
            Ok(CaptureRect::new(b.x, b.y, b.width, b.height))
        }
        None => {
            let mut min_x = i32::MAX;
            let mut min_y = i32::MAX;
            let mut max_x = i32::MIN;
            let mut max_y = i32::MIN;
            for monitor in monitors {
                let b = &monitor.bounds;
                min_x = min_x.min(b.x);
                min_y = min_y.min(b.y);
                max_x = max_x.max(b.x + b.width as i32);
                max_y = max_y.max(b.y + b.height as i32);
            }
            Ok(CaptureRect::new(
                min_x,
                min_y,
                (max_x - min_x) as u32,
                (max_y - min_y) as u32,
            ))
        }
    }
}

/// Physical capture size of one monitor.
///
/// A process with per-monitor DPI awareness receives physical bounds from the
/// enumeration, so the size is the bounds themselves at any scale. A process
/// without awareness receives virtualised logical bounds on a scaled desktop
/// and must scale them back up by the desktop scale - this conversion is what
/// keeps the capture free of the black box a scaled desktop letterboxes it
/// with. At 100% scaling both paths agree, so scaling off never changes the
/// result. Extents are rounded down to even for the encoder planes.
pub fn capture_dimensions(monitor: &MonitorInfo, process_is_dpi_aware: bool) -> (u32, u32) {
    let scale = if process_is_dpi_aware {
        100
    } else {
        monitor.scale_percent.max(1)
    };
    let w = monitor.bounds.width as u64 * scale as u64 / 100;
    let h = monitor.bounds.height as u64 * scale as u64 / 100;
    ((w as u32) & !1, (h as u32) & !1)
}

/// Physical capture size of a grab region, using the desktop scale of the
/// monitor the region mostly sits on when the process is not DPI aware.
pub fn physical_region_dimensions(
    region: &CaptureRect,
    monitors: &[MonitorInfo],
    process_is_dpi_aware: bool,
) -> (u32, u32) {
    let scale = if process_is_dpi_aware {
        100
    } else {
        dominant_scale(monitors, region)
    };
    let w = region.width as u64 * scale as u64 / 100;
    let h = region.height as u64 * scale as u64 / 100;
    ((w as u32) & !1, (h as u32) & !1)
}

/// The scale of the monitor with the largest overlap with `region`; 100 when
/// the region touches no known monitor.
fn dominant_scale(monitors: &[MonitorInfo], region: &CaptureRect) -> u32 {
    let region_rect =
        Rect::new(region.x, region.y, region.width, region.height);
    let mut best = (0u64, 100u32);
    for monitor in monitors {
        let m = Rect::new(
            monitor.bounds.x,
            monitor.bounds.y,
            monitor.bounds.width,
            monitor.bounds.height,
        );
        let overlap = m
            .intersection(&region_rect)
            .map(|r| r.area())
            .unwrap_or(0);
        if overlap > best.0 {
            best = (overlap, monitor.scale_percent.max(1));
        }
    }
    best.1
}

/// Locate a static overlay - a burned-in logo, a subtitle band, a player HUD -
/// inside the recorded picture: the largest connected region of pixels that
/// did not move between the frame pair. None when the picture is mostly still
/// (a frozen scene is not an overlay), when nothing is still, or when the
/// still region is too small to be one. The returned rectangle is in frame
/// coordinates and ready for `frame::inpaint_rect`.
pub fn find_overlay_region(
    cur: &Frame,
    prev: &Frame,
    region: Rect,
    motion_threshold: u8,
) -> Option<Rect> {
    if cur.width != prev.width || cur.height != prev.height {
        return None;
    }
    let region = region
        .clamp_to(&Rect::new(0, 0, cur.width, cur.height))
        .filter(|r| r.width >= 2 && r.height >= 2)?;
    let w = region.width as usize;
    let h = region.height as usize;
    let mut stationary = vec![false; w * h];
    let mut still = 0u64;
    for ry in 0..h {
        for rx in 0..w {
            let x = (region.x + rx as i32) as u32;
            let y = (region.y + ry as i32) as u32;
            let moved = channel_delta(cur.pixel(x, y), prev.pixel(x, y))
                > motion_threshold as u32;
            if !moved {
                stationary[ry * w + rx] = true;
                still += 1;
            }
        }
    }
    if still < MIN_OVERLAY_PIXELS
        || (still as f32) > region.area() as f32 * MAX_OVERLAY_FRACTION
    {
        return None;
    }
    // Largest 4-connected stationary component, flood-filled from a stack.
    let mut visited = vec![false; w * h];
    let mut best: Option<(u64, i32, i32, i32, i32)> = None;
    for seed in 0..w * h {
        if !stationary[seed] || visited[seed] {
            continue;
        }
        let mut stack = vec![seed];
        visited[seed] = true;
        let mut size = 0u64;
        let (mut min_x, mut min_y) = (i32::MAX, i32::MAX);
        let (mut max_x, mut max_y) = (i32::MIN, i32::MIN);
        while let Some(idx) = stack.pop() {
            let ry = (idx / w) as i32;
            let rx = (idx % w) as i32;
            size += 1;
            min_x = min_x.min(rx);
            min_y = min_y.min(ry);
            max_x = max_x.max(rx);
            max_y = max_y.max(ry);
            for (nx, ny) in [(rx - 1, ry), (rx + 1, ry), (rx, ry - 1), (rx, ry + 1)] {
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    continue;
                }
                let nidx = (ny * w as i32 + nx) as usize;
                if stationary[nidx] && !visited[nidx] {
                    visited[nidx] = true;
                    stack.push(nidx);
                }
            }
        }
        if best.map(|(s, _, _, _, _)| size > s).unwrap_or(true) {
            best = Some((size, min_x, min_y, max_x, max_y));
        }
    }
    let (_, min_x, min_y, max_x, max_y) = best?;
    Some(Rect::new(
        region.x + min_x,
        region.y + min_y,
        (max_x - min_x + 1) as u32,
        (max_y - min_y + 1) as u32,
    ))
}

/// What one pipeline step produced: the automation decision, the frame
/// measurements, the located picture, and the frame prepared for the recorder
/// (present only while a recording is running).
pub struct BasicStepResult {
    pub action: AutomationEvent,
    pub analysis: FrameAnalysis,
    pub content: Option<(Rect, Rect)>,
    pub output: Option<Frame>,
}

/// The Basic mode session: the persisted settings, the automation policy and
/// controller, and the per-frame pipeline that turns captured frames into
/// recorded output frames. Pure and injectable - no FFI, no threads - so the
/// whole hands-free story is testable against synthetic frames.
pub struct BasicSession {
    settings: BasicSettings,
    policy: AutomationPolicy,
    controller: AutomationController,
    pending_settings: Option<BasicSettings>,
    model: Option<SrModel>,
    prev: Option<Frame>,
    crop: Option<Rect>,
    overlay: Option<Rect>,
}

impl BasicSession {
    pub fn new(settings: &BasicSettings) -> Self {
        let policy = derive_policy(settings);
        let controller = AutomationController::new(policy);
        Self {
            settings: settings.clone(),
            policy,
            controller,
            pending_settings: None,
            model: None,
            prev: None,
            crop: None,
            overlay: None,
        }
    }

    pub fn settings(&self) -> &BasicSettings {
        &self.settings
    }

    pub fn policy(&self) -> AutomationPolicy {
        self.policy
    }

    pub fn phase(&self) -> CapturePhase {
        self.controller.phase()
    }

    /// The picture crop currently applied to the recorded output.
    pub fn crop(&self) -> Option<Rect> {
        self.crop
    }

    /// The overlay region reconstructed on the most recent recorded frame.
    pub fn overlay(&self) -> Option<Rect> {
        self.overlay
    }

    /// The episode title the automation last saw, for output naming.
    pub fn episode_title(&self) -> Option<&str> {
        self.controller.state().last_episode_title.as_deref()
    }

    /// Install the super-resolution model the shared upscaling hook uses.
    pub fn set_model(&mut self, model: Option<SrModel>) {
        self.model = model;
    }

    /// Apply new settings. Detection parameters (thresholds, crop, overlays,
    /// upscaling) take effect on the next frame; the frame-count thresholds
    /// belong to the controller policy and land on the next recording when
    /// the controller is idle, or immediately when it already is.
    pub fn update_settings(&mut self, settings: &BasicSettings) {
        self.settings = settings.clone();
        if self.controller.phase() == CapturePhase::Idle {
            self.policy = derive_policy(settings);
            self.controller = AutomationController::new(self.policy);
        } else {
            self.pending_settings = Some(settings.clone());
        }
    }

    /// Start recording on the user's request, bypassing the content streak.
    pub fn start_manual(&mut self) {
        self.controller.force_start();
    }

    /// Stop on the user's request; the engine finalises the current file when
    /// it observes the controller back at idle.
    pub fn stop_manual(&mut self) {
        self.controller.stop();
    }

    /// Run one captured frame through the whole pipeline.
    pub fn step(
        &mut self,
        frame: &Frame,
        audio: Option<&AudioChunk>,
        episode_title: Option<&str>,
    ) -> R<BasicStepResult> {
        // Threshold changes requested mid-recording land as soon as the
        // controller is idle again; detection parameters already applied.
        if let Some(pending) = self.pending_settings.take() {
            if self.controller.phase() == CapturePhase::Idle {
                self.policy = derive_policy(&pending);
                self.controller = AutomationController::new(self.policy);
            } else {
                self.pending_settings = Some(pending);
            }
        }

        let prev = self.prev.take();
        let analysis = analyze_frame(frame, prev.as_ref(), audio);
        let content = match prev.as_ref() {
            Some(previous) => find_playing_content(
                frame,
                previous,
                self.settings.motion_threshold,
                1,
                self.settings.black_luma,
                self.settings.min_area_fraction,
            ),
            None => None,
        };
        let action = self.controller.feed(&analysis, content.is_some(), episode_title);

        let frame_rect = Rect::new(0, 0, frame.width, frame.height);
        let recording = matches!(
            self.controller.phase(),
            CapturePhase::Recording | CapturePhase::InCredits
        );
        let mut output = None;
        if recording {
            // The sticky crop only follows real picture: a black or frozen
            // frame must not drag the recording area around.
            if matches!(
                analysis.visual,
                VisualKind::ActiveVideo | VisualKind::ScrollingCredits
            ) {
                if let Some((_, refined)) = &content {
                    if self.settings.auto_crop {
                        if let Some(clamped) = refined.clamp_to(&frame_rect) {
                            self.crop = Some(clamped);
                        }
                    }
                }
            }
            let mut out = frame.clone();
            let crop = self.crop.and_then(|c| c.clamp_to(&frame_rect));
            if let Some(crop) = crop {
                if self.settings.auto_crop {
                    out = out.crop(crop)?;
                }
            }
            if self.settings.inpaint_overlays {
                if let Some(previous) = prev.as_ref() {
                    // With auto-crop the overlay search runs inside the
                    // sticky crop; otherwise inside this frame's picture.
                    let scan = if self.settings.auto_crop {
                        crop
                    } else {
                        content
                            .as_ref()
                            .map(|(_, refined)| *refined)
                            .and_then(|r| r.clamp_to(&frame_rect))
                    };
                    if let Some(region) = scan {
                        if let Some(band) = find_overlay_region(
                            frame,
                            previous,
                            region,
                            self.settings.motion_threshold,
                        ) {
                            let in_out = match crop {
                                Some(c) if self.settings.auto_crop => Rect::new(
                                    band.x - c.x,
                                    band.y - c.y,
                                    band.width,
                                    band.height,
                                ),
                                _ => band,
                            };
                            frame::inpaint_rect(&mut out, in_out);
                            self.overlay = Some(band);
                        }
                    }
                }
            }
            // The shared upscaling hook: both modes run frames through the
            // same plan, so a recording and a stream of one scene agree.
            output = Some(upscale::upscale_frame(
                &out,
                self.settings.upscale_target,
                self.model.as_ref(),
            )?);
        } else {
            self.crop = None;
            self.overlay = None;
        }
        self.prev = Some(frame.clone());
        Ok(BasicStepResult {
            action,
            analysis,
            content,
            output,
        })
    }
}

/// The frame-count thresholds for one session. The auto switches reshape the
/// policy: auto-start off makes the streak unreachable, auto-stop off makes
/// the silence window unreachable and lifts the duration cap. The protected
/// playback rule stays on either way - it guards what gets recorded, not
/// whether recording runs.
fn derive_policy(settings: &BasicSettings) -> AutomationPolicy {
    let mut policy = AutomationPolicy::from_basic(settings);
    if !settings.auto_start {
        policy.start_streak = u32::MAX;
    }
    if !settings.auto_stop {
        policy.stop_silent_frames = u32::MAX;
        policy.max_recording_frames = 0;
    }
    policy
}

/// Plan the output file for one recording: the capture folder, a sanitised
/// episode slug and a wall-clock stamp, with a collision suffix when the same
/// name is already taken.
pub fn plan_output_path(
    directory: &Path,
    episode_title: Option<&str>,
    started: SystemTime,
) -> PathBuf {
    let slug = sanitize_title(episode_title.unwrap_or("capture"));
    let secs = started
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    let stamp = format!("{year:04}-{month:02}-{day:02}_{hour:02}{minute:02}{second:02}");
    let mut path = directory.join(format!("{slug}_{stamp}.mp4"));
    let mut suffix = 2;
    while path.exists() {
        path = directory.join(format!("{slug}_{stamp}-{suffix}.mp4"));
        suffix += 1;
    }
    path
}

/// A file-name-safe slug of an episode title: alphanumerics kept, every run
/// of other characters collapsed to one underscore, capped and trimmed.
fn sanitize_title(title: &str) -> String {
    let mut out = String::new();
    let mut pending_sep = false;
    for ch in title.chars() {
        if ch.is_alphanumeric() {
            out.push(ch);
            pending_sep = false;
        } else if !pending_sep && !out.is_empty() {
            out.push('_');
            pending_sep = true;
        }
    }
    let capped: String = out.trim_end_matches('_').chars().take(64).collect();
    let capped = capped.trim_end_matches('_');
    if capped.is_empty() {
        "capture".to_string()
    } else {
        capped.to_string()
    }
}

/// Civil date and time from unix seconds, so output names stay readable
/// without pulling in a date crate.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (
        year,
        month,
        day,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

/// Resize one frame to exact encoder geometry through the shared bicubic
/// path. The encoder pins one geometry per recording; a crop refinement that
/// lands on different extents is fitted rather than rejected.
pub fn fit_to_encoder(frame: &Frame, width: u32, height: u32) -> R<Frame> {
    if frame.width == width && frame.height == height {
        return Ok(frame.clone());
    }
    if width == 0 || height == 0 {
        return Err("The encoder geometry is empty".into());
    }
    let rgb = upscale::bgra_to_rgb24(frame);
    let src = upscale::rgb24_to_chw(&rgb, frame.width as usize, frame.height as usize);
    let dst = crate::sr_engine::bicubic_resize_chw(
        &src,
        3,
        frame.height as usize,
        frame.width as usize,
        height as usize,
        width as usize,
    );
    let out_rgb = upscale::chw_to_rgb24(&dst, width as usize, height as usize);
    Frame::from_bgra(width, height, frame.pts_ms, upscale::rgb24_to_bgra(&out_rgb))
}

/// The super-resolution model the engine uses when one is installed: the same
/// weights path the restoration node resolves, falling back to the copy
/// bundled beside the executable. None when no model is present, which simply
/// selects the bicubic upscaling route.
pub fn load_sr_model() -> Option<SrModel> {
    let mut extra = crate::overrides::ExtraSettings::default();
    if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
        if let Ok(text) = fs::read_to_string(crate::overrides::default_data_dir().join("settings"))
        {
            extra.load_from_lines(text.lines().skip(16));
        }
    }
    let resolved = crate::overrides::resolve_node_weights(&extra);
    let bundled = env::current_exe().ok()?.with_file_name("general.safetensors");
    let path = if matches!(resolved.source, crate::overrides::OverrideSource::Default)
        && bundled.is_file()
    {
        bundled
    } else {
        PathBuf::from(resolved.value)
    };
    SrModel::load(&path).ok()
}

/// Whether this platform can run a Basic mode recording at all. The engine
/// entry point uses this to report an honest capability instead of failing
/// mid-session.
pub fn recording_supported() -> bool {
    cfg!(windows)
}

/// A running Basic mode recording.
#[derive(Debug)]
pub struct BasicHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    worker: Option<JoinHandle<R<BasicSummary>>>,
}

impl BasicHandle {
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    pub fn stop(mut self) -> R<BasicSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j.join().map_err(|_| "Basic capture worker panicked".to_string())?,
            None => Err("Basic capture already stopped".into()),
        }
    }
}

/// What a finished Basic mode recording produced.
#[derive(Debug)]
pub struct BasicSummary {
    pub output: PathBuf,
    pub frames: u64,
    pub duration_ms: u64,
    pub backend: String,
    pub last_stop_reason: Option<StopReason>,
}

#[cfg(windows)]
struct BasicRecorder {
    writer: disc_os_ffi::capture_win::Mp4SinkWriter,
    output: PathBuf,
    width: usize,
    height: usize,
    frame_dur_hns: i64,
    v_idx: u64,
    audio_samples_written: u64,
    last_v_ts: i64,
    nv12: Vec<u8>,
}

/// Start a Basic mode recording session. The settings are validated first,
/// the focused capture area resolved and its physical size computed once;
/// from then on the worker thread owns the whole loop.
#[cfg(windows)]
pub fn start_basic_capture(settings: &EngineSettings, out_dir: PathBuf) -> R<BasicHandle> {
    settings.validate()?;
    use disc_os_ffi::capture_devices as cd;
    // Per-monitor DPI awareness turns the enumerated monitor bounds into
    // physical pixels, which is what removes the black box a scaled desktop
    // would letterbox the capture with. On systems without either awareness
    // API the scale conversion in physical_region_dimensions compensates.
    let dpi_aware = cd::set_dpi_awareness();
    let monitors = cd::enumerate_monitors();
    let region = resolve_capture_region(&settings.basic.focus, &monitors)?;
    let (w, h) = physical_region_dimensions(&region, &monitors, dpi_aware);
    if w < 64 || h < 64 {
        return Err(format!(
            "The focused capture area is {w}x{h}, too small to record"
        ));
    }
    let fps = settings.basic.fps.clamp(5, 60);
    let keep_awake = settings.basic.keep_screen_awake;
    let encoder = settings.studio.encoder;
    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    // The worker thread owns its settings: a borrowed reference would not be
    // 'static, and the caller may drop the settings as soon as this returns.
    let settings = settings.clone();

    let inner = std::thread::spawn(move || -> R<BasicSummary> {
        use disc_os_ffi::capture_win as win;
        let _mf = win::MfSession::start()?;
        if keep_awake {
            cd::set_keep_awake(true);
        }
        let wasapi = win::WasapiLoopback::open();
        let mut session = BasicSession::new(&settings.basic);
        session.set_model(load_sr_model());
        let mut recorder: Option<BasicRecorder> = None;
        let mut last_output: Option<PathBuf> = None;
        let mut last_stop_reason = None;
        let session_started = Instant::now();
        let freq = win::qpc_freq();
        let qpc_start = win::qpc_now();
        let frame_interval = Duration::from_nanos(1_000_000_000 / fps as u64);

        while !stop_c.load(Ordering::Relaxed) {
            let tick = Instant::now();
            let (cw, ch, bgra) = cd::capture_region_bgra(region)?;
            let pts_ms = session_started.elapsed().as_millis() as u64;
            let frame = Frame::from_bgra(cw as u32, ch as u32, pts_ms, bgra)?;

            let mut pcm = match wasapi.as_ref() {
                Some(wa) => wa.read_stereo_48k_pcm(crate::capture::resample_stereo_i16),
                None => Vec::new(),
            };
            let audio = if pcm.is_empty() {
                None
            } else {
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: pcm
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                })
            };
            let result = session.step(&frame, audio.as_ref(), None)?;

            let mut open_new = false;
            match result.action {
                AutomationEvent::Start => open_new = true,
                AutomationEvent::EpisodeChanged(_) => {
                    keep_last_output(&mut last_output, recorder.take())?;
                    open_new = true;
                }
                AutomationEvent::Stop(reason) => {
                    last_stop_reason = Some(reason);
                    keep_last_output(&mut last_output, recorder.take())?;
                }
                AutomationEvent::ProtectedPlaybackBlocked => {
                    keep_last_output(&mut last_output, recorder.take())?;
                }
                _ => {}
            }
            if open_new {
                // The encoder geometry follows the first recorded frame, so
                // the crop and any upscale planned for it are what gets
                // encoded; later frames are fitted to it.
                let geometry = result
                    .output
                    .as_ref()
                    .map(|f| (f.width as usize, f.height as usize))
                    .unwrap_or((w as usize, h as usize));
                recorder = Some(open_basic_recorder(
                    &out_dir,
                    session.episode_title(),
                    geometry,
                    fps,
                    encoder,
                )?);
            }

            if let (Some(rec), Some(out)) = (recorder.as_mut(), result.output.as_ref()) {
                write_basic_video(rec, out, qpc_start, freq)?;
                // Keep the audio track locked to the QPC wall clock exactly
                // like the window capture path does.
                let now_hns = crate::capture::qpc_delta_to_hns(win::qpc_now() - qpc_start, freq);
                let frame_dur_hns = 10_000_000 / fps as i64;
                let target_samples =
                    ((now_hns.max(0) as u64 + frame_dur_hns as u64) * 48000) / 10_000_000;
                if pcm.is_empty() && rec.audio_samples_written < target_samples {
                    let missing = (target_samples - rec.audio_samples_written).min(24_000) as usize;
                    if missing > 0 {
                        pcm = vec![0u8; missing * 4];
                    }
                }
                if !pcm.is_empty() {
                    let sample_frames = (pcm.len() / 4) as u64;
                    let a_ts = (rec.audio_samples_written * 10_000_000 / 48000) as i64;
                    let a_dur = (sample_frames * 10_000_000 / 48000) as i64;
                    rec.writer.write_audio(&pcm, a_ts, a_dur)?;
                    rec.audio_samples_written += sample_frames;
                }
                frames_c.store(rec.v_idx, Ordering::Relaxed);
            }

            let spent = tick.elapsed();
            if spent < frame_interval {
                std::thread::sleep(frame_interval - spent);
            }
        }

        keep_last_output(&mut last_output, recorder.take())?;
        if keep_awake {
            cd::set_keep_awake(false);
        }
        Ok(BasicSummary {
            output: last_output.unwrap_or_else(|| out_dir.clone()),
            frames: frames_c.load(Ordering::Relaxed),
            duration_ms: session_started.elapsed().as_millis() as u64,
            backend: "Monitor region capture (GDI) + WASAPI loopback + Media Foundation H.264/AAC"
                .into(),
            last_stop_reason,
        })
    });

    Ok(BasicHandle {
        stop,
        started: Instant::now(),
        frames,
        worker: Some(inner),
    })
}

/// Open one MP4 sink writer for a recording that is starting. The geometry
/// comes from the first frame the session prepared, so the crop and the
/// planned upscale are what the encoder is told about.
#[cfg(windows)]
fn open_basic_recorder(
    out_dir: &Path,
    episode_title: Option<&str>,
    geometry: (usize, usize),
    fps: u32,
    encoder: EncoderPreference,
) -> R<BasicRecorder> {
    use disc_os_ffi::capture_win as win;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Cannot create the capture folder {}: {e}", out_dir.display()))?;
    let mut writer = win::Mp4SinkWriter::create()?;
    match encoder {
        EncoderPreference::Hardware => writer.enable_hardware_transforms()?,
        // Auto prefers the hardware encoder and falls back to software on
        // its own; Software simply never requests the hardware transform.
        EncoderPreference::Auto | EncoderPreference::Software => {
            let _ = writer.enable_hardware_transforms();
        }
    }
    let out = plan_output_path(out_dir, episode_title, SystemTime::now());
    writer.open_url(&out)?;
    writer.configure_video(
        geometry.0,
        geometry.1,
        fps,
        disc_os_ffi::media_mf::VideoCodec::H264,
        disc_os_ffi::media_mf::PixelFormat::Nv12,
    )?;
    writer.configure_audio()?;
    writer.begin_writing()?;
    Ok(BasicRecorder {
        writer,
        output: out,
        width: geometry.0,
        height: geometry.1,
        frame_dur_hns: 10_000_000 / fps as i64,
        v_idx: 0,
        audio_samples_written: 0,
        last_v_ts: -1,
        nv12: vec![0u8; geometry.0 * geometry.1 * 3 / 2],
    })
}

/// Finalise a recording, keeping the last finished file: an idle recorder
/// must not clobber the file a previous recording produced.
#[cfg(windows)]
fn keep_last_output(last: &mut Option<PathBuf>, recorder: Option<BasicRecorder>) -> R<()> {
    if let Some(out) = finish_basic_recorder(recorder)? {
        *last = Some(out);
    }
    Ok(())
}

/// Finalise one recording and tag its audio track, returning the file.
#[cfg(windows)]
fn finish_basic_recorder(recorder: Option<BasicRecorder>) -> R<Option<PathBuf>> {
    match recorder {
        Some(rec) => {
            rec.writer.finalize()?;
            tag_captured_mp4(&rec.output);
            Ok(Some(rec.output))
        }
        None => Ok(None),
    }
}

#[cfg(windows)]
fn tag_captured_mp4(path: &Path) {
    let _ = crate::mp4_mux::tag_mp4_audio_tracks(
        path,
        &[crate::mp4_mux::AudioTrackTag {
            language_iso639_2: "eng".into(),
            is_default: true,
            alternate_group: 1,
        }],
    );
}

/// Convert one prepared frame to NV12 and write it with a real QPC wall-clock
/// timestamp, fitting it to the pinned encoder geometry when the crop moved.
#[cfg(windows)]
fn write_basic_video(rec: &mut BasicRecorder, frame: &Frame, qpc_start: i64, freq: i64) -> R<()> {
    use disc_os_ffi::capture_win as win;
    let fitted = fit_to_encoder(frame, rec.width as u32, rec.height as u32)?;
    crate::capture::bgra_to_nv12(&fitted.bgra, rec.width, rec.height, &mut rec.nv12);
    let now_hns = crate::capture::qpc_delta_to_hns(win::qpc_now() - qpc_start, freq);
    let v_ts = if rec.v_idx == 0 {
        0
    } else {
        now_hns.max(rec.last_v_ts + 1)
    };
    rec.last_v_ts = v_ts;
    rec.writer.write_video(&rec.nv12, v_ts, rec.frame_dur_hns)?;
    rec.v_idx += 1;
    Ok(())
}

/// Off Windows there is no MP4 sink writer yet, so the Basic mode says so
/// instead of pretending to record.
#[cfg(not(windows))]
pub fn start_basic_capture(_settings: &EngineSettings, _out_dir: PathBuf) -> R<BasicHandle> {
    Err(
        "Basic capture recording needs the Windows capture path (monitor region grab, WASAPI \
         loopback and the Media Foundation MP4 writer); this platform has no video encoder yet"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor(index: usize, x: i32, y: i32, w: u32, h: u32, primary: bool, scale: u32) -> MonitorInfo {
        MonitorInfo {
            id: format!("monitor:{index}"),
            index,
            name: format!("Display {index}"),
            bounds: CaptureRect::new(x, y, w, h),
            primary,
            scale_percent: scale,
        }
    }

    /// Every pixel shifts by exactly 5 luma levels between seeds, so the
    /// channel delta is a uniform 15: detection on at threshold 12, off at 20.
    fn gentle_frame(seed: u32) -> Frame {
        let mut frame = Frame::solid([0, 0, 0, 255], 96, 96, u64::from(seed) * 33);
        for y in 8..88 {
            for x in 8..88 {
                let v = (40 + (x * 3 + y * 7) % 100 + seed * 5) as u8;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        frame
    }

    /// A letterboxed moving picture with a burned-in overlay: noise fills the
    /// picture area and shifts by 13 levels between frames; a solid bright
    /// band never moves.
    fn scene_frame(seed: u32) -> Frame {
        let mut frame = Frame::solid([0, 0, 0, 255], 96, 96, u64::from(seed) * 33);
        for y in 8..88 {
            for x in 8..88 {
                let v = ((x * 17 + y * 29 + seed.wrapping_mul(13)) % 220 + 20) as u8;
                frame.set_pixel(x, y, [v, v, v, 255]);
            }
        }
        for y in 60..64 {
            for x in 40..52 {
                frame.set_pixel(x, y, [240, 240, 240, 255]);
            }
        }
        frame
    }

    #[test]
    fn focus_resolution_pins_the_chosen_monitor() {
        let monitors = vec![
            monitor(0, 0, 0, 1920, 1080, true, 100),
            monitor(1, 1920, 0, 1280, 1024, false, 150),
        ];
        assert_eq!(
            resolve_focus(&MonitorFocus::Primary, &monitors).unwrap(),
            Some(0)
        );
        assert_eq!(
            resolve_focus(&MonitorFocus::Index(1), &monitors).unwrap(),
            Some(1)
        );
        assert_eq!(
            resolve_focus(&MonitorFocus::AutoDetect, &monitors).unwrap(),
            None
        );
        assert!(resolve_focus(&MonitorFocus::Index(5), &monitors).is_err());
        assert!(resolve_focus(&MonitorFocus::Primary, &[]).is_err());

        assert_eq!(
            resolve_capture_region(&MonitorFocus::Primary, &monitors).unwrap(),
            CaptureRect::new(0, 0, 1920, 1080)
        );
        assert_eq!(
            resolve_capture_region(&MonitorFocus::Index(1), &monitors).unwrap(),
            CaptureRect::new(1920, 0, 1280, 1024)
        );
        // AutoDetect captures the union of every monitor.
        assert_eq!(
            resolve_capture_region(&MonitorFocus::AutoDetect, &monitors).unwrap(),
            CaptureRect::new(0, 0, 3200, 1080)
        );
        assert!(resolve_capture_region(&MonitorFocus::AutoDetect, &[]).is_err());
    }

    #[test]
    fn capture_dimensions_convert_virtualised_bounds() {
        let scaled = monitor(0, 0, 0, 1280, 720, true, 150);
        // A DPI-aware process gets physical bounds: the size is the bounds.
        assert_eq!(capture_dimensions(&scaled, true), (1280, 720));
        // Without awareness the bounds are virtualised logical pixels and the
        // desktop scale converts them back to physical - no black box.
        assert_eq!(capture_dimensions(&scaled, false), (1920, 1080));
        // At 100% scaling both paths agree.
        let plain = monitor(1, 0, 0, 1921, 1081, false, 100);
        assert_eq!(capture_dimensions(&plain, true), (1920, 1080));
        assert_eq!(capture_dimensions(&plain, false), (1920, 1080));

        // Region sizing uses the dominant monitor's scale.
        let monitors = vec![
            monitor(0, 0, 0, 1920, 1080, true, 100),
            monitor(1, 1920, 0, 1280, 720, false, 150),
        ];
        let region = CaptureRect::new(1920, 0, 1280, 720);
        assert_eq!(physical_region_dimensions(&region, &monitors, true), (1280, 720));
        assert_eq!(physical_region_dimensions(&region, &monitors, false), (1920, 1080));
        // A region touching no monitor falls back to 100%.
        let unknown = CaptureRect::new(9000, 9000, 640, 480);
        assert_eq!(physical_region_dimensions(&unknown, &monitors, false), (640, 480));
    }

    #[test]
    fn overlay_region_is_the_largest_still_block() {
        let prev = scene_frame(1);
        let cur = scene_frame(2);
        let crop = Rect::new(8, 8, 80, 80);
        // The burned-in band inside a moving picture is the overlay.
        assert_eq!(
            find_overlay_region(&cur, &prev, crop, 12).unwrap(),
            Rect::new(40, 60, 12, 4)
        );
        // Everything moving: no overlay.
        let all_moving = Frame::solid([100, 100, 100, 255], 64, 64, 0);
        let mut shifted = all_moving.clone();
        for y in 0..64 {
            for x in 0..64 {
                shifted.set_pixel(x, y, [101, 100, 100, 255]);
            }
        }
        assert!(find_overlay_region(&shifted, &all_moving, Rect::new(0, 0, 64, 64), 12).is_none());
        // Everything still (a frozen scene): too much for an overlay.
        assert!(find_overlay_region(&prev, &prev, crop, 12).is_none());
        // A still region below the pixel floor is noise, not an overlay.
        let tiny_prev = scene_frame(1);
        let mut tiny_cur = scene_frame(2);
        for y in 60..64 {
            for x in 40..52 {
                tiny_cur.set_pixel(x, y, [120, 120, 120, 255]);
            }
        }
        // The 12x4 band was overwritten with moving pixels, leaving nothing.
        assert!(find_overlay_region(&tiny_cur, &tiny_prev, crop, 12).is_none());
        // Mismatched frame sizes refuse instead of panicking.
        let small = Frame::solid([0, 0, 0, 255], 32, 32, 0);
        assert!(find_overlay_region(&small, &prev, crop, 12).is_none());
    }

    #[test]
    fn basic_session_records_crops_and_reconstructs_the_overlay() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            ..Default::default()
        };
        settings.auto_crop = true;
        settings.inpaint_overlays = true;
        let mut session = BasicSession::new(&settings);

        // The first frame has no predecessor to compare against.
        let r0 = session.step(&scene_frame(0), None, None).unwrap();
        assert_eq!(r0.action, AutomationEvent::None);
        assert!(r0.output.is_none());
        assert!(r0.content.is_none());

        // The content streak starts the recording on the fourth frame.
        let mut started = None;
        for i in 1..=3 {
            let r = session.step(&scene_frame(i), None, None).unwrap();
            if r.action == AutomationEvent::Start {
                started = Some((i, r));
            }
        }
        let (start_i, start_r) = started.expect("the streak must start the recording");
        assert_eq!(start_i, 3);
        assert_eq!(session.phase(), CapturePhase::Recording);
        // The located picture is the letterboxed video area.
        let (raw, refined) = start_r.content.unwrap();
        assert_eq!(raw, Rect::new(8, 8, 80, 80));
        assert_eq!(refined, Rect::new(8, 8, 80, 80));
        // The recorded output is already cropped to the picture.
        let out = start_r.output.unwrap();
        assert_eq!((out.width, out.height), (80, 80));

        // The next frame keeps recording: the crop is sticky, the overlay was
        // located and reconstructed, not copied through.
        let r4 = session.step(&scene_frame(4), None, None).unwrap();
        assert_eq!(r4.action, AutomationEvent::None);
        assert_eq!(session.crop().unwrap(), Rect::new(8, 8, 80, 80));
        assert_eq!(session.overlay().unwrap(), Rect::new(40, 60, 12, 4));
        let out = r4.output.unwrap();
        assert_eq!((out.width, out.height), (80, 80));
        // Inside the crop the overlay sat at (32, 52); after reconstruction
        // its pixels are blended from the surrounding picture, not the band.
        let reconstructed = out.pixel(37, 53);
        assert_ne!(reconstructed, [240, 240, 240, 255]);
        // Picture pixels away from the overlay survive untouched.
        assert!(out.pixel(10, 10)[0] < 240);

        // Five silent black frames stop the recording (1s at 5 fps).
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        let mut stopped = None;
        for i in 0..8 {
            let r = session.step(&black, None, None).unwrap();
            if let AutomationEvent::Stop(reason) = r.action {
                stopped = Some((i, reason));
                break;
            }
        }
        assert_eq!(stopped, Some((4, StopReason::Silent)));
        assert_eq!(session.phase(), CapturePhase::Idle);
        // A stopped session records nothing and drops its crop.
        let r_idle = session.step(&scene_frame(9), None, None).unwrap();
        assert!(r_idle.output.is_none());
        assert!(session.crop().is_none());
    }

    #[test]
    fn basic_session_upscale_hook_changes_the_recorded_geometry() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 60,
            upscale_target: Some(240),
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        for i in 0..4 {
            session.step(&scene_frame(i), None, None).unwrap();
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        // The whole 96x96 frame upscales to the shared plan: 240 high, even
        // width following the aspect - exactly what the shared hook plans.
        let r = session.step(&scene_frame(5), None, None).unwrap();
        let out = r.output.unwrap();
        let expected = upscale::plan_dimensions(96, 96, Some(240)).unwrap().unwrap();
        assert_eq!((out.width, out.height), expected);
        assert_eq!(expected, (240, 240));
        // Without a target the frame keeps the captured resolution.
        let mut plain = BasicSettings {
            fps: 5,
            silent_seconds: 60,
            ..Default::default()
        };
        plain.auto_crop = false;
        let mut session = BasicSession::new(&plain);
        for i in 0..4 {
            session.step(&scene_frame(i), None, None).unwrap();
        }
        let r = session.step(&scene_frame(5), None, None).unwrap();
        let out = r.output.unwrap();
        assert_eq!((out.width, out.height), (96, 96));
    }

    #[test]
    fn session_setting_updates_apply_immediately_or_wait_for_idle() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        for i in 0..4 {
            session.step(&gentle_frame(i), None, None).unwrap();
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        assert_eq!(session.policy().stop_silent_frames, 5);

        // Detection parameters land on the next frame; frame thresholds wait.
        settings.silent_seconds = 2;
        settings.motion_threshold = 20;
        session.update_settings(&settings);
        assert_eq!(session.settings().motion_threshold, 20);
        assert_eq!(session.policy().stop_silent_frames, 5);
        // The previous frame was gentle_frame(3): one seed step is a 15-level
        // channel delta, below the new threshold of 20.
        let r = session.step(&gentle_frame(4), None, None).unwrap();
        assert!(
            r.content.is_none(),
            "a threshold above the picture motion must refuse detection"
        );

        // Run the recording down with the old policy: 5 silent frames stop it.
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        let mut stopped = false;
        for _ in 0..8 {
            if let AutomationEvent::Stop(_) = session.step(&black, None, None).unwrap().action {
                stopped = true;
                break;
            }
        }
        assert!(stopped);
        assert_eq!(session.phase(), CapturePhase::Idle);

        // The pending thresholds land as soon as the controller is idle.
        session.step(&gentle_frame(20), None, None).unwrap();
        assert_eq!(session.policy().stop_silent_frames, 10);
    }

    #[test]
    fn manual_start_and_stop_bypass_the_streak() {
        let mut settings = BasicSettings {
            fps: 5,
            silent_seconds: 1,
            auto_start: false,
            auto_stop: false,
            ..Default::default()
        };
        settings.auto_crop = false;
        let mut session = BasicSession::new(&settings);
        // Auto-start is off: even a long content streak never starts.
        for i in 0..8 {
            let r = session.step(&scene_frame(i), None, None).unwrap();
            assert_eq!(r.action, AutomationEvent::None);
        }
        assert_eq!(session.phase(), CapturePhase::Idle);
        // The user starts explicitly; recording produces output at once.
        session.start_manual();
        assert_eq!(session.phase(), CapturePhase::Recording);
        let r = session.step(&scene_frame(9), None, None).unwrap();
        assert!(r.output.is_some());
        // Auto-stop is off: silence never stops it, and the duration cap is
        // lifted, so the recording runs until the user stops it.
        let black = Frame::solid([0, 0, 0, 255], 96, 96, 999);
        for _ in 0..20 {
            let r = session.step(&black, None, None).unwrap();
            assert_eq!(r.action, AutomationEvent::None);
        }
        assert_eq!(session.phase(), CapturePhase::Recording);
        session.stop_manual();
        assert_eq!(session.phase(), CapturePhase::Idle);
        let r = session.step(&scene_frame(10), None, None).unwrap();
        assert!(r.output.is_none());
    }

    #[test]
    fn output_paths_are_sanitised_stamped_and_collision_safe() {
        let dir = std::env::temp_dir().join(format!(
            "disc_basic_paths-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let started = SystemTime::UNIX_EPOCH + Duration::from_secs(1_704_067_200);

        let path = plan_output_path(&dir, Some("Show S01E02: The Ending!"), started);
        assert!(path.starts_with(&dir));
        assert!(path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("Show_S01E02_The_Ending_2024-01-01_000000"));
        assert_eq!(path.extension().unwrap(), "mp4");

        // A title of nothing usable falls back to the neutral name.
        let plain = plan_output_path(&dir, Some("  !!!  "), started);
        assert!(plain
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("capture_2024-01-01_000000"));
        // A missing title too.
        let none = plan_output_path(&dir, None, started);
        assert!(none
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("capture_2024-01-01_000000"));

        // The same name twice gets a collision suffix.
        fs::write(&path, b"x").unwrap();
        let second = plan_output_path(&dir, Some("Show S01E02: The Ending!"), started);
        assert_ne!(second, path);
        assert!(second
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("-2.mp4"));
        fs::write(&second, b"x").unwrap();
        let third = plan_output_path(&dir, Some("Show S01E02: The Ending!"), started);
        assert!(third
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("-3.mp4"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn civil_dates_match_known_timestamps() {
        // 2024-01-01T00:00:00Z and 2025-01-01T00:00:00Z.
        assert_eq!(civil_from_unix(1_704_067_200), (2024, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_735_689_600), (2025, 1, 1, 0, 0, 0));
        // The epoch itself, and a leap day at 12:30 UTC.
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_709_209_800), (2024, 2, 29, 12, 30, 0));
        // Negative seconds still land on a valid civil date.
        let (y, m, d, _, _, _) = civil_from_unix(-86_400);
        assert_eq!((y, m, d), (1969, 12, 31));
    }

    #[test]
    fn encoder_fit_resizes_to_exact_geometry() {
        let frame = Frame::solid([10, 20, 30, 255], 64, 64, 7);
        // Already the right size: unchanged.
        let same = fit_to_encoder(&frame, 64, 64).unwrap();
        assert_eq!(same, frame);
        // Any other geometry is fitted exactly, opaque and timestamped.
        let fitted = fit_to_encoder(&frame, 32, 32).unwrap();
        assert_eq!((fitted.width, fitted.height), (32, 32));
        assert_eq!(fitted.pts_ms, 7);
        for px in fitted.bgra.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }
        // A solid frame stays solid through the resize.
        assert_eq!(fitted.pixel(16, 16), [10, 20, 30, 255]);
        assert!(fit_to_encoder(&frame, 0, 32).is_err());
    }

    #[test]
    fn recording_reports_an_honest_capability_error_off_windows() {
        assert_eq!(recording_supported(), cfg!(windows));
        #[cfg(not(windows))]
        {
            let err = start_basic_capture(&EngineSettings::default(), std::env::temp_dir())
                .unwrap_err();
            assert!(err.contains("Windows"), "the error must name the requirement: {err}");
            assert!(err.contains("encoder"), "the error must name the missing piece: {err}");
        }
        #[cfg(windows)]
        {
            // On Windows the real path runs; a headless check cannot start a
            // recorder, but the capability must report true.
            assert!(recording_supported());
        }
    }
}
