// Stream capture: DXGI Desktop Duplication (D3D11) + WASAPI Audio Loopback
// + Windows Media Foundation H.264/AAC MP4 SinkWriter with QPC wall-clock A/V sync.

use crate::disc::R;
use crate::recording_pause::{PauseController, PauseStatus};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(windows)]
use disc_os_ffi::encode_settings::{
    cfr_frame_duration_hns, cfr_frame_timestamp_hns, AudioTrackSettings, VideoEncodeSettings,
};

#[derive(Clone, Debug)]
pub struct CaptureSource {
    pub id: String,
    pub label: String,
    pub hwnd: isize,
}

/// Persisted capture framing resolved from `studio.json` (`capture.source`,
/// `capture.region`, `capture.region_mode`, `capture.dpi_framing`,
/// `capture.window_method`, `capture.capture_cursor`) and passed into real
/// video recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureFraming {
    pub source: crate::capture_select::SourceSelection,
    pub region: Option<(i32, i32, u32, u32)>,
    pub region_mode: crate::capture_select::RegionMode,
    pub dpi_framing: bool,
    pub window_method: disc_os_ffi::capture_devices::WindowCaptureMethod,
    pub capture_cursor: bool,
}

impl CaptureFraming {
    pub fn from_settings(settings: &crate::capture_select::CaptureSettings) -> Self {
        Self {
            source: settings.source.clone(),
            region: settings.region,
            region_mode: settings.region_mode,
            dpi_framing: settings.dpi_framing,
            window_method: settings.window_method,
            capture_cursor: settings.capture_cursor,
        }
    }

    pub fn capture_options(&self) -> disc_os_ffi::capture_devices::WindowCaptureOptions {
        disc_os_ffi::capture_devices::WindowCaptureOptions {
            method: self.window_method,
            capture_cursor: self.capture_cursor,
        }
    }
}

/// Select the enumerated `CaptureSource` matching a saved `SourceSelection`.
pub fn resolve_source_for_selection(
    sources: &[CaptureSource],
    selection: &crate::capture_select::SourceSelection,
    displays: &[crate::capture_select::DisplayRecord],
) -> Option<CaptureSource> {
    use crate::capture_select::SourceSelection;
    let wanted_id = match selection {
        SourceSelection::Monitor(index) => Some(format!("monitor:{index}")),
        SourceSelection::DisplayId(id) => displays
            .iter()
            .position(|d| d.matches_id(id))
            .map(|index| format!("monitor:{index}")),
        SourceSelection::Window(id) => Some(format!("hwnd:{id}")),
        SourceSelection::Primary => displays
            .iter()
            .position(|d| d.primary)
            .or_else(|| (!displays.is_empty()).then_some(0))
            .map(|index| format!("monitor:{index}")),
        SourceSelection::Auto
        | SourceSelection::All
        | SourceSelection::Monitors(_)
        | SourceSelection::DisplayIds(_) => None,
    };
    if let Some(id) = wanted_id {
        if let Some(found) = sources.iter().find(|s| s.id == id) {
            return Some(found.clone());
        }
        if let Some(idx_str) = id.strip_prefix("monitor:") {
            let alt = format!("screen:{idx_str}");
            if let Some(found) = sources.iter().find(|s| s.id == alt) {
                return Some(found.clone());
            }
        }
    }
    sources.first().cloned()
}

/// Resolve the virtual-desktop grab rectangle for a real video recording from
/// the chosen `CaptureSource` and persisted `CaptureFraming`.
pub fn resolve_recording_plan(
    source: &CaptureSource,
    framing: &CaptureFraming,
    displays: &[crate::capture_select::DisplayRecord],
    windows: &[crate::capture_select::WindowRecord],
) -> R<crate::capture_select::ResolvedCapture> {
    use crate::capture_select::SourceSelection;
    let effective_source = if !matches!(framing.source, SourceSelection::Auto) {
        framing.source.clone()
    } else if let Some(hwnd_str) = source.id.strip_prefix("hwnd:") {
        if let Ok(id) = hwnd_str.parse::<u64>() {
            SourceSelection::Window(id)
        } else {
            SourceSelection::Primary
        }
    } else if let Some(mon_str) = source
        .id
        .strip_prefix("monitor:")
        .or_else(|| source.id.strip_prefix("screen:"))
    {
        if let Ok(index) = mon_str.parse::<usize>() {
            SourceSelection::Monitor(index)
        } else {
            SourceSelection::DisplayId(source.id.clone())
        }
    } else {
        SourceSelection::Primary
    };
    crate::capture_select::resolve_selection(
        &effective_source,
        displays,
        windows,
        framing.region,
        framing.dpi_framing,
    )
}

/// Complete cross-platform recording plan for Window-mode stream capture:
/// resolves source selection, manual crop, AI content region detection,
/// DPI framing, grab strategy, and even-snapped output dimensions matching
/// the resolved crop size (with zero stretch and zero black bars).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowRecordingPlan {
    pub resolved: Option<crate::capture_select::ResolvedCapture>,
    pub hwnd: isize,
    pub custom_grab: Option<disc_os_ffi::capture_devices::CaptureRect>,
    pub dxgi_display_index: Option<usize>,
    pub output_width: u32,
    pub output_height: u32,
}

pub fn plan_window_recording_with_probe<F>(
    source: &CaptureSource,
    framing: &CaptureFraming,
    displays: &[crate::capture_select::DisplayRecord],
    windows: &[crate::capture_select::WindowRecord],
    fallback_dims: (i32, i32),
    mut probe: F,
) -> R<WindowRecordingPlan>
where
    F: FnMut(&disc_os_ffi::capture_devices::CaptureRect) -> R<crate::capture_select::GrabbedFrame>,
{
    use crate::capture_select::{RegionMode, SourceSelection};
    use disc_os_ffi::capture_devices as cd;

    let mut plan = if !displays.is_empty() {
        Some(resolve_recording_plan(source, framing, displays, windows)?)
    } else {
        None
    };
    if let Some(ref mut resolved) = plan {
        if resolved.crop.is_none() && framing.region_mode == RegionMode::Ai {
            let frame = probe(&resolved.grab)?;
            disc_os_ffi::capture_devices::validate_framebuffer_coverage(
                resolved.grab,
                frame.width as usize,
                frame.height as usize,
                resolved.selection.is_window(),
            )?;
            if let Ok(detection) = crate::capture_select::detect_region(&frame, true) {
                let proposed = detection.proposed;
                let grab = cd::CaptureRect::new(
                    resolved.scope.x + proposed.left,
                    resolved.scope.y + proposed.top,
                    proposed.width(),
                    proposed.height(),
                )
                .even();
                if grab.width >= 2 && grab.height >= 2 {
                    resolved.crop = Some(proposed);
                    resolved.grab = grab;
                    resolved.width = grab.width;
                    resolved.height = grab.height;
                }
            }
        }
    }

    let hwnd = match plan.as_ref().map(|p| &p.selection) {
        Some(SourceSelection::Window(id)) => *id as isize,
        Some(SourceSelection::Monitor(idx)) => {
            if *idx == 0 {
                0
            } else {
                -(*idx as isize)
            }
        }
        Some(SourceSelection::DisplayId(id)) => {
            let idx = displays.iter().position(|d| d.matches_id(id)).unwrap_or(0);
            if idx == 0 {
                0
            } else {
                -(idx as isize)
            }
        }
        _ => source.hwnd,
    };

    let custom_grab = plan.as_ref().and_then(|resolved| {
        let multi = matches!(
            resolved.selection,
            SourceSelection::All
                | SourceSelection::Monitors(_)
                | SourceSelection::DisplayIds(_)
        );
        if resolved.crop.is_some() || multi || !framing.dpi_framing {
            Some(resolved.grab.even())
        } else {
            None
        }
    });
    let dxgi_display_index = if custom_grab.is_none() && hwnd <= 0 {
        Some(if hwnd == 0 { 0 } else { (-hwnd) as usize })
    } else {
        None
    };

    let (raw_w, raw_h) = match custom_grab {
        Some(grab) => (grab.width as i32, grab.height as i32),
        None => match plan.as_ref() {
            Some(resolved) => (resolved.width as i32, resolved.height as i32),
            None => fallback_dims,
        },
    };
    let output_width = (raw_w.max(2) as u32) & !1;
    let output_height = (raw_h.max(2) as u32) & !1;
    Ok(WindowRecordingPlan {
        resolved: plan,
        hwnd,
        custom_grab,
        dxgi_display_index,
        output_width,
        output_height,
    })
}

pub struct CaptureHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    pause: Arc<Mutex<PauseController>>,
    _output: PathBuf,
    worker: Option<JoinHandle<R<CaptureSummary>>>,
}

#[derive(Clone, Debug)]
pub struct CaptureSummary {
    pub output: PathBuf,
    pub frames: u64,
    pub duration_ms: u64,
    pub backend: String,
}

impl CaptureHandle {
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }
    pub fn finished(&self) -> bool {
        self.worker.as_ref().is_none_or(JoinHandle::is_finished)
    }
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }
    pub fn stop(mut self) -> R<CaptureSummary> {
        let end = Instant::now();
        if let Ok(mut clock) = self.pause.lock() {
            clock.finish_recording(end);
        }
        self.stop.store(true, Ordering::SeqCst);
        crate::recording_pause::clear_active(&self.pause);
        match self.worker.take() {
            Some(j) => j.join().map_err(|_| "Capture worker panicked".to_string())?,
            None => Err("Capture already stopped".into()),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_worker_for_test(
        output: PathBuf,
        frames: u64,
        worker: JoinHandle<R<CaptureSummary>>,
    ) -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
            frames: Arc::new(AtomicU64::new(frames)),
            pause: Arc::new(Mutex::new(PauseController::new())),
            _output: output,
            worker: Some(worker),
        }
    }
}

/// The capture modes the product offers on the capture page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CaptureMode {
    /// The direct capture of the selected source.
    Window,
    /// The hands-free recording mode of the capture engine.
    Automatic,
    /// The studio session mode of the capture engine.
    Studio,
}

impl CaptureMode {
    /// The label the mode row shows.
    pub fn label(self) -> &'static str {
        match self {
            CaptureMode::Window => "Window",
            CaptureMode::Automatic => "Automatic",
            CaptureMode::Studio => "Studio",
        }
    }

    /// Every mode, in the order the mode row shows them.
    pub fn all() -> [CaptureMode; 3] {
        [
            CaptureMode::Window,
            CaptureMode::Automatic,
            CaptureMode::Studio,
        ]
    }

    /// The capture engine mode this product mode runs, when it runs one.
    pub fn engine_mode(self) -> Option<crate::screen_capture::engine::EngineMode> {
        match self {
            CaptureMode::Window => None,
            CaptureMode::Automatic => Some(crate::screen_capture::engine::EngineMode::Standard),
            CaptureMode::Studio => Some(crate::screen_capture::engine::EngineMode::Studio),
        }
    }
}

/// A capture the product is running: the direct capture of a source or one
/// of the capture engine's modes.
pub enum ActiveCapture {
    /// The direct capture of the selected source.
    Window(CaptureHandle),
    /// One of the capture engine's modes.
    Engine(crate::screen_capture::engine::CaptureHandle),
}

impl ActiveCapture {
    /// The number of frames captured so far.
    pub fn frames(&self) -> u64 {
        match self {
            ActiveCapture::Window(handle) => handle.frames(),
            ActiveCapture::Engine(handle) => handle.frames(),
        }
    }

    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        match self {
            ActiveCapture::Window(handle) => handle.elapsed(),
            ActiveCapture::Engine(handle) => handle.elapsed(),
        }
    }

    /// Whether the capture worker has exited.
    pub fn finished(&self) -> bool {
        match self {
            ActiveCapture::Window(handle) => handle.finished(),
            ActiveCapture::Engine(handle) => handle.finished(),
        }
    }

    /// The pause controller shared with this capture's recording sink.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        match self {
            ActiveCapture::Window(handle) => handle.pause_controller(),
            ActiveCapture::Engine(handle) => handle.pause_controller(),
        }
    }

    /// The current pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        match self {
            ActiveCapture::Window(handle) => handle.pause_status(),
            ActiveCapture::Engine(handle) => handle.pause_status(),
        }
    }

    /// Whether this active capture runs through the capture engine rather than direct window capture.
    pub fn is_engine(&self) -> bool {
        matches!(self, ActiveCapture::Engine(_))
    }

    /// Stop the capture and collect what it produced.
    pub fn stop(self) -> R<crate::screen_capture::engine::CaptureSummary> {
        match self {
            ActiveCapture::Window(handle) => handle.stop().map(|summary| {
                crate::screen_capture::engine::CaptureSummary {
                    mode: crate::screen_capture::engine::EngineMode::Standard,
                    output: summary.output,
                    frames: summary.frames,
                    duration_ms: summary.duration_ms,
                    backend: summary.backend,
                    chapters_sidecar: None,
                    warnings: Vec::new(),
                }
            }),
            ActiveCapture::Engine(handle) => handle.stop(),
        }
    }
}

fn wait_until_active(
    pause: &Arc<Mutex<PauseController>>,
    target_ns: u128,
    stop: &AtomicBool,
    mut on_paused: impl FnMut(),
) -> bool {
    loop {
        if stop.load(Ordering::Relaxed) {
            return true;
        }
        let (paused, now_ns) = match pause.lock() {
            Ok(controller) => (
                controller.is_paused(),
                controller.recorded_duration().as_nanos(),
            ),
            Err(_) => (false, 0),
        };
        if paused {
            on_paused();
            thread::sleep(Duration::from_millis(5));
            continue;
        }
        if now_ns >= target_ns {
            return false;
        }
        let wait = (target_ns - now_ns).min(5_000_000).max(200_000) as u64;
        thread::sleep(Duration::from_nanos(wait));
    }
}

fn pause_snapshot(pause: &Arc<Mutex<PauseController>>) -> (bool, bool, Duration) {
    match pause.lock() {
        Ok(mut controller) => {
            let paused = controller.is_paused();
            let resume_key = if paused { false } else { controller.take_resume_keyframe() };
            (paused, resume_key, controller.recorded_duration())
        }
        Err(_) => (false, false, Duration::ZERO),
    }
}

/// Convert BGRA8888 (top-down, w*h*4) to NV12 (Y plane w*h + interleaved UV plane w*h/2).
pub fn bgra_to_nv12(bgra: &[u8], w: usize, h: usize, nv12: &mut [u8]) {
    let y_len = w * h;
    let (y_plane, uv_plane) = nv12.split_at_mut(y_len);
    for y in 0..h {
        let row = y * w * 4;
        let y_row = y * w;
        for x in 0..w {
            let p = row + x * 4;
            let b = bgra[p] as i32;
            let g = bgra[p + 1] as i32;
            let r = bgra[p + 2] as i32;
            let yy = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[y_row + x] = yy.clamp(16, 235) as u8;
        }
        if y % 2 == 0 {
            let uv_row = (y / 2) * w;
            let row2 = (y + 1).min(h - 1) * w * 4;
            for x in (0..w).step_by(2) {
                let p00 = row + x * 4;
                let p01 = row + (x + 1).min(w - 1) * 4;
                let p10 = row2 + x * 4;
                let p11 = row2 + (x + 1).min(w - 1) * 4;
                let b = (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32) >> 2;
                let g = (bgra[p00 + 1] as i32 + bgra[p01 + 1] as i32 + bgra[p10 + 1] as i32 + bgra[p11 + 1] as i32) >> 2;
                let r = (bgra[p00 + 2] as i32 + bgra[p01 + 2] as i32 + bgra[p10 + 2] as i32 + bgra[p11 + 2] as i32) >> 2;
                let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                uv_plane[uv_row + x] = u.clamp(16, 240) as u8;
                uv_plane[uv_row + x + 1] = v.clamp(16, 240) as u8;
            }
        }
    }
}

/// Convert BGRA8888 (top-down, `w*h*4`) to 10-bit P010 (`w*h*3` bytes: Y plane of
/// `w*h` little-endian `u16` + interleaved UV plane of `w*h/2` little-endian `u16`,
/// BT.709 limited-range 10-bit values packed into the upper 10 bits `val << 6`).
pub fn bgra_to_p010(bgra: &[u8], w: usize, h: usize, p010: &mut [u8]) {
    let y_bytes = w * h * 2;
    let (y_plane, uv_plane) = p010.split_at_mut(y_bytes);
    for y in 0..h {
        let row = y * w * 4;
        let y_row = y * w * 2;
        for x in 0..w {
            let p = row + x * 4;
            let b = bgra[p] as i32;
            let g = bgra[p + 1] as i32;
            let r = bgra[p + 2] as i32;
            let y10 = (((748 * r + 2516 * g + 254 * b + 512) >> 10) + 64).clamp(64, 940) as u16;
            let le = (y10 << 6).to_le_bytes();
            y_plane[y_row + x * 2] = le[0];
            y_plane[y_row + x * 2 + 1] = le[1];
        }
        if y % 2 == 0 {
            let uv_row = (y / 2) * w * 2;
            let row2 = (y + 1).min(h - 1) * w * 4;
            for x in (0..w).step_by(2) {
                let p00 = row + x * 4;
                let p01 = row + (x + 1).min(w - 1) * 4;
                let p10 = row2 + x * 4;
                let p11 = row2 + (x + 1).min(w - 1) * 4;
                let b = (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32) >> 2;
                let g = (bgra[p00 + 1] as i32 + bgra[p01 + 1] as i32 + bgra[p10 + 1] as i32 + bgra[p11 + 1] as i32) >> 2;
                let r = (bgra[p00 + 2] as i32 + bgra[p01 + 2] as i32 + bgra[p10 + 2] as i32 + bgra[p11 + 2] as i32) >> 2;
                let u10 = (((-412 * r - 1388 * g + 1800 * b + 512) >> 10) + 512).clamp(64, 960) as u16;
                let v10 = (((1800 * r - 1635 * g - 165 * b + 512) >> 10) + 512).clamp(64, 960) as u16;
                let u_le = (u10 << 6).to_le_bytes();
                let v_le = (v10 << 6).to_le_bytes();
                uv_plane[uv_row + x * 2] = u_le[0];
                uv_plane[uv_row + x * 2 + 1] = u_le[1];
                uv_plane[uv_row + x * 2 + 2] = v_le[0];
                uv_plane[uv_row + x * 2 + 3] = v_le[1];
            }
        }
    }
}

/// Linearly resample interleaved 16-bit multichannel PCM (`1..=8` channels)
/// from `src_rate` Hz to `dst_rate` Hz, preserving every channel independently.
pub fn resample_multichannel_i16(
    src: &[i16],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Vec<i16> {
    let ch = channels.clamp(1, 8);
    if src.len() < ch || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        let aligned = (src.len() / ch) * ch;
        return src[..aligned].to_vec();
    }
    let src_frames = src.len() / ch;
    let dst_frames = (((src_frames as u64) * (dst_rate as u64) + (src_rate as u64 / 2))
        / (src_rate as u64))
        .max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * ch);
    let ratio = src_rate as f64 / dst_rate as f64;
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = pos - idx as f64;
        let inv = 1.0 - frac;
        let base_a = idx * ch;
        let base_b = next * ch;
        for c in 0..ch {
            let v = src[base_a + c] as f64 * inv + src[base_b + c] as f64 * frac;
            out.push(v.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
        }
    }
    out
}

/// Linearly resample interleaved 16-bit stereo PCM from src_rate Hz to dst_rate Hz.
pub fn resample_stereo_i16(src: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    resample_multichannel_i16(src, 2, src_rate, dst_rate)
}

/// Convert QPC tick delta to Media Foundation 100-nanosecond (HNS) units.
#[cfg(test)]
pub fn qpc_delta_to_hns(delta_ticks: i64, freq: i64) -> i64 {
    if delta_ticks <= 0 || freq <= 0 {
        return 0;
    }
    ((delta_ticks as i128 * 10_000_000) / (freq as i128)) as i64
}

#[cfg(not(windows))]
pub(crate) fn sources_from_inventory(
    displays: &[crate::capture_select::DisplayRecord],
    windows: &[crate::capture_select::WindowRecord],
) -> Vec<CaptureSource> {
    let mut out = Vec::with_capacity(displays.len() + windows.len());
    for display in displays {
        out.push(CaptureSource {
            id: format!("monitor:{}", display.index),
            label: display.name.clone(),
            hwnd: -(display.index as isize),
        });
    }
    for window in windows {
        out.push(CaptureSource {
            id: format!("hwnd:{}", window.id),
            label: window.title.clone(),
            hwnd: window.id as isize,
        });
    }
    if out.is_empty() {
        out.push(CaptureSource {
            id: "screen:0".into(),
            label: "Primary Display".into(),
            hwnd: 0,
        });
    }
    out
}

#[cfg(not(windows))]
pub fn list_sources() -> Vec<CaptureSource> {
    let (displays, windows) = crate::capture_select::list_displays_and_windows();
    sources_from_inventory(&displays, &windows)
}

fn cfr_slot_time_ns(slot: u64, fps_num: u128, fps_den: u128) -> u128 {
    (u128::from(slot) * 1_000_000_000 * fps_den) / fps_num
}

fn cfr_elapsed_slots(elapsed_ns: u128, fps_num: u128, fps_den: u128) -> u64 {
    ((elapsed_ns * fps_num) / (1_000_000_000 * fps_den)) as u64
}

fn cfr_final_frame_target(elapsed_ns: u128, fps_num: u128, fps_den: u128) -> u64 {
    let denom = 1_000_000_000 * fps_den;
    ((elapsed_ns * fps_num + denom / 2) / denom).max(1) as u64
}

#[cfg(not(windows))]
trait CaptureMediaOutput {
    fn video_write_time(&self) -> Duration { Duration::ZERO }
    fn request_keyframe(&mut self);
    fn push_bgra(&mut self, bgra: &[u8]) -> R<()>;
    fn push_duplicate_frame(&mut self) -> R<()>;
    fn push_bgra_vfr(&mut self, bgra: &[u8], pts_us: u64, dur_us: u64) -> R<()>;
    fn push_audio(&mut self, samples: &[f32]) -> R<()>;

    fn push_audio_with_video_pts(&mut self, samples: &[f32], _reference_video_us: u64) -> R<()> {
        self.push_audio(samples)
    }

    fn push_extra_audio_i16_le_with_pts(
        &mut self,
        _extra_index: usize,
        _bytes: &[u8],
        _reference_video_us: u64,
    ) -> R<()> {
        Ok(())
    }
}

#[cfg(not(windows))]
impl CaptureMediaOutput for crate::container_recording::ContainerMediaSink {
    fn video_write_time(&self) -> Duration {
        crate::container_recording::ContainerMediaSink::video_write_time(self)
    }

    fn request_keyframe(&mut self) {
        crate::container_recording::ContainerMediaSink::request_keyframe(self);
    }

    fn push_bgra(&mut self, bgra: &[u8]) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_bgra(self, bgra)
    }

    fn push_duplicate_frame(&mut self) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_duplicate_frame(self)
    }

    fn push_bgra_vfr(&mut self, bgra: &[u8], pts_us: u64, dur_us: u64) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_bgra_vfr(self, bgra, pts_us, dur_us)
    }

    fn push_audio(&mut self, samples: &[f32]) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_audio(self, samples)
    }

    fn push_audio_with_video_pts(&mut self, samples: &[f32], reference_video_us: u64) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_audio_with_video_pts(
            self,
            samples,
            reference_video_us,
        )
    }

    fn push_extra_audio_i16_le_with_pts(
        &mut self,
        extra_index: usize,
        bytes: &[u8],
        reference_video_us: u64,
    ) -> R<()> {
        crate::container_recording::ContainerMediaSink::push_extra_audio_i16_le_with_pts(
            self,
            extra_index,
            bytes,
            reference_video_us,
        )
    }
}

#[cfg(not(windows))]
trait Pcm48kStereoSource {
    fn drain_stereo_48k_pcm(&mut self) -> Vec<u8>;
}

#[cfg(target_os = "linux")]
impl Pcm48kStereoSource for disc_os_ffi::audio_linux::LinuxAudioCapture {
    fn drain_stereo_48k_pcm(&mut self) -> Vec<u8> {
        self.read_stereo_48k_pcm()
    }
}

#[cfg(all(not(windows), not(target_os = "linux")))]
struct NoPcmSource;

#[cfg(all(not(windows), not(target_os = "linux")))]
impl Pcm48kStereoSource for NoPcmSource {
    fn drain_stereo_48k_pcm(&mut self) -> Vec<u8> {
        Vec::new()
    }
}

#[cfg(not(windows))]
struct LoopbackAudioFifo {
    sample_rate: u32,
    channels: usize,
    fifo: std::collections::VecDeque<f32>,
}

#[cfg(not(windows))]
impl LoopbackAudioFifo {
    fn new(sample_rate: u32, channels: usize) -> Self {
        Self {
            sample_rate,
            channels,
            fifo: std::collections::VecDeque::new(),
        }
    }

    fn discard_paused<S: Pcm48kStereoSource>(&mut self, source: Option<&mut S>) {
        if let Some(cap) = source {
            let _ = cap.drain_stereo_48k_pcm();
        }
        self.fifo.clear();
    }

    /// Pull one frame's worth of audio, zero-padding a starved ring. The
    /// second element reports whether the ring could not supply the whole
    /// block: one honest underrun event per starved pull.
    fn pull_block<S: Pcm48kStereoSource>(
        &mut self,
        source: Option<&mut S>,
        frames: usize,
    ) -> (Vec<f32>, bool) {
        let needed = frames * self.channels;
        if let Some(cap) = source {
            let bytes = cap.drain_stereo_48k_pcm();
            if !bytes.is_empty() {
                let raw_stereo: Vec<i16> = bytes
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let resampled = if self.sample_rate == 48_000 {
                    raw_stereo
                } else {
                    resample_stereo_i16(&raw_stereo, 48_000, self.sample_rate)
                };
                for pair in resampled.chunks_exact(2) {
                    let l = f32::from(pair[0]) / 32768.0;
                    let r = f32::from(pair[1]) / 32768.0;
                    if self.channels == 1 {
                        self.fifo.push_back(0.5 * (l + r));
                    } else {
                        self.fifo.push_back(l);
                        self.fifo.push_back(r);
                        for _ in 2..self.channels {
                            self.fifo.push_back(0.0);
                        }
                    }
                }
            }
        }
        let mut block = Vec::with_capacity(needed);
        let take = needed.min(self.fifo.len());
        block.extend(self.fifo.drain(..take));
        let underrun = block.len() < needed;
        if underrun {
            block.resize(needed, 0.0f32);
        }
        (block, underrun)
    }
}

#[cfg(not(windows))]
fn emit_container_audio<O: CaptureMediaOutput, S: Pcm48kStereoSource>(
    sink: &mut O,
    source: Option<&mut S>,
    fifo: &mut LoopbackAudioFifo,
    audio_emitted: &mut u64,
    target_frames: u64,
    reference_video_us: u64,
) -> R<u64> {
    let mut underruns = 0;
    if fifo.sample_rate > 0 && fifo.channels > 0 && target_frames > *audio_emitted {
        let delta = (target_frames - *audio_emitted) as usize;
        let (block, starved) = fifo.pull_block(source, delta);
        if starved {
            underruns = 1;
        }
        sink.push_audio_with_video_pts(&block, reference_video_us)?;
        *audio_emitted = target_frames;
    }
    Ok(underruns)
}

#[cfg(not(windows))]
struct CaptureLoopConfig {
    cfr: bool,
    fps_num: u128,
    fps_den: u128,
    audio_rate: u32,
    audio_channels: usize,
}

/// Run one direct capture loop into a container sink.
///
/// Time video conversion separately from the muxer's writes. Duplicate
/// fills and zero-padded audio blocks report losses without stopping capture.
#[cfg(not(windows))]
fn run_non_windows_capture_loop<O, S, F>(
    sink: &mut O,
    cfg: CaptureLoopConfig,
    stop_c: &AtomicBool,
    frames_c: &AtomicU64,
    pause_c: &Arc<Mutex<PauseController>>,
    mut audio_source: Option<S>,
    mut grab_fitted: F,
    mut perf: Option<&mut crate::capture_performance::PerformanceSession>,
) -> R<(u64, u64)>
where
    O: CaptureMediaOutput,
    S: Pcm48kStereoSource,
    F: FnMut(u64) -> R<Vec<u8>>,
{
    let start_time = Instant::now();
    let min_frame_us = ((1_000_000 * cfg.fps_den) / cfg.fps_num).max(1_000) as u64;
    let min_frame_ns = ((1_000_000_000 * cfg.fps_den) / cfg.fps_num).max(1_000_000);
    let mut count = 0u64;
    let mut audio_emitted = 0u64;
    let mut audio_fifo = LoopbackAudioFifo::new(cfg.audio_rate, cfg.audio_channels);

    if cfg.cfr {
        while !stop_c.load(Ordering::Relaxed) {
            if count > 0 {
                let next_ns = cfr_slot_time_ns(count, cfg.fps_num, cfg.fps_den);
                if wait_until_active(pause_c, next_ns, stop_c, || {
                    audio_fifo.discard_paused(audio_source.as_mut());
                }) {
                    break;
                }
            }
            let (paused, resume_key, active) = pause_snapshot(pause_c);
            if paused {
                audio_fifo.discard_paused(audio_source.as_mut());
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            if resume_key {
                audio_fifo.discard_paused(audio_source.as_mut());
                sink.request_keyframe();
            }
            let capture_elapsed = active;
            let mut dropped = 0u64;
            if count > 0 {
                let slots_before =
                    cfr_elapsed_slots(capture_elapsed.as_nanos(), cfg.fps_num, cfg.fps_den);
                while count < slots_before {
                    sink.push_duplicate_frame()?;
                    count += 1;
                    frames_c.store(count, Ordering::Relaxed);
                    dropped += 1;
                }
            }
            let render_started = Instant::now();
            let bgra = grab_fitted(capture_elapsed.as_millis() as u64)?;
            let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
            let before = sink.video_write_time();
            let write_started = Instant::now();
            sink.push_bgra(&bgra)?;
            let timing = crate::capture_performance::FrameMetrics::video(
                render_ms, write_started, before, sink.video_write_time(),
            );
            count += 1;
            frames_c.store(count, Ordering::Relaxed);

            let target_audio =
                ((u128::from(count) * u128::from(cfg.audio_rate) * cfg.fps_den) / cfg.fps_num)
                    as u64;
            let video_pts_us = ((u128::from(count) * 1_000_000 * cfg.fps_den) / cfg.fps_num) as u64;
            let underruns = emit_container_audio(
                sink,
                audio_source.as_mut(),
                &mut audio_fifo,
                &mut audio_emitted,
                target_audio,
                video_pts_us,
            )?;
            if let Some(session) = perf.as_deref_mut() {
                session.frame(crate::capture_performance::FrameMetrics {
                    dropped_frames: dropped,
                    audio_underruns: underruns,
                    ..timing
                });
            }
        }

        if pause_c.lock().is_ok_and(|controller| controller.is_paused()) {
            audio_fifo.discard_paused(audio_source.as_mut());
        }
        let final_elapsed = pause_c
            .lock()
            .map(|controller| controller.recorded_duration())
            .unwrap_or_default();
        if count == 0 {
            let render_started = Instant::now();
            let bgra = grab_fitted(0)?;
            let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
            let before = sink.video_write_time();
            let write_started = Instant::now();
            sink.push_bgra(&bgra)?;
            let timing = crate::capture_performance::FrameMetrics::video(
                render_ms, write_started, before, sink.video_write_time(),
            );
            count = 1;
            frames_c.store(1, Ordering::Relaxed);
            if let Some(session) = perf.as_deref_mut() {
                session.frame(crate::capture_performance::FrameMetrics {
                    dropped_frames: 0,
                    audio_underruns: 0,
                    ..timing
                });
            }
        }
        let final_target =
            cfr_final_frame_target(final_elapsed.as_nanos(), cfg.fps_num, cfg.fps_den);
        let mut dropped = 0u64;
        while count < final_target {
            sink.push_duplicate_frame()?;
            count += 1;
            frames_c.store(count, Ordering::Relaxed);
            dropped += 1;
        }
        let target_audio =
            ((u128::from(count) * u128::from(cfg.audio_rate) * cfg.fps_den) / cfg.fps_num) as u64;
        let final_video_pts_us =
            ((u128::from(count) * 1_000_000 * cfg.fps_den) / cfg.fps_num) as u64;
        let underruns = emit_container_audio(
            sink,
            audio_source.as_mut(),
            &mut audio_fifo,
            &mut audio_emitted,
            target_audio,
            final_video_pts_us,
        )?;
        if let Some(session) = perf.as_deref_mut() {
            session.tail(dropped, underruns);
        }
    } else {
        let mut pending: Option<(Vec<u8>, u64, f64)> = None;
        let mut last_capture_ns: u128 = 0;

        while !stop_c.load(Ordering::Relaxed) {
            if pending.is_some()
                && wait_until_active(pause_c, last_capture_ns + min_frame_ns, stop_c, || {
                    audio_fifo.discard_paused(audio_source.as_mut());
                })
            {
                break;
            }
            let (paused, resume_key, active) = pause_snapshot(pause_c);
            if paused {
                audio_fifo.discard_paused(audio_source.as_mut());
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            if resume_key {
                audio_fifo.discard_paused(audio_source.as_mut());
                sink.request_keyframe();
            }
            let elapsed = active;
            let capture_pts_us = if pending.is_none() {
                0
            } else {
                elapsed.as_micros() as u64
            };
            last_capture_ns = elapsed.as_nanos();
            let render_started = Instant::now();
            let bgra = grab_fitted(elapsed.as_millis() as u64)?;
            let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
            if let Some((prev_bgra, prev_pts_us, render_ms)) = pending.replace((bgra, capture_pts_us, render_ms)) {
                let dur_us = capture_pts_us.saturating_sub(prev_pts_us).max(1_000);
                let before = sink.video_write_time();
                let write_started = Instant::now();
                sink.push_bgra_vfr(&prev_bgra, prev_pts_us, dur_us)?;
                let timing = crate::capture_performance::FrameMetrics::video(
                    render_ms, write_started, before, sink.video_write_time(),
                );
                count += 1;
                frames_c.store(count, Ordering::Relaxed);
                let target_audio = (u128::from(prev_pts_us.saturating_add(dur_us))
                    * u128::from(cfg.audio_rate)
                    / 1_000_000) as u64;
                let underruns = emit_container_audio(
                    sink,
                    audio_source.as_mut(),
                    &mut audio_fifo,
                    &mut audio_emitted,
                    target_audio,
                    prev_pts_us.saturating_add(dur_us),
                )?;
                if let Some(session) = perf.as_deref_mut() {
                    session.frame(crate::capture_performance::FrameMetrics {
                        dropped_frames: 0,
                        audio_underruns: underruns,
                        ..timing
                    });
                }
            }
        }

        if pause_c.lock().is_ok_and(|controller| controller.is_paused()) {
            audio_fifo.discard_paused(audio_source.as_mut());
        }
        let end_us = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_micros() as u64)
            .unwrap_or_else(|_| start_time.elapsed().as_micros() as u64);
        if pending.is_none() {
            let started = Instant::now();
            let bgra = grab_fitted(0)?;
            pending = Some((bgra, 0, started.elapsed().as_secs_f64() * 1000.0));
        }
        if let Some((last_bgra, last_pts_us, render_ms)) = pending {
            let dur_us = end_us.saturating_sub(last_pts_us).max(min_frame_us);
            let before = sink.video_write_time();
            let write_started = Instant::now();
            sink.push_bgra_vfr(&last_bgra, last_pts_us, dur_us)?;
            let timing = crate::capture_performance::FrameMetrics::video(
                render_ms, write_started, before, sink.video_write_time(),
            );
            count += 1;
            frames_c.store(count, Ordering::Relaxed);
            let target_audio = (u128::from(last_pts_us.saturating_add(dur_us))
                * u128::from(cfg.audio_rate)
                / 1_000_000) as u64;
            let underruns = emit_container_audio(
                sink,
                audio_source.as_mut(),
                &mut audio_fifo,
                &mut audio_emitted,
                target_audio,
                last_pts_us.saturating_add(dur_us),
            )?;
            if let Some(session) = perf.as_deref_mut() {
                session.frame(crate::capture_performance::FrameMetrics {
                    dropped_frames: 0,
                    audio_underruns: underruns,
                    ..timing
                });
            }
        }
    }

    let duration_ms = pause_c
        .lock()
        .map(|controller| controller.recorded_duration().as_millis() as u64)
        .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
    Ok((count, duration_ms))
}

/// Snapshot the capture loop's timeline and track plan before closing the
/// writer. Verification reads the finalized file without affecting the save.
fn finish_capture(
    sink: crate::container_recording::ContainerMediaSink,
    output: &std::path::Path,
    job: &str,
    frames: u64,
    duration_ms: u64,
    primary_audio: bool,
) -> R<()> {
    use crate::post_save_verification::{verify_after_save, CaptureExpectation, Reference};
    let expected = CaptureExpectation {
        frames,
        duration_ms,
        audio_tracks: usize::from(primary_audio) + sink.extra_audio_tracks_carried(),
    };
    sink.finish()?;
    verify_after_save(output, Reference::Capture(expected), job);
    Ok(())
}

#[cfg(not(windows))]
pub fn start_capture_with_container(
    source: &CaptureSource,
    out: PathBuf,
    video: disc_os_ffi::encode_settings::VideoEncodeSettings,
    audio: Vec<disc_os_ffi::encode_settings::AudioTrackSettings>,
    cfr: bool,
    container: crate::container_recording::RecordingContainer,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> R<CaptureHandle> {
    use disc_os_ffi::capture_devices as cd;
    let framing = match registry {
        Some(reg) => {
            let settings = crate::capture_select::load_capture_settings(reg)?;
            CaptureFraming::from_settings(&settings)
        }
        None => {
            let reg = crate::capture_select::load_registry()?;
            let settings = crate::capture_select::load_capture_settings(&reg)?;
            CaptureFraming::from_settings(&settings)
        }
    };
    #[cfg(target_os = "linux")]
    let (mut x11_session, rect, capture_options, target_window_id) = {
        let capture_options = framing.capture_options();
        let mut session = cd::LinuxDisplaySession::open_with_options(capture_options)?;
        let displays = crate::capture_select::list_displays();
        let windows = if framing.source.is_window() || source.id.starts_with("hwnd:") {
            crate::capture_select::list_windows()
        } else {
            Vec::new()
        };
        let fallback_bounds = session.bounds().even();
        let planned = plan_window_recording_with_probe(
            source,
            &framing,
            &displays,
            &windows,
            (fallback_bounds.width as i32, fallback_bounds.height as i32),
            |grab| {
                let (width, height, bgra) = session.capture_region_bgra(*grab)?;
                Ok(crate::capture_select::GrabbedFrame {
                    width: width as u32,
                    height: height as u32,
                    bgra,
                })
            },
        )?;
        let rect = planned
            .resolved
            .as_ref()
            .map(|r| r.grab.even())
            .or(planned.custom_grab)
            .unwrap_or(fallback_bounds);
        let allow_partial_clip = planned
            .resolved
            .as_ref()
            .map(|r| r.selection.is_window())
            .unwrap_or_else(|| framing.source.is_window() || source.id.starts_with("hwnd:"));
        let target_window_id = if allow_partial_clip && planned.hwnd > 0 {
            Some(planned.hwnd as u64)
        } else {
            None
        };
        // Validate readable framebuffer pixels covering the full requested rectangle
        // before creating the output container on disk so off-framebuffer monitors
        // or "all" spans refuse honestly instead of padding black bars.
        let (gw, gh, _) = if let Some(win_id) = target_window_id {
            match session.capture_window_bgra(win_id, Some(rect)) {
                Ok(frame) => (frame.width, frame.height, frame.bgra),
                Err(_) => session.capture_region_bgra(rect)?,
            }
        } else {
            session.capture_region_bgra(rect)?
        };
        disc_os_ffi::capture_devices::validate_framebuffer_coverage(rect, gw, gh, allow_partial_clip)?;
        (session, rect, capture_options, target_window_id)
    };
    #[cfg(not(target_os = "linux"))]
    let rect = {
        let monitors = cd::enumerate_monitors();
        if monitors.is_empty() {
            return Err(
                "No X11 display is available for screen capture on Linux (set DISPLAY or run under Xvfb)"
                    .into(),
            );
        }
        let idx = (source.hwnd.abs() as usize).min(monitors.len() - 1);
        monitors[idx].bounds.even()
    };
    if rect.width < 2 || rect.height < 2 {
        return Err(format!(
            "Display region {}x{} is too small to record",
            rect.width, rect.height
        ));
    }
    let grab_w = rect.width as usize;
    let grab_h = rect.height as usize;
    let live_vsr_enabled = registry
        .and_then(|r| r.get_bool("upscale.capture_live_vsr").ok())
        .unwrap_or(true);
    let upscale_target = live_vsr_enabled
        .then(|| crate::screen_capture::config::EngineSettings::load().basic.upscale_target)
        .flatten();
    let (w, h, use_live_vsr) = match crate::screen_capture::upscale::plan_dimensions(
        rect.width,
        rect.height,
        upscale_target,
    )? {
        Some((uw, uh)) => (uw as usize, uh as usize, true),
        None => (grab_w, grab_h, false),
    };
    let fps = video.fps.max(1);
    let kbps = (video.bitrate_bps / 1_000).max(64) as u32;
    let audio_fmt = audio.first().map(|a| (a.sample_rate.max(8_000), (a.channels as usize).clamp(1, 6)));
    let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
        container,
        w,
        h,
        (fps, 1),
        kbps,
        audio_fmt,
    );
    if let Some(reg) = registry {
        opts.apply_registry(reg)?;
    }
    opts.container = container;
    opts.cfr = cfr;
    opts.video_codec = crate::container_recording::RecordingVideoCodec::parse_for_container(
        video.codec.as_str(),
        container,
    )?;
    opts.rate_control = video.rate_control.as_str().to_owned();
    if video.keyframe_interval_frames > 0 {
        opts.keyframe_interval_frames = video.keyframe_interval_frames;
    }
    let (fps_num, fps_den) = (u128::from(opts.fps.0.max(1)), u128::from(opts.fps.1.max(1)));
    let extra_audio_sources: Vec<crate::container_recording::AudioTrackSource> = opts
        .extra_audio_tracks
        .iter()
        .map(|t| t.source.clone())
        .collect();

    let out_c = crate::container_recording::with_container_extension(&out, container);
    let primary_audio = opts.audio_format.is_some();
    let mut sink = crate::recording_recovery_prompt::open_container(&out_c, opts)?;

    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = Arc::new(Mutex::new(PauseController::new()));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let out_worker = out_c.clone();

    // Use the actual frame interval, including fractional frame rates.
    let budget_ms = 1000.0 * fps_den as f64 / fps_num as f64;
    let mut perf = match registry {
        Some(reg) => {
            crate::capture_performance::PerformanceSession::from_registry(reg, budget_ms)
        }
        None => crate::capture_performance::PerformanceSession::start(budget_ms),
    };

    let worker = thread::spawn(move || -> R<CaptureSummary> {
        let (a_rate, a_ch) = audio_fmt.unwrap_or((0, 0));
        #[cfg(target_os = "linux")]
        let linux_audio = (a_rate > 0 && a_ch > 0)
            .then(disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback)
            .flatten();
        #[cfg(target_os = "linux")]
        let mut extra_audio_notes: Vec<String> = Vec::new();
        #[cfg(target_os = "linux")]
        let linux_extra_audio: Vec<Option<disc_os_ffi::audio_linux::LinuxAudioCapture>> =
            extra_audio_sources
                .iter()
                .map(|src| match src {
                    crate::container_recording::AudioTrackSource::SystemLoopback => {
                        disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback()
                    }
                    crate::container_recording::AudioTrackSource::Microphone => {
                        disc_os_ffi::audio_linux::LinuxAudioCapture::open_microphone()
                    }
                    crate::container_recording::AudioTrackSource::ApplicationPid {
                        pid,
                        name,
                        ..
                    } => match disc_os_ffi::audio_linux::LinuxAudioCapture::open_for_application(
                        *pid, name,
                    ) {
                        Ok(cap) => Some(cap),
                        Err(reason) => {
                            // Scoped track refusal: never publish desktop audio under an app label.
                            extra_audio_notes.push(reason);
                            None
                        }
                    },
                    crate::container_recording::AudioTrackSource::InputDevice(dev) => {
                        disc_os_ffi::audio_linux::LinuxAudioCapture::open_device(dev, dev)
                    }
                    crate::container_recording::AudioTrackSource::MixBus(_) => None,
                    crate::container_recording::AudioTrackSource::Derived => None,
                })
                .collect();
        #[cfg(not(target_os = "linux"))]
        let _ = &extra_audio_sources;
        #[cfg(target_os = "linux")]
        let audio_backend_label = {
            let mut label = linux_audio
                .as_ref()
                .map(|a| format!(" + {} Audio", a.backend().label()))
                .unwrap_or_default();
            if !extra_audio_notes.is_empty() {
                label.push_str(&format!(" [{}]", extra_audio_notes.join("; ")));
            }
            label
        };
        #[cfg(not(target_os = "linux"))]
        let audio_backend_label = String::new();

        let mut live_vsr = use_live_vsr.then(|| {
            crate::screen_capture::upscale::LiveVsrUpscaler::from_runtime(None)
        });
        #[cfg(target_os = "linux")]
        let mut active_method = x11_session.method_used();
        #[cfg(target_os = "linux")]
        let mut active_fallback: Option<String> =
            x11_session.fallback_reason().map(str::to_owned);
        let grab_fitted = |pts_ms: u64| -> R<Vec<u8>> {
            #[cfg(target_os = "linux")]
            let (gw, gh, bgra) = if let Some(win_id) = target_window_id {
                match x11_session.capture_window_bgra(win_id, Some(rect)) {
                    Ok(frame) => {
                        active_method = frame.method_used;
                        active_fallback = frame.fallback_reason;
                        (frame.width, frame.height, frame.bgra)
                    }
                    Err(_) => {
                        active_method = x11_session.method_used();
                        active_fallback = x11_session.fallback_reason().map(str::to_owned);
                        x11_session.capture_region_bgra(rect)?
                    }
                }
            } else {
                active_method = x11_session.method_used();
                active_fallback = x11_session.fallback_reason().map(str::to_owned);
                x11_session.capture_region_bgra(rect)?
            };
            #[cfg(not(target_os = "linux"))]
            let (gw, gh, bgra) = cd::capture_region_bgra(rect)?;
            if let Some(ref mut vsr) = live_vsr {
                let frame = crate::screen_capture::frame::Frame::from_bgra(
                    gw as u32,
                    gh as u32,
                    pts_ms,
                    bgra,
                )?;
                let up = vsr.upscale_frame(&frame, upscale_target)?;
                if up.width as usize == w && up.height as usize == h {
                    return Ok(up.bgra);
                }
                let fitted = crate::screen_capture::basic::fit_to_encoder(&up, w as u32, h as u32)?;
                return Ok(fitted.bgra);
            }
            if gw == w && gh == h {
                Ok(bgra)
            } else {
                let frame = crate::screen_capture::frame::Frame::from_bgra(
                    gw as u32,
                    gh as u32,
                    pts_ms,
                    bgra,
                )?;
                let fitted = crate::screen_capture::basic::fit_to_encoder(&frame, w as u32, h as u32)?;
                Ok(fitted.bgra)
            }
        };

        #[cfg(not(target_os = "linux"))]
        let linux_audio: Option<NoPcmSource> = None;
        let (count, duration_ms) = run_non_windows_capture_loop(
            &mut sink,
            CaptureLoopConfig {
                cfr,
                fps_num,
                fps_den,
                audio_rate: a_rate,
                audio_channels: a_ch,
            },
            &stop_c,
            &frames_c,
            &pause_c,
            linux_audio,
            grab_fitted,
            perf.as_mut(),
        )?;
        #[cfg(target_os = "linux")]
        for (idx, extra) in linux_extra_audio.iter().enumerate() {
            if let Some(cap) = extra {
                let pcm = cap.read_stereo_48k_pcm();
                if !pcm.is_empty() {
                    sink.push_extra_audio_i16_le(idx, &pcm)?;
                }
            }
        }
        finish_capture(sink, &out_worker, "capture", count, duration_ms, primary_audio)?;
        // Close the performance record: the diagnostic summary rides next
        // to the media when the operator asked for one, and a monitoring
        // error never reaches back into the recording.
        if let Some(session) = perf.as_mut() {
            let _summary = session.finish(Some(&out_worker));
        }
        #[cfg(target_os = "linux")]
        let display_backend = {
            let method_label = match active_method {
                cd::WindowCaptureMethod::WaylandPipeWire => "Wayland PipeWire ScreenCast",
                cd::WindowCaptureMethod::X11Composite => "X11 Composite",
                _ => "X11",
            };
            let fallback_suffix = active_fallback
                .as_deref()
                .map(|r| format!(" [fallback: {r}]"))
                .unwrap_or_default();
            format!(
                "{} Display Capture (cursor {}){}{}",
                method_label,
                if capture_options.capture_cursor { "on" } else { "off" },
                fallback_suffix,
                audio_backend_label
            )
        };
        #[cfg(not(target_os = "linux"))]
        let display_backend = format!("Display Capture{}", audio_backend_label);
        Ok(CaptureSummary {
            output: out_worker,
            frames: count,
            duration_ms,
            backend: format!("{} + Owned Rust {}", display_backend, container.label()),
        })
    });

    let handle = CaptureHandle {
        stop,
        started: Instant::now(),
        frames,
        pause,
        _output: out_c,
        worker: Some(worker),
    };
    crate::recording_pause::register_active(&handle.pause);
    Ok(handle)
}

#[cfg(windows)]
pub fn list_sources() -> Vec<CaptureSource> {
    disc_os_ffi::capture_win::list_sources()
        .into_iter()
        .map(|s| CaptureSource { id: s.id, label: s.label, hwnd: s.hwnd })
        .collect()
}
#[cfg(windows)]
fn tag_captured_mp4(path: &std::path::Path) {
    let _ = crate::mp4_mux::tag_mp4_audio_tracks(
        path,
        &[crate::mp4_mux::AudioTrackTag {
            language_iso639_2: "eng".into(),
            is_default: true,
            alternate_group: 1,
        }],
    );
}

/// Start a direct capture of one source, configured from the runtime encode
/// settings, runtime audio tracks, and persisted `studio.json` capture
/// framing (`capture.source`, `capture.region`, `capture.region_mode`,
/// `capture.dpi_framing`).
#[cfg(windows)]
pub fn start_capture_with_container(
    source: &CaptureSource,
    out: PathBuf,
    video: VideoEncodeSettings,
    audio: Vec<AudioTrackSettings>,
    cfr: bool,
    container: crate::container_recording::RecordingContainer,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> R<CaptureHandle> {
    let framing = match registry {
        Some(reg) => {
            let settings = crate::capture_select::load_capture_settings(reg)?;
            CaptureFraming::from_settings(&settings)
        }
        None => {
            let reg = crate::capture_select::load_registry()?;
            let settings = crate::capture_select::load_capture_settings(&reg)?;
            CaptureFraming::from_settings(&settings)
        }
    };
    start_capture_with_framing_and_container(source, out, video, audio, cfr, &framing, container, registry)
}

/// Start a direct capture of one source using explicit `CaptureFraming`
/// (resolved from `capture.source`, `capture.region`, `capture.region_mode`,
/// and `capture.dpi_framing`) and target container.
#[cfg(windows)]
pub fn start_capture_with_framing_and_container(
    source: &CaptureSource,
    out: PathBuf,
    video: VideoEncodeSettings,
    audio: Vec<AudioTrackSettings>,
    cfr: bool,
    framing: &CaptureFraming,
    container: crate::container_recording::RecordingContainer,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> R<CaptureHandle> {
    use disc_os_ffi::capture_devices as cd;
    use disc_os_ffi::capture_win as ffi;

    let _ = cd::set_dpi_awareness();
    let displays = crate::capture_select::list_displays();
    let windows = if framing.source.is_window() || source.id.starts_with("hwnd:") {
        crate::capture_select::list_windows()
    } else {
        Vec::new()
    };
    let fallback_dims = if displays.is_empty() {
        ffi::source_dimensions(source.hwnd)
    } else {
        (1920, 1080)
    };
    let planned = plan_window_recording_with_probe(
        source,
        framing,
        &displays,
        &windows,
        fallback_dims,
        crate::capture_select::grab_frame,
    )?;
    let hwnd = planned.hwnd;
    let custom_grab = planned.custom_grab;
    let dxgi_display_index = planned.dxgi_display_index;
    let allow_partial_clip = planned
        .resolved
        .as_ref()
        .map(|r| r.selection.is_window())
        .unwrap_or_else(|| framing.source.is_window() || source.id.starts_with("hwnd:"));
    if let Some(grab) = custom_grab {
        let (gw, gh, _) = cd::capture_region_bgra(grab)?;
        disc_os_ffi::capture_devices::validate_framebuffer_coverage(grab, gw, gh, allow_partial_clip)?;
    }
    let grab_w = planned.output_width as usize;
    let grab_h = planned.output_height as usize;
    let live_vsr_enabled = registry
        .and_then(|r| r.get_bool("upscale.capture_live_vsr").ok())
        .unwrap_or(true);
    let upscale_target = live_vsr_enabled
        .then(|| crate::screen_capture::config::EngineSettings::load().basic.upscale_target)
        .flatten();
    let (w, h, use_live_vsr) = match crate::screen_capture::upscale::plan_dimensions(
        planned.output_width,
        planned.output_height,
        upscale_target,
    )? {
        Some((uw, uh)) => (uw as usize, uh as usize, true),
        None => (grab_w, grab_h, false),
    };
    let capture_options = framing.capture_options();
    let capture_method = capture_options.method;
    let capture_cursor = capture_options.capture_cursor;
    let out = crate::container_recording::with_container_extension(&out, container);

    let use_owned_container = true;
    if use_owned_container {
        let fps = video.fps.max(1);
        let kbps = (video.bitrate_bps / 1_000).max(64) as u32;
        let a_fmt = audio
            .first()
            .map(|a| (a.sample_rate.max(8_000), (a.channels as usize).clamp(1, 6)));
        let mut opts = crate::container_recording::ContainerEncodeOptions::basic_default(
            container,
            w,
            h,
            (fps, 1),
            kbps,
            a_fmt,
        );
        if let Some(reg) = registry {
            opts.apply_registry(reg)?;
        }
        opts.container = container;
        opts.cfr = cfr;
        opts.video_codec = crate::container_recording::RecordingVideoCodec::parse_for_container(
            video.codec.as_str(),
            container,
        )?;
        opts.rate_control = video.rate_control.as_str().to_owned();
        if video.keyframe_interval_frames > 0 {
            opts.keyframe_interval_frames = video.keyframe_interval_frames;
        }
        let extra_audio_sources: Vec<crate::container_recording::AudioTrackSource> = opts
            .extra_audio_tracks
            .iter()
            .map(|t| t.source.clone())
            .collect();
        let (fps_num, fps_den) = (u128::from(opts.fps.0.max(1)), u128::from(opts.fps.1.max(1)));
        let primary_audio = opts.audio_format.is_some();
        let mut sink = crate::recording_recovery_prompt::open_container(&out, opts)?;
        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(AtomicU64::new(0));
        let pause = Arc::new(Mutex::new(PauseController::new()));
        let stop_c = stop.clone();
        let frames_c = frames.clone();
        let pause_c = pause.clone();
        let out_c = out.clone();
        let budget_ms = 1000.0 * fps_den as f64 / fps_num as f64;
        let mut perf = match registry {
            Some(reg) => crate::capture_performance::PerformanceSession::from_registry(reg, budget_ms),
            None => crate::capture_performance::PerformanceSession::start(budget_ms),
        };
        let worker = thread::spawn(move || -> R<CaptureSummary> {
            enum WinExtraAudio {
                Loopback(ffi::WasapiLoopback),
                Mic(ffi::WasapiMicCapture),
                App(ffi::WasapiProcessLoopback),
            }
            impl WinExtraAudio {
                fn read_pcm(&self) -> Vec<u8> {
                    match self {
                        Self::Loopback(w) => w.read_stereo_48k_pcm(resample_stereo_i16),
                        Self::Mic(m) => m.read_stereo_48k_pcm(resample_stereo_i16),
                        Self::App(p) => p.read_stereo_48k_pcm(),
                    }
                }
            }
            let wasapi = ffi::WasapiLoopback::open();
            let extra_caps: Vec<Option<WinExtraAudio>> = extra_audio_sources
                .iter()
                .map(|src| match src {
                    crate::container_recording::AudioTrackSource::SystemLoopback => {
                        ffi::WasapiLoopback::open().map(WinExtraAudio::Loopback)
                    }
                    crate::container_recording::AudioTrackSource::Microphone => {
                        ffi::WasapiMicCapture::open().map(WinExtraAudio::Mic)
                    }
                    crate::container_recording::AudioTrackSource::ApplicationPid {
                        pid,
                        include_tree,
                        ..
                    } => {
                        if *pid > 0 {
                            ffi::WasapiProcessLoopback::open_for_pid(*pid, *include_tree)
                                .ok()
                                .map(WinExtraAudio::App)
                        } else if hwnd > 0 {
                            ffi::WasapiProcessLoopback::open_for_hwnd(hwnd, *include_tree)
                                .ok()
                                .map(WinExtraAudio::App)
                        } else {
                            None
                        }
                    }
                    _ => None,
                })
                .collect();
            let mut wgc_cpu = if custom_grab.is_none()
                && matches!(
                    capture_method,
                    cd::WindowCaptureMethod::Auto | cd::WindowCaptureMethod::Wgc
                )
            {
                ffi::WgcSession::open_with_cursor(hwnd, capture_cursor).ok()
            } else {
                None
            };
            let mut active_method = if wgc_cpu.is_some() {
                cd::WindowCaptureMethod::Wgc
            } else {
                capture_method
                    .resolve_for_target(custom_grab.is_none() && hwnd > 0)
                    .0
            };
            let mut active_fallback: Option<String> = None;
            let mut have_wgc_frame = false;
            let mut raw_bgra = vec![0u8; grab_w * grab_h * 4];
            let mut bgra = vec![0u8; w * h * 4];
            let mut live_vsr = use_live_vsr.then(|| {
                crate::screen_capture::upscale::LiveVsrUpscaler::from_runtime(None)
            });
            let mut grab_into = |bgra_dst: &mut Vec<u8>, pts_ms: u64| -> R<()> {
                let (tw, th) = if live_vsr.is_some() { (grab_w, grab_h) } else { (w, h) };
                {
                    let target: &mut [u8] = if live_vsr.is_some() {
                        &mut raw_bgra
                    } else {
                        bgra_dst.as_mut_slice()
                    };
                    if let Some(grab) = custom_grab {
                        let captured = cd::capture_region_bgra_with_options(grab, capture_options)?;
                        active_method = captured.method_used;
                        if captured.fallback_reason.is_some() {
                            active_fallback = captured.fallback_reason;
                        }
                        let copy_w = tw.min(captured.width);
                        let copy_h = th.min(captured.height);
                        for row in 0..copy_h {
                            let src_start = row * captured.width * 4;
                            let dst_start = row * tw * 4;
                            target[dst_start..dst_start + copy_w * 4]
                                .copy_from_slice(&captured.bgra[src_start..src_start + copy_w * 4]);
                        }
                    } else if let Some(ref mut wgc) = wgc_cpu {
                        let wait_ms = if have_wgc_frame { 0 } else { 400 };
                        match wgc.next_bgra_wait(wait_ms, tw, th, target) {
                            Ok(true) => {
                                if capture_cursor && !wgc.cursor_control_supported() {
                                    let (ox, oy) = match ffi::display_index_for_hwnd(hwnd) {
                                        Some(idx) => ffi::display_at(idx)
                                            .map(|d| (d.left, d.top))
                                            .unwrap_or((0, 0)),
                                        None => ffi::window_bounds(hwnd)
                                            .map(|r| (r.x, r.y))
                                            .unwrap_or((0, 0)),
                                    };
                                    let _ = ffi::composite_cursor_on_bgra(target, tw, th, ox, oy);
                                }
                                have_wgc_frame = true;
                                active_method = cd::WindowCaptureMethod::Wgc;
                            }
                            Ok(false) => {
                                if !have_wgc_frame {
                                    let (used, reason) = ffi::capture_window_bgra_with_options(
                                        hwnd,
                                        tw as i32,
                                        th as i32,
                                        target,
                                        capture_options,
                                    )?;
                                    active_method = used;
                                    if reason.is_some() {
                                        active_fallback = reason;
                                    }
                                }
                            }
                            Err(_) => {
                                wgc_cpu = None;
                                let (used, reason) = ffi::capture_window_bgra_with_options(
                                    hwnd,
                                    tw as i32,
                                    th as i32,
                                    target,
                                    capture_options,
                                )?;
                                active_method = used;
                                if reason.is_some() {
                                    active_fallback = reason;
                                }
                            }
                        }
                    } else {
                        let (used, reason) = ffi::capture_window_bgra_with_options(
                            hwnd,
                            tw as i32,
                            th as i32,
                            target,
                            capture_options,
                        )?;
                        active_method = used;
                        if reason.is_some() {
                            active_fallback = reason;
                        }
                    }
                }
                if let Some(ref mut vsr) = live_vsr {
                    let frame = crate::screen_capture::frame::Frame::from_bgra(
                        grab_w as u32,
                        grab_h as u32,
                        pts_ms,
                        raw_bgra.clone(),
                    )?;
                    let up = vsr.upscale_frame(&frame, upscale_target)?;
                    if up.width as usize == w && up.height as usize == h {
                        *bgra_dst = up.bgra;
                    } else {
                        let fitted = crate::screen_capture::basic::fit_to_encoder(&up, w as u32, h as u32)?;
                        *bgra_dst = fitted.bgra;
                    }
                }
                Ok(())
            };
            let min_frame_us = ((1_000_000 * fps_den) / fps_num).max(1_000) as u64;
            let min_frame_ns = ((1_000_000_000 * fps_den) / fps_num).max(1_000_000);
            let start_time = Instant::now();
            let mut v_idx = 0u64;
            if cfr {
                while !stop_c.load(Ordering::Relaxed) {
                    if v_idx > 0 {
                        let next_ns = cfr_slot_time_ns(v_idx, fps_num, fps_den);
                        if wait_until_active(&pause_c, next_ns, &stop_c, || {
                            if let Some(ref wa) = wasapi {
                                let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                            }
                        }) {
                            break;
                        }
                    }
                    let (paused, resume_key, active) = pause_snapshot(&pause_c);
                    if paused {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    if resume_key {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        sink.request_keyframe();
                    }
                    let capture_elapsed = active;
                    let previous = v_idx;
                    if v_idx > 0 {
                        let slots_before =
                            cfr_elapsed_slots(capture_elapsed.as_nanos(), fps_num, fps_den);
                        while v_idx < slots_before {
                            sink.push_duplicate_frame()?;
                            v_idx += 1;
                            frames_c.store(v_idx, Ordering::Relaxed);
                        }
                    }
                    let render = Instant::now();
                    grab_into(&mut bgra, capture_elapsed.as_millis() as u64)?;
                    let render_ms = render.elapsed().as_secs_f64() * 1000.0;
                    let before = sink.video_write_time();
                    let started = Instant::now();
                    sink.push_bgra(&bgra)?;
                    let mut metrics = crate::capture_performance::FrameMetrics::video(
                        render_ms, started, before, sink.video_write_time(),
                    );
                    metrics.dropped_frames = v_idx - previous;
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                    let ref_video_us =
                        ((u128::from(v_idx) * 1_000_000 * fps_den) / fps_num) as u64;
                    if let Some(ref wa) = wasapi {
                        let pcm = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        if !pcm.is_empty() {
                            sink.push_audio_i16_le_with_pts(&pcm, ref_video_us)?;
                        } else if a_fmt.is_some() {
                            metrics.audio_underruns += 1;
                        }
                    }
                    if let Some(session) = perf.as_mut() { session.frame(metrics); }
                    for (idx, cap) in extra_caps.iter().enumerate() {
                        if let Some(c) = cap {
                            let pcm = c.read_pcm();
                            if !pcm.is_empty() {
                                sink.push_extra_audio_i16_le_with_pts(idx, &pcm, ref_video_us)?;
                            }
                        }
                    }
                }
                let final_elapsed = pause_c
                    .lock()
                    .map(|controller| controller.recorded_duration())
                    .unwrap_or_default();
                if v_idx == 0 {
                    let render = Instant::now();
                    grab_into(&mut bgra, 0)?;
                    let render_ms = render.elapsed().as_secs_f64() * 1000.0;
                    let before = sink.video_write_time();
                    let started = Instant::now();
                    sink.push_bgra(&bgra)?;
                    if let Some(session) = perf.as_mut() {
                        session.frame(crate::capture_performance::FrameMetrics::video(
                            render_ms, started, before, sink.video_write_time(),
                        ));
                    }
                    v_idx = 1;
                    frames_c.store(1, Ordering::Relaxed);
                }
                let final_target = cfr_final_frame_target(final_elapsed.as_nanos(), fps_num, fps_den);
                if let Some(session) = perf.as_mut() {
                    session.tail(final_target.saturating_sub(v_idx), 0);
                }
                while v_idx < final_target {
                    sink.push_duplicate_frame()?;
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                }
            } else {
                let mut pending: Option<(Vec<u8>, u64, f64, u64)> = None;
                let mut last_capture_ns: u128 = 0;
                while !stop_c.load(Ordering::Relaxed) {
                    if pending.is_some()
                        && wait_until_active(&pause_c, last_capture_ns + min_frame_ns, &stop_c, || {
                            if let Some(ref wa) = wasapi {
                                let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                            }
                        })
                    {
                        break;
                    }
                    let (paused, resume_key, active) = pause_snapshot(&pause_c);
                    if paused {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    if resume_key {
                        if let Some(ref wa) = wasapi {
                            let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        }
                        sink.request_keyframe();
                    }
                    let elapsed = active;
                    let capture_pts_us = if pending.is_none() {
                        0
                    } else {
                        elapsed.as_micros() as u64
                    };
                    last_capture_ns = elapsed.as_nanos();
                    let render = Instant::now();
                    grab_into(&mut bgra, capture_pts_us / 1_000)?;
                    let render_ms = render.elapsed().as_secs_f64() * 1000.0;
                    let mut underruns = 0;
                    if let Some(ref wa) = wasapi {
                        let pcm = wa.read_stereo_48k_pcm(resample_stereo_i16);
                        if !pcm.is_empty() {
                            sink.push_audio_i16_le_with_pts(&pcm, capture_pts_us)?;
                        } else if a_fmt.is_some() {
                            underruns += 1;
                        }
                    }
                    for (idx, cap) in extra_caps.iter().enumerate() {
                        if let Some(c) = cap {
                            let pcm = c.read_pcm();
                            if !pcm.is_empty() {
                                sink.push_extra_audio_i16_le_with_pts(idx, &pcm, capture_pts_us)?;
                            }
                        }
                    }
                    if let Some((prev_bgra, prev_pts_us, render_ms, underruns)) =
                        pending.replace((bgra.clone(), capture_pts_us, render_ms, underruns))
                    {
                        let dur_us = capture_pts_us.saturating_sub(prev_pts_us).max(1_000);
                        let before = sink.video_write_time();
                        let started = Instant::now();
                        sink.push_bgra_vfr(&prev_bgra, prev_pts_us, dur_us)?;
                        if let Some(session) = perf.as_mut() {
                            let mut metrics = crate::capture_performance::FrameMetrics::video(
                                render_ms, started, before, sink.video_write_time(),
                            );
                            metrics.audio_underruns = underruns;
                            session.frame(metrics);
                        }
                        v_idx += 1;
                        frames_c.store(v_idx, Ordering::Relaxed);
                    }
                }
                let end_us = pause_c
                    .lock()
                    .map(|controller| controller.recorded_duration().as_micros() as u64)
                    .unwrap_or_else(|_| start_time.elapsed().as_micros() as u64);
                if pending.is_none() {
                    let started = Instant::now();
                    grab_into(&mut bgra, 0)?;
                    pending = Some((bgra.clone(), 0, started.elapsed().as_secs_f64() * 1000.0, 0));
                }
                if let Some((last_bgra, last_pts_us, render_ms, underruns)) = pending {
                    let dur_us = end_us.saturating_sub(last_pts_us).max(min_frame_us);
                    let before = sink.video_write_time();
                    let started = Instant::now();
                    sink.push_bgra_vfr(&last_bgra, last_pts_us, dur_us)?;
                    if let Some(session) = perf.as_mut() {
                        let mut metrics = crate::capture_performance::FrameMetrics::video(
                            render_ms, started, before, sink.video_write_time(),
                        );
                        metrics.audio_underruns = underruns;
                        session.frame(metrics);
                    }
                    v_idx += 1;
                    frames_c.store(v_idx, Ordering::Relaxed);
                }
            }
            let duration_ms = pause_c
                .lock()
                .map(|controller| controller.recorded_duration().as_millis() as u64)
                .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
            finish_capture(sink, &out_c, "recording", v_idx, duration_ms, primary_audio)?;
            if let Some(session) = perf.as_mut() {
                session.finish(Some(&out_c));
            }
            let fallback_suffix = active_fallback
                .as_deref()
                .map(|r| format!(" [fallback: {r}]"))
                .unwrap_or_default();
            Ok(CaptureSummary {
                output: out_c,
                frames: v_idx,
                duration_ms,
                backend: format!(
                    "Win32 {} (cursor {}){} + WASAPI + Owned Rust {}",
                    active_method.label(),
                    if capture_cursor { "on" } else { "off" },
                    fallback_suffix,
                    container.label()
                ),
            })
        });
        let handle = CaptureHandle {
            stop,
            started: Instant::now(),
            frames,
            pause,
            _output: out,
            worker: Some(worker),
        };
        crate::recording_pause::register_active(&handle.pause);
        return Ok(handle);
    }
    let mut video = video;
    video.width = w as u32;
    video.height = h as u32;
    let fps = video.fps;

    let stop = Arc::new(AtomicBool::new(false));
    let frames = Arc::new(AtomicU64::new(0));
    let pause = Arc::new(Mutex::new(PauseController::new()));
    let stop_c = stop.clone();
    let frames_c = frames.clone();
    let pause_c = pause.clone();
    let out_c = out.clone();

    let inner = thread::spawn(move || -> R<ffi::CaptureSummary> {
        let _mf = ffi::MfSession::start()?;

        // Create Media Foundation MP4 SinkWriter early so a zero-copy WGC + D3D11
        // GPU VideoProcessor pipeline can bind IMFDXGIDeviceManager BEFORE open_url.
        let mut sink = ffi::Mp4SinkWriter::create()?;
        sink.enable_hardware_transforms()?;

        // Prefer true zero-copy WGC -> GPU ID3D11VideoProcessor (BGRA->NV12/P010)
        // -> Hardware Media Foundation MFT whenever the selected method allows WGC
        // and no CPU crop or live VSR is active.
        let mf_pix = match video.pixel_format {
            disc_os_ffi::encode_settings::EncodePixelFormat::P010 => {
                disc_os_ffi::media_mf::PixelFormat::P010
            }
            disc_os_ffi::encode_settings::EncodePixelFormat::Nv12 => {
                disc_os_ffi::media_mf::PixelFormat::Nv12
            }
        };
        let allow_wgc = matches!(
            capture_method,
            cd::WindowCaptureMethod::Auto | cd::WindowCaptureMethod::Wgc
        );
        let allow_dxgi = matches!(
            capture_method,
            cd::WindowCaptureMethod::Auto | cd::WindowCaptureMethod::DxgiDwm
        );
        let mut wgc_zerocopy = if allow_wgc && custom_grab.is_none() && !use_live_vsr {
            ffi::WgcZeroCopyPipeline::open_for_sink_writer_with_cursor(
                hwnd,
                &mut sink,
                w as u32,
                h as u32,
                fps,
                mf_pix,
                capture_cursor,
            )
            .ok()
        } else {
            None
        };
        // Persistent WGC CPU-readback fallback when WGC is selected or Auto but zero-copy
        // GPU path is unavailable (for example, when live VSR is active or hardware MFT rejected D3D11).
        let mut wgc_cpu = if wgc_zerocopy.is_none() && allow_wgc && custom_grab.is_none() {
            ffi::WgcSession::open_with_cursor(hwnd, capture_cursor).ok()
        } else {
            None
        };

        // Fallback to DXGI Desktop Duplication / Region Capture / PrintWindow / BitBlt when
        // WGC isn't active or another method was chosen.
        let mut dxgi = if wgc_zerocopy.is_none() && wgc_cpu.is_none() && allow_dxgi {
            match dxgi_display_index {
                Some(0) => ffi::DxgiDuplicator::open().ok(),
                Some(idx) => ffi::DxgiDuplicator::open_at(idx).ok(),
                None => None,
            }
        } else {
            None
        };
        let cursor_tag = if capture_cursor { "cursor on" } else { "cursor off" };
        let mut used_wgc_zerocopy = false;
        let mut active_method = if wgc_zerocopy.is_some() || wgc_cpu.is_some() {
            cd::WindowCaptureMethod::Wgc
        } else if dxgi.is_some() {
            cd::WindowCaptureMethod::DxgiDwm
        } else {
            capture_method
                .resolve_for_target(custom_grab.is_none() && hwnd > 0)
                .0
        };
        let mut active_fallback: Option<String> = None;

        let wasapi = ffi::WasapiLoopback::open();

        sink.open_url(&out_c)?;

        sink.configure_video(&video)?;
        sink.configure_audio_tracks(&audio)?;
        sink.begin_writing()?;
        let mut journal = crate::recording_recovery_prompt::Recording::start(&out_c, container.key());

        let mut raw_bgra = vec![0u8; grab_w * grab_h * 4];
        let mut bgra = vec![0u8; w * h * 4];
        let mut live_vsr = use_live_vsr.then(|| {
            crate::screen_capture::upscale::LiveVsrUpscaler::from_runtime(None)
        });
        let mut nv12 = vec![0u8; w * h * 3 / 2];
        let frame_dur_hns: i64 = video.frame_duration_hns();
        let frame_interval = Duration::from_nanos(1_000_000_000 / fps as u64);
        let timeout_ms = (1000 / fps).clamp(8, 33);
        let start_time = Instant::now();
        let mut v_idx: u64 = 0;
        let mut last_v_ts: i64 = -1;
        let mut audio_samples_written: u64 = 0;
        let mut have_frame = false;

        // Prime first frame via DXGI before loop so static screens still produce a real frame immediately
        if let Some(ref mut d) = dxgi {
            let prime_dst = if live_vsr.is_some() { &mut raw_bgra } else { &mut bgra };
            let (pw, ph) = if live_vsr.is_some() { (grab_w, grab_h) } else { (w, h) };
            if let Ok(true) = d.acquire_bgra(100, pw, ph, prime_dst) {
                if capture_cursor {
                    let (ox, oy) = dxgi_display_index
                        .and_then(ffi::display_at)
                        .map(|disp| (disp.left, disp.top))
                        .unwrap_or((0, 0));
                    let _ = ffi::composite_cursor_on_bgra(prime_dst, pw, ph, ox, oy);
                }
                have_frame = true;
            }
        }

        while !stop_c.load(Ordering::Relaxed) {
            let tick = Instant::now();
            let (paused, _resume_key, active) = pause_snapshot(&pause_c);
            if !paused {
                // A constant frame rate recording stamps each picture from its
                // index and the frame rate, so the timeline is deterministic and
                // a reader can reconstruct the whole recording from the frame
                // rate alone; a variable frame rate recording stamps each picture
                // from the active wall clock instead.
                let now_hns = (active.as_nanos() / 100) as i64;
                let (v_ts, v_dur) = if cfr {
                    (
                        cfr_frame_timestamp_hns(v_idx, fps),
                        cfr_frame_duration_hns(v_idx, fps),
                    )
                } else {
                    let ts = if v_idx == 0 {
                        0
                    } else {
                        now_hns.max(last_v_ts + 1)
                    };
                    last_v_ts = ts;
                    (ts, frame_dur_hns)
                };

                let mut wrote_gpu = false;
                if let Some(ref mut zc) = wgc_zerocopy {
                    match zc.write_next_to_sink_writer(&sink, v_ts, v_dur) {
                        Ok(true) => {
                            wrote_gpu = true;
                            used_wgc_zerocopy = true;
                            active_method = cd::WindowCaptureMethod::Wgc;
                            have_frame = true;
                        }
                        Ok(false) => {}
                        Err(_) => {
                            // Seamless fallback to CPU/GDI path if WGC device resets mid-session.
                            wgc_zerocopy = None;
                        }
                    }
                }

                if !wrote_gpu {
                    let grab_dst = if live_vsr.is_some() { &mut raw_bgra } else { &mut bgra };
                    let (tw, th) = if live_vsr.is_some() { (grab_w, grab_h) } else { (w, h) };

                    if let Some(grab) = custom_grab {
                        let captured = cd::capture_region_bgra_with_options(grab, capture_options)?;
                        active_method = captured.method_used;
                        if captured.fallback_reason.is_some() {
                            active_fallback = captured.fallback_reason;
                        }
                        let copy_w = tw.min(captured.width);
                        let copy_h = th.min(captured.height);
                        for row in 0..copy_h {
                            let src_start = row * captured.width * 4;
                            let dst_start = row * tw * 4;
                            grab_dst[dst_start..dst_start + copy_w * 4]
                                .copy_from_slice(&captured.bgra[src_start..src_start + copy_w * 4]);
                        }
                    } else if let Some(ref mut wgc) = wgc_cpu {
                        let wait_ms = if have_frame { 0 } else { 400 };
                        match wgc.next_bgra_wait(wait_ms, tw, th, grab_dst) {
                            Ok(true) => {
                                if capture_cursor && !wgc.cursor_control_supported() {
                                    let (ox, oy) = match ffi::display_index_for_hwnd(hwnd) {
                                        Some(idx) => ffi::display_at(idx)
                                            .map(|d| (d.left, d.top))
                                            .unwrap_or((0, 0)),
                                        None => ffi::window_bounds(hwnd)
                                            .map(|r| (r.x, r.y))
                                            .unwrap_or((0, 0)),
                                    };
                                    let _ = ffi::composite_cursor_on_bgra(grab_dst, tw, th, ox, oy);
                                }
                                active_method = cd::WindowCaptureMethod::Wgc;
                                have_frame = true;
                            }
                            Ok(false) => {
                                if !have_frame {
                                    if let Ok((used, reason)) = ffi::capture_window_bgra_with_options(
                                        hwnd,
                                        tw as i32,
                                        th as i32,
                                        grab_dst,
                                        capture_options,
                                    ) {
                                        active_method = used;
                                        if reason.is_some() {
                                            active_fallback = reason;
                                        }
                                    }
                                    have_frame = true;
                                }
                            }
                            Err(_) => {
                                wgc_cpu = None;
                                if let Ok((used, reason)) = ffi::capture_window_bgra_with_options(
                                    hwnd,
                                    tw as i32,
                                    th as i32,
                                    grab_dst,
                                    capture_options,
                                ) {
                                    active_method = used;
                                    if reason.is_some() {
                                        active_fallback = reason;
                                    }
                                }
                            }
                        }
                    } else if let Some(ref mut d) = dxgi {
                        match d.acquire_bgra(timeout_ms, tw, th, grab_dst) {
                            Ok(true) => {
                                if capture_cursor {
                                    let (ox, oy) = dxgi_display_index
                                        .and_then(ffi::display_at)
                                        .map(|disp| (disp.left, disp.top))
                                        .unwrap_or((0, 0));
                                    let _ = ffi::composite_cursor_on_bgra(grab_dst, tw, th, ox, oy);
                                }
                                active_method = cd::WindowCaptureMethod::DxgiDwm;
                                have_frame = true;
                            }
                            Ok(false) => {
                                if !have_frame {
                                    if let Ok((used, reason)) = ffi::capture_window_bgra_with_options(
                                        hwnd,
                                        tw as i32,
                                        th as i32,
                                        grab_dst,
                                        capture_options,
                                    ) {
                                        active_method = used;
                                        if reason.is_some() {
                                            active_fallback = reason;
                                        }
                                    }
                                    have_frame = true;
                                }
                            }
                            Err(e) if e == "DXGI_ACCESS_LOST" => {
                                dxgi = match dxgi_display_index {
                                    Some(0) => ffi::DxgiDuplicator::open().ok(),
                                    Some(idx) => ffi::DxgiDuplicator::open_at(idx).ok(),
                                    None => None,
                                };
                            }
                            Err(_) => {}
                        }
                    } else {
                        let (used, reason) = ffi::capture_window_bgra_with_options(
                            hwnd,
                            tw as i32,
                            th as i32,
                            grab_dst,
                            capture_options,
                        )?;
                        active_method = used;
                        if reason.is_some() {
                            active_fallback = reason;
                        }
                    }

                    if let Some(ref mut vsr) = live_vsr {
                        let pts_ms = start_time.elapsed().as_millis() as u64;
                        let frame = crate::screen_capture::frame::Frame::from_bgra(
                            grab_w as u32,
                            grab_h as u32,
                            pts_ms,
                            raw_bgra.clone(),
                        )?;
                        let up = vsr.upscale_frame(&frame, upscale_target)?;
                        if up.width as usize == w && up.height as usize == h {
                            bgra = up.bgra;
                        } else {
                            let fitted = crate::screen_capture::basic::fit_to_encoder(&up, w as u32, h as u32)?;
                            bgra = fitted.bgra;
                        }
                    }

                    bgra_to_nv12(&bgra, w, h, &mut nv12);
                    sink.write_video(&nv12, v_ts, v_dur)?;
                }

                // Drain WASAPI loopback audio (resampled to 48 kHz stereo i16) and keep locked to the active clock.
                let mut pcm = if let Some(ref wa) = wasapi {
                    wa.read_stereo_48k_pcm(resample_stereo_i16)
                } else {
                    Vec::new()
                };
                let target_samples = ((now_hns.max(0) as u64 + frame_dur_hns as u64) * 48000) / 10_000_000;
                if pcm.is_empty() && audio_samples_written < target_samples {
                    let missing = (target_samples - audio_samples_written).min(48000 / 2) as usize;
                    if missing > 0 {
                        pcm = vec![0u8; missing * 4];
                    }
                }
                if !pcm.is_empty() {
                    let sample_frames = (pcm.len() / 4) as u64;
                    let a_ts = (audio_samples_written * 10_000_000 / 48000) as i64;
                    let a_dur = (sample_frames * 10_000_000 / 48000) as i64;
                    sink.write_audio(&pcm, a_ts, a_dur)?;
                    audio_samples_written += sample_frames;
                }

                v_idx += 1;
                frames_c.store(v_idx, Ordering::Relaxed);
            } else if let Some(ref wa) = wasapi {
                let _ = wa.read_stereo_48k_pcm(resample_stereo_i16);
            }
            let spent = tick.elapsed();
            if spent < frame_interval {
                thread::sleep(frame_interval - spent);
            }
        }

        sink.finalize()?;
        // Tag audio track with ISO 639-2 language code via mp4_mux
        tag_captured_mp4(&out_c);
        journal.finish();
        let duration_ms = pause_c
            .lock()
            .map(|controller| controller.recorded_duration().as_millis() as u64)
            .unwrap_or_else(|_| start_time.elapsed().as_millis() as u64);
        let fallback_suffix = active_fallback
            .as_deref()
            .map(|r| format!(" [fallback: {r}]"))
            .unwrap_or_default();
        let backend = if used_wgc_zerocopy && active_method == cd::WindowCaptureMethod::Wgc {
            format!("WGC Zero-Copy D3D11 GPU VideoProcessor ({cursor_tag}) -> Hardware Media Foundation")
        } else if custom_grab.is_some() {
            format!(
                "Win32 Region {} ({cursor_tag}){} + WASAPI Loopback + Media Foundation H.264/AAC",
                active_method.label(),
                fallback_suffix
            )
        } else if active_method == cd::WindowCaptureMethod::Wgc {
            format!("WGC ({cursor_tag}){} + WASAPI Loopback + Media Foundation H.264/AAC", fallback_suffix)
        } else if active_method == cd::WindowCaptureMethod::DxgiDwm {
            format!(
                "DXGI Desktop Duplication ({cursor_tag}){} + WASAPI Loopback + Media Foundation H.264/AAC",
                fallback_suffix
            )
        } else {
            format!(
                "Win32 {} ({cursor_tag}){} + WASAPI Loopback + Media Foundation H.264/AAC",
                active_method.label(),
                fallback_suffix
            )
        };
        Ok(ffi::CaptureSummary {
            output: out_c,
            frames: v_idx,
            duration_ms,
            backend,
        })
    });
    let worker = thread::spawn(move || -> R<CaptureSummary> {
        let res = ffi::join_worker(Some(inner))?;
        Ok(CaptureSummary {
            output: res.output,
            frames: res.frames,
            duration_ms: res.duration_ms,
            backend: res.backend,
        })
    });
    let handle = CaptureHandle { stop, started: Instant::now(), frames, pause, _output: out, worker: Some(worker) };
    crate::recording_pause::register_active(&handle.pause);
    Ok(handle)
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_save_verification_checks_finalized_capture_frames_without_blocking_the_save() {
        use crate::container_recording::{ContainerEncodeOptions, ContainerMediaSink, RecordingContainer};
        use crate::post_save_verification::operation;
        use serde_json::json;

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("capture-verification");
        for (container, file, submitted) in [
            (RecordingContainer::Mp4, "full.mp4", 5),
            (RecordingContainer::Matroska, "full.mkv", 5),
            (RecordingContainer::Mp4, "short.mp4", 6),
        ] {
            let output = data.path.join(file);
            let options = ContainerEncodeOptions::basic_default(container, 64, 48, (10, 1), 256, None);
            let mut sink = ContainerMediaSink::create(&output, options).unwrap();
            let picture = vec![128; 64 * 48 * 4];
            for _ in 0..5 {
                sink.push_bgra(&picture).unwrap();
            }
            // A missing frame is shorter than the default runtime tolerance.
            // The exact submission count must still expose the short save.
            finish_capture(sink, &output, "capture", submitted, submitted * 100, false).unwrap();
            assert!(output.is_file());
            let listing = operation(&json!({"action": "list"})).unwrap();
            let record = listing["records"].as_array().unwrap().iter()
                .find(|r| r["output"] == json!(output)).unwrap();
            assert!(record["source"].is_null());
            let expected_status = if submitted == 5 { "passed" } else { "issues" };
            let full = operation(&json!({"action": "reverify", "id": record["id"]})).unwrap();
            assert_eq!(record["status"], expected_status, "{full}");
            assert_eq!(full["status"], expected_status, "{full}");
            assert_eq!(full["capture"]["frames"], submitted);
            assert_eq!(full["checks"][0]["measured"], 5);
            assert!(full["quality"].is_null());
        }
    }

    #[test]
    fn bgra_to_nv12_converts_pure_colors() {
        let mut bgra = vec![0u8; 4 * 4 * 4];
        for px in bgra.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
            px[3] = 255;
        }
        let mut nv12 = vec![0u8; 4 * 4 * 3 / 2];
        bgra_to_nv12(&bgra, 4, 4, &mut nv12);
        assert!(nv12[..16].iter().all(|&y| y == 235));
        assert!(nv12[16..].iter().all(|&uv| uv == 128));
    }

    #[test]
    fn resample_stereo_i16_scales_44100_to_48000() {
        // 1 second of 44.1 kHz stereo ramp
        let mut src = Vec::with_capacity(44100 * 2);
        for i in 0..44100 {
            let v = ((i as i32 * 30000 / 44100) - 15000) as i16;
            src.push(v);
            src.push(-v);
        }
        let dst = resample_stereo_i16(&src, 44100, 48000);
        assert_eq!(dst.len(), 48000 * 2);
        // Endpoints and midpoint preserve polarity and magnitude
        assert!((dst[0] - src[0]).abs() <= 2);
        assert!((dst[1] - src[1]).abs() <= 2);
        assert!((dst[dst.len() - 2] - src[src.len() - 2]).abs() <= 10);
    }

    #[test]
    fn qpc_delta_to_hns_exact_wall_clock() {
        assert_eq!(qpc_delta_to_hns(10_000_000, 10_000_000), 10_000_000);
        assert_eq!(qpc_delta_to_hns(30_000_000, 10_000_000), 30_000_000);
        assert_eq!(qpc_delta_to_hns(0, 10_000_000), 0);
    }

    #[test]
    fn recording_plan_wires_saved_source_region_and_dpi_framing() {
        let displays = vec![
            crate::capture_select::DisplayRecord {
                index: 0,
                id: "monitor:DP-1".into(),
                name: "DP-1".into(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
                dpi_x1000: 96_000,
                primary: true,
                bounds_are_logical: false,
            },
            crate::capture_select::DisplayRecord {
                index: 1,
                id: "monitor:HDMI-2".into(),
                name: "HDMI-2".into(),
                x: 1920,
                y: 0,
                width: 1280,
                height: 720,
                scale_percent: 150,
                dpi_x1000: 144_000,
                primary: false,
                bounds_are_logical: true,
            },
        ];
        let sources = vec![
            CaptureSource { id: "monitor:0".into(), label: "DP-1".into(), hwnd: 0 },
            CaptureSource { id: "monitor:1".into(), label: "HDMI-2".into(), hwnd: -1 },
        ];
        let selection = crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into());
        let picked = resolve_source_for_selection(&sources, &selection, &displays).unwrap();
        assert_eq!(picked.id, "monitor:1");
        assert_eq!(picked.hwnd, -1);

        let framing = CaptureFraming {
            source: selection,
            region: Some((40, 20, 800, 600)),
            region_mode: crate::capture_select::RegionMode::Manual,
            dpi_framing: true,
            window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
            capture_cursor: true,
        };
        let plan = resolve_recording_plan(&picked, &framing, &displays, &[]).unwrap();
        assert_eq!(plan.scope.x, 1920);
        assert_eq!(plan.scope.width, 1920);
        assert_eq!(plan.scope.height, 1080);
        assert_eq!(plan.grab, disc_os_ffi::capture_devices::CaptureRect::new(1960, 20, 800, 600));
    }

    #[test]
    fn window_recording_plan_follows_crop_ai_region_and_dpi_framing_dimensions() {
        let displays = vec![
            crate::capture_select::DisplayRecord {
                index: 0,
                id: "monitor:DP-1".into(),
                name: "DP-1".into(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
                dpi_x1000: 96_000,
                primary: true,
                bounds_are_logical: false,
            },
            crate::capture_select::DisplayRecord {
                index: 1,
                id: "monitor:HDMI-2".into(),
                name: "HDMI-2".into(),
                x: 1920,
                y: 0,
                width: 1280,
                height: 720,
                scale_percent: 150,
                dpi_x1000: 144_000,
                primary: false,
                bounds_are_logical: true,
            },
        ];
        let src = CaptureSource { id: "monitor:1".into(), label: "HDMI-2".into(), hwnd: -1 };

        // 1. Uncropped full monitor uses DXGI display index 1 at full 1920x1080 physical size.
        let uncropped = plan_window_recording_with_probe(
            &src,
            &CaptureFraming {
                source: crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into()),
                region: None,
                region_mode: crate::capture_select::RegionMode::Manual,
                dpi_framing: true,
                window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
            &displays,
            &[],
            (1920, 1080),
            |_| Err("no probe needed".into()),
        )
        .unwrap();
        assert_eq!((uncropped.output_width, uncropped.output_height), (1920, 1080));
        assert_eq!(uncropped.dxgi_display_index, Some(1));
        assert_eq!(uncropped.custom_grab, None);

        // 2. Manual crops (16:9 640x360 and non-16:9 400x400, 960x1080) output exact crop size!
        for (rx, ry, rw, rh) in [(10, 10, 640u32, 360u32), (100, 100, 400, 400), (0, 0, 960, 1080)] {
            let cropped = plan_window_recording_with_probe(
                &src,
                &CaptureFraming {
                    source: crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into()),
                    region: Some((rx, ry, rw, rh)),
                    region_mode: crate::capture_select::RegionMode::Manual,
                    dpi_framing: true,
                    window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                    capture_cursor: true,
                },
                &displays,
                &[],
                (1920, 1080),
                |_| Err("no probe needed".into()),
            )
            .unwrap();
            assert_eq!((cropped.output_width, cropped.output_height), (rw, rh));
            assert_eq!(
                cropped.custom_grab,
                Some(disc_os_ffi::capture_devices::CaptureRect::new(1920 + rx, ry, rw, rh))
            );
            assert_eq!(cropped.dxgi_display_index, None);
        }

        // 3. DPI framing off uses logical 1280x720 dimensions via custom_grab.
        let logical = plan_window_recording_with_probe(
            &src,
            &CaptureFraming {
                source: crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into()),
                region: None,
                region_mode: crate::capture_select::RegionMode::Manual,
                dpi_framing: false,
                window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
            &displays,
            &[],
            (1920, 1080),
            |_| Err("no probe needed".into()),
        )
        .unwrap();
        assert_eq!((logical.output_width, logical.output_height), (1280, 720));
        assert_eq!(
            logical.custom_grab,
            Some(disc_os_ffi::capture_devices::CaptureRect::new(1920, 0, 1280, 720))
        );

        // 4. AI region mode tightens onto a synthetic letterboxed frame (160px side bars, 120px top/bottom bars -> 1600x840).
        let ai_plan = plan_window_recording_with_probe(
            &src,
            &CaptureFraming {
                source: crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into()),
                region: None,
                region_mode: crate::capture_select::RegionMode::Ai,
                dpi_framing: true,
                window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
            &displays,
            &[],
            (1920, 1080),
            |rect| {
                let mut bgra = vec![0u8; (rect.width * rect.height * 4) as usize];
                for y in 120..(rect.height - 120) {
                    for x in 160..(rect.width - 160) {
                        let p = ((y * rect.width + x) * 4) as usize;
                        bgra[p] = 180;
                        bgra[p + 1] = 190;
                        bgra[p + 2] = 200;
                        bgra[p + 3] = 255;
                    }
                }
                Ok(crate::capture_select::GrabbedFrame {
                    width: rect.width,
                    height: rect.height,
                    bgra,
                })
            },
        )
        .unwrap();
        assert_eq!((ai_plan.output_width, ai_plan.output_height), (1600, 840));
        assert_eq!(
            ai_plan.custom_grab,
            Some(disc_os_ffi::capture_devices::CaptureRect::new(1920 + 160, 120, 1600, 840))
        );

        // 5. Out-of-bounds region is refused.
        assert!(plan_window_recording_with_probe(
            &src,
            &CaptureFraming {
                source: crate::capture_select::SourceSelection::DisplayId("monitor:HDMI-2".into()),
                region: Some((99999, 99999, 5, 5)),
                region_mode: crate::capture_select::RegionMode::Manual,
                dpi_framing: true,
                window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
            &displays,
            &[],
            (1920, 1080),
            |_| Err("no probe".into()),
        )
        .is_err());

        // 6. Clipped "all" span with a negative-origin virtual monitor is refused in AI mode.
        let neg_displays = vec![
            crate::capture_select::DisplayRecord {
                index: 0,
                id: "monitor:gapleft".into(),
                name: "gapleft".into(),
                x: -1920,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
                dpi_x1000: 96_000,
                primary: false,
                bounds_are_logical: false,
            },
            crate::capture_select::DisplayRecord {
                index: 1,
                id: "monitor:screen-0".into(),
                name: "screen-0".into(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
                dpi_x1000: 96_000,
                primary: true,
                bounds_are_logical: false,
            },
        ];
        let clipped_err = plan_window_recording_with_probe(
            &CaptureSource { id: "monitor:0".into(), label: "All".into(), hwnd: 0 },
            &CaptureFraming {
                source: crate::capture_select::SourceSelection::All,
                region: None,
                region_mode: crate::capture_select::RegionMode::Ai,
                dpi_framing: true,
                window_method: disc_os_ffi::capture_devices::WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
            &neg_displays,
            &[],
            (1920, 1080),
            |_| {
                Ok(crate::capture_select::GrabbedFrame {
                    width: 1920,
                    height: 1080,
                    bgra: vec![0u8; 1920 * 1080 * 4],
                })
            },
        )
        .unwrap_err();
        assert!(
            clipped_err.contains("outside the live framebuffer"),
            "unexpected clipped refusal: {clipped_err}"
        );
    }

    #[cfg(target_os = "linux")]
    fn assert_linux_capture_loop_drains_paused_audio(cfr: bool) {
        use disc_os_ffi::audio_linux::{AudioRingBuffer, MAX_RING_SAMPLES};

        struct RingPcmSource(Arc<Mutex<AudioRingBuffer>>);
        impl Pcm48kStereoSource for RingPcmSource {
            fn drain_stereo_48k_pcm(&mut self) -> Vec<u8> {
                self.0.lock().unwrap().drain_le_bytes()
            }
        }

        struct RecordingSink {
            keyframes: Arc<AtomicU64>,
            audio_blocks: Arc<Mutex<Vec<Vec<f32>>>>,
        }
        impl CaptureMediaOutput for RecordingSink {
            fn request_keyframe(&mut self) {
                self.keyframes.fetch_add(1, Ordering::SeqCst);
            }
            fn push_bgra(&mut self, _bgra: &[u8]) -> R<()> {
                Ok(())
            }
            fn push_duplicate_frame(&mut self) -> R<()> {
                Ok(())
            }
            fn push_bgra_vfr(&mut self, _bgra: &[u8], _pts_us: u64, _dur_us: u64) -> R<()> {
                Ok(())
            }
            fn push_audio(&mut self, samples: &[f32]) -> R<()> {
                self.audio_blocks.lock().unwrap().push(samples.to_vec());
                Ok(())
            }
        }

        const PRE_PAUSE_I16: i16 = 8_192; // +0.25
        const PAUSED_STALE_I16: i16 = -29_491; // ~-0.90
        const POST_RESUME_I16: i16 = 16_384; // +0.50

        let ring = Arc::new(Mutex::new(AudioRingBuffer::new(MAX_RING_SAMPLES)));
        // Seed 3.5 frames (5600 stereo frames) of pre-pause audio so audio_fifo retains
        // leftover pre-pause samples after the first frame is emitted.
        ring.lock().unwrap().push_stereo(&vec![PRE_PAUSE_I16; 5600 * 2]);

        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(AtomicU64::new(0));
        let pause = Arc::new(Mutex::new(PauseController::new()));
        let keyframes = Arc::new(AtomicU64::new(0));
        let audio_blocks: Arc<Mutex<Vec<Vec<f32>>>> = Arc::new(Mutex::new(Vec::new()));
        let resumed_live = Arc::new(AtomicBool::new(false));

        let stop_w = stop.clone();
        let frames_w = frames.clone();
        let pause_w = pause.clone();
        let ring_w = ring.clone();
        let ring_grab = ring.clone();
        let resumed_grab = resumed_live.clone();
        let keyframes_w = keyframes.clone();
        let audio_blocks_w = audio_blocks.clone();

        let worker = thread::spawn(move || {
            let mut sink = RecordingSink {
                keyframes: keyframes_w,
                audio_blocks: audio_blocks_w,
            };
            run_non_windows_capture_loop(
                &mut sink,
                CaptureLoopConfig {
                    cfr,
                    fps_num: 30,
                    fps_den: 1,
                    audio_rate: 48_000,
                    audio_channels: 2,
                },
                &stop_w,
                &frames_w,
                &pause_w,
                Some(RingPcmSource(ring_w)),
                move |_pts_ms| {
                    if resumed_grab.load(Ordering::Acquire) {
                        // Simulate fresh live audio arriving concurrently with post-resume frames.
                        ring_grab
                            .lock()
                            .unwrap()
                            .push_stereo(&vec![POST_RESUME_I16; 1600 * 2]);
                    }
                    Ok(vec![0u8; 4 * 4 * 4])
                },
                None,
            )
        });

        // Wait for at least one active frame and audio block before pausing.
        let deadline = Instant::now() + Duration::from_secs(3);
        while frames.load(Ordering::Relaxed) < 1 || audio_blocks.lock().unwrap().is_empty() {
            assert!(Instant::now() < deadline, "timed out waiting for pre-pause frame (cfr={cfr})");
            thread::sleep(Duration::from_millis(5));
        }

        // Pause the recording.
        pause.lock().unwrap().pause().unwrap();
        thread::sleep(Duration::from_millis(20));
        let blocks_before_resume = audio_blocks.lock().unwrap().len();

        // Fill the full 250 ms Linux loopback ring buffer with distinctive stale paused audio.
        ring.lock()
            .unwrap()
            .push_stereo(&vec![PAUSED_STALE_I16; MAX_RING_SAMPLES]);
        thread::sleep(Duration::from_millis(30));

        // The paused loop must actively drain the loopback ring buffer while paused.
        let queued_while_paused = ring.lock().unwrap().len();
        assert_eq!(
            queued_while_paused, 0,
            "Linux loopback ring must be drained while paused (cfr={cfr}), still queued {queued_while_paused} samples"
        );

        // Also inject stale paused audio right before resume to verify the resume_key drain.
        ring.lock()
            .unwrap()
            .push_stereo(&vec![PAUSED_STALE_I16; 1600 * 2]);
        resumed_live.store(true, Ordering::Release);
        pause.lock().unwrap().resume().unwrap();

        // Wait for at least 2 post-resume audio blocks.
        let resume_deadline = Instant::now() + Duration::from_secs(3);
        while audio_blocks.lock().unwrap().len() < blocks_before_resume + 2 {
            assert!(
                Instant::now() < resume_deadline,
                "timed out waiting for post-resume audio blocks (cfr={cfr})"
            );
            thread::sleep(Duration::from_millis(5));
        }
        stop.store(true, Ordering::SeqCst);
        let (total_frames, _dur_ms) = worker.join().unwrap().unwrap();
        assert!(total_frames >= 3, "expected at least 3 frames (cfr={cfr}), got {total_frames}");
        assert!(
            keyframes.load(Ordering::SeqCst) >= 1,
            "resume must request a keyframe (cfr={cfr})"
        );

        let all_blocks = audio_blocks.lock().unwrap();
        let post_resume = &all_blocks[blocks_before_resume..];
        assert!(!post_resume.is_empty(), "expected post-resume audio blocks (cfr={cfr})");
        let mut saw_live_post_resume = false;
        for (idx, block) in post_resume.iter().enumerate() {
            for &sample in block {
                assert!(
                    sample > -0.5,
                    "stale paused audio leaked into post-resume block {idx} (cfr={cfr}): sample={sample}"
                );
                assert!(
                    !(0.15..=0.35).contains(&sample),
                    "leftover pre-pause audio_fifo leaked into post-resume block {idx} (cfr={cfr}): sample={sample}"
                );
                if (0.45..=0.55).contains(&sample) {
                    saw_live_post_resume = true;
                }
            }
        }
        assert!(
            saw_live_post_resume,
            "expected live post-resume audio (+0.5) immediately after resume (cfr={cfr})"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_cfr_capture_drains_loopback_and_fifo_during_pause_and_resume() {
        assert_linux_capture_loop_drains_paused_audio(true);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_vfr_capture_drains_loopback_and_fifo_during_pause_and_resume() {
        assert_linux_capture_loop_drains_paused_audio(false);
    }

    #[test]
    fn resample_multichannel_preserves_eight_discrete_channels() {
        let frames_in = 441usize;
        let mut src = Vec::with_capacity(frames_in * 8);
        for _ in 0..frames_in {
            for c in 0..8 {
                src.push(((c as i16) + 1) * 1500);
            }
        }
        let dst = resample_multichannel_i16(&src, 8, 44_100, 48_000);
        assert_eq!(dst.len(), 480 * 8);
        for c in 0..8 {
            let expected = ((c as i16) + 1) * 1500;
            assert!((dst[200 * 8 + c] - expected).abs() <= 1, "channel {c} drifted");
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn sources_from_inventory_reuses_displays_and_windows_with_headless_fallback() {
        let empty = sources_from_inventory(&[], &[]);
        assert_eq!(empty.len(), 1);
        assert_eq!(empty[0].id, "screen:0");
        assert_eq!(empty[0].label, "Primary Display");
        assert_eq!(empty[0].hwnd, 0);

        let displays = vec![crate::capture_select::DisplayRecord {
            id: "x11-output-0".into(),
            index: 0,
            name: "DP-1".into(),
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
            bounds_are_logical: false,
        }];
        let windows = vec![crate::capture_select::WindowRecord {
            id: 42,
            title: "Preview".into(),
            pid: 7,
            x: 10,
            y: 20,
            width: 800,
            height: 600,
            visible: true,
            monitor_index: Some(0),
        }];
        let populated = sources_from_inventory(&displays, &windows);
        assert_eq!(populated.len(), 2);
        assert_eq!(populated[0].id, "monitor:0");
        assert_eq!(populated[0].label, "DP-1");
        assert_eq!(populated[0].hwnd, 0);
        assert_eq!(populated[1].id, "hwnd:42");
        assert_eq!(populated[1].label, "Preview");
        assert_eq!(populated[1].hwnd, 42);
    }
}
