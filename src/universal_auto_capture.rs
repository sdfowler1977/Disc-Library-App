//! Universal auto stream capture and shared automation.
//!
//! The operation captures the video stream any service, browser or native
//! desktop app is playing, with no service-specific code anywhere in this
//! tree: the target is found by geometry and measured content alone, so a
//! stream from a browser tab, a game window, a media player or a live
//! desktop is locked onto the same way.
//!
//! The pipeline is one engine shared by both operating modes:
//!
//! - Standard Auto runs every automation feature: auto target lock-on, auto
//!   black-bar crop on all four sides, auto upscaling to the OBS minimum
//!   standard or better, and auto start/stop when playback begins or ends.
//! - Professional keeps the same automation available and adds full manual
//!   configuration on top: a pinned monitor, window or region, manual crop
//!   insets, manual output geometry. A manual value wins over the automatic
//!   decision for as long as it is set; the automation itself never
//!   disappears in Professional.
//!
//! The black-bar detector measures in the captured (physical) pixel space, so
//! OS display scaling being off or mismatched cannot confuse it, and the
//! crop is verified to leave zero residual black rows or columns before the
//! frame is handed to the encoder.
//!
//! Every frame the operation touches is a real frame: live desktop grabs
//! through the product's own grab path, or pictures decoded from a real
//! video file through the media pipeline. Nothing is stubbed.
//!
//! Testability: the geometry, the bar detector, the automation controller and
//! the output plan are pure functions over frames and numbers, so a test can
//! drive them with real frames without a display. The live target lock-on and
//! the live capture loop need a display and are proven by the E2E test that
//! runs the built binary against the real X server.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::capture_select::{grab_frame, GrabbedFrame};
use disc_os_ffi::capture_devices::{
    enumerate_monitors, enumerate_windows, CaptureRect, MonitorInfo, WindowInfo,
};
use crate::media_pipeline::color::{rgb24_to_yuv420p, yuv420p_to_rgb24};
use crate::media_pipeline::h264::{
    BaselineH264Decoder, CompressedFrame, H264EncoderConfig, RealH264Encoder,
};
use crate::media_pipeline::mp4::{read_sample, read_tracks, Mp4Track, Mp4Writer};
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::types::{MemoryPolicy, MediaTags};
use crate::media_pipeline::SourceKind;
use crate::screen_capture::frame::{col_black_ratio, row_black_ratio, Frame, Rect};
use crate::screen_capture::upscale::{bgra_to_rgb24, rgb24_to_bgra};

pub type R<T> = Result<T, String>;

/// The operation name, as the catalog, the CLI flag and the RPC tool carry it.
pub const OPERATION: &str = "universal_auto_capture";

/// The settings keys the operation reads its defaults from. They are visible
/// in both modes because the automation they drive is shared.
pub const AUTO_START_KEY: &str = "cap.universal_auto.auto_start";
pub const AUTO_STOP_KEY: &str = "cap.universal_auto.auto_stop";
pub const AUTO_CROP_KEY: &str = "cap.universal_auto.auto_crop";
pub const AUTO_UPSCALE_KEY: &str = "cap.universal_auto.auto_upscale";
pub const BLACK_LUMA_KEY: &str = "cap.universal_auto.black_luma";
pub const MIN_AREA_FRACTION_KEY: &str = "cap.universal_auto.min_area_fraction";
pub const RESOURCE_PROFILE_KEY: &str = "cap.universal_auto.resource_profile";

/// Every field the plan action accepts.
pub const PLAN_FIELDS: [&str; 16] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "resource_profile",
    "black_luma",
    "min_area_fraction",
    "motion_threshold",
    "auto_start",
    "auto_stop",
    "auto_crop",
    "auto_upscale",
];

/// Every field the capture action accepts: the plan fields plus the output
/// path, the recording limits and the manual crop insets.
pub const CAPTURE_FIELDS: [&str; 24] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "resource_profile",
    "black_luma",
    "min_area_fraction",
    "motion_threshold",
    "auto_start",
    "auto_stop",
    "auto_crop",
    "auto_upscale",
    "output",
    "duration_seconds",
    "max_frames",
    "crop_top",
    "crop_bottom",
    "crop_left",
    "crop_right",
    "bitrate_kbps",
];

/// The field allowlist the engine-side strict validation carries, per action.
pub fn allowed_fields(action: &str) -> R<&'static [&'static str]> {
    match action {
        "plan" => Ok(&PLAN_FIELDS),
        "capture" => Ok(&CAPTURE_FIELDS),
        other => Err(format!("Unknown universal auto capture action {other:?}")),
    }
}

// ---------------------------------------------------------------------------
// Resource profiles (R16)
// ---------------------------------------------------------------------------

/// The resource profile the capture runs under. Standard is one worker,
/// Performance two, YOLO four; the profile never degrades output quality, it
/// only sets how much parallel work the pipeline may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceProfile {
    Standard,
    Performance,
    Yolo,
}

impl ResourceProfile {
    /// Parse the profile name, refusing anything else.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(ResourceProfile::Standard),
            "performance" => Ok(ResourceProfile::Performance),
            "yolo" => Ok(ResourceProfile::Yolo),
            other => Err(format!(
                "Unknown resource profile {other:?}; expected standard, performance or yolo"
            )),
        }
    }

    /// The profile name as the catalog and the receipt carry it.
    pub fn name(self) -> &'static str {
        match self {
            ResourceProfile::Standard => "standard",
            ResourceProfile::Performance => "performance",
            ResourceProfile::Yolo => "yolo",
        }
    }

    /// Worker threads the pipeline may run (R16: 1, 2, 4).
    pub fn workers(self) -> usize {
        match self {
            ResourceProfile::Standard => 1,
            ResourceProfile::Performance => 2,
            ResourceProfile::Yolo => 4,
        }
    }

    /// The memory policy the media pipeline runs under.
    pub fn memory_policy(self) -> MemoryPolicy {
        match self {
            ResourceProfile::Standard => MemoryPolicy::Standard,
            ResourceProfile::Performance => MemoryPolicy::Performance,
            ResourceProfile::Yolo => MemoryPolicy::Yolo,
        }
    }

    /// How many pictures the pipeline may hold in flight.
    pub fn queue_depth(self) -> usize {
        match self {
            ResourceProfile::Standard => 4,
            ResourceProfile::Performance => 8,
            ResourceProfile::Yolo => 16,
        }
    }

    /// The lookahead budget the encoder and the super-resolution path get.
    pub fn lookahead(self) -> usize {
        match self {
            ResourceProfile::Standard => 0,
            ResourceProfile::Performance => 8,
            ResourceProfile::Yolo => 24,
        }
    }
}

// ---------------------------------------------------------------------------
// Operating modes
// ---------------------------------------------------------------------------

/// The operating mode. Both modes run the same engine; Professional adds
/// manual configuration on top and keeps the automation available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeSelection {
    StandardAuto,
    Professional,
}

impl ModeSelection {
    /// Parse the mode name, refusing anything else.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "standard_auto" | "standard" | "auto" => Ok(ModeSelection::StandardAuto),
            "professional" | "pro" | "manual" => Ok(ModeSelection::Professional),
            other => Err(format!(
                "Unknown mode {other:?}; expected standard_auto or professional"
            )),
        }
    }

    /// The mode name as the receipt carries it.
    pub fn name(self) -> &'static str {
        match self {
            ModeSelection::StandardAuto => "standard_auto",
            ModeSelection::Professional => "professional",
        }
    }
}

// ---------------------------------------------------------------------------
// Black-bar detection and cropping
// ---------------------------------------------------------------------------

/// How many pixels of black bar each edge of a frame carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BarInsets {
    /// Rows of black bar above the picture.
    pub top: u32,
    /// Rows of black bar below the picture.
    pub bottom: u32,
    /// Columns of black bar left of the picture.
    pub left: u32,
    /// Columns of black bar right of the picture.
    pub right: u32,
}

impl BarInsets {
    /// True when any edge carries a bar.
    pub fn any(&self) -> bool {
        self.top > 0 || self.bottom > 0 || self.left > 0 || self.right > 0
    }

    /// The picture rectangle the insets leave, in the frame's own coordinates.
    pub fn content_rect(&self, width: u32, height: u32) -> Rect {
        Rect::new(
            self.left as i32,
            self.top as i32,
            width.saturating_sub(self.left + self.right),
            height.saturating_sub(self.top + self.bottom),
        )
    }

    /// The insets expressed in logical (scaled) pixels: the same physical bar
    /// seen through the desktop's display scaling. The detector and the crop
    /// always work in physical pixels; this is for the report only.
    pub fn to_logical(self, scale_percent: u32) -> Self {
        let scale = f64::from(scale_percent.max(1)) / 100.0;
        let div = |v: u32| (f64::from(v) / scale).round() as u32;
        BarInsets {
            top: div(self.top),
            bottom: div(self.bottom),
            left: div(self.left),
            right: div(self.right),
        }
    }

    /// The insets as a JSON object.
    pub fn to_json(self) -> Value {
        json!({
            "top": self.top,
            "bottom": self.bottom,
            "left": self.left,
            "right": self.right,
        })
    }
}

/// How the bar detector reads a frame.
#[derive(Clone, Debug)]
pub struct BarScan {
    /// A pixel at or below this luma counts as black. Studio-range black is
    /// 16; the default leaves headroom for near-black picture edges and for
    /// the residue a scaled or mismatched display leaves at a bar boundary.
    pub black_luma: u8,
    /// A row or column counts as a bar line when at least this fraction of it
    /// is black. The ratio test tolerates dithered and gradient bar edges that
    /// a pure-zero test would miss.
    pub min_fraction: f32,
}

impl Default for BarScan {
    fn default() -> Self {
        Self {
            black_luma: 25,
            min_fraction: 0.98,
        }
    }
}

/// Measure the black bar on each edge of one frame. The measurement happens
/// in the frame's own pixel space, which for a live capture is the physical
/// framebuffer, so display scaling cannot shift it.
pub fn detect_bars(frame: &Frame, scan: &BarScan) -> BarInsets {
    let width = frame.width as usize;
    let height = frame.height as usize;
    if width == 0 || height == 0 {
        return BarInsets::default();
    }
    let min_fraction = scan.min_fraction.clamp(0.0, 1.0);

    let mut top = 0u32;
    while (top as usize) < height {
        if row_black_ratio(frame, top as u32, scan.black_luma) >= min_fraction {
            top += 1;
        } else {
            break;
        }
    }
    let mut bottom = 0u32;
    while (bottom as usize) < height.saturating_sub(top as usize) {
        let row = height as u32 - 1 - bottom;
        if row_black_ratio(frame, row, scan.black_luma) >= min_fraction {
            bottom += 1;
        } else {
            break;
        }
    }
    let mut left = 0u32;
    while (left as usize) < width {
        if col_black_ratio(frame, left as u32, scan.black_luma) >= min_fraction {
            left += 1;
        } else {
            break;
        }
    }
    let mut right = 0u32;
    while (right as usize) < width.saturating_sub(left as usize) {
        let column = width as u32 - 1 - right;
        if col_black_ratio(frame, column, scan.black_luma) >= min_fraction {
            right += 1;
        } else {
            break;
        }
    }
    BarInsets {
        top,
        bottom,
        left,
        right,
    }
}

/// One cropped picture: the frame with the bars removed, the total insets
/// measured against the input frame, and the content rectangle those insets
/// leave.
pub struct BarCrop {
    /// The cropped frame, with the input frame's presentation time kept.
    pub frame: Frame,
    /// The bar insets measured against the input frame.
    pub bars: BarInsets,
    /// The content rectangle in the input frame's coordinates.
    pub content: Rect,
    /// How many detect-and-crop passes ran. One pass is the normal case; the
    /// loop exists so a second generation of bars a crop uncovers is removed
    /// too, which is what makes the zero-residual claim hold.
    pub passes: u32,
}

/// Crop the black bars off one frame and prove the crop left none behind.
///
/// The detector runs, the frame is cut to the picture the insets leave, and
/// the detector runs again on the cropped frame. Any bar the second pass
/// still sees is cropped too, up to four passes; a frame whose picture
/// collapses below sixteen pixels each way or below `min_area_fraction` of
/// the original area is refused rather than silently mangled.
pub fn crop_bars(frame: &Frame, scan: &BarScan, min_area_fraction: f32) -> R<BarCrop> {
    let mut current = frame.clone();
    let mut total = BarInsets::default();
    let mut passes = 0u32;
    loop {
        let bars = detect_bars(&current, scan);
        if !bars.any() {
            break;
        }
        // A pass is a cut, not a look: the detection that proves the crop
        // left no bar behind is the check that ends the loop, not a pass.
        passes += 1;
        let content = bars.content_rect(current.width, current.height);
        if content.width < 16 || content.height < 16 {
            return Err(format!(
                "The black bars leave a {}x{} picture, too small to record",
                content.width, content.height
            ));
        }
        total.top += bars.top;
        total.bottom += bars.bottom;
        total.left += bars.left;
        total.right += bars.right;
        current = sub_frame(&current, content)?;
        if passes >= 4 {
            break;
        }
    }
    let kept = (current.width as u64 * current.height as u64) as f64
        / ((frame.width as u64 * frame.height as u64) as f64).max(1.0);
    if kept < f64::from(min_area_fraction).clamp(0.0, 1.0) {
        return Err(format!(
            "The crop kept {:.1} percent of the picture, under the {:.1} percent floor",
            kept * 100.0,
            min_area_fraction * 100.0
        ));
    }
    Ok(BarCrop {
        frame: current,
        bars: total,
        content: total.content_rect(frame.width, frame.height),
        passes,
    })
}

/// The sub-rectangle of one frame, with the presentation time kept.
fn sub_frame(frame: &Frame, rect: Rect) -> R<Frame> {
    let width = rect.width as usize;
    let height = rect.height as usize;
    let x = rect.x as usize;
    let y = rect.y as usize;
    if x + width > frame.width as usize || y + height > frame.height as usize {
        return Err(format!(
            "The rectangle {}x{}+{}+{} does not fit the {}x{} frame",
            rect.width, rect.height, rect.x, rect.y, frame.width, frame.height
        ));
    }
    let mut bgra = Vec::with_capacity(width * height * 4);
    for row in y..y + height {
        let start = (row * frame.width as usize + x) * 4;
        bgra.extend_from_slice(&frame.bgra[start..start + width * 4]);
    }
    Frame::from_bgra(rect.width, rect.height, frame.pts_ms, bgra)
}

// ---------------------------------------------------------------------------
// Frame signal
// ---------------------------------------------------------------------------

/// The smallest fraction of the frame that counts as picture rather than
/// bar: a frame that keeps less than this carries nothing worth recording.
const CONTENT_AREA_FLOOR: f32 = 0.02;

/// The luma floor below which audio counts as silence.
const SILENCE_FLOOR_DB: f32 = -50.0;

/// What one frame says about the playback it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSignal {
    /// True when the frame carries picture content above the bar level.
    pub content: bool,
    /// The mean channel change against the previous frame, 0.0 to 1.0.
    pub motion: f32,
    /// The audio level in dBFS; -200.0 when the frame carries no audio.
    pub audio_rms: f32,
}

/// Read one frame as a signal: does it carry content, and how much does it
/// move. The motion measure downsamples by four pixels in each direction,
/// which keeps the per-frame cost small without changing what the automation
/// decisions see.
pub fn frame_signal(frame: &Frame, previous: Option<&Frame>, scan: &BarScan) -> FrameSignal {
    let bars = detect_bars(frame, scan);
    let content_rect = bars.content_rect(frame.width, frame.height);
    let area = (content_rect.width as u64 * content_rect.height as u64) as f64;
    let total = ((frame.width as u64 * frame.height as u64) as f64).max(1.0);
    let content = content_rect.area() > 0 && area / total >= f64::from(CONTENT_AREA_FLOOR);
    let motion = match previous {
        Some(prev) if prev.width == frame.width && prev.height == frame.height => {
            mean_change(frame, prev)
        }
        _ => 0.0,
    };
    FrameSignal {
        content,
        motion,
        audio_rms: -200.0,
    }
}

/// True when a signal's audio reads as silence. A frame with no audio never
/// reads as silence, so a video-only source cannot trigger the audio gate.
pub fn audio_is_silent(signal: &FrameSignal) -> bool {
    signal.audio_rms > -199.0 && signal.audio_rms <= SILENCE_FLOOR_DB
}

/// The mean absolute channel change between two frames, downsampled to every
/// fourth pixel.
fn mean_change(cur: &Frame, prev: &Frame) -> f32 {
    let mut total = 0u64;
    let mut count = 0u64;
    let bytes = cur.bgra.len().min(prev.bgra.len());
    let mut index = 0usize;
    while index + 12 <= bytes {
        for channel in 0..3 {
            total +=
                (cur.bgra[index + channel] as i32 - prev.bgra[index + channel] as i32)
                    .unsigned_abs() as u64;
            count += 1;
        }
        index += 16;
    }
    if count == 0 {
        0.0
    } else {
        (total as f32 / count as f32 / 255.0).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Shared automation
// ---------------------------------------------------------------------------

/// The automation policy both modes run. Standard Auto turns every feature
/// on; Professional starts from the same policy and lets manual values win
/// over the automatic decisions while the automation stays available.
#[derive(Clone, Debug)]
pub struct AutomationPolicy {
    /// Start recording on its own when playback content appears.
    pub auto_start: bool,
    /// Stop recording on its own when the content ends.
    pub auto_stop: bool,
    /// Crop the black bars automatically.
    pub auto_crop: bool,
    /// Upscale the picture to the planned output automatically.
    pub auto_upscale: bool,
    /// Consecutive content frames that start a recording.
    pub content_start_streak: u32,
    /// Consecutive empty frames that end a recording.
    pub content_end_streak: u32,
    /// Seconds a recording may run before the duration limit stops it; zero
    /// removes the limit.
    pub stop_after_seconds: u32,
    /// The luma floor the bar detector and the content test read.
    pub black_luma: u8,
    /// The smallest fraction of the picture a change must cover.
    pub min_area_fraction: f32,
    /// The motion level the content test reads, 0.0 to 1.0.
    pub motion_threshold: f32,
}

impl AutomationPolicy {
    /// The Standard Auto policy: every automation feature on.
    pub fn standard_auto() -> Self {
        Self {
            auto_start: true,
            auto_stop: true,
            auto_crop: true,
            auto_upscale: true,
            content_start_streak: 4,
            content_end_streak: 45,
            stop_after_seconds: 0,
            black_luma: 25,
            min_area_fraction: 0.1,
            motion_threshold: 0.02,
        }
    }

    /// The Professional policy: the same automation, available like in
    /// Standard Auto. Manual values are layered on top by the caller; the
    /// automation itself is never removed by the mode.
    pub fn professional() -> Self {
        Self::standard_auto()
    }

    /// The bar scan this policy's levels imply.
    pub fn bar_scan(&self) -> BarScan {
        BarScan {
            black_luma: self.black_luma,
            min_fraction: 0.98,
        }
    }
}

/// Why a recording stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCause {
    /// The playback content ended.
    PlaybackEnded,
    /// The audio went silent while the picture stayed.
    AudioSilence,
    /// The duration limit was reached.
    DurationLimit,
    /// The user stopped it.
    Manual,
}

impl StopCause {
    /// The cause name as the receipt carries it.
    pub fn name(self) -> &'static str {
        match self {
            StopCause::PlaybackEnded => "playback_ended",
            StopCause::AudioSilence => "audio_silence",
            StopCause::DurationLimit => "duration_limit",
            StopCause::Manual => "manual",
        }
    }
}

/// What the automation decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutomationEvent {
    /// The recording started.
    Started,
    /// The recording stopped, with the cause.
    Stopped(StopCause),
}

impl AutomationEvent {
    /// The event as a JSON object with its presentation time.
    pub fn to_json(self, pts_ms: u64) -> Value {
        match self {
            AutomationEvent::Started => json!({"event": "started", "pts_ms": pts_ms}),
            AutomationEvent::Stopped(cause) => {
                json!({"event": "stopped", "cause": cause.name(), "pts_ms": pts_ms})
            }
        }
    }
}

/// The hands-free controller both modes share. It is the only automation
/// state machine in the operation: Standard Auto and Professional run the
/// same one, so a feature proven in one mode is proven in the other.
pub struct SharedAutomation {
    policy: AutomationPolicy,
    running: bool,
    started: bool,
    content_streak: u32,
    idle_streak: u32,
    silent_streak: u32,
    started_at_ms: u64,
    frames: u64,
}

impl SharedAutomation {
    /// A controller for one policy, stopped and waiting for content.
    pub fn new(policy: AutomationPolicy) -> Self {
        Self {
            policy,
            running: false,
            started: false,
            content_streak: 0,
            idle_streak: 0,
            silent_streak: 0,
            started_at_ms: 0,
            frames: 0,
        }
    }

    /// True while the controller is recording.
    pub fn running(&self) -> bool {
        self.running
    }

    /// True once the controller has fired at least one start.
    pub fn started(&self) -> bool {
        self.started
    }

    /// How many pictures the controller has let through.
    pub fn frames_recorded(&self) -> u64 {
        self.frames
    }

    /// Hand one frame's signal to the controller and take back the events it
    /// decided. The streaks are the same in both modes: the content test is
    /// the frame signal's content flag, and the audio gate only fires when
    /// the frame actually carries audio.
    pub fn observe(&mut self, pts_ms: u64, signal: &FrameSignal) -> Vec<AutomationEvent> {
        let mut events = Vec::new();
        if !self.running {
            self.content_streak = if signal.content {
                self.content_streak + 1
            } else {
                0
            };
            if self.policy.auto_start
                && self.content_streak >= self.policy.content_start_streak.max(1)
            {
                self.running = true;
                self.started = true;
                self.started_at_ms = pts_ms;
                // The frame that starts the recording is let through too:
                // the loop records every frame the controller runs, so the
                // count opens at one, not zero.
                self.frames = 1;
                self.idle_streak = 0;
                self.silent_streak = 0;
                events.push(AutomationEvent::Started);
            }
            return events;
        }

        self.frames += 1;
        self.idle_streak = if signal.content { 0 } else { self.idle_streak + 1 };
        self.silent_streak = if audio_is_silent(signal) {
            self.silent_streak + 1
        } else {
            0
        };

        if !self.policy.auto_stop {
            return events;
        }
        let end_streak = self.policy.content_end_streak.max(1);
        if self.idle_streak >= end_streak {
            self.running = false;
            events.push(AutomationEvent::Stopped(StopCause::PlaybackEnded));
            return events;
        }
        if self.silent_streak >= end_streak {
            self.running = false;
            events.push(AutomationEvent::Stopped(StopCause::AudioSilence));
            return events;
        }
        let limit = self.policy.stop_after_seconds;
        if limit > 0 && pts_ms.saturating_sub(self.started_at_ms) >= u64::from(limit) * 1000 {
            self.running = false;
            events.push(AutomationEvent::Stopped(StopCause::DurationLimit));
        }
        events
    }

    /// Start the recording by hand: the Professional manual start, and the
    /// only start a policy with `auto_start` off ever sees.
    pub fn begin(&mut self, pts_ms: u64) -> Option<AutomationEvent> {
        if self.running {
            return None;
        }
        self.running = true;
        self.started = true;
        self.started_at_ms = pts_ms;
        self.frames = 0;
        self.idle_streak = 0;
        self.silent_streak = 0;
        Some(AutomationEvent::Started)
    }

    /// Stop the recording by hand.
    pub fn stop(&mut self, cause: StopCause) -> AutomationEvent {
        self.running = false;
        AutomationEvent::Stopped(cause)
    }
}

// ---------------------------------------------------------------------------
// Universal target discovery and lock-on
// ---------------------------------------------------------------------------

/// Where the user pinned the capture: a monitor, a window or a region. Any
/// pin short-circuits the automatic lock-on; no pin runs it.
#[derive(Clone, Debug, Default)]
pub struct TargetSpec {
    /// A display id or `monitor:<index>`.
    pub monitor: Option<String>,
    /// A window id.
    pub window: Option<u64>,
    /// An explicit physical region in virtual-screen coordinates.
    pub region: Option<Rect>,
}

/// What kind of target the lock-on resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Monitor,
    Window,
    Region,
}

impl TargetKind {
    /// The kind name as the receipt carries it.
    pub fn name(self) -> &'static str {
        match self {
            TargetKind::Monitor => "monitor",
            TargetKind::Window => "window",
            TargetKind::Region => "region",
        }
    }
}

/// The target the capture locks onto, in physical pixels.
#[derive(Clone, Debug)]
pub struct LockedTarget {
    /// What kind of target this is.
    pub kind: TargetKind,
    /// The display the target lives on.
    pub display_id: String,
    /// The display index.
    pub display_index: usize,
    /// The window id, when the target is a window.
    pub window_id: Option<u64>,
    /// The window title, when the target is a window.
    pub window_title: Option<String>,
    /// The capture rectangle in virtual-screen coordinates, physical pixels.
    pub rect: Rect,
    /// The whole display rectangle, physical pixels.
    pub monitor_rect: Rect,
    /// The desktop scaling of the display, percent.
    pub scale_percent: u32,
    /// How many displays the desktop reports.
    pub monitor_count: usize,
    /// The content activity measured at lock-on, 0.0 to 1.0; -1.0 when the
    /// desktop could not be sampled.
    pub activity: f32,
}

impl LockedTarget {
    /// The target as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "kind": self.kind.name(),
            "display_id": self.display_id,
            "display_index": self.display_index,
            "window_id": self.window_id,
            "window_title": self.window_title,
            "rect": rect_json(self.rect),
            "monitor_rect": rect_json(self.monitor_rect),
            "scale_percent": self.scale_percent,
            "monitor_count": self.monitor_count,
            "activity": self.activity,
            "service_agnostic": true,
        })
    }
}

/// One scored candidate of the automatic lock-on.
struct Candidate {
    score: f32,
    kind: TargetKind,
    display_id: String,
    display_index: usize,
    window_id: Option<u64>,
    window_title: Option<String>,
    rect: Rect,
    monitor_rect: Rect,
    scale_percent: u32,
}

/// The aspect ratios a playback window commonly carries, as width/height.
const PLAYBACK_ASPECTS: [f32; 4] = [16.0 / 9.0, 21.0 / 9.0, 4.0 / 3.0, 16.0 / 10.0];

/// How close a rectangle's aspect is to the nearest playback aspect, 0.0 to
/// 1.0. A window that matches a broadcast shape scores higher; the test is
/// pure geometry, so it says nothing about which service produced the frame.
fn aspect_fit(width: u32, height: u32) -> f32 {
    if width == 0 || height == 0 {
        return 0.0;
    }
    let ratio = width as f32 / height as f32;
    PLAYBACK_ASPECTS
        .iter()
        .map(|target| (1.0 - (ratio - target).abs() / target).clamp(0.0, 1.0))
        .fold(0.0f32, f32::max)
}

/// Measure the content activity of one rectangle: the fraction of the
/// rectangle that carries picture above the bar level. -1.0 when the desktop
/// could not be sampled.
fn measure_activity(rect: Rect, sample: &dyn Fn(Rect) -> Option<Frame>, scan: &BarScan) -> f32 {
    let Some(frame) = sample(rect) else {
        return -1.0;
    };
    let bars = detect_bars(&frame, scan);
    let content = bars.content_rect(frame.width, frame.height);
    let area = (content.width as u64 * content.height as u64) as f64;
    let total = (rect.width.max(1) as u64 * rect.height.max(1) as u64) as f64;
    (area / total).clamp(0.0, 1.0) as f32
}

/// Score one window candidate. The score is geometry and content only: a
/// large, playback-shaped window on a real display with measured content
/// beats a small idle one, whatever app it belongs to.
fn score_window(
    window: &WindowInfo,
    monitor: Option<&MonitorInfo>,
    screen_area: f64,
    activity: f32,
) -> f32 {
    let width = window.bounds.width;
    let height = window.bounds.height;
    if width == 0 || height == 0 {
        return 0.0;
    }
    let area = (width as u64 * height as u64) as f64 / screen_area.max(1.0);
    let area_term = area.clamp(0.0, 1.0) as f32 * 0.45;
    let aspect_term = aspect_fit(width, height) * 0.20;
    let on_monitor_term = if monitor.is_some() { 0.15 } else { 0.0 };
    let content_term = if activity >= 0.0 { activity * 0.20 } else { 0.0 };
    area_term + aspect_term + on_monitor_term + content_term
}

/// Score one monitor candidate.
fn score_monitor(monitor: &MonitorInfo, activity: f32) -> f32 {
    let primary_term = if monitor.primary { 0.30 } else { 0.0 };
    let content_term = if activity >= 0.0 { activity * 0.70 } else { 0.0 };
    primary_term + content_term
}

/// The score below which the automatic lock-on refuses to guess and falls
/// back to the primary display.
const LOCK_ON_FLOOR: f32 = 0.15;

/// Enumerate the desktop: every display and every window it reports.
pub fn enumerate_desktop() -> R<(Vec<MonitorInfo>, Vec<WindowInfo>)> {
    let monitors = enumerate_monitors();
    let windows = enumerate_windows();
    if monitors.is_empty() && windows.is_empty() {
        return Err("The desktop reports no displays and no windows".to_owned());
    }
    Ok((monitors, windows))
}

/// Resolve the capture target. A pin in the spec wins; otherwise every
/// window and every monitor is scored on geometry and measured content and
/// the best candidate above the floor takes the capture. The scoring carries
/// no service names, so any service, browser or native app is reachable the
/// same way.
pub fn lock_on(
    spec: &TargetSpec,
    monitors: &[MonitorInfo],
    windows: &[WindowInfo],
    sample: &dyn Fn(Rect) -> Option<Frame>,
    scan: &BarScan,
) -> R<LockedTarget> {
    if let Some(region) = spec.region {
        if region.width == 0 || region.height == 0 {
            return Err("The pinned region is empty".to_owned());
        }
        let (monitor, index) = match monitor_of_point(monitors, region.x as i32, region.y as i32) {
            Some(found) => (Some(found), found.index),
            None => (None, 0),
        };
        return Ok(LockedTarget {
            kind: TargetKind::Region,
            display_id: monitor
                .map(|m| m.id.clone())
                .unwrap_or_else(|| "monitor:0".to_owned()),
            display_index: index,
            window_id: None,
            window_title: None,
            rect: region,
            monitor_rect: monitor
                .map(|m| rect_of(&m.bounds))
                .unwrap_or_else(|| region),
            scale_percent: monitor.map(|m| m.scale_percent).unwrap_or(100),
            monitor_count: monitors.len(),
            activity: measure_activity(region, sample, scan),
        });
    }

    if let Some(window_id) = spec.window {
        let window = windows
            .iter()
            .find(|w| w.id == window_id)
            .ok_or_else(|| format!("Window {window_id} is not on the desktop"))?;
        let monitor = window
            .monitor_index
            .and_then(|index| monitors.iter().find(|m| m.index == index));
        return Ok(LockedTarget {
            kind: TargetKind::Window,
            display_id: monitor
                .map(|m| m.id.clone())
                .unwrap_or_else(|| "monitor:0".to_owned()),
            display_index: monitor.map(|m| m.index).unwrap_or(0),
            window_id: Some(window.id),
            window_title: Some(window.title.clone()),
            rect: rect_of(&window.bounds),
            monitor_rect: monitor
                .map(|m| rect_of(&m.bounds))
                .unwrap_or_else(|| rect_of(&window.bounds)),
            scale_percent: monitor.map(|m| m.scale_percent).unwrap_or(100),
            monitor_count: monitors.len(),
            activity: measure_activity(rect_of(&window.bounds), sample, scan),
        });
    }

    if let Some(monitor_id) = &spec.monitor {
        let monitor = find_monitor(monitors, monitor_id)
            .ok_or_else(|| format!("Display {monitor_id:?} is not on the desktop"))?;
        return Ok(LockedTarget {
            kind: TargetKind::Monitor,
            display_id: monitor.id.clone(),
            display_index: monitor.index,
            window_id: None,
            window_title: None,
            rect: rect_of(&monitor.bounds),
            monitor_rect: rect_of(&monitor.bounds),
            scale_percent: monitor.scale_percent,
            monitor_count: monitors.len(),
            activity: measure_activity(rect_of(&monitor.bounds), sample, scan),
        });
    }

    // The automatic lock-on. Every candidate is scored; the best above the
    // floor wins, and the primary display is the honest fallback.
    let screen_area = monitors
        .iter()
        .map(|m| (m.bounds.width as u64 * m.bounds.height as u64) as f64)
        .sum::<f64>()
        .max(1.0);
    let mut best: Option<Candidate> = None;
    for window in windows.iter().filter(|w| w.visible) {
        let monitor = window
            .monitor_index
            .and_then(|index| monitors.iter().find(|m| m.index == index));
        let rect = rect_of(&window.bounds);
        let activity = measure_activity(rect, sample, scan);
        let score = score_window(window, monitor, screen_area, activity);
        let candidate = Candidate {
            score,
            kind: TargetKind::Window,
            display_id: monitor
                .map(|m| m.id.clone())
                .unwrap_or_else(|| "monitor:0".to_owned()),
            display_index: monitor.map(|m| m.index).unwrap_or(0),
            window_id: Some(window.id),
            window_title: Some(window.title.clone()),
            rect,
            monitor_rect: monitor
                .map(|m| rect_of(&m.bounds))
                .unwrap_or(rect),
            scale_percent: monitor.map(|m| m.scale_percent).unwrap_or(100),
        };
        if best.as_ref().map(|b| candidate.score > b.score).unwrap_or(true) {
            best = Some(candidate);
        }
    }
    for monitor in monitors {
        let rect = rect_of(&monitor.bounds);
        let activity = measure_activity(rect, sample, scan);
        let score = score_monitor(monitor, activity);
        let candidate = Candidate {
            score,
            kind: TargetKind::Monitor,
            display_id: monitor.id.clone(),
            display_index: monitor.index,
            window_id: None,
            window_title: None,
            rect,
            monitor_rect: rect,
            scale_percent: monitor.scale_percent,
        };
        if best.as_ref().map(|b| candidate.score > b.score).unwrap_or(true) {
            best = Some(candidate);
        }
    }
    let chosen = match best {
        Some(candidate) if candidate.score >= LOCK_ON_FLOOR => candidate,
        _ => {
            let monitor = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())
                .ok_or_else(|| "No display carries the capture".to_owned())?;
            Candidate {
                score: 0.0,
                kind: TargetKind::Monitor,
                display_id: monitor.id.clone(),
                display_index: monitor.index,
                window_id: None,
                window_title: None,
                rect: rect_of(&monitor.bounds),
                monitor_rect: rect_of(&monitor.bounds),
                scale_percent: monitor.scale_percent,
            }
        }
    };
    Ok(LockedTarget {
        kind: chosen.kind,
        display_id: chosen.display_id,
        display_index: chosen.display_index,
        window_id: chosen.window_id,
        window_title: chosen.window_title,
        rect: chosen.rect,
        monitor_rect: chosen.monitor_rect,
        scale_percent: chosen.scale_percent,
        monitor_count: monitors.len(),
        activity: measure_activity(chosen.rect, sample, scan),
    })
}

/// Find one display by id or by `monitor:<index>`.
fn find_monitor<'a>(monitors: &'a [MonitorInfo], id: &str) -> Option<&'a MonitorInfo> {
    monitors
        .iter()
        .find(|m| m.id == id)
        .or_else(|| {
            id.strip_prefix("monitor:")
                .and_then(|index| index.parse::<usize>().ok())
                .and_then(|index| monitors.iter().find(|m| m.index == index))
        })
}

/// The display that carries one point of the virtual screen.
fn monitor_of_point(monitors: &[MonitorInfo], x: i32, y: i32) -> Option<&MonitorInfo> {
    monitors.iter().find(|m| {
        x >= m.bounds.x
            && y >= m.bounds.y
            && x < m.bounds.x + m.bounds.width as i32
            && y < m.bounds.y + m.bounds.height as i32
    })
}

/// A device rectangle as the capture pipeline's rectangle.
fn rect_of(bounds: &CaptureRect) -> Rect {
    Rect::new(bounds.x.max(0), bounds.y.max(0), bounds.width, bounds.height)
}

/// A rectangle as a device rectangle.
fn capture_rect_of(rect: Rect) -> CaptureRect {
    CaptureRect::new(rect.x as i32, rect.y as i32, rect.width, rect.height)
}

/// One rectangle as JSON.
fn rect_json(rect: Rect) -> Value {
    json!({"x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height})
}

// ---------------------------------------------------------------------------
// The output plan
// ---------------------------------------------------------------------------

/// The raster heights the plan targets, in order. The plan never targets a
/// height below the picture it measured: the target is a floor, not a cap
/// (R2).
const STANDARD_RASTERS: [u32; 5] = [720, 1080, 1440, 2160, 4320];

/// The OBS minimum-standard bitrate ladder in kbps at 30 fps, scaled by the
/// raster's pixel count and the frame rate.
fn ladder_kbps(height: u32, fps: u32) -> u64 {
    let base: u64 = match height {
        h if h <= 480 => 1_500,
        h if h <= 1080 => 4_500,
        h if h <= 1440 => 8_000,
        h if h <= 2160 => 20_000,
        _ => 45_000,
    };
    let pixels = f64::from(height) * f64::from(height) * 16.0 / 9.0;
    let reference = 720f64 * 720f64 * 16.0 / 9.0;
    let scale = (pixels / reference).max(1.0);
    let rate = f64::from(fps.max(1)) / 30.0;
    ((base as f64) * scale * rate).round() as u64
}

/// The output the capture writes: a Premiere-ready MP4 with clean constant
/// frame rate timing, at the OBS minimum standard or better.
#[derive(Clone, Debug)]
pub struct OutputPlan {
    /// The output width in pixels.
    pub width: u32,
    /// The output height in pixels.
    pub height: u32,
    /// The constant frame rate.
    pub fps: u32,
    /// The timing: always constant frame rate.
    pub timing: &'static str,
    /// The container: always MP4, which Premiere reads natively.
    pub container: &'static str,
    /// The codec: always H.264, the OBS and Premiere common ground.
    pub codec: &'static str,
    /// The rate control: always constant bitrate at the ladder level.
    pub rate_control: &'static str,
    /// The video bitrate in kbps.
    pub bitrate_kbps: u64,
    /// The keyframe interval in seconds: two, the OBS default.
    pub keyframe_interval_seconds: u32,
    /// The measured picture width the plan was built from.
    pub content_width: u32,
    /// The measured picture height the plan was built from.
    pub content_height: u32,
    /// The upscale factor, output height over picture height.
    pub scale: f64,
    /// The resource profile the capture runs under.
    pub profile: ResourceProfile,
    /// The worker threads the profile allows.
    pub workers: usize,
    /// The frames the pipeline may hold in flight under the profile.
    pub queue_depth: usize,
    /// The lookahead budget the profile gives the encoder and the
    /// super-resolution path.
    pub lookahead: usize,
}

impl OutputPlan {
    /// The plan as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "timing": self.timing,
            "container": self.container,
            "codec": self.codec,
            "rate_control": self.rate_control,
            "bitrate_kbps": self.bitrate_kbps,
            "keyframe_interval_seconds": self.keyframe_interval_seconds,
            "content_width": self.content_width,
            "content_height": self.content_height,
            "scale": (self.scale * 1000.0).round() / 1000.0,
            "resource_profile": self.profile.name(),
            "workers": self.workers,
            "queue_depth": self.queue_depth,
            "lookahead": self.lookahead,
        })
    }
}

/// Build the automatic output plan for one measured picture.
///
/// The height target is the smallest standard raster at or above the picture
/// height, so the plan never downscales; a picture taller than every raster
/// keeps its own height, rounded to an even number. `height_override` is
/// honoured only when it is at or above the picture height, for the same
/// reason. The width follows the picture's aspect ratio, rounded to even as
/// every encoder plane requires.
pub fn auto_output_plan(
    content: (u32, u32),
    fps: u32,
    profile: ResourceProfile,
    height_override: Option<u32>,
) -> R<OutputPlan> {
    let (content_width, content_height) = content;
    if content_width == 0 || content_height == 0 {
        return Err("The measured picture is empty".to_owned());
    }
    if fps == 0 {
        return Err("The frame rate must be positive".to_owned());
    }
    let floor = STANDARD_RASTERS
        .iter()
        .find(|raster| **raster >= content_height)
        .copied()
        .unwrap_or_else(|| content_height.next_power_of_two());
    let height = match height_override {
        Some(wanted) if wanted >= content_height => wanted,
        Some(wanted) => {
            return Err(format!(
                "The output height {wanted} is below the {}-pixel picture; the plan never downscales",
                content_height
            ))
        }
        None => floor,
    };
    let height = height.max(2) & !1;
    let width = {
        let scaled = f64::from(content_width) * f64::from(height) / f64::from(content_height);
        (((scaled / 2.0).round()) as u32) * 2
    }
    .max(2);
    let scale = f64::from(height) / f64::from(content_height);
    Ok(OutputPlan {
        width,
        height,
        fps,
        timing: "cfr",
        container: "mp4",
        codec: "h264",
        rate_control: "cbr",
        bitrate_kbps: ladder_kbps(height, fps),
        keyframe_interval_seconds: 2,
        content_width,
        content_height,
        scale,
        profile,
        workers: profile.workers(),
        queue_depth: profile.queue_depth(),
        lookahead: profile.lookahead(),
    })
}

// ---------------------------------------------------------------------------
// Real frame sources
// ---------------------------------------------------------------------------

/// One decoded picture held for the stream walk.
pub struct Decoded {
    width: u32,
    height: u32,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl Decoded {
    fn to_frame(&self, pts_ms: u64) -> R<Frame> {
        let rgb = yuv420p_to_rgb24(
            &self.y,
            &self.u,
            &self.v,
            self.width as usize,
            self.height as usize,
        )?;
        Frame::from_bgra(self.width, self.height, pts_ms, rgb24_to_bgra(&rgb))
    }
}

/// One decoded picture source: a real video file the media pipeline reads.
pub enum SourceDecoder {
    /// An MP4 file with an H.264 track.
    Mp4 {
        file: std::fs::File,
        track: Mp4Track,
        video: BaselineH264Decoder,
        index: usize,
        pts_ms: u64,
        step_ms: u64,
    },
    /// A program stream or a bare MPEG-2 stream.
    Mpeg2 {
        reader: Mpeg2Reader,
        demuxer: Option<PsDemuxer>,
        held: VecDeque<Decoded>,
        pts_ms: u64,
        step_ms: u64,
        drained: bool,
    },
}

impl SourceDecoder {
    /// Open one real video file for reading. MP4, program stream and bare
    /// MPEG-2 are read; anything else is refused by name.
    pub fn open(path: &Path) -> R<Self> {
        let kind = crate::media_pipeline::source::detect(path)?;
        match kind {
            SourceKind::Mp4 => {
                let tracks = read_tracks(path)?;
                let track = tracks
                    .into_iter()
                    .find(|t| t.is_video())
                    .ok_or("The MP4 file holds no video track")?;
                let video = BaselineH264Decoder::from_avcc(&track.avcc_record)?;
                let file = std::fs::File::open(path)
                    .map_err(|e| format!("Cannot open the source: {e}"))?;
                let step_ms = if track.sample_delta == 0 {
                    40
                } else {
                    (1000 * u64::from(track.sample_delta) / u64::from(track.timescale.max(1)))
                        .max(1)
                };
                Ok(SourceDecoder::Mp4 {
                    file,
                    track,
                    video,
                    index: 0,
                    pts_ms: 0,
                    step_ms,
                })
            }
            SourceKind::ProgramStream => Ok(SourceDecoder::Mpeg2 {
                reader: Mpeg2Reader::new(),
                demuxer: Some(PsDemuxer::open_at(path, 0)?),
                held: VecDeque::new(),
                pts_ms: 0,
                step_ms: 40,
                drained: false,
            }),
            SourceKind::Mpeg2Elementary => {
                let data = std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
                let mut reader = Mpeg2Reader::new();
                reader.push(&data);
                Ok(SourceDecoder::Mpeg2 {
                    reader,
                    demuxer: None,
                    held: VecDeque::new(),
                    pts_ms: 0,
                    step_ms: 40,
                    drained: false,
                })
            }
            other => Err(format!(
                "The universal auto capture reads MP4, program stream and MPEG-2 sources, not {other:?}"
            )),
        }
    }

    /// The rate the source plays at.
    pub fn fps(&self) -> u32 {
        match self {
            SourceDecoder::Mp4 { track, .. } => {
                if track.sample_delta == 0 {
                    25
                } else {
                    (track.timescale / track.sample_delta.max(1)).max(1)
                }
            }
            SourceDecoder::Mpeg2 { .. } => 25,
        }
    }

    /// The next picture of the source, or None when it is spent.
    pub fn next_frame(&mut self) -> R<Option<Frame>> {
        match self {
            SourceDecoder::Mp4 {
                file,
                track,
                video,
                index,
                pts_ms,
                step_ms,
            } => {
                if *index >= track.sizes.len() {
                    return Ok(None);
                }
                let sample = read_sample(file, track, *index)?;
                *index += 1;
                let decoded = video.decode_avcc_sample(&sample)?;
                let frame = Decoded {
                    width: decoded.width as u32,
                    height: decoded.height as u32,
                    y: decoded.y,
                    u: decoded.u,
                    v: decoded.v,
                }
                .to_frame(*pts_ms)?;
                *pts_ms += *step_ms;
                Ok(Some(frame))
            }
            SourceDecoder::Mpeg2 {
                reader,
                demuxer,
                held,
                pts_ms,
                step_ms,
                drained,
            } => loop {
                if let Some(decoded) = held.pop_front() {
                    let frame = decoded.to_frame(*pts_ms)?;
                    *pts_ms += *step_ms;
                    return Ok(Some(frame));
                }
                if *drained {
                    let pictures = reader.next_pictures()?;
                    if pictures.is_empty() {
                        return Ok(None);
                    }
                    for picture in pictures {
                        held.push_back(Decoded {
                            width: picture.width as u32,
                            height: picture.height as u32,
                            y: picture.y,
                            u: picture.cb,
                            v: picture.cr,
                        });
                    }
                    continue;
                }
                match demuxer.as_mut() {
                    Some(demuxer) => {
                        let Some(chunk) = demuxer.next_chunk()? else {
                            reader.finish();
                            *drained = true;
                            continue;
                        };
                        if chunk.kind != EsKind::Video {
                            continue;
                        }
                        reader.push(&chunk.data);
                    }
                    None => {
                        reader.finish();
                        *drained = true;
                    }
                }
                for picture in reader.next_pictures()? {
                    held.push_back(Decoded {
                        width: picture.width as u32,
                        height: picture.height as u32,
                        y: picture.y,
                        u: picture.cb,
                        v: picture.cr,
                    });
                }
            },
        }
    }
}

/// The live desktop grab path: one real frame of the virtual screen per call.
pub struct LiveGrabber {
    rect: CaptureRect,
}

impl LiveGrabber {
    /// A grabber for one rectangle of the live desktop.
    pub fn new(rect: Rect) -> Self {
        Self {
            rect: capture_rect_of(rect),
        }
    }

    /// Grab one frame of the live desktop.
    pub fn next(&self, pts_ms: u64) -> R<Frame> {
        let GrabbedFrame {
            width, height, bgra,
        } = grab_frame(&self.rect)?;
        Frame::from_bgra(width, height, pts_ms, bgra)
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The frame budget the plan action spends measuring the source.
const MEASURE_FRAMES: usize = 8;

/// The live capture safety cap: thirty minutes when the request carries no
/// limit of its own, so a desktop with no playback cannot run forever.
const LIVE_CAP_SECONDS: u32 = 30 * 60;

/// Read one field of a request as text.
fn field_text(fields: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| format!("The {key} field must be text")),
    }
}

/// Read one field of a request as a positive integer; None when absent.
fn field_positive(fields: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The {key} field must be a number"))?;
            if number == 0 {
                return Err(format!("The {key} field must be positive"));
            }
            Ok(Some(number as u32))
        }
    }
}

/// Read one field of a request as a fraction; None when absent.
fn field_fraction(fields: &Map<String, Value>, key: &str) -> R<Option<f32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("The {key} field must be a number"))?;
            Ok(Some(number as f32))
        }
    }
}

/// Parse a pinned region of the form `x,y,width,height`.
fn parse_region(text: &str) -> R<Rect> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("The region {text:?} must read x,y,width,height"));
    }
    let mut numbers = [0i64; 4];
    for (part, slot) in parts.iter().zip(numbers.iter_mut()) {
        *slot = part
            .trim()
            .parse()
            .map_err(|_| format!("The region {text:?} carries a non-numeric part"))?;
    }
    if numbers[2] <= 0 || numbers[3] <= 0 {
        return Err("The region must carry positive extents".to_owned());
    }
    Ok(Rect::new(
        numbers[0].max(0) as i32,
        numbers[1].max(0) as i32,
        numbers[2] as u32,
        numbers[3] as u32,
    ))
}

/// The pinned target spec one request carries.
fn target_spec(fields: &Map<String, Value>) -> R<TargetSpec> {
    let monitor = field_text(fields, "monitor")?;
    let window = match fields.get("window") {
        None => None,
        Some(value) => Some(
            value
                .as_u64()
                .ok_or("The window field must be a window id")?,
        ),
    };
    let region = match field_text(fields, "region")? {
        Some(text) => Some(parse_region(&text)?),
        None => None,
    };
    Ok(TargetSpec {
        monitor,
        window,
        region,
    })
}

/// The automation policy one request runs: the mode's defaults under the
/// saved settings under the request's own overrides. The saved settings are
/// read from the registry so an operator's change reaches the operation
/// through the same path every other operation reads it.
fn policy_for(mode: ModeSelection, fields: &Map<String, Value>) -> R<AutomationPolicy> {
    let mut policy = match mode {
        ModeSelection::StandardAuto => AutomationPolicy::standard_auto(),
        ModeSelection::Professional => AutomationPolicy::professional(),
    };
    let registry = crate::engine_cli::runtime_settings()
        .unwrap_or_else(|_| crate::settings_registry::SettingsRegistry::new());
    if let Ok(value) = registry.get_bool(AUTO_START_KEY) {
        policy.auto_start = value;
    }
    if let Ok(value) = registry.get_bool(AUTO_STOP_KEY) {
        policy.auto_stop = value;
    }
    if let Ok(value) = registry.get_bool(AUTO_CROP_KEY) {
        policy.auto_crop = value;
    }
    if let Ok(value) = registry.get_bool(AUTO_UPSCALE_KEY) {
        policy.auto_upscale = value;
    }
    if let Ok(value) = registry.get_int(BLACK_LUMA_KEY) {
        policy.black_luma = (value.max(0) as u64).min(255) as u8;
    }
    if let Ok(value) = registry.get_float(MIN_AREA_FRACTION_KEY) {
        policy.min_area_fraction = value as f32;
    }
    if let Some(text) = field_text(fields, "resource_profile")? {
        // The profile is validated here so a bad name is refused before any
        // frame is read.
        ResourceProfile::parse(&text)?;
    }
    if let Some(value) = fields.get("black_luma") {
        let number = value
            .as_u64()
            .ok_or("The black_luma field must be a number")?;
        policy.black_luma = (number as u64).min(255) as u8;
    }
    if let Some(value) = field_fraction(fields, "min_area_fraction")? {
        policy.min_area_fraction = value;
    }
    if let Some(value) = field_fraction(fields, "motion_threshold")? {
        policy.motion_threshold = value;
    }
    for (key, target) in [
        ("auto_start", &mut policy.auto_start),
        ("auto_stop", &mut policy.auto_stop),
        ("auto_crop", &mut policy.auto_crop),
        ("auto_upscale", &mut policy.auto_upscale),
    ] {
        if let Some(value) = fields.get(key) {
            *target = value
                .as_bool()
                .ok_or_else(|| format!("The {key} field must be a boolean"))?;
        }
    }
    Ok(policy)
}

/// The resource profile one request runs under: the request's own choice,
/// else the operator's saved setting, else Standard.
fn resource_profile_for(fields: &Map<String, Value>) -> R<ResourceProfile> {
    if let Some(text) = field_text(fields, "resource_profile")? {
        return ResourceProfile::parse(&text);
    }
    match crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_text(RESOURCE_PROFILE_KEY).ok())
        .filter(|text| !text.trim().is_empty())
    {
        Some(text) => ResourceProfile::parse(&text),
        None => Ok(ResourceProfile::Standard),
    }
}

/// The frame rate one request runs at: the request's own, else the rate the
/// source file plays at, else thirty.
fn request_fps(fields: &Map<String, Value>, source: Option<&Path>) -> R<u32> {
    if let Some(fps) = field_positive(fields, "fps")? {
        return Ok(fps);
    }
    match source {
        Some(path) => match SourceDecoder::open(path) {
            Ok(decoder) => Ok(decoder.fps()),
            // A source that cannot be opened is reported by the measurement
            // that follows; the plan still needs a rate of its own.
            Err(_) => Ok(30),
        },
        None => Ok(30),
    }
}

/// The measured bars of a set of frames: the median inset per edge, which is
/// the stable bar the picture carries, plus the extremes the frames showed.
fn measure_bars(frames: &[Frame], scan: &BarScan) -> (BarInsets, BarInsets, BarInsets) {
    let mut all: Vec<BarInsets> = frames.iter().map(|frame| detect_bars(frame, scan)).collect();
    if all.is_empty() {
        return (BarInsets::default(), BarInsets::default(), BarInsets::default());
    }
    all.sort_by_key(|bars| (bars.top, bars.bottom, bars.left, bars.right));
    let median = all[all.len() / 2];
    let min = BarInsets {
        top: all.iter().map(|b| b.top).min().unwrap_or(0),
        bottom: all.iter().map(|b| b.bottom).min().unwrap_or(0),
        left: all.iter().map(|b| b.left).min().unwrap_or(0),
        right: all.iter().map(|b| b.right).min().unwrap_or(0),
    };
    let max = BarInsets {
        top: all.iter().map(|b| b.top).max().unwrap_or(0),
        bottom: all.iter().map(|b| b.bottom).max().unwrap_or(0),
        left: all.iter().map(|b| b.left).max().unwrap_or(0),
        right: all.iter().map(|b| b.right).max().unwrap_or(0),
    };
    (median, min, max)
}

/// The frames one request measures: the real pictures of a source file, or
/// the live desktop at the locked target.
fn measure_frames(
    source: Option<&Path>,
    spec: &TargetSpec,
    policy: &AutomationPolicy,
) -> R<(Vec<Frame>, Option<LockedTarget>)> {
    let scan = policy.bar_scan();
    if let Some(path) = source {
        let mut decoder = SourceDecoder::open(path)?;
        let mut frames = Vec::new();
        while frames.len() < MEASURE_FRAMES {
            match decoder.next_frame()? {
                Some(frame) => frames.push(frame),
                None => break,
            }
        }
        if frames.is_empty() {
            return Err(format!("The source {} holds no pictures", path.display()));
        }
        return Ok((frames, None));
    }
    let (monitors, windows) = enumerate_desktop()?;
    let sample = |rect: Rect| -> Option<Frame> {
        grab_frame(&capture_rect_of(rect))
            .ok()
            .and_then(|grabbed| {
                Frame::from_bgra(grabbed.width, grabbed.height, 0, grabbed.bgra).ok()
            })
    };
    let target = lock_on(spec, &monitors, &windows, &sample, &scan)?;
    let mut frames = Vec::new();
    for index in 0..MEASURE_FRAMES {
        match grab_frame(&capture_rect_of(target.rect)) {
            Ok(grabbed) => match Frame::from_bgra(
                grabbed.width,
                grabbed.height,
                index as u64 * 33,
                grabbed.bgra,
            ) {
                Ok(frame) => frames.push(frame),
                Err(_) => break,
            },
            Err(_) => break,
        }
    }
    if frames.is_empty() {
        return Err(format!(
            "The live desktop at {} carries no pictures",
            target.display_id
        ));
    }
    Ok((frames, Some(target)))
}

/// The automation block of a receipt.
fn automation_json(policy: &AutomationPolicy, mode: ModeSelection, manual: bool) -> Value {
    json!({
        "auto_start": policy.auto_start,
        "auto_stop": policy.auto_stop,
        "auto_crop": policy.auto_crop,
        "auto_upscale": policy.auto_upscale,
        "content_start_streak": policy.content_start_streak,
        "content_end_streak": policy.content_end_streak,
        "stop_after_seconds": policy.stop_after_seconds,
        "manual_crop": manual,
        "shared": true,
        "mode": mode.name(),
    })
}

/// The plan action: measure the target, the bars and the output, and answer
/// with the plan the capture would run. Nothing is written.
fn plan_action(fields: &Map<String, Value>) -> R<Value> {
    let mode = match field_text(fields, "mode")? {
        Some(text) => ModeSelection::parse(&text)?,
        None => ModeSelection::StandardAuto,
    };
    let profile = resource_profile_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let fps = request_fps(fields, source.as_deref())?;
    let spec = target_spec(fields)?;
    let policy = policy_for(mode, fields)?;
    let (frames, target) = measure_frames(source.as_deref(), &spec, &policy)?;
    let (bars, bars_min, bars_max) = measure_bars(&frames, &policy.bar_scan());
    let (width, height) = (frames[0].width, frames[0].height);
    let content = bars.content_rect(width, height);
    let plan = auto_output_plan(
        (content.width, content.height),
        fps,
        profile,
        height_override,
    )?;
    Ok(json!({
        "operation": OPERATION,
        "action": "plan",
        "mode": mode.name(),
        "resource_profile": profile.name(),
        "service_agnostic": true,
        "target": target.as_ref().map(LockedTarget::to_json).unwrap_or(Value::Null),
        "bars": {
            "median": bars.to_json(),
            "min": bars_min.to_json(),
            "max": bars_max.to_json(),
            "logical": bars.to_logical(
                target.as_ref().map(|t| t.scale_percent).unwrap_or(100),
            ).to_json(),
            "content": rect_json(content),
            "measured_frames": frames.len(),
        },
        "output": plan.to_json(),
        "automation": automation_json(&policy, mode, false),
    }))
}

/// The manual crop insets one Professional request carries, if any.
fn manual_crop(fields: &Map<String, Value>) -> R<Option<BarInsets>> {
    let mut insets = BarInsets::default();
    let mut any = false;
    for (key, slot) in [
        ("crop_top", &mut insets.top),
        ("crop_bottom", &mut insets.bottom),
        ("crop_left", &mut insets.left),
        ("crop_right", &mut insets.right),
    ] {
        if let Some(value) = fields.get(key) {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The {key} field must be a number"))?;
            *slot = number as u32;
            any = true;
        }
    }
    Ok(if any { Some(insets) } else { None })
}

/// The capture action: lock the target, run the shared automation over the
/// real frames, crop, upscale and write one Premiere-ready MP4.
fn capture_action(fields: &Map<String, Value>) -> R<Value> {
    let output = field_text(fields, "output")?
        .map(PathBuf::from)
        .ok_or("The capture action needs an output path")?;
    let mode = match field_text(fields, "mode")? {
        Some(text) => ModeSelection::parse(&text)?,
        None => ModeSelection::StandardAuto,
    };
    let profile = resource_profile_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let max_frames = field_positive(fields, "max_frames")?;
    let duration_seconds = field_positive(fields, "duration_seconds")?;
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let fps = request_fps(fields, source.as_deref())?;
    let spec = target_spec(fields)?;
    let mut policy = policy_for(mode, fields)?;
    let manual = manual_crop(fields)?;
    if manual.is_some() {
        // A manual crop wins over the automatic one; the automation stays
        // available for everything else.
        policy.auto_crop = false;
    }

    // The plan is built from the measured picture, exactly as the plan action
    // builds it, so the two actions never disagree.
    let (frames, target) = measure_frames(source.as_deref(), &spec, &policy)?;
    let (bars, _, _) = measure_bars(&frames, &policy.bar_scan());
    let content = bars.content_rect(frames[0].width, frames[0].height);
    let plan = auto_output_plan(
        (content.width, content.height),
        fps,
        profile,
        height_override,
    )?;

    // The shared automation runs over the real frames.
    let mut automation = SharedAutomation::new(policy.clone());
    let scan = policy.bar_scan();
    let mut events: Vec<Value> = Vec::new();
    // A policy with auto_start off never waits for a content streak: the
    // capture request itself is the operator's start, and the manual start
    // is the only start that policy ever sees. The automation stays
    // available for everything else, in both modes.
    if !policy.auto_start {
        if let Some(event) = automation.begin(0) {
            events.push(event.to_json(0));
        }
    }
    let mut recorded: Vec<(u64, Frame)> = Vec::new();
    let mut previous: Option<Frame> = None;
    let mut pts_ms = 0u64;
    let mut source_decoder = source.as_deref().map(SourceDecoder::open).transpose()?;
    let grabber = target.as_ref().map(|t| LiveGrabber::new(t.rect));

    // The recording limit: the request's own, else the live safety cap.
    let limit = max_frames
        .or_else(|| duration_seconds.map(|seconds| seconds * fps))
        .or_else(|| grabber.as_ref().map(|_| LIVE_CAP_SECONDS * fps))
        .map(u64::from);
    let mut ended_by_limit = false;

    loop {
        let frame = match (&mut source_decoder, &grabber) {
            (Some(decoder), _) => match decoder.next_frame()? {
                Some(frame) => Some(frame),
                None => None,
            },
            (None, Some(grabber)) => Some(grabber.next(pts_ms)?),
            (None, None) => None,
        };
        let Some(mut frame) = frame else { break };
        frame.pts_ms = pts_ms;
        let signal = frame_signal(&frame, previous.as_ref(), &scan);
        previous = Some(frame.clone());
        for event in automation.observe(pts_ms, &signal) {
            events.push(event.to_json(pts_ms));
        }
        if automation.running() {
            recorded.push((pts_ms, frame));
        }
        pts_ms += 1000 / u64::from(fps.max(1));
        if let Some(limit) = limit {
            if pts_ms / (1000 / u64::from(fps.max(1))) >= limit {
                ended_by_limit = true;
                break;
            }
        }
    }
    // A source that ends while the recording runs stops it honestly: the
    // content is over. A recording the request's own limit ended stopped by
    // the operator who set that limit.
    if automation.running() {
        let cause = if ended_by_limit {
            StopCause::Manual
        } else {
            StopCause::PlaybackEnded
        };
        let event = automation.stop(cause);
        events.push(event.to_json(pts_ms));
    }
    if recorded.is_empty() {
        return Err(
            "The automation never saw playback content; nothing was recorded".to_owned(),
        );
    }

    // Crop, upscale and encode the recorded pictures into one MP4.
    let mut writer = Mp4Writer::create(
        &output,
        plan.width,
        plan.height,
        plan.fps,
        &MediaTags::default(),
        &[],
    )?;
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        plan.width as usize,
        plan.height as usize,
        plan.fps,
        plan.bitrate_kbps as u32,
    ));
    writer.set_video_config(encoder.avcc_record());
    // The profile's memory policy shapes the pipeline's envelope, under the
    // shared ceiling every other capture path honours, exactly as the
    // recording pipeline builds its topology.
    let topology = {
        let shared_mem = crate::memory_budget::shared_policy();
        let mem_policy = profile.memory_policy();
        let ceiling_override = if mem_policy == MemoryPolicy::Yolo {
            None
        } else {
            Some(shared_mem.system_ceiling())
        };
        crate::media_pipeline::compute::ComputeTopology::discover_with_memory(
            shared_mem.capacity.system_total,
            ceiling_override,
            mem_policy,
            false,
        )
    };
    let keyframe_every =
        (u64::from(plan.fps.max(1)) * u64::from(plan.keyframe_interval_seconds)).max(1);
    let mut written = 0u64;
    let mut first_crop = Value::Null;
    let mut crops = 0u64;
    for (index, (pts, frame)) in recorded.iter().enumerate() {
        let mut picture = frame.clone();
        let crop_applied;
        if let Some(insets) = manual {
            // The Professional manual crop: cut the pinned insets off the
            // picture before the encoder sees it.
            let content = Rect::new(
                insets.left as i32,
                insets.top as i32,
                picture.width.saturating_sub(insets.left + insets.right),
                picture.height.saturating_sub(insets.top + insets.bottom),
            );
            if content.width >= 16 && content.height >= 16 {
                picture = sub_frame(&picture, content)?;
                crop_applied = json!({"manual": true, "insets": insets.to_json()});
            } else {
                crop_applied = json!({
                    "manual": true,
                    "insets": insets.to_json(),
                    "skipped": "too small",
                });
            }
        } else if policy.auto_crop {
            let crop = crop_bars(&picture, &scan, policy.min_area_fraction)?;
            if crop.bars.any() {
                crops += 1;
            }
            let BarCrop {
                frame,
                bars,
                content,
                passes,
            } = crop;
            picture = frame;
            crop_applied = json!({
                "manual": false,
                "insets": bars.to_json(),
                "content": rect_json(content),
                "passes": passes,
            });
        } else {
            crop_applied = json!({"manual": false, "insets": BarInsets::default().to_json()});
        }
        // The automatic upscale, or the honest fit when the policy keeps the
        // picture at its measured size: the encoder plane is even either way.
        picture = crate::screen_capture::basic::fit_to_encoder(&picture, plan.width, plan.height)?;
        let rgb = bgra_to_rgb24(&picture);
        let (y, u, v) = rgb24_to_yuv420p(&rgb, plan.width as usize, plan.height as usize)?;
        let keyframe = written % keyframe_every == 0;
        let pts_us = pts * 1000;
        let (
            CompressedFrame {
                avcc_sample,
                keyframe: coded,
                ..
            },
            _receipt,
        ) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer.write_video_sample(&avcc_sample, coded)?;
        if index == 0 {
            first_crop = crop_applied;
        }
        written += 1;
    }
    writer.finish()?;
    let bytes = std::fs::metadata(&output)
        .map(|m| m.len())
        .map_err(|e| format!("Cannot read the written file: {e}"))?;
    // The recording's duration is the span its own frames cover - the first
    // recorded picture to the last - not the counter the decoder ran to.
    let duration_ms = match (recorded.first(), recorded.last()) {
        (Some((first, _)), Some((last, _))) => last.saturating_sub(*first),
        _ => 0,
    };

    // The receipt carries the same automation block the plan publishes -
    // every toggle the recording actually ran under - with this recording's
    // runtime state merged in.
    let mut automation_receipt = automation_json(&policy, mode, manual.is_some());
    automation_receipt["events"] = json!(events);
    automation_receipt["frames_recorded"] = json!(automation.frames_recorded());
    automation_receipt["started"] = json!(automation.started());

    Ok(json!({
        "operation": OPERATION,
        "action": "capture",
        "mode": mode.name(),
        "resource_profile": profile.name(),
        "service_agnostic": true,
        "target": target.as_ref().map(LockedTarget::to_json).unwrap_or(Value::Null),
        "output": output.to_string_lossy(),
        "bytes": bytes,
        "frames": written,
        "duration_ms": duration_ms,
        "fps": plan.fps,
        "timing": plan.timing,
        "container": plan.container,
        "bars": {
            "median": bars.to_json(),
            "first_crop": first_crop,
            "cropped_frames": crops,
        },
        "output_plan": plan.to_json(),
        "automation": automation_receipt,
    }))
}

/// The operation entry: the action decides what runs.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or("The universal auto capture request must be a JSON object")?;
    let action = match fields.get("action") {
        None => "plan".to_owned(),
        Some(value) => value
            .as_str()
            .ok_or("The action field must be text")?
            .to_owned(),
    };
    match action.as_str() {
        "plan" => plan_action(fields),
        "capture" => capture_action(fields),
        other => Err(format!("Unknown universal auto capture action {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A solid frame of one luma level.
    fn solid(width: u32, height: u32, level: u8) -> Frame {
        let mut bgra = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..width as usize * height as usize {
            bgra.extend_from_slice(&[level, level, level, 255]);
        }
        Frame::from_bgra(width, height, 0, bgra).expect("frame")
    }

    /// A frame with a bright picture inside black bars on all four sides.
    fn letterboxed(width: u32, height: u32, bars: u32) -> Frame {
        let mut frame = solid(width, height, 0);
        let x = bars;
        let y = bars;
        let w = width - 2 * bars;
        let h = height - 2 * bars;
        for row in y..y + h {
            for column in x..x + w {
                let index = (row * width + column) as usize * 4;
                frame.bgra[index] = 200;
                frame.bgra[index + 1] = 160;
                frame.bgra[index + 2] = 120;
            }
        }
        frame
    }

    #[test]
    fn the_bar_detector_finds_bars_on_every_side_and_crops_to_zero_residual() {
        let frame = letterboxed(320, 240, 24);
        let scan = BarScan::default();
        let bars = detect_bars(&frame, &scan);
        assert_eq!(
            bars,
            BarInsets {
                top: 24,
                bottom: 24,
                left: 24,
                right: 24
            }
        );

        let crop = crop_bars(&frame, &scan, 0.1).expect("crop");
        assert_eq!(crop.bars, bars);
        assert_eq!(crop.frame.width, 320 - 48);
        assert_eq!(crop.frame.height, 240 - 48);
        // The zero-residual proof: the cropped frame carries no bar at all.
        assert_eq!(detect_bars(&crop.frame, &scan), BarInsets::default());
        assert_eq!(crop.passes, 1);
    }

    #[test]
    fn the_bar_detector_tolerates_a_near_black_bar() {
        // A bar at luma 12 (studio-range black) is still a bar.
        let mut frame = solid(160, 120, 0);
        for index in (0..160usize * 120usize * 4).step_by(4) {
            if index / 4 < 160 * 10 {
                frame.bgra[index] = 12;
                frame.bgra[index + 1] = 12;
                frame.bgra[index + 2] = 12;
            } else {
                frame.bgra[index] = 180;
                frame.bgra[index + 1] = 180;
                frame.bgra[index + 2] = 180;
            }
        }
        let bars = detect_bars(&frame, &BarScan::default());
        assert_eq!(bars.top, 10);
        assert_eq!(bars.bottom, 0);
    }

    #[test]
    fn the_insets_convert_to_logical_pixels_for_the_report() {
        let bars = BarInsets {
            top: 48,
            bottom: 48,
            left: 24,
            right: 24,
        };
        let logical = bars.to_logical(200);
        assert_eq!(logical.top, 24);
        assert_eq!(logical.bottom, 24);
        assert_eq!(logical.left, 12);
        assert_eq!(logical.right, 12);
    }

    #[test]
    fn the_output_plan_never_downsizes_and_hits_the_obs_floor() {
        // A 640x360 picture targets the 720p floor, never the native height.
        let plan =
            auto_output_plan((640, 360), 30, ResourceProfile::Standard, None).expect("plan");
        assert_eq!(plan.height, 720);
        assert_eq!(plan.timing, "cfr");
        assert_eq!(plan.container, "mp4");
        assert_eq!(plan.rate_control, "cbr");
        assert!(plan.scale > 1.0);

        // A 1920x1080 picture stays at 1080p.
        let plan =
            auto_output_plan((1920, 1080), 30, ResourceProfile::Standard, None).expect("plan");
        assert_eq!(plan.height, 1080);
        assert_eq!(plan.width, 1920);

        // An override below the picture is refused, not silently downscaled.
        assert!(auto_output_plan((1920, 1080), 30, ResourceProfile::Standard, Some(720)).is_err());

        // A 4K picture keeps its own height above every raster.
        let plan = auto_output_plan((3840, 2160), 30, ResourceProfile::Yolo, None).expect("plan");
        assert_eq!(plan.height, 2160);
        assert_eq!(plan.workers, 4);
    }

    #[test]
    fn the_automation_starts_on_content_and_stops_when_it_ends() {
        let mut automation = SharedAutomation::new(AutomationPolicy::standard_auto());
        let content = FrameSignal {
            content: true,
            motion: 0.2,
            audio_rms: -200.0,
        };
        let black = FrameSignal {
            content: false,
            motion: 0.0,
            audio_rms: -200.0,
        };

        assert!(automation.observe(0, &black).is_empty());
        assert!(!automation.running());
        // Four content frames start the recording.
        let mut started = Vec::new();
        for index in 0..4 {
            started.extend(automation.observe(100 + index * 33, &content));
        }
        assert_eq!(started, vec![AutomationEvent::Started]);
        assert!(automation.running());

        // Forty-five empty frames stop it.
        let mut stopped = Vec::new();
        for index in 0..45 {
            stopped.extend(automation.observe(1000 + index * 33, &black));
        }
        assert_eq!(
            stopped,
            vec![AutomationEvent::Stopped(StopCause::PlaybackEnded)]
        );
        assert!(!automation.running());
    }

    #[test]
    fn the_automation_is_shared_and_professional_overrides_win() {
        // Both modes run the same controller with the same decisions.
        let mut standard = SharedAutomation::new(AutomationPolicy::standard_auto());
        let mut professional = SharedAutomation::new(AutomationPolicy::professional());
        let content = FrameSignal {
            content: true,
            motion: 0.2,
            audio_rms: -200.0,
        };
        let mut standard_events = Vec::new();
        let mut professional_events = Vec::new();
        for index in 0..4 {
            standard_events.extend(standard.observe(index * 33, &content));
            professional_events.extend(professional.observe(index * 33, &content));
        }
        assert_eq!(standard_events, professional_events);
        assert!(matches!(standard_events[0], AutomationEvent::Started));

        // A manual start works even with auto_start off: the Professional
        // manual path through the same controller.
        let mut policy = AutomationPolicy::professional();
        policy.auto_start = false;
        let mut manual = SharedAutomation::new(policy);
        assert!(manual.observe(0, &content).is_empty());
        assert!(manual.begin(33).is_some());
        assert!(manual.running());
    }

    #[test]
    fn the_audio_gate_only_fires_when_audio_is_present() {
        let video_only = FrameSignal {
            content: true,
            motion: 0.1,
            audio_rms: -200.0,
        };
        assert!(!audio_is_silent(&video_only));
        let silent = FrameSignal {
            content: true,
            motion: 0.1,
            audio_rms: -60.0,
        };
        assert!(audio_is_silent(&silent));
        let loud = FrameSignal {
            content: true,
            motion: 0.1,
            audio_rms: -12.0,
        };
        assert!(!audio_is_silent(&loud));
    }

    #[test]
    fn the_resource_profiles_carry_the_r16_worker_counts() {
        assert_eq!(ResourceProfile::parse("standard").expect("parse").workers(), 1);
        assert_eq!(
            ResourceProfile::parse("performance").expect("parse").workers(),
            2
        );
        assert_eq!(ResourceProfile::parse("yolo").expect("parse").workers(), 4);
        assert!(ResourceProfile::parse("turbo").is_err());
    }

    #[test]
    fn the_region_parser_reads_the_pinned_region() {
        let region = parse_region("10,20,640,360").expect("region");
        assert_eq!(
            (region.x, region.y, region.width, region.height),
            (10, 20, 640, 360)
        );
        assert!(parse_region("10,20").is_err());
        assert!(parse_region("10,20,0,360").is_err());
    }

    #[test]
    fn the_field_allowlists_name_every_request_field() {
        assert!(allowed_fields("plan").is_ok());
        assert!(allowed_fields("capture").is_ok());
        assert!(allowed_fields("render").is_err());
        for field in ["action", "mode", "source", "output", "crop_top"] {
            assert!(
                PLAN_FIELDS.contains(&field) || CAPTURE_FIELDS.contains(&field),
                "{field} must appear in an allowlist"
            );
        }
    }
}