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
use crate::media_pipeline::compute::{parallel_map_scheduled, ComputeTopology};
use crate::media_pipeline::h264::{
    AnnexBH264StreamDecoder, BaselineH264Decoder, CompressedFrame, H264EncoderConfig,
    RateControlMode, RealH264Encoder,
};
use crate::media_pipeline::hardware_decode::Av1VideoDecoder;
use crate::media_pipeline::mp4::{read_sample, read_tracks, Mp4Track, Mp4Writer};
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::media_pipeline::SourceKind;
use crate::memory_budget::{BudgetConfig, ResourceMode};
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
pub const WORKERS_KEY: &str = "cap.universal_auto.workers";
pub const QUEUE_DEPTH_KEY: &str = "cap.universal_auto.queue_depth";
pub const LOOKAHEAD_KEY: &str = "cap.universal_auto.lookahead";

/// Every field the plan action accepts.
pub const PLAN_FIELDS: [&str; 20] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "bitrate_kbps",
    "resource_profile",
    "workers",
    "queue_depth",
    "lookahead",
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
pub const CAPTURE_FIELDS: [&str; 27] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "bitrate_kbps",
    "resource_profile",
    "workers",
    "queue_depth",
    "lookahead",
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
// Resource profiles (R4 / R16)
// ---------------------------------------------------------------------------

/// Usable logical CPU cores exposed by the current host topology.
pub fn detected_cpu_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Optional runtime overrides for resource-profile execution parameters.
///
/// Zero for `workers` or `queue_depth` means automatic topology/profile
/// selection; `None` for `lookahead` selects the profile's default window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceOverrides {
    pub workers: usize,
    pub queue_depth: usize,
    pub lookahead: Option<usize>,
}

/// The resource profile the capture runs under.
///
/// - Standard (default): R4 bounded multicore baseline (`(cores/2).max(2)` on
///   multicore hosts), 50% resident RAM ceiling, bounded in-flight queue,
///   zero lookahead latency.
/// - Performance: all available CPU cores (bounded to `cores` to avoid
///   oversubscription), usable maximum RAM ceiling, deeper in-flight queue,
///   8-frame lookahead analysis.
/// - YOLO: lifts software memory, thread, queue, and lookahead caps, using
///   all available CPU cores by default (or any higher explicit override)
///   and 24-frame lookahead analysis.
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

    /// Worker threads resolved from host CPU topology and optional override.
    pub fn resolve_workers_for_cores(self, cores: usize, requested: usize) -> usize {
        let cores = cores.max(1);
        if requested == 0 {
            match self {
                ResourceProfile::Standard => {
                    if cores <= 1 {
                        1
                    } else {
                        (cores / 2).max(2).min(cores)
                    }
                }
                ResourceProfile::Performance | ResourceProfile::Yolo => cores,
            }
        } else {
            match self {
                ResourceProfile::Yolo => requested.max(1),
                ResourceProfile::Standard | ResourceProfile::Performance => {
                    requested.min(cores).max(1)
                }
            }
        }
    }

    /// Default worker threads for the current host topology (R4/R16).
    pub fn workers(self) -> usize {
        self.resolve_workers_for_cores(detected_cpu_cores(), 0)
    }

    /// The memory policy the media pipeline runs under.
    pub fn memory_policy(self) -> MemoryPolicy {
        match self {
            ResourceProfile::Standard => MemoryPolicy::Standard,
            ResourceProfile::Performance => MemoryPolicy::Performance,
            ResourceProfile::Yolo => MemoryPolicy::Yolo,
        }
    }

    /// The memory budget mode matching this profile.
    pub fn resource_mode(self) -> ResourceMode {
        match self {
            ResourceProfile::Standard => ResourceMode::Standard,
            ResourceProfile::Performance => ResourceMode::Performance,
            ResourceProfile::Yolo => ResourceMode::Yolo,
        }
    }

    /// Resolve in-flight queue depth `(queue_depth, queue_uncapped)` from host
    /// topology and optional override. `queue_depth == 0` with
    /// `queue_uncapped == true` means YOLO lifts software queue caps.
    pub fn resolve_queue_for_cores(self, cores: usize, requested: usize) -> (usize, bool) {
        if requested > 0 {
            return (requested, false);
        }
        let workers = self.resolve_workers_for_cores(cores, 0);
        match self {
            ResourceProfile::Standard => ((workers * 2).max(4), false),
            ResourceProfile::Performance => ((cores.max(1) * 4).max(8), false),
            ResourceProfile::Yolo => (0, true),
        }
    }

    /// Default in-flight queue depth for the current host topology (`0` when
    /// YOLO lifts software queue caps).
    pub fn queue_depth(self) -> usize {
        self.resolve_queue_for_cores(detected_cpu_cores(), 0).0
    }

    /// The default lookahead window in frames for this profile.
    pub fn lookahead(self) -> usize {
        match self {
            ResourceProfile::Standard => 0,
            ResourceProfile::Performance => 8,
            ResourceProfile::Yolo => 24,
        }
    }

    /// Resolve effective lookahead frames with an optional override.
    pub fn resolve_lookahead(self, requested: Option<usize>) -> usize {
        requested.unwrap_or_else(|| self.lookahead())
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
/// the detector runs again on the cropped frame until no bar edge remains.
/// Every cut strictly reduces `width + height` by at least one pixel, so the
/// loop always terminates without an artificial pass cap. A frame whose
/// picture collapses below sixteen pixels each way or below
/// `min_area_fraction` of the original area is refused rather than silently
/// mangled, and the final cropped picture is verified to have zero residual
/// bars before returning success.
pub fn crop_bars(frame: &Frame, scan: &BarScan, min_area_fraction: f32) -> R<BarCrop> {
    let mut current = frame.clone();
    let mut total = BarInsets::default();
    let mut passes = 0u32;
    let orig_area = ((frame.width as u64 * frame.height as u64) as f64).max(1.0);
    let area_floor = f64::from(min_area_fraction).clamp(0.0, 1.0);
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
        let next_kept = (content.width as u64 * content.height as u64) as f64 / orig_area;
        if next_kept < area_floor {
            return Err(format!(
                "The crop kept {:.1} percent of the picture, under the {:.1} percent floor",
                next_kept * 100.0,
                min_area_fraction * 100.0
            ));
        }
        total.top += bars.top;
        total.bottom += bars.bottom;
        total.left += bars.left;
        total.right += bars.right;
        current = sub_frame(&current, content)?;
    }
    let kept = (current.width as u64 * current.height as u64) as f64 / orig_area;
    if kept < area_floor {
        return Err(format!(
            "The crop kept {:.1} percent of the picture, under the {:.1} percent floor",
            kept * 100.0,
            min_area_fraction * 100.0
        ));
    }
    let residual = detect_bars(&current, scan);
    if residual.any() {
        return Err(format!(
            "Output integrity error: residual black bars remain after {passes} crop passes (top={}, bottom={}, left={}, right={})",
            residual.top, residual.bottom, residual.left, residual.right
        ));
    }
    Ok(BarCrop {
        frame: current,
        bars: total,
        content: total.content_rect(frame.width, frame.height),
        passes,
    })
}

/// Converge bar detection iteratively on one frame for measurement without
/// erroring on all-black frames, matching the multi-pass cuts `crop_bars`
/// performs on real content.
fn detect_bars_converged(frame: &Frame, scan: &BarScan) -> BarInsets {
    let first = detect_bars(frame, scan);
    if !first.any() {
        return first;
    }
    let content = first.content_rect(frame.width, frame.height);
    if content.width < 16 || content.height < 16 {
        return first;
    }
    let Ok(mut current) = sub_frame(frame, content) else {
        return first;
    };
    let mut total = first;
    loop {
        let next = detect_bars(&current, scan);
        if !next.any() {
            break;
        }
        let next_content = next.content_rect(current.width, current.height);
        if next_content.width < 16 || next_content.height < 16 {
            total.top += next.top;
            total.bottom += next.bottom;
            total.left += next.left;
            total.right += next.right;
            break;
        }
        total.top += next.top;
        total.bottom += next.bottom;
        total.left += next.left;
        total.right += next.right;
        match sub_frame(&current, next_content) {
            Ok(cropped) => current = cropped,
            Err(_) => break,
        }
    }
    total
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

/// The output the capture writes: a constant-frame-rate MP4 with H.264 video
/// at the planned raster and bitrate, shaped by the active resource profile.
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
    /// The container: always MP4.
    pub container: &'static str,
    /// The codec: always H.264.
    pub codec: &'static str,
    /// The rate control: always constant bitrate.
    pub rate_control: &'static str,
    /// The video bitrate in kbps (ladder floor or explicit override).
    pub bitrate_kbps: u64,
    /// The computed ladder bitrate floor in kbps before any explicit override.
    pub ladder_bitrate_kbps: u64,
    /// True when the caller supplied an explicit `bitrate_kbps` override.
    pub bitrate_overridden: bool,
    /// The keyframe interval in seconds.
    pub keyframe_interval_seconds: u32,
    /// The measured picture width the plan was built from.
    pub content_width: u32,
    /// The measured picture height the plan was built from.
    pub content_height: u32,
    /// Whether automatic upscaling to standard raster floors is enabled.
    pub auto_upscale: bool,
    /// Whether the planned output dimensions upscale the content picture.
    pub upscaled: bool,
    /// The upscale factor, output height over picture height.
    pub scale: f64,
    /// The resource profile the capture runs under.
    pub profile: ResourceProfile,
    /// Measured host CPU cores used to derive the worker envelope.
    pub cpu_cores: usize,
    /// The worker threads the profile and overrides allow.
    pub workers: usize,
    /// Requested explicit worker override (`0` means automatic topology choice).
    pub requested_workers: usize,
    /// The frames the pipeline may hold in flight under the profile (`0` when
    /// `queue_uncapped` is true).
    pub queue_depth: usize,
    /// True when YOLO lifts software in-flight queue caps.
    pub queue_uncapped: bool,
    /// True when YOLO lifts software memory budget ceilings.
    pub memory_uncapped: bool,
    /// The lookahead frame window for complexity and scene-cut analysis.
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
            "ladder_bitrate_kbps": self.ladder_bitrate_kbps,
            "bitrate_overridden": self.bitrate_overridden,
            "keyframe_interval_seconds": self.keyframe_interval_seconds,
            "content_width": self.content_width,
            "content_height": self.content_height,
            "auto_upscale": self.auto_upscale,
            "upscaled": self.upscaled,
            "scale": (self.scale * 1000.0).round() / 1000.0,
            "resource_profile": self.profile.name(),
            "cpu_cores": self.cpu_cores,
            "workers": self.workers,
            "requested_workers": self.requested_workers,
            "queue_depth": self.queue_depth,
            "queue_uncapped": self.queue_uncapped,
            "memory_uncapped": self.memory_uncapped,
            "lookahead": self.lookahead,
        })
    }
}

/// Build the output plan for one measured picture with full runtime controls.
///
/// When `auto_upscale` is true and `height_override` is absent, the height
/// target is the smallest standard raster at or above the picture height so
/// the plan never downscales. When `auto_upscale` is false and
/// `height_override` is absent, the picture keeps its measured dimensions
/// (rounded to even encoder-plane extents, scale = 1.0 when already even).
/// `height_override` is honoured whenever it is at or above the picture
/// height. `bitrate_override` replaces the computed ladder bitrate when set.
pub fn build_output_plan(
    content: (u32, u32),
    fps: u32,
    profile: ResourceProfile,
    auto_upscale: bool,
    height_override: Option<u32>,
    bitrate_override: Option<u32>,
    resources: ResourceOverrides,
) -> R<OutputPlan> {
    let (content_width, content_height) = content;
    if content_width == 0 || content_height == 0 {
        return Err("The measured picture is empty".to_owned());
    }
    if fps == 0 {
        return Err("The frame rate must be positive".to_owned());
    }
    let height = match height_override {
        Some(wanted) if wanted >= content_height => wanted,
        Some(wanted) => {
            return Err(format!(
                "The output height {wanted} is below the {}-pixel picture; the plan never downscales",
                content_height
            ))
        }
        None if auto_upscale => STANDARD_RASTERS
            .iter()
            .find(|raster| **raster >= content_height)
            .copied()
            .unwrap_or_else(|| content_height.next_power_of_two()),
        None => content_height,
    };
    let height = height.max(2) & !1;
    let width = if height_override.is_none() && !auto_upscale {
        content_width.max(2) & !1
    } else {
        let scaled = f64::from(content_width) * f64::from(height) / f64::from(content_height);
        (((scaled / 2.0).round()) as u32) * 2
    }
    .max(2);
    let scale = f64::from(height) / f64::from(content_height);
    let ladder = ladder_kbps(height, fps);
    let (bitrate_kbps, bitrate_overridden) = match bitrate_override {
        Some(kbps) => (u64::from(kbps), true),
        None => (ladder, false),
    };
    let cpu_cores = detected_cpu_cores();
    let workers = profile.resolve_workers_for_cores(cpu_cores, resources.workers);
    let (queue_depth, queue_uncapped) =
        profile.resolve_queue_for_cores(cpu_cores, resources.queue_depth);
    let lookahead = profile.resolve_lookahead(resources.lookahead);
    Ok(OutputPlan {
        width,
        height,
        fps,
        timing: "cfr",
        container: "mp4",
        codec: "h264",
        rate_control: "cbr",
        bitrate_kbps,
        ladder_bitrate_kbps: ladder,
        bitrate_overridden,
        keyframe_interval_seconds: 2,
        content_width,
        content_height,
        auto_upscale,
        upscaled: width > content_width || height > content_height,
        scale,
        profile,
        cpu_cores,
        workers,
        requested_workers: resources.workers,
        queue_depth,
        queue_uncapped,
        memory_uncapped: profile == ResourceProfile::Yolo,
        lookahead,
    })
}

/// Convenience wrapper building the automatic upscaling plan with profile defaults.
pub fn auto_output_plan(
    content: (u32, u32),
    fps: u32,
    profile: ResourceProfile,
    height_override: Option<u32>,
) -> R<OutputPlan> {
    build_output_plan(
        content,
        fps,
        profile,
        true,
        height_override,
        None,
        ResourceOverrides::default(),
    )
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

/// One decoded picture source: any real video file supported by the product's
/// native media pipeline decoders (MP4/MOV/M4V/3GP with H.264, AV1, HEVC,
/// ProRes, FFV1, DNxHD, uncompressed YUV/PNG; Matroska/WebM with H.264, HEVC,
/// VP8, VP9, AV1, FFV1, ProRes; AVI; ASF/WMV; MPEG-2 Program Stream, Transport
/// Stream, and Elementary Stream; FLV, DV, Bink, Smacker; raw H.264/HEVC
/// Annex-B elementary streams).
pub enum SourceDecoder {
    /// Streaming MP4 file with an H.264 video track.
    Mp4 {
        file: std::fs::File,
        track: Mp4Track,
        video: BaselineH264Decoder,
        index: usize,
        pts_ms: u64,
        step_ms: u64,
        format: &'static str,
    },
    /// Streaming MP4 file with an AV1 (`av01`) video track.
    Mp4Av1 {
        file: std::fs::File,
        track: Mp4Track,
        video: Av1VideoDecoder,
        held: VecDeque<Decoded>,
        index: usize,
        pts_ms: u64,
        step_ms: u64,
        format: &'static str,
    },
    /// Streaming MPEG-2 program stream or elementary stream.
    Mpeg2 {
        reader: Mpeg2Reader,
        demuxer: Option<PsDemuxer>,
        held: VecDeque<Decoded>,
        pts_ms: u64,
        step_ms: u64,
        drained: bool,
        format: &'static str,
    },
    /// Streaming raw H.264 Annex-B elementary stream.
    H264AnnexB {
        decoder: AnnexBH264StreamDecoder,
        pts_ms: u64,
        step_ms: u64,
        format: &'static str,
    },
    /// Owned RGB24 frame sequence decoded through the product's full format
    /// library (`crate::footage::read_picture_only`): Matroska/WebM, AVI,
    /// ASF/WMV, TransportStream, MOV/MP4 (HEVC, ProRes, FFV1, DNxHD, v210,
    /// PNG, 16-bit YUV), FLV, DV, Bink, Smacker, and raw HEVC Annex-B.
    Clip {
        width: u32,
        height: u32,
        fps: u32,
        frames: VecDeque<Vec<u8>>,
        pts_ms: u64,
        step_ms: u64,
        format: &'static str,
    },
}

fn format_label(kind: &SourceKind) -> &'static str {
    match kind {
        SourceKind::Mp4 => "mp4",
        SourceKind::Matroska => "matroska",
        SourceKind::Avi => "avi",
        SourceKind::Asf => "asf",
        SourceKind::ProgramStream => "mpeg2_ps",
        SourceKind::TransportStream => "mpeg2_ts",
        SourceKind::Mpeg2Elementary => "mpeg2_es",
        SourceKind::Ac3Elementary => "ac3",
        SourceKind::Legacy(legacy) => match legacy {
            crate::media_pipeline::legacy::Legacy::Flv => "flv",
            crate::media_pipeline::legacy::Legacy::Dv => "dv",
            crate::media_pipeline::legacy::Legacy::Bink1 => "bink1",
            crate::media_pipeline::legacy::Legacy::Bink2 => "bink2",
            crate::media_pipeline::legacy::Legacy::Smacker => "smacker",
            _ => "legacy",
        },
    }
}

fn looks_like_h264_annexb(data: &[u8]) -> bool {
    let mut has_sps = false;
    let mut has_pps = false;
    let mut i = 0usize;
    let limit = data.len().min(65_536);
    while i + 4 < limit {
        let sc = if data[i..].starts_with(&[0, 0, 0, 1]) {
            4
        } else if data[i..].starts_with(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let nal_type = data[i + sc] & 0x1F;
        if nal_type == 7 {
            has_sps = true;
        } else if nal_type == 8 {
            has_pps = true;
        }
        if has_sps && has_pps {
            return true;
        }
        i += sc + 1;
    }
    false
}

fn open_clip_decoder(path: &Path, format: &'static str) -> R<SourceDecoder> {
    let clip = crate::footage::read_picture_only(path)?;
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err(format!(
            "The source {} holds no decodable video pictures",
            path.display()
        ));
    }
    let (num, den) = clip.fps;
    let fps = if num == 0 || den == 0 {
        30
    } else {
        ((f64::from(num) / f64::from(den)).round() as u32).max(1)
    };
    let step_ms = if num == 0 || den == 0 {
        (1000 / u64::from(fps)).max(1)
    } else {
        (1000 * u64::from(den) / u64::from(num)).max(1)
    };
    Ok(SourceDecoder::Clip {
        width: clip.width as u32,
        height: clip.height as u32,
        fps,
        frames: VecDeque::from(clip.frames),
        pts_ms: 0,
        step_ms,
        format,
    })
}

impl SourceDecoder {
    /// Open any supported real video file through the product's native
    /// decoders. Audio-only or undecodable files return a truthful scoped
    /// error naming the cause.
    pub fn open(path: &Path) -> R<Self> {
        if !path.is_file() {
            return Err(format!("Cannot open the source {}", path.display()));
        }
        let detected = crate::media_pipeline::source::detect(path);
        match detected {
            Ok(SourceKind::Mp4) => {
                let tracks = read_tracks(path)?;
                let track = tracks
                    .into_iter()
                    .find(|t| t.is_video())
                    .ok_or("The MP4 file holds no video track")?;
                let step_ms = if track.sample_delta == 0 {
                    40
                } else {
                    (1000 * u64::from(track.sample_delta) / u64::from(track.timescale.max(1)))
                        .max(1)
                };
                if matches!(track.codec.as_str(), "avc1" | "avc3") {
                    let video = BaselineH264Decoder::from_avcc(&track.avcc_record)?;
                    let file = std::fs::File::open(path)
                        .map_err(|e| format!("Cannot open the source: {e}"))?;
                    Ok(SourceDecoder::Mp4 {
                        file,
                        track,
                        video,
                        index: 0,
                        pts_ms: 0,
                        step_ms,
                        format: "mp4_h264",
                    })
                } else if track.codec == "av01" {
                    let video = Av1VideoDecoder::from_av1c(&track.avcc_record)?;
                    let file = std::fs::File::open(path)
                        .map_err(|e| format!("Cannot open the source: {e}"))?;
                    Ok(SourceDecoder::Mp4Av1 {
                        file,
                        track,
                        video,
                        held: VecDeque::new(),
                        index: 0,
                        pts_ms: 0,
                        step_ms,
                        format: "mp4_av1",
                    })
                } else {
                    open_clip_decoder(path, "mp4")
                }
            }
            Ok(SourceKind::ProgramStream) => Ok(SourceDecoder::Mpeg2 {
                reader: Mpeg2Reader::new(),
                demuxer: Some(PsDemuxer::open_at(path, 0)?),
                held: VecDeque::new(),
                pts_ms: 0,
                step_ms: 40,
                drained: false,
                format: "mpeg2_ps",
            }),
            Ok(SourceKind::Mpeg2Elementary) => {
                let data =
                    std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
                let mut reader = Mpeg2Reader::new();
                reader.push(&data);
                Ok(SourceDecoder::Mpeg2 {
                    reader,
                    demuxer: None,
                    held: VecDeque::new(),
                    pts_ms: 0,
                    step_ms: 40,
                    drained: false,
                    format: "mpeg2_es",
                })
            }
            Ok(SourceKind::Ac3Elementary) => Err(format!(
                "The source {} is an audio-only AC-3 stream with no video track",
                path.display()
            )),
            Ok(other) => open_clip_decoder(path, format_label(&other)),
            Err(detect_err) => {
                // Handle MOV/M4V/3GP, raw HEVC Annex-B, and raw H.264 Annex-B
                // elementary streams that do not carry a classic container header.
                if let Ok(decoder) = open_clip_decoder(path, "media") {
                    return Ok(decoder);
                }
                let data =
                    std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
                if looks_like_h264_annexb(&data) {
                    let mut decoder = AnnexBH264StreamDecoder::new(16);
                    decoder.push(&data)?;
                    decoder.finish()?;
                    return Ok(SourceDecoder::H264AnnexB {
                        decoder,
                        pts_ms: 0,
                        step_ms: 33,
                        format: "h264_annexb",
                    });
                }
                Err(detect_err)
            }
        }
    }

    /// Short format label describing the opened media container/stream.
    pub fn format_name(&self) -> &'static str {
        match self {
            SourceDecoder::Mp4 { format, .. }
            | SourceDecoder::Mp4Av1 { format, .. }
            | SourceDecoder::Mpeg2 { format, .. }
            | SourceDecoder::H264AnnexB { format, .. }
            | SourceDecoder::Clip { format, .. } => format,
        }
    }

    /// The rate the source plays at.
    pub fn fps(&self) -> u32 {
        match self {
            SourceDecoder::Mp4 { track, .. } | SourceDecoder::Mp4Av1 { track, .. } => {
                if track.sample_delta == 0 {
                    25
                } else {
                    (track.timescale / track.sample_delta.max(1)).max(1)
                }
            }
            SourceDecoder::Mpeg2 { .. } => 25,
            SourceDecoder::H264AnnexB { .. } => 30,
            SourceDecoder::Clip { fps, .. } => (*fps).max(1),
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
                ..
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
            SourceDecoder::Mp4Av1 {
                file,
                track,
                video,
                held,
                index,
                pts_ms,
                step_ms,
                ..
            } => loop {
                if let Some(decoded) = held.pop_front() {
                    let frame = decoded.to_frame(*pts_ms)?;
                    *pts_ms += *step_ms;
                    return Ok(Some(frame));
                }
                if *index >= track.sizes.len() {
                    return Ok(None);
                }
                let sample = read_sample(file, track, *index)?;
                *index += 1;
                for decoded in video.decode_temporal_unit(&sample)? {
                    held.push_back(Decoded {
                        width: decoded.width as u32,
                        height: decoded.height as u32,
                        y: decoded.y,
                        u: decoded.u,
                        v: decoded.v,
                    });
                }
            },
            SourceDecoder::Mpeg2 {
                reader,
                demuxer,
                held,
                pts_ms,
                step_ms,
                drained,
                ..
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
            SourceDecoder::H264AnnexB {
                decoder,
                pts_ms,
                step_ms,
                ..
            } => match decoder.next_frame() {
                Some(decoded) => {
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
                None => Ok(None),
            },
            SourceDecoder::Clip {
                width,
                height,
                frames,
                pts_ms,
                step_ms,
                ..
            } => match frames.pop_front() {
                Some(rgb) => {
                    let frame = Frame::from_bgra(*width, *height, *pts_ms, rgb24_to_bgra(&rgb))?;
                    *pts_ms += *step_ms;
                    Ok(Some(frame))
                }
                None => Ok(None),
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

/// Read one field of a request as a non-negative integer; None when absent.
fn field_non_negative(fields: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The {key} field must be a non-negative integer"))?;
            Ok(Some(number.min(u64::from(u32::MAX)) as u32))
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

/// Runtime resource overrides resolved from saved settings under explicit
/// request fields (`workers`, `queue_depth`, `lookahead`).
fn resource_overrides_for(fields: &Map<String, Value>) -> R<ResourceOverrides> {
    let mut overrides = ResourceOverrides::default();
    if let Ok(registry) = crate::engine_cli::runtime_settings() {
        if let Ok(v) = registry.get_int(WORKERS_KEY) {
            if v > 0 {
                overrides.workers = v as usize;
            }
        }
        if let Ok(v) = registry.get_int(QUEUE_DEPTH_KEY) {
            if v > 0 {
                overrides.queue_depth = v as usize;
            }
        }
        if let Ok(v) = registry.get_int(LOOKAHEAD_KEY) {
            if v >= 0 {
                overrides.lookahead = Some(v as usize);
            }
        }
    }
    if let Some(workers) = field_non_negative(fields, "workers")? {
        overrides.workers = workers as usize;
    }
    if let Some(queue_depth) = field_non_negative(fields, "queue_depth")? {
        overrides.queue_depth = queue_depth as usize;
    }
    if let Some(lookahead) = field_non_negative(fields, "lookahead")? {
        overrides.lookahead = Some(lookahead as usize);
    }
    Ok(overrides)
}

/// The measured bars of a set of frames: the median inset per edge, which is
/// the stable bar the picture carries, plus the extremes the frames showed.
fn measure_bars(frames: &[Frame], scan: &BarScan) -> (BarInsets, BarInsets, BarInsets) {
    let mut all: Vec<BarInsets> = frames
        .iter()
        .map(|frame| detect_bars_converged(frame, scan))
        .collect();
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

/// Open and measure a source file or live desktop target once, returning the
/// measured frames, optional live target, optional still-open source decoder,
/// source format label, and detected source frame rate.
fn open_and_measure(
    source: Option<&Path>,
    spec: &TargetSpec,
    policy: &AutomationPolicy,
) -> R<(
    Vec<Frame>,
    Option<LockedTarget>,
    Option<SourceDecoder>,
    Option<&'static str>,
    u32,
)> {
    let scan = policy.bar_scan();
    if let Some(path) = source {
        let mut decoder = SourceDecoder::open(path)?;
        let format = decoder.format_name();
        let source_fps = decoder.fps();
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
        return Ok((frames, None, Some(decoder), Some(format), source_fps));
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
    Ok((frames, Some(target), None, None, 30))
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
    let resources = resource_overrides_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let bitrate_override = field_positive(fields, "bitrate_kbps")?;
    let fps_override = field_positive(fields, "fps")?;
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let spec = target_spec(fields)?;
    let policy = policy_for(mode, fields)?;
    let (frames, target, _decoder, source_format, source_fps) =
        open_and_measure(source.as_deref(), &spec, &policy)?;
    let fps = fps_override.unwrap_or(source_fps);
    let (bars, bars_min, bars_max) = measure_bars(&frames, &policy.bar_scan());
    let (width, height) = (frames[0].width, frames[0].height);
    let content = if policy.auto_crop {
        bars.content_rect(width, height)
    } else {
        Rect::new(0, 0, width, height)
    };
    let plan = build_output_plan(
        (content.width, content.height),
        fps,
        profile,
        policy.auto_upscale,
        height_override,
        bitrate_override,
        resources,
    )?;
    Ok(json!({
        "operation": OPERATION,
        "action": "plan",
        "mode": mode.name(),
        "resource_profile": profile.name(),
        "service_agnostic": true,
        "source_format": source_format,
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

/// One prepared picture ready for lookahead analysis and H.264 encoding.
struct PreparedFrame {
    pts_ms: u64,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    crop_applied: Value,
    had_bars: bool,
    spatial_complexity: f64,
    thumb: [u8; 256],
}

/// Mean absolute spatial gradient across the luma plane for lookahead
/// complexity-aware rate allocation.
fn luma_spatial_complexity(y: &[u8], width: usize, height: usize) -> f64 {
    if width < 2 || height < 2 || y.len() < width * height {
        return 0.0;
    }
    let step_x = (width / 64).max(1);
    let step_y = (height / 64).max(1);
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut row = 0usize;
    while row + 1 < height {
        let base = row * width;
        let next_row = (row + 1) * width;
        let mut col = 0usize;
        while col + 1 < width {
            let c = i32::from(y[base + col]);
            let r = i32::from(y[base + col + 1]);
            let d = i32::from(y[next_row + col]);
            sum += (c - r).unsigned_abs() as u64 + (c - d).unsigned_abs() as u64;
            count += 2;
            col += step_x;
        }
        row += step_y;
    }
    if count == 0 {
        0.0
    } else {
        sum as f64 / count as f64
    }
}

/// 16x16 luma thumbnail for fast inter-frame scene-cut detection in lookahead.
fn luma_thumb_16x16(y: &[u8], width: usize, height: usize) -> [u8; 256] {
    let mut out = [0u8; 256];
    if width == 0 || height == 0 || y.len() < width * height {
        return out;
    }
    for ty in 0..16usize {
        let sy = (ty * height + height / 32).min(height - 1);
        for tx in 0..16usize {
            let sx = (tx * width + width / 32).min(width - 1);
            out[ty * 16 + tx] = y[sy * width + sx];
        }
    }
    out
}

/// Mean absolute difference between two 16x16 luma thumbnails.
fn thumb_sad(a: &[u8; 256], b: &[u8; 256]) -> f64 {
    let mut sum = 0u64;
    for i in 0..256 {
        sum += (i32::from(a[i]) - i32::from(b[i])).unsigned_abs() as u64;
    }
    sum as f64 / 256.0
}

/// Prepare one captured picture (crop, fit/upscale, color-convert, and
/// measure lookahead features). Runs concurrently across worker threads.
fn prepare_frame(
    pts_ms: u64,
    frame: &Frame,
    manual: Option<BarInsets>,
    auto_crop: bool,
    scan: &BarScan,
    min_area_fraction: f32,
    out_width: u32,
    out_height: u32,
) -> R<PreparedFrame> {
    let mut picture = frame.clone();
    let crop_applied;
    let mut had_bars = false;
    if let Some(insets) = manual {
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
    } else if auto_crop {
        let crop = crop_bars(&picture, scan, min_area_fraction)?;
        had_bars = crop.bars.any();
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
    picture = crate::screen_capture::basic::fit_to_encoder(&picture, out_width, out_height)?;
    let rgb = bgra_to_rgb24(&picture);
    let (y, u, v) = rgb24_to_yuv420p(&rgb, out_width as usize, out_height as usize)?;
    let spatial_complexity = luma_spatial_complexity(&y, out_width as usize, out_height as usize);
    let thumb = luma_thumb_16x16(&y, out_width as usize, out_height as usize);
    Ok(PreparedFrame {
        pts_ms,
        y,
        u,
        v,
        crop_applied,
        had_bars,
        spatial_complexity,
        thumb,
    })
}

/// The capture action: lock the target, run the shared automation over the
/// real frames, crop, upscale (when enabled), and write one CFR MP4 under
/// the active resource profile's real worker, queue, memory, and lookahead
/// execution envelope.
fn capture_action(fields: &Map<String, Value>) -> R<Value> {
    let output = field_text(fields, "output")?
        .map(PathBuf::from)
        .ok_or("The capture action needs an output path")?;
    let mode = match field_text(fields, "mode")? {
        Some(text) => ModeSelection::parse(&text)?,
        None => ModeSelection::StandardAuto,
    };
    let profile = resource_profile_for(fields)?;
    let resources = resource_overrides_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let bitrate_override = field_positive(fields, "bitrate_kbps")?;
    let fps_override = field_positive(fields, "fps")?;
    let max_frames = field_positive(fields, "max_frames")?;
    let duration_seconds = field_positive(fields, "duration_seconds")?;
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let spec = target_spec(fields)?;
    let mut policy = policy_for(mode, fields)?;
    let manual = manual_crop(fields)?;
    if manual.is_some() {
        // A manual crop wins over the automatic one; the automation stays
        // available for everything else.
        policy.auto_crop = false;
    }

    // Open and measure once so the plan and capture always agree and source
    // files are never redundantly decoded.
    let (frames, target, mut source_decoder, source_format, source_fps) =
        open_and_measure(source.as_deref(), &spec, &policy)?;
    let fps = fps_override.unwrap_or(source_fps);
    let (bars, _, _) = measure_bars(&frames, &policy.bar_scan());
    let (src_w, src_h) = (frames[0].width, frames[0].height);
    let content = if let Some(insets) = manual {
        let manual_rect = insets.content_rect(src_w, src_h);
        if manual_rect.width >= 16 && manual_rect.height >= 16 {
            manual_rect
        } else {
            Rect::new(0, 0, src_w, src_h)
        }
    } else if policy.auto_crop {
        bars.content_rect(src_w, src_h)
    } else {
        Rect::new(0, 0, src_w, src_h)
    };
    let plan = build_output_plan(
        (content.width, content.height),
        fps,
        profile,
        policy.auto_upscale,
        height_override,
        bitrate_override,
        resources,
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
    let mut prefetched: VecDeque<Frame> = if source_decoder.is_some() {
        VecDeque::from(frames)
    } else {
        VecDeque::new()
    };
    let grabber = target.as_ref().map(|t| LiveGrabber::new(t.rect));

    // The recording limit: the request's own, else the live safety cap.
    let limit = max_frames
        .or_else(|| duration_seconds.map(|seconds| seconds * fps))
        .or_else(|| grabber.as_ref().map(|_| LIVE_CAP_SECONDS * fps))
        .map(u64::from);
    let mut ended_by_limit = false;
    let frame_step_ms = (1000 / u64::from(fps.max(1))).max(1);

    loop {
        let frame = if let Some(cached) = prefetched.pop_front() {
            Some(cached)
        } else {
            match (&mut source_decoder, &grabber) {
                (Some(decoder), _) => decoder.next_frame()?,
                (None, Some(grabber)) => Some(grabber.next(pts_ms)?),
                (None, None) => None,
            }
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
        pts_ms += frame_step_ms;
        if let Some(limit) = limit {
            if pts_ms / frame_step_ms >= limit {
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

    // Build topology and memory budget strictly from the active resource
    // profile (R4 multicore baseline + R16 Standard/Performance/YOLO budgets).
    let shared_mem = crate::memory_budget::shared_policy();
    let profile_budget = BudgetConfig::new(profile.resource_mode()).to_policy(shared_mem.capacity);
    let ceiling_override = if profile == ResourceProfile::Yolo {
        None
    } else {
        Some(profile_budget.system_ceiling())
    };
    let mut topology = ComputeTopology::discover_with_memory(
        shared_mem.capacity.system_total,
        ceiling_override,
        profile.memory_policy(),
        false,
    );
    topology.default_workers = plan.workers;

    // Configure the H.264 encoder in genuine CBR mode at the planned bitrate
    // (either the ladder standard or the explicit bitrate_kbps override).
    let mut encoder_cfg = H264EncoderConfig::new(
        plan.width as usize,
        plan.height as usize,
        plan.fps,
        plan.bitrate_kbps as u32,
    );
    encoder_cfg.rate_control = RateControlMode::Cbr;
    encoder_cfg.max_bitrate_kbps = Some(plan.bitrate_kbps as u32);
    encoder_cfg.keyframe_interval =
        plan.fps.saturating_mul(plan.keyframe_interval_seconds).max(1);
    encoder_cfg.qp_max = 51;
    let mut encoder = RealH264Encoder::with_config(encoder_cfg.clone());

    let mut writer = Mp4Writer::create(
        &output,
        plan.width,
        plan.height,
        plan.fps,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_video_config(encoder.avcc_record());

    let keyframe_every =
        (u64::from(plan.fps.max(1)) * u64::from(plan.keyframe_interval_seconds)).max(1);
    let batch_capacity = if plan.queue_uncapped {
        recorded.len().max(1)
    } else {
        plan.queue_depth.max(1)
    };
    let lookahead_depth = plan.lookahead;

    let mut written = 0u64;
    let mut first_crop = Value::Null;
    let mut crops = 0u64;
    let mut batches_executed = 0usize;
    let mut max_in_flight_frames = 0usize;
    let mut prepare_threads_peak = 0usize;
    let mut prepare_elapsed_us = 0u64;
    let mut encode_threads_peak = 0usize;
    let mut encode_elapsed_us = 0u64;
    let mut lookahead_max_buffered = 0usize;
    let mut lookahead_frames_analyzed = 0u64;
    let mut lookahead_scene_cuts = 0u64;
    let mut lookahead_qp_adjustments = 0u64;

    let mut lookahead_queue: VecDeque<PreparedFrame> =
        VecDeque::with_capacity(lookahead_depth.saturating_add(1));
    let mut prev_encoded_thumb: Option<[u8; 256]> = None;

    let encode_next_from_lookahead = |lookahead_queue: &mut VecDeque<PreparedFrame>,
                                      prev_encoded_thumb: &mut Option<[u8; 256]>,
                                      encoder: &mut RealH264Encoder,
                                      writer: &mut Mp4Writer,
                                      written: &mut u64,
                                      first_crop: &mut Value,
                                      crops: &mut u64,
                                      encode_threads_peak: &mut usize,
                                      encode_elapsed_us: &mut u64,
                                      lookahead_max_buffered: &mut usize,
                                      lookahead_frames_analyzed: &mut u64,
                                      lookahead_scene_cuts: &mut u64,
                                      lookahead_qp_adjustments: &mut u64|
     -> R<()> {
        let Some(cur) = lookahead_queue.pop_front() else {
            return Ok(());
        };
        let mut force_keyframe = *written % keyframe_every == 0;
        if lookahead_depth > 0 {
            let buffered_ahead = lookahead_queue.len().min(lookahead_depth);
            *lookahead_max_buffered = (*lookahead_max_buffered).max(buffered_ahead);
            *lookahead_frames_analyzed += 1;
            if let Some(prev_thumb) = prev_encoded_thumb.as_ref() {
                if thumb_sad(prev_thumb, &cur.thumb) >= 42.0 {
                    force_keyframe = true;
                    *lookahead_scene_cuts += 1;
                }
            }
            if buffered_ahead > 0 {
                let mut sum_complexity = cur.spatial_complexity;
                for ahead in lookahead_queue.iter().take(buffered_ahead) {
                    sum_complexity += ahead.spatial_complexity;
                }
                let mean = (sum_complexity / (buffered_ahead + 1) as f64).max(1e-3);
                let ratio = cur.spatial_complexity / mean;
                let qp_bias = if ratio >= 1.25 {
                    -2i32
                } else if ratio <= 0.75 {
                    2i32
                } else {
                    0i32
                };
                if qp_bias != 0 {
                    let base_qp = i32::from(encoder.rate_ctrl.current_qp);
                    let target_qp = (base_qp + qp_bias)
                        .clamp(i32::from(encoder_cfg.qp_min), i32::from(encoder_cfg.qp_max))
                        as u8;
                    encoder.set_next_frame_qp_override(Some(target_qp));
                    *lookahead_qp_adjustments += 1;
                }
            }
        }
        let pts_us = cur.pts_ms * 1000;
        let (
            CompressedFrame {
                avcc_sample,
                keyframe: coded,
                ..
            },
            enc_receipt,
        ) = encoder.encode_yuv420p(&topology, &cur.y, &cur.u, &cur.v, pts_us, force_keyframe);
        *encode_threads_peak = (*encode_threads_peak).max(enc_receipt.threads);
        *encode_elapsed_us += enc_receipt.elapsed_us;
        writer.write_video_sample(&avcc_sample, coded)?;
        if *written == 0 {
            *first_crop = cur.crop_applied;
        }
        if cur.had_bars {
            *crops += 1;
        }
        *prev_encoded_thumb = Some(cur.thumb);
        *written += 1;
        Ok(())
    };

    let bytes_per_prepared_frame = (u64::from(plan.width) * u64::from(plan.height) * 3 / 2)
        .saturating_add(u64::from(plan.width) * u64::from(plan.height) * 4);

    for batch in recorded.chunks(batch_capacity) {
        let batch_bytes = bytes_per_prepared_frame.saturating_mul(batch.len() as u64);
        let _batch_lease = if profile == ResourceProfile::Yolo {
            None
        } else {
            Some(
                crate::memory_budget::reserve_dispatch(&profile_budget, batch_bytes, None)
                    .map_err(|err| {
                        format!(
                            "Capture batch of {} frames requires {batch_bytes} bytes under {} memory policy: {err}",
                            batch.len(),
                            profile.name()
                        )
                    })?,
            )
        };
        let (prepared_results, prep_receipt) = parallel_map_scheduled(
            &topology,
            "universal_auto_capture.prepare_frames",
            plan.requested_workers,
            batch,
            |&(pts, ref frame)| {
                prepare_frame(
                    pts,
                    frame,
                    manual,
                    policy.auto_crop,
                    &scan,
                    policy.min_area_fraction,
                    plan.width,
                    plan.height,
                )
            },
        );
        batches_executed += 1;
        max_in_flight_frames = max_in_flight_frames.max(batch.len());
        prepare_threads_peak = prepare_threads_peak.max(prep_receipt.threads);
        prepare_elapsed_us += prep_receipt.elapsed_us;

        for result in prepared_results {
            let prepared = result?;
            lookahead_queue.push_back(prepared);
            while lookahead_queue.len() > lookahead_depth {
                encode_next_from_lookahead(
                    &mut lookahead_queue,
                    &mut prev_encoded_thumb,
                    &mut encoder,
                    &mut writer,
                    &mut written,
                    &mut first_crop,
                    &mut crops,
                    &mut encode_threads_peak,
                    &mut encode_elapsed_us,
                    &mut lookahead_max_buffered,
                    &mut lookahead_frames_analyzed,
                    &mut lookahead_scene_cuts,
                    &mut lookahead_qp_adjustments,
                )?;
            }
        }
    }

    while !lookahead_queue.is_empty() {
        encode_next_from_lookahead(
            &mut lookahead_queue,
            &mut prev_encoded_thumb,
            &mut encoder,
            &mut writer,
            &mut written,
            &mut first_crop,
            &mut crops,
            &mut encode_threads_peak,
            &mut encode_elapsed_us,
            &mut lookahead_max_buffered,
            &mut lookahead_frames_analyzed,
            &mut lookahead_scene_cuts,
            &mut lookahead_qp_adjustments,
        )?;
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

    let prepare_engine = if prepare_threads_peak > 1 {
        "cpu-multicore"
    } else {
        "cpu-single"
    };

    Ok(json!({
        "operation": OPERATION,
        "action": "capture",
        "mode": mode.name(),
        "resource_profile": profile.name(),
        "service_agnostic": true,
        "source_format": source_format,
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
        "execution": {
            "resource_profile": profile.name(),
            "cpu_cores": plan.cpu_cores,
            "planned_workers": plan.workers,
            "requested_workers": plan.requested_workers,
            "prepare_threads_peak": prepare_threads_peak,
            "prepare_engine": prepare_engine,
            "encode_threads_peak": encode_threads_peak,
            "prepare_elapsed_us": prepare_elapsed_us,
            "encode_elapsed_us": encode_elapsed_us,
            "queue_depth_configured": plan.queue_depth,
            "queue_uncapped": plan.queue_uncapped,
            "memory_uncapped": plan.memory_uncapped,
            "memory_ceiling_bytes": topology.memory.resident_ceiling_bytes,
            "batches_executed": batches_executed,
            "max_in_flight_frames": max_in_flight_frames,
            "lookahead_configured": lookahead_depth,
            "lookahead_max_buffered": lookahead_max_buffered,
            "lookahead_frames_analyzed": lookahead_frames_analyzed,
            "lookahead_scene_cuts": lookahead_scene_cuts,
            "lookahead_qp_adjustments": lookahead_qp_adjustments,
        },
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
        assert_eq!(plan.workers, detected_cpu_cores());
        assert!(plan.queue_uncapped);
        assert!(plan.memory_uncapped);

        // Turning auto_upscale off keeps native measured dimensions without upscaling.
        let native_plan = build_output_plan(
            (272, 192),
            30,
            ResourceProfile::Standard,
            false,
            None,
            Some(900),
            ResourceOverrides::default(),
        )
        .expect("native plan");
        assert_eq!(native_plan.width, 272);
        assert_eq!(native_plan.height, 192);
        assert!(!native_plan.upscaled);
        assert!(!native_plan.auto_upscale);
        assert_eq!(native_plan.bitrate_kbps, 900);
        assert!(native_plan.bitrate_overridden);
    }

    #[test]
    fn crop_bars_converges_past_four_passes_to_verified_zero_residual() {
        // Construct a 400x400 frame with 6 alternating horizontal/vertical
        // stepped bars (10px per step, 60px total on top and left). Each step
        // places a 10px bright strip along the orthogonal edge (2.5% > 2% of
        // that line, blocking it from being cut) while occupying only 1px per
        // line on the active cut axis (0.25% < 2%, allowing the active edge
        // to cut). This forces >4 sequential detect-and-crop passes before all
        // bars are removed, proving there is no 4-pass false success.
        let size = 400u32;
        let mut stepped = solid(size, size, 0);
        for row in 60..size {
            for col in 60..size {
                let idx = (row * size + col) as usize * 4;
                stepped.bgra[idx] = 200;
                stepped.bgra[idx + 1] = 180;
                stepped.bgra[idx + 2] = 160;
            }
        }
        for step in 0..6u32 {
            let start = step * 10;
            for y in start..start + 10 {
                let idx = (y * size + start) as usize * 4;
                stepped.bgra[idx] = 240;
                stepped.bgra[idx + 1] = 240;
                stepped.bgra[idx + 2] = 240;
            }
            let block_row = start + 10;
            if block_row < 60 {
                for x in start..start + 10 {
                    let idx = (block_row * size + x) as usize * 4;
                    stepped.bgra[idx] = 240;
                    stepped.bgra[idx + 1] = 240;
                    stepped.bgra[idx + 2] = 240;
                }
            }
        }
        let scan = BarScan::default();
        let crop = crop_bars(&stepped, &scan, 0.1).expect("multi-pass crop must converge");
        assert!(
            crop.passes > 4,
            "stepped frame must require more than 4 passes, got {}",
            crop.passes
        );
        assert_eq!(crop.bars.top, 60);
        assert_eq!(crop.bars.left, 60);
        assert_eq!(crop.frame.width, 340);
        assert_eq!(crop.frame.height, 340);
        assert_eq!(
            detect_bars(&crop.frame, &scan),
            BarInsets::default(),
            "zero residual bars must hold after multi-pass convergence"
        );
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
    fn the_resource_profiles_resolve_topology_workers_and_overrides() {
        // On a 1-core host, all defaults resolve to 1 worker.
        assert_eq!(ResourceProfile::Standard.resolve_workers_for_cores(1, 0), 1);
        assert_eq!(ResourceProfile::Performance.resolve_workers_for_cores(1, 0), 1);
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(1, 0), 1);

        // On an 8-core host: Standard uses bounded multicore baseline (4 >= 2),
        // Performance uses all 8 cores, YOLO uses all 8 cores and lifts explicit caps.
        assert_eq!(ResourceProfile::Standard.resolve_workers_for_cores(8, 0), 4);
        assert_eq!(ResourceProfile::Performance.resolve_workers_for_cores(8, 0), 8);
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(8, 0), 8);
        assert_eq!(ResourceProfile::Standard.resolve_workers_for_cores(8, 12), 8);
        assert_eq!(ResourceProfile::Performance.resolve_workers_for_cores(8, 12), 8);
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(8, 12), 12);

        // Queue depth: bounded in Standard/Performance, uncapped in YOLO unless overridden.
        assert_eq!(ResourceProfile::Standard.resolve_queue_for_cores(8, 0), (8, false));
        assert_eq!(ResourceProfile::Performance.resolve_queue_for_cores(8, 0), (32, false));
        assert_eq!(ResourceProfile::Yolo.resolve_queue_for_cores(8, 0), (0, true));
        assert_eq!(ResourceProfile::Yolo.resolve_queue_for_cores(8, 6), (6, false));

        // On the live host, Standard never defaults to single-core on multicore machines.
        let cores = detected_cpu_cores();
        if cores > 1 {
            assert!(ResourceProfile::Standard.workers() >= 2);
        }
        assert_eq!(ResourceProfile::Performance.workers(), cores);
        assert_eq!(ResourceProfile::Yolo.workers(), cores);
        assert_eq!(ResourceProfile::Yolo.queue_depth(), 0);
        assert!(ResourceProfile::Standard.queue_depth() >= 4);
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