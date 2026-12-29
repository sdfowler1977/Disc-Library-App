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
//!   black-bar crop on all four sides, auto upscaling to the broadcast minimum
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
use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
use crate::media_pipeline::av1::RealAv1Encoder;
use crate::media_pipeline::color::{rgb24_to_yuv420p, yuv420p_to_rgb24};
use crate::media_pipeline::compute::{parallel_map_scheduled, ComputeTopology};
use crate::media_pipeline::h264::{
    AnnexBH264StreamDecoder, BaselineH264Decoder, CompressedFrame, H264EncoderConfig,
    RateControlMode, RealH264Encoder,
};
use crate::media_pipeline::hardware_decode::Av1VideoDecoder;
use crate::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use crate::media_pipeline::mp4::{
    read_sample, read_tracks, write_esds_aac, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer,
};
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::profile::Colour;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::media_pipeline::SourceKind;
use crate::memory_budget::{BudgetConfig, BudgetPolicy, DispatchLease, ResourceMode};
use crate::screen_capture::frame::{col_black_ratio, row_black_ratio, Frame, Rect};
use crate::screen_capture::upscale::{bgra_to_rgb24, rgb24_to_bgra};
use disc_os_ffi::capture_devices::{
    enumerate_monitors, enumerate_windows, CaptureRect, MonitorInfo, WindowInfo,
};

pub type R<T> = Result<T, String>;

/// The operation name, as the catalog, the CLI flag and the RPC tool carry it.
pub const OPERATION: &str = "universal_auto_capture";

/// Safe operational upper bounds that prevent integer overflow in frame-count,
/// millisecond-clock, and media-timescale calculations.
pub const MAX_FPS: u32 = 1_000;
pub const MAX_DURATION_SECONDS: u32 = u32::MAX / 1_000;
pub const MAX_OUTPUT_HEIGHT: u32 = 16_384;
pub const MAX_BITRATE_KBPS: u32 = 1_000_000;
pub const MAX_KEYFRAME_INTERVAL_SECONDS: u32 = 600;
pub const MIN_AUDIO_BITRATE_KBPS: u32 = 16;
pub const MAX_AUDIO_BITRATE_KBPS: u32 = 2_304;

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
pub const CONTENT_START_STREAK_KEY: &str = "cap.universal_auto.content_start_streak";
pub const CONTENT_END_STREAK_KEY: &str = "cap.universal_auto.content_end_streak";
pub const STOP_AFTER_SECONDS_KEY: &str = "cap.universal_auto.stop_after_seconds";
pub const DURATION_SECONDS_KEY: &str = "cap.universal_auto.duration_seconds";
pub const MOTION_THRESHOLD_KEY: &str = "cap.universal_auto.motion_threshold";
pub const SILENCE_THRESHOLD_DB_KEY: &str = "cap.universal_auto.silence_threshold_db";
pub const CODEC_KEY: &str = "cap.universal_auto.codec";
pub const CONTAINER_KEY: &str = "cap.universal_auto.container";
pub const RATE_CONTROL_KEY: &str = "cap.universal_auto.rate_control";
pub const KEYFRAME_INTERVAL_SECONDS_KEY: &str = "cap.universal_auto.keyframe_interval_seconds";
pub const AUDIO_BITRATE_KBPS_KEY: &str = "cap.universal_auto.audio_bitrate_kbps";
pub const ACCELERATORS_KEY: &str = "cap.universal_auto.accelerators";

/// Every field the plan action accepts.
pub const PLAN_FIELDS: [&str; 31] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "bitrate_kbps",
    "codec",
    "container",
    "rate_control",
    "keyframe_interval_seconds",
    "audio_bitrate_kbps",
    "resource_profile",
    "accelerators",
    "workers",
    "queue_depth",
    "lookahead",
    "black_luma",
    "min_area_fraction",
    "motion_threshold",
    "silence_threshold_db",
    "content_start_streak",
    "content_end_streak",
    "stop_after_seconds",
    "duration_seconds",
    "auto_start",
    "auto_stop",
    "auto_crop",
    "auto_upscale",
];

/// Every field the capture action accepts: the plan fields plus the output
/// path, the recording limits and the manual crop insets.
pub const CAPTURE_FIELDS: [&str; 37] = [
    "action",
    "mode",
    "source",
    "monitor",
    "window",
    "region",
    "fps",
    "output_height",
    "bitrate_kbps",
    "codec",
    "container",
    "rate_control",
    "keyframe_interval_seconds",
    "audio_bitrate_kbps",
    "resource_profile",
    "accelerators",
    "workers",
    "queue_depth",
    "lookahead",
    "black_luma",
    "min_area_fraction",
    "motion_threshold",
    "silence_threshold_db",
    "content_start_streak",
    "content_end_streak",
    "stop_after_seconds",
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

    /// Compute runtime memory mode corresponding to this resource profile.
    pub fn compute_memory_mode(self) -> disc_os_ffi::compute::ComputeMemoryMode {
        match self {
            ResourceProfile::Standard => disc_os_ffi::compute::ComputeMemoryMode::Standard,
            ResourceProfile::Performance => disc_os_ffi::compute::ComputeMemoryMode::Performance,
            ResourceProfile::Yolo => disc_os_ffi::compute::ComputeMemoryMode::Yolo,
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime output format & hardware accelerator policies (R4 / R16 / R20)
// ---------------------------------------------------------------------------

/// Runtime-configurable output video codec.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputCodec {
    #[default]
    H264,
    Hevc,
    Av1,
}

impl OutputCodec {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "h264" | "avc" => Ok(OutputCodec::H264),
            "hevc" | "h265" => Ok(OutputCodec::Hevc),
            "av1" => Ok(OutputCodec::Av1),
            other => Err(format!(
                "Unknown codec {other:?}; expected h264, hevc or av1"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            OutputCodec::H264 => "h264",
            OutputCodec::Hevc => "hevc",
            OutputCodec::Av1 => "av1",
        }
    }
}

/// Runtime-configurable output container format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputContainer {
    #[default]
    Mp4,
    Mkv,
    Mov,
}

impl OutputContainer {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mp4" => Ok(OutputContainer::Mp4),
            "mkv" | "matroska" => Ok(OutputContainer::Mkv),
            "mov" | "quicktime" => Ok(OutputContainer::Mov),
            other => Err(format!(
                "Unknown container {other:?}; expected mp4, mkv or mov"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            OutputContainer::Mp4 => "mp4",
            OutputContainer::Mkv => "mkv",
            OutputContainer::Mov => "mov",
        }
    }
}

/// Runtime-configurable encoder rate-control mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputRateControl {
    #[default]
    Cbr,
    Vbr,
    Crf,
    Cqp,
    Lossless,
}

impl OutputRateControl {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "cbr" => Ok(OutputRateControl::Cbr),
            "vbr" => Ok(OutputRateControl::Vbr),
            "crf" => Ok(OutputRateControl::Crf),
            "cqp" => Ok(OutputRateControl::Cqp),
            "lossless" => Ok(OutputRateControl::Lossless),
            other => Err(format!(
                "Unknown rate_control {other:?}; expected cbr, vbr, crf, cqp or lossless"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            OutputRateControl::Cbr => "cbr",
            OutputRateControl::Vbr => "vbr",
            OutputRateControl::Crf => "crf",
            OutputRateControl::Cqp => "cqp",
            OutputRateControl::Lossless => "lossless",
        }
    }

    pub fn to_encoder_mode(self) -> RateControlMode {
        match self {
            OutputRateControl::Cbr => RateControlMode::Cbr,
            OutputRateControl::Vbr => RateControlMode::Vbr,
            OutputRateControl::Crf => RateControlMode::Crf { crf: 21 },
            OutputRateControl::Cqp => RateControlMode::Cqp { qp: 22 },
            OutputRateControl::Lossless => RateControlMode::Lossless,
        }
    }

    pub fn av1_base_q_idx(self, bitrate_kbps: u64, width: u32, height: u32, fps: u32) -> u8 {
        match self {
            OutputRateControl::Lossless => 0,
            OutputRateControl::Cqp => 64,
            OutputRateControl::Crf => 56,
            OutputRateControl::Cbr | OutputRateControl::Vbr => {
                let bpp = (bitrate_kbps as f64 * 1000.0)
                    / (f64::from(width.max(1)) * f64::from(height.max(1)) * f64::from(fps.max(1)));
                if bpp >= 0.45 {
                    28
                } else if bpp >= 0.20 {
                    52
                } else if bpp >= 0.08 {
                    84
                } else {
                    124
                }
            }
        }
    }
}

/// Runtime output encoding parameters resolved from settings under request overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputFormatOverrides {
    pub codec: OutputCodec,
    pub container: OutputContainer,
    pub rate_control: OutputRateControl,
    pub keyframe_interval_seconds: u32,
    pub audio_bitrate_kbps: u32,
}

impl Default for OutputFormatOverrides {
    fn default() -> Self {
        Self {
            codec: OutputCodec::H264,
            container: OutputContainer::Mp4,
            rate_control: OutputRateControl::Cbr,
            keyframe_interval_seconds: 2,
            audio_bitrate_kbps: 192,
        }
    }
}

/// Hardware accelerator scheduling policy (R4 / R20).
///
/// `Auto` is the default: every discovered, compatible GPU, NPU, and hardware
/// media accelerator is probed, measured, and scheduled by default without
/// requiring opt-in, with truthful deterministic multicore CPU fallback.
/// `Cpu` allows the operator to explicitly disable hardware accelerators.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcceleratorPolicy {
    #[default]
    Auto,
    Cpu,
    Gpu,
    Npu,
    Media,
}

impl AcceleratorPolicy {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(AcceleratorPolicy::Auto),
            "cpu" => Ok(AcceleratorPolicy::Cpu),
            "gpu" => Ok(AcceleratorPolicy::Gpu),
            "npu" => Ok(AcceleratorPolicy::Npu),
            "media" => Ok(AcceleratorPolicy::Media),
            other => Err(format!(
                "Unknown accelerators policy {other:?}; expected auto, cpu, gpu, npu or media"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            AcceleratorPolicy::Auto => "auto",
            AcceleratorPolicy::Cpu => "cpu",
            AcceleratorPolicy::Gpu => "gpu",
            AcceleratorPolicy::Npu => "npu",
            AcceleratorPolicy::Media => "media",
        }
    }

    pub fn allows_hardware(self) -> bool {
        self != AcceleratorPolicy::Cpu
    }

    pub fn allows_gpu(self) -> bool {
        matches!(self, AcceleratorPolicy::Auto | AcceleratorPolicy::Gpu)
    }

    pub fn allows_npu(self) -> bool {
        matches!(self, AcceleratorPolicy::Auto | AcceleratorPolicy::Npu)
    }

    pub fn allows_media(self) -> bool {
        matches!(self, AcceleratorPolicy::Auto | AcceleratorPolicy::Media)
    }
}

/// Discovered compute and media hardware inventory on the active host.
#[derive(Clone, Debug)]
pub struct AcceleratorInventory {
    pub policy: AcceleratorPolicy,
    pub compute_devices: Vec<Value>,
    pub media_encoders: Vec<Value>,
    pub cpu_simd: Vec<&'static str>,
    pub gpu_available: bool,
    pub npu_available: bool,
    pub media_encoder_available: bool,
    pub unified_memory: bool,
    pub gpu_detail: String,
    pub npu_detail: String,
}

impl AcceleratorInventory {
    pub fn discover(policy: AcceleratorPolicy) -> Self {
        let report =
            disc_os_ffi::compute::cached_probe().unwrap_or_else(disc_os_ffi::compute::probe);
        let unified_memory = report.devices.iter().any(|dev| dev.unified);
        let compute_devices: Vec<Value> = report
            .devices
            .iter()
            .map(|dev| {
                json!({
                    "id": dev.id,
                    "name": dev.name,
                    "backend": dev.backend,
                    "dedicated_bytes": dev.dedicated_bytes,
                    "shared_bytes": dev.shared_bytes,
                    "available_bytes": dev.available_bytes,
                    "unified_memory": dev.unified,
                })
            })
            .collect();
        let gpu_available = report.gpu.is_ok();
        let npu_available = report.npu.is_ok();
        let gpu_detail = match &report.gpu {
            Ok(s) | Err(s) => s.clone(),
        };
        let npu_detail = match &report.npu {
            Ok(s) | Err(s) => s.clone(),
        };

        let mut media_encoders = Vec::new();
        #[cfg(target_os = "linux")]
        {
            for fam in disc_os_ffi::media_linux::encoder_families() {
                let codec = match fam.codec {
                    disc_os_ffi::media_linux::VideoCodec::H264 => "h264",
                    disc_os_ffi::media_linux::VideoCodec::Hevc => "hevc",
                    disc_os_ffi::media_linux::VideoCodec::Av1 => "av1",
                };
                let pixel_format = match fam.pixel_format {
                    disc_os_ffi::media_linux::PixelFormat::Nv12 => "nv12",
                    disc_os_ffi::media_linux::PixelFormat::P010 => "p010",
                };
                let interface = fam.interface.neutral_label();
                media_encoders.push(json!({
                    "codec": codec,
                    "pixel_format": pixel_format,
                    "interface": interface,
                }));
            }
        }
        let media_encoder_available = !media_encoders.is_empty();
        let cpu_simd = crate::hw_matrix::detect_cpu_simd_features();

        Self {
            policy,
            compute_devices,
            media_encoders,
            cpu_simd,
            gpu_available,
            npu_available,
            media_encoder_available,
            unified_memory,
            gpu_detail,
            npu_detail,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "policy": self.policy.name(),
            "enabled": self.policy.allows_hardware(),
            "unified_memory": self.unified_memory,
            "cpu_simd": self.cpu_simd,
            "gpu_available": self.gpu_available,
            "npu_available": self.npu_available,
            "media_encoder_available": self.media_encoder_available,
            "gpu_detail": self.gpu_detail,
            "npu_detail": self.npu_detail,
            "compute_devices": self.compute_devices,
            "media_encoders": self.media_encoders,
        })
    }
}

/// Verified compute accelerator selected after a real measured self-test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VerifiedComputeBackend {
    Cpu,
    Gpu,
    Npu,
}

impl VerifiedComputeBackend {
    fn verify(
        inventory: &AcceleratorInventory,
        policy: AcceleratorPolicy,
        fallbacks: &mut Vec<String>,
    ) -> Self {
        if !policy.allows_hardware() {
            fallbacks.push("Hardware accelerators disabled by explicit cpu policy".to_owned());
            return VerifiedComputeBackend::Cpu;
        }
        // Build an 8x8 test gradient plane and a 3x3 identity convolution kernel
        // to measure real execution and numerical equivalence before scheduling.
        let mut test_plane = vec![0.0f32; 64];
        for (i, slot) in test_plane.iter_mut().enumerate() {
            *slot = (i as f32) / 63.0;
        }
        let identity = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];

        let try_backend = |is_npu: bool, label: &str, fallbacks: &mut Vec<String>| -> bool {
            match disc_os_ffi::compute::convolve(is_npu, &test_plane, 8, 8, 1, 1, &identity) {
                Ok(out) if out.len() == test_plane.len() => {
                    let max_err = out
                        .iter()
                        .zip(test_plane.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    if max_err.is_finite() && max_err <= 1e-2 {
                        true
                    } else {
                        fallbacks.push(format!(
                            "{label} self-test numerical drift ({max_err:.4}); falling back to multicore CPU"
                        ));
                        false
                    }
                }
                Ok(_) => {
                    fallbacks.push(format!(
                        "{label} self-test output size mismatch; falling back to multicore CPU"
                    ));
                    false
                }
                Err(err) => {
                    fallbacks.push(format!(
                        "{label} compute unavailable ({err}); falling back to multicore CPU"
                    ));
                    false
                }
            }
        };

        if policy.allows_npu() && inventory.npu_available {
            if try_backend(true, "NPU", fallbacks) {
                return VerifiedComputeBackend::Npu;
            }
        } else if policy == AcceleratorPolicy::Npu && !inventory.npu_available {
            fallbacks.push(format!(
                "NPU not discovered ({}); falling back to multicore CPU",
                inventory.npu_detail
            ));
        }
        if policy.allows_gpu() && inventory.gpu_available {
            if try_backend(false, "GPU", fallbacks) {
                return VerifiedComputeBackend::Gpu;
            }
        } else if policy == AcceleratorPolicy::Gpu && !inventory.gpu_available {
            fallbacks.push(format!(
                "GPU not discovered ({}); falling back to multicore CPU",
                inventory.gpu_detail
            ));
        }
        if policy == AcceleratorPolicy::Auto && !inventory.gpu_available && !inventory.npu_available
        {
            fallbacks.push(
                "No compatible GPU/NPU compute device active on host; using multicore CPU baseline"
                    .to_owned(),
            );
        }
        VerifiedComputeBackend::Cpu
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

/// Compute the RMS audio level in dBFS for a slice of normalized PCM samples.
///
/// Returns `None` when the slice is empty (meaning no audio sample window was
/// supplied), `-180.0` for digital silence (which is above the `-199.0`
/// no-audio sentinel so silence automation genuinely observes it), and
/// `20 * log10(rms)` clamped to `[-180.0, 0.0]` otherwise.
pub fn pcm_rms_dbfs(samples: &[f32]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = if s.is_finite() { f64::from(s) } else { 0.0 };
        sum_sq += v * v;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-9 {
        Some(-180.0)
    } else {
        Some((20.0 * rms.log10()).clamp(-180.0, 0.0) as f32)
    }
}

/// Read one frame as a signal together with its measured audio RMS level in
/// dBFS (`None` when the source carries no audio).
pub fn frame_signal_with_audio(
    frame: &Frame,
    previous: Option<&Frame>,
    scan: &BarScan,
    audio_rms_db: Option<f32>,
) -> FrameSignal {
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
        audio_rms: audio_rms_db.unwrap_or(-200.0),
    }
}

/// Read one frame as a signal without an audio window (`audio_rms = -200.0`).
pub fn frame_signal(frame: &Frame, previous: Option<&Frame>, scan: &BarScan) -> FrameSignal {
    frame_signal_with_audio(frame, previous, scan, None)
}

/// True when a signal's audio reads as silence against an explicit threshold
/// in dBFS. A frame with no audio (`audio_rms <= -199.0`) never reads as
/// silence, so a genuinely video-only source cannot trigger the audio gate.
pub fn audio_is_silent_at(signal: &FrameSignal, threshold_db: f32) -> bool {
    signal.audio_rms > -199.0 && signal.audio_rms <= threshold_db
}

/// True when a signal's audio reads as silence against the default threshold.
pub fn audio_is_silent(signal: &FrameSignal) -> bool {
    audio_is_silent_at(signal, SILENCE_FLOOR_DB)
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
            total += (cur.bgra[index + channel] as i32 - prev.bgra[index + channel] as i32)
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
    /// Audio RMS floor in dBFS below which audio counts as silence.
    pub silence_threshold_db: f32,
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
            silence_threshold_db: SILENCE_FLOOR_DB,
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
        self.idle_streak = if signal.content {
            0
        } else {
            self.idle_streak + 1
        };
        self.silent_streak = if audio_is_silent_at(signal, self.policy.silence_threshold_db) {
            self.silent_streak + 1
        } else {
            0
        };

        let limit = self.policy.stop_after_seconds;
        if limit > 0 && pts_ms.saturating_sub(self.started_at_ms) >= u64::from(limit) * 1000 {
            self.running = false;
            events.push(AutomationEvent::Stopped(StopCause::DurationLimit));
            return events;
        }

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
    let content_term = if activity >= 0.0 {
        activity * 0.20
    } else {
        0.0
    };
    area_term + aspect_term + on_monitor_term + content_term
}

/// Score one monitor candidate.
fn score_monitor(monitor: &MonitorInfo, activity: f32) -> f32 {
    let primary_term = if monitor.primary { 0.30 } else { 0.0 };
    let content_term = if activity >= 0.0 {
        activity * 0.70
    } else {
        0.0
    };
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
            monitor_rect: monitor.map(|m| rect_of(&m.bounds)).unwrap_or(rect),
            scale_percent: monitor.map(|m| m.scale_percent).unwrap_or(100),
        };
        if best
            .as_ref()
            .map(|b| candidate.score > b.score)
            .unwrap_or(true)
        {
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
        if best
            .as_ref()
            .map(|b| candidate.score > b.score)
            .unwrap_or(true)
        {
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
    monitors.iter().find(|m| m.id == id).or_else(|| {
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
    Rect::new(
        bounds.x.max(0),
        bounds.y.max(0),
        bounds.width,
        bounds.height,
    )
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

/// The broadcast minimum-standard bitrate ladder in kbps at 30 fps, scaled by
/// the raster's pixel count and the frame rate.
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

/// The output the capture writes: a constant-frame-rate recording in the
/// configured container, codec, rate control, keyframe interval, audio
/// bitrate, and raster, shaped by the active resource profile.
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
    /// The output container (`mp4`, `mkv`, `mov`).
    pub container: &'static str,
    /// The output video codec (`h264`, `hevc`, `av1`).
    pub codec: &'static str,
    /// The rate control mode (`cbr`, `vbr`, `crf`, `cqp`, `lossless`).
    pub rate_control: &'static str,
    /// The video bitrate in kbps (ladder floor or explicit override).
    pub bitrate_kbps: u64,
    /// The computed ladder bitrate floor in kbps before any explicit override.
    pub ladder_bitrate_kbps: u64,
    /// True when the caller supplied an explicit `bitrate_kbps` override.
    pub bitrate_overridden: bool,
    /// The keyframe interval in seconds.
    pub keyframe_interval_seconds: u32,
    /// The audio track encoding bitrate in kbps.
    pub audio_bitrate_kbps: u32,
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
            "audio_bitrate_kbps": self.audio_bitrate_kbps,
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

/// Build the output plan for one measured picture with full runtime format and
/// resource controls.
#[allow(clippy::too_many_arguments)]
pub fn build_output_plan_with_format(
    content: (u32, u32),
    fps: u32,
    profile: ResourceProfile,
    auto_upscale: bool,
    height_override: Option<u32>,
    bitrate_override: Option<u32>,
    resources: ResourceOverrides,
    format: OutputFormatOverrides,
) -> R<OutputPlan> {
    let (content_width, content_height) = content;
    if content_width == 0 || content_height == 0 {
        return Err("The measured picture is empty".to_owned());
    }
    if fps == 0 || fps > MAX_FPS {
        return Err(format!(
            "The frame rate {fps} is out of range; expected 1..={MAX_FPS}"
        ));
    }
    if format.keyframe_interval_seconds == 0
        || format.keyframe_interval_seconds > MAX_KEYFRAME_INTERVAL_SECONDS
    {
        return Err(format!(
            "The keyframe_interval_seconds {} is out of range; expected 1..={MAX_KEYFRAME_INTERVAL_SECONDS}",
            format.keyframe_interval_seconds
        ));
    }
    if fps.checked_mul(format.keyframe_interval_seconds).is_none() {
        return Err("keyframe_interval_seconds multiplied by fps overflows".to_owned());
    }
    if !(MIN_AUDIO_BITRATE_KBPS..=MAX_AUDIO_BITRATE_KBPS).contains(&format.audio_bitrate_kbps) {
        return Err(format!(
            "The audio_bitrate_kbps {} is out of range; expected {MIN_AUDIO_BITRATE_KBPS}..={MAX_AUDIO_BITRATE_KBPS}",
            format.audio_bitrate_kbps
        ));
    }
    if let Some(wanted) = height_override {
        if wanted > MAX_OUTPUT_HEIGHT {
            return Err(format!(
                "The output_height {wanted} exceeds the maximum supported height {MAX_OUTPUT_HEIGHT}"
            ));
        }
    }
    if let Some(kbps) = bitrate_override {
        if kbps > MAX_BITRATE_KBPS {
            return Err(format!(
                "The bitrate_kbps {kbps} exceeds the maximum supported bitrate {MAX_BITRATE_KBPS}"
            ));
        }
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
            .unwrap_or_else(|| content_height.next_power_of_two().min(MAX_OUTPUT_HEIGHT)),
        None => content_height,
    };
    let mut height = height.max(2) & !1;
    let mut width = if height_override.is_none() && !auto_upscale {
        content_width.max(2) & !1
    } else {
        let scaled = f64::from(content_width) * f64::from(height) / f64::from(content_height);
        if !scaled.is_finite() || scaled > f64::from(MAX_OUTPUT_HEIGHT * 2) {
            return Err("Computed output width exceeds supported encoder raster limits".to_owned());
        }
        (((scaled / 2.0).round()) as u32) * 2
    }
    .max(2);
    // AV1 superblock coding requires multiples of 16; align upward so the
    // output never downscales or crops the measured picture.
    if format.codec == OutputCodec::Av1 {
        width = ((width + 15) & !15).max(16);
        height = ((height + 15) & !15).max(16);
    }
    if width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .is_none()
    {
        return Err(format!(
            "Output raster {width}x{height} overflows pixel buffer size"
        ));
    }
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
        container: format.container.name(),
        codec: format.codec.name(),
        rate_control: format.rate_control.name(),
        bitrate_kbps,
        ladder_bitrate_kbps: ladder,
        bitrate_overridden,
        keyframe_interval_seconds: format.keyframe_interval_seconds,
        audio_bitrate_kbps: format.audio_bitrate_kbps,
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

/// Build the output plan for one measured picture using default codec/container
/// format settings.
pub fn build_output_plan(
    content: (u32, u32),
    fps: u32,
    profile: ResourceProfile,
    auto_upscale: bool,
    height_override: Option<u32>,
    bitrate_override: Option<u32>,
    resources: ResourceOverrides,
) -> R<OutputPlan> {
    build_output_plan_with_format(
        content,
        fps,
        profile,
        auto_upscale,
        height_override,
        bitrate_override,
        resources,
        OutputFormatOverrides::default(),
    )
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
            width,
            height,
            bgra,
        } = grab_frame(&self.rect)?;
        Frame::from_bgra(width, height, pts_ms, bgra)
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The frame budget the plan action spends measuring the source.
const MEASURE_FRAMES: usize = 8;

/// Resolved capture duration / frame limit policy.
///
/// There is no hardcoded live capture ceiling (R16): duration is runtime-
/// configurable through CLI, RPC, settings (`cap.universal_auto.duration_seconds`
/// and `cap.universal_auto.stop_after_seconds`), and UI, and remains unbounded
/// when unconfigured, under YOLO, or when governed by explicit `stop_after_seconds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCaptureLimit {
    /// Hard frame limit for the capture loop, or `None` when unbounded.
    pub frame_limit: Option<u64>,
    /// Effective fixed duration limit in seconds (`0` when unbounded).
    pub duration_seconds: u32,
    /// Origin of the active limit (`"max_frames"`, `"duration_seconds"`,
    /// `"settings_duration_seconds"`, `"stop_after_seconds"`,
    /// `"yolo_unbounded"`, or `"unbounded"`).
    pub source: &'static str,
    /// True when no fixed frame/duration cap truncates the capture loop.
    pub unbounded: bool,
}

impl ResolvedCaptureLimit {
    pub fn to_json(self) -> Value {
        json!({
            "frame_limit": self.frame_limit,
            "duration_seconds": self.duration_seconds,
            "source": self.source,
            "unbounded": self.unbounded,
        })
    }
}

/// Resolve the active capture duration / frame limit without any artificial
/// live capture ceiling (R16).
pub fn resolve_capture_limit(
    profile: ResourceProfile,
    fps: u32,
    max_frames: Option<u32>,
    request_duration_seconds: Option<u32>,
    saved_duration_seconds: u32,
    stop_after_seconds: u32,
) -> R<ResolvedCaptureLimit> {
    if let Some(mf) = max_frames {
        return Ok(ResolvedCaptureLimit {
            frame_limit: Some(u64::from(mf)),
            duration_seconds: 0,
            source: "max_frames",
            unbounded: false,
        });
    }
    if let Some(seconds) = request_duration_seconds {
        if seconds == 0 {
            let source = if stop_after_seconds > 0 {
                "stop_after_seconds"
            } else if profile == ResourceProfile::Yolo {
                "yolo_unbounded"
            } else {
                "unbounded"
            };
            return Ok(ResolvedCaptureLimit {
                frame_limit: None,
                duration_seconds: 0,
                source,
                unbounded: true,
            });
        }
        validate_duration_seconds("duration_seconds", seconds, fps)?;
        let frames_limit = seconds.checked_mul(fps).ok_or_else(|| {
            format!("The duration_seconds value {seconds} multiplied by fps {fps} overflows")
        })?;
        return Ok(ResolvedCaptureLimit {
            frame_limit: Some(u64::from(frames_limit)),
            duration_seconds: seconds,
            source: "duration_seconds",
            unbounded: false,
        });
    }
    if profile == ResourceProfile::Yolo {
        return Ok(ResolvedCaptureLimit {
            frame_limit: None,
            duration_seconds: 0,
            source: if stop_after_seconds > 0 {
                "stop_after_seconds"
            } else {
                "yolo_unbounded"
            },
            unbounded: true,
        });
    }
    if stop_after_seconds > 0 {
        return Ok(ResolvedCaptureLimit {
            frame_limit: None,
            duration_seconds: 0,
            source: "stop_after_seconds",
            unbounded: true,
        });
    }
    if saved_duration_seconds > 0 {
        validate_duration_seconds("duration_seconds", saved_duration_seconds, fps)?;
        let frames_limit = saved_duration_seconds.checked_mul(fps).ok_or_else(|| {
            format!(
                "The duration_seconds setting value {saved_duration_seconds} multiplied by fps {fps} overflows"
            )
        })?;
        return Ok(ResolvedCaptureLimit {
            frame_limit: Some(u64::from(frames_limit)),
            duration_seconds: saved_duration_seconds,
            source: "settings_duration_seconds",
            unbounded: false,
        });
    }
    Ok(ResolvedCaptureLimit {
        frame_limit: None,
        duration_seconds: 0,
        source: "unbounded",
        unbounded: true,
    })
}

/// Read the saved default `cap.universal_auto.duration_seconds` from the
/// settings registry (`0` = unbounded).
fn saved_duration_seconds() -> u32 {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_int(DURATION_SECONDS_KEY).ok())
        .and_then(|value| u32::try_from(value).ok())
        .unwrap_or(0)
}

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

/// Read one field of a request as a positive 32-bit integer; None when absent.
///
/// Rejects zero, negative/fractional values, and any unsigned 64-bit value
/// above `u32::MAX` instead of narrowing/wrapping.
fn field_positive(fields: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The {key} field must be a positive integer"))?;
            if number == 0 {
                return Err(format!("The {key} field must be positive"));
            }
            let narrowed = u32::try_from(number).map_err(|_| {
                format!(
                    "The {key} field value {number} exceeds the maximum supported value {}",
                    u32::MAX
                )
            })?;
            Ok(Some(narrowed))
        }
    }
}

/// Read one field of a request as a non-negative 32-bit integer; None when absent.
///
/// Rejects negative/fractional values and any unsigned 64-bit value above
/// `u32::MAX` instead of clamping or wrapping.
fn field_non_negative(fields: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The {key} field must be a non-negative integer"))?;
            let narrowed = u32::try_from(number).map_err(|_| {
                format!(
                    "The {key} field value {number} exceeds the maximum supported value {}",
                    u32::MAX
                )
            })?;
            Ok(Some(narrowed))
        }
    }
}

/// Read one field of a request as a finite fraction in `[0.0, 1.0]`; None when absent.
fn field_fraction(fields: &Map<String, Value>, key: &str) -> R<Option<f32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("The {key} field must be a number"))?;
            if !number.is_finite() || !(0.0..=1.0).contains(&number) {
                return Err(format!(
                    "The {key} field value {number} must be between 0.0 and 1.0"
                ));
            }
            Ok(Some(number as f32))
        }
    }
}

/// Read one field of a request as a finite floating-point number within `[min, max]`.
fn field_finite_f32(fields: &Map<String, Value>, key: &str, min: f64, max: f64) -> R<Option<f32>> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("The {key} field must be a number"))?;
            if !number.is_finite() || !(min..=max).contains(&number) {
                return Err(format!(
                    "The {key} field value {number} must be between {min} and {max}"
                ));
            }
            Ok(Some(number as f32))
        }
    }
}

/// Validate a frame rate against safe clock/timescale bounds.
fn validate_fps(fps: u32) -> R<u32> {
    if fps == 0 || fps > MAX_FPS {
        return Err(format!(
            "The fps value {fps} is out of range; expected 1..={MAX_FPS}"
        ));
    }
    Ok(fps)
}

/// Validate a duration in seconds against millisecond clock and frame-count
/// overflow bounds (`seconds * 1000` and `seconds * fps` must both fit in u32).
fn validate_duration_seconds(key: &str, seconds: u32, fps: u32) -> R<u32> {
    if seconds > MAX_DURATION_SECONDS || seconds.checked_mul(1000).is_none() {
        return Err(format!(
            "The {key} value {seconds} exceeds the maximum supported duration {MAX_DURATION_SECONDS} seconds"
        ));
    }
    seconds.checked_mul(fps).ok_or_else(|| {
        format!(
            "The {key} value {seconds} multiplied by fps {fps} overflows the maximum frame count"
        )
    })?;
    Ok(seconds)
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
    if numbers[0] < 0 || numbers[1] < 0 {
        return Err("The region coordinates must be non-negative".to_owned());
    }
    if numbers[2] <= 0 || numbers[3] <= 0 {
        return Err("The region must carry positive extents".to_owned());
    }
    let x = i32::try_from(numbers[0])
        .map_err(|_| "The region x coordinate exceeds supported range".to_owned())?;
    let y = i32::try_from(numbers[1])
        .map_err(|_| "The region y coordinate exceeds supported range".to_owned())?;
    let width = u32::try_from(numbers[2])
        .map_err(|_| "The region width exceeds supported range".to_owned())?;
    let height = u32::try_from(numbers[3])
        .map_err(|_| "The region height exceeds supported range".to_owned())?;
    Ok(Rect::new(x, y, width, height))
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
    if let Ok(value) = registry.get_float(MOTION_THRESHOLD_KEY) {
        policy.motion_threshold = value as f32;
    }
    if let Ok(value) = registry.get_float(SILENCE_THRESHOLD_DB_KEY) {
        policy.silence_threshold_db = value as f32;
    }
    if let Ok(value) = registry.get_int(CONTENT_START_STREAK_KEY) {
        if let Ok(v) = u32::try_from(value) {
            if v > 0 {
                policy.content_start_streak = v;
            }
        }
    }
    if let Ok(value) = registry.get_int(CONTENT_END_STREAK_KEY) {
        if let Ok(v) = u32::try_from(value) {
            if v > 0 {
                policy.content_end_streak = v;
            }
        }
    }
    if let Ok(value) = registry.get_int(STOP_AFTER_SECONDS_KEY) {
        if let Ok(v) = u32::try_from(value) {
            policy.stop_after_seconds = v;
        }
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
        if number > 255 {
            return Err(format!(
                "The black_luma field value {number} exceeds the maximum luma 255"
            ));
        }
        policy.black_luma = number as u8;
    }
    if let Some(value) = field_fraction(fields, "min_area_fraction")? {
        policy.min_area_fraction = value;
    }
    if let Some(value) = field_fraction(fields, "motion_threshold")? {
        policy.motion_threshold = value;
    }
    if let Some(value) = field_finite_f32(fields, "silence_threshold_db", -120.0, 0.0)? {
        policy.silence_threshold_db = value;
    }
    if let Some(value) = field_positive(fields, "content_start_streak")? {
        policy.content_start_streak = value;
    }
    if let Some(value) = field_positive(fields, "content_end_streak")? {
        policy.content_end_streak = value;
    }
    if let Some(value) = field_non_negative(fields, "stop_after_seconds")? {
        policy.stop_after_seconds = value;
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

/// Runtime accelerator policy resolved from saved settings under explicit
/// request field (`accelerators`), defaulting to `Auto` (hardware enabled by
/// default without opt-in).
fn accelerator_policy_for(fields: &Map<String, Value>) -> R<AcceleratorPolicy> {
    if let Some(text) = field_text(fields, "accelerators")? {
        return AcceleratorPolicy::parse(&text);
    }
    match crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_text(ACCELERATORS_KEY).ok())
        .filter(|text| !text.trim().is_empty())
    {
        Some(text) => AcceleratorPolicy::parse(&text),
        None => Ok(AcceleratorPolicy::Auto),
    }
}

/// Runtime output format overrides resolved from saved settings under explicit
/// request fields (`codec`, `container`, `rate_control`,
/// `keyframe_interval_seconds`, `audio_bitrate_kbps`).
fn output_format_for(fields: &Map<String, Value>) -> R<OutputFormatOverrides> {
    let mut format = OutputFormatOverrides::default();
    if let Ok(registry) = crate::engine_cli::runtime_settings() {
        if let Ok(text) = registry.get_text(CODEC_KEY) {
            if !text.trim().is_empty() {
                format.codec = OutputCodec::parse(&text)?;
            }
        }
        if let Ok(text) = registry.get_text(CONTAINER_KEY) {
            if !text.trim().is_empty() {
                format.container = OutputContainer::parse(&text)?;
            }
        }
        if let Ok(text) = registry.get_text(RATE_CONTROL_KEY) {
            if !text.trim().is_empty() {
                format.rate_control = OutputRateControl::parse(&text)?;
            }
        }
        if let Ok(v) = registry.get_int(KEYFRAME_INTERVAL_SECONDS_KEY) {
            if let Ok(u) = u32::try_from(v) {
                if u > 0 {
                    format.keyframe_interval_seconds = u;
                }
            }
        }
        if let Ok(v) = registry.get_int(AUDIO_BITRATE_KBPS_KEY) {
            if let Ok(u) = u32::try_from(v) {
                if u > 0 {
                    format.audio_bitrate_kbps = u;
                }
            }
        }
    }
    if let Some(text) = field_text(fields, "codec")? {
        format.codec = OutputCodec::parse(&text)?;
    }
    if let Some(text) = field_text(fields, "container")? {
        format.container = OutputContainer::parse(&text)?;
    }
    if let Some(text) = field_text(fields, "rate_control")? {
        format.rate_control = OutputRateControl::parse(&text)?;
    }
    if let Some(v) = field_positive(fields, "keyframe_interval_seconds")? {
        format.keyframe_interval_seconds = v;
    }
    if let Some(v) = field_positive(fields, "audio_bitrate_kbps")? {
        format.audio_bitrate_kbps = v;
    }
    if format.keyframe_interval_seconds == 0
        || format.keyframe_interval_seconds > MAX_KEYFRAME_INTERVAL_SECONDS
    {
        return Err(format!(
            "The keyframe_interval_seconds value {} is out of range; expected 1..={MAX_KEYFRAME_INTERVAL_SECONDS}",
            format.keyframe_interval_seconds
        ));
    }
    if !(MIN_AUDIO_BITRATE_KBPS..=MAX_AUDIO_BITRATE_KBPS).contains(&format.audio_bitrate_kbps) {
        return Err(format!(
            "The audio_bitrate_kbps value {} is out of range; expected {MIN_AUDIO_BITRATE_KBPS}..={MAX_AUDIO_BITRATE_KBPS}",
            format.audio_bitrate_kbps
        ));
    }
    Ok(format)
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
        return (
            BarInsets::default(),
            BarInsets::default(),
            BarInsets::default(),
        );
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
/// source format label, detected source frame rate, and optional memory lease
/// covering the measured capture frames when a budget is active.
fn open_and_measure_budgeted(
    source: Option<&Path>,
    spec: &TargetSpec,
    policy: &AutomationPolicy,
    budget: Option<(&BudgetPolicy, bool)>,
) -> R<(
    Vec<Frame>,
    Option<LockedTarget>,
    Option<SourceDecoder>,
    Option<&'static str>,
    u32,
    Vec<DispatchLease>,
)> {
    let scan = policy.bar_scan();
    let mut leases = Vec::new();
    let reserve_frame = |frame: &Frame, leases: &mut Vec<DispatchLease>| -> R<()> {
        if let Some((policy_budget, is_yolo)) = budget {
            if !is_yolo {
                let frame_bytes = u64::from(frame.width)
                    .saturating_mul(u64::from(frame.height))
                    .saturating_mul(4);
                let lease =
                    crate::memory_budget::reserve_dispatch(policy_budget, frame_bytes, None)
                        .map_err(|err| {
                            format!(
                                "Measurement capture frame ({}x{}, {frame_bytes} bytes) exceeds active memory budget: {err}",
                                frame.width, frame.height
                            )
                        })?;
                leases.push(lease);
            }
        }
        Ok(())
    };
    if let Some(path) = source {
        let mut decoder = SourceDecoder::open(path)?;
        let format = decoder.format_name();
        let source_fps = decoder.fps();
        let mut frames = Vec::new();
        while frames.len() < MEASURE_FRAMES {
            match decoder.next_frame()? {
                Some(frame) => {
                    reserve_frame(&frame, &mut leases)?;
                    frames.push(frame);
                }
                None => break,
            }
        }
        if frames.is_empty() {
            return Err(format!("The source {} holds no pictures", path.display()));
        }
        return Ok((
            frames,
            None,
            Some(decoder),
            Some(format),
            source_fps,
            leases,
        ));
    }
    let (monitors, windows) = enumerate_desktop()?;
    let sample = |rect: Rect| -> Option<Frame> {
        grab_frame(&capture_rect_of(rect)).ok().and_then(|grabbed| {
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
                Ok(frame) => {
                    reserve_frame(&frame, &mut leases)?;
                    frames.push(frame);
                }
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
    Ok((frames, Some(target), None, None, 30, leases))
}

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
    let (frames, target, decoder, format, fps, _leases) =
        open_and_measure_budgeted(source, spec, policy, None)?;
    Ok((frames, target, decoder, format, fps))
}

// ---------------------------------------------------------------------------
// Source audio capture, RMS observation, and streaming AAC encoding
// ---------------------------------------------------------------------------

enum AudioSource {
    None,
    File {
        samples: Vec<f32>,
        sample_rate: u32,
        channels: usize,
        _lease: Option<DispatchLease>,
    },
    #[cfg(target_os = "linux")]
    LivePipeWire {
        capture: disc_os_ffi::audio_desktop::DesktopCapture,
        sample_rate: u32,
        channels: usize,
    },
    #[cfg(target_os = "linux")]
    LiveLinux {
        capture: disc_os_ffi::audio_linux::LinuxAudioCapture,
        sample_rate: u32,
        channels: usize,
    },
}

impl AudioSource {
    fn open_for_file(path: &Path, budget: &BudgetPolicy, is_yolo: bool) -> Self {
        let Ok(mut reader) = crate::footage::PrecisionVideoReader::open(path, 2) else {
            return AudioSource::None;
        };
        if reader.header().audio_tracks == 0 {
            return AudioSource::None;
        }
        let budget_cap = if is_yolo {
            None
        } else {
            Some((budget.system_ceiling() / 4).max(16 * 1024 * 1024))
        };
        let Ok((soundtrack, _peak)) = reader.read_audio_track(0, budget_cap) else {
            return AudioSource::None;
        };
        if soundtrack.samples.is_empty() || soundtrack.channels == 0 || soundtrack.sample_rate == 0
        {
            return AudioSource::None;
        }
        let bytes = (soundtrack.samples.len() * std::mem::size_of::<f32>()) as u64;
        let lease = if is_yolo {
            None
        } else {
            match crate::memory_budget::reserve_dispatch(budget, bytes, None) {
                Ok(lease) => Some(lease),
                Err(_) => return AudioSource::None,
            }
        };
        AudioSource::File {
            samples: soundtrack.samples,
            sample_rate: soundtrack.sample_rate,
            channels: soundtrack.channels,
            _lease: lease,
        }
    }

    fn probe_file_audio_info(path: &Path) -> Option<(u32, usize)> {
        let mut reader = crate::footage::PrecisionVideoReader::open(path, 2).ok()?;
        if reader.header().audio_tracks == 0 {
            return None;
        }
        let (soundtrack, _) = reader.read_audio_track(0, None).ok()?;
        if soundtrack.samples.is_empty() || soundtrack.channels == 0 || soundtrack.sample_rate == 0
        {
            return None;
        }
        Some((soundtrack.sample_rate, soundtrack.channels))
    }

    fn open_live(is_yolo: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Ok(devices) = disc_os_ffi::audio_desktop::enumerate() {
                if let Some(monitor) = devices
                    .iter()
                    .find(|d| {
                        d.kind == disc_os_ffi::audio_desktop::DeviceKind::Monitor && d.is_default
                    })
                    .or_else(|| {
                        devices
                            .iter()
                            .find(|d| d.kind == disc_os_ffi::audio_desktop::DeviceKind::Monitor)
                    })
                {
                    let limit = if is_yolo { None } else { Some(48_000 * 2 * 2) };
                    if let Ok(capture) =
                        disc_os_ffi::audio_desktop::DesktopCapture::open(&[monitor.node_id], limit)
                    {
                        let sample_rate = capture.sample_rate().max(8_000);
                        let channels = usize::from(capture.channels().max(1));
                        return AudioSource::LivePipeWire {
                            capture,
                            sample_rate,
                            channels,
                        };
                    }
                }
            }
            if let Some(capture) =
                disc_os_ffi::audio_linux::LinuxAudioCapture::open_loopback_channels(2)
            {
                let channels = usize::from(capture.channels().max(1));
                return AudioSource::LiveLinux {
                    capture,
                    sample_rate: 48_000,
                    channels,
                };
            }
        }
        let _ = is_yolo;
        AudioSource::None
    }

    fn kind_label(&self) -> &'static str {
        match self {
            AudioSource::None => "none",
            AudioSource::File { .. } => "source_track",
            #[cfg(target_os = "linux")]
            AudioSource::LivePipeWire { .. } | AudioSource::LiveLinux { .. } => "desktop_loopback",
        }
    }

    fn format(&self) -> Option<(u32, usize)> {
        match self {
            AudioSource::None => None,
            AudioSource::File {
                sample_rate,
                channels,
                ..
            } => Some((*sample_rate, *channels)),
            #[cfg(target_os = "linux")]
            AudioSource::LivePipeWire {
                sample_rate,
                channels,
                ..
            }
            | AudioSource::LiveLinux {
                sample_rate,
                channels,
                ..
            } => Some((*sample_rate, *channels)),
        }
    }

    fn window_for_frame(&mut self, pts_ms: u64, step_ms: u64) -> Option<Vec<f32>> {
        match self {
            AudioSource::None => None,
            AudioSource::File {
                samples,
                sample_rate,
                channels,
                ..
            } => {
                let ch = (*channels).max(1);
                let sr = u128::from(*sample_rate);
                let start_frame = ((u128::from(pts_ms) * sr) / 1000) as usize;
                let end_frame = ((u128::from(pts_ms.saturating_add(step_ms)) * sr) / 1000) as usize;
                let start_idx = start_frame.saturating_mul(ch);
                let end_idx = end_frame.saturating_mul(ch).min(samples.len());
                if start_idx >= samples.len() || start_idx >= end_idx {
                    None
                } else {
                    Some(samples[start_idx..end_idx].to_vec())
                }
            }
            #[cfg(target_os = "linux")]
            AudioSource::LivePipeWire { capture, .. } => match capture.read() {
                Ok(pcm) if !pcm.is_empty() => Some(pcm),
                _ => None,
            },
            #[cfg(target_os = "linux")]
            AudioSource::LiveLinux { capture, .. } => {
                let (_ch, bytes) = capture.read_multichannel_48k_pcm();
                if bytes.len() < 2 {
                    return None;
                }
                let mut pcm = Vec::with_capacity(bytes.len() / 2);
                for pair in bytes.chunks_exact(2) {
                    let s = i16::from_le_bytes([pair[0], pair[1]]);
                    pcm.push(f32::from(s) / 32768.0);
                }
                Some(pcm)
            }
        }
    }
}

struct AudioEncoderState {
    stream: AacPcmStream,
    source_label: &'static str,
    source_rate: u32,
    source_channels: usize,
    target_rate: u32,
    target_channels: u16,
    bitrate_kbps: u32,
    samples_encoded: u64,
    frames_written: u64,
    rms_sum: f64,
    rms_count: u64,
    peak_rms_db: Option<f32>,
    silent_frames: u64,
}

impl AudioEncoderState {
    fn new(
        source_label: &'static str,
        source_rate: u32,
        source_channels: usize,
        bitrate_kbps: u32,
    ) -> Self {
        let target_rate = AacEncoder::nearest_sample_rate(source_rate);
        let target_channels: u16 = match source_channels {
            1 | 2 | 3 | 4 | 5 | 6 | 8 => source_channels as u16,
            _ => 2,
        };
        let encoder = AacEncoder::new(target_rate, target_channels, bitrate_kbps);
        Self {
            stream: AacPcmStream::new(encoder),
            source_label,
            source_rate,
            source_channels,
            target_rate,
            target_channels,
            bitrate_kbps,
            samples_encoded: 0,
            frames_written: 0,
            rms_sum: 0.0,
            rms_count: 0,
            peak_rms_db: None,
            silent_frames: 0,
        }
    }

    fn record_rms(&mut self, rms_db: f32, silence_threshold_db: f32) {
        self.rms_sum += f64::from(rms_db);
        self.rms_count += 1;
        self.peak_rms_db = Some(match self.peak_rms_db {
            Some(prev) => prev.max(rms_db),
            None => rms_db,
        });
        if rms_db > -199.0 && rms_db <= silence_threshold_db {
            self.silent_frames += 1;
        }
    }

    fn audio_specific_config(&self) -> [u8; 2] {
        self.stream.audio_specific_config()
    }

    fn encode_f32(
        &mut self,
        pcm_f32: &[f32],
    ) -> Vec<crate::media_pipeline::aac::EncodedAudioFrame> {
        if pcm_f32.is_empty() {
            return Vec::new();
        }
        let src_ch = self.source_channels.max(1);
        let dst_ch = usize::from(self.target_channels);
        let frames = pcm_f32.len() / src_ch;
        if frames == 0 {
            return Vec::new();
        }
        let mut i16_buf = Vec::with_capacity(frames * dst_ch);
        if src_ch == dst_ch {
            for &s in &pcm_f32[..frames * src_ch] {
                i16_buf.push((f64::from(s.clamp(-1.0, 1.0)) * 32767.0).round() as i16);
            }
        } else {
            for f in 0..frames {
                let base = f * src_ch;
                let left = pcm_f32[base];
                let right = if src_ch > 1 { pcm_f32[base + 1] } else { left };
                i16_buf.push((f64::from(left.clamp(-1.0, 1.0)) * 32767.0).round() as i16);
                if dst_ch > 1 {
                    i16_buf.push((f64::from(right.clamp(-1.0, 1.0)) * 32767.0).round() as i16);
                }
            }
        }
        let resampled = if self.source_rate != self.target_rate {
            crate::media_pipeline::aac::resample_pcm_i16(
                &i16_buf,
                dst_ch,
                self.source_rate,
                self.target_rate,
            )
        } else {
            i16_buf
        };
        self.samples_encoded += (resampled.len() / dst_ch) as u64;
        self.stream.push(&resampled)
    }

    fn finish(&mut self) -> Vec<crate::media_pipeline::aac::EncodedAudioFrame> {
        self.stream.finish()
    }

    fn to_json(&self) -> Value {
        let mean_rms_db = if self.rms_count > 0 {
            Some(((self.rms_sum / self.rms_count as f64) * 100.0).round() / 100.0)
        } else {
            None
        };
        json!({
            "present": true,
            "source": self.source_label,
            "codec": "aac",
            "sample_rate": self.target_rate,
            "channels": self.target_channels,
            "bitrate_kbps": self.bitrate_kbps,
            "samples_encoded": self.samples_encoded,
            "frames_written": self.frames_written,
            "mean_rms_db": mean_rms_db,
            "peak_rms_db": self.peak_rms_db.map(|v| (f64::from(v) * 100.0).round() / 100.0),
            "silent_frames": self.silent_frames,
        })
    }
}

// ---------------------------------------------------------------------------
// Hardware + CPU video encoders and streaming container writers
// ---------------------------------------------------------------------------

fn yuv420p_to_nv12(y: &[u8], u: &[u8], v: &[u8], width: usize, height: usize) -> Vec<u8> {
    let y_len = width * height;
    let uv_len = (width / 2) * (height / 2);
    let mut out = Vec::with_capacity(y_len + uv_len * 2);
    out.extend_from_slice(&y[..y_len.min(y.len())]);
    if out.len() < y_len {
        out.resize(y_len, 16);
    }
    for i in 0..uv_len {
        out.push(u.get(i).copied().unwrap_or(128));
        out.push(v.get(i).copied().unwrap_or(128));
    }
    out
}

enum ActiveVideoEncoder {
    CpuH264 {
        encoder: RealH264Encoder,
        qp_min: u8,
        qp_max: u8,
    },
    CpuHevc {
        encoder: crate::legacy_footage::hevc::HevcPrecisionIntraEncoder,
        qp_min: u8,
        qp_max: u8,
    },
    CpuAv1 {
        encoder: RealAv1Encoder,
    },
    #[cfg(target_os = "linux")]
    HwMedia {
        encoder: disc_os_ffi::media_linux::PlatformLiveVideoEncoder,
        config_record: Vec<u8>,
        codec: OutputCodec,
    },
}

struct EncodedVideoPacket {
    sample: Vec<u8>,
    keyframe: bool,
    threads: usize,
    elapsed_us: u64,
}

impl ActiveVideoEncoder {
    fn open(
        plan: &OutputPlan,
        format: OutputFormatOverrides,
        accel_policy: AcceleratorPolicy,
        fallbacks: &mut Vec<String>,
    ) -> R<Self> {
        let gop = plan
            .fps
            .saturating_mul(plan.keyframe_interval_seconds)
            .max(1);
        let br_kbps = (plan.bitrate_kbps as u32).max(1);

        // Try compatible hardware media encoders by default when allowed and
        // measurement proves they produce a valid bitstream & config record.
        #[cfg(target_os = "linux")]
        if accel_policy.allows_media() && format.rate_control != OutputRateControl::Lossless {
            use disc_os_ffi::media_linux::{PixelFormat, PlatformLiveVideoEncoder, VideoCodec};
            let hw_codec = match format.codec {
                OutputCodec::H264 => VideoCodec::H264,
                OutputCodec::Hevc => VideoCodec::Hevc,
                OutputCodec::Av1 => VideoCodec::Av1,
            };
            let min_cfg_len = match format.codec {
                OutputCodec::Av1 => 4usize,
                OutputCodec::H264 | OutputCodec::Hevc => 11usize,
            };
            if let Some((encoder, config_record)) = PlatformLiveVideoEncoder::open_probed_codec(
                hw_codec,
                PixelFormat::Nv12,
                plan.width,
                plan.height,
                plan.fps,
                br_kbps,
                gop,
                min_cfg_len,
            ) {
                return Ok(ActiveVideoEncoder::HwMedia {
                    encoder,
                    config_record,
                    codec: format.codec,
                });
            }
            fallbacks.push(format!(
                "No compatible hardware {} encoder verified on host; falling back to owned CPU encoder",
                format.codec.name()
            ));
        } else if accel_policy.allows_media() && format.rate_control == OutputRateControl::Lossless
        {
            fallbacks.push(
                "Lossless rate control requires owned CPU encoder; hardware media encoder bypassed"
                    .to_owned(),
            );
        }

        // Owned deterministic CPU encoder fallback for H.264 / HEVC / AV1.
        match format.codec {
            OutputCodec::H264 => {
                let mut encoder_cfg = H264EncoderConfig::new(
                    plan.width as usize,
                    plan.height as usize,
                    plan.fps,
                    br_kbps,
                );
                encoder_cfg.rate_control = format.rate_control.to_encoder_mode();
                encoder_cfg.max_bitrate_kbps = match format.rate_control {
                    OutputRateControl::Cbr => Some(br_kbps),
                    OutputRateControl::Vbr => Some(br_kbps.saturating_mul(3) / 2),
                    _ => None,
                };
                encoder_cfg.keyframe_interval = gop;
                encoder_cfg.qp_max = 51;
                let qp_min = encoder_cfg.qp_min;
                let qp_max = encoder_cfg.qp_max;
                Ok(ActiveVideoEncoder::CpuH264 {
                    encoder: RealH264Encoder::with_config(encoder_cfg),
                    qp_min,
                    qp_max,
                })
            }
            OutputCodec::Hevc => {
                let max_br = match format.rate_control {
                    OutputRateControl::Cbr => Some(br_kbps),
                    OutputRateControl::Vbr => Some(br_kbps.saturating_mul(3) / 2),
                    _ => None,
                };
                let encoder =
                    crate::legacy_footage::hevc::HevcPrecisionIntraEncoder::with_rate_control(
                        plan.width as usize,
                        plan.height as usize,
                        (plan.fps, 1),
                        8,
                        disc_library::time_remap::ChromaSubsampling::Yuv420,
                        disc_library::time_remap::ColorMetadata::default(),
                        br_kbps,
                        max_br,
                        format.rate_control.to_encoder_mode(),
                    )?;
                Ok(ActiveVideoEncoder::CpuHevc {
                    encoder,
                    qp_min: 10,
                    qp_max: 51,
                })
            }
            OutputCodec::Av1 => {
                let base_q = format.rate_control.av1_base_q_idx(
                    plan.bitrate_kbps,
                    plan.width,
                    plan.height,
                    plan.fps,
                );
                let tile_cols_log2 = if plan.workers >= 4 {
                    2
                } else if plan.workers >= 2 {
                    1
                } else {
                    0
                };
                let encoder = RealAv1Encoder::new(
                    plan.width as usize,
                    plan.height as usize,
                    plan.fps,
                    base_q,
                    tile_cols_log2,
                );
                Ok(ActiveVideoEncoder::CpuAv1 { encoder })
            }
        }
    }

    fn engine_name(&self, threads_peak: usize) -> &'static str {
        match self {
            ActiveVideoEncoder::CpuH264 { .. }
            | ActiveVideoEncoder::CpuHevc { .. }
            | ActiveVideoEncoder::CpuAv1 { .. } => {
                if threads_peak > 1 {
                    "cpu-multicore"
                } else {
                    "cpu-single"
                }
            }
            #[cfg(target_os = "linux")]
            ActiveVideoEncoder::HwMedia { encoder, .. } => encoder.backend_label(),
        }
    }

    fn codec_fourccs(&self) -> ([u8; 4], [u8; 4], &'static str) {
        let codec = match self {
            ActiveVideoEncoder::CpuH264 { .. } => OutputCodec::H264,
            ActiveVideoEncoder::CpuHevc { .. } => OutputCodec::Hevc,
            ActiveVideoEncoder::CpuAv1 { .. } => OutputCodec::Av1,
            #[cfg(target_os = "linux")]
            ActiveVideoEncoder::HwMedia { codec, .. } => *codec,
        };
        match codec {
            OutputCodec::H264 => (*b"avc1", *b"avcC", "V_MPEG4/ISO/AVC"),
            OutputCodec::Hevc => (*b"hvc1", *b"hvcC", "V_MPEGH/ISO/HEVC"),
            OutputCodec::Av1 => (*b"av01", *b"av1C", "V_AV1"),
        }
    }

    fn config_record(&self) -> Vec<u8> {
        match self {
            ActiveVideoEncoder::CpuH264 { encoder, .. } => encoder.avcc_record(),
            ActiveVideoEncoder::CpuHevc { encoder, .. } => encoder.hvcc(),
            ActiveVideoEncoder::CpuAv1 { encoder } => encoder.av1c_record(),
            #[cfg(target_os = "linux")]
            ActiveVideoEncoder::HwMedia { config_record, .. } => config_record.clone(),
        }
    }

    fn apply_lookahead_qp_bias(&mut self, qp_bias: i32) -> bool {
        if qp_bias == 0 {
            return false;
        }
        match self {
            ActiveVideoEncoder::CpuH264 {
                encoder,
                qp_min,
                qp_max,
            } => {
                let base_qp = i32::from(encoder.rate_ctrl.current_qp);
                let target_qp =
                    (base_qp + qp_bias).clamp(i32::from(*qp_min), i32::from(*qp_max)) as u8;
                encoder.set_next_frame_qp_override(Some(target_qp));
                true
            }
            ActiveVideoEncoder::CpuHevc {
                encoder,
                qp_min,
                qp_max,
            } => {
                let base_qp = i32::from(encoder.last_qp());
                let target_qp =
                    (base_qp + qp_bias).clamp(i32::from(*qp_min), i32::from(*qp_max)) as u8;
                encoder.set_next_qp_override(Some(target_qp));
                true
            }
            _ => false,
        }
    }

    fn encode_frame(
        &mut self,
        topology: &ComputeTopology,
        width: usize,
        height: usize,
        fps: u32,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        force_keyframe: bool,
    ) -> R<Vec<EncodedVideoPacket>> {
        let dur_us = (1_000_000u64 / u64::from(fps.max(1))).max(1);
        match self {
            ActiveVideoEncoder::CpuH264 { encoder, .. } => {
                let (
                    CompressedFrame {
                        avcc_sample,
                        keyframe,
                        ..
                    },
                    receipt,
                ) = encoder.encode_yuv420p(topology, y, u, v, pts_us, force_keyframe);
                Ok(vec![EncodedVideoPacket {
                    sample: avcc_sample,
                    keyframe,
                    threads: receipt.threads,
                    elapsed_us: receipt.elapsed_us,
                }])
            }
            ActiveVideoEncoder::CpuHevc { encoder, .. } => {
                let t0 = std::time::Instant::now();
                let (sample, _qp) = encoder.encode_yuv420p8_hvcc(y, u, v)?;
                Ok(vec![EncodedVideoPacket {
                    sample,
                    keyframe: true,
                    threads: 1,
                    elapsed_us: t0.elapsed().as_micros() as u64,
                }])
            }
            ActiveVideoEncoder::CpuAv1 { encoder } => {
                let t0 = std::time::Instant::now();
                let sample = encoder.encode_yuv420p(y, u, v, force_keyframe, true, 0xFF)?;
                Ok(vec![EncodedVideoPacket {
                    sample,
                    keyframe: force_keyframe,
                    threads: 1,
                    elapsed_us: t0.elapsed().as_micros() as u64,
                }])
            }
            #[cfg(target_os = "linux")]
            ActiveVideoEncoder::HwMedia { encoder, .. } => {
                let t0 = std::time::Instant::now();
                let nv12 = yuv420p_to_nv12(y, u, v, width, height);
                let frames = encoder.encode_frame(&nv12, pts_us, dur_us, force_keyframe)?;
                let elapsed = t0.elapsed().as_micros() as u64;
                Ok(frames
                    .into_iter()
                    .map(|f| EncodedVideoPacket {
                        sample: f.sample,
                        keyframe: f.keyframe,
                        threads: 1,
                        elapsed_us: elapsed,
                    })
                    .collect())
            }
        }
    }

    fn flush(&mut self) -> R<Vec<EncodedVideoPacket>> {
        match self {
            ActiveVideoEncoder::CpuH264 { .. }
            | ActiveVideoEncoder::CpuHevc { .. }
            | ActiveVideoEncoder::CpuAv1 { .. } => Ok(Vec::new()),
            #[cfg(target_os = "linux")]
            ActiveVideoEncoder::HwMedia { encoder, .. } => Ok(encoder
                .flush_frames()?
                .into_iter()
                .map(|f| EncodedVideoPacket {
                    sample: f.sample,
                    keyframe: f.keyframe,
                    threads: 1,
                    elapsed_us: 0,
                })
                .collect()),
        }
    }
}

enum StreamingWriter {
    /// Fragmented-while-recording MP4 finalized to faststart MP4. Every flush
    /// appends durable `moof`+`mdat` boxes directly into `output` on disk.
    Mp4 {
        recorder: crate::crash_safe_mp4::Recorder,
        frame_delta: u32,
        has_audio: bool,
    },
    /// Streaming Matroska writer emitting clusters directly into `output`.
    Mkv {
        writer: MkvWriter,
        has_audio: bool,
        audio_samples_written: u64,
        audio_rate: u32,
    },
    /// QuickTime `.mov` writer streaming samples to disk scratch files.
    Mov {
        writer: Mp4Writer,
        audio_track: Option<usize>,
    },
}

impl StreamingWriter {
    fn open(
        output: &Path,
        container: OutputContainer,
        plan: &OutputPlan,
        video_encoder: &ActiveVideoEncoder,
        audio: Option<&AudioEncoderState>,
        is_yolo: bool,
    ) -> R<Self> {
        let (sample_fourcc, config_fourcc, mkv_codec_id) = video_encoder.codec_fourccs();
        let video_cfg = video_encoder.config_record();
        match container {
            OutputContainer::Mp4 => {
                let video_timescale = plan.fps.saturating_mul(1_000).max(1_000);
                let mut tracks = vec![crate::crash_safe_mp4::Track::picture_with_codec(
                    sample_fourcc,
                    config_fourcc,
                    plan.width,
                    plan.height,
                    video_timescale,
                    *b"und",
                    &video_cfg,
                )];
                let has_audio = if let Some(a) = audio {
                    let esds = write_esds_aac(
                        &a.audio_specific_config(),
                        a.bitrate_kbps.saturating_mul(1000),
                    );
                    tracks.push(crate::crash_safe_mp4::Track::sound(
                        *b"mp4a",
                        a.target_rate,
                        a.target_channels,
                        *b"und",
                        &esds,
                    ));
                    true
                } else {
                    false
                };
                let recorder = crate::crash_safe_mp4::Recorder::create(output, &tracks)?;
                Ok(StreamingWriter::Mp4 {
                    recorder,
                    frame_delta: 1_000,
                    has_audio,
                })
            }
            OutputContainer::Mkv => {
                let default_duration_ns = (1_000_000_000u64 / u64::from(plan.fps.max(1))).max(1);
                let mut tracks = vec![MkvTrackSpec {
                    track_number: 1,
                    codec_id: mkv_codec_id.to_owned(),
                    codec_private: video_cfg,
                    language: *b"und",
                    name: "Picture".to_owned(),
                    default_track: true,
                    kind: MkvTrackKind::Video {
                        width: plan.width,
                        height: plan.height,
                        default_duration_ns,
                        colour: Colour::default(),
                        bits_per_channel: 8,
                    },
                }];
                let (has_audio, audio_rate) = if let Some(a) = audio {
                    tracks.push(MkvTrackSpec {
                        track_number: 2,
                        codec_id: "A_AAC".to_owned(),
                        codec_private: a.audio_specific_config().to_vec(),
                        language: *b"und",
                        name: "Sound".to_owned(),
                        default_track: true,
                        kind: MkvTrackKind::Audio {
                            sample_rate: a.target_rate,
                            channels: a.target_channels,
                        },
                    });
                    (true, a.target_rate)
                } else {
                    (false, 48_000)
                };
                let file = std::fs::File::create(output).map_err(|e| {
                    format!("Cannot create Matroska file {}: {e}", output.display())
                })?;
                let writer = MkvWriter::streaming(file, "", &tracks)?;
                Ok(StreamingWriter::Mkv {
                    writer,
                    has_audio,
                    audio_samples_written: 0,
                    audio_rate,
                })
            }
            OutputContainer::Mov => {
                let mut writer = Mp4Writer::create(
                    output,
                    plan.width,
                    plan.height,
                    plan.fps,
                    &MediaTags::default(),
                    &[],
                )?;
                let _ = writer.set_yolo(is_yolo);
                writer.set_brand(Mp4Brand::QuickTime);
                writer.set_video_codec(sample_fourcc, config_fourcc, video_cfg);
                let audio_track = audio.map(|a| {
                    writer.add_audio(AudioTrackSpec::aac(
                        "Sound",
                        *b"und",
                        a.target_rate,
                        a.target_channels,
                        a.audio_specific_config(),
                    ))
                });
                Ok(StreamingWriter::Mov {
                    writer,
                    audio_track,
                })
            }
        }
    }

    fn write_video(&mut self, pts_ms: u64, sample: &[u8], keyframe: bool) -> R<()> {
        match self {
            StreamingWriter::Mp4 {
                recorder,
                frame_delta,
                ..
            } => recorder.add_sample(
                0,
                &crate::crash_safe_mp4::Sample {
                    data: sample,
                    duration: *frame_delta,
                    is_key: keyframe,
                    composition_offset: 0,
                },
            ),
            StreamingWriter::Mkv { writer, .. } => writer.write_block(1, pts_ms, keyframe, sample),
            StreamingWriter::Mov { writer, .. } => writer.write_video_sample(sample, keyframe),
        }
    }

    fn write_audio(&mut self, sample: &[u8], samples_per_channel: u32) -> R<()> {
        match self {
            StreamingWriter::Mp4 {
                recorder,
                has_audio,
                ..
            } => {
                if !*has_audio {
                    return Ok(());
                }
                recorder.add_sample(
                    1,
                    &crate::crash_safe_mp4::Sample {
                        data: sample,
                        duration: samples_per_channel.max(1),
                        is_key: true,
                        composition_offset: 0,
                    },
                )
            }
            StreamingWriter::Mkv {
                writer,
                has_audio,
                audio_samples_written,
                audio_rate,
            } => {
                if !*has_audio {
                    return Ok(());
                }
                let pts_ms = (*audio_samples_written * 1000) / u64::from((*audio_rate).max(1));
                *audio_samples_written += u64::from(samples_per_channel);
                writer.write_block(2, pts_ms, true, sample)
            }
            StreamingWriter::Mov {
                writer,
                audio_track,
            } => {
                if let Some(track) = *audio_track {
                    writer.write_audio_sample_with_duration(
                        track,
                        sample,
                        samples_per_channel.max(1),
                    )?;
                }
                Ok(())
            }
        }
    }

    fn flush_to_disk(&mut self) -> R<()> {
        match self {
            StreamingWriter::Mp4 { recorder, .. } => recorder.flush_fragment(),
            StreamingWriter::Mkv { writer, .. } => writer.flush(),
            StreamingWriter::Mov { writer, .. } => writer.flush_scratches(),
        }
    }

    fn finish(self, duration_ms: u64) -> R<()> {
        match self {
            StreamingWriter::Mp4 { recorder, .. } => {
                recorder.finish()?;
                Ok(())
            }
            StreamingWriter::Mkv { writer, .. } => writer.finish(Some(duration_ms)),
            StreamingWriter::Mov { writer, .. } => writer.finish(),
        }
    }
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
        "black_luma": policy.black_luma,
        "min_area_fraction": policy.min_area_fraction,
        "motion_threshold": policy.motion_threshold,
        "silence_threshold_db": policy.silence_threshold_db,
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
    let accel_policy = accelerator_policy_for(fields)?;
    let resources = resource_overrides_for(fields)?;
    let format = output_format_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let bitrate_override = field_positive(fields, "bitrate_kbps")?;
    let fps_override = match field_positive(fields, "fps")? {
        Some(f) => Some(validate_fps(f)?),
        None => None,
    };
    let request_duration_seconds = field_non_negative(fields, "duration_seconds")?;
    let default_duration_seconds = saved_duration_seconds();
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let spec = target_spec(fields)?;
    let policy = policy_for(mode, fields)?;
    let early_fps = fps_override.unwrap_or(30);
    if let Some(seconds) = request_duration_seconds.filter(|&s| s > 0) {
        validate_duration_seconds("duration_seconds", seconds, early_fps)?;
    }
    if policy.stop_after_seconds > 0 {
        validate_duration_seconds("stop_after_seconds", policy.stop_after_seconds, early_fps)?;
    }

    let (frames, target, _decoder, source_format, source_fps) =
        open_and_measure(source.as_deref(), &spec, &policy)?;
    let fps = validate_fps(fps_override.unwrap_or(source_fps))?;
    if policy.stop_after_seconds > 0 {
        validate_duration_seconds("stop_after_seconds", policy.stop_after_seconds, fps)?;
    }
    let duration_limit = resolve_capture_limit(
        profile,
        fps,
        None,
        request_duration_seconds,
        default_duration_seconds,
        policy.stop_after_seconds,
    )?;
    let (bars, bars_min, bars_max) = measure_bars(&frames, &policy.bar_scan());
    let (width, height) = (frames[0].width, frames[0].height);
    let content = if policy.auto_crop {
        bars.content_rect(width, height)
    } else {
        Rect::new(0, 0, width, height)
    };
    let plan = build_output_plan_with_format(
        (content.width, content.height),
        fps,
        profile,
        policy.auto_upscale,
        height_override,
        bitrate_override,
        resources,
        format,
    )?;
    let inventory = AcceleratorInventory::discover(accel_policy);
    let source_audio_info = source
        .as_deref()
        .and_then(AudioSource::probe_file_audio_info);
    let audio_json = match source_audio_info {
        Some((sample_rate, channels)) => json!({
            "present": true,
            "source": "source_track",
            "codec": "aac",
            "sample_rate": AacEncoder::nearest_sample_rate(sample_rate),
            "channels": channels,
            "bitrate_kbps": format.audio_bitrate_kbps,
        }),
        None => json!({
            "present": false,
            "source": if source.is_some() { "none" } else { "desktop_loopback" },
            "codec": "aac",
            "bitrate_kbps": format.audio_bitrate_kbps,
        }),
    };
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
        "duration_limit": duration_limit.to_json(),
        "audio": audio_json,
        "accelerators": inventory.to_json(),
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
                .ok_or_else(|| format!("The {key} field must be a non-negative integer"))?;
            *slot = u32::try_from(number).map_err(|_| {
                format!(
                    "The {key} field value {number} exceeds the maximum supported value {}",
                    u32::MAX
                )
            })?;
            any = true;
        }
    }
    Ok(if any { Some(insets) } else { None })
}

/// One prepared picture ready for lookahead analysis and encoding.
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

/// Measure spatial complexity using a verified GPU/NPU Sobel-like convolution
/// kernel when available, falling back deterministically to CPU gradient math.
fn measure_spatial_complexity(
    y: &[u8],
    width: usize,
    height: usize,
    thumb: &[u8; 256],
    compute_backend: VerifiedComputeBackend,
) -> (f64, bool) {
    if compute_backend != VerifiedComputeBackend::Cpu {
        let is_npu = compute_backend == VerifiedComputeBackend::Npu;
        let plane: Vec<f32> = thumb.iter().map(|&v| f32::from(v)).collect();
        let edge_kernel = [0.0f32, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 0.0];
        if let Ok(edges) =
            disc_os_ffi::compute::convolve(is_npu, &plane, 16, 16, 1, 1, &edge_kernel)
        {
            if edges.len() == 256 {
                let mean = edges
                    .iter()
                    .map(|v| {
                        if v.is_finite() {
                            f64::from(v.abs())
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / 256.0;
                return (mean, true);
            }
        }
    }
    (luma_spatial_complexity(y, width, height), false)
}

/// Prepare one captured picture (crop, fit/upscale, color-convert, and
/// measure lookahead features). Runs concurrently across worker threads and
/// leverages verified GPU/NPU compute when available.
#[allow(clippy::too_many_arguments)]
fn prepare_frame(
    pts_ms: u64,
    frame: &Frame,
    manual: Option<BarInsets>,
    auto_crop: bool,
    scan: &BarScan,
    min_area_fraction: f32,
    out_width: u32,
    out_height: u32,
    compute_backend: VerifiedComputeBackend,
) -> R<(PreparedFrame, bool)> {
    let mut picture = frame.clone();
    let crop_applied;
    let mut had_bars = false;
    if let Some(insets) = manual {
        let content = Rect::new(
            insets.left as i32,
            insets.top as i32,
            picture
                .width
                .saturating_sub(insets.left.saturating_add(insets.right)),
            picture
                .height
                .saturating_sub(insets.top.saturating_add(insets.bottom)),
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
    let thumb = luma_thumb_16x16(&y, out_width as usize, out_height as usize);
    let (spatial_complexity, used_accel) = measure_spatial_complexity(
        &y,
        out_width as usize,
        out_height as usize,
        &thumb,
        compute_backend,
    );
    Ok((
        PreparedFrame {
            pts_ms,
            y,
            u,
            v,
            crop_applied,
            had_bars,
            spatial_complexity,
            thumb,
        },
        used_accel,
    ))
}

/// The capture action: lock the target, stream real video and audio frames
/// directly through the shared automation, bounded pre-reserved batch
/// preparation, hardware/CPU video & AAC audio encoders, and streaming disk
/// writer under the active resource profile.
fn capture_action(fields: &Map<String, Value>) -> R<Value> {
    let output = field_text(fields, "output")?
        .map(PathBuf::from)
        .ok_or("The capture action needs an output path")?;
    let mode = match field_text(fields, "mode")? {
        Some(text) => ModeSelection::parse(&text)?,
        None => ModeSelection::StandardAuto,
    };
    let profile = resource_profile_for(fields)?;
    let accel_policy = accelerator_policy_for(fields)?;
    let resources = resource_overrides_for(fields)?;
    let format = output_format_for(fields)?;
    let height_override = field_positive(fields, "output_height")?;
    let bitrate_override = field_positive(fields, "bitrate_kbps")?;
    let fps_override = match field_positive(fields, "fps")? {
        Some(f) => Some(validate_fps(f)?),
        None => None,
    };
    let max_frames = field_positive(fields, "max_frames")?;
    let request_duration_seconds = field_non_negative(fields, "duration_seconds")?;
    let default_duration_seconds = saved_duration_seconds();
    let source = field_text(fields, "source")?.map(PathBuf::from);
    let spec = target_spec(fields)?;
    let mut policy = policy_for(mode, fields)?;
    let manual = manual_crop(fields)?;
    if manual.is_some() {
        // A manual crop wins over the automatic one; the automation stays
        // available for everything else.
        policy.auto_crop = false;
    }

    // Validate duration limits early before opening media so overflowing inputs
    // fail immediately with a scoped error and never panic on multiplication.
    let early_fps = fps_override.unwrap_or(30);
    if let Some(seconds) = request_duration_seconds.filter(|&s| s > 0) {
        validate_duration_seconds("duration_seconds", seconds, early_fps)?;
    }
    if policy.stop_after_seconds > 0 {
        validate_duration_seconds("stop_after_seconds", policy.stop_after_seconds, early_fps)?;
    }

    // Build active resource budget BEFORE allocating capture or audio buffers.
    let shared_mem = crate::memory_budget::shared_policy();
    let profile_budget = BudgetConfig::new(profile.resource_mode()).to_policy(shared_mem.capacity);
    let is_yolo = profile == ResourceProfile::Yolo;

    disc_os_ffi::compute::with_job_memory_mode(profile.compute_memory_mode(), || {
        // Open and measure once under active budget leases so even the initial
        // measurement capture frames stay inside the profile memory ceiling.
        let (frames, target, mut source_decoder, source_format, source_fps, mut measure_leases) =
            open_and_measure_budgeted(
                source.as_deref(),
                &spec,
                &policy,
                Some((&profile_budget, is_yolo)),
            )?;
        let fps = validate_fps(fps_override.unwrap_or(source_fps))?;
        let duration_limit = resolve_capture_limit(
            profile,
            fps,
            max_frames,
            request_duration_seconds,
            default_duration_seconds,
            policy.stop_after_seconds,
        )?;
        if policy.stop_after_seconds > 0 {
            validate_duration_seconds("stop_after_seconds", policy.stop_after_seconds, fps)?;
        }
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
        let plan = build_output_plan_with_format(
            (content.width, content.height),
            fps,
            profile,
            policy.auto_upscale,
            height_override,
            bitrate_override,
            resources,
            format,
        )?;

        // Discover and measure available GPU, NPU, and media hardware
        // accelerators by default (R4 / R16 / R20), with truthful CPU fallback.
        let inventory = AcceleratorInventory::discover(accel_policy);
        let mut accelerator_fallbacks = Vec::new();
        let verified_compute =
            VerifiedComputeBackend::verify(&inventory, accel_policy, &mut accelerator_fallbacks);

        let ceiling_override = if is_yolo {
            None
        } else {
            Some(profile_budget.system_ceiling())
        };
        let mut topology = ComputeTopology::discover_with_memory(
            shared_mem.capacity.system_total,
            ceiling_override,
            profile.memory_policy(),
            accel_policy.allows_hardware(),
        );
        topology.memory.unified_memory = inventory.unified_memory;
        topology.default_workers = plan.workers;

        // Open real source audio (from the media file track or live desktop
        // loopback) so silence automation observes real RMS and the output
        // carries the source audio track.
        let mut audio_source = if let Some(ref path) = source {
            AudioSource::open_for_file(path, &profile_budget, is_yolo)
        } else {
            AudioSource::open_live(is_yolo)
        };
        let mut audio_encoder = audio_source.format().map(|(sr, ch)| {
            AudioEncoderState::new(audio_source.kind_label(), sr, ch, plan.audio_bitrate_kbps)
        });

        // Open active video encoder (measured hardware media encoder when
        // available, else owned CPU encoder for H.264 / HEVC / AV1).
        let mut video_encoder =
            ActiveVideoEncoder::open(&plan, format, accel_policy, &mut accelerator_fallbacks)?;

        let keyframe_every =
            (u64::from(plan.fps.max(1)) * u64::from(plan.keyframe_interval_seconds)).max(1);
        let lookahead_depth = plan.lookahead;

        // Compute per-frame buffer sizes and reserve lookahead memory BEFORE
        // allocating the lookahead queue or capture batches.
        let bytes_per_raw_frame = u64::from(src_w)
            .saturating_mul(u64::from(src_h))
            .saturating_mul(4);
        let bytes_per_yuv_frame = u64::from(plan.width)
            .saturating_mul(u64::from(plan.height))
            .saturating_mul(3)
            / 2;
        let bytes_per_prepared_frame = bytes_per_yuv_frame.saturating_add(
            u64::from(plan.width)
                .saturating_mul(u64::from(plan.height))
                .saturating_mul(4),
        );
        let lookahead_reserve_bytes =
            bytes_per_yuv_frame.saturating_mul(lookahead_depth as u64 + 1);
        let mut memory_reservations_made = 0u64;
        let mut peak_reserved_bytes = 0u64;

        let _lookahead_lease = if is_yolo {
            None
        } else {
            let lease =
                crate::memory_budget::reserve_dispatch(&profile_budget, lookahead_reserve_bytes, None)
                    .map_err(|err| {
                        format!(
                            "Lookahead buffer of {} frames requires {lookahead_reserve_bytes} bytes under {} memory policy: {err}",
                            lookahead_depth + 1,
                            profile.name()
                        )
                    })?;
            memory_reservations_made += 1;
            peak_reserved_bytes = peak_reserved_bytes.max(lookahead_reserve_bytes);
            Some(lease)
        };

        // Bounded streaming batch capacity:
        // - Standard/Performance use `plan.queue_depth` (clamped to fit the
        //   active memory ceiling when automatic, or refusing if an explicit
        //   override exceeds the ceiling).
        // - YOLO streams in bounded high-throughput bursts so long captures
        //   write continuously to disk without buffering gigabytes in RAM.
        let per_frame_total_bytes = bytes_per_raw_frame.saturating_add(bytes_per_prepared_frame);
        let mut batch_capacity = if plan.queue_uncapped {
            (plan.workers * 8).max(lookahead_depth).max(64)
        } else {
            plan.queue_depth.max(1)
        };
        if !is_yolo && resources.queue_depth == 0 {
            let available = profile_budget
                .system_ceiling()
                .saturating_sub(lookahead_reserve_bytes);
            let max_fit = (available / per_frame_total_bytes.max(1)).max(1) as usize;
            batch_capacity = batch_capacity.min(max_fit).max(1);
        }

        // The shared automation runs over the real frames.
        let mut automation = SharedAutomation::new(policy.clone());
        let scan = policy.bar_scan();
        let mut events: Vec<Value> = Vec::new();
        if !policy.auto_start {
            if let Some(event) = automation.begin(0) {
                events.push(event.to_json(0));
            }
        }
        let mut previous: Option<Frame> = None;
        let mut pts_ms = 0u64;
        let mut prefetched: VecDeque<Frame> = if source_decoder.is_some() {
            VecDeque::from(frames)
        } else {
            VecDeque::new()
        };
        let grabber = target.as_ref().map(|t| LiveGrabber::new(t.rect));

        // Resolved frame/duration limit without any hardcoded live capture cap (R16).
        let limit: Option<u64> = duration_limit.frame_limit;
        let mut ended_by_limit = false;
        let frame_step_ms = (1000 / u64::from(fps.max(1))).max(1);

        let mut writer: Option<StreamingWriter> = None;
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
        let mut compute_accel_frames = 0u64;
        let mut disk_flushes = 0u64;
        let mut bytes_written_during_capture = 0u64;
        let mut first_recorded_pts_ms: Option<u64> = None;
        let mut last_recorded_pts_ms: Option<u64> = None;

        let mut lookahead_queue: VecDeque<PreparedFrame> =
            VecDeque::with_capacity(lookahead_depth.saturating_add(1));
        let mut prev_encoded_thumb: Option<[u8; 256]> = None;

        // Reusable bounded batch buffer + its pre-allocated budget lease.
        let mut raw_batch: Vec<(u64, Frame)> = Vec::new();
        let mut active_batch_lease: Option<DispatchLease> = None;
        let mut active_batch_reserved = 0u64;

        let encode_one = |lookahead_queue: &mut VecDeque<PreparedFrame>,
                          prev_encoded_thumb: &mut Option<[u8; 256]>,
                          video_encoder: &mut ActiveVideoEncoder,
                          writer: &mut StreamingWriter,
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
                    if video_encoder.apply_lookahead_qp_bias(qp_bias) {
                        *lookahead_qp_adjustments += 1;
                    }
                }
            }
            let pts_us = cur.pts_ms * 1000;
            let packets = video_encoder.encode_frame(
                &topology,
                plan.width as usize,
                plan.height as usize,
                plan.fps,
                &cur.y,
                &cur.u,
                &cur.v,
                pts_us,
                force_keyframe,
            )?;
            for pkt in packets {
                *encode_threads_peak = (*encode_threads_peak).max(pkt.threads);
                *encode_elapsed_us += pkt.elapsed_us;
                writer.write_video(cur.pts_ms, &pkt.sample, pkt.keyframe)?;
                if *written == 0 {
                    *first_crop = cur.crop_applied.clone();
                }
                if cur.had_bars {
                    *crops += 1;
                }
                *written += 1;
            }
            *prev_encoded_thumb = Some(cur.thumb);
            Ok(())
        };

        let flush_batch = |raw_batch: &mut Vec<(u64, Frame)>,
                           active_batch_lease: &mut Option<DispatchLease>,
                           active_batch_reserved: &mut u64,
                           lookahead_queue: &mut VecDeque<PreparedFrame>,
                           prev_encoded_thumb: &mut Option<[u8; 256]>,
                           video_encoder: &mut ActiveVideoEncoder,
                           writer: &mut Option<StreamingWriter>,
                           written: &mut u64,
                           first_crop: &mut Value,
                           crops: &mut u64,
                           batches_executed: &mut usize,
                           max_in_flight_frames: &mut usize,
                           prepare_threads_peak: &mut usize,
                           prepare_elapsed_us: &mut u64,
                           encode_threads_peak: &mut usize,
                           encode_elapsed_us: &mut u64,
                           lookahead_max_buffered: &mut usize,
                           lookahead_frames_analyzed: &mut u64,
                           lookahead_scene_cuts: &mut u64,
                           lookahead_qp_adjustments: &mut u64,
                           compute_accel_frames: &mut u64,
                           disk_flushes: &mut u64,
                           bytes_written_during_capture: &mut u64|
         -> R<()> {
            if raw_batch.is_empty() {
                return Ok(());
            }
            let batch_len = raw_batch.len();
            let (prepared_results, prep_receipt) = parallel_map_scheduled(
                &topology,
                "universal_auto_capture.prepare_frames",
                plan.requested_workers,
                raw_batch.as_slice(),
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
                        verified_compute,
                    )
                },
            );
            // Release raw capture frames immediately before encoding & writing.
            raw_batch.clear();
            *batches_executed += 1;
            *max_in_flight_frames = (*max_in_flight_frames).max(batch_len);
            *prepare_threads_peak = (*prepare_threads_peak).max(prep_receipt.threads);
            *prepare_elapsed_us += prep_receipt.elapsed_us;

            let w = writer.as_mut().ok_or("Streaming writer not initialized")?;
            for result in prepared_results {
                let (prepared, used_accel) = result?;
                if used_accel {
                    *compute_accel_frames += 1;
                }
                lookahead_queue.push_back(prepared);
                while lookahead_queue.len() > lookahead_depth {
                    encode_one(
                        lookahead_queue,
                        prev_encoded_thumb,
                        video_encoder,
                        w,
                        written,
                        first_crop,
                        crops,
                        encode_threads_peak,
                        encode_elapsed_us,
                        lookahead_max_buffered,
                        lookahead_frames_analyzed,
                        lookahead_scene_cuts,
                        lookahead_qp_adjustments,
                    )?;
                }
            }
            // Flush encoded samples directly to disk during capture so the
            // output file grows while capture is running.
            w.flush_to_disk()?;
            *disk_flushes += 1;
            if let Ok(meta) = std::fs::metadata(&output) {
                *bytes_written_during_capture = (*bytes_written_during_capture).max(meta.len());
            }
            *active_batch_lease = None;
            *active_batch_reserved = 0;
            Ok(())
        };

        // Main streaming capture loop: captures one frame + its audio window
        // at a time, observes real audio RMS in automation, reserves batch
        // memory BEFORE buffering, and encodes/flushes to disk per batch.
        loop {
            let frame = if let Some(cached) = prefetched.pop_front() {
                if !measure_leases.is_empty() {
                    measure_leases.remove(0);
                }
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

            let audio_window = audio_source.window_for_frame(pts_ms, frame_step_ms);
            let audio_rms_db = audio_window.as_deref().and_then(pcm_rms_dbfs);
            if let (Some(ref mut aenc), Some(rms_db)) = (&mut audio_encoder, audio_rms_db) {
                aenc.record_rms(rms_db, policy.silence_threshold_db);
            }

            let signal = frame_signal_with_audio(&frame, previous.as_ref(), &scan, audio_rms_db);
            previous = Some(frame.clone());
            let frame_events = automation.observe(pts_ms, &signal);
            let stopped_now = frame_events
                .iter()
                .any(|e| matches!(e, AutomationEvent::Stopped(_)));
            for event in frame_events {
                events.push(event.to_json(pts_ms));
            }

            if automation.running() {
                if first_recorded_pts_ms.is_none() {
                    first_recorded_pts_ms = Some(pts_ms);
                }
                last_recorded_pts_ms = Some(pts_ms);

                // Lazily open the streaming writer on the first recorded frame
                // so a zero-content run leaves no stray file, while any real
                // capture begins writing to disk immediately.
                if writer.is_none() {
                    writer = Some(StreamingWriter::open(
                        &output,
                        format.container,
                        &plan,
                        &video_encoder,
                        audio_encoder.as_ref(),
                        is_yolo,
                    )?);
                }

                // Acquire memory reservation BEFORE allocating/pushing capture
                // frames into the active batch buffer.
                if active_batch_lease.is_none() && !is_yolo {
                    let reserve_bytes = per_frame_total_bytes.saturating_mul(batch_capacity as u64);
                    let lease = crate::memory_budget::reserve_dispatch(
                        &profile_budget,
                        reserve_bytes,
                        None,
                    )
                    .map_err(|err| {
                        format!(
                            "Capture batch of {batch_capacity} frames requires {reserve_bytes} bytes under {} memory policy: {err}",
                            profile.name()
                        )
                    })?;
                    memory_reservations_made += 1;
                    active_batch_reserved = reserve_bytes;
                    peak_reserved_bytes = peak_reserved_bytes
                        .max(lookahead_reserve_bytes.saturating_add(reserve_bytes));
                    active_batch_lease = Some(lease);
                }
                if raw_batch.capacity() < batch_capacity {
                    raw_batch.reserve(batch_capacity - raw_batch.len());
                }
                raw_batch.push((pts_ms, frame));

                // Stream-encode and write the frame's audio window immediately.
                if let (Some(ref mut aenc), Some(ref pcm), Some(ref mut w)) =
                    (&mut audio_encoder, &audio_window, &mut writer)
                {
                    for aframe in aenc.encode_f32(pcm) {
                        w.write_audio(&aframe.data, aframe.samples_per_channel)?;
                        aenc.frames_written += 1;
                    }
                }

                if raw_batch.len() >= batch_capacity {
                    flush_batch(
                        &mut raw_batch,
                        &mut active_batch_lease,
                        &mut active_batch_reserved,
                        &mut lookahead_queue,
                        &mut prev_encoded_thumb,
                        &mut video_encoder,
                        &mut writer,
                        &mut written,
                        &mut first_crop,
                        &mut crops,
                        &mut batches_executed,
                        &mut max_in_flight_frames,
                        &mut prepare_threads_peak,
                        &mut prepare_elapsed_us,
                        &mut encode_threads_peak,
                        &mut encode_elapsed_us,
                        &mut lookahead_max_buffered,
                        &mut lookahead_frames_analyzed,
                        &mut lookahead_scene_cuts,
                        &mut lookahead_qp_adjustments,
                        &mut compute_accel_frames,
                        &mut disk_flushes,
                        &mut bytes_written_during_capture,
                    )?;
                }
            }

            pts_ms += frame_step_ms;
            if stopped_now {
                break;
            }
            if let Some(limit) = limit {
                if pts_ms / frame_step_ms >= limit {
                    ended_by_limit = true;
                    break;
                }
            }
        }

        if automation.running() {
            let cause = if ended_by_limit {
                StopCause::Manual
            } else {
                StopCause::PlaybackEnded
            };
            let event = automation.stop(cause);
            events.push(event.to_json(pts_ms));
        }

        if first_recorded_pts_ms.is_none() {
            return Err(
                "The automation never saw playback content; nothing was recorded".to_owned(),
            );
        }

        // Flush any remaining partial batch and drain lookahead + encoder tails.
        flush_batch(
            &mut raw_batch,
            &mut active_batch_lease,
            &mut active_batch_reserved,
            &mut lookahead_queue,
            &mut prev_encoded_thumb,
            &mut video_encoder,
            &mut writer,
            &mut written,
            &mut first_crop,
            &mut crops,
            &mut batches_executed,
            &mut max_in_flight_frames,
            &mut prepare_threads_peak,
            &mut prepare_elapsed_us,
            &mut encode_threads_peak,
            &mut encode_elapsed_us,
            &mut lookahead_max_buffered,
            &mut lookahead_frames_analyzed,
            &mut lookahead_scene_cuts,
            &mut lookahead_qp_adjustments,
            &mut compute_accel_frames,
            &mut disk_flushes,
            &mut bytes_written_during_capture,
        )?;

        let mut active_writer = writer.ok_or("Streaming writer not initialized")?;
        while !lookahead_queue.is_empty() {
            encode_one(
                &mut lookahead_queue,
                &mut prev_encoded_thumb,
                &mut video_encoder,
                &mut active_writer,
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
        for pkt in video_encoder.flush()? {
            encode_threads_peak = encode_threads_peak.max(pkt.threads);
            encode_elapsed_us += pkt.elapsed_us;
            active_writer.write_video(
                last_recorded_pts_ms.unwrap_or(0),
                &pkt.sample,
                pkt.keyframe,
            )?;
            written += 1;
        }
        if let Some(ref mut aenc) = audio_encoder {
            for aframe in aenc.finish() {
                active_writer.write_audio(&aframe.data, aframe.samples_per_channel)?;
                aenc.frames_written += 1;
            }
        }
        active_writer.flush_to_disk()?;
        disk_flushes += 1;
        if let Ok(meta) = std::fs::metadata(&output) {
            bytes_written_during_capture = bytes_written_during_capture.max(meta.len());
        }

        let duration_ms = match (first_recorded_pts_ms, last_recorded_pts_ms) {
            (Some(first), Some(last)) => last.saturating_sub(first),
            _ => 0,
        };
        active_writer.finish(duration_ms.max(frame_step_ms))?;

        let bytes = std::fs::metadata(&output)
            .map(|m| m.len())
            .map_err(|e| format!("Cannot read the written file: {e}"))?;

        let mut automation_receipt = automation_json(&policy, mode, manual.is_some());
        automation_receipt["events"] = json!(events);
        automation_receipt["frames_recorded"] = json!(automation.frames_recorded());
        automation_receipt["started"] = json!(automation.started());

        let prepare_engine = if compute_accel_frames > 0 {
            match verified_compute {
                VerifiedComputeBackend::Npu => "npu",
                VerifiedComputeBackend::Gpu => "gpu",
                VerifiedComputeBackend::Cpu => {
                    if prepare_threads_peak > 1 {
                        "cpu-multicore"
                    } else {
                        "cpu-single"
                    }
                }
            }
        } else if prepare_threads_peak > 1 {
            "cpu-multicore"
        } else {
            "cpu-single"
        };
        let encode_engine = video_encoder.engine_name(encode_threads_peak);
        let audio_receipt = match audio_encoder {
            Some(ref aenc) => aenc.to_json(),
            None => json!({
                "present": false,
                "source": "none",
                "codec": "none",
                "frames_written": 0,
                "samples_encoded": 0,
            }),
        };

        let execution_receipt = json!({
            "resource_profile": profile.name(),
            "accelerator_policy": accel_policy.name(),
            "accelerators_enabled": accel_policy.allows_hardware(),
            "compute_memory_mode": profile.name(),
            "cpu_cores": plan.cpu_cores,
            "planned_workers": plan.workers,
            "requested_workers": plan.requested_workers,
            "prepare_threads_peak": prepare_threads_peak,
            "prepare_engine": prepare_engine,
            "encode_engine": encode_engine,
            "encode_threads_peak": encode_threads_peak,
            "prepare_elapsed_us": prepare_elapsed_us,
            "encode_elapsed_us": encode_elapsed_us,
            "compute_accel_frames": compute_accel_frames,
            "accelerator_fallbacks": accelerator_fallbacks,
            "queue_depth_configured": plan.queue_depth,
            "queue_uncapped": plan.queue_uncapped,
            "memory_uncapped": plan.memory_uncapped,
            "memory_ceiling_bytes": topology.memory.resident_ceiling_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "memory_reservations_made": memory_reservations_made,
            "streaming_write": true,
            "disk_flushes": disk_flushes,
            "bytes_written_during_capture": bytes_written_during_capture,
            "batches_executed": batches_executed,
            "max_in_flight_frames": max_in_flight_frames,
            "lookahead_configured": lookahead_depth,
            "lookahead_max_buffered": lookahead_max_buffered,
            "lookahead_frames_analyzed": lookahead_frames_analyzed,
            "lookahead_scene_cuts": lookahead_scene_cuts,
            "lookahead_qp_adjustments": lookahead_qp_adjustments,
            "duration_unbounded": duration_limit.unbounded,
            "duration_limit_source": duration_limit.source,
        });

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
            "duration_limit": duration_limit.to_json(),
            "fps": plan.fps,
            "timing": plan.timing,
            "container": plan.container,
            "codec": plan.codec,
            "rate_control": plan.rate_control,
            "bars": {
                "median": bars.to_json(),
                "first_crop": first_crop,
                "cropped_frames": crops,
            },
            "output_plan": plan.to_json(),
            "audio": audio_receipt,
            "accelerators": inventory.to_json(),
            "execution": execution_receipt,
            "automation": automation_receipt,
        }))
    })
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
    fn the_output_plan_never_downsizes_and_hits_the_broadcast_floor() {
        // A 640x360 picture targets the 720p floor, never the native height.
        let plan = auto_output_plan((640, 360), 30, ResourceProfile::Standard, None).expect("plan");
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
        assert_eq!(
            ResourceProfile::Performance.resolve_workers_for_cores(1, 0),
            1
        );
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(1, 0), 1);

        // On an 8-core host: Standard uses bounded multicore baseline (4 >= 2),
        // Performance uses all 8 cores, YOLO uses all 8 cores and lifts explicit caps.
        assert_eq!(ResourceProfile::Standard.resolve_workers_for_cores(8, 0), 4);
        assert_eq!(
            ResourceProfile::Performance.resolve_workers_for_cores(8, 0),
            8
        );
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(8, 0), 8);
        assert_eq!(
            ResourceProfile::Standard.resolve_workers_for_cores(8, 12),
            8
        );
        assert_eq!(
            ResourceProfile::Performance.resolve_workers_for_cores(8, 12),
            8
        );
        assert_eq!(ResourceProfile::Yolo.resolve_workers_for_cores(8, 12), 12);

        // Queue depth: bounded in Standard/Performance, uncapped in YOLO unless overridden.
        assert_eq!(
            ResourceProfile::Standard.resolve_queue_for_cores(8, 0),
            (8, false)
        );
        assert_eq!(
            ResourceProfile::Performance.resolve_queue_for_cores(8, 0),
            (32, false)
        );
        assert_eq!(
            ResourceProfile::Yolo.resolve_queue_for_cores(8, 0),
            (0, true)
        );
        assert_eq!(
            ResourceProfile::Yolo.resolve_queue_for_cores(8, 6),
            (6, false)
        );

        // On the live host, Standard never defaults to single-core on multicore machines.
        let cores = detected_cpu_cores();
        if cores > 1 {
            assert!(ResourceProfile::Standard.workers() >= 2);
        }
        assert_eq!(ResourceProfile::Performance.workers(), cores);
        assert_eq!(ResourceProfile::Yolo.workers(), cores);
        assert_eq!(ResourceProfile::Yolo.queue_depth(), 0);
        assert!(ResourceProfile::Standard.queue_depth() >= 4);
        assert!(ResourceProfile::parse("unknown").is_err());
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
        for field in [
            "action",
            "mode",
            "source",
            "output",
            "crop_top",
            "codec",
            "container",
            "rate_control",
            "keyframe_interval_seconds",
            "audio_bitrate_kbps",
            "accelerators",
            "content_start_streak",
            "content_end_streak",
            "stop_after_seconds",
            "silence_threshold_db",
            "motion_threshold",
        ] {
            assert!(
                PLAN_FIELDS.contains(&field) || CAPTURE_FIELDS.contains(&field),
                "{field} must appear in an allowlist"
            );
        }
    }

    #[test]
    fn numeric_inputs_reject_overflow_and_narrowing_without_panicking() {
        // field_positive must never narrow u64 -> u32.
        let mut map = Map::new();
        map.insert("fps".into(), json!(4_294_967_326u64));
        assert!(field_positive(&map, "fps").is_err());
        map.insert("fps".into(), json!(0u64));
        assert!(field_positive(&map, "fps").is_err());
        map.insert("fps".into(), json!(30u64));
        assert_eq!(field_positive(&map, "fps").unwrap(), Some(30));

        // field_non_negative must reject values above u32::MAX instead of clamping.
        let mut nn = Map::new();
        nn.insert("workers".into(), json!(4_294_967_326u64));
        assert!(field_non_negative(&nn, "workers").is_err());
        nn.insert("workers".into(), json!(0u64));
        assert_eq!(field_non_negative(&nn, "workers").unwrap(), Some(0));

        // Duration validation rejects u32::MAX without overflowing or panicking.
        assert!(validate_duration_seconds("duration_seconds", u32::MAX, 30).is_err());
        assert!(validate_duration_seconds("duration_seconds", u32::MAX, 1).is_err());
        assert!(validate_duration_seconds("duration_seconds", 60, 30).is_ok());

        // FPS bounds reject 0 and excessive rates.
        assert!(validate_fps(0).is_err());
        assert!(validate_fps(MAX_FPS + 1).is_err());
        assert_eq!(validate_fps(60).unwrap(), 60);

        // Fractions reject NaN, negative, and > 1.0.
        let mut frac = Map::new();
        frac.insert("motion_threshold".into(), json!(1.5));
        assert!(field_fraction(&frac, "motion_threshold").is_err());
        frac.insert("motion_threshold".into(), json!(-0.1));
        assert!(field_fraction(&frac, "motion_threshold").is_err());
        frac.insert("motion_threshold".into(), json!(0.25));
        assert_eq!(
            field_fraction(&frac, "motion_threshold").unwrap(),
            Some(0.25)
        );

        // Region parser rejects negative coords and u32 overflow.
        assert!(parse_region("-1,0,100,100").is_err());
        assert!(parse_region("0,0,5000000000,100").is_err());
    }

    #[test]
    fn pcm_rms_dbfs_and_configurable_automation_thresholds_work() {
        assert_eq!(pcm_rms_dbfs(&[]), None);
        let silence = vec![0.0f32; 1024];
        let silent_db = pcm_rms_dbfs(&silence).expect("silence has dB value");
        assert!(silent_db > -199.0 && silent_db <= -50.0);

        // Full-scale sine wave has RMS = 1/sqrt(2) ~= -3.01 dBFS.
        let tone: Vec<f32> = (0..1024)
            .map(|i| (2.0 * std::f32::consts::PI * i as f32 / 32.0).sin())
            .collect();
        let tone_db = pcm_rms_dbfs(&tone).expect("tone has dB value");
        assert!(tone_db > -4.0 && tone_db < -2.0, "got {tone_db}");

        // Custom start/end streaks, silence threshold, and stop_after_seconds.
        let mut policy = AutomationPolicy::standard_auto();
        policy.content_start_streak = 2;
        policy.content_end_streak = 3;
        policy.silence_threshold_db = -35.0;
        let mut auto = SharedAutomation::new(policy);

        let loud = FrameSignal {
            content: true,
            motion: 0.1,
            audio_rms: tone_db,
        };
        assert!(auto.observe(0, &loud).is_empty());
        assert_eq!(auto.observe(33, &loud), vec![AutomationEvent::Started]);

        let quiet = FrameSignal {
            content: true,
            motion: 0.1,
            audio_rms: -40.0,
        };
        assert!(auto.observe(66, &quiet).is_empty());
        assert!(auto.observe(99, &quiet).is_empty());
        assert_eq!(
            auto.observe(132, &quiet),
            vec![AutomationEvent::Stopped(StopCause::AudioSilence)]
        );
    }

    #[test]
    fn accelerator_policy_and_output_format_enums_parse_and_default_truthfully() {
        assert_eq!(AcceleratorPolicy::default(), AcceleratorPolicy::Auto);
        assert!(AcceleratorPolicy::Auto.allows_hardware());
        assert!(!AcceleratorPolicy::Cpu.allows_hardware());
        assert_eq!(
            ResourceProfile::Yolo.compute_memory_mode(),
            disc_os_ffi::compute::ComputeMemoryMode::Yolo
        );
        assert_eq!(OutputCodec::parse("hevc").unwrap(), OutputCodec::Hevc);
        assert_eq!(OutputCodec::parse("av1").unwrap(), OutputCodec::Av1);
        assert!(OutputCodec::parse("vp2").is_err());
        assert_eq!(OutputContainer::parse("mkv").unwrap(), OutputContainer::Mkv);
        assert_eq!(OutputContainer::parse("mov").unwrap(), OutputContainer::Mov);
        assert!(OutputContainer::parse("flv").is_err());
        assert_eq!(
            OutputRateControl::parse("vbr").unwrap(),
            OutputRateControl::Vbr
        );
        assert_eq!(
            OutputRateControl::parse("crf").unwrap(),
            OutputRateControl::Crf
        );
        assert!(OutputRateControl::parse("bogus").is_err());
    }

    #[test]
    fn capture_duration_limit_has_no_artificial_live_cap_and_is_configurable() {
        // Default (Standard/Performance, no configured limits) is unbounded:
        // no 30-minute or other artificial ceiling applies.
        let std_default =
            resolve_capture_limit(ResourceProfile::Standard, 30, None, None, 0, 0).unwrap();
        assert!(std_default.unbounded);
        assert_eq!(std_default.frame_limit, None);
        assert_eq!(std_default.duration_seconds, 0);
        assert_eq!(std_default.source, "unbounded");

        let perf_default =
            resolve_capture_limit(ResourceProfile::Performance, 60, None, None, 0, 0).unwrap();
        assert!(perf_default.unbounded);
        assert_eq!(perf_default.frame_limit, None);

        // YOLO lifts saved default duration limits so capture runs unbounded.
        let yolo_lifted =
            resolve_capture_limit(ResourceProfile::Yolo, 30, None, None, 1800, 0).unwrap();
        assert!(yolo_lifted.unbounded);
        assert_eq!(yolo_lifted.frame_limit, None);
        assert_eq!(yolo_lifted.source, "yolo_unbounded");

        // Explicit stop_after_seconds > 30 minutes (e.g. 2 hours) is never
        // truncated by a competing live cap.
        let long_stop =
            resolve_capture_limit(ResourceProfile::Standard, 30, None, None, 600, 7200).unwrap();
        assert!(long_stop.unbounded);
        assert_eq!(long_stop.frame_limit, None);
        assert_eq!(long_stop.source, "stop_after_seconds");

        // Verify SharedAutomation honors stop_after_seconds past 30 minutes,
        // both with auto_stop enabled and disabled.
        for auto_stop in [true, false] {
            let mut policy = AutomationPolicy::standard_auto();
            policy.auto_start = false;
            policy.auto_stop = auto_stop;
            policy.stop_after_seconds = 7200;
            let mut auto = SharedAutomation::new(policy);
            assert!(auto.begin(0).is_some());
            let active = FrameSignal {
                content: true,
                motion: 0.2,
                audio_rms: -12.0,
            };
            // At 30 minutes (1,800,000 ms) and 1 hour (3,600,000 ms), recording stays active.
            assert!(auto.observe(1_800_000, &active).is_empty());
            assert!(auto.running());
            assert!(auto.observe(3_600_000, &active).is_empty());
            assert!(auto.running());
            assert!(auto.observe(7_199_999, &active).is_empty());
            assert!(auto.running());
            // At exactly 2 hours (7,200,000 ms), stop_after_seconds stops cleanly.
            assert_eq!(
                auto.observe(7_200_000, &active),
                vec![AutomationEvent::Stopped(StopCause::DurationLimit)]
            );
            assert!(!auto.running());
        }

        // Runtime-configured duration_seconds via settings works in Standard mode,
        // and explicit request duration_seconds=0 overrides it back to unbounded.
        let from_settings =
            resolve_capture_limit(ResourceProfile::Standard, 30, None, None, 90, 0).unwrap();
        assert!(!from_settings.unbounded);
        assert_eq!(from_settings.duration_seconds, 90);
        assert_eq!(from_settings.frame_limit, Some(2700));
        assert_eq!(from_settings.source, "settings_duration_seconds");

        let explicit_unbounded =
            resolve_capture_limit(ResourceProfile::Standard, 30, None, Some(0), 90, 0).unwrap();
        assert!(explicit_unbounded.unbounded);
        assert_eq!(explicit_unbounded.frame_limit, None);
        assert_eq!(explicit_unbounded.source, "unbounded");

        // Explicit duration_seconds past 30 minutes (e.g. 5400s = 90 min) is accepted.
        let explicit_long =
            resolve_capture_limit(ResourceProfile::Standard, 30, None, Some(5400), 0, 0).unwrap();
        assert!(!explicit_long.unbounded);
        assert_eq!(explicit_long.duration_seconds, 5400);
        assert_eq!(explicit_long.frame_limit, Some(5400 * 30));
        assert_eq!(explicit_long.source, "duration_seconds");

        // Overflowing duration_seconds still returns a clean error without panicking.
        assert!(
            resolve_capture_limit(ResourceProfile::Standard, 30, None, Some(u32::MAX), 0, 0)
                .is_err()
        );
    }
}
