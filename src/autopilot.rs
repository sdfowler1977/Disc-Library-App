//! Measured media autopilot: probe, measure compute, propose, review/accept,
//! execute hardware-accelerated conversion, verify/repair, receipt, and undo.
//!
//! Workflow contract:
//! * **Measured compute & default accelerators (R4/R16/R20):** every plan and
//!   execution discovers the live host compute topology (CPU cores, bounded
//!   multicore workers, R16 memory policy & ceiling, unified memory), probes
//!   eligible accelerators (GPU/NPU/DSP and native hardware video encoders),
//!   and enables measured accelerators by default with truthful deterministic
//!   multicore CPU fallback.
//! * **Deterministic authority & R13 approval boundary:** the pure-Rust
//!   decision engine works at full capability without AI. When an AI peer is
//!   configured and enabled, its suggestions are validated against both schema
//!   bounds and measured media/hardware semantics, then staged as a reviewable
//!   proposal (`propose` or `plan` returning `pending_acceptance`). An AI-refined
//!   plan is never persisted into the library or executed until the user
//!   explicitly accepts (optionally editing) it via `accept`.
//! * **Real media processing, verification & R18 repair loop:** `execute` runs
//!   the in-process pure-Rust conversion/mastering pipeline (`file_convert`),
//!   independently verifies the produced artifact (bytes, SHA-256, container &
//!   stream re-probe, never-downgrade floor), runs a deterministic semantic
//!   repair pass on detected output defects, and learns from repeated user
//!   overrides via `recipe_history` (numeric fingerprints only, zero digital
//!   trail).
//! * **Reversible filing (R14):** every decision records its journal entry and
//!   folder ownership; `undo` restores the prior plan and removes only an empty
//!   folder created by Autopilot, preserving any produced or user-added files.

use crate::disc::R;
use crate::quality::Quality;
use crate::{ai_providers, file_convert, file_intake, hw_encoder_tuning, queue, recipe_history};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static PROPOSAL_SEQ: AtomicU64 = AtomicU64::new(1);

/// How a source reached the product.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Origin {
    /// A file the user dropped in.
    #[default]
    File,
    /// A disc in the drive.
    Disc,
    /// A capture session.
    Capture,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Disc => "disc",
            Self::Capture => "capture",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "file" => Self::File,
            "disc" => Self::Disc,
            "capture" => Self::Capture,
            _ => return None,
        })
    }
}

/// What the autopilot saw and what it concluded about it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observation {
    /// What the user called the source.
    pub label: String,
    /// How the source reached the product.
    pub origin: Origin,
    /// Local source path when probed from a file on disk (never sent to external AI peers).
    pub source_path: Option<PathBuf>,
    /// What the container states.
    pub media: Option<file_intake::MediaInfo>,
    /// What the survey concluded about the source.
    pub survey: Option<file_intake::Restoration>,
}

impl Observation {
    /// Probe a file with the product's own container survey and classify it.
    /// The survey is pure Rust: no external program runs and nothing is
    /// written.
    pub fn probe_file(path: &Path) -> R<Self> {
        if !path.is_file() {
            return Err(format!("Cannot read the source file {}", path.display()));
        }
        let media = file_intake::probe(path)?;
        if media.size_bytes == 0 {
            return Err("The source file is empty".into());
        }
        let mut obs = Self::measured(&label_from_path(path), Origin::File, media);
        obs.source_path = Some(canonical_source_path(path));
        Ok(obs)
    }

    /// Build an observation from what a caller already measured.
    pub fn measured(label: &str, origin: Origin, media: file_intake::MediaInfo) -> Self {
        let survey = file_intake::classify(&media);
        Self {
            label: clean_label(label),
            origin,
            source_path: None,
            media: Some(media),
            survey: Some(survey),
        }
    }

    /// A source the product has not measured yet.
    pub fn unmeasured(label: &str, origin: Origin) -> Self {
        Self {
            label: clean_label(label),
            origin,
            source_path: None,
            media: None,
            survey: None,
        }
    }

    /// The picture size the source states.
    pub fn height(&self) -> Option<u32> {
        self.media
            .as_ref()?
            .video
            .map(|v| v.height)
            .filter(|h| *h > 0)
    }

    /// The picture width the source states.
    pub fn width(&self) -> Option<u32> {
        self.media
            .as_ref()?
            .video
            .map(|v| v.width)
            .filter(|w| *w > 0)
    }

    /// Whether the measured source carries a video stream.
    pub fn has_video(&self) -> bool {
        self.media.as_ref().is_some_and(|m| m.video.is_some())
    }

    /// Whether the measured source carries an audio stream.
    pub fn has_audio(&self) -> bool {
        self.media.as_ref().is_some_and(|m| m.audio.is_some())
    }

    /// Whether the measured source is audio-only (audio present, no video).
    pub fn is_audio_only(&self) -> bool {
        self.media
            .as_ref()
            .is_some_and(|m| m.video.is_none() && m.audio.is_some())
    }

    /// The running time the source states.
    pub fn duration_ms(&self) -> Option<u64> {
        self.media.as_ref().and_then(|m| m.duration_ms)
    }

    /// The exact rational frame rate `(num, den)` the source states, when known.
    pub fn fps(&self) -> Option<(u32, u32)> {
        self.media
            .as_ref()?
            .video
            .and_then(|v| v.fps)
            .filter(|&(n, d)| n > 0 && d > 0)
    }

    /// Whether the survey found this condition.
    pub fn finds(&self, issue: file_intake::SignalIssue) -> bool {
        self.survey
            .as_ref()
            .is_some_and(|s| s.issues.contains(&issue))
    }

    /// Compute a numeric source fingerprint (zero identity / zero path) for
    /// R18 local recipe-history lookup.
    pub fn fingerprint(&self) -> u64 {
        let video = self.media.as_ref().and_then(|m| m.video);
        let audio = self.media.as_ref().and_then(|m| m.audio);
        let summary = json!({
            "origin": self.origin.name(),
            "container": self.media.as_ref().map(|m| m.container.name()),
            "video_codec": video.map(|v| v.codec.name()),
            "width": video.map(|v| v.width),
            "height": video.map(|v| v.height),
            "interlaced": video.and_then(|v| v.interlaced),
            "audio_codec": audio.map(|a| a.codec.name()),
            "sample_rate": audio.and_then(|a| a.sample_rate),
            "channels": audio.and_then(|a| a.channels),
            "era": self.survey.as_ref().and_then(|s| s.era).map(|e| e.name()),
        });
        recipe_history::source_fingerprint(summary.to_string().as_bytes())
    }
}

/// What kind of source the plan is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceClass {
    /// A recording from an analogue tape.
    Tape,
    /// A recording from an analogue broadcast or disc.
    Broadcast,
    /// A recording made on a personal computer.
    HomeRecording,
    /// A recording from a digital master.
    Modern,
    /// The source does not say enough to place it.
    Unknown,
}

impl SourceClass {
    pub const ALL: [SourceClass; 5] = [
        SourceClass::Tape,
        SourceClass::Broadcast,
        SourceClass::HomeRecording,
        SourceClass::Modern,
        SourceClass::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Tape => "tape",
            Self::Broadcast => "broadcast",
            Self::HomeRecording => "home-recording",
            Self::Modern => "modern",
            Self::Unknown => "unknown",
        }
    }

    /// The name a peer may use for this class.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "tape" | "analogue-tape" | "analog-tape" => Self::Tape,
            "broadcast" | "analogue-broadcast" | "analog-broadcast" => Self::Broadcast,
            "home-recording" | "home" | "personal-computer" => Self::HomeRecording,
            "modern" | "digital" => Self::Modern,
            "unknown" | "unclassified" => Self::Unknown,
            _ => return None,
        })
    }

    /// The folder finished work of this class is filed in.
    pub fn folder(self) -> &'static str {
        match self {
            Self::Tape => "Tape Recordings",
            Self::Broadcast => "Broadcasts",
            Self::HomeRecording => "Home Recordings",
            Self::Modern => "Movies",
            Self::Unknown => "Unsorted",
        }
    }
}

/// How much repair the plan allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    /// Keep the source as it looks and deliver it.
    Faithful,
    /// Repair what the survey found and lift the picture to the archival size.
    Archival,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faithful => "faithful",
            Self::Archival => "archival",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "faithful" => Self::Faithful,
            "archival" => Self::Archival,
            _ => return None,
        })
    }
}

/// The picture size the plan asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// Leave the picture at the size the source carries.
    Keep,
    Frame480,
    Frame720,
    Frame1080,
    Frame2160,
}

impl Target {
    pub const ALL: [Target; 5] = [
        Target::Keep,
        Target::Frame480,
        Target::Frame720,
        Target::Frame1080,
        Target::Frame2160,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Frame480 => "480p",
            Self::Frame720 => "720p",
            Self::Frame1080 => "1080p",
            Self::Frame2160 => "2160p",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "keep" | "source" => Self::Keep,
            "480p" | "480" => Self::Frame480,
            "720p" | "720" => Self::Frame720,
            "1080p" | "1080" => Self::Frame1080,
            "2160p" | "2160" => Self::Frame2160,
            _ => return None,
        })
    }

    /// Nearest standard target for a height in pixels.
    pub fn from_height(height: u32) -> Self {
        match height {
            0 => Self::Keep,
            1..=576 => Self::Frame480,
            577..=899 => Self::Frame720,
            900..=1440 => Self::Frame1080,
            _ => Self::Frame2160,
        }
    }

    /// The line count the delivery size asks for. Zero keeps the source size.
    pub fn height(self) -> u32 {
        match self {
            Self::Keep => 0,
            Self::Frame480 => 480,
            Self::Frame720 => 720,
            Self::Frame1080 => 1080,
            Self::Frame2160 => 2160,
        }
    }
}

/// How the finished file is marked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chaptering {
    /// No marks.
    None,
    /// Marks where the picture changes.
    Scene,
    /// Marks at a fixed interval.
    Fixed,
}

impl Chaptering {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Scene => "scene",
            Self::Fixed => "fixed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "scene" | "scenes" => Self::Scene,
            "fixed" | "interval" => Self::Fixed,
            _ => return None,
        })
    }
}

/// Which encoder the plan asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncoderProfile {
    /// The multicore software encoder, which is always present.
    Software,
    /// A measured host hardware video encoder, when the machine has one.
    Hardware,
}

impl EncoderProfile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Hardware => "hardware",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "software" | "cpu" => Self::Software,
            "hardware" | "hw" => Self::Hardware,
            _ => return None,
        })
    }
}

/// Output container/format produced when executing an Autopilot plan.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OutputFormat {
    #[default]
    Mp4,
    Mkv,
    Mov,
    Flac,
    Wav,
    M4a,
    Ac3,
}

impl OutputFormat {
    pub const ALL: [OutputFormat; 7] = [
        OutputFormat::Mp4,
        OutputFormat::Mkv,
        OutputFormat::Mov,
        OutputFormat::Flac,
        OutputFormat::Wav,
        OutputFormat::M4a,
        OutputFormat::Ac3,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::M4a => "m4a",
            Self::Ac3 => "ac3",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(
            match s
                .trim()
                .trim_start_matches('.')
                .to_ascii_lowercase()
                .as_str()
            {
                "mp4" | "m4v" => Self::Mp4,
                "mkv" => Self::Mkv,
                "mov" => Self::Mov,
                "flac" => Self::Flac,
                "wav" | "wave" => Self::Wav,
                "m4a" => Self::M4a,
                "ac3" => Self::Ac3,
                _ => return None,
            },
        )
    }

    pub fn is_audio_only(self) -> bool {
        matches!(self, Self::Flac | Self::Wav | Self::M4a | Self::Ac3)
    }
}

/// Live measured compute topology and hardware accelerator assessment (R4/R16/R20).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeAssessment {
    pub cpu_cores: usize,
    pub worker_threads: usize,
    pub memory_policy: String,
    pub system_total_bytes: u64,
    pub resident_ceiling_bytes: u64,
    pub unified_memory: bool,
    pub accelerator_requested: String,
    pub accelerator_selected: String,
    pub accelerator_reason: String,
    pub eligible_accelerators: Vec<String>,
    pub hardware_encoder_available: bool,
    pub encoder_platform: String,
    pub fallback_to_cpu: bool,
    pub fallback_reason: Option<String>,
}

fn probe_host_hardware_video_encoder() -> bool {
    static HW_VIDEO_ENCODER: OnceLock<bool> = OnceLock::new();
    *HW_VIDEO_ENCODER.get_or_init(|| {
        #[cfg(windows)]
        {
            disc_os_ffi::media_mf::hardware_encoder_available(
                disc_os_ffi::media_mf::VideoCodec::H264,
                disc_os_ffi::media_mf::PixelFormat::Nv12,
            )
        }
        #[cfg(not(windows))]
        {
            hw_encoder_tuning::EncoderPlatform::host().product_uses_hardware_encoder()
        }
    })
}

impl ComputeAssessment {
    /// Discover the live host compute topology, R16 resource policy, eligible
    /// accelerators, and hardware video encoder capability.
    pub fn measure() -> Self {
        let accel_opts = crate::accelerator::options();
        let cpu_forced = accel_opts.accelerator.eq_ignore_ascii_case("cpu");
        let topology = crate::media_pipeline::active_topology(!cpu_forced);
        let accel_report = if cpu_forced {
            crate::accelerator::status()
        } else {
            crate::accelerator::probe()
        };
        let selected = accel_report["selected"]
            .as_str()
            .unwrap_or("cpu")
            .to_owned();
        let reason = accel_report["reason"]
            .as_str()
            .unwrap_or("Multicore CPU baseline")
            .to_owned();
        let eligible: Vec<String> = accel_report["devices"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|d| d["available"] == true && d["backend"].as_str() != Some("cpu"))
            .filter_map(|d| d["id"].as_str().map(str::to_owned))
            .collect();
        let platform = hw_encoder_tuning::EncoderPlatform::host();
        let hw_enc_available = !cpu_forced && probe_host_hardware_video_encoder();
        let fallback_to_cpu = !hw_enc_available && selected == "cpu";
        let fallback_reason = if cpu_forced {
            Some("Hardware accelerators disabled by policy; using multicore CPU".to_owned())
        } else if fallback_to_cpu {
            Some(reason.clone())
        } else if !hw_enc_available {
            Some(format!(
                "{} hardware video encoder unavailable; using multicore CPU encoder",
                platform.label()
            ))
        } else {
            None
        };
        let memory_policy = match topology.memory.policy {
            crate::media_pipeline::types::MemoryPolicy::Standard => "standard",
            crate::media_pipeline::types::MemoryPolicy::Performance => "performance",
            crate::media_pipeline::types::MemoryPolicy::Yolo => "yolo",
        }
        .to_owned();
        Self {
            cpu_cores: topology.cpu_cores,
            worker_threads: topology.default_workers,
            memory_policy,
            system_total_bytes: topology.memory.total_system_bytes,
            resident_ceiling_bytes: topology.memory.resident_ceiling_bytes,
            unified_memory: topology.memory.unified_memory,
            accelerator_requested: accel_opts.accelerator,
            accelerator_selected: selected,
            accelerator_reason: reason,
            eligible_accelerators: eligible,
            hardware_encoder_available: hw_enc_available,
            encoder_platform: platform.label().to_owned(),
            fallback_to_cpu,
            fallback_reason,
        }
    }

    /// Construct a deterministic CPU-only compute profile (for explicit CPU
    /// fallback tests and verification).
    #[cfg(test)]
    pub fn cpu_only(cpu_cores: usize) -> Self {
        let cores = cpu_cores.max(1);
        Self {
            cpu_cores: cores,
            worker_threads: cores,
            memory_policy: "standard".to_owned(),
            system_total_bytes: 32 * 1024 * 1024 * 1024,
            resident_ceiling_bytes: 16 * 1024 * 1024 * 1024,
            unified_memory: cfg!(target_arch = "aarch64"),
            accelerator_requested: "cpu".to_owned(),
            accelerator_selected: "cpu".to_owned(),
            accelerator_reason: "CPU multicore baseline".to_owned(),
            eligible_accelerators: Vec::new(),
            hardware_encoder_available: false,
            encoder_platform: hw_encoder_tuning::EncoderPlatform::host()
                .label()
                .to_owned(),
            fallback_to_cpu: true,
            fallback_reason: Some(
                "No hardware video encoder available; using multicore CPU".to_owned(),
            ),
        }
    }

    /// Construct a deterministic hardware-accelerated compute profile (for tests).
    #[cfg(test)]
    pub fn with_hardware(cpu_cores: usize, accelerator: &str, platform: &str) -> Self {
        let cores = cpu_cores.max(1);
        Self {
            cpu_cores: cores,
            worker_threads: cores,
            memory_policy: "standard".to_owned(),
            system_total_bytes: 64 * 1024 * 1024 * 1024,
            resident_ceiling_bytes: 32 * 1024 * 1024 * 1024,
            unified_memory: cfg!(target_arch = "aarch64"),
            accelerator_requested: "auto".to_owned(),
            accelerator_selected: accelerator.to_owned(),
            accelerator_reason: format!("{accelerator} available within measured budget"),
            eligible_accelerators: vec![format!("{accelerator}:0")],
            hardware_encoder_available: true,
            encoder_platform: platform.to_owned(),
            fallback_to_cpu: false,
            fallback_reason: None,
        }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "cpu_cores": self.cpu_cores,
            "worker_threads": self.worker_threads,
            "memory_policy": self.memory_policy,
            "system_total_bytes": self.system_total_bytes,
            "resident_ceiling_bytes": self.resident_ceiling_bytes,
            "unified_memory": self.unified_memory,
            "accelerator_requested": self.accelerator_requested,
            "accelerator_selected": self.accelerator_selected,
            "accelerator_reason": self.accelerator_reason,
            "eligible_accelerators": self.eligible_accelerators,
            "hardware_encoder_available": self.hardware_encoder_available,
            "encoder_platform": self.encoder_platform,
            "fallback_to_cpu": self.fallback_to_cpu,
            "fallback_reason": self.fallback_reason,
        })
    }

    pub fn from_value(v: &Value) -> Option<Self> {
        Some(Self {
            cpu_cores: v["cpu_cores"].as_u64()? as usize,
            worker_threads: v["worker_threads"].as_u64()? as usize,
            memory_policy: v["memory_policy"].as_str()?.to_owned(),
            system_total_bytes: v["system_total_bytes"].as_u64()?,
            resident_ceiling_bytes: v["resident_ceiling_bytes"].as_u64()?,
            unified_memory: v["unified_memory"].as_bool().unwrap_or(false),
            accelerator_requested: v["accelerator_requested"]
                .as_str()
                .unwrap_or("auto")
                .to_owned(),
            accelerator_selected: v["accelerator_selected"]
                .as_str()
                .unwrap_or("cpu")
                .to_owned(),
            accelerator_reason: v["accelerator_reason"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            eligible_accelerators: v["eligible_accelerators"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
            hardware_encoder_available: v["hardware_encoder_available"].as_bool().unwrap_or(false),
            encoder_platform: v["encoder_platform"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            fallback_to_cpu: v["fallback_to_cpu"].as_bool().unwrap_or(true),
            fallback_reason: v["fallback_reason"].as_str().map(str::to_owned),
        })
    }
}

/// Parse a Premiere-compatible video codec choice into its canonical key.
pub fn parse_video_codec(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "h264" | "avc" | "avc1" => Some("h264"),
        "h264_intra" | "intra" | "all_intra" | "mezzanine" | "mezzanine_intra" => {
            Some("h264_intra")
        }
        "hevc" | "h265" | "hvc1" => Some("hevc"),
        "av1" | "av01" => Some("av1"),
        "none" => Some("none"),
        _ => None,
    }
}

/// Parse a Premiere-compatible video rate-control mode into its canonical key.
pub fn parse_rate_control(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "vbr" | "vbr_1pass" | "vbr1" | "1pass" => Some("vbr_1pass"),
        "vbr_2pass" | "vbr2" | "2pass" => Some("vbr_2pass"),
        "cbr" => Some("cbr"),
        "cqp" => Some("cqp"),
        "crf" => Some("crf"),
        "audio" => Some("audio"),
        _ => None,
    }
}

/// Parse a frame rate string (`"23.976"`, `"24"`, `"25"`, `"29.97"`, `"30"`,
/// `"50"`, `"59.94"`, `"60"`, or exact rational `"num/den"`) into `(num, den)`.
pub fn parse_frame_rate(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed {
        "23.976" | "23.98" => return Some((24_000, 1_001)),
        "29.97" => return Some((30_000, 1_001)),
        "59.94" => return Some((60_000, 1_001)),
        "119.88" => return Some((120_000, 1_001)),
        _ => {}
    }
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num: u32 = num_s.trim().parse().ok()?;
        let den: u32 = den_s.trim().parse().ok()?;
        if num == 0 || den == 0 {
            return None;
        }
        return Some((num, den));
    }
    if let Ok(whole) = trimmed.parse::<u32>() {
        if whole > 0 {
            return Some((whole, 1));
        }
        return None;
    }
    // Decimal rates must survive review and serialization without rounding
    // to thousandths. Reduce before narrowing to the container clock widths.
    let (mantissa, exponent) = match trimmed.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (trimmed, 0),
    };
    let mantissa = mantissa.strip_prefix('+').unwrap_or(mantissa);
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let fraction = fraction.trim_end_matches('0');
    if !whole
        .bytes()
        .chain(fraction.bytes())
        .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut n: u128 = format!("{whole}{fraction}").parse().ok()?;
    if n == 0 {
        return None;
    }
    let places = i32::try_from(fraction.len()).ok()?.checked_sub(exponent)?;
    let scale = 10u128.checked_pow(places.unsigned_abs())?;
    let d = if places > 0 {
        scale
    } else {
        n = n.checked_mul(scale)?;
        1
    };
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    Some((u32::try_from(n / a).ok()?, u32::try_from(d / a).ok()?))
}

fn format_frame_rate(fps: (u32, u32)) -> String {
    if fps.1 == 1 {
        format!("{}", fps.0)
    } else {
        format!("{}/{}", fps.0, fps.1)
    }
}

/// The complete recipe for one source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// What kind of source this is.
    pub source_class: SourceClass,
    /// How much repair the plan allows.
    pub tier: Tier,
    /// The picture size the plan asks for.
    pub target: Target,
    /// How the finished file is marked.
    pub chaptering: Chaptering,
    /// The minutes between marks, for fixed chaptering.
    pub chapter_interval_minutes: u16,
    /// Which encoder the plan asks for.
    pub encoder: EncoderProfile,
    /// Output container/audio format for execution.
    pub output_format: OutputFormat,
    /// The name the finished work carries.
    pub label: String,
    /// Video codec (`"h264"`, `"h264_intra"`, `"hevc"`, `"av1"`, or `"none"` for audio-only).
    pub video_codec: String,
    /// Rate control mode (`"vbr_1pass"`, `"vbr_2pass"`, `"cbr"`, `"cqp"`, `"crf"`, or `"audio"`).
    pub rate_control: String,
    /// Optional explicit average video bitrate target in kbps.
    pub target_bitrate_kbps: Option<u32>,
    /// Optional explicit maximum peak bitrate ceiling in kbps (VBR/CRF VBV cap).
    pub max_bitrate_kbps: Option<u32>,
    /// Optional CRF target in tenths (`0..=510` -> `0.0..=51.0`).
    pub crf_tenths: Option<u16>,
    /// Optional constant quantizer (`0..=51`).
    pub cqp: Option<u8>,
    /// Enforce constant frame rate (`true` by default for video ingest compatibility).
    pub constant_frame_rate: bool,
    /// Optional explicit target CFR frame rate rational `(num, den)`.
    pub frame_rate: Option<(u32, u32)>,
    /// Optional Premiere-style lossless A/V resync offset in milliseconds.
    pub audio_resync_ms: Option<i64>,
    /// Optional lossless video clock speed ratio in parts-per-million (`1_000_000` = `1.0`).
    pub audio_speed_ratio_ppm: Option<u32>,
}

impl Plan {
    /// The folder the finished work is filed in, under the library root.
    pub fn destination(&self) -> String {
        format!(
            "{}/{}",
            self.source_class.folder(),
            safe_path_component(&self.label, 0)
        )
    }

    /// Default output file name inside the destination folder.
    pub fn output_filename(&self) -> String {
        let ext = self.output_format.name();
        let stem = safe_path_component(&self.label, ext.len() + 1);
        format!("{stem}.{ext}")
    }

    /// Put the plan's picture size and encoder choice into a job configuration.
    pub fn configure(&self, cfg: &mut queue::Config) {
        cfg.height = self.target.height();
        cfg.hw = self.encoder == EncoderProfile::Hardware;
    }

    /// Numeric recipe vector for R18 `RecipeHistory` override learning.
    pub fn to_history_recipe(&self) -> recipe_history::Recipe {
        let height = self.target.height();
        let (default_kbps, denoise, sharpen, deband, stabilize) = match self.tier {
            Tier::Faithful => (8_000, 0.2, 0.1, 0.1, 0.0),
            Tier::Archival => (14_000, 0.7, 0.5, 0.4, 0.3),
        };
        let bitrate_kbps = self.target_bitrate_kbps.unwrap_or(default_kbps);
        recipe_history::Recipe {
            height,
            bitrate_kbps,
            denoise,
            sharpen,
            deband,
            stabilize,
        }
    }

    /// The plan as the typed document the product passes around.
    pub fn to_value(&self) -> Value {
        json!({
            "source_class": self.source_class.name(),
            "tier": self.tier.name(),
            "target": self.target.name(),
            "chaptering": self.chaptering.name(),
            "chapter_interval_minutes": self.chapter_interval_minutes,
            "encoder": self.encoder.name(),
            "output_format": self.output_format.name(),
            "label": self.label,
            "destination": self.destination(),
            "video_codec": self.video_codec,
            "rate_control": self.rate_control,
            "target_bitrate_kbps": self.target_bitrate_kbps,
            "max_bitrate_kbps": self.max_bitrate_kbps,
            "crf": self.crf_tenths.map(|t| f64::from(t) / 10.0),
            "cqp": self.cqp,
            "constant_frame_rate": self.constant_frame_rate,
            "frame_rate": self.frame_rate.map(format_frame_rate),
            "audio_resync_ms": self.audio_resync_ms,
            "audio_speed_ratio": self.audio_speed_ratio_ppm.map(|p| f64::from(p) / 1_000_000.0),
        })
    }

    /// The plan a typed document carries. A field the document states badly
    /// is not a plan.
    pub fn from_value(value: &Value) -> Option<Self> {
        let source_class = SourceClass::parse(value["source_class"].as_str()?)?;
        let tier = Tier::parse(value["tier"].as_str()?)?;
        let target = Target::parse(value["target"].as_str()?)?;
        let chaptering = Chaptering::parse(value["chaptering"].as_str()?)?;
        let encoder = EncoderProfile::parse(value["encoder"].as_str()?)?;
        let minutes = value["chapter_interval_minutes"].as_u64()?;
        let output_format = match value.get("output_format").and_then(Value::as_str) {
            Some(fmt) => OutputFormat::parse(fmt)?,
            None => OutputFormat::Mp4,
        };
        let label = clean_label(value["label"].as_str()?);
        let default_codec = if output_format.is_audio_only() {
            "none"
        } else {
            "h264"
        };
        let video_codec = match value.get("video_codec").and_then(Value::as_str) {
            Some(raw) => parse_video_codec(raw)?.to_owned(),
            None => default_codec.to_owned(),
        };
        let default_rc = if output_format.is_audio_only() {
            "audio"
        } else {
            "vbr_1pass"
        };
        let rate_control = match value.get("rate_control").and_then(Value::as_str) {
            Some(raw) => parse_rate_control(raw)?.to_owned(),
            None => default_rc.to_owned(),
        };
        let target_bitrate_kbps = match value.get("target_bitrate_kbps") {
            Some(Value::Null) | None => None,
            Some(v) => Some(u32::try_from(v.as_u64()?).ok()?),
        };
        let max_bitrate_kbps = match value.get("max_bitrate_kbps") {
            Some(Value::Null) | None => None,
            Some(v) => Some(u32::try_from(v.as_u64()?).ok()?),
        };
        let crf_tenths = match value.get("crf") {
            Some(Value::Null) | None => None,
            Some(v) => {
                let f = v.as_f64()?;
                if !f.is_finite() || !(0.0..=51.0).contains(&f) {
                    return None;
                }
                Some((f * 10.0).round() as u16)
            }
        };
        let cqp = match value.get("cqp") {
            Some(Value::Null) | None => None,
            Some(v) => {
                let q = v.as_u64()?;
                if q > 51 {
                    return None;
                }
                Some(q as u8)
            }
        };
        let constant_frame_rate = value
            .get("constant_frame_rate")
            .and_then(Value::as_bool)
            .unwrap_or(!output_format.is_audio_only());
        let frame_rate = match value.get("frame_rate") {
            Some(Value::Null) | None => None,
            Some(v) => Some(parse_frame_rate(v.as_str()?)?),
        };
        let audio_resync_ms = match value.get("audio_resync_ms") {
            Some(Value::Null) | None => None,
            Some(v) => Some(v.as_i64()?),
        };
        let audio_speed_ratio_ppm = match value.get("audio_speed_ratio") {
            Some(Value::Null) | None => None,
            Some(v) => {
                let f = v.as_f64()?;
                if !f.is_finite() || !(0.5..=2.0).contains(&f) {
                    return None;
                }
                Some((f * 1_000_000.0).round() as u32)
            }
        };
        Some(Self {
            source_class,
            tier,
            target,
            chaptering,
            chapter_interval_minutes: u16::try_from(minutes).ok()?,
            encoder,
            output_format,
            label,
            video_codec,
            rate_control,
            target_bitrate_kbps,
            max_bitrate_kbps,
            crf_tenths,
            cqp,
            constant_frame_rate,
            frame_rate,
            audio_resync_ms,
            audio_speed_ratio_ppm,
        })
    }
}

/// Structured field difference between two plans for user review (R13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanDiff {
    pub field: String,
    pub baseline: Value,
    pub proposed: Value,
}

impl PlanDiff {
    pub fn to_value(&self) -> Value {
        json!({
            "field": self.field,
            "baseline": self.baseline,
            "proposed": self.proposed,
        })
    }
}

/// Compute the parameter diff between a deterministic baseline and a candidate plan.
pub fn diff_plans(baseline: &Plan, candidate: &Plan) -> Vec<PlanDiff> {
    let mut diffs = Vec::new();
    let mut push = |field: &str, a: Value, b: Value| {
        if a != b {
            diffs.push(PlanDiff {
                field: field.to_owned(),
                baseline: a,
                proposed: b,
            });
        }
    };
    push(
        "source_class",
        json!(baseline.source_class.name()),
        json!(candidate.source_class.name()),
    );
    push(
        "tier",
        json!(baseline.tier.name()),
        json!(candidate.tier.name()),
    );
    push(
        "target",
        json!(baseline.target.name()),
        json!(candidate.target.name()),
    );
    push(
        "chaptering",
        json!(baseline.chaptering.name()),
        json!(candidate.chaptering.name()),
    );
    push(
        "chapter_interval_minutes",
        json!(baseline.chapter_interval_minutes),
        json!(candidate.chapter_interval_minutes),
    );
    push(
        "encoder",
        json!(baseline.encoder.name()),
        json!(candidate.encoder.name()),
    );
    push(
        "output_format",
        json!(baseline.output_format.name()),
        json!(candidate.output_format.name()),
    );
    push("label", json!(baseline.label), json!(candidate.label));
    push(
        "video_codec",
        json!(baseline.video_codec),
        json!(candidate.video_codec),
    );
    push(
        "rate_control",
        json!(baseline.rate_control),
        json!(candidate.rate_control),
    );
    push(
        "target_bitrate_kbps",
        json!(baseline.target_bitrate_kbps),
        json!(candidate.target_bitrate_kbps),
    );
    push(
        "max_bitrate_kbps",
        json!(baseline.max_bitrate_kbps),
        json!(candidate.max_bitrate_kbps),
    );
    push(
        "crf",
        json!(baseline.crf_tenths.map(|t| f64::from(t) / 10.0)),
        json!(candidate.crf_tenths.map(|t| f64::from(t) / 10.0)),
    );
    push("cqp", json!(baseline.cqp), json!(candidate.cqp));
    push(
        "constant_frame_rate",
        json!(baseline.constant_frame_rate),
        json!(candidate.constant_frame_rate),
    );
    push(
        "frame_rate",
        json!(baseline.frame_rate.map(format_frame_rate)),
        json!(candidate.frame_rate.map(format_frame_rate)),
    );
    push(
        "audio_resync_ms",
        json!(baseline.audio_resync_ms),
        json!(candidate.audio_resync_ms),
    );
    push(
        "audio_speed_ratio",
        json!(baseline
            .audio_speed_ratio_ppm
            .map(|p| f64::from(p) / 1_000_000.0)),
        json!(candidate
            .audio_speed_ratio_ppm
            .map(|p| f64::from(p) / 1_000_000.0)),
    );
    diffs
}

/// Authoritative semantic compatibility check against the measured source
/// observation and live host compute capabilities (R13/R3/R7/R20).
///
/// Rejects syntactically valid plans that violate physical source capabilities,
/// the never-downgrade resolution floor, audio-only constraints, duration
/// bounds, measured era contradictions, or unavailable hardware encoders.
pub fn validate_plan_semantics(
    obs: &Observation,
    plan: &Plan,
    compute: &ComputeAssessment,
) -> Result<(), String> {
    if plan.label.trim().is_empty() || plan.label.contains('/') || plan.label.contains("..") {
        return Err("The plan label is not a valid library folder name".to_owned());
    }
    if plan.chapter_interval_minutes == 0 {
        return Err("Chapter interval must be positive".to_owned());
    }

    // 1. Audio-only source invariants.
    if obs.is_audio_only() {
        if plan.target != Target::Keep {
            return Err(format!(
                "Incompatible video target '{}' for an audio-only source; target must be 'keep'",
                plan.target.name()
            ));
        }
        if plan.chaptering == Chaptering::Scene {
            return Err(
                "Incompatible scene-change chaptering for an audio-only source without video frames"
                    .to_owned(),
            );
        }
        if plan.encoder == EncoderProfile::Hardware {
            return Err("Incompatible hardware video encoder for an audio-only source".to_owned());
        }
        if !plan.output_format.is_audio_only() {
            return Err(format!(
                "Incompatible video container '{}' for an audio-only source; choose flac, wav, m4a, or ac3",
                plan.output_format.name()
            ));
        }
    }

    // 2. Video source invariants & never-downgrade floor.
    if obs.has_video() {
        if let Some(src_h) = obs.height() {
            let target_h = plan.target.height();
            if target_h > 0 && target_h < src_h {
                return Err(format!(
                    "Incompatible target '{}' would downscale the measured {src_h}-line source below its never-downgrade floor",
                    plan.target.name()
                ));
            }
        }
        if plan.output_format.is_audio_only() && !obs.has_audio() {
            return Err(format!(
                "Incompatible audio-only output '{}' for a video source with no measured audio track",
                plan.output_format.name()
            ));
        }
    }

    // 3. Hardware video encoder & Premiere export rate-control checks.
    if plan.encoder == EncoderProfile::Hardware && !compute.hardware_encoder_available {
        return Err(
            "Incompatible hardware encoder selection: no eligible hardware video encoder was measured on this host"
                .to_owned(),
        );
    }
    if parse_video_codec(&plan.video_codec).is_none() {
        return Err(format!("Unsupported video_codec {:?}", plan.video_codec));
    }
    if parse_rate_control(&plan.rate_control).is_none() {
        return Err(format!("Unsupported rate_control {:?}", plan.rate_control));
    }
    if plan.output_format.is_audio_only() {
        if plan.video_codec != "none"
            || plan.rate_control != "audio"
            || plan.constant_frame_rate
            || plan.frame_rate.is_some()
            || plan.crf_tenths.is_some()
            || plan.cqp.is_some()
            || plan.max_bitrate_kbps.is_some()
            || plan.target_bitrate_kbps.is_some()
            || plan.audio_resync_ms.is_some()
            || plan.audio_speed_ratio_ppm.is_some()
            || plan.encoder == EncoderProfile::Hardware
            || plan.target != Target::Keep
            || plan.chaptering != Chaptering::None
        {
            return Err("Video export and synchronization controls require a video output".into());
        }
    } else if plan.video_codec == "none" || plan.rate_control == "audio" {
        return Err("Video output requires a video codec and video rate control".into());
    }
    if !plan.output_format.is_audio_only() {
        if matches!(plan.video_codec.as_str(), "hevc" | "av1")
            && plan.encoder != EncoderProfile::Hardware
        {
            return Err(format!(
                "Incompatible video_codec '{}' with software encoder: HEVC and AV1 require an eligible hardware encoder",
                plan.video_codec
            ));
        }
        if let Some(t) = plan.target_bitrate_kbps {
            if t == 0 {
                return Err(format!("target_bitrate_kbps {t} must be positive"));
            }
        }
        if let Some(m) = plan.max_bitrate_kbps {
            if m == 0 {
                return Err(format!("max_bitrate_kbps {m} must be positive"));
            }
            if let Some(t) = plan.target_bitrate_kbps {
                if m < t {
                    return Err(format!(
                        "max_bitrate_kbps ({m}) must be greater than or equal to target_bitrate_kbps ({t})"
                    ));
                }
            }
        }
        if let Some(crf) = plan.crf_tenths {
            if crf > 510 {
                return Err("crf must be between 0.0 and 51.0".to_owned());
            }
        }
        if let Some(cqp) = plan.cqp {
            if cqp > 51 {
                return Err("cqp must be between 0 and 51".to_owned());
            }
        }
        if let Some((n, d)) = plan.frame_rate {
            if n == 0 || d == 0 {
                return Err("frame_rate must have non-zero numerator and denominator".to_owned());
            }
        }
        if let Some(ppm) = plan.audio_speed_ratio_ppm {
            if !(500_000..=2_000_000).contains(&ppm) {
                return Err("audio_speed_ratio must be between 0.5 and 2.0".to_owned());
            }
        }
    }

    // 4. Duration and chaptering compatibility.
    if plan.chaptering == Chaptering::Fixed {
        match obs.duration_ms() {
            None => {
                return Err(
                    "Incompatible fixed-interval chaptering for a source with unknown duration"
                        .to_owned(),
                );
            }
            Some(dur_ms) => {
                let interval_ms = u64::from(plan.chapter_interval_minutes).saturating_mul(60_000);
                if dur_ms < 60_000 || interval_ms >= dur_ms {
                    return Err(format!(
                        "Incompatible fixed chapter interval ({} min) exceeds measured source duration ({} ms)",
                        plan.chapter_interval_minutes, dur_ms
                    ));
                }
            }
        }
    }
    if plan.chaptering == Chaptering::Scene && obs.duration_ms().is_some_and(|d| d < 2_000) {
        return Err(
            "Incompatible scene-change chaptering for a clip shorter than 2 seconds".to_owned(),
        );
    }

    // 5. Measured era/signal contradiction checks.
    if (obs.finds(file_intake::SignalIssue::TapeFormat)
        || obs.finds(file_intake::SignalIssue::TapeFields))
        && plan.source_class == SourceClass::Modern
    {
        return Err(
            "Incompatible source class 'modern' contradicts measured analog tape signal characteristics"
                .to_owned(),
        );
    }
    let measured_modern_hd = obs.survey.as_ref().and_then(|s| s.era)
        == Some(file_intake::SourceEra::Modern)
        && obs.height().is_some_and(|h| h >= 1080)
        && !obs.finds(file_intake::SignalIssue::Interlaced)
        && !obs.finds(file_intake::SignalIssue::TapeFormat);
    if measured_modern_hd && plan.source_class == SourceClass::Tape {
        return Err(
            "Incompatible source class 'tape' contradicts measured progressive HD/UHD digital master"
                .to_owned(),
        );
    }

    Ok(())
}

/// One line of plain text that says what the autopilot decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt(String);

impl Receipt {
    /// Build a receipt from a line. A break or a run of spaces in the text
    /// becomes a single space, so a receipt is always a single line.
    pub fn new(text: &str) -> Self {
        let mut line = String::with_capacity(text.len());
        for ch in text.chars() {
            if ch.is_control() {
                line.push(' ');
            } else {
                line.push(ch);
            }
        }
        Self(line.split_whitespace().collect::<Vec<_>>().join(" "))
    }

    /// The line.
    pub fn line(&self) -> &str {
        &self.0
    }
}

/// Where a plan came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecisionSource {
    /// The decision tree.
    Deterministic,
    /// The peer, after the tree (requires explicit user acceptance under R13).
    Refined,
}

/// A proposal with the record of where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedProposal<P> {
    /// The proposed plan.
    pub proposal: P,
    /// Whether a peer refined the plan.
    pub source: DecisionSource,
    /// Why the baseline was kept, when it was.
    pub fallback: Option<String>,
}

/// The contract every advisor follows.
pub trait Advisor<Obs, Proposal> {
    /// The baseline the product runs on when no peer is reachable. It is
    /// complete on its own and never asks a peer for anything.
    fn propose_deterministic(obs: &Obs) -> Proposal;

    /// The refinement through the user's configured peer. A peer that cannot
    /// answer leaves the baseline in force.
    fn refine_with_ai(
        obs: &Obs,
        baseline: Proposal,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Proposal>;
}

/// The door to the user's configured peers.
pub struct AiRouter<'a> {
    registry: &'a ai_providers::Registry,
    transport: &'a dyn ai_providers::Transport,
}

impl<'a> AiRouter<'a> {
    pub fn new(
        registry: &'a ai_providers::Registry,
        transport: &'a dyn ai_providers::Transport,
    ) -> Self {
        Self {
            registry,
            transport,
        }
    }

    /// The registry behind the door.
    pub fn registry(&self) -> &ai_providers::Registry {
        self.registry
    }

    /// The way to a peer.
    pub fn transport(&self) -> &'a dyn ai_providers::Transport {
        self.transport
    }

    /// Whether a peer can answer the request now.
    pub fn is_ready(&self) -> bool {
        choose(self.registry).is_ok()
    }

    /// The peers that can answer one request, best first.
    pub fn route(&self, task: &ai_providers::Task) -> Vec<ai_providers::Provider> {
        if !self.registry.enabled {
            return Vec::new();
        }
        let mut chosen: Vec<ai_providers::Provider> = Vec::new();
        for need in needs(task) {
            let pool: Vec<ai_providers::Provider> = self
                .registry
                .candidates(need)
                .into_iter()
                .filter(|peer| fits(peer, task))
                .cloned()
                .collect();
            if !pool.is_empty() {
                chosen = pool;
                break;
            }
        }
        let now = Instant::now();
        let book = ledger();
        chosen.sort_by(|left, right| standing(left, &book, now).cmp(&standing(right, &book, now)));
        chosen
    }

    /// Ask one peer and keep the measure of the answer.
    pub fn ask(
        &self,
        task: &ai_providers::Task,
        peer: &ai_providers::Provider,
    ) -> R<ai_providers::Reply> {
        let started = Instant::now();
        let answer = peer.call(task, self.transport);
        let elapsed = started.elapsed();
        let key = peer_key(peer);
        let mut book = ledger();
        let entry = book.entries.entry(key).or_default();
        if answer.is_ok() {
            entry.note_answer(elapsed);
        } else {
            entry.note_miss(REST);
        }
        answer
    }
}

const NEEDS: [ai_providers::Capability; 2] = [
    ai_providers::Capability::Plan,
    ai_providers::Capability::Text,
];

fn choose(
    registry: &ai_providers::Registry,
) -> Result<ai_providers::Plan, (ai_providers::Reason, String)> {
    let mut last = (
        ai_providers::Reason::NoCapability,
        "No provider offers the request".to_owned(),
    );
    for need in NEEDS {
        match registry.select(need) {
            ai_providers::Selection::Ready(plan) => return Ok(plan),
            ai_providers::Selection::Unavailable { reason, note } => last = (reason, note),
        }
    }
    Err(last)
}

fn needs(task: &ai_providers::Task) -> Vec<ai_providers::Capability> {
    let mut asks = Vec::new();
    if task.tool.is_some() {
        asks.push(ai_providers::Capability::ToolUse);
    }
    if task.image.is_some() {
        asks.push(ai_providers::Capability::Vision);
    }
    asks.push(ai_providers::Capability::Plan);
    asks.push(ai_providers::Capability::Text);
    asks
}

fn fits(peer: &ai_providers::Provider, task: &ai_providers::Task) -> bool {
    match peer.kind {
        ai_providers::ProviderKind::Mcp => task.tool.is_some(),
        ai_providers::ProviderKind::Acp => task.session.is_some(),
        ai_providers::ProviderKind::Workflow => task.arguments.is_object(),
        _ => true,
    }
}

#[derive(Clone, Debug, Default)]
struct PeerStanding {
    streak: u32,
    latency_ns: u64,
    resting_until: Option<Instant>,
}

impl PeerStanding {
    fn note_answer(&mut self, latency: Duration) {
        self.streak = 0;
        self.resting_until = None;
        self.latency_ns = blend(self.latency_ns, latency.as_nanos() as u64);
    }

    fn note_miss(&mut self, rest: Duration) {
        self.streak += 1;
        if self.streak >= MISSES_BEFORE_REST {
            self.resting_until = Some(Instant::now() + rest);
        }
    }

    fn resting(&self, now: Instant) -> bool {
        self.resting_until.is_some_and(|until| now < until)
    }
}

#[derive(Default)]
struct StandingBook {
    entries: BTreeMap<String, PeerStanding>,
}

static LEDGER: Mutex<StandingBook> = Mutex::new(StandingBook {
    entries: BTreeMap::new(),
});

const MISSES_BEFORE_REST: u32 = 2;
const REST: Duration = Duration::from_secs(30);

fn ledger() -> MutexGuard<'static, StandingBook> {
    LEDGER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn peer_key(peer: &ai_providers::Provider) -> String {
    let endpoint = match &peer.endpoint {
        ai_providers::Endpoint::Http { url, path } => format!("http {url} {path}"),
        ai_providers::Endpoint::Stdio { program, args } => {
            format!("stdio {program} {}", args.join(" "))
        }
    };
    format!(
        "{} {} {}",
        peer.id,
        endpoint,
        peer.model.as_deref().unwrap_or("")
    )
}

fn blend(current_ns: u64, sample_ns: u64) -> u64 {
    if current_ns == 0 {
        sample_ns
    } else {
        (current_ns.saturating_mul(3) + sample_ns) / 4
    }
}

fn standing(peer: &ai_providers::Provider, book: &StandingBook, now: Instant) -> (bool, u64) {
    match book.entries.get(&peer_key(peer)) {
        Some(entry) => (entry.resting(now), entry.latency_ns),
        None => (false, 0),
    }
}

/// The advisor the autopilot runs on.
pub struct AutopilotAdvisor;

impl AutopilotAdvisor {
    /// Deterministic baseline computed against a specific measured compute
    /// profile (selects eligible hardware video encoding by default for video
    /// sources, with multicore CPU fallback and audio-only format awareness).
    pub fn propose_for_compute(obs: &Observation, compute: &ComputeAssessment) -> Plan {
        if obs.is_audio_only() {
            let source_class = if obs.finds(file_intake::SignalIssue::MonoAudio) {
                SourceClass::HomeRecording
            } else {
                SourceClass::Modern
            };
            let tier = if obs.finds(file_intake::SignalIssue::MonoAudio) {
                Tier::Archival
            } else {
                Tier::Faithful
            };
            return Plan {
                source_class,
                tier,
                target: Target::Keep,
                chaptering: Chaptering::None,
                chapter_interval_minutes: 10,
                encoder: EncoderProfile::Software,
                output_format: OutputFormat::Flac,
                label: obs.label.clone(),
                video_codec: "none".to_owned(),
                rate_control: "audio".to_owned(),
                target_bitrate_kbps: None,
                max_bitrate_kbps: None,
                crf_tenths: None,
                cqp: None,
                constant_frame_rate: false,
                frame_rate: None,
                audio_resync_ms: None,
                audio_speed_ratio_ppm: None,
            };
        }
        let source_class = source_class(obs);
        let tier = tier(obs);
        let target = target(obs, tier);
        let (chaptering, chapter_interval_minutes) = chaptering(obs);
        let encoder = if compute.hardware_encoder_available {
            EncoderProfile::Hardware
        } else {
            EncoderProfile::Software
        };
        Plan {
            source_class,
            tier,
            target,
            chaptering,
            chapter_interval_minutes,
            encoder,
            output_format: OutputFormat::Mp4,
            label: obs.label.clone(),
            video_codec: "h264".to_owned(),
            rate_control: "vbr_1pass".to_owned(),
            target_bitrate_kbps: None,
            max_bitrate_kbps: None,
            crf_tenths: None,
            cqp: None,
            constant_frame_rate: true,
            frame_rate: obs.fps(),
            audio_resync_ms: None,
            audio_speed_ratio_ppm: None,
        }
    }

    /// Apply learned class consensus from R18 `RecipeHistory` when at least
    /// two consistent user overrides shifted the class default, validating the
    /// result against `validate_plan_semantics`.
    pub fn apply_learned_history(
        obs: &Observation,
        mut baseline: Plan,
        compute: &ComputeAssessment,
        history: &recipe_history::RecipeHistory,
    ) -> (Plan, Option<String>) {
        let fp = obs.fingerprint();
        let warm = history.warm_start(fp);
        if warm.basis != recipe_history::WarmBasis::ClassConsensus {
            return (baseline, None);
        }
        let mut candidate = baseline.clone();
        if !obs.is_audio_only() {
            candidate.target = Target::from_height(warm.recipe.height);
        }
        candidate.tier = if warm.recipe.denoise >= 0.55 || warm.recipe.bitrate_kbps >= 11_000 {
            Tier::Archival
        } else {
            Tier::Faithful
        };
        if validate_plan_semantics(obs, &candidate, compute).is_ok() && candidate != baseline {
            baseline = candidate;
            (
                baseline,
                Some(format!(
                    "class consensus ({} supporting records)",
                    warm.supporting_records
                )),
            )
        } else {
            (baseline, None)
        }
    }

    /// Refine a deterministic baseline through a configured AI peer, validating
    /// both JSON schema bounds AND measured source/hardware semantics.
    pub fn refine_for_compute(
        obs: &Observation,
        baseline: Plan,
        compute: &ComputeAssessment,
        ai: &AiRouter<'_>,
        history: Option<&recipe_history::RecipeHistory>,
    ) -> VerifiedProposal<Plan> {
        let task =
            ai_providers::Task::new(GOAL).with_context(&context(obs, &baseline, compute, history));
        let peers = ai.route(&task);
        if peers.is_empty() {
            return keep(baseline, closed_note(ai.registry()));
        }
        let mut reason = "The peer gave no answer".to_owned();
        for peer in &peers {
            match ai.ask(&task, peer) {
                Ok(reply) => match refine(obs, &baseline, compute, &reply.text) {
                    Ok(plan) => {
                        return VerifiedProposal {
                            proposal: plan,
                            source: DecisionSource::Refined,
                            fallback: None,
                        }
                    }
                    Err(fault) => reason = fault,
                },
                Err(fault) => reason = fault,
            }
        }
        keep(baseline, reason)
    }
}

impl Advisor<Observation, Plan> for AutopilotAdvisor {
    fn propose_deterministic(obs: &Observation) -> Plan {
        let compute = ComputeAssessment::measure();
        Self::propose_for_compute(obs, &compute)
    }

    fn refine_with_ai(
        obs: &Observation,
        baseline: Plan,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Plan> {
        let compute = ComputeAssessment::measure();
        Self::refine_for_compute(obs, baseline, &compute, ai, None)
    }
}

fn keep(baseline: Plan, reason: String) -> VerifiedProposal<Plan> {
    VerifiedProposal {
        proposal: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

fn closed_note(registry: &ai_providers::Registry) -> String {
    let mut note: Option<String> = None;
    for need in [
        ai_providers::Capability::Plan,
        ai_providers::Capability::Text,
    ] {
        match registry.select(need) {
            ai_providers::Selection::Ready(_) => {
                return "No configured peer answers this request".to_owned()
            }
            ai_providers::Selection::Unavailable { note: why, .. } => note = Some(why),
        }
    }
    note.unwrap_or_else(|| "No configured peer answers this request".to_owned())
}

const GOAL: &str = "Choose the best recipe for this source.";

fn context(
    obs: &Observation,
    plan: &Plan,
    compute: &ComputeAssessment,
    history: Option<&recipe_history::RecipeHistory>,
) -> String {
    let classes = names(SourceClass::ALL.iter().map(|c| c.name()));
    let targets = names(Target::ALL.iter().map(|t| t.name()));
    let formats = names(OutputFormat::ALL.iter().map(|f| f.name()));
    let grounding = history
        .map(|h| format!(" {}", h.grounded_context(obs.fingerprint())))
        .unwrap_or_default();
    format!(
        "Answer with one JSON object and nothing else. \
         The keys are source_class, tier, target, chaptering, \
         chapter_interval_minutes, encoder, output_format, video_codec, \
         rate_control, target_bitrate_kbps, max_bitrate_kbps, crf, cqp, \
         constant_frame_rate, frame_rate and label. \
         source_class is one of {classes}. \
         tier is one of faithful or archival. \
         target is one of {targets}. \
         chaptering is one of none, scene or fixed. \
         encoder is one of software or hardware. \
         output_format is one of {formats}. \
         video_codec is one of h264, h264_intra, hevc or av1. \
         rate_control is one of vbr_1pass, vbr_2pass, cbr, cqp or crf. \
         chapter_interval_minutes is a positive 16-bit whole number. \
         label is a short name for the finished work. \
         Respect measured media capabilities and never downscale below source height. \
         Leave out any key you have no answer for. \
         The source measures as {}.{grounding}",
        telemetry(obs, plan, compute)
    )
}

fn names<'a>(choices: impl Iterator<Item = &'a str>) -> String {
    choices.collect::<Vec<_>>().join(", ")
}

/// The compact typed summary of a source and host compute capabilities.
/// It carries no local path.
fn telemetry(obs: &Observation, plan: &Plan, compute: &ComputeAssessment) -> Value {
    let video = obs.media.as_ref().and_then(|m| m.video);
    let audio = obs.media.as_ref().and_then(|m| m.audio);
    let survey = obs.survey.as_ref();
    json!({
        "label": plan.label,
        "origin": obs.origin.name(),
        "era": survey.and_then(|s| s.era).map(|e| e.name()),
        "issues": survey
            .map(|s| s.issues.iter().map(|i| i.name()).collect::<Vec<_>>())
            .unwrap_or_default(),
        "repairs": survey
            .map(|s| s.steps.iter().map(|i| i.name()).collect::<Vec<_>>())
            .unwrap_or_default(),
        "container": obs.media.as_ref().map(|m| m.container.name()),
        "picture": video.map(|v| json!({
            "codec": v.codec.name(),
            "width": v.width,
            "height": v.height,
            "interlaced": v.interlaced,
        })),
        "sound": audio.map(|a| json!({
            "codec": a.codec.name(),
            "sample_rate": a.sample_rate,
            "channels": a.channels,
        })),
        "duration_ms": obs.duration_ms(),
        "compute": {
            "cpu_cores": compute.cpu_cores,
            "worker_threads": compute.worker_threads,
            "accelerator_selected": compute.accelerator_selected,
            "hardware_encoder_available": compute.hardware_encoder_available,
            "memory_policy": compute.memory_policy,
        },
        "baseline": {
            "source_class": plan.source_class.name(),
            "tier": plan.tier.name(),
            "target": plan.target.name(),
            "chaptering": plan.chaptering.name(),
            "encoder": plan.encoder.name(),
            "output_format": plan.output_format.name(),
        }
    })
}

/// Parse a peer's JSON refinement, enforce schema bounds, AND enforce measured
/// source and hardware semantic compatibility (`validate_plan_semantics`).
fn refine(
    obs: &Observation,
    baseline: &Plan,
    compute: &ComputeAssessment,
    answer: &str,
) -> Result<Plan, String> {
    let body = object(answer).ok_or("The answer carried no JSON object")?;
    let value: Value =
        serde_json::from_str(body).map_err(|e| format!("The answer is not JSON: {e}"))?;
    let mut fields = value
        .as_object()
        .ok_or("The answer is not a JSON object")?
        .clone();
    // A peer may suggest recipe edits only. Validate and normalize these exactly
    // as interactive edits, without allowing it to request files or execution.
    for key in fields.keys() {
        if matches!(
            key.as_str(),
            "action"
                | "source"
                | "peer_access"
                | "execute"
                | "subject"
                | "proposal_id"
                | "output"
                | "audio_sync_reference"
        ) {
            return Err(format!("The answer cannot set {key}"));
        }
    }
    fields.insert("action".into(), json!("propose"));
    validate_fields(&fields, false)?;
    let format = value["output_format"]
        .as_str()
        .and_then(OutputFormat::parse);
    let mut plan = baseline.clone();
    apply_plan_overrides(&mut plan, &value, format)?;
    validate_plan_semantics(obs, &plan, compute)?;
    Ok(plan)
}

fn object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (index, ch) in text[start..].char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..start + index + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

fn source_class(obs: &Observation) -> SourceClass {
    match obs.survey.as_ref().and_then(|s| s.era) {
        Some(file_intake::SourceEra::AnalogTape) => SourceClass::Tape,
        Some(file_intake::SourceEra::AnalogBroadcast) => SourceClass::Broadcast,
        Some(file_intake::SourceEra::PersonalComputer) => SourceClass::HomeRecording,
        Some(file_intake::SourceEra::Modern) => SourceClass::Modern,
        Some(file_intake::SourceEra::Unclassified) | None => match obs.origin {
            Origin::Disc => SourceClass::Broadcast,
            _ => SourceClass::Unknown,
        },
    }
}

fn tier(obs: &Observation) -> Tier {
    let damaged = obs.finds(file_intake::SignalIssue::TapeFormat)
        || obs.finds(file_intake::SignalIssue::CompressedGeneration);
    if damaged {
        Tier::Archival
    } else {
        Tier::Faithful
    }
}

fn target(obs: &Observation, tier: Tier) -> Target {
    match obs.height() {
        None => Target::Frame1080,
        Some(height) if height > 1080 => Target::Keep,
        Some(1080) => Target::Frame1080,
        _ => match tier {
            Tier::Archival => Target::Frame2160,
            Tier::Faithful => Target::Frame1080,
        },
    }
}

fn chaptering(obs: &Observation) -> (Chaptering, u16) {
    let duration = obs.duration_ms().unwrap_or(0);
    if duration < 5 * 60 * 1000 {
        return (Chaptering::None, 10);
    }
    if duration <= 30 * 60 * 1000 {
        let minutes = (duration / 60_000).max(1);
        return (Chaptering::Fixed, (minutes / 3).clamp(2, 30) as u16);
    }
    (Chaptering::Scene, 10)
}

/// One decision and the receipt that says it.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub subject: String,
    pub plan: Plan,
    pub receipt: Receipt,
    pub source: DecisionSource,
    pub previous: Option<Plan>,
    pub destination: PathBuf,
    pub created: Option<PathBuf>,
    pub fallback: Option<String>,
    pub journal_error: Option<String>,
}

/// A reviewable proposal staged before explicit user acceptance (R13).
#[derive(Clone, Debug, PartialEq)]
pub struct StagedProposal {
    pub proposal_id: String,
    pub subject: String,
    pub source_file: Option<String>,
    pub origin: Origin,
    pub baseline: Plan,
    pub proposed: Plan,
    pub source: DecisionSource,
    pub peer_access: bool,
    pub peer_ready: bool,
    pub fallback: Option<String>,
    pub compute: ComputeAssessment,
    pub changes: Vec<PlanDiff>,
    pub learned_basis: Option<String>,
    pub receipt: Receipt,
    pub observation: Observation,
}

/// What an undo put back.
#[derive(Clone, Debug, PartialEq)]
pub struct Undo {
    pub subject: String,
    pub restored: Option<Plan>,
    pub receipt: Receipt,
    pub removed: Option<PathBuf>,
    pub relocated_to: Option<PathBuf>,
    previous_document: Option<Value>,
    folder_error: Option<String>,
}

/// R2 review-folder relocation helper: never permanently deletes a file or
/// directory. Moves the target into `<review_base>/review/autopilot/<category>/`
/// via atomic rename, falling back to a sibling `.autopilot-review` folder on
/// the same volume if cross-device rename fails.
fn relocate_to_review(path: &Path, review_base: &Path, category: &str) -> R<Option<PathBuf>> {
    if !path.exists() {
        return Ok(None);
    }
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = PROPOSAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "item".to_owned());
    let dest_dir = review_base.join("review").join("autopilot").join(category);
    fs::create_dir_all(&dest_dir)
        .map_err(|e| format!("Cannot create review folder {}: {e}", dest_dir.display()))?;
    let prefix = format!("{millis}-{}-{seq}-", std::process::id());
    let safe_leaf = safe_path_component(&leaf, prefix.len());
    let dest = dest_dir.join(format!("{prefix}{safe_leaf}"));
    match fs::rename(path, &dest) {
        Ok(()) => Ok(Some(dest)),
        Err(first_err) => {
            // Cross-volume fallback: keep review folder on the same volume as `path`
            // without placing it inside a scanned Library root when a parent exists.
            let same_vol_parent = path
                .parent()
                .and_then(Path::parent)
                .or_else(|| path.parent())
                .unwrap_or(review_base);
            let fallback_dir = same_vol_parent.join(".autopilot-review").join(category);
            fs::create_dir_all(&fallback_dir).map_err(|e| {
                format!(
                    "Cannot relocate {} to review ({first_err}); fallback dir failed: {e}",
                    path.display()
                )
            })?;
            let fallback_dest = fallback_dir.join(format!("{prefix}{safe_leaf}"));
            fs::rename(path, &fallback_dest).map_err(|e| {
                format!(
                    "Cannot relocate {} to review ({first_err}); same-volume fallback failed: {e}",
                    path.display()
                )
            })?;
            Ok(Some(fallback_dest))
        }
    }
}

fn dir_is_empty(path: &Path) -> std::io::Result<bool> {
    let mut entries = fs::read_dir(path)?;
    Ok(entries.next().is_none())
}

/// The autopilot's working state: the plans in force, the decisions made and
/// the receipt journal.
pub struct Engine {
    library_root: PathBuf,
    journal: Option<PathBuf>,
    history_lock: Option<fs::File>,
    current: BTreeMap<String, Plan>,
    source_files: BTreeMap<String, PathBuf>,
    decisions: Vec<Decision>,
}

impl Engine {
    pub fn new(library_root: PathBuf) -> Self {
        Self {
            library_root,
            journal: None,
            history_lock: None,
            current: BTreeMap::new(),
            source_files: BTreeMap::new(),
            decisions: Vec::new(),
        }
    }

    pub fn with_journal(mut self, path: PathBuf) -> Self {
        self.journal = Some(path);
        self
    }

    fn lock_history(&mut self) -> R<()> {
        if self.history_lock.is_none() {
            self.history_lock = self.journal.as_deref().map(writer).transpose()?;
        }
        Ok(())
    }

    pub fn library_root(&self) -> &Path {
        &self.library_root
    }

    pub fn decisions(&self) -> &[Decision] {
        &self.decisions
    }

    pub fn plan_for(&self, subject: &str) -> R<Option<Plan>> {
        if let Some(plan) = self.current.get(subject) {
            return Ok(Some(plan.clone()));
        }
        Ok(self
            .filed()?
            .into_iter()
            .rev()
            .find(|f| f.subject == subject)
            .map(|f| f.plan))
    }

    /// Decide and file with the deterministic engine alone (Native mode).
    pub fn decide(&mut self, obs: &Observation) -> R<Decision> {
        let plan = AutopilotAdvisor::propose_deterministic(obs);
        self.file(obs, plan, DecisionSource::Deterministic, None)
    }

    /// Stage an AI-refined proposal without creating folders or persisting to
    /// the active journal (enforces the R13 user acceptance boundary).
    pub fn propose_with_ai(
        &self,
        obs: &Observation,
        source_file: Option<&str>,
        compute: &ComputeAssessment,
        ai: &AiRouter<'_>,
        history: Option<&recipe_history::RecipeHistory>,
    ) -> StagedProposal {
        let base_raw = AutopilotAdvisor::propose_for_compute(obs, compute);
        let (baseline, learned_basis) = match history {
            Some(h) => AutopilotAdvisor::apply_learned_history(obs, base_raw, compute, h),
            None => (base_raw, None),
        };
        let verified =
            AutopilotAdvisor::refine_for_compute(obs, baseline.clone(), compute, ai, history);
        let changes = diff_plans(&baseline, &verified.proposal);
        let line = receipt(obs, &verified.proposal);
        StagedProposal {
            proposal_id: new_proposal_id(&obs.label),
            subject: obs.label.clone(),
            source_file: source_file.map(str::to_owned),
            origin: obs.origin,
            baseline,
            proposed: verified.proposal,
            source: verified.source,
            peer_access: true,
            peer_ready: ai.is_ready(),
            fallback: verified.fallback,
            compute: compute.clone(),
            changes,
            learned_basis,
            receipt: line,
            observation: obs.clone(),
        }
    }

    /// Apply a user-accepted (and optionally user-edited) proposal through the
    /// deterministic engine, validating semantics first.
    pub fn accept_proposal(
        &mut self,
        obs: &Observation,
        plan: Plan,
        source: DecisionSource,
        fallback: Option<String>,
        compute: &ComputeAssessment,
    ) -> R<Decision> {
        validate_plan_semantics(obs, &plan, compute)?;
        self.file(obs, plan, source, fallback)
    }

    /// Take the last decision back: restores the previous plan, removes an
    /// empty folder created by Autopilot, and removes the receipt from the journal.
    pub fn undo(&mut self) -> R<Undo> {
        self.lock_history()?;
        let previous_document;
        let (subject, previous, relative, created) = match self.decisions.last() {
            Some(decision) => {
                previous_document = self.filed()?.pop().and_then(|f| f.previous_document);
                let relative = decision
                    .destination
                    .strip_prefix(&self.library_root)
                    .map(|p| p.to_path_buf())
                    .unwrap_or_default();
                (
                    decision.subject.clone(),
                    decision.previous.clone(),
                    relative,
                    decision.created.is_some(),
                )
            }
            None => {
                let filed = self.filed()?.pop().ok_or("There is nothing to undo")?;
                if filed.subject != filed.plan.label
                    || filed.destination != filed.plan.destination()
                {
                    return Err("The saved filing does not match its plan".into());
                }
                previous_document = filed.previous_document;
                (
                    filed.subject,
                    filed.previous,
                    PathBuf::from(&filed.destination),
                    filed.created
                        && filed
                            .root
                            .as_ref()
                            .is_none_or(|root| root == &self.library_root),
                )
            }
        };
        if let Some(path) = &self.journal {
            drop_filed(path, &subject)?;
        }
        self.decisions.pop();
        match &previous {
            Some(plan) => {
                self.current.insert(subject.clone(), plan.clone());
            }
            None => {
                self.current.remove(&subject);
                self.source_files.remove(&subject);
            }
        }
        let folder = self.library_root.join(&relative);
        let review_base = self
            .journal
            .as_deref()
            .and_then(Path::parent)
            .or_else(|| self.library_root.parent())
            .unwrap_or(&self.library_root)
            .to_path_buf();
        let (removed, relocated_to, folder_error) = if created {
            match dir_is_empty(&folder) {
                Ok(true) => match relocate_to_review(&folder, &review_base, "folders") {
                    Ok(Some(dest)) => (Some(folder), Some(dest), None),
                    Ok(None) => (None, None, None),
                    Err(e) => (None, None, Some(format!("Kept {}: {e}", folder.display()))),
                },
                Ok(false) => (
                    None,
                    None,
                    Some(format!(
                        "Kept {}: folder contains files and was preserved",
                        folder.display()
                    )),
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, None, None),
                Err(e) => (None, None, Some(format!("Kept {}: {e}", folder.display()))),
            }
        } else {
            (None, None, None)
        };
        Ok(Undo {
            receipt: undo_receipt(&subject),
            subject,
            restored: previous,
            removed,
            relocated_to,
            previous_document,
            folder_error,
        })
    }

    fn file(
        &mut self,
        obs: &Observation,
        mut plan: Plan,
        source: DecisionSource,
        fallback: Option<String>,
    ) -> R<Decision> {
        self.lock_history()?;
        if let Some(src_path) = obs.source_path.as_deref() {
            let existing_filed = self.filed()?;
            let mut active_owners: BTreeMap<String, PathBuf> = BTreeMap::new();
            for entry in &existing_filed {
                if let Some(ref owner) = entry.source_file {
                    active_owners.insert(entry.subject.clone(), PathBuf::from(owner));
                }
            }
            for (subj, owner) in &self.source_files {
                active_owners.insert(subj.clone(), owner.clone());
            }
            let unique = disambiguate_against_owners(&plan.label, src_path, &active_owners);
            if unique != plan.label {
                plan.label = unique;
            }
        }
        let subject = plan.label.clone();
        let receipt = receipt(obs, &plan);
        let previous = self.plan_for(&subject)?;
        let relative = plan.destination();
        let destination = self.library_root.join(&relative);
        fs::create_dir_all(self.library_root.join(plan.source_class.folder()))
            .map_err(|e| format!("Cannot create the library folder: {e}"))?;
        let made = match fs::create_dir(&destination) {
            Ok(()) => Some(destination.clone()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && destination.is_dir() => None,
            Err(e) => return Err(format!("Cannot file {}: {e}", destination.display())),
        };
        let previous_document = previous.as_ref().and_then(|prior| {
            let base = self.journal.as_ref()?.parent()?.join("autopilot");
            let path = decision_path_in(&base, &subject);
            let doc: Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
            (doc["plan"] == prior.to_value()).then_some(doc)
        });
        let source_file = obs.source_path.as_ref().map(|p| p.display().to_string());
        let filed = Filed {
            subject: subject.clone(),
            receipt: receipt.line().to_owned(),
            plan: plan.clone(),
            previous: previous.clone(),
            destination: relative.clone(),
            created: made.is_some(),
            previous_document,
            root: Some(self.library_root.clone()),
            source_file,
        };
        if let Some(path) = &self.journal {
            if let Err(e) = write_filed(path, &filed) {
                if let Some(created) = &made {
                    let review_base = path
                        .parent()
                        .or_else(|| self.library_root.parent())
                        .unwrap_or(&self.library_root);
                    let _ = relocate_to_review(created, review_base, "rollback");
                }
                return Err(format!("Cannot save the undo history: {e}"));
            }
        }
        self.current.insert(subject.clone(), plan.clone());
        if let Some(src_path) = obs.source_path.as_ref() {
            self.source_files.insert(subject.clone(), src_path.clone());
        }
        let decision = Decision {
            subject,
            plan,
            receipt,
            source,
            previous,
            destination,
            created: made,
            fallback,
            journal_error: None,
        };
        self.decisions.push(decision.clone());
        Ok(decision)
    }

    fn filed(&self) -> R<Vec<Filed>> {
        let path = match &self.journal {
            Some(path) => path,
            None => return Ok(Vec::new()),
        };
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("Cannot read autopilot history: {e}")),
        };
        Ok(text
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter_map(|value| Filed::from_value(&value))
            .collect())
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Filed {
    subject: String,
    receipt: String,
    plan: Plan,
    previous: Option<Plan>,
    destination: String,
    created: bool,
    previous_document: Option<Value>,
    root: Option<PathBuf>,
    source_file: Option<String>,
}

impl Filed {
    fn to_value(&self) -> Value {
        json!({
            "subject": self.subject,
            "receipt": self.receipt,
            "plan": self.plan.to_value(),
            "previous": self.previous.as_ref().map(|p| p.to_value()),
            "destination": self.destination,
            "created": self.created,
            "previous_document": self.previous_document,
            "root": self.root,
            "source_file": self.source_file,
        })
    }

    fn from_value(value: &Value) -> Option<Self> {
        Some(Self {
            subject: value["subject"].as_str()?.to_owned(),
            receipt: value["receipt"].as_str().unwrap_or_default().to_owned(),
            plan: Plan::from_value(&value["plan"])?,
            previous: match value["previous"].as_object() {
                Some(_) => Plan::from_value(&value["previous"]),
                None => None,
            },
            destination: value["destination"].as_str()?.to_owned(),
            created: value["created"].as_bool().unwrap_or(false),
            previous_document: value["previous_document"]
                .as_object()
                .cloned()
                .map(Value::Object),
            root: value["root"].as_str().map(PathBuf::from),
            source_file: value["source_file"].as_str().map(str::to_owned),
        })
    }
}

fn receipt(obs: &Observation, plan: &Plan) -> Receipt {
    let mut line = describe(obs, plan);
    line.push_str(" -> ");
    line.push_str(plan.tier.name());
    line.push(' ');
    line.push_str(plan.target.name());
    if plan.chaptering != Chaptering::None {
        line.push_str(", ");
        line.push_str(plan.chaptering.name());
        if plan.chaptering == Chaptering::Fixed {
            line.push_str(&format!(" every {} min", plan.chapter_interval_minutes));
        }
    }
    line.push_str(", save to ");
    line.push_str(&plan.destination());
    Receipt::new(&line)
}

fn describe(obs: &Observation, plan: &Plan) -> String {
    let mut parts = vec![plan.source_class.name().to_owned()];
    if let Some(height) = obs.height() {
        parts.push(format!("{height} lines"));
    } else if obs.is_audio_only() {
        if let Some(sr) = obs
            .media
            .as_ref()
            .and_then(|m| m.audio)
            .and_then(|a| a.sample_rate)
        {
            parts.push(format!("{sr} Hz audio"));
        } else {
            parts.push("audio".to_owned());
        }
    }
    if obs.finds(file_intake::SignalIssue::MonoAudio) {
        parts.push("mono sound".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::TapeFields) {
        parts.push("head-switch band".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::Interlaced) {
        parts.push("interlaced".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::CompressedGeneration) {
        parts.push("recompressed".to_owned());
    }
    parts.join(", ")
}

fn undo_receipt(subject: &str) -> Receipt {
    Receipt::new(&format!("undid the filing of {subject}"))
}

fn label_from_path(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    clean_label(&stem)
}

fn clean_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() || matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let mut folded = String::with_capacity(out.len());
    let mut dots = 0usize;
    for ch in out.chars() {
        if ch == '.' {
            dots += 1;
            if dots > 1 {
                continue;
            }
        } else {
            dots = 0;
        }
        folded.push(ch);
    }
    let joined = folded.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = joined.trim_matches([' ', '.']);
    if trimmed.is_empty() {
        "Untitled".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn short_sha256_hex(bytes: &[u8], hex_len: usize) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(hex_len);
    for byte in digest {
        if out.len() >= hex_len {
            break;
        }
        let hi = char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(byte & 0x0f), 16).unwrap_or('0');
        out.push(hi);
        if out.len() < hex_len {
            out.push(lo);
        }
    }
    out
}

fn canonical_source_path(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Windows-compatible Unicode case-folded key matching NTFS `$UpCase` /
/// `CompareStringOrdinal(..., TRUE)` semantics across all Unicode scripts
/// (Latin accented characters, Cyrillic, Greek, etc., not only ASCII).
fn windows_case_fold_key(s: &str) -> String {
    s.chars().flat_map(char::to_uppercase).collect()
}

/// Return `true` when `a` and `b` collide under Windows Unicode
/// case-insensitive filename rules (checking both full Unicode uppercase
/// and lowercase folding so pairs like `Café`/`CAFÉ`, `Übung`/`übung`,
/// `Москва`/`москва`, `Κόσμος`/`κόσμος`, and `Straße`/`STRASSE` are
/// always detected as colliding).
fn windows_case_eq(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if windows_case_fold_key(a) == windows_case_fold_key(b) {
        return true;
    }
    let a_lo: String = a.chars().flat_map(char::to_lowercase).collect();
    let b_lo: String = b.chars().flat_map(char::to_lowercase).collect();
    a_lo == b_lo
}

fn normalize_resolved_path_key(path: &Path) -> String {
    let raw = path.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        windows_case_fold_key(&raw.trim_start_matches(r"\\?\").replace('/', "\\"))
    }
    #[cfg(target_os = "macos")]
    {
        windows_case_fold_key(&raw)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        raw
    }
}

fn normalized_source_key(path: &Path) -> String {
    normalize_resolved_path_key(&canonical_source_path(path))
}

/// Return `true` when `a` and `b` refer to the same file on disk, accounting
/// for exact path equality, relative paths (`./`, `../`), symbolic links (on
/// the file itself or any parent directory), hard links, and platform case
/// folding rules.
fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if disc_os_ffi::optical_burn::same_file_identity(a, b) {
        return true;
    }
    let resolve = |p: &Path| -> Option<PathBuf> {
        if let Ok(canon) = fs::canonicalize(p) {
            return Some(canon);
        }
        let abs = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().ok()?.join(p)
        };
        let name = abs.file_name()?.to_os_string();
        let parent = abs.parent()?;
        let canon_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
        Some(canon_parent.join(name))
    };
    if let (Some(ra), Some(rb)) = (resolve(a), resolve(b)) {
        if normalize_resolved_path_key(&ra) == normalize_resolved_path_key(&rb) {
            return true;
        }
    }
    false
}

fn same_source_path(a: &Path, b: &Path) -> bool {
    paths_refer_to_same_file(a, b) || normalized_source_key(a) == normalized_source_key(b)
}

/// Convert a full human-readable label into a collision-free single filesystem
/// path component without truncating normal names. Only names exceeding OS
/// single-component limits (`MAX_COMPONENT_BYTES - reserve_suffix_bytes`) are
/// compacted with a deterministic SHA-256 suffix computed over the FULL name so
/// distinct long names can never collide on disk.
fn safe_path_component(name: &str, reserve_suffix_bytes: usize) -> String {
    const MAX_COMPONENT_BYTES: usize = 240;
    let cleaned = clean_label(name);
    let limit = MAX_COMPONENT_BYTES.saturating_sub(reserve_suffix_bytes);
    if cleaned.len() <= limit {
        return cleaned;
    }
    let hash = short_sha256_hex(cleaned.as_bytes(), 12);
    let tag = format!(" [{hash}]");
    let prefix_budget = limit.saturating_sub(tag.len());
    let mut cut = 0usize;
    for (idx, ch) in cleaned.char_indices() {
        let next = idx + ch.len_utf8();
        if next > prefix_budget {
            break;
        }
        cut = next;
    }
    let prefix = cleaned[..cut].trim_end_matches([' ', '.']);
    if prefix.is_empty() {
        format!("item [{hash}]")
    } else {
        format!("{prefix}{tag}")
    }
}

fn label_collides_for_case_mode(a: &str, b: &str, case_insensitive: bool) -> bool {
    let a_key = safe_path_component(a, 5);
    let b_key = safe_path_component(b, 5);
    if case_insensitive {
        windows_case_eq(a, b) || windows_case_eq(&a_key, &b_key)
    } else {
        a == b || a_key == b_key
    }
}

fn disambiguate_against_owners_with_case_mode(
    base_label: &str,
    source_path: &Path,
    owners: &BTreeMap<String, PathBuf>,
    case_insensitive: bool,
) -> String {
    let conflict = |candidate: &str| -> bool {
        owners.iter().any(|(existing_label, existing_src)| {
            label_collides_for_case_mode(existing_label, candidate, case_insensitive)
                && !same_source_path(existing_src, source_path)
        })
    };
    if !conflict(base_label) {
        return base_label.to_owned();
    }
    let source_key = normalized_source_key(source_path);
    let hash8 = short_sha256_hex(source_key.as_bytes(), 8);
    let candidate = format!("{base_label} [{hash8}]");
    if !conflict(&candidate) {
        return candidate;
    }
    let hash16 = short_sha256_hex(source_key.as_bytes(), 16);
    let candidate16 = format!("{base_label} [{hash16}]");
    if !conflict(&candidate16) {
        return candidate16;
    }
    for n in 2u64.. {
        let next = format!("{base_label} [{hash16}-{n}]");
        if !conflict(&next) {
            return next;
        }
    }
    candidate16
}

fn disambiguate_against_owners(
    base_label: &str,
    source_path: &Path,
    owners: &BTreeMap<String, PathBuf>,
) -> String {
    disambiguate_against_owners_with_case_mode(
        base_label,
        source_path,
        owners,
        cfg!(any(windows, target_os = "macos")),
    )
}

fn collect_store_source_owners() -> BTreeMap<String, PathBuf> {
    let mut owners = BTreeMap::new();
    if let Ok(filed) = engine().filed() {
        for entry in filed {
            if let Some(src) = entry.source_file {
                owners.insert(entry.subject, PathBuf::from(src));
            }
        }
    }
    if let Ok(rd) = fs::read_dir(store()) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json")
                || path.file_name().and_then(|n| n.to_str()) == Some("recipe-history.json")
            {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path) {
                if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
                    if let (Some(subj), Some(file)) =
                        (doc["subject"].as_str(), doc["file"].as_str())
                    {
                        owners.insert(subj.to_owned(), PathBuf::from(file));
                    }
                }
            }
        }
    }
    for (_, doc) in list_pending_proposal_files() {
        if let (Some(subj), Some(file)) = (doc["subject"].as_str(), doc["file"].as_str()) {
            owners
                .entry(subj.to_owned())
                .or_insert_with(|| PathBuf::from(file));
        }
    }
    owners
}

fn resolve_unique_label_for_source(base_label: &str, source_path: &Path) -> String {
    let owners = collect_store_source_owners();
    disambiguate_against_owners(base_label, source_path, &owners)
}

fn new_proposal_id(subject: &str) -> String {
    let slug: String = subject
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let slug = slug.trim_matches('-');
    let bounded_slug = if slug.is_empty() {
        "source".to_owned()
    } else if slug.len() > 96 {
        let hash = short_sha256_hex(subject.as_bytes(), 12);
        format!("{}-{hash}", slug[..80].trim_end_matches('-'))
    } else {
        slug.to_owned()
    };
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = PROPOSAL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!(
        "proposal-{bounded_slug}-{millis}-{}-{seq}",
        std::process::id()
    )
}

fn write_filed(path: &Path, filed: &Filed) -> R<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    writeln!(file, "{}", filed.to_value()).map_err(|e| e.to_string())
}

fn drop_filed(path: &Path, subject: &str) -> R<()> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let text = text.trim_end();
    let (prior, last) = text.split_at(text.rfind('\n').map_or(0, |i| i + 1));
    let entry =
        serde_json::from_str::<Value>(last).map_err(|e| format!("Invalid undo history: {e}"))?;
    if entry["subject"] != subject {
        return Err("The most recent filing changed".into());
    }
    queue::save(path, prior)
}

/// The command line entry for the autopilot.
pub fn cli(a: &[String]) -> Option<Value> {
    if a.get(1)?.as_str() != "--autopilot" {
        return None;
    }
    let first = a.get(2)?;
    if first.trim_start().starts_with('{')
        || (ACTIONS.contains(&first.as_str()) && (a.len() != 3 || !Path::new(first).is_file()))
    {
        return None;
    }
    let result = match first.as_str() {
        "--undo" if a.len() == 3 => {
            crate::engine_cli::operation("autopilot", r#"{"action":"undo"}"#)
        }
        "--disc" | "--capture" => (|| {
            let name = a
                .get(3)
                .filter(|s| !s.trim().is_empty() && a.len() == 4)
                .ok_or("Give the disc or capture a name")?;
            let origin = if first == "--disc" {
                Origin::Disc
            } else {
                Origin::Capture
            };
            let settings = crate::engine_cli::operation_input("autopilot", "{}", false)?;
            crate::engine_cli::sync_memory_budget_settings()?;
            file_plan(
                Observation::unmeasured(name, origin),
                None,
                settings["peer_access"] == true,
                None,
                &json!({}),
                false,
            )
        })(),
        _ if a.len() == 3 => crate::engine_cli::operation(
            "autopilot",
            &json!({"action":"plan","source":first}).to_string(),
        ),
        _ => Err("Expected one file or an autopilot action and JSON object".into()),
    };
    Some(result.unwrap_or_else(|error| json!({"error":error})))
}

fn report(
    engine: &Engine,
    decision: &Decision,
    peer_ready: bool,
    fallback: Option<String>,
    compute: &ComputeAssessment,
) -> Value {
    let mut cfg = queue::Config::load();
    decision.plan.configure(&mut cfg);
    json!({
        "receipt": decision.receipt.line(),
        "source": match decision.source {
            DecisionSource::Deterministic => "deterministic",
            DecisionSource::Refined => "refined",
        },
        "status": "filed",
        "applied": true,
        "acceptance_required": false,
        "peer_ready": peer_ready,
        "fallback": fallback,
        "journal_error": decision.journal_error,
        "library_root": engine.library_root().display().to_string(),
        "destination": decision.destination.display().to_string(),
        "decisions": engine.decisions().len(),
        "plan_in_force": decision.plan.to_value(),
        "plan": decision.plan.to_value(),
        "compute": compute.to_value(),
        "delivery": {
            "height": cfg.height,
            "hardware_encoder": cfg.hw,
            "output_format": decision.plan.output_format.name(),
            "video_codec": decision.plan.video_codec,
            "rate_control": decision.plan.rate_control,
            "target_bitrate_kbps": decision.plan.target_bitrate_kbps,
            "max_bitrate_kbps": decision.plan.max_bitrate_kbps,
            "constant_frame_rate": decision.plan.constant_frame_rate,
            "frame_rate": decision.plan.frame_rate.map(format_frame_rate),
            "worker_threads": compute.worker_threads,
            "accelerator_selected": compute.accelerator_selected,
        },
    })
}

fn peer(home: &Path) -> R<(ai_providers::Registry, ai_providers::HttpTransport)> {
    let path = ai_providers::config_path(home);
    let registry = ai_providers::Registry::read(&path)?;
    Ok((registry, ai_providers::HttpTransport))
}

fn library_root() -> PathBuf {
    let dest = queue::Config::load().dest;
    if dest.trim().is_empty() {
        crate::engine_cli::runtime_settings()
            .and_then(|settings| {
                settings
                    .get_text("disc.movie_folder")
                    .map_err(|e| e.to_string())
            })
            .ok()
            .filter(|folder| !folder.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| queue::home().join("Library"))
    } else {
        PathBuf::from(dest)
    }
}

const JOURNAL: &str = "autopilot-receipts.log";

fn engine() -> Engine {
    Engine::new(library_root()).with_journal(queue::home().join(JOURNAL))
}

// ---------------------------------------------------------------------------
// The operation the catalog, the RPC and the UI drive
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: [&str; 6] = ["status", "propose", "accept", "execute", "plan", "undo"];

/// Direct fields shared by the local, served and wrapped operation contracts.
pub(crate) fn input_properties() -> Value {
    let mut properties = json!({
        "action": {"type":"string", "enum": ACTIONS},
        "peer_access": {"type":"boolean"},
        "execute": {"type":"boolean"},
        "constant_frame_rate": {"type":"boolean"},
        "chapter_interval_minutes": {"type":"integer", "minimum":1, "maximum":u16::MAX},
        "target_bitrate_kbps": {"type":"integer", "minimum":1, "maximum":u32::MAX},
        "max_bitrate_kbps": {"type":"integer", "minimum":1, "maximum":u32::MAX},
        "passes": {"type":"integer", "enum":[1,2]},
        "crf": {"type":"number", "minimum":0, "maximum":51},
        "cqp": {"type":"integer", "minimum":0, "maximum":51},
        "audio_resync_ms": {"type":"integer", "minimum":-3_600_000, "maximum":3_600_000},
        "audio_speed_ratio": {"type":"number", "minimum":0.5, "maximum":2.0},
    });
    for key in [
        "source",
        "proposal_id",
        "subject",
        "output",
        "output_format",
        "source_class",
        "tier",
        "target",
        "chaptering",
        "encoder",
        "label",
        "video_codec",
        "rate_control",
        "frame_rate",
        "audio_sync_reference",
    ] {
        properties[key] = json!({"type": "string"});
    }
    properties
}

/// Only the peer preference is persistent. A saved action or path could
/// silently turn a status query into a write.
pub(crate) fn validate_fields(fields: &serde_json::Map<String, Value>, defaults: bool) -> R<()> {
    for (key, value) in fields {
        match key.as_str() {
            "peer_access" if value.is_boolean() => {}
            "peer_access" => return Err("Autopilot peer_access must be a boolean".into()),
            "execute" if !defaults && value.is_boolean() => {}
            "execute" if !defaults => return Err("Autopilot execute must be a boolean".into()),
            "constant_frame_rate" if !defaults && value.is_boolean() => {}
            "constant_frame_rate" if !defaults => {
                return Err("Autopilot constant_frame_rate must be a boolean".into())
            }
            "chapter_interval_minutes" if !defaults => {
                let n = value
                    .as_u64()
                    .ok_or("Autopilot chapter_interval_minutes must be a whole number")?;
                if n == 0 || n > u64::from(u16::MAX) {
                    return Err(
                        "Autopilot chapter_interval_minutes must be a positive 16-bit value".into(),
                    );
                }
            }
            "target_bitrate_kbps" | "max_bitrate_kbps" if !defaults => {
                let n = value
                    .as_u64()
                    .ok_or_else(|| format!("Autopilot {key} must be a whole number"))?;
                if n == 0 || n > u64::from(u32::MAX) {
                    return Err(format!(
                        "Autopilot {key} must be a positive 32-bit bitrate in kbps"
                    ));
                }
            }
            "passes" if !defaults => {
                let n = value
                    .as_u64()
                    .ok_or("Autopilot passes must be a whole number")?;
                if !matches!(n, 1 | 2) {
                    return Err("Autopilot passes must be 1 or 2".into());
                }
            }
            "cqp" if !defaults => {
                let n = value
                    .as_u64()
                    .ok_or("Autopilot cqp must be a whole number")?;
                if n > 51 {
                    return Err("Autopilot cqp must be between 0 and 51".into());
                }
            }
            "crf" if !defaults => {
                let f = value.as_f64().ok_or("Autopilot crf must be a number")?;
                if !f.is_finite() || !(0.0..=51.0).contains(&f) {
                    return Err("Autopilot crf must be between 0.0 and 51.0".into());
                }
            }
            "audio_resync_ms" if !defaults => {
                let n = value
                    .as_i64()
                    .ok_or("Autopilot audio_resync_ms must be a whole number")?;
                if n.unsigned_abs() > 3_600_000 {
                    return Err("Autopilot audio_resync_ms must be within one hour".into());
                }
            }
            "audio_speed_ratio" if !defaults => {
                let f = value
                    .as_f64()
                    .ok_or("Autopilot audio_speed_ratio must be a number")?;
                if !f.is_finite() || !(0.5..=2.0).contains(&f) {
                    return Err("Autopilot audio_speed_ratio must be between 0.5 and 2.0".into());
                }
            }
            "action"
            | "source"
            | "proposal_id"
            | "subject"
            | "output"
            | "output_format"
            | "source_class"
            | "tier"
            | "target"
            | "chaptering"
            | "encoder"
            | "label"
            | "video_codec"
            | "rate_control"
            | "frame_rate"
            | "audio_sync_reference"
                if !defaults && value.is_string() => {}
            "action"
            | "source"
            | "proposal_id"
            | "subject"
            | "output"
            | "output_format"
            | "source_class"
            | "tier"
            | "target"
            | "chaptering"
            | "encoder"
            | "label"
            | "video_codec"
            | "rate_control"
            | "frame_rate"
            | "audio_sync_reference"
                if !defaults =>
            {
                return Err(format!("Autopilot {key} must be text"))
            }
            _ => return Err(format!("Unknown autopilot field {key:?}")),
        }
    }
    if !defaults {
        let action = fields
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("status");
        if !ACTIONS.contains(&action) {
            return Err(format!(
                "The autopilot action {action} is not one of {}",
                names(ACTIONS.iter().copied())
            ));
        }
        if matches!(action, "status" | "undo") && fields.contains_key("source") {
            return Err(format!("Autopilot {action} does not take a source file"));
        }
        if matches!(action, "status" | "undo") {
            for key in fields.keys() {
                if !matches!(key.as_str(), "action" | "peer_access") {
                    return Err(format!("Autopilot {action} does not take {key}"));
                }
            }
        }
        for key in fields.keys() {
            let valid = match key.as_str() {
                "proposal_id" => action == "accept",
                "subject" => matches!(action, "accept" | "execute"),
                "execute" => matches!(action, "plan" | "accept"),
                "audio_sync_reference" | "output" => {
                    action == "execute"
                        || (matches!(action, "plan" | "accept")
                            && fields.get("execute") == Some(&Value::Bool(true)))
                }
                _ => true,
            };
            if !valid {
                return Err(format!(
                    "Autopilot {action} does not take {key} without the corresponding operation"
                ));
            }
        }
        if let Some(fmt) = fields.get("output_format").and_then(Value::as_str) {
            if !fmt.is_empty() && fmt != "auto" && OutputFormat::parse(fmt).is_none() {
                return Err(format!("Unknown autopilot output_format {fmt:?}"));
            }
        }
        if let Some(v) = fields.get("source_class").and_then(Value::as_str) {
            if !v.is_empty() && SourceClass::parse(v).is_none() {
                return Err(format!("Unknown autopilot source_class {v:?}"));
            }
        }
        if let Some(v) = fields.get("tier").and_then(Value::as_str) {
            if !v.is_empty() && Tier::parse(v).is_none() {
                return Err(format!("Unknown autopilot tier {v:?}"));
            }
        }
        if let Some(v) = fields.get("target").and_then(Value::as_str) {
            if !v.is_empty() && Target::parse(v).is_none() {
                return Err(format!("Unknown autopilot target {v:?}"));
            }
        }
        if let Some(v) = fields.get("chaptering").and_then(Value::as_str) {
            if !v.is_empty() && Chaptering::parse(v).is_none() {
                return Err(format!("Unknown autopilot chaptering {v:?}"));
            }
        }
        if let Some(v) = fields.get("encoder").and_then(Value::as_str) {
            if !v.is_empty() && EncoderProfile::parse(v).is_none() {
                return Err(format!("Unknown autopilot encoder {v:?}"));
            }
        }
        if let Some(v) = fields.get("video_codec").and_then(Value::as_str) {
            if !v.is_empty() && parse_video_codec(v).is_none() {
                return Err(format!("Unknown autopilot video_codec {v:?}"));
            }
        }
        if let Some(v) = fields.get("rate_control").and_then(Value::as_str) {
            if !v.is_empty() && parse_rate_control(v).is_none() {
                return Err(format!("Unknown autopilot rate_control {v:?}"));
            }
        }
        if let Some(v) = fields.get("frame_rate").and_then(Value::as_str) {
            if !v.is_empty() && parse_frame_rate(v).is_none() {
                return Err(format!("Invalid autopilot frame_rate {v:?}"));
            }
        }
    }
    Ok(())
}

/// Apply optional Premiere-compatible export overrides from an operation request
/// onto `plan`, returning the list of edited field names.
fn apply_plan_overrides(
    plan: &mut Plan,
    input: &Value,
    requested_format: Option<OutputFormat>,
) -> R<Vec<&'static str>> {
    let mut edits = Vec::new();
    if let Some(v) = input["source_class"].as_str().filter(|s| !s.is_empty()) {
        plan.source_class = SourceClass::parse(v).ok_or("Unknown source_class")?;
        edits.push("source_class");
    }
    if let Some(v) = input["tier"].as_str().filter(|s| !s.is_empty()) {
        plan.tier = Tier::parse(v).ok_or("Unknown tier")?;
        edits.push("tier");
    }
    if let Some(v) = input["target"].as_str().filter(|s| !s.is_empty()) {
        plan.target = Target::parse(v).ok_or("Unknown target")?;
        edits.push("target");
    }
    if let Some(v) = input["chaptering"].as_str().filter(|s| !s.is_empty()) {
        plan.chaptering = Chaptering::parse(v).ok_or("Unknown chaptering")?;
        edits.push("chaptering");
    }
    if let Some(n) = input["chapter_interval_minutes"].as_u64() {
        plan.chapter_interval_minutes =
            u16::try_from(n).map_err(|_| "Chapter interval exceeds the supported range")?;
        edits.push("chapter_interval_minutes");
    }
    if let Some(v) = input["encoder"].as_str().filter(|s| !s.is_empty()) {
        plan.encoder = EncoderProfile::parse(v).ok_or("Unknown encoder")?;
        edits.push("encoder");
    }
    if let Some(fmt) = requested_format {
        let was_audio = plan.output_format.is_audio_only();
        plan.output_format = fmt;
        if fmt.is_audio_only() && !was_audio {
            // Strip inherited video settings when switching to soundtrack export.
            // Explicit edits still have to be meaningful for the new format.
            if input.get("target").is_none() {
                plan.target = Target::Keep;
            }
            if input.get("encoder").is_none() {
                plan.encoder = EncoderProfile::Software;
            }
            if input.get("chaptering").is_none() {
                plan.chaptering = Chaptering::None;
            }
            plan.video_codec = "none".to_owned();
            plan.rate_control = "audio".to_owned();
            plan.constant_frame_rate = false;
            plan.frame_rate = None;
            plan.crf_tenths = None;
            plan.cqp = None;
            plan.target_bitrate_kbps = None;
            plan.max_bitrate_kbps = None;
            plan.audio_resync_ms = None;
            plan.audio_speed_ratio_ppm = None;
        } else if !fmt.is_audio_only() && was_audio {
            plan.video_codec = "h264".to_owned();
            plan.rate_control = "vbr_1pass".to_owned();
            plan.constant_frame_rate = true;
        }
        edits.push("output_format");
    }
    if plan.output_format.is_audio_only()
        && (input.get("passes").is_some() || input.get("audio_sync_reference").is_some())
    {
        return Err("Video passes and synchronization require a video output".into());
    }
    if let Some(v) = input["label"].as_str().filter(|s| !s.trim().is_empty()) {
        plan.label = clean_label(v);
        edits.push("label");
    }
    if let Some(v) = input["video_codec"].as_str().filter(|s| !s.is_empty()) {
        let codec = parse_video_codec(v).ok_or("Unknown video_codec")?;
        plan.video_codec = codec.to_owned();
        if codec == "h264_intra" && input["encoder"].as_str().is_none() {
            plan.encoder = EncoderProfile::Software;
        }
        edits.push("video_codec");
    }
    if let Some(v) = input["rate_control"].as_str().filter(|s| !s.is_empty()) {
        plan.rate_control = parse_rate_control(v)
            .ok_or("Unknown rate_control")?
            .to_owned();
        edits.push("rate_control");
    }
    if let Some(passes) = input["passes"].as_u64() {
        if passes == 2 && (input.get("crf").is_some() || input.get("cqp").is_some()) {
            return Err("Two passes require variable bitrate control".into());
        }
        if passes == 2
            && !matches!(
                plan.rate_control.as_str(),
                "vbr_1pass" | "vbr_2pass" | "vbr"
            )
        {
            return Err("Two passes require variable bitrate control".into());
        }
        if passes == 2 && (plan.rate_control == "vbr_1pass" || plan.rate_control == "vbr") {
            plan.rate_control = "vbr_2pass".to_owned();
            edits.push("rate_control");
        } else if passes == 1 && plan.rate_control == "vbr_2pass" {
            plan.rate_control = "vbr_1pass".to_owned();
            edits.push("rate_control");
        }
    }
    if let Some(kbps) = input["target_bitrate_kbps"].as_u64() {
        plan.target_bitrate_kbps =
            Some(u32::try_from(kbps).map_err(|_| "Bitrate exceeds the supported range")?);
        edits.push("target_bitrate_kbps");
    }
    if let Some(kbps) = input["max_bitrate_kbps"].as_u64() {
        plan.max_bitrate_kbps =
            Some(u32::try_from(kbps).map_err(|_| "Bitrate exceeds the supported range")?);
        edits.push("max_bitrate_kbps");
    }
    if (input.get("crf").is_some() && input.get("cqp").is_some())
        || (input.get("rate_control").is_some()
            && ((input.get("crf").is_some() && plan.rate_control != "crf")
                || (input.get("cqp").is_some() && plan.rate_control != "cqp")))
    {
        return Err("The supplied quantizer conflicts with the selected rate control".into());
    }
    if let Some(crf) = input["crf"].as_f64() {
        if !crf.is_finite() || !(0.0..=51.0).contains(&crf) {
            return Err("Autopilot crf must be between 0.0 and 51.0".into());
        }
        plan.crf_tenths = Some((crf * 10.0).round() as u16);
        if input["rate_control"].as_str().is_none() {
            plan.rate_control = "crf".to_owned();
        }
        edits.push("crf");
    }
    if let Some(cqp) = input["cqp"].as_u64() {
        if cqp > 51 {
            return Err("Autopilot cqp must be between 0 and 51".into());
        }
        plan.cqp = Some(cqp as u8);
        if input["rate_control"].as_str().is_none() {
            plan.rate_control = "cqp".to_owned();
        }
        edits.push("cqp");
    }
    if plan.rate_control != "crf" {
        plan.crf_tenths = None;
    }
    if plan.rate_control != "cqp" {
        plan.cqp = None;
    }
    if let Some(cfr) = input["constant_frame_rate"].as_bool() {
        plan.constant_frame_rate = cfr;
        if !cfr {
            plan.frame_rate = None;
        }
        edits.push("constant_frame_rate");
    }
    if let Some(v) = input["frame_rate"].as_str().filter(|s| !s.is_empty()) {
        if input["constant_frame_rate"] == false {
            return Err("An explicit frame rate requires constant_frame_rate".into());
        }
        plan.constant_frame_rate = true;
        plan.frame_rate = Some(parse_frame_rate(v).ok_or("Invalid frame_rate")?);
        edits.push("frame_rate");
    }
    if let Some(ms) = input["audio_resync_ms"].as_i64() {
        plan.audio_resync_ms = Some(ms);
        edits.push("audio_resync_ms");
    }
    if let Some(ratio) = input["audio_speed_ratio"].as_f64() {
        if !ratio.is_finite() || !(0.5..=2.0).contains(&ratio) {
            return Err("Autopilot audio_speed_ratio must be between 0.5 and 2.0".into());
        }
        plan.audio_speed_ratio_ppm = Some((ratio * 1_000_000.0).round() as u32);
        edits.push("audio_speed_ratio");
    }
    Ok(edits)
}

/// Execute the same effective request on every surface.
pub fn operation(input: &Value) -> R<Value> {
    // Resolve relative inputs once, before saving a document that can be
    // accepted by another process running from a different directory.
    let mut request = input.clone();
    for key in ["source", "output", "audio_sync_reference"] {
        if let Some(raw) = request[key].as_str().filter(|s| !s.trim().is_empty()) {
            if Path::new(raw).is_relative() {
                request[key] =
                    json!(std::path::absolute(raw)
                        .map_err(|e| format!("Cannot resolve {key}: {e}"))?);
            }
        }
    }
    let input = &request;
    let consult = input["peer_access"]
        .as_bool()
        .ok_or("Invalid peer access setting")?;
    let requested_format = input["output_format"]
        .as_str()
        .filter(|s| !s.trim().is_empty() && *s != "auto")
        .map(|s| OutputFormat::parse(s).ok_or_else(|| format!("Unknown output_format {s:?}")))
        .transpose()?;
    let run_now = input["execute"].as_bool().unwrap_or(false);
    let requested_format =
        if let Some(out) = input["output"].as_str().filter(|s| !s.trim().is_empty()) {
            if !run_now && input["action"] != "execute" {
                return Err("An output path requires execution".into());
            }
            if let Some(source) = input["source"].as_str() {
                if paths_refer_to_same_file(Path::new(source), Path::new(out)) {
                    return Err("Output path must not overwrite the source file".into());
                }
            }
            if Path::new(out).symlink_metadata().is_ok() {
                return Err(format!("Output already exists: {out}"));
            }
            let format = Path::new(out)
                .extension()
                .and_then(|e| e.to_str())
                .and_then(OutputFormat::parse)
                .ok_or("Unsupported output file extension")?;
            if requested_format.is_some_and(|f| f != format) {
                return Err("The output extension does not match output_format".into());
            }
            Some(format)
        } else {
            requested_format
        };
    match input["action"].as_str().unwrap_or("status") {
        "status" => status(consult),
        "propose" => {
            let source = input["source"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or("The autopilot proposal names no source file")?;
            let mut obs = Observation::probe_file(Path::new(source))?;
            obs.label = resolve_unique_label_for_source(&obs.label, Path::new(source));
            propose_source(obs, Some(source), consult, requested_format, input)
        }
        "accept" => accept_staged(input, requested_format, run_now),
        "execute" => execute_operation(input, requested_format),
        "plan" => {
            let source = input["source"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or("The autopilot plan names no source file")?;
            let mut obs = Observation::probe_file(Path::new(source))?;
            obs.label = resolve_unique_label_for_source(&obs.label, Path::new(source));
            file_plan(obs, Some(source), consult, requested_format, input, run_now)
        }
        "undo" => undo(),
        other => Err(format!("Unknown autopilot action {other}")),
    }
}

fn load_history() -> recipe_history::RecipeHistory {
    let path = history_path();
    if path.is_file() {
        recipe_history::RecipeHistory::load(&path).unwrap_or_default()
    } else {
        recipe_history::RecipeHistory::new()
    }
}

fn save_history(history: &recipe_history::RecipeHistory) -> R<()> {
    let path = history_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    history.save(&path)
}

fn propose_source(
    mut obs: Observation,
    source: Option<&str>,
    consult: bool,
    requested_format: Option<OutputFormat>,
    input: &Value,
) -> R<Value> {
    let compute = ComputeAssessment::measure();
    let history = load_history();
    let base_raw = AutopilotAdvisor::propose_for_compute(&obs, &compute);
    let (mut baseline, learned_basis) =
        AutopilotAdvisor::apply_learned_history(&obs, base_raw, &compute, &history);
    let _ = apply_plan_overrides(&mut baseline, input, requested_format)?;
    if let Some(src) = source {
        let unique = resolve_unique_label_for_source(&baseline.label, Path::new(src));
        baseline.label = unique.clone();
        obs.label = unique;
    }
    validate_plan_semantics(&obs, &baseline, &compute)?;

    let mut peer_ready = false;
    let mut verified = VerifiedProposal {
        proposal: baseline.clone(),
        source: DecisionSource::Deterministic,
        fallback: None,
    };
    if consult {
        match peer(&queue::home()) {
            Ok((registry, transport)) => {
                let ai = AiRouter::new(&registry, &transport);
                peer_ready = ai.is_ready();
                verified = AutopilotAdvisor::refine_for_compute(
                    &obs,
                    baseline.clone(),
                    &compute,
                    &ai,
                    Some(&history),
                );
            }
            Err(why) => {
                verified.fallback = Some(why);
            }
        }
    }
    if let Some(src) = source {
        let unique = resolve_unique_label_for_source(&verified.proposal.label, Path::new(src));
        verified.proposal.label = unique.clone();
        obs.label = unique;
    }
    stage_proposal_document(
        "propose",
        &obs,
        source,
        consult,
        peer_ready,
        &baseline,
        &verified,
        &compute,
        learned_basis,
    )
}

#[allow(clippy::too_many_arguments)]
fn stage_proposal_document(
    action: &str,
    obs: &Observation,
    source: Option<&str>,
    consult: bool,
    peer_ready: bool,
    baseline: &Plan,
    verified: &VerifiedProposal<Plan>,
    compute: &ComputeAssessment,
    learned_basis: Option<String>,
) -> R<Value> {
    let proposal_id = new_proposal_id(&obs.label);
    let changes = diff_plans(baseline, &verified.proposal);
    let line = receipt(obs, &verified.proposal);
    let mut cfg = queue::Config::load();
    verified.proposal.configure(&mut cfg);
    let kept = proposal_path(&proposal_id);
    let mut document = json!({
        "action": action,
        "status": "pending_acceptance",
        "applied": false,
        "acceptance_required": true,
        "proposal_id": proposal_id,
        "subject": obs.label,
        "file": source,
        "origin": obs.origin.name(),
        "source": match verified.source {
            DecisionSource::Deterministic => "deterministic",
            DecisionSource::Refined => "refined",
        },
        "peer_access": consult,
        "peer_ready": peer_ready,
        "fallback": verified.fallback,
        "learned_basis": learned_basis,
        "receipt": line.line(),
        "baseline": baseline.to_value(),
        "proposed": verified.proposal.to_value(),
        "plan": verified.proposal.to_value(),
        "changes": changes.iter().map(PlanDiff::to_value).collect::<Vec<_>>(),
        "compute": compute.to_value(),
        "media_summary": telemetry(obs, &verified.proposal, compute),
        "delivery": {
            "height": cfg.height,
            "hardware_encoder": cfg.hw,
            "output_format": verified.proposal.output_format.name(),
            "video_codec": verified.proposal.video_codec,
            "rate_control": verified.proposal.rate_control,
            "target_bitrate_kbps": verified.proposal.target_bitrate_kbps,
            "max_bitrate_kbps": verified.proposal.max_bitrate_kbps,
            "constant_frame_rate": verified.proposal.constant_frame_rate,
            "frame_rate": verified.proposal.frame_rate.map(format_frame_rate),
            "worker_threads": compute.worker_threads,
            "accelerator_selected": compute.accelerator_selected,
        },
    });
    write_json(&kept, &document)
        .map_err(|e| format!("Cannot save the pending proposal document: {e}"))?;
    document["proposal_document"] = json!(kept);
    Ok(document)
}

fn file_plan(
    mut obs: Observation,
    source: Option<&str>,
    consult: bool,
    requested_format: Option<OutputFormat>,
    input: &Value,
    run_now: bool,
) -> R<Value> {
    let compute = ComputeAssessment::measure();
    let history = load_history();
    let base_raw = AutopilotAdvisor::propose_for_compute(&obs, &compute);
    let (mut baseline, learned_basis) =
        AutopilotAdvisor::apply_learned_history(&obs, base_raw, &compute, &history);
    let _ = apply_plan_overrides(&mut baseline, input, requested_format)?;
    if let Some(src) = source {
        let unique = resolve_unique_label_for_source(&baseline.label, Path::new(src));
        baseline.label = unique.clone();
        obs.label = unique;
    }
    validate_plan_semantics(&obs, &baseline, &compute)?;

    let mut peer_ready = false;
    let mut verified = VerifiedProposal {
        proposal: baseline.clone(),
        source: DecisionSource::Deterministic,
        fallback: None,
    };
    if consult {
        match peer(&queue::home()) {
            Ok((registry, transport)) => {
                let ai = AiRouter::new(&registry, &transport);
                peer_ready = ai.is_ready();
                verified = AutopilotAdvisor::refine_for_compute(
                    &obs,
                    baseline.clone(),
                    &compute,
                    &ai,
                    Some(&history),
                );
            }
            Err(why) => {
                verified.fallback = Some(why);
            }
        }
    }

    if let Some(src) = source {
        let unique = resolve_unique_label_for_source(&verified.proposal.label, Path::new(src));
        verified.proposal.label = unique.clone();
        obs.label = unique;
    }

    // R13 enforcement: an AI-refined proposal MUST NOT be auto-applied or
    // persisted to the library without explicit user acceptance.
    if verified.source == DecisionSource::Refined {
        return stage_proposal_document(
            "plan",
            &obs,
            source,
            consult,
            peer_ready,
            &baseline,
            &verified,
            &compute,
            learned_basis,
        );
    }

    let mut engine = engine();
    let decision = engine.accept_proposal(
        &obs,
        verified.proposal,
        DecisionSource::Deterministic,
        verified.fallback,
        &compute,
    )?;
    let mut document = report(
        &engine,
        &decision,
        peer_ready,
        decision.fallback.clone(),
        &compute,
    );
    document["action"] = json!("plan");
    document["file"] = json!(source);
    document["subject"] = json!(decision.subject);
    document["peer_access"] = json!(consult);
    if let Some(basis) = learned_basis {
        document["learned_basis"] = json!(basis);
    }
    let baseline = AutopilotAdvisor::propose_for_compute(&obs, &compute);
    finish_decision(
        &mut engine,
        input,
        document,
        &obs,
        &decision.plan,
        &baseline,
        &decision.destination,
        &compute,
        run_now,
        None,
    )
}

fn find_staged_proposal(proposal_id: Option<&str>, subject: Option<&str>) -> R<(PathBuf, Value)> {
    if let Some(id) = proposal_id.filter(|s| !s.trim().is_empty()) {
        if !id.starts_with("proposal-")
            || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err("Invalid proposal_id".into());
        }
        let path = proposal_path(id);
        let raw = fs::read_to_string(&path)
            .map_err(|_| format!("Pending autopilot proposal {id:?} was not found"))?;
        let doc: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("Pending autopilot proposal {id:?} is unreadable: {e}"))?;
        if doc["proposal_id"] != id || subject.is_some_and(|v| !v.is_empty() && doc["subject"] != v)
        {
            return Err("The supplied subject and proposal do not match".into());
        }
        return Ok((path, doc));
    }
    let mut candidates = list_pending_proposal_files();
    if let Some(subj) = subject.filter(|s| !s.trim().is_empty()) {
        candidates.retain(|(_, doc)| doc["subject"].as_str() == Some(subj));
    }
    if candidates.len() > 1 {
        return Err("Several proposals match. Supply the proposal_id to accept".into());
    }
    candidates
        .pop()
        .ok_or_else(|| "There is no pending autopilot proposal to accept".into())
}

fn accept_staged(input: &Value, requested_format: Option<OutputFormat>, run_now: bool) -> R<Value> {
    let mut engine = engine();
    engine.lock_history()?;
    let (staged_path, staged) =
        find_staged_proposal(input["proposal_id"].as_str(), input["subject"].as_str())?;
    let baseline = Plan::from_value(&staged["baseline"])
        .ok_or("The pending proposal carries an invalid baseline plan")?;
    let mut plan = Plan::from_value(&staged["proposed"])
        .or_else(|| Plan::from_value(&staged["plan"]))
        .ok_or("The pending proposal carries an invalid proposed plan")?;

    let user_edits = apply_plan_overrides(&mut plan, input, requested_format)?;

    let source_file = staged["file"].as_str().map(str::to_owned);
    if let Some(src) = input["source"].as_str() {
        if !source_file
            .as_deref()
            .is_some_and(|p| same_source_path(Path::new(p), Path::new(src)))
        {
            return Err("Source does not match the pending proposal".into());
        }
    }
    let origin = staged["origin"]
        .as_str()
        .and_then(Origin::parse)
        .unwrap_or(Origin::File);
    let mut obs = match source_file.as_deref() {
        Some(p) => Observation::probe_file(Path::new(p))?,
        None if origin == Origin::File => {
            return Err("The pending file proposal has no source".into())
        }
        _ => Observation::unmeasured(staged["subject"].as_str().unwrap_or(&plan.label), origin),
    };
    if let Some(src) = source_file.as_deref() {
        let unique = resolve_unique_label_for_source(&plan.label, Path::new(src));
        plan.label = unique.clone();
        obs.label = unique;
    } else {
        obs.label = plan.label.clone();
    }
    let compute = ComputeAssessment::measure();
    validate_plan_semantics(&obs, &plan, &compute)?;

    let decision_source = if staged["source"].as_str() == Some("refined") {
        DecisionSource::Refined
    } else {
        DecisionSource::Deterministic
    };
    let peer_access = staged["peer_access"].as_bool().unwrap_or(true);
    let peer_ready = staged["peer_ready"].as_bool().unwrap_or(false);
    let fallback = staged["fallback"].as_str().map(str::to_owned);
    let proposal_id = staged["proposal_id"]
        .as_str()
        .unwrap_or_default()
        .to_owned();

    let decision =
        engine.accept_proposal(&obs, plan.clone(), decision_source, fallback, &compute)?;

    let mut document = report(
        &engine,
        &decision,
        peer_ready,
        decision.fallback.clone(),
        &compute,
    );
    document["action"] = json!("accept");
    document["status"] = json!("accepted");
    document["accepted_by_user"] = json!(true);
    document["proposal_id"] = json!(proposal_id);
    document["file"] = json!(source_file);
    document["subject"] = json!(decision.subject);
    document["peer_access"] = json!(peer_access);
    document["user_edits"] = json!(user_edits);
    document["baseline"] = baseline.to_value();
    document["changes"] = json!(diff_plans(&baseline, &decision.plan)
        .iter()
        .map(PlanDiff::to_value)
        .collect::<Vec<_>>());
    document["quality_measured"] = json!(false);
    document["recipe_history"] = json!({
        "recorded": false,
        "reason": "Recipe history updates only after verified execution measures the actual output artifact",
    });

    finish_decision(
        &mut engine,
        input,
        document,
        &obs,
        &decision.plan,
        &baseline,
        &decision.destination,
        &compute,
        run_now,
        Some(&staged_path),
    )
}

fn execute_operation(input: &Value, requested_format: Option<OutputFormat>) -> R<Value> {
    let source = input["source"].as_str().filter(|s| !s.trim().is_empty());
    let subject = input["subject"].as_str().filter(|s| !s.trim().is_empty());
    let mut engine = engine();
    engine.lock_history()?;
    let key = subject
        .map(clean_label)
        .or_else(|| {
            source.map(|src| {
                let path = Path::new(src);
                resolve_unique_label_for_source(&label_from_path(path), path)
            })
        })
        .ok_or("Autopilot execute requires a 'subject' or 'source' file")?;

    // Only a filed recipe may supply execution settings. Pending suggestions
    // cannot override, or block execution of, an already reviewed recipe.
    let kept = decision_path(&key);
    let existing = match fs::read(&kept) {
        Ok(bytes) => Some(
            serde_json::from_slice::<Value>(&bytes)
                .map_err(|e| format!("Cannot read the filed decision for {key:?}: {e}"))?,
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("Cannot read the filed decision for {key:?}: {e}")),
    };
    let saved = existing.as_ref().and_then(|d| d["file"].as_str());
    if let (Some(requested), Some(saved)) = (source, saved) {
        if !same_source_path(Path::new(requested), Path::new(saved)) {
            return Err("Source does not match the filed subject".into());
        }
    }
    let Some(src) = source.or(saved) else {
        if list_pending_proposal_files()
            .iter()
            .any(|(_, p)| p["subject"] == key)
        {
            return Err(format!(
                "Pending proposal for {key:?} requires explicit acceptance"
            ));
        }
        return Err(format!("No filed source for {key:?}. Supply a source file"));
    };
    let src = src.to_owned();
    let mut obs = Observation::probe_file(Path::new(&src))?;
    obs.label = key.clone();
    let compute = ComputeAssessment::measure();
    let default = AutopilotAdvisor::propose_for_compute(&obs, &compute);
    let baseline = existing
        .as_ref()
        .and_then(|doc| Plan::from_value(&doc["baseline"]))
        .unwrap_or_else(|| default.clone());
    let mut plan = match &existing {
        Some(doc) => Plan::from_value(&doc["plan"])
            .ok_or_else(|| format!("Filed decision for {key:?} has no valid plan"))?,
        None => AutopilotAdvisor::apply_learned_history(&obs, default, &compute, &load_history()).0,
    };
    let edits = apply_plan_overrides(&mut plan, input, requested_format)?;
    plan.label = resolve_unique_label_for_source(&plan.label, Path::new(&src));
    obs.label = plan.label.clone();
    validate_plan_semantics(&obs, &plan, &compute)?;

    // An edit changes the plan in force and must have its own undo entry.
    // A plain execution of the existing recipe does not create another filing.
    let mut document = existing.unwrap_or(Value::Null);
    let destination = if document["plan"] == plan.to_value()
        && saved_source_matches(&document, &src)
    {
        document["destination"]
            .as_str()
            .map(PathBuf::from)
            .unwrap_or_else(|| engine.library_root().join(plan.destination()))
    } else {
        let decision =
            engine.accept_proposal(&obs, plan, DecisionSource::Deterministic, None, &compute)?;
        plan = decision.plan.clone();
        document = report(&engine, &decision, false, None, &compute);
        document["peer_access"] = json!(false);
        document["baseline"] = baseline.to_value();
        document["user_edits"] = json!(edits);
        document["changes"] = json!(diff_plans(&baseline, &plan)
            .iter()
            .map(PlanDiff::to_value)
            .collect::<Vec<_>>());
        decision.destination
    };
    document["action"] = json!("execute");
    document["file"] = json!(src);
    document["subject"] = json!(plan.label);
    document["compute"] = compute.to_value();
    finish_decision(
        &mut engine,
        input,
        document,
        &obs,
        &plan,
        &baseline,
        &destination,
        &compute,
        true,
        None,
    )
}

fn saved_source_matches(document: &Value, source: &str) -> bool {
    document["file"]
        .as_str()
        .is_some_and(|p| same_source_path(Path::new(p), Path::new(source)))
}

/// Keep the writer lock through publication and rollback. Failed conversions
/// must leave both a previous decision and a pending proposal available.
#[allow(clippy::too_many_arguments)]
fn finish_decision(
    engine: &mut Engine,
    input: &Value,
    mut document: Value,
    obs: &Observation,
    plan: &Plan,
    baseline: &Plan,
    destination: &Path,
    compute: &ComputeAssessment,
    run_now: bool,
    staged: Option<&Path>,
) -> R<Value> {
    let kept = decision_path(&plan.label);
    let new_filing = !engine.decisions().is_empty();
    if new_filing {
        if let Err(error) = write_json(&kept, &document) {
            engine
                .undo()
                .map_err(|e| format!("Cannot save decision: {error}. Undo failed: {e}"))?;
            return Err(format!("Cannot save the decision document: {error}"));
        }
    }
    let mut archived = None;
    let result = (|| -> R<_> {
        if let Some(path) = staged {
            let review = relocate_to_review(path, &queue::home(), "accepted-proposals")?
                .ok_or("The pending proposal disappeared before acceptance")?;
            archived = Some((review, path));
        }
        if !run_now {
            return Ok(None);
        }
        let source = document["file"]
            .as_str()
            .ok_or("Execution requires a readable source file")?;
        let path = |key: &str| {
            input[key]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .map(Path::new)
        };
        run_execution_pipeline(
            Path::new(source),
            obs,
            plan,
            destination,
            path("output"),
            path("audio_sync_reference"),
            compute,
        )
        .map(Some)
    })();
    let result = match result {
        Ok(result) => result,
        Err(mut error) => {
            if new_filing {
                let rollback = engine
                    .undo()
                    .and_then(|undone| match undone.previous_document {
                        Some(previous) => write_json(&kept, &previous),
                        None => relocate_to_review(&kept, &queue::home(), "decisions").map(|_| ()),
                    });
                if let Err(e) = rollback {
                    error.push_str(&format!(". Cannot restore the previous filing: {e}"));
                }
            }
            if let Some((review, path)) = archived {
                if let Err(e) = fs::rename(&review, path) {
                    error.push_str(&format!(
                        ". Cannot restore proposal from {}: {e}",
                        review.display()
                    ));
                }
            }
            return Err(error);
        }
    };
    document["decision_document"] = json!(kept);
    if let Some((execution, quality)) = result {
        if document["action"] == "execute" {
            document["status"] = json!("executed");
            document["receipt"] = json!(format!(
                "executed {} -> {} ({} bytes, verified)",
                plan.label,
                execution["output_path"].as_str().unwrap_or_default(),
                execution["bytes"]
            ));
        }
        record_measured_quality_in_history(&mut document, obs, baseline, plan, &quality);
        document["execution"] = execution;
        // Media is already verified and published. Failure to update the
        // descriptive record must not turn a successful export into a retry.
        if let Err(error) = write_json(&kept, &document) {
            document["document_error"] = json!(error);
        }
    }
    Ok(document)
}

/// Verified artifact inspection record produced by reading back the written output.
#[derive(Clone, Debug)]
struct VerifiedArtifact {
    bytes: u64,
    sha256: String,
    container: String,
    video_width: Option<u32>,
    video_height: Option<u32>,
    video_codec: Option<String>,
    video_frames: Option<usize>,
    video_keyframes: Option<usize>,
    all_intra_verified: Option<bool>,
    measured_video_bitrate_kbps: Option<u32>,
    measured_fps: Option<f64>,
    constant_frame_rate_verified: Option<bool>,
    audio_codec: Option<String>,
    audio_sample_rate: Option<u32>,
    audio_channels: Option<u32>,
    max_av_drift_ms: Option<i64>,
}

/// Real post-encode quality measurement computed from the source and output
/// artifacts. When decoding is unavailable, `measured` is `false` and
/// `quality_delta` is `None` (never a fabricated constant).
#[derive(Clone, Debug)]
struct QualityMeasurement {
    measured: bool,
    method: &'static str,
    reason: Option<&'static str>,
    psnr_db: Option<f64>,
    luma_mae: Option<f64>,
    audio_snr_db: Option<f64>,
    frames_compared: usize,
    samples_compared: usize,
    quality_delta: Option<f64>,
}

impl QualityMeasurement {
    fn to_value(&self) -> Value {
        json!({
            "measured": self.measured,
            "method": self.method,
            "reason": self.reason,
            "psnr_db": self.psnr_db,
            "luma_mae": self.luma_mae,
            "audio_snr_db": self.audio_snr_db,
            "frames_compared": self.frames_compared,
            "samples_compared": self.samples_compared,
            "quality_delta": self.quality_delta,
        })
    }
}

fn record_measured_quality_in_history(
    document: &mut Value,
    obs: &Observation,
    baseline: &Plan,
    executed_plan: &Plan,
    quality: &QualityMeasurement,
) {
    document["quality_measured"] = json!(quality.measured);
    document["measured_quality_delta"] = json!(quality.quality_delta);
    if let (true, Some(delta)) = (quality.measured, quality.quality_delta) {
        let mut history = load_history();
        match history.record_job(
            obs.fingerprint(),
            baseline.to_history_recipe(),
            executed_plan.to_history_recipe(),
            delta,
        ) {
            Ok(o) => {
                if let Err(reason) = save_history(&history) {
                    document["recipe_history"] = json!({"recorded":false, "reason":reason});
                    return;
                }
                document["recipe_history"] = json!({
                    "recorded": true,
                    "measured_quality_delta": delta,
                    "class_anchor": o.class_anchor,
                    "overridden": o.overridden,
                    "consistent_observations": o.consistent_observations,
                    "default_shifted": o.default_shifted,
                });
            }
            Err(err) => {
                document["recipe_history"] = json!({
                    "recorded": false,
                    "reason": err,
                });
            }
        }
    } else {
        document["recipe_history"] = json!({
            "recorded": false,
            "reason": quality
                .reason
                .unwrap_or("quality measurement unavailable; unmeasured result not recorded"),
        });
    }
}

fn sha256_file(path: &Path) -> R<(u64, String)> {
    let mut file =
        fs::File::open(path).map_err(|e| format!("Open output for verification: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Read output for verification: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok((total, hex))
}

/// Independently read back and verify a finished output artifact against the
/// source observation and accepted plan (R5/R7/R18).
fn verify_output_artifact(output: &Path, obs: &Observation, plan: &Plan) -> R<VerifiedArtifact> {
    if !output.is_file() {
        return Err(format!(
            "Expected output file was not created: {}",
            output.display()
        ));
    }
    let (bytes, sha256) = sha256_file(output)?;
    if bytes == 0 {
        return Err(format!("Output file is empty: {}", output.display()));
    }
    let probed = file_intake::probe(output)?;
    use file_intake::{AudioCodec, Container};
    let expected = match plan.output_format {
        OutputFormat::Mp4 | OutputFormat::Mov | OutputFormat::M4a => Container::IsoBaseMedia,
        OutputFormat::Mkv => Container::Matroska,
        OutputFormat::Wav => Container::Wave,
        OutputFormat::Flac => Container::Flac,
        OutputFormat::Ac3 => Container::Elementary,
    };
    if probed.container != expected {
        return Err(format!(
            "Expected {} output, found {}",
            expected.name(),
            probed.container.name()
        ));
    }
    if plan.output_format.is_audio_only() {
        let audio = probed
            .audio
            .ok_or("Verified audio output contains no readable audio stream")?;
        if !matches!(
            (plan.output_format, audio.codec),
            (OutputFormat::M4a, AudioCodec::Aac)
                | (OutputFormat::Ac3, AudioCodec::Ac3)
                | (OutputFormat::Wav, AudioCodec::Pcm)
                | (OutputFormat::Flac, AudioCodec::Flac)
        ) {
            return Err(format!("Unexpected audio codec {}", audio.codec.name()));
        }
        if audio.sample_rate.unwrap_or(0) == 0 || audio.channels.unwrap_or(0) == 0 {
            return Err("Verified audio output reported invalid sample rate or channels".into());
        }
        return Ok(VerifiedArtifact {
            bytes,
            sha256,
            container: probed.container.name().to_owned(),
            video_width: None,
            video_height: None,
            video_codec: None,
            video_frames: None,
            video_keyframes: None,
            all_intra_verified: None,
            measured_video_bitrate_kbps: None,
            measured_fps: None,
            constant_frame_rate_verified: None,
            audio_codec: Some(audio.codec.name().to_owned()),
            audio_sample_rate: audio.sample_rate,
            audio_channels: audio.channels,
            max_av_drift_ms: None,
        });
    }

    if obs.has_audio() && probed.audio.is_none() {
        return Err("The video export lost the source soundtrack".into());
    }
    // Deep ISO BMFF verification for MP4/MOV outputs (bitstream codec, keyframes,
    // CFR stts timing, average bitrate, and A/V sync diagnostics).
    let mut video_frames = None;
    let mut video_keyframes = None;
    let mut all_intra_verified = None;
    let mut measured_video_bitrate_kbps = None;
    let mut measured_fps = None;
    let mut constant_frame_rate_verified = None;
    let mut max_av_drift_ms = None;
    let mut mp4_video_codec: Option<String> = None;
    let mut mp4_dims: Option<(u32, u32)> = None;

    if matches!(plan.output_format, OutputFormat::Mp4 | OutputFormat::Mov) {
        let tracks = crate::media_pipeline::mp4::read_tracks(output)?;
        let vt = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("No output video track")?;
        if vt.sizes.is_empty() || vt.sizes.contains(&0) {
            return Err("Encoded output has missing or empty video samples".into());
        }
        let fc = vt.codec.trim().to_owned();
        mp4_video_codec = Some(fc);
        mp4_dims = Some((vt.width, vt.height));
        let frames = vt.sizes.len();
        let kfs = if vt.sync_samples.is_empty() && frames > 0 {
            frames
        } else {
            vt.sync_samples.len()
        };
        video_frames = Some(frames);
        video_keyframes = Some(kfs);
        all_intra_verified = Some(frames > 0 && kfs == frames);
        let total_video_bytes: u64 = vt.sizes.iter().map(|&s| u64::from(s)).sum();
        let sync = crate::media_pipeline::audio_sync::analyze_mp4_sync(output)?;
        measured_fps = Some(sync.video_fps);
        constant_frame_rate_verified = Some(!sync.video_vfr);
        if sync.video_duration_ms > 0 {
            let kbps = ((total_video_bytes as f64 * 8.0)
                / (sync.video_duration_ms as f64 / 1000.0)
                / 1000.0)
                .round() as u32;
            measured_video_bitrate_kbps = Some(kbps);
        }
        if !sync.audio_tracks.is_empty() {
            max_av_drift_ms = sync
                .audio_tracks
                .iter()
                .map(|t| t.delta_vs_video_ms)
                .max_by_key(|d| d.abs());
        }
    } else if plan.output_format == OutputFormat::Mkv {
        let budget = crate::memory_budget::shared_status();
        let limit = (!budget.mode.is_yolo()).then_some(budget.headroom_system);
        let track = crate::media_pipeline::mkv::index_mkv_video_streaming(output, limit)?
            .ok_or("No Matroska video samples")?;
        let expected_codec = match plan.video_codec.as_str() {
            "h264" | "h264_intra" => "V_MPEG4/ISO/AVC",
            "hevc" => "V_MPEGH/ISO/HEVC",
            "av1" => "V_AV1",
            _ => return Err("Invalid Matroska video codec".into()),
        };
        if track.codec_id != expected_codec {
            return Err(format!(
                "Expected {expected_codec}, found {}",
                track.codec_id
            ));
        }
        let frames = track.packets.len();
        let mut times = Vec::with_capacity(frames);
        let mut total = 0u64;
        let mut keys = 0usize;
        for packet in &track.packets {
            if packet.byte_len == 0 || packet.file_offset.saturating_add(packet.byte_len) > bytes {
                return Err("Invalid Matroska video packet bounds".into());
            }
            total = total
                .checked_add(packet.byte_len)
                .ok_or("Video packet size overflow")?;
            keys += usize::from(packet.keyframe);
            times.push(packet.timestamp_ms);
        }
        times.sort_unstable();
        let first = *times.first().ok_or("No Matroska video frames")?;
        let (n, d) = probed.video.and_then(|v| v.fps).unwrap_or(track.fps);
        if n == 0 || d == 0 {
            return Err("Missing Matroska video timing".into());
        }
        let frame_ms = f64::from(d) * 1000.0 / f64::from(n);
        let duration_ms = (times[frames - 1] - first) as f64 + frame_ms;
        video_frames = Some(frames);
        video_keyframes = Some(keys);
        all_intra_verified = Some(keys == frames);
        measured_fps = Some(frames as f64 * 1000.0 / duration_ms);
        measured_video_bitrate_kbps = Some((total as f64 * 8.0 / duration_ms).round() as u32);
        // Block timecodes are quantized to milliseconds.
        constant_frame_rate_verified = Some(
            times
                .windows(2)
                .all(|pair| ((pair[1] - pair[0]) as f64 - frame_ms).abs() <= 1.0),
        );
    }

    let (video_width, video_height, video_codec) = if let Some(video) = probed.video {
        (video.width, video.height, video.codec.name().to_owned())
    } else if let (Some((w, h)), Some(fc)) = (mp4_dims, mp4_video_codec.clone()) {
        (w, h, fc)
    } else {
        return Err("Verified video output contains no readable video track".into());
    };

    if video_width < 16 || video_height < 16 {
        return Err(format!(
            "Verified video output has invalid dimensions {}x{}",
            video_width, video_height
        ));
    }
    if plan.target.height() > 0 && video_height != plan.target.height() {
        return Err(format!(
            "Output height {video_height} does not match {}",
            plan.target.height()
        ));
    }
    if let Some(src_h) = obs.height() {
        if video_height < (src_h & !1).max(16) {
            return Err(format!(
                "below_source_floor: Verified video output height {} fell below source floor {}",
                video_height, src_h
            ));
        }
    }
    if let Some(ref fc) = mp4_video_codec {
        let codec_ok = match plan.video_codec.as_str() {
            "h264" | "h264_intra" => matches!(fc.as_str(), "avc1" | "avc3"),
            "hevc" => matches!(fc.as_str(), "hvc1" | "hev1"),
            "av1" => fc == "av01",
            _ => true,
        };
        if !codec_ok {
            return Err(format!(
                "codec_mismatch: requested {} but output container recorded codec '{}'",
                plan.video_codec, fc
            ));
        }
    }
    if plan.video_codec == "h264_intra" && all_intra_verified == Some(false) {
        return Err(format!(
            "all_intra_missing: requested mezzanine all-intra output but only {:?}/{:?} frames were keyframes",
            video_keyframes, video_frames
        ));
    }
    if plan.constant_frame_rate && constant_frame_rate_verified == Some(false) {
        return Err("vfr_drift: requested constant frame rate (CFR) but output reported variable frame rate".into());
    }

    Ok(VerifiedArtifact {
        bytes,
        sha256,
        container: probed.container.name().to_owned(),
        video_width: Some(video_width),
        video_height: Some(video_height),
        video_codec: Some(mp4_video_codec.unwrap_or(video_codec)),
        video_frames,
        video_keyframes,
        all_intra_verified,
        measured_video_bitrate_kbps,
        measured_fps,
        constant_frame_rate_verified,
        audio_codec: probed.audio.map(|a| a.codec.name().to_owned()),
        audio_sample_rate: probed.audio.and_then(|a| a.sample_rate),
        audio_channels: probed.audio.and_then(|a| a.channels),
        max_av_drift_ms,
    })
}

const QUALITY_SAMPLE_FRAMES: usize = 6;
const QUALITY_AUDIO_SAMPLES: usize = 48_000;

/// Compact single-plane luma frame normalized to `[0.0, 255.0]` for bounded
/// sampled PSNR/MAE comparison without retaining full decoded videos.
#[derive(Clone, Debug)]
struct SampledLumaFrame {
    width: usize,
    height: usize,
    luma: Vec<f32>,
}

/// Telemetry proving bounded frame residency during video quality sampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct VideoQualitySampleStats {
    source_streaming: bool,
    output_streaming: bool,
    source_total_frames: usize,
    output_total_frames: usize,
    source_frames_decoded: usize,
    output_frames_decoded: usize,
    max_retained_frames: usize,
    source_bytes_read: u64,
    output_bytes_read: u64,
    source_file_bytes: u64,
    output_file_bytes: u64,
}

/// Telemetry proving bounded incremental I/O and residency during audio quality sampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AudioQualitySampleStats {
    source_streaming: bool,
    output_streaming: bool,
    source_bytes_read: u64,
    output_bytes_read: u64,
    source_file_bytes: u64,
    output_file_bytes: u64,
    source_samples_retained: usize,
    output_samples_retained: usize,
}

fn luma_from_precision_frame(frame: &crate::footage::PrecisionFrame) -> SampledLumaFrame {
    match frame {
        crate::footage::PrecisionFrame::Yuv(yuv) => {
            let w = yuv.width() as usize;
            let h = yuv.height() as usize;
            let max_val = ((1u32 << yuv.bit_depth().clamp(8, 16)) - 1) as f32;
            let scale = 255.0 / max_val.max(1.0);
            let luma = yuv.y().iter().map(|&v| f32::from(v) * scale).collect();
            SampledLumaFrame {
                width: w,
                height: h,
                luma,
            }
        }
        crate::footage::PrecisionFrame::Rgb16(pic) => {
            let w = pic.width() as usize;
            let h = pic.height() as usize;
            let luma = pic
                .pixels()
                .iter()
                .map(|c| {
                    (0.299 * f32::from(c.r) + 0.587 * f32::from(c.g) + 0.114 * f32::from(c.b))
                        / 257.0
                })
                .collect();
            SampledLumaFrame {
                width: w,
                height: h,
                luma,
            }
        }
    }
}

fn luma_from_rgb24(rgb: &[u8], width: usize, height: usize) -> SampledLumaFrame {
    let mut luma = Vec::with_capacity(width.saturating_mul(height));
    for px in rgb.chunks_exact(3) {
        luma.push(0.299 * f32::from(px[0]) + 0.587 * f32::from(px[1]) + 0.114 * f32::from(px[2]));
    }
    SampledLumaFrame {
        width,
        height,
        luma,
    }
}

fn sample_luma_bilinear(
    luma: &[f32],
    sw: usize,
    sh: usize,
    x: usize,
    y: usize,
    dw: usize,
    dh: usize,
) -> f64 {
    if sw == 0 || sh == 0 || luma.is_empty() {
        return 0.0;
    }
    let sx = if dw <= 1 || sw <= 1 {
        0.0
    } else {
        (x as f64) * ((sw - 1) as f64) / ((dw - 1) as f64)
    };
    let sy = if dh <= 1 || sh <= 1 {
        0.0
    } else {
        (y as f64) * ((sh - 1) as f64) / ((dh - 1) as f64)
    };
    let x0 = (sx.floor() as usize).min(sw - 1);
    let y0 = (sy.floor() as usize).min(sh - 1);
    let x1 = (x0 + 1).min(sw - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let fx = sx - x0 as f64;
    let fy = sy - y0 as f64;
    let at = |px: usize, py: usize| -> f64 {
        luma.get(py * sw + px)
            .copied()
            .map(f64::from)
            .unwrap_or(0.0)
    };
    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
    let bot = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
    top * (1.0 - fy) + bot * fy
}

fn sample_frame_indices(total_frames: usize, max_samples: usize) -> Vec<usize> {
    if total_frames == 0 || max_samples == 0 {
        return Vec::new();
    }
    let count = total_frames.min(max_samples);
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let idx = if count <= 1 {
            0
        } else {
            k * (total_frames - 1) / (count - 1)
        };
        out.push(idx);
    }
    out
}

fn map_frame_index(out_idx: usize, out_total: usize, src_total: usize) -> usize {
    if out_total <= 1 || src_total <= 1 {
        0
    } else {
        (out_idx * (src_total - 1)) / (out_total - 1)
    }
}

fn accumulate_luma_frame_error(
    s_frame: &SampledLumaFrame,
    o_frame: &SampledLumaFrame,
    mse_sum: &mut f64,
    mae_sum: &mut f64,
    pixel_count: &mut usize,
) {
    if s_frame.width == 0 || s_frame.height == 0 || o_frame.width == 0 || o_frame.height == 0 {
        return;
    }
    let step_x = (o_frame.width / 64).max(1);
    let step_y = (o_frame.height / 64).max(1);
    for y in (0..o_frame.height).step_by(step_y) {
        for x in (0..o_frame.width).step_by(step_x) {
            let off = y * o_frame.width + x;
            let Some(&o_val) = o_frame.luma.get(off) else {
                continue;
            };
            let o_y = f64::from(o_val);
            let s_y = sample_luma_bilinear(
                &s_frame.luma,
                s_frame.width,
                s_frame.height,
                x,
                y,
                o_frame.width,
                o_frame.height,
            );
            let diff = (s_y - o_y).abs();
            *mse_sum += diff * diff;
            *mae_sum += diff;
            *pixel_count += 1;
        }
    }
}

/// Count MPEG-2 picture start codes (`0x00 0x00 0x01 0x00`) by streaming
/// bounded chunks with zero pixel decoding.
fn count_mpeg2_pictures_streaming(path: &Path, is_program_stream: bool) -> R<usize> {
    let mut tail = [0u8; 3];
    let mut tail_len = 0usize;
    let mut count = 0usize;
    let mut scan_chunk = |chunk: &[u8]| {
        if chunk.is_empty() {
            return;
        }
        let mut win = Vec::with_capacity(tail_len + chunk.len());
        win.extend_from_slice(&tail[..tail_len]);
        win.extend_from_slice(chunk);
        let mut i = 0usize;
        while i + 4 <= win.len() {
            if win[i] == 0x00 && win[i + 1] == 0x00 && win[i + 2] == 0x01 && win[i + 3] == 0x00 {
                count += 1;
                i += 4;
            } else {
                i += 1;
            }
        }
        tail_len = win.len().min(3);
        tail[..tail_len].copy_from_slice(&win[win.len() - tail_len..]);
    };
    if is_program_stream {
        let mut demux = crate::media_pipeline::ps::PsDemuxer::open(path)?;
        while let Some(chunk) = demux.next_chunk()? {
            if chunk.kind == crate::media_pipeline::ps::EsKind::Video {
                scan_chunk(&chunk.data);
            }
        }
    } else {
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            scan_chunk(&buf[..n]);
        }
    }
    Ok(count)
}

/// Stream an MPEG-2 elementary stream or program stream in bounded chunks,
/// decoding pictures on the fly and retaining ONLY the luma planes for
/// `target_indices` (dropping every non-sampled frame immediately).
fn sample_mpeg2_luma_streaming(
    path: &Path,
    is_program_stream: bool,
    target_indices: &[usize],
) -> R<(BTreeMap<usize, SampledLumaFrame>, usize)> {
    let wanted: BTreeSet<usize> = target_indices.iter().copied().collect();
    let Some(&max_target) = wanted.iter().next_back() else {
        return Ok((BTreeMap::new(), 0));
    };
    let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
    let mut collected: BTreeMap<usize, SampledLumaFrame> = BTreeMap::new();
    let mut frame_idx = 0usize;
    let mut done = false;

    let mut drain_decoder = |dec: &mut crate::media_pipeline::mpeg2::Mpeg2Reader| -> R<bool> {
        loop {
            let pictures = dec.next_pictures()?;
            if pictures.is_empty() {
                break;
            }
            for pic in pictures {
                if wanted.contains(&frame_idx) {
                    let luma = pic.y.into_iter().map(f32::from).collect();
                    collected.insert(
                        frame_idx,
                        SampledLumaFrame {
                            width: pic.width,
                            height: pic.height,
                            luma,
                        },
                    );
                }
                frame_idx += 1;
                if frame_idx > max_target {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    };

    if is_program_stream {
        let mut demux = crate::media_pipeline::ps::PsDemuxer::open(path)?;
        while !done {
            let Some(chunk) = demux.next_chunk()? else {
                break;
            };
            if chunk.kind == crate::media_pipeline::ps::EsKind::Video {
                decoder.push(&chunk.data);
                done = drain_decoder(&mut decoder)?;
            }
        }
    } else {
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        let mut buf = [0u8; 64 * 1024];
        while !done {
            let n = file.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            decoder.push(&buf[..n]);
            done = drain_decoder(&mut decoder)?;
        }
    }
    if !done {
        decoder.finish();
        let _ = drain_decoder(&mut decoder)?;
    }
    Ok((collected, frame_idx))
}

/// Open `PrecisionVideoReader` only when the container supports true indexed
/// streaming (MP4, MOV, MKV, AVI) so no full-video decode occurs on open.
fn open_streaming_video_reader(path: &Path) -> Option<crate::footage::PrecisionVideoReader> {
    let header = crate::footage::probe_precision_header(path).ok()?;
    if !header.supports_streaming
        || header.frame_count == 0
        || header.width == 0
        || header.height == 0
    {
        return None;
    }
    let reader = crate::footage::PrecisionVideoReader::open(path, 2).ok()?;
    reader.is_streaming().then_some(reader)
}

/// Stream a bounded MPEG-TS file in 64 KiB packet-aligned chunks to discover the
/// MPEG-2 video PID and picture count without buffering the whole file.
fn probe_ts_mpeg2_stream(path: &Path) -> Option<(usize, usize, u16, usize, u64)> {
    let mut file = fs::File::open(path).ok()?;
    let mut probe = [0u8; 192 * 6];
    let n = file.read(&mut probe).ok()?;
    let (packet_size, packet_prefix) =
        crate::media_pipeline::transport::packet_layout(&probe[..n])?;
    let mut pmt_pid: Option<u16> = None;
    let mut video_pid: Option<u16> = None;
    let mut tables: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut pes_buf: Vec<u8> = Vec::new();
    let mut tail = [0u8; 3];
    let mut tail_len = 0usize;
    let mut pictures = 0usize;
    let mut bytes_read = 0u64;

    let mut scan_video = |chunk: &[u8]| {
        if chunk.is_empty() {
            return;
        }
        let mut win = Vec::with_capacity(tail_len + chunk.len());
        win.extend_from_slice(&tail[..tail_len]);
        win.extend_from_slice(chunk);
        let mut i = 0usize;
        while i + 4 <= win.len() {
            if win[i] == 0x00 && win[i + 1] == 0x00 && win[i + 2] == 0x01 && win[i + 3] == 0x00 {
                pictures += 1;
                i += 4;
            } else {
                i += 1;
            }
        }
        tail_len = win.len().min(3);
        tail[..tail_len].copy_from_slice(&win[win.len() - tail_len..]);
    };

    let mut file = fs::File::open(path).ok()?;
    let mut raw = vec![0u8; packet_size * 340];
    let mut carry: Vec<u8> = Vec::new();
    loop {
        let got = file.read(&mut raw).ok()?;
        if got == 0 {
            break;
        }
        bytes_read += got as u64;
        carry.extend_from_slice(&raw[..got]);
        let full = (carry.len() / packet_size) * packet_size;
        for pkt in carry[..full].chunks_exact(packet_size) {
            let p = &pkt[packet_prefix..packet_prefix + 188];
            if p[0] != 0x47 || (p[1] & 0x80) != 0 {
                continue;
            }
            let pid = (u16::from(p[1] & 0x1f) << 8) | u16::from(p[2]);
            let start = (p[1] & 0x40) != 0;
            let control = (p[3] >> 4) & 3;
            if (control & 1) == 0 {
                continue;
            }
            let off = if (control & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let Some(payload) = p.get(off..) else {
                continue;
            };
            if payload.is_empty() {
                continue;
            }
            if pid == 0 && pmt_pid.is_none() {
                let sec_buf = tables.entry(pid).or_default();
                if start {
                    let ptr = usize::from(payload[0]);
                    if let Some(body) = payload.get(1 + ptr..) {
                        sec_buf.clear();
                        sec_buf.extend_from_slice(body);
                    }
                } else if !sec_buf.is_empty() {
                    sec_buf.extend_from_slice(payload);
                }
                if sec_buf.len() >= 12 && sec_buf[0] == 0 {
                    let len = (usize::from(sec_buf[1] & 15) << 8) | usize::from(sec_buf[2]);
                    if sec_buf.len() >= 3 + len && len >= 9 {
                        for entry in sec_buf[8..3 + len - 4].chunks_exact(4) {
                            let prog = u16::from_be_bytes([entry[0], entry[1]]);
                            if prog != 0 {
                                pmt_pid =
                                    Some((u16::from(entry[2] & 0x1f) << 8) | u16::from(entry[3]));
                                break;
                            }
                        }
                    }
                }
            } else if Some(pid) == pmt_pid && video_pid.is_none() {
                let sec_buf = tables.entry(pid).or_default();
                if start {
                    let ptr = usize::from(payload[0]);
                    if let Some(body) = payload.get(1 + ptr..) {
                        sec_buf.clear();
                        sec_buf.extend_from_slice(body);
                    }
                } else if !sec_buf.is_empty() {
                    sec_buf.extend_from_slice(payload);
                }
                if sec_buf.len() >= 16 && sec_buf[0] == 2 {
                    let len = (usize::from(sec_buf[1] & 15) << 8) | usize::from(sec_buf[2]);
                    if sec_buf.len() >= 3 + len && len >= 13 {
                        let end = 3 + len - 4;
                        let info_len =
                            (usize::from(sec_buf[10] & 15) << 8) | usize::from(sec_buf[11]);
                        let mut pos = 12 + info_len;
                        while pos + 5 <= end {
                            let stype = sec_buf[pos];
                            let spid = (u16::from(sec_buf[pos + 1] & 0x1f) << 8)
                                | u16::from(sec_buf[pos + 2]);
                            let dlen = (usize::from(sec_buf[pos + 3] & 0x0f) << 8)
                                | usize::from(sec_buf[pos + 4]);
                            if matches!(stype, 1 | 2) {
                                video_pid = Some(spid);
                                break;
                            }
                            pos = pos.saturating_add(5 + dlen);
                        }
                    }
                }
            } else if Some(pid) == video_pid {
                if start {
                    if !pes_buf.is_empty() {
                        if pes_buf.len() >= 9 && pes_buf[..3] == [0, 0, 1] {
                            let hdr_end = 9 + usize::from(pes_buf[8]);
                            if let Some(es) = pes_buf.get(hdr_end..) {
                                scan_video(es);
                            }
                        }
                        pes_buf.clear();
                    }
                    pes_buf.extend_from_slice(payload);
                } else if !pes_buf.is_empty() {
                    pes_buf.extend_from_slice(payload);
                }
            }
        }
        carry.drain(..full);
    }
    if !pes_buf.is_empty() && pes_buf.len() >= 9 && pes_buf[..3] == [0, 0, 1] {
        let hdr_end = 9 + usize::from(pes_buf[8]);
        if let Some(es) = pes_buf.get(hdr_end..) {
            scan_video(es);
        }
    }
    let vpid = video_pid?;
    (pictures > 0).then_some((packet_size, packet_prefix, vpid, pictures, bytes_read))
}

/// Stream an MPEG-TS MPEG-2 video PID in bounded chunks, decoding pictures on
/// the fly and retaining ONLY the luma planes for `target_indices`.
fn sample_ts_mpeg2_luma_streaming(
    path: &Path,
    packet_size: usize,
    packet_prefix: usize,
    video_pid: u16,
    target_indices: &[usize],
) -> R<(BTreeMap<usize, SampledLumaFrame>, usize, u64)> {
    let wanted: BTreeSet<usize> = target_indices.iter().copied().collect();
    let Some(&max_target) = wanted.iter().next_back() else {
        return Ok((BTreeMap::new(), 0, 0));
    };
    let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
    let mut collected: BTreeMap<usize, SampledLumaFrame> = BTreeMap::new();
    let mut frame_idx = 0usize;
    let mut done = false;
    let mut bytes_read = 0u64;

    let mut drain_decoder = |dec: &mut crate::media_pipeline::mpeg2::Mpeg2Reader| -> R<bool> {
        loop {
            let pictures = dec.next_pictures()?;
            if pictures.is_empty() {
                break;
            }
            for pic in pictures {
                if wanted.contains(&frame_idx) {
                    let luma = pic.y.into_iter().map(f32::from).collect();
                    collected.insert(
                        frame_idx,
                        SampledLumaFrame {
                            width: pic.width,
                            height: pic.height,
                            luma,
                        },
                    );
                }
                frame_idx += 1;
                if frame_idx > max_target {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    };

    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; packet_size * 340];
    let mut carry: Vec<u8> = Vec::new();
    let mut pes_buf: Vec<u8> = Vec::new();
    while !done {
        let got = file.read(&mut raw).map_err(|e| e.to_string())?;
        if got == 0 {
            break;
        }
        bytes_read += got as u64;
        carry.extend_from_slice(&raw[..got]);
        let full = (carry.len() / packet_size) * packet_size;
        for pkt in carry[..full].chunks_exact(packet_size) {
            if done {
                break;
            }
            let p = &pkt[packet_prefix..packet_prefix + 188];
            if p[0] != 0x47 || (p[1] & 0x80) != 0 {
                continue;
            }
            let pid = (u16::from(p[1] & 0x1f) << 8) | u16::from(p[2]);
            if pid != video_pid {
                continue;
            }
            let start = (p[1] & 0x40) != 0;
            let control = (p[3] >> 4) & 3;
            if (control & 1) == 0 {
                continue;
            }
            let off = if (control & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let Some(payload) = p.get(off..) else {
                continue;
            };
            if payload.is_empty() {
                continue;
            }
            if start {
                if !pes_buf.is_empty() {
                    if pes_buf.len() >= 9 && pes_buf[..3] == [0, 0, 1] {
                        let hdr_end = 9 + usize::from(pes_buf[8]);
                        if let Some(es) = pes_buf.get(hdr_end..) {
                            decoder.push(es);
                            done = drain_decoder(&mut decoder)?;
                        }
                    }
                    pes_buf.clear();
                }
                pes_buf.extend_from_slice(payload);
            } else if !pes_buf.is_empty() {
                pes_buf.extend_from_slice(payload);
            }
        }
        carry.drain(..full);
    }
    if !done && !pes_buf.is_empty() && pes_buf.len() >= 9 && pes_buf[..3] == [0, 0, 1] {
        let hdr_end = 9 + usize::from(pes_buf[8]);
        if let Some(es) = pes_buf.get(hdr_end..) {
            decoder.push(es);
            done = drain_decoder(&mut decoder)?;
        }
    }
    if !done {
        decoder.finish();
        let _ = drain_decoder(&mut decoder)?;
    }
    Ok((collected, frame_idx, bytes_read))
}

/// Strictly bounded streaming video sampler. Never materializes a full clip:
/// formats without a true indexed/chunk-streaming decoder return `None` so
/// quality is reported truthfully as unmeasured.
enum BoundedVideoSampler {
    Indexed {
        reader: crate::footage::PrecisionVideoReader,
        total_frames: usize,
    },
    Dv {
        file: fs::File,
        frame_size: usize,
        total_frames: usize,
        frames_decoded: usize,
        bytes_read: u64,
    },
    Mpeg2Stream {
        path: PathBuf,
        is_program_stream: bool,
        total_frames: usize,
    },
    TransportMpeg2Stream {
        path: PathBuf,
        packet_size: usize,
        packet_prefix: usize,
        video_pid: u16,
        total_frames: usize,
    },
}

impl BoundedVideoSampler {
    fn open(path: &Path) -> Option<Self> {
        if let Some(reader) = open_streaming_video_reader(path) {
            let total_frames = reader.header().frame_count;
            return Some(Self::Indexed {
                reader,
                total_frames,
            });
        }
        let kind = crate::media_pipeline::source::detect(path).ok()?;
        match kind {
            crate::media_pipeline::source::SourceKind::Legacy(
                crate::media_pipeline::legacy::Legacy::Dv,
            ) => {
                let (_, _, frame_size, total_frames) =
                    crate::legacy_footage::dv::probe_dv_stream(path).ok()?;
                if total_frames == 0 {
                    return None;
                }
                let file = fs::File::open(path).ok()?;
                Some(Self::Dv {
                    file,
                    frame_size,
                    total_frames,
                    frames_decoded: 0,
                    bytes_read: 80,
                })
            }
            crate::media_pipeline::source::SourceKind::Mpeg2Elementary
            | crate::media_pipeline::source::SourceKind::ProgramStream => {
                let is_program_stream = matches!(
                    kind,
                    crate::media_pipeline::source::SourceKind::ProgramStream
                );
                let total_frames = count_mpeg2_pictures_streaming(path, is_program_stream).ok()?;
                (total_frames > 0).then_some(Self::Mpeg2Stream {
                    path: path.to_path_buf(),
                    is_program_stream,
                    total_frames,
                })
            }
            crate::media_pipeline::source::SourceKind::TransportStream => {
                let (packet_size, packet_prefix, video_pid, total_frames, _) =
                    probe_ts_mpeg2_stream(path)?;
                Some(Self::TransportMpeg2Stream {
                    path: path.to_path_buf(),
                    packet_size,
                    packet_prefix,
                    video_pid,
                    total_frames,
                })
            }
            _ => None,
        }
    }

    fn total_frames(&self) -> usize {
        match self {
            Self::Indexed { total_frames, .. }
            | Self::Dv { total_frames, .. }
            | Self::Mpeg2Stream { total_frames, .. }
            | Self::TransportMpeg2Stream { total_frames, .. } => *total_frames,
        }
    }

    fn is_random_access(&self) -> bool {
        matches!(self, Self::Indexed { .. } | Self::Dv { .. })
    }

    fn load_single_luma(&mut self, index: usize) -> Option<SampledLumaFrame> {
        match self {
            Self::Indexed { reader, .. } => {
                let pf = reader.load_frame(index).ok()?;
                let luma = luma_from_precision_frame(&pf);
                drop(pf);
                reader.clear_cache();
                Some(luma)
            }
            Self::Dv {
                file,
                frame_size,
                frames_decoded,
                bytes_read,
                ..
            } => {
                let (w, h, rgb) =
                    crate::legacy_footage::dv::decode_dv_frame_at(file, *frame_size, index).ok()?;
                *frames_decoded += 1;
                *bytes_read = bytes_read.saturating_add(*frame_size as u64);
                Some(luma_from_rgb24(&rgb, w, h))
            }
            Self::Mpeg2Stream { .. } | Self::TransportMpeg2Stream { .. } => None,
        }
    }

    fn sample_sequential_luma(
        &self,
        target_indices: &[usize],
    ) -> Option<(BTreeMap<usize, SampledLumaFrame>, usize, u64)> {
        match self {
            Self::Mpeg2Stream {
                path,
                is_program_stream,
                ..
            } => {
                let (map, decoded) =
                    sample_mpeg2_luma_streaming(path, *is_program_stream, target_indices).ok()?;
                let file_len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                Some((map, decoded, file_len))
            }
            Self::TransportMpeg2Stream {
                path,
                packet_size,
                packet_prefix,
                video_pid,
                ..
            } => sample_ts_mpeg2_luma_streaming(
                path,
                *packet_size,
                *packet_prefix,
                *video_pid,
                target_indices,
            )
            .ok(),
            Self::Indexed { .. } | Self::Dv { .. } => None,
        }
    }

    fn random_access_metrics(&self) -> (usize, u64) {
        match self {
            Self::Indexed { reader, .. } => (reader.frames_decoded(), reader.bytes_read()),
            Self::Dv {
                frames_decoded,
                bytes_read,
                ..
            } => (*frames_decoded, *bytes_read),
            Self::Mpeg2Stream { .. } | Self::TransportMpeg2Stream { .. } => (0, 0),
        }
    }
}

/// Extract at most `max_samples` mono samples from an audio file using ONLY
/// bounded incremental decoders (WAV, FLAC, AIFF, Ogg Vorbis/Opus/FLAC, M4A/MP4,
/// AC-3, ADTS). Never materializes a full clip; returns `None` when no bounded
/// decoder is available.
fn read_bounded_mono_audio(path: &Path, max_samples: usize) -> Option<(Vec<f32>, u64)> {
    let (audio, bytes_read) = crate::footage::read_bounded_audio_prefix(path, max_samples)
        .ok()
        .flatten()?;
    let ch = audio.channels.max(1);
    let frame_count = (audio.samples.len() / ch).min(max_samples);
    if frame_count == 0 {
        return None;
    }
    let mut mono = Vec::with_capacity(frame_count);
    if ch > 1 {
        for frame in audio.samples.chunks_exact(ch).take(frame_count) {
            mono.push(frame.iter().copied().sum::<f32>() / ch as f32);
        }
    } else {
        mono.extend_from_slice(&audio.samples[..frame_count]);
    }
    Some((mono, bytes_read))
}

fn measure_audio_quality_with_stats(
    source: &Path,
    output: &Path,
) -> (QualityMeasurement, AudioQualitySampleStats) {
    let mut stats = AudioQualitySampleStats {
        source_file_bytes: fs::metadata(source).map(|m| m.len()).unwrap_or(0),
        output_file_bytes: fs::metadata(output).map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };

    let Some((src_mono, src_bytes)) = read_bounded_mono_audio(source, QUALITY_AUDIO_SAMPLES) else {
        return (
            QualityMeasurement {
                measured: false,
                method: "audio_decode_unavailable",
                reason: Some(
                    "bounded incremental audio decoding unavailable for fidelity comparison",
                ),
                psnr_db: None,
                luma_mae: None,
                audio_snr_db: None,
                frames_compared: 0,
                samples_compared: 0,
                quality_delta: None,
            },
            stats,
        );
    };
    stats.source_streaming = true;
    stats.source_bytes_read = src_bytes;
    stats.source_samples_retained = src_mono.len();

    let Some((out_mono, out_bytes)) = read_bounded_mono_audio(output, QUALITY_AUDIO_SAMPLES) else {
        return (
            QualityMeasurement {
                measured: false,
                method: "audio_decode_unavailable",
                reason: Some(
                    "bounded incremental audio decoding unavailable for fidelity comparison",
                ),
                psnr_db: None,
                luma_mae: None,
                audio_snr_db: None,
                frames_compared: 0,
                samples_compared: 0,
                quality_delta: None,
            },
            stats,
        );
    };
    stats.output_streaming = true;
    stats.output_bytes_read = out_bytes;
    stats.output_samples_retained = out_mono.len();

    let n = src_mono.len().min(out_mono.len());
    if n == 0 {
        return (
            QualityMeasurement {
                measured: false,
                method: "audio_decode_unavailable",
                reason: Some(
                    "bounded incremental audio decoding unavailable for fidelity comparison",
                ),
                psnr_db: None,
                luma_mae: None,
                audio_snr_db: None,
                frames_compared: 0,
                samples_compared: 0,
                quality_delta: None,
            },
            stats,
        );
    }
    let mut sig_energy = 0.0f64;
    let mut err_energy = 0.0f64;
    for i in 0..n {
        let s = f64::from(src_mono[i]);
        let o = f64::from(out_mono[i]);
        sig_energy += s * s;
        let d = s - o;
        err_energy += d * d;
    }
    let snr_db = if err_energy <= 1e-12 {
        96.0
    } else {
        (10.0 * (sig_energy.max(1e-12) / err_energy).log10()).clamp(0.0, 96.0)
    };
    let delta = ((snr_db - 30.0) / 40.0).clamp(-1.0, 2.0);
    (
        QualityMeasurement {
            measured: true,
            method: "decoded_audio_snr",
            reason: None,
            psnr_db: None,
            luma_mae: None,
            audio_snr_db: Some((snr_db * 100.0).round() / 100.0),
            frames_compared: 0,
            samples_compared: n,
            quality_delta: Some((delta * 1000.0).round() / 1000.0),
        },
        stats,
    )
}

fn finalize_video_quality(
    mse_sum: f64,
    mae_sum: f64,
    pixel_count: usize,
    frames_compared: usize,
    verified: &VerifiedArtifact,
) -> QualityMeasurement {
    if pixel_count == 0 || frames_compared == 0 {
        return QualityMeasurement {
            measured: false,
            method: "video_decode_unavailable",
            reason: Some("bounded streaming video decoding unavailable for fidelity comparison"),
            psnr_db: None,
            luma_mae: None,
            audio_snr_db: None,
            frames_compared: 0,
            samples_compared: 0,
            quality_delta: None,
        };
    }
    let mse = mse_sum / pixel_count as f64;
    let mae = mae_sum / pixel_count as f64;
    let psnr_db = if mse <= 1e-9 {
        99.0
    } else {
        (10.0 * (255.0 * 255.0 / mse).log10()).clamp(0.0, 99.0)
    };
    let mut delta = ((psnr_db - 28.0) / 14.0).clamp(-1.0, 2.0);
    if verified.max_av_drift_ms.is_some_and(|d| d.abs() > 80) {
        delta -= 0.25;
    }
    QualityMeasurement {
        measured: true,
        method: "decoded_luma_psnr",
        reason: None,
        psnr_db: Some((psnr_db * 100.0).round() / 100.0),
        luma_mae: Some((mae * 100.0).round() / 100.0),
        audio_snr_db: None,
        frames_compared,
        samples_compared: 0,
        quality_delta: Some((delta * 1000.0).round() / 1000.0),
    }
}

/// Sample and compare at most `QUALITY_SAMPLE_FRAMES` luma frames between
/// `source` and `output` using strictly bounded streaming decoders only.
/// Never materializes a full clip via `read_picture_only` or `footage::read`;
/// when either side lacks a bounded streaming decoder, reports `measured: false`
/// truthfully with zero retained frames.
fn measure_video_quality_with_stats(
    source: &Path,
    output: &Path,
    verified: &VerifiedArtifact,
) -> (QualityMeasurement, VideoQualitySampleStats) {
    let mut stats = VideoQualitySampleStats {
        source_file_bytes: fs::metadata(source).map(|m| m.len()).unwrap_or(0),
        output_file_bytes: fs::metadata(output).map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };
    let mut mse_sum = 0.0f64;
    let mut mae_sum = 0.0f64;
    let mut pixel_count = 0usize;
    let mut compared = 0usize;

    let Some(mut out_sampler) = BoundedVideoSampler::open(output) else {
        return (finalize_video_quality(0.0, 0.0, 0, 0, verified), stats);
    };
    stats.output_streaming = true;
    let out_total = out_sampler.total_frames();
    stats.output_total_frames = out_total;

    let Some(mut src_sampler) = BoundedVideoSampler::open(source) else {
        return (finalize_video_quality(0.0, 0.0, 0, 0, verified), stats);
    };
    stats.source_streaming = true;
    let src_total = src_sampler.total_frames();
    stats.source_total_frames = src_total;

    let out_indices = sample_frame_indices(out_total, QUALITY_SAMPLE_FRAMES);
    let pairs: Vec<(usize, usize)> = out_indices
        .iter()
        .map(|&o_idx| (o_idx, map_frame_index(o_idx, out_total, src_total)))
        .collect();

    match (
        src_sampler.is_random_access(),
        out_sampler.is_random_access(),
    ) {
        // 1. Both random-access (MP4/MOV/MKV/AVI/DV): decode strictly ONE pair at a time.
        (true, true) => {
            for (o_idx, s_idx) in pairs {
                let Some(s_luma) = src_sampler.load_single_luma(s_idx) else {
                    continue;
                };
                let Some(o_luma) = out_sampler.load_single_luma(o_idx) else {
                    continue;
                };
                stats.max_retained_frames = stats.max_retained_frames.max(2);
                accumulate_luma_frame_error(
                    &s_luma,
                    &o_luma,
                    &mut mse_sum,
                    &mut mae_sum,
                    &mut pixel_count,
                );
                compared += 1;
            }
            let (s_dec, s_bytes) = src_sampler.random_access_metrics();
            let (o_dec, o_bytes) = out_sampler.random_access_metrics();
            stats.source_frames_decoded = s_dec;
            stats.source_bytes_read = s_bytes;
            stats.output_frames_decoded = o_dec;
            stats.output_bytes_read = o_bytes;
        }
        // 2. Sequential streaming source (MPEG-2 ES/PS/TS) -> random-access output:
        //    retain ONLY <= QUALITY_SAMPLE_FRAMES source luma planes + 1 output frame.
        (false, true) => {
            let src_targets: Vec<usize> = pairs.iter().map(|&(_, s)| s).collect();
            if let Some((src_samples, src_decoded, src_bytes)) =
                src_sampler.sample_sequential_luma(&src_targets)
            {
                stats.source_frames_decoded = src_decoded;
                stats.source_bytes_read = src_bytes;
                let retained_src = src_samples.len();
                for (o_idx, s_idx) in pairs {
                    let Some(s_luma) = src_samples.get(&s_idx) else {
                        continue;
                    };
                    let Some(o_luma) = out_sampler.load_single_luma(o_idx) else {
                        continue;
                    };
                    stats.max_retained_frames = stats.max_retained_frames.max(retained_src + 1);
                    accumulate_luma_frame_error(
                        s_luma,
                        &o_luma,
                        &mut mse_sum,
                        &mut mae_sum,
                        &mut pixel_count,
                    );
                    compared += 1;
                }
                let (o_dec, o_bytes) = out_sampler.random_access_metrics();
                stats.output_frames_decoded = o_dec;
                stats.output_bytes_read = o_bytes;
            }
        }
        // 3. Random-access source -> sequential streaming output:
        //    retain ONLY <= QUALITY_SAMPLE_FRAMES output luma planes + 1 source frame.
        (true, false) => {
            if let Some((out_samples, out_decoded, out_bytes)) =
                out_sampler.sample_sequential_luma(&out_indices)
            {
                stats.output_frames_decoded = out_decoded;
                stats.output_bytes_read = out_bytes;
                let retained_out = out_samples.len();
                for (o_idx, s_idx) in pairs {
                    let Some(o_luma) = out_samples.get(&o_idx) else {
                        continue;
                    };
                    let Some(s_luma) = src_sampler.load_single_luma(s_idx) else {
                        continue;
                    };
                    stats.max_retained_frames = stats.max_retained_frames.max(retained_out + 1);
                    accumulate_luma_frame_error(
                        &s_luma,
                        o_luma,
                        &mut mse_sum,
                        &mut mae_sum,
                        &mut pixel_count,
                    );
                    compared += 1;
                }
                let (s_dec, s_bytes) = src_sampler.random_access_metrics();
                stats.source_frames_decoded = s_dec;
                stats.source_bytes_read = s_bytes;
            }
        }
        // 4. Both sequential streaming (e.g. MPEG-2 -> MPEG-2):
        //    stream each side separately retaining <= QUALITY_SAMPLE_FRAMES luma planes each.
        (false, false) => {
            let src_targets: Vec<usize> = pairs.iter().map(|&(_, s)| s).collect();
            if let (
                Some((src_samples, src_decoded, src_bytes)),
                Some((out_samples, out_decoded, out_bytes)),
            ) = (
                src_sampler.sample_sequential_luma(&src_targets),
                out_sampler.sample_sequential_luma(&out_indices),
            ) {
                stats.source_frames_decoded = src_decoded;
                stats.source_bytes_read = src_bytes;
                stats.output_frames_decoded = out_decoded;
                stats.output_bytes_read = out_bytes;
                stats.max_retained_frames = src_samples.len() + out_samples.len();
                for (o_idx, s_idx) in pairs {
                    let (Some(s_luma), Some(o_luma)) =
                        (src_samples.get(&s_idx), out_samples.get(&o_idx))
                    else {
                        continue;
                    };
                    accumulate_luma_frame_error(
                        s_luma,
                        o_luma,
                        &mut mse_sum,
                        &mut mae_sum,
                        &mut pixel_count,
                    );
                    compared += 1;
                }
            }
        }
    }

    (
        finalize_video_quality(mse_sum, mae_sum, pixel_count, compared, verified),
        stats,
    )
}

/// Measure real post-encode visual (PSNR/MAE) or audio (SNR) fidelity from the
/// written artifact against the source file using bounded streaming decoders only.
fn measure_artifact_quality(
    source: &Path,
    output: &Path,
    plan: &Plan,
    verified: &VerifiedArtifact,
) -> QualityMeasurement {
    if plan.output_format.is_audio_only() {
        return measure_audio_quality_with_stats(source, output).0;
    }

    // Video artifact quality measurement: stream/sample at most 6 luma frames
    // without decoding or retaining full videos in memory.
    measure_video_quality_with_stats(source, output, verified).0
}

#[allow(clippy::too_many_arguments)]
fn build_convert_request(
    source: &Path,
    output: &Path,
    obs: &Observation,
    plan: &Plan,
    default_bitrate_kbps: u32,
    audio_sync_reference: Option<&Path>,
    force_software: bool,
    safe_repair: bool,
) -> file_convert::ConvertRequest {
    let mut req = file_convert::ConvertRequest::new(source.to_path_buf(), output.to_path_buf());
    req.height = plan.target.height();
    req.allow_downscale = false;
    req.lossless = false;
    req.detail = !safe_repair && plan.tier == Tier::Archival && !plan.output_format.is_audio_only();
    req.quality = match plan.tier {
        Tier::Faithful => Quality::default(),
        Tier::Archival => {
            let mut q = Quality::default();
            q.rate_id = 1; // High bitrate step
            if !safe_repair {
                q.texture_id = 1; // Balanced cleanup
            }
            q
        }
    };
    req.bit_depth = if plan.tier == Tier::Archival { 24 } else { 16 };
    req.audio_restore = if safe_repair {
        file_convert::AudioRestorePreset::Off
    } else if plan.tier == Tier::Archival {
        match plan.source_class {
            SourceClass::Tape => file_convert::AudioRestorePreset::VinylTape,
            SourceClass::Broadcast => file_convert::AudioRestorePreset::Broadcast,
            _ => file_convert::AudioRestorePreset::Off,
        }
    } else {
        file_convert::AudioRestorePreset::Off
    };
    req.loudness_lufs =
        if !safe_repair && plan.tier == Tier::Archival && plan.output_format.is_audio_only() {
            Some(-16.0)
        } else {
            None
        };
    req.tags = file_convert::AudioTags {
        title: plan.label.clone(),
        ..Default::default()
    };
    if safe_repair {
        req.upscale_mode = Some("fast".to_owned());
    }

    if !plan.output_format.is_audio_only() {
        let effective_codec = plan.video_codec.clone();
        let target_kbps = plan.target_bitrate_kbps.unwrap_or_else(|| {
            default_bitrate_kbps
                .min(plan.max_bitrate_kbps.unwrap_or(u32::MAX))
                .max(1)
        });
        let passes = if plan.rate_control == "vbr_2pass" {
            2
        } else {
            1
        };
        req.export = file_convert::VideoExportSettings {
            chapters: Some((plan.chaptering, plan.chapter_interval_minutes)),
            video_codec: Some(effective_codec.clone()),
            rate_control: Some(plan.rate_control.clone()),
            target_bitrate_kbps: Some(target_kbps),
            max_bitrate_kbps: plan.max_bitrate_kbps,
            passes: Some(passes),
            crf: plan.crf_tenths.map(|t| f32::from(t) / 10.0),
            cqp: plan.cqp,
            frame_rate: plan
                .constant_frame_rate
                .then(|| plan.frame_rate.or_else(|| obs.fps()))
                .flatten(),
            constant_frame_rate: plan.constant_frame_rate,
            hardware_encoder: Some(!force_software && plan.encoder == EncoderProfile::Hardware),
            keyframe_interval: if effective_codec == "h264_intra" {
                Some(1)
            } else {
                None
            },
            audio_resync_ms: plan.audio_resync_ms,
            audio_speed_ratio: plan
                .audio_speed_ratio_ppm
                .map(|p| f64::from(p) / 1_000_000.0),
            audio_sync_reference: audio_sync_reference.map(Path::to_path_buf),
        };
    }
    req
}

#[derive(Clone, Debug)]
struct RepairRecord {
    pass: u32,
    defect: &'static str,
    diagnosis: String,
    action: String,
    relocated_artifact: Option<String>,
}

impl RepairRecord {
    fn to_value(&self) -> Value {
        json!({
            "pass": self.pass,
            "defect": self.defect,
            "diagnosis": self.diagnosis,
            "action": self.action,
            "relocated_artifact": self.relocated_artifact,
        })
    }
}

struct OutputStage(PathBuf);

impl OutputStage {
    fn new(parent: &Path) -> R<Self> {
        let nonce = getrandom::u64().map_err(|e| format!("Cannot reserve an output name: {e}"))?;
        let path = parent.join(format!(".media-{nonce:016x}"));
        fs::create_dir(&path).map_err(|e| format!("Cannot stage media output: {e}"))?;
        Ok(Self(path))
    }

    fn publish(&self, path: &Path, destination: &Path) -> R<()> {
        match disc_os_ffi::fs::atomic_move_no_replace(path, destination) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                fs::hard_link(path, destination)
                    .map_err(|e| format!("Cannot publish media: {e}"))?;
                let _ = fs::remove_file(path);
                Ok(())
            }
            Err(e) => Err(format!("Cannot publish {}: {e}", destination.display())),
        }
    }
}

impl Drop for OutputStage {
    fn drop(&mut self) {
        if fs::remove_dir(&self.0).is_err() {
            let _ = relocate_to_review(&self.0, &queue::home(), "failed-outputs");
        }
    }
}

/// Execute the deterministic conversion/mastering pipeline with live multicore
/// topology, measured source FPS, Premiere-compatible export settings,
/// independent output verification, real measured quality metrics, and a
/// multi-stage R18 semantic repair loop (with R2 review-folder relocation).
fn run_execution_pipeline(
    source: &Path,
    obs: &Observation,
    plan: &Plan,
    destination: &Path,
    explicit_output: Option<&Path>,
    audio_sync_reference: Option<&Path>,
    compute: &ComputeAssessment,
) -> R<(Value, QualityMeasurement)> {
    if let Some(out) = explicit_output {
        if paths_refer_to_same_file(source, out) {
            return Err("Output path must not overwrite the source file".into());
        }
    }
    fs::create_dir_all(destination).map_err(|e| {
        format!(
            "Cannot create destination folder {}: {e}",
            destination.display()
        )
    })?;
    let final_path = explicit_output
        .map(PathBuf::from)
        .unwrap_or_else(|| destination.join(plan.output_filename()));
    if paths_refer_to_same_file(source, &final_path) {
        return Err("Output path must not overwrite the source file".into());
    }
    if final_path.symlink_metadata().is_ok() {
        return Err(format!("Output already exists: {}", final_path.display()));
    }
    // Every retry owns its scratch files. Only a fully verified result may
    // acquire the requested name, even if another writer races publication.
    let parent = final_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("Cannot create output directory: {e}"))?;
    let stage = OutputStage::new(parent)?;
    let output_path = stage.0.join(format!("media.{}", plan.output_format.name()));

    let started = Instant::now();
    let topology = crate::media_pipeline::active_topology(plan.encoder == EncoderProfile::Hardware);
    let platform = hw_encoder_tuning::EncoderPlatform::host();
    let pic_w = obs.width().unwrap_or(1920).max(16);
    let pic_h = if plan.target.height() > 0 {
        plan.target.height()
    } else {
        obs.height().unwrap_or(1080).max(16)
    };
    let (fps_num, fps_den) = plan.frame_rate.or_else(|| obs.fps()).unwrap_or((30, 1));
    let enc_plan = hw_encoder_tuning::plan(hw_encoder_tuning::PlanRequest {
        platform,
        format: hw_encoder_tuning::PictureFormat::from_rational(pic_w, pic_h, fps_num, fps_den),
        step: if plan.tier == Tier::Archival {
            hw_encoder_tuning::RateStep::High
        } else {
            hw_encoder_tuning::RateStep::Standard
        },
        hardware_preferred: plan.encoder == EncoderProfile::Hardware,
        software_bitrate_kbps: Quality::default().kbps(pic_h, false),
        capabilities: &hw_encoder_tuning::HardwareCapabilities::for_platform(platform),
    });

    let mut active_plan = plan.clone();
    let mut force_software = false;
    let mut safe_repair = false;
    let mut repair_history: Vec<RepairRecord> = Vec::new();
    let max_attempts: u32 = 3;
    let mut attempt: u32 = 0;

    let (mut exec_receipt, mut verified) = loop {
        attempt += 1;
        let req = build_convert_request(
            source,
            &output_path,
            obs,
            &active_plan,
            enc_plan.reservation_bitrate_kbps(),
            audio_sync_reference,
            force_software,
            safe_repair,
        );
        let outcome = file_convert::convert_file_with_receipt(&req, |_| Ok(())).and_then(|rcpt| {
            verify_output_artifact(&output_path, obs, &active_plan).map(|v| (rcpt, v))
        });

        match outcome {
            Ok((rcpt, v)) => break (rcpt, v),
            Err(err) => {
                // Respect explicit unavailable HEVC/AV1 hardware refusal: never silently
                // claim HEVC/AV1 succeeded by encoding H.264 behind the user's back (R5).
                if matches!(active_plan.video_codec.as_str(), "hevc" | "av1") {
                    let _ = relocate_to_review(&output_path, &queue::home(), "failed-outputs");
                    return Err(err);
                }
                if attempt >= max_attempts {
                    let _ = relocate_to_review(&output_path, &queue::home(), "failed-outputs");
                    return Err(format!(
                        "Execution failed after {attempt} attempt(s): {err}"
                    ));
                }
                // R2: relocate partial/failed artifact to review folder instead of deleting.
                let relocated = relocate_to_review(&output_path, &queue::home(), "failed-outputs")
                    .ok()
                    .flatten()
                    .map(|p| p.display().to_string());

                let (defect, action) = if err.starts_with("all_intra_missing:") {
                    force_software = true;
                    active_plan.encoder = EncoderProfile::Software;
                    active_plan.video_codec = "h264_intra".to_owned();
                    (
                        "all_intra_missing",
                        "Switched to deterministic multicore CPU all-intra encoder (keyframe_interval=1)".to_owned(),
                    )
                } else if err.starts_with("vfr_drift:") {
                    force_software = true;
                    active_plan.encoder = EncoderProfile::Software;
                    active_plan.constant_frame_rate = true;
                    (
                        "vfr_drift",
                        "Re-encoded with deterministic software CFR cadence resampler".to_owned(),
                    )
                } else if !force_software && active_plan.encoder == EncoderProfile::Hardware {
                    force_software = true;
                    active_plan.encoder = EncoderProfile::Software;
                    (
                        "hardware_fallback",
                        "Fell back to deterministic multicore CPU encoder while preserving export settings".to_owned(),
                    )
                } else {
                    force_software = true;
                    safe_repair = true;
                    active_plan.encoder = EncoderProfile::Software;
                    (
                        "geometry_or_encode_repair",
                        "Ran deterministic source-preserving multicore CPU repair pass".to_owned(),
                    )
                };

                repair_history.push(RepairRecord {
                    pass: attempt,
                    defect,
                    diagnosis: err,
                    action,
                    relocated_artifact: relocated,
                });
            }
        }
    };

    // Post-verification A/V sync semantic repair stage: if an MP4/MOV output
    // exhibits unrequested A/V sync drift > 80 ms, apply lossless Premiere-style
    // audio resync and re-verify before accepting.
    if matches!(
        active_plan.output_format,
        OutputFormat::Mp4 | OutputFormat::Mov
    ) && active_plan.audio_resync_ms.is_none()
        && active_plan.audio_speed_ratio_ppm.is_none()
        && audio_sync_reference.is_none()
    {
        if let Some(drift_ms) = verified.max_av_drift_ms {
            if drift_ms.abs() > 80 {
                let resync_opts = crate::media_pipeline::audio_sync::ResyncOptions {
                    offset_ms: -drift_ms,
                    video_speed_ratio: 1.0,
                    audio_track: None,
                };
                let rep = crate::media_pipeline::audio_sync::resync_mp4_audio(
                    &output_path,
                    &output_path,
                    &resync_opts,
                    |_| Ok(()),
                )?;
                verified = verify_output_artifact(&output_path, obs, &active_plan)?;
                if verified
                    .max_av_drift_ms
                    .is_none_or(|d| d.unsigned_abs() > 80)
                {
                    return Err("A/V sync repair did not restore the requested timing".into());
                }
                exec_receipt.audio_resync_applied = true;
                exec_receipt.audio_resync_offset_ms = rep.offset_ms;
                repair_history.push(RepairRecord {
                    pass: (repair_history.len() as u32) + 1,
                    defect: "av_sync_drift",
                    diagnosis: format!(
                        "Measured A/V drift of {drift_ms} ms exceeded 80 ms tolerance"
                    ),
                    action: format!("Applied lossless audio resync ({} ms)", rep.offset_ms),
                    relocated_artifact: None,
                });
            }
        }
    }

    let quality = measure_artifact_quality(source, &output_path, &active_plan, &verified);
    let repair_passes = repair_history.len() as u32;
    let repairs_applied: Vec<String> = repair_history
        .iter()
        .map(|r| format!("{}: {} ({})", r.defect, r.action, r.diagnosis))
        .collect();
    let elapsed_ms = started.elapsed().as_millis() as u64;

    let report_json = json!({
        "output_path": final_path.display().to_string(),
        "output_format": active_plan.output_format.name(),
        "bytes": verified.bytes,
        "sha256": verified.sha256,
        "summary": exec_receipt.summary,
        "verified": true,
        "verified_container": verified.container,
        "verified_video": verified.video_codec.map(|codec| json!({
            "codec": codec,
            "width": verified.video_width,
            "height": verified.video_height,
            "frames": verified.video_frames,
            "keyframes": verified.video_keyframes,
            "all_intra": verified.all_intra_verified,
            "measured_bitrate_kbps": verified.measured_video_bitrate_kbps,
            "measured_fps": verified.measured_fps,
            "constant_frame_rate": verified.constant_frame_rate_verified,
        })),
        "verified_audio": verified.audio_codec.map(|codec| json!({
            "codec": codec,
            "sample_rate": verified.audio_sample_rate,
            "channels": verified.audio_channels,
            "max_av_drift_ms": verified.max_av_drift_ms,
        })),
        "export": {
            "video_codec": exec_receipt.video_codec,
            "rate_control": exec_receipt.rate_control,
            "passes_executed": exec_receipt.passes_executed,
            "target_bitrate_kbps": exec_receipt.target_bitrate_kbps,
            "max_bitrate_kbps": exec_receipt.max_bitrate_kbps,
            "crf": exec_receipt.crf,
            "cqp": exec_receipt.cqp,
            "constant_frame_rate": exec_receipt.constant_frame_rate,
            "frame_rate": if exec_receipt.frame_rate_num > 0 {
                Some(format_frame_rate((exec_receipt.frame_rate_num, exec_receipt.frame_rate_den.max(1))))
            } else {
                None
            },
            "all_intra": exec_receipt.all_intra,
            "frames_encoded": exec_receipt.frames_encoded,
            "encoder_backend": exec_receipt.encoder_backend,
            "audio_resync_applied": exec_receipt.audio_resync_applied,
            "audio_resync_offset_ms": exec_receipt.audio_resync_offset_ms,
            "audio_speed_ratio": exec_receipt.audio_speed_ratio,
        },
        "quality_measured": quality.measured,
        "measured_quality_delta": quality.quality_delta,
        "quality_metrics": quality.to_value(),
        "repair_passes": repair_passes,
        "repairs_applied": repairs_applied,
        "repair_history": repair_history.iter().map(RepairRecord::to_value).collect::<Vec<_>>(),
        "elapsed_ms": elapsed_ms,
        "compute": {
            "cpu_cores": topology.cpu_cores,
            "workers_used": exec_receipt.workers_used,
            "worker_budget": topology.default_workers,
            "memory_policy": compute.memory_policy,
            "resident_ceiling_bytes": topology.memory.resident_ceiling_bytes,
            "unified_memory": topology.memory.unified_memory,
            "accelerator_selected": compute.accelerator_selected,
            "hardware_encoder_requested": exec_receipt.hardware_encoder_requested,
            "hardware_encoder_available": compute.hardware_encoder_available,
            "hardware_encoder_used": exec_receipt.hardware_encoder_used,
            "encoder_platform": compute.encoder_platform,
            "encoder_backend": exec_receipt.encoder_backend,
            "planned_fps": format_frame_rate((fps_num, fps_den)),
            "planned_target_bitrate_kbps": enc_plan.reservation_bitrate_kbps(),
            "target_bitrate_kbps": exec_receipt.target_bitrate_kbps,
            "fallback_to_cpu": exec_receipt.fallback_to_cpu || (plan.encoder == EncoderProfile::Hardware && !exec_receipt.hardware_encoder_used),
            "fallback_reason": exec_receipt.fallback_reason.or_else(|| compute.fallback_reason.clone()),
        },
    });
    stage.publish(&output_path, &final_path)?;
    Ok((report_json, quality))
}

fn writer(path: &Path) -> R<fs::File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let lock = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_extension("lock"))
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(std::fs::TryLockError::WouldBlock) if start.elapsed() < Duration::from_secs(5) => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("Cannot lock autopilot history: {e}")),
        }
    }
}

fn undo() -> R<Value> {
    let mut engine = engine();
    let undone = engine.undo()?;
    let kept = decision_path(&undone.subject);
    let mut doc_relocated_to: Option<PathBuf> = None;
    let update = match undone.previous_document {
        Some(document) => write_json(&kept, &document),
        None => match relocate_to_review(&kept, &queue::home(), "decisions") {
            Ok(relocated) => {
                doc_relocated_to = relocated;
                Ok(())
            }
            Err(e) => Err(e),
        },
    };
    Ok(json!({
        "action": "undo",
        "undone": undone.subject,
        "receipt": undone.receipt.line(),
        "removed": undone.removed,
        "relocated_to": undone.relocated_to,
        "document_relocated_to": doc_relocated_to,
        "review_policy": "relocated_to_review",
        "restored": undone.restored.as_ref().map(|p| p.to_value()),
        "document_error": update.err(),
        "folder_error": undone.folder_error,
    }))
}

fn list_pending_proposal_files() -> Vec<(PathBuf, Value)> {
    let dir = proposals_dir();
    let mut entries: Vec<(PathBuf, Value)> = match fs::read_dir(&dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .filter_map(|p| {
                let text = fs::read_to_string(&p).ok()?;
                let val: Value = serde_json::from_str(&text).ok()?;
                Some((p, val))
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

fn status(consult: bool) -> R<Value> {
    let engine = engine();
    let home = queue::home();
    let peer_ready = consult
        && peer(&home)
            .is_ok_and(|(registry, transport)| AiRouter::new(&registry, &transport).is_ready());
    let filed = engine.filed()?;
    let mut seen = BTreeSet::new();
    let mut plans = Vec::new();
    let mut executed = Vec::new();
    for entry in filed.iter().rev() {
        if seen.insert(&entry.subject) {
            plans.push(json!({"subject": entry.subject, "plan": entry.plan.to_value()}));
            let doc_path = decision_path(&entry.subject);
            if let Ok(raw) = fs::read_to_string(&doc_path) {
                if let Ok(doc) = serde_json::from_str::<Value>(&raw) {
                    if let Some(exec) = doc.get("execution").filter(|v| v.is_object()) {
                        executed.push(json!({
                            "subject": entry.subject,
                            "output_path": exec["output_path"],
                            "bytes": exec["bytes"],
                            "sha256": exec["sha256"],
                            "verified": exec["verified"],
                        }));
                    }
                }
            }
        }
    }
    let pending: Vec<Value> = list_pending_proposal_files()
        .into_iter()
        .map(|(path, doc)| {
            json!({
                "proposal_id": doc["proposal_id"],
                "subject": doc["subject"],
                "source": doc["source"],
                "plan": doc["plan"],
                "changes": doc["changes"],
                "proposal_document": path.display().to_string(),
            })
        })
        .collect();
    let compute = ComputeAssessment::measure();
    let history_report = load_history().inspect();
    Ok(json!({
        "action": "status",
        "library_root": engine.library_root(),
        "journal": home.join(JOURNAL),
        "store": store(),
        "peer_access": consult,
        "peer_ready": peer_ready,
        "filed": filed.len(),
        "plans_in_force": plans,
        "pending_proposals": pending,
        "executed_artifacts": executed,
        "learned_records": history_report.record_count,
        "learned_classes": history_report.class_count,
        "compute": compute.to_value(),
    }))
}

fn store() -> PathBuf {
    queue::home().join("autopilot")
}

fn proposals_dir() -> PathBuf {
    store().join("proposals")
}

fn history_path() -> PathBuf {
    store().join("recipe-history.json")
}

fn proposal_path(id: &str) -> PathBuf {
    proposals_dir().join(format!("{id}.json"))
}

fn decision_path_in(base: &Path, subject: &str) -> PathBuf {
    let key = safe_path_component(subject, 5);
    // The learning database shares this directory. A media title must never
    // be able to replace it, including on a case-insensitive volume.
    if windows_case_eq(&key, "recipe-history") {
        return base.join("decisions").join(format!("{key}.json"));
    }
    base.join(format!("{key}.json"))
}

fn decision_path(subject: &str) -> PathBuf {
    decision_path_in(&store(), subject)
}

fn write_json(path: &Path, value: &Value) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    queue::save(path, &format!("{text}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{
        Auth, Capability, Endpoint, Provider, ProviderKind, Registry, Request, Transport,
    };
    use std::sync::{Arc, Mutex};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("autopilot-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn media(
        container: file_intake::Container,
        codec: file_intake::VideoCodec,
        width: u32,
        height: u32,
        interlaced: Option<bool>,
        duration_ms: Option<u64>,
        size_bytes: u64,
    ) -> file_intake::MediaInfo {
        file_intake::MediaInfo {
            container,
            video: Some(file_intake::VideoTrack {
                codec,
                width,
                height,
                fps: Some((25, 1)),
                interlaced,
            }),
            audio: Some(file_intake::AudioTrack {
                codec: file_intake::AudioCodec::Mp2,
                sample_rate: Some(48_000),
                channels: Some(2),
            }),
            duration_ms,
            size_bytes,
        }
    }

    fn audio_only_obs(label: &str) -> Observation {
        Observation::measured(
            label,
            Origin::File,
            file_intake::MediaInfo {
                container: file_intake::Container::Wave,
                video: None,
                audio: Some(file_intake::AudioTrack {
                    codec: file_intake::AudioCodec::Pcm,
                    sample_rate: Some(48_000),
                    channels: Some(2),
                }),
                duration_ms: Some(120_000),
                size_bytes: 23_040_044,
            },
        )
    }

    fn tape() -> Observation {
        Observation::measured(
            "Christmas Morning",
            Origin::File,
            media(
                file_intake::Container::Avi,
                file_intake::VideoCodec::Dv,
                720,
                480,
                Some(true),
                Some(3_600_000),
                6_000_000_000,
            ),
        )
    }

    fn master() -> Observation {
        Observation::measured(
            "Field Notes",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                1920,
                1080,
                Some(false),
                Some(5_000_000),
                5_000_000_000,
            ),
        )
    }

    struct Peer {
        body: String,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Peer {
        fn new(body: &str) -> (Self, Arc<Mutex<Vec<String>>>) {
            let seen = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    body: body.to_owned(),
                    seen: seen.clone(),
                },
                seen,
            )
        }
    }

    impl Transport for Peer {
        fn send(&self, _provider: &Provider, request: &Request) -> R<Vec<u8>> {
            self.seen
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request.body).into_owned());
            Ok(self.body.clone().into_bytes())
        }
    }

    fn registry() -> Registry {
        Registry {
            enabled: true,
            providers: vec![Provider {
                id: "peer".to_owned(),
                kind: ProviderKind::Chat,
                endpoint: Endpoint::Http {
                    url: "http://127.0.0.1:9/peer".to_owned(),
                    path: "/v1/chat/completions".to_owned(),
                },
                auth: Auth::None,
                model: None,
                capabilities: vec![Capability::Text],
                priority: 0,
                enabled: true,
                protocols: Vec::new(),
                oauth: Default::default(),
            }],
        }
    }

    fn chat(text: &str) -> String {
        json!({"choices": [{"message": {"content": text}}]}).to_string()
    }

    fn write_test_wav(path: &Path, sample_rate: u32, samples_per_channel: usize) {
        let channels = 2u16;
        let bits = 16u16;
        let data_bytes = (samples_per_channel * usize::from(channels) * 2) as u32;
        let byte_rate = sample_rate * u32::from(channels) * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..samples_per_channel {
            let t = i as f32 / sample_rate as f32;
            let s = ((t * 440.0 * std::f32::consts::TAU).sin() * 12_000.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(path, out).unwrap();
    }

    #[test]
    fn a_tape_recording_gets_the_archive_recipe() {
        let compute = ComputeAssessment::measure();
        let plan = AutopilotAdvisor::propose_deterministic(&tape());
        assert_eq!(plan.source_class, SourceClass::Tape);
        assert_eq!(plan.tier, Tier::Archival);
        assert_eq!(plan.target, Target::Frame2160);
        assert_eq!(plan.chaptering, Chaptering::Scene);
        assert_eq!(
            plan.encoder,
            if compute.hardware_encoder_available {
                EncoderProfile::Hardware
            } else {
                EncoderProfile::Software
            }
        );
        assert_eq!(plan.output_format, OutputFormat::Mp4);
        assert_eq!(plan.destination(), "Tape Recordings/Christmas Morning");
    }

    #[test]
    fn measured_compute_selects_hardware_when_eligible_and_cpu_when_unavailable() {
        let hw = ComputeAssessment::with_hardware(12, "npu", "Windows hardware encoder");
        assert_eq!(
            ComputeAssessment::from_value(&hw.to_value()),
            Some(hw.clone())
        );
        let hw_plan = AutopilotAdvisor::propose_for_compute(&tape(), &hw);
        assert_eq!(hw_plan.encoder, EncoderProfile::Hardware);

        let cpu = ComputeAssessment::cpu_only(8);
        let cpu_plan = AutopilotAdvisor::propose_for_compute(&tape(), &cpu);
        assert_eq!(cpu_plan.encoder, EncoderProfile::Software);
        assert!(cpu.fallback_to_cpu);

        let audio_plan = AutopilotAdvisor::propose_for_compute(&audio_only_obs("Concert"), &hw);
        assert_eq!(audio_plan.encoder, EncoderProfile::Software);
        assert_eq!(audio_plan.target, Target::Keep);
        assert_eq!(audio_plan.output_format, OutputFormat::Flac);
    }

    #[test]
    fn a_clean_digital_file_stays_faithful() {
        let plan = AutopilotAdvisor::propose_deterministic(&master());
        assert_eq!(plan.source_class, SourceClass::Modern);
        assert_eq!(plan.tier, Tier::Faithful);
        assert_eq!(plan.target, Target::Frame1080);
        assert_eq!(plan.chaptering, Chaptering::Scene);
        assert_eq!(plan.destination(), "Movies/Field Notes");
    }

    #[test]
    fn intermediate_picture_sizes_and_decimal_clocks_survive_review() {
        let obs = Observation::measured(
            "Screen",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                2560,
                1440,
                Some(false),
                Some(12_000),
                1_000_000,
            ),
        );
        let cpu = ComputeAssessment::cpu_only(4);
        let mut plan = AutopilotAdvisor::propose_for_compute(&obs, &cpu);
        assert_eq!(plan.target, Target::Keep);
        apply_plan_overrides(&mut plan, &json!({"frame_rate":"24.01250"}), None).unwrap();
        assert_eq!(plan.frame_rate, Some((1921, 80)));
        assert_eq!(parse_frame_rate("2.40125e1"), plan.frame_rate);
        assert_eq!(parse_frame_rate("0.0001"), Some((1, 10_000)));
        assert_eq!(parse_frame_rate("1e99999"), None);
        assert_eq!(parse_frame_rate("29.97"), Some((30_000, 1_001)));
        assert_eq!(Plan::from_value(&plan.to_value()), Some(plan.clone()));
        validate_plan_semantics(&obs, &plan, &cpu).unwrap();
        assert!(apply_plan_overrides(&mut plan, &json!({"passes":2,"cqp":18}), None).is_err());
    }

    #[test]
    fn a_short_recording_is_marked_at_an_interval() {
        let obs = Observation::measured(
            "Holiday Afternoon",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                640,
                480,
                Some(false),
                Some(18 * 60 * 1000),
                200_000_000,
            ),
        );
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.chaptering, Chaptering::Fixed);
        assert_eq!(plan.chapter_interval_minutes, 6);
        let line = receipt(&obs, &plan);
        assert!(line.line().contains("fixed every 6 min"), "{}", line.line());
    }

    #[test]
    fn a_source_that_says_nothing_gets_no_marks() {
        let obs = Observation::measured(
            "Still Frame",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                640,
                480,
                Some(false),
                None,
                200_000_000,
            ),
        );
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.chaptering, Chaptering::None);
    }

    #[test]
    fn the_decision_tree_gives_the_same_answer_twice() {
        let first = AutopilotAdvisor::propose_deterministic(&tape());
        let second = AutopilotAdvisor::propose_deterministic(&tape());
        assert_eq!(first, second);
    }

    #[test]
    fn the_plan_carries_the_size_and_the_encoder_into_a_job() {
        let mut cfg = queue::Config::load();
        cfg.height = 0;
        cfg.hw = false;
        let plan = AutopilotAdvisor::propose_deterministic(&tape());
        plan.configure(&mut cfg);
        assert_eq!(cfg.height, 2160);
        assert_eq!(cfg.hw, plan.encoder == EncoderProfile::Hardware);
    }

    #[test]
    fn the_receipt_is_one_line_of_plain_words() {
        let obs = tape();
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        let line = receipt(&obs, &plan);
        let text = line.line();
        assert!(!text.contains('\n'), "{text}");
        assert!(!text.contains('\r'), "{text}");
        assert!(text.contains("tape"), "{text}");
        assert!(text.contains("-> archival 2160p"), "{text}");
        assert!(
            text.contains("save to Tape Recordings/Christmas Morning"),
            "{text}"
        );
    }

    #[test]
    fn a_receipt_never_holds_two_lines() {
        let line = Receipt::new("first line\nsecond line\r\nthird");
        assert!(!line.line().contains('\n'));
        assert_eq!(line.line(), "first line second line third");
    }

    fn container_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0, 0, 0, 24]);
        bytes.extend_from_slice(b"ftyp");
        bytes.extend_from_slice(b"isom");
        bytes.extend_from_slice(&[0, 0, 2, 0]);
        bytes.extend_from_slice(b"isom");
        bytes.extend_from_slice(b"iso2");
        bytes.extend_from_slice(&[0, 0, 0, 8]);
        bytes.extend_from_slice(b"moov");
        bytes
    }

    #[test]
    fn the_probe_reads_the_container_of_a_dropped_file() {
        let dir = scratch("probe");
        let path = dir.join("Holiday Movie.mp4");
        fs::write(&path, container_bytes()).unwrap();
        let obs = Observation::probe_file(&path).unwrap();
        assert_eq!(
            obs.media.map(|m| m.container),
            Some(file_intake::Container::IsoBaseMedia)
        );
        assert_eq!(obs.label, "Holiday Movie");
        assert_eq!(obs.origin, Origin::File);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_decision_files_the_work_and_writes_a_receipt() {
        let dir = scratch("file");
        let journal = dir.join("receipts.log");
        let mut engine = Engine::new(dir.join("library")).with_journal(journal.clone());
        let decision = engine.decide(&tape()).unwrap();
        assert!(decision.destination.is_dir());
        assert!(decision.created.is_some());
        assert_eq!(decision.source, DecisionSource::Deterministic);
        assert!(!decision.receipt.line().contains('\n'));
        let written = fs::read_to_string(&journal).unwrap();
        assert_eq!(written.lines().count(), 1);
        let entry: Value = serde_json::from_str(written.lines().next().unwrap()).unwrap();
        assert_eq!(entry["receipt"].as_str().unwrap(), decision.receipt.line());
        assert_eq!(entry["subject"].as_str().unwrap(), "Christmas Morning");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_decision_from_an_earlier_run_can_be_taken_back() {
        let dir = scratch("across");
        let journal = dir.join("receipts.log");
        let root = dir.join("library");
        let folder = root.join("Tape Recordings/Christmas Morning");
        {
            let mut engine = Engine::new(root.clone()).with_journal(journal.clone());
            engine.decide(&tape()).unwrap();
        }
        assert!(folder.is_dir());
        let mut engine = Engine::new(root).with_journal(journal.clone());
        assert!(engine.plan_for("Christmas Morning").unwrap().is_some());
        let undo = engine.undo().expect("the decision can be taken back");
        assert_eq!(undo.subject, "Christmas Morning");
        assert!(undo.removed.is_some());
        assert!(!folder.exists());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_puts_the_plan_the_folder_and_the_receipt_back() {
        let dir = scratch("undo");
        let journal = dir.join("receipts.log");
        let mut engine = Engine::new(dir.join("library")).with_journal(journal.clone());
        let decision = engine.decide(&tape()).unwrap();
        assert!(decision.destination.is_dir());
        let undo = engine.undo().expect("the decision can be taken back");
        assert_eq!(undo.subject, "Christmas Morning");
        assert!(undo.restored.is_none());
        assert!(!undo.receipt.line().contains('\n'));
        assert!(!decision.destination.exists());
        assert!(engine.plan_for("Christmas Morning").unwrap().is_none());
        assert!(engine.decisions().is_empty());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_puts_the_previous_plan_back() {
        let dir = scratch("undo-plan");
        let mut engine = Engine::new(dir.join("library"));
        engine.decide(&tape()).unwrap();
        let second = engine.decide(&tape()).unwrap();
        assert!(second.previous.is_some());
        engine.undo().expect("the decision can be taken back");
        assert!(engine.plan_for("Christmas Morning").unwrap().is_some());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_peer_refines_the_plan() {
        let (peer, _seen) = Peer::new(&chat(
            "{\"source_class\":\"tape\",\"tier\":\"faithful\",\"target\":\"1080p\"}",
        ));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Refined);
        assert!(verified.fallback.is_none());
        assert_eq!(verified.proposal.tier, Tier::Faithful);
        assert_eq!(verified.proposal.target, Target::Frame1080);
        assert_ne!(
            verified.proposal,
            AutopilotAdvisor::propose_deterministic(&obs)
        );
    }

    #[test]
    fn semantic_authority_rejects_incompatible_peer_suggestions() {
        let reg = registry();
        let cpu = ComputeAssessment::cpu_only(8);

        // 1. Refuses downscaling a 1080p digital master to 480p.
        let (peer, _) = Peer::new(&chat("{\"target\":\"480p\"}"));
        let ai = AiRouter::new(&reg, &peer);
        let m = master();
        let base = AutopilotAdvisor::propose_for_compute(&m, &cpu);
        let out = AutopilotAdvisor::refine_for_compute(&m, base.clone(), &cpu, &ai, None);
        assert_eq!(out.source, DecisionSource::Deterministic);
        assert_eq!(out.proposal, base);
        assert!(out.fallback.as_deref().unwrap_or("").contains("downscale"));

        // 2. Refuses classifying a progressive 1080p digital master as analog tape.
        let (peer, _) = Peer::new(&chat("{\"source_class\":\"tape\"}"));
        let ai = AiRouter::new(&reg, &peer);
        let out = AutopilotAdvisor::refine_for_compute(&m, base.clone(), &cpu, &ai, None);
        assert_eq!(out.source, DecisionSource::Deterministic);
        assert!(out.fallback.as_deref().unwrap_or("").contains("tape"));

        // 3. Refuses classifying a measured DV analog tape as modern digital.
        let (peer, _) = Peer::new(&chat("{\"source_class\":\"modern\"}"));
        let ai = AiRouter::new(&reg, &peer);
        let t = tape();
        let t_base = AutopilotAdvisor::propose_for_compute(&t, &cpu);
        let out = AutopilotAdvisor::refine_for_compute(&t, t_base.clone(), &cpu, &ai, None);
        assert_eq!(out.source, DecisionSource::Deterministic);
        assert!(out
            .fallback
            .as_deref()
            .unwrap_or("")
            .contains("analog tape"));

        // 4. Refuses hardware video encoder when measured compute has none.
        let (peer, _) = Peer::new(&chat("{\"encoder\":\"hardware\"}"));
        let ai = AiRouter::new(&reg, &peer);
        let out = AutopilotAdvisor::refine_for_compute(&t, t_base.clone(), &cpu, &ai, None);
        assert_eq!(out.source, DecisionSource::Deterministic);
        assert!(out
            .fallback
            .as_deref()
            .unwrap_or("")
            .contains("hardware encoder"));

        // 5. Refuses video target and scene chaptering on an audio-only source.
        let ao = audio_only_obs("Studio Mix");
        let ao_base = AutopilotAdvisor::propose_for_compute(&ao, &cpu);
        for bad in [
            "{\"target\":\"1080p\"}",
            "{\"chaptering\":\"scene\"}",
            "{\"output_format\":\"mp4\"}",
            "{\"chaptering\":\"fixed\",\"chapter_interval_minutes\":10}",
        ] {
            let (peer, _) = Peer::new(&chat(bad));
            let ai = AiRouter::new(&reg, &peer);
            let out = AutopilotAdvisor::refine_for_compute(&ao, ao_base.clone(), &cpu, &ai, None);
            assert_eq!(
                out.source,
                DecisionSource::Deterministic,
                "must reject {bad}"
            );
            assert_eq!(out.proposal, ao_base);
            assert!(out.fallback.is_some());
        }
    }

    #[test]
    fn ai_proposal_is_staged_without_filing_until_explicit_user_acceptance() {
        let dir = scratch("r13-stage");
        let journal = dir.join("receipts.log");
        let root = dir.join("library");
        let mut engine = Engine::new(root.clone()).with_journal(journal.clone());
        let compute = ComputeAssessment::cpu_only(8);
        let (peer, _) = Peer::new(&chat(
            "{\"tier\":\"faithful\",\"target\":\"1080p\",\"output_format\":\"mov\"}",
        ));
        let reg = registry();
        let ai = AiRouter::new(&reg, &peer);
        let obs = tape();

        let staged = engine.propose_with_ai(&obs, None, &compute, &ai, None);
        assert_eq!(staged.source, DecisionSource::Refined);
        assert!(!staged.changes.is_empty());
        // Nothing created on disk or filed before user acceptance.
        assert!(!root.exists());
        assert!(!journal.exists());
        assert!(engine.decisions().is_empty());

        // Explicit acceptance commits the plan through the deterministic engine.
        let decision = engine
            .accept_proposal(&obs, staged.proposed.clone(), staged.source, None, &compute)
            .unwrap();
        assert!(decision.destination.is_dir());
        assert_eq!(decision.plan.output_format, OutputFormat::Mov);
        assert_eq!(engine.decisions().len(), 1);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn recursive_recipe_history_shifts_baseline_after_consistent_overrides() {
        let compute = ComputeAssessment::cpu_only(8);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_for_compute(&obs, &compute);
        assert_eq!(baseline.tier, Tier::Archival);
        assert_eq!(baseline.target, Target::Frame2160);

        let user_pref = Plan {
            tier: Tier::Faithful,
            target: Target::Frame1080,
            ..baseline.clone()
        };
        let mut history = recipe_history::RecipeHistory::new();
        // Single outlier does not move the class default.
        let first = history
            .record_job(
                obs.fingerprint(),
                baseline.to_history_recipe(),
                user_pref.to_history_recipe(),
                1.0,
            )
            .unwrap();
        assert!(!first.default_shifted);
        let (after_one, basis_one) =
            AutopilotAdvisor::apply_learned_history(&obs, baseline.clone(), &compute, &history);
        assert_eq!(after_one, baseline);
        assert!(basis_one.is_none());

        // Second consistent override shifts the class default deterministically.
        let second = history
            .record_job(
                obs.fingerprint(),
                baseline.to_history_recipe(),
                user_pref.to_history_recipe(),
                1.0,
            )
            .unwrap();
        assert!(second.default_shifted);
        let (after_two, basis_two) =
            AutopilotAdvisor::apply_learned_history(&obs, baseline.clone(), &compute, &history);
        assert_eq!(after_two.tier, Tier::Faithful);
        assert_eq!(after_two.target, Target::Frame1080);
        assert!(basis_two.is_some());
    }

    #[test]
    fn audio_source_executes_verified_flac_conversion_and_records_sha256() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-audio-exec");
        let wav = data.path.join("Concert Master.wav");
        write_test_wav(&wav, 48_000, 48_000);

        let proposed = operation(&json!({
            "action": "propose",
            "source": wav.display().to_string(),
            "peer_access": false,
        }))
        .unwrap();
        assert_eq!(proposed["status"], "pending_acceptance");
        assert_eq!(proposed["applied"], false);
        assert_eq!(proposed["plan"]["output_format"], "flac");
        assert_eq!(proposed["plan"]["target"], "keep");

        let accepted = operation(&json!({
            "action": "accept",
            "proposal_id": proposed["proposal_id"],
            "execute": true,
            "peer_access": false,
        }))
        .unwrap();
        assert_eq!(accepted["accepted_by_user"], true);
        let exec = &accepted["execution"];
        assert_eq!(exec["verified"], true);
        assert_eq!(exec["verified_container"], "flac");
        assert_eq!(exec["verified_audio"]["codec"], "flac");
        assert_eq!(exec["verified_audio"]["sample_rate"], 48_000);
        assert!(exec["bytes"].as_u64().unwrap() > 100);
        assert_eq!(exec["sha256"].as_str().unwrap().len(), 64);
        assert!(Path::new(exec["output_path"].as_str().unwrap()).is_file());
    }

    #[test]
    fn a_closed_door_keeps_the_baseline() {
        let registry = Registry::empty();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert!(verified.fallback.is_some());
    }

    #[test]
    fn a_wrong_answer_keeps_the_baseline() {
        let (peer, _seen) = Peer::new(&chat("{\"tier\":\"gold\"}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        let reason = verified.fallback.expect("the reason is kept");
        assert!(reason.contains("tier"), "{reason}");
    }

    #[test]
    fn an_answer_that_is_not_json_keeps_the_baseline() {
        let (peer, _seen) = Peer::new(&chat("I would keep the tape as it is."));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert!(verified.fallback.is_some());
    }

    #[test]
    fn a_peer_never_sees_a_local_path() {
        let dir = scratch("path");
        let path = dir.join("Holiday Movie.mp4");
        fs::write(&path, container_bytes()).unwrap();
        let (peer, seen) = Peer::new(&chat("{}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = Observation::probe_file(&path).unwrap();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        let asked = seen.lock().unwrap().clone();
        assert_eq!(asked.len(), 1);
        assert!(
            !asked[0].contains(&dir.display().to_string()),
            "{}",
            asked[0]
        );
        assert!(!asked[0].contains("Holiday Movie.mp4"), "{}", asked[0]);
        assert!(asked[0].contains("Holiday Movie"), "{}", asked[0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_peer_interval_uses_the_full_recipe_range() {
        let (peer, _seen) = Peer::new(&chat("{\"chapter_interval_minutes\":900}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Refined);
        assert_eq!(verified.proposal.chapter_interval_minutes, 900);
        let (peer, _) = Peer::new(&chat("{\"chapter_interval_minutes\":65536}"));
        let ai = AiRouter::new(&registry, &peer);
        let rejected = AutopilotAdvisor::refine_with_ai(&obs, verified.proposal, &ai);
        assert_eq!(rejected.source, DecisionSource::Deterministic);
        assert!(rejected
            .fallback
            .unwrap()
            .contains("chapter_interval_minutes"));
    }

    #[test]
    fn a_peer_cannot_name_a_folder() {
        let (peer, _seen) = Peer::new(&chat("{\"label\":\"../../etc/passwd\"}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert!(!verified.proposal.label.contains('/'));
        assert!(!verified.proposal.label.contains(".."));
    }

    #[test]
    fn an_unmeasured_source_still_gets_a_plan() {
        let obs = Observation::unmeasured("Screen Capture", Origin::Capture);
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.source_class, SourceClass::Unknown);
        assert_eq!(plan.target, Target::Frame1080);
        assert_eq!(plan.chaptering, Chaptering::None);
        assert_eq!(plan.destination(), "Unsorted/Screen Capture");
    }

    #[test]
    fn the_command_line_plans_a_dropped_file_and_takes_it_back() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-cli");
        let media = data.path.join("Holiday Movie.mp4");
        fs::write(&media, container_bytes()).unwrap();
        let args = |rest: &[&str]| -> Vec<String> {
            std::iter::once("disc-library".to_owned())
                .chain(rest.iter().map(|s| (*s).to_owned()))
                .collect()
        };
        let value =
            cli(&args(&["--autopilot", &media.to_string_lossy()])).expect("the autopilot answers");
        assert_eq!(value["source"].as_str().unwrap(), "deterministic");
        let receipt = value["receipt"].as_str().unwrap();
        assert!(
            receipt.contains("save to Unsorted/Holiday Movie"),
            "{receipt}"
        );
        let destination = data.path.join("Library/Unsorted/Holiday Movie");
        assert!(destination.is_dir());
        let journal = data.path.join("autopilot-receipts.log");
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 1);
        let value = cli(&args(&["--autopilot", "--undo"])).expect("the autopilot answers");
        assert_eq!(value["undone"].as_str().unwrap(), "Holiday Movie");
        assert!(!destination.exists());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
    }

    #[test]
    fn the_command_line_refuses_a_file_it_cannot_read() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-cli-bad");
        let out = cli(&[
            "disc-library".to_owned(),
            "--autopilot".to_owned(),
            data.path.join("nothing-here.mp4").display().to_string(),
        ])
        .expect("the autopilot answers");
        assert!(out["error"].as_str().is_some(), "{out}");
        assert!(!data.path.join("Library").exists());
    }

    #[test]
    fn the_door_is_closed_when_no_peer_is_configured() {
        let registry = Registry::empty();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        assert!(!ai.is_ready());
    }

    #[test]
    fn the_door_is_open_when_a_peer_is_configured() {
        let registry = registry();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        assert!(ai.is_ready());
    }

    fn peer_named(id: &str, kind: ProviderKind, capabilities: &[Capability]) -> Provider {
        Provider {
            id: id.to_owned(),
            kind,
            endpoint: Endpoint::Http {
                url: format!("http://127.0.0.1:9/{id}"),
                path: "/v1/chat/completions".to_owned(),
            },
            auth: Auth::None,
            model: None,
            capabilities: capabilities.to_vec(),
            priority: 0,
            enabled: true,
            protocols: Vec::new(),
            oauth: Default::default(),
        }
    }

    fn registry_of(providers: Vec<Provider>) -> Registry {
        Registry {
            enabled: true,
            providers,
        }
    }

    struct Down;

    impl Transport for Down {
        fn send(&self, _provider: &Provider, _request: &Request) -> R<Vec<u8>> {
            Err("the peer is down".to_owned())
        }
    }

    fn ids(peers: &[Provider]) -> Vec<&str> {
        peers.iter().map(|peer| peer.id.as_str()).collect()
    }

    #[test]
    fn the_request_only_reaches_peers_that_offer_what_it_carries() {
        let plain_chat = peer_named(
            "chat-plain",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let tools = peer_named(
            "tools",
            ProviderKind::Mcp,
            &[Capability::Plan, Capability::Text, Capability::ToolUse],
        );
        let registry = registry_of(vec![plain_chat, tools]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);

        let task = ai_providers::Task::new("name the chapter").with_tool("name_chapter", json!({}));
        assert_eq!(ids(&ai.route(&task)), vec!["tools"]);

        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["chat-plain"]);
    }

    #[test]
    fn a_picture_request_prefers_a_peer_that_takes_pictures() {
        let plain = peer_named(
            "plain",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let viewer = peer_named(
            "viewer",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text, Capability::Vision],
        );
        let registry = registry_of(vec![plain, viewer]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);

        let mut picture = ai_providers::Task::new("describe the frame");
        picture.image = Some("data:image/png;base64,AAAA".to_owned());
        assert_eq!(ids(&ai.route(&picture)), vec!["viewer"]);

        let plain_task = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain_task)), vec!["plain", "viewer"]);
    }

    #[test]
    fn the_faster_answer_ranks_first() {
        let slow = Provider {
            priority: 0,
            ..peer_named(
                "slow",
                ProviderKind::Chat,
                &[Capability::Plan, Capability::Text],
            )
        };
        let quick = Provider {
            priority: 1,
            ..peer_named(
                "quick",
                ProviderKind::Chat,
                &[Capability::Plan, Capability::Text],
            )
        };
        let slow_key = peer_key(&slow);
        let quick_key = peer_key(&quick);
        let registry = registry_of(vec![slow, quick]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        {
            let mut book = ledger();
            book.entries
                .entry(slow_key)
                .or_default()
                .note_answer(Duration::from_millis(80));
            book.entries
                .entry(quick_key)
                .or_default()
                .note_answer(Duration::from_millis(10));
        }
        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["quick", "slow"]);
    }

    #[test]
    fn a_peer_that_misses_twice_ranks_last_until_it_answers() {
        let sick = peer_named(
            "sick",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let well = peer_named(
            "well",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let sick_key = peer_key(&sick);
        let registry = registry_of(vec![sick, well]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        {
            let mut book = ledger();
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_miss(REST);
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_miss(REST);
        }
        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["well", "sick"]);
        assert!(ai.is_ready());

        {
            let mut book = ledger();
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_answer(Duration::from_millis(5));
        }
        let resting = {
            let book = ledger();
            let entry = book.entries.get(&sick_key).expect("the standing is kept");
            entry.resting(Instant::now())
        };
        assert!(!resting);
        assert_eq!(ids(&ai.route(&plain)), vec!["well", "sick"]);
    }

    #[test]
    fn the_standing_is_kept_under_a_key_that_names_the_peer() {
        let first = peer_named("same", ProviderKind::Chat, &[Capability::Text]);
        let again = peer_named("same", ProviderKind::Chat, &[Capability::Text]);
        let other = peer_named("other", ProviderKind::Chat, &[Capability::Text]);
        assert_eq!(peer_key(&first), peer_key(&again));
        assert_ne!(peer_key(&first), peer_key(&other));
    }

    #[test]
    fn a_closed_door_is_named_in_the_answer() {
        let (peer, _seen) = Peer::new(&chat("{}"));
        let empty = Registry::empty();
        let ai = AiRouter::new(&empty, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert_eq!(verified.fallback.as_deref(), Some("AI is switched off"));

        let offered = peer_named("no-use", ProviderKind::Chat, &[Capability::Agent]);
        let registry = registry_of(vec![offered]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert!(verified
            .fallback
            .expect("the reason is kept")
            .contains("text"));
    }

    #[test]
    fn a_missed_peer_is_remembered_and_a_later_request_still_reaches_it() {
        let remembered = peer_named(
            "remembered",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let remembered_key = peer_key(&remembered);
        let registry = registry_of(vec![remembered]);
        let down = Down;
        let ai = AiRouter::new(&registry, &down);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.fallback.as_deref(), Some("the peer is down"));
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        {
            let book = ledger();
            let entry = book.entries.get(&remembered_key).expect("the miss is kept");
            assert_eq!(entry.streak, 2);
            assert!(entry.resting(Instant::now()));
        }
        let (peer, _seen) = Peer::new(&chat(
            "{\"source_class\":\"tape\",\"tier\":\"faithful\",\"target\":\"1080p\"}",
        ));
        let ai = AiRouter::new(&registry, &peer);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Refined);
        assert!(verified.fallback.is_none());
    }

    #[test]
    fn clean_label_preserves_full_names_beyond_64_characters() {
        let name_a =
            "Family_Archive_1998_Summer_Vacation_Tape_Transfer_Master_Reel_Collection_Part_001";
        let name_b =
            "Family_Archive_1998_Summer_Vacation_Tape_Transfer_Master_Reel_Collection_Part_002";
        assert!(name_a.len() > 64);
        assert_eq!(&name_a[..64], &name_b[..64]);

        let cleaned_a = clean_label(name_a);
        let cleaned_b = clean_label(name_b);
        assert_eq!(cleaned_a, name_a);
        assert_eq!(cleaned_b, name_b);
        assert_ne!(cleaned_a, cleaned_b);

        let plan_a =
            AutopilotAdvisor::propose_deterministic(&Observation::unmeasured(name_a, Origin::File));
        let plan_b =
            AutopilotAdvisor::propose_deterministic(&Observation::unmeasured(name_b, Origin::File));
        assert_eq!(plan_a.label, name_a);
        assert_eq!(plan_b.label, name_b);
        assert_ne!(plan_a.destination(), plan_b.destination());
        assert_ne!(plan_a.output_filename(), plan_b.output_filename());
        assert_ne!(decision_path(&plan_a.label), decision_path(&plan_b.label));
    }

    #[test]
    fn ultra_long_labels_stay_distinct_and_within_os_component_limits() {
        let prefix = "A".repeat(260);
        let name_a = format!("{prefix}_Reel_001");
        let name_b = format!("{prefix}_Reel_002");

        let plan_a = AutopilotAdvisor::propose_deterministic(&Observation::unmeasured(
            &name_a,
            Origin::File,
        ));
        let plan_b = AutopilotAdvisor::propose_deterministic(&Observation::unmeasured(
            &name_b,
            Origin::File,
        ));
        assert_eq!(plan_a.label, name_a);
        assert_eq!(plan_b.label, name_b);
        assert_ne!(plan_a.destination(), plan_b.destination());
        assert_ne!(plan_a.output_filename(), plan_b.output_filename());
        assert_ne!(decision_path(&plan_a.label), decision_path(&plan_b.label));

        let dest_leaf_a = Path::new(&plan_a.destination())
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let dec_leaf_a = decision_path(&plan_a.label)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(
            dest_leaf_a.len() <= 240,
            "folder component too long: {}",
            dest_leaf_a.len()
        );
        assert!(
            plan_a.output_filename().len() <= 240,
            "output filename too long: {}",
            plan_a.output_filename().len()
        );
        assert!(
            dec_leaf_a.len() <= 245,
            "decision filename too long: {}",
            dec_leaf_a.len()
        );
    }

    #[test]
    fn distinct_sources_with_same_basename_never_overwrite_each_other() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-unique-identities");
        let dir_a = data.path.join("reel_a");
        let dir_b = data.path.join("reel_b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();

        let wav_a = dir_a.join("Session Master.wav");
        let wav_b = dir_b.join("Session Master.wav");
        write_test_wav(&wav_a, 48_000, 48_000);
        // Distinct audio waveform so output FLAC bytes and SHA-256 differ.
        {
            let sample_rate = 48_000u32;
            let samples_per_channel = 48_000usize;
            let data_bytes = (samples_per_channel * 2 * 2) as u32;
            let mut out = Vec::with_capacity(44 + data_bytes as usize);
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            out.extend_from_slice(b"WAVEfmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&2u16.to_le_bytes());
            out.extend_from_slice(&sample_rate.to_le_bytes());
            out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
            out.extend_from_slice(&4u16.to_le_bytes());
            out.extend_from_slice(&16u16.to_le_bytes());
            out.extend_from_slice(b"data");
            out.extend_from_slice(&data_bytes.to_le_bytes());
            for i in 0..samples_per_channel {
                let t = i as f32 / sample_rate as f32;
                let s = ((t * 880.0 * std::f32::consts::TAU).sin() * 14_000.0) as i16;
                out.extend_from_slice(&s.to_le_bytes());
                out.extend_from_slice(&s.to_le_bytes());
            }
            fs::write(&wav_b, out).unwrap();
        }

        let exec_a = operation(&json!({
            "action": "plan",
            "source": wav_a.display().to_string(),
            "peer_access": false,
            "execute": true,
        }))
        .unwrap();
        let exec_b = operation(&json!({
            "action": "plan",
            "source": wav_b.display().to_string(),
            "peer_access": false,
            "execute": true,
        }))
        .unwrap();

        assert_ne!(exec_a["subject"], exec_b["subject"]);
        assert_ne!(exec_a["destination"], exec_b["destination"]);
        assert_ne!(exec_a["decision_document"], exec_b["decision_document"]);
        assert_ne!(
            exec_a["execution"]["output_path"],
            exec_b["execution"]["output_path"]
        );
        assert_ne!(exec_a["execution"]["sha256"], exec_b["execution"]["sha256"]);

        let out_a = PathBuf::from(exec_a["execution"]["output_path"].as_str().unwrap());
        let out_b = PathBuf::from(exec_b["execution"]["output_path"].as_str().unwrap());
        assert!(out_a.is_file());
        assert!(out_b.is_file());
        let (_, sha_a_after) = sha256_file(&out_a).unwrap();
        let (_, sha_b_after) = sha256_file(&out_b).unwrap();
        assert_eq!(sha_a_after, exec_a["execution"]["sha256"].as_str().unwrap());
        assert_eq!(sha_b_after, exec_b["execution"]["sha256"].as_str().unwrap());
        assert!(Path::new(exec_a["decision_document"].as_str().unwrap()).is_file());
        assert!(Path::new(exec_b["decision_document"].as_str().unwrap()).is_file());
    }

    #[test]
    fn unmeasured_audio_quality_reports_truthfully_and_does_not_pollute_recipe_history() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-unmeasured-audio");
        let wav = data.path.join("Source Tone.wav");
        write_test_wav(&wav, 48_000, 48_000);
        // Real unparseable/undecodable audio output file to exercise the
        // audio-decoding-unavailable branch of `measure_artifact_quality`.
        let undecodable = data.path.join("Undecodable Output.flac");
        fs::write(&undecodable, b"NOT_DECODABLE_AUDIO_STREAM").unwrap();

        let obs = Observation::probe_file(&wav).unwrap();
        let compute = ComputeAssessment::cpu_only(4);
        let plan = AutopilotAdvisor::propose_for_compute(&obs, &compute);
        assert!(plan.output_format.is_audio_only());

        let verified = VerifiedArtifact {
            bytes: 26,
            sha256: "0".repeat(64),
            container: "flac".to_owned(),
            video_width: None,
            video_height: None,
            video_codec: None,
            video_frames: None,
            video_keyframes: None,
            all_intra_verified: None,
            measured_video_bitrate_kbps: None,
            measured_fps: None,
            constant_frame_rate_verified: None,
            audio_codec: Some("flac".to_owned()),
            audio_sample_rate: Some(48_000),
            audio_channels: Some(2),
            max_av_drift_ms: None,
        };

        let quality = measure_artifact_quality(&wav, &undecodable, &plan, &verified);
        assert!(
            !quality.measured,
            "unmeasured audio must not claim measured=true"
        );
        assert!(
            quality.quality_delta.is_none(),
            "must not fabricate quality_delta (got {:?})",
            quality.quality_delta
        );
        assert!(quality.audio_snr_db.is_none());
        assert_eq!(quality.samples_compared, 0);
        assert_eq!(quality.method, "audio_decode_unavailable");
        assert!(quality.reason.is_some());

        let mut doc = json!({});
        record_measured_quality_in_history(&mut doc, &obs, &plan, &plan, &quality);
        assert_eq!(doc["quality_measured"], false);
        assert!(doc["measured_quality_delta"].is_null());
        assert_eq!(doc["recipe_history"]["recorded"], false);
        assert!(
            !history_path().exists(),
            "unmeasured audio must not write fabricated measurements into RecipeHistory"
        );
        assert_eq!(load_history().inspect().record_count, 0);
    }

    #[test]
    fn sampled_video_quality_streams_multi_frame_videos_without_retaining_full_videos() {
        let dir = scratch("sampled-video-quality");
        // 1. Create a real 24-frame MPEG-2 elementary stream, then transcode to
        //    two real 24-frame all-intra H.264 MP4s (matching content vs darker content).
        let m2v_path = dir.join("source_24f.m2v");
        let m2v_bytes = crate::media_pipeline::mpeg2::generate_mpeg2_clip(
            &crate::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: crate::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 24,
                telecined: false,
                letterboxed: false,
                luma_level: 140,
            },
        );
        fs::write(&m2v_path, m2v_bytes).unwrap();

        let src_mp4 = dir.join("source_24f.mp4");
        let mut req_src = file_convert::ConvertRequest::new(m2v_path.clone(), src_mp4.clone());
        req_src.height = 0;
        req_src.export.video_codec = Some("h264_intra".to_owned());
        req_src.export.hardware_encoder = Some(false);
        req_src.export.keyframe_interval = Some(1);
        file_convert::convert_file_with_receipt(&req_src, |_| Ok(())).unwrap();

        let out_mp4 = dir.join("output_24f.mp4");
        let mut req_out = file_convert::ConvertRequest::new(src_mp4.clone(), out_mp4.clone());
        req_out.height = 0;
        req_out.export.video_codec = Some("h264_intra".to_owned());
        req_out.export.hardware_encoder = Some(false);
        req_out.export.keyframe_interval = Some(1);
        file_convert::convert_file_with_receipt(&req_out, |_| Ok(())).unwrap();

        let verified = VerifiedArtifact {
            bytes: fs::metadata(&out_mp4).unwrap().len(),
            sha256: "0".repeat(64),
            container: "iso-base-media".to_owned(),
            video_width: Some(64),
            video_height: Some(32),
            video_codec: Some("avc1".to_owned()),
            video_frames: Some(24),
            video_keyframes: Some(24),
            all_intra_verified: Some(true),
            measured_video_bitrate_kbps: Some(500),
            measured_fps: Some(25.0),
            constant_frame_rate_verified: Some(true),
            audio_codec: None,
            audio_sample_rate: None,
            audio_channels: None,
            max_av_drift_ms: None,
        };

        // 2. MP4 -> MP4: both sides stream on demand and retain at most 2 frames
        //    (1 source + 1 output) while decoding only the 6 sampled IDR frames.
        let (q_mp4, s_mp4) = measure_video_quality_with_stats(&src_mp4, &out_mp4, &verified);
        assert!(q_mp4.measured, "MP4 quality must be measured: {q_mp4:?}");
        assert_eq!(q_mp4.method, "decoded_luma_psnr");
        assert_eq!(q_mp4.frames_compared, QUALITY_SAMPLE_FRAMES);
        let psnr_match = q_mp4.psnr_db.expect("PSNR must be present");
        assert!(
            psnr_match > 20.0,
            "matching re-encode PSNR too low: {psnr_match}"
        );
        assert!(
            s_mp4.source_streaming && s_mp4.output_streaming,
            "{s_mp4:?}"
        );
        assert_eq!(s_mp4.source_total_frames, 24);
        assert_eq!(s_mp4.output_total_frames, 24);
        assert!(
            s_mp4.max_retained_frames <= 2,
            "streaming MP4 comparison must never retain full videos: {s_mp4:?}"
        );
        assert!(
            s_mp4.source_frames_decoded <= QUALITY_SAMPLE_FRAMES
                && s_mp4.output_frames_decoded <= QUALITY_SAMPLE_FRAMES,
            "all-intra MP4 sampling must decode only sampled frames, not all 24: {s_mp4:?}"
        );

        // 3. MPEG-2 .m2v -> MP4: streams source chunks keeping only <= 6 luma
        //    samples plus 1 output frame at a time (never retains all 24+24 frames).
        let (q_m2v, s_m2v) = measure_video_quality_with_stats(&m2v_path, &src_mp4, &verified);
        assert!(q_m2v.measured, "MPEG-2 quality must be measured: {q_m2v:?}");
        assert_eq!(q_m2v.frames_compared, QUALITY_SAMPLE_FRAMES);
        assert!(q_m2v.psnr_db.unwrap() > 15.0);
        assert!(
            s_m2v.source_streaming && s_m2v.output_streaming,
            "{s_m2v:?}"
        );
        assert_eq!(s_m2v.source_total_frames, 24);
        assert_eq!(s_m2v.output_total_frames, 24);
        assert!(
            s_m2v.max_retained_frames <= QUALITY_SAMPLE_FRAMES + 1,
            "MPEG-2 streaming sampling retained too many frames: {s_m2v:?}"
        );

        // 4. Visually different output produces genuinely lower PSNR (proves real pixels).
        let dark_m2v = dir.join("dark_24f.m2v");
        let dark_bytes = crate::media_pipeline::mpeg2::generate_mpeg2_clip(
            &crate::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: crate::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 24,
                telecined: false,
                letterboxed: false,
                luma_level: 32,
            },
        );
        fs::write(&dark_m2v, dark_bytes).unwrap();
        let dark_mp4 = dir.join("dark_24f.mp4");
        let mut req_dark = file_convert::ConvertRequest::new(dark_m2v, dark_mp4.clone());
        req_dark.height = 0;
        req_dark.export.video_codec = Some("h264_intra".to_owned());
        req_dark.export.hardware_encoder = Some(false);
        req_dark.export.keyframe_interval = Some(1);
        file_convert::convert_file_with_receipt(&req_dark, |_| Ok(())).unwrap();

        let (q_dark, _) = measure_video_quality_with_stats(&src_mp4, &dark_mp4, &verified);
        assert!(q_dark.measured);
        assert!(
            q_dark.psnr_db.unwrap() + 5.0 < psnr_match,
            "expected mismatched luma PSNR ({:?}) << matching PSNR ({psnr_match})",
            q_dark.psnr_db
        );

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn output_path_aliases_refuse_to_overwrite_source_for_relative_symlink_and_hardlink() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-alias-overwrite");
        let sub = data.path.join("media");
        fs::create_dir_all(&sub).unwrap();
        let source = sub.join("Master Clip.wav");
        write_test_wav(&source, 48_000, 12_000);
        let (orig_len, orig_sha) = sha256_file(&source).unwrap();

        // 1. Relative dot-dot alias pointing to the exact same file.
        let dotdot_alias = sub.join("..").join("media").join("Master Clip.wav");
        assert!(paths_refer_to_same_file(&source, &dotdot_alias));
        let err = operation(&json!({
            "action": "execute",
            "source": source.display().to_string(),
            "output": dotdot_alias.display().to_string(),
            "peer_access": false,
        }))
        .unwrap_err();
        assert!(err.contains("overwrite the source"), "{err}");

        // 2. Hard link alias to the same underlying inode / file index.
        let hard_alias = data.path.join("Hard Alias.wav");
        fs::hard_link(&source, &hard_alias).unwrap();
        assert!(paths_refer_to_same_file(&source, &hard_alias));
        let err = operation(&json!({
            "action": "execute",
            "source": source.display().to_string(),
            "output": hard_alias.display().to_string(),
            "peer_access": false,
        }))
        .unwrap_err();
        assert!(err.contains("overwrite the source"), "{err}");

        // 3. File symlink and directory symlink aliases.
        let sym_alias = data.path.join("Sym Alias.wav");
        let dir_link = data.path.join("media-link");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&source, &sym_alias).unwrap();
            std::os::unix::fs::symlink(&sub, &dir_link).unwrap();
        }
        #[cfg(windows)]
        {
            let _ = std::os::windows::fs::symlink_file(&source, &sym_alias);
            let _ = std::os::windows::fs::symlink_dir(&sub, &dir_link);
        }
        if fs::symlink_metadata(&sym_alias).is_ok() {
            assert!(paths_refer_to_same_file(&source, &sym_alias));
            let err = operation(&json!({
                "action": "execute",
                "source": source.display().to_string(),
                "output": sym_alias.display().to_string(),
                "peer_access": false,
            }))
            .unwrap_err();
            assert!(err.contains("overwrite the source"), "{err}");
        }
        if fs::symlink_metadata(&dir_link).is_ok() {
            let via_dir_link = dir_link.join("Master Clip.wav");
            assert!(paths_refer_to_same_file(&source, &via_dir_link));
            let err = operation(&json!({
                "action": "execute",
                "source": source.display().to_string(),
                "output": via_dir_link.display().to_string(),
                "peer_access": false,
            }))
            .unwrap_err();
            assert!(err.contains("overwrite the source"), "{err}");
        }

        // Source bytes must be completely intact after all refused alias attempts.
        let (after_len, after_sha) = sha256_file(&source).unwrap();
        assert_eq!((after_len, after_sha), (orig_len, orig_sha));
    }

    #[test]
    fn windows_case_collision_checks_catch_non_ascii_unicode_labels() {
        // Non-ASCII Unicode case collisions that `eq_ignore_ascii_case` misses.
        for (a, b) in [
            ("Café", "CAFÉ"),
            ("Übung", "übung"),
            ("Москва", "москва"),
            ("Κόσμος", "κόσμος"),
            ("Straße", "STRASSE"),
            ("Ärger Öl", "ÄRGER ÖL"),
        ] {
            assert!(
                windows_case_eq(a, b),
                "expected Windows Unicode collision for {a:?} vs {b:?}"
            );
            assert!(
                label_collides_for_case_mode(a, b, true),
                "expected case-insensitive label collision for {a:?} vs {b:?}"
            );
        }
        assert!(!label_collides_for_case_mode("Café", "Cafe", true));
        assert!(!label_collides_for_case_mode("Café", "Coffee", true));

        // Disambiguation on real distinct files with non-ASCII case-only label differences.
        let dir = scratch("win-unicode-collision");
        let dir_a = dir.join("reel_a");
        let dir_b = dir.join("reel_b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let file_a = dir_a.join("Café.wav");
        let file_b = dir_b.join("CAFÉ.wav");
        write_test_wav(&file_a, 48_000, 4_800);
        write_test_wav(&file_b, 48_000, 4_800);

        let mut owners = BTreeMap::new();
        owners.insert("Café".to_owned(), file_a.clone());

        // Same file re-checked retains its label without spurious suffix.
        assert_eq!(
            disambiguate_against_owners_with_case_mode("Café", &file_a, &owners, true),
            "Café"
        );
        // Distinct file whose label differs only by non-ASCII case gets a unique suffix.
        let unique_b = disambiguate_against_owners_with_case_mode("CAFÉ", &file_b, &owners, true);
        assert_ne!(unique_b, "CAFÉ");
        assert!(
            unique_b.starts_with("CAFÉ ["),
            "expected unique suffix for colliding Unicode label, got {unique_b:?}"
        );
        assert!(
            !label_collides_for_case_mode("Café", &unique_b, true),
            "disambiguated label {unique_b:?} must not collide with 'Café' on Windows"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bounded_audio_quality_sampling_streams_long_wav_flac_ogg_aiff_m4a_and_refuses_unbounded() {
        let dir = scratch("bounded-audio-quality");
        let sample_rate = 48_000u32;
        let channels = 2usize;
        // 10 seconds at 48 kHz stereo = 480,000 frames (10x QUALITY_AUDIO_SAMPLES).
        let total_frames = QUALITY_AUDIO_SAMPLES * 10;
        let mut samples = Vec::with_capacity(total_frames * channels);
        for i in 0..total_frames {
            let t = i as f32 / sample_rate as f32;
            let l = (t * 440.0 * std::f32::consts::TAU).sin() * 0.4;
            let r = (t * 660.0 * std::f32::consts::TAU).sin() * 0.3;
            samples.push(l);
            samples.push(r);
        }

        // 1. Real 10-second 16-bit stereo WAV (~1.92 MB).
        let wav_path = dir.join("long_10s.wav");
        let sound = crate::audio_mastering::Soundtrack::new(sample_rate, channels, samples.clone());
        crate::audio_mastering::write_wave(
            &wav_path,
            &sound,
            crate::audio_mastering::WaveFormat::Pcm16,
        )
        .unwrap();

        let pcm_track =
            disc_library::audio_codecs::PcmTrack::new(sample_rate, channels, samples.clone());

        // 2. Real 10-second RFC 9639 FLAC.
        let flac_path = dir.join("long_10s.flac");
        let flac_bytes = disc_library::audio_codecs::flac::encode_flac(&pcm_track).unwrap();
        fs::write(&flac_path, &flac_bytes).unwrap();

        let (q_flac, s_flac) = measure_audio_quality_with_stats(&wav_path, &flac_path);
        assert!(
            q_flac.measured,
            "WAV->FLAC quality must be measured: {q_flac:?}"
        );
        assert_eq!(q_flac.method, "decoded_audio_snr");
        assert_eq!(q_flac.samples_compared, QUALITY_AUDIO_SAMPLES);
        assert!(
            q_flac.audio_snr_db.unwrap() > 60.0,
            "lossless FLAC SNR too low: {:?}",
            q_flac.audio_snr_db
        );
        assert!(
            s_flac.source_streaming && s_flac.output_streaming,
            "{s_flac:?}"
        );
        assert_eq!(s_flac.source_samples_retained, QUALITY_AUDIO_SAMPLES);
        assert_eq!(s_flac.output_samples_retained, QUALITY_AUDIO_SAMPLES);
        assert!(s_flac.source_file_bytes >= 1_920_000, "{s_flac:?}");
        assert!(
            s_flac.source_bytes_read < s_flac.source_file_bytes / 5,
            "WAV bounded sampling read too much of 10s file: {s_flac:?}"
        );
        assert!(
            s_flac.output_bytes_read < s_flac.output_file_bytes / 3,
            "FLAC bounded sampling read too much of 10s file: {s_flac:?}"
        );

        // 3. Real 10-second Ogg Vorbis.
        let ogg_path = dir.join("long_10s.ogg");
        let ogg_bytes =
            disc_library::audio_codecs::ogg::encode_ogg_vorbis(&[pcm_track.clone()], 128).unwrap();
        fs::write(&ogg_path, &ogg_bytes).unwrap();

        let (q_ogg, s_ogg) = measure_audio_quality_with_stats(&wav_path, &ogg_path);
        assert!(
            q_ogg.measured,
            "WAV->Ogg quality must be measured: {q_ogg:?}"
        );
        assert_eq!(q_ogg.samples_compared, QUALITY_AUDIO_SAMPLES);
        assert!(
            s_ogg.source_streaming && s_ogg.output_streaming,
            "{s_ogg:?}"
        );
        assert!(
            s_ogg.output_bytes_read < s_ogg.output_file_bytes / 3,
            "Ogg bounded sampling read too much of 10s file: {s_ogg:?}"
        );

        // 4. Real 10-second AIFF (~2.88 MB).
        let aiff_path = dir.join("long_10s.aiff");
        let aiff_bytes = disc_library::audio_codecs::aiff::encode_aiff(&pcm_track, false).unwrap();
        fs::write(&aiff_path, &aiff_bytes).unwrap();

        let (q_aiff, s_aiff) = measure_audio_quality_with_stats(&wav_path, &aiff_path);
        assert!(
            q_aiff.measured,
            "WAV->AIFF quality must be measured: {q_aiff:?}"
        );
        assert_eq!(q_aiff.samples_compared, QUALITY_AUDIO_SAMPLES);
        assert!(q_aiff.audio_snr_db.unwrap() > 60.0);
        assert!(
            s_aiff.output_bytes_read < s_aiff.output_file_bytes / 5,
            "AIFF bounded sampling read too much of 10s file: {s_aiff:?}"
        );

        // 5. Real 10-second AAC-LC M4A via file_convert.
        let m4a_path = dir.join("long_10s.m4a");
        let mut req_m4a = file_convert::ConvertRequest::new(wav_path.clone(), m4a_path.clone());
        req_m4a.height = 0;
        file_convert::convert_file_with_receipt(&req_m4a, |_| Ok(())).unwrap();

        let (q_m4a, s_m4a) = measure_audio_quality_with_stats(&wav_path, &m4a_path);
        assert!(
            q_m4a.measured,
            "WAV->M4A quality must be measured: {q_m4a:?}"
        );
        assert_eq!(q_m4a.samples_compared, QUALITY_AUDIO_SAMPLES);
        assert!(
            s_m4a.output_bytes_read < s_m4a.output_file_bytes / 3,
            "M4A bounded sampling read too much of 10s file: {s_m4a:?}"
        );

        // 6. Audio format without a bounded incremental decoder (MP3) must NOT fall
        //    back to full-clip `footage::read`; it must report unmeasured truthfully.
        let short_track = disc_library::audio_codecs::PcmTrack::new(
            sample_rate,
            channels,
            samples[..(sample_rate as usize * channels)].to_vec(),
        );
        let mp3_path = dir.join("clip.mp3");
        let mp3_bytes =
            disc_library::audio_codecs::mpeg_audio::encode_mp3(&short_track, 128).unwrap();
        fs::write(&mp3_path, &mp3_bytes).unwrap();
        // Prove the MP3 is genuinely decodable by the full-clip reader.
        assert!(!crate::footage::read(&mp3_path).unwrap().audio.is_empty());

        let (q_mp3_src, s_mp3_src) = measure_audio_quality_with_stats(&mp3_path, &wav_path);
        assert!(
            !q_mp3_src.measured,
            "unbounded MP3 source must report unmeasured"
        );
        assert_eq!(q_mp3_src.method, "audio_decode_unavailable");
        assert!(q_mp3_src.reason.unwrap().contains("bounded"));
        assert!(q_mp3_src.quality_delta.is_none());
        assert!(!s_mp3_src.source_streaming);
        assert_eq!(s_mp3_src.source_bytes_read, 0);
        assert_eq!(s_mp3_src.source_samples_retained, 0);

        let (q_mp3_out, s_mp3_out) = measure_audio_quality_with_stats(&wav_path, &mp3_path);
        assert!(
            !q_mp3_out.measured,
            "unbounded MP3 output must report unmeasured"
        );
        assert_eq!(q_mp3_out.method, "audio_decode_unavailable");
        assert!(q_mp3_out.reason.unwrap().contains("bounded"));
        assert!(q_mp3_out.quality_delta.is_none());
        assert!(!s_mp3_out.output_streaming);
        assert_eq!(s_mp3_out.output_bytes_read, 0);
        assert_eq!(s_mp3_out.output_samples_retained, 0);

        fs::remove_dir_all(&dir).ok();
    }

    /// Build one valid IEC 61834 NTSC DV DIF frame (120,000 bytes, 720x480) with
    /// uniform DC luma value so real DV streaming decode produces known pixels.
    fn build_ntsc_dv_frame(luma_dc: i32) -> Vec<u8> {
        const BLOCK: usize = 80;
        const SEQUENCE: usize = 150;
        const SEQUENCES: usize = 10;
        let write_bits = |bytes: &mut [u8], at: usize, value: u32, count: usize| {
            for bit in 0..count {
                let src = (value >> (count - bit - 1)) & 1;
                let target = at + bit;
                bytes[target >> 3] |= (src as u8) << (7 - (target & 7));
            }
        };
        let mut video_block = [0u8; BLOCK];
        video_block[0] = 4 << 5;
        for (start, dc) in [
            (4usize, luma_dc),
            (18, luma_dc),
            (32, luma_dc),
            (46, luma_dc),
            (60, 0),
            (70, 0),
        ] {
            let region_start = start * 8;
            write_bits(&mut video_block, region_start, (dc as u32) & 0x1ff, 9);
            write_bits(&mut video_block, region_start + 12, 0b0110, 4);
        }
        let mut bytes = vec![0u8; SEQUENCES * SEQUENCE * BLOCK];
        for seq in 0..SEQUENCES {
            let base = seq * SEQUENCE * BLOCK;
            let header = &mut bytes[base..base + BLOCK];
            header[0] = 0x1f;
            header[1] = ((seq as u8) << 4) | 0x07;
            header[2] = 0;
            header[3] = 0; // NTSC
            for group in 0..27 {
                let group_at = 7 + group * 5 + group / 3;
                for macroblock in 0..5 {
                    let at = base + (group_at + macroblock) * BLOCK;
                    bytes[at..at + BLOCK].copy_from_slice(&video_block);
                }
            }
        }
        bytes
    }

    #[test]
    fn bounded_video_quality_sampling_handles_long_legacy_dv_and_refuses_unbounded_legacy_flv() {
        let dir = scratch("bounded-legacy-video");

        // 1. Long real legacy DV clip: 30 NTSC frames = 3,600,000 bytes (5x QUALITY_SAMPLE_FRAMES).
        let dv_path = dir.join("tape_30f.dv");
        let dv_frame_a = build_ntsc_dv_frame(16);
        let dv_frame_b = build_ntsc_dv_frame(32);
        {
            use std::io::Write;
            let mut f = fs::File::create(&dv_path).unwrap();
            for i in 0..30 {
                f.write_all(if i % 2 == 0 { &dv_frame_a } else { &dv_frame_b })
                    .unwrap();
            }
        }
        let verified_dv = VerifiedArtifact {
            bytes: fs::metadata(&dv_path).unwrap().len(),
            sha256: "0".repeat(64),
            container: "dv".to_owned(),
            video_width: Some(720),
            video_height: Some(480),
            video_codec: Some("dv".to_owned()),
            video_frames: Some(30),
            video_keyframes: Some(30),
            all_intra_verified: Some(true),
            measured_video_bitrate_kbps: None,
            measured_fps: Some(29.97),
            constant_frame_rate_verified: Some(true),
            audio_codec: None,
            audio_sample_rate: None,
            audio_channels: None,
            max_av_drift_ms: None,
        };

        let (q_dv, s_dv) = measure_video_quality_with_stats(&dv_path, &dv_path, &verified_dv);
        assert!(
            q_dv.measured,
            "DV streaming quality must be measured: {q_dv:?}"
        );
        assert_eq!(q_dv.method, "decoded_luma_psnr");
        assert_eq!(q_dv.frames_compared, QUALITY_SAMPLE_FRAMES);
        assert!(q_dv.psnr_db.unwrap() >= 90.0);
        assert!(s_dv.source_streaming && s_dv.output_streaming, "{s_dv:?}");
        assert_eq!(s_dv.source_total_frames, 30);
        assert_eq!(s_dv.source_frames_decoded, QUALITY_SAMPLE_FRAMES);
        assert_eq!(s_dv.output_frames_decoded, QUALITY_SAMPLE_FRAMES);
        assert!(
            s_dv.max_retained_frames <= 2,
            "DV random-access sampling must retain at most 2 frames: {s_dv:?}"
        );
        assert_eq!(s_dv.source_file_bytes, 30 * 120_000);
        assert!(
            s_dv.source_bytes_read <= (QUALITY_SAMPLE_FRAMES as u64) * 120_000 + 256,
            "DV bounded sampling read too many frames from disk: {s_dv:?}"
        );

        // 2. Real decodable legacy FLV clip (30 H.264 frames) without an indexed
        //    streaming video reader. Prove `read_picture_only` WOULD decode it in
        //    full, then prove `measure_video_quality_with_stats` refuses full-clip
        //    materialization for both legacy-source and legacy-output directions.
        let flv_path = dir.join("legacy_30f.flv");
        {
            let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(64, 32, 25, 400);
            let topo = crate::media_pipeline::active_topology(false);
            let mut out = Vec::new();
            out.extend_from_slice(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00");
            let push_video_tag = |buf: &mut Vec<u8>, ts_ms: u32, payload: &[u8]| {
                let size = payload.len() as u32;
                buf.push(9);
                buf.push(((size >> 16) & 0xff) as u8);
                buf.push(((size >> 8) & 0xff) as u8);
                buf.push((size & 0xff) as u8);
                buf.push(((ts_ms >> 16) & 0xff) as u8);
                buf.push(((ts_ms >> 8) & 0xff) as u8);
                buf.push((ts_ms & 0xff) as u8);
                buf.push(((ts_ms >> 24) & 0xff) as u8);
                buf.extend_from_slice(&[0, 0, 0]);
                buf.extend_from_slice(payload);
                buf.extend_from_slice(&(size + 11).to_be_bytes());
            };
            let mut cfg = vec![0x17, 0x00, 0x00, 0x00, 0x00];
            cfg.extend_from_slice(&enc.avcc_record());
            push_video_tag(&mut out, 0, &cfg);
            for i in 0..30usize {
                let luma = 48u8.saturating_add((i as u8).saturating_mul(4));
                let y = vec![luma; 64 * 32];
                let u = vec![128u8; 32 * 16];
                let v = vec![128u8; 32 * 16];
                let (sample, _) =
                    enc.encode_yuv420p(&topo, &y, &u, &v, (i as u64) * 40_000, i == 0);
                let mut body = vec![
                    if sample.keyframe { 0x17 } else { 0x27 },
                    0x01,
                    0x00,
                    0x00,
                    0x00,
                ];
                body.extend_from_slice(&sample.avcc_sample);
                push_video_tag(&mut out, (i as u32) * 40, &body);
            }
            fs::write(&flv_path, out).unwrap();
        }
        // Confirm the FLV is a real, decodable 30-frame legacy clip.
        let full_flv = crate::footage::read_picture_only(&flv_path).unwrap();
        assert_eq!(full_flv.frames.len(), 30);
        drop(full_flv);

        // Convert FLV -> streaming MP4 so one side supports indexed streaming.
        let mp4_path = dir.join("legacy_out.mp4");
        let mut req_mp4 = file_convert::ConvertRequest::new(flv_path.clone(), mp4_path.clone());
        req_mp4.height = 0;
        req_mp4.export.video_codec = Some("h264_intra".to_owned());
        req_mp4.export.hardware_encoder = Some(false);
        req_mp4.export.keyframe_interval = Some(1);
        file_convert::convert_file_with_receipt(&req_mp4, |_| Ok(())).unwrap();

        let (q_flv_src, s_flv_src) =
            measure_video_quality_with_stats(&flv_path, &mp4_path, &verified_dv);
        assert!(
            !q_flv_src.measured,
            "non-streaming FLV source must report unmeasured rather than materializing full clip"
        );
        assert_eq!(q_flv_src.method, "video_decode_unavailable");
        assert!(q_flv_src.reason.unwrap().contains("bounded"));
        assert!(q_flv_src.quality_delta.is_none());
        assert!(!s_flv_src.source_streaming);
        assert!(s_flv_src.output_streaming);
        assert_eq!(s_flv_src.source_frames_decoded, 0);
        assert_eq!(s_flv_src.max_retained_frames, 0);

        let (q_flv_out, s_flv_out) =
            measure_video_quality_with_stats(&mp4_path, &flv_path, &verified_dv);
        assert!(
            !q_flv_out.measured,
            "non-streaming FLV output must report unmeasured rather than materializing full clip"
        );
        assert_eq!(q_flv_out.method, "video_decode_unavailable");
        assert!(q_flv_out.reason.unwrap().contains("bounded"));
        assert!(q_flv_out.quality_delta.is_none());
        assert!(!s_flv_out.output_streaming);
        assert_eq!(s_flv_out.output_frames_decoded, 0);
        assert_eq!(s_flv_out.max_retained_frames, 0);

        fs::remove_dir_all(&dir).ok();
    }
}
