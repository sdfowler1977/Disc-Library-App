//! Desktop audio loopback capture.
//!
//! Captures the machine's output audio as a studio source: either the whole OS
//! output mix (a monitor device) or one application's own output stream. The
//! capture runs in-process through the platform audio server - PipeWire on
//! Linux, WASAPI on Windows - with no external capture program. Audio is
//! preserved at its native sample rate and multichannel layout or converted to
//! the requested format, shifted by an optional sync offset, streamed directly
//! to a WAV/RF64 file with bounded memory, or routed into the live Studio
//! mixer and recorder. Queue budgets follow the active R16 resource mode
//! (Standard, Performance, or uncapped YOLO) and remain runtime-configurable.

use crate::memory_budget::{self, ResourceMode};
use crate::studio_audio_mixer::{Block, MixReport, Mixer, TrackSettings};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Default reference sample rate when a caller does not select native rate.
pub const NATIVE_SAMPLE_RATE: u32 = 48_000;
/// Default reference channel count when a caller does not select native layout.
pub const NATIVE_CHANNELS: u16 = 2;
/// Default Standard-mode queue duration in milliseconds (1 second).
pub const DEFAULT_STANDARD_QUEUE_MS: u64 = 1_000;
/// Default Performance-mode queue duration in milliseconds (4 seconds).
pub const DEFAULT_PERFORMANCE_QUEUE_MS: u64 = 4_000;
/// Backward-compatible one-second stereo 48 kHz sample count.
pub const QUEUE_LIMIT_SAMPLES: usize = NATIVE_SAMPLE_RATE as usize * NATIVE_CHANNELS as usize;
/// Default capture chunk size in frames.
pub const CAPTURE_CHUNK_FRAMES: usize = 4_800;
/// Default idle poll interval when no samples are ready, in milliseconds.
pub const DEFAULT_POLL_INTERVAL_MS: u64 = 10;
/// Maximum byte span of a standard 32-bit RIFF/WAVE payload (`riffSize = data + 36` or `data + 72`).
const RIFF_MAX_PAYLOAD_BYTES: u64 = u32::MAX as u64 - 80;
/// Size of the EBU Tech 3306 `ds64` / `JUNK` header chunk payload (28 bytes).
const DS64_CHUNK_PAYLOAD_SIZE: u32 = 28;
/// Total header size when the `JUNK`/`ds64` placeholder is present:
/// `RIFF`(12) + `JUNK`/`ds64`(8+28) + `fmt `(8+16) + `data`(8) = 80 bytes.
pub const EXTENDED_WAV_HEADER_BYTES: u64 = 80;

fn value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn text<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(other) => Err(format!(
            "{key} must be a string, found {}",
            value_kind(other)
        )),
    }
}

fn flag(input: &Value, key: &str, default: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(format!(
            "{key} must be a boolean, found {}",
            value_kind(other)
        )),
    }
}

fn number(input: &Value, key: &str, default: u64) -> R<u64> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| format!("{key} must be a whole number, found {n}")),
        Some(other) => Err(format!(
            "{key} must be a number, found {}",
            value_kind(other)
        )),
    }
}

fn optional_number(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| format!("{key} must be a whole number, found {n}"))
            .map(Some),
        Some(other) => Err(format!(
            "{key} must be a number, found {}",
            value_kind(other)
        )),
    }
}

fn floating(input: &Value, key: &str, default: f64) -> R<f64> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| format!("{key} must be a number, found {n}")),
        Some(other) => Err(format!(
            "{key} must be a number, found {}",
            value_kind(other)
        )),
    }
}

/// Read a duration in milliseconds, returning `None` when the key is absent.
fn duration_ms(input: &Value, key: &str) -> R<Option<Duration>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(Duration::from_millis)
            .ok_or_else(|| format!("{key} must be a whole number of milliseconds, found {n}"))
            .map(Some),
        Some(other) => Err(format!(
            "{key} must be a number of milliseconds, found {}",
            value_kind(other)
        )),
    }
}

/// Container format for streamed WAV output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WavFormatMode {
    /// Standard RIFF/WAVE up to the 32-bit RIFF ceiling, automatically upgraded
    /// in-place to EBU Tech 3306 RF64 (`ds64`) when the recording exceeds 4 GiB.
    #[default]
    Auto,
    /// Classic 44-byte RIFF/WAVE header; fails cleanly instead of truncating if
    /// the recording exceeds the 32-bit RIFF size ceiling.
    Wav,
    /// Always emit EBU Tech 3306 RF64 with 64-bit `ds64` sizes.
    Rf64,
}

impl WavFormatMode {
    pub fn parse(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "wav" | "riff" => Ok(Self::Wav),
            "rf64" => Ok(Self::Rf64),
            other => Err(format!(
                "wav_format must be auto, wav or rf64, found {other}"
            )),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wav => "wav",
            Self::Rf64 => "rf64",
        }
    }
}

/// One capturable desktop audio source.
#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    /// The stable selector: a PipeWire node id or a WASAPI device id.
    pub id: String,
    /// The device name.
    pub name: String,
    /// A human readable description.
    pub description: String,
    /// `"monitor"` for the OS output mix, `"application"` for one app's stream.
    pub kind: String,
    /// The owning application, for an application source.
    pub application: Option<String>,
    /// The owning process id, for an application source.
    pub process_id: Option<String>,
    /// The device native sample rate in Hz.
    pub sample_rate: u32,
    /// The device native channel count.
    pub channels: u16,
    /// Native bits per sample (0 when unknown).
    pub bits_per_sample: u16,
    /// Speaker layout bitmask when reported by the OS (0 when unspecified).
    pub channel_mask: u32,
    /// Whether this is the system default output.
    pub is_default: bool,
}

impl Device {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "application": self.application,
            "process_id": self.process_id,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bits_per_sample": self.bits_per_sample,
            "channel_mask": self.channel_mask,
            "is_default": self.is_default,
        })
    }
}

/// Optional filter distinguishing system monitor endpoints from per-application
/// audio loopback sources.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceTargetKind {
    /// Match either a monitor endpoint or an application audio source.
    #[default]
    Any,
    /// Match only a system render/monitor output endpoint.
    Monitor,
    /// Match only a per-application / per-process audio stream.
    Application,
}

impl SourceTargetKind {
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "any" => Ok(Self::Any),
            "monitor" | "audio_output" | "output" => Ok(Self::Monitor),
            "application" | "app_audio" | "application_audio" | "process" => Ok(Self::Application),
            other => Err(format!(
                "kind must be monitor or application, found {other}"
            )),
        }
    }
}

/// A live desktop audio capture source.
///
/// Implementations read interleaved 32-bit float frames from the platform
/// audio server. The trait is object safe so the capture engine can run against
/// a real device or a deterministic fixture in tests.
pub trait CaptureSource: Send {
    /// Drain every frame buffered since the last call.
    fn read(&self) -> Result<Vec<f32>, String>;
    /// The total frames captured since the source opened.
    fn frames_captured(&self) -> u64;
    /// Whether the source is still delivering audio.
    fn is_running(&self) -> bool;
    /// The native sample rate the source delivers at.
    fn sample_rate(&self) -> u32;
    /// The native channel count the source delivers at.
    fn channels(&self) -> u16;
    /// A short human readable description of the source.
    fn describe(&self) -> String;
    /// Current enforced queue limit in interleaved samples (`None` = unlimited).
    fn queue_limit_samples(&self) -> Option<usize> {
        None
    }
    /// Update the enforced queue limit in interleaved samples (`None` = unlimited).
    fn set_queue_limit_samples(&self, _limit: Option<usize>) {}
    /// Actual memory in bytes currently held by this source's internal queue/buffers.
    fn queued_memory_bytes(&self) -> u64 {
        0
    }
    /// Peak memory in bytes observed in this source's internal queue/buffers.
    fn peak_memory_bytes(&self) -> u64 {
        self.queued_memory_bytes()
    }
}

/// Shared selection for routing a specific desktop monitor or application
/// audio source into the live Studio mixer and recorder.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct StudioDesktopSelection {
    pub enabled: bool,
    pub device: Option<String>,
    pub device_name: Option<String>,
    pub kind: Option<String>,
    pub sync_offset_ms: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub queue_limit_ms: Option<u64>,
    pub resource_mode: Option<String>,
}

impl Default for StudioDesktopSelection {
    fn default() -> Self {
        Self {
            enabled: true,
            device: None,
            device_name: None,
            kind: None,
            sync_offset_ms: 0.0,
            sample_rate: 0,
            channels: 0,
            queue_limit_ms: None,
            resource_mode: None,
        }
    }
}

impl StudioDesktopSelection {
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "device": self.device,
            "device_name": self.device_name,
            "kind": self.kind,
            "sync_offset_ms": self.sync_offset_ms,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "queue_limit_ms": self.queue_limit_ms,
            "resource_mode": self.resource_mode,
        })
    }

    /// True when the selection explicitly identifies a non-default device or app.
    pub fn has_explicit_selector(&self) -> bool {
        self.device
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("default"))
            || self
                .device_name
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("default"))
    }

    /// Persist this selection into `dir/desktop_audio_selection.json` so
    /// cross-process CLI `select` -> `status` / Studio invocations preserve
    /// the full selection (including sample rate, uncapped channel count,
    /// sync offset, queue limit, and resource mode).
    pub fn save_to_dir(&self, dir: &Path) -> R<()> {
        fs::create_dir_all(dir)
            .map_err(|e| format!("create studio selection directory {}: {e}", dir.display()))?;
        let path = dir.join("desktop_audio_selection.json");
        static FILE_ID: AtomicU64 = AtomicU64::new(0);
        let tmp = dir.join(format!(
            ".desktop_audio_selection.{}.{}.tmp",
            std::process::id(),
            FILE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("serialize desktop audio selection: {e}"))?;
        fs::write(&tmp, &json).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        fs::rename(&tmp, &path).map_err(|e| format!("replace {}: {e}", path.display()))
    }

    /// Load a previously persisted selection from `dir/desktop_audio_selection.json`.
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let raw = fs::read_to_string(dir.join("desktop_audio_selection.json")).ok()?;
        serde_json::from_str::<Self>(&raw).ok()
    }
}

fn studio_selection_cell() -> &'static Mutex<StudioDesktopSelection> {
    static SELECTION: Mutex<StudioDesktopSelection> = Mutex::new(StudioDesktopSelection {
        enabled: true,
        device: None,
        device_name: None,
        kind: None,
        sync_offset_ms: 0.0,
        sample_rate: 0,
        channels: 0,
        queue_limit_ms: None,
        resource_mode: None,
    });
    &SELECTION
}

static STUDIO_SELECTION_EXPLICIT: AtomicBool = AtomicBool::new(false);

/// Read the active Studio desktop/app audio source selection.
pub fn selected_studio_source() -> StudioDesktopSelection {
    lock(studio_selection_cell()).clone()
}

/// Set the active Studio desktop/app audio source selection.
pub fn select_studio_source(selection: StudioDesktopSelection) {
    let mut active = lock(studio_selection_cell());
    *active = selection;
    STUDIO_SELECTION_EXPLICIT.store(true, Ordering::Release);
}

/// Reset the Studio desktop audio selection back to default system loopback.
pub fn clear_studio_source() {
    *lock(studio_selection_cell()) = StudioDesktopSelection::default();
    STUDIO_SELECTION_EXPLICIT.store(false, Ordering::Release);
}

/// Hydrate the in-process Studio desktop selection from `dir` when the process
/// has not yet explicitly set an in-memory selection.
pub fn hydrate_studio_source_from_dir(dir: &Path) {
    if !STUDIO_SELECTION_EXPLICIT.load(Ordering::Acquire) {
        if let Some(loaded) = StudioDesktopSelection::load_from_dir(dir) {
            let mut active = lock(studio_selection_cell());
            if !STUDIO_SELECTION_EXPLICIT.load(Ordering::Acquire) {
                *active = loaded;
            }
        }
    }
}

/// Compute the effective capture queue limit in interleaved samples according
/// to the configured resource mode and any explicit runtime queue setting.
///
/// * `ResourceMode::Yolo` with no explicit positive `queue_limit_ms` returns
///   `None` (uncapped).
/// * `queue_limit_ms == Some(0)` explicitly selects an uncapped queue (`None`).
/// * `Standard` and `Performance` apply their respective defaults (`1000 ms`
///   and `4000 ms`) or the caller's explicit duration, respecting the measured
///   R16 system-memory ceiling when bounded.
pub fn resolve_queue_limit_samples(
    sample_rate: u32,
    channels: u16,
    queue_limit_ms: Option<u64>,
    mode_override: Option<ResourceMode>,
) -> (ResourceMode, Option<usize>) {
    let policy = memory_budget::shared_system_policy();
    let mode = mode_override.unwrap_or(policy.mode);
    let rate = sample_rate.max(1) as u128;
    let ch = channels.max(1) as u128;
    let effective_ms = match queue_limit_ms {
        Some(0) => None,
        Some(ms) => Some(ms),
        None => match mode {
            ResourceMode::Yolo => None,
            ResourceMode::Performance => Some(DEFAULT_PERFORMANCE_QUEUE_MS),
            ResourceMode::Standard => Some(DEFAULT_STANDARD_QUEUE_MS),
        },
    };
    let Some(ms) = effective_ms else {
        return (mode, None);
    };
    let frames = ((rate * ms as u128) / 1_000).max(1);
    let mut samples = (frames * ch).min(usize::MAX as u128) as usize;
    // In Standard and Performance modes, keep automatic queues within a safe
    // fraction of the active resident system-memory ceiling if one is measured.
    if queue_limit_ms.is_none() && mode != ResourceMode::Yolo {
        let ceiling = policy.system_ceiling();
        if ceiling != memory_budget::UNBOUNDED_CEILING && ceiling > 0 {
            // Allocate at most 1/16th of the resident ceiling for a single audio
            // capture queue (4 bytes per f32 sample).
            let max_bytes = (ceiling / 16).max((ch as u64).saturating_mul(4));
            let max_samples = ((max_bytes / 4) as usize).max(channels.max(1) as usize);
            samples = samples.min(max_samples);
        }
    }
    let aligned = (samples / channels.max(1) as usize).max(1) * channels.max(1) as usize;
    (mode, Some(aligned))
}

/// Compute the streaming disk write buffer size in bytes for the active
/// resource mode and optional explicit override.
pub fn resolve_write_buffer_bytes(
    explicit_bytes: Option<usize>,
    mode_override: Option<ResourceMode>,
) -> usize {
    if let Some(bytes) = explicit_bytes {
        return bytes;
    }
    let policy = memory_budget::shared_system_policy();
    let mode = mode_override.unwrap_or(policy.mode);
    let limits = policy.runtime_limits();
    match mode {
        ResourceMode::Yolo => limits.io_chunk_bytes.max(1 << 20),
        ResourceMode::Performance => 512 * 1024,
        ResourceMode::Standard => 64 * 1024,
    }
}

/// Compute the capture streaming chunk size in frames for the active resource
/// mode and optional explicit override.
pub fn resolve_chunk_frames(
    explicit_frames: Option<usize>,
    mode_override: Option<ResourceMode>,
) -> usize {
    if let Some(frames) = explicit_frames {
        return frames.max(1);
    }
    let policy = memory_budget::shared_system_policy();
    let mode = mode_override.unwrap_or(policy.mode);
    match mode {
        ResourceMode::Yolo => CAPTURE_CHUNK_FRAMES * 4,
        ResourceMode::Performance => CAPTURE_CHUNK_FRAMES * 2,
        ResourceMode::Standard => CAPTURE_CHUNK_FRAMES,
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{CaptureSource, Device, SourceTargetKind, R};
    use disc_os_ffi::audio_desktop::{
        self as pipewire, AudioDeviceInfo, DesktopCapture, DeviceKind,
    };

    /// List every PipeWire monitor and application output.
    pub fn enumerate() -> R<Vec<Device>> {
        pipewire::enumerate().map(|infos| infos.into_iter().map(from_info).collect())
    }

    fn from_info(info: AudioDeviceInfo) -> Device {
        Device {
            id: info.node_id.to_string(),
            name: info.name,
            description: info.description,
            kind: match info.kind {
                DeviceKind::Monitor => "monitor".to_string(),
                DeviceKind::Application => "application".to_string(),
            },
            application: info.application,
            process_id: info.process_id.map(|pid| pid.to_string()),
            sample_rate: info.sample_rate,
            channels: info.channels,
            bits_per_sample: 32,
            channel_mask: 0,
            is_default: info.is_default,
        }
    }

    fn strip_selector_prefix<'a>(
        raw: &'a str,
        kind: SourceTargetKind,
    ) -> (&'a str, SourceTargetKind) {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed
            .strip_prefix("app_audio:")
            .or_else(|| trimmed.strip_prefix("application_audio:"))
        {
            (rest.trim(), SourceTargetKind::Application)
        } else if let Some(rest) = trimmed.strip_prefix("audio_output:") {
            (rest.trim(), SourceTargetKind::Monitor)
        } else if trimmed.eq_ignore_ascii_case("app_audio")
            || trimmed.eq_ignore_ascii_case("application_audio")
        {
            ("", SourceTargetKind::Application)
        } else if trimmed.eq_ignore_ascii_case("audio_output") {
            ("", SourceTargetKind::Monitor)
        } else {
            (trimmed, kind)
        }
    }

    fn kind_matches(dev: &Device, target_kind: SourceTargetKind) -> bool {
        match target_kind {
            SourceTargetKind::Any => true,
            SourceTargetKind::Monitor => dev.kind == "monitor",
            SourceTargetKind::Application => dev.kind == "application",
        }
    }

    /// Resolve a selector to the node ids to tap. `None` (or `"default"`)
    /// follows the default monitor device; a numeric id taps that exact node; a
    /// name matches the first device with that name, description, or application.
    pub fn resolve_nodes(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
    ) -> R<Vec<u32>> {
        let (dev_sel, kind_after_dev) = match device.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let (s, k) = strip_selector_prefix(raw, target_kind);
                (Some(s), k)
            }
            None => (None, target_kind),
        };
        let (name_sel, eff_kind) = match device_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let (s, k) = strip_selector_prefix(raw, kind_after_dev);
                (Some(s), k)
            }
            None => (None, kind_after_dev),
        };

        let explicit = dev_sel
            .filter(|s| !s.is_empty())
            .or_else(|| name_sel.filter(|s| !s.is_empty()));

        if eff_kind == SourceTargetKind::Application {
            let Some(sel) = explicit.filter(|s| !s.eq_ignore_ascii_case("default")) else {
                return Err(
                    "application audio capture requires a target application name, process id, or node id"
                        .into(),
                );
            };
            let devices = enumerate()?;
            let app_devices: Vec<&Device> = devices
                .iter()
                .filter(|d| kind_matches(d, SourceTargetKind::Application))
                .collect();
            if let Some(found) = app_devices.iter().find(|d| {
                d.id == sel
                    || d.process_id.as_deref() == Some(sel)
                    || d.name == sel
                    || d.description == sel
                    || d.application.as_deref() == Some(sel)
                    || d.name.eq_ignore_ascii_case(sel)
                    || d.description.eq_ignore_ascii_case(sel)
                    || d.application
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(sel))
            }) {
                return Ok(vec![found
                    .id
                    .parse()
                    .map_err(|_| "bad node id".to_string())?]);
            }
            return Err(format!("no application audio source matching {sel}"));
        }

        if let Some(id) = dev_sel.filter(|s| !s.is_empty()) {
            if !id.eq_ignore_ascii_case("default") {
                if let Ok(node) = id.parse::<u32>() {
                    return Ok(vec![node]);
                }
                let devices = enumerate()?;
                if let Some(found) =
                    devices
                        .iter()
                        .filter(|d| kind_matches(d, eff_kind))
                        .find(|d| {
                            d.id == id
                                || d.process_id.as_deref() == Some(id)
                                || d.name == id
                                || d.description == id
                                || d.application.as_deref() == Some(id)
                                || d.name.eq_ignore_ascii_case(id)
                                || d.description.eq_ignore_ascii_case(id)
                                || d.application
                                    .as_deref()
                                    .is_some_and(|a| a.eq_ignore_ascii_case(id))
                        })
                {
                    return Ok(vec![found
                        .id
                        .parse()
                        .map_err(|_| "bad node id".to_string())?]);
                }
                return Err(format!("no desktop audio device matching {id}"));
            }
        }
        let devices = enumerate()?;
        if let Some(name) = name_sel.filter(|s| !s.is_empty()) {
            if !name.eq_ignore_ascii_case("default") {
                if let Some(found) =
                    devices
                        .iter()
                        .filter(|d| kind_matches(d, eff_kind))
                        .find(|d| {
                            d.name == name
                                || d.description == name
                                || d.application.as_deref() == Some(name)
                                || d.name.eq_ignore_ascii_case(name)
                                || d.description.eq_ignore_ascii_case(name)
                                || d.application
                                    .as_deref()
                                    .is_some_and(|a| a.eq_ignore_ascii_case(name))
                        })
                {
                    return Ok(vec![found
                        .id
                        .parse()
                        .map_err(|_| "bad node id".to_string())?]);
                }
                return Err(format!("no desktop audio device named {name}"));
            }
        }
        let default = devices
            .iter()
            .find(|d| d.is_default && d.kind == "monitor")
            .or_else(|| devices.iter().find(|d| d.is_default))
            .or_else(|| devices.iter().find(|d| d.kind == "monitor"))
            .ok_or("no default desktop audio device")?;
        Ok(vec![default
            .id
            .parse()
            .map_err(|_| "bad node id".to_string())?])
    }

    /// Open a capture on the selected node ids.
    pub fn open_source(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
        sample_limit: Option<usize>,
    ) -> R<Box<dyn CaptureSource>> {
        open_source_with_format(device, device_name, target_kind, sample_limit, 0, 0)
    }

    /// Open a capture on the selected node ids (format hint ignored on PipeWire,
    /// which always preserves the native graph format).
    pub fn open_source_with_format(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
        sample_limit: Option<usize>,
        _requested_channels: u16,
        _requested_sample_rate: u32,
    ) -> R<Box<dyn CaptureSource>> {
        let node_ids = resolve_nodes(device, device_name, target_kind)?;
        let capture = DesktopCapture::open(&node_ids, sample_limit)?;
        Ok(Box::new(PipeWireSource { capture }))
    }

    struct PipeWireSource {
        capture: DesktopCapture,
    }

    impl CaptureSource for PipeWireSource {
        fn read(&self) -> Result<Vec<f32>, String> {
            self.capture.read()
        }
        fn frames_captured(&self) -> u64 {
            self.capture.frames_captured()
        }
        fn is_running(&self) -> bool {
            self.capture.is_running()
        }
        fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }
        fn channels(&self) -> u16 {
            self.capture.channels()
        }
        fn describe(&self) -> String {
            format!(
                "pipewire desktop audio loopback ({} ch @ {} Hz)",
                self.capture.channels(),
                self.capture.sample_rate()
            )
        }
        fn queue_limit_samples(&self) -> Option<usize> {
            self.capture.queue_limit_samples()
        }
        fn set_queue_limit_samples(&self, limit: Option<usize>) {
            self.capture.set_queue_limit_samples(limit);
        }
        fn queued_memory_bytes(&self) -> u64 {
            self.capture.queued_memory_bytes()
        }
        fn peak_memory_bytes(&self) -> u64 {
            self.capture.peak_memory_bytes()
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{CaptureSource, Device, SourceTargetKind, R};
    use disc_os_ffi::capture_win::{WasapiApplicationSession, WasapiLoopback, WasapiRenderDevice};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    /// List every capturable Windows desktop audio source: active WASAPI render
    /// endpoints (`kind: "monitor"`, default first) plus active/idle per-process
    /// application audio sessions (`kind: "application"`, `id: "pid:<pid>"`).
    pub fn enumerate() -> R<Vec<Device>> {
        let mut devices: Vec<Device> = disc_os_ffi::capture_win::wasapi_render_devices()?
            .into_iter()
            .map(from_endpoint)
            .collect();
        if let Ok(sessions) = disc_os_ffi::capture_win::wasapi_application_sessions() {
            devices.extend(sessions.into_iter().map(from_session));
        }
        Ok(devices)
    }

    fn from_endpoint(endpoint: WasapiRenderDevice) -> Device {
        Device {
            id: endpoint.id,
            name: endpoint.name.clone(),
            description: endpoint.name,
            kind: "monitor".to_string(),
            application: None,
            process_id: None,
            sample_rate: endpoint.sample_rate,
            channels: endpoint.channels,
            bits_per_sample: endpoint.bits_per_sample,
            channel_mask: endpoint.channel_mask,
            is_default: endpoint.is_default,
        }
    }

    fn from_session(session: WasapiApplicationSession) -> Device {
        Device {
            id: format!("pid:{}", session.process_id),
            name: session.name.clone(),
            description: session.name,
            kind: "application".to_string(),
            application: Some(session.application),
            process_id: Some(session.process_id.to_string()),
            sample_rate: session.sample_rate,
            channels: session.channels,
            bits_per_sample: session.bits_per_sample,
            channel_mask: session.channel_mask,
            is_default: false,
        }
    }

    enum ResolvedTarget {
        DefaultMonitor,
        Monitor {
            id: String,
            label: String,
        },
        Process {
            pid: u32,
            label: String,
            include_tree: bool,
        },
    }

    fn strip_selector_prefix<'a>(
        raw: &'a str,
        kind: SourceTargetKind,
    ) -> (&'a str, SourceTargetKind) {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed
            .strip_prefix("app_audio:")
            .or_else(|| trimmed.strip_prefix("application_audio:"))
        {
            (rest.trim(), SourceTargetKind::Application)
        } else if let Some(rest) = trimmed.strip_prefix("audio_output:") {
            (rest.trim(), SourceTargetKind::Monitor)
        } else if trimmed.eq_ignore_ascii_case("app_audio")
            || trimmed.eq_ignore_ascii_case("application_audio")
        {
            ("", SourceTargetKind::Application)
        } else if trimmed.eq_ignore_ascii_case("audio_output") {
            ("", SourceTargetKind::Monitor)
        } else {
            (trimmed, kind)
        }
    }

    fn parse_pid_selector(sel: &str) -> Option<(u32, bool)> {
        let lower = sel.trim().to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("pid-exclude:") {
            return rest.trim().parse::<u32>().ok().map(|pid| (pid, false));
        }
        if let Some(rest) = lower.strip_prefix("pid:") {
            return rest.trim().parse::<u32>().ok().map(|pid| (pid, true));
        }
        None
    }

    fn matches_app_name(dev: &Device, query: &str) -> bool {
        let q = query.trim();
        let q_no_exe = q
            .strip_suffix(".exe")
            .or_else(|| q.strip_suffix(".EXE"))
            .unwrap_or(q);
        dev.id.eq_ignore_ascii_case(q)
            || dev.process_id.as_deref() == Some(q)
            || dev.name == q
            || dev.name.eq_ignore_ascii_case(q)
            || dev
                .application
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case(q) || a.eq_ignore_ascii_case(q_no_exe))
    }

    /// Resolve a Windows monitor endpoint or per-process application target.
    fn resolve_target(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
    ) -> R<ResolvedTarget> {
        let (dev_sel, kind_after_dev) = match device.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let (s, k) = strip_selector_prefix(raw, target_kind);
                (Some(s), k)
            }
            None => (None, target_kind),
        };
        let (name_sel, eff_kind) = match device_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => {
                let (s, k) = strip_selector_prefix(raw, kind_after_dev);
                (Some(s), k)
            }
            None => (None, kind_after_dev),
        };

        let primary = dev_sel
            .filter(|s| !s.is_empty())
            .or_else(|| name_sel.filter(|s| !s.is_empty()));

        // Explicit application-audio targeting (kind="application" or "app_audio:" prefix).
        if eff_kind == SourceTargetKind::Application {
            let Some(sel) = primary.filter(|s| !s.eq_ignore_ascii_case("default")) else {
                return Err(
                    "Windows application audio capture requires a process id (pid:<pid>) or application name"
                        .into(),
                );
            };
            if let Some((pid, include_tree)) = parse_pid_selector(sel) {
                return Ok(ResolvedTarget::Process {
                    pid,
                    label: format!("PID {pid}"),
                    include_tree,
                });
            }
            if let Ok(pid) = sel.parse::<u32>() {
                return Ok(ResolvedTarget::Process {
                    pid,
                    label: format!("PID {pid}"),
                    include_tree: true,
                });
            }
            let devices = enumerate()?;
            if let Some(found) = devices
                .iter()
                .filter(|d| d.kind == "application")
                .find(|d| matches_app_name(d, sel))
            {
                let pid = found
                    .process_id
                    .as_deref()
                    .and_then(|p| p.parse::<u32>().ok())
                    .ok_or_else(|| {
                        format!("application audio source {} has no process id", found.name)
                    })?;
                return Ok(ResolvedTarget::Process {
                    pid,
                    label: found.name.clone(),
                    include_tree: true,
                });
            }
            return Err(format!(
                "no Windows application audio source matching {sel}"
            ));
        }

        let Some(sel) = primary else {
            return Ok(ResolvedTarget::DefaultMonitor);
        };
        if sel.eq_ignore_ascii_case("default") {
            return Ok(ResolvedTarget::DefaultMonitor);
        }

        // Explicit pid:<u32> / pid-exclude:<u32> selector.
        if let Some((pid, include_tree)) = parse_pid_selector(sel) {
            if eff_kind == SourceTargetKind::Monitor {
                return Err(format!(
                    "selector {sel} targets a Windows process, not a monitor endpoint"
                ));
            }
            return Ok(ResolvedTarget::Process {
                pid,
                label: format!("PID {pid}"),
                include_tree,
            });
        }

        // Match against enumerated monitors (and application sessions when kind is Any).
        if let Ok(devices) = enumerate() {
            if let Some(found) = devices.iter().find(|d| {
                d.kind == "monitor"
                    && (d.id == sel || d.name == sel || d.name.eq_ignore_ascii_case(sel))
            }) {
                return Ok(ResolvedTarget::Monitor {
                    id: found.id.clone(),
                    label: found.name.clone(),
                });
            }
            if eff_kind == SourceTargetKind::Any {
                if let Some(found) = devices
                    .iter()
                    .filter(|d| d.kind == "application")
                    .find(|d| matches_app_name(d, sel))
                {
                    let pid = found
                        .process_id
                        .as_deref()
                        .and_then(|p| p.parse::<u32>().ok())
                        .ok_or_else(|| {
                            format!("application audio source {} has no process id", found.name)
                        })?;
                    return Ok(ResolvedTarget::Process {
                        pid,
                        label: found.name.clone(),
                        include_tree: true,
                    });
                }
            }
        }

        // Allow direct WASAPI endpoint IDs (e.g. "{0.0.0.00000000}.{...}") to pass
        // straight to IMMDeviceEnumerator::GetDevice so the real OS error surfaces.
        if sel.starts_with('{') {
            return Ok(ResolvedTarget::Monitor {
                id: sel.to_string(),
                label: sel.to_string(),
            });
        }

        Err(format!("no Windows desktop audio source matching {sel}"))
    }

    /// Open a capture on the selected render endpoint or Windows process.
    pub fn open_source(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
        sample_limit: Option<usize>,
    ) -> R<Box<dyn CaptureSource>> {
        open_source_with_format(device, device_name, target_kind, sample_limit, 0, 0)
    }

    /// Open a capture on the selected render endpoint or Windows process,
    /// forwarding non-zero channel/rate hints to `WasapiLoopback::open_process_with_format`.
    pub fn open_source_with_format(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
        sample_limit: Option<usize>,
        requested_channels: u16,
        requested_sample_rate: u32,
    ) -> R<Box<dyn CaptureSource>> {
        let (loopback, label, target_pid) = match resolve_target(device, device_name, target_kind)?
        {
            ResolvedTarget::Monitor { id, label } => {
                (WasapiLoopback::open_device_result(&id)?, label, None)
            }
            ResolvedTarget::Process {
                pid,
                label,
                include_tree,
            } => (
                WasapiLoopback::open_process_with_format(
                    pid,
                    include_tree,
                    requested_channels,
                    requested_sample_rate,
                )?,
                label,
                Some(pid),
            ),
            ResolvedTarget::DefaultMonitor => {
                let default_name = enumerate()
                    .ok()
                    .and_then(|list| list.into_iter().find(|d| d.is_default))
                    .map(|d| d.name)
                    .unwrap_or_else(|| "Default".to_string());
                (WasapiLoopback::open_result()?, default_name, None)
            }
        };
        Ok(Box::new(WasapiSource {
            loopback,
            label,
            target_pid,
            sample_limit: AtomicUsize::new(sample_limit.unwrap_or(0)),
            frames_captured: AtomicU64::new(0),
            running: AtomicBool::new(true),
        }))
    }

    struct WasapiSource {
        loopback: WasapiLoopback,
        label: String,
        target_pid: Option<u32>,
        /// `0` means unlimited; positive value is the maximum interleaved sample count per drain.
        sample_limit: AtomicUsize,
        frames_captured: AtomicU64,
        running: AtomicBool,
    }

    // SAFETY: the session's capture worker thread exclusively owns the loopback
    // client and its COM interface pointers for the lifetime of the session.
    unsafe impl Send for WasapiSource {}

    impl CaptureSource for WasapiSource {
        fn read(&self) -> Result<Vec<f32>, String> {
            // `read_native_f32` drains WASAPI into a fresh Vec whose ownership
            // transfers directly to the caller; `WasapiSource` retains no
            // separate internal sample queue, so `queued_memory_bytes()` stays
            // 0 and the returned Vec is counted once by the capture loop.
            let samples = self.loopback.try_read_native_f32().inspect_err(|_| {
                self.running.store(false, Ordering::Release);
            })?;
            let limit = self.sample_limit.load(Ordering::Acquire);
            if limit > 0 && samples.len() > limit {
                self.running.store(false, Ordering::Release);
                return Err(
                    "desktop audio queue overflow: the reader fell behind the capture budget"
                        .to_string(),
                );
            }
            let ch = usize::from(self.loopback.channels().max(1));
            self.frames_captured
                .fetch_add((samples.len() / ch) as u64, Ordering::Relaxed);
            Ok(samples)
        }
        fn frames_captured(&self) -> u64 {
            self.frames_captured.load(Ordering::Relaxed)
        }
        fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }
        fn sample_rate(&self) -> u32 {
            self.loopback.sample_rate()
        }
        fn channels(&self) -> u16 {
            self.loopback.channels()
        }
        fn describe(&self) -> String {
            if let Some(pid) = self.target_pid {
                format!(
                    "wasapi application audio loopback ({}, PID {}, {} ch @ {} Hz)",
                    self.label,
                    pid,
                    self.loopback.channels(),
                    self.loopback.sample_rate()
                )
            } else {
                format!(
                    "wasapi desktop audio loopback ({}, {} ch @ {} Hz)",
                    self.label,
                    self.loopback.channels(),
                    self.loopback.sample_rate()
                )
            }
        }
        fn queue_limit_samples(&self) -> Option<usize> {
            match self.sample_limit.load(Ordering::Acquire) {
                0 => None,
                n => Some(n),
            }
        }
        fn set_queue_limit_samples(&self, limit: Option<usize>) {
            let encoded = limit
                .map(|n| n.max(usize::from(self.loopback.channels().max(1))))
                .unwrap_or(0);
            self.sample_limit.store(encoded, Ordering::Release);
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use super::{CaptureSource, Device, SourceTargetKind, R};

    pub fn enumerate() -> R<Vec<Device>> {
        Err("desktop audio loopback is supported on Linux (PipeWire) and Windows (WASAPI)".into())
    }

    pub fn open_source(
        _device: Option<&str>,
        _device_name: Option<&str>,
        _target_kind: SourceTargetKind,
        _sample_limit: Option<usize>,
    ) -> R<Box<dyn CaptureSource>> {
        Err("desktop audio loopback is supported on Linux (PipeWire) and Windows (WASAPI)".into())
    }

    pub fn open_source_with_format(
        device: Option<&str>,
        device_name: Option<&str>,
        target_kind: SourceTargetKind,
        sample_limit: Option<usize>,
        _requested_channels: u16,
        _requested_sample_rate: u32,
    ) -> R<Box<dyn CaptureSource>> {
        open_source(device, device_name, target_kind, sample_limit)
    }
}

/// List every capturable desktop audio source on this machine.
pub fn list_devices() -> R<Vec<Device>> {
    platform::enumerate()
}

/// Open a capture on the selected device. `device` is an id, `device_name` a
/// name, and neither follows the system default output.
pub fn open_source(
    device: Option<&str>,
    device_name: Option<&str>,
    sample_limit: Option<usize>,
) -> R<Box<dyn CaptureSource>> {
    platform::open_source(device, device_name, SourceTargetKind::Any, sample_limit)
}

/// Open a capture on the selected monitor or application source and apply the
/// resolved queue budget derived from the opened source's **actual** native
/// sample rate and channel count (never a pre-open 48 kHz stereo guess).
pub fn open_source_with_budget(
    device: Option<&str>,
    device_name: Option<&str>,
    target_kind: SourceTargetKind,
    queue_limit_ms: Option<u64>,
    mode_override: Option<ResourceMode>,
) -> R<Box<dyn CaptureSource>> {
    open_source_with_budget_and_format(
        device,
        device_name,
        target_kind,
        queue_limit_ms,
        mode_override,
        0,
        0,
    )
}

/// Open a capture on the selected monitor or application source with an optional
/// preferred channel count and sample rate (used by Windows per-process loopback
/// when requesting multichannel capture directly from WASAPI) and apply the
/// resolved queue budget derived from the opened source's actual format.
pub fn open_source_with_budget_and_format(
    device: Option<&str>,
    device_name: Option<&str>,
    target_kind: SourceTargetKind,
    queue_limit_ms: Option<u64>,
    mode_override: Option<ResourceMode>,
    requested_channels: u16,
    requested_sample_rate: u32,
) -> R<Box<dyn CaptureSource>> {
    let source = platform::open_source_with_format(
        device,
        device_name,
        target_kind,
        None,
        requested_channels,
        requested_sample_rate,
    )?;
    let (_, actual_limit) = resolve_queue_limit_samples(
        source.sample_rate().max(1),
        source.channels().max(1),
        queue_limit_ms,
        mode_override,
    );
    source.set_queue_limit_samples(actual_limit);
    Ok(source)
}

/// Resample interleaved audio to a new rate with linear interpolation.
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32, channels: usize) -> Vec<f32> {
    if from_rate == to_rate || from_rate == 0 || channels == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let in_frames = samples.len() / channels;
    let ratio = to_rate as f64 / from_rate as f64;
    let out_frames = ((in_frames as f64) * ratio).round().max(0.0) as usize;
    let mut out = Vec::with_capacity(out_frames * channels);
    for frame in 0..out_frames {
        let position = (frame as f64) / ratio;
        let base = (position.floor() as usize).min(in_frames.saturating_sub(1));
        let next = (base + 1).min(in_frames.saturating_sub(1));
        let frac = (position - base as f64) as f32;
        for channel in 0..channels {
            let a = samples[base * channels + channel];
            let b = samples[next * channels + channel];
            out.push(a + (b - a) * frac);
        }
    }
    out
}

/// Stateful streaming linear resampler that maintains fractional phase across
/// consecutive audio chunks without introducing clicks at chunk boundaries.
pub struct StreamingResampler {
    from_rate: u32,
    to_rate: u32,
    channels: usize,
    // Position in units of 1/to_rate input frames, relative to the next block.
    phase: i64,
    prev_frame: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(from_rate: u32, to_rate: u32, channels: usize) -> Self {
        Self {
            from_rate: from_rate.max(1),
            to_rate: to_rate.max(1),
            channels: channels.max(1),
            phase: 0,
            prev_frame: vec![0.0; channels.max(1)],
        }
    }

    /// Process one interleaved input chunk at `from_rate` and emit interleaved
    /// output samples at `to_rate`.
    pub fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        let ch = self.channels;
        if samples.len() < ch {
            return Vec::new();
        }
        if self.from_rate == self.to_rate {
            let usable = (samples.len() / ch) * ch;
            return samples[..usable].to_vec();
        }
        let rate = i64::from(self.to_rate);
        let step = i64::from(self.from_rate);
        let mut out = Vec::new();
        // Wait for the right-hand sample instead of duplicating each packet's
        // last frame. Integer phase keeps the clock independent of packet size.
        for frame in samples.chunks_exact(ch) {
            while self.phase <= 0 {
                if self.phase == 0 {
                    out.extend_from_slice(frame);
                } else {
                    let fraction = (rate + self.phase) as f32 / rate as f32;
                    for (&left, &right) in self.prev_frame.iter().zip(frame) {
                        out.push(left + (right - left) * fraction);
                    }
                }
                self.phase += step;
            }
            self.phase -= rate;
            self.prev_frame.copy_from_slice(frame);
        }
        out
    }

    /// Extend only the final sample to the end of a finite stream.
    pub fn finish(&mut self) -> Vec<f32> {
        let mut tail = Vec::new();
        while self.phase < 0 {
            tail.extend_from_slice(&self.prev_frame);
            self.phase += i64::from(self.from_rate);
        }
        tail
    }
}

/// Convert interleaved audio between channel layouts. A downmix averages the
/// source channels that map to each output channel; an upmix repeats the
/// nearest source channel.
pub fn convert_channels(samples: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let frames = samples.len() / from;
    let mut out = Vec::with_capacity(frames * to);
    for frame in 0..frames {
        let source = &samples[frame * from..(frame + 1) * from];
        for channel in 0..to {
            let start = (channel * from) / to;
            let end = (((channel + 1) * from) / to).max(start + 1).min(from);
            let sum: f32 = source[start..end].iter().sum();
            out.push(sum / (end - start) as f32);
        }
    }
    out
}

/// Convert interleaved audio to a target sample rate and channel layout.
pub fn convert(
    samples: &[f32],
    src_rate: u32,
    src_channels: usize,
    dst_rate: u32,
    dst_channels: usize,
) -> Vec<f32> {
    let resampled = resample(samples, src_rate, dst_rate, src_channels);
    convert_channels(&resampled, src_channels, dst_channels)
}

/// Shift interleaved audio by a sync offset. A positive offset delays the
/// audio by prepending silence; a negative offset advances it by cutting the
/// leading frames that would have played before the start of the mix.
pub fn apply_sync_offset(samples: &[f32], offset_ms: f64, rate: u32, channels: usize) -> Vec<f32> {
    if offset_ms == 0.0 || channels == 0 {
        return samples.to_vec();
    }
    let offset = ((offset_ms / 1_000.0) * rate as f64).round() as i64 * channels as i64;
    if offset >= 0 {
        let mut out = vec![0.0; offset as usize];
        out.extend_from_slice(samples);
        out
    } else {
        let cut = (-offset) as usize;
        samples.get(cut..).unwrap_or(&[]).to_vec()
    }
}

/// The settings of one desktop audio capture.
#[derive(Clone, Debug)]
pub struct CaptureRequest {
    /// The file the captured audio is written to.
    pub output: PathBuf,
    /// Target sample rate in Hz (`0` = preserve source native sample rate).
    pub sample_rate: u32,
    /// Target channel count (`0` = preserve source native channel count).
    pub channels: u16,
    /// When `true`, preserve the source's native sample rate and channel count.
    pub native_format: bool,
    /// The written sample width: 16, 24 or 32 bits.
    pub bit_depth: u16,
    /// The sync offset applied to the audio, in milliseconds.
    pub sync_offset_ms: f64,
    /// The label the session registry shows.
    pub label: String,
    /// Optional capture queue budget in milliseconds (`Some(0)` = uncapped,
    /// `None` = follow configured resource mode where YOLO is uncapped).
    pub queue_limit_ms: Option<u64>,
    /// Optional streaming chunk size in frames (`None` = follow resource mode).
    pub chunk_frames: Option<usize>,
    /// Optional disk write buffer size in bytes (`None` = follow resource mode).
    pub write_buffer_bytes: Option<usize>,
    /// Idle poll interval in milliseconds.
    pub poll_interval_ms: u64,
    /// Optional per-capture resource mode override (`None` = active global mode).
    pub resource_mode: Option<ResourceMode>,
    /// Output container format (`Auto` upgrades to RF64 above 4 GiB).
    pub wav_format: WavFormatMode,
}

impl CaptureRequest {
    /// Construct a request with sensible defaults for programmatic/test callers.
    pub fn simple(
        output: PathBuf,
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
        sync_offset_ms: f64,
        label: impl Into<String>,
    ) -> Self {
        Self {
            output,
            sample_rate,
            channels,
            native_format: false,
            bit_depth,
            sync_offset_ms,
            label: label.into(),
            queue_limit_ms: None,
            chunk_frames: None,
            write_buffer_bytes: None,
            poll_interval_ms: DEFAULT_POLL_INTERVAL_MS,
            resource_mode: None,
            wav_format: WavFormatMode::Auto,
        }
    }

    fn from_input(input: &Value, output: PathBuf) -> R<Self> {
        let native_format = flag(input, "native_format", false)?;
        let raw_rate = optional_number(input, "sample_rate")?;
        let raw_channels = optional_number(input, "channels")?;
        let sample_rate = match raw_rate {
            Some(0) => 0,
            Some(r) => {
                u32::try_from(r).map_err(|_| format!("sample_rate exceeds u32 range: {r}"))?
            }
            None => {
                if native_format {
                    0
                } else {
                    NATIVE_SAMPLE_RATE
                }
            }
        };
        let channels = match raw_channels {
            Some(0) => 0,
            Some(c) => u16::try_from(c).map_err(|_| format!("channels exceeds u16 range: {c}"))?,
            None => {
                if native_format {
                    0
                } else {
                    NATIVE_CHANNELS
                }
            }
        };
        let bit_depth = number(input, "bit_depth", 16u64)?;
        if !matches!(bit_depth, 16 | 24 | 32) {
            return Err(format!("bit_depth must be 16, 24 or 32, found {bit_depth}"));
        }
        let sync_offset_ms = floating(input, "sync_offset_ms", 0.0)?;
        if !sync_offset_ms.is_finite() {
            return Err("sync_offset_ms must be finite".into());
        }
        let label = text(input, "label")?.unwrap_or("desktop-audio").to_string();
        let queue_limit_ms = optional_number(input, "queue_limit_ms")?;
        let chunk_frames = match optional_number(input, "chunk_frames")? {
            Some(0) => return Err("chunk_frames must be at least 1".into()),
            Some(v) => Some(usize::try_from(v).map_err(|_| format!("chunk_frames overflow: {v}"))?),
            None => None,
        };
        let write_buffer_bytes = match optional_number(input, "write_buffer_bytes")? {
            Some(0) => return Err("write_buffer_bytes must be positive".into()),
            Some(v) => {
                Some(usize::try_from(v).map_err(|_| format!("write_buffer_bytes overflow: {v}"))?)
            }
            None => None,
        };
        let poll_interval_ms = number(input, "poll_interval_ms", DEFAULT_POLL_INTERVAL_MS)?;
        let resource_mode = match text(input, "resource_mode")? {
            None => None,
            Some(raw) if raw.trim().is_empty() || raw.trim().eq_ignore_ascii_case("auto") => None,
            Some(raw) => Some(ResourceMode::parse(raw).ok_or_else(|| {
                format!("resource_mode must be auto, standard, performance or yolo, found {raw}")
            })?),
        };
        let wav_format = match text(input, "wav_format")? {
            None => WavFormatMode::Auto,
            Some(raw) => WavFormatMode::parse(raw)?,
        };
        Ok(Self {
            output,
            sample_rate,
            channels,
            native_format,
            bit_depth: bit_depth as u16,
            sync_offset_ms,
            label,
            queue_limit_ms,
            chunk_frames,
            write_buffer_bytes,
            poll_interval_ms,
            resource_mode,
            wav_format,
        })
    }

    fn effective_rate(&self, src_rate: u32) -> u32 {
        if self.native_format || self.sample_rate == 0 {
            src_rate.max(1)
        } else {
            self.sample_rate
        }
    }

    fn effective_channels(&self, src_channels: u16) -> u16 {
        if self.native_format || self.channels == 0 {
            src_channels.max(1)
        } else {
            self.channels
        }
    }
}

/// The outcome of one completed or active capture.
#[derive(Clone, Debug)]
pub struct CaptureReport {
    pub label: String,
    pub output: PathBuf,
    pub source: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub native_sample_rate: u32,
    pub native_channels: u16,
    pub bit_depth: u16,
    pub sync_offset_ms: f64,
    pub frames: u64,
    pub duration_ms: u64,
    pub peak: f32,
    pub bytes: u64,
    pub wav_format: String,
    pub resource_mode: String,
    pub queue_limit_samples: Option<usize>,
    pub queue_unlimited: bool,
    pub peak_memory_bytes: u64,
    pub reserved_memory_bytes: u64,
    pub running: bool,
    pub error: Option<String>,
}

impl CaptureReport {
    fn to_json(&self) -> Value {
        json!({
            "label": self.label,
            "output": self.output.display().to_string(),
            "source": self.source,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "native_sample_rate": self.native_sample_rate,
            "native_channels": self.native_channels,
            "bit_depth": self.bit_depth,
            "sync_offset_ms": self.sync_offset_ms,
            "frames": self.frames,
            "duration_ms": self.duration_ms,
            "peak": self.peak,
            "bytes": self.bytes,
            "wav_format": self.wav_format,
            "resource_mode": self.resource_mode,
            "queue_limit_samples": self.queue_limit_samples,
            "queue_unlimited": self.queue_unlimited,
            "peak_memory_bytes": self.peak_memory_bytes,
            "reserved_memory_bytes": self.reserved_memory_bytes,
            "running": self.running,
            "error": self.error,
        })
    }
}

/// Live atomic counters updated as a streaming capture writes chunks to disk.
#[derive(Default)]
pub struct CaptureProgress {
    pub frames_written: AtomicU64,
    pub bytes_written: AtomicU64,
    pub peak_bits: AtomicU32,
    pub current_memory_bytes: AtomicU64,
    pub peak_memory_bytes: AtomicU64,
    pub reserved_memory_bytes: AtomicU64,
}

impl CaptureProgress {
    fn record(&self, frames: u64, bytes: u64, peak: f32) {
        self.frames_written.store(frames, Ordering::Relaxed);
        self.bytes_written.store(bytes, Ordering::Relaxed);
        self.peak_bits.store(peak.to_bits(), Ordering::Relaxed);
    }

    fn record_memory(&self, current_bytes: u64, peak_bytes: u64, reserved_bytes: u64) {
        self.current_memory_bytes
            .store(current_bytes, Ordering::Relaxed);
        self.peak_memory_bytes
            .fetch_max(peak_bytes.max(current_bytes), Ordering::Relaxed);
        self.reserved_memory_bytes
            .store(reserved_bytes, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u64, u64, f32, u64, u64, u64) {
        (
            self.frames_written.load(Ordering::Relaxed),
            self.bytes_written.load(Ordering::Relaxed),
            f32::from_bits(self.peak_bits.load(Ordering::Relaxed)),
            self.current_memory_bytes.load(Ordering::Relaxed),
            self.peak_memory_bytes.load(Ordering::Relaxed),
            self.reserved_memory_bytes.load(Ordering::Relaxed),
        )
    }
}

fn format_params(bit_depth: u16) -> R<(u16, usize)> {
    match bit_depth {
        16 => Ok((1u16, 2usize)),
        24 => Ok((1u16, 3usize)),
        32 => Ok((3u16, 4usize)),
        other => Err(format!("bit_depth must be 16, 24 or 32, found {other}")),
    }
}

fn encode_pcm_chunk(samples: &[f32], bit_depth: u16, scratch: &mut Vec<u8>) -> R<()> {
    scratch.clear();
    let bps = match bit_depth {
        16 => 2,
        24 => 3,
        _ => 4,
    };
    let bytes = samples
        .len()
        .checked_mul(bps)
        .ok_or("PCM packet size overflow")?;
    scratch
        .try_reserve_exact(bytes)
        .map_err(|e| format!("PCM packet: {e}"))?;
    match bit_depth {
        16 => {
            for &sample in samples {
                let value = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                scratch.extend_from_slice(&value.to_le_bytes());
            }
        }
        24 => {
            for &sample in samples {
                let value = (sample.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
                scratch.push((value & 0xff) as u8);
                scratch.push(((value >> 8) & 0xff) as u8);
                scratch.push(((value >> 16) & 0xff) as u8);
            }
        }
        _ => {
            for &sample in samples {
                scratch.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }
    Ok(())
}

// The write buffer is user-sized, including in uncapped mode. Reserve it
// fallibly so an impossible request cannot abort unrelated live sessions.
struct WaveBuffer {
    file: File,
    bytes: Vec<u8>,
}

impl WaveBuffer {
    fn new(file: File, capacity: usize) -> R<Self> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|e| format!("WAV write buffer: {e}"))?;
        Ok(Self { file, bytes })
    }

    fn write_all(&mut self, block: &[u8]) -> std::io::Result<()> {
        if block.len() > self.bytes.capacity() - self.bytes.len() {
            self.flush()?;
        }
        if block.len() >= self.bytes.capacity() {
            self.file.write_all(block)
        } else {
            self.bytes.extend_from_slice(block);
            Ok(())
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.write_all(&self.bytes)?;
        self.bytes.clear();
        Ok(())
    }
}

/// Keep the previous recording intact until the new header and data are complete.
/// The temporary file is created exclusively beside its destination for atomic rename.
struct PendingWave(PathBuf);

impl Drop for PendingWave {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

/// Streaming WAV / RF64 (EBU Tech 3306) disk writer.
///
/// Writes encoded PCM directly through a configurable buffer without
/// retaining audio samples in memory. In `Auto` mode it reserves a 36-byte
/// `JUNK` placeholder chunk at the head of the file so finalization patches
/// standard RIFF/WAVE headers for recordings under 4 GiB and upgrades in-place
/// to 64-bit RF64 (`ds64`) for recordings exceeding 4 GiB in O(1) time.
pub struct StreamingWavWriter {
    path: PathBuf,
    writer: WaveBuffer,
    sample_rate: u32,
    channels: u16,
    bit_depth: u16,
    format_tag: u16,
    bytes_per_sample: usize,
    mode: WavFormatMode,
    rf64_threshold_bytes: u64,
    data_bytes: u64,
    frames_written: u64,
    scratch: Vec<u8>,
    pending: PendingWave,
}

impl StreamingWavWriter {
    /// Open a streaming WAV/RF64 file with configurable buffer size and mode.
    pub fn create(
        path: &Path,
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
        mode: WavFormatMode,
        write_buffer_bytes: usize,
    ) -> R<Self> {
        Self::create_with_threshold(
            path,
            sample_rate,
            channels,
            bit_depth,
            mode,
            write_buffer_bytes,
            RIFF_MAX_PAYLOAD_BYTES,
        )
    }

    /// Open a streaming WAV/RF64 writer with an explicit RF64 promotion
    /// threshold (useful for deterministic large-file RF64 verification).
    pub fn create_with_threshold(
        path: &Path,
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
        mode: WavFormatMode,
        write_buffer_bytes: usize,
        rf64_threshold_bytes: u64,
    ) -> R<Self> {
        let (format_tag, bytes_per_sample) = format_params(bit_depth)?;
        if sample_rate == 0 {
            return Err("sample_rate must be positive".into());
        }
        if channels == 0 {
            return Err("channels must be positive".into());
        }
        let align = channels
            .checked_mul(bytes_per_sample as u16)
            .ok_or("Channel count exceeds the WAV block alignment field")?;
        sample_rate
            .checked_mul(u32::from(align))
            .ok_or("Sample rate and channel count exceed the WAV byte rate field")?;
        if write_buffer_bytes > isize::MAX as usize {
            return Err("WAV write buffer exceeds the address space".into());
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", path.display()))?;
            }
        }
        if path.file_name().is_none()
            || path.is_dir()
            || path.metadata().is_ok_and(|m| m.permissions().readonly())
        {
            return Err(format!("{} is not a writable audio file", path.display()));
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let (file, pending) = loop {
            let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
            let tmp = path.with_file_name(format!(
                ".desktop-audio-{}-{nonce}.part",
                std::process::id()
            ));
            match OpenOptions::new().create_new(true).write(true).open(&tmp) {
                Ok(file) => break (file, PendingWave(tmp)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        };
        let mut writer = WaveBuffer::new(file, write_buffer_bytes)?;
        let initial_header = Self::build_header(
            sample_rate,
            channels,
            bit_depth,
            format_tag,
            bytes_per_sample,
            mode,
            0,
            0,
            false,
        );
        writer
            .write_all(&initial_header)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            writer,
            sample_rate,
            channels,
            bit_depth,
            format_tag,
            bytes_per_sample,
            mode,
            rf64_threshold_bytes,
            data_bytes: 0,
            frames_written: 0,
            scratch: Vec::new(),
            pending,
        })
    }

    fn header_len(&self) -> u64 {
        match self.mode {
            WavFormatMode::Wav => 44,
            WavFormatMode::Auto | WavFormatMode::Rf64 => EXTENDED_WAV_HEADER_BYTES,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_header(
        sample_rate: u32,
        channels: u16,
        bit_depth: u16,
        format_tag: u16,
        bytes_per_sample: usize,
        mode: WavFormatMode,
        data_bytes: u64,
        frames: u64,
        use_rf64: bool,
    ) -> Vec<u8> {
        let block_align = channels * bytes_per_sample as u16;
        let byte_rate = sample_rate * u32::from(block_align);
        // RIFF includes the final word-alignment byte, the data chunk does not.
        let padded = data_bytes + (data_bytes & 1);
        let mut hdr = Vec::with_capacity(EXTENDED_WAV_HEADER_BYTES as usize);
        match mode {
            WavFormatMode::Wav => {
                let riff_size = (padded + 36).min(u32::MAX as u64) as u32;
                let data_size = data_bytes.min(u32::MAX as u64) as u32;
                hdr.extend_from_slice(b"RIFF");
                hdr.extend_from_slice(&riff_size.to_le_bytes());
                hdr.extend_from_slice(b"WAVE");
                hdr.extend_from_slice(b"fmt ");
                hdr.extend_from_slice(&16u32.to_le_bytes());
                hdr.extend_from_slice(&format_tag.to_le_bytes());
                hdr.extend_from_slice(&channels.to_le_bytes());
                hdr.extend_from_slice(&sample_rate.to_le_bytes());
                hdr.extend_from_slice(&byte_rate.to_le_bytes());
                hdr.extend_from_slice(&block_align.to_le_bytes());
                hdr.extend_from_slice(&bit_depth.to_le_bytes());
                hdr.extend_from_slice(b"data");
                hdr.extend_from_slice(&data_size.to_le_bytes());
            }
            WavFormatMode::Auto | WavFormatMode::Rf64 => {
                let riff_payload = (EXTENDED_WAV_HEADER_BYTES - 8).saturating_add(padded);
                if use_rf64 || mode == WavFormatMode::Rf64 {
                    hdr.extend_from_slice(b"RF64");
                    hdr.extend_from_slice(&u32::MAX.to_le_bytes());
                    hdr.extend_from_slice(b"WAVE");
                    hdr.extend_from_slice(b"ds64");
                    hdr.extend_from_slice(&DS64_CHUNK_PAYLOAD_SIZE.to_le_bytes());
                    hdr.extend_from_slice(&riff_payload.to_le_bytes());
                    hdr.extend_from_slice(&data_bytes.to_le_bytes());
                    hdr.extend_from_slice(&frames.to_le_bytes());
                    hdr.extend_from_slice(&0u32.to_le_bytes()); // tableLength
                } else {
                    hdr.extend_from_slice(b"RIFF");
                    hdr.extend_from_slice(&(riff_payload as u32).to_le_bytes());
                    hdr.extend_from_slice(b"WAVE");
                    hdr.extend_from_slice(b"JUNK");
                    hdr.extend_from_slice(&DS64_CHUNK_PAYLOAD_SIZE.to_le_bytes());
                    hdr.extend_from_slice(&[0u8; DS64_CHUNK_PAYLOAD_SIZE as usize]);
                }
                hdr.extend_from_slice(b"fmt ");
                hdr.extend_from_slice(&16u32.to_le_bytes());
                hdr.extend_from_slice(&format_tag.to_le_bytes());
                hdr.extend_from_slice(&channels.to_le_bytes());
                hdr.extend_from_slice(&sample_rate.to_le_bytes());
                hdr.extend_from_slice(&byte_rate.to_le_bytes());
                hdr.extend_from_slice(&block_align.to_le_bytes());
                hdr.extend_from_slice(&bit_depth.to_le_bytes());
                hdr.extend_from_slice(b"data");
                let data_field = if use_rf64 || mode == WavFormatMode::Rf64 {
                    u32::MAX
                } else {
                    data_bytes as u32
                };
                hdr.extend_from_slice(&data_field.to_le_bytes());
            }
        }
        hdr
    }

    /// Stream one interleaved float chunk to disk.
    pub fn write_samples(&mut self, samples: &[f32]) -> R<()> {
        let ch = usize::from(self.channels);
        if samples.len() % ch != 0 {
            return Err("WAV input ends in a partial frame".into());
        }
        let frames = samples.len() / ch;
        if frames == 0 {
            return Ok(());
        }
        let usable = &samples[..frames * ch];
        encode_pcm_chunk(usable, self.bit_depth, &mut self.scratch)?;
        let next_bytes = self
            .data_bytes
            .checked_add(self.scratch.len() as u64)
            .ok_or("WAV/RF64 byte counter overflow")?;
        if self.mode == WavFormatMode::Wav
            && next_bytes.saturating_add(36 + (next_bytes & 1)) > u32::MAX as u64
        {
            return Err(
                "standard 32-bit WAV cannot exceed 4 GiB; select wav_format=\"auto\" or \"rf64\""
                    .into(),
            );
        }
        self.writer
            .write_all(&self.scratch)
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        self.data_bytes = next_bytes;
        self.frames_written = self.frames_written.saturating_add(frames as u64);
        Ok(())
    }

    /// Stream `frames` of silence directly to disk in bounded chunks.
    pub fn write_silence_frames(&mut self, mut frames: u64, chunk_frames: usize) -> R<()> {
        let ch = usize::from(self.channels);
        let step = chunk_frames.max(1).min(frames as usize);
        let len = step.checked_mul(ch).ok_or("Silence buffer size overflow")?;
        let mut zeros = Vec::new();
        zeros
            .try_reserve_exact(len)
            .map_err(|e| format!("Silence buffer: {e}"))?;
        zeros.resize(len, 0.0f32);
        while frames > 0 {
            let take = (frames as usize).min(step);
            self.write_samples(&zeros[..take * ch])?;
            frames -= take as u64;
        }
        Ok(())
    }

    /// Total frames streamed so far.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// Total file bytes written so far (header + PCM payload).
    pub fn total_bytes(&self) -> u64 {
        self.header_len().saturating_add(self.data_bytes)
    }

    /// Patch the RIFF or RF64 header in place and flush all buffered audio to
    /// disk, returning `(total_bytes, effective_format_label)`.
    pub fn finalize(mut self) -> R<(u64, &'static str)> {
        let pad_byte = (self.data_bytes & 1) == 1;
        if pad_byte {
            self.writer
                .write_all(&[0u8])
                .map_err(|e| format!("{}: {e}", self.path.display()))?;
        }
        self.writer
            .flush()
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let use_rf64 = match self.mode {
            WavFormatMode::Rf64 => true,
            WavFormatMode::Wav => false,
            WavFormatMode::Auto => {
                self.data_bytes > self.rf64_threshold_bytes
                    || self
                        .data_bytes
                        .saturating_add(EXTENDED_WAV_HEADER_BYTES - 8 + (self.data_bytes & 1))
                        > u32::MAX as u64
            }
        };
        if self.mode == WavFormatMode::Wav
            && self.data_bytes.saturating_add(36 + (self.data_bytes & 1)) > u32::MAX as u64
        {
            return Err(
                "standard 32-bit WAV cannot exceed 4 GiB; select wav_format=\"auto\" or \"rf64\""
                    .into(),
            );
        }
        let header = Self::build_header(
            self.sample_rate,
            self.channels,
            self.bit_depth,
            self.format_tag,
            self.bytes_per_sample,
            self.mode,
            self.data_bytes,
            self.frames_written,
            use_rf64,
        );
        let file = &mut self.writer.file;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        file.write_all(&header)
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        file.flush()
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let header_len = self.header_len();
        drop(self.writer);
        fs::rename(&self.pending.0, &self.path)
            .map_err(|e| format!("Publish {}: {e}", self.path.display()))?;
        self.pending.0.clear();
        let total = header_len
            .saturating_add(self.data_bytes)
            .saturating_add(if pad_byte { 1 } else { 0 });
        let label = if use_rf64 { "rf64" } else { "wav" };
        Ok((total, label))
    }
}

/// Parsed summary of a WAV or RF64 header, useful for verification and reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavHeaderSummary {
    pub is_rf64: bool,
    pub format_tag: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub bit_depth: u16,
    pub data_offset: usize,
    pub data_size: u64,
    pub sample_count: Option<u64>,
}

/// Parse a standard RIFF/WAVE or EBU Tech 3306 RF64 header from raw bytes.
pub fn parse_wav_header(bytes: &[u8]) -> R<WavHeaderSummary> {
    if bytes.len() < 12 || &bytes[8..12] != b"WAVE" {
        return Err("not a WAVE/RF64 file".into());
    }
    let is_rf64 = match &bytes[0..4] {
        b"RIFF" => false,
        b"RF64" => true,
        _ => return Err("missing RIFF/RF64 signature".into()),
    };
    let mut pos = 12usize;
    let mut ds64_data_size: Option<u64> = None;
    let mut ds64_samples: Option<u64> = None;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut data_info: Option<(usize, u64)> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size32 = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let body_start = pos + 8;
        match id {
            b"ds64" => {
                if body_start + 28 > bytes.len() {
                    return Err("truncated ds64 chunk".into());
                }
                let data_size =
                    u64::from_le_bytes(bytes[body_start + 8..body_start + 16].try_into().unwrap());
                let sample_count =
                    u64::from_le_bytes(bytes[body_start + 16..body_start + 24].try_into().unwrap());
                ds64_data_size = Some(data_size);
                ds64_samples = Some(sample_count);
            }
            b"fmt " => {
                if body_start + 16 > bytes.len() {
                    return Err("truncated fmt chunk".into());
                }
                let format_tag = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
                let channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
                let sample_rate = u32::from_le_bytes([
                    bytes[body_start + 4],
                    bytes[body_start + 5],
                    bytes[body_start + 6],
                    bytes[body_start + 7],
                ]);
                let bit_depth =
                    u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
                fmt_info = Some((format_tag, channels, sample_rate, bit_depth));
            }
            b"data" => {
                let data_size = if is_rf64 && size32 == u32::MAX {
                    ds64_data_size.ok_or("RF64 data chunk missing ds64 size")?
                } else {
                    size32 as u64
                };
                data_info = Some((body_start, data_size));
                break;
            }
            _ => {}
        }
        let step = (size32 as usize).saturating_add(size32 as usize & 1);
        pos = body_start.saturating_add(step);
    }

    let (format_tag, channels, sample_rate, bit_depth) =
        fmt_info.ok_or("WAVE/RF64 file missing fmt chunk")?;
    let (data_offset, data_size) = data_info.ok_or("WAVE/RF64 file missing data chunk")?;
    Ok(WavHeaderSummary {
        is_rf64,
        format_tag,
        channels,
        sample_rate,
        bit_depth,
        data_offset,
        data_size,
        sample_count: ds64_samples,
    })
}

/// Run a streaming capture to completion against `source`, writing converted
/// audio directly to `request.output` without retaining all samples in RAM.
pub fn capture_to_file(
    source: &dyn CaptureSource,
    request: &CaptureRequest,
    duration: Option<Duration>,
    stop: &AtomicBool,
) -> R<CaptureReport> {
    capture_to_file_with_progress(source, request, duration, stop, None)
}

/// Streaming capture loop that also publishes live frame/byte/peak progress.
pub fn capture_to_file_with_progress(
    source: &dyn CaptureSource,
    request: &CaptureRequest,
    duration: Option<Duration>,
    stop: &AtomicBool,
    progress: Option<&CaptureProgress>,
) -> R<CaptureReport> {
    capture_stream(source, request, duration, stop, progress, || {})
}

fn capture_stream(
    source: &dyn CaptureSource,
    request: &CaptureRequest,
    duration: Option<Duration>,
    stop: &AtomicBool,
    progress: Option<&CaptureProgress>,
    ready: impl FnOnce(),
) -> R<CaptureReport> {
    if source.sample_rate() == 0 || source.channels() == 0 {
        return Err("The audio source returned an invalid stream format".into());
    }
    let src_rate = source.sample_rate();
    let src_channels = source.channels().max(1);
    let dst_rate = request.effective_rate(src_rate);
    let dst_channels = request.effective_channels(src_channels);
    let dst_channels_usize = usize::from(dst_channels);

    let (effective_mode, queue_limit_samples) = resolve_queue_limit_samples(
        src_rate,
        src_channels,
        request.queue_limit_ms,
        request.resource_mode,
    );
    // Keep the source's enforced queue limit synchronized with its actual
    // native sample rate and channel count (never a pre-open 48 kHz stereo guess).
    source.set_queue_limit_samples(queue_limit_samples);
    let queue_unlimited = queue_limit_samples.is_none();
    let write_buffer_bytes =
        resolve_write_buffer_bytes(request.write_buffer_bytes, Some(effective_mode));
    let chunk_frames = resolve_chunk_frames(request.chunk_frames, Some(effective_mode));

    // Reserve streaming working set in the R16 memory budget. When the queue is
    // bounded, reserve the queue ceiling + disk/working buffers up front; when
    // unlimited (`queue_limit_ms == Some(0)` or YOLO), reserve the active
    // streaming working set up front and grow the live reservation dynamically
    // as actual buffered/in-flight memory is observed.
    let mut policy = memory_budget::shared_system_policy();
    policy.mode = effective_mode;
    let (_, bytes_per_sample) = format_params(request.bit_depth)?;
    let queue_bytes = queue_limit_samples
        .map(|s| (s as u64).saturating_mul(std::mem::size_of::<f32>() as u64))
        .unwrap_or(0);
    let base_working_set_bytes = (write_buffer_bytes as u64)
        .saturating_add((src_channels as u64).saturating_mul(std::mem::size_of::<f32>() as u64))
        .saturating_add(
            (chunk_frames as u64)
                .saturating_mul(dst_channels as u64)
                .saturating_mul(bytes_per_sample as u64),
        );
    let initial_reserve_bytes = queue_bytes
        .saturating_add(base_working_set_bytes)
        .saturating_add(source.queued_memory_bytes());
    let mut budget_lease = memory_budget::reserve_dispatch(&policy, initial_reserve_bytes, None)?;
    let mut peak_memory_bytes = initial_reserve_bytes
        .max(base_working_set_bytes.saturating_add(source.peak_memory_bytes()));
    let mut peak_reserved_bytes = budget_lease.host_bytes();
    if let Some(p) = progress {
        p.record_memory(
            initial_reserve_bytes,
            peak_memory_bytes,
            peak_reserved_bytes,
        );
    }

    let target_frames: Option<u64> =
        duration.map(|d| ((d.as_secs_f64() * dst_rate as f64).round() as u64).max(1));
    let grace = duration.map(|d| d + Duration::from_secs(2));

    let offset = (request.sync_offset_ms / 1_000.0 * f64::from(dst_rate)).round();
    if !offset.is_finite() || offset.abs() >= i64::MAX as f64 {
        return Err("Sync offset exceeds the representable sample timeline".into());
    }
    let mut writer = StreamingWavWriter::create(
        &request.output,
        dst_rate,
        dst_channels,
        request.bit_depth,
        request.wav_format,
        write_buffer_bytes,
    )?;

    // Streaming sync offset: positive offsets stream leading silence directly
    // to disk; negative offsets discard leading converted frames on the fly.
    let started = Instant::now();
    ready();
    let offset_frames_signed = offset as i64;
    let mut skip_frames_remaining: u64 = if offset_frames_signed < 0 {
        (-offset_frames_signed) as u64
    } else {
        0
    };
    if offset_frames_signed > 0 {
        let mut remaining = offset_frames_signed as u64;
        while remaining > 0 && !stop.load(Ordering::Acquire) {
            let part = remaining.min(chunk_frames as u64);
            writer.write_silence_frames(part, chunk_frames)?;
            remaining -= part;
        }
        if let Some(p) = progress {
            p.record(writer.frames_written(), writer.total_bytes(), 0.0);
        }
    }

    let mut resampler = StreamingResampler::new(src_rate, dst_rate, usize::from(src_channels));
    let mut captured_dst_frames: u64 = 0;
    let mut peak = 0.0f32;
    let poll_sleep = Duration::from_millis(request.poll_interval_ms);
    let mut last_packet_at = started;

    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        if target_frames.is_some_and(|target| captured_dst_frames >= target) {
            break;
        }
        if let Some(d) = duration {
            let elapsed = started.elapsed();
            if elapsed >= d
                && (captured_dst_frames == 0
                    || last_packet_at.elapsed() >= Duration::from_millis(250))
            {
                break;
            }
        }
        if let Some(limit) = grace {
            if started.elapsed() > limit {
                break;
            }
        }
        match source.read() {
            Ok(chunk) if !chunk.is_empty() => {
                last_packet_at = Instant::now();
                // Count each distinct heap allocation once. `source.queued_memory_bytes()`
                // represents only separate memory still resident inside the source's
                // internal queue (0 for WASAPI, which transfers `chunk` ownership here).
                let chunk_bytes =
                    (chunk.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
                let source_queued = source.queued_memory_bytes();
                let source_peak = source.peak_memory_bytes();

                let (resampled, resampled_live_bytes) = if src_rate == dst_rate {
                    let ch = usize::from(src_channels);
                    let usable = (chunk.len() / ch) * ch;
                    let mut passthrough = chunk;
                    passthrough.truncate(usable);
                    (passthrough, chunk_bytes)
                } else {
                    let out = resampler.process(&chunk);
                    let out_bytes =
                        (out.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
                    let peak_during_resample = chunk_bytes.saturating_add(out_bytes);
                    drop(chunk);
                    (out, peak_during_resample)
                };
                let resampled_bytes =
                    (resampled.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);

                let (mut converted, converted_live_bytes) = if usize::from(src_channels)
                    == dst_channels_usize
                {
                    (resampled, resampled_bytes)
                } else {
                    let out =
                        convert_channels(&resampled, usize::from(src_channels), dst_channels_usize);
                    let out_bytes =
                        (out.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
                    let peak_during_convert = resampled_bytes.saturating_add(out_bytes);
                    drop(resampled);
                    (out, peak_during_convert)
                };

                let pipeline_chunk_bytes = resampled_live_bytes.max(converted_live_bytes);
                let live_memory_bytes = base_working_set_bytes
                    .saturating_add(pipeline_chunk_bytes)
                    .saturating_add(source_queued);
                let observed_peak_bytes =
                    live_memory_bytes.max(base_working_set_bytes.saturating_add(source_peak));
                peak_memory_bytes = peak_memory_bytes.max(observed_peak_bytes);
                if observed_peak_bytes > budget_lease.host_bytes() {
                    if let Err(err) = budget_lease.resize(&policy, observed_peak_bytes) {
                        return Err(err);
                    }
                    peak_reserved_bytes = peak_reserved_bytes.max(budget_lease.host_bytes());
                }
                if let Some(p) = progress {
                    p.record_memory(
                        live_memory_bytes,
                        peak_memory_bytes,
                        budget_lease.host_bytes(),
                    );
                }
                let mut chunk_frames_in = (converted.len() / dst_channels_usize) as u64;
                if chunk_frames_in == 0 {
                    continue;
                }
                if let Some(target) = target_frames {
                    let remaining = target.saturating_sub(captured_dst_frames);
                    if chunk_frames_in > remaining {
                        chunk_frames_in = remaining;
                        converted.truncate((chunk_frames_in as usize) * dst_channels_usize);
                    }
                }
                captured_dst_frames = captured_dst_frames.saturating_add(chunk_frames_in);

                // Apply negative sync offset by skipping leading frames without buffering.
                let slice: &[f32] = if skip_frames_remaining > 0 {
                    if chunk_frames_in <= skip_frames_remaining {
                        skip_frames_remaining -= chunk_frames_in;
                        &[]
                    } else {
                        let skip_samples = (skip_frames_remaining as usize) * dst_channels_usize;
                        skip_frames_remaining = 0;
                        &converted[skip_samples..]
                    }
                } else {
                    &converted[..]
                };

                if !slice.is_empty() {
                    for &sample in slice {
                        peak = peak.max(sample.abs());
                    }
                    // Stream in bounded sub-chunks so peak allocation stays strictly bounded.
                    let max_samples = chunk_frames
                        .saturating_mul(dst_channels_usize)
                        .max(dst_channels_usize);
                    for part in slice.chunks(max_samples) {
                        writer.write_samples(part)?;
                    }
                    if let Some(p) = progress {
                        p.record(writer.frames_written(), writer.total_bytes(), peak);
                    }
                }
            }
            Ok(_) => {
                if !source.is_running() {
                    break;
                }
                if poll_sleep.is_zero() {
                    std::thread::yield_now();
                } else {
                    let wait = duration.map_or(poll_sleep, |d| {
                        let remaining = d.saturating_sub(started.elapsed());
                        if remaining.is_zero() {
                            Duration::from_millis(DEFAULT_POLL_INTERVAL_MS)
                        } else {
                            remaining
                        }
                    });
                    std::thread::park_timeout(poll_sleep.min(wait));
                }
            }
            Err(error) => return Err(error),
        }
    }

    if captured_dst_frames > 0 && target_frames.is_none_or(|n| captured_dst_frames < n) {
        let tail = resampler.finish();
        if !tail.is_empty() {
            let tail = convert_channels(&tail, usize::from(src_channels), dst_channels_usize);
            let available = tail.len() / dst_channels_usize;
            let frames = target_frames.map_or(available, |n| {
                available.min((n - captured_dst_frames) as usize)
            });
            let skip = skip_frames_remaining.min(frames as u64) as usize;
            writer.write_samples(&tail[skip * dst_channels_usize..frames * dst_channels_usize])?;
        }
    }
    let frames = writer.frames_written();
    if captured_dst_frames == 0 || frames <= offset_frames_signed.max(0) as u64 {
        return Err("Desktop audio capture produced no source frames".into());
    }
    let (bytes, actual_wav_format) = writer.finalize()?;
    if let Some(p) = progress {
        p.record(frames, bytes, peak);
        p.record_memory(0, peak_memory_bytes, peak_reserved_bytes);
    }
    Ok(CaptureReport {
        label: request.label.clone(),
        output: request.output.clone(),
        source: source.describe(),
        sample_rate: dst_rate,
        channels: dst_channels,
        native_sample_rate: src_rate,
        native_channels: src_channels,
        bit_depth: request.bit_depth,
        sync_offset_ms: request.sync_offset_ms,
        frames,
        duration_ms: (frames.saturating_mul(1_000)) / u64::from(dst_rate),
        peak,
        bytes,
        wav_format: actual_wav_format.to_string(),
        resource_mode: effective_mode.key().to_string(),
        queue_limit_samples,
        queue_unlimited,
        peak_memory_bytes,
        reserved_memory_bytes: peak_reserved_bytes,
        running: false,
        error: None,
    })
}

/// Write interleaved 32-bit float audio to a WAV file (classic 44-byte RIFF
/// when within the 32-bit size limit, automatically RF64 above 4 GiB).
pub fn write_wav(path: &Path, samples: &[f32], rate: u32, channels: u16, bit_depth: u16) -> R<u64> {
    let (_, bytes_per_sample) = format_params(bit_depth)?;
    let data_bytes = (samples.len() as u64).saturating_mul(bytes_per_sample as u64);
    let mode = if data_bytes.saturating_add(36) <= u32::MAX as u64 {
        WavFormatMode::Wav
    } else {
        WavFormatMode::Rf64
    };
    let mut writer = StreamingWavWriter::create(path, rate, channels, bit_depth, mode, 64 * 1024)?;
    writer.write_samples(samples)?;
    let (bytes, _) = writer.finalize()?;
    Ok(bytes)
}

/// A deterministic desktop audio fixture that delivers a continuous tone.
///
/// Restricted to unit tests (`#[cfg(test)]`) so production builds never expose
/// or ship synthetic capture fixtures.
#[cfg(test)]
pub(crate) struct FixtureSource {
    buffer: Vec<f32>,
    rate: u32,
    channels: u16,
    position: AtomicUsize,
    captured_frames: AtomicU64,
    chunk_frames: usize,
    sample_limit: AtomicUsize,
    description: String,
}

#[cfg(test)]
impl FixtureSource {
    /// Build a fixture that delivers `seconds` of a sine tone, looping forever.
    pub fn tone(seconds: f32, rate: u32, channels: u16, frequency: f32, amplitude: f32) -> Self {
        let frames = (rate as f32 * seconds).round().max(1.0) as usize;
        let mut buffer = Vec::with_capacity(frames * channels as usize);
        for frame in 0..frames {
            let t = frame as f32 / rate as f32;
            let value = (2.0 * std::f32::consts::PI * frequency * t).sin() * amplitude;
            for _ in 0..channels {
                buffer.push(value);
            }
        }
        Self {
            buffer,
            rate,
            channels,
            position: AtomicUsize::new(0),
            captured_frames: AtomicU64::new(0),
            chunk_frames: CAPTURE_CHUNK_FRAMES,
            sample_limit: AtomicUsize::new(0),
            description: format!("fixture tone ({channels} ch @ {rate} Hz)"),
        }
    }

    /// Build a multichannel fixture where each channel carries a distinct
    /// frequency (`base_hz * (channel + 1)`) and distinct amplitude so tests
    /// can verify true multichannel isolation end-to-end.
    pub fn multichannel_tones(
        seconds: f32,
        rate: u32,
        channels: u16,
        base_frequency: f32,
        amplitude: f32,
    ) -> Self {
        let ch = channels.max(1) as usize;
        let frames = (rate as f32 * seconds).round().max(1.0) as usize;
        let mut buffer = Vec::with_capacity(frames * ch);
        for frame in 0..frames {
            let t = frame as f32 / rate as f32;
            for c in 0..ch {
                let freq = base_frequency * (c + 1) as f32;
                let scale = amplitude * (1.0 - (c as f32 * 0.08)).max(0.2);
                buffer.push((2.0 * std::f32::consts::PI * freq * t).sin() * scale);
            }
        }
        Self {
            buffer,
            rate,
            channels: channels.max(1),
            position: AtomicUsize::new(0),
            captured_frames: AtomicU64::new(0),
            chunk_frames: CAPTURE_CHUNK_FRAMES,
            sample_limit: AtomicUsize::new(0),
            description: format!("fixture multichannel ({} ch @ {rate} Hz)", channels.max(1)),
        }
    }

    /// Override the per-read chunk size in frames (useful for streaming tests).
    pub fn with_chunk_frames(mut self, chunk_frames: usize) -> Self {
        self.chunk_frames = chunk_frames.max(1);
        self
    }

    /// Override the human-readable description.
    #[allow(dead_code)]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }
}

#[cfg(test)]
impl CaptureSource for FixtureSource {
    fn read(&self) -> Result<Vec<f32>, String> {
        if self.buffer.is_empty() || self.channels == 0 {
            return Ok(Vec::new());
        }
        let channels = self.channels as usize;
        let total_frames = self.buffer.len() / channels;
        let mut out = Vec::with_capacity(self.chunk_frames * channels);
        for _ in 0..self.chunk_frames {
            let index = self.position.fetch_add(1, Ordering::Relaxed) % total_frames;
            out.extend_from_slice(&self.buffer[index * channels..(index + 1) * channels]);
        }
        let limit = self.sample_limit.load(Ordering::Acquire);
        if limit > 0 && out.len() > limit {
            return Err(
                "desktop audio queue overflow: the reader fell behind the capture budget"
                    .to_string(),
            );
        }
        self.captured_frames
            .fetch_add(self.chunk_frames as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn frames_captured(&self) -> u64 {
        self.captured_frames.load(Ordering::Relaxed)
    }
    fn is_running(&self) -> bool {
        true
    }
    fn sample_rate(&self) -> u32 {
        self.rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }
    fn describe(&self) -> String {
        self.description.clone()
    }
    fn queue_limit_samples(&self) -> Option<usize> {
        match self.sample_limit.load(Ordering::Acquire) {
            0 => None,
            n => Some(n),
        }
    }
    fn set_queue_limit_samples(&self, limit: Option<usize>) {
        let encoded = limit
            .map(|n| n.max(usize::from(self.channels.max(1))))
            .unwrap_or(0);
        self.sample_limit.store(encoded, Ordering::Release);
    }
}

/// Build the mixer track settings for a desktop audio source.
pub fn desktop_track(name: &str, channels: usize) -> TrackSettings {
    TrackSettings {
        name: name.to_string(),
        channels,
        ..TrackSettings::default()
    }
}

/// Wrap captured interleaved audio as a mixer block.
pub fn capture_block(samples: &[f32], channels: usize) -> Result<Block, String> {
    Block::new(channels, samples.to_vec()).map_err(|error| format!("{error:?}"))
}

/// Add a desktop audio track to a mixer and return its index.
pub fn route_into_mixer(mixer: &mut Mixer, name: &str, channels: usize) -> Result<usize, String> {
    mixer
        .add_track(desktop_track(name, channels))
        .map_err(|error| format!("{error:?}"))
}

/// Mix a set of source blocks, with the desktop audio block first when present.
pub fn mix_sources(mixer: &mut Mixer, sources: &[Block]) -> Result<MixReport, String> {
    mixer.mix(sources).map_err(|error| format!("{error:?}"))
}

struct Session {
    id: u64,
    label: String,
    source: String,
    output: PathBuf,
    queue_limit_samples: Option<usize>,
    queue_unlimited: bool,
    stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    progress: Arc<CaptureProgress>,
    finished_elapsed_ms: Arc<Mutex<Option<u64>>>,
    report: Arc<Mutex<Option<CaptureReport>>>,
    finished_cvar: Arc<Condvar>,
    handle: Option<JoinHandle<()>>,
    started: Instant,
}

impl Session {
    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && lock(&self.report).is_none()
    }

    fn elapsed_ms(&self) -> u64 {
        if let Some(done_ms) = *lock(&self.finished_elapsed_ms) {
            done_ms
        } else {
            self.started.elapsed().as_millis() as u64
        }
    }
}

fn sessions() -> &'static Mutex<BTreeMap<String, Arc<Mutex<Session>>>> {
    static SESSIONS: Mutex<BTreeMap<String, Arc<Mutex<Session>>>> = Mutex::new(BTreeMap::new());
    &SESSIONS
}

fn lifecycle_lock() -> &'static Mutex<()> {
    static LOCK: Mutex<()> = Mutex::new(());
    &LOCK
}

fn next_session_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn finish_and_join_session(session: Arc<Mutex<Session>>) -> Option<CaptureReport> {
    let (handle, report) = {
        let mut guard = lock(&session);
        guard.stop.store(true, Ordering::Release);
        (guard.handle.take(), guard.report.clone())
    };
    if let Some(handle) = handle {
        handle.thread().unpark();
        let _ = handle.join();
    }
    lock(&session).running.store(false, Ordering::Release);
    let taken = lock(&report).take();
    taken
}

/// Start a managed background capture session using an explicit `CaptureSource`.
///
/// If a session with the same `label` already exists, it is cleanly stopped and
/// its worker thread is joined before the replacement session starts.
pub fn start_with_source(
    label: String,
    request: CaptureRequest,
    source: Box<dyn CaptureSource>,
    duration: Option<Duration>,
) -> R<CaptureReport> {
    start_worker(label, request, duration, move |_| Ok(source))
}

fn start(
    label: String,
    request: CaptureRequest,
    device: Option<String>,
    device_name: Option<String>,
    target_kind: SourceTargetKind,
    duration: Option<Duration>,
) -> R<CaptureReport> {
    start_worker(label, request, duration, move |request| {
        open_source_with_budget_and_format(
            device.as_deref(),
            device_name.as_deref(),
            target_kind,
            request.queue_limit_ms,
            request.resource_mode,
            request.channels,
            request.sample_rate,
        )
    })
}

fn start_worker(
    label: String,
    mut request: CaptureRequest,
    duration: Option<Duration>,
    open: impl FnOnce(&CaptureRequest) -> R<Box<dyn CaptureSource>> + Send + 'static,
) -> R<CaptureReport> {
    if label.trim().is_empty() || label.contains(char::is_control) {
        return Err("Desktop audio requires a printable session label".into());
    }
    request.label = label.clone();
    let _lifecycle = lock(lifecycle_lock());
    let output = std::path::absolute(&request.output).map_err(|e| e.to_string())?;
    for (other_label, active) in lock(sessions()).iter() {
        let active = lock(active);
        if other_label != &label
            && active.is_running()
            && std::path::absolute(&active.output).is_ok_and(|p| p == output)
        {
            return Err(format!(
                "Output is in use by desktop audio session {other_label}"
            ));
        }
    }

    // Open and drive the platform audio source entirely on its dedicated worker
    // thread so OS COM/PipeWire handles stay bound to a single thread for their
    // entire lifetime (important when called from GUI STA or HTTP threads).
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<
        R<(String, u32, u16, u32, u16, String, Option<usize>, bool)>,
    >(1);
    let started = Instant::now();
    let stop = Arc::new(AtomicBool::new(false));
    let running = Arc::new(AtomicBool::new(true));
    let progress = Arc::new(CaptureProgress::default());
    let finished_elapsed_ms: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(None));
    let report: Arc<Mutex<Option<CaptureReport>>> = Arc::new(Mutex::new(None));
    let finished_cvar = Arc::new(Condvar::new());

    let worker_stop = stop.clone();
    let worker_running = running.clone();
    let worker_progress = progress.clone();
    let worker_finished_elapsed = finished_elapsed_ms.clone();
    let worker_report = report.clone();
    let worker_cvar = finished_cvar.clone();
    let worker_request = request.clone();
    let worker_label = label.clone();

    let handle = std::thread::Builder::new()
        .name(format!("desktop-audio-{label}"))
        .spawn(move || {
            let source = match open(&worker_request) {
                Ok(src) => src,
                Err(err) => {
                    worker_running.store(false, Ordering::Release);
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            let describe = source.describe();
            let native_sample_rate = source.sample_rate().max(1);
            let native_channels = source.channels().max(1);
            let dst_rate = worker_request.effective_rate(native_sample_rate);
            let dst_channels = worker_request.effective_channels(native_channels);
            let (effective_mode, queue_limit_samples) = resolve_queue_limit_samples(
                native_sample_rate,
                native_channels,
                worker_request.queue_limit_ms,
                worker_request.resource_mode,
            );
            source.set_queue_limit_samples(queue_limit_samples);
            let queue_unlimited = queue_limit_samples.is_none();
            let worker_mode = effective_mode.key().to_string();

            let mut opened = false;
            let result = capture_stream(
                &*source,
                &worker_request,
                duration,
                &worker_stop,
                Some(&worker_progress),
                || {
                    // A rejected replacement must leave the current session recording.
                    let previous = lock(sessions()).remove(&worker_label);
                    if let Some(previous) = previous {
                        let _ = finish_and_join_session(previous);
                    }
                    opened = true;
                    let _ = ready_tx.send(Ok((
                        describe.clone(),
                        native_sample_rate,
                        native_channels,
                        dst_rate,
                        dst_channels,
                        worker_mode.clone(),
                        queue_limit_samples,
                        queue_unlimited,
                    )));
                },
            );
            if !opened {
                worker_running.store(false, Ordering::Release);
                let _ = ready_tx.send(Err(result.unwrap_err()));
                return;
            }
            let final_report = match result {
                Ok(report) => report,
                Err(error) => {
                    let (frames, bytes, peak, _cur_mem, peak_mem, res_mem) =
                        worker_progress.snapshot();
                    CaptureReport {
                        label: worker_label,
                        output: worker_request.output.clone(),
                        source: describe,
                        sample_rate: dst_rate,
                        channels: dst_channels,
                        native_sample_rate,
                        native_channels,
                        bit_depth: worker_request.bit_depth,
                        sync_offset_ms: worker_request.sync_offset_ms,
                        frames,
                        duration_ms: (frames.saturating_mul(1_000)) / u64::from(dst_rate),
                        peak,
                        bytes,
                        wav_format: worker_request.wav_format.label().to_string(),
                        resource_mode: worker_mode,
                        queue_limit_samples,
                        queue_unlimited,
                        peak_memory_bytes: peak_mem,
                        reserved_memory_bytes: res_mem,
                        running: false,
                        error: Some(error),
                    }
                }
            };
            worker_progress
                .current_memory_bytes
                .store(0, Ordering::Release);
            *lock(&worker_finished_elapsed) = Some(started.elapsed().as_millis() as u64);
            *lock(&worker_report) = Some(final_report);
            worker_running.store(false, Ordering::Release);
            worker_cvar.notify_all();
        })
        .map_err(|e| format!("desktop audio worker: {e}"))?;

    let ready = ready_rx
        .recv()
        .map_err(|_| "desktop audio worker exited before opening source".to_string())?;
    let (
        describe,
        native_sample_rate,
        native_channels,
        dst_rate,
        dst_channels,
        resource_mode,
        queue_limit_samples,
        queue_unlimited,
    ) = match ready {
        Ok(meta) => meta,
        Err(err) => {
            let _ = handle.join();
            return Err(err);
        }
    };

    let session = Session {
        id: next_session_id(),
        label: label.clone(),
        source: describe.clone(),
        output: request.output.clone(),
        queue_limit_samples,
        queue_unlimited,
        stop,
        running,
        progress,
        finished_elapsed_ms,
        report,
        finished_cvar,
        handle: Some(handle),
        started,
    };
    lock(sessions()).insert(label.clone(), Arc::new(Mutex::new(session)));
    Ok(CaptureReport {
        label,
        output: request.output,
        source: describe,
        sample_rate: dst_rate,
        channels: dst_channels,
        native_sample_rate,
        native_channels,
        bit_depth: request.bit_depth,
        sync_offset_ms: request.sync_offset_ms,
        frames: 0,
        duration_ms: 0,
        peak: 0.0,
        bytes: 0,
        wav_format: request.wav_format.label().to_string(),
        resource_mode,
        queue_limit_samples,
        queue_unlimited,
        peak_memory_bytes: 0,
        reserved_memory_bytes: 0,
        running: true,
        error: None,
    })
}

/// Stop a running or completed capture session, join its worker thread, remove
/// it from the registry, and return its final report.
pub fn stop_session(label: &str) -> R<CaptureReport> {
    let _lifecycle = lock(lifecycle_lock());
    let session = lock(sessions())
        .remove(label)
        .ok_or_else(|| format!("no desktop audio session {label}"))?;
    finish_and_join_session(session)
        .ok_or_else(|| format!("desktop audio session {label} produced no report"))
}

/// Wait for a one-shot CLI capture session to finish its requested duration or
/// stop cleanly on a console interrupt (`SIGINT`/`SIGTERM`/Ctrl-C/Ctrl-Break),
/// finalize the output file, and return the truthful final report.
///
/// Never returns `Ok` when the capture failed, stayed running, or did not
/// produce the requested output file on disk.
pub fn wait_for_console(label: &str) -> R<Value> {
    let signals = disc_os_ffi::stop_signal::StopSignalGuard::install();
    let (stop_flag, running_flag, report_lock, finished_cvar) = {
        let session = lock(sessions())
            .get(label)
            .cloned()
            .ok_or_else(|| format!("no desktop audio session {label}"))?;
        let guard = lock(&session);
        (
            guard.stop.clone(),
            guard.running.clone(),
            guard.report.clone(),
            guard.finished_cvar.clone(),
        )
    };
    {
        let mut guard = lock(&report_lock);
        while guard.is_none() && running_flag.load(Ordering::Acquire) {
            if disc_os_ffi::stop_signal::stop_requested() {
                stop_flag.store(true, Ordering::Release);
                break;
            }
            let (next_guard, _) = finished_cvar
                .wait_timeout(guard, Duration::from_millis(10))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
        }
    }
    let report = stop_session(label)?;
    drop(signals);
    if let Some(error) = report.error {
        return Err(error);
    }
    if report.running {
        return Err(format!("desktop audio session {label} did not finish"));
    }
    if !report.output.is_file() || report.bytes == 0 {
        return Err(format!(
            "desktop audio capture did not produce an output file at {}",
            report.output.display()
        ));
    }
    Ok(report.to_json())
}

/// Stop and finalize every active desktop audio session (used on server/UI exit).
pub fn shutdown() {
    let _lifecycle = lock(lifecycle_lock());
    let active: Vec<Arc<Mutex<Session>>> = {
        let mut map = lock(sessions());
        std::mem::take(&mut *map).into_values().collect()
    };
    for session in active {
        let _ = finish_and_join_session(session);
    }
}

/// Inspect the current state of one session by label.
pub fn session_status(label: &str) -> R<Value> {
    let session = lock(sessions())
        .get(label)
        .cloned()
        .ok_or_else(|| format!("no desktop audio session {label}"))?;
    let guard = lock(&session);
    let captured = lock(&guard.report).clone();
    let is_running = captured.is_none() && guard.running.load(Ordering::Acquire);
    let (frames, bytes, peak, current_memory_bytes, peak_memory_bytes, reserved_memory_bytes) =
        guard.progress.snapshot();
    Ok(json!({
        "session_id": guard.id,
        "label": guard.label,
        "source": guard.source,
        "output": guard.output.display().to_string(),
        "running": is_running,
        "elapsed_ms": guard.elapsed_ms(),
        "frames": frames,
        "bytes": bytes,
        "peak": peak,
        "queue_limit_samples": guard.queue_limit_samples,
        "queue_unlimited": guard.queue_unlimited,
        "current_memory_bytes": current_memory_bytes,
        "peak_memory_bytes": peak_memory_bytes,
        "reserved_memory_bytes": reserved_memory_bytes,
        "error": captured.as_ref().and_then(|r| r.error.as_deref()),
        "report": captured.map(|r| r.to_json()),
    }))
}

fn list_sessions() -> Vec<Value> {
    lock(sessions())
        .values()
        .map(|session| {
            let guard = lock(session);
            let is_running = guard.is_running();
            let (
                frames,
                bytes,
                peak,
                current_memory_bytes,
                peak_memory_bytes,
                reserved_memory_bytes,
            ) = guard.progress.snapshot();
            let report = lock(&guard.report);
            json!({
                "session_id": guard.id,
                "label": guard.label,
                "source": guard.source,
                "output": guard.output.display().to_string(),
                "running": is_running,
                "completed": report.is_some(),
                "error": report.as_ref().and_then(|r| r.error.as_deref()),
                "elapsed_ms": guard.elapsed_ms(),
                "frames": frames,
                "bytes": bytes,
                "peak": peak,
                "queue_limit_samples": guard.queue_limit_samples,
                "queue_unlimited": guard.queue_unlimited,
                "current_memory_bytes": current_memory_bytes,
                "peak_memory_bytes": peak_memory_bytes,
                "reserved_memory_bytes": reserved_memory_bytes,
            })
        })
        .collect()
}

/// Resolve a Studio preference without publishing a partially saved selection.
pub fn studio_selection(input: &Value) -> R<StudioDesktopSelection> {
    let device = text(input, "device")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let device_name = text(input, "device_name")?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let disabled = device
        .as_deref()
        .is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "disabled" | "none" | "off"))
        || device_name.as_deref().is_some_and(|s| {
            matches!(s.to_ascii_lowercase().as_str(), "disabled" | "none" | "off")
        });
    let enabled = flag(input, "enabled", !disabled)?;
    let sync_offset_ms = floating(input, "sync_offset_ms", 0.0)?;
    if !sync_offset_ms.is_finite() {
        return Err("sync_offset_ms must be finite".into());
    }
    let sample_rate = optional_number(input, "sample_rate")?
        .map(|v| u32::try_from(v).map_err(|_| format!("sample_rate exceeds u32: {v}")))
        .transpose()?
        .unwrap_or(0);
    let channels = optional_number(input, "channels")?
        .map(|v| u16::try_from(v).map_err(|_| format!("channels exceeds u16: {v}")))
        .transpose()?
        .unwrap_or(0);
    let queue_limit_ms = optional_number(input, "queue_limit_ms")?;
    let resource_mode = match text(input, "resource_mode")? {
        None => None,
        Some(raw) if raw.trim().is_empty() || raw.trim().eq_ignore_ascii_case("auto") => None,
        Some(raw) => Some(
            ResourceMode::parse(raw)
                .ok_or_else(|| {
                    format!(
                        "resource_mode must be auto, standard, performance or yolo, found {raw}"
                    )
                })?
                .key()
                .to_string(),
        ),
    };
    let mut resolved_device = if disabled { None } else { device };
    let mut resolved_name = if disabled { None } else { device_name };
    let mut resolved_kind = match text(input, "kind")?
        .map(SourceTargetKind::parse)
        .transpose()?
    {
        Some(SourceTargetKind::Application) => Some("application".to_string()),
        Some(SourceTargetKind::Monitor) => Some("monitor".to_string()),
        _ => None,
    };
    if enabled
        && resolved_kind.as_deref() == Some("application")
        && resolved_device
            .as_deref()
            .or(resolved_name.as_deref())
            .is_none_or(|s| s.eq_ignore_ascii_case("default"))
    {
        return Err("Application audio requires an application name or process identifier".into());
    }
    if enabled {
        if let Ok(devices) = list_devices() {
            if let Some(sel) = resolved_device.as_deref().or(resolved_name.as_deref()) {
                if !sel.eq_ignore_ascii_case("default") {
                    if let Some(found) = devices
                        .iter()
                        .filter(|d| resolved_kind.as_ref().is_none_or(|kind| *kind == d.kind))
                        .find(|d| {
                            d.id == sel
                                || d.name == sel
                                || d.description == sel
                                || d.application.as_deref() == Some(sel)
                                || d.name.eq_ignore_ascii_case(sel)
                        })
                    {
                        resolved_device = Some(found.id.clone());
                        resolved_name = Some(found.name.clone());
                        resolved_kind = Some(found.kind.clone());
                    }
                }
            }
        }
    }
    let selection = StudioDesktopSelection {
        enabled,
        device: resolved_device,
        device_name: resolved_name,
        kind: resolved_kind,
        sync_offset_ms,
        sample_rate,
        channels,
        queue_limit_ms,
        resource_mode,
    };
    Ok(selection)
}

/// Run one desktop audio loopback operation.
///
/// Supported actions:
/// * `list` - every capturable desktop audio source (with native sample rate & channels).
/// * `select` - select the desktop monitor or per-application source for live Studio mixing & recording.
/// * `start` - open a capture and stream it directly to disk in the background.
/// * `stop` - stop a capture, finalize its file, and return its report.
/// * `status` - the state of one or all sessions plus the active Studio selection.
pub fn operation(input: &Value) -> R<Value> {
    match text(input, "action")?.unwrap_or("status") {
        "list" => {
            let devices = list_devices()?;
            Ok(json!({
                "devices": devices.iter().map(Device::to_json).collect::<Vec<_>>(),
                "count": devices.len(),
                "studio_selection": selected_studio_source().to_json(),
            }))
        }
        "select" => {
            let selection = studio_selection(input)?;
            select_studio_source(selection.clone());
            Ok(json!({
                "selected": true,
                "studio_selection": selection.to_json(),
            }))
        }
        "start" => {
            let label = text(input, "label")?.unwrap_or("desktop-audio").to_string();
            let device = text(input, "device")?.map(str::to_string);
            let device_name = text(input, "device_name")?.map(str::to_string);
            let target_kind = match text(input, "kind")? {
                Some(raw) => SourceTargetKind::parse(raw)?,
                None => SourceTargetKind::Any,
            };
            let output = match text(input, "output")? {
                Some(value) if value.trim().is_empty() => {
                    return Err("Output path cannot be empty".into())
                }
                Some(value) => PathBuf::from(value),
                None if label.contains(['/', '\\', ':']) => {
                    return Err("Provide an output path for this label".into())
                }
                None => PathBuf::from(format!("desktop-audio-{label}.wav")),
            };
            let request = CaptureRequest::from_input(input, output)?;
            let duration = duration_ms(input, "duration_ms")?;
            Ok(start(label, request, device, device_name, target_kind, duration)?.to_json())
        }
        "stop" => {
            let label = text(input, "label")?.unwrap_or("desktop-audio");
            let report = stop_session(label)?;
            if let Some(error) = report.error {
                return Err(error);
            }
            Ok(report.to_json())
        }
        "status" => match text(input, "label")? {
            Some(label) => {
                let mut value = session_status(label)?;
                if let Some(obj) = value.as_object_mut() {
                    obj.insert(
                        "studio_selection".to_string(),
                        selected_studio_source().to_json(),
                    );
                }
                Ok(value)
            }
            None => Ok(json!({
                "sessions": list_sessions(),
                "studio_selection": selected_studio_source().to_json(),
                "resource_mode": memory_budget::shared_config().mode.key(),
            })),
        },
        other => Err(format!("unknown desktop audio action: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio_audio_mixer::{BusSettings, Route};

    #[test]
    fn resampling_is_independent_of_packet_boundaries() {
        let input: Vec<_> = (0..441).flat_map(|i| [i as f32, -(i as f32)]).collect();
        let mut converter = StreamingResampler::new(44_100, 48_000, 2);
        let mut stream = Vec::new();
        for block in input.chunks(14) {
            stream.extend(converter.process(block));
        }
        stream.extend(converter.finish());
        let whole = resample(&input, 44_100, 48_000, 2);
        assert_eq!(stream.len(), whole.len());
        for (actual, expected) in stream.into_iter().zip(whole) {
            assert!((actual - expected).abs() < 0.0001);
        }
    }

    #[test]
    fn wav_padding_precision_and_layout_errors_are_reported_before_truncation() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio", "formats");
        let path = dir.join("odd.wav");
        for mode in [WavFormatMode::Wav, WavFormatMode::Auto, WavFormatMode::Rf64] {
            let mut writer = StreamingWavWriter::create(&path, 48_000, 1, 24, mode, 32).unwrap();
            writer.write_samples(&[0.25, -0.25, 0.5]).unwrap();
            let (size, _) = writer.finalize().unwrap();
            let raw = fs::read(&path).unwrap();
            assert_eq!(parse_wav_header(&raw).unwrap().data_size, 9);
            let riff = if mode == WavFormatMode::Rf64 {
                u64::from_le_bytes(raw[20..28].try_into().unwrap())
            } else {
                u32::from_le_bytes(raw[4..8].try_into().unwrap()).into()
            };
            assert_eq!(riff + 8, size);
            assert_eq!(size, raw.len() as u64);
        }
        write_wav(&path, &[1.25, -1.5], 48_000, 2, 32).unwrap();
        let raw = fs::read(&path).unwrap();
        assert!(raw.ends_with(&[1.25f32.to_le_bytes(), (-1.5f32).to_le_bytes()].concat()));
        assert!(
            StreamingWavWriter::create(&path, 96_000, u16::MAX, 32, WavFormatMode::Auto, 128)
                .is_err()
        );
        assert!(StreamingWavWriter::create(
            &path,
            48_000,
            2,
            16,
            WavFormatMode::Auto,
            isize::MAX as usize
        )
        .is_err());
        assert_eq!(fs::read(path).unwrap(), raw);
    }

    #[test]
    fn failed_session_open_and_empty_input_cannot_report_success() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio", "failures");
        let label = "invalid-output";
        let mut request = CaptureRequest::simple(dir.clone(), 48_000, 2, 16, 0.0, label);
        let source = FixtureSource::tone(0.1, 48_000, 2, 220.0, 0.2);
        assert!(start_with_source(label.into(), request.clone(), Box::new(source), None).is_err());
        assert!(session_status(label).is_err());
        request.output = dir.join("empty.wav");
        request.sync_offset_ms = 20.0;
        write_wav(&request.output, &[0.5, -0.25], 48_000, 2, 16).unwrap();
        let original = fs::read(&request.output).unwrap();
        let mut source = FixtureSource::tone(0.1, 48_000, 2, 440.0, 0.2);
        source.buffer.clear();
        assert!(capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(15)),
            &AtomicBool::new(false)
        )
        .is_err());
        assert_eq!(fs::read(request.output).unwrap(), original);
    }

    #[test]
    fn stereo_to_mono_averages_the_channels() {
        let stereo = [1.0f32, -1.0, 0.5, -0.5, 0.0, 1.0];
        let mono = convert_channels(&stereo, 2, 1);
        assert_eq!(mono, vec![0.0, 0.0, 0.5]);
    }

    #[test]
    fn mono_to_stereo_duplicates_the_channel() {
        let mono = [0.25f32, -0.75, 1.0];
        let stereo = convert_channels(&mono, 1, 2);
        assert_eq!(stereo, vec![0.25, 0.25, -0.75, -0.75, 1.0, 1.0]);
    }

    #[test]
    fn resample_changes_the_frame_count_by_the_rate_ratio() {
        let channels = 2;
        let samples = vec![0.0f32; 4_800 * channels];
        let resampled = resample(&samples, 48_000, 44_100, channels);
        let frames = resampled.len() / channels;
        assert!((frames as f64 - 4_800.0 * 44_100.0 / 48_000.0).abs() < 2.0);
    }

    #[test]
    fn a_positive_sync_offset_prepends_silence() {
        let samples = [1.0f32, 2.0];
        // 1000 ms at 1 Hz mono delays by one sample.
        let shifted = apply_sync_offset(&samples, 1_000.0, 1, 1);
        assert_eq!(shifted, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn a_negative_sync_offset_cuts_leading_frames() {
        let samples = [1.0f32, 2.0, 3.0, 4.0];
        // 1000 ms at 1 Hz mono advances by one sample.
        let shifted = apply_sync_offset(&samples, -1_000.0, 1, 1);
        assert_eq!(shifted, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn the_wav_header_matches_the_sample_format() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-wav", "header");
        let path = dir.join("tone.wav");
        let samples = [0.0f32, 0.5, -0.5, 1.0];
        let bytes = write_wav(&path, &samples, 48_000, 2, 16).unwrap();
        let written = std::fs::read(&path).unwrap();
        assert_eq!(written.len(), bytes as usize);
        assert_eq!(&written[0..4], b"RIFF");
        assert_eq!(&written[8..12], b"WAVE");
        assert_eq!(&written[12..16], b"fmt ");
        // format tag 1 (PCM), 2 channels, 48000 Hz, 16 bit
        assert_eq!(u16::from_le_bytes([written[20], written[21]]), 1);
        assert_eq!(u16::from_le_bytes([written[22], written[23]]), 2);
        assert_eq!(
            u32::from_le_bytes([written[24], written[25], written[26], written[27]]),
            48_000
        );
        assert_eq!(u16::from_le_bytes([written[34], written[35]]), 16);
        assert_eq!(&written[36..40], b"data");
    }

    #[test]
    fn streaming_wav_upgrades_in_place_to_rf64_above_threshold() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-rf64", "auto-upgrade");
        let path = dir.join("large.wav");
        // Set threshold to 64 bytes so a 100-frame stereo 16-bit recording (400 bytes)
        // deterministically exercises the exact EBU Tech 3306 RF64 in-place upgrade path.
        let mut writer = StreamingWavWriter::create_with_threshold(
            &path,
            96_000,
            6,
            24,
            WavFormatMode::Auto,
            8_192,
            64,
        )
        .unwrap();
        let chunk = vec![0.25f32; 100 * 6];
        writer.write_samples(&chunk).unwrap();
        let (total_bytes, fmt) = writer.finalize().unwrap();
        assert_eq!(fmt, "rf64");
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(raw.len() as u64, total_bytes);
        assert_eq!(&raw[0..4], b"RF64");
        assert_eq!(
            u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            u32::MAX
        );
        assert_eq!(&raw[12..16], b"ds64");
        let parsed = parse_wav_header(&raw).unwrap();
        assert!(parsed.is_rf64);
        assert_eq!(parsed.sample_rate, 96_000);
        assert_eq!(parsed.channels, 6);
        assert_eq!(parsed.bit_depth, 24);
        assert_eq!(parsed.data_size, 100 * 6 * 3);
        assert_eq!(parsed.sample_count, Some(100));
    }

    #[test]
    fn resource_mode_yolo_keeps_queue_uncapped_while_standard_bounds_it() {
        let (std_mode, std_limit) =
            resolve_queue_limit_samples(48_000, 2, None, Some(ResourceMode::Standard));
        assert_eq!(std_mode, ResourceMode::Standard);
        assert!(std_limit.is_some());

        let (perf_mode, perf_limit) =
            resolve_queue_limit_samples(48_000, 2, None, Some(ResourceMode::Performance));
        assert_eq!(perf_mode, ResourceMode::Performance);
        assert!(perf_limit.unwrap() >= std_limit.unwrap());

        let (yolo_mode, yolo_limit) =
            resolve_queue_limit_samples(48_000, 2, None, Some(ResourceMode::Yolo));
        assert_eq!(yolo_mode, ResourceMode::Yolo);
        assert_eq!(yolo_limit, None, "YOLO queue must remain uncapped");

        let (_, explicit_uncapped) =
            resolve_queue_limit_samples(48_000, 2, Some(0), Some(ResourceMode::Standard));
        assert_eq!(explicit_uncapped, None, "queue_limit_ms=0 must disable cap");
    }

    #[test]
    fn a_fixture_capture_writes_the_expected_tone() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-capture", "fixture");
        let path = dir.join("capture.wav");
        let source = FixtureSource::tone(2.0, 48_000, 2, 440.0, 0.5);
        let request = CaptureRequest::simple(path.clone(), 48_000, 2, 16, 0.0, "fixture");
        let report = capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(500)),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(report.frames, 24_000);
        assert!(report.peak > 0.49 && report.peak <= 0.5);
        assert!(path.exists());
        let written = std::fs::read(&path).unwrap();
        let parsed = parse_wav_header(&written).unwrap();
        assert_eq!(parsed.sample_rate, 48_000);
        assert_eq!(parsed.channels, 2);
        assert_eq!(parsed.bit_depth, 16);
        assert_eq!(parsed.data_size, 24_000 * 2 * 2);
    }

    #[test]
    fn native_multichannel_and_high_sample_rate_capture_are_preserved() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-native", "multichannel");
        let path = dir.join("surround_96k.wav");
        let source = FixtureSource::multichannel_tones(0.5, 96_000, 6, 220.0, 0.8);
        let mut request = CaptureRequest::simple(path.clone(), 0, 0, 32, 0.0, "surround");
        request.native_format = true;
        let report = capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(100)),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(report.sample_rate, 96_000);
        assert_eq!(report.channels, 6);
        assert_eq!(report.native_sample_rate, 96_000);
        assert_eq!(report.native_channels, 6);
        assert_eq!(report.frames, 9_600);
        let raw = std::fs::read(&path).unwrap();
        let parsed = parse_wav_header(&raw).unwrap();
        assert_eq!(parsed.sample_rate, 96_000);
        assert_eq!(parsed.channels, 6);
        assert_eq!(parsed.bit_depth, 32);
        assert_eq!(parsed.format_tag, 3);
    }

    #[test]
    fn a_negative_sync_offset_shortens_the_capture() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-offset", "negative");
        let path = dir.join("capture.wav");
        let source = FixtureSource::tone(2.0, 48_000, 2, 440.0, 0.5);
        let request = CaptureRequest::simple(path.clone(), 48_000, 2, 16, -100.0, "offset");
        let report = capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(500)),
            &AtomicBool::new(false),
        )
        .unwrap();
        // 24000 frames captured, minus the 100 ms (4800 frames) the offset advances.
        assert_eq!(report.frames, 24_000 - 4_800);
    }

    #[test]
    fn a_positive_sync_offset_streams_leading_silence_to_disk() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-offset", "positive");
        let path = dir.join("capture.wav");
        let source = FixtureSource::tone(2.0, 48_000, 2, 440.0, 0.5);
        let request = CaptureRequest::simple(path.clone(), 48_000, 2, 16, 100.0, "offset-pos");
        let report = capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(500)),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(report.frames, 24_000 + 4_800);
        let raw = std::fs::read(&path).unwrap();
        let parsed = parse_wav_header(&raw).unwrap();
        let pcm = &raw[parsed.data_offset..];
        // Leading 4800 stereo frames (19200 bytes) must be zero silence.
        assert!(pcm[..4_800 * 4].iter().all(|&b| b == 0));
    }

    #[test]
    fn timed_session_transitions_to_not_running_and_duplicate_label_stops_first_worker() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-lifecycle", "timed-replace");
        let label = "lifecycle-unit-test".to_string();

        // 1. Timed session finishes on its own and flips status running -> false.
        let p1 = dir.join("timed.wav");
        let req1 = CaptureRequest::simple(p1.clone(), 48_000, 2, 16, 0.0, label.clone());
        let src1 = Box::new(FixtureSource::tone(1.0, 48_000, 2, 440.0, 0.5));
        let started =
            start_with_source(label.clone(), req1, src1, Some(Duration::from_millis(100))).unwrap();
        assert!(started.running);

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let st = session_status(&label).unwrap();
            if st["running"] == json!(false) {
                assert!(st["report"].is_object());
                assert_eq!(st["report"]["running"], json!(false));
                assert_eq!(st["report"]["frames"], json!(4_800));
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed session never transitioned running -> false: {st}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        // 2. Starting an active indefinite session and then replacing it with the
        //    same label cleanly stops and finalizes the first worker.
        let p2 = dir.join("first-long.wav");
        let req2 = CaptureRequest::simple(p2.clone(), 48_000, 2, 16, 0.0, label.clone());
        let src2 = Box::new(FixtureSource::tone(1.0, 48_000, 2, 440.0, 0.5));
        start_with_source(label.clone(), req2, src2, None).unwrap();
        let write_deadline = Instant::now() + Duration::from_secs(5);
        while session_status(&label)
            .ok()
            .and_then(|st| st["frames"].as_u64())
            .unwrap_or(0)
            == 0
        {
            assert!(
                Instant::now() < write_deadline,
                "first session never wrote audio frames"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        let p3 = dir.join("replacement.wav");
        let req3 = CaptureRequest::simple(p3.clone(), 48_000, 2, 16, 0.0, label.clone());
        let src3 = Box::new(FixtureSource::tone(1.0, 48_000, 2, 880.0, 0.4));
        let replaced =
            start_with_source(label.clone(), req3, src3, Some(Duration::from_millis(100))).unwrap();
        assert!(replaced.running);

        // The first worker must have been stopped and finalized its WAV header!
        let first_raw = std::fs::read(&p2).unwrap();
        let first_hdr = parse_wav_header(&first_raw).unwrap();
        assert!(
            first_hdr.data_size > 0,
            "replaced worker must finalize its file"
        );

        let final_report = stop_session(&label).unwrap();
        assert!(!final_report.running);
        assert_eq!(final_report.output, p3);
        assert!(session_status(&label).is_err());
    }

    #[test]
    fn the_desktop_track_carries_the_channel_count() {
        let track = desktop_track("Desktop", 2);
        assert_eq!(track.name, "Desktop");
        assert_eq!(track.channels, 2);
        assert_eq!(track.sync_offset_ms, 0.0);
    }

    #[test]
    fn desktop_audio_routes_into_a_mixer_and_mixes() {
        let _ledger_guard = ledger_test_lock();
        let source = FixtureSource::tone(1.0, 48_000, 2, 440.0, 0.5);
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-mixer", "route");
        let request = CaptureRequest::simple(dir.join("capture.wav"), 48_000, 2, 16, 0.0, "mixer");
        let report = capture_to_file(
            &source,
            &request,
            Some(Duration::from_millis(100)),
            &AtomicBool::new(false),
        )
        .unwrap();
        let captured = std::fs::read(&report.output).unwrap();
        let parsed = parse_wav_header(&captured).unwrap();
        let pcm = &captured[parsed.data_offset..parsed.data_offset + parsed.data_size as usize];
        let mut samples = Vec::with_capacity(pcm.len() / 2);
        for pair in pcm.chunks_exact(2) {
            samples.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32_767.0);
        }
        let mut mixer = Mixer::new(48_000);
        let bus = mixer
            .add_bus(BusSettings {
                name: "desktop".to_owned(),
                channels: 2,
                ..Default::default()
            })
            .unwrap();
        let index = route_into_mixer(&mut mixer, "Desktop", 2).unwrap();
        assert_eq!(index, 0);
        let mut settings = mixer.track_settings(index).unwrap().clone();
        settings.routes.push(Route::post_fader(bus, 0.0));
        mixer.set_track_settings(index, settings).unwrap();
        let block = capture_block(&samples, 2).unwrap();
        let mixed = mix_sources(&mut mixer, &[block]).unwrap();
        assert!(mixed.output.peak() > 0.0);
    }

    #[test]
    fn an_unknown_action_is_rejected() {
        let error = operation(&json!({ "action": "nonsense" })).unwrap_err();
        assert!(error.contains("unknown desktop audio action"));
    }

    #[test]
    fn a_bit_depth_outside_the_supported_set_is_rejected() {
        let input = json!({ "action": "start", "output": "/tmp/x.wav", "bit_depth": 8 });
        let error = CaptureRequest::from_input(&input, PathBuf::from("/tmp/x.wav")).unwrap_err();
        assert!(error.contains("bit_depth"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_device_enumeration_reports_real_mix_metadata() {
        let devices = list_devices().expect("WASAPI device enumeration should succeed on Windows");
        for dev in &devices {
            assert!(!dev.id.is_empty(), "endpoint id must not be empty");
            assert!(!dev.name.is_empty(), "endpoint name must not be empty");
            assert!(
                dev.sample_rate > 0,
                "WASAPI endpoint {} reported zero sample_rate",
                dev.name
            );
            assert!(
                dev.channels > 0,
                "WASAPI endpoint {} reported zero channels",
                dev.name
            );
        }
    }

    #[test]
    fn native_format_capture_enforces_queue_limit_from_actual_source_format() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-limit", "native-actual");
        let path = dir.join("native_12ch_96k.wav");
        // 96 kHz, 12 channels => 1 second Standard limit = 1,152,000 samples (12x larger than 48 kHz stereo's 96,000).
        // Each read yields 10,000 frames * 12 ch = 120,000 samples, which WOULD overflow a stale 48 kHz stereo
        // limit (96,000) but fits comfortably inside the true native 96 kHz 12ch limit (1,152,000).
        let source = FixtureSource::multichannel_tones(0.5, 96_000, 12, 150.0, 0.5)
            .with_chunk_frames(10_000);
        // Simulate a stale pre-open 48 kHz stereo limit being set before capture starts.
        source
            .set_queue_limit_samples(Some(NATIVE_SAMPLE_RATE as usize * NATIVE_CHANNELS as usize));
        let mut req = CaptureRequest::simple(path.clone(), 0, 0, 32, 0.0, "native-12ch");
        req.native_format = true;
        req.resource_mode = Some(ResourceMode::Standard);
        let report = capture_to_file(
            &source,
            &req,
            Some(Duration::from_millis(125)),
            &AtomicBool::new(false),
        )
        .expect("capture must sync queue limit to actual 96 kHz 12ch source format");
        let (_, expected_limit) =
            resolve_queue_limit_samples(96_000, 12, None, Some(ResourceMode::Standard));
        assert_eq!(report.queue_limit_samples, expected_limit);
        assert_eq!(source.queue_limit_samples(), expected_limit);
        assert_eq!(report.sample_rate, 96_000);
        assert_eq!(report.channels, 12);
        let parsed = parse_wav_header(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(parsed.sample_rate, 96_000);
        assert_eq!(parsed.channels, 12);
    }

    fn ledger_test_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        lock(&LOCK)
    }

    #[test]
    fn explicit_zero_queue_limit_preserves_unlimited_queue_while_accounting_actual_memory() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-unlimited", "memory-acct");
        let path = dir.join("unlimited_burst.wav");
        // Single burst of 96,000 frames * 4 ch = 384,000 f32 samples = 1,536,000 bytes (> 1s Standard queue cap).
        let burst_frames = 96_000usize;
        let channels = 4u16;
        let expected_burst_bytes = (burst_frames * usize::from(channels) * 4) as u64;
        let source = FixtureSource::multichannel_tones(0.5, 48_000, channels, 220.0, 0.4)
            .with_chunk_frames(burst_frames);
        let mut req = CaptureRequest::simple(path.clone(), 0, 0, 16, 0.0, "unlimited-mem");
        req.native_format = true;
        req.resource_mode = Some(ResourceMode::Standard);
        req.queue_limit_ms = Some(0);

        let before_headroom = memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .headroom_system();

        let report = capture_to_file(
            &source,
            &req,
            Some(Duration::from_millis(200)),
            &AtomicBool::new(false),
        )
        .expect("queue_limit_ms=0 must allow bursts exceeding Standard's 1s queue cap");

        let write_buffer_bytes =
            resolve_write_buffer_bytes(req.write_buffer_bytes, Some(ResourceMode::Standard)) as u64;
        let chunk_frames =
            resolve_chunk_frames(req.chunk_frames, Some(ResourceMode::Standard)) as u64;
        let expected_base_bytes = write_buffer_bytes
            + (u64::from(channels) * 4)
            + (chunk_frames * u64::from(channels) * 2);
        let expected_exact_peak = expected_base_bytes + expected_burst_bytes;

        assert!(report.queue_unlimited, "queue_unlimited must be true");
        assert_eq!(report.queue_limit_samples, None);
        assert_eq!(
            report.peak_memory_bytes, expected_exact_peak,
            "peak_memory_bytes ({}) must count the burst allocation exactly once (expected {expected_exact_peak}, double-count would be {})",
            report.peak_memory_bytes,
            expected_base_bytes + expected_burst_bytes * 2
        );
        assert_eq!(
            report.reserved_memory_bytes, expected_exact_peak,
            "reserved_memory_bytes ({}) must match exact single-counted peak ({expected_exact_peak})",
            report.reserved_memory_bytes
        );
        let report_json = report.to_json();
        assert_eq!(report_json["queue_unlimited"], json!(true));
        assert_eq!(
            report_json["peak_memory_bytes"].as_u64().unwrap(),
            expected_exact_peak
        );
        assert_eq!(
            report_json["reserved_memory_bytes"].as_u64().unwrap(),
            expected_exact_peak
        );

        // Reservation must be cleanly released after capture finishes.
        let after_headroom = memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .headroom_system();
        assert_eq!(after_headroom, before_headroom);
    }

    #[cfg(windows)]
    #[test]
    fn windows_per_process_open_source_and_error_surfacing_work_on_real_os() {
        // Explicit app_audio without target or with nonexistent target must fail, never fall back.
        assert!(open_source_with_budget(
            Some("app_audio"),
            None,
            SourceTargetKind::Application,
            None,
            Some(ResourceMode::Standard),
        )
        .is_err());
        assert!(open_source_with_budget(
            Some("app_audio:nonexistent_app_xyz_999"),
            None,
            SourceTargetKind::Application,
            None,
            Some(ResourceMode::Standard),
        )
        .is_err());
        assert!(open_source_with_budget(
            Some("pid:4294967292"),
            None,
            SourceTargetKind::Application,
            None,
            Some(ResourceMode::Standard),
        )
        .is_err());

        // Real Windows per-process loopback via ActivateAudioInterfaceAsync for the current PID.
        let pid_sel = format!("pid:{}", std::process::id());
        let src = open_source_with_budget(
            Some(&pid_sel),
            None,
            SourceTargetKind::Application,
            None,
            Some(ResourceMode::Standard),
        )
        .expect("Windows per-process loopback should open for current process");
        assert!(
            src.describe().contains("wasapi application audio loopback"),
            "unexpected describe: {}",
            src.describe()
        );
        let (_, expected_limit) = resolve_queue_limit_samples(
            src.sample_rate(),
            src.channels(),
            None,
            Some(ResourceMode::Standard),
        );
        assert_eq!(
            src.queue_limit_samples(),
            expected_limit,
            "opened source queue limit must match its actual native format"
        );
        // WasapiSource transfers ownership of drained Vecs directly to the caller
        // and holds no separate internal queue allocation (must never double-count).
        let _ = src.read().unwrap();
        assert_eq!(
            src.queued_memory_bytes(),
            0,
            "WasapiSource must report 0 internal queued_memory_bytes so chunks are counted once"
        );
        assert_eq!(
            src.peak_memory_bytes(),
            0,
            "WasapiSource must report 0 internal peak_memory_bytes so chunks are counted once"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_real_desktop_and_per_process_multichannel_capture_verify_live_samples_and_memory() {
        let _ledger_guard = ledger_test_lock();
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-real", "win-multich");
        let stop_play = Arc::new(AtomicBool::new(false));
        let stop_flag = stop_play.clone();

        // Play real dual-tone audio (440 Hz L, 880 Hz R) through OS audio playback
        // so both desktop monitor loopback and per-process loopback receive live audio.
        let player = std::thread::spawn(move || {
            let mut sink = disc_os_ffi::audio_out::AudioOutputSink::open(48_000, true);
            let chunk_frames = 960usize;
            let mut buf = vec![0i16; chunk_frames * 2];
            let mut frame_idx = 0u64;
            while !stop_flag.load(Ordering::Acquire) {
                for f in 0..chunk_frames {
                    let t = (frame_idx + f as u64) as f32 / 48_000.0;
                    buf[f * 2] =
                        ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.18 * 32_767.0) as i16;
                    buf[f * 2 + 1] =
                        ((2.0 * std::f32::consts::PI * 880.0 * t).sin() * 0.18 * 32_767.0) as i16;
                }
                frame_idx += chunk_frames as u64;
                sink.write_pcm_i16(&buf, 48_000, 2);
                std::thread::sleep(Duration::from_millis(12));
            }
        });
        std::thread::sleep(Duration::from_millis(60));

        // 1. Real Windows per-process 6-channel (5.1) capture via WASAPI.
        let pid_sel = format!("pid:{}", std::process::id());
        let src_6ch = open_source_with_budget_and_format(
            Some(&pid_sel),
            None,
            SourceTargetKind::Application,
            Some(0),
            Some(ResourceMode::Standard),
            6,
            48_000,
        )
        .expect("real Windows 6ch per-process loopback should open");
        assert_eq!(
            src_6ch.channels(),
            6,
            "WASAPI per-process loopback must open 6 channels"
        );
        assert_eq!(src_6ch.queued_memory_bytes(), 0);

        let proc_6ch_wav = dir.join("real_process_6ch.wav");
        let mut req_6ch =
            CaptureRequest::simple(proc_6ch_wav.clone(), 48_000, 6, 32, 0.0, "real-proc-6ch");
        req_6ch.queue_limit_ms = Some(0);
        req_6ch.resource_mode = Some(ResourceMode::Standard);
        let rep_6ch = capture_to_file(
            &*src_6ch,
            &req_6ch,
            Some(Duration::from_millis(250)),
            &AtomicBool::new(false),
        )
        .expect("real 6ch per-process capture should succeed");
        assert_eq!(src_6ch.queued_memory_bytes(), 0);
        assert_eq!(rep_6ch.native_channels, 6);
        assert_eq!(rep_6ch.channels, 6);
        assert!(
            rep_6ch.frames >= 4_000,
            "too few 6ch frames: {}",
            rep_6ch.frames
        );
        assert!(
            rep_6ch.peak > 0.01,
            "real 6ch per-process capture was silent: {}",
            rep_6ch.peak
        );
        let raw_6ch = std::fs::read(&proc_6ch_wav).unwrap();
        let hdr_6ch = parse_wav_header(&raw_6ch).unwrap();
        assert_eq!(hdr_6ch.channels, 6);
        assert_eq!(hdr_6ch.sample_rate, 48_000);
        assert_eq!(hdr_6ch.bit_depth, 32);
        assert_eq!(hdr_6ch.data_size, rep_6ch.frames * 6 * 4);

        // 2. Real Windows desktop monitor capture (native format + 6-channel multichannel output).
        let mon_src = open_source_with_budget(
            None,
            None,
            SourceTargetKind::Monitor,
            Some(0),
            Some(ResourceMode::Standard),
        )
        .expect("real Windows desktop monitor loopback should open");
        let mon_wav = dir.join("real_desktop_6ch.wav");
        let mut req_mon =
            CaptureRequest::simple(mon_wav.clone(), 48_000, 6, 32, 0.0, "real-desktop-6ch");
        req_mon.queue_limit_ms = Some(0);
        req_mon.resource_mode = Some(ResourceMode::Standard);
        let rep_mon = capture_to_file(
            &*mon_src,
            &req_mon,
            Some(Duration::from_millis(250)),
            &AtomicBool::new(false),
        )
        .expect("real desktop monitor multichannel capture should succeed");
        assert_eq!(mon_src.queued_memory_bytes(), 0);
        assert_eq!(rep_mon.channels, 6);
        assert!(rep_mon.frames >= 4_000);
        assert!(
            rep_mon.peak > 0.01,
            "real desktop monitor capture was silent: {}",
            rep_mon.peak
        );
        let raw_mon = std::fs::read(&mon_wav).unwrap();
        let hdr_mon = parse_wav_header(&raw_mon).unwrap();
        assert_eq!(hdr_mon.channels, 6);
        assert_eq!(hdr_mon.sample_rate, 48_000);
        assert_eq!(hdr_mon.bit_depth, 32);
        assert_eq!(hdr_mon.data_size, rep_mon.frames * 6 * 4);

        stop_play.store(true, Ordering::Release);
        let _ = player.join();
    }
}
