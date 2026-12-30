//! Capture performance monitoring and load warnings.
//!
//! Live capture and recording answer to the machine they run on. When the
//! host gets busy, the picture pipeline slows: encoders take longer, the
//! grabber falls behind, the audio ring starves and the output writer
//! queues. This module watches those effects as they happen and turns them
//! into operator-readable warnings, without ever stopping or discarding a
//! recording because of one.
//!
//! Every capture loop feeds per-frame observations into a
//! [`CapturePerformanceMonitor`]:
//!
//! - CPU and memory load, sampled through the shared platform abstractions
//!   (`disc_os_ffi::cpu_load`, `memory_budget::measure_system`,
//!   `disc_os_ffi::fs::process_memory_usage`). A platform that cannot
//!   answer reports `None`; missing telemetry is never fabricated as zero.
//! - Render time (grab, fit and composite work before the encode step).
//! - Encoder time (the codec conversion of one frame).
//! - Output write lag (how far one frame's write fell behind its budget).
//! - Dropped frames (frames the grabber missed, filled by duplicates or
//!   never encoded) and audio underruns (frames whose audio the ring could
//!   not supply).
//!
//! Thresholds are runtime configuration: every warning and critical level,
//! the evaluation window, the sample ring capacity and the persistence
//! period live under `capture_performance.*` in the settings registry, so
//! the command line, the served RPC surface and the settings panel all
//! change the same numbers. Warnings are evaluated per window: a metric at
//! or above its warning level raises a warning, at or above its critical
//! level raises a critical warning. The recording keeps going either way.
//!
//! While a capture runs, the monitor is attached to a process-wide live
//! registry so the native interface can paint the current numbers, and a
//! snapshot is persisted into `capture_performance.json` so a command-line
//! or served query in another process sees the same live view. When the
//! capture stops, the operator may have the monitor record a local
//! diagnostic summary alongside the media (`capture_performance.record_summary`):
//! a `<name>.capture-performance.json` file next to the recorded file that
//! carries the aggregates, the warnings that fired and the threshold
//! snapshot. The summary carries measurements only — no host name, no user
//! name, no directory listings — so nothing identifying travels with the
//! media.

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub type R<T> = Result<T, String>;

/// The operation name the command line, the RPC surface and the settings
/// registry all know this feature by.
pub const OPERATION: &str = "capture_performance";

/// The actions the operation accepts.
pub const ACTIONS: &[&str] = &[
    "status",
    "thresholds",
    "enable",
    "disable",
    "reset",
    "summary",
];

/// Settings keys owned by this module.
pub const KEY_ENABLED: &str = "capture_performance.enabled";
pub const KEY_RECORD_SUMMARY: &str = "capture_performance.record_summary";
pub const KEY_CPU_WARN: &str = "capture_performance.cpu_warn_percent";
pub const KEY_CPU_CRITICAL: &str = "capture_performance.cpu_critical_percent";
pub const KEY_MEMORY_WARN: &str = "capture_performance.memory_warn_percent";
pub const KEY_MEMORY_CRITICAL: &str = "capture_performance.memory_critical_percent";
pub const KEY_ENCODER_WARN: &str = "capture_performance.encoder_ms_warn";
pub const KEY_ENCODER_CRITICAL: &str = "capture_performance.encoder_ms_critical";
pub const KEY_RENDER_WARN: &str = "capture_performance.render_ms_warn";
pub const KEY_RENDER_CRITICAL: &str = "capture_performance.render_ms_critical";
pub const KEY_WRITE_LAG_WARN: &str = "capture_performance.write_lag_ms_warn";
pub const KEY_WRITE_LAG_CRITICAL: &str = "capture_performance.write_lag_ms_critical";
pub const KEY_DROPPED_WARN: &str = "capture_performance.dropped_frames_warn";
pub const KEY_DROPPED_CRITICAL: &str = "capture_performance.dropped_frames_critical";
pub const KEY_UNDERRUN_WARN: &str = "capture_performance.audio_underruns_warn";
pub const KEY_UNDERRUN_CRITICAL: &str = "capture_performance.audio_underruns_critical";
pub const KEY_WINDOW_FRAMES: &str = "capture_performance.window_frames";
pub const KEY_RING_CAPACITY: &str = "capture_performance.ring_capacity";
pub const KEY_PERSIST_EVERY: &str = "capture_performance.persist_every_frames";

pub const KEY_SAMPLE_EVERY: &str = "capture_performance.sample_every_frames";

/// The persisted live-record file name inside the data directory.
pub const STATE_FILE: &str = "capture_performance.json";

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_millis() as u64)
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// System load
// ---------------------------------------------------------------------------

/// A whole-machine load reading. Every field is optional: a platform that
/// cannot answer a question leaves it `None` rather than reporting zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SystemLoad {
    /// Busy CPU time as a percentage of wall time since the previous sample.
    pub cpu_load_percent: Option<f64>,
    /// Used system memory as a percentage of measured usable memory.
    pub memory_load_percent: Option<f64>,
    /// Resident memory of this process, in bytes.
    pub process_memory_bytes: Option<u64>,
}

/// A delta CPU meter: the first measurement arms the baseline, every later
/// measurement reports the busy fraction since the previous one.
#[derive(Debug, Default)]
pub struct CpuLoadMeter {
    previous: Option<disc_os_ffi::cpu_load::CpuTimes>,
}

impl CpuLoadMeter {
    /// Build an unarmed meter.
    pub fn new() -> Self {
        Self::default()
    }

    /// One busy-percent reading, or `None` when the platform does not
    /// answer or the meter has no baseline yet.
    pub fn measure(&mut self) -> Option<f64> {
        let current = disc_os_ffi::cpu_load::system_cpu_times()?;
        let previous = self.previous.replace(current)?;
        disc_os_ffi::cpu_load::busy_percent_between(previous, current)
    }
}

/// Read one whole-machine load sample through the shared platform
/// abstractions. The CPU meter is owned by the caller so consecutive
/// samples measure the interval between them.
pub fn measure_system_load(cpu: &mut CpuLoadMeter) -> SystemLoad {
    let capacity = crate::memory_budget::measure_system();
    let memory_load_percent = if capacity.system_total > 0 {
        let available = capacity.system_available.min(capacity.system_total);
        Some(((capacity.system_total - available) as f64 / capacity.system_total as f64) * 100.0)
    } else {
        None
    };
    let process_memory_bytes = disc_os_ffi::fs::process_memory_usage().map(|(used, _)| used);
    SystemLoad {
        cpu_load_percent: cpu.measure(),
        memory_load_percent,
        process_memory_bytes,
    }
}

// ---------------------------------------------------------------------------
// Thresholds
// ---------------------------------------------------------------------------

/// The runtime-configurable warning levels. Every level has a warning and a
/// critical threshold; a metric at or above its warning level raises a
/// warning, at or above its critical level raises a critical warning.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct PerformanceThresholds {
    /// Whole-machine CPU load that raises a warning, percent.
    pub cpu_warn_percent: f64,
    /// Whole-machine CPU load that raises a critical warning, percent.
    pub cpu_critical_percent: f64,
    /// Used system memory that raises a warning, percent.
    pub memory_warn_percent: f64,
    /// Used system memory that raises a critical warning, percent.
    pub memory_critical_percent: f64,
    /// One frame's encode time that raises a warning, milliseconds.
    pub encoder_ms_warn: f64,
    /// One frame's encode time that raises a critical warning, milliseconds.
    pub encoder_ms_critical: f64,
    /// One frame's render time that raises a warning, milliseconds.
    pub render_ms_warn: f64,
    /// One frame's render time that raises a critical warning, milliseconds.
    pub render_ms_critical: f64,
    /// One frame's output write lag that raises a warning, milliseconds.
    pub write_lag_ms_warn: f64,
    /// One frame's output write lag that raises a critical warning, milliseconds.
    pub write_lag_ms_critical: f64,
    /// Dropped frames per evaluation window that raise a warning.
    pub dropped_frames_warn: u64,
    /// Dropped frames per evaluation window that raise a critical warning.
    pub dropped_frames_critical: u64,
    /// Audio underruns per evaluation window that raise a warning.
    pub audio_underruns_warn: u64,
    /// Audio underruns per evaluation window that raise a critical warning.
    pub audio_underruns_critical: u64,
    /// Frames per evaluation window. The window bounds how often rate and
    /// level metrics are judged; it is configuration, never a cap.
    pub window_frames: u64,
    /// Samples the monitor keeps. Zero keeps every sample; any other value
    /// evicts the oldest beyond it.
    pub ring_capacity: u64,
}

impl Default for PerformanceThresholds {
    fn default() -> Self {
        Self {
            cpu_warn_percent: 70.0,
            cpu_critical_percent: 90.0,
            memory_warn_percent: 75.0,
            memory_critical_percent: 90.0,
            encoder_ms_warn: 33.0,
            encoder_ms_critical: 66.0,
            render_ms_warn: 33.0,
            render_ms_critical: 66.0,
            write_lag_ms_warn: 25.0,
            write_lag_ms_critical: 100.0,
            dropped_frames_warn: 30,
            dropped_frames_critical: 150,
            audio_underruns_warn: 5,
            audio_underruns_critical: 25,
            window_frames: 30,
            ring_capacity: 240,
        }
    }
}

impl PerformanceThresholds {
    /// The threshold field names in report order, as they appear in the
    /// `thresholds` JSON object.
    pub const FIELDS: &'static [&'static str] = &[
        "cpu_warn_percent",
        "cpu_critical_percent",
        "memory_warn_percent",
        "memory_critical_percent",
        "encoder_ms_warn",
        "encoder_ms_critical",
        "render_ms_warn",
        "render_ms_critical",
        "write_lag_ms_warn",
        "write_lag_ms_critical",
        "dropped_frames_warn",
        "dropped_frames_critical",
        "audio_underruns_warn",
        "audio_underruns_critical",
        "window_frames",
        "ring_capacity",
    ];

    /// Refuse a level set that contradicts itself: every warning at or
    /// below its critical level, percentages within 0..=100, millisecond
    /// levels non-negative and the evaluation window at least one frame.
    pub fn validate(&self) -> R<()> {
        let pairs: [(&str, f64, f64); 5] = [
            (
                "cpu_warn_percent",
                self.cpu_warn_percent,
                self.cpu_critical_percent,
            ),
            (
                "memory_warn_percent",
                self.memory_warn_percent,
                self.memory_critical_percent,
            ),
            (
                "encoder_ms_warn",
                self.encoder_ms_warn,
                self.encoder_ms_critical,
            ),
            (
                "render_ms_warn",
                self.render_ms_warn,
                self.render_ms_critical,
            ),
            (
                "write_lag_ms_warn",
                self.write_lag_ms_warn,
                self.write_lag_ms_critical,
            ),
        ];
        for (name, warn, critical) in pairs {
            if !warn.is_finite() || warn < 0.0 {
                return Err(format!(
                    "{OPERATION}.{name} must be a number of at least zero"
                ));
            }
            if !critical.is_finite() || critical < 0.0 {
                let critical_name = format!("{name}").replacen("_warn", "_critical", 1);
                return Err(format!(
                    "{OPERATION}.{critical_name} must be a number of at least zero"
                ));
            }
            if warn > critical {
                return Err(format!(
                    "{OPERATION}.{name} ({warn}) must not exceed its critical level"
                ));
            }
        }
        for name in [
            "cpu_warn_percent",
            "cpu_critical_percent",
            "memory_warn_percent",
            "memory_critical_percent",
        ] {
            let value = match name {
                "cpu_warn_percent" => self.cpu_warn_percent,
                "cpu_critical_percent" => self.cpu_critical_percent,
                "memory_warn_percent" => self.memory_warn_percent,
                _ => self.memory_critical_percent,
            };
            if value > 100.0 {
                return Err(format!(
                    "{OPERATION}.{name} ({value}) must not exceed 100 percent"
                ));
            }
        }
        if self.dropped_frames_warn > self.dropped_frames_critical {
            return Err(format!(
                "{OPERATION}.dropped_frames_warn ({}) must not exceed its critical level",
                self.dropped_frames_warn
            ));
        }
        if self.audio_underruns_warn > self.audio_underruns_critical {
            return Err(format!(
                "{OPERATION}.audio_underruns_warn ({}) must not exceed its critical level",
                self.audio_underruns_warn
            ));
        }
        if self.window_frames < 1 {
            return Err(format!(
                "{OPERATION}.window_frames ({}) must be at least one frame",
                self.window_frames
            ));
        }
        Ok(())
    }

    /// Repair a level set read from configuration so a running capture
    /// never dies on a bad number: percentages clamp to 0..=100, a warning
    /// above its critical level raises the critical level to match, and the
    /// window never drops below one frame.
    pub fn normalize(&mut self) {
        let clamp_pct = |value: f64| value.clamp(0.0, 100.0);
        self.cpu_warn_percent = clamp_pct(self.cpu_warn_percent);
        self.cpu_critical_percent = clamp_pct(self.cpu_critical_percent);
        self.memory_warn_percent = clamp_pct(self.memory_warn_percent);
        self.memory_critical_percent = clamp_pct(self.memory_critical_percent);
        for value in [
            &mut self.encoder_ms_warn,
            &mut self.encoder_ms_critical,
            &mut self.render_ms_warn,
            &mut self.render_ms_critical,
            &mut self.write_lag_ms_warn,
            &mut self.write_lag_ms_critical,
        ] {
            if !value.is_finite() || *value < 0.0 {
                *value = 0.0;
            }
        }
        self.cpu_critical_percent = self.cpu_critical_percent.max(self.cpu_warn_percent);
        self.memory_critical_percent = self.memory_critical_percent.max(self.memory_warn_percent);
        self.encoder_ms_critical = self.encoder_ms_critical.max(self.encoder_ms_warn);
        self.render_ms_critical = self.render_ms_critical.max(self.render_ms_warn);
        self.write_lag_ms_critical = self.write_lag_ms_critical.max(self.write_lag_ms_warn);
        self.dropped_frames_critical = self.dropped_frames_critical.max(self.dropped_frames_warn);
        self.audio_underruns_critical =
            self.audio_underruns_critical.max(self.audio_underruns_warn);
        self.window_frames = self.window_frames.max(1);
    }

    /// The thresholds as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "cpu_warn_percent": self.cpu_warn_percent,
            "cpu_critical_percent": self.cpu_critical_percent,
            "memory_warn_percent": self.memory_warn_percent,
            "memory_critical_percent": self.memory_critical_percent,
            "encoder_ms_warn": self.encoder_ms_warn,
            "encoder_ms_critical": self.encoder_ms_critical,
            "render_ms_warn": self.render_ms_warn,
            "render_ms_critical": self.render_ms_critical,
            "write_lag_ms_warn": self.write_lag_ms_warn,
            "write_lag_ms_critical": self.write_lag_ms_critical,
            "dropped_frames_warn": self.dropped_frames_warn,
            "dropped_frames_critical": self.dropped_frames_critical,
            "audio_underruns_warn": self.audio_underruns_warn,
            "audio_underruns_critical": self.audio_underruns_critical,
            "window_frames": self.window_frames,
            "ring_capacity": self.ring_capacity,
        })
    }

    /// Read a whole threshold set from the settings registry, falling back
    /// to the built-in default for any key the registry cannot answer and
    /// normalizing the result so a running capture never dies on it.
    pub fn from_registry(registry: &crate::settings_registry::SettingsRegistry) -> Self {
        let float = |key: &str, fallback: f64| registry.get_float(key).unwrap_or(fallback);
        let int = |key: &str, fallback: u64| registry.get_u64(key).unwrap_or(fallback);
        let mut thresholds = Self {
            cpu_warn_percent: float(KEY_CPU_WARN, 70.0),
            cpu_critical_percent: float(KEY_CPU_CRITICAL, 90.0),
            memory_warn_percent: float(KEY_MEMORY_WARN, 75.0),
            memory_critical_percent: float(KEY_MEMORY_CRITICAL, 90.0),
            encoder_ms_warn: float(KEY_ENCODER_WARN, 33.0),
            encoder_ms_critical: float(KEY_ENCODER_CRITICAL, 66.0),
            render_ms_warn: float(KEY_RENDER_WARN, 33.0),
            render_ms_critical: float(KEY_RENDER_CRITICAL, 66.0),
            write_lag_ms_warn: float(KEY_WRITE_LAG_WARN, 25.0),
            write_lag_ms_critical: float(KEY_WRITE_LAG_CRITICAL, 100.0),
            dropped_frames_warn: int(KEY_DROPPED_WARN, 30),
            dropped_frames_critical: int(KEY_DROPPED_CRITICAL, 150),
            audio_underruns_warn: int(KEY_UNDERRUN_WARN, 5),
            audio_underruns_critical: int(KEY_UNDERRUN_CRITICAL, 25),
            window_frames: int(KEY_WINDOW_FRAMES, 30),
            ring_capacity: int(KEY_RING_CAPACITY, 240),
        };
        thresholds.normalize();
        thresholds
    }

    /// Write the whole threshold set into the settings registry.
    pub fn set_registry(&self, registry: &mut crate::settings_registry::SettingsRegistry) -> R<()> {
        put_float(registry, KEY_CPU_WARN, self.cpu_warn_percent)?;
        put_float(registry, KEY_CPU_CRITICAL, self.cpu_critical_percent)?;
        put_float(registry, KEY_MEMORY_WARN, self.memory_warn_percent)?;
        put_float(registry, KEY_MEMORY_CRITICAL, self.memory_critical_percent)?;
        put_float(registry, KEY_ENCODER_WARN, self.encoder_ms_warn)?;
        put_float(registry, KEY_ENCODER_CRITICAL, self.encoder_ms_critical)?;
        put_float(registry, KEY_RENDER_WARN, self.render_ms_warn)?;
        put_float(registry, KEY_RENDER_CRITICAL, self.render_ms_critical)?;
        put_float(registry, KEY_WRITE_LAG_WARN, self.write_lag_ms_warn)?;
        put_float(registry, KEY_WRITE_LAG_CRITICAL, self.write_lag_ms_critical)?;
        put_int(registry, KEY_DROPPED_WARN, self.dropped_frames_warn)?;
        put_int(registry, KEY_DROPPED_CRITICAL, self.dropped_frames_critical)?;
        put_int(registry, KEY_UNDERRUN_WARN, self.audio_underruns_warn)?;
        put_int(
            registry,
            KEY_UNDERRUN_CRITICAL,
            self.audio_underruns_critical,
        )?;
        put_int(registry, KEY_WINDOW_FRAMES, self.window_frames)?;
        put_int(registry, KEY_RING_CAPACITY, self.ring_capacity)?;
        Ok(())
    }
}

fn put_float(
    registry: &mut crate::settings_registry::SettingsRegistry,
    key: &str,
    value: f64,
) -> R<()> {
    use crate::settings_registry::SettingValue;
    registry
        .set_user(key, SettingValue::Float(value))
        .map_err(|e| e.to_string())
}

fn put_int(
    registry: &mut crate::settings_registry::SettingsRegistry,
    key: &str,
    value: u64,
) -> R<()> {
    use crate::settings_registry::SettingValue;
    registry
        .set_user(key, SettingValue::Int(i128::from(value)))
        .map_err(|e| e.to_string())
}

/// Apply one `thresholds` patch object onto a threshold set. Unknown keys
/// and non-numeric values are refused by name; the caller validates the
/// merged result.
pub fn apply_threshold_patch(
    thresholds: &mut PerformanceThresholds,
    patch: &Map<String, Value>,
) -> R<()> {
    let number = |key: &str, value: &Value| -> R<f64> {
        match value {
            Value::Number(number) => number
                .as_f64()
                .ok_or_else(|| format!("{OPERATION} thresholds: {key} must be a number")),
            other => Err(format!(
                "{OPERATION} thresholds: {key} must be a number, got {other}"
            )),
        }
    };
    let whole = |key: &str, value: &Value| -> R<u64> {
        let parsed = number(key, value)?;
        if parsed < 0.0 {
            return Err(format!(
                "{OPERATION} thresholds: {key} must be at least zero"
            ));
        }
        value
            .as_u64()
            .ok_or_else(|| format!("{OPERATION} thresholds: {key} must be a whole number"))
    };
    for (key, value) in patch {
        match key.as_str() {
            "cpu_warn_percent" => thresholds.cpu_warn_percent = number(key, value)?,
            "cpu_critical_percent" => thresholds.cpu_critical_percent = number(key, value)?,
            "memory_warn_percent" => thresholds.memory_warn_percent = number(key, value)?,
            "memory_critical_percent" => thresholds.memory_critical_percent = number(key, value)?,
            "encoder_ms_warn" => thresholds.encoder_ms_warn = number(key, value)?,
            "encoder_ms_critical" => thresholds.encoder_ms_critical = number(key, value)?,
            "render_ms_warn" => thresholds.render_ms_warn = number(key, value)?,
            "render_ms_critical" => thresholds.render_ms_critical = number(key, value)?,
            "write_lag_ms_warn" => thresholds.write_lag_ms_warn = number(key, value)?,
            "write_lag_ms_critical" => thresholds.write_lag_ms_critical = number(key, value)?,
            "dropped_frames_warn" => thresholds.dropped_frames_warn = whole(key, value)?,
            "dropped_frames_critical" => thresholds.dropped_frames_critical = whole(key, value)?,
            "audio_underruns_warn" => thresholds.audio_underruns_warn = whole(key, value)?,
            "audio_underruns_critical" => thresholds.audio_underruns_critical = whole(key, value)?,
            "window_frames" => thresholds.window_frames = whole(key, value)?,
            "ring_capacity" => thresholds.ring_capacity = whole(key, value)?,
            other => {
                return Err(format!(
                    "{OPERATION} thresholds has no {other} field: {}",
                    PerformanceThresholds::FIELDS.join(", ")
                ))
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Severity and warnings
// ---------------------------------------------------------------------------

/// How hard a fired threshold speaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// The metric reached its warning level.
    Warning,
    /// The metric reached its critical level.
    Critical,
}

impl Severity {
    /// The wire name of the severity.
    pub fn wire(&self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }

    /// Parse a wire severity name.
    pub fn from_wire(wire: &str) -> Option<Self> {
        match wire {
            "warning" => Some(Self::Warning),
            "critical" => Some(Self::Critical),
            _ => None,
        }
    }
}

/// One threshold the running capture reached.
#[derive(Clone, Debug, PartialEq)]
pub struct PerformanceWarning {
    /// The metric name the warning belongs to.
    pub metric: String,
    /// How hard the threshold speaks.
    pub severity: Severity,
    /// The measured value, in the metric's unit.
    pub value: f64,
    /// The threshold the value reached, in the metric's unit.
    pub threshold: f64,
    /// The operator-readable sentence.
    pub message: String,
}

impl PerformanceWarning {
    /// The warning as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "metric": self.metric,
            "severity": self.severity.wire(),
            "value": self.value,
            "threshold": self.threshold,
            "message": self.message,
        })
    }

    /// Read one warning back from its JSON form.
    pub fn from_json(value: &Value) -> Option<Self> {
        let metric = value.get("metric")?.as_str()?;
        let is_percent = matches!(metric, "cpu_load_percent" | "memory_load_percent");
        if !is_percent
            && !matches!(
                metric,
                "encoder_ms" | "render_ms" | "write_lag_ms" | "dropped_frames" | "audio_underruns"
            )
        {
            return None;
        }
        let severity = Severity::from_wire(value.get("severity")?.as_str()?)?;
        let measured = value.get("value")?.as_f64()?;
        let threshold = value.get("threshold")?.as_f64()?;
        if !measured.is_finite()
            || !threshold.is_finite()
            || measured < 0.0
            || threshold < 0.0
            || measured < threshold
            || (is_percent && (measured > 100.0 || threshold > 100.0))
        {
            return None;
        }
        let message = value.get("message")?.as_str()?;
        if message.is_empty() {
            return None;
        }
        Some(Self {
            metric: metric.to_owned(),
            severity,
            value: measured,
            threshold,
            message: message.to_owned(),
        })
    }
}

// ---------------------------------------------------------------------------
// Samples and observations
// ---------------------------------------------------------------------------

/// What one capture loop reports for one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameMetrics {
    /// Grab, fit and composite time for the frame, milliseconds.
    pub render_ms: Option<f64>,
    /// Codec conversion time for the frame, milliseconds.
    pub encoder_ms: Option<f64>,
    /// Output write time for the frame, milliseconds. Present only where
    /// the loop measures the write separately from the encode.
    pub write_ms: Option<f64>,
    /// Frames this observation dropped (duplicate fills or missed encodes).
    pub dropped_frames: u64,
    /// Audio underrun events this observation saw.
    pub audio_underruns: u64,
}

impl FrameMetrics {
    /// Split a timed video submission using the sink's cumulative mux time.
    pub fn video(
        render_ms: f64,
        started: Instant,
        before: std::time::Duration,
        after: std::time::Duration,
    ) -> Self {
        let write = after.saturating_sub(before);
        Self {
            render_ms: Some(render_ms),
            encoder_ms: Some(started.elapsed().saturating_sub(write).as_secs_f64() * 1000.0),
            write_ms: (!write.is_zero()).then_some(write.as_secs_f64() * 1000.0),
            ..Self::default()
        }
    }
}

/// One recorded frame sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerformanceSample {
    /// Monotonic sample number from the start of the capture.
    pub seq: u64,
    /// Unix epoch milliseconds when the sample was recorded.
    pub at_ms: u64,
    /// Milliseconds since the capture started.
    pub elapsed_ms: u64,
    /// Render time of the frame, milliseconds.
    pub render_ms: Option<f64>,
    /// Encode time of the frame, milliseconds.
    pub encoder_ms: Option<f64>,
    /// Output write lag of the frame, milliseconds.
    pub write_lag_ms: Option<f64>,
    /// Dropped frames reported with this sample.
    pub dropped_frames: u64,
    /// Audio underruns reported with this sample.
    pub audio_underruns: u64,
    /// Whole-machine CPU load at the sample, percent.
    pub cpu_load_percent: Option<f64>,
    /// Used system memory at the sample, percent.
    pub memory_load_percent: Option<f64>,
    /// Resident process memory at the sample, bytes.
    pub process_memory_bytes: Option<u64>,
}

impl PerformanceSample {
    /// The sample as a JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "seq": self.seq,
            "at_ms": self.at_ms,
            "elapsed_ms": self.elapsed_ms,
            "render_ms": self.render_ms,
            "encoder_ms": self.encoder_ms,
            "write_lag_ms": self.write_lag_ms,
            "dropped_frames": self.dropped_frames,
            "audio_underruns": self.audio_underruns,
            "cpu_load_percent": self.cpu_load_percent,
            "memory_load_percent": self.memory_load_percent,
            "process_memory_bytes": self.process_memory_bytes,
        })
    }

    /// Read one sample back from its JSON form.
    pub fn from_json(value: &Value) -> Option<Self> {
        let optional = |key: &str| value.get(key).and_then(Value::as_f64);
        let optional_bytes = |key: &str| value.get(key).and_then(Value::as_u64);
        Some(Self {
            seq: value.get("seq")?.as_u64()?,
            at_ms: value.get("at_ms")?.as_u64()?,
            elapsed_ms: value.get("elapsed_ms")?.as_u64()?,
            render_ms: optional("render_ms"),
            encoder_ms: optional("encoder_ms"),
            write_lag_ms: optional("write_lag_ms"),
            dropped_frames: value.get("dropped_frames")?.as_u64()?,
            audio_underruns: value.get("audio_underruns")?.as_u64()?,
            cpu_load_percent: optional("cpu_load_percent"),
            memory_load_percent: optional("memory_load_percent"),
            process_memory_bytes: optional_bytes("process_memory_bytes"),
        })
    }
}

// ---------------------------------------------------------------------------
// The monitor
// ---------------------------------------------------------------------------

fn mean_and_max(sum: f64, count: u64, max: f64, unit: &str) -> Value {
    if count == 0 {
        return json!({"avg": null, "max": null, "samples": 0, "unit": unit});
    }
    json!({
        "avg": (sum / count as f64),
        "max": max,
        "samples": count,
        "unit": unit,
    })
}

struct MetricTotals {
    sum: f64,
    count: u64,
    max: f64,
}

impl MetricTotals {
    fn new() -> Self {
        Self {
            sum: 0.0,
            count: 0,
            max: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        self.sum += value;
        self.count += 1;
        if value > self.max {
            self.max = value;
        }
    }

    fn json(&self, unit: &str) -> Value {
        mean_and_max(self.sum, self.count, self.max, unit)
    }
}

/// The running record of one capture: samples, totals, the evaluation
/// window, the warnings that fired and the thresholds that judged them.
/// Warnings never stop the capture; they are reported.
pub struct CapturePerformanceMonitor {
    enabled: bool,
    thresholds: PerformanceThresholds,
    /// The per-frame budget the write lag is measured against, set by the
    /// capture loop that owns the frame rate. A monitor without a budget
    /// reports the raw write time as the lag floor of zero.
    budget_ms: Option<f64>,
    samples: std::collections::VecDeque<PerformanceSample>,
    started: Instant,
    started_ms: u64,
    sequence: u64,
    frames: u64,
    dropped_total: u64,
    underrun_total: u64,
    render: MetricTotals,
    encoder: MetricTotals,
    write_lag: MetricTotals,
    cpu: MetricTotals,
    memory: MetricTotals,
    process_memory_max: Option<u64>,
    window_frames_seen: u64,
    window_render_max: Option<f64>,
    window_encoder_max: Option<f64>,
    window_write_lag_max: Option<f64>,
    window_dropped: u64,
    window_underruns: u64,
    window_cpu: Option<f64>,
    window_memory: Option<f64>,
    warnings: std::collections::VecDeque<PerformanceWarning>,
    warning_count: u64,
    latest_load: SystemLoad,
    active: BTreeMap<String, PerformanceWarning>,
}

impl CapturePerformanceMonitor {
    /// Build a monitor from explicit configuration.
    pub fn new(enabled: bool, thresholds: PerformanceThresholds) -> Self {
        let now_ms = unix_now_ms();
        Self {
            enabled,
            thresholds,
            budget_ms: None,
            samples: std::collections::VecDeque::new(),
            started: Instant::now(),
            started_ms: now_ms,
            sequence: 0,
            frames: 0,
            dropped_total: 0,
            underrun_total: 0,
            render: MetricTotals::new(),
            encoder: MetricTotals::new(),
            write_lag: MetricTotals::new(),
            cpu: MetricTotals::new(),
            memory: MetricTotals::new(),
            process_memory_max: None,
            window_frames_seen: 0,
            window_render_max: None,
            window_encoder_max: None,
            window_write_lag_max: None,
            window_dropped: 0,
            window_underruns: 0,
            window_cpu: None,
            window_memory: None,
            warnings: std::collections::VecDeque::new(),
            warning_count: 0,
            latest_load: SystemLoad::default(),
            active: BTreeMap::new(),
        }
    }

    /// Build a monitor from the runtime settings registry.
    pub fn from_registry(registry: &crate::settings_registry::SettingsRegistry) -> Self {
        let enabled = registry.get_bool(KEY_ENABLED).unwrap_or(true);
        Self::new(enabled, PerformanceThresholds::from_registry(registry))
    }

    /// Whether the monitor records.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Turn monitoring on or off without disturbing the record.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Replace the thresholds in force.
    pub fn set_thresholds(&mut self, thresholds: PerformanceThresholds) {
        self.thresholds = thresholds;
    }

    /// The thresholds in force.
    pub fn thresholds(&self) -> &PerformanceThresholds {
        &self.thresholds
    }

    /// Clear the record: samples, totals, window and warnings.
    pub fn reset(&mut self) {
        self.samples.clear();
        self.sequence = 0;
        self.frames = 0;
        self.dropped_total = 0;
        self.underrun_total = 0;
        self.render = MetricTotals::new();
        self.encoder = MetricTotals::new();
        self.write_lag = MetricTotals::new();
        self.cpu = MetricTotals::new();
        self.memory = MetricTotals::new();
        self.process_memory_max = None;
        self.window_frames_seen = 0;
        self.window_render_max = None;
        self.window_encoder_max = None;
        self.window_write_lag_max = None;
        self.window_dropped = 0;
        self.window_underruns = 0;
        self.window_cpu = None;
        self.window_memory = None;
        self.warnings.clear();
        self.warning_count = 0;
        self.latest_load = SystemLoad::default();
        self.active.clear();
        self.started = Instant::now();
        self.started_ms = unix_now_ms();
    }

    /// Record one frame observation. Returns the warnings this observation
    /// fired, if it closed an evaluation window.
    pub fn observe(
        &mut self,
        metrics: FrameMetrics,
        system_load: Option<SystemLoad>,
    ) -> Vec<PerformanceWarning> {
        if !self.enabled {
            return Vec::new();
        }
        self.sequence += 1;
        self.frames += 1;
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        let write_lag_ms = metrics
            .write_ms
            .map(|write_ms| (write_ms - self.budget_hint_ms()).max(0.0));
        if let Some(load) = system_load {
            self.latest_load = load;
        }
        let sample = PerformanceSample {
            seq: self.sequence,
            at_ms: unix_now_ms(),
            elapsed_ms,
            render_ms: metrics.render_ms,
            encoder_ms: metrics.encoder_ms,
            write_lag_ms,
            dropped_frames: metrics.dropped_frames,
            audio_underruns: metrics.audio_underruns,
            cpu_load_percent: self.latest_load.cpu_load_percent,
            memory_load_percent: self.latest_load.memory_load_percent,
            process_memory_bytes: self.latest_load.process_memory_bytes,
        };
        if let Some(value) = sample.render_ms {
            self.render.add(value);
            self.window_render_max = Some(
                self.window_render_max
                    .map_or(value, |prior| prior.max(value)),
            );
        }
        if let Some(value) = sample.encoder_ms {
            self.encoder.add(value);
            self.window_encoder_max = Some(
                self.window_encoder_max
                    .map_or(value, |prior| prior.max(value)),
            );
        }
        if let Some(value) = sample.write_lag_ms {
            self.write_lag.add(value);
            self.window_write_lag_max = Some(
                self.window_write_lag_max
                    .map_or(value, |prior| prior.max(value)),
            );
        }
        if let Some(load) = system_load {
            if let Some(value) = load.cpu_load_percent {
                self.cpu.add(value);
                self.window_cpu = Some(self.window_cpu.map_or(value, |prior| prior.max(value)));
            }
            if let Some(value) = load.memory_load_percent {
                self.memory.add(value);
                self.window_memory =
                    Some(self.window_memory.map_or(value, |prior| prior.max(value)));
            }
            if let Some(value) = load.process_memory_bytes {
                self.process_memory_max = Some(
                    self.process_memory_max
                        .map_or(value, |current| current.max(value)),
                );
            }
        }
        self.dropped_total += metrics.dropped_frames;
        self.underrun_total += metrics.audio_underruns;
        self.window_dropped += metrics.dropped_frames;
        self.window_underruns += metrics.audio_underruns;
        self.window_frames_seen += 1;

        // The sample ring keeps every sample at capacity zero and evicts the
        // oldest beyond any other capacity.
        self.samples.push_back(sample);
        let capacity = self.thresholds.ring_capacity as usize;
        if capacity > 0 {
            while self.samples.len() > capacity {
                self.samples.pop_front();
            }
        }

        let mut fired = Vec::new();
        if self.window_frames_seen >= self.thresholds.window_frames {
            fired = self.evaluate_window();
            self.record_active(&fired);
            self.window_frames_seen = 0;
            self.window_render_max = None;
            self.window_encoder_max = None;
            self.window_write_lag_max = None;
            self.window_dropped = 0;
            self.window_underruns = 0;
            self.window_cpu = None;
            self.window_memory = None;
        }
        fired
    }

    /// The per-frame budget the write lag is measured against. The monitor
    /// does not know the frame rate; loops that need a budget-derived lag
    /// pass `write_ms` and the session trims it, and a monitor with no
    /// budget hint reports the raw write time as the lag floor of zero.
    fn budget_hint_ms(&self) -> f64 {
        self.budget_ms.unwrap_or(0.0)
    }

    /// Judge the accumulated window against the thresholds and reset it.
    fn evaluate_window(&mut self) -> Vec<PerformanceWarning> {
        let mut fired = Vec::new();
        let thresholds = self.thresholds;
        if let Some(value) = self.window_cpu {
            raise(
                &mut fired,
                "cpu_load_percent",
                thresholds.cpu_warn_percent,
                thresholds.cpu_critical_percent,
                value,
                "%",
            );
        }
        if let Some(value) = self.window_memory {
            raise(
                &mut fired,
                "memory_load_percent",
                thresholds.memory_warn_percent,
                thresholds.memory_critical_percent,
                value,
                "%",
            );
        }
        if let Some(value) = self.window_encoder_max {
            raise(
                &mut fired,
                "encoder_ms",
                thresholds.encoder_ms_warn,
                thresholds.encoder_ms_critical,
                value,
                " ms",
            );
        }
        if let Some(value) = self.window_render_max {
            raise(
                &mut fired,
                "render_ms",
                thresholds.render_ms_warn,
                thresholds.render_ms_critical,
                value,
                " ms",
            );
        }
        if let Some(value) = self.window_write_lag_max {
            raise(
                &mut fired,
                "write_lag_ms",
                thresholds.write_lag_ms_warn,
                thresholds.write_lag_ms_critical,
                value,
                " ms",
            );
        }
        raise(
            &mut fired,
            "dropped_frames",
            thresholds.dropped_frames_warn as f64,
            thresholds.dropped_frames_critical as f64,
            self.window_dropped as f64,
            "",
        );
        raise(
            &mut fired,
            "audio_underruns",
            thresholds.audio_underruns_warn as f64,
            thresholds.audio_underruns_critical as f64,
            self.window_underruns as f64,
            "",
        );
        fired
    }

    /// Judge whatever the window holds at the end of a capture so a short
    /// recording still reports its worst window.
    pub fn evaluate_open_window(&mut self) -> Vec<PerformanceWarning> {
        if !self.enabled || self.window_frames_seen == 0 {
            return Vec::new();
        }
        let fired = self.evaluate_window();
        self.record_active(&fired);
        fired
    }

    fn record_active(&mut self, fired: &[PerformanceWarning]) {
        self.active.clear();
        self.warning_count += fired.len() as u64;
        for warning in fired {
            self.active.insert(warning.metric.clone(), warning.clone());
            self.warnings.push_back(warning.clone());
        }
        // Bound snapshot size on long captures, keeping the lifetime total.
        let capacity = self.thresholds.ring_capacity as usize;
        if capacity > 0 {
            let excess = self.warnings.len().saturating_sub(capacity);
            self.warnings.drain(..excess);
        }
    }

    /// The live view: current numbers, totals, active warnings and the
    /// threshold snapshot.
    pub fn status(&self) -> Value {
        json!({
            "ok": true,
            "operation": OPERATION,
            "action": "status",
            "active": self.enabled,
            "enabled": self.enabled,
            "elapsed_ms": self.started.elapsed().as_millis() as u64,
            "frames": self.frames,
            "dropped_frames": self.dropped_total,
            "audio_underruns": self.underrun_total,
            "latest": self.samples.back().map(PerformanceSample::to_json),
            "totals": {
                "render_ms": self.render.json("ms"),
                "encoder_ms": self.encoder.json("ms"),
                "write_lag_ms": self.write_lag.json("ms"),
                "cpu_load_percent": self.cpu.json("%"),
                "memory_load_percent": self.memory.json("%"),
                "process_memory_bytes_max": self.process_memory_max,
            },
            "warnings": {
                "total": self.warning_count,
                "active": self.active.values().map(PerformanceWarning::to_json).collect::<Vec<_>>(),
            },
            "thresholds": self.thresholds.to_json(),
            "measured": {
                "cpu_load_percent": self.cpu.count > 0,
                "memory_load_percent": self.memory.count > 0,
                "process_memory_bytes": self.process_memory_max.is_some(),
                "render_ms": self.render.count > 0,
                "encoder_ms": self.encoder.count > 0,
                "write_lag_ms": self.write_lag.count > 0,
            },
            "started_ms": self.started_ms,
        })
    }

    /// The diagnostic summary: the whole record, every warning that fired
    /// and the threshold snapshot. Measurements only — nothing identifying.
    pub fn summary(&self) -> Value {
        json!({
            "ok": true,
            "operation": OPERATION,
            "action": "summary",
            "frames": self.frames,
            "elapsed_ms": self.started.elapsed().as_millis() as u64,
            "started_ms": self.started_ms,
            "finished_ms": unix_now_ms(),
            "dropped_frames": self.dropped_total,
            "audio_underruns": self.underrun_total,
            "render_ms": self.render.json("ms"),
            "encoder_ms": self.encoder.json("ms"),
            "write_lag_ms": self.write_lag.json("ms"),
            "cpu_load_percent": if self.cpu.count > 0 { self.cpu.json("%") } else { Value::Null },
            "memory_load_percent": if self.memory.count > 0 { self.memory.json("%") } else { Value::Null },
            "process_memory_bytes_max": self.process_memory_max,
            "warnings": {
                "total": self.warning_count,
                "active": self.active.values().map(PerformanceWarning::to_json).collect::<Vec<_>>(),
                "history": self.warnings.iter().map(PerformanceWarning::to_json).collect::<Vec<_>>(),
            },
            "thresholds": self.thresholds.to_json(),
            "measured": {
                "cpu_load_percent": self.cpu.count > 0,
                "memory_load_percent": self.memory.count > 0,
                "process_memory_bytes": self.process_memory_max.is_some(),
                "render_ms": self.render.count > 0,
                "encoder_ms": self.encoder.count > 0,
                "write_lag_ms": self.write_lag.count > 0,
            },
            "samples_kept": self.samples.len() as u64,
        })
    }

    /// The persisted live record: enough for another process to report the
    /// live view and, after a stop, the final summary.
    pub fn persist_payload(&self) -> Value {
        json!({
            "active": self.enabled,
            "updated_ms": unix_now_ms(),
            "elapsed_ms": self.started.elapsed().as_millis() as u64,
            "frames": self.frames,
            "dropped_frames": self.dropped_total,
            "audio_underruns": self.underrun_total,
            "status": self.status(),
            "summary": self.summary(),
            "thresholds": self.thresholds.to_json(),
        })
    }

    /// Attach a per-frame budget so write lag is measured against the
    /// frame's share of the wall clock.
    pub fn set_budget_ms(&mut self, budget_ms: f64) {
        self.budget_ms = Some(budget_ms.max(0.0));
    }
}

// The budget hint lives beside the monitor rather than inside its record so
// `reset` keeps it.
impl CapturePerformanceMonitor {
    pub(crate) fn with_budget(mut self, budget_ms: f64) -> Self {
        self.budget_ms = Some(budget_ms.max(0.0));
        self
    }
}

fn raise(
    fired: &mut Vec<PerformanceWarning>,
    metric: &str,
    warn: f64,
    critical: f64,
    value: f64,
    unit: &str,
) {
    let (severity, threshold) = if value >= critical {
        (Severity::Critical, critical)
    } else if value >= warn {
        (Severity::Warning, warn)
    } else {
        return;
    };
    fired.push(PerformanceWarning {
        metric: metric.to_owned(),
        severity,
        value,
        threshold,
        message: format!(
            "{metric} {value:.1}{unit} reached the {} level {threshold:.1}{unit}",
            severity.wire()
        ),
    });
}

// ---------------------------------------------------------------------------
// The process-wide live registry
// ---------------------------------------------------------------------------

fn live_cell() -> &'static Mutex<Option<Arc<Mutex<CapturePerformanceMonitor>>>> {
    static CELL: OnceLock<Mutex<Option<Arc<Mutex<CapturePerformanceMonitor>>>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}

/// Attach a monitor as the process's live capture record.
pub fn attach_live(monitor: Arc<Mutex<CapturePerformanceMonitor>>) {
    if let Ok(mut cell) = live_cell().lock() {
        *cell = Some(monitor);
    }
}

/// Detach the live monitor, handing back the record if one was attached.
pub fn detach_live() -> Option<Arc<Mutex<CapturePerformanceMonitor>>> {
    live_cell().lock().ok().and_then(|mut cell| cell.take())
}

/// The live monitor, when this process is capturing.
pub fn live() -> Option<Arc<Mutex<CapturePerformanceMonitor>>> {
    live_cell().lock().ok().and_then(|cell| cell.clone())
}

/// The live view for the native interface, or `None` when no capture runs
/// in this process.
pub fn live_status() -> Option<Value> {
    let monitor = live()?;
    monitor.lock().ok().map(|guard| guard.status())
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// The persisted live-record path inside the data directory.
pub fn state_path() -> PathBuf {
    crate::queue::home().join(STATE_FILE)
}

/// Write a persisted record to an explicit path.
pub fn persist_state_to(path: &Path, value: &Value) -> R<()> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temporary = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::File::create_new(&temporary).map_err(|e| e.to_string())?;
    let written = file.write_all(text.as_bytes());
    drop(file);
    written
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|error| {
            let _ = std::fs::remove_file(temporary);
            error.to_string()
        })
}

/// Read a persisted record from an explicit path, or `None` when the file
/// is absent or does not parse.
pub fn load_state_from(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Read the persisted live record, or `None` when none exists.
pub fn load_state() -> Option<Value> {
    load_state_from(&state_path())
}

/// Write the persisted live record into the data directory.
pub fn persist_state(value: &Value) -> R<()> {
    persist_state_to(&state_path(), value)
}

// ---------------------------------------------------------------------------
// The diagnostic summary alongside the media
// ---------------------------------------------------------------------------

/// The sidecar path for one recorded media file: the media's own stem with
/// the `.capture-performance.json` suffix, next to the media.
pub fn summary_sidecar_path(media: &Path) -> PathBuf {
    let stem = media
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "capture".to_owned());
    let mut name = stem;
    name.push_str(".capture-performance.json");
    match media.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

/// Write the diagnostic summary next to the media. Returns the sidecar
/// path, or the write error inside the summary when the sidecar cannot
/// land — the recording itself is never refused for it.
pub fn write_summary_sidecar(media: &Path, summary: &Value) -> Result<PathBuf, String> {
    let path = summary_sidecar_path(media);
    persist_state_to(&path, summary)?;
    Ok(path)
}

// ---------------------------------------------------------------------------
// The per-capture instrumentation session
// ---------------------------------------------------------------------------

/// What one capture loop reports to the monitor beyond the frame itself.
pub struct PerformanceSession {
    monitor: Arc<Mutex<CapturePerformanceMonitor>>,
    cpu: CpuLoadMeter,
    persist_every: u64,
    record_summary: bool,
    sample_every: u64,
    settings_stamp: Option<Option<SystemTime>>,
    persist_in: u64,
    load_in: u64,
}

impl PerformanceSession {
    /// Unreadable settings never prevent a capture from starting.
    pub fn start(budget_ms: f64) -> Option<PerformanceSession> {
        let registry = crate::engine_cli::runtime_settings().ok()?;
        Self::from_registry(&registry, budget_ms)
    }

    /// Keep an initially disabled monitor available for live enable requests.
    pub fn from_registry(
        registry: &crate::settings_registry::SettingsRegistry,
        budget_ms: f64,
    ) -> Option<PerformanceSession> {
        let record_summary = registry.get_bool(KEY_RECORD_SUMMARY).unwrap_or(false);
        let persist_every = registry.get_u64(KEY_PERSIST_EVERY).unwrap_or(15).max(1);
        let monitor = Arc::new(Mutex::new(
            CapturePerformanceMonitor::from_registry(registry).with_budget(budget_ms),
        ));
        let mut session = Self::from_parts(monitor, persist_every, record_summary);
        session.sample_every = Self::sample_period(registry);
        session.settings_stamp = Some(Self::settings_modified());
        Some(session)
    }

    fn sample_period(registry: &crate::settings_registry::SettingsRegistry) -> u64 {
        registry.get_u64(KEY_SAMPLE_EVERY).unwrap_or(1).max(1)
    }

    fn settings_modified() -> Option<SystemTime> {
        std::fs::metadata(crate::queue::home().join("studio.json"))
            .ok()?
            .modified()
            .ok()
    }

    fn refresh_settings(&mut self) {
        let Some(previous) = self.settings_stamp else {
            return;
        };
        let current = Self::settings_modified();
        if current == previous {
            return;
        }
        let Ok(registry) = crate::engine_cli::runtime_settings() else {
            return;
        };
        self.settings_stamp = Some(current);
        self.record_summary = registry.get_bool(KEY_RECORD_SUMMARY).unwrap_or(false);
        self.sample_every = Self::sample_period(&registry);
        self.load_in = self.load_in.min(self.sample_every);
        self.persist_every = registry.get_u64(KEY_PERSIST_EVERY).unwrap_or(15).max(1);
        self.persist_in = self.persist_in.min(self.persist_every);
        if let Ok(mut guard) = self.monitor.lock() {
            guard.set_enabled(registry.get_bool(KEY_ENABLED).unwrap_or(true));
            guard.set_thresholds(PerformanceThresholds::from_registry(&registry));
        }
    }

    /// Build a session from explicit parts.
    pub fn from_parts(
        monitor: Arc<Mutex<CapturePerformanceMonitor>>,
        persist_every: u64,
        record_summary: bool,
    ) -> Self {
        attach_live(monitor.clone());
        let mut cpu = CpuLoadMeter::new();
        let _ = cpu.measure();
        Self {
            monitor,
            cpu,
            persist_every: persist_every.max(1),
            record_summary,
            sample_every: 1,
            settings_stamp: None,
            persist_in: 1,
            load_in: 1,
        }
    }

    /// The shared monitor.
    pub fn monitor(&self) -> &Arc<Mutex<CapturePerformanceMonitor>> {
        &self.monitor
    }

    /// Record one frame. System load is sampled on the first frame and
    /// at the configured interval thereafter. The live record is persisted
    /// on its configured period. Returns the warnings this frame fired.
    pub fn frame(&mut self, metrics: FrameMetrics) -> Vec<PerformanceWarning> {
        self.refresh_settings();
        if !self.monitor.lock().is_ok_and(|monitor| monitor.enabled()) {
            return Vec::new();
        }
        self.load_in = self.load_in.saturating_sub(1);
        let system_load = if self.load_in == 0 {
            self.load_in = self.sample_every;
            Some(measure_system_load(&mut self.cpu))
        } else {
            None
        };
        let fired = match self.monitor.lock() {
            Ok(mut guard) => guard.observe(metrics, system_load),
            Err(_) => Vec::new(),
        };
        self.persist_in = self.persist_in.saturating_sub(1);
        if self.persist_in == 0 {
            self.persist_in = self.persist_every;
            let payload = self
                .monitor
                .lock()
                .ok()
                .map(|guard| guard.persist_payload());
            if let Some(payload) = payload {
                let _ = persist_state(&payload);
            }
        }
        fired
    }

    /// Account for late CFR padding without inventing another captured frame.
    pub fn tail(&mut self, dropped: u64, underruns: u64) {
        if dropped == 0 && underruns == 0 {
            return;
        }
        if let Ok(mut guard) = self.monitor.lock() {
            if guard.enabled {
                guard.dropped_total += dropped;
                guard.underrun_total += underruns;
                guard.window_dropped += dropped;
                guard.window_underruns += underruns;
                guard.window_frames_seen = guard.window_frames_seen.max(1);
            }
        }
    }

    /// Close the session: judge the open window, persist the final record,
    /// write the diagnostic summary alongside the media when the operator
    /// asked for one, and detach the live registry. Returns the final
    /// summary; persistence and sidecar errors ride inside it so the
    /// capture never dies on monitoring.
    pub fn finish(&mut self, media: Option<&Path>) -> Value {
        self.refresh_settings();
        let Ok(mut guard) = self.monitor.lock() else {
            return json!({"ok": false, "operation": OPERATION, "action": "summary"});
        };
        if !guard.enabled() && guard.frames == 0 {
            self.detach();
            return guard.summary();
        }
        let _ = guard.evaluate_open_window();
        let mut payload = guard.persist_payload();
        drop(guard);
        payload["active"] = json!(false);
        payload["status"]["active"] = json!(false);
        if self.record_summary {
            if let Some(path) = media {
                if let Err(error) = write_summary_sidecar(path, &payload["summary"]) {
                    payload["summary"]["sidecar_error"] = json!(error);
                }
            }
        }
        let mut summary = payload["summary"].clone();
        if self.detach() {
            if let Err(error) = persist_state(&payload) {
                summary["persist_error"] = json!(error);
            }
        }
        summary
    }

    fn detach(&self) -> bool {
        let Ok(mut cell) = live_cell().lock() else {
            return false;
        };
        if cell
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &self.monitor))
        {
            *cell = None;
            return true;
        }
        false
    }
}

impl Drop for PerformanceSession {
    fn drop(&mut self) {
        // A failed recorder can return early. Never detach another session.
        if self.detach() {
            if let Ok(guard) = self.monitor.lock() {
                if guard.frames > 0 {
                    let mut payload = guard.persist_payload();
                    payload["active"] = json!(false);
                    payload["status"]["active"] = json!(false);
                    let _ = persist_state(&payload);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Refuse any request this operation does not declare, by action.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    let allowed: Vec<&str> = match action {
        "status" => vec!["action", "yolo"],
        "thresholds" => {
            // The threshold levels travel either as the nested thresholds
            // object or as the flat fields the settings panel binds; both
            // spellings are declared, everything else is a mistake.
            let mut list = vec!["action", "thresholds", "yolo"];
            list.extend(PerformanceThresholds::FIELDS);
            list
        }
        "enable" | "disable" | "reset" => vec!["action", "yolo"],
        "summary" => vec!["action", "yolo"],
        other => {
            return Err(format!(
                "{OPERATION} has no {other} action: {}",
                ACTIONS.join(", ")
            ))
        }
    };
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "{OPERATION} {action} has no {key} field: {}",
                allowed.join(", ")
            ));
        }
    }
    if action == "thresholds" {
        if let Some(patch) = fields.get("thresholds") {
            if !patch.is_object() && !patch.is_null() {
                return Err(format!(
                    "{OPERATION} thresholds must be an object with fields: {}",
                    PerformanceThresholds::FIELDS.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// Collect the threshold levels a request carries: the nested `thresholds`
/// object first, then the flat fields the settings panel binds, which win
/// when a request carries both spellings.
pub fn threshold_patch(fields: &Map<String, Value>) -> Map<String, Value> {
    let mut patch = Map::new();
    if let Some(Value::Object(nested)) = fields.get("thresholds") {
        patch.extend(nested.clone());
    }
    for key in PerformanceThresholds::FIELDS {
        if let Some(value) = fields.get(*key) {
            patch.insert((*key).to_owned(), value.clone());
        }
    }
    patch
}

/// Refuse a `thresholds` patch whose levels are not numbers or are negative
/// before the request reaches the operation, so the operator sees this
/// operation's own scoped refusal instead of the contract's generic one.
pub fn validate_threshold_levels(fields: &Map<String, Value>) -> R<()> {
    let mut thresholds = PerformanceThresholds::default();
    apply_threshold_patch(&mut thresholds, &threshold_patch(fields))
}

fn valid_reading(value: &Value, unit: &str) -> bool {
    value
        .as_f64()
        .is_some_and(|v| v.is_finite() && v >= 0.0 && (unit != "%" || v <= 100.0))
}

fn valid_metric_totals(
    metric: &Value,
    unit: &str,
    frames: u64,
    is_measured: bool,
) -> Option<u64> {
    let samples = metric.get("samples")?.as_u64()?;
    if samples > frames || is_measured != (samples > 0) || metric.get("unit")? != unit {
        return None;
    }
    match (samples, metric.get("avg")?, metric.get("max")?) {
        (0, Value::Null, Value::Null) => Some(0),
        (1.., avg, max) if valid_reading(avg, unit) && valid_reading(max, unit) => Some(samples),
        _ => None,
    }
}

fn valid_thresholds(value: &Value) -> Option<()> {
    // A positional list or object with undeclared keys cannot supply the
    // named thresholds in a persisted snapshot.
    let object = value.as_object()?;
    if object.len() != PerformanceThresholds::FIELDS.len() {
        return None;
    }
    PerformanceThresholds::deserialize(value)
        .ok()?
        .validate()
        .ok()
}

/// Only the nested monitor snapshot describes a status. The envelope's
/// activity flag accounts for a finished capture or an idle reset.
fn persisted_status(record: &Value) -> Option<Value> {
    let active = record.get("active")?.as_bool()?;
    let status = record.get("status")?;
    status.as_object()?;
    if status["operation"] != OPERATION || status["action"] != "status" || status["ok"] != true {
        return None;
    }
    status["active"].as_bool()?;
    status["enabled"].as_bool()?;
    status["started_ms"].as_u64()?;
    status["elapsed_ms"].as_u64()?;
    status["dropped_frames"].as_u64()?;
    status["audio_underruns"].as_u64()?;
    valid_thresholds(status.get("thresholds")?)?;

    let frames = status["frames"].as_u64()?;
    let latest = status.get("latest")?;
    if frames == 0 {
        if !latest.is_null() {
            return None;
        }
    } else if PerformanceSample::from_json(latest)?.seq != frames {
        return None;
    }
    let totals = status.get("totals")?.as_object()?;
    let measured = status.get("measured")?.as_object()?;
    for (key, unit) in [
        ("render_ms", "ms"),
        ("encoder_ms", "ms"),
        ("write_lag_ms", "ms"),
        ("cpu_load_percent", "%"),
        ("memory_load_percent", "%"),
    ] {
        let is_measured = measured.get(key)?.as_bool()?;
        let samples = valid_metric_totals(totals.get(key)?, unit, frames, is_measured)?;
        if frames > 0 {
            let value = latest.get(key)?;
            if !value.is_null() && (samples == 0 || !valid_reading(value, unit)) {
                return None;
            }
        }
    }
    let memory = totals.get("process_memory_bytes_max")?;
    if measured.get("process_memory_bytes")?.as_bool()? {
        if frames == 0 {
            return None;
        }
        memory.as_u64()?;
    } else if !memory.is_null() {
        return None;
    }
    if frames > 0 && !latest.get("process_memory_bytes")?.is_null() {
        if latest["process_memory_bytes"].as_u64()? > memory.as_u64()? {
            return None;
        }
    }
    let warnings = status.get("warnings")?.as_object()?;
    let current = warnings.get("active")?.as_array()?;
    if current.len() as u64 > warnings.get("total")?.as_u64()? {
        return None;
    }
    for warning in current {
        PerformanceWarning::from_json(warning)?;
    }
    let mut view = status.clone();
    view["active"] = json!(active);
    view["source"] = json!("persisted");
    Some(view)
}

/// Only a validated nested monitor summary describes a persisted summary.
/// Incomplete or fabricated records are refused rather than reported as ok.
fn persisted_summary(record: &Value) -> Option<Value> {
    let active = record.get("active")?.as_bool()?;
    let summary = record.get("summary")?;
    summary.as_object()?;
    if summary["operation"] != OPERATION || summary["action"] != "summary" || summary["ok"] != true
    {
        return None;
    }
    let frames = summary["frames"].as_u64()?;
    summary["elapsed_ms"].as_u64()?;
    summary["started_ms"].as_u64()?;
    summary["finished_ms"].as_u64()?;
    summary["dropped_frames"].as_u64()?;
    summary["audio_underruns"].as_u64()?;
    let samples_kept = summary["samples_kept"].as_u64()?;
    if samples_kept > frames {
        return None;
    }
    valid_thresholds(summary.get("thresholds")?)?;

    let measured = summary.get("measured")?.as_object()?;
    for (key, unit) in [
        ("render_ms", "ms"),
        ("encoder_ms", "ms"),
        ("write_lag_ms", "ms"),
    ] {
        let is_measured = measured.get(key)?.as_bool()?;
        valid_metric_totals(summary.get(key)?, unit, frames, is_measured)?;
    }
    for (key, unit) in [("cpu_load_percent", "%"), ("memory_load_percent", "%")] {
        let is_measured = measured.get(key)?.as_bool()?;
        let metric = summary.get(key)?;
        if is_measured {
            valid_metric_totals(metric, unit, frames, true)?;
        } else if !metric.is_null() {
            return None;
        }
    }
    let memory = summary.get("process_memory_bytes_max")?;
    if measured.get("process_memory_bytes")?.as_bool()? {
        if frames == 0 {
            return None;
        }
        memory.as_u64()?;
    } else if !memory.is_null() {
        return None;
    }

    let warnings = summary.get("warnings")?.as_object()?;
    let total = warnings.get("total")?.as_u64()?;
    let current = warnings.get("active")?.as_array()?;
    let history = warnings.get("history")?.as_array()?;
    if current.len() as u64 > total || history.len() as u64 > total {
        return None;
    }
    for warning in current {
        PerformanceWarning::from_json(warning)?;
    }
    for warning in history {
        PerformanceWarning::from_json(warning)?;
    }
    if let Some(sidecar_error) = summary.get("sidecar_error") {
        sidecar_error.as_str()?;
    }

    let mut view = summary.clone();
    view["active"] = json!(active);
    view["source"] = json!("persisted");
    Some(view)
}

/// Read the live or persisted view for `status` and `summary`. Returns
/// `None` when no usable record is available for the requested view.
pub fn reported_view(action: &str) -> Option<Value> {
    if let Some(monitor) = live() {
        if let Ok(guard) = monitor.lock() {
            let mut view = match action {
                "summary" => guard.summary(),
                "status" => guard.status(),
                _ => return None,
            };
            view["source"] = json!("live");
            return Some(view);
        }
    }
    let persisted = load_state()?;
    match action {
        "summary" => persisted_summary(&persisted),
        "status" => persisted_status(&persisted),
        _ => None,
    }
}

/// The idle threshold view: the configured levels with no capture running.
pub fn idle_thresholds_view() -> Value {
    let registry = crate::engine_cli::runtime_settings()
        .unwrap_or_else(|_| crate::settings_registry::SettingsRegistry::new());
    json!({
        "ok": true,
        "operation": OPERATION,
        "action": "status",
        "active": false,
        "source": "settings",
        "frames": 0,
        "dropped_frames": 0,
        "audio_underruns": 0,
        "thresholds": PerformanceThresholds::from_registry(&registry).to_json(),
        "measured": {
            "cpu_load_percent": false,
            "memory_load_percent": false,
            "process_memory_bytes": false,
            "render_ms": false,
            "encoder_ms": false,
            "write_lag_ms": false,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitor() -> CapturePerformanceMonitor {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.window_frames = 4;
        CapturePerformanceMonitor::new(true, thresholds)
    }

    #[test]
    fn thresholds_reject_a_warning_above_its_critical_level() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.cpu_warn_percent = 95.0;
        let error = thresholds.validate().expect_err("warn above critical");
        assert!(error.contains("cpu_warn_percent"), "{error}");
    }

    #[test]
    fn thresholds_reject_a_percentage_above_one_hundred() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.memory_critical_percent = 140.0;
        let error = thresholds.validate().expect_err("percent above 100");
        assert!(error.contains("memory_critical_percent"), "{error}");
    }

    #[test]
    fn thresholds_reject_a_negative_millisecond_level() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.encoder_ms_warn = -1.0;
        let error = thresholds.validate().expect_err("negative level");
        assert!(error.contains("encoder_ms_warn"), "{error}");
    }

    #[test]
    fn thresholds_reject_an_empty_window() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.window_frames = 0;
        let error = thresholds.validate().expect_err("empty window");
        assert!(error.contains("window_frames"), "{error}");
    }

    #[test]
    fn normalize_repairs_a_contradictory_level_set() {
        let mut thresholds = PerformanceThresholds {
            cpu_warn_percent: 140.0,
            cpu_critical_percent: 30.0,
            encoder_ms_warn: -4.0,
            window_frames: 0,
            ..PerformanceThresholds::default()
        };
        thresholds.normalize();
        assert_eq!(thresholds.cpu_warn_percent, 100.0);
        assert_eq!(thresholds.cpu_critical_percent, 100.0);
        assert_eq!(thresholds.encoder_ms_warn, 0.0);
        assert_eq!(thresholds.window_frames, 1);
        thresholds.validate().expect("normalized levels validate");
    }

    #[test]
    fn thresholds_round_trip_through_json() {
        let thresholds = PerformanceThresholds::default();
        let value = thresholds.to_json();
        assert_eq!(value["cpu_warn_percent"], json!(70.0));
        assert_eq!(value["window_frames"], json!(30));
        for field in PerformanceThresholds::FIELDS {
            assert!(value.get(field).is_some(), "{field} missing");
        }
    }

    #[test]
    fn threshold_patches_refuse_unknown_fields_by_name() {
        let mut thresholds = PerformanceThresholds::default();
        let mut patch = Map::new();
        patch.insert("cpu_warn_percent".into(), json!(80));
        patch.insert("colour".into(), json!(3));
        let error = apply_threshold_patch(&mut thresholds, &patch).expect_err("unknown field");
        assert!(error.contains("colour"), "{error}");
        assert_eq!(thresholds.cpu_warn_percent, 70.0);
    }

    #[test]
    fn threshold_patches_apply_numeric_fields() {
        let mut thresholds = PerformanceThresholds::default();
        let mut patch = Map::new();
        patch.insert("encoder_ms_warn".into(), json!(12.5));
        patch.insert("dropped_frames_warn".into(), json!(9));
        apply_threshold_patch(&mut thresholds, &patch).expect("patch");
        assert_eq!(thresholds.encoder_ms_warn, 12.5);
        assert_eq!(thresholds.dropped_frames_warn, 9);
    }

    #[test]
    fn observations_raise_warnings_at_their_levels() {
        let mut monitor = monitor();
        // Four frames over the four-frame window; the encoder blows its
        // warning level but stays under critical, the CPU is measured over
        // critical, and drops pile up.
        let mut fired = Vec::new();
        for index in 0..4 {
            let metrics = FrameMetrics {
                render_ms: Some(10.0),
                encoder_ms: Some(40.0),
                write_ms: Some(30.0),
                dropped_frames: if index == 3 { 40 } else { 0 },
                audio_underruns: 6,
            };
            let load = Some(SystemLoad {
                cpu_load_percent: Some(95.0),
                memory_load_percent: Some(50.0),
                process_memory_bytes: Some(1024),
            });
            fired.extend(monitor.observe(metrics, load));
        }
        let metrics: std::collections::BTreeSet<String> =
            fired.iter().map(|warning| warning.metric.clone()).collect();
        assert!(metrics.contains("encoder_ms"), "{metrics:?}");
        assert!(metrics.contains("cpu_load_percent"), "{metrics:?}");
        assert!(metrics.contains("dropped_frames"), "{metrics:?}");
        assert!(metrics.contains("audio_underruns"), "{metrics:?}");
        assert!(metrics.contains("write_lag_ms"), "{metrics:?}");
        let cpu = fired
            .iter()
            .find(|warning| warning.metric == "cpu_load_percent")
            .expect("cpu warning");
        assert_eq!(cpu.severity, Severity::Critical);
        assert!(!monitor.status()["warnings"]["active"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(monitor.status()["measured"]["cpu_load_percent"]
            .as_bool()
            .unwrap());
    }

    #[test]
    fn live_window_warns_only_for_observed_metrics_and_tracks_recovery() {
        let mut levels = PerformanceThresholds::default();
        levels.window_frames = 1;
        levels.encoder_ms_warn = 0.0;
        levels.ring_capacity = 1;
        let mut monitor = CapturePerformanceMonitor::new(true, levels);
        let frame = FrameMetrics::default();
        let high = SystemLoad {
            cpu_load_percent: Some(98.0),
            ..Default::default()
        };
        let fired = monitor.observe(frame, Some(high));
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].severity, Severity::Critical);
        let warm = SystemLoad {
            cpu_load_percent: Some(80.0),
            ..Default::default()
        };
        monitor.observe(frame, Some(warm));
        assert_eq!(
            monitor.status()["warnings"]["active"][0]["severity"],
            "warning"
        );
        monitor.observe(frame, None);
        assert_eq!(monitor.status()["latest"]["cpu_load_percent"], 80.0);
        assert_eq!(monitor.summary()["cpu_load_percent"]["samples"], 2);
        assert_eq!(monitor.summary()["warnings"]["total"], 2);
        assert_eq!(
            monitor.summary()["warnings"]["history"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(monitor.persist_payload()["active"], true);
    }

    #[test]
    fn mux_delay_is_independent_of_encoding_and_frame_budget() {
        let mut monitor = monitor().with_budget(20.0);
        monitor.observe(
            FrameMetrics {
                encoder_ms: Some(90.0),
                write_ms: Some(2.0),
                ..Default::default()
            },
            None,
        );
        assert_eq!(monitor.status()["latest"]["write_lag_ms"], 0.0);
        monitor.observe(
            FrameMetrics {
                encoder_ms: Some(5.0),
                write_ms: Some(72.0),
                ..Default::default()
            },
            None,
        );
        assert_eq!(monitor.status()["latest"]["write_lag_ms"], 52.0);
    }

    #[test]
    fn count_settings_preserve_precision_and_reject_fractions() {
        let mut thresholds = PerformanceThresholds::default();
        let exact = (1_u64 << 53) + 1;
        let patch = json!({"ring_capacity": exact});
        apply_threshold_patch(&mut thresholds, patch.as_object().unwrap()).unwrap();
        assert_eq!(thresholds.ring_capacity, exact);
        let patch = json!({"window_frames": 1.5});
        assert!(apply_threshold_patch(&mut thresholds, patch.as_object().unwrap()).is_err());
    }

    #[test]
    fn a_disabled_monitor_records_nothing() {
        let mut monitor = CapturePerformanceMonitor::new(false, PerformanceThresholds::default());
        let fired = monitor.observe(
            FrameMetrics {
                encoder_ms: Some(900.0),
                ..FrameMetrics::default()
            },
            None,
        );
        assert!(fired.is_empty());
        assert_eq!(monitor.status()["frames"], json!(0));
        assert_eq!(monitor.status()["active"], json!(false));
    }

    #[test]
    fn the_ring_keeps_every_sample_at_zero_capacity() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.window_frames = 1000;
        thresholds.ring_capacity = 0;
        let mut monitor = CapturePerformanceMonitor::new(true, thresholds);
        for _ in 0..50 {
            monitor.observe(FrameMetrics::default(), None);
        }
        assert_eq!(monitor.status()["latest"]["seq"], json!(50));
        let payload = monitor.persist_payload();
        assert_eq!(payload["frames"], json!(50));
    }

    #[test]
    fn the_ring_evicts_beyond_its_capacity() {
        let mut thresholds = PerformanceThresholds::default();
        thresholds.window_frames = 1000;
        thresholds.ring_capacity = 10;
        let mut monitor = CapturePerformanceMonitor::new(true, thresholds);
        for _ in 0..25 {
            monitor.observe(FrameMetrics::default(), None);
        }
        assert_eq!(monitor.status()["latest"]["seq"], json!(25));
        assert_eq!(monitor.summary()["samples_kept"], json!(10));
    }

    #[test]
    fn reset_clears_the_record() {
        let mut monitor = monitor();
        for _ in 0..4 {
            monitor.observe(
                FrameMetrics {
                    encoder_ms: Some(90.0),
                    ..FrameMetrics::default()
                },
                None,
            );
        }
        assert!(monitor.status()["warnings"]["total"].as_u64().unwrap() > 0);
        monitor.reset();
        assert_eq!(monitor.status()["frames"], json!(0));
        assert_eq!(monitor.status()["warnings"]["total"], json!(0));
        assert!(monitor.status()["warnings"]["active"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn the_summary_carries_measurements_and_nothing_identifying() {
        let mut monitor = monitor();
        // The observation stays modest; the warning level drops with it so
        // the summary carries a fired warning alongside the measurements.
        monitor.thresholds.encoder_ms_warn = 10.0;
        for _ in 0..4 {
            monitor.observe(
                FrameMetrics {
                    encoder_ms: Some(12.0),
                    ..FrameMetrics::default()
                },
                Some(SystemLoad {
                    cpu_load_percent: Some(10.0),
                    memory_load_percent: Some(20.0),
                    process_memory_bytes: Some(4096),
                }),
            );
        }
        let summary = monitor.summary();
        let text = summary.to_string().to_lowercase();
        assert!(!text.contains("user"), "summary carries a user field");
        assert!(!text.contains("host"), "summary carries a host field");
        assert!(!text.contains("/home/"), "summary carries a path");
        assert_eq!(summary["frames"], json!(4));
        assert!(summary["encoder_ms"]["samples"].as_u64().unwrap() >= 4);
        assert!(summary["warnings"]["total"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn the_sidecar_sits_next_to_the_media() {
        let path = summary_sidecar_path(Path::new("library/proof.mp4"));
        assert_eq!(
            path,
            PathBuf::from("library/proof.capture-performance.json")
        );
    }

    #[test]
    fn persisted_records_round_trip() {
        let directory = std::env::temp_dir().join("capture_performance_unit_round_trip");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("temp directory");
        let path = directory.join(STATE_FILE);
        let payload = json!({"active": false, "frames": 7, "summary": {"ok": true}});
        persist_state_to(&path, &payload).expect("persist");
        let loaded = load_state_from(&path).expect("load");
        assert_eq!(loaded["frames"], json!(7));
        assert_eq!(loaded["summary"]["ok"], json!(true));
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn persisted_status_requires_a_monitor_snapshot_with_matching_measurements() {
        let mut monitor = monitor();
        monitor.observe(
            FrameMetrics {
                encoder_ms: Some(12.5),
                ..FrameMetrics::default()
            },
            None,
        );
        let record = monitor.persist_payload();
        let status = persisted_status(&record).unwrap();
        assert_eq!(status["latest"]["encoder_ms"], 12.5);
        assert_eq!(status["measured"]["cpu_load_percent"], false);
        assert!(status["latest"]["cpu_load_percent"].is_null());

        for (path, invalid) in [
            ("/active", json!("yes")),
            ("/status", json!(false)),
            ("/status", json!({"ok": true})),
            ("/status/operation", json!("stream_health")),
            ("/status/action", json!("summary")),
            ("/status/frames", json!(-1)),
            ("/status/latest", Value::Null),
            ("/status/latest/encoder_ms", json!(-1.0)),
            ("/status/thresholds", json!({})),
            (
                "/status/thresholds",
                json!(vec![1; PerformanceThresholds::FIELDS.len()]),
            ),
            ("/status/thresholds/window_frames", json!(0)),
            ("/status/measured/encoder_ms", json!(false)),
            ("/status/totals/encoder_ms/avg", Value::Null),
            ("/status/warnings/active", json!([null])),
        ] {
            let mut malformed = record.clone();
            *malformed.pointer_mut(path).unwrap() = invalid;
            assert!(persisted_status(&malformed).is_none(), "{path}");
        }
    }

    #[test]
    fn persisted_summary_requires_a_monitor_snapshot_with_matching_measurements() {
        // An empty or freshly reset monitor snapshot validates cleanly.
        let empty_record = monitor().persist_payload();
        let empty_summary = persisted_summary(&empty_record).unwrap();
        assert_eq!(empty_summary["frames"], 0);
        assert_eq!(empty_summary["source"], "persisted");
        assert!(empty_summary["cpu_load_percent"].is_null());

        // An incomplete fabricated record must be rejected.
        let fabricated = json!({
            "active": false,
            "summary": {
                "ok": true,
                "operation": OPERATION,
                "action": "summary",
                "frames": 0
            }
        });
        assert!(persisted_summary(&fabricated).is_none());

        // A populated snapshot with warnings and an optional sidecar_error validates.
        let mut mon = monitor();
        mon.thresholds.window_frames = 1;
        mon.thresholds.encoder_ms_warn = 10.0;
        mon.observe(
            FrameMetrics {
                render_ms: Some(4.0),
                encoder_ms: Some(12.5),
                write_ms: Some(2.0),
                dropped_frames: 0,
                audio_underruns: 0,
            },
            Some(SystemLoad {
                cpu_load_percent: Some(45.0),
                memory_load_percent: Some(60.0),
                process_memory_bytes: Some(8192),
            }),
        );
        let mut record = mon.persist_payload();
        record["active"] = json!(false);
        record["summary"]["sidecar_error"] = json!("permission denied");
        let summary = persisted_summary(&record).unwrap();
        assert_eq!(summary["active"], false);
        assert_eq!(summary["source"], "persisted");
        assert_eq!(summary["encoder_ms"]["max"], 12.5);
        assert_eq!(summary["cpu_load_percent"]["max"], 45.0);
        assert_eq!(summary["sidecar_error"], "permission denied");

        for (path, invalid) in [
            ("/active", json!("no")),
            ("/summary", json!(false)),
            ("/summary", json!({"ok": true})),
            ("/summary/ok", json!(false)),
            ("/summary/operation", json!("stream_health")),
            ("/summary/action", json!("status")),
            ("/summary/frames", json!(-1)),
            ("/summary/elapsed_ms", json!("ten")),
            ("/summary/started_ms", Value::Null),
            ("/summary/finished_ms", Value::Null),
            ("/summary/dropped_frames", json!(-1)),
            ("/summary/audio_underruns", json!(-1)),
            ("/summary/samples_kept", json!(2)),
            ("/summary/thresholds", json!({})),
            (
                "/summary/thresholds",
                json!(vec![1; PerformanceThresholds::FIELDS.len()]),
            ),
            ("/summary/thresholds/window_frames", json!(0)),
            ("/summary/measured/encoder_ms", json!(false)),
            ("/summary/encoder_ms/avg", Value::Null),
            ("/summary/encoder_ms/samples", json!(2)),
            ("/summary/encoder_ms/unit", json!("%")),
            ("/summary/cpu_load_percent", Value::Null),
            ("/summary/cpu_load_percent/max", json!(140.0)),
            ("/summary/measured/cpu_load_percent", json!(false)),
            ("/summary/measured/memory_load_percent", json!(false)),
            ("/summary/process_memory_bytes_max", Value::Null),
            ("/summary/measured/process_memory_bytes", json!(false)),
            ("/summary/warnings/total", json!(0)),
            ("/summary/warnings/active", json!([null])),
            ("/summary/warnings/history", json!([{"metric": "bogus", "severity": "warning", "value": 1.0, "threshold": 1.0, "message": "x"}])),
            ("/summary/warnings/history", json!([{"metric": "encoder_ms", "severity": "warning", "value": 5.0, "threshold": 10.0, "message": "below"}])),
            ("/summary/sidecar_error", json!(42)),
        ] {
            let mut malformed = record.clone();
            *malformed.pointer_mut(path).unwrap() = invalid;
            assert!(persisted_summary(&malformed).is_none(), "{path}");
        }

        // Unmeasured CPU/memory must be null (not a metric object), and
        // process_memory_bytes cannot be marked measured at zero frames.
        let mut bad_unmeasured = empty_record.clone();
        bad_unmeasured["summary"]["cpu_load_percent"] =
            json!({"avg": null, "max": null, "samples": 0, "unit": "%"});
        assert!(persisted_summary(&bad_unmeasured).is_none());

        let mut bad_zero_mem = empty_record.clone();
        bad_zero_mem["summary"]["measured"]["process_memory_bytes"] = json!(true);
        bad_zero_mem["summary"]["process_memory_bytes_max"] = json!(1024);
        assert!(persisted_summary(&bad_zero_mem).is_none());
    }

    static SESSION_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn dropping_an_old_session_preserves_the_new_live_monitor() {
        let _lock = SESSION_LOCK.lock().unwrap();
        let first = PerformanceSession::from_parts(Arc::new(Mutex::new(monitor())), 1, false);
        let mut second = PerformanceSession::from_parts(Arc::new(Mutex::new(monitor())), 1, false);
        drop(first);
        assert!(Arc::ptr_eq(&live().unwrap(), second.monitor()));
        second.frame(FrameMetrics::default());
        second.tail(3, 1);
        let summary = second.finish(None);
        assert_eq!(summary["frames"], 1);
        assert_eq!(summary["dropped_frames"], 3);
        assert_eq!(summary["audio_underruns"], 1);
        assert_eq!(reported_view("status").unwrap()["active"], false);
        assert!(live().is_none());
    }

    #[test]
    fn the_live_registry_attaches_and_detaches() {
        let _lock = SESSION_LOCK.lock().unwrap();
        detach_live();
        assert!(live().is_none());
        let monitor = Arc::new(Mutex::new(monitor()));
        attach_live(monitor);
        assert!(live().is_some());
        let status = live_status().expect("live status");
        assert_eq!(status["operation"], json!(OPERATION));
        let detached = detach_live().expect("detached");
        assert_eq!(detached.lock().unwrap().status()["frames"], json!(0));
        assert!(live().is_none());
    }

    #[test]
    fn validate_request_refuses_undeclared_fields_and_actions() {
        let mut fields = Map::new();
        fields.insert("action".into(), json!("status"));
        fields.insert("bogus".into(), json!(1));
        let error = validate_request("status", &fields).expect_err("unknown field");
        assert!(error.contains("bogus"), "{error}");
        let error = validate_request("explode", &Map::new()).expect_err("unknown action");
        assert!(error.contains("explode"), "{error}");
        let mut fields = Map::new();
        fields.insert("action".into(), json!("thresholds"));
        fields.insert("thresholds".into(), json!(7));
        let error = validate_request("thresholds", &fields).expect_err("thresholds not object");
        assert!(error.contains("thresholds"), "{error}");
    }

    #[test]
    fn the_cpu_meter_reports_unmeasured_until_it_has_a_baseline() {
        let mut meter = CpuLoadMeter::new();
        // The first reading arms the baseline; on a platform without a CPU
        // counter every reading stays unmeasured, which is honest.
        assert_eq!(meter.measure(), None);
        let _second = meter.measure();
        if let Some(second) = _second {
            assert!((0.0..=100.0).contains(&second));
        }
    }

    #[test]
    fn a_session_finishes_with_a_summary_and_a_sidecar() {
        let _lock = SESSION_LOCK.lock().unwrap();
        let directory = std::env::temp_dir().join("capture_performance_unit_session");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("temp directory");
        let media = directory.join("proof.mp4");

        detach_live();
        let mut thresholds = PerformanceThresholds::default();
        thresholds.window_frames = 2;
        let monitor = Arc::new(Mutex::new(
            CapturePerformanceMonitor::new(true, thresholds).with_budget(33.0),
        ));
        let mut session = PerformanceSession::from_parts(monitor.clone(), 5, true);
        for _ in 0..4 {
            session.frame(FrameMetrics {
                render_ms: Some(4.0),
                encoder_ms: Some(6.0),
                write_ms: Some(2.0),
                dropped_frames: 0,
                audio_underruns: 0,
            });
        }
        assert!(live().is_some());
        let summary = session.finish(Some(&media));
        assert_eq!(summary["frames"], json!(4));
        assert!(summary.get("sidecar_error").is_none(), "{summary}");
        let sidecar = summary_sidecar_path(&media);
        assert!(sidecar.is_file(), "sidecar missing");
        let text = std::fs::read_to_string(&sidecar).expect("sidecar text");
        let parsed: Value = serde_json::from_str(&text).expect("sidecar json");
        assert_eq!(parsed["frames"], json!(4));
        assert!(live().is_none());
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn severity_names_round_trip() {
        assert_eq!(Severity::Warning.wire(), "warning");
        assert_eq!(Severity::from_wire("critical"), Some(Severity::Critical));
        assert_eq!(Severity::from_wire("loud"), None);
    }

    #[test]
    fn samples_round_trip_through_json() {
        let sample = PerformanceSample {
            seq: 3,
            at_ms: 1_700_000_000_000,
            elapsed_ms: 100,
            render_ms: Some(1.5),
            encoder_ms: Some(2.5),
            write_lag_ms: Some(0.5),
            dropped_frames: 1,
            audio_underruns: 2,
            cpu_load_percent: Some(10.0),
            memory_load_percent: Some(20.0),
            process_memory_bytes: Some(30),
        };
        let restored = PerformanceSample::from_json(&sample.to_json()).expect("sample");
        assert_eq!(restored, sample);
        let warnings = [PerformanceWarning {
            metric: "encoder_ms".to_owned(),
            severity: Severity::Warning,
            value: 40.0,
            threshold: 33.0,
            message: "encoder_ms 40.0 ms reached the warning level 33.0 ms".to_owned(),
        }];
        for warning in &warnings {
            let restored = PerformanceWarning::from_json(&warning.to_json()).expect("warning");
            assert_eq!(&restored, warning);
        }
    }
}
