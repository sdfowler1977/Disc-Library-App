//! The mode-aware settings registry.
//!
//! One typed inventory of every setting the program reads, the layer each
//! value came from, and the rule that refuses a value the hardware or the
//! protocol cannot carry. The registry is the one place a setting is named:
//! no other module holds a setting's name, its default or its bound.
//!
//! # The layers
//!
//! A value can come from seven places. They are ordered, and the highest
//! layer that holds a value for a key wins:
//!
//! 1. the built-in default,
//! 2. a saved profile,
//! 3. the preset of the running mode,
//! 4. a deterministic recommendation,
//! 5. a proposal from the assistant,
//! 6. a user override,
//! 7. a value the command line or a served session set.
//!
//! The proposal layer is the one exception. A proposal is staged for the user
//! to look at and is never the value the program runs with: the assistant
//! switch is off by default, a proposal is refused while it is off, and a
//! proposal that is accepted becomes a user override.
//!
//! # Bounds
//!
//! A setting carries a rule, and every rule names a floor or a physical fact:
//! a value has to be larger than zero, a picture size has to be even because
//! the frame is carried on a 4:2:0 grid, a port has to sit in the range the
//! transport allows. No setting carries a ceiling the program invented. A
//! value that breaks its rule is refused with the reason; it is never quietly
//! replaced by a smaller one.
//!
//! # The audit
//!
//! Every setting is described by a descriptor that names its key, its type,
//! its unit, its default, its rule, the modes that show it and how many
//! readers read it. The audit walks the descriptors and the layers and
//! reports a setting no reader reads, a ceiling the program invented, a
//! default that breaks its own rule and a layer that holds a key the
//! inventory does not know.
//!
//! # Identity
//!
//! The saved document holds registered keys, their values and the running
//! mode, and nothing else. It carries no user name, no host name and
//! nothing else the machine knows about the person using it, so a settings
//! file can be handed to another machine as it is.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

// ---------------------------------------------------------------------------
// The modes
// ---------------------------------------------------------------------------

/// The two professional modes the program runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    /// Automated professional mode: hands-free disc/file conversion and
    /// streamlined streaming capture with full professional output parity.
    Standard,
    /// Full manual studio mode: multi-layer scenes, live compositor, mixer,
    /// and complete manual broadcast controls.
    Professional,
}

impl Mode {
    /// Both modes, in the order the program offers them.
    pub const ALL: [Mode; 2] = [Mode::Standard, Mode::Professional];

    /// The name the program shows for the mode.
    pub fn label(self) -> &'static str {
        match self {
            Mode::Standard => "Standard Mode",
            Mode::Professional => "Professional Mode",
        }
    }

    /// The name the mode is stored under.
    pub fn key(self) -> &'static str {
        match self {
            Mode::Standard => "standard",
            Mode::Professional => "professional",
        }
    }

    /// Read a stored mode name. Legacy names saved by earlier builds
    /// (`basic` -> Standard, `advanced` -> Professional) migrate seamlessly so
    /// saved files keep working.
    pub fn parse(text: &str) -> Option<Mode> {
        match text.trim().to_ascii_lowercase().as_str() {
            "standard" | LEGACY_STANDARD_MODE => Some(Mode::Standard),
            "professional" | LEGACY_PROFESSIONAL_MODE => Some(Mode::Professional),
            _ => None,
        }
    }
}

/// The modes that show every setting.
const BOTH_MODES: &[Mode] = &[Mode::Standard, Mode::Professional];

/// Every camera control the video capture device operation can name, with the
/// label a panel shows. A device that does not expose one simply does not
/// report it, and the setting for it stays unused.
pub const VIDEO_CAPTURE_CONTROLS: [(&str, &str); 24] = [
    ("brightness", "Brightness"),
    ("contrast", "Contrast"),
    ("saturation", "Saturation"),
    ("hue", "Hue"),
    ("gamma", "Gamma"),
    ("sharpness", "Sharpness"),
    ("gain", "Gain"),
    ("auto_gain", "Automatic gain"),
    ("backlight", "Backlight compensation"),
    ("white_balance", "White balance"),
    ("auto_white_balance", "Automatic white balance"),
    ("red_balance", "Red balance"),
    ("blue_balance", "Blue balance"),
    ("exposure", "Exposure"),
    ("auto_exposure", "Automatic exposure"),
    ("exposure_bias", "Exposure bias"),
    ("focus", "Focus"),
    ("auto_focus", "Automatic focus"),
    ("iris", "Iris"),
    ("zoom", "Zoom"),
    ("power_line_frequency", "Power line frequency"),
    ("horizontal_flip", "Horizontal flip"),
    ("vertical_flip", "Vertical flip"),
    ("privacy", "Privacy shutter"),
];

/// The pixel formats the video capture device operation converts, in the
/// preference order a device is asked for when the user names none.
pub const VIDEO_CAPTURE_PIXEL_FORMATS: [&str; 13] = [
    "yuyv", "uyvy", "nv12", "nv21", "nv16", "nv61", "yu12", "yv12", "rgb24", "bgr24", "rgb32",
    "bgr32", "mjpeg",
];

/// The recording containers a video capture device recording can be written
/// into.
pub const VIDEO_CAPTURE_CONTAINERS: [&str; 5] = ["mp4", "mkv", "webm", "mov", "ts"];

/// The video codecs a video capture device recording can be encoded with.
pub const VIDEO_CAPTURE_CODECS: [&str; 4] = ["auto", "h264", "hevc", "av1"];

/// The persisted video capture device camera control settings, one per control
/// the operation can name.
const VIDEO_CAPTURE_CONTROL_SETTINGS: [(&str, &str); 24] = [
    (
        "video_capture_device.control_brightness",
        "Video capture device brightness",
    ),
    (
        "video_capture_device.control_contrast",
        "Video capture device contrast",
    ),
    (
        "video_capture_device.control_saturation",
        "Video capture device saturation",
    ),
    (
        "video_capture_device.control_hue",
        "Video capture device hue",
    ),
    ("video_capture_device.control_gamma", "Video capture device gamma"),
    (
        "video_capture_device.control_sharpness",
        "Video capture device sharpness",
    ),
    ("video_capture_device.control_gain", "Video capture device gain"),
    (
        "video_capture_device.control_auto_gain",
        "Video capture device automatic gain",
    ),
    (
        "video_capture_device.control_backlight",
        "Video capture device backlight compensation",
    ),
    (
        "video_capture_device.control_white_balance",
        "Video capture device white balance",
    ),
    (
        "video_capture_device.control_auto_white_balance",
        "Video capture device automatic white balance",
    ),
    (
        "video_capture_device.control_red_balance",
        "Video capture device red balance",
    ),
    (
        "video_capture_device.control_blue_balance",
        "Video capture device blue balance",
    ),
    (
        "video_capture_device.control_exposure",
        "Video capture device exposure",
    ),
    (
        "video_capture_device.control_auto_exposure",
        "Video capture device automatic exposure",
    ),
    (
        "video_capture_device.control_exposure_bias",
        "Video capture device exposure bias",
    ),
    ("video_capture_device.control_focus", "Video capture device focus"),
    (
        "video_capture_device.control_auto_focus",
        "Video capture device automatic focus",
    ),
    ("video_capture_device.control_iris", "Video capture device iris"),
    ("video_capture_device.control_zoom", "Video capture device zoom"),
    (
        "video_capture_device.control_power_line_frequency",
        "Video capture device power line frequency",
    ),
    (
        "video_capture_device.control_horizontal_flip",
        "Video capture device horizontal flip",
    ),
    (
        "video_capture_device.control_vertical_flip",
        "Video capture device vertical flip",
    ),
    (
        "video_capture_device.control_privacy",
        "Video capture device privacy shutter",
    ),
];

// ---------------------------------------------------------------------------
// The values
// ---------------------------------------------------------------------------

/// The kind of value a setting holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    /// A switch.
    Bool,
    /// A whole number.
    Int,
    /// A number with a fraction.
    Float,
    /// A name, an address or a path.
    Text,
}

impl ValueType {
    /// The name the kind is described by.
    pub fn label(self) -> &'static str {
        match self {
            ValueType::Bool => "switch",
            ValueType::Int => "whole number",
            ValueType::Float => "number",
            ValueType::Text => "text",
        }
    }
}

/// One value of a setting.
#[derive(Clone, Debug, PartialEq)]
pub enum SettingValue {
    /// A switch, on or off.
    Bool(bool),
    /// A whole number. The range is wide enough to carry a count that runs
    /// past the signed 64-bit range without rounding it.
    Int(i128),
    /// A number with a fraction.
    Float(f64),
    /// A name, an address or a path.
    Text(String),
}

impl SettingValue {
    /// The kind of the value.
    pub fn kind(&self) -> ValueType {
        match self {
            SettingValue::Bool(_) => ValueType::Bool,
            SettingValue::Int(_) => ValueType::Int,
            SettingValue::Float(_) => ValueType::Float,
            SettingValue::Text(_) => ValueType::Text,
        }
    }

    /// The switch the value holds.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            SettingValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// The whole number the value holds.
    pub fn as_int(&self) -> Option<i128> {
        match self {
            SettingValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// The whole number the value holds as an unsigned count.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            SettingValue::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// The number the value holds.
    pub fn as_float(&self) -> Option<f64> {
        match self {
            SettingValue::Float(v) => Some(*v),
            SettingValue::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// The text the value holds.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            SettingValue::Text(v) => Some(v.as_str()),
            _ => None,
        }
    }

    /// The value as the JSON a document holds.
    pub fn to_json(&self) -> Value {
        match self {
            SettingValue::Bool(v) => json!(v),
            SettingValue::Int(v) => whole_number_json(*v),
            SettingValue::Float(v) => json!(v),
            SettingValue::Text(v) => json!(v),
        }
    }

    /// Read a value of the given kind from the JSON a document holds.
    pub fn from_json(value: &Value, kind: ValueType) -> Result<SettingValue, RegistryError> {
        match kind {
            ValueType::Bool => value
                .as_bool()
                .map(SettingValue::Bool)
                .ok_or_else(|| RegistryError::Malformed {
                    reason: "a switch was expected".into(),
                }),
            ValueType::Int => {
                if let Some(v) = value.as_i64() {
                    Ok(SettingValue::Int(i128::from(v)))
                } else if let Some(v) = value.as_u64() {
                    Ok(SettingValue::Int(i128::from(v)))
                } else {
                    Err(RegistryError::Malformed {
                        reason: "a whole number was expected".into(),
                    })
                }
            }
            ValueType::Float => value
                .as_f64()
                .map(SettingValue::Float)
                .ok_or_else(|| RegistryError::Malformed {
                    reason: "a number was expected".into(),
                }),
            ValueType::Text => value
                .as_str()
                .map(|v| SettingValue::Text(v.to_owned()))
                .ok_or_else(|| RegistryError::Malformed {
                    reason: "a name was expected".into(),
                }),
        }
    }
}

/// Parse a JSON setting value for `key`, also accepting integer forms (`0`,
/// `16`, `24`) for `frame_interpolation.audio_bit_depth` so older saved
/// documents and integer RPC values stay compatible with its unified choice
/// validation (`auto`, `0`, `16`, `24`).
fn setting_value_from_json(
    key: &str,
    value: &Value,
    kind: ValueType,
) -> Result<SettingValue, RegistryError> {
    if key == "frame_interpolation.audio_bit_depth" && kind == ValueType::Text {
        if let Some(v) = value.as_i64() {
            return Ok(SettingValue::Text(v.to_string()));
        }
        if let Some(v) = value.as_u64() {
            return Ok(SettingValue::Text(v.to_string()));
        }
    }
    SettingValue::from_json(value, kind)
}

/// The JSON a whole number is written as. A count that runs past the signed
/// 64-bit range keeps every digit it carries, so the reader gets the number
/// back rather than a rounded one. A number wider than JSON can hold as a
/// number is written as its own text, which loses nothing.
fn whole_number_json(value: i128) -> Value {
    match serde_json::Number::from_i128(value) {
        Some(number) => Value::Number(number),
        None => Value::String(value.to_string()),
    }
}

// ---------------------------------------------------------------------------
// The layers
// ---------------------------------------------------------------------------

/// Where a value came from. The order of the variants is the order of
/// precedence: a value from a later variant wins over one from an earlier
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Origin {
    /// The value the program ships with.
    BuiltInDefault,
    /// A value from a saved profile.
    Profile,
    /// A value from the preset of the running mode.
    ModePreset,
    /// A value the program worked out for itself.
    DeterministicRecommendation,
    /// A value the assistant proposed. It is staged for the user and is
    /// never the value the program runs with.
    AiProposal,
    /// A value the user chose.
    UserOverride,
    /// A value the command line or a served session set.
    CliOrServeSession,
}

impl Origin {
    /// The name the origin is described by.
    pub fn label(self) -> &'static str {
        match self {
            Origin::BuiltInDefault => "built-in default",
            Origin::Profile => "profile",
            Origin::ModePreset => "mode preset",
            Origin::DeterministicRecommendation => "recommendation",
            Origin::AiProposal => "proposal",
            Origin::UserOverride => "user override",
            Origin::CliOrServeSession => "session",
        }
    }
}

/// What a setting's number counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// The value is a switch or a name.
    None,
    /// Frames per second.
    FramesPerSecond,
    /// Pixels.
    Pixels,
    /// Pixels per second.
    PixelsPerSecond,
    /// Kilobits per second.
    KilobitsPerSecond,
    /// Megabits per second.
    MegabitsPerSecond,
    /// Milliseconds.
    Milliseconds,
    /// Seconds.
    Seconds,
    /// Minutes.
    Minutes,
    /// Bytes.
    Bytes,
    /// Decibels relative to full scale.
    Decibels,
    /// A level on a scale.
    Level,
    /// A fraction of the picture.
    Fraction,
    /// A network port.
    Port,
    /// A count of presses.
    Count,
    /// A folder or a path.
    Folder,
    /// One of a fixed set of names.
    Choice,
    /// Frequency in hertz.
    Hertz,
    /// Size in megabytes.
    Megabytes,
    /// Luminance in nits.
    Nits,
    /// A dimensionless ratio.
    Ratio,
    /// An angle in degrees.
    Degrees,
}

impl Unit {
    /// The name the unit is described by.
    pub fn label(self) -> &'static str {
        match self {
            Unit::None => "none",
            Unit::FramesPerSecond => "frames per second",
            Unit::Pixels => "pixels",
            Unit::PixelsPerSecond => "pixels per second",
            Unit::KilobitsPerSecond => "kilobits per second",
            Unit::MegabitsPerSecond => "megabits per second",
            Unit::Milliseconds => "milliseconds",
            Unit::Seconds => "seconds",
            Unit::Minutes => "minutes",
            Unit::Bytes => "bytes",
            Unit::Decibels => "decibels",
            Unit::Level => "level",
            Unit::Fraction => "fraction of the picture",
            Unit::Port => "port",
            Unit::Count => "count",
            Unit::Folder => "path",
            Unit::Choice => "choice",
            Unit::Hertz => "hertz",
            Unit::Megabytes => "megabytes",
            Unit::Nits => "nits",
            Unit::Ratio => "ratio",
            Unit::Degrees => "degrees",
        }
    }
}

// ---------------------------------------------------------------------------
// The rules
// ---------------------------------------------------------------------------

/// One dynamically discovered compute device entry matching the accelerator
/// and peer-device inventory contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeDevice {
    /// Device identifier (e.g. `cpu`, `dsp`, `npu:<id>`, `gpu:<id>`, `vulkan:<id>`, `directml:<id>`, `cuda:<n>`).
    pub id: String,
    /// Human-readable adapter name reported by the OS or peer.
    pub name: String,
    /// Backend class (`cpu`, `npu`, `gpu`, `dsp`, `directml`, `vulkan`, `cuda`).
    pub backend: String,
    /// Whether the device passed verification and is currently available.
    pub available: bool,
}

/// Checks whether `value` is a syntactically valid compute device identifier.
///
/// Accepts `cpu`, `auto`, `dsp`, or an explicit `<backend>:<id>` for any
/// supported compute backend (`npu`, `gpu`, `directml`, `dml`, `vulkan`, or
/// uncapped `cuda:<n>`). Bare backend class names like `gpu` or `npu`, empty
/// ids, and malformed cuda indices are rejected.
pub fn is_valid_compute_device_id(value: &str) -> bool {
    if matches!(value, "cpu" | "auto" | "dsp") {
        return true;
    }
    let Some((prefix, id)) = value.split_once(':') else {
        return false;
    };
    if id.is_empty() || id.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
        return false;
    }
    match prefix {
        "cuda" => id.bytes().all(|b| b.is_ascii_digit()) && id.parse::<u32>().is_ok(),
        "npu" | "gpu" | "directml" | "dml" | "vulkan" => true,
        _ => false,
    }
}

/// Enumerates live compute devices from the operating-system discovery layer
/// without any artificial device-count or backend cap.
pub fn discover_compute_devices() -> Vec<ComputeDevice> {
    let mut devices = vec![ComputeDevice {
        id: "cpu".to_owned(),
        name: "CPU".to_owned(),
        backend: "cpu".to_owned(),
        available: true,
    }];
    let signal = disc_os_ffi::signal::probe();
    if signal.unsigned.is_ok() {
        devices.push(ComputeDevice {
            id: "dsp".to_owned(),
            name: "Signal processor".to_owned(),
            backend: "dsp".to_owned(),
            available: true,
        });
    }
    let compute = disc_os_ffi::compute::probe();
    for device in compute.devices {
        let available = match device.backend.as_str() {
            "npu" => compute.npu.is_ok(),
            "gpu" => compute.gpu.is_ok(),
            _ => false,
        };
        devices.push(ComputeDevice {
            id: format!("{}:{}", device.backend, device.id),
            name: device.name,
            backend: device.backend,
            available,
        });
    }
    devices
}

/// Enumerates live compute devices needed to validate `requested` without
/// opening an unnecessary QNN HTP session when `requested` is non-NPU or does
/// not match any hardware NPU adapter ID on the host.
pub fn discover_compute_devices_for(requested: &str) -> Vec<ComputeDevice> {
    if disc_os_ffi::compute::has_reusable_probe() {
        return discover_compute_devices();
    }
    let mut devices = vec![ComputeDevice {
        id: "cpu".to_owned(),
        name: "CPU".to_owned(),
        backend: "cpu".to_owned(),
        available: true,
    }];
    if matches!(requested, "cpu" | "auto") {
        return devices;
    }
    if requested == "dsp" {
        if disc_os_ffi::signal::probe().unsigned.is_ok() {
            devices.push(ComputeDevice {
                id: "dsp".to_owned(),
                name: "Signal processor".to_owned(),
                backend: "dsp".to_owned(),
                available: true,
            });
        }
        return devices;
    }
    if let Some(npu_id) = requested.strip_prefix("npu:") {
        if !disc_os_ffi::compute::has_npu_adapter_id(npu_id) {
            return devices;
        }
        return discover_compute_devices();
    }
    let compute = disc_os_ffi::compute::probe_gpu_only();
    for device in compute.devices {
        let available = device.backend == "gpu" && compute.gpu.is_ok();
        devices.push(ComputeDevice {
            id: format!("{}:{}", device.backend, device.id),
            name: device.name,
            backend: device.backend,
            available,
        });
    }
    devices
}

/// Validates a requested compute device against a dynamically discovered
/// device inventory. `cpu` and `auto` are always permitted; explicit device
/// ids must exist in `inventory` with `available == true`.
pub fn validate_compute_device(
    requested: &str,
    inventory: &[ComputeDevice],
) -> Result<(), String> {
    if !is_valid_compute_device_id(requested) {
        return Err(format!(
            "unknown compute device {requested:?}; choose cpu, auto, or a discovered available device id"
        ));
    }
    if matches!(requested, "cpu" | "auto") {
        return Ok(());
    }
    match inventory.iter().find(|device| device.id == requested) {
        Some(device) if device.available => Ok(()),
        Some(_) => Err(format!("compute device {requested:?} is unavailable")),
        None => Err(format!(
            "compute device {requested:?} is unavailable; choose an available device from accelerator.probe"
        )),
    }
}

/// Validates a `layout.scale_preference` string: either `"auto"` (case-insensitive,
/// no surrounding whitespace) or a finite decimal layout scale in `0.5..=8.0`.
pub fn validate_layout_scale_preference(text: &str) -> Result<(), String> {
    if text.is_empty() || text.trim() != text {
        return Err("scale_preference must not be empty or blank".to_owned());
    }
    if text.eq_ignore_ascii_case("auto") {
        return Ok(());
    }
    let scale: f64 = text.parse().map_err(|_| {
        format!("scale_preference {text:?} must be \"auto\" or a number between 0.5 and 8.0")
    })?;
    if !scale.is_finite() || !(0.5..=8.0).contains(&scale) {
        return Err(format!(
            "scale_preference {text:?} must be between 0.5 and 8.0"
        ));
    }
    Ok(())
}

/// The primary track follows the product's language preference. Explicit
/// numbers always identify the one-based position in the container.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum FingerprintTrack {
    Primary,
    All,
    Number(usize),
}

impl FingerprintTrack {
    pub fn parse(raw: &Value) -> Result<Self, String> {
        let number = match raw.as_str() {
            Some("primary") => return Ok(Self::Primary),
            Some("all") => return Ok(Self::All),
            Some(s) if !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()) => {
                s.parse::<usize>().ok()
            }
            Some(_) => None,
            None => raw.as_u64().and_then(|n| usize::try_from(n).ok()),
        };
        number.filter(|n| *n > 0).map(Self::Number).ok_or_else(|| {
            "audio_track must be primary, all or a track number starting at 1".to_owned()
        })
    }

    pub fn to_json(self) -> Value {
        match self {
            Self::Primary => json!("primary"),
            Self::All => json!("all"),
            Self::Number(n) => json!(n),
        }
    }
}

/// Parse and validate `stream.whip_audio_tracks` (empty follows primary track `[1]`;
/// otherwise comma-separated unique track indices in `1..=6`).
pub fn parse_whip_audio_tracks(raw: &str) -> Result<Vec<u64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(vec![1]);
    }
    let mut ids = Vec::new();
    for token in trimmed.split(',') {
        let tok = token.trim();
        if tok.is_empty() {
            return Err(format!(
                "stream.whip_audio_tracks {raw:?} contains an empty track entry; use comma-separated integers 1..=6"
            ));
        }
        let id: u64 = tok.parse().map_err(|_| {
            format!(
                "stream.whip_audio_tracks entry {tok:?} is not a valid track index; use integers 1..=6"
            )
        })?;
        if !(1..=6).contains(&id) {
            return Err(format!(
                "stream.whip_audio_tracks track index {id} is out of range; use 1..=6"
            ));
        }
        if ids.contains(&id) {
            return Err(format!(
                "stream.whip_audio_tracks contains duplicate track index {id}"
            ));
        }
        ids.push(id);
    }
    Ok(ids)
}

fn validate_eq_band_json_value(index: usize, value: &Value) -> Result<(), String> {
    let obj = value.as_object().ok_or_else(|| {
        format!("EQ band #{index} must be a JSON object")
    })?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "enabled" | "filter_type" | "freq_hz" | "gain_db" | "q"
        ) {
            return Err(format!(
                "EQ band #{index} contains unknown field {key:?}"
            ));
        }
    }
    if let Some(enabled) = obj.get("enabled") {
        if !enabled.is_boolean() {
            return Err(format!("EQ band #{index} field \"enabled\" must be a boolean"));
        }
    }
    let filter_type = obj
        .get("filter_type")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("EQ band #{index} requires string field \"filter_type\""))?;
    if !matches!(
        filter_type,
        "off" | "high_pass" | "low_shelf" | "peaking" | "high_shelf" | "low_pass"
    ) {
        return Err(format!(
            "EQ band #{index} has unknown filter_type {filter_type:?}; use one of: off, high_pass, low_shelf, peaking, high_shelf, low_pass"
        ));
    }
    let freq_hz = obj
        .get("freq_hz")
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("EQ band #{index} requires numeric field \"freq_hz\""))?;
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(format!(
            "EQ band #{index} freq_hz must be a finite number larger than zero"
        ));
    }
    if let Some(gain_val) = obj.get("gain_db") {
        let gain_db = gain_val
            .as_f64()
            .ok_or_else(|| format!("EQ band #{index} field \"gain_db\" must be a number"))?;
        if !gain_db.is_finite() || !(-32.0..=32.0).contains(&gain_db) {
            return Err(format!(
                "EQ band #{index} gain_db must be a finite number between -32.0 and 32.0 dB"
            ));
        }
    }
    if let Some(q_val) = obj.get("q") {
        let q = q_val
            .as_f64()
            .ok_or_else(|| format!("EQ band #{index} field \"q\" must be a number"))?;
        if !q.is_finite() || q <= 0.0 {
            return Err(format!(
                "EQ band #{index} q must be a finite number larger than zero"
            ));
        }
    }
    Ok(())
}

/// Validate `audio.eq_bands_json` (empty uses individual EQ band controls;
/// otherwise a non-empty JSON array of valid parametric EQ band objects).
pub fn validate_eq_bands_json(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("audio.eq_bands_json is not valid JSON: {e}"))?;
    let bands = parsed.as_array().ok_or_else(|| {
        "audio.eq_bands_json must be a JSON array of EQ band objects".to_owned()
    })?;
    if bands.is_empty() {
        return Err(
            "audio.eq_bands_json must not be an empty array; leave it blank to use default bands"
                .to_owned(),
        );
    }
    for (idx, band) in bands.iter().enumerate() {
        validate_eq_band_json_value(idx, band)?;
    }
    Ok(())
}

/// Validate `audio.source_filters_json` (empty disables per-source overrides;
/// otherwise a JSON object mapping non-empty source keys to valid filter chains).
pub fn validate_source_filters_json(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("audio.source_filters_json is not valid JSON: {e}"))?;
    let map = parsed.as_object().ok_or_else(|| {
        "audio.source_filters_json must be a JSON object keyed by source ID".to_owned()
    })?;
    let check_num = |source: &str,
                     field: &str,
                     val: &Value,
                     min: f64,
                     max: f64,
                     strict_min: bool|
     -> Result<(), String> {
        let num = val.as_f64().ok_or_else(|| {
            format!("source filter {source:?} field {field:?} must be a number")
        })?;
        let lower_ok = if strict_min { num > min } else { num >= min };
        if !num.is_finite() || !lower_ok || num > max {
            return Err(format!(
                "source filter {source:?} field {field:?} value {num} is out of valid range"
            ));
        }
        Ok(())
    };
    let check_bool = |source: &str, field: &str, val: &Value| -> Result<(), String> {
        if !val.is_boolean() {
            return Err(format!(
                "source filter {source:?} field {field:?} must be a boolean"
            ));
        }
        Ok(())
    };
    for (source_key, chain_val) in map {
        if source_key.trim().is_empty() {
            return Err("audio.source_filters_json contains an empty source key".to_owned());
        }
        let obj = chain_val.as_object().ok_or_else(|| {
            format!("source filter {source_key:?} must be a JSON object")
        })?;
        for (field, val) in obj {
            match field.as_str() {
                "dereverberation" => {
                    let settings: disc_library::audio_dereverberation::Settings =
                        serde_json::from_value(val.clone()).map_err(|e| {
                            format!("source filter {source_key:?} dereverberation: {e}")
                        })?;
                    settings.validate().map_err(|e| {
                        format!("source filter {source_key:?} dereverberation: {e}")
                    })?;
                }
                "gain_db" => check_num(source_key, field, val, -60.0, 30.0, false)?,
                "invert_polarity"
                | "noise_suppression_enabled"
                | "noise_gate_enabled"
                | "expander_enabled"
                | "eq_enabled"
                | "compressor_enabled"
                | "limiter_enabled"
                | "loudness_enabled"
                | "loudness_bypass" => check_bool(source_key, field, val)?,
                "noise_suppression_method" => {
                    let s = val.as_str().ok_or_else(|| {
                        format!("source filter {source_key:?} field {field:?} must be a string")
                    })?;
                    if !matches!(s, "spectral_gate" | "adaptive" | "wiener") {
                        return Err(format!(
                            "source filter {source_key:?} has unknown noise_suppression_method {s:?}; use one of: spectral_gate, adaptive, wiener"
                        ));
                    }
                }
                "noise_suppression_level_db"
                | "noise_gate_close_db"
                | "noise_gate_open_db"
                | "expander_threshold_db"
                | "compressor_threshold_db"
                | "limiter_ceiling_db" => check_num(source_key, field, val, -70.0, 0.0, false)?,
                "noise_gate_attack_ms"
                | "expander_attack_ms"
                | "compressor_attack_ms"
                | "limiter_attack_ms" => check_num(source_key, field, val, 0.0, 1000.0, true)?,
                "noise_gate_hold_ms" => check_num(source_key, field, val, 0.0, 5000.0, false)?,
                "noise_gate_release_ms"
                | "expander_release_ms"
                | "compressor_release_ms"
                | "limiter_release_ms" => check_num(source_key, field, val, 0.0, 5000.0, true)?,
                "loudness_target_lufs" => {
                    // BS.1770-6 Annex 1 gates at -70 LUFS. With gain 10^(dB/20),
                    // the target cannot exceed -70 + 20 log10(f64::MAX).
                    // Other endpoints are finite binary64 extrema, digital
                    // full scale (0 dBTP), and instantaneous response (0 ms).
                    let max = 20.0 * f64::MAX.log10() - 70.0;
                    check_num(source_key, field, val, f64::MIN, max, false)?;
                },
                "loudness_ceiling_dbtp" => check_num(source_key, field, val, f64::MIN, 0.0, false)?,
                "loudness_response_ms" => check_num(source_key, field, val, 0.0, f64::MAX, false)?,
                "loudness_channel_positions" => {
                    if !val.is_null() {
                        let positions: Vec<disc_library::audio_restoration::LoudnessChannelPosition> =
                            serde_json::from_value(val.clone()).map_err(|e| {
                                format!(
                                    "source filter {source_key:?} field {field:?} must be an array of speaker positions: {e}"
                                )
                            })?;
                        disc_library::audio_restoration::speaker_measurement_weights(&positions)
                            .map_err(|e| {
                                format!(
                                    "source filter {source_key:?} field {field:?} is invalid: {e}"
                                )
                            })?;
                    }
                }
                "loudness_render_context" => {
                    if !val.is_null() {
                        let context: disc_library::audio_restoration::LoudnessRenderContext =
                            serde_json::from_value(val.clone()).map_err(|e| {
                                format!(
                                    "source filter {source_key:?} field {field:?} must name the rendered loudspeaker configuration and rendering algorithm: {e}"
                                )
                            })?;
                        if context.loudspeaker_configuration.trim().is_empty()
                            || context.rendering_algorithm.trim().is_empty()
                        {
                            return Err(format!(
                                "source filter {source_key:?} field {field:?} needs a non-empty loudspeaker_configuration and rendering_algorithm"
                            ));
                        }
                    }
                }
                "expander_preset" => {
                    let s = val.as_str().ok_or_else(|| {
                        format!("source filter {source_key:?} field {field:?} must be a string")
                    })?;
                    if !matches!(s, "expander" | "gate") {
                        return Err(format!(
                            "source filter {source_key:?} has unknown expander_preset {s:?}; use one of: expander, gate"
                        ));
                    }
                }
                "expander_ratio" | "compressor_ratio" => {
                    check_num(source_key, field, val, 0.0, f64::MAX, true)?
                }
                "expander_output_gain_db" | "compressor_output_gain_db" => {
                    check_num(source_key, field, val, -32.0, 32.0, false)?
                }
                "expander_detector" => {
                    let s = val.as_str().ok_or_else(|| {
                        format!("source filter {source_key:?} field {field:?} must be a string")
                    })?;
                    if !matches!(s, "rms" | "peak") {
                        return Err(format!(
                            "source filter {source_key:?} has unknown expander_detector {s:?}; use one of: rms, peak"
                        ));
                    }
                }
                "eq_bands" => {
                    let arr = val.as_array().ok_or_else(|| {
                        format!("source filter {source_key:?} field \"eq_bands\" must be a JSON array")
                    })?;
                    for (idx, band) in arr.iter().enumerate() {
                        validate_eq_band_json_value(idx, band).map_err(|e| {
                            format!("source filter {source_key:?}: {e}")
                        })?;
                    }
                }
                _ => {
                    return Err(format!(
                        "source filter {source_key:?} contains unknown field {field:?}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validate `audio.voice_loudness_channel_positions` (empty leaves the live
/// voice loudness stage on the published weights of the channel count;
/// otherwise a JSON array of rendered speaker positions).
pub fn validate_voice_loudness_channel_positions(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let positions: Vec<disc_library::audio_restoration::LoudnessChannelPosition> =
        serde_json::from_str(trimmed).map_err(|e| {
            format!("audio.voice_loudness_channel_positions must be a JSON array of speaker positions: {e}")
        })?;
    disc_library::audio_restoration::speaker_measurement_weights(&positions)
        .map_err(|e| format!("audio.voice_loudness_channel_positions is invalid: {e}"))?;
    Ok(())
}

/// Validate `audio.source_balance_sync_json` (empty disables per-source
/// overrides; otherwise a JSON object mapping non-empty source keys such as
/// `"desktop"`, `"mic"`, `"track:1"`, `"track:2"`, `"track:3"`, or a scene
/// audio source ID to balance, pan law, mono downmix, sync offset, and
/// transition smoothing controls).
pub fn validate_source_balance_sync_json(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("audio.source_balance_sync_json is not valid JSON: {e}"))?;
    let map = parsed.as_object().ok_or_else(|| {
        "audio.source_balance_sync_json must be a JSON object keyed by source ID".to_owned()
    })?;
    for (source_key, entry_val) in map {
        if source_key.trim().is_empty() || source_key.chars().any(char::is_control) {
            return Err(
                "audio.source_balance_sync_json contains an empty or invalid source key".to_owned(),
            );
        }
        let obj = entry_val.as_object().ok_or_else(|| {
            format!("source balance/sync {source_key:?} must be a JSON object")
        })?;
        for (field, val) in obj {
            match field.as_str() {
                "balance" => {
                    let num = val.as_f64().ok_or_else(|| {
                        format!("source balance/sync {source_key:?} field \"balance\" must be a number")
                    })?;
                    if !num.is_finite() || !(-1.0..=1.0).contains(&num) {
                        return Err(format!(
                            "source balance/sync {source_key:?} field \"balance\" value {num} must be between -1.0 and 1.0"
                        ));
                    }
                }
                "pan_law" => {
                    let s = val.as_str().ok_or_else(|| {
                        format!("source balance/sync {source_key:?} field \"pan_law\" must be a string")
                    })?;
                    if !matches!(s, "balance" | "constant_power" | "equal_power_balance") {
                        return Err(format!(
                            "source balance/sync {source_key:?} has unknown pan_law {s:?}; use one of: balance, constant_power, equal_power_balance"
                        ));
                    }
                }
                "mono_downmix" => {
                    if !val.is_boolean() {
                        return Err(format!(
                            "source balance/sync {source_key:?} field \"mono_downmix\" must be a boolean"
                        ));
                    }
                }
                "sync_offset_ms" => {
                    let num = val.as_f64().ok_or_else(|| {
                        format!("source balance/sync {source_key:?} field \"sync_offset_ms\" must be a number")
                    })?;
                    if !num.is_finite() {
                        return Err(format!(
                            "source balance/sync {source_key:?} field \"sync_offset_ms\" must be finite"
                        ));
                    }
                }
                "smoothing_ms" => {
                    let num = val.as_f64().ok_or_else(|| {
                        format!("source balance/sync {source_key:?} field \"smoothing_ms\" must be a number")
                    })?;
                    if !num.is_finite() || num < 0.0 {
                        return Err(format!(
                            "source balance/sync {source_key:?} field \"smoothing_ms\" must be finite and non-negative"
                        ));
                    }
                }
                _ => {
                    return Err(format!(
                        "source balance/sync {source_key:?} contains unknown field {field:?}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Normalize an ISO 639-1 (2-letter) or ISO 639-2 (3-letter) language code into
/// a lowercase 3-byte ASCII ISO 639-2 code.
pub fn normalize_audio_language_code(tag: &str) -> Result<[u8; 3], String> {
    let clean = tag.trim().to_ascii_lowercase();
    let bytes = clean.as_bytes();
    if bytes.len() == 3 && bytes.iter().all(u8::is_ascii_alphabetic) {
        return Ok([bytes[0], bytes[1], bytes[2]]);
    }
    if bytes.len() == 2 && bytes.iter().all(u8::is_ascii_alphabetic) {
        let mapped = match [bytes[0], bytes[1]] {
            [b'e', b'n'] => *b"eng",
            [b'e', b's'] => *b"spa",
            [b'f', b'r'] => *b"fra",
            [b'd', b'e'] => *b"deu",
            [b'i', b't'] => *b"ita",
            [b'p', b't'] => *b"por",
            [b'j', b'a'] => *b"jpn",
            [b'k', b'o'] => *b"kor",
            [b'z', b'h'] => *b"zho",
            [b'r', b'u'] => *b"rus",
            [b'n', b'l'] => *b"nld",
            [b'p', b'l'] => *b"pol",
            [b's', b'v'] => *b"swe",
            [b'n', b'o'] => *b"nor",
            [b'd', b'a'] => *b"dan",
            [b'f', b'i'] => *b"fin",
            [b't', b'r'] => *b"tur",
            [b'a', b'r'] => *b"ara",
            [b'h', b'i'] => *b"hin",
            [b'c', b's'] => *b"ces",
            [b'e', b'l'] => *b"ell",
            [b'h', b'e'] => *b"heb",
            [b'h', b'u'] => *b"hun",
            [b'r', b'o'] => *b"ron",
            [b't', b'h'] => *b"tha",
            [b'v', b'i'] => *b"vie",
            [b'u', b'k'] => *b"ukr",
            _ => {
                return Err(format!(
                    "unrecognized 2-letter ISO 639-1 language code {tag:?}; use a 3-letter ISO 639-2 code"
                ));
            }
        };
        return Ok(mapped);
    }
    Err(format!(
        "audio language {tag:?} must be a 2-letter ISO 639-1 or 3-letter ISO 639-2 ASCII code"
    ))
}

/// Parse `output.audio_track_languages`, accepting:
/// - empty `""` (inherit from `disc.preferred_languages`),
/// - a single language code applied to all tracks (e.g. `"jpn"` or `"ja"`),
/// - per-track `track:lang` mappings (e.g. `"1:eng,2:jpn,3:fra"`), or
/// - a positional comma-separated list for tracks `1..=6` (e.g. `"eng,jpn,fra"`).
pub fn parse_audio_track_languages(
    raw: &str,
) -> Result<(Option<[u8; 3]>, BTreeMap<u64, [u8; 3]>), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((None, BTreeMap::new()));
    }
    let tokens: Vec<&str> = trimmed.split(',').collect();
    if tokens.len() == 1 && !tokens[0].contains(':') {
        let code = normalize_audio_language_code(tokens[0])?;
        return Ok((Some(code), BTreeMap::new()));
    }
    let has_explicit_pairs = tokens.iter().any(|t| t.contains(':'));
    let mut map = BTreeMap::new();
    for (idx, token) in tokens.iter().enumerate() {
        let tok = token.trim();
        if tok.is_empty() {
            return Err(format!(
                "output.audio_track_languages {raw:?} contains an empty entry"
            ));
        }
        if has_explicit_pairs {
            let Some((id_str, lang_str)) = tok.split_once(':') else {
                return Err(format!(
                    "output.audio_track_languages entry {tok:?} must use track:lang syntax when track IDs are specified"
                ));
            };
            let tid: u64 = id_str.trim().parse().map_err(|_| {
                format!(
                    "output.audio_track_languages track index {id_str:?} must be an integer in 1..=6"
                )
            })?;
            if !(1..=6).contains(&tid) {
                return Err(format!(
                    "output.audio_track_languages track index {tid} is out of range; use 1..=6"
                ));
            }
            let code = normalize_audio_language_code(lang_str)?;
            if map.insert(tid, code).is_some() {
                return Err(format!(
                    "output.audio_track_languages contains duplicate track index {tid}"
                ));
            }
        } else {
            let tid = (idx + 1) as u64;
            if tid > 6 {
                return Err(
                    "output.audio_track_languages supports at most 6 positional tracks (1..=6)"
                        .to_owned(),
                );
            }
            let code = normalize_audio_language_code(tok)?;
            map.insert(tid, code);
        }
    }
    Ok((None, map))
}

/// Resolve the runtime ISO 639-2 language code for studio recording track `track_id` (`1..=6`),
/// preferring `output.audio_track_languages`, then `disc.preferred_languages`, then `fallback`.
pub fn resolve_audio_track_language(
    reg: Option<&SettingsRegistry>,
    track_id: u64,
    fallback: [u8; 3],
) -> [u8; 3] {
    let Some(r) = reg else {
        return fallback;
    };
    if let Ok(raw) = r.get_text("output.audio_track_languages") {
        if let Ok((default_override, per_track)) = parse_audio_track_languages(&raw) {
            if let Some(&code) = per_track.get(&track_id) {
                return code;
            }
            if let Some(code) = default_override {
                return code;
            }
        }
    }
    if let Ok(pref) = r.get_text("disc.preferred_languages") {
        for tok in pref.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Ok(code) = normalize_audio_language_code(t) {
                return code;
            }
        }
    }
    fallback
}

/// The rule a value has to satisfy. Every rule names a floor or a physical
/// fact; none of them names a ceiling the program invented.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// A switch.
    Boolean,
    /// Any whole number, positive, negative or zero.
    AnyInt,
    /// Any finite number, positive, negative or zero.
    AnyFloat,
    /// A number larger than zero.
    Positive,
    /// A finite multiplier of at least 1.0 (unbounded above).
    AtLeastOne,
    /// A positive count that fits in an unsigned 32-bit integer.
    PositiveU32,
    /// A count of zero or more that fits in an unsigned 32-bit integer.
    NonNegativeU32,
    /// A count of zero or more that fits in an unsigned 64-bit integer.
    NonNegativeU64,
    /// One of the 14 ISO/IEC 11172-3 MPEG-1 Layer III CBR bitrates (32..=320 kbps).
    Mpeg1Layer3Bitrate,
    /// A number of zero or more.
    NonNegative,
    /// Zero (automatic) or at least `min` (e.g., minimum pixel stride in bytes).
    ZeroOrAtLeast(i64),
    /// A whole number inside a fixed range, where the range names a fact
    /// about what carries the value.
    BoundedInt {
        /// The smallest value the setting accepts.
        min: i64,
        /// The largest value the setting accepts.
        max: i64,
    },
    /// A finite floating-point value inside a fixed range, where the range
    /// names a fact about what carries the value (e.g. codec CRF `0.0..=51.0`).
    BoundedFloat {
        /// The smallest value the setting accepts.
        min: f64,
        /// The largest value the setting accepts.
        max: f64,
    },
    /// A whole number with a lower floor and no upper ceiling.
    MinInt {
        /// The smallest value the setting accepts.
        min: i64,
    },
    /// A display the host reports, named by its index.
    MonitorIndex,
    /// A picture size: larger than zero and even, because the frame is
    /// carried on a 4:2:0 grid.
    PictureSize,
    /// A picture size that may be zero, which keeps the size that was
    /// captured.
    PictureSizeOrKeep,
    /// A network port, in the range the transport allows.
    Port,
    /// A fraction of the picture, from nothing to all of it.
    Fraction,
    /// A fraction strictly greater than zero and at most one.
    PositiveFraction,
    /// A non-empty comma-separated list of positive whole numbers.
    PositiveIntList,
    /// A percentage between 0 and 100 inclusive.
    Percentage,
    /// A sound level between the EBU R128 absolute silence gate (-70 dB) and full scale (0 dB).
    SoundLevel,
    /// A silence-detection threshold in decibels relative to full scale (-120..=0 dBFS).
    SilenceThresholdDb,
    /// A compressed audio stream bitrate across supported lossy codecs (16..=2304 kbps).
    AudioBitrate,
    /// A peak-limiter attack window in milliseconds ((0.0, 1000.0]).
    LimiterAttackMs,
    /// A peak-limiter release window in milliseconds ((0.0, 5000.0]).
    LimiterReleaseMs,
    /// A peak-limiter look-ahead window in milliseconds ([0.0, 250.0]).
    LimiterLookaheadMs,
    /// A dynamics hold window in milliseconds ([0.0, 5000.0]).
    HoldTimeMs,
    /// A signed audio stage gain adjustment in decibels ([-32.0, 32.0]).
    GainDb,
    /// A finite signed unit control value in `[-1.0, 1.0]` (such as left/right balance or pan).
    SignedUnit,
    /// One of a fixed set of names.
    Choice(&'static [&'static str]),
    /// One of a fixed set of whole numbers.
    IntChoice(&'static [i64]),
    /// A non-negative finite TIFF resolution fitting in a 32-bit RATIONAL.
    TiffResolution,
    /// Optional comma-separated per-channel TIFF bit widths (each 1..=64).
    TiffChannelBits,
    /// Optional comma-separated per-channel TIFF sample formats (`unsigned`, `signed`, `float`).
    TiffChannelSampleFormats,
    /// A current picture compute route, including an exact discovered device.
    Accelerator,
    /// Any dynamically discovered compute device (`cpu`, `auto`, `dsp`,
    /// `npu:<id>`, `gpu:<id>`, `directml:<id>`, `vulkan:<id>`, uncapped
    /// `cuda:<n>`), validated against live discovery.
    ComputeDevice,
    /// Layout scale preference: `"auto"` or a finite scale in `0.5..=8.0`.
    LayoutScalePreference,
    /// Reported display DPI within the supported 50%..400% range (`48.0..=384.0`).
    DisplayDpi,
    /// Whole-pixel window, display, or margin extent within `min..=max`.
    PixelExtent { min: u32, max: u32 },
    /// A free name, an address or a path.
    Text,
    /// An optional local output folder path (empty or free of `..` traversal and NUL bytes).
    OutputFolder,
    /// Comma-separated unique WHIP audio track indices in `1..=6` (or empty for primary track).
    WhipAudioTracks,
    /// Optional JSON array of parametric EQ band definitions.
    EqBandsJson,
    /// Optional JSON object mapping source keys to per-source audio filter chains.
    SourceFiltersJson,
    /// Optional JSON array of rendered speaker positions for the live voice
    /// loudness stage, describing a layout no published channel order covers.
    VoiceLoudnessChannelPositions,
    /// Optional JSON object mapping source keys to per-source balance, pan law,
    /// mono downmix, sync offset, and smoothing controls.
    SourceBalanceSyncJson,
    /// Optional JSON object mapping source keys to per-source render delays.
    RenderDelaySourcesJson,
    /// Optional JSON object mapping source keys to per-source scroll specs.
    ScrollSourcesJson,
    /// Optional JSON text describing per-axis scroll bounds (empty means no bounds).
    ScrollBoundsJson,
    /// Optional JSON object or array mapping Cineon timeline reel names to media paths.
    CineonSourcesJson,
    /// Optional JSON object mapping SGI timeline reel names to media paths.
    SgiSourcesJson,
    /// Optional JSON array or map of configured online metadata sources for
    /// actor/director tag search.
    MetadataSourcesJson,
    /// Single-file SGI output name pattern (no path separators or directory traversal).
    SgiNamePattern,
    /// Single-component plain file name staying inside an output folder (no path separators, drive prefix, NUL, or `.`/`..`).
    PlainFileName,
    /// Single-component playback preview index file name (plain file name that cannot collide with control, staging, or preview image files).
    PreviewIndexName,
    /// Optional ISO 639-1/639-2 language specification for recorded audio tracks.
    AudioTrackLanguages,
    /// Positive rational (`N/D`) or decimal frame rate text (e.g. `"25"`, `"29.97"`, `"30000/1001"`).
    RationalFrameRate,
}

impl Rule {
    /// Check a value against the rule. A value that breaks the rule is
    /// refused with the reason; it is never changed.
    pub fn check(&self, kind: ValueType, value: &SettingValue) -> Result<(), String> {
        if value.kind() != kind {
            return Err(format!(
                "the value must be a {}",
                kind.label()
            ));
        }
        if let SettingValue::Int(v) = value {
            // Every rule but the 64-bit-wide one keeps the whole-number range
            // it has always carried, so widening one count never widens the
            // rest of the registry.
            if !matches!(self, Rule::NonNegativeU64) && i64::try_from(*v).is_err() {
                return Err("the value must fit in a 64-bit whole number".to_owned());
            }
        }
        match self {
            Rule::Boolean | Rule::AnyInt => Ok(()),
            Rule::AnyFloat => match value {
                SettingValue::Float(v) if !v.is_finite() => {
                    Err("the value must be a finite number".to_owned())
                }
                _ => Ok(()),
            },
            Rule::Positive => match value {
                SettingValue::Int(v) if *v <= 0 => {
                    Err("the value must be larger than zero".to_owned())
                }
                SettingValue::Float(v) if !v.is_finite() || *v <= 0.0 => {
                    Err("the value must be a finite number larger than zero".to_owned())
                }
                _ => Ok(()),
            },
            Rule::AtLeastOne => match value {
                SettingValue::Int(v) if *v < 1 => {
                    Err("the value must be at least 1".to_owned())
                }
                SettingValue::Float(v) if !v.is_finite() || *v < 1.0 => {
                    Err("the value must be a finite number of at least 1.0".to_owned())
                }
                _ => Ok(()),
            },
            Rule::PositiveU32 => match value {
                SettingValue::Int(v) if *v <= 0 => {
                    Err("the value must be larger than zero".to_owned())
                }
                SettingValue::Int(v) if *v > i128::from(u32::MAX) => {
                    Err(format!("the value must not exceed {}", u32::MAX))
                }
                _ => Ok(()),
            },
            Rule::NonNegativeU32 => match value {
                SettingValue::Int(v) if *v < 0 => {
                    Err("the value must not be below zero".to_owned())
                }
                SettingValue::Int(v) if *v > i128::from(u32::MAX) => {
                    Err(format!("the value must not exceed {}", u32::MAX))
                }
                _ => Ok(()),
            },
            Rule::NonNegativeU64 => match value {
                SettingValue::Int(v) if *v < 0 => {
                    Err("the value must not be below zero".to_owned())
                }
                SettingValue::Int(v) if *v > i128::from(u64::MAX) => {
                    Err(format!("the value must not exceed {}", u64::MAX))
                }
                _ => Ok(()),
            },
            Rule::Mpeg1Layer3Bitrate => match value {
                SettingValue::Int(v)
                    if matches!(
                        *v,
                        32 | 40 | 48 | 56 | 64 | 80 | 96 | 112 | 128 | 160 | 192 | 224 | 256 | 320
                    ) =>
                {
                    Ok(())
                }
                SettingValue::Int(v) => Err(format!(
                    "unsupported MP3 bitrate {v} kbps; use one of: 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320"
                )),
                _ => Err("the value must be a whole number".to_owned()),
            },
            Rule::NonNegative => match value {
                SettingValue::Int(v) if *v < 0 => {
                    Err("the value must not be below zero".to_owned())
                }
                SettingValue::Float(v) if !v.is_finite() || *v < 0.0 => {
                    Err("the value must be a finite number of zero or more".to_owned())
                }
                _ => Ok(()),
            },
            Rule::ZeroOrAtLeast(min) => match value {
                SettingValue::Int(0) => Ok(()),
                SettingValue::Int(v) if *v >= i128::from(*min) => Ok(()),
                SettingValue::Int(_) => Err(format!(
                    "the value must be 0 (automatic) or at least {min}"
                )),
                _ => Err("the value must be a whole number".to_owned()),
            },
            Rule::BoundedInt { min, max } => match value {
                SettingValue::Int(v) if *v < i128::from(*min) => Err(format!(
                    "the value must be at least {min}"
                )),
                SettingValue::Int(v) if *v > i128::from(*max) => Err(format!(
                    "the value must not exceed {max}"
                )),
                _ => Ok(()),
            },
            Rule::BoundedFloat { min, max } => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < *min || *v > *max => Err(format!(
                    "the value must be a finite number between {min} and {max}"
                )),
                _ => Ok(()),
            },
            Rule::MinInt { min } => match value {
                SettingValue::Int(v) if *v < i128::from(*min) => Err(format!(
                    "the value must be at least {min}"
                )),
                _ => Ok(()),
            },
            Rule::MonitorIndex => match value {
                SettingValue::Int(index) => {
                    let index = i64::try_from(*index).map_err(|_| {
                        "the value must fit in a 64-bit whole number".to_owned()
                    })?;
                    let displays = crate::projector_limits::live_display_count();
                    if crate::projector_limits::monitor_index_binds(index, displays) {
                        Ok(())
                    } else {
                        Err(crate::projector_limits::monitor_index_refusal(index, displays))
                    }
                }
                _ => Err("the value must be a whole number".to_owned()),
            },
            Rule::PictureSize => match value {
                SettingValue::Int(v) if *v <= 0 => {
                    Err("the picture size must be larger than zero".to_owned())
                }
                SettingValue::Int(v) if *v % 2 != 0 => Err(
                    "the picture size must be even, because the frame is carried on a 4:2:0 grid"
                        .to_owned(),
                ),
                _ => Ok(()),
            },
            Rule::PictureSizeOrKeep => match value {
                SettingValue::Int(v) if *v < 0 => {
                    Err("the picture size must not be below zero".to_owned())
                }
                SettingValue::Int(v) if *v % 2 != 0 => Err(
                    "the picture size must be even, because the frame is carried on a 4:2:0 grid"
                        .to_owned(),
                ),
                _ => Ok(()),
            },
            Rule::Port => match value {
                SettingValue::Int(v) if *v < 1 || *v > 65535 => {
                    Err("the port must be between 1 and 65535".to_owned())
                }
                _ => Ok(()),
            },
            Rule::Fraction => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < 0.0 || *v > 1.0 => {
                    Err("the fraction must be between zero and one".to_owned())
                }
                _ => Ok(()),
            },
            Rule::PositiveFraction => match value {
                SettingValue::Float(v) if !v.is_finite() || *v <= 0.0 || *v > 1.0 => {
                    Err("the fraction must be greater than zero and at most one".to_owned())
                }
                _ => Ok(()),
            },
            Rule::PositiveIntList => match value.as_text() {
                Some(text) => {
                    let mut count = 0usize;
                    for token in text.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
                        let trimmed = token.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let parsed = trimmed.parse::<i64>().map_err(|_| {
                            format!("invalid whole number {trimmed:?} in positive integer list")
                        })?;
                        if parsed < 1 {
                            return Err("every value in the list must be at least 1".to_owned());
                        }
                        count += 1;
                    }
                    if count == 0 {
                        Err("the list must contain at least one positive whole number".to_owned())
                    } else {
                        Ok(())
                    }
                }
                None => Err("the value must be a comma-separated list of positive whole numbers".to_owned()),
            },
            Rule::Percentage => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < 0.0 || *v > 100.0 => {
                    Err("the percentage must be a finite number between 0 and 100".to_owned())
                }
                _ => Ok(()),
            },
            Rule::SoundLevel => match value {
                SettingValue::Float(v) if !v.is_finite() => {
                    Err("the level must be a finite number".to_owned())
                }
                SettingValue::Float(v) if *v > 0.0 => {
                    Err("the level must not be above full scale".to_owned())
                }
                SettingValue::Float(v) if *v < -70.0 => {
                    Err("the level must not be below -70.0 dB".to_owned())
                }
                _ => Ok(()),
            },
            Rule::SilenceThresholdDb => match value {
                SettingValue::Float(v) if !v.is_finite() => {
                    Err("the level must be a finite number".to_owned())
                }
                SettingValue::Float(v) if *v > 0.0 => {
                    Err("the level must not be above full scale".to_owned())
                }
                SettingValue::Float(v) if *v < -120.0 => {
                    Err("the level must not be below -120.0 dB".to_owned())
                }
                _ => Ok(()),
            },
            Rule::AudioBitrate => match value {
                SettingValue::Int(v) if !(16..=2304).contains(v) => {
                    Err("bitrate_kbps must be between 16 and 2304 kbps".to_owned())
                }
                _ => Ok(()),
            },
            Rule::LimiterAttackMs => match value {
                SettingValue::Float(v) if !v.is_finite() || *v <= 0.0 || *v > 1000.0 => {
                    Err("limiter attack_ms must be greater than 0 and at most 1000 ms".to_owned())
                }
                _ => Ok(()),
            },
            Rule::LimiterReleaseMs => match value {
                SettingValue::Float(v) if !v.is_finite() || *v <= 0.0 || *v > 5000.0 => {
                    Err("limiter release_ms must be greater than 0 and at most 5000 ms".to_owned())
                }
                _ => Ok(()),
            },
            Rule::LimiterLookaheadMs => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < 0.0 || *v > 250.0 => {
                    Err("limiter lookahead_ms must be between 0 and 250 ms".to_owned())
                }
                _ => Ok(()),
            },
            Rule::HoldTimeMs => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < 0.0 || *v > 5000.0 => {
                    Err("hold time must be between 0 and 5000 ms".to_owned())
                }
                _ => Ok(()),
            },
            Rule::GainDb => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < -32.0 || *v > 32.0 => {
                    Err("stage output gain must be between -32.0 and 32.0 dB".to_owned())
                }
                _ => Ok(()),
            },
            Rule::SignedUnit => match value {
                SettingValue::Float(v) if !v.is_finite() || !(-1.0..=1.0).contains(v) => {
                    Err("value must be finite and between -1.0 and 1.0".to_owned())
                }
                _ => Ok(()),
            },
            Rule::Choice(names) => match value.as_text() {
                Some(text) if names.contains(&text) => Ok(()),
                Some(_) => Err(format!("use one of: {}", names.join(", "))),
                None => Err("the value must be a name".to_owned()),
            },
            Rule::IntChoice(allowed) => match value {
                SettingValue::Int(v) if allowed.iter().any(|choice| i128::from(*choice) == *v) => Ok(()),
                SettingValue::Int(_) => Err(format!(
                    "use one of: {}",
                    allowed
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
                _ => Err("the value must be a whole number".to_owned()),
            },
            Rule::TiffResolution => match value {
                SettingValue::Float(v)
                    if v.is_finite() && *v >= 0.0 && *v <= f64::from(u32::MAX) =>
                {
                    Ok(())
                }
                SettingValue::Float(_) => Err(format!(
                    "the value must be a finite number between 0 and {}",
                    u32::MAX
                )),
                _ => Err("the value must be a number".to_owned()),
            },
            Rule::TiffChannelBits => match value.as_text() {
                Some(text) => validate_tiff_channel_bits(text),
                None => Err("tiff_sequence.channel_bits must be text".to_owned()),
            },
            Rule::TiffChannelSampleFormats => match value.as_text() {
                Some(text) => validate_tiff_channel_sample_formats(text),
                None => Err("tiff_sequence.channel_sample_formats must be text".to_owned()),
            },
            Rule::Accelerator => match value.as_text() {
                Some(name) if matches!(name, "auto" | "cpu" | "gpu" | "npu" | "dsp") => Ok(()),
                Some(name)
                    if ["gpu:", "npu:"].iter().any(|prefix| {
                        name.strip_prefix(prefix).is_some_and(|id| !id.is_empty())
                    }) =>
                {
                    Ok(())
                }
                Some(_) => Err("choose an available accelerator device".to_owned()),
                None => Err("the value must be a name".to_owned()),
            },
            Rule::ComputeDevice => match value.as_text() {
                Some(name) if is_valid_compute_device_id(name) => Ok(()),
                Some(name) => Err(format!(
                    "unknown compute device {name:?}; choose cpu, auto, or a discovered available device id"
                )),
                None => Err("the value must be a name".to_owned()),
            },
            Rule::LayoutScalePreference => match value.as_text() {
                Some(text) => validate_layout_scale_preference(text),
                None => Err(
                    "scale_preference must be \"auto\" or a number between 0.5 and 8.0".to_owned(),
                ),
            },
            Rule::DisplayDpi => match value {
                SettingValue::Float(v) if !v.is_finite() || *v < 48.0 || *v > 384.0 => {
                    Err("display_dpi must be a finite number between 48 and 384".to_owned())
                }
                _ => Ok(()),
            },
            Rule::PixelExtent { min, max } => match value {
                SettingValue::Int(v) if *v < i128::from(*min) || *v > i128::from(*max) => {
                    Err(format!("the pixel count must be between {min} and {max}"))
                }
                _ => Ok(()),
            },
            Rule::Text => Ok(()),
            Rule::OutputFolder => match value.as_text() {
                Some(path) if path.contains('\0') => {
                    Err("the folder path must not contain NUL bytes".to_owned())
                }
                Some(path)
                    if std::path::Path::new(path)
                        .components()
                        .any(|c| matches!(c, std::path::Component::ParentDir))
                        || path.split(['/', '\\']).any(|seg| seg == "..") =>
                {
                    Err("the folder path must not contain '..' parent-directory traversal".to_owned())
                }
                Some(_) => Ok(()),
                None => Err("the value must be a path".to_owned()),
            },
            Rule::WhipAudioTracks => match value.as_text() {
                Some(text) => parse_whip_audio_tracks(text).map(|_| ()),
                None => Err("stream.whip_audio_tracks must be text".to_owned()),
            },
            Rule::EqBandsJson => match value.as_text() {
                Some(text) => validate_eq_bands_json(text),
                None => Err("audio.eq_bands_json must be JSON text".to_owned()),
            },
            Rule::SourceFiltersJson => match value.as_text() {
                Some(text) => validate_source_filters_json(text),
                None => Err("audio.source_filters_json must be JSON text".to_owned()),
            },
            Rule::VoiceLoudnessChannelPositions => match value.as_text() {
                Some(text) => validate_voice_loudness_channel_positions(text),
                None => Err("audio.voice_loudness_channel_positions must be JSON text".to_owned()),
            },
            Rule::SourceBalanceSyncJson => match value.as_text() {
                Some(text) => validate_source_balance_sync_json(text),
                None => Err("audio.source_balance_sync_json must be JSON text".to_owned()),
            },
            Rule::RenderDelaySourcesJson => match value.as_text() {
                Some(text) => crate::render_delay_filter::validate_sources_json(text),
                None => Err("render_delay.sources must be JSON text".to_owned()),
            },
            Rule::ScrollSourcesJson => match value.as_text() {
                Some(text) => crate::source_scroll_filter::validate_sources_json(text),
                None => Err("source_scroll.sources must be JSON text".to_owned()),
            },
            Rule::ScrollBoundsJson => match value.as_text() {
                Some(text) => crate::source_scroll_filter::ScrollBounds::validate_json_text(text),
                None => Err("source_scroll.bounds must be JSON text".to_owned()),
            },
            Rule::CineonSourcesJson => match value.as_text() {
                Some(text) => validate_cineon_sources_json(text),
                None => Err("cineon_sequence_export.sources must be JSON text".to_owned()),
            },
            Rule::SgiSourcesJson => match value.as_text() {
                Some(text) => validate_sgi_sources_json(text),
                None => Err("sgi_rgb_sequence.sources must be JSON text".to_owned()),
            },
            Rule::MetadataSourcesJson => match value.as_text() {
                Some(text) => crate::actor_director_search_core::validate_sources_json(text).map(|_| ()),
                None => Err("library.credits.sources_json must be JSON text".to_owned()),
            },
            Rule::SgiNamePattern => match value.as_text() {
                Some(text) => validate_sgi_name_pattern(text),
                None => Err("sgi_rgb_sequence.name_pattern must be text".to_owned()),
            },
            Rule::PlainFileName => match value.as_text() {
                Some(text) => validate_plain_file_name(text),
                None => Err("the file name must be text".to_owned()),
            },
            Rule::PreviewIndexName => match value.as_text() {
                Some(text) => validate_preview_index_name(text),
                None => Err("the index file name must be text".to_owned()),
            },
            Rule::AudioTrackLanguages => match value.as_text() {
                Some(text) => parse_audio_track_languages(text).map(|_| ()),
                None => Err("output.audio_track_languages must be text".to_owned()),
            },
            Rule::RationalFrameRate => match value.as_text() {
                Some(text) => validate_rational_frame_rate(text),
                None => Err("frame rate must be a rational or decimal string".to_owned()),
            },
        }
    }
}

fn validate_tiff_channel_bits(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err("tiff_sequence.channel_bits contains an empty entry".to_owned());
        }
        let bits = token.parse::<u16>().map_err(|_| {
            format!("tiff_sequence.channel_bits entry {token:?} must be an integer from 1 to 64")
        })?;
        if !(1..=64).contains(&bits) {
            return Err(format!(
                "tiff_sequence.channel_bits entry {bits} must be between 1 and 64"
            ));
        }
    }
    Ok(())
}

fn validate_tiff_channel_sample_formats(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    for part in trimmed.split(',') {
        let token = part.trim();
        if !matches!(token, "unsigned" | "signed" | "float") {
            return Err(format!(
                "tiff_sequence.channel_sample_formats entry {token:?} must be one of: unsigned, signed, float"
            ));
        }
    }
    Ok(())
}

fn validate_cineon_sources_json(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("cineon_sequence_export.sources must be valid JSON: {e}"))?;
    match parsed {
        Value::Object(map) => {
            for (reel, path) in map {
                if reel.trim().is_empty() {
                    return Err("cineon_sequence_export.sources contains an empty reel name".into());
                }
                if path.as_str().map(str::trim).unwrap_or("").is_empty() {
                    return Err(format!(
                        "cineon_sequence_export.sources reel '{reel}' must name a non-empty path"
                    ));
                }
            }
            Ok(())
        }
        Value::Array(rows) => {
            for (index, row) in rows.iter().enumerate() {
                let obj = row.as_object().ok_or_else(|| {
                    format!("cineon_sequence_export.sources[{index}] must be an object with reel and path")
                })?;
                if obj.get("reel").and_then(Value::as_str).map(str::trim).unwrap_or("").is_empty() {
                    return Err(format!(
                        "cineon_sequence_export.sources[{index}] must carry a non-empty reel"
                    ));
                }
                if obj.get("path").and_then(Value::as_str).map(str::trim).unwrap_or("").is_empty() {
                    return Err(format!(
                        "cineon_sequence_export.sources[{index}] must carry a non-empty path"
                    ));
                }
            }
            Ok(())
        }
        _ => Err(
            "cineon_sequence_export.sources must be a JSON object mapping reel names to paths or an array of {reel, path}"
                .into(),
        ),
    }
}

fn validate_sgi_sources_json(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("sgi_rgb_sequence.sources must be valid JSON: {e}"))?;
    match parsed {
        Value::Object(map) => {
            for (reel, path) in map {
                if reel.trim().is_empty() {
                    return Err("sgi_rgb_sequence.sources contains an empty reel name".into());
                }
                if path.as_str().map(str::trim).unwrap_or("").is_empty() {
                    return Err(format!(
                        "sgi_rgb_sequence.sources reel '{reel}' must name a non-empty path"
                    ));
                }
            }
            Ok(())
        }
        _ => Err(
            "sgi_rgb_sequence.sources must be a JSON object mapping reel names to paths".into(),
        ),
    }
}

fn validate_sgi_name_pattern(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("sgi_rgb_sequence.name_pattern must not be empty".into());
    }
    if raw.contains('/') || raw.contains('\\') || raw.contains('\0') {
        return Err(
            "sgi_rgb_sequence.name_pattern must stay inside output_dir without path separators"
                .into(),
        );
    }
    if trimmed == "." || trimmed == ".." {
        return Err(
            "sgi_rgb_sequence.name_pattern must not reference the current or parent directory"
                .into(),
        );
    }
    if raw.len() >= 2 && raw.as_bytes()[0].is_ascii_alphabetic() && raw.as_bytes()[1] == b':' {
        return Err("sgi_rgb_sequence.name_pattern must not carry a drive prefix".into());
    }
    Ok(())
}

/// Validates a single-component plain file name staying strictly inside an
/// output directory (no path separators, traversal, drive prefixes, or NUL).
pub fn validate_plain_file_name(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("the file name must not be empty".into());
    }
    if raw.contains('\0') {
        return Err("the file name must not contain NUL bytes".into());
    }
    if raw.contains('/') || raw.contains('\\') {
        return Err("the file name must not contain path separators".into());
    }
    if trimmed == "." || trimmed == ".." {
        return Err("the file name must not reference the current or parent directory".into());
    }
    if trimmed.contains(':') {
        return Err("the file name must not contain a drive prefix or colon".into());
    }
    let mut components = std::path::Path::new(trimmed).components();
    if !matches!(components.next(), Some(std::path::Component::Normal(_)))
        || components.next().is_some()
    {
        return Err("the file name must be a single plain file name".into());
    }
    Ok(())
}

/// Validates a playback preview index file name (`index_name` or
/// `sheet_index_name`): must be a single plain file name and must not collide
/// with reserved control/staging files or generated preview image names.
pub fn validate_preview_index_name(raw: &str) -> Result<(), String> {
    validate_plain_file_name(raw)?;
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == "generation.state" || lower == "cancel.request" {
        return Err(format!(
            "the index file name '{trimmed}' conflicts with a reserved control file"
        ));
    }
    if lower.starts_with(".preview-") {
        return Err(format!(
            "the index file name '{trimmed}' conflicts with a reserved staging file prefix"
        ));
    }
    if let Some((stem, ext)) = lower.rsplit_once('.') {
        if matches!(ext, "png" | "jpg" | "jpeg" | "webp") {
            let digits = stem
                .strip_prefix("chapter_")
                .or_else(|| stem.strip_prefix("preview_"));
            if digits.is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())) {
                return Err(format!(
                    "the index file name '{trimmed}' conflicts with generated preview image names"
                ));
            }
        }
    }
    Ok(())
}

fn validate_rational_frame_rate(raw: &str) -> Result<(), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("frame rate must not be empty".to_owned());
    }
    if let Some((n_str, d_str)) = trimmed.split_once('/') {
        let num = n_str
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid rational frame rate {raw:?}"))?;
        let den = d_str
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid rational frame rate {raw:?}"))?;
        if num == 0 || den == 0 {
            return Err(format!(
                "frame rate numerator and denominator must be greater than zero (got {raw:?})"
            ));
        }
        return Ok(());
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| format!("invalid frame rate {raw:?}"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!(
            "frame rate must be a finite number greater than zero (got {raw:?})"
        ));
    }
    Ok(())
}

/// The largest value a setting may hold, when the world imposes one.
#[derive(Clone, Debug, PartialEq)]
pub enum UpperBound {
    /// Nothing limits the value from above.
    Unbounded,
    /// The largest value the transport itself allows.
    ProtocolMaximum {
        /// The value.
        value: SettingValue,
        /// What imposes it.
        protocol: &'static str,
    },
    /// The largest value the quantity itself allows.
    PhysicalMaximum {
        /// The value.
        value: SettingValue,
        /// What imposes it.
        quantity: &'static str,
    },
    /// A ceiling the program invented. The inventory must hold none.
    Artificial {
        /// The value.
        value: SettingValue,
    },
}

// ---------------------------------------------------------------------------
// The descriptors
// ---------------------------------------------------------------------------

/// What the registry knows about one setting.
#[derive(Clone, Debug)]
pub struct SettingDescriptor {
    /// The name the setting is stored and read under.
    pub key: &'static str,
    /// The name the program shows for the setting.
    pub label: &'static str,
    /// The kind of value the setting holds.
    pub kind: ValueType,
    /// What the setting's number counts.
    pub unit: Unit,
    /// The value the setting starts from.
    pub default: SettingValue,
    /// The rule a value has to satisfy.
    pub rule: Rule,
    /// The modes that show the setting.
    pub visible_modes: &'static [Mode],
    /// How many readers read the setting. A setting no reader reads is a
    /// dead key.
    pub reader_count: u32,
    /// The largest value the setting may hold.
    pub upper_bound: UpperBound,
}

/// One setting as the program shows it.
#[derive(Clone, Debug)]
pub struct SettingView {
    /// The name the setting is stored and read under.
    pub key: &'static str,
    /// The name the program shows for the setting.
    pub label: &'static str,
    /// The kind of value the setting holds.
    pub kind: ValueType,
    /// What the setting's number counts.
    pub unit: Unit,
    /// The value the setting starts from.
    pub default: SettingValue,
    /// The value the setting holds now.
    pub value: SettingValue,
    /// Where the value came from.
    pub origin: Origin,
    /// The modes that show the setting.
    pub visible_modes: &'static [Mode],
    /// Whether the running mode shows the setting.
    pub visible: bool,
    /// How many readers read the setting.
    pub reader_count: u32,
    /// Optional container- or context-specific note explaining when a
    /// setting's effective default or runtime behavior depends on another
    /// active setting (for example FLV single-track audio compatibility).
    pub notice: Option<&'static str>,
}

/// One thing the audit found.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditFinding {
    /// The setting the finding is about.
    pub key: String,
    /// What is wrong.
    pub reason: String,
}

// ---------------------------------------------------------------------------
// The errors
// ---------------------------------------------------------------------------

/// Why the registry refused a request.
#[derive(Clone, Debug, PartialEq)]
pub enum RegistryError {
    /// The key is not in the inventory.
    UnknownKey {
        /// The key that was asked for.
        key: String,
    },
    /// The value is not the kind the setting holds.
    TypeMismatch {
        /// The key that was asked for.
        key: String,
        /// The kind the setting holds.
        expected: ValueType,
        /// The kind that was offered.
        found: ValueType,
    },
    /// The value breaks the rule the setting carries.
    Refused {
        /// The key that was asked for.
        key: String,
        /// Why the value was refused.
        reason: String,
    },
    /// The setting belongs to the other mode.
    WrongMode {
        /// The key that was asked for.
        key: String,
        /// The mode that owns the setting.
        mode: Mode,
    },
    /// The assistant is switched off, so it may propose nothing.
    AssistantOff {
        /// The key the proposal was for.
        key: String,
    },
    /// There is no staged proposal for the key.
    NoProposal {
        /// The key that was asked for.
        key: String,
    },
    /// The document is not a settings document.
    Malformed {
        /// Why the document cannot be read.
        reason: String,
    },
    /// The file could not be read or written.
    Io {
        /// Why the file could not be used.
        reason: String,
    },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegistryError::UnknownKey { key } => {
                write!(f, "there is no setting named {key:?}")
            }
            RegistryError::TypeMismatch {
                key,
                expected,
                found,
            } => write!(
                f,
                "the setting {key:?} holds a {}, not a {}",
                found.label(),
                expected.label()
            ),
            RegistryError::Refused { key, reason } => {
                write!(f, "the setting {key:?} was refused: {reason}")
            }
            RegistryError::WrongMode { key, mode } => write!(
                f,
                "the setting {key:?} belongs to the {} mode",
                mode.label()
            ),
            RegistryError::AssistantOff { key } => write!(
                f,
                "the assistant is switched off, so it may propose nothing for {key:?}"
            ),
            RegistryError::NoProposal { key } => {
                write!(f, "there is no staged proposal for {key:?}")
            }
            RegistryError::Malformed { reason } => {
                write!(f, "the settings document cannot be read: {reason}")
            }
            RegistryError::Io { reason } => {
                write!(f, "the settings file cannot be used: {reason}")
            }
        }
    }
}

impl std::error::Error for RegistryError {}

// ---------------------------------------------------------------------------
// The names
// ---------------------------------------------------------------------------

/// The key the running mode is stored under.
pub const MODE_KEY: &str = "capture.mode";

/// Defaults for durable boundaries during fragmented and hybrid capture.
pub const CAPTURE_FRAGMENT_FRAMES: i64 = 6;
pub const CAPTURE_FRAGMENT_BYTES: i64 = 256 * 1024;

/// The key the assistant switch is stored under.
pub const ASSISTANT_KEY: &str = "cap.ai";

/// The name the earlier builds saved for the Standard mode.
const LEGACY_STANDARD_MODE: &str = "basic";

/// The name the earlier builds saved for the professional mode.
const LEGACY_PROFESSIONAL_MODE: &str = "advanced";

/// The names the earlier builds saved, and the names they read as now.
const LEGACY_KEY_ALIASES: &[(&str, &str)] = &[
    ("cap.adv.fps", "cap.pro.fps"),
    ("cap.adv.record", "cap.pro.record"),
    ("cap.adv.endpoint", "cap.pro.endpoint"),
    ("cap.adv.encoder", "cap.pro.encoder"),
    ("cap.adv.video_kbps", "cap.pro.video_kbps"),
    ("cap.adv.audio_kbps", "cap.pro.audio_kbps"),
    ("cap.adv.output_height", "cap.pro.output_height"),
    ("cap.adv.camera_fx", "cap.pro.camera_effects"),
    ("cap.adv.mic_fx", "cap.pro.mic_effects"),
    ("cap.adv.sdi_device", "cap.pro.sdi_device"),
    ("cap.adv.sdi_key_device", "cap.pro.sdi_key_device"),
    ("cap.adv.sdi_input_format", "cap.pro.sdi_input_format"),
    ("cap.adv.sdi_timecode", "cap.pro.sdi_timecode"),
    ("cap.adv.sdi_timecode_source", "cap.pro.sdi_timecode_source"),
    ("cap.adv.sdi_timecode_drop_frame", "cap.pro.sdi_timecode_drop_frame"),
    ("cap.adv.sdi_key_fill", "cap.pro.sdi_key_fill"),
    ("cap.adv.sdi_key_fill_mode", "cap.pro.sdi_key_fill_mode"),
    ("cap.adv.sdi_audio_channels", "cap.pro.sdi_audio_channels"),
    ("cap.adv.sdi_fixture_path", "cap.pro.sdi_fixture_path"),
    ("cap.adv.sdi_key_fixture_path", "cap.pro.sdi_key_fixture_path"),
    ("cap.adv.sdi_workers", "cap.pro.sdi_workers"),
    ("cap.adv.sdi_yolo", "cap.pro.sdi_yolo"),
    ("cap.adv.sdi_key_fill_max_skew_ms", "cap.pro.sdi_key_fill_max_skew_ms"),
    ("cap.adv.sdi_key_fill_sync_policy", "cap.pro.sdi_key_fill_sync_policy"),
    ("cap.basic.suppress_hotkeys", "hotkeys.suppress_from_source"),
    ("adv.play_up", "hotkeys.menu_up_presses"),
    ("adv.capture_scene", "cap.pro.scene"),
    ("adv.capture_layers", "cap.pro.layers"),
    ("adv.capture_stream", "cap.pro.stream"),
    ("adv.capture_card", "cap.pro.card"),
    ("adv.capture_encoder_tune", "cap.pro.encoder_tune"),
    ("adv.capture_auto_record", "cap.pro.auto_record"),
];

/// The name a saved key reads as now.
fn canonical_key(key: &str) -> &str {
    LEGACY_KEY_ALIASES
        .iter()
        .find(|(old, _)| *old == key)
        .map(|(_, new)| *new)
        .unwrap_or(key)
}

// ---------------------------------------------------------------------------
// The inventory
// ---------------------------------------------------------------------------

/// Build one descriptor. The bound a rule implies is filled in here, so the
/// inventory never carries a bound it did not derive from the rule.
fn descriptor(
    key: &'static str,
    label: &'static str,
    kind: ValueType,
    unit: Unit,
    default: SettingValue,
    rule: Rule,
    visible_modes: &'static [Mode],
    reader_count: u32,
) -> SettingDescriptor {
    SettingDescriptor {
        key,
        label,
        kind,
        unit,
        default,
        rule,
        visible_modes,
        reader_count,
        upper_bound: bound_for(&rule),
    }
}

/// All audio and container format choices accepted for `audio.format` and
/// `audio.stem_format`.
const AUDIO_FORMAT_CHOICES: &[&str] = &[
    "auto", "wav", "wave", "flac", "alac", "m4a", "m4b", "mp3", "mp2", "aac", "ac3", "aif",
    "aiff", "aifc", "ogg", "oga", "opus", "mp4", "m4v", "mkv", "mka", "mov",
];

/// The capture methods a game capture target accepts. `auto` lets the engine
/// pick from what the desktop and the target allow.
const GAME_CAPTURE_METHODS: &[&str] = &["auto", "graphics", "hook", "window"];

/// The voice presets the live voice chain offers.
pub const VOICE_PRESET_CHOICES: &[&str] = &["off", "podcast", "streaming", "broadcast"];

/// The analysis qualities the live voice chain offers.
pub const VOICE_QUALITY_CHOICES: &[&str] = &["low_latency", "balanced", "high_quality"];

/// The bound a rule implies.
fn bound_for(rule: &Rule) -> UpperBound {
    match rule {
        Rule::Port => UpperBound::ProtocolMaximum {
            value: SettingValue::Int(65535),
            protocol: "the transport's port range",
        },
        Rule::Fraction | Rule::PositiveFraction => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(1.0),
            quantity: "the whole picture",
        },
        Rule::Percentage => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(100.0),
            quantity: "one hundred percent",
        },
        Rule::PositiveU32 | Rule::NonNegativeU32 => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(u32::MAX)),
            quantity: "a 32-bit unsigned count",
        },
        Rule::NonNegativeU64 => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(u64::MAX)),
            quantity: "a 64-bit unsigned count",
        },
        Rule::BoundedInt { max: i64::MAX, .. } => UpperBound::Unbounded,
        Rule::BoundedInt { min, max } => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(*max)),
            quantity: match *min {
                0 => "the value the host carries",
                _ => "the range the renderer carries",
            },
        },
        Rule::BoundedFloat { max, .. } => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(*max),
            quantity: "the codec quantizer range",
        },
        Rule::MonitorIndex => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(
                crate::projector_limits::live_display_count().saturating_sub(1) as i64,
            )),
            quantity: "the displays the host reports",
        },
        Rule::LayoutScalePreference => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(8.0),
            quantity: "the display-scale contract layout scale range",
        },
        Rule::DisplayDpi => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(384.0),
            quantity: "the display-scale contract DPI range",
        },
        Rule::PixelExtent { max, .. } => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(*max)),
            quantity: "the supported physical window and display coordinate extent",
        },
        Rule::AudioBitrate => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(2304),
            quantity: "8-channel compressed audio stream bitrate",
        },
        Rule::LimiterAttackMs => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(1000.0),
            quantity: "one-second peak limiter attack window",
        },
        Rule::LimiterReleaseMs => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(5000.0),
            quantity: "five-second peak limiter release window",
        },
        Rule::LimiterLookaheadMs => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(250.0),
            quantity: "quarter-second peak limiter look-ahead buffer",
        },
        Rule::HoldTimeMs => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(5000.0),
            quantity: "five-second dynamics hold window",
        },
        Rule::GainDb => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(32.0),
            quantity: "32 dB stage output gain range",
        },
        Rule::Mpeg1Layer3Bitrate => UpperBound::PhysicalMaximum {
            value: SettingValue::Int(320),
            quantity: "the MPEG-1 Layer III bitrate table maximum",
        },
        Rule::TiffResolution => UpperBound::PhysicalMaximum {
            value: SettingValue::Float(f64::from(u32::MAX)),
            quantity: "TIFF 32-bit RATIONAL numerator",
        },
        _ => UpperBound::Unbounded,
    }
}

/// The settings the program reads, with the values they start from.
///
/// The defaults are the ones the product shipped with; a mode preset, a
/// profile or an override may hold a different value, and the built-in
/// default stays the value every layer above it falls back to.

/// Static, zero-allocation description of a built-in setting's default value.
#[derive(Clone, Copy)]
enum DefaultSpec {
    Bool(bool),
    Int(i128),
    Float(f64),
    Text(&'static str),
}

impl DefaultSpec {
    fn into_value(self) -> SettingValue {
        match self {
            DefaultSpec::Bool(v) => SettingValue::Bool(v),
            DefaultSpec::Int(v) => SettingValue::Int(v),
            DefaultSpec::Float(v) => SettingValue::Float(v),
            DefaultSpec::Text(v) => SettingValue::Text(v.to_owned()),
        }
    }
}

/// Static descriptor row stored in read-only data so registry construction
/// keeps O(1) stack usage regardless of how many settings exist.
#[derive(Clone, Copy)]
struct DescriptorSpec {
    key: &'static str,
    label: &'static str,
    kind: ValueType,
    unit: Unit,
    default: DefaultSpec,
    rule: Rule,
    visible_modes: &'static [Mode],
    reader_count: u32,
}

impl DescriptorSpec {
    const fn new(
        key: &'static str,
        label: &'static str,
        kind: ValueType,
        unit: Unit,
        default: DefaultSpec,
        rule: Rule,
        visible_modes: &'static [Mode],
        reader_count: u32,
    ) -> Self {
        Self {
            key,
            label,
            kind,
            unit,
            default,
            rule,
            visible_modes,
            reader_count,
        }
    }

    fn into_descriptor(self) -> SettingDescriptor {
        descriptor(
            self.key,
            self.label,
            self.kind,
            self.unit,
            self.default.into_value(),
            self.rule,
            self.visible_modes,
            self.reader_count,
        )
    }
}

fn default_render_workers_count() -> i128 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as i128)
}

#[inline(never)]
fn extend_specs(entries: &mut Vec<SettingDescriptor>, specs: &'static [DescriptorSpec]) {
    entries.reserve(specs.len());
    for &spec in specs {
        entries.push(spec.into_descriptor());
    }
}

#[inline(never)]
fn extend_typed_specs(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, ValueType, Unit, DefaultSpec, Rule)],
    reader_count: u32,
) {
    entries.reserve(rows.len());
    for &(key, label, value_type, unit, default, rule) in rows {
        entries.push(descriptor(
            key,
            label,
            value_type,
            unit,
            default.into_value(),
            rule,
            BOTH_MODES,
            reader_count,
        ));
    }
}

#[inline(never)]
fn extend_studio_choices(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, &'static str, &'static [&'static str])],
) {
    entries.reserve(rows.len());
    for &(key, label, default_val, choices) in rows {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::Choice,
            SettingValue::Text(default_val.to_owned()),
            Rule::Choice(choices),
            BOTH_MODES,
            2,
        ));
    }
}

#[inline(never)]
fn extend_studio_bools(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, bool)],
) {
    entries.reserve(rows.len());
    for &(key, label, default_val) in rows {
        entries.push(descriptor(
            key,
            label,
            ValueType::Bool,
            Unit::None,
            SettingValue::Bool(default_val),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ));
    }
}

#[inline(never)]
fn extend_studio_ints(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, i64, Unit, Rule)],
) {
    entries.reserve(rows.len());
    for &(key, label, value, unit, rule) in rows {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(i128::from(value)),
            rule,
            BOTH_MODES,
            2,
        ));
    }
}

#[inline(never)]
fn extend_studio_floats(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, f64, Unit, Rule)],
) {
    entries.reserve(rows.len());
    for &(key, label, value, unit, rule) in rows {
        entries.push(descriptor(
            key,
            label,
            ValueType::Float,
            unit,
            SettingValue::Float(value),
            rule,
            BOTH_MODES,
            2,
        ));
    }
}

#[inline(never)]
fn extend_studio_texts(
    entries: &mut Vec<SettingDescriptor>,
    rows: &'static [(&'static str, &'static str, &'static str)],
) {
    entries.reserve(rows.len());
    for &(key, label, default_val) in rows {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            if key == "video.transition_color" { Unit::None } else { Unit::Folder },
            SettingValue::Text(default_val.to_owned()),
            Rule::Text,
            BOTH_MODES,
            2,
        ));
    }
}

static BUILT_IN_SPECS: &[DescriptorSpec] = &[
        DescriptorSpec::new(
            "accelerator",
            "Picture accelerator",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Accelerator,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "accelerator_tile",
            "Picture tile size",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(256),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "accelerator_halo",
            "Picture tile halo",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(16),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "accelerator_budget_ms",
            "Picture frame budget",
            ValueType::Float,
            Unit::None,
            DefaultSpec::Float(16.667),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "denoise_grain.mode",
            "Grain handling",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("off"),
            Rule::Choice(&["off", "remove", "preserve", "synthesize"]),
            BOTH_MODES,
            2,
        ),
        // Moved-media recovery: where a moved source is looked for, and how
        // hard a candidate is checked before it is offered as a relink.
        DescriptorSpec::new(
            "media_recovery.folders",
            "Recovery search folders",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "media_recovery.search_depth",
            "Recovery search depth",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(4),
            Rule::PositiveU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "media_recovery.verify_digest",
            "Recovery digest verification",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "media_recovery.max_matches",
            "Recovery match limit",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(16),
            Rule::PositiveU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "media_recovery.workers",
            "Recovery scan workers",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            2,
        ),
        // The A-B repeat loops of the player.
        DescriptorSpec::new(
            "playback_loops.default_repeats",
            "Loop repeat budget",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(0),
            Rule::NonNegativeU64,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "playback_loops.mark_snap_ms",
            "Loop mark grid",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(0),
            Rule::NonNegativeU64,
            BOTH_MODES,
            2,
        ),
        // The registry itself.
        DescriptorSpec::new(
            MODE_KEY,
            "Capture mode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("standard"),
            Rule::Choice(&["standard", "professional"]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            ASSISTANT_KEY,
            "Assistant suggestions",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        // The basic capture: what plays, recorded hands free.
        DescriptorSpec::new(
            "cap.basic.auto_start",
            "Start recording on its own",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.auto_stop",
            "Stop when the source stops",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.auto_crop",
            "Crop to the recorded picture",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.inpaint_overlays",
            "Repair covered picture areas",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.keep_screen_awake",
            "Keep the screen awake",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.focus",
            "Source to record",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&["auto", "primary"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.fps",
            "Recording rate",
            ValueType::Int,
            Unit::FramesPerSecond,
            DefaultSpec::Int(30),
            Rule::Positive,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.basic.motion_threshold",
            "Motion sensitivity",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(12),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.black_level",
            "Dark level",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(25),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.min_area_fraction",
            "Smallest change to record",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.1),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.silence_seconds",
            "Silence before the clip ends",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int(10),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.max_minutes",
            "Longest recording",
            ValueType::Int,
            Unit::Minutes,
            DefaultSpec::Int(0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.basic.upscale",
            "Picture size",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("none"),
            Rule::Choice(&["none", "1080", "1440", "2160"]),
            BOTH_MODES,
            2,
        ),
        // The professional capture: a composed scene, encoded to a file.
        DescriptorSpec::new(
            "cap.pro.fps",
            "Recording rate",
            ValueType::Int,
            Unit::FramesPerSecond,
            DefaultSpec::Int(30),
            Rule::Positive,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.pro.record",
            "Record the composed scene",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.endpoint",
            "Scene output address",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.encoder",
            "Encoder",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&["auto", "software", "hardware"]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.pro.video_kbps",
            "Video rate",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(8000),
            Rule::Positive,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.pro.audio_kbps",
            "Sound rate",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(192),
            Rule::Positive,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.pro.output_height",
            "Output height",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(1080),
            Rule::PictureSize,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "cap.pro.upscale_height",
            "Scale the picture to",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::PictureSizeOrKeep,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.camera_effects",
            "Camera picture effects",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.mic_effects",
            "Sound effects",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_device",
            "Capture device",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_device",
            "SDI key channel device",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_input_format",
            "SDI input format",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("auto"),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_timecode",
            "Write a timecode",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_timecode_source",
            "SDI timecode carrier",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("auto"),
            Rule::Choice(disc_library::sdi_config::SdiTimecodeSource::KEYS),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_timecode_drop_frame",
            "SDI timecode drop-frame mode",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("auto"),
            Rule::Choice(disc_library::sdi_config::SdiDropFrameMode::KEYS),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_fill",
            "Fill the key channel",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_fill_mode",
            "SDI key/fill compositing mode",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("external_key_fill"),
            Rule::Choice(disc_library::sdi_config::SdiKeyFillMode::KEYS),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_audio_channels",
            "SDI embedded audio channels",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("1+2"),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_fixture_path",
            "SDI recorded fixture path",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_fixture_path",
            "SDI recorded key fixture path",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_workers",
            "SDI parallel worker threads",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_yolo",
            "Lift software worker and resource caps for SDI processing",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_fill_max_skew_ms",
            "SDI key/fill max timestamp skew",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.sdi_key_fill_sync_policy",
            "SDI key/fill timestamp sync policy",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("align"),
            Rule::Choice(disc_library::sdi_config::SdiKeyFillSyncPolicy::KEYS),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.scene",
            "Scene",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.layers",
            "Layers",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.stream",
            "Stream",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.card",
            "Card",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.encoder_tune",
            "Encoder tune",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.pro.auto_record",
            "Start recording on its own",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        // The universal auto capture: the shared automation both modes run.
        // These keys are visible in both modes on purpose, because the
        // automation they drive is the same automation in both modes.
        DescriptorSpec::new(
            "cap.universal_auto.auto_start",
            "Start the capture on its own",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.auto_stop",
            "Stop the capture when the playback ends",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.auto_crop",
            "Crop the black bars automatically",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.auto_upscale",
            "Upscale the picture automatically",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.black_luma",
            "Luma level a black bar pixel sits under",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(25),
            Rule::BoundedInt { min: 0, max: 255 },
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.min_area_fraction",
            "Smallest picture the crop may keep",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.1),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.resource_profile",
            "Resource profile the capture runs under",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("standard"),
            Rule::Choice(&["standard", "performance", "yolo"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.workers",
            "Worker threads for capture preparation (0 = automatic topology default)",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.queue_depth",
            "In-flight frame queue depth (0 = automatic profile default)",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.lookahead",
            "Lookahead analysis frames (-1 = automatic profile default)",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(-1),
            Rule::AnyInt,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.content_start_streak",
            "Consecutive content frames required before auto start",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(4),
            Rule::PositiveU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.content_end_streak",
            "Consecutive empty or silent frames required before auto stop",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(45),
            Rule::PositiveU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.stop_after_seconds",
            "Automatic recording duration limit in seconds (0 = disabled)",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.duration_seconds",
            "Maximum capture duration in seconds (0 = unbounded)",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.motion_threshold",
            "Mean frame change threshold for motion activity detection",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.02),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.silence_threshold_db",
            "Audio RMS floor below which sound counts as silence",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-50.0),
            Rule::SilenceThresholdDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.codec",
            "Video codec for universal auto capture output",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("h264"),
            Rule::Choice(&["h264", "hevc", "av1"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.container",
            "Output container format for universal auto capture",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("mp4"),
            Rule::Choice(&["mp4", "mkv", "mov"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.rate_control",
            "Video encoder rate control mode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("cbr"),
            Rule::Choice(&["cbr", "vbr", "crf", "cqp", "lossless"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.keyframe_interval_seconds",
            "Keyframe interval in seconds",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int(2),
            Rule::PositiveU32,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.audio_bitrate_kbps",
            "Audio track encoding bitrate in kbps",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(192),
            Rule::AudioBitrate,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "cap.universal_auto.accelerators",
            "Hardware compute and media accelerator policy",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&["auto", "cpu", "gpu", "npu", "media"]),
            BOTH_MODES,
            2,
        ),
        // The encode: how the finished file is written.
        DescriptorSpec::new(
            "enc.target_height",
            "Output height",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(1080),
            Rule::PictureSizeOrKeep,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "enc.hardware",
            "Use the hardware encoder",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "enc.force_software",
            "Use the software encoder",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.device",
            "Compute device",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("cpu"),
            Rule::ComputeDevice,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "enc.detail",
            "Detail pass",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.auto_start",
            "Start when a disc is inserted",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.sequential",
            "Process discs one after another",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.rate_control",
            "Video rate control mode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("vbr"),
            Rule::Choice(&["vbr", "vbr_1pass", "vbr_2pass", "cbr", "cqp", "crf"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.bitrate_kbps",
            "Custom video bitrate (0 = auto)",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.qp",
            "Constant quantizer QP (CQP mode)",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(18),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.qp_min",
            "Minimum quantizer QP (VBR/CBR)",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(10),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "enc.qp_max",
            "Maximum quantizer QP (VBR/CBR)",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(46),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        // The sound: the level, the ceiling and the limiter around it.
        DescriptorSpec::new(
            "audio.bitrate_kbps",
            "Sound rate",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(192),
            Rule::AudioBitrate,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.target_lufs",
            "Sound level",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-23.0),
            Rule::SoundLevel,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.ceiling_db",
            "Peak level",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-1.0),
            Rule::SoundLevel,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.attack_ms",
            "Peak attack",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(1.0),
            Rule::LimiterAttackMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.release_ms",
            "Peak release",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(60.0),
            Rule::LimiterReleaseMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.lookahead_ms",
            "Peak look-ahead",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(5.0),
            Rule::LimiterLookaheadMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.format",
            "Output format (auto follows output extension)",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(AUDIO_FORMAT_CHOICES),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "audio.stem_format",
            "Stem format",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(AUDIO_FORMAT_CHOICES),
            BOTH_MODES,
            2,
        ),
        // The voice: the suppressor, the de-esser and the loudness ride.
        DescriptorSpec::new(
            "audio.voice_preset",
            "Voice preset",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("off"),
            Rule::Choice(VOICE_PRESET_CHOICES),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_suppression_enabled",
            "Voice noise suppression",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_suppression_strength",
            "Voice noise suppression strength",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.6),
            Rule::Fraction,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_suppression_adaptation",
            "Voice noise floor adaptation",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.5),
            Rule::Fraction,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_suppression_quality",
            "Voice suppression quality",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("balanced"),
            Rule::Choice(VOICE_QUALITY_CHOICES),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_enabled",
            "Voice de-esser",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_split_hz",
            "Voice de-esser split frequency",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(5000.0),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_amount_db",
            "Voice de-esser amount",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(6.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_loudness_enabled",
            "Voice loudness ride",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_target_lufs",
            "Voice loudness target",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-16.0),
            Rule::SoundLevel,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_ceiling_dbtp",
            "Voice true-peak ceiling",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-1.0),
            Rule::SoundLevel,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_limiter_release_ms",
            "Voice limiter release",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(120.0),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_limiter_lookahead_ms",
            "Voice limiter look-ahead",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(5.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_suppression_speech_presence",
            "Speech protection",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_threshold_db",
            "Sibilance threshold",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-30.0),
            Rule::SoundLevel,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_max_reduction_db",
            "Maximum sibilance reduction",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(12.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_quality",
            "Crossover Q (zero for automatic)",
            ValueType::Float,
            Unit::None,
            DefaultSpec::Float(0.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_attack_ms",
            "De-esser attack",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(5.0),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_release_ms",
            "De-esser release",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(60.0),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_de_esser_mix",
            "De-esser mix",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(1.0),
            Rule::Fraction,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_ride_ms",
            "Loudness ride time",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(1500.0),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_max_boost_db",
            "Maximum ride boost",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(15.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_max_cut_db",
            "Maximum ride cut",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(15.0),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_limiter_attack_ms",
            "Voice limiter attack",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(0.5),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "audio.voice_loudness_channel_positions",
            "Rendered speaker positions for the live voice loudness stage (optional JSON array; empty uses the published weights of the channel count)",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::VoiceLoudnessChannelPositions,
            BOTH_MODES,
            2,
        ),
        // The extra speech-boost track: whether it is written, how far speech
        // is lifted, which band carries it, how far the rest is pulled down,
        // how speech is recognised, and the front-end the track runs through.
        DescriptorSpec::new(
            "speech_boost.enabled",
            "Write the extra speech track (off by default for FLV)",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.boost_db",
            "Speech lift",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(6.0),
            Rule::GainDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.band_center_hz",
            "Dialogue band centre",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(1_800.0),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.band_width_hz",
            "Dialogue band width",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(2_400.0),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.reduction_db",
            "Pull-down around speech",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(9.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.band_low_hz",
            "Band-split low edge",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(120.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.band_high_hz",
            "Band-split high edge",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(8_000.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.gate_floor_db",
            "Speech gate floor",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-6.0),
            Rule::GainDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.gate_ceiling_db",
            "Speech gate ceiling",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(6.0),
            Rule::GainDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.analysis_ms",
            "Speech analysis window",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(10.0),
            Rule::LimiterAttackMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.modulation_window_ms",
            "Speech modulation window",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(120.0),
            Rule::LimiterReleaseMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.modulation_floor",
            "Speech modulation evidence floor",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(0.08),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.modulation_ceiling",
            "Speech modulation evidence ceiling",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(0.25),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.attack_ms",
            "Speech gate attack",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(20.0),
            Rule::LimiterAttackMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.release_ms",
            "Speech gate release",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(200.0),
            Rule::LimiterReleaseMs,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.rumble_cutoff_hz",
            "Rumble cut-off (zero keeps the track)",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(0.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.hum_frequency_hz",
            "Hum notch (zero keeps the track)",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(0.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.hum_harmonics",
            "Hum notch harmonics",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(2),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.hum_resonance",
            "Hum notch resonance",
            ValueType::Float,
            Unit::Level,
            DefaultSpec::Float(20.0),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.presence_frequency_hz",
            "Presence peak (zero keeps the track)",
            ValueType::Float,
            Unit::Hertz,
            DefaultSpec::Float(0.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.presence_gain_db",
            "Presence peak gain",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(0.0),
            Rule::GainDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.trim_db",
            "Extra track trim",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(0.0),
            Rule::GainDb,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.limit",
            "Speech track true-peak limiter",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.ceiling_db",
            "Speech track true-peak ceiling",
            ValueType::Float,
            Unit::Decibels,
            DefaultSpec::Float(-1.0),
            Rule::SoundLevel,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.limiter_attack_ms",
            "Speech track limiter attack",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(0.5),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.limiter_release_ms",
            "Speech track limiter release",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(120.0),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.limiter_lookahead_ms",
            "Speech track limiter look-ahead",
            ValueType::Float,
            Unit::Milliseconds,
            DefaultSpec::Float(5.0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.name",
            "Extra track name",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text("Speech Boost"),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "speech_boost.language",
            "Extra track language",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("eng"),
            Rule::AudioTrackLanguages,
            BOTH_MODES,
            2,
        ),
        // The disc: where the files go and what the drive does.
        DescriptorSpec::new(
            "disc.movie_folder",
            "Movie folder",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "disc.watch_folder",
            "Watch folder",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "disc.intake_folder",
            "Intake folder",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "disc.eject_after",
            "Eject after reading",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "disc.mount_roots",
            "Mount points",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        // The scaler: the picture that comes back larger than it went in.
        DescriptorSpec::new(
            "upscale.mode",
            "AI enhancement tier",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&["auto", "fast", "temporal_ai", "deep_ai"]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "upscale.quality_intent",
            "VSR quality intent (Archival PSNR vs Cinema 4K)",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&["auto", "archival_fidelity", "cinema_generative"]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "upscale.capture_live_vsr",
            "Enable unified VSR engine in live capture & streaming",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "upscale.vsr_architecture",
            "VSR engine architecture (Disc/File & Live Capture)",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&[
                "auto",
                "srvgg",
                "recurrent_npu",
                "deformable_mamba",
                "streaming_diffusion",
            ]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "upscale.recurrent_weight",
            "Recurrent multi-frame temporal blend",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.35),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.occlusion_margin",
            "Recurrent occlusion anti-smear margin",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.08),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.diffusion_kv_window",
            "Streaming diffusion rolling KV-cache frames",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(6),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.frequency_lock",
            "Diffusion STAR dynamic frequency fidelity lock",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.65),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.capture_latency_budget_ms",
            "Live capture VSR frame latency budget",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(16),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.temporal_span",
            "Temporal AI anchor interval (frames)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(6),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.temporal_motion_threshold",
            "Temporal AI motion anchor threshold",
            ValueType::Float,
            Unit::Level,
            DefaultSpec::Float(5.5),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.letterbox_crop",
            "Auto-crop black letterbox bars",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.cas_strength",
            "Post-SR adaptive sharpening (CAS)",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.24),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.temporal_strength",
            "Temporal anti-flicker strength",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.25),
            Rule::Fraction,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.weights_path",
            "Custom neural model weights (.safetensors)",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.backend",
            "Picture backend",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.denoise",
            "Clean the picture before scaling",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.sharpen",
            "Sharpen after scaling",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "upscale.interpolation",
            "Scaler",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("lanczos"),
            Rule::Choice(&["lanczos", "spline", "bicubic"]),
            BOTH_MODES,
            2,
        ),
        // The restoration: the detail level and the surface of the picture.
        DescriptorSpec::new(
            "restore.rate",
            "Detail level",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("normal"),
            Rule::Choice(&["normal", "high", "maximum"]),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "restore.texture",
            "Surface",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("off"),
            Rule::Choice(&["off", "balanced", "grain"]),
            BOTH_MODES,
            3,
        ),
        // The replay ring: the window of the stream that is kept in memory.
        DescriptorSpec::new(
            "replay.retention_ms",
            "Replay window",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(30000),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "replay.retention_seconds",
            "Replay window (seconds)",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int(30),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "replay.budget_bytes",
            "Replay memory budget",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(268435456),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        // The keys the user presses.
        DescriptorSpec::new(
            "hotkeys.suppress_from_source",
            "Hide the source's hotkeys",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "hotkeys.menu_up_presses",
            "Up presses that start playback",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegative,
            BOTH_MODES,
            2,
        ),
        // The serve surface: the port and the endpoints it carries.
        DescriptorSpec::new(
            "daemon.serve_port",
            "Serve port",
            ValueType::Int,
            Unit::Port,
            DefaultSpec::Int(18767),
            Rule::Port,
            BOTH_MODES,
            4,
        ),
        DescriptorSpec::new(
            "daemon.bind_address",
            "Serve address",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.advertise",
            "Advertise on the local network",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.mcp",
            "Tool endpoint",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.acp",
            "Session control endpoint",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.a2a",
            "Task exchange endpoint",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.share",
            "Share the library",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.remote",
            "Remote control",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "daemon.node_home",
            "Library home",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.source",
            "Capture source",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.region",
            "Capture region",
            ValueType::Text,
            Unit::Pixels,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.region_mode",
            "Capture region mode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("manual"),
            Rule::Choice(&["manual", "ai"]),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.dpi_framing",
            "DPI-aware framing",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.window_method",
            "Window capture method",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(disc_os_ffi::capture_devices::WindowCaptureMethod::ALL_NAMES),
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.capture_cursor",
            "Capture mouse pointer",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.audio_source",
            "Capture audio source",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("system_loopback"),
            Rule::Choice(&["system_loopback", "per_application"]),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_mode",
            "Per-app audio process mode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text(if cfg!(windows) { "include_tree" } else { "single_pid" }),
            Rule::Choice(&["single_pid", "include_tree", "exclude_from_system_mix", "exclude_tree"]),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.mute_speakers_while_recording",
            "Mute speakers while recording",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.app_audio_inputs", "Application audio tracks", ValueType::Text, Unit::None,
            DefaultSpec::Text("[]"), Rule::Text, BOTH_MODES, 1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_bit_depth", "Application PCM bit depth", ValueType::Int, Unit::None,
            DefaultSpec::Int(16), Rule::BoundedInt { min: 16, max: 32 }, BOTH_MODES, 1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_bitrate_kbps", "Application AAC bitrate (kbps)", ValueType::Int, Unit::KilobitsPerSecond,
            DefaultSpec::Int(192), Rule::BoundedInt { min: 16, max: 4608 }, BOTH_MODES, 1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_format",
            "Per-app audio output format",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("wav"),
            Rule::Choice(&["wav", "flac", "aac"]),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_sample_rate_hz",
            "Per-app audio sample rate (0 preserves source)",
            ValueType::Int,
            Unit::Hertz,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_channel_layout",
            "Per-app audio channel layout",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("source"),
            Rule::Choice(&[
                "source",
                "mono",
                "stereo",
                "surround_2_1",
                "surround_3_0",
                "surround_4_0",
                "surround_5_0",
                "surround_5_1",
                "surround_7_1",
            ]),
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.per_app_audio_channels",
            "Per-app audio channel count (0 follows layout or source)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::BoundedInt { min: 0, max: 64 },
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "capture.game_capture_method",
            "Game capture method",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(GAME_CAPTURE_METHODS),
            BOTH_MODES,
            3,
        ),
        DescriptorSpec::new(
            "capture.game_capture_target",
            "Game capture target",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.game_capture_cursor",
            "Game capture cursor",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.game_capture_fallback",
            "Game capture window fallback",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.game_capture_follow",
            "Game capture follow",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            2,
        ),
        DescriptorSpec::new(
            "capture.game_capture_poll_ms",
            "Game capture poll interval",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(33),
            Rule::Positive,
            BOTH_MODES,
            2,
        ),
    ];

pub fn built_in_descriptors() -> Vec<SettingDescriptor> {
    let mut entries = Vec::with_capacity(BUILT_IN_SPECS.len() + 1200);
    extend_specs(&mut entries, BUILT_IN_SPECS);
    studio_entries(&mut entries);
    midi_entries(&mut entries);
    entries
}

/// The values each mode starts from. A preset sits above a saved profile and
/// below a recommendation.
fn built_in_presets() -> BTreeMap<Mode, BTreeMap<String, SettingValue>> {
    let mut presets = BTreeMap::new();

    let mut basic = BTreeMap::new();
    basic.insert("cap.basic.fps".to_owned(), SettingValue::Int(30));
    basic.insert(
        "cap.basic.upscale".to_owned(),
        SettingValue::Text("none".to_owned()),
    );
    basic.insert("enc.target_height".to_owned(), SettingValue::Int(1080));
    basic.insert("audio.bitrate_kbps".to_owned(), SettingValue::Int(192));
    basic.insert(
        "output.container".to_owned(),
        SettingValue::Text("mp4".to_owned()),
    );
    basic.insert("studio.studio_mode".to_owned(), SettingValue::Bool(false));
    basic.insert("video.fps_num".to_owned(), SettingValue::Int(30));
    basic.insert("audio.bit_depth".to_owned(), SettingValue::Int(16));
    for key in [
        "capture.auto_grab",
        "capture.auto_crop",
        "capture.auto_upscale",
        "capture.auto_start",
        "capture.auto_levels",
        "capture.auto_calculate",
    ] {
        basic.insert(key.to_owned(), SettingValue::Bool(true));
    }
    presets.insert(Mode::Standard, basic);

    let mut professional = BTreeMap::new();
    professional.insert("cap.pro.fps".to_owned(), SettingValue::Int(30));
    professional.insert("cap.pro.output_height".to_owned(), SettingValue::Int(1080));
    professional.insert(
        "cap.pro.encoder".to_owned(),
        SettingValue::Text("auto".to_owned()),
    );
    professional.insert("enc.target_height".to_owned(), SettingValue::Int(1080));
    professional.insert("audio.bitrate_kbps".to_owned(), SettingValue::Int(192));
    professional.insert(
        "output.container".to_owned(),
        SettingValue::Text("hybrid_mp4".to_owned()),
    );
    professional.insert("studio.studio_mode".to_owned(), SettingValue::Bool(true));
    professional.insert("video.fps_num".to_owned(), SettingValue::Int(60));
    professional.insert("audio.bit_depth".to_owned(), SettingValue::Int(24));
    professional.insert(
        "pro.layout".to_owned(),
        SettingValue::Text("broadcast".to_owned()),
    );
    presets.insert(Mode::Professional, professional);

    presets
}

// ---------------------------------------------------------------------------
// The registry
// ---------------------------------------------------------------------------

/// The registry: the inventory of the settings, the layers their values come
/// from, and the rules that guard them.
#[derive(Clone, Debug)]
pub struct SettingsRegistry {
    descriptors: Vec<SettingDescriptor>,
    profile: BTreeMap<String, SettingValue>,
    presets: BTreeMap<Mode, BTreeMap<String, SettingValue>>,
    recommendations: BTreeMap<String, SettingValue>,
    proposals: BTreeMap<String, SettingValue>,
    overrides: BTreeMap<String, SettingValue>,
    session: BTreeMap<String, SettingValue>,
    compute_devices: Option<Vec<ComputeDevice>>,
}

impl Default for SettingsRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical scene collection / profile export formats advertised across
/// settings, CLI, UI, and RPC.
pub const SCENE_COLLECTION_EXPORT_FORMATS: [&str; 2] = ["studio_json", "interchange_json"];

/// The positions the timecode burn-in may draw the clock at.
pub const TIMECODE_SLATE_POSITIONS: [&str; 7] = [
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "top_center",
    "bottom_center",
    "center",
];

/// The ways the timecode burn-in may draw a safe area.
pub const TIMECODE_SLATE_GUIDE_STYLES: [&str; 3] = ["outline", "corners", "crosshair"];

/// The backgrounds the timecode burn-in may give a slate card.
pub const TIMECODE_SLATE_BACKGROUNDS: [&str; 3] = ["black", "white", "grey"];

/// The output bit depths the timecode burn-in, slate and safe-area guides support.
pub const TIMECODE_SLATE_OUTPUT_DEPTHS: [&str; 5] = ["source", "8", "10", "12", "16"];

/// The output video codecs the timecode burn-in supports.
pub const TIMECODE_SLATE_CODECS: [&str; 6] = [
    "auto",
    "h264",
    "prores",
    "prores_4444",
    "prores_4444_xq",
    "png",
];

/// The H.264 video rate-control modes the timecode burn-in supports.
pub const TIMECODE_SLATE_RATE_CONTROLS: [&str; 5] = ["auto", "crf", "cqp", "vbr", "cbr"];

/// The truecolour pixel depths a Targa sequence may be written at.
pub const TGA_SEQUENCE_BIT_DEPTHS: [&str; 2] = ["24", "32"];

/// The corners a Targa sequence may place the first stored pixel row at.
pub const TGA_SEQUENCE_ORIGINS: [&str; 2] = ["bottom_left", "top_left"];

/// The directions a Targa sequence may run the pixels of one stored row.
pub const TGA_SEQUENCE_ORDERS: [&str; 2] = ["left_right", "right_left"];

/// The ways Targa sequence colour may relate to the alpha channel.
pub const TGA_SEQUENCE_ALPHA_MODES: [&str; 5] = [
    "keep",
    "opaque",
    "straight",
    "premultiplied",
    "discard",
];

/// The ways a source may store colour against its own alpha channel.
pub const TGA_SEQUENCE_SOURCE_ALPHA_MODES: [&str; 3] = ["auto", "straight", "premultiplied"];

/// Bounded legacy input aliases for `scene_collections.export_format` and
/// export requests so existing `studio.json` files and scripts continue to
/// load without ever advertising or writing the obsolete identifiers.
const LEGACY_SCENE_COLLECTION_EXPORT_FORMAT_ALIASES: [(&str, &str); 2] = [
    ("native", "studio_json"),
    ("obs_json", "interchange_json"),
];

/// Map a canonical scene-collection export format or bounded legacy alias onto
/// its canonical neutral identifier (`"studio_json"` or `"interchange_json"`).
pub fn normalize_scene_collection_export_format(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if let Some(&canonical) = SCENE_COLLECTION_EXPORT_FORMATS
        .iter()
        .find(|&&item| item == trimmed)
    {
        return Some(canonical);
    }
    LEGACY_SCENE_COLLECTION_EXPORT_FORMAT_ALIASES
        .iter()
        .find_map(|&(legacy, canonical)| (legacy == trimmed).then_some(canonical))
}

/// The delay every studio source carries until a source is given its own.
///
/// The values come from the settings registry, so the delay is changed from
/// the panel, the command line or the served surface, and the change is kept
/// across restarts.
pub fn render_delay_spec(
    registry: &SettingsRegistry,
) -> Result<crate::render_delay_filter::RenderDelaySpec, String> {
    use crate::render_delay_filter::{DelayUnit, RenderDelaySpec};
    let enabled = registry
        .get_bool("render_delay.enabled")
        .map_err(|err| err.to_string())?;
    let delay_ms = u64::try_from(
        registry
            .get_int("render_delay.delay_ms")
            .map_err(|err| err.to_string())?
            .max(0),
    )
    .map_err(|_| "render_delay.delay_ms does not fit".to_owned())?;
    let delay_frames = u64::try_from(
        registry
            .get_int("render_delay.delay_frames")
            .map_err(|err| err.to_string())?
            .max(0),
    )
    .map_err(|_| "render_delay.delay_frames does not fit".to_owned())?;
    let unit = DelayUnit::parse(
        &registry
            .get_text("render_delay.unit")
            .map_err(|err| err.to_string())?,
    )?;
    let frame_rate_num = u32::try_from(
        registry
            .get_int("render_delay.frame_rate_num")
            .map_err(|err| err.to_string())?
            .max(1),
    )
    .map_err(|_| "render_delay.frame_rate_num does not fit".to_owned())?;
    let frame_rate_den = u32::try_from(
        registry
            .get_int("render_delay.frame_rate_den")
            .map_err(|err| err.to_string())?
            .max(1),
    )
    .map_err(|_| "render_delay.frame_rate_den does not fit".to_owned())?;
    let spec = RenderDelaySpec {
        enabled,
        delay_ms,
        delay_frames,
        unit,
        frame_rate_num,
        frame_rate_den,
    };
    spec.validate()?;
    Ok(spec)
}

/// Build the R16 memory budget policy configured inside `registry` over a
/// fresh host system-memory measurement.
pub fn memory_budget_policy(registry: &SettingsRegistry) -> crate::memory_budget::BudgetPolicy {
    use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
    let mode = registry
        .get_text("memory_budget.mode")
        .ok()
        .and_then(|raw| ResourceMode::parse(&raw))
        .unwrap_or(ResourceMode::Standard);
    let ceiling = match registry.get_int("memory_budget.ceiling_bytes").ok() {
        Some(bytes) if bytes > 0 => Ceiling::Bytes(bytes as u64),
        _ => Ceiling::Auto,
    };
    let reserve = registry
        .get_int("memory_budget.reserve_bytes")
        .ok()
        .and_then(|bytes| u64::try_from(bytes).ok());
    let config = BudgetConfig {
        mode,
        ceiling,
        reserve,
    };
    config.to_policy(crate::memory_budget::measure_system())
}

/// Estimated BGRA frame byte size derived from `registry`'s base canvas
/// dimensions (`video.canvas_width` x `video.canvas_height` x 4).
pub fn canvas_frame_bytes(registry: &SettingsRegistry) -> u64 {
    let width = registry
        .get_int("video.canvas_width")
        .ok()
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(1920);
    let height = registry
        .get_int("video.canvas_height")
        .ok()
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(1080);
    width.saturating_mul(height).saturating_mul(4)
}

fn audio_sync_channel_count(registry: &SettingsRegistry) -> usize {
    match registry.get_text("audio.channels").ok().as_deref() {
        Some("mono") => 1,
        Some("surround_2_1") => 3,
        Some("surround_4_0") => 4,
        Some("surround_5_1") => 6,
        Some("surround_7_1") => 8,
        _ => 2,
    }
}

fn audio_sync_sample_rate(registry: &SettingsRegistry) -> u32 {
    registry
        .get_int("audio.sample_rate_hz")
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(48_000)
}

fn validate_audio_sync_setting(
    registry: &SettingsRegistry,
    key: &str,
    value: &SettingValue,
) -> Result<(), String> {
    let policy = memory_budget_policy(registry);
    let sample_rate = audio_sync_sample_rate(registry);
    let channels = audio_sync_channel_count(registry);

    let global_sync_ms: i128 = if key == "audio.sync_offset_ms" {
        value
            .as_int()
            .ok_or_else(|| "audio.sync_offset_ms must be an integer".to_owned())?
    } else {
        i128::from(registry.get_int("audio.sync_offset_ms").unwrap_or(0))
    };
    let raw_json = if key == "audio.source_balance_sync_json" {
        value
            .as_text()
            .ok_or_else(|| "audio.source_balance_sync_json must be JSON text".to_owned())?
            .to_owned()
    } else {
        registry
            .get_text("audio.source_balance_sync_json")
            .unwrap_or_default()
    };

    let mut master_entry_ms = 0.0_f64;
    let mut source_offsets: Vec<f64> = Vec::new();
    let trimmed = raw_json.trim();
    if !trimmed.is_empty() {
        validate_source_balance_sync_json(trimmed)?;
        let parsed: BTreeMap<String, disc_library::studio_audio_mixer::SourceBalanceSyncConfig> =
            serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid audio.source_balance_sync_json: {e}"))?;
        if let Some(cfg) = parsed.get("track:1").or_else(|| parsed.get("master")) {
            master_entry_ms = cfg.sync_offset_ms;
        }
        for (source_key, cfg) in &parsed {
            if source_key == "track:1" || source_key == "master" {
                continue;
            }
            source_offsets.push(cfg.sync_offset_ms);
        }
    }
    if source_offsets.iter().any(|&off| off < 0.0)
        && !source_offsets.iter().any(|&off| off >= 0.0)
    {
        // A negative per-source offset causes other active capture sources at
        // 0 ms to buffer |offset| ms of causal delay history.
        source_offsets.push(0.0);
    }
    let master_offset_ms = (global_sync_ms as f64) + master_entry_ms;
    disc_library::studio_audio_mixer::validate_sync_delay_group_against_budget(
        &source_offsets,
        master_offset_ms,
        sample_rate,
        channels,
        &policy,
    )?;
    Ok(())
}

fn validate_render_delay_setting(
    registry: &SettingsRegistry,
    field: &str,
    value: &SettingValue,
) -> Result<(), String> {
    use crate::render_delay_filter::{
        self, validate_delay_plan_against_budget, DelayUnit,
    };
    let policy = memory_budget_policy(registry);
    let frame_bytes = canvas_frame_bytes(registry);
    let mut spec = render_delay_spec(registry)?;
    let mut sources = render_delay_sources(registry)?;
    match field {
        "enabled" => {
            spec.enabled = value
                .as_bool()
                .ok_or("render_delay.enabled must be boolean")?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "delay_ms" => {
            let ms = u64::try_from(
                value
                    .as_int()
                    .ok_or("render_delay.delay_ms must be an integer")?,
            )
            .map_err(|_| "render_delay.delay_ms cannot be negative".to_owned())?;
            spec.delay_ms = ms;
            let mut candidate = spec;
            candidate.enabled = true;
            candidate.unit = DelayUnit::Milliseconds;
            candidate.validate_against_budget(frame_bytes, 1, &policy)?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "delay_frames" => {
            let frames = u64::try_from(
                value
                    .as_int()
                    .ok_or("render_delay.delay_frames must be an integer")?,
            )
            .map_err(|_| "render_delay.delay_frames cannot be negative".to_owned())?;
            spec.delay_frames = frames;
            let mut candidate = spec;
            candidate.enabled = true;
            candidate.unit = DelayUnit::Frames;
            candidate.validate_against_budget(frame_bytes, 1, &policy)?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "unit" => {
            let raw = value
                .as_text()
                .ok_or("render_delay.unit must be text")?;
            spec.unit = DelayUnit::parse(raw)?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "frame_rate_num" => {
            spec.frame_rate_num = u32::try_from(
                value
                    .as_int()
                    .ok_or("render_delay.frame_rate_num must be an integer")?,
            )
            .map_err(|_| "render_delay.frame_rate_num does not fit".to_owned())?;
            spec.validate()?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "frame_rate_den" => {
            spec.frame_rate_den = u32::try_from(
                value
                    .as_int()
                    .ok_or("render_delay.frame_rate_den must be an integer")?,
            )
            .map_err(|_| "render_delay.frame_rate_den does not fit".to_owned())?;
            spec.validate()?;
            if spec.enabled {
                validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
            }
        }
        "sources" => {
            let raw = value
                .as_text()
                .ok_or("render_delay.sources must be JSON text")?;
            sources = render_delay_filter::parse_sources_json(raw)?;
            validate_delay_plan_against_budget(&spec, &sources, frame_bytes, &policy)?;
        }
        _ => {}
    }
    Ok(())
}

fn validate_source_scroll_setting(
    registry: &SettingsRegistry,
    field: &str,
    value: &SettingValue,
) -> Result<(), String> {
    use crate::source_scroll_filter::{ScrollBounds, ScrollEdgeMode};
    let mut spec = source_scroll_spec(registry)?;
    match field {
        "enabled" => {
            spec.enabled = value
                .as_bool()
                .ok_or("source_scroll.enabled must be boolean")?;
            spec.validate()?;
        }
        "speed_x" => {
            spec.speed_x = value
                .as_float()
                .ok_or("source_scroll.speed_x must be a number")?;
            spec.validate()?;
        }
        "speed_y" => {
            spec.speed_y = value
                .as_float()
                .ok_or("source_scroll.speed_y must be a number")?;
            spec.validate()?;
        }
        "edge_mode" => {
            spec.edge_mode = ScrollEdgeMode::parse(
                value
                    .as_text()
                    .ok_or("source_scroll.edge_mode must be text")?,
            )?;
            spec.validate()?;
        }
        "paused" => {
            spec.paused = value
                .as_bool()
                .ok_or("source_scroll.paused must be boolean")?;
            spec.validate()?;
        }
        "bounds" => {
            spec.bounds = ScrollBounds::from_json_text(
                value
                    .as_text()
                    .ok_or("source_scroll.bounds must be JSON text")?,
            )?;
            spec.validate()?;
        }
        "sources" => {
            let raw = value
                .as_text()
                .ok_or("source_scroll.sources must be JSON text")?;
            let sources = crate::source_scroll_filter::parse_sources_json(raw)?;
            for (source, own) in &sources {
                own.validate()
                    .map_err(|err| format!("source_scroll.sources entry {source:?}: {err}"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// The per-source delays the registry carries.
///
/// A source named here carries its own delay instead of the default one.
pub fn render_delay_sources(
    registry: &SettingsRegistry,
) -> Result<BTreeMap<String, crate::render_delay_filter::RenderDelaySpec>, String> {
    let raw = registry
        .get_text("render_delay.sources")
        .map_err(|err| err.to_string())?;
    crate::render_delay_filter::parse_sources_json(&raw)
}

/// The scroll every studio source carries until a source is given its own.
///
/// The values come from the settings registry, so the scroll is changed from
/// the panel, the command line or the served surface, and the change is kept
/// across restarts.
pub fn source_scroll_spec(
    registry: &SettingsRegistry,
) -> Result<crate::source_scroll_filter::ScrollSpec, String> {
    use crate::source_scroll_filter::{ScrollEdgeMode, ScrollBounds, ScrollSpec};
    let enabled = registry
        .get_bool("source_scroll.enabled")
        .map_err(|err| err.to_string())?;
    let speed_x = registry
        .get_float("source_scroll.speed_x")
        .map_err(|err| err.to_string())?;
    let speed_y = registry
        .get_float("source_scroll.speed_y")
        .map_err(|err| err.to_string())?;
    let edge_mode = ScrollEdgeMode::parse(
        &registry
            .get_text("source_scroll.edge_mode")
            .map_err(|err| err.to_string())?,
    )?;
    let paused = registry
        .get_bool("source_scroll.paused")
        .map_err(|err| err.to_string())?;
    let bounds = ScrollBounds::from_json_text(
        &registry
            .get_text("source_scroll.bounds")
            .map_err(|err| err.to_string())?,
    )?;
    let spec = ScrollSpec {
        enabled,
        speed_x,
        speed_y,
        edge_mode,
        bounds,
        paused,
    };
    spec.validate()?;
    Ok(spec)
}

/// The per-source scrolls the registry carries.
///
/// A source named here carries its own scroll instead of the default one.
pub fn source_scroll_sources(
    registry: &SettingsRegistry,
) -> Result<BTreeMap<String, crate::source_scroll_filter::ScrollSpec>, String> {
    let raw = registry
        .get_text("source_scroll.sources")
        .map_err(|err| err.to_string())?;
    crate::source_scroll_filter::parse_sources_json(&raw)
}

fn canonicalize_setting_value(key: &str, value: SettingValue) -> SettingValue {
    if key == MODE_KEY {
        return match value.as_text().and_then(Mode::parse) {
            Some(mode) => SettingValue::Text(mode.key().to_owned()),
            None => value,
        };
    }
    if key == "scene_collections.export_format" {
        return match value
            .as_text()
            .and_then(normalize_scene_collection_export_format)
        {
            Some(canonical) => SettingValue::Text(canonical.to_owned()),
            None => value,
        };
    }
    if key == "frame_interpolation.audio_bit_depth" {
        if let Some(text) = value.as_text() {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                return SettingValue::Text("auto".to_owned());
            }
            if matches!(trimmed, "0" | "16" | "24") {
                return SettingValue::Text(trimmed.to_owned());
            }
        }
    }
    value
}

impl SettingsRegistry {
    /// A registry holding the built-in inventory, the built-in presets and
    /// nothing else: every setting sits at its built-in default.
    pub fn new() -> Self {
        SettingsRegistry {
            descriptors: built_in_descriptors(),
            profile: BTreeMap::new(),
            presets: built_in_presets(),
            recommendations: BTreeMap::new(),
            proposals: BTreeMap::new(),
            overrides: BTreeMap::new(),
            session: BTreeMap::new(),
            compute_devices: None,
        }
    }

    /// A registry holding a given inventory. The built-in inventory is the
    /// one the program runs with; this is how the audit is read against an
    /// inventory that was put together by hand.
    pub fn with_descriptors(descriptors: Vec<SettingDescriptor>) -> Self {
        let mut presets = built_in_presets();
        presets.retain(|_, layer| {
            layer
                .keys()
                .all(|key| descriptors.iter().any(|d| d.key == key))
        });
        SettingsRegistry {
            descriptors,
            profile: BTreeMap::new(),
            presets,
            recommendations: BTreeMap::new(),
            proposals: BTreeMap::new(),
            overrides: BTreeMap::new(),
            session: BTreeMap::new(),
            compute_devices: None,
        }
    }

    /// Attach a dynamically discovered compute device inventory so `enc.device`
    /// validates against that inventory without re-probing hardware.
    pub fn set_compute_devices(&mut self, devices: Vec<ComputeDevice>) {
        self.compute_devices = Some(devices);
    }

    /// Clear any injected compute device inventory so subsequent `enc.device`
    /// mutations validate against live OS discovery.
    pub fn clear_compute_devices(&mut self) {
        self.compute_devices = None;
    }

    /// Builder variant of [`Self::set_compute_devices`].
    pub fn with_compute_devices(mut self, devices: Vec<ComputeDevice>) -> Self {
        self.compute_devices = Some(devices);
        self
    }

    /// The inventory already supplied by this session. Reading this view
    /// never initiates operating-system or peer discovery.
    pub fn published_compute_devices(&self) -> Option<&[ComputeDevice]> {
        self.compute_devices.as_deref()
    }

    /// The active compute device inventory used to validate `enc.device`.
    pub fn compute_devices(&self) -> Vec<ComputeDevice> {
        match &self.compute_devices {
            Some(devices) => devices.clone(),
            None => discover_compute_devices(),
        }
    }

    /// The inventory the registry holds.
    pub fn descriptors(&self) -> &[SettingDescriptor] {
        &self.descriptors
    }

    /// The descriptor of one setting.
    pub fn descriptor(&self, key: &str) -> Option<&SettingDescriptor> {
        self.descriptors.iter().find(|d| d.key == key)
    }

    /// The mode the program runs in.
    pub fn mode(&self) -> Mode {
        self.mode_value()
            .and_then(|(value, _)| value.as_text().and_then(Mode::parse))
            .unwrap_or(Mode::Standard)
    }

    /// The mode value and the layer it came from.
    fn mode_value(&self) -> Option<(SettingValue, Origin)> {
        if let Some(value) = self.session.get(MODE_KEY) {
            return Some((value.clone(), Origin::CliOrServeSession));
        }
        if let Some(value) = self.overrides.get(MODE_KEY) {
            return Some((value.clone(), Origin::UserOverride));
        }
        if let Some(value) = self.recommendations.get(MODE_KEY) {
            return Some((value.clone(), Origin::DeterministicRecommendation));
        }
        if let Some(value) = self.profile.get(MODE_KEY) {
            return Some((value.clone(), Origin::Profile));
        }
        self.descriptor(MODE_KEY)
            .map(|d| (d.default.clone(), Origin::BuiltInDefault))
    }

    /// Run the program in the given mode. The mode is a user choice, so it
    /// is held as a user override and survives a save.
    pub fn set_mode(&mut self, mode: Mode) {
        self.overrides
            .insert(MODE_KEY.to_owned(), SettingValue::Text(mode.key().to_owned()));
    }

    /// Count of persisted user overrides excluding the running mode key.
    pub fn override_count(&self) -> usize {
        self.overrides.keys().filter(|k| k.as_str() != MODE_KEY).count()
    }

    /// Remove a single user override so the key falls back to preset or default.
    pub fn clear_user_override(&mut self, key: &str) {
        if key != MODE_KEY {
            self.overrides.remove(key);
            if key == "replay.retention_seconds" {
                self.overrides.remove("replay.retention_ms");
            } else if key == "replay.retention_ms" {
                self.overrides.remove("replay.retention_seconds");
            }
        }
    }

    /// Clear all user overrides while preserving the selected operating mode.
    pub fn reset_user_overrides(&mut self) {
        let mode = self.overrides.get(MODE_KEY).cloned();
        self.overrides.clear();
        if let Some(m) = mode {
            self.overrides.insert(MODE_KEY.to_owned(), m);
        }
    }

    /// Whether the active recording container is standard FLV.
    pub fn is_flv_container(&self) -> bool {
        self.effective("output.container")
            .and_then(|(value, _)| value.as_text().map(|s| s.eq_ignore_ascii_case("flv")))
            .unwrap_or(false)
    }

    /// Container-aware built-in default for `key`.
    ///
    /// Standard FLV v1 carries a single legacy audio track (`0xAF` AAC/PCM);
    /// interleaving Enhanced FLV multitrack audio tags (`0x95`) causes
    /// standard FLV demuxers to misinterpret `0x95` and emit `PARAM_CHANGE`
    /// on every primary AAC frame. `speech_boost.enabled` therefore defaults
    /// to `false` when `output.container` is `flv`, while remaining `true`
    /// for multitrack containers and always honoring explicit overrides.
    pub fn effective_default(&self, key: &str) -> Option<SettingValue> {
        let descriptor = self.descriptor(key)?;
        if key == "speech_boost.enabled" && self.is_flv_container() {
            return Some(SettingValue::Bool(false));
        }
        Some(descriptor.default.clone())
    }

    /// Optional container/context notice for a setting when its active
    /// container-specific behavior differs from the general default.
    pub fn container_notice(&self, key: &str) -> Option<&'static str> {
        if key == "speech_boost.enabled" && self.is_flv_container() {
            let explicit_on = self.effective(key).is_some_and(|(value, origin)| {
                value.as_bool() == Some(true) && origin != Origin::BuiltInDefault
            });
            if explicit_on {
                Some("FLV multitrack override active: writes Enhanced FLV extra speech track")
            } else {
                Some("Off by default for FLV single-track compatibility; enable explicitly for Enhanced FLV multitrack")
            }
        } else {
            None
        }
    }

    /// The value a setting holds and the layer it came from.
    ///
    /// The layers are walked from the highest to the lowest and the first one
    /// that holds the key wins. The proposal layer is not walked: a proposal
    /// is staged for the user and is never the value the program runs with.
    pub fn effective(&self, key: &str) -> Option<(SettingValue, Origin)> {
        let descriptor = self.descriptor(key)?;
        if let Some(value) = self.session.get(key) {
            return Some((value.clone(), Origin::CliOrServeSession));
        }
        if let Some(value) = self.overrides.get(key) {
            return Some((value.clone(), Origin::UserOverride));
        }
        if let Some(value) = self.recommendations.get(key) {
            return Some((value.clone(), Origin::DeterministicRecommendation));
        }
        if let Some(value) = self.presets.get(&self.mode()).and_then(|p| p.get(key)) {
            return Some((value.clone(), Origin::ModePreset));
        }
        if let Some(value) = self.profile.get(key) {
            return Some((value.clone(), Origin::Profile));
        }
        let default = if key == "speech_boost.enabled" && self.is_flv_container() {
            SettingValue::Bool(false)
        } else {
            descriptor.default.clone()
        };
        Some((default, Origin::BuiltInDefault))
    }

    /// The value one layer holds for a key, for a caller that resolves the
    /// layers in its own order. A layer that holds nothing reads as `None`;
    /// the built-in default is a layer like any other and reads through it.
    pub fn layer_value(&self, origin: Origin, key: &str) -> Option<SettingValue> {
        match origin {
            Origin::BuiltInDefault => self
                .descriptor(key)
                .map(|d| d.default.clone()),
            Origin::Profile => self.profile.get(key).cloned(),
            Origin::ModePreset => self
                .presets
                .get(&self.mode())
                .and_then(|preset| preset.get(key))
                .cloned(),
            Origin::DeterministicRecommendation => self.recommendations.get(key).cloned(),
            Origin::AiProposal => self.proposals.get(key).cloned(),
            Origin::UserOverride => self.overrides.get(key).cloned(),
            Origin::CliOrServeSession => self.session.get(key).cloned(),
        }
    }

    /// The value a setting holds.
    pub fn get(&self, key: &str) -> Result<SettingValue, RegistryError> {
        self.effective(key)
            .map(|(value, _)| value)
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })
    }

    /// The value a setting holds and the layer it came from.
    pub fn get_with_origin(&self, key: &str) -> Result<(SettingValue, Origin), RegistryError> {
        self.effective(key).ok_or_else(|| RegistryError::UnknownKey {
            key: key.to_owned(),
        })
    }

    /// The switch a setting holds.
    pub fn get_bool(&self, key: &str) -> Result<bool, RegistryError> {
        self.get(key)?
            .as_bool()
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })
    }

    /// The whole number a setting holds.
    pub fn get_int(&self, key: &str) -> Result<i64, RegistryError> {
        let number = self.get(key)?.as_int().ok_or_else(|| {
            RegistryError::UnknownKey {
                key: key.to_owned(),
            }
        })?;
        i64::try_from(number).map_err(|_| RegistryError::Refused {
            key: key.to_owned(),
            reason: "the value does not fit in a 64-bit whole number".into(),
        })
    }

    /// The whole number a setting holds as an unsigned count.
    pub fn get_u64(&self, key: &str) -> Result<u64, RegistryError> {
        let number = self.get(key)?.as_int().ok_or_else(|| {
            RegistryError::UnknownKey {
                key: key.to_owned(),
            }
        })?;
        u64::try_from(number).map_err(|_| RegistryError::Refused {
            key: key.to_owned(),
            reason: "the value is not an unsigned count".into(),
        })
    }

    /// The number a setting holds.
    pub fn get_float(&self, key: &str) -> Result<f64, RegistryError> {
        self.get(key)?
            .as_float()
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })
    }

    /// The text a setting holds.
    pub fn get_text(&self, key: &str) -> Result<String, RegistryError> {
        Ok(self.get(key)?.as_text().unwrap_or_default().to_owned())
    }

    /// The setting as the program shows it.
    pub fn view(&self, key: &str) -> Result<SettingView, RegistryError> {
        let descriptor = self
            .descriptor(key)
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })?;
        let effective_default = self
            .effective_default(key)
            .unwrap_or_else(|| descriptor.default.clone());
        let (value, origin) = self.effective(key).unwrap_or_else(|| {
            (
                effective_default.clone(),
                Origin::BuiltInDefault,
            )
        });
        Ok(SettingView {
            key: descriptor.key,
            label: descriptor.label,
            kind: descriptor.kind,
            unit: descriptor.unit,
            default: effective_default,
            value,
            origin,
            visible_modes: descriptor.visible_modes,
            visible: descriptor.visible_modes.contains(&self.mode()),
            reader_count: descriptor.reader_count,
            notice: self.container_notice(key),
        })
    }

    /// Every setting, with the value it holds and where it came from.
    pub fn describe(&self) -> Vec<SettingView> {
        self.descriptors
            .iter()
            .filter_map(|d| self.view(d.key).ok())
            .collect()
    }

    /// Check a value against the setting it is offered for.
    fn check_value(
        &self,
        descriptor: &SettingDescriptor,
        value: &SettingValue,
    ) -> Result<(), RegistryError> {
        self.check_value_with_mode(descriptor, value, true)
    }

    /// Check an already-persisted value read from `studio.json`.
    ///
    /// Keeps full type, syntax, and range validation while ensuring that a
    /// previously saved custom `restore_presets.default_preset` slug whose
    /// `restore-presets.json` entry was later deleted or moved never bricks
    /// unrelated workflows on load.
    fn check_persisted_value(
        &self,
        descriptor: &SettingDescriptor,
        value: &SettingValue,
    ) -> Result<(), RegistryError> {
        self.check_value_with_mode(descriptor, value, false)
    }

    fn check_value_with_mode(
        &self,
        descriptor: &SettingDescriptor,
        value: &SettingValue,
        strict_write: bool,
    ) -> Result<(), RegistryError> {
        if value.kind() != descriptor.kind {
            return Err(RegistryError::TypeMismatch {
                key: descriptor.key.to_owned(),
                expected: descriptor.kind,
                found: value.kind(),
            });
        }
        if descriptor.key == MODE_KEY {
            let known = value
                .as_text()
                .map(|text| Mode::parse(text).is_some())
                .unwrap_or(false);
            if !known {
                return Err(RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "the capture mode must be the standard mode or the professional mode".into(),
                });
            }
            return Ok(());
        }
        let validated = if strict_write {
            validate_descriptor_value(descriptor, value)
        } else {
            validate_persisted_descriptor_value(descriptor, value)
        };
        validated.map_err(|reason| RegistryError::Refused {
            key: descriptor.key.to_owned(),
            reason,
        })?;
        if let Some(field) = descriptor.key.strip_prefix("audio_track_splitter.") {
            crate::audio_track_splitter::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if let Some(field) = descriptor.key.strip_prefix("audio_stem_separation.") {
            crate::audio_stem_separation::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if let Some(field) = descriptor.key.strip_prefix("music_video_rip.") {
            crate::music_video_rip::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if let Some(field) = descriptor.key.strip_prefix("audio_ducking.") {
            crate::audio_ducking::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if let Some(field) = descriptor.key.strip_prefix("spectral_audio_editor.") {
            crate::spectral_editor_defaults::validate_default_field(field, value.to_json())
                .map_err(|reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                })?;
        }
        if let Some(field) = descriptor.key.strip_prefix("cd_rip.") {
            crate::cd_rip::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if descriptor.key == "dds_sequence.prefix" {
            let prefix = value.as_text().ok_or_else(|| RegistryError::Refused {
                key: descriptor.key.to_owned(),
                reason: "dds_sequence.prefix must be text".to_owned(),
            })?;
            if prefix.contains('/')
                || prefix.contains('\\')
                || prefix.contains(':')
                || prefix.contains('\0')
                || prefix.chars().any(char::is_control)
                || prefix.contains("..")
                || prefix == "."
            {
                return Err(RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: format!(
                        "dds_sequence.prefix must be a plain file name prefix without path separators, drive prefixes, control characters, or '..' traversal, found {prefix:?}"
                    ),
                });
            }
        }
        if let Some(field) = descriptor.key.strip_prefix("premiere_ingest.") {
            crate::premiere_ingest::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if strict_write {
            if let Some(field) = descriptor.key.strip_prefix("render_delay.") {
                validate_render_delay_setting(self, field, value).map_err(|reason| {
                    RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason,
                    }
                })?;
            }
            if let Some(field) = descriptor.key.strip_prefix("source_scroll.") {
                validate_source_scroll_setting(self, field, value).map_err(|reason| {
                    RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason,
                    }
                })?;
            }
            if matches!(
                descriptor.key,
                "audio.sync_offset_ms" | "audio.source_balance_sync_json"
            ) {
                validate_audio_sync_setting(self, descriptor.key, value).map_err(|reason| {
                    RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason,
                    }
                })?;
            }
            if descriptor.key == "audio_visualization.fft_size" {
                let n = u64::try_from(value.as_int().unwrap_or(0)).unwrap_or(0);
                let policy = memory_budget_policy(self);
                if policy.mode != crate::memory_budget::ResourceMode::Yolo {
                    let mode_label = match policy.mode {
                        crate::memory_budget::ResourceMode::Standard => "Standard",
                        crate::memory_budget::ResourceMode::Performance => "Performance",
                        crate::memory_budget::ResourceMode::Yolo => "YOLO",
                    };
                    let ceiling = policy.system_ceiling();
                    let required = n.checked_mul(28).ok_or_else(|| RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason: format!(
                            "FFT size {n} working memory overflows active {mode_label} memory budget ceiling ({ceiling} bytes)"
                        ),
                    })?;
                    if required > ceiling {
                        return Err(RegistryError::Refused {
                            key: descriptor.key.to_owned(),
                            reason: format!(
                                "FFT size {n} requires {required} bytes, exceeding active {mode_label} memory budget ceiling of {ceiling} bytes"
                            ),
                        });
                    }
                }
            }
        }
        if descriptor.key == "actor_director_tag_search" {
            if let Some(raw) = value.as_text() {
                let parsed: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                    RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason: format!("actor_director_tag_search must be valid JSON: {e}"),
                    }
                })?;
                let map = parsed.as_object().ok_or_else(|| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "actor_director_tag_search must be a JSON object".to_owned(),
                })?;
                crate::actor_director_search_core::validate_defaults(map).map_err(|reason| {
                    RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason,
                    }
                })?;
            }
        }
        if let Some(field) = descriptor.key.strip_prefix("audials_autotag.") {
            crate::audials_autotag::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if descriptor.key == "delivery_presets" {
            let text = value.as_text().ok_or_else(|| RegistryError::Refused {
                key: descriptor.key.to_owned(),
                reason: "delivery_presets: saved defaults must be a JSON object string".into(),
            })?;
            crate::delivery_presets::validate_defaults_json(text).map_err(|reason| {
                RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                }
            })?;
        }
        if let Some(field) = descriptor.key.strip_prefix("delivery_presets.") {
            crate::delivery_presets::validate_default_field(field, value.to_json()).map_err(
                |reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                },
            )?;
        }
        if let Some(field) = descriptor.key.strip_prefix("intro_credits_markers.") {
            crate::intro_credits_markers::validate_default_field(field, value.to_json())
                .map_err(|reason| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason,
                })?;
        }
        if descriptor.rule == Rule::ComputeDevice {
            if let Some(requested) = value.as_text() {
                if !matches!(requested, "cpu" | "auto") {
                    let result = match &self.compute_devices {
                        Some(devices) => validate_compute_device(requested, devices),
                        None => {
                            let discovered = discover_compute_devices_for(requested);
                            validate_compute_device(requested, &discovered)
                        }
                    };
                    result.map_err(|reason| RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason,
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Put a value into a layer.
    ///
    /// A value that breaks the rule is refused with the reason and the layer
    /// is left as it was. The built-in default and the proposal layer are not
    /// layers that can be written: the default is where a setting starts, and
    /// a proposal is staged.
    pub fn set(
        &mut self,
        key: &str,
        value: SettingValue,
        origin: Origin,
    ) -> Result<(), RegistryError> {
        let descriptor = self
            .descriptor(key)
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })?;
        match origin {
            Origin::BuiltInDefault => {
                return Err(RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "the built-in default is where a setting starts; it is not a layer that can be written"
                        .into(),
                })
            }
            Origin::AiProposal => {
                return Err(RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "a proposal is staged for the user to look at; it is never written into a layer"
                        .into(),
                })
            }
            Origin::ModePreset if descriptor.key == MODE_KEY => {
                return Err(RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "the running mode cannot be set by a mode preset".into(),
                })
            }
            _ => {}
        }
        // Canonicalize renamed choices before validation so legacy saved or
        // scripted names stay readable while never surviving a round trip.
        let value = canonicalize_setting_value(descriptor.key, value);
        self.check_value(descriptor, &value)?;
        if !descriptor.visible_modes.contains(&self.mode()) {
            let owner = descriptor
                .visible_modes
                .iter()
                .copied()
                .find(|m| *m != self.mode())
                .unwrap_or(Mode::Standard);
            return Err(RegistryError::WrongMode {
                key: descriptor.key.to_owned(),
                mode: owner,
            });
        }
        if key == "replay.retention_seconds" {
            let secs = value.as_int().unwrap_or(0);
            let ms = secs
                .checked_mul(1000)
                .and_then(|ms| i64::try_from(ms).ok())
                .ok_or_else(|| RegistryError::Refused {
                    key: descriptor.key.to_owned(),
                    reason: "replay retention overflows milliseconds".into(),
                })?;
            self.write_layer("replay.retention_seconds", SettingValue::Int(secs), origin);
            self.write_layer("replay.retention_ms", SettingValue::Int(i128::from(ms)), origin);
            return Ok(());
        }
        if key == "replay.retention_ms" {
            let ms = value.as_int().unwrap_or(0);
            let secs = ((ms - 1) / 1000) + 1;
            self.write_layer("replay.retention_ms", SettingValue::Int(ms), origin);
            self.write_layer("replay.retention_seconds", SettingValue::Int(secs), origin);
            return Ok(());
        }
        if key == "playback_preview_thumbnails.sheet_index_name" {
            if let (Some(candidate), Ok(existing)) = (
                value.as_text().map(str::trim),
                self.get("playback_preview_thumbnails.index_name"),
            ) {
                if existing
                    .as_text()
                    .map(str::trim)
                    .is_some_and(|other| other.eq_ignore_ascii_case(candidate))
                {
                    return Err(RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason: format!(
                            "sheet_index_name ('{candidate}') must differ from index_name so exporting does not overwrite the preview index"
                        ),
                    });
                }
            }
        }
        if key == "playback_preview_thumbnails.index_name" {
            if let (Some(candidate), Ok(existing)) = (
                value.as_text().map(str::trim),
                self.get("playback_preview_thumbnails.sheet_index_name"),
            ) {
                if existing
                    .as_text()
                    .map(str::trim)
                    .is_some_and(|other| other.eq_ignore_ascii_case(candidate))
                {
                    return Err(RegistryError::Refused {
                        key: descriptor.key.to_owned(),
                        reason: format!(
                            "index_name ('{candidate}') must differ from sheet_index_name so exporting does not overwrite the preview index"
                        ),
                    });
                }
            }
        }
        self.write_layer(key, value, origin);
        Ok(())
    }

    /// Put a value into a layer without the check on the running mode. A
    /// saved document holds the values of every mode, so it is read back the
    /// way it was written.
    fn write_layer(&mut self, key: &str, value: SettingValue, origin: Origin) {
        match origin {
            Origin::Profile => {
                self.profile.insert(key.to_owned(), value);
            }
            Origin::ModePreset => {
                self.presets
                    .entry(self.mode())
                    .or_default()
                    .insert(key.to_owned(), value);
            }
            Origin::DeterministicRecommendation => {
                self.recommendations.insert(key.to_owned(), value);
            }
            Origin::UserOverride => {
                self.overrides.insert(key.to_owned(), value);
            }
            Origin::CliOrServeSession => {
                self.session.insert(key.to_owned(), value);
            }
            Origin::BuiltInDefault | Origin::AiProposal => {}
        }
    }

    /// Remove a key from one writable layer so a replacement in another layer
    /// takes effect cleanly without stale shadowing.
    pub fn clear_layer(&mut self, origin: Origin, key: &str) {
        match origin {
            Origin::Profile => {
                self.profile.remove(key);
            }
            Origin::ModePreset => {
                if let Some(preset) = self.presets.get_mut(&self.mode()) {
                    preset.remove(key);
                }
            }
            Origin::DeterministicRecommendation => {
                self.recommendations.remove(key);
            }
            Origin::AiProposal => {
                self.proposals.remove(key);
            }
            Origin::UserOverride => {
                self.overrides.remove(key);
            }
            Origin::CliOrServeSession => {
                self.session.remove(key);
            }
            Origin::BuiltInDefault => {}
        }
    }

    /// The value the user chose.
    pub fn set_user(&mut self, key: &str, value: SettingValue) -> Result<(), RegistryError> {
        self.set(key, value, Origin::UserOverride)
    }

    /// The value the command line or a served session set.
    pub fn set_session(&mut self, key: &str, value: SettingValue) -> Result<(), RegistryError> {
        self.set(key, value, Origin::CliOrServeSession)
    }

    /// The value a saved profile holds.
    pub fn set_profile(&mut self, key: &str, value: SettingValue) -> Result<(), RegistryError> {
        self.set(key, value, Origin::Profile)
    }

    /// The value the program worked out for itself.
    pub fn set_recommendation(
        &mut self,
        key: &str,
        value: SettingValue,
    ) -> Result<(), RegistryError> {
        self.set(key, value, Origin::DeterministicRecommendation)
    }

    /// Read a saved profile into the registry, replacing the one it holds.
    ///
    /// The values of a saved profile are written into the profile layer, so
    /// they sit below the preset of the running mode and above the built-in
    /// default. A profile that cannot be read leaves the one the registry
    /// holds as it was.
    pub fn load_profile(
        &mut self,
        values: &BTreeMap<String, SettingValue>,
    ) -> Result<(), RegistryError> {
        let mut profile = BTreeMap::new();
        for (key, value) in values {
            let descriptor = self
                .descriptor(key)
                .ok_or_else(|| RegistryError::UnknownKey {
                    key: key.clone(),
                })?;
            let value = canonicalize_setting_value(descriptor.key, value.clone());
            self.check_value(descriptor, &value)?;
            profile.insert(key.clone(), value);
        }
        self.profile = profile;
        Ok(())
    }

    /// Whether the assistant may propose anything.
    pub fn assistant_enabled(&self) -> bool {
        self.effective(ASSISTANT_KEY)
            .and_then(|(value, _)| value.as_bool())
            .unwrap_or(false)
    }

    /// Stage a proposal for the user to look at.
    ///
    /// A proposal never changes the value the program runs with. It is
    /// refused while the assistant is switched off, and it becomes a value
    /// only when the user accepts it.
    pub fn stage_ai_proposal(
        &mut self,
        key: &str,
        value: SettingValue,
    ) -> Result<(), RegistryError> {
        let descriptor = self
            .descriptor(key)
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })?;
        if !self.assistant_enabled() {
            return Err(RegistryError::AssistantOff {
                key: descriptor.key.to_owned(),
            });
        }
        let value = canonicalize_setting_value(descriptor.key, value);
        self.check_value(descriptor, &value)?;
        self.proposals.insert(key.to_owned(), value);
        Ok(())
    }

    /// The proposals waiting for the user.
    pub fn staged_proposals(&self) -> &BTreeMap<String, SettingValue> {
        &self.proposals
    }

    /// Accept a staged proposal. It becomes a user override, so it is the
    /// value the program runs with from then on.
    pub fn accept_ai_proposal(&mut self, key: &str) -> Result<(), RegistryError> {
        let value = self
            .proposals
            .get(key)
            .cloned()
            .ok_or_else(|| RegistryError::NoProposal {
                key: key.to_owned(),
            })?;
        let descriptor = self
            .descriptor(key)
            .ok_or_else(|| RegistryError::UnknownKey {
                key: key.to_owned(),
            })?;
        if !descriptor.visible_modes.contains(&self.mode()) {
            let owner = descriptor
                .visible_modes
                .iter()
                .copied()
                .find(|m| *m != self.mode())
                .unwrap_or(Mode::Standard);
            return Err(RegistryError::WrongMode {
                key: descriptor.key.to_owned(),
                mode: owner,
            });
        }
        self.proposals.remove(key);
        self.overrides.insert(key.to_owned(), value);
        Ok(())
    }

    /// Drop a staged proposal.
    pub fn discard_ai_proposal(&mut self, key: &str) -> Result<(), RegistryError> {
        self.proposals.remove(key);
        Ok(())
    }

    /// Check the registry against the rules it has to hold.
    ///
    /// The audit reports a setting no reader reads, a ceiling the program
    /// invented, a default that breaks its own rule, a key that is
    /// registered twice and a layer that holds a key the inventory does not
    /// know.
    pub fn audit(&self) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for d in &self.descriptors {
            *counts.entry(d.key).or_insert(0) += 1;
            if d.reader_count == 0 {
                findings.push(AuditFinding {
                    key: d.key.to_owned(),
                    reason: "no reader reads this setting".to_owned(),
                });
            }
            if let UpperBound::Artificial { .. } = d.upper_bound {
                findings.push(AuditFinding {
                    key: d.key.to_owned(),
                    reason: "this setting carries a ceiling the program invented".to_owned(),
                });
            }
            if let Err(reason) = validate_descriptor_value(d, &d.default) {
                findings.push(AuditFinding {
                    key: d.key.to_owned(),
                    reason: format!("the built-in default breaks the rule: {reason}"),
                });
            }
            if let Some(field) = d.key.strip_prefix("audio_track_splitter.") {
                if let Err(reason) =
                    crate::audio_track_splitter::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("audio_stem_separation.") {
                if let Err(reason) =
                    crate::audio_stem_separation::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("music_video_rip.") {
                if let Err(reason) =
                    crate::music_video_rip::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("audio_ducking.") {
                if let Err(reason) =
                    crate::audio_ducking::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("spectral_audio_editor.") {
                if let Err(reason) =
                    crate::spectral_editor_defaults::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("cd_rip.") {
                if let Err(reason) =
                    crate::cd_rip::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("premiere_ingest.") {
                if let Err(reason) =
                    crate::premiere_ingest::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("frame_interpolation.") {
                if let Err(reason) =
                    crate::frame_interpolation::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("audials_autotag.") {
                if let Err(reason) =
                    crate::audials_autotag::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if let Some(field) = d.key.strip_prefix("intro_credits_markers.") {
                if let Err(reason) =
                    crate::intro_credits_markers::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
            if d.key == "delivery_presets" {
                match d.default.as_text() {
                    Some(text) => {
                        if let Err(reason) = crate::delivery_presets::validate_defaults_json(text) {
                            findings.push(AuditFinding {
                                key: d.key.to_owned(),
                                reason: format!("the built-in default breaks the rule: {reason}"),
                            });
                        }
                    }
                    None => findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: "the built-in default breaks the rule: expected text".to_owned(),
                    }),
                }
            }
            if let Some(field) = d.key.strip_prefix("delivery_presets.") {
                if let Err(reason) =
                    crate::delivery_presets::validate_default_field(field, d.default.to_json())
                {
                    findings.push(AuditFinding {
                        key: d.key.to_owned(),
                        reason: format!("the built-in default breaks the rule: {reason}"),
                    });
                }
            }
        }
        for (key, count) in counts {
            if count > 1 {
                findings.push(AuditFinding {
                    key: key.to_owned(),
                    reason: format!("the setting is registered {count} times"),
                });
            }
        }
        let mut layers: Vec<(String, &BTreeMap<String, SettingValue>)> = vec![
            ("profile".to_owned(), &self.profile),
            ("recommendation".to_owned(), &self.recommendations),
            ("proposal".to_owned(), &self.proposals),
            ("override".to_owned(), &self.overrides),
            ("session".to_owned(), &self.session),
        ];
        for (mode, preset) in &self.presets {
            layers.push((format!("the {} mode preset", mode.label()), preset));
        }
        for (label, layer) in layers {
            for (key, value) in layer {
                match self.descriptor(key) {
                    None => findings.push(AuditFinding {
                        key: key.clone(),
                        reason: format!("the {label} layer holds a setting the inventory does not know"),
                    }),
                    Some(d) => {
                        if value.kind() != d.kind {
                            findings.push(AuditFinding {
                                key: key.clone(),
                                reason: format!(
                                    "the {label} layer holds a {} where a {} belongs",
                                    value.kind().label(),
                                    d.kind.label()
                                ),
                            });
                        }
                        if let Err(reason) = validate_persisted_descriptor_value(d, value) {
                            findings.push(AuditFinding {
                                key: key.clone(),
                                reason: format!("the {label} layer breaks the rule: {reason}"),
                            });
                        }
                        if let Some(field) = d.key.strip_prefix("audio_track_splitter.") {
                            if let Err(reason) = crate::audio_track_splitter::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("audio_stem_separation.") {
                            if let Err(reason) = crate::audio_stem_separation::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("music_video_rip.") {
                            if let Err(reason) =
                                crate::music_video_rip::validate_default_field(field, value.to_json())
                            {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("audio_ducking.") {
                            if let Err(reason) = crate::audio_ducking::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if d.key == "delivery_presets" {
                            if let Some(text) = value.as_text() {
                                if let Err(reason) =
                                    crate::delivery_presets::validate_defaults_json(text)
                                {
                                    findings.push(AuditFinding {
                                        key: key.clone(),
                                        reason: format!(
                                            "the {label} layer breaks the rule: {reason}"
                                        ),
                                    });
                                }
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("delivery_presets.") {
                            if let Err(reason) = crate::delivery_presets::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("spectral_audio_editor.") {
                            if let Err(reason) = crate::spectral_editor_defaults::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("cd_rip.") {
                            if let Err(reason) =
                                crate::cd_rip::validate_default_field(field, value.to_json())
                            {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("premiere_ingest.") {
                            if let Err(reason) = crate::premiere_ingest::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("audials_autotag.") {
                            if let Err(reason) = crate::audials_autotag::validate_default_field(
                                field,
                                value.to_json(),
                            ) {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                        if let Some(field) = d.key.strip_prefix("intro_credits_markers.") {
                            if let Err(reason) =
                                crate::intro_credits_markers::validate_default_field(
                                    field,
                                    value.to_json(),
                                )
                            {
                                findings.push(AuditFinding {
                                    key: key.clone(),
                                    reason: format!("the {label} layer breaks the rule: {reason}"),
                                });
                            }
                        }
                    }
                }
            }
        }
        findings
    }

    /// The document the registry saves.
    ///
    /// The document holds the running mode, the saved profile, the user
    /// overrides and the staged proposals. The session and the
    /// recommendations belong to the run and are not saved, and nothing about
    /// the person or the machine is written.
    pub fn to_json(&self) -> Value {
        let mut document = Map::new();
        document.insert("mode".to_owned(), json!(self.mode().key()));
        document.insert("profile".to_owned(), layer_to_json(&self.profile));
        document.insert("overrides".to_owned(), layer_to_json(&self.overrides));
        document.insert("proposals".to_owned(), layer_to_json(&self.proposals));
        Value::Object(document)
    }

    /// The document the registry saves, as text.
    pub fn to_json_string(&self) -> String {
        self.to_json().to_string()
    }

    /// Read a registry from a document.
    pub fn from_json(text: &str) -> Result<Self, RegistryError> {
        let document: Value = serde_json::from_str(text).map_err(|e| RegistryError::Malformed {
            reason: e.to_string(),
        })?;
        Self::from_json_value(&document)
    }

    /// Read a registry from a document.
    pub fn from_json_value(document: &Value) -> Result<Self, RegistryError> {
        Self::from_json_value_with_devices(document, None)
    }

    /// Read a registry from a document using an already-discovered compute
    /// device inventory for `enc.device` validation.
    pub fn from_json_value_with_devices(
        document: &Value,
        compute_devices: Option<Vec<ComputeDevice>>,
    ) -> Result<Self, RegistryError> {
        const ALLOWED_TOP_LEVEL: &[&str] = &[
            "mode",
            "capture_mode",
            "adv.capture_mode",
            "profile",
            "overrides",
            "proposals",
        ];
        let object = document
            .as_object()
            .ok_or_else(|| RegistryError::Malformed {
                reason: "the document is not an object".to_owned(),
            })?;
        for key in object.keys() {
            if !ALLOWED_TOP_LEVEL.contains(&key.as_str()) {
                return Err(RegistryError::Malformed {
                    reason: format!("unknown settings document field {key:?}"),
                });
            }
        }
        let mut registry = SettingsRegistry::new();
        if let Some(devices) = compute_devices {
            registry.set_compute_devices(devices);
        }

        // The running mode. The earlier builds saved it under another name
        // and under another name for the professional mode; both are read
        // as the mode they named.
        let mode_text = object
            .get("mode")
            .or_else(|| object.get("capture_mode"))
            .or_else(|| object.get("adv.capture_mode"));
        if let Some(value) = mode_text {
            let text = value.as_str().ok_or_else(|| RegistryError::Malformed {
                reason: "the capture mode must be a name".to_owned(),
            })?;
            let mode = Mode::parse(text).ok_or_else(|| RegistryError::Malformed {
                reason: format!("the saved capture mode {text:?} is not a mode this program knows"),
            })?;
            registry.set_mode(mode);
        }

        for (section, origin) in [
            ("profile", Origin::Profile),
            ("overrides", Origin::UserOverride),
        ] {
            let Some(values) = object.get(section) else {
                continue;
            };
            let values = values.as_object().ok_or_else(|| RegistryError::Malformed {
                reason: format!("the {section} section must be an object"),
            })?;
            for (key, value) in values {
                let key = canonical_key(key);
                let descriptor = registry
                    .descriptor(key)
                    .ok_or_else(|| RegistryError::UnknownKey {
                        key: key.to_owned(),
                    })?;
                // Retired encoder labels are accepted only while reading saved state.
                let migrated;
                let value = match (descriptor.key, value.as_str()) {
                    ("output.video_encoder", Some("dnx_hd" | "dnx_hr")) => {
                        migrated = Value::from(if value == "dnx_hd" { "vc3_hd" } else { "vc3_hr" });
                        &migrated
                    }
                    _ => value,
                };
                let parsed = canonicalize_setting_value(
                    descriptor.key,
                    setting_value_from_json(descriptor.key, value, descriptor.kind)?,
                );
                registry.check_persisted_value(descriptor, &parsed)?;
                registry.write_layer(key, parsed, origin);
            }
            if values.contains_key("replay.retention_seconds")
                && !values.contains_key("replay.retention_ms")
            {
                if let Some(secs) = values
                    .get("replay.retention_seconds")
                    .and_then(Value::as_i64)
                {
                    let ms = secs.checked_mul(1000).ok_or_else(|| RegistryError::Refused {
                        key: "replay.retention_seconds".to_owned(),
                        reason: "replay retention overflows milliseconds".into(),
                    })?;
                    registry.write_layer(
                        "replay.retention_ms",
                        SettingValue::Int(i128::from(ms)),
                        origin,
                    );
                }
            } else if values.contains_key("replay.retention_ms")
                && !values.contains_key("replay.retention_seconds")
            {
                if let Some(ms) = values.get("replay.retention_ms").and_then(Value::as_i64) {
                    let secs = ((ms - 1) / 1000) + 1;
                    registry.write_layer(
                        "replay.retention_seconds",
                        SettingValue::Int(i128::from(secs)),
                        origin,
                    );
                }
            }
        }

        if let Some(values) = object.get("proposals") {
            let values = values.as_object().ok_or_else(|| RegistryError::Malformed {
                reason: "the proposals section must be an object".to_owned(),
            })?;
            for (key, value) in values {
                let key = canonical_key(key);
                let descriptor = registry
                    .descriptor(key)
                    .ok_or_else(|| RegistryError::UnknownKey {
                        key: key.to_owned(),
                    })?;
                let parsed = canonicalize_setting_value(
                    descriptor.key,
                    setting_value_from_json(descriptor.key, value, descriptor.kind)?,
                );
                registry.check_persisted_value(descriptor, &parsed)?;
                registry.proposals.insert(key.to_owned(), parsed);
            }
        }

        Ok(registry)
    }

    /// Read a registry from a file.
    pub fn load_file(path: &Path) -> Result<Self, RegistryError> {
        let text = std::fs::read_to_string(path).map_err(|e| RegistryError::Io {
            reason: e.to_string(),
        })?;
        Self::from_json(&text)
    }

    /// Write the registry to a file.
    pub fn save_file(&self, path: &Path) -> Result<(), RegistryError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| RegistryError::Io {
                    reason: e.to_string(),
                })?;
            }
        }
        std::fs::write(path, self.to_json_string()).map_err(|e| RegistryError::Io {
            reason: e.to_string(),
        })
    }
}

/// The JSON of one layer.
fn layer_to_json(layer: &BTreeMap<String, SettingValue>) -> Value {
    let mut object = Map::new();
    for (key, value) in layer {
        if key == MODE_KEY {
            continue;
        }
        object.insert(key.clone(), value.to_json());
    }
    Value::Object(object)
}

// ---------------------------------------------------------------------------
// The command line and the request surface
// ---------------------------------------------------------------------------

/// What the command line asked for and what the registry answered.
#[derive(Clone, Debug)]
pub enum CliOutcome {
    /// Every setting, with the value it holds and where it came from.
    Described(Vec<SettingView>),
    /// One setting.
    Got(SettingView),
    /// One setting, after it was set.
    Set(SettingView),
    /// The request was refused.
    Failed(String),
}

fn custom_restore_presets_path() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("DISC_LIBRARY_DATA") {
        if !dir.is_empty() {
            return Some(std::path::PathBuf::from(dir).join("restore-presets.json"));
        }
    }
    #[cfg(target_os = "linux")]
    let default_dir = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| std::path::PathBuf::from(h).join(".local/share"))
        })?
        .join("DiscLibrary");
    #[cfg(windows)]
    let default_dir = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("DiscLibrary");
    #[cfg(not(any(target_os = "linux", windows)))]
    let default_dir = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|h| std::path::PathBuf::from(h).join(".local/share"))?
        .join("DiscLibrary");
    if let Ok(text) = std::fs::read_to_string(default_dir.join("settings")) {
        for line in text.lines().skip(16) {
            if let Some(custom_dir) = line.strip_prefix("adv.data_dir=") {
                let trimmed = custom_dir.trim();
                if !trimmed.is_empty() {
                    return Some(std::path::PathBuf::from(trimmed).join("restore-presets.json"));
                }
            }
        }
    }
    Some(default_dir.join("restore-presets.json"))
}

/// Syntactic rule for custom restoration preset slugs:
/// `^[a-z0-9][a-z0-9_-]{0,63}$`.
fn is_valid_restore_preset_slug(id: &str) -> bool {
    if id.is_empty() || id.len() > 64 {
        return false;
    }
    let bytes = id.as_bytes();
    (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn custom_restore_preset_exists(id: &str) -> bool {
    if !is_valid_restore_preset_slug(id) {
        return false;
    }
    let Some(path) = custom_restore_presets_path() else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return false;
    };
    let Ok(doc) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let Some(list) = doc
        .get("presets")
        .and_then(Value::as_array)
        .or_else(|| doc.as_array())
    else {
        return false;
    };
    list.iter().any(|entry| {
        entry
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|saved_id| saved_id == id)
    })
}

/// Validate an already-persisted setting value read from `studio.json`.
///
/// For `restore_presets.default_preset`, accepts built-in catalog ids and any
/// syntactically valid custom preset slug (`^[a-z0-9][a-z0-9_-]{0,63}$`) so a
/// removed or relocated `restore-presets.json` entry stays local to
/// `restore_presets` instead of failing global settings loads.
pub fn validate_persisted_descriptor_value(
    descriptor: &SettingDescriptor,
    value: &SettingValue,
) -> Result<(), String> {
    if descriptor.key == "restore_presets.default_preset" {
        if descriptor.rule.check(descriptor.kind, value).is_ok() {
            return Ok(());
        }
        if value
            .as_text()
            .is_some_and(is_valid_restore_preset_slug)
        {
            return Ok(());
        }
        return descriptor.rule.check(descriptor.kind, value);
    }
    validate_descriptor_value(descriptor, value)
}

/// A saved effect cannot select media, start playback or authorize replacement.
pub fn validate_bitcrusher_defaults(fields: &Map<String, Value>) -> Result<(), String> {
    for (key, value) in fields {
        let valid = match key.as_str() {
            // Binary quantization minimum is 1 bit (2 levels); no artificial upper cap.
            "bit_depth" => value.as_f64().is_some_and(|x| x.is_finite() && x >= 1.0),
            // Decimation holds at least 1 source frame per capture.
            "rate_divisor" => value.as_f64().is_some_and(|x| x.is_finite() && x >= 1.0),
            // 0 uses rate_divisor; positive Hz specifies target decimation rate.
            "downsample_hz" | "hp_cutoff_hz" | "lp_cutoff_hz" => {
                value.as_f64().is_some_and(|x| x.is_finite() && x >= 0.0)
            }
            // Normalized unit-interval controls [0, 1].
            "mix" | "smooth" | "scale" | "jitter" => {
                value.as_f64().is_some_and(|x| x.is_finite() && (0.0..=1.0).contains(&x))
            }
            // Decibel gain ratio 10^(dB / 20) must be finite; no arbitrary dB clamp.
            "in_gain_db" | "out_gain_db" => {
                value.as_f64().is_some_and(|x| x.is_finite() && 10.0_f64.powf(x / 20.0).is_finite())
            }
            "dither" => value.as_str().is_some_and(|x| disc_library::audio_bitcrusher::Dither::parse(x).is_ok()),
            "low_bit_mode" => value.as_str().is_some_and(|x| disc_library::audio_bitcrusher::LowBitMode::parse(x).is_ok()),
            "bit_op" => value.as_str().is_some_and(|x| disc_library::audio_bitcrusher::BitOp::parse(x).is_ok()),
            "bit_mask" | "seed" => value.is_u64(),
            "bit_copy_source" | "bitrate_kbps" => value.as_u64().is_some_and(|x| u32::try_from(x).is_ok()),
            "hardware" => value.is_boolean(),
            "workers" | "buffer_frames" => value.as_u64().is_some_and(|x| usize::try_from(x).is_ok()),
            "resource_mode" => value.as_str().is_some_and(|x| x == "auto" || crate::memory_budget::ResourceMode::parse_strict(x).is_some()),
            _ => return Err(format!("Cannot save audio_bitcrusher field {key:?}")),
        };
        if !valid {
            return Err(format!("Invalid audio_bitcrusher field {key:?}"));
        }
    }
    Ok(())
}

/// Resolve the same pitch controls for a partial saved preset or a render.
/// Paths and permission to replace an existing file apply only to one run.
pub fn vibrato_config(
    fields: &Map<String, Value>,
    saved: bool,
) -> Result<disc_library::audio_vibrato::Config, String> {
    use disc_library::audio_vibrato::{Config, Waveform};
    let mut config = Config::default();
    for (key, value) in fields {
        let number = || value.as_f64().ok_or_else(|| format!("Invalid {key}"));
        match key.as_str() {
            "waveform" => config.waveform = match value.as_str() {
                Some("sine") => Waveform::Sine,
                Some("triangle") => Waveform::Triangle,
                Some("smoothed_square") => Waveform::SmoothedSquare,
                _ => return Err("Invalid vibrato waveform".into()),
            },
            "rate_hz" => config.rate_hz = number()?,
            "depth_cents" => config.depth_cents = number()?,
            "phase_deg" => config.phase_deg = number()?,
            "fade_in_ms" => config.fade_in_ms = number()?,
            "stereo_offset_deg" => config.stereo_offset_deg = number()?,
            "mix" => config.mix = number()?,
            "square_smoothing" => config.square_smoothing = number()?,
            "track" | "buffer_frames" | "workers" if value.as_u64().is_some() => {}
            "bitrate_kbps" if value.as_u64().is_some_and(|n| u32::try_from(n).is_ok()) => {}
            "resource_mode" if matches!(value.as_str(), Some("auto" | "standard" | "performance" | "yolo")) => {}
            "format" if value.as_str().is_some_and(|s| disc_library::audio_codecs::FORMAT_CHOICES.contains(&s)) => {}
            "overwrite" if value == false || (!saved && value == true) => {}
            "source" | "output" if !saved && value.is_string() => {}
            "source" | "output" | "overwrite" if saved => {
                return Err(format!("Specify {key} for the individual vibrato render"));
            }
            _ => return Err(format!("Invalid vibrato field {key}")),
        }
    }
    config.validate()?;
    Ok(config)
}

/// Validate a parsed setting value against its descriptor rule and any
/// key-specific bounds (such as `restore_presets.target_height` and
/// user-authored custom presets for `restore_presets.default_preset`).
pub fn validate_descriptor_value(
    descriptor: &SettingDescriptor,
    value: &SettingValue,
) -> Result<(), String> {
    if descriptor.key == "restore_presets.default_preset" {
        if descriptor.rule.check(descriptor.kind, value).is_ok() {
            return Ok(());
        }
        if let Some(text) = value.as_text() {
            if custom_restore_preset_exists(text) {
                return Ok(());
            }
        }
        return descriptor.rule.check(descriptor.kind, value);
    }
    descriptor.rule.check(descriptor.kind, value)?;
    if descriptor.key == "audio_bitcrusher" {
        let values = serde_json::from_str::<Map<String, Value>>(value.as_text().unwrap_or_default())
            .map_err(|e| format!("Invalid bitcrusher settings: {e}"))?;
        validate_bitcrusher_defaults(&values)?;
    }
    if descriptor.key == "audio_vibrato" {
        let fields = serde_json::from_str(value.as_text().ok_or("Expected vibrato settings")?)
            .map_err(|e| format!("Invalid vibrato settings: {e}"))?;
        vibrato_config(&fields, true)?;
    }
    match descriptor.key {
        "job_notifications.quiet_start" | "job_notifications.quiet_end" => {
            disc_library::job_notifications::minute_of_day(value.as_text().unwrap_or_default())?;
        }
        "job_notifications.bus_timeout_ms" if value.as_u64().is_none() => {
            return Err("Desktop bus timeout must fit in an unsigned millisecond count".into());
        }
        "job_notifications" => {
            let raw = value.as_text().ok_or("Expected notification settings")?;
            let settings = serde_json::from_str(raw).map_err(|e| e.to_string())?;
            disc_library::job_notifications::Preferences::parse(settings)?;
        }
        _ => {}
    }
    if descriptor.key == "audio_fingerprint.audio_track" {
        FingerprintTrack::parse(&value.to_json())?;
    }
    if descriptor.key == "audio_tremolo" {
        let fields: serde_json::Map<String, Value> =
            serde_json::from_str(value.as_text().ok_or("Expected tremolo preferences")?)
                .map_err(|e| format!("Invalid tremolo preferences: {e}"))?;
        for (key, v) in fields {
            let valid = match key.as_str() {
                "mode" => matches!(v.as_str(), Some("tremolo" | "auto_pan")),
                "waveform" => matches!(v.as_str(), Some("sine" | "triangle" | "smoothed_square")),
                "rate_hz" => v.as_f64().is_some_and(|x| x > 0.0),
                "phase_deg" | "stereo_offset_deg" => v.as_f64().is_some_and(f64::is_finite),
                "depth" | "mix" => v.as_f64().is_some_and(|x| (0.0..=1.0).contains(&x)),
                "square_smoothing" => v.as_f64().is_some_and(|x| x > 0.0 && x <= 0.5),
                "workers" | "buffer_frames" => v.as_u64().is_some_and(|x| usize::try_from(x).is_ok()),
                "bitrate_kbps" => v.as_u64().is_some_and(|x| u32::try_from(x).is_ok()),
                "format" => v.as_str().is_some_and(|s| disc_library::audio_codecs::FORMAT_CHOICES.contains(&s)),
                "resource_mode" => matches!(v.as_str(), Some("auto" | "standard" | "performance" | "yolo")),
                _ => return Err(format!("Cannot save {key} as a tremolo preference")),
            };
            if !valid {
                return Err(format!("Invalid tremolo preference {key}"));
            }
        }
    }
    if descriptor.key == "video.transition_color" {
        let hex = value.as_text().unwrap_or_default();
        let hex = hex.strip_prefix('#').unwrap_or(hex);
        if !matches!(hex.len(), 6 | 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Fade color must be RRGGBB or RRGGBBAA".into());
        }
    }
    if descriptor.key == "bmp_sequence.bit_depth" && !matches!(value.as_int(), Some(24 | 32)) {
        return Err("bmp_sequence.bit_depth must be 24 or 32".into());
    }
    if descriptor.key == "capture.per_app_audio_bit_depth" && !matches!(value.as_int(), Some(16 | 24 | 32)) {
        return Err("PCM bit depth must be 16, 24 or 32".into());
    }
    if descriptor.key == "capture.app_audio_inputs" {
        disc_library::studio_audio_mixer::application_inputs(value.as_text().ok_or("Expected a track list")?)?;
    }
    if descriptor.key == "cap.pro.sdi_input_format" {
        let raw = value.as_text().ok_or("Expected an SDI input format string")?;
        disc_library::sdi_config::SdiInputFormat::parse(raw)?;
    }
    if descriptor.key == "cap.pro.sdi_audio_channels" {
        let raw = value.as_text().ok_or("Expected an SDI audio channel selection")?;
        disc_library::sdi_config::SdiAudioChannelSelection::parse(raw)?;
    }
    if descriptor.key == "audio_visualization.fft_size" {
        let n = value.as_int().ok_or("Expected an FFT size")?;
        if n < 64 || !(n as u64).is_power_of_two() {
            return Err("Choose an FFT size that is a power of two of at least 64".into());
        }
    }
    if matches!(descriptor.key, "slideshow.width" | "slideshow.height") {
        let edge = value.as_int().ok_or("Expected a movie dimension")?;
        if edge != 0 && (edge < 16 || edge % 2 != 0) {
            return Err("Choose an even movie dimension of at least 16 or zero for Auto".into());
        }
    }
    if descriptor.key == "enc.target_height" {
        let height = value.as_int().unwrap_or(-1);
        if height != 0 && !(16..=4320).contains(&height) {
            return Err("enc.target_height must be 0 or an even height between 16 and 4320".into());
        }
    }
    if descriptor.key == "restore_presets.target_height" {
        let height = value.as_int().unwrap_or(-1);
        if height != 0 && !(16..=4320).contains(&height) {
            return Err("restore_presets target_height must be 0 or between 16 and 4320".into());
        }
    }
    if descriptor.key == "dds_sequence.prefix" {
        let prefix = value.as_text().ok_or("dds_sequence.prefix must be text")?;
        if prefix.contains('/')
            || prefix.contains('\\')
            || prefix.contains(':')
            || prefix.contains('\0')
            || prefix.chars().any(char::is_control)
            || prefix.contains("..")
            || prefix == "."
        {
            return Err(format!(
                "dds_sequence.prefix must be a plain file name prefix without path separators, drive prefixes, control characters, or '..' traversal, found {prefix:?}"
            ));
        }
    }
    if let Some(field) = descriptor.key.strip_prefix("premiere_ingest.") {
        crate::premiere_ingest::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = descriptor.key.strip_prefix("frame_interpolation.") {
        crate::frame_interpolation::validate_default_field(field, value.to_json())?;
    }
    Ok(())
}

/// Read a whole number from the text of a command line. A count that runs
/// past the signed 64-bit range is read as an unsigned number, so a value
/// that a rule refuses is refused by the rule and not by the parser.
fn parse_whole_number(text: &str) -> Result<SettingValue, String> {
    let trimmed = text.trim();
    if let Ok(value) = trimmed.parse::<i64>() {
        return Ok(SettingValue::Int(i128::from(value)));
    }
    trimmed
        .parse::<u64>()
        .map(|value| SettingValue::Int(i128::from(value)))
        .map_err(|_| "the value must be a whole number".to_owned())
}

/// Read a value from the text of a command line.
pub fn parse_text_value(kind: ValueType, text: &str) -> Result<SettingValue, String> {
    match kind {
        ValueType::Bool => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" | "1" => Ok(SettingValue::Bool(true)),
            "false" | "off" | "no" | "0" => Ok(SettingValue::Bool(false)),
            _ => Err("the value must be true or false".to_owned()),
        },
        ValueType::Int => parse_whole_number(text),
        ValueType::Float => text
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(SettingValue::Float)
            .ok_or_else(|| "the value must be a finite number".to_owned()),
        ValueType::Text => Ok(SettingValue::Text(text.to_owned())),
    }
}

/// Answer a command line about the settings.
///
/// The command line knows three requests: `--settings-describe` lists every
/// setting, `--settings-get` names one, and `--settings-set` writes one as
/// `name=value`.
pub fn cli_dispatch(args: &[String], registry: &mut SettingsRegistry) -> CliOutcome {
    let Some(request) = args.first() else {
        return CliOutcome::Failed(
            "the settings command line needs --settings-describe, --settings-get or --settings-set"
                .to_owned(),
        );
    };
    match request.as_str() {
        "--settings-describe" => {
            if let Some(extra) = args.get(1) {
                return CliOutcome::Failed(format!(
                    "Unexpected argument '{extra}' for --settings-describe"
                ));
            }
            CliOutcome::Described(registry.describe())
        }
        "--settings-get" => {
            let Some(key) = args.get(1) else {
                return CliOutcome::Failed("--settings-get needs the name of a setting".to_owned());
            };
            if let Some(extra) = args.get(2) {
                return CliOutcome::Failed(format!(
                    "Unexpected argument '{extra}' for --settings-get"
                ));
            }
            match registry.view(key) {
                Ok(view) => CliOutcome::Got(view),
                Err(e) => CliOutcome::Failed(e.to_string()),
            }
        }
        "--settings-set" => {
            let Some(pair) = args.get(1) else {
                return CliOutcome::Failed(
                    "--settings-set needs a setting and a value, written name=value".to_owned(),
                );
            };
            if let Some(extra) = args.get(2) {
                return CliOutcome::Failed(format!(
                    "Unexpected argument '{extra}' for --settings-set"
                ));
            }
            let Some((key, text)) = pair.split_once('=') else {
                return CliOutcome::Failed(
                    "--settings-set needs a setting and a value, written name=value".to_owned(),
                );
            };
            let Some(descriptor) = registry.descriptor(key) else {
                return CliOutcome::Failed(
                    RegistryError::UnknownKey {
                        key: key.to_owned(),
                    }
                    .to_string(),
                );
            };
            let value = match parse_text_value(descriptor.kind, text) {
                Ok(value) => value,
                Err(reason) => return CliOutcome::Failed(reason),
            };
            if let Err(e) = registry.set(key, value, Origin::CliOrServeSession) {
                return CliOutcome::Failed(e.to_string());
            }
            match registry.view(key) {
                Ok(view) => CliOutcome::Set(view),
                Err(e) => CliOutcome::Failed(e.to_string()),
            }
        }
        other => CliOutcome::Failed(format!(
            "the settings command line does not know {other:?}"
        )),
    }
}

/// The JSON one setting is described by.
pub fn view_to_json(view: &SettingView) -> Value {
    let mut obj = json!({
        "key": view.key,
        "label": view.label,
        "type": view.kind.label(),
        "unit": view.unit.label(),
        "default": view.default.to_json(),
        "value": view.value.to_json(),
        "origin": view.origin.label(),
        "modes": view.visible_modes.iter().map(|m| m.key()).collect::<Vec<_>>(),
        "visible": view.visible,
        "readers": view.reader_count,
    });
    if let Some(notice) = view.notice {
        if let Some(map) = obj.as_object_mut() {
            map.insert("notice".to_owned(), Value::String(notice.to_owned()));
        }
    }
    obj
}

/// Answer a request about the settings.
///
/// The request names a method and, where the method needs one, a key and a
/// value. The answer holds `ok` and either a result or the reason the
/// request was refused.
pub fn rpc_dispatch(registry: &mut SettingsRegistry, request: &str) -> String {
    let parsed: Value = match serde_json::from_str(request) {
        Ok(value) => value,
        Err(e) => return rpc_error(&format!("the request is not a settings request: {e}")),
    };
    let Some(object) = parsed.as_object() else {
        return rpc_error("the settings request must be a JSON object");
    };
    let Some(method) = object.get("method").and_then(|v| v.as_str()) else {
        return rpc_error("the settings request must name a method");
    };
    let allowed_fields: &[&str] = match method {
        "settings.describe" | "settings.audit" => &["method"],
        "settings.get" | "settings.accept" => &["method", "key"],
        "settings.set" | "settings.propose" => &["method", "key", "value"],
        other => {
            return rpc_error(&format!("the settings request does not know {other:?}"));
        }
    };
    for field in object.keys() {
        if !allowed_fields.contains(&field.as_str()) {
            return rpc_error(&format!("unknown settings request field {field:?}"));
        }
    }
    let require_key = || -> Result<&str, String> {
        match object.get("key") {
            Some(Value::String(text)) if !text.is_empty() => Ok(text.as_str()),
            Some(Value::String(_)) => Err("the settings request key cannot be empty".to_owned()),
            Some(_) => Err("the settings request key must be text".to_owned()),
            None => Err("the settings request needs a key".to_owned()),
        }
    };

    let result: Result<Value, String> = match method {
        "settings.describe" => Ok(json!(registry
            .describe()
            .iter()
            .map(view_to_json)
            .collect::<Vec<_>>())),
        "settings.get" => require_key().and_then(|key| {
            registry
                .view(key)
                .map(|view| view_to_json(&view))
                .map_err(|e| e.to_string())
        }),
        "settings.set" => (|| -> Result<Value, String> {
            let key = require_key()?;
            let kind = registry
                .descriptor(key)
                .map(|d| d.kind)
                .ok_or_else(|| RegistryError::UnknownKey { key: key.to_owned() }.to_string())?;
            let value = object
                .get("value")
                .ok_or_else(|| "the request needs a value".to_owned())?;
            let value = setting_value_from_json(key, value, kind).map_err(|e| e.to_string())?;
            registry
                .set(key, value, Origin::UserOverride)
                .map_err(|e| e.to_string())?;
            registry
                .view(key)
                .map(|view| view_to_json(&view))
                .map_err(|e| e.to_string())
        })(),
        "settings.propose" => (|| -> Result<Value, String> {
            let key = require_key()?;
            let kind = registry
                .descriptor(key)
                .map(|d| d.kind)
                .ok_or_else(|| RegistryError::UnknownKey { key: key.to_owned() }.to_string())?;
            let value = object
                .get("value")
                .ok_or_else(|| "the request needs a value".to_owned())?;
            let value = setting_value_from_json(key, value, kind).map_err(|e| e.to_string())?;
            registry
                .stage_ai_proposal(key, value)
                .map_err(|e| e.to_string())?;
            Ok(json!(key))
        })(),
        "settings.accept" => require_key().and_then(|key| {
            registry
                .accept_ai_proposal(key)
                .map(|_| json!(key))
                .map_err(|e| e.to_string())
        }),
        "settings.audit" => Ok(json!(registry
            .audit()
            .iter()
            .map(|f| json!({"key": f.key, "reason": f.reason}))
            .collect::<Vec<_>>())),
        _ => unreachable!(),
    };

    match result {
        Ok(value) => json!({"ok": true, "result": value}).to_string(),
        Err(reason) => rpc_error(&reason),
    }
}

/// The answer to a request that was refused.
fn rpc_error(reason: &str) -> String {
    json!({"ok": false, "error": reason}).to_string()
}

// Each command accepts the same JSON object locally and over the bridge.
// A saved partial object supplies defaults. Explicit request fields win.

/// The standing settings of the beat and tempo analyzer: the document the
/// operation starts from when a request names none of them, and the shape
/// [`crate::beat_analysis`] reads and validates.
pub const BEAT_ANALYSIS_DEFAULTS_JSON: &str = concat!(
    r#"{"beats_per_bar":4,"sensitivity":1.0,"split_format":"pcm16","split_mode":"beats","#,
    r#""tempo_change_tolerance_percent":5,"tempo_max_bpm":220,"tempo_min_bpm":40,"#,
    r#""tempo_window_seconds":5.0,"window_ms":46.0,"workers":0,"write_bpm_tag":false}"#
);

/// The standing thresholds of the scene-cut detector: the document the
/// operation starts from when a request names none of them, and the shape
/// [`crate::scene_cut`] reads and validates. The detector module re-exports
/// this as its own default document, so the two never drift apart.
pub const SCENE_CUT_DEFAULTS_JSON: &str = concat!(
    r#"{"adaptive_window":96,"bitrate_kbps":4000,"black_min_frames":1,"black_spread":8,"#,
    r#""black_threshold":16,"block_change_percent":35,"block_delta":8,"block_size":16,"#,
    r#""cut_gap_frames":12,"cut_margin_percent":250,"cut_mode":"segments","freeze_min_frames":2,"#,
    r#""freeze_threshold":1,"histogram_bins":64,"max_frames":0,"stream_copy":true,"workers":0}"#
);

pub const TARGET_QUALITY_DEFAULTS_JSON: &str = concat!(
    r#"{"target_quality":90.0,"min_qp":0,"max_qp":51,"qp_step":1,"shortfall":"fail","#,
    r#""keyframe_interval":48,"audio_kbps":192,"workers":0,"max_frames":0,"histogram_bins":64,"#,
    r#""block_size":16,"block_delta":8,"block_change_percent":35,"adaptive_window":96,"#,
    r#""cut_margin_percent":250,"cut_gap_frames":1,"hard_cut_percent":30}"#
);

/// The defaults a processing-extensions run carries when the caller names
/// none of them: every core, a thirty-second worker budget, a 25 frames per
/// second clock and a 16-frame generated test pattern. The action names what
/// the run does, so it travels with the request and is never a saved default.
pub const PROCESSING_EXTENSIONS_DEFAULTS_JSON: &str = concat!(
    r#"{"workers":0,"timeout_ms":30000,"frame_rate":25.0,"width":640,"#,
    r#""height":360,"frames":16,"pattern":"bars","overwrite":false}"#
);

pub const LIP_SYNC_DEFAULTS: &str = concat!(
    r#"{"mode":"drift","offset_mode":"auto","offset_ms":0.0,"drift_ppm":0.0,"target_ms":0.0,"#,
    r#""sensitivity":0.7,"max_offset_ms":1000.0,"step_ms":5.0,"window_ms":3000.0,"min_confidence":0.25,"#,
    r#""audio_track":0,"audio_codec":"auto","audio_bit_depth":"auto","audio_bitrate_kbps":0,"#,
    r#""segments":[],"speech_low_hz":100.0,"speech_high_hz":3800.0,"analysis_width":160,"#,
    r#""mouth_mode":"auto","mouth_x":0.3,"mouth_y":0.5,"mouth_width":0.4,"mouth_height":0.35,"#,
    r#""fade_ms":4.0,"grain_ms":40.0,"search_ms":8.0,"workers":0}"#
);

pub const OPERATIONS: &[(&str, &str, &str)] = &[
    (
        "combing_detection",
        "Combing and blended fields in video. Analyze source with an optional JSON report, or preview to an annotated MP4 or MOV output. Region coordinates are in source pixels. Zero width or height extends to the picture edge. Sensitivity and motion threshold range from 0 to 1.",
        r#"{"sensitivity":0.6,"motion_threshold":0.0,"artifacts":"both","min_pixels":8,"min_duration_ms":0,"tracking_radius":4,"region_x":0,"region_y":0,"region_width":0,"region_height":0,"outline_width":2,"workers":0}"#,
    ),
    (
        "teleprompter_overlay",
        "Teleprompter overlay: scroll a script over video, preview it, or display a live session. Start and status publish transparent frames. Render keeps all soundtracks and source timing unless a rate is selected. Cancel a render with a console interrupt or notifications/cancelled using the request ID (report, preview, render, start, pause, resume, restart, status, stop; source, output, text, script, session, action, font_size, line_spacing, speed, text_color, background_color, text_opacity, background_opacity, margin_left, margin_right, margin_top, margin_bottom, alignment, mirror, start_delay_ms, loop_script, at_ms, width, height, fps, fps_den, codec, container, bitrate_kbps, quality, duration_ms, workers, overwrite, yolo)",
        r##"{"font_size":6,"line_spacing":1.25,"speed":1.0,"text_color":"#FFFFFF","background_color":"#000000","text_opacity":1.0,"background_opacity":0.55,"margin_left":48,"margin_right":48,"margin_top":48,"margin_bottom":48,"alignment":"center","mirror":false,"start_delay_ms":0,"loop_script":false,"fps":0,"fps_den":1,"codec":"h264","container":"mp4","bitrate_kbps":8000}"##,
    ),
    (
        "silence_splitting",
        "Silence splitting for audio and video. Analyze source, split to an output folder, trim to a file, or export chapters to XML or JSON. Audio tracks start at 1. Workers 0 selects all available cores.",
        r#"{"threshold_db":-48.0,"min_silence_ms":500,"keep_silence_ms":100,"min_segment_ms":1000,"audio_track":1,"workers":0}"#,
    ),
    (
        "ad_breaks",
        "Recorded ad breaks and chapters (auto, analyze, export, chapters). Supply source, optional output, thresholds, reviewed cuts and markers.",
        "{}",
    ),
    (
        "photo_slideshow",
        "Photo slideshow movie from folder or ordered images (path and optional duration_ms), output and optional soundtrack",
        "{}",
    ),
    (
        "audio_visualization",
        "Audio visualization movie from a single- or multi-track sound source: waveform, spectrum bars, circular spectrum and scrolling spectrogram (source, output, optional background, title, show_title, colors, width, height, fps, denominator, fft_size, smoothing, frequency_scale, codec, container, rdd36_profile, h264_rate_control, h264_crf, h264_bitrate_kbps, audio_track_mode, audio_track, workers)",
        r#"{"width":0,"height":0,"fps":30,"denominator":1,"fft_size":2048,"smoothing":0.6,"frequency_scale":"log","colors":"default","show_title":true,"title":"","codec":"auto","container":"auto","rdd36_profile":"hq","h264_rate_control":"crf","h264_crf":18,"h264_bitrate_kbps":0,"audio_track_mode":"select","audio_track":1,"workers":0}"#,
    ),
    (
        "animated_gif",
        "Animated GIF export (action export or probe, source, output, start_ms, end_ms, frame_rate, width, height, fit, palette, palette_colors, palette_hex, palette_samples, dither, dither_matrix, dither_amount, loop_count, pixel_budget, workers, yolo)",
        "{}",
    ),
    ("dvd_nav", "Disc navigation and Play (source, output, title, chapter, angle, audio, optional subtitle). Menu picture (action menu_picture, source, PNG output, menu_title, menu_number, millis, zero-based button, state selected, activated or plain)", "{}"),
    (
        "timeline_edl",
        "Timeline cuts (text, fps, denominator, reel sources)",
        r#"{"fps":25,"denominator":1}"#,
    ),
    (
        "nested_sequences",
        "Nested sequences (sequences, root, placements, fps, denominator, reel sources)",
        r#"{"fps":25,"denominator":1}"#,
    ),
    (
        "video_filters",
        "Picture sharpening (amount, radius, threshold)",
        r#"{"amount":1,"radius":1,"threshold":0}"#,
    ),
    (
        "auto_reframe",
        "Reframe a picture to another shape while keeping the subject in view (source, output, aspect, fill, container, tracking speed, smoothing, safe margin, output dimensions, bitrate, blur radius, detector tuning, keyframes)",
        r#"{}"#,
    ),
    (
        "bonus_extras",
        "Find trailers, featurettes, behind-the-scenes, deleted scenes, interviews and bonus-disc titles, then save them beside the movie (action, source, output, movie, titles, folder, name_template, container, height, replace)",
        "{}",
    ),
    (
        "chroma_key",
        "Chroma, luma and spill keying (source, output, key_color, space, similarity, smoothness, choke, feather, preview, workers, bitrate_kbps)",
        "{}",
    ),
    (
        "halftone_print",
        "Halftone and print-style screen (source, output, cell_size, angle, angle_step, shape, mode, dither, dither_strength, intensity, ink, paper, black_generation, workers, accelerator, bitrate_kbps)",
        "{}",
    ),
    (
        "privacy_pixelation",
        "Privacy pixelation masks (source, output, regions with shape, place, size, rotation, feather, effect, block_size, blur_radius, color, invert, time ranges and keyframes, workers, accelerator, bitrate_kbps)",
        "{}",
    ),
    (
        "emboss_effect",
        "Directional relief cast over a picture or a clip (source, output, angle, strength, depth, contrast, blend, grayscale, keyframes, time_range_start, time_range_end, workers, bitrate_kbps)",
        "{}",
    ),
    (
        "oil_paint_effect",
        "Oil painting with multi-scale directional brush strokes, perceptual palette recolorization, impasto relief, and configurable JPEG quality and chroma sampling (source, output, brush_size, stroke_length, brush_layers, palette_colors, palette_strength, paint_relief, light_angle, detail, canvas_texture, canvas_grain, blend, directions, anisotropy, temporal_smoothing, spacing, seed, workers, accelerator, accelerator_min_edge, jpeg_quality, jpeg_subsampling, bitrate_kbps)",
        r#"{"jpeg_quality":92,"jpeg_subsampling":"444"}"#,
    ),
    (
        "posterize_effect",
        "Reduce every colour channel to a number of levels (source, output, levels, dither, strength, keyframes, start_seconds, end_seconds, workers, accelerator, bitrate_kbps)",
        "{}",
    ),
    (
        "kaleidoscope",
        "Kaleidoscope polar-mirror effect for photos and video (source, output, segments, center_x, center_y, rotation, source_rotation, zoom, blend, edge_mode, edge_color, sampling, keyframes, workers, bitrate_kbps)",
        "{}",
    ),
    (
        "tilt_shift",
        "Tilt-shift miniature effect for photos and video (source, output, position, angle, focus_width, transition_width, max_blur, saturation, contrast, preview_focus, preview_frame, keyframes, workers, bitrate_kbps)",
        "{}",
    ),
    (
        "motion_blur",
        "Directional, radial, zoom, and temporal motion blur with keyframe animation (source, output, mode, strength, angle, center_x, center_y, sample_quality, samples, shutter_angle, blend, temporal, temporal_frames, temporal_decay, keyframes, workers, max_cached_frames, bitrate_kbps)",
        "{}",
    ),
    (
        "bloom_effect",
        "Bloom on photos and video (source, output, threshold and softness in linear light, radius in pixels, intensity, tint #RRGGBB, blend from 0 to 1, workers with 0 for automatic)",
        r##"{"threshold":0.7,"softness":0.2,"radius":12.0,"intensity":1.0,"tint":"#ffffff","blend":1.0,"workers":0}"##,
    ),
    (
        "watercolor_effect",
        "Watercolour painting (source, output, wash_strength, edge_intensity, palette_detail, paper_texture, blend, paper_color, temporal_smooth, workers, bitrate_kbps)",
        "{}",
    ),
    ("capture_playbooks", "Recording playbook actions (text)", "{}"),
    ("transport_srt", "SRT live stream, ingest, send, receive or listen (action, role, bind, peer, timeout_ms)", "{}"),
    (
        "transport_rist",
        "RIST transport (Simple TR-06-1 and Main TR-06-2 with RTP, RTCP NACK retransmission, jitter buffer, GRE tunneling and AES-128/256 encryption)",
        "{}",
    ),
    (
        "multicam_sync",
        "Angle synchronization (second, max_lag, window, min_overlap)",
        "{}",
    ),
    (
        "studio_audio_mixer",
        "Track mixing (gain_db, eq_bands)",
        r#"{}"#,
    ),
    ("hotkey_macros", "Studio shortcuts (stroke, bindings or profile, macros, live connection)", "{}"),
    (
        "proxy_smartrender",
        "Proxy video and smart render (frame, source_rate, proxy_rate, source_den, proxy_den)",
        r#"{"source_rate":30,"proxy_rate":25,"source_den":1,"proxy_den":1}"#,
    ),
    (
        "time_remap",
        "Time remap (source or source_path, output, speed, direction, ramp_shape, speed_points, segments, interpolation, refinements, search_radius, window_radius, container, video_codec, audio_codec, rate_control, bitrate_kbps, max_bitrate_kbps, qp, crf, passes, target_fps, cfr, bit_depth, chroma, preserve_alpha, audio_mode, audio_resync, audio_sync_offset_ms, sync_reference, accelerator)",
        r#"{"speed":1}"#,
    ),
    (
        "keyframe_restoration",
        "Keyframe restoration (source, output, keyframes, keyframe_interval, correction_strength, denoise, sharpen, brightness, contrast, propagation, decay, max_distance, scene_cut_threshold, cuts, consistency, color_tolerance, search_radius, window_radius, refinements, read_cache_frames, workers, accelerator, overwrite). Keyframes are zero-based frame numbers or objects with frame, strength, correction overrides, red, green, blue and optional x, y, width, height.",
        r#"{"keyframe_interval":0,"correction_strength":1.0,"denoise":0.75,"sharpen":0.15,"brightness":0.0,"contrast":1.0,"propagation":"bidirectional","decay":1.0,"max_distance":0,"scene_cut_threshold":0.24,"consistency":1.5,"color_tolerance":0.2,"search_radius":12,"window_radius":3,"refinements":2,"read_cache_frames":2,"workers":0,"accelerator":"auto"}"#,
    ),
    (
        "frame_interpolation",
        "Frame interpolation (source or source_path, output, target_fps, scene_cut_threshold, refinements, search_radius, window_radius, workers, accelerator, container, video_codec, audio_codec, rate_control, bitrate_kbps, max_bitrate_kbps, qp, crf, passes, keyframe_interval, bit_depth, chroma, preserve_alpha, audio_bitrate_kbps, audio_bit_depth)",
        r#"{"target_fps":"source","scene_cut_threshold":0.2,"refinements":4,"search_radius":0,"window_radius":0,"workers":0,"accelerator":"auto","container":"auto","video_codec":"auto","audio_codec":"auto","rate_control":"vbr_1pass","bitrate_kbps":0,"max_bitrate_kbps":0,"qp":18,"crf":18.0,"passes":1,"keyframe_interval":0,"bit_depth":"auto","chroma":"auto","preserve_alpha":true,"audio_bitrate_kbps":0,"audio_bit_depth":"auto"}"#,
    ),
    (
        "ab_compare",
        "A/B Comparison (side-by-side, split, difference and heatmap picture comparison with quality metrics)",
        r#"{"mode":"side_by_side","reference":"first","alignment":"frame","split_ratio":0.5,"difference_gain":1.0,"metrics":false}"#,
    ),
    (
        "alpha_channel_export",
        "Alpha channel export (source, output, format, container, alpha, source_alpha, background)",
        "{}",
    ),
    (
        "subtitle_image_recognition",
        "Read the picture of image subtitles as text (source, output, format, mode, language, track_language, offset_ms, minimum_confidence, review_threshold, space_gap, workers, overwrite, report)",
        "{}",
    ),
    (
        "dpx_sequence_export",
        "DPX image-sequence export (source or timeline, output, first, last, count, bit_depth, endianness, descriptor, version, sample_format, transfer, colorimetric, hdr_metadata, mastering_primaries, mastering_white_point, mastering_min_luminance, mastering_luminance, max_content_light_level, max_frame_average_light_level, name_template, name_start, resource_mode, workers, read_cache_frames, probe_cache_frames, memory_budget_mb)",
        "{}",
    ),
    (
        "radiance_hdr_export",
        "Radiance HDR image-sequence export (source, output_dir, compression, exposure, row_order, start_frame, end_frame, frame_rate, name_prefix, number_digits, number_start, background, overwrite)",
        r#"{"compression":"rle","exposure":1.0,"row_order":"top_down","frame_rate":"source","name_prefix":"frame","number_digits":4,"number_start":0,"background":"black","overwrite":false}"#,
    ),
    (
        "tiff_sequence_export",
        "TIFF image-sequence export (source, output, start, end, count, step, start_time_ms, end_time_ms, bits_per_sample, sample_format, channel_bits, channel_sample_formats, compression, compression_level, predictor, planar, big_tiff, big_endian, rows_per_strip, pixel_format, resolution_x, resolution_y, resolution_unit, workers, overwrite)",
        "{}",
    ),
    (
        "cineon_sequence_export",
        "Cineon sequence export (source, output_dir, bit_depth, orientation, encoding, frame range, naming, timeline text/text_file/sources, probe)",
        "{}",
    ),
    (
        "job_notifications",
        "Local job notifications and history (history, configure, clear with confirm_clear). Quiet hours use local HH:MM. Equal times mute the full day.",
        "{}",
    ),
    (
        "save_locations",
        "Separate save locations for audio-only and video conversion outputs (status, configure with audio_dir and video_dir, preview with name, format, kind, output override and output_dir). Empty locations keep the existing output location as the default.",
        "{}",
    ),
    (
        "contact_sheet",
        "Contact sheet export (source, output_dir, sampling interval/count/scene/chapter, interval, frame count, scene detection, rows, columns, thumbnail size, spacing, margin, background, scale filter, fit, timestamp and chapter labels, format, name pattern, range, workers)",
        "{}",
    ),
    (
        "playback_preview_thumbnails",
        "Playback preview thumbnails (action generate/regenerate/cancel/export/lookup/status, source, output_dir, interval, chapter thumbnails, thumbnail size, scale filter, fit, background, labels, image format, sheet layout, name patterns, index names, range, workers, force, position)",
        "{}",
    ),
    (
        "hdr_metadata",
        "High dynamic range signalling of a movie (action inspect or preserve, source, output, mode off/preserve/strict, overwrite)",
        "{}",
    ),
    (
        "adaptive_stream_export",
        "Adaptive streaming package export (action export, inspect or validate; source, output, formats, segment_ms, segment_format, renditions, video_codec, audio_codec, audio_tracks, audio_bitrate_kbps, audio_sample_rate, audio_channels, subtitles, subtitle_languages, fps, naming, verify, resource_mode, workers, encoder_preference, max_frames)",
        "{}",
    ),
    (
        "webp_sequence",
        "WebP image sequence export (source, output, mode, quality, alpha, frame_start, frame_count, frame_rate, prefix, start_number, digits)",
        "{}",
    ),
    (
        "pcx_sequence",
        "PCX image sequence export and import (action, source, output, pixel_format, compression, alpha, frame_start, frame_count, frame_rate, prefix, start_number, digits, overwrite, manifest_write_buffer_bytes)",
        "{}",
    ),
    (
        "jpeg_sequence",
        "JPEG image sequence export (source, output, mode, subsampling, color_range, quality, restart_interval, frame_start, frame_count, frame_rate, prefix, start_number, digits)",
        "{}",
    ),
    (
        "qoi_sequence",
        "QOI image sequence export (source, output, text, fps, denominator, sources, name, number_start, number_width, channels, colorspace, alpha, source_alpha, frame_start, frame_count, frame_rate)",
        r#"{"channels":"rgb","colorspace":"srgb","alpha":"keep","source_alpha":"auto","frame_rate":"source","name":"frame","number_start":1,"number_width":4,"frame_start":0,"frame_count":0,"fps":0,"denominator":1}"#,
    ),
    (
        "bmp_sequence",
        "Bitmap image sequence export (source, timeline, sources, output, bit_depth, row_order, alpha, frame_start, frame_end, fps, denominator, prefix, start_number, digits, overwrite, workers)",
        r#"{"bit_depth":24,"row_order":"bottom_up","alpha":"source","prefix":"frame","start_number":1,"digits":4,"overwrite":false}"#,
    ),
    (
        "jpeg_xl_sequence_export",
        "JPEG XL sequence export (source, output, name, first_frame, last_frame, frame_step, bit_depth, quality, encoding_mode, progressive, passes, color_profile, icc_profile, max_icc_profile_bytes, memory_budget_bytes, intensity_target, accelerator, workers, read_cache_frames, overwrite, yolo; quality 0 or absent is lossless; color_profile auto preserves source ICC/HDR; read_cache_frames 0 follows active resource mode; overwrite defaults to false; workers 0 is automatic multicore)",
        "{}",
    ),
    (
        "psd_sequence",
        "Layered document image sequence export and import (source, timeline, sources, output, compression, color_mode, alpha, bit_depth, frame_start, frame_end, fps, denominator, prefix, start_number, digits, overwrite, workers, read_cache_frames, queue_depth, codec, bitrate_kbps)",
        r#"{"compression":"rle","color_mode":"rgb","alpha":"source","bit_depth":8,"prefix":"frame","start_number":1,"digits":4,"overwrite":false,"read_cache_frames":0,"queue_depth":0,"codec":"lossless","bitrate_kbps":8000}"#,
    ),
    (
        "library_playlists",
        "Local anonymous playlists for the built-in library player (name, new_name, path, items, index, from, to, file, output, mode, seed)",
        r#"{"mode":"sequential"}"#,
    ),
    (
        "farbfeld_sequence",
        "Farbfeld image sequence export and import (source, timeline, sources, output, encoding, compression, alpha, bit_depth, conversion, frame_start, frame_end, fps, denominator, prefix, start_number, digits, overwrite, workers, queue_depth, memory_budget_mb, yolo)",
        "{}",
    ),
    (
        "dds_sequence",
        "DDS texture sequence import and export (source, folder, output, compression, header, mipmaps, alpha, import_codec, bitrate_kbps, frame_start, frame_end, fps, denominator, prefix, start_number, digits, overwrite, read_cache_frames, memory_budget_mb, workers, yolo)",
        r#"{"compression":"uncompressed_rgba","header":"classic","mipmaps":false,"alpha":"source","import_codec":"auto","bitrate_kbps":8000,"prefix":"frame","start_number":1,"digits":4,"overwrite":false,"read_cache_frames":0,"memory_budget_mb":0,"workers":0,"yolo":false}"#,
    ),
    (
        "sgi_rgb_sequence",
        "SGI RGB image sequence export (source, output_dir, timeline, sources, bit_depth, channels, compression, orientation, name_pattern, frame_digits, start_number, frame range, fps, denominator, image_name, overwrite, workers, resource_mode, memory_budget_bytes, yolo, probe)",
        r#"{"bit_depth":"8","channels":"3","compression":"verbatim","orientation":"left_to_right_bottom_to_top"}"#,
    ),
    (
        "keyframe_motion",
        "Keyframe position, scale, rotation, opacity and crop",
        r#"{"degrees":0}"#,
    ),
    (
        "interchange_atoms",
        "MP4 aperture, pixel aspect, field order, colour, timecode, chapters and track name",
        "{}",
    ),
    ("media_organizer", "Recording title and track metadata, or source folder batch", "{}"),
    (
        "autopilot",
        "Measured workflow planning, proposal acceptance, and media conversion (action status, propose, accept, execute, plan or undo; source file, peer access)",
        r#"{"peer_access":true}"#,
    ),
    (
        "library_catalog",
        "Local media catalog, portable movie collections and destination save journal (actions scan, report, save, recover, status, collections, create_collection, rename_collection, order_collections, order_items, delete_collection, assign_items, remove_items or auto_group_franchises; root, source, destination, file_name, directory, name, collection, new_name, names, items)",
        "{}",
    ),
    (
        "per_app_audio",
        "Record labeled application tracks (action list_sessions, start, stop or status; label, pid or window or executable, match_priority, mode, audio_source, format, output, overwrite, sample_rate, channels, channel_layout, channel_map, bit_depth, bitrate_kbps, mute_speakers, duration_ms)",
        "{}",
    ),
    (
        "game_capture",
        "Native game capture source: follow one game or application window into the studio (action list_targets, status or capture; target, method, cursor, fallback, follow, poll_ms, output, width, height, fps)",
        "{}",
    ),
    (
        "scene_transitions",
        "Scene transition (second, shape, duration_seconds)",
        r#"{"shape":"equal_power"}"#,
    ),
    (
        "scene_collections",
        "Scene collections and profiles (list, create, show, export, import, duplicate, rename, delete, switch, detect_missing, relink, profiles_list, profiles_create, profiles_duplicate, profiles_rename, profiles_delete, profiles_export, profiles_import, profiles_apply, profiles_switch)",
        r#"{}"#,
    ),
    (
        "custom_capture_profiles",
        "Custom capture profiles: create, update, duplicate, rename, delete, import, export, validate, apply, and record named local capture profiles for basic capture, studio recording, and streaming while preserving built-in delivery profiles (action, profile, name, new_name, from_builtin, description, target, targets, container, video_codec, audio_codec, rate_control, bitrate_kbps, max_bitrate_kbps, quality, preset, bitstream_profile, keyframe_interval_sec, bframes, width, height, scaling_mode, scaling_filter, fps_num, fps_den, fps_mode, frame_timing, audio_bitrate_kbps, audio_sample_rate_hz, audio_channels, audio_bit_depth, stream_protocol, endpoint, source, output, path, directory, overwrite, force, workers, resource_mode, batch_frames, audio_packet_batch, stream_connect_timeout_ms, digest_buffer_bytes)",
        r#"{}"#,
    ),
    (
        "mixer_widgets",
        "WAV gain, EQ and loudness measurement",
        r#"{}"#,
    ),
    (
        "capture_studio_widgets",
        "Capture studio and macro pad widgets (state, commands)",
        r#"{"state":{"widget.disc-library.capture-studio":{"mode":"professional","source":"Screen","frame_rate":30,"bitrate_kbps":8000,"codec":"hevc","constant_frame_rate":false,"multi_track_audio":false,"transition":"fade"},"widget.disc-library.macro-pad":{"mode":"professional","rows":3,"columns":5,"keys":[],"playbooks":[],"selected_playbook":null,"clip_window_seconds":60}},"commands":[]}"#,
    ),
    (
        "universal_auto_capture",
        "Universal auto capture and shared automation (plan, capture; mode, source, monitor, window, region, fps, output, output_height, bitrate_kbps, codec, container, rate_control, keyframe_interval_seconds, audio_bitrate_kbps, resource_profile, accelerators, workers, queue_depth, lookahead, black_luma, min_area_fraction, motion_threshold, silence_threshold_db, content_start_streak, content_end_streak, stop_after_seconds, auto_start, auto_stop, auto_crop, auto_upscale, duration_seconds, max_frames, crop_top, crop_bottom, crop_left, crop_right)",
        r#"{}"#,
    ),
    (
        "layout_scaling",
        "Display scale profile, layout metrics, typography ladder and keyboard focus order (action, displays)",
        "{}",
    ),
    (
        "motion_graphics",
        "Timeline composition (timed layers, animation or template)",
        "{}",
    ),
    (
        "recording_pause",
        "Pause, resume, toggle or inspect a live recording (action, connection)",
        r#"{}"#,
    ),
    (
        "whep_studio",
        "WHEP studio viewer client and WHIP/WHEP signaling endpoint (action, name, url, http_port, bind, token, yolo)",
        r#"{}"#,
    ),
    (
        "sdi_input",
        "Broadcast SDI input source with key/fill matte compositing, SMPTE RP188/LTC timecode, embedded multi-channel audio selection, hardware probe, runtime configuration, and recorded SDI fixture capture/recording (action probe, status, configure, capture_frame, record, create_fixture or register_scene)",
        r#"{}"#,
    ),
    (
        "web_page",
        "A web page, local HTML document or image URL source drawn in this process with in-house JavaScript and live DOM execution, schema/capability negotiation, and persisted descriptor migration (action, schema, accepted_schemas, required_capabilities, source_descriptor, url, width, height, fps, css, refresh_ms, transparent, refreshes, max_http_bytes, fetch_timeout_ms, max_input_bytes, max_refreshes, max_workers, javascript, max_js_ops, js_timeout_ms, js_time_advance_ms, max_js_string_bytes, max_js_iterable_items, output)",
        r#"{}"#,
    ),
    (
        "broadcast_capture",
        "Broadcast radio discovery, live and parallel multi-station recording with automatic splitting and tagging, wish-list matching, podcast subscriptions and downloads, and scheduled station recording (action, directory_url, stream_url, station_id, station_ids, feed_url, podcast_id, output_dir, output_format, duration_seconds, auto_split, write_tags, schedule_kind, start_utc, weekdays, time_of_day)",
        r#"{}"#,
    ),
    (
        "audio_restoration",
        "Per-track audio restoration for video and WAV",
        r#"{}"#,
    ),
    (
        "au_import",
        "Import Sun/NeXT AU audio (.au / .snd) detected by content: G.711 mu-law, A-law, big-endian linear PCM (8/16/24/32-bit), IEEE float (32/64-bit) and the ADPCM family the NeXT table reserves (G.726 at 2/3/4/5 bits per sample, G.722 64 kbit/s sub-band ADPCM) samples, preserving sample rate, channel count and sample fidelity with annotation titles, decoded across all CPU cores by default — an ADPCM payload is the one exception, decoding as a single sequential range — and written to any existing output format (source, output, track, format, bitrate_kbps, overwrite, workers, resource_mode)",
        r#"{"track":0,"format":"auto","bitrate_kbps":0,"workers":0,"resource_mode":"auto","overwrite":false}"#,
    ),
    (
        "audio_loudness",
        "EBU R128 loudness measurement and normalization across audio and media formats: WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF, OGG, Opus, MP4, MKV, MOV (target_lufs, ceiling_db, dialogue, limit, format, bitrate_kbps)",
        r#"{"target_lufs":-23,"ceiling_db":-1,"dialogue":true,"limit":true,"format":"auto"}"#,
    ),
    (
        "replay_gain_tagging",
        "ReplayGain track and album loudness, peak tags and playback without changing encoded audio (action, source, sources, output, output_directory, in_place, overwrite, target_lufs, peak_mode, undocumented_channels, playback_mode, preamp_db, prevent_clipping, hardware, album_title, album_artist, workers, resource_mode)",
        r#"{"target_lufs":-18.0,"peak_mode":"sample","undocumented_channels":"equal","playback_mode":"track","preamp_db":0.0,"prevent_clipping":true,"hardware":true,"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "loudness_normalizer",
        "Two-pass broadcast loudness and true-peak normalization to EBU R128 or ATSC A/85 with ITU-R BS.1770-4 K-weighted integrated, momentary and short-term gating, EBU Tech 3342 loudness range, an oversampled true-peak brickwall limiter and a JSON audit report, for one file or a whole batch (source, sources, output, output_directory, report, name_template, profile, track, downmix, format, bitrate_kbps, overwrite, strip_metadata, workers, yolo, target_lufs, target_range_lu, ceiling_db, tolerance_lu, max_passes, oversample, peak_kernel_half, peak_kernel_window, momentary_ms, short_term_ms, hop_ms, absolute_gate_lu, relative_gate_lu, range_relative_gate_lu, range_low_percentile, range_high_percentile, limit, attack_ms, release_ms, lookahead_ms, shape_range, dynamics_ratio)",
        r#"{"profile":"ebu_r128","tolerance_lu":0.5,"max_passes":8,"oversample":4,"peak_kernel_half":8,"peak_kernel_window":8.5,"momentary_ms":400,"short_term_ms":3000,"hop_ms":100,"absolute_gate_lu":-70.0,"relative_gate_lu":10.0,"range_relative_gate_lu":20.0,"range_low_percentile":10.0,"range_high_percentile":95.0,"limit":true,"attack_ms":5.0,"release_ms":50.0,"lookahead_ms":10.0,"shape_range":false,"dynamics_ratio":2.0,"strip_metadata":true,"workers":0}"#,
    ),
    (
        "audio_bitcrusher",
        "Bitcrusher for audio files and video soundtracks. Supports continuous fractional bit_depth (>= 1, unbounded), rate_divisor or downsample_hz decimation, low_bit_mode (truncate/preserve/noise), bit_op (none/invert/zero/copy) with bit_mask and bit_copy_source, in_gain_db/out_gain_db, smooth interpolation (0-1), ITU-T G.711 mu-law low-level scale (0-1), clock jitter (0-1), post-crush Butterworth hp_cutoff_hz/lp_cutoff_hz filters, dither, seed, and dry/wet mix (0-1). Render to the output extension or preview. Track is zero-based; zero workers and buffer_frames select automatic sizing.",
        r#"{"bit_depth":8,"rate_divisor":4,"downsample_hz":0,"dither":"off","low_bit_mode":"truncate","bit_op":"none","bit_mask":0,"bit_copy_source":0,"in_gain_db":0,"out_gain_db":0,"smooth":0,"scale":0,"jitter":0,"hp_cutoff_hz":0,"lp_cutoff_hz":0,"seed":0,"mix":1,"workers":0,"buffer_frames":0,"resource_mode":"auto","hardware":true,"bitrate_kbps":0}"#,
    ),
    (
        "audio_declipping",
        "Audio declipping for recordings and video soundtracks. Analyze or render a source to output. Thresholds are full-scale magnitudes, sensitivity ranges from exact plateaus (0) to all samples over threshold (1), min_run is in samples and headroom_db reserves peak space. Blank track selects all soundtracks.",
        r#"{"threshold":0.99,"sensitivity":0.0,"min_run":2,"max_lift_db":12.0,"headroom_db":1.0,"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "four_xa_audio_import",
        "Import the audio of a 4X movie container. Analyze or render a source to output. The importer walks the RIFF 4XMV chunk tree and decodes uncompressed PCM (8, 16, or 24-bit) and four-bit IMA ADPCM segments. Track selects a soundtrack by its declared track number (0 by default); omit it for every audio stream. Output extension selects the format. Workers 0 uses all available cores.",
        r#"{"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "audio_dereverberation",
        "Late room echo suppression for studio sources and recorded soundtracks (action, source, output, source_id, strength, decay_mode, decay_s, early_ms, analysis_ms, smoothing_ms, bands, mix, track, format, bitrate_kbps, overwrite, workers, resource_mode)",
        r#"{"strength":0.9,"mix":1.0,"decay_mode":"auto","decay_s":0.6,"early_ms":50,"analysis_ms":10,"smoothing_ms":5,"bands":32,"workers":0,"resource_mode":"auto","format":"auto"}"#,
    ),
    (
        "audio_stereo_widening",
        "Stereo widening of an audio file or video soundtrack. Render, preview in stereo or check in mono. Width and low/mid/high multipliers use 1 for unity and 0 for mono. Bass centering uses Hz (0 off), mix ranges from 0 dry to 1 wet. Track numbers start at 0 in file order. Output extension selects the format. Workers 0 uses all available cores.",
        r#"{"width":1.25,"low_width":1.0,"mid_width":1.0,"high_width":1.0,"low_crossover_hz":250,"high_crossover_hz":2500,"bass_mono_hz":0,"mix":1.0,"meter_window_ms":400,"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "ircam_audio_import",
        "Stream import of an IRCAM sound file (.sf) into the library audio pipeline: the in-house multicore decoder reads the masked-marker header (big- or little-endian, 16-bit PCM, 32-bit PCM, 32-bit float, mu-law or A-law) and publishes the audio through the verified library writer. Output extension selects the format unless format overrides it; bitrate_kbps 0 keeps the format default; gain_db trims the imported level; workers 0 uses the automatic budget-driven multicore count. (source, output, format, bitrate_kbps, gain_db, workers, resource_mode, overwrite)",
        r#"{"format":"auto","bitrate_kbps":0,"gain_db":0,"workers":0,"resource_mode":"auto","overwrite":false}"#,
    ),
    (
        "caf_audio_import",
        "Import of an Apple Core Audio Format file (.caf) into the library audio pipeline: the in-house pure-Rust CAF parser reads the file header and chunks (desc, data, pakt, chan, info, kuki) and decodes linear PCM (8/16/24/32-bit signed integers and 32/64-bit floats, both endiannesses) across all CPU cores by default, with G.711 mu-law, G.711 A-law, Apple Lossless, MPEG Layer II/III and AAC-LC through their in-house decoders. Output extension selects the format unless format overrides it; bitrate_kbps 0 keeps the format default; gain_db trims the imported level; workers 0 uses the automatic budget-driven multicore count. (source, output, format, bitrate_kbps, gain_db, workers, resource_mode, overwrite)",
        r#"{"format":"auto","bitrate_kbps":0,"gain_db":0,"workers":0,"resource_mode":"auto","overwrite":false}"#,
    ),
    (
        "audio_tremolo",
        "Tremolo and automatic stereo panning for audio and video soundtracks. Set mode, waveform, rate_hz, depth and mix (0–1), phase_deg, stereo_offset_deg, and square_smoothing (fraction of a cycle per edge). Track is zero-based, omit it for all tracks. Active panning expands mono to stereo. Choose source, output, format, bitrate_kbps, overwrite, workers, buffer_frames and resource_mode.",
        r#"{"mode":"tremolo","waveform":"sine","rate_hz":5,"depth":0.5,"phase_deg":0,"stereo_offset_deg":0,"mix":1,"square_smoothing":0.05,"format":"auto","bitrate_kbps":0,"workers":0,"buffer_frames":0,"resource_mode":"auto"}"#,
    ),
    (
        "audio_phaser",
        "Audio phaser for recordings and video soundtracks. Cascaded all-pass stages with a sinusoidal sweep. Select a zero-based track or leave it blank for all tracks. Output extension selects the container. (source, output, stages, rate_hz, depth, center_hz, feedback, stereo_phase_deg, mix, track, bitrate_kbps, workers, resource_mode, overwrite)",
        r#"{"stages":4,"rate_hz":0.5,"depth":0.8,"center_hz":1000,"feedback":0.25,"stereo_phase_deg":90,"mix":0.5,"bitrate_kbps":0,"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "audio_vibrato",
        "Vibrato for audio files and video soundtracks. Set waveform (sine, triangle or smoothed_square), rate_hz, depth_cents, phase_deg, fade_in_ms, stereo_offset_deg, mix (0 dry to 1 wet) and square_smoothing. Supply source and output. Track 0 processes all tracks in file order. The result reports compensated latency per track.",
        r#"{"waveform":"sine","rate_hz":5,"depth_cents":35,"phase_deg":0,"fade_in_ms":0,"stereo_offset_deg":0,"mix":1,"square_smoothing":0.1,"track":0,"format":"auto","bitrate_kbps":0,"buffer_frames":0,"workers":0,"resource_mode":"auto","overwrite":false}"#,
    ),
    (
        "audio_reverb",
        "Room acoustics and reverb for audio and media: an algorithmic Schroeder room or convolution with an impulse response, with early reflections, pre-delay, damping, diffusion, a dry/wet balance, a stereo width control and a peak ceiling, rendered to a delivery or monitored live through the sound card, for one file or a whole batch (action, source, sources, output, output_directory, report, name_template, engine, room, room_size, decay_s, damping, diffusion, predelay_ms, mix, reverb_gain_db, low_cut_hz, stereo_width, early_reflections, impulse_response, peak_ceiling_db, track, downmix, format, bitrate_kbps, overwrite, strip_metadata, hardware, workers, resource_mode)",
        r#"{"engine":"algorithmic","room":"hall","mix":0.25,"diffusion":0.6,"low_cut_hz":120,"early_reflections":true,"peak_ceiling_db":-1,"format":"auto"}"#,
    ),
    (
        "surround_upmix",
        "Surround upmix for audio and media: a mono or stereo programme becomes 5.1, 7.1 or another configurable surround layout, with centre dialogue extraction, front and surround steering, decorrelated ambience, height channels, a low frequency channel with an optional generated sub octave, bass management, an optional binaural headphone render and a peak ceiling, written beside the source it came from (source, sources, output, output_directory, report, name_template, layout, mode, center_extract, center_gain_db, correlation_window_ms, correlation_smooth_ms, surround_level, surround_width, surround_delay_ms, surround_side_gain, surround_crossfeed, ambience, modulation_depth_ms, modulation_hz, surround_side_offset_ms, back_delay_ms, back_share, height_delay_ms, height_corner_hz, height_front_share, height_middle_share, height_rear_share, lfe_source, crossover_hz, lfe_gain_db, sub_amount, sub_fundamental_min_hz, sub_fundamental_max_hz, sub_envelope_ms, bass_management, bass_rolloff_hz, front_left_gain_db, front_right_gain_db, front_center_gain_db, surround_left_gain_db, surround_right_gain_db, back_gain_db, height_gain_db, binaural, binaural_distance, binaural_notch_depth, peak_ceiling_db, limiter, limiter_lookahead_ms, limiter_release_ms, track, format, bitrate_kbps, overwrite, strip_metadata, workers, resource_mode)",
        r#"{"layout":"5.1","mode":"dpl","center_extract":0.5,"center_gain_db":0,"correlation_window_ms":50,"correlation_smooth_ms":30,"surround_level":0.35,"surround_width":0.6,"surround_delay_ms":12,"surround_side_gain":0.7071067811865476,"surround_crossfeed":0.25,"ambience":0.5,"modulation_depth_ms":3,"modulation_hz":0.7,"surround_side_offset_ms":1.3,"back_delay_ms":8,"back_share":0.6,"height_delay_ms":5,"height_corner_hz":2000,"height_front_share":1,"height_middle_share":0.6,"height_rear_share":0.4,"lfe_source":"extract","crossover_hz":120,"lfe_gain_db":-6,"sub_amount":0.35,"sub_fundamental_min_hz":40,"sub_fundamental_max_hz":160,"sub_envelope_ms":50,"bass_management":true,"bass_rolloff_hz":200,"front_left_gain_db":0,"front_right_gain_db":0,"front_center_gain_db":0,"surround_left_gain_db":0,"surround_right_gain_db":0,"back_gain_db":0,"height_gain_db":0,"binaural":false,"binaural_distance":1,"binaural_notch_depth":0.35,"peak_ceiling_db":-1,"limiter":true,"limiter_lookahead_ms":5,"limiter_release_ms":60,"format":"auto","name_template":"{name}"}"#,
    ),
    (
        "subtitle_alignment",
        "Automatic alignment of text subtitle tracks and files to the speech detected in a media file's audio: constant offset and framerate drift fitting with multiple segments for inserted or deleted material, previewed before a manual offset is added, then written as a new subtitle file or as a new media file carrying the aligned subtitles as a timed-text track (MP4, MOV, or MKV), leaving the source untouched (action, source, sources, subtitles, output, output_directory, media_output, name_template, report, offset_ms, source_fps, target_fps, detect_drift, min_drift_scale, max_drift_scale, drift_threshold, detect_segments, segment_gap_ms, min_segment_cues, max_offset_ms, search_window_ms, max_candidates_per_cue, offset_pair_budget, offset_sample_cues, max_offset_peaks, passage_offset_peaks, max_piecewise_peaks, frame_ms, speech_margin_db, attack_ms, min_speech_ms, min_gap_ms, high_confidence_ratio, high_confidence_mad_ms, medium_confidence_ratio, medium_confidence_mad_ms, track, format, overwrite, workers, resource_mode)",
        r#"{"offset_ms":0,"detect_drift":true,"min_drift_scale":0,"max_drift_scale":0,"drift_threshold":0.001,"detect_segments":true,"segment_gap_ms":508,"min_segment_cues":2,"max_offset_ms":0,"search_window_ms":0,"max_candidates_per_cue":0,"offset_pair_budget":0,"offset_sample_cues":0,"max_offset_peaks":0,"passage_offset_peaks":0,"max_piecewise_peaks":0,"frame_ms":20,"speech_margin_db":10,"attack_ms":30,"min_speech_ms":60,"min_gap_ms":200,"high_confidence_ratio":0.75,"high_confidence_mad_ms":45,"medium_confidence_ratio":0.5,"medium_confidence_mad_ms":90,"format":"auto","name_template":"{name}"}"#,
    ),
    (
        "flanger_effect",
        "A flanger effect for audio and media: the programme is mixed with a copy of itself that has been delayed by a short, continuously swept delay, with a base delay, a modulation depth, a modulation rate, a sine or triangle waveform, a starting phase, comb feedback and a dry/wet balance, linked or independent stereo channels, figures that arrive smoothly when they change, a peak ceiling and a live preview through the sound card, written to a delivery that keeps the source's video, for one file or a whole batch (action, source, sources, output, output_directory, report, name_template, rate_hz, depth_ms, base_delay_ms, feedback, mix, waveform, phase, link_channels, stereo_spread, output_gain_db, peak_ceiling_db, smoothing_ms, track, downmix, format, bitrate_kbps, overwrite, strip_metadata, hardware, workers, resource_mode)",
        r#"{"rate_hz":0.5,"depth_ms":3.0,"base_delay_ms":1.0,"feedback":0.5,"mix":0.5,"waveform":"sine","phase":0.0,"link_channels":false,"stereo_spread":0.5,"output_gain_db":0.0,"peak_ceiling_db":-1.0,"smoothing_ms":25.0,"format":"auto","name_template":"{name}"}"#,
    ),
    (
        "audio_mastering",
        "Mastering EQ, loudness normalization, arrangement folding and true-peak limiting across audio and media formats: WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF, OGG, Opus, MP4, MKV, MOV (target_lufs, ceiling_db, limit, arrangement, low_frequency, cleanup, format, bitrate_kbps)",
        r#"{"target_lufs":-16,"ceiling_db":-1,"limit":true,"arrangement":"source","low_frequency":"drop","cleanup":true,"format":"auto"}"#,
    ),
    (
        "audio_route",
        "Multi-bus routing and stem export across audio and media formats: WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF, OGG, Opus, MP4, MKV, MOV (sources, buses, format, stem_format, bitrate_kbps)",
        r#"{"buses":[],"format":"auto","stem_format":"auto"}"#,
    ),
    (
        "speech_boost",
        "An extra audio track with speech lifted inside the dialogue band and the noise and music around speech pulled down, held under a true-peak ceiling and written beside the source tracks it was derived from (enabled, name, language, boost_db, band_center_hz, band_width_hz, reduction_db, band_low_hz, band_high_hz, gate_floor_db, gate_ceiling_db, analysis_ms, modulation_window_ms, modulation_floor, modulation_ceiling, attack_ms, release_ms, rumble_cutoff_hz, hum_frequency_hz, hum_harmonics, hum_resonance, presence_frequency_hz, presence_gain_db, trim_db, limit, ceiling_db, limiter_attack_ms, limiter_release_ms, limiter_lookahead_ms, track, format, bitrate_kbps)",
        r#"{"enabled":true,"boost_db":6,"reduction_db":9,"limit":true,"ceiling_db":-1,"format":"auto"}"#,
    ),
    (
        "spoken_language",
        "Identify the spoken language of audio tracks from the audio itself across twenty modeled languages with explicit unsupported-language detection, multicore CPU scheduling, measured confidence, time segments and container-tag mismatch reporting (source, sources, track, report, minimum_confidence, analysis_seconds, window_seconds, window_hop_seconds, min_speech_seconds, min_speech_share, workers, resource_mode, preferred_languages, mismatch_policy)",
        r#"{"minimum_confidence":0.74,"analysis_seconds":60,"window_seconds":20,"window_hop_seconds":10,"min_speech_seconds":2,"min_speech_share":0.15,"workers":0,"mismatch_policy":"preserve_all"}"#,
    ),
    (
        "live_voice_chain",
        "Live voice chain for podcasts, streaming and gaming: noise suppression, sibilance control, loudness ride and true-peak limiting across audio and media formats: WAV, FLAC, ALAC/M4A, MP3, MP2, AAC, AC-3, AIFF, OGG, Opus, MP4, MKV, MOV (voice_preset, voice_suppression_enabled, voice_suppression_strength, voice_suppression_adaptation, voice_suppression_quality, voice_de_esser_enabled, voice_de_esser_split_hz, voice_de_esser_amount_db, voice_loudness_enabled, voice_target_lufs, voice_ceiling_dbtp, voice_limiter_release_ms, voice_limiter_lookahead_ms, voice_suppression_speech_presence, voice_de_esser_threshold_db, voice_de_esser_max_reduction_db, voice_de_esser_quality, voice_de_esser_attack_ms, voice_de_esser_release_ms, voice_de_esser_mix, voice_ride_ms, voice_max_boost_db, voice_max_cut_db, voice_limiter_attack_ms, voice_loudness_channel_positions, track, downmix, format, bitrate_kbps)",
        r#"{"voice_preset":"podcast","format":"auto"}"#,
    ),
    (
        "render_queue",
        "Render queue (render, submit, run, status, cancel, list, watch_start, watch_status, watch_stop; folder and telemetry)",
        r#"{}"#,
    ),
    (
        "drive_health",
        "Optical drive health (path, attempts, report)",
        r#"{}"#,
    ),
    (
        "drive_watch",
        "Optical drive hotplug watcher (poll_interval_ms, polls, duration_ms, confirmations, auto_eject, paused, cancel_job)",
        r#"{}"#,
    ),
    (
        "disc_identify",
        "Disc identity from a mounted disc or an image (path, volume_label)",
        r#"{}"#,
    ),
    (
        "network_delivery",
        "Deliver a file to a network or local destination (deliver, verify, recover; source, output, file_name, chunk_bytes, max_attempts, retry_backoff_ms, reserve_bytes)",
        r#"{}"#,
    ),
    (
        "dlna",
        "Network media server for TVs and players (status, start, stop, discover, renderers, browse, search, send, control; renderer, source, object_id, filter, command, position, volume, timeout_ms, title)",
        r#"{}"#,
    ),
    (
        "output_projector",
        "Fullscreen and windowed output projectors (targets, open, render_frame, configure, close, close_all, status; source, monitor, mode, style, x, y, width, height, output, source_path, badge, safe_guides)",
        r#"{}"#,
    ),
    (
        "memory_budget",
        "Runtime memory budget (status, configure, policy, reserve, ceiling, load, unload, touch; mode, ceiling_bytes, reserve_bytes, name, system_bytes, accelerator_bytes)",
        r#"{}"#,
    ),
    (
        "vc3_codec",
        "SMPTE ST 2019-1 (VC-3) intraframe mezzanine encode, decode and probe (profiles, settings, encode, decode, probe; family, profile, width, height, bitrate_mbps, bit_depth, chroma, alpha, alpha_bit_depth, lossless_alpha, interlaced, frame_rate, frame_rate_denominator, quantisation_scale, intra_quantisation_bias, slice_count, workers, rate_control, max_slice_bytes, color_primaries, color_transfer, color_matrix, full_range, source, alpha_source, output, container, frames, reference)",
        r#"{"family":"vc3_hr","chroma":"422","bit_depth":10,"bitrate_mbps":185,"alpha_bit_depth":0,"lossless_alpha":false,"slice_count":0,"workers":0,"rate_control":true,"intra_quantisation_bias":0,"max_slice_bytes":0}"#,
    ),
    (
        "audio_track_splitter",
        "Audio track splitter (analyze, split, tag, status; input, output_dir, output, output_format, silence_threshold_db, min_silence_seconds, detect_fades, padding_ms, name_template, write_tags, track_sheet, manual_splits, tags)",
        r#"{"silence_threshold_db":-54.0,"min_silence_seconds":0.3,"detect_fades":true,"padding_ms":0,"output_format":"source","name_template":"{index:02} - {title}","write_tags":true}"#,
    ),
    (
        "audio_stem_separation",
        "Audio stem separation and voice isolation (analyze, separate, voice_isolate, status; input, output_dir, stems, stem_mode, output_format, fft_size, hop_size, window, kaiser_beta, mask_strength, hpss_time_width, hpss_freq_width, voice_band_low_hz, voice_band_high_hz, voice_center_weight, voice_tonality_weight, residual_share, bass_band_low_hz, bass_band_high_hz, repetition_separation, repetition_max_lag, repetition_weight, stem_template, write_tags, workers)",
        r#"{"stem_mode":"four_stem","fft_size":4096,"hop_size":1024,"window":"hann","kaiser_beta":8.0,"mask_strength":1.0,"hpss_time_width":31,"hpss_freq_width":13,"voice_band_low_hz":120.0,"voice_band_high_hz":8000.0,"voice_center_weight":1.0,"voice_tonality_weight":1.0,"residual_share":1.0,"bass_band_low_hz":120.0,"bass_band_high_hz":400.0,"repetition_separation":false,"repetition_max_lag":64,"repetition_weight":0.8,"output_format":"wav","output_bit_depth":24,"output_float":false,"bitrate_kbps":0,"stem_template":"{source} - {stem}","stem_peak_normalize":false,"stem_peak_target":1.0,"write_tags":false,"stream_block_samples":0,"workers":0}"#,
    ),
    (
        "music_video_rip",
        "Music video auto-rip with lyrics and tags (status, detect, rip, identify, lyrics; input, output_dir, container, cut_mode, name_template, lyrics_source, workers, sensitivity, min_clip_ms, max_clip_ms, silence_db, min_silence_ms, boundary_window_ms)",
        r#"{"container":"source","cut_mode":"stream_copy","name_template":"{index:02} - {title}","lyrics_source":"auto","write_tags":true,"write_cover":true,"write_lyrics_sidecar":true,"overwrite":false,"sensitivity":0.5,"min_clip_ms":10000,"max_clip_ms":0,"silence_db":-45.0,"min_silence_ms":400,"boundary_window_ms":1500}"#,
    ),
    (
        "intro_credits_markers",
        "Find, edit, and export intro, recap, preview, and end-credits markers from real audio and video (analyze, markers, export; source, sources, output, sidecar, overwrite, save, marker, index, kind, start_ms, end_ms, note, formats, duration_ms, sample_fps, black_threshold, black_spread, black_min_ms, silence_threshold_db, silence_min_ms, audio_block_ms, match_threshold, match_min_ms, match_step_ms, repeat_search_seconds, intro_min_ms, credits_edge_density, credits_min_ms, credits_tail_share, min_confidence, max_frames, workers, auto_skip)",
        r#"{"sample_fps":2.0,"black_threshold":16,"black_spread":24,"black_min_ms":400,"silence_threshold_db":-45.0,"silence_min_ms":700,"audio_block_ms":200,"match_threshold":0.82,"match_min_ms":3000,"match_step_ms":1000,"repeat_search_seconds":120,"intro_min_ms":5000,"credits_edge_density":20.0,"credits_min_ms":4000,"credits_tail_share":0.35,"min_confidence":0.35,"max_frames":0,"workers":0,"auto_skip":false}"#,
    ),
    (
        "audio_ducking",
        "Broadcast sidechain ducking and per-source routing (duck, route, status; sources, output, tracks_dir, monitor, format, bitrate_kbps, threshold_db, ratio, amount_db, attack_ms, release_ms, hold_ms, max_output_tracks)",
        r#"{"threshold_db":-24.0,"ratio":4.0,"amount_db":18.0,"attack_ms":10.0,"release_ms":250.0,"hold_ms":120.0,"max_output_tracks":6}"#,
    ),
    (
        "desktop_audio_loopback",
        "Desktop audio loopback capture (list, select, start, stop, status; device, device_name, kind, enabled, output, native_format, sample_rate, channels, bit_depth, sync_offset_ms, duration_ms, queue_limit_ms, chunk_frames, write_buffer_bytes, poll_interval_ms, resource_mode, wav_format, label)",
        r#"{"sample_rate":48000,"channels":2,"bit_depth":16,"sync_offset_ms":0,"native_format":false,"poll_interval_ms":10,"resource_mode":"auto","wav_format":"auto"}"#,
    ),
    (
        "generation_loss_detection",
        "Generation loss detection (analyze). Inspect video GOPs, quantization and decoded artifacts per shot. Optional output is a JSON report. Frame positions start at zero and frame_count=0 runs to the end.",
        r#"{"frame_start":0,"frame_count":0,"sensitivity":50.0,"cut_threshold":30.0,"min_repetitions":3,"workers":0,"yolo":false}"#,
    ),
    (
        "processing_extensions",
        "User-installable processing extensions (list, install, remove, enable, disable, order, save, process). A frame source, video filter or audio filter a user installs, described by the product's own C interface and run in its own worker process, so a faulty extension is bypassed instead of ending the run. Process streams DISCRGBA picture sequences and WAVE audio under the active memory budget; workers=0 schedules dynamically from available resources.",
        PROCESSING_EXTENSIONS_DEFAULTS_JSON,
    ),
    (
        "target_quality_encoding",
        "Per-scene target quality encoding (encode, source, output MP4). Lowest measured size meeting target_quality (0–100 multiscale XYB) on every frame. shortfall=fail preserves the destination, report publishes with a warning.",
        TARGET_QUALITY_DEFAULTS_JSON,
    ),
    (
        "beat_analysis",
        "Music beat and tempo analysis (analyze, export, split; input, output, overwrite, sensitivity, tempo_min_bpm, tempo_max_bpm, window_ms, beats_per_bar, tempo_window_seconds, tempo_change_tolerance_percent, split_mode, split_format, write_bpm_tag, workers)",
        BEAT_ANALYSIS_DEFAULTS_JSON,
    ),
    (
        "scene_cut",
        "Scene cut, black frame and freeze frame detector and scene cutter (analyze, export, cut; source, output, cut_mode, bitrate_kbps, stream_copy, adaptive_window, black_min_frames, black_spread, black_threshold, block_change_percent, block_delta, block_size, cut_gap_frames, cut_margin_percent, freeze_min_frames, freeze_threshold, histogram_bins, max_frames, overwrite, workers)",
        SCENE_CUT_DEFAULTS_JSON,
    ),
    (
        "spectral_audio_editor",
        "Spectral audio editor (analyze, select, attenuate, remove, heal, undo, redo, preview, export, status, reset; source, track, start_ms, end_ms, low_hz, high_hz, channel, gain_db, fft_size, hop_size, fade_ms, history_limit, spectrogram_columns, spectrogram_rows, hardware, output, format, bitrate_kbps)",
        r#"{"fft_size":2048,"hop_size":512,"fade_ms":10.0,"history_limit":32}"#,
    ),
    (
        "audio_fingerprint",
        "Acoustic fingerprint matching across files and folders after re-encoding, gain change or trimming (status, fingerprint, scan, match, index; source, sources, audio_track (primary, all or a one-based track number), index_path, threshold_percent, min_match_seconds, analysis_sample_rate, fft_size, hop_samples, max_peaks_per_frame, max_times_per_hash, min_freq_hz, max_freq_fraction, relative_floor, frame_dynamic_floor, peak_neighbours, floor_window_bins, pair_frame_distances, max_pair_frame_distance, frequency_bins_per_bucket, hash_dt_hz, offset_hz, workers, recursive, prune, reindex)",
        r#"{"audio_track":"primary","threshold_percent":40.0,"min_match_seconds":3.0,"analysis_sample_rate":16000,"fft_size":4096,"hop_samples":1024,"max_peaks_per_frame":8,"max_times_per_hash":8,"min_freq_hz":70.0,"max_freq_fraction":0.92,"relative_floor":0.3,"frame_dynamic_floor":0.001,"peak_neighbours":2,"floor_window_bins":16,"pair_frame_distances":[1,2,4],"max_pair_frame_distance":4,"frequency_bins_per_bucket":32,"hash_dt_hz":16.0,"offset_hz":64.0,"workers":0,"recursive":true}"#,
    ),
    (
        "cd_rip",
        "Audio CD rip into the library (status, drives, inspect, cdtext, rip; source, output_dir, tracks, output_format, name_template, write_tags, write_track_sheet, include_pregap, overwrite, bitrate_kbps, extraction_mode, verify_reads, max_rereads, jitter_correction, overlap_frames, read_offset_samples, abort_on_unrecoverable, block_frames, transfer_frames)",
        r#"{}"#,
    ),
    (
        "radio_hub",
        "Internet radio catalog, ICY live stream recording, automatic song splitting, ad filtering, wishlist auto-capture, parallel multi-station recording, and scheduled recordings",
        r#"{"output_format":"source","split_songs":true,"skip_ads":true}"#,
    ),
    (
        "audials_autotag",
        "Media wishlist matching, auto-chapter track splitting, and cover-art and metadata enrichment for captured streams and audio conversions (status, analyze, split, wishlist, enrich, embed_cover; source, output_dir, output, metadata, cover, output_format, silence_threshold_db, min_silence_seconds, detect_fades, padding_ms, min_track_seconds, name_template, write_tags, embed_cover, album, artist, genre, match_genre, wishlist_dir)",
        r#"{"silence_threshold_db":-54.0,"min_silence_seconds":0.3,"detect_fades":true,"padding_ms":150,"output_format":"source","name_template":"{index:02} - {artist} - {title}","write_tags":true,"embed_cover":true,"match_genre":true,"min_track_seconds":0.0}"#,
    ),
    (
        "podcast_hub",
        "Podcast RSS/Atom/Podlove feed subscriptions, episode discovery, search, format-converting downloads, and scheduled auto-sync",
        r#"{"output_format":"source","auto_download":true,"keep_latest":5}"#,
    ),
    (
        "audiobook_hub",
        "Audiobook chapter detection, tagged chapter splitting, and chapter-marked M4B packaging",
        r#"{"output_format":"flac","silence_threshold_db":-45.0,"min_silence_seconds":1.2}"#,
    ),
    (
        "premiere_ingest",
        "Premiere ingest pre-work (status, analyze, plan, render, split, proxy; input, output, proxy_output, output_dir, frame_rate, codec, rate_control, target_bitrate, max_bitrate, crf, preset, stem_layout, proxy_scale, resource_mode)",
        r#"{"stem_layout":"track","proxy_scale":"quarter"}"#,
    ),
    (
        "crash_safe_recover",
        "Crash-safe MP4 recovery (finish the interrupted hybrid recordings at a path, then report what each holds)",
        r#"{}"#,
    ),
    (
        "recording_recovery_prompt",
        "Crash recovery prompt and unfinished-recording list (action list, recover, keep_partial, discard or restore; path)",
        "{}",
    ),
    (
        "hw_encoder_tuning",
        "Hardware encoder tuning (platform, rate control, picture group, negotiation)",
        "{}",
    ),
    (
        "workload_scheduler",
        "NPU/GPU/CPU/DSP workload scheduler (devices, routing, execution plans)",
        "{}",
    ),
    (
        "accel_kernels",
        "Accelerator kernel capabilities and dispatch (scan, bindings, receipts)",
        "{}",
    ),
    (
        "codec_widgets",
        "Codec telemetry and HDR colour widgets (state, commands)",
        "{}",
    ),
    (
        "preview_viewport",
        "Preview viewport media/image framing, colour management, alpha compositing, safe-area guides, compare and broadcast scopes (action inspect|transform|compare|guides|scopes, source, source_a, source_b, output, frame, time_ms, timecode, fit, resampler, zoom, pan_x, pan_y, compare_mode, compare_align, tone_map, accelerator)",
        r#"{}"#,
    ),
    (
        "subtitle_search",
        "Subtitle search by title, year, language and file identity. Search a local catalog or enable online lookup for a service URL. Download a chosen match_id as a sidecar or embedded track.",
        "{}",
    ),
    (
        "watch_state",
        "Local anonymous Continue Watching and resume state. Continue lists unfinished items. Resume decodes the saved position. Clear removes one item or all saved entries. For a disc, specify a one-based title.",
        "{}",
    ),
    (
        "dvd_remote",
        "DVD or Blu-ray virtual remote and live playback engine. Accepts directories, ISO/IMG images, or optical drives; supports inspect, status, press, jump, keymap, frame export, and native remote window control.",
        r#"{"contract_version":2}"#,
    ),
    (
        "vhs_calibration",
        "Tape calibration (source, output, size, levels, setup, border, chroma, delay limit, reference, crop border)",
        r#"{}"#,
    ),
    (
        "vhs_restore",
        "Tape restoration (source, output, size, field order, deinterlace, tracking, jitter limit, head switch, chroma alignment, tbc, hum, hiss, wow flutter, clicks, dc)",
        r#"{}"#,
    ),
    (
        "legacy_intake",
        "Legacy tape and container intake (probe, inspect, demux, convert, remux, batch survey, Premiere rate control and mezzanine)",
        r#"{}"#,
    ),
    (
        "radio_podcast",
        "Streaming internet radio ICY capture with song splitting and ID3 tags, parallel multi-station capture, requested-track wishlist, podcast subscriptions, RSS/Atom download, playlist import, and recurring recordings",
        r#"{}"#,
    ),
    (
        "restore_presets",
        "Restoration and upscale presets (list, show, plan, apply, status; id, source, output, preset, target_height, container, width, height, target, ask)",
        r#"{}"#,
    ),
    (
        "studio_compositor",
        "Report compositor status or render a show or live scene set to a still image or video (action status or render, show or show_file, scene, sources or sources_file, output, width, height, bit_depth, transparent, cancel_file, accelerator, workers, layout, transition, transition_to_scene, transition_progress, frames, fps, fps_num, fps_den, cfr, frame_durations_ms, codec, rate_control, passes, bitrate_kbps, max_bitrate_kbps, qp, crf, keyframe_interval, b_frames, profile, color_space, full_range, audio_source, audio_tracks, audio_bitrate_kbps, audio_resync)",
        "{}",
    ),
    (
        "delivery_presets",
        "Delivery presets and compatibility estimation (list, catalog, plan, add, replace, remove, import, export; preset, duration_seconds, file, output, overwrite, catalog, overrides)",
        r#"{}"#,
    ),
    (
        "captions",
        "Closed captions (source, output, format, frame rates, offset, overlap policy, line limits, CEA channel)",
        r#"{}"#,
    ),
    (
        "render_delay",
        "Hold a studio source's pictures back so it lines up with the other sources (set, clear, status, list; source, delay_ms, delay_frames, unit, enabled, frame_rate_num, frame_rate_den)",
        r#"{}"#,
    ),
    (
        "source_scroll",
        "Scroll a studio source's picture over time in any direction (set, clear, pause, resume, reset, status, list; source, speed_x, speed_y, edge_mode, bounds_x, bounds_y, paused, enabled)",
        r#"{}"#,
    ),
    (
        "streaming_outputs",
        "Manage live streaming destinations, multi-destination fan-out with backup failover, bitrate ladders, reconnect backoff, recording templates, the virtual camera and stream hotkeys",
        "{}",
    ),
    (
        "composition_outputs",
        "Name the Studio's compositions and give each one its own streaming destination, recording destination, preview sink and resource budget (status, list, add, remove, rename, enable, disable, bind, unbind, budget, start, stop, restart, check); starting, stopping or restarting one composition leaves the others and the shared preview and program output alone",
        r#"{}"#,
    ),
    (
        "stream_health",
        "Live network stream health over SRT, RTMP, RTMPS and WHIP (status, sample, ladder, thresholds, evaluate, window, protocol, clear, reset); a telemetry ring of round-trip time, jitter, packet loss, delivered bitrate and dropped frames drives the adaptive bitrate ladder",
        "{}",
    ),
    (
        "capture_performance",
        "Live capture and recording performance monitoring (status, thresholds, enable, disable, reset, summary): CPU and memory load, render, encoder and output write time, dropped frames and audio underruns raise runtime-configurable warnings without ever stopping or discarding the recording",
        "{}",
    ),
    (
        "jpeg2000",
        "JPEG 2000 image and Motion JPEG 2000 video codec (probe, encode_image, decode_image, encode_video, decode_video, transcode, verify, status) across raw J2K codestreams, JP2 files, and MP4/MOV/MJ2 containers with lossless 5/3 and lossy 9/7 wavelets, alpha channels, and high bit depths",
        "{}",
    ),
    (
        "disc_mastering",
        "Optical disc burn and mastering (list_burners, master_iso, append_session, author_dvd, author_bdmv, author_cdda, author_mp3_cd, verify, burn_disc, burn_audio_cd)",
        r#"{"filesystem":"iso9660_udf","write_speed":0,"verify_after_burn":true,"finalize_disc":true,"mp3_bitrate_kbps":192}"#,
    ),
    (
        "live_chapter_markers",
        "Live recording chapter markers and manual split (add_marker, list_markers, rename_marker, remove_marker, split_now, pause, resume, status; embed_chapters and recover offline)",
        "{}",
    ),
    (
        "watch_folder_auto_convert",
        "Watch folders and convert finished video, audio and disc-image files to a delivery profile (status, list, scan, run, watch, stop, cancel, retry; folders, output_dir, delivery_profile, move_originals, settle_ms, include_subfolders, workers, max_attempts, scan_depth, poll_ms, reconcile_interval_ms, backoff_floor_ms, backoff_ceiling_ms, backoff_growth)",
        r#"{}"#,
    ),
    (
        "conversion_queue_completion_actions",
        "Completion actions for the watch-folder conversion queue (status, configure, start, cancel; power none sleep shutdown, countdown_seconds, failed_jobs skip proceed, backend os simulated, offset, limit)",
        r#"{"power":"none","countdown_seconds":60,"failed_jobs":"skip","backend":"os"}"#,
    ),
    (
        "conversion_profiles",
        "Batch conversion profiles and NLE marker sidecars (list, load, save, validate, apply, export; profile, name, overrides, markers, source, output, reference, export_format, csv_delimiter, export_frame_rate). CFR, VBR 1/2-pass, CQP/CRF/CBR, intra-frame mezzanine codecs, lossless FFV1 and routed stems; markers as standard XML plus JSON manifest, JSON manifest only, streamed CSV or EDL",
        "{}",
    ),
    (
        "radio_recorder",
        "Internet radio station recording, multi-station capture, ICY track splitting, wishlist matching, history, and scheduled radio recordings (status, stations_list, station_add, station_remove, record_station, record_multi, wishlist_list, wishlist_add, wishlist_remove, schedule_list, schedule_add, schedule_remove, schedule_run_due, history)",
        "{}",
    ),
    (
        "radio_song_history",
        "Persistent history of recently played radio songs: record each played song with its station, title, artist and start/end times, browse, search, filter and export the history, save songs that already finished playing later when retained recordings or buffer data are available, and prune entries with a user-chosen retention window (status, record, list, search, filter, export, save_audio, prune, remove, clear; workers)",
        "{}",
    ),
    (
        "podcast_manager",
        "Podcast feed subscriptions, RSS/Atom episode discovery, episode download/transcoding, and scheduled polling (status, list_subscriptions, subscribe, unsubscribe, refresh, episodes, download_episode, schedule_set, schedule_run_due)",
        "{}",
    ),
    (
        "color_scopes",
        "Colour grading, cube look up tables and picture scopes across MP4/MOV/MKV video and PNG/JPEG/BMP/PPM pictures (measure, grade or export_lut; source, output, report, frame, timestamp_ms, timestamp_seconds, alpha, output_depth, lut, lut_edge, lut_intensity, workers, scopes, vectorscope_cells, histogram_bins, the shadow, midtone and highlight wheels, pivot, curve_points, keys)",
        r#"{"scopes":"all","vectorscope_cells":32,"histogram_bins":256,"lut_intensity":1,"workers":0}"#,
    ),
    (
        "live_private_data_redaction",
        "Private data redaction for studio preview, recording, streaming and recorded video. Configure live protection, inspect window IDs, preview a frame or export a redacted movie.",
        r##"{"enabled":false,"emails":true,"phones":true,"cards":true,"protected_windows":[],"regions":[],"style":"solid","color":"#000000","strength":16,"padding":3,"contrast":36,"min_height":5,"tolerance":0.28,"workers":0,"bitrate_kbps":0}"##,
    ),
    (
        "motion_tracking_masks",
        "Motion tracking masks: track points and planar regions forward and backward, draw bezier and shape masks with rotation, feathering, expansion, inversion and keyframes, and apply the tracked masks to blur, colour correction, sharpening and compositing with precision preservation (status, track, save_masks, load_masks, apply; source, output, points, regions, masks, masks_file, track_file, path, frame, direction, step, pyramid_levels, window, search_radius, max_iterations, confidence_floor, feather, expansion, opacity, blur_radius, sharpen_amount, bitrate_kbps, output_depth, alpha, workers, report)",
        r#"{"step":1,"direction":"both","pyramid_levels":3,"window":7,"search_radius":48,"max_iterations":24,"confidence_floor":0.05,"feather":0.0,"expansion":0.0,"opacity":1.0,"blur_radius":8,"sharpen_amount":0.75,"workers":0,"bitrate_kbps":8000,"output_depth":"source","alpha":"preserve"}"#,
    ),
    (
        "caption_burn_in",
        "Live closed-caption and subtitle burn-in: live capture packet burn-in, CEA-608/708 capture decoding, timed-text MP4 muxing, simultaneous sidecar generation and styled glyph burn-in (report, preview, burn, inject, decode_cea, live_start, live_ingest, live_status, live_stop; source, video, output, embedded_output, burned_output, sidecars, sidecar_dir, connection, format, embed_subtitle, burn_in, cea_channel, packet_hex, sei_hex, text, packets, frame, timestamp_ms, duration_ms, service, output_depth, codec, bitrate_kbps, rate_control, quality, gop, workers, font size, line spacing, position, anchor, margins, offsets, wrap width, fill and edge colour and opacity, background box colour, opacity and padding, canvas colour, strip_metadata, overwrite, yolo)",
        r#"{}"#,
    ),
    (
        "iso_archive",
        "Bit-exact optical disc archive and verification (dump, manifest, verify, browse, extract; source, output, output_dir, destination, manifest, layout, sector_stride, retry_count, retry_backoff_ms, fill_policy, fill_pattern, workers, chunk_sectors, overwrite, write_bin, write_iso, write_cue, write_manifest, paths, all, track, include, exclude)",
        r#"{"sector_stride":1,"retry_count":3,"retry_backoff_ms":0,"fill_policy":"fail","workers":0,"chunk_sectors":32,"overwrite":"refuse","write_bin":true,"write_iso":false,"write_cue":true,"write_manifest":true}"#,
    ),
    (
        "spherical_video",
        "Spherical video: inspect, preview, still, stabilize, reframe or convert 360/180 footage (source or source_path, output, source_projection, projection, stereo, stereo_half_size, swapped_eyes, view_yaw, view_pitch, view_roll, view_fov, start_seconds, duration_seconds, width, height, fps, bitrate_kbps, workers, horizon_strength, horizon_smoothing, horizon_max_roll, keyframe_interpolation, bezier_x1, bezier_y1, bezier_x2, bezier_y2, view_keyframes, overlay_text, overlay_color, overlay_yaw, overlay_pitch, overlay_scale, overlay_opacity, overlay_image, write_metadata)",
        "{}",
    ),
    (
        // Settings::default preserves the 16-sample minimum from 486cf20d,
        // src/faded_color_restoration.rs:827.
        "faded_color_restoration",
        "Faded color restoration (analyze or restore a recording with per-shot neutral balance, black and white percentiles, chroma recovery, lighting protection, temporal smoothing in seconds, runtime-configurable accelerator policy, min_chroma_tile in chroma samples per axis and decoded read_cache_frames)",
        r#"{"strength":1.0,"balance_strength":1.0,"contrast_strength":1.0,"color_strength":1.0,"black_percentile":1.0,"white_percentile":99.0,"target_black":0.02,"target_white":0.98,"target_chroma":0.09,"neutral_radius":0.085,"lighting_protection":1.0,"cut_threshold":0.22,"temporal_smoothing":0.4,"drift_tracking":0.5,"workers":0,"read_cache_frames":0,"accelerator":"auto","min_chroma_tile":16,"bitrate_kbps":0}"#,
    ),
    (
        "clip_color_match",
        "Clip colour matching against a reference clip or frame (analyze, preview, match, export_lut; reference, targets, output, output_dir, report, frame, timestamp_ms, timestamp_seconds, alpha, output_depth, match_strength, attributes, consistency, consistency_window, distribution_bins, analysis_frames, iterations, damping, contrast_damping, lut_edge, workers)",
        r#"{"match_strength":1.0,"attributes":["exposure","white_balance","contrast","saturation","color_distribution"],"consistency":"sequence","consistency_window":3,"distribution_bins":12,"analysis_frames":6,"iterations":12,"damping":0.7,"contrast_damping":0.6,"lut_edge":33,"workers":0}"#,
    ),
    (
        "lip_sync_correction",
        "Lip-sync correction for speech in MP4, MOV, M4V, MKV, WebM, and single- or multi-segment PCM AVI. Analyze mouth motion and speech activity, shift audio by a constant offset, correct gradual drift, or apply per-segment timing for abrupt jumps while preserving pitch and configuring output audio codec, bit depth, and bitrate. fade_ms sets the raised-cosine crossfade applied at internal segment boundaries in milliseconds; zero hard-cuts the seam and the fade never exceeds search_ms.",
        LIP_SYNC_DEFAULTS,
    ),
    (
        "video_stabilizer",
        "Two-pass video stabilisation over MP4/MOV/MKV/AVI footage with phase-correlation and block-matching motion estimation, configurable smoothing, crop, zoom and mirror borders, and rolling-shutter scanline compensation (source, output, smoothing_window, strength, max_shift, border, rolling_shutter, readout_ms, estimator, block_size, search_range, estimator_scale, workers, bitrate_kbps, audio_bitrate_kbps)",
        r#"{"smoothing_window":31,"strength":1.0,"max_shift":24.0,"border":"crop","rolling_shutter":false,"readout_ms":16.0,"estimator":"both","block_size":32,"search_range":16,"estimator_scale":1,"workers":0,"bitrate_kbps":4000,"audio_bitrate_kbps":0}"#,
    ),
    (
        "media_version_grouping",
        "Library versions by recording (scan or list a root, group, ungroup, prefer or restore members, with recursive scanning, samples, similarity_percent, tagged_percent, tolerance_ms and workers)",
        r#"{"recursive":true,"samples":12,"similarity_percent":90.0,"tagged_percent":78.0,"tolerance_ms":1000,"workers":0}"#,
    ),
    (
        "library_tag_naming",
        "Library tag naming rules (list, configure, preview, apply, presets, save_preset, load_preset, delete_preset or reset; with root, rules, folders, collision, case, separator, recursive, workers, template, folder_template and preset)",
        r#"{"rules":[],"folders":"keep","collision":"rename","case":"as_is","separator":" - ","recursive":true,"workers":0}"#,
    ),
    (
        "portable_device_transfer",
        "Transfer selected library items, playlists or collections to a connected portable, removable or network destination (scan, plan, transfer, status, profile_save, profile_list or profile_delete; destination, format, height, folder_template, file_template, include_subtitles, include_artwork, collision, verify, workers, reserve_bytes, items, playlist, collection, root, name)",
        r#"{"format":"source","height":0,"folder_template":"{title}","file_template":"{title}","include_subtitles":true,"include_artwork":true,"collision":"rename","verify":true,"workers":0,"reserve_bytes":0}"#,
    ),
    (
        "library_export",
        "Offline library metadata and cover art export (scan, read, export, extract_art or embed_art, with root, source, art, target, kinds, workers, output, collision, dry_run, embed, xml_indent, title, year, plot, genre, studio, director, actors, rating, showtitle, season, episode, folder and NFO templates and art names)",
        r#"{"target":"kodi","collision":"rename","workers":0,"dry_run":false,"embed":false,"xml_indent":true}"#,
    ),
    (
        "library_search",
        "Search the local media library index (search, save, list_saved, delete_saved, index or reindex; root, directory, workers, digest, include_nfo, query, format, year_min, year_max, resolution, codec, audio_language, subtitle_language, genre, collection, person, actor, director, artist, album_artist, album, composer, track_number, disc_number, min_bitrate_bps, max_bitrate_bps, has_chapters, has_cover_art, min_duration_seconds, max_duration_seconds, has_duplicate, refresh, fields, sort, limit, offset, saved, name). Setting include_nfo=false stops reading NFO files but keeps credits already applied via apply_credits or edit_credits.",
        "{}",
    ),
    (
        "actor_director_tag_search",
        "Search library media by actor and director (local catalog default with optional user-triggered concurrent online metadata search through configurable sources, streaming matches, and conflict-safe credit application that preserves user edits; search, online_search, apply_credits, edit_credits, list_edits, clear_edits, sources, index, reindex; include_nfo defaults to library.credits.include_nfo). Setting include_nfo=false stops reading sibling NFO and single-movie folder movie.nfo files during search while keeping credits already applied via apply_credits or edit_credits.",
        r#"{"online":false,"role":"any","match_mode":"contains","conflict_policy":"preserve_user_edits","include_nfo":true,"write_nfo":false,"timeout_ms":15000,"workers":0,"source_workers":0}"#,
    ),
    (
        "media_metadata",
        "In-house descriptive, technical, chapter, cover-art and stream metadata extraction for the audio, video and image containers the library carries (path or root, fields, workers)",
        "{}",
    ),
    (
        "midi_control",
        "MIDI control-surface mapping for studio and library actions (devices, state, profiles, actions, profile_save, profile_delete, profile_activate, profile_export, profile_import, bind, unbind, learn_start, learn_cancel, feedback, run, listen)",
        "{}",
    ),
    (
        "teletext_subtitles",
        "Teletext subtitles in MPEG transport recordings. Inspect services, extract SRT, WebVTT or TTML, or embed DVB timed text in a TS (source, output, page, language, format, pid, output_pid, charset, boxes, timeline, final_hold_ms, workers, resource_mode)",
        r#"{"page":0,"pid":0,"language":"auto","charset":"auto","format":"srt","boxes":"auto","timeline":"media","final_hold_ms":3000,"output_pid":0,"workers":0,"resource_mode":"auto"}"#,
    ),
    (
        "rolling_shutter",
        "Rolling-shutter correction for video: measures the per-row shear and the inter-frame motion of the real pictures and de-skews, de-wobbles and removes partial-exposure distortion (analyze, correct or preview; source, output, report, correction_strength, wobble_strength, scan_direction, readout_ms, exposure_ms, smoothing_window, search_radius, shear_sample_rows, analysis_height, refinements, border, workers, bitrate_kbps, audio_bitrate_kbps, frame, timestamp_ms)",
        r#"{"correction_strength":1,"wobble_strength":0.5,"scan_direction":"auto","readout_ms":0,"exposure_ms":0,"smoothing_window":0,"search_radius":0,"shear_sample_rows":24,"analysis_height":0,"refinements":4,"border":"reflect","workers":0,"bitrate_kbps":8000,"audio_bitrate_kbps":256}"#,
    ),
    (
        "timecode_slate",
        "SMPTE timecode burn-in, broadcast slate card and title/action safe-area guides (burn, slate or guides; source, output, report, output_depth, codec, bitrate_kbps, rate_control, quality, gop, clock rate and start reading, timecode position and size, slate words and background, safe-area percentages, guide style)",
        r#"{}"#,
    ),
    (
        "video_capture_device",
        "Native video capture device source for UVC webcams, HDMI and USB capture cards and analogue grabbers (list, configure, controls, set_control, start, stop, status; device, width, height, pixel_format, frame_rate, input, control, value, output, container, video_codec, bitrate_kbps, duration_ms)",
        r#"{}"#,
    ),
    (
        "png_sequence",
        "PNG image-sequence export: every requested frame of a movie becomes a numbered PNG file through the native PNG encoder (source, output directory, colour type RGB or RGBA, bit depth 8 or 16, compression level 0 to 9, automatic or named row filter, Adam7 interlacing, worker threads, reader frame cache capacity, file name pattern, frame range and frame rate)",
        r#"{}"#,
    ),
    (
        "tga_sequence_export",
        "Targa image-sequence export from a media or still source, or from a timeline edit (source, timeline, reels, output path template or directory, frame range, frame rate, 24 or 32 bit truecolour with alpha, run-length compression, image origin and pixel order, numbering padding and start number, background colour, workers)",
        r#"{}"#,
    ),
    (
        "copy_repair",
        "Repair a damaged media file or disc folder from verified duplicate copies (source, copies, output, action, workers, block_size, min_match_percent, expected_sha256, overwrite, resource_mode)",
        "{}",
    ),
    (
        "verified_copy_repair",
        "Verified copy repair compatibility operation (source, copies, output, action, workers, block_size, min_match_percent, expected_sha256, overwrite, resource_mode)",
        "{}",
    ),
    (
        "playback_loops",
        "A-B playback loops (set, list, delete, clear, activate, export). Save and repeat a named span. Export to a new movie or audio file, or set overwrite to replace an existing clip. The source is always protected.",
        r#"{}"#,
    ),
    (
        "post_save_verification",
        "Post-save verification of a rip, recording, or conversion against its source and the job requirements (verify, list, review, reverify; source, output, id, job, expected_chapters, expected_runtime_ms, audio_languages, subtitle_languages, expected_audio_tracks, expected_subtitle_tracks, status, note, check_chapters, check_runtime, check_tracks, check_timing, check_languages, check_quality, runtime_tolerance_ms, chapter_tolerance, timing_tolerance_ms, quality_samples, psnr_floor_db, ssim_floor, identify_languages, measure_quality, auto_verify, workers, queue_dir)",
        r#"{}"#,
    ),
];

/// Key, description, unit, default, inclusive lower bound, and optional
/// inclusive upper bound (`None` = uncapped). The same bounds drive the
/// operation, settings editor and remote parameter schema.
pub const AD_THRESHOLDS: &[(&str, &str, Unit, i64, i64, Option<i64>)] = &[
    ("ad_breaks.silence_db", "Silence ceiling (dBFS)", Unit::Decibels, -45, -120, Some(0)),
    ("ad_breaks.silence_ms", "Minimum quiet interval", Unit::Milliseconds, 600, 100, None),
    ("ad_breaks.black_luma", "Black luma ceiling", Unit::Level, 24, 0, Some(255)),
    ("ad_breaks.black_spread", "Black luma spread", Unit::Level, 18, 0, Some(255)),
    ("ad_breaks.black_chroma", "Black chroma deviation", Unit::Level, 12, 0, Some(128)),
    ("ad_breaks.black_ms", "Minimum black interval", Unit::Milliseconds, 300, 100, None),
    ("ad_breaks.chapter_ms", "Minimum automatic chapter spacing", Unit::Milliseconds, 2000, 0, None),
    ("ad_breaks.scene_percent", "Scene change distance (%)", Unit::Level, 55, 1, Some(100)),
    ("ad_breaks.logo_percent", "Corner detail loss (%)", Unit::Level, 60, 1, Some(100)),
    ("ad_breaks.level_db", "Audio level change", Unit::Decibels, 5, 1, Some(80)),
    ("ad_breaks.spectrum_percent", "Audio band change (%)", Unit::Level, 30, 1, Some(100)),
    ("ad_breaks.repeat_ms", "Repeated sequence length", Unit::Milliseconds, 2500, 500, None),
    ("ad_breaks.min_ad_ms", "Shortest commercial break", Unit::Milliseconds, 8000, 1000, None),
    ("ad_breaks.max_ad_ms", "Longest commercial break (0 for unlimited)", Unit::Milliseconds, 0, 0, None),
    ("ad_breaks.score", "Minimum evidence score", Unit::Level, 65, 1, Some(100)),
    ("ad_breaks.snap_ms", "Maximum sync sample adjustment", Unit::Milliseconds, 2000, 0, None),
    ("ad_breaks.stream_chunk_bytes", "Streaming chunk size (0 for automatic)", Unit::Bytes, 0, 0, None),
    ("ad_breaks.audio_working_bytes", "Audio working reservation (0 for automatic)", Unit::Bytes, 0, 0, None),
];

/// Live capture frame-classifier and commercial-skip thresholds.
/// Key, description, unit, default, inclusive lower bound, and inclusive upper bound.
/// Every threshold is runtime-configurable through settings, CLI flags, RPC, and UI.
pub const LIVE_AD_SKIP_THRESHOLDS: &[(&str, &str, Unit, i64, i64, i64)] = &[
    ("capture.ad_skip_chroma_min", "Bright commercial chroma saturation floor", Unit::Level, 125, 0, 255),
    ("capture.ad_skip_luma_min", "Bright commercial mean luma floor", Unit::Level, 90, 0, 255),
    ("capture.ad_skip_motion_min", "Commercial motion energy floor", Unit::Level, 8, 0, 765),
    ("capture.ad_skip_black_luma_max", "Black frame mean luma ceiling", Unit::Level, 12, 0, 255),
    ("capture.ad_skip_dark_luma_max", "Dark pixel luma ceiling", Unit::Level, 24, 0, 255),
    ("capture.ad_skip_bright_luma_min", "Bright pixel luma floor", Unit::Level, 180, 0, 255),
    ("capture.ad_skip_dark_scene_luma_max", "Dark commercial scene mean luma ceiling", Unit::Level, 72, 0, 255),
    ("capture.ad_skip_dark_pct_min", "Dark commercial pixel coverage floor (%)", Unit::Level, 60, 0, 100),
    ("capture.ad_skip_grayscale_chroma_max", "Grayscale commercial chroma ceiling", Unit::Level, 12, 0, 255),
    ("capture.ad_skip_low_sat_chroma_max", "Low-saturation commercial chroma ceiling", Unit::Level, 48, 0, 255),
    ("capture.ad_skip_static_motion_max", "Static commercial slate motion ceiling", Unit::Level, 2, 0, 765),
    ("capture.ad_skip_audio_gate_dbfs_tenths", "Active audio gate threshold (tenths of dBFS)", Unit::Decibels, -480, -2000, 0),
    ("capture.ad_skip_audio_loud_dbfs_tenths", "Loud commercial audio floor (tenths of dBFS)", Unit::Decibels, -100, -2000, 0),
    ("capture.ad_skip_credits_dark_pct_min", "Scrolling credits minimum dark coverage (%)", Unit::Level, 65, 0, 100),
    ("capture.ad_skip_credits_bright_pct_min", "Scrolling credits minimum bright coverage (%)", Unit::Level, 2, 0, 100),
    ("capture.ad_skip_credits_bright_pct_max", "Scrolling credits maximum bright coverage (%)", Unit::Level, 28, 0, 100),
    ("capture.ad_skip_credits_chroma_max", "Scrolling credits maximum chroma saturation", Unit::Level, 18, 0, 255),
    ("capture.ad_skip_credits_motion_min", "Scrolling credits minimum motion energy", Unit::Level, 2, 0, 765),
];

/// Post-save verification runtime knobs. Key, label, value type, unit,
/// default, inclusive lower bound, and optional inclusive upper bound. These
/// feed the settings editor, the CLI, the RPC surface, and the operation
/// request merge, so every check and tolerance is runtime-configurable.
pub const POST_SAVE_VERIFICATION_THRESHOLDS: &[(&str, &str, ValueType, Unit, f64, f64, Option<f64>)] = &[
    ("post_save_verification.runtime_tolerance_ms", "Runtime difference allowance (milliseconds)", ValueType::Int, Unit::Milliseconds, 500.0, 0.0, None),
    ("post_save_verification.chapter_tolerance", "Chapter count difference allowance", ValueType::Int, Unit::Count, 0.0, 0.0, None),
    ("post_save_verification.timing_tolerance_ms", "Stream timing difference allowance (milliseconds)", ValueType::Int, Unit::Milliseconds, 50.0, 0.0, None),
    ("post_save_verification.quality_samples", "Quality sample frames", ValueType::Int, Unit::Count, 6.0, 1.0, None),
    ("post_save_verification.psnr_floor_db", "Minimum mean PSNR (decibels)", ValueType::Float, Unit::Decibels, 30.0, -120.0, None),
    ("post_save_verification.ssim_floor", "Minimum mean SSIM", ValueType::Float, Unit::Ratio, 0.75, 0.0, Some(1.0)),
];

pub const DVD_REMOTE_REPEAT_DELAY_MS: i64 = 250;

#[inline(never)]
fn studio_loop_1(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, unit, default, min, max) in AD_THRESHOLDS {
        let rule = match (min, max) {
            (_, Some(max)) => Rule::BoundedInt { min, max },
            (0, None) => Rule::NonNegative,
            (min, None) => Rule::MinInt { min },
        };
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(i128::from(default)),
            rule,
            BOTH_MODES,
            2,
        ));
    }
    for &(key, label, value_type, unit, default, min, max) in POST_SAVE_VERIFICATION_THRESHOLDS {
        let rule = match (value_type, unit, max) {
            (ValueType::Float, Unit::Ratio, _) => Rule::Fraction,
            (ValueType::Float, _, _) => Rule::AnyFloat,
            (_, _, Some(max)) => Rule::BoundedInt {
                min: min as i64,
                max: max as i64,
            },
            (_, _, None) if min == 0.0 => Rule::NonNegative,
            (_, _, None) => Rule::MinInt { min: min as i64 },
        };
        let value = match value_type {
            ValueType::Float => SettingValue::Float(default),
            _ => SettingValue::Int(default as i128),
        };
        entries.push(descriptor(
            key,
            label,
            value_type,
            unit,
            value,
            rule,
            BOTH_MODES,
            2,
        ));
    }
    for &(key, label, default, rule) in &[
        (
            "post_save_verification.identify_languages",
            "Identify audio and subtitle languages",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.measure_quality",
            "Measure perceptual picture quality",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.auto_verify",
            "Verify automatically after every save",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_chapters",
            "Check the chapter count",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_runtime",
            "Check the runtime",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_tracks",
            "Check the selected track presence",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_timing",
            "Check the stream timing",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_languages",
            "Check the language identification",
            true,
            Rule::Boolean,
        ),
        (
            "post_save_verification.check_quality",
            "Check the perceptual quality",
            true,
            Rule::Boolean,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Bool,
            Unit::None,
            SettingValue::Bool(default),
            rule,
            BOTH_MODES,
            2,
        ));
    }
    entries.push(descriptor(
        "post_save_verification.workers",
        "Worker threads for quality decoding (zero for automatic)",
        ValueType::Int,
        Unit::Count,
        SettingValue::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        2,
    ));
    entries.push(descriptor(
        "post_save_verification.queue_dir",
        "Review queue folder (empty for the data directory)",
        ValueType::Text,
        Unit::Folder,
        SettingValue::Text(String::new()),
        Rule::Text,
        BOTH_MODES,
        2,
    ));
}

#[inline(never)]
fn studio_loop_2(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value, unit, rule) in &[
        ("capture.ad_skip_enter_frames", "Commercial frames before ad skip starts", 6, Unit::Count, Rule::Positive),
        ("capture.ad_skip_resume_frames", "Active video frames before ad skip resumes", 4, Unit::Count, Rule::Positive),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(value),
            rule,
            BOTH_MODES,
            2,
        ));
    }
}

#[inline(never)]
fn studio_loop_3(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, unit, default, min, max) in LIVE_AD_SKIP_THRESHOLDS {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(i128::from(default)),
            Rule::BoundedInt { min, max },
            BOTH_MODES,
            2,
        ));
    }
}

static STUDIO_SPECS_1: &[DescriptorSpec] = &[
    DescriptorSpec::new("pipeline.steps", "Media operations in delivery order, composed in the Operations UI", ValueType::Text, Unit::None, DefaultSpec::Text("[]"), Rule::Text, BOTH_MODES, 1),
    // An empty profile names no published point, so the encoder derives a
    // quantisation step from the bit rate and the picture instead.
    DescriptorSpec::new("vc3.profile", "Published VC-3 profile point, empty to derive one", ValueType::Text, Unit::None, DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 1),
    DescriptorSpec::new("ab_compare.mode", "A/B comparison view: side by side, horizontal or vertical split, amplified difference, or a false-colour error heatmap", ValueType::Text, Unit::Choice, DefaultSpec::Text("side_by_side"), Rule::Choice(&["side_by_side", "split_horizontal", "split_vertical", "difference", "heatmap"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.reference", "A/B comparison reference input: first or second source governs output dimensions and timing", ValueType::Text, Unit::Choice, DefaultSpec::Text("first"), Rule::Choice(&["first", "second"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.alignment", "A/B comparison frame pairing: align video inputs by frame index or presentation time", ValueType::Text, Unit::Choice, DefaultSpec::Text("frame"), Rule::Choice(&["frame", "time"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.split_ratio", "Split position: the fraction of the picture showing the first input", ValueType::Float, Unit::Fraction, DefaultSpec::Float(0.5), Rule::Fraction, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.difference_gain", "Amplification applied to the pixel difference in difference and heatmap views", ValueType::Float, Unit::None, DefaultSpec::Float(1.0), Rule::Positive, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.metrics", "Write a JSON metrics summary beside the comparison output", ValueType::Bool, Unit::None, DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.video_codec", "Comparison video export codec (H.264, H.264 All-Intra, HEVC, or ProRes 422 mezzanine)", ValueType::Text, Unit::Choice, DefaultSpec::Text("h264"), Rule::Choice(&["auto", "h264", "h264_intra", "hevc", "prores", "prores_hq", "prores_lt", "prores_proxy"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.rate_control", "Comparison video rate control mode (VBR, CBR, CRF, CQP, lossless, ABR)", ValueType::Text, Unit::Choice, DefaultSpec::Text("vbr"), Rule::Choice(&["vbr", "cbr", "crf", "cqp", "lossless", "abr"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.multipass", "Comparison video multipass mode (single, quarter_res, or full_res two-pass)", ValueType::Text, Unit::Choice, DefaultSpec::Text("single"), Rule::Choice(&["single", "quarter_res", "full_res"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.video_bitrate_kbps", "Comparison video target bitrate in kilobits per second", ValueType::Int, Unit::KilobitsPerSecond, DefaultSpec::Int(6000), Rule::Positive, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.max_bitrate_kbps", "Comparison video peak bitrate ceiling in kilobits per second (zero auto)", ValueType::Int, Unit::KilobitsPerSecond, DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.qp_crf", "Comparison video constant quality QP / CRF level", ValueType::Int, Unit::Level, DefaultSpec::Int(18), Rule::NonNegative, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.cfr", "Force constant frame rate output on comparison video export", ValueType::Bool, Unit::None, DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.output_fps", "Comparison video export frame rate as a rational or number (e.g. 30000/1001, 60; empty keeps video source cadence or 25 fps for stills)", ValueType::Text, Unit::FramesPerSecond, DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.keyframe_interval", "Comparison video keyframe interval in frames (zero auto, one for all-intra)", ValueType::Int, Unit::Count, DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.preset", "Comparison video encoder preset", ValueType::Text, Unit::Choice, DefaultSpec::Text("balanced"), Rule::Choice(&["ultrafast", "fast", "balanced", "quality", "max_quality", "low_latency"]), BOTH_MODES, 2),
    DescriptorSpec::new("ab_compare.profile", "Comparison video H.264 bitstream profile (baseline, main, high)", ValueType::Text, Unit::Choice, DefaultSpec::Text("high"), Rule::Choice(&["baseline", "main", "high"]), BOTH_MODES, 2),
    DescriptorSpec::new(
        "burn.write_speed",
        "Optical write speed (zero for maximum)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "burn.verify_after_burn",
        "Verify disc after writing",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "burn.filesystem",
        "Disc filesystem",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("iso9660_udf"),
        Rule::Choice(crate::disc_filesystem::DISC_FILESYSTEM_ALIASES),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "burn.finalize_disc",
        "Finalize disc after writing",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "burn.output_dir",
        "Default mastering output folder",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::OutputFolder,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "burn.mp3_bitrate_kbps",
        "MP3 CD audio rate",
        ValueType::Int,
        Unit::KilobitsPerSecond,
        DefaultSpec::Int(192),
        Rule::Mpeg1Layer3Bitrate,
        BOTH_MODES,
        2,
    ),
];

#[inline(never)]
fn studio_loop_4(entries: &mut Vec<SettingDescriptor>) {
// The archive: how a disc is read, what a sector that stays unreadable
    // receives, and where the outputs of a run are written.
    for &(key, label, value, unit, rule) in &[
        (
            "iso_archive.sector_stride",
            "Sectors in one manifest group",
            1,
            Unit::Count,
            Rule::PositiveU32,
        ),
        (
            "iso_archive.retry_count",
            "Read attempts before a sector is filled",
            3,
            Unit::Count,
            Rule::NonNegativeU32,
        ),
        (
            "iso_archive.retry_backoff_ms",
            "Wait between read attempts in milliseconds",
            0,
            Unit::Milliseconds,
            Rule::NonNegativeU32,
        ),
        (
            "iso_archive.fill_pattern",
            "Byte the pattern fill policy writes",
            0,
            Unit::Count,
            Rule::BoundedInt { min: 0, max: 255 },
        ),
        (
            "iso_archive.workers",
            "Reader workers (zero for every core)",
            0,
            Unit::Count,
            Rule::NonNegativeU32,
        ),
        (
            "iso_archive.chunk_sectors",
            "Sectors in one read chunk",
            32,
            Unit::Count,
            Rule::PositiveU32,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(value),
            rule,
            BOTH_MODES,
            1,
        ));
    }
}

#[inline(never)]
fn studio_loop_5(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value, rule) in &[
        (
            "iso_archive.layout",
            "Disc image framing",
            "auto",
            Rule::Choice(&["auto", "logical2048", "raw2352", "mode2_2336"]),
        ),
        (
            "iso_archive.fill_policy",
            "What an unreadable sector receives",
            "fail",
            Rule::Choice(&["fail", "zero", "repeat", "pattern"]),
        ),
        (
            "iso_archive.overwrite",
            "What an output that already exists receives",
            "refuse",
            Rule::Choice(&["refuse", "replace", "unique"]),
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::Choice,
            SettingValue::Text(value.to_owned()),
            rule,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_2: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "time_remap.speed", "Output duration ratio", ValueType::Float, Unit::Ratio,
        DefaultSpec::Float(1.0), Rule::Positive, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.direction", "Playback direction", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("forward"), Rule::Choice(&["forward", "reverse"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.ramp_shape", "Speed ramp curve shape", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("linear"),
        Rule::Choice(&["linear", "bezier", "ease_in", "ease_out", "ease_in_out"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.interpolation", "Frame interpolation", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("motion"), Rule::Choice(&["motion", "blend"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_mode", "Audio time-stretch mode", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("phase"), Rule::Choice(&["phase", "wsola", "resample"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_resync", "Audio resynchronization mode", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("exact"), Rule::Choice(&["exact", "auto", "none"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_sync_offset_ms", "Audio sync offset in milliseconds", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::AnyInt, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_sync_max_offset_ms", "Maximum allowed audio sync offset in milliseconds (uncapped when zero)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_resync_horizon_ms", "Automatic audio resync search horizon in milliseconds (full overlap when zero)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(5000), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.container", "Video output container", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "mp4", "hybrid_mp4", "fmp4", "mov", "mkv", "webm", "avi", "ts", "flv"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.video_codec", "Video output codec", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "h264", "h264_intra", "hevc_intra", "v210", "yuv16", "rgba16", "vp8"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_codec", "Audio output codec", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "aac", "pcm", "flac", "alac", "ac3", "vorbis"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.rate_control", "Bitrate control mode", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("vbr_1pass"),
        Rule::Choice(&["vbr_1pass", "vbr_2pass", "cbr", "cqp", "crf", "lossless"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.bitrate_kbps", "Target video bitrate (automatic when zero)", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.max_bitrate_kbps", "Maximum video bitrate (automatic when zero)", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.qp", "Constant quantizer level", ValueType::Int, Unit::Level,
        DefaultSpec::Int(18), Rule::BoundedInt { min: 0, max: 51 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.crf", "Constant rate factor", ValueType::Float, Unit::Level,
        DefaultSpec::Float(18.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.passes", "Rate-control encoding passes", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::BoundedInt { min: 1, max: 2 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.target_fps", "Target constant frame rate (empty keeps source)", ValueType::Text, Unit::FramesPerSecond,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.cfr", "Enforce constant frame rate output", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.bit_depth", "Output bit depth", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "8", "10", "12", "16"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.chroma", "Output chroma subsampling", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "420", "422", "444"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.preserve_alpha", "Preserve source alpha channel when supported", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_bitrate_kbps", "Audio bitrate in kbps (automatic when zero)", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.audio_bit_depth", "Audio bit depth (zero preserves source precision)", ValueType::Int, Unit::Level,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "time_remap.accelerator", "Compute route for time remap", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "gpu", "npu", "cpu"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.correction_strength", "Overall correction strength", ValueType::Float, Unit::Level,
        DefaultSpec::Float(1.0), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.denoise", "Median noise reduction", ValueType::Float, Unit::Level,
        DefaultSpec::Float(0.75), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.sharpen", "Detail gain", ValueType::Float, Unit::Level,
        DefaultSpec::Float(0.15), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.brightness", "Brightness offset", ValueType::Float, Unit::Level,
        DefaultSpec::Float(0.0), Rule::BoundedFloat { min: -1.0, max: 1.0 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.contrast", "Contrast multiplier", ValueType::Float, Unit::Level,
        DefaultSpec::Float(1.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.decay", "Correction retained per frame", ValueType::Float, Unit::Level,
        DefaultSpec::Float(1.0), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.scene_cut_threshold", "Scene change threshold", ValueType::Float, Unit::Ratio,
        DefaultSpec::Float(0.24), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.consistency", "Round-trip flow tolerance in pixels", ValueType::Float, Unit::Pixels,
        DefaultSpec::Float(1.5), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.color_tolerance", "Maximum channel change after alignment", ValueType::Float, Unit::Ratio,
        DefaultSpec::Float(0.2), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.keyframe_interval", "Automatic spacing in frames (zero for manual or shot starts)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.max_distance", "Propagation distance in frames (zero for entire shot)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.search_radius", "Maximum displacement in pixels", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(12), Rule::MinInt { min: 1 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.window_radius", "Patch radius in pixels", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(3), Rule::MinInt { min: 1 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.refinements", "Subpixel motion refinements", ValueType::Int, Unit::Count,
        DefaultSpec::Int(2), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.read_cache_frames", "Decoded picture cache in frames", ValueType::Int, Unit::Count,
        DefaultSpec::Int(2), Rule::MinInt { min: 2 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.workers", "Restoration workers (zero for all available cores)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.propagation", "Correction propagation", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("bidirectional"),
        Rule::Choice(&["bidirectional", "forward", "backward", "none"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "keyframe_restoration.accelerator", "Compute route for keyframe restoration", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "gpu", "npu", "cpu"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "frame_interpolation.target_fps", "Target constant frame rate (source rate when empty)", ValueType::Text, Unit::FramesPerSecond,
        DefaultSpec::Text("source"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "frame_interpolation.scene_cut_threshold", "Normalized luma change that protects a scene cut", ValueType::Float, Unit::Ratio,
        DefaultSpec::Float(0.2), Rule::Fraction, BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn studio_loop_6(entries: &mut Vec<SettingDescriptor>) {
for &(key, label) in &[
        ("frame_interpolation.refinements", "Motion refinements"),
        ("frame_interpolation.search_radius", "Motion search radius"),
        ("frame_interpolation.window_radius", "Motion window radius"),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Int, Unit::Count,
            SettingValue::Int(if key.ends_with("refinements") { 4 } else { 0 }),
            Rule::NonNegativeU32, BOTH_MODES, 2,
        ));
    }
}

static STUDIO_SPECS_3: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "frame_interpolation.workers", "Motion workers (zero selects the mode default)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn studio_loop_7(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, default, choices) in &[
        ("frame_interpolation.accelerator", "Compute route for frame interpolation", "auto", & ["auto", "gpu", "npu", "cpu"][..]),
        ("frame_interpolation.container", "Video output container", "auto", & ["auto", "mp4", "hybrid_mp4", "fmp4", "mov", "mkv", "webm", "avi", "ts", "flv"][..]),
        ("frame_interpolation.video_codec", "Video output codec", "auto", & ["auto", "h264", "h264_intra", "hevc_intra", "v210", "yuv16", "rgba16", "vp8"][..]),
        ("frame_interpolation.audio_codec", "Audio output codec", "auto", & ["auto", "aac", "pcm", "flac", "alac", "ac3", "vorbis"][..]),
        ("frame_interpolation.rate_control", "Bitrate control mode", "vbr_1pass", & ["vbr_1pass", "vbr_2pass", "cbr", "cqp", "crf", "lossless"][..]),
        ("frame_interpolation.bit_depth", "Output bit depth", "auto", & ["auto", "8", "10", "12", "16"][..]),
        ("frame_interpolation.chroma", "Output chroma subsampling", "auto", & ["auto", "420", "422", "444"][..]),
        ("frame_interpolation.audio_bit_depth", "Audio bit depth (auto or 0 preserves source precision)", "auto", crate::frame_interpolation::AUDIO_BIT_DEPTH_CHOICES),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Text, Unit::Choice,
            SettingValue::Text(default.into()), Rule::Choice(choices), BOTH_MODES, 2,
        ));
    }
}

#[inline(never)]
fn studio_loop_8(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, default, rule) in &[
        ("frame_interpolation.bitrate_kbps", "Target video bitrate", 0, Rule::NonNegativeU32),
        ("frame_interpolation.max_bitrate_kbps", "Maximum video bitrate", 0, Rule::NonNegativeU32),
        ("frame_interpolation.qp", "Constant quantizer level", 18, Rule::BoundedInt { min: 0, max: 51 }),
        ("frame_interpolation.passes", "Rate-control encoding passes", 1, Rule::BoundedInt { min: 1, max: 2 }),
        ("frame_interpolation.keyframe_interval", "Keyframe interval (zero selects the encoder default)", 0, Rule::NonNegativeU32),
        ("frame_interpolation.audio_bitrate_kbps", "Audio bitrate (automatic when zero)", 0, Rule::NonNegativeU32),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Int, Unit::Count,
            SettingValue::Int(default), rule, BOTH_MODES, 2,
        ));
    }
}

static STUDIO_SPECS_4: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "frame_interpolation.crf", "Constant rate factor", ValueType::Float, Unit::Level,
        DefaultSpec::Float(18.0),
        Rule::BoundedFloat {
            min: crate::frame_interpolation::MIN_CRF,
            max: crate::frame_interpolation::MAX_CRF,
        },
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "frame_interpolation.preserve_alpha", "Preserve source alpha when supported", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.codec", "Video codec", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("h264"), Rule::Choice(&["h264", "hevc"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.container", "Video container", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("mp4"), Rule::Choice(&["mp4", "mov"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.margin_left", "Left margin", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(48), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.margin_right", "Right margin", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(48), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.margin_top", "Top margin", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(48), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.margin_bottom", "Bottom margin", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(48), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.bitrate_kbps", "Video target bitrate", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(8000), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.fps", "Frame rate numerator (zero keeps source timing or uses 30 fps live)", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "teleprompter_overlay.fps_den", "Frame rate denominator", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.source_projection", "Untagged source projection (auto follows projection)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "equirectangular", "half_equirectangular", "cubemap", "mesh"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.projection", "Output projection and fallback for untagged footage", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("equirectangular"),
        Rule::Choice(&["equirectangular", "half_equirectangular", "cubemap", "mesh"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.stereo", "Packing of the two eyes in one frame", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("monoscopic"),
        Rule::Choice(&["monoscopic", "side_by_side", "top_bottom"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.stereo_half_size", "Each eye occupies half of its slot, centred", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.swapped_eyes", "The left and right eyes are exchanged in the source", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.view_yaw", "Starting heading of the rendered view in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.view_pitch", "Starting tilt of the rendered view in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.view_roll", "Starting roll of the rendered view in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.view_fov", "Field of view of the rendered view in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(90.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.start_seconds", "First source second the operation reads", ValueType::Float, Unit::Seconds,
        DefaultSpec::Float(0.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.duration_seconds", "Seconds read from the source (zero to the end)", ValueType::Float, Unit::Seconds,
        DefaultSpec::Float(0.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.width", "Output width in pixels (zero keeps the source)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::PictureSizeOrKeep, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.height", "Output height in pixels (zero keeps the source)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::PictureSizeOrKeep, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.fps", "Output frame rate (zero keeps the source)", ValueType::Float, Unit::FramesPerSecond,
        DefaultSpec::Float(0.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.bitrate_kbps", "Video bitrate in kbps (automatic when zero)", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.workers", "Render workers (automatic when zero)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.horizon_strength", "Share of the measured horizon correction applied", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.horizon_smoothing", "Low-pass share carried between frames of the roll track", ValueType::Float, Unit::None,
        DefaultSpec::Float(0.9), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.horizon_max_roll", "Largest roll correction held in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(30.0), Rule::Positive, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.keyframe_interpolation", "Easing applied between saved view keyframes", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("smooth"),
        Rule::Choice(&["smooth", "hold", "linear", "bezier"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.bezier_x1", "First bezier control point of the keyframe easing, horizontal", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0 / 3.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.bezier_y1", "First bezier control point of the keyframe easing, vertical", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0 / 3.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.bezier_x2", "Second bezier control point of the keyframe easing, horizontal", ValueType::Float, Unit::None,
        DefaultSpec::Float(2.0 / 3.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.bezier_y2", "Second bezier control point of the keyframe easing, vertical", ValueType::Float, Unit::None,
        DefaultSpec::Float(2.0 / 3.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_text", "Title drawn over the spherical picture", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_color", "Title colour as a hexadecimal RGB value", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_yaw", "Heading the title is anchored at in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_pitch", "Tilt the title is anchored at in degrees", ValueType::Float, Unit::Degrees,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_scale", "Size of the title and image overlays", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0), Rule::Positive, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_opacity", "Opacity of the overlays from nothing to all", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.overlay_image", "Image file drawn over the spherical picture", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "spherical_video.write_metadata", "Write the projection and stereo tags into the output", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "alpha_channel_export.format", "Alpha channel export format", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("prores_4444"),
        Rule::Choice(&["prores_4444", "prores_4444_xq", "uncompressed_rgba"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "alpha_channel_export.container", "Alpha channel export container", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("mov"),
        Rule::Choice(&["mov", "mkv"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "alpha_channel_export.alpha", "Exported colour against the alpha channel", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("keep"),
        Rule::Choice(&["keep", "premultiplied", "straight", "discard"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "alpha_channel_export.source_alpha", "How the source stores colour against its alpha channel", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "straight", "premultiplied"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "alpha_channel_export.background", "Background colour used when the alpha channel is discarded", ValueType::Text, Unit::None,
        DefaultSpec::Text("#000000"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.format", "The format the recognised subtitles are written in", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("srt"),
        Rule::Choice(&["srt", "vtt", "tx3g"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.mode", "What happens to the original subtitles", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("convert"),
        Rule::Choice(&["convert", "keep", "both"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.language", "The language the subtitles are read in", ValueType::Text, Unit::None,
        DefaultSpec::Text("eng"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.track_language", "The subtitle track to read, when the source holds more than one", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.offset_ms", "The time every cue is moved by, in milliseconds", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::AnyInt, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.minimum_confidence", "The confidence below which a cue is held for review", ValueType::Float, Unit::Fraction,
        DefaultSpec::Float(0.0), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.review_threshold", "The confidence below which a word is looked at again", ValueType::Float, Unit::Fraction,
        DefaultSpec::Float(0.55), Rule::Fraction, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.space_gap", "The gap in pixels that starts a new word, or zero to let the line measure it", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.workers", "The number of workers the frames are read with, or zero for every core", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.overwrite", "Whether an existing output is written over", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "subtitle_image_recognition.report", "The file the report of the reading is written to", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn studio_loop_9(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, unit, value, rule) in &[
        (
            "tiff_sequence.bits_per_sample",
            "TIFF sequence sample width in bits",
            Unit::Choice,
            8,
            Rule::IntChoice(&[1, 8, 16, 32, 64]),
        ),
        (
            "tiff_sequence.compression_level",
            "TIFF sequence Deflate search effort",
            Unit::None,
            6,
            Rule::BoundedInt { min: 0, max: 12 },
        ),
        (
            "tiff_sequence.rows_per_strip",
            "TIFF sequence rows per strip (zero holds the whole picture)",
            Unit::None,
            0,
            Rule::NonNegativeU32,
        ),
        (
            "tiff_sequence.step",
            "TIFF sequence frame step",
            Unit::None,
            1,
            Rule::AtLeastOne,
        ),
        (
            "tiff_sequence.workers",
            "TIFF sequence export workers (zero takes the measured CPU topology)",
            Unit::None,
            0,
            Rule::NonNegative,
        ),
        (
            "tiff_sequence.resolution_unit",
            "TIFF sequence resolution unit (1 = none, 2 = inches, 3 = centimetres)",
            Unit::Choice,
            2,
            Rule::IntChoice(&[1, 2, 3]),
        ),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Int, unit,
            SettingValue::Int(value), rule, BOTH_MODES, 2,
        ));
    }
}

#[inline(never)]
fn studio_loop_10(entries: &mut Vec<SettingDescriptor>) {
for &(key, label) in &[
        (
            "tiff_sequence.resolution_x",
            "TIFF sequence horizontal resolution in the selected unit (zero omits the tag)",
        ),
        (
            "tiff_sequence.resolution_y",
            "TIFF sequence vertical resolution in the selected unit (zero omits the tag)",
        ),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Float, Unit::None,
            SettingValue::Float(0.0), Rule::TiffResolution, BOTH_MODES, 2,
        ));
    }
}

static STUDIO_SPECS_5: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "tiff_sequence.compression", "TIFF sequence strip compression", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("none"),
        Rule::Choice(&["none", "lzw", "deflate", "deflate_legacy", "packbits"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "tiff_sequence.sample_format", "TIFF sequence sample storage", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("unsigned"),
        Rule::Choice(&["unsigned", "signed", "float"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "tiff_sequence.channel_bits",
        "Optional comma-separated per-channel TIFF bit widths (1 to 64 per channel)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::TiffChannelBits,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "tiff_sequence.channel_sample_formats",
        "Optional comma-separated per-channel TIFF sample formats (unsigned, signed, float)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::TiffChannelSampleFormats,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "tiff_sequence.pixel_format", "TIFF sequence colour layout", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "gray", "rgb", "rgba", "cmyk"]),
        BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn studio_loop_11(entries: &mut Vec<SettingDescriptor>) {
for &(key, label) in &[
        (
            "tiff_sequence.predictor",
            "Store TIFF sequence samples as differences from an earlier one",
        ),
        (
            "tiff_sequence.planar",
            "Store each TIFF sequence plane in its own strip section",
        ),
        ("tiff_sequence.big_tiff", "Write the TIFF sequence as BigTIFF"),
        (
            "tiff_sequence.big_endian",
            "Write the TIFF sequence most-significant-byte-first",
        ),
        (
            "tiff_sequence.overwrite",
            "Replace a TIFF sequence file that already exists",
        ),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Bool, Unit::None,
            SettingValue::Bool(false), Rule::Boolean, BOTH_MODES, 2,
        ));
    }
}

static STUDIO_SPECS_6: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "dpx_sequence_export.bit_depth", "DPX sample bit depth", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("16"),
        Rule::Choice(&["8", "10", "12", "16"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.endianness", "DPX raster endianness", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("big"),
        Rule::Choice(&["big", "little"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.descriptor", "DPX image descriptor", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "luma", "rgb", "rgba", "abgr"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.version", "DPX header revision", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("v2"),
        Rule::Choice(&["v1", "v2"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.sample_format", "DPX sample format family", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("integer"),
        Rule::Choice(&["integer", "bit1", "float16", "float32", "float64"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.transfer", "DPX transfer characteristic", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("inherit"),
        Rule::Choice(&["inherit", "linear", "bt709", "pq", "hlg"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.colorimetric", "DPX colorimetric specification", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("inherit"),
        Rule::Choice(&["inherit", "bt709", "bt2020"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.hdr_metadata", "How DPX export handles the source HDR metadata", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("preserve"),
        Rule::Choice(&["preserve", "replace"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.mastering_primaries", "DPX mastering display chromaticity coordinates (six comma-separated numbers)", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.mastering_white_point", "DPX mastering white point (x,y)", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.mastering_min_luminance", "DPX mastering display minimum luminance in nits (-1 = leave unset)", ValueType::Float, Unit::Nits,
        DefaultSpec::Float(-1.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.mastering_luminance", "DPX mastering display peak luminance in nits (0 = leave unset)", ValueType::Float, Unit::Nits,
        DefaultSpec::Float(0.0), Rule::AnyFloat, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.max_content_light_level", "DPX maximum content light level in nits (0 = leave unset)", ValueType::Int, Unit::Nits,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.max_frame_average_light_level", "DPX maximum frame average light level in nits (0 = leave unset)", ValueType::Int, Unit::Nits,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.first", "First DPX frame index", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.last", "Last DPX frame index, inclusive (-1 = the last frame)", ValueType::Int, Unit::None,
        DefaultSpec::Int(-1), Rule::AnyInt, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.count", "Number of DPX frames to export (0 = through the last frame)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.name_template", "DPX file-name template carrying one %d placeholder", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.name_start", "First sequence number used in DPX file names", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::AnyInt, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.resource_mode", "DPX export resource mode (auto follows memory_budget.mode)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "standard", "performance", "yolo"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.workers", "DPX export CPU worker budget (0 = automatic multicore)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.read_cache_frames", "DPX export reader frame cache (0 = automatic for active resource mode)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.probe_cache_frames", "DPX export probe frame cache (0 = automatic for active resource mode)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dpx_sequence_export.memory_budget_mb", "DPX export resident memory budget ceiling in MiB (0 = follow memory_budget)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.compression", "Radiance HDR pixel run-length encoding", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rle"),
        Rule::Choice(&["rle", "none"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.exposure", "Radiance HDR exposure factor applied to the light values", ValueType::Float, Unit::None,
        DefaultSpec::Float(1.0),
        Rule::NonNegative,
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.row_order", "Radiance HDR row order written into the files", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("top_down"),
        Rule::Choice(&["top_down", "bottom_up"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.bit_depth", "Cineon sequence export bit depth", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("10"), Rule::Choice(&["8", "10", "12", "16"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.orientation", "Cineon sequence export image orientation", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("left_to_right_top_to_bottom"),
        Rule::Choice(&["left_to_right_top_to_bottom", "left_to_right_bottom_to_top", "right_to_left_top_to_bottom", "right_to_left_bottom_to_top", "top_to_bottom_left_to_right", "top_to_bottom_right_to_left", "bottom_to_top_left_to_right", "bottom_to_top_right_to_left"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.encoding", "Cineon sequence export sample transfer", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("log"), Rule::Choice(&["log", "linear"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.name_pattern", "Cineon sequence export output name pattern", ValueType::Text, Unit::None,
        DefaultSpec::Text("{name}_{frame}.cin"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.output_dir", "Cineon sequence export output folder", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.frame_digits", "Cineon sequence export frame number digits", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::BoundedInt { min: 1, max: 12 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.first_frame", "Cineon sequence export first frame", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.frame_count", "Cineon sequence export frame count (zero for all)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.frame_step", "Cineon sequence export frame step", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.fps", "Cineon sequence export timeline frame rate numerator", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(24), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.denominator", "Cineon sequence export timeline frame rate denominator", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.text_file", "Cineon sequence export timeline EDL file path", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "cineon_sequence_export.sources", "Cineon sequence export timeline reel sources (JSON map or array)", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::CineonSourcesJson, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "save_locations.audio_dir", "Separate save location for audio-only conversion outputs (empty uses the existing output location)", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::OutputFolder, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "save_locations.video_dir", "Separate save location for video conversion outputs (empty uses the existing output location)", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::OutputFolder, BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn push_job_notification_entries(entries: &mut Vec<SettingDescriptor>) {
let notices = disc_library::job_notifications::Preferences::default();
for (key, label, enabled) in [
        ("job_notifications.success", "Notifications for successful jobs", notices.success),
        ("job_notifications.failure", "Notifications for failed jobs", notices.failure),
        ("job_notifications.desktop", "Local desktop notifications in addition to history", notices.desktop),
        ("job_notifications.sound", "Request the desktop notification sound", notices.sound),
        ("job_notifications.quiet_enabled", "Quiet hours for desktop notifications and sound", notices.quiet_enabled),
    ] {
        entries.push(descriptor(key, label, ValueType::Bool, Unit::None,
            SettingValue::Bool(enabled), Rule::Boolean, BOTH_MODES, 2));
    }
for (key, label, value) in [
        ("job_notifications.quiet_start", "Quiet hours start (local HH:MM, inclusive)", notices.quiet_start),
        ("job_notifications.quiet_end", "Quiet hours end (local HH:MM, exclusive, equal for all day)", notices.quiet_end),
    ] {
        entries.push(descriptor(key, label, ValueType::Text, Unit::None,
            SettingValue::Text(value), Rule::Text, BOTH_MODES, 2));
    }
entries.push(descriptor("job_notifications.bus_timeout_ms", "Local notification bus timeout in milliseconds (Linux)",
        ValueType::Int, Unit::Milliseconds, SettingValue::Int(notices.bus_timeout_ms.into()), Rule::Positive, BOTH_MODES, 2));
for (key, label, unit, value) in [
        ("job_notifications.shortcut_path_units", "Shortcut path initial UTF-16 units (0 for automatic growth)", Unit::Count, notices.shortcut_path_units),
        ("job_notifications.shortcut_retries", "Shortcut write retries after the first attempt (0 for none)", Unit::Count, notices.shortcut_retries),
        ("job_notifications.shortcut_retry_delay_ms", "Delay between shortcut write attempts (0 for immediate retry)", Unit::Milliseconds, notices.shortcut_retry_delay_ms),
    ] {
        entries.push(descriptor(key, label, ValueType::Int, unit,
            SettingValue::Int(value.into()), Rule::NonNegativeU64, BOTH_MODES, 2));
    }
}

static STUDIO_SPECS_7: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "contact_sheet.sampling", "Contact sheet frame sampling", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("interval"),
        Rule::Choice(&["interval", "count", "scene", "chapter"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.interval_seconds", "Contact sheet interval between sampled frames", ValueType::Float, Unit::Seconds,
        DefaultSpec::Float(1.0), Rule::Positive, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.frame_count", "Contact sheet frames to sample when sampling by count", ValueType::Int, Unit::Count,
        DefaultSpec::Int(25), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.scene_change_percent", "Contact sheet scene change threshold as a percent of the baseline", ValueType::Int, Unit::None,
        DefaultSpec::Int(250), Rule::BoundedInt { min: 1, max: 100_000 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.scene_gap", "Contact sheet minimum frames between scene changes", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.scene_scan_frames", "Contact sheet frames the scene scan covers (zero scans the whole range)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.rows", "Contact sheet rows per sheet", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.columns", "Contact sheet columns per sheet", ValueType::Int, Unit::Count,
        DefaultSpec::Int(5), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.thumbnail_width", "Contact sheet thumbnail width", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(320), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.thumbnail_height", "Contact sheet thumbnail height (zero keeps the source aspect)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.scale_filter", "Contact sheet thumbnail resampling filter", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("bilinear"),
        Rule::Choice(&["nearest", "bilinear", "box"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.fit", "Contact sheet thumbnail fit", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("contain"),
        Rule::Choice(&["contain", "stretch", "crop"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.spacing", "Contact sheet spacing between thumbnails", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(8), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.margin", "Contact sheet margin around the sheet", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(8), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.background", "Contact sheet background colour as #RRGGBB", ValueType::Text, Unit::None,
        DefaultSpec::Text("#000000"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.label_timestamp", "Contact sheet draws a timestamp on every thumbnail", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.label_chapter", "Contact sheet draws a chapter title on every thumbnail", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.label_px", "Contact sheet label text size in pixels", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(14), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.label_color", "Contact sheet label colour as #RRGGBB", ValueType::Text, Unit::None,
        DefaultSpec::Text("#FFFFFF"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.format", "Contact sheet image format", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("png"),
        Rule::Choice(&["png", "jpeg", "bmp", "webp", "qoi"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.name_pattern", "Contact sheet output name pattern ({name}, {page}, {pages}, {format})", ValueType::Text, Unit::None,
        DefaultSpec::Text("{name}_contact_sheet_{page}"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.output_dir", "Contact sheet output folder", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::OutputFolder, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.start_ms", "Contact sheet range start in milliseconds (zero starts at the first frame)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.end_ms", "Contact sheet range end in milliseconds (zero ends at the last frame)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "contact_sheet.workers", "Contact sheet decode workers (zero picks from the budget)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.interval_seconds", "Playback preview interval between timestamped preview images", ValueType::Float, Unit::Seconds,
        DefaultSpec::Float(5.0), Rule::Positive, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.chapter_thumbnails", "Playback preview draws a thumbnail for every chapter", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.thumbnail_width", "Playback preview thumbnail width", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(160), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.thumbnail_height", "Playback preview thumbnail height (zero keeps the source aspect)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.scale_filter", "Playback preview thumbnail resampling filter", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("bilinear"),
        Rule::Choice(&["nearest", "bilinear", "box"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.fit", "Playback preview thumbnail fit", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("contain"),
        Rule::Choice(&["contain", "stretch", "crop"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.format", "Playback preview image format", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("png"),
        Rule::Choice(&["png", "jpeg", "webp"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.background", "Playback preview background colour as #RRGGBB", ValueType::Text, Unit::None,
        DefaultSpec::Text("#000000"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.label_timestamp", "Playback preview draws a timestamp on every preview image", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.label_chapter", "Playback preview draws a chapter title on every preview image", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.label_px", "Playback preview label text size in pixels", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(14), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.label_color", "Playback preview label colour as #RRGGBB", ValueType::Text, Unit::None,
        DefaultSpec::Text("#FFFFFF"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_rows", "Playback preview sheet rows per page", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_columns", "Playback preview sheet columns per page", ValueType::Int, Unit::Count,
        DefaultSpec::Int(5), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_spacing", "Playback preview sheet spacing between cells", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(8), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_margin", "Playback preview sheet margin around the page", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(8), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_cell_width", "Playback preview sheet cell width (zero uses the preview image size)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_cell_height", "Playback preview sheet cell height (zero uses the preview image size)", ValueType::Int, Unit::Pixels,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_name_pattern", "Playback preview sheet output name pattern ({name}, {page}, {pages}, {format})", ValueType::Text, Unit::None,
        DefaultSpec::Text("{name}_preview_sheet_{page}"), Rule::PlainFileName, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.output_dir", "Playback preview set folder (empty places it beside the source)", ValueType::Text, Unit::Folder,
        DefaultSpec::Text(""), Rule::OutputFolder, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.index_name", "Playback preview index file name", ValueType::Text, Unit::None,
        DefaultSpec::Text("preview_index.json"), Rule::PreviewIndexName, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.sheet_index_name", "Playback preview sheet index file name", ValueType::Text, Unit::None,
        DefaultSpec::Text("preview_sheet_index.json"), Rule::PreviewIndexName, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.cache_max_bytes", "Maximum retained bytes for the player preview thumbnail cache (0 for automatic R16 memory budget)", ValueType::Int, Unit::Bytes,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.start_ms", "Playback preview range start in milliseconds (zero starts at the first frame)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.end_ms", "Playback preview range end in milliseconds (zero ends at the last frame)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.workers", "Playback preview decode workers (zero picks from the budget)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.force", "Playback preview regenerates the set even when the source has not changed", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "playback_preview_thumbnails.position_ms", "Playback preview lookup time in milliseconds", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "hdr_metadata.mode", "High dynamic range signalling kept when a movie is copied", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("preserve"),
        Rule::Choice(&["off", "preserve", "strict"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.mode", "WebP sequence encoding", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("lossless"),
        Rule::Choice(&["lossless", "lossy"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.quality", "WebP sequence quality of a lossy encoding", ValueType::Int, Unit::None,
        DefaultSpec::Int(80), Rule::BoundedInt { min: 0, max: 100 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.alpha", "Alpha channel of the WebP sequence", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("keep"),
        Rule::Choice(&["keep", "discard"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.frame_start", "First picture of the WebP sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.frame_count", "Pictures of the WebP sequence (zero writes every picture that follows)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.frame_rate", "Rate the WebP sequence runs at (empty keeps the rate of the source)", ValueType::Text, Unit::FramesPerSecond,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.prefix", "Prefix of the written WebP file names", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.start_number", "Number the first written WebP file name carries", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "webp_sequence.digits", "Digits the written WebP file names carry", ValueType::Int, Unit::None,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.pixel_format", "Pixel format the written PCX pictures carry", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rgb24"),
        Rule::Choice(&["palette8", "rgb24", "rgba32"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.compression", "Way the written PCX picture data is stored", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rle"),
        Rule::Choice(&["rle", "none"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.alpha", "Alpha channel of the PCX sequence", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("keep"),
        Rule::Choice(&["keep", "discard"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.frame_start", "First picture of the PCX sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.frame_count", "Pictures of the PCX sequence (zero writes every picture that follows)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.frame_rate", "Rate the PCX sequence runs at (empty keeps the rate of the source)", ValueType::Text, Unit::FramesPerSecond,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.prefix", "Prefix of the written PCX file names", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.start_number", "Number the first written PCX file name carries", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.digits", "Digits the written PCX file names carry", ValueType::Int, Unit::None,
        DefaultSpec::Int(4), Rule::BoundedInt { min: 1, max: 250 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.overwrite", "Replace a file the operation wrote before", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "pcx_sequence.manifest_write_buffer_bytes",
        "Manifest write buffer size in bytes (zero selects automatically from the active resource mode; uncapped in YOLO mode)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.mode", "JPEG sequence stream kind", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("baseline"),
        Rule::Choice(&["baseline", "progressive"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.subsampling", "Chroma sampling of the JPEG sequence (444, 422 or 420)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("420"),
        Rule::Choice(&["444", "422", "420"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.color_range", "Sample range of the JPEG sequence", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("full"),
        Rule::Choice(&["full", "limited"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.quality", "JPEG sequence quality", ValueType::Int, Unit::None,
        DefaultSpec::Int(85), Rule::BoundedInt { min: 1, max: 100 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.restart_interval", "Units between two restart markers of the JPEG sequence (zero writes none)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.frame_start", "First picture of the JPEG sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.frame_count", "Pictures of the JPEG sequence (zero writes every picture that follows)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.frame_rate", "Rate the JPEG sequence runs at (empty keeps the rate of the source)", ValueType::Text, Unit::FramesPerSecond,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.prefix", "Prefix of the written JPEG file names", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.start_number", "Number the first written JPEG file name carries", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_sequence.digits", "Digits the written JPEG file names carry", ValueType::Int, Unit::None,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.channels", "QOI sequence channel layout", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rgb"),
        Rule::Choice(&["rgb", "rgba"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.colorspace", "QOI sequence colour space", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("srgb"),
        Rule::Choice(&["srgb", "linear"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.alpha", "QOI sequence colour against the alpha channel", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("keep"),
        Rule::Choice(&["keep", "premultiplied", "straight", "discard"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.source_alpha", "How the QOI sequence source stores colour against its alpha channel", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "straight", "premultiplied"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.frame_rate", "QOI sequence frame rate", ValueType::Text, Unit::None,
        DefaultSpec::Text("source"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "qoi_sequence.name", "QOI sequence file name", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
];

#[inline(never)]
fn studio_loop_12(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        ("qoi_sequence.number_start", "Number of the first QOI sequence file", 1),
        ("qoi_sequence.number_width", "Digits the QOI sequence file numbers carry", 4),
        ("qoi_sequence.frame_start", "First source frame the QOI sequence writes", 0),
        ("qoi_sequence.frame_count", "Source frames the QOI sequence writes, zero for every frame", 0),
        ("qoi_sequence.fps", "Rate the QOI sequence timeline is measured on, zero for the source's own rate", 0),
        ("qoi_sequence.denominator", "Denominator of the QOI sequence timeline rate", 1),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Int, Unit::None,
            SettingValue::Int(value), Rule::NonNegativeU32, BOTH_MODES, 2,
        ));
    }
}

static STUDIO_SPECS_8: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "bmp_sequence.bit_depth", "Bits each written picture carries", ValueType::Int, Unit::None,
        DefaultSpec::Int(24), Rule::BoundedInt { min: 24, max: 32 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.row_order", "Order the rows of a written picture are stored in", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("bottom_up"),
        Rule::Choice(&["top_down", "bottom_up"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.frame_rate", "Radiance HDR export frame rate; \"source\" keeps the source rate", ValueType::Text, Unit::None,
        DefaultSpec::Text("source"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.name_prefix", "Radiance HDR file name prefix", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.number_digits", "Radiance HDR frame number zero-padding width", ValueType::Int, Unit::None,
        DefaultSpec::Int(4),
        Rule::BoundedInt { min: 1, max: 12 },
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.number_start", "Radiance HDR first frame number", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.background", "Radiance HDR background composited under translucent source pixels", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("black"),
        Rule::Choice(&["black", "white"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "radiance_hdr_export.overwrite", "Whether existing Radiance HDR output files may be replaced", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.alpha", "Where the alpha plane of a written picture comes from", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(&["source", "opaque"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.frame_start", "First frame of the written sequence", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.frame_end", "Last frame of the written sequence (empty runs to the end of the source)", ValueType::Text, Unit::Count,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.fps", "Numerator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.denominator", "Denominator of the frame rate of the written sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.prefix", "Text every written file name starts with", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.start_number", "Number the first written file carries", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.digits", "Digits the number of a written file is padded to", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.overwrite", "Whether a file that is already there may be written again", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "bmp_sequence.workers", "Threads that write the frames of the sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.color_profile",
        "Colour profile for JPEG XL sequence export (auto preserves source ICC/HDR colourimetry)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&[
            "auto",
            "srgb",
            "bt709",
            "display_p3",
            "p3_pq",
            "bt2020_sdr",
            "bt2020_pq",
            "bt2020_hlg",
            "linear_srgb",
            "linear_bt2020",
        ]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.icc_profile",
        "Optional ICC profile file path to embed into exported JPEG XL frames",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.intensity_target",
        "Target peak luminance in nits for JPEG XL sequence export (0 = automatic)",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(0.0),
        Rule::NonNegative,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.encoding_mode",
        "Coding mode for JPEG XL sequence export (auto selects modular for lossless and vardct for lossy quality)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "modular", "vardct"]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.progressive",
        "Enable progressive coding for JPEG XL sequence export (multi-pass VarDCT or Haar Squeeze Modular)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.passes",
        "Progressive pass count for JPEG XL sequence export (0 = automatic, 1..=11)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.max_icc_profile_bytes",
        "Maximum embedded ICC profile size in bytes for JPEG XL sequence export (0 = uncapped; uncapped in YOLO)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(64 * 1024 * 1024),
        Rule::NonNegativeU64,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.memory_budget_bytes",
        "Optional resident memory budget override in bytes for JPEG XL sequence export (0 = active resource policy)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.accelerator",
        "Hardware acceleration mode for JPEG XL sequence export (auto, gpu, simd, or cpu fallback)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "gpu", "simd", "cpu"]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.workers",
        "CPU worker count for JPEG XL sequence export (0 = automatic multicore)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.read_cache_frames",
        "Decoded frame cache capacity per video reader for JPEG XL sequence export (0 = automatic for active resource mode)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.overwrite",
        "Whether existing JPEG XL output files may be replaced",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "jpeg_xl_sequence_export.yolo",
        "Lift worker and memory ceilings for JPEG XL sequence export",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "psd_sequence.compression", "Way the picture of a written document is stored", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rle"),
        Rule::Choice(&["raw", "rle", "zip", "zip_prediction"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.color_mode", "Colour mode of a written document", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("rgb"),
        Rule::Choice(&["bitmap", "grayscale", "indexed", "rgb", "cmyk", "multichannel", "duotone", "lab"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.alpha", "Where the transparency of a written picture comes from", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(&["source", "opaque"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.bit_depth", "Bits each sample of a written picture carries", ValueType::Int, Unit::None,
        DefaultSpec::Int(8), Rule::IntChoice(&[1, 8, 16, 32]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.frame_start", "First frame of the written sequence", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.frame_end", "Last frame of the written sequence (empty runs to the end of the source)", ValueType::Text, Unit::Count,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.fps", "Numerator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.denominator", "Denominator of the frame rate of the written sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.prefix", "Text every written file name starts with", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.start_number", "Number the first written file carries", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.digits", "Digits the number of a written file is padded to", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.overwrite", "Whether a file this operation wrote may be written again", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.workers", "Threads that write the frames of the sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.read_cache_frames", "Reader frame-cache capacity (0 = automatic per resource mode)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.queue_depth", "In-flight export frame queue depth (0 = automatic; uncapped in YOLO)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.codec", "Video encoding written by the import (lossless or h264)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("lossless"), Rule::Choice(&["lossless", "h264"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "psd_sequence.bitrate_kbps", "Target bit rate in kbps for bitrate-controlled H.264 import", ValueType::Int, Unit::None,
        DefaultSpec::Int(8000), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "library_playlists.mode", "Order the built-in library player walks a playlist in", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("sequential"),
        Rule::Choice(&["sequential", "shuffle", "repeat_one", "repeat_all"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.encoding", "File encoding of written farbfeld frames (raw writes .ff; gzip writes standard .ff.gz; zlib writes standard .ff.zz)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("raw"),
        Rule::Choice(&["raw", "gzip", "zlib"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.compression", "DEFLATE compression level when farbfeld_sequence.encoding is gzip or zlib (zero stores the bytes, 1 to 9 compresses)", ValueType::Int, Unit::None,
        DefaultSpec::Int(6), Rule::BoundedInt { min: 0, max: 9 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.bit_depth", "Sample depth each written farbfeld picture carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("16"),
        Rule::Choice(&["8", "16"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.conversion", "How a sample is moved between the depths the sequence carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("scale"),
        Rule::Choice(&["scale", "shift"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.alpha", "Where the alpha of a written farbfeld picture comes from", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(&["source", "opaque", "unpremultiply"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.frame_start", "First frame of the written sequence", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.frame_end", "Last frame of the written sequence (empty runs to the end of the source)", ValueType::Text, Unit::Count,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.fps", "Numerator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.denominator", "Denominator of the frame rate of the written sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.prefix", "Text every written file name starts with", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.start_number", "Number the first written file carries", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.digits", "Digits the number of a written file is padded to", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.overwrite", "Whether a file that is already there may be written again", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.workers", "Threads that write the frames of the sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.queue_depth", "In-flight frame queue depth for farbfeld sequence export (zero chooses automatically; uncapped in YOLO mode)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.memory_budget_mb", "Resident system-memory budget in MiB for farbfeld sequence runs (zero follows active R16 memory budget; ignored in YOLO mode)", ValueType::Int, Unit::Megabytes,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "farbfeld_sequence.yolo", "Lift software thread, queue, and memory caps for farbfeld sequence runs", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "copy_repair.block_size", "Comparison block size in bytes (minimum 1 byte, smallest positive partition size; default 2048 per ECMA-119 5th ed. / ISO/IEC 9660:2023 §7.1.2 optical disc logical sector size; no upper cap)", ValueType::Int, Unit::Bytes,
        DefaultSpec::Int(2048), Rule::MinInt { min: 1 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "copy_repair.min_match_percent", "Minimum strict-majority aligned-block overlap percentage (51-100; smallest integer > 50% strict majority per von Neumann 1956 / Lyons & Vanderkulk 1962 / Boyer & Moore 1991, up to 100% unity per ISO 80000-1) required when no source SHA-256 digest matches", ValueType::Int, Unit::None,
        DefaultSpec::Int(51), Rule::BoundedInt { min: 51, max: 100 }, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "copy_repair.workers", "Threads that scan the candidate copies (zero follows the resource mode)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "copy_repair.overwrite", "Whether an existing different output or the original source may be replaced during copy repair", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "copy_repair.resource_mode", "R16 resource mode used to scan candidate copies", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("standard"), Rule::Choice(&["standard", "performance", "yolo"]), BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.compression", "Compression every written texture carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("uncompressed_rgba"),
        Rule::Choice(&[
            "uncompressed_rgba",
            "uncompressed_rgba16",
            "uncompressed_rgba16f",
            "bc1",
            "bc2",
            "bc3",
            "bc4",
            "bc5",
            "bc6",
            "bc7",
        ]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.header", "Header layout every written texture carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("classic"),
        Rule::Choice(&["classic", "dx10"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.mipmaps", "Whether a whole mipmap chain is written beside each texture", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.alpha", "Where the alpha of a written texture comes from", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(&["source", "opaque", "premultiplied"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.frame_start", "First frame of the written sequence", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.frame_end", "Last frame of the written sequence (empty runs to the end of the source)", ValueType::Text, Unit::Count,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.fps", "Numerator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.denominator", "Denominator of the frame rate of the written sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.prefix", "Text every written file name starts with", ValueType::Text, Unit::None,
        DefaultSpec::Text("frame"), Rule::Text, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.start_number", "Number the first written file carries", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.digits", "Digits the number of a written file is padded to", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.overwrite", "Whether a file that is already there may be written again", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.workers", "Threads that process frames of the sequence (0 = automatic multicore)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.yolo", "Lift software memory, cache, and queue budget caps for DDS processing", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.import_codec", "Video codec used when importing a DDS sequence into a movie", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "uncompressed_rgba", "prores_4444", "prores_4444_xq", "h264"]),
        BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.bitrate_kbps", "Target H.264 import bitrate in kbps (0 = automatic)", ValueType::Int, Unit::KilobitsPerSecond,
        DefaultSpec::Int(8000), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.read_cache_frames", "Reader frame cache capacity for DDS export (0 = automatic per resource mode)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "dds_sequence.memory_budget_mb", "Optional resident memory budget cap in MiB (0 = active mode default; ignored in YOLO)", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.bit_depth", "Bits one SGI sample carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("8"),
        Rule::Choice(&["8", "16"]),
        BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.channels", "Channels one SGI pixel carries", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("3"),
        Rule::Choice(&["1", "2", "3", "4"]),
        BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.compression", "How the samples of an SGI file are stored", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("verbatim"),
        Rule::Choice(&["verbatim", "rle"]),
        BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.orientation", "Order the samples of an SGI file are stored in", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("left_to_right_bottom_to_top"),
        Rule::Choice(&[
            "left_to_right_top_to_bottom",
            "right_to_left_top_to_bottom",
            "left_to_right_bottom_to_top",
            "right_to_left_bottom_to_top",
            "left_to_right_top_to_bottom_column_plane_interleave",
            "right_to_left_top_to_bottom_column_plane_interleave",
            "left_to_right_bottom_to_top_column_plane_interleave",
            "right_to_left_bottom_to_top_column_plane_interleave",
        ]),
        BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.name_pattern", "Name pattern of a written SGI file", ValueType::Text, Unit::None,
        DefaultSpec::Text("{name}_{frame}.sgi"), Rule::SgiNamePattern, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.frame_digits", "Digits the number of a written file is padded to", ValueType::Int, Unit::Count,
        DefaultSpec::Int(4), Rule::PositiveU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.start_number", "Number the first written file carries", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::NonNegativeU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.frame_start", "First frame of the written sequence", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.frame_end", "Last frame of the written sequence (empty runs to the end of the source)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.frame_step", "Frames the written sequence skips between two files", ValueType::Int, Unit::Count,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.fps", "Numerator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.denominator", "Denominator of the frame rate of the written sequence", ValueType::Int, Unit::FramesPerSecond,
        DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.image_name", "Name the written files carry, taken from the source when empty", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.overwrite", "Whether an SGI file that is already there may be written again", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.workers", "Threads that write the frames of the sequence", ValueType::Int, Unit::None,
        DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.resource_mode", "Resource mode for SGI sequence export and probe memory budget (auto follows memory_budget.mode)", ValueType::Text, Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "standard", "performance", "yolo"]),
        BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.memory_budget_bytes", "Working memory budget in bytes for SGI sequence export and probe (zero follows the active resource mode)", ValueType::Int, Unit::Bytes,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.yolo", "Lift the software budget ceilings during SGI sequence export and probe", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(false), Rule::Boolean, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.sample_limit", "Maximum decoded samples returned by an SGI probe (zero returns every sample)", ValueType::Int, Unit::Count,
        DefaultSpec::Int(0), Rule::NonNegative, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.sources", "Reel names and the media each reel of a timeline draws from", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::SgiSourcesJson, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "sgi_rgb_sequence.timeline_text", "Timeline an SGI sequence is cut from", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 1,
    ),
];

#[inline(never)]
fn studio_loop_13(entries: &mut Vec<SettingDescriptor>) {
for &(key, label) in &[
        ("time_remap.search_radius", "Motion search radius (automatic by default)"),
        ("time_remap.window_radius", "Motion window radius (automatic by default)"),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Int, Unit::Pixels,
            SettingValue::Int(0), Rule::NonNegativeU32, BOTH_MODES, 2,
        ));
    }
}

#[inline(never)]
fn studio_loop_14(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        ("nested_sequences.carry_markers", "Carry the notes of a nested sequence", true),
        ("nested_sequences.carry_effects", "Carry the curves of a nested sequence", true),
        ("nested_sequences.mix_audio", "Carry the sound of a nested sequence", true),
        (
            "nested_sequences.follow_source_length",
            "Follow the length of the source sequence",
            true,
        ),
    ] {
        entries.push(descriptor(
            key, label, ValueType::Bool, Unit::None,
            SettingValue::Bool(value), Rule::Boolean, BOTH_MODES, 2,
        ));
    }
}

#[inline(never)]
fn studio_loop_15(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value, rule) in &[
        ("time_remap.refinements", "Motion refinements", 4, Rule::NonNegativeU32),
        ("render.settle_ms", "Watch folder settle time in milliseconds", 2000, Rule::NonNegative),
        (
            "render.workers",
            "Render workers",
            -1,
            Rule::Positive,
        ),
        (
            "render.height",
            "Output height (zero for source)",
            0,
            Rule::NonNegative,
        ),
        (
            "render.bitrate_kbps",
            "Video bitrate in kbps",
            6000,
            Rule::Positive,
        ),
        (
            "srt.latency_ms",
            "Transfer latency in milliseconds",
            200,
            Rule::Positive,
        ),
        ("srt.mtu", "Datagram bytes", 1400, Rule::Positive),
        (
            "srt.window_packets",
            "Send window in packets",
            256,
            Rule::Positive,
        ),
        (
            "srt.timeout_ms",
            "Transfer timeout in milliseconds",
            30000,
            Rule::Positive,
        ),
        (
            "rist.buffer_ms",
            "RIST jitter and retransmission buffer in milliseconds",
            200,
            Rule::NonNegative,
        ),
        (
            "rist.mtu",
            "RIST RTP payload MTU in bytes",
            1316,
            Rule::Positive,
        ),
        (
            "rist.reorder_window_packets",
            "RIST reorder window size in packets",
            1024,
            Rule::NonNegative,
        ),
        (
            "rist.nack_interval_ms",
            "RIST RTCP NACK retransmission interval in milliseconds",
            20,
            Rule::Positive,
        ),
        (
            "rist.max_retransmits",
            "RIST maximum retransmissions per packet (zero for unlimited)",
            10,
            Rule::NonNegative,
        ),
        (
            "rist.rtcp_interval_ms",
            "RIST RTCP sender/receiver report interval in milliseconds (VSF TR-06-1: 1..=100, default 50)",
            50,
            Rule::BoundedInt { min: 1, max: 100 },
        ),
        (
            "rist.keepalive_ms",
            "RIST Main profile GRE keepalive interval in milliseconds (VSF TR-06-2: 1000..=10000, default 1000)",
            1000,
            Rule::BoundedInt { min: 1000, max: 10000 },
        ),
        (
            "rist.keepalive_startup_burst",
            "RIST Main profile startup keepalive burst count (VSF TR-06-2: 3..=10, default 3)",
            3,
            Rule::BoundedInt { min: 3, max: 10 },
        ),
        (
            "rist.keepalive_startup_interval_ms",
            "RIST Main profile startup keepalive burst spacing in milliseconds",
            100,
            Rule::NonNegative,
        ),
        (
            "rist.peer_idle_timeout_ms",
            "RIST idle peer tunnel timeout in milliseconds (TR-06-2 default 60000; zero disables)",
            60000,
            Rule::NonNegative,
        ),
        (
            "rist.reassembly_max_bytes",
            "RIST maximum buffered fragment bytes across incomplete messages (zero uncapped)",
            16777216,
            Rule::NonNegative,
        ),
        (
            "rist.reassembly_timeout_ms",
            "RIST incomplete message reassembly expiration timeout in milliseconds (zero disables)",
            5000,
            Rule::NonNegative,
        ),
        (
            "rist.drain_ms",
            "RIST post-send recovery drain duration in milliseconds (zero derives from buffer and retry horizon)",
            0,
            Rule::NonNegative,
        ),
        (
            "rist.timeout_ms",
            "RIST transfer timeout in milliseconds",
            15000,
            Rule::Positive,
        ),
        (
            "rist.virt_src_port",
            "RIST Main profile GRE virtual source port",
            1968,
            Rule::Positive,
        ),
        (
            "rist.virt_dst_port",
            "RIST Main profile GRE virtual destination port",
            1968,
            Rule::Positive,
        ),
        (
            "rist.bandwidth_kbps",
            "RIST transmit pacing bandwidth in kbps (zero for uncapped)",
            0,
            Rule::NonNegative,
        ),
        (
            "rist.pbkdf2_iterations",
            "RIST Main profile PBKDF2-HMAC-SHA256 iterations (VSF TR-06-2 default 1024)",
            1024,
            Rule::Positive,
        ),
        (
            "rist.key_rotation_packets",
            "RIST Main profile PSK nonce rotation interval in packets (zero for sequence-wrap rotation)",
            0,
            Rule::NonNegative,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            Unit::None,
            SettingValue::Int(if value < 0 { default_render_workers_count() } else { i128::from(value) }),
            rule,
            BOTH_MODES,
            1,
        ));
    }
}

#[inline(never)]
fn studio_loop_16(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, default_val, rule) in &[
        ("srt.passphrase_file", "Stream passphrase file", "", Rule::Text),
        ("srt.bind", "Local socket address", "", Rule::Text),
        ("srt.peer", "Remote socket address", "", Rule::Text),
        (
            "srt.role",
            "Connection role",
            "",
            Rule::Choice(&["", "caller", "listener", "rendezvous"]),
        ),
        (
            "rist.profile",
            "RIST profile (Simple TR-06-1 or Main TR-06-2)",
            "main",
            Rule::Choice(&["simple", "main"]),
        ),
        (
            "rist.role",
            "RIST connection role",
            "",
            Rule::Choice(&["", "caller", "listener", "rendezvous"]),
        ),
        ("rist.bind", "RIST local socket address", "", Rule::Text),
        ("rist.peer", "RIST remote socket address", "", Rule::Text),
        (
            "rist.encryption",
            "RIST Main profile PSK encryption cipher",
            "none",
            Rule::Choice(&["none", "aes128", "aes256"]),
        ),
        (
            "rist.passphrase_file",
            "RIST Main profile passphrase file",
            "",
            Rule::Text,
        ),
        (
            "rist.tunnel_mode",
            "RIST Main profile GRE tunnel encapsulation",
            "reduced_overhead",
            Rule::Choice(&["reduced_overhead", "ipv4_udp"]),
        ),
        (
            "rist.tunnel_src_ip",
            "RIST Full Datagram inner IPv4 source address",
            "10.255.0.1",
            Rule::Text,
        ),
        (
            "rist.tunnel_dst_ip",
            "RIST Full Datagram inner IPv4 destination address",
            "10.255.0.2",
            Rule::Text,
        ),
        (
            "rist.nack_mode",
            "RIST RTCP NACK encoding mode",
            "range",
            Rule::Choice(&["range", "bitmask", "both"]),
        ),
        (
            "rist.cname",
            "RIST RTCP SDES CNAME identifier",
            "disc-library",
            Rule::Text,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::None,
            SettingValue::Text(default_val.to_string()),
            rule,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_9: &[DescriptorSpec] = &[
// The preview viewport reads these five when the engine assembles an
    // operation request, so each is a live setting rather than a frozen default.
        DescriptorSpec::new(
        "preview_viewport.default_fit_mode",
        "Default fit mode for preview viewport framing",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("fit"),
        Rule::Choice(&["fit", "fill", "actual", "aspect"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.show_safe_guides",
        "Draw title-safe and action-safe guides in preview output",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.split_compare_ratio",
        "Split position for a compare output as a fraction of the width",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(0.5),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.zoom_step_percent",
        "Zoom percent added or removed per zoom step",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(25),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.checkerboard_alpha",
        "Composite transparent alpha and uncovered pixels over a checkerboard grid",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.resampler",
        "Default resampling filter for preview viewport scaling",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("lanczos"),
        Rule::Choice(&["lanczos", "bicubic", "bilinear", "nearest"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.tone_map",
        "Default HDR tone mapping policy for preview viewport display conversion",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "bt2390", "hable", "reinhard", "none"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.accelerator",
        "Compute accelerator preference for preview viewport processing with deterministic CPU fallback",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "gpu", "npu", "simd", "cpu"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.cache_max_frames",
        "Maximum cached preview frames in Standard and Performance modes (0 for byte-budget only)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(240),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.cache_max_bytes",
        "Maximum retained bytes for the preview frame cache (0 for automatic R16 memory budget)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "preview_viewport.decode_chunk_bytes",
        "Streaming decode I/O chunk size in bytes in Standard and Performance modes (0 for automatic headroom, or >= 6 bytes; lifted in YOLO)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(262_144),
        Rule::ZeroOrAtLeast(6),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "subtitle_search.language", "Subtitle language code", ValueType::Text, Unit::None,
        DefaultSpec::Text(crate::subtitle_search::DEFAULT_LANGUAGE), Rule::Text, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "subtitle_search.service", "Subtitle service URL or local catalog", ValueType::Text, Unit::None,
        DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "watch_state.threshold_percent", "Watched threshold (%)", ValueType::Float, Unit::None,
        DefaultSpec::Float(crate::watch_state::DEFAULT_THRESHOLD), Rule::Percentage, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "watch_state.auto_resume", "Resume unfinished files when playback opens", ValueType::Bool, Unit::None,
        DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "watch_state.checkpoint_ms", "Save playback progress every (ms, zero saves each frame)", ValueType::Int, Unit::Milliseconds,
        DefaultSpec::Int((crate::watch_state::DEFAULT_CHECKPOINT_MS) as i128), Rule::NonNegative, BOTH_MODES, 1,
    ),
];

#[inline(never)]
fn studio_loop_17(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        (
            "dvd_remote.auto_skip_warnings",
            "Skip the disc structure warnings the virtual remote reports",
            false,
        ),
        (
            "dvd_remote.resume_last_position",
            "Resume the last playback position when the virtual remote reopens a disc",
            false,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Bool,
            Unit::None,
            SettingValue::Bool(value),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ));
    }
}

#[inline(never)]
fn studio_loop_18(entries: &mut Vec<SettingDescriptor>) {
for &(key, label) in &[
        (
            "dvd_remote.default_audio_language",
            "Default audio language the virtual remote selects when a title starts",
        ),
        (
            "dvd_remote.default_subtitle_language",
            "Default subtitle language the virtual remote selects when a title starts",
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::None,
            SettingValue::Text(String::new()),
            Rule::Text,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_10: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "dvd_remote.repeat_delay_ms",
        "Repeat delay of the virtual remote in milliseconds",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int((DVD_REMOTE_REPEAT_DELAY_MS) as i128),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_19(entries: &mut Vec<SettingDescriptor>) {
// The caption conform runs on exact rational frame rates named by label;
    // the captions operation validates the label against the standards it
    // knows and refuses one it cannot conform to.
    for &(key, label, value) in &[
        (
            "captions.source_frame_rate",
            "Caption source frame rate",
            "29.97",
        ),
        (
            "captions.target_frame_rate",
            "Caption target frame rate",
            "25",
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::None,
            SettingValue::Text(value.to_owned()),
            Rule::Text,
            BOTH_MODES,
            2,
        ));
    }
}

static STUDIO_SPECS_11: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "studio.track_page",
        "Tracks per status page",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(256),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_20(entries: &mut Vec<SettingDescriptor>) {
// The network delivery: how a file is staged, verified and moved into
    // place on the destination volume.
    for &(key, label, value, unit, rule) in &[
        (
            "network_delivery.chunk_bytes",
            "Delivery chunk size in bytes",
            1 << 20,
            Unit::Bytes,
            Rule::Positive,
        ),
        (
            "network_delivery.max_attempts",
            "Delivery attempts before the job is refused",
            5,
            Unit::None,
            Rule::PositiveU32,
        ),
        (
            "network_delivery.retry_backoff_ms",
            "Delivery retry backoff in milliseconds",
            250,
            Unit::Milliseconds,
            Rule::NonNegative,
        ),
        (
            "network_delivery.reserve_bytes",
            "Free bytes kept on the destination volume beyond the file",
            64 << 20,
            Unit::Bytes,
            Rule::NonNegative,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            unit,
            SettingValue::Int(value),
            rule,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_12: &[DescriptorSpec] = &[
// The runtime memory budget: the ceiling the program runs under and the
    // reservation kept for the operating system, the drivers, the device
    // and safety needs.
        DescriptorSpec::new(
        "memory_budget.mode",
        "Memory resource mode",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("standard"),
        Rule::Choice(&["standard", "performance", "yolo"]),
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_21(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        (
            "memory_budget.ceiling_bytes",
            "Resident system-memory ceiling in bytes (zero follows the host)",
            0,
        ),
        (
            "memory_budget.reserve_bytes",
            "Bytes reserved for the operating system, drivers and device",
            2 << 30,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            Unit::Bytes,
            SettingValue::Int(value),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_13: &[DescriptorSpec] = &[
// Hardware video decoding runtime controls (Windows D3D11VA H.264/HEVC/AV1
    // and Linux Vulkan Video H.264/AV1 + startup pixel-verification window and
    // tolerance).
        DescriptorSpec::new(
        "hardware_decode.enabled",
        "Enable hardware video decoding (Windows D3D11VA H.264/HEVC/AV1 and Vulkan Video H.264/AV1)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "hardware_decode.av1_enabled",
        "Enable AV1 hardware decoding (Windows D3D11VA and Vulkan Video)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "hardware_decode.av1_verify_window_frames",
        "AV1 hardware decode verification window in frames (zero disables startup check)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(4),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "hardware_decode.av1_verify_max_plane_mae",
        "Maximum AV1 hardware verification per-plane MAE (8-bit equivalent)",
        ValueType::Float,
        Unit::Level,
        DefaultSpec::Float(0.25),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "silence_splitting.threshold_db", "Silence ceiling (dBFS)",
        ValueType::Float, Unit::Decibels, DefaultSpec::Float(-48.0),
        Rule::BoundedFloat { min: f64::MIN, max: 0.0 }, BOTH_MODES, 1,
    ),
    DescriptorSpec::new("silence_splitting.min_silence_ms", "Minimum silence", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(500), Rule::Positive, BOTH_MODES, 1),
    DescriptorSpec::new("silence_splitting.keep_silence_ms", "Silence kept on each side", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(100), Rule::NonNegativeU64, BOTH_MODES, 1),
    DescriptorSpec::new("silence_splitting.min_segment_ms", "Minimum segment length", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(1000), Rule::NonNegativeU64, BOTH_MODES, 1),
    DescriptorSpec::new("silence_splitting.audio_track", "Detection audio track (first is 1)", ValueType::Int, Unit::Count, DefaultSpec::Int(1), Rule::Positive, BOTH_MODES, 1),
    DescriptorSpec::new("silence_splitting.workers", "Silence analysis workers (0 uses all cores)", ValueType::Int, Unit::Count, DefaultSpec::Int(0), Rule::NonNegativeU64, BOTH_MODES, 1),
// The audio track splitter: the listening room the cut detector works
    // in, and the container, name and tag policy the split files carry.
        DescriptorSpec::new(
        "audio_track_splitter.silence_threshold_db",
        "Split silence threshold",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-54.0),
        Rule::SilenceThresholdDb,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.min_silence_seconds",
        "Split minimum silence duration",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(0.3),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.detect_fades",
        "Split on fade floors",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.padding_ms",
        "Split cut padding in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.output_format",
        "Split output container",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.name_template",
        "Split file name template",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("{index:02} - {title}"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_track_splitter.write_tags",
        "Split files carry playback tags",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    // In-house audio stem separation and voice isolation defaults.
    DescriptorSpec::new(
        "audio_stem_separation.stem_mode",
        "Stem separation layout (four_stem or five_stem with bass)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("four_stem"),
        Rule::Choice(crate::audio_stem_separation::STEM_MODE_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.fft_size",
        "Separation transform size",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(4096),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.hop_size",
        "Separation transform hop",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(1024),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.window",
        "Separation transform window",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("hann"),
        Rule::Choice(crate::audio_stem_separation::WINDOW_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.kaiser_beta",
        "Kaiser window shape",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(8.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.mask_strength",
        "Mask softness",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(1.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.hpss_time_width",
        "Harmonic-percussive time median width",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(31),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.hpss_freq_width",
        "Harmonic-percussive frequency median width",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(13),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.voice_band_low_hz",
        "Voice band low edge",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(120.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.voice_band_high_hz",
        "Voice band high edge",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(8000.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.voice_center_weight",
        "Stereo centre weight in the voice evidence",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(1.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.voice_tonality_weight",
        "Bin tonality weight in the voice evidence",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(1.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.residual_share",
        "Share the noise-like remainder keeps",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(1.0),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.bass_band_low_hz",
        "Bass crossover low edge in five-stem mode",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(120.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.bass_band_high_hz",
        "Bass crossover high edge in five-stem mode",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(400.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.repetition_separation",
        "Enable autocorrelation-based repeating-background separation",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.repetition_max_lag",
        "Maximum autocorrelation lag in STFT frames for repetition analysis",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(64),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.repetition_weight",
        "Repeating-background modulation weight",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.8),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.output_format",
        "Stem output container",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("wav"),
        Rule::Choice(crate::audio_stem_separation::OUTPUT_FORMAT_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.output_bit_depth",
        "Stem PCM width",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(24),
        Rule::BoundedInt { min: 8, max: 32 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.output_float",
        "Stems are written as float PCM",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.bitrate_kbps",
        "Compressed stem bitrate; zero leaves the encoder's own",
        ValueType::Int,
        Unit::KilobitsPerSecond,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.stem_template",
        "Stem file name template",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("{source} - {stem}"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.stem_peak_normalize",
        "Stems are scaled to a peak level",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.stem_peak_target",
        "Peak level a normalized stem is scaled to",
        ValueType::Float,
        Unit::Level,
        DefaultSpec::Float(1.0),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.write_tags",
        "Stems carry the playback tags of their input",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.stream_block_samples",
        "Streaming window/block size in samples; zero derives automatically",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_stem_separation.workers",
        "Worker count a run uses; zero takes the resource mode's",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
// The beat and tempo analyzer's own settings. Every one of them is a
    // setting the user can hold, so each one is registered here and read by
    // the operation, and each default is the value the analyzer ships with.
        DescriptorSpec::new(
        "beat_analysis.beats_per_bar",
        "Beats in one bar of the detected music",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(4),
        Rule::BoundedInt { min: 1, max: 64 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.sensitivity",
        "Onset detection sensitivity (higher reads quieter onsets)",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(1.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.split_format",
        "Sample encoding of split audio segments (pcm16 or float32)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("pcm16"),
        Rule::Choice(&["pcm16", "float32"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.split_mode",
        "Split boundary source (beats or bars)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("beats"),
        Rule::Choice(&["beats", "bars"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.tempo_change_tolerance_percent",
        "Percent two neighbouring tempo estimates may differ and stay one run",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(5),
        Rule::BoundedInt { min: 0, max: 100 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.tempo_max_bpm",
        "Upper tempo bound of the search",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(220),
        Rule::BoundedInt { min: 1, max: 10000 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.tempo_min_bpm",
        "Lower tempo bound of the search",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(40),
        Rule::BoundedInt { min: 1, max: 10000 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.tempo_window_seconds",
        "Seconds of audio each tempo estimate covers",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(5.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.window_ms",
        "Spectral analysis window in milliseconds",
        ValueType::Float,
        Unit::Milliseconds,
        DefaultSpec::Float(46.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.workers",
        "Worker threads the detector runs on, zero for every core",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "beat_analysis.write_bpm_tag",
        "Write a BPM sidecar tag next to the source",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
// The music video ripper: the container and the way a clip is cut, the
    // name the clips are given, where the words of a song come from, and the
    // bounds the detection measures the recording against.
        DescriptorSpec::new(
        "music_video_rip.container",
        "Music video clip container",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(crate::music_video_rip::CONTAINERS),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.cut_mode",
        "Music video clip cut mode",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("stream_copy"),
        Rule::Choice(crate::music_video_rip::CUT_MODES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.name_template",
        "Music video clip file name template",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("{index:02} - {title}"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.lyrics_source",
        "Where the words of a song are read from",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(crate::music_video_rip::LYRICS_SOURCES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.write_tags",
        "Music video clips carry playback tags",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.write_cover",
        "Music video clips carry cover art",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.write_lyrics_sidecar",
        "A words file is written beside each music video clip",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.overwrite",
        "Music video clips are written over an existing file",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.video_bitrate_kbps",
        "Rate the pictures of a re-encoded clip are coded at",
        ValueType::Int,
        Unit::KilobitsPerSecond,
        DefaultSpec::Int(4000),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.audio_bitrate_kbps",
        "Rate the sound of a re-encoded clip is coded at",
        ValueType::Int,
        Unit::KilobitsPerSecond,
        DefaultSpec::Int(192),
        Rule::AudioBitrate,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.workers",
        "Worker threads for music video detection and ripping (zero follows compute.parallel_encodes and resource mode)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.sensitivity",
        "How eagerly a music video boundary is kept",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.5),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.min_clip_ms",
        "Shortest music video clip that is kept",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(10_000),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.max_clip_ms",
        "Longest music video clip that is kept; zero keeps every length",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.silence_db",
        "Level at or below which a window of sound counts as silent",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-45.0),
        Rule::SilenceThresholdDb,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.min_silence_ms",
        "Shortest silence that separates two music video clips",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(400),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.boundary_window_ms",
        "Span around a boundary in which two measures count as one",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(1_500),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.confidence_floor",
        "Confidence a music video boundary must reach",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.55),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.confidence_span",
        "How much the sensitivity moves the confidence a boundary needs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.25),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.level_window_ms",
        "Span of one window of sound level",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(20),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.level_hop_ms",
        "Distance between one window of sound level and the next",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(10),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.fft_size",
        "Size of the transform the spectrum is measured with",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(1024),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.frame_hop_ms",
        "Distance between one spectral frame and the next",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(512),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.peak_floor_percent",
        "Spectral peak floor as a share of the loudest peak",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(40),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.peaks_per_frame",
        "Spectral peaks one frame contributes",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(12),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.peak_tolerance",
        "Slack two spectral peaks may carry and still count as one",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(3),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.spectral_change_percent",
        "Share of peaks that must change for a spectrum to count as changed",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(12),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.onset_match_ms",
        "Span around a beat in which a boundary may sit",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(120),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.tempo_min_bpm",
        "Slowest tempo the detection will believe",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(60.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.tempo_max_bpm",
        "Fastest tempo the detection will believe",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(180.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.grid_size",
        "Width and height of the grid a picture is reduced to",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(32),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.black_luma",
        "Luma at or below which a pixel counts as dark",
        ValueType::Int,
        Unit::Level,
        DefaultSpec::Int(24),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.shot_change_level",
        "Picture movement at or above which one shot changes to the next",
        ValueType::Int,
        Unit::Level,
        DefaultSpec::Int(10),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.still_level",
        "Picture movement at or below which a picture counts as still",
        ValueType::Int,
        Unit::Level,
        DefaultSpec::Int(2),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.title_card_frames",
        "Still pictures in a row that make a title card",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(6),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.title_card_extreme_percent",
        "Share of extreme pixels at or above which a still picture is a title card",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(35),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.overlay_change_level",
        "Corner movement at or above which an overlay is said to have changed",
        ValueType::Int,
        Unit::Level,
        DefaultSpec::Int(5),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.silence_weight",
        "How much a silence at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.45),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.spectral_weight",
        "How much a change of spectrum at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.35),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.onset_weight",
        "How much a beat at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.20),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.shot_weight",
        "How much a shot change at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.40),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.title_card_weight",
        "How much a title card at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.25),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.letterbox_weight",
        "How much a change of letterbox at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.20),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "music_video_rip.overlay_weight",
        "How much a change of overlay at a boundary weighs",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(0.15),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
// The broadcast sidechain ducking: the live-voice key that lowers the
    // music bed, and the per-source routing that carries the program.
        DescriptorSpec::new(
        "audio_ducking.enabled",
        "Ducking enabled",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.threshold_db",
        "Ducking key threshold",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-24.0),
        Rule::SoundLevel,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.ratio",
        "Ducking ratio",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(4.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.amount_db",
        "Ducking amount",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(18.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.attack_ms",
        "Ducking attack in milliseconds",
        ValueType::Float,
        Unit::Milliseconds,
        DefaultSpec::Float(10.0),
        Rule::LimiterAttackMs,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.release_ms",
        "Ducking release in milliseconds",
        ValueType::Float,
        Unit::Milliseconds,
        DefaultSpec::Float(250.0),
        Rule::LimiterReleaseMs,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.hold_ms",
        "Ducking hold in milliseconds",
        ValueType::Float,
        Unit::Milliseconds,
        DefaultSpec::Float(120.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_ducking.max_output_tracks",
        "Ducking output track count",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(6),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.sensitivity",
        "Detection sensitivity (0–100)",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(50.0),
        Rule::Percentage,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.cut_threshold",
        "Shot change threshold (%)",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(30.0),
        Rule::Percentage,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.frame_start",
        "First displayed frame (zero-based)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::BoundedInt { min: 0, max: i64::MAX },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.frame_count",
        "Frames to analyze (zero for rest)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::BoundedInt { min: 0, max: i64::MAX },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.min_repetitions",
        "Minimum recurring prediction peaks",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(3),
        Rule::BoundedInt { min: 3, max: i64::MAX },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.workers",
        "Analysis workers (zero for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::BoundedInt { min: 0, max: i64::MAX },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "generation_loss_detection.yolo",
        "Unrestricted analysis resources",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
// The intro/credits marker detector: the sampling rate, the thresholds
    // for black frames, silence, and credit-like visuals, the cross-episode
    // matching window, the report floor, and the player's skip policy. Every
    // knob is a setting the user can hold, and each default is the value the
    // detector ships with.
        DescriptorSpec::new(
        "intro_credits_markers.sample_fps",
        "Intro marker analysis frame sampling rate",
        ValueType::Float,
        Unit::FramesPerSecond,
        DefaultSpec::Float(2.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.black_threshold",
        "Intro marker black frame luma threshold",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(16),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.black_spread",
        "Intro marker black frame spread allowance",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(24),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.black_min_ms",
        "Intro marker minimum black run in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(400),
        Rule::BoundedInt {
            min: 0,
            max: 600_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.silence_threshold_db",
        "Intro marker silence threshold",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-45.0),
        Rule::SilenceThresholdDb,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.silence_min_ms",
        "Intro marker minimum silence run in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(700),
        Rule::BoundedInt {
            min: 0,
            max: 600_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.audio_block_ms",
        "Intro marker audio analysis block in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(200),
        Rule::BoundedInt { min: 50, max: 2_000 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.match_threshold",
        "Intro marker cross-episode match threshold",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.82),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.match_min_ms",
        "Intro marker minimum repeated span in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(3_000),
        Rule::BoundedInt {
            min: 500,
            max: 60_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.match_step_ms",
        "Intro marker match search step in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(1_000),
        Rule::BoundedInt {
            min: 100,
            max: 10_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.repeat_search_seconds",
        "Intro marker repeat search horizon in seconds",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(120),
        Rule::BoundedInt {
            min: 10,
            max: 1_800,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.intro_min_ms",
        "Intro marker minimum intro length in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(5_000),
        Rule::BoundedInt {
            min: 0,
            max: 300_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.credits_edge_density",
        "Intro marker credit text edge density threshold",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(20.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.credits_min_ms",
        "Intro marker minimum credits run in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(4_000),
        Rule::BoundedInt {
            min: 500,
            max: 120_000,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.credits_tail_share",
        "Intro marker credits tail share of the episode",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.35),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.min_confidence",
        "Intro marker report confidence floor",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.35),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.max_frames",
        "Intro marker maximum decoded frames per file",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.workers",
        "Intro marker analysis worker threads",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "intro_credits_markers.auto_skip",
        "Intro marker player skip enabled",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "target_quality_encoding.target_quality", "Minimum perceptual score on every frame (0–100)",
        ValueType::Float, Unit::None, DefaultSpec::Float(90.0), Rule::Percentage, BOTH_MODES, 1,
    ),
    DescriptorSpec::new(
        "target_quality_encoding.shortfall", "Unreachable target (fail or publish with a warning)",
        ValueType::Text, Unit::Choice, DefaultSpec::Text("fail"),
        Rule::Choice(&["fail", "report"]), BOTH_MODES, 1,
    ),
];

#[inline(never)]
fn studio_loop_22(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, default, min, max) in &[
        ("target_quality_encoding.min_qp", "Finest scene quantizer", 0, 0, 51),
        ("target_quality_encoding.max_qp", "Coarsest scene quantizer", 51, 0, 51),
        ("target_quality_encoding.qp_step", "Quantizer search step (one tests every value)", 1, 1, 51),
        ("target_quality_encoding.keyframe_interval", "Keyframe interval in frames", 48, 1, u32::MAX as i64),
        ("target_quality_encoding.audio_kbps", "AAC bitrate in kbps", 192, 1, u32::MAX as i64),
        ("target_quality_encoding.workers", "Scene search workers (zero for automatic)", 0, 0, i64::MAX),
        ("target_quality_encoding.max_frames", "Frames to encode (zero for all)", 0, 0, i64::MAX),
        ("target_quality_encoding.histogram_bins", "Luma histogram bins", 64, 4, 256),
        ("target_quality_encoding.block_size", "Scene analysis block edge in pixels", 16, 2, i64::MAX),
        ("target_quality_encoding.block_delta", "Block change in luma levels", 8, 0, 255),
        ("target_quality_encoding.block_change_percent", "Minimum percentage of changed blocks", 35, 0, 100),
        ("target_quality_encoding.adaptive_window", "Scene analysis history in frames", 96, 4, i64::MAX),
        ("target_quality_encoding.cut_margin_percent", "Cut margin as percent of standard deviation", 250, 0, i64::MAX),
        ("target_quality_encoding.cut_gap_frames", "Minimum spacing between cuts in frames", 1, 0, i64::MAX),
        ("target_quality_encoding.hard_cut_percent", "Immediate cut at this global change percentage (zero for adaptive only)", 30, 0, 100),
    ] {
        entries.push(descriptor(key, label, ValueType::Int, Unit::Count,
            SettingValue::Int(default), Rule::BoundedInt { min, max }, BOTH_MODES, 1));
    }
    for (key, label, value) in [
        ("combing_detection.sensitivity", "Field artifact sensitivity", 0.6),
        ("combing_detection.motion_threshold", "Minimum temporal luma change (zero includes stationary combs)", 0.0),
    ] {
        entries.push(descriptor(key, label, ValueType::Float, Unit::Fraction,
            SettingValue::Float(value), Rule::Fraction, BOTH_MODES, 1));
    }
    for (key, label, unit, default, minimum) in [
        ("combing_detection.min_duration_ms", "Minimum continuous artifact duration", Unit::Milliseconds, 0, 0),
        ("combing_detection.min_pixels", "Minimum connected artifact area", Unit::Pixels, 8, 1),
        ("combing_detection.tracking_radius", "Region tracking distance between frames", Unit::Pixels, 4, 0),
        ("combing_detection.region_x", "Left edge of analysis region", Unit::Pixels, 0, 0),
        ("combing_detection.region_y", "Top edge of analysis region", Unit::Pixels, 0, 0),
        ("combing_detection.region_width", "Region width (zero to right edge)", Unit::Pixels, 0, 0),
        ("combing_detection.region_height", "Region height (zero to bottom edge)", Unit::Pixels, 0, 0),
        ("combing_detection.outline_width", "Preview outline thickness", Unit::Pixels, 2, 1),
        ("combing_detection.workers", "Analysis workers (zero for all cores)", Unit::Count, 0, 0),
    ] {
        entries.push(descriptor(key, label, ValueType::Int, unit, SettingValue::Int(default),
            Rule::MinInt { min: minimum }, BOTH_MODES, 1));
    }
    entries.push(descriptor("combing_detection.artifacts", "Field artifact types", ValueType::Text,
        Unit::Choice, SettingValue::Text("both".into()),
        Rule::Choice(&["both", "combing", "blended_fields"]), BOTH_MODES, 1));
}

const RADIO_PODCAST_OUTPUT_FORMATS: &[&str] = &crate::radio_podcast::AUDIO_OUTPUT_FORMATS;

static STUDIO_SPECS_14: &[DescriptorSpec] = &[
// The scene-cut detector's own thresholds. Every one of them is a
    // setting the user can hold, so each one is registered here and read by
    // the operation, and each default is the value the detector ships with.
        DescriptorSpec::new(
        "scene_cut.adaptive_window",
        "Scene cut adaptation window in analysed frames",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(96),
        Rule::BoundedInt {
            min: 2,
            max: i64::MAX,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.bitrate_kbps",
        "Target video bitrate in kbps when re-encoding cut scenes",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(4000),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.black_min_frames",
        "Consecutive dark frames that make a black segment",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(1),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.black_spread",
        "Largest mean spread a dark frame may carry",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(8),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.black_threshold",
        "Mean luma a frame must stay under to read as black",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(16),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.block_change_percent",
        "Minimum share of picture blocks that must change to declare a cut",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(35),
        Rule::BoundedInt { min: 0, max: 100 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.block_delta",
        "Mean block change that makes a block differ",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(8),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.block_size",
        "Block edge in pixels for spatial block-change measurement",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(16),
        Rule::BoundedInt {
            min: 2,
            max: i64::MAX,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.cut_gap_frames",
        "Frames that separate two cuts into two chapters",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(12),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.cut_margin_percent",
        "Percent above the running distance a cut must reach",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(250),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.cut_mode",
        "Output layout for scene_cut cut action (segments or chaptered)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("segments"),
        Rule::Choice(&["segments", "chaptered"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.freeze_min_frames",
        "Consecutive unchanged frames that make a freeze",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(2),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.freeze_threshold",
        "Mean luma delta a pair may stay under to read as frozen",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(1),
        Rule::BoundedInt { min: 0, max: 255 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.histogram_bins",
        "Luminance bins of the cut detector histogram",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(64),
        Rule::BoundedInt {
            min: 4,
            max: 256,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.max_frames",
        "Frames to analyse, zero for the whole picture",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.stream_copy",
        "Use lossless stream copy when scene cuts align on keyframes",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "scene_cut.workers",
        "Worker threads the detector runs on, zero for every core",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
// The spectral audio editor: the transform geometry the spectrogram and
    // the overlap-add renderer work at, and the depth the non-destructive
    // edit history keeps.
        DescriptorSpec::new(
        "spectral_audio_editor.fft_size",
        "Spectral analysis window in samples (a power of two)",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(2048),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "spectral_audio_editor.hop_size",
        "Spectral analysis hop in samples",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(512),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "spectral_audio_editor.fade_ms",
        "Edit boundary fade in milliseconds",
        ValueType::Float,
        Unit::Milliseconds,
        DefaultSpec::Float(10.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "spectral_audio_editor.history_limit",
        "Undo history depth in edits",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(32),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
// Acoustic fingerprint matching: the agreement and the overlap a match
    // must reach, the index the fingerprints persist in, the transform
    // geometry they run at, the workers batch work spreads across, and the
    // folder depth a scan follows.
        DescriptorSpec::new(
        "audio_fingerprint.audio_track",
        "Audio track (primary, all or a number from 1)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("primary"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.threshold_percent",
        "Agreement percentage a fingerprint match must reach",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(40.0),
        Rule::Percentage,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.min_match_seconds",
        "Overlap seconds a fingerprint match must keep",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(3.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.index_path",
        "File the fingerprints persist in",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text("audio-fingerprint-index.jsonl"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.analysis_sample_rate",
        "Sample rate in Hz audio is resampled to for fingerprint analysis",
        ValueType::Int,
        Unit::Hertz,
        DefaultSpec::Int(16_000),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.fft_size",
        "Fingerprint analysis window in samples (a power of two)",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(4096),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.hop_samples",
        "Fingerprint analysis hop in samples",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(1024),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.max_peaks_per_frame",
        "Maximum spectral peaks kept per frame, zero for unlimited",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(8),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.max_times_per_hash",
        "Maximum anchor occurrences kept per hash during alignment, zero for unlimited",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(8),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.min_freq_hz",
        "Lowest frequency in Hz the fingerprint peak picker considers",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(70.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.max_freq_fraction",
        "Highest frequency the fingerprint peak picker considers as a fraction of the Nyquist rate",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.92),
        Rule::PositiveFraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.relative_floor",
        "Relative floor multiplier above the local average magnitude required for a spectral peak",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(0.30),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.frame_dynamic_floor",
        "Minimum peak magnitude as a fraction of each frame's strongest spectral bin",
        ValueType::Float,
        Unit::Fraction,
        DefaultSpec::Float(0.001),
        Rule::Fraction,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.peak_neighbours",
        "Half-width in spectral bins of the local-maximum peak neighbourhood",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(2),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.floor_window_bins",
        "Half-width in spectral bins of the local average magnitude floor window",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(16),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.pair_frame_distances",
        "Comma-separated positive frame lookahead distances used to pair spectral peaks",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("1,2,4"),
        Rule::PositiveIntList,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.max_pair_frame_distance",
        "Maximum frame distance ahead a peak is paired, zero for unlimited",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(4),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.frequency_bins_per_bucket",
        "Spectral bins grouped into one normalized frequency bucket",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(32),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.hash_dt_hz",
        "Time-distance quantization grid in Hz encoded inside each fingerprint hash",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(16.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.offset_hz",
        "Time-offset histogram voting grid in Hz used during fingerprint alignment",
        ValueType::Float,
        Unit::Hertz,
        DefaultSpec::Float(64.0),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.workers",
        "Worker threads fingerprinting and alignment run on, zero for automatic/all available cores",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audio_fingerprint.recursive",
        "Folder scans follow subfolders",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
// The audio CD rip: the container the tracks are written in, the name
    // they are given and the policy the rip follows when it writes them.
        DescriptorSpec::new(
        "cd_rip.output_format",
        "Ripped track container",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("flac"),
        Rule::Choice(crate::cd_rip::OUTPUT_FORMAT_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.name_template",
        "Ripped track file name template",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("{index} - {title}"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.write_tags",
        "Ripped tracks carry playback tags",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.write_track_sheet",
        "A track sheet is written beside the ripped tracks",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.include_pregap",
        "Ripped tracks include the track pregap",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.overwrite",
        "Ripped tracks replace an existing file",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.bitrate_kbps",
        "Ripped lossy track bitrate",
        ValueType::Int,
        Unit::KilobitsPerSecond,
        DefaultSpec::Int(192),
        Rule::AudioBitrate,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.extraction_mode",
        "Audio CD sector extraction mode (burst or secure)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text(crate::cd_rip::secure::DEFAULT_EXTRACTION_MODE),
        Rule::Choice(crate::cd_rip::EXTRACTION_MODES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.verify_reads",
        "Matching verification read passes required per block in secure mode",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_VERIFY_READS) as i128),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.max_rereads",
        "Maximum additional rereads per block on mismatch or read error",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_MAX_REREADS) as i128),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.jitter_correction",
        "Enable overlap-based sample-accurate jitter correction",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(crate::cd_rip::secure::DEFAULT_JITTER_CORRECTION),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.overlap_frames",
        "Overlapping CD-DA frames read across block boundaries for jitter alignment",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_OVERLAP_FRAMES) as i128),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.read_offset_samples",
        "Drive read sample offset compensation in stereo samples",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_READ_OFFSET_SAMPLES) as i128),
        Rule::BoundedInt {
            min: (i32::MIN) as i64,
            max: (i32::MAX) as i64,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.abort_on_unrecoverable",
        "Fail a track if secure rereads cannot reach consensus on a block",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(crate::cd_rip::secure::DEFAULT_ABORT_ON_UNRECOVERABLE),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.block_frames",
        "CD-DA frames requested per read block",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_BLOCK_FRAMES) as i128),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "cd_rip.transfer_frames",
        "CD-DA frames transferred per optical drive I/O call",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int((crate::cd_rip::secure::DEFAULT_TRANSFER_FRAMES) as i128),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
// The Premiere ingest pre-work: the codec and the rate control the
    // mezzanine is written with, the way the stems are cut, the size of the
    // edit proxy and the resource mode the run works in.
        DescriptorSpec::new(
        "premiere_ingest.preset",
        "Ingest mezzanine preset",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("prores_422_master"),
        Rule::Choice(crate::premiere_ingest::PRESET_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.codec",
        "Ingest mezzanine codec",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("prores_422"),
        Rule::Choice(crate::premiere_ingest::CODEC_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.rate_control",
        "Ingest encoder rate control",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("vbr_1pass"),
        Rule::Choice(crate::premiere_ingest::RATE_CONTROL_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.frame_rate",
        "Ingest picture frame rate",
        ValueType::Text,
        Unit::FramesPerSecond,
        DefaultSpec::Text("24"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.target_bitrate",
        "Ingest target bitrate in kilobits per second",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(8_000),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.max_bitrate",
        "Ingest peak bitrate ceiling in kilobits per second",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(12_000),
        Rule::PositiveU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.crf",
        "Ingest constant rate factor",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(23),
        Rule::BoundedInt {
            min: (crate::premiere_ingest::MIN_CRF) as i64,
            max: (crate::premiere_ingest::MAX_CRF) as i64,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.stem_layout",
        "Ingest stem layout",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("track"),
        Rule::Choice(crate::premiere_ingest::STEM_LAYOUT_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.proxy_scale",
        "Ingest edit proxy scale",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("quarter"),
        Rule::Choice(crate::premiere_ingest::PROXY_SCALE_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.resource_mode",
        "Ingest resource mode",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("standard"),
        Rule::Choice(crate::premiere_ingest::RESOURCE_MODE_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.workers",
        "Ingest parallel frame workers (zero auto)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "premiere_ingest.mkv_metadata_limit_bytes",
        "Matroska metadata read limit in bytes (zero uncapped)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int((crate::premiere_ingest::DEFAULT_MKV_METADATA_LIMIT_BYTES as i64) as i128),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
// The PNG image-sequence export's settings. The source and the output
    // directory are request fields, so they carry no descriptor here; the
    // encoding decisions below are what an operator can persist.
        DescriptorSpec::new(
        "png_sequence.colour_type",
        "PNG sequence colour type (RGB or RGBA; the source decides when unset)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("rgb"),
        Rule::Choice(&["rgb", "rgba"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.bit_depth",
        "PNG sequence bit depth (8 or 16; the source decides when unset)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("8"),
        Rule::Choice(&["8", "16"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.compression_level",
        "PNG sequence DEFLATE compression level (0 to 9)",
        ValueType::Int,
        Unit::Level,
        DefaultSpec::Int(6),
        Rule::BoundedInt { min: 0, max: 9 },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.row_filter",
        "PNG sequence row filter (auto lets the encoder choose)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "none", "sub", "up", "avg", "paeth"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.interlace",
        "PNG sequence interlacing (none or Adam7)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("none"),
        Rule::Choice(&["none", "adam7"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.workers",
        "PNG sequence encoder worker threads (zero picks from the host)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU32,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.read_cache_frames",
        "PNG sequence reader frame cache capacity (zero follows the active resource mode)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "motion_blur.max_cached_frames",
        "Motion blur high-depth video reader frame cache capacity (zero follows the active resource mode)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.name_pattern",
        "PNG sequence file name pattern (index, frame or time placeholders)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("frame_{index:05}.png"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "png_sequence.frame_rate",
        "PNG sequence frame rate for the time placeholder (for example 24 or 24000/1001)",
        ValueType::Text,
        Unit::FramesPerSecond,
        DefaultSpec::Text("24"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio.output_dir",
        "Default radio recording folder (empty uses data directory)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::OutputFolder,
        BOTH_MODES,
        2,
    ),
// The wishlist, auto-chapter splitter and cover-art pipeline.
        DescriptorSpec::new(
        "audials_autotag.silence_threshold_db",
        "Autotag split silence threshold in decibels",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-54.0),
        Rule::SilenceThresholdDb,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.min_silence_seconds",
        "Autotag split silence that has to last for a cut",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(0.3),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.detect_fades",
        "Autotag splits on fade floors",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.padding_ms",
        "Autotag cut padding in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(150),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.output_format",
        "Autotag output container",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.name_template",
        "Autotag file name template",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("{index:02} - {artist} - {title}"),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.write_tags",
        "Autotag tracks carry playback tags",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.embed_cover",
        "Autotag tracks carry the cover picture",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.match_genre",
        "Autotag wishlist matches the genre rule as well",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audials_autotag.min_track_seconds",
        "Autotag shortest track that is written",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(0.0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
// First-class Internet Radio, Podcast, and Audiobook hub defaults.
        DescriptorSpec::new(
        "radio.output_format",
        "Radio recording output audio format",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(RADIO_PODCAST_OUTPUT_FORMATS),
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "radio.split_on_metadata",
        "Split radio streams automatically on ICY track metadata changes",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.split_songs",
        "Split radio recordings into individual songs on metadata and silence transitions",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio.skip_ads",
        "Filter radio commercials, station IDs, and jingles",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio.min_song_seconds",
        "Minimum recorded radio track duration in seconds",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(30),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio.max_parallel_stations",
        "Maximum simultaneous radio stations recorded in parallel",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(100),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.write_tags",
        "Embed artist, title, and station tags in recorded radio tracks",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio_song_history.retention_seconds",
        "Keep recently played radio song entries for this many seconds (0 keeps every entry)",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(0),
        Rule::NonNegativeU64,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio_song_history.keep_audio",
        "Keep a copy of the audio of songs added to the radio song history",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "radio_song_history.workers",
        "Parallel workers for radio song history scans, audio copies and pruning (zero for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
// Podcast subscription, polling, and episode download defaults.
        DescriptorSpec::new(
        "podcast.output_dir",
        "Default podcast episode folder (empty uses data directory)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::OutputFolder,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "podcast.output_format",
        "Podcast episode output audio format",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("source"),
        Rule::Choice(RADIO_PODCAST_OUTPUT_FORMATS),
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "podcast.poll_interval_minutes",
        "Default podcast feed polling interval in minutes",
        ValueType::Int,
        Unit::Minutes,
        DefaultSpec::Int(60),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "podcast.refresh_interval_minutes",
        "Podcast feed scheduled refresh interval in minutes",
        ValueType::Int,
        Unit::Minutes,
        DefaultSpec::Int(60),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "podcast.auto_download",
        "Automatically download new podcast episodes during scheduled polls",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "podcast.keep_latest",
        "Number of recent podcast episodes kept per subscription",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(5),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "podcast.max_episodes_retained",
        "Maximum episodes tracked per podcast subscription",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(20),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "audiobook.output_format",
        "Audiobook chapter export format",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("m4b"),
        Rule::Choice(crate::media_hub::MEDIA_HUB_OUTPUT_FORMATS),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audiobook.chapter_silence_db",
        "Audiobook chapter-break silence threshold in decibels",
        ValueType::Float,
        Unit::Decibels,
        DefaultSpec::Float(-45.0),
        Rule::SilenceThresholdDb,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "audiobook.chapter_min_silence_seconds",
        "Audiobook chapter-break minimum pause in seconds",
        ValueType::Float,
        Unit::Seconds,
        DefaultSpec::Float(1.2),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
// The restoration and upscale presets: the catalog entry the operations
    // pick when a request names none, the picture height they drive when a
    // request names none, and whether a registered peer may add refinement
    // notes beside the deterministic recipe.
        DescriptorSpec::new(
        "restore_presets.default_preset",
        "Default restoration preset identifier",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("dvd-480-to-1080"),
        Rule::Choice(&[
            "dvd-480-to-1080",
            "dvd-480-to-2160",
            "hd-1080-to-2160",
            "uhd-8k-ready",
            "tape-interlaced",
            "film-grain",
            "animation",
        ]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "restore_presets.target_height",
        "Output picture height the restore operation drives (zero keeps the preset height)",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "restore_presets.ai_refine",
        "Let a registered peer add refinement notes beside the deterministic recipe",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
// The layout scaling preferences. Every one of them is a field of the
    // `layout_scaling` operation and the live GUI scaling pipeline, so the
    // CLI, the Operations panel, the live window/canvas and the RPC bridge
    // all read the values the user persisted here.
        DescriptorSpec::new(
        "layout.scale_preference",
        "Layout scale (auto follows the display report)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("auto"),
        Rule::LayoutScalePreference,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "layout.display_dpi",
        "Display resolution the layout scales from",
        ValueType::Float,
        Unit::None,
        DefaultSpec::Float(96.0),
        Rule::DisplayDpi,
        BOTH_MODES,
        2,
    ),
];

#[inline(never)]
fn studio_loop_23(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value, rule) in &[
        (
            "layout.window_width",
            "Window width in logical pixels",
            1200,
            Rule::PixelExtent {
                min: 640,
                max: 16_384,
            },
        ),
        (
            "layout.window_height",
            "Window height in logical pixels",
            750,
            Rule::PixelExtent {
                min: 480,
                max: 16_384,
            },
        ),
        (
            "layout.margin",
            "Margin a fit leaves around the window",
            24,
            Rule::PixelExtent {
                min: 1,
                max: 512,
            },
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            Unit::Pixels,
            SettingValue::Int(value),
            rule,
            BOTH_MODES,
            2,
        ));
    }
}

static STUDIO_SPECS_15: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "ui.window_backend",
        "Window surface backend (auto follows the desktop session)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "x11", "wayland"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "delivery_presets.catalog",
        "Delivery presets added or replaced at runtime",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "delivery_presets.overrides",
        "Delivery preset override tokens saved as defaults",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
];

static STUDIO_TYPED_24: &[(&str, &str, ValueType, Unit, DefaultSpec, Rule)] = &[
        (
            "scene_collections.directory",
            "Scene collections folder (blank uses the data folder's scene-collections)",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "scene_collections.active_collection",
            "Active scene collection name",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "scene_collections.active_profile",
            "Active profile name",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "scene_collections.relink_search_folder",
            "Folder searched recursively when relinking missing media",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
    ];

static STUDIO_SPECS_16: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "scene_collections.export_format",
        "Scene collection and profile export format",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text(SCENE_COLLECTION_EXPORT_FORMATS[0]),
        Rule::Choice(&SCENE_COLLECTION_EXPORT_FORMATS),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "capture.active_profile",
        "Active custom capture profile",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "capture.basic_profile",
        "Active custom capture profile for basic capture",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "capture.studio_profile",
        "Active custom capture profile for studio recording",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "capture.stream_profile",
        "Active custom capture profile for live streaming",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.directory",
        "Custom capture profiles folder (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_target",
        "Default target for applying custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("studio"),
        Rule::Choice(&["studio", "basic", "streaming", "all"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_container",
        "Default container for new custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("mp4"),
        Rule::Choice(&["mp4", "hybrid_mp4", "fmp4", "mkv", "webm", "mov", "ts", "flv"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_video_codec",
        "Default video codec for new custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("h264"),
        Rule::Choice(&[
            "h264",
            "h264_intra",
            "avc_intra",
            "hevc",
            "av1",
            "vp8",
            "prores_proxy",
            "prores_lt",
            "prores_422",
            "prores_422_hq",
            "prores_4444",
            "prores_4444_xq",
            "dnxhr_lb",
            "dnxhr_sq",
            "dnxhr_hq",
            "dnxhr_hqx",
            "dnxhr_444",
            "dnxhd",
            "ffv1",
            "mjpeg",
        ]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_audio_codec",
        "Default audio codec for new custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("aac"),
        Rule::Choice(&["aac", "pcm", "flac", "ac3", "vorbis"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_scaling_mode",
        "Default scaling mode for new custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("fit"),
        Rule::Choice(&["source", "fit", "fill", "stretch", "upscale"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.default_scaling_filter",
        "Default scaling filter for new custom capture profiles",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("lanczos"),
        Rule::Choice(&["lanczos", "bicubic", "bilinear", "area"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.batch_frames",
        "Video frame batch size for capture profile recording (0 for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.audio_packet_batch",
        "Audio packets decoded per chunk during capture profile recording (0 for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.stream_connect_timeout_ms",
        "Live streaming transport connect timeout in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(5_000),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "custom_capture_profiles.digest_buffer_bytes",
        "Streaming file digest I/O buffer size in bytes",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(65_536),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "legacy_intake.default_output_container",
        "Default output container for legacy intake conversion",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("mp4"),
        Rule::Choice(&["mp4", "hybrid_mp4", "mkv", "mov", "webm", "wav", "flac"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "legacy_intake.default_tv_system",
        "Default television system for legacy tape intake",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("auto"),
        Rule::Choice(&["auto", "ntsc", "pal"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "legacy_intake.fallback_fps",
        "Fallback frame rate for untimed legacy transport streams (rational or decimal, e.g. 25, 29.97, 30000/1001)",
        ValueType::Text,
        Unit::FramesPerSecond,
        DefaultSpec::Text("25"),
        Rule::RationalFrameRate,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "legacy_intake.workers",
        "Batch legacy intake parallel workers (zero for automatic multicore)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_25(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        (
            "legacy_intake.preserve_timecode",
            "Preserve the source timecode in legacy intake outputs",
            true,
        ),
        (
            "legacy_intake.strict_header_validation",
            "Reject truncated or corrupt legacy tape and container headers",
            true,
        ),
        (
            "legacy_intake.demux_extract_audio",
            "Extract source audio streams during legacy intake demux",
            true,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Bool,
            Unit::None,
            SettingValue::Bool(value),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_TYPED_26: &[(&str, &str, ValueType, Unit, DefaultSpec, Rule)] = &[
        (
            "timecode_slate.timecode_position",
            "Where the timecode is drawn",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("bottom_left"),
            Rule::Choice(&TIMECODE_SLATE_POSITIONS),
        ),
        (
            "timecode_slate.timecode_height_pct",
            "Height of the timecode as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(8.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.timecode_box",
            "Draw a box behind the timecode",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
        ),
        (
            "timecode_slate.timecode_opacity",
            "How much of the timecode is painted",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(1.0),
            Rule::Fraction,
        ),
        (
            "timecode_slate.timecode_colour",
            "Colour of the timecode",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("#FFFFFF"),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_frames",
            "Pictures of slate the job leads with",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "timecode_slate.slate_title",
            "Headline of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_subtitle",
            "Subtitle of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_reel",
            "Reel of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_date",
            "Date of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_operator",
            "Operator of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_notes",
            "Notes of the slate card",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.slate_background",
            "Background of the slate card",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("black"),
            Rule::Choice(&TIMECODE_SLATE_BACKGROUNDS),
        ),
        (
            "timecode_slate.slate_title_pct",
            "Height of the slate headline as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(12.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.slate_text_pct",
            "Height of the slate detail lines as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(6.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.frame_rate_num",
            "Numerator of the clock rate",
            ValueType::Int,
            Unit::FramesPerSecond,
            DefaultSpec::Int(25),
            Rule::PositiveU32,
        ),
        (
            "timecode_slate.frame_rate_den",
            "Denominator of the clock rate",
            ValueType::Int,
            Unit::FramesPerSecond,
            DefaultSpec::Int(1),
            Rule::PositiveU32,
        ),
        (
            "timecode_slate.frame_rate_source",
            "Take the clock rate from the source",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
        ),
        (
            "timecode_slate.drop_frame",
            "Count the clock by the drop-frame rule",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
        ),
        (
            "timecode_slate.start_frame",
            "Frame number the first picture carries",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "timecode_slate.start_timecode",
            "Clock reading the first picture carries",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "timecode_slate.safe_areas",
            "Draw the title and action safe areas",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
        ),
        (
            "timecode_slate.action_safe_width_pct",
            "Width of the action safe area as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(93.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.action_safe_height_pct",
            "Height of the action safe area as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(93.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.title_safe_width_pct",
            "Width of the title safe area as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(90.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.title_safe_height_pct",
            "Height of the title safe area as a share of the picture",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(80.0),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.guide_style",
            "Way the safe areas are drawn",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("outline"),
            Rule::Choice(&TIMECODE_SLATE_GUIDE_STYLES),
        ),
        (
            "timecode_slate.guide_width_pct",
            "Thickness of the safe areas as a share of the picture height",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(0.3),
            Rule::NonNegative,
        ),
        (
            "timecode_slate.guide_opacity",
            "How much of the safe areas is painted",
            ValueType::Float,
            Unit::Fraction,
            DefaultSpec::Float(0.85),
            Rule::Fraction,
        ),
        (
            "timecode_slate.guide_colour",
            "Colour of the safe areas",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("#00FF00"),
            Rule::Text,
        ),
        (
            "timecode_slate.output_depth",
            "Output bit depth for burned frames, slates and safe-area guides",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("source"),
            Rule::Choice(&TIMECODE_SLATE_OUTPUT_DEPTHS),
        ),
        (
            "timecode_slate.codec",
            "Video codec for burned exports (auto, h264, prores or png)",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&TIMECODE_SLATE_CODECS),
        ),
        (
            "timecode_slate.bitrate_kbps",
            "Target video bitrate in kbps (0 = proportional auto)",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "timecode_slate.rate_control",
            "Video rate control mode for H.264 burn-in exports",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&TIMECODE_SLATE_RATE_CONTROLS),
        ),
        (
            "timecode_slate.quality",
            "H.264 CRF or CQP quality level (0..=51, default 18)",
            ValueType::Int,
            Unit::Level,
            DefaultSpec::Int(18),
            Rule::BoundedInt { min: 0, max: 51 },
        ),
        (
            "timecode_slate.gop",
            "Video keyframe interval in frames (0 = rounded frame rate)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "tga_sequence_export.source",
            "Media or still picture the Targa sequence is read from",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "tga_sequence_export.timeline",
            "Timeline edit the Targa sequence is read from",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "tga_sequence_export.output",
            "Path template or directory the Targa pictures are written to",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "tga_sequence_export.number_padding",
            "Digits the frame number is padded to",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(4),
            Rule::BoundedInt { min: 1, max: 20 },
        ),
        (
            "tga_sequence_export.start_number",
            "Number the first Targa picture carries",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::AnyInt,
        ),
        (
            "tga_sequence_export.frame_start",
            "First frame of the sequence (zero-based)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "tga_sequence_export.frame_end",
            "Last frame of the sequence, or zero for the end of the source",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "tga_sequence_export.frame_count",
            "Number of frames in the sequence, or zero for the end of the source",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "tga_sequence_export.frame_rate",
            "Frame rate the sequence is written at, as a fraction or a decimal (empty follows the source)",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "tga_sequence_export.bit_depth",
            "Truecolour pixel depth of every Targa picture",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("32"),
            Rule::Choice(&TGA_SEQUENCE_BIT_DEPTHS),
        ),
        (
            "tga_sequence_export.alpha",
            "Way exported colour relates to the alpha channel",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("keep"),
            Rule::Choice(&TGA_SEQUENCE_ALPHA_MODES),
        ),
        (
            "tga_sequence_export.source_alpha",
            "Way the source stores colour against its own alpha channel",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&TGA_SEQUENCE_SOURCE_ALPHA_MODES),
        ),
        (
            "tga_sequence_export.rle",
            "Write the pictures with run-length compression",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
        ),
        (
            "tga_sequence_export.origin",
            "Corner the first stored pixel row belongs to",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("bottom_left"),
            Rule::Choice(&TGA_SEQUENCE_ORIGINS),
        ),
        (
            "tga_sequence_export.order",
            "Direction the pixels of one stored row run in",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("left_right"),
            Rule::Choice(&TGA_SEQUENCE_ORDERS),
        ),
        (
            "tga_sequence_export.background",
            "Colour a discarded alpha channel composites over",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("#000000"),
            Rule::Text,
        ),
        (
            "tga_sequence_export.workers",
            "Worker count the export runs at (zero for the host CPU count)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "tga_sequence_export.yolo",
            "Lift software memory and worker budget caps for this export",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
        ),
    ];

static STUDIO_TYPED_27: &[(&str, &str, ValueType, Unit, DefaultSpec, Rule)] = &[
        (
            "animated_gif.frame_rate",
            "Pictures per second the animated GIF plays at",
            ValueType::Float,
            Unit::FramesPerSecond,
            DefaultSpec::Float(12.5),
            Rule::Positive,
        ),
        (
            "animated_gif.start_ms",
            "Where the export starts in the source (zero for the first picture)",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "animated_gif.end_ms",
            "Where the export stops in the source (zero for the last picture)",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "animated_gif.width",
            "Width of the animated GIF in pixels (zero keeps the source width; up to 65535)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::BoundedInt { min: 0, max: 65535 },
        ),
        (
            "animated_gif.height",
            "Height of the animated GIF in pixels (zero keeps the source height; up to 65535)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::BoundedInt { min: 0, max: 65535 },
        ),
        (
            "animated_gif.fit",
            "How the source is mapped onto the output box",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("stretch"),
            Rule::Choice(&["stretch", "fit", "fill"]),
        ),
        (
            "animated_gif.palette",
            "How the colour table is built",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("adaptive"),
            Rule::Choice(&["adaptive", "web", "grayscale", "fixed"]),
        ),
        (
            "animated_gif.palette_colors",
            "Entries the colour table carries (rounded up to a GIF table size)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(256),
            Rule::BoundedInt { min: 2, max: 256 },
        ),
        (
            "animated_gif.palette_hex",
            "Comma separated RGB colours the fixed palette carries",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "animated_gif.palette_samples",
            "Pixel sample budget for adaptive palette construction (zero derives from the active memory budget; YOLO lifts software caps)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "animated_gif.dither",
            "How the colours are dithered onto the palette",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("floyd_steinberg"),
            Rule::Choice(&["none", "bayer", "floyd_steinberg", "atkinson"]),
        ),
        (
            "animated_gif.dither_matrix",
            "Edge length of the Bayer matrix an ordered dither uses",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(8),
            Rule::BoundedInt { min: 2, max: 16 },
        ),
        (
            "animated_gif.dither_amount",
            "How much of the quantisation error the dither carries (percent)",
            ValueType::Float,
            Unit::None,
            DefaultSpec::Float(100.0),
            Rule::Percentage,
        ),
        (
            "animated_gif.loop_count",
            "Times the animated GIF loops (zero loops forever)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::BoundedInt { min: 0, max: 65535 },
        ),
        (
            "animated_gif.pixel_budget",
            "Maximum output pixels per frame (zero derives from the active memory budget; YOLO lifts software caps)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "animated_gif.workers",
            "Threads the encode runs on (zero for the automatic multicore default)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegativeU32,
        ),
        (
            "animated_gif.yolo",
            "Lift software memory and worker budget caps for this export",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
        ),
    ];

#[inline(never)]
fn studio_loop_28(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, defaults) in OPERATIONS {
        entries.push(descriptor(
            key,
            label,
            ValueType::Text,
            Unit::None,
            SettingValue::Text(defaults.into()),
            Rule::Text,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_TYPED_29: &[(&str, &str, ValueType, Unit, DefaultSpec, Rule)] = &[
        (
            "video_capture_device.device",
            "Video capture device",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "video_capture_device.width",
            "Video capture device picture width",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "video_capture_device.height",
            "Video capture device picture height",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "video_capture_device.pixel_format",
            "Video capture device pixel format",
            ValueType::Text,
            Unit::Choice,
            // The first preference the device is asked for when no picture is
            // chosen; the module reads a built-in-default value as unset.
            DefaultSpec::Text(VIDEO_CAPTURE_PIXEL_FORMATS[0]),
            Rule::Choice(&VIDEO_CAPTURE_PIXEL_FORMATS),
        ),
        (
            "video_capture_device.frame_rate",
            "Video capture device frame rate",
            ValueType::Text,
            Unit::FramesPerSecond,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "video_capture_device.input",
            "Video capture device input",
            ValueType::Int,
            Unit::None,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "video_capture_device.container",
            "Video capture device recording container",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("mp4"),
            Rule::Choice(&VIDEO_CAPTURE_CONTAINERS),
        ),
        (
            "video_capture_device.video_codec",
            "Video capture device recording codec",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("auto"),
            Rule::Choice(&VIDEO_CAPTURE_CODECS),
        ),
        (
            "video_capture_device.bitrate_kbps",
            "Video capture device recording bitrate",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int(8_000),
            Rule::Positive,
        ),
    ];

static PROCESSING_EXTENSION_ACTIONS: &[&str] = &[
    "list",
    "install",
    "remove",
    "enable",
    "disable",
    "order",
    "save",
    "process",
];

static PROCESSING_EXTENSION_PATTERNS: &[&str] = &["bars", "gradient", "checker", "ramp", "solid"];
static PROCESSING_EXTENSION_KINDS: &[&str] = &["all", "frame_source", "video_filter", "audio_filter"];
static PROCESSING_EXTENSION_PAYLOADS: &[&str] = &["all", "builtin", "library"];

static STUDIO_TYPED_30: &[(&str, &str, ValueType, Unit, DefaultSpec, Rule)] = &[
        (
            "processing_extensions.action",
            "Processing extension action",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("list"),
            Rule::Choice(&PROCESSING_EXTENSION_ACTIONS),
        ),
        (
            "processing_extensions.manifest",
            "Extension manifest to install",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.id",
            "Extension identifier (or shipped built-in id when installing without a manifest)",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.kind",
            "Extension kind filter for listing extensions",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("all"),
            Rule::Choice(&PROCESSING_EXTENSION_KINDS),
        ),
        (
            "processing_extensions.payload",
            "Extension payload filter for listing extensions",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("all"),
            Rule::Choice(&PROCESSING_EXTENSION_PAYLOADS),
        ),
        (
            "processing_extensions.ids",
            "Extension identifiers, in run order",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.parameters",
            "Runtime settings to save as JSON",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.source",
            "Picture sequence the extensions read",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.output",
            "Processed picture sequence to write",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.audio",
            "Sound the extensions process",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.audio_output",
            "Processed sound to write",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
        ),
        (
            "processing_extensions.width",
            "Generated or read picture width (zero keeps the source size)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(640),
            Rule::NonNegative,
        ),
        (
            "processing_extensions.height",
            "Generated or read picture height (zero keeps the source size)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(360),
            Rule::NonNegative,
        ),
        (
            "processing_extensions.frames",
            "Generated pictures to produce",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(16),
            Rule::NonNegative,
        ),
        (
            "processing_extensions.frame_rate",
            "Clock a generated picture sequence runs on",
            ValueType::Float,
            Unit::FramesPerSecond,
            DefaultSpec::Float(25.0),
            Rule::BoundedFloat {
                min: 1.0,
                max: 480.0,
            },
        ),
        (
            "processing_extensions.pattern",
            "Pattern the shipped frame source generates",
            ValueType::Text,
            Unit::Choice,
            DefaultSpec::Text("bars"),
            Rule::Choice(&PROCESSING_EXTENSION_PATTERNS),
        ),
        (
            "processing_extensions.intensity",
            "How far the generated pattern swings away from mid grey",
            ValueType::Float,
            Unit::Ratio,
            DefaultSpec::Float(1.0),
            Rule::Fraction,
        ),
        (
            "processing_extensions.workers",
            "Isolated worker processes (zero schedules dynamically from available resources)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int(0),
            Rule::NonNegative,
        ),
        (
            "processing_extensions.timeout_ms",
            "Budget one worker gets before the extension is bypassed",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int(30_000),
            Rule::Positive,
        ),
        (
            "processing_extensions.overwrite",
            "Replace an existing destination",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(false),
            Rule::Boolean,
        ),
    ];

#[inline(never)]
fn studio_loop_30(entries: &mut Vec<SettingDescriptor>) {
for (key, label) in VIDEO_CAPTURE_CONTROL_SETTINGS {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            Unit::None,
            SettingValue::Int(0),
            Rule::AnyInt,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_17: &[DescriptorSpec] = &[
// The crash recovery prompt: whether the unfinished-recording prompt
    // offers its decisions, which folders the scan looks in beyond the
    // journal, and where discarded recordings are reviewed.
        DescriptorSpec::new(
        "recording.recovery_prompt_enabled",
        "Offer unfinished recordings for recovery",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "recording.recovery_scan_dirs",
        "Folders the recovery scan looks in, ';' separated (empty scans the product recordings folder)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "recording.recovery_review_dir",
        "Review area discarded recordings move into (empty uses the product state folder)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_31(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, value) in &[
        (
            "studio.audio_tracks",
            "Mixer tracks (zero for automatic)",
            0,
        ),
        (
            "studio.playbook_listing",
            "Playbooks per listing (zero for all)",
            0,
        ),
        (
            "studio.event_history",
            "Retained events (zero for all)",
            256,
        ),
        (
            "studio.replay_min_seconds",
            "Minimum replay seconds (zero for none)",
            0,
        ),
        (
            "studio.replay_max_seconds",
            "Maximum replay seconds (zero for none)",
            0,
        ),
    ] {
        entries.push(descriptor(
            key,
            label,
            ValueType::Int,
            Unit::None,
            SettingValue::Int(value),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ));
    }
}

static STUDIO_SPECS_18: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "playbooks.auto_trigger",
        "Evaluate playbook triggers automatically on studio events",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "playbooks.directory",
        "Playbooks folder (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "studio.remote_enabled",
        "Local Studio WebSocket control (server.key required)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "studio.remote_port",
        "Local Studio WebSocket port",
        ValueType::Int,
        Unit::Port,
        DefaultSpec::Int(4455),
        Rule::Port,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "studio.remote_max_connections",
        "Local Studio concurrent connections (0 or YOLO = uncapped)",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(24),
        Rule::NonNegative,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "studio.remote_max_command_bytes",
        "Local Studio WebSocket max command bytes (0 or YOLO = uncapped)",
        ValueType::Int,
        Unit::Bytes,
        DefaultSpec::Int(65_536),
        Rule::NonNegative,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "output.virtual_camera_scene",
        "Virtual camera pinned scene name (when source is scene)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "hotkeys.enabled",
        "Enable platform hotkey and macro dispatch",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "hotkeys.profile_path",
        "Hotkey and macro profile file (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "hotkeys.auto_scene_rules",
        "Evaluate automatic scene rules from capture analysis",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "hotkeys.focus_policy",
        "When platform hotkeys act relative to window focus",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("always"),
        Rule::Choice(&["always", "focused", "unfocused"]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.recording_folder",
        "Radio and podcast recording folder (empty for app storage)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.duration_seconds",
        "Radio recording duration in seconds",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(3600),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.transport_timeout_ms",
        "Radio and podcast network transport timeout in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(15_000),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.scheduler_enabled",
        "Run scheduled radio and podcast recordings while open",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.station_directory_url",
        "Radio station directory URL or local file path (empty unless configured)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "radio.podcast_directory_url",
        "Podcast directory URL or local file path (empty unless configured)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "organizer.extensions",
        "Recognized media extensions (comma-separated)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("mp4,m4v,mkv,mov,webm,ts,m2ts,mts,m2t,flv,f4v,mxf,ogv,3gp,3g2,ivf,y4m,avi,wmv,asf,dv,dif,vob,ifo,bup,bik,bk2,smk,mpg,mpeg,m2v,m1v,m2p,mpv,mod,tod,trp,tp,wtv,dvr-ms,rm,rmvb,divx,xvid,nut,r3d,braw,h264,264,h265,265,hevc,av1,flac,alac,mp3,mp2,aac,m4a,m4b,wav,wave,aif,aiff,aifc,ogg,oga,opus,wma,ac3,eac3,dts,mka,caf,wv,ape,mpc,amr,pcm,sf,au,snd,pvf"),
        Rule::Text,
        BOTH_MODES,
        4,
    ),
    DescriptorSpec::new(
        "organizer.catalog_path",
        "Media organizer catalog file (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "organizer.probe_content",
        "Inspect file signatures when scanning media",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "organizer.watch_poll_seconds",
        "Watch-folder poll interval in seconds",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(5),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "organizer.watch_stability_seconds",
        "File stability window before ingest in seconds",
        ValueType::Int,
        Unit::Seconds,
        DefaultSpec::Int(15),
        Rule::Positive,
        BOTH_MODES,
        2,
    ),
];

// -----------------------------------------------------------------------
    // Studio workspace, broadcast streaming, recording, audio & video controls
    // -----------------------------------------------------------------------
    static STUDIO_CHOICES: &[(&str, &str, &str, &[&str])] = &[
        (
            "pro.layout",
            "Studio workspace dock layout",
            "broadcast",
            &["broadcast", "edit_color", "macros", "compact"],
        ),
        (
            "stream.protocol",
            "Stream transport protocol",
            "rtmps",
            &["rtmp", "rtmps", "srt", "rist", "custom"],
        ),
        (
            "stream.video_encoder",
            "Stream video encoder codec",
            "h264",
            &["auto", "h264", "hevc", "av1"],
        ),
        (
            "stream.rate_control",
            "Stream video rate control",
            "cbr",
            &["cbr", "vbr", "cqp", "crf", "abr"],
        ),
        (
            "broadcast_capture.output_format",
            "Broadcast capture output container",
            "source",
            &["source", "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "alac", "aiff"],
        ),
        (
            "output.container",
            "Recording container format",
            "mp4",
            &["hybrid_mp4", "mp4", "mkv", "webm", "mov", "ts", "flv", "fmp4"],
        ),
        (
            "output.video_encoder",
            "Video encoder codec",
            "h264",
            &[
                "auto",
                "h264",
                "h264_intra",
                "avc_intra",
                "hevc",
                "av1",
                "vp8",
                "prores",
                "prores_proxy",
                "prores_422_proxy",
                "prores_lt",
                "prores_422_lt",
                "prores_422",
                "prores_422_hq",
                "prores_hq",
                "prores_4444",
                "prores_4444_xq",
                "dnxhr_lb",
                "dnxhr_sq",
                "dnxhr_hq",
                "dnxhr_hqx",
                "dnxhr_444",
                "dnxhd",
                "ffv1",
                "vc3",
                "vc3_hd",
                "vc3_hr",
                "mjpeg",
            ],
        ),
        ("vc3.family", "VC-3 family", "vc3_hr", &["vc3_hd", "vc3_hr"]),
        ("vc3.chroma", "VC-3 chroma sampling", "422", &["420", "422", "444", "rgb"]),
        (
            "output.rate_control",
            "Video rate control",
            "vbr",
            &["cbr", "vbr", "vbr_1pass", "vbr_2pass", "cqp", "crf", "lossless", "abr"],
        ),
        (
            "output.encoder_preset",
            "Encoder speed and quality preset",
            "balanced",
            &["ultrafast", "fast", "balanced", "quality", "max_quality", "low_latency"],
        ),
        (
            "output.profile",
            "Video bitstream profile",
            "high",
            &["baseline", "main", "high", "main10", "high422", "high444"],
        ),
        (
            "output.multipass",
            "Multipass encoding mode",
            "single",
            &["single", "two_pass", "quarter_res", "full_res"],
        ),
        (
            "output.split_mode",
            "Automatic recording file split",
            "none",
            &["none", "time", "size", "manual"],
        ),
        (
            "output.audio_encoder",
            "Recording audio encoder",
            "aac",
            &["aac", "pcm", "flac", "ac3"],
        ),
        (
            "output.virtual_camera_source",
            "Virtual camera output feed",
            "program",
            &["program", "preview", "scene"],
        ),
        (
            "audio.channels",
            "Audio channel layout",
            "stereo",
            &["mono", "stereo", "surround_2_1", "surround_4_0", "surround_5_1", "surround_7_1"],
        ),
        (
            "audio.pan_law",
            "Audio balance and panning law",
            "balance",
            &["balance", "constant_power", "equal_power_balance"],
        ),
        (
            "audio.noise_suppression_method",
            "Audio noise suppression algorithm",
            "adaptive",
            &["spectral_gate", "adaptive", "wiener"],
        ),
        (
            "audio.expander_preset",
            "Audio expander mode",
            "expander",
            &["expander", "gate"],
        ),
        (
            "audio.expander_detector",
            "Audio expander level detector",
            "rms",
            &["rms", "peak"],
        ),
        (
            "audio.meter_decay_rate",
            "Audio meter decay rate",
            "fast",
            &["fast", "medium", "slow"],
        ),
        (
            "audio.meter_type",
            "Audio peak meter mode",
            "true_peak",
            &["sample_peak", "true_peak", "lufs_momentary"],
        ),
        (
            "audio.restoration_preset",
            "Live 5-stage broadcast audio restoration",
            "off",
            &["off", "voice", "broadcast", "vinyl_tape", "aggressive"],
        ),
        (
            "audio.app_capture_mode",
            "Application audio capture isolation mode",
            "include_tree",
            &["include_tree", "exclude_tree"],
        ),
        (
            "audio.track_1_source",
            "Recording audio track 1 source",
            "mix_program",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_2_source",
            "Recording audio track 2 source",
            "desktop_loopback",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_3_source",
            "Recording audio track 3 source",
            "microphone",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_4_source",
            "Recording audio track 4 source",
            "application",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_5_source",
            "Recording audio track 5 source",
            "disabled",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_6_source",
            "Recording audio track 6 source",
            "disabled",
            &["disabled", "mix_program", "desktop_loopback", "microphone", "application", "input_device"],
        ),
        (
            "audio.track_2_app_mode",
            "Track 2 application audio capture isolation mode",
            "inherit",
            &["inherit", "include_tree", "exclude_tree"],
        ),
        (
            "audio.track_3_app_mode",
            "Track 3 application audio capture isolation mode",
            "inherit",
            &["inherit", "include_tree", "exclude_tree"],
        ),
        (
            "audio.track_4_app_mode",
            "Track 4 application audio capture isolation mode",
            "inherit",
            &["inherit", "include_tree", "exclude_tree"],
        ),
        (
            "audio.track_5_app_mode",
            "Track 5 application audio capture isolation mode",
            "inherit",
            &["inherit", "include_tree", "exclude_tree"],
        ),
        (
            "audio.track_6_app_mode",
            "Track 6 application audio capture isolation mode",
            "inherit",
            &["inherit", "include_tree", "exclude_tree"],
        ),
        (
            "video.filter_preset",
            "Live 16-bit broadcast video filter grade",
            "none",
            &["none", "cinema_warm", "broadcast_crisp", "noir", "hdr_punch", "vintage_film"],
        ),
        (
            "video.scaling_mode",
            "Output resolution scaling mode",
            "stretch",
            &["source", "fit", "fill", "stretch", "upscale"],
        ),
        (
            "video.downscale_filter",
            "Canvas downscale filter",
            "lanczos",
            &["bilinear", "area", "bicubic", "lanczos"],
        ),
        (
            "video.fps_mode",
            "Frame rate mode",
            "common",
            &["common", "integer", "fractional"],
        ),
        (
            "video.color_format",
            "Video pixel color format",
            "nv12",
            &["nv12", "i420", "i444", "p010", "p216", "rgba", "bgra"],
        ),
        (
            "video.color_space",
            "Video color space",
            "rec709",
            &["rec601", "rec709", "rec2020_pq", "rec2020_hlg", "srgb"],
        ),
        (
            "video.color_range",
            "Video luma range",
            "limited",
            &["limited", "full"],
        ),
        (
            "video.transition_kind",
            "Default scene transition",
            "fade",
            &["cut", "fade", "fade_to_color", "swipe", "slide", "luma_wipe", "stinger"],
        ),
        (
            "video.transition_direction", "Swipe, slide and gradient direction", "right",
            &["right", "left", "down", "up"],
        ),
        (
            "video.transition_matte", "Stinger alpha source", "embedded",
            &["embedded", "side_by_side", "top_bottom"],
        ),
        (
            "video.transition_audio", "Stinger scene audio", "crossfade",
            &["none", "fade_out_in", "crossfade"],
        ),
        (
            "video.transition_audio_shape", "Audio fade curve", "linear",
            &["linear", "equal_power", "smooth"],
        ),
        (
            "hotkeys.focus_behavior",
            "Hotkey focus policy",
            "never_disable",
            &["never_disable", "disable_when_not_focused", "disable_when_focused"],
        ),
        // -------------------------------------------------------------------
        // NLE interchange, timecode, color & proxy compatibility controls
        // -------------------------------------------------------------------
        (
            "nle.frame_timing",
            "Edit timeline frame timing",
            "cfr",
            &["cfr", "vfr"],
        ),
        (
            "nle.timecode_source",
            "Timecode generator mode",
            "record_run",
            &["free_run", "record_run", "sdi_vitc", "zero_start"],
        ),
        (
            "nle.field_order",
            "Field dominance order",
            "progressive",
            &["progressive", "tff", "bff"],
        ),
        (
            "nle.pixel_aspect_ratio",
            "Pixel aspect ratio",
            "square_1_1",
            &[
                "square_1_1",
                "dv_ntsc_4_3",
                "dv_ntsc_16_9",
                "dv_pal_4_3",
                "dv_pal_16_9",
                "anamorphic_2_1",
            ],
        ),
        (
            "nle.color_primaries",
            "Interchange color primaries",
            "bt709",
            &["bt709", "bt2020", "bt601_ntsc", "bt601_pal", "dci_p3"],
        ),
        (
            "nle.transfer_function",
            "Interchange transfer curve",
            "bt709",
            &["bt709", "pq_st2084", "hlg", "srgb", "linear"],
        ),
        (
            "nle.matrix_coefficients",
            "Interchange color matrix",
            "bt709",
            &["bt709", "bt2020_ncl", "bt601"],
        ),
        (
            "nle.proxy_codec",
            "Proxy media codec",
            "h264_intra",
            &["h264_intra", "hevc_intra"],
        ),
        (
            "nle.proxy_resolution",
            "Proxy media resolution",
            "half",
            &["half", "quarter", "720p", "1080p"],
        ),
        (
            "nle.interchange_format",
            "Timeline interchange export",
            "edl_cmx3600",
            &["none", "edl_cmx3600", "fcpxml", "aaf", "all"],
        ),
        (
            "nle.chapter_source",
            "Chapter marker source",
            "all",
            &["disc_chapters", "scene_cuts", "manual_markers", "all"],
        ),
        (
            "nle.audio_codec",
            "Edit-ready audio codec",
            "pcm_s24le",
            &["pcm_s24le", "pcm_s16le", "aac", "flac"],
        ),
        (
            "nle.audio_track_layout",
            "Edit-ready audio track routing",
            "split_stems",
            &["single_mix", "split_stems", "six_track_iso", "all_discrete"],
        ),
        (
            "nle.delivery_preset",
            "Delivery mastering preset",
            "edit_master",
            &[
                "edit_master",
                "broadcast_hd",
                "broadcast_uhd_hdr",
                "streaming_archive",
                "living_room_1080p",
                "living_room_4k",
                "mobile_compact",
            ],
        ),
        // -------------------------------------------------------------------
        // Optical disc, multi-language, VHS/TBC & restoration controls
        // -------------------------------------------------------------------
        (
            "disc.subtitle_mode",
            "Subtitle delivery mode",
            "embedded",
            &["embedded", "burn_in", "sidecar_srt", "all"],
        ),
        (
            "disc.dvd_menu_navigation",
            "DVD title selection policy",
            "auto_play",
            &["auto_play", "manual_menu", "extract_all_titles"],
        ),
        (
            "disc.bdmv_playlist_strategy",
            "Blu-ray playlist selection",
            "longest_feature",
            &["longest_feature", "all_episodes", "manual"],
        ),
        (
            "disc.output_container",
            "Disc output container (Auto uses MKV for Blu-ray PGS/HDR/TrueHD)",
            "auto",
            &["auto", "mp4", "mkv"],
        ),
        (
            "disc.duplicate_policy",
            "Existing movie duplicate handling (Ask, Auto side-by-side on upgrade/mismatch, Auto-replace inferior, Always side-by-side)",
            "ask",
            &["ask", "auto_side_by_side", "auto_replace", "always_side_by_side"],
        ),
        (
            "disc.spoken_language_mismatch_policy",
            "What to do when a track's spoken language disagrees with its container tag (Preserve all keeps every track, Prefer detected leads with the track that speaks the wanted language, Keep tagged trusts the container)",
            "preserve_all",
            &["preserve_all", "prefer_detected", "keep_tagged"],
        ),
        (
            "disc.spoken_language_resource_mode",
            "Resource scheduling mode for spoken-language identification (auto, standard, performance, yolo)",
            "auto",
            &["auto", "standard", "performance", "yolo"],
        ),
        (
            "disc.bonus_extras_policy",
            "Bonus extras handling (Auto-save, Review before saving, Skip extras)",
            "review",
            &["auto", "review", "skip"],
        ),
        (
            "vhs.tbc_line_lock",
            "Time base corrector line lock",
            "standard",
            &["off", "standard", "aggressive"],
        ),
        (
            "vhs.deinterlace_mode",
            "Field deinterlacer mode",
            "auto",
            &["auto", "bob", "yadif", "ivtc", "off"],
        ),
        (
            "vhs.restore_preset",
            "Media restoration profile",
            "none",
            &[
                "none",
                "clean_dvd",
                "noisy_dvd",
                "vhs_home",
                "vhs_ep_lp",
                "film_grain",
                "animation",
            ],
        ),
        ("subtitle_search.identity", "Subtitle file identity", "prefer", &["prefer", "require", "off"]),
        ("subtitle_search.delivery", "Subtitle destination", "sidecar", &["sidecar", "embed"]),
        ("subtitle_search.resource_mode", "Subtitle resource mode", "auto", &["auto", "standard", "performance", "yolo"]),
        (
            "captions.format",
            "Caption output format",
            "srt",
            &["srt", "vtt", "ass", "ttml", "scc", "mcc"],
        ),
        (
            "captions.overlap_policy",
            "Overlapping cue policy",
            "report",
            &["report", "trim", "merge", "drop"],
        ),
        (
            "captions.cea_channel",
            "CEA caption channel or service to decode",
            "cc1",
            &["cc1", "cc2", "cc3", "cc4", "708"],
        ),
        (
            "audio.eq_band_1_type",
            "Parametric EQ band 1 filter type",
            "high_pass",
            &["off", "high_pass", "low_shelf", "peaking", "high_shelf", "low_pass"],
        ),
        (
            "audio.eq_band_2_type",
            "Parametric EQ band 2 filter type",
            "peaking",
            &["off", "high_pass", "low_shelf", "peaking", "high_shelf", "low_pass"],
        ),
        (
            "audio.eq_band_3_type",
            "Parametric EQ band 3 filter type",
            "peaking",
            &["off", "high_pass", "low_shelf", "peaking", "high_shelf", "low_pass"],
        ),
        (
            "audio.eq_band_4_type",
            "Parametric EQ band 4 filter type",
            "high_shelf",
            &["off", "high_pass", "low_shelf", "peaking", "high_shelf", "low_pass"],
        ),
        (
            "stream.whip_audio_mode",
            "WHIP audio negotiation policy (Auto negotiates multistream with RFC 7587 stereo fallback)",
            "auto",
            &["auto", "rfc7587_stereo", "multiopus"],
        ),
        (
            "stream.failover_failback",
            "Simulcast failover return policy after backup promotion",
            "auto",
            &["auto", "manual"],
        ),
    ];

static STUDIO_BOOLS: &[(&str, &str, bool)] = &[
        ("video.transition_invert", "Reverse luma wipe", false),
        ("studio.studio_mode", "Dual Preview and Program studio mode", false),
        ("studio.confirm_stream_start", "Confirm before starting stream", false),
        ("studio.confirm_record_stop", "Confirm before stopping recording", false),
        ("studio.auto_record_when_streaming", "Record automatically when streaming", false),
        ("studio.keep_recording_when_stream_stops", "Keep recording when stream stops", true),
        ("studio.snapping_enabled", "Snap sources to canvas guides", true),
        ("recording.pause_enabled", "Allow pausing and resuming a recording", true),
        ("render_delay.enabled", "Hold studio sources back to line them up", false),
        ("source_scroll.enabled", "Scroll studio source pictures over time", false),
        ("source_scroll.paused", "Hold the scrolling sources where they stand", false),
        ("stream.auto_reconnect", "Reconnect automatically on drop", true),
        ("stream.dynamic_bitrate", "Adaptive congestion bitrate", false),
        ("stream.low_latency_network", "Low-latency network pacing", true),
        ("stream.vod_track_enabled", "Separate archive audio track", false),
        ("broadcast_capture.auto_split", "Automatically split recorded radio streams into individual tracks", true),
        ("broadcast_capture.write_tags", "Write playback tags on recorded radio tracks and podcast episodes", true),
        ("broadcast_capture.track_sheet", "Write track-sheet metadata alongside split radio captures", true),
        ("broadcast_capture.deduplicate", "Deduplicate wish-list matches and podcast downloads", true),
        ("stream.scheduler_enabled", "Background stream recording scheduler", true),
        ("stream.podcast_auto_sync", "Auto-download subscribed podcast episodes", true),
        ("stream.wishlist_auto_match", "Auto-fulfill radio and podcast capture wishlist", true),
        ("output.auto_remux_mp4", "Remux finished recordings to MP4", false),
        ("output.psycho_visual_tuning", "Psychovisual encoder tuning", true),
        ("output.replay_buffer_enabled", "Enable live replay buffer", true),
        ("output.tray_replay_enabled", "Show system tray replay icon", true),
        ("output.virtual_camera_enabled", "Enable virtual camera feed", false),
        ("audio.noise_suppression_enabled", "Audio noise suppression filter", false),
        ("audio.noise_gate_enabled", "Audio noise gate filter", false),
        ("audio.expander_enabled", "Audio downward expander filter", false),
        ("audio.compressor_enabled", "Audio downward compressor", false),
        ("audio.limiter_enabled", "Master true-peak limiter", true),
        ("audio.eq_enabled", "Parametric channel equalizer", false),
        ("audio.mono_downmix", "Stereo and multichannel to mono downmix", false),
        ("audio.app_capture_enabled", "Isolate audio from a specific application process", false),
        ("audio.auto_sync_enabled", "Waveform auto-sync against reference file", false),
        ("capture.auto_grab", "Find the playing window or game", false),
        ("capture.auto_crop", "Remove black bars on every edge", false),
        ("capture.auto_upscale", "Improve picture size without shrinking it", false),
        ("capture.auto_start", "Wait for playback, speech or gameplay", false),
        ("capture.auto_levels", "Balance microphone and desktop sound", false),
        ("capture.auto_calculate", "Calculate recording quality from picture size and speed", false),
        ("capture.auto_skip_ads", "Automatically pause recording during detected commercials", false),
        ("capture.clean_copy", "Save a separate copy without detected ads when recording stops", false),
        ("capture.auto_chapter_markers", "Automatically log chapter markers on scene/content shifts", true),
        ("capture.auto_split_tracks", "Automatically segment and tag captured audio tracks", false),
        ("capture_performance.enabled", "Watch capture and recording performance and raise load warnings", true),
        ("capture_performance.record_summary", "Write a local diagnostic summary next to each recording", false),
        ("nle.timecode_drop_frame", "Drop-frame timecode counting", false),
        ("nle.hdr_metadata_passthrough", "Preserve HDR mastering metadata", true),
        ("nle.write_nclx_colr_atom", "Write NCLX color and aspect atoms", true),
        ("nle.write_clean_aperture", "Write clean aperture atom", true),
        ("nle.proxy_enabled", "Generate edit-ready proxy media", false),
        ("nle.proxy_timecode_overlay", "Burn timecode overlay on proxies", false),
        ("nle.gop_aligned_render", "GOP-aligned pass-through render", true),
        ("nle.chapter_markers", "Embed chapter markers and text track", true),
        (
            "recording.chapter_markers_enabled",
            "Drop chapter markers while recording",
            true,
        ),
        (
            "recording.embed_chapters_on_stop",
            "Write the dropped markers into the recording as chapters",
            true,
        ),
        ("disc.prefer_widescreen", "Prefer widescreen DVD aspect", true),
        ("disc.multi_language_audio", "Save multiple audio language tracks", true),
        (
            "disc.spoken_language_check",
            "Read the spoken language of audio tracks before choosing one",
            true,
        ),
        ("disc.keep_subtitles", "Preserve disc subtitle tracks", true),
        ("subtitle_search.online", "Allow online subtitle lookup", false),
        (
            "disc.auto_damage_recovery",
            "Automatically repair damaged DVDs (extra time; marks unrecoverable gaps)",
            true,
        ),
        ("vhs.tbc_enabled", "Analog tape time base corrector", false),
        ("vhs.dropout_concealment", "Analog tape dropout concealment", true),
        ("vc3.alpha", "Carry a VC-3 alpha channel", false),
        ("vc3.lossless_alpha", "Encode the VC-3 alpha channel with lossless RLE (LLA=1)", false),
        ("vc3.interlaced", "Code the VC-3 picture as interlaced", false),
        ("vc3.rate_control", "Run the VC-3 closed-loop bit rate search", true),
        ("radio.wishlist_only", "Capture only songs matching the radio wishlist", false),
        ("jpeg2000.signed_components", "Encode JPEG 2000 components as signed samples", false),
        ("jpeg2000.yolo", "Lift software thread and memory throttling for JPEG 2000 encoding", false),
    ];

static STUDIO_INTS: &[(&str, &str, i64, Unit, Rule)] = &[
        ("studio.snap_distance_px", "Source snap distance", 10, Unit::Pixels, Rule::NonNegative),
        ("stream.reconnect_delay_sec", "Stream reconnect delay", 2, Unit::Seconds, Rule::Positive),
        ("stream.reconnect_max_retries", "Stream reconnect attempts", 20, Unit::Count, Rule::NonNegative),
        ("stream.failover_promote_after_failures", "Consecutive primary refusals before promoting backup", 1, Unit::Count, Rule::Positive),
        ("stream.failover_hold_ms", "Hold time on backup before automatic failback", 5000, Unit::Milliseconds, Rule::NonNegative),
        ("stream.fanout_max_frames", "Maximum frames per streaming fan-out request (zero uncapped)", 0, Unit::Count, Rule::NonNegative),
        ("stream.video_bitrate_kbps", "Stream video bitrate", 6000, Unit::KilobitsPerSecond, Rule::Positive),
        ("stream.video_max_bitrate_kbps", "Stream peak video bitrate (zero auto)", 0, Unit::KilobitsPerSecond, Rule::NonNegative),
        ("stream.audio_bitrate_kbps", "Stream audio bitrate", 160, Unit::KilobitsPerSecond, Rule::Positive),
        ("stream.keyframe_interval_sec", "Stream keyframe interval (zero auto)", 2, Unit::Seconds, Rule::NonNegative),
        ("stream.audio_track", "Primary stream audio track", 1, Unit::Count, Rule::Positive),
        ("stream.vod_track_index", "Archive audio track index", 2, Unit::Count, Rule::Positive),
        ("stream.max_fanout_frames", "Maximum fan-out frames per request (zero uncapped)", 10_000, Unit::Count, Rule::NonNegativeU32),
        ("stream.max_buffer_frames", "Maximum virtual camera ring buffer frames (zero uncapped)", 1_024, Unit::Count, Rule::NonNegativeU32),
        ("broadcast_capture.duration_seconds", "Default timed radio recording duration", 60, Unit::Seconds, Rule::Positive),
        ("broadcast_capture.max_episodes", "Default maximum podcast episodes per sync", 10, Unit::Count, Rule::Positive),
        ("broadcast_capture.poll_interval_ms", "Unattended schedule runner poll interval", 1000, Unit::Milliseconds, Rule::Positive),
        ("stream.scheduler_poll_secs", "Stream scheduler poll interval", 15, Unit::Seconds, Rule::Positive),
        ("stream_health.ring_capacity", "Telemetry samples kept per destination (zero keeps every sample)", 240, Unit::Count, Rule::NonNegative),
        ("stream_health.decision_capacity", "Decision history entries kept per destination (zero keeps every decision)", 240, Unit::Count, Rule::NonNegative),
        ("stream_health.rungs_per_step", "Bitrate ladder rungs moved in one step", 1, Unit::Count, Rule::Positive),
        ("stream_health.stable_samples_before_step_up", "Clean samples before the ladder steps up", 5, Unit::Count, Rule::NonNegative),
        ("stream_health.dropped_frames_step_down", "Dropped frames that step the ladder down", 30, Unit::Count, Rule::NonNegative),
        ("stream_health.dropped_frames_step_up", "Dropped frames that hold the ladder up", 5, Unit::Count, Rule::NonNegative),
        ("capture_performance.dropped_frames_warn", "Dropped frames per window that raise a capture performance warning", 30, Unit::Count, Rule::NonNegative),
        ("capture_performance.dropped_frames_critical", "Dropped frames per window that raise a critical warning", 150, Unit::Count, Rule::NonNegative),
        ("capture_performance.audio_underruns_warn", "Audio underruns per window that raise a capture performance warning", 5, Unit::Count, Rule::NonNegative),
        ("capture_performance.audio_underruns_critical", "Audio underruns per window that raise a critical warning", 25, Unit::Count, Rule::NonNegative),
        ("capture_performance.window_frames", "Frames per capture performance evaluation window", 30, Unit::Count, Rule::Positive),
        ("capture_performance.ring_capacity", "Capture performance samples kept (zero keeps every sample)", 240, Unit::Count, Rule::NonNegative),
        ("capture_performance.persist_every_frames", "Frames between persisted capture performance snapshots", 15, Unit::Count, Rule::Positive),
        ("capture_performance.sample_every_frames", "Frames between system load measurements", 1, Unit::Count, Rule::Positive),
        ("output.video_bitrate_kbps", "Output video bitrate", 8000, Unit::KilobitsPerSecond, Rule::Positive),
        ("output.video_max_bitrate_kbps", "Output peak video bitrate (zero auto)", 0, Unit::KilobitsPerSecond, Rule::NonNegative),
        ("output.buffer_size_kbps", "Rate-control VBV buffer (zero auto)", 0, Unit::KilobitsPerSecond, Rule::NonNegative),
        ("output.qp_crf", "Constant quality QP / CRF level", 18, Unit::Level, Rule::NonNegative),
        ("output.keyframe_interval_sec", "Keyframe interval (zero auto)", 2, Unit::Seconds, Rule::NonNegative),
        // Bounded by the unsigned 8-bit encoder field (`u8::MIN..=u8::MAX`, 0..=255)
        // in `ContainerEncodeOptions::bframes` and `H264Config::b_frames`; no video
        // codec standard in this set defines a separate B-frame count limit.
        ("output.bframes", "Consecutive B-frames", 2, Unit::Count, Rule::BoundedInt { min: 0, max: u8::MAX as i64 }),
        ("output.lookahead_frames", "Encoder lookahead frames", 4, Unit::Count, Rule::NonNegative),
        ("output.split_minutes", "Split recording interval", 0, Unit::Minutes, Rule::NonNegative),
        ("output.split_megabytes", "Split recording file size", 0, Unit::Megabytes, Rule::NonNegative),
        ("output.fragment_frames", "Capture fragment flush interval", CAPTURE_FRAGMENT_FRAMES, Unit::Count, Rule::Positive),
        ("output.fragment_bytes", "Capture fragment flush size", CAPTURE_FRAGMENT_BYTES, Unit::Bytes, Rule::Positive),
        ("output.audio_bitrate_kbps", "Recording audio bitrate", 320, Unit::KilobitsPerSecond, Rule::Positive),
        ("audio.sample_rate_hz", "Audio sample rate", 48000, Unit::Hertz, Rule::Positive),
        ("audio.bit_depth", "Audio sample bit depth", 24, Unit::Count, Rule::Positive),
        ("audio.sync_offset_ms", "Audio sync offset", 0, Unit::Milliseconds, Rule::AnyInt),
        ("audio.app_capture_pid", "Application audio capture target process ID (zero uses window)", 0, Unit::Count, Rule::NonNegative),
        ("audio.track_2_app_pid", "Track 2 application audio target process ID (zero inherits global)", 0, Unit::Count, Rule::NonNegative),
        ("audio.track_3_app_pid", "Track 3 application audio target process ID (zero inherits global)", 0, Unit::Count, Rule::NonNegative),
        ("audio.track_4_app_pid", "Track 4 application audio target process ID (zero inherits global)", 0, Unit::Count, Rule::NonNegative),
        ("audio.track_5_app_pid", "Track 5 application audio target process ID (zero inherits global)", 0, Unit::Count, Rule::NonNegative),
        ("audio.track_6_app_pid", "Track 6 application audio target process ID (zero inherits global)", 0, Unit::Count, Rule::NonNegative),
        ("audio.compressor_sidechain_track", "Compressor sidechain ducking track (zero off)", 0, Unit::Count, Rule::NonNegative),
        ("video.canvas_width", "Base canvas width", 1920, Unit::Pixels, Rule::PictureSize),
        ("video.canvas_height", "Base canvas height", 1080, Unit::Pixels, Rule::PictureSize),
        ("video.output_width", "Output scaled width", 1920, Unit::Pixels, Rule::PictureSize),
        ("video.output_height", "Output scaled height", 1080, Unit::Pixels, Rule::PictureSize),
        ("video.fps_num", "Frame rate numerator", 30, Unit::FramesPerSecond, Rule::Positive),
        ("video.fps_den", "Frame rate denominator", 1, Unit::Count, Rule::Positive),
        ("video.sdr_white_nits", "SDR reference white level", 300, Unit::Nits, Rule::Positive),
        ("video.hdr_nominal_peak_nits", "HDR nominal peak luminance", 1000, Unit::Nits, Rule::Positive),
        ("video.transition_duration_ms", "Scene transition duration in ms (reset for automatic)", 300, Unit::Milliseconds, Rule::NonNegative),
        ("video.transition_softness_px", "Edge softness in pixels (−1 automatic)", -1, Unit::Pixels, Rule::BoundedInt { min: -1, max: (u32::MAX) as i64 }),
        ("video.transition_point_ms", "Stinger cut point in ms (−1 midpoint)", -1, Unit::Milliseconds, Rule::BoundedInt { min: -1, max: i64::MAX }),
        ("video.transition_media_fade_in_ms", "Overlay fade in (ms)", 0, Unit::Milliseconds, Rule::NonNegative),
        ("video.transition_media_fade_out_ms", "Overlay fade out (ms)", 0, Unit::Milliseconds, Rule::NonNegative),
        ("video.transition_audio_fade_out_ms", "Sound fade out in ms (−1 to cut)", -1, Unit::Milliseconds, Rule::BoundedInt { min: -1, max: i64::MAX }),
        ("video.transition_audio_fade_in_ms", "Sound fade in in ms (−1 to end)", -1, Unit::Milliseconds, Rule::BoundedInt { min: -1, max: i64::MAX }),
        ("disc.optical_read_retries", "Optical sector read retries", 4, Unit::Count, Rule::NonNegative),
        ("disc.drive_speed_limit", "Optical drive speed limit (zero auto)", 0, Unit::Count, Rule::NonNegative),
        ("vhs.chroma_shift_x", "Analog chroma horizontal shift", 0, Unit::Pixels, Rule::AnyInt),
        ("vhs.chroma_shift_y", "Analog chroma vertical shift", 0, Unit::Pixels, Rule::AnyInt),
        ("compute.parallel_encodes", "Parallel encode workers (zero auto)", 0, Unit::Count, Rule::NonNegative),
        ("compute.io_chunk_bytes", "Conversion I/O chunk size in bytes (zero auto)", 0, Unit::Bytes, Rule::NonNegative),
        ("compute.threads", "Software encoder threads (zero auto)", 0, Unit::Count, Rule::NonNegative),
        ("compute.memory_budget_mb", "Working memory budget (zero auto)", 0, Unit::Megabytes, Rule::NonNegative),
        ("captions.timing_offset_ms", "Caption timing shift", 0, Unit::Milliseconds, Rule::AnyInt),
        ("subtitle_search.workers", "Subtitle workers (zero uses all cores)", 0, Unit::Count, Rule::NonNegative),
        ("subtitle_search.timeout_ms", "Subtitle service timeout", crate::subtitle_search::DEFAULT_TIMEOUT_MS as i64, Unit::Milliseconds, Rule::Positive),
        ("subtitle_search.max_bytes", "Subtitle response size (zero follows memory policy)", 0, Unit::Bytes, Rule::NonNegative),
        ("render_delay.delay_ms", "Render delay in milliseconds", 0, Unit::Milliseconds, Rule::NonNegative),
        ("render_delay.delay_frames", "Render delay in frames", 0, Unit::Count, Rule::NonNegative),
        ("render_delay.frame_rate_num", "Render delay frame rate numerator", 30, Unit::FramesPerSecond, Rule::Positive),
        ("render_delay.frame_rate_den", "Render delay frame rate denominator", 1, Unit::Count, Rule::Positive),
        ("captions.max_chars_per_line", "Characters per caption line", 42, Unit::Count, Rule::Positive),
        ("captions.max_lines", "Caption lines per cue", 2, Unit::Count, Rule::Positive),
        // 8..=16-bit I/O range per SMPTE ST 2019-1:2026 / Avid DNx FAQ.
        ("vc3.bit_depth", "VC-3 sample depth in bits (8 through 16 per ST 2019-1:2026 / Avid DNx FAQ)", 10, Unit::Count, Rule::BoundedInt { min: 8, max: 16 }),
        ("vc3.alpha_bit_depth", "VC-3 independent alpha depth in bits (0 = match bit_depth, or 8 through 16 per ST 2019-1:2026 / Avid DNx FAQ)", 0, Unit::Count, Rule::NonNegative),
        ("vc3.bitrate_mbps", "VC-3 target bit rate", 185, Unit::MegabitsPerSecond, Rule::Positive),
        ("vc3.width", "VC-3 coded width, zero for the recorded picture", 0, Unit::Pixels, Rule::NonNegative),
        ("vc3.height", "VC-3 coded height, zero for the recorded picture", 0, Unit::Pixels, Rule::NonNegative),
        ("vc3.frame_rate", "VC-3 frame rate numerator", 25, Unit::FramesPerSecond, Rule::Positive),
        ("vc3.frame_rate_denominator", "VC-3 frame rate denominator", 1, Unit::Count, Rule::Positive),
        ("vc3.quantisation_scale", "VC-3 quantisation scale, zero to derive one", 0, Unit::Count, Rule::NonNegative),
        ("vc3.intra_quantisation_bias", "VC-3 intra quantisation bias", 0, Unit::Level, Rule::AnyInt),
        ("vc3.slice_count", "VC-3 parallel row-band slices, zero for automatic mode-based parallelism", 0, Unit::Count, Rule::NonNegative),
        ("vc3.workers", "VC-3 parallel worker threads, zero for automatic mode-based scaling", 0, Unit::Count, Rule::NonNegative),
        ("vc3.max_slice_bytes", "VC-3 optional maximum slice payload in bytes, zero for unbounded", 0, Unit::Bytes, Rule::NonNegative),
        ("web_page.width", "Web page source width", 1280, Unit::Pixels, Rule::Positive),
        ("web_page.height", "Web page source height", 720, Unit::Pixels, Rule::Positive),
        ("web_page.fps", "Web page source frame rate", 30, Unit::FramesPerSecond, Rule::Positive),
        ("web_page.refresh_ms", "Web page source refresh interval", 0, Unit::Milliseconds, Rule::NonNegative),
        ("web_page.max_http_bytes", "Web page HTTP response byte limit (zero follows resource mode)", 0, Unit::Bytes, Rule::NonNegative),
        ("web_page.fetch_timeout_ms", "Web page network fetch timeout (zero follows resource mode)", 0, Unit::Milliseconds, Rule::NonNegative),
        ("web_page.max_input_bytes", "Web page local and inline input byte limit (zero follows resource mode)", 0, Unit::Bytes, Rule::NonNegative),
        ("web_page.max_refreshes", "Web page maximum render refreshes per call (zero follows resource mode)", 0, Unit::Count, Rule::NonNegative),
        ("web_page.max_workers", "Web page shared scheduler worker limit (zero follows resource mode)", 0, Unit::Count, Rule::NonNegative),
        ("web_page.max_js_ops", "Web page JavaScript operation limit (zero follows resource mode)", 0, Unit::Count, Rule::NonNegative),
        ("web_page.js_timeout_ms", "Web page JavaScript execution timeout (zero follows resource mode)", 0, Unit::Milliseconds, Rule::NonNegative),
        ("web_page.js_time_advance_ms", "Web page JavaScript deterministic virtual clock advance for timers", 0, Unit::Milliseconds, Rule::NonNegative),
        ("web_page.max_js_string_bytes", "Web page JavaScript generated string byte limit (zero follows resource mode)", 0, Unit::Bytes, Rule::NonNegative),
        ("web_page.max_js_iterable_items", "Web page JavaScript array-like iterable item limit (zero follows resource mode)", 0, Unit::Count, Rule::NonNegative),
        ("jpeg2000.decomposition_levels", "JPEG 2000 wavelet decomposition levels", 5, Unit::Count, Rule::NonNegative),
        ("jpeg2000.codeblock_width", "JPEG 2000 code-block width in samples", 64, Unit::Pixels, Rule::Positive),
        ("jpeg2000.codeblock_height", "JPEG 2000 code-block height in samples", 64, Unit::Pixels, Rule::Positive),
        ("jpeg2000.tile_width", "JPEG 2000 tile width in pixels (zero single tile)", 0, Unit::Pixels, Rule::NonNegative),
        ("jpeg2000.tile_height", "JPEG 2000 tile height in pixels (zero single tile)", 0, Unit::Pixels, Rule::NonNegative),
        ("jpeg2000.quality_layers", "JPEG 2000 quality layers", 1, Unit::Count, Rule::Positive),
        ("jpeg2000.guard_bits", "JPEG 2000 quantization guard bits", 2, Unit::Count, Rule::NonNegative),
        ("jpeg2000.workers", "JPEG 2000 parallel worker threads (zero auto)", 0, Unit::Count, Rule::NonNegative),
        ("jpeg2000.fps_num", "Motion JPEG 2000 frame rate numerator", 24, Unit::FramesPerSecond, Rule::Positive),
        ("jpeg2000.fps_den", "Motion JPEG 2000 frame rate denominator", 1, Unit::Count, Rule::Positive),
        ("jpeg2000.bit_depth", "JPEG 2000 target bit depth (zero preserves source precision)", 0, Unit::Count, Rule::NonNegative),
        ("disc.spoken_language_workers", "Parallel CPU worker count for spoken-language identification (zero auto)", 0, Unit::Count, Rule::NonNegative),
    ];

static STUDIO_FLOATS_PRE: &[(&str, &str, f64, Unit, Rule)] = &[
        ("source_scroll.speed_x", "Default scroll speed across the picture horizontally", 0.0, Unit::PixelsPerSecond, Rule::AnyFloat),
        ("source_scroll.speed_y", "Default scroll speed across the picture vertically", 0.0, Unit::PixelsPerSecond, Rule::AnyFloat),
        ("audio.noise_suppression_level_db", "Noise suppression level", -30.0, Unit::Decibels, Rule::SoundLevel),
        ("audio.balance", "Master left/right audio balance (-1.0 left to +1.0 right)", 0.0, Unit::None, Rule::SignedUnit),
        ("audio.transition_smoothing_ms", "Live mixer parameter transition smoothing time", 10.0, Unit::Milliseconds, Rule::NonNegative),
        ("audio.noise_gate_close_db", "Noise gate close threshold", -45.0, Unit::Decibels, Rule::SoundLevel),
        ("audio.noise_gate_open_db", "Noise gate open threshold", -32.0, Unit::Decibels, Rule::SoundLevel),
        ("audio.noise_gate_attack_ms", "Noise gate attack time", 25.0, Unit::Milliseconds, Rule::LimiterAttackMs),
        ("audio.noise_gate_hold_ms", "Noise gate hold time", 200.0, Unit::Milliseconds, Rule::HoldTimeMs),
        ("audio.noise_gate_release_ms", "Noise gate release time", 150.0, Unit::Milliseconds, Rule::LimiterReleaseMs),
        ("audio.expander_threshold_db", "Expander threshold", -40.0, Unit::Decibels, Rule::SoundLevel),
        ("audio.expander_ratio", "Expander ratio", 2.0, Unit::Ratio, Rule::Positive),
        ("audio.expander_attack_ms", "Expander attack time", 10.0, Unit::Milliseconds, Rule::LimiterAttackMs),
        ("audio.expander_release_ms", "Expander release time", 50.0, Unit::Milliseconds, Rule::LimiterReleaseMs),
        ("audio.expander_output_gain_db", "Expander output gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.compressor_threshold_db", "Compressor threshold", -18.0, Unit::Decibels, Rule::SoundLevel),
        ("audio.compressor_ratio", "Compressor ratio", 4.0, Unit::Ratio, Rule::Positive),
        ("audio.compressor_attack_ms", "Compressor attack time", 6.0, Unit::Milliseconds, Rule::LimiterAttackMs),
        ("audio.compressor_release_ms", "Compressor release time", 60.0, Unit::Milliseconds, Rule::LimiterReleaseMs),
        ("audio.compressor_output_gain_db", "Compressor output gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.eq_band_1_freq_hz", "Parametric EQ band 1 frequency", 80.0, Unit::Hertz, Rule::Positive),
        ("audio.eq_band_1_gain_db", "Parametric EQ band 1 gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.eq_band_1_q", "Parametric EQ band 1 Q factor", 0.707, Unit::Ratio, Rule::Positive),
        ("audio.eq_band_2_freq_hz", "Parametric EQ band 2 frequency", 250.0, Unit::Hertz, Rule::Positive),
        ("audio.eq_band_2_gain_db", "Parametric EQ band 2 gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.eq_band_2_q", "Parametric EQ band 2 Q factor", 1.0, Unit::Ratio, Rule::Positive),
        ("audio.eq_band_3_freq_hz", "Parametric EQ band 3 frequency", 3000.0, Unit::Hertz, Rule::Positive),
        ("audio.eq_band_3_gain_db", "Parametric EQ band 3 gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.eq_band_3_q", "Parametric EQ band 3 Q factor", 1.2, Unit::Ratio, Rule::Positive),
        ("audio.eq_band_4_freq_hz", "Parametric EQ band 4 frequency", 10000.0, Unit::Hertz, Rule::Positive),
        ("audio.eq_band_4_gain_db", "Parametric EQ band 4 gain", 0.0, Unit::Decibels, Rule::GainDb),
        ("audio.eq_band_4_q", "Parametric EQ band 4 Q factor", 0.707, Unit::Ratio, Rule::Positive),
        ("stream_health.rtt_step_down_ms", "Round-trip time that steps the ladder down (zero does not watch it)", 250.0, Unit::Milliseconds, Rule::NonNegative),
        ("stream_health.rtt_step_up_ms", "Round-trip time that holds the ladder up", 120.0, Unit::Milliseconds, Rule::NonNegative),
        ("stream_health.jitter_step_down_ms", "Jitter that steps the ladder down (zero does not watch it)", 60.0, Unit::Milliseconds, Rule::NonNegative),
        ("stream_health.jitter_step_up_ms", "Jitter that holds the ladder up", 25.0, Unit::Milliseconds, Rule::NonNegative),
        ("stream_health.packet_loss_step_down_percent", "Packet loss percent that steps the ladder down (zero does not watch it)", 3.0, Unit::None, Rule::Percentage),
        ("stream_health.packet_loss_step_up_percent", "Packet loss percent that holds the ladder up", 1.0, Unit::None, Rule::Percentage),
        ("stream_health.send_buffer_step_down_percent", "Send-buffer percent that steps the ladder down (zero does not watch it)", 80.0, Unit::None, Rule::Percentage),
        ("stream_health.send_buffer_step_up_percent", "Send-buffer percent that holds the ladder up", 40.0, Unit::None, Rule::Percentage),
        ("capture_performance.cpu_warn_percent", "Whole-machine CPU load that raises a capture performance warning", 70.0, Unit::None, Rule::Percentage),
        ("capture_performance.cpu_critical_percent", "Whole-machine CPU load that raises a critical warning", 90.0, Unit::None, Rule::Percentage),
        ("capture_performance.memory_warn_percent", "Used system memory that raises a capture performance warning", 75.0, Unit::None, Rule::Percentage),
        ("capture_performance.memory_critical_percent", "Used system memory that raises a critical warning", 90.0, Unit::None, Rule::Percentage),
        ("capture_performance.encoder_ms_warn", "One frame's encode time that raises a capture performance warning", 33.0, Unit::Milliseconds, Rule::NonNegative),
        ("capture_performance.encoder_ms_critical", "One frame's encode time that raises a critical warning", 66.0, Unit::Milliseconds, Rule::NonNegative),
        ("capture_performance.render_ms_warn", "One frame's render time that raises a capture performance warning", 33.0, Unit::Milliseconds, Rule::NonNegative),
        ("capture_performance.render_ms_critical", "One frame's render time that raises a critical warning", 66.0, Unit::Milliseconds, Rule::NonNegative),
        ("capture_performance.write_lag_ms_warn", "One frame's output write lag that raises a capture performance warning", 25.0, Unit::Milliseconds, Rule::NonNegative),
        ("capture_performance.write_lag_ms_critical", "One frame's output write lag that raises a critical warning", 100.0, Unit::Milliseconds, Rule::NonNegative),
        ("jpeg2000.quantization_step", "JPEG 2000 lossy base quantization step", 0.25, Unit::None, Rule::Positive),
    ];

static STUDIO_FLOATS_POST: &[(&str, &str, f64, Unit, Rule)] = &[
        (
            "disc.spoken_language_analysis_seconds",
            "How much of each audio track to read for the language reading",
            60.0,
            Unit::Seconds,
            Rule::NonNegative,
        ),
        (
            "disc.spoken_language_window_seconds",
            "Analysis window duration in seconds for long spoken tracks",
            crate::spoken_language::WINDOW_SECONDS,
            Unit::Seconds,
            Rule::Positive,
        ),
        (
            "disc.spoken_language_window_hop_seconds",
            "Hop duration in seconds between overlapping spoken-language windows",
            crate::spoken_language::WINDOW_HOP_SECONDS,
            Unit::Seconds,
            Rule::Positive,
        ),
        (
            "disc.spoken_language_min_speech_seconds",
            "Shortest stretch of active speech in seconds that can carry a language reading",
            crate::spoken_language::MIN_SPEECH_SECONDS,
            Unit::Seconds,
            Rule::Positive,
        ),
        (
            "disc.spoken_language_min_speech_share",
            "Minimum share of analyzed audio that must hold speech",
            crate::spoken_language::MIN_SPEECH_SHARE,
            Unit::None,
            Rule::Fraction,
        ),
        ("jpeg2000.compression_ratio", "JPEG 2000 lossy target compression ratio (zero uses quantization step)", 0.0, Unit::Ratio, Rule::NonNegative),
    ];

#[inline(never)]
fn push_studio_floats(entries: &mut Vec<SettingDescriptor>) {
    extend_studio_floats(entries, STUDIO_FLOATS_PRE);
    entries.push(descriptor(
        "disc.spoken_language_minimum_confidence",
        "Share of the posterior a language reading must hold before it may contradict a track's tag",
        ValueType::Float,
        Unit::None,
        SettingValue::Float(crate::spoken_language::default_minimum_confidence()),
        Rule::Fraction,
        BOTH_MODES,
        2,
    ));
    extend_studio_floats(entries, STUDIO_FLOATS_POST);
}

static STUDIO_TEXTS: &[(&str, &str, &str)] = &[
        ("stream.service", "Streaming service preset", "Custom"),
        ("stream.server", "Stream ingest URL", ""),
        ("stream.backup_endpoint", "Backup stream ingest URL for automatic failover", ""),
        ("stream.extra_endpoints", "Additional simulcast endpoints (semicolon-separated RTMP/RTMPS/SRT/WHIP URLs)", ""),
        ("stream.whip_bearer_token", "WHIP ingest bearer token (RFC 9725 Authorization)", ""),
        ("stream.key_ref", "Stream key secret reference", ""),
        ("stream.bind_ip", "Outgoing network bind IP", ""),
        ("stream_health.ladder_rungs", "Bitrate ladder rungs in kilobits per second, comma-separated", "400,800,1500,3000,6000"),
        ("stream_health.watch", "Destinations watched for health, name=protocol;name=protocol", ""),
        ("jpeg2000.mode", "JPEG 2000 coding mode (lossless or lossy)", "lossless"),
        ("jpeg2000.container", "JPEG 2000 container (j2k, jp2, mp4, mov, mj2)", "jp2"),
        ("jpeg2000.progression_order", "JPEG 2000 packet progression order (lrcp, rlcp, rpcl, pcrl, cprl)", "lrcp"),
        ("jpeg2000.color_transform", "JPEG 2000 color transform (auto, rct, ict, none)", "auto"),
        ("jpeg2000.output_format", "Decoded image output format (pam, png, ppm, pgm)", "pam"),
        ("output.directory", "Recording output folder", ""),
        ("broadcast_capture.output_dir", "Broadcast radio and podcast output folder (blank uses default)", ""),
        ("output.filename_template", "Recording filename pattern", "%Y-%m-%d_%H-%M-%S"),
        ("output.record_audio_tracks", "Enabled recording audio tracks", "1,2,3,4,5,6"),
        ("output.replay_prefix", "Replay clip filename prefix", "Replay"),
        ("output.replay_directory", "Replay clip output folder", ""),
        ("output.replay_name_pattern", "Replay clip name pattern", "{prefix}-{timestamp}"),
        ("audio.monitoring_device", "Audio monitoring output device", "Default"),
        ("audio.desktop_device_1", "Desktop audio input 1", "Default"),
        ("audio.desktop_device_2", "Desktop audio input 2", "Disabled"),
        ("audio.mic_device_1", "Microphone auxiliary input 1", "Default"),
        ("audio.mic_device_2", "Microphone auxiliary input 2", "Disabled"),
        ("audio.app_capture_name", "Application audio capture target title or process name", ""),
        ("audio.track_2_app_name", "Track 2 application audio target title or process name", ""),
        ("audio.track_3_app_name", "Track 3 application audio target title or process name", ""),
        ("audio.track_4_app_name", "Track 4 application audio target title or process name", ""),
        ("audio.track_5_app_name", "Track 5 application audio target title or process name", ""),
        ("audio.track_6_app_name", "Track 6 application audio target title or process name", ""),
        ("audio.sync_reference_path", "Waveform auto-sync reference media path", ""),
        ("hotkeys.start_record", "Hotkey: Start recording", "Ctrl+Shift+R"),
        ("hotkeys.stop_record", "Hotkey: Stop recording", "Ctrl+Shift+S"),
        ("hotkeys.pause_record", "Hotkey: Pause recording", "Ctrl+Shift+P"),
        ("hotkeys.resume_record", "Hotkey: Resume recording", "Ctrl+Alt+P"),
        ("hotkeys.toggle_record_pause", "Hotkey: Toggle recording pause", "Ctrl+Alt+Shift+P"),
        ("hotkeys.start_stream", "Hotkey: Start streaming", "Ctrl+Shift+L"),
        ("hotkeys.stop_stream", "Hotkey: Stop streaming", "Ctrl+Shift+K"),
        ("hotkeys.save_replay", "Hotkey: Save replay clip", "Ctrl+Shift+B"),
        ("hotkeys.studio_transition", "Hotkey: Execute transition", "Ctrl+Space"),
        ("hotkeys.studio_status", "Hotkey: Studio status", "Ctrl+Shift+I"),
        ("hotkeys.mute_master", "Hotkey: Mute master bus", "Ctrl+Shift+M"),
        (
            "recording.chapter_marker_hotkey",
            "Hotkey: Add chapter marker",
            "Ctrl+Shift+C",
        ),
        (
            "recording.split_hotkey",
            "Hotkey: Split recording",
            "Ctrl+Shift+X",
        ),
        (
            "recording.chapter_default_label",
            "Default label for a chapter marker",
            "",
        ),
        ("automation.playbook_dir", "Playbook scripts folder", ""),
        ("automation.startup_playbook", "Playbook to run on start", ""),
        ("video.transition_color", "Fade color (RRGGBB or RRGGBBAA)", "000000"),
        ("video.transition_luma_path", "Luma image (PNG, BMP, PPM or empty for gradient)", ""),
        ("video.transition_stinger_path", "Stinger video (alpha AVI or paired color and matte)", ""),
        ("video.overlay_lower_third", "Live motion-graphics lower-third banner (Headline | Subtitle)", ""),
        ("nle.timecode_start", "Recording start timecode", "01:00:00:00"),
        ("disc.preferred_languages", "Preferred audio and subtitle languages", "eng"),
        (
            "disc.bonus_extras_folder",
            "Folder for saved bonus extras (empty keeps them beside the movie)",
            "",
        ),
        (
            "disc.bonus_extras_name_template",
            "Bonus extras file name template ({movie}, {kind})",
            "{movie} - {kind}",
        ),
        (
            "disc.aacs_keydb_path",
            "Blu-ray AACS KEYDB.cfg path (empty for auto-detect)",
            "",
        ),
        ("web_page.url", "Web page source document (path, file:// or http(s):// URL)", ""),
        ("web_page.css", "Web page source custom stylesheet", ""),
    ];

static STUDIO_SPECS_19: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "stream.whip_audio_tracks",
        "WHIP audio track indices (empty follows primary stream track)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::WhipAudioTracks,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "audio.eq_bands_json",
        "Custom parametric EQ bands JSON (optional override)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::EqBandsJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "audio.source_filters_json",
        "Per-source audio filter chains JSON (keyed by desktop, mic, track:N, or source ID); each chain may carry gain_db, invert_polarity, noise suppression, noise gate, expander, parametric EQ, compressor, brickwall limiter, and live loudness controls (loudness_enabled, loudness_target_lufs, loudness_ceiling_dbtp, loudness_response_ms, loudness_bypass, loudness_channel_positions for BS.1770-6 Annex 3, loudness_render_context for rendered object audio)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::SourceFiltersJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "audio.source_balance_sync_json",
        "Per-source audio balance, pan law, mono downmix, and sync offset JSON (keyed by desktop, mic, track:N, or source ID)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::SourceBalanceSyncJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "render_delay.sources",
        "Per-source render delays JSON (keyed by source ID)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::RenderDelaySourcesJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "render_delay.unit",
        "Render delay unit",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("milliseconds"),
        Rule::Choice(&["milliseconds", "frames"]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "source_scroll.sources",
        "Per-source scroll specs JSON (keyed by source ID)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::ScrollSourcesJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "source_scroll.edge_mode",
        "Default scroll edge mode (wrap tiles the picture; transparent leaves the edges empty)",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("transparent"),
        Rule::Choice(&["wrap", "transparent"]),
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "source_scroll.bounds",
        "Default scroll bounds JSON (optional {x:{min,max},y:{min,max}} pixel window)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::ScrollBoundsJson,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "output.audio_track_languages",
        "ISO 639-2 language codes for recorded audio tracks (e.g. jpn or 1:eng,2:jpn,3:fra)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::AudioTrackLanguages,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "library.catalog_dir",
        "Library catalog and save journal folder (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.digest_content",
        "Measure the content digest of every catalogued file",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.auto_group_franchises",
        "Create or reconcile portable movie franchise collections during a library scan",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.search.default_sort",
        "Default sort field for library searches",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("title"),
        Rule::Choice(&[
            "title",
            "year",
            "size",
            "duration",
            "path",
            "modified",
            "format",
            "resolution",
            "genre",
            "collection",
            "artist",
            "album",
            "bitrate",
            "track",
        ]),
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.search.fields",
        "Metadata field groups library indexing reads (empty reads every group)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.search.refresh",
        "How library indexing refreshes its documents: re-probe only changed files, or every file",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text("incremental"),
        Rule::Choice(&["incremental", "always"]),
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.search.saved_path",
        "Library search saved-searches folder or file (empty for default)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.search.workers",
        "Parallel container-probe workers for library search indexing (zero for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.online_enabled",
        "Default online metadata lookup for actor and director searches (off keeps local catalog default)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.metadata_source",
        "Default configured metadata source name or URL template for online actor and director search",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.sources_json",
        "Configured online metadata sources for actor and director search (JSON array or map)",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::MetadataSourcesJson,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.timeout_ms",
        "Network timeout in milliseconds for optional online actor and director metadata search",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(15000),
        Rule::Positive,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.conflict_policy",
        "Conflict policy when applying online credits to an item with existing user edits",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("preserve_user_edits"),
        Rule::Choice(&[
            "preserve_user_edits",
            "merge_missing",
            "overwrite_confirmed",
        ]),
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.workers",
        "Parallel workers for actor and director tag indexing and search (zero for automatic)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.source_workers",
        "Parallel workers for concurrent online metadata source fetching (zero uses automatic or library.credits.workers)",
        ValueType::Int,
        Unit::Count,
        DefaultSpec::Int(0),
        Rule::NonNegative,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.include_nfo",
        "Read sibling NFO and single-movie folder movie.nfo actor and director credits during search (library_search and actor_director_tag_search; false stops reading NFO files but keeps credits already applied)",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "library.credits.write_nfo",
        "Write applied actor and director credits to sibling NFO sidecars",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        3,
    ),
    DescriptorSpec::new(
        "web_page.transparent",
        "Draw the web page source over a transparent background",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
    DescriptorSpec::new(
        "web_page.javascript",
        "Execute inline and external JavaScript and apply live DOM updates in the web page source",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        2,
    ),
];

static STUDIO_SPECS_20: &[DescriptorSpec] = &[
// The output projectors: the mode and flags a projector opens with and
    // the geometry a windowed projector is created at.
        DescriptorSpec::new(
        "output_projector.default_mode",
        "Default projector mode",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("fullscreen"),
        Rule::Choice(&["fullscreen", "windowed"]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.always_on_top",
        "Keep projectors above every other window",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.save_projectors_on_exit",
        "Save the open projector layouts when the program exits",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.hide_cursor",
        "Hide the cursor over the projector",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.preserve_aspect_ratio",
        "Frame the source without changing its aspect ratio",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.default_monitor",
        "Default monitor index a fullscreen projector binds to",
        ValueType::Int,
        Unit::None,
        DefaultSpec::Int(0),
        Rule::MonitorIndex,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.default_window_width",
        "Default windowed projector width in pixels",
        ValueType::Int,
        Unit::Pixels,
        DefaultSpec::Int(1280),
        Rule::BoundedInt {
            min: 1,
            max: crate::projector_limits::MAX_PICTURE_EDGE,
        },
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "output_projector.default_window_height",
        "Default windowed projector height in pixels",
        ValueType::Int,
        Unit::Pixels,
        DefaultSpec::Int(720),
        Rule::BoundedInt {
            min: 1,
            max: crate::projector_limits::MAX_PICTURE_EDGE,
        },
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_loop_32(entries: &mut Vec<SettingDescriptor>) {
for &(key, label, unit, default, rule) in &[
        ("watch_folder_auto_convert.workers", "Workers (zero uses available CPU and resource policy)", Unit::Count, 0, Rule::NonNegativeU32),
        ("watch_folder_auto_convert.max_attempts", "Maximum conversion attempts", Unit::Count, 3, Rule::PositiveU32),
        ("watch_folder_auto_convert.scan_depth", "Subfolder depth (zero includes all levels)", Unit::Count, 0, Rule::NonNegativeU32),
        ("watch_folder_auto_convert.poll_ms", "Polling interval in milliseconds (zero follows settling)", Unit::Milliseconds, 0, Rule::NonNegativeU32),
    ] {
        entries.push(descriptor(key, label, ValueType::Int, unit, SettingValue::Int(default), rule, BOTH_MODES, 1));
    }
}

static STUDIO_SPECS_21: &[DescriptorSpec] = &[
// Watch-folder auto-convert: the folders the queue watches, where the
    // converted files land, the delivery profile every conversion carries,
    // the settle window a file must stand still for, and whether the
    // originals are moved aside once a conversion succeeds.
        DescriptorSpec::new(
        "watch_folder_auto_convert.folders",
        "Folders to watch (blank follows disc.watch_folder)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.output_dir",
        "Converted output folder (blank uses the data folder's watch-folder-convert)",
        ValueType::Text,
        Unit::Folder,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.delivery_profile",
        "Delivery profile every conversion carries",
        ValueType::Text,
        Unit::Choice,
        DefaultSpec::Text("living-room-1080p"),
        Rule::Choice(&[
            "archival-master",
            "home-theater-4k-hdr",
            "living-room-1080p",
            "portable",
            "8k-ready",
        ]),
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.move_originals",
        "Move originals aside once a conversion succeeds",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(false),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.settle_ms",
        "Settle window a file must stand still for, in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(2000),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.include_subfolders",
        "Watch subfolders of every watched folder",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.reconcile_interval_ms",
        "Fingerprint reconciliation interval in milliseconds (zero relies on filesystem change metadata only)",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(300_000),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.backoff_floor_ms",
        "Retry backoff floor in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(250),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.backoff_ceiling_ms",
        "Retry backoff ceiling in milliseconds",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(30_000),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "watch_folder_auto_convert.backoff_growth",
        "Retry backoff growth multiplier (1.0 or higher)",
        ValueType::Float,
        Unit::Ratio,
        DefaultSpec::Float(2.0),
        Rule::AtLeastOne,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn studio_entries(entries: &mut Vec<SettingDescriptor>) {
    studio_loop_1(entries);
    studio_loop_2(entries);
    studio_loop_3(entries);
    extend_specs(entries, STUDIO_SPECS_1);
    studio_loop_4(entries);
    studio_loop_5(entries);
    extend_specs(entries, STUDIO_SPECS_2);
    studio_loop_6(entries);
    extend_specs(entries, STUDIO_SPECS_3);
    studio_loop_7(entries);
    studio_loop_8(entries);
    extend_specs(entries, STUDIO_SPECS_4);
    studio_loop_9(entries);
    studio_loop_10(entries);
    extend_specs(entries, STUDIO_SPECS_5);
    studio_loop_11(entries);
    extend_specs(entries, STUDIO_SPECS_6);
    push_job_notification_entries(entries);
    extend_specs(entries, STUDIO_SPECS_7);
    studio_loop_12(entries);
    extend_specs(entries, STUDIO_SPECS_8);
    studio_loop_13(entries);
    studio_loop_14(entries);
    studio_loop_15(entries);
    studio_loop_16(entries);
    extend_specs(entries, STUDIO_SPECS_9);
    studio_loop_17(entries);
    studio_loop_18(entries);
    extend_specs(entries, STUDIO_SPECS_10);
    studio_loop_19(entries);
    extend_specs(entries, STUDIO_SPECS_11);
    studio_loop_20(entries);
    extend_specs(entries, STUDIO_SPECS_12);
    studio_loop_21(entries);
    extend_specs(entries, STUDIO_SPECS_13);
    studio_loop_22(entries);
    extend_specs(entries, STUDIO_SPECS_14);
    studio_loop_23(entries);
    extend_specs(entries, STUDIO_SPECS_15);
    extend_typed_specs(entries, STUDIO_TYPED_24, 1);
    extend_specs(entries, STUDIO_SPECS_16);
    studio_loop_25(entries);
    extend_typed_specs(entries, STUDIO_TYPED_26, 1);
    extend_typed_specs(entries, STUDIO_TYPED_27, 1);
    studio_loop_28(entries);
    extend_typed_specs(entries, STUDIO_TYPED_29, 1);
    extend_typed_specs(entries, STUDIO_TYPED_30, 1);
    studio_loop_30(entries);
    extend_specs(entries, STUDIO_SPECS_17);
    studio_loop_31(entries);
    extend_specs(entries, STUDIO_SPECS_18);
    extend_studio_choices(entries, STUDIO_CHOICES);
    extend_studio_bools(entries, STUDIO_BOOLS);
    extend_studio_ints(entries, STUDIO_INTS);
    push_studio_floats(entries);
    extend_studio_texts(entries, STUDIO_TEXTS);
    extend_specs(entries, STUDIO_SPECS_19);
    entries.extend(slideshow_settings());
    entries.extend(audio_visualization_settings());
    entries.extend(dlna_settings());
    extend_specs(entries, STUDIO_SPECS_20);
    studio_loop_32(entries);
    extend_specs(entries, STUDIO_SPECS_21);
}

/// The settings the MIDI control-surface mapping carries.
///
/// The port names are free text because the host publishes whatever ports it
/// publishes; no ceiling is placed on either of them.
static MIDI_SPECS: &[DescriptorSpec] = &[
    DescriptorSpec::new(
        "midi.input_device",
        "MIDI port the control surface sends from",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "midi.output_device",
        "MIDI port the control surface receives on",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "midi.feedback_enabled",
        "Tell the control surface what happened",
        ValueType::Bool,
        Unit::None,
        DefaultSpec::Bool(true),
        Rule::Boolean,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "midi.active_profile",
        "Control-surface profile the surface drives",
        ValueType::Text,
        Unit::None,
        DefaultSpec::Text(""),
        Rule::Text,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "midi.learn_timeout_ms",
        "Time in milliseconds MIDI learn listens for an incoming control",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(30_000),
        Rule::Positive,
        BOTH_MODES,
        1,
    ),
    DescriptorSpec::new(
        "midi.note_hold_ms",
        "Duration in milliseconds a note echo stays lit before sending Note Off",
        ValueType::Int,
        Unit::Milliseconds,
        DefaultSpec::Int(120),
        Rule::NonNegative,
        BOTH_MODES,
        1,
    ),
];

#[inline(never)]
fn midi_entries(entries: &mut Vec<SettingDescriptor>) {
    extend_specs(entries, MIDI_SPECS);
}

/// Group any registered setting key into its Settings tab category.
pub fn setting_category(key: &str) -> &'static str {
    if key.starts_with("stream.")
        || key.starts_with("stream_health.")
        || key.starts_with("output.")
        || key.starts_with("broadcast_capture.")
        || key.starts_with("srt.")
        || key.starts_with("captions.")
        || key.starts_with("studio.")
        || key.starts_with("pro.")
        || key.starts_with("replay.")
        || key.starts_with("recording.")
        || key.starts_with("radio.")
        || key.starts_with("hotkeys.")
        || key.starts_with("playbooks.")
        || key.starts_with("midi.")
        || key.starts_with("automation.")
        || key.starts_with("cap.")
        || key.starts_with("capture.")
        || key.starts_with("capture_performance.")
        || key.starts_with("custom_capture_profiles.")
        || key == "custom_capture_profiles"
        || key.starts_with("recording.")
        || key.starts_with("web_page.")
        || key.starts_with("radio.")
        || key.starts_with("radio_song_history.")
        || key.starts_with("podcast.")
        || key.starts_with("dlna.")
        || key == "composition_outputs"
        || key.starts_with("composition_outputs.")
        || key == MODE_KEY
    {
        "broadcast_output"
    } else if key.starts_with("audio.")
        || key.starts_with("video.")
        || key.starts_with("jpeg2000.")
        || key == "jpeg2000"
    {
        "audio_video"
    } else if key.starts_with("nle.")
        || key.starts_with("preview_viewport.")
        || key.starts_with("slideshow.")
        || key == "photo_slideshow"
        || key == "interchange_atoms"
        || key == "timeline_edl"
        || key == "nested_sequences"
        || key.starts_with("nested_sequences.")
        || key == "proxy_smartrender"
        || key == "time_remap"
        || key.starts_with("time_remap.")
        || key == "frame_interpolation"
        || key == "keyframe_restoration"
        || key.starts_with("keyframe_restoration.")
        || key.starts_with("frame_interpolation.")
        || key == "generation_loss_detection"
        || key.starts_with("generation_loss_detection.")
        || key == "combing_detection"
        || key.starts_with("combing_detection.")
        || key == "ab_compare"
        || key.starts_with("ab_compare.")
        || key == "alpha_channel_export"
        || key.starts_with("alpha_channel_export.")
        || key == "subtitle_image_recognition"
        || key.starts_with("subtitle_image_recognition.")
        || key == "dpx_sequence_export"
        || key.starts_with("dpx_sequence_export.")
        || key == "radiance_hdr_export"
        || key.starts_with("radiance_hdr_export.")
        || key == "png_sequence"
        || key.starts_with("png_sequence.")
        || key == "tiff_sequence_export"
        || key.starts_with("tiff_sequence.")
        || key == "cineon_sequence_export"
        || key.starts_with("cineon_sequence_export.")
        || key == "webp_sequence"
        || key.starts_with("webp_sequence.")
        || key == "pcx_sequence"
        || key.starts_with("pcx_sequence.")
        || key == "jpeg_sequence"
        || key.starts_with("jpeg_sequence.")
        || key == "qoi_sequence"
        || key.starts_with("qoi_sequence.")
        || key == "bmp_sequence"
        || key.starts_with("bmp_sequence.")
        || key == "jpeg_xl_sequence_export"
        || key.starts_with("jpeg_xl_sequence_export.")
        || key == "farbfeld_sequence"
        || key.starts_with("farbfeld_sequence.")
        || key == "dds_sequence"
        || key.starts_with("dds_sequence.")
        || key == "keyframe_motion"
        || key == "motion_blur"
        || key.starts_with("motion_blur.")
        || key == "motion_graphics"
        || key == "preview_viewport"
        || key.starts_with("timecode_slate.")
        || key == "tga_sequence_export"
        || key.starts_with("tga_sequence_export.")
        || key == "animated_gif"
        || key.starts_with("animated_gif.")
        || key == "hdr_metadata"
        || key.starts_with("hdr_metadata.")
        || key == "processing_extensions"
        || key.starts_with("processing_extensions.")
    {
        "nle_color"
    } else if key == "autopilot"
        || key == "job_notifications"
        || key.starts_with("job_notifications.")
        || key == "save_locations"
        || key.starts_with("save_locations.")
        || key.starts_with("disc.")
        || key == "dvd_remote"
        || key == "watch_state"
        || key == "subtitle_search"
        || key.starts_with("subtitle_search.")
        || key == "media_version_grouping"
        || key == "actor_director_tag_search"
        || key.starts_with("library.credits.")
        || key == "portable_device_transfer"
        || key.starts_with("portable_device_transfer.")
        || key == "library_playlists"
        || key.starts_with("library_playlists.")
        || key.starts_with("watch_state.")
        || key.starts_with("dvd_remote.")
        || key.starts_with("vhs.")
        || key.starts_with("organizer.")
        || key.starts_with("compute.")
        || key.starts_with("accelerator")
        || key.starts_with("upscale.")
        || key.starts_with("restore.")
        || key.starts_with("denoise_grain")
        || key.starts_with("enc.")
        || key.starts_with("render.")
        || key.starts_with("daemon.")
        || key.starts_with("memory_budget.")
        || key.starts_with("hardware_decode.")
        || key.starts_with("network_delivery.")
        || key.starts_with("output_projector.")
        || key.starts_with("watch_folder_auto_convert.")
    {
        "disc_tape_compute"
    } else {
        "studio_json"
    }
}

static SLIDESHOW_SPECS: &[DescriptorSpec] = &[
    DescriptorSpec::new("slideshow.duration_ms", "Time per photo", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(4000), Rule::BoundedInt { min: 1, max: u32::MAX as i64 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.fit", "Photo framing", ValueType::Text, Unit::Choice, DefaultSpec::Text("fill"), Rule::Choice(&["fill", "fit"]), BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.transition", "Photo transition", ValueType::Text, Unit::Choice, DefaultSpec::Text("crossfade"), Rule::Choice(&["crossfade", "cut", "wipe", "slide", "dip"]), BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.transition_ms", "Transition length", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(750), Rule::BoundedInt { min: 0, max: u32::MAX as i64 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.motion", "Photo motion", ValueType::Text, Unit::Choice, DefaultSpec::Text("gentle"), Rule::Choice(&["gentle", "still", "manual"]), BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.zoom_start", "Starting zoom (%)", ValueType::Int, Unit::None, DefaultSpec::Int(100), Rule::BoundedInt { min: 100, max: 10000 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.zoom_end", "Ending zoom (%)", ValueType::Int, Unit::None, DefaultSpec::Int(106), Rule::BoundedInt { min: 100, max: 10000 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.pan_x", "Horizontal travel (%)", ValueType::Int, Unit::None, DefaultSpec::Int(0), Rule::BoundedInt { min: -100, max: 100 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.pan_y", "Vertical travel (%)", ValueType::Int, Unit::None, DefaultSpec::Int(0), Rule::BoundedInt { min: -100, max: 100 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.width", "Movie width (0 for Auto)", ValueType::Int, Unit::Pixels, DefaultSpec::Int(0), Rule::BoundedInt { min: 0, max: 65534 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.height", "Movie height (0 for Auto)", ValueType::Int, Unit::Pixels, DefaultSpec::Int(0), Rule::BoundedInt { min: 0, max: 65534 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.fps", "Frame rate numerator", ValueType::Int, Unit::FramesPerSecond, DefaultSpec::Int(30), Rule::BoundedInt { min: 1, max: 1000000 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.denominator", "Frame rate denominator", ValueType::Int, Unit::None, DefaultSpec::Int(1), Rule::BoundedInt { min: 1, max: 1000000 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.codec", "Movie encoding", ValueType::Text, Unit::Choice, DefaultSpec::Text("auto"), Rule::Choice(&["auto", "h264", "prores"]), BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.container", "Movie container", ValueType::Text, Unit::Choice, DefaultSpec::Text("auto"), Rule::Choice(&["auto", "mp4", "mov"]), BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.fade_in_ms", "Soundtrack fade in", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(250), Rule::BoundedInt { min: 0, max: u32::MAX as i64 }, BOTH_MODES, 1),
    DescriptorSpec::new("slideshow.fade_out_ms", "Soundtrack fade out", ValueType::Int, Unit::Milliseconds, DefaultSpec::Int(1000), Rule::BoundedInt { min: 0, max: u32::MAX as i64 }, BOTH_MODES, 1),
];

/// Shared defaults, units and ranges for offline photo movies.
pub fn slideshow_settings() -> Vec<SettingDescriptor> {
    let mut entries = Vec::with_capacity(SLIDESHOW_SPECS.len());
    extend_specs(&mut entries, SLIDESHOW_SPECS);
    entries
}

static AUDIO_VISUALIZATION_SPECS: &[DescriptorSpec] = &[
    DescriptorSpec::new("audio_visualization.width", "Movie width (0 for Auto)", ValueType::Int, Unit::Pixels, DefaultSpec::Int(0), Rule::BoundedInt { min: 0, max: 65534 }, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.height", "Movie height (0 for Auto)", ValueType::Int, Unit::Pixels, DefaultSpec::Int(0), Rule::BoundedInt { min: 0, max: 65534 }, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.fps", "Frame rate numerator", ValueType::Int, Unit::FramesPerSecond, DefaultSpec::Int(30), Rule::PositiveU32, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.denominator", "Frame rate denominator", ValueType::Int, Unit::None, DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.fft_size", "FFT size (power of two, >= 64)", ValueType::Int, Unit::None, DefaultSpec::Int(2048), Rule::Positive, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.smoothing", "Spectrum smoothing", ValueType::Float, Unit::None, DefaultSpec::Float(0.6), Rule::Fraction, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.frequency_scale", "Frequency scale", ValueType::Text, Unit::Choice, DefaultSpec::Text("log"), Rule::Choice(&["linear", "log"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.colors", "Color scheme", ValueType::Text, Unit::Choice, DefaultSpec::Text("default"), Rule::Choice(&["default", "ember", "ocean", "mono"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.show_title", "Show title", ValueType::Bool, Unit::None, DefaultSpec::Bool(true), Rule::Boolean, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.title", "Title text", ValueType::Text, Unit::None, DefaultSpec::Text(""), Rule::Text, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.codec", "Movie encoding", ValueType::Text, Unit::Choice, DefaultSpec::Text("auto"), Rule::Choice(&["auto", "h264", "rdd36"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.container", "Movie container", ValueType::Text, Unit::Choice, DefaultSpec::Text("auto"), Rule::Choice(&["auto", "mp4", "mov"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.rdd36_profile", "RDD 36 profile", ValueType::Text, Unit::Choice, DefaultSpec::Text("hq"), Rule::Choice(&["proxy", "lt", "standard", "hq", "4444", "4444_xq"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.h264_rate_control", "H.264 rate control", ValueType::Text, Unit::Choice, DefaultSpec::Text("crf"), Rule::Choice(&["crf", "cqp", "vbr", "cbr", "lossless"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.h264_crf", "H.264 CRF / QP", ValueType::Int, Unit::None, DefaultSpec::Int(18), Rule::BoundedInt { min: 0, max: 51 }, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.h264_bitrate_kbps", "H.264 target bitrate in kbps (0 for Auto)", ValueType::Int, Unit::KilobitsPerSecond, DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.audio_track_mode", "Multi-track audio handling", ValueType::Text, Unit::Choice, DefaultSpec::Text("select"), Rule::Choice(&["select", "mix"]), BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.audio_track", "Selected audio track (1-based)", ValueType::Int, Unit::Count, DefaultSpec::Int(1), Rule::PositiveU32, BOTH_MODES, 1),
    DescriptorSpec::new("audio_visualization.workers", "Worker threads (0 for Auto)", ValueType::Int, Unit::Count, DefaultSpec::Int(0), Rule::NonNegativeU32, BOTH_MODES, 1),
];

/// Shared defaults, units and ranges for audio visualization movies.
pub fn audio_visualization_settings() -> Vec<SettingDescriptor> {
    let mut entries = Vec::with_capacity(AUDIO_VISUALIZATION_SPECS.len());
    extend_specs(&mut entries, AUDIO_VISUALIZATION_SPECS);
    entries
}

/// The name a media server answers to when nothing overrides it.
pub const DLNA_DEFAULT_SERVER_NAME: &str = "Disc Library Media Server";
/// The port the media HTTP listener binds.
pub const DLNA_DEFAULT_HTTP_PORT: u16 = 8200;
/// The port the discovery responder binds.
pub const DLNA_DEFAULT_SSDP_PORT: u16 = 1900;
/// The interval between discovery announcements, in seconds.
pub const DLNA_DEFAULT_ADVERTISE_SECONDS: u64 = 60;
/// The picture bitrate a conversion targets, in kilobits per second.
pub const DLNA_DEFAULT_TRANSCODE_BITRATE_KBPS: u32 = 8000;
/// The default HTTP request body limit in Standard and Performance modes, in
/// bytes (1 MiB). The effective limit is always held within the active mode's
/// measured memory ceiling; zero follows that measured ceiling, and only YOLO
/// resource mode lifts the software cap.
pub const DLNA_DEFAULT_MAX_REQUEST_BODY_BYTES: u64 = 1024 * 1024;
/// The default concurrent media connection setting: zero follows the measured
/// Standard or Performance connection budget, and YOLO lifts the cap.
pub const DLNA_DEFAULT_MAX_CONNECTIONS: u64 = 0;
/// The default per-connection HTTP worker thread stack size, in bytes (2 MiB).
pub const DLNA_DEFAULT_CONNECTION_STACK_BYTES: usize = 2 << 20;
/// The default per-connection I/O buffer size for media delivery, in bytes (64 KiB).
pub const DLNA_DEFAULT_CONNECTION_IO_BUFFER_BYTES: usize = 64 * 1024;
/// The default per-connection request header working set, in bytes (64 KiB).
pub const DLNA_DEFAULT_HEADER_WORKING_SET_BYTES: usize = 64 * 1024;
/// The default HTTP connection read timeout, in milliseconds (30 seconds; zero waits indefinitely).
pub const DLNA_DEFAULT_READ_TIMEOUT_MS: u64 = 30_000;
/// The default HTTP connection write timeout, in milliseconds (30 seconds; zero waits indefinitely).
pub const DLNA_DEFAULT_WRITE_TIMEOUT_MS: u64 = 30_000;
/// The default SSDP discovery socket read timeout, in milliseconds.
pub const DLNA_DEFAULT_SSDP_READ_TIMEOUT_MS: u64 = 500;
/// The default initial HTTP request buffer capacity, in bytes (8 KiB).
pub const DLNA_DEFAULT_REQUEST_BUFFER_BYTES: usize = 8 * 1024;
/// The default HTTP request read chunk size, in bytes (4 KiB).
pub const DLNA_DEFAULT_REQUEST_CHUNK_BYTES: usize = 4 * 1024;

/// Shared defaults, units and ranges for the network media server.
static DLNA_SPECS: &[DescriptorSpec] = &[
        DescriptorSpec::new(
            "dlna.server_name",
            "Name the media server answers to",
            ValueType::Text,
            Unit::None,
            DefaultSpec::Text(DLNA_DEFAULT_SERVER_NAME),
            Rule::Text,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.http_port",
            "Port the media is served from",
            ValueType::Int,
            Unit::Port,
            DefaultSpec::Int((DLNA_DEFAULT_HTTP_PORT) as i128),
            Rule::Port,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.ssdp_port",
            "Port discovery answers on",
            ValueType::Int,
            Unit::Port,
            DefaultSpec::Int((DLNA_DEFAULT_SSDP_PORT) as i128),
            Rule::Port,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.advertise_interval_seconds",
            "Seconds between discovery announcements",
            ValueType::Int,
            Unit::Seconds,
            DefaultSpec::Int((DLNA_DEFAULT_ADVERTISE_SECONDS) as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.library_root",
            "Folder the library is served from",
            ValueType::Text,
            Unit::Folder,
            DefaultSpec::Text(""),
            Rule::Text,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.transcode_enabled",
            "Convert an item a player cannot carry",
            ValueType::Bool,
            Unit::None,
            DefaultSpec::Bool(true),
            Rule::Boolean,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.transcode_height",
            "Converted picture height (zero keeps the source)",
            ValueType::Int,
            Unit::Pixels,
            DefaultSpec::Int(0),
            Rule::PictureSizeOrKeep,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.transcode_bitrate_kbps",
            "Converted picture bitrate",
            ValueType::Int,
            Unit::KilobitsPerSecond,
            DefaultSpec::Int((DLNA_DEFAULT_TRANSCODE_BITRATE_KBPS) as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.max_request_body_bytes",
            "Maximum HTTP request body size in bytes (zero follows the measured memory budget; lifted in YOLO mode)",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int((DLNA_DEFAULT_MAX_REQUEST_BODY_BYTES) as i128),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.max_connections",
            "Concurrent media connections (zero follows the measured budget; lifted in YOLO mode)",
            ValueType::Int,
            Unit::Count,
            DefaultSpec::Int((DLNA_DEFAULT_MAX_CONNECTIONS) as i128),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.connection_stack_bytes",
            "HTTP connection worker thread stack size in bytes",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(DLNA_DEFAULT_CONNECTION_STACK_BYTES as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.connection_io_buffer_bytes",
            "HTTP connection I/O buffer size in bytes",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(DLNA_DEFAULT_CONNECTION_IO_BUFFER_BYTES as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.header_working_set_bytes",
            "HTTP request header working set in bytes (excess charged to measured budget; lifted in YOLO mode)",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(DLNA_DEFAULT_HEADER_WORKING_SET_BYTES as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.read_timeout_ms",
            "HTTP connection read timeout in milliseconds (zero disables the timeout)",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int((DLNA_DEFAULT_READ_TIMEOUT_MS) as i128),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.write_timeout_ms",
            "HTTP connection write timeout in milliseconds (zero disables the timeout)",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int((DLNA_DEFAULT_WRITE_TIMEOUT_MS) as i128),
            Rule::NonNegative,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.ssdp_read_timeout_ms",
            "SSDP discovery socket read timeout in milliseconds",
            ValueType::Int,
            Unit::Milliseconds,
            DefaultSpec::Int((DLNA_DEFAULT_SSDP_READ_TIMEOUT_MS) as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.request_buffer_bytes",
            "Initial HTTP request buffer capacity in bytes",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(DLNA_DEFAULT_REQUEST_BUFFER_BYTES as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
        DescriptorSpec::new(
            "dlna.request_chunk_bytes",
            "HTTP request read chunk size in bytes",
            ValueType::Int,
            Unit::Bytes,
            DefaultSpec::Int(DLNA_DEFAULT_REQUEST_CHUNK_BYTES as i128),
            Rule::Positive,
            BOTH_MODES,
            1,
        ),
    ];

pub fn dlna_settings() -> Vec<SettingDescriptor> {
    let mut entries = Vec::with_capacity(DLNA_SPECS.len());
    extend_specs(&mut entries, DLNA_SPECS);
    entries
}

/// Normalize any supported recording container identifier (`mp4`, `hybrid_mp4`,
/// `fmp4`, `mkv`, `mov`, `ts`, `flv` and standard aliases) to its canonical key.
pub fn normalize_recording_container(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mp4" => Some("mp4"),
        "hybrid_mp4" | "hybrid-mp4" => Some("hybrid_mp4"),
        "fmp4" | "fragmented_mp4" => Some("fmp4"),
        "mkv" | "matroska" => Some("mkv"),
        "mov" | "qt" | "quicktime" => Some("mov"),
        "ts" | "mpegts" | "mpeg-ts" | "m2ts" => Some("ts"),
        "flv" => Some("flv"),
        _ => None,
    }
}
