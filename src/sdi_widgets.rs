//! Rust binding for `design/widgets/widget.disc-library.sdi-input.dzv3`.
//!
//! Validates the shipped broadcast SDI input `.dzv3` widget declaration
//! diagnostically (`--widget-diagnostics` and tests) without gating runtime
//! execution on bookkeeping hashes, and binds every declared control command
//! and data contract directly to `sdi_config`, OS SDI endpoint probing, and
//! `SettingsRegistry`.

use std::collections::{BTreeMap, BTreeSet};

use disc_os_ffi::capture_devices::{probe_sdi_endpoints, SdiEndpoint};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::layout_scaling::{FocusItem, FocusNavigator};
use crate::sdi_config::{
    SdiAudioChannelSelection, SdiDropFrameMode, SdiInputFormat, SdiKeyFillMode,
    SdiKeyFillSyncPolicy, SdiTimecodeSource,
};
use crate::settings_registry::{SettingValue, SettingsRegistry};

pub const SDI_INPUT_WIDGET_ID: &str = "widget.disc-library.sdi-input";
pub const SDI_INPUT_DOCUMENT_PATH: &str = "design/widgets/widget.disc-library.sdi-input.dzv3";
pub const SDI_INPUT_EMBEDDED_DECLARATION: &str =
    include_str!("../design/widgets/widget.disc-library.sdi-input.dzv3");

pub const SDI_INPUT_COMMANDS: [&str; 13] = [
    "select_sdi_device",
    "select_sdi_key_device",
    "select_sdi_input_format",
    "select_sdi_key_fill_mode",
    "select_sdi_audio_channels",
    "select_sdi_timecode_source",
    "select_sdi_timecode_drop_frame",
    "select_sdi_key_fill_sync_policy",
    "select_sdi_key_fill_max_skew_ms",
    "select_sdi_workers",
    "select_sdi_yolo",
    "probe_sdi_devices",
    "apply_sdi_settings",
];

pub const SDI_INPUT_CONTRACTS: [&str; 17] = [
    "sdi.input.audio_channels",
    "sdi.input.device",
    "sdi.input.format",
    "sdi.input.key_device",
    "sdi.input.key_fill_max_skew_ms",
    "sdi.input.key_fill_mode",
    "sdi.input.key_fill_sync_policy",
    "sdi.input.status",
    "sdi.input.status.audio",
    "sdi.input.status.device",
    "sdi.input.status.key_fill",
    "sdi.input.status.signal",
    "sdi.input.status.timecode",
    "sdi.input.timecode_drop_frame",
    "sdi.input.timecode_source",
    "sdi.input.workers",
    "sdi.input.yolo",
];

/// Human-readable control label for each declared command in
/// `widget.disc-library.sdi-input.dzv3`.
pub fn command_label(command: &str) -> Option<&'static str> {
    match command {
        "select_sdi_device" => Some("SDI Fill Device"),
        "select_sdi_key_device" => Some("SDI Key Device"),
        "select_sdi_input_format" => Some("Input Format"),
        "select_sdi_key_fill_mode" => Some("Key/Fill Mode"),
        "select_sdi_audio_channels" => Some("Audio Channels"),
        "select_sdi_timecode_source" => Some("Timecode Source"),
        "select_sdi_timecode_drop_frame" => Some("Timecode Drop-Frame"),
        "select_sdi_key_fill_sync_policy" => Some("Key/Fill Sync Policy"),
        "select_sdi_key_fill_max_skew_ms" => Some("Key/Fill Max Skew (ms)"),
        "select_sdi_workers" => Some("Parallel Workers"),
        "select_sdi_yolo" => Some("YOLO Uncapped Mode"),
        "probe_sdi_devices" => Some("Probe SDI"),
        "apply_sdi_settings" => Some("Apply SDI settings"),
        _ => None,
    }
}

/// Compute the canonical SHA-256 `content_digest` of a `.dzv3` declaration
/// (compact JSON with sorted keys and `content_digest` removed).
pub fn canonical_digest(document: &Value) -> String {
    fn sort_value(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut sorted = BTreeMap::new();
                for (k, v) in map {
                    sorted.insert(k.clone(), sort_value(v));
                }
                let mut out = serde_json::Map::new();
                for (k, v) in sorted {
                    out.insert(k, v);
                }
                Value::Object(out)
            }
            Value::Array(items) => Value::Array(items.iter().map(sort_value).collect()),
            other => other.clone(),
        }
    }
    let mut stripped = document.clone();
    if let Some(obj) = stripped.as_object_mut() {
        obj.remove("content_digest");
    }
    let canonical = serde_json::to_string(&sort_value(&stripped)).unwrap_or_default();
    format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()))
}

fn collect_commands(node: &Value, out: &mut Vec<String>) {
    if let Some(cmd) = node
        .get("properties")
        .and_then(|p| p.get("command"))
        .and_then(Value::as_str)
    {
        out.push(cmd.to_owned());
    }
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            collect_commands(child, out);
        }
    }
}

fn collect_contracts(node: &Value, out: &mut BTreeSet<String>) {
    if let Some(c) = node
        .get("properties")
        .and_then(|p| p.get("data_contract"))
        .and_then(Value::as_str)
    {
        out.insert(c.to_owned());
    }
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            collect_contracts(child, out);
        }
    }
}

fn collect_focusable(node: &Value, out: &mut Vec<String>) {
    if node
        .get("semantics")
        .and_then(|s| s.get("focusable"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        if let Some(id) = node.get("id").and_then(Value::as_str) {
            out.push(id.to_owned());
        }
    }
    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            collect_focusable(child, out);
        }
    }
}

/// Validate the `.dzv3` SDI input widget declaration structurally (no
/// bookkeeping hash gating for production calls).
pub fn validate_declaration_structure(document: &Value) -> Result<(), String> {
    if document.get("format").and_then(Value::as_str) != Some("dazzle.source.v3") {
        return Err("SDI input widget format must be dazzle.source.v3".into());
    }
    if document.get("id").and_then(Value::as_str) != Some(SDI_INPUT_WIDGET_ID) {
        return Err(format!("SDI input widget id must be {SDI_INPUT_WIDGET_ID}"));
    }
    if document
        .pointer("/capabilities/remote_web/authorized_projection")
        .and_then(Value::as_str)
        != Some("prohibited")
    {
        return Err("SDI input widget must prohibit remote web projection".into());
    }
    let tree = document
        .get("object_tree")
        .ok_or("SDI input widget is missing object_tree")?;
    let mut found_commands = Vec::new();
    collect_commands(tree, &mut found_commands);
    let expected_commands: Vec<String> =
        SDI_INPUT_COMMANDS.iter().map(|s| (*s).to_owned()).collect();
    if found_commands != expected_commands {
        return Err(format!(
            "SDI input widget commands mismatch: found {found_commands:?}, expected {expected_commands:?}"
        ));
    }
    let mut found_contracts = BTreeSet::new();
    collect_contracts(tree, &mut found_contracts);
    let expected_contracts: BTreeSet<String> = SDI_INPUT_CONTRACTS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    if found_contracts != expected_contracts {
        return Err(format!(
            "SDI input widget contracts mismatch: found {found_contracts:?}, expected {expected_contracts:?}"
        ));
    }
    Ok(())
}

/// Diagnostic validator used by `--widget-diagnostics` and test suites:
/// validates structure AND verifies the authoring `content_digest`.
pub fn diagnose_shipped_declaration() -> Result<(), String> {
    let document: Value = serde_json::from_str(SDI_INPUT_EMBEDDED_DECLARATION)
        .map_err(|e| format!("parse {SDI_INPUT_DOCUMENT_PATH}: {e}"))?;
    validate_declaration_structure(&document)?;
    let declared = document
        .get("content_digest")
        .and_then(Value::as_str)
        .ok_or("SDI input widget missing content_digest")?;
    let computed = canonical_digest(&document);
    if declared != computed {
        return Err(format!(
            "SDI input widget content_digest drifted: declared {declared}, computed {computed}"
        ));
    }
    Ok(())
}

/// Deterministic keyboard focus order for the shipped SDI input widget.
pub fn focus_order() -> FocusNavigator {
    let document: Value =
        serde_json::from_str(SDI_INPUT_EMBEDDED_DECLARATION).unwrap_or_else(|_| json!({}));
    let mut ids = Vec::new();
    if let Some(tree) = document.get("object_tree") {
        collect_focusable(tree, &mut ids);
    }
    FocusNavigator::new(ids.into_iter().map(|_| FocusItem::enabled()).collect())
}

/// Live Rust surface bound to `widget.disc-library.sdi-input.dzv3`.
#[derive(Clone, Debug)]
pub struct SdiInputWidgetSurface {
    pub endpoints: Vec<SdiEndpoint>,
    pub device: String,
    pub key_device: String,
    pub input_format: SdiInputFormat,
    pub key_fill_mode: SdiKeyFillMode,
    pub audio_channels: SdiAudioChannelSelection,
    pub timecode_source: SdiTimecodeSource,
    pub timecode_drop_frame: SdiDropFrameMode,
    pub key_fill_sync_policy: SdiKeyFillSyncPolicy,
    pub key_fill_max_skew_ms: u64,
    pub workers: usize,
    pub yolo: bool,
    pub latest_timecode: Option<String>,
    pub signal_summary: String,
}

impl SdiInputWidgetSurface {
    /// Create a widget surface hydrated from active `SettingsRegistry` values
    /// and a live OS SDI hardware probe.
    pub fn from_registry(registry: &SettingsRegistry) -> Self {
        let endpoints = probe_sdi_endpoints();
        let device = registry.get_text("cap.pro.sdi_device").unwrap_or_default();
        let key_device = registry
            .get_text("cap.pro.sdi_key_device")
            .unwrap_or_default();
        let input_format = registry
            .get_text("cap.pro.sdi_input_format")
            .ok()
            .and_then(|v| SdiInputFormat::parse(&v).ok())
            .unwrap_or_default();
        let key_fill_mode = if !registry.get_bool("cap.pro.sdi_key_fill").unwrap_or(true) {
            SdiKeyFillMode::Off
        } else {
            registry
                .get_text("cap.pro.sdi_key_fill_mode")
                .ok()
                .and_then(|v| SdiKeyFillMode::parse(&v).ok())
                .unwrap_or_default()
        };
        let audio_channels = registry
            .get_text("cap.pro.sdi_audio_channels")
            .ok()
            .and_then(|v| SdiAudioChannelSelection::parse(&v).ok())
            .unwrap_or_default();
        let timecode_source = if !registry.get_bool("cap.pro.sdi_timecode").unwrap_or(true) {
            SdiTimecodeSource::Off
        } else {
            registry
                .get_text("cap.pro.sdi_timecode_source")
                .ok()
                .and_then(|v| SdiTimecodeSource::parse(&v).ok())
                .unwrap_or_default()
        };
        let timecode_drop_frame = registry
            .get_text("cap.pro.sdi_timecode_drop_frame")
            .ok()
            .and_then(|v| SdiDropFrameMode::parse(&v).ok())
            .unwrap_or_default();
        let key_fill_sync_policy = registry
            .get_text("cap.pro.sdi_key_fill_sync_policy")
            .ok()
            .and_then(|v| SdiKeyFillSyncPolicy::parse(&v).ok())
            .unwrap_or_default();
        let key_fill_max_skew_ms = registry
            .get_int("cap.pro.sdi_key_fill_max_skew_ms")
            .ok()
            .map(|v| v.max(0) as u64)
            .unwrap_or(0);
        let workers = registry
            .get_int("cap.pro.sdi_workers")
            .ok()
            .map(|v| v.max(0) as usize)
            .unwrap_or(0);
        let yolo = registry.get_bool("cap.pro.sdi_yolo").unwrap_or(false)
            || registry
                .get_text("memory_budget.mode")
                .map(|m| m.eq_ignore_ascii_case("yolo"))
                .unwrap_or(false);
        let signal_summary = if endpoints.is_empty() {
            "No SDI capture device detected on this host".into()
        } else {
            format!("{} SDI device(s) detected", endpoints.len())
        };
        Self {
            endpoints,
            device,
            key_device,
            input_format,
            key_fill_mode,
            audio_channels,
            timecode_source,
            timecode_drop_frame,
            key_fill_sync_policy,
            key_fill_max_skew_ms,
            workers,
            yolo,
            latest_timecode: None,
            signal_summary,
        }
    }

    /// Persist the widget's staged SDI selections into `SettingsRegistry`.
    pub fn apply_to_registry(&self, registry: &mut SettingsRegistry) -> Result<(), String> {
        if registry.mode() != crate::settings_registry::Mode::Professional {
            registry.set_mode(crate::settings_registry::Mode::Professional);
        }
        registry
            .set_user(
                "cap.pro.sdi_device",
                SettingValue::Text(self.device.clone()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_key_device",
                SettingValue::Text(self.key_device.clone()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_input_format",
                SettingValue::Text(self.input_format.key()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_key_fill",
                SettingValue::Bool(self.key_fill_mode.is_enabled()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_key_fill_mode",
                SettingValue::Text(self.key_fill_mode.key().to_owned()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_audio_channels",
                SettingValue::Text(self.audio_channels.key()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_timecode",
                SettingValue::Bool(!matches!(self.timecode_source, SdiTimecodeSource::Off)),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_timecode_source",
                SettingValue::Text(self.timecode_source.key().to_owned()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_timecode_drop_frame",
                SettingValue::Text(self.timecode_drop_frame.key().to_owned()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_key_fill_sync_policy",
                SettingValue::Text(self.key_fill_sync_policy.key().to_owned()),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_key_fill_max_skew_ms",
                SettingValue::Int(i128::from(self.key_fill_max_skew_ms as i64)),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user(
                "cap.pro.sdi_workers",
                SettingValue::Int(i128::from(self.workers as i64)),
            )
            .map_err(|e| e.to_string())?;
        registry
            .set_user("cap.pro.sdi_yolo", SettingValue::Bool(self.yolo))
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Dispatch any declared command from `widget.disc-library.sdi-input.dzv3`.
    pub fn dispatch(
        &mut self,
        command: &str,
        value: Option<&Value>,
        registry: Option<&mut SettingsRegistry>,
    ) -> Result<Value, String> {
        let text_arg = || -> Result<String, String> {
            value
                .and_then(Value::as_str)
                .map(|s| s.trim().to_owned())
                .ok_or_else(|| format!("command '{command}' requires a string value"))
        };
        match command {
            "probe_sdi_devices" => {
                self.endpoints = probe_sdi_endpoints();
                self.signal_summary = if self.endpoints.is_empty() {
                    "No SDI capture device detected on this host".into()
                } else {
                    format!("{} SDI device(s) detected", self.endpoints.len())
                };
            }
            "select_sdi_device" => {
                self.device = text_arg()?;
            }
            "select_sdi_key_device" => {
                self.key_device = text_arg()?;
            }
            "select_sdi_input_format" => {
                self.input_format = SdiInputFormat::parse(&text_arg()?)?;
            }
            "select_sdi_key_fill_mode" => {
                self.key_fill_mode = SdiKeyFillMode::parse(&text_arg()?)?;
            }
            "select_sdi_audio_channels" => {
                self.audio_channels = SdiAudioChannelSelection::parse(&text_arg()?)?;
            }
            "select_sdi_timecode_source" => {
                self.timecode_source = SdiTimecodeSource::parse(&text_arg()?)?;
            }
            "select_sdi_timecode_drop_frame" => {
                self.timecode_drop_frame = SdiDropFrameMode::parse(&text_arg()?)?;
            }
            "select_sdi_key_fill_sync_policy" => {
                self.key_fill_sync_policy = SdiKeyFillSyncPolicy::parse(&text_arg()?)?;
            }
            "select_sdi_key_fill_max_skew_ms" => {
                let parsed = match value {
                    Some(Value::Number(n)) => n
                        .as_u64()
                        .ok_or("key_fill_max_skew_ms must be a non-negative integer")?,
                    Some(Value::String(s)) => s
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid key_fill_max_skew_ms '{s}'"))?,
                    _ => return Err(
                        "command 'select_sdi_key_fill_max_skew_ms' requires a non-negative integer"
                            .into(),
                    ),
                };
                self.key_fill_max_skew_ms = parsed;
            }
            "select_sdi_workers" => {
                let parsed = match value {
                    Some(Value::Number(n)) => {
                        n.as_u64().ok_or("workers must be a non-negative integer")? as usize
                    }
                    Some(Value::String(s)) => s
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("Invalid workers value '{s}'"))?,
                    _ => {
                        return Err(
                            "command 'select_sdi_workers' requires a non-negative integer".into(),
                        )
                    }
                };
                self.workers = parsed;
            }
            "select_sdi_yolo" => {
                let parsed = match value {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" | "on" | "yes" | "yolo" => true,
                        "false" | "0" | "off" | "no" | "standard" => false,
                        other => return Err(format!("Invalid yolo boolean value '{other}'")),
                    },
                    _ => return Err("command 'select_sdi_yolo' requires a boolean value".into()),
                };
                self.yolo = parsed;
            }
            "apply_sdi_settings" => {
                if let Some(reg) = registry {
                    self.apply_to_registry(reg)?;
                }
            }
            other => {
                return Err(format!("SDI input widget has no command '{other}'"));
            }
        }
        Ok(self.state())
    }

    /// Update this live widget surface from an `sdi_input` operation JSON response.
    pub fn apply_operation_json(&mut self, response: &Value) {
        if let Some(cfg) = response.get("config").and_then(Value::as_object) {
            if let Some(v) = cfg.get("device").and_then(Value::as_str) {
                self.device = v.trim().to_owned();
            }
            if let Some(v) = cfg.get("key_device").and_then(Value::as_str) {
                self.key_device = v.trim().to_owned();
            }
            if let Some(v) = cfg.get("input_format").and_then(Value::as_str) {
                if let Ok(parsed) = SdiInputFormat::parse(v) {
                    self.input_format = parsed;
                }
            }
            if let Some(v) = cfg.get("key_fill_mode").and_then(Value::as_str) {
                if let Ok(parsed) = SdiKeyFillMode::parse(v) {
                    self.key_fill_mode = parsed;
                }
            }
            if let Some(v) = cfg.get("audio_channels").and_then(Value::as_str) {
                if let Ok(parsed) = SdiAudioChannelSelection::parse(v) {
                    self.audio_channels = parsed;
                }
            }
            if let Some(v) = cfg.get("timecode_source").and_then(Value::as_str) {
                if let Ok(parsed) = SdiTimecodeSource::parse(v) {
                    self.timecode_source = parsed;
                }
            }
            if let Some(v) = cfg.get("timecode_drop_frame").and_then(Value::as_str) {
                if let Ok(parsed) = SdiDropFrameMode::parse(v) {
                    self.timecode_drop_frame = parsed;
                }
            }
            if let Some(v) = cfg.get("key_fill_sync_policy").and_then(Value::as_str) {
                if let Ok(parsed) = SdiKeyFillSyncPolicy::parse(v) {
                    self.key_fill_sync_policy = parsed;
                }
            }
            if let Some(v) = cfg.get("key_fill_max_skew_ms").and_then(Value::as_u64) {
                self.key_fill_max_skew_ms = v;
            }
            if let Some(v) = cfg.get("workers").and_then(Value::as_u64) {
                self.workers = v as usize;
            }
            if let Some(v) = cfg.get("yolo").and_then(Value::as_bool) {
                self.yolo = v;
            }
        }
        if let Some(v) = response.get("workers_used").and_then(Value::as_u64) {
            self.workers = v as usize;
        }
        if let Some(v) = response.get("yolo_mode").and_then(Value::as_bool) {
            self.yolo = v;
        }
        if let Some(v) = response
            .get("device")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.device = v.to_owned();
        }
        if let Some(v) = response
            .get("key_device")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.key_device = v.to_owned();
        }
        if let Some(v) = response.get("key_fill_mode").and_then(Value::as_str) {
            if let Ok(parsed) = SdiKeyFillMode::parse(v) {
                self.key_fill_mode = parsed;
            }
        }
        if let Some(tc) = response.get("timecode").and_then(Value::as_str) {
            let carrier = response
                .get("timecode_carrier")
                .and_then(Value::as_str)
                .unwrap_or("auto");
            self.latest_timecode = Some(format!("{tc} ({carrier})"));
        } else if let (Some(stc), Some(etc)) = (
            response.get("start_timecode").and_then(Value::as_str),
            response.get("end_timecode").and_then(Value::as_str),
        ) {
            self.latest_timecode = Some(format!("{stc} -> {etc}"));
        }
        if let Some(hw) = response.get("hardware_available").and_then(Value::as_bool) {
            let count = response
                .get("device_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            self.signal_summary = if hw {
                format!("{count} SDI device(s) detected")
            } else {
                "No SDI capture device detected on this host".into()
            };
        } else if let (Some(w), Some(h)) = (
            response.get("width").and_then(Value::as_u64),
            response.get("height").and_then(Value::as_u64),
        ) {
            let backend = response
                .get("source_backend")
                .and_then(Value::as_str)
                .unwrap_or("sdi");
            self.signal_summary = format!("Signal locked ({backend}): {w}x{h}");
        }
    }

    /// Record a truthful scoped error on the widget surface without affecting
    /// other surfaces or workflows.
    pub fn apply_error(&mut self, err: &str) {
        self.signal_summary = format!("Error: {}", err.trim());
    }

    /// Render contract-bound readout lines from this widget surface for the
    /// Operations panel and live status diagnostics.
    pub fn render_lines(&self) -> Vec<String> {
        let state = self.state();
        let mut lines = Vec::new();
        let dev = state["sdi.input.status.device"]
            .as_str()
            .unwrap_or("No SDI device present");
        let sig = state["sdi.input.status.signal"]
            .as_str()
            .unwrap_or("No SDI capture device detected on this host");
        lines.push(format!("SDI Device: {dev}"));
        if !self.key_device.is_empty() {
            lines.push(format!("SDI Key Device: {}", self.key_device));
        }
        lines.push(format!("Signal: {sig}"));
        lines.push(format!(
            "Format: {}  ·  Key/Fill: {}  ·  Audio: {}  ·  TC: {}",
            state["sdi.input.format"].as_str().unwrap_or("auto"),
            state["sdi.input.status.key_fill"]
                .as_str()
                .unwrap_or("external_key_fill"),
            state["sdi.input.status.audio"].as_str().unwrap_or("1+2"),
            state["sdi.input.status.timecode"]
                .as_str()
                .unwrap_or("auto (auto)"),
        ));
        lines.push(format!(
            "Sync: {} (skew {} ms)  ·  Workers: {}  ·  YOLO: {}",
            self.key_fill_sync_policy.key(),
            self.key_fill_max_skew_ms,
            if self.workers == 0 {
                "auto".to_owned()
            } else {
                self.workers.to_string()
            },
            if self.yolo { "on" } else { "off" },
        ));
        lines
    }

    /// Render the widget's live bound state mapped to every declared data contract.
    pub fn state(&self) -> Value {
        let device_status = if !self.device.is_empty() {
            self.device.clone()
        } else if let Some(first) = self.endpoints.first() {
            format!("{} ({})", first.device.model, first.id)
        } else {
            "No SDI device present".to_owned()
        };
        json!({
            "widget": SDI_INPUT_WIDGET_ID,
            "sdi.input.device": self.device,
            "sdi.input.key_device": self.key_device,
            "sdi.input.format": self.input_format.key(),
            "sdi.input.key_fill_mode": self.key_fill_mode.key(),
            "sdi.input.audio_channels": self.audio_channels.key(),
            "sdi.input.timecode_source": self.timecode_source.key(),
            "sdi.input.timecode_drop_frame": self.timecode_drop_frame.key(),
            "sdi.input.key_fill_sync_policy": self.key_fill_sync_policy.key(),
            "sdi.input.key_fill_max_skew_ms": self.key_fill_max_skew_ms,
            "sdi.input.workers": self.workers,
            "sdi.input.yolo": self.yolo,
            "sdi.input.status": {
                "hardware_available": !self.endpoints.is_empty(),
                "device_count": self.endpoints.len(),
            },
            "sdi.input.status.device": device_status,
            "sdi.input.status.signal": self.signal_summary,
            "sdi.input.status.key_fill": self.key_fill_mode.key(),
            "sdi.input.status.audio": self.audio_channels.key(),
            "sdi.input.status.timecode": self
                .latest_timecode
                .clone()
                .unwrap_or_else(|| format!("{} ({})", self.timecode_source.key(), self.timecode_drop_frame.key())),
            "choices": {
                "input_formats": SdiInputFormat::STANDARD_KEYS,
                "key_fill_modes": SdiKeyFillMode::KEYS,
                "audio_channels": SdiAudioChannelSelection::PRESET_KEYS,
                "timecode_sources": SdiTimecodeSource::KEYS,
                "timecode_drop_frames": SdiDropFrameMode::KEYS,
                "key_fill_sync_policies": SdiKeyFillSyncPolicy::KEYS,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_sdi_widget_declaration_validates_and_binds_all_commands() {
        diagnose_shipped_declaration().expect("shipped sdi-input.dzv3 must validate cleanly");
        let nav = focus_order();
        assert_eq!(
            nav.count(),
            13,
            "every interactive SDI control is keyboard focusable"
        );

        let mut reg = SettingsRegistry::new();
        let mut surface = SdiInputWidgetSurface::from_registry(&reg);
        surface
            .dispatch("select_sdi_device", Some(&json!("SDI Capture 1")), None)
            .unwrap();
        surface
            .dispatch("select_sdi_key_device", Some(&json!("SDI Capture 2")), None)
            .unwrap();
        surface
            .dispatch("select_sdi_input_format", Some(&json!("4320p60")), None)
            .unwrap();
        surface
            .dispatch(
                "select_sdi_key_fill_mode",
                Some(&json!("premultiplied_key_fill")),
                None,
            )
            .unwrap();
        surface
            .dispatch("select_sdi_audio_channels", Some(&json!("3+4")), None)
            .unwrap();
        surface
            .dispatch(
                "select_sdi_timecode_source",
                Some(&json!("rp188_vitc")),
                None,
            )
            .unwrap();
        surface
            .dispatch(
                "select_sdi_timecode_drop_frame",
                Some(&json!("drop_frame")),
                None,
            )
            .unwrap();
        surface
            .dispatch(
                "select_sdi_key_fill_sync_policy",
                Some(&json!("strict")),
                None,
            )
            .unwrap();
        surface
            .dispatch("select_sdi_key_fill_max_skew_ms", Some(&json!(12)), None)
            .unwrap();
        surface
            .dispatch("select_sdi_workers", Some(&json!(6)), None)
            .unwrap();
        surface
            .dispatch("select_sdi_yolo", Some(&json!(true)), None)
            .unwrap();
        let state = surface
            .dispatch("apply_sdi_settings", None, Some(&mut reg))
            .unwrap();
        assert_eq!(state["sdi.input.format"], "4320p60");
        assert_eq!(state["sdi.input.key_fill_mode"], "premultiplied_key_fill");
        assert_eq!(state["sdi.input.audio_channels"], "3+4");
        assert_eq!(state["sdi.input.key_fill_sync_policy"], "strict");
        assert_eq!(state["sdi.input.key_fill_max_skew_ms"], 12);
        assert_eq!(state["sdi.input.workers"], 6);
        assert_eq!(state["sdi.input.yolo"], true);
        assert_eq!(reg.get_text("cap.pro.sdi_device").unwrap(), "SDI Capture 1");
        assert_eq!(
            reg.get_text("cap.pro.sdi_key_device").unwrap(),
            "SDI Capture 2"
        );
        assert_eq!(reg.get_text("cap.pro.sdi_input_format").unwrap(), "4320p60");
        assert_eq!(
            reg.get_text("cap.pro.sdi_key_fill_mode").unwrap(),
            "premultiplied_key_fill"
        );
        assert_eq!(reg.get_text("cap.pro.sdi_audio_channels").unwrap(), "3+4");
        assert_eq!(
            reg.get_text("cap.pro.sdi_timecode_source").unwrap(),
            "rp188_vitc"
        );
        assert_eq!(
            reg.get_text("cap.pro.sdi_timecode_drop_frame").unwrap(),
            "drop_frame"
        );
        assert_eq!(
            reg.get_text("cap.pro.sdi_key_fill_sync_policy").unwrap(),
            "strict"
        );
        assert_eq!(reg.get_int("cap.pro.sdi_key_fill_max_skew_ms").unwrap(), 12);
        assert_eq!(reg.get_int("cap.pro.sdi_workers").unwrap(), 6);
        assert!(reg.get_bool("cap.pro.sdi_yolo").unwrap());

        assert!(surface
            .dispatch(
                "select_sdi_key_fill_mode",
                Some(&json!("invalid_mode")),
                None
            )
            .is_err());
        assert!(surface.dispatch("unknown_cmd", None, None).is_err());
    }
}
