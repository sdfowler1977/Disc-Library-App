//! Multi-monitor capture selection, DPI-aware region framing, AI-assisted
//! region detection, strict output format encoding and the unified settings
//! bridge that ties them together on `studio.json`.
//!
//! # What this module owns
//!
//! The desktop reports every display it carries and every window it can
//! see. This module turns those reports into the capture the product runs:
//! it enumerates the displays and windows, takes the selection of one or
//! several monitors (persisted by stable display identifier) or one window,
//! resolves that selection into the physical rectangle the capture engine
//! grabs — measured by the monitor picker with each display's own density —
//! and writes genuine bytes matching the requested output format. A manual
//! region, an AI-assisted region or neither can frame the grab, and the
//! selection, the region, the region mode and the DPI framing all ride
//! through the shared `studio.json` settings registry under the command-line,
//! environment, configuration and GUI precedence the product holds.

use crate::monitor_picker as picker;
use crate::disc::R;
use crate::screen_capture::basic::display_bounds_are_physical;
use crate::screen_capture::config::MonitorFocus;
use crate::settings_registry::{self, Origin, SettingValue, SettingsRegistry, ValueType};
use disc_os_ffi::capture_devices::{self as devices, CaptureRect, MonitorInfo, WindowInfo};
use serde_json::{json, Value as V};
use std::path::{Path, PathBuf};

/// The registry key that holds the selected capture source.
pub const SOURCE_KEY: &str = "capture.source";
/// The registry key that holds the manual capture region.
pub const REGION_KEY: &str = "capture.region";
/// The registry key that holds the capture region mode.
pub const REGION_MODE_KEY: &str = "capture.region_mode";
/// The registry key that holds the DPI-aware framing switch.
pub const DPI_FRAMING_KEY: &str = "capture.dpi_framing";

/// The environment variable that carries the capture source.
pub const SOURCE_ENV: &str = "DISC_CAPTURE_SOURCE";
/// The environment variable that carries the capture region.
pub const REGION_ENV: &str = "DISC_CAPTURE_REGION";
/// The environment variable that carries the capture region mode.
pub const REGION_MODE_ENV: &str = "DISC_CAPTURE_REGION_MODE";
/// The environment variable that carries the DPI-aware framing switch.
pub const DPI_FRAMING_ENV: &str = "DISC_CAPTURE_DPI_FRAMING";

/// Whether `key` is one of the four capture selection/framing registry keys.
pub fn is_capture_setting_key(key: &str) -> bool {
    matches!(
        key,
        SOURCE_KEY | REGION_KEY | REGION_MODE_KEY | DPI_FRAMING_KEY
    )
}

/// Normalize a stable display identifier to carry the `monitor:` prefix once.
fn normalize_display_id(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("monitor:") {
        trimmed.to_owned()
    } else if let Some(rest) = trimmed.strip_prefix("display:") {
        format!("monitor:{}", rest.trim())
    } else {
        format!("monitor:{trimmed}")
    }
}

/// Strip an optional `monitor:` or `display:` prefix to compare stable tokens.
fn display_id_token(id: &str) -> &str {
    let trimmed = id.trim();
    trimmed
        .strip_prefix("monitor:")
        .or_else(|| trimmed.strip_prefix("display:"))
        .unwrap_or(trimmed)
}

// ---------------------------------------------------------------------------
// The records the desktop reports
// ---------------------------------------------------------------------------

/// One display the desktop reports, in the units the desktop reports them.
#[derive(Clone, Debug)]
pub struct DisplayRecord {
    /// The position of the display in the enumerated order.
    pub index: usize,
    /// The stable identifier the desktop gives the display.
    pub id: String,
    /// The name the desktop gives the display.
    pub name: String,
    /// The left edge of the display in virtual-desktop coordinates, which
    /// may be negative on a multi-monitor desktop.
    pub x: i32,
    /// The top edge of the display in virtual-desktop coordinates, which may
    /// be negative on a multi-monitor desktop.
    pub y: i32,
    /// The width the desktop reports.
    pub width: u32,
    /// The height the desktop reports.
    pub height: u32,
    /// The desktop scale as a percentage; 100 carries no scaling.
    pub scale_percent: u32,
    /// The display's own dots per inch times one thousand; zero when the
    /// desktop does not report one.
    pub dpi_x1000: u32,
    /// Whether this is the primary display.
    pub primary: bool,
    /// Whether the reported bounds are logical units that need the display's
    /// own density before they become physical pixels.
    pub bounds_are_logical: bool,
}

impl DisplayRecord {
    pub(crate) fn from_monitor_with_logical(
        monitor: &MonitorInfo,
        index: usize,
        bounds_are_logical: bool,
    ) -> Self {
        DisplayRecord {
            index,
            id: monitor.id.clone(),
            name: if monitor.name.is_empty() {
                format!("Display {index}")
            } else {
                monitor.name.clone()
            },
            x: monitor.bounds.x,
            y: monitor.bounds.y,
            width: monitor.bounds.width,
            height: monitor.bounds.height,
            scale_percent: monitor.scale_percent,
            dpi_x1000: monitor.dpi_x1000,
            primary: monitor.primary,
            bounds_are_logical,
        }
    }

    fn from_monitor(monitor: &MonitorInfo, index: usize) -> Self {
        Self::from_monitor_with_logical(monitor, index, !display_bounds_are_physical())
    }

    /// Whether this display matches a stable identifier string (with or
    /// without a `monitor:`/`display:` prefix).
    pub fn matches_id(&self, target: &str) -> bool {
        self.id == target || display_id_token(&self.id) == display_id_token(target)
    }

    /// The display as the monitor picker measures it.
    pub fn picker(&self, dpi_framing: bool) -> picker::Display {
        let scale = if dpi_framing && self.bounds_are_logical {
            self.scale_percent.max(1)
        } else {
            100
        };
        picker::Display {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            scale_percent: scale,
        }
    }

    /// The physical size the display carries under the framing in force.
    pub fn physical_size(&self, dpi_framing: bool) -> (u32, u32) {
        match self.picker(dpi_framing).physical() {
            Some(bounds) => (bounds.width, bounds.height),
            None => (0, 0),
        }
    }

    /// The physical rectangle the display covers under the framing in force.
    pub fn physical_bounds(&self, dpi_framing: bool) -> CaptureRect {
        let (pw, ph) = self.physical_size(dpi_framing);
        CaptureRect::new(self.x, self.y, pw, ph)
    }

    /// The display as the JSON a served session reports it.
    pub fn to_json(&self, dpi_framing: bool) -> V {
        let (physical_width, physical_height) = self.physical_size(dpi_framing);
        json!({
            "index": self.index,
            "id": self.id,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "physical_width": physical_width,
            "physical_height": physical_height,
            "scale_percent": self.scale_percent,
            "dpi_x1000": self.dpi_x1000,
            "primary": self.primary,
        })
    }
}

/// One window the desktop reports.
#[derive(Clone, Debug)]
pub struct WindowRecord {
    /// The identifier the desktop gives the window.
    pub id: u64,
    /// The title of the window.
    pub title: String,
    /// The process that owns the window.
    pub pid: u32,
    /// The left edge in virtual-desktop coordinates.
    pub x: i32,
    /// The top edge in virtual-desktop coordinates.
    pub y: i32,
    /// The width the desktop reports.
    pub width: u32,
    /// The height the desktop reports.
    pub height: u32,
    /// Whether the window is mapped and visible.
    pub visible: bool,
    /// The index of the display that carries the window, when the desktop can
    /// say which one.
    pub monitor_index: Option<usize>,
}

impl WindowRecord {
    pub(crate) fn from_window(window: &WindowInfo) -> Self {
        WindowRecord {
            id: window.id,
            title: window.title.clone(),
            pid: window.pid,
            x: window.bounds.x,
            y: window.bounds.y,
            width: window.bounds.width,
            height: window.bounds.height,
            visible: window.visible,
            monitor_index: window.monitor_index,
        }
    }

    /// The window as the JSON a served session reports it.
    pub fn to_json(&self) -> V {
        json!({
            "id": self.id,
            "title": self.title,
            "pid": self.pid,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "visible": self.visible,
            "monitor_index": self.monitor_index,
        })
    }
}

/// Every display the desktop reports. Ensures Windows DPI awareness is set
/// before querying monitor geometry.
pub fn list_displays() -> Vec<DisplayRecord> {
    let _ = devices::set_dpi_awareness();
    devices::enumerate_monitors()
        .iter()
        .enumerate()
        .map(|(index, monitor)| DisplayRecord::from_monitor(monitor, index))
        .collect()
}

/// Every window the desktop reports. Ensures Windows DPI awareness is set
/// before querying window geometry.
pub fn list_windows() -> Vec<WindowRecord> {
    let _ = devices::set_dpi_awareness();
    devices::enumerate_windows()
        .iter()
        .map(WindowRecord::from_window)
        .collect()
}

/// The displays a layout file describes.
pub fn read_layout(path: &Path) -> R<Vec<DisplayRecord>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("The layout at {} cannot be read: {e}", path.display()))?;
    let document: V = serde_json::from_str(&text)
        .map_err(|e| format!("The layout at {} is not JSON: {e}", path.display()))?;
    let entries = document
        .get("displays")
        .and_then(V::as_array)
        .ok_or_else(|| format!("The layout at {} carries no displays", path.display()))?;
    let mut records = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let number = |key: &str| -> R<i64> {
            entry
                .get(key)
                .and_then(V::as_i64)
                .ok_or_else(|| format!("The layout display {index} carries no {key}"))
        };
        let scale = entry
            .get("scale_percent")
            .and_then(V::as_i64)
            .unwrap_or(100)
            .max(1) as u32;
        let dpi_x1000 = entry
            .get("dpi_x1000")
            .and_then(V::as_i64)
            .unwrap_or_else(|| i64::from(scale) * 96_000 / 100) as u32;
        let width = number("width")?;
        let height = number("height")?;
        if width <= 0 || height <= 0 {
            return Err(format!(
                "The layout display {index} carries non-positive extents ({width}x{height})"
            ));
        }
        let raw_id = entry
            .get("id")
            .and_then(V::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_display_id)
            .unwrap_or_else(|| format!("monitor:layout-{index}"));
        let bounds_are_logical = entry
            .get("bounds_are_logical")
            .and_then(V::as_bool)
            .unwrap_or(scale != 100);
        records.push(DisplayRecord {
            index,
            id: raw_id,
            name: entry
                .get("name")
                .and_then(V::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Display {index}")),
            x: number("x")? as i32,
            y: number("y")? as i32,
            width: width as u32,
            height: height as u32,
            scale_percent: scale,
            dpi_x1000,
            primary: entry.get("primary").and_then(V::as_bool).unwrap_or(false),
            bounds_are_logical,
        });
    }
    if records.is_empty() {
        return Err(format!("The layout at {} carries no displays", path.display()));
    }
    Ok(records)
}

// ---------------------------------------------------------------------------
// The selection
// ---------------------------------------------------------------------------

/// The capture source the operator chose: auto, primary, all monitors, one or
/// more monitors by index or stable display identifier, or one window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceSelection {
    /// Follow whichever monitor shows playing video.
    Auto,
    /// Stay on the primary monitor.
    Primary,
    /// Capture every monitor at once.
    All,
    /// Capture one monitor by enumeration index.
    Monitor(usize),
    /// Capture several monitors by enumeration index.
    Monitors(Vec<usize>),
    /// Capture one monitor by its stable display identifier.
    DisplayId(String),
    /// Capture several monitors by their stable display identifiers.
    DisplayIds(Vec<String>),
    /// Follow one window on the display that carries it.
    Window(u64),
}

impl SourceSelection {
    /// Read one selection spec.
    ///
    /// Accepts `auto`, `primary`, `all`, a display index or comma list (`0`,
    /// `0,1`), `monitor:N`, `monitor:<stable-id>`, `display:<stable-id>`,
    /// `monitors:N,M`, `monitors:<id1>,<id2>`, or `window:ID`.
    pub fn parse(spec: &str) -> R<Self> {
        let spec = spec.trim();
        match spec {
            "" | "auto" => Ok(SourceSelection::Auto),
            "primary" => Ok(SourceSelection::Primary),
            "all" => Ok(SourceSelection::All),
            other => {
                if let Some(set) = other.strip_prefix("monitors:") {
                    return parse_monitor_list(set);
                }
                if let Some(one) = other.strip_prefix("monitor:") {
                    let one = one.trim();
                    if one.is_empty() {
                        return Err("The selection carries no display".to_owned());
                    }
                    if one.contains(',') {
                        return Err("A single monitor is expected".to_owned());
                    }
                    if let Ok(index) = one.parse::<usize>() {
                        return Ok(SourceSelection::Monitor(index));
                    }
                    return Ok(SourceSelection::DisplayId(normalize_display_id(one)));
                }
                if let Some(one) = other.strip_prefix("display:") {
                    let one = one.trim();
                    if one.is_empty() || one.contains(',') {
                        return Err("A single display identifier is expected".to_owned());
                    }
                    return Ok(SourceSelection::DisplayId(normalize_display_id(one)));
                }
                if let Some(window) = other.strip_prefix("window:") {
                    let id = window
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| format!("'{window}' is not a window id"))?;
                    return Ok(SourceSelection::Window(id));
                }
                Ok(single_or_set(parse_index_list(other)?))
            }
        }
    }

    /// The selection as the spec that carries it.
    pub fn serialize(&self) -> String {
        match self {
            SourceSelection::Auto => "auto".to_owned(),
            SourceSelection::Primary => "primary".to_owned(),
            SourceSelection::All => "all".to_owned(),
            SourceSelection::Monitor(index) => format!("monitor:{index}"),
            SourceSelection::Monitors(indices) => {
                let mut text = String::from("monitors:");
                for (position, index) in indices.iter().enumerate() {
                    if position > 0 {
                        text.push(',');
                    }
                    text.push_str(&index.to_string());
                }
                text
            }
            SourceSelection::DisplayId(id) => normalize_display_id(id),
            SourceSelection::DisplayIds(ids) => {
                let mut text = String::from("monitors:");
                for (position, id) in ids.iter().enumerate() {
                    if position > 0 {
                        text.push(',');
                    }
                    text.push_str(display_id_token(id));
                }
                text
            }
            SourceSelection::Window(id) => format!("window:{id}"),
        }
    }

    /// Validate that every named display or window exists in the enumerated
    /// desktop, and convert numeric monitor indices into stable display IDs
    /// so persisted selections survive monitor re-enumeration.
    pub fn resolve_stable(
        &self,
        displays: &[DisplayRecord],
        windows: &[WindowRecord],
    ) -> R<Self> {
        match self {
            SourceSelection::Auto | SourceSelection::Primary | SourceSelection::All => {
                Ok(self.clone())
            }
            SourceSelection::Monitor(index) => {
                let display = displays.get(*index).ok_or_else(|| {
                    format!(
                        "Monitor {index} is not among the {} enumerated",
                        displays.len()
                    )
                })?;
                Ok(SourceSelection::DisplayId(normalize_display_id(&display.id)))
            }
            SourceSelection::Monitors(indices) => {
                let mut ids = Vec::with_capacity(indices.len());
                for &index in indices {
                    let display = displays.get(index).ok_or_else(|| {
                        format!(
                            "Monitor {index} is not among the {} enumerated",
                            displays.len()
                        )
                    })?;
                    let id = normalize_display_id(&display.id);
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                if ids.is_empty() {
                    return Err("The selection carries no display".to_owned());
                }
                if ids.len() == 1 {
                    Ok(SourceSelection::DisplayId(ids.remove(0)))
                } else {
                    Ok(SourceSelection::DisplayIds(ids))
                }
            }
            SourceSelection::DisplayId(id) => {
                let display = displays
                    .iter()
                    .find(|display| display.matches_id(id))
                    .ok_or_else(|| {
                        format!(
                            "Display '{id}' is not among the {} enumerated",
                            displays.len()
                        )
                    })?;
                Ok(SourceSelection::DisplayId(normalize_display_id(&display.id)))
            }
            SourceSelection::DisplayIds(ids) => {
                let mut resolved = Vec::with_capacity(ids.len());
                for id in ids {
                    let display = displays
                        .iter()
                        .find(|display| display.matches_id(id))
                        .ok_or_else(|| {
                            format!(
                                "Display '{id}' is not among the {} enumerated",
                                displays.len()
                            )
                        })?;
                    let canonical = normalize_display_id(&display.id);
                    if !resolved.contains(&canonical) {
                        resolved.push(canonical);
                    }
                }
                if resolved.is_empty() {
                    return Err("The selection carries no display".to_owned());
                }
                if resolved.len() == 1 {
                    Ok(SourceSelection::DisplayId(resolved.remove(0)))
                } else {
                    Ok(SourceSelection::DisplayIds(resolved))
                }
            }
            SourceSelection::Window(id) => {
                if !windows.iter().any(|window| window.id == *id) {
                    return Err(format!("Window {id} is not among the enumerated windows"));
                }
                Ok(SourceSelection::Window(*id))
            }
        }
    }

    /// Resolve display-targeting selections into concrete enumerated display indices.
    pub fn resolve_display_indices(&self, displays: &[DisplayRecord]) -> R<Vec<usize>> {
        match self {
            SourceSelection::Monitor(index) => {
                if *index >= displays.len() {
                    return Err(format!(
                        "Monitor {index} is not among the {} enumerated",
                        displays.len()
                    ));
                }
                Ok(vec![*index])
            }
            SourceSelection::Monitors(indices) => {
                for &index in indices {
                    if index >= displays.len() {
                        return Err(format!(
                            "Monitor {index} is not among the {} enumerated",
                            displays.len()
                        ));
                    }
                }
                Ok(indices.clone())
            }
            SourceSelection::DisplayId(id) => {
                let index = displays
                    .iter()
                    .position(|display| display.matches_id(id))
                    .ok_or_else(|| {
                        format!(
                            "Display '{id}' is not among the {} enumerated",
                            displays.len()
                        )
                    })?;
                Ok(vec![index])
            }
            SourceSelection::DisplayIds(ids) => {
                let mut chosen = Vec::with_capacity(ids.len());
                for id in ids {
                    let index = displays
                        .iter()
                        .position(|display| display.matches_id(id))
                        .ok_or_else(|| {
                            format!(
                                "Display '{id}' is not among the {} enumerated",
                                displays.len()
                            )
                        })?;
                    if !chosen.contains(&index) {
                        chosen.push(index);
                    }
                }
                if chosen.is_empty() {
                    return Err("The selection carries no monitor".to_owned());
                }
                Ok(chosen)
            }
            SourceSelection::Primary => Ok(vec![primary_index(displays)]),
            SourceSelection::Auto | SourceSelection::All => Ok((0..displays.len()).collect()),
            SourceSelection::Window(_) => Err("The selection names a window, not a monitor".to_owned()),
        }
    }

    /// The selection as the focus the capture engine opens.
    pub fn to_monitor_focus(&self) -> MonitorFocus {
        match self {
            SourceSelection::Auto => MonitorFocus::AutoDetect,
            SourceSelection::Primary => MonitorFocus::Primary,
            SourceSelection::All => MonitorFocus::All,
            SourceSelection::Monitor(index) => MonitorFocus::Index(*index as u16),
            SourceSelection::Monitors(indices) => {
                MonitorFocus::Set(indices.iter().map(|index| *index as u16).collect())
            }
            SourceSelection::DisplayId(id) => MonitorFocus::DisplayId(normalize_display_id(id)),
            SourceSelection::DisplayIds(ids) => MonitorFocus::DisplayIds(
                ids.iter().map(|id| normalize_display_id(id)).collect(),
            ),
            SourceSelection::Window(id) => MonitorFocus::Window(*id),
        }
    }

    /// The selection as the line a human reads.
    pub fn label(&self, displays: &[DisplayRecord], windows: &[WindowRecord]) -> String {
        match self {
            SourceSelection::Auto => "Auto (follows playing video)".to_owned(),
            SourceSelection::Primary => "Primary monitor".to_owned(),
            SourceSelection::All => "All monitors".to_owned(),
            SourceSelection::Monitor(index) => match displays.get(*index) {
                Some(display) => format!("Monitor {index} ({})", display.name),
                None => format!("Monitor {index}"),
            },
            SourceSelection::Monitors(indices) => {
                let names: Vec<String> = indices
                    .iter()
                    .map(|index| match displays.get(*index) {
                        Some(display) => format!("{} ({})", display.name, index),
                        None => index.to_string(),
                    })
                    .collect();
                format!("Monitors {}", names.join(", "))
            }
            SourceSelection::DisplayId(id) => match displays.iter().find(|d| d.matches_id(id)) {
                Some(display) => format!("Monitor {} ({})", display.index, display.name),
                None => format!("Display {}", display_id_token(id)),
            },
            SourceSelection::DisplayIds(ids) => {
                let names: Vec<String> = ids
                    .iter()
                    .map(|id| match displays.iter().find(|d| d.matches_id(id)) {
                        Some(display) => format!("{} ({})", display.name, display.index),
                        None => display_id_token(id).to_owned(),
                    })
                    .collect();
                format!("Monitors {}", names.join(", "))
            }
            SourceSelection::Window(id) => match windows.iter().find(|window| window.id == *id) {
                Some(window) => format!("Window {id} ({})", window.title),
                None => format!("Window {id}"),
            },
        }
    }

    /// Whether the selection names a window rather than a monitor set.
    pub fn is_window(&self) -> bool {
        matches!(self, SourceSelection::Window(_))
    }
}

fn single_or_set(mut indices: Vec<usize>) -> SourceSelection {
    indices.sort_unstable();
    indices.dedup();
    if indices.len() == 1 {
        SourceSelection::Monitor(indices[0])
    } else {
        SourceSelection::Monitors(indices)
    }
}

fn parse_monitor_list(text: &str) -> R<SourceSelection> {
    let raw_items: Vec<&str> = text.split(',').map(str::trim).collect();
    if raw_items.is_empty() || raw_items.iter().any(|item| item.is_empty()) {
        return Err("The selection carries an empty display entry".to_owned());
    }
    if raw_items.iter().all(|item| item.parse::<usize>().is_ok()) {
        let mut indices = Vec::with_capacity(raw_items.len());
        for item in raw_items {
            let idx: usize = item
                .parse()
                .map_err(|_| format!("'{item}' is not a display index"))?;
            if !indices.contains(&idx) {
                indices.push(idx);
            }
        }
        return Ok(single_or_set(indices));
    }
    let mut ids = Vec::with_capacity(raw_items.len());
    for item in raw_items {
        let normalized = normalize_display_id(item);
        if !ids.contains(&normalized) {
            ids.push(normalized);
        }
    }
    if ids.len() == 1 {
        Ok(SourceSelection::DisplayId(ids.remove(0)))
    } else {
        Ok(SourceSelection::DisplayIds(ids))
    }
}

fn parse_index_list(text: &str) -> R<Vec<usize>> {
    let mut indices = Vec::new();
    for item in text.split(',') {
        let item = item.trim();
        if item.is_empty() {
            return Err(format!("'{text}' carries an empty display entry"));
        }
        let index: usize = item
            .parse()
            .map_err(|_| format!("'{item}' is not a display index"))?;
        if !indices.contains(&index) {
            indices.push(index);
        }
    }
    if indices.is_empty() {
        return Err("The selection carries no display".to_owned());
    }
    Ok(indices)
}

// ---------------------------------------------------------------------------
// The resolution
// ---------------------------------------------------------------------------

/// The capture the selection resolves to: the focus the engine opens, the
/// physical scope the selection covers, the crop that frames it and the
/// rectangle the grab runs over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedCapture {
    /// The selection the capture follows.
    pub selection: SourceSelection,
    /// The focus the capture engine opens.
    pub focus: MonitorFocus,
    /// The physical rectangle the selection covers, in virtual-desktop
    /// coordinates, measured by the picker with each display's own density.
    pub scope: picker::Bounds,
    /// The crop that frames the scope, in the physical pixels of the scope,
    /// when a region stands.
    pub crop: Option<picker::Crop>,
    /// The rectangle the grab runs over.
    pub grab: CaptureRect,
    /// The width of the grab in physical pixels.
    pub width: u32,
    /// The height of the grab in physical pixels.
    pub height: u32,
}

impl ResolvedCapture {
    /// The resolution as the JSON a served session reports it.
    pub fn to_json(&self) -> V {
        json!({
            "selection": self.selection.serialize(),
            "focus": focus_to_json(&self.focus),
            "scope": [self.scope.x, self.scope.y, self.scope.width, self.scope.height],
            "crop": self.crop.map(|crop| [crop.left, crop.top, crop.right, crop.bottom]),
            "grab": [self.grab.x, self.grab.y, self.grab.width, self.grab.height],
            "width": self.width,
            "height": self.height,
        })
    }
}

/// The focus as the JSON a served session reports it.
pub fn focus_to_json(focus: &MonitorFocus) -> V {
    match focus {
        MonitorFocus::AutoDetect => json!("auto"),
        MonitorFocus::Primary => json!("primary"),
        MonitorFocus::Index(index) => json!(index.to_string()),
        MonitorFocus::All => json!("all"),
        MonitorFocus::Set(indices) => {
            let text: Vec<String> = indices.iter().map(u16::to_string).collect();
            json!(format!("set:{}", text.join(",")))
        }
        MonitorFocus::DisplayId(id) => json!(normalize_display_id(id)),
        MonitorFocus::DisplayIds(ids) => {
            let text: Vec<&str> = ids.iter().map(|id| display_id_token(id)).collect();
            json!(format!("monitors:{}", text.join(",")))
        }
        MonitorFocus::Window(id) => json!(format!("window:{id}")),
    }
}

/// Resolve one selection into the capture the product runs.
pub fn resolve_selection(
    selection: &SourceSelection,
    displays: &[DisplayRecord],
    windows: &[WindowRecord],
    region: Option<(i32, i32, u32, u32)>,
    dpi_framing: bool,
) -> R<ResolvedCapture> {
    if displays.is_empty() {
        return Err("The desktop reports no display".to_owned());
    }
    let focus = selection.to_monitor_focus();
    let layout = picker::MonitorLayout::measure(
        &displays
            .iter()
            .map(|display| display.picker(dpi_framing))
            .collect::<Vec<picker::Display>>(),
    );
    let scope = match selection {
        SourceSelection::Window(id) => {
            let window = windows
                .iter()
                .find(|window| window.id == *id)
                .ok_or_else(|| format!("Window {id} is not among the enumerated windows"))?;
            let owner = window
                .monitor_index
                .and_then(|idx| displays.get(idx))
                .or_else(|| {
                    let cx = window.x + (window.width as i32) / 2;
                    let cy = window.y + (window.height as i32) / 2;
                    displays.iter().find(|d| {
                        cx >= d.x
                            && cy >= d.y
                            && (cx - d.x) < d.width as i32
                            && (cy - d.y) < d.height as i32
                    })
                });
            if let Some(d) = owner.filter(|d| dpi_framing && d.bounds_are_logical && d.scale_percent != 100) {
                let s = i64::from(d.scale_percent.max(1));
                let rel_x = i64::from(window.x) - i64::from(d.x);
                let rel_y = i64::from(window.y) - i64::from(d.y);
                let wx = i64::from(d.x) + (rel_x * s) / 100;
                let wy = i64::from(d.y) + (rel_y * s) / 100;
                let ww = ((i64::from(window.width) * s) / 100).max(2) as u32;
                let wh = ((i64::from(window.height) * s) / 100).max(2) as u32;
                picker::Bounds {
                    x: wx as i32,
                    y: wy as i32,
                    width: ww,
                    height: wh,
                }
            } else {
                picker::Bounds {
                    x: window.x,
                    y: window.y,
                    width: window.width,
                    height: window.height,
                }
            }
        }
        SourceSelection::Auto | SourceSelection::All => layout.focus_scope(picker::Focus::Both)?,
        _ => {
            let chosen = selection.resolve_display_indices(displays)?;
            let mut bounds = Vec::new();
            for index in chosen {
                bounds.extend(layout.focus_bounds(picker::Focus::Single(index))?);
            }
            union_bounds(&bounds)?
        }
    };
    let crop = match region {
        Some((x, y, width, height)) => Some(clamp_crop(&scope, x, y, width, height)?),
        None => None,
    };
    let grab = match crop {
        Some(crop) => CaptureRect::new(
            scope.x + crop.left,
            scope.y + crop.top,
            crop.width(),
            crop.height(),
        ),
        None => CaptureRect::new(scope.x, scope.y, scope.width, scope.height),
    };
    Ok(ResolvedCapture {
        selection: selection.clone(),
        focus,
        scope,
        crop,
        width: grab.width,
        height: grab.height,
        grab,
    })
}

/// The index of the primary display, or the first display when the desktop
/// names none.
fn primary_index(displays: &[DisplayRecord]) -> usize {
    displays
        .iter()
        .position(|display| display.primary)
        .unwrap_or(0)
}

/// The smallest physical rectangle that covers every rectangle it is given.
fn union_bounds(bounds: &[picker::Bounds]) -> R<picker::Bounds> {
    if bounds.is_empty() {
        return Err("The selection carries no picture".to_owned());
    }
    let left = bounds
        .iter()
        .map(|bounds| i64::from(bounds.x))
        .min()
        .unwrap_or(0);
    let top = bounds
        .iter()
        .map(|bounds| i64::from(bounds.y))
        .min()
        .unwrap_or(0);
    let right = bounds
        .iter()
        .map(|bounds| i64::from(bounds.x) + i64::from(bounds.width))
        .max()
        .unwrap_or(0);
    let bottom = bounds
        .iter()
        .map(|bounds| i64::from(bounds.y) + i64::from(bounds.height))
        .max()
        .unwrap_or(0);
    if right <= left || bottom <= top {
        return Err("The selection carries no picture".to_owned());
    }
    Ok(picker::Bounds {
        x: left as i32,
        y: top as i32,
        width: (right - left) as u32,
        height: (bottom - top) as u32,
    })
}

/// Clamp one manual region into the scope on the even grid.
fn clamp_crop(
    scope: &picker::Bounds,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> R<picker::Crop> {
    let max_width = i64::from(scope.width);
    let max_height = i64::from(scope.height);
    let x = i64::from(x);
    let y = i64::from(y);
    let left = clamp_edge(x, 0, max_width, true);
    let top = clamp_edge(y, 0, max_height, true);
    let right = clamp_edge(x + i64::from(width), 0, max_width, false);
    let bottom = clamp_edge(y + i64::from(height), 0, max_height, false);
    if right <= left || bottom <= top {
        return Err("The region carries no picture".to_owned());
    }
    Ok(picker::Crop {
        left: left as i32,
        top: top as i32,
        right: right as i32,
        bottom: bottom as i32,
    })
}

fn clamp_edge(value: i64, low: i64, high: i64, near: bool) -> i64 {
    let value = value.clamp(low, high);
    if near {
        (value + 1) & !1
    } else {
        value & !1
    }
}

/// Parse one region spec: `x,y,w,h`, where the position may be negative and
/// the size is positive.
pub fn parse_region(text: &str) -> R<(i32, i32, u32, u32)> {
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(format!("'{text}' is not a region; the region is x,y,w,h"));
    }
    let x = parts[0]
        .parse::<i32>()
        .map_err(|_| format!("'{}' is not a region position", parts[0]))?;
    let y = parts[1]
        .parse::<i32>()
        .map_err(|_| format!("'{}' is not a region position", parts[1]))?;
    let width = parts[2]
        .parse::<u32>()
        .map_err(|_| format!("'{}' is not a region size", parts[2]))?;
    let height = parts[3]
        .parse::<u32>()
        .map_err(|_| format!("'{}' is not a region size", parts[3]))?;
    if width == 0 || height == 0 {
        return Err("The region carries no picture".to_owned());
    }
    Ok((x, y, width, height))
}

/// Format one region as the spec that carries it.
pub fn format_region(crop: &picker::Crop) -> String {
    format!(
        "{},{},{},{}",
        crop.left,
        crop.top,
        crop.width(),
        crop.height()
    )
}

// ---------------------------------------------------------------------------
// The grab and strict R5 output format encoding
// ---------------------------------------------------------------------------

/// One grabbed picture: its size and its pixels, top-down BGRA.
#[derive(Clone, Debug)]
pub struct GrabbedFrame {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// The pixels, top-down BGRA, four bytes per pixel.
    pub bgra: Vec<u8>,
}

impl GrabbedFrame {
    /// The luma plane the measurement reads, Rec. 601 full range.
    pub fn luma(&self) -> Vec<u8> {
        self.bgra
            .chunks(4)
            .map(|pixel| {
                let b = i32::from(pixel[0]);
                let g = i32::from(pixel[1]);
                let r = i32::from(pixel[2]);
                (((77 * r + 150 * g + 29 * b) >> 8).clamp(0, 255)) as u8
            })
            .collect()
    }
}

/// Grab one rectangle of the live desktop.
pub fn grab_frame(grab: &CaptureRect) -> R<GrabbedFrame> {
    let (width, height, bgra) = devices::capture_region_bgra(*grab)?;
    if bgra.len() != width * height * 4 {
        return Err(format!(
            "The grab returned {} bytes for a {width}x{height} picture",
            bgra.len()
        ));
    }
    Ok(GrabbedFrame {
        width: width as u32,
        height: height as u32,
        bgra,
    })
}

fn rect_contained_in(inner: &CaptureRect, outer: &picker::Bounds) -> bool {
    let in_l = i64::from(inner.x);
    let in_t = i64::from(inner.y);
    let in_r = in_l + i64::from(inner.width);
    let in_b = in_t + i64::from(inner.height);
    let out_l = i64::from(outer.x);
    let out_t = i64::from(outer.y);
    let out_r = out_l + i64::from(outer.width);
    let out_b = out_t + i64::from(outer.height);
    in_l >= out_l && in_t >= out_t && in_r <= out_r && in_b <= out_b
}

/// Grab `grab` from the real live desktop framebuffer. When `from_layout` is
/// true (an explicit `--layout` topology was supplied), verify that the entire
/// requested rectangle lies inside the live desktop before grabbing. When
/// `!allow_partial_clip` (all monitor/layout grabs), refuse honestly if the
/// live framebuffer had to clip the requested rectangle (for example, a virtual
/// RandR monitor extending outside the X11 root drawable).
pub fn grab_frame_for_desktop(
    grab: &CaptureRect,
    from_layout: bool,
    allow_partial_clip: bool,
) -> R<GrabbedFrame> {
    if from_layout {
        let live = list_displays();
        let live_bounds: Vec<picker::Bounds> = live
            .iter()
            .filter_map(|d| d.picker(true).physical())
            .collect();
        let live_union = union_bounds(&live_bounds)
            .map_err(|_| "No live display is available for capture".to_owned())?;
        if !rect_contained_in(grab, &live_union) {
            return Err(format!(
                "Layout capture region ({},{},{}x{}) lies outside the live desktop ({},{},{}x{})",
                grab.x,
                grab.y,
                grab.width,
                grab.height,
                live_union.x,
                live_union.y,
                live_union.width,
                live_union.height
            ));
        }
    }
    let frame = grab_frame(grab)?;
    devices::validate_framebuffer_coverage(
        *grab,
        frame.width as usize,
        frame.height as usize,
        allow_partial_clip,
    )?;
    Ok(frame)
}

/// Strictly supported output formats for display capture and studio
/// compositor export. Any extension not listed here is refused upfront so
/// container/format spoofing never occurs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureOutputFormat {
    Png,
    Bmp,
    Ppm,
    Jpeg,
    Mp4,
    Mov,
}

impl CaptureOutputFormat {
    /// Resolve the output format strictly from the file extension.
    pub fn from_path(path: &Path) -> R<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "png" => Ok(Self::Png),
            "bmp" => Ok(Self::Bmp),
            "ppm" => Ok(Self::Ppm),
            "jpg" | "jpeg" => Ok(Self::Jpeg),
            "mp4" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "" => Err(format!(
                "Capture output {} must carry a supported extension (.png, .bmp, .ppm, .jpg, .jpeg, .mp4, or .mov)",
                path.display()
            )),
            other => Err(format!(
                "Unsupported capture output extension '.{other}' for {}: supported formats are .png, .bmp, .ppm, .jpg, .jpeg, .mp4, and .mov",
                path.display()
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Bmp => "bmp",
            Self::Ppm => "ppm",
            Self::Jpeg => "jpeg",
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
        }
    }

    pub fn is_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }
}

/// Validate exact output geometry before opening or publishing an export.
pub fn validate_still(
    format: CaptureOutputFormat,
    width: u32,
    height: u32,
    depth: u8,
    transparent: bool,
) -> R<()> {
    if width == 0 || height == 0 {
        return Err("Output dimensions must be positive".into());
    }
    let depth_ok = match format {
        CaptureOutputFormat::Png | CaptureOutputFormat::Ppm => matches!(depth, 8 | 16),
        CaptureOutputFormat::Bmp | CaptureOutputFormat::Jpeg => depth == 8,
        CaptureOutputFormat::Mp4 => matches!(depth, 8 | 10),
        CaptureOutputFormat::Mov => matches!(depth, 8 | 10 | 16),
    };
    if !depth_ok {
        return Err(format!(
            "The requested format ({}) does not support {depth}-bit output",
            format.name()
        ));
    }
    let alpha_ok = format == CaptureOutputFormat::Png
        || (format == CaptureOutputFormat::Mov && depth == 16);
    if transparent && !alpha_ok {
        return Err("Transparency requires PNG output or 16-bit QuickTime MOV (b64a)".into());
    }
    match format {
        CaptureOutputFormat::Jpeg if width > u16::MAX as u32 || height > u16::MAX as u32 => {
            Err("JPEG dimensions exceed the format limit".into())
        }
        CaptureOutputFormat::Mp4 | CaptureOutputFormat::Mov
            if width < 16
                || height < 16
                || width % 2 != 0
                || height % 2 != 0
                || width > u16::MAX as u32
                || height > u16::MAX as u32 =>
        {
            Err("MP4/MOV requires even dimensions between 16 and 65534".into())
        }
        CaptureOutputFormat::Bmp => {
            let stride = u64::from(width)
                .checked_mul(3)
                .and_then(|n| n.checked_add(3))
                .map(|n| n & !3)
                .ok_or("BMP row size overflow")?;
            let bytes = stride
                .checked_mul(u64::from(height))
                .and_then(|n| n.checked_add(54))
                .ok_or("BMP size overflow")?;
            if width > i32::MAX as u32 || height > i32::MAX as u32 || bytes > u32::MAX as u64 {
                Err("BMP dimensions exceed the format limit".into())
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}

fn still_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Encode straight, normalized RGBA pixels into a caller-owned exclusive staging file.
pub fn encode_still(
    path: &Path,
    mut file: std::fs::File,
    format: CaptureOutputFormat,
    width: u32,
    height: u32,
    depth: u8,
    transparent: bool,
    pixels: &[[f32; 4]],
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    use std::io::Write;
    validate_still(format, width, height, depth, transparent)?;
    if CaptureOutputFormat::from_path(path)? != format {
        return Err("Output extension and format disagree".into());
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("Output dimensions overflow")?;
    if pixels.len() != count {
        return Err("Output pixel count does not match dimensions".into());
    }
    check()?;
    match format {
        CaptureOutputFormat::Png => crate::snapshot_png::write_rgba(
            &mut file,
            width,
            height,
            depth,
            transparent,
            pixels,
            check,
        )?,
        CaptureOutputFormat::Ppm | CaptureOutputFormat::Bmp => {
            let mut file = std::io::BufWriter::new(&mut file);
            if format == CaptureOutputFormat::Ppm {
                write!(
                    file,
                    "P6\n{width} {height}\n{}\n",
                    if depth == 16 { 65535 } else { 255 }
                )
                .map_err(|e| e.to_string())?;
            } else {
                let stride = ((width as u64 * 3 + 3) & !3) as u32;
                let image_size = stride as u64 * height as u64;
                file.write_all(b"BM").map_err(|e| e.to_string())?;
                file.write_all(&((54 + image_size) as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&[0; 4]).map_err(|e| e.to_string())?;
                file.write_all(&54u32.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&40u32.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&(width as i32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&(height as i32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&1u16.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&24u16.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&0u32.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&(image_size as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                file.write_all(&[0; 16]).map_err(|e| e.to_string())?;
            }
            let pad = if format == CaptureOutputFormat::Bmp {
                (4 - width as usize * 3 % 4) % 4
            } else {
                0
            };
            for row in 0..height as usize {
                check()?;
                let y = if format == CaptureOutputFormat::Bmp {
                    height as usize - 1 - row
                } else {
                    row
                };
                for p in &pixels[y * width as usize..(y + 1) * width as usize] {
                    if format == CaptureOutputFormat::Bmp {
                        file.write_all(&[still_byte(p[2]), still_byte(p[1]), still_byte(p[0])])
                            .map_err(|e| e.to_string())?;
                    } else if depth == 8 {
                        file.write_all(&[still_byte(p[0]), still_byte(p[1]), still_byte(p[2])])
                            .map_err(|e| e.to_string())?;
                    } else {
                        for &v in &p[..3] {
                            file.write_all(
                                &((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes(),
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                }
                if pad != 0 {
                    file.write_all(&[0; 3][..pad]).map_err(|e| e.to_string())?;
                }
            }
            file.flush().map_err(|e| e.to_string())?;
        }
        CaptureOutputFormat::Jpeg | CaptureOutputFormat::Mp4 | CaptureOutputFormat::Mov => {
            if format.is_video() {
                let mut opts = CompositorVideoEncodeOptions::from_registry_defaults();
                opts.bit_depth = depth;
                if format == CaptureOutputFormat::Mov && depth == 16 {
                    opts.codec = "b64a".into();
                    opts.rate_control = "lossless".into();
                    opts.passes = 1;
                    opts.keyframe_interval = 1;
                    opts.b_frames = 0;
                    opts.bitrate_kbps = 0;
                    opts.max_bitrate_kbps = None;
                    opts.qp = None;
                    opts.profile = "mezzanine".into();
                } else if depth == 10 {
                    opts.codec = "hevc_intra".into();
                    opts.rate_control = "lossless".into();
                    opts.passes = 1;
                    opts.keyframe_interval = 1;
                    opts.b_frames = 0;
                    opts.bitrate_kbps = 0;
                    opts.max_bitrate_kbps = None;
                    opts.qp = None;
                    opts.profile = "main10".into();
                } else if matches!(opts.codec.as_str(), "hevc" | "hevc_intra") {
                    if opts.codec == "hevc_intra" {
                        opts.rate_control = "lossless".into();
                        opts.passes = 1;
                        opts.keyframe_interval = 1;
                        opts.b_frames = 0;
                        opts.bitrate_kbps = 0;
                        opts.max_bitrate_kbps = None;
                        opts.qp = None;
                    }
                    opts.profile = "main".into();
                } else if opts.profile == "main" {
                    opts.profile = "high".into();
                }
                encode_compositor_video(
                    path,
                    file,
                    format,
                    width,
                    height,
                    &[pixels],
                    &opts,
                    check,
                )?;
                return Ok(());
            }
            let bytes = count.checked_mul(4).ok_or("Frame allocation overflow")?;
            let mut bgra = Vec::new();
            bgra.try_reserve_exact(bytes)
                .map_err(|e| format!("Frame allocation failed: {e}"))?;
            for row in pixels.chunks(width as usize) {
                check()?;
                for p in row {
                    bgra.extend_from_slice(&[
                        still_byte(p[2]),
                        still_byte(p[1]),
                        still_byte(p[0]),
                        255,
                    ]);
                }
            }
            let frame = GrabbedFrame {
                width,
                height,
                bgra,
            };
            let encoded = encode_jpeg(&frame, check)?;
            check()?;
            file.write_all(&encoded).map_err(|e| e.to_string())?;
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Ingest-ready video encoding & audio resynchronization for studio compositor
// ---------------------------------------------------------------------------

/// Audio resynchronization request applied losslessly to an encoded MP4/MOV.
#[derive(Clone, Debug)]
pub struct CompositorAudioResync {
    /// Signed audio shift in milliseconds (+ms delays audio, -ms advances audio).
    pub offset_ms: i64,
    /// Lossless video clock speed multiplier (e.g. `1.001` for 24.000 -> 23.976 fps).
    pub video_speed_ratio: f64,
    /// Optional reference soundtrack (`.wav`, `.mp4`, `.ac3`, `.mpg`/`.vob`) for
    /// GCC-PHAT waveform cross-correlation auto-resync.
    pub reference_audio: Option<PathBuf>,
}

impl Default for CompositorAudioResync {
    fn default() -> Self {
        Self {
            offset_ms: 0,
            video_speed_ratio: 1.0,
            reference_audio: None,
        }
    }
}

/// One audio track input attached to a compositor video export.
#[derive(Clone, Debug)]
pub struct CompositorAudioTrackInput {
    pub name: String,
    pub language: [u8; 3],
    pub path: Option<PathBuf>,
    pub samples_f32: Option<Vec<f32>>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Full ingest-ready video export settings consumed by the studio compositor.
#[derive(Clone, Debug)]
pub struct CompositorVideoEncodeOptions {
    pub codec: String,
    pub bit_depth: u8,
    pub rate_control: String,
    pub passes: u8,
    pub bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub qp: Option<u8>,
    pub fps_num: u32,
    pub fps_den: u32,
    pub cfr: bool,
    /// Per-frame display durations in milliseconds for genuine VFR (`cfr = false`)
    /// exports written into the MP4/MOV `stts` table.
    pub frame_durations_ms: Vec<u32>,
    pub keyframe_interval: u32,
    pub b_frames: u8,
    pub profile: String,
    pub color_space: String,
    pub full_range: bool,
    pub audio_bitrate_kbps: u32,
    pub audio_tracks: Vec<CompositorAudioTrackInput>,
    pub audio_resync: Option<CompositorAudioResync>,
}

impl Default for CompositorVideoEncodeOptions {
    fn default() -> Self {
        Self {
            codec: "h264".into(),
            bit_depth: 8,
            rate_control: "vbr".into(),
            passes: 1,
            bitrate_kbps: 8_000,
            max_bitrate_kbps: Some(12_000),
            qp: Some(18),
            fps_num: 30,
            fps_den: 1,
            cfr: true,
            frame_durations_ms: Vec::new(),
            keyframe_interval: 60,
            b_frames: 0,
            profile: "high".into(),
            color_space: "bt709".into(),
            full_range: false,
            audio_bitrate_kbps: 192,
            audio_tracks: Vec::new(),
            audio_resync: None,
        }
    }
}

impl CompositorVideoEncodeOptions {
    /// Seed defaults from the product's active `SettingsRegistry` so persisted
    /// capture/output settings automatically drive compositor video exports.
    pub fn from_registry_defaults() -> Self {
        let mut opts = Self::default();
        let Ok(reg) = crate::engine_cli::runtime_settings() else {
            return opts;
        };
        if let Ok(enc) = reg.get_text("output.video_encoder") {
            let norm = enc.trim().to_ascii_lowercase();
            if matches!(
                norm.as_str(),
                "h264" | "h264_intra" | "hevc" | "hevc_intra" | "avc"
            ) {
                opts.codec = if norm == "avc" { "h264".into() } else { norm };
            }
        }
        if let Ok(rc) = reg.get_text("output.rate_control") {
            let norm = rc.trim().to_ascii_lowercase();
            if matches!(norm.as_str(), "vbr" | "cbr" | "cqp" | "crf" | "lossless") {
                opts.rate_control = norm;
            }
        }
        if let Ok(br) = reg.get_int("output.video_bitrate_kbps") {
            if br > 0 {
                opts.bitrate_kbps = br as u32;
                opts.max_bitrate_kbps = Some(opts.bitrate_kbps.saturating_add(opts.bitrate_kbps / 2));
            }
        }
        if let Ok(max_br) = reg.get_int("output.video_max_bitrate_kbps") {
            if max_br > 0 {
                opts.max_bitrate_kbps = Some((max_br as u32).max(opts.bitrate_kbps));
            }
        }
        if let Ok(qp) = reg.get_int("output.qp_crf") {
            opts.qp = Some(qp.clamp(0, 51) as u8);
        }
        if let Ok(mp) = reg.get_text("output.multipass") {
            if matches!(
                mp.trim().to_ascii_lowercase().as_str(),
                "quarter_res" | "full_res" | "two_pass" | "2pass" | "2"
            ) && matches!(opts.rate_control.as_str(), "vbr" | "cbr")
                && matches!(
                    opts.codec.as_str(),
                    "h264" | "h264_intra" | "hevc" | "hevc_intra"
                )
            {
                opts.passes = 2;
            }
        }
        if let Ok(num) = reg.get_int("video.fps_num") {
            let den = reg.get_int("video.fps_den").unwrap_or(1).max(1) as u32;
            if let Ok(num) = u32::try_from(num) {
                if num > 0 {
                    opts.fps_num = num;
                    opts.fps_den = den;
                }
            }
        }
        let rounded_fps = opts.rounded_fps();
        if let Ok(kf_sec) = reg.get_int("output.keyframe_interval_sec") {
            if kf_sec > 0 {
                opts.keyframe_interval = (kf_sec as u32).saturating_mul(rounded_fps).max(1);
            }
        }
        if let Ok(bf) = reg.get_int("output.bframes") {
            opts.b_frames = bf.clamp(0, 3) as u8;
        }
        if let Ok(prof) = reg.get_text("output.profile") {
            let norm = prof.trim().to_ascii_lowercase();
            if matches!(
                norm.as_str(),
                "baseline" | "main" | "main10" | "high" | "mezzanine"
            ) {
                opts.profile = norm;
            }
        }
        if let Ok(cs) = reg.get_text("video.color_space") {
            opts.color_space = match cs.trim().to_ascii_lowercase().as_str() {
                "rec601" | "bt601" => "bt601".into(),
                "rec2020_pq" | "bt2020_pq" => "bt2020_pq".into(),
                "rec2020_hlg" | "bt2020_hlg" => "bt2020_hlg".into(),
                _ => "bt709".into(),
            };
        }
        if let Ok(range) = reg.get_text("video.color_range") {
            opts.full_range = range.trim().eq_ignore_ascii_case("full");
        }
        if let Ok(abr) = reg.get_int("output.audio_bitrate_kbps") {
            if abr > 0 {
                opts.audio_bitrate_kbps = (abr as u32).clamp(64, 512);
            }
        }
        opts
    }

    pub fn rounded_fps(&self) -> u32 {
        let den = u64::from(self.fps_den.max(1));
        ((u64::from(self.fps_num.max(1)) + den / 2) / den).max(1) as u32
    }

    pub fn is_intraframe_mezzanine(&self) -> bool {
        matches!(self.codec.as_str(), "h264_intra" | "hevc_intra" | "b64a")
            || self.profile.eq_ignore_ascii_case("mezzanine")
            || self.keyframe_interval == 1
    }

    #[allow(dead_code)]
    pub fn validate(&self) -> R<()> {
        self.validate_for_format(CaptureOutputFormat::Mov)
    }

    /// Validate that every accepted control is genuinely executed by the
    /// selected codec, bit depth, container, and timing path (no ignored or
    /// silently downgraded controls).
    pub fn validate_for_format(&self, format: CaptureOutputFormat) -> R<()> {
        if !format.is_video() {
            return Err("Video encoding requires MP4 or MOV output".into());
        }
        if !matches!(
            self.codec.as_str(),
            "h264" | "h264_intra" | "hevc" | "hevc_intra" | "b64a"
        ) {
            return Err(format!(
                "Unsupported video codec {:?}; expected h264, h264_intra, hevc, hevc_intra, or b64a",
                self.codec
            ));
        }
        if !matches!(
            self.rate_control.as_str(),
            "vbr" | "cbr" | "cqp" | "crf" | "lossless"
        ) {
            return Err(format!(
                "Unsupported rate_control {:?}; expected vbr, cbr, cqp, crf, or lossless",
                self.rate_control
            ));
        }
        if !matches!(self.passes, 1 | 2) {
            return Err("Encode passes must be 1 or 2".into());
        }
        if self.fps_num == 0 || self.fps_den == 0 {
            return Err("Frame rate numerator and denominator must be positive".into());
        }
        if let Ok(registry) = crate::engine_cli::runtime_settings() {
            if let Ok(limit) = registry.get_int("video.fps_limit") {
                if limit > 0 && !crate::memory_budget::shared_policy().mode.is_yolo()
                    && !rate_within_limit(self.fps_num, self.fps_den, limit as u64) {
                    return Err(format!("Frame rate exceeds configured {limit} fps limit"));
                }
            }
        }
        if self.keyframe_interval == 0 {
            return Err("keyframe_interval must be positive".into());
        }
        if self.b_frames > 3 {
            return Err("b_frames must be between 0 and 3".into());
        }
        if !matches!(
            self.color_space.as_str(),
            "bt709" | "bt601" | "bt2020_pq" | "bt2020_hlg"
        ) {
            return Err(format!(
                "Unsupported color_space {:?}; expected bt709, bt601, bt2020_pq, or bt2020_hlg",
                self.color_space
            ));
        }

        // Strict CFR/VFR timing validation so `cfr=false` never silently writes CFR.
        if self.cfr {
            if let Some(&first) = self.frame_durations_ms.first() {
                if first == 0 || self.frame_durations_ms.iter().any(|&d| d != first) {
                    return Err("Varying frame_durations_ms requires cfr=false".into());
                }
            }
        } else {
            if self.frame_durations_ms.is_empty() {
                return Err(
                    "VFR export (cfr=false) requires explicit frame_durations_ms with one positive millisecond duration per frame"
                        .into(),
                );
            }
            if self.frame_durations_ms.iter().any(|&d| d == 0) {
                return Err("Every frame_durations_ms entry must be positive".into());
            }
            if self.b_frames > 0 {
                return Err(
                    "VFR export (cfr=false) requires b_frames=0 so per-frame stts durations match display order"
                        .into(),
                );
            }
        }

        match self.codec.as_str() {
            "b64a" => {
                if format != CaptureOutputFormat::Mov {
                    return Err(
                        "16-bit uncompressed ARGB (b64a) requires QuickTime .mov output".into(),
                    );
                }
                if self.bit_depth != 16 {
                    return Err(format!(
                        "Codec b64a requires bit_depth=16, got {}",
                        self.bit_depth
                    ));
                }
                if self.rate_control != "lossless" {
                    return Err(format!(
                        "Codec b64a is uncompressed lossless mezzanine; rate_control {:?} is not supported (use 'lossless')",
                        self.rate_control
                    ));
                }
                if self.passes != 1
                    || self.keyframe_interval != 1
                    || self.b_frames != 0
                    || self.bitrate_kbps != 0
                    || self.max_bitrate_kbps.is_some()
                    || self.qp.is_some()
                {
                    return Err(
                        "Codec b64a is lossless all-intra uncompressed 16-bit ARGB (passes=1, keyframe_interval=1, b_frames=0, no bitrate/QP override)"
                            .into(),
                    );
                }
                if !matches!(self.profile.as_str(), "mezzanine" | "high") {
                    return Err(format!(
                        "Unsupported profile {:?} for b64a; expected mezzanine",
                        self.profile
                    ));
                }
            }
            "hevc" | "hevc_intra" => {
                if !matches!(self.bit_depth, 8 | 10) {
                    return Err(format!(
                        "Owned HEVC supports 8-bit Main or 10-bit Main 10, not {}-bit (use QuickTime .mov b64a for 16-bit)",
                        self.bit_depth
                    ));
                }
                match (self.bit_depth, self.profile.as_str()) {
                    (8, "main" | "mezzanine") | (10, "main10" | "mezzanine") => {}
                    (8, other) => {
                        return Err(format!(
                            "8-bit HEVC supports profile 'main' or 'mezzanine', not {other:?}"
                        ));
                    }
                    (10, other) => {
                        return Err(format!(
                            "10-bit HEVC supports profile 'main10' or 'mezzanine', not {other:?}"
                        ));
                    }
                    _ => unreachable!(),
                }
                let all_intra = self.codec == "hevc_intra"
                    || self.profile.eq_ignore_ascii_case("mezzanine")
                    || self.rate_control == "lossless"
                    || self.keyframe_interval == 1;
                if self.codec == "hevc_intra" && self.keyframe_interval != 1 {
                    return Err(format!(
                        "All-intra codec 'hevc_intra' requires keyframe_interval=1, got {}",
                        self.keyframe_interval
                    ));
                }
                if all_intra && self.b_frames > 0 {
                    return Err(format!(
                        "All-intra/lossless HEVC does not support B-frames (b_frames must be 0, got {})",
                        self.b_frames
                    ));
                }
                if self.rate_control == "lossless" {
                    if self.passes != 1 {
                        return Err(
                            "Two-pass encoding requires vbr or cbr rate_control, not \"lossless\""
                                .into(),
                        );
                    }
                    if self.keyframe_interval != 1 {
                        return Err(format!(
                            "Lossless HEVC PCM export emits all-intra IDR frames (keyframe_interval=1); keyframe_interval={} is unsupported for lossless HEVC",
                            self.keyframe_interval
                        ));
                    }
                    if self.bitrate_kbps != 0
                        || self.max_bitrate_kbps.is_some()
                        || self.qp.is_some()
                    {
                        return Err(
                            "Lossless HEVC PCM export does not consume bitrate_kbps, max_bitrate_kbps, qp, or crf; omit them or choose vbr/cbr/cqp/crf"
                                .into(),
                        );
                    }
                } else {
                    if self.passes == 2 && !matches!(self.rate_control.as_str(), "vbr" | "cbr") {
                        return Err(format!(
                            "Two-pass encoding requires vbr or cbr rate_control, not {:?}",
                            self.rate_control
                        ));
                    }
                    if matches!(self.rate_control.as_str(), "vbr" | "cbr") && self.bitrate_kbps == 0
                    {
                        return Err(
                            "bitrate_kbps must be positive for vbr/cbr rate control".into(),
                        );
                    }
                    if let Some(max_br) = self.max_bitrate_kbps {
                        if max_br == 0 {
                            return Err("max_bitrate_kbps must be positive".into());
                        }
                        if matches!(self.rate_control.as_str(), "vbr" | "cbr")
                            && max_br < self.bitrate_kbps
                        {
                            return Err(format!(
                                "max_bitrate_kbps ({max_br}) must be greater than or equal to bitrate_kbps ({})",
                                self.bitrate_kbps
                            ));
                        }
                    }
                    if let Some(q) = self.qp {
                        if q > 51 {
                            return Err(format!("qp/crf value {q} must be between 0 and 51"));
                        }
                    }
                }
            }
            _ => {
                // H.264 / H.264 All-Intra
                if self.bit_depth != 8 {
                    return Err(format!(
                        "Owned H.264 supports 8-bit output only, not {}-bit (use codec='hevc_intra' with bit_depth=10 or QuickTime .mov codec='b64a' with bit_depth=16)",
                        self.bit_depth
                    ));
                }
                if !matches!(self.profile.as_str(), "baseline" | "high" | "mezzanine") {
                    return Err(format!(
                        "Owned H.264 supports profile 'baseline' (CAVLC, profile_idc=66) and 'high'/'mezzanine' (CABAC+8x8, profile_idc=100), not {:?}",
                        self.profile
                    ));
                }
                if self.profile == "baseline" && self.b_frames > 0 {
                    return Err("H.264 Baseline profile does not support B-frames (b_frames must be 0)".into());
                }
                if self.passes == 2 && !matches!(self.rate_control.as_str(), "vbr" | "cbr") {
                    return Err(format!(
                        "Two-pass encoding requires vbr or cbr rate_control, not {:?}",
                        self.rate_control
                    ));
                }
                if matches!(self.rate_control.as_str(), "vbr" | "cbr") && self.bitrate_kbps == 0 {
                    return Err("bitrate_kbps must be positive for vbr/cbr rate control".into());
                }
                if let Some(max_br) = self.max_bitrate_kbps {
                    if max_br == 0 {
                        return Err("max_bitrate_kbps must be positive".into());
                    }
                    if matches!(self.rate_control.as_str(), "vbr" | "cbr")
                        && max_br < self.bitrate_kbps
                    {
                        return Err(format!(
                            "max_bitrate_kbps ({max_br}) must be greater than or equal to bitrate_kbps ({})",
                            self.bitrate_kbps
                        ));
                    }
                }
                if let Some(q) = self.qp {
                    if q > 51 {
                        return Err(format!("qp/crf value {q} must be between 0 and 51"));
                    }
                }
            }
        }

        if let Some(ref resync) = self.audio_resync {
            if !resync.video_speed_ratio.is_finite()
                || !(0.5..=2.0).contains(&resync.video_speed_ratio)
            {
                return Err("audio_resync.video_speed_ratio must be between 0.5 and 2.0".into());
            }
            if self.audio_tracks.is_empty() {
                return Err("audio_resync requires at least one audio track".into());
            }
        }
        Ok(())
    }

    fn color_nclx(&self) -> (u16, u16, u16) {
        match self.color_space.as_str() {
            "bt601" => (6, 6, 6),
            "bt2020_pq" => (9, 16, 9),
            "bt2020_hlg" => (9, 18, 9),
            _ => (1, 1, 1),
        }
    }
}

fn rate_within_limit(numerator: u32, denominator: u32, limit: u64) -> bool {
    limit == 0 || u128::from(numerator) <= u128::from(limit) * u128::from(denominator)
}

/// Truthful measured receipt produced by `encode_compositor_video` after
/// probing the written MP4/MOV sample tables, codec headers, and bitrate windows.
#[derive(Clone, Debug)]
pub struct CompositorEncodeReceipt {
    pub container: &'static str,
    pub codec: String,
    pub measured_fourcc: String,
    pub measured_profile: String,
    pub measured_bit_depth: u8,
    pub pixel_format: &'static str,
    pub mezzanine_intraframe: bool,
    pub rate_control: String,
    pub passes: u8,
    pub pass1_analyzed_frames: usize,
    pub target_bitrate_kbps: Option<u32>,
    pub max_bitrate_kbps: Option<u32>,
    pub actual_avg_bitrate_kbps: u32,
    pub peak_bitrate_kbps: u32,
    pub window_1s_max_bitrate_kbps: u32,
    pub qp_or_crf: Option<u8>,
    pub qp_min_used: Option<u8>,
    pub qp_max_used: Option<u8>,
    pub qp_avg_used: Option<f64>,
    pub fps_num: u32,
    pub fps_den: u32,
    pub cfr: bool,
    pub measured_timescale: u32,
    pub measured_min_sample_delta: u32,
    pub measured_max_sample_delta: u32,
    pub measured_distinct_sample_deltas: usize,
    pub keyframe_interval: u32,
    pub b_frames: u8,
    pub profile: String,
    pub color_space: String,
    pub full_range: bool,
    pub frames_encoded: usize,
    pub idr_frames: usize,
    pub p_frames_encoded: usize,
    pub b_frames_encoded: usize,
    pub total_video_bytes: u64,
    pub audio_tracks: usize,
    pub audio_resync: Option<serde_json::Value>,
}

impl CompositorEncodeReceipt {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "container": self.container,
            "codec": self.codec,
            "measured_fourcc": self.measured_fourcc,
            "measured_profile": self.measured_profile,
            "measured_bit_depth": self.measured_bit_depth,
            "pixel_format": self.pixel_format,
            "mezzanine_intraframe": self.mezzanine_intraframe,
            "rate_control": self.rate_control,
            "passes": self.passes,
            "pass1_analyzed_frames": self.pass1_analyzed_frames,
            "target_bitrate_kbps": self.target_bitrate_kbps,
            "max_bitrate_kbps": self.max_bitrate_kbps,
            "actual_avg_bitrate_kbps": self.actual_avg_bitrate_kbps,
            "peak_bitrate_kbps": self.peak_bitrate_kbps,
            "window_1s_max_bitrate_kbps": self.window_1s_max_bitrate_kbps,
            "qp_or_crf": self.qp_or_crf,
            "qp_min_used": self.qp_min_used,
            "qp_max_used": self.qp_max_used,
            "qp_avg_used": self.qp_avg_used,
            "fps_num": self.fps_num,
            "fps_den": self.fps_den,
            "cfr": self.cfr,
            "measured_timescale": self.measured_timescale,
            "measured_min_sample_delta": self.measured_min_sample_delta,
            "measured_max_sample_delta": self.measured_max_sample_delta,
            "measured_distinct_sample_deltas": self.measured_distinct_sample_deltas,
            "keyframe_interval": self.keyframe_interval,
            "b_frames": self.b_frames,
            "profile": self.profile,
            "color_space": self.color_space,
            "full_range": self.full_range,
            "frames_encoded": self.frames_encoded,
            "idr_frames": self.idr_frames,
            "p_frames_encoded": self.p_frames_encoded,
            "b_frames_encoded": self.b_frames_encoded,
            "total_video_bytes": self.total_video_bytes,
            "audio_tracks": self.audio_tracks,
            "audio_resync": self.audio_resync,
        })
    }
}

fn read_wav_f32(path: &Path) -> R<(u32, u16, Vec<f32>)> {
    let data = std::fs::read(path)
        .map_err(|e| format!("Cannot read WAV audio {}: {e}", path.display()))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(format!("{}: not a valid RIFF WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut fmt_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut pcm_data: Option<&[u8]> = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        pos += 8;
        if pos + size > data.len() {
            return Err(format!("{}: WAV chunk is truncated", path.display()));
        }
        let body = &data[pos..pos + size];
        if id == b"fmt " && body.len() >= 16 {
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            if fmt_tag == 0xFFFE && body.len() >= 40 {
                // WAVE_FORMAT_EXTENSIBLE: inspect subformat GUID first 2 bytes.
                fmt_tag = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            pcm_data = Some(body);
        }
        pos += size + (size & 1);
    }
    let raw = pcm_data.ok_or_else(|| format!("{}: WAV missing data chunk", path.display()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(format!("{}: WAV missing fmt chunk", path.display()));
    }
    let samples: Vec<f32> = match (fmt_tag, bits_per_sample) {
        (1, 8) => raw.iter().map(|&b| (f32::from(b) - 128.0) / 128.0).collect(),
        (1, 16) => raw
            .chunks_exact(2)
            .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0).clamp(-1.0, 1.0))
            .collect(),
        (1, 24) => raw
            .chunks_exact(3)
            .map(|c| {
                let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
                (v as f32 / 8_388_608.0).clamp(-1.0, 1.0)
            })
            .collect(),
        (1, 32) => raw
            .chunks_exact(4)
            .map(|c| {
                (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
                    .clamp(-1.0, 1.0)
            })
            .collect(),
        (3, 32) => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
            .collect(),
        _ => {
            return Err(format!(
                "{}: unsupported WAV format tag {fmt_tag} ({bits_per_sample}-bit)",
                path.display()
            ));
        }
    };
    if samples.is_empty() {
        return Err(format!("{}: WAV carries zero audio samples", path.display()));
    }
    Ok((sample_rate.max(8_000), channels.clamp(1, 6), samples))
}

fn load_audio_track_f32(track: &CompositorAudioTrackInput) -> R<(u32, u16, std::borrow::Cow<'_, [f32]>)> {
    if let Some(ref samples) = track.samples_f32 {
        if samples.is_empty() {
            return Err(format!("Audio track {:?} holds no samples", track.name));
        }
        return Ok((track.sample_rate.max(8_000), track.channels.clamp(1, 6), std::borrow::Cow::Borrowed(samples)));
    }
    let path = track
        .path
        .as_deref()
        .ok_or_else(|| format!("Audio track {:?} names no source path or samples", track.name))?;
    read_wav_f32(path).map(|(rate, channels, samples)| (rate, channels, std::borrow::Cow::Owned(samples)))
}

fn yuv_matrix_kr_kb(color_space: &str) -> (f64, f64) {
    match color_space {
        "bt601" => (0.299, 0.114),
        "bt2020_pq" | "bt2020_hlg" => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    }
}

fn plane_buffer<T: Default + Clone>(count: usize) -> R<Vec<T>> {
    let mut plane = Vec::new();
    plane.try_reserve_exact(count)
        .map_err(|e| format!("Cannot allocate video plane: {e}"))?;
    plane.resize(count, T::default());
    Ok(plane)
}

fn widen_plane(samples: &[u8]) -> R<Vec<u16>> {
    let mut plane = plane_buffer(samples.len())?;
    for (dst, src) in plane.iter_mut().zip(samples) {
        *dst = u16::from(*src);
    }
    Ok(plane)
}

/// Convert normalized `f32` RGBA directly to 8-bit planar YUV 4:2:0 using the
/// exact colour space matrix and limited/full range without intermediate RGB8
/// double-rounding.
fn rgba_f32_to_yuv420p8(
    pixels: &[[f32; 4]],
    width: usize,
    height: usize,
    color_space: &str,
    full_range: bool,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let (kr, kb) = yuv_matrix_kr_kb(color_space);
    let kg = 1.0 - kr - kb;
    let cw = width / 2;
    let ch = height / 2;
    let mut y = plane_buffer(width * height)?;
    let mut cb = plane_buffer(cw * ch)?;
    let mut cr = plane_buffer(cw * ch)?;
    let (y_off, y_scale, y_lo, y_hi) = if full_range {
        (0.0, 255.0, 0.0, 255.0)
    } else {
        (16.0, 219.0, 16.0, 235.0)
    };
    let (c_scale, c_lo, c_hi) = if full_range {
        (255.0, 0.0, 255.0)
    } else {
        (224.0, 16.0, 240.0)
    };
    for cy in 0..ch {
        let r0 = cy * 2;
        let r1 = r0 + 1;
        for cx in 0..cw {
            let c0 = cx * 2;
            let mut cb_sum = 0.0f64;
            let mut cr_sum = 0.0f64;
            for (row, col) in [(r0, c0), (r0, c0 + 1), (r1, c0), (r1, c0 + 1)] {
                let px = pixels[row * width + col];
                let r = f64::from(px[0].clamp(0.0, 1.0));
                let g = f64::from(px[1].clamp(0.0, 1.0));
                let b = f64::from(px[2].clamp(0.0, 1.0));
                let luma = kr * r + kg * g + kb * b;
                y[row * width + col] = (y_off + y_scale * luma).round().clamp(y_lo, y_hi) as u8;
                cb_sum += (b - luma) / (2.0 * (1.0 - kb));
                cr_sum += (r - luma) / (2.0 * (1.0 - kr));
            }
            cb[cy * cw + cx] = (128.0 + c_scale * (cb_sum * 0.25))
                .round()
                .clamp(c_lo, c_hi) as u8;
            cr[cy * cw + cx] = (128.0 + c_scale * (cr_sum * 0.25))
                .round()
                .clamp(c_lo, c_hi) as u8;
        }
    }
    Ok((y, cb, cr))
}

/// Convert normalized `f32` RGBA directly to 10-bit planar YUV 4:2:0 (`[0..=1023]`)
/// with zero 8-bit quantization, preserving full 10-bit precision for HEVC Main 10.
fn rgba_f32_to_yuv420p10(
    pixels: &[[f32; 4]],
    width: usize,
    height: usize,
    color_space: &str,
    full_range: bool,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    let (kr, kb) = yuv_matrix_kr_kb(color_space);
    let kg = 1.0 - kr - kb;
    let cw = width / 2;
    let ch = height / 2;
    let mut y = plane_buffer(width * height)?;
    let mut cb = plane_buffer(cw * ch)?;
    let mut cr = plane_buffer(cw * ch)?;
    let (y_off, y_scale, y_lo, y_hi) = if full_range {
        (0.0, 1023.0, 0.0, 1023.0)
    } else {
        (64.0, 876.0, 64.0, 940.0)
    };
    let (c_scale, c_lo, c_hi) = if full_range {
        (1023.0, 0.0, 1023.0)
    } else {
        (896.0, 64.0, 960.0)
    };
    for cy in 0..ch {
        let r0 = cy * 2;
        let r1 = r0 + 1;
        for cx in 0..cw {
            let c0 = cx * 2;
            let mut cb_sum = 0.0f64;
            let mut cr_sum = 0.0f64;
            for (row, col) in [(r0, c0), (r0, c0 + 1), (r1, c0), (r1, c0 + 1)] {
                let px = pixels[row * width + col];
                let r = f64::from(px[0].clamp(0.0, 1.0));
                let g = f64::from(px[1].clamp(0.0, 1.0));
                let b = f64::from(px[2].clamp(0.0, 1.0));
                let luma = kr * r + kg * g + kb * b;
                y[row * width + col] = (y_off + y_scale * luma).round().clamp(y_lo, y_hi) as u16;
                cb_sum += (b - luma) / (2.0 * (1.0 - kb));
                cr_sum += (r - luma) / (2.0 * (1.0 - kr));
            }
            cb[cy * cw + cx] = (512.0 + c_scale * (cb_sum * 0.25))
                .round()
                .clamp(c_lo, c_hi) as u16;
            cr[cy * cw + cx] = (512.0 + c_scale * (cr_sum * 0.25))
                .round()
                .clamp(c_lo, c_hi) as u16;
        }
    }
    Ok((y, cb, cr))
}

/// Convert normalized `f32` RGBA directly into Apple QuickTime `b64a`
/// (16-bit-per-channel big-endian ARGB, 64 bits/pixel, full 4:4:4:4 precision).
fn rgba_f32_to_b64a(pixels: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for p in pixels {
        let a = (p[3].clamp(0.0, 1.0) * 65535.0).round() as u16;
        let r = (p[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
        let g = (p[1].clamp(0.0, 1.0) * 65535.0).round() as u16;
        let b = (p[2].clamp(0.0, 1.0) * 65535.0).round() as u16;
        out.extend_from_slice(&a.to_be_bytes());
        out.extend_from_slice(&r.to_be_bytes());
        out.extend_from_slice(&g.to_be_bytes());
        out.extend_from_slice(&b.to_be_bytes());
    }
    out
}

/// Probe the finalized MP4/MOV file and measure real codec profile, bit depth,
/// frame durations, CFR/VFR conformance, sync frames, average/peak/1s-window
/// bitrates, and audio track count directly from the written container boxes.
fn probe_written_video_container(
    path: &Path,
) -> R<(
    String,
    String,
    u8,
    usize,
    usize,
    bool,
    u32,
    u32,
    u32,
    usize,
    u64,
    u32,
    u32,
    u32,
    bool,
    usize,
)> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let vtrack = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "Written video container holds no video track".to_owned())?;
    let audio_count = tracks.iter().filter(|t| t.is_audio()).count();

    let (measured_profile, measured_bit_depth) = match vtrack.codec.as_str() {
        "hvc1" | "hev1" => {
            let cfg = crate::hevc_av1::parse_hvcc(&vtrack.avcc_record)?;
            (
                cfg.profile_tier_level.profile_name().to_owned(),
                cfg.bit_depth_luma,
            )
        }
        "avc1" | "avc3" => {
            let pidc = vtrack.avcc_record.get(1).copied().unwrap_or(0);
            let prof = match pidc {
                66 => "baseline",
                77 => "main",
                100 => "high",
                _ => "unknown",
            };
            (prof.to_owned(), 8u8)
        }
        "b64a" => {
            let bpc = if vtrack.video_depth == 64 {
                16
            } else {
                (vtrack.video_depth / 4).max(8) as u8
            };
            ("uncompressed_argb16".to_owned(), bpc)
        }
        other => (other.to_owned(), 8u8),
    };

    let frames = vtrack.sizes.len();
    let idr_frames = if vtrack.sync_samples.is_empty() && vtrack.codec == "b64a" {
        frames
    } else {
        vtrack.sync_samples.len()
    };
    let has_ctts_bframes = vtrack.composition_offsets.iter().any(|&o| o != 0);
    let timescale = vtrack.timescale.max(1);
    let durations: Vec<u32> = if vtrack.sample_durations.len() == frames && !vtrack.sample_durations.is_empty() {
        vtrack.sample_durations.clone()
    } else {
        vec![vtrack.sample_delta.max(1); frames]
    };
    let mut unique_deltas = std::collections::BTreeSet::new();
    let mut min_delta = u32::MAX;
    let mut max_delta = 0u32;
    for &d in &durations {
        unique_deltas.insert(d);
        min_delta = min_delta.min(d);
        max_delta = max_delta.max(d);
    }
    if durations.is_empty() {
        min_delta = 0;
    }
    let measured_cfr = unique_deltas.len() <= 1;

    let total_bytes: u64 = vtrack.sizes.iter().map(|&s| u64::from(s)).sum();
    let total_ticks: u64 = durations.iter().map(|&d| u64::from(d)).sum::<u64>().max(1);
    let avg_kbps = ((u128::from(total_bytes) * 8 * u128::from(timescale))
        / (u128::from(total_ticks) * 1000))
        .min(u128::from(u32::MAX)) as u32;

    let mut peak_kbps = 0u32;
    for (&sz, &dur) in vtrack.sizes.iter().zip(durations.iter()) {
        let d = u128::from(dur.max(1));
        let inst = ((u128::from(sz) * 8 * u128::from(timescale)) / (d * 1000))
            .min(u128::from(u32::MAX)) as u32;
        peak_kbps = peak_kbps.max(inst);
    }

    // Sliding 1-second bitrate window over actual sample sizes and stts durations.
    let mut window_1s_max_kbps = 0u32;
    let mut start_idx = 0usize;
    let mut win_bytes = 0u64;
    let mut win_ticks = 0u64;
    let one_sec_ticks = u64::from(timescale);
    for end_idx in 0..frames {
        win_bytes = win_bytes.saturating_add(u64::from(vtrack.sizes[end_idx]));
        win_ticks = win_ticks.saturating_add(u64::from(durations[end_idx].max(1)));
        while start_idx < end_idx
            && win_ticks.saturating_sub(u64::from(durations[start_idx].max(1))) >= one_sec_ticks
        {
            win_bytes = win_bytes.saturating_sub(u64::from(vtrack.sizes[start_idx]));
            win_ticks = win_ticks.saturating_sub(u64::from(durations[start_idx].max(1)));
            start_idx += 1;
        }
        let denom_ticks = win_ticks.max(one_sec_ticks).max(1);
        let win_kbps = ((u128::from(win_bytes) * 8 * u128::from(timescale))
            / (u128::from(denom_ticks) * 1000))
            .min(u128::from(u32::MAX)) as u32;
        window_1s_max_kbps = window_1s_max_kbps.max(win_kbps);
    }

    Ok((
        vtrack.codec.clone(),
        measured_profile,
        measured_bit_depth,
        frames,
        idr_frames,
        measured_cfr,
        timescale,
        min_delta,
        max_delta,
        unique_deltas.len(),
        total_bytes,
        avg_kbps,
        peak_kbps,
        window_1s_max_kbps,
        has_ctts_bframes,
        audio_count,
    ))
}

/// Encode one or more normalized `f32` RGBA frames into an exclusive MP4 or
/// QuickTime MOV staging file with full VBR 1-pass/2-pass, CBR, CQP, CRF,
/// constant/variable frame rate, 8-bit/10-bit/16-bit edit-ready mezzanine
/// codecs, multi-track AAC audio, optional lossless / GCC-PHAT reference audio
/// resync, and container-probed measured receipts.
#[allow(clippy::too_many_arguments)]
pub fn encode_compositor_video(
    stage_path: &Path,
    file: std::fs::File,
    format: CaptureOutputFormat,
    width: u32,
    height: u32,
    frames_pixels: &[&[[f32; 4]]],
    options: &CompositorVideoEncodeOptions,
    check: &dyn Fn() -> R<()>,
) -> R<CompositorEncodeReceipt> {
    use crate::media_pipeline::{
        aac::AacEncoder,
        h264::{encode_two_pass_vbr, H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
    };
    use disc_library::media_pipeline::audio_sync::{
        auto_resync_mp4_from_reference, resync_mp4_audio, ResyncOptions,
    };
    if !format.is_video() {
        return Err("encode_compositor_video requires an MP4 or MOV output format".into());
    }
    validate_still(
        format,
        width,
        height,
        options.bit_depth,
        format == CaptureOutputFormat::Mov && options.bit_depth == 16,
    )?;
    options.validate_for_format(format)?;
    if frames_pixels.is_empty() {
        return Err("Video export requires at least one composited frame".into());
    }
    if !options.frame_durations_ms.is_empty()
        && options.frame_durations_ms.len() != frames_pixels.len()
    {
        return Err(format!(
            "frame_durations_ms length ({}) must match frame count ({})",
            options.frame_durations_ms.len(),
            frames_pixels.len()
        ));
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("Video dimensions overflow")?;
    for pixels in frames_pixels {
        if pixels.len() != count {
            return Err("Output pixel count does not match dimensions".into());
        }
    }
    let w = width as usize;
    let h = height as usize;
    // Both video encoders retain the converted planes for the entire clip.
    // HEVC stores even eight-bit input in sixteen-bit elements.
    let plane_bytes = match options.codec.as_str() {
        "b64a" => Some(0),
        "hevc" | "hevc_intra" => count.checked_mul(3),
        _ => count.checked_add(count / 2),
    }.ok_or("Video plane size overflow")?;
    let retained = plane_bytes.checked_add(std::mem::size_of::<[Vec<u8>; 3]>())
        .and_then(|bytes| bytes.checked_mul(frames_pixels.len()))
        .ok_or("Video frame storage overflow")?;
    let _plane_memory = disc_library::memory_budget::WorkingSet::reserve(retained)?;
    let rounded_fps = options.rounded_fps();
    let (primaries, transfer, matrix) = options.color_nclx();

    let topology = crate::media_pipeline::active_topology(false);
    let mut writer = Mp4Writer::create_with_file(
        stage_path,
        file,
        width,
        height,
        rounded_fps,
        &Default::default(),
        &[],
    )?;
    if format == CaptureOutputFormat::Mov {
        writer.set_brand(Mp4Brand::QuickTime);
    } else {
        writer.set_brand(Mp4Brand::Isom);
    }
    if !options.cfr {
        // VFR uses millisecond media clock so per-frame `frame_durations_ms`
        // entries map directly into ISO BMFF `stts` sample deltas.
        writer.set_picture_rate(1000, 1)?;
    } else {
        writer.set_picture_rate(options.fps_num, options.fps_den)?;
    }
    writer.set_color_info(primaries, transfer, matrix, options.full_range);

    let mezzanine = options.is_intraframe_mezzanine();
    let effective_kf = if mezzanine { 1 } else { options.keyframe_interval.max(1) };
    let effective_bframes = if mezzanine { 0 } else { options.b_frames };
    let mut pass1_analyzed_frames = 0usize;
    let mut p_frames_encoded = 0usize;
    let mut b_frames_encoded = 0usize;
    let mut qp_samples: Vec<u8> = Vec::new();
    let pixel_format: &'static str;

    if options.codec == "b64a" {
        pixel_format = "argb64be";
        writer.set_video_raw_codec(*b"b64a", 64);
        for pixels in frames_pixels {
            check()?;
            let sample = rgba_f32_to_b64a(pixels);
            writer.write_video_sample(&sample, true)?;
        }
    } else if matches!(options.codec.as_str(), "hevc" | "hevc_intra") {
        use crate::media_pipeline::hevc_enc::{
            encode_hevc_1pass, encode_hevc_2pass, HevcEncoderConfig, HevcFramePlanes,
            HevcRateControlMode,
        };
        let mut hevc_frames = Vec::new();
        hevc_frames.try_reserve_exact(frames_pixels.len())
            .map_err(|e| format!("Cannot allocate video frames: {e}"))?;
        if options.bit_depth == 10 {
            pixel_format = "yuv420p10le";
            for pixels in frames_pixels {
                check()?;
                let (y, u, v) =
                    rgba_f32_to_yuv420p10(pixels, w, h, &options.color_space, options.full_range)?;
                hevc_frames.push(HevcFramePlanes { y, u, v });
            }
        } else {
            pixel_format = "yuv420p";
            for pixels in frames_pixels {
                check()?;
                let (y, u, v) =
                    rgba_f32_to_yuv420p8(pixels, w, h, &options.color_space, options.full_range)?;
                hevc_frames.push(HevcFramePlanes { y: widen_plane(&y)?, u: widen_plane(&u)?, v: widen_plane(&v)? });
            }
        }

        let lossless = options.rate_control == "lossless";
        let (rc_mode, max_br) = match options.rate_control.as_str() {
            "cbr" => (HevcRateControlMode::Cbr, Some(options.bitrate_kbps)),
            "cqp" => (
                HevcRateControlMode::Cqp {
                    qp: options.qp.unwrap_or(18),
                },
                options.max_bitrate_kbps,
            ),
            "crf" => (
                HevcRateControlMode::Crf {
                    crf: options.qp.unwrap_or(18),
                },
                options.max_bitrate_kbps,
            ),
            "lossless" => (HevcRateControlMode::Cqp { qp: 0 }, None),
            _ => {
                let mbr = options
                    .max_bitrate_kbps
                    .unwrap_or_else(|| options.bitrate_kbps.saturating_add(options.bitrate_kbps / 2))
                    .max(options.bitrate_kbps);
                (HevcRateControlMode::Vbr, Some(mbr))
            }
        };

        let hevc_cfg = HevcEncoderConfig {
            width: w,
            height: h,
            bit_depth: options.bit_depth,
            fps_num: options.fps_num,
            fps_den: options.fps_den,
            fixed_frame_rate: options.cfr,
            rate_control: rc_mode,
            lossless,
            bitrate_kbps: options.bitrate_kbps,
            max_bitrate_kbps: max_br,
            keyframe_interval: if lossless { 1 } else { effective_kf },
            b_frames: if lossless { 0 } else { effective_bframes },
            qp_min: if mezzanine { 4 } else { 4 },
            qp_max: 51,
            color_primaries: Some(primaries as u8),
            transfer_characteristics: Some(transfer as u8),
            matrix_coefficients: Some(matrix as u8),
            full_range: options.full_range,
        };

        let (hvcc, encoded, report) = if options.passes == 2 {
            encode_hevc_2pass(hevc_cfg, &hevc_frames, check)?
        } else {
            encode_hevc_1pass(hevc_cfg, &hevc_frames, check)?
        };
        writer.set_video_codec(*b"hvc1", *b"hvcC", hvcc);
        for frame in &encoded {
            check()?;
            if !lossless {
                qp_samples.push(frame.qp_used);
            }
            writer.write_video_sample_at(
                &frame.hvcc_sample,
                frame.keyframe,
                frame.composition_offset_frames,
            )?;
        }
        pass1_analyzed_frames = report.pass1_analyzed_frames;
        p_frames_encoded = report.p_frames;
        b_frames_encoded = report.b_frames;
    } else {
        pixel_format = "yuv420p";
        let mut yuv_frames = Vec::new();
        yuv_frames.try_reserve_exact(frames_pixels.len())
            .map_err(|e| format!("Cannot allocate video frames: {e}"))?;
        for pixels in frames_pixels {
            check()?;
            yuv_frames.push(rgba_f32_to_yuv420p8(
                pixels,
                w,
                h,
                &options.color_space,
                options.full_range,
            )?);
        }

        let mut hcfg = H264EncoderConfig::new(w, h, rounded_fps, options.bitrate_kbps.max(1));
        hcfg.keyframe_interval = effective_kf;
        hcfg.b_frames = effective_bframes;
        hcfg.use_cabac = !options.profile.eq_ignore_ascii_case("baseline");
        hcfg.max_ref_frames = if mezzanine || options.profile.eq_ignore_ascii_case("baseline") {
            1
        } else {
            2
        };
        hcfg.color_primaries = Some(primaries as u8);
        hcfg.transfer_characteristics = Some(transfer as u8);
        hcfg.matrix_coefficients = Some(matrix as u8);
        hcfg.full_range = options.full_range;
        hcfg.fixed_frame_rate = options.cfr;
        if mezzanine {
            hcfg.qp_min = 4;
        }
        hcfg.rate_control = match options.rate_control.as_str() {
            "cbr" => {
                hcfg.max_bitrate_kbps = Some(options.bitrate_kbps);
                RateControlMode::Cbr
            }
            "cqp" => {
                hcfg.max_bitrate_kbps = options.max_bitrate_kbps;
                RateControlMode::Cqp {
                    qp: options.qp.unwrap_or(18),
                }
            }
            "crf" => {
                hcfg.max_bitrate_kbps = options.max_bitrate_kbps;
                RateControlMode::Crf {
                    crf: options.qp.unwrap_or(18),
                }
            }
            "lossless" => {
                hcfg.qp_min = 0;
                RateControlMode::Cqp { qp: 0 }
            }
            _ => {
                let max_br = options
                    .max_bitrate_kbps
                    .unwrap_or_else(|| options.bitrate_kbps.saturating_add(options.bitrate_kbps / 2))
                    .max(options.bitrate_kbps);
                hcfg.max_bitrate_kbps = Some(max_br);
                RateControlMode::Vbr
            }
        };

        if options.passes == 2 {
            let (avcc, encoded, report) = encode_two_pass_vbr(hcfg, &topology, &yuv_frames, check)?;
            writer.set_video_config(avcc);
            for frame in &encoded {
                check()?;
                qp_samples.push(frame.qp_used);
                writer.write_video_sample_at(
                    &frame.avcc_sample,
                    frame.keyframe,
                    frame.composition_offset_frames,
                )?;
            }
            pass1_analyzed_frames = report.pass1_frames;
        } else {
            let mut encoder = RealH264Encoder::with_config(hcfg);
            writer.set_video_config(encoder.avcc_record());
            if effective_bframes > 0 && yuv_frames.len() > 1 {
                for (idx, (y, u, v)) in yuv_frames.iter().enumerate() {
                    check()?;
                    let pts_us = (idx as u64).saturating_mul(1_000_000) / u64::from(rounded_fps);
                    let emitted = encoder.try_encode_picture(&topology, y, u, v, pts_us, idx == 0)?;
                    for (frame, _) in emitted {
                        qp_samples.push(frame.qp_used);
                        writer.write_video_sample_at(
                            &frame.avcc_sample,
                            frame.keyframe,
                            frame.composition_offset_frames,
                        )?;
                    }
                }
                for (frame, _) in encoder.try_flush_pictures(&topology)? {
                    qp_samples.push(frame.qp_used);
                    writer.write_video_sample_at(
                        &frame.avcc_sample,
                        frame.keyframe,
                        frame.composition_offset_frames,
                    )?;
                }
            } else {
                for (idx, (y, u, v)) in yuv_frames.iter().enumerate() {
                    check()?;
                    let pts_us = (idx as u64).saturating_mul(1_000_000) / u64::from(rounded_fps);
                    let force_key = idx == 0 || mezzanine;
                    let (compressed, _) =
                        encoder.try_encode_yuv420p(&topology, y, u, v, pts_us, force_key)?;
                    qp_samples.push(compressed.qp_used);
                    writer.write_video_sample_at(
                        &compressed.avcc_sample,
                        compressed.keyframe,
                        compressed.composition_offset_frames,
                    )?;
                }
            }
        }
    }

    if !options.cfr {
        writer.set_video_durations(&options.frame_durations_ms)?;
    }

    // Encode and mux every attached audio track (AAC-LC).
    for track in &options.audio_tracks {
        check()?;
        let (src_rate, channels, samples) = load_audio_track_f32(track)?;
        let out_rate = AacEncoder::nearest_sample_rate(src_rate);
        let aac_enc = AacEncoder::new(out_rate, channels, options.audio_bitrate_kbps.clamp(64, 512));
        let asc = aac_enc.audio_specific_config();
        let track_idx = writer.add_audio(AudioTrackSpec::aac(
            track.name.clone(),
            track.language,
            out_rate,
            channels,
            asc,
        ));
        let encoded_frames = aac_enc.encode_pcm_f32(&samples, 0);
        for au in &encoded_frames {
            check()?;
            writer.write_audio_sample(track_idx, &au.data)?;
        }
    }

    writer.finish()?;

    // Lossless container-level audio resync or GCC-PHAT reference auto-resync.
    let mut audio_resync_receipt = None;
    if let Some(ref resync) = options.audio_resync {
        check()?;
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let resync_path = stage_path.with_file_name(format!(
            ".resync-{:016x}.{}",
            u64::from_ne_bytes(nonce),
            format.name()
        ));
        struct TempCleanup(PathBuf);
        impl Drop for TempCleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = TempCleanup(resync_path.clone());
        if let Some(ref reference) = resync.reference_audio {
            let (estimate, report) =
                auto_resync_mp4_from_reference(stage_path, reference, &resync_path, true, |_| {
                    check()
                })?;
            std::fs::copy(&resync_path, stage_path)
                .map_err(|e| format!("Cannot stage resynced media: {e}"))?;
            audio_resync_receipt = Some(serde_json::json!({
                "mode": "gcc_phat_reference",
                "reference": reference,
                "estimate": estimate.to_json(),
                "report": report.map(|r| r.to_json()),
            }));
        } else if resync.offset_ms != 0 || (resync.video_speed_ratio - 1.0).abs() > 1e-6 {
            let ropts = ResyncOptions {
                offset_ms: resync.offset_ms,
                video_speed_ratio: resync.video_speed_ratio,
                audio_track: None,
            };
            let report = resync_mp4_audio(stage_path, &resync_path, &ropts, |_| check())?;
            std::fs::copy(&resync_path, stage_path)
                .map_err(|e| format!("Cannot stage resynced media: {e}"))?;
            audio_resync_receipt = Some(serde_json::json!({
                "mode": "explicit_lossless",
                "report": report.to_json(),
            }));
        } else {
            audio_resync_receipt = Some(serde_json::json!({
                "mode": "noop",
                "offset_ms": 0,
                "video_speed_ratio": 1.0,
            }));
        }
    }

    // Probe the actual written file to report measured codec/rate/timing facts
    // rather than echoing request options.
    let (
        measured_fourcc,
        measured_profile,
        measured_bit_depth,
        measured_frames,
        measured_idr_frames,
        measured_cfr,
        measured_timescale,
        measured_min_sample_delta,
        measured_max_sample_delta,
        measured_distinct_sample_deltas,
        total_video_bytes,
        actual_avg_bitrate_kbps,
        peak_bitrate_kbps,
        window_1s_max_bitrate_kbps,
        has_ctts_bframes,
        audio_tracks_written,
    ) = probe_written_video_container(stage_path)?;

    let (qp_min_used, qp_max_used, qp_avg_used) = if qp_samples.is_empty() {
        (None, None, None)
    } else {
        let min_q = qp_samples.iter().copied().min().unwrap_or(0);
        let max_q = qp_samples.iter().copied().max().unwrap_or(0);
        let sum_q: u64 = qp_samples.iter().map(|&q| u64::from(q)).sum();
        let avg_q = ((sum_q as f64 / qp_samples.len() as f64) * 100.0).round() / 100.0;
        (Some(min_q), Some(max_q), Some(avg_q))
    };

    let measured_mezzanine = measured_idr_frames == measured_frames && !has_ctts_bframes;
    let measured_b_frames = if has_ctts_bframes { effective_bframes } else { 0 };
    if p_frames_encoded == 0 && b_frames_encoded == 0 && measured_frames > measured_idr_frames {
        let non_idr = measured_frames - measured_idr_frames;
        if has_ctts_bframes {
            b_frames_encoded = non_idr;
        } else {
            p_frames_encoded = non_idr;
        }
    }
    let measured_kf = if measured_mezzanine { 1 } else { effective_kf };
    let target_bitrate_kbps = if matches!(options.rate_control.as_str(), "vbr" | "cbr") {
        Some(options.bitrate_kbps)
    } else {
        None
    };

    Ok(CompositorEncodeReceipt {
        container: format.name(),
        codec: options.codec.clone(),
        measured_fourcc,
        measured_profile: measured_profile.clone(),
        measured_bit_depth,
        pixel_format,
        mezzanine_intraframe: measured_mezzanine,
        rate_control: options.rate_control.clone(),
        passes: options.passes,
        pass1_analyzed_frames,
        target_bitrate_kbps,
        max_bitrate_kbps: options.max_bitrate_kbps,
        actual_avg_bitrate_kbps,
        peak_bitrate_kbps,
        window_1s_max_bitrate_kbps,
        qp_or_crf: if matches!(options.rate_control.as_str(), "cqp" | "crf") {
            Some(options.qp.unwrap_or(18))
        } else if options.rate_control == "lossless" && !qp_samples.is_empty() {
            Some(0)
        } else {
            None
        },
        qp_min_used,
        qp_max_used,
        qp_avg_used,
        fps_num: options.fps_num,
        fps_den: options.fps_den,
        cfr: measured_cfr,
        measured_timescale,
        measured_min_sample_delta,
        measured_max_sample_delta,
        measured_distinct_sample_deltas,
        keyframe_interval: measured_kf,
        b_frames: measured_b_frames,
        profile: measured_profile,
        color_space: options.color_space.clone(),
        full_range: options.full_range,
        frames_encoded: measured_frames,
        idr_frames: measured_idr_frames,
        p_frames_encoded,
        b_frames_encoded,
        total_video_bytes,
        audio_tracks: audio_tracks_written,
        audio_resync: audio_resync_receipt,
    })
}

/// Write one grabbed picture as a PNG, enforcing a `.png` file extension.
pub fn write_png(path: &Path, frame: &GrabbedFrame, screen: &str) -> R<()> {
    if CaptureOutputFormat::from_path(path)? != CaptureOutputFormat::Png {
        return Err(format!(
            "PNG output requires the .png extension, not {}",
            path.display()
        ));
    }
    let pixels: Vec<u32> = frame
        .bgra
        .chunks(4)
        .map(|pixel| {
            (u32::from(pixel[2]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[0])
        })
        .collect();
    if let Err(e) = crate::snapshot_png::write(
        &path.to_string_lossy(),
        frame.width as usize,
        frame.height as usize,
        &pixels,
        screen,
    ) {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "The picture cannot be written to {}: {e}",
            path.display()
        ));
    }
    Ok(())
}

/// Write one grabbed picture strictly in the format matching `path`'s
/// extension, leaving no file behind if validation or encoding fails.
pub fn write_capture_output(path: &Path, frame: &GrabbedFrame, screen: &str) -> R<&'static str> {
    let format = CaptureOutputFormat::from_path(path)?;
    validate_still(format, frame.width, frame.height, 8, false)?;
    let write_bytes = |bytes: Vec<u8>| -> R<()> {
        if let Err(e) = std::fs::write(path, &bytes) {
            let _ = std::fs::remove_file(path);
            return Err(format!(
                "The picture cannot be written to {}: {e}",
                path.display()
            ));
        }
        Ok(())
    };
    match format {
        CaptureOutputFormat::Png => write_png(path, frame, screen)?,
        CaptureOutputFormat::Bmp => write_bytes(encode_bmp(frame))?,
        CaptureOutputFormat::Ppm => write_bytes(encode_ppm(frame))?,
        CaptureOutputFormat::Jpeg => write_bytes(encode_jpeg(frame, &|| Ok(()))?)?,
        CaptureOutputFormat::Mp4 | CaptureOutputFormat::Mov => {
            write_single_frame_mp4(path, frame)?
        }
    }
    Ok(format.name())
}

pub(crate) fn jpeg_basis() -> [[f64; 8]; 8] {
    let mut cos = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 {
            (1.0f64 / 8.0).sqrt()
        } else {
            0.5
        };
        for x in 0..8 {
            cos[u][x] = alpha * (((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI) / 16.0).cos();
        }
    }
    cos
}

/// Encode top-down BGRA as a genuine 24-bit uncompressed Windows BMP.
fn encode_bmp(frame: &GrabbedFrame) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let row_bytes = w * 3;
    let stride = (row_bytes + 3) & !3;
    let pad = stride - row_bytes;
    let pixel_bytes = (stride * h) as u32;
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(frame.width as i32).to_le_bytes());
    out.extend_from_slice(&(frame.height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..h).rev() {
        let row = y * w * 4;
        for x in 0..w {
            let p = row + x * 4;
            out.extend_from_slice(&[frame.bgra[p], frame.bgra[p + 1], frame.bgra[p + 2]]);
        }
        for _ in 0..pad {
            out.push(0);
        }
    }
    out
}

/// Encode top-down BGRA as a genuine binary P6 PPM.
fn encode_ppm(frame: &GrabbedFrame) -> Vec<u8> {
    let header = format!("P6\n{} {}\n255\n", frame.width, frame.height);
    let mut out =
        Vec::with_capacity(header.len() + frame.width as usize * frame.height as usize * 3);
    out.extend_from_slice(header.as_bytes());
    for px in frame.bgra.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0]]);
    }
    out
}

/// Encode top-down BGRA as a genuine single-frame H.264 MP4 container.
fn write_single_frame_mp4(path: &Path, frame: &GrabbedFrame) -> R<()> {
    use crate::media_pipeline::{
        color::rgb24_to_yuv420p, h264::RealH264Encoder, mp4::Mp4Writer,
    };
    let w = (frame.width as usize) & !1;
    let h = (frame.height as usize) & !1;
    if w < 2 || h < 2 {
        return Err("Capture frame is too small for MP4 output".to_owned());
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    let src_w = frame.width as usize;
    for y in 0..h {
        let row = y * src_w * 4;
        for x in 0..w {
            let p = row + x * 4;
            rgb.extend_from_slice(&[frame.bgra[p + 2], frame.bgra[p + 1], frame.bgra[p]]);
        }
    }
    let (y_plane, u_plane, v_plane) = rgb24_to_yuv420p(&rgb, w, h)?;
    let topology = crate::media_pipeline::active_topology(false);
    let mut encoder = RealH264Encoder::new(w, h, 30, 8_000);
    let (compressed, _) = encoder.encode_yuv420p(&topology, &y_plane, &u_plane, &v_plane, 0, true);
    let result = (|| -> R<()> {
        let mut writer = Mp4Writer::create(path, w as u32, h as u32, 30, &Default::default(), &[])?;
        writer.set_video_config(encoder.avcc_record());
        writer.write_video_sample(&compressed.avcc_sample, true)?;
        writer.finish()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

// ---------------------------------------------------------------------------
// Genuine baseline YCbCr 4:4:4 JPEG encoder (ISO/IEC 10918-1 Annex K)
// ---------------------------------------------------------------------------

pub(crate) const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const JPEG_STD_LUM_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69,
    56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81,
    104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const JPEG_STD_CHR_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99,
    99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

const JPEG_DC_LUM_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const JPEG_DC_LUM_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const JPEG_DC_CHR_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const JPEG_DC_CHR_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const JPEG_AC_LUM_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const JPEG_AC_LUM_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
    0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
    0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
    0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
    0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
    0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
    0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
    0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
    0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];

const JPEG_AC_CHR_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const JPEG_AC_CHR_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61,
    0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33,
    0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18,
    0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44,
    0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63,
    0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
    0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97,
    0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca,
    0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7,
    0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
];

fn build_huffman_codes(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut table = [(0u16, 0u8); 256];
    let mut code = 0u16;
    let mut idx = 0usize;
    for (i, &count) in bits.iter().enumerate() {
        let len = (i + 1) as u8;
        for _ in 0..count {
            table[vals[idx] as usize] = (code, len);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    table
}

fn scaled_quant_zigzag(base: &[u8; 64], quality: u32) -> [u8; 64] {
    let scale = if quality < 50 {
        5000 / quality.max(1)
    } else {
        200 - quality.min(100) * 2
    };
    let mut out = [1u8; 64];
    for (zz, &nat) in JPEG_ZIGZAG.iter().enumerate() {
        let q = ((u32::from(base[nat]) * scale + 50) / 100).clamp(1, 255);
        out[zz] = q as u8;
    }
    out
}

struct JpegBitWriter {
    bytes: Vec<u8>,
    bit_buf: u32,
    bit_len: u8,
}

impl JpegBitWriter {
    fn new(capacity: usize) -> R<Self> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(capacity)
            .map_err(|e| format!("JPEG allocation failed: {e}"))?;
        Ok(Self {
            bytes,
            bit_buf: 0,
            bit_len: 0,
        })
    }

    fn write_bits(&mut self, code: u16, len: u8) {
        if len == 0 {
            return;
        }
        self.bit_buf = (self.bit_buf << len) | (u32::from(code) & ((1u32 << len) - 1));
        self.bit_len += len;
        while self.bit_len >= 8 {
            self.bit_len -= 8;
            let byte = ((self.bit_buf >> self.bit_len) & 0xFF) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0x00);
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bit_len > 0 {
            let pad = 8 - self.bit_len;
            self.write_bits((1u16 << pad) - 1, pad);
        }
    }
}

fn jpeg_category_bits(value: i32) -> (u8, u16) {
    if value == 0 {
        return (0, 0);
    }
    let abs = value.unsigned_abs();
    let cat = (32 - abs.leading_zeros()) as u8;
    let bits = if value > 0 {
        value as u16
    } else {
        ((1i32 << cat) - 1 + value) as u16
    };
    (cat, bits)
}

fn encode_jpeg_block(
    block: &[f64; 64],
    cos: &[[f64; 8]; 8],
    quant_zz: &[u8; 64],
    dc_table: &[(u16, u8); 256],
    ac_table: &[(u16, u8); 256],
    prev_dc: &mut i32,
    writer: &mut JpegBitWriter,
) {
    // Separable 2D forward DCT: tmp = C * block, coeff = tmp * C^T.
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for k in 0..8 {
                sum += cos[r][k] * block[k * 8 + c];
            }
            tmp[r * 8 + c] = sum;
        }
    }
    let mut zz_q = [0i32; 64];
    for (zz, &nat) in JPEG_ZIGZAG.iter().enumerate() {
        let r = nat / 8;
        let c = nat % 8;
        let mut sum = 0.0;
        for k in 0..8 {
            sum += tmp[r * 8 + k] * cos[c][k];
        }
        zz_q[zz] = (sum / f64::from(quant_zz[zz])).round() as i32;
    }

    let dc_diff = zz_q[0] - *prev_dc;
    *prev_dc = zz_q[0];
    let (dc_cat, dc_bits) = jpeg_category_bits(dc_diff);
    let (dc_code, dc_len) = dc_table[dc_cat as usize];
    writer.write_bits(dc_code, dc_len);
    writer.write_bits(dc_bits, dc_cat);

    let mut run = 0u8;
    for &ac in &zz_q[1..] {
        if ac == 0 {
            run += 1;
        } else {
            while run >= 16 {
                let (zrl_code, zrl_len) = ac_table[0xF0];
                writer.write_bits(zrl_code, zrl_len);
                run -= 16;
            }
            let (cat, bits) = jpeg_category_bits(ac);
            let sym = ((run << 4) | cat) as usize;
            let (code, len) = ac_table[sym];
            writer.write_bits(code, len);
            writer.write_bits(bits, cat);
            run = 0;
        }
    }
    if run > 0 {
        let (eob_code, eob_len) = ac_table[0x00];
        writer.write_bits(eob_code, eob_len);
    }
}

/// Encode top-down BGRA as a genuine baseline YCbCr 4:4:4 JFIF JPEG.
pub(crate) fn encode_jpeg(frame: &GrabbedFrame, check: &dyn Fn() -> R<()>) -> R<Vec<u8>> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let q_lum = scaled_quant_zigzag(&JPEG_STD_LUM_QUANT, 90);
    let q_chr = scaled_quant_zigzag(&JPEG_STD_CHR_QUANT, 90);
    let dc_lum = build_huffman_codes(&JPEG_DC_LUM_BITS, &JPEG_DC_LUM_VALS);
    let dc_chr = build_huffman_codes(&JPEG_DC_CHR_BITS, &JPEG_DC_CHR_VALS);
    let ac_lum = build_huffman_codes(&JPEG_AC_LUM_BITS, &JPEG_AC_LUM_VALS);
    let ac_chr = build_huffman_codes(&JPEG_AC_CHR_BITS, &JPEG_AC_CHR_VALS);

    let cos = jpeg_basis();
    let mut out = Vec::new();
    out.try_reserve_exact(1024)
        .map_err(|e| format!("JPEG allocation failed: {e}"))?;
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 (JFIF)
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    // DQT (luminance = 0, chrominance = 1)
    for (id, table) in [(0u8, &q_lum), (1u8, &q_chr)] {
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id]);
        out.extend_from_slice(table);
    }
    // SOF0 (Baseline DCT, 8-bit, 3 components, 4:4:4 sampling 1x1)
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&(frame.height as u16).to_be_bytes());
    out.extend_from_slice(&(frame.width as u16).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    // DHT
    for (info, bits, vals) in [
        (0x00u8, &JPEG_DC_LUM_BITS, JPEG_DC_LUM_VALS.as_slice()),
        (0x10u8, &JPEG_AC_LUM_BITS, JPEG_AC_LUM_VALS.as_slice()),
        (0x01u8, &JPEG_DC_CHR_BITS, JPEG_DC_CHR_VALS.as_slice()),
        (0x11u8, &JPEG_AC_CHR_BITS, JPEG_AC_CHR_VALS.as_slice()),
    ] {
        let len = (2 + 1 + 16 + vals.len()) as u16;
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&len.to_be_bytes());
        out.push(info);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }
    // SOS
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00,
    ]);

    let mut writer = JpegBitWriter::new(w.checked_mul(h).ok_or("JPEG dimensions overflow")?)?;
    let mut prev_y = 0i32;
    let mut prev_cb = 0i32;
    let mut prev_cr = 0i32;
    let mut by = [0.0f64; 64];
    let mut bcb = [0.0f64; 64];
    let mut bcr = [0.0f64; 64];

    for mcu_y in (0..h).step_by(8) {
        check()?;
        for mcu_x in (0..w).step_by(8) {
            // Three 8x8 blocks emit fewer than 4 KiB even with maximum entropy
            // category lengths and byte stuffing. Reserve before any bit pushes.
            writer
                .bytes
                .try_reserve(4096)
                .map_err(|e| format!("JPEG allocation failed: {e}"))?;
            for dy in 0..8 {
                let sy = (mcu_y + dy).min(h - 1);
                for dx in 0..8 {
                    let sx = (mcu_x + dx).min(w - 1);
                    let p = (sy * w + sx) * 4;
                    let b = f64::from(frame.bgra[p]);
                    let g = f64::from(frame.bgra[p + 1]);
                    let r = f64::from(frame.bgra[p + 2]);
                    let idx = dy * 8 + dx;
                    by[idx] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                    bcb[idx] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                    bcr[idx] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                }
            }
            encode_jpeg_block(
                &by,
                &cos,
                &q_lum,
                &dc_lum,
                &ac_lum,
                &mut prev_y,
                &mut writer,
            );
            encode_jpeg_block(
                &bcb,
                &cos,
                &q_chr,
                &dc_chr,
                &ac_chr,
                &mut prev_cb,
                &mut writer,
            );
            encode_jpeg_block(
                &bcr,
                &cos,
                &q_chr,
                &dc_chr,
                &ac_chr,
                &mut prev_cr,
                &mut writer,
            );
        }
    }
    writer.flush_ones();
    out.try_reserve(
        writer
            .bytes
            .len()
            .checked_add(2)
            .ok_or("JPEG output size overflow")?,
    )
    .map_err(|e| format!("JPEG allocation failed: {e}"))?;
    out.extend_from_slice(&writer.bytes);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// The AI-assisted region
// ---------------------------------------------------------------------------

/// The region a detection reports: the measured crop that stands on its own
/// and the proposal the adviser tightened it to.
#[derive(Clone, Debug)]
pub struct RegionDetection {
    /// The width of the picture the detection read, in pixels.
    pub width: u32,
    /// The height of the picture the detection read, in pixels.
    pub height: u32,
    /// The measured crop: the largest rectangle that carries no black edge.
    pub measured: picker::Crop,
    /// The proposed crop: the measured crop, tightened by the adviser.
    pub proposed: picker::Crop,
    /// Where the proposed bound came from: `deterministic` when the adviser
    /// did not move the crop, `refined` when it tightened it.
    pub source: &'static str,
    /// Why the measured crop stands when the adviser did not improve it.
    pub note: Option<String>,
}

impl RegionDetection {
    /// The detection as the JSON a served session reports it.
    pub fn to_json(&self) -> V {
        json!({
            "width": self.width,
            "height": self.height,
            "measured": [self.measured.left, self.measured.top, self.measured.right, self.measured.bottom],
            "proposed": [self.proposed.left, self.proposed.top, self.proposed.right, self.proposed.bottom],
            "source": self.source,
            "note": self.note,
        })
    }
}

pub use picker::ContentAdvisor;

/// Detect the region one picture carries.
pub fn detect_region(frame: &GrabbedFrame, assist: bool) -> R<RegionDetection> {
    let luma = frame.luma();
    let view = picker::Frame::new(frame.width, frame.height, &luma)?;
    let measured = picker::measure(&view, &picker::MeasureSettings::default())?;
    let facts = picker::CropFacts {
        width: frame.width,
        height: frame.height,
        baseline: measured,
        max_shrink_percent: picker::MeasureSettings::default().peer_max_shrink_percent,
    };
    let advisor_impl = ContentAdvisor::new(&luma, frame.width as usize);
    let advisor: Option<&dyn picker::Advisor> = if assist { Some(&advisor_impl) } else { None };
    let verified = picker::resolve(&facts, advisor)?;
    Ok(RegionDetection {
        width: frame.width,
        height: frame.height,
        measured,
        proposed: verified.bounds,
        source: match verified.source {
            picker::DecisionSource::Deterministic => "deterministic",
            picker::DecisionSource::Refined => "refined",
        },
        note: verified.fallback,
    })
}

// ---------------------------------------------------------------------------
// The unified studio.json settings bridge
// ---------------------------------------------------------------------------

/// The region mode the capture runs: a manual region or an AI-assisted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionMode {
    /// The operator's region is the authority.
    Manual,
    /// The adviser proposes the region; the measured region is the fallback.
    Ai,
}

impl RegionMode {
    /// The mode as the name that carries it.
    pub fn as_str(self) -> &'static str {
        match self {
            RegionMode::Manual => "manual",
            RegionMode::Ai => "ai",
        }
    }

    /// Read one mode name.
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "manual" => Ok(RegionMode::Manual),
            "ai" => Ok(RegionMode::Ai),
            other => Err(format!(
                "'{other}' is not a region mode; it is manual or ai"
            )),
        }
    }
}

/// The capture settings the product runs with, and the layer each one came
/// from.
#[derive(Clone, Debug)]
pub struct CaptureSettings {
    /// The selected capture source.
    pub source: SourceSelection,
    /// The manual capture region, when one stands.
    pub region: Option<(i32, i32, u32, u32)>,
    /// The region mode.
    pub region_mode: RegionMode,
    /// Whether the DPI-aware framing stands.
    pub dpi_framing: bool,
    /// The layer each setting came from: `cli`, `environment`, `config`,
    /// `gui` or `default`.
    pub origins: [(&'static str, &'static str); 4],
}

impl CaptureSettings {
    /// The settings as the JSON a served session reports them.
    pub fn to_json(&self) -> V {
        json!({
            "source": self.source.serialize(),
            "source_is_window": self.source.is_window(),
            "source_origin": self.origins[0].1,
            "region": self.region.map(|(x, y, w, h)| format!("{x},{y},{w},{h}")),
            "region_origin": self.origins[1].1,
            "region_mode": self.region_mode.as_str(),
            "region_mode_origin": self.origins[2].1,
            "dpi_framing": self.dpi_framing,
            "dpi_framing_origin": self.origins[3].1,
        })
    }
}

/// Load the unified `studio.json` registry. Missing files yield defaults;
/// corrupt or unreadable files fail explicitly instead of silently resetting.
pub fn load_registry() -> R<SettingsRegistry> {
    crate::engine_cli::runtime_settings()
}

/// Persist the unified `studio.json` registry document.
pub fn save_registry(registry: &SettingsRegistry) -> R<()> {
    crate::engine_cli::save_studio_settings(registry)
}

/// The environment variables that carry one capture setting: primary
/// `DISC_CAPTURE_*` first, then `DISC_LIBRARY_CAPTURE_*` studio convention.
fn env_names(key: &str) -> Option<[&'static str; 2]> {
    match key {
        SOURCE_KEY => Some([SOURCE_ENV, "DISC_LIBRARY_CAPTURE_SOURCE"]),
        REGION_KEY => Some([REGION_ENV, "DISC_LIBRARY_CAPTURE_REGION"]),
        REGION_MODE_KEY => Some([REGION_MODE_ENV, "DISC_LIBRARY_CAPTURE_REGION_MODE"]),
        DPI_FRAMING_KEY => Some([DPI_FRAMING_ENV, "DISC_LIBRARY_CAPTURE_DPI_FRAMING"]),
        _ => None,
    }
}

/// One capture setting: its value and the layer it came from.
pub fn capture_setting(registry: &SettingsRegistry, key: &str) -> (SettingValue, &'static str) {
    if let Some(value) = registry.layer_value(Origin::CliOrServeSession, key) {
        return (value, "cli");
    }
    if let Some(names) = env_names(key) {
        for name in names {
            if let Ok(text) = std::env::var(name) {
                if !text.trim().is_empty() {
                    if let Some(descriptor) = registry.descriptor(key) {
                        if let Ok(value) =
                            settings_registry::parse_text_value(descriptor.kind, &text)
                        {
                            return (value, "environment");
                        }
                    }
                }
            }
        }
    }
    if let Some(value) = registry.layer_value(Origin::Profile, key) {
        return (value, "config");
    }
    if let Some(value) = registry.layer_value(Origin::UserOverride, key) {
        return (value, "gui");
    }
    match registry.layer_value(Origin::BuiltInDefault, key) {
        Some(value) => (value, "default"),
        None => (SettingValue::Text(String::new()), "default"),
    }
}

/// The capture settings the product runs with.
pub fn load_capture_settings(registry: &SettingsRegistry) -> R<CaptureSettings> {
    let (source, source_origin) = capture_setting(registry, SOURCE_KEY);
    let source_text = source.as_text().unwrap_or("auto").to_owned();
    let source = SourceSelection::parse(&source_text)
        .map_err(|e| format!("The capture source is not readable: {e}"))?;

    let (region, region_origin) = capture_setting(registry, REGION_KEY);
    let region_text = region.as_text().unwrap_or("").trim().to_owned();
    let region = if region_text.is_empty() {
        None
    } else {
        Some(parse_region(&region_text)?)
    };

    let (mode, mode_origin) = capture_setting(registry, REGION_MODE_KEY);
    let mode_text = mode.as_text().unwrap_or("manual").to_owned();
    let region_mode = RegionMode::parse(&mode_text)?;

    let (framing, framing_origin) = capture_setting(registry, DPI_FRAMING_KEY);
    let dpi_framing = framing.as_bool().unwrap_or(true);

    Ok(CaptureSettings {
        source,
        region,
        region_mode,
        dpi_framing,
        origins: [
            (SOURCE_KEY, source_origin),
            (REGION_KEY, region_origin),
            (REGION_MODE_KEY, mode_origin),
            (DPI_FRAMING_KEY, framing_origin),
        ],
    })
}

/// Validate a capture setting value against the enumerated desktop BEFORE
/// mutating or persisting state. Display indices are canonicalized into stable
/// display identifiers.
pub fn validate_capture_setting(
    key: &str,
    text: &str,
    displays: &[DisplayRecord],
    windows: &[WindowRecord],
) -> R<SettingValue> {
    match key {
        SOURCE_KEY => {
            let parsed = SourceSelection::parse(text)?;
            let stable = parsed.resolve_stable(displays, windows)?;
            Ok(SettingValue::Text(stable.serialize()))
        }
        REGION_KEY => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(SettingValue::Text(String::new()))
            } else {
                let (x, y, w, h) = parse_region(trimmed)?;
                Ok(SettingValue::Text(format!("{x},{y},{w},{h}")))
            }
        }
        REGION_MODE_KEY => {
            let mode = RegionMode::parse(text)?;
            Ok(SettingValue::Text(mode.as_str().to_owned()))
        }
        DPI_FRAMING_KEY => settings_registry::parse_text_value(ValueType::Bool, text)
            .map_err(|e| format!("'{key}' refuses '{text}': {e}")),
        _ => Err(format!("'{key}' is not a capture setting")),
    }
}

/// Validate that any active `capture.region` overlaps the resolved scope of
/// `settings.source` under `settings.dpi_framing` on the given desktop.
/// Partial overlap clamps cleanly onto the even grid (via `clamp_crop`); zero
/// overlap is refused so an out-of-bounds region can never poison capture.
pub fn validate_effective_capture_scope(
    settings: &CaptureSettings,
    displays: &[DisplayRecord],
    windows: &[WindowRecord],
) -> R<()> {
    let Some((rx, ry, rw, rh)) = settings.region else {
        return Ok(());
    };
    if displays.is_empty() {
        return Err(format!(
            "capture.region '{rx},{ry},{rw},{rh}' cannot be validated because the desktop reports no display"
        ));
    }
    match resolve_selection(
        &settings.source,
        displays,
        windows,
        Some((rx, ry, rw, rh)),
        settings.dpi_framing,
    ) {
        Ok(_) => Ok(()),
        Err(err) => {
            if let Ok(unscoped) = resolve_selection(
                &settings.source,
                displays,
                windows,
                None,
                settings.dpi_framing,
            ) {
                Err(format!(
                    "capture.region '{rx},{ry},{rw},{rh}' lies outside the capture scope ({}x{}) of '{}': {err}",
                    unscoped.scope.width,
                    unscoped.scope.height,
                    settings.source.serialize()
                ))
            } else {
                Err(err)
            }
        }
    }
}

/// Validate and apply one or more capture setting updates atomically in memory
/// against `displays` and `windows`, returning the updated registry without
/// touching disk. If any setting or the resulting `(source, region, dpi_framing)`
/// combination is out of bounds, an error is returned and the caller's registry
/// is untouched.
pub fn apply_capture_updates_with_desktop(
    registry: &SettingsRegistry,
    updates: &[(&str, &str)],
    origin: Origin,
    displays: &[DisplayRecord],
    windows: &[WindowRecord],
) -> R<SettingsRegistry> {
    let mut updated = registry.clone();
    for &(key, text) in updates {
        if updated.descriptor(key).is_none() || !is_capture_setting_key(key) {
            return Err(format!("'{key}' is not a capture setting"));
        }
        let value = validate_capture_setting(key, text, displays, windows)?;
        if origin == Origin::UserOverride {
            updated
                .set_user(key, value)
                .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
            updated.clear_layer(Origin::Profile, key);
            updated.clear_layer(Origin::CliOrServeSession, key);
        } else {
            updated
                .set_session(key, value.clone())
                .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
            updated
                .set_profile(key, value)
                .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
            updated.clear_layer(Origin::UserOverride, key);
        }
    }
    let effective = load_capture_settings(&updated)?;
    validate_effective_capture_scope(&effective, displays, windows)?;
    Ok(updated)
}

/// Validate and apply one or more capture setting updates atomically against
/// the live enumerated desktop without touching disk.
pub fn apply_capture_updates_live(
    registry: &SettingsRegistry,
    updates: &[(&str, &str)],
    origin: Origin,
) -> R<SettingsRegistry> {
    let existing = load_capture_settings(registry).ok();
    let touches_geometry = updates
        .iter()
        .any(|&(k, _)| matches!(k, SOURCE_KEY | REGION_KEY | DPI_FRAMING_KEY));
    let needs_desktop = touches_geometry || existing.as_ref().map_or(true, |s| s.region.is_some());
    let displays = if needs_desktop {
        list_displays()
    } else {
        Vec::new()
    };
    let needs_windows = existing.as_ref().map_or(true, |s| s.source.is_window())
        || updates.iter().any(|&(k, v)| {
            k == SOURCE_KEY
                && SourceSelection::parse(v)
                    .map(|s| s.is_window())
                    .unwrap_or(false)
        });
    let windows = if needs_windows {
        list_windows()
    } else {
        Vec::new()
    };
    apply_capture_updates_with_desktop(registry, updates, origin, &displays, &windows)
}

/// Set one capture setting after validating it against `displays`/`windows`,
/// persisting to `studio.json` only on valid input.
pub fn set_setting_with_desktop(
    registry: &mut SettingsRegistry,
    key: &str,
    text: &str,
    displays: &[DisplayRecord],
    windows: &[WindowRecord],
) -> R<()> {
    let updated = apply_capture_updates_with_desktop(
        registry,
        &[(key, text)],
        Origin::Profile,
        displays,
        windows,
    )?;
    save_registry(&updated)?;
    *registry = updated;
    Ok(())
}

/// Validate and persist one capture setting against the live desktop.
pub fn set_setting(registry: &mut SettingsRegistry, key: &str, text: &str) -> R<()> {
    let updated = apply_capture_updates_live(registry, &[(key, text)], Origin::Profile)?;
    save_registry(&updated)?;
    *registry = updated;
    Ok(())
}

// ---------------------------------------------------------------------------
// The one-shot capture
// ---------------------------------------------------------------------------

/// What one finished capture produced.
#[derive(Clone, Debug)]
pub struct CaptureOutcome {
    /// The path the picture or video was written to.
    pub out: PathBuf,
    /// The verified container/image format written.
    pub format: &'static str,
    /// The resolution the capture ran.
    pub resolved: ResolvedCapture,
    /// The detection that framed the region, when the AI region stood.
    pub detection: Option<RegionDetection>,
}

/// Run one capture using either a layout description file or the live desktop,
/// enforcing strict output extension matching before touching disk.
pub fn capture_one_shot_with_layout(
    selection: &SourceSelection,
    region: Option<(i32, i32, u32, u32)>,
    ai_region: bool,
    out: &Path,
    dpi_framing: bool,
    layout: Option<&Path>,
) -> R<CaptureOutcome> {
    // Reject unsupported output extensions upfront so no file is created on failure.
    let _ = CaptureOutputFormat::from_path(out)?;
    let displays = match layout {
        Some(path) => read_layout(path)?,
        None => list_displays(),
    };
    let windows = if selection.is_window() {
        list_windows()
    } else {
        Vec::new()
    };
    let from_layout = layout.is_some();
    let allow_partial_clip = selection.is_window();
    let mut resolved = resolve_selection(selection, &displays, &windows, region, dpi_framing)?;
    let mut detection = None;
    if resolved.crop.is_none() && ai_region {
        let frame = grab_frame_for_desktop(&resolved.grab, from_layout, allow_partial_clip)?;
        detection = Some(detect_region(&frame, true)?);
        let proposed = detection.as_ref().unwrap().proposed;
        let grab = CaptureRect::new(
            resolved.scope.x + proposed.left,
            resolved.scope.y + proposed.top,
            proposed.width(),
            proposed.height(),
        );
        resolved.crop = Some(proposed);
        resolved.grab = grab;
        resolved.width = grab.width;
        resolved.height = grab.height;
    }
    let frame = grab_frame_for_desktop(&resolved.grab, from_layout, allow_partial_clip)?;
    resolved.width = frame.width;
    resolved.height = frame.height;
    resolved.grab.width = frame.width;
    resolved.grab.height = frame.height;
    let screen = match selection {
        SourceSelection::Monitor(index) => displays
            .get(*index)
            .map(|display| display.name.clone())
            .unwrap_or_else(|| format!("Monitor {index}")),
        SourceSelection::DisplayId(id) => displays
            .iter()
            .find(|display| display.matches_id(id))
            .map(|display| display.name.clone())
            .unwrap_or_else(|| id.clone()),
        _ => selection.label(&displays, &windows),
    };
    let format = write_capture_output(out, &frame, &screen)?;
    Ok(CaptureOutcome {
        out: out.to_path_buf(),
        format,
        resolved,
        detection,
    })
}

// ---------------------------------------------------------------------------
// Strict CLI flag parsing and command handlers
// ---------------------------------------------------------------------------

struct ParsedFlags {
    positionals: Vec<String>,
    bool_flags: Vec<String>,
    value_flags: Vec<(String, String)>,
}

impl ParsedFlags {
    fn has(&self, name: &str) -> bool {
        self.bool_flags.iter().any(|f| f == name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.value_flags
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Strictly parse arguments after the subcommand (`a[2..]`), rejecting any
/// unknown flag, missing flag value, or excess positional argument.
fn parse_cli_flags(
    command: &str,
    tail: &[String],
    allowed_bool: &[&str],
    allowed_value: &[&str],
    max_positionals: usize,
) -> R<ParsedFlags> {
    let mut positionals = Vec::new();
    let mut bool_flags = Vec::new();
    let mut value_flags = Vec::new();
    let mut i = 0;
    while i < tail.len() {
        let arg = &tail[i];
        if let Some((flag, attached_value)) = arg.split_once('=') {
            if flag.starts_with("--") {
                if allowed_value.contains(&flag) {
                    value_flags.push((flag.to_owned(), attached_value.to_owned()));
                    i += 1;
                    continue;
                }
                return Err(format!("Unknown flag '{flag}' for {command}"));
            }
        }
        if arg.starts_with("--") {
            if allowed_bool.contains(&arg.as_str()) {
                bool_flags.push(arg.clone());
                i += 1;
                continue;
            }
            if allowed_value.contains(&arg.as_str()) {
                let value = tail
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} requires a value for {command}", flag = arg))?;
                if value.starts_with("--") {
                    return Err(format!("{arg} requires a value for {command}"));
                }
                value_flags.push((arg.clone(), value.clone()));
                i += 2;
                continue;
            }
            return Err(format!("Unknown flag '{arg}' for {command}"));
        }
        if positionals.len() >= max_positionals {
            return Err(format!("Unexpected argument '{arg}' for {command}"));
        }
        positionals.push(arg.clone());
        i += 1;
    }
    Ok(ParsedFlags {
        positionals,
        bool_flags,
        value_flags,
    })
}

fn parse_dpi_framing_flag(text: Option<&str>, registry: &SettingsRegistry) -> R<bool> {
    match text {
        Some(raw) => settings_registry::parse_text_value(ValueType::Bool, raw)
            .and_then(|v| {
                v.as_bool()
                    .ok_or_else(|| "the value must be true or false".to_owned())
            })
            .map_err(|e| format!("--dpi-framing refuses '{raw}': {e}")),
        None => Ok(capture_setting(registry, DPI_FRAMING_KEY)
            .0
            .as_bool()
            .unwrap_or(true)),
    }
}

/// `--list-displays`: every display the desktop reports.
pub fn cli_list_displays(a: &[String]) -> R<String> {
    let parsed = parse_cli_flags(
        "--list-displays",
        a.get(2..).unwrap_or(&[]),
        &["--json"],
        &["--layout", "--dpi-framing"],
        0,
    )?;
    let registry = load_registry()?;
    let dpi_framing = parse_dpi_framing_flag(parsed.value("--dpi-framing"), &registry)?;
    let displays = match parsed.value("--layout") {
        Some(path) => read_layout(Path::new(path))?,
        None => list_displays(),
    };
    if parsed.has("--json") {
        let entries: Vec<V> = displays
            .iter()
            .map(|display| display.to_json(dpi_framing))
            .collect();
        return Ok(json!({"displays": entries}).to_string());
    }
    let mut lines = vec![format!(
        "{:<5} {:<16} {:<13} {:<13} {:<9} {:<7} {:<8} {}",
        "INDEX", "NAME", "REPORTED", "PHYSICAL", "POSITION", "SCALE", "DPI", "PRIMARY"
    )];
    for display in &displays {
        let (physical_width, physical_height) = display.physical_size(dpi_framing);
        lines.push(format!(
            "{:<5} {:<16} {:<13} {:<13} {:<9} {:<7} {:<8} {}",
            display.index,
            truncate(&display.name, 16),
            format!("{}x{}", display.width, display.height),
            format!("{physical_width}x{physical_height}"),
            format!("{},{}", display.x, display.y),
            format!("{}%", display.scale_percent),
            display.dpi_x1000,
            if display.primary { "yes" } else { "no" },
        ));
    }
    Ok(lines.join("\n"))
}

/// `--list-windows`: every window the desktop reports.
pub fn cli_list_windows(a: &[String]) -> R<String> {
    let parsed = parse_cli_flags(
        "--list-windows",
        a.get(2..).unwrap_or(&[]),
        &["--json"],
        &["--layout"],
        0,
    )?;
    if let Some(path) = parsed.value("--layout") {
        let _ = read_layout(Path::new(path))?;
    }
    let windows = list_windows();
    if parsed.has("--json") {
        let entries: Vec<V> = windows.iter().map(WindowRecord::to_json).collect();
        return Ok(json!({"windows": entries}).to_string());
    }
    let mut lines = vec![format!(
        "{:<10} {:<40} {:<13} {:<9} {:<8} {}",
        "ID", "TITLE", "BOUNDS", "POSITION", "DISPLAY", "VISIBLE"
    )];
    for window in &windows {
        lines.push(format!(
            "{:<10} {:<40} {:<13} {:<9} {:<8} {}",
            window.id,
            truncate(&window.title, 40),
            format!("{}x{}", window.width, window.height),
            format!("{},{}", window.x, window.y),
            match window.monitor_index {
                Some(index) => index.to_string(),
                None => "-".to_owned(),
            },
            if window.visible { "yes" } else { "no" },
        ));
    }
    Ok(lines.join("\n"))
}

/// `--capture-display`: capture the selection (explicit CLI spec or saved
/// `capture.source`) with explicit or saved region, region mode, DPI framing
/// and optional `--layout`, writing genuine bytes for the requested extension.
pub fn cli_capture(a: &[String]) -> R<String> {
    let parsed = parse_cli_flags(
        "--capture-display",
        a.get(2..).unwrap_or(&[]),
        &["--ai-region"],
        &["--out", "--region", "--dpi-framing", "--layout"],
        1,
    )?;
    let out = parsed
        .value("--out")
        .ok_or("--capture-display needs --out FILE")?;
    let registry = load_registry()?;
    let saved = load_capture_settings(&registry)?;
    let selection = match parsed.positionals.first() {
        Some(spec) => SourceSelection::parse(spec)?,
        None => saved.source.clone(),
    };
    let cli_region = parsed.value("--region").map(parse_region).transpose()?;
    let region = match cli_region {
        Some(r) => Some(r),
        None => saved.region,
    };
    let ai_region = if parsed.has("--ai-region") {
        true
    } else if cli_region.is_some() {
        false
    } else {
        saved.region_mode == RegionMode::Ai
    };
    let dpi_framing = match parsed.value("--dpi-framing") {
        Some(raw) => parse_dpi_framing_flag(Some(raw), &registry)?,
        None => saved.dpi_framing,
    };
    let layout_path = parsed.value("--layout").map(Path::new);
    let outcome = capture_one_shot_with_layout(
        &selection,
        region,
        ai_region,
        Path::new(out),
        dpi_framing,
        layout_path,
    )?;
    let displays = match layout_path {
        Some(path) => read_layout(path)?,
        None => list_displays(),
    };
    let windows = if selection.is_window() {
        list_windows()
    } else {
        Vec::new()
    };
    let mut summary = format!(
        "Captured {} at {}x{} ({}) -> {}",
        outcome.resolved.selection.label(&displays, &windows),
        outcome.resolved.width,
        outcome.resolved.height,
        outcome.format,
        outcome.out.display()
    );
    if let Some(detection) = &outcome.detection {
        summary.push_str(&format!(
            " (AI region: {}, proposed {})",
            detection.source,
            format_region(&detection.proposed)
        ));
    }
    Ok(summary)
}

/// `--detect-region`: the region one selection carries.
pub fn cli_detect_region(a: &[String]) -> R<String> {
    let parsed = parse_cli_flags(
        "--detect-region",
        a.get(2..).unwrap_or(&[]),
        &["--ai-region", "--json"],
        &["--region", "--dpi-framing", "--layout"],
        1,
    )?;
    let registry = load_registry()?;
    let saved = load_capture_settings(&registry)?;
    let selection = match parsed.positionals.first() {
        Some(spec) => SourceSelection::parse(spec)?,
        None => saved.source.clone(),
    };
    let region = match parsed.value("--region") {
        Some(text) => Some(parse_region(text)?),
        None => None,
    };
    let dpi_framing = match parsed.value("--dpi-framing") {
        Some(raw) => parse_dpi_framing_flag(Some(raw), &registry)?,
        None => saved.dpi_framing,
    };
    let layout_path = parsed.value("--layout");
    let displays = match layout_path {
        Some(path) => read_layout(Path::new(path))?,
        None => list_displays(),
    };
    let windows = if selection.is_window() {
        list_windows()
    } else {
        Vec::new()
    };
    let resolved = resolve_selection(&selection, &displays, &windows, region, dpi_framing)?;
    let assist = parsed.has("--ai-region");
    let frame = grab_frame_for_desktop(&resolved.grab, layout_path.is_some(), selection.is_window())?;
    let detection = detect_region(&frame, assist)?;
    Ok(detection.to_json().to_string())
}

/// `--capture-source`, `--capture-region`, `--capture-region-mode` and
/// `--capture-dpi-framing`: validate and persist one or more simultaneously
/// submitted capture settings atomically, rejecting any unknown trailing flags
/// or out-of-bounds region without mutating `studio.json`.
pub fn cli_set_setting_args(key: &str, a: &[String]) -> R<String> {
    let command = a.get(1).map(String::as_str).unwrap_or(key);
    const COMPANION_FLAGS: [(&str, &str); 4] = [
        ("--capture-source", SOURCE_KEY),
        ("--capture-region", REGION_KEY),
        ("--capture-region-mode", REGION_MODE_KEY),
        ("--capture-dpi-framing", DPI_FRAMING_KEY),
    ];
    let mut allowed_values: Vec<&str> = vec!["--layout"];
    for &(flag, flag_key) in &COMPANION_FLAGS {
        if flag_key != key {
            allowed_values.push(flag);
        }
    }
    let parsed = parse_cli_flags(command, a.get(2..).unwrap_or(&[]), &[], &allowed_values, 1)?;
    let value = parsed
        .positionals
        .first()
        .ok_or_else(|| format!("{command} requires a value"))?;
    let mut updates: Vec<(&str, &str)> = vec![(key, value.as_str())];
    for &(flag, flag_key) in &COMPANION_FLAGS {
        if flag_key != key {
            if let Some(v) = parsed.value(flag) {
                updates.push((flag_key, v));
            }
        }
    }
    let mut registry = load_registry()?;
    let updated = if let Some(layout_path) = parsed.value("--layout") {
        let displays = read_layout(Path::new(layout_path))?;
        let windows = list_windows();
        apply_capture_updates_with_desktop(
            &registry,
            &updates,
            Origin::Profile,
            &displays,
            &windows,
        )?
    } else {
        apply_capture_updates_live(&registry, &updates, Origin::Profile)?
    };
    save_registry(&updated)?;
    registry = updated;
    let settings = load_capture_settings(&registry)?;
    Ok(format!(
        "{} set. Effective capture settings: {}",
        key,
        settings.to_json()
    ))
}

/// `--capture-settings`: the capture settings the product runs with.
pub fn cli_show_settings(a: &[String]) -> R<String> {
    let _parsed = parse_cli_flags(
        "--capture-settings",
        a.get(2..).unwrap_or(&[]),
        &["--json"],
        &[],
        0,
    )?;
    let registry = load_registry()?;
    let settings = load_capture_settings(&registry)?;
    Ok(settings.to_json().to_string())
}

fn truncate(text: &str, width: usize) -> String {
    if text.len() <= width {
        text.to_owned()
    } else {
        format!("{}.", &text[..width.saturating_sub(1)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_rate_is_not_limited_to_240_fps() {
        let options = CompositorVideoEncodeOptions {
            fps_num: 480,
            fps_den: 1,
            ..Default::default()
        };
        assert!(options.validate_for_format(CaptureOutputFormat::Mov).is_ok());
        assert!(rate_within_limit(480, 1, 0));
        assert!(!rate_within_limit(480, 1, 240));
        assert!(rate_within_limit(480, 2, 240));
    }

    #[test]
    fn still_geometry_refuses_silent_truncation() {
        assert!(validate_still(CaptureOutputFormat::Jpeg, 65536, 1, 8, false).is_err());
        assert!(validate_still(CaptureOutputFormat::Mp4, 65, 66, 8, false).is_err());
        assert!(validate_still(CaptureOutputFormat::Mp4, 14, 66, 8, false).is_err());
        assert!(validate_still(CaptureOutputFormat::Mp4, 16, 66, 8, false).is_ok());
        assert!(validate_still(CaptureOutputFormat::Bmp, u32::MAX, 2, 8, false).is_err());
        assert!(validate_still(CaptureOutputFormat::Jpeg, 2, 2, 16, false).is_err());
        assert!(validate_still(CaptureOutputFormat::Ppm, 2, 2, 8, true).is_err());
        assert!(validate_still(CaptureOutputFormat::Png, 2, 2, 16, true).is_ok());
    }

    #[test]
    fn jpeg_encoder_honors_cancellation_before_work() {
        let frame = GrabbedFrame {
            width: 8,
            height: 8,
            bgra: vec![0; 8 * 8 * 4],
        };
        let result = encode_jpeg(&frame, &|| Err("cancelled".into()));
        assert_eq!(result.unwrap_err(), "cancelled");
    }

    fn dual_negative_mixed_dpi_displays() -> Vec<DisplayRecord> {
        vec![
            DisplayRecord {
                index: 0,
                id: "monitor:LEFT-100".into(),
                name: "Left".into(),
                x: -1920,
                y: 0,
                width: 1920,
                height: 1080,
                scale_percent: 100,
                dpi_x1000: 96_000,
                primary: false,
                bounds_are_logical: false,
            },
            DisplayRecord {
                index: 1,
                id: "monitor:PRIMARY-150".into(),
                name: "Primary".into(),
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
                scale_percent: 150,
                dpi_x1000: 144_000,
                primary: true,
                bounds_are_logical: true,
            },
        ]
    }

    #[test]
    fn negative_origin_monitor_regions_and_mixed_dpi_translate_and_validate_cleanly() {
        let displays = dual_negative_mixed_dpi_displays();
        let windows = vec![WindowRecord {
            id: 42,
            title: "Scaled Window".into(),
            pid: 1000,
            x: 100,
            y: 80,
            width: 800,
            height: 600,
            visible: true,
            monitor_index: Some(1),
        }];

        // Monitor-relative (0,0,160,120) and (16,24,320,240) on negative-origin left monitor (-1920,0)
        // translate cleanly to (-1920,0,160x120) and (-1904,24,320x240).
        let r0 = resolve_selection(
            &SourceSelection::Monitor(0),
            &displays,
            &windows,
            Some((0, 0, 160, 120)),
            true,
        )
        .unwrap();
        assert_eq!(r0.grab, CaptureRect::new(-1920, 0, 160, 120));

        let r1 = resolve_selection(
            &SourceSelection::DisplayId("monitor:LEFT-100".into()),
            &displays,
            &windows,
            Some((16, 24, 320, 240)),
            true,
        )
        .unwrap();
        assert_eq!(r1.grab, CaptureRect::new(-1904, 24, 320, 240));

        // Atomic settings updates validate and persist negative-origin monitor + region cleanly.
        let reg = SettingsRegistry::new();
        let updated = apply_capture_updates_with_desktop(
            &reg,
            &[
                (SOURCE_KEY, "monitor:0"),
                (REGION_KEY, "16,24,320,240"),
                (REGION_MODE_KEY, "manual"),
                (DPI_FRAMING_KEY, "true"),
            ],
            Origin::Profile,
            &displays,
            &windows,
        )
        .unwrap();
        let loaded = load_capture_settings(&updated).unwrap();
        assert_eq!(loaded.source, SourceSelection::DisplayId("monitor:LEFT-100".into()));
        assert_eq!(loaded.region, Some((16, 24, 320, 240)));

        // Scaled primary monitor (2560x1440 logical @ 150%) resolves to 3840x2160 physical (no black box),
        // and window on that monitor scales from logical (100,80,800x600) to physical (150,120,1200x900).
        let primary_phys = resolve_selection(
            &SourceSelection::Primary,
            &displays,
            &windows,
            None,
            true,
        )
        .unwrap();
        assert_eq!(primary_phys.grab, CaptureRect::new(0, 0, 3840, 2160));

        let win_phys = resolve_selection(
            &SourceSelection::Window(42),
            &displays,
            &windows,
            None,
            true,
        )
        .unwrap();
        assert_eq!(win_phys.grab, CaptureRect::new(150, 120, 1200, 900));
    }
}
