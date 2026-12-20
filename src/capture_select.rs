//! Multi-monitor capture selection, DPI-aware region framing, AI-assisted
//! region detection and the settings bridge that ties them together.
//!
//! # What this module owns
//!
//! The desktop reports every display it carries and every window it can
//! see. This module turns those reports into the capture the product runs:
//! it enumerates the displays and windows, takes the selection of one or
//! several monitors or one window, resolves that selection into the physical
//! rectangle the capture engine grabs — measured by the monitor picker with
//! each display's own density — and grabs it. A manual region, an AI-assisted
//! region or neither can frame the grab, and the selection, the region, the
//! region mode and the DPI framing all ride through the settings registry
//! under the command-line, environment, configuration and GUI precedence the
//! product holds.
//!
//! # The DPI-aware framing
//!
//! A desktop that is per-monitor aware hands out the bounds of each display
//! in the pixels of that display, so a layout of two densities is one
//! gapless picture and a capture of it carries no black padding. A desktop
//! that hands them out in logical units is measured by the density of each
//! display: the picker scales every display by its own scale before the
//! scope is measured, so the region is resolved in the physical pixels of the
//! monitor it sits on. At 100% scaling both paths agree, so scaling off never
//! changes the result, and a monitor at a negative virtual-desktop position
//! keeps its own pixels.
//!
//! # The AI-assisted region
//!
//! The measured crop is the baseline and always stands complete on its own.
//! An adviser may only tighten it, inside the bounds the picker sets, and the
//! engine executes what it measures: the user's region or the measured region
//! is the authority, and the proposal is advisory. With the adviser off the
//! detection still reports the measured region.

use crate::dazzle_monitor_picker as picker;
use crate::screen_capture::basic::display_bounds_are_physical;
use crate::screen_capture::config::MonitorFocus;
use crate::disc::R;
use crate::settings_registry::{self, Origin, SettingValue, SettingsRegistry};
use disc_os_ffi::capture_devices::{
    self as devices, CaptureRect, MonitorInfo, WindowInfo,
};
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
    fn from_monitor(monitor: &MonitorInfo, index: usize) -> Self {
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
            bounds_are_logical: !display_bounds_are_physical(),
        }
    }

    /// The display as the monitor picker measures it.
    ///
    /// A desktop whose bounds are already physical pixels is measured at one
    /// hundred percent, because measuring it a second time would move it away
    /// from where it stands. A desktop that reports logical units is measured
    /// by its own density when the DPI-aware framing stands, and as reported
    /// when it does not.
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
    fn from_window(window: &WindowInfo) -> Self {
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

/// Every display the desktop reports.
pub fn list_displays() -> Vec<DisplayRecord> {
    devices::enumerate_monitors()
        .iter()
        .enumerate()
        .map(|(index, monitor)| DisplayRecord::from_monitor(monitor, index))
        .collect()
}

/// Every window the desktop reports.
pub fn list_windows() -> Vec<WindowRecord> {
    devices::enumerate_windows()
        .iter()
        .map(WindowRecord::from_window)
        .collect()
}

/// The displays a layout file describes.
///
/// A layout file carries a `displays` array; every entry names its position,
/// its size and its scale. An entry whose scale is not one hundred percent
/// reports logical units, and the DPI-aware framing scales them by that
/// density; an entry at one hundred percent reports physical pixels. This is
/// how a mixed-density desktop with a negative virtual-desktop position is
/// described and captured.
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
        records.push(DisplayRecord {
            index,
            id: entry
                .get("id")
                .and_then(V::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("layout-{index}")),
            name: entry
                .get("name")
                .and_then(V::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Display {index}")),
            x: number("x")? as i32,
            y: number("y")? as i32,
            width: number("width")? as u32,
            height: number("height")? as u32,
            scale_percent: scale,
            dpi_x1000,
            primary: entry.get("primary").and_then(V::as_bool).unwrap_or(false),
            bounds_are_logical: scale != 100,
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

/// The capture source the operator chose: the whole desktop, one monitor,
/// several monitors, the primary monitor or one window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceSelection {
    /// Follow whichever monitor shows playing video.
    Auto,
    /// Stay on the primary monitor.
    Primary,
    /// Capture every monitor at once.
    All,
    /// Capture one monitor.
    Monitor(usize),
    /// Capture several monitors at once.
    Monitors(Vec<usize>),
    /// Follow one window on the display that carries it.
    Window(u64),
}

impl SourceSelection {
    /// Read one selection spec.
    ///
    /// The spec is `auto`, `primary`, `all`, a display index or a list of
    /// indices (`0` or `0,1`), `monitor:N`, `monitors:N,M` or `window:ID`.
    pub fn parse(spec: &str) -> R<Self> {
        let spec = spec.trim();
        match spec {
            "" | "auto" => Ok(SourceSelection::Auto),
            "primary" => Ok(SourceSelection::Primary),
            "all" => Ok(SourceSelection::All),
            other => {
                if let Some(set) = other.strip_prefix("monitors:") {
                    let indices = parse_index_list(set)?;
                    return Ok(single_or_set(indices));
                }
                if let Some(one) = other.strip_prefix("monitor:") {
                    let indices = parse_index_list(one)?;
                    if indices.len() != 1 {
                        return Err("A single monitor is expected".to_owned());
                    }
                    return Ok(SourceSelection::Monitor(indices[0]));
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
            SourceSelection::Window(id) => format!("window:{id}"),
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

fn parse_index_list(text: &str) -> R<Vec<usize>> {
    let mut indices = Vec::new();
    for item in text.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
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
#[derive(Clone, Debug)]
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
        MonitorFocus::Window(id) => json!(format!("window:{id}")),
    }
}

/// Resolve one selection into the capture the product runs.
///
/// The scope is measured by the monitor picker: every display is measured by
/// its own density, the selected displays are unioned into the physical scope
/// they cover, and a manual region is clamped into that scope on the even
/// grid. The grab is the scope framed by the crop. The focus is the selection
/// as the capture engine opens it.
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
            picker::Bounds {
                x: window.x,
                y: window.y,
                width: window.width,
                height: window.height,
            }
        }
        SourceSelection::Auto | SourceSelection::All => layout.focus_scope(picker::Focus::Both)?,
        _ => {
            let chosen: Vec<usize> = match selection {
                SourceSelection::Monitor(index) => vec![*index],
                SourceSelection::Monitors(indices) => indices.clone(),
                SourceSelection::Primary => vec![primary_index(displays)],
                _ => return Err("The selection carries no monitor".to_owned()),
            };
            let mut bounds = Vec::new();
            for index in &chosen {
                let index = *index;
                if index >= layout.display_count() {
                    return Err(format!(
                        "Monitor {index} is not among the {} enumerated",
                        layout.display_count()
                    ));
                }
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

/// Clamp one manual region into the scope on the even grid: the near edges
/// round up and the far edges round down, so the region never reaches past
/// the scope and never starts before it.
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
        return Err(format!(
            "'{text}' is not a region; the region is x,y,w,h"
        ));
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
// The grab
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

/// Grab one rectangle of the desktop.
pub fn grab_frame(grab: &CaptureRect) -> R<GrabbedFrame> {
    let (width, height, bgra) = devices::capture_region_bgra(grab.clone())?;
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

/// Write one grabbed picture as a PNG.
pub fn write_png(path: &Path, frame: &GrabbedFrame, screen: &str) -> R<()> {
    let pixels: Vec<u32> = frame
        .bgra
        .chunks(4)
        .map(|pixel| {
            (u32::from(pixel[2]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[0])
        })
        .collect();
    crate::snapshot_png::write(
        &path.to_string_lossy(),
        frame.width as usize,
        frame.height as usize,
        &pixels,
        screen,
    )
    .map_err(|e| format!("The picture cannot be written to {}: {e}", path.display()))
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

/// The luma spread that separates the picture from its background, and the
/// fewest content pixels a row or column needs to count.
const CONTENT_DELTA: i32 = 32;
const CONTENT_MIN_PIXELS: usize = 2;

/// The adviser that finds the content in a frame: the region that carries the
/// picture, inside the measured crop.
///
/// The adviser reads the luma of the frame, takes the background as the most
/// common luma on the border ring of the measured crop and finds the bounding
/// box of the pixels that differ from it. It proposes how much of the
/// measured crop each side gives up to reach that box, inside the share the
/// picker allows; a crop that is all picture gives up nothing.
struct ContentAdvisor<'a> {
    luma: &'a [u8],
    width: usize,
}

impl picker::Advisor for ContentAdvisor<'_> {
    fn advise(&self, facts: &picker::CropFacts) -> Result<picker::Suggestion, String> {
        let baseline = facts.baseline;
        let left = baseline.left.max(0) as usize;
        let top = baseline.top.max(0) as usize;
        let right = (baseline.right as usize).min(self.width);
        let bottom = (baseline.bottom as usize).min(facts.height as usize);
        let width = right.saturating_sub(left);
        let height = bottom.saturating_sub(top);
        if width == 0 || height == 0 {
            return Err("The measured crop carries no picture".to_owned());
        }
        let background = border_mode(self.luma, self.width, left, top, right, bottom);
        let min_row = ((width / 64).max(CONTENT_MIN_PIXELS)) as u32;
        let min_column = ((height / 64).max(CONTENT_MIN_PIXELS)) as u32;
        let mut row_hits = vec![0u32; height];
        let mut column_hits = vec![0u32; width];
        for y in top..bottom {
            for x in left..right {
                let value = i32::from(self.luma[y * self.width + x]);
                if (value - background).abs() > CONTENT_DELTA {
                    row_hits[y - top] += 1;
                    column_hits[x - left] += 1;
                }
            }
        }
        let band = |hits: &[u32], minimum: u32| -> (usize, usize) {
            let first = hits.iter().position(|count| *count >= minimum);
            let last = hits.iter().rposition(|count| *count >= minimum);
            match (first, last) {
                (Some(first), Some(last)) => (first, last),
                _ => (0, hits.len().saturating_sub(1)),
            }
        };
        let (first_row, last_row) = band(&row_hits, min_row);
        let (first_column, last_column) = band(&column_hits, min_column);
        let share = |offset: usize, extent: usize| -> u32 {
            if extent == 0 {
                return 0;
            }
            ((100 * offset) / extent).min(picker::ADVISER_SIDE_MAX_PERCENT as usize) as u32
        };
        Ok(picker::Suggestion {
            top: share(first_row, height),
            bottom: share(height - 1 - last_row, height),
            left: share(first_column, width),
            right: share(width - 1 - last_column, width),
        })
    }
}

/// The most common luma on the border ring of one crop.
fn border_mode(luma: &[u8], width: usize, left: usize, top: usize, right: usize, bottom: usize) -> i32 {
    let mut counts = [0u32; 256];
    let mut count = |value: usize| {
        if value < luma.len() {
            counts[luma[value] as usize] += 1;
        }
    };
    for x in left..right {
        count(top * width + x);
        if bottom > top {
            count((bottom - 1) * width + x);
        }
    }
    for y in top..bottom {
        count(y * width + left);
        if right > left {
            count(y * width + right - 1);
        }
    }
    let mut best = 0usize;
    for value in 1..256 {
        if counts[value] > counts[best] {
            best = value;
        }
    }
    best as i32
}

/// Detect the region one picture carries.
///
/// The measurement removes the black bars and stands complete on its own. With
/// the adviser standing, the proposal tightens the measured crop to the
/// content the adviser finds; with the adviser off, the measured crop is the
/// proposal. The proposal is advisory: the measured region and the user's
/// region are the authority.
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
    let advisor: Option<&dyn picker::Advisor> = if assist {
        Some(&ContentAdvisor {
            luma: &luma,
            width: frame.width as usize,
        })
    } else {
        None
    };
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
// The settings bridge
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
            other => Err(format!("'{other}' is not a region mode; it is manual or ai")),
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

/// The path of the saved capture settings.
pub fn settings_path() -> PathBuf {
    crate::queue::home().join("capture-settings.json")
}

/// The registry the capture settings ride on, with the saved document loaded.
pub fn load_registry() -> SettingsRegistry {
    match SettingsRegistry::load_file(&settings_path()) {
        Ok(registry) => registry,
        Err(_) => SettingsRegistry::new(),
    }
}

/// Write the saved capture settings document.
pub fn save_registry(registry: &SettingsRegistry) -> R<()> {
    registry
        .save_file(&settings_path())
        .map_err(|e| format!("The capture settings cannot be saved: {e}"))
}

/// The environment variable that carries one capture setting.
fn env_name(key: &str) -> Option<&'static str> {
    match key {
        SOURCE_KEY => Some(SOURCE_ENV),
        REGION_KEY => Some(REGION_ENV),
        REGION_MODE_KEY => Some(REGION_MODE_ENV),
        DPI_FRAMING_KEY => Some(DPI_FRAMING_ENV),
        _ => None,
    }
}

/// One capture setting: its value and the layer it came from.
///
/// The layers are walked in the order the product holds them: the command
/// line outranks the environment, the environment outranks the saved
/// configuration and the saved configuration outranks the value the GUI
/// holds. The built-in default stands under all of them.
pub fn capture_setting(
    registry: &SettingsRegistry,
    key: &str,
) -> (SettingValue, &'static str) {
    if let Some(value) = registry.layer_value(Origin::CliOrServeSession, key) {
        return (value, "cli");
    }
    if let Some(name) = env_name(key) {
        if let Ok(text) = std::env::var(name) {
            if !text.trim().is_empty() {
                if let Some(descriptor) = registry.descriptor(key) {
                    if let Ok(value) = settings_registry::parse_text_value(descriptor.kind, &text)
                    {
                        return (value, "environment");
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
    let source_text = source
        .as_text()
        .unwrap_or("auto")
        .to_owned();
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

/// Set one capture setting: the value the run holds and the saved value that
/// persists it.
pub fn set_setting(registry: &mut SettingsRegistry, key: &str, text: &str) -> R<()> {
    let descriptor = registry
        .descriptor(key)
        .ok_or_else(|| format!("'{key}' is not a capture setting"))?;
    let value = settings_registry::parse_text_value(descriptor.kind, text)
        .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
    registry
        .set_session(key, value.clone())
        .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
    registry
        .set_profile(key, value)
        .map_err(|e| format!("'{key}' refuses '{text}': {e}"))?;
    save_registry(registry)
}

// ---------------------------------------------------------------------------
// The one-shot capture
// ---------------------------------------------------------------------------

/// What one finished capture produced.
#[derive(Clone, Debug)]
pub struct CaptureOutcome {
    /// The path the picture was written to.
    pub out: PathBuf,
    /// The resolution the capture ran.
    pub resolved: ResolvedCapture,
    /// The detection that framed the region, when the AI region stood.
    pub detection: Option<RegionDetection>,
}

/// Run one capture: resolve the selection, frame it with the region that
/// stands and write the picture.
pub fn capture_one_shot(
    selection: &SourceSelection,
    region: Option<(i32, i32, u32, u32)>,
    ai_region: bool,
    out: &Path,
    dpi_framing: bool,
) -> R<CaptureOutcome> {
    let displays = list_displays();
    let windows = list_windows();
    let mut resolved = resolve_selection(selection, &displays, &windows, region, dpi_framing)?;
    let mut detection = None;
    if resolved.crop.is_none() && ai_region {
        let frame = grab_frame(&resolved.grab)?;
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
    let frame = grab_frame(&resolved.grab)?;
    let screen = match selection {
        SourceSelection::Monitor(index) => displays
            .get(*index)
            .map(|display| display.name.clone())
            .unwrap_or_else(|| format!("Monitor {index}")),
        _ => selection.label(&displays, &windows),
    };
    write_png(out, &frame, &screen)?;
    Ok(CaptureOutcome {
        out: out.to_path_buf(),
        resolved,
        detection,
    })
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

/// The position of one flag in the argument list.
fn flag_position(a: &[String], name: &str) -> Option<usize> {
    a.iter().position(|item| item == name)
}

/// The value one flag carries, in either the `--flag VALUE` or the
/// `--flag=VALUE` shape.
fn flag_value(a: &[String], name: &str) -> Option<String> {
    if let Some(position) = flag_position(a, name) {
        if let Some(value) = a.get(position + 1) {
            if !value.starts_with("--") {
                return Some(value.clone());
            }
        }
    }
    let attached = format!("{name}=");
    a.iter().find_map(|item| item.strip_prefix(attached.as_str())).map(str::to_owned)
}

/// The displays the command line enumerates: the layout file when one is
/// named, the live desktop otherwise.
fn enumerated_displays(a: &[String]) -> R<Vec<DisplayRecord>> {
    match flag_value(a, "--layout") {
        Some(path) => read_layout(Path::new(&path)),
        None => Ok(list_displays()),
    }
}

/// `--list-displays`: every display the desktop reports.
pub fn cli_list_displays(a: &[String]) -> R<String> {
    let displays = enumerated_displays(a)?;
    let dpi_framing = framing_from_args(a);
    if a.iter().any(|item| item == "--json") {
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
            display.dpi_x1000.to_string(),
            if display.primary { "yes" } else { "no" },
        ));
    }
    Ok(lines.join("\n"))
}

/// `--list-windows`: every window the desktop reports.
pub fn cli_list_windows(a: &[String]) -> R<String> {
    let _displays = enumerated_displays(a)?;
    let windows = list_windows();
    if a.iter().any(|item| item == "--json") {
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

/// The DPI-aware framing the command line runs with: the flag when one stands,
/// the saved setting otherwise.
fn framing_from_args(a: &[String]) -> bool {
    match flag_value(a, "--dpi-framing") {
        Some(text) => matches!(text.trim(), "on" | "true" | "yes" | "1"),
        None => {
            let registry = load_registry();
            match capture_setting(&registry, DPI_FRAMING_KEY) {
                (value, _) => value.as_bool().unwrap_or(true),
            }
        }
    }
}

/// `--capture-display`: capture the selection to one picture.
pub fn cli_capture(a: &[String]) -> R<String> {
    let spec = a
        .get(2)
        .ok_or("The capture names no source: --capture-display <ids|all> --out FILE")?;
    let selection = SourceSelection::parse(spec)?;
    let region = match flag_value(a, "--region") {
        Some(text) => Some(parse_region(&text)?),
        None => None,
    };
    let ai_region = a.iter().any(|item| item == "--ai-region");
    let out = flag_value(a, "--out").ok_or("--capture-display needs --out FILE")?;
    let dpi_framing = framing_from_args(a);
    let outcome = capture_one_shot(&selection, region, ai_region, Path::new(&out), dpi_framing)?;
    let mut summary = format!(
        "Captured {} at {}x{} -> {}",
        outcome.resolved.selection.label(&list_displays(), &list_windows()),
        outcome.resolved.width,
        outcome.resolved.height,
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
    let spec = a
        .get(2)
        .ok_or("The detection names no source: --detect-region <source>")?;
    let selection = SourceSelection::parse(spec)?;
    let dpi_framing = framing_from_args(a);
    let displays = enumerated_displays(a)?;
    let windows = list_windows();
    let resolved = resolve_selection(&selection, &displays, &windows, None, dpi_framing)?;
    let assist = a.iter().any(|item| item == "--ai-region");
    let frame = grab_frame(&resolved.grab)?;
    let detection = detect_region(&frame, assist)?;
    Ok(detection.to_json().to_string())
}

/// `--capture-source`, `--capture-region`, `--capture-region-mode` and
/// `--capture-dpi-framing`: set one capture setting and persist it.
pub fn cli_set_setting(key: &str, value: &str) -> R<String> {
    let mut registry = load_registry();
    set_setting(&mut registry, key, value)?;
    let settings = load_capture_settings(&registry)?;
    Ok(format!(
        "{} set. Effective capture settings: {}",
        key,
        settings.to_json()
    ))
}

/// `--capture-settings`: the capture settings the product runs with.
pub fn cli_show_settings() -> R<String> {
    let registry = load_registry();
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