//! Frame protection shared by capture, standby preview and file delivery.
#[path = "mask.rs"]
pub(super) mod mask;
#[path = "recognition.rs"]
mod recognition;

use crate::screen_capture::frame::{Frame, R};
use disc_library::{
    memory_budget::{self, BudgetLease},
    settings_registry::OPERATIONS,
};
use disc_os_ffi::capture_devices::{self, CaptureRect, WindowInfo};
use serde_json::{Map, Value};
use std::sync::{Arc, Mutex, OnceLock};

pub const NAME: &str = "live_private_data_redaction";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Rect {
    pub(super) x: usize,
    pub(super) y: usize,
    pub(super) end_x: usize,
    pub(super) end_y: usize,
}

impl Rect {
    pub(super) fn full(width: usize, height: usize) -> Self {
        Self {
            x: 0,
            y: 0,
            end_x: width,
            end_y: height,
        }
    }
    pub(super) fn width(self) -> usize {
        self.end_x.saturating_sub(self.x)
    }
    pub(super) fn height(self) -> usize {
        self.end_y.saturating_sub(self.y)
    }
    pub(super) fn is_empty(self) -> bool {
        self.x >= self.end_x || self.y >= self.end_y
    }
    pub(super) fn intersect(self, other: Self) -> Self {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let end_x = self.end_x.min(other.end_x).max(x);
        let end_y = self.end_y.min(other.end_y).max(y);
        Self { x, y, end_x, end_y }
    }
    pub(super) fn union(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            end_x: self.end_x.max(other.end_x),
            end_y: self.end_y.max(other.end_y),
        }
    }
    pub(super) fn padded(self, n: usize, w: usize, h: usize) -> Self {
        // Padding is clipped only to the current frame dimensions, as documented.
        let x = self.x.saturating_sub(n).min(w);
        let y = self.y.saturating_sub(n).min(h);
        let end_x = self.end_x.saturating_add(n).min(w).max(x);
        let end_y = self.end_y.saturating_add(n).min(h).max(y);
        Self { x, y, end_x, end_y }
    }
}

#[derive(PartialEq)]
pub(super) struct Region {
    area: Rect,
    start_ms: u64,
    end_ms: Option<u64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Style {
    Solid([u16; 3]),
    Pixelate,
    Blur,
}

#[derive(PartialEq)]
pub(crate) struct Policy {
    pub(crate) enabled: bool,
    pub(super) emails: bool,
    pub(super) phones: bool,
    pub(super) cards: bool,
    pub(super) windows: Vec<u64>,
    pub(super) sources: Vec<String>,
    pub(super) regions: Vec<Region>,
    style: Style,
    strength: usize,
    padding: usize,
    contrast: usize,
    min_height: usize,
    tolerance: f64,
    pub(super) workers: usize,
}

pub(super) fn count(v: &Value, key: &str) -> R<usize> {
    v[key]
        .as_u64()
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("Invalid {key}"))
}

pub(super) fn defaults() -> Value {
    static DEFAULT: OnceLock<Value> = OnceLock::new();
    DEFAULT
        .get_or_init(|| {
            let (_, _, raw) = OPERATIONS
                .iter()
                .find(|op| op.0 == NAME)
                .expect("Redaction settings");
            serde_json::from_str(raw).expect("Redaction defaults")
        })
        .clone()
}

pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    let mut complete = defaults();
    for (key, val) in fields {
        if complete.get(key).is_none() {
            return Err(format!("Invalid redaction setting {key}"));
        }
        complete[key] = val.clone();
    }
    let policy = Policy::parse(&complete)?;
    if policy.enabled && !policy.targets() && policy.windows.is_empty() && policy.sources.is_empty()
    {
        return Err("Select a category, window or region for live protection".into());
    }
    u32::try_from(count(&complete, "bitrate_kbps")?).map_err(|_| "Invalid bitrate")?;
    Ok(())
}

pub(crate) fn selected_ids(value: &Value) -> R<Vec<String>> {
    let ids: Vec<String> = match value {
        Value::String(raw) if raw.trim().is_empty() || raw.trim() == "[]" => Vec::new(),
        Value::String(raw) => raw.split(',').map(|id| id.trim().to_owned()).collect(),
        Value::Array(ids) => ids
            .iter()
            .map(|id| match id {
                Value::String(s) => Ok(s.trim().to_owned()),
                _ => id
                    .as_u64()
                    .map(|n| n.to_string())
                    .ok_or("Expected a window ID"),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err("Expected window or studio source IDs".into()),
    };
    if ids
        .iter()
        .any(|id| id.is_empty() || id.chars().any(char::is_control))
    {
        return Err("Expected a nonempty window or studio source ID".into());
    }
    Ok(ids)
}

pub(crate) fn window_id(raw: &str) -> Option<u64> {
    let raw = raw.strip_prefix("window:").unwrap_or(raw);
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        raw.parse().ok()
    }
}

impl Policy {
    pub(super) fn parse(v: &Value) -> R<Self> {
        let flag = |k: &str| {
            v[k].as_bool()
                .ok_or_else(|| format!("Expected a boolean for {k}"))
        };
        let hex = v["color"].as_str().unwrap_or("");
        let hex = hex.strip_prefix('#').unwrap_or(hex);
        if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Use a six-digit RGB color, for example #000000".into());
        }
        let color = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        let style = match v["style"].as_str() {
            Some("solid") => {
                // Six hexadecimal RGB digits are three 8-bit channels; 257
                // maps each channel exactly across the full u16 range.
                Style::Solid([16, 8, 0].map(|shift| ((color >> shift) & 255u32) as u16 * 257))
            }
            Some("pixelate") => Style::Pixelate,
            Some("blur") => Style::Blur,
            _ => return Err("Choose solid, pixelate or blur".into()),
        };
        let mut windows = Vec::new();
        let mut sources = Vec::new();
        for id in selected_ids(&v["protected_windows"])? {
            match window_id(&id) {
                // Desktop identifiers are positive in the published schema and docs.
                Some(0) => return Err("Window IDs must be positive".into()),
                Some(n) => windows.push(n),
                None if id.starts_with("0x")
                    || id.starts_with("0X")
                    || id == "window:"
                    || id.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    return Err("Invalid window ID".into())
                }
                None => sources.push(id),
            }
        }
        let mut regions = Vec::new();
        for r in v["regions"].as_array().ok_or("Expected a region list")? {
            if let Some(key) = r
                .as_object()
                .ok_or("Expected a region object")?
                .keys()
                .find(|key| {
                    !matches!(
                        key.as_str(),
                        "x" | "y" | "width" | "height" | "start_ms" | "end_ms"
                    )
                })
            {
                return Err(format!("Unknown region field {key}"));
            }
            let x = count(r, "x")?;
            let y = count(r, "y")?;
            let width = count(r, "width")?;
            let height = count(r, "height")?;
            let time = |key: &str| {
                r.get(key)
                    .map(|n| n.as_u64().ok_or("Invalid region time"))
                    .transpose()
            };
            let start_ms = time("start_ms")?.unwrap_or_default();
            let end_ms = time("end_ms")?;
            // The schema documents nonnegative x/y, width/height >= 1, and
            // end_ms > start_ms when the end is present.
            if width == 0 || height == 0 || end_ms.is_some_and(|end| end <= start_ms) {
                return Err("A protected region needs a positive size and duration".into());
            }
            let end_x = x.checked_add(width).ok_or("Region width overflow")?;
            let end_y = y.checked_add(height).ok_or("Region height overflow")?;
            regions.push(Region {
                area: Rect { x, y, end_x, end_y },
                start_ms,
                end_ms,
            });
        }
        let workers = count(v, "workers")?;
        let strength = count(v, "strength")?;
        let min_height = count(v, "min_height")?;
        let contrast = count(v, "contrast")?;
        let tolerance = v["tolerance"]
            .as_f64()
            .ok_or("Invalid recognition tolerance")?;
        // Keep the documented parameter boundaries: strength >= 2,
        // min_height >= 1, contrast >= 1, and finite tolerance >= 0.
        // Tolerance and contrast have no configured upper limit.
        if strength < 2
            || min_height == 0
            || contrast == 0
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err("Invalid strength, minimum text height, contrast or tolerance".into());
        }
        let policy = Self {
            enabled: flag("enabled")?,
            emails: flag("emails")?,
            phones: flag("phones")?,
            cards: flag("cards")?,
            style,
            strength,
            padding: count(v, "padding")?,
            contrast,
            min_height,
            tolerance,
            windows,
            sources,
            regions,
            workers: if workers == 0 {
                memory_budget::host_cpu_cores()
            } else {
                workers
            },
        };
        Ok(policy)
    }

    fn text(&self) -> bool {
        self.emails || self.phones || self.cards
    }
    pub(crate) fn targets(&self) -> bool {
        self.text() || !self.regions.is_empty()
    }

    pub(super) fn areas(&self, picture: &impl mask::Raster, pts_ms: u64) -> R<Vec<(Rect, Kind)>> {
        let (w, h) = picture.size();
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let mut found = if self.text() {
            recognition::detect(self, picture)?
        } else {
            vec![]
        };
        let frame_bounds = Rect::full(w, h);
        for region in &self.regions {
            if pts_ms >= region.start_ms && region.end_ms.is_none_or(|end| pts_ms < end) {
                // Clip each active region to the current frame bounds as documented;
                // regions lying wholly outside the frame have an empty intersection.
                let clipped = region.area.intersect(frame_bounds);
                if !clipped.is_empty() {
                    found.push((clipped, Kind::Region));
                }
            }
        }
        for (area, _) in &mut found {
            *area = area.padded(self.padding, w, h);
        }
        found.retain(|(area, _)| !area.is_empty());
        Ok(found)
    }

    pub(crate) fn frame(&self, frame: &mut Frame) -> R<bool> {
        if self.enabled && self.targets() && frame.width > 0 && frame.height > 0 {
            let areas = self.areas(frame, frame.pts_ms)?;
            let changed = !areas.is_empty();
            mask::paint_all(self, frame, &areas)?;
            return Ok(changed);
        }
        Ok(false)
    }

    pub(crate) fn source_text(&self, frame: &mut Frame) -> R<()> {
        if self.enabled && self.text() && frame.width > 0 && frame.height > 0 {
            let mut areas = recognition::detect(self, frame)?;
            for (area, _) in &mut areas {
                *area = area.padded(self.padding, frame.width as usize, frame.height as usize);
            }
            areas.retain(|(area, _)| !area.is_empty());
            mask::paint_all(self, frame, &areas)?;
        }
        Ok(())
    }

    pub(crate) fn layer(&self, frame: &mut Frame, source: &str) -> R<()> {
        if !self.enabled {
            return Ok(());
        }
        let selected = window_id(source).is_some_and(|id| self.windows.contains(&id))
            || self
                .sources
                .iter()
                .any(|id| id == source || source.strip_prefix("window:") == Some(id));
        if selected {
            let full = Rect::full(frame.width as usize, frame.height as usize);
            mask::paint(self, frame, full)?;
        }
        Ok(())
    }

    pub(crate) fn observe(&self) -> Vec<WindowInfo> {
        if !self.enabled || self.windows.is_empty() {
            return Vec::new();
        }
        capture_devices::enumerate_windows()
    }

    // Capture origins are signed physical desktop coordinates. A selected window
    // capture can also be independent of the desktop and fill the entire buffer.
    pub(crate) fn desktop(
        &self,
        frame: &mut Frame,
        capture: CaptureRect,
        direct: Option<u64>,
        before: &[WindowInfo],
        after: &[WindowInfo],
    ) -> R<()> {
        if !self.enabled || self.windows.is_empty() {
            return Ok(());
        }
        let (w, h) = (frame.width as usize, frame.height as usize);
        if capture.width == 0 || capture.height == 0 {
            // A zero-sized desktop capture has no reliable projection extent.
            // Protect the whole nonempty output frame instead (see feature docs).
            return mask::paint(self, frame, Rect::full(w, h));
        }
        if direct.is_some_and(|id| self.windows.contains(&id))
            || before.is_empty()
            || after.is_empty()
        {
            return mask::paint(self, frame, Rect::full(w, h));
        }
        for id in &self.windows {
            let bounds = |list: &[WindowInfo]| {
                list.iter()
                    .find(|win| win.id == *id && win.visible)
                    .map(|win| win.bounds)
            };
            let (first, last) = (bounds(before), bounds(after));
            // No reliable position for a moving window between the two samples.
            if first != last {
                return mask::paint(self, frame, Rect::full(w, h));
            }
            if let Some(win) = first {
                let project = |start: i32, len: u32, base: i32, extent: u32, output: usize| {
                    let relative = i64::from(start) - i64::from(base);
                    // Project window geometry into the dynamic capture extent.
                    // Clamp both edges to the capture's exact 0..=extent range
                    // before scaling to output pixels (also documented below).
                    let clip = |n: i64| n.clamp(0, i64::from(extent)) as u64 * output as u64;
                    let extent = u64::from(extent);
                    (
                        (clip(relative) / extent) as usize,
                        clip(relative + i64::from(len)).div_ceil(extent) as usize,
                    )
                };
                let (x, end_x) = project(win.x, win.width, capture.x, capture.width, w);
                let (y, end_y) = project(win.y, win.height, capture.y, capture.height, h);
                if x < end_x && y < end_y {
                    mask::paint(
                        self,
                        frame,
                        Rect { x, y, end_x, end_y }.padded(self.padding, w, h),
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Email,
    Phone,
    Card,
    Region,
}

pub(super) fn reserve(bytes: usize) -> R<BudgetLease> {
    BudgetLease::reserve(
        "private data redaction",
        bytes as u64,
        memory_budget::shared_config().mode.is_yolo(),
    )
}

// Read the shared studio preferences at frame boundaries. Cache only a parsed
// policy, never raw pictures or recognized strings. A bad refresh fails closed.
pub(crate) fn live() -> R<Arc<Policy>> {
    type Cache = (
        std::path::PathBuf,
        Option<(std::time::SystemTime, u64)>,
        Arc<Policy>,
    );
    static CURRENT: Mutex<Option<Cache>> = Mutex::new(None);
    let path = crate::queue::home().join("studio.json");
    let stamp = match path.symlink_metadata() {
        Ok(meta) if meta.is_file() => {
            Some((meta.modified().map_err(|e| e.to_string())?, meta.len()))
        }
        Ok(_) => return Err("Invalid studio preferences file".into()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => return Err(err.to_string()),
    };
    let mut cache = CURRENT
        .lock()
        .map_err(|_| "Studio redaction settings unavailable")?;
    if let Some((old_path, old_stamp, policy)) = cache.as_ref() {
        if old_path == &path && *old_stamp == stamp {
            return Ok(policy.clone());
        }
    }
    let mut config = defaults();
    if stamp.is_some() {
        // Resolve only the persisted layers that can affect this operation.
        // A rejected value in another workflow must not take down capture.
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let document: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let document = document.as_object().ok_or("Invalid studio preferences")?;
        for layer in ["overrides", "profile"] {
            let Some(settings) = document.get(layer) else {
                continue;
            };
            let Some(raw) = settings
                .as_object()
                .ok_or("Invalid studio settings layer")?
                .get(NAME)
            else {
                continue;
            };
            let row: Map<String, Value> =
                serde_json::from_str(raw.as_str().ok_or("Invalid redaction settings")?)
                    .map_err(|e| e.to_string())?;
            validate_defaults(&row)?;
            config.as_object_mut().unwrap().extend(row);
            break;
        }
    }
    let parsed = Policy::parse(&config)?;
    // Keep the identity of an unchanged policy across unrelated settings writes.
    let policy = match cache.as_ref() {
        Some((old_path, _, old)) if old_path == &path && **old == parsed => old.clone(),
        _ => Arc::new(parsed),
    };
    *cache = Some((path, stamp, policy.clone()));
    Ok(policy)
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn recognition_tolerance_and_contrast_accept_values_above_previous_ceilings() {
        let mut config = defaults();
        config["contrast"] = json!(512);
        config["tolerance"] = json!(2.0);

        let policy = Policy::parse(&config).unwrap();

        assert_eq!(policy.contrast, 512);
        assert_eq!(policy.tolerance, 2.0);
    }
}
