//! Private data protection at the studio compositor and recorded picture boundaries.
//! Recognition uses only pixels. Recognized text never enters the result or settings.
mod mask;
mod media;
mod recognition;
#[cfg(test)]
mod tests;

use crate::screen_capture::frame::{Frame, R};
use crate::settings_registry::{SettingValue, OPERATIONS};
use disc_library::memory_budget::{self, BudgetLease};
use disc_os_ffi::capture_devices::{self, CaptureRect, WindowInfo};
use serde_json::{json, Map, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};

pub const NAME: &str = "live_private_data_redaction";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Rect {
    x: usize,
    y: usize,
    end_x: usize,
    end_y: usize,
}

impl Rect {
    fn full(width: usize, height: usize) -> Self {
        Self {
            x: 0,
            y: 0,
            end_x: width,
            end_y: height,
        }
    }
    fn width(self) -> usize {
        self.end_x - self.x
    }
    fn height(self) -> usize {
        self.end_y - self.y
    }
    fn union(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            end_x: self.end_x.max(other.end_x),
            end_y: self.end_y.max(other.end_y),
        }
    }
    fn padded(self, n: usize, w: usize, h: usize) -> Self {
        Self {
            x: self.x.saturating_sub(n),
            y: self.y.saturating_sub(n),
            end_x: self.end_x.saturating_add(n).min(w),
            end_y: self.end_y.saturating_add(n).min(h),
        }
    }
}

struct Region {
    area: Rect,
    start_ms: u64,
    end_ms: Option<u64>,
}

#[derive(Clone, Copy)]
enum Style {
    Solid([u16; 3]),
    Pixelate,
    Blur,
}

pub(crate) struct Policy {
    pub(crate) enabled: bool,
    emails: bool,
    phones: bool,
    cards: bool,
    windows: Vec<u64>,
    sources: Vec<String>,
    regions: Vec<Region>,
    style: Style,
    strength: usize,
    padding: usize,
    contrast: u8,
    min_height: usize,
    tolerance: f64,
    workers: usize,
}

fn count(v: &Value, key: &str) -> R<usize> {
    v[key]
        .as_u64()
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("Invalid {key}"))
}

fn defaults() -> Value {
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

pub fn visible(action: &str, key: &str) -> bool {
    match (action, key) {
        ("status" | "windows", _) => false,
        ("configure", "enabled" | "protected_windows") => true,
        (_, "enabled" | "protected_windows") => false,
        ("apply" | "preview", "source" | "output" | "overwrite") => true,
        ("preview", "frame") | ("apply", "bitrate_kbps") => true,
        (_, "source" | "output" | "overwrite" | "frame" | "bitrate_kbps") => false,
        _ => true,
    }
}

pub fn validate_fields(fields: &Map<String, Value>) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if let Some(k) = fields
        .keys()
        .find(|k| *k != "action" && !visible(action, k))
    {
        return Err(format!("{k} does not apply to {action}"));
    }
    Ok(())
}

pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    let mut complete = defaults();
    for (key, val) in fields {
        if complete.get(key).is_none() {
            return Err(format!("Invalid redaction setting {key}"));
        }
        complete[key] = val.clone();
    }
    Policy::parse(&complete).map(|_| ())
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

fn window_id(raw: &str) -> Option<u64> {
    let raw = raw.strip_prefix("window:").unwrap_or(raw);
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        raw.parse().ok()
    }
}

impl Policy {
    fn parse(v: &Value) -> R<Self> {
        let flag = |k: &str| {
            v[k].as_bool()
                .ok_or_else(|| format!("Expected a boolean for {k}"))
        };
        let hex = v["color"].as_str().unwrap_or("").trim_start_matches('#');
        if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Use a six-digit RGB color, for example #000000".into());
        }
        let color = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
        let style = match v["style"].as_str() {
            Some("solid") => {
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
                Some(0) => return Err("Window IDs must be positive".into()),
                Some(n) => windows.push(n),
                None if id.starts_with("0x") || id.bytes().all(|b| b.is_ascii_digit()) => {
                    return Err("Invalid window ID".into())
                }
                None => sources.push(id),
            }
        }
        let mut regions = Vec::new();
        for r in v["regions"].as_array().ok_or("Expected a region list")? {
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
        if strength < 2
            || min_height == 0
            || !(1..=255).contains(&contrast)
            || !(0.0..=1.0).contains(&tolerance)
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
            contrast: contrast as u8,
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

    fn areas(&self, picture: &impl mask::Raster, pts_ms: u64) -> R<Vec<(Rect, Kind)>> {
        let (w, h) = picture.size();
        let mut found = if self.text() {
            recognition::detect(self, picture)?
        } else {
            vec![]
        };
        for region in &self.regions {
            if pts_ms >= region.start_ms && region.end_ms.is_none_or(|end| pts_ms < end) {
                if region.area.x >= w || region.area.y >= h {
                    return Err("A protected region lies outside the frame".into());
                }
                found.push((region.area, Kind::Region));
            }
        }
        for (area, _) in &mut found {
            *area = area.padded(self.padding, w, h);
        }
        Ok(found)
    }

    pub(crate) fn frame(&self, frame: &mut Frame) -> R<bool> {
        if self.enabled && self.targets() {
            let areas = self.areas(frame, frame.pts_ms)?;
            let changed = !areas.is_empty();
            for (area, _) in areas {
                mask::paint(self, frame, area)?;
            }
            return Ok(changed);
        }
        Ok(false)
    }

    pub(crate) fn source_text(&self, frame: &mut Frame) -> R<()> {
        if self.enabled && self.text() {
            for (area, _) in recognition::detect(self, frame)? {
                let area = area.padded(self.padding, frame.width as usize, frame.height as usize);
                mask::paint(self, frame, area)?;
            }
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
                    let clip = |n: i64| n.clamp(0, i64::from(extent)) as u64 * output as u64;
                    let extent = u64::from(extent.max(1));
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
enum Kind {
    Email,
    Phone,
    Card,
    Region,
}

fn reserve(bytes: usize) -> R<BudgetLease> {
    BudgetLease::reserve(
        "private data redaction",
        bytes as u64,
        memory_budget::shared_config().mode.is_yolo(),
    )
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Redaction cancelled".into());
    }
    Ok(())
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
    let path = crate::engine_cli::studio_settings_path();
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
        let raw = crate::engine_cli::runtime_settings()?
            .get_text(NAME)
            .map_err(|e| e.to_string())?;
        let settings = crate::engine_cli::operation_defaults(NAME, &raw)?;
        config.as_object_mut().unwrap().extend(settings);
    }
    let policy = Arc::new(Policy::parse(&config)?);
    *cache = Some((path, stamp, policy.clone()));
    Ok(policy)
}

pub(crate) fn operation(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancel(cancel)?;
    let action = request["action"].as_str().unwrap_or("status");
    let policy = Policy::parse(request)?;
    match action {
        "preview" | "apply" => media::process(request, &policy, cancel),
        "windows" => {
            let windows = capture_devices::enumerate_windows().into_iter().filter(|w| w.visible).map(|w|
                json!({"id":w.id,"monitor":w.monitor_index,"x":w.bounds.x,"y":w.bounds.y,
                       "width":w.bounds.width,"height":w.bounds.height,"protected":policy.windows.contains(&w.id)})
            ).collect::<Vec<_>>();
            Ok(json!({"operation":NAME,"action":action,"windows":windows}))
        }
        "configure" | "status" => {
            if action == "configure" {
                if policy.enabled
                    && !policy.targets()
                    && policy.windows.is_empty()
                    && policy.sources.is_empty()
                {
                    return Err("Select a category, window or region for live protection".into());
                }
                let mut config = request.clone();
                config.as_object_mut().unwrap().remove("action");
                config["protected_windows"] = json!(selected_ids(&config["protected_windows"])?);
                let _lock = crate::engine_cli::lock_studio_settings()?;
                let mut registry = crate::engine_cli::runtime_settings()?;
                registry
                    .set_user(NAME, SettingValue::Text(config.to_string()))
                    .map_err(|e| e.to_string())?;
                check_cancel(cancel)?;
                crate::engine_cli::save_studio_settings_unlocked(&registry, &crate::queue::home())?;
            }
            Ok(
                json!({"operation":NAME,"action":action,"enabled":policy.enabled,"style":request["style"],
                "emails":policy.emails,"phones":policy.phones,"cards":policy.cards,
                "protected_windows":policy.windows.len()+policy.sources.len(),"regions":policy.regions.len(),
                "workers":policy.workers}),
            )
        }
        _ => Err("Unknown redaction action".into()),
    }
}
