//! Source scroll: a per-source studio filter that moves one source's
//! picture across its layer over elapsed time.
//!
//! The filter scrolls the picture of a single source - an image, a text
//! crawl or a video - at a steady rate, in both axes and in both
//! directions: a source can crawl left, right, up, down or diagonally at
//! any fractional speed. The position is integrated from the elapsed
//! milliseconds the compositor hands the source, never counted in frames,
//! so fractional frame rates (29.97, 23.976 and the like) need no special
//! case, and the live preview, the recording and every streaming output
//! show the same scroll position for the same moment of the timeline.
//!
//! A scrolling picture has edges. In `wrap` mode the picture tiles and
//! what leaves one edge re-enters at the opposite one; in `transparent`
//! mode the picture is finite and the uncovered edges stay transparent.
//! Optional per-axis bounds pin how far the picture may travel, so a
//! crawl can stop at the end of its text. A scroll can be paused and
//! resumed where it stands, and reset to its start.
//!
//! Nothing here reaches for a device, a file or a network. The filter is
//! plain arithmetic over the picture the source already produced, so the
//! same code serves the studio compositor, the command line and the
//! served operation surface.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use serde_json::{json, Map, Value as V};

/// The result type every fallible call in this module answers with.
pub type R<T> = Result<T, String>;

/// The edges a source uncovers while it scrolls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrollEdgeMode {
    /// The picture tiles: what leaves one edge re-enters at the opposite one.
    Wrap,
    /// The picture is finite: the uncovered edges stay transparent.
    Transparent,
}

impl ScrollEdgeMode {
    /// The stable name the settings registry and the wire use.
    pub fn as_str(self) -> &'static str {
        match self {
            ScrollEdgeMode::Wrap => "wrap",
            ScrollEdgeMode::Transparent => "transparent",
        }
    }

    /// Read an edge mode from a saved or requested value.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wrap" | "loop" => Ok(ScrollEdgeMode::Wrap),
            "transparent" => Ok(ScrollEdgeMode::Transparent),
            other => Err(format!(
                "Unknown scroll edge mode {other:?}: use wrap or transparent"
            )),
        }
    }
}

/// How far one axis of a source may travel while it scrolls, in pixels of
/// picture displacement. Both ends are signed: a negative end lets the
/// picture move against the axis it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollAxisBounds {
    /// The smallest displacement the axis may reach.
    pub min: f64,
    /// The largest displacement the axis may reach.
    pub max: f64,
}

impl ScrollAxisBounds {
    /// Refuse a span the filter cannot express.
    pub fn validate(&self) -> R<()> {
        if !self.min.is_finite() || !self.max.is_finite() {
            return Err("The scroll bounds must be finite numbers".into());
        }
        if self.min > self.max {
            return Err(format!(
                "The scroll bounds run backwards: min {} is above max {}",
                self.min, self.max
            ));
        }
        Ok(())
    }

    /// The span as the settings registry and the wire carry it.
    pub fn to_json(&self) -> V {
        json!({ "min": self.min, "max": self.max })
    }

    /// Read a span from a saved or requested value.
    pub fn from_value(value: &V) -> R<Self> {
        let Some(map) = value.as_object() else {
            return Err("The scroll bounds must be an object with min and max".into());
        };
        let mut min = None;
        let mut max = None;
        for (key, entry) in map {
            match key.as_str() {
                "min" => {
                    min = Some(
                        entry
                            .as_f64()
                            .ok_or("The scroll bounds minimum must be a number")?,
                    );
                }
                "max" => {
                    max = Some(
                        entry
                            .as_f64()
                            .ok_or("The scroll bounds maximum must be a number")?,
                    );
                }
                other => {
                    return Err(format!(
                        "Unknown scroll bounds field {other:?}: use min or max"
                    ));
                }
            }
        }
        let bounds = Self {
            min: min.ok_or("The scroll bounds need a minimum")?,
            max: max.ok_or("The scroll bounds need a maximum")?,
        };
        bounds.validate()?;
        Ok(bounds)
    }
}

/// The optional per-axis travel limits of one scroll.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScrollBounds {
    /// The horizontal travel limits, when they are set.
    pub x: Option<ScrollAxisBounds>,
    /// The vertical travel limits, when they are set.
    pub y: Option<ScrollAxisBounds>,
}

impl ScrollBounds {
    /// Refuse spans the filter cannot express.
    pub fn validate(&self) -> R<()> {
        if let Some(bounds) = self.x {
            bounds.validate()?;
        }
        if let Some(bounds) = self.y {
            bounds.validate()?;
        }
        Ok(())
    }

    /// The bounds as the settings registry and the wire carry them. An axis
    /// without limits is carried as `null`, so the shape is stable.
    pub fn to_json(&self) -> V {
        json!({
            "x": self.x.map(|bounds| bounds.to_json()),
            "y": self.y.map(|bounds| bounds.to_json()),
        })
    }

    /// Read the bounds from a saved or requested value. Either axis may be
    /// absent or `null`; a bounds object with neither is no bounds at all.
    pub fn from_value(value: &V) -> R<Self> {
        if value.is_null() {
            return Ok(Self::default());
        }
        let Some(map) = value.as_object() else {
            return Err("The scroll bounds must be an object with optional x and y".into());
        };
        let mut out = Self::default();
        for (key, entry) in map {
            match key.as_str() {
                "x" => {
                    out.x = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                "y" => {
                    out.y = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                other => {
                    return Err(format!("Unknown scroll bounds axis {other:?}: use x or y"));
                }
            }
        }
        out.validate()?;
        Ok(out)
    }

    /// Read the bounds from a saved JSON document. Empty text means no bounds.
    pub fn from_json_text(raw: &str) -> R<Self> {
        let text = raw.trim();
        if text.is_empty() {
            return Ok(Self::default());
        }
        let value: V = serde_json::from_str(text)
            .map_err(|e| format!("The scroll bounds are not valid JSON: {e}"))?;
        Self::from_value(&value)
    }

    /// Refuse a saved bounds document the filter cannot read.
    pub fn validate_json_text(raw: &str) -> R<()> {
        Self::from_json_text(raw).map(|_| ())
    }
}

/// The scroll one source carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScrollSpec {
    /// Whether the scroll applies at all. A disabled scroll holds still.
    pub enabled: bool,
    /// The horizontal speed in pixels per second. Positive moves the
    /// picture right, negative moves it left.
    pub speed_x: f64,
    /// The vertical speed in pixels per second. Positive moves the picture
    /// down, negative moves it up.
    pub speed_y: f64,
    /// The edges the scroll uncovers.
    pub edge_mode: ScrollEdgeMode,
    /// The optional per-axis travel limits.
    pub bounds: ScrollBounds,
    /// Whether the scroll stands still where it is. A paused scroll keeps
    /// its position; resuming continues from there.
    pub paused: bool,
}

impl Default for ScrollSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            speed_x: 0.0,
            speed_y: 0.0,
            edge_mode: ScrollEdgeMode::Transparent,
            bounds: ScrollBounds::default(),
            paused: false,
        }
    }
}

impl ScrollSpec {
    /// A scroll that holds still.
    pub fn disabled() -> Self {
        Self::default()
    }

    /// An enabled scroll at the given per-axis speeds, in pixels per
    /// second. Positive horizontal moves right, positive vertical moves
    /// down; either may be negative.
    pub fn new(speed_x: f64, speed_y: f64) -> Self {
        Self {
            enabled: true,
            speed_x,
            speed_y,
            ..Self::default()
        }
    }

    /// Refuse a scroll the filter cannot express.
    pub fn validate(&self) -> R<()> {
        for (name, speed) in [("speed_x", self.speed_x), ("speed_y", self.speed_y)] {
            if !speed.is_finite() {
                return Err(format!("The scroll {name} must be a finite number"));
            }
        }
        self.bounds.validate()
    }

    /// The scroll as the settings registry and the wire carry it.
    pub fn to_json(&self) -> V {
        let bounds = self.bounds.to_json();
        json!({
            "enabled": self.enabled,
            "speed_x": self.speed_x,
            "speed_y": self.speed_y,
            "edge_mode": self.edge_mode.as_str(),
            "bounds_x": bounds.get("x").cloned().unwrap_or(V::Null),
            "bounds_y": bounds.get("y").cloned().unwrap_or(V::Null),
            "paused": self.paused,
        })
    }

    /// Read a scroll from a saved or requested value.
    pub fn from_value(value: &V) -> R<Self> {
        let Some(map) = value.as_object() else {
            return Err("The scroll spec must be an object".into());
        };
        let mut spec = Self::default();
        for (key, entry) in map {
            match key.as_str() {
                "enabled" => {
                    spec.enabled = entry
                        .as_bool()
                        .ok_or("The scroll enabled flag must be true or false")?;
                }
                "speed_x" => {
                    spec.speed_x = entry
                        .as_f64()
                        .ok_or("The scroll horizontal speed must be a number")?;
                }
                "speed_y" => {
                    spec.speed_y = entry
                        .as_f64()
                        .ok_or("The scroll vertical speed must be a number")?;
                }
                "edge_mode" => {
                    let raw = entry.as_str().ok_or("The scroll edge mode must be text")?;
                    spec.edge_mode = ScrollEdgeMode::parse(raw)?;
                }
                "bounds_x" => {
                    spec.bounds.x = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                "bounds_y" => {
                    spec.bounds.y = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                "paused" => {
                    spec.paused = entry
                        .as_bool()
                        .ok_or("The scroll paused flag must be true or false")?;
                }
                other => {
                    return Err(format!(
                        "Unknown scroll field {other:?}: use enabled, speed_x, speed_y, edge_mode, bounds_x, bounds_y or paused"
                    ));
                }
            }
        }
        spec.validate()?;
        Ok(spec)
    }

    /// Read a scroll from a saved JSON document.
    pub fn parse(raw: &str) -> R<Self> {
        let value: V =
            serde_json::from_str(raw).map_err(|e| format!("The scroll is not valid JSON: {e}"))?;
        Self::from_value(&value)
    }
}

/// One source's scroll state: the spec it carries and the position the
/// elapsed clock has carried it to.
///
/// The position is integrated from the elapsed milliseconds the compositor
/// hands the source. Changing a speed, pausing or resuming never restarts
/// the picture; only an explicit reset takes it back to its start. The
/// state is plain arithmetic, so a given timeline always produces the same
/// position no matter which output asks for it.
#[derive(Clone, Debug, Default)]
pub struct ScrollEngine {
    spec: Option<ScrollSpec>,
    elapsed_ms: u64,
    offset_x: f64,
    offset_y: f64,
    last_pts_ms: Option<u64>,
}

impl ScrollEngine {
    /// An engine that carries no scroll.
    pub fn new() -> Self {
        Self::default()
    }

    /// Give the source a scroll. The picture keeps its position: changing
    /// the speed changes how fast it travels from where it stands, not
    /// where it starts.
    pub fn set_spec(&mut self, spec: ScrollSpec) -> R<()> {
        spec.validate()?;
        self.spec = Some(spec);
        Ok(())
    }

    /// Take the scroll away and start over.
    pub fn clear(&mut self) {
        self.spec = None;
        self.elapsed_ms = 0;
        self.offset_x = 0.0;
        self.offset_y = 0.0;
        self.last_pts_ms = None;
    }

    /// Take the picture back to its start, keeping the scroll it carries.
    pub fn reset(&mut self) {
        self.elapsed_ms = 0;
        self.offset_x = 0.0;
        self.offset_y = 0.0;
        self.last_pts_ms = None;
    }

    /// Whether the source carries a scroll.
    pub fn has_spec(&self) -> bool {
        self.spec.is_some()
    }

    /// The scroll the source carries.
    pub fn spec(&self) -> Option<ScrollSpec> {
        self.spec
    }

    /// The milliseconds the elapsed clock has carried the picture.
    pub fn elapsed_ms(&self) -> u64 {
        self.elapsed_ms
    }

    /// The picture's position in pixels of displacement.
    pub fn offset(&self) -> (f64, f64) {
        (self.offset_x, self.offset_y)
    }

    /// Carry the picture forward to one point of the timeline.
    ///
    /// The first sight of a timeline records where the clock stands; every
    /// later sight moves the picture by the speed times the time that has
    /// passed since, inside the bounds, unless the scroll is disabled or
    /// paused. A timeline that stands still or runs backwards moves
    /// nothing.
    pub fn advance(&mut self, pts_ms: u64) {
        let moving = self
            .spec
            .as_ref()
            .is_some_and(|spec| spec.enabled && !spec.paused);
        if let (true, Some(last)) = (moving, self.last_pts_ms) {
            let delta = pts_ms.saturating_sub(last);
            if delta > 0 {
                if let Some(spec) = self.spec.as_mut() {
                    let seconds = delta as f64 / 1000.0;
                    self.offset_x =
                        step_offset(self.offset_x, spec.speed_x, seconds, spec.bounds.x);
                    self.offset_y =
                        step_offset(self.offset_y, spec.speed_y, seconds, spec.bounds.y);
                }
                self.elapsed_ms = self.elapsed_ms.saturating_add(delta);
            }
        }
        self.last_pts_ms = Some(pts_ms);
    }

    /// What the source's scroll is doing right now.
    pub fn report(&self, source: &str) -> Option<ScrollReport> {
        let spec = self.spec.as_ref()?;
        Some(ScrollReport {
            source: source.to_owned(),
            elapsed_ms: self.elapsed_ms,
            offset_x: self.offset_x,
            offset_y: self.offset_y,
            paused: spec.paused,
            edge_mode: spec.edge_mode,
        })
    }
}

/// What one source's scroll is doing right now.
#[derive(Clone, Debug, PartialEq)]
pub struct ScrollReport {
    /// The source the report belongs to.
    pub source: String,
    /// The milliseconds the elapsed clock has carried the picture.
    pub elapsed_ms: u64,
    /// The horizontal displacement in pixels.
    pub offset_x: f64,
    /// The vertical displacement in pixels.
    pub offset_y: f64,
    /// Whether the scroll stands still where it is.
    pub paused: bool,
    /// The edges the scroll uncovers.
    pub edge_mode: ScrollEdgeMode,
}

impl ScrollReport {
    /// The report as the surfaces carry it.
    pub fn to_json(&self) -> V {
        json!({
            "source": self.source,
            "elapsed_ms": self.elapsed_ms,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "paused": self.paused,
            "edge_mode": self.edge_mode.as_str(),
        })
    }
}

/// Integrate one scroll axis forward safely for any finite speed and elapsed
/// time, saturating to the configured bounds or finite `f64` limits if
/// multiplication or addition would overflow floating-point range.
fn step_offset(current: f64, speed: f64, seconds: f64, bounds: Option<ScrollAxisBounds>) -> f64 {
    let delta = speed * seconds;
    let next = current + delta;
    if let Some(bounds) = bounds {
        if next.is_finite() {
            next.clamp(bounds.min, bounds.max)
        } else if delta.is_sign_positive() || (delta == 0.0 && current.is_sign_positive()) {
            bounds.max
        } else {
            bounds.min
        }
    } else if next.is_finite() {
        next
    } else if delta.is_sign_positive() || (delta == 0.0 && current.is_sign_positive()) {
        f64::MAX
    } else {
        -f64::MAX
    }
}

/// Move one picture to where the scroll has carried it.
///
/// Every output pixel samples the source picture one displacement back,
/// so a positive displacement moves the picture right and down. In wrap
/// mode the picture tiles and the sampling wraps at every edge; in
/// transparent mode the picture is finite and the pixels it uncovers stay
/// transparent.
///
/// The picture is carried as a raw BGRA buffer so this filter stays plain
/// arithmetic that the studio compositor, the command line and the served
/// surface all reach the same way. The answer is a buffer of the same size,
/// zero-filled where the scroll uncovers a pixel.
pub fn scroll_pixels(
    bgra: &[u8],
    width: u32,
    height: u32,
    spec: &ScrollSpec,
    offset: (f64, f64),
) -> Vec<u8> {
    let width = width as usize;
    let height = height as usize;
    let Some(pixel_count) = width.checked_mul(height) else {
        return Vec::new();
    };
    let Some(byte_len) = pixel_count.checked_mul(4) else {
        return Vec::new();
    };
    let mut out = vec![0u8; byte_len];
    if width == 0 || height == 0 || bgra.len() < byte_len || !spec.enabled {
        return out;
    }
    let off_x = offset.0.round();
    let off_y = offset.1.round();
    match spec.edge_mode {
        ScrollEdgeMode::Wrap => {
            if !off_x.is_finite() || !off_y.is_finite() {
                return out;
            }
            let wrap_x = (off_x.rem_euclid(width as f64) as usize) % width;
            let wrap_y = (off_y.rem_euclid(height as f64) as usize) % height;
            for row in 0..height {
                let sy = (row + height - wrap_y) % height;
                let src_row = sy * width;
                let dst_row = row * width;
                for column in 0..width {
                    let sx = (column + width - wrap_x) % width;
                    let from = (src_row + sx) * 4;
                    let to = (dst_row + column) * 4;
                    out[to..to + 4].copy_from_slice(&bgra[from..from + 4]);
                }
            }
        }
        ScrollEdgeMode::Transparent => {
            if !off_x.is_finite()
                || !off_y.is_finite()
                || off_x.abs() >= width as f64
                || off_y.abs() >= height as f64
            {
                return out;
            }
            let shift_x = off_x as isize;
            let shift_y = off_y as isize;
            let w_isize = width as isize;
            let h_isize = height as isize;
            for row in 0..height {
                let sy = row as isize - shift_y;
                if sy < 0 || sy >= h_isize {
                    continue;
                }
                let src_row = (sy as usize) * width;
                let dst_row = row * width;
                for column in 0..width {
                    let sx = column as isize - shift_x;
                    if sx < 0 || sx >= w_isize {
                        continue;
                    }
                    let from = (src_row + sx as usize) * 4;
                    let to = (dst_row + column) * 4;
                    out[to..to + 4].copy_from_slice(&bgra[from..from + 4]);
                }
            }
        }
    }
    out
}

/// The per-source scrolls a running capture applies.
///
/// The capture owns one of these and registers it, so a scroll set while
/// the capture runs reaches the compositor on the next frame.
#[derive(Clone, Debug, Default)]
pub struct ScrollControl {
    default: ScrollSpec,
    specs: BTreeMap<String, ScrollSpec>,
    reports: Vec<ScrollReport>,
    generation: u64,
    reset_epoch: u64,
    source_reset_epochs: BTreeMap<String, u64>,
}

impl ScrollControl {
    /// A control that holds no scroll.
    pub fn new() -> Self {
        Self::default()
    }

    /// The scroll every source carries until it is given its own.
    pub fn default_spec(&self) -> &ScrollSpec {
        &self.default
    }

    /// Give every source a scroll.
    pub fn set_default(&mut self, spec: ScrollSpec) {
        self.default = spec;
        self.generation = self.generation.wrapping_add(1);
    }

    /// The scroll each source carries.
    pub fn specs(&self) -> &BTreeMap<String, ScrollSpec> {
        &self.specs
    }

    /// The scroll one source carries, or the default when it has none of
    /// its own.
    pub fn spec(&self, source: &str) -> Option<&ScrollSpec> {
        self.specs.get(source).or(Some(&self.default))
    }

    /// The scroll one source carries of its own, when it carries one.
    pub fn own_spec(&self, source: &str) -> Option<&ScrollSpec> {
        self.specs.get(source)
    }

    /// Give one source a scroll.
    pub fn set(&mut self, source: &str, spec: ScrollSpec) {
        self.specs.insert(source.to_owned(), spec);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Take a source's scroll away. Answers whether there was one.
    pub fn clear(&mut self, source: &str) -> bool {
        let removed = self.specs.remove(source).is_some();
        if removed {
            self.generation = self.generation.wrapping_add(1);
        }
        removed
    }

    /// Take every scroll away.
    pub fn clear_all(&mut self) {
        if self.specs.is_empty() && !self.default.enabled {
            return;
        }
        self.specs.clear();
        self.default = ScrollSpec::disabled();
        self.generation = self.generation.wrapping_add(1);
    }

    /// The counter that changes whenever the scrolls change, so a capture
    /// can skip the work of applying an unchanged set.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Ask every scrolling source to take its picture back to its start.
    pub fn request_reset(&mut self) {
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
    }

    /// The counter that changes whenever a reset is asked for.
    pub fn reset_epoch(&self) -> u64 {
        self.reset_epoch
    }

    /// Ask one scrolling source to take its picture back to its start.
    pub fn request_reset_source(&mut self, source: &str) {
        let entry = self
            .source_reset_epochs
            .entry(source.to_owned())
            .or_insert(0);
        *entry = entry.wrapping_add(1);
    }

    /// The per-source counters that change whenever one source's reset is
    /// asked for. A source absent from the map has never been reset on its
    /// own; its counter starts at zero when it is.
    pub fn source_reset_epochs(&self) -> &BTreeMap<String, u64> {
        &self.source_reset_epochs
    }

    /// What every source's scroll is doing right now, as the capture sees it.
    pub fn reports(&self) -> &[ScrollReport] {
        &self.reports
    }

    /// Keep the state of the running capture's scrolls up to date.
    pub fn set_reports(&mut self, reports: Vec<ScrollReport>) {
        self.reports = reports;
    }
}

static ACTIVE: OnceLock<Mutex<Option<Weak<Mutex<ScrollControl>>>>> = OnceLock::new();

fn active_slot() -> &'static Mutex<Option<Weak<Mutex<ScrollControl>>>> {
    ACTIVE.get_or_init(|| Mutex::new(None))
}

/// Publish a capture's control as the active one for in-process commands.
pub fn register_active(control: &Arc<Mutex<ScrollControl>>) {
    if let Ok(mut slot) = active_slot().lock() {
        *slot = Some(Arc::downgrade(control));
    }
}

/// Remove a control from the active slot when it is still the registered one.
pub fn clear_active(control: &Arc<Mutex<ScrollControl>>) {
    if let Ok(mut slot) = active_slot().lock() {
        let still_active = slot
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|active| Arc::ptr_eq(&active, control));
        if still_active {
            *slot = None;
        }
    }
}

/// The active capture's control, when a capture is running in this process.
pub fn active_control() -> Option<Arc<Mutex<ScrollControl>>> {
    let slot = active_slot().lock().ok()?;
    slot.as_ref().and_then(Weak::upgrade)
}

/// Give the running capture a scroll.
///
/// Without a source the scroll becomes the one every source carries; with
/// a source it becomes that source's own scroll. Answers whether a capture
/// was running to take it.
pub fn apply_to_active(source: Option<&str>, spec: ScrollSpec) -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    match source {
        Some(source) => {
            held.set(source, spec);
            true
        }
        None => {
            held.set_default(spec);
            true
        }
    }
}

/// Take a scroll away from the running capture.
///
/// Without a source every scroll goes; with a source only that source's
/// scroll does. Answers whether a capture was running to take it.
pub fn clear_in_active(source: Option<&str>) -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    match source {
        Some(source) => {
            held.clear(source);
            true
        }
        None => {
            held.clear_all();
            true
        }
    }
}

/// Ask the running capture to take every scrolling picture back to its
/// start. Answers whether a capture was running to take it.
pub fn reset_in_active() -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    held.request_reset();
    true
}

/// Ask the running capture to take one scrolling picture back to its start.
/// Answers whether a capture was running to take it.
pub fn reset_in_active_source(source: &str) -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    held.request_reset_source(source);
    true
}

/// The fields one source's override may carry.
const SOURCE_FIELDS: [&str; 7] = [
    "enabled",
    "speed_x",
    "speed_y",
    "edge_mode",
    "bounds_x",
    "bounds_y",
    "paused",
];

/// Read one source's override from a saved object.
fn spec_from_object(source: &str, value: &V) -> R<ScrollSpec> {
    let Some(map) = value.as_object() else {
        return Err(format!(
            "The scroll for {source} must be an object with the scroll fields"
        ));
    };
    for key in map.keys() {
        if !SOURCE_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown scroll field {key:?} for {source}: use {}",
                SOURCE_FIELDS.join(", ")
            ));
        }
    }
    let mut spec = ScrollSpec::default();
    // An override exists to change the source's behaviour, so it applies
    // unless it says the scroll is off.
    spec.enabled = true;
    if let Some(enabled) = map.get("enabled") {
        spec.enabled = enabled
            .as_bool()
            .ok_or_else(|| format!("The scroll enabled flag for {source} must be true or false"))?;
    }
    if let Some(speed_x) = map.get("speed_x") {
        spec.speed_x = speed_x
            .as_f64()
            .ok_or_else(|| format!("The scroll horizontal speed for {source} must be a number"))?;
    }
    if let Some(speed_y) = map.get("speed_y") {
        spec.speed_y = speed_y
            .as_f64()
            .ok_or_else(|| format!("The scroll vertical speed for {source} must be a number"))?;
    }
    if let Some(edge_mode) = map.get("edge_mode") {
        let raw = edge_mode
            .as_str()
            .ok_or_else(|| format!("The scroll edge mode for {source} must be text"))?;
        spec.edge_mode = ScrollEdgeMode::parse(raw)?;
    }
    if let Some(bounds_x) = map.get("bounds_x") {
        spec.bounds.x = match bounds_x {
            V::Null => None,
            other => Some(
                ScrollAxisBounds::from_value(other)
                    .map_err(|e| format!("The scroll bounds_x for {source}: {e}"))?,
            ),
        };
    }
    if let Some(bounds_y) = map.get("bounds_y") {
        spec.bounds.y = match bounds_y {
            V::Null => None,
            other => Some(
                ScrollAxisBounds::from_value(other)
                    .map_err(|e| format!("The scroll bounds_y for {source}: {e}"))?,
            ),
        };
    }
    if let Some(paused) = map.get("paused") {
        spec.paused = paused
            .as_bool()
            .ok_or_else(|| format!("The scroll paused flag for {source} must be true or false"))?;
    }
    spec.validate()
        .map_err(|e| format!("The scroll for {source}: {e}"))?;
    Ok(spec)
}

/// Read the per-source overrides from a saved document.
///
/// The document maps a source id to the scroll that source carries. Every
/// source in it overrides the default scroll.
pub fn parse_sources_json(raw: &str) -> R<BTreeMap<String, ScrollSpec>> {
    let text = raw.trim();
    if text.is_empty() {
        return Ok(BTreeMap::new());
    }
    let value: V = serde_json::from_str(text)
        .map_err(|e| format!("The scroll sources are not valid JSON: {e}"))?;
    parse_sources_value(&value)
}

/// Read the per-source overrides from a parsed document.
pub fn parse_sources_value(value: &V) -> R<BTreeMap<String, ScrollSpec>> {
    let Some(map) = value.as_object() else {
        return Err("The scroll sources must be an object keyed by source id".into());
    };
    let mut out = BTreeMap::new();
    for (source, entry) in map {
        if source.trim().is_empty() {
            return Err("A scroll source id must not be empty".into());
        }
        out.insert(source.clone(), spec_from_object(source, entry)?);
    }
    Ok(out)
}

/// Refuse a saved per-source document the filter cannot read.
pub fn validate_sources_json(raw: &str) -> R<()> {
    parse_sources_json(raw).map(|_| ())
}

/// The per-source overrides as the settings registry carries them.
pub fn sources_to_json(specs: &BTreeMap<String, ScrollSpec>) -> V {
    let mut map = Map::new();
    for (source, spec) in specs {
        map.insert(source.clone(), spec.to_json());
    }
    V::Object(map)
}

/// The action a source scroll request names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrollAction {
    /// Give a source a scroll, or every source the default one.
    Set,
    /// Take a source's scroll away, or every scroll away.
    Clear,
    /// Stand a source's scroll still where it is.
    Pause,
    /// Carry on from where a paused source's scroll stands.
    Resume,
    /// Take a source's picture, or every picture, back to its start.
    Reset,
    /// Report the scrolls that are in force.
    Status,
    /// List the sources that carry a scroll.
    List,
}

impl ScrollAction {
    /// The stable name the surfaces list.
    pub fn as_str(self) -> &'static str {
        match self {
            ScrollAction::Set => "set",
            ScrollAction::Clear => "clear",
            ScrollAction::Pause => "pause",
            ScrollAction::Resume => "resume",
            ScrollAction::Reset => "reset",
            ScrollAction::Status => "status",
            ScrollAction::List => "list",
        }
    }

    /// Read an action from a requested or saved value.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "set" => Ok(ScrollAction::Set),
            "clear" | "remove" => Ok(ScrollAction::Clear),
            "pause" => Ok(ScrollAction::Pause),
            "resume" | "unpause" => Ok(ScrollAction::Resume),
            "reset" => Ok(ScrollAction::Reset),
            "status" => Ok(ScrollAction::Status),
            "list" => Ok(ScrollAction::List),
            other => Err(format!(
                "Unknown source scroll action {other:?}: use set, clear, pause, resume, reset, status or list"
            )),
        }
    }
}

impl Default for ScrollAction {
    fn default() -> Self {
        ScrollAction::Set
    }
}

/// The fields one source scroll request names.
///
/// A field the request leaves out keeps the value it had, so a request may
/// change one part of a scroll and leave the rest alone.
#[derive(Clone, Debug, Default)]
pub struct ScrollRequest {
    /// The source the scroll is for. Without one the request names the
    /// default every source carries.
    pub source: Option<String>,
    /// The horizontal speed in pixels per second.
    pub speed_x: Option<f64>,
    /// The vertical speed in pixels per second.
    pub speed_y: Option<f64>,
    /// The edges the scroll uncovers.
    pub edge_mode: Option<ScrollEdgeMode>,
    /// The horizontal travel limits.
    pub bounds_x: Option<ScrollAxisBounds>,
    /// The vertical travel limits.
    pub bounds_y: Option<ScrollAxisBounds>,
    /// Whether the scroll stands still where it is.
    pub paused: Option<bool>,
    /// Whether the scroll applies.
    pub enabled: Option<bool>,
}

impl ScrollRequest {
    /// Read the request fields.
    pub fn from_value(value: &V) -> R<Self> {
        let Some(map) = value.as_object() else {
            return Err("The source scroll request must be an object".into());
        };
        let mut request = Self::default();
        for (key, entry) in map {
            if key == "action" {
                continue;
            }
            match key.as_str() {
                "source" => {
                    let source = entry
                        .as_str()
                        .ok_or("The source scroll source must be text")?
                        .trim()
                        .to_owned();
                    request.source = if source.is_empty() {
                        None
                    } else {
                        Some(source)
                    };
                }
                "speed_x" => {
                    request.speed_x = Some(
                        entry
                            .as_f64()
                            .ok_or("The scroll horizontal speed must be a number")?,
                    );
                }
                "speed_y" => {
                    request.speed_y = Some(
                        entry
                            .as_f64()
                            .ok_or("The scroll vertical speed must be a number")?,
                    );
                }
                "edge_mode" => {
                    let raw = entry.as_str().ok_or("The scroll edge mode must be text")?;
                    request.edge_mode = Some(ScrollEdgeMode::parse(raw)?);
                }
                "bounds_x" => {
                    request.bounds_x = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                "bounds_y" => {
                    request.bounds_y = match entry {
                        V::Null => None,
                        other => Some(ScrollAxisBounds::from_value(other)?),
                    };
                }
                "paused" => {
                    request.paused = Some(
                        entry
                            .as_bool()
                            .ok_or("The scroll paused flag must be true or false")?,
                    );
                }
                "enabled" => {
                    request.enabled = Some(
                        entry
                            .as_bool()
                            .ok_or("The scroll enabled flag must be true or false")?,
                    );
                }
                other => {
                    return Err(format!(
                        "Unknown source scroll field {other:?}: use source, speed_x, speed_y, edge_mode, bounds_x, bounds_y, paused or enabled"
                    ));
                }
            }
        }
        Ok(request)
    }

    /// The scroll this request names, over the given scroll.
    pub fn spec(&self, base: ScrollSpec) -> R<ScrollSpec> {
        let mut spec = base;
        if let Some(speed_x) = self.speed_x {
            spec.speed_x = speed_x;
        }
        if let Some(speed_y) = self.speed_y {
            spec.speed_y = speed_y;
        }
        if let Some(edge_mode) = self.edge_mode {
            spec.edge_mode = edge_mode;
        }
        if let Some(bounds_x) = self.bounds_x {
            spec.bounds.x = Some(bounds_x);
        }
        if let Some(bounds_y) = self.bounds_y {
            spec.bounds.y = Some(bounds_y);
        }
        if let Some(paused) = self.paused {
            spec.paused = paused;
        }
        if let Some(enabled) = self.enabled {
            spec.enabled = enabled;
        }
        spec.validate()?;
        Ok(spec)
    }
}

/// The fields one source scroll request may carry, per action.
///
/// The command line, the served surface and the operations panel all read
/// this one list, so the panel can never offer a field the engine refuses.
/// An action nobody knows reads no field at all.
pub fn allowed_fields_for_action(action: &str) -> &'static [&'static str] {
    match ScrollAction::parse(action) {
        Ok(ScrollAction::Set) => &[
            "action",
            "source",
            "speed_x",
            "speed_y",
            "edge_mode",
            "bounds_x",
            "bounds_y",
            "paused",
            "enabled",
        ],
        Ok(ScrollAction::Clear) => &["action", "source"],
        Ok(ScrollAction::Pause) => &["action", "source"],
        Ok(ScrollAction::Resume) => &["action", "source"],
        Ok(ScrollAction::Reset) => &["action", "source"],
        Ok(ScrollAction::Status) => &["action"],
        Ok(ScrollAction::List) => &["action"],
        Err(_) => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose every pixel carries its own index, so a moved pixel
    /// can be traced back to where it came from.
    fn pattern(width: u32, height: u32, base: u8) -> Vec<u8> {
        let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
        for (index, pixel) in bgra.chunks_exact_mut(4).enumerate() {
            pixel.copy_from_slice(&[index as u8 + base, 0, 0, 255]);
        }
        bgra
    }

    fn pixel(bgra: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let at = ((y * width + x) * 4) as usize;
        [bgra[at], bgra[at + 1], bgra[at + 2], bgra[at + 3]]
    }

    #[test]
    fn an_edge_mode_reads_every_name_it_answers_to() {
        assert_eq!(ScrollEdgeMode::parse("wrap").unwrap(), ScrollEdgeMode::Wrap);
        assert_eq!(ScrollEdgeMode::parse("LOOP").unwrap(), ScrollEdgeMode::Wrap);
        assert_eq!(
            ScrollEdgeMode::parse(" transparent ").unwrap(),
            ScrollEdgeMode::Transparent
        );
        assert_eq!(ScrollEdgeMode::Wrap.as_str(), "wrap");
        assert_eq!(ScrollEdgeMode::Transparent.as_str(), "transparent");
        assert!(ScrollEdgeMode::parse("slide").is_err());
    }

    #[test]
    fn any_finite_speed_is_accepted_and_non_finite_speeds_are_refused() {
        assert!(ScrollSpec::new(f64::NAN, 0.0).validate().is_err());
        assert!(ScrollSpec::new(0.0, f64::NAN).validate().is_err());
        assert!(ScrollSpec::new(f64::INFINITY, 0.0).validate().is_err());
        assert!(ScrollSpec::new(0.0, f64::NEG_INFINITY).validate().is_err());
        assert!(ScrollSpec::new(0.5, -12.25).validate().is_ok());
        assert!(ScrollSpec::new(5000.0, -25_000.0).validate().is_ok());
        assert!(ScrollSpec::new(1_000_000.0, -1_000_000.0)
            .validate()
            .is_ok());
        assert!(ScrollSpec::new(f64::MAX, -f64::MAX).validate().is_ok());
    }

    #[test]
    fn large_and_extreme_finite_speeds_advance_and_scroll_safely() {
        // High finite speeds above the former 4096 px/s cap travel accurately
        // and wrap/transparent-scroll without precision loss or panics.
        let mut engine = ScrollEngine::new();
        let mut spec = ScrollSpec::new(10_000.0, -50_000.0);
        spec.edge_mode = ScrollEdgeMode::Wrap;
        engine
            .set_spec(spec)
            .expect("high finite speed is accepted");
        engine.advance(0);
        engine.advance(100);
        assert!((engine.offset().0 - 1_000.0).abs() < 1e-9);
        assert!((engine.offset().1 + 5_000.0).abs() < 1e-9);

        let (width, height) = (4u32, 3u32);
        let frame = pattern(width, height, 5);
        // Offset (1_000_001, -500_002) wraps identically to (1, 2) on 4x3
        // because 1_000_001 ≡ 1 (mod 4) and -500_002 ≡ 2 (mod 3).
        let wrapped_large = scroll_pixels(&frame, width, height, &spec, (1_000_001.0, -500_002.0));
        let wrapped_small = scroll_pixels(&frame, width, height, &spec, (1.0, 2.0));
        assert_eq!(wrapped_large, wrapped_small);

        // Even offsets above 2^53 preserve per-column wrapping instead of
        // collapsing columns to a single streak.
        let huge_offset = (1u64 << 54) as f64;
        let wrapped_huge = scroll_pixels(&frame, width, height, &spec, (huge_offset, 0.0));
        assert_eq!(
            wrapped_huge, frame,
            "2^54 is a multiple of 4, so wrap is identity"
        );

        // Transparent mode at large offsets clears cleanly without panic.
        let mut transparent = ScrollSpec::new(100_000.0, -100_000.0);
        transparent.edge_mode = ScrollEdgeMode::Transparent;
        let cleared = scroll_pixels(&frame, width, height, &transparent, (100_000.0, -100_000.0));
        assert_eq!(cleared, vec![0u8; frame.len()]);

        // Extreme finite speeds clamp cleanly to bounds when bounded, and
        // stay finite (never Inf/NaN) when unbounded.
        let mut bounded_extreme = ScrollSpec::new(f64::MAX, -f64::MAX);
        bounded_extreme.edge_mode = ScrollEdgeMode::Wrap;
        bounded_extreme.bounds.x = Some(ScrollAxisBounds {
            min: -10.0,
            max: 25.0,
        });
        bounded_extreme.bounds.y = Some(ScrollAxisBounds {
            min: -40.0,
            max: 15.0,
        });
        let mut bounded_engine = ScrollEngine::new();
        bounded_engine
            .set_spec(bounded_extreme)
            .expect("extreme bounded speed is accepted");
        bounded_engine.advance(0);
        bounded_engine.advance(10_000);
        assert_eq!(bounded_engine.offset(), (25.0, -40.0));

        let mut unbounded_extreme = ScrollSpec::new(f64::MAX, -f64::MAX);
        unbounded_extreme.edge_mode = ScrollEdgeMode::Wrap;
        let mut unbounded_engine = ScrollEngine::new();
        unbounded_engine
            .set_spec(unbounded_extreme)
            .expect("extreme unbounded speed is accepted");
        unbounded_engine.advance(0);
        unbounded_engine.advance(10_000);
        let (ox, oy) = unbounded_engine.offset();
        assert!(
            ox.is_finite() && oy.is_finite(),
            "offsets stay finite: ({ox}, {oy})"
        );
        assert_eq!(ox, f64::MAX);
        assert_eq!(oy, -f64::MAX);
        let moved = scroll_pixels(&frame, width, height, &unbounded_extreme, (ox, oy));
        assert_eq!(moved.len(), frame.len());
    }

    #[test]
    fn a_bounds_span_that_runs_backwards_is_refused() {
        let mut spec = ScrollSpec::new(10.0, 0.0);
        spec.bounds.x = Some(ScrollAxisBounds {
            min: 50.0,
            max: 10.0,
        });
        assert!(spec.validate().is_err());
        let mut good = ScrollSpec::new(10.0, 0.0);
        good.bounds.y = Some(ScrollAxisBounds {
            min: -10.0,
            max: 50.0,
        });
        assert!(good.validate().is_ok());
    }

    #[test]
    fn a_spec_round_trips_through_json() {
        let mut spec = ScrollSpec::new(30.0, -12.5);
        spec.edge_mode = ScrollEdgeMode::Wrap;
        spec.paused = true;
        spec.bounds.x = Some(ScrollAxisBounds {
            min: -100.0,
            max: 500.0,
        });
        let read = ScrollSpec::from_value(&spec.to_json()).expect("the spec reads back");
        assert_eq!(read, spec);
    }

    #[test]
    fn the_engine_carries_a_picture_at_speed_times_elapsed_time() {
        let mut engine = ScrollEngine::new();
        engine.set_spec(ScrollSpec::new(30.0, -10.0)).expect("spec");
        engine.advance(0);
        assert_eq!(
            engine.offset(),
            (0.0, 0.0),
            "the first sight starts at the start"
        );
        engine.advance(1000);
        let (offset_x, offset_y) = engine.offset();
        assert!((offset_x - 30.0).abs() < 1e-9);
        assert!((offset_y + 10.0).abs() < 1e-9);
        assert_eq!(engine.elapsed_ms(), 1000);
        // A fractional speed and a fractional second move a fraction of a
        // pixel, which is exactly what a fractional frame rate needs.
        let mut fine = ScrollEngine::new();
        fine.set_spec(ScrollSpec::new(0.5, 0.0)).expect("spec");
        fine.advance(0);
        fine.advance(33);
        let (offset_x, _) = fine.offset();
        assert!((offset_x - 0.0165).abs() < 1e-9);
    }

    #[test]
    fn a_paused_scroll_stands_still_and_resumes_where_it_stands() {
        let mut engine = ScrollEngine::new();
        let mut spec = ScrollSpec::new(20.0, 0.0);
        spec.paused = true;
        engine.set_spec(spec).expect("spec");
        engine.advance(0);
        engine.advance(1000);
        assert_eq!(engine.offset(), (0.0, 0.0), "a paused scroll moves nowhere");
        let mut resumed = engine.spec().expect("the spec");
        resumed.paused = false;
        engine.set_spec(resumed).expect("resume");
        engine.advance(2000);
        let (offset_x, _) = engine.offset();
        assert!(
            (offset_x - 20.0).abs() < 1e-9,
            "resuming carries on from where it stood"
        );
        assert_eq!(engine.elapsed_ms(), 1000, "the paused time is not counted");
    }

    #[test]
    fn a_reset_takes_the_picture_back_to_its_start() {
        let mut engine = ScrollEngine::new();
        engine.set_spec(ScrollSpec::new(30.0, 0.0)).expect("spec");
        engine.advance(0);
        engine.advance(5000);
        assert!((engine.offset().0 - 150.0).abs() < 1e-9);
        engine.reset();
        assert_eq!(engine.offset(), (0.0, 0.0));
        assert_eq!(engine.elapsed_ms(), 0);
        assert!(engine.has_spec(), "the reset keeps the scroll it carries");
        // The first sight after the reset re-anchors the clock at the start;
        // the next sight travels from there.
        engine.advance(5000);
        assert_eq!(engine.offset().0, 0.0, "the reset picture starts over");
        engine.advance(10_000);
        assert!(
            (engine.offset().0 - 150.0).abs() < 1e-9,
            "it travels again from the start"
        );
    }

    #[test]
    fn a_change_of_speed_never_restarts_the_picture() {
        let mut engine = ScrollEngine::new();
        engine.set_spec(ScrollSpec::new(10.0, 0.0)).expect("spec");
        engine.advance(0);
        engine.advance(1000);
        assert!((engine.offset().0 - 10.0).abs() < 1e-9);
        engine.set_spec(ScrollSpec::new(50.0, 0.0)).expect("faster");
        engine.advance(2000);
        let (offset_x, _) = engine.offset();
        assert!(
            (offset_x - 60.0).abs() < 1e-9,
            "the faster speed carries on from where the picture stands: {offset_x}"
        );
    }

    #[test]
    fn the_bounds_pin_how_far_a_picture_may_travel() {
        let mut engine = ScrollEngine::new();
        let mut spec = ScrollSpec::new(30.0, 30.0);
        spec.bounds.x = Some(ScrollAxisBounds {
            min: 0.0,
            max: 60.0,
        });
        engine.set_spec(spec).expect("spec");
        engine.advance(0);
        engine.advance(10_000);
        let (offset_x, offset_y) = engine.offset();
        assert!((offset_x - 60.0).abs() < 1e-9, "the horizontal bound holds");
        assert!(
            (offset_y - 300.0).abs() < 1e-9,
            "the axis without a bound runs free"
        );
    }

    #[test]
    fn a_wrapped_picture_tiles_at_every_edge() {
        let (width, height) = (4u32, 2u32);
        let frame = pattern(width, height, 0);
        let mut wrapped = ScrollSpec::new(0.0, 0.0);
        wrapped.edge_mode = ScrollEdgeMode::Wrap;
        let moved = scroll_pixels(&frame, width, height, &wrapped, (1.0, 1.0));
        // One pixel right and one pixel down: pixel (0,0) now shows what
        // was at (3,1), and the edge that left re-enters opposite.
        assert_eq!(pixel(&moved, width, 0, 0), pixel(&frame, width, 3, 1));
        assert_eq!(pixel(&moved, width, 3, 1), pixel(&frame, width, 2, 0));
        assert_eq!(pixel(&moved, width, 1, 0), pixel(&frame, width, 0, 1));
    }

    #[test]
    fn a_transparent_picture_leaves_its_uncovered_edges_empty() {
        let (width, height) = (4u32, 2u32);
        let frame = pattern(width, height, 1);
        let spec = ScrollSpec::new(0.0, 0.0);
        let moved = scroll_pixels(&frame, width, height, &spec, (2.0, 0.0));
        assert_eq!(pixel(&moved, width, 2, 0), pixel(&frame, width, 0, 0));
        assert_eq!(pixel(&moved, width, 3, 0), pixel(&frame, width, 1, 0));
        assert_eq!(
            pixel(&moved, width, 0, 0),
            [0, 0, 0, 0],
            "the uncovered edge is transparent"
        );
        assert_eq!(pixel(&moved, width, 1, 0), [0, 0, 0, 0]);
    }

    #[test]
    fn an_unscrolled_picture_is_carried_untouched() {
        let (width, height) = (4u32, 2u32);
        let mut frame = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for _ in 0..(width as usize) * (height as usize) {
            frame.extend_from_slice(&[9u8, 8, 7, 255]);
        }
        let spec = ScrollSpec::new(0.0, 0.0);
        let moved = scroll_pixels(&frame, width, height, &spec, (0.0, 0.0));
        assert_eq!(moved, frame);
        let mut disabled = ScrollSpec::new(100.0, 100.0);
        disabled.enabled = false;
        let still = scroll_pixels(&frame, width, height, &disabled, (50.0, 50.0));
        assert_eq!(
            still,
            vec![0u8; frame.len()],
            "a disabled scroll carries no picture of its own"
        );
    }

    #[test]
    fn the_control_holds_a_scroll_per_source() {
        let mut control = ScrollControl::new();
        assert_eq!(control.generation(), 0);
        control.set("cam", ScrollSpec::new(30.0, 0.0));
        assert_eq!(control.generation(), 1);
        assert!(control.spec("cam").expect("the spec").enabled);
        assert!(!control.spec("screen").expect("the default").enabled);
        assert!(control.clear("cam"));
        assert!(!control.clear("cam"));
        assert!(control.own_spec("cam").is_none());
        control.request_reset();
        assert_eq!(control.reset_epoch(), 1);
        control.request_reset_source("cam");
        control.request_reset_source("cam");
        control.request_reset_source("screen");
        assert_eq!(control.source_reset_epochs().get("cam").copied(), Some(2));
        assert_eq!(
            control.source_reset_epochs().get("screen").copied(),
            Some(1)
        );
        assert_eq!(control.source_reset_epochs().get("other").copied(), None);
    }

    #[test]
    fn the_running_capture_takes_the_scroll_the_operation_gives_it() {
        let control = Arc::new(Mutex::new(ScrollControl::new()));
        register_active(&control);
        assert!(active_control().is_some(), "the control is published");
        assert!(apply_to_active(None, ScrollSpec::new(30.0, 0.0)));
        assert!(apply_to_active(Some("cam"), ScrollSpec::new(0.0, -12.5)));
        {
            let held = control.lock().expect("the control is readable");
            assert!(held.default_spec().enabled);
            assert!((held.spec("cam").expect("the spec").speed_y + 12.5).abs() < 1e-9);
            assert!(
                (held.spec("screen").expect("the default").speed_x - 30.0).abs() < 1e-9,
                "a source without a scroll of its own carries the default"
            );
        }
        assert!(reset_in_active());
        assert_eq!(control.lock().expect("readable").reset_epoch(), 1);
        assert!(clear_in_active(Some("cam")));
        assert!(control.lock().expect("readable").own_spec("cam").is_none());
        clear_active(&control);
        assert!(active_control().is_none(), "the control is withdrawn");
        assert!(!apply_to_active(None, ScrollSpec::new(1.0, 0.0)));
    }

    #[test]
    fn a_request_overlays_the_scroll_it_names() {
        let request = ScrollRequest {
            source: Some("cam".into()),
            speed_x: Some(-25.0),
            edge_mode: Some(ScrollEdgeMode::Wrap),
            bounds_x: Some(ScrollAxisBounds {
                min: 0.0,
                max: 200.0,
            }),
            ..ScrollRequest::default()
        };
        let spec = request.spec(ScrollSpec::new(10.0, 5.0)).expect("the spec");
        assert!((spec.speed_x + 25.0).abs() < 1e-9);
        assert!(
            (spec.speed_y - 5.0).abs() < 1e-9,
            "an unnamed field keeps its value"
        );
        assert_eq!(spec.edge_mode, ScrollEdgeMode::Wrap);
        assert_eq!(
            spec.bounds.x,
            Some(ScrollAxisBounds {
                min: 0.0,
                max: 200.0
            })
        );
    }

    #[test]
    fn a_request_refuses_fields_and_values_it_cannot_read() {
        let bad: V = serde_json::json!({ "speed_x": "fast" });
        assert!(ScrollRequest::from_value(&bad).is_err());
        let unknown: V = serde_json::json!({ "velocity": 10 });
        assert!(ScrollRequest::from_value(&unknown).is_err());
        let backwards: V = serde_json::json!({ "bounds_x": { "min": 50, "max": 10 } });
        assert!(ScrollRequest::from_value(&backwards).is_err());
        let wrong_edge: V = serde_json::json!({ "edge_mode": "slide" });
        assert!(ScrollRequest::from_value(&wrong_edge).is_err());
        let good: V = serde_json::json!({ "source": "cam", "speed_x": 12.5, "action": "set" });
        let request = ScrollRequest::from_value(&good).expect("the request reads");
        assert_eq!(request.source.as_deref(), Some("cam"));
        assert!((request.speed_x.expect("speed")).abs() - 12.5 < 1e-9);
    }

    #[test]
    fn every_action_reads_exactly_the_fields_it_answers_to() {
        assert!(allowed_fields_for_action("set").contains(&"speed_x"));
        assert!(allowed_fields_for_action("set").contains(&"bounds_y"));
        assert_eq!(allowed_fields_for_action("pause"), ["action", "source"]);
        assert_eq!(allowed_fields_for_action("resume"), ["action", "source"]);
        assert_eq!(allowed_fields_for_action("reset"), ["action", "source"]);
        assert_eq!(allowed_fields_for_action("status"), ["action"]);
        assert_eq!(allowed_fields_for_action("list"), ["action"]);
        assert!(allowed_fields_for_action("nonsense").is_empty());
    }

    #[test]
    fn the_saved_sources_round_trip() {
        let mut specs = BTreeMap::new();
        let mut spec = ScrollSpec::new(30.0, -12.5);
        spec.edge_mode = ScrollEdgeMode::Wrap;
        spec.bounds.y = Some(ScrollAxisBounds {
            min: -50.0,
            max: 50.0,
        });
        specs.insert("cam".to_string(), spec);
        let written = sources_to_json(&specs);
        let text = written.to_string();
        let read = parse_sources_json(&text).expect("the sources read back");
        assert_eq!(read.get("cam"), Some(&spec));
        assert!(validate_sources_json(&text).is_ok());
        assert!(
            validate_sources_json("").is_ok(),
            "empty text is no sources"
        );
        assert!(validate_sources_json("{broken").is_err());
        assert!(
            validate_sources_json(r#"{"cam": {"speed_x": 9999}}"#).is_ok(),
            "any finite speed is accepted"
        );
        assert!(validate_sources_json(r#"{"cam": {"speed_x": "fast"}}"#).is_err());
        assert!(validate_sources_json(r#"{"cam": {"bounds_x": {"min": 10, "max": 2}}}"#).is_err());
        assert!(validate_sources_json(r#"{"": {"speed_x": 1}}"#).is_err());
    }

    #[test]
    fn the_bounds_document_round_trips() {
        let mut bounds = ScrollBounds::default();
        bounds.x = Some(ScrollAxisBounds {
            min: -10.0,
            max: 100.0,
        });
        let written = bounds.to_json();
        let read = ScrollBounds::from_value(&written).expect("the bounds read back");
        assert_eq!(read, bounds);
        assert!(
            ScrollBounds::from_json_text("").expect("empty is no bounds")
                == ScrollBounds::default()
        );
        assert!(ScrollBounds::validate_json_text(r#"{"x": {"min": 5}}"#).is_err());
        assert!(ScrollBounds::validate_json_text(r#"{"z": {}}"#).is_err());
        assert!(ScrollBounds::from_json_text(r#"{"y": {"min": -5, "max": 5}}"#).is_ok());
    }

    #[test]
    fn an_action_reads_every_name_it_answers_to() {
        assert_eq!(ScrollAction::parse("set").unwrap(), ScrollAction::Set);
        assert_eq!(ScrollAction::parse("CLEAR").unwrap(), ScrollAction::Clear);
        assert_eq!(ScrollAction::parse("pause").unwrap(), ScrollAction::Pause);
        assert_eq!(ScrollAction::parse("RESUME").unwrap(), ScrollAction::Resume);
        assert_eq!(ScrollAction::parse("reset").unwrap(), ScrollAction::Reset);
        assert_eq!(ScrollAction::parse("status").unwrap(), ScrollAction::Status);
        assert_eq!(ScrollAction::parse("list").unwrap(), ScrollAction::List);
        assert_eq!(ScrollAction::Set.as_str(), "set");
        assert_eq!(ScrollAction::Resume.as_str(), "resume");
        assert!(ScrollAction::parse("slide").is_err());
    }
}
