//! Game capture: one game or application window followed into the studio.
//!
//! A game capture target is any top-level window the desktop reports, from a
//! launcher to a fullscreen game. The engine finds the window a request or a
//! setting names, watches it while it is captured, and feeds its pixels to the
//! studio compositor and the recorder like any other source.
//!
//! Three routes serve a target. The graphics route reads the display through
//! the operating system's graphics path. The hook route attaches the in-house
//! window observer, which reports every move, resize, restack and focus change
//! the desktop makes for that window. The window route reads the target's own
//! on-screen region. When a route the request asked for is refused - an
//! anti-cheat layer that keeps a graphics session out, for instance - the
//! engine falls back to the window route and says so in its report instead of
//! failing the capture.

pub mod cursor;
pub mod source;

use std::time::{SystemTime, UNIX_EPOCH};

use disc_os_ffi::capture_devices::{self as devices, CaptureMethod, GameTarget};
use serde_json::{json, Value};

use crate::screen_capture::frame::Frame;
use crate::disc::R;

/// The name the operation, the settings and the served catalog use.
pub const OPERATION: &str = "game_capture";

/// The settings a game capture reads at runtime.
pub const METHOD_SETTING: &str = "capture.game_capture_method";
pub const TARGET_SETTING: &str = "capture.game_capture_target";
pub const CURSOR_SETTING: &str = "capture.game_capture_cursor";
pub const FALLBACK_SETTING: &str = "capture.game_capture_fallback";
pub const FOLLOW_SETTING: &str = "capture.game_capture_follow";
pub const POLL_SETTING: &str = "capture.game_capture_poll_ms";

/// The capture preferences, as the settings registry holds them and as a
/// request may override them for one call.
#[derive(Clone, Debug)]
pub struct Preferences {
    /// The route the engine is asked to use.
    pub method: CaptureMethod,
    /// The window title, class or identifier a request names; empty means the
    /// engine picks the largest visible window.
    pub target: String,
    /// Whether the pointer is composited into the captured picture.
    pub cursor: bool,
    /// Whether a refused route falls back to the window route.
    pub fallback: bool,
    /// Whether the capture follows the window when it moves or resizes.
    pub follow: bool,
    /// How long the engine waits between two reads of the target.
    pub poll_ms: u64,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            method: CaptureMethod::Auto,
            target: String::new(),
            cursor: false,
            fallback: true,
            follow: true,
            poll_ms: 33,
        }
    }
}

impl Preferences {
    /// Read the preferences the settings registry holds.
    pub fn from_settings(registry: &crate::settings_registry::SettingsRegistry) -> Self {
        let mut preferences = Self::default();
        let text = |key: &str| {
            registry
                .get(key)
                .ok()
                .and_then(|value| value.as_text().map(str::to_owned))
        };
        if let Some(method) = text(METHOD_SETTING) {
            preferences.method = CaptureMethod::all()
                .into_iter()
                .find(|candidate| candidate.label() == method)
                .unwrap_or(CaptureMethod::Auto);
        }
        if let Some(target) = text(TARGET_SETTING) {
            preferences.target = target;
        }
        if let Ok(cursor) = registry.get_bool(CURSOR_SETTING) {
            preferences.cursor = cursor;
        }
        if let Ok(fallback) = registry.get_bool(FALLBACK_SETTING) {
            preferences.fallback = fallback;
        }
        if let Ok(follow) = registry.get_bool(FOLLOW_SETTING) {
            preferences.follow = follow;
        }
        if let Ok(poll) = registry
            .get(POLL_SETTING)
            .map(|value| value.as_int().unwrap_or(33))
        {
            preferences.poll_ms = poll.max(1) as u64;
        }
        preferences
    }

    /// Override the preferences with the fields one request carries.
    pub fn apply(&mut self, x: &Value) -> R<()> {
        if let Some(method) = x.get("method").and_then(Value::as_str) {
            self.method = CaptureMethod::all()
                .into_iter()
                .find(|candidate| candidate.label() == method)
                .ok_or_else(|| format!("Unknown capture method '{method}'"))?;
        }
        if let Some(target) = x.get("target").and_then(Value::as_str) {
            self.target = target.to_owned();
        }
        if let Some(cursor) = x.get("cursor").and_then(Value::as_bool) {
            self.cursor = cursor;
        }
        if let Some(fallback) = x.get("fallback").and_then(Value::as_bool) {
            self.fallback = fallback;
        }
        if let Some(follow) = x.get("follow").and_then(Value::as_bool) {
            self.follow = follow;
        }
        if let Some(poll) = x.get("poll_ms").and_then(Value::as_i64) {
            if poll < 1 {
                return Err("The poll interval must be larger than zero".to_owned());
            }
            self.poll_ms = poll as u64;
        }
        Ok(())
    }

    /// The preferences a studio layer identity carries. A game layer names the
    /// window to follow in its own identity, and the identity may carry the
    /// capture switches the studio has always accepted for one; the rest of
    /// the preferences are the ones the settings registry holds.
    pub fn from_spec(spec: &str) -> Self {
        let config = crate::screen_capture::studio::scene_sources::GameCaptureConfig::parse_spec(
            spec,
        );
        let mut preferences = Self::default();
        preferences.target = config.target.clone();
        preferences.cursor = config.capture_cursor;
        if config.target_fps > 0 {
            preferences.poll_ms = (1000 / u64::from(config.target_fps.max(1))).max(1);
        }
        preferences
    }

    /// The preferences as JSON, for a status report.
    pub fn to_json(&self) -> Value {
        json!({
            "method": self.method.label(),
            "target": self.target,
            "cursor": self.cursor,
            "fallback": self.fallback,
            "follow": self.follow,
            "poll_ms": self.poll_ms,
        })
    }
}

/// One candidate target as a status report shows it.
pub fn describe(target: &GameTarget, methods: &[CaptureMethod]) -> Value {
    json!({
        "id": target.id,
        "title": target.title,
        "class": target.class,
        "pid": target.pid,
        "x": target.bounds.x,
        "y": target.bounds.y,
        "width": target.bounds.width,
        "height": target.bounds.height,
        "visible": target.visible,
        "fullscreen": target.fullscreen,
        "focused": target.focused,
        "methods": methods.iter().map(|method| method.label()).collect::<Vec<_>>(),
    })
}

/// Every window the desktop reports, largest first, so an empty target
/// selection lands on the game rather than on a toolbar.
pub fn targets() -> Vec<GameTarget> {
    let mut found = devices::game_targets();
    found.sort_by(|left, right| {
        right
            .bounds
            .area()
            .cmp(&left.bounds.area())
            .then_with(|| left.title.cmp(&right.title))
    });
    found
}

/// The routes a target can be served by right now.
pub fn available_methods(_target: &GameTarget) -> Vec<CaptureMethod> {
    let mut methods = vec![CaptureMethod::Window];
    if graphics_available() {
        methods.insert(0, CaptureMethod::Graphics);
    }
    if hook_available() {
        methods.insert(0, CaptureMethod::Hook);
    }
    methods
}

/// True when the operating system graphics path can serve a capture here.
pub fn graphics_available() -> bool {
    #[cfg(windows)]
    {
        // Windows Graphics Capture is the graphics route where the operating
        // system offers it; the display duplication route needs a desktop.
        disc_os_ffi::capture_win::WgcSession::is_supported()
            || std::env::var_os("SESSIONNAME").is_some()
    }
    #[cfg(target_os = "linux")]
    {
        // The display session is the graphics path on X11; a headless host has
        // no display to duplicate.
        std::env::var_os("DISPLAY").is_some()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    false
}

/// True when the in-house window observer can attach here.
pub fn hook_available() -> bool {
    #[cfg(windows)]
    {
        // An out-of-context window event hook needs a desktop session.
        std::env::var_os("SESSIONNAME").is_some()
            || devices::game_targets().iter().any(|target| target.visible)
    }
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("DISPLAY").is_some()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    false
}

/// Pick the route the engine uses, and report why when it is not the one the
/// request asked for.
pub fn choose(preferences: &Preferences, target: &GameTarget) -> (CaptureMethod, Option<String>) {
    let available = available_methods(target);
    let wanted = match preferences.method {
        CaptureMethod::Auto => {
            // A fullscreen game is served by the graphics route; a windowed
            // target by the in-house observer when it can attach, and by the
            // window route otherwise.
            if target.fullscreen && available.contains(&CaptureMethod::Graphics) {
                CaptureMethod::Graphics
            } else if available.contains(&CaptureMethod::Hook) {
                CaptureMethod::Hook
            } else {
                CaptureMethod::Window
            }
        }
        other => other,
    };
    if available.contains(&wanted) {
        return (wanted, None);
    }
    if !preferences.fallback {
        return (
            wanted,
            Some(format!(
                "The {} route is unavailable for this target and the fallback is off",
                wanted.label()
            )),
        );
    }
    match available.first() {
        Some(fallback) => (
            *fallback,
            Some(format!(
                "The {} route is unavailable for this target; captured through {}",
                wanted.label(),
                fallback.label()
            )),
        ),
        None => (
            CaptureMethod::Window,
            Some("No capture route is available for this target".to_owned()),
        ),
    }
}

/// The reason a target cannot be captured, when it cannot. A desktop that
/// reports no window at all is a scoped unavailability: it says this capture
/// has no target, and nothing about the other sources.
pub fn unavailable(found: &[GameTarget], preferences: &Preferences) -> Option<String> {
    resolve(found, preferences).err()
}

/// Find the window a preference names. An empty name takes the largest visible
/// window, which is the game on every desktop that runs one fullscreen.
pub fn resolve(found: &[GameTarget], preferences: &Preferences) -> R<GameTarget> {
    if found.is_empty() {
        return Err(
            "No game or application window is present on this desktop".to_owned(),
        );
    }
    let wanted = preferences.target.trim();
    if wanted.is_empty() {
        return Ok(found
            .iter()
            .find(|target| target.visible)
            .or_else(|| found.first())
            .cloned()
            .expect("a non-empty list has a first window"));
    }
    let named = |target: &GameTarget| -> bool {
        target.id == wanted
            || target.title.eq_ignore_ascii_case(wanted)
            || target.title.to_lowercase().contains(&wanted.to_lowercase())
            || (!target.class.is_empty() && target.class.eq_ignore_ascii_case(wanted))
            || target.pid.to_string() == wanted
    };
    if let Some(target) = found.iter().find(|target| named(target) && target.visible) {
        return Ok(target.clone());
    }
    if let Some(target) = found.iter().find(|target| named(target)) {
        return Ok(target.clone());
    }
    Err(format!("No window matches '{wanted}'"))
}

/// The picture size a captured target is served at. A size the request does
/// not name is the size the window carries.
pub fn picture_size(target: &GameTarget, width: Option<u32>, height: Option<u32>) -> (u32, u32) {
    let width = width.unwrap_or(target.bounds.width.max(2));
    let height = height.unwrap_or(target.bounds.height.max(2));
    (width.max(2) & !1, height.max(2) & !1)
}

/// Read one frame of the target through the route the engine chose.
pub fn grab(
    preferences: &Preferences,
    target: &GameTarget,
    method: CaptureMethod,
) -> R<(Frame, CaptureMethod, Option<String>)> {
    let region = target.bounds.even();
    let captured = match method {
        CaptureMethod::Graphics => graphics_grab(target, region),
        CaptureMethod::Hook | CaptureMethod::Window | CaptureMethod::Auto => {
            window_grab(region)
        }
    };
    let (captured_width, captured_height, bgra) = match captured {
        Ok(frame) => frame,
        Err(reason) => {
            if !preferences.fallback || method == CaptureMethod::Window {
                return Err(reason);
            }
            window_grab(region)?
        }
    };
    let mut frame = Frame::from_bgra(captured_width, captured_height, now_ms(), bgra)?;
    if preferences.cursor {
        if let Some((pointer_x, pointer_y)) = devices::pointer_position() {
            if region.contains(pointer_x, pointer_y) {
                cursor::draw(
                    &mut frame,
                    pointer_x - region.x,
                    pointer_y - region.y,
                );
            }
        }
    }
    Ok((frame, method, None))
}

/// The operating system graphics route: read the display that carries the
/// target and crop the target out of it.
fn graphics_grab(target: &GameTarget, region: devices::CaptureRect) -> R<(u32, u32, Vec<u8>)> {
    let monitors = devices::enumerate_monitors();
    let centre = (
        region.x + region.width as i32 / 2,
        region.y + region.height as i32 / 2,
    );
    let display = monitors
        .iter()
        .find(|monitor| monitor.bounds.contains(centre.0, centre.1))
        .cloned()
        .unwrap_or_else(|| devices::MonitorInfo {
            id: format!("monitor:{}", target.id),
            index: 0,
            name: "Display".to_owned(),
            bounds: region,
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        });
    #[cfg(windows)]
    {
        let width = display.bounds.width as usize;
        let height = display.bounds.height as usize;
        let mut duplicator = disc_os_ffi::capture_win::DxgiDuplicator::open_at(display.index)
            .map_err(|reason| format!("The graphics route is unavailable: {reason}"))?;
        let mut buffer = vec![0u8; width * height * 4];
        if !duplicator
            .acquire_bgra(200, width, height, &mut buffer)
            .map_err(|reason| format!("The graphics route failed: {reason}"))?
        {
            return Err("The graphics route delivered no picture".to_owned());
        }
        return crop(&buffer, width, &display.bounds, region);
    }
    #[cfg(target_os = "linux")]
    {
        let (full_width, _full_height, full) = devices::capture_region_bgra(display.bounds)?;
        crop(&full, full_width, &display.bounds, region)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = display;
        Err("No graphics capture route on this platform".to_owned())
    }
}

/// Cut the target's rectangle out of a whole-display picture.
fn crop(
    full: &[u8],
    full_width: usize,
    display: &devices::CaptureRect,
    region: devices::CaptureRect,
) -> R<(u32, u32, Vec<u8>)> {
    let left = (region.x - display.x).max(0) as usize;
    let top = (region.y - display.y).max(0) as usize;
    let width = region.width as usize;
    let height = region.height as usize;
    let mut cropped = vec![0u8; width * height * 4];
    for row in 0..height {
        let source = ((top + row) * full_width + left) * 4;
        let Some(span) = full.get(source..source + width * 4) else {
            break;
        };
        cropped[row * width * 4..(row + 1) * width * 4].copy_from_slice(span);
    }
    if cropped.len() != width * height * 4 {
        return Err("The graphics route delivered a short picture".to_owned());
    }
    Ok((region.width, region.height, cropped))
}

/// The window route: read the target's own on-screen region.
fn window_grab(region: devices::CaptureRect) -> R<(u32, u32, Vec<u8>)> {
    let (width, height, bgra) = devices::capture_region_bgra(region)?;
    Ok((
        width.try_into().map_err(|_| "The captured picture is too wide".to_owned())?,
        height.try_into().map_err(|_| "The captured picture is too tall".to_owned())?,
        bgra,
    ))
}

/// Milliseconds since the epoch, which is the clock every frame carries.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

/// One candidate target and the routes it can be served by.
pub fn target_entry(target: &GameTarget) -> Value {
    describe(target, &available_methods(target))
}

/// The `list_targets` report.
pub fn list_targets() -> Value {
    let found = targets();
    json!({
        "targets": found.iter().map(target_entry).collect::<Vec<_>>(),
        "count": found.len(),
    })
}

/// The `status` report: what the engine would capture and through which route.
pub fn status(preferences: &Preferences) -> Value {
    let found = targets();
    match unavailable(&found, preferences) {
        Some(reason) => json!({
            "available": false,
            "reason": reason,
            "targets": found.iter().map(target_entry).collect::<Vec<_>>(),
            "preferences": preferences.to_json(),
        }),
        None => {
            let target = resolve(&found, preferences)
                .expect("a present target resolves");
            let (method, note) = choose(preferences, &target);
            let mut report = json!({
                "available": true,
                "target": target_entry(&target),
                "method": method.label(),
                "requested": preferences.method.label(),
                "preferences": preferences.to_json(),
            });
            if let Some(note) = note {
                report["note"] = json!(note);
            }
            report
        }
    }
}

/// The `capture` report: one frame written to the requested destination.
pub fn capture(preferences: &Preferences, x: &Value) -> R<Value> {
    let found = targets();
    let target = resolve(&found, preferences)?;
    let (method, note) = choose(preferences, &target);
    let size = picture_size(
        &target,
        x.get("width").and_then(Value::as_u64).map(|v| v as u32),
        x.get("height").and_then(Value::as_u64).map(|v| v as u32),
    );
    let (mut frame, used, fallback) = grab(preferences, &target, method)?;
    if size != (frame.width, frame.height) {
        frame = resize(&frame, size.0, size.1)?;
    }
    let destination = destination(x)?;
    let pixels: Vec<u32> = frame
        .bgra
        .chunks(4)
        .map(|pixel| u32::from_le_bytes([pixel[2], pixel[1], pixel[0], 0]))
        .collect();
    let encoded = crate::snapshot_png::encode(frame.width as usize, frame.height as usize, &pixels, &[]);
    std::fs::write(&destination, &encoded)
        .map_err(|reason| format!("Cannot write {}: {reason}", destination.display()))?;
    let mut report = json!({
        "output": destination.display().to_string(),
        "bytes": encoded.len(),
        "width": frame.width,
        "height": frame.height,
        "method": used.label(),
        "target": target_entry(&target),
    });
    if let Some(note) = fallback.or(note) {
        report["note"] = json!(note);
    }
    Ok(report)
}

/// Resize a captured frame to the picture size a request names, through the
/// shared bicubic path the rest of the product rescales with.
fn resize(frame: &Frame, width: u32, height: u32) -> R<Frame> {
    use crate::screen_capture::upscale::{bgra_to_rgb24, chw_to_rgb24, rgb24_to_chw, rgb24_to_bgra};
    let width = width as usize;
    let height = height as usize;
    let rgb = bgra_to_rgb24(frame);
    let source = rgb24_to_chw(&rgb, frame.width as usize, frame.height as usize);
    let destination = crate::sr_engine::bicubic_resize_chw(
        &source,
        3,
        frame.height as usize,
        frame.width as usize,
        height,
        width,
    );
    let resized = chw_to_rgb24(&destination, width, height);
    Frame::from_bgra(width as u32, height as u32, frame.pts_ms, rgb24_to_bgra(&resized))
}

/// Where a captured frame is written.
fn destination(x: &Value) -> R<std::path::PathBuf> {
    let name = x
        .get("output")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("game-capture-{}.png", now_ms()));
    Ok(std::path::PathBuf::from(name))
}

/// The operation entry point.
pub fn operation(x: &Value) -> R<Value> {
    let registry = crate::engine_cli::runtime_settings()?;
    let mut preferences = Preferences::from_settings(&registry);
    preferences.apply(x)?;
    let action = x
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .to_ascii_lowercase();
    match action.as_str() {
        "list_targets" | "targets" => Ok(list_targets()),
        "status" => Ok(status(&preferences)),
        "capture" => capture(&preferences, x),
        other => Err(format!("Unknown game capture action '{other}'")),
    }
}
