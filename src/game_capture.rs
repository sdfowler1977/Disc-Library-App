//! Game capture: one game or application window followed into the studio.
//!
//! A game capture target is any top-level window the desktop reports, from a
//! launcher to a fullscreen game. The engine finds the window a request or a
//! setting names, watches it while it is captured, and feeds its pixels to the
//! studio compositor and the recorder like any other source.
//!
//! Three routes serve a target. The graphics route reads the target through
//! the operating system's graphics capture path (Windows Graphics Capture or
//! DXGI Desktop Duplication where available). The hook route attaches the
//! in-house window observer, which reports every move, resize, restack and
//! focus change the desktop makes for that window. The window route reads the
//! target's own on-screen region. When a route the request asked for is
//! unavailable or refused at runtime and fallback is enabled, the engine falls
//! back to the window route and reports the actual route and fallback reason
//! truthfully instead of claiming the refused route.

#[path = "game_capture/cursor.rs"]
pub mod cursor;
#[path = "game_capture/source.rs"]
pub mod source;

use std::time::{SystemTime, UNIX_EPOCH};

use disc_os_ffi::capture_devices::{self as devices, CaptureMethod, GameTarget};
use serde_json::{json, Value};

use crate::disc::R;
use crate::screen_capture::frame::Frame;

/// The name the operation, the settings and the served catalog use.
pub const OPERATION: &str = "game_capture";

/// The widest or tallest picture a game capture request may ask for.
pub const MAX_DIMENSION: u32 = disc_library::projector_limits::MAX_PICTURE_EDGE as u32;

/// The settings a game capture reads at runtime.
pub const METHOD_SETTING: &str = "capture.game_capture_method";
pub const TARGET_SETTING: &str = "capture.game_capture_target";
pub const CURSOR_SETTING: &str = "capture.game_capture_cursor";
pub const FALLBACK_SETTING: &str = "capture.game_capture_fallback";
pub const FOLLOW_SETTING: &str = "capture.game_capture_follow";
pub const POLL_SETTING: &str = "capture.game_capture_poll_ms";

/// The capture preferences, as the settings registry holds them and as a
/// request may override them for one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preferences {
    /// The route the engine is asked to use.
    pub method: CaptureMethod,
    /// The window title, class or identifier a request names; empty means the
    /// engine picks the largest visible window.
    pub target: String,
    /// Whether the pointer is composited into the captured picture.
    pub cursor: bool,
    /// Whether an unavailable or refused route falls back to the window route.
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

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn is_bare_spec_keyword(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "" | "game_capture" | "game" | "auto" | "fullscreen" | "any_fullscreen"
    )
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

    /// Build preferences from a studio layer identity layered over a saved
    /// settings registry. Only switches explicitly named in `spec` override
    /// the saved settings; bare identities such as `"game_capture"` or
    /// `"game_capture:any_fullscreen"` preserve every saved setting including
    /// `method`, `target`, `cursor`, `fallback`, `follow` and `poll_ms`.
    pub fn from_spec_with_settings(
        spec: &str,
        registry: Option<&crate::settings_registry::SettingsRegistry>,
    ) -> Self {
        let mut preferences = registry.map(Self::from_settings).unwrap_or_default();
        let trimmed = spec.trim();
        let body = trimmed
            .strip_prefix("game_capture:")
            .or_else(|| trimmed.strip_prefix("game:"))
            .or_else(|| trimmed.strip_prefix("game_hook:"))
            .unwrap_or(trimmed)
            .trim();
        if is_bare_spec_keyword(body) {
            return preferences;
        }
        let mut explicit_target = false;
        let mut positional_parts = Vec::new();
        for part in body.split('|') {
            if let Some(v) = part
                .strip_prefix("window=")
                .or_else(|| part.strip_prefix("target="))
            {
                let v = v.trim();
                if !v.is_empty() {
                    preferences.target = v.to_owned();
                    explicit_target = true;
                }
            } else if let Some(v) = part.strip_prefix("method=") {
                let wanted = v.trim().to_ascii_lowercase();
                if let Some(method) = CaptureMethod::all()
                    .into_iter()
                    .find(|candidate| candidate.label() == wanted)
                {
                    preferences.method = method;
                }
            } else if let Some(v) = part.strip_prefix("cursor=") {
                if let Some(flag) = parse_bool_flag(v) {
                    preferences.cursor = flag;
                }
            } else if let Some(v) = part.strip_prefix("fallback=") {
                if let Some(flag) = parse_bool_flag(v) {
                    preferences.fallback = flag;
                }
            } else if let Some(v) = part.strip_prefix("follow=") {
                if let Some(flag) = parse_bool_flag(v) {
                    preferences.follow = flag;
                }
            } else if let Some(v) = part.strip_prefix("poll_ms=") {
                if let Ok(ms) = v.trim().parse::<u64>() {
                    if ms >= 1 {
                        preferences.poll_ms = ms;
                    }
                }
            } else if let Some(v) = part.strip_prefix("fps=") {
                if let Ok(fps) = v.trim().parse::<u32>() {
                    if fps >= 1 {
                        preferences.poll_ms = (1000 / u64::from(fps.clamp(1, 240))).max(1);
                    }
                }
            } else if part.starts_with("mode=")
                || part.starts_with("transparency=")
                || part.starts_with("srgb=")
                || part.starts_with("limit_fps=")
            {
                // Recognized scene-source switches that do not name a window.
            } else {
                positional_parts.push(part);
            }
        }
        if !explicit_target && !positional_parts.is_empty() {
            let joined = positional_parts.join("|");
            if !is_bare_spec_keyword(&joined) {
                preferences.target = joined.trim().to_owned();
            }
        }
        preferences
    }

    /// The preferences a studio layer identity carries, layered over the
    /// active runtime settings registry.
    pub fn from_spec(spec: &str) -> Self {
        let registry = crate::engine_cli::runtime_settings().ok();
        Self::from_spec_with_settings(spec, registry.as_ref())
    }

    /// Translate these preferences into a fallback [`GameCaptureConfig`] so
    /// even the fallback scene source honors saved target, cursor and poll
    /// overrides instead of discarding them.
    pub fn to_fallback_config(
        &self,
        spec: &str,
    ) -> crate::screen_capture::studio::scene_sources::GameCaptureConfig {
        use crate::screen_capture::studio::scene_sources::{GameCaptureConfig, GameCaptureMode};
        let mut cfg = GameCaptureConfig::parse_spec(spec);
        if !self.target.trim().is_empty() {
            cfg.mode = GameCaptureMode::SpecificWindow;
            cfg.target = self.target.trim().to_owned();
        }
        cfg.capture_cursor = self.cursor;
        cfg.target_fps = (1000 / self.poll_ms.max(1)).clamp(1, 240) as u32;
        cfg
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

/// True when an actual operating-system graphics capture backend (WGC or DXGI
/// Desktop Duplication) is available to serve pixels here.
pub fn graphics_available() -> bool {
    #[cfg(windows)]
    {
        // Windows Graphics Capture and DXGI Desktop Duplication are genuine
        // graphics-API pixel paths on Windows.
        disc_os_ffi::capture_win::WgcSession::is_supported()
            || std::env::var_os("SESSIONNAME").is_some()
    }
    #[cfg(not(windows))]
    {
        // On Linux and other platforms only X11 region capture (`window`) and
        // the X11 window observer (`hook`) are implemented; never claim a
        // graphics-API pixel path that does not exist.
        false
    }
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

/// Select the concrete capture route against a caller-supplied list of
/// available methods. Returns `Ok((chosen_method, fallback_used, note))` or
/// `Err(reason)` when the requested route is unavailable and `fallback` is off.
pub fn choose_route_with(
    preferences: &Preferences,
    target: &GameTarget,
    available: &[CaptureMethod],
) -> R<(CaptureMethod, bool, Option<String>)> {
    let wanted = match preferences.method {
        CaptureMethod::Auto => {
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
        return Ok((wanted, false, None));
    }
    if !preferences.fallback {
        return Err(format!(
            "The {} route is unavailable for this target and the fallback is off",
            wanted.label()
        ));
    }
    if available.contains(&CaptureMethod::Window) {
        return Ok((
            CaptureMethod::Window,
            true,
            Some(format!(
                "The {} route is unavailable for this target; captured through window",
                wanted.label()
            )),
        ));
    }
    match available.first() {
        Some(&fallback) => Ok((
            fallback,
            true,
            Some(format!(
                "The {} route is unavailable for this target; captured through {}",
                wanted.label(),
                fallback.label()
            )),
        )),
        None => Err("No capture route is available for this target".to_owned()),
    }
}

/// Select the concrete capture route for `target` on this host.
pub fn choose_route(
    preferences: &Preferences,
    target: &GameTarget,
) -> R<(CaptureMethod, bool, Option<String>)> {
    let available = available_methods(target);
    choose_route_with(preferences, target, &available)
}

/// Pick the route the engine uses, and report why when it is not the one the
/// request asked for.
pub fn choose(preferences: &Preferences, target: &GameTarget) -> (CaptureMethod, Option<String>) {
    match choose_route(preferences, target) {
        Ok((method, _fallback, note)) => (method, note),
        Err(reason) => (preferences.method, Some(reason)),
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
        return Err("No game or application window is present on this desktop".to_owned());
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
    let wanted_lower = wanted.to_lowercase();
    let named = |target: &GameTarget| -> bool {
        target.id == wanted
            || target.title.eq_ignore_ascii_case(wanted)
            || target.title.to_lowercase().contains(&wanted_lower)
            || (!target.class.is_empty() && target.class.eq_ignore_ascii_case(wanted))
            || target
                .pid
                .is_some_and(|pid| pid > 0 && pid.to_string() == wanted)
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

/// Core grab seam with injectable graphics, observer, and window pixel paths
/// so runtime fallback and truthful method reporting are directly testable.
fn grab_with_backend<G, O, W>(
    preferences: &Preferences,
    target: &GameTarget,
    method: CaptureMethod,
    has_observer: bool,
    available: &[CaptureMethod],
    graphics_fn: G,
    observer_fn: O,
    window_fn: W,
) -> R<(Frame, CaptureMethod, Option<String>)>
where
    G: FnOnce(&GameTarget, devices::CaptureRect) -> R<(u32, u32, Vec<u8>)>,
    O: FnOnce(&str) -> R<()>,
    W: FnOnce(devices::CaptureRect) -> R<(u32, u32, Vec<u8>)>,
{
    let region = target.bounds.even();
    let (resolved_method, route_note) = if method == CaptureMethod::Auto {
        let (chosen, _fallback, note) = choose_route_with(preferences, target, available)?;
        (chosen, note)
    } else {
        (method, None)
    };

    let (captured_width, captured_height, bgra, actual_method, runtime_note) = match resolved_method
    {
        CaptureMethod::Graphics => match graphics_fn(target, region) {
            Ok((w, h, pixels)) => (w, h, pixels, CaptureMethod::Graphics, None),
            Err(reason) => {
                if !preferences.fallback {
                    return Err(reason);
                }
                let (w, h, pixels) = window_fn(region)?;
                (
                    w,
                    h,
                    pixels,
                    CaptureMethod::Window,
                    Some(format!(
                        "The graphics route failed ({reason}); captured through window"
                    )),
                )
            }
        },
        CaptureMethod::Hook => {
            let observer_ok = if has_observer {
                Ok(())
            } else {
                observer_fn(&target.id)
            };
            match observer_ok {
                Ok(()) => {
                    let (w, h, pixels) = window_fn(region)?;
                    (w, h, pixels, CaptureMethod::Hook, None)
                }
                Err(reason) => {
                    if !preferences.fallback {
                        return Err(format!("The hook route failed: {reason}"));
                    }
                    let (w, h, pixels) = window_fn(region)?;
                    (
                        w,
                        h,
                        pixels,
                        CaptureMethod::Window,
                        Some(format!(
                            "The hook route failed ({reason}); captured through window"
                        )),
                    )
                }
            }
        }
        CaptureMethod::Window | CaptureMethod::Auto => {
            let (w, h, pixels) = window_fn(region)?;
            (w, h, pixels, CaptureMethod::Window, None)
        }
    };

    let mut frame = Frame::from_bgra(captured_width, captured_height, now_ms(), bgra)?;
    if preferences.cursor {
        if let Some((pointer_x, pointer_y)) = devices::pointer_position() {
            if region.contains(pointer_x, pointer_y) {
                cursor::draw(&mut frame, pointer_x - region.x, pointer_y - region.y);
            }
        }
    }
    let note = match (route_note, runtime_note) {
        (Some(a), Some(b)) => Some(format!("{a}; {b}")),
        (a, b) => b.or(a),
    };
    Ok((frame, actual_method, note))
}

/// Read one frame of the target when the caller already holds (or does not
/// hold) an attached window observer.
pub fn grab_with_observer(
    preferences: &Preferences,
    target: &GameTarget,
    method: CaptureMethod,
    has_observer: bool,
) -> R<(Frame, CaptureMethod, Option<String>)> {
    let available = available_methods(target);
    grab_with_backend(
        preferences,
        target,
        method,
        has_observer,
        &available,
        graphics_grab,
        |id| devices::observe_window(id).map(|_| ()),
        window_grab,
    )
}

/// Read one frame of the target through the route the engine chose.
pub fn grab(
    preferences: &Preferences,
    target: &GameTarget,
    method: CaptureMethod,
) -> R<(Frame, CaptureMethod, Option<String>)> {
    grab_with_observer(preferences, target, method, false)
}

/// The operating system graphics route: read the window or display through
/// the platform's graphics capture API.
fn graphics_grab(target: &GameTarget, region: devices::CaptureRect) -> R<(u32, u32, Vec<u8>)> {
    #[cfg(windows)]
    {
        if disc_os_ffi::capture_win::WgcSession::is_supported() {
            if let Ok(hwnd) = target.id.parse::<isize>() {
                if hwnd > 0 {
                    if let Ok(mut wgc) = disc_os_ffi::capture_win::WgcSession::open(hwnd) {
                        let w = wgc.width();
                        let h = wgc.height();
                        if w >= 2 && h >= 2 {
                            let mut buf = vec![0u8; w * h * 4];
                            for _ in 0..20 {
                                match wgc.next_bgra(w, h, &mut buf) {
                                    Ok(true) => {
                                        return Ok((w as u32, h as u32, buf));
                                    }
                                    Ok(false) => {
                                        std::thread::sleep(std::time::Duration::from_millis(10));
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                    }
                }
            }
        }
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
    #[cfg(not(windows))]
    {
        let _ = (target, region);
        Err("No graphics capture route on this platform".to_owned())
    }
}

/// Cut the target's rectangle out of a whole-display picture.
#[cfg(any(windows, test))]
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
        width
            .try_into()
            .map_err(|_| "The captured picture is too wide".to_owned())?,
        height
            .try_into()
            .map_err(|_| "The captured picture is too tall".to_owned())?,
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
    match resolve(&found, preferences) {
        Err(reason) => json!({
            "available": false,
            "reason": reason,
            "targets": found.iter().map(target_entry).collect::<Vec<_>>(),
            "preferences": preferences.to_json(),
        }),
        Ok(target) => match choose_route(preferences, &target) {
            Err(reason) => json!({
                "available": false,
                "reason": reason,
                "target": target_entry(&target),
                "requested": preferences.method.label(),
                "fallback_used": false,
                "preferences": preferences.to_json(),
            }),
            Ok((method, fallback_used, note)) => {
                let mut report = json!({
                    "available": true,
                    "target": target_entry(&target),
                    "method": method.label(),
                    "requested": preferences.method.label(),
                    "fallback_used": fallback_used,
                    "preferences": preferences.to_json(),
                });
                if let Some(note) = note {
                    report["note"] = json!(note);
                }
                report
            }
        },
    }
}

/// Validate an optional capture dimension (`width` or `height`) without
/// truncating or wrapping oversized integer values.
fn requested_dimension(x: &Value, key: &str) -> R<Option<u32>> {
    let Some(raw) = x.get(key) else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(value) = raw.as_u64() else {
        return Err(format!(
            "The game capture {key} must be a whole number between 1 and {MAX_DIMENSION}"
        ));
    };
    if value == 0 {
        return Err(format!(
            "The game capture {key} must be between 1 and {MAX_DIMENSION}, got 0"
        ));
    }
    if value > u64::from(MAX_DIMENSION) {
        return Err(format!(
            "The game capture {key} ({value}) exceeds the maximum supported size of {MAX_DIMENSION} pixels"
        ));
    }
    u32::try_from(value).map(Some).map_err(|_| {
        format!(
            "The game capture {key} ({value}) exceeds the maximum supported size of {MAX_DIMENSION} pixels"
        )
    })
}

/// The `capture` report: one frame written to the requested destination.
pub fn capture(preferences: &Preferences, x: &Value) -> R<Value> {
    let requested_width = requested_dimension(x, "width")?;
    let requested_height = requested_dimension(x, "height")?;
    let found = targets();
    let target = resolve(&found, preferences)?;
    let (method, route_fallback, route_note) = choose_route(preferences, &target)?;
    let size = picture_size(&target, requested_width, requested_height);
    let (mut frame, used, runtime_note) = grab(preferences, &target, method)?;
    if size != (frame.width, frame.height) {
        frame = resize(&frame, size.0, size.1)?;
    }
    let destination = destination(x)?;
    let pixels: Vec<u32> = frame
        .bgra
        .chunks(4)
        .map(|pixel| u32::from_le_bytes([pixel[2], pixel[1], pixel[0], 0]))
        .collect();
    let encoded =
        crate::snapshot_png::encode(frame.width as usize, frame.height as usize, &pixels, &[]);
    std::fs::write(&destination, &encoded)
        .map_err(|reason| format!("Cannot write {}: {reason}", destination.display()))?;
    let fallback_used = route_fallback || runtime_note.is_some();
    let note = match (route_note, runtime_note) {
        (Some(a), Some(b)) => Some(format!("{a}; {b}")),
        (a, b) => b.or(a),
    };
    let mut report = json!({
        "output": destination.display().to_string(),
        "bytes": encoded.len(),
        "width": frame.width,
        "height": frame.height,
        "method": used.label(),
        "requested": preferences.method.label(),
        "fallback_used": fallback_used,
        "target": target_entry(&target),
    });
    if let Some(note) = note {
        report["note"] = json!(note);
    }
    Ok(report)
}

/// Resize a captured frame to the picture size a request names, through the
/// shared bicubic path the rest of the product rescales with.
fn resize(frame: &Frame, width: u32, height: u32) -> R<Frame> {
    use crate::screen_capture::upscale::{
        bgra_to_rgb24, chw_to_rgb24, rgb24_to_bgra, rgb24_to_chw,
    };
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
    Frame::from_bgra(
        width as u32,
        height as u32,
        frame.pts_ms,
        rgb24_to_bgra(&resized),
    )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings_registry::{SettingValue, SettingsRegistry};
    use disc_os_ffi::capture_devices::CaptureRect;

    fn sample_target(id: &str, title: &str, pid: Option<u32>, fullscreen: bool) -> GameTarget {
        GameTarget {
            id: id.to_owned(),
            title: title.to_owned(),
            class: "ArenaClass".to_owned(),
            pid,
            bounds: CaptureRect::new(10, 20, 64, 48),
            visible: true,
            fullscreen,
            focused: true,
        }
    }

    #[test]
    fn from_spec_with_settings_loads_all_saved_registry_preferences() {
        let mut reg = SettingsRegistry::new();
        reg.set_user(METHOD_SETTING, SettingValue::Text("window".into()))
            .unwrap();
        reg.set_user(TARGET_SETTING, SettingValue::Text("Saved Arena".into()))
            .unwrap();
        reg.set_user(CURSOR_SETTING, SettingValue::Bool(true))
            .unwrap();
        reg.set_user(FALLBACK_SETTING, SettingValue::Bool(false))
            .unwrap();
        reg.set_user(FOLLOW_SETTING, SettingValue::Bool(false))
            .unwrap();
        reg.set_user(POLL_SETTING, SettingValue::Int(75)).unwrap();

        // Bare studio layer specs must preserve every saved registry override.
        for bare in ["game_capture", "game_capture:any_fullscreen", "auto", ""] {
            let prefs = Preferences::from_spec_with_settings(bare, Some(&reg));
            assert_eq!(prefs.method, CaptureMethod::Window, "bare={bare}");
            assert_eq!(prefs.target, "Saved Arena", "bare={bare}");
            assert!(prefs.cursor, "bare={bare}");
            assert!(!prefs.fallback, "bare={bare}");
            assert!(!prefs.follow, "bare={bare}");
            assert_eq!(prefs.poll_ms, 75, "bare={bare}");
        }

        // Explicit spec switches override only the keys they name; untouched
        // fields stay bound to the saved registry.
        let partial = Preferences::from_spec_with_settings(
            "game_capture:window=Override Title|fps=20",
            Some(&reg),
        );
        assert_eq!(partial.target, "Override Title");
        assert_eq!(partial.poll_ms, 50);
        assert_eq!(partial.method, CaptureMethod::Window);
        assert!(partial.cursor);
        assert!(!partial.fallback);
        assert!(!partial.follow);

        // Explicit method/fallback/follow/cursor/poll_ms switches are honored too.
        let explicit = Preferences::from_spec_with_settings(
            "game_capture:method=hook|fallback=1|follow=1|cursor=0|poll_ms=16",
            Some(&reg),
        );
        assert_eq!(explicit.method, CaptureMethod::Hook);
        assert_eq!(explicit.target, "Saved Arena");
        assert!(!explicit.cursor);
        assert!(explicit.fallback);
        assert!(explicit.follow);
        assert_eq!(explicit.poll_ms, 16);
    }

    #[test]
    fn runtime_graphics_fallback_reports_window_and_reason_truthfully() {
        let target = sample_target("42", "Arena", Some(1234), true);
        let prefs = Preferences {
            method: CaptureMethod::Graphics,
            fallback: true,
            ..Preferences::default()
        };
        let available = [CaptureMethod::Graphics, CaptureMethod::Window];
        let (frame, used, note) = grab_with_backend(
            &prefs,
            &target,
            CaptureMethod::Graphics,
            false,
            &available,
            |_, _| Err("DXGI access denied".to_owned()),
            |_| Ok(()),
            |r| {
                Ok((
                    r.width,
                    r.height,
                    vec![0x77; (r.width * r.height * 4) as usize],
                ))
            },
        )
        .expect("fallback succeeds via window grab");
        assert_eq!((frame.width, frame.height), (64, 48));
        assert_eq!(
            used,
            CaptureMethod::Window,
            "must report the actual pixel path used, not the failed graphics route"
        );
        let note = note.expect("fallback must carry an explanatory note");
        assert!(
            note.contains("DXGI access denied") && note.contains("window"),
            "unexpected fallback note: {note}"
        );
    }

    #[test]
    fn runtime_graphics_failure_with_fallback_off_refuses_without_window_grab() {
        let target = sample_target("42", "Arena", Some(1234), true);
        let prefs = Preferences {
            method: CaptureMethod::Graphics,
            fallback: false,
            ..Preferences::default()
        };
        let available = [CaptureMethod::Graphics, CaptureMethod::Window];
        let mut window_called = false;
        let err = grab_with_backend(
            &prefs,
            &target,
            CaptureMethod::Graphics,
            false,
            &available,
            |_, _| Err("DXGI access denied".to_owned()),
            |_| Ok(()),
            |r| {
                window_called = true;
                Ok((
                    r.width,
                    r.height,
                    vec![0; (r.width * r.height * 4) as usize],
                ))
            },
        )
        .err()
        .expect("fallback=false must fail when graphics fails");
        assert!(
            !window_called,
            "window grab must not run when fallback is off"
        );
        assert!(err.contains("DXGI access denied"), "{err}");
    }

    #[test]
    fn runtime_hook_observer_failure_falls_back_truthfully_or_refuses() {
        let target = sample_target("42", "Arena", Some(1234), false);
        let available = [CaptureMethod::Hook, CaptureMethod::Window];

        let prefs_fb = Preferences {
            method: CaptureMethod::Hook,
            fallback: true,
            ..Preferences::default()
        };
        let (_, used, note) = grab_with_backend(
            &prefs_fb,
            &target,
            CaptureMethod::Hook,
            false,
            &available,
            |_, _| unreachable!(),
            |_| Err("observer refused".to_owned()),
            |r| {
                Ok((
                    r.width,
                    r.height,
                    vec![0x33; (r.width * r.height * 4) as usize],
                ))
            },
        )
        .expect("hook failure with fallback=true falls back to window");
        assert_eq!(used, CaptureMethod::Window);
        let note = note.expect("hook fallback must carry a note");
        assert!(
            note.contains("observer refused") && note.contains("window"),
            "{note}"
        );

        let prefs_no_fb = Preferences {
            method: CaptureMethod::Hook,
            fallback: false,
            ..Preferences::default()
        };
        let err = grab_with_backend(
            &prefs_no_fb,
            &target,
            CaptureMethod::Hook,
            false,
            &available,
            |_, _| unreachable!(),
            |_| Err("observer refused".to_owned()),
            |_| panic!("window grab must not run when fallback is off"),
        )
        .err()
        .expect("hook failure with fallback=false must fail");
        assert!(err.contains("observer refused"), "{err}");
    }

    #[test]
    fn unavailable_route_choose_route_respects_fallback_flag() {
        let target = sample_target("42", "Arena", Some(1234), true);
        let available = [CaptureMethod::Hook, CaptureMethod::Window];

        let prefs_fb = Preferences {
            method: CaptureMethod::Graphics,
            fallback: true,
            ..Preferences::default()
        };
        let (method, fallback_used, note) =
            choose_route_with(&prefs_fb, &target, &available).expect("fallback selects window");
        assert_eq!(method, CaptureMethod::Window);
        assert!(fallback_used);
        assert!(note.unwrap_or_default().contains("window"));

        let prefs_no_fb = Preferences {
            method: CaptureMethod::Graphics,
            fallback: false,
            ..Preferences::default()
        };
        let err = choose_route_with(&prefs_no_fb, &target, &available)
            .expect_err("unavailable route with fallback=false must refuse");
        assert!(err.contains("fallback is off"), "{err}");
    }

    #[test]
    fn missing_pid_serializes_as_null_and_never_matches_zero() {
        let without_pid = sample_target("99", "Legacy X11 Client", None, false);
        let with_pid = sample_target("100", "Modern App", Some(4242), false);

        let desc = describe(&without_pid, &[CaptureMethod::Window]);
        assert!(
            desc["pid"].is_null(),
            "missing PID must serialize as null, not 0: {desc}"
        );

        let zero_prefs = Preferences {
            target: "0".to_owned(),
            ..Preferences::default()
        };
        let err = resolve(&[without_pid.clone(), with_pid.clone()], &zero_prefs)
            .expect_err("target '0' must never match a target with missing PID");
        assert!(err.contains("0"), "{err}");

        let real_pid_prefs = Preferences {
            target: "4242".to_owned(),
            ..Preferences::default()
        };
        let resolved = resolve(&[without_pid, with_pid], &real_pid_prefs)
            .expect("positive PID resolves normally");
        assert_eq!(resolved.id, "100");
        assert_eq!(resolved.pid, Some(4242));
    }

    #[test]
    fn oversized_and_invalid_dimensions_are_rejected_without_wrapping() {
        let dir =
            std::env::temp_dir().join(format!("game-capture-dim-bounds-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("should-not-exist.png");
        let _ = std::fs::remove_file(&out);

        let prefs = Preferences::default();
        for (label, request) in [
            (
                "u32 overflow width 4294967296",
                json!({
                    "action": "capture",
                    "width": 4_294_967_296u64,
                    "height": 400,
                    "output": out.display().to_string(),
                }),
            ),
            (
                "u32 overflow height 4294967296",
                json!({
                    "action": "capture",
                    "width": 400,
                    "height": 4_294_967_296u64,
                    "output": out.display().to_string(),
                }),
            ),
            (
                "u64::MAX width",
                json!({
                    "action": "capture",
                    "width": u64::MAX,
                    "height": 400,
                    "output": out.display().to_string(),
                }),
            ),
            (
                "above maximum picture edge width 16385",
                json!({
                    "action": "capture",
                    "width": 16_385u64,
                    "height": 400,
                    "output": out.display().to_string(),
                }),
            ),
            (
                "zero width",
                json!({
                    "action": "capture",
                    "width": 0,
                    "height": 400,
                    "output": out.display().to_string(),
                }),
            ),
            (
                "negative height",
                json!({
                    "action": "capture",
                    "width": 400,
                    "height": -16,
                    "output": out.display().to_string(),
                }),
            ),
        ] {
            let err = capture(&prefs, &request).expect_err(&format!(
                "{label} must fail instead of wrapping or clamping"
            ));
            assert!(
                err.contains("width") || err.contains("height"),
                "{label} error must identify the invalid dimension: {err}"
            );
            assert!(
                !out.exists(),
                "{label} must not write an output file when rejected"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
