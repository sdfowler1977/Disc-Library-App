//! Thin safe wrappers for the device surface the dual-mode capture engine
//! consumes: monitors with geometry and DPI scale, top-level windows, a screen
//! region grab, camera and microphone devices, SDI hardware probes (DeckLink
//! and AJA) and keep-awake. Every unsafe FFI block stays in this crate; the
//! capture policy and orchestration live in src.
//!
//! The Linux paths degrade gracefully: a missing X11 or SDI device simply
//! reports no devices instead of failing, so headless runs keep working.
use std::path::Path;

pub type R<T> = Result<T, String>;

/// A rectangle in virtual-screen coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl CaptureRect {
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self { x, y, width, height }
    }

    /// Drop odd width/height bits; every encoder in the engine needs even planes.
    pub fn even(&self) -> Self {
        Self {
            x: self.x,
            y: self.y,
            width: self.width & !1,
            height: self.height & !1,
        }
    }

    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x
            && y >= self.y
            && (x - self.x) < self.width as i32
            && (y - self.y) < self.height as i32
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let x = i64::from(self.x).max(i64::from(other.x));
        let y = i64::from(self.y).max(i64::from(other.y));
        let right = (i64::from(self.x) + i64::from(self.width))
            .min(i64::from(other.x) + i64::from(other.width));
        let bottom = (i64::from(self.y) + i64::from(self.height))
            .min(i64::from(other.y) + i64::from(other.height));
        if right > x && bottom > y {
            Some(Self::new(x as i32, y as i32, (right - x) as u32, (bottom - y) as u32))
        } else {
            None
        }
    }

    pub fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

/// Compute the full virtual-desktop bounding rectangle across all enumerated
/// monitors (including negative-origin monitors left of or above the primary
/// display and secondary monitors beyond the primary extent), falling back to
/// `fallback` when no monitors with positive extents are enumerated.
pub fn virtual_desktop_bounds(monitors: &[MonitorInfo], fallback: CaptureRect) -> CaptureRect {
    let valid: Vec<&MonitorInfo> = monitors
        .iter()
        .filter(|m| m.bounds.width > 0 && m.bounds.height > 0)
        .collect();
    if valid.is_empty() {
        return fallback;
    }
    let mut left = valid
        .iter()
        .map(|m| i64::from(m.bounds.x))
        .min()
        .unwrap_or(0);
    let mut top = valid
        .iter()
        .map(|m| i64::from(m.bounds.y))
        .min()
        .unwrap_or(0);
    let mut right = valid
        .iter()
        .map(|m| i64::from(m.bounds.x) + i64::from(m.bounds.width))
        .max()
        .unwrap_or(0);
    let mut bottom = valid
        .iter()
        .map(|m| i64::from(m.bounds.y) + i64::from(m.bounds.height))
        .max()
        .unwrap_or(0);
    if fallback.width > 0 && fallback.height > 0 {
        let fb_left = i64::from(fallback.x);
        let fb_top = i64::from(fallback.y);
        let fb_right = fb_left + i64::from(fallback.width);
        let fb_bottom = fb_top + i64::from(fallback.height);
        // Only expand by the root screen when the monitor union does not
        // already account for a shifted negative-origin coordinate space.
        if left >= fb_left && top >= fb_top {
            left = left.min(fb_left);
            top = top.min(fb_top);
            right = right.max(fb_right);
            bottom = bottom.max(fb_bottom);
        }
    }
    if right <= left || bottom <= top {
        return fallback;
    }
    CaptureRect::new(
        left as i32,
        top as i32,
        (right - left) as u32,
        (bottom - top) as u32,
    )
}

/// Clamp a virtual-screen capture rectangle into the available desktop screen
/// bounds and align its extents down to even pixels. Returns `None` when the
/// rectangle does not intersect the screen or collapses below 2x2 pixels.
pub fn clamp_rect_to_screen(rect: CaptureRect, screen: CaptureRect) -> Option<CaptureRect> {
    let intersected = rect.intersection(&screen)?;
    let width = intersected.width & !1;
    let height = intersected.height & !1;
    if width < 2 || height < 2 {
        return None;
    }
    Some(CaptureRect::new(intersected.x, intersected.y, width, height))
}

/// Determine the virtual-desktop bounding rectangle backed by the X11 root
/// drawable `(0,0)..(root_w,root_h)`.
///
/// On standard X11 (including single-screen servers with unbacked virtual
/// `xrandr --setmonitor ... none` entries at negative coordinates), the root
/// drawable sits at `(root_origin.0, root_origin.1)` (typically `(0,0)`).
/// When output-backed monitors (`noutput > 0`) genuinely span negative virtual
/// coordinates and the root drawable width/height covers their full combined
/// span, the root drawable's virtual origin aligns with the minimum backed
/// monitor edge so negative-origin backed monitors map cleanly onto root pixels.
pub fn x11_root_framebuffer_bounds(
    backed_monitors: &[CaptureRect],
    root_origin: (i32, i32),
    root_w: u32,
    root_h: u32,
) -> CaptureRect {
    let mut ox = root_origin.0;
    let mut oy = root_origin.1;
    let valid: Vec<&CaptureRect> = backed_monitors
        .iter()
        .filter(|r| r.width > 0 && r.height > 0)
        .collect();
    if !valid.is_empty() {
        if ox == 0 {
            let min_x = valid.iter().map(|r| i64::from(r.x)).min().unwrap_or(0);
            let max_x = valid
                .iter()
                .map(|r| i64::from(r.x) + i64::from(r.width))
                .max()
                .unwrap_or(0);
            let span_w = max_x - min_x;
            if min_x < 0 && i64::from(root_w) >= span_w && max_x < i64::from(root_w) {
                ox = min_x as i32;
            }
        }
        if oy == 0 {
            let min_y = valid.iter().map(|r| i64::from(r.y)).min().unwrap_or(0);
            let max_y = valid
                .iter()
                .map(|r| i64::from(r.y) + i64::from(r.height))
                .max()
                .unwrap_or(0);
            let span_h = max_y - min_y;
            if min_y < 0 && i64::from(root_h) >= span_h && max_y < i64::from(root_h) {
                oy = min_y as i32;
            }
        }
    }
    CaptureRect::new(ox, oy, root_w, root_h)
}

/// Map a requested virtual-desktop capture rectangle onto an X11 root
/// framebuffer covering `root_bounds` in virtual-desktop space, returning
/// `(virtual_clamped_rect, drawable_x, drawable_y)` where `(drawable_x, drawable_y)`
/// are non-negative coordinates inside the `root_bounds.width x root_bounds.height`
/// root drawable.
pub fn x11_root_capture_rect_in_bounds(
    rect: CaptureRect,
    root_bounds: CaptureRect,
) -> Option<(CaptureRect, i32, i32)> {
    let clamped = clamp_rect_to_screen(rect, root_bounds)?;
    let draw_x = (i64::from(clamped.x) - i64::from(root_bounds.x)) as i32;
    let draw_y = (i64::from(clamped.y) - i64::from(root_bounds.y)) as i32;
    if draw_x < 0 || draw_y < 0 {
        return None;
    }
    Some((clamped, draw_x, draw_y))
}

/// Map a requested capture rectangle onto the X11 root drawable `(0,0)..(root_w,root_h)`
/// at its true root coordinates without shifting by unbacked negative virtual monitor
/// origins. Returns `None` when the requested rectangle lies outside `(0,0)..(root_w,root_h)`
/// or collapses below 2x2 pixels.
pub fn x11_root_capture_rect(rect: CaptureRect, root_w: u32, root_h: u32) -> Option<CaptureRect> {
    x11_root_capture_rect_in_bounds(rect, CaptureRect::new(0, 0, root_w, root_h))
        .map(|(clamped, _, _)| clamped)
}

/// Verify that a live framebuffer grab covered the full requested rectangle
/// when `allow_partial_clip` is false (monitor, multi-monitor, and `"all"`
/// captures). Refuses honestly when a virtual or negative-origin RandR
/// monitor extends outside the live framebuffer instead of silently clipping
/// or writing black-bar frames.
pub fn validate_framebuffer_coverage(
    grab: CaptureRect,
    captured_w: usize,
    captured_h: usize,
    allow_partial_clip: bool,
) -> R<()> {
    if captured_w < 2 || captured_h < 2 {
        return Err("The display region carries no picture".into());
    }
    if !allow_partial_clip {
        let expected_w = (grab.width & !1) as usize;
        let expected_h = (grab.height & !1) as usize;
        if captured_w != expected_w || captured_h != expected_h {
            return Err(format!(
                "Capture region ({},{},{}x{}) lies outside the live framebuffer (captured {}x{})",
                grab.x, grab.y, expected_w, expected_h, captured_w, captured_h
            ));
        }
    }
    Ok(())
}

/// Derive a stable, non-numeric display identifier (prefixed with `monitor:`)
/// from an OS output/device name (e.g. `HDMI-0`, `\\.\DISPLAY1`). Falls back
/// to `fallback_tag` when the name is empty or purely numeric, and appends a
/// suffix if another display already claimed the same identifier.
pub fn stable_monitor_id(raw_name: &str, fallback_tag: &str, used: &[String]) -> String {
    let stripped = raw_name
        .trim()
        .trim_start_matches("\\\\.\\")
        .trim_start_matches("\\\\?\\")
        .trim_start_matches("monitor:");
    let cleaned: String = stripped
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    let base = if trimmed.is_empty() || trimmed.bytes().all(|b| b.is_ascii_digit()) {
        fallback_tag
    } else {
        trimmed
    };
    let candidate = format!("monitor:{base}");
    if !used.iter().any(|existing| existing == &candidate) {
        return candidate;
    }
    let mut suffix = 2usize;
    loop {
        let next = format!("monitor:{base}-{suffix}");
        if !used.iter().any(|existing| existing == &next) {
            return next;
        }
        suffix += 1;
    }
}

/// One physical display, its virtual-screen bounds and its Windows scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorInfo {
    pub id: String,
    pub index: usize,
    pub name: String,
    pub bounds: CaptureRect,
    pub primary: bool,
    /// Desktop scaling as a percentage (96 DPI == 100).
    pub scale_percent: u32,
    /// The display's own dots per inch times one thousand; zero when the
    /// desktop does not report one.
    pub dpi_x1000: u32,
}

/// A visible top-level window with its title, owning process and bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowInfo {
    pub id: u64,
    pub title: String,
    pub pid: u32,
    pub bounds: CaptureRect,
    pub visible: bool,
    /// The index of the display that owns the window, when the desktop can
    /// say which one carries it; `None` when the window sits outside every
    /// display or the platform reports no displays.
    pub monitor_index: Option<usize>,
}

/// One top-level window as a game capture target needs to see it: the
/// identity a user picks by, the live geometry a follow reads, and the two
/// state bits that decide which capture method can serve the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameTarget {
    /// Stable textual identity. A window server identifier on X11, a decimal
    /// window handle on Windows.
    pub id: String,
    pub title: String,
    /// The window class or application id, which is what a launcher or a
    /// desktop entry names a program by.
    pub class: String,
    /// Owning process identifier when the window server reports one; `None`
    /// when absent (for example an X11 client that never sets `_NET_WM_PID`).
    pub pid: Option<u32>,
    pub bounds: CaptureRect,
    /// The window is mapped and can be captured.
    pub visible: bool,
    /// The desktop reports the window as covering its display edge to edge.
    pub fullscreen: bool,
    /// The window holds the desktop input focus.
    pub focused: bool,
}

/// Which capture method a target can be served by. `Hook` is the in-house
/// window observer path; it exists only where the desktop exposes window
/// events to an out-of-context observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMethod {
    /// Let the engine choose from what the desktop and the target allow.
    Auto,
    /// The operating system graphics path: display duplication or the
    /// windowed graphics capture session.
    Graphics,
    /// The in-house window observer path.
    Hook,
    /// Plain window capture of the target's on-screen region.
    Window,
}

impl CaptureMethod {
    /// The name a setting or a request uses for this method.
    pub fn label(self) -> &'static str {
        match self {
            CaptureMethod::Auto => "auto",
            CaptureMethod::Graphics => "graphics",
            CaptureMethod::Hook => "hook",
            CaptureMethod::Window => "window",
        }
    }

    /// Every method name a caller may name, in the order the engine prefers
    /// them when a request asks for `auto`.
    pub fn all() -> [CaptureMethod; 4] {
        [
            CaptureMethod::Auto,
            CaptureMethod::Graphics,
            CaptureMethod::Hook,
            CaptureMethod::Window,
        ]
    }
}

/// What changed on an observed target since the last check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowChange {
    /// A move, resize or restack event was reported for the window.
    pub geometry: bool,
    /// The window's fullscreen state changed.
    pub fullscreen: bool,
    /// The window gained or lost the input focus.
    pub focus: bool,
    /// The window was destroyed or unmapped.
    pub gone: bool,
}

impl WindowChange {
    /// True when any part of the target moved, resized or changed state.
    pub fn any(self) -> bool {
        self.geometry || self.fullscreen || self.focus || self.gone
    }
}

/// An in-house observer attached to one target window. It reports when the
/// desktop moves, resizes, restacks, refocuses or destroys the window, so a
/// capture can follow the target instead of polling blindly.
pub struct WindowObserver {
    id: String,
    last: GameTarget,
    #[cfg(windows)]
    hook: isize,
    #[cfg(target_os = "linux")]
    display: *mut std::ffi::c_void,
}

impl WindowObserver {
    /// The target this observer watches.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The last state the observer read.
    pub fn state(&self) -> &GameTarget {
        &self.last
    }

    /// Report and clear what changed on the target since the previous call.
    /// Both the in-house observer and a fresh read of the desktop contribute;
    /// neither can hide a change the other saw.
    pub fn changed(&mut self) -> WindowChange {
        let current = game_target(&self.id);
        #[cfg(target_os = "linux")]
        let change = platform::observer_delta(&mut self.display, &self.id, current.as_ref(), &self.last);
        #[cfg(not(target_os = "linux"))]
        let change = platform::observer_delta(current.as_ref(), &self.last);
        if let Some(current) = current {
            self.last = current;
        }
        change
    }
}

impl Drop for WindowObserver {
    fn drop(&mut self) {
        #[cfg(windows)]
        platform::release_observer(self.hook);
        #[cfg(target_os = "linux")]
        platform::release_observer(&mut self.display);
    }
}

/// Every candidate game or application window on the desktop.
pub fn game_targets() -> Vec<GameTarget> {
    #[cfg(windows)]
    {
        platform::game_targets()
    }
    #[cfg(target_os = "linux")]
    {
        platform::game_targets()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    Vec::new()
}

/// The current state of one window, read fresh so a moving or resizing target
/// can be followed. `None` when the window is gone.
pub fn game_target(id: &str) -> Option<GameTarget> {
    #[cfg(windows)]
    {
        platform::game_target(id)
    }
    #[cfg(target_os = "linux")]
    {
        platform::game_target(id)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = id;
        None
    }
}

/// Attach the in-house window observer to one target window.
pub fn observe_window(id: &str) -> R<WindowObserver> {
    #[cfg(windows)]
    {
        platform::observe_window(id)
    }
    #[cfg(target_os = "linux")]
    {
        platform::observe_window(id)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = id;
        Err("no window observer on this platform".to_string())
    }
}

/// The pointer position in virtual-screen coordinates, when the desktop
/// reports one. A hidden or unavailable pointer reads as `None`.
pub fn pointer_position() -> Option<(i32, i32)> {
    #[cfg(windows)]
    {
        platform::pointer_position()
    }
    #[cfg(target_os = "linux")]
    {
        platform::pointer_position()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Camera,
    Microphone,
}

/// A capture device: a camera or a microphone, named for the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraInfo {
    pub index: u32,
    pub name: String,
    pub kind: DeviceKind,
}

/// One detected SDI interface. The capability flags describe the vendor SDK
/// surface (timecode input/output and key/fill are present on every current
/// generation DeckLink and AJA SDI product); presence itself is probed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiDevice {
    pub vendor: String,
    pub model: String,
    pub timecode_in: bool,
    pub timecode_out: bool,
    pub key_fill: bool,
}

/// What this platform can do, so the engine can disable paths honestly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureCapabilities {
    pub platform: &'static str,
    pub monitor_enumeration: bool,
    pub window_enumeration: bool,
    pub region_capture: bool,
    pub camera_capture: bool,
    pub microphone_capture: bool,
    pub sdi: bool,
    pub keep_awake: bool,
    pub dpi_awareness: bool,
}

/// Windows display scale percentage from a raw DPI value (96 DPI == 100%).
pub fn scale_from_dpi(dpi: u32) -> u32 {
    (((dpi as u64).saturating_mul(100)) / 96).clamp(50, 500) as u32
}

/// Parse `Xft.dpi` from an X11 `RESOURCE_MANAGER` text blob, returning
/// milli-DPI (`dpi * 1000`). Follows Xrm precedence where later matching
/// lines override earlier ones and `Xft.dpi` outranks wildcard `*dpi`.
pub fn parse_xft_dpi_from_resources(text: &str) -> Option<u32> {
    let mut exact: Option<u32> = None;
    let mut wildcard: Option<u32> = None;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('!') || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = value.trim();
        let parsed = val
            .parse::<f64>()
            .ok()
            .filter(|dpi| dpi.is_finite() && *dpi > 0.0)
            .map(|dpi| (dpi * 1000.0).round() as u32)
            .filter(|dpi_x1000| *dpi_x1000 > 0);
        let Some(dpi_x1000) = parsed else {
            continue;
        };
        if key == "Xft.dpi" {
            exact = Some(dpi_x1000);
        } else if matches!(key, "*Xft.dpi" | "*.dpi" | "*dpi") {
            wildcard = Some(dpi_x1000);
        }
    }
    exact.or(wildcard)
}

/// The display that owns a window: the one whose center the window center
/// sits in, and failing that the one it overlaps most. A window outside
/// every display owns none.
pub fn owning_monitor(monitors: &[MonitorInfo], window: &CaptureRect) -> Option<usize> {
    let center = (
        window.x + window.width as i32 / 2,
        window.y + window.height as i32 / 2,
    );
    if let Some(index) = monitors
        .iter()
        .position(|monitor| monitor.bounds.contains(center.0, center.1))
    {
        return Some(index);
    }
    let mut best: Option<(u64, usize)> = None;
    for (index, monitor) in monitors.iter().enumerate() {
        let overlap = monitor
            .bounds
            .intersection(window)
            .map(|rect| rect.area())
            .unwrap_or(0);
        if overlap > 0 && best.map(|(area, _)| overlap > area).unwrap_or(true) {
            best = Some((overlap, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Canonical SDI vendor entry with the documented SDK capability flags.
pub fn sdi_device_for_vendor(vendor: &str) -> Option<SdiDevice> {
    let canonical = match vendor.to_ascii_lowercase().as_str() {
        "decklink" | "blackmagic" | "blackmagicdesign" => "DeckLink",
        "aja" | "ajantv1" | "konactv" => "AJA",
        _ => return None,
    };
    Some(SdiDevice {
        vendor: canonical.to_string(),
        model: format!("{canonical} SDI interface"),
        timecode_in: true,
        timecode_out: true,
        key_fill: true,
    })
}

/// Parse a Linux SDI device-node name (for example `blackmagic0` or
/// `ajantv1`) into an [`SdiDevice`]; `None` when the node is not an SDI device.
pub fn sdi_probe_from_node(name: &str) -> Option<SdiDevice> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("blackmagic") {
        sdi_device_for_vendor("decklink")
    } else if lower.starts_with("aja") {
        sdi_device_for_vendor("aja")
    } else {
        None
    }
}

/// Camera device nodes under `root` named `video<digits>`, sorted by index.
pub fn camera_devices_under(root: &Path) -> Vec<CameraInfo> {
    let mut found: Vec<CameraInfo> = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(digits) = name.strip_prefix("video") else {
            continue;
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        // Camera nodes are character devices; a directory with a matching name
        // is never a device.
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let Ok(index) = digits.parse::<u32>() else {
            continue;
        };
        found.push(CameraInfo {
            index,
            name: entry.path().to_string_lossy().into_owned(),
            kind: DeviceKind::Camera,
        });
    }
    found.sort_by_key(|c| c.index);
    found
}

/// SDI device nodes under `root`, sorted by vendor then index.
pub fn sdi_devices_under(root: &Path) -> Vec<SdiDevice> {
    let mut found: Vec<SdiDevice> = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        if let Some(mut device) = sdi_probe_from_node(&name) {
            // Node index keeps deterministic ordering for multi-port boards.
            let digits: String = name
                .bytes()
                .skip_while(|b| !b.is_ascii_digit())
                .take_while(|b| b.is_ascii_digit())
                .map(|b| b as char)
                .collect();
            if let Ok(index) = digits.parse::<u32>() {
                device.model = format!("{} SDI interface {index}", device.vendor);
            }
            found.push(device);
        }
    }
    found.sort_by(|a, b| (&a.vendor, &a.model).cmp(&(&b.vendor, &b.model)));
    found
}

/// The device surface this platform exposes. Presence of concrete devices is
/// answered by the enumeration functions; this reports the supported paths.
pub fn capture_capabilities() -> CaptureCapabilities {
    #[cfg(windows)]
    {
        CaptureCapabilities {
            platform: "windows",
            monitor_enumeration: true,
            window_enumeration: true,
            region_capture: true,
            camera_capture: true,
            microphone_capture: true,
            sdi: true,
            keep_awake: true,
            dpi_awareness: true,
        }
    }
    #[cfg(target_os = "linux")]
    {
        CaptureCapabilities {
            platform: "linux",
            monitor_enumeration: true,
            window_enumeration: false,
            region_capture: true,
            camera_capture: true,
            microphone_capture: false,
            sdi: true,
            keep_awake: true,
            dpi_awareness: false,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        CaptureCapabilities {
            platform: "other",
            monitor_enumeration: false,
            window_enumeration: false,
            region_capture: false,
            camera_capture: false,
            microphone_capture: false,
            sdi: false,
            keep_awake: false,
            dpi_awareness: false,
        }
    }
}

#[cfg(windows)]
mod platform {
    #![allow(non_snake_case)]
    use super::{CaptureRect, MonitorInfo, SdiDevice, WindowInfo};
    use crate::capture_win::{BitmapInfoHeader, H, P, Rect};
    use crate::platform_win::wide;

    #[repr(C)]
    #[derive(Default)]
    struct MonitorInfoExW {
        cb_size: u32,
        rc_monitor: Rect,
        rc_work: Rect,
        dw_flags: u32,
        sz_device: [u16; 32],
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplayMonitors(
            hdc: H,
            clip: *const Rect,
            cb: unsafe extern "system" fn(H, H, *mut Rect, isize) -> i32,
            data: isize,
        ) -> i32;
        fn GetMonitorInfoW(hmon: H, info: *mut MonitorInfoExW) -> i32;
        fn EnumWindows(cb: unsafe extern "system" fn(H, isize) -> i32, lparam: isize) -> i32;
        fn IsWindowVisible(w: H) -> i32;
        fn GetWindowTextW(w: H, buf: *mut u16, max: i32) -> i32;
        fn GetWindowRect(w: H, r: *mut Rect) -> i32;
        fn GetWindowThreadProcessId(w: H, pid: *mut u32) -> u32;
        fn GetForegroundWindow() -> H;
        fn GetDC(w: H) -> H;
        fn ReleaseDC(w: H, dc: H) -> i32;
        fn GetSystemMetrics(i: i32) -> i32;
        fn SetProcessDPIAware() -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(dc: H) -> H;
        fn DeleteDC(dc: H) -> i32;
        fn CreateCompatibleBitmap(dc: H, w: i32, h: i32) -> H;
        fn SelectObject(dc: H, obj: H) -> H;
        fn DeleteObject(obj: H) -> i32;
        fn BitBlt(dst: H, x: i32, y: i32, w: i32, h: i32, src: H, sx: i32, sy: i32, rop: u32) -> i32;
        fn GetDIBits(dc: H, bmp: H, start: u32, lines: u32, bits: P, bmi: *mut BitmapInfoHeader, usage: u32) -> i32;
    }

    #[link(name = "shcore")]
    extern "system" {
        fn GetDpiForMonitor(hmon: H, dpi_type: i32, dpi_x: *mut u32, dpi_y: *mut u32) -> i32;
        fn SetProcessDpiAwareness(awareness: i32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: P, flags: u32) -> P;
        fn GetProcAddress(lib: P, name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> P;
        fn QueryFullProcessImageNameW(process: P, flags: u32, name: *mut u16, size: *mut u32) -> i32;
        fn SetThreadExecutionState(flags: u32) -> u32;
    }
    use crate::win_kernel::CloseHandle;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(key: P, sub: *const u16, options: u32, access: u32, result: *mut P) -> i32;
        fn RegCloseKey(key: P) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(p: *mut u16);
    }

    #[link(name = "mf")]
    extern "system" {
        fn MFEnumDeviceSources(attributes: P, activates: *mut *mut P, count: *mut u32) -> i32;
    }

    const HKLM: P = (i32::MIN + 2) as isize as P;
    const KEY_READ: u32 = 0x0002_0019;
    const SRCCOPY: u32 = 0x00CC_0020;
    const MDT_EFFECTIVE_DPI: i32 = 0;
    /// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, a pseudo-handle value of -4.
    const PER_MONITOR_AWARE_V2: H = -4;
    const PROCESS_PER_MONITOR_DPI_AWARE: i32 = 2;
    const E_ACCESSDENIED: i32 = 0x8007_0005u32 as i32;
    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;
    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;

    extern "system" fn monitor_cb(hmon: H, _hdc: H, _clip: *mut Rect, data: isize) -> i32 {
        // SAFETY: data points at the Vec<MonitorInfo> owned by enumerate_monitors
        // for the whole synchronous enumeration.
        let list = unsafe { &mut *(data as *mut Vec<MonitorInfo>) };
        let mut info = MonitorInfoExW {
            cb_size: std::mem::size_of::<MonitorInfoExW>() as u32,
            ..MonitorInfoExW::default()
        };
        // SAFETY: info is a valid MonitorInfoExW in owned stack memory with cb_size set;
        // GetMonitorInfoW only writes into it.
        let ok = unsafe { GetMonitorInfoW(hmon, &mut info) };
        if ok != 0 {
            let index = list.len();
            let nul = info.sz_device.iter().position(|&c| c == 0).unwrap_or(32);
            let name = String::from_utf16_lossy(&info.sz_device[..nul]);
            let r = info.rc_monitor;
            let width = (r.r - r.l).max(2) as u32;
            let height = (r.b - r.t).max(2) as u32;
            let mut dpi_x = 0u32;
            let mut dpi_y = 0u32;
            // SAFETY: hmon is the handle the system just handed to the callback;
            // GetDpiForMonitor writes two u32 outputs and returns an HRESULT.
            let reported = unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) };
            let (scale, dpi_x1000) = if reported == 0 && dpi_x > 0 {
                (super::scale_from_dpi(dpi_x), dpi_x.saturating_mul(1000))
            } else {
                (100, 96_000)
            };
            let used: Vec<String> = list.iter().map(|m| m.id.clone()).collect();
            let id = super::stable_monitor_id(&name, &format!("display-{}", index + 1), &used);
            list.push(MonitorInfo {
                id,
                index,
                name: if name.is_empty() { format!("Display {}", index + 1) } else { name },
                bounds: CaptureRect::new(r.l, r.t, width, height),
                primary: (info.dw_flags & 1) != 0,
                scale_percent: scale,
                dpi_x1000,
            });
        }
        1
    }

    extern "system" fn window_cb(hwnd: H, data: isize) -> i32 {
        // SAFETY: data points at the Vec<WindowInfo> owned by enumerate_windows
        // for the whole synchronous enumeration.
        let list = unsafe { &mut *(data as *mut Vec<WindowInfo>) };
        // SAFETY: hwnd is a valid handle produced by EnumWindows; the queries
        // below only read window state into owned stack buffers.
        unsafe {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let mut buf = [0u16; 256];
            let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if len <= 0 {
                return 1;
            }
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            let mut wr = Rect::default();
            if GetWindowRect(hwnd, &mut wr) == 0 {
                return 1;
            }
            let width = wr.r - wr.l;
            let height = wr.b - wr.t;
            if width < 32 || height < 32 {
                return 1;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            list.push(WindowInfo {
                id: hwnd as u64,
                title,
                pid,
                bounds: CaptureRect::new(wr.l, wr.t, width as u32, height as u32).even(),
                visible: true,
                monitor_index: None,
            });
        }
        1
    }

    extern "system" fn game_window_cb(hwnd: H, data: isize) -> i32 {
        // SAFETY: data points at the Vec<GameTarget> owned by game_targets for
        // the whole synchronous enumeration.
        let list = unsafe { &mut *(data as *mut Vec<super::GameTarget>) };
        // SAFETY: hwnd is a valid handle produced by EnumWindows; read_target
        // only reads window state into owned buffers.
        if let Some(target) = unsafe { read_target(hwnd) } {
            if target.visible
                && !target.title.is_empty()
                && target.bounds.width >= 32
                && target.bounds.height >= 32
            {
                list.push(target);
            }
        }
        1
    }

    /// Enumerate every display with bounds, primary flag and desktop scale.
    pub fn enumerate_monitors() -> Vec<MonitorInfo> {
        let _ = set_dpi_awareness();
        let mut list: Vec<MonitorInfo> = Vec::new();
        // SAFETY: a valid pointer to the stack Vec is handed to a synchronous
        // enumeration; the callback only pushes into it.
        unsafe {
            EnumDisplayMonitors(
                0,
                std::ptr::null(),
                monitor_cb,
                (&mut list as *mut Vec<MonitorInfo>) as isize,
            );
        }
        if list.is_empty() {
            // SAFETY: SM_CXSCREEN(0)/SM_CYSCREEN(1) are valid metric indices;
            // the primary desktop always exists once a session is interactive.
            let (w, h) = unsafe {
                (
                    GetSystemMetrics(0).max(2) as u32,
                    GetSystemMetrics(1).max(2) as u32,
                )
            };
            list.push(MonitorInfo {
                id: "monitor:primary".to_string(),
                index: 0,
                name: "Primary".to_string(),
                bounds: CaptureRect::new(0, 0, w, h),
                primary: true,
                scale_percent: 100,
                dpi_x1000: 96_000,
            });
        }
        list
    }

    /// Enumerate visible top-level windows with title, pid and bounds, each
    /// carrying the display that owns it.
    pub fn enumerate_windows() -> Vec<WindowInfo> {
        let _ = set_dpi_awareness();
        let mut list: Vec<WindowInfo> = Vec::new();
        // SAFETY: a valid pointer to the stack Vec is handed to a synchronous
        // enumeration; the callback only pushes into it.
        unsafe {
            EnumWindows(window_cb, (&mut list as *mut Vec<WindowInfo>) as isize);
        }
        let monitors = enumerate_monitors();
        for window in &mut list {
            window.monitor_index = super::owning_monitor(&monitors, &window.bounds);
        }
        list
    }

    /// Read the real foreground window title and owning process name.
    pub fn active_window_info() -> Option<(String, String)> {
        // SAFETY: Win32 window and process queries write into stack-owned UTF-16
        // buffers and close the temporary limited-information process handle.
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd == 0 {
                return None;
            }
            let mut buf = [0u16; 512];
            let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            let title = if len > 0 {
                String::from_utf16_lossy(&buf[..len as usize])
            } else {
                String::new()
            };
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let mut process = String::new();
            if pid != 0 {
                let hproc = OpenProcess(0x1000, 0, pid);
                if !hproc.is_null() {
                    let mut img = [0u16; 520];
                    let mut cap = img.len() as u32;
                    if QueryFullProcessImageNameW(hproc, 0, img.as_mut_ptr(), &mut cap) != 0
                        && cap > 0
                    {
                        let full =
                            String::from_utf16_lossy(&img[..(cap as usize).min(img.len())]);
                        if let Some(stem) = std::path::Path::new(&full)
                            .file_stem()
                            .and_then(|s| s.to_str())
                        {
                            process = stem.to_owned();
                        } else if let Some(name) = std::path::Path::new(&full)
                            .file_name()
                            .and_then(|s| s.to_str())
                        {
                            process = name.to_owned();
                        }
                    }
                    CloseHandle(hproc);
                }
            }
            if title.is_empty() && process.is_empty() {
                None
            } else {
                Some((title, process))
            }
        }
    }

    /// Grab one virtual-screen region as top-down BGRA.
    pub fn capture_region_bgra(rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
        let _ = set_dpi_awareness();
        let rect = unsafe {
            let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if vw > 0 && vh > 0 {
                let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
                let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
                let virtual_screen = CaptureRect::new(vx, vy, vw as u32, vh as u32);
                super::clamp_rect_to_screen(rect, virtual_screen).ok_or_else(|| {
                    format!(
                        "Capture region ({},{},{}x{}) lies outside the virtual desktop ({},{},{}x{})",
                        rect.x, rect.y, rect.width, rect.height, vx, vy, vw, vh
                    )
                })?
            } else {
                rect
            }
        };
        let width = (rect.width as i32).max(2) & !1;
        let height = (rect.height as i32).max(2) & !1;
        let mut out = vec![0u8; width as usize * height as usize * 4];
        // SAFETY: every GDI handle is checked for zero and deterministically
        // released before returning; GetDIBits writes into the owned buffer.
        unsafe {
            let screen_dc = GetDC(0);
            if screen_dc == 0 {
                return Err("GetDC(0) failed".to_string());
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            let bmp = CreateCompatibleBitmap(screen_dc, width, height);
            if mem_dc == 0 || bmp == 0 {
                if bmp != 0 {
                    DeleteObject(bmp);
                }
                if mem_dc != 0 {
                    DeleteDC(mem_dc);
                }
                ReleaseDC(0, screen_dc);
                return Err("GDI bitmap creation failed".to_string());
            }
            let old = SelectObject(mem_dc, bmp);
            let blt = BitBlt(mem_dc, 0, 0, width, height, screen_dc, rect.x, rect.y, SRCCOPY);
            let mut bmi = BitmapInfoHeader {
                size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                width,
                height: -height, // top-down BGRA
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_ppm: 0,
                y_ppm: 0,
                clr_used: 0,
                clr_important: 0,
            };
            if blt != 0 {
                GetDIBits(mem_dc, bmp, 0, height as u32, out.as_mut_ptr() as P, &mut bmi, 0);
            }
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(0, screen_dc);
            if blt == 0 {
                return Err("BitBlt failed".to_string());
            }
        }
        // GDI 32-bit BI_RGB writes 0 into the unused alpha byte (BGRX); force
        // opaque alpha (255) so compositors never treat screen grabs as transparent.
        for px in out.chunks_exact_mut(4) {
            px[3] = 0xFF;
        }
        Ok((width as usize, height as usize, out))
    }

    /// Hold the system and display awake for the lifetime of a recording.
    pub fn set_keep_awake(enable: bool) -> bool {
        let flags = if enable {
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        } else {
            ES_CONTINUOUS
        };
        // SAFETY: the argument is only a bitmask of documented ES_* flags.
        unsafe { SetThreadExecutionState(flags) != 0 }
    }

    /// Make this process per-monitor DPI aware so captures report physical
    /// pixels and no black box appears when Windows scaling is off. Must run
    /// before the first window or monitor query; cached in a OnceLock so
    /// repeated calls report the established awareness cleanly.
    pub fn set_dpi_awareness() -> bool {
        static AWARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AWARE.get_or_init(|| {
            // SAFETY: user32.dll is always loadable; the resolved procedure takes
            // one pseudo-handle argument and returns a BOOL. Falling back to the
            // shcore per-monitor API and finally SetProcessDPIAware keeps older
            // Windows releases working.
            unsafe {
                let user32 = LoadLibraryExW(wide("user32.dll").as_ptr(), std::ptr::null_mut(), 0);
                if !user32.is_null() {
                    let name = b"SetProcessDpiAwarenessContext\0";
                    let proc = GetProcAddress(user32, name.as_ptr());
                    if !proc.is_null() {
                        let set: unsafe extern "system" fn(H) -> i32 =
                            std::mem::transmute(proc);
                        if set(PER_MONITOR_AWARE_V2) != 0 {
                            FreeLibrary(user32);
                            return true;
                        }
                    }
                    FreeLibrary(user32);
                }
                let hr = SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE);
                if hr == 0 || hr == E_ACCESSDENIED {
                    return true;
                }
                SetProcessDPIAware() != 0
            }
        })
    }

    fn registry_key_exists(sub: &str) -> bool {
        let wide_name = wide(sub);
        let mut key = std::ptr::null_mut();
        // SAFETY: a valid machine-root pseudo-handle and a NUL-terminated wide
        // sub-key name; RegOpenKeyExW only writes the output handle on success.
        let opened = unsafe {
            RegOpenKeyExW(
                HKLM,
                wide_name.as_ptr(),
                0,
                KEY_READ,
                &mut key,
            )
        };
        if opened == 0 && !key.is_null() {
            // SAFETY: key was opened by the call above and is closed exactly once.
            unsafe { RegCloseKey(key) };
            true
        } else {
            false
        }
    }

    fn dll_present(name: &str) -> bool {
        let wide_name = wide(name);
        // SAFETY: a NUL-terminated wide DLL name; a null result means the DLL
        // is not installed, and any loaded module is released before returning.
        unsafe {
            let module = LoadLibraryExW(wide_name.as_ptr(), std::ptr::null_mut(), 0);
            if module.is_null() {
                false
            } else {
                FreeLibrary(module);
                true
            }
        }
    }

    /// Probe for installed DeckLink and AJA driver-level SDI support.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        let mut found = Vec::new();
        if dll_present("DeckLinkApi.dll") || registry_key_exists("SOFTWARE\\Blackmagic Design\\DeckLink") {
            if let Some(device) = super::sdi_device_for_vendor("decklink") {
                found.push(device);
            }
        }
        if dll_present("LibAJA.dll") || registry_key_exists("SOFTWARE\\AJA") {
            if let Some(device) = super::sdi_device_for_vendor("aja") {
                found.push(device);
            }
        }
        found
    }

    macro_rules! vcall {
        ($o:expr, $i:expr $(, $t:ty => $v:expr)* $(,)?) => {{
            let ptr: P = $o;
            let f: unsafe extern "system" fn(P, $($t),*) -> i32 =
                unsafe { std::mem::transmute(*(*(ptr as *const *const P)).add($i)) };
            unsafe { f(ptr, $($v),*) }
        }};
    }

    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE
    const ATTR_SOURCE_TYPE: crate::media_mf::G =
        crate::media_mf::g(0xc60ac5fe_252a_478f_a0ef_bc8fa5f7cad3);
    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID
    const VIDCAP_GUID: crate::media_mf::G =
        crate::media_mf::g(0x8ac3587a_4ae7_42d8_99e0_0a6013eef90f);
    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_AUDCAP_GUID
    const AUDCAP_GUID: crate::media_mf::G =
        crate::media_mf::g(0x14dd9a1c_7cff_41be_b1b9_ba1ac6ecb571);
    // MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME
    const ATTR_FRIENDLY_NAME: crate::media_mf::G =
        crate::media_mf::g(0x60d0e559_52f8_4fa2_bbce_acdb34a8ec01);

    fn enumerate_mf(
        kind: super::DeviceKind,
        source_type: crate::media_mf::G,
        mut visit: impl FnMut(&super::CameraInfo, P),
    ) -> Vec<super::CameraInfo> {
        let mut found = Vec::new();
        // SAFETY: the session starts one COM apartment and Media Foundation for
        // this call and shuts both down on drop.
        let session = match crate::media_mf::Session::new() {
            Ok(s) => s,
            Err(_) => return found,
        };
        let attributes = match crate::media_mf::C::attr() {
            Ok(a) => a,
            Err(_) => return found,
        };
        if attributes.guid(ATTR_SOURCE_TYPE, source_type).is_err() {
            return found;
        }
        let mut activates: *mut P = std::ptr::null_mut();
        let mut count = 0u32;
        // SAFETY: attributes is a live IMFAttributes; the out parameter receives
        // a CoTaskMemFree-allocated array of IMFActivate pointers and the count.
        let hr = unsafe { MFEnumDeviceSources(attributes.0, &mut activates, &mut count) };
        if hr < 0 || activates.is_null() {
            if !activates.is_null() {
                // SAFETY: the failed call may still have allocated the array.
                unsafe { CoTaskMemFree(activates as *mut u16) };
            }
            return found;
        }
        // SAFETY: activates points at `count` owned IMFActivate pointers.
        let items = unsafe { std::slice::from_raw_parts(activates, count as usize) };
        for (index, activate) in items.iter().enumerate() {
            let mut text: *mut u16 = std::ptr::null_mut();
            let mut length = 0u32;
            // SAFETY: *activate is a live IMFActivate; GetAllocatedString writes
            // a CoTaskMemFree-allocated wide string plus its length.
            let hr = vcall!(*activate, 13, *const crate::media_mf::G => &ATTR_FRIENDLY_NAME, *mut *mut u16 => &mut text, *mut u32 => &mut length);
            if hr >= 0 && !text.is_null() {
                // SAFETY: text addresses `length` characters plus a NUL terminator.
                let nul = (0..=length as usize)
                    .position(|i| unsafe { *text.add(i) } == 0)
                    .unwrap_or(length as usize);
                let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, nul) });
                found.push(super::CameraInfo {
                    index: index as u32,
                    name: if name.is_empty() {
                        format!(
                            "{} {}",
                            if kind == super::DeviceKind::Camera { "Camera" } else { "Microphone" },
                            index + 1
                        )
                    } else {
                        name
                    },
                    kind,
                });
                if let Some(device) = found.last() {
                    visit(device, *activate);
                }
                // SAFETY: text was allocated by GetAllocatedString for this call.
                unsafe { CoTaskMemFree(text) };
            }
            // SAFETY: the activate array element owns one reference released here.
            vcall!(*activate, 2);
        }
        // SAFETY: the array itself was allocated by MFEnumDeviceSources.
        unsafe { CoTaskMemFree(activates as *mut u16) };
        drop(session);
        found
    }

    /// Enumerate cameras and microphones through Media Foundation.
    pub fn list_cameras() -> Vec<super::CameraInfo> {
        let mut found = enumerate_mf(super::DeviceKind::Camera, VIDCAP_GUID, |_, _| {});
        found.extend(enumerate_mf(super::DeviceKind::Microphone, AUDCAP_GUID, |_, _| {}));
        found
    }

    /// Activate only the selected device. Recheck its kind, index and friendly
    /// name in case a USB device was disconnected after enumeration.
    pub fn open_capture_device(device: &super::CameraInfo) -> Result<crate::media_mf::C, String> {
        use crate::media_mf::{g, C, G};
        const MEDIA_SOURCE: G = g(0x279a808d_aec7_40c8_9c6b_a6b492c78a66);
        let subtype = match device.kind {
            super::DeviceKind::Camera => VIDCAP_GUID,
            super::DeviceKind::Microphone => AUDCAP_GUID,
        };
        let mut reader = Err(format!("{} is no longer connected", device.name));
        enumerate_mf(device.kind, subtype, |candidate, activate| {
            if candidate != device {
                return;
            }
            let mut source: P = std::ptr::null_mut();
            // SAFETY: IMFActivate::ActivateObject follows IMFAttributes at
            // slot 33. The enumerator owns activate until this callback exits.
            let hr = vcall!(activate, 33, *const G => &MEDIA_SOURCE, *mut P => &mut source);
            if hr < 0 || source.is_null() {
                reader = Err(format!("Cannot open {} ({hr:#x})", device.name));
                return;
            }
            // SAFETY: ActivateObject returned an owned IMFMediaSource. Drop
            // our reference after the reader takes its own, or shut down the
            // unused source via IMFMediaSource::Shutdown if creation failed.
            reader = unsafe { C::from_device(source) };
            if reader.is_err() {
                vcall!(source, 12);
            }
            vcall!(source, 2);
        });
        reader
    }

    // The in-house window observer. A window event hook is installed out of
    // context, so the observer never enters the target process and never has
    // to share an address space with the game.
    type WinEventProc =
        unsafe extern "system" fn(H, u32, H, i32, H, u32, u32);

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn SetWinEventHook(
            event_min: u32,
            event_max: u32,
            module: H,
            procedure: WinEventProc,
            id_process: u32,
            id_thread: u32,
            flags: u32,
        ) -> H;
        fn UnhookWinEvent(hook: H) -> i32;
        fn GetClassNameW(window: H, buffer: *mut u16, max: i32) -> i32;
        fn IsWindow(window: H) -> i32;
        fn GetCursorPos(point: *mut Point) -> i32;
    }

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmGetWindowAttribute(window: H, attribute: u32, value: *mut u32, size: u32) -> i32;
    }

    const EVENT_SYSTEM_FOREGROUND: u32 = 0x0003;
    const EVENT_OBJECT_REORDER: u32 = 0x8004;
    const EVENT_OBJECT_LOCATIONCHANGE: u32 = 0x800B;
    const WINEVENT_OUTOFCONTEXT: u32 = 0x0000;
    /// DWMWA_CLOAKED: a cloaked window is one the compositor hides, which is
    /// how a minimized or a virtual-desktop window reports itself.
    const DWMWA_CLOAKED: u32 = 14;
    /// A window is treated as fullscreen when it covers its display to within
    /// this many pixels on every side; decorations and a thin border are the
    /// only things that keep a true fullscreen from matching exactly.
    const FULLSCREEN_SLACK: i32 = 8;

    static OBSERVED_WINDOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static OBSERVED_EVENTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    const CHANGE_GEOMETRY: u32 = 1;
    const CHANGE_FOCUS: u32 = 2;
    const CHANGE_GONE: u32 = 4;

    unsafe extern "system" fn window_event_proc(
        _hook: H,
        event: u32,
        window: H,
        _object: i32,
        _child: H,
        _thread: u32,
        _time: u32,
    ) {
        use std::sync::atomic::Ordering;
        if window as u64 != OBSERVED_WINDOW.load(Ordering::Relaxed) {
            return;
        }
        let bit = match event {
            EVENT_SYSTEM_FOREGROUND => CHANGE_FOCUS,
            EVENT_OBJECT_LOCATIONCHANGE | EVENT_OBJECT_REORDER => CHANGE_GEOMETRY,
            _ => return,
        };
        OBSERVED_EVENTS.fetch_or(bit, Ordering::Relaxed);
    }

    /// Read one window's identity and live state. `None` when the handle is no
    /// longer a window or the desktop refuses to report it.
    unsafe fn read_target(window: H) -> Option<super::GameTarget> {
        if IsWindow(window) == 0 {
            return None;
        }
        let mut title_buffer = [0u16; 256];
        let title_length = GetWindowTextW(window, title_buffer.as_mut_ptr(), 255);
        let title = if title_length > 0 {
            String::from_utf16_lossy(&title_buffer[..title_length as usize])
        } else {
            String::new()
        };
        let mut class_buffer = [0u16; 256];
        let class_length = GetClassNameW(window, class_buffer.as_mut_ptr(), 255);
        let class = if class_length > 0 {
            String::from_utf16_lossy(&class_buffer[..class_length as usize])
        } else {
            String::new()
        };
        let mut bounds = Rect::default();
        if GetWindowRect(window, &mut bounds) == 0 {
            return None;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(window, &mut pid);
        let pid = (pid > 0).then_some(pid);
        let visible = IsWindowVisible(window) != 0;
        // A cloaked window is hidden by the compositor even though the desktop
        // still reports it as visible.
        let mut cloaked = 0u32;
        // SAFETY: the attribute value is a u32 out parameter of the documented size.
        let _ = unsafe { DwmGetWindowAttribute(window, DWMWA_CLOAKED, &mut cloaked, 4) };
        let visible = visible && cloaked == 0;
        let rect = super::CaptureRect::new(
            bounds.l,
            bounds.t,
            (bounds.r - bounds.l).max(0) as u32,
            (bounds.b - bounds.t).max(0) as u32,
        )
        .even();
        let focused = GetForegroundWindow() as u64 == window as u64;
        Some(super::GameTarget {
            id: window.to_string(),
            title,
            class,
            pid,
            bounds: rect,
            visible,
            fullscreen: false,
            focused,
        })
    }

    /// A window is fullscreen when it covers the display that carries it, and
    /// only then; a maximized window leaves the taskbar strip uncovered.
    fn mark_fullscreen(targets: &mut [super::GameTarget]) {
        let monitors = enumerate_monitors();
        for target in targets.iter_mut() {
            let Some(index) = super::owning_monitor(&monitors, &target.bounds) else {
                continue;
            };
            let Some(display) = monitors.get(index) else {
                continue;
            };
            let covers = target.bounds.x <= display.bounds.x + FULLSCREEN_SLACK
                && target.bounds.y <= display.bounds.y + FULLSCREEN_SLACK
                && target.bounds.x + target.bounds.width as i32
                    >= display.bounds.x + display.bounds.width as i32 - FULLSCREEN_SLACK
                && target.bounds.y + target.bounds.height as i32
                    >= display.bounds.y + display.bounds.height as i32 - FULLSCREEN_SLACK;
            target.fullscreen = covers;
        }
    }

    pub fn game_targets() -> Vec<super::GameTarget> {
        let _ = set_dpi_awareness();
        let mut found = Vec::new();
        // SAFETY: EnumWindows invokes game_window_cb once per top-level window
        // and the lparam outlives the synchronous enumeration.
        unsafe {
            EnumWindows(game_window_cb, (&mut found as *mut Vec<super::GameTarget>) as isize);
        }
        mark_fullscreen(&mut found);
        found
    }

    pub fn game_target(id: &str) -> Option<super::GameTarget> {
        let handle = id.parse::<u64>().ok()?;
        let mut target = unsafe { read_target(handle as H) }?;
        let mut all = vec![target.clone()];
        mark_fullscreen(&mut all);
        target = all.swap_remove(0);
        Some(target)
    }

    pub fn observe_window(id: &str) -> super::R<super::WindowObserver> {
        let handle: u64 = id.parse().map_err(|_| format!("Unknown window '{id}'"))?;
        let state = unsafe { read_target(handle as H) }
            .ok_or_else(|| format!("Window '{id}' is gone"))?;
        // SAFETY: the callback lives in this module and the hook is out of
        // context, so no target-process code is entered.
        let hook = unsafe {
            SetWinEventHook(
                EVENT_SYSTEM_FOREGROUND,
                EVENT_OBJECT_LOCATIONCHANGE,
                0,
                window_event_proc,
                0,
                0,
                WINEVENT_OUTOFCONTEXT,
            )
        };
        if hook == 0 {
            return Err("The desktop refused a window observer".to_string());
        }
        OBSERVED_WINDOW.store(handle, std::sync::atomic::Ordering::Relaxed);
        OBSERVED_EVENTS.store(0, std::sync::atomic::Ordering::Relaxed);
        // The first read is the baseline; the observer only reports later changes.
        Ok(super::WindowObserver {
            id: id.to_owned(),
            last: state,
            hook,
        })
    }

    /// Release the in-house observer's hook.
    pub(super) fn release_observer(hook: H) {
        // SAFETY: the hook came from SetWinEventHook on this process.
        if unsafe { UnhookWinEvent(hook) } == 0 {
            OBSERVED_WINDOW.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub fn pointer_position() -> Option<(i32, i32)> {
        let mut point = Point { x: 0, y: 0 };
        // SAFETY: GetCursorPos writes two i32 fields into owned stack memory.
        if unsafe { GetCursorPos(&mut point) } != 0 {
            return Some((point.x, point.y));
        }
        None
    }

    /// Combine what the in-house observer reported with a fresh read of the
    /// desktop, so neither path can hide a change the other saw.
    pub fn observer_delta(
        current: Option<&super::GameTarget>,
        last: &super::GameTarget,
    ) -> super::WindowChange {
        use std::sync::atomic::Ordering;
        let events = OBSERVED_EVENTS.swap(0, Ordering::Relaxed);
        let mut change = super::WindowChange {
            geometry: events & CHANGE_GEOMETRY != 0,
            focus: events & CHANGE_FOCUS != 0,
            gone: events & CHANGE_GONE != 0,
            fullscreen: false,
        };
        match current {
            None => change.gone = true,
            Some(current) => {
                change.geometry |= current.bounds != last.bounds;
                change.fullscreen = current.fullscreen != last.fullscreen;
                change.focus |= current.focused != last.focused;
            }
        }
        change
    }
}
#[cfg(target_os = "linux")]
mod platform {
    #![allow(non_snake_case)]
    use super::{CaptureRect, MonitorInfo, SdiDevice, WindowInfo};
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type P = *mut c_void;

    /// The XImage layout up to the pixel-metadata fields the engine reads.
    #[repr(C)]
    #[derive(Default)]
    struct XImage {
        width: i32,
        height: i32,
        xoffset: i32,
        format: i32,
        data: *mut std::ffi::c_char,
        byte_order: i32,
        bitmap_unit: i32,
        bitmap_bit_order: i32,
        bitmap_pad: i32,
        depth: i32,
        bytes_per_line: i32,
        bits_per_pixel: i32,
        red_mask: u64,
        green_mask: u64,
        blue_mask: u64,
    }

    /// The XRandr monitor record: one output's geometry in root window
    /// coordinates. The coordinates are physical pixels and may be negative
    /// for a monitor that sits left of or above the primary one.
    #[repr(C)]
    struct XRRMonitorInfo {
        name: u64,
        primary: i32,
        automatic: i32,
        noutput: i32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        mwidth: i32,
        mheight: i32,
        outputs: *mut c_void,
    }

    /// The X window attributes record; only the fields up to `map_state` and
    /// the trailing pointers matter, and the whole record is declared so the
    /// library writes into a buffer of exactly its own size. The declaration
    /// must match Xlib.h field for field — the record begins with the window
    /// origin, not an identifier, and a single missing field shifts every
    /// value that follows.
    #[repr(C)]
    #[derive(Default)]
    struct XWindowAttributes {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        border_width: i32,
        depth: i32,
        visual: *mut c_void,
        root: u64,
        class: i32,
        bit_gravity: i32,
        win_gravity: i32,
        backing_store: i32,
        backing_planes: u64,
        backing_pixel: u64,
        save_under: i32,
        colormap: u64,
        map_installed: i32,
        map_state: i32,
        all_event_masks: i64,
        your_event_mask: i64,
        do_not_propagate_mask: i64,
        override_redirect: i32,
        screen: *mut c_void,
    }

    /// The XEvent union. Every member fits inside twenty-four machine words,
    /// which is the size Xlib itself writes for the largest event.
    #[repr(C)]
    struct XEventBuf {
        words: [u64; 24],
    }

    /// The XRandr library entry points the enumeration needs.
    struct XRandrLib {
        get_monitors: unsafe extern "C" fn(P, u64, i32, *mut i32) -> *mut XRRMonitorInfo,
        free_monitors: unsafe extern "C" fn(*mut XRRMonitorInfo),
    }

    struct XLib {
        open_display: unsafe extern "C" fn(P) -> P,
        close_display: unsafe extern "C" fn(P) -> i32,
        default_screen: unsafe extern "C" fn(P) -> i32,
        display_width: unsafe extern "C" fn(P, i32) -> i32,
        display_height: unsafe extern "C" fn(P, i32) -> i32,
        root_window: unsafe extern "C" fn(P, i32) -> usize,
        get_image: unsafe extern "C" fn(P, usize, i32, i32, u32, u32, u64, i32) -> *mut XImage,
        destroy_image: unsafe extern "C" fn(*mut XImage) -> i32,
        set_error_handler: unsafe extern "C" fn(Option<unsafe extern "C" fn(P, P) -> i32>) -> P,
        get_default: unsafe extern "C" fn(P, *const std::ffi::c_char, *const std::ffi::c_char) -> *const std::ffi::c_char,
        get_atom_name: unsafe extern "C" fn(P, u64) -> *const std::ffi::c_char,
        intern_atom: unsafe extern "C" fn(P, *const std::ffi::c_char, i32) -> u64,
        get_window_property: unsafe extern "C" fn(
            P,
            u64,
            u64,
            i64,
            i64,
            i32,
            u64,
            *mut u64,
            *mut i32,
            *mut u64,
            *mut u64,
            *mut *mut u8,
        ) -> i32,
        get_input_focus: unsafe extern "C" fn(P, *mut usize, *mut i32) -> i32,
        free: unsafe extern "C" fn(*mut c_void),
        translate_coordinates: unsafe extern "C" fn(P, u64, u64, i32, i32, *mut i32, *mut i32, *mut u64) -> i32,
        get_window_attributes: unsafe extern "C" fn(P, u64, *mut XWindowAttributes) -> i32,
        query_tree: unsafe extern "C" fn(P, u64, *mut u64, *mut u64, *mut *mut u64, *mut u32) -> i32,
        // The in-house window observer needs these; a server or a build of
        // libX11 without them simply degrades to polling the window state.
        select_input: Option<unsafe extern "C" fn(P, u64, u64) -> i32>,
        check_window_event: Option<unsafe extern "C" fn(P, u64, u64, *mut XEventBuf) -> i32>,
        flush: Option<unsafe extern "C" fn(P) -> i32>,
        query_pointer: Option<
            unsafe extern "C" fn(P, u64, *mut u64, *mut u64, *mut i32, *mut i32, *mut i32, *mut i32, *mut u64) -> i32,
        >,
    }

    extern "C" fn ignore_x_error(_display: P, _event: P) -> i32 {
        0
    }

    fn symbol<T>(handle: P, name: &str) -> Option<T> {
        // CString::new appends the terminator itself; an explicit NUL in the
        // input would make every lookup fail.
        let cname = std::ffi::CString::new(name).ok()?;
        // SAFETY: handle is a live dlopen result and cname is NUL-terminated;
        // dlsym returns either null or a procedure pointer of the expected shape.
        let proc = unsafe { crate::platform_linux::symbol(handle, cname.as_ptr() as *const u8) };
        if proc.is_null() {
            None
        } else {
            // SAFETY: proc is a procedure pointer of exactly the shape T names;
            // both are thin pointers of identical size.
            Some(unsafe { std::mem::transmute_copy::<P, T>(&proc) })
        }
    }

    /// Resolve libX11 once; `None` when the library or any needed symbol is
    /// missing, which keeps headless and minimal systems working.
    fn xlib() -> Option<&'static XLib> {
        static LIB: OnceLock<Option<XLib>> = OnceLock::new();
        LIB.get_or_init(|| {
            // SAFETY: the library name is a NUL-terminated C string; RTLD_NOW is
            // a valid dlopen flag and a null result is handled by the caller.
            let handle = unsafe { crate::platform_linux::library("libX11.so.6") };
            if handle.is_null() {
                return None;
            }
            Some(XLib {
                open_display: symbol(handle, "XOpenDisplay")?,
                close_display: symbol(handle, "XCloseDisplay")?,
                default_screen: symbol(handle, "XDefaultScreen")?,
                display_width: symbol(handle, "XDisplayWidth")?,
                display_height: symbol(handle, "XDisplayHeight")?,
                root_window: symbol(handle, "XRootWindow")?,
                get_image: symbol(handle, "XGetImage")?,
                destroy_image: symbol(handle, "XDestroyImage")?,
                set_error_handler: symbol(handle, "XSetErrorHandler")?,
                get_default: symbol(handle, "XGetDefault")?,
                get_atom_name: symbol(handle, "XGetAtomName")?,
                intern_atom: symbol(handle, "XInternAtom")?,
                get_window_property: symbol(handle, "XGetWindowProperty")?,
                get_input_focus: symbol(handle, "XGetInputFocus")?,
                free: symbol(handle, "XFree")?,
                translate_coordinates: symbol(handle, "XTranslateCoordinates")?,
                get_window_attributes: symbol(handle, "XGetWindowAttributes")?,
                query_tree: symbol(handle, "XQueryTree")?,
                select_input: symbol(handle, "XSelectInput"),
                check_window_event: symbol(handle, "XCheckWindowEvent"),
                flush: symbol(handle, "XFlush"),
                query_pointer: symbol(handle, "XQueryPointer"),
            })
        })
        .as_ref()
    }

    unsafe fn x11_cardinal_prop(x: &XLib, display: P, win: u64, atom: u64) -> Option<usize> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let mut actual_type = 0u64;
        let mut actual_format = 0i32;
        let mut nitems = 0u64;
        let mut bytes_after = 0u64;
        let mut prop: *mut u8 = std::ptr::null_mut();
        // SAFETY: display is open, out pointers are stack locals, and prop is freed via XFree.
        let rc = unsafe {
            (x.get_window_property)(
                display,
                win,
                atom,
                0,
                1,
                0,
                0,
                &mut actual_type,
                &mut actual_format,
                &mut nitems,
                &mut bytes_after,
                &mut prop,
            )
        };
        if rc != 0 || prop.is_null() {
            if !prop.is_null() {
                // SAFETY: prop was allocated by XGetWindowProperty.
                unsafe { (x.free)(prop as *mut c_void) };
            }
            return None;
        }
        let val = if actual_format == 32 && nitems >= 1 {
            // SAFETY: Xlib format 32 stores `unsigned long` (`usize`) elements.
            Some(unsafe { *(prop as *const usize) })
        } else {
            None
        };
        // SAFETY: prop was allocated by XGetWindowProperty.
        unsafe { (x.free)(prop as *mut c_void) };
        val
    }

    unsafe fn x11_text_prop(x: &XLib, display: P, win: u64, atom: u64) -> Option<String> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let mut actual_type = 0u64;
        let mut actual_format = 0i32;
        let mut nitems = 0u64;
        let mut bytes_after = 0u64;
        let mut prop: *mut u8 = std::ptr::null_mut();
        // SAFETY: display is open, out pointers are stack locals, and prop is freed via XFree.
        let rc = unsafe {
            (x.get_window_property)(
                display,
                win,
                atom,
                0,
                1024,
                0,
                0,
                &mut actual_type,
                &mut actual_format,
                &mut nitems,
                &mut bytes_after,
                &mut prop,
            )
        };
        if rc != 0 || prop.is_null() {
            if !prop.is_null() {
                // SAFETY: prop was allocated by XGetWindowProperty.
                unsafe { (x.free)(prop as *mut c_void) };
            }
            return None;
        }
        let text = if actual_format == 8 && nitems > 0 {
            // SAFETY: format 8 means prop points to nitems single bytes.
            let slice = unsafe { std::slice::from_raw_parts(prop, nitems as usize) };
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            let s = String::from_utf8_lossy(&slice[..end]).trim().to_owned();
            (!s.is_empty()).then_some(s)
        } else {
            None
        };
        // SAFETY: prop was allocated by XGetWindowProperty.
        unsafe { (x.free)(prop as *mut c_void) };
        text
    }

    /// Read the real X11 foreground window title (`_NET_WM_NAME` / `WM_NAME`)
    /// and owning process name (`_NET_WM_PID` -> `/proc/<pid>/comm`).
    pub fn active_window_info() -> Option<(String, String)> {
        let x = xlib()?;
        // SAFETY: XOpenDisplay connects to $DISPLAY (null when headless), installs
        // the non-fatal error handler, reads EWMH/ICCCM properties, and closes display.
        unsafe {
            let display = (x.open_display)(std::ptr::null_mut());
            if display.is_null() {
                return None;
            }
            (x.set_error_handler)(Some(ignore_x_error));
            let screen = (x.default_screen)(display);
            let root = (x.root_window)(display, screen) as u64;
            let atom_active = (x.intern_atom)(display, c"_NET_ACTIVE_WINDOW".as_ptr(), 1);
            let mut active = x11_cardinal_prop(x, display, root, atom_active).unwrap_or(0) as u64;
            if active <= 1 {
                let mut focus_win = 0usize;
                let mut revert = 0i32;
                (x.get_input_focus)(display, &mut focus_win, &mut revert);
                if focus_win > 1 {
                    active = focus_win as u64;
                }
            }
            if active <= 1 {
                (x.close_display)(display);
                return None;
            }
            let atom_net_name = (x.intern_atom)(display, c"_NET_WM_NAME".as_ptr(), 1);
            let atom_wm_name = (x.intern_atom)(display, c"WM_NAME".as_ptr(), 0);
            let title = x11_text_prop(x, display, active, atom_net_name)
                .or_else(|| x11_text_prop(x, display, active, atom_wm_name))
                .unwrap_or_default();
            let atom_pid = (x.intern_atom)(display, c"_NET_WM_PID".as_ptr(), 1);
            let process = x11_cardinal_prop(x, display, active, atom_pid)
                .filter(|&pid| pid > 0)
                .and_then(|pid| std::fs::read_to_string(format!("/proc/{pid}/comm")).ok())
                .map(|s| s.trim().to_owned())
                .unwrap_or_default();
            (x.close_display)(display);
            if title.is_empty() && process.is_empty() {
                None
            } else {
                Some((title, process))
            }
        }
    }

    fn local_display_socket_exists() -> bool {
        let Ok(disp) = std::env::var("DISPLAY") else {
            return false;
        };
        let trimmed = disp.trim();
        let Some(rest) = trimmed.strip_prefix(':') else {
            return false;
        };
        let num = rest.split('.').next().unwrap_or("");
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        std::path::Path::new(&format!("/tmp/.X11-unix/X{num}")).exists()
            || std::path::Path::new(&format!("/tmp/.X{num}-lock")).exists()
    }

    /// Open `$DISPLAY`, retrying briefly when a local X server (such as Xvfb
    /// without `-noreset`) is mid-generation-reset after a prior client closed.
    unsafe fn open_display_resilient(x: &XLib) -> P {
        crate::platform_linux::init_threads();
        let first = unsafe { (x.open_display)(std::ptr::null_mut()) };
        if !first.is_null() {
            return first;
        }
        if !local_display_socket_exists() {
            return std::ptr::null_mut();
        }
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_millis(15));
            let retry = unsafe { (x.open_display)(std::ptr::null_mut()) };
            if !retry.is_null() {
                return retry;
            }
            if !local_display_socket_exists() {
                break;
            }
        }
        std::ptr::null_mut()
    }

    /// Query the live root window origin and pixel dimensions, plus the virtual
    /// coordinates covered by the root framebuffer across output-backed monitors.
    unsafe fn query_root_framebuffer_bounds(display: P, x: &XLib, root: usize) -> CaptureRect {
        let screen = unsafe { (x.default_screen)(display) };
        let mut root_attr = XWindowAttributes::default();
        let (rx, ry, rw, rh) = if unsafe {
            (x.get_window_attributes)(display, root as u64, &mut root_attr)
        } != 0
            && root_attr.width > 0
            && root_attr.height > 0
        {
            (
                root_attr.x,
                root_attr.y,
                root_attr.width as u32,
                root_attr.height as u32,
            )
        } else {
            (
                0,
                0,
                unsafe { (x.display_width)(display, screen) }.max(2) as u32,
                unsafe { (x.display_height)(display, screen) }.max(2) as u32,
            )
        };
        let mut backed = Vec::new();
        if let Some(rr) = xrandr() {
            let mut count = 0i32;
            let monitors = unsafe { (rr.get_monitors)(display, root as u64, 1, &mut count) };
            if !monitors.is_null() && count > 0 {
                let records = unsafe { std::slice::from_raw_parts(monitors, count as usize) };
                for rec in records {
                    if rec.noutput > 0 && rec.width > 0 && rec.height > 0 {
                        backed.push(CaptureRect::new(
                            rec.x,
                            rec.y,
                            rec.width as u32,
                            rec.height as u32,
                        ));
                    }
                }
            }
            if !monitors.is_null() {
                unsafe { (rr.free_monitors)(monitors) };
            }
        }
        super::x11_root_framebuffer_bounds(&backed, (rx, ry), rw, rh)
    }

    /// Persistent X11 screen capture session that holds one `Display*` open
    /// across frames so single-client X servers (like Xvfb) do not reset on
    /// every captured frame.
    pub struct X11CaptureSession {
        x: &'static XLib,
        display: P,
        root: usize,
        bounds: CaptureRect,
    }

    // SAFETY: Each `X11CaptureSession` exclusively owns its `Display*` and is
    // only accessed through `&mut self`, never shared concurrently across threads.
    unsafe impl Send for X11CaptureSession {}

    impl X11CaptureSession {
        pub fn open() -> super::R<Self> {
            let x = xlib().ok_or_else(|| "X11 library not available".to_string())?;
            // SAFETY: open_display_resilient connects to $DISPLAY and null-checks the handle.
            unsafe {
                let display = open_display_resilient(x);
                if display.is_null() {
                    return Err(
                        "No X11 display is available for screen capture on Linux (set DISPLAY or run under Xvfb)"
                            .to_string(),
                    );
                }
                (x.set_error_handler)(Some(ignore_x_error));
                let screen = (x.default_screen)(display);
                let root = (x.root_window)(display, screen);
                let bounds = query_root_framebuffer_bounds(display, x, root);
                Ok(Self {
                    x,
                    display,
                    root,
                    bounds,
                })
            }
        }

        pub fn bounds(&self) -> CaptureRect {
            self.bounds
        }

        pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
            // SAFETY: self.display and self.root are live and exclusively owned by `&mut self`.
            unsafe { capture_region_on_display(self.x, self.display, self.root, rect) }
        }
    }

    impl Drop for X11CaptureSession {
        fn drop(&mut self) {
            if !self.display.is_null() {
                // SAFETY: self.display was opened by XOpenDisplay and is closed once here.
                unsafe { (self.x.close_display)(self.display) };
                self.display = std::ptr::null_mut();
            }
        }
    }

    /// Resolve libXrandr once. A server or library without it simply reports
    /// no per-output topology, and the screen path answers instead.
    fn xrandr() -> Option<&'static XRandrLib> {
        static LIB: OnceLock<Option<XRandrLib>> = OnceLock::new();
        LIB.get_or_init(|| {
            // SAFETY: the library name is a NUL-terminated C string; RTLD_NOW is
            // a valid dlopen flag and a null result is handled by the caller.
            let handle = unsafe { crate::platform_linux::library("libXrandr.so.2") };
            if handle.is_null() {
                return None;
            }
            Some(XRandrLib {
                get_monitors: symbol(handle, "XRRGetMonitors")?,
                free_monitors: symbol(handle, "XRRFreeMonitors")?,
            })
        })
        .as_ref()
    }

    /// The scale X11 geometry carries. X11 coordinates are device pixels and
    /// the server does not scale them, so a capture of a reported rectangle is
    /// the rectangle itself at any `Xft.dpi`; the density is reported beside
    /// the scale, never folded into it.
    const X11_SCALE_PERCENT: u32 = 100;

    /// The desktop's nominal density from the `Xft.dpi` resource, in thousandths
    /// of a dot per inch; 96000 when the resource is absent or unreadable. X11
    /// geometry is device pixels, so this reports the density, never a scale
    /// the geometry would be multiplied by.
    fn desktop_dpi_x1000(display: P, x: &XLib) -> u32 {
        // SAFETY: display is a live X11 connection; reading RESOURCE_MANAGER on
        // the root window observes live xrdb updates directly without relying on
        // XGetDefault's connection-lifetime cache.
        unsafe {
            let screen = (x.default_screen)(display);
            let root = (x.root_window)(display, screen) as u64;
            let atom = (x.intern_atom)(display, c"RESOURCE_MANAGER".as_ptr(), 1);
            if atom != 0 && root > 1 {
                let mut actual_type = 0u64;
                let mut actual_format = 0i32;
                let mut nitems = 0u64;
                let mut bytes_after = 0u64;
                let mut prop: *mut u8 = std::ptr::null_mut();
                let rc = (x.get_window_property)(
                    display,
                    root,
                    atom,
                    0,
                    16384,
                    0,
                    0,
                    &mut actual_type,
                    &mut actual_format,
                    &mut nitems,
                    &mut bytes_after,
                    &mut prop,
                );
                if rc == 0 && !prop.is_null() {
                    let parsed = if actual_format == 8 && nitems > 0 {
                        let slice = std::slice::from_raw_parts(prop, nitems as usize);
                        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                        let text = String::from_utf8_lossy(&slice[..end]);
                        super::parse_xft_dpi_from_resources(&text)
                    } else {
                        None
                    };
                    (x.free)(prop as P);
                    if let Some(dpi_x1000) = parsed {
                        return dpi_x1000;
                    }
                } else if !prop.is_null() {
                    (x.free)(prop as P);
                }
            }
        }
        let program = std::ffi::CString::new("Xft").expect("the program name has no NUL");
        let setting = std::ffi::CString::new("dpi").expect("the setting name has no NUL");
        // SAFETY: display is a live connection and both names are NUL-terminated;
        // XGetDefault returns a pointer into a static buffer the caller copies.
        let text = unsafe { (x.get_default)(display, program.as_ptr(), setting.as_ptr()) };
        if text.is_null() {
            return 96_000;
        }
        // SAFETY: text points at a NUL-terminated C string.
        let raw = unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy();
        let trimmed = raw.trim();
        let numeric: String = trimmed
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let parsed = numeric
            .parse::<f64>()
            .ok()
            .filter(|dpi| dpi.is_finite() && *dpi > 0.0);
        match parsed {
            Some(dpi) => (dpi * 1000.0).round() as u32,
            None => 96_000,
        }
    }

    static X11_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Read the active X11 desktop density (`Xft.dpi` in milli-DPI), or `None`
    /// when no X11 display is reachable.
    pub fn current_desktop_dpi_x1000() -> Option<u32> {
        let _guard = X11_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let x = xlib()?;
        // SAFETY: open_display_resilient connects to $DISPLAY and closes it once read.
        unsafe {
            let display = open_display_resilient(x);
            if display.is_null() {
                return None;
            }
            (x.set_error_handler)(Some(ignore_x_error));
            let dpi = desktop_dpi_x1000(display, x);
            (x.close_display)(display);
            Some(dpi)
        }
    }

    /// Enumerate displays through X11. XRandr reports every connected output
    /// with its own geometry in physical pixels - negative coordinates for a
    /// monitor that sits left of or above the primary one - and the desktop's
    /// `Xft.dpi` resource reports the density. A server without XRandr falls
    /// back to its primary screen as one entry.
    pub fn enumerate_monitors() -> Vec<MonitorInfo> {
        let _guard = X11_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(x) = xlib() else {
            return Vec::new();
        };
        // SAFETY: open_display_resilient connects to $DISPLAY; a null display means
        // no X server is reachable and the empty result is honest.
        unsafe {
            let display = open_display_resilient(x);
            if display.is_null() {
                return Vec::new();
            }
            (x.set_error_handler)(Some(ignore_x_error));
            let dpi_x1000 = desktop_dpi_x1000(display, x);
            let found =
                enumerate_monitors_xrandr(display, x, dpi_x1000, X11_SCALE_PERCENT);
            if !found.is_empty() {
                (x.close_display)(display);
                return found;
            }
            let screen = (x.default_screen)(display);
            let width = (x.display_width)(display, screen).max(2) as u32;
            let height = (x.display_height)(display, screen).max(2) as u32;
            (x.close_display)(display);
            vec![MonitorInfo {
                id: format!("monitor:x11-screen-{screen}"),
                index: 0,
                name: format!("X11 display ({width}x{height})"),
                bounds: CaptureRect::new(0, 0, width, height),
                primary: true,
                scale_percent: 100,
                dpi_x1000,
            }]
        }
    }

    /// The XRandr monitor enumeration: every active output as one entry, with
    /// its name read from its atom. An empty result means the server has no
    /// XRandr or no active output, and the caller falls back to the screen.
    unsafe fn enumerate_monitors_xrandr(
        display: P,
        x: &XLib,
        dpi_x1000: u32,
        scale_percent: u32,
    ) -> Vec<MonitorInfo> {
        let Some(rr) = xrandr() else {
            return Vec::new();
        };
        let screen = (x.default_screen)(display);
        let root_usize = (x.root_window)(display, screen);
        let root = root_usize as u64;
        let mut root_attr = XWindowAttributes::default();
        let (rx, ry, rw, rh) =
            if (x.get_window_attributes)(display, root, &mut root_attr) != 0
                && root_attr.width > 0
                && root_attr.height > 0
            {
                (
                    root_attr.x,
                    root_attr.y,
                    root_attr.width as u32,
                    root_attr.height as u32,
                )
            } else {
                (
                    0,
                    0,
                    (x.display_width)(display, screen).max(2) as u32,
                    (x.display_height)(display, screen).max(2) as u32,
                )
            };
        let mut count = 0i32;
        // SAFETY: display and root are live; the call writes the monitor count
        // into count and returns an array of `count` records or null.
        let monitors = (rr.get_monitors)(display, root, 1, &mut count);
        if monitors.is_null() || count <= 0 {
            if !monitors.is_null() {
                (rr.free_monitors)(monitors);
            }
            return Vec::new();
        }
        // SAFETY: monitors points at `count` initialized XRRMonitorInfo records.
        let records = std::slice::from_raw_parts(monitors, count as usize);
        let backed_rects: Vec<CaptureRect> = records
            .iter()
            .filter(|r| r.noutput > 0 && r.width > 0 && r.height > 0)
            .map(|r| CaptureRect::new(r.x, r.y, r.width as u32, r.height as u32))
            .collect();
        let root_bounds = super::x11_root_framebuffer_bounds(&backed_rects, (rx, ry), rw, rh);

        struct RawEntry {
            tier: u8,
            raw_name: String,
            bounds: CaptureRect,
            primary: bool,
        }
        let mut entries = Vec::with_capacity(count as usize);
        for record in records {
            let width = record.width.max(2) as u32;
            let height = record.height.max(2) as u32;
            let raw_name = if record.name != 0 {
                // SAFETY: the atom belongs to this display; XGetAtomName returns
                // a pointer into display-owned storage the caller copies and frees.
                let text = (x.get_atom_name)(display, record.name);
                if text.is_null() {
                    String::new()
                } else {
                    let mut end = 0usize;
                    while *text.add(end) != 0 {
                        end += 1;
                    }
                    let s = String::from_utf8_lossy(std::slice::from_raw_parts(
                        text as *const u8,
                        end,
                    ))
                    .into_owned();
                    (x.free)(text as *mut c_void);
                    s
                }
            } else {
                String::new()
            };
            let bounds = CaptureRect::new(record.x, record.y, width, height);
            let on_root = bounds.intersection(&root_bounds).is_some();
            let has_output = record.noutput > 0;
            let primary = record.primary != 0;
            // Order output-backed and framebuffer-backed monitors ahead of unbacked
            // `xrandr --setmonitor ... none` virtual monitors outside the root
            // framebuffer, with the primary backed monitor at index 0.
            let tier = if primary && (has_output || on_root) {
                0
            } else if has_output && on_root {
                1
            } else if on_root {
                2
            } else if has_output {
                3
            } else {
                4
            };
            entries.push(RawEntry {
                tier,
                raw_name,
                bounds,
                primary,
            });
        }
        (rr.free_monitors)(monitors);

        entries.sort_by_key(|e| e.tier);
        let mut found = Vec::with_capacity(entries.len());
        let mut used_ids: Vec<String> = Vec::with_capacity(entries.len());
        for entry in entries {
            let idx = found.len();
            let id = super::stable_monitor_id(
                &entry.raw_name,
                &format!("x11-output-{idx}"),
                &used_ids,
            );
            used_ids.push(id.clone());
            found.push(MonitorInfo {
                id,
                index: idx,
                name: if entry.raw_name.is_empty() {
                    format!("X11 output ({}x{})", entry.bounds.width, entry.bounds.height)
                } else {
                    entry.raw_name
                },
                bounds: entry.bounds,
                primary: entry.primary,
                scale_percent,
                dpi_x1000,
            });
        }
        found
    }

    /// Enumerate the managed top-level windows through the `_NET_CLIENT_LIST`
    /// property, each with its title, process, geometry and owning display.
    /// A window server without the property reports no windows, which keeps
    /// headless runs honest instead of empty.
    pub fn enumerate_windows() -> Vec<WindowInfo> {
        let Some(x) = xlib() else {
            return Vec::new();
        };
        // SAFETY: XOpenDisplay(null) connects to $DISPLAY; a null display means
        // no X server is reachable and the empty result is honest.
        unsafe {
            let display = open_display_resilient(x);
            if display.is_null() {
                return Vec::new();
            }
            (x.set_error_handler)(Some(ignore_x_error));
            let screen = (x.default_screen)(display);
            let root = (x.root_window)(display, screen) as u64;
            let monitors = enumerate_monitors_open(display, x);
            let clients_atom = atom(display, x, "_NET_CLIENT_LIST");
            let clients = read_property(display, x, root, clients_atom, 33);
            let mut found = Vec::new();
            if let Some((clients_type, clients_format, clients_items)) = clients {
                // The client list is a WINDOW-typed property of 32-bit window
                // identifiers; anything else is not a client list this engine
                // can read. Xlib stores each 32-bit item as a long, so every
                // client occupies an eight-byte slot carrying the identifier
                // in its low four bytes.
                if clients_type == 33 && clients_format == 32 && !clients_items.is_empty() {
                    let count = clients_items.len() / 8;
                    for index in 0..count {
                        let window = u64::from(u32::from_le_bytes(
                            clients_items[index * 8..index * 8 + 4]
                                .try_into()
                                .expect("four client bytes"),
                        ));
                        if let Some(window_info) =
                            read_window(display, x, root, window, &monitors)
                        {
                            found.push(window_info);
                        }
                    }
                }
            }
            (x.close_display)(display);
            found
        }
    }

    /// Enumerate the monitors on an already open display, without opening or
    /// closing a second connection.
    unsafe fn enumerate_monitors_open(display: P, x: &XLib) -> Vec<MonitorInfo> {
        let dpi_x1000 = desktop_dpi_x1000(display, x);
        let found = enumerate_monitors_xrandr(display, x, dpi_x1000, X11_SCALE_PERCENT);
        if !found.is_empty() {
            return found;
        }
        let screen = (x.default_screen)(display);
        let width = (x.display_width)(display, screen).max(2) as u32;
        let height = (x.display_height)(display, screen).max(2) as u32;
        vec![MonitorInfo {
            id: format!("monitor:x11-screen-{screen}"),
            index: 0,
            name: format!("X11 display ({width}x{height})"),
            bounds: CaptureRect::new(0, 0, width, height),
            primary: true,
            scale_percent: 100,
            dpi_x1000,
        }]
    }

    /// Intern one atom name; `None` when the server refuses the name.
    unsafe fn atom(display: P, x: &XLib, name: &str) -> u64 {
        let cname = match std::ffi::CString::new(name) {
            Ok(cname) => cname,
            Err(_) => return 0,
        };
        // SAFETY: display is live and cname is NUL-terminated; XInternAtom
        // returns the atom identifier or zero.
        (x.intern_atom)(display, cname.as_ptr(), 0)
    }

    /// Read one window property as its raw bytes. The result carries the
    /// property's atom type, its 32-bit format and the item bytes; a property
    /// the window does not carry reads as `None`.
    unsafe fn read_property(
        display: P,
        x: &XLib,
        window: u64,
        property: u64,
        any_type: u64,
    ) -> Option<(u64, i32, Vec<u8>)> {
        let mut actual_type = 0u64;
        let mut actual_format = 0i32;
        let mut nitems = 0u64;
        let mut bytes_after = 0u64;
        let mut data: *mut u8 = std::ptr::null_mut();
        // SAFETY: display and window are live, the atom belongs to this
        // display, and the call writes the property out through the pointers.
        let status = (x.get_window_property)(
            display,
            window,
            property,
            0,
            i64::MAX,
            0,
            any_type,
            &mut actual_type,
            &mut actual_format,
            &mut nitems,
            &mut bytes_after,
            &mut data,
        );
        // Xlib's Status convention is inverted from the common one: Success
        // is 0, and any non-zero value is a failure. A property the window
        // does not carry arrives as Success with a null data pointer.
        if status != 0 || data.is_null() {
            return None;
        }
        // Xlib widens every returned item to the C type that matches its
        // format: chars for 8-bit, shorts for 16-bit and longs for 32-bit,
        // so a format-32 property occupies one long per item in the buffer,
        // not four bytes.
        let item_bytes = match actual_format {
            8 => 1,
            16 => 2,
            32 => std::mem::size_of::<std::os::raw::c_long>(),
            _ => 1,
        };
        let length = nitems as usize * item_bytes;
        // SAFETY: data points at `nitems` items of `actual_format` bits.
        let bytes = std::slice::from_raw_parts(data, length).to_vec();
        (x.free)(data as *mut c_void);
        Some((actual_type, actual_format, bytes))
    }

    /// Read one managed window: its title, process, geometry and owning
    /// display. A window that is gone, unmapped or unreadable reads as `None`.
    unsafe fn read_window(
        display: P,
        x: &XLib,
        root: u64,
        window: u64,
        monitors: &[MonitorInfo],
    ) -> Option<WindowInfo> {
        let mut attributes = XWindowAttributes::default();
        // SAFETY: window is a client identifier the window manager reported;
        // the call writes the attributes record into owned stack memory.
        // Unlike XGetWindowProperty, this call returns nonzero on success.
        if (x.get_window_attributes)(display, window, &mut attributes) == 0 {
            return None;
        }
        // IsViewable is the only map state a capture can see.
        if attributes.map_state != 2 {
            return None;
        }
        let title_atom = atom(display, x, "_NET_WM_NAME");
        let utf8_atom = atom(display, x, "UTF8_STRING");
        let named = read_property(display, x, window, title_atom, utf8_atom)
            .and_then(|(_, _, bytes)| String::from_utf8(bytes).ok())
            .filter(|title| !title.is_empty());
        // Windows that never set the EWMH name carry the legacy WM_NAME
        // STRING property instead; that is the fallback every X tool uses.
        let title = named.or_else(|| {
            let wm_name_atom = atom(display, x, "WM_NAME");
            read_property(display, x, window, wm_name_atom, 31)
                .and_then(|(_, _, bytes)| String::from_utf8(bytes).ok())
                .filter(|title| !title.is_empty())
        });
        let title = title.unwrap_or_else(|| format!("Window {window}"));
        let pid_atom = atom(display, x, "_NET_WM_PID");
        let cardinal_atom = 6u64;
        let pid = read_property(display, x, window, pid_atom, cardinal_atom)
            .and_then(|(_, _, bytes)| {
                bytes
                    .get(..4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
            .unwrap_or(0);
        // The window's position relative to the root window.
        let mut origin_x = 0i32;
        let mut origin_y = 0i32;
        let mut child = 0u64;
        // SAFETY: window and root are live; the call writes the translated
        // origin and the child it crossed.
        if (x.translate_coordinates)(display, window, root, 0, 0, &mut origin_x, &mut origin_y, &mut child) == 0 {
            return None;
        }
        let raw_bounds = CaptureRect::new(
            origin_x,
            origin_y,
            attributes.width.max(0) as u32,
            attributes.height.max(0) as u32,
        );
        let screen = (x.default_screen)(display);
        let fallback_rect = CaptureRect::new(
            0,
            0,
            (x.display_width)(display, screen).max(0) as u32,
            (x.display_height)(display, screen).max(0) as u32,
        );
        let desktop_rect = super::virtual_desktop_bounds(monitors, fallback_rect);
        let bounds = raw_bounds.intersection(&desktop_rect)?.even();
        if bounds.width < 32 || bounds.height < 32 {
            return None;
        }
        Some(WindowInfo {
            id: window,
            title,
            pid,
            bounds,
            visible: true,
            monitor_index: super::owning_monitor(monitors, &bounds),
        })
    }

    /// Grab one virtual-desktop region on an already-open X11 connection as
    /// top-down opaque BGRA, mapping negative-origin output-backed multi-monitor
    /// desktops onto the root framebuffer (and compositing mapped client windows
    /// on rootless Xwayland) while refusing unbacked off-framebuffer virtual
    /// monitors honestly.
    unsafe fn capture_region_on_display(
        x: &XLib,
        display: P,
        root: usize,
        rect: CaptureRect,
    ) -> super::R<(usize, usize, Vec<u8>)> {
        let root_bounds = unsafe { query_root_framebuffer_bounds(display, x, root) };
        if let Some((clamped, draw_x, draw_y)) =
            super::x11_root_capture_rect_in_bounds(rect, root_bounds)
        {
            let width = clamped.width as usize;
            let height = clamped.height as usize;
            let mut out = vec![0u8; width * height * 4];
            let image = unsafe {
                (x.get_image)(
                    display,
                    root,
                    draw_x,
                    draw_y,
                    clamped.width,
                    clamped.height,
                    !0u64,
                    2, // ZPixmap
                )
            };
            if image.is_null() {
                for px in out.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
                let blitted = unsafe {
                    composite_xwayland_tree(
                        display,
                        x,
                        root as u64,
                        root as u64,
                        clamped,
                        &mut out,
                        0,
                    )
                };
                if blitted == 0 {
                    return Err("XGetImage returned null".to_string());
                }
                return Ok((width, height, out));
            }
            let copyable = unsafe { copy_ximage_into(image, width, height, 0, 0, width, &mut out) };
            unsafe { (x.destroy_image)(image) };
            if !copyable {
                return Err("XGetImage returned an unsupported pixel layout".to_string());
            }
            return Ok((width, height, out));
        }

        // Request lies outside `root_bounds`: check whether the server is rootless
        // Xwayland (where `XGetImage(root)` is null and client windows on negative-origin
        // Wayland outputs carry their own backing pixmaps).
        let probe_w = root_bounds.width.clamp(1, 2);
        let probe_h = root_bounds.height.clamp(1, 2);
        let probe = unsafe { (x.get_image)(display, root, 0, 0, probe_w, probe_h, !0u64, 2) };
        if !probe.is_null() {
            unsafe { (x.destroy_image)(probe) };
        } else {
            let monitors = unsafe { enumerate_monitors_open(display, x) };
            let virtual_bounds = super::virtual_desktop_bounds(&monitors, root_bounds);
            if let Some(clamped) = super::clamp_rect_to_screen(rect, virtual_bounds) {
                let width = clamped.width as usize;
                let height = clamped.height as usize;
                let mut out = vec![0u8; width * height * 4];
                for px in out.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
                let blitted = unsafe {
                    composite_xwayland_tree(
                        display,
                        x,
                        root as u64,
                        root as u64,
                        clamped,
                        &mut out,
                        0,
                    )
                };
                if blitted > 0 {
                    return Ok((width, height, out));
                }
            }
        }
        Err(format!(
            "Capture region ({},{},{}x{}) lies outside root framebuffer ({},{},{}x{})",
            rect.x,
            rect.y,
            rect.width,
            rect.height,
            root_bounds.x,
            root_bounds.y,
            root_bounds.width,
            root_bounds.height
        ))
    }

    /// Grab one root-framebuffer region as top-down opaque BGRA through XGetImage.
    pub fn capture_region_bgra(rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
        let mut session = X11CaptureSession::open()?;
        session.capture_region_bgra(rect)
    }

    /// Copy an `XImage` (32-bpp BGRX or 24-bpp BGR) into `dst` at `(dst_x, dst_y)`
    /// inside a buffer of `dst_stride_px` pixels wide, forcing opaque alpha (`0xFF`).
    unsafe fn copy_ximage_into(
        image: *mut XImage,
        w: usize,
        h: usize,
        dst_x: usize,
        dst_y: usize,
        dst_stride_px: usize,
        dst: &mut [u8],
    ) -> bool {
        if image.is_null() || (*image).data.is_null() {
            return false;
        }
        let stride = (*image).bytes_per_line.max(0) as usize;
        let bpp = (*image).bits_per_pixel;
        if bpp == 32 && stride >= w * 4 {
            for row in 0..h {
                let source =
                    std::slice::from_raw_parts(((*image).data as *const u8).add(row * stride), w * 4);
                let dst_off = ((dst_y + row) * dst_stride_px + dst_x) * 4;
                let dst_row = &mut dst[dst_off..dst_off + w * 4];
                dst_row.copy_from_slice(source);
                for px in dst_row.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
            }
            true
        } else if bpp == 24 && stride >= w * 3 {
            for row in 0..h {
                let source =
                    std::slice::from_raw_parts(((*image).data as *const u8).add(row * stride), w * 3);
                let dst_off = ((dst_y + row) * dst_stride_px + dst_x) * 4;
                let dst_row = &mut dst[dst_off..dst_off + w * 4];
                for (src_px, dst_px) in source.chunks_exact(3).zip(dst_row.chunks_exact_mut(4)) {
                    dst_px[0] = src_px[0];
                    dst_px[1] = src_px[1];
                    dst_px[2] = src_px[2];
                    dst_px[3] = 0xFF;
                }
            }
            true
        } else {
            false
        }
    }

    /// Walk `parent` in bottom-to-top X11 stacking order and composite every
    /// viewable `InputOutput` window (including reparented client windows inside
    /// window-manager decoration frames) intersecting `target` into `out`.
    unsafe fn composite_xwayland_tree(
        display: P,
        x: &XLib,
        root: u64,
        parent: u64,
        target: CaptureRect,
        out: &mut [u8],
        depth: usize,
    ) -> usize {
        if depth > 2 {
            return 0;
        }
        let mut q_root = 0u64;
        let mut q_parent = 0u64;
        let mut children_ptr: *mut u64 = std::ptr::null_mut();
        let mut n_children = 0u32;
        if (x.query_tree)(
            display,
            parent,
            &mut q_root,
            &mut q_parent,
            &mut children_ptr,
            &mut n_children,
        ) == 0
        {
            return 0;
        }
        if children_ptr.is_null() || n_children == 0 {
            if !children_ptr.is_null() {
                (x.free)(children_ptr as *mut c_void);
            }
            return 0;
        }
        let children = std::slice::from_raw_parts(children_ptr, n_children as usize).to_vec();
        (x.free)(children_ptr as *mut c_void);

        let target_w = target.width as usize;
        let mut count = 0usize;
        for win in children {
            let mut attr = XWindowAttributes::default();
            if (x.get_window_attributes)(display, win, &mut attr) == 0 {
                continue;
            }
            // Only mapped viewable InputOutput windows >= 2x2 carry pixels.
            if attr.map_state != 2 || attr.class != 1 || attr.width < 2 || attr.height < 2 {
                continue;
            }
            let mut wx = 0i32;
            let mut wy = 0i32;
            let mut child = 0u64;
            if (x.translate_coordinates)(display, win, root, 0, 0, &mut wx, &mut wy, &mut child)
                != 0
            {
                let win_rect = CaptureRect::new(wx, wy, attr.width as u32, attr.height as u32);
                if let Some(inter) = win_rect.intersection(&target) {
                    if inter.width >= 1 && inter.height >= 1 {
                        let sub_x = inter.x - wx;
                        let sub_y = inter.y - wy;
                        let img = (x.get_image)(
                            display,
                            win as usize,
                            sub_x,
                            sub_y,
                            inter.width,
                            inter.height,
                            !0u64,
                            2,
                        );
                        if !img.is_null() {
                            let dst_x = (inter.x - target.x) as usize;
                            let dst_y = (inter.y - target.y) as usize;
                            if copy_ximage_into(
                                img,
                                inter.width as usize,
                                inter.height as usize,
                                dst_x,
                                dst_y,
                                target_w,
                                out,
                            ) {
                                count += 1;
                            }
                            (x.destroy_image)(img);
                        }
                    }
                }
            }
            count +=
                composite_xwayland_tree(display, x, root, win, target, out, depth + 1);
        }
        count
    }

    /// Linux keep-awake is a no-op here; the caller still gets a true answer so
    /// the engine does not disable the feature on desktops that idle on their own.
    pub fn set_keep_awake(_enable: bool) -> bool {
        true
    }

    /// Probe for Blackmagic `/dev/blackmagic*` and AJA `/dev/aja*` device nodes.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        super::sdi_devices_under(std::path::Path::new("/dev"))
    }

    /// Enumerate V4L2 camera nodes under /dev.
    pub fn list_cameras() -> Vec<super::CameraInfo> {
        super::camera_devices_under(std::path::Path::new("/dev"))
    }

    // The in-house window observer on X11 selects the structure and property
    // events of one target window and reads them back as they arrive.
    const STRUCTURE_NOTIFY_MASK: u64 = 1 << 17;
    const PROPERTY_CHANGE_MASK: u64 = 1 << 21;
    /// A window is treated as fullscreen when it covers its display to within
    /// this many pixels on every side, or when the window manager published
    /// the fullscreen state for it.
    const FULLSCREEN_SLACK: i32 = 8;

    /// Read one client window's identity and live state. `None` when the
    /// identifier is no longer a window the server recognises.
    unsafe fn read_game_target(
        display: P,
        x: &XLib,
        root: u64,
        window: u64,
        monitors: &[MonitorInfo],
        focused_window: u64,
    ) -> Option<super::GameTarget> {
        let mut attributes = XWindowAttributes::default();
        // SAFETY: window is a client identifier; the call writes the attribute
        // record into owned stack memory.
        if unsafe { (x.get_window_attributes)(display, window, &mut attributes) } == 0 {
            return None;
        }
        let title_atom = atom(display, x, "_NET_WM_NAME");
        let utf8_atom = atom(display, x, "UTF8_STRING");
        let named = read_property(display, x, window, title_atom, utf8_atom)
            .and_then(|(_, _, bytes)| String::from_utf8(bytes).ok())
            .filter(|title| !title.is_empty());
        let title = named.or_else(|| {
            let wm_name_atom = atom(display, x, "WM_NAME");
            read_property(display, x, window, wm_name_atom, 31)
                .and_then(|(_, _, bytes)| String::from_utf8(bytes).ok())
                .filter(|title| !title.is_empty())
        });
        let class_atom = atom(display, x, "WM_CLASS");
        let class = read_property(display, x, window, class_atom, 31)
            .map(|(_, _, bytes)| {
                // WM_CLASS carries a NUL-separated instance and class name; the
                // class name is the one a desktop entry or a launcher uses.
                let mut parts = bytes.split(|&byte| byte == 0);
                let instance = parts.next().unwrap_or_default();
                let class = parts
                    .find(|part| !part.is_empty())
                    .unwrap_or(instance);
                String::from_utf8_lossy(class).into_owned()
            })
            .unwrap_or_default();
        let pid_atom = atom(display, x, "_NET_WM_PID");
        let pid = read_property(display, x, window, pid_atom, 6)
            .and_then(|(_, _, bytes)| {
                bytes
                    .get(..4)
                    .map(|byte| u32::from_le_bytes([byte[0], byte[1], byte[2], byte[3]]))
            })
            .filter(|&pid| pid > 0);
        let mut origin_x = 0i32;
        let mut origin_y = 0i32;
        let mut crossed = 0u64;
        // SAFETY: window and root are live; the call writes the translated
        // origin and the child it crossed.
        if unsafe {
            (x.translate_coordinates)(display, window, root, 0, 0, &mut origin_x, &mut origin_y, &mut crossed)
        } == 0
        {
            return None;
        }
        let bounds = CaptureRect::new(
            origin_x,
            origin_y,
            attributes.width.max(0) as u32,
            attributes.height.max(0) as u32,
        );
        if bounds.width < 2 || bounds.height < 2 {
            return None;
        }
        let screen = unsafe { (x.default_screen)(display) };
        let fallback = CaptureRect::new(
            0,
            0,
            unsafe { (x.display_width)(display, screen).max(0) } as u32,
            unsafe { (x.display_height)(display, screen).max(0) } as u32,
        );
        let desktop = super::virtual_desktop_bounds(monitors, fallback);
        let clipped = bounds.intersection(&desktop);
        let fullscreen = covers_display(clipped.as_ref().unwrap_or(&bounds), monitors);
        Some(super::GameTarget {
            id: window.to_string(),
            title: title.unwrap_or_else(|| format!("Window {window}")),
            class,
            pid,
            bounds,
            visible: attributes.map_state == 2,
            fullscreen,
            focused: focused_window != 0 && focused_window == window,
        })
    }

    /// A window covers its display when it reaches every edge of the display
    /// that carries it, within the decoration slack.
    fn covers_display(bounds: &CaptureRect, monitors: &[MonitorInfo]) -> bool {
        let Some(index) = super::owning_monitor(monitors, bounds) else {
            return false;
        };
        let Some(display) = monitors.get(index) else {
            return false;
        };
        bounds.x <= display.bounds.x + FULLSCREEN_SLACK
            && bounds.y <= display.bounds.y + FULLSCREEN_SLACK
            && bounds.x + bounds.width as i32
                >= display.bounds.x + display.bounds.width as i32 - FULLSCREEN_SLACK
            && bounds.y + bounds.height as i32
                >= display.bounds.y + display.bounds.height as i32 - FULLSCREEN_SLACK
    }

    /// Open a connection and read the input focus, which says which window the
    /// desktop considers active.
    unsafe fn open_and_focus() -> Option<(P, &'static XLib, u64, u64)> {
        let x = xlib()?;
        // SAFETY: open_display_resilient connects to $DISPLAY; null means no server.
        let display = unsafe { open_display_resilient(x) };
        if display.is_null() {
            return None;
        }
        // SAFETY: a racing BadWindow must not abort the capture thread.
        unsafe { (x.set_error_handler)(Some(ignore_x_error)) };
        let screen = unsafe { (x.default_screen)(display) };
        let root = unsafe { (x.root_window)(display, screen) as u64 };
        let mut focused = 0usize;
        let mut revert = 0i32;
        // SAFETY: the out pointers are stack locals owned by this call.
        let focused = if unsafe { (x.get_input_focus)(display, &mut focused, &mut revert) } != 0 {
            focused as u64
        } else {
            0
        };
        Some((display, x, root, focused))
    }

    pub fn game_targets() -> Vec<super::GameTarget> {
        let Some((display, x, root, focused)) = (unsafe { open_and_focus() }) else {
            return Vec::new();
        };
        let monitors = unsafe { enumerate_monitors_open(display, x) };
        let clients_atom = unsafe { atom(display, x, "_NET_CLIENT_LIST") };
        let clients = unsafe { read_property(display, x, root, clients_atom, 33) };
        let mut found = Vec::new();
        if let Some((kind, format, items)) = clients {
            let stride = std::mem::size_of::<std::os::raw::c_long>();
            if kind == 33 && format == 32 && stride >= 4 && !items.is_empty() {
                let count = items.len() / stride;
                for index in 0..count {
                    let window = u64::from(u32::from_le_bytes(
                        items[index * stride..index * stride + 4]
                            .try_into()
                            .expect("four client bytes"),
                    ));
                    // SAFETY: the connection, the root and the monitor list all
                    // outlive this loop.
                    if let Some(target) =
                        unsafe { read_game_target(display, x, root, window, &monitors, focused) }
                    {
                        found.push(target);
                    }
                }
            }
        }
        if found.is_empty() {
            // A bare X server (such as Xvfb without an EWMH window manager)
            // carries no `_NET_CLIENT_LIST`, so inspect top-level viewable
            // InputOutput client windows via `XQueryTree`.
            let mut root_ret = 0u64;
            let mut parent_ret = 0u64;
            let mut children: *mut u64 = std::ptr::null_mut();
            let mut nchildren = 0u32;
            let ok = unsafe {
                (x.query_tree)(
                    display,
                    root,
                    &mut root_ret,
                    &mut parent_ret,
                    &mut children,
                    &mut nchildren,
                )
            };
            if ok != 0 && !children.is_null() {
                let slice = unsafe { std::slice::from_raw_parts(children, nchildren as usize) };
                for &window in slice {
                    let mut attrs = XWindowAttributes::default();
                    if unsafe { (x.get_window_attributes)(display, window, &mut attrs) } == 0 {
                        continue;
                    }
                    if attrs.map_state != 2
                        || attrs.class != 1
                        || attrs.override_redirect != 0
                        || attrs.width < 32
                        || attrs.height < 32
                    {
                        continue;
                    }
                    if let Some(target) =
                        unsafe { read_game_target(display, x, root, window, &monitors, focused) }
                    {
                        found.push(target);
                    }
                }
                unsafe { (x.free)(children as *mut c_void) };
            }
        }
        // SAFETY: this connection was opened here and is closed once.
        unsafe { (x.close_display)(display) };
        found
    }

    pub fn game_target(id: &str) -> Option<super::GameTarget> {
        let window: u64 = id.parse().ok()?;
        let (display, x, root, focused) = unsafe { open_and_focus() }?;
        let monitors = unsafe { enumerate_monitors_open(display, x) };
        // SAFETY: the connection and the monitor list outlive this read.
        let target =
            unsafe { read_game_target(display, x, root, window, &monitors, focused) };
        // SAFETY: this connection was opened here and is closed once.
        unsafe { (x.close_display)(display) };
        target
    }

    pub fn observe_window(id: &str) -> super::R<super::WindowObserver> {
        let window: u64 = id.parse().map_err(|_| format!("Unknown window '{id}'"))?;
        let (display, x, root, focused) =
            unsafe { open_and_focus() }.ok_or("No X display is reachable")?;
        let monitors = unsafe { enumerate_monitors_open(display, x) };
        let Some(state) =
            (unsafe { read_game_target(display, x, root, window, &monitors, focused) })
        else {
            unsafe { (x.close_display)(display) };
            return Err(format!("Window '{id}' is gone"));
        };
        let Some(select) = x.select_input else {
            unsafe { (x.close_display)(display) };
            return Err("XSelectInput is unavailable in libX11".to_owned());
        };
        // SAFETY: the window is live and the mask is the event set the
        // observer reads; the connection stays open for its lifetime.
        unsafe { (select)(display, window, STRUCTURE_NOTIFY_MASK | PROPERTY_CHANGE_MASK) };
        if let Some(flush) = x.flush {
            // SAFETY: the connection is live.
            unsafe { (flush)(display) };
        }
        Ok(super::WindowObserver {
            id: id.to_owned(),
            last: state,
            display,
        })
    }

    pub fn release_observer(display: &mut P) {
        let Some(x) = xlib() else { return };
        if (*display).is_null() {
            return;
        }
        // SAFETY: this connection was opened by observe_window and is closed once.
        unsafe { (x.close_display)(*display) };
        *display = std::ptr::null_mut();
    }

    pub fn pointer_position() -> Option<(i32, i32)> {
        let x = xlib()?;
        // SAFETY: XOpenDisplay(null) connects to $DISPLAY; null means no server.
        let display = unsafe { (x.open_display)(std::ptr::null_mut()) };
        if display.is_null() {
            return None;
        }
        // SAFETY: a racing BadWindow must not abort the capture thread.
        unsafe { (x.set_error_handler)(Some(ignore_x_error)) };
        let screen = unsafe { (x.default_screen)(display) };
        let root = unsafe { (x.root_window)(display, screen) as u64 };
        let mut root_return = 0u64;
        let mut child_return = 0u64;
        let mut root_x = 0i32;
        let mut root_y = 0i32;
        let mut win_x = 0i32;
        let mut win_y = 0i32;
        let mut mask = 0u64;
        // SAFETY: every out pointer is a stack local owned by this call. A
        // server without the query extension reports no pointer instead.
        let reported = match x.query_pointer {
            Some(query) => unsafe {
                query(
                    display,
                    root,
                    &mut root_return,
                    &mut child_return,
                    &mut root_x,
                    &mut root_y,
                    &mut win_x,
                    &mut win_y,
                    &mut mask,
                )
            },
            None => 0,
        };
        // SAFETY: this connection was opened here and is closed once.
        unsafe { (x.close_display)(display) };
        (reported != 0).then_some((root_x, root_y))
    }

    /// Report what the in-house observer saw, then diff a fresh read of the
    /// desktop so a change either path missed still surfaces.
    pub fn observer_delta(
        display: &mut *mut c_void,
        id: &str,
        current: Option<&super::GameTarget>,
        last: &super::GameTarget,
    ) -> super::WindowChange {
        let mut change = super::WindowChange::default();
        match current {
            None => change.gone = true,
            Some(current) => {
                change.geometry = current.bounds != last.bounds;
                change.fullscreen = current.fullscreen != last.fullscreen;
                change.focus = current.focused != last.focused;
            }
        }
        // Drain the events the in-house observer selected for. A structure or
        // property event means the desktop moved, restacked or restyled the
        // target, which the geometry diff alone could miss between two reads.
        let Some(x) = xlib() else { return change };
        let Some(check) = x.check_window_event else {
            return change;
        };
        let window: u64 = id.parse().unwrap_or(0);
        if window == 0 || (*display).is_null() {
            return change;
        }
        let mask = STRUCTURE_NOTIFY_MASK | PROPERTY_CHANGE_MASK;
        let mut buffer = XEventBuf { words: [0; 24] };
        let mut reported = false;
        // SAFETY: the connection is live, the window identifier came from a
        // read of this server, and the buffer is the full XEvent union.
        while unsafe { (check)(*display, window, mask, &mut buffer) } != 0 {
            reported = true;
        }
        change.geometry |= reported;
        change
    }
}

/// Read the live desktop density in thousandths of a DPI (`96_000` == 96 DPI),
/// or `None` when no interactive display is reachable.
pub fn desktop_dpi_x1000() -> Option<u32> {
    #[cfg(windows)]
    {
        let monitors = platform::enumerate_monitors();
        if let Some(primary) = monitors.iter().find(|m| m.primary).or_else(|| monitors.first()) {
            if primary.dpi_x1000 > 0 {
                return Some(primary.dpi_x1000);
            }
        }
        let sys = crate::platform_win::dpi_for_system();
        (sys > 0).then(|| sys.saturating_mul(1000))
    }
    #[cfg(target_os = "linux")]
    {
        platform::current_desktop_dpi_x1000()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Enumerate every display with bounds, primary flag and desktop scale.
pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    #[cfg(windows)]
    {
        platform::enumerate_monitors()
    }
    #[cfg(target_os = "linux")]
    {
        platform::enumerate_monitors()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Enumerate visible top-level windows with title, pid and bounds.
pub fn enumerate_windows() -> Vec<WindowInfo> {
    #[cfg(windows)]
    {
        platform::enumerate_windows()
    }
    #[cfg(target_os = "linux")]
    {
        platform::enumerate_windows()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Grab one virtual-screen region as top-down BGRA.
pub fn capture_region_bgra(rect: CaptureRect) -> R<(usize, usize, Vec<u8>)> {
    #[cfg(windows)]
    {
        platform::capture_region_bgra(rect)
    }
    #[cfg(target_os = "linux")]
    {
        platform::capture_region_bgra(rect)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = rect;
        Err("no screen capture path on this platform".to_string())
    }
}

#[cfg(windows)]
pub use platform::open_capture_device;

/// Persistent screen capture session for multi-frame Linux X11 recordings.
#[cfg(target_os = "linux")]
pub use platform::X11CaptureSession;

/// Unified Linux persistent display capture session: prefers native Wayland
/// PipeWire ScreenCast (`xdg-desktop-portal` + `libpipewire-0.3.so.0`) when
/// running under Wayland, and falls back seamlessly to `X11CaptureSession`.
#[cfg(target_os = "linux")]
pub enum LinuxDisplaySession {
    WaylandPipeWire(crate::wayland_pipewire::WaylandPipeWireSession),
    X11(platform::X11CaptureSession),
}

#[cfg(target_os = "linux")]
impl LinuxDisplaySession {
    pub fn open() -> R<Self> {
        if crate::wayland_pipewire::is_wayland_session() {
            if let Ok(pw) = crate::wayland_pipewire::WaylandPipeWireSession::open() {
                return Ok(Self::WaylandPipeWire(pw));
            }
        }
        Ok(Self::X11(platform::X11CaptureSession::open()?))
    }

    pub fn backend_label(&self) -> &'static str {
        match self {
            Self::WaylandPipeWire(_) => "Wayland PipeWire ScreenCast",
            Self::X11(_) => "X11",
        }
    }

    pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> R<(usize, usize, Vec<u8>)> {
        match self {
            Self::WaylandPipeWire(pw) => pw.capture_region_bgra(rect),
            Self::X11(x11) => x11.capture_region_bgra(rect),
        }
    }

    pub fn bounds(&self) -> CaptureRect {
        match self {
            Self::WaylandPipeWire(pw) => pw.bounds(),
            Self::X11(x11) => x11.bounds(),
        }
    }
}

/// Hold the system and display awake for the lifetime of a recording.
pub fn set_keep_awake(enable: bool) -> bool {
    #[cfg(windows)]
    {
        platform::set_keep_awake(enable)
    }
    #[cfg(target_os = "linux")]
    {
        platform::set_keep_awake(enable)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = enable;
        false
    }
}

/// Make this process per-monitor DPI aware. Windows only; other platforms
/// report false so callers can branch honestly.
pub fn set_dpi_awareness() -> bool {
    #[cfg(windows)]
    {
        platform::set_dpi_awareness()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Probe for installed DeckLink and AJA driver-level SDI support.
pub fn probe_sdi_devices() -> Vec<SdiDevice> {
    #[cfg(windows)]
    {
        platform::probe_sdi_devices()
    }
    #[cfg(target_os = "linux")]
    {
        platform::probe_sdi_devices()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Enumerate cameras and microphones.
pub fn list_cameras() -> Vec<CameraInfo> {
    #[cfg(windows)]
    {
        platform::list_cameras()
    }
    #[cfg(target_os = "linux")]
    {
        platform::list_cameras()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Read the real foreground window title and owning process name, or `None`
/// when no interactive desktop window is active.
pub fn active_window_info() -> Option<(String, String)> {
    #[cfg(windows)]
    {
        platform::active_window_info()
    }
    #[cfg(target_os = "linux")]
    {
        platform::active_window_info()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-os-ffi-capture-devices-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn scale_from_dpi_matches_windows_percentage() {
        assert_eq!(scale_from_dpi(96), 100);
        assert_eq!(scale_from_dpi(120), 125);
        assert_eq!(scale_from_dpi(144), 150);
        assert_eq!(scale_from_dpi(192), 200);
        assert_eq!(scale_from_dpi(0), 50);
        assert_eq!(scale_from_dpi(u32::MAX), 500);
    }

    #[test]
    fn owning_monitor_finds_the_display_that_carries_a_window() {
        let monitors = vec![
            MonitorInfo {
                id: "monitor:0".to_string(),
                index: 0,
                name: "Left".to_string(),
                bounds: CaptureRect::new(-1920, 0, 1920, 1080),
                primary: false,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
            MonitorInfo {
                id: "monitor:1".to_string(),
                index: 1,
                name: "Primary".to_string(),
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                primary: true,
                scale_percent: 150,
                dpi_x1000: 144_000,
            },
        ];
        // A window whose center sits on the left monitor owns that monitor.
        let left = CaptureRect::new(-1800, 100, 800, 600);
        assert_eq!(owning_monitor(&monitors, &left), Some(0));
        // A window whose center sits on the primary monitor owns it.
        let primary = CaptureRect::new(100, 100, 800, 600);
        assert_eq!(owning_monitor(&monitors, &primary), Some(1));
        // A window whose center sits outside every display falls back to the
        // display it overlaps most.
        let off_center = CaptureRect::new(900, -100, 2400, 1200);
        assert_eq!(owning_monitor(&monitors, &off_center), Some(1));
        // A window outside every display owns none.
        let away = CaptureRect::new(5000, 5000, 100, 100);
        assert_eq!(owning_monitor(&monitors, &away), None);
        // No displays at all means no owner.
        assert_eq!(owning_monitor(&[], &primary), None);
    }

    #[test]
    fn capture_rect_even_contains_intersection() {
        let r = CaptureRect::new(10, 20, 101, 51);
        assert_eq!(r.even(), CaptureRect::new(10, 20, 100, 50));
        assert!(r.contains(10, 20));
        assert!(r.contains(110, 70));
        assert!(!r.contains(9, 20));
        assert!(!r.contains(111, 70));
        let other = CaptureRect::new(60, 40, 100, 100);
        assert_eq!(
            r.intersection(&other),
            Some(CaptureRect::new(60, 40, 51, 31))
        );
        assert_eq!(r.intersection(&CaptureRect::new(500, 500, 10, 10)), None);
        assert_eq!(CaptureRect::new(0, 0, 1920, 1080).area(), 1920 * 1080);
    }

    #[test]
    fn camera_devices_scan_finds_only_video_nodes_sorted() {
        let dir = temp_dir("cameras");
        std::fs::write(dir.join("video0"), b"").unwrap();
        std::fs::write(dir.join("video1"), b"").unwrap();
        std::fs::write(dir.join("video12"), b"").unwrap();
        std::fs::write(dir.join("videoX"), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        std::fs::create_dir(dir.join("video3")).unwrap();
        let found = camera_devices_under(&dir);
        // video3 is a directory, so it is not a device node.
        assert_eq!(
            found.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![0, 1, 12]
        );
        assert!(found.iter().all(|c| c.kind == DeviceKind::Camera));
        assert!(found[0].name.ends_with("video0"));
        let missing = camera_devices_under(&dir.join("nowhere"));
        assert!(missing.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdi_node_scan_reports_decklink_and_aja() {
        let dir = temp_dir("sdi");
        for name in ["blackmagic0", "blackmagic12", "ajantv1", "video0", "README"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let found = sdi_devices_under(&dir);
        let vendors: Vec<&str> = found.iter().map(|d| d.vendor.as_str()).collect();
        assert_eq!(vendors, vec!["AJA", "DeckLink", "DeckLink"]);
        assert!(found.iter().all(|d| d.timecode_in && d.timecode_out && d.key_fill));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdi_vendor_aliases_canonicalise() {
        assert_eq!(sdi_device_for_vendor("decklink").unwrap().vendor, "DeckLink");
        assert_eq!(sdi_device_for_vendor("Blackmagic").unwrap().vendor, "DeckLink");
        assert_eq!(sdi_device_for_vendor("AJANTV1").unwrap().vendor, "AJA");
        assert!(sdi_device_for_vendor("matrox").is_none());
        assert!(sdi_probe_from_node("blackmagic7").is_some());
        assert!(sdi_probe_from_node("ajantv1").is_some());
        assert!(sdi_probe_from_node("video0").is_none());
    }

    #[test]
    fn capabilities_are_self_consistent() {
        let caps = capture_capabilities();
        assert!(!caps.platform.is_empty());
        #[cfg(target_os = "linux")]
        {
            assert_eq!(caps.platform, "linux");
            assert!(caps.monitor_enumeration);
            assert!(caps.region_capture);
            assert!(caps.camera_capture);
            assert!(!caps.window_enumeration);
            assert!(!caps.microphone_capture);
            assert!(!caps.dpi_awareness);
        }
        #[cfg(windows)]
        {
            assert_eq!(caps.platform, "windows");
            assert!(caps.window_enumeration);
            assert!(caps.microphone_capture);
            assert!(caps.dpi_awareness);
        }
    }

    #[test]
    fn clamp_rect_to_screen_trims_off_edge_rects_and_rejects_outside() {
        let screen = CaptureRect::new(0, 0, 1920, 1080);
        // Partially off left & top edges
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(-50, -30, 400, 300), screen),
            Some(CaptureRect::new(0, 0, 350, 270))
        );
        // Partially off right & bottom edges (also aligns odd width/height down to even)
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(1701, 901, 400, 300), screen),
            Some(CaptureRect::new(1701, 901, 218, 178))
        );
        // Entirely off-screen
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(2000, 0, 400, 300), screen),
            None
        );
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(-500, 0, 400, 300), screen),
            None
        );
        // Barely intersecting (< 2px wide) collapses cleanly
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(1919, 0, 100, 100), screen),
            None
        );
    }

    #[test]
    fn stable_monitor_id_preserves_connector_names_and_deduplicates() {
        let mut used = Vec::new();
        let a = stable_monitor_id("HDMI-0", "x11-output-0", &used);
        assert_eq!(a, "monitor:HDMI-0");
        used.push(a);
        let b = stable_monitor_id("HDMI-0", "x11-output-1", &used);
        assert_eq!(b, "monitor:HDMI-0-2");
        used.push(b);
        assert_eq!(
            stable_monitor_id("\\\\.\\DISPLAY1", "display-1", &[]),
            "monitor:DISPLAY1"
        );
        // Empty or bare numeric falls back to non-numeric tag
        assert_eq!(stable_monitor_id("", "display-1", &[]), "monitor:display-1");
        assert_eq!(stable_monitor_id("0", "x11-output-0", &[]), "monitor:x11-output-0");
    }

    #[test]
    fn virtual_desktop_bounds_spans_negative_and_positive_monitors() {
        let fallback = CaptureRect::new(0, 0, 1920, 1080);
        assert_eq!(virtual_desktop_bounds(&[], fallback), fallback);

        let monitors = vec![
            MonitorInfo {
                id: "monitor:LEFT-150".to_string(),
                index: 0,
                name: "LEFT-150".to_string(),
                bounds: CaptureRect::new(-1280, -300, 1920, 1080),
                primary: false,
                scale_percent: 150,
                dpi_x1000: 144_000,
            },
            MonitorInfo {
                id: "monitor:PRIMARY".to_string(),
                index: 1,
                name: "PRIMARY".to_string(),
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                primary: true,
                scale_percent: 100,
                dpi_x1000: 96_000,
            },
            MonitorInfo {
                id: "monitor:RIGHT-125".to_string(),
                index: 2,
                name: "RIGHT-125".to_string(),
                bounds: CaptureRect::new(1920, 0, 1920, 1080),
                primary: false,
                scale_percent: 125,
                dpi_x1000: 120_000,
            },
        ];
        let full = virtual_desktop_bounds(&monitors, fallback);
        assert_eq!(full, CaptureRect::new(-1280, -300, 5120, 1380));
        // Negative-origin monitor is NOT clipped when clamped against full virtual desktop bounds.
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(-1280, -300, 1920, 1080), full),
            Some(CaptureRect::new(-1280, -300, 1920, 1080))
        );
        // Right monitor beyond primary (x=1920..3840) is NOT refused or clipped.
        assert_eq!(
            clamp_rect_to_screen(CaptureRect::new(1920, 0, 1920, 1080), full),
            Some(CaptureRect::new(1920, 0, 1920, 1080))
        );
    }

    #[test]
    fn x11_root_capture_rect_keeps_true_root_coordinates_with_negative_randr_monitor() {
        // Real X11 root drawable is (0,0)..(1920,1080) even when a virtual RandR monitor
        // (`xrandr --setmonitor gapleft 1920x1080+-1920+0 none`) exists at negative x.
        // monitor:screen at (0,0,1920x1080) MUST NOT be shifted off-root.
        assert_eq!(
            x11_root_capture_rect(CaptureRect::new(0, 0, 1920, 1080), 1920, 1080),
            Some(CaptureRect::new(0, 0, 1920, 1080))
        );
        // Virtual negative-origin RandR monitor at (-1920,0,1920x1080) MUST be refused
        // instead of shifting onto primary's (0,0) pixels.
        assert_eq!(
            x11_root_capture_rect(CaptureRect::new(-1920, 0, 1920, 1080), 1920, 1080),
            None
        );
        // Partial off-edge request still clamps honestly against root (0,0)..(1920,1080).
        assert_eq!(
            x11_root_capture_rect(CaptureRect::new(-40, 20, 400, 300), 1920, 1080),
            Some(CaptureRect::new(0, 20, 360, 300))
        );
    }

    #[test]
    fn x11_root_framebuffer_bounds_maps_negative_origin_backed_multi_monitor_desktop() {
        // Single backed monitor at (0,0) on 1920x1080 root (unbacked gapleft excluded from backed list):
        let single_backed = [CaptureRect::new(0, 0, 1920, 1080)];
        let single_root = x11_root_framebuffer_bounds(&single_backed, (0, 0), 1920, 1080);
        assert_eq!(single_root, CaptureRect::new(0, 0, 1920, 1080));
        assert_eq!(
            x11_root_capture_rect_in_bounds(CaptureRect::new(-1920, 0, 160, 120), single_root),
            None
        );

        // Two real output-backed monitors: Left at (-1920,0,1920x1080) + Primary at (0,0,1920x1080)
        // backed by a full 3840x1080 root framebuffer:
        let dual_backed = [
            CaptureRect::new(-1920, 0, 1920, 1080),
            CaptureRect::new(0, 0, 1920, 1080),
        ];
        let dual_root = x11_root_framebuffer_bounds(&dual_backed, (0, 0), 3840, 1080);
        assert_eq!(dual_root, CaptureRect::new(-1920, 0, 3840, 1080));
        // Left monitor sub-region (-1920,0,160x120) maps to drawable (0,0):
        assert_eq!(
            x11_root_capture_rect_in_bounds(CaptureRect::new(-1920, 0, 160, 120), dual_root),
            Some((CaptureRect::new(-1920, 0, 160, 120), 0, 0))
        );
        // Left monitor inset region (-1904,24,320x240) maps to drawable (16,24):
        assert_eq!(
            x11_root_capture_rect_in_bounds(CaptureRect::new(-1904, 24, 320, 240), dual_root),
            Some((CaptureRect::new(-1904, 24, 320, 240), 16, 24))
        );
        // Primary monitor (0,0,1920x1080) maps to drawable (1920,0):
        assert_eq!(
            x11_root_capture_rect_in_bounds(CaptureRect::new(0, 0, 1920, 1080), dual_root),
            Some((CaptureRect::new(0, 0, 1920, 1080), 1920, 0))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_probe_paths_do_not_panic_without_hardware() {
        // Headless hosts have no SDI nodes and may have no /dev/video*; both
        // probes must answer honestly instead of failing.
        let _ = probe_sdi_devices();
        let _ = list_cameras();
        let _ = enumerate_windows();
        let _ = set_keep_awake(true);
        assert!(!set_dpi_awareness());
    }

    #[test]
    fn parse_xft_dpi_from_resources_honors_exact_precedence_and_rejects_junk() {
        assert_eq!(parse_xft_dpi_from_resources("Xft.dpi:\t144\n"), Some(144_000));
        assert_eq!(
            parse_xft_dpi_from_resources("  Xft.dpi : 120.5  \n"),
            Some(120_500)
        );
        // Later Xft.dpi overrides earlier entries (Xrm last-wins semantics).
        assert_eq!(
            parse_xft_dpi_from_resources("Xft.dpi: 96\n! Xft.dpi: 240\nXft.dpi: 192\n"),
            Some(192_000)
        );
        // Explicit Xft.dpi beats wildcard *dpi regardless of order.
        assert_eq!(
            parse_xft_dpi_from_resources("Xft.dpi: 144\n*dpi: 288\n"),
            Some(144_000)
        );
        assert_eq!(
            parse_xft_dpi_from_resources("*dpi: 168\n"),
            Some(168_000)
        );
        // Non-positive, blank, commented, or malformed values return None.
        assert_eq!(parse_xft_dpi_from_resources(""), None);
        assert_eq!(parse_xft_dpi_from_resources("! Xft.dpi: 144\n"), None);
        assert_eq!(parse_xft_dpi_from_resources("Xft.dpi: 0\n"), None);
        assert_eq!(parse_xft_dpi_from_resources("Xft.dpi: -96\n"), None);
        assert_eq!(parse_xft_dpi_from_resources("Xft.dpi: nope\n"), None);
    }
}