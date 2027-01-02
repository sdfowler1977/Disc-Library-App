//! Thin safe wrappers for the device surface the dual-mode capture engine
//! consumes: monitors with geometry and DPI scale, top-level windows, a screen
//! region grab, camera and microphone devices, broadcast SDI hardware probes,
//! and keep-awake. Every unsafe FFI block stays in this crate; the capture
//! policy and orchestration live in src.
//!
//! The Linux paths degrade gracefully: a missing X11 or SDI device simply
//! reports no devices instead of failing, so headless runs keep working.
use std::path::Path;

pub type R<T> = Result<T, String>;

/// Runtime-selectable window and display capture backend.
///
/// `Auto` selects the best native method for the active operating system and
/// falls back automatically if unavailable. Explicit choices run the requested
/// backend first and report truthfully if a fallback was required.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowCaptureMethod {
    #[default]
    Auto,
    /// Windows Graphics Capture (`Windows.Graphics.Capture`).
    Wgc,
    /// Windows DXGI Desktop Duplication / DWM composited surface.
    DxgiDwm,
    /// Windows GDI `BitBlt` (with `CAPTUREBLT` + cursor overlay when enabled).
    BitBlt,
    /// Windows GDI `PrintWindow` (`PW_RENDERFULLCONTENT` + cursor overlay when enabled).
    PrintWindow,
    /// Linux X11 root `XGetImage` (with XFixes cursor overlay when enabled).
    X11XImage,
    /// Linux X11 window/composite drawable capture (with XFixes cursor overlay when enabled).
    X11Composite,
    /// Linux Wayland `xdg-desktop-portal` ScreenCast + PipeWire (`cursor_mode` Embedded/Hidden).
    WaylandPipeWire,
}

impl WindowCaptureMethod {
    pub const ALL: [WindowCaptureMethod; 8] = [
        WindowCaptureMethod::Auto,
        WindowCaptureMethod::Wgc,
        WindowCaptureMethod::DxgiDwm,
        WindowCaptureMethod::BitBlt,
        WindowCaptureMethod::PrintWindow,
        WindowCaptureMethod::X11XImage,
        WindowCaptureMethod::X11Composite,
        WindowCaptureMethod::WaylandPipeWire,
    ];

    pub const ALL_NAMES: &'static [&'static str] = &[
        "auto",
        "wgc",
        "dxgi_dwm",
        "bitblt",
        "print_window",
        "x11_ximage",
        "x11_composite",
        "wayland_pipewire",
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wgc => "wgc",
            Self::DxgiDwm => "dxgi_dwm",
            Self::BitBlt => "bitblt",
            Self::PrintWindow => "print_window",
            Self::X11XImage => "x11_ximage",
            Self::X11Composite => "x11_composite",
            Self::WaylandPipeWire => "wayland_pipewire",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Wgc => "WGC",
            Self::DxgiDwm => "DXGI",
            Self::BitBlt => "BitBlt",
            Self::PrintWindow => "PrintWin",
            Self::X11XImage => "X11",
            Self::X11Composite => "X11 Comp",
            Self::WaylandPipeWire => "PipeWire",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "automatic" => Ok(Self::Auto),
            "wgc" | "windows_graphics_capture" => Ok(Self::Wgc),
            "dxgi_dwm" | "dxgi" | "dwm" | "dwm_thumbnail" => Ok(Self::DxgiDwm),
            "bitblt" | "gdi" | "gdi_bitblt" => Ok(Self::BitBlt),
            "print_window" | "printwindow" | "gdi_print_window" => Ok(Self::PrintWindow),
            "x11_ximage" | "x11" | "ximage" | "xgetimage" => Ok(Self::X11XImage),
            "x11_composite" | "xcomposite" | "composite" => Ok(Self::X11Composite),
            "wayland_pipewire" | "wayland" | "pipewire" => Ok(Self::WaylandPipeWire),
            other => Err(format!(
                "'{other}' is not a capture method; expected one of {}",
                Self::ALL_NAMES.join(", ")
            )),
        }
    }

    /// Native methods selectable on the active OS (always beginning with `Auto`).
    pub fn available_for_platform() -> &'static [Self] {
        #[cfg(windows)]
        {
            &[Self::Auto, Self::Wgc, Self::DxgiDwm, Self::BitBlt, Self::PrintWindow]
        }
        #[cfg(target_os = "linux")]
        {
            &[Self::Auto, Self::WaylandPipeWire, Self::X11Composite, Self::X11XImage]
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            &[Self::Auto]
        }
    }

    pub fn is_supported_on_platform(self) -> bool {
        Self::available_for_platform().contains(&self)
    }

    /// Resolve whether this capture method can execute directly for the target
    /// kind (`is_window`: `true` for a window handle/ID, `false` for a display
    /// or virtual-screen region).
    ///
    /// Returns `(effective_method, fallback_reason)` where `fallback_reason` is
    /// `Some(...)` whenever the requested method is inapplicable to that target
    /// kind and falls back to the truthful backend that actually executes.
    pub fn resolve_for_target(self, is_window: bool) -> (Self, Option<String>) {
        match (self, is_window) {
            (Self::PrintWindow, false) => (
                Self::BitBlt,
                Some(
                    "requested 'print_window' requires a window handle and cannot capture a display or region; fell back to 'bitblt'"
                        .to_owned(),
                ),
            ),
            (Self::X11Composite, false) => (
                Self::X11XImage,
                Some(
                    "requested 'x11_composite' requires a window target and cannot capture a display or region; fell back to 'x11_ximage'"
                        .to_owned(),
                ),
            ),
            _ => (self, None),
        }
    }
}

/// Verify that Windows Graphics Capture can honor the requested cursor state.
///
/// Windows 10 1803–1909 supports WGC without `IGraphicsCaptureSession2`, in
/// which case WGC unconditionally captures the mouse pointer. When the caller
/// requests `capture_cursor == false` and cursor control is unavailable, WGC
/// must refuse to start so capture falls back to a cursor-excluding backend
/// rather than reporting cursor-off while the pointer is captured.
pub fn validate_wgc_cursor_capability(
    capture_cursor: bool,
    cursor_control_supported: bool,
) -> R<()> {
    if !capture_cursor && !cursor_control_supported {
        return Err(
            "Windows Graphics Capture cannot disable cursor capture without IGraphicsCaptureSession2 (Windows 10 2004+); use a cursor-excluding backend"
                .into(),
        );
    }
    Ok(())
}

/// Dispatch a capture backend according to `requested`, target kind
/// (`is_window`), and `default_chain`, enforcing target applicability and
/// returning the exact backend that produced the frame together with any
/// truthful fallback reason.
pub fn dispatch_capture_with_fallbacks<T, F>(
    requested: WindowCaptureMethod,
    is_window: bool,
    default_chain: &[WindowCaptureMethod],
    mut try_backend: F,
) -> R<(T, WindowCaptureMethod, Option<String>)>
where
    F: FnMut(WindowCaptureMethod) -> R<T>,
{
    if requested == WindowCaptureMethod::Auto {
        let mut last_err = String::new();
        for &candidate in default_chain {
            match try_backend(candidate) {
                Ok(val) => return Ok((val, candidate, None)),
                Err(err) => last_err = err,
            }
        }
        return Err(format!("All automatic window capture methods failed: {last_err}"));
    }

    let (effective, target_fallback) = requested.resolve_for_target(is_window);
    match try_backend(effective) {
        Ok(val) => Ok((val, effective, target_fallback)),
        Err(primary_err) => {
            let reason_prefix = match target_fallback {
                Some(ref tf) => format!(
                    "{tf}; '{}' also failed ({primary_err})",
                    effective.as_str()
                ),
                None => format!("requested '{}' unavailable ({primary_err})", requested.as_str()),
            };
            for &candidate in default_chain {
                if candidate == requested || candidate == effective {
                    continue;
                }
                if let Ok(val) = try_backend(candidate) {
                    return Ok((
                        val,
                        candidate,
                        Some(format!(
                            "{reason_prefix}; fell back to '{}'",
                            candidate.as_str()
                        )),
                    ));
                }
            }
            Err(format!(
                "Window capture method '{}' failed ({primary_err}) and all fallbacks failed",
                requested.as_str()
            ))
        }
    }
}

/// Runtime options governing window/display capture method and cursor inclusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowCaptureOptions {
    pub method: WindowCaptureMethod,
    pub capture_cursor: bool,
}

impl Default for WindowCaptureOptions {
    fn default() -> Self {
        Self {
            method: WindowCaptureMethod::Auto,
            capture_cursor: true,
        }
    }
}

/// One captured BGRA frame together with the actual method that produced it.
#[derive(Clone, Debug)]
pub struct WindowCaptureFrame {
    pub width: usize,
    pub height: usize,
    pub bgra: Vec<u8>,
    pub method_used: WindowCaptureMethod,
    pub fallback_reason: Option<String>,
}

/// Alpha-blend a premultiplied ARGB cursor image (such as Linux `XFixesCursorImage`)
/// onto a top-down opaque BGRA frame at `(dst_x, dst_y)` relative to the frame origin.
/// Returns `true` if at least one non-transparent cursor pixel modified the frame.
pub fn alpha_blend_argb_cursor_onto_bgra(
    bgra: &mut [u8],
    frame_w: usize,
    frame_h: usize,
    cursor_argb: &[u32],
    cursor_w: usize,
    cursor_h: usize,
    dst_x: i32,
    dst_y: i32,
) -> bool {
    if frame_w == 0 || frame_h == 0 || cursor_w == 0 || cursor_h == 0 {
        return false;
    }
    if bgra.len() < frame_w * frame_h * 4 || cursor_argb.len() < cursor_w * cursor_h {
        return false;
    }
    let mut modified = false;
    for cy in 0..cursor_h {
        let fy = dst_y + cy as i32;
        if fy < 0 || fy >= frame_h as i32 {
            continue;
        }
        for cx in 0..cursor_w {
            let fx = dst_x + cx as i32;
            if fx < 0 || fx >= frame_w as i32 {
                continue;
            }
            let px = cursor_argb[cy * cursor_w + cx];
            let a = (px >> 24) & 0xFF;
            if a == 0 {
                continue;
            }
            let r = (px >> 16) & 0xFF;
            let g = (px >> 8) & 0xFF;
            let b = px & 0xFF;
            let off = (fy as usize * frame_w + fx as usize) * 4;
            let inv = 255 - a;
            bgra[off] = (b + ((u32::from(bgra[off]) * inv) / 255)).min(255) as u8;
            bgra[off + 1] = (g + ((u32::from(bgra[off + 1]) * inv) / 255)).min(255) as u8;
            bgra[off + 2] = (r + ((u32::from(bgra[off + 2]) * inv) / 255)).min(255) as u8;
            bgra[off + 3] = 0xFF;
            modified = true;
        }
    }
    modified
}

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

/// One detected SDI interface with truthfully queried capability flags.
/// Unprobed driver-only nodes report `false` for capabilities until verified
/// by a live OS/device query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiDevice {
    pub vendor: String,
    pub model: String,
    pub timecode_in: bool,
    pub timecode_out: bool,
    pub key_fill: bool,
}

/// One OS-level SDI capture endpoint combining truthfully queried device
/// capabilities with the live OS video/audio capture handles when published.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiEndpoint {
    pub id: String,
    pub device: SdiDevice,
    pub video_device: Option<CameraInfo>,
    pub audio_device: Option<CameraInfo>,
    pub node_path: Option<String>,
    pub transport_kind: &'static str,
    pub supports_10bit: bool,
    pub supported_pixel_formats: Vec<String>,
    pub live_capture_supported: bool,
    pub capability_source: &'static str,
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

/// Classify an OS capture device friendly name using neutral broadcast SDI
/// interface tokens. Returns `None` for ordinary webcams, virtual cameras, and
/// non-SDI adapters. Hardware without "SDI" in its display name is additionally
/// detected by live pixel-format (`v210`/`r210`) and DV-timing capability probes.
pub fn classify_sdi_vendor(name: &str) -> Option<&'static str> {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.contains("virtual") || lower.contains("loopback") {
        return None;
    }
    if has_sdi_token(&lower)
        || lower.contains("serial digital")
        || lower.contains("smpte")
        || lower.contains("quad-link")
        || lower.contains("dual-link")
        || lower.contains("bnc capture")
    {
        return Some("SDI");
    }
    None
}

fn has_sdi_token(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "sdi"
                    | "hdsdi"
                    | "3gsdi"
                    | "6gsdi"
                    | "12gsdi"
                    | "24gsdi"
                    | "sdi1"
                    | "sdi2"
                    | "sdi3"
                    | "sdi4"
                    | "sdi5"
                    | "sdi6"
                    | "sdi7"
                    | "sdi8"
                    | "sdi9"
                    | "sdi10"
                    | "sdi11"
                    | "sdi12"
                    | "sdi13"
                    | "sdi14"
                    | "sdi15"
                    | "sdi16"
            )
        })
}

/// True when an OS capture device friendly name identifies SDI hardware.
pub fn is_sdi_capture_name(name: &str) -> bool {
    classify_sdi_vendor(name).is_some()
}

/// Pair an OS SDI video capture device with its matching embedded audio capture
/// device from the enumerated microphone/audio-capture list.
pub fn pair_sdi_audio_device(video: &CameraInfo, audio_devices: &[CameraInfo]) -> Option<CameraInfo> {
    let video_lower = video.name.trim().to_ascii_lowercase();
    let video_class = classify_sdi_vendor(&video.name);
    let mut best: Option<(u8, &CameraInfo)> = None;
    for candidate in audio_devices {
        if candidate.kind != DeviceKind::Microphone {
            continue;
        }
        let cand_lower = candidate.name.trim().to_ascii_lowercase();
        let score = if cand_lower == video_lower {
            4
        } else if cand_lower.contains(&video_lower) || video_lower.contains(&cand_lower) {
            3
        } else if video_class.is_some() && classify_sdi_vendor(&candidate.name) == video_class {
            2
        } else if has_sdi_token(&cand_lower) {
            1
        } else {
            0
        };
        if score > 0 && best.map(|(s, _)| score > s).unwrap_or(true) {
            best = Some((score, candidate));
        }
    }
    best.map(|(_, cam)| cam.clone())
}

/// Canonical neutral SDI interface entry for an unprobed driver node.
/// Capability flags remain `false` until a live OS device query verifies them.
pub fn sdi_device_for_vendor(interface_kind: &str) -> Option<SdiDevice> {
    let lower = interface_kind.trim().to_ascii_lowercase();
    if lower.is_empty() || (!has_sdi_token(&lower) && !lower.contains("serial digital")) {
        return None;
    }
    Some(SdiDevice {
        vendor: "SDI".to_string(),
        model: "SDI interface".to_string(),
        timecode_in: false,
        timecode_out: false,
        key_fill: false,
    })
}

/// Parse a Linux SDI device-node name (for example `sdi0` or `sdi1`) into an
/// [`SdiDevice`]; `None` when the node is not an SDI device.
pub fn sdi_probe_from_node(name: &str) -> Option<SdiDevice> {
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("sdi") {
        if rest.is_empty() || rest.bytes().all(|b| b.is_ascii_digit()) {
            return sdi_device_for_vendor("sdi");
        }
    }
    None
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

    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(p: *mut u16);
    }

    #[link(name = "mf")]
    extern "system" {
        fn MFEnumDeviceSources(attributes: P, activates: *mut *mut P, count: *mut u32) -> i32;
    }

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
    /// carrying the display that owns it, alongside the monitor inventory in
    /// one pass.
    pub fn enumerate_monitors_and_windows() -> (Vec<MonitorInfo>, Vec<WindowInfo>) {
        let _ = set_dpi_awareness();
        let mut list: Vec<WindowInfo> = Vec::new();
        // SAFETY: a valid pointer to the stack Vec is handed to a synchronous
        // enumeration; the callback only pushes into it.
        unsafe {
            EnumWindows(window_cb, (&mut list as *mut Vec<WindowInfo>) as isize);
        }
        let monitors = enumerate_monitors();
        for window in &mut list {
            window.monitor_index = super::owning_monitor(&monitors, &window.bounds)
                .or_else(|| {
                    // Minimized windows can have off-screen bounds. Associate them
                    // with the nearest physical display, as the desktop does.
                    monitors.iter().enumerate().min_by_key(|(_, monitor)| {
                        let distance = |p: i32, left: i32, size: u32| {
                            let delta = i64::from(p) - i64::from(left);
                            delta.abs_diff(delta.clamp(0, i64::from(size))).saturating_pow(2)
                        };
                        distance(window.bounds.x, monitor.bounds.x, monitor.bounds.width)
                            .saturating_add(distance(window.bounds.y, monitor.bounds.y, monitor.bounds.height))
                    }).map(|(index, _)| index)
                });
        }
        (monitors, list)
    }

    /// Enumerate visible top-level windows with title, pid and bounds, each
    /// carrying the display that owns it.
    pub fn enumerate_windows() -> Vec<WindowInfo> {
        enumerate_monitors_and_windows().1
    }

    /// Query the executable filename (e.g. `"game.exe"`) for a running process ID.
    pub fn process_name_for_pid(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        // SAFETY: QueryFullProcessImageNameW writes into stack-owned UTF-16 storage
        // and the limited-information process handle is always closed via CloseHandle.
        unsafe {
            let hproc = OpenProcess(0x1000, 0, pid);
            if hproc.is_null() {
                return None;
            }
            let mut img = [0u16; 520];
            let mut cap = img.len() as u32;
            let name = if QueryFullProcessImageNameW(hproc, 0, img.as_mut_ptr(), &mut cap) != 0
                && cap > 0
            {
                let full = String::from_utf16_lossy(&img[..(cap as usize).min(img.len())]);
                std::path::Path::new(&full)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            } else {
                None
            };
            CloseHandle(hproc);
            name
        }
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

    /// Probe OS media capture devices that advertise broadcast
    /// SDI support via neutral SDI naming or native 10-bit SDI pixel formats.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        super::probe_sdi_endpoints()
            .into_iter()
            .map(|ep| ep.device)
            .collect()
    }

    /// Queried OS media capture capabilities for one video capture device.
    #[derive(Clone, Debug, Default)]
    pub struct MfDeviceQuery {
        pub supported_pixel_formats: Vec<String>,
        pub supports_10bit: bool,
        pub supports_alpha_format: bool,
        pub has_sdi_broadcast_fourcc: bool,
        pub timecode_in: bool,
    }

    /// Inspect actual OS media capture types on one capture device
    /// so reported pixel formats, 10-bit support, alpha support, and timecode
    /// capability reflect real hardware support rather than hardcoded claims.
    pub fn query_mf_sdi_capabilities(device: &super::CameraInfo) -> Option<MfDeviceQuery> {
        use crate::media_mf::{g, SUB, V};
        let reader = open_capture_device(device).ok()?;
        let mut q = MfDeviceQuery::default();
        // MF_MT_VIDEO_TIMECODE / SMPTE ancillary timecode marker GUID.
        const MF_MT_ORIGINAL_4CC: crate::media_mf::G =
            g(0xd7be3fe0_2bc7_492d_b843_61a1919b70c3);
        const MF_MT_MPEG2_FLAGS: crate::media_mf::G =
            g(0x31e3991d_f701_4b2f_b426_8ae3bda9e04b);
        let _ = MF_MT_MPEG2_FLAGS;
        for idx in 0..128u32 {
            let Ok(Some(mt)) = reader.native_media_type(V, idx) else {
                break;
            };
            let fourcc = mt.id(SUB);
            let orig_fourcc = mt.get(MF_MT_ORIGINAL_4CC);
            for code in [fourcc, orig_fourcc] {
                if code == 0 {
                    continue;
                }
                let bytes = code.to_le_bytes();
                match &bytes {
                    b"v210" | b"V210" => {
                        q.supports_10bit = true;
                        q.has_sdi_broadcast_fourcc = true;
                        if !q.supported_pixel_formats.iter().any(|s| s == "v210") {
                            q.supported_pixel_formats.push("v210".into());
                        }
                    }
                    b"r210" | b"R210" | b"v216" | b"Y210" | b"P010" => {
                        q.supports_10bit = true;
                        q.has_sdi_broadcast_fourcc = true;
                        let label = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
                        if !q.supported_pixel_formats.iter().any(|s| s == &label) {
                            q.supported_pixel_formats.push(label);
                        }
                    }
                    b"HDYC" | b"UYVY" | b"2vuy" => {
                        if &bytes == b"HDYC" {
                            q.has_sdi_broadcast_fourcc = true;
                        }
                        if !q.supported_pixel_formats.iter().any(|s| s == "uyvy8") {
                            q.supported_pixel_formats.push("uyvy8".into());
                        }
                    }
                    b"YUY2" | b"YUYV" => {
                        if !q.supported_pixel_formats.iter().any(|s| s == "yuyv8") {
                            q.supported_pixel_formats.push("yuyv8".into());
                        }
                    }
                    _ => {
                        // D3DFMT_A8R8G8B8 = 21 (alpha), D3DFMT_X8R8G8B8 = 22 (RGB32)
                        if code == 21 {
                            q.supports_alpha_format = true;
                            if !q.supported_pixel_formats.iter().any(|s| s == "bgra8") {
                                q.supported_pixel_formats.push("bgra8".into());
                            }
                        } else if code == 22 {
                            if !q.supported_pixel_formats.iter().any(|s| s == "bgra8") {
                                q.supported_pixel_formats.push("bgra8".into());
                            }
                        }
                    }
                }
            }
        }
        // Check if the capture source exposes a secondary binary/ancillary stream
        // (stream 1 or 2) carrying SMPTE timecode/VANC metadata.
        const MF_MEDIATYPE_BINARY: u32 = 0x72178C25;
        for stream_idx in 1..4u32 {
            if let Ok(Some(mt)) = reader.native_media_type(stream_idx, 0) {
                if mt.id(crate::media_mf::MAJOR) == MF_MEDIATYPE_BINARY {
                    q.timecode_in = true;
                    break;
                }
            }
        }
        Some(q)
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
        // SAFETY: the session starts one COM apartment and OS media capture session for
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

    /// Enumerate cameras and microphones through the OS media capture API.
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

    /// List the video capture devices the platform exposes.
    pub fn list_video_capture_devices() -> Vec<super::CaptureDeviceInfo> {
        let mut found = Vec::new();
        enumerate_mf(super::DeviceKind::Camera, VIDCAP_GUID, |device, _| {
            found.push(super::CaptureDeviceInfo {
                index: device.index,
                name: device.name.clone(),
                path: String::new(),
                driver: String::new(),
                card: String::new(),
                bus: String::new(),
            });
        });
        found
    }

    /// Open one video capture device and keep its media source beside the
    /// reader, so the camera controls the source exposes stay reachable.
    pub fn open_capture_source(device: &super::CameraInfo) -> Result<(P, crate::media_mf::C), String> {
        use crate::media_mf::{g, C, G};
        const MEDIA_SOURCE: G = g(0x279a808d_aec7_40c8_9c6b_a6b492c78a66);
        let subtype = match device.kind {
            super::DeviceKind::Camera => VIDCAP_GUID,
            super::DeviceKind::Microphone => AUDCAP_GUID,
        };
        let mut opened: Result<(P, C), String> =
            Err(format!("{} is no longer connected", device.name));
        enumerate_mf(device.kind, subtype, |candidate, activate| {
            if candidate != device {
                return;
            }
            let mut source: P = std::ptr::null_mut();
            // SAFETY: IMFActivate::ActivateObject follows IMFAttributes at
            // slot 33. The enumerator owns activate until this callback exits.
            let hr = vcall!(activate, 33, *const G => &MEDIA_SOURCE, *mut P => &mut source);
            if hr < 0 || source.is_null() {
                opened = Err(format!("Cannot open {} ({hr:#x})", device.name));
                return;
            }
            // SAFETY: ActivateObject returned an owned IMFMediaSource. The
            // reader takes its own reference and this one is released below.
            let reader = unsafe { C::from_device(source) };
            match reader {
                Ok(reader) => {
                    // SAFETY: the source is live and AddRef returns one owned
                    // reference the caller releases.
                    vcall!(source, 1);
                    opened = Ok((source, reader));
                }
                Err(error) => {
                    // SAFETY: the source is live and Shutdown releases it.
                    vcall!(source, 12);
                    opened = Err(error);
                }
            }
            vcall!(source, 2);
        });
        opened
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

    use crate::win_dwm::DwmGetWindowAttribute;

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
        let _ = unsafe {
            DwmGetWindowAttribute(
                window,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast::<std::ffi::c_void>(),
                std::mem::size_of::<u32>() as u32,
            )
        };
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
    use crate::platform_linux as x11;
    use std::ptr::null_mut;

    fn x11_cardinal_prop(display: x11::P, win: u64, atom: x11::H) -> Option<usize> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let raw = x11::safe_XGetWindowPropertyRaw(display, win as x11::H, atom, 0, 1, false, 0)?;
        if raw.format == 32 && raw.data.len() >= 4 {
            Some(u32::from_le_bytes([raw.data[0], raw.data[1], raw.data[2], raw.data[3]]) as usize)
        } else {
            None
        }
    }

    fn x11_text_prop(display: x11::P, win: u64, atom: x11::H) -> Option<String> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let raw = x11::safe_XGetWindowPropertyRaw(display, win as x11::H, atom, 0, 1024, false, 0)?;
        if raw.format == 8 && !raw.data.is_empty() {
            let end = raw.data.iter().position(|&b| b == 0).unwrap_or(raw.data.len());
            let s = String::from_utf8_lossy(&raw.data[..end]).trim().to_owned();
            (!s.is_empty()).then_some(s)
        } else {
            None
        }
    }

    /// Read the real X11 foreground window title (`_NET_WM_NAME` / `WM_NAME`)
    /// and owning process name (`_NET_WM_PID` -> `/proc/<pid>/comm`).
    pub fn active_window_info() -> Option<(String, String)> {
        let display = x11::safe_XOpenDisplay(null_mut());
        if display.is_null() {
            return None;
        }
        let root = x11::safe_XDefaultRootWindow(display) as u64;
        let atom_active = x11::safe_XInternAtom(display, c"_NET_ACTIVE_WINDOW".as_ptr(), 1);
        let mut active = x11_cardinal_prop(display, root, atom_active).unwrap_or(0) as u64;
        if active <= 1 {
            let mut focus_win: x11::H = 0;
            let mut revert = 0i32;
            x11::safe_XGetInputFocus(display, &mut focus_win, &mut revert);
            if focus_win > 1 {
                active = focus_win as u64;
            }
        }
        if active <= 1 {
            x11::safe_XCloseDisplay(display);
            return None;
        }
        let atom_net_name = x11::safe_XInternAtom(display, c"_NET_WM_NAME".as_ptr(), 1);
        let atom_wm_name = x11::safe_XInternAtom(display, c"WM_NAME".as_ptr(), 0);
        let title = x11_text_prop(display, active, atom_net_name)
            .or_else(|| x11_text_prop(display, active, atom_wm_name))
            .unwrap_or_default();
        let atom_pid = x11::safe_XInternAtom(display, c"_NET_WM_PID".as_ptr(), 1);
        let process = x11_cardinal_prop(display, active, atom_pid)
            .filter(|&pid| pid > 0)
            .and_then(|pid| std::fs::read_to_string(format!("/proc/{pid}/comm")).ok())
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        x11::safe_XCloseDisplay(display);
        if title.is_empty() && process.is_empty() {
            None
        } else {
            Some((title, process))
        }
    }

    fn local_display_socket_exists() -> bool {
        let Ok(disp) = std::env::var("DISPLAY") else {
            return false;
        };
        let trimmed = disp.trim();
        if trimmed.starts_with('/') {
            return std::path::Path::new(trimmed).exists();
        }
        let Some(rest) = trimmed.strip_prefix(':') else {
            return false;
        };
        let num = rest.split('.').next().unwrap_or("");
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if let Ok(tmpdir) = std::env::var("TMPDIR") {
            if !tmpdir.is_empty() {
                let base = std::path::Path::new(&tmpdir);
                if base.join(format!(".X11-unix/X{num}")).exists()
                    || base.join(format!(".X{num}-lock")).exists()
                {
                    return true;
                }
            }
        }
        std::path::Path::new(&format!("/tmp/.X11-unix/X{num}")).exists()
            || std::path::Path::new(&format!("/tmp/.X{num}-lock")).exists()
    }

    /// Existing X11 display-open retry budget: 40 retries spaced 15 ms apart
    /// (600 ms total wall-clock window) so startup races recover while a slow
    /// 5-second handshake timeout never multiplies 41x.
    pub(super) const X11_OPEN_RETRY_ATTEMPTS: usize = 40;
    pub(super) const X11_OPEN_RETRY_DELAY_MS: u64 = 15;

    pub(super) fn retry_open_within_budget<T>(
        mut attempt: impl FnMut() -> Option<T>,
        mut socket_present: impl FnMut() -> bool,
        max_retries: usize,
        delay: std::time::Duration,
        budget: std::time::Duration,
    ) -> Option<T> {
        let started = std::time::Instant::now();
        if let Some(value) = attempt() {
            return Some(value);
        }
        if !socket_present() {
            return None;
        }
        let deadline = started + budget;
        for _ in 0..max_retries {
            if std::time::Instant::now() >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(delay.min(remaining));
            if let Some(value) = attempt() {
                return Some(value);
            }
            if !socket_present() {
                break;
            }
        }
        None
    }

    fn open_display_resilient() -> x11::P {
        let delay = std::time::Duration::from_millis(X11_OPEN_RETRY_DELAY_MS);
        let budget = std::time::Duration::from_millis(
            X11_OPEN_RETRY_DELAY_MS * X11_OPEN_RETRY_ATTEMPTS as u64,
        );
        retry_open_within_budget(
            || {
                let ptr = x11::safe_XOpenDisplay(null_mut());
                (!ptr.is_null()).then_some(ptr)
            },
            local_display_socket_exists,
            X11_OPEN_RETRY_ATTEMPTS,
            delay,
            budget,
        )
        .unwrap_or(null_mut())
    }

    fn query_root_framebuffer_bounds(display: x11::P, root: x11::H) -> CaptureRect {
        let screen = x11::safe_XDefaultScreen(display);
        let (rx, ry, rw, rh) = match x11::safe_XGetWindowAttributes(display, root) {
            Some(attr) if attr.width > 0 && attr.height > 0 => {
                (attr.x, attr.y, attr.width as u32, attr.height as u32)
            }
            _ => (
                0,
                0,
                x11::safe_XDisplayWidth(display, screen).max(2) as u32,
                x11::safe_XDisplayHeight(display, screen).max(2) as u32,
            ),
        };
        let records = x11::safe_XRRGetMonitors(display, root, true);
        let backed: Vec<CaptureRect> = records
            .iter()
            .filter(|r| r.noutput > 0 && r.width > 0 && r.height > 0)
            .map(|r| {
                CaptureRect::new(
                    i32::from(r.x),
                    i32::from(r.y),
                    u32::from(r.width),
                    u32::from(r.height),
                )
            })
            .collect();
        super::x11_root_framebuffer_bounds(&backed, (rx, ry), rw, rh)
    }

    /// Persistent pure-Rust X11 screen capture session that holds one socket
    /// connection open across frames.
    pub struct X11CaptureSession {
        display: x11::P,
        root: x11::H,
        bounds: CaptureRect,
        options: super::WindowCaptureOptions,
    }

    fn composite_xfixes_cursor_onto_bgra(
        display: x11::P,
        bgra: &mut [u8],
        w: usize,
        h: usize,
        origin_x: i32,
        origin_y: i32,
    ) {
        let Some(img) = x11::safe_XFixesGetCursorImage(display) else {
            return;
        };
        let cw = usize::from(img.width);
        let ch = usize::from(img.height);
        if cw > 0 && ch > 0 {
            let dst_x = i32::from(img.x) - i32::from(img.xhot) - origin_x;
            let dst_y = i32::from(img.y) - i32::from(img.yhot) - origin_y;
            let _ = super::alpha_blend_argb_cursor_onto_bgra(
                bgra,
                w,
                h,
                &img.pixels,
                cw,
                ch,
                dst_x,
                dst_y,
            );
        }
    }

    // SAFETY: Each `X11CaptureSession` exclusively owns its pure-Rust X11
    // connection handle and accesses it only through `&mut self`.
    unsafe impl Send for X11CaptureSession {}

    impl X11CaptureSession {
        pub fn open() -> super::R<Self> {
            Self::open_with_options(super::WindowCaptureOptions::default())
        }

        pub fn open_with_options(options: super::WindowCaptureOptions) -> super::R<Self> {
            let display = open_display_resilient();
            if display.is_null() {
                return Err(
                    "No X11 display is available for screen capture on Linux (set DISPLAY or run under Xvfb)"
                        .to_string(),
                );
            }
            let root = x11::safe_XDefaultRootWindow(display);
            let bounds = query_root_framebuffer_bounds(display, root);
            Ok(Self {
                display,
                root,
                bounds,
                options,
            })
        }

        pub fn bounds(&self) -> CaptureRect {
            self.bounds
        }

        pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
            let (w, h, mut bgra) = capture_region_on_display(self.display, self.root, rect)?;
            if self.options.capture_cursor {
                let origin_x = rect.x.max(self.bounds.x);
                let origin_y = rect.y.max(self.bounds.y);
                composite_xfixes_cursor_onto_bgra(
                    self.display,
                    &mut bgra,
                    w,
                    h,
                    origin_x,
                    origin_y,
                );
            }
            Ok((w, h, bgra))
        }

        pub fn capture_window_bgra(
            &mut self,
            window_id: u64,
            rect_override: Option<CaptureRect>,
        ) -> super::R<super::WindowCaptureFrame> {
            use super::{WindowCaptureFrame, WindowCaptureMethod as M};
            let attr = x11::safe_XGetWindowAttributes(self.display, window_id as x11::H)
                .ok_or_else(|| format!("X11 window {window_id} is unavailable"))?;
            if attr.width < 2 || attr.height < 2 {
                return Err(format!("X11 window {window_id} is unavailable"));
            }
            let (wx, wy, _) = x11::safe_XTranslateCoordinates(
                self.display,
                window_id as x11::H,
                self.root,
                0,
                0,
            )
            .unwrap_or((attr.x, attr.y, 0));
            let win_rect = rect_override.unwrap_or_else(|| {
                CaptureRect::new(wx, wy, attr.width as u32, attr.height as u32).even()
            });
            let try_composite = || -> super::R<(usize, usize, Vec<u8>, i32, i32)> {
                let sub_x = (win_rect.x - wx).max(0);
                let sub_y = (win_rect.y - wy).max(0);
                let max_w = (attr.width - sub_x).max(0) as u32;
                let max_h = (attr.height - sub_y).max(0) as u32;
                let w = win_rect.width.min(max_w) & !1;
                let h = win_rect.height.min(max_h) & !1;
                if w < 2 || h < 2 {
                    return Err("X11 window capture rectangle collapsed below 2x2".into());
                }
                let bgra = x11::safe_XCompositeCaptureWindowBgra(
                    self.display,
                    window_id as x11::H,
                    sub_x,
                    sub_y,
                    w,
                    h,
                )?;
                Ok((w as usize, h as usize, bgra, wx + sub_x, wy + sub_y))
            };

            let prefer_composite = matches!(self.options.method, M::Auto | M::X11Composite);
            let (w, h, mut bgra, origin_x, origin_y, method_used, fallback_reason) =
                if prefer_composite {
                    match try_composite() {
                        Ok((w, h, bgra, ox, oy)) => {
                            (w, h, bgra, ox, oy, M::X11Composite, None)
                        }
                        Err(err) => {
                            let (w, h, bgra) =
                                capture_region_on_display(self.display, self.root, win_rect)?;
                            let reason = if self.options.method == M::X11Composite {
                                Some(format!(
                                    "requested 'x11_composite' unavailable ({err}); fell back to 'x11_ximage'"
                                ))
                            } else {
                                None
                            };
                            (
                                w,
                                h,
                                bgra,
                                win_rect.x.max(self.bounds.x),
                                win_rect.y.max(self.bounds.y),
                                M::X11XImage,
                                reason,
                            )
                        }
                    }
                } else {
                    let (w, h, bgra) =
                        capture_region_on_display(self.display, self.root, win_rect)?;
                    let reason = if self.options.method != M::X11XImage {
                        Some(format!(
                            "requested '{}' unavailable on X11; fell back to 'x11_ximage'",
                            self.options.method.as_str()
                        ))
                    } else {
                        None
                    };
                    (
                        w,
                        h,
                        bgra,
                        win_rect.x.max(self.bounds.x),
                        win_rect.y.max(self.bounds.y),
                        M::X11XImage,
                        reason,
                    )
                };

            if self.options.capture_cursor {
                composite_xfixes_cursor_onto_bgra(
                    self.display,
                    &mut bgra,
                    w,
                    h,
                    origin_x,
                    origin_y,
                );
            }
            Ok(WindowCaptureFrame {
                width: w,
                height: h,
                bgra,
                method_used,
                fallback_reason,
            })
        }
    }

    impl Drop for X11CaptureSession {
        fn drop(&mut self) {
            if !self.display.is_null() {
                x11::safe_XCloseDisplay(self.display);
                self.display = null_mut();
            }
        }
    }

    const X11_SCALE_PERCENT: u32 = 100;

    fn desktop_dpi_x1000(display: x11::P) -> u32 {
        let root = x11::safe_XDefaultRootWindow(display);
        let atom = x11::safe_XInternAtom(display, c"RESOURCE_MANAGER".as_ptr(), 1);
        if atom != 0 && root > 1 {
            if let Some(raw) =
                x11::safe_XGetWindowPropertyRaw(display, root, atom, 0, 16384, false, 0)
            {
                if raw.format == 8 && !raw.data.is_empty() {
                    let end = raw.data.iter().position(|&b| b == 0).unwrap_or(raw.data.len());
                    let text = String::from_utf8_lossy(&raw.data[..end]);
                    if let Some(dpi_x1000) = super::parse_xft_dpi_from_resources(&text) {
                        return dpi_x1000;
                    }
                }
            }
        }
        96_000
    }

    static X11_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Read the active X11 desktop density (`Xft.dpi` in milli-DPI), or `None`
    /// when no X11 display is reachable.
    pub fn current_desktop_dpi_x1000() -> Option<u32> {
        let _guard = X11_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let display = open_display_resilient();
        if display.is_null() {
            return None;
        }
        let dpi = desktop_dpi_x1000(display);
        x11::safe_XCloseDisplay(display);
        Some(dpi)
    }

    /// Enumerate displays through pure-Rust X11/RandR wire queries.
    pub fn enumerate_monitors() -> Vec<MonitorInfo> {
        let _guard = X11_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let display = open_display_resilient();
        if display.is_null() {
            return Vec::new();
        }
        let found = enumerate_monitors_open(display);
        x11::safe_XCloseDisplay(display);
        found
    }

    fn enumerate_monitors_xrandr(
        display: x11::P,
        dpi_x1000: u32,
        scale_percent: u32,
    ) -> Vec<MonitorInfo> {
        let root = x11::safe_XDefaultRootWindow(display);
        let screen = x11::safe_XDefaultScreen(display);
        let (rx, ry, rw, rh) = match x11::safe_XGetWindowAttributes(display, root) {
            Some(attr) if attr.width > 0 && attr.height > 0 => {
                (attr.x, attr.y, attr.width as u32, attr.height as u32)
            }
            _ => (
                0,
                0,
                x11::safe_XDisplayWidth(display, screen).max(2) as u32,
                x11::safe_XDisplayHeight(display, screen).max(2) as u32,
            ),
        };
        let records = x11::safe_XRRGetMonitors(display, root, true);
        if records.is_empty() {
            return Vec::new();
        }
        let backed_rects: Vec<CaptureRect> = records
            .iter()
            .filter(|r| r.noutput > 0 && r.width > 0 && r.height > 0)
            .map(|r| {
                CaptureRect::new(
                    i32::from(r.x),
                    i32::from(r.y),
                    u32::from(r.width),
                    u32::from(r.height),
                )
            })
            .collect();
        let root_bounds = super::x11_root_framebuffer_bounds(&backed_rects, (rx, ry), rw, rh);

        struct RawEntry {
            tier: u8,
            raw_name: String,
            bounds: CaptureRect,
            primary: bool,
        }
        let mut entries = Vec::with_capacity(records.len());
        for record in &records {
            let width = u32::from(record.width).max(2);
            let height = u32::from(record.height).max(2);
            let raw_name = x11::safe_XGetAtomName(display, record.name_atom).unwrap_or_default();
            let bounds = CaptureRect::new(i32::from(record.x), i32::from(record.y), width, height);
            let on_root = bounds.intersection(&root_bounds).is_some();
            let has_output = record.noutput > 0;
            let primary = record.primary;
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

    pub fn enumerate_monitors_and_windows() -> (Vec<MonitorInfo>, Vec<WindowInfo>) {
        let _guard = X11_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let display = open_display_resilient();
        if display.is_null() {
            return (Vec::new(), Vec::new());
        }
        let root = x11::safe_XDefaultRootWindow(display);
        let monitors = enumerate_monitors_open(display);
        let clients_atom = atom(display, "_NET_CLIENT_LIST");
        let mut found = Vec::new();
        if let Some(raw) =
            x11::safe_XGetWindowPropertyRaw(display, root, clients_atom, 0, 4096, false, 33)
        {
            if raw.kind == 33 && raw.format == 32 {
                for chunk in raw.data.chunks_exact(4) {
                    let window = u64::from(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                    if let Some(window_info) = read_window(display, root, window, &monitors) {
                        found.push(window_info);
                    }
                }
            }
        }
        x11::safe_XCloseDisplay(display);
        (monitors, found)
    }

    pub fn enumerate_windows() -> Vec<WindowInfo> {
        enumerate_monitors_and_windows().1
    }

    fn enumerate_monitors_open(display: x11::P) -> Vec<MonitorInfo> {
        let dpi_x1000 = desktop_dpi_x1000(display);
        let found = enumerate_monitors_xrandr(display, dpi_x1000, X11_SCALE_PERCENT);
        if !found.is_empty() {
            return found;
        }
        let screen = x11::safe_XDefaultScreen(display);
        let width = x11::safe_XDisplayWidth(display, screen).max(2) as u32;
        let height = x11::safe_XDisplayHeight(display, screen).max(2) as u32;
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

    fn atom(display: x11::P, name: &str) -> x11::H {
        let Ok(cname) = std::ffi::CString::new(name) else {
            return 0;
        };
        x11::safe_XInternAtom(display, cname.as_ptr(), 0)
    }

    fn read_window(
        display: x11::P,
        root: x11::H,
        window: u64,
        monitors: &[MonitorInfo],
    ) -> Option<WindowInfo> {
        let attributes = x11::safe_XGetWindowAttributes(display, window as x11::H)?;
        if attributes.map_state != 2 {
            return None;
        }
        let title_atom = atom(display, "_NET_WM_NAME");
        let utf8_atom = atom(display, "UTF8_STRING");
        let named = x11::safe_XGetWindowPropertyRaw(
            display,
            window as x11::H,
            title_atom,
            0,
            1024,
            false,
            utf8_atom,
        )
        .and_then(|r| String::from_utf8(r.data).ok())
        .filter(|t| !t.is_empty());
        let title = named
            .or_else(|| {
                let wm_name_atom = atom(display, "WM_NAME");
                x11::safe_XGetWindowPropertyRaw(
                    display,
                    window as x11::H,
                    wm_name_atom,
                    0,
                    1024,
                    false,
                    31,
                )
                .and_then(|r| String::from_utf8(r.data).ok())
                .filter(|t| !t.is_empty())
            })
            .unwrap_or_else(|| format!("Window {window}"));
        let pid_atom = atom(display, "_NET_WM_PID");
        let pid = x11::safe_XGetWindowPropertyRaw(
            display,
            window as x11::H,
            pid_atom,
            0,
            1,
            false,
            6, // XA_CARDINAL
        )
        .and_then(|r| {
            r.data
                .get(..4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
        .unwrap_or(0);
        let (origin_x, origin_y, _) =
            x11::safe_XTranslateCoordinates(display, window as x11::H, root, 0, 0)?;
        let raw_bounds = CaptureRect::new(
            origin_x,
            origin_y,
            attributes.width.max(0) as u32,
            attributes.height.max(0) as u32,
        );
        let screen = x11::safe_XDefaultScreen(display);
        let fallback_rect = CaptureRect::new(
            0,
            0,
            x11::safe_XDisplayWidth(display, screen).max(0) as u32,
            x11::safe_XDisplayHeight(display, screen).max(0) as u32,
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

    fn capture_region_on_display(
        display: x11::P,
        root: x11::H,
        rect: CaptureRect,
    ) -> super::R<(usize, usize, Vec<u8>)> {
        let root_bounds = query_root_framebuffer_bounds(display, root);
        if let Some((clamped, draw_x, draw_y)) =
            super::x11_root_capture_rect_in_bounds(rect, root_bounds)
        {
            let width = clamped.width as usize;
            let height = clamped.height as usize;
            if let Some(bgra) = x11::safe_read_drawable_bgra(
                display,
                root,
                draw_x,
                draw_y,
                clamped.width,
                clamped.height,
            ) {
                return Ok((width, height, bgra));
            }
            let mut out = vec![0u8; width * height * 4];
            for px in out.chunks_exact_mut(4) {
                px[3] = 0xFF;
            }
            let blitted =
                composite_xwayland_tree(display, root, root as u64, clamped, &mut out, 0);
            if blitted == 0 {
                return Err("X11 GetImage returned no readable pixels".to_string());
            }
            return Ok((width, height, out));
        }

        let probe_w = root_bounds.width.clamp(1, 2);
        let probe_h = root_bounds.height.clamp(1, 2);
        if x11::safe_read_drawable_bgra(display, root, 0, 0, probe_w, probe_h).is_none() {
            let monitors = enumerate_monitors_open(display);
            let virtual_bounds = super::virtual_desktop_bounds(&monitors, root_bounds);
            if let Some(clamped) = super::clamp_rect_to_screen(rect, virtual_bounds) {
                let width = clamped.width as usize;
                let height = clamped.height as usize;
                let mut out = vec![0u8; width * height * 4];
                for px in out.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
                let blitted =
                    composite_xwayland_tree(display, root, root as u64, clamped, &mut out, 0);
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

    pub fn capture_region_bgra(rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
        let mut session = X11CaptureSession::open()?;
        session.capture_region_bgra(rect)
    }

    fn composite_xwayland_tree(
        display: x11::P,
        root: x11::H,
        parent: u64,
        target: CaptureRect,
        out: &mut [u8],
        depth: usize,
    ) -> usize {
        if depth > 2 {
            return 0;
        }
        let Some(children) = x11::safe_XQueryTree(display, parent as x11::H) else {
            return 0;
        };
        let target_w = target.width as usize;
        let mut count = 0usize;
        for win in children {
            let Some(attr) = x11::safe_XGetWindowAttributes(display, win as x11::H) else {
                continue;
            };
            if attr.map_state != 2 || attr.class != 1 || attr.width < 2 || attr.height < 2 {
                continue;
            }
            if let Some((wx, wy, _)) =
                x11::safe_XTranslateCoordinates(display, win as x11::H, root, 0, 0)
            {
                let win_rect = CaptureRect::new(wx, wy, attr.width as u32, attr.height as u32);
                if let Some(inter) = win_rect.intersection(&target) {
                    if inter.width >= 1 && inter.height >= 1 {
                        let sub_x = inter.x - wx;
                        let sub_y = inter.y - wy;
                        if let Some(bgra) = x11::safe_read_drawable_bgra(
                            display,
                            win as x11::H,
                            sub_x,
                            sub_y,
                            inter.width,
                            inter.height,
                        ) {
                            let dst_x = (inter.x - target.x) as usize;
                            let dst_y = (inter.y - target.y) as usize;
                            let w = inter.width as usize;
                            let h = inter.height as usize;
                            for row in 0..h {
                                let src_off = row * w * 4;
                                let dst_off = ((dst_y + row) * target_w + dst_x) * 4;
                                out[dst_off..dst_off + w * 4]
                                    .copy_from_slice(&bgra[src_off..src_off + w * 4]);
                            }
                            count += 1;
                        }
                    }
                }
            }
            count += composite_xwayland_tree(display, root, win, target, out, depth + 1);
        }
        count
    }

    /// Linux keep-awake is a no-op here; the caller still gets a true answer so
    /// the engine does not disable the feature on desktops that idle on their own.
    pub fn set_keep_awake(_enable: bool) -> bool {
        true
    }

    /// Probe for Linux `/dev/sdi*` device nodes.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        super::sdi_devices_under(std::path::Path::new("/dev"))
    }

    /// Query the executable filename for a running Linux process via `/proc/<pid>/exe` or `/proc/<pid>/comm`.
    pub fn process_name_for_pid(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        if let Ok(exe) = std::fs::read_link(format!("/proc/{pid}/exe")) {
            if let Some(name) = exe.file_name().and_then(|s| s.to_str()) {
                let cleaned = name.strip_suffix(" (deleted)").unwrap_or(name).trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_owned());
                }
            }
        }
        std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    }

    /// Enumerate V4L2 camera nodes under /dev.
    pub fn list_cameras() -> Vec<super::CameraInfo> {
        super::camera_devices_under(std::path::Path::new("/dev"))
    }

    // The in-house window observer on X11 selects the structure and property
    // events of one target window and reads them back as they arrive.
    const STRUCTURE_NOTIFY_MASK: x11::H = 1 << 17;
    const PROPERTY_CHANGE_MASK: x11::H = 1 << 21;
    /// A window is treated as fullscreen when it covers its display to within
    /// this many pixels on every side, or when the window manager published
    /// the fullscreen state for it.
    const FULLSCREEN_SLACK: i32 = 8;

    /// Read one client window's identity and live state. `None` when the
    /// identifier is no longer a window the server recognises.
    fn read_game_target(
        display: x11::P,
        root: x11::H,
        window: u64,
        monitors: &[MonitorInfo],
        focused_window: u64,
    ) -> Option<super::GameTarget> {
        let attributes = x11::safe_XGetWindowAttributes(display, window as x11::H)?;
        let title_atom = atom(display, "_NET_WM_NAME");
        let utf8_atom = atom(display, "UTF8_STRING");
        let named = x11::safe_XGetWindowPropertyRaw(
            display,
            window as x11::H,
            title_atom,
            0,
            1024,
            false,
            utf8_atom,
        )
        .and_then(|raw| String::from_utf8(raw.data).ok())
        .filter(|title| !title.is_empty());
        let title = named.or_else(|| {
            let wm_name_atom = atom(display, "WM_NAME");
            x11::safe_XGetWindowPropertyRaw(
                display,
                window as x11::H,
                wm_name_atom,
                0,
                1024,
                false,
                31,
            )
            .and_then(|raw| String::from_utf8(raw.data).ok())
            .filter(|title| !title.is_empty())
        });
        let class_atom = atom(display, "WM_CLASS");
        let class = x11::safe_XGetWindowPropertyRaw(
            display,
            window as x11::H,
            class_atom,
            0,
            1024,
            false,
            31,
        )
        .map(|raw| {
            // WM_CLASS carries a NUL-separated instance and class name; the
            // class name is the one a desktop entry or a launcher uses.
            let mut parts = raw.data.split(|&byte| byte == 0);
            let instance = parts.next().unwrap_or_default();
            let class = parts
                .find(|part| !part.is_empty())
                .unwrap_or(instance);
            String::from_utf8_lossy(class).into_owned()
        })
        .unwrap_or_default();
        let pid_atom = atom(display, "_NET_WM_PID");
        let pid = x11::safe_XGetWindowPropertyRaw(
            display,
            window as x11::H,
            pid_atom,
            0,
            1,
            false,
            6,
        )
        .and_then(|raw| {
            raw.data
                .get(..4)
                .map(|byte| u32::from_le_bytes([byte[0], byte[1], byte[2], byte[3]]))
        })
        .filter(|&pid| pid > 0);
        let (origin_x, origin_y, _) =
            x11::safe_XTranslateCoordinates(display, window as x11::H, root, 0, 0)?;
        let bounds = CaptureRect::new(
            origin_x,
            origin_y,
            attributes.width.max(0) as u32,
            attributes.height.max(0) as u32,
        );
        if bounds.width < 2 || bounds.height < 2 {
            return None;
        }
        let screen = x11::safe_XDefaultScreen(display);
        let fallback = CaptureRect::new(
            0,
            0,
            x11::safe_XDisplayWidth(display, screen).max(0) as u32,
            x11::safe_XDisplayHeight(display, screen).max(0) as u32,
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
    fn open_and_focus() -> Option<(x11::P, x11::H, u64)> {
        let display = open_display_resilient();
        if display.is_null() {
            return None;
        }
        let root = x11::safe_XDefaultRootWindow(display);
        let mut focused: x11::H = 0;
        let mut revert = 0i32;
        let focused = if x11::safe_XGetInputFocus(display, &mut focused, &mut revert) != 0 {
            focused as u64
        } else {
            0
        };
        Some((display, root, focused))
    }

    pub fn game_targets() -> Vec<super::GameTarget> {
        let Some((display, root, focused)) = open_and_focus() else {
            return Vec::new();
        };
        let monitors = enumerate_monitors_open(display);
        let clients_atom = atom(display, "_NET_CLIENT_LIST");
        let mut found = Vec::new();
        if let Some(raw) =
            x11::safe_XGetWindowPropertyRaw(display, root, clients_atom, 0, 4096, false, 33)
        {
            if raw.kind == 33 && raw.format == 32 {
                for chunk in raw.data.chunks_exact(4) {
                    let window = u64::from(u32::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3],
                    ]));
                    if let Some(target) =
                        read_game_target(display, root, window, &monitors, focused)
                    {
                        found.push(target);
                    }
                }
            }
        }
        if found.is_empty() {
            // A bare X server (such as Xvfb without an EWMH window manager)
            // carries no `_NET_CLIENT_LIST`, so inspect top-level viewable
            // InputOutput client windows via `QueryTree`.
            if let Some(children) = x11::safe_XQueryTree(display, root) {
                for window in children {
                    let Some(attrs) = x11::safe_XGetWindowAttributes(display, window as x11::H)
                    else {
                        continue;
                    };
                    if attrs.map_state != 2
                        || attrs.class != 1
                        || attrs.override_redirect
                        || attrs.width < 32
                        || attrs.height < 32
                    {
                        continue;
                    }
                    if let Some(target) =
                        read_game_target(display, root, window, &monitors, focused)
                    {
                        found.push(target);
                    }
                }
            }
        }
        x11::safe_XCloseDisplay(display);
        found
    }

    pub fn game_target(id: &str) -> Option<super::GameTarget> {
        let window: u64 = id.parse().ok()?;
        let (display, root, focused) = open_and_focus()?;
        let monitors = enumerate_monitors_open(display);
        let target = read_game_target(display, root, window, &monitors, focused);
        x11::safe_XCloseDisplay(display);
        target
    }

    pub fn observe_window(id: &str) -> super::R<super::WindowObserver> {
        let window: u64 = id.parse().map_err(|_| format!("Unknown window '{id}'"))?;
        let (display, root, focused) = open_and_focus().ok_or("No X display is reachable")?;
        let monitors = enumerate_monitors_open(display);
        let Some(state) = read_game_target(display, root, window, &monitors, focused) else {
            x11::safe_XCloseDisplay(display);
            return Err(format!("Window '{id}' is gone"));
        };
        x11::safe_XSelectInput(
            display,
            window as x11::H,
            STRUCTURE_NOTIFY_MASK | PROPERTY_CHANGE_MASK,
        );
        x11::safe_XFlush(display);
        Ok(super::WindowObserver {
            id: id.to_owned(),
            last: state,
            display,
        })
    }

    pub fn release_observer(display: &mut x11::P) {
        if (*display).is_null() {
            return;
        }
        x11::safe_XCloseDisplay(*display);
        *display = null_mut();
    }

    pub fn pointer_position() -> Option<(i32, i32)> {
        let display = open_display_resilient();
        if display.is_null() {
            return None;
        }
        let root = x11::safe_XDefaultRootWindow(display);
        let pos = x11::safe_XQueryPointer(display, root);
        x11::safe_XCloseDisplay(display);
        pos
    }

    /// Report what the in-house observer saw, then diff a fresh read of the
    /// desktop so a change either path missed still surfaces.
    pub fn observer_delta(
        display: &mut x11::P,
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
        let window: u64 = id.parse().unwrap_or(0);
        if window == 0 || (*display).is_null() {
            return change;
        }
        let reported = x11::safe_XDrainWindowNotify(*display, window);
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

/// Enumerate displays and visible top-level windows together in one platform
/// query pass so callers do not open redundant display server connections.
pub fn enumerate_monitors_and_windows() -> (Vec<MonitorInfo>, Vec<WindowInfo>) {
    #[cfg(windows)]
    {
        platform::enumerate_monitors_and_windows()
    }
    #[cfg(target_os = "linux")]
    {
        platform::enumerate_monitors_and_windows()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        (Vec::new(), Vec::new())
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

/// Grab one virtual-screen region using the chosen `WindowCaptureMethod` and
/// `capture_cursor` option, returning the captured BGRA frame and actual method used.
pub fn capture_region_bgra_with_options(
    rect: CaptureRect,
    options: WindowCaptureOptions,
) -> R<WindowCaptureFrame> {
    #[cfg(windows)]
    {
        crate::capture_win::capture_region_bgra_with_options(rect, options)
    }
    #[cfg(target_os = "linux")]
    {
        let mut session = LinuxDisplaySession::open_with_options(options)?;
        let (width, height, bgra) = session.capture_region_bgra(rect)?;
        Ok(WindowCaptureFrame {
            width,
            height,
            bgra,
            method_used: session.method_used(),
            fallback_reason: session.fallback_reason().map(str::to_owned),
        })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (rect, options);
        Err("no screen capture path on this platform".to_string())
    }
}

/// Grab one top-level window (by OS window identifier / HWND) using the chosen
/// `WindowCaptureMethod` and `capture_cursor` option, returning the captured BGRA
/// frame and actual method used.
pub fn capture_window_bgra_with_options(
    window_id: u64,
    rect_override: Option<CaptureRect>,
    options: WindowCaptureOptions,
) -> R<WindowCaptureFrame> {
    #[cfg(windows)]
    {
        let hwnd = window_id as crate::capture_win::H;
        if hwnd <= 0 {
            return Err("Window capture requires a positive HWND".into());
        }
        let target = rect_override
            .or_else(|| crate::capture_win::window_bounds(hwnd))
            .ok_or_else(|| format!("Window {window_id} has no readable bounds"))?
            .even();
        if target.width < 2 || target.height < 2 {
            return Err(format!(
                "Window {window_id} bounds {}x{} are too small to capture",
                target.width, target.height
            ));
        }
        let w = target.width as usize;
        let h = target.height as usize;
        let mut bgra = vec![0u8; w * h * 4];
        let (method_used, fallback_reason) = crate::capture_win::capture_window_bgra_with_options(
            hwnd,
            w as i32,
            h as i32,
            &mut bgra,
            options,
        )?;
        Ok(WindowCaptureFrame {
            width: w,
            height: h,
            bgra,
            method_used,
            fallback_reason,
        })
    }
    #[cfg(target_os = "linux")]
    {
        if matches!(
            options.method,
            WindowCaptureMethod::WaylandPipeWire | WindowCaptureMethod::Auto
        ) && crate::wayland_pipewire::is_wayland_session()
        {
            if let Ok(mut pw) =
                crate::wayland_pipewire::WaylandPipeWireSession::open_with_cursor(
                    options.capture_cursor,
                )
            {
                let rect = rect_override.unwrap_or_else(|| pw.bounds()).even();
                let (width, height, bgra) = pw.capture_region_bgra(rect)?;
                return Ok(WindowCaptureFrame {
                    width,
                    height,
                    bgra,
                    method_used: WindowCaptureMethod::WaylandPipeWire,
                    fallback_reason: None,
                });
            }
        }
        let mut session = platform::X11CaptureSession::open_with_options(options)?;
        session.capture_window_bgra(window_id, rect_override)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (window_id, rect_override, options);
        Err("no window capture path on this platform".to_string())
    }
}

#[cfg(windows)]
pub use platform::open_capture_device;

/// Persistent screen capture session for multi-frame Linux X11 recordings.
#[cfg(target_os = "linux")]
pub use platform::X11CaptureSession;

/// Unified Linux persistent display capture session: prefers pure-Rust Wayland
/// capture (`zwlr_screencopy_manager_v1` / `xdg-desktop-portal` + PipeWire
/// socket wire protocol) when running under Wayland, and falls back seamlessly
/// to `X11CaptureSession`, honoring `WindowCaptureMethod` and `capture_cursor`.
#[cfg(target_os = "linux")]
pub enum LinuxDisplaySession {
    WaylandPipeWire {
        session: crate::wayland_pipewire::WaylandPipeWireSession,
        fallback_reason: Option<String>,
    },
    X11 {
        session: platform::X11CaptureSession,
        method_used: WindowCaptureMethod,
        fallback_reason: Option<String>,
    },
}

#[cfg(target_os = "linux")]
impl LinuxDisplaySession {
    pub fn open() -> R<Self> {
        Self::open_with_options(WindowCaptureOptions::default())
    }

    pub fn open_with_options(options: WindowCaptureOptions) -> R<Self> {
        let want_wayland = match options.method {
            WindowCaptureMethod::WaylandPipeWire => true,
            WindowCaptureMethod::Auto => crate::wayland_pipewire::is_wayland_session(),
            _ => false,
        };
        let mut fallback_reason = None;
        if want_wayland {
            match crate::wayland_pipewire::WaylandPipeWireSession::open_with_cursor(
                options.capture_cursor,
            ) {
                Ok(session) => {
                    return Ok(Self::WaylandPipeWire {
                        session,
                        fallback_reason: None,
                    });
                }
                Err(err) => {
                    if options.method == WindowCaptureMethod::WaylandPipeWire {
                        fallback_reason = Some(format!(
                            "requested 'wayland_pipewire' unavailable ({err}); fell back to 'x11_ximage'"
                        ));
                    }
                }
            }
        } else if !matches!(
            options.method,
            WindowCaptureMethod::Auto
                | WindowCaptureMethod::X11XImage
                | WindowCaptureMethod::X11Composite
        ) {
            fallback_reason = Some(format!(
                "requested '{}' is not native on Linux; fell back to 'x11_ximage'",
                options.method.as_str()
            ));
        }
        let session = platform::X11CaptureSession::open_with_options(options)?;
        // Display/region capture on X11 always reads the root drawable via
        // XGetImage (`X11XImage`); `X11Composite` only applies to window
        // targets (handled by `capture_window_bgra`). Never claim `X11Composite`
        // for a display-region session.
        let (resolved_method, target_fallback) = options.method.resolve_for_target(false);
        let method_used = match resolved_method {
            WindowCaptureMethod::X11XImage => WindowCaptureMethod::X11XImage,
            _ => WindowCaptureMethod::X11XImage,
        };
        let fallback_reason = fallback_reason.or(target_fallback);
        Ok(Self::X11 {
            session,
            method_used,
            fallback_reason,
        })
    }

    pub fn method_used(&self) -> WindowCaptureMethod {
        match self {
            Self::WaylandPipeWire { .. } => WindowCaptureMethod::WaylandPipeWire,
            Self::X11 { method_used, .. } => *method_used,
        }
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::WaylandPipeWire { fallback_reason, .. } => fallback_reason.as_deref(),
            Self::X11 { fallback_reason, .. } => fallback_reason.as_deref(),
        }
    }

    pub fn backend_label(&self) -> &'static str {
        match self {
            Self::WaylandPipeWire { .. } => "Wayland PipeWire ScreenCast",
            Self::X11 { .. } => "X11",
        }
    }

    pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> R<(usize, usize, Vec<u8>)> {
        match self {
            Self::WaylandPipeWire { session, .. } => session.capture_region_bgra(rect),
            Self::X11 { session, .. } => session.capture_region_bgra(rect),
        }
    }

    pub fn capture_window_bgra(
        &mut self,
        window_id: u64,
        rect_override: Option<CaptureRect>,
    ) -> R<WindowCaptureFrame> {
        match self {
            Self::WaylandPipeWire { session, fallback_reason } => {
                let rect = rect_override.unwrap_or_else(|| session.bounds()).even();
                let (width, height, bgra) = session.capture_region_bgra(rect)?;
                Ok(WindowCaptureFrame {
                    width,
                    height,
                    bgra,
                    method_used: WindowCaptureMethod::WaylandPipeWire,
                    fallback_reason: fallback_reason.clone(),
                })
            }
            Self::X11 { session, .. } => session.capture_window_bgra(window_id, rect_override),
        }
    }

    pub fn bounds(&self) -> CaptureRect {
        match self {
            Self::WaylandPipeWire { session, .. } => session.bounds(),
            Self::X11 { session, .. } => session.bounds(),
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

/// Probe for broadcast SDI devices on this host.
pub fn probe_sdi_devices() -> Vec<SdiDevice> {
    #[cfg(windows)]
    {
        platform::probe_sdi_devices()
    }
    #[cfg(target_os = "linux")]
    {
        probe_sdi_endpoints()
            .into_iter()
            .map(|ep| ep.device)
            .collect()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Finalize `key_fill` capability across a set of probed live SDI endpoints:
/// key/fill is supported only when an endpoint natively carries an alpha pixel
/// format OR at least two live SDI video capture endpoints exist for dual-link
/// fill + key pairing. Never fabricates capability on a lone non-alpha endpoint.
pub fn finalize_sdi_endpoint_key_fill(endpoints: &mut [SdiEndpoint], alpha_flags: &[bool]) {
    let live_video_count = endpoints
        .iter()
        .filter(|ep| ep.live_capture_supported && ep.video_device.is_some())
        .count();
    let dual_link_available = live_video_count >= 2;
    for (idx, ep) in endpoints.iter_mut().enumerate() {
        if ep.live_capture_supported {
            let has_alpha = alpha_flags.get(idx).copied().unwrap_or(false);
            ep.device.key_fill = has_alpha || dual_link_available;
        } else {
            ep.device.key_fill = false;
        }
    }
}

/// Probe OS-level SDI capture endpoints (live OS media capture / V4L2 handles
/// paired with embedded audio endpoints) and query real device capabilities
/// rather than hardcoding capability flags.
pub fn probe_sdi_endpoints() -> Vec<SdiEndpoint> {
    let mut endpoints = Vec::new();
    let mut alpha_flags = Vec::new();
    let cameras = list_cameras();
    let audio_devices: Vec<CameraInfo> = cameras
        .iter()
        .filter(|c| c.kind == DeviceKind::Microphone)
        .cloned()
        .collect();

    #[cfg(windows)]
    {
        for cam in cameras.iter().filter(|c| c.kind == DeviceKind::Camera) {
            let name_match = classify_sdi_vendor(&cam.name).is_some();
            // Skip probing virtual cameras; for real cameras, inspect native
            // OS media capture types when name matches SDI or when
            // checking for broadcast v210/HDYC SDI hardware.
            let lower = cam.name.to_ascii_lowercase();
            if lower.contains("virtual") || lower.contains("loopback") {
                continue;
            }
            let queried = platform::query_mf_sdi_capabilities(cam);
            let is_sdi = name_match
                || queried
                    .as_ref()
                    .is_some_and(|q| q.has_sdi_broadcast_fourcc);
            if is_sdi {
                let audio = pair_sdi_audio_device(cam, &audio_devices);
                let idx = endpoints.len();
                let (supported_pixel_formats, supports_10bit, supports_alpha, timecode_in, cap_src) =
                    match queried {
                        Some(q) => (
                            q.supported_pixel_formats,
                            q.supports_10bit,
                            q.supports_alpha_format,
                            q.timecode_in,
                            "media_foundation_media_types",
                        ),
                        None => (Vec::new(), false, false, false, "media_foundation_unqueried"),
                    };
                endpoints.push(SdiEndpoint {
                    id: format!("sdi:{idx}"),
                    device: SdiDevice {
                        vendor: "SDI".to_owned(),
                        model: cam.name.clone(),
                        timecode_in,
                        timecode_out: false,
                        key_fill: supports_alpha,
                    },
                    video_device: Some(cam.clone()),
                    audio_device: audio,
                    node_path: None,
                    transport_kind: "media_foundation",
                    supports_10bit,
                    supported_pixel_formats,
                    live_capture_supported: true,
                    capability_source: cap_src,
                });
                alpha_flags.push(supports_alpha);
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for cam in cameras.iter().filter(|c| c.kind == DeviceKind::Camera) {
            let sys_name = std::fs::read_to_string(format!(
                "/sys/class/video4linux/video{}/name",
                cam.index
            ))
            .ok()
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
            let name_match = classify_sdi_vendor(&sys_name).is_some();
            if let Ok(v4l2_caps) = crate::v4l2_sdi::probe_v4l2_device(&cam.name, name_match) {
                if v4l2_caps.is_sdi_capable {
                    let idx = endpoints.len();
                    let model = if !v4l2_caps.card.is_empty() {
                        v4l2_caps.card.clone()
                    } else if !sys_name.is_empty() {
                        sys_name
                    } else {
                        cam.name.clone()
                    };
                    endpoints.push(SdiEndpoint {
                        id: format!("sdi:{idx}"),
                        device: SdiDevice {
                            vendor: "SDI".to_owned(),
                            model,
                            timecode_in: v4l2_caps.timecode_in,
                            timecode_out: v4l2_caps.timecode_out,
                            key_fill: v4l2_caps.supports_alpha_format,
                        },
                        video_device: Some(cam.clone()),
                        audio_device: None,
                        node_path: Some(cam.name.clone()),
                        transport_kind: "v4l2",
                        supports_10bit: v4l2_caps.supports_10bit,
                        supported_pixel_formats: v4l2_caps.supported_pixel_formats,
                        live_capture_supported: v4l2_caps.supports_capture,
                        capability_source: "v4l2_ioctl",
                    });
                    alpha_flags.push(v4l2_caps.supports_alpha_format);
                }
            }
        }

        // Include any unattached Linux `/dev/sdi*` driver nodes honestly as
        // driver-only unverified endpoints without fabricating capabilities.
        for dev in platform::probe_sdi_devices() {
            let already = endpoints
                .iter()
                .any(|ep| ep.device.model.eq_ignore_ascii_case(&dev.model));
            if !already {
                let idx = endpoints.len();
                endpoints.push(SdiEndpoint {
                    id: format!("sdi:{idx}"),
                    device: dev,
                    video_device: None,
                    audio_device: None,
                    node_path: None,
                    transport_kind: "driver_only",
                    supports_10bit: false,
                    supported_pixel_formats: Vec::new(),
                    live_capture_supported: false,
                    capability_source: "driver_node_unverified",
                });
                alpha_flags.push(false);
            }
        }
    }

    finalize_sdi_endpoint_key_fill(&mut endpoints, &alpha_flags);
    let _ = audio_devices;
    endpoints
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

/// Query the owning executable filename (e.g. `"game.exe"` on Windows or
/// process basename on Linux) for a given process ID, or `None` if unavailable.
pub fn process_name_for_pid(pid: u32) -> Option<String> {
    #[cfg(windows)]
    {
        platform::process_name_for_pid(pid)
    }
    #[cfg(target_os = "linux")]
    {
        platform::process_name_for_pid(pid)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = pid;
        None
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

/// A video capture device the engine can open: a UVC webcam, an HDMI or USB
/// capture card, or a composite or S-video grabber.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CaptureDeviceInfo {
    pub index: u32,
    pub name: String,
    pub path: String,
    pub driver: String,
    pub card: String,
    pub bus: String,
}

/// One frame rate a device reports for a frame size. A discrete rate carries
/// its numerator and denominator; a stepwise device reports a range instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFrameRate {
    pub numerator: u32,
    pub denominator: u32,
    pub stepwise: bool,
    pub minimum: (u32, u32),
    pub maximum: (u32, u32),
    pub step: (u32, u32),
}

impl DeviceFrameRate {
    /// The rate in whole frames per second, or zero when the device reports a
    /// rate below one frame per second or a range instead of one rate.
    pub fn frames_per_second(&self) -> u32 {
        if self.denominator == 0 {
            return 0;
        }
        self.numerator / self.denominator.max(1)
    }
}

/// The pixel formats the operating system capture interfaces name, carried as
/// four-character codes.
pub mod fourcc {
    pub const YUYV: u32 = 0x5659_5559;
    pub const UYVY: u32 = 0x5956_5955;
    pub const NV12: u32 = 0x3231_564E;
    pub const NV21: u32 = 0x3132_564E;
    pub const NV16: u32 = 0x3631_564E;
    pub const NV61: u32 = 0x3136_564E;
    pub const YU12: u32 = 0x3231_5559;
    pub const YV12: u32 = 0x3231_5659;
    pub const RGB24: u32 = 0x3342_4752;
    pub const BGR24: u32 = 0x3352_4742;
    pub const RGB32: u32 = 0x3442_4752;
    pub const BGR32: u32 = 0x3452_4742;
    pub const MJPEG: u32 = 0x4750_4A4D;
}

/// One frame size a device reports for a pixel format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFrameSize {
    pub width: u32,
    pub height: u32,
    pub stepwise: bool,
    pub minimum_width: u32,
    pub maximum_width: u32,
    pub step_width: u32,
    pub minimum_height: u32,
    pub maximum_height: u32,
    pub step_height: u32,
    pub rates: Vec<DeviceFrameRate>,
}

/// One pixel format a device exposes, with every frame size and rate it
/// supports for that format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceFormat {
    pub index: u32,
    pub fourcc: u32,
    pub name: String,
    pub sizes: Vec<DeviceFrameSize>,
}

/// One physical or logical input a device routes to the capture stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInput {
    pub index: u32,
    pub name: String,
    pub kind: u32,
    pub status: u32,
}

/// One named entry of a menu control.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceControlMenuEntry {
    pub index: u32,
    pub name: String,
    pub value: i64,
}

/// One camera control a device exposes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceControl {
    pub id: u32,
    pub name: String,
    pub kind: u32,
    pub minimum: i64,
    pub maximum: i64,
    pub step: i64,
    pub default: i64,
    pub value: i64,
    pub flags: u32,
    pub menu: Vec<DeviceControlMenuEntry>,
}

/// Everything a device reports about itself: its pixel formats with the frame
/// sizes and rates each supports, its inputs and its camera controls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub formats: Vec<DeviceFormat>,
    pub inputs: Vec<DeviceInput>,
    pub controls: Vec<DeviceControl>,
}

/// The picture settings one capture session asks the device for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureRequest {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub rate_numerator: u32,
    pub rate_denominator: u32,
    pub input: Option<u32>,
}

/// One captured picture in the pixel format the device delivered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureFrame {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub fourcc: u32,
    pub pts_ms: u64,
    pub data: Vec<u8>,
}

/// List every video capture device the operating system exposes.
pub fn list_capture_devices() -> Vec<CaptureDeviceInfo> {
    capture_runtime::list_devices()
}

/// Read one device's pixel formats, inputs and camera controls.
pub fn device_capabilities(info: &CaptureDeviceInfo) -> R<DeviceCapabilities> {
    capture_runtime::capabilities(info)
}

/// A live capture session on one device.
pub struct CaptureSession {
    runtime: capture_runtime::Session,
}

impl CaptureSession {
    /// Open the device and start delivering pictures in the requested format.
    pub fn open(info: &CaptureDeviceInfo, request: &CaptureRequest) -> R<Self> {
        Ok(Self {
            runtime: capture_runtime::Session::open(info, request)?,
        })
    }

    /// The next picture the device delivered, or `None` when none arrived.
    pub fn read_frame(&mut self) -> R<Option<CaptureFrame>> {
        self.runtime.read_frame()
    }

    /// Write one camera control on the running device.
    pub fn set_control(&mut self, id: u32, value: i64) -> R<()> {
        self.runtime.set_control(id, value)
    }

    /// Read one camera control back from the running device.
    pub fn control_value(&self, id: u32) -> R<i64> {
        self.runtime.control_value(id)
    }

    /// The frame interval the device negotiated, in milliseconds.
    pub fn frame_interval_ms(&self) -> u64 {
        self.runtime.frame_interval_ms()
    }

    /// Stop the stream and release the device.
    pub fn stop(&mut self) {
        self.runtime.stop();
    }
}

impl Drop for CaptureSession {
    fn drop(&mut self) {
        self.runtime.stop();
    }
}

// SAFETY: a session owns its device descriptor, its mmap mappings and its
// buffers outright and no second owner shares them, so handing a session to
// another thread hands the whole capture with it. The capture worker in the
// product crate records on its own thread and stops it through a flag.
unsafe impl Send for CaptureSession {}

/// The video capture device runtime for platforms without one.
#[cfg(not(any(windows, target_os = "linux")))]
mod capture_runtime {
    use super::{
        CaptureDeviceInfo, CaptureFrame, CaptureRequest, DeviceCapabilities, R,
    };

    pub fn list_devices() -> Vec<CaptureDeviceInfo> {
        Vec::new()
    }

    pub fn capabilities(_info: &CaptureDeviceInfo) -> R<DeviceCapabilities> {
        Err("Video capture devices are not exposed on this platform".into())
    }

    pub struct Session;

    impl Session {
        pub fn open(_info: &CaptureDeviceInfo, _request: &CaptureRequest) -> R<Self> {
            Err("Video capture devices are not exposed on this platform".into())
        }
        pub fn read_frame(&mut self) -> R<Option<CaptureFrame>> {
            Ok(None)
        }
        pub fn set_control(&mut self, _id: u32, _value: i64) -> R<()> {
            Err("Video capture devices are not exposed on this platform".into())
        }
        pub fn control_value(&self, _id: u32) -> R<i64> {
            Err("Video capture devices are not exposed on this platform".into())
        }
        pub fn frame_interval_ms(&self) -> u64 {
            0
        }
        pub fn stop(&mut self) {}
    }
}

/// The Linux video capture device runtime, built on the kernel's V4L2
/// interface. Every unsafe block stays in this module.
#[cfg(target_os = "linux")]
mod capture_runtime {
    #![allow(non_snake_case)]
    use super::{
        CaptureDeviceInfo, CaptureFrame, CaptureRequest, DeviceCapabilities, DeviceControl,
        DeviceControlMenuEntry, DeviceFormat, DeviceFrameRate, DeviceFrameSize, DeviceInput, R,
    };
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_int, c_ulong, c_void, CString};
    use std::ptr;
    use std::time::Instant;

    const O_RDWR: c_int = 0o2;
    const O_NONBLOCK: c_int = 0o4000;
    const PROT_READ: c_int = 0o1;
    const PROT_WRITE: c_int = 0o2;
    const MAP_SHARED: c_int = 0o01;
    const POLLIN: i16 = 0x001;

    const V4L2_BUF_TYPE_VIDEO_CAPTURE: u32 = 1;
    const V4L2_MEMORY_MMAP: u32 = 1;
    const V4L2_FIELD_NONE: u32 = 1;
    const V4L2_CAP_VIDEO_CAPTURE: u32 = 0x0000_0001;
    const V4L2_CAP_STREAMING: u32 = 0x0400_0000;
    // linux/videodev2.h numbers both the frame-size and frame-interval type
    // enums DISCRETE = 1, CONTINUOUS = 2, STEPWISE = 3.
    const V4L2_FRMSIZE_TYPE_DISCRETE: u32 = 1;
    const V4L2_FRMSIZE_TYPE_CONTINUOUS: u32 = 2;
    const V4L2_FRMSIZE_TYPE_STEPWISE: u32 = 3;
    const V4L2_FRMIVAL_TYPE_DISCRETE: u32 = 1;
    const V4L2_FRMIVAL_TYPE_CONTINUOUS: u32 = 2;
    const V4L2_FRMIVAL_TYPE_STEPWISE: u32 = 3;
    const V4L2_CTRL_FLAG_NEXT_CTRL: u32 = 0x8000_0000;
    const V4L2_CTRL_TYPE_INTEGER: u32 = 1;
    const V4L2_CTRL_TYPE_BOOLEAN: u32 = 2;
    const V4L2_CTRL_TYPE_MENU: u32 = 3;
    const V4L2_CTRL_TYPE_INTEGER64: u32 = 5;
    const V4L2_CAP_TIMEPERFRAME: u32 = 0x0000_1000;
    const V4L2_MODE_HIGHQUALITY: u32 = 0x0000_0001;

    const VIDIOC_QUERYCAP: c_ulong = 0x8068_5600;
    const VIDIOC_ENUM_FMT: c_ulong = 0xC040_5602;
    const VIDIOC_S_FMT: c_ulong = 0xC0D0_5605;
    const VIDIOC_REQBUFS: c_ulong = 0xC014_5608;
    const VIDIOC_QUERYBUF: c_ulong = 0xC058_5609;
    const VIDIOC_S_PARM: c_ulong = 0xC0CC_5616;
    const VIDIOC_S_CTRL: c_ulong = 0xC008_561C;
    const VIDIOC_G_CTRL: c_ulong = 0xC008_561B;
    const VIDIOC_QBUF: c_ulong = 0xC058_560F;
    const VIDIOC_DQBUF: c_ulong = 0xC058_5611;
    const VIDIOC_STREAMON: c_ulong = 0x4004_5612;
    const VIDIOC_STREAMOFF: c_ulong = 0x4004_5613;
    const VIDIOC_S_INPUT: c_ulong = 0xC004_5627;
    const VIDIOC_QUERYCTRL: c_ulong = 0xC044_5624;
    const VIDIOC_QUERYMENU: c_ulong = 0xC02C_5625;
    const VIDIOC_ENUMINPUT: c_ulong = 0xC050_561A;
    const VIDIOC_ENUM_FRAMESIZES: c_ulong = 0xC02C_564A;
    const VIDIOC_ENUM_FRAMEINTERVALS: c_ulong = 0xC034_564B;

    const BUFFER_COUNT: u32 = 4;

    #[repr(C)]
    #[derive(Default)]
    struct Capability {
        driver: [u8; 16],
        card: [u8; 32],
        bus_info: [u8; 32],
        version: u32,
        capabilities: u32,
        device_caps: u32,
        reserved: [u32; 3],
    }

    #[repr(C)]
    #[derive(Default)]
    struct FrameSize {
        index: u32,
        pixel_format: u32,
        kind: u32,
        values: [u32; 6],
        reserved: [u32; 2],
    }

    #[repr(C)]
    #[derive(Default)]
    struct FrameInterval {
        index: u32,
        pixel_format: u32,
        width: u32,
        height: u32,
        kind: u32,
        values: [u32; 6],
        reserved: [u32; 2],
    }

    #[repr(C)]
    #[derive(Default)]
    struct Input {
        index: u32,
        name: [u8; 32],
        kind: u32,
        audioset: u32,
        tuner: u32,
        standard: u64,
        status: u32,
        capabilities: u32,
        reserved: [u32; 3],
    }

    #[repr(C)]
    #[derive(Default)]
    struct QueryControl {
        id: u32,
        kind: u32,
        name: [u8; 32],
        minimum: i32,
        maximum: i32,
        step: i32,
        default_value: i32,
        flags: u32,
        reserved: [u32; 2],
    }

    #[repr(C, packed)]
    #[derive(Default, Clone, Copy)]
    struct QueryMenu {
        id: u32,
        index: u32,
        payload: [u8; 32],
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Control {
        id: u32,
        value: i32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct PixelFormat {
        width: u32,
        height: u32,
        pixel_format: u32,
        field: u32,
        bytes_per_line: u32,
        size_image: u32,
        color_space: u32,
        priv_: u32,
        flags: u32,
        ycbcr_enc: u32,
        quantization: u32,
        xfer_func: u32,
    }

    #[repr(C)]
    struct Format {
        kind: u32,
        pad: [u8; 4],
        pix: PixelFormat,
        rest: [u8; 152],
    }

    impl Default for Format {
        fn default() -> Self {
            Self {
                kind: 0,
                pad: [0; 4],
                pix: PixelFormat::default(),
                rest: [0; 152],
            }
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct CaptureParameter {
        capability: u32,
        capture_mode: u32,
        time_per_frame_numerator: u32,
        time_per_frame_denominator: u32,
        extended_mode: u32,
        read_buffers: u32,
        reserved: [u32; 4],
    }

    #[repr(C)]
    struct StreamParameter {
        kind: u32,
        capture: CaptureParameter,
        rest: [u8; 160],
    }

    impl Default for StreamParameter {
        fn default() -> Self {
            Self {
                kind: 0,
                capture: CaptureParameter::default(),
                rest: [0; 160],
            }
        }
    }

    #[repr(C)]
    #[derive(Default)]
    struct RequestBuffers {
        count: u32,
        kind: u32,
        memory: u32,
        capabilities: u32,
        flags: u8,
        reserved: [u8; 3],
    }

    #[repr(C)]
    #[derive(Default)]
    struct TimeCode {
        kind: u32,
        flags: u32,
        frames: u8,
        seconds: u8,
        minutes: u8,
        hours: u8,
        user_bits: [u8; 4],
    }

    #[repr(C)]
    #[derive(Default)]
    struct Buffer {
        index: u32,
        kind: u32,
        bytes_used: u32,
        flags: u32,
        field: u32,
        timestamp_seconds: i64,
        timestamp_microseconds: i64,
        time_code: TimeCode,
        sequence: u32,
        memory: u32,
        offset: u64,
        length: u32,
        reserved_2: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct PollSet {
        fd: c_int,
        events: i16,
        revents: i16,
    }

    #[link(name = "c")]
    extern "C" {
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn poll(set: *mut PollSet, count: usize, timeout: c_int) -> c_int;
    }

    fn errno_text(what: &str) -> String {
        format!("{what}: {}", std::io::Error::last_os_error())
    }

    fn text(bytes: &[u8]) -> String {
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).trim().to_owned()
    }

    fn path_of(info: &CaptureDeviceInfo) -> R<CString> {
        if info.path.is_empty() {
            return Err(format!("{} has no device node", info.name));
        }
        CString::new(info.path.clone()).map_err(|_| "The device path holds a NUL byte".to_owned())
    }

    #[repr(C)]
    #[derive(Default)]
    struct FormatDescriptor {
        index: u32,
        kind: u32,
        flags: u32,
        description: [u8; 32],
        pixel_format: u32,
        media_bus_code: u32,
        reserved: [u32; 3],
    }

    fn query_capability(fd: c_int) -> R<Capability> {
        let mut capability = Capability::default();
        // SAFETY: the file descriptor is open and `capability` outlives the call.
        let code = unsafe { ioctl(fd, VIDIOC_QUERYCAP, &mut capability as *mut Capability) };
        if code < 0 {
            return Err(errno_text("The device does not answer a capability query"));
        }
        Ok(capability)
    }

    fn captures_video(capability: &Capability) -> bool {
        let caps = if capability.device_caps != 0 {
            capability.device_caps
        } else {
            capability.capabilities
        };
        caps & V4L2_CAP_VIDEO_CAPTURE != 0 && caps & V4L2_CAP_STREAMING != 0
    }

    pub fn list_devices() -> Vec<CaptureDeviceInfo> {
        let mut found = Vec::new();
        let directory = match std::fs::read_dir("/dev") {
            Ok(directory) => directory,
            Err(_) => return found,
        };
        let mut nodes: Vec<(String, std::path::PathBuf)> = Vec::new();
        use std::os::unix::fs::FileTypeExt;
        for entry in directory.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("video") {
                continue;
            }
            let path = entry.path();
            let metadata = match std::fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(_) => continue,
            };
            // Only a character device node carries a V4L2 interface.
            if !metadata.file_type().is_char_device() {
                continue;
            }
            nodes.push((name, path));
        }
        nodes.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in nodes {
            let Ok(path_text) = CString::new(path.to_string_lossy().as_bytes()) else {
                continue;
            };
            // SAFETY: the path is NUL terminated and the descriptor is closed below.
            let fd = unsafe { open(path_text.as_ptr(), O_RDWR | O_NONBLOCK) };
            if fd < 0 {
                continue;
            }
            let capability = query_capability(fd);
            // SAFETY: the descriptor came from `open` above.
            unsafe { close(fd) };
            let Ok(capability) = capability else { continue };
            if !captures_video(&capability) {
                continue;
            }
            let card = text(&capability.card);
            found.push(CaptureDeviceInfo {
                index: found.len() as u32,
                name: if card.is_empty() {
                    name
                } else {
                    card.clone()
                },
                path: path.to_string_lossy().into_owned(),
                driver: text(&capability.driver),
                card,
                bus: text(&capability.bus_info),
            });
        }
        found
    }

    fn enumerate_formats(fd: c_int) -> R<Vec<DeviceFormat>> {
        let mut formats = Vec::new();
        for index in 0u32.. {
            let mut descriptor = FormatDescriptor::default();
            descriptor.index = index;
            descriptor.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            // SAFETY: the descriptor is initialized and outlives the call.
            let code = unsafe { ioctl(fd, VIDIOC_ENUM_FMT, &mut descriptor as *mut FormatDescriptor) };
            if code < 0 {
                break;
            }
            let sizes = enumerate_sizes(fd, descriptor.pixel_format)?;
            formats.push(DeviceFormat {
                index,
                fourcc: descriptor.pixel_format,
                name: text(&descriptor.description),
                sizes,
            });
        }
        Ok(formats)
    }

    fn enumerate_sizes(fd: c_int, pixel_format: u32) -> R<Vec<DeviceFrameSize>> {
        let mut sizes = Vec::new();
        for index in 0u32.. {
            let mut size = FrameSize::default();
            size.index = index;
            size.pixel_format = pixel_format;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &mut size as *mut FrameSize) };
            if code < 0 {
                break;
            }
            match size.kind {
                V4L2_FRMSIZE_TYPE_DISCRETE => {
                    let width = size.values[0];
                    let height = size.values[1];
                    let rates = enumerate_intervals(fd, pixel_format, width, height)?;
                    sizes.push(DeviceFrameSize {
                        width,
                        height,
                        stepwise: false,
                        minimum_width: width,
                        maximum_width: width,
                        step_width: 0,
                        minimum_height: height,
                        maximum_height: height,
                        step_height: 0,
                        rates,
                    });
                }
                // A continuous device answers with the one range that covers
                // every size it accepts, so there is no discrete size to list.
                V4L2_FRMSIZE_TYPE_CONTINUOUS => {}
                V4L2_FRMSIZE_TYPE_STEPWISE => {
                    let (minimum_width, maximum_width, step_width) =
                        (size.values[0], size.values[1], size.values[2]);
                    let (minimum_height, maximum_height, step_height) =
                        (size.values[3], size.values[4], size.values[5]);
                    let rates = enumerate_intervals(
                        fd,
                        pixel_format,
                        maximum_width.max(minimum_width),
                        maximum_height.max(minimum_height),
                    )?;
                    sizes.push(DeviceFrameSize {
                        width: minimum_width,
                        height: minimum_height,
                        stepwise: true,
                        minimum_width,
                        maximum_width,
                        step_width,
                        minimum_height,
                        maximum_height,
                        step_height,
                        rates,
                    });
                }
                _ => {}
            }
        }
        Ok(sizes)
    }

    fn enumerate_intervals(
        fd: c_int,
        pixel_format: u32,
        width: u32,
        height: u32,
    ) -> R<Vec<DeviceFrameRate>> {
        let mut rates = Vec::new();
        for index in 0u32.. {
            let mut interval = FrameInterval::default();
            interval.index = index;
            interval.pixel_format = pixel_format;
            interval.width = width;
            interval.height = height;
            // SAFETY: the request is initialized and outlives the call.
            let code =
                unsafe { ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &mut interval as *mut FrameInterval) };
            if code < 0 {
                break;
            }
            // The kernel answers with a frame interval, the seconds one
            // picture occupies. The product carries a rate everywhere else,
            // so each fraction is turned over here and never again below.
            let rate = |numer: u32, denom: u32| (denom, numer);
            match interval.kind {
                V4L2_FRMIVAL_TYPE_DISCRETE => {
                    let (numerator, denominator) =
                        rate(interval.values[0], interval.values[1]);
                    rates.push(DeviceFrameRate {
                        numerator,
                        denominator,
                        stepwise: false,
                        minimum: (numerator, denominator),
                        maximum: (numerator, denominator),
                        step: (0, 0),
                    })
                }
                // A continuous device reports the one interval range that
                // covers every rate it accepts, so there is no discrete rate.
                V4L2_FRMIVAL_TYPE_CONTINUOUS => {}
                // The longest interval in a stepwise range is its slowest
                // rate and the shortest its fastest, so the bounds swap.
                V4L2_FRMIVAL_TYPE_STEPWISE => {
                    let slowest = rate(interval.values[2], interval.values[3]);
                    let fastest = rate(interval.values[0], interval.values[1]);
                    rates.push(DeviceFrameRate {
                        numerator: 0,
                        denominator: 0,
                        stepwise: true,
                        minimum: slowest,
                        maximum: fastest,
                        step: rate(interval.values[4], interval.values[5]),
                    })
                }
                _ => {}
            }
        }
        Ok(rates)
    }

    fn enumerate_inputs(fd: c_int) -> R<Vec<DeviceInput>> {
        let mut inputs = Vec::new();
        for index in 0u32.. {
            let mut input = Input::default();
            input.index = index;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(fd, VIDIOC_ENUMINPUT, &mut input as *mut Input) };
            if code < 0 {
                break;
            }
            inputs.push(DeviceInput {
                index,
                name: text(&input.name),
                kind: input.kind,
                status: input.status,
            });
        }
        Ok(inputs)
    }

    fn enumerate_controls(fd: c_int) -> R<Vec<DeviceControl>> {
        let mut controls = Vec::new();
        let mut id = V4L2_CTRL_FLAG_NEXT_CTRL;
        loop {
            let mut query = QueryControl::default();
            query.id = id;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(fd, VIDIOC_QUERYCTRL, &mut query as *mut QueryControl) };
            if code < 0 {
                // The driver has no further control to describe.
                break;
            }
            let kind = match query.kind {
                V4L2_CTRL_TYPE_INTEGER => 0,
                V4L2_CTRL_TYPE_BOOLEAN => 1,
                V4L2_CTRL_TYPE_MENU => 2,
                V4L2_CTRL_TYPE_INTEGER64 => 3,
                _ => 4,
            };
            let mut menu = Vec::new();
            if kind == 2 || kind == 3 {
                for entry in 0u32.. {
                    let mut item = QueryMenu::default();
                    item.id = query.id;
                    item.index = entry;
                    // SAFETY: the request is initialized and outlives the call.
                    let item_code =
                        unsafe { ioctl(fd, VIDIOC_QUERYMENU, &mut item as *mut QueryMenu) };
                    if item_code < 0 {
                        break;
                    }
                    menu.push(DeviceControlMenuEntry {
                        index: entry,
                        name: text(&item.payload),
                        value: if kind == 3 {
                            i64::from_le_bytes(item.payload[..8].try_into().unwrap_or([0; 8]))
                        } else {
                            i64::from(entry)
                        },
                    });
                }
            }
            let value = {
                let mut control = Control::default();
                control.id = query.id;
                // SAFETY: the request is initialized and outlives the call.
                let value_code = unsafe { ioctl(fd, VIDIOC_G_CTRL, &mut control as *mut Control) };
                if value_code < 0 {
                    i64::from(query.default_value)
                } else {
                    i64::from(control.value)
                }
            };
            controls.push(DeviceControl {
                id: query.id,
                name: text(&query.name),
                kind,
                minimum: i64::from(query.minimum),
                maximum: i64::from(query.maximum),
                step: i64::from(query.step),
                default: i64::from(query.default_value),
                value,
                flags: query.flags,
                menu,
            });
            id = query.id | V4L2_CTRL_FLAG_NEXT_CTRL;
        }
        Ok(controls)
    }

    pub fn capabilities(info: &CaptureDeviceInfo) -> R<DeviceCapabilities> {
        let path = path_of(info)?;
        // SAFETY: the path is NUL terminated and the descriptor is closed below.
        let fd = unsafe { open(path.as_ptr(), O_RDWR | O_NONBLOCK) };
        if fd < 0 {
            return Err(errno_text(&format!("Cannot open {}", info.path)));
        }
        let result = (|| {
            let capability = query_capability(fd)?;
            let caps = if capability.device_caps != 0 {
                capability.device_caps
            } else {
                capability.capabilities
            };
            if caps & V4L2_CAP_VIDEO_CAPTURE == 0 {
                return Err(format!("{} does not capture video", info.name));
            }
            Ok(DeviceCapabilities {
                formats: enumerate_formats(fd)?,
                inputs: enumerate_inputs(fd)?,
                controls: enumerate_controls(fd)?,
            })
        })();
        // SAFETY: the descriptor came from `open` above.
        unsafe { close(fd) };
        result
    }

    struct Mapped {
        address: *mut c_void,
        length: usize,
    }

    pub struct Session {
        fd: c_int,
        mapped: Vec<Mapped>,
        queued: VecDeque<u32>,
        captured: VecDeque<u32>,
        width: u32,
        height: u32,
        stride: u32,
        pixel_format: u32,
        interval_ms: u64,
        started: Instant,
        stopped: bool,
    }

    impl Session {
        pub fn open(info: &CaptureDeviceInfo, request: &CaptureRequest) -> R<Self> {
            let path = path_of(info)?;
            // SAFETY: the path is NUL terminated; the descriptor lives in the session.
            let fd = unsafe { open(path.as_ptr(), O_RDWR | O_NONBLOCK) };
            if fd < 0 {
                return Err(errno_text(&format!("Cannot open {}", info.path)));
            }
            let mut session = Session {
                fd,
                mapped: Vec::new(),
                queued: VecDeque::new(),
                captured: VecDeque::new(),
                width: request.width,
                height: request.height,
                stride: 0,
                pixel_format: request.fourcc,
                interval_ms: 33,
                started: Instant::now(),
                stopped: false,
            };
            if let Err(error) = session.configure(request) {
                session.teardown();
                return Err(error);
            }
            Ok(session)
        }

        fn configure(&mut self, request: &CaptureRequest) -> R<()> {
            if let Some(input) = request.input {
                let mut selection = Input::default();
                selection.index = input;
                // SAFETY: the request is initialized and outlives the call.
                let code = unsafe { ioctl(self.fd, VIDIOC_S_INPUT, &mut selection as *mut Input) };
                if code < 0 {
                    return Err(errno_text(&format!("Cannot select input {input}")));
                }
            }
            let mut format = Format::default();
            format.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            format.pix.width = request.width;
            format.pix.height = request.height;
            format.pix.pixel_format = request.fourcc;
            format.pix.field = V4L2_FIELD_NONE;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_S_FMT, &mut format as *mut Format) };
            if code < 0 {
                return Err(errno_text("The device refuses the requested picture format"));
            }
            self.width = format.pix.width.max(1);
            self.height = format.pix.height.max(1);
            self.stride = if format.pix.bytes_per_line > 0 {
                format.pix.bytes_per_line
            } else {
                self.width * bytes_per_pixel(request.fourcc).max(1)
            };
            self.pixel_format = format.pix.pixel_format;

            let mut parameter = StreamParameter::default();
            parameter.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            parameter.capture.capability = V4L2_CAP_TIMEPERFRAME;
            parameter.capture.capture_mode = V4L2_MODE_HIGHQUALITY;
            parameter.capture.time_per_frame_numerator = request.rate_denominator.max(1);
            parameter.capture.time_per_frame_denominator = request.rate_numerator.max(1);
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_S_PARM, &mut parameter as *mut StreamParameter) };
            if code >= 0 {
                self.interval_ms = interval_milliseconds(
                    request.rate_numerator,
                    request.rate_denominator,
                );
            }

            let mut buffers = RequestBuffers::default();
            buffers.count = BUFFER_COUNT;
            buffers.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buffers.memory = V4L2_MEMORY_MMAP;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_REQBUFS, &mut buffers as *mut RequestBuffers) };
            if code < 0 || buffers.count == 0 {
                return Err(errno_text("The device cannot map capture buffers"));
            }
            for index in 0..buffers.count {
                let mut buffer = Buffer::default();
                buffer.index = index;
                buffer.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                buffer.memory = V4L2_MEMORY_MMAP;
                // SAFETY: the request is initialized and outlives the call.
                let code = unsafe { ioctl(self.fd, VIDIOC_QUERYBUF, &mut buffer as *mut Buffer) };
                if code < 0 {
                    return Err(errno_text("The device cannot describe a capture buffer"));
                }
                let length = buffer.length.max(1) as usize;
                // SAFETY: the offset and length come from the driver for this buffer.
                let address = unsafe {
                    mmap(
                        ptr::null_mut(),
                        length,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.fd,
                        buffer.offset as i64,
                    )
                };
                if address == ptr::null_mut() {
                    return Err(errno_text("The capture buffer cannot be mapped"));
                }
                self.mapped.push(Mapped {
                    address,
                    length,
                });
                let mut queue = buffer;
                queue.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                // SAFETY: the buffer is mapped and the request outlives the call.
                let code = unsafe { ioctl(self.fd, VIDIOC_QBUF, &mut queue as *mut Buffer) };
                if code < 0 {
                    return Err(errno_text("The device refuses a queued capture buffer"));
                }
                self.queued.push_back(index);
            }
            let mut kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            // SAFETY: the buffer type outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_STREAMON, &mut kind as *mut u32) };
            if code < 0 {
                return Err(errno_text("The capture stream will not start"));
            }
            Ok(())
        }

        fn dequeue(&mut self) -> R<Option<CaptureFrame>> {
            let mut buffer = Buffer::default();
            buffer.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buffer.memory = V4L2_MEMORY_MMAP;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_DQBUF, &mut buffer as *mut Buffer) };
            if code < 0 {
                return Ok(None);
            }
            let index = buffer.index as usize;
            let Some(mapped) = self.mapped.get(index) else {
                return Ok(None);
            };
            let used = if buffer.bytes_used > 0 {
                buffer.bytes_used as usize
            } else {
                mapped.length
            };
            let used = used.min(mapped.length);
            // SAFETY: the mapping covers `length` bytes and `used` is within it.
            let data = unsafe {
                std::slice::from_raw_parts(mapped.address as *const u8, used).to_vec()
            };
            let elapsed = self.started.elapsed().as_millis() as u64;
            let pts_ms = if buffer.timestamp_seconds > 0 || buffer.timestamp_microseconds > 0 {
                (buffer.timestamp_seconds.max(0) as u64) * 1000
                    + (buffer.timestamp_microseconds.max(0) as u64) / 1000
            } else {
                elapsed
            };
            self.captured.push_back(buffer.index);
            let frame = CaptureFrame {
                width: self.width,
                height: self.height,
                stride: self.stride,
                fourcc: self.pixel_format,
                pts_ms,
                data,
            };
            Ok(Some(frame))
        }

        fn requeue(&mut self) -> R<()> {
            while let Some(index) = self.captured.pop_front() {
                let slot = index as usize;
                let mut buffer = Buffer::default();
                buffer.index = index;
                buffer.kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                buffer.memory = V4L2_MEMORY_MMAP;
                // SAFETY: the index names a mapped buffer and the request outlives the call.
                let code = unsafe { ioctl(self.fd, VIDIOC_QBUF, &mut buffer as *mut Buffer) };
                if code < 0 {
                    return Err(errno_text("A capture buffer cannot be returned to the device"));
                }
                self.queued.push_back(index);
                let _ = slot;
            }
            Ok(())
        }

        pub fn read_frame(&mut self) -> R<Option<CaptureFrame>> {
            if self.stopped {
                return Ok(None);
            }
            if self.captured.is_empty() {
                let mut set = PollSet::default();
                set.fd = self.fd;
                set.events = POLLIN;
                // SAFETY: the poll set is initialized and outlives the call.
                let ready = unsafe { poll(&mut set, 1, self.interval_ms.min(1000) as c_int) };
                if ready < 0 {
                    return Err(errno_text("The capture stream stopped answering"));
                }
                if ready == 0 {
                    return Ok(None);
                }
            }
            let frame = self.dequeue()?;
            self.requeue()?;
            Ok(frame)
        }

        pub fn set_control(&mut self, id: u32, value: i64) -> R<()> {
            let mut control = Control::default();
            control.id = id;
            control.value = value as i32;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_S_CTRL, &mut control as *mut Control) };
            if code < 0 {
                return Err(errno_text(&format!("The device refuses control {id:#x}")));
            }
            Ok(())
        }

        pub fn control_value(&self, id: u32) -> R<i64> {
            let mut control = Control::default();
            control.id = id;
            // SAFETY: the request is initialized and outlives the call.
            let code = unsafe { ioctl(self.fd, VIDIOC_G_CTRL, &mut control as *mut Control) };
            if code < 0 {
                return Err(errno_text(&format!("The device does not report control {id:#x}")));
            }
            Ok(i64::from(control.value))
        }

        pub fn frame_interval_ms(&self) -> u64 {
            self.interval_ms
        }

        fn teardown(&mut self) {
            if self.stopped {
                return;
            }
            self.stopped = true;
            let mut kind = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            // SAFETY: the buffer type outlives the call.
            unsafe { ioctl(self.fd, VIDIOC_STREAMOFF, &mut kind as *mut u32) };
            for mapped in self.mapped.drain(..) {
                // SAFETY: the mapping came from `mmap` with this length.
                unsafe { munmap(mapped.address, mapped.length) };
            }
            // SAFETY: the descriptor came from `open`.
            unsafe { close(self.fd) };
        }

        pub fn stop(&mut self) {
            self.teardown();
        }
    }

    impl Drop for Session {
        fn drop(&mut self) {
            self.teardown();
        }
    }

    fn bytes_per_pixel(fourcc: u32) -> u32 {
        use super::fourcc as F;
        match fourcc {
            F::YUYV | F::UYVY | F::NV16 | F::NV61 => 2,
            F::NV12 | F::NV21 | F::YU12 | F::YV12 => 1,
            F::RGB24 | F::BGR24 => 3,
            F::RGB32 | F::BGR32 | F::MJPEG => 4,
            _ => 1,
        }
    }

    fn interval_milliseconds(numerator: u32, denominator: u32) -> u64 {
        let numerator = numerator.max(1) as u64;
        let denominator = denominator.max(1) as u64;
        ((denominator * 1000 + numerator - 1) / numerator).max(1)
    }
}

/// The Windows video capture device runtime, built on Media Foundation. Every
/// unsafe block stays in this module.
#[cfg(windows)]
mod capture_runtime {
    #![allow(non_snake_case)]
    use super::{
        CaptureDeviceInfo, CaptureFrame, CaptureRequest, DeviceCapabilities, DeviceControl,
        DeviceControlMenuEntry, DeviceFormat, DeviceFrameRate, DeviceFrameSize, R,
    };
    use crate::media_mf as mf;
    use std::ffi::c_void;

    type P = *mut c_void;

    macro_rules! vcall {
        ($o:expr, $i:expr $(, $t:ty => $v:expr)* $(,)?) => {{
            let ptr: P = $o;
            let f: unsafe extern "system" fn(P, $($t),*) -> i32 =
                unsafe { std::mem::transmute(*(*(ptr as *const *const P)).add($i)) };
            unsafe { f(ptr, $($v),*) }
        }};
    }

    /// The camera control interface a video proc amp source exposes.
    const VIDEO_PROC_AMP: mf::G = mf::g(0xc6e13360_30ac_11d0_a18c_00a0c9118956);
    /// The camera control interface a pan tilt zoom source exposes.
    const CAMERA_CONTROL: mf::G = mf::g(0xc6e13370_30ac_11d0_a18c_00a0c9118956);

    /// The major type every Media Foundation video format carries.
    const MEDIA_TYPE_VIDEO: u32 = 0x7364_6976;

    const PROC_AMP_BASE: u32 = 0x0000_0100;
    const CAMERA_BASE: u32 = 0x0000_0200;

    const PROC_AMP_NAMES: [&str; 10] = [
        "Brightness",
        "Contrast",
        "Hue",
        "Saturation",
        "Sharpness",
        "Gamma",
        "Color Enable",
        "White Balance",
        "Backlight Compensation",
        "Gain",
    ];
    const CAMERA_NAMES: [&str; 7] = [
        "Pan",
        "Tilt",
        "Roll",
        "Zoom",
        "Exposure",
        "Iris",
        "Focus",
    ];

    fn query(source: P, iid: mf::G) -> Option<P> {
        let mut out: P = std::ptr::null_mut();
        // SAFETY: the source is live and slot 0 is IUnknown::QueryInterface.
        let hr = vcall!(source, 0, *const mf::G => &iid, *mut P => &mut out);
        if hr < 0 || out.is_null() {
            return None;
        }
        Some(out)
    }

    fn control_table(source: P, base: u32, names: &[&str]) -> Vec<DeviceControl> {
        let mut controls = Vec::new();
        for (property, name) in names.iter().enumerate() {
            let mut minimum = 0i32;
            let mut maximum = 0i32;
            let mut step = 0i32;
            let mut default = 0i32;
            let mut flags = 0i32;
            // SAFETY: the interface is live and the five out pointers are valid.
            let hr = vcall!(
                source,
                3,
                i32 => property as i32,
                *mut i32 => &mut minimum,
                *mut i32 => &mut maximum,
                *mut i32 => &mut step,
                *mut i32 => &mut default,
                *mut i32 => &mut flags
            );
            if hr < 0 {
                continue;
            }
            let mut value = default;
            let mut value_flags = 0i32;
            // SAFETY: the interface is live and both out pointers are valid.
            let value_hr = vcall!(
                source,
                4,
                i32 => property as i32,
                *mut i32 => &mut value,
                *mut i32 => &mut value_flags
            );
            if value_hr < 0 {
                value = default;
            }
            controls.push(DeviceControl {
                id: base + property as u32,
                name: (*name).to_owned(),
                kind: 0,
                minimum: i64::from(minimum),
                maximum: i64::from(maximum),
                step: i64::from(step),
                default: i64::from(default),
                value: i64::from(value),
                flags: 0,
                menu: Vec::<DeviceControlMenuEntry>::new(),
            });
        }
        controls
    }

    pub fn list_devices() -> Vec<CaptureDeviceInfo> {
        super::platform::list_video_capture_devices()
    }

    pub fn capabilities(info: &CaptureDeviceInfo) -> R<DeviceCapabilities> {
        let device = super::CameraInfo {
            index: info.index,
            name: info.name.clone(),
            kind: super::DeviceKind::Camera,
        };
        let (source, reader) = super::platform::open_capture_source(&device)?;
        let mut formats: Vec<DeviceFormat> = Vec::new();
        for index in 0u32.. {
            let Ok(Some(kind)) = reader.native_media_type(mf::V, index) else {
                break;
            };
            if kind.id(mf::MAJOR) != MEDIA_TYPE_VIDEO {
                break;
            }
            let subtype = kind.id(mf::SUB);
            let (width, height) = kind.ratio(mf::SIZE);
            let (numerator, denominator) = kind.ratio(mf::RATE);
            if width == 0 || height == 0 {
                continue;
            }
            let rate = DeviceFrameRate {
                numerator,
                denominator,
                stepwise: false,
                minimum: (numerator, denominator),
                maximum: (numerator, denominator),
                step: (0, 0),
            };
            let size = DeviceFrameSize {
                width,
                height,
                stepwise: false,
                minimum_width: width,
                maximum_width: width,
                step_width: 0,
                minimum_height: height,
                maximum_height: height,
                step_height: 0,
                rates: vec![rate],
            };
            match formats.iter_mut().find(|f| f.fourcc == subtype) {
                Some(format) => format.sizes.push(size),
                None => formats.push(DeviceFormat {
                    index: formats.len() as u32,
                    fourcc: subtype,
                    name: format!("{subtype:08X}"),
                    sizes: vec![size],
                }),
            }
        }
        // SAFETY: the source is live for the lifetime of this call.
        let mut controls = control_table(source, PROC_AMP_BASE, &PROC_AMP_NAMES);
        // SAFETY: the source is live for the lifetime of this call.
        controls.extend(control_table(source, CAMERA_BASE, &CAMERA_NAMES));
        // SAFETY: the caller added one reference to the source above.
        vcall!(source, 2);
        Ok(DeviceCapabilities {
            formats,
            inputs: Vec::new(),
            controls,
        })
    }

    pub struct Session {
        reader: mf::C,
        proc_amp: Option<P>,
        camera: Option<P>,
        width: u32,
        height: u32,
        fourcc: u32,
        interval_ms: u64,
        started: std::time::Instant,
        stopped: bool,
    }

    impl Session {
        pub fn open(info: &CaptureDeviceInfo, request: &CaptureRequest) -> R<Self> {
            let device = super::CameraInfo {
                index: info.index,
                name: info.name.clone(),
                kind: super::DeviceKind::Camera,
            };
            let (source, reader) = super::platform::open_capture_source(&device)?;
            let subtype = mf::kind(request.fourcc);
            let media = mf::C::ty(mf::VID, subtype)?;
            media.pair(mf::SIZE, (request.width, request.height))?;
            media.pair(
                mf::RATE,
                (request.rate_numerator, request.rate_denominator),
            )?;
            reader.select(mf::V, true)?;
            reader.set(mf::V, &media)?;
            let interval = {
                let numerator = request.rate_numerator.max(1) as u64;
                let denominator = request.rate_denominator.max(1) as u64;
                ((denominator * 1000 + numerator - 1) / numerator).max(1)
            };
            // SAFETY: the source is live; a missing control interface is simply
            // absent and reported as no such control.
            let proc_amp = query(source, VIDEO_PROC_AMP);
            // SAFETY: the source is live.
            let camera = query(source, CAMERA_CONTROL);
            // SAFETY: the caller added one reference to the source above.
            vcall!(source, 2);
            Ok(Self {
                reader,
                proc_amp,
                camera,
                width: request.width,
                height: request.height,
                fourcc: request.fourcc,
                interval_ms: interval,
                started: std::time::Instant::now(),
                stopped: false,
            })
        }

        pub fn read_frame(&mut self) -> R<Option<CaptureFrame>> {
            if self.stopped {
                return Ok(None);
            }
            let (sample, timestamp, flags) = self.reader.read(mf::V)?;
            if sample.is_null() {
                // Stream ticks and media-type notifications do not carry pixels.
                if flags & 2 != 0 {
                    return Err("Camera stream ended".into());
                }
                return Ok(None);
            }
            let data = sample.pixels(|bytes| Ok(bytes.to_vec()))?;
            let pts_ms = if timestamp > 0 {
                (timestamp / 10_000) as u64
            } else {
                self.started.elapsed().as_millis() as u64
            };
            Ok(Some(CaptureFrame {
                width: self.width,
                height: self.height,
                stride: match self.fourcc {
                    super::fourcc::NV12 | super::fourcc::NV21 | super::fourcc::YU12
                    | super::fourcc::YV12 => self.width,
                    _ => self.width * 2,
                },
                fourcc: self.fourcc,
                pts_ms,
                data,
            }))
        }

        pub fn set_control(&mut self, id: u32, value: i64) -> R<()> {
            let (source, property) = if id >= CAMERA_BASE {
                (self.camera, id - CAMERA_BASE)
            } else {
                (self.proc_amp, id - PROC_AMP_BASE)
            };
            let Some(source) = source else {
                return Err(format!("The device exposes no control {id:#x}"));
            };
            // SAFETY: the control interface is live and the value fits a long.
            let hr = vcall!(source, 5, i32 => property as i32, i32 => value as i32, i32 => 0x2);
            if hr < 0 {
                return Err(format!("The device refuses control {id:#x} ({hr:#x})"));
            }
            Ok(())
        }

        pub fn control_value(&self, id: u32) -> R<i64> {
            let (source, property) = if id >= CAMERA_BASE {
                (self.camera, id - CAMERA_BASE)
            } else {
                (self.proc_amp, id - PROC_AMP_BASE)
            };
            let Some(source) = source else {
                return Err(format!("The device exposes no control {id:#x}"));
            };
            let mut value = 0i32;
            let mut flags = 0i32;
            // SAFETY: the control interface is live and both out pointers are valid.
            let hr = vcall!(
                source,
                4,
                i32 => property as i32,
                *mut i32 => &mut value,
                *mut i32 => &mut flags
            );
            if hr < 0 {
                return Err(format!("The device does not report control {id:#x}"));
            }
            Ok(i64::from(value))
        }

        pub fn frame_interval_ms(&self) -> u64 {
            self.interval_ms
        }

        pub fn stop(&mut self) {
            self.stopped = true;
        }
    }

    impl Drop for Session {
        fn drop(&mut self) {
            self.stopped = true;
        }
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
    fn sdi_node_scan_reports_neutral_sdi_nodes_without_fabricating_caps() {
        let dir = temp_dir("sdi");
        for name in ["sdi0", "sdi12", "video0", "README"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let found = sdi_devices_under(&dir);
        let vendors: Vec<&str> = found.iter().map(|d| d.vendor.as_str()).collect();
        assert_eq!(vendors, vec!["SDI", "SDI"]);
        assert!(
            found
                .iter()
                .all(|d| !d.timecode_in && !d.timecode_out && !d.key_fill),
            "unprobed driver nodes must not fabricate capability flags"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdi_capture_name_classification_audio_pairing_and_key_fill_truthfulness() {
        assert_eq!(classify_sdi_vendor("Broadcast 12G-SDI Input 1"), Some("SDI"));
        assert_eq!(classify_sdi_vendor("3G-SDI Capture Channel 2"), Some("SDI"));
        assert_eq!(classify_sdi_vendor("SMPTE Serial Digital In 1"), Some("SDI"));
        assert_eq!(classify_sdi_vendor("Integrated Webcam"), None);
        assert_eq!(classify_sdi_vendor("SDI Virtual Camera"), None);
        assert_eq!(classify_sdi_vendor("USB Capture Dongle"), None);
        assert!(is_sdi_capture_name("Quad-Link HD-SDI Input 3"));
        assert!(!is_sdi_capture_name("USB HD Webcam"));

        let vid = CameraInfo {
            index: 0,
            name: "Broadcast 12G-SDI Input 1".into(),
            kind: DeviceKind::Camera,
        };
        let audio = vec![
            CameraInfo {
                index: 0,
                name: "Headset Microphone".into(),
                kind: DeviceKind::Microphone,
            },
            CameraInfo {
                index: 1,
                name: "Broadcast 12G-SDI Input 1 Audio".into(),
                kind: DeviceKind::Microphone,
            },
        ];
        let paired = pair_sdi_audio_device(&vid, &audio).expect("must pair SDI audio");
        assert_eq!(paired.index, 1);

        // Single non-alpha SDI endpoint must report key_fill = false; adding a second
        // live SDI endpoint enables dual-link key/fill honestly.
        let mut single = vec![SdiEndpoint {
            id: "sdi:0".into(),
            device: SdiDevice {
                vendor: "SDI".into(),
                model: "Broadcast 12G-SDI Input 1".into(),
                timecode_in: false,
                timecode_out: false,
                key_fill: true,
            },
            video_device: Some(vid.clone()),
            audio_device: None,
            node_path: Some("/dev/video0".into()),
            transport_kind: "v4l2",
            supports_10bit: true,
            supported_pixel_formats: vec!["v210".into()],
            live_capture_supported: true,
            capability_source: "v4l2_ioctl",
        }];
        finalize_sdi_endpoint_key_fill(&mut single, &[false]);
        assert!(!single[0].device.key_fill, "single YUV-only SDI input has no key/fill");

        single.push(SdiEndpoint {
            id: "sdi:1".into(),
            device: SdiDevice {
                vendor: "SDI".into(),
                model: "Broadcast 12G-SDI Input 2".into(),
                timecode_in: false,
                timecode_out: false,
                key_fill: false,
            },
            video_device: Some(CameraInfo {
                index: 1,
                name: "Broadcast 12G-SDI Input 2".into(),
                kind: DeviceKind::Camera,
            }),
            audio_device: None,
            node_path: Some("/dev/video1".into()),
            transport_kind: "v4l2",
            supports_10bit: true,
            supported_pixel_formats: vec!["v210".into()],
            live_capture_supported: true,
            capability_source: "v4l2_ioctl",
        });
        finalize_sdi_endpoint_key_fill(&mut single, &[false, false]);
        assert!(single[0].device.key_fill && single[1].device.key_fill);
    }

    #[test]
    fn sdi_neutral_interface_helpers_reject_non_sdi_nodes() {
        assert_eq!(sdi_device_for_vendor("sdi").unwrap().vendor, "SDI");
        assert_eq!(sdi_device_for_vendor("12gsdi").unwrap().vendor, "SDI");
        assert!(sdi_device_for_vendor("webcam").is_none());
        assert!(sdi_probe_from_node("sdi0").is_some());
        assert!(sdi_probe_from_node("sdi7").is_some());
        assert!(sdi_probe_from_node("video0").is_none());
    }

    #[test]
    fn process_name_for_current_pid_resolves_executable() {
        let name = process_name_for_pid(std::process::id());
        #[cfg(any(windows, target_os = "linux"))]
        {
            let exe = name.expect("current process ID must resolve to executable name");
            assert!(!exe.trim().is_empty());
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = name;
        }
        assert!(process_name_for_pid(0).is_none());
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
        let _ = enumerate_monitors_and_windows();
        let _ = enumerate_windows();
        let _ = set_keep_awake(true);
        assert!(!set_dpi_awareness());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn x11_open_retry_stops_when_single_attempt_exhausts_retry_budget() {
        let mut attempts = 0usize;
        let delay = std::time::Duration::from_millis(platform::X11_OPEN_RETRY_DELAY_MS);
        let budget = delay;
        let result: Option<u32> = platform::retry_open_within_budget(
            || {
                attempts += 1;
                std::thread::sleep(delay + delay);
                None
            },
            || true,
            platform::X11_OPEN_RETRY_ATTEMPTS,
            delay,
            budget,
        );
        assert!(result.is_none());
        assert_eq!(
            attempts, 1,
            "a slow X11 display open that already exceeded the retry budget must not multiply retries"
        );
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