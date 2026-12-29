//! Native window surfaces for the shared Dazzle renderer.
//!
//! This module is the platform facade: it owns the shared windowing types
//! (`QUIT`, `Rect`, `Msg`), pure-Rust software `Canvas` and modal dialogs, and
//! dispatches every window-system call to the active backend — either the
//! pure-Rust X11/XWayland implementation in [`x11`] or the pure-Rust Wayland
//! client in [`wayland`]. Zero runtime dependency on libX11, GTK, Cairo, or
//! Pango.
//!
//! The backend is chosen once per process, in this order:
//! 1. the `--window-backend` CLI override,
//! 2. the `DISC_LIBRARY_WINDOW_BACKEND` environment variable,
//! 3. the persisted `ui.window_backend` setting,
//! 4. auto-detection: X11 when `DISPLAY` is present, otherwise Wayland when a
//!    compositor answers a probe, otherwise X11.
//!
//! A forced `wayland` that cannot be reached is demoted to X11 so the window
//! still opens.
#![allow(non_snake_case)]

#[path = "wayland_platform.rs"]
pub mod wayland;
#[path = "x11_platform.rs"]
pub(crate) mod x11;

use disc_os_ffi::platform_linux as ffi;
pub use disc_os_ffi::platform_linux::H;
use disc_os_ffi::platform_linux::P;
use disc_os_ffi::wayland_client as wl;
use std::{
    path::PathBuf,
    ptr::null_mut,
    sync::{atomic::AtomicBool, OnceLock},
};

/// The window system a backend talks to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Backend {
    X11,
    Wayland,
}

/// Resolve the active backend once. A forced Wayland that no compositor
/// answers falls back to X11 so the window still opens.
fn resolve_backend() -> Backend {
    let wanted = crate::overrides::get_cli_override("window_backend")
        .map(|(_, value)| value)
        .or_else(|| std::env::var("DISC_LIBRARY_WINDOW_BACKEND").ok())
        .or_else(|| {
            let mut ex = crate::overrides::ExtraSettings::default();
            if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
                if let Ok(s) =
                    std::fs::read_to_string(crate::overrides::default_data_dir().join("settings"))
                {
                    ex.load_from_lines(s.lines().skip(16));
                }
            }
            let path = crate::overrides::resolve_data_dir(&ex)
                .value
                .join("studio.json");
            if std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
                return None;
            }
            let text = std::fs::read_to_string(&path).ok()?;
            let doc: serde_json::Value = serde_json::from_str(&text).ok()?;
            doc.get("ui.window_backend")
                .and_then(|v| v.as_str())
                .or_else(|| {
                    doc.get("settings")
                        .and_then(|s| s.get("ui.window_backend"))
                        .and_then(|v| v.as_str())
                })
                .map(str::to_owned)
        })
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| value == "x11" || value == "wayland");
    let wayland_reachable = || {
        let probe = wl::probe();
        probe.display && probe.xdg
    };
    match wanted.as_deref() {
        Some("wayland") if wayland_reachable() => Backend::Wayland,
        // Forced Wayland but nothing answers: demote rather than fail to open.
        Some("wayland") => Backend::X11,
        Some("x11") => Backend::X11,
        _ => {
            let x11_present = std::env::var("DISPLAY")
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false);
            if x11_present {
                Backend::X11
            } else if wayland_reachable() {
                Backend::Wayland
            } else {
                Backend::X11
            }
        }
    }
}

static BACKEND: OnceLock<Backend> = OnceLock::new();

fn backend() -> Backend {
    *BACKEND.get_or_init(resolve_backend)
}

pub static QUIT: AtomicBool = AtomicBool::new(false);
#[derive(Default)]
pub struct Rect {
    pub r: i32,
    pub b: i32,
}
#[derive(Default, Clone, Copy)]
pub struct Msg {
    pub hwnd: H,
    pub id: u32,
    pub wp: usize,
    pub lp: isize,
}
fn cs(s: &str) -> std::ffi::CString {
    ffi::make_cstring(s)
}
pub fn init_threads() {
    ffi::init_threads();
}
fn fill_rect(buf: &mut [u32], bw: i32, bh: i32, x: i32, y: i32, w: i32, h: i32, color: u32) {
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(bw);
    let y1 = (y + h).min(bh);
    for py in y0..y1 {
        let row = (py as usize) * (bw as usize);
        for px in x0..x1 {
            buf[row + (px as usize)] = color;
        }
    }
}

fn stroke_rect(buf: &mut [u32], bw: i32, bh: i32, x: i32, y: i32, w: i32, h: i32, color: u32) {
    fill_rect(buf, bw, bh, x, y, w, 1, color);
    fill_rect(buf, bw, bh, x, y + h - 1, w, 1, color);
    fill_rect(buf, bw, bh, x, y, 1, h, color);
    fill_rect(buf, bw, bh, x + w - 1, y, 1, h, color);
}

fn modal_display() -> Option<P> {
    x11::ensure_display()
}

/// Retained hook for backend message pumps (no GTK runtime dependency).
pub(crate) fn pump_gtk() {}

pub fn pick(_: H, folder: bool, title: &str) -> Option<PathBuf> {
    let d = modal_display()?;
    let sc = ffi::safe_XDefaultScreen(d);
    let (sw, sh) = (
        ffi::safe_XDisplayWidth(d, sc),
        ffi::safe_XDisplayHeight(d, sc),
    );
    let (w, h) = (640i32, 440i32);
    let win = ffi::safe_XCreateSimpleWindow(
        d,
        ffi::safe_XDefaultRootWindow(d),
        ((sw - w) / 2).max(0),
        ((sh - h) / 2).max(0),
        w as u32,
        h as u32,
        0,
        0,
        0x0010_1826,
    );
    let mut del = ffi::safe_XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
    ffi::safe_XSetWMProtocols(d, win, &mut del, 1);
    let title_cs = cs(title);
    ffi::safe_XStoreName(d, win, title_cs.as_ptr());
    ffi::safe_XSelectInput(d, win, 1 | 4 | 32768);
    ffi::safe_XMapWindow(d, win);
    ffi::safe_XFlush(d);

    let mut dir = std::env::current_dir()
        .ok()
        .or_else(|| std::env::var("HOME").ok().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/"));
    let mut selected: usize = 0;
    let mut page: usize = 0;
    let mut canvas = Canvas::new_scaled(w, h, 1.0);
    let mut result: Option<PathBuf> = None;

    let list_entries = |cur: &PathBuf| -> Vec<(String, PathBuf, bool)> {
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        if let Some(parent) = cur.parent() {
            dirs.push(("[..] Parent folder".to_owned(), parent.to_path_buf(), true));
        }
        if let Ok(rd) = std::fs::read_dir(cur) {
            for entry in rd.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if path.is_dir() {
                    dirs.push((format!("[Dir] {name}"), path, true));
                } else if !folder {
                    files.push((name, path, false));
                }
            }
        }
        dirs[usize::from(cur.parent().is_some())..].sort_by(|a, b| a.0.cmp(&b.0));
        files.sort_by(|a, b| a.0.cmp(&b.0));
        dirs.extend(files);
        dirs
    };

    let mut entries = list_entries(&dir);
    let visible_rows = 10usize;
    let mut dirty = true;

    loop {
        if dirty {
            dirty = false;
            fill_rect(&mut canvas.buf, w, h, 0, 0, w, h, 0x0010_1826);
            fill_rect(&mut canvas.buf, w, h, 12, 12, w - 24, 34, 0x0018_2334);
            canvas.text(20, 14, w - 40, 30, title, 14, true, 0x00F2_F6FB, 0);
            let dir_str = dir.display().to_string();
            canvas.text(16, 52, w - 32, 24, &dir_str, 11, false, 0x009B_AFC8, 0);

            fill_rect(&mut canvas.buf, w, h, 12, 82, w - 24, 290, 0x000B_121E);
            stroke_rect(&mut canvas.buf, w, h, 12, 82, w - 24, 290, 0x002A_3B54);

            let start = page * visible_rows;
            for (idx, (label, _, is_dir)) in
                entries.iter().skip(start).take(visible_rows).enumerate()
            {
                let abs = start + idx;
                let ry = 86 + idx as i32 * 28;
                if abs == selected {
                    fill_rect(&mut canvas.buf, w, h, 16, ry, w - 32, 26, 0x0024_446E);
                }
                let col = if *is_dir { 0x008F_C6FF } else { 0x00E4_ECF5 };
                canvas.text(24, ry, w - 48, 26, label, 12, abs == selected, col, 0);
            }

            // Bottom buttons: Prev, Next, Cancel, Choose
            fill_rect(&mut canvas.buf, w, h, 16, h - 52, 84, 34, 0x001B_293D);
            canvas.text(16, h - 52, 84, 34, "Prev", 12, false, 0x00E4_ECF5, 1);
            fill_rect(&mut canvas.buf, w, h, 108, h - 52, 84, 34, 0x001B_293D);
            canvas.text(108, h - 52, 84, 34, "Next", 12, false, 0x00E4_ECF5, 1);
            fill_rect(&mut canvas.buf, w, h, w - 216, h - 52, 96, 34, 0x0025_3144);
            canvas.text(w - 216, h - 52, 96, 34, "Cancel", 12, false, 0x00E4_ECF5, 1);
            fill_rect(&mut canvas.buf, w, h, w - 112, h - 52, 96, 34, 0x002B_6CB0);
            canvas.text(w - 112, h - 52, 96, 34, "Choose", 12, true, 0x00FF_FFFF, 1);
            canvas.show(win);
        }

        let mut e = [0i64; 24];
        if ffi::safe_XNextEvent(d, e.as_mut_ptr()) != 0 {
            break;
        }
        match e[0] as i32 {
            12 => dirty = true,
            33 if e[7] as H == del => break,
            2 => {
                let mut sym = 0;
                let mut buf = [0u8; 16];
                ffi::safe_XLookupString(e.as_mut_ptr(), buf.as_mut_ptr(), 16, &mut sym, null_mut());
                match sym {
                    0xff1b => break, // Escape
                    0xff52 => {
                        selected = selected.saturating_sub(1);
                        page = selected / visible_rows;
                        dirty = true;
                    }
                    0xff54 => {
                        if selected + 1 < entries.len() {
                            selected += 1;
                            page = selected / visible_rows;
                            dirty = true;
                        }
                    }
                    0xff0d | 0xff8d => {
                        if let Some((_, p, is_dir)) = entries.get(selected).cloned() {
                            if is_dir && !folder {
                                dir = p;
                                entries = list_entries(&dir);
                                selected = 0;
                                page = 0;
                                dirty = true;
                            } else {
                                result = Some(p);
                                break;
                            }
                        } else if folder {
                            result = Some(dir.clone());
                            break;
                        }
                    }
                    _ => {}
                }
            }
            4 => {
                let mx = (e[8] & 0xffff) as i16 as i32;
                let my = ((e[8] >> 32) & 0xffff) as i16 as i32;
                if my >= 86 && my < 86 + (visible_rows as i32) * 28 {
                    let row = ((my - 86) / 28) as usize;
                    let idx = page * visible_rows + row;
                    if let Some((_, p, is_dir)) = entries.get(idx).cloned() {
                        if selected == idx && is_dir {
                            dir = p;
                            entries = list_entries(&dir);
                            selected = 0;
                            page = 0;
                        } else {
                            selected = idx;
                        }
                        dirty = true;
                    }
                } else if my >= h - 52 && my <= h - 18 {
                    if (16..=100).contains(&mx) {
                        page = page.saturating_sub(1);
                        selected = page * visible_rows;
                        dirty = true;
                    } else if (108..=192).contains(&mx) {
                        if (page + 1) * visible_rows < entries.len() {
                            page += 1;
                            selected = page * visible_rows;
                            dirty = true;
                        }
                    } else if (w - 216..=w - 120).contains(&mx) {
                        break;
                    } else if (w - 112..=w - 16).contains(&mx) {
                        result = if folder {
                            entries
                                .get(selected)
                                .filter(|(_, _, is_dir)| *is_dir)
                                .map(|(_, p, _)| p.clone())
                                .or_else(|| Some(dir.clone()))
                        } else {
                            entries
                                .get(selected)
                                .filter(|(_, _, is_dir)| !*is_dir)
                                .map(|(_, p, _)| p.clone())
                        };
                        if result.is_some() {
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ffi::safe_XDestroyWindow(d, win);
    ffi::safe_XFlush(d);
    result
}

pub fn confirm(_: H, msg: &str) -> bool {
    let Some(d) = modal_display() else {
        return false;
    };
    let sc = ffi::safe_XDefaultScreen(d);
    let (sw, sh) = (
        ffi::safe_XDisplayWidth(d, sc),
        ffi::safe_XDisplayHeight(d, sc),
    );
    let (w, h) = (480i32, 176i32);
    let win = ffi::safe_XCreateSimpleWindow(
        d,
        ffi::safe_XDefaultRootWindow(d),
        ((sw - w) / 2).max(0),
        ((sh - h) / 2).max(0),
        w as u32,
        h as u32,
        0,
        0,
        0x0010_1826,
    );
    let mut del = ffi::safe_XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
    ffi::safe_XSetWMProtocols(d, win, &mut del, 1);
    ffi::safe_XStoreName(d, win, c"Confirm".as_ptr());
    ffi::safe_XSelectInput(d, win, 1 | 4 | 32768);
    ffi::safe_XMapWindow(d, win);
    ffi::safe_XFlush(d);

    let mut canvas = Canvas::new_scaled(w, h, 1.0);
    let mut accepted = false;
    let mut dirty = true;
    loop {
        if dirty {
            dirty = false;
            fill_rect(&mut canvas.buf, w, h, 0, 0, w, h, 0x0010_1826);
            stroke_rect(&mut canvas.buf, w, h, 0, 0, w, h, 0x002A_3B54);
            canvas.text(20, 22, w - 40, 28, "Confirm", 15, true, 0x00F2_F6FB, 0);
            canvas.text(20, 56, w - 40, 44, msg, 13, false, 0x00C8_D6E8, 0);
            fill_rect(&mut canvas.buf, w, h, w - 216, h - 54, 96, 36, 0x0025_3144);
            canvas.text(w - 216, h - 54, 96, 36, "No", 13, false, 0x00E4_ECF5, 1);
            fill_rect(&mut canvas.buf, w, h, w - 112, h - 54, 96, 36, 0x002B_6CB0);
            canvas.text(w - 112, h - 54, 96, 36, "Yes", 13, true, 0x00FF_FFFF, 1);
            canvas.show(win);
        }
        let mut e = [0i64; 24];
        if ffi::safe_XNextEvent(d, e.as_mut_ptr()) != 0 {
            break;
        }
        match e[0] as i32 {
            12 => dirty = true,
            33 if e[7] as H == del => break,
            2 => {
                let mut sym = 0;
                let mut buf = [0u8; 16];
                ffi::safe_XLookupString(e.as_mut_ptr(), buf.as_mut_ptr(), 16, &mut sym, null_mut());
                match sym {
                    0xff0d | 0xff8d | 0x0079 | 0x0059 => {
                        accepted = true;
                        break;
                    }
                    0xff1b | 0x006e | 0x004e => break,
                    _ => {}
                }
            }
            4 => {
                let mx = (e[8] & 0xffff) as i16 as i32;
                let my = ((e[8] >> 32) & 0xffff) as i16 as i32;
                if my >= h - 54 && my <= h - 18 {
                    if (w - 112..=w - 16).contains(&mx) {
                        accepted = true;
                        break;
                    }
                    if (w - 216..=w - 120).contains(&mx) {
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    ffi::safe_XDestroyWindow(d, win);
    ffi::safe_XFlush(d);
    accepted
}

pub fn clip(win: H, text: Option<&str>) -> String {
    let (d, w) = x11::display_and_window(win);
    if let Some(t) = text {
        ffi::clipboard_set_text(d, w, t);
        t.into()
    } else {
        ffi::clipboard_get_text(d, w)
    }
}

fn create(
    title: &str,
    hidden: bool,
    menu: bool,
    desired: Option<(u32, u32, u32)>,
) -> Result<(H, f32), String> {
    match backend() {
        Backend::X11 => {
            init_threads();
            x11::create(title, hidden, menu, desired)
        }
        // The Wayland client links no Xlib, so it needs no XInitThreads.
        Backend::Wayland => wayland::create(title, hidden, menu, desired),
    }
}
#[allow(dead_code)]
pub fn start(hidden: bool) -> H {
    { create("Disc Library", hidden, false, None) }
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        })
        .0
}
pub fn start_scaled(hidden: bool, target_w: u32, target_h: u32, margin: u32) -> H {
    {
        create(
            "Disc Library",
            hidden,
            false,
            Some((target_w, target_h, margin)),
        )
    }
    .unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    })
    .0
}
pub fn resize_window(win: H, target_w: u32, target_h: u32, margin: u32) {
    match backend() {
        Backend::X11 => x11::resize_window(win, target_w, target_h, margin),
        Backend::Wayland => wayland::resize_window(win, target_w, target_h, margin),
    }
}
pub struct DvdWindow {
    pub hwnd: H,
    pub screen: H,
    pub scale: f32,
}
impl DvdWindow {
    pub fn create(title: &str, hidden: bool) -> Result<Self, String> {
        let (hwnd, scale) = create(title, hidden, true, None)?;
        // The DVD preview draws on the main toplevel's canvas. The X11 backend
        // additionally parents a dedicated video child window; the Wayland
        // backend has no X child windows, so it reports none.
        let screen = match backend() {
            Backend::X11 => x11::create_video_child(hwnd, scale),
            Backend::Wayland => 0,
        };
        Ok(Self {
            hwnd,
            screen,
            scale,
        })
    }
    pub fn focus(&self) { /* The child is a non-focusable video drawable. */
    }
}
impl Drop for DvdWindow {
    fn drop(&mut self) {
        match backend() {
            Backend::X11 => x11::destroy_window(self.hwnd),
            Backend::Wayland => wayland::destroy_window(self.hwnd),
        }
    }
}
pub fn GetClientRect(w: H, r: &mut Rect) {
    match backend() {
        Backend::X11 => x11::GetClientRect(w, r),
        Backend::Wayland => wayland::GetClientRect(w, r),
    }
}
pub fn focus_window(w: H) {
    match backend() {
        Backend::X11 => x11::focus_window(w),
        Backend::Wayland => wayland::focus_window(w),
    }
}
pub fn cursor(hand: bool) {
    match backend() {
        Backend::X11 => x11::cursor(hand),
        Backend::Wayland => wayland::cursor(hand),
    }
}
/// Whether the bounds a monitor reports are already physical pixels.
///
/// The desktop reports the bounds of a monitor in the units of the screen it
/// draws on, so the density of the display travels with them.
pub fn display_bounds_are_physical() -> bool {
    false
}
/// The desktop's current DPI in thousandths, read through the active backend:
/// the X11 Xft/EDID path or the Wayland compositor scale.
pub fn surface_dpi_x1000() -> Option<u32> {
    match backend() {
        Backend::X11 => disc_os_ffi::capture_devices::desktop_dpi_x1000(),
        Backend::Wayland => wl::desktop_dpi_x1000(),
    }
}
pub fn GetKeyState(k: i32) -> i16 {
    match backend() {
        Backend::X11 => x11::GetKeyState(k),
        Backend::Wayland => wayland::GetKeyState(k),
    }
}
pub fn TranslateMessage(_m: &Msg) {
    match backend() {
        Backend::X11 => x11::TranslateMessage(_m),
        Backend::Wayland => wayland::TranslateMessage(_m),
    }
}
pub fn DispatchMessageW(_m: &Msg) {
    match backend() {
        Backend::X11 => x11::DispatchMessageW(_m),
        Backend::Wayland => wayland::DispatchMessageW(_m),
    }
}
#[doc(hidden)]
pub fn test_key(hwnd: H, wp: usize) {
    match backend() {
        Backend::X11 => x11::test_key(hwnd, wp),
        Backend::Wayland => wayland::test_key(hwnd, wp),
    }
}
#[doc(hidden)]
pub fn test_key_chord(
    hwnd: H,
    wp: usize,
    pressed: bool,
    ctrl: bool,
    shift: bool,
    alt: bool,
    super_key: bool,
) {
    match backend() {
        Backend::X11 => x11::test_key_chord(hwnd, wp, pressed, ctrl, shift, alt, super_key),
        Backend::Wayland => wayland::test_key_chord(hwnd, wp, pressed, ctrl, shift, alt, super_key),
    }
}
pub fn PeekMessageW(m: &mut Msg, hwnd: H, min: u32, max: u32, removal: u32) -> i32 {
    match backend() {
        Backend::X11 => x11::PeekMessageW(m, hwnd, min, max, removal),
        Backend::Wayland => wayland::PeekMessageW(m, hwnd, min, max, removal),
    }
}
pub struct Canvas {
    pub w: i32,
    pub h: i32,
    pub scale: f32,
    buf: Vec<u32>,
}

impl Canvas {
    pub fn new(w: i32, h: i32) -> Self {
        let scale = (w as f32 / crate::layout_scaling::DESIGN_WIDTH)
            .min(h as f32 / crate::layout_scaling::DESIGN_HEIGHT)
            .clamp(
                crate::layout_scaling::MIN_LAYOUT_SCALE,
                crate::layout_scaling::MAX_LAYOUT_SCALE,
            );
        Self::new_scaled(w, h, scale)
    }
    pub fn new_scaled(w: i32, h: i32, scale: f32) -> Self {
        let w = w.max(1);
        let h = h.max(1);
        let scale = if scale.is_finite() && scale > 0.0 {
            scale.clamp(
                crate::layout_scaling::MIN_LAYOUT_SCALE,
                crate::layout_scaling::MAX_LAYOUT_SCALE,
            )
        } else {
            1.0
        };
        Self {
            w,
            h,
            scale,
            buf: vec![0u32; (w * h) as usize],
        }
    }
    pub fn px(&self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }
    pub fn data(&mut self) -> &mut [u32] {
        &mut self.buf
    }
    pub fn flush(&self) {}
    pub fn show(&self, w: H) {
        self.flush();
        match backend() {
            Backend::X11 => x11::show_pixels(w, &self.buf, self.w, self.h),
            Backend::Wayland => wayland::show_pixels(w, &self.buf, self.w, self.h),
        }
    }
    pub fn save(&mut self, p: &str) {
        let mut b = b"BM".to_vec();
        let len = (self.w * self.h * 4) as u32;
        for n in [
            54 + len,
            0,
            54,
            40,
            self.w as u32,
            (-self.h) as u32,
            0x00200001,
            0,
            len,
            0,
            0,
            0,
            0,
        ] {
            b.extend(n.to_le_bytes())
        }
        for pixel in &self.buf {
            b.extend(pixel.to_le_bytes())
        }
        std::fs::write(p, b).unwrap()
    }
    /// Write the canvas as a PNG carrying the build id, screen name and capture time.
    pub fn save_snapshot(&mut self, p: &str, screen: &str) {
        let (w, h) = (self.w as usize, self.h as usize);
        let pixels = self.data().to_vec();
        crate::snapshot_png::write(p, w, h, &pixels, screen).unwrap()
    }
    pub fn text(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        s: &str,
        size: i32,
        bold: bool,
        color: u32,
        align: u32,
    ) {
        let px_x = self.px(x);
        let px_y = self.px(y);
        let px_w = self.px(w);
        let px_h = self.px(h);
        let px_size = self.px(size).max(9);
        disc_library::ui_font::draw_text(
            &mut self.buf,
            self.w,
            self.h,
            px_x,
            px_y,
            px_w,
            px_h,
            s,
            px_size,
            bold,
            color,
            align,
        );
    }
    /// Measure `s` in canvas buffer pixels using the same font metrics as [`Canvas::text`].
    pub fn text_size(&mut self, s: &str, w: i32, size: i32, bold: bool) -> (i32, i32) {
        let ht = self.px(size).max(9);
        if s.is_empty() {
            return (0, ht);
        }
        let max_w = self.px(w).max(1);
        let clean = s.replace(['\r', '\n'], " ");
        let fitted = disc_library::ui_font::fit_text(&clean, max_w, ht, bold);
        let tw = disc_library::ui_font::measure_width(&fitted, ht, bold).max(0);
        (tw, ht)
    }
}

pub fn peek_message(m: &mut Msg) -> bool {
    PeekMessageW(m, 0, 0, 0, 1) != 0
}
pub fn get_key_state(k: i32) -> i16 {
    GetKeyState(k)
}
pub fn translate_message(m: &Msg) {
    TranslateMessage(m);
}
pub fn dispatch_message(m: &Msg) {
    DispatchMessageW(m);
}
pub fn get_client_rect(w: H) -> Rect {
    let mut r = Rect::default();
    GetClientRect(w, &mut r);
    r
}
pub fn post_key_message(hwnd: H, key: usize) -> bool {
    let msg = Msg {
        hwnd,
        id: 0x100,
        wp: key,
        lp: 0,
    };
    match backend() {
        Backend::X11 => x11::state(|s| s.pending.push_back(msg)),
        Backend::Wayland => wayland::state(|s| s.pending.push_back(msg)),
    };
    true
}

fn vk_to_key_token(vk: usize) -> Option<String> {
    match vk {
        16..=18 | 91 | 92 | 160..=165 => None,
        65..=90 => Some(((vk as u8) as char).to_ascii_lowercase().to_string()),
        48..=57 => Some(((vk as u8) as char).to_string()),
        112..=135 => Some(format!("f{}", vk - 111)),
        32 => Some("space".to_owned()),
        13 => Some("enter".to_owned()),
        27 => Some("escape".to_owned()),
        9 => Some("tab".to_owned()),
        8 => Some("backspace".to_owned()),
        33 => Some("pageup".to_owned()),
        34 => Some("pagedown".to_owned()),
        35 => Some("end".to_owned()),
        36 => Some("home".to_owned()),
        37 => Some("left".to_owned()),
        38 => Some("up".to_owned()),
        39 => Some("right".to_owned()),
        40 => Some("down".to_owned()),
        45 => Some("insert".to_owned()),
        46 => Some("delete".to_owned()),
        _ => None,
    }
}

/// Convert a native virtual-key code and modifier mask into a hotkey engine
/// [`disc_library::hotkey_macros::KeyEvent`]. Pure modifier keys return `None`.
pub fn key_event_from_vk(
    vk: usize,
    pressed: bool,
    ctrl: bool,
    shift: bool,
    alt: bool,
    super_key: bool,
) -> Option<disc_library::hotkey_macros::KeyEvent> {
    use disc_library::hotkey_macros::{KeyEvent, KeyStroke, Modifier};
    let key = vk_to_key_token(vk)?;
    let mut modifiers = Vec::new();
    if ctrl {
        modifiers.push(Modifier::Control);
    }
    if shift {
        modifiers.push(Modifier::Shift);
    }
    if alt {
        modifiers.push(Modifier::Alt);
    }
    if super_key {
        modifiers.push(Modifier::Super);
    }
    Some(KeyEvent {
        pressed,
        stroke: KeyStroke::new(&modifiers, &key),
    })
}

/// Translate a window message or global hotkey message (`0x0312`) into a
/// [`disc_library::hotkey_macros::KeyEvent`].
pub fn key_event_from_msg(m: &Msg) -> Option<disc_library::hotkey_macros::KeyEvent> {
    if m.id == 0x0312 {
        let mods = (m.lp as usize) & 0xffff;
        let vk = ((m.lp as usize) >> 16) & 0xffff;
        return key_event_from_vk(
            vk,
            true,
            mods & 2 != 0,
            mods & 4 != 0,
            mods & 1 != 0,
            mods & 8 != 0,
        );
    }
    let pressed = match m.id {
        0x100 | 0x104 => true,
        0x101 | 0x105 => false,
        _ => return None,
    };
    key_event_from_vk(
        m.wp,
        pressed,
        get_key_state(17) < 0,
        get_key_state(16) < 0,
        get_key_state(18) < 0,
        get_key_state(91) < 0 || get_key_state(92) < 0,
    )
}

/// True when `win` currently holds input focus on the desktop (or in unit tests).
pub fn window_is_focused(win: H) -> bool {
    match backend() {
        Backend::X11 => x11::window_is_focused(win),
        Backend::Wayland => wayland::window_is_focused(win),
    }
}

/// Synchronize OS-level global key grabs with the active hotkey profile so a
/// registered shortcut fires even while the app is in the background.
pub fn sync_global_hotkeys(
    _win: H,
    strokes: &[disc_library::hotkey_macros::KeyStroke],
    enabled: bool,
) -> usize {
    match backend() {
        Backend::X11 => x11::sync_global_hotkeys(_win, strokes, enabled),
        Backend::Wayland => wayland::sync_global_hotkeys(_win, strokes, enabled),
    }
}

#[doc(hidden)]
pub fn test_set_window_focused(focused: bool) {
    match backend() {
        Backend::X11 => x11::test_set_window_focused(focused),
        Backend::Wayland => wayland::test_set_window_focused(focused),
    }
}

#[doc(hidden)]
pub fn test_global_hotkey(hwnd: H, wp: usize, ctrl: bool, shift: bool, alt: bool, super_key: bool) {
    match backend() {
        Backend::X11 => x11::test_global_hotkey(hwnd, wp, ctrl, shift, alt, super_key),
        Backend::Wayland => wayland::test_global_hotkey(hwnd, wp, ctrl, shift, alt, super_key),
    }
}
