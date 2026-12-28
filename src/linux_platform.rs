//! Native window surfaces for the shared Dazzle renderer.
//!
//! This module is the platform facade: it owns the shared windowing types
//! (`QUIT`, `Rect`, `Msg`), the backend-agnostic GTK dialogs and Cairo
//! `Canvas`, and dispatches every window-system call to the active backend —
//! either the X11/XWayland implementation in [`x11`] or the pure-Rust Wayland
//! client in [`wayland`]. Load desktop libraries on first use so `--serve` and
//! `--import` work without a display.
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

#[path = "x11_platform.rs"]
pub(crate) mod x11;
#[path = "wayland_platform.rs"]
pub mod wayland;

use disc_os_ffi::platform_linux as ffi;
use disc_os_ffi::platform_linux::P;
use disc_os_ffi::wayland_client as wl;
use std::{
    cell::Cell,
    path::PathBuf,
    ptr::null_mut,
    sync::{atomic::AtomicBool, OnceLock},
};
pub use disc_os_ffi::platform_linux::H;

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
                if let Ok(s) = std::fs::read_to_string(
                    crate::overrides::default_data_dir().join("settings"),
                ) {
                    ex.load_from_lines(s.lines().skip(16));
                }
            }
            let path = crate::overrides::resolve_data_dir(&ex).value.join("studio.json");
            if std::fs::symlink_metadata(&path)
                .is_ok_and(|meta| meta.file_type().is_symlink())
            {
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
// GTK works over either window system, so the dialogs and their event pump
// live here rather than in a backend. The init flag is thread-local: the
// message pump only spins GTK once a dialog has been opened on this thread.
thread_local! {
    static GTK_READY: Cell<bool> = const { Cell::new(false) };
}

fn desktop() -> bool {
    GTK_READY.with(|ready| {
        if !ready.get() {
            ready.set(ffi::safe_gtk_init_check(null_mut(), null_mut()) != 0);
        }
        ready.get()
    })
}

/// Drain pending GTK events. Each backend's message pump calls this so native
/// file/confirm dialogs stay responsive regardless of the window system.
pub(crate) fn pump_gtk() {
    if GTK_READY.with(|ready| ready.get()) {
        while ffi::safe_gtk_events_pending() != 0 {
            ffi::safe_gtk_main_iteration_do(0);
        }
    }
}

pub fn pick(_: H, folder: bool, title: &str) -> Option<PathBuf> {
    {
        if !desktop() {
            return None;
        }
        let d = ffi::safe_gtk_file_chooser_native_new(
            cs(title).as_ptr(),
            null_mut(),
            if folder { 2 } else { 0 },
            c"Choose".as_ptr(),
            c"Cancel".as_ptr(),
        );
        let p = if ffi::safe_gtk_native_dialog_run(d) == -3 {
            ffi::take_glib_string(ffi::safe_gtk_file_chooser_get_filename(d)).map(PathBuf::from)
        } else {
            None
        };
        ffi::safe_gtk_native_dialog_destroy(d);
        ffi::safe_g_object_unref(d);
        p
    }
}
pub fn confirm(_: H, msg: &str) -> bool {
    {
        if !desktop() {
            return false;
        }
        let d = ffi::gtk_message_dialog_new_text(&cs(msg));
        let ok = ffi::safe_gtk_dialog_run(d) == -8;
        ffi::safe_gtk_widget_destroy(d);
        ok
    }
}
pub fn clip(_: H, text: Option<&str>) -> String {
    {
        if !desktop() {
            return String::new();
        }
        let c =
            ffi::safe_gtk_clipboard_get(ffi::safe_gdk_atom_intern_static_string(c"CLIPBOARD".as_ptr()));
        if let Some(t) = text {
            ffi::safe_gtk_clipboard_set_text(c, cs(t).as_ptr(), -1);
            ffi::safe_gtk_clipboard_store(c);
            t.into()
        } else {
            ffi::take_glib_string(ffi::safe_gtk_clipboard_wait_for_text(c)).unwrap_or_default()
        }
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
    { create("Disc Library", hidden, false, Some((target_w, target_h, margin))) }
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
        Ok(Self { hwnd, screen, scale })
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
        Backend::Wayland => {
            wayland::test_key_chord(hwnd, wp, pressed, ctrl, shift, alt, super_key)
        }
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
    surface: P,
    cr: P,
}
impl Drop for Canvas {
    fn drop(&mut self) {
        {
            ffi::safe_cairo_destroy(self.cr);
            ffi::safe_cairo_surface_destroy(self.surface)
        }
    }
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
        let mut buf = vec![0u32; (w * h) as usize];
        let surface =
            ffi::safe_cairo_image_surface_create_for_data(buf.as_mut_ptr().cast(), 1, w, h, w * 4);
        Self {
            w,
            h,
            scale,
            buf,
            surface,
            cr: ffi::safe_cairo_create(surface),
        }
    }
    pub fn px(&self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }
    pub fn data(&mut self) -> &mut [u32] {
        self.flush();
        &mut self.buf
    }
    pub fn flush(&self) {
        ffi::safe_cairo_surface_flush(self.surface)
    }
    pub fn show(&self, w: H) {
        self.flush();
        match backend() {
            Backend::X11 => x11::show_pixels(w, &self.buf, self.w, self.h),
            Backend::Wayland => wayland::show_pixels(w, &self.buf, self.w, self.h),
        }
    }
    pub fn save(&mut self, p: &str) {
        self.flush();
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
        self.flush();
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
        {
            ffi::safe_cairo_surface_mark_dirty(self.surface);
            let layout = ffi::safe_pango_cairo_create_layout(self.cr);
            let font = ffi::safe_pango_font_description_from_string(if bold {
                c"Inter, Noto Sans, Liberation Sans, Sans Bold".as_ptr()
            } else {
                c"Inter, Noto Sans, Liberation Sans, Sans".as_ptr()
            });
            ffi::safe_pango_font_description_set_absolute_size(font, self.px(size).max(9) as f64 * 960.);
            ffi::safe_pango_layout_set_font_description(layout, font);
            ffi::safe_pango_font_description_free(font);
            ffi::safe_pango_layout_set_width(layout, self.px(w) * 1024);
            ffi::safe_pango_layout_set_ellipsize(layout, 3);
            ffi::safe_pango_layout_set_single_paragraph_mode(layout, 1);
            ffi::safe_pango_layout_set_alignment(layout, align as i32);
            ffi::safe_pango_layout_set_text(layout, cs(s).as_ptr(), -1);
            let mut th = 0;
            ffi::safe_pango_layout_get_pixel_size(layout, null_mut(), &mut th);
            ffi::safe_cairo_move_to(
                self.cr,
                self.px(x) as f64,
                (self.px(y) + (self.px(h) - th) / 2) as f64,
            );
            let f = |n: u32| ((color >> n) & 255) as f64 / 255.;
            ffi::safe_cairo_set_source_rgb(self.cr, f(16), f(8), f(0));
            ffi::safe_pango_cairo_show_layout(self.cr, layout);
            ffi::safe_g_object_unref(layout);
            self.flush()
        }
    }
    /// Measure `s` in canvas buffer pixels using the same Pango font setup as [`Canvas::text`].
    pub fn text_size(&mut self, s: &str, w: i32, size: i32, bold: bool) -> (i32, i32) {
        let layout = ffi::safe_pango_cairo_create_layout(self.cr);
        let font = ffi::safe_pango_font_description_from_string(if bold {
            c"Inter, Noto Sans, Liberation Sans, Sans Bold".as_ptr()
        } else {
            c"Inter, Noto Sans, Liberation Sans, Sans".as_ptr()
        });
        let ht = self.px(size).max(9);
        ffi::safe_pango_font_description_set_absolute_size(font, ht as f64 * 960.);
        ffi::safe_pango_layout_set_font_description(layout, font);
        ffi::safe_pango_font_description_free(font);
        ffi::safe_pango_layout_set_width(layout, self.px(w).max(1) * 1024);
        ffi::safe_pango_layout_set_ellipsize(layout, 3);
        ffi::safe_pango_layout_set_single_paragraph_mode(layout, 1);
        let sample = if s.is_empty() { "|" } else { s };
        ffi::safe_pango_layout_set_text(layout, cs(sample).as_ptr(), -1);
        let (mut tw, mut th) = (0, 0);
        ffi::safe_pango_layout_get_pixel_size(layout, &mut tw, &mut th);
        ffi::safe_g_object_unref(layout);
        let tw = if s.is_empty() { 0 } else { tw.max(0) };
        (tw, th.max(ht))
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
pub fn test_global_hotkey(
    hwnd: H,
    wp: usize,
    ctrl: bool,
    shift: bool,
    alt: bool,
    super_key: bool,
) {
    match backend() {
        Backend::X11 => x11::test_global_hotkey(hwnd, wp, ctrl, shift, alt, super_key),
        Backend::Wayland => wayland::test_global_hotkey(hwnd, wp, ctrl, shift, alt, super_key),
    }
}