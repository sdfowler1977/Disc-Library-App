//! X11/XWayland window surfaces for the shared Dazzle renderer.
//! Load desktop libraries on first use so --serve and --import work without a display.
#![allow(non_snake_case)]
use disc_os_ffi::platform_linux as ffi;
use disc_os_ffi::platform_linux::P;
use std::{
    cell::RefCell,
    collections::VecDeque,
    path::PathBuf,
    ptr::null_mut,
    sync::{
        atomic::{AtomicBool, Ordering},

    },
};
pub use disc_os_ffi::platform_linux::H;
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
#[derive(Default)]
struct State {
    d: P,
    window: H,
    delete: H,
    ctrl: bool,
    shift: bool,
    hand: H,
    arrow: H,
    current: H,
    pending: VecDeque<Msg>,
    text: Option<Msg>,
    gtk: bool,
}
thread_local! {static STATE:RefCell<State>=RefCell::new(State::default());}
fn state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}
fn create(title: &str, hidden: bool, menu: bool) -> Result<(H, f32), String> {
    init_threads();
    state(|s| {
        QUIT.store(false, Ordering::Relaxed);
        if s.d.is_null() {
            s.d = ffi::safe_XOpenDisplay(null_mut())
        }
        if s.d.is_null() {
            if hidden {
                s.window = 1;
                return Ok((1, 1.));
            }
            return Err("Open Disc Library from a Linux desktop with X11 or XWayland.".into());
        }
        let d = s.d;
        let sc = ffi::safe_XDefaultScreen(d);
        let (sw, sh) = (ffi::safe_XDisplayWidth(d, sc), ffi::safe_XDisplayHeight(d, sc));
        let (mw, mh) = if menu { (760., 612.) } else { (1200., 750.) };
        let scale = (((sw - 30) as f32 / mw).min((sh - 82) as f32 / mh))
            .clamp(0.4, if menu { 1.25 } else { 1.0 });
        let (w, h) = ((mw * scale).round() as i32, (mh * scale).round() as i32);
        let win = ffi::safe_XCreateSimpleWindow(
            d,
            ffi::safe_XDefaultRootWindow(d),
            (sw - w) / 2,
            (sh - h) / 2,
            w as _,
            h as _,
            0,
            0,
            0x080e17,
        );
        s.window = win;
        s.delete = ffi::safe_XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
        ffi::safe_XSetWMProtocols(d, win, &mut s.delete, 1);
        ffi::safe_XStoreName(d, win, cs(title).as_ptr());
        ffi::safe_XSelectInput(d, win, 1 | 4 | 8 | 64 | 32768 | 131072);
        if menu {
            let mut hints = [0i32; 20];
            hints[0] = 16 | 32;
            hints[6..10].copy_from_slice(&[w, h, w, h]);
            ffi::safe_XSetWMNormalHints(d, win, hints.as_ptr());
        }
        s.hand = ffi::safe_XCreateFontCursor(d, 60);
        s.arrow = ffi::safe_XCreateFontCursor(d, 68);
        if !hidden {
            ffi::safe_XMapWindow(d, win);
        }
        ffi::safe_XFlush(d);
        Ok((win, scale))
    })
}
pub fn start(hidden: bool) -> H {
    { create("Disc Library", hidden, false) }
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        })
        .0
}
pub struct DvdWindow {
    pub hwnd: H,
    pub screen: H,
    pub scale: f32,
}
impl DvdWindow {
    pub fn create(title: &str, hidden: bool) -> Result<Self, String> {
        {
            let (hwnd, scale) = create(title, hidden, true)?;
            let px = |n: f32| (scale * n).round() as i32;
            let screen = state(|s| {
                if s.d.is_null() {
                    return 0;
                }
                let w = ffi::safe_XCreateSimpleWindow(
                    s.d,
                    hwnd,
                    px(20.),
                    px(58.),
                    px(720.) as _,
                    px(405.) as _,
                    0,
                    0,
                    0,
                );
                ffi::safe_XMapWindow(s.d, w);
                ffi::safe_XFlush(s.d);
                w
            });
            Ok(Self {
                hwnd,
                screen,
                scale,
            })
        }
    }
    pub fn focus(&self) { /* The child is a non-focusable video drawable. */
    }
}
impl Drop for DvdWindow {
    fn drop(&mut self) {
        state(|s| {
            if !s.d.is_null() {
                {
                    ffi::safe_XDestroyWindow(s.d, self.hwnd);
                    ffi::safe_XFlush(s.d);
                }
            }
        })
    }
}
pub fn GetClientRect(w: H, r: &mut Rect) {
    state(|s| {
        let (mut root, mut x, mut y, mut border, mut depth) = (0, 0, 0, 0, 0);
        if !s.d.is_null() {
            ffi::safe_XGetGeometry(
                s.d,
                w,
                &mut root,
                &mut x,
                &mut y,
                &mut r.r,
                &mut r.b,
                &mut border,
                &mut depth,
            );
        }
    })
}
pub fn cursor(hand: bool) {
    state(|s| {
        let c = if hand { s.hand } else { s.arrow };
        if s.current != c {
            ffi::safe_XDefineCursor(s.d, s.window, c);
            s.current = c;
        }
    })
}
/// Whether the bounds a monitor reports are already physical pixels.
///
/// The desktop reports the bounds of a monitor in the units of the screen it
/// draws on, so the density of the display travels with them.
pub fn display_bounds_are_physical() -> bool {
    false
}
pub fn GetKeyState(k: i32) -> i16 {
    state(|s| {
        if if k == 17 { s.ctrl } else { s.shift } {
            -1
        } else {
            0
        }
    })
}
pub fn TranslateMessage(_m: &Msg) {
    state(|s| {
        if let Some(m) = s.text.take() {
            s.pending.push_back(m)
        }
    })
}
pub fn DispatchMessageW(_m: &Msg) {
    state(|s| s.text = None)
}
#[cfg(test)]
pub fn test_key(hwnd: H, wp: usize) {
    state(|s| {
        s.pending.push_back(Msg {
            hwnd,
            id: 0x100,
            wp,
            lp: 0,
        })
    })
}
pub fn PeekMessageW(m: &mut Msg, _: H, _: u32, _: u32, _: u32) -> i32 {
    state(|s| {
        if let Some(msg) = s.pending.pop_front() {
            *m = msg;
            return 1;
        }
        if s.gtk {
            while ffi::safe_gtk_events_pending() != 0 {
                ffi::safe_gtk_main_iteration_do(0);
            }
        }
        if s.d.is_null() {
            return 0;
        }
        while ffi::safe_XPending(s.d) > 0 {
            let mut e = [0i64; 24];
            ffi::safe_XNextEvent(s.d, e.as_mut_ptr());
            *m = Msg {
                hwnd: e[4] as H,
                ..Msg::default()
            };
            s.text = None;
            match e[0] as i32 {
                2 => {
                    let mut symbol = 0;
                    let mut buf = [0u8; 32];
                    let n = ffi::safe_XLookupString(
                        e.as_mut_ptr(),
                        buf.as_mut_ptr(),
                        32,
                        &mut symbol,
                        null_mut(),
                    );
                    s.ctrl = e[10] & 4 != 0;
                    s.shift = e[10] & 1 != 0;
                    m.id = 0x100;
                    m.wp = match symbol {
                        0xff1b => 27,
                        0xff0d | 0xff8d => 13,
                        0xff09 | 0xfe20 => 9,
                        0xff51 => 37,
                        0xff52 => 38,
                        0xff53 => 39,
                        0xff54 => 40,
                        0xff08 => 8,
                        97..=122 => symbol as usize - 32,
                        _ => symbol as usize,
                    };
                    if !s.ctrl && n > 0 && (buf[0] >= 32 || buf[0] == 8) {
                        let ch = std::str::from_utf8(&buf[..n as usize])
                            .ok()
                            .and_then(|v| v.chars().next())
                            .unwrap_or(buf[0] as char);
                        s.text = Some(Msg {
                            id: 0x102,
                            wp: ch as usize,
                            ..*m
                        })
                    }
                }
                4 | 5 | 6 => {
                    if e[0] as i32 != 6 && (e[10] >> 32) as i32 != 1 {
                        continue;
                    }
                    m.id = match e[0] as i32 {
                        4 => 0x201,
                        5 => 0x202,
                        _ => 0x200,
                    };
                    m.lp = ((e[8] & 0xffff) | ((e[8] >> 16) & 0xffff0000)) as isize;
                }
                12 => m.id = 15,
                22 => m.id = 5,
                33 if e[7] as H == s.delete => QUIT.store(true, Ordering::Relaxed),
                _ => continue,
            }
            return 1;
        }
        0
    })
}
fn desktop() -> bool {
    state(|s| {
        if !s.gtk {
            s.gtk = ffi::safe_gtk_init_check(null_mut(), null_mut()) != 0
        }
        s.gtk
    })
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
pub fn pick_save(_: H, title: &str, default_name: &str) -> Option<PathBuf> {
    if !desktop() {
        return None;
    }
    let d = ffi::safe_gtk_file_chooser_native_new(
        cs(title).as_ptr(),
        null_mut(),
        1,
        c"Save".as_ptr(),
        c"Cancel".as_ptr(),
    );
    ffi::safe_gtk_file_chooser_set_do_overwrite_confirmation(d, 1);
    if !default_name.is_empty() {
        ffi::safe_gtk_file_chooser_set_current_name(d, cs(default_name).as_ptr());
    }
    let p = if ffi::safe_gtk_native_dialog_run(d) == -3 {
        ffi::take_glib_string(ffi::safe_gtk_file_chooser_get_filename(d)).map(PathBuf::from)
    } else {
        None
    };
    ffi::safe_gtk_native_dialog_destroy(d);
    ffi::safe_g_object_unref(d);
    p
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
        let c = ffi::safe_gtk_clipboard_get(ffi::safe_gdk_atom_intern_static_string(c"CLIPBOARD".as_ptr()));
        if let Some(t) = text {
            ffi::safe_gtk_clipboard_set_text(c, cs(t).as_ptr(), -1);
            ffi::safe_gtk_clipboard_store(c);
            t.into()
        } else {
            ffi::take_glib_string(ffi::safe_gtk_clipboard_wait_for_text(c)).unwrap_or_default()
        }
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
        {
            let mut buf = vec![0u32; (w * h) as usize];
            let surface =
                ffi::safe_cairo_image_surface_create_for_data(buf.as_mut_ptr().cast(), 1, w, h, w * 4);
            Self {
                w,
                h,
                scale: (w as f32 / 1200.).min(h as f32 / 750.),
                buf,
                surface,
                cr: ffi::safe_cairo_create(surface),
            }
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
        state(|s| {
            if s.d.is_null() {
                return;
            }
            let d = s.d;
            let sc = ffi::safe_XDefaultScreen(d);
            let image = ffi::safe_XCreateImage(
                d,
                ffi::safe_XDefaultVisual(d, sc),
                ffi::safe_XDefaultDepth(d, sc) as _,
                2,
                0,
                self.buf.as_ptr() as P,
                self.w as _,
                self.h as _,
                32,
                self.w * 4,
            );
            if !image.is_null() {
                ffi::safe_XPutImage(
                    d,
                    w,
                    ffi::safe_XDefaultGC(d, sc),
                    image,
                    0,
                    0,
                    0,
                    0,
                    self.w as _,
                    self.h as _,
                );
                // XImage.data is borrowed from Vec and must not be freed by Xlib.
                ffi::ximage_detach_data(image);
                ffi::safe_XDestroyImage(image);
                ffi::safe_XFlush(d);
            }
        })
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
                c"Sans Bold".as_ptr()
            } else {
                c"Sans".as_ptr()
            });
            ffi::safe_pango_font_description_set_absolute_size(font, self.px(size).max(1) as f64 * 960.);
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
