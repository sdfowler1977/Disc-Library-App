//! Pure-Rust X11/XWayland window surfaces, text rendering, and modal dialogs.
//! Zero runtime dependency on libX11, GTK, Cairo, or Pango.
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
    alt: bool,
    super_key: bool,
    focused: bool,
    hidden: bool,
    grabbed: Vec<(i32, u32)>,
    hand: H,
    arrow: H,
    current: H,
    pending: VecDeque<Msg>,
    text: Option<Msg>,
}
thread_local! {static STATE:RefCell<State>=RefCell::new(State::default());}
fn state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}
fn create(
    title: &str,
    hidden: bool,
    menu: bool,
    desired: Option<(u32, u32, u32)>,
) -> Result<(H, f32), String> {
    init_threads();
    state(|s| {
        QUIT.store(false, Ordering::Relaxed);
        if s.d.is_null() {
            s.d = ffi::safe_XOpenDisplay(null_mut())
        }
        if s.d.is_null() {
            if hidden {
                s.window = 1;
                s.focused = true;
                return Ok((1, 1.));
            }
            return Err("Open Disc Library from a Linux desktop with X11 or XWayland.".into());
        }
        let d = s.d;
        let sc = ffi::safe_XDefaultScreen(d);
        let (sw, sh) = (ffi::safe_XDisplayWidth(d, sc), ffi::safe_XDisplayHeight(d, sc));
        let env_scale = std::env::var("GDK_SCALE")
            .ok()
            .or_else(|| std::env::var("QT_SCALE_FACTOR").ok())
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.5 && *v <= 3.0)
            .unwrap_or_else(|| if sw >= 2560 && sh >= 1440 { 1.25 } else { 1.0 });
        let (w, h, scale) = if menu {
            let dpi = disc_os_ffi::capture_devices::desktop_dpi_x1000()
                .filter(|&v| v > 0)
                .map(|v| v as f32 / 1000.0)
                .unwrap_or(crate::layout_scaling::DPI_BASELINE);
            let display_scale = crate::layout_scaling::DisplayScale::from_dpi(dpi).factor();
            let (mw, mh) = (760.0_f32, 612.0_f32);
            let fit_scale = ((sw - 30).max(1) as f32 / mw).min((sh - 82).max(1) as f32 / mh);
            let s = display_scale.min(fit_scale).min(env_scale).clamp(0.4, 1.5);
            ((mw * s).round().max(1.0) as i32, (mh * s).round().max(1.0) as i32, s)
        } else {
            let (target_w, target_h, margin) = desired.unwrap_or_else(|| {
                let dpi = disc_os_ffi::capture_devices::desktop_dpi_x1000()
                    .filter(|&v| v > 0)
                    .map(|v| v as f32 / 1000.0)
                    .unwrap_or(crate::layout_scaling::DPI_BASELINE);
                let target = crate::layout_scaling::GuiLayoutTarget::resolve(
                    crate::layout_scaling::DESIGN_WIDTH as u32,
                    crate::layout_scaling::DESIGN_HEIGHT as u32,
                    dpi,
                    None,
                    24,
                );
                (
                    target.physical_width,
                    target.physical_height,
                    target.physical_margin,
                )
            });
            // The desktop session's toolkit scale hint caps how large the
            // auto-resolved window may grow, so it never outgrows what the
            // session itself renders at. An explicit saved target is used as
            // given.
            let (target_w, target_h) = if desired.is_none() {
                let target_scale = (target_w as f32 / crate::layout_scaling::DESIGN_WIDTH)
                    .min(target_h as f32 / crate::layout_scaling::DESIGN_HEIGHT);
                let shrink = if target_scale > env_scale && target_scale > 0.0 {
                    env_scale / target_scale
                } else {
                    1.0
                };
                (
                    ((target_w as f32) * shrink).round().max(1.0) as u32,
                    ((target_h as f32) * shrink).round().max(1.0) as u32,
                )
            } else {
                (target_w, target_h)
            };
            let (fw, fh) = crate::layout_scaling::fit_gui_window(
                target_w.max(1),
                target_h.max(1),
                sw.max(1) as u32,
                sh.max(1) as u32,
                margin,
            );
            let fw = fw.max(1) as i32;
            let fh = fh.max(1) as i32;
            let s = (fw as f32 / crate::layout_scaling::DESIGN_WIDTH)
                .min(fh as f32 / crate::layout_scaling::DESIGN_HEIGHT)
                .clamp(
                    crate::layout_scaling::MIN_LAYOUT_SCALE,
                    crate::layout_scaling::MAX_LAYOUT_SCALE,
                );
            (fw, fh, s)
        };
        let win = ffi::safe_XCreateSimpleWindow(
            d,
            ffi::safe_XDefaultRootWindow(d),
            ((sw - w) / 2).max(0),
            ((sh - h) / 2).max(0),
            w as _,
            h as _,
            0,
            0,
            0x080e17,
        );
        s.window = win;
        s.hidden = hidden;
        s.focused = true;
        s.delete = ffi::safe_XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
        ffi::safe_XSetWMProtocols(d, win, &mut s.delete, 1);
        let title_cs = cs(title);
        ffi::safe_XStoreName(d, win, title_cs.as_ptr());
        // Set UTF-8 _NET_WM_NAME and WM_CLASS so X11/Wayland docks & taskbars group properly.
        let net_wm_name = ffi::safe_XInternAtom(d, c"_NET_WM_NAME".as_ptr(), 0);
        let utf8_string = ffi::safe_XInternAtom(d, c"UTF8_STRING".as_ptr(), 0);
        if net_wm_name != 0 && utf8_string != 0 {
            let bytes = title.as_bytes();
            ffi::safe_XChangeProperty(d, win, net_wm_name, utf8_string, 8, 0, bytes.as_ptr(), bytes.len() as i32);
        }
        let wm_class = ffi::safe_XInternAtom(d, c"WM_CLASS".as_ptr(), 0);
        let string_atom = ffi::safe_XInternAtom(d, c"STRING".as_ptr(), 0);
        if wm_class != 0 && string_atom != 0 {
            let cls = b"disc-library\0DiscLibrary\0";
            ffi::safe_XChangeProperty(d, win, wm_class, string_atom, 8, 0, cls.as_ptr(), cls.len() as i32);
        }
        ffi::safe_XSelectInput(d, win, 1 | 2 | 4 | 8 | 64 | 32768 | 131072 | 2097152);
        if menu {
            let mut hints = [0i32; 20];
            hints[0] = 16 | 32;
            hints[6..10].copy_from_slice(&[w, h, w, h]);
            ffi::safe_XSetWMNormalHints(d, win, hints.as_ptr());
        } else {
            // Set PMinSize (960x600) so resizing preserves Pro Studio dock proportions.
            let mut hints = [0i32; 20];
            hints[0] = 16; // PMinSize
            hints[6] = 960.min(w);
            hints[7] = 600.min(h);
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
#[cfg(test)]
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
    state(|s| {
        if s.d.is_null() || s.hidden || win <= 1 {
            return;
        }
        let d = s.d;
        let sc = ffi::safe_XDefaultScreen(d);
        let sw = ffi::safe_XDisplayWidth(d, sc).max(1) as u32;
        let sh = ffi::safe_XDisplayHeight(d, sc).max(1) as u32;
        let (fw, fh) = crate::layout_scaling::fit_gui_window(
            target_w.max(1),
            target_h.max(1),
            sw,
            sh,
            margin,
        );
        ffi::safe_XResizeWindow(d, win, fw.max(1), fh.max(1));
        ffi::safe_XFlush(d);
    });
}
pub struct DvdWindow {
    pub hwnd: H,
    pub screen: H,
    pub scale: f32,
}
impl DvdWindow {
    pub fn create(title: &str, hidden: bool) -> Result<Self, String> {
        {
            let (hwnd, scale) = create(title, hidden, true, None)?;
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
        let held = match k {
            16 => s.shift,
            17 => s.ctrl,
            18 => s.alt,
            91 | 92 => s.super_key,
            _ => false,
        };
        if held {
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
#[cfg(test)]
pub fn test_key_chord(
    hwnd: H,
    wp: usize,
    pressed: bool,
    ctrl: bool,
    shift: bool,
    alt: bool,
    super_key: bool,
) {
    state(|s| {
        s.ctrl = ctrl;
        s.shift = shift;
        s.alt = alt;
        s.super_key = super_key;
        s.pending.push_back(Msg {
            hwnd,
            id: if pressed { 0x100 } else { 0x101 },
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
                2 | 3 => {
                    let pressed = e[0] as i32 == 2;
                    let mut symbol = 0;
                    let mut buf = [0u8; 32];
                    let n = ffi::safe_XLookupString(
                        e.as_mut_ptr(),
                        buf.as_mut_ptr(),
                        32,
                        &mut symbol,
                        null_mut(),
                    );
                    s.shift = e[10] & 1 != 0;
                    s.ctrl = e[10] & 4 != 0;
                    s.alt = e[10] & 8 != 0;
                    s.super_key = e[10] & 64 != 0;
                    let vk = match symbol {
                        0xff1b => 27,
                        0xff0d | 0xff8d => 13,
                        0xff09 | 0xfe20 => 9,
                        0xff50 => 36,
                        0xff51 => 37,
                        0xff52 => 38,
                        0xff53 => 39,
                        0xff54 => 40,
                        0xff55 => 33,
                        0xff56 => 34,
                        0xff57 => 35,
                        0xff63 => 45,
                        0xffff => 46,
                        0xff08 => 8,
                        0xffbe..=0xffd5 => 112 + (symbol as usize - 0xffbe),
                        0xffe1 | 0xffe2 => 16,
                        0xffe3 | 0xffe4 => 17,
                        0xffe9 | 0xffea => 18,
                        0xffeb | 0xffec => 91,
                        97..=122 => symbol as usize - 32,
                        _ => symbol as usize,
                    };
                    if e[4] as H != s.window {
                        // Root-window XGrabKey event while unfocused: deliver as WM_HOTKEY (0x0312).
                        if !pressed {
                            continue;
                        }
                        let mut wmods = 0usize;
                        if s.alt {
                            wmods |= 1;
                        }
                        if s.ctrl {
                            wmods |= 2;
                        }
                        if s.shift {
                            wmods |= 4;
                        }
                        if s.super_key {
                            wmods |= 8;
                        }
                        m.id = 0x0312;
                        m.wp = vk;
                        m.lp = (wmods | ((vk & 0xffff) << 16)) as isize;
                        return 1;
                    }
                    m.id = if pressed { 0x100 } else { 0x101 };
                    m.wp = vk;
                    if pressed
                        && !s.ctrl
                        && !s.alt
                        && !s.super_key
                        && n > 0
                        && (buf[0] >= 32 || buf[0] == 8)
                    {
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
                9 => {
                    s.focused = true;
                    continue;
                }
                10 => {
                    s.focused = false;
                    continue;
                }
                4 | 5 | 6 => {
                    let ev_type = e[0] as i32;
                    let button = (e[10] >> 32) as i32;
                    if ev_type == 4 && (button == 4 || button == 5) {
                        // Translate X11 mouse wheel (Button4=up, Button5=down) to Win32 WM_MOUSEWHEEL (0x020A).
                        let wheel_delta: i16 = if button == 4 { 120 } else { -120 };
                        m.id = 0x020A;
                        m.wp = ((wheel_delta as u16) as usize) << 16;
                        m.lp = ((e[8] & 0xffff) | ((e[8] >> 16) & 0xffff0000)) as isize;
                    } else {
                        if ev_type != 6 && button != 1 {
                            continue;
                        }
                        m.id = match ev_type {
                            4 => 0x201,
                            5 => 0x202,
                            _ => 0x200,
                        };
                        m.lp = ((e[8] & 0xffff) | ((e[8] >> 16) & 0xffff0000)) as isize;
                    }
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
    let d = state(|s| s.d);
    if !d.is_null() {
        return Some(d);
    }
    let opened = ffi::safe_XOpenDisplay(null_mut());
    if opened.is_null() {
        None
    } else {
        state(|s| s.d = opened);
        Some(opened)
    }
}

pub fn pick(_: H, folder: bool, title: &str) -> Option<PathBuf> {
    let d = modal_display()?;
    let sc = ffi::safe_XDefaultScreen(d);
    let (sw, sh) = (ffi::safe_XDisplayWidth(d, sc), ffi::safe_XDisplayHeight(d, sc));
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
            for (idx, (label, _, is_dir)) in entries.iter().skip(start).take(visible_rows).enumerate() {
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
    let (sw, sh) = (ffi::safe_XDisplayWidth(d, sc), ffi::safe_XDisplayHeight(d, sc));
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
    let (d, w) = state(|s| (s.d, if win > 1 { win } else { s.window }));
    if let Some(t) = text {
        ffi::clipboard_set_text(d, w, t);
        t.into()
    } else {
        ffi::clipboard_get_text(d, w)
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
                // XImage.data is borrowed from Vec and must not be freed.
                ffi::ximage_detach_data(image);
                ffi::safe_XDestroyImage(image);
                ffi::safe_XFlush(d);
            }
        })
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
    state(|s| {
        s.pending.push_back(Msg {
            hwnd,
            id: 0x100,
            wp: key,
            lp: 0,
        });
    });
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

fn key_token_to_x11_keysym(token: &str) -> Option<H> {
    let lower = token.trim().to_ascii_lowercase();
    if lower.len() == 1 {
        let b = lower.as_bytes()[0];
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            return Some(b as H);
        }
    }
    if let Some(num) = lower.strip_prefix('f').and_then(|s| s.parse::<usize>().ok()) {
        if (1..=24).contains(&num) {
            return Some((0xffbe + num - 1) as H);
        }
    }
    match lower.as_str() {
        "space" => Some(0x0020),
        "enter" | "return" => Some(0xff0d),
        "escape" | "esc" => Some(0xff1b),
        "tab" => Some(0xff09),
        "backspace" => Some(0xff08),
        "home" => Some(0xff50),
        "left" => Some(0xff51),
        "up" => Some(0xff52),
        "right" => Some(0xff53),
        "down" => Some(0xff54),
        "pageup" => Some(0xff55),
        "pagedown" => Some(0xff56),
        "end" => Some(0xff57),
        "insert" => Some(0xff63),
        "delete" => Some(0xffff),
        _ => None,
    }
}

/// True when `win` currently holds input focus on the X11 desktop (or in unit tests).
pub fn window_is_focused(win: H) -> bool {
    state(|s| {
        if s.d.is_null() || win <= 1 || s.hidden {
            return s.focused;
        }
        let mut focus_win: H = 0;
        let mut revert = 0i32;
        ffi::safe_XGetInputFocus(s.d, &mut focus_win, &mut revert);
        if focus_win > 1 {
            s.focused = focus_win == win;
        }
        s.focused
    })
}

/// Synchronize OS-level X11 global key grabs (`XGrabKey` on the root window,
/// covering CapsLock/NumLock combinations) with the active hotkey profile.
pub fn sync_global_hotkeys(
    _win: H,
    strokes: &[disc_library::hotkey_macros::KeyStroke],
    enabled: bool,
) -> usize {
    use disc_library::hotkey_macros::Modifier;
    state(|s| {
        if s.d.is_null() {
            s.grabbed.clear();
            return 0;
        }
        let d = s.d;
        let root = ffi::safe_XDefaultRootWindow(d);
        for (keycode, mask) in s.grabbed.drain(..) {
            ffi::safe_ungrab_key(d, keycode, mask, root);
        }
        if !enabled {
            ffi::safe_XFlush(d);
            return 0;
        }
        let mut count = 0usize;
        for stroke in strokes {
            let Some(keysym) = key_token_to_x11_keysym(stroke.key()) else {
                continue;
            };
            let keycode = ffi::safe_XKeysymToKeycode(d, keysym) as i32;
            if keycode <= 0 {
                continue;
            }
            let mut base_mods = 0u32;
            for m in stroke.modifiers() {
                match m {
                    Modifier::Shift => base_mods |= 1,
                    Modifier::Control => base_mods |= 4,
                    Modifier::Alt => base_mods |= 8,
                    Modifier::Super => base_mods |= 64,
                }
            }
            let mut grabbed_any = false;
            for lock_mask in [0u32, 2, 16, 18] {
                let full_mask = base_mods | lock_mask;
                if ffi::safe_grab_key(d, keycode, full_mask, root) {
                    s.grabbed.push((keycode, full_mask));
                    grabbed_any = true;
                }
            }
            if grabbed_any {
                count += 1;
            }
        }
        ffi::safe_XFlush(d);
        count
    })
}

#[cfg(test)]
pub fn test_set_window_focused(focused: bool) {
    state(|s| s.focused = focused)
}

#[cfg(test)]
pub fn test_global_hotkey(
    hwnd: H,
    wp: usize,
    ctrl: bool,
    shift: bool,
    alt: bool,
    super_key: bool,
) {
    let mut wmods = 0usize;
    if alt {
        wmods |= 1;
    }
    if ctrl {
        wmods |= 2;
    }
    if shift {
        wmods |= 4;
    }
    if super_key {
        wmods |= 8;
    }
    state(|s| {
        s.pending.push_back(Msg {
            hwnd,
            id: 0x0312,
            wp,
            lp: (wmods | ((wp & 0xffff) << 16)) as isize,
        })
    })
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

/// Translate an X11 window message or global hotkey message (`0x0312`) into a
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
