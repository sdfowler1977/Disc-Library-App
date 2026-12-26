//! X11/XWayland window surfaces, pure-Rust UI text/canvas rendering, native X11
//! clipboard, and self-contained modal dialogs (zero GTK, Cairo, Pango, or GIO).
//! The X11 display connection opens on first use so `--serve` and headless commands work without a display.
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
    clipboard_text: String,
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
                30 => {
                    ffi::safe_respond_selection_request(s.d, &e, &s.clipboard_text);
                    continue;
                }
                33 if e[7] as H == s.delete => QUIT.store(true, Ordering::Relaxed),
                _ => continue,
            }
            return 1;
        }
        0
    })
}

fn create_modal_x11_window(d: P, title: &str, w: i32, h: i32) -> (H, H) {
    let sc = ffi::safe_XDefaultScreen(d);
    let sw = ffi::safe_XDisplayWidth(d, sc);
    let sh = ffi::safe_XDisplayHeight(d, sc);
    let win = ffi::safe_XCreateSimpleWindow(
        d,
        ffi::safe_XDefaultRootWindow(d),
        ((sw - w) / 2).max(0),
        ((sh - h) / 2).max(0),
        w as u32,
        h as u32,
        1,
        0x252e3f,
        0x11151e,
    );
    let mut delete_atom = ffi::safe_XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
    ffi::safe_XSetWMProtocols(d, win, &mut delete_atom, 1);
    let title_cs = cs(title);
    ffi::safe_XStoreName(d, win, title_cs.as_ptr());
    ffi::safe_XSelectInput(d, win, 1 | 4 | 8 | 32768);
    let mut hints = [0i32; 20];
    hints[0] = 16 | 32;
    hints[6..10].copy_from_slice(&[w, h, w, h]);
    ffi::safe_XSetWMNormalHints(d, win, hints.as_ptr());
    ffi::safe_XMapWindow(d, win);
    ffi::safe_XRaiseWindow(d, win);
    ffi::safe_XFlush(d);
    (win, delete_atom)
}

fn fill_modal_rect(canvas: &mut Canvas, x: i32, y: i32, w: i32, h: i32, col: u32) {
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(canvas.w);
    let y1 = (y + h).min(canvas.h);
    for py in y0..y1 {
        let start = (py * canvas.w + x0) as usize;
        let end = (py * canvas.w + x1) as usize;
        canvas.buf[start..end].fill(col);
    }
}

/// Self-contained pure-Rust X11 modal file/folder chooser dialog (zero GTK).
pub fn pick(_: H, folder: bool, title: &str) -> Option<PathBuf> {
    let d = state(|s| {
        if s.d.is_null() {
            s.d = ffi::safe_XOpenDisplay(null_mut());
        }
        s.d
    });
    if d.is_null() {
        return None;
    }
    let (w, h) = (680i32, 460i32);
    let (dlg, delete_atom) = create_modal_x11_window(d, title, w, h);
    let mut dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("/"));
    let mut selected: usize = 0;
    let mut scroll: usize = 0;
    let mut canvas = Canvas::new_scaled(w, h, 1.0);
    let visible_rows = 12usize;

    let read_entries = |cur: &PathBuf| -> Vec<(String, PathBuf, bool)> {
        let mut items = Vec::new();
        if let Some(parent) = cur.parent() {
            items.push((".. (Parent folder)".to_owned(), parent.to_path_buf(), true));
        }
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        if let Ok(rd) = std::fs::read_dir(cur) {
            for ent in rd.flatten() {
                let p = ent.path();
                let name = ent.file_name().to_string_lossy().into_owned();
                if p.is_dir() {
                    dirs.push((format!("[DIR] {name}"), p, true));
                } else if !folder {
                    files.push((name, p, false));
                }
            }
        }
        dirs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
        files.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
        items.extend(dirs);
        items.extend(files);
        items
    };

    let mut entries = read_entries(&dir);
    let mut chosen: Option<PathBuf> = None;

    let render = |c: &mut Canvas,
                  cur: &PathBuf,
                  items: &[(String, PathBuf, bool)],
                  sel: usize,
                  scr: usize| {
        fill_modal_rect(c, 0, 0, w, h, 0x11151e);
        fill_modal_rect(c, 16, 14, w - 32, 30, 0x0e121a);
        c.text(24, 16, w - 48, 26, &cur.display().to_string(), 13, true, 0xf0f4fa, 0);
        fill_modal_rect(c, 16, 54, w - 32, 336, 0x0b0e14);
        for row in 0..visible_rows {
            let idx = scr + row;
            if idx >= items.len() {
                break;
            }
            let ry = 58 + (row as i32) * 27;
            if idx == sel {
                fill_modal_rect(c, 20, ry, w - 40, 25, 0x143342);
            }
            let col = if items[idx].2 { 0x3ad6e8 } else { 0xf0f4fa };
            c.text(28, ry, w - 56, 25, &items[idx].0, 13, idx == sel, col, 0);
        }
        // Bottom action buttons: Cancel (left), Choose (right).
        fill_modal_rect(c, w - 236, h - 52, 100, 34, 0x252e3f);
        c.text(w - 236, h - 52, 100, 34, "Cancel", 13, true, 0xf0f4fa, 1);
        fill_modal_rect(c, w - 124, h - 52, 108, 34, 0x3ad6e8);
        c.text(w - 124, h - 52, 108, 34, "Choose", 13, true, 0x07141d, 1);
        c.show(dlg);
    };

    render(&mut canvas, &dir, &entries, selected, scroll);
    loop {
        let mut e = [0i64; 24];
        ffi::safe_XNextEvent(d, e.as_mut_ptr());
        let ev_type = e[0] as i32;
        if ev_type == 33 && e[7] as H == delete_atom {
            break;
        }
        if ev_type == 12 {
            render(&mut canvas, &dir, &entries, selected, scroll);
            continue;
        }
        if ev_type == 2 {
            let mut sym = 0;
            let mut buf = [0u8; 16];
            let _ = ffi::safe_XLookupString(e.as_mut_ptr(), buf.as_mut_ptr(), 16, &mut sym, null_mut());
            match sym {
                0xff1b => break, // Escape
                0xff52 => {
                    selected = selected.saturating_sub(1);
                    if selected < scroll {
                        scroll = selected;
                    }
                }
                0xff54 => {
                    if selected + 1 < entries.len() {
                        selected += 1;
                        if selected >= scroll + visible_rows {
                            scroll = selected + 1 - visible_rows;
                        }
                    }
                }
                0xff08 => {
                    if let Some(p) = dir.parent() {
                        dir = p.to_path_buf();
                        entries = read_entries(&dir);
                        selected = 0;
                        scroll = 0;
                    }
                }
                0xff0d | 0xff8d => {
                    if let Some((_, p, is_dir)) = entries.get(selected).cloned() {
                        if is_dir && (!folder || entries[selected].0.starts_with("..")) {
                            dir = p;
                            entries = read_entries(&dir);
                            selected = 0;
                            scroll = 0;
                        } else {
                            chosen = Some(p);
                            break;
                        }
                    } else if folder {
                        chosen = Some(dir.clone());
                        break;
                    }
                }
                _ => {}
            }
            render(&mut canvas, &dir, &entries, selected, scroll);
        } else if ev_type == 4 {
            let btn = (e[10] >> 32) as i32;
            let mx = (e[8] & 0xffff) as i16 as i32;
            let my = ((e[8] >> 32) & 0xffff) as i16 as i32;
            if btn == 4 {
                scroll = scroll.saturating_sub(1);
            } else if btn == 5 {
                if scroll + visible_rows < entries.len() {
                    scroll += 1;
                }
            } else if btn == 1 {
                if my >= h - 52 && my <= h - 18 {
                    if mx >= w - 236 && mx <= w - 136 {
                        break;
                    }
                    if mx >= w - 124 && mx <= w - 16 {
                        chosen = if folder {
                            entries
                                .get(selected)
                                .filter(|(lbl, _, is_d)| *is_d && !lbl.starts_with(".."))
                                .map(|(_, p, _)| p.clone())
                                .or_else(|| Some(dir.clone()))
                        } else {
                            entries
                                .get(selected)
                                .filter(|(_, _, is_d)| !*is_d)
                                .map(|(_, p, _)| p.clone())
                        };
                        break;
                    }
                } else if my >= 58 && my < 58 + (visible_rows as i32) * 27 {
                    let idx = scroll + ((my - 58) / 27) as usize;
                    if idx < entries.len() {
                        if idx == selected && entries[idx].2 {
                            dir = entries[idx].1.clone();
                            entries = read_entries(&dir);
                            selected = 0;
                            scroll = 0;
                        } else {
                            selected = idx;
                        }
                    }
                }
            }
            render(&mut canvas, &dir, &entries, selected, scroll);
        }
    }
    ffi::safe_XDestroyWindow(d, dlg);
    ffi::safe_XFlush(d);
    chosen
}

/// Self-contained pure-Rust X11 modal confirmation dialog (zero GTK).
pub fn confirm(_: H, msg: &str) -> bool {
    let d = state(|s| {
        if s.d.is_null() {
            s.d = ffi::safe_XOpenDisplay(null_mut());
        }
        s.d
    });
    if d.is_null() {
        return false;
    }
    let (w, h) = (520i32, 180i32);
    let (dlg, delete_atom) = create_modal_x11_window(d, "Confirm", w, h);
    let mut canvas = Canvas::new_scaled(w, h, 1.0);
    let render = |c: &mut Canvas| {
        fill_modal_rect(c, 0, 0, w, h, 0x11151e);
        fill_modal_rect(c, 16, 16, w - 32, 92, 0x141923);
        c.text(28, 28, w - 56, 68, msg, 14, false, 0xf0f4fa, 0);
        fill_modal_rect(c, w - 236, h - 52, 100, 34, 0x252e3f);
        c.text(w - 236, h - 52, 100, 34, "Cancel", 13, true, 0xf0f4fa, 1);
        fill_modal_rect(c, w - 124, h - 52, 108, 34, 0x3ad6e8);
        c.text(w - 124, h - 52, 108, 34, "Confirm", 13, true, 0x07141d, 1);
        c.show(dlg);
    };
    render(&mut canvas);
    let mut accepted = false;
    loop {
        let mut e = [0i64; 24];
        ffi::safe_XNextEvent(d, e.as_mut_ptr());
        let ev_type = e[0] as i32;
        if ev_type == 33 && e[7] as H == delete_atom {
            break;
        }
        if ev_type == 12 {
            render(&mut canvas);
        } else if ev_type == 2 {
            let mut sym = 0;
            let mut buf = [0u8; 16];
            let _ = ffi::safe_XLookupString(e.as_mut_ptr(), buf.as_mut_ptr(), 16, &mut sym, null_mut());
            match sym {
                0xff0d | 0xff8d | 121 | 89 => {
                    accepted = true;
                    break;
                }
                0xff1b | 110 | 78 => break,
                _ => {}
            }
        } else if ev_type == 4 && ((e[10] >> 32) as i32) == 1 {
            let mx = (e[8] & 0xffff) as i16 as i32;
            let my = ((e[8] >> 32) & 0xffff) as i16 as i32;
            if my >= h - 52 && my <= h - 18 {
                if mx >= w - 124 && mx <= w - 16 {
                    accepted = true;
                    break;
                }
                if mx >= w - 236 && mx <= w - 136 {
                    break;
                }
            }
        }
    }
    ffi::safe_XDestroyWindow(d, dlg);
    ffi::safe_XFlush(d);
    accepted
}

/// Native X11 `CLIPBOARD` selection read/write (zero GTK).
pub fn clip(win: H, text: Option<&str>) -> String {
    state(|s| {
        if let Some(t) = text {
            s.clipboard_text = t.to_owned();
            if !s.d.is_null() && win > 1 {
                let clipboard = ffi::safe_XInternAtom(s.d, c"CLIPBOARD".as_ptr(), 0);
                ffi::safe_XSetSelectionOwner(s.d, clipboard, win, 0);
                ffi::safe_XFlush(s.d);
            }
            return t.to_owned();
        }
        if s.d.is_null() || win <= 1 {
            return s.clipboard_text.clone();
        }
        let d = s.d;
        let clipboard = ffi::safe_XInternAtom(d, c"CLIPBOARD".as_ptr(), 0);
        let owner = ffi::safe_XGetSelectionOwner(d, clipboard);
        if owner == 0 || owner == win {
            return s.clipboard_text.clone();
        }
        let utf8 = ffi::safe_XInternAtom(d, c"UTF8_STRING".as_ptr(), 0);
        let prop = ffi::safe_XInternAtom(d, c"DISC_CLIPBOARD_PROP".as_ptr(), 0);
        ffi::safe_XDeleteProperty(d, win, prop);
        ffi::safe_XConvertSelection(d, clipboard, utf8, prop, win, 0);
        ffi::safe_XFlush(d);
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        while std::time::Instant::now() < deadline {
            if ffi::safe_XPending(d) > 0 {
                let mut e = [0i64; 24];
                ffi::safe_XNextEvent(d, e.as_mut_ptr());
                if e[0] as i32 == 31 {
                    let reply_prop = ffi::xselection_notify_property(&e);
                    if reply_prop != 0 {
                        if let Some(xp) = ffi::safe_XGetWindowProperty(d, win, reply_prop, 0, 65536, 1, 0) {
                            let bytes: Vec<u8> = xp.atoms.into_iter().map(|b| b as u8).collect();
                            return String::from_utf8_lossy(&bytes).into_owned();
                        }
                    }
                    break;
                }
            } else {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        s.clipboard_text.clone()
    })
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
                // XImage.data is borrowed from Vec and must not be freed by Xlib.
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
        let px = self.px(x);
        let py = self.px(y);
        let pw = self.px(w);
        let ph = self.px(h);
        let psz = self.px(size).max(9) as f32;
        disc_library::ui_font::draw_text_u32(
            &mut self.buf,
            self.w,
            self.h,
            px,
            py,
            pw,
            ph,
            s,
            psz,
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
