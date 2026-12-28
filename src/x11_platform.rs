//! X11/XWayland window surfaces for the shared Dazzle renderer — the X11
//! backend behind the `native` facade in `linux_platform.rs`.
//! Load desktop libraries on first use so --serve and --import work without a display.
#![allow(non_snake_case)]
use disc_os_ffi::platform_linux as ffi;
use disc_os_ffi::platform_linux::P;
use std::{
    cell::RefCell,
    collections::VecDeque,
    ptr::null_mut,
    sync::atomic::Ordering,
};
use super::{Msg, QUIT, Rect};
use disc_os_ffi::platform_linux::H;
fn cs(s: &str) -> std::ffi::CString {
    ffi::make_cstring(s)
}
#[derive(Default)]
pub(crate) struct State {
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
    /// Active root-window global hotkey presses `(keycode, vk, wmods)`, so a
    /// modifier-first release still delivers the pressed stroke's modifiers
    /// and virtual key.
    active_global_hotkeys: Vec<(u32, usize, usize)>,
    hand: H,
    arrow: H,
    current: H,
    pub(crate) pending: VecDeque<Msg>,
    text: Option<Msg>,
}
thread_local! {static STATE:RefCell<State>=RefCell::new(State::default());}
pub(crate) fn state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}
pub(crate) fn ensure_display() -> Option<P> {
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
pub(crate) fn display_and_window(win: H) -> (P, H) {
    state(|s| (s.d, if win > 1 { win } else { s.window }))
}
pub(crate) fn create(
    title: &str,
    hidden: bool,
    menu: bool,
    desired: Option<(u32, u32, u32)>,
) -> Result<(H, f32), String> {
    ffi::init_threads();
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
pub(crate) fn resize_window(win: H, target_w: u32, target_h: u32, margin: u32) {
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
/// Create the non-focusable child video drawable inside a DVD preview window.
/// Returns 0 when no X connection is open (hidden or unit-test mode).
pub(crate) fn create_video_child(hwnd: H, scale: f32) -> H {
    let px = |n: f32| (scale * n).round() as i32;
    state(|s| {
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
    })
}
pub(crate) fn destroy_window(hwnd: H) {
    state(|s| {
        if !s.d.is_null() {
            {
                ffi::safe_XDestroyWindow(s.d, hwnd);
                ffi::safe_XFlush(s.d);
            }
        }
    })
}
pub(crate) fn GetClientRect(w: H, r: &mut Rect) {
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
pub(crate) fn focus_window(w: H) {
    if w == 0 {
        return;
    }
    state(|s| {
        if !s.d.is_null() {
            ffi::safe_XMapWindow(s.d, w);
            ffi::safe_XFlush(s.d);
        }
    });
}
pub(crate) fn cursor(hand: bool) {
    state(|s| {
        let c = if hand { s.hand } else { s.arrow };
        if s.current != c {
            ffi::safe_XDefineCursor(s.d, s.window, c);
            s.current = c;
        }
    })
}
pub(crate) fn GetKeyState(k: i32) -> i16 {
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
pub(crate) fn TranslateMessage(_m: &Msg) {
    state(|s| {
        if let Some(m) = s.text.take() {
            s.pending.push_back(m)
        }
    })
}
pub(crate) fn DispatchMessageW(_m: &Msg) {
    state(|s| s.text = None)
}
#[doc(hidden)]
pub(crate) fn test_key(hwnd: H, wp: usize) {
    state(|s| {
        s.pending.push_back(Msg {
            hwnd,
            id: 0x100,
            wp,
            lp: 0,
        })
    })
}
#[doc(hidden)]
pub(crate) fn test_key_chord(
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
/// Map an X11 or xkb keysym to the Win32-style virtual-key code the hotkey
/// engine consumes. Shared by the X11 event pump and the Wayland backend.
pub(crate) fn keysym_to_vk(symbol: u32) -> usize {
    match symbol {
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
    }
}
/// Pack a root-window global hotkey press (`0x0312`) or release (`0x0313`),
/// preserving the originally pressed `(vk, wmods)` across modifier-first key
/// releases so push-to-talk ends cleanly when modifiers are released before
/// the primary key.
pub(crate) fn pack_root_hotkey_event(
    active: &mut Vec<(u32, usize, usize)>,
    pressed: bool,
    keycode: u32,
    vk: usize,
    current_wmods: usize,
) -> (u32, usize, isize) {
    if pressed {
        active.retain(|&(code, active_vk, _)| {
            !((keycode != 0 && code == keycode) || active_vk == vk)
        });
        active.push((keycode, vk, current_wmods));
        return (0x0312, vk, (current_wmods | ((vk & 0xffff) << 16)) as isize);
    }
    let idx = if keycode != 0 {
        active
            .iter()
            .position(|&(code, _, _)| code == keycode)
            .or_else(|| active.iter().position(|&(_, active_vk, _)| active_vk == vk))
    } else {
        active.iter().position(|&(_, active_vk, _)| active_vk == vk)
    };
    let (out_vk, out_wmods) = if let Some(pos) = idx {
        let (_, recorded_vk, recorded_wmods) = active.remove(pos);
        (recorded_vk, recorded_wmods)
    } else {
        (vk, current_wmods)
    };
    (0x0313, out_vk, (out_wmods | ((out_vk & 0xffff) << 16)) as isize)
}

pub(crate) fn PeekMessageW(m: &mut Msg, _: H, _: u32, _: u32, _: u32) -> i32 {
    state(|s| {
        if let Some(msg) = s.pending.pop_front() {
            *m = msg;
            return 1;
        }
        super::pump_gtk();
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
                    let vk = keysym_to_vk(symbol as u32);
                    if e[4] as H != s.window {
                        // Root-window XGrabKey event while unfocused: deliver
                        // the press as WM_HOTKEY (0x0312) and the release as
                        // a hotkey release (0x0313), preserving the pressed
                        // modifier mask if modifiers were let go before the
                        // primary key.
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
                        let keycode = ((e[10] as u64) >> 32) as u32;
                        let (id, wp, lp) = pack_root_hotkey_event(
                            &mut s.active_global_hotkeys,
                            pressed,
                            keycode,
                            vk,
                            wmods,
                        );
                        m.id = id;
                        m.wp = wp;
                        m.lp = lp;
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
/// Copy packed ARGB8888 canvas pixels into the X11 window with XPutImage.
pub(crate) fn show_pixels(w: H, buf: &[u32], cw: i32, ch: i32) {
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
            buf.as_ptr() as P,
            cw as _,
            ch as _,
            32,
            cw * 4,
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
                cw as _,
                ch as _,
            );
            // XImage.data is borrowed from Vec and must not be freed by Xlib.
            ffi::ximage_detach_data(image);
            ffi::safe_XDestroyImage(image);
            ffi::safe_XFlush(d);
        }
    })
}

pub(super) fn key_token_to_x11_keysym(token: &str) -> Option<H> {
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
pub(crate) fn window_is_focused(win: H) -> bool {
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
pub(crate) fn sync_global_hotkeys(
    _win: H,
    strokes: &[disc_library::hotkey_macros::KeyStroke],
    enabled: bool,
) -> usize {
    use disc_library::hotkey_macros::Modifier;
    state(|s| {
        if s.d.is_null() {
            s.grabbed.clear();
            s.active_global_hotkeys.clear();
            return 0;
        }
        let d = s.d;
        let root = ffi::safe_XDefaultRootWindow(d);
        for (keycode, mask) in s.grabbed.drain(..) {
            ffi::safe_ungrab_key(d, keycode, mask, root);
        }
        s.active_global_hotkeys.clear();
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

#[doc(hidden)]
pub(crate) fn test_set_window_focused(focused: bool) {
    state(|s| s.focused = focused)
}

#[doc(hidden)]
pub(crate) fn test_global_hotkey(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x11_global_hotkey_release_preserves_pressed_modifiers_after_modifier_first_release() {
        let mut active = Vec::new();
        let f13_vk = keysym_to_vk(0xffca);
        let ctrl_vk = keysym_to_vk(0xffe3);

        // Press Control+F13 on the root window (wmods: Control = 2).
        let (press_id, press_wp, press_lp) =
            pack_root_hotkey_event(&mut active, true, 191, f13_vk, 2);
        assert_eq!(press_id, 0x0312);
        assert_eq!(press_wp, f13_vk);
        let press_msg = Msg {
            hwnd: 1,
            id: press_id,
            wp: press_wp,
            lp: press_lp,
        };
        let press_ev = super::super::key_event_from_msg(&press_msg).unwrap();
        assert!(press_ev.pressed);
        assert_eq!(
            press_ev.stroke,
            disc_library::hotkey_macros::KeyStroke::parse("control+f13").unwrap()
        );

        // Release Control before F13: the modifier release does not clear F13.
        let _ = pack_root_hotkey_event(&mut active, false, 37, ctrl_vk, 0);
        assert_eq!(active.len(), 1);

        // Release F13 after Control is already up (current_wmods = 0).
        let (rel_id, rel_wp, rel_lp) =
            pack_root_hotkey_event(&mut active, false, 191, f13_vk, 0);
        assert_eq!(rel_id, 0x0313);
        assert_eq!(rel_wp, f13_vk);
        assert!(active.is_empty());
        let rel_msg = Msg {
            hwnd: 1,
            id: rel_id,
            wp: rel_wp,
            lp: rel_lp,
        };
        let rel_ev = super::super::key_event_from_msg(&rel_msg).unwrap();
        assert!(!rel_ev.pressed);
        assert_eq!(
            rel_ev.stroke,
            disc_library::hotkey_macros::KeyStroke::parse("control+f13").unwrap()
        );
    }
}

