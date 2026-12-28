//! Thin Win32 window, GDI text and native shell picker. No web view or GUI framework.
#![allow(non_snake_case)]
use disc_os_ffi::platform_win as ffi;
use std::{
    path::PathBuf,
    sync::atomic::Ordering,
};
pub use disc_os_ffi::platform_win::{Msg, Rect, H, QUIT};

pub fn wide(s: &str) -> Vec<u16> {
    ffi::wide(s)
}
pub fn confirm(w: H, msg: &str) -> bool {
    ffi::message_box_yes_no(w, msg)
}
pub fn clip(w: H, text: Option<&str>) -> String {
    {
        let mut out = String::new();
        if !ffi::open_clipboard(w) {
            return out;
        }
        if let Some(t) = text {
            let s = wide(t);
            let h = ffi::global_alloc_utf16(&s);
            if ffi::set_clipboard_utf16(h, &s) {
                ffi::empty_clipboard();
                ffi::set_clipboard_data_unicode(h);
            }
        } else {
            if let Some(text) = ffi::clipboard_unicode_text() {
                out = text;
            }
        }
        ffi::close_clipboard();
        out
    }
}
pub fn cursor(hand: bool) {
    ffi::set_cursor(ffi::load_cursor_id(if hand { 32649 } else { 32512 }));
}
/// Whether the bounds a monitor reports are already physical pixels.
///
/// The window is per monitor aware, so the system hands the bounds out in
/// the pixels of the display they belong to.
pub fn display_bounds_are_physical() -> bool {
    true
}
/// The desktop's current DPI in thousandths, read through the Win32 monitor path.
pub fn surface_dpi_x1000() -> Option<u32> {
    disc_os_ffi::capture_devices::desktop_dpi_x1000()
}
#[allow(dead_code)]
pub fn start(hidden: bool) -> H {
    ffi::co_initialize_apartment();
    ffi::set_per_monitor_dpi_aware();
    let dpi = (ffi::dpi_for_system() as f32).max(1.0);
    let target = crate::layout_scaling::GuiLayoutTarget::resolve(
        crate::layout_scaling::DESIGN_WIDTH as u32,
        crate::layout_scaling::DESIGN_HEIGHT as u32,
        dpi,
        None,
        24,
    );
    start_scaled(
        hidden,
        target.physical_width,
        target.physical_height,
        target.physical_margin,
    )
}
pub fn start_scaled(hidden: bool, target_w: u32, target_h: u32, margin: u32) -> H {
    {
        ffi::co_initialize_apartment();
        ffi::set_per_monitor_dpi_aware();
        if hidden {
            return 0;
        }
        let inst = ffi::module_handle();
        let name = wide("DiscLibraryWindow");
        ffi::register_class(
            &name,
            ffi::main_window_proc(),
            inst,
            ffi::load_app_icon(inst),
            ffi::load_cursor_id(32512),
        );
        let sw = ffi::system_metric(0).max(1);
        let sh = ffi::system_metric(1).max(1);
        let (cw, ch) = crate::layout_scaling::fit_gui_window(
            target_w.max(1),
            target_h.max(1),
            sw as u32,
            sh as u32,
            margin,
        );
        let style = 0xcf0000;
        let mut r = Rect {
            l: 0,
            t: 0,
            r: cw.max(1) as i32,
            b: ch.max(1) as i32,
        };
        ffi::adjust_window_rect(&mut r, style);
        let x = (r.r - r.l).min(sw).max(1);
        let y = (r.b - r.t).min(sh).max(1);
        let w = ffi::create_window(
            &name,
            &wide("Disc Library"),
            style,
            ((sw - x) / 2).max(0),
            ((sh - y) / 2 - 15).max(0),
            x,
            y,
            0,
            inst,
        );
        ffi::dwm_set_u32(w, 20, 1);
        ffi::dwm_set_u32(w, 35, 0x170e08);
        ffi::show_window(w, 1);
        w
    }
}
pub fn resize_window(win: H, target_w: u32, target_h: u32, margin: u32) {
    if win == 0 {
        return;
    }
    let sw = ffi::system_metric(0).max(1) as u32;
    let sh = ffi::system_metric(1).max(1) as u32;
    let (cw, ch) = crate::layout_scaling::fit_gui_window(
        target_w.max(1),
        target_h.max(1),
        sw,
        sh,
        margin,
    );
    ffi::set_window_size(win, cw.max(1) as i32, ch.max(1) as i32, 0xcf0000);
}
pub fn focus_window(win: H) {
    if win == 0 {
        return;
    }
    ffi::show_window(win, 9);
    ffi::set_foreground_window(win);
    ffi::set_focus(win);
}
pub fn pick(w: H, folder: bool, title: &str) -> Option<PathBuf> {
    {
        let obj = ffi::create_file_open_dialog()?;
        let opts = ffi::dialog_get_options(obj);
        let flag = if folder { 32 } else { 0x1000 };
        ffi::dialog_set_options(obj, opts | flag | 64 | 0x800 | 8);
        ffi::dialog_set_title(obj, &wide(title));
        let mut value = None;
        if ffi::dialog_show(obj, w) == 0 {
            if let Some(item) = ffi::dialog_get_result(obj) {
                if let Some(name) = ffi::shell_item_display_name(item) {
                    value = Some(PathBuf::from(name));
                }
                ffi::com_release(item);
            }
        }
        ffi::com_release(obj);
        value
    }
}
pub struct Canvas {
    pub w: i32,
    pub h: i32,
    pub scale: f32,
    dc: H,
    bitmap: H,
    old: H,
    fonts: std::collections::HashMap<(i32, i32), H>,
    pixels: *mut u32,
}
impl Drop for Canvas {
    fn drop(&mut self) {
        ffi::select_object(self.dc, self.old);
        ffi::delete_dc(self.dc);
        ffi::delete_object(self.bitmap);
        for f in self.fonts.values() {
            ffi::delete_object(*f);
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
        let dc = ffi::create_compatible_dc();
        let (bitmap, pixels) = ffi::create_dib_section_32(dc, w, h);
        assert!(!pixels.is_null());
        let old = ffi::select_object(dc, bitmap);
        ffi::set_bk_mode_transparent(dc);
        Self {
            w,
            h,
            scale,
            dc,
            bitmap,
            old,
            fonts: Default::default(),
            pixels,
        }
    }
    pub fn px(&self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }
    pub fn data(&mut self) -> &mut [u32] {
        ffi::dib_pixels(self.pixels, self.w, self.h)
    }
    pub fn flush(&self) {
        ffi::gdi_flush();
    }
    pub fn show(&self, w: H) {
        ffi::blit_to_window(w, self.dc, self.w, self.h);
    }
    pub fn save(&mut self, p: &str) {
        self.flush();
        let mut b = b"BM".to_vec();
        let len = (self.w * self.h * 4) as u32;
        for v in [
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
            b.extend(v.to_le_bytes())
        }
        b.extend_from_slice(&ffi::dib_bytes(self.pixels, len as usize));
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
            let ht = self.px(size).max(9);
            let weight = if bold { 620 } else { 400 };
            let font = *self.fonts.entry((ht, weight)).or_insert_with(|| {
                ffi::create_font(-ht, weight, &wide("Segoe UI"))
            });
            let prev = ffi::select_object(self.dc, font);
            ffi::set_text_color(self.dc, color.swap_bytes() >> 8);
            let mut r = Rect {
                l: self.px(x),
                t: self.px(y),
                r: self.px(x + w),
                b: self.px(y + h),
            };
            ffi::draw_text(self.dc, &wide(s), &mut r, align | 4 | 32 | 2048 | 0x8000);
            ffi::select_object(self.dc, prev);
            ffi::gdi_flush();
        }
    }
    /// Measure `s` in canvas buffer pixels using the same GDI font setup as [`Canvas::text`].
    pub fn text_size(&mut self, s: &str, w: i32, size: i32, bold: bool) -> (i32, i32) {
        let ht = self.px(size).max(9);
        let weight = if bold { 620 } else { 400 };
        let font = *self.fonts.entry((ht, weight)).or_insert_with(|| {
            ffi::create_font(-ht, weight, &wide("Segoe UI"))
        });
        let prev = ffi::select_object(self.dc, font);
        let mut r = Rect { l: 0, t: 0, r: 0, b: 0 };
        let sample = if s.is_empty() { "|" } else { s };
        ffi::draw_text(self.dc, &wide(sample), &mut r, 0x0400 | 32 | 2048);
        ffi::select_object(self.dc, prev);
        let tw = if s.is_empty() {
            0
        } else {
            (r.r - r.l).clamp(0, self.px(w).max(1))
        };
        (tw, (r.b - r.t).max(ht))
    }
}

#[allow(dead_code)] pub struct DvdWindow { pub hwnd:H, pub screen:H, pub scale:f32 }
impl DvdWindow {
    pub fn create(title:&str, hidden:bool)->Result<Self,String>{
        {
            ffi::set_per_monitor_dpi_aware();
            let inst=ffi::module_handle();
            let name=wide("DiscLibraryRemote");
            ffi::register_class(&name, ffi::dvd_window_proc(), inst, ffi::load_app_icon(inst), ffi::load_cursor_id(32512));
            let sw=ffi::system_metric(0);
            let sh=ffi::system_metric(1);
            let scale=(ffi::dpi_for_system() as f32/96.).min(sw as f32/900.).min(sh as f32/740.);
            let px=|x:i32|(x as f32*scale).round() as i32;
            let style=0x02ca0000; // WS_CLIPCHILDREN, caption, minimize and close
            let mut r=Rect{l:0,t:0,r:px(760),b:px(612)};
            ffi::adjust_window_rect(&mut r,style);
            let (w,h)=(r.r-r.l,r.b-r.t);
            QUIT.store(false,Ordering::Relaxed);
            let hwnd=ffi::create_window(&name,&wide(title),style,
                (sw-w)/2,(sh-h)/2,w,h,0,inst);
            if hwnd==0 { return Err("Could not open DVD controls".into()); }
            ffi::dwm_set_u32(hwnd,20,1);
            ffi::dwm_set_u32(hwnd,35,0x170e08);
            let screen=ffi::create_window(&wide("STATIC"),&wide(""),
                0x56000004,px(20),px(58),px(720),px(405),hwnd,inst);
            if screen==0 {ffi::destroy_window(hwnd);return Err("Could not open DVD picture".into());}
            if !hidden {ffi::show_window(hwnd,1);ffi::set_foreground_window(hwnd);ffi::set_focus(hwnd);}
            Ok(Self{hwnd,screen,scale})
        }
    }
    pub fn focus(&self){ffi::set_focus(self.hwnd);}
}
impl Drop for DvdWindow {
    fn drop(&mut self){ffi::destroy_window(self.hwnd);}
}

pub fn peek_message(m: &mut Msg) -> bool {
    ffi::peek_message(m)
}
pub fn get_key_state(k: i32) -> i16 {
    ffi::get_key_state(k)
}
pub fn translate_message(m: &Msg) {
    ffi::translate_message(m);
}
pub fn dispatch_message(m: &Msg) {
    ffi::dispatch_message(m);
}
pub fn get_client_rect(w: H) -> Rect {
    ffi::get_client_rect(w)
}
pub fn post_key_message(hwnd: H, key: usize) -> bool {
    ffi::post_key_message(hwnd, key)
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

fn key_token_to_win32_vk(token: &str) -> Option<u32> {
    let lower = token.trim().to_ascii_lowercase();
    if lower.len() == 1 {
        let b = lower.as_bytes()[0];
        if b.is_ascii_lowercase() {
            return Some((b - b'a' + b'A') as u32);
        }
        if b.is_ascii_digit() {
            return Some(b as u32);
        }
    }
    if let Some(num) = lower.strip_prefix('f').and_then(|s| s.parse::<u32>().ok()) {
        if (1..=24).contains(&num) {
            return Some(0x70 + num - 1);
        }
    }
    match lower.as_str() {
        "space" => Some(0x20),
        "enter" | "return" => Some(0x0D),
        "escape" | "esc" => Some(0x1B),
        "tab" => Some(0x09),
        "backspace" => Some(0x08),
        "pageup" => Some(0x21),
        "pagedown" => Some(0x22),
        "end" => Some(0x23),
        "home" => Some(0x24),
        "left" => Some(0x25),
        "up" => Some(0x26),
        "right" => Some(0x27),
        "down" => Some(0x28),
        "insert" => Some(0x2D),
        "delete" => Some(0x2E),
        _ => None,
    }
}

thread_local! {
    /// The global hotkeys this window owns: hwnd, hotkey id, virtual key, and
    /// the stroke each registration carries. A re-sync unregisters every
    /// previous entry, and WM_HOTKEY maps its id back through this table to
    /// the stroke that fired - Windows does not pack the key into lParam.
    static WIN_REGISTERED_HOTKEYS: std::cell::RefCell<Vec<(H, i32, u32, disc_library::hotkey_macros::KeyStroke)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Active pressed global hotkeys awaiting their key release, so releasing
    /// modifiers before the bound primary key still posts the originally
    /// pressed hotkey id and modifier mask.
    static WIN_ACTIVE_HOTKEYS: std::cell::RefCell<Vec<(H, i32, u32, disc_library::hotkey_macros::KeyStroke)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// The installed low-level keyboard hook reporting global-hotkey key
    /// releases, or 0 when no hook is installed.
    static WIN_HOTKEY_HOOK: std::cell::Cell<ffi::H> = const { std::cell::Cell::new(0) };
}

fn stroke_wmods(stroke: &disc_library::hotkey_macros::KeyStroke) -> usize {
    use disc_library::hotkey_macros::Modifier;
    let mut wmods = 0usize;
    for m in stroke.modifiers() {
        match m {
            Modifier::Alt => wmods |= 1,
            Modifier::Control => wmods |= 2,
            Modifier::Shift => wmods |= 4,
            Modifier::Super => wmods |= 8,
        }
    }
    wmods
}

/// True when `win` is currently the Win32 foreground window (or in headless tests).
pub fn window_is_focused(win: H) -> bool {
    if win == 0 {
        return true;
    }
    ffi::foreground_window() == win
}

/// Synchronize OS-level Win32 global hotkeys (`RegisterHotKey` / `UnregisterHotKey`)
/// with the active hotkey profile so global bindings fire via `WM_HOTKEY` (`0x0312`),
/// and keep the low-level keyboard hook that reports their key releases (`0x0313`).
pub fn sync_global_hotkeys(
    win: H,
    strokes: &[disc_library::hotkey_macros::KeyStroke],
    enabled: bool,
) -> usize {
    use disc_library::hotkey_macros::Modifier;
    let mut registered: Vec<(H, i32, u32, disc_library::hotkey_macros::KeyStroke)> = Vec::new();
    let mut count = 0usize;
    if enabled && win != 0 {
        for (idx, stroke) in strokes.iter().enumerate() {
            let Some(vk) = key_token_to_win32_vk(stroke.key()) else {
                continue;
            };
            let mut mods = 0x4000u32; // MOD_NOREPEAT
            for m in stroke.modifiers() {
                match m {
                    Modifier::Alt => mods |= 0x0001,
                    Modifier::Control => mods |= 0x0002,
                    Modifier::Shift => mods |= 0x0004,
                    Modifier::Super => mods |= 0x0008,
                }
            }
            let id = 0x5100 + idx as i32;
            if ffi::register_hot_key(win, id, mods, vk) {
                registered.push((win, id, vk, stroke.clone()));
                count += 1;
            }
        }
    }
    WIN_REGISTERED_HOTKEYS.with(|cell| {
        let mut list = cell.borrow_mut();
        for (prev_hwnd, id, _, _) in list.drain(..) {
            ffi::unregister_hot_key(prev_hwnd, id);
        }
        *list = registered;
    });
    WIN_ACTIVE_HOTKEYS.with(|cell| cell.borrow_mut().clear());
    set_keyboard_release_hook(count > 0);
    count
}

/// Install or remove the low-level keyboard hook (`WH_KEYBOARD_LL` = 13) that
/// reports the release half of a global hotkey. RegisterHotKey itself signals
/// only the press, so without this hook a push-to-talk binding never ends when
/// its stroke is let go.
fn set_keyboard_release_hook(install: bool) {
    WIN_HOTKEY_HOOK.with(|hook| {
        let current = hook.get();
        if install && current == 0 {
            let handle = ffi::set_windows_hook(13, keyboard_release_hook, 0, 0);
            if handle != 0 {
                hook.set(handle);
            }
        } else if !install && current != 0 {
            ffi::unhook_windows_hook(current);
            hook.set(0);
        }
    });
}

/// WH_KEYBOARD_LL procedure: on the release of a key that a registered global
/// hotkey carries, post a 0x0313 hotkey-release message packed the same way
/// the X11 root-window path packs one, so the engine can end a push-to-talk.
unsafe extern "system" fn keyboard_release_hook(code: i32, wp: usize, lp: ffi::H) -> ffi::H {
    if code == 0 {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Kbdllhookstruct {
            vk_code: u32,
            scan_code: u32,
            flags: u32,
            time: u32,
            extra_info: usize,
        }
        // For HC_ACTION (0) Windows passes a valid, readable KBDLLHOOKSTRUCT in lParam.
        let info = *(lp as *const Kbdllhookstruct);
        if info.flags & 0x80 != 0 {
            let released_vk = info.vk_code;
            let active_matches: Vec<(H, i32, u32, disc_library::hotkey_macros::KeyStroke)> =
                WIN_ACTIVE_HOTKEYS.with(|cell| {
                    let mut active = cell.borrow_mut();
                    let mut matched = Vec::new();
                    active.retain(|entry| {
                        if entry.2 == released_vk {
                            matched.push(entry.clone());
                            false
                        } else {
                            true
                        }
                    });
                    matched
                });
            if !active_matches.is_empty() {
                for (hwnd, id, vk, stroke) in active_matches {
                    let wmods = stroke_wmods(&stroke);
                    let _ = ffi::post_message(
                        hwnd,
                        0x0313,
                        id as usize,
                        (wmods | ((vk as usize) << 16)) as isize,
                    );
                }
            } else {
                let mut wmods = 0usize;
                if ffi::get_async_key_state(0x11) {
                    wmods |= 2;
                }
                if ffi::get_async_key_state(0x10) {
                    wmods |= 4;
                }
                if ffi::get_async_key_state(0x12) {
                    wmods |= 1;
                }
                if ffi::get_async_key_state(0x5B) || ffi::get_async_key_state(0x5C) {
                    wmods |= 8;
                }
                let mut posted_hwnds: Vec<H> = Vec::new();
                WIN_REGISTERED_HOTKEYS.with(|cell| {
                    for (hwnd, _id, vk, _stroke) in cell.borrow().iter() {
                        if *vk == released_vk && !posted_hwnds.contains(hwnd) {
                            posted_hwnds.push(*hwnd);
                            let _ = ffi::post_message(
                                *hwnd,
                                0x0313,
                                0,
                                (wmods | ((*vk as usize) << 16)) as isize,
                            );
                        }
                    }
                });
            }
        }
    }
    // Chain to the next hook; the installed handle is passed so the system
    // forwards this event through the rest of the chain.
    WIN_HOTKEY_HOOK.with(|hook| ffi::call_next_hook(hook.get(), code, wp, lp))
}

/// Convert a Win32 virtual-key code and modifier mask into a hotkey engine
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

/// Translate a Win32 key message (`WM_KEYDOWN`/`WM_KEYUP`/`WM_SYSKEYDOWN`/
/// `WM_SYSKEYUP`) or global hotkey message (`WM_HOTKEY` `0x0312`) into a
/// [`disc_library::hotkey_macros::KeyEvent`].
pub fn key_event_from_msg(m: &Msg) -> Option<disc_library::hotkey_macros::KeyEvent> {
    if m.id == 0x0312 {
        // WM_HOTKEY carries the registered hotkey id in wParam; the registry
        // maps it back to the stroke that fired. Windows does not pack the
        // key or its modifiers into lParam for RegisterHotKey hotkeys.
        let id = m.wp as i32;
        let found = WIN_REGISTERED_HOTKEYS.with(|cell| {
            cell.borrow()
                .iter()
                .find(|(_, registered_id, _, _)| *registered_id == id)
                .cloned()
        });
        if let Some((hwnd, reg_id, vk, stroke)) = found {
            WIN_ACTIVE_HOTKEYS.with(|cell| {
                let mut active = cell.borrow_mut();
                if !active.iter().any(|(_, active_id, _, _)| *active_id == reg_id) {
                    active.push((hwnd, reg_id, vk, stroke.clone()));
                }
            });
            return Some(disc_library::hotkey_macros::KeyEvent {
                pressed: true,
                stroke,
            });
        }
        return None;
    }
    if m.id == 0x0313 {
        // When the release hook matched an active registered hotkey, wParam
        // carries its registration id so the original stroke is preserved even
        // if modifiers were released first.
        if m.wp != 0 {
            let id = m.wp as i32;
            WIN_ACTIVE_HOTKEYS.with(|cell| {
                cell.borrow_mut()
                    .retain(|(_, active_id, _, _)| *active_id != id);
            });
            if let Some(stroke) = WIN_REGISTERED_HOTKEYS.with(|cell| {
                cell.borrow()
                    .iter()
                    .find(|(_, registered_id, _, _)| *registered_id == id)
                    .map(|(_, _, _, stroke)| stroke.clone())
            }) {
                return Some(disc_library::hotkey_macros::KeyEvent {
                    pressed: false,
                    stroke,
                });
            }
        }
        // Fallback: decode the release packed as modifiers | (vk << 16), the
        // same shape the X11 root-window path uses.
        let mods = (m.lp as usize) & 0xffff;
        let vk = ((m.lp as usize) >> 16) & 0xffff;
        return key_event_from_vk(
            vk,
            false,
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
        get_key_state(0x11) < 0,
        get_key_state(0x10) < 0,
        get_key_state(0x12) < 0,
        get_key_state(0x5B) < 0 || get_key_state(0x5C) < 0,
    )
}
