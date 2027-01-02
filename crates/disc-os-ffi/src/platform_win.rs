//! Thin safe wrappers over Win32 window, GDI, clipboard and shell COM calls.
//! Windowing logic lives in src/win_platform.rs.
#![allow(non_snake_case)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub type H = isize;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Rect {
    pub l: i32,
    pub t: i32,
    pub r: i32,
    pub b: i32,
}
#[repr(C)]
#[derive(Default)]
pub struct Msg {
    pub hwnd: H,
    pub id: u32,
    pub wp: usize,
    pub lp: isize,
    time: u32,
    x: i32,
    y: i32,
    private: u32,
}
pub type WindowProc = unsafe extern "system" fn(H, u32, usize, H) -> H;
#[repr(C)]
struct Class {
    style: u32,
    proc: WindowProc,
    cls: i32,
    wnd: i32,
    inst: H,
    icon: H,
    cursor: H,
    bg: H,
    menu: H,
    name: *const u16,
}
#[repr(C)]
#[derive(Default)]
struct Bmi {
    size: u32,
    w: i32,
    h: i32,
    planes: u16,
    bits: u16,
    rest: [u32; 7],
}
#[link(name = "user32")]
extern "system" {
    fn RegisterClassW(c: *const Class) -> u16;
    fn CreateWindowExW(
        ex: u32,
        c: *const u16,
        t: *const u16,
        s: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        a: H,
        b: H,
        d: H,
        p: H,
    ) -> H;
    fn DefWindowProcW(w: H, m: u32, a: usize, b: H) -> H;
    fn ShowWindow(w: H, n: i32) -> i32;
    fn GetClientRect(w: H, r: *mut Rect) -> i32;
    fn GetWindowRect(w: H, r: *mut Rect) -> i32;
    fn PeekMessageW(m: *mut Msg, w: H, x: u32, y: u32, f: u32) -> i32;
    fn TranslateMessage(m: *const Msg) -> i32;
    fn DispatchMessageW(m: *const Msg) -> H;
    fn GetKeyState(k: i32) -> i16;
    fn GetSystemMetrics(k: i32) -> i32;
    fn GetDpiForSystem() -> u32;
    fn SetProcessDpiAwarenessContext(c: H) -> i32;
    fn LoadCursorW(i: H, n: usize) -> H;
    fn LoadIconW(i: H, n: usize) -> H;
    fn SetCursor(c: H) -> H;
    fn GetDC(w: H) -> H;
    fn ReleaseDC(w: H, d: H) -> i32;
    fn DrawTextW(d: H, t: *const u16, n: i32, r: *mut Rect, f: u32) -> i32;
    fn MessageBoxW(w: H, t: *const u16, c: *const u16, f: u32) -> i32;
    fn OpenClipboard(w: H) -> i32;
    fn CloseClipboard() -> i32;
    fn EmptyClipboard() -> i32;
    fn SetClipboardData(f: u32, h: H) -> H;
    fn GetClipboardData(f: u32) -> H;
    fn DestroyWindow(w: H) -> i32;
    fn ValidateRect(w: H, r: *const Rect) -> i32;
    fn SetWindowPos(w: H, after: H, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
    fn SetForegroundWindow(w: H) -> i32;
    fn GetForegroundWindow() -> H;
    fn SetFocus(w: H) -> H;
    fn AdjustWindowRect(r: *mut Rect, style: u32, menu: i32) -> i32;
    fn PostMessageW(w: H, m: u32, k: usize, l: isize) -> i32;
    fn RegisterHotKey(w: H, id: i32, modifiers: u32, vk: u32) -> i32;
    fn UnregisterHotKey(w: H, id: i32) -> i32;
}
#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleW(p: *const u16) -> H;
    fn GlobalAlloc(f: u32, s: usize) -> H;
    fn GlobalLock(h: H) -> *mut u16;
    fn GlobalUnlock(h: H) -> i32;
    fn GlobalSize(h: H) -> usize;
}
#[link(name = "gdi32")]
extern "system" {
    fn CreateCompatibleDC(d: H) -> H;
    fn DeleteDC(d: H) -> i32;
    fn SelectObject(d: H, o: H) -> H;
    fn DeleteObject(o: H) -> i32;
    fn CreateDIBSection(d: H, b: *const Bmi, f: u32, p: *mut *mut u32, s: H, o: u32) -> H;
    fn BitBlt(d: H, x: i32, y: i32, w: i32, h: i32, s: H, a: i32, b: i32, r: u32) -> i32;
    fn SetBkMode(d: H, m: i32) -> i32;
    fn SetTextColor(d: H, c: u32) -> u32;
    fn GdiFlush() -> i32;
    fn CreateFontW(
        h: i32,
        w: i32,
        e: i32,
        o: i32,
        wt: i32,
        it: u32,
        un: u32,
        st: u32,
        c: u32,
        p: u32,
        k: u32,
        q: u32,
        f: u32,
        n: *const u16,
    ) -> H;
}
pub(crate) unsafe fn create_top_down_dib_32(
    hdc: H,
    width: i32,
    height: i32,
    bits: *mut *mut u32,
) -> H {
    let bmi = Bmi {
        size: 40,
        w: width,
        h: -height,
        planes: 1,
        bits: 32,
        rest: [0; 7],
    };
    CreateDIBSection(hdc, &bmi, 0, bits, 0, 0)
}

#[link(name = "dwmapi")]
extern "system" {
    fn DwmSetWindowAttribute(w: H, a: u32, v: *const u32, n: u32) -> i32;
}
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(p: *mut std::ffi::c_void, f: u32) -> i32;
    fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
    fn CoTaskMemFree(p: *mut u16);
}

pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
pub static QUIT: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn proc(w: H, m: u32, a: usize, b: H) -> H {
    match m {
        16 | 2 => {
            QUIT.store(true, Ordering::Relaxed);
            0
        }
        20 => 1,
        36 if b != 0 => {
            let info = b as *mut i32;
            // SAFETY: for WM_GETMINMAXINFO (36) Windows passes a valid, writable MINMAXINFO in lParam;
            // indices 6 and 7 are ptMinTrackSize.x and ptMinTrackSize.y.
            unsafe {
                *info.add(6) = 920;
                *info.add(7) = 610;
            }
            0
        }
        _ => def_window_proc(w, m, a, b),
    }
}
unsafe extern "system" fn dvd_proc(w: H, m: u32, a: usize, b: H) -> H {
    match m {
        16 => {
            QUIT.store(true, Ordering::Relaxed);
            0
        }
        20 => 1,
        _ => def_window_proc(w, m, a, b),
    }
}
pub fn main_window_proc() -> WindowProc {
    proc
}
pub fn dvd_window_proc() -> WindowProc {
    dvd_proc
}

/// Per-HWND state tracked for native Win32 projector windows.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ProjectorWinEvents {
    pub close_requested: bool,
    pub needs_repaint: bool,
    pub moved: Option<(i32, i32)>,
    pub resized: Option<(u32, u32)>,
}

/// Unpack signed 16-bit `(x, y)` coordinates from a Win32 `WM_MOVE` `lParam`.
pub fn unpack_signed_lparam_coords(lparam: H) -> (i32, i32) {
    let x = ((lparam as usize) & 0xFFFF) as u16 as i16 as i32;
    let y = (((lparam as usize) >> 16) & 0xFFFF) as u16 as i16 as i32;
    (x, y)
}

#[derive(Clone, Copy)]
struct ProjectorWinEntry {
    hwnd: H,
    hide_cursor: bool,
    events: ProjectorWinEvents,
}

fn projector_windows() -> &'static Mutex<Vec<ProjectorWinEntry>> {
    static ENTRIES: OnceLock<Mutex<Vec<ProjectorWinEntry>>> = OnceLock::new();
    ENTRIES.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register per-HWND cursor and event tracking for a projector window.
pub fn register_projector_window(hwnd: H, hide_cursor: bool) {
    if let Ok(mut list) = projector_windows().lock() {
        if let Some(entry) = list.iter_mut().find(|e| e.hwnd == hwnd) {
            entry.hide_cursor = hide_cursor;
        } else {
            list.push(ProjectorWinEntry {
                hwnd,
                hide_cursor,
                events: ProjectorWinEvents::default(),
            });
        }
    }
}

/// Remove per-HWND tracking for a closed projector window.
pub fn unregister_projector_window(hwnd: H) {
    if let Ok(mut list) = projector_windows().lock() {
        list.retain(|e| e.hwnd != hwnd);
    }
}

/// Whether `hwnd` has `hide_cursor` enabled.
pub fn projector_window_hides_cursor(hwnd: H) -> bool {
    projector_windows()
        .lock()
        .ok()
        .and_then(|list| list.iter().find(|e| e.hwnd == hwnd).map(|e| e.hide_cursor))
        .unwrap_or(false)
}

/// Drain pending Win32 events recorded by `projector_proc` for `hwnd`.
pub fn take_projector_events(hwnd: H) -> ProjectorWinEvents {
    projector_windows()
        .lock()
        .ok()
        .and_then(|mut list| {
            list.iter_mut()
                .find(|e| e.hwnd == hwnd)
                .map(|e| std::mem::take(&mut e.events))
        })
        .unwrap_or_default()
}

/// The window procedure of a projector window: honors per-window cursor
/// hiding over the client area, avoids background flicker, and records
/// close, Escape, move, resize, and paint events for the projector event loop.
unsafe extern "system" fn projector_proc(w: H, m: u32, a: usize, b: H) -> H {
    match m {
        // WM_SETCURSOR: hide the pointer only over the client area (HTCLIENT == 1)
        // and only when this window asked for `hide_cursor`.
        0x0020 => {
            let hit_test = (b as usize) & 0xFFFF;
            if hit_test == 1 {
                if projector_window_hides_cursor(w) {
                    SetCursor(0);
                } else {
                    // IDC_ARROW (32512) restores the standard pointer when the class cursor is null.
                    SetCursor(LoadCursorW(0, 32512));
                }
                return 1;
            }
            def_window_proc(w, m, a, b)
        }
        // WM_ERASEBKGND: the window paints every pixel itself.
        0x0014 => 1,
        // WM_MOVE: record outer window origin matching CreateWindowExW / SetWindowPos,
        // falling back to signed client coordinates from lParam if GetWindowRect fails.
        0x0003 => {
            let coords = get_window_rect(w)
                .map(|r| (r.l, r.t))
                .unwrap_or_else(|| unpack_signed_lparam_coords(b));
            if let Ok(mut list) = projector_windows().lock() {
                if let Some(entry) = list.iter_mut().find(|e| e.hwnd == w) {
                    entry.events.moved = Some(coords);
                }
            }
            0
        }
        // WM_PAINT: validate the dirty region and signal the presenter to re-blit.
        0x000F => {
            ValidateRect(w, std::ptr::null());
            if let Ok(mut list) = projector_windows().lock() {
                if let Some(entry) = list.iter_mut().find(|e| e.hwnd == w) {
                    entry.events.needs_repaint = true;
                }
            }
            0
        }
        // WM_SIZE: record new client dimensions.
        0x0005 => {
            let cw = ((b as usize) & 0xFFFF) as u32;
            let ch = (((b as usize) >> 16) & 0xFFFF) as u32;
            if cw > 0 && ch > 0 {
                if let Ok(mut list) = projector_windows().lock() {
                    if let Some(entry) = list.iter_mut().find(|e| e.hwnd == w) {
                        entry.events.resized = Some((cw, ch));
                        entry.events.needs_repaint = true;
                    }
                }
            }
            0
        }
        // WM_CLOSE or WM_KEYDOWN(VK_ESCAPE): mark close requested for the projector loop.
        0x0010 => {
            if let Ok(mut list) = projector_windows().lock() {
                if let Some(entry) = list.iter_mut().find(|e| e.hwnd == w) {
                    entry.events.close_requested = true;
                }
            }
            0
        }
        0x0100 if a == 0x1B => {
            if let Ok(mut list) = projector_windows().lock() {
                if let Some(entry) = list.iter_mut().find(|e| e.hwnd == w) {
                    entry.events.close_requested = true;
                }
            }
            0
        }
        // WM_NCDESTROY: release per-window tracking.
        0x0082 => {
            unregister_projector_window(w);
            def_window_proc(w, m, a, b)
        }
        _ => def_window_proc(w, m, a, b),
    }
}
pub fn projector_window_proc() -> WindowProc {
    projector_proc
}

pub fn def_window_proc(w: H, m: u32, a: usize, b: H) -> H {
    // SAFETY: forwards the message parameters exactly as Windows delivered them to the window procedure.
    unsafe { DefWindowProcW(w, m, a, b) }
}

// Message loop
pub fn peek_message(m: &mut Msg) -> bool {
    // SAFETY: m is a valid writable Msg pointer; null HWND and 0..0 filter inspect the calling thread's queue with PM_REMOVE (1).
    unsafe { PeekMessageW(m, 0, 0, 0, 1) != 0 }
}
/// Remove one pending message for a specific window on the calling thread.
pub fn peek_window_message(hwnd: H, m: &mut Msg) -> bool {
    // SAFETY: m is a valid writable Msg pointer; PM_REMOVE (1) dequeues one message for hwnd.
    unsafe { PeekMessageW(m, hwnd, 0, 0, 1) != 0 }
}
pub fn get_key_state(k: i32) -> i16 {
    // SAFETY: GetKeyState accepts any virtual-key code and takes no pointers.
    unsafe { GetKeyState(k) }
}
pub fn translate_message(m: &Msg) {
    // SAFETY: m is a valid immutable Msg pointer retrieved from PeekMessageW.
    unsafe {
        TranslateMessage(m);
    }
}
pub fn dispatch_message(m: &Msg) {
    // SAFETY: m is a valid immutable Msg pointer retrieved from PeekMessageW.
    unsafe {
        DispatchMessageW(m);
    }
}
pub fn get_client_rect(w: H) -> Rect {
    let mut r = Rect::default();
    // SAFETY: r is a valid writable Rect pointer; Win32 handles invalid HWND by returning 0 without writing out of bounds.
    unsafe {
        GetClientRect(w, &mut r);
    }
    r
}
/// Read the outer screen bounding rectangle of a window.
pub fn get_window_rect(w: H) -> Option<Rect> {
    let mut r = Rect::default();
    // SAFETY: r is a valid writable Rect pointer; Win32 returns 0 on failure without writing out of bounds.
    let ok = unsafe { GetWindowRect(w, &mut r) };
    (ok != 0).then_some(r)
}
pub fn post_key_message(hwnd: H, key: usize) -> bool {
    // SAFETY: WM_KEYDOWN (0x100) takes only scalar wParam/lParam values and no pointers.
    unsafe { PostMessageW(hwnd, 0x100, key, 0) != 0 }
}
pub fn register_hot_key(hwnd: H, id: i32, modifiers: u32, vk: u32) -> bool {
    // SAFETY: RegisterHotKey takes scalar window handle, hotkey id, modifier mask and virtual-key code.
    unsafe { RegisterHotKey(hwnd, id, modifiers, vk) != 0 }
}
pub fn unregister_hot_key(hwnd: H, id: i32) -> bool {
    // SAFETY: UnregisterHotKey takes scalar window handle and hotkey id.
    unsafe { UnregisterHotKey(hwnd, id) != 0 }
}
pub fn foreground_window() -> H {
    // SAFETY: GetForegroundWindow takes no arguments and returns the foreground HWND or 0.
    unsafe { GetForegroundWindow() }
}

// Process and module
pub fn co_initialize_apartment() {
    // SAFETY: null reserved pointer and COINIT_APARTMENTTHREADED (2) are valid arguments.
    unsafe {
        CoInitializeEx(std::ptr::null_mut(), 2);
    }
}
pub fn set_per_monitor_dpi_aware() {
    // SAFETY: -4 is the DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 pseudo-handle; no pointers involved.
    unsafe {
        SetProcessDpiAwarenessContext(-4);
    }
}
pub fn module_handle() -> H {
    // SAFETY: null requests the handle of the calling process module.
    unsafe { GetModuleHandleW(std::ptr::null()) }
}
pub fn system_metric(k: i32) -> i32 {
    // SAFETY: GetSystemMetrics accepts any index and takes no pointers.
    unsafe { GetSystemMetrics(k) }
}
pub fn dpi_for_system() -> u32 {
    // SAFETY: GetDpiForSystem takes no arguments.
    unsafe { GetDpiForSystem() }
}

// Windows
pub fn load_app_icon(inst: H) -> H {
    // SAFETY: resource id 1 names the application icon; a missing resource returns null.
    unsafe { LoadIconW(inst, 1) }
}
pub fn load_cursor_id(id: usize) -> H {
    // SAFETY: null instance with a system cursor id (IDC_*) is valid; no pointers involved.
    unsafe { LoadCursorW(0, id) }
}
pub fn set_cursor(c: H) {
    // SAFETY: SetCursor accepts a cursor handle or null and takes no pointers.
    unsafe {
        SetCursor(c);
    }
}
#[allow(clippy::too_many_arguments)]
pub fn register_class(name: &[u16], proc: WindowProc, inst: H, icon: H, cursor: H) -> u16 {
    let class = Class {
        style: 3,
        proc,
        cls: 0,
        wnd: 0,
        inst,
        icon,
        cursor,
        bg: 0,
        menu: 0,
        name: name.as_ptr(),
    };
    // SAFETY: class is a fully initialized WNDCLASSW whose name buffer is NUL-terminated and alive for the call.
    unsafe { RegisterClassW(&class) }
}
#[allow(clippy::too_many_arguments)]
pub fn create_window(
    class: &[u16],
    title: &[u16],
    style: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    parent: H,
    inst: H,
) -> H {
    create_window_ex(0, class, title, style, x, y, w, h, parent, inst)
}
/// Creates a window with the extended style the caller asks for.
#[allow(clippy::too_many_arguments)]
pub fn create_window_ex(
    ex_style: u32,
    class: &[u16],
    title: &[u16],
    style: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    parent: H,
    inst: H,
) -> H {
    // SAFETY: class and title are NUL-terminated UTF-16 buffers alive for the call; other arguments are scalars or handles.
    unsafe {
        CreateWindowExW(
            ex_style,
            class.as_ptr(),
            title.as_ptr(),
            style,
            x,
            y,
            w,
            h,
            parent,
            0,
            inst,
            0,
        )
    }
}
/// Places a window above or below the others, and moves it to a place.
pub fn set_window_pos(w: H, after: H, x: i32, y: i32, width: i32, height: i32, flags: u32) -> i32 {
    // SAFETY: SetWindowPos takes handles, coordinates and flags; no pointers into this process are read.
    unsafe { SetWindowPos(w, after, x, y, width, height, flags) }
}
/// Hides the pointer over the window the caller owns.
pub fn hide_cursor() {
    // SAFETY: SetCursor accepts a null handle and takes no pointers.
    unsafe {
        SetCursor(0);
    }
}
pub fn dwm_set_u32(w: H, attr: u32, value: u32) {
    // SAFETY: value is a valid u32 and the size 4 matches the attribute's DWORD type.
    unsafe {
        DwmSetWindowAttribute(w, attr, &value, 4);
    }
}
pub fn show_window(w: H, n: i32) {
    // SAFETY: ShowWindow takes a handle and a show command; no pointers involved.
    unsafe {
        ShowWindow(w, n);
    }
}
pub fn set_foreground_window(w: H) {
    // SAFETY: SetForegroundWindow takes a handle; no pointers involved.
    unsafe {
        SetForegroundWindow(w);
    }
}
pub fn set_focus(w: H) {
    // SAFETY: SetFocus takes a handle; no pointers involved.
    unsafe {
        SetFocus(w);
    }
}
pub fn destroy_window(w: H) {
    // SAFETY: DestroyWindow takes a handle; no pointers involved.
    unsafe {
        DestroyWindow(w);
    }
}
pub fn adjust_window_rect(r: &mut Rect, style: u32) -> i32 {
    // SAFETY: r is a valid writable Rect and menu flag 0 means no menu.
    unsafe { AdjustWindowRect(r, style, 0) }
}

// Dialogs and clipboard
pub fn message_box_yes_no(w: H, msg: &str) -> bool {
    let text = wide(msg);
    let caption = wide("Disc Library");
    // SAFETY: text and caption are NUL-terminated UTF-16 buffers alive for the call.
    unsafe { MessageBoxW(w, text.as_ptr(), caption.as_ptr(), 0x134) == 6 }
}
pub fn open_clipboard(w: H) -> bool {
    // SAFETY: OpenClipboard takes a handle; no pointers involved.
    unsafe { OpenClipboard(w) != 0 }
}
pub fn close_clipboard() {
    // SAFETY: CloseClipboard takes no arguments and is called after a successful OpenClipboard.
    unsafe {
        CloseClipboard();
    }
}
pub fn empty_clipboard() {
    // SAFETY: EmptyClipboard takes no arguments and is called while the clipboard is open.
    unsafe {
        EmptyClipboard();
    }
}
/// Allocate a moveable global block holding a copy of the NUL-terminated UTF-16 text.
pub fn global_alloc_utf16(s: &[u16]) -> H {
    // SAFETY: GMEM_MOVEABLE (2) allocation of s.len()*2 bytes; no pointers involved.
    unsafe { GlobalAlloc(2, s.len() * 2) }
}
pub fn set_clipboard_utf16(h: H, s: &[u16]) -> bool {
    // SAFETY: h is a moveable global block of at least s.len()*2 bytes allocated by global_alloc_utf16.
    let p = unsafe { GlobalLock(h) };
    if p.is_null() {
        return false;
    }
    // SAFETY: p points to at least s.len() writable u16 elements and does not overlap s.
    unsafe {
        p.copy_from_nonoverlapping(s.as_ptr(), s.len());
        GlobalUnlock(h);
    }
    true
}
pub fn set_clipboard_data_unicode(h: H) {
    // SAFETY: h is a moveable global block holding NUL-terminated UTF-16; the clipboard is open and takes ownership.
    unsafe {
        SetClipboardData(13, h);
    }
}
/// Read the clipboard CF_UNICODETEXT contents (at most 2048 UTF-16 units, up to the NUL).
pub fn clipboard_unicode_text() -> Option<String> {
    // SAFETY: CF_UNICODETEXT (13) returns a global handle or null; the clipboard is open.
    let h = unsafe { GetClipboardData(13) };
    // SAFETY: GlobalLock accepts any handle and returns null on failure.
    let p = unsafe { GlobalLock(h) };
    if p.is_null() {
        return None;
    }
    // SAFETY: p is locked memory of GlobalSize(h) bytes, so GlobalSize(h)/2 u16 elements are readable.
    let out = unsafe {
        let v = std::slice::from_raw_parts(p, (GlobalSize(h) / 2).min(2048));
        String::from_utf16_lossy(&v[..v.iter().position(|c| *c == 0).unwrap_or(v.len())])
    };
    // SAFETY: h was locked above.
    unsafe {
        GlobalUnlock(h);
    }
    Some(out)
}

// Shell file dialog (IFileOpenDialog COM object kept as a raw interface pointer)
pub fn create_file_open_dialog() -> Option<H> {
    let class = [
        0x9c, 0x5a, 0x1c, 0xdc, 0x8a, 0xe8, 0xde, 0x4d, 0xa5, 0xa1, 0x60, 0xf8, 0x2a, 0x20, 0xae,
        0xf7,
    ];
    let iid = [
        0x88, 0x72, 0x7c, 0xd5, 0xad, 0xd4, 0x68, 0x47, 0xbe, 0x02, 0x9d, 0x96, 0x95, 0x32, 0xd9,
        0x60,
    ];
    let mut obj = 0;
    // SAFETY: class and iid are 16-byte GUIDs (CLSID_FileOpenDialog, IID_IFileOpenDialog) and obj is a valid out pointer.
    if unsafe { CoCreateInstance(class.as_ptr(), 0, 1, iid.as_ptr(), &mut obj) } < 0 {
        return None;
    }
    Some(obj)
}
/// Call COM vtable slot on obj with no extra arguments.
fn com_slot0(obj: H, slot: usize) -> i32 {
    // SAFETY: obj is a live COM interface pointer whose first word is its vtable; slot indexes a method with this signature.
    unsafe {
        let f: extern "system" fn(H) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj)
    }
}
fn com_slot_u32_out(obj: H, slot: usize, out: &mut u32) -> i32 {
    // SAFETY: obj is a live COM interface pointer; slot indexes a method taking one u32 out pointer, and out is valid.
    unsafe {
        let f: extern "system" fn(H, *mut u32) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj, out)
    }
}
fn com_slot_u32(obj: H, slot: usize, v: u32) -> i32 {
    // SAFETY: obj is a live COM interface pointer; slot indexes a method taking one u32 scalar.
    unsafe {
        let f: extern "system" fn(H, u32) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj, v)
    }
}
fn com_slot_wstr(obj: H, slot: usize, s: &[u16]) -> i32 {
    // SAFETY: obj is a live COM interface pointer; slot indexes a method taking one NUL-terminated UTF-16 string, and s is NUL-terminated.
    unsafe {
        let f: extern "system" fn(H, *const u16) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj, s.as_ptr())
    }
}
fn com_slot_handle(obj: H, slot: usize, w: H) -> i32 {
    // SAFETY: obj is a live COM interface pointer; slot indexes a method taking one HWND-sized scalar.
    unsafe {
        let f: extern "system" fn(H, H) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj, w)
    }
}
fn com_slot_handle_out(obj: H, slot: usize, out: &mut H) -> i32 {
    // SAFETY: obj is a live COM interface pointer; slot indexes a method taking one interface out pointer, and out is valid.
    unsafe {
        let f: extern "system" fn(H, *mut H) -> i32 =
            std::mem::transmute(*(*(obj as *const *const H)).add(slot));
        f(obj, out)
    }
}
pub fn dialog_get_options(obj: H) -> u32 {
    let mut opts = 0u32;
    com_slot_u32_out(obj, 10, &mut opts);
    opts
}
pub fn dialog_set_options(obj: H, opts: u32) {
    com_slot_u32(obj, 9, opts);
}
pub fn dialog_set_title(obj: H, title: &[u16]) {
    com_slot_wstr(obj, 17, title);
}
pub fn dialog_show(obj: H, owner: H) -> i32 {
    com_slot_handle(obj, 3, owner)
}
pub fn dialog_get_result(obj: H) -> Option<H> {
    let mut item = 0;
    if com_slot_handle_out(obj, 20, &mut item) == 0 {
        Some(item)
    } else {
        None
    }
}
pub fn shell_item_display_name(item: H) -> Option<String> {
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: item is a live IShellItem; slot 5 is GetDisplayName(SIGDN, LPWSTR*), and p is a valid out pointer.
    let hr = unsafe {
        let f: extern "system" fn(H, u32, *mut *mut u16) -> i32 =
            std::mem::transmute(*(*(item as *const *const H)).add(5));
        f(item, 0x80058000, &mut p)
    };
    if hr != 0 || p.is_null() {
        return None;
    }
    let mut len = 0;
    // SAFETY: p is a NUL-terminated UTF-16 string allocated by the shell.
    let value = unsafe {
        while *p.add(len) != 0 {
            len += 1
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
    };
    // SAFETY: p was allocated by the shell and is freed once with CoTaskMemFree.
    unsafe { CoTaskMemFree(p) }
    Some(value)
}
pub fn com_release(obj: H) {
    com_slot0(obj, 2);
}

// GDI canvas
pub fn create_compatible_dc() -> H {
    // SAFETY: null creates a memory DC compatible with the screen.
    unsafe { CreateCompatibleDC(0) }
}
/// Create a top-down 32-bit DIB section; returns (bitmap, pixel pointer).
pub fn create_dib_section_32(dc: H, w: i32, h: i32) -> (H, *mut u32) {
    let b = Bmi {
        size: 40,
        w,
        h: -h,
        planes: 1,
        bits: 32,
        ..Default::default()
    };
    let mut pixels = std::ptr::null_mut();
    // SAFETY: b is a valid BITMAPINFOHEADER-sized structure and pixels is a valid out pointer.
    let bitmap = unsafe { CreateDIBSection(dc, &b, 0, &mut pixels, 0, 0) };
    (bitmap, pixels)
}
pub fn select_object(dc: H, o: H) -> H {
    // SAFETY: dc and o are GDI handles owned by the caller (or previously returned by GDI).
    unsafe { SelectObject(dc, o) }
}
pub fn delete_dc(dc: H) {
    // SAFETY: dc is a memory DC created by create_compatible_dc and no longer selected into.
    unsafe {
        DeleteDC(dc);
    }
}
pub fn delete_object(o: H) {
    // SAFETY: o is a GDI object owned by the caller and not selected into any DC.
    unsafe {
        DeleteObject(o);
    }
}
pub fn set_bk_mode_transparent(dc: H) {
    // SAFETY: dc is a valid DC; TRANSPARENT (1) is a valid mode.
    unsafe {
        SetBkMode(dc, 1);
    }
}
/// Borrow the DIB pixel buffer of w*h pixels.
pub fn dib_pixels<'a>(pixels: *mut u32, w: i32, h: i32) -> &'a mut [u32] {
    // SAFETY: pixels comes from CreateDIBSection for a w by h 32-bit bitmap and stays valid until the bitmap is deleted;
    // callers hold the owning Canvas mutably.
    unsafe { std::slice::from_raw_parts_mut(pixels, (w * h) as usize) }
}
/// Copy the DIB pixel bytes (len bytes) out of the buffer.
pub fn dib_bytes(pixels: *mut u32, len: usize) -> Vec<u8> {
    // SAFETY: pixels points to at least len bytes of DIB memory owned by the Canvas.
    unsafe { std::slice::from_raw_parts(pixels as *const u8, len).to_vec() }
}
pub fn gdi_flush() {
    // SAFETY: GdiFlush takes no arguments.
    unsafe {
        GdiFlush();
    }
}
pub fn blit_to_window(w: H, dc: H, width: i32, height: i32) {
    // SAFETY: w is a window handle and dc is the canvas memory DC; GetDC/ReleaseDC are paired.
    unsafe {
        let d = GetDC(w);
        BitBlt(d, 0, 0, width, height, dc, 0, 0, 0xcc0020);
        ReleaseDC(w, d);
    }
}
pub fn create_font(height: i32, weight: i32, face: &[u16]) -> H {
    // SAFETY: face is a NUL-terminated UTF-16 buffer alive for the call; remaining arguments are scalars.
    unsafe { CreateFontW(height, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr()) }
}
pub fn set_text_color(dc: H, color: u32) {
    // SAFETY: dc is a valid DC and color is a COLORREF scalar.
    unsafe {
        SetTextColor(dc, color);
    }
}
pub fn draw_text(dc: H, s: &[u16], r: &mut Rect, flags: u32) {
    // SAFETY: s is a NUL-terminated UTF-16 buffer and r is a valid writable Rect.
    unsafe {
        DrawTextW(dc, s.as_ptr(), -1, r, flags);
    }
}
/// Resize a top-level Win32 window so its client area matches `cw x ch` pixels.
pub fn set_window_size(w: H, cw: i32, ch: i32, style: u32) {
    if w == 0 || cw <= 0 || ch <= 0 {
        return;
    }
    let mut r = Rect { l: 0, t: 0, r: cw, b: ch };
    // SAFETY: r is a valid writable Rect; SetWindowPos resizes without moving or changing z-order.
    unsafe {
        AdjustWindowRect(&mut r, style, 0);
        let swp_nomove = 0x0002;
        let swp_nozorder = 0x0004;
        let swp_noactivate = 0x0010;
        SetWindowPos(
            w,
            0,
            0,
            0,
            r.r - r.l,
            r.b - r.t,
            swp_nomove | swp_nozorder | swp_noactivate,
        );
    }
}

#[repr(C)]
struct DataBlob {
    cb_data: u32,
    pb_data: *mut u8,
}

#[link(name = "crypt32")]
extern "system" {
    fn CryptProtectData(
        p_data_in: *const DataBlob,
        sz_data_descr: *const u16,
        p_optional_entropy: *const DataBlob,
        pv_reserved: *mut core::ffi::c_void,
        p_prompt_struct: *mut core::ffi::c_void,
        dw_flags: u32,
        p_data_out: *mut DataBlob,
    ) -> i32;
    fn CryptUnprotectData(
        p_data_in: *const DataBlob,
        ppsz_data_descr: *mut *mut u16,
        p_optional_entropy: *const DataBlob,
        pv_reserved: *mut core::ffi::c_void,
        p_prompt_struct: *mut core::ffi::c_void,
        dw_flags: u32,
        p_data_out: *mut DataBlob,
    ) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn LocalFree(h_mem: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x01;

/// Encrypt secret bytes for the current Windows user with DPAPI (`CryptProtectData`).
pub fn dpapi_protect(plain: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(plain.len()).map_err(|_| "Secret payload exceeds DPAPI size bound")?;
    let input = DataBlob {
        cb_data: len,
        pb_data: plain.as_ptr() as *mut u8,
    };
    let mut output = DataBlob {
        cb_data: 0,
        pb_data: std::ptr::null_mut(),
    };
    // SAFETY: `input` points to `plain` for the duration of the call; `output` is initialized
    // by `CryptProtectData` and freed unconditionally with `LocalFree` when non-null.
    let ok = unsafe {
        CryptProtectData(
            &input,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        return Err("Windows DPAPI CryptProtectData failed".into());
    }
    let bytes = if output.pb_data.is_null() || output.cb_data == 0 {
        Vec::new()
    } else {
        // SAFETY: `CryptProtectData` succeeded and returned `cb_data` valid bytes at `pb_data`.
        let slice = unsafe { std::slice::from_raw_parts(output.pb_data, output.cb_data as usize) };
        let copied = slice.to_vec();
        // SAFETY: `output.pb_data` was allocated by `CryptProtectData` and must be freed via `LocalFree`.
        unsafe {
            LocalFree(output.pb_data.cast());
        }
        copied
    };
    Ok(bytes)
}

/// Decrypt secret bytes protected with [`dpapi_protect`] (`CryptUnprotectData`).
pub fn dpapi_unprotect(cipher: &[u8]) -> Result<Vec<u8>, String> {
    let len = u32::try_from(cipher.len()).map_err(|_| "Encrypted payload exceeds DPAPI size bound")?;
    let input = DataBlob {
        cb_data: len,
        pb_data: cipher.as_ptr() as *mut u8,
    };
    let mut output = DataBlob {
        cb_data: 0,
        pb_data: std::ptr::null_mut(),
    };
    // SAFETY: `input` points to `cipher` for the duration of the call; `output` is allocated
    // by `CryptUnprotectData` and freed unconditionally with `LocalFree` when non-null.
    let ok = unsafe {
        CryptUnprotectData(
            &input,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        return Err("Windows DPAPI CryptUnprotectData failed".into());
    }
    let bytes = if output.pb_data.is_null() || output.cb_data == 0 {
        Vec::new()
    } else {
        // SAFETY: `CryptUnprotectData` succeeded and returned `cb_data` valid bytes at `pb_data`.
        let slice = unsafe { std::slice::from_raw_parts(output.pb_data, output.cb_data as usize) };
        let copied = slice.to_vec();
        // SAFETY: `output.pb_data` was allocated by `CryptUnprotectData` and must be freed via `LocalFree`.
        unsafe {
            LocalFree(output.pb_data.cast());
        }
        copied
    };
    Ok(bytes)
}

#[cfg(test)]
mod win_projector_tests {
    use super::*;

    #[test]
    fn unpack_signed_lparam_coords_preserves_negative_multimonitor_positions() {
        let pack = |x: i16, y: i16| -> H {
            (((y as u16 as usize) << 16) | (x as u16 as usize)) as H
        };
        assert_eq!(unpack_signed_lparam_coords(pack(0, 0)), (0, 0));
        assert_eq!(unpack_signed_lparam_coords(pack(1440, 900)), (1440, 900));
        assert_eq!(unpack_signed_lparam_coords(pack(-1920, -120)), (-1920, -120));
        assert_eq!(unpack_signed_lparam_coords(pack(-1, 250)), (-1, 250));
    }

    #[test]
    fn projector_proc_records_wm_move_for_registered_window() {
        let fake_hwnd: H = 0x1234_5678;
        register_projector_window(fake_hwnd, false);
        let lparam: H = ((((-120i16) as u16 as usize) << 16) | ((-1920i16) as u16 as usize)) as H;
        // SAFETY: fake_hwnd is unregistered with Win32 so GetWindowRect returns 0 and projector_proc
        // falls back cleanly to unpacking signed lParam coordinates without dereferencing any pointer.
        let handled = unsafe { projector_proc(fake_hwnd, 0x0003, 0, lparam) };
        assert_eq!(handled, 0);
        let ev = take_projector_events(fake_hwnd);
        assert_eq!(ev.moved, Some((-1920, -120)));
        unregister_projector_window(fake_hwnd);
    }
}

/// Classify the return value and immediately-read `GetLastError()` code from
/// `AdjustTokenPrivileges` after clearing `SetLastError(0)` immediately before
/// the call.
///
/// Per the Win32 `AdjustTokenPrivileges` ABI (`winerror.h`):
/// - `changed == 0` indicates an API failure described by `last_error`.
/// - `changed != 0 && last_error == ERROR_SUCCESS (0)` means the privilege was
///   enabled on the token.
/// - `changed != 0 && last_error == ERROR_NOT_ALL_ASSIGNED (1300)` means the
///   token does not hold `SeShutdownPrivilege`.
/// - Any other nonzero `last_error` is reported as a distinct OS failure.
fn check_adjust_token_privileges(changed: i32, last_error: u32) -> Result<(), String> {
    const ERROR_SUCCESS: u32 = 0;
    const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
    if changed == 0 {
        return Err(format!(
            "AdjustTokenPrivileges failed (error {last_error}): {}",
            std::io::Error::from_raw_os_error(last_error as i32)
        ));
    }
    match last_error {
        ERROR_SUCCESS => Ok(()),
        ERROR_NOT_ALL_ASSIGNED => Err(format!(
            "SeShutdownPrivilege is not assigned to the process token (ERROR_NOT_ALL_ASSIGNED, {ERROR_NOT_ALL_ASSIGNED}): {}",
            std::io::Error::from_raw_os_error(last_error as i32)
        )),
        other => Err(format!(
            "AdjustTokenPrivileges reported unexpected error {other}: {}",
            std::io::Error::from_raw_os_error(other as i32)
        )),
    }
}

/// Enable `SeShutdownPrivilege` on the current process token, execute `action`,
/// and immediately restore the prior privilege state and close the handle.
fn with_shutdown_privilege<T>(action: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    use std::ffi::c_void;
    use std::ptr::null_mut;
    type Handle = *mut c_void;
    // Exact Win32 ABI constants from the platform SDK headers:
    // - `winnt.h`: `SE_PRIVILEGE_ENABLED = 0x0000_0002`,
    //   `TOKEN_QUERY = 0x0008`, `TOKEN_ADJUST_PRIVILEGES = 0x0020`.
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    #[repr(C)]
    #[derive(Default)]
    struct Privileges {
        count: u32,
        luid: [u32; 2],
        attributes: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn GetLastError() -> u32;
        fn SetLastError(dw_err_code: u32);
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
        fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut [u32; 2]) -> i32;
        fn AdjustTokenPrivileges(
            token: Handle,
            disable: i32,
            new: *const Privileges,
            size: u32,
            old: *mut Privileges,
            used: *mut u32,
        ) -> i32;
    }
    let name: Vec<u16> = "SeShutdownPrivilege".encode_utf16().chain([0]).collect();
    let mut grant = Privileges {
        count: 1,
        attributes: SE_PRIVILEGE_ENABLED,
        ..Default::default()
    };
    let mut old = Privileges::default();
    let mut used = 0;
    let mut token = null_mut();
    // SAFETY: input is NUL-terminated, the token and single-entry privilege
    // buffers are live across the calls, `SetLastError(0)` clears stale thread
    // error state immediately before `AdjustTokenPrivileges`, `GetLastError()`
    // is read immediately afterward, and only a successfully opened handle is
    // closed.
    unsafe {
        if LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut grant.luid) == 0
            || OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut token,
            ) == 0
        {
            return Err(std::io::Error::last_os_error().to_string());
        }
        SetLastError(0);
        let changed = AdjustTokenPrivileges(
            token,
            0,
            &grant,
            std::mem::size_of::<Privileges>() as u32,
            &mut old,
            &mut used,
        );
        let adjust_err = GetLastError();
        let result = match check_adjust_token_privileges(changed, adjust_err) {
            Err(e) => Err(e),
            Ok(()) => {
                let outcome = action();
                SetLastError(0);
                let _ = AdjustTokenPrivileges(token, 0, &old, 0, null_mut(), null_mut());
                outcome
            }
        };
        crate::win_kernel::CloseHandle(token);
        result
    }
}

/// Request an orderly shutdown or suspend, restoring our original privileges
/// immediately after the OS call. Never force applications closed.
pub fn request_power(sleep: bool) -> Result<(), String> {
    // Exact Win32 ABI constants from the platform SDK headers:
    // - `winuser.h`: `EWX_POWEROFF = 0x0000_0008` (orderly, without `EWX_FORCE`).
    // - `reason.h`: `SHTDN_REASON_MAJOR_APPLICATION = 0x0004_0000`,
    //   `SHTDN_REASON_FLAG_PLANNED = 0x8000_0000`.
    const EWX_POWEROFF: u32 = 0x0000_0008;
    const SHTDN_REASON_MAJOR_APPLICATION: u32 = 0x0004_0000;
    const SHTDN_REASON_FLAG_PLANNED: u32 = 0x8000_0000;
    #[link(name = "user32")]
    extern "system" {
        fn ExitWindowsEx(flags: u32, reason: u32) -> i32;
    }
    #[link(name = "powrprof")]
    extern "system" {
        fn SetSuspendState(hibernate: u8, force: u8, disable_wake: u8) -> u8;
    }
    with_shutdown_privilege(|| {
        // SAFETY: `powrprof.h` `SetSuspendState(bHibernate = FALSE, bForce = FALSE,
        // bWakeupEventsDisabled = FALSE)` requests orderly sleep, and `ExitWindowsEx`
        // uses orderly `EWX_POWEROFF` without `EWX_FORCE`.
        let ok = unsafe {
            if sleep {
                SetSuspendState(0, 0, 0) != 0
            } else {
                ExitWindowsEx(
                    EWX_POWEROFF,
                    SHTDN_REASON_FLAG_PLANNED | SHTDN_REASON_MAJOR_APPLICATION,
                ) != 0
            }
        };
        if ok {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error().to_string())
        }
    })
}

#[cfg(test)]
mod power_privilege_tests {
    use super::{check_adjust_token_privileges, with_shutdown_privilege};

    #[test]
    fn adjust_token_privileges_distinguishes_success_not_assigned_and_failures() {
        assert!(check_adjust_token_privileges(1, 0).is_ok());

        let not_assigned = check_adjust_token_privileges(1, 1300).unwrap_err();
        assert!(
            not_assigned.contains("ERROR_NOT_ALL_ASSIGNED") && not_assigned.contains("1300"),
            "unexpected error: {not_assigned}"
        );

        let other_err = check_adjust_token_privileges(1, 5).unwrap_err();
        assert!(
            other_err.contains("5") && !other_err.contains("ERROR_NOT_ALL_ASSIGNED"),
            "unexpected error: {other_err}"
        );

        let api_fail = check_adjust_token_privileges(0, 6).unwrap_err();
        assert!(
            api_fail.contains("AdjustTokenPrivileges failed") && api_fail.contains("6"),
            "unexpected error: {api_fail}"
        );
    }

    #[test]
    fn stale_thread_last_error_does_not_poison_shutdown_privilege_acquisition() {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetLastError(dw_err_code: u32);
        }
        // Seed a stale thread error (ERROR_FILE_NOT_FOUND = 2) before acquiring
        // the privilege. The closure is a safe dry-run and never calls
        // ExitWindowsEx or SetSuspendState.
        unsafe {
            SetLastError(2);
        }
        match with_shutdown_privilege(|| Ok("dry-run")) {
            Ok(tag) => assert_eq!(tag, "dry-run"),
            Err(err) => {
                // On tokens without SeShutdownPrivilege, the error must report
                // ERROR_NOT_ALL_ASSIGNED (1300), never the stale error 2.
                assert!(
                    err.contains("ERROR_NOT_ALL_ASSIGNED") || err.contains("1300"),
                    "stale LastError leaked into privilege check: {err}"
                );
            }
        }
    }
}
