//! The system tray boundary: a static link-time `Shell_NotifyIconW` wrapper
//! on Windows, with a clean no-op parity on every other platform.
//!
//! The tray is the product's headless control surface: a small icon in the
//! notification area with a menu, and a hidden window that receives the
//! shell's tray notifications. On Windows this module owns that boundary:
//!
//! - a dedicated tray thread registers one window class, creates one hidden
//!   window per tray, adds the notification icon with
//!   `Shell_NotifyIconW` and pumps the window's messages;
//! - a right click opens the product's menu with `TrackPopupMenu` and
//!   `TPM_RETURNCMD`, so the chosen menu item comes back synchronously;
//! - a left double click (or the shell's select notification) reports an
//!   activation;
//! - the product side holds a `Tray` handle: it sets the tooltip and the
//!   menu, polls tray events and removes the icon. Commands travel to the
//!   tray thread over a channel and wake its message pump; the tray thread
//!   is the only thread that touches the window, the icon and the menu.
//!
//! On every other platform the same API compiles and behaves as a no-op:
//! `show` succeeds, the tooltip and menu setters do nothing, no event is
//! ever delivered and `remove` is safe. The product runs identically
//! headless; only the icon is absent.
//!
//! Every foreign struct is declared from the real Windows prototype and its
//! layout is pinned by compile-time assertions against the values a C probe
//! compiled against the Windows headers measured:
//!
//! - `NOTIFYICONDATAW` is 976 bytes: `cbSize` at 0, `hWnd` at 8, `uID` at
//!   16, `uFlags` at 20, `uCallbackMessage` at 24, `hIcon` at 32, `szTip`
//!   at 40 (256 bytes), `dwState` at 296, `dwStateMask` at 300, `szInfo` at
//!   304 (512 bytes), the `uTimeout`/`uVersion` union at 816, `szInfoTitle`
//!   at 820 (128 bytes), `dwInfoFlags` at 948, `guidItem` at 952 and
//!   `hBalloonIcon` at 968.
//! - `WNDCLASSEXW` is 80 bytes and carries twelve fields: `cbSize` at 0,
//!   `style` at 4, `lpfnWndProc` at 8, `cbClsExtra` at 16, `cbWndExtra` at
//!   20, `hInstance` at 24, `hIcon` at 32, `hCursor` at 40,
//!   `hbrBackground` at 48, `lpszMenuName` at 56, `lpszClassName` at 64 and
//!   `hIconSm` at 72.
//! - `MSG` is 48 bytes: `hwnd` at 0, `message` at 8, `wParam` at 16,
//!   `lParam` at 24, `time` at 32 and `pt` at 36.
//!
//! The message, flag and resource codes are the header values: `NIM_ADD` 0,
//! `NIM_MODIFY` 1, `NIM_DELETE` 2, `NIM_SETVERSION` 4; `NIF_MESSAGE` 0x1,
//! `NIF_ICON` 0x2, `NIF_TIP` 0x4; `NIN_SELECT` 0x400; `WM_APP` 0x8000,
//! `WM_DESTROY` 0x2, `WM_RBUTTONUP` 0x205, `WM_LBUTTONDBLCLK` 0x203;
//! `TPM_RIGHTBUTTON` 0x2, `TPM_RETURNCMD` 0x100; `MF_STRING` 0;
//! `CS_HREDRAW` 0x2, `CS_VREDRAW` 0x1; `IDI_APPLICATION` 32512;
//! `GWLP_USERDATA` -21.
//!
//! The module holds no runtime dependency beyond the linked system
//! libraries (shell32, user32, kernel32, all link-time) and starts no
//! external program.

use std::sync::mpsc::{self, Receiver};

#[cfg(windows)]
use windows_impl::LiveTray;

// ---------------------------------------------------------------------------
// The public vocabulary: identical on every platform
// ---------------------------------------------------------------------------

/// The result of a tray operation.
pub type R<T> = Result<T, String>;

/// One entry of the tray menu. The id is the product's own namespace: the
/// tray reports it back when the entry is chosen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuItemSpec {
    /// The id the tray reports when this entry is chosen.
    pub id: u32,
    /// The label the menu draws.
    pub label: String,
}

/// What the tray shows: the icon's tooltip and its menu.
#[derive(Clone, Debug)]
pub struct TraySpec {
    /// The tooltip the icon shows.
    pub tooltip: String,
    /// The menu the right click opens.
    pub menu: Vec<MenuItemSpec>,
}

/// An event the tray delivers to the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayEvent {
    /// A menu entry was chosen; the id names the entry.
    Menu(u32),
    /// The tray icon was activated: a left double click, or the shell's
    /// select notification for a single left click.
    Activate,
}

/// True when this platform offers the tray. The tray is the Windows
/// notification area; elsewhere the API is a no-op parity.
pub fn is_supported() -> bool {
    cfg!(windows)
}

// ---------------------------------------------------------------------------
// The handle: the same shape on every platform
// ---------------------------------------------------------------------------

/// A shown tray icon. The handle owns the tray thread on Windows and is a
/// no-op placeholder elsewhere. Dropping it removes the icon.
pub struct Tray {
    #[cfg(windows)]
    live: Option<LiveTray>,
    events: Receiver<TrayEvent>,
}

impl Tray {
    /// Show the tray icon with the given tooltip and menu.
    ///
    /// On Windows this starts the tray thread and waits until the icon is
    /// registered with the shell. On every other platform it succeeds
    /// without doing anything: the no-op parity.
    pub fn show(spec: &TraySpec) -> R<Tray> {
        let (event_tx, events) = mpsc::channel();
        #[cfg(windows)]
        {
            use windows_impl::run_tray;
            let (command_tx, command_rx) = mpsc::channel();
            let (ready_tx, ready_rx) = mpsc::channel();
            let spec = spec.clone();
            let worker = std::thread::Builder::new()
                .name("disc-tray".to_string())
                .spawn(move || run_tray(spec, command_rx, event_tx, ready_tx))
                .map_err(|e| format!("the tray thread could not start: {e}"))?;
            let ready = ready_rx
                .recv()
                .map_err(|_| "the tray thread ended before it became ready".to_string())?;
            let hwnd = ready?;
            Ok(Tray {
                live: Some(LiveTray::new(hwnd, command_tx, worker)),
                events,
            })
        }
        #[cfg(not(windows))]
        {
            // Nothing sends on this platform; the receiver simply stays
            // empty and every method below is a no-op.
            let _ = spec;
            drop(event_tx);
            Ok(Tray { events })
        }
    }

    /// Change the icon's tooltip. The change is applied on the tray thread.
    pub fn set_tooltip(&self, text: &str) {
        #[cfg(windows)]
        if let Some(live) = &self.live {
            live.send(TrayCommand::SetTooltip(text.to_string()));
        }
        #[cfg(not(windows))]
        let _ = text;
    }

    /// Replace the icon's menu. The change is applied on the tray thread;
    /// the next right click opens the new menu.
    pub fn set_menu(&self, menu: &[MenuItemSpec]) {
        #[cfg(windows)]
        if let Some(live) = &self.live {
            live.send(TrayCommand::SetMenu(menu.to_vec()));
        }
        #[cfg(not(windows))]
        let _ = menu;
    }

    /// The next tray event, or None when no event is pending. This never
    /// blocks.
    pub fn poll_event(&self) -> Option<TrayEvent> {
        self.events.try_recv().ok()
    }

    /// Remove the icon and stop the tray thread. Removing twice is safe;
    /// dropping the handle removes it as well.
    pub fn remove(&mut self) {
        #[cfg(windows)]
        if let Some(mut live) = self.live.take() {
            live.shutdown();
        }
    }
}

impl Drop for Tray {
    fn drop(&mut self) {
        self.remove();
    }
}

// ---------------------------------------------------------------------------
// The Windows implementation
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod windows_impl {
    use super::{
        wide, write_tip, MenuItemSpec, R, TrayCommand, TrayEvent, CS_HREDRAW, CS_VREDRAW,
        GWLP_USERDATA, IDI_APPLICATION, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE,
        NIM_MODIFY, NIM_SETVERSION, NIN_SELECT, TRAY_CALLBACK_MESSAGE, TPM_RETURNCMD,
        TPM_RIGHTBUTTON,
    };
    // The message record and the six windowing symbols below are shared
    // with the platform module; reusing its declarations keeps one
    // prototype per symbol.
    use crate::platform_win::Msg;
    use std::ffi::c_void;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::sync::{Mutex, OnceLock};
    use std::thread::JoinHandle;

    pub type HWND = isize;
    pub type HICON = isize;
    pub type HMENU = isize;
    pub type HINSTANCE = isize;
    pub type HCURSOR = isize;
    pub type HBRUSH = isize;

    /// The window procedure the shell calls for the tray window.
    pub type WindowProc = unsafe extern "system" fn(HWND, u32, isize, isize) -> isize;

    /// The shell's notification record. The layout is the Windows header's:
    /// 976 bytes on the 64-bit targets, with the union of `uTimeout` and
    /// `uVersion` as the single four byte slot at 816.
    #[repr(C)]
    pub struct NotifyIconDataW {
        /// The size of this structure, in bytes.
        pub cb_size: u32,
        /// The window that receives the tray notifications.
        pub h_wnd: HWND,
        /// The identifier of this notification icon.
        pub u_id: u32,
        /// Which members carry data.
        pub u_flags: u32,
        /// The message the shell posts for tray events.
        pub u_callback_message: u32,
        /// The icon the shell shows.
        pub h_icon: HICON,
        /// The tooltip, 128 wide characters.
        pub sz_tip: [u16; 128],
        /// The icon state.
        pub dw_state: u32,
        /// The state bits that apply.
        pub dw_state_mask: u32,
        /// The balloon text, 256 wide characters.
        pub sz_info: [u16; 256],
        /// The union of the balloon timeout and the shell version.
        pub u_timeout_or_version: u32,
        /// The balloon title, 64 wide characters.
        pub sz_info_title: [u16; 64],
        /// The balloon flags.
        pub dw_info_flags: u32,
        /// The custom notification item identifier.
        pub guid_item: [u8; 16],
        /// The balloon icon.
        pub h_balloon_icon: HICON,
    }

    /// The window class record. The layout is the Windows header's: 80
    /// bytes, twelve fields, `hIconSm` last at 72.
    #[repr(C)]
    pub struct WndClassExW {
        /// The size of this structure, in bytes.
        pub cb_size: u32,
        /// The class style.
        pub style: u32,
        /// The window procedure.
        pub lpfn_wnd_proc: WindowProc,
        /// Extra bytes after the class structure.
        pub cb_cls_extra: i32,
        /// Extra bytes after the window structure.
        pub cb_wnd_extra: i32,
        /// The instance that owns the class.
        pub h_instance: HINSTANCE,
        /// The class icon.
        pub h_icon: HICON,
        /// The class cursor.
        pub h_cursor: HCURSOR,
        /// The class background brush.
        pub hbr_background: HBRUSH,
        /// The class menu.
        pub lpsz_menu_name: *const u16,
        /// The class name.
        pub lpsz_class_name: *const u16,
        /// The small icon.
        pub h_icon_sm: HICON,
    }

    /// A screen point. The layout is the Windows header's: two 32-bit longs.
    #[repr(C)]
    pub struct Point {
        /// The horizontal coordinate.
        pub x: i32,
        /// The vertical coordinate.
        pub y: i32,
    }

    // The layout assertions pin the Rust declarations to the values the C
    // probe measured against the Windows headers. The offsets of adjacent
    // fields pin the sizes of the fixed buffers between them.
    const _: () = assert!(std::mem::size_of::<NotifyIconDataW>() == 976);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, cb_size) == 0);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, h_wnd) == 8);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, u_id) == 16);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, u_flags) == 20);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, u_callback_message) == 24);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, h_icon) == 32);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, sz_tip) == 40);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, dw_state) == 296);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, dw_state_mask) == 300);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, sz_info) == 304);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, u_timeout_or_version) == 816);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, sz_info_title) == 820);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, dw_info_flags) == 948);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, guid_item) == 952);
    const _: () = assert!(std::mem::offset_of!(NotifyIconDataW, h_balloon_icon) == 968);

    const _: () = assert!(std::mem::size_of::<WndClassExW>() == 80);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, cb_size) == 0);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, style) == 4);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, lpfn_wnd_proc) == 8);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, cb_cls_extra) == 16);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, cb_wnd_extra) == 20);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, h_instance) == 24);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, h_icon) == 32);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, h_cursor) == 40);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, hbr_background) == 48);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, lpsz_menu_name) == 56);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, lpsz_class_name) == 64);
    const _: () = assert!(std::mem::offset_of!(WndClassExW, h_icon_sm) == 72);

    // The shared message record keeps the Windows header's layout: the
    // window at 0, the message code at 8, the two parameters at 16 and 24,
    // 48 bytes in total. The probe pinned these offsets against the real
    // Windows headers.
    const _: () = assert!(std::mem::size_of::<Msg>() == 48);
    const _: () = assert!(std::mem::offset_of!(Msg, hwnd) == 0);
    const _: () = assert!(std::mem::offset_of!(Msg, id) == 8);
    const _: () = assert!(std::mem::offset_of!(Msg, wp) == 16);
    const _: () = assert!(std::mem::offset_of!(Msg, lp) == 24);
    const _: () = assert!(std::mem::size_of::<Point>() == 8);

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *mut NotifyIconDataW) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(lp_window_class: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: HWND,
            menu: HMENU,
            instance: HINSTANCE,
            param: isize,
        ) -> HWND;
        fn DestroyWindow(hwnd: HWND) -> i32;
        fn DestroyIcon(icon: HICON) -> i32;
        fn LoadIconW(instance: HINSTANCE, name: usize) -> HICON;
        fn GetMessageW(message: *mut Msg, hwnd: HWND, minimum: u32, maximum: u32) -> i32;
        fn TranslateMessage(message: *const Msg) -> i32;
        fn DispatchMessageW(message: *const Msg) -> isize;
        fn DefWindowProcW(hwnd: HWND, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn PostMessageW(hwnd: HWND, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn SetWindowLongPtrW(hwnd: HWND, index: i32, value: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: HWND, index: i32) -> isize;
        fn SetForegroundWindow(hwnd: HWND) -> i32;
        fn GetCursorPos(point: *mut Point) -> i32;
        fn CreatePopupMenu() -> HMENU;
        fn AppendMenuW(menu: HMENU, flags: u32, id: isize, item: *const u16) -> i32;
        fn DestroyMenu(menu: HMENU) -> i32;
        fn TrackPopupMenu(
            menu: HMENU,
            flags: u32,
            x: i32,
            y: i32,
            reserved: i32,
            hwnd: HWND,
            rect: *const c_void,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> HINSTANCE;
        fn GetLastError() -> u32;
    }

    /// The state the tray window's window procedure works on. One tray
    /// thread owns one state; the window procedure reaches it through the
    /// window's user data slot.
    struct TrayState {
        /// The channel the tray events travel on.
        events: Sender<TrayEvent>,
        /// The menu the right click opens.
        menu: Vec<MenuItemSpec>,
    }

    /// The registered window class atom, process wide.
    static CLASS_ATOM: OnceLock<u16> = OnceLock::new();
    /// Serialises the one-time class registration.
    static CLASS_LOCK: Mutex<()> = Mutex::new(());
    /// The icon identifiers, process wide, starting at one.
    static NEXT_ICON_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// The product side of a shown tray: the window handle, the command
    /// channel and the tray thread.
    pub struct LiveTray {
        /// The tray window.
        hwnd: HWND,
        /// The channel product commands travel on.
        command_tx: Sender<TrayCommand>,
        /// The tray thread.
        worker: Option<JoinHandle<()>>,
    }

    impl LiveTray {
        /// Build the product side of a shown tray.
        pub fn new(hwnd: HWND, command_tx: Sender<TrayCommand>, worker: JoinHandle<()>) -> LiveTray {
            LiveTray {
                hwnd,
                command_tx,
                worker: Some(worker),
            }
        }

        /// Send one product command and wake the tray thread's message
        /// pump, so a blocked pump notices the command at once.
        pub fn send(&self, command: TrayCommand) {
            if self.command_tx.send(command).is_ok() {
                // SAFETY: `hwnd` names the window the tray thread created
                // and owns; PostMessageW is thread-safe and the window is
                // alive until the thread's own cleanup destroys it, which
                // happens after this handle has been dropped or shut down.
                unsafe { PostMessageW(self.hwnd, super::TRAY_WAKE_MESSAGE, 0, 0) };
            }
        }

        /// Ask the tray thread to quit and wait for it. The thread removes
        /// the icon, frees its state and destroys its window before it
        /// ends, so nothing outlives the join.
        pub fn shutdown(&mut self) {
            self.send(TrayCommand::Quit);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }

    /// The window procedure of every tray window.
    ///
    /// # Safety
    /// Called by the system for messages to a tray window. The user data
    /// slot holds a `*mut TrayState` owned by the tray thread that created
    /// the window; the pointer is valid for the window's whole life and is
    /// freed by that thread after `DestroyWindow` returns.
    unsafe extern "system" fn tray_window_proc(
        hwnd: HWND,
        msg: u32,
        w_param: isize,
        l_param: isize,
    ) -> isize {
        match msg {
            super::TRAY_CALLBACK_MESSAGE => {
                // SAFETY: the user data slot was set to a leaked
                // `Box<TrayState>` right after the window was created and
                // before the icon was added, so the shell cannot deliver
                // this message before the pointer exists.
                let state_ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut TrayState;
                if state_ptr.is_null() {
                    return 0;
                }
                let state = &mut *state_ptr;
                match w_param as u32 {
                    // A right click opens the product's menu at the
                    // cursor.
                    super::WM_RBUTTONUP => show_popup_menu(hwnd, state),
                    // A left double click, or the shell's select
                    // notification for a single left click, activates the
                    // product window.
                    super::WM_LBUTTONDBLCLK | NIN_SELECT => {
                        let _ = state.events.send(TrayEvent::Activate);
                    }
                    _ => {}
                }
                0
            }
            super::WM_DESTROY => 0,
            _ => {
                // SAFETY: `hwnd`, `msg`, `w_param` and `l_param` are
                // exactly the arguments the system handed this procedure,
                // and DefWindowProcW performs the default handling.
                unsafe { DefWindowProcW(hwnd, msg, w_param as usize, l_param) }
            }
        }
    }

    /// Open the tray menu at the cursor and report the chosen entry.
    ///
    /// # Safety
    /// Called from the tray window's window procedure. `state` points to
    /// the `TrayState` the tray thread owns; the menu handles are created
    /// and destroyed inside this call.
    unsafe fn show_popup_menu(hwnd: HWND, state: &mut TrayState) {
        let mut point = Point { x: 0, y: 0 };
        // SAFETY: `point` is a valid `POINT` the call fills.
        GetCursorPos(&mut point);
        // SAFETY: CreatePopupMenu allocates a menu; a null return means
        // the menu could not be created and there is nothing to show.
        let menu = CreatePopupMenu();
        if menu == 0 {
            return;
        }
        for item in &state.menu {
            let label = wide(&item.label);
            // SAFETY: `menu` is the handle above, `item.id` is the entry's
            // product id and `label` is a null-terminated wide string that
            // outlives the call.
            AppendMenuW(menu, super::MF_STRING, item.id as isize, label.as_ptr());
        }
        // The menu closes when the user clicks away only when its owner is
        // the foreground window.
        // SAFETY: `hwnd` is the tray window's handle.
        SetForegroundWindow(hwnd);
        // SAFETY: `menu` is the handle above, the point is the cursor's,
        // `hwnd` is the tray window and the return rectangle is null. With
        // TPM_RETURNCMD the return value is the chosen entry's id, or zero
        // when the menu closed without a choice.
        let selected = TrackPopupMenu(
            menu,
            TPM_RIGHTBUTTON | TPM_RETURNCMD,
            point.x,
            point.y,
            0,
            hwnd,
            std::ptr::null(),
        );
        // SAFETY: `menu` was created above and is not used afterwards.
        DestroyMenu(menu);
        if selected > 0 {
            let _ = state.events.send(TrayEvent::Menu(selected as u32));
        }
    }

    /// Register the tray window class once per process.
    fn register_class() -> R<u16> {
        if let Some(atom) = CLASS_ATOM.get() {
            return Ok(*atom);
        }
        let _guard = CLASS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(atom) = CLASS_ATOM.get() {
            return Ok(*atom);
        }
        // SAFETY: `class_name` is a null-terminated wide string that
        // outlives the registration call, and every field of the class
        // record is set; RegisterClassExW copies what it needs.
        let result = unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            if instance == 0 {
                return Err(format!(
                    "GetModuleHandleW failed with error {}",
                    GetLastError()
                ));
            }
            let class_name = wide(super::CLASS_NAME);
            let class = WndClassExW {
                cb_size: std::mem::size_of::<WndClassExW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfn_wnd_proc: tray_window_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: instance,
                h_icon: 0,
                h_cursor: 0,
                hbr_background: 0,
                lpsz_menu_name: std::ptr::null(),
                lpsz_class_name: class_name.as_ptr(),
                h_icon_sm: 0,
            };
            let atom = RegisterClassExW(&class);
            if atom != 0 {
                Ok(atom)
            } else {
                Err(format!(
                    "RegisterClassExW failed with error {}",
                    GetLastError()
                ))
            }
        };
        if let Ok(atom) = result {
            let _ = CLASS_ATOM.set(atom);
        }
        result
    }

    /// Everything the tray thread built and owns until its cleanup.
    struct BuiltTray {
        /// The hidden window.
        hwnd: HWND,
        /// The icon handle.
        icon: HICON,
        /// The window procedure's state.
        state: *mut TrayState,
        /// The shell's notification record for this icon.
        notify: NotifyIconDataW,
    }

    /// Build the tray: register the class, create the hidden window, load
    /// the icon and add it to the shell.
    fn build_tray(spec: super::TraySpec, event_tx: Sender<TrayEvent>) -> R<BuiltTray> {
        let atom = register_class()?;
        // SAFETY: GetModuleHandleW with a null name returns the instance
        // handle of the running executable, which is never null in a
        // running process.
        let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
        if instance == 0 {
            return Err(format!(
                "GetModuleHandleW failed with error {}",
                unsafe { GetLastError() }
            ));
        }
        // SAFETY: the class atom names the registered class, the window
        // name is null (the window is never shown), the geometry is zero
        // and the window has no parent, menu or creation parameter. The
        // returned handle is valid until DestroyWindow.
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                atom as *const u16,
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                instance,
                0,
            )
        };
        if hwnd == 0 {
            return Err(format!(
                "CreateWindowExW failed with error {}",
                unsafe { GetLastError() }
            ));
        }
        let state = Box::into_raw(Box::new(TrayState {
            events: event_tx,
            menu: spec.menu,
        }));
        // SAFETY: the user data slot takes the state pointer so the window
        // procedure can reach it; the pointer stays owned by this thread
        // and is freed in the cleanup below.
        unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, state as isize) };
        // SAFETY: LoadIconW with the null instance and the standard
        // application icon resource returns the shell's icon, or null when
        // the resource cannot be loaded.
        let icon = unsafe { LoadIconW(0, IDI_APPLICATION) };
        if icon == 0 {
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                drop(Box::from_raw(state));
                DestroyWindow(hwnd);
            }
            return Err(format!(
                "LoadIconW failed with error {}",
                unsafe { GetLastError() }
            ));
        }
        let icon_id = NEXT_ICON_ID.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let mut notify = NotifyIconDataW {
            cb_size: std::mem::size_of::<NotifyIconDataW>() as u32,
            h_wnd: hwnd,
            u_id: icon_id,
            u_flags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            u_callback_message: TRAY_CALLBACK_MESSAGE,
            h_icon: icon,
            sz_tip: [0; 128],
            dw_state: 0,
            dw_state_mask: 0,
            sz_info: [0; 256],
            u_timeout_or_version: 0,
            sz_info_title: [0; 64],
            dw_info_flags: 0,
            guid_item: [0; 16],
            h_balloon_icon: 0,
        };
        write_tip(&mut notify.sz_tip, &spec.tooltip);
        // SAFETY: `notify` describes the icon fully: the window, the id,
        // the message, the icon handle and the tooltip. The shell copies
        // what it needs and the record stays valid for the icon's life.
        let added = unsafe { Shell_NotifyIconW(NIM_ADD, &mut notify) };
        if added == 0 {
            unsafe {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                drop(Box::from_raw(state));
                DestroyWindow(hwnd);
                DestroyIcon(icon);
            }
            return Err(format!(
                "Shell_NotifyIconW(NIM_ADD) failed with error {}",
                unsafe { GetLastError() }
            ));
        }
        // The version four notification record is the modern shell
        // behaviour; a failure here is not fatal.
        notify.u_timeout_or_version = 4;
        // SAFETY: the same record, now carrying the version the shell
        // should treat this icon with.
        unsafe { Shell_NotifyIconW(NIM_SETVERSION, &mut notify) };
        Ok(BuiltTray {
            hwnd,
            icon,
            state,
            notify,
        })
    }

    /// The tray thread: build the tray, announce readiness, pump messages
    /// and product commands, then remove everything.
    pub fn run_tray(
        spec: super::TraySpec,
        command_rx: Receiver<TrayCommand>,
        event_tx: Sender<TrayEvent>,
        ready: mpsc::Sender<R<HWND>>,
    ) {
        match build_tray(spec, event_tx) {
            Ok(built) => {
                let hwnd = built.hwnd;
                if ready.send(Ok(hwnd)).is_err() {
                    // The product went away before it read the result; the
                    // tray still runs until its handle drops.
                }
                pump(built, command_rx);
            }
            Err(message) => {
                let _ = ready.send(Err(message));
            }
        }
    }

    /// Pump the tray window's messages and the product's commands until
    /// the product asks the tray to quit, then remove the icon, free the
    /// state and destroy the window.
    fn pump(built: BuiltTray, command_rx: Receiver<TrayCommand>) {
        let BuiltTray {
            hwnd,
            icon,
            state,
            mut notify,
        } = built;
        let mut message = Msg::default();
        loop {
            // SAFETY: `message` is a valid MSG the call fills. A positive
            // return is a dispatched message; zero is the quit message and
            // minus one is a failure that ends the pump.
            let retrieved = unsafe { GetMessageW(&mut message, 0, 0, 0) };
            if retrieved <= 0 {
                break;
            }
            // SAFETY: `message` holds the message the system retrieved;
            // TranslateMessage and DispatchMessageW consume it and the
            // window procedure runs on this thread.
            unsafe {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            // Product commands run on the tray thread between messages, so
            // the window, the icon and the menu have one owner.
            let mut quit = false;
            while let Ok(command) = command_rx.try_recv() {
                match command {
                    TrayCommand::SetTooltip(text) => {
                        notify.u_flags = NIF_TIP;
                        write_tip(&mut notify.sz_tip, &text);
                        // SAFETY: the record carries the icon's window, id
                        // and the new tooltip; the shell updates the icon.
                        unsafe { Shell_NotifyIconW(NIM_MODIFY, &mut notify) };
                    }
                    TrayCommand::SetMenu(menu) => {
                        // SAFETY: `state` is the live state pointer; the
                        // menu is replaced for the next right click.
                        unsafe { (*state).menu = menu };
                    }
                    TrayCommand::Quit => {
                        quit = true;
                        break;
                    }
                }
            }
            if quit {
                break;
            }
        }
        // Removal: the icon goes before the window, the window before the
        // icon handle is destroyed.
        // SAFETY: the record still names the live window and icon; the
        // shell removes the icon, then the window is destroyed and its
        // state freed, then the icon handle is destroyed.
        unsafe {
            Shell_NotifyIconW(NIM_DELETE, &mut notify);
            drop(Box::from_raw(state));
            DestroyWindow(hwnd);
            DestroyIcon(icon);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared helpers and the Windows-only codes
// ---------------------------------------------------------------------------

/// The window class name: an identifier, never drawn.
#[cfg(windows)]
const CLASS_NAME: &str = "DiscLibraryTrayWindow";

/// UTF-16 with a terminating null: the form the shell APIs take.
#[allow(dead_code)] // used by the Windows implementation and the tests.
fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copy `text` into a fixed wide buffer, truncated to fit and null
/// terminated: the shell reads the buffer up to the null.
#[allow(dead_code)] // used by the Windows implementation and the tests.
fn write_tip(target: &mut [u16], text: &str) {
    target.fill(0);
    let limit = target.len().saturating_sub(1);
    for (slot, unit) in target.iter_mut().zip(text.encode_utf16().take(limit)) {
        *slot = unit;
    }
}

/// The product commands that travel to the tray thread.
#[cfg(windows)]
enum TrayCommand {
    /// Replace the icon's tooltip.
    SetTooltip(String),
    /// Replace the icon's menu.
    SetMenu(Vec<MenuItemSpec>),
    /// Quit the tray thread.
    Quit,
}

// The message, flag and resource codes below are the values the Windows
// headers carry; the C probe compiled against those headers confirmed each
// one. See the module documentation.

/// Add an icon to the taskbar's notification area.
#[cfg(windows)]
const NIM_ADD: u32 = 0;
/// Modify an existing icon.
#[cfg(windows)]
const NIM_MODIFY: u32 = 1;
/// Remove an icon.
#[cfg(windows)]
const NIM_DELETE: u32 = 2;
/// Set the notification record's shell version.
#[cfg(windows)]
const NIM_SETVERSION: u32 = 4;

/// The notification record carries a message callback.
#[cfg(windows)]
const NIF_MESSAGE: u32 = 0x1;
/// The notification record carries an icon.
#[cfg(windows)]
const NIF_ICON: u32 = 0x2;
/// The notification record carries a tooltip.
#[cfg(windows)]
const NIF_TIP: u32 = 0x4;

/// The shell's select notification for a single left click.
#[cfg(windows)]
const NIN_SELECT: u32 = 0x400;

/// The application message range.
#[cfg(windows)]
const WM_APP: u32 = 0x8000;
/// The window is destroyed.
#[cfg(windows)]
const WM_DESTROY: u32 = 0x0002;
/// The right mouse button was released.
#[cfg(windows)]
const WM_RBUTTONUP: u32 = 0x0205;
/// The left mouse button was double clicked.
#[cfg(windows)]
const WM_LBUTTONDBLCLK: u32 = 0x0203;

/// The menu opens on the right button.
#[cfg(windows)]
const TPM_RIGHTBUTTON: u32 = 0x0002;
/// The menu returns the chosen entry's id.
#[cfg(windows)]
const TPM_RETURNCMD: u32 = 0x0100;
/// A plain text menu entry.
#[cfg(windows)]
const MF_STRING: u32 = 0x0000;

/// Redraw the class window on a horizontal resize.
#[cfg(windows)]
const CS_HREDRAW: u32 = 0x0002;
/// Redraw the class window on a vertical resize.
#[cfg(windows)]
const CS_VREDRAW: u32 = 0x0001;

/// The shell's standard application icon.
#[cfg(windows)]
const IDI_APPLICATION: usize = 32512;

/// The window's user data slot.
#[cfg(windows)]
const GWLP_USERDATA: i32 = -21;

/// The message the shell posts for tray events.
#[cfg(windows)]
const TRAY_CALLBACK_MESSAGE: u32 = WM_APP + 1;
/// The message that wakes the tray thread's pump for a product command.
#[cfg(windows)]
const TRAY_WAKE_MESSAGE: u32 = WM_APP + 2;

// ---------------------------------------------------------------------------
// Tests: the no-op parity on this platform, the real path on Windows
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tray_reports_whether_the_platform_offers_it() {
        assert_eq!(is_supported(), cfg!(windows));
    }

    #[test]
    fn a_tray_shows_and_removes_on_every_platform() {
        let spec = TraySpec {
            tooltip: "Disc Library".to_string(),
            menu: vec![MenuItemSpec {
                id: 1,
                label: "Start capture".to_string(),
            }],
        };
        let mut tray = Tray::show(&spec).expect("the tray shows on every platform");
        tray.set_tooltip("Disc Library - capturing");
        tray.set_menu(&[
            MenuItemSpec {
                id: 1,
                label: "Stop capture".to_string(),
            },
            MenuItemSpec {
                id: 2,
                label: "Quit".to_string(),
            },
        ]);
        // No event is ever pending on the no-op parity; on Windows the
        // events arrive from the shell and are drained by the product.
        assert!(tray.poll_event().is_none());
        tray.remove();
        // Removing twice is safe.
        tray.remove();
    }

    #[test]
    fn a_tray_that_is_dropped_never_panics() {
        let spec = TraySpec {
            tooltip: String::new(),
            menu: Vec::new(),
        };
        let tray = Tray::show(&spec).expect("an empty tray shows");
        drop(tray);
    }

    #[test]
    fn the_wide_helpers_terminate_and_truncate() {
        assert_eq!(wide("ab"), vec![b'a' as u16, b'b' as u16, 0]);
        let mut buffer = [0u16; 4];
        write_tip(&mut buffer, "abcdef");
        assert_eq!(buffer, [b'a' as u16, b'b' as u16, b'c' as u16, 0]);
        let mut empty = [7u16; 3];
        write_tip(&mut empty, "");
        assert_eq!(empty, [0; 3]);
    }
}