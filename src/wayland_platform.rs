//! A pure-Rust Wayland client window surface for the shared Dazzle renderer.
//!
//! This is the Wayland backend behind the `native` facade in
//! `linux_platform.rs`. It speaks `libwayland-client.so.0` directly through
//! the hand-rolled FFI in `disc_os_ffi::wayland_client` — xdg-shell for the
//! window, `wp_fractional_scale_v1` plus `wp_viewporter` for HiDPI, and
//! xkbcommon for text — so the application runs on a pure Wayland compositor
//! with no XWayland and no external subprocess.
//!
//! Every FFI call and every listener callback lives here. The only `unsafe`
//! in this module is the `extern "C"` callback signatures libwayland forces
//! on a listener and the pointer casts that hand the thread-local state to a
//! callback; there is no hand-written `unsafe { }` block around library calls
//! because the FFI crate isolates those.
#![allow(non_snake_case)]
use super::{Msg, Rect, QUIT};
use disc_os_ffi::platform_linux::H;
use disc_os_ffi::wayland_client as wl;
use std::{
    cell::UnsafeCell,
    collections::VecDeque,
    ffi::c_void,
    ptr::null_mut,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

/// One rasterized cursor image is 16x16 ARGB8888.
const CURSOR_PX: usize = 16;
const CURSOR_BYTES: usize = CURSOR_PX * CURSOR_PX * 4;
/// A transient resize snap hint is released after this long so the user can
/// freely resize afterwards.
const SNAP_RELEASE: Duration = Duration::from_millis(500);
/// Win32 WM_SIZE, the message the redraw loop watches to rebuild the canvas.
const WM_SIZE: u32 = 5;

include!("surface_events.rs");

/// One top-level window: its xdg shell objects, its double-buffered shm
/// surface, and the scale/snap state the resize path needs.
struct Win {
    entered: Vec<wl::P>,
    integer_scale: u32,
    output_scale: u32,
    bounds: (u32, u32),
    hwnd: H,
    configured: bool,
    closed: bool,
    surface: wl::P,
    xdg_surface: wl::P,
    toplevel: wl::P,
    frac_obj: wl::P,
    viewport_obj: wl::P,
    surf_w: u32,
    surf_h: u32,
    buf_w: u32,
    buf_h: u32,
    fd: i32,
    map: wl::P,
    pool: wl::P,
    buffers: [wl::P; 2],
    slot_free: [bool; 2],
    alloc_width: u32,
    alloc_total: usize,
    /// A DVD preview window keeps permanent min==max size hints; a normal
    /// window only has a minimum, which a resize snap temporarily overrides.
    fixed: bool,
    base_min_w: u32,
    base_min_h: u32,
    base_max_w: u32,
    base_max_h: u32,
    snap: bool,
    snap_until: Option<Instant>,
    preferred_scale_120: u32,
}

impl Win {
    fn new(hwnd: H) -> Self {
        Self {
            entered: vec![],
            integer_scale: 0,
            output_scale: 0,
            bounds: (0, 0),
            hwnd,
            configured: false,
            closed: false,
            surface: null_mut(),
            xdg_surface: null_mut(),
            toplevel: null_mut(),
            frac_obj: null_mut(),
            viewport_obj: null_mut(),
            surf_w: 0,
            surf_h: 0,
            buf_w: 0,
            buf_h: 0,
            fd: -1,
            map: null_mut(),
            pool: null_mut(),
            buffers: [null_mut(), null_mut()],
            slot_free: [false, false],
            alloc_width: 0,
            alloc_total: 0,
            fixed: false,
            base_min_w: 0,
            base_min_h: 0,
            base_max_w: 0,
            base_max_h: 0,
            snap: false,
            snap_until: None,
            preferred_scale_120: 0,
        }
    }
}

/// All connection state, owned by the window thread's `CELL`.
pub(crate) struct WState {
    d: wl::P,
    registry: wl::P,
    compositor: wl::P,
    shm: wl::P,
    seat: wl::P,
    keyboard: wl::P,
    pointer: wl::P,
    wm_base: wl::P,
    frac_mgr: wl::P,
    viewporter: wl::P,
    xctx: wl::P,
    xkm: wl::P,
    xst: wl::P,
    // wl_display_dispatch_pending can deliver several modifier changes
    // before the application consumes a single key.
    dispatch_mods: Option<isize>,
    translated: bool,
    shift: bool,
    ctrl: bool,
    alt: bool,
    super_key: bool,
    focused: bool,
    focused_hwnd: H,
    kbd_hwnd: H,
    pointer_serial: u32,
    pointer_entered: bool,
    pointer_surface: wl::P,
    last_x: i32,
    last_y: i32,
    acc: i32,
    cursor_arrow: wl::P,
    cursor_hand: wl::P,
    cursor_buffers: [wl::P; 2],
    cursor_pool: wl::P,
    cursor_fd: i32,
    cursor_map: wl::P,
    cursor_kind: u32,
    cursor_applied: u32,
    session_scale_120: u32,
    shm_format: u32,
    outputs: Vec<Output>,
    logical_manager: wl::P,
    compose: wl::Compose,
    ime: Input,
    shortcuts: Shortcuts,
    screen_w: u32,
    screen_h: u32,
    hidden: bool,
    wins: Vec<Win>,
    next_hwnd: H,
    pub(crate) pending: VecDeque<Msg>,
}

#[derive(Default)]
struct Output {
    name: u32,
    proxy: wl::P,
    logical: wl::P,
    size: (u32, u32),
    position: (i32, i32),
    mode: (u32, u32),
    scale: u32,
    rotated: bool,
}

impl WState {
    fn new() -> Self {
        Self {
            d: null_mut(),
            registry: null_mut(),
            compositor: null_mut(),
            shm: null_mut(),
            seat: null_mut(),
            keyboard: null_mut(),
            pointer: null_mut(),
            wm_base: null_mut(),
            frac_mgr: null_mut(),
            viewporter: null_mut(),
            xctx: null_mut(),
            xkm: null_mut(),
            xst: null_mut(),
            dispatch_mods: None,
            translated: false,
            shift: false,
            ctrl: false,
            alt: false,
            super_key: false,
            focused: false,
            focused_hwnd: 0,
            kbd_hwnd: 0,
            pointer_serial: 0,
            pointer_entered: false,
            pointer_surface: null_mut(),
            last_x: 0,
            last_y: 0,
            acc: 0,
            cursor_arrow: null_mut(),
            cursor_hand: null_mut(),
            cursor_buffers: [null_mut(), null_mut()],
            cursor_pool: null_mut(),
            cursor_fd: -1,
            cursor_map: null_mut(),
            cursor_kind: 0,
            cursor_applied: u32::MAX,
            session_scale_120: 120,
            shm_format: wl::WL_SHM_FORMAT_ARGB8888,
            outputs: vec![],
            logical_manager: null_mut(),
            compose: Default::default(),
            ime: Default::default(),
            shortcuts: Default::default(),
            screen_w: 0,
            screen_h: 0,
            hidden: false,
            wins: Vec::new(),
            next_hwnd: 2,
            pending: VecDeque::new(),
        }
    }
}

thread_local! {
    static CELL: UnsafeCell<WState> = UnsafeCell::new(WState::new());
}

pub(crate) fn state<T>(f: impl FnOnce(&mut WState) -> T) -> T {
    CELL.with(|c| wl::borrow_cell(c, f))
}

/// The address listeners receive as their `data` pointer. It outlives the
/// connection because the thread-local cell does.
fn cell_ptr() -> wl::P {
    CELL.with(|c| c.get() as wl::P)
}

// ---------------------------------------------------------------------------
// Listener callbacks
//
// Each callback re-borrows the thread-local state through `state`. A callback
// only ever runs from `dispatch_pending`, which the pump calls while no outer
// `state` borrow is live, so exactly one `&mut WState` exists at a time.
// ---------------------------------------------------------------------------

// Listener tables. wl_proxy_add_listener stores the table pointer without
// copying it, so a stack-local table dangles the moment its registering
// function returns and the next event dispatch reads garbage from the dead
// frame. Every table below is therefore a `static` whose address outlives
// every registration. The handlers identify the window from the proxy
// argument libwayland passes, never from `data`, so all windows of an
// interface share the one table.
static SHM_LISTENER: wl::WlShmListener = wl::WlShmListener {
    format: Some(on_shm_format),
};

static SEAT_LISTENER: wl::WlSeatListener = wl::WlSeatListener {
    capabilities: Some(on_seat_capabilities),
    name: Some(on_seat_name),
};

static OUTPUT_LISTENER: wl::WlOutputListener = wl::WlOutputListener {
    geometry: Some(on_output_geometry),
    mode: Some(on_output_mode),
    done: Some(on_output_ignore),
    scale: Some(on_output_scale),
    name: Some(on_output_ignore_s),
    description: Some(on_output_ignore_s),
};

static WM_BASE_LISTENER: wl::WlXdgWmBaseListener = wl::WlXdgWmBaseListener {
    ping: Some(on_wm_ping),
};

static KEYBOARD_LISTENER: wl::WlKeyboardListener = wl::WlKeyboardListener {
    keymap: Some(on_keymap),
    enter: Some(on_keyboard_enter),
    leave: Some(on_keyboard_leave),
    key: Some(on_key),
    modifiers: Some(on_modifiers),
    repeat_info: Some(on_keyboard_ignore_ii),
};

static POINTER_LISTENER: wl::WlPointerListener = wl::WlPointerListener {
    enter: Some(on_pointer_enter),
    leave: Some(on_pointer_leave),
    motion: Some(on_pointer_motion),
    button: Some(on_pointer_button),
    axis: Some(on_pointer_axis),
    frame: Some(on_pointer_frame),
    axis_source: Some(on_pointer_ignore_u),
    axis_stop: Some(on_pointer_axis_stop),
    axis_discrete: Some(on_pointer_axis_discrete),
    axis_value120: Some(on_pointer_axis_value120),
    axis_relative_direction: Some(on_pointer_axis_relative),
};

static BUFFER_LISTENER: wl::WlBufferListener = wl::WlBufferListener {
    release: Some(on_buffer_release),
};

static REGISTRY_LISTENER: wl::WlRegistryListener = wl::WlRegistryListener {
    global: Some(on_global),
    global_remove: Some(on_global_remove),
};

static SURFACE_LISTENER: wl::WlSurfaceListener = wl::WlSurfaceListener {
    enter: Some(on_surface_enter),
    leave: Some(on_surface_leave),
    preferred_buffer_scale: Some(on_surface_preferred_buffer_scale),
    preferred_buffer_transform: Some(on_surface_preferred_buffer_transform),
};

static XDG_SURFACE_LISTENER: wl::WlXdgSurfaceListener = wl::WlXdgSurfaceListener {
    configure: Some(on_xdg_configure),
};

static XDG_TOPLEVEL_LISTENER: wl::WlXdgToplevelListener = wl::WlXdgToplevelListener {
    configure: Some(on_xdg_toplevel_configure),
    close: Some(on_xdg_toplevel_close),
    configure_bounds: Some(on_xdg_toplevel_configure_bounds),
    wm_capabilities: Some(on_xdg_toplevel_wm_capabilities),
};

static FRACTIONAL_SCALE_LISTENER: wl::WlFractionalScaleListener = wl::WlFractionalScaleListener {
    preferred_scale: Some(on_fractional_preferred_scale),
};

unsafe extern "C" fn on_global(
    _data: wl::P,
    registry: wl::P,
    name: u32,
    interface: *const std::ffi::c_char,
    version: u32,
) {
    let iface_name = wl::c_to_string(interface);
    let Some(iface) = wl::interface_for_global(&iface_name) else {
        return;
    };
    let v = version.min(wl::interface_version(iface));
    let proxy = wl::bind_global(registry, name, iface, v);
    match iface_name.as_str() {
        "wl_compositor" => state(|s| s.compositor = proxy),
        "wl_shm" => {
            state(|s| s.shm = proxy);
            wl::add_listener(
                proxy,
                &SHM_LISTENER as *const wl::WlShmListener as *const c_void,
                cell_ptr(),
            );
        }
        "wl_seat" => {
            state(|s| s.seat = proxy);
            wl::add_listener(
                proxy,
                &SEAT_LISTENER as *const wl::WlSeatListener as *const c_void,
                cell_ptr(),
            );
        }
        "zxdg_output_manager_v1" => state(|s| s.logical_manager = proxy),
        "zwp_text_input_manager_v3" => state(|s| s.ime.manager = proxy),
        "xx_hotkey_manager_v1" => state(|s| s.shortcuts.init(proxy, name)),
        "wl_output" => {
            state(|s| {
                s.outputs.push(Output {
                    name,
                    proxy,
                    ..Default::default()
                })
            });
            wl::add_listener(
                proxy,
                &OUTPUT_LISTENER as *const wl::WlOutputListener as *const c_void,
                cell_ptr(),
            );
        }
        "xdg_wm_base" => {
            state(|s| s.wm_base = proxy);
            wl::add_listener(
                proxy,
                &WM_BASE_LISTENER as *const wl::WlXdgWmBaseListener as *const c_void,
                cell_ptr(),
            );
        }
        "wp_fractional_scale_manager_v1" => state(|s| s.frac_mgr = proxy),
        "wp_viewporter" => state(|s| s.viewporter = proxy),
        _ => {}
    }
    state(|s| {
        s.ime.bind(s.seat);
        for out in &mut s.outputs {
            out.bind(s.logical_manager);
        }
    });
}

unsafe extern "C" fn on_global_remove(_data: wl::P, _registry: wl::P, name: u32) {
    state(|s| s.remove_global(name));
}

unsafe extern "C" fn on_shm_format(_data: wl::P, _shm: wl::P, format: u32) {
    // ARGB8888 is mandatory and matches the canvas. Its value (zero)
    // must not be treated as an unset sentinel when other formats arrive.
    if format == wl::WL_SHM_FORMAT_ARGB8888 {
        state(|s| s.shm_format = format);
    }
}

unsafe extern "C" fn on_seat_capabilities(_data: wl::P, seat: wl::P, caps: u32) {
    let (pointer, keyboard) = state(|s| {
        (
            caps & wl::WL_SEAT_CAPABILITY_POINTER != 0 && s.pointer.is_null(),
            caps & wl::WL_SEAT_CAPABILITY_KEYBOARD != 0 && s.keyboard.is_null(),
        )
    });
    if keyboard {
        let Some(iface) = wl::core_interface("keyboard") else {
            return;
        };
        let v = wl::proxy_version(seat).max(0) as u32;
        let v = v.min(wl::interface_version(iface));
        let mut args = [wl::WlArgument { n: 0 }];
        let kb = wl::marshal(seat, 1, iface, v, 0, args.as_mut_ptr());
        state(|s| s.keyboard = kb);
        if !kb.is_null() {
            wl::add_listener(
                kb,
                &KEYBOARD_LISTENER as *const wl::WlKeyboardListener as *const c_void,
                cell_ptr(),
            );
        }
    }
    if pointer {
        let Some(iface) = wl::core_interface("pointer") else {
            return;
        };
        let v = wl::proxy_version(seat).max(0) as u32;
        let v = v.min(wl::interface_version(iface));
        let mut args = [wl::WlArgument { n: 0 }];
        let ptr = wl::marshal(seat, 0, iface, v, 0, args.as_mut_ptr());
        state(|s| s.pointer = ptr);
        if !ptr.is_null() {
            wl::add_listener(
                ptr,
                &POINTER_LISTENER as *const wl::WlPointerListener as *const c_void,
                cell_ptr(),
            );
        }
    }
}

unsafe extern "C" fn on_seat_name(_data: wl::P, _seat: wl::P, _name: *const std::ffi::c_char) {}

unsafe extern "C" fn on_output_geometry(
    _data: wl::P,
    _output: wl::P,
    _x: i32,
    _y: i32,
    _width_mm: i32,
    _height_mm: i32,
    _flags: i32,
    _make: *const std::ffi::c_char,
    _model: *const std::ffi::c_char,
    transform: i32,
) {
    state(|s| {
        if let Some(out) = s.outputs.iter_mut().find(|o| o.proxy == _output) {
            out.rotated = matches!(transform, 1 | 3 | 5 | 7);
        }
        s.update_bounds();
    });
}

unsafe extern "C" fn on_output_scale(_data: wl::P, _output: wl::P, scale: i32) {
    if scale > 0 {
        state(|s| {
            if let Some(out) = s.outputs.iter_mut().find(|o| o.proxy == _output) {
                out.scale = scale as u32;
            }
            s.update_bounds();
        });
    }
}

unsafe extern "C" fn on_output_ignore(_data: wl::P, _output: wl::P) {}

unsafe extern "C" fn on_output_mode(
    _data: wl::P,
    _output: wl::P,
    flags: u32,
    w: i32,
    h: i32,
    _refresh: i32,
) {
    if flags & wl::WL_OUTPUT_MODE_CURRENT != 0 && w > 0 && h > 0 {
        state(|s| {
            if let Some(out) = s.outputs.iter_mut().find(|o| o.proxy == _output) {
                out.mode = (w as u32, h as u32);
            }
            s.update_bounds();
        });
    }
}

unsafe extern "C" fn on_output_ignore_s(_data: wl::P, _output: wl::P, _s: *const std::ffi::c_char) {
}

unsafe extern "C" fn on_wm_ping(_data: wl::P, wm: wl::P, serial: u32) {
    // xdg_wm_base.ping (opcode 3) takes one uint; pong answers it.
    let mut args = [wl::WlArgument { u: serial }];
    wl::marshal(wm, 3, null_mut(), 1, 0, args.as_mut_ptr());
}

unsafe extern "C" fn on_keymap(_data: wl::P, _keyboard: wl::P, format: u32, fd: i32, size: u32) {
    if format != wl::XKB_KEYMAP_FORMAT_TEXT_V1 as u32 {
        wl::close_fd(fd);
        return;
    }
    let buf = wl::read_all(fd, size as usize);
    wl::close_fd(fd);
    state(|s| {
        s.shift = false;
        s.ctrl = false;
        s.alt = false;
        s.super_key = false;
        if s.xctx.is_null() {
            s.xctx = wl::safe_xkb_context_new(wl::XKB_CONTEXT_NO_FLAGS);
        }
        if !s.xkm.is_null() {
            wl::safe_xkb_keymap_unref(s.xkm);
            s.xkm = null_mut();
        }
        if !s.xst.is_null() {
            wl::safe_xkb_state_unref(s.xst);
            s.xst = null_mut();
        }
        if !s.xctx.is_null() && !buf.is_empty() && buf.len() == size as usize {
            s.compose = wl::Compose::new(s.xctx);
            let text = buf.strip_suffix(&[0]).unwrap_or(&buf);
            s.xkm = wl::safe_xkb_keymap_new_from_buffer(s.xctx, text);
            if !s.xkm.is_null() {
                s.xst = wl::safe_xkb_state_new(s.xkm);
            }
        }
    });
}

unsafe extern "C" fn on_keyboard_enter(
    _data: wl::P,
    _keyboard: wl::P,
    _serial: u32,
    surface: wl::P,
    _keys: *mut wl::WlArray,
) {
    state(|s| {
        if let Some(w) = s.wins.iter().find(|w| w.surface == surface && !w.closed) {
            s.kbd_hwnd = w.hwnd;
            s.focused = true;
            s.focused_hwnd = w.hwnd;
            s.update_bounds();
        }
    });
}

unsafe extern "C" fn on_keyboard_leave(
    _data: wl::P,
    _keyboard: wl::P,
    _serial: u32,
    surface: wl::P,
) {
    state(|s| {
        if let Some(w) = s.wins.iter().find(|w| w.surface == surface) {
            if s.kbd_hwnd == w.hwnd {
                s.kbd_hwnd = 0;
                s.compose.reset();
                s.shift = false;
                s.ctrl = false;
                s.alt = false;
                s.super_key = false;
                s.focused = false;
                if s.focused_hwnd == w.hwnd {
                    s.focused_hwnd = 0;
                }
            }
        }
    });
}

fn xkb_keycode(evdev: u32) -> Option<u32> {
    evdev.checked_add(8)
}

unsafe extern "C" fn on_key(
    _data: wl::P,
    _keyboard: wl::P,
    _serial: u32,
    _time: u32,
    key: u32,
    state_code: u32,
) {
    let Some(key) = xkb_keycode(key) else { return };
    let pressed = state_code == wl::WL_KEYBOARD_KEY_STATE_PRESSED;
    state(|s| {
        if s.xst.is_null() {
            return;
        }
        let sym = wl::safe_xkb_state_key_get_one_sym(s.xst, key);
        let vk = super::x11::keysym_to_vk(sym);
        let m = Msg {
            hwnd: s.kbd_hwnd,
            id: if pressed { 0x100 } else { 0x101 },
            wp: vk,
            lp: 16
                | (s.alt as isize)
                | ((s.ctrl as isize) << 1)
                | ((s.shift as isize) << 2)
                | ((s.super_key as isize) << 3),
        };
        s.pending.push_back(m);
        // An input method consumes handled keys. Unhandled keys still
        // arrive via wl_keyboard and need local text translation.
        if pressed && !s.ctrl && !s.alt && !s.super_key {
            let text = s.compose.text(s.xst, key, sym);
            for ch in text.chars().filter(|c| !c.is_control() || *c == '\x08') {
                s.pending.push_back(Msg {
                    id: 0x102,
                    wp: ch as usize,
                    ..m
                });
            }
        }
    });
}

unsafe extern "C" fn on_modifiers(
    _data: wl::P,
    _keyboard: wl::P,
    _serial: u32,
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
) {
    state(|s| {
        if !s.xst.is_null() {
            wl::safe_xkb_state_update_mask(s.xst, depressed, latched, locked, group);
        }
        let active = |name: &str| {
            !s.xst.is_null()
                && wl::safe_xkb_state_mod_name_is_active(s.xst, name, wl::XKB_STATE_MODS_EFFECTIVE)
        };
        s.shift = active("Shift");
        s.ctrl = active("Control");
        s.alt = active("Mod1");
        s.super_key = active("Mod4");
    });
}

unsafe extern "C" fn on_keyboard_ignore_ii(_data: wl::P, _keyboard: wl::P, _a: i32, _b: i32) {}

unsafe extern "C" fn on_pointer_enter(
    _data: wl::P,
    _pointer: wl::P,
    serial: u32,
    surface: wl::P,
    fx: i32,
    fy: i32,
) {
    state(|s| {
        s.pointer_entered = true;
        s.pointer_surface = surface;
        s.pointer_serial = serial;
        s.last_x = wl::wl_fixed_to_int(fx);
        s.last_y = wl::wl_fixed_to_int(fy);
        s.cursor_applied = u32::MAX;
        apply_cursor(s);
    });
}

unsafe extern "C" fn on_pointer_leave(_data: wl::P, _pointer: wl::P, _serial: u32, surface: wl::P) {
    state(|s| {
        s.pointer_entered = false;
        if s.pointer_surface == surface {
            s.pointer_surface = null_mut();
        }
    });
}

unsafe extern "C" fn on_pointer_motion(
    _data: wl::P,
    _pointer: wl::P,
    _time: u32,
    fx: i32,
    fy: i32,
) {
    state(|s| {
        s.last_x = wl::wl_fixed_to_int(fx);
        s.last_y = wl::wl_fixed_to_int(fy);
        let (hwnd, lp) = pointer_msg_coords(s);
        s.pending.push_back(Msg {
            hwnd,
            id: 0x200,
            wp: 0,
            lp,
        });
    });
}

unsafe extern "C" fn on_pointer_button(
    _data: wl::P,
    _pointer: wl::P,
    serial: u32,
    _time: u32,
    button: u32,
    state_code: u32,
) {
    if button != wl::WL_POINTER_BUTTON_LEFT {
        return;
    }
    state(|s| {
        s.pointer_serial = serial;
        let (hwnd, lp) = pointer_msg_coords(s);
        let id = if state_code == wl::WL_POINTER_BUTTON_STATE_PRESSED {
            0x201
        } else {
            0x202
        };
        s.pending.push_back(Msg {
            hwnd,
            id,
            wp: 0,
            lp,
        });
    });
}

unsafe extern "C" fn on_pointer_axis(
    _data: wl::P,
    _pointer: wl::P,
    _time: u32,
    axis: u32,
    value: i32,
) {
    if axis != wl::WL_POINTER_AXIS_VERTICAL_SCROLL {
        return;
    }
    state(|s| s.acc = s.acc.wrapping_add(value));
}

unsafe extern "C" fn on_pointer_frame(_data: wl::P, _pointer: wl::P) {
    state(flush_wheel);
}

unsafe extern "C" fn on_pointer_axis_stop(_data: wl::P, _pointer: wl::P, _time: u32, axis: u32) {
    if axis != wl::WL_POINTER_AXIS_VERTICAL_SCROLL {
        return;
    }
    state(flush_wheel);
}

unsafe extern "C" fn on_pointer_axis_discrete(
    _data: wl::P,
    _pointer: wl::P,
    axis: u32,
    value: i32,
) {
    if axis != wl::WL_POINTER_AXIS_VERTICAL_SCROLL {
        return;
    }
    state(|s| s.acc = s.acc.wrapping_add(value));
}

unsafe extern "C" fn on_pointer_axis_value120(
    _data: wl::P,
    _pointer: wl::P,
    axis: u32,
    value: i32,
) {
    if axis != wl::WL_POINTER_AXIS_VERTICAL_SCROLL {
        return;
    }
    state(|s| s.acc = s.acc.wrapping_add(value));
}

unsafe extern "C" fn on_pointer_axis_relative(
    _data: wl::P,
    _pointer: wl::P,
    _axis: u32,
    _dir: i32,
) {
}

unsafe extern "C" fn on_pointer_ignore_u(_data: wl::P, _pointer: wl::P, _source: u32) {}

unsafe extern "C" fn on_buffer_release(_data: wl::P, buffer: wl::P) {
    state(|s| {
        for w in s.wins.iter_mut() {
            for i in 0..2 {
                if w.buffers[i] == buffer {
                    w.slot_free[i] = true;
                }
            }
        }
    });
}

unsafe extern "C" fn on_surface_enter(_: wl::P, surface: wl::P, output: wl::P) {
    membership(surface, output, true)
}

unsafe extern "C" fn on_surface_leave(_: wl::P, surface: wl::P, output: wl::P) {
    membership(surface, output, false)
}

unsafe extern "C" fn on_surface_preferred_buffer_scale(_data: wl::P, surface: wl::P, scale: i32) {
    if scale <= 0 {
        return;
    }
    state(|s| {
        let ctx = scale_ctx(s);
        for w in s.wins.iter_mut() {
            if w.surface == surface {
                w.integer_scale = (scale as u32).saturating_mul(120);
                if w.configured {
                    alloc_buffers(w, ctx);
                }
            }
        }
    });
}

unsafe extern "C" fn on_surface_preferred_buffer_transform(
    _data: wl::P,
    _surface: wl::P,
    _transform: u32,
) {
}

unsafe extern "C" fn on_xdg_configure(_data: wl::P, xdg_surface: wl::P, serial: u32) {
    // xdg_surface.configure must be answered with the serial the compositor
    // sent, or the next configure never arrives. The listener receives the
    // xdg_surface proxy directly, so the ack targets it.
    let mut args = [wl::WlArgument { u: serial }];
    wl::marshal(xdg_surface, 4, null_mut(), 1, 0, args.as_mut_ptr());
    state(|s| {
        if let Some(win) = s.wins.iter_mut().find(|w| w.xdg_surface == xdg_surface) {
            win.configured = true;
        }
    });
}

unsafe extern "C" fn on_xdg_toplevel_configure(
    _data: wl::P,
    toplevel: wl::P,
    w: i32,
    h: i32,
    _states: *mut wl::WlArray,
) {
    state(|s| {
        let ctx = scale_ctx(s);
        let Some(win) = s
            .wins
            .iter_mut()
            .find(|x| x.toplevel == toplevel && !x.closed)
        else {
            return;
        };
        let (bw, bh) = win.screen(&s.outputs);
        let fallback = |size: u32, bound: u32| {
            if !win.configured && bound > 0 {
                size.min(bound) as i32
            } else {
                size as i32
            }
        };
        let w = if w > 0 { w } else { fallback(win.surf_w, bw) };
        let h = if h > 0 { h } else { fallback(win.surf_h, bh) };
        let changed = w > 0 && h > 0 && (w as u32 != win.surf_w || h as u32 != win.surf_h);
        if changed {
            win.surf_w = w as u32;
            win.surf_h = h as u32;
            release_snap(win);
            // The initial configure precedes canvas creation. Only subsequent
            // resizes invalidate an existing canvas.
            if !win.configured {
                return;
            }
            alloc_buffers(win, ctx);
            s.pending.push_back(Msg {
                hwnd: win.hwnd,
                id: WM_SIZE,
                wp: 0,
                lp: 0,
            });
        } else if win.snap {
            release_snap(win);
        }
    });
}

unsafe extern "C" fn on_xdg_toplevel_close(_data: wl::P, toplevel: wl::P) {
    state(|s| {
        if let Some(w) = s.wins.iter_mut().find(|x| x.toplevel == toplevel) {
            w.closed = true;
        }
    });
    QUIT.store(true, Ordering::Relaxed);
}

unsafe extern "C" fn on_xdg_toplevel_configure_bounds(
    _data: wl::P,
    _toplevel: wl::P,
    _w: i32,
    _h: i32,
) {
    state(|s| {
        if let Some(win) = s.wins.iter_mut().find(|w| w.toplevel == _toplevel) {
            win.bounds = (_w.max(0) as u32, _h.max(0) as u32);
        }
    });
}

unsafe extern "C" fn on_xdg_toplevel_wm_capabilities(
    _data: wl::P,
    _toplevel: wl::P,
    _caps: *mut wl::WlArray,
) {
}

unsafe extern "C" fn on_fractional_preferred_scale(_data: wl::P, frac_obj: wl::P, scale: u32) {
    if scale == 0 {
        return;
    }
    state(|s| {
        let ctx = scale_ctx(s);
        for w in s.wins.iter_mut() {
            if w.frac_obj == frac_obj {
                w.preferred_scale_120 = scale;
                if w.configured {
                    alloc_buffers(w, ctx);
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The process-wide scale and shm state that buffer allocation reads. Copied
/// out of `WState` up front so a window's own mutable borrow can outlive the
/// copy without borrowing `WState` twice.
#[derive(Clone, Copy)]
struct ScaleCtx {
    display: wl::P,
    session_scale_120: u32,
    viewporter: wl::P,
    shm: wl::P,
    shm_format: u32,
}

fn scale_ctx(s: &WState) -> ScaleCtx {
    ScaleCtx {
        display: s.d,
        session_scale_120: s.session_scale_120,
        viewporter: s.viewporter,
        shm: s.shm,
        shm_format: s.shm_format,
    }
}

fn set_viewport(w: &Win, bw: i32, bh: i32, sw: i32, sh: i32) {
    if w.viewport_obj.is_null() {
        return;
    }
    // wp_viewport.set_source (opcode 1) takes four wl_fixed values.
    let mut src = [
        wl::WlArgument { f: 0 },
        wl::WlArgument { f: 0 },
        wl::WlArgument {
            f: wl::int_to_wl_fixed(bw),
        },
        wl::WlArgument {
            f: wl::int_to_wl_fixed(bh),
        },
    ];
    wl::marshal(w.viewport_obj, 1, null_mut(), 1, 0, src.as_mut_ptr());
    // wp_viewport.set_destination (opcode 2) takes two int32 values.
    let mut dst = [wl::WlArgument { i: sw }, wl::WlArgument { i: sh }];
    wl::marshal(w.viewport_obj, 2, null_mut(), 1, 0, dst.as_mut_ptr());
}

/// Compute the buffer size for a window's current scale and apply the scale
/// mechanism: integer scales go through wl_surface.set_buffer_scale, fractional
/// scales through a wp_viewport that maps the oversized buffer onto the
/// surface. Leaves `buf_w`/`buf_h` set to the chosen buffer size.
///
/// The scale in 120ths that applies: the window's own fractional-scale report
/// first, then its preferred integer scale, then the output scale, then the session
/// DPI seed, then 1x.
fn apply_scale(w: &mut Win, ctx: ScaleCtx) {
    if w.surf_w == 0 || w.surf_h == 0 {
        return;
    }
    let s120 = [
        w.preferred_scale_120,
        w.integer_scale,
        w.output_scale,
        ctx.session_scale_120,
        120,
    ]
    .into_iter()
    .find(|v| *v > 0)
    .unwrap_or(120)
    .max(1);
    let f = s120 as f32 / 120.0;
    let bw = ((w.surf_w as f32) * f).round().max(1.0) as u32;
    let bh = ((w.surf_h as f32) * f).round().max(1.0) as u32;
    if wl::proxy_version(w.surface) < 3 {
        w.buf_w = w.surf_w;
        w.buf_h = w.surf_h;
        return;
    }
    if s120 % 120 == 0 {
        let k = (s120 / 120).max(1) as i32;
        // wl_surface.set_buffer_scale (opcode 8) takes one int32.
        let mut args = [wl::WlArgument { i: k }];
        wl::marshal(w.surface, 8, null_mut(), 1, 0, args.as_mut_ptr());
        if !w.viewport_obj.is_null() {
            set_viewport(
                w,
                w.surf_w as i32,
                w.surf_h as i32,
                w.surf_w as i32,
                w.surf_h as i32,
            );
        }
    } else {
        // Fractional: keep the buffer scale at 1x and let the viewport do it.
        let mut args = [wl::WlArgument { i: 1 }];
        wl::marshal(w.surface, 8, null_mut(), 1, 0, args.as_mut_ptr());
        if w.viewport_obj.is_null() && !ctx.viewporter.is_null() {
            let iface = wl::viewport_interface();
            let mut gargs = [wl::WlArgument { n: 0 }, wl::WlArgument { o: w.surface }];
            let vp = wl::marshal(ctx.viewporter, 1, iface, 1, 0, gargs.as_mut_ptr());
            w.viewport_obj = vp;
        }
        if !w.viewport_obj.is_null() {
            set_viewport(w, bw as i32, bh as i32, w.surf_w as i32, w.surf_h as i32);
        }
    }
    w.buf_w = bw;
    w.buf_h = bh;
}

/// (Re)allocate the double-buffered shm surface for a window at its current
/// scale. Reuses the existing buffers when the size is unchanged.
fn alloc_buffers(w: &mut Win, ctx: ScaleCtx) {
    if w.surf_w == 0 || w.surf_h == 0 || ctx.shm.is_null() {
        return;
    }
    apply_scale(w, ctx);
    let bw = w.buf_w as usize;
    let bh = w.buf_h as usize;
    if bw == 0 || bh == 0 {
        return;
    }
    let total = bw
        .checked_mul(bh)
        .and_then(|n| n.checked_mul(8))
        .filter(|&n| i32::try_from(n).is_ok());
    if w.fd >= 0 && total == Some(w.alloc_total) && w.alloc_width == w.buf_w {
        return;
    }
    release_buffers(ctx.display, w);
    // wl_shm.create_pool encodes its size as a signed 32-bit integer.
    let Some(total) = total else { return };
    let stride = bw * 4;
    let slot = total / 2;
    let fd = wl::memfd("disc-canvas");
    if fd < 0 {
        return;
    }
    if wl::set_fd_size(fd, total as i64) != 0 {
        wl::close_fd(fd);
        return;
    }
    let map = wl::map_fd(fd, total);
    if map.is_null() {
        wl::close_fd(fd);
        return;
    }
    let pool_iface = wl::core_interface("shm_pool").unwrap();
    let mut pargs = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { h: fd },
        wl::WlArgument { i: total as i32 },
    ];
    let pool = wl::marshal(ctx.shm, 0, pool_iface, 1, 0, pargs.as_mut_ptr());
    if pool.is_null() {
        wl::unmap_fd(map, total);
        wl::close_fd(fd);
        return;
    }
    let buf_iface = wl::core_interface("buffer").unwrap();
    let fmt = ctx.shm_format;
    let mut b0 = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: bw as i32 },
        wl::WlArgument { i: bh as i32 },
        wl::WlArgument { i: stride as i32 },
        wl::WlArgument { u: fmt },
    ];
    let buf0 = wl::marshal(pool, 0, buf_iface, 1, 0, b0.as_mut_ptr());
    let mut b1 = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { i: slot as i32 },
        wl::WlArgument { i: bw as i32 },
        wl::WlArgument { i: bh as i32 },
        wl::WlArgument { i: stride as i32 },
        wl::WlArgument { u: fmt },
    ];
    let buf1 = wl::marshal(pool, 0, buf_iface, 1, 0, b1.as_mut_ptr());
    if buf0.is_null() || buf1.is_null() {
        wl::destroy_objects(ctx.display, &[(buf0, 0), (buf1, 0), (pool, 1)]);
        wl::unmap_fd(map, total);
        wl::close_fd(fd);
        return;
    }
    wl::add_listener(
        buf0,
        &BUFFER_LISTENER as *const wl::WlBufferListener as *const c_void,
        cell_ptr(),
    );
    wl::add_listener(
        buf1,
        &BUFFER_LISTENER as *const wl::WlBufferListener as *const c_void,
        cell_ptr(),
    );
    w.fd = fd;
    w.map = map;
    w.alloc_total = total;
    w.pool = pool;
    w.buffers = [buf0, buf1];
    w.slot_free = [true, true];
    w.alloc_width = w.buf_w;
}

fn release_buffers(display: wl::P, w: &mut Win) {
    if !w.pool.is_null() {
        // wl_shm_pool.destroy is opcode 1, wl_buffer.destroy is opcode 0.
        wl::destroy_objects(
            display,
            &[(w.buffers[0], 0), (w.buffers[1], 0), (w.pool, 1)],
        );
    }
    if !w.map.is_null() {
        wl::unmap_fd(w.map, w.alloc_total);
    }
    if w.fd >= 0 {
        wl::close_fd(w.fd);
    }
    w.buffers = [null_mut(); 2];
    w.pool = null_mut();
    w.map = null_mut();
    w.fd = -1;
    w.alloc_total = 0;
}

fn destroy_win_assets(s: &mut WState, w: &mut Win) {
    wl::destroy_objects(
        s.d,
        &[
            (w.viewport_obj, 0),
            (w.frac_obj, 0),
            (w.toplevel, 0),
            (w.xdg_surface, 0),
            (w.surface, 0),
        ],
    );
    release_buffers(s.d, w);
}

/// Pack a buffer-pixel coordinate pair the way the X11 backend packs root
/// coordinates: x in the low 16 bits, y in the high 16 bits.
fn pack_lp(x: i32, y: i32) -> isize {
    (((y as u16) as u32) << 16 | (x as u16) as u32) as u32 as isize
}

/// Resolve the window the pointer is over and convert its surface-local
/// coordinates to buffer pixels, returning `(hwnd, packed lp)`.
fn pointer_msg_coords(s: &WState) -> (H, isize) {
    if let Some(w) = s
        .wins
        .iter()
        .find(|w| w.surface == s.pointer_surface && !w.closed)
    {
        let bw = w.buf_w.max(1) as i64;
        let bh = w.buf_h.max(1) as i64;
        let sw = w.surf_w.max(1) as i64;
        let sh = w.surf_h.max(1) as i64;
        let bx = ((s.last_x as i64) * bw / sw) as i32;
        let by = ((s.last_y as i64) * bh / sh) as i32;
        return (w.hwnd, pack_lp(bx, by));
    }
    (s.focused_hwnd, pack_lp(s.last_x, s.last_y))
}

/// Emit one wheel message for the accumulated axis motion. The consumer only
/// reads the sign, so a positive accumulation (scroll down) becomes -120 and a
/// negative one (scroll up) becomes +120, matching X11 Button5/Button4.
fn flush_wheel(s: &mut WState) {
    let acc = std::mem::take(&mut s.acc);
    if acc == 0 {
        return;
    }
    let delta: i16 = if acc > 0 { -120 } else { 120 };
    let (hwnd, lp) = pointer_msg_coords(s);
    s.pending.push_back(Msg {
        hwnd,
        id: 0x020A,
        wp: ((delta as u16) as usize) << 16,
        lp,
    });
}

fn release_snap(w: &mut Win) {
    if !w.snap {
        return;
    }
    w.snap = false;
    w.snap_until = None;
    if w.toplevel.is_null() {
        return;
    }
    // Restore the permanent hints: a fixed-size preview keeps min==max, a
    // normal window keeps only its minimum.
    if w.fixed {
        let mut args = [
            wl::WlArgument {
                i: w.base_min_w as i32,
            },
            wl::WlArgument {
                i: w.base_min_h as i32,
            },
        ];
        wl::marshal(w.toplevel, 8, null_mut(), 1, 0, args.as_mut_ptr());
        let mut args = [
            wl::WlArgument {
                i: w.base_max_w as i32,
            },
            wl::WlArgument {
                i: w.base_max_h as i32,
            },
        ];
        wl::marshal(w.toplevel, 7, null_mut(), 1, 0, args.as_mut_ptr());
    } else {
        let mut args = [
            wl::WlArgument {
                i: w.base_min_w as i32,
            },
            wl::WlArgument {
                i: w.base_min_h as i32,
            },
        ];
        wl::marshal(w.toplevel, 8, null_mut(), 1, 0, args.as_mut_ptr());
    }
}

fn release_snap_timeouts(s: &mut WState) {
    let now = Instant::now();
    for w in s.wins.iter_mut() {
        if w.snap {
            if let Some(until) = w.snap_until {
                if now >= until {
                    release_snap(w);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cursor rasterization
// ---------------------------------------------------------------------------

fn fill_rect(
    mask: &mut [bool; 256],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) {
    for row in y0.min(h)..y1.min(h) {
        for col in x0.min(w)..x1.min(w) {
            mask[row * w + col] = true;
        }
    }
}

/// Even-odd scanline fill of a simple polygon into a 16x16 coverage mask.
fn fill_polygon(mask: &mut [bool; 256], w: usize, h: usize, pts: &[(f32, f32)]) {
    let n = pts.len();
    let mut xs: Vec<f32> = Vec::with_capacity(n);
    for row in 0..h {
        let y = row as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                let t = (y - y0) / (y1 - y0);
                xs.push(x0 + t * (x1 - x0));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut chunks = xs.chunks_exact(2);
        while let Some(pair) = chunks.next() {
            let xa = pair[0].ceil().max(0.0) as usize;
            let xb = (pair[1].ceil() as usize).min(w);
            for col in xa..xb {
                mask[row * w + col] = true;
            }
        }
    }
}

/// Turn a coverage mask into ARGB8888 pixels: white interior, black one-pixel
/// outline, transparent outside.
fn mask_to_pixels(buf: &mut [u8], mask: &[bool; 256]) {
    const W: usize = CURSOR_PX;
    const H: usize = CURSOR_PX;
    for row in 0..H {
        for col in 0..W {
            let i = row * W + col;
            let px = if mask[i] {
                let up = row > 0 && mask[i - W];
                let down = row + 1 < H && mask[i + W];
                let left = col > 0 && mask[i - 1];
                let right = col + 1 < W && mask[i + 1];
                if up && down && left && right {
                    0xFFFF_FFFFu32
                } else {
                    0xFF00_0000u32
                }
            } else {
                0u32
            };
            let o = i * 4;
            buf[o] = px as u8;
            buf[o + 1] = (px >> 8) as u8;
            buf[o + 2] = (px >> 16) as u8;
            buf[o + 3] = (px >> 24) as u8;
        }
    }
}

fn rasterize_arrow(buf: &mut [u8]) {
    let mut mask = [false; 256];
    fill_polygon(
        &mut mask,
        CURSOR_PX,
        CURSOR_PX,
        &[
            (0.0, 0.0),
            (0.0, 13.5),
            (4.0, 10.0),
            (6.0, 15.0),
            (8.5, 14.0),
            (6.5, 9.0),
            (11.5, 9.0),
        ],
    );
    mask_to_pixels(buf, &mask);
}

fn rasterize_hand(buf: &mut [u8]) {
    let mut mask = [false; 256];
    // Extended index finger plus a fist, the classic pointing-hand silhouette.
    fill_rect(&mut mask, CURSOR_PX, CURSOR_PX, 5, 0, 9, 9);
    fill_rect(&mut mask, CURSOR_PX, CURSOR_PX, 3, 8, 13, 15);
    fill_rect(&mut mask, CURSOR_PX, CURSOR_PX, 2, 9, 4, 12);
    mask_to_pixels(buf, &mask);
}

/// Build the two cursor surfaces (arrow and hand) once, lazily, from a
/// dedicated shm pool. Idempotent.
fn ensure_cursor_assets(s: &mut WState) {
    if !s.cursor_arrow.is_null() || s.compositor.is_null() || s.shm.is_null() {
        return;
    }
    let slot = CURSOR_BYTES;
    let total = slot * 2;
    let fd = wl::memfd("disc-cursor");
    if fd < 0 {
        return;
    }
    if wl::set_fd_size(fd, total as i64) != 0 {
        wl::close_fd(fd);
        return;
    }
    let map = wl::map_fd(fd, total);
    if map.is_null() {
        wl::close_fd(fd);
        return;
    }
    // The two slices cover the arrow and hand slots of the live mapping
    // without overlapping.
    rasterize_arrow(wl::mapping_slice(map, 0, slot));
    rasterize_hand(wl::mapping_slice(map, slot, slot));
    let pool_iface = wl::core_interface("shm_pool").unwrap();
    let mut pargs = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { h: fd },
        wl::WlArgument { i: total as i32 },
    ];
    let pool = wl::marshal(s.shm, 0, pool_iface, 1, 0, pargs.as_mut_ptr());
    if pool.is_null() {
        wl::unmap_fd(map, total);
        wl::close_fd(fd);
        return;
    }
    let buf_iface = wl::core_interface("buffer").unwrap();
    let surf_iface = wl::core_interface("surface").unwrap();
    let surf_ver = wl::proxy_version(s.compositor) as u32;
    let mut ba = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { i: 0 },
        wl::WlArgument {
            i: CURSOR_PX as i32,
        },
        wl::WlArgument {
            i: CURSOR_PX as i32,
        },
        wl::WlArgument {
            i: (CURSOR_PX * 4) as i32,
        },
        wl::WlArgument {
            u: wl::WL_SHM_FORMAT_ARGB8888,
        },
    ];
    let arrow_buf = wl::marshal(pool, 0, buf_iface, 1, 0, ba.as_mut_ptr());
    let mut bb = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { i: slot as i32 },
        wl::WlArgument {
            i: CURSOR_PX as i32,
        },
        wl::WlArgument {
            i: CURSOR_PX as i32,
        },
        wl::WlArgument {
            i: (CURSOR_PX * 4) as i32,
        },
        wl::WlArgument {
            u: wl::WL_SHM_FORMAT_ARGB8888,
        },
    ];
    let hand_buf = wl::marshal(pool, 0, buf_iface, 1, 0, bb.as_mut_ptr());
    let mut sa = [wl::WlArgument { n: 0 }];
    let arrow_surf = wl::marshal(s.compositor, 0, surf_iface, surf_ver, 0, sa.as_mut_ptr());
    let mut sb = [wl::WlArgument { n: 0 }];
    let hand_surf = wl::marshal(s.compositor, 0, surf_iface, surf_ver, 0, sb.as_mut_ptr());
    if arrow_surf.is_null() || hand_surf.is_null() || arrow_buf.is_null() || hand_buf.is_null() {
        wl::destroy_objects(
            s.d,
            &[
                (arrow_surf, 0),
                (hand_surf, 0),
                (arrow_buf, 0),
                (hand_buf, 0),
                (pool, 1),
            ],
        );
        wl::unmap_fd(map, total);
        wl::close_fd(fd);
        return;
    }
    let mut at = [
        wl::WlArgument { o: arrow_buf },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
    ];
    wl::marshal(arrow_surf, 1, null_mut(), 1, 0, at.as_mut_ptr());
    wl::marshal(arrow_surf, 6, null_mut(), 1, 0, null_mut());
    let mut bt = [
        wl::WlArgument { o: hand_buf },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
    ];
    wl::marshal(hand_surf, 1, null_mut(), 1, 0, bt.as_mut_ptr());
    wl::marshal(hand_surf, 6, null_mut(), 1, 0, null_mut());
    s.cursor_arrow = arrow_surf;
    s.cursor_hand = hand_surf;
    s.cursor_buffers = [arrow_buf, hand_buf];
    s.cursor_pool = pool;
    s.cursor_fd = fd;
    s.cursor_map = map;
}

/// Point the seat's pointer at the currently selected cursor, re-applying it
/// whenever the kind changed or a fresh enter serial arrived.
fn apply_cursor(s: &mut WState) {
    if s.pointer.is_null() {
        return;
    }
    ensure_cursor_assets(s);
    if s.cursor_applied == s.cursor_kind {
        return;
    }
    let (surf, hx, hy) = if s.cursor_kind == 1 {
        (s.cursor_hand, 7, 0)
    } else {
        (s.cursor_arrow, 0, 0)
    };
    if surf.is_null() {
        return;
    }
    // wl_pointer.set_cursor (opcode 0) takes serial, surface, hot_x, hot_y.
    let mut args = [
        wl::WlArgument {
            u: s.pointer_serial,
        },
        wl::WlArgument { o: surf },
        wl::WlArgument { i: hx },
        wl::WlArgument { i: hy },
    ];
    wl::marshal(s.pointer, 0, null_mut(), 1, 0, args.as_mut_ptr());
    s.cursor_applied = s.cursor_kind;
}

/// Connect to the compositor and bind every global this backend uses, then
/// synchronize both the globals and events from their bindings.
fn ensure_connected() -> Result<(), String> {
    let have = state(|s| !s.d.is_null());
    if have {
        return Ok(());
    }
    let d = wl::connect(None);
    if d.is_null() {
        return Err("No Wayland compositor is reachable.".into());
    }
    let registry = wl::display_get_registry(d);
    state(|s| {
        s.d = d;
        s.registry = registry;
    });
    wl::add_listener(
        registry,
        &REGISTRY_LISTENER as *const wl::WlRegistryListener as *const c_void,
        cell_ptr(),
    );
    // Output bindings are sent by the registry callbacks during the first sync.
    if wl::roundtrip(d) < 0 || wl::roundtrip(d) < 0 {
        state(|s| *s = WState::new());
        wl::disconnect(d);
        return Err("Wayland registry synchronization failed.".into());
    }
    let ok = state(|s| !s.compositor.is_null() && !s.shm.is_null() && !s.wm_base.is_null());
    if !ok {
        state(|s| *s = WState::new());
        wl::disconnect(d);
        return Err("The Wayland compositor lacks wl_compositor, wl_shm, or xdg_wm_base.".into());
    }
    Ok(())
}

/// Drain every readable event without blocking. `flush` pushes queued
/// requests, `prepare_read` claims the fd, a zero-timeout poll decides whether
/// to read, and `dispatch_pending` runs the listeners while no state borrow is
/// held.
fn pump() {
    loop {
        let d = state(|s| s.d);
        if d.is_null() {
            return;
        }
        wl::flush(d);
        // A zero return claims the read side. Pair it with read or cancel
        // before any later roundtrip, even when no events are ready.
        if wl::prepare_read(d) != 0 {
            wl::dispatch_pending(d);
            return;
        }
        let fd = wl::display_fd(d);
        let readable = if fd >= 0 { wl::poll_fd(fd, 0) } else { 0 };
        if readable > 0 {
            if wl::read_events(d) < 0 || wl::dispatch_pending(d) < 0 {
                return;
            }
        } else {
            wl::cancel_read(d);
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Public backend API (mirrors the x11 backend one-for-one)
// ---------------------------------------------------------------------------

pub(crate) fn create(
    title: &str,
    hidden: bool,
    menu: bool,
    desired: Option<(u32, u32, u32)>,
) -> Result<(H, f32), String> {
    QUIT.store(false, Ordering::Relaxed);
    if let Err(e) = ensure_connected() {
        if hidden {
            return Ok((1, 1.0));
        }
        return Err(e);
    }
    // The compositor's reported scale folds into its desktop DPI, so one
    // query seeds both the buffer-scale baseline and the layout geometry.
    let dpi_x1000 = wl::desktop_dpi_x1000().filter(|&v| v > 0);
    if let Some(d) = dpi_x1000 {
        let seeded = ((d as u64) * 120 / 96_000).max(1) as u32;
        state(|s| s.session_scale_120 = seeded);
    }
    let (sw, sh) = {
        let (w, h) = state(|s| (s.screen_w, s.screen_h));
        if w == 0 || h == 0 {
            // No output has announced geometry. Defer fitting to configure.
            (i32::MAX, i32::MAX)
        } else {
            (w as i32, h as i32)
        }
    };
    let env_scale = std::env::var("GDK_SCALE")
        .ok()
        .or_else(|| std::env::var("QT_SCALE_FACTOR").ok())
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.5 && *v <= 3.0)
        .unwrap_or_else(|| {
            if sw != i32::MAX && sw >= 2560 && sh >= 1440 {
                1.25
            } else {
                1.0
            }
        });
    let (w, h, scale) = if menu {
        let dpi = dpi_x1000
            .map(|v| v as f32 / 1000.0)
            .unwrap_or(crate::layout_scaling::DPI_BASELINE);
        let display_scale = crate::layout_scaling::DisplayScale::from_dpi(dpi).factor();
        let (mw, mh) = (760.0_f32, 612.0_f32);
        let fit_scale = ((sw - 30).max(1) as f32 / mw).min((sh - 82).max(1) as f32 / mh);
        let s = display_scale.min(fit_scale).min(env_scale).clamp(0.4, 1.5);
        (
            (mw * s).round().max(1.0) as i32,
            (mh * s).round().max(1.0) as i32,
            s,
        )
    } else {
        let (target_w, target_h, margin) = desired.unwrap_or_else(|| {
            let dpi = dpi_x1000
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
        // session itself renders at. An explicit saved target is used as given.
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
    let hwnd = state(|s| {
        // The constructor's interface argument names the new object, not the
        // receiver: the surface proxy later indexes wl_surface's request
        // table by opcode unbounded, so wl_compositor here would overrun it.
        let surf_iface = wl::core_interface("surface").unwrap();
        let surf_ver = wl::proxy_version(s.compositor) as u32;
        let mut sargs = [wl::WlArgument { n: 0 }];
        let surface = wl::marshal(s.compositor, 0, surf_iface, surf_ver, 0, sargs.as_mut_ptr());
        wl::add_listener(
            surface,
            &SURFACE_LISTENER as *const wl::WlSurfaceListener as *const c_void,
            cell_ptr(),
        );
        let wm_ver = wl::proxy_version(s.wm_base) as u32;
        let mut gargs = [wl::WlArgument { n: 0 }, wl::WlArgument { o: surface }];
        let xdg_surface = wl::marshal(
            s.wm_base,
            2,
            wl::xdg_surface_interface(),
            wm_ver,
            0,
            gargs.as_mut_ptr(),
        );
        wl::add_listener(
            xdg_surface,
            &XDG_SURFACE_LISTENER as *const wl::WlXdgSurfaceListener as *const c_void,
            cell_ptr(),
        );
        let tl_ver = wm_ver;
        let mut targs = [wl::WlArgument { n: 0 }];
        let toplevel = wl::marshal(
            xdg_surface,
            1,
            wl::xdg_toplevel_interface(),
            tl_ver,
            0,
            targs.as_mut_ptr(),
        );
        wl::add_listener(
            toplevel,
            &XDG_TOPLEVEL_LISTENER as *const wl::WlXdgToplevelListener as *const c_void,
            cell_ptr(),
        );
        let title_cs = std::ffi::CString::new(title)
            .unwrap_or_else(|_| std::ffi::CString::new("Disc Library").unwrap());
        let mut ttitle = [wl::WlArgument {
            s: title_cs.as_ptr(),
        }];
        wl::marshal(toplevel, 2, null_mut(), 1, 0, ttitle.as_mut_ptr());
        let app_cs = std::ffi::CString::new("disc-library").unwrap();
        let mut tappid = [wl::WlArgument { s: app_cs.as_ptr() }];
        wl::marshal(toplevel, 3, null_mut(), 1, 0, tappid.as_mut_ptr());
        // xdg_toplevel.set_min_size (opcode 8) / set_max_size (opcode 7).
        let (min_w, min_h, max_w, max_h) = if menu {
            (w as i32, h as i32, w as i32, h as i32)
        } else {
            (960.min(w) as i32, 600.min(h) as i32, 0, 0)
        };
        let mut minargs = [wl::WlArgument { i: min_w }, wl::WlArgument { i: min_h }];
        wl::marshal(toplevel, 8, null_mut(), 1, 0, minargs.as_mut_ptr());
        if max_w > 0 {
            let mut maxargs = [wl::WlArgument { i: max_w }, wl::WlArgument { i: max_h }];
            wl::marshal(toplevel, 7, null_mut(), 1, 0, maxargs.as_mut_ptr());
        }
        let hwnd = s.next_hwnd;
        s.next_hwnd += 1;
        let mut win = Win::new(hwnd);
        win.surface = surface;
        win.xdg_surface = xdg_surface;
        win.toplevel = toplevel;
        win.fixed = menu;
        win.base_min_w = min_w as u32;
        win.base_min_h = min_h as u32;
        win.base_max_w = max_w as u32;
        win.base_max_h = max_h as u32;
        // Seed the surface size with the computed target so the canvas has a
        // valid client rect before the compositor's first configure lands;
        // the configure handler corrects it when the real size arrives.
        win.surf_w = w.max(1) as u32;
        win.surf_h = h.max(1) as u32;
        // A fractional-scale object per window when the compositor offers one.
        if !s.frac_mgr.is_null() {
            let fs_iface = wl::fractional_scale_interface();
            let fs_ver = wl::interface_version(fs_iface);
            let mut fargs = [wl::WlArgument { n: 0 }, wl::WlArgument { o: surface }];
            let frac = wl::marshal(s.frac_mgr, 1, fs_iface, fs_ver, 0, fargs.as_mut_ptr());
            if !frac.is_null() {
                wl::add_listener(
                    frac,
                    &FRACTIONAL_SCALE_LISTENER as *const wl::WlFractionalScaleListener
                        as *const c_void,
                    cell_ptr(),
                );
                win.frac_obj = frac;
            }
        }
        s.wins.push(win);
        // xdg-shell requires an empty commit before the initial configure.
        wl::marshal(surface, 6, null_mut(), 1, 0, null_mut());
        hwnd
    });
    let d = state(|s| s.d);
    let result = (|| {
        if wl::roundtrip(d) < 0 {
            return Err("Wayland initial roundtrip failed.");
        }
        // A sync callback can precede a compositor's deferred configure.
        loop {
            match state(|s| {
                s.wins
                    .iter()
                    .find(|w| w.hwnd == hwnd && !w.closed)
                    .map(|w| w.configured)
            }) {
                Some(true) => break,
                Some(false) if wl::dispatch(d) >= 0 => continue,
                _ => return Err("Wayland window closed before configure."),
            }
        }
        state(|s| {
            let ctx = scale_ctx(s);
            let win = s.wins.iter_mut().find(|w| w.hwnd == hwnd).unwrap();
            alloc_buffers(win, ctx);
            if win.buffers[0].is_null() {
                return Err("Wayland buffer allocation failed.");
            }
            if !hidden {
                present(win, 0);
            }
            Ok(())
        })?;
        if wl::roundtrip(d) < 0 {
            return Err("Wayland initial presentation failed.");
        }
        Ok(())
    })();
    if let Err(error) = result {
        destroy_window(hwnd);
        return Err(error.into());
    }
    state(|s| {
        s.focused = true;
        s.focused_hwnd = hwnd;
        s.hidden = hidden;
    });
    Ok((hwnd, scale))
}

pub(crate) fn destroy_window(hwnd: H) {
    state(|s| {
        if let Some(pos) = s.wins.iter().position(|w| w.hwnd == hwnd) {
            if s.shortcuts.keys.iter().any(|b| b.message.hwnd == hwnd) {
                s.shortcuts.clear();
            }
            let ime_sync = s.ime.state.destroy_window(hwnd);
            apply_ime_sync(s, ime_sync);
            s.pending.retain(|msg| msg.hwnd != hwnd);
            let mut w = s.wins.remove(pos);
            destroy_win_assets(s, &mut w);
            if s.focused_hwnd == hwnd {
                s.focused = false;
                s.focused_hwnd = 0;
            }
            if s.kbd_hwnd == hwnd {
                s.kbd_hwnd = 0;
            }
        }
    });
}

pub(crate) fn PeekMessageW(m: &mut Msg, _: H, _: u32, _: u32, _: u32) -> i32 {
    let first = state(|s| {
        if let Some(msg) = s.pending.pop_front() {
            s.dispatch_mods =
                (matches!(msg.id, 0x100..=0x102) && msg.lp & 16 != 0).then_some(msg.lp);
            s.translated = false;
            *m = msg;
            true
        } else {
            false
        }
    });
    if first {
        return 1;
    }
    super::pump_gtk();
    pump();
    state(release_snap_timeouts);
    state(|s| {
        if let Some(msg) = s.pending.pop_front() {
            s.dispatch_mods =
                (matches!(msg.id, 0x100..=0x102) && msg.lp & 16 != 0).then_some(msg.lp);
            s.translated = false;
            *m = msg;
            1
        } else {
            0
        }
    })
}

pub(crate) fn TranslateMessage(_m: &Msg) {
    state(|s| s.translated = true);
}
pub(crate) fn DispatchMessageW(m: &Msg) {
    state(|s| {
        s.dispatch_mods = None;
        // A control that handled the key skipped TranslateMessage.
        if m.id == 0x100 && !s.translated {
            while s
                .pending
                .front()
                .is_some_and(|next| next.id == 0x102 && next.hwnd == m.hwnd)
            {
                s.pending.pop_front();
            }
        }
    })
}

pub(crate) fn GetClientRect(w: H, r: &mut Rect) {
    state(|s| {
        if let Some(win) = s.wins.iter().find(|x| x.hwnd == w) {
            r.r = win.buf_w as i32;
            r.b = win.buf_h as i32;
        }
    })
}

pub(crate) fn GetKeyState(k: i32) -> i16 {
    state(|s| {
        if let Some(mods) = s.dispatch_mods {
            let bit = match k {
                16 => 4,
                17 => 2,
                18 => 1,
                91 | 92 => 8,
                _ => 0,
            };
            return if mods & bit != 0 { -1 } else { 0 };
        }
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

pub(crate) fn resize_window(win: H, target_w: u32, target_h: u32, margin: u32) {
    state(|s| {
        if s.d.is_null() || s.hidden {
            return;
        }
        let Some(w) = s.wins.iter_mut().find(|x| x.hwnd == win && !x.closed) else {
            return;
        };
        if w.toplevel.is_null() {
            return;
        }
        let (bw, bh) = w.screen(&s.outputs);
        let (fw, fh) = crate::layout_scaling::fit_gui_window(
            target_w.max(1),
            target_h.max(1),
            if bw > 0 {
                bw
            } else {
                target_w.saturating_add(margin.saturating_mul(2))
            },
            if bh > 0 {
                bh
            } else {
                target_h.saturating_add(margin.saturating_mul(2))
            },
            margin,
        );
        let fw = fw.max(1) as i32;
        let fh = fh.max(1) as i32;
        // A transient min==max snap nudges the compositor to the requested
        // size; the hint is released after SNAP_RELEASE so free resizing works.
        let mut minargs = [wl::WlArgument { i: fw }, wl::WlArgument { i: fh }];
        wl::marshal(w.toplevel, 8, null_mut(), 1, 0, minargs.as_mut_ptr());
        let mut maxargs = [wl::WlArgument { i: fw }, wl::WlArgument { i: fh }];
        wl::marshal(w.toplevel, 7, null_mut(), 1, 0, maxargs.as_mut_ptr());
        w.snap = true;
        w.snap_until = Some(Instant::now() + SNAP_RELEASE);
    });
    let d = state(|s| s.d);
    if !d.is_null() {
        wl::flush(d);
    }
}

pub(crate) fn cursor(hand: bool) {
    let d = state(|s| {
        s.cursor_kind = hand as u32;
        apply_cursor(s);
        s.d
    });
    if !d.is_null() {
        wl::flush(d);
    }
}

pub(crate) fn window_is_focused(win: H) -> bool {
    state(|s| {
        if s.d.is_null() || win <= 1 || s.hidden {
            return s.focused;
        }
        s.focused && s.focused_hwnd == win
    })
}

pub(crate) fn focus_window(win: H) {
    if win == 0 {
        return;
    }
    let d = state(|s| {
        if s.d.is_null() || s.hidden {
            return null_mut();
        }
        if let Some(w) = s.wins.iter().find(|x| x.hwnd == win && !x.closed) {
            if !w.surface.is_null() {
                wl::marshal(w.surface, 6, null_mut(), 1, 0, null_mut());
            }
        }
        s.d
    });
    if !d.is_null() {
        wl::flush(d);
    }
}

fn present(win: &mut Win, slot: usize) {
    if !win.configured {
        return;
    }
    win.slot_free[slot] = false;
    // wl_surface.attach (opcode 1) takes buffer, x, y.
    let mut at = [
        wl::WlArgument {
            o: win.buffers[slot],
        },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
    ];
    wl::marshal(win.surface, 1, null_mut(), 1, 0, at.as_mut_ptr());
    // wl_surface.damage_buffer (opcode 9) takes x, y, width, height.
    let mut dmg = [
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
        wl::WlArgument {
            i: win.buf_w as i32,
        },
        wl::WlArgument {
            i: win.buf_h as i32,
        },
    ];
    let damage = if wl::proxy_version(win.surface) >= 4 {
        9
    } else {
        2
    };
    wl::marshal(win.surface, damage, null_mut(), 1, 0, dmg.as_mut_ptr());
    // wl_surface.commit (opcode 6) takes no arguments.
    wl::marshal(win.surface, 6, null_mut(), 1, 0, null_mut());
}

/// Copy packed ARGB8888 canvas pixels into the next free shm slot and present
/// the frame. A frame is dropped when both slots are still in flight.
pub(crate) fn show_pixels(w: H, buf: &[u32], cw: i32, ch: i32) {
    let d = state(|s| {
        if s.d.is_null() || s.hidden {
            return null_mut();
        }
        let Some(win) = s.wins.iter_mut().find(|x| x.hwnd == w && !x.closed) else {
            return null_mut();
        };
        if win.buf_w == 0 || win.buf_h == 0 || win.map.is_null() {
            return null_mut();
        }
        let slot = (0..2).find(|&i| win.slot_free[i]);
        let Some(slot) = slot else {
            return null_mut();
        };
        let slot_off = slot * (win.buf_w as usize) * (win.buf_h as usize) * 4;
        let region = wl::mapping_slice(
            win.map,
            slot_off,
            (win.buf_w as usize) * (win.buf_h as usize) * 4,
        );
        // blit_canvas_to_shm bounds the copy by the smaller of the two
        // rectangles, so a partial canvas never smears stale pixels.
        wl::blit_canvas_to_shm(region, win.buf_w as i32, win.buf_h as i32, buf, cw, ch);
        present(win, slot);
        s.d
    });
    if !d.is_null() {
        wl::flush(d);
    }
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
mod wayland_tests {
    use super::*;

    #[test]
    fn evdev_keys_use_xkb_positions() {
        assert_eq!(xkb_keycode(30), Some(38)); // A
        assert_eq!(xkb_keycode(28), Some(36)); // Return
        assert_eq!(xkb_keycode(42), Some(50)); // Left Shift
        assert_eq!(xkb_keycode(u32::MAX), None);
    }

    #[test]
    fn evdev_a_generates_text_and_matching_key_up() {
        let keymap = br#"xkb_keymap {
            xkb_keycodes { minimum = 8; maximum = 255; <AC01> = 38; };
            xkb_types { type "ONE_LEVEL" { modifiers = None; map[None] = Level1; }; };
            xkb_compatibility {};
            xkb_symbols { key <AC01> { [ a ] }; };
        };"#;
        state(|s| {
            s.xctx = wl::safe_xkb_context_new(0);
            assert!(!s.xctx.is_null());
            s.xkm = wl::safe_xkb_keymap_new_from_buffer(s.xctx, keymap);
            assert!(!s.xkm.is_null());
            s.xst = wl::safe_xkb_state_new(s.xkm);
            assert!(!s.xst.is_null());
        });
        // SAFETY: the callback ignores both pointers and uses the live state above.
        unsafe {
            on_modifiers(null_mut(), null_mut(), 0, 1, 4, 8, 0);
            state(|s| assert!(s.shift && s.ctrl && s.alt && !s.super_key));
            on_modifiers(null_mut(), null_mut(), 0, 0, 0, 0, 0);
            on_key(null_mut(), null_mut(), 0, 0, 30, 1);
            on_key(null_mut(), null_mut(), 0, 0, 30, 0);
        }
        state(|s| {
            wl::safe_xkb_state_unref(s.xst);
            wl::safe_xkb_keymap_unref(s.xkm);
            wl::safe_xkb_context_unref(s.xctx);
            let old = std::mem::replace(s, WState::new());
            assert_eq!(old.pending[1].wp, 'a' as usize);
            assert_eq!(old.pending.len(), 3);
            assert_eq!(old.pending[0].wp, 'A' as usize);
            assert_eq!(old.pending[2].wp, old.pending[0].wp);
            assert_eq!(old.pending[2].id, 0x101);
        });
    }

    #[test]
    fn current_mode_sets_bounds_independently_of_geometry_and_event_order() {
        let p = null_mut();
        // SAFETY: these callbacks only use scalar arguments and thread-local state.
        unsafe {
            state(|s| s.outputs.push(Output::default()));
            on_output_scale(p, p, 2);
            on_output_mode(p, p, 3, 3840, 2160, 60000);
            on_output_geometry(p, p, 0, 0, 600, 340, 0, p.cast(), p.cast(), 0);
            on_output_mode(p, p, 2, 800, 600, 60000);
            assert_eq!(state(|s| (s.screen_w, s.screen_h)), (1920, 1080));
            on_output_geometry(p, p, 0, 0, 0, 0, 0, p.cast(), p.cast(), 1);
            on_output_scale(p, p, 1);
            assert_eq!(state(|s| (s.screen_w, s.screen_h)), (2160, 3840));
        }
    }

    #[test]
    fn no_background_grabs_are_claimed() {
        let strokes = [disc_library::hotkey_macros::KeyStroke::new(&[], "f5")];
        assert_eq!(sync_global_hotkeys(1, &strokes, true), 0);
        assert_eq!(sync_global_hotkeys(1, &strokes, false), 0);
    }

    #[test]
    fn unconfigured_window_cannot_present() {
        let mut win = Win::new(1);
        win.slot_free = [true; 2];
        present(&mut win, 0);
        assert!(win.slot_free[0]);
    }

    #[test]
    #[ignore = "requires an isolated Wayland compositor with xdg-shell"]
    fn compositor_window_lifecycle() {
        if std::env::var_os("DISC_WINDOW_TRACE").is_some() {
            for _ in 0..2 {
                let (hwnd, _) = create("Window lifecycle", false, false, None).unwrap();
                let d = state(|s| {
                    let win = s.wins.iter().find(|w| w.hwnd == hwnd).unwrap();
                    assert!(win.configured && !win.buffers[0].is_null());
                    s.d
                });
                pump();
                destroy_window(hwnd);
                assert!(wl::roundtrip(d) >= 0);
                assert_eq!(wl::display_error(d), 0);
            }
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--nocapture",
                "wayland_tests::compositor_window_lifecycle",
            ])
            .env("DISC_WINDOW_TRACE", "1")
            .env("WAYLAND_DEBUG", "client")
            .output()
            .unwrap();
        let trace = String::from_utf8_lossy(&output.stderr);
        eprintln!("{trace}");
        assert!(output.status.success());
        let mut lines = trace.lines();
        for _ in 0..2 {
            for (interface, request) in [
                ("xdg_wm_base", "get_xdg_surface"),
                ("wl_surface", "commit"),
                ("xdg_surface", "configure"),
                ("xdg_surface", "ack_configure"),
                ("wl_surface", "attach"),
                ("wl_surface", "commit"),
                ("xdg_toplevel", "destroy"),
                ("xdg_surface", "destroy"),
                ("wl_surface", "destroy"),
                ("wl_buffer", "destroy"),
                ("wl_buffer", "destroy"),
                ("wl_shm_pool", "destroy"),
            ] {
                assert!(
                    lines.any(|l| l.contains(interface) && l.contains(&format!(".{request}("))),
                    "missing {interface}.{request}"
                );
            }
        }
    }
}
