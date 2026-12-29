//! Pure-Rust Wayland client bindings over libwayland-client.so.0 and
//! libxkbcommon.so.0, loaded with dlopen so --serve and --import keep working
//! without a Wayland compositor. The xdg-shell, fractional-scale and
//! viewporter interface tables are hand-written (no wayland-scanner at build
//! time); core wl_* interfaces come from the loaded library's data symbols.
//! Windowing logic lives in src/wayland_platform.rs.
#![allow(non_snake_case)]
use crate::platform_linux::{library, symbol};
use std::{
    ffi::{c_char, c_void, CString},
    ptr::{null, null_mut},
    sync::OnceLock,
};

pub type P = *mut c_void;

/// `struct wl_interface` from wayland-util.h.
#[repr(C)]
pub struct WlInterface {
    pub name: *const c_char,
    pub version: i32,
    pub method_count: i32,
    pub methods: *const WlMessage,
    pub event_count: i32,
    pub events: *const WlMessage,
}

/// `struct wl_message` from wayland-util.h. `types` holds one entry per
/// argument; object and new_id slots name the interface, scalar slots are
/// never read by libwayland.
#[repr(C)]
pub struct WlMessage {
    pub name: *const c_char,
    pub signature: *const c_char,
    pub types: *const *const WlInterface,
}

/// `union wl_argument` from wayland-util.h.
#[repr(C)]
pub union WlArgument {
    pub i: i32,
    pub u: u32,
    pub f: i32,
    pub s: *const c_char,
    pub o: *mut c_void,
    pub n: u32,
    pub a: *mut c_void,
    pub h: i32,
}

/// `struct wl_array` from wayland-util.h.
#[repr(C)]
pub struct WlArray {
    pub size: usize,
    pub alloc: usize,
    pub data: *mut c_void,
}

fn cs(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap()
}

macro_rules! lib {
    ($f:ident,$name:literal) => {
        fn $f() -> P {
            static HND: OnceLock<usize> = OnceLock::new();
            *HND.get_or_init(|| {
                let h = unsafe { library($name) };
                assert!(!h.is_null(), concat!("Desktop requires ", $name));
                h as usize
            }) as P
        }
    };
}
lib!(wayland, "libwayland-client.so.0");
lib!(xkbcommon, "libxkbcommon.so.0");

macro_rules! api {
    ($lib:ident,$($f:ident($($arg:ident:$t:ty),*)->$r:ty;)+)=>{$(
 unsafe fn $f($($arg:$t),*)->$r{
 static FN:OnceLock<unsafe extern "C" fn($($t),*)->$r>=OnceLock::new();
 let fp=FN.get_or_init(||{let a=symbol($lib(),concat!(stringify!($f),"\0").as_ptr());assert!(!a.is_null(),stringify!($f)); std::mem::transmute::<P,unsafe extern "C" fn($($t),*)->$r>(a)});
 fp($($arg),*)
 }
)+}}

api!(wayland,
 wl_display_connect(name:*const c_char)->P;
 wl_display_disconnect(d:P)->();
 wl_display_get_fd(d:P)->i32;
 wl_display_flush(d:P)->i32;
 wl_display_dispatch_pending(d:P)->i32;
 wl_display_dispatch(d:P)->i32;
 wl_display_roundtrip(d:P)->i32;
 wl_display_prepare_read(d:P)->i32;
 wl_display_read_events(d:P)->i32;
 wl_display_cancel_read(d:P)->();
 wl_display_get_error(d:P)->i32;
 wl_proxy_marshal_array_flags(proxy:P,opcode:u32,interface:*const WlInterface,version:u32,flags:u32,args:*mut WlArgument)->P;
 wl_proxy_add_listener(proxy:P,listener:*mut *mut c_void,data:P)->i32;
 wl_proxy_set_user_data(proxy:P,data:P)->();
 wl_proxy_get_user_data(proxy:P)->P;
 wl_proxy_get_version(proxy:P)->i32;
 wl_proxy_destroy(proxy:P)->();
);
api!(xkbcommon,
 xkb_context_new(flags:u32)->P;
 xkb_context_unref(ctx:P)->();
 xkb_keymap_new_from_buffer(ctx:P,buffer:*const c_char,length:usize,format:i32,flags:u32)->P;
 xkb_keymap_unref(km:P)->();
 xkb_state_new(km:P)->P;
 xkb_state_unref(st:P)->();
 xkb_state_key_get_one_sym(st:P,key:u32)->u32;
 xkb_state_key_get_utf8(st:P,key:u32,buf:*mut c_char,size:usize)->i32;
 xkb_state_update_key(st:P,key:u32,direction:i32)->i32;
 xkb_state_mod_name_is_active(st:P,name:*const c_char,mask:u32)->i32;
 xkb_state_update_mask(st:P,depressed:u32,latched:u32,locked:u32,depressed_layout:u32,latched_layout:u32,locked_layout:u32)->i32;
);

#[link(name = "c")]
extern "C" {
    fn memfd_create(name: *const c_char, flags: u32) -> i32;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn mmap(addr: P, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> P;
    fn munmap(addr: P, len: usize) -> i32;
    fn close(fd: i32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
}

/// `struct pollfd` from poll.h.
#[repr(C)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

/// poll(2) input-ready event bit.
pub const POLLIN: i16 = 0x001;

/// Non-blocking readability probe for a file descriptor. `timeout_ms` of 0
/// returns immediately; a positive result means `fd` has data ready.
pub fn poll_fd(fd: i32, timeout_ms: i32) -> i32 {
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: pfd is a valid pollfd living for the call; nfds is 1.
    unsafe { poll(&mut pfd, 1, timeout_ms) }
}

/// MFD_CLOEXEC so the buffer descriptor never leaks into a child process.
pub const MFD_CLOEXEC: u32 = 0x0001;
pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const MAP_SHARED: i32 = 0x01;
/// wl_shm pixel format matching a Cairo ARGB32 buffer on a little-endian host:
/// `[31:0] A:R:G:B 8:8:8:8`, alpha in the most significant byte.
pub const WL_SHM_FORMAT_ARGB8888: u32 = 0;
/// XKB keymap text format announced by the wl_keyboard keymap event.
pub const XKB_KEYMAP_FORMAT_TEXT_V1: i32 = 1;
pub const XKB_CONTEXT_NO_FLAGS: u32 = 0;
/// wl_seat capability bits.
pub const WL_SEAT_CAPABILITY_POINTER: u32 = 1 << 0;
pub const WL_SEAT_CAPABILITY_KEYBOARD: u32 = 1 << 1;
/// wl_pointer axis indices and button states.
pub const WL_POINTER_AXIS_VERTICAL_SCROLL: u32 = 0;
pub const WL_POINTER_BUTTON_STATE_PRESSED: u32 = 1;
pub const WL_POINTER_BUTTON_STATE_RELEASED: u32 = 2;
/// wl_pointer button codes for the left button.
pub const WL_POINTER_BUTTON_LEFT: u32 = 0x110;
/// xkb modifier bitmask bits, identical to the X11 modifier masks.
pub const XKB_MOD_SHIFT: u32 = 1 << 0;
pub const XKB_MOD_CONTROL: u32 = 1 << 2;
pub const XKB_MOD_MOD1: u32 = 1 << 3;
pub const XKB_MOD_MOD4: u32 = 1 << 6;
/// xkb_state_update_key directions.
pub const XKB_KEY_DOWN: i32 = 1;
pub const XKB_KEY_UP: i32 = 2;
/// xkb_state_mod_name_is_active query masks.
pub const XKB_STATE_MODS_DEPRESSED: u32 = 1;
pub const XKB_STATE_MODS_LATCHED: u32 = 2;
pub const XKB_STATE_MODS_LOCKED: u32 = 4;
pub const XKB_STATE_MODS_EFFECTIVE: u32 = 8;
/// wl_keyboard key states.
pub const WL_KEYBOARD_KEY_STATE_PRESSED: u32 = 1;
pub const WL_KEYBOARD_KEY_STATE_RELEASED: u32 = 2;
/// wl_output.mode current-mode flag.
pub const WL_OUTPUT_MODE_CURRENT: u32 = 0x1;

/// Open a connection to the Wayland display named `name` (NULL for
/// `$WAYLAND_DISPLAY`). Returns null when no compositor answers.
pub fn connect(name: Option<&str>) -> P {
    match name {
        Some(n) => {
            let c = cs(n);
            // SAFETY: c is a NUL-terminated C string valid for the call.
            unsafe { wl_display_connect(c.as_ptr()) }
        }
        None => {
            // SAFETY: NULL selects the display named by $WAYLAND_DISPLAY.
            unsafe { wl_display_connect(null()) }
        }
    }
}
/// Close a display connection.
pub fn disconnect(d: P) {
    // SAFETY: d is a wl_display from connect.
    unsafe { wl_display_disconnect(d) }
}
/// The read-side file descriptor of a display connection.
pub fn display_fd(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_get_fd(d) }
}
/// Push buffered requests to the compositor.
pub fn flush(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_flush(d) }
}
/// Handle already-received events without blocking. Returns -1 on error.
pub fn dispatch_pending(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_dispatch_pending(d) }
}
/// Block until at least one event arrives and handle it. Returns -1 on error.
pub fn dispatch(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_dispatch(d) }
}
/// Synchronize with the compositor: send pending requests and handle every
/// reply. Returns -1 on error.
pub fn roundtrip(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_roundtrip(d) }
}
/// Claim the read side of the connection so read_events may follow.
pub fn prepare_read(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_prepare_read(d) }
}
/// Read and handle events after a successful prepare_read.
pub fn read_events(d: P) -> i32 {
    // SAFETY: d is a live wl_display with a claimed read side.
    unsafe { wl_display_read_events(d) }
}
/// Release a claimed read side without reading.
pub fn cancel_read(d: P) {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_cancel_read(d) }
}
/// The sticky protocol error code of a display connection.
pub fn display_error(d: P) -> i32 {
    // SAFETY: d is a live wl_display.
    unsafe { wl_display_get_error(d) }
}

/// Create the registry object of a display connection.
pub fn display_get_registry(d: P) -> P {
    let iface = core_interface("registry").unwrap();
    let version = unsafe { (*iface).version as u32 };
    let mut args = [WlArgument { n: 0 }];
    // SAFETY: wl_display.get_registry (opcode 1) is a constructor; libwayland
    // writes the new registry proxy into the new_id slot and returns it, and
    // the args array lives for the call.
    unsafe { wl_proxy_marshal_array_flags(d, 1, iface, version, 0, args.as_mut_ptr()) }
}

/// The bound version of a proxy object.
pub fn proxy_version(proxy: P) -> i32 {
    // SAFETY: proxy is a live wl_proxy.
    unsafe { wl_proxy_get_version(proxy) }
}
/// Attach per-proxy user data.
pub fn set_user_data(proxy: P, data: P) {
    // SAFETY: proxy is a live wl_proxy; data outlives it.
    unsafe { wl_proxy_set_user_data(proxy, data) }
}
/// Read the per-proxy user data.
pub fn get_user_data(proxy: P) -> P {
    // SAFETY: proxy is a live wl_proxy.
    unsafe { wl_proxy_get_user_data(proxy) }
}
/// Destroy a proxy object.
pub fn destroy_proxy(proxy: P) {
    // SAFETY: proxy is a live wl_proxy not yet destroyed.
    unsafe { wl_proxy_destroy(proxy) }
}

/// Queue each no-argument protocol destructor before releasing any local proxy.
/// The caller owns all non-null proxies and supplies their interface opcodes.
pub fn destroy_objects(display: P, objects: &[(P, u32)]) {
    for &(proxy, opcode) in objects {
        if !proxy.is_null() {
            marshal(
                proxy,
                opcode,
                null(),
                proxy_version(proxy) as u32,
                0,
                null_mut(),
            );
        }
    }
    flush(display);
    for &(proxy, _) in objects {
        if !proxy.is_null() {
            destroy_proxy(proxy);
        }
    }
}

/// Send a request to `proxy`. For constructor requests (those returning a new
/// object) pass the new object's `interface` and `version`; for plain requests
/// pass null/0 and the proxy's own version. `args` holds one `WlArgument` per
/// request argument with the new_id slot left zeroed for constructors.
pub fn marshal(
    proxy: P,
    opcode: u32,
    interface: *const WlInterface,
    version: u32,
    flags: u32,
    args: *mut WlArgument,
) -> P {
    // SAFETY: proxy is live; interface/version describe the request; args is
    // null or a valid array living for the call.
    unsafe { wl_proxy_marshal_array_flags(proxy, opcode, interface, version, flags, args) }
}

/// Bind a registry global by name to the given interface at `version`.
pub fn bind_global(registry: P, name: u32, interface: *const WlInterface, version: u32) -> P {
    let iface_name = interface_name(interface);
    let mut args = [
        WlArgument { u: name },
        WlArgument {
            s: iface_name as *const c_char,
        },
        WlArgument { u: version },
        WlArgument { n: 0 },
    ];
    // SAFETY: registry is live; interface is a valid wl_interface; args is a
    // 4-element array matching the bind "usun" signature, valid for the call.
    unsafe { wl_proxy_marshal_array_flags(registry, 0, interface, version, 0, args.as_mut_ptr()) }
}

/// The C name of a wl_interface.
pub fn interface_name(interface: *const WlInterface) -> *const c_char {
    // SAFETY: interface points at a valid wl_interface.
    unsafe { (*interface).name }
}

/// Attach a listener table to a proxy. `data` is passed back to every callback.
pub fn add_listener(proxy: P, listener: *const c_void, data: P) -> i32 {
    // SAFETY: proxy is live; listener points at a listener struct whose layout
    // matches the proxy's interface events; data outlives the proxy.
    unsafe { wl_proxy_add_listener(proxy, listener as *const c_void as *mut *mut c_void, data) }
}

/// Look up a core `wl_<short>_interface` data symbol in the loaded library.
pub fn core_interface(short: &str) -> Option<*const WlInterface> {
    let name = format!("wl_{short}_interface");
    let c = cs(&name);
    let h = wayland();
    // SAFETY: h is the loaded library handle; c is NUL-terminated and lives for
    // the symbol lookup.
    let sym = unsafe { symbol(h, c.as_ptr() as *const u8) };
    if sym.is_null() {
        None
    } else {
        Some(sym as *const WlInterface)
    }
}

/// Map a registry global name to the wl_interface used to bind it.
pub fn interface_for_global(name: &str) -> Option<*const WlInterface> {
    match name {
        "wl_compositor" => core_interface("compositor"),
        "wl_shm" => core_interface("shm"),
        "wl_seat" => core_interface("seat"),
        "zxdg_output_manager_v1" => Some(zxdg_output_manager_v1()),
        "zwp_text_input_manager_v3" => Some(zwp_text_input_manager_v3()),
        "xx_hotkey_manager_v1" => Some(xx_hotkey_manager_v1()),
        "wl_output" => core_interface("output"),
        "xdg_wm_base" => Some(xdg_wm_base_interface()),
        "wp_fractional_scale_manager_v1" => Some(fractional_scale_manager_interface()),
        "wp_viewporter" => Some(viewporter_interface()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Hand-written protocol tables (xdg-shell v7, fractional-scale v1, viewporter
// v1). Signatures follow the libwayland 1.21+ encoding: a leading decimal
// digit is the message since-version when greater than one, followed by one
// type character per argument.
// ---------------------------------------------------------------------------

/// A `*const WlInterface` boxed for a `static`: raw pointers are neither
/// Send nor Sync, but every table here is built once and read-only.
#[derive(Clone, Copy)]
struct Iface(*const WlInterface);
unsafe impl Send for Iface {}
unsafe impl Sync for Iface {}

unsafe fn leak_types(t: Vec<*const WlInterface>) -> *const *const WlInterface {
    if t.is_empty() {
        // Scalar-only and no-argument messages never have their types read by
        // libwayland, which consults types only for object and new_id slots.
        null()
    } else {
        Box::into_raw(t.into_boxed_slice()) as *const *const WlInterface
    }
}

/// Build and leak a wl_interface from message specs. Each spec is
/// (name, signature, types); the returned table and every types array are
/// leaked for the process lifetime because libwayland retains the pointers.
unsafe fn build_interface(
    name: &'static [u8],
    version: i32,
    methods: Vec<(&'static [u8], &'static [u8], Vec<*const WlInterface>)>,
    events: Vec<(&'static [u8], &'static [u8], Vec<*const WlInterface>)>,
) -> *const WlInterface {
    let mut m: Vec<WlMessage> = Vec::with_capacity(methods.len());
    for (n, s, t) in methods {
        m.push(WlMessage {
            name: n.as_ptr() as *const c_char,
            signature: s.as_ptr() as *const c_char,
            types: leak_types(t),
        });
    }
    let mut e: Vec<WlMessage> = Vec::with_capacity(events.len());
    for (n, s, t) in events {
        e.push(WlMessage {
            name: n.as_ptr() as *const c_char,
            signature: s.as_ptr() as *const c_char,
            types: leak_types(t),
        });
    }
    let iface = Box::into_raw(Box::new(WlInterface {
        name: name.as_ptr() as *const c_char,
        version,
        method_count: m.len() as i32,
        methods: m.as_ptr(),
        event_count: e.len() as i32,
        events: e.as_ptr(),
    }));
    std::mem::forget(m);
    std::mem::forget(e);
    iface
}

/// Memoize one hand-written interface table. Each expansion owns a private
/// `OnceLock`, so the tables build independently and in any order.
macro_rules! cell {
    ($body:expr) => {{
        static SLOT: OnceLock<Iface> = OnceLock::new();
        SLOT.get_or_init(|| Iface($body())).0
    }};
}

include!("input_protocols.rs");

pub fn xdg_wm_base_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"xdg_wm_base\0",
            7,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (
                    b"create_positioner\0",
                    b"n\0",
                    vec![xdg_positioner_interface()],
                ),
                (
                    b"get_xdg_surface\0",
                    b"no\0",
                    vec![xdg_surface_interface(), core_interface("surface").unwrap()],
                ),
                (b"pong\0", b"u\0", vec![]),
            ],
            vec![(b"ping\0", b"u\0", vec![])],
        )
    })
}

pub fn xdg_positioner_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"xdg_positioner\0",
            7,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"set_size\0", b"ii\0", vec![]),
                (b"set_anchor_rect\0", b"iiii\0", vec![]),
                (b"set_anchor\0", b"u\0", vec![]),
                (b"set_gravity\0", b"u\0", vec![]),
                (b"set_constraint_adjustment\0", b"u\0", vec![]),
                (b"set_offset\0", b"ii\0", vec![]),
                (b"set_reactive\0", b"3\0", vec![]),
                (b"set_parent_size\0", b"3ii\0", vec![]),
                (b"set_parent_configure\0", b"3u\0", vec![]),
            ],
            vec![],
        )
    })
}

pub fn xdg_surface_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"xdg_surface\0",
            7,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"get_toplevel\0", b"n\0", vec![xdg_toplevel_interface()]),
                (
                    b"get_popup\0",
                    b"n?oo\0",
                    vec![
                        xdg_popup_interface(),
                        // The parent slot names xdg_surface itself; null keeps
                        // the build acyclic and is never read on requests.
                        null(),
                        xdg_positioner_interface(),
                    ],
                ),
                (b"set_window_geometry\0", b"iiii\0", vec![]),
                (b"ack_configure\0", b"u\0", vec![]),
            ],
            vec![(b"configure\0", b"u\0", vec![])],
        )
    })
}

pub fn xdg_toplevel_interface() -> *const WlInterface {
    cell!(|| unsafe {
        let seat = core_interface("seat").unwrap();
        let output = core_interface("output").unwrap();
        build_interface(
            b"xdg_toplevel\0",
            7,
            vec![
                (b"destroy\0", b"\0", vec![]),
                // The parent slot names xdg_toplevel itself; libwayland reads
                // types only for new_id slots on requests, so the self-pointer
                // is left null to keep the table build acyclic.
                (b"set_parent\0", b"?o\0", vec![null()]),
                (b"set_title\0", b"s\0", vec![]),
                (b"set_app_id\0", b"s\0", vec![]),
                (
                    b"show_window_menu\0",
                    b"ouii\0",
                    vec![seat, null(), null(), null()],
                ),
                (b"move\0", b"ou\0", vec![seat, null()]),
                (b"resize\0", b"ouu\0", vec![seat, null(), null()]),
                (b"set_max_size\0", b"ii\0", vec![]),
                (b"set_min_size\0", b"ii\0", vec![]),
                (b"set_maximized\0", b"\0", vec![]),
                (b"unset_maximized\0", b"\0", vec![]),
                (b"set_fullscreen\0", b"?o\0", vec![output]),
                (b"unset_fullscreen\0", b"\0", vec![]),
                (b"set_minimized\0", b"\0", vec![]),
            ],
            vec![
                (b"configure\0", b"iia\0", vec![]),
                (b"close\0", b"\0", vec![]),
                (b"configure_bounds\0", b"4ii\0", vec![]),
                (b"wm_capabilities\0", b"5a\0", vec![]),
            ],
        )
    })
}

pub fn xdg_popup_interface() -> *const WlInterface {
    cell!(|| unsafe {
        let seat = core_interface("seat").unwrap();
        build_interface(
            b"xdg_popup\0",
            7,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"grab\0", b"ou\0", vec![seat, null()]),
                (
                    b"reposition\0",
                    b"3ou\0",
                    vec![xdg_positioner_interface(), seat, null()],
                ),
            ],
            vec![
                (b"configure\0", b"iiii\0", vec![]),
                (b"popup_done\0", b"\0", vec![]),
                (b"repositioned\0", b"3u\0", vec![]),
            ],
        )
    })
}

pub fn fractional_scale_manager_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"wp_fractional_scale_manager_v1\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (
                    b"get_fractional_scale\0",
                    b"no\0",
                    vec![
                        fractional_scale_interface(),
                        core_interface("surface").unwrap(),
                    ],
                ),
            ],
            vec![],
        )
    })
}

pub fn fractional_scale_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"wp_fractional_scale_v1\0",
            1,
            vec![(b"destroy\0", b"\0", vec![])],
            vec![(b"preferred_scale\0", b"u\0", vec![])],
        )
    })
}

pub fn viewporter_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"wp_viewporter\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (
                    b"get_viewport\0",
                    b"no\0",
                    vec![viewport_interface(), core_interface("surface").unwrap()],
                ),
            ],
            vec![],
        )
    })
}

pub fn viewport_interface() -> *const WlInterface {
    cell!(|| unsafe {
        build_interface(
            b"wp_viewport\0",
            1,
            vec![
                (b"destroy\0", b"\0", vec![]),
                (b"set_source\0", b"ffff\0", vec![]),
                (b"set_destination\0", b"ii\0", vec![]),
            ],
            vec![],
        )
    })
}

// ---------------------------------------------------------------------------
// Listener tables. Field order and argument types match the C listener structs
// in wayland-client-protocol.h for the bound interface versions.
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct WlRegistryListener {
    pub global: Option<unsafe extern "C" fn(P, P, u32, *const c_char, u32)>,
    pub global_remove: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlShmListener {
    pub format: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlSeatListener {
    pub capabilities: Option<unsafe extern "C" fn(P, P, u32)>,
    pub name: Option<unsafe extern "C" fn(P, P, *const c_char)>,
}

#[repr(C)]
pub struct WlKeyboardListener {
    pub keymap: Option<unsafe extern "C" fn(P, P, u32, i32, u32)>,
    pub enter: Option<unsafe extern "C" fn(P, P, u32, P, *mut WlArray)>,
    pub leave: Option<unsafe extern "C" fn(P, P, u32, P)>,
    pub key: Option<unsafe extern "C" fn(P, P, u32, u32, u32, u32)>,
    pub modifiers: Option<unsafe extern "C" fn(P, P, u32, u32, u32, u32, u32)>,
    pub repeat_info: Option<unsafe extern "C" fn(P, P, i32, i32)>,
}

#[repr(C)]
pub struct WlPointerListener {
    pub enter: Option<unsafe extern "C" fn(P, P, u32, P, i32, i32)>,
    pub leave: Option<unsafe extern "C" fn(P, P, u32, P)>,
    pub motion: Option<unsafe extern "C" fn(P, P, u32, i32, i32)>,
    pub button: Option<unsafe extern "C" fn(P, P, u32, u32, u32, u32)>,
    pub axis: Option<unsafe extern "C" fn(P, P, u32, u32, i32)>,
    pub frame: Option<unsafe extern "C" fn(P, P)>,
    pub axis_source: Option<unsafe extern "C" fn(P, P, u32)>,
    pub axis_stop: Option<unsafe extern "C" fn(P, P, u32, u32)>,
    pub axis_discrete: Option<unsafe extern "C" fn(P, P, u32, i32)>,
    pub axis_value120: Option<unsafe extern "C" fn(P, P, u32, i32)>,
    pub axis_relative_direction: Option<unsafe extern "C" fn(P, P, u32, i32)>,
}

#[repr(C)]
pub struct WlCallbackListener {
    pub done: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlBufferListener {
    pub release: Option<unsafe extern "C" fn(P, P)>,
}

#[repr(C)]
pub struct WlSurfaceListener {
    pub enter: Option<unsafe extern "C" fn(P, P, P)>,
    pub leave: Option<unsafe extern "C" fn(P, P, P)>,
    pub preferred_buffer_scale: Option<unsafe extern "C" fn(P, P, i32)>,
    pub preferred_buffer_transform: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlOutputListener {
    pub geometry: Option<
        unsafe extern "C" fn(P, P, i32, i32, i32, i32, i32, *const c_char, *const c_char, i32),
    >,
    pub mode: Option<unsafe extern "C" fn(P, P, u32, i32, i32, i32)>,
    pub done: Option<unsafe extern "C" fn(P, P)>,
    pub scale: Option<unsafe extern "C" fn(P, P, i32)>,
    pub name: Option<unsafe extern "C" fn(P, P, *const c_char)>,
    pub description: Option<unsafe extern "C" fn(P, P, *const c_char)>,
}

#[repr(C)]
pub struct WlXdgWmBaseListener {
    pub ping: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlXdgSurfaceListener {
    pub configure: Option<unsafe extern "C" fn(P, P, u32)>,
}

#[repr(C)]
pub struct WlXdgToplevelListener {
    pub configure: Option<unsafe extern "C" fn(P, P, i32, i32, *mut WlArray)>,
    pub close: Option<unsafe extern "C" fn(P, P)>,
    pub configure_bounds: Option<unsafe extern "C" fn(P, P, i32, i32)>,
    pub wm_capabilities: Option<unsafe extern "C" fn(P, P, *mut WlArray)>,
}

#[repr(C)]
pub struct WlFractionalScaleListener {
    pub preferred_scale: Option<unsafe extern "C" fn(P, P, u32)>,
}

// ---------------------------------------------------------------------------
// wl_fixed helpers. wl_fixed_t is a 2.30-ish 8.8 sign-extended fixed point.
// ---------------------------------------------------------------------------

/// Convert a wl_fixed_t to whole pixels, rounding to nearest.
pub fn wl_fixed_to_int(f: i32) -> i32 {
    (f + (1 << 7)) >> 8
}

/// Convert whole pixels to a wl_fixed_t.
pub fn int_to_wl_fixed(i: i32) -> i32 {
    i << 8
}

// ---------------------------------------------------------------------------
// shm / memfd helpers
// ---------------------------------------------------------------------------

/// Create an anonymous memory file descriptor for a shm pool.
pub fn memfd(name: &str) -> i32 {
    let c = cs(name);
    // SAFETY: c is NUL-terminated and lives for the call; MFD_CLOEXEC is valid.
    unsafe { memfd_create(c.as_ptr(), MFD_CLOEXEC) }
}

/// Set the size of an open file descriptor.
pub fn set_fd_size(fd: i32, length: i64) -> i32 {
    // SAFETY: fd is open; length is non-negative.
    unsafe { ftruncate(fd, length) }
}

/// Map a file descriptor read-write into the address space.
pub fn map_fd(fd: i32, len: usize) -> P {
    // SAFETY: fd is open and at least len bytes; null address lets the kernel
    // choose; the mapping lives until munmap_fd.
    let map = unsafe { mmap(null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
    if map as isize == -1 {
        null_mut()
    } else {
        map
    }
}

/// Unmap a previous map_fd mapping.
pub fn unmap_fd(addr: P, len: usize) -> i32 {
    // SAFETY: addr/len describe a live mapping.
    unsafe { munmap(addr, len) }
}

/// Close an open file descriptor.
pub fn close_fd(fd: i32) -> i32 {
    // SAFETY: fd is open.
    unsafe { close(fd) }
}

/// Read up to buf.len() bytes from fd, returning the byte count or -1.
pub fn read_fd(fd: i32, buf: &mut [u8]) -> isize {
    // SAFETY: buf is valid for buf.len() bytes; fd is open.
    let n = unsafe { read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
    if n < 0 {
        -1
    } else {
        n as isize
    }
}

/// A mutable slice over `len` bytes at `off` inside a live mapping.
pub fn mapping_slice<'a>(map: P, off: usize, len: usize) -> &'a mut [u8] {
    // SAFETY: map addresses a live mapping of at least off + len bytes and
    // the mapping outlives the returned slice.
    unsafe { std::slice::from_raw_parts_mut((map as *mut u8).add(off), len) }
}

/// Copy a packed ARGB8888 canvas into a strided shm slot region.
///
/// `dst` is the slot region, which holds `dst_w` x `dst_h` pixels at a
/// stride of `dst_w` pixels. `src` holds `src_w` x `src_h` pixels packed at
/// a stride of `src_w`. The overlapping rectangle is copied row by row; when
/// the canvas does not cover the whole slot the uncovered area is filled with
/// opaque black so a stale frame never bleeds through. When the canvas
/// already covers the slot the fill is skipped and the copy alone writes
/// every pixel.
pub fn blit_canvas_to_shm(
    dst: &mut [u8],
    dst_w: i32,
    dst_h: i32,
    src: &[u32],
    src_w: i32,
    src_h: i32,
) {
    if dst.is_empty() || dst_w <= 0 || dst_h <= 0 || src_w <= 0 || src_h <= 0 {
        return;
    }
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = src_w as usize;
    let sh = src_h as usize;
    // SAFETY: dst holds dst_w*dst_h u32 pixels of the live shm slot and
    // src addresses src.len() u32 pixels; the row loops stay inside both.
    unsafe {
        let d = dst.as_mut_ptr() as *mut u32;
        if !(src_w >= dst_w && src_h >= dst_h && src.len() >= dw * dh) {
            for r in 0..dh {
                std::slice::from_raw_parts_mut(d.add(r * dw), dw).fill(0);
            }
        }
        let cw = sw.min(dw);
        let ch = sh.min(dh);
        for r in 0..ch {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(r * sw), d.add(r * dw), cw);
        }
    }
}

// ---------------------------------------------------------------------------
// xkbcommon helpers
// ---------------------------------------------------------------------------

/// Create an xkb context.
pub fn safe_xkb_context_new(flags: u32) -> P {
    // SAFETY: flags is a valid xkb_context_flags combination.
    unsafe { xkb_context_new(flags) }
}
/// Release an xkb context.
pub fn safe_xkb_context_unref(ctx: P) {
    // SAFETY: ctx is a live xkb_context.
    unsafe { xkb_context_unref(ctx) }
}
/// Build a keymap from a text keymap buffer.
pub fn safe_xkb_keymap_new_from_buffer(ctx: P, buf: &[u8]) -> P {
    // SAFETY: ctx is live; buf is valid text for buf.len() bytes.
    unsafe {
        xkb_keymap_new_from_buffer(
            ctx,
            buf.as_ptr() as *const c_char,
            buf.len(),
            XKB_KEYMAP_FORMAT_TEXT_V1,
            0,
        )
    }
}
/// Release a keymap.
pub fn safe_xkb_keymap_unref(km: P) {
    // SAFETY: km is a live xkb_keymap.
    unsafe { xkb_keymap_unref(km) }
}
/// Create a keyboard state from a keymap.
pub fn safe_xkb_state_new(km: P) -> P {
    // SAFETY: km is a live keymap.
    unsafe { xkb_state_new(km) }
}
/// Release a keyboard state.
pub fn safe_xkb_state_unref(st: P) {
    // SAFETY: st is a live xkb_state.
    unsafe { xkb_state_unref(st) }
}
/// The keysym a keycode produces under the current modifier state.
pub fn safe_xkb_state_key_get_one_sym(st: P, key: u32) -> u32 {
    // SAFETY: st is live; key is a valid keycode.
    unsafe { xkb_state_key_get_one_sym(st, key) }
}
/// The UTF-8 text a keycode produces, NUL-terminated into buf. Returns the
/// byte count (excluding the NUL) or a negative error.
pub fn safe_xkb_state_key_get_utf8(st: P, key: u32, buf: *mut c_char, size: usize) -> isize {
    // SAFETY: st is live; key is valid; buf has room for size bytes.
    unsafe { xkb_state_key_get_utf8(st, key, buf, size) as isize }
}
/// Record a key press or release so later get_utf8/get_one_sym calls see the
/// modifier state it implies. Returns 0 on success.
pub fn safe_xkb_state_update_key(st: P, key: u32, direction: i32) -> i32 {
    // SAFETY: st is live; key is a valid keycode; direction is XKB_KEY_DOWN/UP.
    unsafe { xkb_state_update_key(st, key, direction) }
}
/// Whether a named modifier is active under `mask` (a combination of
/// XKB_STATE_MODS_* bits). Returns false for a null state or an unknown name.
pub fn safe_xkb_state_mod_name_is_active(st: P, name: &str, mask: u32) -> bool {
    if st.is_null() {
        return false;
    }
    let c = cs(name);
    // SAFETY: st is live; c is a NUL-terminated modifier name valid for the call.
    (unsafe { xkb_state_mod_name_is_active(st, c.as_ptr(), mask) }) > 0
}
/// Replace the whole modifier state at once, as the compositor's
/// wl_keyboard.modifiers event describes it. The event's depressed/latched/
/// locked masks are xkb modifier bitmasks for the same keymap this state was
/// built from, so they pass through unchanged; `group` is the current layout
/// index and is applied once as the locked layout.
pub fn safe_xkb_state_update_mask(
    st: P,
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
) -> i32 {
    // SAFETY: st is live; the masks are valid xkb_mod_mask_t values for the
    // keymap the state was compiled from; group is a valid layout index.
    unsafe { xkb_state_update_mask(st, depressed, latched, locked, 0, 0, group) }
}

// ---------------------------------------------------------------------------
// Capability probe and output DPI
// ---------------------------------------------------------------------------

/// Whether libwayland-client.so.0 can be loaded at all. The window backend
/// resolver consults this before [`probe`], so a machine without the Wayland
/// client library demotes to X11 instead of tripping the `lib!` assertion.
pub fn available() -> bool {
    // SAFETY: dlopen with RTLD_NOW; a null handle means the library is absent.
    unsafe { !crate::platform_linux::library("libwayland-client.so.0").is_null() }
}

/// The version a `WlInterface` advertises, so a client can bind at
/// `min(advertised, supported)`. A null interface reports version zero.
pub fn interface_version(iface: *const WlInterface) -> u32 {
    if iface.is_null() {
        return 0;
    }
    // SAFETY: a non-null interface pointer always addresses a valid table.
    unsafe { (*iface).version as u32 }
}

/// Copy a NUL-terminated C string owned by the compositor into a Rust
/// `String`. A null pointer yields the empty string.
pub fn c_to_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the pointer addresses a NUL-terminated C string the compositor
    // keeps alive until the event is fully dispatched.
    unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned()
}

/// Re-borrow the caller state a Wayland listener receives as its `data`
/// pointer. The pointer is the address of the owning thread-local cell, which
/// outlives the connection, so the returned reference is valid for the
/// duration of the callback that received `data`.
pub fn state_mut<T>(data: P) -> &'static mut T {
    // SAFETY: `data` is the address of a `T` owned by a thread-local cell that
    // lives for the whole connection; no second reference to it is live while a
    // single dispatch runs, because callbacks dispatch outside any outer borrow.
    unsafe { &mut *(data as *mut T) }
}

/// Borrow the interior of a thread-local `UnsafeCell` for the duration of one
/// closure. The cell must not be re-borrowed by a nested dispatch that runs
/// while `f` executes; callers preserve that guarantee by dispatching outside
/// the borrow, so exactly one `&mut T` is live at a time.
pub fn borrow_cell<T, R>(cell: &std::cell::UnsafeCell<T>, f: impl FnOnce(&mut T) -> R) -> R {
    // SAFETY: the cell is thread-local and single-threaded dispatch keeps no
    // second `&mut T` live across `f`.
    unsafe { f(&mut *cell.get()) }
}

/// Whether a usable Wayland desktop is reachable.
#[derive(Default, Clone, Copy)]
pub struct WaylandProbe {
    /// A compositor accepted the connection and advertises wl_compositor.
    pub display: bool,
    /// The compositor advertises xdg_wm_base.
    pub xdg: bool,
}

#[derive(Default)]
struct ProbeState {
    compositor: bool,
    xdg: bool,
}

unsafe extern "C" fn probe_global(
    data: P,
    _registry: P,
    _name: u32,
    interface: *const c_char,
    _version: u32,
) {
    let state = &mut *(data as *mut ProbeState);
    if interface.is_null() {
        return;
    }
    // SAFETY: interface is a NUL-terminated C string from libwayland.
    let name = unsafe { std::ffi::CStr::from_ptr(interface) }.to_string_lossy();
    match name.as_ref() {
        "wl_compositor" => state.compositor = true,
        "xdg_wm_base" => state.xdg = true,
        _ => {}
    }
}

// A compositor announces wl_registry.global_remove when a global goes away
// (output hot-unplug); a NULL slot would abort the connection, so the short
// lived query listeners all keep this handler attached.
unsafe extern "C" fn registry_ignore_remove(_data: P, _registry: P, _name: u32) {}

/// Probe whether a Wayland compositor with xdg-shell is reachable.
pub fn probe() -> WaylandProbe {
    let d = connect(None);
    if d.is_null() {
        return WaylandProbe::default();
    }
    let registry = display_get_registry(d);
    let mut state = ProbeState::default();
    let listener = WlRegistryListener {
        global: Some(probe_global),
        global_remove: Some(registry_ignore_remove),
    };
    add_listener(
        registry,
        &listener as *const WlRegistryListener as *const c_void,
        &mut state as *mut ProbeState as P,
    );
    let result = roundtrip(d);
    disconnect(d);
    if result < 0 {
        return WaylandProbe::default();
    }
    WaylandProbe {
        display: state.compositor,
        xdg: state.xdg,
    }
}

#[derive(Default)]
struct DpiState {
    output_name: u32,
    output_version: u32,
    have_output: bool,
    compositor_name: u32,
    compositor_version: u32,
    have_compositor: bool,
    frac_name: u32,
    frac_version: u32,
    have_frac: bool,
    out_scale: i32,
    preferred_scale: u32,
    have_preferred: bool,
}

unsafe extern "C" fn dpi_registry_global(
    data: P,
    _registry: P,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    let state = &mut *(data as *mut DpiState);
    if interface.is_null() {
        return;
    }
    // SAFETY: interface is a NUL-terminated C string from libwayland.
    let iname = unsafe { std::ffi::CStr::from_ptr(interface) }.to_string_lossy();
    match iname.as_ref() {
        "wl_output" if !state.have_output => {
            state.output_name = name;
            state.output_version = version;
            state.have_output = true;
        }
        "wl_compositor" if !state.have_compositor => {
            state.compositor_name = name;
            state.compositor_version = version;
            state.have_compositor = true;
        }
        "wp_fractional_scale_manager_v1" if !state.have_frac => {
            state.frac_name = name;
            state.frac_version = version;
            state.have_frac = true;
        }
        _ => {}
    }
}

unsafe extern "C" fn dpi_output_scale(data: P, _output: P, scale: i32) {
    let state = &mut *(data as *mut DpiState);
    state.out_scale = scale;
}

// libwayland aborts the connection when a received event lands on a NULL
// listener slot, so every output event the DPI query does not consume still
// needs a live handler. Compositors differ in which of these they announce.
unsafe extern "C" fn dpi_output_ignore_geometry(
    _data: P,
    _output: P,
    _x: i32,
    _y: i32,
    _pw: i32,
    _ph: i32,
    _sub: i32,
    _make: *const c_char,
    _model: *const c_char,
    _transform: i32,
) {
}
unsafe extern "C" fn dpi_output_ignore_mode(
    _data: P,
    _output: P,
    _flags: u32,
    _w: i32,
    _h: i32,
    _refresh: i32,
) {
}
unsafe extern "C" fn dpi_output_ignore_done(_data: P, _output: P) {}
unsafe extern "C" fn dpi_output_ignore_name(_data: P, _output: P, _name: *const c_char) {}
unsafe extern "C" fn dpi_output_ignore_description(
    _data: P,
    _output: P,
    _description: *const c_char,
) {
}

unsafe extern "C" fn dpi_preferred_scale(data: P, _scale_obj: P, scale: u32) {
    let state = &mut *(data as *mut DpiState);
    state.preferred_scale = scale;
    state.have_preferred = true;
}

/// Estimate the desktop UI scale as a DPI in thousandths, mirroring the
/// Xft.dpi contract the X11 backend reports: 96000 at scale 1.0, folded
/// through the compositor's fractional or integer output scale.
pub fn desktop_dpi_x1000() -> Option<u32> {
    let d = connect(None);
    if d.is_null() {
        return None;
    }
    let registry = display_get_registry(d);
    let mut state = DpiState::default();
    let listener = WlRegistryListener {
        global: Some(dpi_registry_global),
        global_remove: Some(registry_ignore_remove),
    };
    add_listener(
        registry,
        &listener as *const WlRegistryListener as *const c_void,
        &mut state as *mut DpiState as P,
    );
    if roundtrip(d) < 0 || !state.have_output {
        disconnect(d);
        return None;
    }
    let output_iface = core_interface("output").unwrap();
    let output = bind_global(
        registry,
        state.output_name,
        output_iface,
        state
            .output_version
            .min(unsafe { (*output_iface).version as u32 }),
    );
    let out_listener = WlOutputListener {
        geometry: Some(dpi_output_ignore_geometry),
        mode: Some(dpi_output_ignore_mode),
        done: Some(dpi_output_ignore_done),
        scale: Some(dpi_output_scale),
        name: Some(dpi_output_ignore_name),
        description: Some(dpi_output_ignore_description),
    };
    add_listener(
        output,
        &out_listener as *const WlOutputListener as *const c_void,
        &mut state as *mut DpiState as P,
    );
    // A throwaway surface carries the fractional-scale query; committing it
    // prompts the compositor to announce the preferred scale.
    let mut compositor = null_mut();
    let mut mgr = null_mut();
    let mut surface = null_mut();
    let mut frac_obj = null_mut();
    if state.have_compositor {
        if let Some(comp) = core_interface("compositor") {
            compositor = bind_global(
                registry,
                state.compositor_name,
                comp,
                state
                    .compositor_version
                    .min(unsafe { (*comp).version as u32 }),
            );
            let surf_iface = core_interface("surface").unwrap();
            let mut surf_args = [WlArgument { n: 0 }];
            // SAFETY: compositor.create_surface (opcode 0) is a constructor;
            // the new wl_surface is created at the interface version and
            // libwayland fills the new_id slot that is returned.
            surface = unsafe {
                marshal(
                    compositor,
                    0,
                    surf_iface,
                    (*surf_iface).version as u32,
                    0,
                    surf_args.as_mut_ptr(),
                )
            };
            if state.have_frac && !surface.is_null() {
                if let Some(mgr_iface) = interface_for_global("wp_fractional_scale_manager_v1") {
                    mgr = bind_global(
                        registry,
                        state.frac_name,
                        mgr_iface,
                        state
                            .frac_version
                            .min(unsafe { (*mgr_iface).version as u32 }),
                    );
                    let fs_iface = fractional_scale_interface();
                    let mut args = [WlArgument { n: 0 }, WlArgument { o: surface }];
                    // SAFETY: get_fractional_scale (opcode 1) builds a new
                    // wp_fractional_scale_v1 bound to surface; args is a
                    // 2-element array valid for the call.
                    frac_obj = unsafe {
                        marshal(
                            mgr,
                            1,
                            fs_iface,
                            (*fs_iface).version as u32,
                            0,
                            args.as_mut_ptr(),
                        )
                    };
                    static FS_LISTENER: WlFractionalScaleListener = WlFractionalScaleListener {
                        preferred_scale: Some(dpi_preferred_scale),
                    };
                    add_listener(
                        frac_obj,
                        &FS_LISTENER as *const WlFractionalScaleListener as *const c_void,
                        &mut state as *mut DpiState as P,
                    );
                }
            }
        }
    }
    if !surface.is_null() {
        // wl_surface.commit (opcode 6) takes no arguments.
        marshal(surface, 6, null(), 1, 0, null_mut());
    }
    let result = roundtrip(d);
    let factor = if state.have_preferred && state.preferred_scale > 0 {
        state.preferred_scale as f32 / 120.0
    } else if state.out_scale > 0 {
        state.out_scale as f32
    } else {
        1.0
    };
    destroy_objects(d, &[(frac_obj, 0), (surface, 0), (mgr, 0)]);
    destroy_proxy(output);
    if !compositor.is_null() {
        destroy_proxy(compositor);
    }
    disconnect(d);
    (result >= 0).then_some((96.0 * factor * 1000.0).round() as u32)
}

/// Read the whole content of an open file descriptor.
pub fn read_all(fd: i32, size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; size];
    let mut filled = 0usize;
    while filled < size {
        let n = read_fd(fd, &mut buf[filled..]);
        if n <= 0 {
            break;
        }
        filled += n as usize;
    }
    buf.truncate(filled);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    api!(wayland,
        wl_display_connect_to_fd(fd:i32)->P;
        wl_proxy_get_id(proxy:P)->u32;
    );

    #[test]
    fn protocol_destructors_are_flushed_in_order() {
        use std::io::Read;
        use std::os::fd::IntoRawFd;
        use std::os::unix::net::UnixStream;

        let (client, mut peer) = UnixStream::pair().unwrap();
        // SAFETY: libwayland takes ownership of the connected client endpoint.
        let display = unsafe { wl_display_connect_to_fd(client.into_raw_fd()) };
        assert!(!display.is_null());
        let registry = display_get_registry(display);
        // Only the outgoing wire format is under test. The peer need not
        // implement a registry for libwayland to construct local proxies.
        let buffer = bind_global(registry, 1, core_interface("buffer").unwrap(), 1);
        let pool = bind_global(registry, 2, core_interface("shm_pool").unwrap(), 1);
        // SAFETY: both proxies are live until destroy_objects below.
        let ids = unsafe { [wl_proxy_get_id(buffer), wl_proxy_get_id(pool)] };
        destroy_objects(display, &[(buffer, 0), (null_mut(), 0), (pool, 1)]);
        disconnect(display);
        let mut wire = Vec::new();
        peer.read_to_end(&mut wire).unwrap();
        let tail: Vec<_> = wire[wire.len() - 16..]
            .chunks_exact(4)
            .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(tail, [ids[0], 8 << 16, ids[1], (8 << 16) | 1]);
    }

    fn methods(iface: &WlInterface) -> &[WlMessage] {
        unsafe { std::slice::from_raw_parts(iface.methods, iface.method_count as usize) }
    }
    fn events(iface: &WlInterface) -> &[WlMessage] {
        unsafe { std::slice::from_raw_parts(iface.events, iface.event_count as usize) }
    }
    fn msg_name(m: &WlMessage) -> String {
        unsafe { std::ffi::CStr::from_ptr(m.name) }
            .to_str()
            .unwrap()
            .to_string()
    }
    fn name_str(p: *const c_char) -> String {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn wl_fixed_round_trips() {
        assert_eq!(wl_fixed_to_int(int_to_wl_fixed(0)), 0);
        assert_eq!(wl_fixed_to_int(int_to_wl_fixed(-12)), -12);
        assert_eq!(wl_fixed_to_int(int_to_wl_fixed(1234)), 1234);
        // Fractional rounding: 1.5 px -> 384 fixed -> rounds to 2.
        assert_eq!(wl_fixed_to_int(384), 2);
        assert_eq!(wl_fixed_to_int(128), 1);
        assert_eq!(wl_fixed_to_int(-128), 0);
    }

    #[test]
    fn hand_written_tables_match_scanner_layout() {
        // Method/event counts and the first/last names must match the
        // wayland-scanner output for xdg-shell v7 and the add-on protocols.
        let wm = unsafe { &*xdg_wm_base_interface() };
        assert_eq!(name_str(wm.name), "xdg_wm_base");
        assert_eq!(wm.version, 7);
        assert_eq!(wm.method_count, 4);
        assert_eq!(wm.event_count, 1);
        assert_eq!(msg_name(&methods(wm)[0]), "destroy");
        assert_eq!(msg_name(&methods(wm)[3]), "pong");
        assert_eq!(msg_name(&events(wm)[0]), "ping");

        let surf = unsafe { &*xdg_surface_interface() };
        assert_eq!(surf.version, 7);
        assert_eq!(surf.method_count, 5);
        assert_eq!(surf.event_count, 1);
        assert_eq!(msg_name(&methods(surf)[4]), "ack_configure");

        let top = unsafe { &*xdg_toplevel_interface() };
        assert_eq!(top.version, 7);
        assert_eq!(top.method_count, 14);
        assert_eq!(top.event_count, 4);
        assert_eq!(msg_name(&methods(top)[7]), "set_max_size");
        assert_eq!(msg_name(&methods(top)[8]), "set_min_size");
        assert_eq!(msg_name(&events(top)[0]), "configure");
        assert_eq!(msg_name(&events(top)[1]), "close");

        let pos = unsafe { &*xdg_positioner_interface() };
        assert_eq!(pos.method_count, 10);
        assert_eq!(pos.event_count, 0);

        let frac = unsafe { &*fractional_scale_manager_interface() };
        assert_eq!(frac.version, 1);
        assert_eq!(frac.method_count, 2);
        let fs = unsafe { &*fractional_scale_interface() };
        assert_eq!(fs.method_count, 1);
        assert_eq!(fs.event_count, 1);

        let vp = unsafe { &*viewporter_interface() };
        assert_eq!(vp.method_count, 2);
        let v = unsafe { &*viewport_interface() };
        assert_eq!(v.method_count, 3);
        assert_eq!(v.event_count, 0);

        let popup = unsafe { &*xdg_popup_interface() };
        assert_eq!(popup.method_count, 3);
        assert_eq!(popup.event_count, 3);
    }

    #[test]
    fn core_interfaces_resolve() {
        for short in [
            "display",
            "registry",
            "compositor",
            "shm",
            "shm_pool",
            "buffer",
            "surface",
            "seat",
            "pointer",
            "keyboard",
            "output",
            "callback",
        ] {
            assert!(
                core_interface(short).is_some(),
                "missing core interface wl_{short}_interface"
            );
        }
    }

    #[test]
    fn interface_for_global_maps_known_globals() {
        assert!(interface_for_global("wl_compositor").is_some());
        assert!(interface_for_global("xdg_wm_base").is_some());
        assert!(interface_for_global("wp_viewporter").is_some());
        assert!(interface_for_global("not_a_global").is_none());
    }

    #[test]
    fn probe_and_dpi_smoke() {
        // Exercises connect + registry scan + roundtrip + disconnect end to
        // end; a bad FFI layout or listener signature would fault here rather
        // than fail a cleaner assertion. On a headless or X11-only host both
        // calls simply report "no compositor".
        let _p = probe();
        if let Some(dpi) = desktop_dpi_x1000() {
            assert!(
                (48_000..=384_000).contains(&dpi),
                "desktop dpi out of sane range: {dpi}"
            );
        }
    }
}
