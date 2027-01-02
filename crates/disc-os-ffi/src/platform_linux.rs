//! Pure-Rust X11R6 wire-protocol client for Linux desktop surfaces.
//!
//! Speaks X11 directly over Unix domain sockets with zero `dlopen` calls and
//! zero runtime dependency on `libX11`, `libXrandr`, `libgtk-3`, `libcairo`,
//! or `libpangocairo`. Windowing logic lives in `src/linux_platform.rs` and
//! `src/projector_window.rs`.
#![allow(non_snake_case)]

use crate::x11_wire::{
    self, DisplayAddress, KeyboardMap, SetupReply, WireMonitorRecord, WireVisual, XidAllocator,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_long, c_ulong, CStr, CString};
use std::io::{Read, Write};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixStream};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub use crate::x11_wire::{H, P};

extern "C" {
    fn dlopen(n: *const c_char, f: i32) -> P;
    fn dlsym(h: P, n: *const u8) -> P;
}

/// Dynamically open a shared OS runtime library (used by `wayland_client`).
///
/// # Safety
/// Caller must pass a valid shared library name and only invoke resolved symbols
/// with matching C ABI signatures.
pub(crate) unsafe fn library(s: &str) -> P {
    let name = make_cstring(s);
    // SAFETY: `name` is a valid NUL-terminated C string; RTLD_NOW (2) is a valid flag.
    unsafe { dlopen(name.as_ptr(), 2) }
}

/// Resolve a NUL-terminated symbol name from a library handle opened via [`library`].
///
/// # Safety
/// `h` must be a valid handle returned by [`library`] and `n` must be a valid NUL-terminated symbol name.
pub(crate) unsafe fn symbol(h: P, n: *const u8) -> P {
    // SAFETY: `h` was returned by `dlopen` and `n` is NUL-terminated.
    unsafe { dlsym(h, n) }
}

#[derive(Default)]
pub struct Rect {
    pub r: i32,
    pub b: i32,
}

/// The attributes a window is created with, in the layout Xlib uses.
#[repr(C)]
#[derive(Default)]
pub struct XSetWindowAttributes {
    pub background_pixmap: c_ulong,
    pub background_pixel: c_ulong,
    pub border_pixmap: c_ulong,
    pub border_pixel: c_ulong,
    pub bit_gravity: c_int,
    pub win_gravity: c_int,
    pub backing_store: c_int,
    pub backing_planes: c_ulong,
    pub backing_pixel: c_ulong,
    pub save_under: c_int,
    pub event_mask: c_long,
    pub do_not_propagate_mask: c_long,
    pub override_redirect: c_int,
    pub colormap: c_ulong,
    pub cursor: c_ulong,
}

/// ICCCM `XSizeHints` structure matching `<X11/Xutil.h>`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct XSizeHints {
    pub flags: c_long,
    pub x: c_int,
    pub y: c_int,
    pub width: c_int,
    pub height: c_int,
    pub min_width: c_int,
    pub min_height: c_int,
    pub max_width: c_int,
    pub max_height: c_int,
    pub width_inc: c_int,
    pub height_inc: c_int,
    pub min_aspect_x: c_int,
    pub min_aspect_y: c_int,
    pub max_aspect_x: c_int,
    pub max_aspect_y: c_int,
    pub base_width: c_int,
    pub base_height: c_int,
    pub win_gravity: c_int,
}

/// `XSizeHints.flags` bits from `<X11/Xutil.h>`.
pub mod size_hints {
    use std::ffi::c_long;
    pub const US_POSITION: c_long = 1 << 0;
    pub const US_SIZE: c_long = 1 << 1;
    pub const P_POSITION: c_long = 1 << 2;
    pub const P_SIZE: c_long = 1 << 3;
    pub const P_MIN_SIZE: c_long = 1 << 4;
    pub const P_MAX_SIZE: c_long = 1 << 5;
}

/// Xlib-compatible `Visual` layout exposed via `safe_XDefaultVisual`.
#[repr(C)]
#[derive(Clone, Copy)]
struct XVisual {
    ext_data: P,
    visualid: c_ulong,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    bits_per_rgb: c_int,
    map_entries: c_int,
}

impl From<WireVisual> for XVisual {
    fn from(v: WireVisual) -> Self {
        Self {
            ext_data: null_mut(),
            visualid: v.visual_id as c_ulong,
            class: c_int::from(v.class),
            red_mask: v.red_mask as c_ulong,
            green_mask: v.green_mask as c_ulong,
            blue_mask: v.blue_mask as c_ulong,
            bits_per_rgb: c_int::from(v.bits_per_rgb),
            map_entries: c_int::from(v.colormap_entries),
        }
    }
}

/// Xlib-compatible `XImage` header prefix matching `<X11/Xlib.h>`.
#[repr(C)]
struct XImageHeader {
    width: c_int,
    height: c_int,
    xoffset: c_int,
    format: c_int,
    data: *mut u8,
    byte_order: c_int,
    bitmap_unit: c_int,
    bitmap_bit_order: c_int,
    bitmap_pad: c_int,
    depth: c_int,
    bytes_per_line: c_int,
    bits_per_pixel: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
}

#[repr(C)]
struct XImageOwned {
    header: XImageHeader,
    owned_storage: Option<Vec<u8>>,
}

/// Xlib `XConfigureEvent` matching `<X11/Xlib.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct XConfigureEvent {
    event_type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: P,
    event: c_ulong,
    window: c_ulong,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    border_width: c_int,
    above: c_ulong,
    override_redirect: c_int,
}

/// Xlib `XClientMessageEvent` (32-bit format view) matching `<X11/Xlib.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct XClientMessageEvent {
    event_type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: P,
    window: c_ulong,
    message_type: c_ulong,
    format: c_int,
    data_l: [c_long; 5],
}

/// An X11 colour value.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct XColor {
    pub pixel: c_ulong,
    pub red: u16,
    pub green: u16,
    pub blue: u16,
    pub flags: c_char,
    pub pad: c_char,
}

/// The attribute bits of [`XSetWindowAttributes`], in X11 order.
pub mod cw {
    pub const BACK_PIXMAP: u64 = 1 << 0;
    pub const BACK_PIXEL: u64 = 1 << 1;
    pub const BORDER_PIXMAP: u64 = 1 << 2;
    pub const BORDER_PIXEL: u64 = 1 << 3;
    pub const BIT_GRAVITY: u64 = 1 << 4;
    pub const WIN_GRAVITY: u64 = 1 << 5;
    pub const BACKING_STORE: u64 = 1 << 6;
    pub const BACKING_PLANES: u64 = 1 << 7;
    pub const BACKING_PIXEL: u64 = 1 << 8;
    pub const OVERRIDE_REDIRECT: u64 = 1 << 9;
    pub const SAVE_UNDER: u64 = 1 << 10;
    pub const EVENT_MASK: u64 = 1 << 11;
    pub const DONT_PROPAGATE: u64 = 1 << 12;
    pub const COLORMAP: u64 = 1 << 13;
    pub const CURSOR: u64 = 1 << 14;
}

#[derive(Default, Clone, Copy)]
pub struct Msg {
    pub hwnd: H,
    pub id: u32,
    pub wp: usize,
    pub lp: isize,
}

/// The property a window holds, read back from the X server.
pub struct XProperty {
    pub atoms: Vec<H>,
    pub kind: H,
    pub format: i32,
}

/// Raw property bytes read back from an X11 window.
pub struct XRawProperty {
    pub kind: u32,
    pub format: u8,
    pub nitems: u32,
    pub data: Vec<u8>,
}

/// Window attributes returned by `GetWindowAttributes` + `GetGeometry`.
#[derive(Clone, Copy, Debug, Default)]
pub struct XWindowAttributesInfo {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub depth: i32,
    pub class: i32,
    pub map_state: i32,
    pub override_redirect: bool,
}

/// Cursor image returned by pure-Rust XFIXES `GetCursorImage`.
#[derive(Clone, Debug)]
pub struct XCursorImage {
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
    pub xhot: u16,
    pub yhot: u16,
    pub pixels: Vec<u32>,
}

/// Re-exported RandR monitor record for pure-Rust monitor enumeration.
pub type XMonitorRecord = WireMonitorRecord;

static X11_LAST_ERROR: AtomicBool = AtomicBool::new(false);
static LOCAL_CLIPBOARD: Mutex<String> = Mutex::new(String::new());

/// Live pure-Rust X11 connection state behind the opaque `P` handle.
struct X11Connection {
    stream: UnixStream,
    setup: SetupReply,
    xids: XidAllocator,
    seq: u16,
    default_gcs: Vec<u32>,
    visuals: Box<[XVisual]>,
    cursor_font: Option<u32>,
    atoms: HashMap<String, u32>,
    keymap: KeyboardMap,
    randr_opcode: Option<u8>,
    xfixes_opcode: Option<u8>,
    composite_opcode: Option<u8>,
    events: VecDeque<[u8; 32]>,
    clipboard_owner: Option<u32>,
    clipboard_text: String,
    clipboard_atom: u32,
    utf8_atom: u32,
    targets_atom: u32,
    string_atom: u32,
}

struct X11Handle {
    conn: Mutex<X11Connection>,
    /// Pointer to heap-stable `visuals` array owned by `X11Handle`.
    visuals: Box<[XVisual]>,
}

fn read_hostname() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .or_else(|_| std::fs::read_to_string("/etc/hostname"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn load_xauthority_cookie(display_num: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let path = std::env::var("XAUTHORITY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|home| format!("{home}/.Xauthority"))
        })?;
    let bytes = std::fs::read(path).ok()?;
    let host = read_hostname();
    x11_wire::parse_xauthority(&bytes, display_num, host.as_deref())
}

fn connect_unix_socket(addr: &DisplayAddress) -> Option<UnixStream> {
    if let Ok(stream) = UnixStream::connect(&addr.socket_path) {
        return Some(stream);
    }
    // Support Unix socket paths longer than Linux's 107-byte sun_path limit
    // (for example redirected X11 sockets under nested worktree TMPDIRs) via
    // `/proc/self/fd/<dirfd>/<name>`.
    if addr.socket_path.len() >= 100 {
        use std::os::unix::io::AsRawFd;
        let path = std::path::Path::new(&addr.socket_path);
        if let (Some(parent), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
            if let Ok(dir) = std::fs::File::open(parent) {
                let proc_path = format!("/proc/self/fd/{}/{name}", dir.as_raw_fd());
                if let Ok(stream) = UnixStream::connect(&proc_path) {
                    return Some(stream);
                }
            }
        }
    }
    if let Some(ref abs) = addr.abstract_name {
        if let Ok(sock_addr) = SocketAddr::from_abstract_name(abs.as_bytes()) {
            if let Ok(stream) = UnixStream::connect_addr(&sock_addr) {
                return Some(stream);
            }
        }
    }
    None
}

/// Reuse the existing 5-second X11 handshake socket timeout for synchronous
/// request/reply round-trips so a stalled X11 server cannot block probe calls
/// indefinitely, while keeping blocking event reads (`XNextEvent`) unbounded.
const X11_SYNC_TIMEOUT: Duration = Duration::from_secs(5);

fn try_handshake(
    addr: &DisplayAddress,
    auth: Option<&(Vec<u8>, Vec<u8>)>,
) -> Option<(UnixStream, SetupReply)> {
    let mut stream = connect_unix_socket(addr)?;
    let _ = stream.set_read_timeout(Some(X11_SYNC_TIMEOUT));
    let _ = stream.set_write_timeout(Some(X11_SYNC_TIMEOUT));
    let req = match auth {
        Some((name, data)) => x11_wire::encode_setup_request(name, data),
        None => x11_wire::encode_setup_request(&[], &[]),
    };
    stream.write_all(&req).ok()?;
    stream.flush().ok()?;
    let mut header = [0u8; 8];
    stream.read_exact(&mut header).ok()?;
    let extra_words = u16::from_le_bytes([header[6], header[7]]) as usize;
    let mut body = vec![0u8; extra_words * 4];
    if !body.is_empty() {
        stream.read_exact(&mut body).ok()?;
    }
    let setup = x11_wire::parse_setup_reply(&header, &body, addr.screen).ok()?;
    let _ = stream.set_read_timeout(None);
    let _ = stream.set_write_timeout(None);
    Some((stream, setup))
}

impl X11Connection {
    fn open(display_name: Option<&str>) -> Option<Self> {
        let raw = match display_name {
            Some(s) if !s.trim().is_empty() => s.to_owned(),
            _ => std::env::var("DISPLAY").ok()?,
        };
        let addr = DisplayAddress::parse(&raw)?;
        let cookie = load_xauthority_cookie(&addr.display_num);
        let (stream, setup) = cookie
            .as_ref()
            .and_then(|c| try_handshake(&addr, Some(c)))
            .or_else(|| try_handshake(&addr, None))?;

        let xids = XidAllocator::new(setup.resource_id_base, setup.resource_id_mask);
        let visuals: Box<[XVisual]> = setup
            .screens
            .iter()
            .map(|sc| XVisual::from(sc.root_visual))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut default_gcs = Vec::with_capacity(setup.screens.len());
        let mut conn = Self {
            stream,
            setup,
            xids,
            seq: 0,
            default_gcs: Vec::new(),
            visuals,
            cursor_font: None,
            atoms: HashMap::new(),
            keymap: KeyboardMap::default(),
            randr_opcode: None,
            xfixes_opcode: None,
            composite_opcode: None,
            events: VecDeque::new(),
            clipboard_owner: None,
            clipboard_text: String::new(),
            clipboard_atom: 0,
            utf8_atom: 0,
            targets_atom: 0,
            string_atom: 31, // XA_STRING
        };
        let roots: Vec<u32> = conn.setup.screens.iter().map(|s| s.root).collect();
        for root in roots {
            let gc = conn.xids.next_id();
            let req = x11_wire::encode_create_gc(gc, root, 0, &[]);
            let _ = conn.send(&req);
            default_gcs.push(gc);
        }
        conn.default_gcs = default_gcs;
        conn.load_keyboard_mapping();
        conn.randr_opcode = conn.query_extension("RANDR");
        if let Some(op) = conn.query_extension("XFIXES") {
            let mut qv = [0u8; 12];
            qv[0] = op;
            qv[1] = 0; // XFixesQueryVersion
            qv[2..4].copy_from_slice(&3u16.to_le_bytes());
            qv[4..8].copy_from_slice(&4u32.to_le_bytes());
            qv[8..12].copy_from_slice(&0u32.to_le_bytes());
            if conn.round_trip(&qv).is_ok() {
                conn.xfixes_opcode = Some(op);
            }
        }
        if let Some(op) = conn.query_extension("Composite") {
            let mut qv = [0u8; 12];
            qv[0] = op;
            qv[1] = 0; // CompositeQueryVersion
            qv[2..4].copy_from_slice(&3u16.to_le_bytes());
            qv[4..8].copy_from_slice(&0u32.to_le_bytes());
            qv[8..12].copy_from_slice(&4u32.to_le_bytes());
            if conn.round_trip(&qv).is_ok() {
                conn.composite_opcode = Some(op);
            }
        }
        let _ = conn.flush();
        Some(conn)
    }

    fn send(&mut self, packet: &[u8]) -> Result<u16, ()> {
        self.stream.write_all(packet).map_err(|_| ())?;
        self.seq = self.seq.wrapping_add(1);
        Ok(self.seq)
    }

    fn flush(&mut self) -> Result<(), ()> {
        self.stream.flush().map_err(|_| ())
    }

    fn handle_selection_request(&mut self, pkt: &[u8; 32]) {
        let time = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
        let requestor = u32::from_le_bytes([pkt[12], pkt[13], pkt[14], pkt[15]]);
        let selection = u32::from_le_bytes([pkt[16], pkt[17], pkt[18], pkt[19]]);
        let target = u32::from_le_bytes([pkt[20], pkt[21], pkt[22], pkt[23]]);
        let property = u32::from_le_bytes([pkt[24], pkt[25], pkt[26], pkt[27]]);
        let dest_prop = if property == 0 { target } else { property };

        let mut reply_prop = 0u32;
        if selection == self.clipboard_atom && self.clipboard_owner.is_some() {
            if target == self.targets_atom && self.targets_atom != 0 {
                let mut atoms = Vec::with_capacity(12);
                atoms.extend_from_slice(&self.targets_atom.to_le_bytes());
                if self.utf8_atom != 0 {
                    atoms.extend_from_slice(&self.utf8_atom.to_le_bytes());
                }
                atoms.extend_from_slice(&self.string_atom.to_le_bytes());
                let req = x11_wire::encode_change_property(0, requestor, dest_prop, 4, 32, &atoms);
                let _ = self.send(&req);
                reply_prop = dest_prop;
            } else if target == self.utf8_atom || target == self.string_atom {
                let bytes = self.clipboard_text.as_bytes().to_vec();
                let req =
                    x11_wire::encode_change_property(0, requestor, dest_prop, target, 8, &bytes);
                let _ = self.send(&req);
                reply_prop = dest_prop;
            }
        }
        let ev = x11_wire::encode_selection_notify_event(
            time, requestor, selection, target, reply_prop,
        );
        let send = x11_wire::encode_send_event(false, requestor, 0, &ev);
        let _ = self.send(&send);
        let _ = self.flush();
    }

    fn read_packet(&mut self) -> Result<[u8; 32], ()> {
        let mut pkt = [0u8; 32];
        self.stream.read_exact(&mut pkt).map_err(|_| ())?;
        Ok(pkt)
    }

    fn round_trip(&mut self, req: &[u8]) -> Result<([u8; 32], Vec<u8>), u8> {
        self.round_trip_with_timeout(req, X11_SYNC_TIMEOUT)
    }

    fn round_trip_with_timeout(
        &mut self,
        req: &[u8],
        timeout: Duration,
    ) -> Result<([u8; 32], Vec<u8>), u8> {
        let prev_read = self.stream.read_timeout().ok().flatten();
        let prev_write = self.stream.write_timeout().ok().flatten();
        let _ = self.stream.set_read_timeout(Some(timeout));
        let _ = self.stream.set_write_timeout(Some(timeout));
        let result = self.round_trip_inner(req);
        let _ = self.stream.set_read_timeout(prev_read);
        let _ = self.stream.set_write_timeout(prev_write);
        result
    }

    fn round_trip_inner(&mut self, req: &[u8]) -> Result<([u8; 32], Vec<u8>), u8> {
        let target_seq = self.send(req).map_err(|_| 0u8)?;
        self.flush().map_err(|_| 0u8)?;
        loop {
            let pkt = self.read_packet().map_err(|_| 0u8)?;
            match pkt[0] {
                0 => {
                    // Error packet
                    let err_code = pkt[1];
                    let err_seq = u16::from_le_bytes([pkt[2], pkt[3]]);
                    X11_LAST_ERROR.store(true, Ordering::SeqCst);
                    if err_seq == target_seq {
                        return Err(err_code);
                    }
                }
                1 => {
                    // Reply packet
                    let rep_seq = u16::from_le_bytes([pkt[2], pkt[3]]);
                    let extra_words =
                        u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
                    let mut extra = vec![0u8; extra_words.saturating_mul(4)];
                    if !extra.is_empty() {
                        self.stream.read_exact(&mut extra).map_err(|_| 0u8)?;
                    }
                    if rep_seq == target_seq {
                        return Ok((pkt, extra));
                    }
                }
                code => {
                    if (code & 0x7f) == 30 {
                        self.handle_selection_request(&pkt);
                    } else {
                        self.events.push_back(pkt);
                    }
                }
            }
        }
    }

    fn sync(&mut self, discard: bool) {
        let req = x11_wire::encode_get_input_focus();
        let _ = self.round_trip(&req);
        if discard {
            self.events.clear();
        }
    }

    fn drain_nonblocking(&mut self) {
        let _ = self.flush();
        if self.stream.set_nonblocking(true).is_err() {
            return;
        }
        loop {
            let mut pkt = [0u8; 32];
            match self.stream.read(&mut pkt[..1]) {
                Ok(1) => {
                    let _ = self.stream.set_nonblocking(false);
                    if self.stream.read_exact(&mut pkt[1..]).is_err() {
                        break;
                    }
                    match pkt[0] {
                        0 => {
                            X11_LAST_ERROR.store(true, Ordering::SeqCst);
                        }
                        1 => {
                            let extra_words =
                                u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
                            let mut discard = vec![0u8; extra_words.saturating_mul(4)];
                            if !discard.is_empty() {
                                let _ = self.stream.read_exact(&mut discard);
                            }
                        }
                        code => {
                            if (code & 0x7f) == 30 {
                                self.handle_selection_request(&pkt);
                            } else {
                                self.events.push_back(pkt);
                            }
                        }
                    }
                    if self.stream.set_nonblocking(true).is_err() {
                        break;
                    }
                }
                _ => break,
            }
        }
        let _ = self.stream.set_nonblocking(false);
    }

    fn intern_atom(&mut self, name: &str, only_if_exists: bool) -> u32 {
        if let Some(&atom) = self.atoms.get(name) {
            return atom;
        }
        let req = x11_wire::encode_intern_atom(only_if_exists, name.as_bytes());
        if let Ok((rep, _)) = self.round_trip(&req) {
            let atom = u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]);
            if atom != 0 {
                self.atoms.insert(name.to_owned(), atom);
            }
            atom
        } else {
            0
        }
    }

    fn get_atom_name(&mut self, atom: u32) -> Option<String> {
        if atom == 0 {
            return None;
        }
        let req = x11_wire::encode_simple_u32_req(17, 0, atom);
        let (rep, extra) = self.round_trip(&req).ok()?;
        let len = usize::from(u16::from_le_bytes([rep[8], rep[9]])).min(extra.len());
        Some(String::from_utf8_lossy(&extra[..len]).into_owned())
    }

    fn query_extension(&mut self, name: &str) -> Option<u8> {
        let req = x11_wire::encode_query_extension(name.as_bytes());
        let (rep, _) = self.round_trip(&req).ok()?;
        if rep[8] != 0 {
            Some(rep[9])
        } else {
            None
        }
    }

    fn load_keyboard_mapping(&mut self) {
        let min = self.setup.min_keycode;
        let max = self.setup.max_keycode;
        if max < min {
            return;
        }
        let count = max.saturating_sub(min).saturating_add(1);
        let req = x11_wire::encode_get_keyboard_mapping(min, count);
        if let Ok((rep, extra)) = self.round_trip(&req) {
            let per = usize::from(rep[1]);
            if per > 0 {
                let mut keysyms = Vec::with_capacity(extra.len() / 4);
                for chunk in extra.chunks_exact(4) {
                    keysyms.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                self.keymap = KeyboardMap {
                    min_keycode: min,
                    keysyms_per_keycode: per,
                    keysyms,
                };
            }
        }
    }

    fn screen(&self, index: i32) -> &x11_wire::WireScreen {
        let idx = if index < 0 {
            self.setup.default_screen
        } else {
            (index as usize).min(self.setup.screens.len().saturating_sub(1))
        };
        &self.setup.screens[idx]
    }
}

fn with_conn<R>(d: P, f: impl FnOnce(&mut X11Connection) -> R) -> Option<R> {
    if d.is_null() {
        return None;
    }
    // SAFETY: `d` is a live `X11Handle` pointer allocated by `safe_XOpenDisplay`
    // and freed only by `safe_XCloseDisplay`.
    let handle = unsafe { &*(d as *const X11Handle) };
    let mut guard = handle.conn.lock().unwrap_or_else(|e| e.into_inner());
    Some(f(&mut guard))
}

pub fn make_cstring(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap()
}

/// Thread support is built into the pure-Rust connection mutex.
pub fn init_threads() {}

pub fn safe_XInitThreads() -> i32 {
    1
}

pub fn safe_XOpenDisplay(name: P) -> P {
    let display_name = if name.is_null() {
        None
    } else {
        // SAFETY: callers pass a NUL-terminated C string or null.
        unsafe { CStr::from_ptr(name as *const c_char) }
            .to_str()
            .ok()
    };
    let Some(conn) = X11Connection::open(display_name) else {
        return null_mut();
    };
    let visuals = conn.visuals.clone();
    let handle = Box::new(X11Handle {
        conn: Mutex::new(conn),
        visuals,
    });
    Box::into_raw(handle) as P
}

pub fn safe_XCloseDisplay(d: P) -> i32 {
    if d.is_null() {
        return 0;
    }
    // SAFETY: `d` was created via `Box::into_raw` in `safe_XOpenDisplay` and is
    // reclaimed exactly once here.
    let _boxed: Box<X11Handle> = unsafe { Box::from_raw(d as *mut X11Handle) };
    0
}

pub fn safe_XDefaultScreen(d: P) -> i32 {
    with_conn(d, |c| c.setup.default_screen as i32).unwrap_or(0)
}

pub fn safe_XDefaultRootWindow(d: P) -> H {
    with_conn(d, |c| c.screen(c.setup.default_screen as i32).root as H).unwrap_or(0)
}

pub fn safe_XDefaultVisual(d: P, s: i32) -> P {
    if d.is_null() {
        return null_mut();
    }
    // SAFETY: `d` is a live `X11Handle` and `handle.visuals` lives until `safe_XCloseDisplay`.
    let handle = unsafe { &*(d as *const X11Handle) };
    if handle.visuals.is_empty() {
        return null_mut();
    }
    let idx = (s.max(0) as usize).min(handle.visuals.len() - 1);
    (&handle.visuals[idx] as *const XVisual) as P
}

pub fn safe_XDefaultDepth(d: P, s: i32) -> i32 {
    with_conn(d, |c| i32::from(c.screen(s).root_depth)).unwrap_or(24)
}

pub fn safe_XDefaultGC(d: P, s: i32) -> P {
    with_conn(d, |c| {
        let idx = (s.max(0) as usize).min(c.default_gcs.len().saturating_sub(1));
        c.default_gcs.get(idx).copied().unwrap_or(0) as usize as P
    })
    .unwrap_or(null_mut())
}

pub fn safe_XDisplayWidth(d: P, s: i32) -> i32 {
    with_conn(d, |c| i32::from(c.screen(s).width_in_pixels)).unwrap_or(0)
}

pub fn safe_XDisplayHeight(d: P, s: i32) -> i32 {
    with_conn(d, |c| i32::from(c.screen(s).height_in_pixels)).unwrap_or(0)
}

pub fn safe_XCreateSimpleWindow(
    d: P,
    parent: H,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    b: u32,
    bc: usize,
    bg: usize,
) -> H {
    with_conn(d, |c| {
        let wid = c.xids.next_id();
        let mask = (cw::BACK_PIXEL | cw::BORDER_PIXEL) as u32;
        let values = [bg as u32, bc as u32];
        let req = x11_wire::encode_create_window(
            0, // CopyFromParent
            wid,
            parent as u32,
            x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            w.clamp(1, u16::MAX as u32) as u16,
            h.clamp(1, u16::MAX as u32) as u16,
            b.min(u16::MAX as u32) as u16,
            0, // CopyFromParent
            0, // CopyFromParent
            mask,
            &values,
        );
        let _ = c.send(&req);
        wid as H
    })
    .unwrap_or(0)
}

pub fn safe_XCreateWindow(
    d: P,
    parent: H,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    b: u32,
    depth: i32,
    class: i32,
    visual: P,
    valuemask: u64,
    attributes: *const XSetWindowAttributes,
) -> H {
    with_conn(d, |c| {
        let wid = c.xids.next_id();
        let visual_id = if visual.is_null() {
            0u32
        } else {
            // SAFETY: visual is a valid XVisual pointer returned by safe_XDefaultVisual.
            unsafe { (*(visual as *const XVisual)).visualid as u32 }
        };
        let mut mask = 0u32;
        let mut values = Vec::new();
        if !attributes.is_null() {
            // SAFETY: caller passes a valid XSetWindowAttributes pointer matching valuemask.
            let a = unsafe { &*attributes };
            let push = |bit: u64, val: u32, m: &mut u32, v: &mut Vec<u32>| {
                if (valuemask & bit) != 0 {
                    *m |= bit as u32;
                    v.push(val);
                }
            };
            push(cw::BACK_PIXMAP, a.background_pixmap as u32, &mut mask, &mut values);
            push(cw::BACK_PIXEL, a.background_pixel as u32, &mut mask, &mut values);
            push(cw::BORDER_PIXMAP, a.border_pixmap as u32, &mut mask, &mut values);
            push(cw::BORDER_PIXEL, a.border_pixel as u32, &mut mask, &mut values);
            push(cw::BIT_GRAVITY, a.bit_gravity as u32, &mut mask, &mut values);
            push(cw::WIN_GRAVITY, a.win_gravity as u32, &mut mask, &mut values);
            push(cw::BACKING_STORE, a.backing_store as u32, &mut mask, &mut values);
            push(cw::BACKING_PLANES, a.backing_planes as u32, &mut mask, &mut values);
            push(cw::BACKING_PIXEL, a.backing_pixel as u32, &mut mask, &mut values);
            push(cw::OVERRIDE_REDIRECT, a.override_redirect as u32, &mut mask, &mut values);
            push(cw::SAVE_UNDER, a.save_under as u32, &mut mask, &mut values);
            push(cw::EVENT_MASK, a.event_mask as u32, &mut mask, &mut values);
            push(cw::DONT_PROPAGATE, a.do_not_propagate_mask as u32, &mut mask, &mut values);
            push(cw::COLORMAP, a.colormap as u32, &mut mask, &mut values);
            push(cw::CURSOR, a.cursor as u32, &mut mask, &mut values);
        }
        let req = x11_wire::encode_create_window(
            depth.clamp(0, 255) as u8,
            wid,
            parent as u32,
            x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            w.clamp(1, u16::MAX as u32) as u16,
            h.clamp(1, u16::MAX as u32) as u16,
            b.min(u16::MAX as u32) as u16,
            class.clamp(0, 2) as u16,
            visual_id,
            mask,
            &values,
        );
        let _ = c.send(&req);
        wid as H
    })
    .unwrap_or(0)
}

fn write_size_hints(d: P, w: H, hints: &XSizeHints) -> i32 {
    // ICCCM WM_NORMAL_HINTS (atom 40), type WM_SIZE_HINTS (atom 41), 18 x u32.
    let words: [u32; 18] = [
        hints.flags as u32,
        hints.x as u32,
        hints.y as u32,
        hints.width as u32,
        hints.height as u32,
        hints.min_width as u32,
        hints.min_height as u32,
        hints.max_width as u32,
        hints.max_height as u32,
        hints.width_inc as u32,
        hints.height_inc as u32,
        hints.min_aspect_x as u32,
        hints.min_aspect_y as u32,
        hints.max_aspect_x as u32,
        hints.max_aspect_y as u32,
        hints.base_width as u32,
        hints.base_height as u32,
        hints.win_gravity as u32,
    ];
    let mut bytes = Vec::with_capacity(72);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    with_conn(d, |c| {
        let req = x11_wire::encode_change_property(0, w as u32, 40, 41, 32, &bytes);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XSetWMNormalHints(d: P, w: H, hints: *const i32) -> i32 {
    if hints.is_null() {
        return 0;
    }
    // SAFETY: callers pass an LP64 XSizeHints-sized [i32; 20] buffer.
    let parsed = unsafe { &*(hints as *const XSizeHints) };
    write_size_hints(d, w, parsed)
}

pub fn safe_XSetWMSizeHints(d: P, w: H, hints: &XSizeHints) -> i32 {
    write_size_hints(d, w, hints)
}

pub fn safe_XMoveWindow(d: P, w: H, x: i32, y: i32) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_configure_window(w as u32, 0x0003, &[x as u32, y as u32]);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XResizeWindow(d: P, w: H, width: u32, height: u32) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_configure_window(
            w as u32,
            0x000C,
            &[width.max(1), height.max(1)],
        );
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XRaiseWindow(d: P, w: H) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_configure_window(w as u32, 0x0040, &[0]); // StackMode::Above
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

/// Reset the server's idle timer and restore the visible root drawable.
pub fn reset_screen_saver(d: P) -> bool {
    with_conn(d, |c| {
        // Core ForceScreenSaver, mode Reset, one four-byte request unit.
        if c.send(&[115, 0, 1, 0]).is_err() {
            return false;
        }
        c.sync(false);
        true
    }).unwrap_or(false)
}

pub fn safe_XSync(d: P, discard: i32) -> i32 {
    with_conn(d, |c| {
        c.sync(discard != 0);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XFlush(d: P) -> i32 {
    with_conn(d, |c| {
        let _ = c.flush();
        1
    })
    .unwrap_or(0)
}

pub fn visual_rgb_masks(visual: P) -> (u64, u64, u64) {
    if visual.is_null() {
        return (0x00ff_0000, 0x0000_ff00, 0x0000_00ff);
    }
    // SAFETY: visual is a valid XVisual pointer returned by safe_XDefaultVisual.
    let v = unsafe { &*(visual as *const XVisual) };
    if v.red_mask == 0 && v.green_mask == 0 && v.blue_mask == 0 {
        (0x00ff_0000, 0x0000_ff00, 0x0000_00ff)
    } else {
        (v.red_mask as u64, v.green_mask as u64, v.blue_mask as u64)
    }
}

pub fn xconfigure_event_geometry(event: &[i64; 24]) -> (i32, i32, i32, i32) {
    // SAFETY: XConfigureEvent is smaller than [i64; 24] and matches our wire_event_to_xevent output.
    let ev = unsafe { &*(event.as_ptr() as *const XConfigureEvent) };
    (ev.x, ev.y, ev.width, ev.height)
}

pub fn xclient_message_atom0(event: &[i64; 24]) -> H {
    // SAFETY: XClientMessageEvent is smaller than [i64; 24] and matches our wire_event_to_xevent output.
    let ev = unsafe { &*(event.as_ptr() as *const XClientMessageEvent) };
    ev.data_l[0] as H
}

pub fn safe_XStoreName(d: P, w: H, name: *const c_char) -> i32 {
    if name.is_null() {
        return 0;
    }
    // SAFETY: caller passes a NUL-terminated C string.
    let bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
    with_conn(d, |c| {
        // WM_NAME (atom 39), STRING (atom 31), format 8
        let req = x11_wire::encode_change_property(0, w as u32, 39, 31, 8, bytes);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XSelectInput(d: P, w: H, bits: H) -> i32 {
    with_conn(d, |c| {
        let req =
            x11_wire::encode_change_window_attributes(w as u32, cw::EVENT_MASK as u32, &[bits as u32]);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XChangeProperty(
    d: P,
    w: H,
    property: H,
    prop_type: H,
    format: i32,
    mode: i32,
    data: *const u8,
    nelements: i32,
) -> i32 {
    if nelements < 0 || (nelements > 0 && data.is_null()) {
        return 0;
    }
    let count = nelements as usize;
    let payload: Vec<u8> = match format {
        8 => {
            // SAFETY: caller supplies at least `count` readable bytes.
            unsafe { std::slice::from_raw_parts(data, count) }.to_vec()
        }
        16 => {
            // SAFETY: caller supplies at least `count * 2` readable bytes.
            unsafe { std::slice::from_raw_parts(data, count * 2) }.to_vec()
        }
        32 => {
            // Xlib callers pass `c_ulong` (64-bit on LP64) elements for format 32;
            // the X11 wire protocol carries 32-bit little-endian values.
            // SAFETY: caller supplies at least `count` `c_ulong` elements.
            let longs = unsafe { std::slice::from_raw_parts(data as *const c_ulong, count) };
            let mut out = Vec::with_capacity(count * 4);
            for &val in longs {
                out.extend_from_slice(&(val as u32).to_le_bytes());
            }
            out
        }
        _ => return 0,
    };
    with_conn(d, |c| {
        let req = x11_wire::encode_change_property(
            mode as u8,
            w as u32,
            property as u32,
            prop_type as u32,
            format as u8,
            &payload,
        );
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XInternAtom(d: P, name: *const c_char, only: i32) -> H {
    if name.is_null() {
        return 0;
    }
    // SAFETY: caller passes a NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    with_conn(d, |c| c.intern_atom(&s, only != 0) as H).unwrap_or(0)
}

pub fn safe_XGetAtomName(d: P, atom: u32) -> Option<String> {
    with_conn(d, |c| c.get_atom_name(atom)).flatten()
}

pub fn safe_XSetWMProtocols(d: P, w: H, a: *mut H, n: i32) -> i32 {
    if a.is_null() || n <= 0 {
        return 0;
    }
    let prop = safe_XInternAtom(d, c"WM_PROTOCOLS".as_ptr(), 0);
    if prop == 0 {
        return 0;
    }
    // SAFETY: caller provides `n` valid atom handles at `a`.
    let atoms = unsafe { std::slice::from_raw_parts(a, n as usize) };
    let mut bytes = Vec::with_capacity(atoms.len() * 4);
    for &atom in atoms {
        bytes.extend_from_slice(&(atom as u32).to_le_bytes());
    }
    with_conn(d, |c| {
        // XA_ATOM = 4
        let req = x11_wire::encode_change_property(0, w as u32, prop as u32, 4, 32, &bytes);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XMapWindow(d: P, w: H) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_simple_u32_req(8, 0, w as u32);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XDestroyWindow(d: P, w: H) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_simple_u32_req(4, 0, w as u32);
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XCreateFontCursor(d: P, shape: u32) -> H {
    with_conn(d, |c| {
        let font = match c.cursor_font {
            Some(f) => f,
            None => {
                let fid = c.xids.next_id();
                let req = x11_wire::encode_open_font(fid, b"cursor");
                let _ = c.send(&req);
                c.cursor_font = Some(fid);
                fid
            }
        };
        let cid = c.xids.next_id();
        let ch = shape as u16;
        let req = x11_wire::encode_create_glyph_cursor(
            cid,
            font,
            font,
            ch,
            ch.saturating_add(1),
            (0, 0, 0),
            (65535, 65535, 65535),
        );
        let _ = c.send(&req);
        cid as H
    })
    .unwrap_or(0)
}

pub fn safe_XDefineCursor(d: P, w: H, cursor: H) -> i32 {
    with_conn(d, |c| {
        let req = x11_wire::encode_change_window_attributes(
            w as u32,
            cw::CURSOR as u32,
            &[cursor as u32],
        );
        let _ = c.send(&req);
        1
    })
    .unwrap_or(0)
}

pub fn safe_XCreateBlankCursor(d: P, drawable: H) -> H {
    with_conn(d, |c| {
        let pid = c.xids.next_id();
        let gc = c.xids.next_id();
        let cid = c.xids.next_id();
        let _ = c.send(&x11_wire::encode_create_pixmap(1, pid, drawable as u32, 1, 1));
        let _ = c.send(&x11_wire::encode_create_gc(gc, pid, 0, &[]));
        // XYBitmap = 0, depth = 1, 1 byte of zeroed bitmap data.
        let _ = c.send(&x11_wire::encode_put_image(0, pid, gc, 1, 1, 0, 0, 0, 1, &[0u8]));
        let _ = c.send(&x11_wire::encode_create_cursor(
            cid,
            pid,
            pid,
            (0, 0, 0),
            (0, 0, 0),
            0,
            0,
        ));
        let _ = c.send(&x11_wire::encode_simple_u32_req(60, 0, gc)); // FreeGC
        let _ = c.send(&x11_wire::encode_simple_u32_req(54, 0, pid)); // FreePixmap
        cid as H
    })
    .unwrap_or(0)
}

pub fn safe_XFreeCursor(d: P, c: H) -> i32 {
    with_conn(d, |conn| {
        let _ = conn.send(&x11_wire::encode_simple_u32_req(95, 0, c as u32));
        1
    })
    .unwrap_or(0)
}

pub fn safe_XCreateColormap(d: P, w: H, visual: P, alloc: i32) -> H {
    let visual_id = if visual.is_null() {
        0u32
    } else {
        // SAFETY: visual is a valid XVisual pointer returned by safe_XDefaultVisual.
        unsafe { (*(visual as *const XVisual)).visualid as u32 }
    };
    with_conn(d, |c| {
        let mid = c.xids.next_id();
        let req = x11_wire::encode_create_colormap(alloc as u8, mid, w as u32, visual_id);
        let _ = c.send(&req);
        mid as H
    })
    .unwrap_or(0)
}

pub fn safe_XFreeColormap(d: P, cmap: H) -> i32 {
    with_conn(d, |c| {
        let _ = c.send(&x11_wire::encode_simple_u32_req(79, 0, cmap as u32));
        1
    })
    .unwrap_or(0)
}

pub fn safe_XPending(d: P) -> i32 {
    with_conn(d, |c| {
        c.drain_nonblocking();
        c.events.len() as i32
    })
    .unwrap_or(0)
}

pub fn safe_XNextEvent(d: P, e: *mut i64) -> i32 {
    if e.is_null() {
        return 0;
    }
    let raw = with_conn(d, |c| {
        if let Some(ev) = c.events.pop_front() {
            return Some(ev);
        }
        let _ = c.flush();
        loop {
            let Ok(pkt) = c.read_packet() else {
                return None;
            };
            match pkt[0] {
                0 => {
                    X11_LAST_ERROR.store(true, Ordering::SeqCst);
                }
                1 => {
                    let extra_words =
                        u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) as usize;
                    let mut discard = vec![0u8; extra_words.saturating_mul(4)];
                    if !discard.is_empty() {
                        let _ = c.stream.read_exact(&mut discard);
                    }
                }
                code => {
                    if (code & 0x7f) == 30 {
                        c.handle_selection_request(&pkt);
                    } else {
                        return Some(pkt);
                    }
                }
            }
        }
    })
    .flatten();
    if let Some(pkt) = raw {
        let converted = x11_wire::wire_event_to_xevent(&pkt, d);
        // SAFETY: caller provides a 24-element `i64` event buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(converted.as_ptr(), e, 24);
        }
        0
    } else {
        -1
    }
}

pub fn safe_XLookupString(
    e: *mut i64,
    s: *mut u8,
    n: i32,
    sym: *mut H,
    _compose: P,
) -> i32 {
    if e.is_null() {
        return 0;
    }
    // SAFETY: caller passes a 24-element XEvent buffer populated by safe_XNextEvent.
    let ev = unsafe { std::slice::from_raw_parts(e, 24) };
    let display = ev[3] as usize as P;
    let state = (ev[10] & 0xffff_ffff) as u32;
    let keycode = ((ev[10] as u64) >> 32) as u8;
    let keysym = with_conn(display, |c| c.keymap.lookup_keysym(keycode, state)).unwrap_or(0);
    if !sym.is_null() {
        // SAFETY: caller provides a valid writable `H` slot.
        unsafe { *sym = keysym as H };
    }
    let bytes = x11_wire::keysym_to_bytes(keysym, state);
    if s.is_null() || n <= 0 || bytes.is_empty() {
        return 0;
    }
    let count = bytes.len().min(n as usize);
    // SAFETY: caller provides at least `n` writable bytes at `s`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), s, count);
    }
    count as i32
}

pub fn safe_XGetGeometry(
    d: P,
    w: H,
    r: *mut H,
    x: *mut i32,
    y: *mut i32,
    a: *mut i32,
    b: *mut i32,
    bw: *mut i32,
    depth: *mut i32,
) -> i32 {
    let req = x11_wire::encode_simple_u32_req(14, 0, w as u32);
    let Some(Ok((rep, _))) = with_conn(d, |c| c.round_trip(&req)) else {
        return 0;
    };
    let d_val = i32::from(rep[1]);
    let root = u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]) as H;
    let gx = i32::from(i16::from_le_bytes([rep[12], rep[13]]));
    let gy = i32::from(i16::from_le_bytes([rep[14], rep[15]]));
    let gw = i32::from(u16::from_le_bytes([rep[16], rep[17]]));
    let gh = i32::from(u16::from_le_bytes([rep[18], rep[19]]));
    let gbw = i32::from(u16::from_le_bytes([rep[20], rep[21]]));
    // SAFETY: each out pointer is null-checked before writing.
    unsafe {
        if !r.is_null() { *r = root; }
        if !x.is_null() { *x = gx; }
        if !y.is_null() { *y = gy; }
        if !a.is_null() { *a = gw; }
        if !b.is_null() { *b = gh; }
        if !bw.is_null() { *bw = gbw; }
        if !depth.is_null() { *depth = d_val; }
    }
    1
}

pub fn safe_XCreateImage(
    _d: P,
    vis: P,
    depth: u32,
    format: i32,
    offset: i32,
    data: P,
    w: u32,
    h: u32,
    pad: i32,
    line: i32,
) -> P {
    let (rm, gm, bm) = visual_rgb_masks(vis);
    let bpl = if line > 0 { line } else { (w * 4) as i32 };
    let owned = Box::new(XImageOwned {
        header: XImageHeader {
            width: w as c_int,
            height: h as c_int,
            xoffset: offset as c_int,
            format: format as c_int,
            data: data as *mut u8,
            byte_order: 0, // LSBFirst
            bitmap_unit: pad as c_int,
            bitmap_bit_order: 0,
            bitmap_pad: pad as c_int,
            depth: depth as c_int,
            bytes_per_line: bpl as c_int,
            bits_per_pixel: 32,
            red_mask: rm as c_ulong,
            green_mask: gm as c_ulong,
            blue_mask: bm as c_ulong,
        },
        owned_storage: None,
    });
    Box::into_raw(owned) as P
}

pub fn safe_XPutImage(
    d: P,
    w: H,
    gc: P,
    im: P,
    src_x: i32,
    src_y: i32,
    dst_x: i32,
    dst_y: i32,
    width: u32,
    height: u32,
) -> i32 {
    if d.is_null() || im.is_null() || width == 0 || height == 0 {
        return 0;
    }
    // SAFETY: `im` is a live `XImageOwned` created by `safe_XCreateImage`.
    let hdr = unsafe { &(*(im as *const XImageOwned)).header };
    if hdr.data.is_null() || hdr.bytes_per_line <= 0 {
        return 0;
    }
    let bpp = (hdr.bits_per_pixel.max(8) / 8) as usize;
    let stride = hdr.bytes_per_line as usize;
    let src_x = src_x.max(0) as usize;
    let src_y = src_y.max(0) as usize;
    let total_h = (height as usize).min(hdr.height.max(0) as usize - src_y.min(hdr.height.max(0) as usize));
    let total_w = (width as usize).min(hdr.width.max(0) as usize - src_x.min(hdr.width.max(0) as usize));
    if total_w == 0 || total_h == 0 {
        return 0;
    }
    let row_bytes = total_w * bpp;
    let total_src_bytes = stride.saturating_mul(hdr.height.max(0) as usize);
    // SAFETY: caller's image buffer covers at least `bytes_per_line * height` bytes.
    let raw = unsafe { std::slice::from_raw_parts(hdr.data, total_src_bytes) };
    with_conn(d, |c| {
        let bands = x11_wire::put_image_bands(total_h, row_bytes, c.setup.maximum_request_length);
        for (band_y, band_h) in bands {
            let mut slice = Vec::with_capacity(band_h * row_bytes);
            for r in 0..band_h {
                let off = (src_y + band_y + r) * stride + src_x * bpp;
                if let Some(row) = raw.get(off..off + row_bytes) {
                    slice.extend_from_slice(row);
                }
            }
            let req = x11_wire::encode_put_image(
                hdr.format as u8,
                w as u32,
                gc as usize as u32,
                total_w as u16,
                band_h as u16,
                (dst_x + 0).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                (dst_y + band_y as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                0,
                hdr.depth.clamp(1, 32) as u8,
                &slice,
            );
            let _ = c.send(&req);
        }
        0
    })
    .unwrap_or(-1)
}

pub fn safe_XDestroyImage(im: P) -> i32 {
    if im.is_null() {
        return 0;
    }
    // SAFETY: `im` was allocated via `Box::into_raw` in `safe_XCreateImage`.
    let _boxed: Box<XImageOwned> = unsafe { Box::from_raw(im as *mut XImageOwned) };
    1
}

/// Detach the borrowed pixel buffer from an XImage so XDestroyImage does not free it.
pub fn ximage_detach_data(image: P) {
    if image.is_null() {
        return;
    }
    // SAFETY: `image` is a live `XImageOwned` whose `header.data` sits at offset 16.
    unsafe {
        (*(image as *mut XImageOwned)).header.data = null_mut();
        (*(image as *mut XImageOwned)).owned_storage = None;
    }
}

/// Fetch raw ZPixmap bytes from an X11 drawable (`GetImage`), returning
/// `(bytes, depth, bits_per_pixel, red_mask, green_mask, blue_mask, msb)`.
fn wire_get_image_raw(
    d: P,
    drawable: H,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Option<(Vec<u8>, u8, usize, u64, u64, u64, bool)> {
    if d.is_null() || drawable == 0 || width == 0 || height == 0 {
        return None;
    }
    let req = x11_wire::encode_get_image(
        2, // ZPixmap
        drawable as u32,
        x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        width.min(u16::MAX as u32) as u16,
        height.min(u16::MAX as u32) as u16,
        u32::MAX,
    );
    with_conn(d, |c| {
        let (rep, extra) = c.round_trip(&req).ok()?;
        let depth = rep[1];
        let screen = c.screen(c.setup.default_screen as i32);
        let vis = screen.root_visual;
        let msb = c.setup.image_byte_order != 0;
        let pixels = (width as usize).checked_mul(height as usize)?;
        let bpp = if pixels > 0 && extra.len() >= pixels * 4 {
            4
        } else if pixels > 0 && extra.len() >= pixels * 3 {
            3
        } else if pixels > 0 && extra.len() >= pixels * 2 {
            2
        } else {
            return None;
        };
        let (rm, gm, bm) = if vis.red_mask == 0 && vis.green_mask == 0 && vis.blue_mask == 0 {
            (0x00ff_0000u64, 0x0000_ff00u64, 0x0000_00ffu64)
        } else {
            (
                u64::from(vis.red_mask),
                u64::from(vis.green_mask),
                u64::from(vis.blue_mask),
            )
        };
        Some((extra, depth, bpp, rm, gm, bm, msb))
    })
    .flatten()
}

fn unpack_channel(pixel: u32, mask: u64) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let norm = (mask >> shift) as u32;
    if norm == 0 {
        return 0;
    }
    let raw = (pixel >> shift) & norm;
    if norm == 0xff {
        raw as u8
    } else {
        ((u64::from(raw) * 255 + u64::from(norm) / 2) / u64::from(norm)) as u8
    }
}

/// Read a `(width x height)` RGB24 rectangle directly from an X11 drawable
/// via the pure-Rust X11 `GetImage` (`ZPixmap`) wire request.
pub fn safe_read_drawable_rgb(
    d: P,
    drawable: H,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Option<Vec<[u8; 3]>> {
    let (raw, _depth, bpp, r_mask, g_mask, b_mask, msb) =
        wire_get_image_raw(d, drawable, x, y, width, height)?;
    let count = (width as usize).checked_mul(height as usize)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * bpp;
        let pixel = match bpp {
            4 => {
                let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
                if msb { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
            }
            3 => {
                if msb {
                    (u32::from(raw[off]) << 16)
                        | (u32::from(raw[off + 1]) << 8)
                        | u32::from(raw[off + 2])
                } else {
                    u32::from(raw[off])
                        | (u32::from(raw[off + 1]) << 8)
                        | (u32::from(raw[off + 2]) << 16)
                }
            }
            2 => {
                let b = [raw[off], raw[off + 1]];
                u32::from(if msb { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
            }
            _ => return None,
        };
        out.push([
            unpack_channel(pixel, r_mask),
            unpack_channel(pixel, g_mask),
            unpack_channel(pixel, b_mask),
        ]);
    }
    Some(out)
}

/// Read a `(width x height)` opaque BGRA rectangle directly from an X11
/// drawable via pure-Rust `GetImage` (`ZPixmap`).
pub fn safe_read_drawable_bgra(
    d: P,
    drawable: H,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Option<Vec<u8>> {
    let rgb = safe_read_drawable_rgb(d, drawable, x, y, width, height)?;
    let mut bgra = Vec::with_capacity(rgb.len() * 4);
    for [r, g, b] in rgb {
        bgra.extend_from_slice(&[b, g, r, 0xff]);
    }
    Some(bgra)
}

/// Read one raw X11 window property via pure-Rust `GetProperty`.
pub fn safe_XGetWindowPropertyRaw(
    d: P,
    w: H,
    property: H,
    long_offset: u32,
    long_length: u32,
    delete: bool,
    req_type: H,
) -> Option<XRawProperty> {
    let req = x11_wire::encode_get_property(
        delete,
        w as u32,
        property as u32,
        req_type as u32,
        long_offset,
        long_length,
    );
    with_conn(d, |c| {
        let (rep, extra) = c.round_trip(&req).ok()?;
        let format = rep[1];
        let kind = u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]);
        let nitems = u32::from_le_bytes([rep[16], rep[17], rep[18], rep[19]]);
        if format == 0 || kind == 0 {
            return None;
        }
        let item_bytes = match format {
            8 => 1usize,
            16 => 2usize,
            32 => 4usize,
            _ => return None,
        };
        let byte_len = (nitems as usize).saturating_mul(item_bytes).min(extra.len());
        Some(XRawProperty {
            kind,
            format,
            nitems,
            data: extra[..byte_len].to_vec(),
        })
    })
    .flatten()
}

pub fn safe_XGetWindowProperty(
    d: P,
    w: H,
    property: H,
    long_offset: i64,
    long_length: i64,
    delete: i32,
    req_type: H,
) -> Option<XProperty> {
    let raw = safe_XGetWindowPropertyRaw(
        d,
        w,
        property,
        long_offset.max(0) as u32,
        long_length.clamp(0, u32::MAX as i64) as u32,
        delete != 0,
        req_type,
    )?;
    let mut atoms = Vec::with_capacity(raw.nitems as usize);
    match raw.format {
        32 => {
            for chunk in raw.data.chunks_exact(4) {
                atoms.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as H);
            }
        }
        16 => {
            for chunk in raw.data.chunks_exact(2) {
                atoms.push(u16::from_le_bytes([chunk[0], chunk[1]]) as H);
            }
        }
        8 => {
            for &b in &raw.data {
                atoms.push(H::from(b));
            }
        }
        _ => {}
    }
    Some(XProperty {
        atoms,
        kind: raw.kind as H,
        format: i32::from(raw.format),
    })
}

/// Read combined window attributes and geometry via `GetWindowAttributes` + `GetGeometry`.
pub fn safe_XGetWindowAttributes(d: P, w: H) -> Option<XWindowAttributesInfo> {
    let attr_req = x11_wire::encode_simple_u32_req(3, 0, w as u32);
    let geom_req = x11_wire::encode_simple_u32_req(14, 0, w as u32);
    with_conn(d, |c| {
        let (attr, _) = c.round_trip(&attr_req).ok()?;
        let (geom, _) = c.round_trip(&geom_req).ok()?;
        let class = i32::from(u16::from_le_bytes([attr[12], attr[13]]));
        let map_state = i32::from(attr[26]);
        let override_redirect = attr[27] != 0;
        let depth = i32::from(geom[1]);
        let x = i32::from(i16::from_le_bytes([geom[12], geom[13]]));
        let y = i32::from(i16::from_le_bytes([geom[14], geom[15]]));
        let width = i32::from(u16::from_le_bytes([geom[16], geom[17]]));
        let height = i32::from(u16::from_le_bytes([geom[18], geom[19]]));
        Some(XWindowAttributesInfo {
            x,
            y,
            width,
            height,
            depth,
            class,
            map_state,
            override_redirect,
        })
    })
    .flatten()
}

/// Query child windows in bottom-to-top stacking order via `QueryTree`.
pub fn safe_XQueryTree(d: P, w: H) -> Option<Vec<u64>> {
    let req = x11_wire::encode_simple_u32_req(15, 0, w as u32);
    with_conn(d, |c| {
        let (rep, extra) = c.round_trip(&req).ok()?;
        let n = usize::from(u16::from_le_bytes([rep[16], rep[17]]));
        let mut children = Vec::with_capacity(n);
        for chunk in extra.chunks_exact(4).take(n) {
            children.push(u64::from(u32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }
        Some(children)
    })
    .flatten()
}

/// Translate `(src_x, src_y)` from `src_w` into `dst_w` coordinates.
pub fn safe_XTranslateCoordinates(
    d: P,
    src_w: H,
    dst_w: H,
    src_x: i32,
    src_y: i32,
) -> Option<(i32, i32, u64)> {
    let req = x11_wire::encode_translate_coordinates(
        src_w as u32,
        dst_w as u32,
        src_x.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        src_y.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
    );
    with_conn(d, |c| {
        let (rep, _) = c.round_trip(&req).ok()?;
        if rep[1] == 0 {
            return None;
        }
        let child = u64::from(u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]));
        let dx = i32::from(i16::from_le_bytes([rep[12], rep[13]]));
        let dy = i32::from(i16::from_le_bytes([rep[14], rep[15]]));
        Some((dx, dy, child))
    })
    .flatten()
}

/// Query active RandR monitors directly over the X11 wire socket (zero `libXrandr`).
pub fn safe_XRRGetMonitors(d: P, root: H, get_active: bool) -> Vec<XMonitorRecord> {
    with_conn(d, |c| {
        let Some(opcode) = c.randr_opcode else {
            return Vec::new();
        };
        let req = x11_wire::encode_randr_get_monitors(opcode, root as u32, get_active);
        match c.round_trip(&req) {
            Ok((rep, extra)) => x11_wire::parse_randr_monitors_reply(&rep, &extra),
            Err(_) => Vec::new(),
        }
    })
    .unwrap_or_default()
}

/// Read the active X11 cursor bitmap via pure-Rust XFIXES `GetCursorImage` (zero `libXfixes`).
pub fn safe_XFixesGetCursorImage(d: P) -> Option<XCursorImage> {
    with_conn(d, |c| {
        let op = c.xfixes_opcode?;
        let req = [op, 4, 1, 0]; // XFixesGetCursorImage (minor=4, len=1 word)
        let (rep, extra) = c.round_trip(&req).ok()?;
        let x = i16::from_le_bytes([rep[8], rep[9]]);
        let y = i16::from_le_bytes([rep[10], rep[11]]);
        let width = u16::from_le_bytes([rep[12], rep[13]]);
        let height = u16::from_le_bytes([rep[14], rep[15]]);
        let xhot = u16::from_le_bytes([rep[16], rep[17]]);
        let yhot = u16::from_le_bytes([rep[18], rep[19]]);
        let count = usize::from(width).saturating_mul(usize::from(height));
        if count == 0 || extra.len() < count * 4 {
            return None;
        }
        let mut pixels = Vec::with_capacity(count);
        for chunk in extra[..count * 4].chunks_exact(4) {
            pixels.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(XCursorImage {
            x,
            y,
            width,
            height,
            xhot,
            yhot,
            pixels,
        })
    })
    .flatten()
}

/// Capture an offscreen redirected X11 window pixmap via pure-Rust `Composite`
/// (`RedirectWindow` + `NameWindowPixmap` + `GetImage` + `FreePixmap`, zero `libXcomposite`).
pub fn safe_XCompositeCaptureWindowBgra(
    d: P,
    window: H,
    sub_x: i32,
    sub_y: i32,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let pixmap = with_conn(d, |c| -> Result<u32, String> {
        let op = c
            .composite_opcode
            .ok_or_else(|| "XComposite extension is not enabled on this X server".to_string())?;
        let win_u32 = window as u32;
        // RedirectWindow (minor=1, len=3 words, update=0 Automatic)
        let mut redir = [0u8; 12];
        redir[0] = op;
        redir[1] = 1;
        redir[2..4].copy_from_slice(&3u16.to_le_bytes());
        redir[4..8].copy_from_slice(&win_u32.to_le_bytes());
        redir[8] = 0;
        let _ = c.send(&redir);
        c.sync(false);
        let pix = c.xids.next_id();
        // NameWindowPixmap (minor=6, len=3 words)
        let mut name_req = [0u8; 12];
        name_req[0] = op;
        name_req[1] = 6;
        name_req[2..4].copy_from_slice(&3u16.to_le_bytes());
        name_req[4..8].copy_from_slice(&win_u32.to_le_bytes());
        name_req[8..12].copy_from_slice(&pix.to_le_bytes());
        c.send(&name_req)
            .map_err(|_| "Failed to send CompositeNameWindowPixmap".to_string())?;
        c.sync(false);
        Ok(pix)
    })
    .ok_or_else(|| "X11 connection unavailable".to_string())??;

    let read = safe_read_drawable_bgra(d, pixmap as H, sub_x, sub_y, width, height);
    let _ = with_conn(d, |c| {
        // FreePixmap (core opcode=54, len=2 words)
        let mut free_req = [0u8; 8];
        free_req[0] = 54;
        free_req[2..4].copy_from_slice(&2u16.to_le_bytes());
        free_req[4..8].copy_from_slice(&pixmap.to_le_bytes());
        let _ = c.send(&free_req);
        let _ = c.flush();
    });
    read.ok_or_else(|| "XGetImage on XComposite window pixmap returned no pixels".to_string())
}

/// Run an X11 operation while tracking any X11 protocol error after `XSync`.
pub fn safe_with_nonfatal_xerror<T>(d: P, f: impl FnOnce() -> T) -> (T, bool) {
    static XERR_LOCK: Mutex<()> = Mutex::new(());
    let _guard = XERR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    X11_LAST_ERROR.store(false, Ordering::SeqCst);
    let out = f();
    if !d.is_null() {
        safe_XSync(d, 0);
    }
    (out, X11_LAST_ERROR.load(Ordering::SeqCst))
}

pub fn safe_XKeysymToKeycode(d: P, ks: H) -> u8 {
    with_conn(d, |c| c.keymap.keysym_to_keycode(ks as u32)).unwrap_or(0)
}

pub fn safe_XGetInputFocus(d: P, focus: *mut H, revert: *mut i32) -> i32 {
    let req = x11_wire::encode_get_input_focus();
    let Some(Ok((rep, _))) = with_conn(d, |c| c.round_trip(&req)) else {
        return 0;
    };
    let f = u32::from_le_bytes([rep[8], rep[9], rep[10], rep[11]]) as H;
    let r = i32::from(rep[1]);
    // SAFETY: out pointers are null-checked before writing.
    unsafe {
        if !focus.is_null() { *focus = f; }
        if !revert.is_null() { *revert = r; }
    }
    1
}

/// Query the root-relative pointer position via X11 `QueryPointer` (opcode 38).
pub fn safe_XQueryPointer(d: P, w: H) -> Option<(i32, i32)> {
    let req = x11_wire::encode_simple_u32_req(38, 0, w as u32);
    with_conn(d, |c| {
        let (rep, _) = c.round_trip(&req).ok()?;
        let root_x = i32::from(i16::from_le_bytes([rep[16], rep[17]]));
        let root_y = i32::from(i16::from_le_bytes([rep[18], rep[19]]));
        Some((root_x, root_y))
    })
    .flatten()
}

/// Drain queued structure/property notification events for `window` without blocking.
pub fn safe_XDrainWindowNotify(d: P, window: u64) -> bool {
    let target = window as u32;
    if target == 0 {
        return false;
    }
    with_conn(d, |c| {
        c.drain_nonblocking();
        let mut matched = false;
        let mut kept = VecDeque::with_capacity(c.events.len());
        while let Some(pkt) = c.events.pop_front() {
            let code = pkt[0] & 0x7f;
            let ev_win = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
            let sub_win = u32::from_le_bytes([pkt[8], pkt[9], pkt[10], pkt[11]]);
            let is_notify = matches!(code, 17 | 18 | 19 | 21 | 22 | 24 | 26 | 28)
                && (ev_win == target || (code != 28 && sub_win == target));
            if is_notify {
                matched = true;
            } else {
                kept.push_back(pkt);
            }
        }
        c.events = kept;
        matched
    })
    .unwrap_or(false)
}

pub fn safe_grab_key(d: P, keycode: i32, modifiers: u32, grab_window: H) -> bool {
    if d.is_null() || keycode <= 0 || keycode > 255 {
        return false;
    }
    let (_, had_err) = safe_with_nonfatal_xerror(d, || {
        with_conn(d, |c| {
            let req = x11_wire::encode_grab_key(
                true,
                grab_window as u32,
                modifiers as u16,
                keycode as u8,
                1, // GrabModeAsync
                1, // GrabModeAsync
            );
            let _ = c.send(&req);
        });
    });
    !had_err
}

pub fn safe_ungrab_key(d: P, keycode: i32, modifiers: u32, grab_window: H) {
    if d.is_null() || keycode <= 0 || keycode > 255 {
        return;
    }
    let _ = safe_with_nonfatal_xerror(d, || {
        with_conn(d, |c| {
            let req = x11_wire::encode_ungrab_key(keycode as u8, grab_window as u32, modifiers as u16);
            let _ = c.send(&req);
        });
    });
}

/// Set the X11 `CLIPBOARD` selection directly over ICCCM (with process-local fallback).
pub fn clipboard_set_text(d: P, owner_window: H, text: &str) {
    if let Ok(mut slot) = LOCAL_CLIPBOARD.lock() {
        *slot = text.to_owned();
    }
    if d.is_null() || owner_window <= 1 {
        return;
    }
    let _ = with_conn(d, |c| {
        let clip = c.intern_atom("CLIPBOARD", false);
        let utf8 = c.intern_atom("UTF8_STRING", false);
        let targets = c.intern_atom("TARGETS", false);
        c.clipboard_atom = clip;
        c.utf8_atom = utf8;
        c.targets_atom = targets;
        c.clipboard_owner = Some(owner_window as u32);
        c.clipboard_text = text.to_owned();
        if clip != 0 {
            let req = x11_wire::encode_set_selection_owner(owner_window as u32, clip, 0);
            let _ = c.send(&req);
            let _ = c.flush();
        }
    });
}

/// Read the X11 `CLIPBOARD` selection directly over ICCCM (falling back to local buffer).
pub fn clipboard_get_text(d: P, requestor_window: H) -> String {
    if !d.is_null() && requestor_window > 1 {
        let fetched = with_conn(d, |c| {
            if c.clipboard_owner.is_some() {
                return Some(c.clipboard_text.clone());
            }
            let clip = c.intern_atom("CLIPBOARD", false);
            let utf8 = c.intern_atom("UTF8_STRING", false);
            let prop = c.intern_atom("DISC_LIBRARY_CLIPBOARD", false);
            if clip == 0 || utf8 == 0 || prop == 0 {
                return None;
            }
            let req = x11_wire::encode_convert_selection(
                requestor_window as u32,
                clip,
                utf8,
                prop,
                0,
            );
            let _ = c.send(&req);
            let _ = c.flush();
            let deadline = Instant::now() + Duration::from_millis(120);
            let mut got_prop = 0u32;
            while Instant::now() < deadline {
                c.drain_nonblocking();
                if let Some(pos) = c.events.iter().position(|ev| (ev[0] & 0x7f) == 31) {
                    let ev = c.events.remove(pos).unwrap();
                    got_prop = u32::from_le_bytes([ev[20], ev[21], ev[22], ev[23]]);
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            if got_prop == 0 {
                return None;
            }
            let get_req = x11_wire::encode_get_property(
                true,
                requestor_window as u32,
                got_prop,
                0, // AnyPropertyType
                0,
                65536,
            );
            let (rep, extra) = c.round_trip(&get_req).ok()?;
            if rep[1] != 8 {
                return None;
            }
            let n = u32::from_le_bytes([rep[16], rep[17], rep[18], rep[19]]) as usize;
            let len = n.min(extra.len());
            Some(String::from_utf8_lossy(&extra[..len]).into_owned())
        })
        .flatten();
        if let Some(text) = fetched {
            return text;
        }
    }
    LOCAL_CLIPBOARD
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod x11_abi_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn xsetwindowattributes_matches_lp64_xlib_abi() {
        assert_eq!(size_of::<XSetWindowAttributes>(), 112);
        assert_eq!(offset_of!(XSetWindowAttributes, background_pixmap), 0);
        assert_eq!(offset_of!(XSetWindowAttributes, background_pixel), 8);
        assert_eq!(offset_of!(XSetWindowAttributes, border_pixmap), 16);
        assert_eq!(offset_of!(XSetWindowAttributes, border_pixel), 24);
        assert_eq!(offset_of!(XSetWindowAttributes, bit_gravity), 32);
        assert_eq!(offset_of!(XSetWindowAttributes, win_gravity), 36);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_store), 40);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_planes), 48);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_pixel), 56);
        assert_eq!(offset_of!(XSetWindowAttributes, save_under), 64);
        assert_eq!(offset_of!(XSetWindowAttributes, event_mask), 72);
        assert_eq!(offset_of!(XSetWindowAttributes, do_not_propagate_mask), 80);
        assert_eq!(offset_of!(XSetWindowAttributes, override_redirect), 88);
        assert_eq!(offset_of!(XSetWindowAttributes, colormap), 96);
        assert_eq!(offset_of!(XSetWindowAttributes, cursor), 104);
        assert_eq!(size_of::<XSizeHints>(), 80);
        assert_eq!(offset_of!(XImageHeader, data), 16);
        assert_eq!(offset_of!(XImageHeader, bytes_per_line), 44);
        assert_eq!(offset_of!(XImageHeader, bits_per_pixel), 48);
        assert_eq!(offset_of!(XImageHeader, red_mask), 56);
        assert_eq!(offset_of!(XImageHeader, green_mask), 64);
        assert_eq!(offset_of!(XImageHeader, blue_mask), 72);
    }

    #[test]
    fn x11_round_trip_times_out_on_stalled_peer_and_restores_socket_timeouts() {
        let (client, _stalled_server) = UnixStream::pair().expect("unix stream pair");
        assert!(client.read_timeout().unwrap().is_none());
        assert!(client.write_timeout().unwrap().is_none());
        let mut conn = X11Connection {
            stream: client,
            setup: SetupReply {
                resource_id_base: 0,
                resource_id_mask: 0x001f_ffff,
                maximum_request_length: 65_535,
                image_byte_order: 0,
                bitmap_bit_order: 0,
                bitmap_scanline_unit: 32,
                bitmap_scanline_pad: 32,
                min_keycode: 8,
                max_keycode: 255,
                default_screen: 0,
                screens: Vec::new(),
            },
            xids: XidAllocator::new(0, 0x001f_ffff),
            seq: 0,
            default_gcs: Vec::new(),
            visuals: Vec::new().into_boxed_slice(),
            cursor_font: None,
            atoms: HashMap::new(),
            keymap: KeyboardMap::default(),
            randr_opcode: None,
            xfixes_opcode: None,
            composite_opcode: None,
            events: VecDeque::new(),
            clipboard_owner: None,
            clipboard_text: String::new(),
            clipboard_atom: 0,
            utf8_atom: 0,
            targets_atom: 0,
            string_atom: 31,
        };
        assert_eq!(X11_SYNC_TIMEOUT, Duration::from_secs(5));
        let req = x11_wire::encode_get_input_focus();
        // Probe with 1/100th of X11_SYNC_TIMEOUT (50 ms) to verify timeout
        // enforcement without waiting the full 5-second handshake timeout.
        let probe_timeout = X11_SYNC_TIMEOUT / 100;
        let started = std::time::Instant::now();
        let err = conn.round_trip_with_timeout(&req, probe_timeout);
        assert_eq!(err, Err(0));
        assert!(started.elapsed() < X11_SYNC_TIMEOUT);
        assert!(conn.stream.read_timeout().unwrap().is_none());
        assert!(conn.stream.write_timeout().unwrap().is_none());
    }
}
