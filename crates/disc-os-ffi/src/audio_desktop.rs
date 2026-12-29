//! OBS-style desktop audio loopback: one in-process PipeWire/PulseAudio client.
//!
//! The server is reached through `libpipewire-0.3.so.0`, loaded in-process the
//! same way the virtual camera loads it, so capture needs no helper process and
//! no text parsing. A registry scan classifies every audio node into a desktop
//! monitor (an `Audio/Sink`, which is what the OS mixes and plays) and a
//! per-application output (a `Stream/Output/Audio` owned by a client that
//! reports a pid). Each chosen node is tapped with a capture stream that mixes
//! into one timeline the caller drains.
#![cfg(target_os = "linux")]
#![allow(improper_ctypes_definitions)]

use std::collections::VecDeque;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

type Ptr = *mut c_void;

// Protocol constants read from the PipeWire 0.1005 headers
// (`spa/include/spa/...`, `src/pipewire/*.h`) and confirmed against a live
// session on this host.
const SPA_TYPE_ID: u32 = 3;
const SPA_TYPE_INT: u32 = 4;
const SPA_TYPE_OBJECT: u32 = 15;
const SPA_TYPE_CHOICE: u32 = 19;
const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;

const SPA_PARAM_ENUM_FORMAT: u32 = 3;
const SPA_PARAM_FORMAT: u32 = 4;

const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
const SPA_FORMAT_AUDIO_FORMAT: u32 = 0x10001;
const SPA_FORMAT_AUDIO_RATE: u32 = 0x10003;
const SPA_FORMAT_AUDIO_CHANNELS: u32 = 0x10004;

const SPA_MEDIA_TYPE_AUDIO: u32 = 1;
const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;

const SPA_AUDIO_FORMAT_S16_LE: u32 = 0x103;
const SPA_AUDIO_FORMAT_S32_LE: u32 = 0x10b;
const SPA_AUDIO_FORMAT_F32_LE: u32 = 0x11b;

const PW_VERSION_REGISTRY: u32 = 3;
const PW_VERSION_NODE: u32 = 3;
const PW_VERSION_CLIENT: u32 = 3;
const PW_VERSION_METADATA: u32 = 3;

const PW_VERSION_CORE_EVENTS: u32 = 1;
const PW_VERSION_REGISTRY_EVENTS: u32 = 0;
const PW_VERSION_NODE_EVENTS: u32 = 0;
const PW_VERSION_CLIENT_EVENTS: u32 = 0;
const PW_VERSION_METADATA_EVENTS: u32 = 0;
const PW_VERSION_STREAM_EVENTS: u32 = 2;

const PW_DIRECTION_INPUT: c_int = 0;
const PW_STREAM_FLAG_AUTOCONNECT: c_int = 1 << 0;
const PW_STREAM_FLAG_MAP_BUFFERS: c_int = 1 << 2;

const PW_ID_CORE: u32 = 0;
const PW_ID_ANY: u32 = u32::MAX;

const STREAMING: c_int = 3;
const NEGOTIATION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// The default capture format when a PipeWire node does not publish one.
pub const CAPTURE_RATE: u32 = 48_000;
pub const CAPTURE_CHANNELS: u16 = 2;

/// Which kind of desktop audio a node carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    /// The OS output mix: everything the machine plays through one device.
    Monitor,
    /// One application's own output stream.
    Application,
}

impl DeviceKind {
    pub fn label(self) -> &'static str {
        match self {
            DeviceKind::Monitor => "monitor",
            DeviceKind::Application => "application",
        }
    }
}

/// One capturable desktop audio source reported by the server.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioDeviceInfo {
    /// The server's node id; the handle `DesktopCapture::open` taps.
    pub node_id: u32,
    pub name: String,
    pub description: String,
    pub kind: DeviceKind,
    /// The owning application's name for an application source.
    pub application: Option<String>,
    pub process_id: Option<u32>,
    pub sample_rate: u32,
    pub channels: u16,
    /// Whether this is the server's current default output device.
    pub is_default: bool,
}

#[repr(C)]
struct SpaDictItem {
    key: *const c_char,
    value: *const c_char,
}

#[repr(C)]
struct SpaDict {
    flags: u32,
    n_items: u32,
    items: *const SpaDictItem,
}

/// The header every PipeWire object shares; the method vtable hangs off
/// `cb_funcs` and the object pointer it is called with lives in `cb_data`.
#[repr(C)]
struct SpaInterface {
    type_name: *const c_char,
    version: u32,
    cb_funcs: *const c_void,
    cb_data: *mut c_void,
}

#[repr(C)]
struct PwCoreMethods {
    version: u32,
    add_listener: Option<unsafe extern "C" fn(Ptr, Ptr, *const PwCoreEvents, Ptr) -> c_int>,
    hello: Option<unsafe extern "C" fn(Ptr, u32) -> c_int>,
    sync: Option<unsafe extern "C" fn(Ptr, u32, c_int) -> c_int>,
    pong: Option<unsafe extern "C" fn(Ptr, u32, c_int) -> c_int>,
    error: Option<unsafe extern "C" fn(Ptr, u32, c_int, c_int, *const c_char) -> c_int>,
    get_registry: Option<unsafe extern "C" fn(Ptr, u32, usize) -> Ptr>,
    create_object: Option<
        unsafe extern "C" fn(Ptr, *const c_char, *const c_char, u32, *const c_void, usize) -> Ptr,
    >,
    destroy: Option<unsafe extern "C" fn(Ptr, Ptr) -> c_int>,
}

#[repr(C)]
struct PwRegistryMethods {
    version: u32,
    add_listener: Option<unsafe extern "C" fn(Ptr, Ptr, *const PwRegistryEvents, Ptr) -> c_int>,
    bind: Option<unsafe extern "C" fn(Ptr, u32, *const c_char, u32, usize) -> Ptr>,
    destroy: Option<unsafe extern "C" fn(Ptr, u32) -> c_int>,
}

#[repr(C)]
struct PwClientMethods {
    version: u32,
    add_listener: Option<unsafe extern "C" fn(Ptr, Ptr, *const PwClientEvents, Ptr) -> c_int>,
}

#[repr(C)]
struct PwNodeMethods {
    version: u32,
    add_listener: Option<unsafe extern "C" fn(Ptr, Ptr, *const PwNodeEvents, Ptr) -> c_int>,
    subscribe_params: Option<unsafe extern "C" fn(Ptr, *mut u32, u32) -> c_int>,
    enum_params: Option<unsafe extern "C" fn(Ptr, c_int, u32, u32, u32, *const u8) -> c_int>,
    set_param: Option<unsafe extern "C" fn(Ptr, u32, u32, *const u8) -> c_int>,
    send_command: Option<unsafe extern "C" fn(Ptr, *const c_void) -> c_int>,
}

#[repr(C)]
struct PwMetadataMethods {
    version: u32,
    add_listener: Option<unsafe extern "C" fn(Ptr, Ptr, *const PwMetadataEvents, Ptr) -> c_int>,
    set_property: Option<
        unsafe extern "C" fn(Ptr, u32, *const c_char, *const c_char, *const c_char) -> c_int,
    >,
    clear: Option<unsafe extern "C" fn(Ptr) -> c_int>,
}

#[repr(C)]
struct PwNodeInfo {
    id: u32,
    max_input_ports: u32,
    max_output_ports: u32,
    _pad: u32,
    change_mask: u64,
    n_input_ports: u32,
    n_output_ports: u32,
    state: c_int,
    _pad2: u32,
    error: *const c_char,
    props: *const SpaDict,
    params: *const c_void,
    n_params: u32,
}

/// `pw_client_info { uint32 id; uint64 change_mask; spa_dict *props; }`;
/// the u64 forces four bytes of padding after `id`.
#[repr(C)]
struct PwClientInfo {
    id: u32,
    _pad: u32,
    change_mask: u64,
    props: *const SpaDict,
}

#[repr(C)]
struct PwCoreEvents {
    version: u32,
    info: Option<unsafe extern "C" fn(Ptr, *const c_void)>,
    done: Option<unsafe extern "C" fn(Ptr, u32, c_int)>,
    ping: Option<unsafe extern "C" fn(Ptr, u32, c_int)>,
    error: Option<unsafe extern "C" fn(Ptr, u32, c_int, c_int, *const c_char)>,
    remove_id: Option<unsafe extern "C" fn(Ptr, u32)>,
    bound_id: Option<unsafe extern "C" fn(Ptr, u32, u32)>,
    add_mem: Option<unsafe extern "C" fn(Ptr, u32, u32, c_int, u32)>,
    remove_mem: Option<unsafe extern "C" fn(Ptr, u32)>,
    bound_props: Option<unsafe extern "C" fn(Ptr, u32, u32, *const SpaDict)>,
}

#[repr(C)]
struct PwRegistryEvents {
    version: u32,
    global: Option<unsafe extern "C" fn(Ptr, u32, u32, *const c_char, u32, *const SpaDict)>,
    global_remove: Option<unsafe extern "C" fn(Ptr, u32)>,
}

#[repr(C)]
struct PwClientEvents {
    version: u32,
    info: Option<unsafe extern "C" fn(Ptr, *const PwClientInfo)>,
    permissions: Option<unsafe extern "C" fn(Ptr, u32, u32, *const c_void)>,
}

#[repr(C)]
struct PwNodeEvents {
    version: u32,
    info: Option<unsafe extern "C" fn(Ptr, *const PwNodeInfo)>,
    param: Option<unsafe extern "C" fn(Ptr, c_int, u32, u32, u32, *const u8)>,
}

#[repr(C)]
struct PwMetadataEvents {
    version: u32,
    property: Option<
        unsafe extern "C" fn(Ptr, u32, *const c_char, *const c_char, *const c_char) -> c_int,
    >,
}

#[repr(C)]
struct PwStreamEvents {
    version: u32,
    destroy: Option<unsafe extern "C" fn(Ptr)>,
    state_changed: Option<unsafe extern "C" fn(Ptr, c_int, c_int, *const c_char)>,
    control_info: Option<unsafe extern "C" fn(Ptr, u32, *const c_void)>,
    io_changed: Option<unsafe extern "C" fn(Ptr, u32, *mut c_void, u32)>,
    param_changed: Option<unsafe extern "C" fn(Ptr, u32, *const u8)>,
    add_buffer: Option<unsafe extern "C" fn(Ptr, *mut c_void)>,
    remove_buffer: Option<unsafe extern "C" fn(Ptr, *mut c_void)>,
    process: Option<unsafe extern "C" fn(Ptr)>,
    drained: Option<unsafe extern "C" fn(Ptr)>,
    command: Option<unsafe extern "C" fn(Ptr, *const c_void)>,
    trigger_done: Option<unsafe extern "C" fn(Ptr)>,
}

// Only the first member of pw_buffer is used.
#[repr(C)]
struct PwBuffer {
    buffer: *const SpaBuffer,
}

#[repr(C)]
struct SpaBuffer {
    n_metas: u32,
    n_datas: u32,
    metas: Ptr,
    datas: *const SpaData,
}

#[repr(C)]
struct SpaData {
    kind: u32,
    flags: u32,
    fd: i64,
    mapoffset: u32,
    maxsize: u32,
    data: *const u8,
    chunk: *const SpaChunk,
}

#[repr(C)]
struct SpaChunk {
    offset: u32,
    size: u32,
    stride: i32,
    flags: i32,
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> Ptr;
    fn dlsym(handle: Ptr, name: *const u8) -> Ptr;
    fn dlclose(handle: Ptr) -> c_int;
}

#[cfg(target_os = "linux")]
extern "C" {
    fn mmap(addr: Ptr, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> Ptr;
    fn munmap(addr: Ptr, len: usize) -> c_int;
    fn getpagesize() -> c_int;
}

/// Each entry is declared once, alongside the symbol name it resolves, so an
/// incomplete table can never be observed by a stream callback.
macro_rules! desktop_audio_api {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        /// The live `libpipewire-0.3.so.0` entry points, loaded once per process.
        struct Api {
            $($name: $ty,)+
        }

        impl Api {
            fn load(path: &std::ffi::CStr) -> Result<Self, String> {
                // SAFETY: path is NUL terminated. RTLD_NOW resolves the
                // library's own imports before returning a live handle.
                let lib = unsafe { dlopen(path.as_ptr(), 2) };
                if lib.is_null() {
                    return Err("desktop audio loopback requires PipeWire: cannot load libpipewire-0.3.so.0".into());
                }
                Ok(Self {
                    $($name: {
                        // SAFETY: lib is live and this symbol name is NUL terminated.
                        let symbol = unsafe { dlsym(lib, concat!(stringify!($name), "\0").as_ptr()) };
                        if symbol.is_null() {
                            // SAFETY: no pointers have escaped this failed load.
                            unsafe { dlclose(lib) };
                            return Err(concat!("desktop audio loopback requires PipeWire: missing ", stringify!($name)).into());
                        }
                        // SAFETY: each declaration matches the named C ABI and
                        // the successful dlopen is retained for the process
                        // lifetime, so every pointer stays valid.
                        unsafe { std::mem::transmute::<Ptr, $ty>(symbol) }
                    },)+
                })
            }
        }
    };
}

desktop_audio_api! {
    pw_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
    pw_get_library_version: unsafe extern "C" fn() -> *const c_char,
    pw_thread_loop_new: unsafe extern "C" fn(*const c_char, *const c_void) -> Ptr,
    pw_thread_loop_destroy: unsafe extern "C" fn(Ptr),
    pw_thread_loop_start: unsafe extern "C" fn(Ptr) -> c_int,
    pw_thread_loop_stop: unsafe extern "C" fn(Ptr),
    pw_thread_loop_lock: unsafe extern "C" fn(Ptr),
    pw_thread_loop_unlock: unsafe extern "C" fn(Ptr),
    pw_thread_loop_get_loop: unsafe extern "C" fn(Ptr) -> Ptr,
    pw_context_new: unsafe extern "C" fn(Ptr, Ptr, usize) -> Ptr,
    pw_context_destroy: unsafe extern "C" fn(Ptr),
    pw_context_connect: unsafe extern "C" fn(Ptr, Ptr, usize) -> Ptr,
    pw_core_disconnect: unsafe extern "C" fn(Ptr) -> c_int,
    pw_properties_new: unsafe extern "C" fn(*const c_char, ...) -> Ptr,
    pw_properties_set: unsafe extern "C" fn(Ptr, *const c_char, *const c_char) -> c_int,
    pw_properties_free: unsafe extern "C" fn(Ptr),
    pw_stream_new: unsafe extern "C" fn(Ptr, *const c_char, Ptr) -> Ptr,
    pw_stream_destroy: unsafe extern "C" fn(Ptr),
    pw_stream_add_listener: unsafe extern "C" fn(Ptr, Ptr, *const PwStreamEvents, Ptr),
    pw_stream_connect: unsafe extern "C" fn(Ptr, c_int, u32, c_int, *const *const u8, u32) -> c_int,
    pw_stream_dequeue_buffer: unsafe extern "C" fn(Ptr) -> *mut PwBuffer,
    pw_stream_queue_buffer: unsafe extern "C" fn(Ptr, *mut PwBuffer) -> c_int,
    pw_stream_disconnect: unsafe extern "C" fn(Ptr) -> c_int,
}

const LIBPIPEWIRE: &[u8] = b"libpipewire-0.3.so.0\0";

fn pipewire() -> Result<&'static Api, String> {
    static API: std::sync::OnceLock<Api> = std::sync::OnceLock::new();
    static LOAD: Mutex<()> = Mutex::new(());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let _guard = LOAD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    // SAFETY: the name is a NUL-terminated static literal.
    let api = Api::load(unsafe { std::ffi::CStr::from_bytes_with_nul_unchecked(LIBPIPEWIRE) })?;
    // SAFETY: null argc/argv select the environment defaults. Initialization is
    // serialized and a failed load does not prevent a later retry.
    unsafe { (api.pw_init)(std::ptr::null_mut(), std::ptr::null_mut()) };
    Ok(API.get_or_init(|| api))
}

pub fn library_version() -> String {
    match pipewire() {
        Ok(api) => {
            // SAFETY: the version string is owned by the library.
            let version = unsafe { (api.pw_get_library_version)() };
            if version.is_null() {
                String::new()
            } else {
                // SAFETY: the library owns the string and keeps it for the
                // process lifetime.
                unsafe { std::ffi::CStr::from_ptr(version) }
                    .to_string_lossy()
                    .into_owned()
            }
        }
        Err(_) => String::new(),
    }
}

/// The version string of the loaded PipeWire library, or empty when no server
/// library could be loaded at all.
pub fn server_library_version() -> String {
    library_version()
}

fn dict_get(dict: *const SpaDict, want: &str) -> Option<String> {
    if dict.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees the dict and its item array live for the
    // whole call; n_items bounds the walk.
    unsafe {
        let d = &*dict;
        if d.items.is_null() || d.n_items == 0 {
            return None;
        }
        let items = std::slice::from_raw_parts(d.items, d.n_items as usize);
        for item in items {
            if item.key.is_null() || item.value.is_null() {
                continue;
            }
            let key = std::ffi::CStr::from_ptr(item.key).to_string_lossy();
            if key == want {
                return Some(
                    std::ffi::CStr::from_ptr(item.value)
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    None
}

fn dict_get_u32(dict: *const SpaDict, want: &str) -> Option<u32> {
    dict_get(dict, want).and_then(|v| v.trim().parse::<u32>().ok())
}

fn pad8(v: &mut Vec<u8>) {
    while v.len() % 8 != 0 {
        v.push(0);
    }
}

fn emit_pod(v: &mut Vec<u8>, ty: u32, body: &[u8]) {
    v.extend_from_slice(&(body.len() as u32).to_le_bytes());
    v.extend_from_slice(&ty.to_le_bytes());
    v.extend_from_slice(body);
    pad8(v);
}

fn emit_prop(v: &mut Vec<u8>, key: u32, value_ty: u32, value_body: &[u8]) {
    v.extend_from_slice(&key.to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes());
    emit_pod(v, value_ty, value_body);
}

/// Builds the `SPA_TYPE_OBJECT_EnumFormat` pod that offers raw PCM at `rate`
/// Hz in `channels` channels for one sample format id.
fn build_audio_enum_format_pod(sample_format: u32, rate: u32, channels: u32) -> Vec<u8> {
    let mut props = Vec::new();
    emit_prop(
        &mut props,
        SPA_FORMAT_MEDIA_TYPE,
        SPA_TYPE_ID,
        &SPA_MEDIA_TYPE_AUDIO.to_le_bytes(),
    );
    emit_prop(
        &mut props,
        SPA_FORMAT_MEDIA_SUBTYPE,
        SPA_TYPE_ID,
        &SPA_MEDIA_SUBTYPE_RAW.to_le_bytes(),
    );
    emit_prop(
        &mut props,
        SPA_FORMAT_AUDIO_FORMAT,
        SPA_TYPE_ID,
        &sample_format.to_le_bytes(),
    );
    emit_prop(
        &mut props,
        SPA_FORMAT_AUDIO_RATE,
        SPA_TYPE_INT,
        &rate.to_le_bytes(),
    );
    emit_prop(
        &mut props,
        SPA_FORMAT_AUDIO_CHANNELS,
        SPA_TYPE_INT,
        &channels.to_le_bytes(),
    );

    let mut body = Vec::new();
    body.extend_from_slice(&SPA_TYPE_OBJECT_FORMAT.to_le_bytes());
    body.extend_from_slice(&SPA_PARAM_ENUM_FORMAT.to_le_bytes());
    body.extend_from_slice(&props);

    let mut out = Vec::new();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&SPA_TYPE_OBJECT.to_le_bytes());
    out.extend_from_slice(&body);
    pad8(&mut out);
    out
}

fn rd_u32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_i32(b: &[u8], at: usize) -> Option<i32> {
    rd_u32(b, at).map(|v| v as i32)
}

/// Returns the full byte span of a spa_pod: the 8-byte header plus the body its
/// own size field describes. Reading a fixed prefix truncates larger pods.
fn pod_bytes<'a>(param: *const u8) -> Option<&'a [u8]> {
    if param.is_null() {
        return None;
    }
    // SAFETY: param points at a spa_pod whose size field is the first u32; the
    // server delivers well-formed pods so 8+size stays inside the pod.
    unsafe {
        let size = rd_u32(std::slice::from_raw_parts(param, 4), 0)? as usize;
        Some(std::slice::from_raw_parts(param, 8 + size))
    }
}

/// Walks an object pod's property entries, calling `visit(key, value_type,
/// value_body)` for each. Returns false when the pod is malformed.
fn walk_object_pod(pod_bytes: &[u8], mut visit: impl FnMut(u32, u32, &[u8])) -> bool {
    let size = match rd_u32(pod_bytes, 0) {
        Some(s) => s as usize,
        None => return false,
    };
    if rd_u32(pod_bytes, 4) != Some(SPA_TYPE_OBJECT) {
        return false;
    }
    // body = obj_type(4) + param_id(4) + prop entries
    let end = (8 + size).min(pod_bytes.len());
    let mut p = 16usize;
    while p + 16 <= end {
        let key = match rd_u32(pod_bytes, p) {
            Some(k) => k,
            None => return false,
        };
        let vsize = match rd_u32(pod_bytes, p + 8) {
            Some(s) => s as usize,
            None => return false,
        };
        let vtype = match rd_u32(pod_bytes, p + 12) {
            Some(t) => t,
            None => return false,
        };
        let vbody = p + 16;
        let vbody_end = (vbody + vsize).min(end);
        if vbody_end >= vbody {
            visit(key, vtype, &pod_bytes[vbody..vbody_end]);
        }
        let next = p + 16 + ((vsize + 7) & !7);
        if next <= p {
            break;
        }
        p = next;
    }
    true
}

/// Unwraps a property value the server may deliver bare (Id/Int) or wrapped in
/// a Choice pod. A fixed format carries no alternatives, so the choice's first
/// element is the current value.
fn choice_value<'a>(vtype: u32, body: &'a [u8]) -> Option<(u32, &'a [u8])> {
    match vtype {
        SPA_TYPE_ID | SPA_TYPE_INT => Some((vtype, body)),
        SPA_TYPE_CHOICE => {
            // choice body: type(4) + flags(4) + child pod header(8) + elements
            if body.len() < 16 {
                return None;
            }
            let child_type = rd_u32(body, 12)?;
            Some((child_type, &body[16..]))
        }
        _ => None,
    }
}

/// Parses a negotiated audio `Format` pod into (format id, rate, channels).
fn parse_audio_format_pod(pod_bytes: &[u8]) -> Option<(u32, u32, u32)> {
    let mut fmt = None;
    let mut rate = None;
    let mut channels = None;
    let ok = walk_object_pod(pod_bytes, |key, vtype, body| {
        let Some((eff, val)) = choice_value(vtype, body) else {
            return;
        };
        match key {
            SPA_FORMAT_AUDIO_FORMAT if eff == SPA_TYPE_ID => fmt = rd_u32(val, 0),
            SPA_FORMAT_AUDIO_RATE if eff == SPA_TYPE_INT => rate = rd_i32(val, 0).map(|v| v as u32),
            SPA_FORMAT_AUDIO_CHANNELS if eff == SPA_TYPE_INT => {
                channels = rd_i32(val, 0).map(|v| v as u32)
            }
            _ => {}
        }
    });
    if ok {
        Some((fmt?, rate?, channels?))
    } else {
        None
    }
}

/// Extracts the `"name"` string from a metadata value of the shape
/// `{ "name": "some.sink.name" }`, tolerating spacing and extra keys.
fn extract_metadata_name(value: &str) -> Option<String> {
    let idx = value.find("\"name\"")?;
    let rest = &value[idx + "\"name\"".len()..];
    let colon = rest.find(':')?;
    let rest = &rest[colon + 1..];
    let start = rest.find('"')? + 1;
    let rest = &rest[start..];
    let end = rest.find('"')?;
    let name = &rest[..end];
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

// ---------------------------------------------------------------------------
// vtable dispatch helpers (the pw_node/pw_registry/pw_core macros are inline in
// the headers, so the product performs the same dispatch).
// ---------------------------------------------------------------------------

/// SAFETY: `obj` points at a live PipeWire object whose first fields are the
/// shared `spa_interface` header.
unsafe fn iface_parts(obj: *mut c_void) -> (*const c_void, *mut c_void) {
    let si = obj as *const SpaInterface;
    ((*si).cb_funcs, (*si).cb_data)
}

/// Sends a core sync request and returns the raw result. The native protocol
/// marshals the request asynchronously: a successful call returns a positive
/// value that is also the seq the server echoes back in its done event.
unsafe fn core_call_sync(core: *mut c_void, id: u32, seq: c_int) -> Option<c_int> {
    let (funcs, data) = iface_parts(core);
    let m = funcs as *const PwCoreMethods;
    match (*m).sync {
        Some(f) => Some(f(data, id, seq)),
        None => None,
    }
}

unsafe fn core_call_pong(core: *mut c_void, id: u32, seq: c_int) {
    let (funcs, data) = iface_parts(core);
    let m = funcs as *const PwCoreMethods;
    if let Some(pong) = (*m).pong {
        pong(data, id, seq);
    }
}

unsafe fn core_get_registry(core: *mut c_void) -> *mut c_void {
    let (funcs, data) = iface_parts(core);
    let m = funcs as *const PwCoreMethods;
    match (*m).get_registry {
        Some(f) => f(data, PW_VERSION_REGISTRY, 0),
        None => std::ptr::null_mut(),
    }
}

unsafe fn core_add_listener(
    core: *mut c_void,
    listener: *mut c_void,
    events: *const PwCoreEvents,
    data: *mut c_void,
) -> bool {
    let (funcs, obj) = iface_parts(core);
    let m = funcs as *const PwCoreMethods;
    match (*m).add_listener {
        Some(f) => f(obj, listener, events, data) == 0,
        None => false,
    }
}

unsafe fn registry_add_listener(
    reg: *mut c_void,
    listener: *mut c_void,
    events: *const PwRegistryEvents,
    data: *mut c_void,
) -> bool {
    let (funcs, obj) = iface_parts(reg);
    let m = funcs as *const PwRegistryMethods;
    match (*m).add_listener {
        Some(f) => f(obj, listener, events, data) == 0,
        None => false,
    }
}

unsafe fn registry_bind(
    reg: *mut c_void,
    id: u32,
    type_name: *const c_char,
    version: u32,
) -> *mut c_void {
    let (funcs, obj) = iface_parts(reg);
    let m = funcs as *const PwRegistryMethods;
    match (*m).bind {
        Some(f) => f(obj, id, type_name, version, 0),
        None => std::ptr::null_mut(),
    }
}

unsafe fn client_add_listener(
    client: *mut c_void,
    listener: *mut c_void,
    events: *const PwClientEvents,
    data: *mut c_void,
) -> bool {
    let (funcs, obj) = iface_parts(client);
    let m = funcs as *const PwClientMethods;
    match (*m).add_listener {
        Some(f) => f(obj, listener, events, data) == 0,
        None => false,
    }
}

unsafe fn node_add_listener(
    node: *mut c_void,
    listener: *mut c_void,
    events: *const PwNodeEvents,
    data: *mut c_void,
) -> bool {
    let (funcs, obj) = iface_parts(node);
    let m = funcs as *const PwNodeMethods;
    match (*m).add_listener {
        Some(f) => f(obj, listener, events, data) == 0,
        None => false,
    }
}

unsafe fn metadata_add_listener(
    meta: *mut c_void,
    listener: *mut c_void,
    events: *const PwMetadataEvents,
    data: *mut c_void,
) -> bool {
    let (funcs, obj) = iface_parts(meta);
    let m = funcs as *const PwMetadataMethods;
    match (*m).add_listener {
        Some(f) => f(obj, listener, events, data) == 0,
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Connection: a thread loop + core + registry shared by one operation.
// ---------------------------------------------------------------------------

/// State shared between a `Connection` and its core callbacks. The callbacks
/// receive a raw pointer to this, so it is heap-allocated behind an `Arc`.
struct ConnShared {
    core: AtomicUsize,
    sync_expect: std::sync::atomic::AtomicI32,
    sync_done: Mutex<bool>,
    sync_cv: Condvar,
}

// Stable, pointer-aligned spa_hook storage, including reserved ABI space.
type Hook = Box<[usize; 16]>;

struct Connection {
    api: &'static Api,
    hooks: Vec<Hook>,
    scan: Box<Mutex<Registry>>,
    thread_loop: *mut c_void,
    context: *mut c_void,
    core: *mut c_void,
    registry: *mut c_void,
    shared: Arc<ConnShared>,
}

// SAFETY: the connection is only touched from the thread that created it and
// from the PipeWire loop thread through the callbacks registered on it.
unsafe impl Send for Connection {}

impl Connection {
    /// Connects to the default PipeWire server and installs the core and
    /// registry listeners. Returns an honest error when no server answers.
    fn connect() -> Result<Self, String> {
        let api = pipewire()?;
        // SAFETY: each call creates one object; pointers are null-checked and
        // torn down in reverse order on every error path and in Drop.
        unsafe {
            let name = CString::new("disc-library-desktop-audio").unwrap_or_default();
            let thread_loop = (api.pw_thread_loop_new)(name.as_ptr(), std::ptr::null());
            if thread_loop.is_null() {
                return Err("pw_thread_loop_new failed".to_string());
            }
            let context = (api.pw_context_new)(
                (api.pw_thread_loop_get_loop)(thread_loop),
                std::ptr::null_mut(),
                0,
            );
            if context.is_null() {
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err("pw_context_new failed".to_string());
            }
            if (api.pw_thread_loop_start)(thread_loop) < 0 {
                (api.pw_context_destroy)(context);
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err("pw_thread_loop_start failed".to_string());
            }
            (api.pw_thread_loop_lock)(thread_loop);
            let core = (api.pw_context_connect)(context, std::ptr::null_mut(), 0);
            if core.is_null() {
                (api.pw_thread_loop_unlock)(thread_loop);
                (api.pw_thread_loop_stop)(thread_loop);
                (api.pw_context_destroy)(context);
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err(
                    "could not connect to a PipeWire server (is an audio session running?)"
                        .to_string(),
                );
            }
            let registry = core_get_registry(core);
            if registry.is_null() {
                (api.pw_core_disconnect)(core);
                (api.pw_thread_loop_unlock)(thread_loop);
                (api.pw_thread_loop_stop)(thread_loop);
                (api.pw_context_destroy)(context);
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err("PipeWire core has no registry".to_string());
            }
            let shared = Arc::new(ConnShared {
                core: AtomicUsize::new(core as usize),
                // c_int::MIN is the sentinel: no real async result ever equals
                // it, so a stray done before the first sync cannot satisfy a
                // waiter.
                sync_expect: std::sync::atomic::AtomicI32::new(c_int::MIN),
                sync_done: Mutex::new(false),
                sync_cv: Condvar::new(),
            });
            let conn_data = Arc::as_ptr(&shared).cast_mut().cast::<c_void>();
            static CORE_EVENTS: PwCoreEvents = PwCoreEvents {
                version: PW_VERSION_CORE_EVENTS,
                info: None,
                done: Some(on_core_done),
                ping: Some(on_core_ping),
                error: None,
                remove_id: None,
                bound_id: None,
                add_mem: None,
                remove_mem: None,
                bound_props: None,
            };
            let mut core_hook = Box::new([0usize; 16]);
            if !core_add_listener(core, core_hook.as_mut_ptr().cast(), &CORE_EVENTS, conn_data) {
                (api.pw_core_disconnect)(core);
                (api.pw_thread_loop_unlock)(thread_loop);
                (api.pw_thread_loop_stop)(thread_loop);
                (api.pw_context_destroy)(context);
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err("could not listen to the PipeWire core".to_string());
            }
            static REGISTRY_EVENTS: PwRegistryEvents = PwRegistryEvents {
                version: PW_VERSION_REGISTRY_EVENTS,
                global: Some(on_registry_global),
                global_remove: Some(on_registry_remove),
            };
            let mut reg_hook = Box::new([0usize; 16]);
            let scan = Box::new(Mutex::new(Registry {
                snapshot: Some(EnumState::default()),
                watch: None,
            }));
            let state = std::ptr::from_ref(&*scan).cast_mut().cast();
            if !registry_add_listener(
                registry,
                reg_hook.as_mut_ptr().cast(),
                &REGISTRY_EVENTS,
                state,
            ) {
                (api.pw_core_disconnect)(core);
                (api.pw_thread_loop_unlock)(thread_loop);
                (api.pw_thread_loop_stop)(thread_loop);
                (api.pw_context_destroy)(context);
                (api.pw_thread_loop_destroy)(thread_loop);
                return Err("could not listen to the PipeWire registry".to_string());
            }
            (api.pw_thread_loop_unlock)(thread_loop);
            Ok(Connection {
                api,
                hooks: vec![core_hook, reg_hook],
                scan,
                thread_loop,
                context,
                core,
                registry,
                shared,
            })
        }
    }

    fn hook(&mut self) -> Ptr {
        let mut hook = Box::new([0usize; 16]);
        let ptr = hook.as_mut_ptr().cast();
        self.hooks.push(hook);
        ptr
    }

    fn lock(&self) {
        // SAFETY: the loop outlives the connection.
        unsafe { (self.api.pw_thread_loop_lock)(self.thread_loop) };
    }

    fn unlock(&self) {
        // SAFETY: the loop outlives the connection.
        unsafe { (self.api.pw_thread_loop_unlock)(self.thread_loop) };
    }

    /// Blocks until the server has delivered every event sent before this call.
    fn sync(&self) -> Result<(), String> {
        {
            let mut done = self
                .shared
                .sync_done
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *done = false;
        }
        self.lock();
        // The previous expectation seeds the wire value; the marshal overwrites
        // it with the connection's own counter and returns the seq the server
        // will echo, exactly as libpipewire's own `check_seq = pw_core_sync(...)`
        // pattern does. Storing the expectation under the loop lock closes the
        // race against a done that lands right after the unlock, because the
        // loop thread cannot dispatch while this lock is held.
        let expect = unsafe {
            core_call_sync(
                self.core,
                PW_ID_CORE,
                self.shared.sync_expect.load(Ordering::SeqCst),
            )
        };
        let expect = match expect {
            Some(r) if r >= 0 => r,
            Some(r) => {
                self.unlock();
                return Err(format!("PipeWire sync call failed ({r})"));
            }
            None => {
                self.unlock();
                return Err("PipeWire core has no sync method".to_string());
            }
        };
        self.shared.sync_expect.store(expect, Ordering::SeqCst);
        self.unlock();
        let mut guard = self
            .shared
            .sync_done
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + NEGOTIATION_TIMEOUT;
        while !*guard {
            if std::time::Instant::now() >= deadline {
                return Err("timed out waiting for the PipeWire server".to_string());
            }
            let (g, _) = self
                .shared
                .sync_cv
                .wait_timeout(guard, std::time::Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
        Ok(())
    }

    fn bind_node(&self, node_id: u32) -> *mut c_void {
        // SAFETY: the type string is a static NUL-terminated literal and the
        // registry outlives the bind.
        unsafe {
            registry_bind(
                self.registry,
                node_id,
                TYPE_NODE.as_ptr().cast(),
                PW_VERSION_NODE,
            )
        }
    }

    fn bind_client(&self, client_id: u32) -> *mut c_void {
        // SAFETY: as bind_node.
        unsafe {
            registry_bind(
                self.registry,
                client_id,
                TYPE_CLIENT.as_ptr().cast(),
                PW_VERSION_CLIENT,
            )
        }
    }

    fn bind_metadata(&self, meta_id: u32) -> *mut c_void {
        // SAFETY: as bind_node.
        unsafe {
            registry_bind(
                self.registry,
                meta_id,
                TYPE_METADATA.as_ptr().cast(),
                PW_VERSION_METADATA,
            )
        }
    }
}

const TYPE_NODE: &[u8] = b"PipeWire:Interface:Node\0";
const TYPE_CLIENT: &[u8] = b"PipeWire:Interface:Client\0";
const TYPE_METADATA: &[u8] = b"PipeWire:Interface:Metadata\0";

unsafe extern "C" fn on_core_done(data: *mut c_void, _id: u32, seq: c_int) {
    // SAFETY: data is the ConnShared registered with the listener; it lives as
    // long as the Connection that owns the Arc.
    let shared = &*(data as *const ConnShared);
    if seq == shared.sync_expect.load(Ordering::SeqCst) {
        let mut done = shared.sync_done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        shared.sync_cv.notify_all();
    }
}

unsafe extern "C" fn on_core_ping(data: *mut c_void, id: u32, seq: c_int) {
    // SAFETY: data is the ConnShared; pong answers the server's keepalive.
    let shared = &*(data as *const ConnShared);
    let core = shared.core.load(Ordering::SeqCst) as *mut c_void;
    unsafe { core_call_pong(core, id, seq) };
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: the loop is stopped first so no callback runs afterwards,
        // then the core, context and loop are destroyed once each in reverse
        // order. The listener buffers and the EnumState they point into are
        // still alive here because field drops run after this method.
        unsafe {
            (self.api.pw_thread_loop_stop)(self.thread_loop);
            (self.api.pw_core_disconnect)(self.core);
            (self.api.pw_context_destroy)(self.context);
            (self.api.pw_thread_loop_destroy)(self.thread_loop);
        }
    }
}

// ---------------------------------------------------------------------------
// Registry scan.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ClientInfo {
    id: u32,
    pid: u32,
    name: String,
}

#[derive(Clone, Debug)]
struct NodeGlobal {
    id: u32,
    media_class: String,
    name: String,
    object_serial: Option<String>,
}

#[derive(Default)]
struct NodeInfo {
    id: u32,
    client_id: u32,
    name: String,
    desc: String,
    object_serial: Option<String>,
    sample_rate: u32,
    channels: u16,
}

struct Registry {
    snapshot: Option<EnumState>,
    // Some session managers pause a capture stream on target removal rather
    // than transitioning it to unconnected. Track the actual registry removals
    // too, including a later reuse of the same id.
    watch: Option<Watch>,
}

struct Watch {
    nodes: Vec<u32>,
    mix: Arc<Mutex<Mix>>,
}

#[derive(Default)]
struct EnumState {
    client_globals: Vec<u32>,
    node_globals: Vec<NodeGlobal>,
    metadata_globals: Vec<u32>,
    client_infos: Vec<ClientInfo>,
    node_infos: Vec<NodeInfo>,
    metadata_props: Vec<(String, String)>,
}

unsafe extern "C" fn on_registry_global(
    data: *mut c_void,
    id: u32,
    _permissions: u32,
    type_name: *const c_char,
    _version: u32,
    props: *const SpaDict,
) {
    // SAFETY: data is the connection's registry; type_name/props are owned by
    // the server for the duration of the callback.
    if type_name.is_null() {
        return;
    }
    let mut guard = (&*data.cast::<Mutex<Registry>>())
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.snapshot.as_mut() else {
        return;
    };
    let ty = std::ffi::CStr::from_ptr(type_name)
        .to_string_lossy()
        .into_owned();
    if ty == "PipeWire:Interface:Node" {
        let media_class = dict_get(props, "media.class").unwrap_or_default();
        let name = dict_get(props, "node.name").unwrap_or_default();
        let object_serial = dict_get(props, "object.serial")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        state.node_globals.push(NodeGlobal {
            id,
            media_class,
            name,
            object_serial,
        });
    } else if ty == "PipeWire:Interface:Client" {
        state.client_globals.push(id);
    } else if ty == "PipeWire:Interface:Metadata" {
        state.metadata_globals.push(id);
    }
}

unsafe extern "C" fn on_registry_remove(data: *mut c_void, id: u32) {
    // SAFETY: the connection owns the snapshot until all callbacks stop.
    let mut guard = (&*data.cast::<Mutex<Registry>>())
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(watch) = &guard.watch {
        if let Ok(index) = watch.nodes.binary_search(&id) {
            watch
                .mix
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .state(index, 0);
        }
    }
    let Some(state) = guard.snapshot.as_mut() else {
        return;
    };
    state.client_globals.retain(|&client| client != id);
    state.node_globals.retain(|node| node.id != id);
    state.client_infos.retain(|client| client.id != id);
    state.node_infos.retain(|node| node.id != id);
}

unsafe extern "C" fn on_node_info(data: *mut c_void, info: *const PwNodeInfo) {
    // SAFETY: data is the connection's registry; info is owned by the server
    // for the call.
    if info.is_null() {
        return;
    }
    let mut guard = (&*data.cast::<Mutex<Registry>>())
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.snapshot.as_mut() else {
        return;
    };
    let info = &*info;
    let props = info.props;
    let client_id = dict_get_u32(props, "client.id").unwrap_or(0);
    let name = dict_get(props, "node.name").unwrap_or_default();
    let desc = dict_get(props, "node.description").unwrap_or_default();
    let object_serial = dict_get(props, "object.serial")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let sample_rate = dict_get_u32(props, "audio.rate")
        .or_else(|| {
            dict_get(props, "node.rate").and_then(|rate| {
                rate.split('/')
                    .nth(1)
                    .or_else(|| rate.split('/').next())
                    .and_then(|v| v.trim().parse::<u32>().ok())
            })
        })
        .filter(|&r| r > 0)
        .unwrap_or(CAPTURE_RATE);
    let channels = dict_get_u32(props, "audio.channels")
        .filter(|&c| c > 0 && c <= u16::MAX as u32)
        .map(|c| c as u16)
        .unwrap_or(CAPTURE_CHANNELS);
    state.node_infos.push(NodeInfo {
        id: info.id,
        client_id,
        name,
        desc,
        object_serial,
        sample_rate,
        channels,
    });
}

unsafe extern "C" fn on_client_info(data: *mut c_void, info: *const PwClientInfo) {
    // SAFETY: data is the connection's registry; info is owned by the server
    // for the call.
    if info.is_null() {
        return;
    }
    let mut guard = (&*data.cast::<Mutex<Registry>>())
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.snapshot.as_mut() else {
        return;
    };
    let info = &*info;
    let props = info.props;
    let pid = dict_get_u32(props, "application.process.id").unwrap_or(0);
    let name = dict_get(props, "application.name").unwrap_or_default();
    state.client_infos.push(ClientInfo {
        id: info.id,
        pid,
        name,
    });
}

unsafe extern "C" fn on_metadata_property(
    data: *mut c_void,
    _subject: u32,
    key: *const c_char,
    _type: *const c_char,
    value: *const c_char,
) -> c_int {
    // SAFETY: data is the connection's registry; key/value are owned by the
    // server.
    if key.is_null() || value.is_null() {
        return 0;
    }
    let mut guard = (&*data.cast::<Mutex<Registry>>())
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.snapshot.as_mut() else {
        return 0;
    };
    let k = std::ffi::CStr::from_ptr(key).to_string_lossy().into_owned();
    let v = std::ffi::CStr::from_ptr(value)
        .to_string_lossy()
        .into_owned();
    state.metadata_props.push((k, v));
    0
}

/// The snapshot is taken under a mutex. Listeners on a long-lived capture stop
/// accumulating registry events once it is taken.
fn scan_registry(watch: Option<Watch>) -> Result<(Connection, EnumState), String> {
    static CLIENT_EVENTS: PwClientEvents = PwClientEvents {
        version: PW_VERSION_CLIENT_EVENTS,
        info: Some(on_client_info),
        permissions: None,
    };
    static NODE_EVENTS: PwNodeEvents = PwNodeEvents {
        version: PW_VERSION_NODE_EVENTS,
        info: Some(on_node_info),
        param: None,
    };
    static METADATA_EVENTS: PwMetadataEvents = PwMetadataEvents {
        version: PW_VERSION_METADATA_EVENTS,
        property: Some(on_metadata_property),
    };
    let mut conn = Connection::connect()?;
    conn.scan.lock().unwrap_or_else(|e| e.into_inner()).watch = watch;
    conn.sync()?;
    let state_ptr = std::ptr::from_ref(&*conn.scan).cast_mut().cast();
    let (clients, nodes, metadata) = {
        let guard = conn.scan.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard
            .snapshot
            .as_ref()
            .ok_or("PipeWire registry closed during scan")?;
        (
            state.client_globals.clone(),
            state.node_globals.clone(),
            state.metadata_globals.clone(),
        )
    };
    conn.lock();
    // SAFETY: the loop is locked. Each hook and the callback state stay
    // allocated until after the connection stops the loop and destroys the
    // core. All event tables are static.
    unsafe {
        for id in clients {
            let proxy = conn.bind_client(id);
            if !proxy.is_null() {
                client_add_listener(proxy, conn.hook(), &CLIENT_EVENTS, state_ptr);
            }
        }
        for node in nodes {
            if node.media_class != "Stream/Output/Audio" && node.media_class != "Audio/Sink" {
                continue;
            }
            let proxy = conn.bind_node(node.id);
            if !proxy.is_null() {
                node_add_listener(proxy, conn.hook(), &NODE_EVENTS, state_ptr);
            }
        }
        for id in metadata {
            let proxy = conn.bind_metadata(id);
            if !proxy.is_null() {
                metadata_add_listener(proxy, conn.hook(), &METADATA_EVENTS, state_ptr);
            }
        }
    }
    conn.unlock();
    conn.sync()?;
    let state = conn
        .scan
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot
        .take()
        .ok_or("PipeWire registry closed during scan")?;
    Ok((conn, state))
}

/// The name of the server's current default output device, read from the
/// `default.audio.sink` metadata the session manager publishes.
fn default_sink_name(state: &EnumState) -> Option<String> {
    state
        .metadata_props
        .iter()
        .find(|(key, _)| key == "default.audio.sink")
        .and_then(|(_, value)| extract_metadata_name(value))
}

/// Lists every capturable desktop audio source the server knows about: one
/// monitor per output device plus one source per application that owns an
/// audio output stream.
pub fn enumerate() -> Result<Vec<AudioDeviceInfo>, String> {
    let (conn, state) = scan_registry(None)?;
    let default_name = default_sink_name(&state);
    let mut devices: Vec<AudioDeviceInfo> = Vec::new();
    for node in &state.node_infos {
        let class = state
            .node_globals
            .iter()
            .find(|g| g.id == node.id)
            .map(|g| g.media_class.clone())
            .unwrap_or_default();
        let (kind, application, process_id) = match class.as_str() {
            "Audio/Sink" => (DeviceKind::Monitor, None, None),
            "Stream/Output/Audio" => {
                let client = state.client_infos.iter().find(|c| c.id == node.client_id);
                let pid = client.map(|c| c.pid).filter(|p| *p != 0);
                if pid.is_none() {
                    continue;
                }
                let name = client
                    .map(|c| c.name.clone())
                    .filter(|n| !n.is_empty())
                    .or_else(|| {
                        if node.name.is_empty() {
                            None
                        } else {
                            Some(node.name.clone())
                        }
                    });
                (DeviceKind::Application, name, pid)
            }
            _ => continue,
        };
        let description = if node.desc.is_empty() {
            node.name.clone()
        } else {
            node.desc.clone()
        };
        let is_default = kind == DeviceKind::Monitor
            && default_name.is_some()
            && default_name.as_deref() == Some(node.name.as_str());
        devices.push(AudioDeviceInfo {
            node_id: node.id,
            name: if node.name.is_empty() {
                format!("node {}", node.id)
            } else {
                node.name.clone()
            },
            description: if description.is_empty() {
                String::new()
            } else {
                description
            },
            kind,
            application,
            process_id,
            sample_rate: node.sample_rate.max(1),
            channels: node.channels.max(1),
            is_default,
        });
    }
    devices.sort_by(|a, b| {
        (b.is_default, a.kind.label(), &a.name, a.node_id).cmp(&(
            a.is_default,
            b.kind.label(),
            &b.name,
            b.node_id,
        ))
    });
    devices.dedup_by_key(|d| d.node_id);
    drop(conn);
    Ok(devices)
}

// ---------------------------------------------------------------------------
// Capture.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Input {
    format: Option<u32>,
    active: bool,
    // Number of samples this input has contributed beyond the read head.
    cursor: usize,
}

/// One ring shared by every tap. Each tap adds into the same time interval, so
/// the readable prefix is the audio every selected source contributed together,
/// whatever order the callbacks arrive in.
struct Mix {
    samples: VecDeque<f32>,
    inputs: Vec<Input>,
    sample_rate: u32,
    channels: u16,
    limit: Option<usize>,
    captured: u64,
    peak_bytes: u64,
    failure: Option<&'static str>,
    disconnected: bool,
    started: bool,
}

impl Mix {
    fn new(
        count: usize,
        sample_rate: u32,
        channels: u16,
        limit: Option<usize>,
    ) -> Result<Self, String> {
        if count == 0 {
            return Err("desktop audio needs at least one source".into());
        }
        let channels = channels.max(1);
        let sample_rate = sample_rate.max(1);
        if limit.is_some_and(|size| size < channels as usize) {
            return Err("the desktop audio queue budget cannot hold one frame".into());
        }
        let mut inputs = Vec::new();
        inputs
            .try_reserve_exact(count)
            .map_err(|_| "cannot allocate desktop audio inputs")?;
        inputs.resize_with(count, Input::default);
        Ok(Self {
            samples: VecDeque::new(),
            inputs,
            sample_rate,
            channels,
            limit,
            captured: 0,
            peak_bytes: 0,
            failure: None,
            disconnected: false,
            started: false,
        })
    }

    fn set_limit(&mut self, limit: Option<usize>) {
        self.limit = limit.map(|size| size.max(self.channels as usize));
    }

    fn queued_bytes(&self) -> u64 {
        (self.samples.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64)
    }

    fn state(&mut self, index: usize, state: c_int) {
        let input = &mut self.inputs[index];
        if state == STREAMING && !input.active {
            // A paused tap rejoins at the live edge, never on top of audio
            // recorded while that tap was silent.
            input.cursor = self.samples.len();
        }
        input.active = state == STREAMING;
        if state <= 0 {
            self.disconnected = true;
        }
    }

    fn extend(&mut self, end: usize) -> Result<(), &'static str> {
        if self.limit.is_some_and(|limit| end > limit) {
            return Err("desktop audio queue overflow: the reader fell behind the capture budget");
        }
        let len = self.samples.len();
        if end > self.samples.capacity() {
            let next = self.samples.capacity().saturating_mul(2).max(end);
            let target = next.min(self.limit.unwrap_or(usize::MAX));
            self.samples
                .try_reserve_exact(target - len)
                .map_err(|_| "desktop audio queue allocation failed")?;
        }
        if end > len {
            self.samples.resize(end, 0.0);
            self.captured = self
                .captured
                .saturating_add(((end - len) / self.channels as usize) as u64);
        }
        self.peak_bytes = self.peak_bytes.max(self.queued_bytes());
        Ok(())
    }

    fn mix(&mut self, index: usize, raw: &[u8], empty: bool) -> Result<(), &'static str> {
        let result = self.add_pcm(index, raw, empty);
        if let Err(error) = result {
            self.failure.get_or_insert(error);
        }
        result
    }

    fn add_pcm(&mut self, index: usize, raw: &[u8], empty: bool) -> Result<(), &'static str> {
        if !self.started || self.failure.is_some() || raw.is_empty() {
            return Ok(());
        }
        let input = &self.inputs[index];
        if !input.active {
            return Ok(());
        }
        let format = input.format.ok_or("PipeWire sent PCM without a format")?;
        let width = match format {
            SPA_AUDIO_FORMAT_S16_LE => 2,
            SPA_AUDIO_FORMAT_S32_LE | SPA_AUDIO_FORMAT_F32_LE => 4,
            _ => return Err("unsupported PipeWire PCM format"),
        };
        if raw.len() % (width * self.channels as usize) != 0 {
            return Err("incomplete frame in the PipeWire buffer");
        }
        let start = input.cursor;
        let end = start
            .checked_add(raw.len() / width)
            .ok_or("desktop audio queue size overflow")?;
        self.extend(end)?;
        if !empty {
            for (destination, bytes) in self
                .samples
                .range_mut(start..end)
                .zip(raw.chunks_exact(width))
            {
                let value = match format {
                    SPA_AUDIO_FORMAT_S16_LE => {
                        i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0
                    }
                    SPA_AUDIO_FORMAT_S32_LE => {
                        i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32
                            / 2147483648.0
                    }
                    _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                };
                *destination += value;
                if !destination.is_finite() {
                    return Err("non-finite sample in the desktop audio mix");
                }
            }
        }
        self.inputs[index].cursor = end;
        Ok(())
    }

    fn read(&mut self) -> Result<Vec<f32>, String> {
        if let Some(error) = self.failure {
            return Err(error.into());
        }
        let count = self
            .inputs
            .iter()
            .filter(|input| input.active)
            .map(|input| input.cursor)
            .min()
            .unwrap_or(self.samples.len());
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| "cannot allocate desktop audio output")?;
        // Clamp once after summing all contributions, preserving cancellation.
        out.extend(
            self.samples
                .drain(..count)
                .map(|sample| sample.clamp(-1.0, 1.0)),
        );
        for input in &mut self.inputs {
            input.cursor = input.cursor.saturating_sub(count);
        }
        Ok(out)
    }
}

struct Tap {
    api: &'static Api,
    stream: Ptr,
    index: usize,
    mix: Arc<Mutex<Mix>>,
}

unsafe extern "C" fn on_stream_state(
    data: Ptr,
    _old: c_int,
    state: c_int,
    _message: *const c_char,
) {
    // SAFETY: the tap is allocated before registration and outlives the stream.
    let tap = &*data.cast::<Tap>();
    let mut mix = tap.mix.lock().unwrap_or_else(|e| e.into_inner());
    mix.state(tap.index, state);
}

unsafe extern "C" fn on_stream_param_changed(data: Ptr, id: u32, param: *const u8) {
    // The negotiated format arrives as SPA_PARAM_FORMAT on a capture tap; some
    // servers deliver it under SPA_PARAM_ENUM_FORMAT, so both are accepted.
    if id != SPA_PARAM_FORMAT && id != SPA_PARAM_ENUM_FORMAT {
        return;
    }
    // SAFETY: the tap outlives its stream. A non-null pod is valid here.
    let tap = &*data.cast::<Tap>();
    let mut mix = tap.mix.lock().unwrap_or_else(|e| e.into_inner());
    if param.is_null() {
        mix.inputs[tap.index].format = None;
        return;
    }
    let expected_rate = mix.sample_rate;
    let expected_channels = mix.channels as u32;
    match pod_bytes(param).and_then(parse_audio_format_pod) {
        Some((
            fmt @ (SPA_AUDIO_FORMAT_F32_LE | SPA_AUDIO_FORMAT_S32_LE | SPA_AUDIO_FORMAT_S16_LE),
            rate,
            channels,
        )) if rate == expected_rate && channels == expected_channels => {
            mix.inputs[tap.index].format = Some(fmt);
        }
        _ => mix.failure = Some("PipeWire did not negotiate the requested PCM format"),
    }
}

/// SAFETY: buffer is dequeued from this tap and remains valid until requeued.
unsafe fn receive(tap: &Tap, buffer: *mut PwBuffer) -> Result<(), &'static str> {
    let spa = (*buffer)
        .buffer
        .as_ref()
        .ok_or("missing PipeWire audio buffer")?;
    if spa.n_datas != 1 {
        return Err("expected one interleaved PipeWire audio plane");
    }
    let data = spa.datas.as_ref().ok_or("missing PipeWire audio plane")?;
    let chunk = data.chunk.as_ref().ok_or("missing PipeWire audio chunk")?;
    if chunk.size == 0 {
        return Ok(());
    }
    if chunk.flags & 1 != 0 {
        return Err("corrupt PipeWire audio chunk");
    }
    let capacity = data.maxsize as usize;
    let size = chunk.size as usize;
    if size > capacity || capacity > isize::MAX as usize {
        return Err("invalid PipeWire audio chunk size");
    }
    let offset = chunk.offset as usize % capacity;
    if size > capacity - offset {
        return Err("PipeWire audio chunk exceeds its mapped storage");
    }
    let mut ptr = data.data;
    let mut mapping = None;
    if ptr.is_null() && matches!(data.kind, 2 | 3) && (0..=c_int::MAX as i64).contains(&data.fd) {
        // A native file-backed plane may require explicit mapping. Use the
        // host page size, including on systems with large kernel pages.
        let page = unsafe { getpagesize() };
        if page <= 0 {
            return Err("cannot determine the audio mapping page size");
        }
        let delta = data.mapoffset as usize % page as usize;
        let len = capacity
            .checked_add(delta)
            .ok_or("PipeWire mapping size overflow")?;
        let base = data.mapoffset as i64 - delta as i64;
        // SAFETY: a null address lets the kernel choose, the length and offset
        // are the checked buffer span, and the descriptor is the plane's.
        let mapped = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, data.fd as c_int, base) };
        if mapped as isize == -1 {
            return Err("could not map the PipeWire audio buffer");
        }
        ptr = mapped.cast::<u8>().add(delta);
        mapping = Some((mapped, len));
    }
    if ptr.is_null() {
        return Err("unmapped PipeWire audio buffer");
    }
    // SAFETY: the bounds above apply to both the provided and mapped planes.
    let raw = std::slice::from_raw_parts(ptr.add(offset), size);
    let result =
        tap.mix
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mix(tap.index, raw, chunk.flags & 2 != 0);
    if let Some((mapped, len)) = mapping {
        // SAFETY: the mapping came from this function's own mmap call.
        unsafe { munmap(mapped, len) };
    }
    result
}

unsafe extern "C" fn on_stream_process(data: Ptr) {
    // SAFETY: all callbacks run on the locked thread loop. The tap and stream
    // remain valid until the capture explicitly destroys the stream.
    let tap = &*data.cast::<Tap>();
    loop {
        let buffer = (tap.api.pw_stream_dequeue_buffer)(tap.stream);
        if buffer.is_null() {
            break;
        }
        let result = receive(tap, buffer);
        let queued = (tap.api.pw_stream_queue_buffer)(tap.stream, buffer);
        if let Err(error) = result {
            tap.mix
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .failure
                .get_or_insert(error);
        }
        if queued < 0 {
            tap.mix
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .failure
                .get_or_insert("could not return the PipeWire audio buffer");
            break;
        }
    }
}

/// Resolved PipeWire target metadata used to build capture stream properties.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TapTarget {
    node_id: u32,
    object_serial: Option<String>,
    node_name: String,
    is_sink_monitor: bool,
}

fn is_sink_monitor_class(media_class: &str) -> bool {
    media_class == "Audio/Sink" || media_class == "Audio/Duplex"
}

fn resolve_target_object(target: &TapTarget) -> Result<&str, String> {
    if let Some(serial) = target
        .object_serial
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(serial);
    }
    let name = target.node_name.trim();
    if !name.is_empty() {
        return Ok(name);
    }
    Err(format!(
        "PipeWire audio node {} has no target.object identifier",
        target.node_id
    ))
}

/// Builds the PipeWire capture stream properties for `target`.
///
/// Capturing a sink monitor (`Audio/Sink`) requires `stream.capture.sink=true`,
/// and selecting a specific node uses `target.object` (preferring `object.serial`,
/// falling back to `node.name`) paired with `PW_ID_ANY` in `pw_stream_connect`
/// rather than the deprecated `target_id` parameter.
fn stream_properties_for_target(target: &TapTarget) -> Result<Vec<(&'static str, String)>, String> {
    let target_object = resolve_target_object(target)?.to_owned();
    let mut props = vec![
        ("media.type", "Audio".to_owned()),
        ("media.category", "Capture".to_owned()),
        ("media.role", "Production".to_owned()),
        ("media.class", "Stream/Input/Audio".to_owned()),
        ("target.object", target_object),
        ("node.dont-reconnect", "true".to_owned()),
        ("node.dont-fallback", "true".to_owned()),
    ];
    if target.is_sink_monitor {
        props.push(("stream.capture.sink", "true".to_owned()));
    }
    Ok(props)
}

/// A live desktop audio capture: one or more tapped sources mixed into one
/// timeline the caller drains.
pub struct DesktopCapture {
    conn: Connection,
    // Each callback holds a stable address, including during partial startup.
    taps: Vec<Box<Tap>>,
    mix: Arc<Mutex<Mix>>,
    pub sample_rate: u32,
    pub channels: u16,
}

// SAFETY: stream mutation and destruction are confined to the locked loop.
// Callbacks access immutable tap fields and share only the mutex mix.
unsafe impl Send for DesktopCapture {}

impl DesktopCapture {
    /// Taps every named node exactly once using the node's native format when
    /// available (falling back to 48 kHz stereo). `sample_limit` is the
    /// aggregate queue budget in interleaved samples; `None` is uncapped.
    pub fn open(node_ids: &[u32], sample_limit: Option<usize>) -> Result<Self, String> {
        Self::open_with_format(node_ids, None, None, sample_limit)
    }

    /// Taps every named node exactly once at an explicit or native sample rate
    /// and channel count. `sample_limit` of `None` keeps the queue uncapped
    /// (YOLO mode) while every allocation remains fallible.
    pub fn open_with_format(
        node_ids: &[u32],
        requested_rate: Option<u32>,
        requested_channels: Option<u16>,
        sample_limit: Option<usize>,
    ) -> Result<Self, String> {
        if node_ids.is_empty() {
            return Err("desktop audio capture needs at least one source".into());
        }
        if node_ids.iter().any(|id| *id == 0 || *id == u32::MAX) {
            return Err("a specific PipeWire audio node is required".into());
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(node_ids.len())
            .map_err(|_| "cannot allocate the desktop audio node list")?;
        ids.extend_from_slice(node_ids);
        ids.sort_unstable();
        ids.dedup();
        let (conn, state) = scan_registry(None)?;
        let mut targets = Vec::new();
        targets
            .try_reserve_exact(ids.len())
            .map_err(|_| "cannot allocate the desktop audio target list")?;
        for &id in &ids {
            let Some(global) = state.node_globals.iter().find(|node| node.id == id) else {
                return Err(format!("PipeWire audio node {id} is unavailable"));
            };
            let info = state.node_infos.iter().find(|n| n.id == id);
            let object_serial = info
                .and_then(|n| n.object_serial.as_deref())
                .or(global.object_serial.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let node_name = info
                .map(|n| n.name.as_str())
                .filter(|s| !s.is_empty())
                .or(Some(global.name.as_str()).filter(|s| !s.is_empty()))
                .unwrap_or("")
                .to_owned();
            targets.push(TapTarget {
                node_id: id,
                object_serial,
                node_name,
                is_sink_monitor: is_sink_monitor_class(&global.media_class),
            });
        }
        let native_rate = ids
            .iter()
            .filter_map(|id| state.node_infos.iter().find(|n| n.id == *id))
            .map(|n| n.sample_rate)
            .filter(|&r| r > 0)
            .max()
            .unwrap_or(CAPTURE_RATE);
        let native_channels = ids
            .iter()
            .filter_map(|id| state.node_infos.iter().find(|n| n.id == *id))
            .map(|n| n.channels)
            .filter(|&c| c > 0)
            .max()
            .unwrap_or(CAPTURE_CHANNELS);
        let sample_rate = requested_rate.filter(|&r| r > 0).unwrap_or(native_rate);
        let channels = requested_channels
            .filter(|&c| c > 0)
            .unwrap_or(native_channels);
        let mix = Arc::new(Mutex::new(Mix::new(
            ids.len(),
            sample_rate,
            channels,
            sample_limit,
        )?));
        conn.scan.lock().unwrap_or_else(|e| e.into_inner()).watch = Some(Watch {
            nodes: ids,
            mix: mix.clone(),
        });
        let mut capture = Self {
            conn,
            taps: Vec::new(),
            mix,
            sample_rate,
            channels,
        };
        capture
            .taps
            .try_reserve_exact(targets.len())
            .map_err(|_| "cannot allocate desktop audio streams")?;
        // Connect all taps under one loop lock. No callback can race a
        // partially populated tap table, including when a later bind fails.
        capture.conn.lock();
        let result = targets
            .iter()
            .try_for_each(|target| capture.connect_tap(target));
        capture.conn.unlock();
        result?;
        let deadline = std::time::Instant::now() + NEGOTIATION_TIMEOUT;
        loop {
            {
                let mut mix = capture.mix.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(error) = mix.failure {
                    return Err(error.into());
                }
                if mix.disconnected {
                    return Err("the PipeWire audio node disconnected during setup".into());
                }
                if mix.inputs.iter().all(|input| input.format.is_some()) {
                    mix.started = true;
                    break;
                }
            }
            if std::time::Instant::now() >= deadline {
                return Err("a PipeWire capture stream never negotiated a format".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        Ok(capture)
    }

    fn connect_tap(&mut self, target: &TapTarget) -> Result<(), String> {
        static EVENTS: PwStreamEvents = PwStreamEvents {
            version: PW_VERSION_STREAM_EVENTS,
            destroy: None,
            state_changed: Some(on_stream_state),
            control_info: None,
            io_changed: None,
            param_changed: Some(on_stream_param_changed),
            add_buffer: None,
            remove_buffer: None,
            process: Some(on_stream_process),
            drained: None,
            command: None,
            trigger_done: None,
        };
        let prop_entries = stream_properties_for_target(target)?;
        let api = self.conn.api;
        // SAFETY: passing null creates an empty pw_properties dictionary that
        // we populate with NUL-terminated CStrings and transfer to pw_stream_new
        // (or free via pw_properties_free on error).
        let props = unsafe { (api.pw_properties_new)(std::ptr::null::<c_char>()) };
        if props.is_null() {
            return Err("could not allocate PipeWire stream properties".into());
        }
        for (key, value) in &prop_entries {
            let key_c = match CString::new(*key) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { (api.pw_properties_free)(props) };
                    return Err(format!("invalid PipeWire property key: {key}"));
                }
            };
            let val_c = match CString::new(value.as_str()) {
                Ok(c) => c,
                Err(_) => {
                    unsafe { (api.pw_properties_free)(props) };
                    return Err(format!("invalid PipeWire property value for {key}"));
                }
            };
            let set_rc = unsafe { (api.pw_properties_set)(props, key_c.as_ptr(), val_c.as_ptr()) };
            if set_rc < 0 {
                unsafe { (api.pw_properties_free)(props) };
                return Err(format!("could not set PipeWire stream property {key}"));
            }
        }
        // SAFETY: the loop is locked. pw_stream_new takes ownership of props.
        let stream =
            unsafe { (api.pw_stream_new)(self.conn.core, c"Desktop audio".as_ptr(), props) };
        if stream.is_null() {
            return Err(format!(
                "could not create a capture stream for node {}",
                target.node_id
            ));
        }
        let tap = Box::new(Tap {
            api,
            stream,
            index: self.taps.len(),
            mix: self.mix.clone(),
        });
        let data = std::ptr::from_ref(&*tap).cast_mut().cast();
        self.taps.push(tap);
        let hook = self.conn.hook();
        let pods = [
            SPA_AUDIO_FORMAT_F32_LE,
            SPA_AUDIO_FORMAT_S32_LE,
            SPA_AUDIO_FORMAT_S16_LE,
        ]
        .map(|format| build_audio_enum_format_pod(format, self.sample_rate, self.channels.into()));
        let params: Vec<*const u8> = pods.iter().map(|pod| pod.as_ptr()).collect();
        // SAFETY: the event table, hook, tap and stream outlive registration.
        // The server copies the parameter pods during this call. Target selection
        // uses the `target.object` stream property with PW_ID_ANY rather than
        // the deprecated `target_id` argument.
        let result = unsafe {
            (api.pw_stream_add_listener)(stream, hook, &EVENTS, data);
            (api.pw_stream_connect)(
                stream,
                PW_DIRECTION_INPUT,
                PW_ID_ANY,
                PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS,
                params.as_ptr(),
                params.len() as u32,
            )
        };
        if result < 0 {
            return Err(format!(
                "pw_stream_connect to node {} failed: {result}",
                target.node_id
            ));
        }
        Ok(())
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Returns complete mixed frames since the previous read. Queue and
    /// conversion errors remain sticky so a reader cannot publish a gap.
    pub fn read(&self) -> Result<Vec<f32>, String> {
        self.mix.lock().unwrap_or_else(|e| e.into_inner()).read()
    }

    pub fn frames_captured(&self) -> u64 {
        self.mix.lock().unwrap_or_else(|e| e.into_inner()).captured
    }

    pub fn is_running(&self) -> bool {
        let mix = self.mix.lock().unwrap_or_else(|e| e.into_inner());
        mix.failure.is_none() && !mix.disconnected
    }

    pub fn queue_limit_samples(&self) -> Option<usize> {
        self.mix.lock().unwrap_or_else(|e| e.into_inner()).limit
    }

    pub fn set_queue_limit_samples(&self, limit: Option<usize>) {
        self.mix
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_limit(limit);
    }

    pub fn queued_memory_bytes(&self) -> u64 {
        self.mix
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queued_bytes()
    }

    pub fn peak_memory_bytes(&self) -> u64 {
        let mix = self.mix.lock().unwrap_or_else(|e| e.into_inner());
        mix.peak_bytes.max(mix.queued_bytes())
    }
}

impl Drop for DesktopCapture {
    fn drop(&mut self) {
        self.conn.lock();
        // SAFETY: each created stream is owned exactly once, including failed
        // starts. Its callbacks and hook storage outlive destruction.
        for tap in &self.taps {
            unsafe {
                (tap.api.pw_stream_disconnect)(tap.stream);
                (tap.api.pw_stream_destroy)(tap.stream);
            }
        }
        self.conn.unlock();
    }
}
#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn sink_monitor_stream_sets_capture_sink_and_target_object_serial() {
        let target = TapTarget {
            node_id: 45,
            object_serial: Some("88".to_owned()),
            node_name: "dl-test-sink".to_owned(),
            is_sink_monitor: is_sink_monitor_class("Audio/Sink"),
        };
        assert!(target.is_sink_monitor);
        let props = stream_properties_for_target(&target).expect("sink monitor properties");
        assert!(props.contains(&("media.class", "Stream/Input/Audio".to_owned())));
        assert!(props.contains(&("media.type", "Audio".to_owned())));
        assert!(props.contains(&("media.category", "Capture".to_owned())));
        assert!(props.contains(&("stream.capture.sink", "true".to_owned())));
        assert!(props.contains(&("target.object", "88".to_owned())));
        assert!(props.contains(&("node.dont-reconnect", "true".to_owned())));
        assert!(props.contains(&("node.dont-fallback", "true".to_owned())));
    }

    #[test]
    fn sink_monitor_falls_back_to_node_name_when_serial_absent() {
        let target = TapTarget {
            node_id: 45,
            object_serial: None,
            node_name: "dl-test-sink".to_owned(),
            is_sink_monitor: is_sink_monitor_class("Audio/Sink"),
        };
        let props = stream_properties_for_target(&target).expect("fallback to node.name");
        assert!(props.contains(&("stream.capture.sink", "true".to_owned())));
        assert!(props.contains(&("target.object", "dl-test-sink".to_owned())));
    }

    #[test]
    fn application_stream_omits_capture_sink_property() {
        let target = TapTarget {
            node_id: 62,
            object_serial: Some("103".to_owned()),
            node_name: "app-playback".to_owned(),
            is_sink_monitor: is_sink_monitor_class("Stream/Output/Audio"),
        };
        assert!(!target.is_sink_monitor);
        let props = stream_properties_for_target(&target).expect("application properties");
        assert!(props.contains(&("target.object", "103".to_owned())));
        assert!(
            !props.iter().any(|(k, _)| *k == "stream.capture.sink"),
            "application output streams must not set stream.capture.sink"
        );
    }

    #[test]
    fn missing_target_object_identifier_is_rejected() {
        let target = TapTarget {
            node_id: 99,
            object_serial: None,
            node_name: String::new(),
            is_sink_monitor: true,
        };
        assert!(stream_properties_for_target(&target).is_err());
    }
}

#[cfg(test)]
mod live_probe {
    use super::*;

    #[test]
    fn live_enumerate() {
        match enumerate() {
            Ok(devices) => {
                println!("library = {}", library_version());
                for d in &devices {
                    println!(
                        "node={} kind={} name={} desc={} app={:?} pid={:?} default={}",
                        d.node_id,
                        d.kind.label(),
                        d.name,
                        d.description,
                        d.application,
                        d.process_id.map(|p| p.to_string()).unwrap_or_default(),
                        d.is_default
                    );
                }
                assert!(!devices.is_empty(), "no desktop audio source found");
            }
            Err(e) => println!("enumerate failed: {e}"),
        }
    }
}

#[cfg(test)]
mod live_capture_probe {
    use super::*;

    #[test]
    fn live_capture_tap() {
        let devices = enumerate().expect("enumerate");
        for d in &devices {
            println!(
                "candidate node={} kind={} name={}",
                d.node_id,
                d.kind.label(),
                d.name
            );
        }
        let monitors: Vec<u32> = devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Monitor)
            .map(|d| d.node_id)
            .collect();
        let apps: Vec<u32> = devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Application)
            .map(|d| d.node_id)
            .collect();
        for target in monitors.iter().chain(apps.iter()) {
            println!("--- tapping node {target}");
            match DesktopCapture::open(&[*target], Some(48_000 * 2 * 2)) {
                Ok(capture) => {
                    std::thread::sleep(std::time::Duration::from_millis(800));
                    match capture.read() {
                        Ok(samples) => {
                            let peak = samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
                            println!(
                                "node {target}: samples={} peak={peak} captured={}",
                                samples.len(),
                                capture.frames_captured()
                            );
                        }
                        Err(e) => println!("node {target}: read failed: {e}"),
                    }
                }
                Err(e) => println!("node {target}: open failed: {e}"),
            }
        }
    }
}
