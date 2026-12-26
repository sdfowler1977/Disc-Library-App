// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Per-application audio capture and speaker control on Linux through the
//! native PipeWire client library.
//!
//! The C ABI is loaded on first use. A host without the library can run
//! unrelated workflows and gets a local error from the audio operation.
//!
//! Three capabilities are exposed:
//!
//! * `enumerate_sessions` lists every audio-producing process. A process is
//!   identified through its PipeWire *Client* object: the registry global for a
//!   client only carries `application.process.id` once the client is bound and
//!   its `info` callback fires, so the enumeration binds every client and every
//!   `Stream/Output/Audio` node, then correlates each node's `client.id` to the
//!   bound client's pid.
//! * `PerAppCapture` taps each requested output node once and sums its
//!   samples into one bounded, drainable 48 kHz stereo timeline.
//! * `MuteGuard` mutes the default render endpoint (the sink named by the
//!   `default.audio.sink` metadata) and restores the previous mute state when
//!   it drops, so an interrupted recording still unmutes the speakers.
//!
//! All protocol constants below were read from the PipeWire 0.1005 headers
//! (`spa/include/spa/...`, `src/pipewire/*.h`) and confirmed by compiling and
//! running a probe against a live session; the values the product ships are
//! those exact numbers.
//!
//! # Listener lifetime
//!
//! `spa_hook_list_append` zeroes and writes through the `spa_hook` pointer and
//! stores a *pointer* to the events vtable (it does not copy it), so every
//! listener needs a real, non-null hook buffer and a real events struct that
//! both outlive the listener. The core and registry listeners own their buffers
//! on the `Connection`, as do the per-object hooks. Event tables have static
//! storage. Connection teardown stops callbacks before releasing their data.

/// One audio-producing process observed on the server.
#[derive(Clone, Debug)]
pub struct AudioSession {
    pub pid: u32,
    pub name: String,
    pub node_id: u32,
    pub detail: String,
}

#[cfg(target_os = "linux")]
mod live {
    use super::AudioSession;
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    // -----------------------------------------------------------------------
    // Protocol constants (PipeWire 0.1005 / SPA, verified against the headers).
    // -----------------------------------------------------------------------

    const SPA_TYPE_BOOL: u32 = 2;
    const SPA_TYPE_ID: u32 = 3;
    const SPA_TYPE_INT: u32 = 4;
    const SPA_TYPE_OBJECT: u32 = 15;
    const SPA_TYPE_CHOICE: u32 = 19;
    const SPA_TYPE_OBJECT_PROPS: u32 = 0x40002;
    const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;

    const SPA_PARAM_PROPS: u32 = 2;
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

    const SPA_PROP_MUTE: u32 = 0x10004;

    const PW_DIRECTION_INPUT: c_int = 0;
    const PW_ID_CORE: u32 = 0;
    const PW_STREAM_FLAG_AUTOCONNECT: c_int = 1 << 0;
    const PW_STREAM_FLAG_MAP_BUFFERS: c_int = 1 << 2;

    const PW_VERSION_CORE_EVENTS: u32 = 1;
    const PW_VERSION_REGISTRY: u32 = 3;
    const PW_VERSION_REGISTRY_EVENTS: u32 = 0;
    const PW_VERSION_CLIENT: u32 = 3;
    const PW_VERSION_CLIENT_EVENTS: u32 = 0;
    const PW_VERSION_NODE: u32 = 3;
    const PW_VERSION_NODE_EVENTS: u32 = 0;
    const PW_VERSION_METADATA: u32 = 3;
    const PW_VERSION_METADATA_EVENTS: u32 = 0;
    const PW_VERSION_STREAM_EVENTS: u32 = 2;

    const TYPE_NODE: &[u8] = b"PipeWire:Interface:Node\0";
    const TYPE_CLIENT: &[u8] = b"PipeWire:Interface:Client\0";
    const TYPE_METADATA: &[u8] = b"PipeWire:Interface:Metadata\0";

    // -----------------------------------------------------------------------
    // Exported libpipewire entry points.
    // -----------------------------------------------------------------------

    type Ptr = *mut c_void;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> Ptr;
        fn dlsym(handle: Ptr, name: *const u8) -> Ptr;
        fn dlclose(handle: Ptr) -> c_int;
    }

    extern "C" {
        fn mmap(addr: Ptr, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> Ptr;
        fn munmap(addr: Ptr, len: usize) -> c_int;
        fn getpagesize() -> c_int;
    }

    // Each entry is declared once, alongside the symbol name it resolves.
    // An incomplete table can never be observed by a stream callback.
    macro_rules! audio_api {
        ($($name:ident: $ty:ty),+ $(,)?) => {
            struct Api {
                $($name: $ty,)+
            }

            impl Api {
                fn load(path: &CStr) -> Result<Self, String> {
                    // SAFETY: path is NUL terminated. RTLD_NOW resolves the
                    // library's own imports before returning a live handle.
                    let lib = unsafe { dlopen(path.as_ptr(), 2) };
                    if lib.is_null() {
                        return Err("per-application audio requires PipeWire: cannot load libpipewire-0.3.so.0".into());
                    }
                    Ok(Self {
                        $($name: {
                            // SAFETY: lib is live and this symbol name is NUL terminated.
                            let symbol = unsafe { dlsym(lib, concat!(stringify!($name), "\0").as_ptr()) };
                            if symbol.is_null() {
                                // SAFETY: no pointers have escaped this failed load.
                                unsafe { dlclose(lib) };
                                return Err(concat!("per-application audio requires PipeWire: missing ", stringify!($name)).into());
                            }
                            // SAFETY: each declaration below matches the named C ABI.
                            // The successful dlopen is retained for the process lifetime.
                            unsafe { std::mem::transmute::<Ptr, $ty>(symbol) }
                        },)+
                    })
                }
            }
        };
    }

    audio_api! {
        pw_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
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
        pw_stream_new: unsafe extern "C" fn(Ptr, *const c_char, Ptr) -> Ptr,
        pw_stream_destroy: unsafe extern "C" fn(Ptr),
        pw_stream_add_listener: unsafe extern "C" fn(Ptr, Ptr, *const PwStreamEvents, Ptr),
        pw_stream_connect: unsafe extern "C" fn(Ptr, c_int, u32, c_int, *const *const u8, u32) -> c_int,
        pw_stream_dequeue_buffer: unsafe extern "C" fn(Ptr) -> *mut PwBuffer,
        pw_stream_queue_buffer: unsafe extern "C" fn(Ptr, *mut PwBuffer) -> c_int,
        pw_stream_disconnect: unsafe extern "C" fn(Ptr) -> c_int,
    }

    fn audio_api() -> Result<&'static Api, String> {
        static API: OnceLock<Api> = OnceLock::new();
        static LOAD: Mutex<()> = Mutex::new(());
        if let Some(api) = API.get() {
            return Ok(api);
        }
        let _guard = LOAD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(api) = API.get() {
            return Ok(api);
        }
        let api = Api::load(c"libpipewire-0.3.so.0")?;
        // SAFETY: null argc/argv select the environment defaults. Initialization
        // is serialized and a failed load does not prevent a later retry.
        unsafe { (api.pw_init)(std::ptr::null_mut(), std::ptr::null_mut()) };
        Ok(API.get_or_init(|| api))
    }

    // -----------------------------------------------------------------------
    // repr(C) mirrors of the SPA/PipeWire structs the wire format depends on.
    // -----------------------------------------------------------------------

    /// The header every PipeWire object shares; the method vtables hang off
    /// `cb`.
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
        add_listener: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const PwCoreEvents,
                *mut c_void,
            ) -> c_int,
        >,
        hello: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
        sync: Option<unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int>,
        pong: Option<unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int>,
        error: Option<unsafe extern "C" fn(*mut c_void, u32, c_int, c_int, *const c_char) -> c_int>,
        get_registry: Option<unsafe extern "C" fn(*mut c_void, u32, usize) -> *mut c_void>,
        create_object: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *const c_char,
                *const c_char,
                u32,
                *const c_void,
                usize,
            ) -> *mut c_void,
        >,
        destroy: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    }

    #[repr(C)]
    struct PwRegistryMethods {
        version: u32,
        add_listener: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const PwRegistryEvents,
                *mut c_void,
            ) -> c_int,
        >,
        bind: Option<
            unsafe extern "C" fn(*mut c_void, u32, *const c_char, u32, usize) -> *mut c_void,
        >,
        destroy: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
    }

    #[repr(C)]
    struct PwClientMethods {
        version: u32,
        add_listener: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const PwClientEvents,
                *mut c_void,
            ) -> c_int,
        >,
    }

    #[repr(C)]
    struct PwNodeMethods {
        version: u32,
        add_listener: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const PwNodeEvents,
                *mut c_void,
            ) -> c_int,
        >,
        subscribe_params: Option<unsafe extern "C" fn(*mut c_void, *mut u32, u32) -> c_int>,
        enum_params:
            Option<unsafe extern "C" fn(*mut c_void, c_int, u32, u32, u32, *const u8) -> c_int>,
        set_param: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const u8) -> c_int>,
        send_command: Option<unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int>,
    }

    #[repr(C)]
    struct PwMetadataMethods {
        version: u32,
        add_listener: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const PwMetadataEvents,
                *mut c_void,
            ) -> c_int,
        >,
        set_property: Option<
            unsafe extern "C" fn(
                *mut c_void,
                u32,
                *const c_char,
                *const c_char,
                *const c_char,
            ) -> c_int,
        >,
        clear: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    }

    /// PW_VERSION_CORE_EVENTS is 1: the struct carries nine callbacks and the
    /// dispatcher reads all of them, so the mirror must declare all nine or the
    /// read runs past the end of the struct.
    #[repr(C)]
    struct PwCoreEvents {
        version: u32,
        info: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
        done: Option<unsafe extern "C" fn(*mut c_void, u32, c_int)>,
        ping: Option<unsafe extern "C" fn(*mut c_void, u32, c_int)>,
        error: Option<unsafe extern "C" fn(*mut c_void, u32, c_int, c_int, *const c_char)>,
        remove_id: Option<unsafe extern "C" fn(*mut c_void, u32)>,
        bound_id: Option<unsafe extern "C" fn(*mut c_void, u32, u32)>,
        add_mem: Option<unsafe extern "C" fn(*mut c_void, u32, u32, c_int, u32)>,
        remove_mem: Option<unsafe extern "C" fn(*mut c_void, u32)>,
        bound_props: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const SpaDict)>,
    }

    #[repr(C)]
    struct PwRegistryEvents {
        version: u32,
        global:
            Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char, u32, *const SpaDict)>,
        global_remove: Option<unsafe extern "C" fn(*mut c_void, u32)>,
    }

    #[repr(C)]
    struct PwClientEvents {
        version: u32,
        info: Option<unsafe extern "C" fn(*mut c_void, *const PwClientInfo)>,
        permissions: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const c_void)>,
    }

    #[repr(C)]
    struct PwNodeEvents {
        version: u32,
        info: Option<unsafe extern "C" fn(*mut c_void, *const PwNodeInfo)>,
        param: Option<unsafe extern "C" fn(*mut c_void, c_int, u32, u32, u32, *const u8)>,
    }

    #[repr(C)]
    struct PwMetadataEvents {
        version: u32,
        property: Option<
            unsafe extern "C" fn(
                *mut c_void,
                u32,
                *const c_char,
                *const c_char,
                *const c_char,
            ) -> c_int,
        >,
    }

    #[repr(C)]
    struct PwStreamEvents {
        version: u32,
        destroy: Option<unsafe extern "C" fn(*mut c_void)>,
        state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
        control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
        param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const u8)>,
        add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        process: Option<unsafe extern "C" fn(*mut c_void)>,
        drained: Option<unsafe extern "C" fn(*mut c_void)>,
        command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
        trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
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

    // -----------------------------------------------------------------------
    // Pure helpers: spa_dict lookup, pod building, pod parsing.
    // -----------------------------------------------------------------------

    fn dict_get(dict: *const SpaDict, want: &str) -> Option<String> {
        if dict.is_null() {
            return None;
        }
        // SAFETY: the caller guarantees the dict and its item array live for
        // the whole call; n_items bounds the walk.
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

    /// Builds the `SPA_TYPE_OBJECT_EnumFormat` pod that offers raw PCM at
    /// `rate` Hz in `channels` channels for one sample format id.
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

    /// Builds the `SPA_TYPE_OBJECT_Props` pod that carries a single `mute`
    /// boolean.
    fn build_mute_props_pod(muted: bool) -> Vec<u8> {
        let mut props = Vec::new();
        emit_prop(
            &mut props,
            SPA_PROP_MUTE,
            SPA_TYPE_BOOL,
            &i32::from(muted).to_le_bytes(),
        );

        let mut body = Vec::new();
        body.extend_from_slice(&SPA_TYPE_OBJECT_PROPS.to_le_bytes());
        body.extend_from_slice(&SPA_PARAM_PROPS.to_le_bytes());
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

    /// Returns the full byte span of a spa_pod: the 8-byte header plus the body
    /// its own size field describes. Reading a fixed prefix truncates pods
    /// larger than the prefix.
    fn pod_bytes<'a>(param: *const u8) -> Option<&'a [u8]> {
        // SAFETY: param points at a spa_pod whose size field is the first u32;
        // the server delivers well-formed pods so 8+size stays inside the pod.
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

    /// Unwraps a property value the server may deliver bare (Id/Int) or wrapped
    /// in a Choice pod. A fixed format carries no alternatives, so the choice's
    /// first element is the current value; returns the effective type and the
    /// value bytes.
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
                SPA_FORMAT_AUDIO_RATE if eff == SPA_TYPE_INT => {
                    rate = rd_i32(val, 0).map(|v| v as u32)
                }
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

    /// Parses a `Props` pod and returns the `mute` boolean when present.
    fn parse_mute_props_pod(pod_bytes: &[u8]) -> Option<bool> {
        let mut mute = None;
        let ok = walk_object_pod(pod_bytes, |key, vtype, body| {
            if key == SPA_PROP_MUTE && (vtype == SPA_TYPE_BOOL || vtype == SPA_TYPE_INT) {
                mute = rd_i32(body, 0).map(|v| v != 0);
            }
        });
        if ok {
            mute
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

    // -----------------------------------------------------------------------
    // vtable dispatch helpers (the pw_node/pw_registry/pw_core/pw_client/
    // pw_metadata macros are inline in the headers, so the product performs the
    // same dispatch).
    // -----------------------------------------------------------------------

    /// SAFETY: `obj` points at a live PipeWire object whose first fields are
    /// the shared `spa_interface` header.
    unsafe fn iface_parts(obj: *mut c_void) -> (*const c_void, *mut c_void) {
        let si = obj as *const SpaInterface;
        ((*si).cb_funcs, (*si).cb_data)
    }

    /// Sends a core sync request and returns the raw result. The native
    /// protocol marshals the request asynchronously: a successful call
    /// returns a positive value that is also the seq the server echoes back
    /// in its done event, while the `seq` argument only seeds the wire value.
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

    unsafe fn node_enum_params(node: *mut c_void, id: u32) -> bool {
        let (funcs, obj) = iface_parts(node);
        let m = funcs as *const PwNodeMethods;
        match (*m).enum_params {
            Some(f) => f(obj, 0, id, 0, 0, std::ptr::null()) >= 0,
            None => false,
        }
    }

    /// The native protocol marshals set_param asynchronously, so success is a
    /// non-negative result, not zero.
    unsafe fn node_set_param(node: *mut c_void, id: u32, param: *const u8) -> bool {
        let (funcs, obj) = iface_parts(node);
        let m = funcs as *const PwNodeMethods;
        match (*m).set_param {
            Some(f) => f(obj, id, 0, param) >= 0,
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

    // -----------------------------------------------------------------------
    // Connection: a thread loop + core + registry shared by one operation.
    // -----------------------------------------------------------------------

    /// State shared between a `Connection` and its core callbacks. The
    /// callbacks receive a raw pointer to this, so it is heap-allocated behind
    /// an `Arc` the connection keeps alive.
    struct ConnShared {
        core: AtomicUsize,
        sync_expect: AtomicI32,
        sync_done: Mutex<bool>,
        sync_cv: Condvar,
    }

    // Stable, pointer-aligned spa_hook storage, including reserved ABI space.
    type Hook = Box<[usize; 16]>;

    struct Connection {
        api: &'static Api,
        hooks: Vec<Hook>,
        scan: Box<Mutex<Registry>>,
        mute: Box<MuteWait>,
        thread_loop: *mut c_void,
        context: *mut c_void,
        core: *mut c_void,
        registry: *mut c_void,
        shared: Arc<ConnShared>,
    }

    // SAFETY: the connection is only touched from the thread that created it
    // and from the PipeWire loop thread through the callbacks registered on it.
    unsafe impl Send for Connection {}

    impl Connection {
        /// Connects to the default PipeWire server and installs the core and
        /// registry listeners. The listener data belongs to the connection.
        /// Returns an honest error when no server answers.
        fn connect() -> Result<Self, String> {
            let api = audio_api()?;
            // SAFETY: each call creates one object; pointers are null-checked
            // and torn down in reverse order on every error path and in Drop.
            unsafe {
                let name = CString::new("disc-library-per-app-audio").unwrap_or_default();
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
                    // c_int::MIN is the sentinel: no real async result ever
                    // equals it, so a stray done before the first sync cannot
                    // satisfy a waiter.
                    sync_expect: AtomicI32::new(c_int::MIN),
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
                if !core_add_listener(core, core_hook.as_mut_ptr().cast(), &CORE_EVENTS, conn_data)
                {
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
                    mute: Box::default(),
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

        /// Blocks until the server has delivered every event sent before this
        /// call. The `done` callback sets the predicate under the same mutex the
        /// waiter holds, so a `done` that lands mid-call cannot be lost.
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
            // The previous expectation seeds the wire value; the marshal
            // overwrites it with the connection's own counter and returns the
            // seq the server will echo, exactly as libpipewire's own
            // `check_seq = pw_core_sync(...)` pattern does. Storing the
            // expectation under the loop lock closes the race against a done
            // that lands right after the unlock, because the loop thread
            // cannot dispatch while this lock is held.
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
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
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

    unsafe extern "C" fn on_core_done(data: *mut c_void, _id: u32, seq: c_int) {
        // SAFETY: data is the ConnShared registered with the listener; it lives
        // as long as the Connection that owns the Arc.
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

    // -----------------------------------------------------------------------
    // Session enumeration.
    // -----------------------------------------------------------------------

    #[derive(Default)]
    struct ClientInfo {
        id: u32,
        pid: u32,
        name: String,
    }

    #[derive(Default)]
    struct NodeInfo {
        id: u32,
        client_id: u32,
        name: String,
        desc: String,
    }

    struct Registry {
        snapshot: Option<EnumState>,
        // Some session managers pause a capture stream on target removal
        // rather than transitioning it to unconnected. Track the actual
        // registry removals too, including a later reuse of the same id.
        watch: Option<Watch>,
    }

    struct Watch {
        nodes: Vec<u32>,
        mix: Arc<Mutex<Mix>>,
    }

    #[derive(Default)]
    struct EnumState {
        client_globals: Vec<u32>,
        node_globals: Vec<(u32, String)>,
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
        // SAFETY: data is the connection's registry; type_name/props are owned by the server
        // for the duration of the callback.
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
            state.node_globals.push((id, media_class));
        } else if ty == "PipeWire:Interface:Client" {
            state.client_globals.push(id);
        } else if ty == "PipeWire:Interface:Metadata" {
            state.metadata_globals.push(id);
        }
    }

    unsafe extern "C" fn on_registry_remove(data: Ptr, id: u32) {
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
        state.node_globals.retain(|&(node, _)| node != id);
        state.client_infos.retain(|client| client.id != id);
        state.node_infos.retain(|node| node.id != id);
    }

    unsafe extern "C" fn on_node_info(data: *mut c_void, info: *const PwNodeInfo) {
        // SAFETY: data is the connection's registry; info is owned by the server for the call.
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
        state.node_infos.push(NodeInfo {
            id: info.id,
            client_id,
            name,
            desc,
        });
    }

    unsafe extern "C" fn on_client_info(data: *mut c_void, info: *const PwClientInfo) {
        // SAFETY: data is the connection's registry; info is owned by the server for the call.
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
        // SAFETY: data is the connection's registry; key/value are owned by the server.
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

    /// The snapshot is taken under a mutex. Listeners on a long-lived mute
    /// guard or recording stop accumulating registry events once it is taken.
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
        // allocated until after the connection stops the loop and destroys
        // the core. All event tables are static.
        unsafe {
            for id in clients {
                let proxy = conn.bind_client(id);
                if !proxy.is_null() {
                    client_add_listener(proxy, conn.hook(), &CLIENT_EVENTS, state_ptr);
                }
            }
            for (id, class) in nodes {
                if class != "Stream/Output/Audio" && class != "Audio/Sink" {
                    continue;
                }
                let proxy = conn.bind_node(id);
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

    /// Lists every audio-producing process known to the PipeWire server. A
    /// process is identified by the pid of the PipeWire client that owns its
    /// output stream; nodes whose client reports no pid are skipped.
    pub fn enumerate_sessions() -> Result<Vec<AudioSession>, String> {
        let (conn, state) = scan_registry(None)?;

        let mut sessions: Vec<AudioSession> = Vec::new();
        for node in &state.node_infos {
            let is_output = state
                .node_globals
                .iter()
                .any(|(id, class)| *id == node.id && class == "Stream/Output/Audio");
            if !is_output {
                continue;
            }
            let client = state.client_infos.iter().find(|c| c.id == node.client_id);
            let pid = client.map(|c| c.pid).unwrap_or(0);
            if pid == 0 {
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
                })
                .unwrap_or_else(|| format!("process {pid}"));
            let detail = if node.desc.is_empty() {
                node.name.clone()
            } else {
                node.desc.clone()
            };
            sessions.push(AudioSession {
                pid,
                name,
                node_id: node.id,
                detail,
            });
        }
        sessions.sort_by_key(|s| (s.pid, s.node_id));
        sessions.dedup_by_key(|s| (s.pid, s.node_id));
        drop(conn);
        Ok(sessions)
    }

    // -----------------------------------------------------------------------
    // Per-process capture.
    // -----------------------------------------------------------------------

    const RATE: u32 = 48_000;
    const CHANNELS: u16 = 2;
    const STREAMING: c_int = 3;
    const NEGOTIATION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

    #[derive(Default)]
    struct Input {
        format: Option<u32>,
        active: bool,
        // Number of samples this input has contributed beyond the read head.
        cursor: usize,
    }

    /// A single ring shared by all taps. Each tap adds into the same time
    /// interval. Only the common prefix is readable while the taps play,
    /// regardless of callback order or the number of frames per callback.
    struct Mix {
        samples: VecDeque<f32>,
        inputs: Vec<Input>,
        limit: Option<usize>,
        captured: u64,
        failure: Option<&'static str>,
        disconnected: bool,
        started: bool,
    }

    impl Mix {
        fn new(count: usize, limit: Option<usize>) -> Result<Self, String> {
            if count == 0 {
                return Err("application audio needs at least one output node".into());
            }
            if limit.is_some_and(|size| size < CHANNELS as usize) {
                return Err("application audio queue budget cannot hold a stereo frame".into());
            }
            let mut inputs = Vec::new();
            inputs
                .try_reserve_exact(count)
                .map_err(|_| "cannot allocate application audio inputs")?;
            inputs.resize_with(count, Input::default);
            Ok(Self {
                samples: VecDeque::new(),
                inputs,
                limit,
                captured: 0,
                failure: None,
                disconnected: false,
                started: false,
            })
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
                return Err(
                    "application audio queue overflow: encoder fell behind the capture budget",
                );
            }
            let len = self.samples.len();
            if end > self.samples.capacity() {
                let next = self.samples.capacity().saturating_mul(2).max(end);
                let target = next.min(self.limit.unwrap_or(usize::MAX));
                self.samples
                    .try_reserve_exact(target - len)
                    .map_err(|_| "application audio queue allocation failed")?;
            }
            if end > len {
                self.samples.resize(end, 0.0);
                self.captured = self
                    .captured
                    .saturating_add(((end - len) / CHANNELS as usize) as u64);
            }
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
            if raw.len() % (width * CHANNELS as usize) != 0 {
                return Err("incomplete stereo frame in PipeWire buffer");
            }
            let start = input.cursor;
            let end = start
                .checked_add(raw.len() / width)
                .ok_or("application audio queue size overflow")?;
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
                        return Err("non-finite sample in PipeWire mix");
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
                .map_err(|_| "cannot allocate application audio output")?;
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
        if id != SPA_PARAM_FORMAT {
            return;
        }
        // SAFETY: the tap outlives its stream. A non-null pod is valid for this callback.
        let tap = &*data.cast::<Tap>();
        let mut mix = tap.mix.lock().unwrap_or_else(|e| e.into_inner());
        if param.is_null() {
            mix.inputs[tap.index].format = None;
            return;
        }
        match pod_bytes(param).and_then(parse_audio_format_pod) {
            Some((
                fmt @ (SPA_AUDIO_FORMAT_F32_LE | SPA_AUDIO_FORMAT_S32_LE | SPA_AUDIO_FORMAT_S16_LE),
                RATE,
                2,
            )) => {
                mix.inputs[tap.index].format = Some(fmt);
            }
            _ => mix.failure = Some("PipeWire did not negotiate 48 kHz stereo PCM"),
        }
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
        if ptr.is_null() && matches!(data.kind, 2 | 3) && (0..=c_int::MAX as i64).contains(&data.fd)
        {
            // A native file-backed plane may require explicit mapping. Use the
            // host page size, including on systems with large kernel pages.
            let page = getpagesize();
            if page <= 0 {
                return Err("cannot determine the audio mapping page size");
            }
            let delta = data.mapoffset as usize % page as usize;
            let len = capacity
                .checked_add(delta)
                .ok_or("PipeWire mapping size overflow")?;
            let base = data.mapoffset as i64 - delta as i64;
            let mapped = mmap(std::ptr::null_mut(), len, 1, 1, data.fd as c_int, base);
            if mapped as isize == -1 {
                return Err("could not map PipeWire audio buffer");
            }
            ptr = mapped.cast::<u8>().add(delta);
            mapping = Some((mapped, len));
        }
        if ptr.is_null() {
            return Err("unmapped PipeWire audio buffer");
        }
        // SAFETY: the bounds above apply to both the provided and mapped planes.
        let raw = std::slice::from_raw_parts(ptr.add(offset), size);
        let result = tap.mix.lock().unwrap_or_else(|e| e.into_inner()).mix(
            tap.index,
            raw,
            chunk.flags & 2 != 0,
        );
        if let Some((mapped, len)) = mapping {
            munmap(mapped, len);
        }
        result
    }

    unsafe extern "C" fn on_stream_process(data: Ptr) {
        // SAFETY: all callbacks run on the locked thread loop. The tap and
        // stream remain valid until the capture explicitly destroys the stream.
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
                    .get_or_insert("could not return PipeWire audio buffer");
                break;
            }
        }
    }

    pub struct PerAppCapture {
        conn: Connection,
        // Each callback holds a stable address, including during partial startup.
        taps: Vec<Box<Tap>>,
        mix: Arc<Mutex<Mix>>,
        pub sample_rate: u32,
        pub channels: u16,
    }

    // SAFETY: stream mutation and destruction are confined to the locked loop.
    // Callbacks access immutable tap fields and share only the mutex-protected mix.
    unsafe impl Send for PerAppCapture {}

    impl PerAppCapture {
        pub fn start(pid: u32) -> Result<(Self, u32, u16), String> {
            Self::start_multi(&[pid])
        }

        /// Compatibility entry point. New callers supply the operation's
        /// memory allowance through open_nodes and drain incrementally.
        pub fn start_multi(pids: &[u32]) -> Result<(Self, u32, u16), String> {
            if pids.is_empty() || pids.contains(&0) {
                return Err("per-app audio capture needs a process id greater than zero".into());
            }
            let nodes: Vec<_> = enumerate_sessions()?
                .into_iter()
                .filter(|s| pids.contains(&s.pid))
                .map(|s| s.node_id)
                .collect();
            if nodes.is_empty() {
                return Err(if pids.len() == 1 {
                    format!(
                        "process {} has no audio output stream on the PipeWire server",
                        pids[0]
                    )
                } else {
                    "none of the per-app audio processes has an audio output stream on the PipeWire server".into()
                });
            }
            // Legacy clients have no budget argument. Retain one negotiation
            // interval of headroom and surface overruns through read/is_running.
            let limit =
                Some(RATE as usize * CHANNELS as usize * NEGOTIATION_TIMEOUT.as_secs() as usize);
            Ok((Self::open_nodes(&nodes, limit)?, RATE, CHANNELS))
        }

        /// Opens every distinct playback node exactly once. sample_limit is
        /// the aggregate queue budget in interleaved samples. None is uncapped
        /// but all PCM allocations remain fallible.
        pub fn open_nodes(node_ids: &[u32], sample_limit: Option<usize>) -> Result<Self, String> {
            if node_ids.contains(&u32::MAX) || node_ids.contains(&0) {
                return Err("a specific PipeWire playback node is required".into());
            }
            let mut ids = Vec::new();
            ids.try_reserve_exact(node_ids.len())
                .map_err(|_| "cannot allocate audio node list")?;
            ids.extend_from_slice(node_ids);
            ids.sort_unstable();
            ids.dedup();
            let mix = Arc::new(Mutex::new(Mix::new(ids.len(), sample_limit)?));
            let watch = Watch {
                nodes: ids.clone(),
                mix: mix.clone(),
            };
            let (conn, state) = scan_registry(Some(watch))?;
            for &id in &ids {
                if !state
                    .node_globals
                    .iter()
                    .any(|(node, class)| *node == id && class == "Stream/Output/Audio")
                {
                    return Err(format!("PipeWire playback node {id} is unavailable"));
                }
            }
            let mut capture = Self {
                conn,
                taps: Vec::new(),
                mix,
                sample_rate: RATE,
                channels: CHANNELS,
            };
            capture
                .taps
                .try_reserve_exact(ids.len())
                .map_err(|_| "cannot allocate audio streams")?;
            // Connect all taps under one loop lock. No callback can race a
            // partially populated tap table, including when a later bind fails.
            capture.conn.lock();
            let result = ids.into_iter().try_for_each(|id| capture.connect_tap(id));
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
                        return Err("PipeWire playback node disconnected during setup".into());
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

        fn connect_tap(&mut self, node_id: u32) -> Result<(), String> {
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
            let api = self.conn.api;
            // SAFETY: all strings and the terminating null have the C ABI
            // required for the variadic key/value list. A disappearing target
            // must not cause fallback to a different app or the system input.
            let props = unsafe {
                (api.pw_properties_new)(
                    c"media.class".as_ptr(),
                    c"Stream/Input/Audio".as_ptr(),
                    c"node.dont-reconnect".as_ptr(),
                    c"true".as_ptr(),
                    c"node.dont-fallback".as_ptr(),
                    c"true".as_ptr(),
                    std::ptr::null::<c_char>(),
                )
            };
            if props.is_null() {
                return Err("could not allocate PipeWire stream properties".into());
            }
            // SAFETY: the loop is locked. pw_stream_new takes ownership of props.
            let stream = unsafe {
                (api.pw_stream_new)(self.conn.core, c"Application audio".as_ptr(), props)
            };
            if stream.is_null() {
                return Err(format!(
                    "could not create capture stream for node {node_id}"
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
            .map(|format| build_audio_enum_format_pod(format, RATE, CHANNELS.into()));
            let params = pods.each_ref().map(|pod| pod.as_ptr());
            // SAFETY: event table, hook, tap and stream outlive registration.
            // The server copies the parameter pods during this call.
            let result = unsafe {
                (api.pw_stream_add_listener)(stream, hook, &EVENTS, data);
                (api.pw_stream_connect)(
                    stream,
                    PW_DIRECTION_INPUT,
                    node_id,
                    PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS,
                    params.as_ptr(),
                    params.len() as u32,
                )
            };
            if result < 0 {
                return Err(format!(
                    "pw_stream_connect to node {node_id} failed: {result}"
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
        /// conversion errors remain sticky so an encoder cannot publish a gap.
        pub fn read(&self) -> Result<Vec<f32>, String> {
            self.mix.lock().unwrap_or_else(|e| e.into_inner()).read()
        }

        /// Legacy reader. Use read for explicit error reporting.
        pub fn drain_samples(&self) -> Vec<f32> {
            self.read().unwrap_or_default()
        }

        pub fn frames_captured(&self) -> u64 {
            self.mix.lock().unwrap_or_else(|e| e.into_inner()).captured
        }

        pub fn is_running(&self) -> bool {
            let mix = self.mix.lock().unwrap_or_else(|e| e.into_inner());
            mix.failure.is_none() && !mix.disconnected
        }
    }

    impl Drop for PerAppCapture {
        fn drop(&mut self) {
            self.conn.lock();
            // SAFETY: each created stream is owned exactly once, including
            // failed starts. Its callbacks and hook storage outlive destruction.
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
    mod tests {
        use super::*;

        fn pair(limit: Option<usize>) -> Mix {
            let mut mix = Mix::new(2, limit).unwrap();
            mix.started = true;
            for index in 0..2 {
                mix.inputs[index].format = Some(SPA_AUDIO_FORMAT_S16_LE);
                mix.state(index, STREAMING);
            }
            mix
        }

        fn pcm(samples: &[i16]) -> Vec<u8> {
            samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect()
        }

        #[test]
        fn mixed_frames_wait_for_both_inputs_without_concatenating_streams() {
            let mut mix = pair(Some(4));
            mix.mix(1, &pcm(&[8192, -8192, -8192, 8192]), false)
                .unwrap();
            assert!(mix.read().unwrap().is_empty());
            mix.mix(0, &pcm(&[8192, 8192]), false).unwrap();
            assert_eq!(mix.read().unwrap(), [0.5, 0.0]);
            mix.mix(0, &pcm(&[8192, 8192]), false).unwrap();
            assert_eq!(mix.read().unwrap(), [0.0, 0.5]);
            assert_eq!(mix.captured, 2);
            assert!(mix.read().unwrap().is_empty());
        }

        #[test]
        fn paused_input_rejoins_at_live_edge_and_samples_clip_only_after_summation() {
            let mut mix = pair(None);
            mix.state(1, 2);
            mix.mix(0, &pcm(&[-16384, 16384]), false).unwrap();
            mix.state(1, STREAMING);
            mix.mix(1, &pcm(&[24576, 24576]), false).unwrap();
            mix.mix(0, &pcm(&[24576, -24576]), false).unwrap();
            assert_eq!(mix.read().unwrap(), [-0.5, 0.5, 1.0, 0.0]);
        }

        #[test]
        fn queue_limit_is_shared_and_uncapped_growth_is_fallible() {
            let mut mix = pair(Some(2));
            mix.mix(0, &pcm(&[8192, 8192]), false).unwrap();
            mix.mix(1, &pcm(&[8192, 8192]), false).unwrap();
            let error = mix.mix(0, &pcm(&[0, 0]), false).unwrap_err();
            assert!(error.contains("overflow"));
            assert_eq!(mix.samples.len(), 2);
            assert_eq!(mix.samples.capacity(), 2);
            assert_eq!(mix.read().unwrap_err(), error);
            assert_eq!(mix.read().unwrap_err(), error);

            let mut uncapped = pair(None);
            uncapped.extend(16384).unwrap();
            assert!(uncapped.extend(usize::MAX).is_err());
            assert_eq!(uncapped.samples.len(), 16384);
            assert!(Mix::new(1, Some(1)).is_err());
            assert!(Mix::new(0, None).is_err());
        }

        #[test]
        fn removing_a_tap_releases_the_tail_and_marks_the_capture_disconnected() {
            let mix = Arc::new(Mutex::new(pair(Some(4))));
            let watch = Watch {
                nodes: vec![10, 12],
                mix: mix.clone(),
            };
            let registry = Mutex::new(Registry {
                snapshot: None,
                watch: Some(watch),
            });
            let data = std::ptr::from_ref(&registry).cast_mut().cast();
            mix.lock()
                .unwrap()
                .mix(0, &pcm(&[8192, 8192]), false)
                .unwrap();
            // SAFETY: the registry and both watched inputs live throughout these calls.
            unsafe { on_registry_remove(data, 11) };
            assert!(!mix.lock().unwrap().disconnected);
            unsafe { on_registry_remove(data, 12) };
            let mut mix = mix.lock().unwrap();
            assert!(mix.disconnected);
            assert_eq!(mix.read().unwrap(), [0.25, 0.25]);
            assert!(mix.read().unwrap().is_empty());
        }

        #[test]
        fn absent_or_incompatible_library_fails_locally() {
            assert!(Api::load(c"/nonexistent/libpipewire-0.3.so.0")
                .err()
                .unwrap()
                .contains("requires PipeWire"));
            assert!(Api::load(c"libc.so.6").is_err());
            assert!(PerAppCapture::open_nodes(&[u32::MAX], None).is_err());
            assert!(PerAppCapture::open_nodes(&[], None).is_err());
        }
    }

    // -----------------------------------------------------------------------
    // Speaker mute while recording.
    // -----------------------------------------------------------------------

    #[derive(Default)]
    struct MuteWait {
        got: AtomicBool,
        value: AtomicBool,
    }

    unsafe extern "C" fn on_mute_param(
        data: *mut c_void,
        _seq: c_int,
        id: u32,
        _index: u32,
        _next: u32,
        param: *const u8,
    ) {
        // SAFETY: data is the MuteWait; param is owned by the server for the call.
        if param.is_null() || id != SPA_PARAM_PROPS {
            return;
        }
        let wait = &*(data as *const MuteWait);
        if let Some(bytes) = pod_bytes(param) {
            if let Some(mute) = parse_mute_props_pod(bytes) {
                wait.value.store(mute, Ordering::SeqCst);
                wait.got.store(true, Ordering::SeqCst);
            }
        }
    }

    /// A speaker mute transaction. Drop retries any outstanding restoration.
    pub struct MuteGuard {
        conn: Connection,
        node: *mut c_void,
        previous_mute: bool,
        restored: std::cell::Cell<bool>,
    }

    // SAFETY: the guard is created and dropped on the recording thread; the
    // PipeWire loop thread only touches it through the param callback.
    unsafe impl Send for MuteGuard {}

    impl MuteGuard {
        /// Mutes the default speaker endpoint. Returns the guard and the mute
        /// state that was in place before (so the caller can report it).
        pub fn mute_default_speakers() -> Result<(Self, bool), String> {
            let (mut conn, state) = scan_registry(None)?;

            // Map sink node ids to their names, then find the default sink.
            let sink_names: Vec<(u32, String)> = state
                .node_infos
                .iter()
                .filter(|node| {
                    state
                        .node_globals
                        .iter()
                        .any(|(id, class)| *id == node.id && class == "Audio/Sink")
                })
                .map(|node| (node.id, node.name.clone()))
                .collect();
            let default_name = state
                .metadata_props
                .iter()
                .find(|(k, _)| k == "default.audio.sink")
                .and_then(|(_, v)| extract_metadata_name(v));
            let target_sink = default_name
                .as_ref()
                .and_then(|name| {
                    sink_names
                        .iter()
                        .find(|(_, n)| n == name)
                        .map(|(id, _)| *id)
                })
                .or_else(|| sink_names.first().map(|(id, _)| *id));
            let target_sink = match target_sink {
                Some(id) => id,
                None => return Err("the PipeWire server has no audio sink to mute".to_string()),
            };

            // Bind the target sink and read its current mute state. The bind
            // marshals a create_object message, so it runs under the loop lock
            // like every other wire call; the bind itself only queues.
            conn.lock();
            let node = conn.bind_node(target_sink);
            conn.unlock();
            if node.is_null() {
                return Err(format!(
                    "could not bind sink node {target_sink} to read its mute state"
                ));
            }
            static MUTE_EVENTS: PwNodeEvents = PwNodeEvents {
                version: PW_VERSION_NODE_EVENTS,
                info: None,
                param: Some(on_mute_param),
            };
            let listener = conn.hook();
            let wait = &*conn.mute;
            conn.lock();
            // SAFETY: the connection owns the listener and mute state and the
            // callback receives only shared references with atomic fields.
            let listened = unsafe {
                node_add_listener(
                    node,
                    listener,
                    &MUTE_EVENTS,
                    std::ptr::from_ref(wait).cast_mut().cast(),
                )
            };
            conn.unlock();
            if !listened {
                return Err("could not listen for the speaker mute state".into());
            }
            let previous_mute = Self::current(&conn, node)?;
            // Install the guard before sending the first mutation. If a write
            // arrives but its acknowledgement fails, Drop still rolls it back.
            let guard = Self {
                conn,
                node,
                previous_mute,
                restored: std::cell::Cell::new(false),
            };
            guard.set_mute(true)?;
            Ok((guard, previous_mute))
        }

        fn current(conn: &Connection, node: Ptr) -> Result<bool, String> {
            conn.lock();
            conn.mute.got.store(false, Ordering::SeqCst);
            // SAFETY: the node proxy and listener live on the locked connection.
            let requested = unsafe { node_enum_params(node, SPA_PARAM_PROPS) };
            conn.unlock();
            if !requested {
                return Err("could not request the speaker mute state".into());
            }
            conn.sync()?;
            if !conn.mute.got.load(Ordering::SeqCst) {
                return Err("PipeWire did not return the speaker mute state".into());
            }
            Ok(conn.mute.value.load(Ordering::SeqCst))
        }

        fn set_mute(&self, muted: bool) -> Result<(), String> {
            let pod = build_mute_props_pod(muted);
            self.conn.lock();
            // SAFETY: the proxy is valid under the loop lock. PipeWire
            // marshals the pod during the call.
            let queued = unsafe { node_set_param(self.node, SPA_PARAM_PROPS, pod.as_ptr()) };
            self.conn.unlock();
            if !queued {
                return Err("could not set the speaker mute state".into());
            }
            self.conn.sync()?;
            if Self::current(&self.conn, self.node)? != muted {
                return Err("PipeWire did not apply the speaker mute state".into());
            }
            Ok(())
        }

        /// The mute state that was in place before the guard muted the speakers.
        pub fn previous_mute(&self) -> bool {
            self.previous_mute
        }

        /// A successful write and readback complete this transaction. Errors
        /// leave it pending, so explicit retries and Drop can still restore it.
        pub fn try_restore(&self) -> Result<(), String> {
            if !self.restored.get() {
                self.set_mute(self.previous_mute)?;
                self.restored.set(true);
            }
            Ok(())
        }

        pub fn restore(&self) {
            let _ = self.try_restore();
        }
    }

    impl Drop for MuteGuard {
        fn drop(&mut self) {
            self.restore();
        }
    }
}

#[cfg(target_os = "linux")]
pub use live::{enumerate_sessions, MuteGuard, PerAppCapture};

// ---------------------------------------------------------------------------
// Compatibility surface for callers on other operating systems.
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "linux"))]
fn unavailable_message() -> String {
    "PipeWire application audio is available only on Linux".to_string()
}

#[cfg(not(target_os = "linux"))]
pub fn enumerate_sessions() -> Result<Vec<AudioSession>, String> {
    Err(unavailable_message())
}

#[cfg(not(target_os = "linux"))]
pub struct PerAppCapture;

#[cfg(not(target_os = "linux"))]
impl PerAppCapture {
    pub fn open_nodes(_node_ids: &[u32], _sample_limit: Option<usize>) -> Result<Self, String> {
        Err(unavailable_message())
    }

    pub fn read(&self) -> Result<Vec<f32>, String> {
        Err(unavailable_message())
    }

    pub fn start(_pid: u32) -> Result<(Self, u32, u16), String> {
        Err(unavailable_message())
    }

    pub fn start_multi(_pids: &[u32]) -> Result<(Self, u32, u16), String> {
        Err(unavailable_message())
    }

    pub fn sample_rate(&self) -> u32 {
        0
    }

    pub fn channels(&self) -> u16 {
        0
    }

    pub fn drain_samples(&self) -> Vec<f32> {
        Vec::new()
    }

    pub fn frames_captured(&self) -> u64 {
        0
    }

    pub fn is_running(&self) -> bool {
        false
    }
}

#[cfg(not(target_os = "linux"))]
pub struct MuteGuard;

#[cfg(not(target_os = "linux"))]
impl MuteGuard {
    pub fn mute_default_speakers() -> Result<(Self, bool), String> {
        Err(unavailable_message())
    }

    pub fn previous_mute(&self) -> bool {
        false
    }

    pub fn try_restore(&self) -> Result<(), String> {
        Err(unavailable_message())
    }

    pub fn restore(&self) {}
}
