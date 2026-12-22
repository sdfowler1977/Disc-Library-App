//! Per-application audio capture and speaker control on Linux through the
//! native PipeWire client library.
//!
//! Everything here talks to `libpipewire-0.3` over its C ABI. The live body is
//! compiled only when the build found the library (`has_pipewire`, set by this
//! crate's `build.rs`); without it the fallback below reports an honest
//! "unavailable" so the product never pretends to capture audio it cannot
//! reach.
//!
//! Three capabilities are exposed:
//!
//! * `enumerate_sessions` lists every audio-producing process. A process is
//!   identified through its PipeWire *Client* object: the registry global for a
//!   client only carries `application.process.id` once the client is bound and
//!   its `info` callback fires, so the enumeration binds every client and every
//!   `Stream/Output/Audio` node, then correlates each node's `client.id` to the
//!   bound client's pid.
//! * `PerAppCapture` connects an input stream to one process's output node and
//!   hands the caller captured PCM as interleaved `f32`.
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
//! on the `Connection`; the per-object (client/node/metadata) listener buffers
//! are intentionally leaked with `Box::leak` because they stay registered until
//! the connection tears the core down and must not dangle beneath it.

/// One audio-producing process observed on the server.
#[derive(Clone, Debug)]
pub struct AudioSession {
    pub pid: u32,
    pub name: String,
    pub node_id: u32,
    pub detail: String,
}

#[cfg(has_pipewire)]
mod live {
    use super::AudioSession;
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, Once};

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

    extern "C" {
        fn pw_init(argc: *mut c_int, argv: *mut *mut *mut c_char);
        fn pw_thread_loop_new(name: *const c_char, props: *const c_void) -> *mut c_void;
        fn pw_thread_loop_destroy(l: *mut c_void);
        fn pw_thread_loop_start(l: *mut c_void) -> c_int;
        fn pw_thread_loop_stop(l: *mut c_void);
        fn pw_thread_loop_lock(l: *mut c_void);
        fn pw_thread_loop_unlock(l: *mut c_void);
        fn pw_thread_loop_get_loop(l: *mut c_void) -> *mut c_void;
        fn pw_context_new(main_loop: *mut c_void, props: *mut c_void, user_data_size: usize) -> *mut c_void;
        fn pw_context_destroy(c: *mut c_void);
        fn pw_context_connect(c: *mut c_void, props: *mut c_void, user_data_size: usize) -> *mut c_void;
        fn pw_core_disconnect(core: *mut c_void) -> c_int;
        fn pw_properties_new(key: *const c_char, ...) -> *mut c_void;
        fn pw_stream_new(core: *mut c_void, name: *const c_char, props: *mut c_void) -> *mut c_void;
        fn pw_stream_destroy(s: *mut c_void);
        fn pw_stream_add_listener(
            s: *mut c_void,
            listener: *mut c_void,
            events: *const PwStreamEvents,
            data: *mut c_void,
        );
        fn pw_stream_connect(
            s: *mut c_void,
            direction: c_int,
            target_id: u32,
            flags: c_int,
            params: *const *const u8,
            n_params: u32,
        ) -> c_int;
        fn pw_stream_dequeue_buffer(s: *mut c_void) -> *mut c_void;
        fn pw_stream_queue_buffer(s: *mut c_void, b: *mut c_void) -> c_int;
        fn pw_stream_set_active(s: *mut c_void, active: c_int) -> c_int;
        fn pw_stream_disconnect(s: *mut c_void) -> c_int;
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    static PW_INIT: Once = Once::new();

    fn pw_init_once() {
        PW_INIT.call_once(|| {
            // SAFETY: pw_init takes null argc/argv, which libpipewire documents
            // as "use the environment defaults".
            unsafe { pw_init(std::ptr::null_mut(), std::ptr::null_mut()) };
        });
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
        add_listener: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const PwCoreEvents, *mut c_void) -> c_int>,
        hello: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
        sync: Option<unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int>,
        pong: Option<unsafe extern "C" fn(*mut c_void, u32, c_int) -> c_int>,
        error: Option<unsafe extern "C" fn(*mut c_void, u32, c_int, c_int, *const c_char) -> c_int>,
        get_registry: Option<unsafe extern "C" fn(*mut c_void, u32, usize) -> *mut c_void>,
        create_object: Option<unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, u32, *const c_void, usize) -> *mut c_void>,
        destroy: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    }

    #[repr(C)]
    struct PwRegistryMethods {
        version: u32,
        add_listener: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const PwRegistryEvents, *mut c_void) -> c_int>,
        bind: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_char, u32, usize) -> *mut c_void>,
        destroy: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
    }

    #[repr(C)]
    struct PwClientMethods {
        version: u32,
        add_listener: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const PwClientEvents, *mut c_void) -> c_int>,
    }

    #[repr(C)]
    struct PwNodeMethods {
        version: u32,
        add_listener: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const PwNodeEvents, *mut c_void) -> c_int>,
        subscribe_params: Option<unsafe extern "C" fn(*mut c_void, *mut u32, u32) -> c_int>,
        enum_params: Option<unsafe extern "C" fn(*mut c_void, c_int, u32, u32, u32, *const u8) -> c_int>,
        set_param: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const u8) -> c_int>,
        send_command: Option<unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int>,
    }

    #[repr(C)]
    struct PwMetadataMethods {
        version: u32,
        add_listener: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *const PwMetadataEvents, *mut c_void) -> c_int>,
        set_property: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_char, *const c_char, *const c_char) -> c_int>,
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
        global: Option<unsafe extern "C" fn(*mut c_void, u32, u32, *const c_char, u32, *const SpaDict)>,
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
        property: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_char, *const c_char, *const c_char) -> c_int>,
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
                    return Some(std::ffi::CStr::from_ptr(item.value).to_string_lossy().into_owned());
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
        emit_prop(&mut props, SPA_FORMAT_MEDIA_TYPE, SPA_TYPE_ID, &SPA_MEDIA_TYPE_AUDIO.to_le_bytes());
        emit_prop(&mut props, SPA_FORMAT_MEDIA_SUBTYPE, SPA_TYPE_ID, &SPA_MEDIA_SUBTYPE_RAW.to_le_bytes());
        emit_prop(&mut props, SPA_FORMAT_AUDIO_FORMAT, SPA_TYPE_ID, &sample_format.to_le_bytes());
        emit_prop(&mut props, SPA_FORMAT_AUDIO_RATE, SPA_TYPE_INT, &rate.to_le_bytes());
        emit_prop(&mut props, SPA_FORMAT_AUDIO_CHANNELS, SPA_TYPE_INT, &channels.to_le_bytes());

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
        emit_prop(&mut props, SPA_PROP_MUTE, SPA_TYPE_BOOL, &i32::from(muted).to_le_bytes());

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
                SPA_FORMAT_AUDIO_RATE if eff == SPA_TYPE_INT => rate = rd_i32(val, 0).map(|v| v as u32),
                SPA_FORMAT_AUDIO_CHANNELS if eff == SPA_TYPE_INT => channels = rd_i32(val, 0).map(|v| v as u32),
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

    unsafe fn core_add_listener(core: *mut c_void, listener: *mut c_void, events: *const PwCoreEvents, data: *mut c_void) -> bool {
        let (funcs, obj) = iface_parts(core);
        let m = funcs as *const PwCoreMethods;
        match (*m).add_listener {
            Some(f) => f(obj, listener, events, data) == 0,
            None => false,
        }
    }

    unsafe fn registry_add_listener(reg: *mut c_void, listener: *mut c_void, events: *const PwRegistryEvents, data: *mut c_void) -> bool {
        let (funcs, obj) = iface_parts(reg);
        let m = funcs as *const PwRegistryMethods;
        match (*m).add_listener {
            Some(f) => f(obj, listener, events, data) == 0,
            None => false,
        }
    }

    unsafe fn registry_bind(reg: *mut c_void, id: u32, type_name: *const c_char, version: u32) -> *mut c_void {
        let (funcs, obj) = iface_parts(reg);
        let m = funcs as *const PwRegistryMethods;
        match (*m).bind {
            Some(f) => f(obj, id, type_name, version, 0),
            None => std::ptr::null_mut(),
        }
    }

    unsafe fn client_add_listener(client: *mut c_void, listener: *mut c_void, events: *const PwClientEvents, data: *mut c_void) -> bool {
        let (funcs, obj) = iface_parts(client);
        let m = funcs as *const PwClientMethods;
        match (*m).add_listener {
            Some(f) => f(obj, listener, events, data) == 0,
            None => false,
        }
    }

    unsafe fn node_add_listener(node: *mut c_void, listener: *mut c_void, events: *const PwNodeEvents, data: *mut c_void) -> bool {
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

    unsafe fn metadata_add_listener(meta: *mut c_void, listener: *mut c_void, events: *const PwMetadataEvents, data: *mut c_void) -> bool {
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

    struct Connection {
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
        /// registry listeners. The registry listener delivers globals into
        /// `state` (which the caller keeps alive until this connection drops).
        /// Returns an honest error when no server answers.
        fn connect(state: *mut EnumState) -> Result<Self, String> {
            pw_init_once();
            // SAFETY: each call creates one object; pointers are null-checked
            // and torn down in reverse order on every error path and in Drop.
            unsafe {
                let name = CString::new("disc-library-per-app-audio").unwrap_or_default();
                let thread_loop = pw_thread_loop_new(name.as_ptr(), std::ptr::null());
                if thread_loop.is_null() {
                    return Err("pw_thread_loop_new failed".to_string());
                }
                let context = pw_context_new(pw_thread_loop_get_loop(thread_loop), std::ptr::null_mut(), 0);
                if context.is_null() {
                    pw_thread_loop_destroy(thread_loop);
                    return Err("pw_context_new failed".to_string());
                }
                if pw_thread_loop_start(thread_loop) < 0 {
                    pw_context_destroy(context);
                    pw_thread_loop_destroy(thread_loop);
                    return Err("pw_thread_loop_start failed".to_string());
                }
                pw_thread_loop_lock(thread_loop);
                let core = pw_context_connect(context, std::ptr::null_mut(), 0);
                if core.is_null() {
                    pw_thread_loop_unlock(thread_loop);
                    pw_thread_loop_stop(thread_loop);
                    pw_context_destroy(context);
                    pw_thread_loop_destroy(thread_loop);
                    return Err("could not connect to a PipeWire server (is an audio session running?)".to_string());
                }
                let registry = core_get_registry(core);
                if registry.is_null() {
                    pw_thread_loop_unlock(thread_loop);
                    pw_core_disconnect(core);
                    pw_thread_loop_stop(thread_loop);
                    pw_context_destroy(context);
                    pw_thread_loop_destroy(thread_loop);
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
                // Leaked so the hook and events buffers outlive the listener,
                // matching the per-global listeners in scan_registry.
                let core_events: &'static PwCoreEvents = Box::leak(Box::new(PwCoreEvents {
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
                }));
                let core_hook: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
                if !core_add_listener(core, core_hook.as_mut_ptr().cast(), core_events, conn_data) {
                    pw_thread_loop_unlock(thread_loop);
                    pw_core_disconnect(core);
                    pw_thread_loop_stop(thread_loop);
                    pw_context_destroy(context);
                    pw_thread_loop_destroy(thread_loop);
                    return Err("could not listen to the PipeWire core".to_string());
                }
                let reg_events: &'static PwRegistryEvents = Box::leak(Box::new(PwRegistryEvents {
                    version: PW_VERSION_REGISTRY_EVENTS,
                    global: Some(on_registry_global),
                    global_remove: None,
                }));
                let reg_hook: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
                if !registry_add_listener(registry, reg_hook.as_mut_ptr().cast(), reg_events, state.cast::<c_void>()) {
                    pw_thread_loop_unlock(thread_loop);
                    pw_core_disconnect(core);
                    pw_thread_loop_stop(thread_loop);
                    pw_context_destroy(context);
                    pw_thread_loop_destroy(thread_loop);
                    return Err("could not listen to the PipeWire registry".to_string());
                }
                pw_thread_loop_unlock(thread_loop);
                Ok(Connection {
                    thread_loop,
                    context,
                    core,
                    registry,
                    shared,
                })
            }
        }

        fn lock(&self) {
            // SAFETY: the loop outlives the connection.
            unsafe { pw_thread_loop_lock(self.thread_loop) };
        }

        fn unlock(&self) {
            // SAFETY: the loop outlives the connection.
            unsafe { pw_thread_loop_unlock(self.thread_loop) };
        }

        /// Blocks until the server has delivered every event sent before this
        /// call. The `done` callback sets the predicate under the same mutex the
        /// waiter holds, so a `done` that lands mid-call cannot be lost.
        fn sync(&self) -> Result<(), String> {
            {
                let mut done = self.shared.sync_done.lock().unwrap_or_else(|e| e.into_inner());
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
                core_call_sync(self.core, PW_ID_CORE, self.shared.sync_expect.load(Ordering::SeqCst))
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
            let mut guard = self.shared.sync_done.lock().unwrap_or_else(|e| e.into_inner());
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
            unsafe { registry_bind(self.registry, node_id, TYPE_NODE.as_ptr().cast(), PW_VERSION_NODE) }
        }

        fn bind_client(&self, client_id: u32) -> *mut c_void {
            // SAFETY: as bind_node.
            unsafe { registry_bind(self.registry, client_id, TYPE_CLIENT.as_ptr().cast(), PW_VERSION_CLIENT) }
        }

        fn bind_metadata(&self, meta_id: u32) -> *mut c_void {
            // SAFETY: as bind_node.
            unsafe { registry_bind(self.registry, meta_id, TYPE_METADATA.as_ptr().cast(), PW_VERSION_METADATA) }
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
                pw_thread_loop_stop(self.thread_loop);
                pw_core_disconnect(self.core);
                pw_context_destroy(self.context);
                pw_thread_loop_destroy(self.thread_loop);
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
        // SAFETY: data is the EnumState; type_name/props are owned by the server
        // for the duration of the callback.
        if type_name.is_null() {
            return;
        }
        let state = &mut *(data.cast::<EnumState>());
        let ty = std::ffi::CStr::from_ptr(type_name).to_string_lossy().into_owned();
        if ty == "PipeWire:Interface:Node" {
            let media_class = dict_get(props, "media.class").unwrap_or_default();
            state.node_globals.push((id, media_class));
        } else if ty == "PipeWire:Interface:Client" {
            state.client_globals.push(id);
        } else if ty == "PipeWire:Interface:Metadata" {
            state.metadata_globals.push(id);
        }
    }

    unsafe extern "C" fn on_node_info(data: *mut c_void, info: *const PwNodeInfo) {
        // SAFETY: data is the EnumState; info is owned by the server for the call.
        if info.is_null() {
            return;
        }
        let state = &mut *(data.cast::<EnumState>());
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
        // SAFETY: data is the EnumState; info is owned by the server for the call.
        if info.is_null() {
            return;
        }
        let state = &mut *(data.cast::<EnumState>());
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
        // SAFETY: data is the EnumState; key/value are owned by the server.
        if key.is_null() || value.is_null() {
            return 0;
        }
        let state = &mut *(data.cast::<EnumState>());
        let k = std::ffi::CStr::from_ptr(key).to_string_lossy().into_owned();
        let v = std::ffi::CStr::from_ptr(value).to_string_lossy().into_owned();
        state.metadata_props.push((k, v));
        0
    }

    /// Connects, waits for the registry dump, then binds every client, every
    /// audio output/sink node and every metadata object so their `info` and
    /// property callbacks fill `state`. The per-object listener buffers are
    /// leaked on purpose: they stay registered until the returned connection
    /// tears the core down and must not dangle beneath it.
    fn scan_registry(state: &mut EnumState) -> Result<Connection, String> {
        let state_ptr = state as *mut EnumState;
        let conn = Connection::connect(state_ptr)?;
        conn.sync()?;

        conn.lock();
        for &client_id in &state.client_globals {
            let proxy = conn.bind_client(client_id);
            if proxy.is_null() {
                continue;
            }
            let hook: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            let events: &'static PwClientEvents = Box::leak(Box::new(PwClientEvents {
                version: PW_VERSION_CLIENT_EVENTS,
                info: Some(on_client_info),
                permissions: None,
            }));
            // SAFETY: the proxy is alive and the hook/events buffers are leaked
            // so they outlive the listener.
            unsafe {
                client_add_listener(proxy, hook.as_mut_ptr().cast(), events, state_ptr.cast());
            }
        }
        for &(node_id, ref class) in &state.node_globals {
            if class != "Stream/Output/Audio" && class != "Audio/Sink" {
                continue;
            }
            let proxy = conn.bind_node(node_id);
            if proxy.is_null() {
                continue;
            }
            let hook: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            let events: &'static PwNodeEvents = Box::leak(Box::new(PwNodeEvents {
                version: PW_VERSION_NODE_EVENTS,
                info: Some(on_node_info),
                param: None,
            }));
            // SAFETY: as the client listener above.
            unsafe {
                node_add_listener(proxy, hook.as_mut_ptr().cast(), events, state_ptr.cast());
            }
        }
        for &meta_id in &state.metadata_globals {
            let proxy = conn.bind_metadata(meta_id);
            if proxy.is_null() {
                continue;
            }
            let hook: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            let events: &'static PwMetadataEvents = Box::leak(Box::new(PwMetadataEvents {
                version: PW_VERSION_METADATA_EVENTS,
                property: Some(on_metadata_property),
            }));
            // SAFETY: as the client listener above.
            unsafe {
                metadata_add_listener(proxy, hook.as_mut_ptr().cast(), events, state_ptr.cast());
            }
        }
        conn.unlock();

        conn.sync()?;
        Ok(conn)
    }

    /// Lists every audio-producing process known to the PipeWire server. A
    /// process is identified by the pid of the PipeWire client that owns its
    /// output stream; nodes whose client reports no pid are skipped.
    pub fn enumerate_sessions() -> Result<Vec<AudioSession>, String> {
        let mut state = EnumState::default();
        let conn = scan_registry(&mut state)?;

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
                .or_else(|| if node.name.is_empty() { None } else { Some(node.name.clone()) })
                .unwrap_or_else(|| format!("process {pid}"));
            let detail = if node.desc.is_empty() { node.name.clone() } else { node.desc.clone() };
            sessions.push(AudioSession {
                pid,
                name,
                node_id: node.id,
                detail,
            });
        }
        sessions.sort_by_key(|s| (s.pid, s.node_id));
        sessions.dedup_by_key(|s| s.pid);
        drop(conn);
        Ok(sessions)
    }

    // -----------------------------------------------------------------------
    // Per-process capture.
    // -----------------------------------------------------------------------

    struct CaptureShared {
        samples: Mutex<Vec<f32>>,
        negotiated: Mutex<Option<(u32, u32, u32)>>,
        got_format: AtomicBool,
        stream: AtomicUsize,
        running: AtomicBool,
        captured: AtomicU64,
    }

    unsafe extern "C" fn on_stream_param_changed(data: *mut c_void, id: u32, param: *const u8) {
        // SAFETY: data is the CaptureShared; param is owned by the server.
        if param.is_null() || id != SPA_PARAM_FORMAT {
            return;
        }
        let shared = &*(data as *const CaptureShared);
        let bytes = match pod_bytes(param) {
            Some(b) => b,
            None => return,
        };
        if let Some((fmt, rate, channels)) = parse_audio_format_pod(bytes) {
            *shared.negotiated.lock().unwrap_or_else(|e| e.into_inner()) = Some((fmt, rate, channels));
            shared.got_format.store(true, Ordering::SeqCst);
        }
    }

    /// Appends one buffer's interleaved f32 samples to `out`, converting from
    /// the negotiated PCM format. Returns the number of whole frames consumed.
    fn append_pcm(out: &mut Vec<f32>, raw: &[u8], fmt: u32, channels: usize) -> usize {
        let sample_bytes = match fmt {
            SPA_AUDIO_FORMAT_S16_LE => 2usize,
            SPA_AUDIO_FORMAT_S32_LE => 4,
            SPA_AUDIO_FORMAT_F32_LE => 4,
            _ => return 0,
        };
        let ch = channels.max(1);
        let stride = sample_bytes * ch;
        let mut frames = 0;
        let mut i = 0;
        while i + stride <= raw.len() {
            for c in 0..ch {
                let s = i + c * sample_bytes;
                let frame = match fmt {
                    SPA_AUDIO_FORMAT_S16_LE => {
                        let v = i16::from_le_bytes([raw[s], raw[s + 1]]);
                        v as f32 / 32768.0
                    }
                    SPA_AUDIO_FORMAT_S32_LE => {
                        let v = i32::from_le_bytes([raw[s], raw[s + 1], raw[s + 2], raw[s + 3]]);
                        v as f32 / 2147483648.0
                    }
                    _ => {
                        let v = f32::from_le_bytes([raw[s], raw[s + 1], raw[s + 2], raw[s + 3]]);
                        v
                    }
                };
                out.push(frame);
            }
            i += stride;
            frames += 1;
        }
        frames
    }

    unsafe extern "C" fn on_stream_process(data: *mut c_void) {
        // SAFETY: data is the CaptureShared; the stream pointer and buffer come
        // from PipeWire and are null-checked and bounded before any read.
        let shared = &*(data as *const CaptureShared);
        let stream = shared.stream.load(Ordering::SeqCst) as *mut c_void;
        if stream.is_null() {
            return;
        }
        let negotiated = shared.negotiated.lock().unwrap_or_else(|e| e.into_inner()).clone();
        loop {
            let b = pw_stream_dequeue_buffer(stream);
            if b.is_null() {
                break;
            }
            // b -> pw_buffer*; its first field is the spa_buffer*.
            let spa_buf = *(b as *const *const u8);
            if !spa_buf.is_null() {
                let n_datas = rd_u32(std::slice::from_raw_parts(spa_buf, 8), 4).unwrap_or(0);
                let datas = *(spa_buf.add(16) as *const *const u8);
                if n_datas == 0 || datas.is_null() {
                    pw_stream_queue_buffer(stream, b);
                    continue;
                }
                // spa_data: type(0) flags(4) fd(8) mapoffset(16) maxsize(20)
                // data(24) chunk(32).
                let d = datas as *const u8;
                // SAFETY: spa_data is 40 bytes; the first 24 carry the type,
                // fd, mapoffset and maxsize this reads by value. data and
                // chunk are read as pointers past the slice below.
                let d_head = std::slice::from_raw_parts(d, 24);
                let dtype = rd_u32(d_head, 0).unwrap_or(0);
                let fd = i64::from_le_bytes(d_head[8..16].try_into().unwrap_or([0; 8]));
                let mapoffset = rd_u32(d_head, 16).unwrap_or(0) as usize;
                let maxsize = rd_u32(d_head, 20).unwrap_or(0) as usize;
                let mut data_ptr = *(d.add(24) as *const *const u8);
                let chunk = *(d.add(32) as *const *const u8);
                let mut mapped: *mut c_void = std::ptr::null_mut();
                let mut mapped_len = 0usize;
                if data_ptr.is_null() && fd >= 0 && maxsize > 0 && (dtype == 2 || dtype == 3) {
                    // PROT_READ=1, MAP_SHARED=1: map a memfd/DMA-BUF buffer at
                    // its page-aligned base, exactly as the screen-capture path.
                    let page = 4096usize;
                    let base = mapoffset & !(page - 1);
                    mapped_len = maxsize + mapoffset;
                    mapped = mmap(std::ptr::null_mut(), mapped_len, 1, 1, fd as c_int, base as i64);
                    if mapped as isize != -1 {
                        data_ptr = (mapped as *const u8).add(mapoffset - base);
                    } else {
                        mapped = std::ptr::null_mut();
                    }
                }
                if let Some((fmt, _rate, channels)) = negotiated {
                    if !data_ptr.is_null() && !chunk.is_null() {
                        // SAFETY: spa_chunk's first 8 bytes are offset and size.
                        let c = std::slice::from_raw_parts(chunk, 8);
                        let chunk_offset = rd_u32(c, 0).unwrap_or(0) as usize;
                        let chunk_size = rd_u32(c, 4).unwrap_or(0) as usize;
                        let start = if maxsize > 0 {
                            chunk_offset % maxsize
                        } else {
                            chunk_offset
                        };
                        let avail = if maxsize > 0 { maxsize.saturating_sub(start) } else { chunk_size };
                        let size = if chunk_size == 0 { avail } else { chunk_size.min(avail) };
                        if size > 0 {
                            let raw = std::slice::from_raw_parts(data_ptr.add(start), size);
                            let mut guard = shared.samples.lock().unwrap_or_else(|e| e.into_inner());
                            let frames = append_pcm(&mut guard, raw, fmt, channels.max(1) as usize);
                            shared.captured.fetch_add(frames as u64, Ordering::Relaxed);
                        }
                    }
                }
                if !mapped.is_null() {
                    // SAFETY: mapped/mapped_len come from the matching mmap above.
                    unsafe { munmap(mapped, mapped_len) };
                }
            }
            pw_stream_queue_buffer(stream, b);
        }
    }

    /// A live capture of one process's audio output.
    pub struct PerAppCapture {
        conn: Option<Connection>,
        shared: Arc<CaptureShared>,
        stream: *mut c_void,
        pub sample_rate: u32,
        pub channels: u16,
    }

    // SAFETY: the capture is moved to the recording thread; the PipeWire loop
    // thread only touches it through the Arc<CaptureShared> callbacks.
    unsafe impl Send for PerAppCapture {}

    impl PerAppCapture {
        /// Connects an input stream to `pid`'s audio output and begins
        /// capturing. Returns the capture together with the negotiated sample
        /// rate and channel count.
        pub fn start(pid: u32) -> Result<(Self, u32, u16), String> {
            if pid == 0 {
                return Err("per-app audio capture needs a process id greater than zero".to_string());
            }
            // Leaked so the registry listener's state pointer outlives the
            // capture, matching the hook and event buffers below.
            let state: &'static mut EnumState = Box::leak(Box::new(EnumState::default()));
            let conn = scan_registry(&mut *state)?;

            // Find the target node: an output node whose owning client reports
            // this pid.
            let target = state
                .node_infos
                .iter()
                .find(|node| {
                    let is_output = state
                        .node_globals
                        .iter()
                        .any(|(id, class)| *id == node.id && class == "Stream/Output/Audio");
                    if !is_output {
                        return false;
                    }
                    state
                        .client_infos
                        .iter()
                        .any(|c| c.id == node.client_id && c.pid == pid)
                })
                .map(|node| node.id);
            let target_node = match target {
                Some(id) => id,
                None => {
                    return Err(format!(
                        "process {pid} has no audio output stream on the PipeWire server"
                    ))
                }
            };

            // Create the capture stream.
            let shared = Arc::new(CaptureShared {
                samples: Mutex::new(Vec::new()),
                negotiated: Mutex::new(None),
                got_format: AtomicBool::new(false),
                stream: AtomicUsize::new(0),
                running: AtomicBool::new(true),
                captured: AtomicU64::new(0),
            });
            let k1 = CString::new("media.class").unwrap_or_default();
            let v1 = CString::new("Stream/Input/Audio").unwrap_or_default();
            // SAFETY: pw_properties_new takes a NULL-terminated key/value list.
            let props =
                unsafe { pw_properties_new(k1.as_ptr(), v1.as_ptr(), core::ptr::null::<c_char>()) };
            let name = CString::new("disc-library-per-app-capture").unwrap_or_default();
            // The stream and listener calls check the loop context, so they run
            // under the lock like the connect call below; all of them are local
            // work that only queues, so holding the lock cannot block.
            conn.lock();
            // SAFETY: the core is alive; the stream name and props are valid.
            let stream = unsafe { pw_stream_new(conn.core, name.as_ptr(), props) };
            if stream.is_null() {
                conn.unlock();
                return Err("pw_stream_new failed".to_string());
            }
            shared.stream.store(stream as usize, Ordering::SeqCst);

            let events: &'static PwStreamEvents = Box::leak(Box::new(PwStreamEvents {
                version: PW_VERSION_STREAM_EVENTS,
                destroy: None,
                state_changed: None,
                control_info: None,
                io_changed: None,
                param_changed: Some(on_stream_param_changed),
                add_buffer: None,
                remove_buffer: None,
                process: Some(on_stream_process),
                drained: None,
                command: None,
                trigger_done: None,
            }));
            let listener: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            // SAFETY: the stream is alive; the hook and events buffers are
            // leaked so they outlive the listener, and the shared pointer is
            // the callback data.
            unsafe {
                pw_stream_add_listener(
                    stream,
                    listener.as_mut_ptr().cast(),
                    events,
                    Arc::as_ptr(&shared).cast_mut().cast(),
                );
            }

            // Offer the three common PCM layouts at 48 kHz stereo so the server
            // can match whatever the target node outputs.
            let pod_s16 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_S16_LE, 48000, 2);
            let pod_s32 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_S32_LE, 48000, 2);
            let pod_f32 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_F32_LE, 48000, 2);
            let params: [*const u8; 3] = [pod_s16.as_ptr(), pod_s32.as_ptr(), pod_f32.as_ptr()];
            let flags = PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS;
            // SAFETY: the params array and pod bytes outlive the call; the target
            // node id is a valid global.
            let rc = unsafe {
                pw_stream_connect(stream, PW_DIRECTION_INPUT, target_node, flags, params.as_ptr(), 3)
            };
            if rc >= 0 {
                // Idempotent: the stream is already active without the INACTIVE
                // flag, but activating explicitly is harmless and robust.
                unsafe { pw_stream_set_active(stream, 1) };
            }
            conn.unlock();
            if rc < 0 {
                return Err(format!("pw_stream_connect to node {target_node} failed: {rc}"));
            }

            // Wait for the negotiated format. The loop thread dispatches the
            // param_changed event while this thread polls, so a short poll is
            // both correct and free of lost-wakeup races.
            let mut waited = std::time::Duration::ZERO;
            let budget = std::time::Duration::from_secs(5);
            while !shared.got_format.load(Ordering::SeqCst) {
                if waited >= budget {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                waited += std::time::Duration::from_millis(20);
            }
            let negotiated = shared.negotiated.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let (fmt, rate, channels) = match negotiated {
                Some(v) => v,
                None => {
                    return Err("the capture stream never negotiated a format".to_string());
                }
            };
            if fmt != SPA_AUDIO_FORMAT_S16_LE && fmt != SPA_AUDIO_FORMAT_S32_LE && fmt != SPA_AUDIO_FORMAT_F32_LE {
                return Err(format!("PipeWire negotiated unsupported audio format {fmt}"));
            }
            if channels == 0 || channels > 64 {
                return Err(format!("PipeWire negotiated an implausible channel count {channels}"));
            }

            Ok((
                PerAppCapture {
                    conn: Some(conn),
                    shared,
                    stream,
                    sample_rate: rate,
                    channels: channels as u16,
                },
                rate,
                channels as u16,
            ))
        }

        /// Connects one input stream to the audio output of every process in
        /// `pids` and begins capturing. The server mixes the links it is
        /// given, so a process tree is recorded as one stream. Returns the
        /// capture together with the negotiated sample rate and channel
        /// count.
        pub fn start_multi(pids: &[u32]) -> Result<(Self, u32, u16), String> {
            if pids.is_empty() {
                return Err(
                    "per-app audio capture needs at least one process id".to_string(),
                );
            }
            // Leaked so the registry listener's state pointer outlives the
            // capture, matching the single-process path above.
            let state: &'static mut EnumState = Box::leak(Box::new(EnumState::default()));
            let conn = scan_registry(&mut *state)?;

            // Collect every output node whose owning client reports one of
            // the requested pids.
            let targets: Vec<u32> = state
                .node_infos
                .iter()
                .filter(|node| {
                    let is_output = state
                        .node_globals
                        .iter()
                        .any(|(id, class)| *id == node.id && class == "Stream/Output/Audio");
                    is_output
                        && state
                            .client_infos
                            .iter()
                            .any(|c| c.id == node.client_id && pids.contains(&c.pid))
                })
                .map(|node| node.id)
                .collect();
            if targets.is_empty() {
                return Err(if pids.len() == 1 {
                    format!(
                        "process {} has no audio output stream on the PipeWire server",
                        pids[0]
                    )
                } else {
                    "none of the per-app audio processes has an audio output stream on the PipeWire server".to_string()
                });
            }

            // Create the capture stream.
            let shared = Arc::new(CaptureShared {
                samples: Mutex::new(Vec::new()),
                negotiated: Mutex::new(None),
                got_format: AtomicBool::new(false),
                stream: AtomicUsize::new(0),
                running: AtomicBool::new(true),
                captured: AtomicU64::new(0),
            });
            let k1 = CString::new("media.class").unwrap_or_default();
            let v1 = CString::new("Stream/Input/Audio").unwrap_or_default();
            // SAFETY: pw_properties_new takes a NULL-terminated key/value list.
            let props =
                unsafe { pw_properties_new(k1.as_ptr(), v1.as_ptr(), core::ptr::null::<c_char>()) };
            let name = CString::new("disc-library-per-app-capture").unwrap_or_default();
            // The stream, listener and every connect call check the loop
            // context, so they run under the lock like the single-process
            // path; all of them are local work that only queues.
            conn.lock();
            // SAFETY: the core is alive; the stream name and props are valid.
            let stream = unsafe { pw_stream_new(conn.core, name.as_ptr(), props) };
            if stream.is_null() {
                conn.unlock();
                return Err("pw_stream_new failed".to_string());
            }
            shared.stream.store(stream as usize, Ordering::SeqCst);

            let events: &'static PwStreamEvents = Box::leak(Box::new(PwStreamEvents {
                version: PW_VERSION_STREAM_EVENTS,
                destroy: None,
                state_changed: None,
                control_info: None,
                io_changed: None,
                param_changed: Some(on_stream_param_changed),
                add_buffer: None,
                remove_buffer: None,
                process: Some(on_stream_process),
                drained: None,
                command: None,
                trigger_done: None,
            }));
            let listener: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            // SAFETY: the stream is alive; the hook and events buffers are
            // leaked so they outlive the listener, and the shared pointer is
            // the callback data.
            unsafe {
                pw_stream_add_listener(
                    stream,
                    listener.as_mut_ptr().cast(),
                    events,
                    Arc::as_ptr(&shared).cast_mut().cast(),
                );
            }

            // Offer the three common PCM layouts at 48 kHz stereo so the
            // server can match whatever the target nodes output.
            let pod_s16 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_S16_LE, 48000, 2);
            let pod_s32 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_S32_LE, 48000, 2);
            let pod_f32 = build_audio_enum_format_pod(SPA_AUDIO_FORMAT_F32_LE, 48000, 2);
            let params: [*const u8; 3] = [pod_s16.as_ptr(), pod_s32.as_ptr(), pod_f32.as_ptr()];
            let flags = PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS;
            let mut last_failure = 0;
            for target_node in &targets {
                // SAFETY: the params array and pod bytes outlive the call;
                // each target node id is a valid global.
                let rc = unsafe {
                    pw_stream_connect(
                        stream,
                        PW_DIRECTION_INPUT,
                        *target_node,
                        flags,
                        params.as_ptr(),
                        3,
                    )
                };
                if rc < 0 {
                    last_failure = rc;
                    break;
                }
            }
            if last_failure >= 0 {
                // Idempotent: the stream is already active without the
                // INACTIVE flag, but activating explicitly is harmless and
                // robust.
                unsafe { pw_stream_set_active(stream, 1) };
            }
            conn.unlock();
            if last_failure < 0 {
                return Err(format!(
                    "pw_stream_connect to a target node failed: {last_failure}"
                ));
            }

            // Wait for the negotiated format, exactly as the single-process
            // path does.
            let mut waited = std::time::Duration::ZERO;
            let budget = std::time::Duration::from_secs(5);
            while !shared.got_format.load(Ordering::SeqCst) {
                if waited >= budget {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                waited += std::time::Duration::from_millis(20);
            }
            let negotiated = shared.negotiated.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let (fmt, rate, channels) = match negotiated {
                Some(v) => v,
                None => {
                    return Err("the capture stream never negotiated a format".to_string());
                }
            };
            if fmt != SPA_AUDIO_FORMAT_S16_LE && fmt != SPA_AUDIO_FORMAT_S32_LE && fmt != SPA_AUDIO_FORMAT_F32_LE {
                return Err(format!("PipeWire negotiated unsupported audio format {fmt}"));
            }
            if channels == 0 || channels > 64 {
                return Err(format!("PipeWire negotiated an implausible channel count {channels}"));
            }

            Ok((
                PerAppCapture {
                    conn: Some(conn),
                    shared,
                    stream,
                    sample_rate: rate,
                    channels: channels as u16,
                },
                rate,
                channels as u16,
            ))
        }

        /// The negotiated sample rate in hertz.
        pub fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        /// The negotiated channel count.
        pub fn channels(&self) -> u16 {
            self.channels
        }

        /// Removes and returns every captured sample so far (interleaved f32 in
        /// [-1, 1]). Empty when nothing new has arrived.
        pub fn drain_samples(&self) -> Vec<f32> {
            let mut guard = self.shared.samples.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return Vec::new();
            }
            std::mem::take(&mut *guard)
        }

        /// Total frames captured since the stream started.
        pub fn frames_captured(&self) -> u64 {
            self.shared.captured.load(Ordering::Relaxed)
        }

        /// Whether the capture stream is still connected and running.
        pub fn is_running(&self) -> bool {
            self.shared.running.load(Ordering::Relaxed)
        }
    }

    impl Drop for PerAppCapture {
        fn drop(&mut self) {
            self.shared.running.store(false, Ordering::SeqCst);
            // SAFETY: the stream and connection are alive; the stream is
            // destroyed once with the loop locked, then the connection tears the
            // core down. The EnumState and listener buffers are leaked, so they
            // outlive every callback the connection can still deliver.
            unsafe {
                if let Some(conn) = &self.conn {
                    pw_thread_loop_lock(conn.thread_loop);
                    self.shared.stream.store(0, Ordering::SeqCst);
                    pw_stream_disconnect(self.stream);
                    pw_stream_destroy(self.stream);
                    pw_thread_loop_unlock(conn.thread_loop);
                }
            }
            self.conn = None;
        }
    }

    // -----------------------------------------------------------------------
    // Speaker mute while recording.
    // -----------------------------------------------------------------------

    struct MuteWait {
        got: AtomicBool,
        value: AtomicBool,
    }

    unsafe extern "C" fn on_mute_param(data: *mut c_void, _seq: c_int, id: u32, _index: u32, _next: u32, param: *const u8) {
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

    /// Mutes the default render endpoint and restores the previous mute state on
    /// drop, so a stopped, failed, or interrupted recording always unmutes the
    /// speakers again.
    pub struct MuteGuard {
        conn: Option<Connection>,
        node: *mut c_void,
        previous_mute: bool,
    }

    // SAFETY: the guard is created and dropped on the recording thread; the
    // PipeWire loop thread only touches it through the param callback.
    unsafe impl Send for MuteGuard {}

    impl MuteGuard {
        /// Mutes the default speaker endpoint. Returns the guard and the mute
        /// state that was in place before (so the caller can report it).
        pub fn mute_default_speakers() -> Result<(Self, bool), String> {
            // Leaked so the registry listener's state pointer outlives the
            // guard, matching the hook and event buffers below.
            let state: &'static mut EnumState = Box::leak(Box::new(EnumState::default()));
            let conn = scan_registry(&mut *state)?;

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
                .and_then(|name| sink_names.iter().find(|(_, n)| n == name).map(|(id, _)| *id))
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
                return Err(format!("could not bind sink node {target_sink} to read its mute state"));
            }
            let wait: &'static MuteWait = Box::leak(Box::new(MuteWait {
                got: AtomicBool::new(false),
                value: AtomicBool::new(false),
            }));
            let events: &'static PwNodeEvents = Box::leak(Box::new(PwNodeEvents {
                version: PW_VERSION_NODE_EVENTS,
                info: None,
                param: Some(on_mute_param),
            }));
            let listener: &'static mut [u8; 128] = Box::leak(Box::new([0u8; 128]));
            conn.lock();
            let listened = unsafe {
                node_add_listener(node, listener.as_mut_ptr().cast(), events, wait as *const MuteWait as *mut c_void)
            };
            // SAFETY: enum_params asks the server for the current Props param.
            let enumerated = listened && unsafe { node_enum_params(node, SPA_PARAM_PROPS) };
            conn.unlock();
            if !enumerated {
                return Err("could not read the sink's current parameters".to_string());
            }

            // The loop thread delivers the param event while this thread polls.
            let mut waited = std::time::Duration::ZERO;
            let budget = std::time::Duration::from_secs(5);
            while !wait.got.load(Ordering::SeqCst) {
                if waited >= budget {
                    return Err("timed out reading the sink's mute state".to_string());
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                waited += std::time::Duration::from_millis(20);
            }
            let previous_mute = wait.value.load(Ordering::SeqCst);

            // Set the requested mute state.
            let pod = build_mute_props_pod(true);
            conn.lock();
            let muted = unsafe { node_set_param(node, SPA_PARAM_PROPS, pod.as_ptr()) };
            conn.unlock();
            if !muted {
                return Err("could not mute the default speakers".to_string());
            }

            Ok((
                MuteGuard {
                    conn: Some(conn),
                    node,
                    previous_mute,
                },
                previous_mute,
            ))
        }

        /// The mute state that was in place before the guard muted the speakers.
        pub fn previous_mute(&self) -> bool {
            self.previous_mute
        }

        /// Restores the previous mute state now, without waiting for drop.
        pub fn restore(&self) {
            // SAFETY: the node proxy and connection are alive until drop; the pod
            // bytes outlive the call.
            if let Some(conn) = &self.conn {
                if !self.node.is_null() {
                    let pod = build_mute_props_pod(self.previous_mute);
                    conn.lock();
                    unsafe {
                        node_set_param(self.node, SPA_PARAM_PROPS, pod.as_ptr());
                    }
                    conn.unlock();
                }
            }
        }
    }

    impl Drop for MuteGuard {
        fn drop(&mut self) {
            self.restore();
            // SAFETY: the connection tears down its PipeWire objects with the
            // loop stopped; the EnumState and listener buffers are leaked, so
            // they outlive it.
            self.conn = None;
        }
    }
}

#[cfg(has_pipewire)]
pub use live::{enumerate_sessions, MuteGuard, PerAppCapture};

// ---------------------------------------------------------------------------
// Fallback when the build did not find libpipewire.
// ---------------------------------------------------------------------------

#[cfg(not(has_pipewire))]
fn unavailable_message() -> String {
    "per-application audio requires PipeWire (libpipewire-0.3 was not found at build time)".to_string()
}

#[cfg(not(has_pipewire))]
pub fn enumerate_sessions() -> Result<Vec<AudioSession>, String> {
    Err(unavailable_message())
}

#[cfg(not(has_pipewire))]
pub struct PerAppCapture;

#[cfg(not(has_pipewire))]
impl PerAppCapture {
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

#[cfg(not(has_pipewire))]
pub struct MuteGuard;

#[cfg(not(has_pipewire))]
impl MuteGuard {
    pub fn mute_default_speakers() -> Result<(Self, bool), String> {
        Err(unavailable_message())
    }

    pub fn previous_mute(&self) -> bool {
        false
    }

    pub fn restore(&self) {}
}