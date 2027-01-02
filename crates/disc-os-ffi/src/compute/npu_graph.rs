//! Direct NPU graph execution for padded NHWC half precision tiles.
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};
use std::sync::Mutex;

type Raw = *mut c_void;
#[cfg(windows)]
type GetProviders = unsafe extern "C" fn(*mut *const *const ProviderHeader, *mut u32) -> u64;
type PropertyHasCapability = unsafe extern "C" fn(u32) -> u64;
type CreateBackend = unsafe extern "C" fn(Raw, *const Raw, *mut Raw) -> u64;
type Free = unsafe extern "C" fn(Raw) -> u64;
type CreateDevice = unsafe extern "C" fn(Raw, *const Raw, *mut Raw) -> u64;
// SDK: QnnLog_Callback_t is (fmt, level, timestamp, va_list); Windows
// aarch64 passes va_list as a pointer.
type LogCallback = unsafe extern "C" fn(*const c_char, u32, u64, *mut c_void);
type LogCreate = unsafe extern "C" fn(LogCallback, u32, *mut Raw) -> u64;
type LogSetLevel = unsafe extern "C" fn(Raw, u32) -> u64;
type CreateContext = unsafe extern "C" fn(Raw, Raw, *const Raw, *mut Raw) -> u64;
type FreeContext = unsafe extern "C" fn(Raw, Raw) -> u64;
type CreateGraph =
    unsafe extern "C" fn(Raw, *const c_char, *const *const GraphConfig, *mut Raw) -> u64;
type CreateTensor = unsafe extern "C" fn(Raw, *mut Tensor) -> u64;
type AddNode = unsafe extern "C" fn(Raw, OpConfig) -> u64;
type Finalize = unsafe extern "C" fn(Raw, Raw, Raw) -> u64;
type Execute = unsafe extern "C" fn(Raw, *const Tensor, u32, *mut Tensor, u32, Raw, Raw) -> u64;

#[repr(C)]
struct ProviderHeader {
    backend_id: u32,
    name: *const c_char,
    versions: [u32; 6],
}
#[repr(C)]
struct Provider {
    backend_id: u32,
    name: *const c_char,
    versions: [u32; 6],
    functions: Functions,
}
#[repr(C)]
struct Functions {
    property: Option<PropertyHasCapability>,
    backend_create: Option<CreateBackend>,
    backend_other: [usize; 6],
    backend_free: Option<Free>,
    context_create: Option<CreateContext>,
    context_other: [usize; 4],
    context_free: Option<FreeContext>,
    graph_create: Option<CreateGraph>,
    graph_other: [usize; 2],
    add_node: Option<AddNode>,
    finalize: Option<Finalize>,
    graph_retrieve: usize,
    execute: Option<Execute>,
    graph_async_and_context_tensor: [usize; 2],
    create_tensor: Option<CreateTensor>,
    // SDK slots 25-27 are the QnnLog trio; slot 39 onward is device
    // infrastructure, which the layout asserts below pin.
    log_create: Option<LogCreate>,
    log_set_level: Option<LogSetLevel>,
    log_free: Option<Free>,
    other: [usize; 11],
    get_infra: Option<unsafe extern "C" fn(*mut *mut c_void) -> u64>,
    device_create: Option<CreateDevice>,
    device_other: [usize; 2],
    device_free: Option<Free>,
}
#[repr(C)]
struct GraphConfig {
    option: u32,
    custom: *const c_void,
}
#[repr(C)]
struct NpuConfig {
    option: u32,
    value: [u64; 6],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Tensor {
    version: u32,
    descriptor: TensorDescriptor,
    tail: [u8; 24],
}
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct Quant([u8; 40]);
#[repr(C)]
#[derive(Clone, Copy)]
struct TensorDescriptor {
    id: u32,
    name: *const c_char,
    kind: u32,
    format: u32,
    data_type: u32,
    quant: Quant,
    rank: u32,
    dims: *mut u32,
    mem_type: u32,
    data: Raw,
    bytes: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Operation {
    name: *const c_char,
    package: *const c_char,
    kind: *const c_char,
    params_count: u32,
    params: *mut Param,
    inputs_count: u32,
    inputs: *mut Tensor,
    outputs_count: u32,
    outputs: *mut Tensor,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct OpConfig {
    version: u32,
    operation: Operation,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Param {
    kind: u32,
    name: *const c_char,
    tensor: Tensor,
}
const _: () = {
    assert!(std::mem::size_of::<ProviderHeader>() == 40);
    assert!(std::mem::size_of::<Provider>() == 392);
    assert!(std::mem::offset_of!(Provider, functions) == 40);
    assert!(std::mem::size_of::<Functions>() == 352);
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, backend_create)
            == 48
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, backend_free)
            == 104
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, context_create)
            == 112
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, context_free)
            == 152
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, graph_create)
            == 160
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, add_node)
            == 184
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, finalize)
            == 192
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, execute) == 208
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, create_tensor)
            == 232
    );
    assert!(std::mem::offset_of!(Functions, log_create) == 25 * 8);
    assert!(std::mem::offset_of!(Functions, log_set_level) == 26 * 8);
    assert!(std::mem::offset_of!(Functions, log_free) == 27 * 8);
    assert!(std::mem::offset_of!(Functions, get_infra) == 39 * 8);
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, device_create)
            == 360
    );
    assert!(
        std::mem::offset_of!(Provider, functions) + std::mem::offset_of!(Functions, device_free)
            == 384
    );
    assert!(std::mem::size_of::<Tensor>() == 144);
    assert!(std::mem::size_of::<TensorDescriptor>() == 112);
    assert!(std::mem::offset_of!(TensorDescriptor, quant) == 32);
    assert!(std::mem::offset_of!(TensorDescriptor, rank) == 72);
    assert!(std::mem::offset_of!(TensorDescriptor, data) == 96);
    assert!(std::mem::size_of::<OpConfig>() == 80);
    assert!(std::mem::size_of::<Param>() == 160);
    assert!(std::mem::size_of::<NpuConfig>() == 56);
    assert!(std::mem::offset_of!(NpuConfig, value) == 8);
};

/// QNN_PROPERTY_GROUP_DEVICE = QNN_PROPERTY_GROUP_CORE (0) + 1500.
#[cfg(windows)]
const QNN_PROPERTY_GROUP_DEVICE: u32 = 1500;
/// QNN_PROPERTY_SUPPORTED = 1000.
#[cfg(windows)]
const QNN_PROPERTY_SUPPORTED: u64 = 1000;

/// Probe the installed Windows QNN HTP provider without acquiring the HTP
/// session mutex or creating a live HTP session. Provider availability alone
/// cannot establish the vector width of a particular adapter, so the value
/// remains unknown until an adapter-specific execution query exists.
///
/// Results are cached behind `npu_package::ProviderFingerprint` so repeated
/// memory-budget or capability scans never re-load the provider DLL.
#[cfg(windows)]
pub(crate) fn probe_hvx_vector_bytes() -> u32 {
    static HVX_CACHE: Mutex<Option<(super::npu_package::ProviderFingerprint, u32)>> =
        Mutex::new(None);
    let fp = super::npu_package::current_fingerprint();
    {
        let guard = HVX_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_fp, bytes)) = guard.as_ref() {
            if *cached_fp == fp {
                return *bytes;
            }
        }
    }
    let measured = (|| -> Option<u32> {
        let prepared = super::npu_package::prepare().ok()?;
        let library = super::npu_package::load_prepared(&prepared).ok()?;
        let _stdout_silence = super::StdoutSilence::enter();
        // SAFETY: `load_prepared` resolved `QnnInterface_getProviders` from the live DLL.
        let providers: GetProviders = unsafe { std::mem::transmute(library.providers) };
        let mut list = null();
        let mut len = 0u32;
        if unsafe { providers(&mut list, &mut len) } != 0 || list.is_null() || len == 0 {
            return None;
        }
        let mut candidates = Vec::new();
        for i in 0..len {
            // SAFETY: `list` has `len` slots valid while `library` is loaded.
            let ptr = unsafe { *list.add(i as usize) };
            if ptr.is_null() {
                continue;
            }
            let header = unsafe { &*ptr };
            candidates.push(super::npu_provider::Candidate {
                index: i as usize,
                header: super::npu_provider::Header {
                    backend_id: header.backend_id,
                    versions: header.versions,
                },
            });
        }
        let selected = super::npu_provider::negotiate(&candidates, len)?;
        // SAFETY: `selected` is a live provider position returned by `negotiate`.
        let p = unsafe { provider_entry(list, selected) };
        let f = &p.functions;
        if f.device_create.is_none() || f.get_infra.is_none() {
            return None;
        }
        if let Some(has_cap) = f.property {
            // SAFETY: `QnnProperty_hasCapability` takes a QnnProperty_Key_t value.
            if unsafe { has_cap(QNN_PROPERTY_GROUP_DEVICE) } != QNN_PROPERTY_SUPPORTED {
                return None;
            }
        }
        Some(0)
    })()
    .unwrap_or(0);
    let mut guard = HVX_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some((fp, measured));
    measured
}

/// Bounded capture of formatted QNN error-level messages emitted during the
/// active NPU session. Because `NpuSessionLock` serializes NPU sessions, each
/// session clears this buffer on entry and drains it into any error diagnostic
/// so callers and retry classification receive the formatted QNN reason while
/// default runs keep stderr at 0 bytes.
static SESSION_QNN_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
const MAX_SESSION_QNN_ERRORS: usize = 16;

fn clear_session_errors() {
    let mut guard = SESSION_QNN_ERRORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.clear();
}

fn record_session_error(line: &str) {
    let mut guard = SESSION_QNN_ERRORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if guard.len() < MAX_SESSION_QNN_ERRORS {
        guard.push(line.to_owned());
    }
}

fn take_session_errors() -> Vec<String> {
    let mut guard = SESSION_QNN_ERRORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    std::mem::take(&mut *guard)
}

#[cfg(any(windows, test))]
fn attach_session_errors(mut error: String, captured: &[String]) -> String {
    if !captured.is_empty() {
        error.push_str("; qnn_log=[");
        error.push_str(&captured.join(" | "));
        error.push(']');
    }
    error
}

/// Returns the index immediately after a C printf conversion specifier starting
/// at `bytes[start]` (where `bytes[start] == b'%'`), or `None` if it is not a
/// conversion specifier (`%%` is handled separately by callers).
fn printf_specifier_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    if i >= bytes.len() || bytes[i] == b'%' {
        return None;
    }
    // Flags
    while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
        i += 1;
    }
    // Width
    if i < bytes.len() && bytes[i] == b'*' {
        i += 1;
    } else {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    // Precision
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    }
    // Length modifiers (ISO C + MSVC I32/I64/I)
    if i + 2 < bytes.len()
        && bytes[i] == b'I'
        && ((bytes[i + 1] == b'6' && bytes[i + 2] == b'4')
            || (bytes[i + 1] == b'3' && bytes[i + 2] == b'2'))
    {
        i += 3;
    } else if i + 1 < bytes.len()
        && ((bytes[i] == b'h' && bytes[i + 1] == b'h')
            || (bytes[i] == b'l' && bytes[i + 1] == b'l'))
    {
        i += 2;
    } else if i < bytes.len() && matches!(bytes[i], b'h' | b'l' | b'j' | b'z' | b't' | b'L' | b'I')
    {
        i += 1;
    }
    // Conversion specifier
    if i < bytes.len()
        && matches!(
            bytes[i],
            b'd' | b'i'
                | b'u'
                | b'o'
                | b'x'
                | b'X'
                | b'f'
                | b'F'
                | b'e'
                | b'E'
                | b'g'
                | b'G'
                | b'a'
                | b'A'
                | b'c'
                | b's'
                | b'p'
                | b'n'
        )
    {
        Some(i + 1)
    } else {
        None
    }
}

/// Returns `true` if `text` contains at least one unescaped C printf conversion
/// specifier (e.g. `%d`, `%s`, `%#x`). Escaped `%%` does not count.
fn has_printf_specifier(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if bytes.get(i + 1) == Some(&b'%') {
                i += 2;
                continue;
            }
            if printf_specifier_end(bytes, i).is_some() {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Replaces any unexpanded C printf conversion specifiers with `<arg>` and
/// unescapes `%%` to `%`, so raw `%d`/`%s` format tokens never leak when no
/// `va_list` argument pointer is available.
fn sanitize_unexpanded_format(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut chunk_start = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if bytes.get(i + 1) == Some(&b'%') {
                out.push_str(&text[chunk_start..i]);
                out.push('%');
                i += 2;
                chunk_start = i;
                continue;
            }
            if let Some(end) = printf_specifier_end(bytes, i) {
                out.push_str(&text[chunk_start..i]);
                out.push_str("<arg>");
                i = end;
                chunk_start = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[chunk_start..]);
    out
}

#[cfg(windows)]
mod c_format {
    use std::ffi::{c_char, c_void};
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    /// Microsoft UCRT `<corecrt_stdio_config.h>` option bit for C99-compliant
    /// `vsnprintf` behavior (`1ULL << 1`).
    const CRT_INTERNAL_PRINTF_STANDARD_SNPRINTF_BEHAVIOR: u64 = 1u64 << 1;

    type StdioCommonVsprintf = unsafe extern "C" fn(
        options: u64,
        buffer: *mut c_char,
        buffer_count: usize,
        format: *const c_char,
        locale: *mut c_void,
        arglist: *mut c_void,
    ) -> i32;

    type MsvcrtVsnprintf = unsafe extern "C" fn(
        buffer: *mut c_char,
        buffer_count: usize,
        format: *const c_char,
        arglist: *mut c_void,
    ) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    #[derive(Clone, Copy)]
    enum Formatter {
        Ucrt(StdioCommonVsprintf),
        Msvcrt(MsvcrtVsnprintf),
        Unavailable,
    }

    fn resolve_symbol(dll: &str, symbol: &'static [u8]) -> Option<*mut c_void> {
        let wide: Vec<u16> = dll.encode_utf16().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated UTF-16 and `LOAD_LIBRARY_SEARCH_SYSTEM32`
        // confines resolution to the OS system directory. The handle stays loaded
        // for the process lifetime because the symbol pointer is cached in OnceLock.
        let module =
            unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            return None;
        }
        // SAFETY: `module` remains loaded and `symbol` is a NUL-terminated static string.
        let proc = unsafe { GetProcAddress(module, symbol.as_ptr()) };
        (!proc.is_null()).then_some(proc)
    }

    fn formatter() -> Formatter {
        static FORMATTER: OnceLock<Formatter> = OnceLock::new();
        *FORMATTER.get_or_init(|| {
            if let Some(proc) = resolve_symbol("ucrtbase.dll", b"__stdio_common_vsprintf\0") {
                // SAFETY: `ucrtbase.dll` exports `__stdio_common_vsprintf` with the
                // exact Microsoft UCRT C ABI on Windows x64 and ARM64.
                return Formatter::Ucrt(unsafe { std::mem::transmute(proc) });
            }
            if let Some(proc) = resolve_symbol("msvcrt.dll", b"_vsnprintf\0") {
                // SAFETY: `msvcrt.dll` exports `_vsnprintf` with the standard C ABI.
                return Formatter::Msvcrt(unsafe { std::mem::transmute(proc) });
            }
            Formatter::Unavailable
        })
    }

    /// Formats `fmt` with a Windows `va_list` (`char*` on both x64 and ARM64)
    /// into a bounded 4 KB stack buffer without creating a static linker
    /// dependency on inline UCRT `vsnprintf`.
    ///
    /// # Safety
    /// `fmt` must be a valid NUL-terminated C format string and `args` must be
    /// a valid non-null Windows `va_list` matching `fmt`'s conversion specifiers.
    pub(super) unsafe fn format_va_list(fmt: *const c_char, args: *mut c_void) -> Option<String> {
        if fmt.is_null() || args.is_null() {
            return None;
        }
        let mut buf = [0u8; 4096];
        let kind = formatter();
        let written = match kind {
            Formatter::Ucrt(func) => unsafe {
                func(
                    CRT_INTERNAL_PRINTF_STANDARD_SNPRINTF_BEHAVIOR,
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    fmt,
                    null_mut(),
                    args,
                )
            },
            Formatter::Msvcrt(func) => unsafe {
                func(buf.as_mut_ptr().cast(), buf.len() - 1, fmt, args)
            },
            Formatter::Unavailable => return None,
        };
        *buf.last_mut().unwrap() = 0;
        if written < 0 {
            if matches!(kind, Formatter::Msvcrt(_)) {
                let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(0);
                if nul_pos > 0 {
                    return Some(String::from_utf8_lossy(&buf[..nul_pos]).into_owned());
                }
            }
            return None;
        }
        let max_len = (written as usize).min(buf.len() - 1);
        let nul_pos = buf[..=max_len]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(max_len);
        Some(String::from_utf8_lossy(&buf[..nul_pos]).into_owned())
    }
}

/// Formats one QNN log message when its severity is within `max_level`,
/// expanding `va_list` arguments on Windows via `ucrtbase.dll`
/// `__stdio_common_vsprintf` and sanitizing any unexpandable format tokens so
/// raw `%d`/`%s` specifiers never leak.
///
/// # Safety
/// `fmt` must be either null or a valid pointer to a NUL-terminated C string.
/// When `args` is non-null on Windows, it must be a valid Windows `va_list`
/// matching `fmt`'s conversion specifiers.
unsafe fn format_log_line(
    fmt: *const c_char,
    level: u32,
    timestamp: u64,
    args: *mut c_void,
    max_level: u32,
) -> Option<String> {
    if level > max_level {
        return None;
    }
    let text = if fmt.is_null() {
        String::from("(null)")
    } else {
        // SAFETY: non-null `fmt` is a NUL-terminated C string per QNN contract.
        let raw = unsafe { std::ffi::CStr::from_ptr(fmt) }.to_string_lossy();
        let expanded = if has_printf_specifier(&raw) {
            #[cfg(windows)]
            {
                // SAFETY: forwarded from QNN's callback contract when `args` is non-null.
                let formatted = if !args.is_null() {
                    unsafe { c_format::format_va_list(fmt, args) }
                } else {
                    None
                };
                formatted.unwrap_or_else(|| sanitize_unexpanded_format(&raw))
            }
            #[cfg(not(windows))]
            {
                let _ = args;
                sanitize_unexpanded_format(&raw)
            }
        } else {
            let _ = args;
            if raw.contains("%%") {
                sanitize_unexpanded_format(&raw)
            } else {
                raw.into_owned()
            }
        };
        expanded.trim_end_matches(['\r', '\n']).to_owned()
    };
    Some(format!("[qnn level={level} ts={timestamp}] {text}"))
}

/// Renders one QNN log message from the runtime callback.
///
/// Arguments are expanded with the platform `va_list` on Windows (via
/// dynamically resolved `ucrtbase.dll::__stdio_common_vsprintf`, keeping
/// static MSVC linking free of inline `vsnprintf` symbol errors).
///
/// Default runs (`DISC_LIBRARY_QNN_LOG` unset or non-verbose) capture
/// formatted error-level messages into the active session's diagnostic buffer
/// while keeping stderr completely silent (0 bytes), so neither transient
/// retries nor benign runtime notices pollute stderr. Setting
/// `DISC_LIBRARY_QNN_LOG=verbose` emits readable, fully formatted diagnostics
/// to stderr under the stderr lock.
///
/// # Safety
/// The runtime supplies `fmt` (null or NUL-terminated C string) and `args`
/// (matching Windows `va_list` `char*` on x64 and ARM64).
unsafe extern "C" fn log_to_stderr(
    fmt: *const c_char,
    level: u32,
    timestamp: u64,
    args: *mut c_void,
) {
    // SDK log levels: ERROR=1, WARN=2, INFO=3, VERBOSE=4, DEBUG=5.
    let active_level = super::qnn_log_level();
    // SAFETY: forwarded from the QNN log callback contract.
    if let Some(line) = unsafe { format_log_line(fmt, level, timestamp, args, active_level) } {
        if level <= super::QNN_LOG_LEVEL_ERROR {
            record_session_error(&line);
        }
        if active_level == super::QNN_LOG_LEVEL_VERBOSE {
            let _ = writeln!(std::io::stderr(), "{line}");
        }
    }
}

/// Creates a QNN logger writing diagnostics to stderr at the active level
/// (`QNN_LOG_LEVEL_ERROR` by default, or `QNN_LOG_LEVEL_VERBOSE` when
/// `DISC_LIBRARY_QNN_LOG=verbose`).
///
/// # Safety
/// `log_create` must belong to a live QNN provider matching
/// `QnnLog_create(callback, maxLogLevel, &logger)`, and `logger` must point
/// to a writable handle slot.
unsafe fn create_logger(log_create: LogCreate, logger: &mut Raw) -> u64 {
    let level = super::qnn_log_level();
    // SAFETY: forwarded from the caller's live provider and output-slot invariants.
    unsafe { log_create(log_to_stderr, level, logger) }
}

#[cfg(windows)]
struct Handles {
    backend: Raw,
    device: Raw,
    context: Raw,
    logger: Raw,
    backend_free: Free,
    device_free: Free,
    context_free: FreeContext,
    // A logger only exists when the provider exposed both logCreate and
    // logFree, so a non-null logger always carries its free function.
    log_free: Option<Free>,
}
#[cfg(windows)]
impl Handles {
    fn close(&mut self, trace: &mut String) -> Result<(), String> {
        let mut failed = false;
        // SAFETY: these handles came from this provider; context owns the graph,
        // the logger outlives the backend and device that reference it, and
        // teardown runs before unloading the provider library.
        unsafe {
            if !self.context.is_null() {
                let code = (self.context_free)(self.context, null_mut());
                trace.push_str(&format!("; contextFree={code:#x}"));
                failed |= code != 0;
                self.context = null_mut();
            }
            if !self.device.is_null() {
                let code = (self.device_free)(self.device);
                trace.push_str(&format!("; deviceFree={code:#x}"));
                failed |= code != 0;
                self.device = null_mut();
            }
            if !self.backend.is_null() {
                let code = (self.backend_free)(self.backend);
                trace.push_str(&format!("; backendFree={code:#x}"));
                failed |= code != 0;
                self.backend = null_mut();
            }
            if !self.logger.is_null() {
                // A non-null logger implies the provider exposed logFree;
                // the graph layer creates a logger only when both are
                // present, so the free function is always available here.
                if let Some(log_free) = self.log_free {
                    let code = log_free(self.logger);
                    trace.push_str(&format!("; logFree={code:#x}"));
                    failed |= code != 0;
                }
                self.logger = null_mut();
            }
        }
        if failed {
            Err(format!("{trace}; QNN teardown failed"))
        } else {
            Ok(())
        }
    }
}
#[cfg(windows)]
impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: error paths retain only successfully created handles. The
        // guard releases them in reverse ownership order while the DLL lives.
        unsafe {
            if !self.context.is_null() {
                (self.context_free)(self.context, null_mut());
            }
            if !self.device.is_null() {
                (self.device_free)(self.device);
            }
            if !self.backend.is_null() {
                (self.backend_free)(self.backend);
            }
            if !self.logger.is_null() {
                if let Some(log_free) = self.log_free {
                    log_free(self.logger);
                }
            }
        }
    }
}
#[cfg(windows)]
fn check(name: &str, code: u64, trace: &mut String) -> Result<(), String> {
    trace.push_str(&format!("; {name}={code:#x}"));
    if code == 0 {
        Ok(())
    } else if super::npu_lock::is_contention_status(code) {
        Err(format!("{trace}; {name} failed with {code:#x} (NPU contention)"))
    } else {
        Err(format!("{trace}; {name} failed with {code:#x}"))
    }
}
#[cfg(windows)]
fn count(dims: &[u32]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d as usize)
            .ok_or("tensor dimension overflow".to_string())
    })
}
#[cfg(windows)]
fn tensor_with_ptr(
    name: *const c_char,
    kind: u32,
    ty: u32,
    rank: u32,
    dims: *mut u32,
    data: Raw,
    bytes: u32,
) -> Tensor {
    let mut quant = Quant([0u8; 40]);
    quant.0[..4].copy_from_slice(&0x7fff_ffffu32.to_ne_bytes());
    quant.0[4..8].copy_from_slice(&0x7fff_ffffu32.to_ne_bytes());
    Tensor {
        version: 1,
        descriptor: TensorDescriptor {
            id: 0,
            name,
            kind,
            format: 0,
            data_type: ty,
            quant,
            rank,
            dims,
            mem_type: 0,
            data,
            bytes,
        },
        tail: [0; 24],
    }
}
#[cfg(windows)]
fn tensor(
    name: &[u8],
    kind: u32,
    ty: u32,
    dims: &mut [u32],
    data: Raw,
    bytes: u32,
) -> Tensor {
    tensor_with_ptr(
        name.as_ptr().cast(),
        kind,
        ty,
        dims.len() as u32,
        dims.as_mut_ptr(),
        data,
        bytes,
    )
}
#[cfg(windows)]
fn op(
    name: &[u8],
    kind: &[u8],
    inputs: &mut [Tensor],
    outputs: &mut [Tensor],
    params: &mut [Param],
) -> OpConfig {
    OpConfig {
        version: 1,
        operation: Operation {
            name: name.as_ptr().cast(),
            package: c"qti.aisw".as_ptr(),
            kind: kind.as_ptr().cast(),
            params_count: params.len() as u32,
            params: params.as_mut_ptr(),
            inputs_count: inputs.len() as u32,
            inputs: inputs.as_mut_ptr(),
            outputs_count: outputs.len() as u32,
            outputs: outputs.as_mut_ptr(),
        },
    }
}

/// Resolves the negotiated provider's entry from the DLL's list.
///
/// `QnnInterface_getProviders` returns an array of pointers; each slot
/// holds the address of one provider entry, and the entry itself is the
/// `QnnInterface_t` whose header and function table this layer reads.
/// Casting the slot address to a `Provider` reads the struct from the slot
/// array instead of the entry it points at, so every function pointer comes
/// from adjacent list memory and the first vtable call jumps into it: that
/// is the 0xC00000AA / 0xC0000005 crash this layer had on Windows ARM64.
///
/// The returned reference is valid for as long as the provider DLL stays
/// loaded, which every caller here holds for the whole execution.
///
/// # Safety
/// `list` must point at `selected` valid provider slots returned by
/// `QnnInterface_getProviders`, and every slot must point at a live
/// `Provider`-shaped `QnnInterface_t` that stays loaded for the lifetime
/// the caller gives the returned reference.
unsafe fn provider_entry<'a>(
    list: *const *const ProviderHeader,
    selected: usize,
) -> &'a Provider {
    // SAFETY: the caller guarantees `list` holds `selected` live provider
    // slots; the slot holds the selected provider's entry pointer.
    let entry = unsafe { *list.add(selected) };
    // SAFETY: the entry points at the Provider-shaped QnnInterface_t the
    // provider DLL owns and keeps loaded through this execution.
    unsafe { &*entry.cast::<Provider>() }
}

#[cfg(windows)]
pub(super) fn execute(
    input: &[u16],
    shape: [u32; 4],
    filters: &[u16],
    filter_shape: [u32; 4],
    scale: u32,
) -> Result<(Vec<u16>, String), String> {
    if shape[0] != 1
        || shape.iter().any(|&x| x == 0)
        || filter_shape.iter().any(|&x| x == 0)
        || shape[3] != filter_shape[2]
        || !matches!(scale, 1 | 2)
        || shape[1] < filter_shape[0]
        || shape[2] < filter_shape[1]
    {
        return Err("invalid NHWC convolution dimensions".into());
    }
    if count(&shape)? != input.len() || count(&filter_shape)? != filters.len() {
        return Err("tensor length differs from shape".into());
    }
    if scale == 2 && filter_shape[3] % 4 != 0 {
        return Err("DepthToSpace requires four output phases".into());
    }
    let conv_shape = [
        1,
        shape[1] - filter_shape[0] + 1,
        shape[2] - filter_shape[1] + 1,
        filter_shape[3],
    ];
    let out_shape = [
        1,
        conv_shape[1]
            .checked_mul(scale)
            .ok_or("output height overflow")?,
        conv_shape[2]
            .checked_mul(scale)
            .ok_or("output width overflow")?,
        conv_shape[3] / (scale * scale),
    ];
    let output_len = count(&out_shape)?;
    let bytes = |n: usize| -> Result<u32, String> {
        u32::try_from(n.checked_mul(2).ok_or("byte length overflow")?)
            .map_err(|_| "QNN buffer exceeds u32 bytes".into())
    };
    let plan = GraphPlan {
        shape,
        filter_shape,
        scale,
        conv_shape,
        out_shape,
        output_len,
        input_bytes: bytes(input.len())?,
        filter_bytes: bytes(filters.len())?,
        conv_bytes: bytes(count(&conv_shape)?)?,
        output_bytes: bytes(output_len)?,
    };
    if crate::fs::shutdown_requested() {
        return Err("NPU shutdown requested; aborted NPU graph execution".into());
    }
    // Resolve QNN provider package and CDSP transport paths outside
    // `NpuSessionLock` whenever no active scoped session is open yet so
    // registry/SetupAPI enumeration never extends the cross-process mutex hold.
    let need_prepare = session_scope_depth() == 0
        || ACTIVE_SESSION.with_borrow(|slot| slot.is_none());
    let mut prepared = if need_prepare {
        Some(super::npu_package::prepare()?)
    } else {
        None
    };
    super::npu_lock::retry_on_contention_cancellable(
        super::npu_lock::NPU_MAX_RETRIES,
        std::process::id(),
        crate::fs::shutdown_requested,
        |ms| {
            let _ = crate::fs::wait_for_shutdown_timeout(std::time::Duration::from_millis(ms));
        },
        || execute_attempt(input, filters, &plan, &mut prepared),
    )
}

#[cfg(windows)]
pub(super) fn execute_model_into(
    input: &[u16],
    shape: [u32; 4],
    layers: &[super::ModelLayer<'_>],
    key: [u64; 2],
    output: &mut Vec<u16>,
) -> Result<String, String> {
    if shape[0] != 1
        || shape.iter().any(|&x| x == 0)
        || layers.is_empty()
        || shape[3] != u32::try_from(layers[0].in_channels).unwrap_or(0)
        || layers
            .windows(2)
            .any(|pair| pair[0].out_channels != pair[1].in_channels)
    {
        return Err("invalid NPU model graph dimensions".into());
    }
    for (index, layer) in layers.iter().enumerate() {
        let expected = layer
            .out_channels
            .checked_mul(layer.in_channels)
            .and_then(|n| n.checked_mul(9))
            .ok_or("NPU model filter size overflow")?;
        if layer.weights.len() != expected
            || layer.bias.len() != layer.out_channels
            || layer
                .prelu
                .is_some_and(|alpha| alpha.len() != 1 && alpha.len() != layer.out_channels)
        {
            return Err(format!("NPU model layer {index} has invalid tensor lengths"));
        }
    }
    if count(&shape)? != input.len() {
        return Err("tensor length differs from shape".into());
    }
    let output_channels = u32::try_from(layers[layers.len() - 1].out_channels)
        .map_err(|_| "NPU channels exceed u32")?;
    let out_shape = [1, shape[1], shape[2], output_channels];
    let output_len = count(&out_shape)?;
    let bytes = |n: usize| -> Result<u32, String> {
        u32::try_from(n.checked_mul(2).ok_or("byte length overflow")?)
            .map_err(|_| "QNN buffer exceeds u32 bytes".into())
    };
    let plan = ModelPlan {
        shape,
        output_channels,
        output_len,
        input_bytes: bytes(input.len())?,
        output_bytes: bytes(output_len)?,
        key,
    };
    if crate::fs::shutdown_requested() {
        return Err("NPU shutdown requested; aborted NPU model graph execution".into());
    }
    let need_prepare = session_scope_depth() == 0
        || ACTIVE_SESSION.with_borrow(|slot| slot.is_none());
    let mut prepared = if need_prepare {
        Some(super::npu_package::prepare()?)
    } else {
        None
    };
    super::npu_lock::retry_on_contention_cancellable(
        super::npu_lock::NPU_MAX_RETRIES,
        std::process::id(),
        crate::fs::shutdown_requested,
        |ms| {
            let _ = crate::fs::wait_for_shutdown_timeout(std::time::Duration::from_millis(ms));
        },
        || execute_model_attempt(input, layers, &plan, &mut prepared, output),
    )
}

const MAX_SESSION_GRAPHS: usize = 512;

thread_local! {
    static SESSION_SCOPE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(windows)]
    static ACTIVE_SESSION: std::cell::RefCell<Option<NpuSession>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn session_scope_depth() -> usize {
    SESSION_SCOPE_DEPTH.with(std::cell::Cell::get)
}

pub(super) fn enter_session_scope() {
    SESSION_SCOPE_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
}

pub(super) fn exit_session_scope_checked() -> Result<Option<String>, String> {
    let remaining = SESSION_SCOPE_DEPTH.with(|depth| {
        let next = depth.get().saturating_sub(1);
        depth.set(next);
        next
    });
    if remaining > 0 {
        return Ok(None);
    }
    #[cfg(windows)]
    {
        let session = ACTIVE_SESSION.with_borrow_mut(Option::take);
        match session {
            Some(active) => active.close().map(Some),
            None => Ok(None),
        }
    }
    #[cfg(not(windows))]
    {
        Ok(None)
    }
}

pub(super) fn exit_session_scope_abort() {
    let remaining = SESSION_SCOPE_DEPTH.with(|depth| {
        let next = depth.get().saturating_sub(1);
        depth.set(next);
        next
    });
    if remaining == 0 {
        #[cfg(windows)]
        {
            let _ = ACTIVE_SESSION.with_borrow_mut(Option::take);
        }
    }
}

fn graph_name_cstr(graph_id: usize) -> std::ffi::CString {
    std::ffi::CString::new(format!("tile_{graph_id}"))
        .expect("ASCII graph identifier contains no interior NUL")
}

fn find_cached_graph_index<'a, T>(
    entries: &'a [T],
    key_of: impl Fn(&'a T) -> ([u32; 4], [u32; 4], u32, &'a [u16]),
    shape: [u32; 4],
    filter_shape: [u32; 4],
    scale: u32,
    filters: &[u16],
) -> Option<usize> {
    entries.iter().position(|entry| {
        let (s, fs, sc, flt) = key_of(entry);
        s == shape && fs == filter_shape && sc == scale && flt == filters
    })
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct GraphPlan {
    shape: [u32; 4],
    filter_shape: [u32; 4],
    scale: u32,
    conv_shape: [u32; 4],
    out_shape: [u32; 4],
    output_len: usize,
    input_bytes: u32,
    filter_bytes: u32,
    conv_bytes: u32,
    output_bytes: u32,
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct ProviderFns {
    context_create: CreateContext,
    graph_create: CreateGraph,
    create_tensor: CreateTensor,
    add_node: AddNode,
    finalize: Finalize,
    execute: Execute,
}

#[cfg(windows)]
struct CompiledGraph {
    shape: [u32; 4],
    filter_shape: [u32; 4],
    scale: u32,
    filters: Vec<u16>,
    graph: Raw,
    input_tensor: Tensor,
    output_tensor: Tensor,
    exec_out_dims: [u32; 4],
    compile_trace: String,
}

#[cfg(windows)]
#[derive(Clone, Copy)]
struct ModelPlan {
    shape: [u32; 4],
    output_channels: u32,
    output_len: usize,
    input_bytes: u32,
    output_bytes: u32,
    key: [u64; 2],
}

#[cfg(windows)]
struct FusedGraph {
    shape: [u32; 4],
    key: [u64; 2],
    graph: Raw,
    input_tensor: Tensor,
    output_tensor: Tensor,
    exec_out_dims: [u32; 4],
    compile_trace: String,
}

#[cfg(windows)]
struct OwnedModelLayer {
    weights: Vec<f32>,
    bias: Vec<f32>,
    prelu: Option<Vec<f32>>,
    in_channels: usize,
    out_channels: usize,
}

#[cfg(windows)]
impl OwnedModelLayer {
    fn from_ref(layer: &super::ModelLayer<'_>) -> Self {
        Self {
            weights: layer.weights.to_vec(),
            bias: layer.bias.to_vec(),
            prelu: layer.prelu.map(|slice| slice.to_vec()),
            in_channels: layer.in_channels,
            out_channels: layer.out_channels,
        }
    }

    fn as_ref(&self) -> super::ModelLayer<'_> {
        super::ModelLayer {
            weights: &self.weights,
            bias: &self.bias,
            prelu: self.prelu.as_deref(),
            in_channels: self.in_channels,
            out_channels: self.out_channels,
        }
    }
}

#[cfg(windows)]
enum NpuSessionReq {
    Execute {
        input: Vec<u16>,
        filters: Vec<u16>,
        plan: GraphPlan,
    },
    ExecuteModel {
        input: Vec<u16>,
        layers: Vec<OwnedModelLayer>,
        plan: ModelPlan,
        output: Vec<u16>,
    },
}

#[cfg(windows)]
enum NpuSessionResp {
    Execute(Vec<u16>, String, u64),
    ExecuteModel {
        result: Result<String, String>,
        output: Vec<u16>,
        generation: u64,
    },
}

/// Active NPU session running QNN driver calls on a dedicated worker thread
/// while the caller thread owns `NpuSessionLock` (`Local\DiscLibraryNpuMutex`)
/// and `StdoutSilence`. If process shutdown arrives while a driver call is
/// blocked, `NpuBoundedSession` bounds the wait to `NPU_SHUTDOWN_GRACE_MS`,
/// detaches the wedged worker if necessary, and immediately releases
/// `Local\DiscLibraryNpuMutex`.
#[cfg(windows)]
struct NpuSession {
    bounded: super::npu_lock::NpuBoundedSession<NpuSessionReq, NpuSessionResp>,
    cached_fused_keys: std::collections::HashSet<([u32; 4], [u64; 2])>,
    worker_generation: u64,
}

/// `!Send` QNN driver state owned exclusively by the dedicated session worker
/// thread so handles are created, executed, and torn down on one OS thread.
///
/// Field declaration order enforces Rust's top-to-bottom drop sequence:
/// `power` -> `handles` -> `_library`.
#[cfg(windows)]
struct NpuSessionInner {
    compiled: Vec<CompiledGraph>,
    fused: Vec<FusedGraph>,
    next_graph_id: usize,
    context_generation: u64,
    fns: ProviderFns,
    trace_header: String,
    power: Option<super::npu_power::Power>,
    handles: Handles,
    _library: super::npu_package::Library,
}

#[cfg(windows)]
fn execute_attempt(
    input: &[u16],
    filters: &[u16],
    plan: &GraphPlan,
    prepared: &mut Option<super::npu_package::PreparedProvider>,
) -> Result<(Vec<u16>, String), String> {
    if session_scope_depth() > 0 {
        let needs_open = ACTIVE_SESSION.with_borrow(|slot| slot.is_none());
        if needs_open {
            if prepared.is_none() {
                *prepared = Some(super::npu_package::prepare()?);
            }
            let session = NpuSession::open(prepared.as_ref().unwrap())?;
            ACTIVE_SESSION.with_borrow_mut(|slot| *slot = Some(session));
        }
        let result = ACTIVE_SESSION.with_borrow_mut(|slot| {
            slot.as_mut()
                .expect("active NPU session initialized")
                .execute_plan(input, filters, plan)
        });
        if let Err(err) = &result {
            if super::npu_lock::is_npu_contention_error(err)
                || super::npu_lock::is_npu_shutdown_error(err)
            {
                // Release `StdoutSilence` and `NpuSessionLock` in strict reverse
                // order before `retry_on_contention` sleeps or shutdown unwinds.
                let _ = ACTIVE_SESSION.with_borrow_mut(Option::take);
            }
        }
        result
    } else {
        if prepared.is_none() {
            *prepared = Some(super::npu_package::prepare()?);
        }
        let mut session = NpuSession::open(prepared.as_ref().unwrap())?;
        let exec_result = session.execute_plan(input, filters, plan);
        let close_result = session.close();
        match (exec_result, close_result) {
            (Ok((output, mut trace)), Ok(close_trace)) => {
                trace.push_str(&close_trace);
                Ok((output, trace))
            }
            (Err(err), _) => Err(err),
            (Ok(_), Err(close_err)) => Err(close_err),
        }
    }
}

#[cfg(windows)]
fn execute_model_attempt(
    input: &[u16],
    layers: &[super::ModelLayer<'_>],
    plan: &ModelPlan,
    prepared: &mut Option<super::npu_package::PreparedProvider>,
    output: &mut Vec<u16>,
) -> Result<String, String> {
    if session_scope_depth() > 0 {
        let needs_open = ACTIVE_SESSION.with_borrow(|slot| slot.is_none());
        if needs_open {
            if prepared.is_none() {
                *prepared = Some(super::npu_package::prepare()?);
            }
            let session = NpuSession::open(prepared.as_ref().unwrap())?;
            ACTIVE_SESSION.with_borrow_mut(|slot| *slot = Some(session));
        }
        let result = ACTIVE_SESSION.with_borrow_mut(|slot| {
            slot.as_mut()
                .expect("active NPU session initialized")
                .execute_model_plan(input, layers, plan, output)
        });
        if let Err(err) = &result {
            if super::npu_lock::is_npu_contention_error(err)
                || super::npu_lock::is_npu_shutdown_error(err)
            {
                let _ = ACTIVE_SESSION.with_borrow_mut(Option::take);
            }
        }
        result
    } else {
        if prepared.is_none() {
            *prepared = Some(super::npu_package::prepare()?);
        }
        let mut session = NpuSession::open(prepared.as_ref().unwrap())?;
        let exec_result = session.execute_model_plan(input, layers, plan, output);
        let close_result = session.close();
        match (exec_result, close_result) {
            (Ok(mut trace), Ok(close_trace)) => {
                trace.push_str(&close_trace);
                Ok(trace)
            }
            (Err(err), _) => Err(err),
            (Ok(_), Err(close_err)) => Err(close_err),
        }
    }
}

#[cfg(windows)]
struct FusedGraphArena {
    names: Vec<std::ffi::CString>,
    dims: Vec<Box<[u32]>>,
    static_u16: Vec<Vec<u16>>,
    static_u32: Vec<Vec<u32>>,
}

#[cfg(windows)]
impl FusedGraphArena {
    fn new() -> Self {
        Self {
            names: Vec::new(),
            dims: Vec::new(),
            static_u16: Vec::new(),
            static_u32: Vec::new(),
        }
    }

    fn push_name(&mut self, name: String) -> *const c_char {
        let cstr = std::ffi::CString::new(name).expect("ASCII QNN identifier has no interior NUL");
        let ptr = cstr.as_ptr();
        self.names.push(cstr);
        ptr
    }

    fn push_dims(&mut self, dims: &[u32]) -> (u32, *mut u32) {
        let mut boxed: Box<[u32]> = dims.into();
        let rank = boxed.len() as u32;
        let ptr = boxed.as_mut_ptr();
        self.dims.push(boxed);
        (rank, ptr)
    }

    fn push_u16(&mut self, values: Vec<u16>) -> Result<(Raw, u32), String> {
        let bytes = u32::try_from(
            values
                .len()
                .checked_mul(2)
                .ok_or("QNN FP16 static tensor byte overflow")?,
        )
        .map_err(|_| "QNN FP16 static tensor exceeds u32 bytes")?;
        let ptr = values.as_ptr() as Raw;
        self.static_u16.push(values);
        Ok((ptr, bytes))
    }

    fn push_u32(&mut self, mut values: Vec<u32>) -> Result<(Raw, u32), String> {
        let bytes = u32::try_from(
            values
                .len()
                .checked_mul(4)
                .ok_or("QNN U32 param tensor byte overflow")?,
        )
        .map_err(|_| "QNN U32 param tensor exceeds u32 bytes")?;
        let ptr = values.as_mut_ptr().cast();
        self.static_u32.push(values);
        Ok((ptr, bytes))
    }
}

#[cfg(windows)]
impl NpuSession {
    fn open(prepared: &super::npu_package::PreparedProvider) -> Result<Self, String> {
        // Lock order invariant: acquire the cross-process NPU mutex FIRST, then
        // silence native C/OS stdout SECOND. Drop runs in strict reverse order
        // (worker teardown/detach -> stdout silence -> cross-process mutex)
        // across normal returns, errors, panics, and shutdown cancellations.
        let npu_lock = super::npu_lock::NpuSessionLock::acquire()?;
        let stdout_silence = super::StdoutSilence::enter();
        let prepared_owned = prepared.clone();
        let bounded = super::npu_lock::NpuBoundedSession::open_with_lock(
            npu_lock,
            Some(stdout_silence),
            None,
            std::time::Duration::from_millis(super::npu_lock::NPU_SHUTDOWN_GRACE_MS),
            true,
            move |was_abandoned, _cancel| {
                NpuSessionInner::open_on_worker(was_abandoned, &prepared_owned)
            },
            |inner, req, _cancel| match req {
                NpuSessionReq::Execute {
                    input,
                    filters,
                    plan,
                } => {
                    let (output, trace) = inner.execute_plan(&input, &filters, &plan)?;
                    Ok(NpuSessionResp::Execute(
                        output,
                        trace,
                        inner.context_generation,
                    ))
                }
                NpuSessionReq::ExecuteModel {
                    input,
                    layers,
                    plan,
                    mut output,
                } => {
                    let layer_refs: Vec<super::ModelLayer<'_>> =
                        layers.iter().map(OwnedModelLayer::as_ref).collect();
                    let result =
                        inner.execute_model_plan(&input, &layer_refs, &plan, &mut output);
                    Ok(NpuSessionResp::ExecuteModel {
                        result,
                        output,
                        generation: inner.context_generation,
                    })
                }
            },
            |inner, _cancel| inner.close(),
        )?;
        Ok(Self {
            bounded,
            cached_fused_keys: std::collections::HashSet::new(),
            worker_generation: 0,
        })
    }

    fn execute_plan(
        &mut self,
        input: &[u16],
        filters: &[u16],
        plan: &GraphPlan,
    ) -> Result<(Vec<u16>, String), String> {
        let req = NpuSessionReq::Execute {
            input: input.to_vec(),
            filters: filters.to_vec(),
            plan: *plan,
        };
        match self.bounded.call(req)? {
            NpuSessionResp::Execute(output, trace, generation) => {
                if generation != self.worker_generation {
                    self.worker_generation = generation;
                    self.cached_fused_keys.clear();
                }
                Ok((output, trace))
            }
            NpuSessionResp::ExecuteModel { .. } => {
                Err("NPU worker returned unexpected model response".into())
            }
        }
    }

    fn execute_model_plan(
        &mut self,
        input: &[u16],
        layers: &[super::ModelLayer<'_>],
        plan: &ModelPlan,
        output: &mut Vec<u16>,
    ) -> Result<String, String> {
        let cache_key = (plan.shape, plan.key);
        let owned_layers = if self.cached_fused_keys.contains(&cache_key) {
            Vec::new()
        } else {
            layers.iter().map(OwnedModelLayer::from_ref).collect()
        };
        let req = NpuSessionReq::ExecuteModel {
            input: input.to_vec(),
            layers: owned_layers,
            plan: *plan,
            output: std::mem::take(output),
        };
        match self.bounded.call(req)? {
            NpuSessionResp::ExecuteModel {
                result,
                output: returned_output,
                generation,
            } => {
                *output = returned_output;
                if generation != self.worker_generation {
                    self.worker_generation = generation;
                    self.cached_fused_keys.clear();
                }
                if result.is_ok() {
                    self.cached_fused_keys.insert(cache_key);
                } else {
                    self.cached_fused_keys.clear();
                }
                result
            }
            NpuSessionResp::Execute(..) => {
                Err("NPU worker returned unexpected tile response".into())
            }
        }
    }

    fn close(self) -> Result<String, String> {
        self.bounded.close()
    }
}

#[cfg(windows)]
impl NpuSessionInner {
    fn open_on_worker(
        was_abandoned: bool,
        prepared: &super::npu_package::PreparedProvider,
    ) -> Result<Self, String> {
        clear_session_errors();
        let opened = Self::init_locked(was_abandoned, prepared);
        let captured_errors = take_session_errors();
        match opened {
            Ok((fns, trace_header, power, handles, library)) => Ok(Self {
                compiled: Vec::new(),
                fused: Vec::new(),
                next_graph_id: 0,
                context_generation: 0,
                fns,
                trace_header,
                power: Some(power),
                handles,
                _library: library,
            }),
            Err(error) => Err(attach_session_errors(error, &captured_errors)),
        }
    }

    fn init_locked(
        was_abandoned: bool,
        prepared: &super::npu_package::PreparedProvider,
    ) -> Result<
        (
            ProviderFns,
            String,
            super::npu_power::Power,
            Handles,
            super::npu_package::Library,
        ),
        String,
    > {
        let library = super::npu_package::load_prepared_in_silenced_session(prepared)?;
        let mut trace = format!("package={}; load=ok", library.path);
        if was_abandoned {
            trace.push_str("; mutex=abandoned");
        }
        // SAFETY: `load_prepared` resolved QnnInterface_getProviders from the live DLL.
        let providers: GetProviders = unsafe { std::mem::transmute(library.providers) };
        let mut list = null();
        let mut len = 0;
        check(
            "QnnInterface_getProviders",
            unsafe { providers(&mut list, &mut len) },
            &mut trace,
        )?;
        if list.is_null() {
            return Err(format!("{trace}; null provider list"));
        }
        let mut candidates = Vec::new();
        for i in 0..len {
            // SAFETY: a successful provider query supplies an array of `len`
            // pointers valid until the library is unloaded.
            let ptr = unsafe { *list.add(i as usize) };
            if ptr.is_null() {
                continue;
            }
            let header = unsafe { &*ptr };
            candidates.push(super::npu_provider::Candidate {
                index: i as usize,
                header: super::npu_provider::Header {
                    backend_id: header.backend_id,
                    versions: header.versions,
                },
            });
        }
        let selected = super::npu_provider::negotiate(&candidates, len)
            .ok_or_else(|| format!("{trace}; no NPU provider with core API major 2"))?;
        // SAFETY: `selected` is a position `negotiate` returned for this list,
        // and every slot it named holds a live provider entry.
        let p = unsafe { provider_entry(list, selected) };
        trace.push_str(&format!(
            "; backend_id={}; core={}.{}.{}; backend={}.{}.{}",
            p.backend_id,
            p.versions[0],
            p.versions[1],
            p.versions[2],
            p.versions[3],
            p.versions[4],
            p.versions[5]
        ));
        let f = &p.functions;
        let backend_create = f.backend_create.ok_or("QNN backendCreate unavailable")?;
        let backend_free = f.backend_free.ok_or("QNN backendFree unavailable")?;
        let device_create = f.device_create.ok_or("QNN deviceCreate unavailable")?;
        let device_free = f.device_free.ok_or("QNN deviceFree unavailable")?;
        let context_create = f.context_create.ok_or("QNN contextCreate unavailable")?;
        let context_free = f.context_free.ok_or("QNN contextFree unavailable")?;
        let graph_create = f.graph_create.ok_or("QNN graphCreate unavailable")?;
        let create_tensor = f
            .create_tensor
            .ok_or("QNN tensorCreateGraphTensor unavailable")?;
        let add_node = f.add_node.ok_or("QNN graphAddNode unavailable")?;
        let finalize = f.finalize.ok_or("QNN graphFinalize unavailable")?;
        let execute = f.execute.ok_or("QNN graphExecute unavailable")?;
        let get_infra = f
            .get_infra
            .ok_or("QNN deviceGetInfrastructure unavailable")?;
        let mut h = Handles {
            backend: null_mut(),
            device: null_mut(),
            context: null_mut(),
            logger: null_mut(),
            backend_free,
            device_free,
            context_free,
            log_free: f.log_free,
        };
        if let Some(log_create) = f.log_create.filter(|_| f.log_free.is_some()) {
            // SAFETY: logCreate belongs to the selected live provider and the
            // output slot is writable; the handle is checked before any use.
            check(
                "logCreate",
                unsafe { create_logger(log_create, &mut h.logger) },
                &mut trace,
            )?;
            if h.logger.is_null() {
                return Err(format!("{trace}; logCreate returned null handle"));
            }
        }
        // SAFETY: all function pointers belong to the selected live provider;
        // the output slots are writable and each returned handle is checked.
        check(
            "backendCreate",
            unsafe { backend_create(h.logger, null(), &mut h.backend) },
            &mut trace,
        )?;
        if h.backend.is_null() {
            return Err(format!("{trace}; backendCreate returned null handle"));
        }
        check(
            "deviceCreate",
            unsafe { device_create(h.logger, null(), &mut h.device) },
            &mut trace,
        )?;
        if h.device.is_null() {
            return Err(format!("{trace}; deviceCreate returned null handle"));
        }
        let power =
            unsafe { super::npu_power::burst(get_infra) }.map_err(|e| format!("{trace}; {e}"))?;
        trace.push_str(
            "; deviceGetInfrastructure=0x0; createPowerConfigId=0x0; setPowerConfig=0x0",
        );
        check(
            "contextCreate",
            unsafe { context_create(h.backend, h.device, null(), &mut h.context) },
            &mut trace,
        )?;
        if h.context.is_null() {
            return Err(format!("{trace}; contextCreate returned null handle"));
        }
        let fns = ProviderFns {
            context_create,
            graph_create,
            create_tensor,
            add_node,
            finalize,
            execute,
        };
        Ok((fns, trace, power, h, library))
    }

    fn reset_context(&mut self) -> Result<(), String> {
        self.compiled.clear();
        self.fused.clear();
        self.context_generation = self.context_generation.wrapping_add(1);
        let mut trace = self.trace_header.clone();
        if !self.handles.context.is_null() {
            // SAFETY: `context` was created by this provider and is freed once.
            let code = unsafe { (self.handles.context_free)(self.handles.context, null_mut()) };
            self.handles.context = null_mut();
            check("contextFree", code, &mut trace)?;
        }
        // SAFETY: `backend` and `device` remain live in `self.handles`.
        check(
            "contextCreate",
            unsafe {
                (self.fns.context_create)(
                    self.handles.backend,
                    self.handles.device,
                    null(),
                    &mut self.handles.context,
                )
            },
            &mut trace,
        )?;
        if self.handles.context.is_null() {
            return Err(format!("{trace}; contextCreate returned null handle"));
        }
        Ok(())
    }

    fn compile_graph(&mut self, filters: &[u16], plan: &GraphPlan) -> Result<usize, String> {
        let shape = plan.shape;
        let filter_shape = plan.filter_shape;
        let scale = plan.scale;
        let conv_shape = plan.conv_shape;
        let out_shape = plan.out_shape;
        let input_bytes = plan.input_bytes;
        let filter_bytes = plan.filter_bytes;
        let conv_bytes = plan.conv_bytes;
        let output_bytes = plan.output_bytes;

        let graph_name = graph_name_cstr(self.next_graph_id);
        self.next_graph_id = self.next_graph_id.wrapping_add(1);

        let mut compile_trace = String::new();
        let mut fp16 = NpuConfig {
            option: 2,
            value: [0; 6],
        };
        fp16.value[0] = 1;
        let configs = [GraphConfig {
            option: 0,
            custom: (&mut fp16 as *mut NpuConfig).cast(),
        }];
        let config_ptrs = [&configs[0] as *const GraphConfig, null()];
        let mut graph = null_mut();
        // SAFETY: context is live, fp16 and graph_name outlive the call, and
        // config_ptrs is a NUL-terminated array of config pointers.
        let created = unsafe {
            (self.fns.graph_create)(
                self.handles.context,
                graph_name.as_ptr(),
                config_ptrs.as_ptr(),
                &mut graph,
            )
        };
        compile_trace.push_str(&format!("; graphCreate={created:#x}"));
        if created != 0 {
            compile_trace
                .push_str("; graphCreate custom config rejected; retrying with runtime defaults");
            // SAFETY: context and graph_name are live; NULL requests runtime defaults.
            check(
                "graphCreate",
                unsafe {
                    (self.fns.graph_create)(
                        self.handles.context,
                        graph_name.as_ptr(),
                        null(),
                        &mut graph,
                    )
                },
                &mut compile_trace,
            )?;
        }
        if graph.is_null() {
            return Err(format!(
                "{}{compile_trace}; graphCreate returned null handle",
                self.trace_header
            ));
        }
        let mut input_dims = shape;
        let mut filter_dims = filter_shape;
        let mut conv_dims = conv_shape;
        let mut out_dims = out_shape;
        let mut x = tensor(
            b"input\0",
            0,
            0x216,
            &mut input_dims,
            null_mut(),
            input_bytes,
        );
        let mut w = tensor(
            b"filter\0",
            4,
            0x216,
            &mut filter_dims,
            filters.as_ptr() as Raw,
            filter_bytes,
        );
        let mut y = tensor(
            b"conv\0",
            if scale == 1 { 1 } else { 3 },
            0x216,
            &mut conv_dims,
            null_mut(),
            conv_bytes,
        );
        let mut z = tensor(
            b"output\0",
            1,
            0x216,
            &mut out_dims,
            null_mut(),
            output_bytes,
        );
        let create_tensor = self.fns.create_tensor;
        let add_node = self.fns.add_node;
        let finalize = self.fns.finalize;
        for (name, t) in [("input", &mut x), ("filter", &mut w), ("conv", &mut y)] {
            check(
                &format!("tensorCreateGraphTensor({name})"),
                unsafe { create_tensor(graph, t) },
                &mut compile_trace,
            )
            .map_err(|e| format!("{}{e}", self.trace_header))?;
        }
        if scale == 2 {
            check(
                "tensorCreateGraphTensor(output)",
                unsafe { create_tensor(graph, &mut z) },
                &mut compile_trace,
            )
            .map_err(|e| format!("{}{e}", self.trace_header))?;
        }
        let mut stride_dims = [2u32];
        let mut pad_dims = [2u32, 2];
        let mut stride_values = [1u32, 1];
        let mut pad_values = [0u32; 4];
        let stride = tensor(
            b"stride\0",
            4,
            0x132,
            &mut stride_dims,
            stride_values.as_mut_ptr().cast(),
            8,
        );
        let pad = tensor(
            b"pad_amount\0",
            4,
            0x132,
            &mut pad_dims,
            pad_values.as_mut_ptr().cast(),
            16,
        );
        let mut conv_params = [
            Param {
                kind: 1,
                name: c"stride".as_ptr(),
                tensor: stride,
            },
            Param {
                kind: 1,
                name: c"pad_amount".as_ptr(),
                tensor: pad,
            },
        ];
        for (name, param) in ["stride", "pad_amount"]
            .into_iter()
            .zip(conv_params.iter_mut())
        {
            check(
                &format!("tensorCreateGraphTensor({name})"),
                unsafe { create_tensor(graph, &mut param.tensor) },
                &mut compile_trace,
            )
            .map_err(|e| format!("{}{e}", self.trace_header))?;
        }
        let mut conv_inputs = [x, w];
        let mut conv_outputs = [y];
        check(
            "graphAddNode(Conv2d)",
            unsafe {
                add_node(
                    graph,
                    op(
                        b"convolution\0",
                        b"Conv2d\0",
                        &mut conv_inputs,
                        &mut conv_outputs,
                        &mut conv_params,
                    ),
                )
            },
            &mut compile_trace,
        )
        .map_err(|e| format!("{}{e}", self.trace_header))?;
        let mut block = [2u32, 2];
        let mut block_dims = [2u32];
        if scale == 2 {
            let block_tensor = tensor(
                b"block\0",
                4,
                0x132,
                &mut block_dims,
                block.as_mut_ptr().cast(),
                8,
            );
            let mut params = [Param {
                kind: 1,
                name: c"block_size".as_ptr(),
                tensor: block_tensor,
            }];
            check(
                "tensorCreateGraphTensor(block_size)",
                unsafe { create_tensor(graph, &mut params[0].tensor) },
                &mut compile_trace,
            )
            .map_err(|e| format!("{}{e}", self.trace_header))?;
            let mut inputs = [y];
            let mut outputs = [z];
            check(
                "graphAddNode(DepthToSpace)",
                unsafe {
                    add_node(
                        graph,
                        op(
                            b"shuffle\0",
                            b"DepthToSpace\0",
                            &mut inputs,
                            &mut outputs,
                            &mut params,
                        ),
                    )
                },
                &mut compile_trace,
            )
            .map_err(|e| format!("{}{e}", self.trace_header))?;
        }
        check(
            "graphFinalize",
            unsafe { finalize(graph, null_mut(), null_mut()) },
            &mut compile_trace,
        )
        .map_err(|e| format!("{}{e}", self.trace_header))?;

        // Null out stack-scoped dimension and data pointers before caching the
        // registered tensor descriptors; each execution binds fresh stack dims
        // and caller slice pointers synchronously.
        x.descriptor.dims = null_mut();
        x.descriptor.data = null_mut();
        let mut output_tensor = if scale == 1 { y } else { z };
        output_tensor.descriptor.dims = null_mut();
        output_tensor.descriptor.data = null_mut();
        let exec_out_dims = if scale == 1 { conv_shape } else { out_shape };

        self.compiled.push(CompiledGraph {
            shape,
            filter_shape,
            scale,
            filters: filters.to_vec(),
            graph,
            input_tensor: x,
            output_tensor,
            exec_out_dims,
            compile_trace,
        });
        Ok(self.compiled.len() - 1)
    }

    fn ensure_compiled(&mut self, filters: &[u16], plan: &GraphPlan) -> Result<usize, String> {
        if let Some(idx) = find_cached_graph_index(
            &self.compiled,
            |g| (g.shape, g.filter_shape, g.scale, g.filters.as_slice()),
            plan.shape,
            plan.filter_shape,
            plan.scale,
            filters,
        ) {
            return Ok(idx);
        }
        if self.compiled.len() + self.fused.len() >= MAX_SESSION_GRAPHS {
            self.reset_context()?;
        }
        match self.compile_graph(filters, plan) {
            Ok(idx) => Ok(idx),
            Err(err)
                if (!self.compiled.is_empty() || !self.fused.is_empty())
                    && !super::npu_lock::is_npu_contention_error(&err) =>
            {
                self.reset_context()?;
                self.compile_graph(filters, plan)
            }
            Err(err) => Err(err),
        }
    }

    fn compile_fused_graph(
        &mut self,
        layers: &[super::ModelLayer<'_>],
        plan: &ModelPlan,
    ) -> Result<usize, String> {
        let shape = plan.shape;
        let h = shape[1];
        let w = shape[2];
        let out_shape = [1, h, w, plan.output_channels];

        let graph_name = std::ffi::CString::new(format!("model_{}", self.next_graph_id))
            .expect("ASCII graph identifier contains no interior NUL");
        self.next_graph_id = self.next_graph_id.wrapping_add(1);

        let mut compile_trace = String::new();
        let mut fp16 = NpuConfig {
            option: 2,
            value: [0; 6],
        };
        fp16.value[0] = 1;
        // QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION = 1;
        // type = 1 (GRAPH_FINALIZE_OPTIMIZATION_FLAG), floatValue = 3.0 (O3).
        let mut opt_o3 = NpuConfig {
            option: 1,
            value: [0; 6],
        };
        opt_o3.value[0] = 1u64 | (u64::from(3.0f32.to_bits()) << 32);
        // type = 4 (ENABLE_DLBC), floatValue = 1.0 (hardware DDR bandwidth compression).
        let mut dlbc = NpuConfig {
            option: 1,
            value: [0; 6],
        };
        dlbc.value[0] = 4u64 | (u64::from(1.0f32.to_bits()) << 32);
        // QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE = 3; 0 = maximum hardware VTCM.
        let mut vtcm_max = NpuConfig {
            option: 3,
            value: [0; 6],
        };
        let configs_full = [
            GraphConfig {
                option: 0,
                custom: (&mut fp16 as *mut NpuConfig).cast(),
            },
            GraphConfig {
                option: 0,
                custom: (&mut opt_o3 as *mut NpuConfig).cast(),
            },
            GraphConfig {
                option: 0,
                custom: (&mut dlbc as *mut NpuConfig).cast(),
            },
            GraphConfig {
                option: 0,
                custom: (&mut vtcm_max as *mut NpuConfig).cast(),
            },
        ];
        let config_ptrs_full = [
            &configs_full[0] as *const GraphConfig,
            &configs_full[1] as *const GraphConfig,
            &configs_full[2] as *const GraphConfig,
            &configs_full[3] as *const GraphConfig,
            null(),
        ];
        let mut graph = null_mut();
        // SAFETY: context is live, config structs and graph_name outlive the call,
        // and config_ptrs_* are NUL-terminated arrays of config pointers.
        let mut created = unsafe {
            (self.fns.graph_create)(
                self.handles.context,
                graph_name.as_ptr(),
                config_ptrs_full.as_ptr(),
                &mut graph,
            )
        };
        compile_trace.push_str(&format!("; graphCreate(fp16+O3+dlbc+vtcm)={created:#x}"));
        if created != 0 {
            let config_ptrs_o3 = [
                &configs_full[0] as *const GraphConfig,
                &configs_full[1] as *const GraphConfig,
                null(),
            ];
            created = unsafe {
                (self.fns.graph_create)(
                    self.handles.context,
                    graph_name.as_ptr(),
                    config_ptrs_o3.as_ptr(),
                    &mut graph,
                )
            };
            compile_trace.push_str(&format!("; graphCreate(fp16+O3)={created:#x}"));
        }
        if created != 0 {
            let config_ptrs_fp16 = [&configs_full[0] as *const GraphConfig, null()];
            created = unsafe {
                (self.fns.graph_create)(
                    self.handles.context,
                    graph_name.as_ptr(),
                    config_ptrs_fp16.as_ptr(),
                    &mut graph,
                )
            };
            compile_trace.push_str(&format!("; graphCreate(fp16)={created:#x}"));
        }
        if created != 0 {
            compile_trace
                .push_str("; graphCreate custom config rejected; retrying with runtime defaults");
            check(
                "graphCreate",
                unsafe {
                    (self.fns.graph_create)(
                        self.handles.context,
                        graph_name.as_ptr(),
                        null(),
                        &mut graph,
                    )
                },
                &mut compile_trace,
            )?;
        }
        if graph.is_null() {
            return Err(format!(
                "{}{compile_trace}; graphCreate returned null handle",
                self.trace_header
            ));
        }

        let create_tensor = self.fns.create_tensor;
        let add_node = self.fns.add_node;
        let finalize = self.fns.finalize;

        // Every tensor name, dimension slice, and static weight/bias/alpha/param
        // buffer stays pinned at a stable heap address inside `arena` until
        // after `graphFinalize` completes.
        let mut arena = FusedGraphArena::new();

        let (in_rank, in_dims_ptr) = arena.push_dims(&shape);
        let in_name = arena.push_name("input".into());
        let mut x = tensor_with_ptr(
            in_name,
            0,
            0x216,
            in_rank,
            in_dims_ptr,
            null_mut(),
            plan.input_bytes,
        );
        let mut step_trace = String::new();
        check(
            "tensorCreateGraphTensor(input)",
            unsafe { create_tensor(graph, &mut x) },
            &mut step_trace,
        )
        .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

        let mut current = x;
        for (idx, layer) in layers.iter().enumerate() {
            let is_last = idx + 1 == layers.len();
            let has_prelu = layer.prelu.is_some();
            let in_c_u32 = u32::try_from(layer.in_channels)
                .map_err(|_| "NPU layer input channels exceed u32")?;
            let out_c_u32 = u32::try_from(layer.out_channels)
                .map_err(|_| "NPU layer output channels exceed u32")?;

            // Filter weights in QNN HWIO layout [3, 3, in_c, out_c].
            let filter_u16 = super::npu_tiles::model_filters(
                layer.weights,
                layer.in_channels,
                layer.out_channels,
            )?;
            let (w_ptr, w_bytes) = arena.push_u16(filter_u16)?;
            let (w_rank, w_dims_ptr) = arena.push_dims(&[3, 3, in_c_u32, out_c_u32]);
            let w_name = arena.push_name(format!("l{idx}_w"));
            let mut w_tensor =
                tensor_with_ptr(w_name, 4, 0x216, w_rank, w_dims_ptr, w_ptr, w_bytes);
            step_trace.clear();
            check(
                &format!("tensorCreateGraphTensor(l{idx}_w)"),
                unsafe { create_tensor(graph, &mut w_tensor) },
                &mut step_trace,
            )
            .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

            // Bias tensor [out_c] as FP16.
            let mut bias_u16 = Vec::with_capacity(layer.out_channels);
            for &b in layer.bias {
                bias_u16.push(super::npu_tiles::half_finite(b)?);
            }
            let (b_ptr, b_bytes) = arena.push_u16(bias_u16)?;
            let (b_rank, b_dims_ptr) = arena.push_dims(&[out_c_u32]);
            let b_name = arena.push_name(format!("l{idx}_b"));
            let mut b_tensor =
                tensor_with_ptr(b_name, 4, 0x216, b_rank, b_dims_ptr, b_ptr, b_bytes);
            step_trace.clear();
            check(
                &format!("tensorCreateGraphTensor(l{idx}_b)"),
                unsafe { create_tensor(graph, &mut b_tensor) },
                &mut step_trace,
            )
            .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

            // Conv2d output tensor [1, H, W, out_c].
            let conv_out_shape = [1, h, w, out_c_u32];
            let conv_out_len = count(&conv_out_shape)?;
            let conv_out_bytes = u32::try_from(
                conv_out_len
                    .checked_mul(2)
                    .ok_or("QNN conv output byte overflow")?,
            )
            .map_err(|_| "QNN conv output exceeds u32 bytes")?;
            let conv_is_final = is_last && !has_prelu;
            let (co_rank, co_dims_ptr) = arena.push_dims(&conv_out_shape);
            let co_name = arena.push_name(if conv_is_final {
                "output".into()
            } else {
                format!("l{idx}_conv")
            });
            let mut conv_out = tensor_with_ptr(
                co_name,
                if conv_is_final { 1 } else { 3 },
                0x216,
                co_rank,
                co_dims_ptr,
                null_mut(),
                conv_out_bytes,
            );
            step_trace.clear();
            check(
                &format!("tensorCreateGraphTensor(l{idx}_conv)"),
                unsafe { create_tensor(graph, &mut conv_out) },
                &mut step_trace,
            )
            .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

            // Conv2d params: stride=[1,1], pad_amount=[[1,1],[1,1]] (same-padding).
            let (stride_ptr, stride_bytes) = arena.push_u32(vec![1, 1])?;
            let (stride_rank, stride_dims_ptr) = arena.push_dims(&[2]);
            let stride_name = arena.push_name(format!("l{idx}_stride"));
            let stride_tensor = tensor_with_ptr(
                stride_name,
                4,
                0x132,
                stride_rank,
                stride_dims_ptr,
                stride_ptr,
                stride_bytes,
            );

            let (pad_ptr, pad_bytes) = arena.push_u32(vec![1, 1, 1, 1])?;
            let (pad_rank, pad_dims_ptr) = arena.push_dims(&[2, 2]);
            let pad_name = arena.push_name(format!("l{idx}_pad"));
            let pad_tensor = tensor_with_ptr(
                pad_name,
                4,
                0x132,
                pad_rank,
                pad_dims_ptr,
                pad_ptr,
                pad_bytes,
            );

            let mut conv_params = [
                Param {
                    kind: 1,
                    name: c"stride".as_ptr(),
                    tensor: stride_tensor,
                },
                Param {
                    kind: 1,
                    name: c"pad_amount".as_ptr(),
                    tensor: pad_tensor,
                },
            ];
            for (pname, param) in ["stride", "pad_amount"]
                .into_iter()
                .zip(conv_params.iter_mut())
            {
                step_trace.clear();
                check(
                    &format!("tensorCreateGraphTensor(l{idx}_{pname})"),
                    unsafe { create_tensor(graph, &mut param.tensor) },
                    &mut step_trace,
                )
                .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;
            }

            let conv_op_name = arena.push_name(format!("l{idx}_conv_op"));
            let mut conv_inputs = [current, w_tensor, b_tensor];
            let mut conv_outputs = [conv_out];
            step_trace.clear();
            check(
                &format!("graphAddNode(l{idx}_Conv2d)"),
                unsafe {
                    add_node(
                        graph,
                        OpConfig {
                            version: 1,
                            operation: Operation {
                                name: conv_op_name,
                                package: c"qti.aisw".as_ptr(),
                                kind: c"Conv2d".as_ptr(),
                                params_count: conv_params.len() as u32,
                                params: conv_params.as_mut_ptr(),
                                inputs_count: conv_inputs.len() as u32,
                                inputs: conv_inputs.as_mut_ptr(),
                                outputs_count: conv_outputs.len() as u32,
                                outputs: conv_outputs.as_mut_ptr(),
                            },
                        },
                    )
                },
                &mut step_trace,
            )
            .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

            if let Some(alpha) = layer.prelu {
                let mut alpha_u16 = Vec::with_capacity(layer.out_channels);
                if alpha.len() == 1 {
                    let v = super::npu_tiles::half_finite(alpha[0])?;
                    alpha_u16.resize(layer.out_channels, v);
                } else {
                    for &a in alpha {
                        alpha_u16.push(super::npu_tiles::half_finite(a)?);
                    }
                }
                let (a_ptr, a_bytes) = arena.push_u16(alpha_u16)?;
                let (a_rank, a_dims_ptr) = arena.push_dims(&[out_c_u32]);
                let a_name = arena.push_name(format!("l{idx}_alpha"));
                let mut alpha_tensor =
                    tensor_with_ptr(a_name, 4, 0x216, a_rank, a_dims_ptr, a_ptr, a_bytes);
                step_trace.clear();
                check(
                    &format!("tensorCreateGraphTensor(l{idx}_alpha)"),
                    unsafe { create_tensor(graph, &mut alpha_tensor) },
                    &mut step_trace,
                )
                .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

                let (po_rank, po_dims_ptr) = arena.push_dims(&conv_out_shape);
                let po_name = arena.push_name(if is_last {
                    "output".into()
                } else {
                    format!("l{idx}_act")
                });
                let mut prelu_out = tensor_with_ptr(
                    po_name,
                    if is_last { 1 } else { 3 },
                    0x216,
                    po_rank,
                    po_dims_ptr,
                    null_mut(),
                    conv_out_bytes,
                );
                step_trace.clear();
                check(
                    &format!("tensorCreateGraphTensor(l{idx}_act)"),
                    unsafe { create_tensor(graph, &mut prelu_out) },
                    &mut step_trace,
                )
                .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;

                let prelu_op_name = arena.push_name(format!("l{idx}_prelu_op"));
                let mut prelu_inputs = [conv_out, alpha_tensor];
                let mut prelu_outputs = [prelu_out];
                step_trace.clear();
                check(
                    &format!("graphAddNode(l{idx}_Prelu)"),
                    unsafe {
                        add_node(
                            graph,
                            OpConfig {
                                version: 1,
                                operation: Operation {
                                    name: prelu_op_name,
                                    package: c"qti.aisw".as_ptr(),
                                    kind: c"Prelu".as_ptr(),
                                    params_count: 0,
                                    params: null_mut(),
                                    inputs_count: prelu_inputs.len() as u32,
                                    inputs: prelu_inputs.as_mut_ptr(),
                                    outputs_count: prelu_outputs.len() as u32,
                                    outputs: prelu_outputs.as_mut_ptr(),
                                },
                            },
                        )
                    },
                    &mut step_trace,
                )
                .map_err(|e| format!("{}{compile_trace}{e}", self.trace_header))?;
                current = prelu_out;
            } else {
                current = conv_out;
            }
        }

        compile_trace.push_str(&format!("; fused_layers={}", layers.len()));
        check(
            "graphFinalize",
            unsafe { finalize(graph, null_mut(), null_mut()) },
            &mut compile_trace,
        )
        .map_err(|e| format!("{}{e}", self.trace_header))?;
        drop(arena);

        // Null out stack/arena pointers before caching the registered tensor descriptors.
        x.descriptor.name = null();
        x.descriptor.dims = null_mut();
        x.descriptor.data = null_mut();
        current.descriptor.name = null();
        current.descriptor.dims = null_mut();
        current.descriptor.data = null_mut();

        self.fused.push(FusedGraph {
            shape,
            key: plan.key,
            graph,
            input_tensor: x,
            output_tensor: current,
            exec_out_dims: out_shape,
            compile_trace,
        });
        Ok(self.fused.len() - 1)
    }

    fn ensure_fused_compiled(
        &mut self,
        layers: &[super::ModelLayer<'_>],
        plan: &ModelPlan,
    ) -> Result<usize, String> {
        if let Some(idx) = self
            .fused
            .iter()
            .position(|g| g.shape == plan.shape && g.key == plan.key)
        {
            return Ok(idx);
        }
        if self.compiled.len() + self.fused.len() >= MAX_SESSION_GRAPHS {
            self.reset_context()?;
        }
        match self.compile_fused_graph(layers, plan) {
            Ok(idx) => Ok(idx),
            Err(err)
                if (!self.compiled.is_empty() || !self.fused.is_empty())
                    && !super::npu_lock::is_npu_contention_error(&err) =>
            {
                self.reset_context()?;
                self.compile_fused_graph(layers, plan)
            }
            Err(err) => Err(err),
        }
    }

    fn execute_model_plan(
        &mut self,
        input: &[u16],
        layers: &[super::ModelLayer<'_>],
        plan: &ModelPlan,
        output: &mut Vec<u16>,
    ) -> Result<String, String> {
        if output.len() != plan.output_len {
            output.clear();
            output
                .try_reserve_exact(plan.output_len)
                .map_err(|e| format!("output allocation failed: {e}"))?;
            output.resize(plan.output_len, 0x7d01u16);
        } else {
            // Sentinel first and last elements detect an unexecuted write without
            // zeroing 33 MB single-threaded on every reused frame buffer.
            if let Some(first) = output.first_mut() {
                *first = 0x7d01u16;
            }
            if let Some(last) = output.last_mut() {
                *last = 0x7d01u16;
            }
        }

        clear_session_errors();
        let outcome = (|| -> Result<String, String> {
            let idx = self.ensure_fused_compiled(layers, plan)?;
            let fg = &self.fused[idx];
            let mut in_dims = fg.shape;
            let mut out_dims = fg.exec_out_dims;
            let mut exec_in = fg.input_tensor;
            exec_in.descriptor.name = c"input".as_ptr();
            exec_in.descriptor.dims = in_dims.as_mut_ptr();
            exec_in.descriptor.data = input.as_ptr() as Raw;
            exec_in.descriptor.bytes = plan.input_bytes;
            let mut exec_out = fg.output_tensor;
            exec_out.descriptor.name = c"output".as_ptr();
            exec_out.descriptor.dims = out_dims.as_mut_ptr();
            exec_out.descriptor.data = output.as_mut_ptr().cast();
            exec_out.descriptor.bytes = plan.output_bytes;

            let mut trace = format!("{}{}", self.trace_header, fg.compile_trace);
            // SAFETY: `fg.graph` is finalized in `self.handles.context`,
            // `exec_in` and `exec_out` carry the registered IDs and live stack
            // dimension arrays, and buffers match their checked byte lengths.
            check(
                "graphExecute",
                unsafe {
                    (self.fns.execute)(
                        fg.graph,
                        &exec_in,
                        1,
                        &mut exec_out,
                        1,
                        null_mut(),
                        null_mut(),
                    )
                },
                &mut trace,
            )?;
            // Vectorization-friendly finite check over all FP16 outputs.
            let mut has_nonfinite = false;
            for chunk in output.chunks_exact(8) {
                let any = ((chunk[0] & 0x7c00) == 0x7c00)
                    | ((chunk[1] & 0x7c00) == 0x7c00)
                    | ((chunk[2] & 0x7c00) == 0x7c00)
                    | ((chunk[3] & 0x7c00) == 0x7c00)
                    | ((chunk[4] & 0x7c00) == 0x7c00)
                    | ((chunk[5] & 0x7c00) == 0x7c00)
                    | ((chunk[6] & 0x7c00) == 0x7c00)
                    | ((chunk[7] & 0x7c00) == 0x7c00);
                if any {
                    has_nonfinite = true;
                    break;
                }
            }
            if !has_nonfinite {
                for &bits in output.chunks_exact(8).remainder() {
                    if (bits & 0x7c00) == 0x7c00 {
                        has_nonfinite = true;
                        break;
                    }
                }
            }
            if has_nonfinite {
                if let Some((index, &bits)) = output
                    .iter()
                    .enumerate()
                    .find(|(_, bits)| (**bits & 0x7c00) == 0x7c00)
                {
                    return Err(format!(
                        "{trace}; graphExecute produced nonfinite FP16 at index {index}: {bits:#06x}"
                    ));
                }
            }
            Ok(trace)
        })();
        let captured = take_session_errors();
        match outcome {
            Ok(trace) => Ok(trace),
            Err(error) => Err(attach_session_errors(error, &captured)),
        }
    }

    fn execute_plan(
        &mut self,
        input: &[u16],
        filters: &[u16],
        plan: &GraphPlan,
    ) -> Result<(Vec<u16>, String), String> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(plan.output_len)
            .map_err(|e| format!("output allocation failed: {e}"))?;
        // A signaling NaN bit pattern marks output elements the provider did not write.
        output.resize(plan.output_len, 0x7d01u16);

        clear_session_errors();
        let outcome = (|| -> Result<String, String> {
            let idx = self.ensure_compiled(filters, plan)?;
            let cg = &self.compiled[idx];
            let mut in_dims = cg.shape;
            let mut out_dims = cg.exec_out_dims;
            let mut exec_in = cg.input_tensor;
            exec_in.descriptor.dims = in_dims.as_mut_ptr();
            exec_in.descriptor.data = input.as_ptr() as Raw;
            exec_in.descriptor.bytes = plan.input_bytes;
            let mut exec_out = cg.output_tensor;
            exec_out.descriptor.dims = out_dims.as_mut_ptr();
            exec_out.descriptor.data = output.as_mut_ptr().cast();
            exec_out.descriptor.bytes = plan.output_bytes;

            let mut trace = format!("{}{}", self.trace_header, cg.compile_trace);
            // SAFETY: `cg.graph` is finalized in `self.handles.context`,
            // `exec_in` and `exec_out` carry the registered IDs and live stack
            // dimension arrays, and buffers match their checked byte lengths.
            check(
                "graphExecute",
                unsafe {
                    (self.fns.execute)(
                        cg.graph,
                        &exec_in,
                        1,
                        &mut exec_out,
                        1,
                        null_mut(),
                        null_mut(),
                    )
                },
                &mut trace,
            )?;
            if let Some((index, &bits)) = output
                .iter()
                .enumerate()
                .find(|(_, bits)| (**bits & 0x7c00) == 0x7c00)
            {
                return Err(format!(
                    "{trace}; graphExecute produced nonfinite FP16 at index {index}: {bits:#06x}"
                ));
            }
            Ok(trace)
        })();
        let captured = take_session_errors();
        match outcome {
            Ok(trace) => Ok((output, trace)),
            Err(error) => Err(attach_session_errors(error, &captured)),
        }
    }

    fn close(mut self) -> Result<String, String> {
        clear_session_errors();
        self.compiled.clear();
        self.fused.clear();
        drop(self.power.take());
        let mut close_trace = String::new();
        let result = self.handles.close(&mut close_trace);
        let captured = take_session_errors();
        drop(self);
        match result {
            Ok(()) => Ok(close_trace),
            Err(error) => Err(attach_session_errors(error, &captured)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn probe_backend_create(
        _logger: Raw,
        _config: *const Raw,
        backend: *mut Raw,
    ) -> u64 {
        // SAFETY: backend is the writable output slot of the call.
        unsafe { *backend = 7 as Raw };
        0
    }

    #[test]
    fn the_provider_layout_matches_qnn_interface_t() {
        // QnnInterface_t is backendId, providerName, apiVersion, then the
        // QNN_INTERFACE_VER_TYPE table: the stable header is 40 bytes and
        // the function table begins immediately after it.
        assert_eq!(std::mem::offset_of!(ProviderHeader, backend_id), 0);
        assert_eq!(std::mem::offset_of!(ProviderHeader, name), 8);
        assert_eq!(std::mem::offset_of!(ProviderHeader, versions), 16);
        assert_eq!(std::mem::size_of::<ProviderHeader>(), 40);
        assert_eq!(std::mem::offset_of!(Provider, functions), 40);
        assert_eq!(
            std::mem::size_of::<Provider>(),
            40 + std::mem::size_of::<Functions>()
        );
        // The interface table this layer reads is 44 pointer slots.
        assert_eq!(
            std::mem::size_of::<Functions>(),
            44 * std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn the_api_version_block_is_core_then_backend_major_minor_patch() {
        // Qnn_ApiVersion_t holds coreApiVersion then backendApiVersion,
        // each {major, minor, patch} as u32, so the block is 24 bytes and
        // sits at offset 16 immediately after the provider name pointer.
        // The negotiation reads the core major from versions[0] and the
        // backend major from versions[3].
        assert_eq!(std::mem::size_of::<[u32; 6]>(), 24);
        assert_eq!(std::mem::offset_of!(ProviderHeader, versions), 16);
        let header = ProviderHeader {
            backend_id: 6,
            name: null(),
            versions: [2, 40, 0, 2, 51, 0],
        };
        assert_eq!(header.versions[0], 2);
        assert_eq!(header.versions[3], 2);
    }

    #[test]
    fn the_selected_entry_is_resolved_through_the_list_pointer() {
        // Regression: reading the Provider from the list slot address
        // instead of the entry the slot points at made every vtable call
        // jump into adjacent list memory (0xC00000AA / 0xC0000005 on
        // Windows ARM64).
        let mut provider: Provider = unsafe { std::mem::zeroed() };
        provider.backend_id = 6;
        provider.versions = [2, 40, 0, 2, 51, 0];
        provider.functions.backend_create = Some(probe_backend_create);
        let list = [(&provider as *const Provider).cast::<ProviderHeader>()];
        let p = unsafe { provider_entry(list.as_ptr(), 0) };
        assert!(std::ptr::eq(p, &provider));
        assert_eq!(p.backend_id, 6);
        assert_eq!(p.versions, [2, 40, 0, 2, 51, 0]);
        assert!(p.functions.backend_create.is_some());
    }

    #[test]
    fn the_log_trio_occupies_vtable_slots_25_through_27() {
        // QnnLog_Callback_t is a plain C callback: pointer sized and
        // pointer aligned. The interface table carries the log trio at
        // slots 25, 26 and 27.
        assert_eq!(
            std::mem::size_of::<LogCallback>(),
            std::mem::size_of::<*mut c_void>()
        );
        assert_eq!(
            std::mem::align_of::<LogCallback>(),
            std::mem::align_of::<*mut c_void>()
        );
        assert_eq!(std::mem::offset_of!(Functions, log_create), 25 * 8);
        assert_eq!(std::mem::offset_of!(Functions, log_set_level), 26 * 8);
        assert_eq!(std::mem::offset_of!(Functions, log_free), 27 * 8);
    }

    #[test]
    fn qnn_log_level_defaults_to_error_unless_verbose_is_requested() {
        assert_eq!(super::super::QNN_LOG_LEVEL_ERROR, 1);
        assert_eq!(super::super::QNN_LOG_LEVEL_VERBOSE, 4);
        assert_eq!(
            super::super::qnn_log_level_for(None),
            super::super::QNN_LOG_LEVEL_ERROR
        );
        for non_verbose in ["", "   ", "error", "warn", "info", "debug", "1", "true"] {
            assert_eq!(
                super::super::qnn_log_level_for(Some(non_verbose)),
                super::super::QNN_LOG_LEVEL_ERROR,
                "unexpected level for {non_verbose:?}"
            );
        }
        for verbose in ["verbose", "VERBOSE", " verbose "] {
            assert_eq!(
                super::super::qnn_log_level_for(Some(verbose)),
                super::super::QNN_LOG_LEVEL_VERBOSE,
                "expected verbose level for {verbose:?}"
            );
        }
    }

    #[test]
    fn format_log_line_suppresses_levels_above_ceiling() {
        // Under default ERROR ceiling, only ERROR (1) emits; WARN/INFO/VERBOSE/DEBUG drop.
        assert_eq!(
            unsafe {
                format_log_line(
                    c"fatal".as_ptr(),
                    super::super::QNN_LOG_LEVEL_ERROR,
                    42,
                    null_mut(),
                    super::super::QNN_LOG_LEVEL_ERROR,
                )
            },
            Some("[qnn level=1 ts=42] fatal".to_owned())
        );
        for level in [2u32, 3, 4, 5] {
            assert_eq!(
                unsafe {
                    format_log_line(
                        c"noisy".as_ptr(),
                        level,
                        42,
                        null_mut(),
                        super::super::QNN_LOG_LEVEL_ERROR,
                    )
                },
                None,
                "level {level} should be suppressed at ERROR ceiling"
            );
        }
        // Under VERBOSE ceiling, ERROR..=VERBOSE emit and DEBUG drops.
        for level in [1u32, 2, 3, 4] {
            assert_eq!(
                unsafe {
                    format_log_line(
                        c"trace".as_ptr(),
                        level,
                        99,
                        null_mut(),
                        super::super::QNN_LOG_LEVEL_VERBOSE,
                    )
                },
                Some(format!("[qnn level={level} ts=99] trace"))
            );
        }
        assert_eq!(
            unsafe {
                format_log_line(
                    c"debug".as_ptr(),
                    5,
                    99,
                    null_mut(),
                    super::super::QNN_LOG_LEVEL_VERBOSE,
                )
            },
            None
        );
        assert_eq!(
            unsafe {
                format_log_line(
                    null(),
                    super::super::QNN_LOG_LEVEL_ERROR,
                    7,
                    null_mut(),
                    super::super::QNN_LOG_LEVEL_ERROR,
                )
            },
            Some("[qnn level=1 ts=7] (null)".to_owned())
        );
    }

    #[test]
    fn unexpanded_printf_format_tokens_never_leak_raw_specifiers() {
        assert!(has_printf_specifier(
            "queueMapping: Unable to import dspqueue on skel for priority %d err = %d res %d"
        ));
        assert!(has_printf_specifier(
            "Graph %s failed in execution with err %d"
        ));
        assert!(has_printf_specifier("[ERROR] context %p size %zu status %#x"));
        assert!(!has_printf_specifier("plain message 100%% ok"));
        assert!(!has_printf_specifier("unexpected GraphHtpSettings option 66"));

        let sanitized = unsafe {
            format_log_line(
                c" <E> queueMapping: Unable to import dspqueue on skel for priority %d err = %d res %d\n"
                    .as_ptr(),
                super::super::QNN_LOG_LEVEL_ERROR,
                0,
                null_mut(),
                super::super::QNN_LOG_LEVEL_ERROR,
            )
            .unwrap()
        };
        assert!(!sanitized.contains("%d"), "leaked %d: {sanitized}");
        assert!(!sanitized.contains("%s"), "leaked %s: {sanitized}");
        assert!(!sanitized.ends_with('\n'), "trailing newline: {sanitized:?}");
        assert!(
            sanitized.contains("Unable to import dspqueue on skel"),
            "lost contention text: {sanitized}"
        );

        let graph_sanitized = unsafe {
            format_log_line(
                c"Graph %s failed in execution with err %d".as_ptr(),
                super::super::QNN_LOG_LEVEL_ERROR,
                12,
                null_mut(),
                super::super::QNN_LOG_LEVEL_ERROR,
            )
            .unwrap()
        };
        assert!(!graph_sanitized.contains("%s"), "{graph_sanitized}");
        assert!(!graph_sanitized.contains("%d"), "{graph_sanitized}");
        assert!(
            super::super::npu_lock::is_npu_contention_error(&graph_sanitized),
            "sanitized line must still classify as NPU contention: {graph_sanitized}"
        );

        assert_eq!(
            sanitize_unexpanded_format("done 100%%"),
            "done 100%"
        );
    }

    #[test]
    fn session_error_capture_attaches_to_failed_diagnostics() {
        clear_session_errors();
        record_session_error("[qnn level=1 ts=0] Graph tile failed in execution with err 6031");
        let captured = take_session_errors();
        assert_eq!(captured.len(), 1);
        assert!(take_session_errors().is_empty());
        let attached = attach_session_errors("graphExecute failed with 0x178f".into(), &captured);
        assert!(attached.contains("qnn_log=["), "{attached}");
        assert!(
            attached.contains("Graph tile failed in execution with err 6031"),
            "{attached}"
        );
        assert!(super::super::npu_lock::is_npu_contention_error(&attached));
    }

    #[test]
    fn log_create_is_called_with_callback_level_and_logger_out() {
        // QnnLog_create(callback, maxLogLevel, &logger): the callback is
        // passed by value, the level defaults to QNN_LOG_LEVEL_ERROR unless
        // DISC_LIBRARY_QNN_LOG=verbose is set, and the logger comes back
        // through a caller-owned pointer.
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        struct EnvRestore(Option<std::ffi::OsString>);
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                if let Some(prev) = self.0.take() {
                    std::env::set_var(super::super::QNN_LOG_ENV, prev);
                } else {
                    std::env::remove_var(super::super::QNN_LOG_ENV);
                }
            }
        }
        unsafe extern "C" fn probe_create(
            callback: LogCallback,
            level: u32,
            logger: *mut Raw,
        ) -> u64 {
            // SAFETY: the runtime contract supplies the format string; here
            // the test supplies a literal.
            unsafe { callback(c"qnn".as_ptr(), level, 1, null_mut()) };
            // SAFETY: logger is the writable output slot of the call.
            unsafe { *logger = 9 as Raw };
            CALLS.store(level, std::sync::atomic::Ordering::Relaxed);
            0
        }
        let _guard = ENV_LOCK.lock().unwrap();
        let _restore = EnvRestore(std::env::var_os(super::super::QNN_LOG_ENV));

        std::env::remove_var(super::super::QNN_LOG_ENV);
        let create: LogCreate = probe_create;
        let mut logger: Raw = null_mut();
        // SAFETY: the callback, level and output slot satisfy the
        // QnnLog_create contract this test pins.
        assert_eq!(unsafe { create_logger(create, &mut logger) }, 0);
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            super::super::QNN_LOG_LEVEL_ERROR
        );
        assert_eq!(logger, 9 as Raw);

        std::env::set_var(super::super::QNN_LOG_ENV, "info");
        logger = null_mut();
        assert_eq!(unsafe { create_logger(create, &mut logger) }, 0);
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            super::super::QNN_LOG_LEVEL_ERROR
        );

        std::env::set_var(super::super::QNN_LOG_ENV, "verbose");
        logger = null_mut();
        assert_eq!(unsafe { create_logger(create, &mut logger) }, 0);
        assert_eq!(
            CALLS.load(std::sync::atomic::Ordering::Relaxed),
            super::super::QNN_LOG_LEVEL_VERBOSE
        );
        assert_eq!(logger, 9 as Raw);
    }

    #[test]
    fn the_graph_config_wrappers_match_the_sdk_configs() {
        // QnnGraph_Config_t is {option, union}: 16 bytes with the custom
        // config pointer at offset 8. QnnHtpGraph_CustomConfig_t is
        // {option, union}: 56 bytes with the union at offset 8.
        assert_eq!(std::mem::size_of::<GraphConfig>(), 16);
        assert_eq!(std::mem::offset_of!(GraphConfig, custom), 8);
        assert_eq!(std::mem::size_of::<NpuConfig>(), 56);
        assert_eq!(std::mem::offset_of!(NpuConfig, value), 8);
    }

    #[test]
    fn session_graph_names_and_cache_lookup_distinguish_shapes_scales_and_filters() {
        assert!(MAX_SESSION_GRAPHS >= 8);
        let n0 = graph_name_cstr(0);
        let n1 = graph_name_cstr(1);
        assert_ne!(n0, n1);
        assert_eq!(n0.to_str().unwrap(), "tile_0");
        assert_eq!(n1.to_str().unwrap(), "tile_1");

        let entries: Vec<([u32; 4], [u32; 4], u32, Vec<u16>)> = vec![
            ([1, 7, 7, 1], [3, 3, 1, 1], 1, vec![0x3c00; 9]),
            ([1, 9, 9, 1], [5, 5, 1, 4], 2, vec![0x3800; 100]),
            ([1, 9, 9, 1], [5, 5, 1, 4], 2, vec![0x3400; 100]),
        ];
        fn key_of(
            e: &([u32; 4], [u32; 4], u32, Vec<u16>),
        ) -> ([u32; 4], [u32; 4], u32, &[u16]) {
            (e.0, e.1, e.2, e.3.as_slice())
        }

        assert_eq!(
            find_cached_graph_index(
                &entries,
                key_of,
                [1, 9, 9, 1],
                [5, 5, 1, 4],
                2,
                &vec![0x3800; 100]
            ),
            Some(1)
        );
        assert_eq!(
            find_cached_graph_index(
                &entries,
                key_of,
                [1, 9, 9, 1],
                [5, 5, 1, 4],
                2,
                &vec![0x3400; 100]
            ),
            Some(2),
            "different static filter weights must never alias to an earlier compiled graph"
        );
        assert_eq!(
            find_cached_graph_index(
                &entries,
                key_of,
                [1, 11, 9, 1],
                [5, 5, 1, 4],
                2,
                &vec![0x3800; 100]
            ),
            None
        );
    }

    #[test]
    fn session_scope_depth_tracks_nested_entry_and_unwind_cleanup() {
        assert_eq!(session_scope_depth(), 0);
        enter_session_scope();
        assert_eq!(session_scope_depth(), 1);
        enter_session_scope();
        assert_eq!(session_scope_depth(), 2);
        assert_eq!(exit_session_scope_checked().unwrap(), None);
        assert_eq!(session_scope_depth(), 1);
        exit_session_scope_abort();
        assert_eq!(session_scope_depth(), 0);
    }
}
