//! Direct HTP graph execution for padded NHWC half precision tiles.
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};
use std::sync::Mutex;

type Raw = *mut c_void;
#[cfg(windows)]
type GetProviders = unsafe extern "C" fn(*mut *const *const ProviderHeader, *mut u32) -> u64;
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
    property: usize,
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
struct HtpConfig {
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
    assert!(std::mem::size_of::<HtpConfig>() == 56);
    assert!(std::mem::offset_of!(HtpConfig, value) == 8);
};

/// Bounded capture of formatted QNN error-level messages emitted during the
/// active HTP session. Because `HtpSessionLock` serializes HTP sessions, each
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
        Err(format!("{trace}; {name} failed with {code:#x} (HTP contention)"))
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
fn tensor(
    name: &'static [u8],
    kind: u32,
    ty: u32,
    dims: &mut [u32],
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
            name: name.as_ptr().cast(),
            kind,
            format: 0,
            data_type: ty,
            quant,
            rank: dims.len() as u32,
            dims: dims.as_mut_ptr(),
            mem_type: 0,
            data,
            bytes,
        },
        tail: [0; 24],
    }
}
#[cfg(windows)]
fn op(
    name: &'static [u8],
    kind: &'static [u8],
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
    // Resolve QNN provider package and CDSP transport paths outside
    // `HtpSessionLock` whenever no active scoped session is open yet so
    // registry/SetupAPI enumeration never extends the cross-process mutex hold.
    let need_prepare = session_scope_depth() == 0
        || ACTIVE_SESSION.with_borrow(|slot| slot.is_none());
    let mut prepared = if need_prepare {
        Some(super::npu_package::prepare()?)
    } else {
        None
    };
    super::npu_lock::retry_on_contention(
        super::npu_lock::HTP_MAX_RETRIES,
        std::process::id(),
        |ms| std::thread::sleep(std::time::Duration::from_millis(ms)),
        || execute_attempt(input, filters, &plan, &mut prepared),
    )
}

const MAX_SESSION_GRAPHS: usize = 16;

thread_local! {
    static SESSION_SCOPE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    #[cfg(windows)]
    static ACTIVE_SESSION: std::cell::RefCell<Option<HtpSession>> =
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

/// Active Hexagon HTP session holding cross-process mutex ownership and QNN
/// device/context handles for one bounded batch (probe or tiled frame).
///
/// Field declaration order enforces Rust's top-to-bottom drop sequence across
/// normal closes, errors, and panics:
/// `power` -> `handles` -> `_library` -> `_stdout_silence` -> `_htp_lock`.
#[cfg(windows)]
struct HtpSession {
    compiled: Vec<CompiledGraph>,
    next_graph_id: usize,
    fns: ProviderFns,
    trace_header: String,
    power: Option<super::npu_power::Power>,
    handles: Handles,
    _library: super::npu_package::Library,
    _stdout_silence: super::StdoutSilence,
    _htp_lock: super::npu_lock::HtpSessionLock,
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
            let session = HtpSession::open(prepared.as_ref().unwrap())?;
            ACTIVE_SESSION.with_borrow_mut(|slot| *slot = Some(session));
        }
        let result = ACTIVE_SESSION.with_borrow_mut(|slot| {
            slot.as_mut()
                .expect("active HTP session initialized")
                .execute_plan(input, filters, plan)
        });
        if let Err(err) = &result {
            if super::npu_lock::is_htp_contention_error(err) {
                // Release `StdoutSilence` and `HtpSessionLock` in strict reverse
                // order before `retry_on_contention` sleeps its backoff delay.
                let _ = ACTIVE_SESSION.with_borrow_mut(Option::take);
            }
        }
        result
    } else {
        if prepared.is_none() {
            *prepared = Some(super::npu_package::prepare()?);
        }
        let mut session = HtpSession::open(prepared.as_ref().unwrap())?;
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
impl HtpSession {
    fn open(prepared: &super::npu_package::PreparedProvider) -> Result<Self, String> {
        // Lock order invariant: acquire the cross-process HTP mutex FIRST, then
        // silence native C/OS stdout SECOND. Drop runs in strict reverse order
        // (power -> handles -> library -> stdout silence -> cross-process mutex)
        // across normal returns, errors, and panics.
        let htp_lock = super::npu_lock::HtpSessionLock::acquire()?;
        let stdout_silence = super::StdoutSilence::enter();
        clear_session_errors();
        let opened = Self::init_locked(&htp_lock, prepared);
        let captured_errors = take_session_errors();
        match opened {
            Ok((fns, trace_header, power, handles, library)) => Ok(Self {
                compiled: Vec::new(),
                next_graph_id: 0,
                fns,
                trace_header,
                power: Some(power),
                handles,
                _library: library,
                _stdout_silence: stdout_silence,
                _htp_lock: htp_lock,
            }),
            Err(error) => Err(attach_session_errors(error, &captured_errors)),
        }
    }

    fn init_locked(
        htp_lock: &super::npu_lock::HtpSessionLock,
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
        let library = super::npu_package::load_prepared(prepared)?;
        let mut trace = format!("package={}; load=ok", library.path);
        if htp_lock.was_abandoned() {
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
            .ok_or_else(|| format!("{trace}; no HTP provider with core API major 2"))?;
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
        let mut fp16 = HtpConfig {
            option: 2,
            value: [0; 6],
        };
        fp16.value[0] = 1;
        let configs = [GraphConfig {
            option: 0,
            custom: (&mut fp16 as *mut HtpConfig).cast(),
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
        if self.compiled.len() >= MAX_SESSION_GRAPHS {
            self.reset_context()?;
        }
        match self.compile_graph(filters, plan) {
            Ok(idx) => Ok(idx),
            Err(err)
                if !self.compiled.is_empty()
                    && !super::npu_lock::is_htp_contention_error(&err) =>
            {
                self.reset_context()?;
                self.compile_graph(filters, plan)
            }
            Err(err) => Err(err),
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
            super::super::npu_lock::is_htp_contention_error(&graph_sanitized),
            "sanitized line must still classify as HTP contention: {graph_sanitized}"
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
        assert!(super::super::npu_lock::is_htp_contention_error(&attached));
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
        assert_eq!(std::mem::size_of::<HtpConfig>(), 56);
        assert_eq!(std::mem::offset_of!(HtpConfig, value), 8);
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
