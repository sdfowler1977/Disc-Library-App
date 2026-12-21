//! Direct HTP graph execution for padded NHWC half precision tiles.
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};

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

/// Formats one QNN log message when its severity is within `max_level`.
///
/// # Safety
/// `fmt` must be either null or a valid pointer to a NUL-terminated C string.
unsafe fn format_log_line(
    fmt: *const c_char,
    level: u32,
    timestamp: u64,
    max_level: u32,
) -> Option<String> {
    if level > max_level {
        return None;
    }
    // SAFETY: a null format has no string to read; a non-null one is the
    // NUL-terminated string the runtime supplies.
    let text = if fmt.is_null() {
        String::from("(null)")
    } else {
        unsafe { std::ffi::CStr::from_ptr(fmt) }
            .to_string_lossy()
            .into_owned()
    };
    Some(format!("[qnn level={level} ts={timestamp}] {text}"))
}

/// Renders one QNN log message to stderr, keeping the CLI's stdout as pure
/// JSON. The QNN runtime may call this from several threads; every message is
/// written as one line under the stderr lock, so lines never interleave.
///
/// Messages above the active `DISC_LIBRARY_QNN_LOG` ceiling (default
/// `QNN_LOG_LEVEL_ERROR`, or `QNN_LOG_LEVEL_VERBOSE` when
/// `DISC_LIBRARY_QNN_LOG=verbose`) are dropped before writing so piped stderr
/// callers never deadlock on verbose runtime trace spam.
///
/// The line carries the message's own format string. The C `vsnprintf` that
/// would expand the message arguments is an inline wrapper on the MSVC
/// universal CRT and is not exported to the linker, so this logger names no
/// C symbol at all and writes the text the runtime supplies.
///
/// # Safety
/// The runtime supplies the format string: a null pointer is reported as a
/// null marker instead of being read, and a non-null pointer is the
/// NUL-terminated string the runtime's contract supplies. The va_list that
/// belongs to the format is passed but not consumed here.
unsafe extern "C" fn log_to_stderr(
    fmt: *const c_char,
    level: u32,
    timestamp: u64,
    _args: *mut c_void,
) {
    // SDK log levels: ERROR=1, WARN=2, INFO=3, VERBOSE=4, DEBUG=5.
    // SAFETY: forwarded from the QNN log callback contract.
    if let Some(line) = unsafe { format_log_line(fmt, level, timestamp, super::qnn_log_level()) } {
        let _ = writeln!(std::io::stderr(), "{line}");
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
    let input_bytes = bytes(input.len())?;
    let filter_bytes = bytes(filters.len())?;
    let conv_bytes = bytes(count(&conv_shape)?)?;
    let output_bytes = bytes(output_len)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_len)
        .map_err(|e| format!("output allocation failed: {e}"))?;
    // A signaling NaN bit pattern marks output elements the provider did not write.
    output.resize(output_len, 0x7d01u16);
    // Qualcomm's QnnHtpPrepare writes graph-preparation stage summaries
    // directly to C stdout (bypassing QnnLog_create). Declare this RAII guard
    // before loading the provider library or creating QNN handles so every FFI
    // entrypoint — DLL load, provider query, backend/device/context/graph
    // creation, finalization, execution, and reverse-order handle/library Drop
    // teardown on every return or unwind path — runs with stdout silenced
    // unless DISC_LIBRARY_QNN_LOG=verbose is set.
    let _stdout_silence = super::StdoutSilence::enter();
    let library = super::npu_package::load()?;
    let mut trace = format!("package={}; load=ok", library.path);
    // SAFETY: `load` resolved QnnInterface_getProviders from the live DLL.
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
    // Every provider the DLL returned is inspected; the selection is a
    // version negotiation, not a position, so a library that lists a
    // lower HTP provider first still resolves to the highest compatible
    // one.
    let mut candidates = Vec::new();
    for i in 0..len {
        // SAFETY: a successful provider query supplies an array of `len`
        // pointers valid until the library is unloaded.
        let ptr = unsafe { *list.add(i as usize) };
        if ptr.is_null() {
            continue;
        }
        // Read only the stable provider header before selecting the core ABI.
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
    // The log pair is optional: an older or newer ABI may leave logCreate
    // null, and the backend then runs on its default logger, which is the
    // behaviour this layer had before it owned a stderr logger.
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
        // The stderr logger is created first and handed to the backend and
        // device so QNN diagnostics land on stderr instead of JSON stdout.
        // The level defaults to QNN_LOG_LEVEL_ERROR so piped stderr callers
        // never deadlock on verbose runtime trace output; set
        // DISC_LIBRARY_QNN_LOG=verbose to opt into verbose diagnostics.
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
    // The power guard is deliberately scoped to this execution. It is dropped
    // before freeing the device on both success and error paths.
    let power =
        unsafe { super::npu_power::burst(get_infra) }.map_err(|e| format!("{trace}; {e}"))?;
    trace.push_str("; deviceGetInfrastructure=0x0; createPowerConfigId=0x0; setPowerConfig=0x0");
    check(
        "contextCreate",
        unsafe { context_create(h.backend, h.device, null(), &mut h.context) },
        &mut trace,
    )?;
    if h.context.is_null() {
        return Err(format!("{trace}; contextCreate returned null handle"));
    }
    let mut fp16 = HtpConfig {
        option: 2,
        value: [0; 6],
    };
    // SDK: QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION = 2, QNN_PRECISION_FLOAT16
    // = 1 at the same union offset. The VTCM size option is deliberately
    // not set: a hardcoded megabyte cap would constrain or fail on a newer
    // HTP architecture, so the runtime reserves the full hardware VTCM
    // itself.
    fp16.value[0] = 1;
    // This configuration object and all tensor dimensions/data remain live
    // through graph creation, finalization, and synchronous execution.
    let configs = [GraphConfig {
        option: 0,
        custom: (&mut fp16 as *mut HtpConfig).cast(),
    }];
    let config_ptrs = [&configs[0] as *const GraphConfig, null()];
    let mut graph = null_mut();
    // SAFETY: context is live, fp16 outlives the call and config_ptrs is a
    // NUL-terminated array of config pointers; graph is the output slot.
    let created = unsafe {
        graph_create(
            h.context,
            c"tile".as_ptr(),
            config_ptrs.as_ptr(),
            &mut graph,
        )
    };
    trace.push_str(&format!("; graphCreate={created:#x}"));
    if created != 0 {
        // A backend may reject the custom graph configuration option on a
        // different HTP ABI; retry with no custom configs and let the
        // runtime choose its defaults.
        trace.push_str("; graphCreate custom config rejected; retrying with runtime defaults");
        // SAFETY: context is live and graph is the output slot; a NULL
        // config list asks the runtime for its defaults.
        check(
            "graphCreate",
            unsafe { graph_create(h.context, c"tile".as_ptr(), null(), &mut graph) },
            &mut trace,
        )?;
    }
    if graph.is_null() {
        return Err(format!("{trace}; graphCreate returned null handle"));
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
    // QnnTensor_createGraphTensor requires null data for APP_WRITE,
    // APP_READ, and NATIVE descriptors. Only the STATIC filter and parameter
    // tensors carry data at registration. Their buffers remain live here.
    for (name, t) in [("input", &mut x), ("filter", &mut w), ("conv", &mut y)] {
        check(
            &format!("tensorCreateGraphTensor({name})"),
            unsafe { create_tensor(graph, t) },
            &mut trace,
        )?;
    }
    if scale == 2 {
        check(
            "tensorCreateGraphTensor(output)",
            unsafe { create_tensor(graph, &mut z) },
            &mut trace,
        )?;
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
            &mut trace,
        )?;
    }
    let mut conv_inputs = [x, w];
    let mut conv_outputs = [y];
    // QNN consumes the node parameter arrays synchronously; the static
    // parameter buffers remain live until graph finalization returns.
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
        &mut trace,
    )?;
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
            &mut trace,
        )?;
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
            &mut trace,
        )?;
    }
    check(
        "graphFinalize",
        unsafe { finalize(graph, null_mut(), null_mut()) },
        &mut trace,
    )?;
    x.descriptor.data = input.as_ptr() as Raw;
    x.descriptor.bytes = input_bytes;
    if scale == 1 {
        y.descriptor.data = output.as_mut_ptr().cast();
        y.descriptor.bytes = output_bytes;
    } else {
        z.descriptor.data = output.as_mut_ptr().cast();
        z.descriptor.bytes = output_bytes;
    }
    // SAFETY: the graph is finalized, input and output descriptors carry the
    // registered IDs, and the two buffers match their checked byte lengths.
    check(
        "graphExecute",
        unsafe {
            execute(
                graph,
                &x,
                1,
                if scale == 1 { &mut y } else { &mut z },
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
    drop(power);
    h.close(&mut trace)?;
    drop(h);
    drop(library);
    Ok((output, trace))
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
                    super::super::QNN_LOG_LEVEL_ERROR,
                )
            },
            Some("[qnn level=1 ts=7] (null)".to_owned())
        );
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
}
