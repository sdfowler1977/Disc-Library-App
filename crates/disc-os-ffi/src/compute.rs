//! Operating-system compute discovery and tile execution.

/// QNN SDK `QnnLog_Level_t` error-only log level.
pub const QNN_LOG_LEVEL_ERROR: u32 = 1;
/// QNN SDK `QnnLog_Level_t` verbose log level.
pub const QNN_LOG_LEVEL_VERBOSE: u32 = 4;
pub const RESAMPLE_THREADS: u32 = 256;
/// Environment variable that opts into verbose QNN diagnostics on stderr.
pub const QNN_LOG_ENV: &str = "DISC_LIBRARY_QNN_LOG";

/// Resolve the QNN callback log level from an optional `DISC_LIBRARY_QNN_LOG`
/// value.
///
/// Defaults to `QNN_LOG_LEVEL_ERROR` so callers piping stderr (including
/// Windows anonymous pipes with a 4 KB buffer) do not deadlock on verbose QNN
/// runtime output. Only an explicit `verbose` opt-in enables
/// `QNN_LOG_LEVEL_VERBOSE`.
pub fn qnn_log_level_for(value: Option<&str>) -> u32 {
    match value {
        Some(v) if v.trim().eq_ignore_ascii_case("verbose") => QNN_LOG_LEVEL_VERBOSE,
        _ => QNN_LOG_LEVEL_ERROR,
    }
}

/// Active QNN callback log level derived from `DISC_LIBRARY_QNN_LOG`.
pub fn qnn_log_level() -> u32 {
    let value = std::env::var(QNN_LOG_ENV).ok();
    qnn_log_level_for(value.as_deref())
}

/// Whether native C/OS stdout must be silenced during QNN calls for an
/// optional `DISC_LIBRARY_QNN_LOG` value.
///
/// Defaults to `true` so `QnnHtpPrepare` graph-preparation stage summaries
/// written directly to C `stdout` cannot corrupt JSON output on stdout. Only
/// an explicit `DISC_LIBRARY_QNN_LOG=verbose` opt-in leaves stdout unsilenced.
pub fn qnn_stdout_silence_for(value: Option<&str>) -> bool {
    qnn_log_level_for(value) != QNN_LOG_LEVEL_VERBOSE
}

thread_local! {
    /// A worker sets this only for the lifetime of its dedicated job thread.
    /// Local interactive work keeps automatic device placement.
    pub static JOB_DEVICE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// The resource mode selected for this operation, independent of device identity.
    pub static JOB_MEMORY_MODE: std::cell::Cell<ComputeMemoryMode> = const { std::cell::Cell::new(ComputeMemoryMode::Standard) };
    #[cfg(windows)]
    static NPU_DETAIL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    #[cfg(windows)]
    static SCOPED_NPU_DEVICE: std::cell::RefCell<Option<(Option<String>, DeviceInfo)>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeMemoryMode {
    Standard,
    Performance,
    Yolo,
}

/// Pin a single operation to the device that was admitted. Nested scopes and
/// unwinding restore the previous pin so unrelated work cannot inherit it.
pub fn with_job_device<T>(id: &str, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            JOB_DEVICE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let previous = JOB_DEVICE.with(|slot| slot.borrow_mut().replace(id.to_owned()));
    let _restore = Restore(previous);
    run()
}

pub fn with_job_memory_mode<T>(mode: ComputeMemoryMode, run: impl FnOnce() -> T) -> T {
    struct Restore(ComputeMemoryMode);
    impl Drop for Restore {
        fn drop(&mut self) {
            JOB_MEMORY_MODE.with(|slot| slot.set(self.0));
        }
    }
    let previous = JOB_MEMORY_MODE.with(|slot| slot.replace(mode));
    let _restore = Restore(previous);
    run()
}

pub type GraphReservation = Box<dyn Send + Sync>;
pub type GraphReservationCallback = fn(&str, u64, u64, u64) -> Result<GraphReservation, String>;
static GRAPH_RESERVATION: std::sync::OnceLock<GraphReservationCallback> =
    std::sync::OnceLock::new();
static GRAPH_POLICY_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SHARED_MEMORY_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn shared_memory_mode() -> ComputeMemoryMode {
    match SHARED_MEMORY_MODE.load(std::sync::atomic::Ordering::Acquire) {
        1 => ComputeMemoryMode::Performance,
        2 => ComputeMemoryMode::Yolo,
        _ => ComputeMemoryMode::Standard,
    }
}

pub fn set_shared_memory_mode(mode: ComputeMemoryMode) {
    let encoded = match mode {
        ComputeMemoryMode::Standard => 0,
        ComputeMemoryMode::Performance => 1,
        ComputeMemoryMode::Yolo => 2,
    };
    SHARED_MEMORY_MODE.store(encoded, std::sync::atomic::Ordering::Release);
}

pub fn is_yolo_compute_mode() -> bool {
    shared_memory_mode() == ComputeMemoryMode::Yolo
        || JOB_MEMORY_MODE.with(|slot| slot.get() == ComputeMemoryMode::Yolo)
}

pub fn graph_policy_epoch() -> u64 {
    GRAPH_POLICY_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}
pub fn set_graph_policy_epoch(epoch: u64) {
    let previous = GRAPH_POLICY_EPOCH.fetch_max(epoch, std::sync::atomic::Ordering::AcqRel);
    if epoch > previous {
        #[cfg(windows)]
        execution::retire_stale_graphs();
    }
}

// Removing a stale cache entry must leave any in-flight graph and its
// reservation alive until the final dispatch releases its reference.
#[cfg(any(windows, test))]
fn take_stale_cache<T: Default>(cached: u64, current: u64, entries: &mut T) -> Option<T> {
    (cached < current).then(|| std::mem::take(entries))
}

pub fn register_graph_reservation(callback: GraphReservationCallback) -> Result<(), &'static str> {
    GRAPH_RESERVATION
        .set(callback)
        .map_err(|_| "graph reservation already registered")
}

/// The guard must live as long as the associated buffers or cached graph.
/// A missing policy integration is reported explicitly to the caller, which
/// must still enforce its physical allocation checks.
pub fn reserve_graph_memory(
    id: &str,
    measured_total: u64,
    local_charge: u64,
    host_charge: u64,
) -> Result<Option<GraphReservation>, String> {
    GRAPH_RESERVATION
        .get()
        .map(|callback| callback(id, measured_total, local_charge, host_charge))
        .transpose()
}

#[derive(Debug, Clone)]
pub struct Report {
    pub adapters: Vec<String>,
    pub devices: Vec<DeviceInfo>,
    pub npu: Result<String, String>,
    pub gpu: Result<String, String>,
    pub direct_ml: Result<String, String>,
}

/// One convolution layer of a full model graph executed on the NPU.
/// Weights are laid out `[out_c][in_c][3][3]`; `prelu` carries one slope per
/// output channel when the layer is followed by a parametric ReLU.
#[derive(Debug, Clone, Copy)]
pub struct ModelLayer<'a> {
    pub weights: &'a [f32],
    pub bias: &'a [f32],
    pub prelu: Option<&'a [f32]>,
    pub in_channels: usize,
    pub out_channels: usize,
}

pub use interpolation::ResampleKernel;

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub dedicated_bytes: Option<u64>,
    pub shared_bytes: Option<u64>,
    /// Available (free) device-local memory in bytes when measured; `None`
    /// when free memory has not been measured.
    pub available_bytes: Option<u64>,
    /// Whether the device shares a coherent/unified memory pool with the CPU.
    pub unified: bool,
    /// Measured neural vector length in bytes; zero when unmeasured.
    pub vector_bytes: u32,
    /// The measured maximum local workgroup extents. A zero extent records
    /// that axis as unmeasured.
    pub workgroup: (u32, u32, u32),
}

/// Hardware acceleration capability summary for unified Disc/File and Live
/// Capture VSR engine selection (Standard Mode automation & Pro Mode hints).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HardwareProfile {
    pub has_npu: bool,
    pub npu_name: String,
    pub gpu_count: usize,
    pub primary_gpu_name: String,
    pub max_gpu_dedicated_bytes: u64,
    pub total_gpu_dedicated_bytes: u64,
    pub max_gpu_shared_bytes: u64,
}

impl HardwareProfile {
    /// Effective usable VRAM capacity (dedicated VRAM on discrete GPUs, or
    /// unified GPU memory on high-bandwidth UMA devices).
    pub fn effective_gpu_memory_bytes(&self) -> u64 {
        let lower = self.primary_gpu_name.to_ascii_lowercase();
        let is_high_uma_cuda = lower.contains("gb10")
            || lower.contains("spark")
            || lower.contains("grace")
            || lower.contains("blackwell");
        if self.max_gpu_dedicated_bytes > 0 {
            self.max_gpu_dedicated_bytes
        } else if is_high_uma_cuda {
            self.max_gpu_shared_bytes
        } else {
            0
        }
    }

    /// True on 16+ GiB workstation GPUs capable of One-Step Streaming
    /// Diffusion VSR and full-width Deformable/Mamba 4K VSR.
    pub fn has_high_vram_gpu(&self) -> bool {
        self.gpu_count > 0 && self.effective_gpu_memory_bytes() >= (16u64 << 30)
    }

    /// True on discrete desktop/mobile GPUs (>= 6 GiB VRAM) capable of
    /// full-frame Deformable/Mamba Fidelity VSR.
    pub fn has_discrete_gpu(&self) -> bool {
        self.gpu_count > 0 && self.effective_gpu_memory_bytes() >= (6u64 << 30)
    }

    /// Human-readable one-line summary for Settings UI and CLI diagnostics.
    pub fn summary(&self) -> String {
        if self.has_high_vram_gpu() {
            let gb = self.effective_gpu_memory_bytes() / (1u64 << 30);
            if self.gpu_count >= 2 {
                format!(
                    "{}x {} ({} GiB each · multi-GPU)",
                    self.gpu_count, self.primary_gpu_name, gb
                )
            } else {
                format!("{} ({} GiB VRAM)", self.primary_gpu_name, gb)
            }
        } else if self.has_npu {
            if self.npu_name.is_empty() {
                "NPU".into()
            } else {
                self.npu_name.clone()
            }
        } else if self.gpu_count > 0 {
            let gb = self.effective_gpu_memory_bytes() / (1u64 << 30);
            if gb > 0 {
                format!("{} ({} GiB)", self.primary_gpu_name, gb)
            } else {
                self.primary_gpu_name.clone()
            }
        } else {
            "CPU only".into()
        }
    }
}

/// Derive a [`HardwareProfile`] from an already-completed probe [`Report`].
pub fn hardware_profile_from(report: &Report) -> HardwareProfile {
    let mut prof = HardwareProfile::default();
    prof.has_npu = report.npu.is_ok();
    for d in &report.devices {
        if d.backend == "npu" && prof.npu_name.is_empty() {
            prof.npu_name = d.name.clone();
        } else if d.backend == "gpu" && report.gpu.is_ok() {
            prof.gpu_count += 1;
            let ded = d.dedicated_bytes.unwrap_or(0);
            let shr = d.shared_bytes.unwrap_or(0);
            prof.total_gpu_dedicated_bytes = prof.total_gpu_dedicated_bytes.saturating_add(ded);
            if ded > prof.max_gpu_dedicated_bytes || prof.primary_gpu_name.is_empty() {
                prof.max_gpu_dedicated_bytes = prof.max_gpu_dedicated_bytes.max(ded);
                prof.max_gpu_shared_bytes = prof.max_gpu_shared_bytes.max(shr);
                prof.primary_gpu_name = d.name.clone();
            }
        }
    }
    prof
}

/// Non-blocking cached hardware profile (never blocks GUI threads on NPU lock).
pub fn cached_hardware_profile() -> HardwareProfile {
    cached_probe()
        .map(|r| hardware_profile_from(&r))
        .unwrap_or_default()
}

#[cfg(windows)]
pub(crate) mod adapters;
#[cfg(target_os = "linux")]
pub(crate) mod driver;
#[cfg(windows)]
mod execution;
#[cfg(windows)]
mod graph;
pub(crate) mod half;
pub(crate) mod interpolation;
#[cfg(any(windows, test))]
pub(crate) mod npu_graph;
mod npu_lock;
#[cfg(any(windows, test))]
mod npu_package;
#[cfg(windows)]
mod npu_power;
#[cfg(any(windows, test))]
mod npu_provider;
#[cfg(any(windows, test))]
mod npu_tiles;
mod stdout_silence;

pub use npu_lock::{
    finish_process_exit_if_npu_detached, has_detached_npu_driver, is_npu_contention_error,
    is_npu_shutdown_error, NpuBoundedSession, NpuCancelToken, NpuSessionLock, NPU_MUTEX_NAME,
    NPU_SHUTDOWN_GRACE_MS, NPU_WAIT_TIMEOUT_MS,
};
pub use stdout_silence::StdoutSilence;

#[cfg(windows)]
pub(super) struct Device {
    /// Owned DXCore adapter interface, selected from the live adapter factory.
    pub(super) adapter: *mut core::ffi::c_void,
    pub(super) npu: bool,
    pub(super) feature_level: u32,
    pub(super) name: String,
    /// Exact adapter identity used for admission and execution.
    pub(super) id: String,
    pub(super) dedicated_bytes: Option<u64>,
    pub(super) unified: bool,
}

#[cfg(windows)]
impl Drop for Device {
    fn drop(&mut self) {
        if self.adapter.is_null() {
            return;
        }
        // SAFETY: `adapter` is an owned COM interface returned by DXCore. Every
        // COM interface has IUnknown::Release at vtable slot two, and this
        // object is dropped exactly once.
        unsafe {
            let table = *(self.adapter as *mut *mut *mut core::ffi::c_void);
            let release: unsafe extern "system" fn(*mut core::ffi::c_void) -> u32 =
                core::mem::transmute(*table.add(2));
            release(self.adapter);
        }
    }
}

/// Thread-bound RAII scope that batches consecutive NPU tile dispatches
/// on the calling thread into one minimal cross-process NPU session (lazily
/// opened on the first NPU execution and deterministically torn down when the
/// outermost scope closes or unwinds).
///
/// If no NPU tile executes inside the scope (e.g., CPU or GPU routing), the
/// cross-process NPU mutex is never acquired.
pub struct NpuSessionScope {
    closed: bool,
    _not_send: std::marker::PhantomData<*mut ()>,
}

/// Enter a bounded NPU session batch scope on the calling thread.
pub fn npu_session_scope() -> NpuSessionScope {
    #[cfg(any(windows, test))]
    {
        if npu_graph::session_scope_depth() == 0 {
            #[cfg(windows)]
            SCOPED_NPU_DEVICE.set(None);
        }
        npu_graph::enter_session_scope();
    }
    NpuSessionScope {
        closed: false,
        _not_send: std::marker::PhantomData,
    }
}

impl NpuSessionScope {
    /// Tear down any active NPU session opened inside this scope and release
    /// `Local\DiscLibraryNpuMutex` immediately, returning any teardown
    /// trace emitted by the outermost session close.
    pub fn close(mut self) -> Result<Option<String>, String> {
        self.closed = true;
        #[cfg(any(windows, test))]
        {
            let trace = npu_graph::exit_session_scope_checked();
            if npu_graph::session_scope_depth() == 0 {
                #[cfg(windows)]
                SCOPED_NPU_DEVICE.set(None);
            }
            trace
        }
        #[cfg(not(any(windows, test)))]
        {
            Ok(None)
        }
    }
}

impl Drop for NpuSessionScope {
    fn drop(&mut self) {
        if !self.closed {
            self.closed = true;
            #[cfg(any(windows, test))]
            {
                npu_graph::exit_session_scope_abort();
                if npu_graph::session_scope_depth() == 0 {
                    #[cfg(windows)]
                    SCOPED_NPU_DEVICE.set(None);
                }
            }
        }
    }
}

#[cfg(windows)]
fn select_npu_for_dispatch() -> Result<DeviceInfo, String> {
    if npu_graph::session_scope_depth() > 0 {
        let job = JOB_DEVICE.with_borrow(|c| c.clone());
        if let Some(device) = SCOPED_NPU_DEVICE.with_borrow(|slot| {
            slot.as_ref()
                .filter(|(cached_job, _)| *cached_job == job)
                .map(|(_, dev)| dev.clone())
        }) {
            return Ok(device);
        }
        let selected = adapters::select_npu()?;
        SCOPED_NPU_DEVICE.set(Some((job, selected.clone())));
        Ok(selected)
    } else {
        adapters::select_npu()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProbeFingerprint {
    #[cfg(windows)]
    adapters: Vec<(String, String, String)>,
    #[cfg(windows)]
    provider: npu_package::ProviderFingerprint,
    #[cfg(target_os = "linux")]
    cuda_visible: Option<std::ffi::OsString>,
    #[cfg(target_os = "linux")]
    drm_cards: Vec<(String, Option<std::path::PathBuf>)>,
}

fn current_probe_fingerprint() -> ProbeFingerprint {
    #[cfg(windows)]
    {
        ProbeFingerprint {
            adapters: adapters::hardware_fingerprint(),
            provider: npu_package::current_fingerprint(),
        }
    }
    #[cfg(target_os = "linux")]
    {
        let mut drm_cards = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("card") && !name.contains('-') {
                    let driver = std::fs::read_link(entry.path().join("device/driver")).ok();
                    drm_cards.push((name, driver));
                }
            }
            drm_cards.sort_by(|a, b| a.0.cmp(&b.0));
        }
        ProbeFingerprint {
            cuda_visible: std::env::var_os("CUDA_VISIBLE_DEVICES"),
            drm_cards,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        ProbeFingerprint {}
    }
}

fn report_has_npu_contention(report: &Report) -> bool {
    report
        .npu
        .as_ref()
        .err()
        .is_some_and(|err| is_npu_contention_error(err))
}

fn report_has_npu_shutdown(report: &Report) -> bool {
    report
        .npu
        .as_ref()
        .err()
        .is_some_and(|err| is_npu_shutdown_error(err))
}

fn probe_entry_is_reusable<F: PartialEq>(cached_fp: &F, current_fp: &F, report: &Report) -> bool {
    cached_fp == current_fp && !report_has_npu_contention(report) && !report_has_npu_shutdown(report)
}

static PROBE_CACHE: std::sync::Mutex<Option<(ProbeFingerprint, Report)>> =
    std::sync::Mutex::new(None);
static PROBE_PUBLISHED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
static PROBE_REFRESH_ERROR: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
static PROBE_REFRESHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Debug, Clone)]
pub struct ProbeSnapshot {
    pub report: Option<Report>,
    pub age: Option<std::time::Duration>,
    pub source: &'static str,
    pub refresh_error: Option<String>,
    pub refreshing: bool,
}

/// A passive published view. It never enumerates adapters or starts a driver.
pub fn probe_snapshot() -> ProbeSnapshot {
    ProbeSnapshot {
        report: cached_probe(),
        age: PROBE_PUBLISHED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map(|at| at.elapsed()),
        source: "compute probe",
        refresh_error: PROBE_REFRESH_ERROR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
        refreshing: PROBE_REFRESHING.load(std::sync::atomic::Ordering::Acquire),
    }
}

/// Schedule one bounded background refresh; redraw and click paths may call
/// this repeatedly without enumerating hardware on the calling thread.
pub fn request_probe_refresh() -> Result<bool, String> {
    use std::sync::atomic::Ordering;
    if crate::fs::shutdown_requested() || has_detached_npu_driver() {
        return Ok(false);
    }
    if PROBE_REFRESHING.swap(true, Ordering::AcqRel) {
        return Ok(false);
    }
    match std::thread::Builder::new()
        .name("compute-probe".into())
        .spawn(|| {
            let outcome = std::panic::catch_unwind(refresh_probe);
            let error = outcome.err().map(|_| "compute discovery failed".to_owned());
            *PROBE_REFRESH_ERROR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = error;
            PROBE_REFRESHING.store(false, Ordering::Release);
        }) {
        Ok(_) => Ok(true),
        Err(error) => {
            PROBE_REFRESHING.store(false, Ordering::Release);
            let message = error.to_string();
            *PROBE_REFRESH_ERROR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(message.clone());
            Err(message)
        }
    }
}

/// Return `true` when a non-contended report is already published. This is a
/// passive hint; only an explicit refresh checks the current hardware identity.
pub fn has_reusable_probe() -> bool {
    let guard = PROBE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .as_ref()
        .is_some_and(|(_, report)| !report_has_npu_contention(report))
}

/// Return the most recent in-process compute probe report without touching
/// hardware. The snapshot age lets callers decide whether to request refresh.
fn current_pressure(mut report: Report) -> Report {
    // Identity can be reused until topology changes. Pressure has its own
    // sampling clock, and expires even when no adapters have changed.
    let inventory = crate::accel::cached_accelerators().unwrap_or_default();
    for device in &mut report.devices {
        let pin = format!("{}:{}", device.backend, device.id);
        device.available_bytes = inventory
            .iter()
            .find(|item| item.dispatch_id_matches(&pin))
            .and_then(|item| {
                if cfg!(windows) {
                    None
                } else {
                    item.headroom_bytes
                }
            });
    }
    report
}

#[cfg(any(target_os = "linux", windows))]
fn invalidate_probe() {
    *PROBE_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *PROBE_PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    crate::accel::invalidate_pressure();
}

pub fn cached_probe() -> Option<Report> {
    let guard = PROBE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .as_ref()
        .map(|(_, report)| current_pressure(report.clone()))
}

/// Whether the operating-system environment masks hardware compute
/// accelerators from process visibility.
pub fn accelerators_masked() -> bool {
    #[cfg(target_os = "linux")]
    {
        driver::accelerators_masked()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Fast OS adapter identity check for whether an explicit `npu:<device_id>`
/// exists on the current host before opening any NPU session.
pub fn has_npu_adapter_id(device_id: &str) -> bool {
    #[cfg(windows)]
    {
        adapters::has_npu_id(device_id)
    }
    #[cfg(not(windows))]
    {
        let _ = device_id;
        false
    }
}

#[cfg(windows)]
fn verify_compute_adapter(npu: bool, device_id: &str) -> Result<(), String> {
    let prev = JOB_DEVICE.with_borrow(|c| c.clone());
    JOB_DEVICE.set(Some(format!(
        "{}:{}",
        if npu { "npu" } else { "gpu" },
        device_id
    )));
    let outcome = (|| {
        if npu && (crate::fs::shutdown_requested() || has_detached_npu_driver()) {
            return Err("NPU shutdown requested during adapter verification".into());
        }
        // Batch all three real NPU verification dispatches into one scoped
        // session (1 mutex acquisition, 2 compiled graphs with scale-2 reused,
        // 3 real NPU executions) and release the NPU mutex immediately on exit.
        let npu_scope = npu.then(npu_session_scope);
        let mut impulse = [0.0f32; 25];
        impulse[18] = 1.0;
        let one = dispatch(npu, &impulse, 5, 5, 1)
            .map_err(|error| format!("device execution probe failed: {error}"))?;
        if one.len() != 25
            || (one[12] - 0.015625).abs() > 0.01
            || (one[18] - 0.5625).abs() > 0.02
        {
            return Err("device returned incorrect denoise impulse response".into());
        }
        if npu && crate::fs::shutdown_requested() {
            return Err("NPU shutdown requested during adapter verification".into());
        }
        let constant = [0.5f32; 25];
        let values = dispatch(npu, &constant, 5, 5, 2)
            .map_err(|error| format!("device bicubic probe failed: {error}"))?;
        if values.len() != 100 || !values.iter().all(|v| (*v - 0.5).abs() <= 0.02) {
            return Err("device bicubic constant-field probe failed".into());
        }
        if npu && crate::fs::shutdown_requested() {
            return Err("NPU shutdown requested during adapter verification".into());
        }
        let mut impulse2 = [0.0f32; 25];
        impulse2[12] = 1.0;
        let output = dispatch(npu, &impulse2, 5, 5, 2)
            .map_err(|error| format!("device bicubic impulse failed: {error}"))?;
        if output.len() != 100
            || ![44, 45, 54, 55]
                .iter()
                .all(|&i| (output[i] - 0.75201416).abs() < 0.003)
            || (output[43] - 0.19647217).abs() >= 0.003
        {
            return Err("device bicubic impulse phases failed".into());
        }
        if let Some(scope) = npu_scope {
            if let Some(close_trace) = scope
                .close()
                .map_err(|error| format!("device teardown failed: {error}"))?
            {
                NPU_DETAIL.with_borrow_mut(|detail| {
                    if let Some(existing) = detail.as_mut() {
                        existing.push_str(&close_trace);
                    }
                });
            }
        }
        Ok(())
    })();
    JOB_DEVICE.set(prev);
    outcome
}

/// Probe and verify GPU compute availability without opening a NPU session
/// when only GPU routing or non-NPU device validation is requested.
pub fn probe_gpu_only() -> Report {
    let current_fp = current_probe_fingerprint();
    {
        let guard = PROBE_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_fp, report)) = guard.as_ref() {
            if cached_fp == &current_fp {
                return current_pressure(report.clone());
            }
        }
    }
    #[cfg(windows)]
    {
        let mut report = adapters::probe_gpu();
        let mut verified = Vec::with_capacity(report.devices.len());
        let mut gpu_err = Vec::new();
        for device in report.devices {
            if device.backend != "gpu" {
                continue;
            }
            match verify_compute_adapter(false, &device.id) {
                Ok(()) => verified.push(device),
                Err(error) => gpu_err.push(format!("{}: {error}", device.name)),
            }
        }
        report.gpu = verified
            .iter()
            .find(|d| d.backend == "gpu")
            .map(|d| d.name.clone())
            .ok_or_else(|| {
                if gpu_err.is_empty() {
                    report.gpu.err().unwrap_or_else(|| "GPU unavailable".into())
                } else {
                    gpu_err.join("; ")
                }
            });
        report.adapters = verified.iter().map(|d| d.name.clone()).collect();
        report.devices = verified;
        crate::accel::refresh_accelerators();
        if report.gpu.is_ok() {
            report.direct_ml = Ok("graph execution verified by impulse readback".into());
        }
        report
    }
    #[cfg(not(windows))]
    {
        probe()
    }
}

pub fn probe() -> Report {
    let fp_before = current_probe_fingerprint();
    {
        let guard = PROBE_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_fp, report)) = guard.as_ref() {
            if probe_entry_is_reusable(cached_fp, &fp_before, report) {
                return current_pressure(report.clone());
            }
        }
    }
    let fresh = probe_uncached();
    let fp_after = current_probe_fingerprint();
    let mut guard = PROBE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some((fp_after, fresh.clone()));
    *PROBE_PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    fresh
}

fn refresh_probe() -> Report {
    let fresh = probe_uncached();
    let fingerprint = current_probe_fingerprint();
    *PROBE_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((fingerprint, fresh.clone()));
    *PROBE_PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    fresh
}

fn probe_uncached() -> Report {
    #[cfg(windows)]
    {
        let mut report = adapters::probe();
        let mut verified = Vec::with_capacity(report.devices.len());
        let mut npu_verified: Option<String> = None;
        let mut npu_err: Vec<String> = Vec::new();
        let mut gpu_err: Vec<String> = Vec::new();
        for device in report.devices {
            let npu = device.backend == "npu";
            match verify_compute_adapter(npu, &device.id) {
                Ok(()) => {
                    if npu {
                        let status = if let Some(detail) = NPU_DETAIL.with_borrow(|d| d.clone()) {
                            format!("{}: {detail}", device.name)
                        } else {
                            device.name.clone()
                        };
                        npu_verified = Some(status);
                    }
                    verified.push(device)
                }
                Err(error) => {
                    if npu {
                        let summary = format!("{}: {error}", device.name);
                        if is_npu_contention_error(&error) || is_npu_shutdown_error(&error) {
                            // Keep a discovered NPU in `devices` when only the
                            // bounded contention wait or process shutdown aborted
                            // verification so transient state is never reported
                            // as hardware absence.
                            verified.push(device);
                        }
                        npu_err.push(summary);
                    } else {
                        gpu_err.push(format!("{}: {error}", device.name));
                    }
                }
            }
        }
        report.npu = npu_verified.ok_or_else(|| {
            if npu_err.is_empty() {
                report.npu.err().unwrap_or_else(|| "NPU unavailable".into())
            } else {
                npu_err.join("; ")
            }
        });
        report.gpu = verified
            .iter()
            .find(|d| d.backend == "gpu")
            .map(|d| d.name.clone())
            .ok_or_else(|| {
                if gpu_err.is_empty() {
                    report.gpu.err().unwrap_or_else(|| "GPU unavailable".into())
                } else {
                    gpu_err.join("; ")
                }
            });
        report.adapters = verified.iter().map(|d| d.name.clone()).collect();
        report.devices = verified;
        crate::accel::refresh_accelerators();
        if report.gpu.is_ok() {
            report.direct_ml = Ok("graph execution verified by impulse readback".into());
        }
        report
    }
    #[cfg(target_os = "linux")]
    {
        let (devices, gpu) = driver::probe();
        crate::accel::publish_verification(&devices);
        Report {
            adapters: devices.iter().map(|device| device.name.clone()).collect(),
            devices,
            npu: Err("no supported Linux NPU execution path".into()),
            direct_ml: Err("GPU acceleration requires Windows".into()),
            gpu,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let unavailable = || Err("GPU acceleration requires Windows".to_string());
        Report {
            adapters: Vec::new(),
            devices: Vec::new(),
            npu: unavailable(),
            gpu: unavailable(),
            direct_ml: unavailable(),
        }
    }
}

/// The lightweight, context-free GPU metadata measurements the driver takes,
/// cached behind the host hardware fingerprint. Never creates CUDA contexts
/// or launches verification kernels during memory-budget or UI inventory
/// reads. Empty when the driver sees no device or GPUs are masked out.
#[cfg(target_os = "linux")]
pub(crate) fn gpu_measurements() -> Vec<DeviceInfo> {
    driver::measure_devices()
}

/// Submission geometry for a resampling tile. System graph providers own
/// the workgroups they choose internally. A driver launch takes its block
/// size from the binding that was admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelLaunch {
    Driver { threads: u32 },
    SystemGraphics,
    Neural,
}

/// Execute one planar single-channel 2× resampling tile using the exact
/// requested filter kernel. Input pixels must be normalized to `[0.0, 1.0]`.
/// Returns the output tile together with the truthful runtime backend/device
/// label that executed it.
pub fn dispatch_kernel(
    npu: bool,
    kernel: ResampleKernel,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<(Vec<f32>, String), String> {
    let launch = if npu {
        KernelLaunch::Neural
    } else if cfg!(windows) {
        KernelLaunch::SystemGraphics
    } else {
        KernelLaunch::Driver { threads: RESAMPLE_THREADS }
    };
    dispatch_bound_kernel(launch, kernel, pixels, width, height, scale)
}

pub fn dispatch_bound_kernel(
    launch: KernelLaunch,
    kernel: ResampleKernel,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<(Vec<f32>, String), String> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
        return Err("tile dimensions do not match pixel count".to_string());
    }
    if scale == 0 {
        return Err("compute scale must be positive".to_string());
    }
    if width.checked_mul(scale).is_none() || height.checked_mul(scale).is_none() {
        return Err("compute output dimensions overflow".to_string());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("compute input contains a non-finite pixel".to_string());
    }
    match launch {
        #[cfg(windows)]
        KernelLaunch::Neural => {
            if crate::fs::shutdown_requested() || has_detached_npu_driver() {
                return Err("NPU shutdown requested; aborted NPU kernel dispatch".into());
            }
            let device = select_npu_for_dispatch()?;
            let (values, detail) = npu_tiles::dispatch_kernel(kernel, pixels, width, height, scale)?;
            NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
            Ok((values, format!("Hexagon NPU ({})", device.name)))
        }
        #[cfg(windows)]
        KernelLaunch::SystemGraphics => {
            execution::dispatch_kernel(false, kernel, pixels, width, height, scale)
        }
        #[cfg(target_os = "linux")]
        KernelLaunch::Driver { threads } if (1..=i32::MAX as u32).contains(&threads) => {
            driver::dispatch_kernel(kernel, pixels, width, height, scale, threads)
        }
        _ => Err("kernel launch unavailable for this platform or block size".into()),
    }
}

/// Execute one planar single-channel tile. A returned result represents real
/// device output; callers may perform deterministic CPU fallback on error.
pub fn dispatch(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
        return Err("tile dimensions do not match pixel count".to_string());
    }
    if scale == 0 {
        return Err("compute scale must be positive".to_string());
    }
    if width.checked_mul(scale).is_none() || height.checked_mul(scale).is_none() {
        return Err("compute output dimensions overflow".to_string());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("compute input contains a non-finite pixel".to_string());
    }
    #[cfg(windows)]
    {
        if npu {
            if crate::fs::shutdown_requested() || has_detached_npu_driver() {
                return Err("NPU shutdown requested; aborted NPU dispatch".into());
            }
            let device = select_npu_for_dispatch()?;
            let (values, detail) = npu_tiles::dispatch(pixels, width, height, scale)?;
            NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
            Ok(values)
        } else {
            execution::dispatch(false, pixels, width, height, scale)
        }
    }
    #[cfg(target_os = "linux")]
    {
        if npu {
            Err("no supported Linux NPU execution path".into())
        } else {
            driver::dispatch(pixels, width, height, scale)
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = npu;
        Err("GPU acceleration requires Windows; use the deterministic CPU path".to_string())
    }
}

/// Execute signed CHW convolution with OIHW 3×3 filters, unit stride and
/// one-pixel zero padding. A device error leaves CPU fallback to the caller.
pub fn convolve(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    let plane = width
        .checked_mul(height)
        .ok_or("convolution dimensions overflow")?;
    let input = plane
        .checked_mul(input_channels)
        .ok_or("convolution input size overflow")?;
    let filter = output_channels
        .checked_mul(input_channels)
        .and_then(|n| n.checked_mul(9))
        .ok_or("convolution filter size overflow")?;
    if width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != input
        || weights.len() != filter
    {
        return Err("convolution dimensions do not match tensor lengths".into());
    }
    if pixels.iter().chain(weights).any(|v| !v.is_finite()) {
        return Err("convolution contains non-finite values".into());
    }
    #[cfg(windows)]
    {
        if npu {
            if crate::fs::shutdown_requested() || has_detached_npu_driver() {
                return Err("NPU shutdown requested; aborted NPU convolution".into());
            }
            let device = select_npu_for_dispatch()?;
            let (values, detail) = npu_tiles::convolve(
                pixels,
                width,
                height,
                input_channels,
                output_channels,
                weights,
            )?;
            NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
            Ok(values)
        } else {
            execution::convolve(
                npu,
                pixels,
                width,
                height,
                input_channels,
                output_channels,
                weights,
            )
        }
    }
    #[cfg(target_os = "linux")]
    {
        if npu {
            Err("no supported Linux NPU execution path".into())
        } else {
            driver::convolve(
                pixels,
                width,
                height,
                input_channels,
                output_channels,
                weights,
            )
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = npu;
        Err("GPU convolution requires Windows; use CPU fallback".into())
    }
}

/// Return the last NPU execution detail recorded on this thread, if any.
pub fn last_npu_detail() -> Option<String> {
    #[cfg(windows)]
    {
        NPU_DETAIL.with_borrow(|d| d.clone())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Return the precomputed 65,536-entry IEEE 754 binary16 -> f32 lookup table.
pub fn f16_to_f32_lut() -> &'static [f32; 65536] {
    half::from_f16_lut()
}

/// Execute an entire 3×3 convolution + bias + PReLU model as one NPU graph,
/// reusing caller-owned FP16 input/output buffers to avoid per-frame large
/// OS heap allocations across video frames.
pub fn convolve_model_nhwc_f16_into(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[ModelLayer],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
    input_buf: &mut Vec<u16>,
    output_buf: &mut Vec<u16>,
) -> Result<(), String> {
    if layers.is_empty()
        || width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != width * height * input_channels
    {
        return Err("model graph dimensions do not match input".into());
    }
    if layers[0].in_channels != input_channels
        || layers[layers.len() - 1].out_channels != output_channels
        || layers
            .windows(2)
            .any(|pair| pair[0].out_channels != pair[1].in_channels)
    {
        return Err("model graph layers do not form one channel chain".into());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("model graph input contains non-finite values".into());
    }
    #[cfg(windows)]
    {
        if crate::fs::shutdown_requested() || has_detached_npu_driver() {
            return Err("NPU shutdown requested; aborted NPU model dispatch".into());
        }
        let device = select_npu_for_dispatch()?;
        let detail = npu_tiles::convolve_model_nhwc_f16_into(
            pixels,
            width,
            height,
            layers,
            input_channels,
            output_channels,
            model_key,
            input_buf,
            output_buf,
        )?;
        NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (
            pixels,
            width,
            height,
            layers,
            input_channels,
            output_channels,
            model_key,
            input_buf,
            output_buf,
        );
        Err("no supported model graph NPU execution path".into())
    }
}

/// Execute an entire 3×3 convolution + bias + PReLU model as one NPU graph,
/// returning the raw NHWC binary16 output directly so callers can fuse
/// PixelShuffle/unpack in one parallel pass without an intermediate CHW buffer.
pub fn convolve_model_nhwc_f16(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[ModelLayer],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<Vec<u16>, String> {
    let mut input_buf = Vec::new();
    let mut output_buf = Vec::new();
    convolve_model_nhwc_f16_into(
        pixels,
        width,
        height,
        layers,
        input_channels,
        output_channels,
        model_key,
        &mut input_buf,
        &mut output_buf,
    )?;
    Ok(output_buf)
}

/// Execute an entire 3×3 convolution + bias + PReLU model as one NPU graph.
/// The input and output are signed planar CHW float slices; intermediate
/// activations stay in the device graph instead of crossing the CPU boundary
/// after every layer.
pub fn convolve_model(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[ModelLayer],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<Vec<f32>, String> {
    if layers.is_empty()
        || width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != width * height * input_channels
    {
        return Err("model graph dimensions do not match input".into());
    }
    if layers[0].in_channels != input_channels
        || layers[layers.len() - 1].out_channels != output_channels
        || layers.windows(2).any(|pair| pair[0].out_channels != pair[1].in_channels)
    {
        return Err("model graph layers do not form one channel chain".into());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("model graph input contains non-finite values".into());
    }
    #[cfg(windows)]
    {
        if crate::fs::shutdown_requested() || has_detached_npu_driver() {
            return Err("NPU shutdown requested; aborted NPU model dispatch".into());
        }
        let device = select_npu_for_dispatch()?;
        let (values, detail) = npu_tiles::convolve_model(
            pixels,
            width,
            height,
            layers,
            input_channels,
            output_channels,
            model_key,
        )?;
        NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
        Ok(values)
    }
    #[cfg(not(windows))]
    {
        let _ = (pixels, width, height, layers, input_channels, output_channels, model_key);
        Err("no supported model graph NPU execution path".into())
    }
}

/// Execute an entire 3×3 convolution + bias + PReLU neural SR model as one
/// fused GPU graph:
/// - Windows (x64 & ARM64): DirectML fused graph (discrete, integrated, Arm64)
/// - Linux (x86_64): Persistent VRAM-resident CUDA PTX graph
pub fn convolve_model_gpu(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[ModelLayer],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<Vec<f32>, String> {
    if layers.is_empty()
        || width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != width * height * input_channels
    {
        return Err("GPU model graph dimensions do not match input".into());
    }
    if layers[0].in_channels != input_channels
        || layers[layers.len() - 1].out_channels != output_channels
        || layers
            .windows(2)
            .any(|pair| pair[0].out_channels != pair[1].in_channels)
    {
        return Err("GPU model graph layers do not form one channel chain".into());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("GPU model graph input contains non-finite values".into());
    }
    #[cfg(windows)]
    {
        execution::convolve_model(pixels, width, height, layers, output_channels, model_key)
    }
    #[cfg(target_os = "linux")]
    {
        driver::convolve_model(pixels, width, height, layers, output_channels, model_key)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (
            pixels,
            width,
            height,
            layers,
            input_channels,
            output_channels,
            model_key,
        );
        Err("no supported GPU model graph execution path".into())
    }
}

/// Execute a dense matrix multiplication `C[m x n] = A[m x k] * B[k x n]` on a
/// verified GPU (Linux CUDA tiled shared-memory PTX kernel), used by pure-Rust
/// DiT / Mamba / Attention VSR blocks.
pub fn matmul_gpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>, String> {
    if m == 0 || k == 0 || n == 0 || a.len() != m * k || b.len() != k * n {
        return Err("GPU matmul dimensions do not match input buffers".into());
    }
    #[cfg(target_os = "linux")]
    {
        driver::matmul(a, b, m, k, n)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (a, b, m, k, n);
        Err("GPU matmul PTX kernel is Linux CUDA only; use CPU SIMD path".into())
    }
}

/// Execute 9-tap bilinear deformable alignment over CHW features `[c][h][w]`
/// using learned offsets `[18][h][w]` (`dy0, dx0, ..., dy8, dx8`) and modulation
/// masks `[9][h][w]` on a verified Linux CUDA GPU.
pub fn deformable_align_gpu(
    features: &[f32],
    offsets: &[f32],
    masks: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let plane = width.checked_mul(height).ok_or("deformable plane overflow")?;
    if plane == 0
        || channels == 0
        || features.len() != channels * plane
        || offsets.len() != 18 * plane
        || masks.len() != 9 * plane
    {
        return Err("GPU deformable alignment dimensions do not match".into());
    }
    #[cfg(target_os = "linux")]
    {
        driver::deformable_align(features, offsets, masks, channels, height, width)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (features, offsets, masks, channels, height, width);
        Err("GPU deformable alignment PTX kernel is Linux CUDA only; use CPU SIMD path".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_launch_does_not_open_an_unrelated_backend() {
        for threads in [0, u32::MAX] {
            let error = dispatch_bound_kernel(
                KernelLaunch::Driver { threads },
                ResampleKernel::Nearest,
                &[0.5],
                1,
                1,
                2,
            )
            .unwrap_err();
            assert!(error.contains("launch unavailable"));
        }
    }

    #[test]
    fn stale_cache_releases_idle_entries_but_retains_active_guards() {
        use std::sync::Arc;
        let active = Arc::new(());
        let idle = Arc::new(());
        let weak = Arc::downgrade(&idle);
        let mut entries = vec![active.clone(), idle];
        assert!(take_stale_cache(9, 9, &mut entries).is_none());
        assert!(take_stale_cache(9, 8, &mut entries).is_none());
        drop(take_stale_cache(9, 10, &mut entries));
        assert!(entries.is_empty());
        assert!(weak.upgrade().is_none());
        assert_eq!(Arc::strong_count(&active), 1);
    }

    #[test]
    fn operation_device_and_mode_scopes_restore_after_unwind() {
        JOB_DEVICE.with(|slot| assert!(slot.borrow().is_none()));
        let result = std::panic::catch_unwind(|| {
            with_job_device("gpu:first", || {
                with_job_memory_mode(ComputeMemoryMode::Yolo, || {
                    with_job_device("gpu:second", || {
                        JOB_DEVICE
                            .with(|slot| assert_eq!(slot.borrow().as_deref(), Some("gpu:second")));
                        JOB_MEMORY_MODE
                            .with(|slot| assert_eq!(slot.get(), ComputeMemoryMode::Yolo));
                        panic!("scope exit");
                    });
                });
            })
        });
        assert!(result.is_err());
        JOB_DEVICE.with(|slot| assert!(slot.borrow().is_none()));
        JOB_MEMORY_MODE.with(|slot| assert_eq!(slot.get(), ComputeMemoryMode::Standard));
    }

    #[test]
    fn passive_probe_snapshot_does_not_publish_hardware() {
        let snapshot = probe_snapshot();
        assert_eq!(snapshot.report.is_some(), cached_probe().is_some());
        assert_eq!(snapshot.source, "compute probe");
    }

    fn sample_report(npu: Result<&str, &str>) -> Report {
        Report {
            adapters: vec!["Neural Processing Unit".into()],
            devices: vec![DeviceInfo {
                id: "0000000000012c88".into(),
                name: "Neural Processing Unit".into(),
                backend: "npu".into(),
                dedicated_bytes: None,
                shared_bytes: Some(16 << 30),
                available_bytes: None,
                unified: true,
                vector_bytes: 128,
                workgroup: (0, 0, 0),
            }],
            npu: npu.map(str::to_owned).map_err(str::to_owned),
            gpu: Err("GPU unavailable".into()),
            direct_ml: Err("GPU unavailable".into()),
        }
    }

    #[test]
    fn probe_cache_reuses_verified_report_until_fingerprint_changes_or_contention_occurs() {
        let verified = sample_report(Ok("Neural Processing Unit: backend_id=6"));
        assert!(probe_entry_is_reusable(&10u32, &10u32, &verified));
        assert!(
            !probe_entry_is_reusable(&10u32, &11u32, &verified),
            "device/driver fingerprint change must invalidate cached probe"
        );

        let absent = sample_report(Err("NPU unavailable"));
        assert!(
            probe_entry_is_reusable(&10u32, &10u32, &absent),
            "non-contention absence is reusable while device/driver fingerprint is unchanged"
        );

        let contended = sample_report(Err(
            "Neural Processing Unit: NPU contention after 7 attempts: graphExecute=0x178f",
        ));
        assert!(
            !probe_entry_is_reusable(&10u32, &10u32, &contended),
            "contended probe must never stick as permanently unavailable"
        );

        let shutdown = sample_report(Err(
            "Neural Processing Unit: NPU shutdown: in-flight NPU call exceeded 2000 ms shutdown grace",
        ));
        assert!(
            !probe_entry_is_reusable(&10u32, &10u32, &shutdown),
            "shutdown-aborted probe must never stick as permanently unavailable"
        );
    }

    #[test]
    fn npu_session_scope_handles_nested_close_and_panic_unwind() {
        assert_eq!(npu_graph::session_scope_depth(), 0);
        {
            let outer = npu_session_scope();
            assert_eq!(npu_graph::session_scope_depth(), 1);
            {
                let inner = npu_session_scope();
                assert_eq!(npu_graph::session_scope_depth(), 2);
                assert_eq!(inner.close().unwrap(), None);
                assert_eq!(npu_graph::session_scope_depth(), 1);
            }
            assert_eq!(outer.close().unwrap(), None);
            assert_eq!(npu_graph::session_scope_depth(), 0);
        }

        let unwound = std::panic::catch_unwind(|| {
            let _scope = npu_session_scope();
            assert_eq!(npu_graph::session_scope_depth(), 1);
            panic!("simulated tile panic");
        });
        assert!(unwound.is_err());
        assert_eq!(npu_graph::session_scope_depth(), 0);
    }

    #[test]
    fn hardware_profile_classifies_npu_rtx_and_dgx_spark_accurately() {
        let npu_prof = hardware_profile_from(&sample_report(Ok("NPU")));
        assert!(npu_prof.has_npu);
        assert!(!npu_prof.has_high_vram_gpu());
        assert!(!npu_prof.has_discrete_gpu());

        let rtx3090 = Report {
            adapters: vec!["NVIDIA GeForce RTX 3090".into()],
            devices: vec![
                DeviceInfo {
                    id: "0000:01:00.0".into(),
                    name: "NVIDIA GeForce RTX 3090".into(),
                    backend: "gpu".into(),
                    dedicated_bytes: Some(24u64 << 30),
                    shared_bytes: None,
                    available_bytes: Some(20u64 << 30),
                    unified: false,
                    vector_bytes: 0,
                    workgroup: (1024, 1024, 64),
                },
                DeviceInfo {
                    id: "0000:02:00.0".into(),
                    name: "NVIDIA GeForce RTX 3090".into(),
                    backend: "gpu".into(),
                    dedicated_bytes: Some(24u64 << 30),
                    shared_bytes: None,
                    available_bytes: Some(20u64 << 30),
                    unified: false,
                    vector_bytes: 0,
                    workgroup: (1024, 1024, 64),
                },
            ],
            npu: Err("none".into()),
            gpu: Ok("ok".into()),
            direct_ml: Ok("ok".into()),
        };
        let rtx_prof = hardware_profile_from(&rtx3090);
        assert!(rtx_prof.has_high_vram_gpu());
        assert!(rtx_prof.has_discrete_gpu());
        assert_eq!(rtx_prof.gpu_count, 2);
        assert!(rtx_prof.summary().contains("2x"));

        let spark = Report {
            adapters: vec!["NVIDIA GB10 DGX Spark".into()],
            devices: vec![DeviceInfo {
                id: "0000:00:00.0".into(),
                name: "NVIDIA GB10 DGX Spark".into(),
                backend: "gpu".into(),
                dedicated_bytes: None,
                shared_bytes: Some(128u64 << 30),
                available_bytes: None,
                unified: true,
                vector_bytes: 0,
                workgroup: (1024, 1024, 64),
            }],
            npu: Err("none".into()),
            gpu: Ok("ok".into()),
            direct_ml: Err("linux".into()),
        };
        let spark_prof = hardware_profile_from(&spark);
        assert!(spark_prof.has_high_vram_gpu());
    }
}
