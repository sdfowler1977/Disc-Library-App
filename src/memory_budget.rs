//! R16 memory budgets: Standard, Performance, and YOLO resource modes with
//! on-demand module loading.
//!
//! Standard mode is the default. It keeps the program's resident system
//! memory and device-local accelerator memory within half of each resource's
//! measured usable capacity; a 32 GB system therefore carries a 16 GB
//! resident system-memory ceiling, and larger systems scale to the same half.
//! Performance mode is selected explicitly and raises the budgets toward the
//! measured usable maximum while the reservation that keeps operating-system,
//! driver, device and safety needs intact stays in place. YOLO mode is
//! selected explicitly to lift all software memory, thread, queue,
//! replay-ring, and I/O budget caps so conversion and processing max out all
//! available CPU cores, GPU/NPU/media accelerators, RAM, and I/O bandwidth
//! without artificial throttling or budget-ceiling refusals while preserving
//! clean cancellation and truthful allocation-failure recovery.
//!
//! The resident system-memory ceiling is the user's to set. A configured
//! ceiling is the budget, exactly: no other bound is layered on top of it.
//! An automatic ceiling follows the host's measured memory, and a host that
//! cannot report its memory carries no ceiling at all rather than an invented
//! one. A ceiling the user leaves unbounded likewise imposes no limit.
//!
//! Unified or coherent physical memory is counted once, as a single pool,
//! rather than independently as CPU and GPU memory. Modules and engines load
//! and unload on demand in both modes: loading a module that does not fit
//! evicts the least recently used modules until it fits, and a module larger
//! than the whole budget fails with a truthful recovery report instead of
//! disturbing what is already resident. Enforcement never blocks and never
//! panics under pressure; allocation-failure recovery is eviction plus an
//! honest report, and cancellation stays possible because every check is
//! synchronous work against measured state.
//!
//! Pure policy and accounting: no rendering, no unsafe.

use std::cell::Cell;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

static BUDGET_CONFIG_EPOCH: AtomicU64 = AtomicU64::new(0);
static SHARED_RESOURCE_MODE: AtomicU8 = AtomicU8::new(0);
/// Runtime-configured `compute.parallel_encodes` override (`0` = automatic
/// mode-proportional concurrency; `> 0` = explicitly requested worker count).
static SHARED_PARALLEL_ENCODES: AtomicUsize = AtomicUsize::new(0);
/// Runtime-configured `compute.io_chunk_bytes` override (`0` = automatic
/// mode-derived chunk size; `> 0` = explicitly requested chunk size in bytes).
static SHARED_IO_CHUNK_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Optional per-request `BudgetConfig` override scoped strictly to the
    /// current thread. Never mutates process-wide shared state or affects
    /// concurrent requests on other threads.
    static LOCAL_BUDGET_CONFIG: Cell<Option<BudgetConfig>> = const { Cell::new(None) };
}

/// RAII guard that binds a per-request [`BudgetConfig`] override to the
/// current thread and restores any previous thread-local override on drop.
///
/// Unlike [`apply_shared_config`], this leaves process-wide shared config,
/// compute memory mode, policy epoch, and residency ledger policy untouched so
/// overlapping requests on other threads stay completely isolated.
pub struct LocalBudgetGuard {
    previous: Option<BudgetConfig>,
}

impl Drop for LocalBudgetGuard {
    fn drop(&mut self) {
        LOCAL_BUDGET_CONFIG.with(|cell| cell.set(self.previous));
    }
}

/// Bind `config` as the active budget configuration for the current thread
/// until the returned [`LocalBudgetGuard`] is dropped.
pub fn enter_local_config(config: BudgetConfig) -> LocalBudgetGuard {
    let previous = LOCAL_BUDGET_CONFIG.with(|cell| cell.replace(Some(config)));
    LocalBudgetGuard { previous }
}

/// Return any per-request budget configuration override active on the current
/// thread.
pub fn local_config() -> Option<BudgetConfig> {
    LOCAL_BUDGET_CONFIG.with(|cell| cell.get())
}

/// Return the effective budget configuration for the current thread: any
/// thread-local per-request override takes precedence over [`shared_config`].
pub fn effective_config() -> BudgetConfig {
    local_config().unwrap_or_else(shared_config)
}

fn encode_resource_mode(mode: ResourceMode) -> u8 {
    match mode {
        ResourceMode::Standard => 0,
        ResourceMode::Performance => 1,
        ResourceMode::Yolo => 2,
    }
}

fn decode_resource_mode(raw: u8) -> ResourceMode {
    match raw {
        1 => ResourceMode::Performance,
        2 => ResourceMode::Yolo,
        _ => ResourceMode::Standard,
    }
}

/// Active resource mode for the current thread: returns any thread-local
/// per-request override first, otherwise reads the process-wide mode lock-free
/// for hot compute dispatch paths such as the multicore CPU pool.
pub fn shared_mode() -> ResourceMode {
    if let Some(local) = local_config() {
        return local.mode;
    }
    decode_resource_mode(SHARED_RESOURCE_MODE.load(Ordering::Acquire))
}

/// Changes whenever the active memory configuration is replaced. Long-lived
/// caches must reacquire admission after observing a different epoch.
pub fn budget_config_epoch() -> u64 {
    BUDGET_CONFIG_EPOCH.load(Ordering::Acquire)
}

/// The ceiling value that means the program imposes no limit. It stands in
/// for a budget that was never bounded: nothing was measured and nothing
/// was configured.
pub const UNBOUNDED_CEILING: u64 = u64::MAX;
/// The default reservation kept for operating-system, driver, device and
/// safety needs in Standard and Performance modes.
pub const DEFAULT_RESERVE_BYTES: u64 = 2 << 30;
/// The default delivery I/O chunk size in YOLO mode (16 MiB), lifting the
/// 1 MiB Standard chunk cap for high-bandwidth transfers.
pub const YOLO_DELIVERY_CHUNK_BYTES: usize = 16 << 20;

/// Measured logical CPU core count available to this process.
pub fn host_cpu_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// The three R16 resource modes. These are resource-budget modes, independent
/// of the Native and AI-assisted capability modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceMode {
    /// The default: residency stays within half of each measured capacity.
    #[default]
    Standard,
    /// Selected explicitly: budgets rise toward the measured usable maximum.
    Performance,
    /// Selected explicitly: lifts all software memory, thread, queue,
    /// replay-ring, and I/O budget caps while preserving clean cancellation
    /// and truthful allocation-failure recovery.
    Yolo,
}

impl ResourceMode {
    /// Parse a configured mode name. Comparison ignores case and surrounding
    /// whitespace; an unknown name yields `None` so the caller keeps the
    /// current mode.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            "yolo" => Some(ResourceMode::Yolo),
            _ => None,
        }
    }

    /// Parse a canonical lowercase resource mode key (`"standard"`,
    /// `"performance"`, or `"yolo"`), rejecting case variants and surrounding
    /// whitespace to match `SettingsRegistry` and JSON-RPC validation.
    pub fn parse_strict(name: &str) -> Option<Self> {
        match name {
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            "yolo" => Some(ResourceMode::Yolo),
            _ => None,
        }
    }

    /// The user-facing label.
    pub fn label(self) -> &'static str {
        match self {
            ResourceMode::Standard => "Standard",
            ResourceMode::Performance => "Performance",
            ResourceMode::Yolo => "YOLO",
        }
    }

    /// The canonical persisted setting key value.
    pub fn key(self) -> &'static str {
        match self {
            ResourceMode::Standard => "standard",
            ResourceMode::Performance => "performance",
            ResourceMode::Yolo => "yolo",
        }
    }

    /// True when YOLO mode is active and software budget caps are lifted.
    pub fn is_yolo(self) -> bool {
        matches!(self, ResourceMode::Yolo)
    }

    /// Relative permissiveness rank: Standard < Performance < YOLO.
    pub fn rank(self) -> u8 {
        match self {
            ResourceMode::Standard => 0,
            ResourceMode::Performance => 1,
            ResourceMode::Yolo => 2,
        }
    }
}

/// Effective runtime sizing derived from the active [`BudgetPolicy`].
///
/// In Standard and Performance modes software budgets govern concurrency,
/// queue admission, replay ring size, and I/O chunking. In YOLO mode all
/// software caps are lifted so conversion and processing max out available
/// CPU cores, accelerators, RAM, and I/O bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeLimits {
    /// Active resource mode.
    pub mode: ResourceMode,
    /// Measured usable CPU cores on this host.
    pub cpu_cores: usize,
    /// Default parallel encode slot count when no explicit override is set.
    pub parallel_encodes: usize,
    /// Whether batch/dispatch queues apply a finite software memory ceiling.
    pub queue_memory_capped: bool,
    /// Effective rolling capture replay ring budget in bytes.
    pub replay_ring_bytes: u64,
    /// Default network/storage delivery chunk size in bytes.
    pub io_chunk_bytes: usize,
    /// Whether network delivery syncs after each chunk instead of once at the end.
    pub io_sync_each_chunk: bool,
    /// Whether accelerator dispatch budgets are uncapped.
    pub accelerators_uncapped: bool,
    /// Whether all software budget caps are lifted (YOLO mode).
    pub software_caps_lifted: bool,
}

/// Where the resident system-memory ceiling in force comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingSource {
    /// The ceiling follows the host's measured memory.
    Auto,
    /// The ceiling is the number the user configured.
    Configured,
}

/// The resident system-memory ceiling in force.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ceiling {
    /// The ceiling follows the host's measured memory and the active mode's
    /// share of it.
    #[default]
    Auto,
    /// The ceiling is exactly this many bytes. No other bound is layered on
    /// top of it.
    Bytes(u64),
    /// No limit the program imposes.
    Uncapped,
}

impl Ceiling {
    /// Where this ceiling comes from.
    pub fn source(self) -> CeilingSource {
        match self {
            Ceiling::Auto => CeilingSource::Auto,
            Ceiling::Bytes(_) | Ceiling::Uncapped => CeilingSource::Configured,
        }
    }

    /// The configured byte count, when the ceiling names one.
    pub fn bytes(self) -> Option<u64> {
        match self {
            Ceiling::Bytes(bytes) => Some(bytes),
            Ceiling::Auto | Ceiling::Uncapped => None,
        }
    }

    /// The user-facing label.
    pub fn label(self) -> &'static str {
        match self {
            Ceiling::Auto => "Automatic",
            Ceiling::Bytes(_) => "Configured",
            Ceiling::Uncapped => "Uncapped",
        }
    }
}

/// Measured memory capacities. The totals are usable capacities; the
/// available figures are what the platform reports free right now and serve
/// diagnostics and pressure reporting, not the ceilings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryCapacity {
    /// Measured usable system memory.
    pub system_total: u64,
    /// System memory available right now.
    pub system_available: u64,
    /// Measured usable device-local accelerator memory.
    pub accelerator_total: u64,
    /// Accelerator memory available right now.
    pub accelerator_available: u64,
    /// Whether system and accelerator memory are one coherent physical pool.
    /// A coherent pool is counted once, as a single budget, rather than
    /// independently as CPU and GPU memory.
    pub unified: bool,
}

impl MemoryCapacity {
    /// Build a capacity from measured figures.
    pub fn new(
        system_total: u64,
        system_available: u64,
        accelerator_total: u64,
        accelerator_available: u64,
        unified: bool,
    ) -> Self {
        Self {
            system_total,
            system_available,
            accelerator_total,
            accelerator_available,
            unified,
        }
    }

    /// A capacity the platform could not report.
    pub fn unmeasured() -> Self {
        Self::default()
    }
}

/// Measure host system RAM only (`/proc/meminfo` on Linux,
/// `GlobalMemoryStatusEx` on Windows). Never touches GPU, NPU, CUDA, or
/// DXCore drivers, so CPU-only and UI paint paths stay non-blocking and free
/// of accelerator side effects.
pub fn measure_system() -> MemoryCapacity {
    measure_platform()
}

/// Measure host system RAM and merge any already-cached accelerator snapshot
/// without initiating a new hardware or driver probe. Intended for
/// non-blocking GUI paint paths.
pub fn measure_cached() -> MemoryCapacity {
    let mut capacity = measure_platform();
    if let Some(report) = disc_os_ffi::accel::cached_accelerators() {
        measure_accelerators_from(&mut capacity, &report);
    }
    capacity
}

/// Measure system memory and accelerator memory from the platform. The
/// accelerator figures are the device-local memory the operating system's
/// accelerator report measures (fingerprint-cached and context-free). A
/// platform that cannot report yields an unmeasured capacity, and an
/// automatic ceiling carries no invented limit.
pub fn measure() -> MemoryCapacity {
    let mut capacity = measure_platform();
    let report = disc_os_ffi::accel::accelerators();
    measure_accelerators_from(&mut capacity, &report);
    capacity
}

/// Fill the accelerator figures from an operating system accelerator report.
/// Device-local memory of non-unified accelerators is summed into
/// `accelerator_total`; measured free VRAM is summed into
/// `accelerator_available` (never fabricated from total when unmeasured). A
/// coherent (unified) device draws from system RAM, which is counted once, so
/// its bytes are not added a second time; `capacity.unified` is true only
/// when every reported accelerator is unified.
pub fn measure_accelerators_from(
    capacity: &mut MemoryCapacity,
    report: &[disc_os_ffi::accel::Accelerator],
) {
    let mut total: u64 = 0;
    let mut available: u64 = 0;
    let mut coherent = !report.is_empty();
    for accelerator in report {
        coherent &= matches!(
            accelerator.backing,
            disc_os_ffi::accel::MemoryBacking::System
        );
        if matches!(
            accelerator.backing,
            disc_os_ffi::accel::MemoryBacking::Device
        ) {
            total = total.saturating_add(accelerator.device_bytes);
            available = available.saturating_add(
                accelerator.available_bytes.min(accelerator.device_bytes),
            );
        }
    }
    capacity.accelerator_total = total;
    capacity.accelerator_available = available.min(total);
    capacity.unified = coherent;
}

#[cfg(target_os = "linux")]
fn measure_platform() -> MemoryCapacity {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => match parse_meminfo(&text) {
            Some((total, available)) => MemoryCapacity {
                system_total: total,
                system_available: available,
                ..MemoryCapacity::unmeasured()
            },
            None => MemoryCapacity::unmeasured(),
        },
        Err(_) => MemoryCapacity::unmeasured(),
    }
}

#[cfg(windows)]
fn measure_platform() -> MemoryCapacity {
    match disc_os_ffi::fs::system_memory_bytes() {
        Some((total, avail)) => MemoryCapacity {
            system_total: total,
            system_available: avail,
            ..MemoryCapacity::unmeasured()
        },
        None => MemoryCapacity::unmeasured(),
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn measure_platform() -> MemoryCapacity {
    MemoryCapacity::unmeasured()
}

/// Parse the two figures this module needs out of meminfo text. Both
/// MemTotal and MemAvailable must be present and numeric.
#[cfg(any(target_os = "linux", test))]
fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        if total.is_none() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = kilobytes(rest);
            }
        }
        if available.is_none() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                available = kilobytes(rest);
            }
        }
        if total.is_some() && available.is_some() {
            break;
        }
    }
    Some((total?, available?))
}

#[cfg(any(target_os = "linux", test))]
fn kilobytes(rest: &str) -> Option<u64> {
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .map(|n| n * 1024)
}

/// The R16 memory budget policy: a resource mode, the measured capacities it
/// governs, the reservation that keeps operating-system, driver, device and
/// safety needs intact in both modes, and the resident system-memory ceiling
/// in force.
#[derive(Clone, Copy, Debug)]
pub struct BudgetPolicy {
    /// The active resource mode.
    pub mode: ResourceMode,
    /// The measured capacities.
    pub capacity: MemoryCapacity,
    /// Bytes reserved for operating-system, driver, device and safety needs.
    pub reserve: u64,
    /// The resident system-memory ceiling in force.
    pub ceiling: Ceiling,
}

impl BudgetPolicy {
    /// Build a policy with the default reservation and an automatic ceiling.
    pub fn new(mode: ResourceMode, capacity: MemoryCapacity) -> Self {
        Self {
            mode,
            capacity,
            reserve: DEFAULT_RESERVE_BYTES,
            ceiling: Ceiling::Auto,
        }
    }

    /// Build a policy with an explicit reservation and an automatic ceiling.
    pub fn with_reserve(mode: ResourceMode, capacity: MemoryCapacity, reserve: u64) -> Self {
        Self {
            mode,
            capacity,
            reserve,
            ceiling: Ceiling::Auto,
        }
    }

    /// Build a policy with an explicit ceiling and an explicit reservation.
    pub fn with_ceiling(
        mode: ResourceMode,
        capacity: MemoryCapacity,
        reserve: u64,
        ceiling: Ceiling,
    ) -> Self {
        let mut policy = Self::with_reserve(mode, capacity, reserve);
        policy.ceiling = ceiling;
        policy
    }

    /// Where the ceiling in force comes from.
    pub fn ceiling_source(&self) -> CeilingSource {
        self.ceiling.source()
    }

    /// User limits may tighten the measured allowance. A legacy uncapped
    /// setting removes the user limit while retaining the active mode.
    pub fn system_ceiling(&self) -> u64 {
        if self.mode.is_yolo() {
            return UNBOUNDED_CEILING;
        }
        let total = self.capacity.system_total;
        let allowance = if total == 0 {
            UNBOUNDED_CEILING
        } else {
            share(self.mode, self.reserve, total)
        };
        self.ceiling.bytes().unwrap_or(UNBOUNDED_CEILING).min(allowance)
    }

    /// Whether the ceiling in force bounds the resident system memory at all.
    pub fn bounded(&self) -> bool {
        self.system_ceiling() != UNBOUNDED_CEILING
    }

    /// Effective software memory reservation held back from budgets. YOLO mode
    /// lifts the software reservation to zero while preserving the configured
    /// reserve value if the user switches back to Standard or Performance.
    pub fn effective_reserve(&self) -> u64 {
        if self.mode.is_yolo() {
            0
        } else {
            self.reserve
        }
    }

    /// The capacity the policy governs. In YOLO mode no software cap overrides
    /// the host capacity; in Standard/Performance a configured ceiling becomes
    /// the effective system total while the available figure stays the host's
    /// raw reading.
    pub fn effective_capacity(&self) -> MemoryCapacity {
        if self.mode.is_yolo() {
            return self.capacity;
        }
        let mut capacity = self.capacity;
        if matches!(self.ceiling, Ceiling::Bytes(_))
            || (self.capacity.system_total != 0 && self.ceiling == Ceiling::Uncapped)
        {
            capacity.system_total = self.system_ceiling();
        }
        capacity
    }

    /// The resident accelerator-memory ceiling for the active mode. In YOLO
    /// mode software accelerator caps are lifted (`UNBOUNDED_CEILING`); in
    /// Standard and Performance an unmeasured accelerator carries no budget.
    pub fn accelerator_ceiling(&self) -> u64 {
        if self.mode.is_yolo() {
            return UNBOUNDED_CEILING;
        }
        share(self.mode, self.reserve, self.capacity.accelerator_total)
    }

    /// The mode-governed memory ceiling for a single device reporting
    /// `device_bytes` of usable capacity:
    /// - Standard: 50% (`device_bytes / 2`)
    /// - Performance: `device_bytes.saturating_sub(self.reserve).max(device_bytes / 2)`
    /// - YOLO: full measured `device_bytes`
    pub fn device_ceiling(&self, device_bytes: u64) -> u64 {
        if device_bytes == 0 {
            return 0;
        }
        match self.mode {
            ResourceMode::Standard => device_bytes / 2,
            ResourceMode::Performance => device_bytes
                .saturating_sub(self.reserve)
                .max(device_bytes / 2),
            ResourceMode::Yolo => device_bytes,
        }
    }

    /// The ceiling covering both resources. In YOLO mode all software caps
    /// are lifted; on a coherent pool this is the single system-pool ceiling,
    /// counted once; on separate resources it is the sum of the two
    /// independent ceilings.
    pub fn combined_ceiling(&self) -> u64 {
        if self.mode.is_yolo() {
            return UNBOUNDED_CEILING;
        }
        if self.capacity.unified {
            self.system_ceiling()
        } else {
            self.system_ceiling()
                .saturating_add(self.accelerator_ceiling())
        }
    }

    /// Effective runtime worker, queue, replay-ring, and I/O limits derived
    /// from this policy and any active runtime `compute.parallel_encodes`
    /// override.
    pub fn runtime_limits(&self) -> RuntimeLimits {
        let cpu_cores = host_cpu_cores();
        let yolo = self.mode.is_yolo();
        let parallel_encodes = match shared_parallel_encodes() {
            Some(configured) => configured.max(1),
            None => auto_parallel_encodes(self.mode, cpu_cores),
        };
        let io_chunk_bytes = if yolo {
            delivery_chunk_bytes(self, shared_io_chunk_bytes().unwrap_or(1 << 20))
        } else {
            shared_io_chunk_bytes().unwrap_or_else(|| delivery_chunk_bytes(self, 1 << 20))
        };
        RuntimeLimits {
            mode: self.mode,
            cpu_cores,
            parallel_encodes,
            queue_memory_capped: self.bounded(),
            replay_ring_bytes: capture_ring_budget(self, 256 << 20),
            io_chunk_bytes,
            io_sync_each_chunk: !yolo,
            accelerators_uncapped: yolo,
            software_caps_lifted: yolo,
        }
    }
}

/// Automatic worker count for `mode` on a host exposing `cpu_cores` usable
/// cores when no explicit `compute.parallel_encodes` override is set:
/// - `Standard`: proportional 50% of measured usable cores (minimum 2 when
///   more than one core is available, 1 on a single-core host)
/// - `Performance` / `Yolo`: all measured usable CPU cores
pub fn auto_parallel_encodes(mode: ResourceMode, cpu_cores: usize) -> usize {
    let cores = cpu_cores.max(1);
    match mode {
        ResourceMode::Standard => {
            if cores <= 1 {
                1
            } else {
                (cores / 2).max(2).min(cores)
            }
        }
        ResourceMode::Performance | ResourceMode::Yolo => cores,
    }
}

/// Active runtime `compute.parallel_encodes` override, or `None` when
/// automatic mode-proportional scaling applies.
pub fn shared_parallel_encodes() -> Option<usize> {
    match SHARED_PARALLEL_ENCODES.load(Ordering::Acquire) {
        0 => None,
        n => Some(n),
    }
}

/// Replace the active runtime `compute.parallel_encodes` override (`None` or
/// `Some(0)` restores automatic mode-proportional scaling) and return the
/// previous override.
pub fn set_shared_parallel_encodes(count: Option<usize>) -> Option<usize> {
    let raw = count.unwrap_or(0);
    match SHARED_PARALLEL_ENCODES.swap(raw, Ordering::AcqRel) {
        0 => None,
        n => Some(n),
    }
}

/// Active runtime `compute.io_chunk_bytes` override, or `None` when
/// automatic mode-derived I/O chunk sizing applies.
pub fn shared_io_chunk_bytes() -> Option<usize> {
    match SHARED_IO_CHUNK_BYTES.load(Ordering::Acquire) {
        0 => None,
        n => Some(n),
    }
}

/// Replace the active runtime `compute.io_chunk_bytes` override (`None` or
/// `Some(0)` restores automatic mode-derived I/O chunk sizing) and return the
/// previous override.
pub fn set_shared_io_chunk_bytes(bytes: Option<usize>) -> Option<usize> {
    let raw = bytes.unwrap_or(0);
    match SHARED_IO_CHUNK_BYTES.swap(raw, Ordering::AcqRel) {
        0 => None,
        n => Some(n),
    }
}

fn share(mode: ResourceMode, reserve: u64, total: u64) -> u64 {
    match mode {
        ResourceMode::Standard => total / 2,
        ResourceMode::Performance => total.saturating_sub(reserve).max(total / 2),
        ResourceMode::Yolo => UNBOUNDED_CEILING,
    }
}

/// The runtime memory budget configuration: what the user set, as the
/// settings registry stores it and the pipeline reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetConfig {
    /// The resource mode.
    pub mode: ResourceMode,
    /// The resident system-memory ceiling in force.
    pub ceiling: Ceiling,
    /// The reservation kept for operating-system, driver, device and safety
    /// needs. `None` uses the default reservation.
    pub reserve: Option<u64>,
}

impl BudgetConfig {
    /// A configuration with the default mode, an automatic ceiling and the
    /// default reservation.
    pub fn new(mode: ResourceMode) -> Self {
        Self {
            mode,
            ceiling: Ceiling::Auto,
            reserve: None,
        }
    }

    /// The policy this configuration produces over a measured capacity.
    pub fn to_policy(self, capacity: MemoryCapacity) -> BudgetPolicy {
        match (self.reserve, self.ceiling) {
            (None, Ceiling::Auto) => BudgetPolicy::new(self.mode, capacity),
            (reserve, ceiling) => BudgetPolicy::with_ceiling(
                self.mode,
                capacity,
                reserve.unwrap_or(DEFAULT_RESERVE_BYTES),
                ceiling,
            ),
        }
    }

    /// Where the ceiling in force comes from.
    pub fn ceiling_source(&self) -> CeilingSource {
        self.ceiling.source()
    }
}

/// The configuration in force for the process. The settings registry owns
/// the saved value; this holds the one the running program applies, so the
/// pipeline and the status surfaces read the same budget.
fn shared_config_cell() -> &'static Mutex<BudgetConfig> {
    static CONFIG: OnceLock<Mutex<BudgetConfig>> = OnceLock::new();
    CONFIG.get_or_init(|| Mutex::new(BudgetConfig::default()))
}

/// The budget configuration the process is running under.
pub fn shared_config() -> BudgetConfig {
    *shared_config_cell().lock().unwrap_or_else(|e| e.into_inner())
}

/// Replace the budget configuration the process runs under and return the
/// configuration that was in force.
pub fn set_shared_config(config: BudgetConfig) -> BudgetConfig {
    let mut cell = shared_config_cell().lock().unwrap_or_else(|e| e.into_inner());
    let previous = std::mem::replace(&mut *cell, config);
    SHARED_RESOURCE_MODE.store(encode_resource_mode(config.mode), Ordering::Release);
    disc_os_ffi::compute::set_shared_memory_mode(match config.mode {
        ResourceMode::Standard => disc_os_ffi::compute::ComputeMemoryMode::Standard,
        ResourceMode::Performance => disc_os_ffi::compute::ComputeMemoryMode::Performance,
        ResourceMode::Yolo => disc_os_ffi::compute::ComputeMemoryMode::Yolo,
    });
    if previous != config {
        let epoch = BUDGET_CONFIG_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
        drop(cell);
        disc_os_ffi::compute::set_graph_policy_epoch(epoch);
    }
    previous
}

/// The policy for a run under the active configuration (honoring any
/// thread-local per-request override before falling back to the process-wide
/// shared configuration): the configured mode, ceiling and reservation over a
/// fresh measurement of the host (system + fingerprint-cached context-free
/// accelerator capacity).
pub fn shared_policy() -> BudgetPolicy {
    ensure_graph_reservation();
    effective_config().to_policy(measure())
}

fn graph_reservation(
    id: &str,
    total: u64,
    local: u64,
    host: u64,
) -> Result<Box<dyn Send + Sync>, String> {
    let policy = effective_config().to_policy(measure_cached());
    let (host, local) = if total == 0 {
        (
            host.checked_add(local)
                .ok_or("shared memory accounting overflow")?,
            None,
        )
    } else {
        (host, Some((id, local, total)))
    };
    reserve_dispatch(&policy, host, local).map(|lease| Box::new(lease) as Box<dyn Send + Sync>)
}

fn ensure_graph_reservation() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        let _ = disc_os_ffi::compute::register_graph_reservation(graph_reservation);
        disc_os_ffi::compute::set_graph_policy_epoch(budget_config_epoch());
    });
}

/// The policy for CPU-only / system-memory-only workflows under the active
/// configuration (honoring any thread-local per-request override before
/// falling back to the process-wide shared configuration). Reads only host
/// system RAM without touching any GPU/NPU/CUDA/DXCore driver.
pub fn shared_system_policy() -> BudgetPolicy {
    ensure_graph_reservation();
    effective_config().to_policy(measure_system())
}

/// The policy for a run under the shared configuration: the configured
/// ceiling and reservation over a fresh measurement of the host, under the
/// named resource mode.
pub fn policy_for(mode: ResourceMode) -> BudgetPolicy {
    ensure_graph_reservation();
    let shared = shared_config();
    let mut config = BudgetConfig::new(mode);
    config.ceiling = shared.ceiling;
    config.reserve = shared.reserve;
    config.to_policy(measure())
}

/// System-memory-only policy under the named resource mode (never probes
/// accelerators).
pub fn system_policy_for(mode: ResourceMode) -> BudgetPolicy {
    let shared = shared_config();
    let mut config = BudgetConfig::new(mode);
    config.ceiling = shared.ceiling;
    config.reserve = shared.reserve;
    config.to_policy(measure_system())
}

/// The byte budget for a rolling capture ring under `policy`, using
/// `default_budget` as the Standard-mode baseline. YOLO mode lifts all
/// software replay-ring caps (`UNBOUNDED_CEILING`). In Standard/Performance,
/// a configured ceiling is honoured directly; an automatic Standard ceiling
/// keeps the ring within both `default_budget` and the 50% Standard ceiling;
/// an automatic Performance ceiling raises the ring budget toward the
/// Performance usable ceiling while preserving the OS/driver reservation.
pub fn capture_ring_budget(policy: &BudgetPolicy, default_budget: u64) -> u64 {
    if policy.mode.is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let default_budget = default_budget.max(1);
    match policy.ceiling {
        Ceiling::Bytes(_) => policy.system_ceiling().max(1),
        Ceiling::Uncapped => match policy.mode {
            ResourceMode::Standard => default_budget.min(policy.system_ceiling()),
            ResourceMode::Performance => default_budget.saturating_mul(2).min(policy.system_ceiling()),
            ResourceMode::Yolo => UNBOUNDED_CEILING,
        },
        Ceiling::Auto => {
            let ceiling = policy.system_ceiling();
            if ceiling == UNBOUNDED_CEILING {
                match policy.mode {
                    ResourceMode::Standard => default_budget,
                    ResourceMode::Performance => default_budget.saturating_mul(2),
                    ResourceMode::Yolo => UNBOUNDED_CEILING,
                }
            } else {
                match policy.mode {
                    ResourceMode::Standard => default_budget.min(ceiling).max(1),
                    ResourceMode::Performance => ceiling.max(1),
                    ResourceMode::Yolo => UNBOUNDED_CEILING,
                }
            }
        }
    }
}

/// The default I/O chunk size for network/storage delivery under `policy`.
/// Standard and Performance keep `default_chunk`; YOLO raises the default to
/// `YOLO_DELIVERY_CHUNK_BYTES` (16 MiB) to maximize throughput.
pub fn delivery_chunk_bytes(policy: &BudgetPolicy, default_chunk: usize) -> usize {
    let base = default_chunk.max(1);
    if policy.mode.is_yolo() {
        base.max(YOLO_DELIVERY_CHUNK_BYTES)
    } else {
        base
    }
}

/// The residency ledger the running program keeps. It holds what the
/// program currently has resident, so the telemetry reports the process
/// rather than a single run.
pub fn shared_ledger() -> &'static Mutex<ResidencyLedger> {
    shared_ledger_cell().get_or_init(|| {
        Mutex::new(ResidencyLedger::new(
            shared_config().to_policy(measure_cached()),
        ))
    })
}

fn shared_ledger_cell() -> &'static OnceLock<Mutex<ResidencyLedger>> {
    static LEDGER: OnceLock<Mutex<ResidencyLedger>> = OnceLock::new();
    &LEDGER
}

/// Process-wide test synchronization lock for tests across modules and
/// targets that mutate the shared R16 budget configuration or assert on exact
/// shared residency-ledger totals and entries under default parallel execution.
///
/// Lock hierarchy: tests that also mutate environment variables via
/// `overrides::test_env_lock()` must acquire `test_env_lock()` BEFORE calling
/// `shared_budget_test_lock()` or [`SharedBudgetTestGuard::lock`].
#[doc(hidden)]
pub fn shared_budget_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    TEST_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// RAII test guard that serializes access to the process-wide R16 memory
/// budget via [`shared_budget_test_lock`], snapshots the active shared
/// configuration and `parallel_encodes` override after acquiring the lock, and
/// restores both on drop while still holding the lock.
#[doc(hidden)]
pub struct SharedBudgetTestGuard {
    previous_config: BudgetConfig,
    previous_parallel_encodes: Option<usize>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl SharedBudgetTestGuard {
    pub fn lock() -> Self {
        let lock = shared_budget_test_lock();
        Self {
            previous_config: shared_config(),
            previous_parallel_encodes: shared_parallel_encodes(),
            _lock: lock,
        }
    }
}

impl Drop for SharedBudgetTestGuard {
    fn drop(&mut self) {
        set_shared_parallel_encodes(self.previous_parallel_encodes);
        let _ = apply_shared_config(self.previous_config);
    }
}

fn merged_host_capacity(current: MemoryCapacity, fresh: MemoryCapacity) -> MemoryCapacity {
    if fresh.accelerator_total > 0 {
        MemoryCapacity {
            system_total: fresh.system_total,
            system_available: fresh.system_available,
            accelerator_total: fresh.accelerator_total,
            accelerator_available: if fresh.accelerator_available > 0 {
                fresh.accelerator_available
            } else {
                current.accelerator_available.min(fresh.accelerator_total)
            },
            unified: fresh.unified,
        }
    } else if fresh.unified {
        // Pure coherent/UMA host: keep `unified = true` so physical memory is
        // counted once against the system ceiling while preserving any live OS
        // video-memory budget/headroom registered via DXGI QueryVideoMemoryInfo.
        MemoryCapacity {
            system_total: fresh.system_total,
            system_available: fresh.system_available,
            accelerator_total: current.accelerator_total,
            accelerator_available: current.accelerator_available,
            unified: true,
        }
    } else {
        // `fresh` reported neither discrete VRAM nor full-host unification
        // (for example, a heterogeneous SoC with an NPU whose backing DXCore
        // reports as Unknown): preserve any live adapter capacity registered
        // via DXGI QueryVideoMemoryInfo instead of zeroing the ceiling.
        MemoryCapacity {
            system_total: fresh.system_total,
            system_available: fresh.system_available,
            accelerator_total: current.accelerator_total,
            accelerator_available: current.accelerator_available,
            unified: current.unified,
        }
    }
}

fn merged_cached_host_capacity(
    current: MemoryCapacity,
    fresh_system: MemoryCapacity,
    cached_accelerators: Option<&[disc_os_ffi::accel::Accelerator]>,
) -> MemoryCapacity {
    let mut capacity = MemoryCapacity {
        system_total: fresh_system.system_total,
        system_available: fresh_system.system_available,
        accelerator_total: current.accelerator_total,
        accelerator_available: current.accelerator_available,
        unified: current.unified,
    };
    if let Some(report) = cached_accelerators {
        measure_accelerators_from(&mut capacity, report);
    }
    capacity
}

/// Apply a configuration to the running program's budget: the mode, the
/// ceiling and the reservation go into force over a fresh measurement of
/// host memory, and the new ceilings are enforced once.
pub fn apply_shared_config(config: BudgetConfig) -> ModeReport {
    ensure_graph_reservation();
    set_shared_config(config);
    let fresh = measure_cached();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let capacity = merged_host_capacity(ledger.capacity(), fresh);
    let policy = config.to_policy(capacity);
    ledger.apply(policy)
}

/// Non-blocking telemetry for GUI paint paths. Refreshes host system RAM and
/// merges any already-cached accelerator snapshot without initiating a
/// synchronous GPU/NPU/DXCore/CUDA hardware probe.
pub fn cached_shared_status() -> BudgetStatus {
    let fresh_system = measure_system();
    let cached_accels = disc_os_ffi::accel::cached_accelerators();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let merged = merged_cached_host_capacity(
        ledger.capacity(),
        fresh_system,
        cached_accels.as_deref(),
    );
    ledger.refresh_host_capacity(merged);
    ledger.status()
}

/// Return the last published residency snapshot without initializing the
/// ledger or measuring hardware. A cold UI read can display an unavailable
/// state until a production operation publishes one.
pub fn published_shared_status() -> Option<BudgetStatus> {
    // The shared ledger is intentionally not initialized on this path.
    shared_ledger_cell()
        .get()
        .map(|ledger| ledger.lock().unwrap_or_else(|e| e.into_inner()).status())
}

/// The telemetry for the running program's budget, re-measuring host memory
/// on every call so reported totals and availability stay current. When a
/// thread-local per-request override is active, evaluates status against that
/// local policy without mutating the shared ledger's policy.
pub fn shared_status() -> BudgetStatus {
    let fresh = measure();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    if let Some(local) = local_config() {
        let local_policy = local.to_policy(ledger.capacity());
        ledger.status_for(&local_policy)
    } else {
        ledger.status()
    }
}

fn effective_ledger_policy(ledger: &ResidencyLedger) -> BudgetPolicy {
    match local_config() {
        Some(local) => {
            let mut cap = ledger.capacity();
            let fresh = measure_system();
            if fresh.system_total > 0 {
                cap.system_total = fresh.system_total;
                cap.system_available = fresh.system_available;
            }
            local.to_policy(cap)
        }
        None => *ledger.policy(),
    }
}

/// Change the reservation the running program keeps and report what the new
/// reservation produced. The configuration in force records the reservation
/// too, so the saved value and the running budget never disagree.
pub fn set_shared_reserve(reserve: u64) -> ModeReport {
    let mut config = shared_config();
    config.reserve = Some(reserve);
    set_shared_config(config);
    let fresh = measure_cached();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.set_reserve(reserve)
}

/// Change the resident system-memory ceiling the running program enforces
/// and report what the new ceiling produced. The configuration in force
/// records the ceiling too, so the saved value and the running budget never
/// disagree.
pub fn set_shared_ceiling(ceiling: Ceiling) -> ModeReport {
    let mut config = shared_config();
    config.ceiling = ceiling;
    set_shared_config(config);
    let fresh = measure_cached();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.set_ceiling(ceiling)
}

/// Mark a resident module as the most recently used one, so the eviction
/// order keeps it for as long as the budget allows. The answer says whether
/// the module was resident.
pub fn touch_shared(name: &str) -> bool {
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.touch(name)
}

/// Register measured accelerator memory capacity and whether accelerator
/// memory shares one coherent/unified physical pool with system RAM.
///
/// Unified/coherent memory is counted once against the shared pool ceiling
/// rather than independently as CPU and GPU memory (R16 / R20).
pub fn register_shared_accelerator_capacity(
    accelerator_total: u64,
    accelerator_available: u64,
    unified: bool,
) {
    let fresh = measure();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let mut capacity = merged_host_capacity(ledger.capacity(), fresh);
    capacity.accelerator_total = accelerator_total;
    capacity.accelerator_available = accelerator_available;
    capacity.unified = unified;
    let mut policy = *ledger.policy();
    policy.capacity = capacity;
    ledger.policy = policy;
}

/// Register measured accelerator memory capacity together with the live
/// OS-reported total process accelerator residency (e.g. DXGI
/// `QueryVideoMemoryInfo::CurrentUsage`) so untracked GPU allocations held by
/// this process count toward the R16 Standard 50% ceiling without
/// double-counting modules already tracked in the ledger.
pub fn register_shared_accelerator_usage(
    accelerator_total: u64,
    accelerator_available: u64,
    process_usage_bytes: u64,
    unified: bool,
) {
    let fresh = measure();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let mut capacity = merged_host_capacity(ledger.capacity(), fresh);
    capacity.accelerator_total = accelerator_total;
    capacity.accelerator_available = accelerator_available;
    capacity.unified = unified;
    let mut policy = *ledger.policy();
    policy.capacity = capacity;
    ledger.policy = policy;
    ledger.set_observed_accelerator_usage(process_usage_bytes);
}

/// RAII system-memory reservation pinned in the shared R16 residency ledger
/// and released automatically when the owning allocation drops.
///
/// In YOLO mode (either global `ResourceMode::Yolo` or per-operation `yolo`),
/// software budget caps are lifted so no ledger ceiling is imposed.
#[derive(Debug, Default)]
pub struct BudgetLease {
    name: String,
    bytes: u64,
}

impl BudgetLease {
    /// An empty reservation holding zero bytes.
    pub fn empty() -> Self {
        Self {
            name: String::new(),
            bytes: 0,
        }
    }

    /// Reserve `bytes` of resident system memory under `scope` unless
    /// `bytes == 0` or YOLO mode is active.
    pub fn reserve(scope: &str, bytes: u64, yolo: bool) -> Result<Self, String> {
        let mut lease = Self::empty();
        lease.resize(scope, bytes, yolo)?;
        Ok(lease)
    }

    /// Bytes currently held in the shared ledger by this reservation.
    pub fn reserved_bytes(&self) -> u64 {
        self.bytes
    }

    /// Update this reservation to match an allocation's actual live byte
    /// capacity.
    ///
    /// Passing `0` or running in YOLO mode releases any active reservation.
    /// If an increase exceeds the active budget, the prior reservation stays
    /// intact and a truthful error is returned.
    pub fn resize(&mut self, scope: &str, bytes: u64, yolo: bool) -> Result<(), String> {
        if bytes == 0 || yolo || effective_config().mode.is_yolo() {
            self.release();
            return Ok(());
        }
        if !self.name.is_empty() && self.bytes == bytes {
            return Ok(());
        }
        let name = if self.name.is_empty() {
            static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);
            let id = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
            format!("{scope}:{id}")
        } else {
            self.name.clone()
        };
        let fresh = measure_system();
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(local) = local_config() {
            let mut cap = ledger.capacity();
            if fresh.system_total > 0 {
                cap.system_total = fresh.system_total;
                cap.system_available = fresh.system_available;
            }
            let local_policy = local.to_policy(cap);
            if local_policy.mode.is_yolo() {
                drop(ledger);
                self.release();
                return Ok(());
            }
            ledger
                .load_under_policy(&local_policy, &name, bytes, 0)
                .map_err(|failure| {
                    format!(
                        "{scope} needs {} bytes of resident memory and the active memory budget allows {}",
                        failure.system_bytes, failure.ceiling
                    )
                })?;
            ledger.pin(&name);
            self.name = name;
            self.bytes = bytes;
            return Ok(());
        }
        if ledger.policy().mode.is_yolo() {
            drop(ledger);
            self.release();
            return Ok(());
        }
        ledger.refresh_host_capacity(fresh);
        ledger.load(&name, bytes, 0).map_err(|failure| {
            format!(
                "{scope} needs {} bytes of resident memory and the active memory budget allows {}",
                failure.system_bytes, failure.ceiling
            )
        })?;
        ledger.pin(&name);
        self.name = name;
        self.bytes = bytes;
        Ok(())
    }

    /// Release this reservation from the shared ledger immediately.
    pub fn release(&mut self) {
        if !self.name.is_empty() {
            let name = std::mem::take(&mut self.name);
            let _ = unload_shared(&name);
        }
        self.bytes = 0;
    }
}

impl Drop for BudgetLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// A heap vector paired with an R16 [`BudgetLease`] tracking its actual live
/// capacity (`vec.capacity() * size_of::<T>()`).
///
/// `vec` is declared before `lease` so the heap allocation is always freed
/// before its ledger reservation is released. In YOLO mode software budget
/// caps remain uncapped while fallible reservation still guards against OOM.
#[derive(Debug)]
pub struct AccountedVec<T> {
    vec: Vec<T>,
    lease: BudgetLease,
    scope: &'static str,
    yolo: bool,
}

impl<T> AccountedVec<T> {
    /// Creates an empty vector with zero reserved bytes.
    pub fn new(scope: &'static str, yolo: bool) -> Self {
        Self {
            vec: Vec::new(),
            lease: BudgetLease::empty(),
            scope,
            yolo,
        }
    }

    /// Allocates an empty vector with exact initial capacity `cap`, reserving
    /// estimated bytes up front and syncing the lease to the allocator's
    /// actual live capacity immediately afterward.
    pub fn try_with_exact_capacity(
        cap: usize,
        scope: &'static str,
        what: &str,
        yolo: bool,
    ) -> Result<Self, String> {
        let elem_bytes = std::mem::size_of::<T>() as u64;
        let requested_bytes = (cap as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Byte count for {what} overflows memory accounting"))?;
        let mut lease = BudgetLease::reserve(scope, requested_bytes, yolo)?;
        let mut vec = Vec::new();
        vec.try_reserve_exact(cap)
            .map_err(|error| format!("Could not allocate {what}: {error}"))?;
        let live_bytes = (vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Live capacity for {what} overflows memory accounting"))?;
        lease.resize(scope, live_bytes, yolo)?;
        Ok(Self {
            vec,
            lease,
            scope,
            yolo,
        })
    }

    /// Wraps an already-allocated vector and reservation, syncing the lease to
    /// the vector's exact live capacity.
    pub fn from_parts(
        vec: Vec<T>,
        mut lease: BudgetLease,
        scope: &'static str,
        yolo: bool,
    ) -> Result<Self, String> {
        let elem_bytes = std::mem::size_of::<T>() as u64;
        let live_bytes = (vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or("Vector live capacity overflows memory accounting")?;
        lease.resize(scope, live_bytes, yolo)?;
        Ok(Self {
            vec,
            lease,
            scope,
            yolo,
        })
    }

    /// Updates the YOLO policy for this vector, immediately releasing or
    /// syncing its reservation to match current live capacity.
    pub fn set_yolo(&mut self, yolo: bool) -> Result<(), String> {
        self.yolo = yolo;
        let elem_bytes = std::mem::size_of::<T>() as u64;
        let live_bytes = (self.vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or("Vector live capacity overflows memory accounting")?;
        self.lease.resize(self.scope, live_bytes, self.yolo)
    }

    /// Ensures capacity for at least `additional` more elements, accounting
    /// for the resulting live allocation before committing it.
    pub fn try_reserve_exact(&mut self, additional: usize, what: &str) -> Result<(), String> {
        let needed = self
            .vec
            .len()
            .checked_add(additional)
            .ok_or_else(|| format!("Capacity for {what} overflows address space"))?;
        if needed <= self.vec.capacity() {
            return Ok(());
        }
        let elem_bytes = std::mem::size_of::<T>() as u64;
        let prev_live_bytes = (self.vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Capacity for {what} overflows memory accounting"))?;
        let est_bytes = (needed as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Byte count for {what} overflows memory accounting"))?;
        self.lease.resize(self.scope, est_bytes, self.yolo)?;
        if let Err(error) = self.vec.try_reserve_exact(additional) {
            let _ = self.lease.resize(self.scope, prev_live_bytes, self.yolo);
            return Err(format!("Could not allocate {what}: {error}"));
        }
        let live_bytes = (self.vec.capacity() as u64)
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("Live capacity for {what} overflows memory accounting"))?;
        self.lease.resize(self.scope, live_bytes, self.yolo)
    }

    /// Pushes one element, reserving and syncing live capacity whenever the
    /// underlying buffer has to grow.
    pub fn push(&mut self, value: T) -> Result<(), String> {
        if self.vec.len() == self.vec.capacity() {
            let elem_bytes = std::mem::size_of::<T>() as u64;
            let next_cap = self
                .vec
                .capacity()
                .checked_mul(2)
                .unwrap_or_else(|| self.vec.len().saturating_add(1))
                .max(self.vec.len().saturating_add(1));
            let est_bytes = (next_cap as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector growth overflows memory accounting")?;
            let prev_live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector capacity overflows memory accounting")?;
            self.lease.resize(self.scope, est_bytes, self.yolo)?;
            if let Err(error) = self.vec.try_reserve(1) {
                let _ = self.lease.resize(self.scope, prev_live_bytes, self.yolo);
                return Err(format!("Could not grow accounted buffer: {error}"));
            }
            self.vec.push(value);
            let live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector live capacity overflows memory accounting")?;
            self.lease.resize(self.scope, live_bytes, self.yolo)?;
        } else {
            self.vec.push(value);
        }
        Ok(())
    }

    /// Pops the last element without shrinking capacity.
    pub fn pop(&mut self) -> Option<T> {
        self.vec.pop()
    }

    /// Frees the backing buffer and releases its memory-budget reservation.
    pub fn clear_and_release(&mut self) {
        self.vec = Vec::new();
        self.lease.release();
    }

    /// Number of initialized elements.
    pub fn len(&self) -> usize {
        self.vec.len()
    }

    /// True when the vector has no elements.
    pub fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }

    /// Live allocated element capacity.
    pub fn capacity(&self) -> usize {
        self.vec.capacity()
    }

    /// Bytes currently reserved in the shared ledger for this vector.
    pub fn reserved_bytes(&self) -> u64 {
        self.lease.reserved_bytes()
    }

    /// Shared slice view of the elements.
    pub fn as_slice(&self) -> &[T] {
        &self.vec
    }

    /// Mutable slice view of the elements.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.vec
    }

    /// Transfers ownership of the backing `Vec` and its active `BudgetLease`.
    pub fn into_parts(self) -> (Vec<T>, BudgetLease) {
        (self.vec, self.lease)
    }
}

impl<T: Copy> AccountedVec<T> {
    /// Appends every element of `slice`, reserving growth capacity up front.
    pub fn extend_from_slice(&mut self, slice: &[T]) -> Result<(), String> {
        if slice.is_empty() {
            return Ok(());
        }
        let needed = self
            .vec
            .len()
            .checked_add(slice.len())
            .ok_or("Accounted buffer append overflows address space")?;
        if needed > self.vec.capacity() {
            let elem_bytes = std::mem::size_of::<T>() as u64;
            let next_cap = self
                .vec
                .capacity()
                .checked_mul(2)
                .unwrap_or(needed)
                .max(needed);
            let prev_live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector capacity overflows memory accounting")?;
            let est_bytes = (next_cap as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector growth overflows memory accounting")?;
            self.lease.resize(self.scope, est_bytes, self.yolo)?;
            if let Err(error) = self.vec.try_reserve(slice.len()) {
                let _ = self.lease.resize(self.scope, prev_live_bytes, self.yolo);
                return Err(format!("Could not grow accounted buffer: {error}"));
            }
            self.vec.extend_from_slice(slice);
            let live_bytes = (self.vec.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or("Vector live capacity overflows memory accounting")?;
            self.lease.resize(self.scope, live_bytes, self.yolo)?;
        } else {
            self.vec.extend_from_slice(slice);
        }
        Ok(())
    }

    /// Appends `count` copies of `value` with upfront capacity reservation.
    pub fn extend_repeat_n(&mut self, value: T, count: usize, what: &str) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        self.try_reserve_exact(count, what)?;
        self.vec.extend(std::iter::repeat_n(value, count));
        Ok(())
    }

    /// Resizes the vector to `len` elements filled with `value`.
    pub fn resize_filled(&mut self, len: usize, value: T, what: &str) -> Result<(), String> {
        if len > self.vec.len() {
            self.try_reserve_exact(len - self.vec.len(), what)?;
        }
        self.vec.resize(len, value);
        Ok(())
    }
}

impl<T: Ord> AccountedVec<T> {
    /// Sorts elements in place without extra heap allocation.
    pub fn sort_unstable(&mut self) {
        self.vec.sort_unstable();
    }
}

impl<T> std::ops::Deref for AccountedVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.vec
    }
}

impl<T> std::ops::DerefMut for AccountedVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.vec
    }
}

/// Load a module on demand against the running program's budget.
pub fn load_shared(
    name: &str,
    system_bytes: u64,
    accelerator_bytes: u64,
) -> Result<LoadReport, LoadFailure> {
    let fresh = measure();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.load(name, system_bytes, accelerator_bytes)
}

/// Resize an already-loaded module's tracked reservation against the running
/// program's budget (or load it if absent), enforcing active ceilings on any
/// growth.
pub fn resize_shared(
    name: &str,
    system_bytes: u64,
    accelerator_bytes: u64,
) -> Result<LoadReport, LoadFailure> {
    let fresh = measure();
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.resize(name, system_bytes, accelerator_bytes)
}

/// Release a module from the running program's budget. The answer says
/// whether the module was resident.
pub fn unload_shared(name: &str) -> bool {
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger.unload(name)
}

/// Working buffers are pinned while their owner is using them. Treating
/// them as LRU modules would let a concurrent load evict a live allocation.
#[derive(Debug)]
pub struct WorkingSet(u64);

impl WorkingSet {
    pub fn reserve(bytes: usize) -> Result<Self, String> {
        let bytes = u64::try_from(bytes).map_err(|_| "Working set size overflow")?;
        let fresh = measure();
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        ledger.refresh_host_capacity(fresh);
        if bytes > ledger.headroom_system() {
            return Err(format!(
                "Memory budget has {} bytes available, requested {bytes}",
                ledger.headroom_system()
            ));
        }
        // A physical allocation cannot be backed even in uncapped mode
        // when it exceeds all remaining usable memory.
        if fresh.system_available != 0 && bytes > fresh.system_available {
            return Err(format!("Insufficient available memory for {bytes} bytes"));
        }
        ledger.working_bytes = ledger
            .working_bytes
            .checked_add(bytes)
            .ok_or("Working set size overflow")?;
        Ok(Self(bytes))
    }
}

impl Drop for WorkingSet {
    fn drop(&mut self) {
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        ledger.working_bytes = ledger.working_bytes.saturating_sub(self.0);
    }
}

/// Which budget bound a load that did not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetBinding {
    System,
    Accelerator,
    Unified,
}

/// The outcome of a load that fits: the residency and headroom after it,
/// plus the modules the load evicted to make room.
#[derive(Clone, Debug)]
pub struct LoadReport {
    /// The module that loaded.
    pub name: String,
    /// Resident system memory after the load.
    pub resident_system: u64,
    /// Resident accelerator memory after the load.
    pub resident_accelerator: u64,
    /// System headroom left under the ceiling. On a coherent pool this and
    /// the accelerator headroom describe the one pool.
    pub headroom_system: u64,
    /// Accelerator headroom left under its ceiling.
    pub headroom_accelerator: u64,
    /// Modules evicted to make room, least recently used first.
    pub evicted: Vec<String>,
}

/// A load that did not fit even after every resident module was evicted.
/// The ledger is unchanged: `resident` is what stayed resident, and
/// `evicted` lists the modules the attempt would have released had it
/// succeeded. The caller recovers by reporting the failure or loading a
/// smaller module; nothing already resident was disturbed.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadFailure {
    /// The module that failed to load.
    pub name: String,
    /// System memory the module asked for.
    pub system_bytes: u64,
    /// Accelerator memory the module asked for.
    pub accelerator_bytes: u64,
    /// The budget that bound the load.
    pub binding: BudgetBinding,
    /// The binding budget's ceiling.
    pub ceiling: u64,
    /// Residency on the binding resource after the failed attempt.
    pub resident: u64,
    /// Modules the attempt evicted before failing; they were restored.
    pub evicted: Vec<String>,
}

/// The outcome of changing the mode, capacity or reservation: what was
/// enforced and what remains resident under the new budget.
#[derive(Clone, Debug)]
pub struct ModeReport {
    /// The new mode.
    pub mode: ResourceMode,
    /// Modules evicted to bring residency back under the budget, least
    /// recently used first.
    pub evicted: Vec<String>,
    /// Resident system memory after enforcement.
    pub resident_system: u64,
    /// Resident accelerator memory after enforcement.
    pub resident_accelerator: u64,
    /// The system ceiling after the change.
    pub ceiling_system: u64,
    /// The accelerator ceiling after the change.
    pub ceiling_accelerator: u64,
}

/// One resident module as the diagnostics view sees it.
#[derive(Clone, Debug)]
pub struct Residency {
    /// The module name.
    pub name: String,
    /// Its resident system memory.
    pub system_bytes: u64,
    /// Its resident accelerator memory.
    pub accelerator_bytes: u64,
}

/// The telemetry a memory budget reports: the budget in force, the
/// residency under it and the outcomes it produced.
#[derive(Clone, Debug)]
pub struct BudgetStatus {
    /// The resource mode in force.
    pub mode: ResourceMode,
    /// The resident system-memory ceiling in force.
    pub ceiling: Ceiling,
    /// Where the ceiling comes from.
    pub ceiling_source: CeilingSource,
    /// The reservation kept for operating-system, driver, device and safety
    /// needs.
    pub reserve: u64,
    /// Effective software reservation currently held back (0 in YOLO mode).
    pub effective_reserve: u64,
    /// The resident system-memory ceiling.
    pub system_ceiling: u64,
    /// The resident accelerator-memory ceiling.
    pub accelerator_ceiling: u64,
    /// The ceiling covering both resources.
    pub combined_ceiling: u64,
    /// Effective runtime worker, queue, replay-ring, and I/O limits.
    pub runtime_limits: RuntimeLimits,
    /// The measured system memory the budget was derived from.
    pub measured_system_total: u64,
    /// The system memory available right now.
    pub measured_system_available: u64,
    /// The measured device-local accelerator memory.
    pub measured_accelerator_total: u64,
    /// The device-local accelerator memory available right now.
    pub measured_accelerator_available: u64,
    /// Whether system and accelerator memory are one coherent pool.
    pub unified: bool,
    /// Resident system memory.
    pub resident_system: u64,
    /// Resident accelerator memory.
    pub resident_accelerator: u64,
    /// Total resident memory across both resources.
    pub resident_total: u64,
    /// System headroom left under the ceiling.
    pub headroom_system: u64,
    /// Accelerator headroom left under its ceiling.
    pub headroom_accelerator: u64,
    /// Whether any ceiling is exceeded right now.
    pub over_budget: bool,
    /// The resident modules.
    pub modules: Vec<Residency>,
    /// The module loaded last and what the load cost.
    pub last_load: Option<LoadReport>,
    /// The mode, capacity or reservation change enforced last.
    pub last_mode: Option<ModeReport>,
}

impl BudgetStatus {
    /// An unmeasured cold UI state, without initializing the ledger or
    /// discovering any device. No measured capacity is invented.
    pub fn pending() -> Self {
        ResidencyLedger::new(BudgetPolicy::new(
            ResourceMode::Standard,
            MemoryCapacity::unmeasured(),
        ))
        .status()
    }
}

/// The on-demand residency ledger: which modules are loaded, how much each
/// holds, and the enforcement that keeps the total under the policy's
/// ceilings in either mode.
#[derive(Clone, Debug)]
pub struct ResidencyLedger {
    working_bytes: u64,
    policy: BudgetPolicy,
    entries: Vec<Entry>,
    /// Live OS-reported process accelerator residency outside ledger-tracked
    /// modules (e.g. swapchains, runtime heaps, or driver allocations reported
    /// by DXGI `QueryVideoMemoryInfo::CurrentUsage`), so total resident
    /// accelerator memory never silently crosses the R16 Standard 50% ceiling.
    external_accelerator_bytes: u64,
    tick: u64,
    order: u64,
    last_load: Option<LoadReport>,
    last_mode: Option<ModeReport>,
    dispatches: Vec<DispatchReservation>,
    next_dispatch: u64,
}

#[derive(Clone, Debug)]
struct DispatchReservation {
    id: u64,
    host: u64,
    local: Option<(String, u64, u64)>,
}

/// A reservation for buffers held by a running operation. Dropping it releases
/// the accounting after the caller has released its buffers.
pub struct DispatchLease {
    id: u64,
    host_bytes: u64,
}

impl DispatchLease {
    /// Bytes currently accounted for in this reservation.
    pub fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// Atomically adjust this live reservation's host memory bytes against
    /// `policy` and the current process configuration without releasing and
    /// re-acquiring the slot.
    pub fn resize(&mut self, policy: &BudgetPolicy, host_bytes: u64) -> Result<(), String> {
        if host_bytes > self.host_bytes {
            self.reserve_more_host(policy, host_bytes - self.host_bytes)?;
        } else {
            self.release_host(self.host_bytes - host_bytes);
        }
        Ok(())
    }

    /// Atomically increase this lease's host-memory reservation against the
    /// shared ledger using the same ceiling and availability checks as
    /// [`reserve_dispatch`].
    pub fn reserve_more_host(
        &mut self,
        policy: &BudgetPolicy,
        added_bytes: u64,
    ) -> Result<(), String> {
        if added_bytes == 0 {
            return Ok(());
        }
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        let live = effective_config().to_policy(policy.capacity);
        ledger.reserve_host_delta(self.id, policy, &live, added_bytes)?;
        self.host_bytes += added_bytes;
        Ok(())
    }

    /// Release `released_bytes` from this lease's active host-memory
    /// reservation without dropping the lease.
    pub fn release_host(&mut self, released_bytes: u64) {
        if released_bytes == 0 {
            return;
        }
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        ledger.release_host_delta(self.id, released_bytes);
        self.host_bytes = self.host_bytes.saturating_sub(released_bytes);
    }
}

impl Drop for DispatchLease {
    fn drop(&mut self) {
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        ledger.dispatches.retain(|entry| entry.id != self.id);
    }
}

/// Total host bytes currently reserved across all active leases in the shared
/// ledger.
pub fn shared_dispatch_host_bytes() -> u64 {
    shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dispatch_host_bytes()
}

/// RAII reservation of host system memory against the process-wide shared R16
/// memory ledger. Dropping the lease immediately releases its reserved bytes.
#[derive(Debug)]
pub struct HostMemoryLease {
    id: u64,
    bytes: u64,
}

impl HostMemoryLease {
    /// An empty zero-byte reservation that occupies no ledger entry.
    pub fn empty() -> Self {
        Self { id: 0, bytes: 0 }
    }

    /// Number of host bytes currently held by this reservation.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Reduce this live reservation to `new_bytes` (or release it completely
    /// when `new_bytes == 0`), immediately returning headroom to concurrent
    /// operations.
    pub fn shrink(&mut self, new_bytes: u64) {
        if self.id == 0 || new_bytes >= self.bytes {
            return;
        }
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        if new_bytes == 0 {
            ledger.dispatches.retain(|entry| entry.id != self.id);
            self.id = 0;
            self.bytes = 0;
        } else if let Some(entry) = ledger.dispatches.iter_mut().find(|e| e.id == self.id) {
            entry.host = new_bytes;
            self.bytes = new_bytes;
        }
    }

    /// Atomically update this live lease to record `new_bytes` in the shared
    /// ledger (releasing the entry when `new_bytes == 0`) without refusing an
    /// already-allocated buffer.
    pub fn set_recorded_bytes(&mut self, new_bytes: u64) {
        if new_bytes == self.bytes {
            return;
        }
        if new_bytes < self.bytes {
            self.shrink(new_bytes);
            return;
        }
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        if self.id == 0 {
            if ledger.dispatches.try_reserve(1).is_err() {
                return;
            }
            let Some(id) = ledger.next_dispatch.checked_add(1) else {
                return;
            };
            ledger.next_dispatch = id;
            ledger.dispatches.push(DispatchReservation {
                id,
                host: new_bytes,
                local: None,
            });
            self.id = id;
            self.bytes = new_bytes;
        } else if let Some(entry) = ledger.dispatches.iter_mut().find(|e| e.id == self.id) {
            entry.host = new_bytes;
            self.bytes = new_bytes;
        }
    }

    /// Atomically grow this live reservation by `additional_bytes` after
    /// verifying that `additional_bytes + unreserved_resident` fits within
    /// the remaining R16 headroom (lifted in YOLO mode).
    pub fn expand(&mut self, additional_bytes: u64, unreserved_resident: u64) -> Result<(), String> {
        if additional_bytes == 0 {
            return Ok(());
        }
        let needed = additional_bytes
            .checked_add(unreserved_resident)
            .ok_or("Picture size overflow")?;
        let next_total = self
            .bytes
            .checked_add(additional_bytes)
            .ok_or("Picture size overflow")?;
        let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
        let policy = effective_ledger_policy(&ledger);
        let headroom = ledger.headroom_system_for(&policy);
        if !policy.mode.is_yolo() && needed > headroom {
            return Err(format!(
                "Preview needs {needed} bytes, exceeding the available memory budget ({headroom} bytes in {} mode)",
                policy.mode.label()
            ));
        }
        if self.id == 0 {
            ledger
                .dispatches
                .try_reserve(1)
                .map_err(|_| "dispatch reservation storage unavailable")?;
            ledger.next_dispatch = ledger
                .next_dispatch
                .checked_add(1)
                .ok_or("dispatch identifier overflow")?;
            let id = ledger.next_dispatch;
            ledger.dispatches.push(DispatchReservation {
                id,
                host: next_total,
                local: None,
            });
            self.id = id;
            self.bytes = next_total;
        } else if let Some(entry) = ledger.dispatches.iter_mut().find(|e| e.id == self.id) {
            entry.host = next_total;
            self.bytes = next_total;
        }
        Ok(())
    }
}

impl Drop for HostMemoryLease {
    fn drop(&mut self) {
        if self.id != 0 {
            let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
            ledger.dispatches.retain(|entry| entry.id != self.id);
        }
    }
}

/// Atomically check the active R16 host memory headroom (accounting for all
/// resident modules and every concurrent live reservation) and reserve `bytes`
/// for the lifetime of the returned [`HostMemoryLease`].
///
/// `unreserved_resident` accounts for any additional caller-held bytes not
/// already backed by a live lease. In YOLO mode software ceiling refusals are
/// lifted while the reservation is still recorded truthfully in the ledger.
pub fn reserve_host_memory(
    bytes: u64,
    unreserved_resident: u64,
) -> Result<HostMemoryLease, String> {
    let needed = bytes
        .checked_add(unreserved_resident)
        .ok_or("Picture size overflow")?;
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let policy = effective_ledger_policy(&ledger);
    let headroom = ledger.headroom_system_for(&policy);
    if !policy.mode.is_yolo() && needed > headroom {
        return Err(format!(
            "Preview needs {needed} bytes, exceeding the available memory budget ({headroom} bytes in {} mode)",
            policy.mode.label()
        ));
    }
    if bytes == 0 {
        return Ok(HostMemoryLease::empty());
    }
    ledger
        .dispatches
        .try_reserve(1)
        .map_err(|_| "dispatch reservation storage unavailable")?;
    ledger.next_dispatch = ledger
        .next_dispatch
        .checked_add(1)
        .ok_or("dispatch identifier overflow")?;
    let id = ledger.next_dispatch;
    ledger.dispatches.push(DispatchReservation {
        id,
        host: bytes,
        local: None,
    });
    Ok(HostMemoryLease { id, bytes })
}

/// Atomically size and reserve a streaming chunk buffer under the shared R16
/// ledger lock so concurrent operations cannot race on remaining headroom.
///
/// Returns `(lease, granted_bytes)` where `granted_bytes` is a multiple of
/// `align_bytes` and at least `min_bytes`. In YOLO mode software ceiling caps
/// are lifted and `preferred_bytes` is granted directly.
pub fn reserve_host_chunk(
    preferred_bytes: u64,
    min_bytes: u64,
    align_bytes: u64,
    unreserved_resident: u64,
) -> Result<(HostMemoryLease, u64), String> {
    let align = align_bytes.max(1);
    if preferred_bytes < min_bytes {
        return Err(format!(
            "Requested decode chunk size ({preferred_bytes} bytes) is smaller than the minimum {min_bytes} bytes"
        ));
    }
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    let policy = effective_ledger_policy(&ledger);
    let granted = if policy.mode.is_yolo() {
        let aligned = (preferred_bytes / align).saturating_mul(align);
        aligned.max(min_bytes)
    } else {
        let headroom = ledger.headroom_system_for(&policy);
        let min_needed = unreserved_resident
            .checked_add(min_bytes)
            .ok_or("Picture size overflow")?;
        if min_needed > headroom {
            return Err(format!(
                "Preview needs {min_needed} bytes, exceeding the available memory budget ({headroom} bytes in {} mode)",
                policy.mode.label()
            ));
        }
        let rem = headroom - unreserved_resident;
        let capped = preferred_bytes.min(rem);
        let aligned = (capped / align).saturating_mul(align);
        if aligned < min_bytes {
            return Err(format!(
                "Preview needs {min_needed} bytes, exceeding the available memory budget ({headroom} bytes in {} mode)",
                policy.mode.label()
            ));
        }
        aligned
    };
    if granted == 0 {
        return Ok((HostMemoryLease::empty(), 0));
    }
    ledger
        .dispatches
        .try_reserve(1)
        .map_err(|_| "dispatch reservation storage unavailable")?;
    ledger.next_dispatch = ledger
        .next_dispatch
        .checked_add(1)
        .ok_or("dispatch identifier overflow")?;
    let id = ledger.next_dispatch;
    ledger.dispatches.push(DispatchReservation {
        id,
        host: granted,
        local: None,
    });
    Ok((HostMemoryLease { id, bytes: granted }, granted))
}

/// Record an already-allocated host buffer (such as an infallible clone) in
/// the shared ledger so concurrent headroom checks see it until it drops.
pub fn record_host_memory(bytes: u64) -> HostMemoryLease {
    if bytes == 0 {
        return HostMemoryLease::empty();
    }
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    if ledger.dispatches.try_reserve(1).is_err() {
        return HostMemoryLease::empty();
    }
    let Some(id) = ledger.next_dispatch.checked_add(1) else {
        return HostMemoryLease::empty();
    };
    ledger.next_dispatch = id;
    ledger.dispatches.push(DispatchReservation {
        id,
        host: bytes,
        local: None,
    });
    HostMemoryLease { id, bytes }
}

/// Total host bytes currently held by live dispatch and preview reservations.
pub fn shared_reserved_host_bytes() -> u64 {
    let ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    ledger
        .dispatches
        .iter()
        .fold(0u64, |sum, entry| sum.saturating_add(entry.host))
}

/// Reserve a complete operation against resident modules and other running
/// operations. Shared physical memory belongs in `host_bytes`; a separate
/// local heap supplies its stable ID, request bytes and measured heap size.
pub fn reserve_dispatch(
    policy: &BudgetPolicy,
    host_bytes: u64,
    local: Option<(&str, u64, u64)>,
) -> Result<DispatchLease, String> {
    let mut ledger = shared_ledger().lock().unwrap_or_else(|e| e.into_inner());
    // A job can outlive a change of mode. Its next tile must satisfy
    // both its original plan and the current active configuration.
    let live = effective_config().to_policy(policy.capacity);
    let id = ledger.reserve_with_limits(policy, &live, host_bytes, local)?;
    Ok(DispatchLease { id, host_bytes })
}

impl ResidencyLedger {
    #[cfg(test)]
    fn reserve_dispatch(
        &mut self,
        policy: &BudgetPolicy,
        host_bytes: u64,
        local: Option<(&str, u64, u64)>,
    ) -> Result<u64, String> {
        self.reserve_with_limits(policy, &self.policy.clone(), host_bytes, local)
    }

    fn check_host_reservation(
        &self,
        policy: &BudgetPolicy,
        live: &BudgetPolicy,
        added_bytes: u64,
    ) -> Result<(), String> {
        let resident_host = self
            .resident_system()
            .checked_add(if self.policy.capacity.unified {
                self.resident_accelerator()
            } else {
                0
            })
            .ok_or("host memory accounting overflow")?;
        let host_used = self
            .dispatches
            .iter()
            .try_fold(resident_host, |sum, r| sum.checked_add(r.host))
            .and_then(|n| n.checked_add(added_bytes))
            .ok_or("host memory accounting overflow")?;
        let host_limit = policy.system_ceiling().min(live.system_ceiling());
        if host_used > host_limit {
            return Err(format!(
                "host memory ceiling exceeded: {host_used} > {host_limit}"
            ));
        }
        // Resident modules are already reflected in the OS availability
        // reading. Concurrent reservations may still be waiting to allocate.
        let outstanding = host_used - resident_host;
        if added_bytes != 0
            && policy.capacity.system_available != 0
            && outstanding > policy.capacity.system_available
        {
            return Err("host allocation exceeds currently available memory".into());
        }
        Ok(())
    }

    fn reserve_host_delta(
        &mut self,
        id: u64,
        policy: &BudgetPolicy,
        live: &BudgetPolicy,
        added_bytes: u64,
    ) -> Result<(), String> {
        if added_bytes == 0 {
            return Ok(());
        }
        self.check_host_reservation(policy, live, added_bytes)?;
        let entry = self
            .dispatches
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or("dispatch reservation is no longer active")?;
        entry.host = entry
            .host
            .checked_add(added_bytes)
            .ok_or("host memory accounting overflow")?;
        Ok(())
    }

    fn release_host_delta(&mut self, id: u64, released_bytes: u64) {
        if released_bytes == 0 {
            return;
        }
        if let Some(entry) = self.dispatches.iter_mut().find(|entry| entry.id == id) {
            entry.host = entry.host.saturating_sub(released_bytes);
        }
    }

    fn reserve_with_limits(
        &mut self,
        policy: &BudgetPolicy,
        live: &BudgetPolicy,
        host_bytes: u64,
        local: Option<(&str, u64, u64)>,
    ) -> Result<u64, String> {
        self.check_host_reservation(policy, live, host_bytes)?;
        if let Some((id, bytes, total)) = local {
            if id.is_empty() || total == 0 {
                return Err("local heap identity or capacity unmeasured".into());
            }
            let occupied = self
                .dispatches
                .iter()
                .filter_map(|r| r.local.as_ref())
                .filter(|(name, _, _)| name == id)
                .try_fold(0u64, |sum, (_, n, _)| sum.checked_add(*n))
                .ok_or("local memory accounting overflow")?;
            let total = self
                .dispatches
                .iter()
                .filter_map(|r| r.local.as_ref())
                .filter(|(name, _, _)| name == id)
                .fold(total, |minimum, (_, _, measured)| minimum.min(*measured));
            let used = occupied
                .checked_add(self.resident_accelerator())
                .and_then(|n| n.checked_add(bytes))
                .ok_or("local memory accounting overflow")?;
            let limit = policy.device_ceiling(total).min(live.device_ceiling(total));
            if used > limit {
                return Err(format!("local memory ceiling exceeded: {used} > {limit}"));
            }
        }
        self.dispatches
            .try_reserve(1)
            .map_err(|_| "dispatch reservation storage unavailable")?;
        self.next_dispatch = self
            .next_dispatch
            .checked_add(1)
            .ok_or("dispatch identifier overflow")?;
        let id = self.next_dispatch;
        self.dispatches.push(DispatchReservation {
            id,
            host: host_bytes,
            local: local.map(|(name, bytes, total)| (name.to_owned(), bytes, total)),
        });
        Ok(id)
    }

}

#[derive(Clone, Debug)]
struct Entry {
    // Live operation buffers cannot be freed by dropping a cache entry.
    pinned: bool,
    name: String,
    system_bytes: u64,
    accelerator_bytes: u64,
    last_used: u64,
    order: u64,
}

impl ResidencyLedger {
    /// Build an empty ledger under a policy.
    pub fn new(policy: BudgetPolicy) -> Self {
        Self {
            working_bytes: 0,
            policy,
            entries: Vec::new(),
            external_accelerator_bytes: 0,
            tick: 0,
            order: 0,
            last_load: None,
            last_mode: None,
            dispatches: Vec::new(),
            next_dispatch: 0,
        }
    }

    /// Record the live OS-reported total accelerator residency for this
    /// process. Only the portion exceeding already-tracked ledger modules is
    /// added as baseline external residency so tracked pools are never
    /// double-counted.
    pub fn set_observed_accelerator_usage(&mut self, total_process_usage: u64) {
        let tracked = self.resident_accelerator_modules();
        self.external_accelerator_bytes = total_process_usage.saturating_sub(tracked);
    }

    /// Baseline untracked process accelerator residency seeded from the OS.
    pub fn external_accelerator_bytes(&self) -> u64 {
        self.external_accelerator_bytes
    }

    /// The policy in force.
    pub fn policy(&self) -> &BudgetPolicy {
        &self.policy
    }

    /// The capacity measurement the budgets are derived from.
    pub fn capacity(&self) -> MemoryCapacity {
        self.policy.capacity
    }

    /// Switch the resource mode and enforce the new ceilings. Raising the
    /// mode evicts nothing; lowering it releases the least recently used
    /// modules until residency fits.
    pub fn set_mode(&mut self, mode: ResourceMode) -> ModeReport {
        let mut policy = self.policy;
        policy.mode = mode;
        self.apply(policy)
    }

    /// Replace the measured capacities and enforce the new ceilings.
    pub fn set_capacity(&mut self, capacity: MemoryCapacity) -> ModeReport {
        let mut policy = self.policy;
        policy.capacity = capacity;
        self.apply(policy)
    }

    /// Replace the operating-system, driver, device and safety reservation
    /// and enforce the new ceilings.
    pub fn set_reserve(&mut self, reserve: u64) -> ModeReport {
        let mut policy = self.policy;
        policy.reserve = reserve;
        self.apply(policy)
    }

    /// Replace the resident system-memory ceiling and enforce it. A
    /// configured ceiling cannot raise the Standard limit.
    pub fn set_ceiling(&mut self, ceiling: Ceiling) -> ModeReport {
        let mut policy = self.policy;
        policy.ceiling = ceiling;
        self.apply(policy)
    }

    /// Refresh the host's measured system and accelerator memory figures
    /// without recording a synthetic mode-change report.
    pub fn refresh_host_capacity(&mut self, fresh: MemoryCapacity) {
        self.policy.capacity = merged_host_capacity(self.policy.capacity, fresh);
    }

    /// Replace the policy in force and enforce the new ceilings once.
    pub fn apply(&mut self, policy: BudgetPolicy) -> ModeReport {
        self.policy = policy;
        self.enforce_and_report()
    }

    /// Load a module on demand. A module already resident is refreshed
    /// instead of counted twice. A module that does not fit evicts the least
    /// recently used modules until it fits, in both modes. A module larger
    /// than the whole budget fails and leaves the ledger exactly as it was.
    pub fn load(
        &mut self,
        name: &str,
        system_bytes: u64,
        accelerator_bytes: u64,
    ) -> Result<LoadReport, LoadFailure> {
        self.tick += 1;
        let snapshot = self.entries.clone();
        if let Some(index) = self.entries.iter().position(|e| e.name == name) {
            if self.entries[index].system_bytes == system_bytes
                && self.entries[index].accelerator_bytes == accelerator_bytes
            {
                self.entries[index].last_used = self.tick;
                let report = self.report(name, Vec::new());
                self.last_load = Some(report.clone());
                return Ok(report);
            }
            self.entries.remove(index);
        }
        let mut evicted = Vec::new();
        while !self.fits(system_bytes, accelerator_bytes) {
            match self.evict_lru() {
                Some(name) => evicted.push(name),
                None => break,
            }
        }
        if self.fits(system_bytes, accelerator_bytes) {
            self.order += 1;
            self.entries.push(Entry {
                pinned: false,
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                last_used: self.tick,
                order: self.order,
            });
            let report = self.report(name, evicted);
            self.last_load = Some(report.clone());
            Ok(report)
        } else {
            self.entries = snapshot;
            let (binding, ceiling, resident) = self.binding_state(system_bytes);
            Err(LoadFailure {
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                binding,
                ceiling,
                resident,
                evicted: Vec::new(),
            })
        }
    }

    /// Resize an already-resident module's tracked system/accelerator memory
    /// footprint (or load it if not yet present), enforcing active ceilings
    /// and evicting other LRU modules if needed. Restores the prior snapshot
    /// atomically if the resized module cannot fit.
    pub fn resize(
        &mut self,
        name: &str,
        system_bytes: u64,
        accelerator_bytes: u64,
    ) -> Result<LoadReport, LoadFailure> {
        let Some(pos) = self.entries.iter().position(|e| e.name == name) else {
            return self.load(name, system_bytes, accelerator_bytes);
        };
        self.tick += 1;
        let snapshot = self.entries.clone();
        let existing_order = self.entries[pos].order;
        let existing_pinned = self.entries[pos].pinned;
        self.entries.remove(pos);
        let mut evicted = Vec::new();
        while !self.fits(system_bytes, accelerator_bytes) {
            match self.evict_lru() {
                Some(victim) => evicted.push(victim),
                None => break,
            }
        }
        if self.fits(system_bytes, accelerator_bytes) {
            self.entries.push(Entry {
                pinned: existing_pinned,
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                last_used: self.tick,
                order: existing_order,
            });
            let report = self.report(name, evicted);
            self.last_load = Some(report.clone());
            Ok(report)
        } else {
            self.entries = snapshot;
            let (binding, ceiling, resident) = self.binding_state(system_bytes);
            Err(LoadFailure {
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                binding,
                ceiling,
                resident,
                evicted,
            })
        }
    }

    /// Keep the allocation charged for its owner's lifetime, including when
    /// another request loads a module or lowers the ceiling.
    pub fn pin(&mut self, name: &str) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.name == name) {
            entry.pinned = true;
        }
    }

    /// Release a module. Returns whether it was resident.
    pub fn unload(&mut self, name: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.name != name);
        self.entries.len() != before
    }

    /// Mark a module as recently used so eviction passes it over. Returns
    /// whether the module was resident.
    pub fn touch(&mut self, name: &str) -> bool {
        self.tick += 1;
        match self.entries.iter_mut().find(|e| e.name == name) {
            Some(entry) => {
                entry.last_used = self.tick;
                true
            }
            None => false,
        }
    }

    /// Resident system memory.
    pub fn resident_system(&self) -> u64 {
        self.entries
            .iter()
            .fold(self.working_bytes, |sum, entry| {
                sum.saturating_add(entry.system_bytes)
            })
    }

    /// Resident accelerator memory held by ledger-tracked modules alone.
    fn resident_accelerator_modules(&self) -> u64 {
        self.entries.iter().map(|e| e.accelerator_bytes).sum()
    }

    /// Total resident accelerator memory (ledger-tracked modules plus
    /// OS-observed baseline process accelerator usage).
    pub fn resident_accelerator(&self) -> u64 {
        self.resident_accelerator_modules()
            .saturating_add(self.external_accelerator_bytes)
    }

    /// Total resident memory across both resources.
    pub fn resident_total(&self) -> u64 {
        self.resident_system()
            .saturating_add(self.resident_accelerator())
    }

    /// Total host bytes currently reserved by active operation leases.
    pub fn dispatch_host_bytes(&self) -> u64 {
        self.dispatches
            .iter()
            .fold(0u64, |sum, entry| sum.saturating_add(entry.host))
    }

    /// Load a module entry checked against a specific per-request `policy`
    /// without mutating `self.policy` or evicting unrelated process-wide
    /// entries.
    fn load_under_policy(
        &mut self,
        policy: &BudgetPolicy,
        name: &str,
        system_bytes: u64,
        accelerator_bytes: u64,
    ) -> Result<LoadReport, LoadFailure> {
        self.tick += 1;
        let snapshot = self.entries.clone();
        if let Some(index) = self.entries.iter().position(|e| e.name == name) {
            if self.entries[index].system_bytes == system_bytes
                && self.entries[index].accelerator_bytes == accelerator_bytes
            {
                self.entries[index].last_used = self.tick;
                return Ok(self.report_for(policy, name, Vec::new()));
            }
            self.entries.remove(index);
        }
        if self.fits_for(policy, system_bytes, accelerator_bytes) {
            self.order += 1;
            self.entries.push(Entry {
                pinned: false,
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                last_used: self.tick,
                order: self.order,
            });
            Ok(self.report_for(policy, name, Vec::new()))
        } else {
            self.entries = snapshot;
            let (binding, ceiling, resident) = self.binding_state_for(policy, system_bytes);
            Err(LoadFailure {
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                binding,
                ceiling,
                resident,
                evicted: Vec::new(),
            })
        }
    }

    /// System headroom under `policy`. On a coherent pool this describes the
    /// one pool.
    fn headroom_system_for(&self, policy: &BudgetPolicy) -> u64 {
        let dispatch_host = self.dispatch_host_bytes();
        if policy.capacity.unified {
            policy
                .combined_ceiling()
                .saturating_sub(self.resident_total().saturating_add(dispatch_host))
        } else {
            policy
                .system_ceiling()
                .saturating_sub(self.resident_system().saturating_add(dispatch_host))
        }
    }

    /// System headroom under the ceiling. On a coherent pool this describes
    /// the one pool.
    pub fn headroom_system(&self) -> u64 {
        self.headroom_system_for(&self.policy)
    }

    /// Maximum total system bytes available to a pinned reservation that
    /// currently holds `current_reserved` bytes, accounting for remaining
    /// headroom plus any unpinned modules that could be evicted to make room.
    /// In YOLO mode all software ceilings are lifted (`UNBOUNDED_CEILING`).
    pub fn available_system_for_pinned(&self, current_reserved: u64) -> u64 {
        if self.policy.mode.is_yolo() {
            return UNBOUNDED_CEILING;
        }
        let unpinned: u64 = self
            .entries
            .iter()
            .filter(|entry| !entry.pinned)
            .map(|entry| entry.system_bytes)
            .sum();
        let ceiling = if self.policy.capacity.unified {
            self.policy.combined_ceiling()
        } else {
            self.policy.system_ceiling()
        };
        self.headroom_system()
            .saturating_add(current_reserved)
            .saturating_add(unpinned)
            .min(ceiling)
    }

    /// Accelerator headroom under `policy`.
    fn headroom_accelerator_for(&self, policy: &BudgetPolicy) -> u64 {
        if policy.capacity.unified {
            return self.headroom_system_for(policy);
        }
        policy
            .accelerator_ceiling()
            .saturating_sub(self.resident_accelerator())
            .saturating_sub(self.local_reserved())
    }

    /// Accelerator headroom under its ceiling. On a coherent pool this
    /// describes the one pool.
    pub fn headroom_accelerator(&self) -> u64 {
        self.headroom_accelerator_for(&self.policy)
    }

    fn local_reserved(&self) -> u64 {
        self.dispatches
            .iter()
            .filter_map(|entry| entry.local.as_ref())
            .fold(0u64, |total, (_, bytes, _)| total.saturating_add(*bytes))
    }

    /// The resident modules in load order, for the diagnostics view.
    pub fn resident_modules(&self) -> Vec<Residency> {
        self.entries
            .iter()
            .map(|e| Residency {
                name: e.name.clone(),
                system_bytes: e.system_bytes,
                accelerator_bytes: e.accelerator_bytes,
            })
            .collect()
    }

    /// The telemetry evaluated against a specific `policy` without mutating
    /// `self.policy`.
    fn status_for(&self, policy: &BudgetPolicy) -> BudgetStatus {
        let measured = policy.capacity;
        BudgetStatus {
            mode: policy.mode,
            ceiling: policy.ceiling,
            ceiling_source: policy.ceiling_source(),
            reserve: policy.reserve,
            effective_reserve: policy.effective_reserve(),
            system_ceiling: policy.system_ceiling(),
            accelerator_ceiling: policy.accelerator_ceiling(),
            combined_ceiling: policy.combined_ceiling(),
            runtime_limits: policy.runtime_limits(),
            measured_system_total: measured.system_total,
            measured_system_available: measured.system_available,
            measured_accelerator_total: measured.accelerator_total,
            measured_accelerator_available: measured.accelerator_available,
            unified: measured.unified,
            resident_system: self.resident_system(),
            resident_accelerator: self.resident_accelerator(),
            resident_total: self.resident_total(),
            headroom_system: self.headroom_system_for(policy),
            headroom_accelerator: self.headroom_accelerator_for(policy),
            over_budget: self.over_budget_for(policy),
            modules: self.resident_modules(),
            last_load: self.last_load.clone(),
            last_mode: self.last_mode.clone(),
        }
    }

    /// The telemetry the memory-budget surfaces report: the budget in force,
    /// the residency under it and the outcomes it produced. Measured fields
    /// always report the host's own reading; a configured ceiling is reported
    /// separately in `ceiling` and `system_ceiling`.
    pub fn status(&self) -> BudgetStatus {
        self.status_for(&self.policy)
    }

    /// Whether a load would fit under `policy`.
    fn fits_for(&self, policy: &BudgetPolicy, system_bytes: u64, accelerator_bytes: u64) -> bool {
        if self.local_over_budget_for(policy, accelerator_bytes) {
            return false;
        }
        if policy.capacity.unified {
            system_bytes
                .checked_add(accelerator_bytes)
                .is_some_and(|total| total <= self.headroom_system_for(policy))
        } else {
            system_bytes <= self.headroom_system_for(policy)
                && accelerator_bytes <= self.headroom_accelerator_for(policy)
        }
    }

    /// Whether a load would fit under the current ceilings.
    fn fits(&self, system_bytes: u64, accelerator_bytes: u64) -> bool {
        self.fits_for(&self.policy, system_bytes, accelerator_bytes)
    }

    fn over_budget_for(&self, policy: &BudgetPolicy) -> bool {
        let dispatch_host = self
            .dispatches
            .iter()
            .fold(0u64, |sum, entry| sum.saturating_add(entry.host));
        if self.local_over_budget_for(policy, 0) {
            return true;
        }
        if policy.capacity.unified {
            self.resident_total().saturating_add(dispatch_host) > policy.combined_ceiling()
        } else {
            self.resident_system().saturating_add(dispatch_host) > policy.system_ceiling()
                || self
                    .resident_accelerator()
                    .saturating_add(self.local_reserved())
                    > policy.accelerator_ceiling()
        }
    }

    fn over_budget(&self) -> bool {
        self.over_budget_for(&self.policy)
    }

    fn local_over_budget_for(&self, policy: &BudgetPolicy, added_resident: u64) -> bool {
        self.dispatches
            .iter()
            .filter_map(|entry| entry.local.as_ref())
            .any(|(id, _, total)| {
                let used = self
                    .dispatches
                    .iter()
                    .filter_map(|entry| entry.local.as_ref())
                    .filter(|(other, _, _)| other == id)
                    .fold(
                        self.resident_accelerator().saturating_add(added_resident),
                        |sum, (_, bytes, _)| sum.saturating_add(*bytes),
                    );
                used > policy.device_ceiling(*total)
            })
    }

    /// Evict least recently used modules until the budget holds. Ties on
    /// recency break by load order, so enforcement is deterministic.
    fn enforce(&mut self) -> Vec<String> {
        let mut evicted = Vec::new();
        while self.over_budget() {
            match self.evict_lru() {
                Some(name) => evicted.push(name),
                None => break,
            }
        }
        evicted
    }

    fn enforce_and_report(&mut self) -> ModeReport {
        let evicted = self.enforce();
        let report = ModeReport {
            mode: self.policy.mode,
            evicted,
            resident_system: self.resident_system(),
            resident_accelerator: self.resident_accelerator(),
            ceiling_system: self.policy.system_ceiling(),
            ceiling_accelerator: self.policy.accelerator_ceiling(),
        };
        self.last_mode = Some(report.clone());
        report
    }

    fn evict_lru(&mut self) -> Option<String> {
        let oldest = self.entries.iter().enumerate()
            .filter(|(_, entry)| !entry.pinned)
            .min_by_key(|(_, entry)| (entry.last_used, entry.order))?.0;
        Some(self.entries.remove(oldest).name)
    }

    fn binding_state_for(
        &self,
        policy: &BudgetPolicy,
        system_bytes: u64,
    ) -> (BudgetBinding, u64, u64) {
        if policy.capacity.unified {
            return (
                BudgetBinding::Unified,
                policy.combined_ceiling(),
                self.resident_total(),
            );
        }
        let system = policy.system_ceiling();
        if self
            .resident_system()
            .saturating_add(
                self.dispatches
                    .iter()
                    .map(|r| r.host)
                    .fold(0u64, u64::saturating_add),
            )
            .saturating_add(system_bytes)
            > system
        {
            (BudgetBinding::System, system, self.resident_system())
        } else {
            (
                BudgetBinding::Accelerator,
                policy.accelerator_ceiling(),
                self.resident_accelerator(),
            )
        }
    }

    /// Which budget binds a request that does not fit, and the state of that
    /// budget. A load failed, so if the system budget is not the one the
    /// request exceeds, the accelerator budget is.
    fn binding_state(&self, system_bytes: u64) -> (BudgetBinding, u64, u64) {
        self.binding_state_for(&self.policy, system_bytes)
    }

    fn report_for(&self, policy: &BudgetPolicy, name: &str, evicted: Vec<String>) -> LoadReport {
        LoadReport {
            name: name.to_owned(),
            resident_system: self.resident_system(),
            resident_accelerator: self.resident_accelerator(),
            headroom_system: self.headroom_system_for(policy),
            headroom_accelerator: self.headroom_accelerator_for(policy),
            evicted,
        }
    }

    fn report(&self, name: &str, evicted: Vec<String>) -> LoadReport {
        self.report_for(&self.policy, name, evicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn capacity(system_total: u64) -> MemoryCapacity {
        MemoryCapacity::new(system_total, system_total / 2, 0, 0, false)
    }

    #[test]
    fn standard_ceiling_is_half_of_measured_capacity() {
        for (total_gib, ceiling_gib) in [(32, 16), (64, 32), (12, 6)] {
            let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(total_gib * GIB));
            assert_eq!(policy.system_ceiling(), ceiling_gib * GIB);
        }
        // An odd size halves with integer division.
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(1 * GIB));
        assert_eq!(policy.system_ceiling(), 512 * 1024 * 1024);
        // The R16 example: a 32 GB minimum system carries a 16 GB ceiling.
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB));
        assert_eq!(policy.system_ceiling(), 16 * GIB);
        // The accelerator budget follows the same rule on its own capacity.
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        assert_eq!(policy.accelerator_ceiling(), 4 * GIB);
    }

    #[test]
    fn performance_raises_toward_measured_maximum_with_reservation() {
        let cap = capacity(32 * GIB);
        let policy = BudgetPolicy::new(ResourceMode::Performance, cap);
        // 32 GB minus the 2 GB default reservation.
        assert_eq!(policy.system_ceiling(), 30 * GIB);
        let policy = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, 4 * GIB);
        assert_eq!(policy.system_ceiling(), 28 * GIB);
        // Performance never falls below Standard, whatever the reservation.
        for total in [1, 8, 32, 128, 1024] {
            for reserve in [0, 1, 2, 8, 64] {
                let cap = capacity(total * GIB);
                let standard = BudgetPolicy::with_reserve(ResourceMode::Standard, cap, reserve * GIB);
                let performance = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, reserve * GIB);
                assert!(
                    performance.system_ceiling() >= standard.system_ceiling(),
                    "{total} GB reserve {reserve} GB: {} < {}",
                    performance.system_ceiling(),
                    standard.system_ceiling()
                );
            }
        }
        // A reservation larger than the whole system leaves the Standard half.
        let cap = capacity(1 * GIB);
        let performance = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, 64 * GIB);
        assert_eq!(performance.system_ceiling(), 512 * 1024 * 1024);
    }

    #[test]
    fn an_unmeasured_host_carries_no_invented_ceiling() {
        // Nothing was measured and nothing was configured, so the budget
        // imposes no ceiling of its own.
        let policy = BudgetPolicy::new(ResourceMode::Standard, MemoryCapacity::unmeasured());
        assert_eq!(policy.system_ceiling(), UNBOUNDED_CEILING);
        assert!(!policy.bounded());
        let policy = BudgetPolicy::new(ResourceMode::Performance, MemoryCapacity::unmeasured());
        assert_eq!(policy.system_ceiling(), UNBOUNDED_CEILING);
        // An unmeasured accelerator carries no budget in either mode.
        assert_eq!(policy.accelerator_ceiling(), 0);
        // Nothing fits into an unbounded ceiling by accident: every load
        // succeeds, because nothing bounds it.
        let mut ledger = ResidencyLedger::new(policy);
        assert!(ledger.load("whole-film", 512 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 512 * GIB);
    }

    #[test]
    fn configured_limits_cannot_exceed_the_current_modes_allowance() {
        let cap = capacity(64 * GIB);
        // The configured number is the ceiling, with no share of the host
        // layered on top of it.
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(8 * GIB),
        );
        assert_eq!(policy.system_ceiling(), 8 * GIB);
        assert_eq!(policy.ceiling_source(), CeilingSource::Configured);
        // The effective capacity follows the ceiling.
        let effective = policy.effective_capacity();
        assert_eq!(effective.system_total, 8 * GIB);
        assert_eq!(effective.system_available, 32 * GIB);
        // Performance may raise the configured ceiling beyond Standard.
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Performance,
            cap,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(96 * GIB),
        );
        assert_eq!(policy.system_ceiling(), 62 * GIB);
        assert_eq!(policy.effective_capacity().system_total, 62 * GIB);
        for ceiling in [Ceiling::Uncapped, Ceiling::Bytes(u64::MAX)] {
            let mut requested = BudgetPolicy { ceiling, ..policy };
            assert_eq!(requested.system_ceiling(), 62 * GIB);
            requested.reserve = 0;
            assert_eq!(requested.system_ceiling(), 64 * GIB);
            requested.mode = ResourceMode::Yolo;
            assert_eq!(requested.system_ceiling(), u64::MAX);
        }
        // Standard still observes the half-capacity bound.
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Uncapped,
        );
        assert_eq!(policy.system_ceiling(), 32 * GIB);
        assert!(policy.bounded());
    }

    #[test]
    fn standard_never_exceeds_half_on_configured_or_uncapped_input() {
        let cap = capacity(1000);
        for ceiling in [Ceiling::Bytes(900), Ceiling::Uncapped] {
            let policy = BudgetPolicy::with_ceiling(ResourceMode::Standard, cap, 0, ceiling);
            assert_eq!(policy.system_ceiling(), 500);
            assert_eq!(policy.effective_capacity().system_total, 500);
        }
        let performance =
            BudgetPolicy::with_ceiling(ResourceMode::Performance, cap, 0, Ceiling::Bytes(900));
        assert_eq!(performance.system_ceiling(), 900);
        let yolo = BudgetPolicy::with_ceiling(ResourceMode::Yolo, cap, 0, Ceiling::Bytes(900));
        assert_eq!(yolo.system_ceiling(), UNBOUNDED_CEILING);
    }

    #[test]
    fn changed_load_is_atomic_and_failed_evictions_are_not_reported() {
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Performance,
            capacity(2000),
            0,
            Ceiling::Bytes(1000),
        );
        let mut ledger = ResidencyLedger::new(policy);
        ledger.load("sample", 500, 0).unwrap();
        let failure = ledger.load("sample", 2000, 0).unwrap_err();
        assert!(failure.evicted.is_empty());
        assert_eq!(ledger.resident_modules()[0].system_bytes, 500);
        let failure = ledger.load("other", 2000, 0).unwrap_err();
        assert!(failure.evicted.is_empty());
        assert_eq!(ledger.resident_modules()[0].name, "sample");
        let resized = ledger.load("sample", 700, 0).unwrap();
        assert!(resized.evicted.is_empty());
        assert_eq!(ledger.resident_system(), 700);
    }

    #[test]
    fn resident_loads_respect_live_dispatch_host_reservations() {
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Performance,
            capacity(2000),
            0,
            Ceiling::Bytes(1000),
        );
        let mut ledger = ResidencyLedger::new(policy);
        ledger.load("resident", 400, 0).unwrap();
        ledger.dispatches.push(DispatchReservation {
            id: 1,
            host: 500,
            local: None,
        });
        let result = ledger.load("small", 200, 0).unwrap();
        assert_eq!(result.evicted, vec!["resident"]);
        assert_eq!(ledger.resident_system(), 200);
        let failed = ledger.load("oversize", 501, 0).unwrap_err();
        assert!(failed.evicted.is_empty());
        assert_eq!(ledger.resident_system(), 200);
    }

    #[test]
    fn mixed_physical_pools_admit_exact_limits_in_either_device_order() {
        for mode in [ResourceMode::Standard, ResourceMode::Performance] {
            let cap = MemoryCapacity::new(1000, 1000, 1200, 1200, false);
            let policy = BudgetPolicy::with_reserve(mode, cap, 0);
            let host_limit = policy.system_ceiling();
            let gpu_limit = policy.device_ceiling(800);
            let npu_limit = policy.device_ceiling(400);
            for reversed in [false, true] {
                let mut ledger = ResidencyLedger::new(policy);
                ledger.load("module", 100, 0).unwrap();
                let host_base = host_limit - 100;
                ledger
                    .reserve_dispatch(&policy, host_base / 2, None)
                    .unwrap();
                let first = if reversed {
                    ("gpu:b", npu_limit, 400)
                } else {
                    ("gpu:a", gpu_limit, 800)
                };
                let second = if reversed {
                    ("gpu:a", gpu_limit, 800)
                } else {
                    ("gpu:b", npu_limit, 400)
                };
                ledger.reserve_dispatch(&policy, 0, Some(first)).unwrap();
                ledger.reserve_dispatch(&policy, 0, Some(second)).unwrap();
                ledger
                    .reserve_dispatch(&policy, host_base - host_base / 2, None)
                    .unwrap();
                assert_eq!(ledger.headroom_system(), 0);
                assert_eq!(ledger.headroom_accelerator(), 0);
                assert!(ledger.reserve_dispatch(&policy, 1, None).is_err());
                assert!(ledger
                    .reserve_dispatch(&policy, 0, Some(("gpu:a", 1, 800)))
                    .is_err());
                assert!(ledger
                    .reserve_dispatch(&policy, 0, Some(("gpu:b", 1, 400)))
                    .is_err());
                assert!(!ledger.status().over_budget);
            }
        }
        let cap = MemoryCapacity::new(1000, 1000, 1200, 1200, false);
        let policy = BudgetPolicy::with_reserve(ResourceMode::Yolo, cap, 0);
        let mut ledger = ResidencyLedger::new(policy);
        ledger.reserve_dispatch(&policy, 999, None).unwrap();
        ledger.reserve_dispatch(&policy, 1, None).unwrap();
        assert!(ledger.reserve_dispatch(&policy, 1, None).is_err());
        ledger
            .reserve_dispatch(&policy, 0, Some(("gpu:a", 800, 800)))
            .unwrap();
        assert!(ledger
            .reserve_dispatch(&policy, 0, Some(("gpu:a", 1, 800)))
            .is_err());
    }

    #[test]
    fn concurrent_reservations_cannot_reuse_the_same_available_memory() {
        for mode in [ResourceMode::Standard, ResourceMode::Performance, ResourceMode::Yolo] {
            let cap = MemoryCapacity::new(1000, 100, 0, 0, false);
            let policy = BudgetPolicy::with_reserve(mode, cap, 0);
            let mut ledger = ResidencyLedger::new(policy);
            ledger.reserve_dispatch(&policy, 80, None).unwrap();
            assert!(ledger.reserve_dispatch(&policy, 80, None).is_err());
            ledger.reserve_dispatch(&policy, 20, None).unwrap();
            assert!(ledger.reserve_dispatch(&policy, 1, None).is_err());
        }
    }

    #[test]
    fn live_reservations_survive_a_mode_change_without_granting_old_limits() {
        let cap = MemoryCapacity::new(1000, 1000, 800, 800, false);
        let plan = BudgetPolicy::with_reserve(ResourceMode::Yolo, cap, 0);
        let mut ledger = ResidencyLedger::new(plan);
        ledger
            .reserve_dispatch(&plan, 500, Some(("gpu:one", 400, 800)))
            .unwrap();
        ledger.set_mode(ResourceMode::Performance);
        assert_eq!(ledger.headroom_accelerator(), 400);
        ledger.set_mode(ResourceMode::Standard);
        assert_eq!(ledger.headroom_accelerator(), 0);
        assert_eq!(ledger.headroom_system(), 0);
        assert!(ledger.reserve_dispatch(&plan, 1, None).is_err());
        assert!(ledger
            .reserve_dispatch(&plan, 0, Some(("gpu:one", 1, 800)))
            .is_err());
        ledger.dispatches.clear();
        assert!(ledger
            .reserve_dispatch(&plan, 500, Some(("gpu:one", 400, 800)))
            .is_ok());
    }

    #[test]
    fn local_lease_and_resident_load_share_device_allowance() {
        let cap = MemoryCapacity::new(1000, 1000, 800, 800, false);
        let policy = BudgetPolicy::with_reserve(ResourceMode::Standard, cap, 0);
        let mut ledger = ResidencyLedger::new(policy);
        ledger
            .reserve_dispatch(&policy, 0, Some(("gpu:a", 300, 800)))
            .unwrap();
        ledger.load("cache", 0, 100).unwrap();
        assert!(ledger.load("extra", 0, 101).is_err());
        assert!(ledger
            .reserve_dispatch(&policy, 0, Some(("gpu:a", 1, 800)))
            .is_err());
        assert_eq!(ledger.resident_accelerator(), 100);
    }

    #[test]
    fn the_configuration_produces_the_policy_in_force() {
        let config = BudgetConfig {
            mode: ResourceMode::Performance,
            ceiling: Ceiling::Bytes(6 * GIB),
            reserve: Some(1 * GIB),
        };
        let policy = config.to_policy(capacity(32 * GIB));
        assert_eq!(policy.mode, ResourceMode::Performance);
        assert_eq!(policy.reserve, 1 * GIB);
        assert_eq!(policy.system_ceiling(), 6 * GIB);
        // A configuration with no reservation uses the default one.
        let policy = BudgetConfig::new(ResourceMode::Standard).to_policy(capacity(32 * GIB));
        assert_eq!(policy.reserve, DEFAULT_RESERVE_BYTES);
        assert_eq!(policy.system_ceiling(), 16 * GIB);
        assert_eq!(policy.ceiling_source(), CeilingSource::Auto);
    }

    #[test]
    fn the_status_reports_the_budget_and_its_outcomes() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(
            ResourceMode::Standard,
            capacity(32 * GIB),
        ));
        let report = ledger.load("decode-engine", 8 * GIB, 0).unwrap();
        assert_eq!(report.name, "decode-engine");
        assert_eq!(report.resident_accelerator, 0);
        assert_eq!(report.headroom_accelerator, 0);
        let status = ledger.status();
        assert_eq!(status.mode, ResourceMode::Standard);
        assert_eq!(status.ceiling_source, CeilingSource::Auto);
        assert_eq!(status.system_ceiling, 16 * GIB);
        assert_eq!(status.resident_system, 8 * GIB);
        assert_eq!(status.resident_total, 8 * GIB);
        assert_eq!(status.headroom_system, 8 * GIB);
        assert!(!status.over_budget);
        assert_eq!(status.modules.len(), 1);
        let last = status.last_load.expect("the load is reported");
        assert_eq!(last.name, "decode-engine");
        // A mode change is reported with what it released and what it left.
        let mode = ledger.set_mode(ResourceMode::Performance);
        assert_eq!(mode.mode, ResourceMode::Performance);
        assert_eq!(mode.resident_system, 8 * GIB);
        assert_eq!(mode.resident_accelerator, 0);
        assert_eq!(mode.ceiling_system, 30 * GIB);
        assert_eq!(mode.ceiling_accelerator, 0);
        let status = ledger.status();
        let last = status.last_mode.expect("the mode change is reported");
        assert_eq!(last.mode, ResourceMode::Performance);
        assert_eq!(last.ceiling_system, 30 * GIB);
    }

    #[test]
    fn a_lower_ceiling_evicts_resident_modules() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(
            ResourceMode::Standard,
            capacity(32 * GIB),
        ));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        let report = ledger.set_ceiling(Ceiling::Bytes(12 * GIB));
        assert_eq!(report.ceiling_system, 12 * GIB);
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(ledger.resident_system(), 8 * GIB);
        assert_eq!(ledger.status().system_ceiling, 12 * GIB);
    }

    #[test]
    fn unified_memory_counts_once() {
        // One coherent 32 GB pool: the Standard budget is 16 GB for the whole
        // pool, not 16 GB of system plus 16 GB of accelerator.
        let unified = MemoryCapacity::new(32 * GIB, 16 * GIB, 32 * GIB, 16 * GIB, true);
        let policy = BudgetPolicy::new(ResourceMode::Standard, unified);
        assert_eq!(policy.combined_ceiling(), 16 * GIB);
        let mut ledger = ResidencyLedger::new(policy);
        assert!(ledger
            .load("decode-engine", 10 * GIB, 0)
            .is_ok());
        // 10 GB system plus 8 GB accelerator is 18 GB over one 16 GB pool:
        // the load evicts what is there and counts the bytes once.
        let report = ledger.load("gpu-buffer", 0, 8 * GIB).unwrap();
        assert_eq!(report.evicted, vec!["decode-engine".to_owned()]);
        assert_eq!(ledger.resident_total(), 8 * GIB);
        assert_eq!(report.headroom_system, 8 * GIB);
        assert_eq!(report.headroom_accelerator, 8 * GIB);
        // The same figures on separate resources: two independent budgets,
        // both loads fit without eviction.
        let separate = MemoryCapacity::new(32 * GIB, 16 * GIB, 32 * GIB, 16 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, separate));
        assert!(ledger.load("decode-engine", 10 * GIB, 0).is_ok());
        let report = ledger.load("gpu-buffer", 0, 8 * GIB).unwrap();
        assert!(report.evicted.is_empty());
        assert_eq!(ledger.resident_system(), 10 * GIB);
        assert_eq!(ledger.resident_accelerator(), 8 * GIB);
        // A combined load still respects the single-pool ceiling.
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, unified));
        let failure = ledger.load("whole-pipeline", 12 * GIB, 6 * GIB).unwrap_err();
        assert_eq!(failure.binding, BudgetBinding::Unified);
        assert_eq!(failure.ceiling, 16 * GIB);
        assert_eq!(failure.resident, 0);
    }

    #[test]
    fn ledger_enforces_standard_budget_and_evicts_least_recently_used() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        // Exactly at the 16 GB ceiling.
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert_eq!(ledger.headroom_system(), 0);
        // One more gigabyte evicts the least recently used module.
        let report = ledger.load("charlie", 1 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(ledger.resident_system(), 9 * GIB);
        assert_eq!(ledger.headroom_system(), 7 * GIB);
        // Touching a module protects it from eviction.
        assert!(ledger.touch("bravo"));
        let report = ledger.load("delta", 8 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["charlie".to_owned()]);
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert!(!ledger.touch("missing"));
    }

    #[test]
    fn oversized_module_fails_atomically() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        assert!(ledger.load("charlie", 1 * GIB, 0).is_ok());
        // 20 GB cannot fit a 16 GB ceiling even with everything evicted.
        let failure = ledger.load("whole-film", 20 * GIB, 0).unwrap_err();
        assert_eq!(failure.name, "whole-film");
        assert_eq!(failure.system_bytes, 20 * GIB);
        assert_eq!(failure.binding, BudgetBinding::System);
        assert_eq!(failure.ceiling, 16 * GIB);
        assert_eq!(failure.resident, 9 * GIB);
        assert!(
            failure.evicted.is_empty(),
            "rolled-back evictions must not be published"
        );
        // The failed attempt disturbed nothing.
        assert_eq!(ledger.resident_system(), 9 * GIB);
        let names: Vec<String> = ledger.resident_modules().into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["bravo".to_owned(), "charlie".to_owned()]);
        // The budget still works afterwards.
        assert!(ledger.load("small", 4 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 13 * GIB);
    }

    #[test]
    fn performance_budget_admits_more_and_switching_back_enforces() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Performance, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        assert!(ledger.load("charlie", 8 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 24 * GIB);
        // 32 GB exceeds the 30 GB Performance ceiling: the oldest goes.
        let report = ledger.load("delta", 8 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(ledger.resident_system(), 24 * GIB);
        // Switching back to Standard enforces the 16 GB ceiling.
        let mode = ledger.set_mode(ResourceMode::Standard);
        assert_eq!(mode.mode, ResourceMode::Standard);
        assert_eq!(mode.evicted, vec!["bravo".to_owned()]);
        assert_eq!(mode.resident_system, 16 * GIB);
        assert_eq!(mode.ceiling_system, 16 * GIB);
        let names: Vec<String> = ledger.resident_modules().into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["charlie".to_owned(), "delta".to_owned()]);
    }

    #[test]
    fn on_demand_cycle_restores_headroom() {
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        let report = ledger.load("module", 4 * GIB, 2 * GIB).unwrap();
        assert_eq!(report.resident_system, 4 * GIB);
        assert_eq!(report.resident_accelerator, 2 * GIB);
        assert_eq!(report.headroom_system, 12 * GIB);
        assert_eq!(report.headroom_accelerator, 2 * GIB);
        // Reloading a resident module refreshes it instead of counting twice.
        let report = ledger.load("module", 4 * GIB, 2 * GIB).unwrap();
        assert!(report.evicted.is_empty());
        assert_eq!(ledger.resident_total(), 6 * GIB);
        // Unloading restores the headroom.
        assert!(ledger.unload("module"));
        assert!(!ledger.unload("module"));
        assert_eq!(ledger.resident_total(), 0);
        assert_eq!(ledger.headroom_system(), 16 * GIB);
        assert_eq!(ledger.headroom_accelerator(), 4 * GIB);
    }

    #[test]
    fn zero_footprint_module_loads() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        let report = ledger.load("pure-computation", 0, 0).unwrap();
        assert_eq!(report.resident_system, 0);
        assert_eq!(report.resident_accelerator, 0);
        assert_eq!(ledger.resident_modules().len(), 1);
        // It still participates in the order and can be released.
        assert!(ledger.unload("pure-computation"));
    }

    #[test]
    fn mode_parse_and_label() {
        assert_eq!(ResourceMode::parse("standard"), Some(ResourceMode::Standard));
        assert_eq!(ResourceMode::parse("STANDARD"), Some(ResourceMode::Standard));
        assert_eq!(ResourceMode::parse("  performance "), Some(ResourceMode::Performance));
        assert_eq!(ResourceMode::parse("PERFORMANCE"), Some(ResourceMode::Performance));
        assert_eq!(ResourceMode::parse(" YOLO "), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::parse(""), None);
        assert_eq!(ResourceMode::parse("economy"), None);
        assert_eq!(ResourceMode::parse_strict("standard"), Some(ResourceMode::Standard));
        assert_eq!(ResourceMode::parse_strict("performance"), Some(ResourceMode::Performance));
        assert_eq!(ResourceMode::parse_strict("yolo"), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::parse_strict("YOLO"), None);
        assert_eq!(ResourceMode::parse_strict("Standard"), None);
        assert_eq!(ResourceMode::parse_strict(" yolo "), None);
        assert_eq!(ResourceMode::default(), ResourceMode::Standard);
        assert_eq!(ResourceMode::Standard.label(), "Standard");
        assert_eq!(ResourceMode::Performance.label(), "Performance");
        assert_eq!(ResourceMode::Yolo.label(), "YOLO");
    }

    #[test]
    fn accelerator_budget_enforced_separately() {
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        // 5 GB of accelerator memory exceeds the 4 GB Standard ceiling.
        let failure = ledger.load("gpu-stage", 0, 5 * GIB).unwrap_err();
        assert_eq!(failure.binding, BudgetBinding::Accelerator);
        assert_eq!(failure.ceiling, 4 * GIB);
        assert_eq!(failure.resident, 0);
        // 4 GB fits and leaves the system budget untouched.
        assert!(ledger.load("gpu-stage", 0, 4 * GIB).is_ok());
        assert!(ledger.load("cpu-stage", 16 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert_eq!(ledger.resident_accelerator(), 4 * GIB);
    }

    #[test]
    fn no_accelerator_budget_when_unmeasured() {
        for mode in [ResourceMode::Standard, ResourceMode::Performance] {
            let mut ledger = ResidencyLedger::new(BudgetPolicy::new(mode, capacity(32 * GIB)));
            let failure = ledger.load("gpu-stage", 0, 1 * GIB).unwrap_err();
            assert_eq!(failure.binding, BudgetBinding::Accelerator);
            assert_eq!(failure.ceiling, 0);
        }
    }

    #[test]
    fn capacity_and_reserve_changes_enforce() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        // A smaller measured system evicts down to the new half.
        let report = ledger.set_capacity(capacity(16 * GIB));
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(report.resident_system, 8 * GIB);
        assert_eq!(report.ceiling_system, 8 * GIB);
        // A larger reservation in Performance lowers the ceiling to Standard.
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Performance, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 20 * GIB, 0).is_ok());
        let report = ledger.set_reserve(20 * GIB);
        assert_eq!(report.ceiling_system, 16 * GIB);
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        // Removing the reservation again raises the ceiling; nothing to evict.
        let report = ledger.set_reserve(0);
        assert!(report.evicted.is_empty());
        assert_eq!(report.ceiling_system, 32 * GIB);
    }

    #[test]
    fn saturating_arithmetic_holds_under_extreme_figures() {
        let cap = MemoryCapacity::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        assert_eq!(policy.system_ceiling(), u64::MAX / 2);
        let policy = BudgetPolicy::new(ResourceMode::Performance, cap);
        assert_eq!(policy.system_ceiling(), u64::MAX - DEFAULT_RESERVE_BYTES);
        let half = u64::MAX / 2;
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        assert!(ledger.load("huge", half, 0).is_ok());
        assert_eq!(ledger.resident_system(), half);
        // One byte past half the maximum-width ceiling fails cleanly and
        // leaves the resident module in place.
        let failure = ledger.load("huger", half + 1, 0).unwrap_err();
        assert_eq!(failure.ceiling, half);
        assert_eq!(ledger.resident_system(), half);
    }

    #[test]
    fn measure_reports_platform_memory() {
        let measured = measure();
        assert!(measured.system_total > 0, "platform memory unmeasured");
        assert!(measured.system_available <= measured.system_total);
        // The accelerator figures are the device-local memory the operating
        // system's accelerator report measures: the sum over the accelerators
        // that report any and are not coherent with the system pool. Free
        // VRAM comes only from real measurements (zero when unmeasured, never
        // fabricated from total).
        let report = disc_os_ffi::accel::accelerators();
        let expected_total: u64 = report
            .iter()
            .filter(|accelerator| !accelerator.unified)
            .map(|accelerator| accelerator.device_bytes)
            .sum();
        let expected_available: u64 = report
            .iter()
            .filter(|accelerator| !accelerator.unified)
            .map(|accelerator| accelerator.available_bytes.min(accelerator.device_bytes))
            .sum();
        let expected_coherent =
            !report.is_empty() && report.iter().all(|accelerator| accelerator.unified);
        assert_eq!(measured.accelerator_total, expected_total);
        assert_eq!(measured.accelerator_available, expected_available);
        assert!(measured.accelerator_available <= measured.accelerator_total);
        assert_eq!(measured.unified, expected_coherent);
    }

    #[test]
    fn device_ceiling_enforces_standard_half_performance_reserve_and_yolo_full() {
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 0, 0, false);
        let std_policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        let perf_policy = BudgetPolicy::new(ResourceMode::Performance, cap);
        let yolo_policy = BudgetPolicy::new(ResourceMode::Yolo, cap);

        assert_eq!(std_policy.device_ceiling(8 * GIB), 4 * GIB);
        assert_eq!(perf_policy.device_ceiling(8 * GIB), 6 * GIB);
        assert_eq!(yolo_policy.device_ceiling(8 * GIB), 8 * GIB);

        // Dual 24 GiB workstation: per-device Standard cap is 12 GiB (50%).
        let dual_cap = MemoryCapacity::new(64 * GIB, 32 * GIB, 48 * GIB, 40 * GIB, false);
        assert_eq!(
            BudgetPolicy::new(ResourceMode::Standard, dual_cap).device_ceiling(24 * GIB),
            12 * GIB
        );
        assert_eq!(
            BudgetPolicy::new(ResourceMode::Performance, dual_cap).device_ceiling(24 * GIB),
            22 * GIB
        );
        assert_eq!(
            BudgetPolicy::new(ResourceMode::Yolo, dual_cap).device_ceiling(24 * GIB),
            24 * GIB
        );
        // Zero stays zero.
        assert_eq!(std_policy.device_ceiling(0), 0);
        assert_eq!(yolo_policy.device_ceiling(0), 0);
    }

    #[test]
    fn measure_accelerators_from_never_fabricates_available_and_never_double_counts_unified() {
        use disc_os_ffi::accel::{Accelerator, ComputePreference, Device, Kind, MemoryBacking};
        let make = |kind, device_bytes, available_bytes, shared_bytes, unified| Accelerator {
            dispatch_identity: None,
            headroom_bytes: None,
            backing: if unified {
                MemoryBacking::System
            } else {
                MemoryBacking::Device
            },
            device: Device {
                kind,
                name: "dev".into(),
                path: "path".into(),
            },
            vendor_id: 0,
            device_id: 0,
            device_bytes,
            available_bytes,
            shared_bytes,
            vector_bytes: 0,
            workgroup: (0, 0, 0),
            unified,
            compute: kind == Kind::Gpu,
            preference: ComputePreference::Unspecified,
            ml: None,
        };

        // Discrete GPU with unmeasured free VRAM (available_bytes = 0) MUST
        // report accelerator_available == 0, never fabricated as total.
        let mut cap = MemoryCapacity::new(64 * GIB, 48 * GIB, 0, 0, false);
        measure_accelerators_from(&mut cap, &[make(Kind::Gpu, 24 * GIB, 0, 0, false)]);
        assert_eq!(cap.accelerator_total, 24 * GIB);
        assert_eq!(cap.accelerator_available, 0);
        assert!(!cap.unified);

        // Dual discrete GPUs with real measured free VRAM.
        let mut cap = MemoryCapacity::new(64 * GIB, 48 * GIB, 0, 0, false);
        measure_accelerators_from(
            &mut cap,
            &[
                make(Kind::Gpu, 24 * GIB, 10 * GIB, 0, false),
                make(Kind::Gpu, 24 * GIB, 12 * GIB, 0, false),
            ],
        );
        assert_eq!(cap.accelerator_total, 48 * GIB);
        assert_eq!(cap.accelerator_available, 22 * GIB);
        assert!(!cap.unified);

        // Coherent UMA GPU (e.g. DGX Spark GB10): counted once in system RAM,
        // NOT added to accelerator_total.
        let mut cap = MemoryCapacity::new(128 * GIB, 100 * GIB, 0, 0, false);
        measure_accelerators_from(&mut cap, &[make(Kind::Gpu, 0, 0, 128 * GIB, true)]);
        assert_eq!(cap.accelerator_total, 0);
        assert_eq!(cap.accelerator_available, 0);
        assert!(cap.unified);

        // Hybrid iGPU (unified) + discrete GPU (non-unified): capacity.unified
        // is false and only discrete VRAM enters accelerator_total.
        let mut cap = MemoryCapacity::new(64 * GIB, 48 * GIB, 0, 0, false);
        measure_accelerators_from(
            &mut cap,
            &[
                make(Kind::Gpu, 0, 0, 32 * GIB, true),
                make(Kind::Gpu, 16 * GIB, 12 * GIB, 0, false),
            ],
        );
        assert_eq!(cap.accelerator_total, 16 * GIB);
        assert_eq!(cap.accelerator_available, 12 * GIB);
        assert!(!cap.unified);
    }

    #[test]
    fn refresh_host_capacity_updates_live_accelerator_capacity_without_discarding() {
        let initial = MemoryCapacity::new(32 * GIB, 16 * GIB, 0, 0, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, initial));
        assert_eq!(ledger.status().measured_accelerator_total, 0);
        assert_eq!(ledger.status().accelerator_ceiling, 0);

        let updated = MemoryCapacity::new(32 * GIB, 20 * GIB, 24 * GIB, 18 * GIB, false);
        ledger.refresh_host_capacity(updated);
        let status = ledger.status();
        assert_eq!(status.measured_accelerator_total, 24 * GIB);
        assert_eq!(status.measured_accelerator_available, 18 * GIB);
        assert_eq!(status.accelerator_ceiling, 12 * GIB);
        assert!(!status.unified);
    }

    #[test]
    fn meminfo_parser_handles_real_layout_and_bad_input() {
        let text = "MemTotal:       131760328 kB\n\
                    MemFree:         1234567 kB\n\
                    MemAvailable:    98765432 kB\n\
                    SwapCached:            0 kB\n";
        assert_eq!(
            parse_meminfo(text),
            Some((131760328 * 1024, 98765432 * 1024))
        );
        // A missing figure means unmeasured.
        assert_eq!(parse_meminfo("MemTotal:  1000 kB\n"), None);
        assert_eq!(parse_meminfo("MemAvailable: 1000 kB\n"), None);
        assert_eq!(parse_meminfo(""), None);
        // Malformed values mean unmeasured.
        assert_eq!(parse_meminfo("MemTotal: abc kB\nMemAvailable: 5 kB\n"), None);
        // Whitespace and extra fields are tolerated.
        assert_eq!(
            parse_meminfo("MemAvailable:512 kB\nMemTotal:1024 kB\nHugePages_Total: 0\n"),
            Some((1024 * 1024, 512 * 1024))
        );
    }

    #[test]
    fn status_keeps_host_measured_total_separate_from_configured_ceiling() {
        let host = MemoryCapacity::new(64 * GIB, 40 * GIB, 0, 0, false);
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            host,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(1 * GIB),
        );
        let ledger = ResidencyLedger::new(policy);
        let status = ledger.status();
        assert_eq!(status.measured_system_total, 64 * GIB);
        assert_eq!(status.measured_system_available, 40 * GIB);
        assert_eq!(status.ceiling, Ceiling::Bytes(1 * GIB));
        assert_eq!(status.system_ceiling, 1 * GIB);
        assert_eq!(status.ceiling_source, CeilingSource::Configured);
    }

    #[test]
    fn capture_ring_budget_tracks_mode_and_configured_ceiling() {
        let host = capacity(32 * GIB);
        let default_ring = 256u64 << 20;
        let standard = BudgetPolicy::new(ResourceMode::Standard, host);
        assert_eq!(capture_ring_budget(&standard, default_ring), default_ring);
        let performance = BudgetPolicy::new(ResourceMode::Performance, host);
        assert_eq!(capture_ring_budget(&performance, default_ring), 30 * GIB);
        let capped = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            host,
            DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(4 * 1024 * 1024),
        );
        assert_eq!(capture_ring_budget(&capped, default_ring), 4 * 1024 * 1024);
        let tiny_host = capacity(128 << 20);
        let tiny_standard = BudgetPolicy::new(ResourceMode::Standard, tiny_host);
        assert_eq!(capture_ring_budget(&tiny_standard, default_ring), 64 << 20);
        let restored = BudgetPolicy {
            ceiling: Ceiling::Uncapped,
            ..tiny_standard
        };
        assert_eq!(capture_ring_budget(&restored, default_ring), 64 << 20);
        let yolo = BudgetPolicy::new(ResourceMode::Yolo, tiny_host);
        assert_eq!(capture_ring_budget(&yolo, default_ring), UNBOUNDED_CEILING);
    }

    #[test]
    fn yolo_mode_lifts_all_ceilings_and_runtime_caps_and_standard_restores_half() {
        let _budget_guard = SharedBudgetTestGuard::lock();
        assert_eq!(ResourceMode::parse("yolo"), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::parse("  YOLO "), Some(ResourceMode::Yolo));
        assert_eq!(ResourceMode::Yolo.label(), "YOLO");
        assert_eq!(ResourceMode::Yolo.key(), "yolo");
        assert!(ResourceMode::Yolo.is_yolo());
        assert!(!ResourceMode::Standard.is_yolo());
        assert!(!ResourceMode::Performance.is_yolo());
        assert!(ResourceMode::Standard.rank() < ResourceMode::Performance.rank());
        assert!(ResourceMode::Performance.rank() < ResourceMode::Yolo.rank());

        let host = MemoryCapacity::new(32 * GIB, 20 * GIB, 8 * GIB, 6 * GIB, false);
        // Even with an explicit 1-byte ceiling and 4 GiB reserve configured,
        // YOLO lifts all software memory ceilings and software reserve.
        let yolo_policy = BudgetPolicy::with_ceiling(
            ResourceMode::Yolo,
            host,
            4 * GIB,
            Ceiling::Bytes(1),
        );
        assert_eq!(yolo_policy.system_ceiling(), UNBOUNDED_CEILING);
        assert_eq!(yolo_policy.accelerator_ceiling(), UNBOUNDED_CEILING);
        assert_eq!(yolo_policy.combined_ceiling(), UNBOUNDED_CEILING);
        assert!(!yolo_policy.bounded());
        assert_eq!(yolo_policy.effective_reserve(), 0);
        assert_eq!(yolo_policy.effective_capacity(), host);

        let saved_pe = set_shared_parallel_encodes(None);
        let std_limits = BudgetPolicy::new(ResourceMode::Standard, host).runtime_limits();
        let perf_limits = BudgetPolicy::new(ResourceMode::Performance, host).runtime_limits();
        let yolo_limits = yolo_policy.runtime_limits();
        assert_eq!(std_limits.mode, ResourceMode::Standard);
        assert!(std_limits.queue_memory_capped);
        assert!(!std_limits.software_caps_lifted);
        assert!(!std_limits.accelerators_uncapped);
        assert!(std_limits.io_sync_each_chunk);
        assert_eq!(std_limits.io_chunk_bytes, 1 << 20);
        assert_eq!(
            std_limits.parallel_encodes,
            auto_parallel_encodes(ResourceMode::Standard, host_cpu_cores())
        );
        assert_eq!(
            perf_limits.parallel_encodes,
            auto_parallel_encodes(ResourceMode::Performance, host_cpu_cores())
        );

        assert_eq!(yolo_limits.mode, ResourceMode::Yolo);
        assert!(!yolo_limits.queue_memory_capped);
        assert!(yolo_limits.software_caps_lifted);
        assert!(yolo_limits.accelerators_uncapped);
        assert!(!yolo_limits.io_sync_each_chunk);
        assert_eq!(yolo_limits.io_chunk_bytes, YOLO_DELIVERY_CHUNK_BYTES);
        assert_eq!(yolo_limits.replay_ring_bytes, UNBOUNDED_CEILING);
        assert_eq!(yolo_limits.parallel_encodes, host_cpu_cores());
        assert_eq!(delivery_chunk_bytes(&yolo_policy, 1 << 20), YOLO_DELIVERY_CHUNK_BYTES);

        // Explicit runtime compute.parallel_encodes override is honored without an artificial cap.
        let requested = host_cpu_cores().saturating_add(5);
        set_shared_parallel_encodes(Some(requested));
        assert_eq!(
            BudgetPolicy::new(ResourceMode::Standard, host)
                .runtime_limits()
                .parallel_encodes,
            requested
        );
        set_shared_parallel_encodes(saved_pe);

        // Ledger in YOLO admits workloads exceeding physical RAM & VRAM without eviction,
        // and switching back to Standard immediately restores the 50% cap and evicts LRU.
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Yolo, host));
        let r1 = ledger.load("decode-huge", 28 * GIB, 10 * GIB).unwrap();
        assert!(r1.evicted.is_empty());
        let r2 = ledger.load("upscale-huge", 20 * GIB, 6 * GIB).unwrap();
        assert!(r2.evicted.is_empty());
        assert_eq!(ledger.resident_system(), 48 * GIB);
        assert_eq!(ledger.resident_accelerator(), 16 * GIB);
        assert!(!ledger.status().over_budget);

        let back = ledger.set_mode(ResourceMode::Standard);
        assert_eq!(back.mode, ResourceMode::Standard);
        assert_eq!(back.ceiling_system, 16 * GIB);
        assert_eq!(back.ceiling_accelerator, 4 * GIB);
        assert_eq!(back.evicted, vec!["decode-huge".to_owned(), "upscale-huge".to_owned()]);
        assert_eq!(ledger.resident_total(), 0);
    }

    #[test]
    fn observed_accelerator_usage_seeds_standard_50_percent_ceiling_and_resize_enforces_cap() {
        // Exact audit scenario: 100-unit accelerator budget, 40 units already
        // resident in the process (reported by DXGI), 60 available.
        let cap = MemoryCapacity::new(1000, 900, 100, 60, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        ledger.set_observed_accelerator_usage(40);
        assert_eq!(ledger.external_accelerator_bytes(), 40);
        assert_eq!(ledger.resident_accelerator(), 40);
        assert_eq!(ledger.headroom_accelerator(), 10);

        // Requesting 20 units would bring residency to 60 > 50 -> must fail!
        let err = ledger
            .load("hw_video_decode:h264:1", 0, 20)
            .expect_err("20-unit pool must not breach Standard 50-unit ceiling with 40 already resident");
        assert_eq!(err.binding, BudgetBinding::Accelerator);
        assert_eq!(err.ceiling, 50);
        assert_eq!(err.resident, 40);

        // Requesting 10 units brings residency to exactly 50 <= 50 -> succeeds.
        let rep = ledger.load("hw_video_decode:h264:1", 0, 10).unwrap();
        assert_eq!(rep.resident_accelerator, 50);
        assert_eq!(rep.headroom_accelerator, 0);

        // Resizing the active pool to 15 units must NOT silently pass; must fail cleanly.
        let grow_err = ledger
            .resize("hw_video_decode:h264:1", 0, 15)
            .expect_err("growing pool past 50-unit Standard ceiling must fail");
        assert_eq!(grow_err.binding, BudgetBinding::Accelerator);
        assert_eq!(ledger.resident_accelerator(), 50);

        // Re-observing DXGI total of 50 while 10 is tracked keeps external at 40 (no double-count).
        ledger.set_observed_accelerator_usage(50);
        assert_eq!(ledger.external_accelerator_bytes(), 40);
        assert_eq!(ledger.resident_accelerator(), 50);
    }

    #[test]
    fn merged_host_capacity_preserves_registered_live_adapter_capacity_when_dxcore_reports_zero() {
        let registered = MemoryCapacity::new(32 * GIB, 20 * GIB, 16 * GIB, 14 * GIB, true);
        // Heterogeneous SoC where DXCore sees an NPU with Unknown backing: fresh has (0, 0, false).
        let fresh_unknown = MemoryCapacity::new(32 * GIB, 18 * GIB, 0, 0, false);
        let merged = merged_host_capacity(registered, fresh_unknown);
        assert_eq!(merged.system_available, 18 * GIB);
        assert_eq!(merged.accelerator_total, 16 * GIB);
        assert_eq!(merged.accelerator_available, 14 * GIB);
        assert!(merged.unified);

        // Pure UMA host: fresh has (0, 0, true); keeps unified=true and registered DXGI budget.
        let fresh_uma = MemoryCapacity::new(32 * GIB, 19 * GIB, 0, 0, true);
        let merged_uma = merged_host_capacity(registered, fresh_uma);
        assert_eq!(merged_uma.accelerator_total, 16 * GIB);
        assert_eq!(merged_uma.accelerator_available, 14 * GIB);
        assert!(merged_uma.unified);
    }

    #[test]
    fn ledger_host_delta_reservations_enforce_ceilings_atomically() {
        let cap = MemoryCapacity::new(2000, 1500, 0, 0, false);
        let policy = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            0,
            Ceiling::Bytes(1000),
        );
        let mut ledger = ResidencyLedger::new(policy);
        let id = ledger.reserve_dispatch(&policy, 600, None).unwrap();
        assert_eq!(ledger.dispatch_host_bytes(), 600);
        assert_eq!(ledger.headroom_system(), 400);

        // Growing past the 1000-byte ceiling fails without mutating the lease.
        let err = ledger
            .reserve_host_delta(id, &policy, &policy, 401)
            .unwrap_err();
        assert!(err.contains("host memory ceiling exceeded"), "{err}");
        assert_eq!(ledger.dispatch_host_bytes(), 600);

        // Exact fit succeeds, and concurrent reserve_dispatch sees the grown total.
        ledger
            .reserve_host_delta(id, &policy, &policy, 400)
            .unwrap();
        assert_eq!(ledger.dispatch_host_bytes(), 1000);
        assert_eq!(ledger.headroom_system(), 0);
        assert!(ledger.reserve_dispatch(&policy, 1, None).is_err());

        // Partial release restores headroom immediately.
        ledger.release_host_delta(id, 300);
        assert_eq!(ledger.dispatch_host_bytes(), 700);
        assert_eq!(ledger.headroom_system(), 300);
        ledger.reserve_dispatch(&policy, 300, None).unwrap();
        assert_eq!(ledger.dispatch_host_bytes(), 1000);
    }

    #[test]
    fn local_budget_override_isolates_thread_from_shared_state() {
        let _budget_lock = shared_budget_test_lock();
        let saved = shared_config();
        let tight = BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        };
        apply_shared_config(tight);
        let epoch_before = budget_config_epoch();

        let yolo = BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        };
        {
            let _guard = enter_local_config(yolo);
            // Current thread sees the local YOLO override without mutating shared_config or epoch.
            assert_eq!(shared_config(), tight);
            assert_eq!(budget_config_epoch(), epoch_before);
            assert_eq!(effective_config(), yolo);
            assert_eq!(shared_mode(), ResourceMode::Yolo);
            assert_eq!(shared_system_policy().mode, ResourceMode::Yolo);
            assert_eq!(shared_system_policy().system_ceiling(), UNBOUNDED_CEILING);
            assert_eq!(shared_status().mode, ResourceMode::Yolo);

            // Reservations exceeding the 1024-byte shared ceiling succeed locally under YOLO.
            let _host_lease = reserve_host_memory(8192, 0).expect("local YOLO allows host lease");
            let local_policy = shared_system_policy();
            let _disp_lease = reserve_dispatch(&local_policy, 8192, None)
                .expect("local YOLO allows dispatch lease");
            let _budget_lease = BudgetLease::reserve("local_test", 8192, false)
                .expect("local YOLO allows budget lease");

            // A concurrent thread observes ONLY the untouched process-wide 1024-byte Standard config.
            std::thread::spawn(move || {
                assert_eq!(local_config(), None);
                assert_eq!(shared_config(), tight);
                assert_eq!(effective_config(), tight);
                assert_eq!(shared_mode(), ResourceMode::Standard);
                assert_eq!(budget_config_epoch(), epoch_before);
                assert_eq!(shared_system_policy().mode, ResourceMode::Standard);
                assert_eq!(shared_system_policy().system_ceiling(), 1024);
                assert_eq!(shared_status().mode, ResourceMode::Standard);
                assert!(reserve_host_memory(8192, 0).is_err());
            })
            .join()
            .unwrap();
        }

        // After dropping the guard, this thread returns to process-wide state and epoch never changed.
        assert_eq!(local_config(), None);
        assert_eq!(shared_config(), tight);
        assert_eq!(shared_mode(), ResourceMode::Standard);
        assert_eq!(budget_config_epoch(), epoch_before);

        apply_shared_config(saved);
    }

    #[test]
    fn shared_budget_test_lock_serializes_concurrent_ledger_access_across_threads() {
        use std::sync::{Arc, Barrier};

        let threads = 4usize;
        let rounds = 4usize;
        let barrier = Arc::new(Barrier::new(threads));
        let active_holders = Arc::new(AtomicUsize::new(0));
        let peak_holders = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let barrier = Arc::clone(&barrier);
            let active_holders = Arc::clone(&active_holders);
            let peak_holders = Arc::clone(&peak_holders);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for round in 0..rounds {
                    let _lock = shared_budget_test_lock();
                    struct ActiveHolder<'a>(&'a AtomicUsize);
                    impl Drop for ActiveHolder<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::SeqCst);
                        }
                    }
                    let now = active_holders.fetch_add(1, Ordering::SeqCst) + 1;
                    let _active = ActiveHolder(&active_holders);
                    peak_holders.fetch_max(now, Ordering::SeqCst);
                    assert_eq!(now, 1, "shared_budget_test_lock must never allow overlap");

                    let baseline = shared_status().resident_system;
                    let chunk = 32 * 1024u64;
                    let _local = enter_local_config(BudgetConfig {
                        mode: ResourceMode::Standard,
                        ceiling: Ceiling::Bytes(baseline + chunk),
                        reserve: None,
                    });
                    let scope = format!("test:shared_lock_{tid}_{round}");
                    let lease = BudgetLease::reserve(&scope, chunk, false)
                        .expect("exact-fit reservation must succeed under shared test lock");
                    assert!(
                        BudgetLease::reserve("test:shared_lock_overflow", 1, false).is_err(),
                        "exact-fit reservation must consume remaining headroom"
                    );
                    std::thread::yield_now();
                    drop(lease);
                    assert_eq!(
                        shared_status().resident_system,
                        baseline,
                        "dropping lease under shared lock must restore baseline cleanly"
                    );
                }
            }));
        }

        for handle in handles {
            handle.join().expect("worker thread must succeed");
        }
        assert_eq!(peak_holders.load(Ordering::SeqCst), 1);
        assert_eq!(active_holders.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn shared_budget_test_guard_serializes_config_mutations_and_restores_under_lock() {
        use std::sync::{Arc, Barrier};

        // First establish a known baseline under the lock.
        let baseline_guard = SharedBudgetTestGuard::lock();
        let baseline_cfg = shared_config();
        let baseline_pe = shared_parallel_encodes();
        drop(baseline_guard);

        let threads = 4usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for round in 0..3usize {
                    let _guard = SharedBudgetTestGuard::lock();
                    assert_eq!(
                        shared_config(),
                        baseline_cfg,
                        "prior thread must restore shared_config before releasing lock"
                    );
                    assert_eq!(
                        shared_parallel_encodes(),
                        baseline_pe,
                        "prior thread must restore parallel_encodes before releasing lock"
                    );

                    let custom = BudgetConfig {
                        mode: if (tid + round) % 2 == 0 {
                            ResourceMode::Standard
                        } else {
                            ResourceMode::Yolo
                        },
                        ceiling: Ceiling::Bytes(((tid + 1) * (round + 1) * 64 * 1024) as u64),
                        reserve: Some(0),
                    };
                    let custom_pe = Some(tid + round + 2);
                    let _ = apply_shared_config(custom);
                    let _ = set_shared_parallel_encodes(custom_pe);
                    std::thread::yield_now();

                    assert_eq!(
                        shared_config(),
                        custom,
                        "no concurrent mutator may overwrite shared_config while guard is held"
                    );
                    assert_eq!(
                        shared_parallel_encodes(),
                        custom_pe,
                        "no concurrent mutator may overwrite parallel_encodes while guard is held"
                    );
                }
            }));
        }

        for handle in handles {
            handle.join().expect("guard worker thread must succeed");
        }
        let _verify = SharedBudgetTestGuard::lock();
        assert_eq!(shared_config(), baseline_cfg);
        assert_eq!(shared_parallel_encodes(), baseline_pe);
    }

    #[test]
    fn host_memory_lease_set_recorded_bytes_grows_shrinks_and_releases() {
        let _guard = SharedBudgetTestGuard::lock();
        let base = shared_reserved_host_bytes();
        let mut lease = HostMemoryLease::empty();
        assert_eq!(lease.bytes(), 0);

        // Grow from empty (id == 0).
        lease.set_recorded_bytes(1024);
        assert_eq!(lease.bytes(), 1024);
        assert_eq!(shared_reserved_host_bytes(), base + 1024);

        // Grow in-place without transient double-counting.
        lease.set_recorded_bytes(4096);
        assert_eq!(lease.bytes(), 4096);
        assert_eq!(shared_reserved_host_bytes(), base + 4096);

        // Shrink in-place.
        lease.set_recorded_bytes(512);
        assert_eq!(lease.bytes(), 512);
        assert_eq!(shared_reserved_host_bytes(), base + 512);

        // Setting zero releases the ledger entry cleanly.
        lease.set_recorded_bytes(0);
        assert_eq!(lease.bytes(), 0);
        assert_eq!(shared_reserved_host_bytes(), base);

        // Can record again after releasing.
        lease.set_recorded_bytes(256);
        assert_eq!(lease.bytes(), 256);
        assert_eq!(shared_reserved_host_bytes(), base + 256);
        drop(lease);
        assert_eq!(shared_reserved_host_bytes(), base);
    }
}
