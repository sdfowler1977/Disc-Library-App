//! Choosing and driving the operating system's hardware video decoder.
//!
//! The product enumerates every compatible hardware adapter, queries live
//! operating-system video-memory budgets (`QueryVideoMemoryInfo`), honors the
//! active accelerator policy (`--accelerator`, `JOB_DEVICE`, persisted
//! settings), enforces the active R16 memory budget (Standard 50% of current
//! usable OS budget / Performance up to usable OS budget / YOLO uncapped with
//! unified-memory single-counting), and falls back truthfully to the product's
//! own multicore CPU decoder whenever hardware is disabled, over budget,
//! unsupported for a codec, or declines a stream.
//!
//! Supported hardware decode drivers: H.264 8-bit, HEVC 8-bit/10-bit, and
//! AV1 8-bit/10-bit. Every decision and execution records measured telemetry
//! distinguishing advertised hardware capability from actual execution.

#[path = "hw_decode_av1.rs"]
pub mod av1;
#[path = "hw_decode_hevc.rs"]
pub mod hevc;

pub use av1::HardwareAv1;
pub use hevc::HardwareHevc;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use disc_os_ffi::video_decode::{
    self, BitDepth, BufferKind, DecodeRequest, DecoderBuffer, PixelFormat, PlanarFrame, Planes,
    SurfaceFootprint, VideoCodec,
};

use crate::media_pipeline::h264::{
    ebsp_to_rbsp, parse_pps_rbsp, parse_slice_header, parse_sps_rbsp, DecodedYuvFrame, MmcoOp,
    PpsData, SliceHeader, SpsData,
};
use crate::memory_budget;

/// Which decoder decodes a stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecoderChoice {
    /// The operating system's hardware decoder.
    Hardware,
    /// The product's own decoder.
    Software,
}

/// The decision about a stream, and the reason behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderPlan {
    /// The decoder that will run.
    pub choice: DecoderChoice,
    /// Why that decoder was picked.
    pub reason: String,
}

/// Measured receipt for one video decode execution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeExecutionReceipt {
    /// Codec label (`"h264"`, `"hevc"`, `"av1"`, ...).
    pub codec: String,
    /// Planned decoder (`"hardware"` or `"software"`).
    pub planned_decoder: String,
    /// Actual decoder that produced the output (`"hardware"` or `"software"`).
    pub actual_decoder: String,
    /// Adapter description when hardware executed, or empty for CPU software.
    pub adapter: String,
    /// Adapter LUID when hardware executed, or empty for CPU software.
    pub adapter_luid: String,
    /// Measured frames decoded in this execution.
    pub frames_decoded: u64,
    /// Measured planar frame bytes read back from hardware (0 for CPU software).
    pub bytes_read_back: u64,
    /// Total host staging readback transfers executed (0 for CPU software).
    pub host_transfers: u64,
    /// Truthful host-transfer path (`"staging_readback"` or `"cpu_software"`).
    pub transfer_mode: String,
    /// Driver-aligned / reserved surface pool memory footprint in bytes (0 for CPU software).
    pub surface_pool_bytes: u64,
    /// Measured OS process video-memory residency delta (`QueryVideoMemoryInfo`) in bytes.
    pub measured_residency_bytes: u64,
    /// Live OS process video-memory usage at completion in bytes.
    pub process_video_memory_usage_bytes: u64,
    /// Live OS usable video-memory budget at completion in bytes.
    pub os_video_memory_budget_bytes: u64,
    /// Whether the hardware device used unified/coherent physical memory.
    pub unified_memory: bool,
    /// Measured wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
    /// Explicit fallback reason when hardware was planned/attempted and software ran.
    pub fallback_reason: Option<String>,
}

/// Aggregate measured video decode execution telemetry for the process.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeTelemetrySnapshot {
    /// The most recent measured video decode execution, if any.
    pub last: Option<DecodeExecutionReceipt>,
    /// Most recent hardware-to-software fallback reason, if any.
    pub last_fallback_reason: Option<String>,
    /// Count of decode runs completed on hardware.
    pub sessions_hardware: u64,
    /// Count of decode runs completed in software.
    pub sessions_software: u64,
    /// Total frames decoded on hardware across the process.
    pub total_hardware_frames: u64,
    /// Total frames decoded in software across the process.
    pub total_software_frames: u64,
    /// Total bytes read back from hardware decoder surfaces.
    pub total_bytes_read_back: u64,
}

static TELEMETRY: OnceLock<Mutex<DecodeTelemetrySnapshot>> = OnceLock::new();

thread_local! {
    static SCOPED_EXECUTION_RECEIPTS: std::cell::RefCell<Vec<Option<DecodeExecutionReceipt>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct ReceiptCaptureGuard {
    active: bool,
}

impl ReceiptCaptureGuard {
    fn enter() -> Self {
        SCOPED_EXECUTION_RECEIPTS.with(|stack| {
            stack.borrow_mut().push(None);
        });
        Self { active: true }
    }

    fn finish(mut self) -> Option<DecodeExecutionReceipt> {
        self.active = false;
        SCOPED_EXECUTION_RECEIPTS.with(|stack| stack.borrow_mut().pop().flatten())
    }
}

impl Drop for ReceiptCaptureGuard {
    fn drop(&mut self) {
        if self.active {
            SCOPED_EXECUTION_RECEIPTS.with(|stack| {
                let _ = stack.borrow_mut().pop();
            });
        }
    }
}

fn telemetry_lock() -> &'static Mutex<DecodeTelemetrySnapshot> {
    TELEMETRY.get_or_init(|| Mutex::new(DecodeTelemetrySnapshot::default()))
}

/// Execute `f` while capturing the exact [`DecodeExecutionReceipt`] recorded on
/// the current thread during `f`.
///
/// Concurrent decode executions on other threads cannot overwrite or leak into
/// this capture scope, while process-wide aggregate telemetry continues to
/// record every completed execution. Nested scopes capture independently and
/// unwind cleanly if `f` panics.
pub fn capture_execution_receipt<T, F: FnOnce() -> T>(f: F) -> (T, Option<DecodeExecutionReceipt>) {
    let guard = ReceiptCaptureGuard::enter();
    let result = f();
    let receipt = guard.finish();
    (result, receipt)
}

/// Record a measured video decode execution receipt.
pub fn record_execution(receipt: DecodeExecutionReceipt) {
    SCOPED_EXECUTION_RECEIPTS.with(|stack| {
        if let Some(slot) = stack.borrow_mut().last_mut() {
            *slot = Some(receipt.clone());
        }
    });
    let mut guard = telemetry_lock().lock().unwrap_or_else(|e| e.into_inner());
    if receipt.actual_decoder == "hardware" {
        guard.sessions_hardware = guard.sessions_hardware.saturating_add(1);
        guard.total_hardware_frames = guard
            .total_hardware_frames
            .saturating_add(receipt.frames_decoded);
        guard.total_bytes_read_back = guard
            .total_bytes_read_back
            .saturating_add(receipt.bytes_read_back);
    } else {
        guard.sessions_software = guard.sessions_software.saturating_add(1);
        guard.total_software_frames = guard
            .total_software_frames
            .saturating_add(receipt.frames_decoded);
    }
    if let Some(reason) = &receipt.fallback_reason {
        guard.last_fallback_reason = Some(reason.clone());
    }
    guard.last = Some(receipt);
}

/// Read the current measured video decode execution telemetry snapshot.
pub fn execution_telemetry() -> DecodeTelemetrySnapshot {
    telemetry_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// In-process session accelerator override synced from `accelerator::configure`.
static SESSION_ACCELERATOR: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn session_accelerator_lock() -> &'static Mutex<Option<String>> {
    SESSION_ACCELERATOR.get_or_init(|| Mutex::new(None))
}

/// Sync the active in-process accelerator policy (e.g. `"auto"`, `"cpu"`,
/// `"gpu"`, `"gpu:<luid>"`, `"npu"`, `"dsp"`). Passing `None` clears the
/// in-process override so CLI / persisted settings apply.
pub fn set_session_accelerator(policy: Option<&str>) {
    let mut guard = session_accelerator_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = policy.map(|value| value.trim().to_owned());
}

/// Resolve the active accelerator policy using the same precedence as the
/// compute router: thread-local `JOB_DEVICE`, in-process session setting,
/// CLI `--accelerator` override, then persisted `adv.accelerator` setting.
pub fn active_accelerator_policy() -> String {
    if let Some(job) = disc_os_ffi::compute::JOB_DEVICE.with_borrow(|id| id.clone()) {
        let trimmed = job.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(session) = session_accelerator_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        if !session.is_empty() {
            return session;
        }
    }
    if let Some((_, cli_value)) = crate::overrides::get_cli_override("accelerator") {
        let trimmed = cli_value.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    let persisted = crate::overrides::load_extra_settings().accelerator;
    let trimmed = persisted.trim();
    if trimmed.is_empty() {
        "auto".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum VideoDecodePolicy {
    Disabled(String),
    Enabled { pinned_gpu_luid: Option<String> },
}

fn evaluate_policy(policy: &str) -> VideoDecodePolicy {
    let trimmed = policy.trim();
    let (backend, id) = match trimmed.split_once(':') {
        Some((b, rest)) => (b.trim().to_ascii_lowercase(), Some(rest.trim().to_owned())),
        None => (trimmed.to_ascii_lowercase(), None),
    };
    match backend.as_str() {
        "cpu" => VideoDecodePolicy::Disabled("CPU requested".to_owned()),
        "dsp" => VideoDecodePolicy::Disabled(
            "DSP requested; GPU hardware video decoder disabled".to_owned(),
        ),
        "npu" if id.as_ref().is_some_and(|s| !s.is_empty()) => VideoDecodePolicy::Disabled(
            "Pinned NPU requested; GPU hardware video decoder disabled".to_owned(),
        ),
        "gpu" => VideoDecodePolicy::Enabled {
            pinned_gpu_luid: id.filter(|s| !s.is_empty()),
        },
        "" | "auto" | "npu" => VideoDecodePolicy::Enabled {
            pinned_gpu_luid: None,
        },
        _ => VideoDecodePolicy::Disabled(format!(
            "unrecognized accelerator policy {trimmed:?}; using software decoder"
        )),
    }
}

fn hardware_decode_disabled_reason(codec: Option<VideoCodec>) -> Option<String> {
    let cfg = crate::media_pipeline::hardware_decode::hardware_decode_config();
    if !cfg.enabled {
        return Some("Hardware video decode disabled by runtime configuration".to_owned());
    }
    if codec == Some(VideoCodec::Av1) && !cfg.av1_enabled {
        return Some("Hardware AV1 video decode disabled by runtime configuration".to_owned());
    }
    None
}

/// If hardware video decoding is disabled by `policy` or runtime
/// `HardwareDecodeConfig` (for example `--no-hw-decode` or
/// `hardware_decode.enabled = false`), returns the explicit reason without
/// probing Direct3D 11.
pub fn disabled_reason_for(policy: &str) -> Option<String> {
    match evaluate_policy(policy) {
        VideoDecodePolicy::Disabled(reason) => Some(reason),
        VideoDecodePolicy::Enabled { .. } => hardware_decode_disabled_reason(None),
    }
}

/// If hardware video decoding is currently disabled by the active accelerator
/// policy (`--accelerator cpu`, etc.), returns the reason without probing D3D11.
pub fn disabled_reason() -> Option<String> {
    disabled_reason_for(&active_accelerator_policy())
}

/// Extract a pinned GPU adapter LUID when the active policy is `"gpu:<luid>"`.
pub fn pinned_gpu_luid_for(policy: &str) -> Option<String> {
    match evaluate_policy(policy) {
        VideoDecodePolicy::Enabled { pinned_gpu_luid } => pinned_gpu_luid,
        VideoDecodePolicy::Disabled(_) => None,
    }
}

/// Whether the product has an implemented hardware bitstream-to-accelerator
/// decode driver for `(codec, bit_depth)`.
///
/// Only codecs with a genuine live hardware decode path may be reported as
/// `"hardware"` in `plan()` (R5 / R20 truthfulness).
pub fn is_codec_implemented(codec: VideoCodec, bit_depth: BitDepth) -> bool {
    matches!(
        (codec, bit_depth),
        (VideoCodec::H264, BitDepth::Eight)
            | (VideoCodec::Hevc, BitDepth::Eight)
            | (VideoCodec::Hevc, BitDepth::Ten)
            | (VideoCodec::Av1, BitDepth::Eight)
            | (VideoCodec::Av1, BitDepth::Ten)
    )
}

/// What the operating system offers for hardware video decoding on the default
/// adapter.
pub fn capabilities() -> &'static video_decode::Capabilities {
    static CACHED: OnceLock<video_decode::Capabilities> = OnceLock::new();
    CACHED.get_or_init(video_decode::probe)
}

/// Every compatible hardware adapter discovered on the host and its video
/// decoder profiles and initial OS video-memory budget.
///
/// Automatic policy schedules across every adapter in this list so supported
/// codecs on secondary GPUs (e.g., an iGPU QuickSync or discrete media engine)
/// are used by default without requiring manual opt-in (R20).
pub fn all_capabilities() -> &'static [video_decode::Capabilities] {
    static ALL: OnceLock<Vec<video_decode::Capabilities>> = OnceLock::new();
    ALL.get_or_init(video_decode::enumerate_adapters)
}

/// What the operating system offers for hardware video decoding on the adapter
/// selected by `pinned_luid` (or the default adapter when `None`).
///
/// Results are cached per LUID because installed hardware adapters do not
/// change while the process runs; live OS video-memory budgets are refreshed
/// dynamically via `video_decode::query_adapter_memory` on each budget check.
pub fn capabilities_for(pinned_luid: Option<&str>) -> video_decode::Capabilities {
    use std::collections::HashMap;
    static BY_LUID: OnceLock<Mutex<HashMap<String, video_decode::Capabilities>>> = OnceLock::new();
    match pinned_luid {
        None => {
            if let Some(first) = all_capabilities().first() {
                first.clone()
            } else {
                capabilities().clone()
            }
        }
        Some(luid) => {
            let key = luid.trim().to_ascii_lowercase();
            if let Some(found) = all_capabilities()
                .iter()
                .find(|c| c.adapter_luid.eq_ignore_ascii_case(&key))
            {
                return found.clone();
            }
            let cache = BY_LUID.get_or_init(|| Mutex::new(HashMap::new()));
            if let Some(existing) = cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .cloned()
            {
                return existing;
            }
            let caps = video_decode::probe_adapter(Some(&key));
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key, caps.clone());
            caps
        }
    }
}

/// Select the best compatible hardware adapter for `(codec, bit_depth)` under
/// `policy`.
///
/// When `policy` pins a specific GPU LUID (`gpu:<luid>`), only that adapter is
/// considered. Under automatic policy (`auto` / `gpu`), every enumerated
/// hardware adapter is examined and the compatible adapter with the largest
/// live OS video-memory headroom is chosen without requiring user opt-in.
pub fn select_adapter_for_policy(
    codec: VideoCodec,
    bit_depth: BitDepth,
    policy: &str,
) -> Option<video_decode::Capabilities> {
    let pinned_luid = match evaluate_policy(policy) {
        VideoDecodePolicy::Disabled(_) => return None,
        VideoDecodePolicy::Enabled { pinned_gpu_luid } => pinned_gpu_luid,
    };
    if hardware_decode_disabled_reason(Some(codec)).is_some() {
        return None;
    }
    if let Some(luid) = pinned_luid {
        let caps = capabilities_for(Some(&luid));
        return (caps.available && caps.profiles.iter().any(|p| p.carries(codec, bit_depth)))
            .then_some(caps);
    }

    let candidates: Vec<&video_decode::Capabilities> = all_capabilities()
        .iter()
        .filter(|caps| caps.available && caps.profiles.iter().any(|p| p.carries(codec, bit_depth)))
        .collect();
    if candidates.is_empty() {
        let default_caps = capabilities();
        return (default_caps.available
            && default_caps
                .profiles
                .iter()
                .any(|p| p.carries(codec, bit_depth)))
        .then(|| default_caps.clone());
    }
    if candidates.len() == 1 {
        return Some(candidates[0].clone());
    }
    // Prefer the compatible adapter with the largest live OS video-memory headroom.
    let mut best: Option<(u64, &video_decode::Capabilities)> = None;
    for caps in candidates {
        let luid = (!caps.adapter_luid.is_empty()).then_some(caps.adapter_luid.as_str());
        let mem = video_decode::query_adapter_memory(luid).unwrap_or(caps.video_memory);
        let headroom = mem.usable_available_bytes(
            caps.dedicated_video_memory,
            caps.shared_system_memory,
            caps.unified_memory,
        );
        if best.as_ref().map_or(true, |(top, _)| headroom > *top) {
            best = Some((headroom, caps));
        }
    }
    best.map(|(_, caps)| caps.clone())
}

/// Pick the decoder for a stream under the active accelerator policy.
///
/// Respects `--accelerator cpu` (and any non-GPU explicit disable) without
/// probing graphics APIs, searches every compatible hardware adapter under
/// automatic policy, checks whether an adapter offers a matching profile and
/// pixel format, and selects `DecoderChoice::Hardware` for every implemented
/// hardware decode driver.
pub fn plan(codec: VideoCodec, bit_depth: BitDepth) -> DecoderPlan {
    plan_for_policy(codec, bit_depth, &active_accelerator_policy())
}

/// Pick the decoder for a stream under an explicit accelerator policy string.
pub fn plan_for_policy(codec: VideoCodec, bit_depth: BitDepth, policy: &str) -> DecoderPlan {
    let pinned_luid = match evaluate_policy(policy) {
        VideoDecodePolicy::Disabled(reason) => {
            return DecoderPlan {
                choice: DecoderChoice::Software,
                reason,
            };
        }
        VideoDecodePolicy::Enabled { pinned_gpu_luid } => pinned_gpu_luid,
    };
    if let Some(reason) = hardware_decode_disabled_reason(Some(codec)) {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason,
        };
    }

    if !is_codec_implemented(codec, bit_depth) {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason: format!(
                "{} {} bit hardware decode driver is not implemented; using software decoder",
                codec.label(),
                bit_depth.bits()
            ),
        };
    }

    if let Some(selected) = select_adapter_for_policy(codec, bit_depth, policy) {
        return DecoderPlan {
            choice: DecoderChoice::Hardware,
            reason: format!(
                "{} decodes {} {} bit pictures",
                selected.adapter,
                codec.label(),
                bit_depth.bits()
            ),
        };
    }

    let fallback_caps = capabilities_for(pinned_luid.as_deref());
    if !fallback_caps.available && all_capabilities().iter().all(|c| !c.available) {
        return DecoderPlan {
            choice: DecoderChoice::Software,
            reason: fallback_caps.reason,
        };
    }

    DecoderPlan {
        choice: DecoderChoice::Software,
        reason: format!(
            "no compatible adapter offers a {} {} bit decoder profile",
            codec.label(),
            bit_depth.bits()
        ),
    }
}

/// RAII reservation of decoder surface pool memory in the process R16 ledger.
pub(crate) struct BudgetReservation {
    pub(crate) module_name: String,
    pub(crate) host_frame_bytes: u64,
    pub(crate) surface_pool_bytes: u64,
    pub(crate) max_pool_bytes: Option<u64>,
    pub(crate) adapter_luid: Option<String>,
    pub(crate) usable_budget_bytes: u64,
    pub(crate) unified_memory: bool,
}

impl Drop for BudgetReservation {
    fn drop(&mut self) {
        let _ = memory_budget::unload_shared(&self.module_name);
    }
}

static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Compute the maximum new GPU allocation allowed under `mode` given the live
/// OS video-memory budget, current process GPU residency, and OS-reported
/// available headroom (`IDXGIAdapter3::QueryVideoMemoryInfo`).
///
/// - **Standard**: total process residency (`current_usage + request`) must
///   stay within 50% of `usable_budget`, and within `usable_available`.
///   Remaining headroom is `min(usable_available, (usable_budget / 2).saturating_sub(current_usage))`.
/// - **Performance**: may consume up to `usable_available` while preserving
///   OS/driver budget safety.
/// - **YOLO**: software budget caps are lifted (`u64::MAX`).
pub fn live_os_budget_headroom(
    mode: memory_budget::ResourceMode,
    usable_budget: u64,
    current_usage: u64,
    usable_available: u64,
) -> u64 {
    match mode {
        memory_budget::ResourceMode::Standard => {
            let standard_ceiling = usable_budget / 2;
            let standard_remaining = standard_ceiling.saturating_sub(current_usage);
            usable_available.min(standard_remaining)
        }
        memory_budget::ResourceMode::Performance => usable_available,
        memory_budget::ResourceMode::Yolo => u64::MAX,
    }
}

/// Reserve surface pool memory against the live OS video-memory budget
/// (`IDXGIAdapter3::QueryVideoMemoryInfo`) and the process R16 residency ledger.
pub(crate) fn reserve_surface_budget(
    request: &DecodeRequest,
    caps: &video_decode::Capabilities,
) -> Result<BudgetReservation, String> {
    let luid = (!caps.adapter_luid.is_empty()).then_some(caps.adapter_luid.as_str());
    let live_mem = video_decode::query_adapter_memory(luid).unwrap_or(caps.video_memory);
    let usable_budget = live_mem.usable_budget_bytes(
        caps.dedicated_video_memory,
        caps.shared_system_memory,
        caps.unified_memory,
    );
    let usable_available = live_mem.usable_available_bytes(
        caps.dedicated_video_memory,
        caps.shared_system_memory,
        caps.unified_memory,
    );
    let current_usage = live_mem.usable_current_usage_bytes();

    // Register current OS usable video-memory budget, available headroom, and
    // live DXGI process residency so the shared R16 ledger accounts for
    // already-resident process GPU memory without double-counting tracked pools.
    memory_budget::register_shared_accelerator_usage(
        usable_budget,
        usable_available,
        current_usage,
        caps.unified_memory,
    );

    // Account for driver pitch/tile/64 KiB surface alignment granularity.
    let pool_bytes = request.aligned_surface_pool_bytes(None);
    let host_frame_bytes = request.single_surface_bytes();

    // Enforce live OS video-memory budget headroom in Standard and Performance
    // modes (Microsoft QueryVideoMemoryInfo contract); YOLO lifts software caps.
    let active_policy = memory_budget::shared_policy();
    let os_limit_opt = if !active_policy.mode.is_yolo()
        && live_mem.live_os_budget
        && usable_budget > 0
    {
        let os_limit = live_os_budget_headroom(
            active_policy.mode,
            usable_budget,
            current_usage,
            usable_available,
        );
        if pool_bytes > os_limit {
            let mode = active_policy.mode.label();
            let ceiling = match active_policy.mode {
                memory_budget::ResourceMode::Standard => usable_budget / 2,
                memory_budget::ResourceMode::Performance => usable_budget,
                memory_budget::ResourceMode::Yolo => u64::MAX,
            };
            return Err(format!(
                "hardware video decoder surface pool ({pool_bytes} aligned bytes) exceeds {mode} live OS video-memory budget headroom ({os_limit} bytes remaining under {ceiling} byte ceiling of {usable_budget} byte OS budget, {current_usage} bytes currently resident)"
            ));
        }
        Some(os_limit)
    } else {
        None
    };

    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let module_name = format!("hw_video_decode:{}:{seq}", request.codec.label());
    match memory_budget::load_shared(&module_name, host_frame_bytes, pool_bytes) {
        Ok(_) => {
            let max_pool_bytes = if active_policy.mode.is_yolo() {
                None
            } else {
                let ledger_ceiling = if caps.unified_memory {
                    active_policy
                        .system_ceiling()
                        .saturating_sub(host_frame_bytes)
                } else {
                    active_policy.accelerator_ceiling()
                };
                Some(match os_limit_opt {
                    Some(os_limit) => os_limit.min(ledger_ceiling),
                    None => ledger_ceiling,
                })
            };
            Ok(BudgetReservation {
                module_name,
                host_frame_bytes,
                surface_pool_bytes: pool_bytes,
                max_pool_bytes,
                adapter_luid: luid.map(str::to_owned),
                usable_budget_bytes: usable_budget,
                unified_memory: caps.unified_memory,
            })
        }
        Err(failure) => {
            let mode = active_policy.mode.label();
            let requested = failure
                .system_bytes
                .saturating_add(failure.accelerator_bytes);
            Err(format!(
                "hardware video decoder surface pool ({requested} bytes) exceeds {mode} memory budget (ceiling {} bytes)",
                failure.ceiling
            ))
        }
    }
}

/// Update an active R16 ledger reservation when live driver row-pitch or OS
/// `QueryVideoMemoryInfo` residency exceeds the pre-open aligned estimate, or
/// when live process residency exceeds the active Standard 50% / Performance
/// OS video-memory ceiling.
pub(crate) fn update_surface_budget(
    reservation: &mut BudgetReservation,
    measured_bytes: u64,
) -> Result<(), String> {
    let live_mem = video_decode::query_adapter_memory(reservation.adapter_luid.as_deref());
    update_surface_budget_with_live_memory(reservation, measured_bytes, live_mem)
}

pub(crate) fn update_surface_budget_with_live_memory(
    reservation: &mut BudgetReservation,
    measured_bytes: u64,
    live_mem: Option<video_decode::VideoMemoryBudget>,
) -> Result<(), String> {
    let active_policy = memory_budget::shared_policy();
    if let Some(live) = live_mem {
        if live.live_os_budget {
            let live_budget = live.usable_budget_bytes(
                reservation.usable_budget_bytes,
                reservation.usable_budget_bytes,
                reservation.unified_memory,
            );
            let effective_budget = if live_budget > 0 {
                reservation.usable_budget_bytes = live_budget;
                live_budget
            } else {
                reservation.usable_budget_bytes
            };
            let current_usage = live.usable_current_usage_bytes();
            let live_available = live.usable_available_bytes(
                effective_budget,
                effective_budget,
                reservation.unified_memory,
            );
            memory_budget::register_shared_accelerator_usage(
                effective_budget,
                live_available,
                current_usage,
                reservation.unified_memory,
            );
            if effective_budget > 0 && !active_policy.mode.is_yolo() {
                match active_policy.mode {
                    memory_budget::ResourceMode::Standard => {
                        let ceiling = effective_budget / 2;
                        if current_usage > ceiling {
                            return Err(format!(
                                "measured hardware video decoder process residency ({current_usage} bytes) exceeds Standard 50% live OS video-memory ceiling ({ceiling} bytes)"
                            ));
                        }
                    }
                    memory_budget::ResourceMode::Performance => {
                        if current_usage > effective_budget {
                            return Err(format!(
                                "measured hardware video decoder process residency ({current_usage} bytes) exceeds Performance live OS video-memory budget ({effective_budget} bytes)"
                            ));
                        }
                    }
                    memory_budget::ResourceMode::Yolo => {}
                }
            }
        }
    }
    let target_bytes = measured_bytes.max(reservation.surface_pool_bytes);
    if target_bytes == reservation.surface_pool_bytes && active_policy.mode.is_yolo() {
        return Ok(());
    }
    match memory_budget::resize_shared(
        &reservation.module_name,
        reservation.host_frame_bytes,
        target_bytes,
    ) {
        Ok(_) => {
            reservation.surface_pool_bytes = target_bytes;
            Ok(())
        }
        Err(failure) => {
            let mode = memory_budget::shared_policy().mode.label();
            Err(format!(
                "measured hardware video decoder residency ({target_bytes} bytes) exceeds {mode} memory budget (ceiling {} bytes)",
                failure.ceiling
            ))
        }
    }
}

/// A reference picture retained in the hardware decoder's DPB.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Reference {
    /// The frame number of the picture.
    frame_num: i32,
    /// The long-term frame index when marked as long-term reference.
    long_term_idx: Option<u32>,
    /// The picture order count of the picture.
    poc: i32,
    /// Top field order count.
    top_poc: i32,
    /// Bottom field order count.
    bottom_poc: i32,
    /// The texture array slice index holding this reference picture.
    surface: u8,
}

/// The picture order counters carried between pictures.
#[derive(Clone, Copy, Debug, Default)]
struct PictureOrder {
    msb: i32,
    lsb: i32,
    frame_num: i32,
    frame_num_offset: i32,
}

/// One parsed slice of an access unit with its parameter sets.
struct Slice {
    sh: SliceHeader,
    sps: SpsData,
    pps: PpsData,
}

/// The hardware decoder for H.264 streams.
///
/// The decoder tracks DPB references and picture order counts in lockstep with
/// the product's own software H.264 decoder, reserves surface pool memory under
/// the active R16 budget, honors `--accelerator cpu`, handles mid-stream SPS
/// reconfiguration, and mutates decoder state only after a frame decode succeeds.
pub struct HardwareH264 {
    decoder: Option<video_decode::Decoder>,
    budget: Option<BudgetReservation>,
    surfaces: u32,
    next_surface_hint: u32,
    nal_length_size: usize,
    sps_list: Vec<Option<SpsData>>,
    pps_list: Vec<Option<PpsData>>,
    active_sps_id: usize,
    dpb: Vec<Reference>,
    feedback_number: u32,
    order: PictureOrder,
    width: usize,
    height: usize,
    frames_decoded: u64,
    bytes_read_back: u64,
    host_transfers: u64,
}

impl HardwareH264 {
    /// Start a hardware decoder for an H.264 stream.
    pub fn new() -> Self {
        HardwareH264 {
            decoder: None,
            budget: None,
            surfaces: 0,
            next_surface_hint: 0,
            nal_length_size: 4,
            sps_list: vec![None; 32],
            pps_list: vec![None; 256],
            active_sps_id: 0,
            dpb: Vec::new(),
            feedback_number: 0,
            order: PictureOrder::default(),
            width: 0,
            height: 0,
            frames_decoded: 0,
            bytes_read_back: 0,
            host_transfers: 0,
        }
    }

    /// Start a hardware decoder and read the parameter sets from an `avcC` record.
    pub fn from_avcc(avcc: &[u8]) -> Result<Self, String> {
        let mut decoder = HardwareH264::new();
        if avcc.len() < 7 {
            return Err("the stream record is too short".into());
        }
        decoder.nal_length_size = usize::from(avcc[4] & 0x03) + 1;
        let number_of_sps = usize::from(avcc[5] & 0x1F);
        let mut position = 6usize;
        for _ in 0..number_of_sps {
            if position + 2 > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            let length = u16::from_be_bytes([avcc[position], avcc[position + 1]]) as usize;
            position += 2;
            if position + length > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            decoder.ingest_sps(&avcc[position..position + length])?;
            position += length;
        }
        if position >= avcc.len() {
            return Err("the stream record holds no picture parameters".into());
        }
        let number_of_pps = usize::from(avcc[position]);
        position += 1;
        for _ in 0..number_of_pps {
            if position + 2 > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            let length = u16::from_be_bytes([avcc[position], avcc[position + 1]]) as usize;
            position += 2;
            if position + length > avcc.len() {
                return Err("the stream record is truncated".into());
            }
            decoder.ingest_pps(&avcc[position..position + length])?;
            position += length;
        }
        Ok(decoder)
    }

    /// Whether a hardware decoder session is currently open.
    pub fn is_open(&self) -> bool {
        self.decoder.is_some()
    }

    /// The visible width of the pictures the decoder produces.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The visible height of the pictures the decoder produces.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Adapter name reported by the currently open hardware session.
    pub fn adapter(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter())
    }

    /// Adapter LUID reported by the currently open hardware session.
    pub fn adapter_luid(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter_luid())
    }

    /// Whether the currently open hardware session uses unified memory.
    pub fn unified_memory(&self) -> bool {
        self.decoder
            .as_ref()
            .is_some_and(|dec| dec.unified_memory())
    }

    /// Total frames successfully decoded by this hardware session.
    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    /// Total planar bytes read back by this hardware session.
    pub fn bytes_read_back(&self) -> u64 {
        self.bytes_read_back
    }

    /// Total staging readback transfers performed by this hardware session.
    pub fn host_transfers(&self) -> u64 {
        self.host_transfers
    }

    /// Nominal, driver-aligned, and OS-measured residency footprint of this session.
    pub fn surface_footprint(&self) -> SurfaceFootprint {
        self.decoder
            .as_ref()
            .map_or_else(SurfaceFootprint::default, |dec| dec.surface_footprint())
    }

    /// Surface pool + staging memory footprint currently reserved by this session.
    pub fn surface_pool_bytes(&self) -> u64 {
        self.budget.as_ref().map_or(0, |b| b.surface_pool_bytes)
    }

    /// Decode one access unit with the operating system's hardware decoder.
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<Option<DecodedYuvFrame>, String> {
        let nals = split_sample(sample, self.nal_length_size);
        if nals.is_empty() {
            return Err("the access unit holds no data".into());
        }
        let mut slice_nals = Vec::new();
        for &nal in &nals {
            if nal.is_empty() {
                continue;
            }
            match nal[0] & 0x1F {
                7 => self.ingest_sps(nal)?,
                8 => self.ingest_pps(nal)?,
                1 | 5 => slice_nals.push(nal),
                _ => {}
            }
        }
        if slice_nals.is_empty() {
            return Ok(None);
        }

        // Parse every slice header up front so IntraPicFlag reflects all slices
        // and no state mutates if any slice is malformed or unsupported.
        let mut parsed_slices = Vec::with_capacity(slice_nals.len());
        for (idx, &nal) in slice_nals.iter().enumerate() {
            let slice = self.slice_of(nal)?;
            if idx == 0 {
                if slice.sh.first_mb != 0 {
                    return Err("the access unit starts with a slice that is not a picture".into());
                }
            } else if slice.sh.first_mb == 0 {
                return Err("the access unit holds more than one picture".into());
            }
            parsed_slices.push(slice);
        }

        let first = &parsed_slices[0];
        let all_slices_intra = parsed_slices
            .iter()
            .all(|s| matches!(s.sh.slice_type % 5, 2 | 4));
        let first_sps = first.sps.clone();
        let first_pps = first.pps.clone();
        let first_sh = first.sh.clone();

        let mut bitstream = Vec::new();
        let mut slice_places: Vec<(u32, u32)> = Vec::with_capacity(slice_nals.len());
        for &nal in &slice_nals {
            let start = bitstream.len() as u32;
            bitstream.extend_from_slice(&[0, 0, 1]);
            bitstream.extend_from_slice(nal);
            slice_places.push((start, bitstream.len() as u32 - start));
        }

        // Pad compressed bitstream to a 128-byte boundary as required by DXVA.
        let padding = (128 - bitstream.len() % 128) % 128;
        if padding > 0 {
            bitstream.extend(std::iter::repeat(0u8).take(padding));
            if let Some(last) = slice_places.last_mut() {
                last.1 += padding as u32;
            }
        }

        // Open or reconfigure session to match this picture's active SPS and bitstream size.
        self.open_session_for(&first_sps, bitstream.len(), first_sh.is_idr)?;

        // Compute POC and target surface without mutating state until decode succeeds.
        let mut next_order = self.order;
        let (poc, top_poc, bottom_poc) = compute_poc(&mut next_order, &first_sh, &first_sps);
        let active_dpb: &[Reference] = if first_sh.is_idr { &[] } else { &self.dpb };
        let place = self.next_surface(active_dpb)?;
        let next_feedback = self.feedback_number.wrapping_add(1).max(1);

        let parameters = picture_parameters(
            &first_sh,
            &first_sps,
            &first_pps,
            top_poc,
            bottom_poc,
            place,
            active_dpb,
            all_slices_intra,
            next_feedback,
        );
        let qmatrix = qmatrix_buffer(&first_pps);

        let mut slice_control = Vec::with_capacity(slice_places.len() * 10);
        for &(location, length) in &slice_places {
            slice_control.extend_from_slice(&slice_control_entry(location, length));
        }

        let total_mbs = (first_sps.mb_w * first_sps.frame_mb_h) as u32;
        let Some(decoder) = self.decoder.as_mut() else {
            return Err("the hardware decoder is not open".into());
        };
        let buffers = [
            DecoderBuffer::new(BufferKind::PictureParameters, &parameters),
            DecoderBuffer::new(BufferKind::InverseQuantizationMatrix, &qmatrix),
            DecoderBuffer::with_mbs(BufferKind::Bitstream, &bitstream, total_mbs),
            DecoderBuffer::with_mbs(BufferKind::SliceControl, &slice_control, total_mbs),
        ];
        let frame = decoder.decode(u32::from(place), &buffers)?;
        let footprint = decoder.surface_footprint();
        if let Some(ref mut reservation) = self.budget {
            if let Err(err) =
                update_surface_budget(reservation, footprint.effective_reserved_bytes())
            {
                self.release_session();
                return Err(err);
            }
        }
        let picture = to_yuv_frame(&frame)?;

        // Commit state strictly after hardware decode and planar conversion succeed.
        self.order = next_order;
        self.feedback_number = next_feedback;
        if self.surfaces > 0 {
            self.next_surface_hint = (u32::from(place) + 1) % self.surfaces;
        }
        self.store_in_dpb(&first_sh, &first_sps, poc, top_poc, bottom_poc, place);
        self.width = picture.width;
        self.height = picture.height;
        self.frames_decoded = self.frames_decoded.saturating_add(1);
        self.bytes_read_back = self.bytes_read_back.saturating_add(frame.byte_len() as u64);
        self.host_transfers = self.host_transfers.saturating_add(1);
        Ok(Some(picture))
    }

    /// Read a sequence parameter set.
    fn ingest_sps(&mut self, nal: &[u8]) -> Result<(), String> {
        let rbsp = ebsp_to_rbsp(nal);
        let sps = parse_sps_rbsp(&rbsp)?;
        let sps_id = sps.sps_id;
        self.width = sps.width;
        self.height = sps.height;
        self.active_sps_id = sps_id;
        self.sps_list[sps_id] = Some(sps);
        Ok(())
    }

    /// Read a picture parameter set.
    fn ingest_pps(&mut self, nal: &[u8]) -> Result<(), String> {
        let rbsp = ebsp_to_rbsp(nal);
        let pps = parse_pps_rbsp(&rbsp, &self.sps_list)?;
        let pps_id = pps.pps_id;
        self.pps_list[pps_id] = Some(pps);
        Ok(())
    }

    fn release_session(&mut self) {
        self.decoder = None;
        self.budget = None;
        self.dpb.clear();
        self.surfaces = 0;
        self.next_surface_hint = 0;
    }

    /// Open or reconfigure the decoder session to match `sps`.
    fn open_session_for(
        &mut self,
        sps: &SpsData,
        min_bitstream_bytes: usize,
        allow_bitstream_reopen: bool,
    ) -> Result<(), String> {
        if !sps.frame_mbs_only {
            return Err("the hardware decoder does not take field pictures".into());
        }
        if sps.chroma_format_idc != 1 {
            return Err(format!(
                "the hardware decoder requires 4:2:0 chroma (got chroma_format_idc={})",
                sps.chroma_format_idc
            ));
        }
        if sps.bit_depth_luma != 8 || sps.bit_depth_chroma != 8 {
            return Err(format!(
                "the hardware decoder requires 8-bit H.264 samples (got {}/{})",
                sps.bit_depth_luma, sps.bit_depth_chroma
            ));
        }

        // Honor active accelerator policy (`--accelerator cpu`, `JOB_DEVICE`, etc.).
        let policy = active_accelerator_policy();
        let dec_plan = plan_for_policy(VideoCodec::H264, BitDepth::Eight, &policy);
        if dec_plan.choice != DecoderChoice::Hardware {
            return Err(dec_plan.reason);
        }

        // Allocate enough surfaces for active DPB references plus current
        // picture and one safety slot (`clamp(1, 16) + 2 = up to 18`). The
        // driver may raise the pool further via `MinRenderTargetBuffers`,
        // bounded by the adapter's capabilities and active memory budget.
        let needed_surfaces = sps.max_num_ref_frames.clamp(1, 16) as u32 + 2;
        let coded_width = (sps.mb_w * 16) as u32;
        let coded_height = (sps.frame_mb_h * 16) as u32;
        let crop = video_decode::CropRect {
            left: sps.crop_x as u32,
            top: sps.crop_y as u32,
            width: sps.width as u32,
            height: sps.height as u32,
        };

        if let Some(existing) = &self.decoder {
            let req = existing.request();
            let (surf_w, surf_h) = existing.surface_dimensions();
            let surf_bs_cap = u64::from(surf_w)
                .saturating_mul(u64::from(surf_h))
                .saturating_mul(3)
                / 2;
            let bitstream_fits =
                !allow_bitstream_reopen || (min_bitstream_bytes as u64) <= surf_bs_cap;
            if req.coded_width == coded_width
                && req.coded_height == coded_height
                && req.crop == crop
                && self.surfaces >= needed_surfaces
                && bitstream_fits
            {
                return Ok(());
            }
            // Mid-stream SPS geometry/reference change: release old session & budget.
            self.release_session();
        }

        let request = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width,
            coded_height,
            crop,
            surface_count: needed_surfaces,
        };
        request.validate()?;

        let selected_caps = select_adapter_for_policy(VideoCodec::H264, BitDepth::Eight, &policy)
            .ok_or_else(|| {
            "no compatible hardware adapter supports H.264 8-bit decode".to_owned()
        })?;
        let target_luid =
            (!selected_caps.adapter_luid.is_empty()).then_some(selected_caps.adapter_luid.as_str());
        let mut reservation = reserve_surface_budget(&request, &selected_caps)?;

        let decoder = video_decode::Decoder::open_on_adapter_with_options(
            &request,
            target_luid,
            min_bitstream_bytes,
            reservation.max_pool_bytes,
        )?;
        let actual_surfaces = decoder.surface_count();
        let footprint = decoder.surface_footprint();
        let effective_bytes = footprint.effective_reserved_bytes();
        if let Err(err) = update_surface_budget(&mut reservation, effective_bytes) {
            drop(decoder);
            drop(reservation);
            return Err(err);
        }

        self.surfaces = actual_surfaces;
        self.next_surface_hint = 0;
        self.decoder = Some(decoder);
        self.budget = Some(reservation);
        Ok(())
    }

    /// Read one slice of the stream.
    fn slice_of(&self, nal: &[u8]) -> Result<Slice, String> {
        let is_idr = (nal[0] & 0x1F) == 5;
        let nal_ref_idc = nal[0] >> 5;
        let rbsp = ebsp_to_rbsp(nal);
        let (sh, _br) =
            parse_slice_header(&rbsp, is_idr, nal_ref_idc, &self.pps_list, &self.sps_list)?;
        if sh.field_pic {
            return Err("the hardware decoder does not take field pictures".into());
        }
        let pps = self
            .pps_list
            .get(sh.pps_id)
            .and_then(|pps| pps.as_ref())
            .ok_or("the stream has no picture parameter set")?
            .clone();
        let sps = self
            .sps_list
            .get(pps.sps_id)
            .and_then(|sps| sps.as_ref())
            .ok_or("the stream has no sequence parameter set")?
            .clone();
        Ok(Slice { sh, sps, pps })
    }

    /// Select a surface index addressable by DXVA `Index7Bits` (`0..127`)
    /// within the allocated pool that is not currently held by any active
    /// reference picture in `active_dpb`.
    fn next_surface(&self, active_dpb: &[Reference]) -> Result<u8, String> {
        // DXVA_PicEntry_H264::Index7Bits uses 0..=126; 0x7F (127) marks invalid.
        let addressable = self.surfaces.min(127);
        if addressable == 0 {
            return Err("the hardware decoder has no allocated surfaces".into());
        }
        let start = self.next_surface_hint % addressable;
        for offset in 0..addressable {
            let candidate = ((start + offset) % addressable) as u8;
            if !active_dpb.iter().any(|pic| pic.surface == candidate) {
                return Ok(candidate);
            }
        }
        Err("all hardware decoder surfaces are currently held as active references".into())
    }

    /// Keep the picture for later reference.
    fn store_in_dpb(
        &mut self,
        sh: &SliceHeader,
        sps: &SpsData,
        poc: i32,
        top_poc: i32,
        bottom_poc: i32,
        surface: u8,
    ) {
        if sh.nal_ref_idc == 0 {
            return;
        }
        let max_fn = 1i32 << sps.frame_num_bits;
        let pic_num_of = |frame_num: i32| {
            if frame_num > sh.frame_num {
                frame_num - max_fn
            } else {
                frame_num
            }
        };
        if sh.is_idr {
            self.dpb.clear();
            self.dpb.push(Reference {
                frame_num: sh.frame_num,
                long_term_idx: if sh.long_term_idr { Some(0) } else { None },
                poc,
                top_poc,
                bottom_poc,
                surface,
            });
            return;
        }
        let mut current_long_term = None;
        if !sh.mmco.is_empty() {
            for op in &sh.mmco {
                match *op {
                    MmcoOp::UnmarkShort(diff_m1) => {
                        let target = sh.frame_num - (diff_m1 as i32 + 1);
                        self.dpb.retain(|pic| {
                            !(pic.long_term_idx.is_none() && pic_num_of(pic.frame_num) == target)
                        });
                    }
                    MmcoOp::UnmarkLong(lt) => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt));
                    }
                    MmcoOp::AssignLong {
                        diff_minus1,
                        lt_idx,
                    } => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt_idx));
                        let target = sh.frame_num - (diff_minus1 as i32 + 1);
                        if let Some(pic) = self.dpb.iter_mut().find(|pic| {
                            pic.long_term_idx.is_none() && pic_num_of(pic.frame_num) == target
                        }) {
                            pic.long_term_idx = Some(lt_idx);
                        }
                    }
                    MmcoOp::MaxLongIdxPlus1(max_p1) => {
                        self.dpb.retain(|pic| match pic.long_term_idx {
                            Some(lt) => lt < max_p1,
                            None => true,
                        });
                    }
                    MmcoOp::ClearAll => self.dpb.clear(),
                    MmcoOp::CurrentToLong(lt) => {
                        self.dpb.retain(|pic| pic.long_term_idx != Some(lt));
                        current_long_term = Some(lt);
                    }
                }
            }
        } else {
            let max_refs = sps.max_num_ref_frames.max(1);
            if self.dpb.len() >= max_refs {
                let oldest = self
                    .dpb
                    .iter()
                    .enumerate()
                    .filter(|(_, pic)| pic.long_term_idx.is_none())
                    .min_by_key(|(_, pic)| pic_num_of(pic.frame_num))
                    .map(|(index, _)| index);
                match oldest {
                    Some(index) => {
                        self.dpb.remove(index);
                    }
                    None => {
                        self.dpb.remove(0);
                    }
                }
            }
        }
        self.dpb.push(Reference {
            frame_num: sh.frame_num,
            long_term_idx: current_long_term,
            poc,
            top_poc,
            bottom_poc,
            surface,
        });
    }
}

impl Default for HardwareH264 {
    fn default() -> Self {
        Self::new()
    }
}

/// The picture order count of a picture, and of its two fields.
fn compute_poc(order: &mut PictureOrder, sh: &SliceHeader, sps: &SpsData) -> (i32, i32, i32) {
    let max_fn = 1i32 << sps.frame_num_bits;
    let has_mmco5 = sh.mmco.iter().any(|op| matches!(op, MmcoOp::ClearAll));
    if sh.is_idr {
        order.msb = 0;
        order.lsb = 0;
        order.frame_num = 0;
        order.frame_num_offset = 0;
    }
    let (top_poc, bottom_poc) = match sps.poc_type {
        0 => {
            let max_lsb = 1i32 << sps.poc_lsb_bits;
            let lsb = sh.poc_lsb as i32;
            let msb = if lsb < order.lsb && (order.lsb - lsb) >= (max_lsb / 2) {
                order.msb + max_lsb
            } else if lsb > order.lsb && (lsb - order.lsb) > (max_lsb / 2) {
                order.msb - max_lsb
            } else {
                order.msb
            };
            let top = msb + lsb;
            let bottom = if sh.field_pic {
                top
            } else {
                top + sh.delta_poc_bottom
            };
            if sh.nal_ref_idc != 0 {
                if has_mmco5 {
                    order.msb = 0;
                    order.lsb = if sh.field_pic && sh.bottom_field {
                        0
                    } else {
                        top
                    };
                } else {
                    order.msb = msb;
                    order.lsb = lsb;
                }
            }
            (top, bottom)
        }
        1 => {
            let frame_num_offset = if sh.is_idr {
                0
            } else if sh.frame_num < order.frame_num {
                order.frame_num_offset + max_fn
            } else {
                order.frame_num_offset
            };
            let cycle_len = sps.poc_cycle_offsets.len() as i32;
            let mut absolute = if cycle_len != 0 {
                frame_num_offset + sh.frame_num
            } else {
                0
            };
            if sh.nal_ref_idc == 0 && absolute > 0 {
                absolute -= 1;
            }
            let expected = if absolute > 0 && cycle_len > 0 {
                let per_cycle: i32 = sps.poc_cycle_offsets.iter().sum();
                let cycle = (absolute - 1) / cycle_len;
                let rest = ((absolute - 1) % cycle_len) as usize;
                cycle * per_cycle + sps.poc_cycle_offsets[..=rest].iter().sum::<i32>()
            } else {
                0
            } + if sh.nal_ref_idc == 0 {
                sps.offset_for_non_ref_pic
            } else {
                0
            };
            let top = expected + sh.delta_poc[0];
            let bottom = top + sps.offset_for_top_to_bottom_field + sh.delta_poc[1];
            order.frame_num = if has_mmco5 { 0 } else { sh.frame_num };
            order.frame_num_offset = if has_mmco5 { 0 } else { frame_num_offset };
            (top, bottom)
        }
        _ => {
            let frame_num_offset = if sh.is_idr {
                0
            } else if sh.frame_num < order.frame_num {
                order.frame_num_offset + max_fn
            } else {
                order.frame_num_offset
            };
            let value = if sh.is_idr {
                0
            } else if sh.nal_ref_idc == 0 {
                2 * (frame_num_offset + sh.frame_num) - 1
            } else {
                2 * (frame_num_offset + sh.frame_num)
            };
            order.frame_num = if has_mmco5 { 0 } else { sh.frame_num };
            order.frame_num_offset = if has_mmco5 { 0 } else { frame_num_offset };
            (value, value)
        }
    };
    let poc = if sh.field_pic {
        if sh.bottom_field {
            bottom_poc
        } else {
            top_poc
        }
    } else {
        top_poc.min(bottom_poc)
    };
    (poc, top_poc, bottom_poc)
}

/// Build the 1040-byte packed `DXVA_PicParams_H264` structure.
#[allow(clippy::too_many_arguments)]
fn picture_parameters(
    sh: &SliceHeader,
    sps: &SpsData,
    pps: &PpsData,
    top_poc: i32,
    bottom_poc: i32,
    surface: u8,
    dpb: &[Reference],
    all_slices_intra: bool,
    status_report_feedback_number: u32,
) -> Vec<u8> {
    let mut writer = Writer::default();
    // offset 0: wFrameWidthInMbsMinus1
    writer.u16((sps.mb_w as u16).saturating_sub(1));
    // offset 2: wFrameHeightInMbsMinus1
    writer.u16((sps.frame_mb_h as u16).saturating_sub(1));
    // offset 4: CurrPic (Index7Bits: 7, AssociatedFlag = 0 for progressive frame)
    writer.u8(surface & 0x7f);
    // offset 5: num_ref_frames
    writer.u8(sps.max_num_ref_frames.min(16) as u8);
    // offset 6: wBitFields
    let mut fields = 0u16;
    fields |= ((sps.chroma_format_idc & 3) as u16) << 4;
    fields |= u16::from(sh.nal_ref_idc != 0) << 6;
    fields |= u16::from(pps.constrained_intra_pred) << 7;
    fields |= u16::from(pps.weighted_pred) << 8;
    fields |= u16::from(pps.weighted_bipred_idc & 3) << 9;
    fields |= 1u16 << 11; // MbsConsecutiveFlag = 1
    fields |= u16::from(sps.frame_mbs_only) << 12;
    fields |= u16::from(pps.transform_8x8_mode) << 13;
    fields |= u16::from(sps.level_idc >= 31) << 14; // MinLumaBipredSize8x8Flag
    fields |= u16::from(all_slices_intra) << 15; // IntraPicFlag
    writer.u16(fields);
    // offset 8: bit_depth_luma_minus8
    writer.u8(sps.bit_depth_luma.saturating_sub(8));
    // offset 9: bit_depth_chroma_minus8
    writer.u8(sps.bit_depth_chroma.saturating_sub(8));
    // offset 10: Reserved16Bits
    writer.u16(0);
    // offset 12: StatusReportFeedbackNumber (non-zero incrementing per picture)
    writer.u32(status_report_feedback_number.max(1));

    let mut short: Vec<&Reference> = dpb
        .iter()
        .filter(|pic| pic.long_term_idx.is_none())
        .collect();
    let max_fn = 1i32 << sps.frame_num_bits;
    let pic_num_of = |pic: &Reference| {
        if pic.frame_num > sh.frame_num {
            pic.frame_num - max_fn
        } else {
            pic.frame_num
        }
    };
    short.sort_by(|a, b| pic_num_of(b).cmp(&pic_num_of(a)));
    let mut long: Vec<&Reference> = dpb
        .iter()
        .filter(|pic| pic.long_term_idx.is_some())
        .collect();
    long.sort_by_key(|pic| pic.long_term_idx.unwrap_or(0));

    let mut used = 0u32;
    let mut entries: Vec<&Reference> = Vec::with_capacity(16);
    for pic in short.into_iter().chain(long.into_iter()) {
        if entries.len() == 16 {
            break;
        }
        used |= 3u32 << (2 * entries.len());
        entries.push(pic);
    }

    // offset 16..32: RefFrameList[16]
    // Bit 7 (AssociatedFlag = 0x80) marks a long-term reference per DXVA spec.
    for index in 0..16 {
        match entries.get(index) {
            Some(pic) => {
                let mut entry = pic.surface & 0x7f;
                if pic.long_term_idx.is_some() {
                    entry |= 0x80;
                }
                writer.u8(entry);
            }
            None => writer.u8(0xff),
        }
    }
    // offset 32..40: CurrFieldOrderCnt[2]
    writer.i32(top_poc);
    writer.i32(bottom_poc);
    // offset 40..168: FieldOrderCntList[16][2]
    for index in 0..16 {
        match entries.get(index) {
            Some(pic) => {
                writer.i32(pic.top_poc);
                writer.i32(pic.bottom_poc);
            }
            None => {
                writer.i32(0);
                writer.i32(0);
            }
        }
    }
    // offset 168: pic_init_qs_minus26
    writer.i8(pps.pic_init_qs_minus26 as i8);
    // offset 169: chroma_qp_index_offset
    writer.i8(pps.chroma_qp_offset_u as i8);
    // offset 170: second_chroma_qp_index_offset
    writer.i8(pps.chroma_qp_offset_v as i8);
    // offset 171: ContinuationFlag
    writer.u8(1);
    // offset 172: pic_init_qp_minus26
    writer.i8(pps.pic_init_qp_minus26 as i8);
    // offset 173: num_ref_idx_l0_active_minus1
    writer.u8(pps.num_ref_l0_default_minus1.min(31) as u8);
    // offset 174: num_ref_idx_l1_active_minus1
    writer.u8(pps.num_ref_l1_default_minus1.min(31) as u8);
    // offset 175: Reserved8BitsA
    writer.u8(0);
    // offset 176..208: FrameNumList[16]
    // Carries frame_num for short-term refs and LongTermFrameIdx for long-term refs.
    for index in 0..16 {
        match entries.get(index) {
            Some(pic) => {
                let value = match pic.long_term_idx {
                    Some(lt) => lt as u16,
                    None => pic.frame_num as u16,
                };
                writer.u16(value);
            }
            None => writer.u16(0),
        }
    }
    // offset 208: UsedForReferenceFlags
    writer.u32(used);
    // offset 212: NonExistingFrameFlags
    writer.u16(0);
    // offset 214: frame_num
    writer.u16(sh.frame_num as u16);
    // offset 216: log2_max_frame_num_minus4
    writer.u8(sps.frame_num_bits.saturating_sub(4).min(12) as u8);
    // offset 217: pic_order_cnt_type
    writer.u8(sps.poc_type.min(2) as u8);
    // offset 218: log2_max_pic_order_cnt_lsb_minus4
    if sps.poc_type == 0 {
        writer.u8(sps.poc_lsb_bits.saturating_sub(4).min(12) as u8);
    } else {
        writer.u8(0);
    }
    // offset 219: delta_pic_order_always_zero_flag
    writer.u8(u8::from(sps.delta_pic_order_always_zero));
    // offset 220: direct_8x8_inference_flag
    writer.u8(u8::from(sps.direct_8x8_inference));
    // offset 221: entropy_coding_mode_flag
    writer.u8(u8::from(pps.entropy_coding_mode));
    // offset 222: pic_order_present_flag
    writer.u8(u8::from(pps.bottom_field_pic_order_present));
    // offset 223: num_slice_groups_minus1
    writer.u8(0);
    // offset 224: slice_group_map_type
    writer.u8(0);
    // offset 225: deblocking_filter_control_present_flag
    writer.u8(u8::from(pps.deblock_control_present));
    // offset 226: redundant_pic_cnt_present_flag
    writer.u8(u8::from(pps.redundant_pic_cnt_present));
    // offset 227: Reserved8BitsB
    writer.u8(0);
    // offset 228: slice_group_change_rate_minus1
    writer.u16(0);
    // offset 230..1040: SliceGroupMap[810]
    writer.bytes(&[0u8; 810]);
    writer.finish()
}

/// Build the 224-byte `DXVA_Qmatrix_H264` inverse quantization matrix buffer
/// (`bScalingLists4x4[6][16]` followed by `bScalingLists8x8[2][64]` in raster order).
fn qmatrix_buffer(pps: &PpsData) -> [u8; 224] {
    let mut out = [0u8; 224];
    let mut pos = 0usize;
    for list in &pps.scale4x4 {
        out[pos..pos + 16].copy_from_slice(list);
        pos += 16;
    }
    for list in &pps.scale8x8 {
        out[pos..pos + 64].copy_from_slice(list);
        pos += 64;
    }
    out
}

/// Build one 10-byte packed `DXVA_Slice_H264_Short` entry (`#pragma pack(push, 1)`):
/// `BSNALunitDataLocation: u32`, `SliceBytesInBuffer: u32`, `wBadSliceChopping: u16`.
fn slice_control_entry(location: u32, length: u32) -> [u8; 10] {
    let mut entry = [0u8; 10];
    entry[0..4].copy_from_slice(&location.to_le_bytes());
    entry[4..8].copy_from_slice(&length.to_le_bytes());
    entry[8..10].copy_from_slice(&0u16.to_le_bytes());
    entry
}

/// Sequential little-endian byte serializer for DXVA structures.
#[derive(Default)]
pub(crate) struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    pub(crate) fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    pub(crate) fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn i8(&mut self, value: i8) {
        self.bytes.push(value as u8);
    }

    pub(crate) fn i32(&mut self, value: i32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Split an access unit into its NAL units.
fn split_sample(sample: &[u8], nal_length_size: usize) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut position = 0usize;
    let mut framed = (1..=4).contains(&nal_length_size) && !sample.is_empty();
    while framed && position < sample.len() {
        if position + nal_length_size > sample.len() {
            framed = false;
            break;
        }
        let mut length = 0usize;
        for index in 0..nal_length_size {
            length = (length << 8) | usize::from(sample[position + index]);
        }
        if length == 0 || position + nal_length_size + length > sample.len() {
            framed = false;
            break;
        }
        nals.push(&sample[position + nal_length_size..position + nal_length_size + length]);
        position += nal_length_size + length;
    }
    if !framed || nals.is_empty() {
        nals = disc_os_ffi::h264_annexb::split_annex_b_nalus(sample);
    }
    nals
}

/// Turn a decoded 8-bit or 10-bit hardware picture into the shared
/// [`DecodedYuvFrame`] carrier while preserving full 10-bit precision
/// end-to-end in `high_bit_depth` (R7) alongside a rounded 8-bit projection.
pub(crate) fn to_yuv_frame(frame: &PlanarFrame) -> Result<DecodedYuvFrame, String> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let luma_len = w
        .checked_mul(h)
        .ok_or("decoded hardware picture dimensions overflow")?;
    let chroma_len = w
        .div_ceil(2)
        .checked_mul(h.div_ceil(2))
        .ok_or("decoded hardware chroma dimensions overflow")?;
    match &frame.planes {
        Planes::Eight { y, u, v } => {
            if y.len() < luma_len || u.len() < chroma_len || v.len() < chroma_len {
                return Err("decoded 8-bit hardware picture planes are truncated".into());
            }
            Ok(DecodedYuvFrame::from_8bit_420(
                w,
                h,
                y[..luma_len].to_vec(),
                u[..chroma_len].to_vec(),
                v[..chroma_len].to_vec(),
                crate::media_pipeline::h264::H264FieldOrder::Progressive,
            ))
        }
        Planes::Ten { y, u, v } => {
            if y.len() < luma_len || u.len() < chroma_len || v.len() < chroma_len {
                return Err("decoded 10-bit hardware picture planes are truncated".into());
            }
            Ok(DecodedYuvFrame::from_ten_bit(
                w,
                h,
                y[..luma_len].to_vec(),
                u[..chroma_len].to_vec(),
                v[..chroma_len].to_vec(),
                crate::media_pipeline::h264::H264FieldOrder::Progressive,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sps() -> SpsData {
        SpsData {
            sps_id: 0,
            level_idc: 41,
            chroma_format_idc: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            frame_num_bits: 4,
            poc_type: 0,
            poc_lsb_bits: 4,
            delta_pic_order_always_zero: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            poc_cycle_offsets: Vec::new(),
            max_num_ref_frames: 4,
            mb_w: 3,
            frame_mb_h: 3,
            frame_mbs_only: true,
            mbaff: false,
            direct_8x8_inference: true,
            crop_x: 0,
            crop_y: 0,
            width: 48,
            height: 48,
            seq_scaling_present: false,
            scale4x4: [[16u8; 16]; 6],
            scale8x8: [[16u8; 64]; 2],
            cpb_dpb_delays_present: false,
            cpb_removal_delay_bits: 0,
            dpb_output_delay_bits: 0,
            pic_struct_present: false,
            vui_full_range: None,
            vui_matrix_coefficients: None,
            vui_primaries: None,
            vui_transfer: None,
            vui_timing_present: false,
            vui_num_units_in_tick: None,
            vui_time_scale: None,
            vui_fixed_frame_rate: false,
        }
    }

    fn sample_pps() -> PpsData {
        PpsData {
            pps_id: 0,
            sps_id: 0,
            entropy_coding_mode: true,
            bottom_field_pic_order_present: true,
            num_ref_l0_default_minus1: 1,
            num_ref_l1_default_minus1: 0,
            weighted_pred: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: -2,
            pic_init_qs_minus26: 4,
            chroma_qp_offset_u: 1,
            chroma_qp_offset_v: -1,
            deblock_control_present: true,
            constrained_intra_pred: false,
            redundant_pic_cnt_present: false,
            transform_8x8_mode: true,
            scale4x4: [[16u8; 16]; 6],
            scale8x8: [[24u8; 64]; 2],
        }
    }

    fn sample_slice(slice_type: u32, is_idr: bool) -> SliceHeader {
        SliceHeader {
            first_mb: 0,
            slice_type,
            pps_id: 0,
            frame_num: 3,
            field_pic: false,
            bottom_field: false,
            is_idr,
            nal_ref_idc: 3,
            poc_lsb: 0,
            delta_poc_bottom: 0,
            delta_poc: [0, 0],
            direct_spatial: true,
            num_ref_l0: 1,
            num_ref_l1: 0,
            rplm_l0: Vec::new(),
            rplm_l1: Vec::new(),
            luma_log2_wd: 0,
            chroma_log2_wd: 0,
            has_explicit_weights: false,
            weights_l0: Vec::new(),
            weights_l1: Vec::new(),
            long_term_idr: false,
            mmco: Vec::new(),
            cabac_init_idc: 0,
            slice_qp: 26,
            deblock_idc: 0,
            alpha_off: 0,
            beta_off: 0,
        }
    }

    #[test]
    fn a_plan_names_the_decoder_and_honors_cpu_disable_and_truthful_codecs() {
        let cpu_plan = plan_for_policy(VideoCodec::H264, BitDepth::Eight, "cpu");
        assert_eq!(cpu_plan.choice, DecoderChoice::Software);
        assert_eq!(cpu_plan.reason, "CPU requested");

        // All implemented codecs (H.264 8-bit, HEVC 8/10-bit, AV1 8/10-bit)
        // must choose hardware iff a discovered adapter carries the profile.
        for (codec, depth) in [
            (VideoCodec::H264, BitDepth::Eight),
            (VideoCodec::Hevc, BitDepth::Eight),
            (VideoCodec::Hevc, BitDepth::Ten),
            (VideoCodec::Av1, BitDepth::Eight),
            (VideoCodec::Av1, BitDepth::Ten),
        ] {
            let plan = plan_for_policy(codec, depth, "auto");
            assert!(!plan.reason.is_empty());
            let has_hw = select_adapter_for_policy(codec, depth, "auto").is_some();
            if has_hw {
                assert_eq!(plan.choice, DecoderChoice::Hardware);
            } else {
                assert_eq!(plan.choice, DecoderChoice::Software);
            }
        }
    }

    #[test]
    fn a_picture_parameter_block_matches_dxva_h264_spec() {
        let sps = sample_sps();
        let pps = sample_pps();
        let p_slice = sample_slice(0, false); // P-slice => IntraPicFlag = 0
        let i_slice = sample_slice(2, true); // I-slice => IntraPicFlag = 1

        let dpb = vec![
            Reference {
                frame_num: 2,
                long_term_idx: None,
                poc: 8,
                top_poc: 8,
                bottom_poc: 9,
                surface: 3,
            },
            Reference {
                frame_num: 1,
                long_term_idx: Some(5),
                poc: 4,
                top_poc: 4,
                bottom_poc: 5,
                surface: 6,
            },
        ];

        let p_params = picture_parameters(&p_slice, &sps, &pps, 10, 11, 1, &dpb, false, 7);
        assert_eq!(p_params.len(), 1040);
        assert_eq!(&p_params[0..2], &2u16.to_le_bytes());
        assert_eq!(&p_params[2..4], &2u16.to_le_bytes());
        assert_eq!(p_params[4], 1);
        let p_fields = u16::from_le_bytes([p_params[6], p_params[7]]);
        // IntraPicFlag (bit 15) must be 0 on P-slices; MinLumaBipredSize8x8Flag (bit 14) = 1 for level 41.
        assert_eq!(p_fields & (1 << 15), 0);
        assert_ne!(p_fields & (1 << 14), 0);
        // Reserved16Bits = 0; StatusReportFeedbackNumber = 7.
        assert_eq!(&p_params[10..12], &0u16.to_le_bytes());
        assert_eq!(&p_params[12..16], &7u32.to_le_bytes());
        // Short-term ref has AssociatedFlag = 0; long-term ref has AssociatedFlag = 0x80.
        assert_eq!(p_params[16], 3);
        assert_eq!(p_params[17], 6 | 0x80);
        assert_eq!(p_params[18], 0xff);
        // CurrFieldOrderCnt and FieldOrderCntList preserve distinct top/bottom POC.
        assert_eq!(&p_params[32..36], &10i32.to_le_bytes());
        assert_eq!(&p_params[36..40], &11i32.to_le_bytes());
        assert_eq!(&p_params[40..44], &8i32.to_le_bytes());
        assert_eq!(&p_params[44..48], &9i32.to_le_bytes());
        assert_eq!(&p_params[48..52], &4i32.to_le_bytes());
        assert_eq!(&p_params[52..56], &5i32.to_le_bytes());
        // pic_init_qs_minus26 (168) != pic_init_qp_minus26 (172).
        assert_eq!(p_params[168] as i8, 4);
        assert_eq!(p_params[172] as i8, -2);
        // FrameNumList: short-term uses frame_num (2); long-term uses long_term_idx (5).
        assert_eq!(&p_params[176..178], &2u16.to_le_bytes());
        assert_eq!(&p_params[178..180], &5u16.to_le_bytes());
        // pic_order_present_flag (byte 222) honors pps.bottom_field_pic_order_present.
        assert_eq!(p_params[222], 1);

        let i_params = picture_parameters(&i_slice, &sps, &pps, 0, 0, 0, &[], true, 1);
        let i_fields = u16::from_le_bytes([i_params[6], i_params[7]]);
        assert_ne!(i_fields & (1 << 15), 0);
        assert_eq!(i_params[16], 0xff);
    }

    #[test]
    fn a_slice_control_entry_is_exact_ten_byte_dxva_short_layout() {
        let entry = slice_control_entry(16, 512);
        assert_eq!(entry.len(), 10);
        assert_eq!(&entry[0..4], &16u32.to_le_bytes());
        assert_eq!(&entry[4..8], &512u32.to_le_bytes());
        assert_eq!(&entry[8..10], &0u16.to_le_bytes());
    }

    #[test]
    fn qmatrix_buffer_is_exact_224_bytes_in_raster_order() {
        let pps = sample_pps();
        let qm = qmatrix_buffer(&pps);
        assert_eq!(qm.len(), 224);
        assert!(qm[..96].iter().all(|&b| b == 16));
        assert!(qm[96..].iter().all(|&b| b == 24));
    }

    #[test]
    fn next_surface_never_aliases_active_dpb_or_long_term_references() {
        let mut dec = HardwareH264::new();
        dec.surfaces = 18;
        // Hold 16 active references (including long-term ref on surface 0).
        for idx in 0..16u8 {
            dec.dpb.push(Reference {
                frame_num: i32::from(idx),
                long_term_idx: if idx == 0 { Some(0) } else { None },
                poc: i32::from(idx) * 2,
                top_poc: i32::from(idx) * 2,
                bottom_poc: i32::from(idx) * 2,
                surface: idx,
            });
        }
        // Even with hint pointing at surface 0 (held long-term ref), must pick a free slot >= 16.
        dec.next_surface_hint = 0;
        let chosen = dec.next_surface(&dec.dpb).expect("free surface");
        assert!(
            chosen == 16 || chosen == 17,
            "aliased active ref surface {chosen}"
        );
        assert!(!dec.dpb.iter().any(|r| r.surface == chosen));

        // Fill all 18 surfaces -> must return Err instead of overwriting an active ref.
        for idx in 16..18u8 {
            dec.dpb.push(Reference {
                frame_num: i32::from(idx),
                long_term_idx: None,
                poc: i32::from(idx) * 2,
                top_poc: i32::from(idx) * 2,
                bottom_poc: i32::from(idx) * 2,
                surface: idx,
            });
        }
        assert!(dec.next_surface(&dec.dpb).is_err());
    }

    #[test]
    fn standard_live_os_headroom_subtracts_current_process_usage_from_50_percent_ceiling() {
        use memory_budget::ResourceMode;
        // Audit example: 100-unit live budget, 40 already resident, 60 available.
        let std_headroom = live_os_budget_headroom(ResourceMode::Standard, 100, 40, 60);
        assert_eq!(
            std_headroom, 10,
            "Standard headroom must be (100/2) - 40 = 10"
        );
        assert!(
            20 > std_headroom,
            "20-unit pool must be refused (40+20=60 > 50)"
        );
        assert!(
            10 <= std_headroom,
            "10-unit pool fits exactly (40+10=50 <= 50)"
        );

        // Already over half budget -> zero Standard headroom.
        assert_eq!(
            live_os_budget_headroom(ResourceMode::Standard, 100, 55, 45),
            0
        );

        // Tighter OS availability than half-budget remainder -> respects OS availability.
        assert_eq!(
            live_os_budget_headroom(ResourceMode::Standard, 100, 10, 25),
            25
        );

        // Performance allows up to usable_available (60).
        assert_eq!(
            live_os_budget_headroom(ResourceMode::Performance, 100, 40, 60),
            60
        );

        // YOLO lifts software budget caps completely.
        assert_eq!(
            live_os_budget_headroom(ResourceMode::Yolo, 100, 40, 60),
            u64::MAX
        );
    }

    #[test]
    fn frame_bridge_preserves_ten_bit_hardware_pictures_losslessly() {
        let planar = PlanarFrame {
            width: 4,
            height: 4,
            planes: Planes::Ten {
                y: (0..16u16).map(|i| 500 + i).collect(),
                u: vec![512, 513, 514, 515],
                v: vec![600, 601, 602, 603],
            },
        };
        let bridged = to_yuv_frame(&planar).expect("10-bit frame must bridge cleanly");
        assert_eq!(bridged.bit_depth(), 10);
        assert_eq!((bridged.width, bridged.height), (4, 4));
        let hbd = bridged
            .high_bit_depth
            .as_ref()
            .expect("10-bit precision planes must be preserved");
        assert_eq!(hbd.bit_depth, 10);
        assert_eq!(hbd.y, (0..16u16).map(|i| 500 + i).collect::<Vec<_>>());
        assert_eq!(hbd.u, vec![512, 513, 514, 515]);
        assert_eq!(hbd.v, vec![600, 601, 602, 603]);
        // Rounded 8-bit projection stays valid for 8-bit-only callers.
        assert_eq!(bridged.y[0], 125); // (500 + 2) >> 2
        assert_eq!(bridged.u[0], 128);
        // Round-trip back to PlanarFrame is bit-exact.
        assert_eq!(bridged.to_planar_frame(), planar);
    }

    #[test]
    fn update_surface_budget_rejects_standard_live_residency_over_50_percent_ceiling() {
        use memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let prev = memory_budget::shared_config();

        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        let module_name = "hw_video_decode:test_live_budget_enforcement".to_owned();
        memory_budget::register_shared_accelerator_usage(1000, 900, 100, false);
        let _ = memory_budget::load_shared(&module_name, 0, 100).expect("initial load");
        let mut reservation = BudgetReservation {
            module_name: module_name.clone(),
            host_frame_bytes: 0,
            surface_pool_bytes: 100,
            max_pool_bytes: Some(500),
            adapter_luid: None,
            usable_budget_bytes: 1000,
            unified_memory: false,
        };

        // Live OS residency jumps to 600 > 50% of 1000 (500) -> MUST error!
        let over_half = video_decode::VideoMemoryBudget {
            os_budget_bytes: 1000,
            current_usage_bytes: 600,
            available_bytes: 400,
            live_os_budget: true,
            ..video_decode::VideoMemoryBudget::default()
        };
        let err = update_surface_budget_with_live_memory(&mut reservation, 100, Some(over_half))
            .expect_err("Standard live residency > 50% must fail");
        assert!(
            err.contains("Standard 50%"),
            "unexpected Standard budget error: {err}"
        );

        // Within 50% ceiling (450 <= 500) succeeds.
        let within_half = video_decode::VideoMemoryBudget {
            os_budget_bytes: 1000,
            current_usage_bytes: 450,
            available_bytes: 550,
            live_os_budget: true,
            ..video_decode::VideoMemoryBudget::default()
        };
        update_surface_budget_with_live_memory(&mut reservation, 100, Some(within_half))
            .expect("within Standard 50% ceiling must succeed");

        // YOLO mode lifts software caps even when live usage > 50%.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Auto,
            reserve: None,
        });
        update_surface_budget_with_live_memory(&mut reservation, 100, Some(over_half))
            .expect("YOLO mode lifts Standard 50% cap");

        drop(reservation);
        memory_budget::apply_shared_config(prev);
    }

    #[test]
    fn capture_execution_receipt_isolates_concurrent_threads_and_unwinds_cleanly() {
        use std::sync::{Arc, Barrier};

        let receipt_a = DecodeExecutionReceipt {
            codec: "h264".into(),
            planned_decoder: "software".into(),
            actual_decoder: "software".into(),
            adapter: String::new(),
            adapter_luid: String::new(),
            frames_decoded: 3,
            bytes_read_back: 0,
            host_transfers: 0,
            transfer_mode: "cpu_software".into(),
            surface_pool_bytes: 0,
            measured_residency_bytes: 0,
            process_video_memory_usage_bytes: 0,
            os_video_memory_budget_bytes: 0,
            unified_memory: false,
            elapsed_ms: 4.5,
            fallback_reason: None,
        };
        let receipt_b = DecodeExecutionReceipt {
            codec: "av1".into(),
            planned_decoder: "hardware".into(),
            actual_decoder: "hardware".into(),
            adapter: "Concurrent Adapter".into(),
            adapter_luid: "00000000:deadbeef".into(),
            frames_decoded: 17,
            bytes_read_back: 98_304,
            host_transfers: 17,
            transfer_mode: "staging_readback".into(),
            surface_pool_bytes: 262_144,
            measured_residency_bytes: 262_144,
            process_video_memory_usage_bytes: 524_288,
            os_video_memory_budget_bytes: 4_294_967_296,
            unified_memory: false,
            elapsed_ms: 1.25,
            fallback_reason: Some("other thread fallback".into()),
        };

        let barrier_after_a = Arc::new(Barrier::new(2));
        let barrier_after_b = Arc::new(Barrier::new(2));

        let ra = receipt_a.clone();
        let rb = receipt_b.clone();
        let b1_a = Arc::clone(&barrier_after_a);
        let b2_a = Arc::clone(&barrier_after_b);
        let handle_a = std::thread::spawn(move || {
            let ((), captured) = capture_execution_receipt(|| {
                record_execution(ra.clone());
                b1_a.wait();
                // Wait until thread B has overwritten process-wide TELEMETRY.last.
                b2_a.wait();
            });
            captured
        });

        let b1_b = Arc::clone(&barrier_after_a);
        let b2_b = Arc::clone(&barrier_after_b);
        let handle_b = std::thread::spawn(move || {
            let ((), captured) = capture_execution_receipt(|| {
                b1_b.wait();
                record_execution(rb.clone());
                b2_b.wait();
            });
            captured
        });

        let got_a = handle_a.join().expect("thread A must not panic");
        let got_b = handle_b.join().expect("thread B must not panic");
        assert_eq!(
            got_a.as_ref(),
            Some(&receipt_a),
            "thread A must receive its own receipt even after thread B overwrites global last"
        );
        assert_eq!(got_b.as_ref(), Some(&receipt_b));

        // A scope that records nothing on its thread must capture None even if
        // another thread records concurrently.
        let b_idle_1 = Arc::new(Barrier::new(2));
        let b_idle_2 = Arc::new(Barrier::new(2));
        let bi1 = Arc::clone(&b_idle_1);
        let bi2 = Arc::clone(&b_idle_2);
        let rb2 = receipt_b.clone();
        let writer = std::thread::spawn(move || {
            bi1.wait();
            record_execution(rb2);
            bi2.wait();
        });
        let ((), empty_capture) = capture_execution_receipt(|| {
            b_idle_1.wait();
            b_idle_2.wait();
        });
        writer.join().expect("writer thread must not panic");
        assert_eq!(
            empty_capture, None,
            "idle scope must not steal a concurrent thread's receipt"
        );

        // Nested scopes stay isolated and panicking scopes unwind cleanly.
        let (inner_res, outer_cap) = capture_execution_receipt(|| {
            record_execution(receipt_a.clone());
            let ((), inner_cap) = capture_execution_receipt(|| {
                record_execution(receipt_b.clone());
            });
            inner_cap
        });
        assert_eq!(inner_res.as_ref(), Some(&receipt_b));
        assert_eq!(outer_cap.as_ref(), Some(&receipt_a));

        let panicked = std::panic::catch_unwind(|| {
            let _ = capture_execution_receipt(|| {
                record_execution(receipt_b.clone());
                panic!("simulated panic inside capture scope");
            });
        });
        assert!(panicked.is_err());

        let ((), after_panic) = capture_execution_receipt(|| {
            record_execution(receipt_a.clone());
        });
        assert_eq!(
            after_panic.as_ref(),
            Some(&receipt_a),
            "stack must unwind cleanly after panic"
        );
    }
}
