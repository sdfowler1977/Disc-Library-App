//! Measured compute selection and tiled image execution.

use crate::memory_budget;
use crate::npu_scheduler::{
    ComputeRequest, ComputeRouter, DeviceProfile, Engine, QuantizationDescriptor, Scheduler,
    TensorShape, TensorSpec, TileShape, FORMAT_FLOAT16,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use disc_library::settings_registry::{SettingValue, SettingsRegistry};

#[derive(Clone, Debug)]
pub struct Options {
    pub accelerator: String,
    pub tile: usize,
    pub halo: usize,
    pub budget_ms: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            accelerator: "auto".into(),
            tile: 256,
            halo: 16,
            budget_ms: 16.667,
        }
    }
}

struct State {
    configuration_error: Option<String>,
    options: Options,
    registry: SettingsRegistry,
    npu_ms: VecDeque<f64>,
    frame_ms: VecDeque<f64>,
    frame_geometry: Option<(usize, usize)>,
    last_retry: Instant,
    last_execution: Option<(String, usize, usize)>,
    last_operators: Vec<Value>,
    last_backend_tiles: (usize, usize, usize, usize),
    last_fallback_reason: Option<String>,
    selection_epoch: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
fn compute_report() -> disc_os_ffi::compute::Report {
    disc_os_ffi::compute::probe()
}
fn compute_report_for(accelerator: &str) -> Option<disc_os_ffi::compute::Report> {
    match backend_name(accelerator) {
        "cpu" | "dsp" => None,
        "gpu" => Some(disc_os_ffi::compute::probe_gpu_only()),
        _ => Some(compute_report()),
    }
}

fn route_frame(
    router: &ComputeRouter,
    request: &ComputeRequest,
    pin: Option<&str>,
) -> Result<crate::npu_scheduler::RouteDecision, crate::npu_scheduler::RouteError> {
    if let Some(id) = pin {
        return router.route_for_device(request, id);
    }
    if request.preferred == Some(Engine::Cpu) {
        return router.route(request);
    }
    for profile in router.devices().iter().filter(|p| p.engine != Engine::Cpu) {
        if request
            .preferred
            .is_some_and(|engine| profile.engine != engine)
        {
            continue;
        }
        if let Some(id) = profile.device_id.as_deref() {
            if let Ok(decision) = router.route_for_device(request, id) {
                if decision.engine != Engine::Cpu {
                    return Ok(decision);
                }
            }
        }
    }
    router.route(request)
}

fn frame_candidates(
    router: &ComputeRouter,
    request: &ComputeRequest,
    selected: &str,
    pin: Option<&str>,
) -> Vec<(String, Option<String>)> {
    if let Some(id) = pin {
        return vec![(selected.to_owned(), Some(id.to_owned()))];
    }
    if selected == "cpu" {
        return vec![("cpu".to_owned(), None)];
    }
    if selected == "dsp" {
        return vec![("dsp".to_owned(), None), ("cpu".to_owned(), None)];
    }
    let mut candidates = Vec::new();
    for backend in if selected == "npu" {
        ["npu", "gpu"]
    } else {
        ["gpu", "npu"]
    } {
        if backend == "npu" && selected != "npu" && request.preferred.is_some() {
            continue;
        }
        for profile in router.devices() {
            let matches = if backend == "npu" {
                profile.engine == Engine::Npu
            } else {
                matches!(
                    profile.engine,
                    Engine::Graphics | Engine::Gpu | Engine::Vulkan
                )
            };
            if !matches {
                continue;
            }
            let Some(id) = profile.device_id.as_deref() else {
                continue;
            };
            if router
                .route_for_device(request, id)
                .is_ok_and(|decision| decision.engine != Engine::Cpu)
            {
                candidates.push((backend.to_owned(), Some(id.to_owned())));
            }
        }
    }
    candidates.push(("cpu".to_owned(), None));
    candidates
}
fn cached_compute_report() -> Option<disc_os_ffi::compute::Report> {
    disc_os_ffi::compute::cached_probe()
}
#[cfg(not(test))]
fn cached_signal_report() -> Option<disc_os_ffi::signal::Report> {
    disc_os_ffi::signal::cached_probe()
}
#[cfg(test)]
fn cached_signal_report() -> Option<disc_os_ffi::signal::Report> {
    tests::test_cached_signal_report()
}
/// Runs or reuses the isolated, time-bounded DSP probe. May wait up to
/// `disc_os_ffi::signal::PROBE_TIMEOUT` on a cold or wedged driver before
/// returning a scoped unavailable report; never loads the DSP driver in-process
/// during discovery.
#[cfg(not(test))]
fn signal_report() -> disc_os_ffi::signal::Report {
    disc_os_ffi::signal::probe()
}
#[cfg(test)]
fn signal_report() -> disc_os_ffi::signal::Report {
    tests::test_signal_report(false)
}
/// Runs a single-flight, time-bounded, process-isolated DSP probe refresh so
/// passive snapshot readers (`cached_devices`, `status`) observe recovery once
/// a previously wedged DSP driver becomes healthy.
#[allow(dead_code)]
#[cfg(not(test))]
pub fn refresh_signal() {
    let _ = disc_os_ffi::signal::refresh_probe();
}
#[allow(dead_code)]
#[cfg(test)]
pub fn refresh_signal() {
    let _ = tests::test_signal_report(true);
}
#[cfg(not(test))]
fn signal_snapshot() -> disc_os_ffi::signal::ProbeSnapshot {
    disc_os_ffi::signal::probe_snapshot()
}
#[cfg(test)]
fn signal_snapshot() -> disc_os_ffi::signal::ProbeSnapshot {
    tests::test_signal_snapshot()
}
/// Schedules at most one bounded background thread to refresh the isolated DSP
/// probe snapshot for UI Settings paths.
#[allow(dead_code)]
pub fn request_signal_refresh() -> Result<bool, String> {
    disc_os_ffi::signal::request_probe_refresh()
}
fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| {
        let mut registry = SettingsRegistry::new();
        let loaded = crate::overrides::accelerator_options().and_then(
            |(accelerator, tile, halo, budget)| {
                let values = [
                    ("accelerator", SettingValue::Text(accelerator)),
                    (
                        "accelerator_tile",
                        SettingValue::Int(tile.try_into().map_err(|_| "Invalid stored tile")?),
                    ),
                    (
                        "accelerator_halo",
                        SettingValue::Int(halo.try_into().map_err(|_| "Invalid stored halo")?),
                    ),
                    ("accelerator_budget_ms", SettingValue::Float(budget)),
                ];
                for (key, value) in values {
                    registry.set_user(key, value).map_err(|e| e.to_string())?;
                }
                read_options(&registry)
            },
        );
        let configuration_error = loaded.as_ref().err().cloned();
        // UI drafts remain editable on malformed input. Execution checks the
        // stored error before using a policy or publishing any replacement.
        let resolved = loaded.unwrap_or_default();
        Mutex::new(State {
            configuration_error,
            options: resolved,
            registry,
            npu_ms: VecDeque::new(),
            frame_ms: VecDeque::new(),
            frame_geometry: None,
            last_retry: Instant::now(),
            last_execution: None,
            last_operators: Vec::new(),
            last_backend_tiles: (0, 0, 0, 0),
            last_fallback_reason: None,
            selection_epoch: 0,
        })
    })
}

fn read_options(registry: &SettingsRegistry) -> Result<Options, String> {
    let accelerator = registry
        .get("accelerator")
        .map_err(|e| e.to_string())?
        .as_text()
        .ok_or("accelerator type")?
        .to_string();
    let tile = registry
        .get("accelerator_tile")
        .map_err(|e| e.to_string())?
        .as_int()
        .ok_or("tile type")?
        .try_into()
        .map_err(|_| "negative tile")?;
    let halo = registry
        .get("accelerator_halo")
        .map_err(|e| e.to_string())?
        .as_int()
        .ok_or("halo type")?
        .try_into()
        .map_err(|_| "negative halo")?;
    let budget_ms = registry
        .get("accelerator_budget_ms")
        .map_err(|e| e.to_string())?
        .as_float()
        .ok_or("budget type")?;
    Ok(Options {
        accelerator,
        tile,
        halo,
        budget_ms,
    })
}

fn job_options(mut options: Options) -> Options {
    disc_os_ffi::compute::JOB_DEVICE.with_borrow(|id| {
        if let Some(id) = id {
            options.accelerator = id.clone();
        }
    });
    options
}

fn backend_name(choice: &str) -> &str {
    choice
        .split_once(':')
        .map_or(choice, |(backend, _)| backend)
}

fn compute_device_id(backend: &str, id: &str) -> Option<String> {
    if backend == "gpu" {
        #[cfg(target_os = "linux")]
        {
            return disc_os_ffi::accel::gpu_dispatch_id(id);
        }
    }
    if matches!(backend, "gpu" | "npu") && !id.is_empty() {
        Some(format!("{backend}:{id}"))
    } else {
        None
    }
}

fn exact_device(choice: &str) -> Result<Option<String>, String> {
    if !choice.contains(':') {
        return Ok(None);
    }
    let Some((backend, id)) = choice.split_once(':') else {
        return Ok(None);
    };
    if !matches!(backend, "gpu" | "npu") || id.is_empty() {
        return Err(format!("invalid accelerator device: {choice}"));
    }
    if backend == "gpu" {
        let report = disc_os_ffi::compute::probe_gpu_only();
        let canonical = compute_device_id(backend, id)
            .ok_or_else(|| format!("invalid accelerator device: {choice}"))?;
        let available = report.gpu.is_ok()
            && report.devices.iter().any(|d| {
                d.backend == "gpu"
                    && compute_device_id(&d.backend, &d.id).as_deref() == Some(canonical.as_str())
            });
        if !available {
            return Err(format!("verified accelerator device unavailable: {choice}"));
        }
        return Ok(Some(canonical));
    }
    if !disc_os_ffi::compute::has_reusable_probe() && !disc_os_ffi::compute::has_npu_adapter_id(id)
    {
        return Err(format!("verified accelerator device unavailable: {choice}"));
    }
    if !devices()
        .iter()
        .any(|d| d["id"] == choice && d["available"] == true)
    {
        return Err(format!("verified accelerator device unavailable: {choice}"));
    }
    Ok(Some(choice.to_owned()))
}

pub fn selected_device() -> Result<Option<String>, String> {
    exact_device(&options().accelerator)
}

pub fn options() -> Options {
    job_options(state().lock().unwrap().options.clone())
}

pub fn configuration_check() -> Result<(), String> {
    match &state().lock().unwrap().configuration_error {
        Some(error) => Err(format!("accelerator configuration: {error}")),
        None => Ok(()),
    }
}

pub fn configure(
    accelerator: &str,
    tile: usize,
    halo: usize,
    budget_ms: f64,
) -> Result<(), String> {
    configure_inner(accelerator, tile, halo, budget_ms, false, true)
}

/// Settings already validated the choice against the published inventory.
/// A previously saved pin may be offline. Revalidate it at submission.
pub fn configure_from_settings(
    accelerator: &str,
    tile: usize,
    halo: usize,
    budget_ms: f64,
) -> Result<(), String> {
    configure_inner(accelerator, tile, halo, budget_ms, false, false)
}

pub fn configure_persistent(
    accelerator: &str,
    tile: usize,
    halo: usize,
    budget_ms: f64,
) -> Result<(), String> {
    configure_inner(accelerator, tile, halo, budget_ms, true, true)
}

fn configure_inner(
    accelerator: &str,
    tile: usize,
    halo: usize,
    budget_ms: f64,
    persistent: bool,
    verify_now: bool,
) -> Result<(), String> {
    if !matches!(accelerator, "auto" | "npu" | "gpu" | "cpu" | "dsp")
        && (!accelerator
            .split_once(':')
            .is_some_and(|(kind, id)| matches!(kind, "gpu" | "npu") && !id.trim().is_empty())
            || (verify_now && exact_device(accelerator)?.is_none()))
    {
        return Err("unknown accelerator".into());
    }
    if tile == 0 || !budget_ms.is_finite() || budget_ms <= 0.0 {
        return Err("invalid tile or budget".into());
    }
    let mut guard = state().lock().unwrap();
    let mut next = guard.registry.clone();
    next.set_session("accelerator", SettingValue::Text(accelerator.into()))
        .map_err(|e| e.to_string())?;
    next.set_session(
        "accelerator_tile",
        SettingValue::Int(
            tile.try_into()
                .map_err(|_| "tile exceeds registry integer range")?,
        ),
    )
    .map_err(|e| e.to_string())?;
    next.set_session(
        "accelerator_halo",
        SettingValue::Int(
            halo.try_into()
                .map_err(|_| "halo exceeds registry integer range")?,
        ),
    )
    .map_err(|e| e.to_string())?;
    next.set_session("accelerator_budget_ms", SettingValue::Float(budget_ms))
        .map_err(|e| e.to_string())?;
    let resolved = read_options(&next)?;
    if persistent {
        crate::overrides::save_accelerator_options(accelerator, tile, halo, budget_ms)?;
        crate::overrides::remove_cli_override("accelerator");
    }
    guard.options = resolved;
    disc_library::media_pipeline::hw_decode::set_session_accelerator(Some(accelerator));
    guard.configuration_error = None;
    guard.registry = next;
    guard.npu_ms.clear();
    guard.frame_ms.clear();
    guard.frame_geometry = None;
    guard.last_retry = Instant::now();
    guard.last_execution = None;
    guard.last_operators.clear();
    guard.last_backend_tiles = (0, 0, 0, 0);
    guard.last_fallback_reason = None;
    guard.selection_epoch = guard.selection_epoch.wrapping_add(1);
    Ok(())
}

fn percentile(values: &VecDeque<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<_> = values.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    Some(sorted[((sorted.len() * 95).div_ceil(100)).saturating_sub(1)])
}

fn frame_estimate(tile_p95: Option<f64>, tiles: usize, channels: usize) -> Option<f64> {
    tile_p95.map(|ms| ms * tiles as f64 * channels as f64)
}

fn selection(
    o: &Options,
    compute: Option<&disc_os_ffi::compute::Report>,
    signal: Option<&disc_os_ffi::signal::Report>,
    p95: Option<f64>,
) -> (&'static str, String) {
    let npu = compute.is_some_and(|c| c.npu.is_ok());
    let npu_contended = compute
        .and_then(|c| c.npu.as_ref().err())
        .filter(|e| disc_os_ffi::compute::is_npu_contention_error(e));
    let npu_shutdown = compute
        .and_then(|c| c.npu.as_ref().err())
        .filter(|e| disc_os_ffi::compute::is_npu_shutdown_error(e));
    let gpu = compute.is_some_and(|c| c.gpu.is_ok());
    let dsp = signal.is_some_and(|s| s.unsigned.is_ok());
    let unavailable = |name: &str, result: Option<&Result<String, String>>| match result {
        Some(Err(error)) => format!("{name}: {error}"),
        _ => format!("{name} unavailable"),
    };
    if let Some(reason) = npu_shutdown {
        if matches!(backend_name(&o.accelerator), "auto" | "npu") {
            return ("cpu", format!("NPU aborted during shutdown: {reason}"));
        }
    }
    match backend_name(&o.accelerator) {
        "cpu" => ("cpu", "CPU requested".into()),
        "npu" if npu => ("npu", "NPU available".into()),
        "npu" if gpu && !o.accelerator.contains(':') => {
            ("gpu", unavailable("NPU", compute.map(|c| &c.npu)))
        }
        "gpu" if gpu => ("gpu", "GPU available".into()),
        "dsp" if dsp => ("dsp", "DSP available".into()),
        "auto" if npu && p95.is_none_or(|p| p <= o.budget_ms) => {
            ("npu", "NPU available within measured frame budget".into())
        }
        "auto" if gpu && npu => ("gpu", "NPU exceeded the measured frame budget".into()),
        "auto" if gpu && npu_contended.is_some() => (
            "gpu",
            format!(
                "NPU contended after bounded wait; falling back to GPU: {}",
                npu_contended.unwrap()
            ),
        ),
        "auto" if gpu => ("gpu", "GPU available".into()),
        "auto" if dsp && npu_contended.is_some() => (
            "dsp",
            format!(
                "NPU contended after bounded wait; falling back to DSP: {}",
                npu_contended.unwrap()
            ),
        ),
        "auto" if dsp => ("dsp", "DSP available".into()),
        "auto" if npu => (
            "cpu",
            "NPU exceeded measured frame budget; CPU fallback".into(),
        ),
        "auto" => (
            "cpu",
            format!(
                "{}. {}",
                unavailable("NPU", compute.map(|c| &c.npu)),
                unavailable("GPU", compute.map(|c| &c.gpu))
            ),
        ),
        "npu" => ("cpu", unavailable("NPU", compute.map(|c| &c.npu))),
        "gpu" => ("cpu", unavailable("GPU", compute.map(|c| &c.gpu))),
        "dsp" => ("cpu", unavailable("DSP", signal.map(|s| &s.unsigned))),
        _ => (
            "cpu",
            "requested accelerator unavailable; CPU fallback".into(),
        ),
    }
}

/// Live compute and (for `"dsp"` or `"auto"`) isolated, time-bounded DSP probe.
///
/// Unlike [`status`] and [`cached_devices`], this function actively probes
/// hardware and may wait up to the bounded compute/DSP probe timeouts before
/// reporting a scoped unavailable reason. UI paint and click paths must use
/// [`status`] or [`cached_devices`] instead.
pub fn probe() -> Value {
    let c = compute_report();
    let s = if matches!(backend_name(&options().accelerator), "dsp" | "auto") {
        Some(signal_report())
    } else {
        cached_signal_report()
    };
    report(Some(&c), s.as_ref())
}

/// Live compute and isolated, time-bounded DSP device inventory.
///
/// Unlike [`cached_devices`], this function performs live bounded hardware and
/// isolated DSP probes and may wait up to their bounded timeouts. UI paint and
/// click paths must use [`cached_devices`].
pub fn devices() -> Vec<Value> {
    let c = compute_report();
    let s = signal_report();
    inventory(Some(&c), Some(&s))
}

/// Passive cached accelerator inventory for UI paint and click paths.
///
/// Reads only the already-published compute and DSP snapshots without
/// initiating a live hardware probe, blocking on `Local\DiscLibraryNpuMutex`,
/// or spawning an isolated DSP probe worker.
pub fn cached_devices() -> Vec<Value> {
    let c = cached_compute_report();
    let s = cached_signal_report();
    inventory(c.as_ref(), s.as_ref())
}

fn inventory(
    compute: Option<&disc_os_ffi::compute::Report>,
    signal: Option<&disc_os_ffi::signal::Report>,
) -> Vec<Value> {
    let system_total =
        crate::memory_budget::published_shared_status().map(|status| status.measured_system_total);
    let mut listed = vec![
        json!({"id":"cpu","name":"CPU","backend":"cpu","available":true,
        "dedicated_bytes":null,"shared_bytes":system_total}),
    ];
    if signal.is_some_and(|s| s.unsigned.is_ok()) {
        listed.push(
            json!({"id":"dsp","name":"Signal processor","backend":"dsp","available":true,
            "dedicated_bytes":null,"shared_bytes":null}),
        );
    }
    let Some(report) = compute else { return listed };
    for device in &report.devices {
        let verified = match device.backend.as_str() {
            "npu" => report.npu.is_ok(),
            "gpu" => report.gpu.is_ok(),
            _ => false,
        };
        let contended = device.backend == "npu"
            && report
                .npu
                .as_ref()
                .err()
                .is_some_and(|e| disc_os_ffi::compute::is_npu_contention_error(e));
        let mut entry = json!({
            "id": format!("{}:{}", device.backend, device.id),
            "name": device.name,
            "backend": device.backend,
            "available": verified,
            "dedicated_bytes": device.dedicated_bytes,
            "shared_bytes": device.shared_bytes
        });
        if contended {
            entry["status"] = json!("contended");
            if let Err(err) = &report.npu {
                entry["contention_reason"] = json!(err);
            }
        }
        listed.push(entry);
    }
    listed
}

/// Passive accelerator status snapshot for UI and diagnostics paths.
///
/// Reads only the latest published compute, memory, and isolated DSP probe
/// snapshots without initiating a live hardware or DSP driver probe.
pub fn status() -> Value {
    let compute = disc_os_ffi::compute::probe_snapshot();
    let signal = signal_snapshot();
    let memory = disc_os_ffi::accel::accelerator_snapshot();
    let mut result = report(compute.report.as_ref(), signal.report.as_ref());
    result["discovery"] = json!({
        "age_ms": compute.age.map(|age| age.as_millis()),
        "refreshing": compute.refreshing || memory.refreshing || signal.refreshing,
        "error": compute.refresh_error.or(memory.refresh_error),
        "signal_age_ms": signal.age.map(|age| age.as_millis()),
        "signal_refreshing": signal.refreshing,
        "signal_error": signal.refresh_error,
        "memory_age_ms": memory.age.map(|age| age.as_millis()),
        "pressure": memory.memory.iter().map(|item| json!({
            "device_id": item.device_id, "source": item.source, "headroom_bytes": item.available_bytes
        })).collect::<Vec<_>>()
    });
    result
}

/// The hardware video decoders the operating system offers, the decoder the
/// product picks for each codec under `requested_policy`, and measured video
/// decode execution telemetry (distinguishing advertised capability from actual
/// execution per R20).
fn video_decoders(requested_policy: &str) -> Value {
    use disc_library::media_pipeline::hw_decode::{self, DecoderChoice};
    use disc_os_ffi::video_decode::{self, BitDepth, VideoCodec};

    let telemetry = hw_decode::execution_telemetry();
    let measured_execution = json!({
        "sessions_hardware": telemetry.sessions_hardware,
        "sessions_software": telemetry.sessions_software,
        "total_hardware_frames": telemetry.total_hardware_frames,
        "total_software_frames": telemetry.total_software_frames,
        "total_bytes_read_back": telemetry.total_bytes_read_back,
        "last_fallback_reason": telemetry.last_fallback_reason,
        "last": telemetry.last.as_ref().map(|r| json!({
            "codec": r.codec,
            "planned_decoder": r.planned_decoder,
            "actual_decoder": r.actual_decoder,
            "adapter": r.adapter,
            "adapter_luid": r.adapter_luid,
            "frames_decoded": r.frames_decoded,
            "bytes_read_back": r.bytes_read_back,
            "host_transfers": r.host_transfers,
            "transfer_mode": r.transfer_mode,
            "surface_pool_bytes": r.surface_pool_bytes,
            "measured_residency_bytes": r.measured_residency_bytes,
            "process_video_memory_usage_bytes": r.process_video_memory_usage_bytes,
            "os_video_memory_budget_bytes": r.os_video_memory_budget_bytes,
            "unified_memory": r.unified_memory,
            "elapsed_ms": r.elapsed_ms,
            "fallback_reason": r.fallback_reason,
        })),
    });

    if let Some(disabled_reason) = hw_decode::disabled_reason_for(requested_policy) {
        let mut codecs = serde_json::Map::new();
        for label in ["h264", "hevc", "av1"] {
            codecs.insert(
                label.to_owned(),
                json!({
                    "decoder": "software",
                    "reason": disabled_reason,
                }),
            );
        }
        return json!({
            "available": false,
            "disabled": true,
            "reason": disabled_reason,
            "adapter": "",
            "adapter_luid": "",
            "feature_level": 0,
            "max_texture_dimension": 0,
            "max_texture_array_size": 0,
            "unified_memory": false,
            "adapters": [],
            "profiles": [],
            "codecs": codecs,
            "measured_execution": measured_execution,
        });
    }

    let pinned_luid = hw_decode::pinned_gpu_luid_for(requested_policy);
    let caps = hw_decode::capabilities_for(pinned_luid.as_deref());
    let adapter_list: Vec<video_decode::Capabilities> = if pinned_luid.is_some() {
        vec![caps.clone()]
    } else {
        let all = hw_decode::all_capabilities();
        if all.is_empty() {
            vec![caps.clone()]
        } else {
            all.to_vec()
        }
    };
    let live_primary_mem = {
        let luid = (!caps.adapter_luid.is_empty()).then_some(caps.adapter_luid.as_str());
        video_decode::query_adapter_memory(luid).unwrap_or(caps.video_memory)
    };
    let adapters_json: Vec<Value> = adapter_list
        .iter()
        .map(|a| {
            let luid = (!a.adapter_luid.is_empty()).then_some(a.adapter_luid.as_str());
            let live_mem = video_decode::query_adapter_memory(luid).unwrap_or(a.video_memory);
            json!({
                "available": a.available,
                "adapter": a.adapter,
                "adapter_luid": a.adapter_luid,
                "feature_level": a.feature_level,
                "max_texture_dimension": a.max_texture_dimension,
                "max_texture_array_size": a.max_texture_array_size,
                "dedicated_video_memory": a.dedicated_video_memory,
                "shared_system_memory": a.shared_system_memory,
                "unified_memory": a.unified_memory,
                "os_video_memory_budget_bytes": live_mem.os_budget_bytes,
                "process_video_memory_usage_bytes": live_mem.current_usage_bytes,
                "video_memory_available_bytes": live_mem.available_bytes,
                "live_os_budget": live_mem.live_os_budget,
                "profile_count": a.profiles.len(),
            })
        })
        .collect();

    let profiles: Vec<Value> = caps
        .profiles
        .iter()
        .map(|profile| {
            json!({
                "codec": profile.profile.codec.label(),
                "bit_depth": profile.profile.bit_depth.bits(),
                "supports_8bit": profile.profile.supports_8bit,
                "supports_10bit": profile.profile.supports_10bit,
                "profile": profile.profile.label,
                "nv12": profile.nv12,
                "p010": profile.p010,
            })
        })
        .collect();
    let mut codecs = serde_json::Map::new();
    for (label, codec) in [
        ("h264", VideoCodec::H264),
        ("hevc", VideoCodec::Hevc),
        ("av1", VideoCodec::Av1),
    ] {
        let plan8 = hw_decode::plan_for_policy(codec, BitDepth::Eight, requested_policy);
        let plan10 = hw_decode::plan_for_policy(codec, BitDepth::Ten, requested_policy);
        let adapter_profile_present = adapter_list.iter().any(|a| {
            a.profiles
                .iter()
                .any(|p| p.carries(codec, BitDepth::Eight) || p.carries(codec, BitDepth::Ten))
        });
        codecs.insert(
            label.to_owned(),
            json!({
                "decoder": match plan8.choice {
                    DecoderChoice::Hardware => "hardware",
                    DecoderChoice::Software => "software",
                },
                "decoder_10bit": match plan10.choice {
                    DecoderChoice::Hardware => "hardware",
                    DecoderChoice::Software => "software",
                },
                "adapter_profile_present": adapter_profile_present,
                "reason": plan8.reason,
                "reason_10bit": plan10.reason,
            }),
        );
    }
    json!({
        "available": adapter_list.iter().any(|a| a.available),
        "disabled": false,
        "reason": caps.reason,
        "adapter": caps.adapter,
        "adapter_luid": caps.adapter_luid,
        "feature_level": caps.feature_level,
        "max_texture_dimension": caps.max_texture_dimension,
        "max_texture_array_size": caps.max_texture_array_size,
        "dedicated_video_memory": caps.dedicated_video_memory,
        "shared_system_memory": caps.shared_system_memory,
        "os_video_memory_budget_bytes": live_primary_mem.os_budget_bytes,
        "process_video_memory_usage_bytes": live_primary_mem.current_usage_bytes,
        "video_memory_available_bytes": live_primary_mem.available_bytes,
        "live_os_budget": live_primary_mem.live_os_budget,
        "unified_memory": caps.unified_memory,
        "adapters": adapters_json,
        "profiles": profiles,
        "codecs": codecs,
        "measured_execution": measured_execution,
    })
}

fn report(
    c: Option<&disc_os_ffi::compute::Report>,
    s: Option<&disc_os_ffi::signal::Report>,
) -> Value {
    let guard = state().lock().unwrap();
    let options = job_options(guard.options.clone());
    let frame_p95 = guard
        .frame_geometry
        .and_then(|(tiles, channels)| frame_estimate(percentile(&guard.npu_ms), tiles, channels));
    let invalid_pin = (options.accelerator.contains(':') && c.is_some())
        .then(|| {
            c.and_then(|report| {
                report.devices.iter().find(|device| {
                    compute_device_id(&device.backend, &device.id).as_deref()
                        == options
                            .accelerator
                            .split_once(':')
                            .and_then(|(backend, id)| compute_device_id(backend, id))
                            .as_deref()
                })
            })
            .is_none()
            .then(|| "Pinned device absent from published snapshot".to_string())
        })
        .flatten();
    let npu_contended = c.is_some_and(|r| {
        r.npu
            .as_ref()
            .err()
            .is_some_and(|e| disc_os_ffi::compute::is_npu_contention_error(e))
    });
    let (selected, reason) = if let Some(error) = invalid_pin {
        ("cpu", error)
    } else if c.is_none() && !matches!(backend_name(&options.accelerator), "cpu" | "dsp") {
        ("cpu", "Accelerator probe pending; CPU baseline".to_string())
    } else {
        selection(&options, c, s, frame_p95)
    };
    json!({"requested":options.accelerator,"selected":selected,"reason":reason,
        "configuration_error":guard.configuration_error,
        "devices":inventory(c,s),"device_operators":guard.last_operators,
        "video_decode":video_decoders(&options.accelerator),
        "npu_tiles":guard.last_backend_tiles.0,"gpu_tiles":guard.last_backend_tiles.1,
        "dsp_tiles":guard.last_backend_tiles.2,"cpu_tiles":guard.last_backend_tiles.3,
        "fallback_reason":guard.last_fallback_reason.as_ref().or_else(|| {
            ((selected != backend_name(&options.accelerator)
                && (options.accelerator != "auto" || selected == "cpu"))
                || (options.accelerator == "auto" && npu_contended && selected != "npu"))
                .then_some(&reason)
        }),
        "tiles":guard.last_execution.as_ref().map_or(0,|r| r.1+r.2),
        "active_backend":guard.last_execution.as_ref().map(|r|r.0.as_str()).unwrap_or("none"),
        "device_tile_count":guard.last_execution.as_ref().map_or(0,|r|r.1),
        "cpu_tile_count":guard.last_execution.as_ref().map_or(0,|r|r.2),
        "adapters":c.map(|r|&r.adapters),"direct_ml":c.map(|r|result_status(&r.direct_ml)),"npu":c.map(|r|result_status(&r.npu)),"gpu":c.map(|r|result_status(&r.gpu)),
        "file":s.map(|r|result_status(&r.file)),"library":s.map(|r|result_status(&r.library)),"shell":s.map(|r|result_status(&r.shell)),
        "request":s.map(|r|r.request),"session":s.map(|r|result_status(&r.session)),"queue":s.map(|r|result_status(&r.queue)),"transport":s.map(|r|result_status(&r.transport)),"unsigned":s.map(|r|result_status(&r.unsigned)),
        "tile":guard.options.tile,"halo":guard.options.halo,"budget_ms":guard.options.budget_ms,
        "p95_ms":percentile(&guard.npu_ms),"p95_tile_ms":percentile(&guard.npu_ms),"p95_estimated_frame_ms":frame_p95})
}

fn result_status(value: &Result<String, String>) -> &str {
    match value {
        Ok(s) | Err(s) => s,
    }
}

pub fn hardware_selected() -> bool {
    // Eligibility keeps the production filter in the path while an NPU is
    // temporarily shed to CPU. `status().selected` reports the active route.
    let choice = options().accelerator;
    if choice.contains(':') && exact_device(&choice).is_err() {
        return false;
    }
    match backend_name(&choice) {
        "cpu" => false,
        "dsp" => signal_report().unsigned.is_ok(),
        "gpu" => compute_report().gpu.is_ok(),
        "npu" => {
            let report = compute_report();
            report.npu.is_ok() || report.gpu.is_ok()
        }
        "auto" => {
            let report = compute_report();
            report.npu.is_ok() || report.gpu.is_ok() || signal_report().unsigned.is_ok()
        }
        _ => false,
    }
}

pub fn cpu_reference(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    channels: usize,
) -> Result<Vec<f32>, String> {
    let mut options = options();
    options.accelerator = "cpu".into();
    let plane = width
        .checked_mul(height)
        .ok_or("image dimensions overflow")?;
    if plane.checked_mul(channels) != Some(pixels.len()) {
        return Err("planar channel length mismatch".into());
    }
    let mut result = Vec::new();
    for source in pixels.chunks_exact(plane) {
        result.extend(process_plane(source, width, height, scale, channels, &options, false)?.0);
    }
    Ok(result)
}

fn sample(src: &[f32], w: usize, h: usize, x: isize, y: isize) -> f32 {
    let xx = x.clamp(0, w as isize - 1) as usize;
    let yy = y.clamp(0, h as isize - 1) as usize;
    src[yy * w + xx]
}

/// Render into disjoint row bands. The filter samples global coordinates,
/// so adjacent tiles share the original plane and need no copied halos.
fn cpu_tiled(
    src: &[f32],
    w: usize,
    h: usize,
    scale: usize,
    tile_width: usize,
    parallel: bool,
) -> Result<Vec<f32>, String> {
    let len = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(scale * scale))
        .ok_or("CPU output length overflow")?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|err| format!("CPU output allocation failed: {err}"))?;
    out.resize(len, 0.0);
    let workers = if parallel {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(h)
    } else {
        1
    };
    let rows = h.div_ceil(workers);
    let taps = if scale == 1 { 3 } else { 5 };
    let phases: [[f32; 5]; 2] = std::array::from_fn(|phase| {
        if scale == 1 {
            return [1.0, 6.0, 1.0, 0.0, 0.0];
        }
        let center = (phase as f64 + 0.5) / scale as f64 - 0.5;
        let mut weights: [f32; 5] = std::array::from_fn(|k| {
            crate::accel_kernels::kernel_weight(
                crate::accel_kernels::KernelKind::Bicubic,
                k as f64 - 2.0 - center,
            ) as f32
        });
        let sum: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= sum;
        }
        weights
    });
    let run = |band: usize, part: &mut [f32]| {
        let y_start = band * rows;
        for y in y_start..(y_start + rows).min(h) {
            for x0 in (0..w).step_by(tile_width) {
                for x in x0..(x0 + tile_width).min(w) {
                    for py in 0..scale {
                        for px in 0..scale {
                            let radius = (taps / 2) as isize;
                            let mut value = 0.0;
                            for (ky, &ay) in phases[py][..taps].iter().enumerate() {
                                for (kx, &ax) in phases[px][..taps].iter().enumerate() {
                                    value += sample(
                                        src,
                                        w,
                                        h,
                                        x as isize + kx as isize - radius,
                                        y as isize + ky as isize - radius,
                                    ) * ax
                                        * ay;
                                }
                            }
                            let norm = if scale == 1 { 64.0 } else { 1.0 };
                            part[((y - y_start) * scale + py) * (w * scale) + x * scale + px] =
                                (value / norm).max(0.0);
                        }
                    }
                }
            }
        }
    };
    if workers == 1 {
        run(0, &mut out);
    } else {
        std::thread::scope(|scope| -> Result<(), String> {
            for (band, part) in out.chunks_mut(rows * w * scale * scale).enumerate() {
                let run = &run;
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || run(band, part))
                    .map_err(|e| format!("CPU worker creation failed: {e}"))?;
            }
            Ok(())
        })?;
    }
    Ok(out)
}

pub fn process_channels(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    channels: usize,
) -> Result<(Vec<f32>, Value), String> {
    process_frame(pixels, width, height, scale, channels, None, false)
}

pub fn benchmark(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    request: Option<&Options>,
) -> Result<(Vec<f32>, Value), String> {
    process_frame(pixels, width, height, scale, 3, request, true)
}

fn process_frame(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    channels: usize,
    request: Option<&Options>,
    compare: bool,
) -> Result<(Vec<f32>, Value), String> {
    if channels == 0 {
        return Err("channel count must be positive".into());
    }
    if width == 0 || height == 0 || scale == 0 {
        return Err("invalid image dimensions or scale".into());
    }
    let (mut o, selection_epoch) = {
        let guard = state().lock().unwrap();
        if let Some(error) = &guard.configuration_error {
            return Err(format!("accelerator configuration: {error}"));
        }
        (job_options(guard.options.clone()), guard.selection_epoch)
    };
    if let Some(request) = request {
        if !matches!(
            request.accelerator.as_str(),
            "auto" | "cpu" | "gpu" | "npu" | "dsp"
        ) && !request.accelerator.starts_with("gpu:")
            && !request.accelerator.starts_with("npu:")
        {
            return Err("unknown accelerator".into());
        }
        o = request.clone();
    }
    if o.tile == 0 || !o.budget_ms.is_finite() || o.budget_ms <= 0.0 {
        return Err("invalid tile or budget".into());
    }
    let pinned = exact_device(&o.accelerator)?;
    if pinned.is_some() && scale > 2 {
        return Err("selected device has no kernel for this scale".into());
    }
    let frame_started = Instant::now();
    let plane = width
        .checked_mul(height)
        .ok_or("image dimensions overflow")?;
    if plane.checked_mul(channels) != Some(pixels.len()) {
        return Err("planar channel length mismatch".into());
    }
    let out_width = width.checked_mul(scale).ok_or("output width overflow")?;
    let out_height = height.checked_mul(scale).ok_or("output height overflow")?;
    let capacity = out_width
        .checked_mul(out_height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or("output length overflow")?;
    let output_bytes = capacity
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or("output memory size overflow")?;
    let _output_lease = memory_budget::reserve_dispatch(
        &memory_budget::shared_system_policy(),
        output_bytes,
        None,
    )?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(capacity)
        .map_err(|e| e.to_string())?;
    let pre_compute = (scale <= 2).then(|| compute_report_for(&o.accelerator)).flatten();
    if scale <= 2 && matches!(backend_name(&o.accelerator), "dsp" | "auto") {
        let _ = signal_report();
    }
    let mut npu_scope = (scale <= 2
        && pre_compute.as_ref().is_some_and(|r| r.npu.is_ok())
        && !matches!(backend_name(&o.accelerator), "cpu" | "gpu" | "dsp"))
    .then(disc_os_ffi::compute::npu_session_scope);
    let mut deferred_compares = Vec::new();
    let mut receipts = Vec::with_capacity(channels);
    for (channel, source) in pixels.chunks_exact(plane).enumerate() {
        if disc_os_ffi::fs::shutdown_requested() {
            if let Some(scope) = npu_scope.take() {
                let _ = scope.close();
            }
            return Err("NPU shutdown requested; aborted accelerator frame processing".into());
        }
        let (result, mut receipt) = process_plane_scoped(
            source,
            width,
            height,
            scale,
            channels,
            &o,
            compare,
            pre_compute.as_ref(),
            pinned.as_deref(),
            channel,
            &mut npu_scope,
            &mut deferred_compares,
        )?;
        receipt["channel"] = json!(channel);
        if let Some(operators) = receipt["device_operators"].as_array_mut() {
            for op in operators {
                op["channel"] = json!(channel);
            }
        }
        output.extend(result);
        receipts.push(receipt);
    }
    // Release `Local\DiscLibraryNpuMutex` immediately after NPU tile
    // execution before running any CPU comparison, full-frame reference, or I/O.
    if let Some(scope) = npu_scope.take() {
        scope.close()?;
    }
    for item in deferred_compares {
        let max_error = tile_max_pixel_error(
            &item.input,
            &item.tile_out,
            item.ow,
            item.oh,
            item.cw,
            item.ch,
            item.left,
            item.top,
            item.border,
            scale,
        )?;
        receipts[item.channel]["device_operators"][item.op_index]["max_pixel_error"] =
            json!(max_error);
    }
    let first = &receipts[0];
    let backend = if receipts.iter().all(|r| r["backend"] == first["backend"]) {
        first["backend"].as_str().unwrap_or("mixed")
    } else {
        "mixed"
    };
    let sum = |key: &str| {
        receipts
            .iter()
            .map(|r| r[key].as_u64().unwrap_or(0))
            .sum::<u64>()
    };
    let errors: Vec<Value> = receipts
        .iter()
        .flat_map(|r| r["fallback_errors"].as_array().cloned().unwrap_or_default())
        .collect();
    let operators: Vec<Value> = receipts
        .iter()
        .flat_map(|r| {
            r["device_operators"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    let frame_elapsed_ms = frame_started.elapsed().as_secs_f64() * 1000.0;
    let frame_p95 = {
        let mut g = state().lock().unwrap();
        if request.is_none() {
            g.frame_ms.push_back(frame_elapsed_ms);
            if g.frame_ms.len() > 32 { g.frame_ms.pop_front(); }
        }
        if request.is_some() { Some(frame_elapsed_ms) } else { percentile(&g.frame_ms) }
    };
    let device_tiles = sum("npu_tiles") + sum("gpu_tiles") + sum("dsp_tiles");
    let cpu_tiles = sum("cpu_tiles");
    let fallback = if scale > 2 && o.accelerator != "cpu" {
        Some(format!(
            "No device kernel for scale {scale}. CPU bicubic executed."
        ))
    } else if !errors.is_empty() {
        Some(format!(
            "Device dispatch failed. Actual backend: {backend}. {}",
            errors[0]
        ))
    } else {
        receipts
            .iter()
            .find_map(|r| r["fallback_reason"].as_str().map(str::to_owned))
    };
    let receipt = json!({"backend":backend,"active_backend":backend,"requested":first["requested"],"selected":first["selected"],
        "elapsed_us":sum("elapsed_us"),"tiles":sum("tiles"),"cpu_tiles":sum("cpu_tiles"),"npu_tiles":sum("npu_tiles"),
        "device_tile_count":device_tiles,"cpu_tile_count":cpu_tiles,
        "gpu_tiles":sum("gpu_tiles"),"dsp_tiles":sum("dsp_tiles"),"fallback_errors":errors,
        "device_operators":operators,"fallback_reason":fallback,
        "p95_tile_ms":receipts.last().unwrap()["p95_tile_ms"],"p95_estimated_frame_ms":receipts.last().unwrap()["p95_estimated_frame_ms"],
        "p95_ms":receipts.last().unwrap()["p95_ms"],"p95_frame_elapsed_ms":frame_p95,"channels":channels,"planes":receipts});
    let mut guard = state().lock().unwrap();
    if request.is_none() && guard.selection_epoch == selection_epoch
        && guard.options.accelerator == o.accelerator
        && guard.options.tile == o.tile
        && guard.options.halo == o.halo
        && guard.options.budget_ms == o.budget_ms
    {
        guard.last_execution = Some((
            backend.to_string(),
            device_tiles as usize,
            cpu_tiles as usize,
        ));
        guard.last_operators = operators;
        guard.last_backend_tiles = (
            sum("npu_tiles") as usize,
            sum("gpu_tiles") as usize,
            sum("dsp_tiles") as usize,
            cpu_tiles as usize,
        );
        guard.last_fallback_reason = receipt["fallback_reason"].as_str().map(str::to_owned);
        guard.frame_geometry = Some((first["tiles"].as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or(0), channels));
    }
    Ok((output, receipt))
}

struct DeferredCompare {
    _buffers: memory_budget::DispatchLease,
    channel: usize,
    op_index: usize,
    input: Vec<f32>,
    tile_out: Vec<f32>,
    ow: usize,
    oh: usize,
    cw: usize,
    ch: usize,
    left: usize,
    top: usize,
    border: usize,
}

fn tile_max_pixel_error(
    input: &[f32],
    tile_out: &[f32],
    ow: usize,
    oh: usize,
    cw: usize,
    ch: usize,
    left: usize,
    top: usize,
    border: usize,
    scale: usize,
) -> Result<u8, String> {
    let bytes = tile_out
        .len()
        .checked_mul(4)
        .ok_or("reference size overflow")?;
    let _lease = memory_budget::reserve_dispatch(
        &memory_budget::shared_system_policy(),
        bytes as u64,
        None,
    )?;
    let reference = cpu_tiled(input, ow, oh, scale, ow, true)?;
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut max_error = 0u8;
    for yy in 0..ch * scale {
        let start = (((top + border) * scale + yy) * ow + left + border) * scale;
        for i in start..start + cw * scale {
            max_error = max_error.max(byte(tile_out[i]).abs_diff(byte(reference[i])));
        }
    }
    Ok(max_error)
}

fn process_plane(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    channels: usize,
    o: &Options,
    compare: bool,
) -> Result<(Vec<f32>, Value), String> {
    let pinned = exact_device(&o.accelerator)?;
    let mut no_scope = None;
    let mut no_deferred = Vec::new();
    process_plane_scoped(
        pixels,
        width,
        height,
        scale,
        channels,
        o,
        compare,
        None,
        pinned.as_deref(),
        0,
        &mut no_scope,
        &mut no_deferred,
    )
}

fn process_plane_scoped(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    channels: usize,
    o: &Options,
    compare: bool,
    pre_compute: Option<&disc_os_ffi::compute::Report>,
    pinned_device: Option<&str>,
    channel: usize,
    npu_scope: &mut Option<disc_os_ffi::compute::NpuSessionScope>,
    deferred_compares: &mut Vec<DeferredCompare>,
) -> Result<(Vec<f32>, Value), String> {
    if width == 0 || height == 0 || scale == 0 {
        return Err("invalid image dimensions or scale".into());
    }
    let len = width
        .checked_mul(height)
        .ok_or("image dimensions overflow")?;
    let output_len = len
        .checked_mul(scale)
        .and_then(|n| n.checked_mul(scale))
        .ok_or("output dimensions overflow")?;
    if pixels.len() != len
        || pixels
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err("invalid pixel buffer".into());
    }
    let frame_bytes = output_len
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or("frame memory size overflow")?;
    let _frame_lease =
        memory_budget::reserve_dispatch(&memory_budget::shared_system_policy(), frame_bytes, None)?;
    // Keep the scheduler's tile unit (one region of one colour plane)
    // even when only the host can run the requested scale.
    if scale > 2 {
        let started = Instant::now();
        let mut output = Vec::new();
        output
            .try_reserve_exact(output_len)
            .map_err(|e| e.to_string())?;
        output.resize(output_len, 0.0);
        let tile = o.tile.min(width.max(height));
        let rows = height.div_ceil(tile);
        let count = width.div_ceil(tile) * rows;
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(rows);
        let band_height = rows.div_ceil(workers) * tile.min(height);
        let stride = width * scale;
        std::thread::scope(|scope| -> Result<(), String> {
            for (band, dst) in output
                .chunks_mut(band_height.min(height) * scale * stride)
                .enumerate()
            {
                std::thread::Builder::new().spawn_scoped(scope, move || {
                    let start = band * band_height;
                    for y in (start..(start + band_height).min(height)).step_by(tile) {
                        let th = tile.min(height - y);
                        for x in (0..width).step_by(tile) {
                            let tw = tile.min(width - x);
                            let start_pixel = (y - start) * scale * stride + x * scale;
                            crate::sr_engine::bicubic_tile_chw(
                                pixels, width, height, scale, x, y, tw, th,
                                &mut dst[start_pixel..], stride,
                            );
                        }
                    }
                }).map_err(|error| format!("CPU worker creation failed: {error}"))?;
            }
            Ok(())
        })?;
        return Ok((
            output,
            json!({
                "requested":o.accelerator, "selected":"cpu", "backend":"cpu", "active_backend":"cpu",
                "operator":"bicubic", "elapsed_us":started.elapsed().as_micros(), "tiles":count,
                "cpu_tiles":count, "cpu_tile_count":count, "device_tile_count":0,
                "npu_tiles":0, "gpu_tiles":0, "dsp_tiles":0, "device_operators":[],
                "fallback_errors":[], "p95_ms":null, "p95_tile_ms":null, "p95_estimated_frame_ms":null
            }),
        ));
    }
    let c_owned = match pre_compute {
        Some(_) => None,
        None => compute_report_for(&o.accelerator),
    };
    let c = pre_compute.or(c_owned.as_ref());
    let s_owned = if matches!(backend_name(&o.accelerator), "dsp" | "auto") {
        Some(signal_report())
    } else {
        None
    };
    let s = s_owned.as_ref();
    let halo = o.halo.max(if scale == 2 { 2 } else { 1 });
    let tile = TileShape::new(
        o.tile
            .min(width)
            .try_into()
            .map_err(|_| "image width exceeds scheduler geometry")?,
        o.tile
            .min(height)
            .try_into()
            .map_err(|_| "image height exceeds scheduler geometry")?,
    )?;
    let mut profiles = Vec::new();
    if let Some(report) = c {
        for device in &report.devices {
            let (engine, verified) = match device.backend.as_str() {
                "npu" => (Engine::Npu, report.npu.is_ok()),
                "gpu" => (
                    if cfg!(windows) {
                        Engine::Gpu
                    } else {
                        Engine::Graphics
                    },
                    report.gpu.is_ok(),
                ),
                _ => continue,
            };
            if !verified
                || backend_name(&o.accelerator) == "cpu"
                || (!device.unified && device.dedicated_bytes.unwrap_or(0) == 0)
            {
                continue;
            }
            // The picture dispatch accepts finite half precision samples;
            // this is distinct from the quantized graph scheduler path.
            let format = FORMAT_FLOAT16;
            let mut profile = DeviceProfile::accelerator(
                engine,
                format,
                device.dedicated_bytes.unwrap_or(0),
                device.unified,
            );
            profile.device_id = compute_device_id(&device.backend, &device.id);
            profiles.push(profile);
        }
    }
    profiles.push(DeviceProfile::cpu());
    let policy = if backend_name(&o.accelerator) == "cpu" {
        memory_budget::shared_system_policy()
    } else {
        memory_budget::shared_policy()
    };
    let scheduler = Scheduler::new(
        ComputeRouter::new(profiles, policy.clone()),
        tile,
        halo.min(width.max(height))
            .try_into()
            .map_err(|_| "halo exceeds scheduler geometry")?,
    );
    let spec = TensorSpec::new(
        TensorShape::new(vec![
            width
                .try_into()
                .map_err(|_| "width exceeds scheduler geometry")?,
            height
                .try_into()
                .map_err(|_| "height exceeds scheduler geometry")?,
        ]),
        QuantizationDescriptor::float16(),
    );
    let plan = scheduler.tile_plan(&spec).map_err(|e| format!("{e:?}"))?;
    let tile_w = (tile.width as usize)
        .saturating_add(halo.min(width).saturating_mul(2))
        .min(width.saturating_add(2 * if scale == 2 { 2 } else { 1 }));
    let tile_h = (tile.height as usize)
        .saturating_add(halo.min(height).saturating_mul(2))
        .min(height.saturating_add(2 * if scale == 2 { 2 } else { 1 }));
    let input_tile = TensorSpec::new(
        TensorShape::new(vec![
            tile_w
                .try_into()
                .map_err(|_| "tile width exceeds scheduler geometry")?,
            tile_h
                .try_into()
                .map_err(|_| "tile height exceeds scheduler geometry")?,
        ]),
        QuantizationDescriptor::float16(),
    );
    let output_tile = TensorSpec::new(
        TensorShape::new(vec![
            tile_w
                .checked_mul(scale)
                .ok_or("output tile width overflow")?
                .try_into()
                .map_err(|_| "output tile width exceeds scheduler geometry")?,
            tile_h
                .checked_mul(scale)
                .ok_or("output tile height overflow")?
                .try_into()
                .map_err(|_| "output tile height exceeds scheduler geometry")?,
        ]),
        QuantizationDescriptor::float16(),
    );
    let requested_engine = match backend_name(&o.accelerator) {
        "npu" => Some(Engine::Npu),
        "gpu" => Some(if cfg!(windows) {
            Engine::Gpu
        } else {
            Engine::Graphics
        }),
        "cpu" => Some(Engine::Cpu),
        _ => None,
    };
    let compute_request = ComputeRequest {
        id: 0,
        input: input_tile,
        output: output_tile,
        max_batch: 1,
        preferred: requested_engine,
    };
    let routed = route_frame(scheduler.router(), &compute_request, pinned_device)
        .map_err(|e| format!("{e:?}"))?;
    let routed_id = routed.device_id.clone();
    if o.accelerator.contains(':')
        && (routed.engine == Engine::Cpu || routed_id.as_deref() != pinned_device)
    {
        return Err(format!(
            "selected device cannot satisfy tile memory policy: {}",
            o.accelerator
        ));
    }
    let count = (plan.columns as usize)
        .checked_mul(plan.rows as usize)
        .ok_or("tile count overflow")?;
    let rects = crate::accel_kernels::TileGrid::new(width as u32, height as u32, plan.tile);
    if rects.count != count as u64 {
        return Err("kernel grid differs from scheduler plan".into());
    }
    let (initial_selected, selection_reason) = selection(&o, c, s, {
        let g = state().lock().unwrap();
        frame_estimate(percentile(&g.npu_ms), count, channels)
    });
    if o.accelerator.contains(':') && initial_selected != backend_name(&o.accelerator) {
        return Err(format!(
            "selected device cannot execute: {}: {selection_reason}",
            o.accelerator
        ));
    }
    let recovery_due = o.accelerator == "auto"
        && initial_selected == "cpu"
        && routed.engine != Engine::Cpu
        && c.is_some_and(|r| r.npu.is_ok())
        && {
            let g = state().lock().unwrap();
            g.last_retry.elapsed().as_secs_f64() * 1000.0 >= o.budget_ms * 60.0
        };
    if !recovery_due
        && ((routed.engine == Engine::Cpu && !matches!(initial_selected, "dsp"))
            || initial_selected == "cpu")
    {
        let started = Instant::now();
        let output = cpu_tiled(pixels, width, height, scale, plan.tile.width as usize, true)?;
        let elapsed = started.elapsed();
        let p95_tile_ms = {
            let g = state().lock().unwrap();
            percentile(&g.npu_ms)
        };
        return Ok((
            output,
            json!({"backend":"cpu","active_backend":"cpu","selected":"cpu","requested":o.accelerator,
            "fallback_reason": if o.accelerator == "cpu" { None } else if initial_selected == "cpu" { Some(selection_reason.as_str()) } else { Some("Device tile exceeds the scheduler memory budget") },
            "device_tile_count":0,"cpu_tile_count":count,
            "elapsed_us":elapsed.as_micros(),"tiles":count,"cpu_tiles":count,"npu_tiles":0,"gpu_tiles":0,"dsp_tiles":0,
            "p95_tile_ms":p95_tile_ms,"p95_estimated_frame_ms":frame_estimate(p95_tile_ms,count,channels),"p95_ms":p95_tile_ms,"tile_budget_ms":o.budget_ms/(count as f64*channels as f64),"fallback_errors":[]}),
        ));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_len)
        .map_err(|e| e.to_string())?;
    output.resize(output_len, 0.0);
    let started = Instant::now();
    let mut actual_count = 0usize;
    let mut common_backend = None;
    let mut fallback_errors = Vec::<String>::new();
    let mut npu_count = 0usize;
    let mut gpu_count = 0usize;
    let mut cpu_count = 0usize;
    let mut dsp_count = 0usize;
    let mut device_operators = Vec::new();
    let mut comparison_us = 0u128;
    let mut benchmark_npu_ms = VecDeque::new();
    let per_tile_budget = o.budget_ms / (count as f64 * channels as f64);
    let requested = o.accelerator.clone();
    let mut first_selected = "cpu";
    let mut fallback_reason = None;
    for rect in rects.iter() {
        if disc_os_ffi::fs::shutdown_requested() {
            if let Some(scope) = npu_scope.take() {
                let _ = scope.close();
            }
            return Err("accelerator tile dispatch aborted due to process shutdown".into());
        }
        let mut executed_id = None;
        let (p95, retry) = {
            let mut g = state().lock().unwrap();
            let retry = g.last_retry.elapsed().as_secs_f64() * 1000.0 >= o.budget_ms * 60.0;
            if retry && !compare {
                g.last_retry = Instant::now();
            }
            (percentile(&g.npu_ms), retry)
        };
        let (mut selected, reason) = selection(&o, c, s, frame_estimate(p95, count, channels));
        if o.accelerator == "auto"
            && (selected == "gpu" || selected == "cpu")
            && c.is_some_and(|r| r.npu.is_ok())
            && retry
        {
            selected = "npu";
        }
        if (o.accelerator != "auto" && selected != backend_name(&o.accelerator))
            || (o.accelerator == "auto"
                && selected != "npu"
                && c.is_some_and(|r| {
                    r.npu.is_ok()
                        || r.npu
                            .as_ref()
                            .err()
                            .is_some_and(|e| disc_os_ffi::compute::is_npu_contention_error(e))
                }))
        {
            fallback_reason.get_or_insert(reason);
        }
        if actual_count == 0 {
            first_selected = selected;
        }
        let x = rect.x as usize;
        let y = rect.y as usize;
        let cw = rect.width as usize;
        let ch = rect.height as usize;
        // The support radius is included even for a smaller user halo.
        let border = if scale == 2 { 2 } else { 1 };
        let left = halo.min(x);
        let top = halo.min(y);
        let right = halo.min(width - x - cw);
        let bottom = halo.min(height - y - ch);
        let ox = x - left;
        let oy = y - top;
        let ow = cw
            .checked_add(left)
            .and_then(|n| n.checked_add(right))
            .and_then(|n| n.checked_add(2 * border))
            .ok_or("tile width overflow")?;
        let oh = ch
            .checked_add(top)
            .and_then(|n| n.checked_add(bottom))
            .and_then(|n| n.checked_add(2 * border))
            .ok_or("tile height overflow")?;
        let tile_bytes = ow
            .checked_mul(oh)
            .and_then(|n| n.checked_mul(1 + scale * scale))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or("tile memory size overflow")?;
        let _host_tile_lease = memory_budget::reserve_dispatch(&policy, tile_bytes, None)?;
        // One explicit replicated border makes hardware zero padding immaterial.
        let mut input = Vec::new();
        input
            .try_reserve_exact(ow.checked_mul(oh).ok_or("tile overflow")?)
            .map_err(|e| e.to_string())?;
        for yy in 0..oh {
            for xx in 0..ow {
                input.push(sample(
                    pixels,
                    width,
                    height,
                    ox as isize + xx as isize - border as isize,
                    oy as isize + yy as isize - border as isize,
                ));
            }
        }
        let expected = ow
            .checked_mul(oh)
            .and_then(|n| n.checked_mul(scale))
            .and_then(|n| n.checked_mul(scale))
            .ok_or("tile output overflow")?;
        let valid = |v: &Vec<f32>| v.len() == expected && v.iter().all(|x| x.is_finite());
        let mut successful_lease = None;
        let mut actual_dispatch_ms = 0.0;
        let mut tile_out = None;
        let mut backend = "cpu";
        for (candidate, id) in frame_candidates(
            scheduler.router(),
            &compute_request,
            selected,
            pinned_device,
        ) {
            let attempt_started = Instant::now();
            let lease = if matches!(candidate.as_str(), "gpu" | "npu") {
                let id = id.as_deref().ok_or("admitted device identity missing")?;
                let info = c
                    .and_then(|report| {
                        report.devices.iter().find(|device| {
                            compute_device_id(&device.backend, &device.id).as_deref() == Some(id)
                        })
                    })
                    .ok_or("admitted device report missing")?;
                // The system graphics backend retains its own allocation
                // leases. Neural buffers and driver phase tables are separate.
                let graph_owned = cfg!(windows) && candidate == "gpu";
                let device_bytes = if graph_owned {
                    0
                } else if candidate == "gpu" && scale == 2 {
                    tile_bytes
                        .checked_add(2 * 5 * 4)
                        .ok_or("phase size overflow")?
                } else {
                    tile_bytes
                };
                let minimum = if graph_owned { tile_bytes / 2 } else { device_bytes };
                if disc_os_ffi::accel::dispatch_headroom(id).is_some_and(|free| free < minimum) {
                    fallback_errors.push(format!(
                        "tile {actual_count}: {id}: insufficient measured memory"
                    ));
                    continue;
                }
                let local = if graph_owned || info.unified {
                    None
                } else {
                    Some((
                        id,
                        device_bytes,
                        info.dedicated_bytes.ok_or("device memory unmeasured")?,
                    ))
                };
                let shared = if info.unified { device_bytes } else { 0 };
                match memory_budget::reserve_dispatch(&policy, shared, local) {
                    Ok(lease) => Some(lease),
                    Err(error) => {
                        fallback_errors.push(format!("tile {}: {id}: {error}", actual_count));
                        continue;
                    }
                }
            } else {
                None
            };
            let result = match candidate.as_str() {
                "npu" | "gpu" => {
                    let id = id.as_deref().ok_or("admitted device identity missing")?;
                    let mode = match policy.mode {
                        memory_budget::ResourceMode::Standard => {
                            disc_os_ffi::compute::ComputeMemoryMode::Standard
                        }
                        memory_budget::ResourceMode::Performance => {
                            disc_os_ffi::compute::ComputeMemoryMode::Performance
                        }
                        memory_budget::ResourceMode::Yolo => {
                            disc_os_ffi::compute::ComputeMemoryMode::Yolo
                        }
                    };
                    disc_os_ffi::compute::with_job_device(id, || {
                        disc_os_ffi::compute::with_job_memory_mode(mode, || {
                            disc_os_ffi::compute::dispatch(
                                candidate == "npu",
                                &input,
                                ow,
                                oh,
                                scale,
                            )
                        })
                    })
                }
                "dsp" => disc_os_ffi::signal::dispatch(&input, ow, oh, scale),
                _ => cpu_tiled(&input, ow, oh, scale, ow, true),
            };
            actual_dispatch_ms = attempt_started.elapsed().as_secs_f64() * 1000.0;
            match result {
                Ok(value) if valid(&value) => {
                    executed_id = id;
                    backend = if candidate == "cpu" {
                        "cpu"
                    } else if candidate == "dsp" {
                        "dsp"
                    } else if candidate == "npu" {
                        "npu"
                    } else {
                        "gpu"
                    };
                    tile_out = Some(value);
                    successful_lease = lease;
                    break;
                }
                Err(error) => {
                    if disc_os_ffi::compute::is_npu_shutdown_error(&error)
                        || disc_os_ffi::fs::shutdown_requested()
                    {
                        drop(lease);
                        if let Some(scope) = npu_scope.take() {
                            let _ = scope.close();
                        }
                        return Err(error);
                    }
                    fallback_errors.push(format!(
                        "tile {}: {}: {error}",
                        actual_count,
                        id.as_deref().unwrap_or(&candidate)
                    ))
                }
                _ => fallback_errors.push(format!(
                    "tile {}: {} returned invalid output",
                    actual_count,
                    id.as_deref().unwrap_or(&candidate)
                )),
            }
            drop(lease);
            if candidate == "npu" {
                if let Some(scope) = npu_scope.take() {
                    let _ = scope.close();
                }
            }
        }
        let tile_out = tile_out.ok_or("no valid tile result")?;
        if backend == "npu" {
            if compare {
                benchmark_npu_ms.push_back(actual_dispatch_ms);
            } else {
                let mut g = state().lock().unwrap();
                g.npu_ms.push_back(actual_dispatch_ms);
                if g.npu_ms.len() > 32 {
                    g.npu_ms.pop_front();
                }
            }
        }
        match backend {
            "npu" => npu_count += 1,
            "gpu" => gpu_count += 1,
            "dsp" => dsp_count += 1,
            _ => cpu_count += 1,
        }
        if backend != "cpu" {
            let max_pixel_error = if compare && npu_scope.is_some() && backend == "npu" {
                let buffers = memory_budget::reserve_dispatch(&policy, tile_bytes, None)?;
                let mut saved = Vec::new();
                saved
                    .try_reserve_exact(tile_out.len())
                    .map_err(|err| err.to_string())?;
                saved.extend_from_slice(&tile_out);
                deferred_compares
                    .try_reserve(1)
                    .map_err(|err| err.to_string())?;
                deferred_compares.push(DeferredCompare {
                    _buffers: buffers,
                    channel,
                    op_index: device_operators.len(),
                    input,
                    tile_out: saved,
                    ow,
                    oh,
                    cw,
                    ch,
                    left,
                    top,
                    border,
                });
                None
            } else if compare {
                let reference_started = Instant::now();
                let max_error = tile_max_pixel_error(
                    &input, &tile_out, ow, oh, cw, ch, left, top, border, scale,
                )?;
                comparison_us += reference_started.elapsed().as_micros();
                Some(max_error)
            } else {
                None
            };
            let adapter = c.and_then(|report| {
                report.devices.iter().find(|d| {
                    d.backend == backend
                        && compute_device_id(&d.backend, &d.id).as_deref() == executed_id.as_deref()
                })
            });
            let operator = if backend == "npu" {
                if scale == 1 {
                    json!(["Conv2d"])
                } else {
                    json!(["Conv2d", "DepthToSpace"])
                }
            } else if scale == 1 {
                json!(["denoise"])
            } else {
                json!(["bicubic"])
            };
            device_operators.push(json!({"tile":actual_count,"backend":backend,"device_id":if backend == "dsp" { Some("dsp".to_owned()) } else { adapter.and_then(|d| compute_device_id(&d.backend, &d.id)) },"device":if backend == "dsp" { Some("Signal processor") } else { adapter.map(|d| d.name.as_str()) },"api":if backend == "npu" { "NPU" } else if backend == "dsp" { "DSP RPC" } else if cfg!(windows) { "GPU" } else { "GPU driver" },"operation":if scale == 1 { "denoise" } else { "bicubic" },"operator":if scale == 1 { "denoise" } else { "bicubic" },"operators":operator,"elapsed_us":actual_dispatch_ms * 1000.0,"max_pixel_error":max_pixel_error,"input_width":ow,"input_height":oh,"scale":scale}));
        }
        actual_count += 1;
        common_backend = Some(match common_backend {
            Some(previous) if previous != backend => "mixed",
            _ => backend,
        });
        for yy in 0..ch * scale {
            let src = (((top + border) * scale + yy) * ow + left + border) * scale;
            let dst = ((y * scale + yy) * width + x) * scale;
            output[dst..dst + cw * scale].copy_from_slice(&tile_out[src..src + cw * scale]);
        }
        drop(successful_lease);
    }
    let elapsed = started.elapsed();
    let p95 = if compare { percentile(&benchmark_npu_ms) } else {
        let g = state().lock().unwrap();
        percentile(&g.npu_ms)
    };
    let backend = common_backend.ok_or("empty frame grid")?;
    Ok((
        output,
        json!({"backend":backend,"active_backend":backend,"selected":first_selected,"requested":requested,"elapsed_us":elapsed.as_micros().saturating_sub(comparison_us),"tiles":count,
            "device_tile_count":npu_count+gpu_count+dsp_count,"cpu_tile_count":cpu_count,
            "p95_tile_ms":p95,"p95_estimated_frame_ms":frame_estimate(p95,count,channels),"p95_ms":p95,
            "fallback_errors":fallback_errors,"fallback_reason":fallback_reason,"device_operators":device_operators,"npu_tiles":npu_count,"gpu_tiles":gpu_count,"cpu_tiles":cpu_count,"dsp_tiles":dsp_count,"tile_budget_ms":per_tile_budget,"channels":channels}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings_reads_and_offline_pin_use_only_published_inventory() {
        let before = disc_os_ffi::compute::cached_probe().is_some();
        let settings = options();
        configure_from_settings("gpu:00000000:09:00.0", 128, 4, 16.0).unwrap();
        for _ in 0..8 {
            let _ = memory_budget::cached_shared_status();
            let devices = cached_devices();
            assert!(devices.iter().any(|item| item["id"] == "cpu"));
            assert!(status()["discovery"]["refreshing"].is_boolean());
        }
        configure_from_settings(
            &settings.accelerator,
            settings.tile,
            settings.halo,
            settings.budget_ms,
        )
        .unwrap();
        assert_eq!(disc_os_ffi::compute::cached_probe().is_some(), before);
    }

    #[test]
    fn frame_route_retries_physical_devices_and_respects_pin_and_cpu() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
        let capacity =
            MemoryCapacity::new(32u64 << 30, 32u64 << 30, 24u64 << 30, 24u64 << 30, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity);
        let mut small = DeviceProfile::accelerator(Engine::Graphics, FORMAT_FLOAT16, 2, false);
        small.device_id = Some("gpu:small".into());
        let mut large =
            DeviceProfile::accelerator(Engine::Graphics, FORMAT_FLOAT16, 16u64 << 30, false);
        large.device_id = Some("gpu:large".into());
        let mut neural = DeviceProfile::accelerator(
            Engine::Npu,
            crate::npu_scheduler::FORMAT_INT8,
            0,
            true,
        );
        neural.device_id = Some("npu:quantized".into());
        let spec = TensorSpec::new(
            TensorShape::new(vec![64, 64]),
            QuantizationDescriptor::float16(),
        );
        let mut request = ComputeRequest {
            id: 0,
            input: spec.clone(),
            output: spec,
            max_batch: 1,
            preferred: None,
        };
        for devices in [
            vec![small.clone(), large.clone(), neural.clone()],
            vec![neural.clone(), large.clone(), small.clone()],
        ] {
            let router = ComputeRouter::new(devices, policy.clone());
            let selected = route_frame(&router, &request, None).unwrap();
            assert_eq!(selected.device_id.as_deref(), Some("gpu:large"));
            assert_eq!(
                route_frame(&router, &request, Some("gpu:small"))
                    .unwrap()
                    .engine,
                Engine::Cpu
            );
            assert_eq!(
                route_frame(&router, &request, Some("npu:quantized"))
                    .unwrap()
                    .engine,
                Engine::Cpu
            );
            request.preferred = Some(Engine::Cpu);
            assert_eq!(
                route_frame(&router, &request, None).unwrap().engine,
                Engine::Cpu
            );
            request.preferred = None;
        }
    }
    #[test]
    fn frame_attempt_order_keeps_distinct_devices_and_scoped_fallback() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
        let policy = BudgetPolicy::new(
            ResourceMode::Standard,
            MemoryCapacity::new(32u64 << 30, 32u64 << 30, 24u64 << 30, 24u64 << 30, false),
        );
        let mut first =
            DeviceProfile::accelerator(Engine::Graphics, FORMAT_FLOAT16, 16u64 << 30, false);
        first.device_id = Some("gpu:first".into());
        let mut second =
            DeviceProfile::accelerator(Engine::Graphics, FORMAT_FLOAT16, 8u64 << 30, false);
        second.device_id = Some("gpu:second".into());
        let mut neural = DeviceProfile::accelerator(Engine::Npu, FORMAT_FLOAT16, 0, true);
        neural.device_id = Some("npu:one".into());
        let spec = TensorSpec::new(
            TensorShape::new(vec![64, 64]),
            QuantizationDescriptor::float16(),
        );
        let request = ComputeRequest {
            id: 0,
            input: spec.clone(),
            output: spec,
            max_batch: 1,
            preferred: None,
        };
        let router = ComputeRouter::new(vec![first, second, neural], policy);
        let attempts = frame_candidates(&router, &request, "gpu", None);
        assert_eq!(attempts[0], ("gpu".into(), Some("gpu:first".into())));
        assert_eq!(attempts[1], ("gpu".into(), Some("gpu:second".into())));
        assert_eq!(attempts[2], ("npu".into(), Some("npu:one".into())));
        assert_eq!(attempts[3], ("cpu".into(), None));
        let explicit_gpu = ComputeRequest { preferred: Some(Engine::Graphics), ..request.clone() };
        let explicit = frame_candidates(&router, &explicit_gpu, "gpu", None);
        assert_eq!(explicit[2], ("cpu".into(), None));
        let attempts = frame_candidates(&router, &request, "npu", None);
        assert_eq!(attempts[0], ("npu".into(), Some("npu:one".into())));
        assert_eq!(attempts[1], ("gpu".into(), Some("gpu:first".into())));
        assert_eq!(
            frame_candidates(&router, &request, "gpu", Some("gpu:second")),
            vec![("gpu".into(), Some("gpu:second".into()))]
        );
    }
    #[test]
    fn tiled_cpu_matches_full_plane() {
        let pixels: Vec<f32> = (0..77).map(|i| i as f32 / 76.0).collect();
        for scale in [1, 2] {
            for side in [1, 2, 4, 11] {
                assert_eq!(
                    cpu_tiled(&pixels, 11, 7, scale, side, true).unwrap(),
                    cpu_tiled(&pixels, 11, 7, scale, 11, false).unwrap()
                );
            }
        }
    }
    #[test]
    fn bicubic_bands_match_a_single_tile_at_partial_edges() {
        let pixels: Vec<f32> = (0..77).map(|i| i as f32 / 76.0).collect();
        let run = |tile| {
            let options = Options {
                accelerator: "cpu".into(),
                tile,
                ..Options::default()
            };
            process_plane(&pixels, 11, 7, 3, 1, &options, false).unwrap()
        };
        let (expected, _) = run(11);
        assert_eq!(expected.len(), 77 * 9);
        for side in [1, 2, 4, 8] {
            let (actual, receipt) = run(side);
            assert_eq!(actual, expected);
            assert_eq!(receipt["cpu_tiles"], 11usize.div_ceil(side) * 7usize.div_ceil(side));
        }
    }

    #[test]
    fn frame_budget_accounts_for_all_channels_and_missing_history() {
        assert_eq!(frame_estimate(None, 8, 3), None);
        assert!(frame_estimate(Some(1.0), 8, 1).unwrap() < 16.667);
        assert!(frame_estimate(Some(1.0), 8, 3).unwrap() > 16.667);
    }

    #[test]
    fn contended_npu_remains_in_inventory_and_reports_contention_truthfully() {
        let npu_dev = disc_os_ffi::compute::DeviceInfo {
            id: "0000000000012c88".into(),
            name: "Neural Processing Unit".into(),
            backend: "npu".into(),
            dedicated_bytes: None,
            shared_bytes: Some(16 * 1024 * 1024 * 1024),
            available_bytes: None,
            unified: true,
            vector_bytes: 128,
            workgroup: (0, 0, 0),
        };
        let gpu_dev = disc_os_ffi::compute::DeviceInfo {
            id: "0000000000012c87".into(),
            name: "Integrated GPU".into(),
            backend: "gpu".into(),
            dedicated_bytes: Some(512 * 1024 * 1024),
            shared_bytes: Some(16 * 1024 * 1024 * 1024),
            available_bytes: None,
            unified: true,
            vector_bytes: 0,
            workgroup: (1024, 1024, 64),
        };

        // Verified NPU: listed available, auto selects npu without contention status.
        let verified = disc_os_ffi::compute::Report {
            adapters: vec![npu_dev.name.clone(), gpu_dev.name.clone()],
            devices: vec![npu_dev.clone(), gpu_dev.clone()],
            npu: Ok("Neural Processing Unit: device=0000000000012c88".into()),
            gpu: Ok(gpu_dev.name.clone()),
            direct_ml: Ok("graph execution verified by impulse readback".into()),
        };
        let verified_inv = inventory(Some(&verified), None);
        let npu_entry = verified_inv
            .iter()
            .find(|d| d["id"] == "npu:0000000000012c88")
            .expect("verified NPU present");
        assert_eq!(npu_entry["available"], true);
        assert!(npu_entry.get("status").is_none());
        let (selected, _) = selection(&Options::default(), Some(&verified), None, None);
        assert_eq!(selected, "npu");

        // Contended NPU (bounded wait / retries exhausted): stays in devices with
        // status="contended" rather than disappearing, and auto fallback names contention.
        let contended = disc_os_ffi::compute::Report {
            adapters: vec![npu_dev.name.clone(), gpu_dev.name.clone()],
            devices: vec![npu_dev, gpu_dev],
            npu: Err(
                "Neural Processing Unit: HTP contention after 7 attempts: graphExecute=0x178f"
                    .into(),
            ),
            gpu: Ok("Integrated GPU".into()),
            direct_ml: Ok("graph execution verified by impulse readback".into()),
        };
        let contended_inv = inventory(Some(&contended), None);
        let npu_entry = contended_inv
            .iter()
            .find(|d| d["id"] == "npu:0000000000012c88")
            .expect("contended NPU must not disappear from devices");
        assert_eq!(npu_entry["available"], false);
        assert_eq!(npu_entry["status"], "contended");
        assert!(
            npu_entry["contention_reason"]
                .as_str()
                .is_some_and(|s| s.contains("0x178f")),
            "{npu_entry}"
        );
        let (selected, reason) = selection(&Options::default(), Some(&contended), None, None);
        assert_eq!(selected, "gpu");
        assert!(
            reason.contains("NPU contended") && reason.contains("0x178f"),
            "auto fallback must report contention truthfully: {reason}"
        );

        // Shutdown-aborted NPU probe falls back cleanly to CPU with truthful
        // shutdown reason rather than misclassifying shutdown as contention.
        let shutdown_report = disc_os_ffi::compute::Report {
            adapters: vec!["Neural Processing Unit".into()],
            devices: vec![disc_os_ffi::compute::DeviceInfo {
                id: "0000000000012c88".into(),
                name: "Neural Processing Unit".into(),
                backend: "npu".into(),
                dedicated_bytes: None,
                shared_bytes: Some(16 * 1024 * 1024 * 1024),
                available_bytes: None,
                unified: true,
                vector_bytes: 128,
                workgroup: (0, 0, 0),
            }],
            npu: Err(
                "Neural Processing Unit: NPU shutdown: in-flight NPU call exceeded 2000 ms shutdown grace"
                    .into(),
            ),
            gpu: Err("GPU unavailable".into()),
            direct_ml: Err("GPU unavailable".into()),
        };
        let (selected, reason) =
            selection(&Options::default(), Some(&shutdown_report), None, None);
        assert_eq!(selected, "cpu");
        assert!(
            reason.contains("NPU aborted during shutdown"),
            "shutdown selection must report shutdown truthfully: {reason}"
        );
    }

    #[test]
    fn accelerator_dsp_sim_child_worker() {
        let Ok(mode) = std::env::var("DISC_TEST_ACCEL_DSP_MODE") else {
            return;
        };
        let out_path = std::env::var("DISC_TEST_ACCEL_DSP_OUT").expect("out path");
        match mode.as_str() {
            "hang" => loop {
                std::thread::park();
            },
            "healthy" => {
                let report = disc_os_ffi::signal::Report {
                    request: disc_os_ffi::signal::CDSP_UNSIGNED_MODULE_REQUEST,
                    file: Ok("simulated/libcdsprpc.dll".to_string()),
                    library: Ok("simulated/libcdsprpc.dll".to_string()),
                    shell: Ok("installed CDSP unsigned shell present".to_string()),
                    session: Ok("OEM unsigned CDSP request accepted".to_string()),
                    queue: Ok("DSP queue request and completion verified".to_string()),
                    transport: Ok("queue".to_string()),
                    unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
                };
                std::fs::write(out_path, disc_os_ffi::signal::encode_report(&report)).unwrap();
            }
            other => panic!("unexpected mode: {other}"),
        }
    }

    struct TestSignalHarness {
        coord: disc_os_ffi::signal::ProbeCoordinator,
        config: disc_os_ffi::signal::ProbeConfig,
        healthy: std::sync::Arc<std::sync::atomic::AtomicBool>,
        spawns: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl TestSignalHarness {
        fn probe(&self, force_refresh: bool) -> disc_os_ffi::signal::Report {
            let is_healthy = self.healthy.load(std::sync::atomic::Ordering::SeqCst);
            let fp = u64::from(is_healthy);
            self.coord
                .probe_with(self.config, fp, force_refresh, |timeout| {
                    let id = self.spawns.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let out_path = std::env::temp_dir().join(format!(
                        "disc-accel-dsp-test-{}-{id}.txt",
                        std::process::id()
                    ));
                    let exe = std::env::current_exe().expect("test binary");
                    let mut cmd = std::process::Command::new(exe);
                    cmd.arg("--exact")
                        .arg("accelerator::tests::accelerator_dsp_sim_child_worker")
                        .arg("--nocapture")
                        .env(
                            "DISC_TEST_ACCEL_DSP_MODE",
                            if is_healthy { "healthy" } else { "hang" },
                        )
                        .env("DISC_TEST_ACCEL_DSP_OUT", &out_path);
                    let res =
                        disc_os_ffi::signal::run_isolated_child_probe(&mut cmd, &out_path, timeout);
                    let _ = std::fs::remove_file(&out_path);
                    match res {
                        Ok(report) => report,
                        Err(err) => disc_os_ffi::signal::Report::unavailable(err),
                    }
                })
        }
    }

    static TEST_SIGNAL_HARNESS: Mutex<Option<std::sync::Arc<TestSignalHarness>>> = Mutex::new(None);

    pub(super) fn test_signal_report(force_refresh: bool) -> disc_os_ffi::signal::Report {
        let harness = TEST_SIGNAL_HARNESS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match harness {
            Some(h) => h.probe(force_refresh),
            None if force_refresh => disc_os_ffi::signal::refresh_probe(),
            None => disc_os_ffi::signal::probe(),
        }
    }

    pub(super) fn test_cached_signal_report() -> Option<disc_os_ffi::signal::Report> {
        let harness = TEST_SIGNAL_HARNESS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match harness {
            Some(h) => h.coord.cached_report(),
            None => disc_os_ffi::signal::cached_probe(),
        }
    }

    pub(super) fn test_signal_snapshot() -> disc_os_ffi::signal::ProbeSnapshot {
        let harness = TEST_SIGNAL_HARNESS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        match harness {
            Some(h) => h.coord.snapshot(),
            None => disc_os_ffi::signal::probe_snapshot(),
        }
    }

    struct TestSignalHarnessGuard;
    impl Drop for TestSignalHarnessGuard {
        fn drop(&mut self) {
            *TEST_SIGNAL_HARNESS
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    #[test]
    fn dsp_probe_hang_is_bounded_scoped_and_recovers_when_healthy() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let healthy = Arc::new(AtomicBool::new(false));
        let spawns = Arc::new(AtomicUsize::new(0));
        let harness = Arc::new(TestSignalHarness {
            coord: disc_os_ffi::signal::ProbeCoordinator::new(),
            config: disc_os_ffi::signal::ProbeConfig {
                timeout: Duration::from_millis(200),
                failure_cooldown: Duration::from_secs(10),
            },
            healthy: Arc::clone(&healthy),
            spawns: Arc::clone(&spawns),
        });
        *TEST_SIGNAL_HARNESS
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(harness);
        let _guard = TestSignalHarnessGuard;

        // 1. Passive cached_devices() does not spawn a probe worker before probing.
        let initial_cached = cached_devices();
        assert!(initial_cached
            .iter()
            .any(|d| d["id"] == "cpu" && d["available"] == true));
        assert!(!initial_cached.iter().any(|d| d["id"] == "dsp"));
        assert_eq!(spawns.load(Ordering::SeqCst), 0);

        // 2. Live signal_report() and DSP selection return in bounded time with scoped
        //    unavailable reason when the isolated child hangs, preserving CPU fallback.
        let started = Instant::now();
        let wedged_signal = signal_report();
        let listed = inventory(None, Some(&wedged_signal));
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "signal_report() hung on wedged DSP loader"
        );
        assert!(listed
            .iter()
            .any(|d| d["id"] == "cpu" && d["available"] == true));
        assert!(!listed.iter().any(|d| d["id"] == "dsp"));
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        let st = status();
        assert!(
            st["discovery"]["signal_error"]
                .as_str()
                .is_some_and(|e| e.contains("timed out") && e.contains("DSP unavailable")),
            "expected scoped signal_error in status(): {st}"
        );
        assert!(
            st["unsigned"]
                .as_str()
                .is_some_and(|e| e.contains("timed out")),
            "expected scoped unsigned error in status(): {st}"
        );

        let dsp_opts = Options {
            accelerator: "dsp".into(),
            tile: 16,
            halo: 2,
            budget_ms: 16.667,
        };
        let (sel, reason) = selection(&dsp_opts, None, cached_signal_report().as_ref(), None);
        assert_eq!(sel, "cpu");
        assert!(
            reason.contains("DSP:") && reason.contains("timed out"),
            "{reason}"
        );

        // Executing a frame with accelerator="dsp" while wedged falls back cleanly to CPU.
        let pixels = vec![0.5f32; 8 * 8 * 3];
        let (_, wedged_receipt) = benchmark(&pixels, 8, 8, 1, Some(&dsp_opts)).unwrap();
        assert_eq!(wedged_receipt["backend"], "cpu");
        assert_eq!(wedged_receipt["dsp_tiles"], 0);
        assert!(wedged_receipt["cpu_tiles"].as_u64().unwrap() > 0);
        // Repeated probe within cooldown did not spawn another worker.
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        // 3. Driver recovers -> refresh_signal() observes healthy DSP in cached
        //    inventory, passive status, and backend selection without any fake
        //    production dispatch override.
        healthy.store(true, Ordering::SeqCst);
        refresh_signal();
        assert_eq!(spawns.load(Ordering::SeqCst), 2);

        let recovered_cached = cached_devices();
        assert!(
            recovered_cached
                .iter()
                .any(|d| d["id"] == "dsp" && d["available"] == true),
            "cached_devices must show recovered DSP: {recovered_cached:?}"
        );
        let recovered_status = status();
        assert!(recovered_status["discovery"]["signal_error"].is_null());
        let (sel_ok, reason_ok) =
            selection(&dsp_opts, None, cached_signal_report().as_ref(), None);
        assert_eq!(sel_ok, "dsp");
        assert_eq!(reason_ok, "DSP available");
    }
}
