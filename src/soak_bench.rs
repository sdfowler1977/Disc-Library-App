//! The soak benchmark: repeated hardware verification, full-movie processing
//! and live capture measured on the host that runs them.
//!
//! The harness is the measurement the product carries for the physical hosts
//! the benchmarks run on. Every scenario drives the product's own production
//! path and records what the host did: how long an iteration took, whether the
//! work ran on an accelerator or fell back to the CPU, the CPU topology and
//! the memory in force. A soak needs no accelerator: a host without one
//! measures the CPU baseline and says so.
//!
//! Nothing here starts another program. The verification scenario calls the
//! product's own verification harness, the movie scenario calls the product's
//! own disc and conversion paths, and the capture scenario calls the
//! product's own capture engine.

use crate::disc::R;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The soak that runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SoakScenario {
    /// The hardware matrix verification, repeated.
    Verify,
    /// The full-movie processing path, repeated.
    Movie,
    /// The live capture and publish path, repeated.
    Capture,
}

impl SoakScenario {
    /// Every scenario the harness carries.
    pub const ALL: [SoakScenario; 3] = [
        SoakScenario::Verify,
        SoakScenario::Movie,
        SoakScenario::Capture,
    ];

    /// The scenario a name asks for.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "verify" | "hw-verify" | "hardware" => Some(Self::Verify),
            "movie" | "disc" | "full-movie" => Some(Self::Movie),
            "capture" | "live" => Some(Self::Capture),
            _ => None,
        }
    }

    /// The scenario's key.
    pub fn id(self) -> &'static str {
        match self {
            Self::Verify => "verify",
            Self::Movie => "movie",
            Self::Capture => "capture",
        }
    }

    /// The scenario's label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Verify => "Hardware verification",
            Self::Movie => "Full-movie processing",
            Self::Capture => "Live capture and publish",
        }
    }
}

/// Where the work of one iteration ran.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExecutionPath {
    /// The work ran on an accelerator that returned an execution receipt.
    Accelerator,
    /// The work ran on the CPU.
    CpuFallback,
}

impl ExecutionPath {
    /// The path's key.
    pub fn id(self) -> &'static str {
        match self {
            Self::Accelerator => "accelerator",
            Self::CpuFallback => "cpu",
        }
    }

    /// The path's label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Accelerator => "Accelerator",
            Self::CpuFallback => "CPU",
        }
    }
}

/// What a soak run asks for.
#[derive(Clone, Debug)]
pub struct SoakOptions {
    /// The scenario that runs.
    pub scenario: SoakScenario,
    /// How many times the scenario runs.
    pub iterations: usize,
    /// Whether the run stays on the quick path.
    pub quick: bool,
    /// The source the movie scenario reads.
    pub source: Option<PathBuf>,
    /// The folder the run writes into.
    pub destination: Option<PathBuf>,
    /// How long each capture iteration runs.
    pub seconds: u64,
    /// The frame rate the capture scenario asks for.
    pub fps: Option<u32>,
    /// The picture height the capture scenario asks for.
    pub height: Option<u32>,
    /// Where the JSON report is written.
    pub report: Option<PathBuf>,
}

impl Default for SoakOptions {
    fn default() -> Self {
        Self {
            scenario: SoakScenario::Verify,
            iterations: 3,
            quick: false,
            source: None,
            destination: None,
            seconds: 10,
            fps: None,
            height: None,
            report: None,
        }
    }
}

/// The host the soak ran on, measured once for the whole run.
#[derive(Clone, Debug)]
pub struct HostTelemetry {
    /// The operating system the product runs on.
    pub os: String,
    /// The processor architecture the product runs on.
    pub architecture: String,
    /// The logical CPU cores the product may use.
    pub cpu_cores: usize,
    /// The vector and matrix extensions the processor offers.
    pub simd_features: Vec<String>,
    /// The resource mode in force.
    pub budget_mode: String,
    /// The measured system memory.
    pub ram_total_bytes: u64,
    /// The system memory available now.
    pub ram_available_bytes: u64,
    /// The resident system-memory ceiling in force.
    pub system_ceiling_bytes: u64,
    /// The resident accelerator-memory ceiling in force.
    pub accelerator_ceiling_bytes: u64,
    /// The encode slots the budget allows.
    pub parallel_encodes: usize,
    /// Whether the software budget caps are lifted.
    pub software_caps_lifted: bool,
    /// Whether system and accelerator memory are one coherent pool.
    pub unified_memory: bool,
}

/// What one iteration of the soak measured.
#[derive(Clone, Debug)]
pub struct IterationTelemetry {
    /// The iteration's number, counting from one.
    pub index: usize,
    /// How long the iteration took.
    pub elapsed_ms: u64,
    /// Where the work ran.
    pub path: ExecutionPath,
    /// The accelerator route the product asked for.
    pub accelerator_requested: String,
    /// The accelerator the route resolved to.
    pub accelerator_selected: String,
    /// Why the work stayed on the CPU, when it did.
    pub fallback_reason: Option<String>,
    /// The bytes the iteration produced.
    pub bytes_written: u64,
    /// The pictures the iteration carried.
    pub frames: u64,
    /// The CPU threads the host offered while the iteration ran.
    pub available_parallelism: usize,
    /// The system memory available when the iteration ended.
    pub ram_available_bytes: u64,
    /// The accelerator memory available when the iteration ended.
    pub accelerator_available_bytes: u64,
    /// What the scenario measured, by name.
    pub facts: Vec<(String, Value)>,
    /// Why the iteration failed, when it did.
    pub failure: Option<String>,
}

impl IterationTelemetry {
    fn new(index: usize) -> Self {
        Self {
            index,
            elapsed_ms: 0,
            path: ExecutionPath::CpuFallback,
            accelerator_requested: String::new(),
            accelerator_selected: String::new(),
            fallback_reason: None,
            bytes_written: 0,
            frames: 0,
            available_parallelism: 0,
            ram_available_bytes: 0,
            accelerator_available_bytes: 0,
            facts: Vec::new(),
            failure: None,
        }
    }

    fn fact(&mut self, name: &str, value: Value) {
        self.facts.push((name.to_owned(), value));
    }

    /// Read the memory and the CPU threads the host offered when the iteration
    /// ended, so a run shows the drift across its iterations.
    fn read_memory(&mut self) {
        let budget = crate::memory_budget::shared_status();
        self.ram_available_bytes = budget.measured_system_available;
        self.accelerator_available_bytes = budget.measured_accelerator_available;
        self.available_parallelism = std::thread::available_parallelism()
            .map(|threads| threads.get())
            .unwrap_or(0);
    }

    /// Read the accelerator route the product selected for this iteration.
    fn read_accelerator_route(&mut self) {
        let status = if disc_os_ffi::compute::cached_probe().is_some() {
            crate::accelerator::status()
        } else {
            crate::accelerator::probe()
        };
        self.accelerator_requested = status["requested"].as_str().unwrap_or("auto").to_owned();
        if self.accelerator_selected.is_empty() {
            self.accelerator_selected = status["selected"].as_str().unwrap_or("cpu").to_owned();
        }
        if self.path == ExecutionPath::CpuFallback && self.fallback_reason.is_none() {
            if let Some(reason) = status["fallback_reason"]
                .as_str()
                .filter(|r| !r.is_empty() && !r.contains("Accelerator probe pending"))
            {
                self.fallback_reason = Some(reason.to_owned());
            } else {
                self.fallback_reason = Some(
                    "The iteration ran on the CPU baseline without accelerator offload".to_owned(),
                );
            }
        }
    }
}

/// The measurement of a whole soak.
#[derive(Clone, Debug)]
pub struct SoakReport {
    /// The scenario that ran.
    pub scenario: SoakScenario,
    /// The host the soak ran on.
    pub host: HostTelemetry,
    /// What each iteration measured.
    pub iterations: Vec<IterationTelemetry>,
    /// How long the whole soak took.
    pub total_ms: u64,
    /// The shortest iteration.
    pub min_ms: u64,
    /// The longest iteration.
    pub max_ms: u64,
    /// The mean iteration.
    pub mean_ms: u64,
    /// How many iterations ran on an accelerator.
    pub accelerator_iterations: usize,
    /// How many iterations ran on the CPU.
    pub cpu_fallback_iterations: usize,
    /// How many iterations failed.
    pub failed_iterations: usize,
}

impl SoakReport {
    /// Whether every iteration of the soak succeeded.
    pub fn succeeded(&self) -> bool {
        self.failed_iterations == 0
    }
}

/// Measure the host the soak runs on.
pub fn host_telemetry() -> HostTelemetry {
    let budget = crate::memory_budget::shared_status();
    let simd = crate::hw_matrix::detect_cpu_simd_features()
        .into_iter()
        .map(|feature| feature.to_owned())
        .collect::<Vec<String>>();
    HostTelemetry {
        os: std::env::consts::OS.to_owned(),
        architecture: std::env::consts::ARCH.to_owned(),
        cpu_cores: crate::memory_budget::host_cpu_cores(),
        simd_features: simd,
        budget_mode: budget.mode.label().to_owned(),
        ram_total_bytes: budget.measured_system_total,
        ram_available_bytes: budget.measured_system_available,
        system_ceiling_bytes: budget.system_ceiling,
        accelerator_ceiling_bytes: budget.accelerator_ceiling,
        parallel_encodes: budget.runtime_limits.parallel_encodes,
        software_caps_lifted: budget.runtime_limits.software_caps_lifted,
        unified_memory: budget.unified,
    }
}

/// Run the soak.
pub fn run(options: &SoakOptions) -> R<SoakReport> {
    if options.iterations == 0 {
        return Err("The soak needs at least one iteration".into());
    }
    if options.scenario == SoakScenario::Capture && options.seconds == 0 {
        return Err("The capture soak duration must be at least 1 second".into());
    }
    // Apply saved R16 resource mode settings (`studio.json`) and
    // `DISC_LIBRARY_MEMORY_BUDGET_*` environment variables before snapshotting
    // host telemetry so CLI and MCP runs enforce and report identical budgets.
    crate::engine_cli::sync_memory_budget_settings()?;
    // Populate compute discovery once before host telemetry and iterations so
    // fresh CLI runs never report a stale "Accelerator probe pending" route.
    let _ = crate::accelerator::probe();

    // Validate static invocation preconditions upfront so misconfigured runs
    // fail fast while mid-soak runtime errors are recorded per iteration.
    match options.scenario {
        SoakScenario::Verify => {}
        SoakScenario::Movie => {
            let source = options
                .source
                .as_ref()
                .ok_or("The movie soak needs a source to process")?;
            if !source.exists() {
                return Err(format!(
                    "The movie soak source does not exist: {}",
                    source.display()
                ));
            }
            if source.is_file() && !crate::file_convert::is_convertible_input(source) {
                return Err(format!(
                    "The movie soak source is not a media file the product converts: {}",
                    source.display()
                ));
            }
            let destination = movie_destination(options);
            std::fs::create_dir_all(&destination).map_err(|e| {
                format!(
                    "The soak could not create the output folder {}: {e}",
                    destination.display()
                )
            })?;
        }
        SoakScenario::Capture => {
            let _ = capture_settings(options)?;
            let destination = capture_destination(options);
            std::fs::create_dir_all(&destination).map_err(|e| {
                format!(
                    "The soak could not create the capture folder {}: {e}",
                    destination.display()
                )
            })?;
        }
    }

    let host = host_telemetry();
    let mut iterations = Vec::with_capacity(options.iterations);
    for index in 0..options.iterations {
        let mut iteration = match options.scenario {
            SoakScenario::Verify => verify_iteration(options, index),
            SoakScenario::Movie => movie_iteration(options, index),
            SoakScenario::Capture => capture_iteration(options, index),
        };
        iteration.read_memory();
        iterations.push(iteration);
    }
    Ok(summarize(options.scenario, host, iterations))
}

fn movie_destination(options: &SoakOptions) -> PathBuf {
    options
        .destination
        .clone()
        .unwrap_or_else(|| crate::queue::home().join("soak"))
}

fn capture_destination(options: &SoakOptions) -> PathBuf {
    options
        .destination
        .clone()
        .unwrap_or_else(|| crate::queue::home().join("soak").join("capture"))
}

fn summarize(
    scenario: SoakScenario,
    host: HostTelemetry,
    iterations: Vec<IterationTelemetry>,
) -> SoakReport {
    let total_ms = iterations.iter().map(|i| i.elapsed_ms).sum();
    let min_ms = iterations.iter().map(|i| i.elapsed_ms).min().unwrap_or(0);
    let max_ms = iterations.iter().map(|i| i.elapsed_ms).max().unwrap_or(0);
    let mean_ms = if iterations.is_empty() {
        0
    } else {
        total_ms / iterations.len() as u64
    };
    let accelerator_iterations = iterations
        .iter()
        .filter(|i| i.path == ExecutionPath::Accelerator)
        .count();
    let cpu_fallback_iterations = iterations
        .iter()
        .filter(|i| i.path == ExecutionPath::CpuFallback)
        .count();
    let failed_iterations = iterations.iter().filter(|i| i.failure.is_some()).count();
    SoakReport {
        scenario,
        host,
        iterations,
        total_ms,
        min_ms,
        max_ms,
        mean_ms,
        accelerator_iterations,
        cpu_fallback_iterations,
        failed_iterations,
    }
}

/// Repeat the product's hardware matrix verification.
fn verify_iteration(options: &SoakOptions, index: usize) -> IterationTelemetry {
    let started = Instant::now();
    let mut iteration = IterationTelemetry::new(index + 1);
    match crate::hw_matrix::run_hw_verify(options.quick) {
        Ok(report) => {
            iteration.elapsed_ms = started.elapsed().as_millis() as u64;
            apply_verify_report(&mut iteration, &report);
            iteration.read_accelerator_route();
        }
        Err(reason) => {
            iteration.elapsed_ms = started.elapsed().as_millis() as u64;
            iteration.failure = Some(reason);
            iteration.read_accelerator_route();
        }
    }
    iteration
}

/// Apply a hardware verification report to an iteration telemetry record,
/// enforcing truthful hardware vs software encoder classification and
/// non-zero failure reporting whenever `verified` is not `true`.
fn apply_verify_report(iteration: &mut IterationTelemetry, report: &Value) {
    iteration.fact("verified", report["verified"].clone());
    iteration.fact("checks_passed", report["checks_passed"].clone());
    iteration.fact("checks_total", report["checks_total"].clone());
    iteration.fact("checks", report["checks"].clone());
    iteration.fact("accelerator_devices", report["compute"]["devices"].clone());
    iteration.fact("has_npu", report["compute"]["has_npu"].clone());
    iteration.fact(
        "live_capture_architecture",
        report["vsr"]["resolved_live_capture_architecture"].clone(),
    );
    iteration.fact(
        "measured_fps",
        report["vsr"]["smoke_benchmark"]["measured_fps"].clone(),
    );
    let probe = report["encoders"]["hardware"]["live_hw_encoder_probe"].clone();
    iteration.fact("hardware_encoder_probe", probe.clone());

    let probe_ok = probe["ok"].as_bool() == Some(true);
    let probe_hardware = probe["hardware"].as_bool();
    if probe_ok && probe_hardware != Some(false) {
        let encoder_name = probe["encoder"]
            .as_str()
            .unwrap_or("hardware encoder")
            .to_owned();
        let interface = probe["interface"]
            .as_str()
            .or_else(|| report["encoders"]["hardware"]["platform"].as_str())
            .unwrap_or("hardware")
            .to_owned();
        iteration.path = ExecutionPath::Accelerator;
        iteration.accelerator_selected = format!("{interface}:{encoder_name}");
        iteration.fallback_reason = None;
        iteration.fact("hardware_encoder", json!(encoder_name));
        iteration.fact(
            "execution_receipt",
            json!({
                "used_accelerator": true,
                "engine": encoder_name,
                "interface": interface,
                "hardware": true,
            }),
        );
    } else {
        iteration.path = ExecutionPath::CpuFallback;
        let reason = if probe["skipped"].as_bool().unwrap_or(false) {
            "The live hardware encoder probe was skipped in the quick run".to_owned()
        } else if probe_ok && probe_hardware == Some(false) {
            let encoder_name = probe["encoder"].as_str().unwrap_or("software MFT");
            iteration.fact("software_encoder", json!(encoder_name));
            format!(
                "Platform opened a software encoder ({encoder_name}); no hardware encoder executed"
            )
        } else {
            probe["fallback"]
                .as_str()
                .unwrap_or("The software encoder carried the work")
                .to_owned()
        };
        iteration.fallback_reason = Some(reason.clone());
        iteration.fact(
            "execution_receipt",
            json!({
                "used_accelerator": false,
                "engine": "cpu",
                "hardware": false,
                "fallback_reason": reason,
            }),
        );
    }

    if report["verified"].as_bool() != Some(true) {
        let mut failed_checks: Vec<String> = report["checks"]
            .as_object()
            .map(|checks| {
                checks
                    .iter()
                    .filter(|(_, passed)| passed.as_bool() != Some(true))
                    .map(|(name, _)| name.clone())
                    .collect()
            })
            .unwrap_or_default();
        failed_checks.sort();
        iteration.failure = Some(if failed_checks.is_empty() {
            "Hardware verification checks failed (verified=false)".to_owned()
        } else {
            format!(
                "Hardware verification failed checks: {}",
                failed_checks.join(", ")
            )
        });
    }
}

/// Apply a measured execution receipt from the product's conversion, disc, or
/// capture paths onto an iteration telemetry record.
fn apply_execution_receipt(
    iteration: &mut IterationTelemetry,
    receipt: &crate::quality::ExecutionReceipt,
) {
    if receipt.used_accelerator {
        iteration.path = ExecutionPath::Accelerator;
        iteration.accelerator_selected = receipt
            .neural_accelerator
            .clone()
            .or_else(|| receipt.hardware_encoder.clone())
            .unwrap_or_else(|| receipt.engine.clone());
        iteration.fallback_reason = None;
    } else {
        iteration.path = ExecutionPath::CpuFallback;
        iteration.fallback_reason = receipt
            .fallback_reason
            .clone()
            .or_else(|| Some(format!("Executed on CPU ({})", receipt.engine)));
    }
    iteration.fact(
        "execution_receipt",
        json!({
            "used_accelerator": receipt.used_accelerator,
            "engine": receipt.engine,
            "hardware_encoder": receipt.hardware_encoder,
            "neural_accelerator": receipt.neural_accelerator,
            "fallback_reason": receipt.fallback_reason,
        }),
    );
}

/// Repeat the product's full-movie processing path over a source.
fn movie_iteration(options: &SoakOptions, index: usize) -> IterationTelemetry {
    let started = Instant::now();
    let mut iteration = IterationTelemetry::new(index + 1);
    let outcome = (|| -> R<()> {
        let source = options
            .source
            .as_ref()
            .ok_or("The movie soak needs a source to process")?;
        if !source.exists() {
            return Err(format!(
                "The movie soak source does not exist: {}",
                source.display()
            ));
        }
        let destination = movie_destination(options);
        std::fs::create_dir_all(&destination).map_err(|e| {
            format!(
                "The soak could not create the output folder {}: {e}",
                destination.display()
            )
        })?;
        if source.is_dir() {
            disc_iteration(options, source, &destination, &mut iteration)
        } else {
            file_iteration(options, source, &destination, index, &mut iteration)
        }
    })();
    if let Err(reason) = outcome {
        if iteration.failure.is_none() {
            iteration.failure = Some(reason);
        }
    }
    iteration.elapsed_ms = started.elapsed().as_millis() as u64;
    iteration.read_accelerator_route();
    iteration
}

/// Process an optical disc with the product's own disc job.
fn disc_iteration(
    options: &SoakOptions,
    source: &Path,
    destination: &Path,
    iteration: &mut IterationTelemetry,
) -> R<()> {
    let drive = crate::disc::drives()
        .into_iter()
        .find(|drive| drive.root == source)
        .ok_or_else(|| {
            format!(
                "The movie soak found no optical drive at {}",
                source.display()
            )
        })?;
    let mut config = crate::queue::Config::load();
    config.dest = destination.display().to_string();
    if let Some(height) = options.height {
        config.height = height;
    }
    // A repeated run keeps the disc in the drive between iterations.
    config.eject = false;
    let mut job = crate::queue::Job::new(source.to_path_buf(), Some(drive));
    job.duplicate_resolution = crate::queue::DuplicateResolution::SaveSideBySide;
    let (tx, rx) = std::sync::mpsc::channel();
    job.spawn(tx, config, false);
    let mut last = None;
    for update in rx {
        last = Some(update);
    }
    let Some(update) = last else {
        iteration.failure = Some("The disc job reported nothing".to_owned());
        return Ok(());
    };
    iteration.fact("phase", update.phase.clone().into());
    iteration.fact("note", update.note.clone().into());
    iteration.fact("title", update.label.clone().into());
    if update.phase == "Saved" {
        iteration.bytes_written = file_size(&update.saved);
        iteration.frames = count_output_video_frames(&update.saved);
        iteration.fact("output", update.saved.display().to_string().into());
        if let Some(receipt) = update.execution_receipt.as_ref() {
            apply_execution_receipt(iteration, receipt);
        } else {
            let fallback_receipt = crate::quality::ExecutionReceipt {
                used_accelerator: false,
                engine: "cpu".to_owned(),
                hardware_encoder: None,
                neural_accelerator: None,
                fallback_reason: Some(
                    "Disc job completed without an accelerator execution receipt".to_owned(),
                ),
            };
            apply_execution_receipt(iteration, &fallback_receipt);
        }
    } else {
        iteration.failure = Some(format!(
            "The disc job ended in {}: {}",
            update.phase, update.note
        ));
    }
    Ok(())
}

/// Process a media file with the product's own conversion pipeline.
fn file_iteration(
    options: &SoakOptions,
    source: &Path,
    destination: &Path,
    index: usize,
    iteration: &mut IterationTelemetry,
) -> R<()> {
    if !crate::file_convert::is_convertible_input(source) {
        return Err(format!(
            "The movie soak source is not a media file the product converts: {}",
            source.display()
        ));
    }
    let stem = source
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let is_audio = crate::file_convert::is_audio_only_input(source);
    let target_ext = if is_audio {
        source
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| matches!(e.as_str(), "wav" | "flac" | "m4a" | "ac3"))
            .unwrap_or_else(|| "flac".to_owned())
    } else {
        "mp4".to_owned()
    };
    let target = destination.join(format!("{stem}-soak-{}.{target_ext}", index + 1));
    let mut request = crate::file_convert::ConvertRequest::new(source.to_path_buf(), target.clone());
    request.quality = crate::restoration::Quality::parse("high", "balanced")?;
    request.height = options.height.unwrap_or(0);
    let mut last_stage = String::new();
    let outcome = crate::file_convert::convert_file_with_receipt(&request, |pct| {
        last_stage = format!("{pct:.0}%");
        Ok(())
    });
    match outcome {
        Ok((message, receipt)) => {
            iteration.bytes_written = file_size(&target);
            iteration.frames = if is_audio {
                0
            } else {
                count_output_video_frames(&target)
            };
            iteration.fact("output", target.display().to_string().into());
            iteration.fact("output_kind", json!(if is_audio { "audio" } else { "video" }));
            iteration.fact("stage", last_stage.into());
            iteration.fact("message", message.into());
            apply_execution_receipt(iteration, &receipt);
        }
        Err(reason) => iteration.failure = Some(reason),
    }
    Ok(())
}

/// Count the encoded video pictures in an output file produced by the soak.
fn count_output_video_frames(path: &Path) -> u64 {
    if !path.is_file() {
        return 0;
    }
    if let Ok(tracks) = crate::media_pipeline::mp4::read_tracks(path) {
        if let Some(video) = tracks.iter().find(|t| t.is_video()) {
            return video.sizes.len() as u64;
        }
    }
    if let Ok(info) = crate::media_pipeline::source::probe(path) {
        if info.video != 0 && info.ticks > 0 && info.fps.0 > 0 && info.fps.1 > 0 {
            let estimated = (u128::from(info.ticks) * u128::from(info.fps.0))
                / (10_000_000u128 * u128::from(info.fps.1));
            return estimated.max(1) as u64;
        }
    }
    0
}

struct ResolvedCaptureConfig {
    settings: crate::screen_capture::config::EngineSettings,
    raw_endpoints: Vec<String>,
    redacted_endpoints: Vec<String>,
}

fn resolve_capture_route(raw_endpoints: &[String]) -> crate::screen_capture::engine::EngineMode {
    if raw_endpoints.is_empty() {
        crate::screen_capture::engine::EngineMode::Basic
    } else {
        crate::screen_capture::engine::EngineMode::Studio
    }
}

fn redact_stream_field(raw: &str) -> String {
    let parts = crate::screen_capture::studio::recorder::collect_stream_endpoints(raw, "");
    if parts.is_empty() {
        String::new()
    } else {
        parts
            .iter()
            .map(|url| crate::screen_capture::studio::recorder::redact_stream_url(url))
            .collect::<Vec<String>>()
            .join("; ")
    }
}

/// Remove raw streaming URLs, RTMP/RTMPS stream keys, and query secrets from
/// diagnostic text so credentials never leak into soak reports or responses.
fn sanitize_stream_secrets(text: &str, raw_endpoints: &[String]) -> String {
    let mut cleaned = text.to_owned();
    for raw in raw_endpoints {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let redacted = crate::screen_capture::studio::recorder::redact_stream_url(trimmed);
        cleaned = cleaned.replace(trimmed, &redacted);
        if let Some((_, query)) = trimmed.split_once('?') {
            if !query.is_empty() {
                cleaned = cleaned.replace(query, "***");
            }
        }
        let without_query = trimmed.split('?').next().unwrap_or(trimmed);
        if let Some(after_scheme) = without_query.split_once("://").map(|(_, rest)| rest) {
            let segments: Vec<&str> = after_scheme.split('/').collect();
            // RTMP/RTMPS endpoints carry `host/app/stream_key` (3+ segments).
            if segments.len() >= 3 {
                let tail = segments[2..].join("/");
                if !tail.is_empty() {
                    cleaned = cleaned.replace(&tail, "***");
                }
            }
        }
    }
    cleaned
}

/// Repeat the product's live capture and publish path.
fn capture_iteration(options: &SoakOptions, index: usize) -> IterationTelemetry {
    let started = Instant::now();
    let mut iteration = IterationTelemetry::new(index + 1);
    let resolved = match capture_settings(options) {
        Ok(resolved) => resolved,
        Err(reason) => {
            iteration.elapsed_ms = started.elapsed().as_millis() as u64;
            iteration.failure = Some(reason);
            iteration.read_accelerator_route();
            return iteration;
        }
    };
    let destination = capture_destination(options);
    if let Err(e) = std::fs::create_dir_all(&destination) {
        iteration.elapsed_ms = started.elapsed().as_millis() as u64;
        iteration.failure = Some(format!(
            "The soak could not create the capture folder {}: {e}",
            destination.display()
        ));
        iteration.read_accelerator_route();
        return iteration;
    }

    let mode = resolve_capture_route(&resolved.raw_endpoints);
    let primary_redacted = resolved
        .redacted_endpoints
        .first()
        .cloned()
        .unwrap_or_default();
    iteration.fact("capture_mode", json!(mode.label()));
    iteration.fact("stream_endpoint", json!(primary_redacted));
    iteration.fact("stream_endpoints", json!(resolved.redacted_endpoints));
    match mode {
        crate::screen_capture::engine::EngineMode::Basic => {
            iteration.fact("frames_per_second", resolved.settings.basic.fps.into());
            if let Some(height) = options.height {
                iteration.fact("requested_height", height.into());
            }
            basic_capture(
                &resolved.settings,
                &destination,
                index,
                options.seconds,
                &mut iteration,
            );
        }
        crate::screen_capture::engine::EngineMode::Studio => {
            iteration.fact("frames_per_second", resolved.settings.studio.fps.into());
            iteration.fact(
                "requested_height",
                resolved.settings.studio.output_height.into(),
            );
            studio_capture(
                &resolved.settings,
                &resolved.raw_endpoints,
                &destination,
                index,
                options.seconds,
                &mut iteration,
            );
        }
    }
    iteration.elapsed_ms = started.elapsed().as_millis() as u64;
    iteration.read_accelerator_route();
    iteration
}

/// The capture settings the product resolves for the run, with the soak's own
/// frame rate and picture height applied when the operator asked for them.
fn capture_settings(options: &SoakOptions) -> R<ResolvedCaptureConfig> {
    let mut settings = crate::screen_capture::config::EngineSettings::load();
    let config = crate::queue::Config::load();
    let runtime_reg = crate::engine_cli::runtime_settings()?;
    crate::screen_capture::settings::promote_extra(&mut settings, &config.extra);
    crate::screen_capture::settings::apply_studio(&mut settings, &runtime_reg)?;
    crate::screen_capture::settings::apply_overrides(&mut settings);
    if let Some(fps) = options.fps {
        settings.basic.fps = fps;
        settings.studio.fps = fps;
    }
    if let Some(height) = options.height {
        if height == 0 || height % 2 != 0 {
            return Err(format!(
                "The soak picture height must be a positive even number: {height}"
            ));
        }
        settings.basic.upscale_target = Some(height);
        settings.studio.upscale_target = Some(height);
        settings.studio.output_height = height;
    }
    settings.validate()?;
    let extra_endpoints_raw = runtime_reg
        .get_text("stream.extra_endpoints")
        .unwrap_or_default();
    let raw_endpoints = crate::screen_capture::studio::recorder::collect_stream_endpoints(
        &settings.studio.stream_endpoint,
        &extra_endpoints_raw,
    );
    let redacted_endpoints = raw_endpoints
        .iter()
        .map(|url| crate::screen_capture::studio::recorder::redact_stream_url(url))
        .collect();
    Ok(ResolvedCaptureConfig {
        settings,
        raw_endpoints,
        redacted_endpoints,
    })
}

/// Record with the product's automatic capture mode.
fn basic_capture(
    settings: &crate::screen_capture::config::EngineSettings,
    destination: &Path,
    index: usize,
    seconds: u64,
    iteration: &mut IterationTelemetry,
) {
    let name = format!("soak-{}", index + 1);
    match crate::screen_capture::engine::start_capture(
        crate::screen_capture::engine::EngineMode::Basic,
        settings,
        destination,
        &name,
    ) {
        Ok(handle) => {
            std::thread::sleep(std::time::Duration::from_secs(seconds));
            match handle.stop() {
                Ok(summary) => apply_basic_summary(iteration, &summary),
                Err(reason) => iteration.failure = Some(reason),
            }
        }
        Err(reason) => iteration.failure = Some(reason),
    }
}

fn apply_basic_summary(
    iteration: &mut IterationTelemetry,
    summary: &crate::screen_capture::engine::CaptureSummary,
) {
    iteration.frames = summary.frames;
    iteration.bytes_written = file_size(&summary.output);
    iteration.fact("mode", summary.mode.label().into());
    iteration.fact("backend", summary.backend.clone().into());
    iteration.fact("output", summary.output.display().to_string().into());
    iteration.fact("recorded_ms", summary.duration_ms.into());
    if summary.output_width > 0 && summary.output_height > 0 {
        iteration.fact("output_width", summary.output_width.into());
        iteration.fact("output_height", summary.output_height.into());
    }
    let receipt = crate::quality::ExecutionReceipt {
        used_accelerator: summary.hardware_accelerated,
        engine: summary.encoder_receipt.clone(),
        hardware_encoder: summary
            .hardware_accelerated
            .then(|| summary.encoder_receipt.clone()),
        neural_accelerator: None,
        fallback_reason: summary.fallback_reason.clone(),
    };
    apply_execution_receipt(iteration, &receipt);
}

/// Record with the product's studio mode, which carries the live publish path.
fn studio_capture(
    settings: &crate::screen_capture::config::EngineSettings,
    raw_endpoints: &[String],
    destination: &Path,
    index: usize,
    seconds: u64,
    iteration: &mut IterationTelemetry,
) {
    let name = format!("soak-{}", index + 1);
    match crate::screen_capture::studio::recorder::start_studio_capture_with_pause(
        settings,
        destination.to_path_buf(),
        &name,
        None,
        None,
        None,
    ) {
        Ok(handle) => {
            std::thread::sleep(std::time::Duration::from_secs(seconds));
            match handle.stop() {
                Ok(summary) => apply_studio_summary(iteration, &summary, raw_endpoints),
                Err(reason) => {
                    iteration.failure = Some(sanitize_stream_secrets(&reason, raw_endpoints));
                }
            }
        }
        Err(reason) => {
            iteration.failure = Some(sanitize_stream_secrets(&reason, raw_endpoints));
        }
    }
}

fn apply_studio_summary(
    iteration: &mut IterationTelemetry,
    summary: &crate::screen_capture::studio::recorder::StudioSummary,
    raw_endpoints: &[String],
) {
    let mut all_raw: Vec<String> = raw_endpoints.to_vec();
    if let Some(stream) = &summary.stream {
        for ep in crate::screen_capture::studio::recorder::collect_stream_endpoints(stream, "") {
            if !all_raw.contains(&ep) {
                all_raw.push(ep);
            }
        }
    }
    let redacted_stream = summary
        .stream
        .as_deref()
        .map(redact_stream_field)
        .filter(|s| !s.is_empty());
    let sanitized_failure = summary
        .stream_failure
        .as_deref()
        .map(|reason| sanitize_stream_secrets(reason, &all_raw));
    let sanitized_backend = sanitize_stream_secrets(&summary.backend, &all_raw);

    iteration.frames = summary.frames;
    iteration.bytes_written = file_size(&summary.output);
    iteration.fact("backend", sanitized_backend.into());
    iteration.fact("output", summary.output.display().to_string().into());
    iteration.fact("recorded_ms", summary.duration_ms.into());
    if summary.output_width > 0 && summary.output_height > 0 {
        iteration.fact("output_width", summary.output_width.into());
        iteration.fact("output_height", summary.output_height.into());
    }
    iteration.fact("stream", redacted_stream.into());
    iteration.fact("stream_failure", sanitized_failure.clone().into());
    if let Some(reason) = sanitized_failure {
        iteration.failure = Some(format!("Live stream publish failed: {reason}"));
    }
    let receipt = crate::quality::ExecutionReceipt {
        used_accelerator: summary.hardware_accelerated,
        engine: summary.encoder_receipt.clone(),
        hardware_encoder: summary
            .hardware_accelerated
            .then(|| summary.encoder_receipt.clone()),
        neural_accelerator: None,
        fallback_reason: summary.fallback_reason.clone(),
    };
    apply_execution_receipt(iteration, &receipt);
}

fn file_size(path: &Path) -> u64 {
    std::fs::metadata(path)
        .ok()
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
        .unwrap_or(0)
}

/// The JSON report of a soak.
pub fn report_json(report: &SoakReport) -> Value {
    json!({
        "scenario": report.scenario.id(),
        "label": report.scenario.label(),
        "host": {
            "os": report.host.os,
            "architecture": report.host.architecture,
            "cpu_cores": report.host.cpu_cores,
            "simd_features": report.host.simd_features,
            "budget_mode": report.host.budget_mode,
            "ram_total_bytes": report.host.ram_total_bytes,
            "ram_available_bytes": report.host.ram_available_bytes,
            "system_ceiling_bytes": report.host.system_ceiling_bytes,
            "accelerator_ceiling_bytes": report.host.accelerator_ceiling_bytes,
            "parallel_encodes": report.host.parallel_encodes,
            "software_caps_lifted": report.host.software_caps_lifted,
            "unified_memory": report.host.unified_memory,
        },
        "summary": {
            "iterations": report.iterations.len(),
            "total_ms": report.total_ms,
            "min_ms": report.min_ms,
            "max_ms": report.max_ms,
            "mean_ms": report.mean_ms,
            "accelerator_iterations": report.accelerator_iterations,
            "cpu_fallback_iterations": report.cpu_fallback_iterations,
            "failed_iterations": report.failed_iterations,
        },
        "iterations": report.iterations.iter().map(|iteration| json!({
            "index": iteration.index,
            "elapsed_ms": iteration.elapsed_ms,
            "path": iteration.path.id(),
            "accelerator_requested": iteration.accelerator_requested,
            "accelerator_selected": iteration.accelerator_selected,
            "fallback_reason": iteration.fallback_reason,
            "bytes_written": iteration.bytes_written,
            "frames": iteration.frames,
            "available_parallelism": iteration.available_parallelism,
            "ram_available_bytes": iteration.ram_available_bytes,
            "accelerator_available_bytes": iteration.accelerator_available_bytes,
            "facts": iteration.facts.iter().map(|(name, value)| (name.clone(), value.clone())).collect::<serde_json::Map<String, Value>>(),
            "failure": iteration.failure,
        })).collect::<Vec<Value>>(),
    })
}

/// The text a run prints.
pub fn summary_text(report: &SoakReport) -> String {
    let mut lines = Vec::new();
    lines.push(format!("Soak: {}", report.scenario.label()));
    lines.push(format!(
        "Iterations: {} ({} on an accelerator, {} on the CPU)",
        report.iterations.len(),
        report.accelerator_iterations,
        report.cpu_fallback_iterations
    ));
    lines.push(format!(
        "Timing: {} ms total, {} ms shortest, {} ms mean, {} ms longest",
        report.total_ms, report.min_ms, report.mean_ms, report.max_ms
    ));
    lines.push(format!(
        "Host: {} {} with {} cores, {} bytes of system memory, {} budget mode",
        report.host.os,
        report.host.architecture,
        report.host.cpu_cores,
        report.host.ram_total_bytes,
        report.host.budget_mode
    ));
    for iteration in &report.iterations {
        let mut line = format!(
            "  iteration {}: {} ms on the {}",
            iteration.index,
            iteration.elapsed_ms,
            iteration.path.label()
        );
        if iteration.frames > 0 {
            line.push_str(&format!(", {} pictures", iteration.frames));
        }
        if iteration.bytes_written > 0 {
            line.push_str(&format!(", {} bytes", iteration.bytes_written));
        }
        if let Some(reason) = &iteration.fallback_reason {
            line.push_str(&format!(" ({reason})"));
        }
        if let Some(reason) = &iteration.failure {
            line.push_str(&format!(" (failed: {reason})"));
        }
        lines.push(line);
    }
    lines.join("\n")
}

fn parse_rpc_u64(args: &Value, field: &str) -> R<Option<u64>> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("The soak field {field} must be a non-negative integer")),
    }
}

fn parse_rpc_u32(args: &Value, field: &str) -> R<Option<u32>> {
    match parse_rpc_u64(args, field)? {
        None => Ok(None),
        Some(value) => u32::try_from(value)
            .map(Some)
            .map_err(|_| format!("The soak field {field} exceeds 32-bit unsigned integer range: {value}")),
    }
}

fn parse_rpc_usize(args: &Value, field: &str) -> R<Option<usize>> {
    match parse_rpc_u64(args, field)? {
        None => Ok(None),
        Some(value) => usize::try_from(value)
            .map(Some)
            .map_err(|_| format!("The soak field {field} exceeds supported integer range: {value}")),
    }
}

fn parse_rpc_bool(args: &Value, field: &str) -> R<Option<bool>> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("The soak field {field} must be a boolean")),
    }
}

fn parse_rpc_string(args: &Value, field: &str) -> R<Option<String>> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|s| Some(s.to_owned()))
            .ok_or_else(|| format!("The soak field {field} must be a string")),
    }
}

/// Run a soak from the headless surface: the arguments name the scenario and
/// the run, and the measurements come back as JSON.
pub fn rpc(args: &Value) -> R<Value> {
    let scenario = args["scenario"]
        .as_str()
        .and_then(SoakScenario::parse)
        .ok_or_else(|| format!("Choose a soak scenario: {}", scenario_names()))?;
    let mut options = SoakOptions {
        scenario,
        ..SoakOptions::default()
    };
    if let Some(value) = parse_rpc_usize(args, "iterations")? {
        options.iterations = value;
    }
    if let Some(value) = parse_rpc_bool(args, "quick")? {
        options.quick = value;
    }
    if let Some(value) = parse_rpc_string(args, "source")? {
        options.source = Some(PathBuf::from(value));
    }
    if let Some(value) = parse_rpc_string(args, "destination")? {
        options.destination = Some(PathBuf::from(value));
    }
    if let Some(value) = parse_rpc_u64(args, "seconds")? {
        options.seconds = value;
    }
    if let Some(value) = parse_rpc_u32(args, "fps")? {
        options.fps = Some(value);
    }
    if let Some(value) = parse_rpc_u32(args, "height")? {
        options.height = Some(value);
    }
    if let Some(value) = parse_rpc_string(args, "report")? {
        options.report = Some(PathBuf::from(value));
    }
    let report = run(&options)?;
    if let Some(path) = options.report.as_ref() {
        write_report(path, &report)?;
    }
    Ok(report_json(&report))
}

/// Run a soak from the command line: the scenario name, then its flags.
pub fn cli(args: &[String]) -> R<String> {
    let (name, rest) = match args.split_first() {
        Some((name, rest)) => (name, rest),
        None => return Err(format!("The soak needs a scenario: {}", scenario_names())),
    };
    let scenario = SoakScenario::parse(name)
        .ok_or_else(|| format!("Unknown soak scenario {name}. Use {}", scenario_names()))?;
    run_cli(scenario, rest)
}

/// The scenarios the harness carries, by name.
pub fn scenario_names() -> String {
    SoakScenario::ALL
        .iter()
        .map(|scenario| scenario.id())
        .collect::<Vec<&str>>()
        .join(", ")
}

/// Run a soak from the command line with the scenario already chosen.
pub fn run_cli(scenario: SoakScenario, args: &[String]) -> R<String> {
    let options = options_from_args(scenario, args)?;
    let report = run(&options)?;
    if let Some(path) = options.report.as_ref() {
        write_report(path, &report)?;
    }
    let text = summary_text(&report);
    if report.succeeded() {
        Ok(text)
    } else {
        Err(format!(
            "{text}\n{} of the {} iterations failed",
            report.failed_iterations,
            report.iterations.len()
        ))
    }
}

/// Write the JSON report of a soak.
pub fn write_report(path: &Path, report: &SoakReport) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "The soak could not create the report folder {}: {e}",
                    parent.display()
                )
            })?;
        }
    }
    let text = serde_json::to_string_pretty(&report_json(report))
        .map_err(|e| format!("The soak could not encode the report: {e}"))?;
    std::fs::write(path, text)
        .map_err(|e| format!("The soak could not write the report {}: {e}", path.display()))
}

fn parse_bool_flag(flag: &str, raw: &str) -> R<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!(
            "{flag} expects a boolean value (true or false): {raw}"
        )),
    }
}

/// Read the flags of a soak run.
fn options_from_args(scenario: SoakScenario, args: &[String]) -> R<SoakOptions> {
    let mut options = SoakOptions {
        scenario,
        ..SoakOptions::default()
    };
    let mut index = 0usize;
    while index < args.len() {
        let arg = args[index].clone();
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
            None => (arg.clone(), None),
        };
        if name == "--soak-quick" || name == "--quick" {
            options.quick = match inline.as_deref() {
                None => true,
                Some(raw) => parse_bool_flag(&name, raw)?,
            };
            index += 1;
            continue;
        }
        let mut value = inline;
        if value.is_none() {
            match args.get(index + 1) {
                Some(next) if !next.starts_with("--") => {
                    value = Some(next.clone());
                    index += 1;
                }
                _ => return Err(format!("{name} needs a value")),
            }
        }
        let value = value.unwrap_or_default();
        match name.as_str() {
            "--soak-iterations" | "--iterations" => {
                options.iterations = value
                    .parse::<usize>()
                    .map_err(|_| format!("The soak iteration count must be a number: {value}"))?;
            }
            "--soak-source" | "--source" => options.source = Some(PathBuf::from(value)),
            "--soak-destination" | "--destination" => options.destination = Some(PathBuf::from(value)),
            "--soak-seconds" | "--seconds" => {
                options.seconds = value
                    .parse::<u64>()
                    .map_err(|_| format!("The soak duration must be a number: {value}"))?;
            }
            "--soak-fps" | "--fps" => {
                options.fps = Some(
                    value
                        .parse::<u32>()
                        .map_err(|_| format!("The soak frame rate must be a number: {value}"))?,
                );
            }
            "--soak-height" | "--height" => {
                options.height = Some(
                    value
                        .parse::<u32>()
                        .map_err(|_| format!("The soak picture height must be a number: {value}"))?,
                );
            }
            "--soak-report" | "--report" => options.report = Some(PathBuf::from(value)),
            other => return Err(format!("Unknown soak flag {other}")),
        }
        index += 1;
    }
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scenarios_are_named_for_the_product() {
        assert_eq!(SoakScenario::ALL.len(), 3);
        assert_eq!(SoakScenario::parse("verify"), Some(SoakScenario::Verify));
        assert_eq!(SoakScenario::parse("Movie"), Some(SoakScenario::Movie));
        assert_eq!(SoakScenario::parse("capture"), Some(SoakScenario::Capture));
        assert_eq!(SoakScenario::parse("nothing"), None);
        assert_ne!(SoakScenario::Verify, SoakScenario::Movie);
    }

    #[test]
    fn a_soak_needs_at_least_one_iteration() {
        let options = SoakOptions {
            scenario: SoakScenario::Verify,
            iterations: 0,
            ..SoakOptions::default()
        };
        assert!(run(&options).is_err());
    }

    #[test]
    fn the_host_telemetry_names_the_cpu_and_the_memory_in_force() {
        let host = host_telemetry();
        assert!(host.cpu_cores >= 1);
        assert!(host.ram_total_bytes > 0);
        assert!(!host.budget_mode.is_empty());
        assert!(!host.simd_features.is_empty());
    }

    #[test]
    fn the_flags_read_the_run_away() {
        let args = [
            "--soak-iterations".to_owned(),
            "4".to_owned(),
            "--soak-quick".to_owned(),
            "--soak-source".to_owned(),
            "/tmp/movie.mkv".to_owned(),
            "--soak-report=/tmp/report.json".to_owned(),
        ];
        let options = options_from_args(SoakScenario::Movie, &args).expect("the flags parse");
        assert_eq!(options.iterations, 4);
        assert!(options.quick);
        assert_eq!(options.source, Some(PathBuf::from("/tmp/movie.mkv")));
        assert_eq!(options.report, Some(PathBuf::from("/tmp/report.json")));
    }

    #[test]
    fn an_unknown_flag_is_refused() {
        let args = ["--soak-nothing".to_owned()];
        assert!(options_from_args(SoakScenario::Verify, &args).is_err());
    }

    #[test]
    fn a_missing_flag_value_is_refused() {
        let args = ["--soak-iterations".to_owned()];
        assert!(options_from_args(SoakScenario::Verify, &args).is_err());
    }

    #[test]
    fn the_report_carries_the_measurements_of_every_iteration() {
        let report = summarize(
            SoakScenario::Verify,
            host_telemetry(),
            vec![
                IterationTelemetry {
                    index: 1,
                    elapsed_ms: 100,
                    path: ExecutionPath::Accelerator,
                    accelerator_requested: "auto".to_owned(),
                    accelerator_selected: "gpu".to_owned(),
                    fallback_reason: None,
                    bytes_written: 10,
                    frames: 5,
                    available_parallelism: 8,
                    ram_available_bytes: 1_000,
                    accelerator_available_bytes: 2_000,
                    facts: vec![("checks_passed".to_owned(), json!(5))],
                    failure: None,
                },
                IterationTelemetry {
                    index: 2,
                    elapsed_ms: 300,
                    path: ExecutionPath::CpuFallback,
                    accelerator_requested: "auto".to_owned(),
                    accelerator_selected: "cpu".to_owned(),
                    fallback_reason: Some("The software encoder carried the work".to_owned()),
                    bytes_written: 0,
                    frames: 0,
                    available_parallelism: 8,
                    ram_available_bytes: 900,
                    accelerator_available_bytes: 0,
                    facts: Vec::new(),
                    failure: Some("The capture could not start".to_owned()),
                },
            ],
        );
        assert_eq!(report.iterations.len(), 2);
        assert_eq!(report.total_ms, 400);
        assert_eq!(report.min_ms, 100);
        assert_eq!(report.max_ms, 300);
        assert_eq!(report.mean_ms, 200);
        assert_eq!(report.accelerator_iterations, 1);
        assert_eq!(report.cpu_fallback_iterations, 1);
        assert_eq!(report.failed_iterations, 1);
        assert!(!report.succeeded());
        let text = serde_json::to_string(&report_json(&report)).expect("the report encodes");
        assert!(text.contains("\"cpu\""));
        assert!(text.contains("The capture could not start"));
    }

    #[test]
    fn the_verification_soak_measures_every_iteration_on_the_cpu() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-verify-cpu");
        let options = SoakOptions {
            scenario: SoakScenario::Verify,
            iterations: 2,
            quick: true,
            ..SoakOptions::default()
        };
        let report = run(&options).expect("the verification soak runs");
        assert_eq!(report.iterations.len(), 2);
        assert!(report.succeeded(), "{:?}", report.iterations);
        assert_eq!(report.accelerator_iterations, 0);
        assert_eq!(report.cpu_fallback_iterations, 2);
        assert!(report.total_ms >= report.mean_ms);
        for iteration in &report.iterations {
            assert!(iteration.elapsed_ms > 0);
            assert_eq!(iteration.path, ExecutionPath::CpuFallback);
            assert!(
                iteration.fallback_reason.is_some(),
                "the quick run has no accelerator receipt: {iteration:?}"
            );
            assert!(iteration
                .facts
                .iter()
                .any(|(name, _)| name == "checks_passed"));
            assert!(!iteration.accelerator_selected.is_empty());
            assert!(iteration.available_parallelism >= 1);
            assert!(iteration.ram_available_bytes > 0);
        }
        let text = summary_text(&report);
        assert!(text.contains("Hardware verification"));
        assert!(text.contains("on the CPU"));
    }

    #[test]
    fn the_movie_soak_processes_a_source_through_the_product_pipeline() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-movie-file");
        let root = std::env::temp_dir().join(format!("soak-bench-movie-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the soak folder is created");
        let source = root.join("title.mp4");
        let frames = vec![
            vec![80u8; 64 * 64 * 3],
            vec![120u8; 64 * 64 * 3],
            vec![90u8; 64 * 64 * 3],
        ];
        let samples = (0..5_760)
            .map(|i| (i as f32 / 5_760.0) - 0.5)
            .collect::<Vec<f32>>();
        let clip = crate::footage::Clip {
            width: 64,
            height: 64,
            fps: (25, 1),
            frames,
            audio: vec![crate::audio_mastering::Soundtrack::new(48_000, 1, samples)],
        };
        crate::footage::write(&source, &clip, 400).expect("the source is written");
        let options = SoakOptions {
            scenario: SoakScenario::Movie,
            iterations: 1,
            source: Some(source),
            destination: Some(root.join("out")),
            ..SoakOptions::default()
        };
        let report = run(&options).expect("the movie soak runs");
        assert_eq!(report.iterations.len(), 1);
        let iteration = &report.iterations[0];
        assert!(
            iteration.failure.is_none(),
            "the conversion failed: {:?}",
            iteration.failure
        );
        assert!(iteration.bytes_written > 0);
        assert_eq!(
            iteration.frames, 3,
            "movie soak must count output video pictures"
        );
        assert!(iteration.elapsed_ms > 0);
        assert!(
            !iteration
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("Accelerator probe pending"),
            "fresh soak must not report pending accelerator probe: {iteration:?}"
        );
        assert!(root.join("out").join("title-soak-1.mp4").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_capture_soak_records_the_truthful_outcome() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-capture");
        let root = std::env::temp_dir().join(format!("soak-bench-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let options = SoakOptions {
            scenario: SoakScenario::Capture,
            iterations: 1,
            seconds: 1,
            destination: Some(root.clone()),
            ..SoakOptions::default()
        };
        let report = run(&options).expect("the capture soak runs");
        assert_eq!(report.iterations.len(), 1);
        let iteration = &report.iterations[0];
        assert!(
            !iteration
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("Accelerator probe pending"),
            "fresh capture soak must not report pending accelerator probe: {iteration:?}"
        );
        if crate::screen_capture::basic::recording_supported() {
            assert!(
                iteration.failure.is_none(),
                "the recording failed: {:?}",
                iteration.failure
            );
            assert!(iteration.frames > 0);
        } else {
            assert!(
                iteration.failure.is_some(),
                "a host without a display must report the failure"
            );
            assert!(
                !iteration.facts.iter().any(|(k, _)| k == "output_height"),
                "failed basic capture must not fabricate output_height: {:?}",
                iteration.facts
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_soak_writes_its_report() {
        let root = std::env::temp_dir().join(format!("soak-bench-report-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the report folder is created");
        let path = root.join("report.json");
        let report = summarize(SoakScenario::Capture, host_telemetry(), Vec::new());
        write_report(&path, &report).expect("the report is written");
        let text = std::fs::read_to_string(&path).expect("the report is read");
        let parsed: Value = serde_json::from_str(&text).expect("the report is JSON");
        assert_eq!(parsed["scenario"], json!("capture"));
        assert_eq!(parsed["summary"]["iterations"], json!(0));
        assert!(parsed["host"]["cpu_cores"].as_u64().unwrap_or(0) >= 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_command_line_soak_runs_the_verification() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-cli-verify");
        let args = [
            "--soak-iterations".to_owned(),
            "1".to_owned(),
            "--soak-quick".to_owned(),
        ];
        let text = run_cli(SoakScenario::Verify, &args).expect("the soak runs");
        assert!(text.contains("Soak: Hardware verification"));
        assert!(text.contains("iteration 1"));
    }

    #[test]
    fn the_headless_soak_reports_its_measurements() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-rpc-verify");
        let args = json!({"scenario": "verify", "iterations": 1, "quick": true});
        let report = rpc(&args).expect("the soak runs");
        assert_eq!(report["scenario"], json!("verify"));
        assert_eq!(report["summary"]["iterations"], json!(1));
        assert!(report["host"]["cpu_cores"].as_u64().unwrap_or(0) >= 1);
        assert!(report["iterations"][0]["elapsed_ms"].as_u64().unwrap_or(0) > 0);
        assert_eq!(report["iterations"][0]["path"], json!("cpu"));
    }

    #[test]
    fn the_headless_soak_refuses_an_unknown_scenario() {
        assert!(rpc(&json!({"scenario": "nothing"})).is_err());
    }

    #[test]
    fn the_soak_tool_is_served_over_the_product_mcp_and_direct_jsonrpc_surfaces() {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("soak-served");
        let dest = data.path.join("dest");
        std::fs::create_dir_all(&dest).expect("the destination folder is created");
        let mut state = crate::bridge::State::default();
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut cfg = crate::queue::Config::load();
        cfg.dest = dest.display().to_string();
        cfg.watch = cfg.dest.clone();
        cfg.mcp = true;
        let endpoint = state.configure(&cfg, tx);
        let addr = endpoint
            .strip_prefix("http://")
            .expect("the endpoint names the host")
            .strip_suffix("/mcp")
            .expect("the endpoint names the path")
            .to_owned();
        state.update(&[]);
        let request = |body: &str| {
            let mut socket = TcpStream::connect(&addr).expect("the server accepts");
            write!(
                socket,
                "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
                state.key,
                body.len()
            )
            .expect("the request is written");
            let mut reply = String::new();
            socket.read_to_string(&mut reply).expect("the reply is read");
            reply
        };
        let list = request(r#"{"jsonrpc":"2.0","method":"tools/list","id":1}"#);
        assert!(list.contains("soak.run"), "{list}");
        let call = request(
            r#"{"jsonrpc":"2.0","method":"tools/call","id":2,"params":{"name":"soak.run","arguments":{"scenario":"verify","iterations":1,"quick":true}}}"#,
        );
        assert!(call.contains("\"scenario\":\"verify\""), "{call}");
        assert!(call.contains("\"path\":\"cpu\""), "{call}");

        // Direct JSON-RPC dispatch parity alongside accelerator.* and denoise_grain.process.
        let direct = request(
            r#"{"jsonrpc":"2.0","method":"soak.run","id":3,"params":{"scenario":"verify","iterations":1,"quick":true}}"#,
        );
        assert!(direct.contains("\"scenario\":\"verify\""), "{direct}");
        assert!(direct.contains("\"path\":\"cpu\""), "{direct}");

        // Overflowing u32 parameter rejected over direct JSON-RPC instead of silently coerced.
        let overflow = request(
            r#"{"jsonrpc":"2.0","method":"soak.run","id":4,"params":{"scenario":"capture","iterations":1,"seconds":1,"fps":5000000000}}"#,
        );
        assert!(overflow.contains("\"error\""), "{overflow}");
        assert!(overflow.contains("-32602"), "{overflow}");
    }

    #[test]
    fn run_syncs_saved_yolo_memory_budget_settings() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("soak-budget-sync");
        let mut reg = crate::settings_registry::SettingsRegistry::default();
        reg.set_user(
            "memory_budget.mode",
            crate::settings_registry::SettingValue::Text("yolo".to_owned()),
        )
        .expect("set yolo");
        std::fs::write(
            data.path.join("studio.json"),
            serde_json::to_string_pretty(&reg.to_json()).expect("encode studio.json"),
        )
        .expect("write studio.json");

        let options = SoakOptions {
            scenario: SoakScenario::Verify,
            iterations: 1,
            quick: true,
            ..SoakOptions::default()
        };
        let report = run(&options).expect("soak runs under saved YOLO budget");
        assert_eq!(report.host.budget_mode, "YOLO");
        assert!(report.host.software_caps_lifted);
        assert!(report.host.parallel_encodes >= 32);

        // Clean up back to standard so sibling in-process tests start cleanly.
        reg.set_user(
            "memory_budget.mode",
            crate::settings_registry::SettingValue::Text("standard".to_owned()),
        )
        .expect("set standard");
        std::fs::write(
            data.path.join("studio.json"),
            serde_json::to_string_pretty(&reg.to_json()).expect("encode studio.json"),
        )
        .expect("write studio.json");
        let _ = crate::engine_cli::sync_memory_budget_settings();
    }

    #[test]
    fn verify_classifies_windows_software_mft_as_cpu_and_true_hw_as_accelerator() {
        let sw_mft_report = json!({
            "verified": true,
            "checks_passed": 5,
            "checks_total": 5,
            "checks": {"cpu_memory_budget": true},
            "compute": {"devices": [], "has_npu": false},
            "vsr": {
                "resolved_live_capture_architecture": "srvgg",
                "smoke_benchmark": {"measured_fps": 30.0}
            },
            "encoders": {
                "hardware": {
                    "platform": "windows_media_foundation",
                    "live_hw_encoder_probe": {
                        "ok": true,
                        "hardware": false,
                        "encoder": "H264 Encoder MFT",
                        "codec": "H.264"
                    }
                }
            }
        });
        let mut sw_iter = IterationTelemetry::new(1);
        apply_verify_report(&mut sw_iter, &sw_mft_report);
        assert_eq!(sw_iter.path, ExecutionPath::CpuFallback);
        assert!(sw_iter.failure.is_none());
        assert!(
            sw_iter
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("software encoder"),
            "{sw_iter:?}"
        );
        assert!(!sw_iter.facts.iter().any(|(k, _)| k == "hardware_encoder"));
        assert!(sw_iter.facts.iter().any(|(k, _)| k == "software_encoder"));

        let hw_report = json!({
            "verified": true,
            "checks_passed": 5,
            "checks_total": 5,
            "checks": {"cpu_memory_budget": true},
            "compute": {"devices": [], "has_npu": false},
            "vsr": {
                "resolved_live_capture_architecture": "srvgg",
                "smoke_benchmark": {"measured_fps": 120.0}
            },
            "encoders": {
                "hardware": {
                    "platform": "linux_nvenc_vulkan_vaapi",
                    "live_hw_encoder_probe": {
                        "ok": true,
                        "hardware": true,
                        "encoder": "NVIDIA NVENC H.264",
                        "interface": "NVENC"
                    }
                }
            }
        });
        let mut hw_iter = IterationTelemetry::new(2);
        apply_verify_report(&mut hw_iter, &hw_report);
        assert_eq!(hw_iter.path, ExecutionPath::Accelerator);
        assert!(hw_iter.fallback_reason.is_none());
        assert!(hw_iter.accelerator_selected.contains("NVENC"));
        assert!(hw_iter.facts.iter().any(|(k, _)| k == "hardware_encoder"));
    }

    #[test]
    fn execution_receipt_sets_accelerator_and_cpu_paths_truthfully() {
        let mut accel_iter = IterationTelemetry::new(1);
        let accel_receipt = crate::quality::ExecutionReceipt {
            used_accelerator: true,
            engine: "gpu (12 frames) + pure-rust CPU H.264 CABAC".to_owned(),
            hardware_encoder: None,
            neural_accelerator: Some("gpu (12 frames)".to_owned()),
            fallback_reason: None,
        };
        apply_execution_receipt(&mut accel_iter, &accel_receipt);
        assert_eq!(accel_iter.path, ExecutionPath::Accelerator);
        assert_eq!(accel_iter.accelerator_selected, "gpu (12 frames)");
        assert!(accel_iter.fallback_reason.is_none());

        let mut cpu_iter = IterationTelemetry::new(2);
        let cpu_receipt = crate::quality::ExecutionReceipt {
            used_accelerator: false,
            engine: "pure-rust CPU H.264 CABAC".to_owned(),
            hardware_encoder: None,
            neural_accelerator: None,
            fallback_reason: Some("Pure-Rust multicore CPU encode".to_owned()),
        };
        apply_execution_receipt(&mut cpu_iter, &cpu_receipt);
        assert_eq!(cpu_iter.path, ExecutionPath::CpuFallback);
        assert_eq!(
            cpu_iter.fallback_reason.as_deref(),
            Some("Pure-Rust multicore CPU encode")
        );
    }

    #[test]
    fn verify_failure_and_studio_stream_failure_mark_iteration_failed() {
        let failed_verify = json!({
            "verified": false,
            "checks_passed": 3,
            "checks_total": 5,
            "checks": {
                "cpu_memory_budget": true,
                "compute_discovery": true,
                "vsr_multiframe_upscale": true,
                "h264_encode_decode_roundtrip": false,
                "aac_stereo_encode": false
            },
            "compute": {"devices": [], "has_npu": false},
            "vsr": {
                "resolved_live_capture_architecture": "srvgg",
                "smoke_benchmark": {"measured_fps": 10.0}
            },
            "encoders": {
                "hardware": {
                    "live_hw_encoder_probe": {"skipped": true}
                }
            }
        });
        let mut v_iter = IterationTelemetry::new(1);
        apply_verify_report(&mut v_iter, &failed_verify);
        let v_err = v_iter
            .failure
            .as_deref()
            .expect("verified=false must record a failure");
        assert!(v_err.contains("aac_stereo_encode"), "{v_err}");
        assert!(v_err.contains("h264_encode_decode_roundtrip"), "{v_err}");
        let v_report = summarize(SoakScenario::Verify, host_telemetry(), vec![v_iter]);
        assert_eq!(v_report.failed_iterations, 1);
        assert!(!v_report.succeeded());

        let studio_summary = crate::screen_capture::studio::recorder::StudioSummary {
            output: PathBuf::from("/tmp/nonexistent-soak-studio.mp4"),
            frames: 45,
            duration_ms: 1500,
            backend: "Studio compositor; stream unavailable".to_owned(),
            stream: Some("rtmps://live.example.invalid/app/SUPER_SECRET_STREAM_KEY_12345".to_owned()),
            stream_failure: Some("RTMP connect failed for rtmps://live.example.invalid/app/SUPER_SECRET_STREAM_KEY_12345".to_owned()),
            output_width: 1920,
            output_height: 1080,
            hardware_accelerated: true,
            encoder_receipt: "live: HW NVENC (H.264); record: Pure-Rust MP4".to_owned(),
            fallback_reason: None,
        };
        let mut s_iter = IterationTelemetry::new(1);
        let raw_eps = vec![
            "rtmps://live.example.invalid/app/SUPER_SECRET_STREAM_KEY_12345".to_owned(),
        ];
        apply_studio_summary(&mut s_iter, &studio_summary, &raw_eps);
        assert_eq!(s_iter.path, ExecutionPath::Accelerator);
        assert!(
            s_iter.failure.is_some(),
            "studio stream_failure must fail the iteration"
        );
        let s_report = summarize(SoakScenario::Capture, host_telemetry(), vec![s_iter]);
        assert_eq!(s_report.failed_iterations, 1);
        assert!(!s_report.succeeded());

        // Secret stream key must never leak into JSON report or text summary.
        let json_str = serde_json::to_string(&report_json(&s_report)).expect("serialize report");
        let summary_str = summary_text(&s_report);
        assert!(
            !json_str.contains("SUPER_SECRET_STREAM_KEY_12345"),
            "secret leaked into JSON report: {json_str}"
        );
        assert!(
            !summary_str.contains("SUPER_SECRET_STREAM_KEY_12345"),
            "secret leaked into summary text: {summary_str}"
        );
        assert!(json_str.contains("rtmps://live.example.invalid:443/app/***"), "{json_str}");
    }

    #[test]
    fn simulcast_extra_endpoints_route_to_studio_and_redact_all_secrets() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("soak-extra-endpoints");
        let mut reg = crate::settings_registry::SettingsRegistry::default();
        reg.set_user(
            "stream.extra_endpoints",
            crate::settings_registry::SettingValue::Text(
                "rtmp://ingest-a.example.invalid/live/SECRET_KEY_A; srt://ingest-b.example.invalid:9000?passphrase=SECRET_PASSPHRASE_B; https://ingest-c.example.invalid/whip?token=SECRET_WHIP_C"
                    .to_owned(),
            ),
        )
        .expect("set extra_endpoints");
        std::fs::write(
            data.path.join("studio.json"),
            serde_json::to_string_pretty(&reg.to_json()).expect("encode studio.json"),
        )
        .expect("write studio.json");

        let options = SoakOptions {
            scenario: SoakScenario::Capture,
            iterations: 1,
            seconds: 1,
            height: Some(2160),
            ..SoakOptions::default()
        };
        let resolved = capture_settings(&options).expect("resolve capture settings");
        assert_eq!(resolved.raw_endpoints.len(), 3);
        assert_eq!(
            resolve_capture_route(&resolved.raw_endpoints),
            crate::screen_capture::engine::EngineMode::Studio,
            "simulcast extra_endpoints must route to studio capture"
        );
        assert_eq!(resolved.settings.basic.upscale_target, Some(2160));
        assert_eq!(resolved.settings.studio.upscale_target, Some(2160));
        assert_eq!(resolved.settings.studio.output_height, 2160);
        let joined = resolved.redacted_endpoints.join(" ");
        assert!(!joined.contains("SECRET_KEY_A"), "{joined}");
        assert!(!joined.contains("SECRET_PASSPHRASE_B"), "{joined}");
        assert!(!joined.contains("SECRET_WHIP_C"), "{joined}");
        assert!(joined.contains("rtmp://ingest-a.example.invalid:1935/live/***"), "{joined}");
        assert!(joined.contains("srt://ingest-b.example.invalid:9000"), "{joined}");
        assert!(joined.contains("whips://ingest-c.example.invalid:443/whip"), "{joined}");
    }

    #[test]
    fn file_size_returns_zero_for_directories_and_exact_size_for_files() {
        let root = std::env::temp_dir().join(format!("soak-filesize-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("create dir");
        assert_eq!(
            file_size(&root),
            0,
            "directory inode size must not be reported as bytes_written"
        );
        let file = root.join("clip.mp4");
        std::fs::write(&file, vec![0xABu8; 1337]).expect("write file");
        assert_eq!(file_size(&file), 1337);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cli_soak_quick_boolean_and_rpc_validation_reject_overflow_and_zero_seconds() {
        let parsed_false = options_from_args(
            SoakScenario::Verify,
            &["--soak-quick=false".to_owned(), "--soak-iterations=2".to_owned()],
        )
        .expect("parse --soak-quick=false");
        assert!(!parsed_false.quick);
        assert_eq!(parsed_false.iterations, 2);

        let parsed_true = options_from_args(SoakScenario::Verify, &["--quick=true".to_owned()])
            .expect("parse --quick=true");
        assert!(parsed_true.quick);

        assert!(
            options_from_args(SoakScenario::Verify, &["--soak-quick=maybe".to_owned()]).is_err()
        );

        assert!(
            rpc(&json!({"scenario": "capture", "iterations": 1, "seconds": 1, "fps": 5_000_000_000u64}))
                .is_err(),
            "overflowing fps must error instead of coercing to 0"
        );
        assert!(
            rpc(&json!({"scenario": "movie", "iterations": 1, "height": 5_000_000_000u64}))
                .is_err(),
            "overflowing height must error instead of coercing to 0"
        );
        assert!(
            rpc(&json!({"scenario": "verify", "iterations": -1})).is_err(),
            "negative iterations must error"
        );
        assert!(
            rpc(&json!({"scenario": "capture", "iterations": 1, "seconds": 0})).is_err(),
            "zero capture seconds must error"
        );
        assert!(
            run(&SoakOptions {
                scenario: SoakScenario::Capture,
                iterations: 1,
                seconds: 0,
                ..SoakOptions::default()
            })
            .is_err(),
            "capture soak with seconds == 0 must be rejected"
        );
    }

    #[test]
    fn movie_soak_continues_across_iteration_failures_and_handles_audio_only_inputs() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("soak-movie-continuation");
        let root = std::env::temp_dir().join(format!("soak-movie-cont-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let empty_dir = root.join("missing-drive");
        let out_dir = root.join("out");
        std::fs::create_dir_all(&empty_dir).expect("create dir");

        // Mid-soak / per-iteration failures must be recorded across all iterations instead of aborting.
        let fail_opts = SoakOptions {
            scenario: SoakScenario::Movie,
            iterations: 3,
            source: Some(empty_dir.clone()),
            destination: Some(out_dir.clone()),
            ..SoakOptions::default()
        };
        let fail_report = run(&fail_opts).expect("soak continues and returns failure report");
        assert_eq!(fail_report.iterations.len(), 3);
        assert_eq!(fail_report.failed_iterations, 3);
        assert!(!fail_report.succeeded());
        for iter in &fail_report.iterations {
            assert!(iter.failure.is_some());
        }

        // Audio-only WAV source converts cleanly to a matching audio output instead of .mp4.
        let wav_path = root.join("tone.wav");
        let sr = 48_000u32;
        let channels = 2u16;
        let samples_per_ch = 4_800usize; // 0.1s stereo
        let data_bytes = (samples_per_ch * usize::from(channels) * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * u32::from(channels) * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..samples_per_ch {
            let v = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(sr)).sin()
                * 12_000.0) as i16;
            wav.extend_from_slice(&v.to_le_bytes());
            wav.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&wav_path, &wav).expect("write wav");

        let audio_opts = SoakOptions {
            scenario: SoakScenario::Movie,
            iterations: 1,
            source: Some(wav_path),
            destination: Some(out_dir.clone()),
            ..SoakOptions::default()
        };
        let audio_report = run(&audio_opts).expect("audio movie soak runs");
        assert!(
            audio_report.succeeded(),
            "audio conversion failed: {:?}",
            audio_report.iterations
        );
        assert_eq!(audio_report.iterations[0].frames, 0);
        assert!(audio_report.iterations[0].bytes_written > 0);
        assert!(out_dir.join("tone-soak-1.wav").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }
}
