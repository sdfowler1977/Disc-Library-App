//! Integration tests for isolated, time-bounded DSP driver probing across
//! product worker binaries (`disc-library`, `disc-node`), coordinator timeouts,
//! settings validation, and compute device discovery.
//!
//! Production builds carry no simulated DSP success or arbitrary dispatch
//! callback; these integration tests exercise the real product worker entry
//! (`--disc-signal-probe-worker`), real isolated child process timeout/reaping
//! via `ProbeCoordinator` + `run_isolated_child_probe`, and real production
//! discovery/settings behavior.

use disc_library::settings_registry::{
    discover_compute_devices, discover_compute_devices_for, dsp_unavailable_reason, RegistryError,
    SettingValue, SettingsRegistry,
};
use disc_os_ffi::signal::{
    encode_report, run_isolated_child_probe, ProbeConfig, ProbeCoordinator, Report,
    CDSP_UNSIGNED_MODULE_REQUEST, PROBE_LIBRARY_ONLY_ARG, PROBE_TIMEOUT, PROBE_WORKER_ARG,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MODE_ENV: &str = "DISC_TEST_DSP_E2E_MODE";
const OUT_ENV: &str = "DISC_TEST_DSP_E2E_OUT";
const PID_ENV: &str = "DISC_TEST_DSP_E2E_PID";

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "disc-dsp-e2e-{tag}-{}-{id}.txt",
            std::process::id()
        )))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn build_child_worker_cmd(mode: &str, out_path: &Path, pid_path: Option<&Path>) -> Command {
    let exe = std::env::current_exe().expect("integration test binary path");
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("dsp_probe_e2e_child_worker")
        .arg("--nocapture")
        .env(MODE_ENV, mode)
        .env(OUT_ENV, out_path);
    if let Some(pid) = pid_path {
        cmd.env(PID_ENV, pid);
    } else {
        cmd.env_remove(PID_ENV);
    }
    cmd
}

#[test]
fn dsp_probe_e2e_child_worker() {
    let Ok(mode) = std::env::var(MODE_ENV) else {
        return;
    };
    if let Ok(pid_path) = std::env::var(PID_ENV) {
        let _ = std::fs::write(pid_path, std::process::id().to_string());
    }
    let out_path = std::env::var(OUT_ENV).expect("child worker output path");
    match mode.as_str() {
        "hang" => loop {
            std::thread::park();
        },
        "healthy" => {
            let report = Report {
                request: CDSP_UNSIGNED_MODULE_REQUEST,
                file: Ok("test/libcdsprpc.dll".to_string()),
                library: Ok("test/libcdsprpc.dll".to_string()),
                shell: Ok("installed CDSP unsigned shell present".to_string()),
                session: Ok("OEM unsigned CDSP request accepted".to_string()),
                queue: Ok("DSP queue request and completion verified".to_string()),
                transport: Ok("queue".to_string()),
                unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
            };
            std::fs::write(out_path, encode_report(&report)).expect("write child report");
        }
        "crash" => std::process::exit(99),
        other => panic!("unexpected child worker mode: {other}"),
    }
}

#[test]
fn product_disc_library_probe_worker_runs_isolated_and_bounded() {
    let exe = env!("CARGO_BIN_EXE_disc-library");

    // 1. Missing output path returns usage exit code 2 without starting UI/audio.
    let missing_status = Command::new(exe)
        .arg(PROBE_WORKER_ARG)
        .status()
        .expect("spawn disc-library probe worker without out path");
    assert_eq!(missing_status.code(), Some(2));

    // 2. Real product `--disc-signal-probe-worker <out_path>` runs once in an
    //    isolated, bounded process and emits a valid wire-format report.
    let out = TempFile::new("disc-library-worker");
    let mut cmd = Command::new(exe);
    cmd.arg(PROBE_WORKER_ARG).arg(out.path());
    let started = Instant::now();
    let result = run_isolated_child_probe(&mut cmd, out.path(), PROBE_TIMEOUT);
    let elapsed = started.elapsed();
    assert!(
        elapsed <= PROBE_TIMEOUT + Duration::from_secs(2),
        "disc-library probe worker exceeded timeout bound: {elapsed:?}"
    );
    match result {
        Ok(report) => {
            assert_eq!(report.request, CDSP_UNSIGNED_MODULE_REQUEST);
            #[cfg(not(windows))]
            {
                let reason = report
                    .unsigned
                    .expect_err("non-Windows product worker must report DSP unavailable");
                assert!(
                    reason.contains("Windows CDSP driver"),
                    "unexpected non-Windows worker reason: {reason}"
                );
            }
        }
        Err(err) => {
            // On a Windows host with a wedged driver, bounded timeout is a valid
            // scoped failure rather than a hang.
            #[cfg(windows)]
            assert!(
                err.contains("timed out") && err.contains("DSP unavailable"),
                "unexpected Windows worker error: {err}"
            );
            #[cfg(not(windows))]
            panic!("non-Windows product worker should produce report immediately: {err}");
        }
    }

    // 3. Real product `--disc-signal-probe-worker --library-only <dll> <out_path>`
    //    exits 0 and emits a valid framed library status file.
    let lib_out = TempFile::new("disc-library-libonly");
    let lib_status = Command::new(exe)
        .arg(PROBE_WORKER_ARG)
        .arg(PROBE_LIBRARY_ONLY_ARG)
        .arg("nonexistent_libcdsprpc.dll")
        .arg(lib_out.path())
        .status()
        .expect("spawn disc-library --library-only probe worker");
    assert!(lib_status.success(), "unexpected exit status: {lib_status}");
    let lib_text = std::fs::read_to_string(lib_out.path()).expect("read library status");
    assert!(
        lib_text.contains("DISC_SIGNAL_PROBE_REPORT")
            && lib_text.contains("library=err:")
            && lib_text.contains("END_DISC_SIGNAL_PROBE_REPORT"),
        "unexpected library-only output: {lib_text}"
    );
}

#[test]
fn product_disc_node_probe_worker_runs_isolated_and_bounded() {
    let exe = env!("CARGO_BIN_EXE_disc-node");
    let out = TempFile::new("disc-node-worker");
    let mut cmd = Command::new(exe);
    cmd.arg(PROBE_WORKER_ARG).arg(out.path());
    let result = run_isolated_child_probe(&mut cmd, out.path(), PROBE_TIMEOUT);
    match result {
        Ok(report) => {
            assert_eq!(report.request, CDSP_UNSIGNED_MODULE_REQUEST);
            #[cfg(not(windows))]
            assert!(report.unsigned.is_err());
        }
        Err(err) => {
            #[cfg(windows)]
            assert!(
                err.contains("timed out") && err.contains("DSP unavailable"),
                "unexpected Windows node worker error: {err}"
            );
            #[cfg(not(windows))]
            panic!("non-Windows disc-node worker should emit report: {err}");
        }
    }
}

#[test]
fn production_discovery_and_settings_keep_cpu_usable_without_fake_dsp_success() {
    let started = Instant::now();
    let discovered = discover_compute_devices();
    assert!(
        started.elapsed() <= PROBE_TIMEOUT + Duration::from_secs(5),
        "discover_compute_devices() exceeded bounded duration"
    );
    assert!(
        discovered.iter().any(|d| d.id == "cpu" && d.available),
        "CPU baseline must remain available: {discovered:?}"
    );

    let mut registry = SettingsRegistry::new();
    registry
        .set_user("enc.device", SettingValue::Text("cpu".to_owned()))
        .expect("cpu setting remains usable");
    registry
        .set_user("enc.device", SettingValue::Text("auto".to_owned()))
        .expect("auto setting remains usable");

    let for_dsp = discover_compute_devices_for("dsp");
    assert!(for_dsp.iter().any(|d| d.id == "cpu" && d.available));

    #[cfg(not(windows))]
    {
        assert!(
            !discovered.iter().any(|d| d.id == "dsp" && d.available),
            "non-Windows production discovery must never report fake DSP availability"
        );
        let scoped = dsp_unavailable_reason().expect("non-Windows DSP unavailable reason");
        assert!(scoped.contains("Windows CDSP driver"), "{scoped}");

        let err = registry
            .set_user("enc.device", SettingValue::Text("dsp".to_owned()))
            .expect_err("non-Windows production build must refuse enc.device=dsp");
        match err {
            RegistryError::Refused { key, reason } => {
                assert_eq!(key, "enc.device");
                assert!(
                    reason.contains("unavailable") && reason.contains("Windows CDSP driver"),
                    "{reason}"
                );
            }
            other => panic!("expected RegistryError::Refused, got {other:?}"),
        }

        let dispatch_err = disc_os_ffi::signal::dispatch(&[0.5; 4], 2, 2, 1)
            .expect_err("non-Windows production dispatch must fail truthfully");
        assert!(
            dispatch_err.contains("Windows CDSP driver"),
            "{dispatch_err}"
        );
    }
}

#[test]
fn isolated_child_coordinator_bounds_hang_reaps_worker_and_recovers() {
    let coord = Arc::new(ProbeCoordinator::new());
    let spawns = Arc::new(AtomicUsize::new(0));
    let healthy = Arc::new(AtomicBool::new(false));
    let config = ProbeConfig {
        timeout: Duration::from_millis(200),
        failure_cooldown: Duration::from_secs(10),
    };

    // 1. Concurrent callers share one isolated worker and get bounded timeout.
    let started = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..6 {
        let coord = Arc::clone(&coord);
        let spawns = Arc::clone(&spawns);
        let healthy = Arc::clone(&healthy);
        handles.push(std::thread::spawn(move || {
            let is_healthy = healthy.load(Ordering::SeqCst);
            coord.probe_with(config, u64::from(is_healthy), false, |timeout| {
                spawns.fetch_add(1, Ordering::SeqCst);
                let out = TempFile::new("coord-hang");
                let pid_file = TempFile::new("coord-pid");
                let mut cmd = build_child_worker_cmd("hang", out.path(), Some(pid_file.path()));
                match run_isolated_child_probe(&mut cmd, out.path(), timeout) {
                    Ok(report) => report,
                    Err(err) => Report::unavailable(err),
                }
            })
        }));
    }
    for handle in handles {
        let report = handle.join().expect("thread joined");
        let reason = report.unsigned.expect_err("hanging worker must fail");
        assert!(
            reason.contains("timed out") && reason.contains("DSP unavailable"),
            "{reason}"
        );
    }
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(spawns.load(Ordering::SeqCst), 1);

    // 2. Repeated calls during cooldown reuse cached failure without spawning workers.
    for _ in 0..8 {
        let report = coord.probe_with(config, 0, false, |_| {
            spawns.fetch_add(1, Ordering::SeqCst);
            unreachable!("cooldown must suppress re-spawn")
        });
        assert!(report.unsigned.is_err());
    }
    assert_eq!(spawns.load(Ordering::SeqCst), 1);

    // 3. Crashing worker yields scoped abnormal-exit failure.
    let crash_out = TempFile::new("coord-crash");
    let mut crash_cmd = build_child_worker_cmd("crash", crash_out.path(), None);
    let crash_err =
        run_isolated_child_probe(&mut crash_cmd, crash_out.path(), Duration::from_secs(5))
            .expect_err("crashing worker must fail");
    assert!(
        crash_err.contains("exited abnormally") && crash_err.contains("DSP unavailable"),
        "{crash_err}"
    );

    // 4. Recovery when driver fingerprint changes and worker succeeds.
    healthy.store(true, Ordering::SeqCst);
    let recovered = coord.probe_with(config, 1, false, |timeout| {
        spawns.fetch_add(1, Ordering::SeqCst);
        let out = TempFile::new("coord-healthy");
        let mut cmd = build_child_worker_cmd("healthy", out.path(), None);
        match run_isolated_child_probe(&mut cmd, out.path(), timeout) {
            Ok(report) => report,
            Err(err) => Report::unavailable(err),
        }
    });
    assert!(recovered.unsigned.is_ok(), "{recovered:?}");
    assert!(coord.snapshot().refresh_error.is_none());
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
}
