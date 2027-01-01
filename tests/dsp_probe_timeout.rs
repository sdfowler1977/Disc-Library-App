//! Regression tests for isolated, time-bounded DSP driver probing across
//! settings validation, compute device discovery, and simulated DSP execution.
//!
//! These tests spawn a real isolated child process using the test binary itself
//! (`std::env::current_exe()`) to simulate a hanging loader, a healthy driver,
//! and recovery from hanging to healthy without ever loading the real OEM driver.

use disc_library::settings_registry::{
    discover_compute_devices, discover_compute_devices_for, dsp_unavailable_reason, RegistryError,
    SettingValue, SettingsRegistry,
};
use disc_os_ffi::signal::{
    encode_report, install_probe_simulation, probe_snapshot, refresh_probe, ProbeConfig,
    ProbeSimulation, Report, CDSP_UNSIGNED_MODULE_REQUEST,
};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MODE_ENV: &str = "DISC_TEST_DSP_E2E_MODE";
const OUT_ENV: &str = "DISC_TEST_DSP_E2E_OUT";

fn healthy_report() -> Report {
    Report {
        request: CDSP_UNSIGNED_MODULE_REQUEST,
        file: Ok("simulated/libcdsprpc.dll".to_string()),
        library: Ok("simulated/libcdsprpc.dll".to_string()),
        shell: Ok("installed CDSP unsigned shell present".to_string()),
        session: Ok("OEM unsigned CDSP request accepted".to_string()),
        queue: Ok("DSP queue request and completion verified".to_string()),
        transport: Ok("queue".to_string()),
        unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
    }
}

fn build_sim_worker_cmd(mode: &str, out_path: &Path) -> Result<Command, String> {
    let exe = std::env::current_exe().map_err(|err| err.to_string())?;
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("dsp_probe_sim_child_worker")
        .arg("--nocapture")
        .env(MODE_ENV, mode)
        .env(OUT_ENV, out_path);
    Ok(cmd)
}

#[test]
fn dsp_probe_sim_child_worker() {
    let Ok(mode) = std::env::var(MODE_ENV) else {
        return;
    };
    let out_path = std::env::var(OUT_ENV).expect("simulated worker output path");
    match mode.as_str() {
        "hang" => {
            // Simulate a wedged LoadLibrary holding the loader lock indefinitely.
            loop {
                std::thread::park();
            }
        }
        "healthy" => {
            std::fs::write(out_path, encode_report(&healthy_report()))
                .expect("write simulated healthy report");
        }
        other => panic!("unexpected simulated mode: {other}"),
    }
}

#[test]
fn hanging_dsp_loader_returns_bounded_scoped_reason_and_keeps_settings_and_discovery_usable() {
    let spawns = Arc::new(AtomicUsize::new(0));
    let spawns_cmd = Arc::clone(&spawns);

    let _guard = install_probe_simulation(ProbeSimulation {
        config: ProbeConfig {
            timeout: Duration::from_millis(200),
            failure_cooldown: Duration::from_secs(10),
        },
        fingerprint: Arc::new(|| 1),
        build_command: Arc::new(move |out_path| {
            spawns_cmd.fetch_add(1, Ordering::SeqCst);
            build_sim_worker_cmd("hang", out_path)
        }),
        dispatch: None,
        convolve: None,
    });

    // 1. discover_compute_devices() returns in bounded time, preserves CPU baseline,
    //    and reports DSP as unavailable rather than hanging forever.
    let started = Instant::now();
    let discovered = discover_compute_devices();
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(5),
        "discover_compute_devices() hung on wedged DSP loader: {elapsed:?}"
    );
    assert!(
        discovered.iter().any(|d| d.id == "cpu" && d.available),
        "CPU baseline must remain available: {discovered:?}"
    );
    assert!(
        !discovered.iter().any(|d| d.id == "dsp" && d.available),
        "wedged DSP must not be reported available: {discovered:?}"
    );
    assert_eq!(spawns.load(Ordering::SeqCst), 1);

    // 2. Scoped DSP unavailable reason is surfaced through discovery & settings.
    let scoped = dsp_unavailable_reason().expect("scoped DSP unavailable reason");
    assert!(
        scoped.contains("timed out") && scoped.contains("DSP unavailable"),
        "unexpected scoped reason: {scoped}"
    );

    let for_dsp = discover_compute_devices_for("dsp");
    assert!(for_dsp.iter().any(|d| d.id == "cpu" && d.available));
    assert!(!for_dsp.iter().any(|d| d.id == "dsp" && d.available));

    let mut registry = SettingsRegistry::new();
    let err = registry
        .set_user("enc.device", SettingValue::Text("dsp".to_owned()))
        .expect_err("wedged DSP must be refused by enc.device");
    match err {
        RegistryError::Refused { key, reason } => {
            assert_eq!(key, "enc.device");
            assert!(
                reason.contains("unavailable") && reason.contains("timed out"),
                "settings refusal must carry scoped timeout reason: {reason}"
            );
        }
        other => panic!("expected RegistryError::Refused, got {other:?}"),
    }

    // 3. CPU and auto settings remain usable and unaffected.
    registry
        .set_user("enc.device", SettingValue::Text("cpu".to_owned()))
        .expect("cpu setting remains usable");
    registry
        .set_user("enc.device", SettingValue::Text("auto".to_owned()))
        .expect("auto setting remains usable");

    // 4. Repeated probes during cooldown must not accumulate blocked child workers.
    for _ in 0..8 {
        let _ = discover_compute_devices();
        let _ = discover_compute_devices_for("dsp");
    }
    assert_eq!(
        spawns.load(Ordering::SeqCst),
        1,
        "repeated probes must not spawn additional blocked workers"
    );
}

#[test]
fn healthy_simulated_dsp_is_discovered_accepted_by_settings_and_dispatches() {
    let dispatches = Arc::new(AtomicUsize::new(0));
    let dispatches_cb = Arc::clone(&dispatches);

    let _guard = install_probe_simulation(ProbeSimulation {
        config: ProbeConfig {
            timeout: Duration::from_secs(5),
            failure_cooldown: Duration::from_secs(10),
        },
        fingerprint: Arc::new(|| 1),
        build_command: Arc::new(|out_path| build_sim_worker_cmd("healthy", out_path)),
        dispatch: Some(Arc::new(move |pixels, width, height, scale| {
            dispatches_cb.fetch_add(1, Ordering::SeqCst);
            assert_eq!(pixels.len(), width * height);
            assert_eq!(scale, 1);
            Ok(pixels.iter().map(|v| v * 0.5).collect())
        })),
        convolve: None,
    });

    let discovered = discover_compute_devices();
    assert!(
        discovered.iter().any(|d| d.id == "cpu" && d.available),
        "CPU must remain listed: {discovered:?}"
    );
    assert!(
        discovered
            .iter()
            .any(|d| d.id == "dsp" && d.backend == "dsp" && d.available),
        "healthy simulated DSP must be discovered: {discovered:?}"
    );
    assert!(dsp_unavailable_reason().is_none());

    let for_dsp = discover_compute_devices_for("dsp");
    assert!(for_dsp.iter().any(|d| d.id == "dsp" && d.available));

    let mut registry = SettingsRegistry::new();
    registry
        .set_user("enc.device", SettingValue::Text("dsp".to_owned()))
        .expect("healthy simulated DSP must be accepted by settings");
    assert_eq!(registry.get_text("enc.device").unwrap(), "dsp");

    let output = disc_os_ffi::signal::dispatch(&[0.2, 0.4, 0.6, 0.8], 2, 2, 1)
        .expect("healthy simulated DSP dispatch must succeed");
    assert_eq!(output, vec![0.1, 0.2, 0.3, 0.4]);
    assert_eq!(dispatches.load(Ordering::SeqCst), 1);
}

#[test]
fn dsp_discovery_and_settings_recover_after_hanging_driver_becomes_healthy() {
    let healthy = Arc::new(AtomicBool::new(false));
    let spawns = Arc::new(AtomicUsize::new(0));
    let dispatches = Arc::new(AtomicUsize::new(0));

    let healthy_fp = Arc::clone(&healthy);
    let healthy_cmd = Arc::clone(&healthy);
    let spawns_cmd = Arc::clone(&spawns);
    let dispatches_cb = Arc::clone(&dispatches);

    let _guard = install_probe_simulation(ProbeSimulation {
        config: ProbeConfig {
            timeout: Duration::from_millis(200),
            failure_cooldown: Duration::from_secs(10),
        },
        fingerprint: Arc::new(move || u64::from(healthy_fp.load(Ordering::SeqCst))),
        build_command: Arc::new(move |out_path| {
            spawns_cmd.fetch_add(1, Ordering::SeqCst);
            let mode = if healthy_cmd.load(Ordering::SeqCst) {
                "healthy"
            } else {
                "hang"
            };
            build_sim_worker_cmd(mode, out_path)
        }),
        dispatch: Some(Arc::new(move |pixels, _width, _height, _scale| {
            dispatches_cb.fetch_add(1, Ordering::SeqCst);
            Ok(pixels.to_vec())
        })),
        convolve: None,
    });

    // Phase 1: Driver hangs -> DSP unavailable with scoped timeout reason.
    let wedged = discover_compute_devices();
    assert!(!wedged.iter().any(|d| d.id == "dsp" && d.available));
    assert!(probe_snapshot().refresh_error.is_some());
    let mut registry = SettingsRegistry::new();
    let refused = registry
        .set_user("enc.device", SettingValue::Text("dsp".to_owned()))
        .expect_err("wedged DSP must be refused");
    assert!(refused.to_string().contains("timed out"), "{refused}");
    let dispatch_err = disc_os_ffi::signal::dispatch(&[0.5; 4], 2, 2, 1)
        .expect_err("wedged DSP dispatch must report scoped error");
    assert!(dispatch_err.contains("timed out"), "{dispatch_err}");

    // Phase 2: Driver becomes healthy -> explicit refresh and discovery recover.
    healthy.store(true, Ordering::SeqCst);
    let refreshed = refresh_probe();
    assert!(refreshed.unsigned.is_ok(), "{refreshed:?}");
    assert!(probe_snapshot().refresh_error.is_none());

    let recovered = discover_compute_devices();
    assert!(
        recovered.iter().any(|d| d.id == "dsp" && d.available),
        "recovered DSP must appear in discovery: {recovered:?}"
    );
    registry
        .set_user("enc.device", SettingValue::Text("dsp".to_owned()))
        .expect("recovered DSP must be accepted by settings");
    let out =
        disc_os_ffi::signal::dispatch(&[0.25; 4], 2, 2, 1).expect("recovered DSP must execute");
    assert_eq!(out, vec![0.25; 4]);
    assert_eq!(dispatches.load(Ordering::SeqCst), 1);
    assert_eq!(spawns.load(Ordering::SeqCst), 2);
}
