//! The soak benchmark through the shipped command line.
//!
//! The run needs no accelerator and starts no other program: the verification
//! scenario repeats the product's own hardware matrix harness on the CPU.

use std::path::PathBuf;
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "disc-library-soak-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

fn disc_cmd(data: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env_clear().env("DISC_LIBRARY_DATA", data);
    if let Ok(cuda) = std::env::var("CUDA_VISIBLE_DEVICES") {
        cmd.env("CUDA_VISIBLE_DEVICES", cuda);
    }
    cmd
}

#[test]
fn the_soak_benchmark_runs_from_the_command_line() {
    let tmp = scratch("cli");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("the data folder is created");
    let report = tmp.join("report.json");
    let run = disc_cmd(&data)
        .args([
            "--hw-soak",
            "verify",
            "--soak-iterations",
            "2",
            "--soak-quick",
            "--soak-report",
        ])
        .arg(&report)
        .output()
        .expect("run disc-library --hw-soak verify");
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "the soak ran: {text}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(text.contains("Soak: Hardware verification"), "{text}");
    assert!(text.contains("iteration 1"), "{text}");
    assert!(text.contains("iteration 2"), "{text}");
    let written = std::fs::read_to_string(&report).expect("the report is written");
    let parsed: serde_json::Value = serde_json::from_str(&written).expect("the report is JSON");
    assert_eq!(parsed["scenario"], serde_json::json!("verify"));
    assert_eq!(parsed["summary"]["iterations"], serde_json::json!(2));
    assert_eq!(parsed["summary"]["failed_iterations"], serde_json::json!(0));
    assert_eq!(parsed["iterations"][0]["path"], serde_json::json!("cpu"));
    assert_eq!(parsed["iterations"][1]["path"], serde_json::json!("cpu"));
    assert!(
        parsed["host"]["cpu_cores"].as_u64().unwrap_or(0) >= 1,
        "the host telemetry names the CPU topology"
    );
    assert!(
        !parsed["host"]["budget_mode"].as_str().unwrap_or("").is_empty(),
        "the host telemetry names the resource mode"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn the_soak_benchmark_refuses_an_unknown_scenario() {
    let tmp = scratch("unknown");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("the data folder is created");
    let run = disc_cmd(&data)
        .args(["--hw-soak", "nothing"])
        .output()
        .expect("run disc-library --hw-soak nothing");
    assert!(!run.status.success(), "the unknown scenario is refused");
    let text = String::from_utf8_lossy(&run.stderr);
    assert!(text.contains("verify, movie, capture"), "{text}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn the_verification_soak_runs_from_the_hardware_verification_path() {
    let tmp = scratch("hw-verify");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("the data folder is created");
    let run = disc_cmd(&data)
        .args([
            "--hw-verify",
            "--soak",
            "--soak-iterations",
            "1",
            "--soak-quick",
        ])
        .output()
        .expect("run disc-library --hw-verify --soak");
    let text = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "the soak ran: {text}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(text.contains("Soak: Hardware verification"), "{text}");
    assert!(text.contains("iteration 1"), "{text}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_soak_honors_saved_budget_modes_and_env_vars() {
    let tmp = scratch("budget-parity");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("create data folder");

    // Persist memory_budget.mode=yolo via --settings-set.
    let set_yolo = disc_cmd(&data)
        .args(["--settings-set", "memory_budget.mode=yolo"])
        .output()
        .expect("set yolo budget mode");
    assert!(
        set_yolo.status.success(),
        "settings-set yolo failed: {}{}",
        String::from_utf8_lossy(&set_yolo.stdout),
        String::from_utf8_lossy(&set_yolo.stderr)
    );

    let yolo_report = tmp.join("yolo.json");
    let run_yolo = disc_cmd(&data)
        .args([
            "--hw-soak",
            "verify",
            "--soak-iterations",
            "1",
            "--soak-quick",
            "--soak-report",
        ])
        .arg(&yolo_report)
        .output()
        .expect("run --hw-soak verify with saved yolo");
    assert!(
        run_yolo.status.success(),
        "saved yolo soak failed: {}{}",
        String::from_utf8_lossy(&run_yolo.stdout),
        String::from_utf8_lossy(&run_yolo.stderr)
    );
    let yolo_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&yolo_report).expect("read yolo report"))
            .expect("parse yolo report");
    assert_eq!(yolo_json["host"]["budget_mode"], serde_json::json!("YOLO"));
    assert_eq!(
        yolo_json["host"]["software_caps_lifted"],
        serde_json::json!(true)
    );
    assert!(
        yolo_json["host"]["parallel_encodes"].as_u64().unwrap_or(0) >= 32,
        "{yolo_json}"
    );

    // Persist memory_budget.mode=performance via --settings-set.
    let set_perf = disc_cmd(&data)
        .args(["--settings-set", "memory_budget.mode=performance"])
        .output()
        .expect("set performance budget mode");
    assert!(set_perf.status.success());

    let perf_report = tmp.join("perf.json");
    let run_perf = disc_cmd(&data)
        .args([
            "--hw-soak",
            "verify",
            "--soak-iterations",
            "1",
            "--soak-quick",
            "--soak-report",
        ])
        .arg(&perf_report)
        .output()
        .expect("run --hw-soak verify with saved performance");
    assert!(run_perf.status.success());
    let perf_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&perf_report).expect("read perf report"))
            .expect("parse perf report");
    assert_eq!(
        perf_json["host"]["budget_mode"],
        serde_json::json!("Performance")
    );

    // Override via DISC_LIBRARY_MEMORY_BUDGET_MODE=yolo on fresh data dir via --hw-verify --soak.
    let env_data = tmp.join("env-data");
    std::fs::create_dir_all(&env_data).expect("create env data folder");
    let env_report = tmp.join("env-yolo.json");
    let run_env = disc_cmd(&env_data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_MODE", "yolo")
        .args([
            "--hw-verify",
            "--soak",
            "--soak-iterations",
            "1",
            "--soak-quick",
            "--soak-report",
        ])
        .arg(&env_report)
        .output()
        .expect("run --hw-verify --soak with env yolo");
    assert!(
        run_env.status.success(),
        "env yolo soak failed: {}{}",
        String::from_utf8_lossy(&run_env.stdout),
        String::from_utf8_lossy(&run_env.stderr)
    );
    let env_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&env_report).expect("read env report"))
            .expect("parse env report");
    assert_eq!(env_json["host"]["budget_mode"], serde_json::json!("YOLO"));
    assert_eq!(
        env_json["host"]["software_caps_lifted"],
        serde_json::json!(true)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_soak_quick_false_runs_live_encoder_probe_instead_of_skipping() {
    let tmp = scratch("quick-false");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("create data folder");
    let report = tmp.join("report.json");
    let run = disc_cmd(&data)
        .args([
            "--hw-soak",
            "verify",
            "--soak-iterations",
            "1",
            "--soak-quick=false",
            "--soak-report",
        ])
        .arg(&report)
        .output()
        .expect("run --hw-soak verify --soak-quick=false");
    assert!(
        run.status.success(),
        "soak quick=false failed: {}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&report).expect("read report"))
            .expect("parse report");
    let probe = &parsed["iterations"][0]["facts"]["hardware_encoder_probe"];
    assert_ne!(
        probe["skipped"],
        serde_json::json!(true),
        "--soak-quick=false must not skip live hardware encoder probe: {probe}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cli_capture_soak_redacts_stream_key_rejects_zero_seconds_and_avoids_stale_probe() {
    let tmp = scratch("capture-redaction");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("create data folder");

    // Zero capture seconds rejected cleanly.
    let zero_sec = disc_cmd(&data)
        .args(["--hw-soak", "capture", "--soak-iterations", "1", "--soak-seconds", "0"])
        .output()
        .expect("run capture with 0 seconds");
    assert!(
        !zero_sec.status.success(),
        "capture soak with --soak-seconds 0 must fail"
    );

    // Stream key redacted across report/stdout/stderr, no stale "Accelerator probe pending",
    // and report written across all iterations.
    let secret = "SUPER_SECRET_STREAM_KEY_12345";
    std::fs::write(
        data.join("capture-settings"),
        format!("cap.adv.endpoint=rtmps://live.example.invalid/app/{secret}\n"),
    )
    .expect("write capture-settings");
    let report = tmp.join("capture-report.json");
    let run = disc_cmd(&data)
        .args([
            "--hw-soak",
            "capture",
            "--soak-iterations",
            "2",
            "--soak-seconds",
            "1",
            "--soak-height",
            "2160",
            "--soak-report",
        ])
        .arg(&report)
        .output()
        .expect("run capture soak with secret endpoint");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    let written = std::fs::read_to_string(&report).expect("capture report written even on failure");
    assert!(!written.contains(secret), "secret leaked into report: {written}");
    assert!(!stdout.contains(secret), "secret leaked into stdout: {stdout}");
    assert!(!stderr.contains(secret), "secret leaked into stderr: {stderr}");
    assert!(
        !written.contains("Accelerator probe pending"),
        "fresh CLI run must not emit stale probe text: {written}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&written).expect("parse capture report");
    assert_eq!(parsed["summary"]["iterations"], serde_json::json!(2));
    assert_eq!(
        parsed["iterations"][0]["facts"]["stream_endpoint"],
        serde_json::json!("rtmps://live.example.invalid:443/app/***")
    );
    assert_eq!(
        parsed["iterations"][0]["facts"]["capture_mode"],
        serde_json::json!("Studio")
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
