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

#[test]
fn the_soak_benchmark_runs_from_the_command_line() {
    let tmp = scratch("cli");
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).expect("the data folder is created");
    let report = tmp.join("report.json");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", &data)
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
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", &data)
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
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", &data)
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
