use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn workspace() -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "disc-widget-isolation-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(path.join("design/widgets")).unwrap();
    path
}

fn silent_wave(path: &std::path::Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&38u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8_000u32.to_le_bytes());
    bytes.extend_from_slice(&16_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&0i16.to_le_bytes());
    fs::write(path, bytes).unwrap();
}

#[test]
fn unrelated_operations_ignore_missing_and_stale_widget_declarations() {
    let binary = env!("CARGO_BIN_EXE_disc-library");
    let root = workspace();
    silent_wave(&root.join("sample.wav"));
    let widget = root.join("design/widgets/widget.disc-library.capture-studio.dzv3");
    for declaration in [
        None,
        Some(r#"{"content_digest":"sha256:stale"}"#),
        Some(r#"{"format":"unrelated","id":"other"}"#),
    ] {
        if let Some(text) = declaration {
            fs::write(&widget, text).unwrap();
        } else {
            let _ = fs::remove_file(&widget);
        }
        let output = Command::new(binary)
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &root)
            .arg("--memory-budget-status")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "unrelated status failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let inspect = Command::new(binary)
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &root)
            .arg("--metadata-tag-editor")
            .arg(r#"{"action":"inspect","source":"sample.wav"}"#)
            .output()
            .unwrap();
        assert!(
            inspect.status.success(),
            "inspect failed: {}",
            String::from_utf8_lossy(&inspect.stderr)
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn capture_operation_uses_its_embedded_binding_when_disk_copy_drifts() {
    let root = workspace();
    fs::write(
        root.join("design/widgets/widget.disc-library.capture-studio.dzv3"),
        r#"{"content_digest":"sha256:stale"}"#,
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &root)
        .args(["--capture-studio-widgets", "{}"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let state: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(state["state"].is_object());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn codec_restore_and_drive_operations_never_gate_on_declaration_digests() {
    let binary = env!("CARGO_BIN_EXE_disc-library");
    let root = workspace();
    fs::create_dir_all(root.join("design/pages")).unwrap();
    silent_wave(&root.join("sample.wav"));

    // Plant stale and malformed declaration artifacts in CWD across restore,
    // codec, and drive widget files. None may block runtime execution.
    for rel in [
        "design/pages/page.disc-library.restore.dzv3",
        "design/widgets/widget.disc-library.restore-presets.dzv3",
        "design/widgets/widget.disc-library.vhs-restore.dzv3",
        "design/widgets/widget.disc-library.hdr-color.dzv3",
        "design/widgets/widget.disc-library.encoder-telemetry.dzv3",
        "design/widgets/widget.disc-library.drive-health.dzv3",
        "design/widgets/widget.disc-library.network-delivery.dzv3",
    ] {
        fs::write(root.join(rel), r#"{"content_digest":"sha256:stale"}"#).unwrap();
    }

    // 1. --codec-widgets must succeed without gating on on-disk declaration digests.
    let codec = Command::new(binary)
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &root)
        .args(["--codec-widgets", "{}"])
        .output()
        .unwrap();
    assert!(
        codec.status.success(),
        "--codec-widgets must not fail on stale declarations: {}",
        String::from_utf8_lossy(&codec.stderr)
    );
    let codec_json: serde_json::Value = serde_json::from_slice(&codec.stdout).unwrap();
    assert_eq!(codec_json["operation"], "codec_widgets");

    // 2. --vhs-restore, --vhs-calibrate, and --legacy-intake must reach their
    // real engines (not fail with a declaration content_digest mismatch).
    let missing = root.join("missing.raw");
    for (flag, args) in [
        ("--legacy-intake", vec!["--legacy-intake", missing.to_str().unwrap()]),
        ("--vhs-restore", vec!["--vhs-restore", missing.to_str().unwrap()]),
        ("--vhs-calibrate", vec!["--vhs-calibrate", missing.to_str().unwrap()]),
    ] {
        let out = Command::new(binary)
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &root)
            .args(&args)
            .output()
            .unwrap();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !combined.contains("content_digest") && !combined.contains("declaration"),
            "{flag} hit a declaration digest gate: {combined}"
        );
    }

    // 3. --vhs-calibrate with JSON input succeeds end-to-end with stale declarations present.
    let calibrate = Command::new(binary)
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &root)
        .args(["--vhs-calibrate", r#"{"preset":"vhs_home"}"#])
        .output()
        .unwrap();
    let cal_err = String::from_utf8_lossy(&calibrate.stderr);
    assert!(
        !cal_err.contains("content_digest") && !cal_err.contains("declaration"),
        "--vhs-calibrate JSON hit a declaration digest gate: {cal_err}"
    );

    // 4. Scoped failure on a missing input never degrades subsequent unrelated operations.
    let scoped_fail = Command::new(binary)
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &root)
        .args([
            "--metadata-tag-editor",
            r#"{"action":"inspect","source":"does-not-exist.wav"}"#,
        ])
        .output()
        .unwrap();
    assert!(!scoped_fail.status.success());

    let follow_up = Command::new(binary)
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &root)
        .args([
            "--metadata-tag-editor",
            r#"{"action":"inspect","source":"sample.wav"}"#,
        ])
        .output()
        .unwrap();
    assert!(
        follow_up.status.success(),
        "valid operation after scoped failure failed: {}",
        String::from_utf8_lossy(&follow_up.stderr)
    );

    fs::remove_dir_all(root).unwrap();
}
