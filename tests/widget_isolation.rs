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
