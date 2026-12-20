//! The shipped CLI cuts audio from a real fragmented MP4 fixture.

use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn fragmented_mp4_audio_has_samples_and_cuts_through_cli() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("ffmpeg is required to generate this development fixture");
        return;
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("fragmented-audio-{stamp}"));
    fs::create_dir_all(&dir).expect("fixture directory");
    let input = dir.join("source.mp4");
    let output = dir.join("cut.m4a");
    let created = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:a",
            "aac",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof",
            "-frag_duration",
            "500000",
            input.to_str().expect("source path"),
        ])
        .output()
        .expect("generate fixture");
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );
    let cut = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--audio-edit",
            input.to_str().expect("source path"),
            "--trim-start",
            "250",
            "--trim-end",
            "750",
            "--out",
            output.to_str().expect("output path"),
        ])
        .output()
        .expect("run actual CLI");
    assert!(
        cut.status.success(),
        "{}",
        String::from_utf8_lossy(&cut.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&cut.stdout).expect("CLI JSON");
    assert!(
        report["input_duration_ms"].as_u64().unwrap_or(0) >= 1900,
        "{report}"
    );
    assert!(
        report["ringtone"]["duration_ms"].as_u64().unwrap_or(0) >= 400,
        "{report}"
    );
    assert!(fs::metadata(&output).expect("cut media").len() > 100);
}
