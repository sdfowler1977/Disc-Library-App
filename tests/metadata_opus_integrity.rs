use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::{
    fs,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

static SEQ: AtomicU64 = AtomicU64::new(0);
fn run_ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg")
        .args(args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}
fn decode(path: &std::path::Path) -> Vec<u8> {
    let result = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}
#[test]
fn opus_write_strip_and_import_preserve_decoded_audio() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "opus-editor-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source.opus");
    assert!(run_ffmpeg(&[
        "-v",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=0.3",
        "-c:a",
        "libopus",
        "-metadata",
        "title=Old",
        "-metadata",
        "encoded_by=PriorOperator",
        "-y",
        source.to_str().unwrap()
    ]));
    let original = decode(&source);
    let target = dir.join("edited.opus");
    operation(&json!({"action":"write","source":source,"output":target,"title":"New title"}))
        .unwrap();
    let edited = fs::read(&target).unwrap();
    assert!(!edited.windows(13).any(|w| w == b"PriorOperator"));
    assert_eq!(
        operation(&json!({"action":"inspect","source":target})).unwrap()["tags"]["title"],
        "New title"
    );
    assert_eq!(decode(&target), original);
    let sidecar = dir.join("tags.json");
    fs::write(
        &sidecar,
        r#"{"format":"media-metadata-sidecar","tags":{"artist":"Example"}}"#,
    )
    .unwrap();
    operation(&json!({"action":"import_sidecar","source":target,"sidecar":sidecar})).unwrap();
    assert_eq!(decode(&target), original);
    operation(&json!({"action":"strip","source":target})).unwrap();
    assert_eq!(decode(&target), original);
}
