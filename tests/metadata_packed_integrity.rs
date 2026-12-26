use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "metadata-packed-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}
fn run(input: Value) -> Value {
    operation(&input).unwrap_or_else(|e| panic!("{e}"))
}
fn audio(path: &Path) -> Vec<u8> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-xerror", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "s16le", "-acodec", "pcm_s16le", "-"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
fn item(key: &str, value: &[u8], flags: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.push(0);
    out.extend_from_slice(value);
    out
}
fn footer(items: &[u8], count: u32) -> Vec<u8> {
    let mut out = b"APETAGEX".to_vec();
    out.extend_from_slice(&2000u32.to_le_bytes());
    out.extend_from_slice(&((items.len() + 32) as u32).to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&[0; 8]);
    out
}
fn encoded_blocks(path: &Path) -> Vec<u8> {
    let mut bytes = fs::read(path).unwrap();
    if bytes.len() >= 32 && &bytes[bytes.len() - 32..bytes.len() - 24] == b"APETAGEX" {
        let at = bytes.len() - 32;
        let size = u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(bytes[at + 20..at + 24].try_into().unwrap());
        bytes.truncate(bytes.len() - size - if flags & 0x8000_0000 != 0 { 32 } else { 0 });
    }
    bytes
}
#[test]
fn edits_preserve_encoded_audio_and_opaque_items() {
    let dir = scratch();
    let source = dir.join("source.wv");
    let target = dir.join("target.wv");
    let stripped = dir.join("stripped.wv");
    let status = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.2",
            "-c:a",
            "wavpack",
            "-y",
        ])
        .arg(&source)
        .status()
        .unwrap();
    assert!(status.success());
    let raw = audio(&source);
    let mut bytes = encoded_blocks(&source);
    let mut items = item("TITLE", b"Old", 0);
    items.extend(item("CUSTOM", &[1, 2, 3, 4], 2));
    items.extend(item("encoded_by", b"PriorOperator", 0));
    bytes.extend(&items);
    bytes.extend(footer(&items, 3));
    fs::write(&source, &bytes).unwrap();
    let before = run(json!({"action":"inspect", "source":source}));
    assert_eq!(before["tags"]["title"], "Old");
    run(json!({"action":"write", "source":source, "output":target, "title":"New", "track":"3/12"}));
    let after = run(json!({"action":"inspect", "source":target}));
    assert_eq!(after["tags"]["title"], "New");
    assert_eq!(after["tags"]["track"], "3/12");
    let written = fs::read(&target).unwrap();
    assert!(written.windows(4).any(|w| w == [1, 2, 3, 4]));
    assert!(!written.windows(13).any(|w| w == b"PriorOperator"));
    assert_eq!(
        &written[..bytes.len() - items.len() - 32],
        &bytes[..bytes.len() - items.len() - 32]
    );
    assert_eq!(audio(&target), raw);
    run(json!({"action":"strip", "source":target, "output":stripped}));
    assert_eq!(
        fs::read(&stripped).unwrap(),
        bytes[..bytes.len() - items.len() - 32]
    );
    assert_eq!(audio(&stripped), raw);
}
#[test]
fn malformed_ape_footer_refuses_publication() {
    let dir = scratch();
    let source = dir.join("source.wv");
    let target = dir.join("target.wv");
    let status = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-c:a",
            "wavpack",
            "-y",
        ])
        .arg(&source)
        .status()
        .unwrap();
    assert!(status.success());
    let mut bytes = encoded_blocks(&source);
    let mut bad = footer(&[], 1);
    bad[12..16].copy_from_slice(&1024u32.to_le_bytes());
    bytes.extend(bad);
    fs::write(&source, &bytes).unwrap();
    assert!(
        operation(&json!({"action":"write", "source":source, "output":target, "title":"New"}))
            .is_err()
    );
    assert!(!target.exists());
    assert_eq!(fs::read(&source).unwrap(), bytes);
}
