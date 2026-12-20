//! WAV boundary checks through the shipped command line.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn scratch() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "disc-library-wave-input-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&path).unwrap();
    path
}

fn wave() -> Vec<u8> {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&40u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&96_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&[0, 0, 1, 0]);
    bytes
}

fn check(bytes: &[u8]) -> (bool, String) {
    let path = scratch().join("source.wav");
    fs::write(&path, bytes).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(["--audio-master-check", path.to_str().unwrap()])
        .output()
        .unwrap();
    let message = format!(
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), message)
}

#[test]
fn normal_and_streaming_wave_headers_are_read() {
    let normal = wave();
    let (ok, message) = check(&normal);
    assert!(ok, "{message}");
    let mut streaming = normal;
    streaming[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    streaming[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    let (ok, message) = check(&streaming);
    assert!(ok, "{message}");
    let mut padded = streaming;
    padded[28..32].copy_from_slice(&144_000u32.to_le_bytes());
    padded[32..34].copy_from_slice(&3u16.to_le_bytes());
    padded[34..36].copy_from_slice(&24u16.to_le_bytes());
    let (ok, message) = check(&padded);
    assert!(ok, "{message}");
}

#[test]
fn oversized_and_truncated_chunks_fail_without_allocation_from_the_claim() {
    let mut oversized = wave();
    oversized[40..44].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
    let (ok, message) = check(&oversized);
    assert!(!ok, "{message}");
    let mut riff = wave();
    riff[4..8].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
    let (ok, message) = check(&riff);
    assert!(!ok, "{message}");
    let mut truncated = wave();
    truncated.truncate(45);
    let (ok, message) = check(&truncated);
    assert!(!ok, "{message}");
}

#[test]
fn incomplete_frames_and_missing_chunk_padding_fail() {
    let mut incomplete = wave();
    incomplete[40..44].copy_from_slice(&3u32.to_le_bytes());
    let (ok, message) = check(&incomplete);
    assert!(!ok, "{message}");
    assert!(message.contains("incomplete audio frame"), "{message}");
    let mut missing_pad = wave();
    missing_pad[4..8].copy_from_slice(&39u32.to_le_bytes());
    missing_pad[40..44].copy_from_slice(&3u32.to_le_bytes());
    missing_pad.truncate(47);
    let (ok, message) = check(&missing_pad);
    assert!(!ok, "{message}");
}
