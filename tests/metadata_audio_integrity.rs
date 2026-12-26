use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::{
    fs,
    sync::atomic::{AtomicU64, Ordering},
};

static SEQ: AtomicU64 = AtomicU64::new(0);
fn fixture(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "metadata-audio-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    path
}
fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 != 0 {
        out.push(0);
    }
    out
}
fn wav(extra: &[u8], with_data: bool) -> Vec<u8> {
    let mut body = b"WAVE".to_vec();
    body.extend(chunk(
        b"fmt ",
        &[1, 0, 1, 0, 64, 31, 0, 0, 128, 62, 0, 0, 2, 0, 16, 0],
    ));
    body.extend_from_slice(extra);
    if with_data {
        body.extend(chunk(b"data", &[0, 0, 0, 0]));
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}
fn flac(blocks: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    for (i, (ty, body)) in blocks.iter().enumerate() {
        out.push(*ty | if i + 1 == blocks.len() { 128 } else { 0 });
        out.extend_from_slice(&[
            (body.len() >> 16) as u8,
            (body.len() >> 8) as u8,
            body.len() as u8,
        ]);
        out.extend_from_slice(body);
    }
    out.extend_from_slice(&[0xff, 0xf8, 0, 0]);
    out
}
fn vc(entries: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        out.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        out.extend_from_slice(entry.as_bytes());
    }
    out
}
#[test]
fn rejects_empty_wave_and_invalid_flac_structure() {
    let empty = fixture("missing-data.wav", &wav(&[], false));
    assert!(operation(&json!({"action":"inspect","source":empty})).is_err());
    let header = fixture("header-only.wav", b"RIFF\x04\x00\x00\x00WAVE");
    assert!(operation(&json!({"action":"inspect","source":header})).is_err());
    let bad = fixture(
        "missing-streaminfo.flac",
        &flac(&[(4, &vc(&["TITLE=Old"]))]),
    );
    assert!(operation(&json!({"action":"inspect","source":bad})).is_err());
    let short = fixture("short-streaminfo.flac", &flac(&[(0, &[0; 8])]));
    assert!(operation(&json!({"action":"inspect","source":short})).is_err());
}
#[test]
fn wave_write_and_strip_scrub_identity_metadata() {
    let mut info = b"INFO".to_vec();
    info.extend(chunk(b"IENG", b"PriorOperator\0"));
    info.extend(chunk(b"INAM", b"Old\0"));
    let mut extra = chunk(b"bext", b"PriorOperator");
    extra.extend(chunk(b"LIST", &info));
    let source = fixture("private.wav", &wav(&extra, true));
    let output = source.with_file_name(format!(
        "audio-clean-{}.wav",
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    operation(&json!({"action":"write","source":source,"output":output,"title":"New"})).unwrap();
    let bytes = fs::read(&output).unwrap();
    assert!(!bytes.windows(13).any(|w| w == b"PriorOperator"));
    assert!(!bytes.windows(4).any(|w| w == b"bext"));
    operation(&json!({"action":"strip","source":output})).unwrap();
    let stripped = fs::read(&output).unwrap();
    assert!(!stripped.windows(4).any(|w| w == b"LIST"));
}
#[test]
fn flac_write_and_import_scrub_unknown_identity_fields() {
    let comments = vc(&[
        "TITLE=Old",
        "ENCODED_BY=PriorOperator",
        "REPLAYGAIN_TRACK_GAIN=-3.0 dB",
    ]);
    let source = fixture("private.flac", &flac(&[(0, &[0; 34]), (4, &comments)]));
    let output = source.with_file_name(format!(
        "audio-clean-{}.flac",
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    operation(&json!({"action":"write","source":source,"output":output,"title":"New"})).unwrap();
    let bytes = fs::read(&output).unwrap();
    assert!(!bytes.windows(13).any(|w| w == b"PriorOperator"));
    assert!(bytes.windows(21).any(|w| w == b"REPLAYGAIN_TRACK_GAIN"));
    let sidecar = output.with_extension("json");
    fs::write(
        &sidecar,
        r#"{"format":"media-metadata-sidecar","tags":{"title":"Imported"}}"#,
    )
    .unwrap();
    operation(&json!({"action":"import_sidecar","source":source,"sidecar":sidecar})).unwrap();
    let imported = fs::read(&source).unwrap();
    assert!(!imported.windows(13).any(|w| w == b"PriorOperator"));
}

#[test]
fn broadcast_identity_is_removed_without_losing_timing_or_description() {
    let mut header = vec![0; 602];
    header[..7].copy_from_slice(b"Concert");
    header[256..269].copy_from_slice(b"PriorOperator");
    header[338..346].copy_from_slice(&123456u64.to_le_bytes());
    header[346] = 2;
    header[412..414].copy_from_slice(&(-2000i16).to_le_bytes());
    header.extend_from_slice(b"PriorOperator");
    let source = fixture("broadcast.wav", &wav(&chunk(b"bext", &header), true));
    operation(&json!({"action":"write","source":source,"title":"Concert"})).unwrap();
    let bytes = fs::read(&source).unwrap();
    let pos = bytes.windows(4).position(|w| w == b"bext").unwrap() + 8;
    assert_eq!(&bytes[pos..pos + 7], b"Concert");
    assert_eq!(&bytes[pos + 338..pos + 348], &header[338..348]);
    assert_eq!(&bytes[pos + 412..pos + 414], &header[412..414]);
    assert!(!bytes.windows(13).any(|w| w == b"PriorOperator"));
    operation(&json!({"action":"strip","source":source})).unwrap();
    assert!(!fs::read(&source).unwrap().windows(4).any(|w| w == b"bext"));
}
