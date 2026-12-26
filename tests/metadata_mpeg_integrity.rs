use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
fn fixture_path(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mpeg-integrity-{name}-{}-{}.mp3",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    path
}
fn sync_size(size: usize) -> [u8; 4] {
    [
        ((size >> 21) & 127) as u8,
        ((size >> 14) & 127) as u8,
        ((size >> 7) & 127) as u8,
        (size & 127) as u8,
    ]
}
fn frame(id: &[u8; 4], data: &[u8], version: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    let size = if version == 4 {
        sync_size(data.len())
    } else {
        (data.len() as u32).to_be_bytes()
    };
    out.extend_from_slice(&size);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(data);
    out
}
fn text_payload(encoding: u8, value: &[u8]) -> Vec<u8> {
    let mut payload = vec![encoding];
    payload.extend_from_slice(value);
    payload
}
fn fixture(version: u8, extended: bool) -> Vec<u8> {
    let mut body = Vec::new();
    let text_encoding = if version == 3 { 0 } else { 3 };
    if extended {
        if version == 4 {
            body.extend_from_slice(&[0, 0, 0, 6, 1, 0]);
        } else {
            body.extend_from_slice(&[0, 0, 0, 6, 0, 0, 0, 0, 0, 0]);
        }
    }
    body.extend(frame(
        b"TIT2",
        &text_payload(text_encoding, b"Old Song"),
        version,
    ));
    body.extend(frame(
        b"TRCK",
        &text_payload(text_encoding, b"3/12"),
        version,
    ));
    body.extend(frame(b"MCDI", &[9, 8, 7], version));
    body.extend(frame(
        b"TENC",
        &text_payload(text_encoding, b"PriorOperator"),
        version,
    ));
    body.extend(frame(
        b"TXXX",
        &text_payload(text_encoding, b"encoded_by\0PriorOperator"),
        version,
    ));
    let mut out = b"ID3".to_vec();
    out.extend_from_slice(&[version, 0, if extended { 0x40 } else { 0 }]);
    out.extend_from_slice(&sync_size(body.len()));
    out.extend_from_slice(&body);
    for _ in 0..3 {
        out.extend_from_slice(&[0xff, 0xfb, 0x90, 0]);
        out.extend_from_slice(&[0; 413]);
    }
    out
}
fn run(value: Value) -> Value {
    operation(&value).unwrap_or_else(|e| panic!("{e}"))
}
#[test]
fn extended_headers_preserve_frames_and_totals_while_scrubbing_identity() {
    for version in [3u8, 4] {
        let source = fixture_path("source");
        let target = fixture_path("target");
        let original = fixture(version, true);
        fs::write(&source, &original).unwrap();
        let inspected = run(json!({"action":"inspect", "source":source}));
        assert_eq!(inspected["tags"]["title"], "Old Song");
        assert_eq!(inspected["tags"]["track"], "3/12");
        run(json!({"action":"write", "source":source, "output":target, "artist":"Example"}));
        let written = fs::read(&target).unwrap();
        assert_eq!(written[3], version);
        assert_eq!(
            &written[written.len() - 1251..],
            &original[original.len() - 1251..]
        );
        assert!(written.windows(3).any(|w| w == [9, 8, 7]));
        assert!(!written.windows(13).any(|w| w == b"PriorOperator"));
        let inspected = run(json!({"action":"inspect", "source":target}));
        assert_eq!(inspected["tags"]["title"], "Old Song");
        assert_eq!(inspected["tags"]["track"], "3/12");
        assert_eq!(inspected["tags"]["artist"], "Example");
        let _ = fs::remove_file(source);
        let _ = fs::remove_file(target);
    }
}

#[test]
fn malformed_extended_header_cannot_publish_an_artist_only_edit() {
    let source = fixture_path("invalid-source");
    let target = fixture_path("invalid-target");
    let mut invalid = fixture(4, true);
    invalid[10..14].copy_from_slice(&[0, 0, 0, 2]);
    fs::write(&source, &invalid).unwrap();
    let result =
        operation(&json!({"action":"write", "source":source, "output":target, "artist":"Example"}));
    assert!(result.is_err());
    assert!(!target.exists());
    assert_eq!(fs::read(&source).unwrap(), invalid);
    let _ = fs::remove_file(source);
}

fn ape_item(key: &str, value: &[u8]) -> Vec<u8> {
    let mut item = Vec::new();
    item.extend_from_slice(&(value.len() as u32).to_le_bytes());
    item.extend_from_slice(&0u32.to_le_bytes());
    item.extend_from_slice(key.as_bytes());
    item.push(0);
    item.extend_from_slice(value);
    item
}
fn ape_footer(items: &[u8], count: u32) -> Vec<u8> {
    let mut footer = b"APETAGEX".to_vec();
    footer.extend_from_slice(&2000u32.to_le_bytes());
    footer.extend_from_slice(&((items.len() + 32) as u32).to_le_bytes());
    footer.extend_from_slice(&count.to_le_bytes());
    footer.extend_from_slice(&0u32.to_le_bytes());
    footer.extend_from_slice(&[0; 8]);
    footer
}
#[test]
fn ape_identity_item_is_removed_without_losing_unrelated_item() {
    let source = fixture_path("ape-source");
    let target = fixture_path("ape-target");
    let mut bytes = fixture(4, false);
    let mut items = ape_item("CUSTOM", b"retained-data");
    items.extend(ape_item("encoded_by", b"PriorOperator"));
    bytes.extend(&items);
    bytes.extend(ape_footer(&items, 2));
    fs::write(&source, &bytes).unwrap();
    run(json!({"action":"write", "source":source, "output":target, "artist":"Example"}));
    let written = fs::read(&target).unwrap();
    assert!(written.windows(13).any(|w| w == b"retained-data"));
    assert!(!written.windows(13).any(|w| w == b"PriorOperator"));
    assert!(written.ends_with(&ape_footer(&ape_item("CUSTOM", b"retained-data"), 1)));
    let _ = fs::remove_file(source);
    let _ = fs::remove_file(target);
}
