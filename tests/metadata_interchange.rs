use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn fixture() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "metadata-interchange-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source.wav");
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&36u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8000u32.to_le_bytes());
    bytes.extend_from_slice(&16000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&source, bytes).unwrap();
    (dir, source)
}

#[test]
fn music_profile_exports_and_imports_entities() {
    let (dir, source) = fixture();
    let sidecar = dir.join("music.nfo");
    operation(&json!({"action":"export_sidecar","source":source,"sidecar":sidecar,"sidecar_format":"nfo"})).unwrap();
    let xml = fs::read_to_string(&sidecar).unwrap();
    assert!(xml.contains("<album>"), "{xml}");
    fs::write(
        &sidecar,
        "<album><title>One &amp; Two</title><artist>Example</artist><year>2024</year></album>",
    )
    .unwrap();
    let output = dir.join("imported.wav");
    operation(
        &json!({"action":"import_sidecar","source":source,"sidecar":sidecar,"output":output}),
    )
    .unwrap();
    let inspected = operation(&json!({"action":"inspect","source":output})).unwrap();
    assert_eq!(inspected["tags"]["title"], "One & Two");
    assert_eq!(inspected["tags"]["artist"], "Example");
}

#[test]
fn malformed_or_lossy_xml_is_refused() {
    let (dir, source) = fixture();
    let sidecar = dir.join("invalid.nfo");
    for xml in [
        "<movie><title>A</title></movie><movie/>",
        "<movie><genre>Drama</genre><genre>Comedy</genre></movie>",
        "<movie><title>&bogus;</title></movie>",
        "<movie><title>A</title><title>B</title></movie>",
    ] {
        fs::write(&sidecar, xml).unwrap();
        assert!(
            operation(&json!({"action":"import_sidecar","source":source,"sidecar":sidecar}))
                .is_err(),
            "{xml}"
        );
    }
}
