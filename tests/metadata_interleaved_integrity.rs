use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::{
    fs,
    path::Path,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
fn chunk(id: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
    if data.len() & 1 != 0 {
        out.push(0);
    }
    out
}
fn fixture(kind: &[u8; 4]) -> Vec<u8> {
    let mut comm = Vec::new();
    comm.extend_from_slice(&1u16.to_be_bytes());
    comm.extend_from_slice(&4u32.to_be_bytes());
    comm.extend_from_slice(&16u16.to_be_bytes());
    comm.extend_from_slice(&[0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]);
    if kind == b"AIFC" {
        comm.extend_from_slice(b"NONE\0\0");
    }
    let mut sound = vec![0u8; 8];
    sound.extend_from_slice(&[0, 0, 0x10, 0, 0xf0, 0, 0, 0]);
    let mut body = kind.to_vec();
    if kind == b"AIFC" {
        body.extend(chunk(b"FVER", &0xa280_5140u32.to_be_bytes()));
    }
    body.extend(chunk(b"COMM", &comm));
    body.extend(chunk(b"NAME", b"Old"));
    body.extend(chunk(b"APPL", b"DATAopaque-nonidentity"));
    body.extend(chunk(b"APPL", b"USERPriorOperator"));
    body.extend(chunk(b"SSND", &sound));
    let mut out = b"FORM".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend(body);
    out
}
fn decoded(path: &Path) -> Vec<u8> {
    let run = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "-"])
        .output()
        .expect("development decoder available");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    run.stdout
}
#[test]
fn audio_and_opaque_chunks_survive_metadata_changes() {
    for kind in [*b"AIFF", *b"AIFC"] {
        let dir = std::env::temp_dir().join(format!(
            "metadata-interleaved-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let suffix = if &kind == b"AIFF" { "aiff" } else { "aifc" };
        let source = dir.join(format!("source.{suffix}"));
        fs::write(&source, fixture(&kind)).unwrap();
        let before = decoded(&source);
        assert_eq!(before.len(), 8, "four mono samples decode");
        let output = dir.join(format!("output.{suffix}"));
        operation(&json!({"action":"write","source":source,"output":output,"title":"A longer title","album":"Album"})).unwrap();
        let changed = fs::read(&output).unwrap();
        assert_eq!(before, decoded(&output));
        assert!(changed
            .windows(b"opaque-nonidentity".len())
            .any(|w| w == b"opaque-nonidentity"));
        assert!(!changed
            .windows(b"PriorOperator".len())
            .any(|w| w == b"PriorOperator"));
        let inspected = operation(&json!({"action":"inspect","source":output})).unwrap();
        assert_eq!(inspected["tags"]["title"], "A longer title");
        assert_eq!(inspected["tags"]["album"], "Album");
        operation(&json!({"action":"strip","source":output})).unwrap();
        assert_eq!(before, decoded(&output));
        let stripped = operation(&json!({"action":"inspect","source":output})).unwrap();
        assert!(stripped["tags"].get("title").is_none());
        assert!(stripped["tags"].get("album").is_none());
    }
}
