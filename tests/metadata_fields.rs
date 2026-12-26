use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::fs;
use std::process::Command;
#[allow(dead_code)]
#[path = "../src/snapshot_png.rs"]
mod image;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn flac() -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "metadata-fields-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source.flac");
    let status = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.2",
            "-threads",
            "1",
            "-c:a",
            "flac",
        ])
        .arg(&source)
        .status()
        .unwrap();
    assert!(status.success());
    (dir, source)
}

#[test]
fn extended_fields_round_trip_repeated_comments_and_picture() {
    let (dir, source) = flac();
    let output = dir.join("output.flac");
    let picture = image::encode(1, 1, &[0x245ede], &[]);
    let data: String = picture.iter().map(|b| format!("{b:02x}")).collect();
    let fields = json!({"container":"flac","comments":[
        {"key":"GENRE","value":"Jazz"},{"key":"GENRE","value":"Blues"},
        {"key":"CUSTOM","value":"A & B"}],
        "pictures":[{"type":3,"mime":"image/png","description":"Cover","width":1,"height":1,"depth":24,"colors":0,"data_hex":data}]});
    operation(&json!({"action":"write","source":source,"output":output,"fields":fields})).unwrap();
    let inspected =
        operation(&json!({"action":"inspect","source":output,"extended":true})).unwrap();
    assert_eq!(inspected["fields"], fields);
    let sidecar = dir.join("inventory.json");
    operation(
        &json!({"action":"export_sidecar","source":output,"sidecar":sidecar,"extended":true}),
    )
    .unwrap();
    operation(&json!({"action":"import_sidecar","source":source,"sidecar":sidecar})).unwrap();
    assert_eq!(
        operation(&json!({"source":source,"extended":true})).unwrap()["fields"],
        fields
    );
    let cover = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-xerror", "-i"])
        .arg(&source)
        .args(["-map", "0:v:0", "-c:v", "copy", "-f", "image2pipe", "-"])
        .output()
        .unwrap();
    assert!(cover.status.success());
    assert_eq!(cover.stdout, picture);
}

#[test]
fn extended_fields_refuse_identity_and_invalid_picture_hex() {
    let (dir, source) = flac();
    let output = dir.join("invalid.flac");
    for fields in [
        json!({"container":"flac","comments":[{"key":"ENCODED_BY","value":"Person"}],"pictures":[]}),
        json!({"container":"flac","comments":[],"pictures":[{"type":3,"mime":"image/png","description":"Cover","width":1,"height":1,"depth":8,"colors":0,"data_hex":"xyz"}]}),
    ] {
        assert!(operation(
            &json!({"action":"write","source":source,"output":output,"fields":fields})
        )
        .is_err());
        assert!(!output.exists());
    }
}
