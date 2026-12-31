use super::*;
use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static SCRATCH_SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let sequence = SCRATCH_SEQUENCE.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "disc-library-verified-copy-route-{label}-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).expect("the test file is written");
        path
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn clip(luma_level: u8) -> Vec<u8> {
    generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 640,
        height: 480,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 12,
        telecined: false,
        letterboxed: false,
        luma_level,
    })
}

fn request(source: &Path, copies: &[&Path], action: &str) -> Value {
    json!({
        "source": source.to_string_lossy(),
        "copies": copies.iter().map(|path| path.to_string_lossy()).collect::<Vec<_>>(),
        "action": action,
    })
}

#[test]
fn verified_route_repairs_through_the_public_production_operation() {
    let scratch = Scratch::new("ordinary");
    let intact = clip(112);
    let mut damaged = intact.clone();
    let start = damaged.len() / 3;
    let end = (start + 2048).min(damaged.len());
    damaged[start..end].fill(0);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("copy.mpg", &intact);

    let answer = operation(&request(&source, &[&copy], "repair")).unwrap();

    assert_eq!(answer["operation"], json!(OPERATION));
    assert_eq!(answer["action"], json!("repair"));
    assert_eq!(answer["written"], json!(true));
    assert_eq!(
        fs::read(scratch.path().join("source-repaired.mpg")).unwrap(),
        intact
    );
}

#[test]
fn verified_route_scopes_a_different_copy_failure() {
    let scratch = Scratch::new("different-copy");
    let source_bytes = clip(112);
    let source = scratch.write("source.mpg", &source_bytes);
    let different = vec![0xa5; source_bytes.len()];
    let copy = scratch.write("copy.mpg", &different);

    let error = operation(&request(&source, &[&copy], "repair")).unwrap_err();

    assert!(error.contains("no candidate copy carries the same source content"));
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
    assert!(!scratch.path().join("source-repaired.mpg").exists());
}
