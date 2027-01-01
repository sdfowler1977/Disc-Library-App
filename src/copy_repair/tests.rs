//! The copy repair engine, exercised on synthetic sectors and on a
//! real MPEG-2 clip written by the product's own encoder.

use super::*;
use crate::media_pipeline::mpeg2::{decode_mpeg2, generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use crate::memory_budget::{self, host_cpu_cores, BudgetConfig, Ceiling};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
static BUDGET_TEST_GATE: RwLock<()> = RwLock::new(());

enum GateGuard {
    Read(#[allow(dead_code)] RwLockReadGuard<'static, ()>),
    Write(#[allow(dead_code)] RwLockWriteGuard<'static, ()>),
}

/// A fresh folder under the system temporary directory, removed when it drops.
struct Scratch {
    path: PathBuf,
    _gate: GateGuard,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let gate = GateGuard::Read(
            BUDGET_TEST_GATE
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        Self::with_gate(label, gate)
    }

    fn new_exclusive(label: &str) -> Self {
        let gate = GateGuard::Write(
            BUDGET_TEST_GATE
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        Self::with_gate(label, gate)
    }

    fn with_gate(label: &str, gate: GateGuard) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "disc-library-copy-repair-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch { path, _gate: gate }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("the parent folder exists");
        }
        fs::write(&path, bytes).expect("the file is written");
        path
    }

    fn read(&self, path: &Path) -> Vec<u8> {
        fs::read(path).expect("the file is read")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// A deterministic pseudo-random byte pattern.
fn pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
        | 1;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push((state >> 33) as u8);
    }
    out
}

fn hex_digest(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn mpeg2_clip(width: u16, height: u16, frames: u32, luma: u8) -> Vec<u8> {
    generate_mpeg2_clip(&Mpeg2ClipSpec {
        width,
        height,
        aspect: VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    })
}

fn options_for(source: &Path, copies: &[&Path]) -> Options {
    Options {
        source: source.to_path_buf(),
        copies: copies.iter().map(|copy| copy.to_path_buf()).collect(),
        ..Options::default()
    }
}

fn request_for(source: &Path, copies: &[&Path], action: &str) -> Value {
    json!({
        "source": source.to_string_lossy(),
        "copies": copies.iter().map(|copy| copy.to_string_lossy()).collect::<Vec<_>>(),
        "action": action,
    })
}

// ---------------------------------------------------------------------------
// Request parsing.
// ---------------------------------------------------------------------------

#[test]
fn copies_accept_text_list_and_gui_rows() {
    let text = parse_copies(Some(&json!("/tmp/one.mpg"))).unwrap();
    assert_eq!(text, vec![PathBuf::from("/tmp/one.mpg")]);
    let list = parse_copies(Some(&json!(["/tmp/one.mpg", "/tmp/two.mpg"]))).unwrap();
    assert_eq!(
        list,
        vec![PathBuf::from("/tmp/one.mpg"), PathBuf::from("/tmp/two.mpg")]
    );
    let rows = parse_copies(Some(
        &json!([{"copies": "/tmp/one.mpg"}, {"copies": "/tmp/two.mpg"}]),
    ))
    .unwrap();
    assert_eq!(
        rows,
        vec![PathBuf::from("/tmp/one.mpg"), PathBuf::from("/tmp/two.mpg")]
    );
    let duplicates = parse_copies(Some(&json!(["/tmp/one.mpg", "/tmp/one.mpg"]))).unwrap();
    assert_eq!(duplicates, vec![PathBuf::from("/tmp/one.mpg")]);
    assert!(parse_copies(Some(&json!([42]))).is_err());
    assert!(parse_copies(Some(&json!(42))).is_err());
}

#[test]
fn options_parse_and_validate() {
    let options = Options::parse(&json!({
        "source": "/tmp/source.mpg",
        "copies": ["/tmp/copy.mpg"],
        "action": "repair",
        "workers": 4,
        "block_size": 4096,
        "min_match_percent": 75,
        "overwrite": true,
        "resource_mode": "performance",
    }))
    .unwrap();
    assert_eq!(options.source, PathBuf::from("/tmp/source.mpg"));
    assert_eq!(options.action, Action::Repair);
    assert_eq!(options.workers, 4);
    assert_eq!(options.block_size, 4096);
    assert_eq!(options.min_match_percent, 75);
    assert!(options.overwrite);
    assert_eq!(options.resource_mode, ResourceMode::Performance);

    let defaults = Options::parse(&json!({
        "source": "/tmp/source.mpg",
        "copies": "/tmp/copy.mpg",
    }))
    .unwrap();
    assert_eq!(defaults.action, Action::Preview);
    assert_eq!(defaults.block_size, DEFAULT_BLOCK_SIZE);
    assert_eq!(defaults.min_match_percent, DEFAULT_MIN_MATCH_PERCENT);
    assert!(!defaults.overwrite);

    assert!(Options::parse(&json!({"copies": []})).is_err());
    assert!(Options::parse(&json!({"source": "/tmp/x", "copies": []})).is_err());
    assert!(
        Options::parse(&json!({"source": "/tmp/x", "copies": ["/tmp/a"], "action": "nope"}))
            .is_err()
    );
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "block_size": 0
    }))
    .is_err());
    let single_byte = Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "block_size": 1
    }))
    .unwrap();
    assert_eq!(single_byte.block_size, 1);
    let small_block = Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "block_size": 64
    }))
    .unwrap();
    assert_eq!(small_block.block_size, 64);
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "min_match_percent": 0
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "min_match_percent": 1
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "min_match_percent": 50
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "min_match_percent": 101
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "expected_sha256": "not-a-digest"
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "resource_mode": "turbo"
    }))
    .is_err());
}

#[test]
fn default_output_is_beside_the_source() {
    let options = Options {
        source: PathBuf::from("/media/movies/movie.mpg"),
        ..Options::default()
    };
    assert_eq!(
        options.default_output(),
        PathBuf::from("/media/movies/movie-repaired.mpg")
    );
    let folder = Options {
        source: PathBuf::from("/media/discs/VIDEO_TS"),
        ..Options::default()
    };
    assert_eq!(
        folder.default_output(),
        PathBuf::from("/media/discs/VIDEO_TS-repaired")
    );
}

#[test]
fn resolve_workers_follows_the_resource_mode() {
    let cores = host_cpu_cores();
    let above_cores = (cores + 16) as u64;
    for mode in [
        ResourceMode::Standard,
        ResourceMode::Performance,
        ResourceMode::Yolo,
    ] {
        let explicit = Options {
            workers: above_cores,
            resource_mode: mode,
            ..Options::default()
        };
        assert_eq!(
            explicit.resolve_workers(),
            above_cores as usize,
            "explicit worker count above host cores must be honoured in {mode:?} mode"
        );
        let explicit_large = Options {
            workers: 1000,
            resource_mode: mode,
            ..Options::default()
        };
        assert_eq!(
            explicit_large.resolve_workers(),
            1000,
            "large explicit worker count must not be clamped in {mode:?} mode"
        );
        let explicit_one = Options {
            workers: 1,
            resource_mode: mode,
            ..Options::default()
        };
        assert_eq!(explicit_one.resolve_workers(), 1);
    }

    let standard = Options::default();
    assert_eq!(standard.resolve_workers(), (cores / 2).max(2).min(cores));
    let performance = Options {
        resource_mode: ResourceMode::Performance,
        ..Options::default()
    };
    assert_eq!(
        performance.resolve_workers(),
        cores.saturating_sub(1).max(1)
    );
    let yolo_auto = Options {
        resource_mode: ResourceMode::Yolo,
        ..Options::default()
    };
    assert_eq!(yolo_auto.resolve_workers(), cores);
}

#[test]
fn explicit_worker_count_above_host_cores_is_honored_in_non_yolo_modes() {
    let scratch = Scratch::new("explicit-workers");
    let cores = host_cpu_cores();
    let requested = cores + 4;
    let block_count = requested + 8;
    let intact = pattern(block_count * 512, 109);
    let mut damaged = intact.clone();
    damaged[2 * 512..3 * 512].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let copy = scratch.write("copy.bin", &intact);
    let expected_digest = Some(sha256(&intact));

    for (mode, out_name) in [
        (ResourceMode::Standard, "repaired-standard.bin"),
        (ResourceMode::Performance, "repaired-performance.bin"),
    ] {
        let policy = memory_budget::system_policy_for(mode);
        let scan = scan_file_parallel(&copy, 512, requested, false, &policy).unwrap();
        assert_eq!(
            scan.workers_used, requested,
            "block-parallel scan must honour explicit workers above host cores in {mode:?} mode"
        );

        let output = scratch.path().join(out_name);
        let answer = run(&Options {
            source: source.clone(),
            copies: vec![copy.clone()],
            output: Some(output.clone()),
            action: Action::Repair,
            workers: requested as u64,
            block_size: 512,
            expected_sha256: expected_digest,
            resource_mode: mode,
            ..Options::default()
        })
        .unwrap();
        assert_eq!(answer["workers"], json!(requested));
        assert_eq!(answer["resource_mode"], json!(mode.key()));
        assert_eq!(answer["written"], json!(true));
        assert_eq!(scratch.read(&output), intact);
    }
}

// ---------------------------------------------------------------------------
// The repair engine.
// ---------------------------------------------------------------------------

#[test]
fn a_matching_copy_is_verified_and_repairs_damaged_regions() {
    let scratch = Scratch::new("matching");
    let intact = pattern(16 * 2048, 7);
    let mut damaged = intact.clone();
    // Zero two whole regions: sectors 3 and 9.
    for block in [3usize, 9] {
        damaged[block * 2048..(block + 1) * 2048]
            .iter_mut()
            .for_each(|byte| *byte = 0);
    }
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);

    let options = options_for(&source, &[&copy_a, &copy_b]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["action"], json!("preview"));
    assert_eq!(preview["kind"], json!("file"));
    assert_eq!(preview["written"], json!(false));
    assert_eq!(preview["copies"][0]["same_content"], json!(true));
    assert_eq!(preview["copies"][0]["sidecar_verified"], json!(false));
    assert_eq!(preview["blocks"]["total"], json!(16));
    assert_eq!(preview["blocks"]["intact"], json!(14));
    assert_eq!(preview["blocks"]["repaired"], json!(2));
    assert_eq!(preview["blocks"]["unrecoverable"], json!(0));
    assert_eq!(preview["bytes_recovered"], json!(4096));
    let regions = preview["regions"].as_array().unwrap();
    let repaired: Vec<_> = regions
        .iter()
        .filter(|region| region["state"] == json!("repaired"))
        .collect();
    assert_eq!(
        repaired.len(),
        2,
        "the two damaged runs are reported separately"
    );
    assert_eq!(repaired[0]["start"], json!(3 * 2048));
    assert_eq!(repaired[0]["length"], json!(2048));
    assert_eq!(repaired[0]["proof"], json!("consensus"));
    assert_eq!(repaired[0]["from"], json!(copy_a.to_string_lossy()));

    // The preview writes nothing.
    assert!(!scratch.path().join("source-repaired.mpg").exists());

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let answer = run(&repair).unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["preserved_original"], json!(true));
    assert_eq!(answer["media"]["written"], json!(true));

    // The original is preserved and the repaired copy restores every region.
    assert_eq!(scratch.read(&source), damaged);
    assert_eq!(
        scratch.read(&scratch.path().join("source-repaired.mpg")),
        intact
    );
}

#[test]
fn a_different_copy_is_refused() {
    let scratch = Scratch::new("different");
    let intact = pattern(8 * 2048, 11);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let other = pattern(8 * 2048, 99);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("other.mpg", &other);

    let options = options_for(&source, &[&copy]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["same_content"], json!(false));
    assert!(preview["copies"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("different source"));
    assert!(preview["note"]
        .as_str()
        .unwrap()
        .contains("no candidate copy carries the same source content"));

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let error = run(&repair).unwrap_err();
    assert!(error.contains("no candidate copy carries the same source content"));
    assert!(!scratch.path().join("source-repaired.mpg").exists());
}

#[test]
fn a_truncated_copy_leaves_the_tail_unrecoverable() {
    let scratch = Scratch::new("truncated");
    let intact = pattern(12 * 2048, 13);
    let mut damaged = intact.clone();
    for block in [1usize, 5, 10] {
        damaged[block * 2048..(block + 1) * 2048]
            .iter_mut()
            .for_each(|byte| *byte = 0xa5);
    }
    let source = scratch.write("source.mpg", &damaged);
    // Two copies carry the same content via consensus and stop after sector 7.
    let copy_a = scratch.write("copy-a.mpg", &intact[..8 * 2048]);
    let copy_b = scratch.write("copy-b.mpg", &intact[..8 * 2048]);

    let options = options_for(&source, &[&copy_a, &copy_b]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["same_content"], json!(true));
    assert!(preview["copies"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("truncated"));
    assert_eq!(preview["blocks"]["repaired"], json!(2), "sectors 1 and 5");
    assert_eq!(
        preview["blocks"]["unrecoverable"],
        json!(4),
        "sectors 8 to 11"
    );
    let unrecoverable: Vec<_> = preview["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|region| region["state"] == json!("unrecoverable"))
        .collect();
    assert!(!unrecoverable.is_empty());
    assert!(unrecoverable.iter().all(|region| region["reason"]
        .as_str()
        .unwrap()
        .contains("no matching copy covers")));

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let answer = run(&repair).unwrap();
    let repaired = scratch.read(&scratch.path().join("source-repaired.mpg"));
    // The covered damaged sectors are restored; the uncovered tail keeps the
    // original bytes and is reported honestly.
    assert_eq!(&repaired[2048..4096], &intact[2048..4096]);
    assert_eq!(
        &repaired[10 * 2048..11 * 2048],
        &damaged[10 * 2048..11 * 2048]
    );
    assert_eq!(answer["blocks"]["unrecoverable"], json!(4));
}

#[test]
fn consensus_proves_a_region_when_two_copies_agree() {
    let scratch = Scratch::new("consensus");
    let intact = pattern(6 * 2048, 17);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);

    let options = options_for(&source, &[&copy_a, &copy_b]);
    let preview = run(&options).unwrap();
    let repaired: Vec<_> = preview["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|region| region["state"] == json!("repaired"))
        .collect();
    assert_eq!(repaired.len(), 1);
    assert_eq!(repaired[0]["proof"], json!("consensus"));
}

#[test]
fn disagreeing_copies_leave_a_region_unrecoverable() {
    let scratch = Scratch::new("disagree");
    let intact = pattern(6 * 2048, 19);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let mut copy_a = intact.clone();
    let mut copy_b = intact.clone();
    // Both copies carry the same content overall, but they disagree about
    // the damaged region, so no verified value exists for it.
    copy_a[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 1);
    copy_b[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 2);
    let source = scratch.write("source.mpg", &damaged);
    let path_a = scratch.write("copy-a.mpg", &copy_a);
    let path_b = scratch.write("copy-b.mpg", &copy_b);

    let options = options_for(&source, &[&path_a, &path_b]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["same_content"], json!(true));
    assert_eq!(preview["copies"][1]["same_content"], json!(true));
    let unrecoverable: Vec<_> = preview["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|region| region["state"] == json!("unrecoverable"))
        .collect();
    assert_eq!(unrecoverable.len(), 1);
    assert!(unrecoverable[0]["reason"]
        .as_str()
        .unwrap()
        .contains("disagree"));
}

#[test]
fn a_source_sidecar_verifies_an_intact_copy_and_ignores_self_asserted_candidate_sidecars() {
    let scratch = Scratch::new("sidecar");
    let intact = pattern(4 * 2048, 23);
    let mut damaged = intact.clone();
    damaged[1 * 2048..2 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("copy.mpg", &intact);
    // The expected SHA-256 sidecar is tied to the source, not the candidate.
    fs::write(
        scratch.path().join("source.mpg.sha256"),
        format!("{}  source.mpg\n", hex_digest(&sha256(&intact))),
    )
    .unwrap();

    let options = options_for(&source, &[&copy]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["sidecar_verified"], json!(true));
    let repaired: Vec<_> = preview["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|region| region["state"] == json!("repaired"))
        .collect();
    assert_eq!(repaired.len(), 1);
    assert_eq!(repaired[0]["proof"], json!("source_digest"));

    // An invalid source sidecar does not block multi-copy consensus.
    let copy_b = scratch.write("copy-b.mpg", &intact);
    fs::write(scratch.path().join("source.mpg.sha256"), [0xff, 0xfe]).unwrap();
    let consensus_options = options_for(&source, &[&copy, &copy_b]);
    let invalid_sidecar = run(&consensus_options).unwrap();
    assert_eq!(
        invalid_sidecar["copies"][0]["sidecar_verified"],
        json!(false)
    );
    assert_eq!(
        invalid_sidecar["regions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|region| region["state"] == json!("repaired"))
            .count(),
        1,
        "an invalid optional source sidecar does not block multi-copy consensus"
    );
}

#[test]
fn sidecar_digest_parsing_streams_past_large_valid_trailing_content() {
    struct RepeatedSidecar {
        digest: [u8; 64],
        offset: u64,
        length: u64,
    }

    impl std::io::Read for RepeatedSidecar {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            let remaining = self.length.saturating_sub(self.offset);
            let count = remaining.min(output.len() as u64) as usize;
            for (index, byte) in output[..count].iter_mut().enumerate() {
                let position = self.offset + index as u64;
                *byte = if position < self.digest.len() as u64 {
                    self.digest[position as usize]
                } else {
                    b'x'
                };
            }
            self.offset += count as u64;
            Ok(count)
        }
    }

    let expected = sha256(b"streamed sidecar checksum");
    let digest: [u8; 64] = hex_digest(&expected)
        .as_bytes()
        .try_into()
        .expect("a SHA-256 digest has 64 hexadecimal digits");
    let total = 64 * 1024 * 1024 + digest.len() as u64;
    let mut sidecar = RepeatedSidecar {
        digest,
        offset: 0,
        length: total,
    };

    assert_eq!(parse_sidecar_stream(&mut sidecar), Some(expected));
    assert_eq!(sidecar.offset, total, "the reader validates through EOF");
}

#[test]
fn sidecar_digest_parsing_validates_split_multibyte_utf8_and_rejects_invalid_utf8() {
    struct OneByteReader<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl std::io::Read for OneByteReader<'_> {
        fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.bytes.len() || output.is_empty() {
                return Ok(0);
            }
            output[0] = self.bytes[self.pos];
            self.pos += 1;
            Ok(1)
        }
    }

    let expected = sha256(b"multibyte utf8 sidecar");
    let hex = hex_digest(&expected);

    // Place 2-, 3-, and 4-byte UTF-8 sequences directly across the 8192-byte
    // std::io::BufReader boundary and verify both normal and 1-byte reads.
    let mut payload = Vec::new();
    payload.extend_from_slice(hex.as_bytes());
    payload.extend_from_slice(b"  ");
    while payload.len() < 8190 {
        payload.push(b'a');
    }
    payload.extend_from_slice("🎬日é\n".as_bytes());

    assert_eq!(parse_sidecar_stream(payload.as_slice()), Some(expected));
    assert_eq!(
        parse_sidecar_stream(OneByteReader {
            bytes: &payload,
            pos: 0,
        }),
        Some(expected)
    );

    // Truncated multi-byte UTF-8 sequence at EOF must be rejected.
    let mut truncated = payload.clone();
    truncated.extend_from_slice(&[0xF0, 0x9F]);
    assert_eq!(parse_sidecar_stream(truncated.as_slice()), None);

    // Invalid UTF-8 byte after the digest and past 8192 bytes must be rejected.
    let mut invalid = payload;
    invalid.push(0xFF);
    assert_eq!(parse_sidecar_stream(invalid.as_slice()), None);
}

#[test]
fn an_existing_different_output_requires_an_explicit_choice() {
    let scratch = Scratch::new("overwrite");
    let intact = pattern(4 * 2048, 29);
    let mut damaged = intact.clone();
    damaged[0..2048].iter_mut().for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);
    let output = scratch.write("taken.mpg", &pattern(4 * 2048, 31));

    let options = Options {
        source: source.clone(),
        copies: vec![copy_a.clone(), copy_b.clone()],
        output: Some(output.clone()),
        action: Action::Repair,
        ..Options::default()
    };
    let error = run(&options).unwrap_err();
    assert!(error.contains("already exists as a different file"));
    assert_eq!(scratch.read(&output), pattern(4 * 2048, 31));

    let overwrite = Options {
        overwrite: true,
        ..options.clone()
    };
    let answer = run(&overwrite).unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(scratch.read(&output), intact);
}

#[test]
fn in_place_repair_requires_the_explicit_choice() {
    let scratch = Scratch::new("in-place");
    let intact = pattern(4 * 2048, 37);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);

    let in_place = Options {
        source: source.clone(),
        copies: vec![copy_a.clone(), copy_b.clone()],
        output: Some(source.clone()),
        action: Action::Repair,
        ..Options::default()
    };
    let error = run(&in_place).unwrap_err();
    assert!(error.contains("repairing in place replaces the original"));
    assert_eq!(scratch.read(&source), damaged);

    let chosen = Options {
        overwrite: true,
        ..in_place.clone()
    };
    let answer = run(&chosen).unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["preserved_original"], json!(false));
    assert_eq!(scratch.read(&source), intact);
}

#[test]
fn a_disc_folder_is_repaired_file_by_file() {
    let scratch = Scratch::new("folder");
    let first = pattern(6 * 2048, 41);
    let second = pattern(5 * 2048, 43);
    let audio = pattern(3 * 2048, 47);
    let mut damaged_first = first.clone();
    damaged_first[4 * 2048..5 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.path().join("VIDEO_TS");
    scratch.write("VIDEO_TS/VTS_01_1.VOB", &damaged_first);
    scratch.write("VIDEO_TS/VTS_01_2.VOB", &second);
    scratch.write("VIDEO_TS/AUDIO_TS/AUDIO_01.dat", &audio);
    let donor_a = scratch.path().join("donor-a");
    fs::create_dir_all(donor_a.join("AUDIO_TS")).unwrap();
    scratch.write("donor-a/VTS_01_1.VOB", &first);
    scratch.write("donor-a/VTS_01_2.VOB", &second);
    scratch.write("donor-a/AUDIO_TS/AUDIO_01.dat", &audio);
    let donor_b = scratch.path().join("donor-b");
    fs::create_dir_all(donor_b.join("AUDIO_TS")).unwrap();
    scratch.write("donor-b/VTS_01_1.VOB", &first);
    scratch.write("donor-b/VTS_01_2.VOB", &second);
    scratch.write("donor-b/AUDIO_TS/AUDIO_01.dat", &audio);

    let options = Options {
        source: source.clone(),
        copies: vec![donor_a.clone(), donor_b.clone()],
        action: Action::Repair,
        ..Options::default()
    };
    let answer = run(&options).unwrap();
    assert_eq!(answer["kind"], json!("folder"));
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["files_repaired"], json!(1));
    assert_eq!(answer["blocks"]["repaired"], json!(1));
    assert_eq!(answer["blocks"]["intact"], json!(5 + 5 + 3));
    // The first MPEG-2 file of the folder is named and verified honestly.
    assert_eq!(answer["media"]["kind"], json!("mpeg2"));
    assert_eq!(answer["media"]["file"], json!("VTS_01_1.VOB"));

    let output = scratch.path().join("VIDEO_TS-repaired");
    assert_eq!(scratch.read(&output.join("VTS_01_1.VOB")), first);
    assert_eq!(scratch.read(&output.join("VTS_01_2.VOB")), second);
    assert_eq!(scratch.read(&output.join("AUDIO_TS/AUDIO_01.dat")), audio);
    // The original folder is preserved.
    assert_eq!(scratch.read(&source.join("VTS_01_1.VOB")), damaged_first);
}

#[test]
fn a_file_candidate_supplies_only_the_file_it_is_named_after() {
    let scratch = Scratch::new("named-file");
    let first = pattern(4 * 2048, 53);
    let second = pattern(4 * 2048, 59);
    let mut damaged_first = first.clone();
    damaged_first[1 * 2048..2 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.path().join("disc");
    scratch.write("disc/one.mpg", &damaged_first);
    scratch.write("disc/two.mpg", &second);
    let copy_a = scratch.write("a/one.mpg", &first);
    let copy_b = scratch.write("b/one.mpg", &first);

    let options = Options {
        source: source.clone(),
        copies: vec![copy_a.clone(), copy_b.clone()],
        ..Options::default()
    };
    let preview = run(&options).unwrap();
    let files = preview["files"].as_array().unwrap();
    assert_eq!(files[0]["path"], json!("one.mpg"));
    assert_eq!(files[0]["blocks"]["repaired"], json!(1));
    assert_eq!(files[1]["path"], json!("two.mpg"));
    assert_eq!(files[1]["blocks"]["repaired"], json!(0));
    assert_eq!(files[1]["blocks"]["unrecoverable"], json!(4));
    assert_eq!(
        files[1]["copies"][0]["reason"],
        json!("the candidate copy is named after a different file"),
        "the reason names honestly why the copy cannot supply this file"
    );
}

#[test]
fn a_folder_candidate_resolves_to_the_file_it_is_named_after() {
    let scratch = Scratch::new("resolved-folder");
    let intact = pattern(4 * 2048, 61);
    let mut damaged = intact.clone();
    damaged[0..2048].iter_mut().for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let folder_a = scratch.path().join("copies-a");
    fs::create_dir_all(&folder_a).unwrap();
    scratch.write("copies-a/source.mpg", &intact);
    let folder_b = scratch.path().join("copies-b");
    fs::create_dir_all(&folder_b).unwrap();
    scratch.write("copies-b/source.mpg", &intact);

    let options = options_for(&source, &[&folder_a, &folder_b]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["kind"], json!("folder"));
    assert_eq!(preview["copies"][0]["same_content"], json!(true));
    assert_eq!(preview["blocks"]["repaired"], json!(1));
    assert!(preview["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|warning| warning.as_str().unwrap().contains("resolved")));
}

#[test]
fn an_empty_source_is_reported_honestly() {
    let scratch = Scratch::new("empty");
    let source = scratch.write("source.mpg", &[]);
    let copy = scratch.write("copy.mpg", &pattern(2048, 67));

    let options = options_for(&source, &[&copy]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["blocks"]["total"], json!(0));
    assert!(preview["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|warning| warning.as_str().unwrap().contains("empty")));

    let mut repair = options.clone();
    repair.action = Action::Repair;
    assert!(run(&repair).is_err());
}

#[test]
fn region_merging_groups_consecutive_runs() {
    let scratch = Scratch::new("regions");
    let intact = pattern(6 * 2048, 73);
    let mut damaged = intact.clone();
    damaged[3 * 2048..5 * 2048].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let copy_a = scratch.write("copy-a.bin", &intact[..5 * 2048]);
    let copy_b = scratch.write("copy-b.bin", &intact[..5 * 2048]);
    let options = options_for(&source, &[&copy_a, &copy_b]);
    let report = run(&options).unwrap();
    let regions = report["regions"].as_array().unwrap();
    assert_eq!(regions.len(), 3);
    assert_eq!(regions[0]["state"], json!("intact"));
    assert_eq!(regions[1]["state"], json!("repaired"));
    assert_eq!(regions[1]["start"], json!(3 * 2048));
    assert_eq!(regions[1]["length"], json!(4096));
    assert_eq!(regions[1]["proof"], json!("consensus"));
    assert_eq!(regions[2]["state"], json!("unrecoverable"));
    assert_eq!(regions[2]["length"], json!(2048));
}

// ---------------------------------------------------------------------------
// Real playable media.
// ---------------------------------------------------------------------------

#[test]
fn a_real_mpeg2_clip_is_repaired_and_still_plays() {
    let scratch = Scratch::new("mpeg2");
    // A clip large enough that the default 2048-byte sectors span many
    // blocks, so damaged and intact regions are told apart honestly.
    let intact = mpeg2_clip(640, 480, 12, 128);
    assert!(!intact.is_empty());
    let mut damaged = intact.clone();
    // Zero a wide middle region so the damage spans real picture data.
    let start = intact.len() / 4;
    let end = intact.len() / 2;
    damaged[start..end].iter_mut().for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("copy.mpg", &intact);

    let options = options_for(&source, &[&copy]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["media"]["kind"], json!("mpeg2"));
    let source_media = &preview["media_source"];
    assert!(
        source_media["playable"] == json!(false) || source_media["frames"] == json!(0),
        "the damaged source does not play cleanly: {source_media}"
    );
    assert!(preview["blocks"]["repaired"].as_u64().unwrap_or(0) > 0);

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let answer = run(&repair).unwrap();
    assert_eq!(answer["written"], json!(true));
    let media = &answer["media"];
    assert_eq!(
        media["playable"],
        json!(true),
        "the repaired clip plays: {media}"
    );
    assert_eq!(
        media["frames"],
        json!(decode_mpeg2(&intact)
            .expect("the intact clip decodes")
            .len())
    );
    assert_eq!(media["concealed_macroblocks"], json!(0));
    assert_eq!(media["skipped_packets"], json!(0));

    let repaired = scratch.read(&scratch.path().join("source-repaired.mpg"));
    assert_eq!(&repaired[start..end], &intact[start..end]);
    assert_eq!(scratch.read(&source), damaged);
}

#[test]
fn a_real_mpeg2_clip_refuses_a_different_copy() {
    let scratch = Scratch::new("mpeg2-different");
    let intact = mpeg2_clip(640, 480, 12, 100);
    let mut damaged = intact.clone();
    let start = intact.len() / 4;
    let end = intact.len() / 2;
    damaged[start..end].iter_mut().for_each(|byte| *byte = 0);
    let other = mpeg2_clip(640, 480, 12, 200);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("other.mpg", &other);

    let options = options_for(&source, &[&copy]);
    let preview = run(&options).unwrap();
    assert_eq!(preview["copies"][0]["same_content"], json!(false));
    let mut repair = options.clone();
    repair.action = Action::Repair;
    assert!(run(&repair).unwrap_err().contains("same source content"));
}

// ---------------------------------------------------------------------------
// The operation entry point.
// ---------------------------------------------------------------------------

#[test]
fn operation_answers_preview_and_repair() {
    let scratch = Scratch::new("operation");
    let intact = pattern(6 * 2048, 71);
    let mut damaged = intact.clone();
    damaged[5 * 2048..6 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);

    let preview = operation(&request_for(&source, &[&copy_a, &copy_b], "preview")).unwrap();
    assert_eq!(preview["operation"], json!(OPERATION));
    assert_eq!(preview["action"], json!("preview"));
    assert_eq!(preview["blocks"]["repaired"], json!(1));

    let repair = operation(&request_for(&source, &[&copy_a, &copy_b], "repair")).unwrap();
    assert_eq!(repair["operation"], json!(OPERATION));
    assert_eq!(repair["action"], json!("repair"));
    assert_eq!(repair["written"], json!(true));
    assert_eq!(
        scratch.read(&scratch.path().join("source-repaired.mpg")),
        intact
    );

    // The GUI list-row shape is accepted too.
    let rows = json!({
        "source": source.to_string_lossy(),
        "copies": [
            {"copies": copy_a.to_string_lossy()},
            {"copies": copy_b.to_string_lossy()},
        ],
        "action": "preview",
    });
    let answer = operation(&rows).unwrap();
    assert_eq!(answer["blocks"]["repaired"], json!(1));

    // A bad request is refused before any I/O.
    assert!(operation(&json!({"copies": [copy_a.to_string_lossy()]})).is_err());
    assert!(operation(&json!({"source": source.to_string_lossy()})).is_err());
}

// ---------------------------------------------------------------------------
// Regression tests for folder refusal, truthful written, block-parallel scan,
// uncapped block_size, and R16 shared memory budget enforcement.
// ---------------------------------------------------------------------------

#[test]
fn repeated_identical_file_and_folder_repairs_report_written_false() {
    let scratch = Scratch::new("repeat-written");
    let intact = pattern(8 * 2048, 73);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy_a = scratch.write("copy-a.mpg", &intact);
    let copy_b = scratch.write("copy-b.mpg", &intact);
    let output = scratch.path().join("repaired.mpg");

    let options = Options {
        source: source.clone(),
        copies: vec![copy_a.clone(), copy_b.clone()],
        output: Some(output.clone()),
        action: Action::Repair,
        ..Options::default()
    };
    let first = run(&options).unwrap();
    assert_eq!(first["written"], json!(true));
    assert_eq!(first["media"]["written"], json!(true));

    // A second identical repair finds the output already exact and writes nothing.
    let second = run(&options).unwrap();
    assert_eq!(second["written"], json!(false));
    assert_eq!(second["media"]["written"], json!(false));
    assert_eq!(scratch.read(&output), intact);

    // Same truthful written behavior for folder repair.
    let disc = scratch.path().join("disc");
    let donor_a = scratch.path().join("donor-a");
    let donor_b = scratch.path().join("donor-b");
    let out_dir = scratch.path().join("disc-out");
    scratch.write("disc/VTS_01_1.VOB", &damaged);
    scratch.write("donor-a/VTS_01_1.VOB", &intact);
    scratch.write("donor-b/VTS_01_1.VOB", &intact);
    let folder_opts = Options {
        source: disc,
        copies: vec![donor_a, donor_b],
        output: Some(out_dir.clone()),
        action: Action::Repair,
        ..Options::default()
    };
    let first_folder = run(&folder_opts).unwrap();
    assert_eq!(first_folder["written"], json!(true));
    let second_folder = run(&folder_opts).unwrap();
    assert_eq!(second_folder["written"], json!(false));
    assert_eq!(scratch.read(&out_dir.join("VTS_01_1.VOB")), intact);
}

#[test]
fn folder_repair_that_fixes_nothing_fails_and_writes_nothing() {
    let scratch = Scratch::new("folder-nothing");
    let intact = pattern(6 * 2048, 79);
    let mut damaged = intact.clone();
    damaged[1 * 2048..2 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let different = pattern(6 * 2048, 83);

    // 1. Mismatched donor folder with the same filename must fail and write nothing.
    let disc = scratch.path().join("disc-mismatch");
    let wrong_donor = scratch.path().join("wrong-donor");
    let out_mismatch = scratch.path().join("out-mismatch");
    scratch.write("disc-mismatch/VTS_01_1.VOB", &damaged);
    scratch.write("wrong-donor/VTS_01_1.VOB", &different);
    let err = run(&Options {
        source: disc.clone(),
        copies: vec![wrong_donor.clone()],
        output: Some(out_mismatch.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(
        err.contains("same source content"),
        "unexpected error: {err}"
    );
    assert!(
        !out_mismatch.exists(),
        "output folder must not be created on refusal"
    );

    // Preview on the mismatched folder still reports honestly without failing.
    let preview = run(&Options {
        source: disc,
        copies: vec![wrong_donor],
        output: Some(out_mismatch),
        action: Action::Preview,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(preview["written"], json!(false));
    assert_eq!(preview["files_repaired"], json!(0));
    assert_eq!(preview["blocks"]["repaired"], json!(0));
    assert_eq!(preview["blocks"]["unrecoverable"], json!(6));

    // 2. Folder with disagreeing donors that cannot repair any damaged block must fail.
    let disc_disagree = scratch.path().join("disc-disagree");
    let donor_a = scratch.path().join("donor-a");
    let donor_b = scratch.path().join("donor-b");
    let out_disagree = scratch.path().join("out-disagree");
    let mut alt_a = intact.clone();
    let mut alt_b = intact.clone();
    alt_a[1 * 2048..2 * 2048].fill(1);
    alt_b[1 * 2048..2 * 2048].fill(2);
    scratch.write("disc-disagree/VTS_01_1.VOB", &damaged);
    scratch.write("donor-a/VTS_01_1.VOB", &alt_a);
    scratch.write("donor-b/VTS_01_1.VOB", &alt_b);
    let err = run(&Options {
        source: disc_disagree,
        copies: vec![donor_a, donor_b],
        output: Some(out_disagree.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(
        err.contains("no damaged region"),
        "unexpected error for unrecoverable folder: {err}"
    );
    assert!(!out_disagree.exists());

    // 3. Already-intact folder with zero blocks repaired must fail and write nothing.
    let disc_clean = scratch.path().join("disc-clean");
    let donor_clean = scratch.path().join("donor-clean");
    let out_clean = scratch.path().join("out-clean");
    scratch.write("disc-clean/VTS_01_1.VOB", &intact);
    scratch.write("donor-clean/VTS_01_1.VOB", &intact);
    let err = run(&Options {
        source: disc_clean,
        copies: vec![donor_clean],
        output: Some(out_clean.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(err.contains("needed repair"), "unexpected error: {err}");
    assert!(!out_clean.exists());

    // 4. Empty source folder must fail on repair.
    let empty_dir = scratch.path().join("empty-disc");
    let out_empty = scratch.path().join("out-empty");
    fs::create_dir_all(&empty_dir).unwrap();
    let err = run(&Options {
        source: empty_dir,
        copies: vec![scratch.path().join("donor-clean")],
        output: Some(out_empty.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(err.contains("no files"), "unexpected error: {err}");
    assert!(!out_empty.exists());
}

#[test]
fn single_donor_uses_block_parallel_scan_across_workers() {
    let scratch = Scratch::new("parallel-single");
    let data = pattern(64 * 2048 + 777, 89);
    let path = scratch.write("donor.bin", &data);
    let policy = memory_budget::system_policy_for(ResourceMode::Standard);

    let serial = scan_file_parallel(&path, 2048, 1, true, &policy).unwrap();
    let parallel = scan_file_parallel(&path, 2048, 4, true, &policy).unwrap();

    assert_eq!(serial.workers_used, 1);
    assert_eq!(
        parallel.workers_used, 4,
        "single donor must fan out across block workers"
    );
    assert_eq!(parallel.size, data.len() as u64);
    assert_eq!(parallel.hashes, serial.hashes);
    assert_eq!(parallel.whole, serial.whole);
    assert_eq!(parallel.whole, Some(sha256(&data)));

    // Worker budgeting gives all workers to a single copy and avoids oversubscription.
    assert_eq!(block_workers_for_task(1, 16, 0), 16);
    let sum_two: usize = (0..2).map(|i| block_workers_for_task(2, 16, i)).sum();
    assert_eq!(sum_two, 16);
    let sum_three: usize = (0..3).map(|i| block_workers_for_task(3, 8, i)).sum();
    assert_eq!(sum_three, 8);
    assert_eq!(block_workers_for_task(20, 16, 0), 1);
}

#[test]
fn block_size_above_64_mib_is_accepted_and_streams_under_budget() {
    let above_cap: u64 = 128 * 1024 * 1024;
    let scratch = Scratch::new_exclusive("large-block");
    let intact = pattern(32 * 1024, 97);
    let mut damaged = intact.clone();
    damaged[1024..2048].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let copy = scratch.write("copy.bin", &intact);
    let output = scratch.path().join("repaired.bin");

    // With block_size = 128 MiB on a 32 KiB file, there is 1 block; use a
    // tight 16 KiB headroom ceiling to prove we stream rather than allocating
    // a 128 MiB buffer or reading the whole 32 KiB file into memory.
    let _lock = memory_budget::shared_budget_test_lock();
    let baseline = memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .resident_system();
    let _guard = memory_budget::enter_local_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(baseline.saturating_add(16 * 1024)),
        reserve: None,
    });
    let answer = operation(&json!({
        "source": source.to_string_lossy(),
        "copies": [copy.to_string_lossy()],
        "output": output.to_string_lossy(),
        "action": "preview",
        "block_size": above_cap,
        "workers": 2,
        "resource_mode": "standard",
    }))
    .unwrap();
    assert_eq!(answer["block_size"], json!(above_cap));
    assert_eq!(answer["blocks"]["total"], json!(1));
}

#[test]
fn shared_memory_budget_bounds_standard_mode_and_yolo_lifts_cap() {
    let scratch = Scratch::new_exclusive("budget-modes");
    let intact = pattern(32 * 1024, 101);
    let mut damaged = intact.clone();
    damaged[2048..4096].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let copy = scratch.write("copy.bin", &intact);
    let expected_digest = Some(sha256(&intact));
    let output = scratch.path().join("out.bin");

    let _lock = memory_budget::shared_budget_test_lock();
    let baseline = memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .resident_system();

    // Both ceilings are smaller than the 32 KiB file. With 4 KiB blocks
    // the damage is in the first block, so the report has only two regions.
    // Default sectors split the intact prefix and suffix into separate rows.
    for (block_size, headroom, regions, target) in [
        (4096, 4096, 2, output.clone()),
        (
            DEFAULT_BLOCK_SIZE,
            8192,
            3,
            scratch.path().join("sectors.bin"),
        ),
    ] {
        let _guard = memory_budget::enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline.saturating_add(headroom)),
            reserve: None,
        });
        let answer = run(&Options {
            source: source.clone(),
            copies: vec![copy.clone()],
            output: Some(target.clone()),
            action: Action::Repair,
            block_size,
            expected_sha256: expected_digest,
            workers: 2,
            resource_mode: ResourceMode::Standard,
            ..Options::default()
        })
        .unwrap();
        assert_eq!(answer["written"], json!(true));
        assert_eq!(answer["regions"].as_array().unwrap().len(), regions);
        assert_eq!(scratch.read(&target), intact);
        assert_eq!(resident_bytes(), baseline);
    }

    // 2. A 256-byte headroom ceiling cannot fit the block hash table in
    // Standard mode, so Standard mode refuses truthfully while YOLO lifts
    // software budget caps and succeeds.
    let output_yolo = scratch.path().join("out-yolo.bin");
    {
        let _guard = memory_budget::enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline.saturating_add(256)),
            reserve: None,
        });
        let err = run(&Options {
            source: source.clone(),
            copies: vec![copy.clone()],
            output: Some(output_yolo.clone()),
            action: Action::Repair,
            expected_sha256: expected_digest,
            resource_mode: ResourceMode::Standard,
            ..Options::default()
        })
        .unwrap_err();
        assert!(
            err.contains("memory budget"),
            "Standard mode must report budget refusal honestly: {err}"
        );
        assert!(!output_yolo.exists());

        let yolo = run(&Options {
            source,
            copies: vec![copy],
            output: Some(output_yolo.clone()),
            action: Action::Repair,
            expected_sha256: expected_digest,
            resource_mode: ResourceMode::Yolo,
            ..Options::default()
        })
        .unwrap();
        assert_eq!(yolo["written"], json!(true));
        assert_eq!(scratch.read(&output_yolo), intact);
    }
}

fn resident_bytes() -> u64 {
    memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .resident_system()
}

#[test]
fn planner_budget_tracks_live_hashes_and_releases_them_after_classification() {
    let scratch = Scratch::new_exclusive("hash-lifetime");
    let _lock = memory_budget::shared_budget_test_lock();
    let baseline = resident_bytes();
    let config = BudgetConfig::new(ResourceMode::Standard);
    let _guard = memory_budget::enter_local_config(config);
    let policy = memory_budget::shared_system_policy();
    let intact = pattern(256 * 512, 101);
    let mut damaged = intact.clone();
    damaged[512..1536].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let paths = [
        scratch.write("left.bin", &intact),
        scratch.write("right.bin", &intact),
    ];
    let scans = || {
        let source_id = file_identity(&source);
        let source = scan_file_parallel(&source, 512, 1, false, &policy).unwrap();
        let copies = scan_candidates(
            &paths,
            SourceName::File(None),
            &source.hashes,
            source_id.as_ref(),
            None,
            512,
            DEFAULT_MIN_MATCH_PERCENT,
            2,
            config,
            &policy,
        )
        .unwrap();
        (source, copies)
    };
    let (scan, copies) = scans();
    for copy in copies.entries.iter() {
        assert_eq!(copy.candidate.hashes.len(), 256);
        assert_eq!(
            copy.hash_lease.reserved_bytes(),
            (copy.candidate.hashes.capacity() * 32) as u64
        );
    }
    assert!(resident_bytes() >= baseline + 3 * 256 * 32);
    let plan = plan_verdicts(scan, copies, None, 512, &policy).unwrap();
    assert_eq!(plan.regions.len(), 3);
    assert_eq!(
        plan.regions[1].decision,
        Decision::Repaired(0, Proof::Consensus)
    );
    for copy in plan.copies.entries.iter() {
        assert_eq!(copy.candidate.hashes.capacity(), 0);
        assert_eq!(copy.hash_lease.reserved_bytes(), 0);
    }
    assert_eq!(
        resident_bytes() - baseline,
        plan.regions.reserved_bytes()
            + plan.copies.entries.reserved_bytes()
            + plan.copies.metadata.reserved_bytes()
    );
    drop(plan);
    assert_eq!(resident_bytes(), baseline);

    // Stop first at the temporary candidate ordering, then at the first run.
    for (extra, scope) in [
        (0, "groups"),
        (std::mem::size_of_val(&[0usize; 2]), "regions"),
    ] {
        let (scan, copies) = scans();
        let _tight = memory_budget::enter_local_config(BudgetConfig {
            ceiling: Ceiling::Bytes(resident_bytes() + extra as u64),
            ..config
        });
        let err = plan_verdicts(scan, copies, None, 512, &policy)
            .err()
            .unwrap();
        assert!(
            err.contains(scope) && err.contains("memory budget"),
            "{err}"
        );
        assert_eq!(resident_bytes(), baseline);
    }
}

#[test]
fn planner_budget_bounds_fragmented_regions_before_publication() {
    let scratch = Scratch::new_exclusive("fragmented");
    let _lock = memory_budget::shared_budget_test_lock();
    let baseline = resident_bytes();
    // Both hash tables (16 KiB) and a scan buffer fit. Alternating damage
    // requires 256 distinct regions, each naming its donor and reason.
    let intact = pattern(256 * 512, 43);
    let mut damaged = intact.clone();
    for block in damaged.chunks_exact_mut(512).step_by(2) {
        block.fill(0);
    }
    let source = scratch.write("source.bin", &damaged);
    let copy = scratch.write("copy.bin", &intact);
    let output = scratch.path().join("repaired.bin");
    let mut options = Options {
        output: Some(output.clone()),
        block_size: 512,
        expected_sha256: Some(sha256(&intact)),
        workers: 1,
        ..options_for(&source, &[&copy])
    };
    let _guard = memory_budget::enter_local_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(baseline + 28 * 1024),
        reserve: None,
    });
    for mode in [ResourceMode::Standard, ResourceMode::Performance] {
        options.resource_mode = mode;
        for action in [Action::Preview, Action::Repair] {
            options.action = action;
            let err = run(&options)
                .err()
                .expect("the region plan must exceed the budget");
            assert!(err.contains("memory budget"), "{err}");
            assert_eq!(resident_bytes(), baseline);
            assert!(!output.exists());
            assert!(!scratch.path().join("repaired.bin.part").exists());
            assert_eq!(scratch.read(&source), damaged);
        }
    }
    options.resource_mode = ResourceMode::Yolo;
    let report = run(&options).unwrap();
    assert_eq!(report["regions"].as_array().unwrap().len(), 256);
    assert_eq!(scratch.read(&output), intact);
    assert_eq!(resident_bytes(), baseline);
}

#[test]
fn merged_folder_repairs_preserve_the_uncovered_part_of_a_sector() {
    let scratch = Scratch::new("partial-sector");
    let intact = pattern(8 * 512, 57);
    let mut damaged = intact.clone();
    damaged[4 * 512..].fill(0);
    let covered = 5 * 512 + 17;
    let output = scratch.path().join("out");
    for file in ["first.bin", "sub/second.bin"] {
        scratch.write(&format!("source/{file}"), &damaged);
        scratch.write(&format!("copy-a/{file}"), &intact[..covered]);
        scratch.write(&format!("copy-b/{file}"), &intact[..covered]);
    }
    let options = Options {
        source: scratch.path().join("source"),
        copies: vec![scratch.path().join("copy-a"), scratch.path().join("copy-b")],
        action: Action::Repair,
        block_size: 512,
        output: Some(output.clone()),
        ..Options::default()
    };
    let report = run(&options).unwrap();
    assert_eq!(report["bytes_recovered"], 2 * (512 + 17));
    assert_eq!(report["blocks"]["repaired"], 4);
    for file in ["first.bin", "sub/second.bin"] {
        let bytes = scratch.read(&output.join(file));
        assert_eq!(&bytes[..covered], &intact[..covered]);
        assert_eq!(&bytes[covered..], &damaged[covered..]);
    }
    assert_eq!(run(&options).unwrap()["written"], false);
}

#[test]
fn planner_budget_accumulates_folder_plans_before_any_file_is_written() {
    let scratch = Scratch::new_exclusive("folder-residency");
    let _lock = memory_budget::shared_budget_test_lock();
    let baseline = resident_bytes();
    let intact = pattern(64 * 512, 31);
    let mut damaged = intact.clone();
    damaged[512..1024].fill(0);
    let source = scratch.path().join("disc");
    let copy_a = scratch.path().join("copy-a");
    let copy_b = scratch.path().join("copy-b");
    let output = scratch.path().join("output");
    let options = Options {
        output: Some(output.clone()),
        action: Action::Repair,
        block_size: 512,
        workers: 1,
        ..options_for(&source, &[&copy_a, &copy_b])
    };
    {
        let _guard = memory_budget::enter_local_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 24 * 1024),
            reserve: None,
        });
        for i in 0..12 {
            scratch.write(&format!("disc/{i}.bin"), &damaged);
            scratch.write(&format!("copy-a/{i}.bin"), &intact);
            scratch.write(&format!("copy-b/{i}.bin"), &intact);
            if i == 0 {
                let mut preview = options.clone();
                preview.action = Action::Preview;
                assert_eq!(run(&preview).unwrap()["files_repaired"], 1);
                assert_eq!(resident_bytes(), baseline);
            }
        }
        let err = run(&options)
            .err()
            .expect("retained files must share one budget");
        assert!(err.contains("memory budget"), "{err}");
        assert_eq!(resident_bytes(), baseline);
        assert!(!output.exists());
    }
    let report = run(&options).unwrap();
    assert_eq!(report["files_repaired"], 12);
    for i in 0..12 {
        assert_eq!(scratch.read(&output.join(format!("{i}.bin"))), intact);
    }
    assert_eq!(resident_bytes(), baseline);
}

// ---------------------------------------------------------------------------
// Regression tests for proof integrity (Audit Finding 1).
// ---------------------------------------------------------------------------

#[test]
fn half_threshold_and_single_unproven_binary_probes_never_corrupt_source() {
    let scratch = Scratch::new("half-threshold-probe");
    // Exact audit probe #1: 8,192-byte source of zeroes vs 4,096 zero + 4,096 0xff.
    let source_bytes = vec![0x00u8; 4 * 2048];
    let mut half_corrupt = vec![0x00u8; 4 * 2048];
    half_corrupt[2 * 2048..].fill(0xff);
    let source = scratch.write("source.bin", &source_bytes);
    let copy_half = scratch.write("copy-half.bin", &half_corrupt);
    let out_half = scratch.path().join("out-half.bin");

    let preview_half = run(&Options {
        source: source.clone(),
        copies: vec![copy_half.clone()],
        output: Some(out_half.clone()),
        action: Action::Preview,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(preview_half["copies"][0]["same_content"], json!(false));
    assert_eq!(preview_half["blocks"]["repaired"], json!(0));
    assert_eq!(preview_half["bytes_recovered"], json!(0));

    let err_half = run(&Options {
        source: source.clone(),
        copies: vec![copy_half],
        output: Some(out_half.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(err_half.contains("same source content"), "{err_half}");
    assert!(!out_half.exists());
    assert_eq!(scratch.read(&source), source_bytes);

    // 75% matching single candidate with 1 corrupted 0xff block: passes overlap
    // pre-filter, yet has NO source digest, NO consensus, and NO MPEG-2 decode
    // proof -> MUST remain unrecoverable and MUST refuse to write!
    let mut quarter_corrupt = vec![0x00u8; 4 * 2048];
    quarter_corrupt[3 * 2048..].fill(0xff);
    let copy_quarter = scratch.write("copy-quarter.bin", &quarter_corrupt);
    let out_quarter = scratch.path().join("out-quarter.bin");

    let preview_quarter = run(&Options {
        source: source.clone(),
        copies: vec![copy_quarter.clone()],
        output: Some(out_quarter.clone()),
        action: Action::Preview,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(preview_quarter["copies"][0]["same_content"], json!(true));
    assert_eq!(preview_quarter["blocks"]["repaired"], json!(0));
    assert_eq!(preview_quarter["blocks"]["unrecoverable"], json!(1));
    assert_eq!(preview_quarter["bytes_recovered"], json!(0));

    let err_quarter = run(&Options {
        source: source.clone(),
        copies: vec![copy_quarter],
        output: Some(out_quarter.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(
        err_quarter.contains("can be verified and repaired"),
        "{err_quarter}"
    );
    assert!(!out_quarter.exists());

    // Even renaming opaque binary probes to `.mpg` cannot bypass verification
    // because the MPEG-2 decoder decodes 0 pictures.
    let mpg_source = scratch.write("fake.mpg", &source_bytes);
    let mpg_copy = scratch.write("fake-copy.mpg", &quarter_corrupt);
    let mpg_out = scratch.path().join("fake-out.mpg");
    let err_mpg = run(&Options {
        source: mpg_source,
        copies: vec![mpg_copy],
        output: Some(mpg_out.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(
        err_mpg.contains("can be verified and repaired"),
        "{err_mpg}"
    );
    assert!(!mpg_out.exists());
}

#[test]
fn self_consistent_candidate_sidecar_is_never_trusted_as_proof() {
    let scratch = Scratch::new("corrupt-sidecar-probe");
    // Exact audit probe #2: source of zeroes + candidate with one 0xff block
    // at offset 2048 + a .sha256 sidecar generated from that corrupt candidate.
    let source_bytes = vec![0x00u8; 4 * 2048];
    let mut corrupt = vec![0x00u8; 4 * 2048];
    corrupt[2048..4096].fill(0xff);
    let source = scratch.write("source.bin", &source_bytes);
    let copy = scratch.write("copy.bin", &corrupt);
    fs::write(
        scratch.path().join("copy.bin.sha256"),
        format!("{}  copy.bin\n", hex_digest(&sha256(&corrupt))),
    )
    .unwrap();
    let out = scratch.path().join("out.bin");

    let preview = run(&Options {
        source: source.clone(),
        copies: vec![copy.clone()],
        output: Some(out.clone()),
        action: Action::Preview,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(preview["copies"][0]["sidecar_verified"], json!(false));
    assert_eq!(preview["blocks"]["repaired"], json!(0));
    assert_eq!(preview["blocks"]["unrecoverable"], json!(1));
    assert_eq!(preview["bytes_recovered"], json!(0));

    let err = run(&Options {
        source: source.clone(),
        copies: vec![copy],
        output: Some(out.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(err.contains("can be verified and repaired"), "{err}");
    assert!(!out.exists());
    assert_eq!(scratch.read(&source), source_bytes);
}

#[test]
fn verified_intact_source_digest_prevents_any_overwrite() {
    let scratch = Scratch::new("intact-source-digest");
    let intact = pattern(4 * 2048, 211);
    let mut corrupt = intact.clone();
    corrupt[2048..4096].fill(0xff);
    let source = scratch.write("source.bin", &intact);
    let copy_a = scratch.write("copy-a.bin", &corrupt);
    let copy_b = scratch.write("copy-b.bin", &corrupt);
    let out = scratch.path().join("out.bin");

    // Even when two corrupt copies agree on a different block, a source that
    // matches its expected SHA-256 digest is cryptographically intact.
    let preview = run(&Options {
        source: source.clone(),
        copies: vec![copy_a.clone(), copy_b.clone()],
        output: Some(out.clone()),
        action: Action::Preview,
        expected_sha256: Some(sha256(&intact)),
        ..Options::default()
    })
    .unwrap();
    assert_eq!(preview["blocks"]["intact"], json!(4));
    assert_eq!(preview["blocks"]["repaired"], json!(0));
    assert_eq!(preview["blocks"]["unrecoverable"], json!(0));

    let err = run(&Options {
        source,
        copies: vec![copy_a, copy_b],
        output: Some(out.clone()),
        action: Action::Repair,
        expected_sha256: Some(sha256(&intact)),
        ..Options::default()
    })
    .unwrap_err();
    assert!(err.contains("needed repair"), "{err}");
    assert!(!out.exists());
}

#[test]
fn expected_sha256_repairs_heavily_damaged_source_from_verified_copy() {
    let scratch = Scratch::new("heavy-damage-digest");
    let intact = pattern(4 * 2048, 223);
    // 75% of the source is zeroed (below 51% overlap), yet expected_sha256
    // cryptographically verifies the intact copy.
    let mut damaged = intact.clone();
    damaged[2048..].fill(0);
    let source = scratch.write("source.bin", &damaged);
    let copy = scratch.write("copy.bin", &intact);
    let out = scratch.path().join("repaired.bin");

    let answer = operation(&json!({
        "source": source.to_string_lossy(),
        "copies": [copy.to_string_lossy()],
        "output": out.to_string_lossy(),
        "action": "repair",
        "expected_sha256": hex_digest(&sha256(&intact)),
    }))
    .unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["copies"][0]["sidecar_verified"], json!(true));
    assert_eq!(answer["blocks"]["repaired"], json!(3));
    let repaired: Vec<_> = answer["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["state"] == json!("repaired"))
        .collect();
    assert_eq!(repaired.len(), 1);
    assert_eq!(repaired[0]["proof"], json!("source_digest"));
    assert_eq!(scratch.read(&out), intact);
}

#[test]
fn consensus_rejects_ties_and_duplicate_file_aliases() {
    let scratch = Scratch::new("consensus-ties");
    let intact = pattern(6 * 2048, 227);
    let mut damaged = intact.clone();
    damaged[2 * 2048..3 * 2048].fill(0);
    let mut alt_a = intact.clone();
    let mut alt_b = intact.clone();
    alt_a[2 * 2048..3 * 2048].fill(0x11);
    alt_b[2 * 2048..3 * 2048].fill(0x22);

    let source = scratch.write("source.bin", &damaged);
    let a1 = scratch.write("a1.bin", &alt_a);
    let a2 = scratch.write("a2.bin", &alt_a);
    let b1 = scratch.write("b1.bin", &alt_b);
    let b2 = scratch.write("b2.bin", &alt_b);

    // 2 vs 2 tie across four copies must remain unrecoverable.
    let tied = run(&options_for(&source, &[&a1, &a2, &b1, &b2])).unwrap();
    assert_eq!(tied["blocks"]["repaired"], json!(0));
    assert_eq!(tied["blocks"]["unrecoverable"], json!(1));

    // Passing the exact same corrupt file twice via a hard link cannot forge
    // a 2-copy consensus vote in preview or repair, on Unix or Windows.
    let alias = scratch.path().join("a1-link.bin");
    fs::hard_link(&a1, &alias).unwrap();
    assert_eq!(
        file_identity(&a1),
        file_identity(&alias),
        "hard link must resolve to the same physical file identity"
    );
    let aliased = run(&options_for(&source, &[&a1, &alias])).unwrap();
    assert_eq!(aliased["blocks"]["repaired"], json!(0));
    assert_eq!(aliased["blocks"]["unrecoverable"], json!(1));

    let out = scratch.path().join("aliased-out.bin");
    let alias_err = run(&Options {
        source: source.clone(),
        copies: vec![a1.clone(), alias.clone()],
        output: Some(out.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(
        alias_err.contains("can be verified and repaired"),
        "{alias_err}"
    );
    assert!(
        !out.exists(),
        "forged hard-link consensus must not write output"
    );

    // Passing a hard link to the source itself must be rejected as a source
    // alias rather than counted as an independent matching candidate.
    let source_link = scratch.path().join("source-link.bin");
    fs::hard_link(&source, &source_link).unwrap();
    assert_eq!(
        file_identity(&source),
        file_identity(&source_link),
        "hard link to source must share physical identity with source"
    );
    let self_aliased = run(&options_for(&source, &[&source_link])).unwrap();
    assert_eq!(self_aliased["copies"][0]["same_content"], json!(false));
    assert!(
        self_aliased["copies"][0]["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("same file as the source"),
        "expected source-alias rejection, got {}",
        self_aliased["copies"][0]
    );
    assert!(self_aliased["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap_or_default().contains("source itself")));
}

#[test]
fn small_block_sizes_below_512_repair_accurately() {
    let scratch = Scratch::new("small-blocks");

    // 1. Single-byte granularity (`block_size = 1`) via multi-copy consensus.
    let intact = pattern(64, 173);
    let mut damaged = intact.clone();
    damaged[19] ^= 0xff;
    damaged[42] ^= 0x55;
    let source = scratch.write("tiny.bin", &damaged);
    let copy_a = scratch.write("tiny-a.bin", &intact);
    let copy_b = scratch.write("tiny-b.bin", &intact);
    let out_one = scratch.path().join("tiny-repaired-1.bin");

    let one_byte = operation(&json!({
        "source": source.to_string_lossy(),
        "copies": [copy_a.to_string_lossy(), copy_b.to_string_lossy()],
        "output": out_one.to_string_lossy(),
        "action": "repair",
        "block_size": 1,
    }))
    .unwrap();
    assert_eq!(one_byte["block_size"], json!(1));
    assert_eq!(one_byte["written"], json!(true));
    assert_eq!(one_byte["blocks"]["total"], json!(64));
    assert_eq!(one_byte["blocks"]["repaired"], json!(2));
    assert_eq!(one_byte["blocks"]["intact"], json!(62));
    assert_eq!(one_byte["bytes_recovered"], json!(2));
    assert_eq!(scratch.read(&out_one), intact);

    // 2. 64-byte blocks with source-tied expected_sha256 digest.
    let intact_64 = pattern(8 * 64, 191);
    let mut damaged_64 = intact_64.clone();
    damaged_64[128..192].fill(0);
    let src_64 = scratch.write("small64.bin", &damaged_64);
    let copy_64 = scratch.write("small64-copy.bin", &intact_64);
    let out_64 = scratch.path().join("small64-repaired.bin");
    let expected_hex = hex_digest(&sha256(&intact_64));

    let rep_64 = operation(&json!({
        "source": src_64.to_string_lossy(),
        "copies": [copy_64.to_string_lossy()],
        "output": out_64.to_string_lossy(),
        "action": "repair",
        "block_size": 64,
        "expected_sha256": expected_hex,
    }))
    .unwrap();
    assert_eq!(rep_64["block_size"], json!(64));
    assert_eq!(rep_64["written"], json!(true));
    assert_eq!(rep_64["blocks"]["repaired"], json!(1));
    assert_eq!(rep_64["bytes_recovered"], json!(64));
    assert_eq!(scratch.read(&out_64), intact_64);

    // 3. Zero-byte block size remains rejected truthfully.
    let zero_err = operation(&json!({
        "source": src_64.to_string_lossy(),
        "copies": [copy_64.to_string_lossy()],
        "block_size": 0,
    }))
    .unwrap_err();
    assert!(zero_err.contains("at least 1"), "{zero_err}");
}

#[test]
fn mpeg2_media_decode_verifies_real_repairs_and_rejects_corrupt_regions() {
    let scratch = Scratch::new("mpeg2-per-region");
    let intact = mpeg2_clip(640, 480, 12, 128);
    let intact_source = scratch.write("intact.mpg", &intact);

    // 1. An intact MPEG-2 source must never be overwritten by a corrupt copy.
    let mut corrupt_copy_bytes = intact.clone();
    let bad_start = 2048;
    let bad_end = (bad_start + 2048).min(corrupt_copy_bytes.len());
    corrupt_copy_bytes[bad_start..bad_end].fill(0xff);
    let corrupt_copy = scratch.write("corrupt-copy.mpg", &corrupt_copy_bytes);
    let err = run(&Options {
        source: intact_source,
        copies: vec![corrupt_copy],
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap_err();
    assert!(err.contains("can be verified and repaired"), "{err}");

    // 2. A damaged MPEG-2 source paired with a candidate that fixes the
    // damaged middle AND carries a corrupt 0xff block in an intact region must
    // repair ONLY the damaged middle and reject the corrupt block!
    let mut damaged_source_bytes = intact.clone();
    let mid_start = (intact.len() / 2 / 2048) * 2048;
    let mid_end = (mid_start + 4096).min(intact.len());
    damaged_source_bytes[mid_start..mid_end].fill(0);
    let mut mixed_candidate_bytes = intact.clone();
    mixed_candidate_bytes[bad_start..bad_end].fill(0xff);

    let source = scratch.write("damaged.mpg", &damaged_source_bytes);
    let mixed = scratch.write("mixed-copy.mpg", &mixed_candidate_bytes);
    let out = scratch.path().join("repaired.mpg");

    let answer = run(&Options {
        source: source.clone(),
        copies: vec![mixed],
        output: Some(out.clone()),
        action: Action::Repair,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["media"]["playable"], json!(true));
    let regions = answer["regions"].as_array().unwrap();
    assert!(regions
        .iter()
        .any(|r| r["state"] == json!("repaired") && r["proof"] == json!("media_decode")));
    assert!(
        regions.iter().any(|r| r["state"] == json!("unrecoverable")),
        "the corrupt candidate block must be rejected as unrecoverable: {regions:?}"
    );
    assert_eq!(
        scratch.read(&out),
        intact,
        "repair restores damaged middle while preserving intact prefix bytes"
    );
}
