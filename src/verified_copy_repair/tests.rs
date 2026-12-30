//! The verified copy repair engine, exercised on synthetic sectors and on a
//! real MPEG-2 clip written by the product's own encoder.

use super::*;
use crate::media_pipeline::mpeg2::{decode_mpeg2, generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder under the system temporary directory, removed when it drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "disc-library-verified-copy-repair-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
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
        let _ = fs::remove_dir_all(&self.0);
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
        "source": "/tmp/x", "copies": ["/tmp/a"], "block_size": 64
    }))
    .is_err());
    assert!(Options::parse(&json!({
        "source": "/tmp/x", "copies": ["/tmp/a"], "min_match_percent": 0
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
    let explicit = Options {
        workers: 1000,
        ..Options::default()
    };
    assert_eq!(explicit.resolve_workers(), cores);
    let yolo = Options {
        workers: 1000,
        resource_mode: ResourceMode::Yolo,
        ..Options::default()
    };
    assert_eq!(yolo.resolve_workers(), 1000);
    let standard = Options::default();
    let workers = standard.resolve_workers();
    assert!(workers >= 2 && workers <= cores);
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
    let copy = scratch.write("copy.mpg", &intact);

    let options = options_for(&source, &[&copy]);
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
    assert_eq!(repaired[0]["proof"], json!("single"));
    assert_eq!(repaired[0]["from"], json!(copy.to_string_lossy()));

    // The preview writes nothing.
    assert!(!scratch.0.join("source-repaired.mpg").exists());

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let answer = run(&repair).unwrap();
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["preserved_original"], json!(true));
    assert_eq!(answer["media"]["written"], json!(true));

    // The original is preserved and the repaired copy restores every region.
    assert_eq!(scratch.read(&source), damaged);
    assert_eq!(scratch.read(&scratch.0.join("source-repaired.mpg")), intact);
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
    assert!(!scratch.0.join("source-repaired.mpg").exists());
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
    // The copy carries the same content but stops after sector 7.
    let copy = scratch.write("copy.mpg", &intact[..8 * 2048]);

    let options = options_for(&source, &[&copy]);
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
        .contains("no verified copy covers")));

    let mut repair = options.clone();
    repair.action = Action::Repair;
    let answer = run(&repair).unwrap();
    let repaired = scratch.read(&scratch.0.join("source-repaired.mpg"));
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
fn a_sidecar_copy_is_verified_by_its_checksum() {
    let scratch = Scratch::new("sidecar");
    let intact = pattern(4 * 2048, 23);
    let mut damaged = intact.clone();
    damaged[1 * 2048..2 * 2048]
        .iter_mut()
        .for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("copy.mpg", &intact);
    fs::write(
        scratch.path().join("copy.mpg.sha256"),
        format!("{}  copy.mpg\n", hex_digest(&sha256(&intact))),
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
    assert_eq!(repaired[0]["proof"], json!("sidecar"));

    fs::write(scratch.path().join("copy.mpg.sha256"), [0xff, 0xfe]).unwrap();
    let invalid_sidecar = run(&options).unwrap();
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
        "an invalid optional sidecar does not block current copy verification"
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
            let count = output
                .len()
                .min(remaining.min(output.len() as u64) as usize);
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
fn an_existing_different_output_requires_an_explicit_choice() {
    let scratch = Scratch::new("overwrite");
    let intact = pattern(4 * 2048, 29);
    let mut damaged = intact.clone();
    damaged[0..2048].iter_mut().for_each(|byte| *byte = 0);
    let source = scratch.write("source.mpg", &damaged);
    let copy = scratch.write("copy.mpg", &intact);
    let output = scratch.write("taken.mpg", &pattern(4 * 2048, 31));

    let options = Options {
        source: source.clone(),
        copies: vec![copy.clone()],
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
    let copy = scratch.write("copy.mpg", &intact);

    let in_place = Options {
        source: source.clone(),
        copies: vec![copy.clone()],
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
    let donor = scratch.path().join("donor");
    fs::create_dir_all(donor.join("AUDIO_TS")).unwrap();
    scratch.write("donor/VTS_01_1.VOB", &first);
    scratch.write("donor/VTS_01_2.VOB", &second);
    scratch.write("donor/AUDIO_TS/AUDIO_01.dat", &audio);

    let options = Options {
        source: source.clone(),
        copies: vec![donor.clone()],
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

    let output = scratch.0.join("VIDEO_TS-repaired");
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
    let copy = scratch.write("one.mpg", &first);

    let options = Options {
        source: source.clone(),
        copies: vec![copy.clone()],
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
    let folder = scratch.path().join("copies");
    fs::create_dir_all(&folder).unwrap();
    scratch.write("copies/source.mpg", &intact);

    let options = options_for(&source, &[&folder]);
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
    let verdicts = vec![
        Verdict {
            state: BlockState::Intact,
            from: None,
            proof: None,
            reason: String::new(),
        },
        Verdict {
            state: BlockState::Repaired,
            from: Some(PathBuf::from("/tmp/copy.mpg")),
            proof: Some(Proof::Single),
            reason: String::new(),
        },
        Verdict {
            state: BlockState::Repaired,
            from: Some(PathBuf::from("/tmp/copy.mpg")),
            proof: Some(Proof::Single),
            reason: String::new(),
        },
        Verdict {
            state: BlockState::Unrecoverable,
            from: None,
            proof: None,
            reason: String::new(),
        },
    ];
    let regions = merged_regions(8 * 2048, &verdicts, 2048);
    assert_eq!(regions.len(), 3);
    assert_eq!(regions[0]["state"], json!("intact"));
    assert_eq!(regions[1]["state"], json!("repaired"));
    assert_eq!(regions[1]["start"], json!(2048));
    assert_eq!(regions[1]["length"], json!(4096));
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

    let repaired = scratch.read(&scratch.0.join("source-repaired.mpg"));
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
    let copy = scratch.write("copy.mpg", &intact);

    let preview = operation(&request_for(&source, &[&copy], "preview")).unwrap();
    assert_eq!(preview["operation"], json!(OPERATION));
    assert_eq!(preview["action"], json!("preview"));
    assert_eq!(preview["blocks"]["repaired"], json!(1));

    let repair = operation(&request_for(&source, &[&copy], "repair")).unwrap();
    assert_eq!(repair["operation"], json!(OPERATION));
    assert_eq!(repair["action"], json!("repair"));
    assert_eq!(repair["written"], json!(true));
    assert_eq!(scratch.read(&scratch.0.join("source-repaired.mpg")), intact);

    // The GUI list-row shape is accepted too.
    let rows = json!({
        "source": source.to_string_lossy(),
        "copies": [{"copies": copy.to_string_lossy()}],
        "action": "preview",
    });
    let answer = operation(&rows).unwrap();
    assert_eq!(answer["blocks"]["repaired"], json!(1));

    // A bad request is refused before any I/O.
    assert!(operation(&json!({"copies": [copy.to_string_lossy()]})).is_err());
    assert!(operation(&json!({"source": source.to_string_lossy()})).is_err());
}
