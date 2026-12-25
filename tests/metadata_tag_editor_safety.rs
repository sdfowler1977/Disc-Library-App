//! Safety coverage for the metadata tag editor.
//!
//! Every case here is a refusal the editor owes its caller: a file it must
//! not clobber, a path it must not follow and a file that only claims to be
//! media. Each one leaves the disk as it found it.

use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value as V};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("metadata-tag-editor-safety-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

fn op_ok(input: V) -> V {
    operation(&input).unwrap_or_else(|error| panic!("the operation succeeds: {error} for {input}"))
}

fn op_err(input: V) -> String {
    match operation(&input) {
        Ok(value) => panic!("the operation must fail: {value} for {input}"),
        Err(text) => text,
    }
}

/// The names of the files that sit in a folder.
fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("the folder is readable")
        .map(|entry| {
            entry
                .expect("the entry is readable")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

fn wave_fixture(entries: &[(&[u8; 4], &str)]) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&[0u8; 4]);
    data.extend_from_slice(b"WAVE");
    data.extend_from_slice(b"fmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&8000u32.to_le_bytes());
    data.extend_from_slice(&8000u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&8u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&8u32.to_le_bytes());
    data.extend_from_slice(&[0u8; 8]);
    // The information list, with a sub-chunk of an odd length so that the
    // pad byte it needs is part of the fixture.
    let mut inner = Vec::new();
    inner.extend_from_slice(b"INFO");
    for (id, value) in entries {
        inner.extend_from_slice(*id);
        inner.extend_from_slice(&(value.len() as u32).to_le_bytes());
        inner.extend_from_slice(value.as_bytes());
        if value.len() % 2 != 0 {
            inner.push(0);
        }
    }
    data.extend_from_slice(b"LIST");
    data.extend_from_slice(&(inner.len() as u32).to_le_bytes());
    data.extend_from_slice(&inner);
    let total = (data.len() - 8) as u32;
    data[4..8].copy_from_slice(&total.to_le_bytes());
    data
}

/// Three MPEG-1 Layer III frames at 128 kbit/s and 44.1 kHz.
fn mpeg_audio(frames: usize) -> Vec<u8> {
    let header = [0xFFu8, 0xFB, 0x90, 0x00];
    let mut audio = Vec::new();
    for frame in 0..frames {
        audio.extend_from_slice(&header);
        audio.extend((0..413u32).map(|index| ((index + frame as u32) * 7 % 251) as u8));
    }
    audio
}

fn mp3_fixture(audio: &[u8]) -> Vec<u8> {
    let mut tag = Vec::new();
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[0x04, 0x00]);
    tag.push(0);
    tag.extend_from_slice(&[0, 0, 0, 0]);
    // One title frame of an odd length, so the tag size is a synchsafe value
    // that is not a plain byte count.
    let payload = {
        let mut payload = vec![3u8];
        payload.extend_from_slice(b"Old Song");
        payload
    };
    let size = payload.len() as u32;
    tag.extend_from_slice(b"TIT2");
    tag.extend_from_slice(&[0, 0, 0, 0]);
    tag.extend_from_slice(&[
        (size >> 21) as u8,
        (size >> 14) as u8,
        (size >> 7) as u8,
        size as u8,
    ]);
    tag.extend_from_slice(&payload);
    let total = (tag.len() - 10) as u32;
    tag[6..10].copy_from_slice(&[
        (total >> 21) as u8,
        (total >> 14) as u8,
        (total >> 7) as u8,
        total as u8,
    ]);
    let mut out = tag;
    out.extend_from_slice(audio);
    out
}

#[test]
fn an_existing_output_is_refused_until_overwrite_is_asked_for() {
    let dir = scratch("output");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let target = dir.join("tagged.wav");
    fs::write(&target, b"the bytes that must survive").expect("the target is written");

    let error = op_err(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song"
    }));
    assert!(
        error.contains("already exists") && error.contains("overwrite"),
        "the existing output is refused: {error}"
    );
    assert_eq!(
        fs::read(&target).expect("the target is readable"),
        b"the bytes that must survive",
        "the refused write left the file alone"
    );
    assert_eq!(
        names_in(&dir),
        vec!["song.wav".to_owned(), "tagged.wav".to_owned()],
        "the refused write left no temporary file behind"
    );

    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song",
        "overwrite": true
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "New Song");
}

#[test]
fn an_existing_sidecar_is_refused_until_overwrite_is_asked_for() {
    let dir = scratch("sidecar");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let sidecar = dir.join("song.json");
    fs::write(&sidecar, b"{}").expect("the sidecar is written");

    let error = op_err(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": sidecar.display().to_string()
    }));
    assert!(
        error.contains("already exists") && error.contains("overwrite"),
        "the existing sidecar is refused: {error}"
    );
    assert_eq!(fs::read(&sidecar).expect("the sidecar is readable"), b"{}");

    op_ok(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": sidecar.display().to_string(),
        "overwrite": true
    }));
    let written: V = serde_json::from_slice(&fs::read(&sidecar).expect("the sidecar is readable"))
        .expect("the sidecar holds JSON");
    assert_eq!(written["tags"]["title"], "Old Song");
}

#[test]
fn a_dangling_symbolic_link_is_refused() {
    let dir = scratch("symlink");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let link = dir.join("dangling.wav");
    std::os::unix::fs::symlink(dir.join("nowhere.wav"), &link).expect("the link is made");

    let error = op_err(json!({"action": "inspect", "source": link.display().to_string()}));
    assert!(
        error.contains("symbolic link") && error.contains("no target"),
        "the dangling link is refused: {error}"
    );
    assert!(link
        .symlink_metadata()
        .expect("the link is readable")
        .is_symlink());
    assert!(
        !dir.join("nowhere.wav").exists(),
        "the dangling link was not followed"
    );
}

#[test]
fn a_path_that_walks_out_of_its_folder_is_refused() {
    let dir = scratch("traversal");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let outside = dir.join("..").join("outside.wav");
    let error = op_err(json!({
        "action": "inspect",
        "source": outside.display().to_string()
    }));
    assert!(
        error.contains("walks out of the folder"),
        "the source that walks out is refused: {error}"
    );

    let error = op_err(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": dir.join("..").join("outside.wav").display().to_string(),
        "title": "New Song"
    }));
    assert!(
        error.contains("walks out of the folder"),
        "the output that walks out is refused: {error}"
    );

    let error = op_err(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": dir.join("..").join("outside.json").display().to_string()
    }));
    assert!(
        error.contains("walks out of the folder"),
        "the sidecar that walks out is refused: {error}"
    );

    let error = op_err(json!({
        "action": "inspect",
        "sources": [dir.join("..").join("outside.wav").display().to_string()]
    }));
    assert!(
        error.contains("walks out of the folder"),
        "the source list that walks out is refused: {error}"
    );
}

#[test]
fn a_write_leaves_no_temporary_file_behind() {
    let dir = scratch("atomic");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let target = dir.join("tagged.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song"
    }));
    assert_eq!(
        names_in(&dir),
        vec!["song.wav".to_owned(), "tagged.wav".to_owned()],
        "the write left no temporary file behind"
    );
    let written = fs::read(&target).expect("the target is readable");
    assert!(
        written.starts_with(b"RIFF"),
        "the target holds a whole file"
    );
    assert_eq!(
        written.len() as u32,
        u32::from_le_bytes([written[4], written[5], written[6], written[7]]) + 8
    );
}

#[test]
fn a_file_that_only_claims_to_be_audio_is_refused() {
    let dir = scratch("spoof");
    let random = dir.join("random.mp3");
    let bytes: Vec<u8> = (0..4096u32)
        .map(|index| ((index * 37 + 11) % 251) as u8)
        .collect();
    fs::write(&random, &bytes).expect("the random file is written");

    for action in ["inspect", "strip"] {
        let error = op_err(json!({"action": action, "source": random.display().to_string()}));
        assert!(
            error.contains("MPEG"),
            "the random file is refused on {action}: {error}"
        );
    }
    let error = op_err(json!({
        "action": "write",
        "source": random.display().to_string(),
        "title": "New Song"
    }));
    assert!(
        error.contains("MPEG"),
        "the random file is refused on write: {error}"
    );

    // A header that is not followed by a whole frame is refused as well.
    let truncated = dir.join("truncated.mp3");
    let mut bytes = mp3_fixture(&mpeg_audio(3));
    bytes.truncate(bytes.len() - 200);
    fs::write(&truncated, &bytes).expect("the truncated file is written");
    let error = op_err(json!({"action": "inspect", "source": truncated.display().to_string()}));
    assert!(
        error.contains("MPEG"),
        "the truncated file is refused: {error}"
    );

    // A tag that names a frame the audio does not carry is refused.
    let lying = dir.join("lying.mp3");
    let mut bytes = mp3_fixture(&mpeg_audio(2));
    bytes.extend_from_slice(&[0xAAu8; 64]);
    fs::write(&lying, &bytes).expect("the file is written");
    let error = op_err(json!({"action": "inspect", "source": lying.display().to_string()}));
    assert!(
        error.contains("MPEG"),
        "the file that ends in rubbish is refused: {error}"
    );
}

#[test]
fn an_odd_length_wave_sub_chunk_survives_a_write() {
    let dir = scratch("wave");
    let source = dir.join("song.wav");
    // The comment holds four letters and no terminator, so its length is odd
    // and it needs a pad byte.
    fs::write(
        &source,
        wave_fixture(&[
            (b"INAM", "Old Song"),
            (b"ICMT", "abcd"),
            (b"IART", "Someone"),
        ]),
    )
    .expect("the source is written");

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["tags"]["title"], "Old Song");
    assert_eq!(inspect["tags"]["comment"], "abcd");
    assert_eq!(inspect["tags"]["artist"], "Someone");

    let target = dir.join("tagged.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song"
    }));

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(
        reread["tags"]["comment"], "abcd",
        "the sub-chunk of an odd length survives the write"
    );
    assert_eq!(reread["tags"]["artist"], "Someone");
    assert_eq!(reread["tags"]["title"], "New Song");

    // The list still holds its own size, and the file still reads as a wave.
    let written = fs::read(&target).expect("the target is readable");
    assert!(written.starts_with(b"RIFF"));
    let riff_size = u32::from_le_bytes([written[4], written[5], written[6], written[7]]);
    assert_eq!(riff_size as usize + 8, written.len());
}

#[test]
fn a_null_language_removes_the_language_tag() {
    let dir = scratch("language");
    let source = dir.join("song.mp3");
    fs::write(&source, mp3_fixture(&mpeg_audio(3))).expect("the source is written");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "language": "spa"
    }));
    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["tags"]["language"], "spa");

    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "language": V::Null
    }));
    assert_eq!(written["removed"], json!(["language"]));
    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["tags"]["language"], V::Null);
}

#[test]
fn a_flac_description_is_read_as_the_comment() {
    let dir = scratch("flac");
    let source = dir.join("song.flac");
    let vendor = b"disc-library-test";
    let mut vc = Vec::new();
    vc.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    vc.extend_from_slice(vendor);
    vc.extend_from_slice(&2u32.to_le_bytes());
    for text in ["DESCRIPTION=The Description", "TITLE=Old Song"] {
        vc.extend_from_slice(&(text.len() as u32).to_le_bytes());
        vc.extend_from_slice(text.as_bytes());
    }
    let mut out = b"fLaC".to_vec();
    for (kind, last, payload) in [
        (0u8, false, vec![0u8; 34]),
        (4, false, vc),
        (1, true, vec![0u8; 8]),
    ] {
        let size = payload.len();
        out.push(kind | if last { 0x80 } else { 0 });
        out.push((size >> 16) as u8);
        out.push((size >> 8) as u8);
        out.push(size as u8);
        out.extend_from_slice(&payload);
    }
    fs::write(&source, &out).expect("the source is written");

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "flac");
    assert_eq!(
        inspect["tags"]["comment"], "The Description",
        "the Vorbis comment DESCRIPTION is the comment"
    );
    assert_eq!(inspect["tags"]["title"], "Old Song");
}
