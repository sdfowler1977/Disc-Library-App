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
    let path = std::env::temp_dir()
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
    tag.extend_from_slice(&[
        (size >> 21) as u8,
        (size >> 14) as u8,
        (size >> 7) as u8,
        size as u8,
    ]);
    tag.extend_from_slice(&[0, 0]);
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

#[cfg(unix)]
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
    out.extend_from_slice(&[0xff, 0xf8, 0x69, 0x08, 0x00, 0x00, 0x00, 0x00]);
    fs::write(&source, &out).expect("the source is written");

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "flac");
    assert_eq!(
        inspect["tags"]["comment"], "The Description",
        "the Vorbis comment DESCRIPTION is the comment"
    );
    assert_eq!(inspect["tags"]["title"], "Old Song");
}

#[test]
fn auto_export_nfo_refuses_existing_and_symlink_nfos_and_writes_atomically() {
    let dir = scratch("auto-nfo");
    let source = dir.join("song.wav");
    fs::write(&source, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");

    // 1. Existing NFO is refused and its content stays untouched.
    let existing_out = dir.join("autonfo-out.wav");
    let existing_nfo = dir.join("autonfo-out.nfo");
    fs::write(&existing_nfo, b"OLD-NFO").expect("the existing NFO is written");
    let error = op_err(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": existing_out.display().to_string(),
        "title": "New Song",
        "auto_export_nfo": true
    }));
    assert!(
        error.contains("already exists") && error.contains("overwrite"),
        "an existing auto-exported NFO is refused: {error}"
    );
    assert_eq!(
        fs::read(&existing_nfo).expect("the existing NFO survives"),
        b"OLD-NFO"
    );
    assert!(
        !existing_out.exists(),
        "refusing an existing NFO leaves no media output behind"
    );

    // 2. Dangling symlink NFO is refused without creating its target (even with overwrite).
    #[cfg(unix)]
    {
        let dangling_out = dir.join("dangnfo.wav");
        let dangling_missing = dir.join("nfo_missing.nfo");
        let dangling_nfo = dir.join("dangnfo.nfo");
        std::os::unix::fs::symlink(&dangling_missing, &dangling_nfo)
            .expect("the dangling link is made");
        for overwrite in [false, true] {
            let error = op_err(json!({
                "action": "write",
                "source": source.display().to_string(),
                "output": dangling_out.display().to_string(),
                "title": "New Song",
                "auto_export_nfo": true,
                "overwrite": overwrite
            }));
            assert!(
                error.contains("symbolic link") && error.contains("no target"),
                "a dangling auto-exported NFO symlink is refused (overwrite={overwrite}): {error}"
            );
            assert!(
                !dangling_missing.exists(),
                "the dangling NFO target is never created"
            );
            assert!(dangling_nfo
                .symlink_metadata()
                .expect("the dangling link survives")
                .file_type()
                .is_symlink());
            assert!(
                !dangling_out.exists(),
                "refusing a dangling NFO leaves no media output behind"
            );
        }

        // 3. Live symlink NFO is refused without changing its target.
        let live_out = dir.join("livenfo.wav");
        let live_real = dir.join("nfo_real.nfo");
        let live_nfo = dir.join("livenfo.nfo");
        fs::write(&live_real, b"REAL-NFO").expect("the real NFO is written");
        std::os::unix::fs::symlink(&live_real, &live_nfo).expect("the live link is made");
        let error = op_err(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": live_out.display().to_string(),
            "title": "New Song",
            "auto_export_nfo": true
        }));
        assert!(
            error.contains("already exists") && error.contains("overwrite"),
            "a live auto-exported NFO symlink is refused: {error}"
        );
        assert_eq!(
            fs::read(&live_real).expect("the real NFO target is untouched"),
            b"REAL-NFO"
        );
        assert!(live_nfo
            .symlink_metadata()
            .expect("the live link survives")
            .file_type()
            .is_symlink());
        assert!(
            !live_out.exists(),
            "refusing a live symlink NFO leaves no media output behind"
        );

        // Even when overwrite is explicitly requested on a live symlink, the atomic
        // rename replaces the link entry and never follows the symlink to rewrite its target.
        op_ok(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": live_out.display().to_string(),
            "title": "Replaced Link",
            "auto_export_nfo": true,
            "overwrite": true
        }));
        assert_eq!(
            fs::read(&live_real).expect("the symlink target is still untouched"),
            b"REAL-NFO"
        );
        assert!(
            !live_nfo
                .symlink_metadata()
                .expect("the NFO path is readable")
                .file_type()
                .is_symlink(),
            "atomic rename replaced the symlink entry with a regular NFO file"
        );
        assert!(fs::read_to_string(&live_nfo)
            .expect("the new NFO is readable")
            .contains("<title>Replaced Link</title>"));
    }

    // 4. Writing a fresh NFO writes atomically and leaves no temp file behind.
    let fresh_dir = scratch("auto-nfo-fresh");
    let fresh_src = fresh_dir.join("song.wav");
    fs::write(&fresh_src, wave_fixture(&[(b"INAM", "Old Song")])).expect("the source is written");
    let fresh_out = fresh_dir.join("fresh.wav");
    let fresh_nfo = fresh_dir.join("fresh.nfo");
    let written = op_ok(json!({
        "action": "write",
        "source": fresh_src.display().to_string(),
        "output": fresh_out.display().to_string(),
        "title": "Fresh Title",
        "auto_export_nfo": true
    }));
    assert_eq!(written["nfo"], fresh_nfo.display().to_string());
    assert!(fs::read_to_string(&fresh_nfo)
        .expect("the fresh NFO is readable")
        .contains("<title>Fresh Title</title>"));
    assert_eq!(
        names_in(&fresh_dir),
        vec![
            "fresh.nfo".to_owned(),
            "fresh.wav".to_owned(),
            "song.wav".to_owned(),
        ],
        "atomic NFO export leaves no temporary file behind"
    );
}

fn mp3_with_frames(version: u8, frames: &[(&[u8; 4], &[u8])], audio: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    for (id, payload) in frames {
        body.extend_from_slice(*id);
        let len = payload.len() as u32;
        if version == 4 {
            body.extend_from_slice(&[
                ((len >> 21) & 0x7F) as u8,
                ((len >> 14) & 0x7F) as u8,
                ((len >> 7) & 0x7F) as u8,
                (len & 0x7F) as u8,
            ]);
        } else {
            body.extend_from_slice(&len.to_be_bytes());
        }
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(payload);
    }
    let total = body.len() as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"ID3");
    out.push(version);
    out.push(0);
    out.push(0);
    out.extend_from_slice(&[
        ((total >> 21) & 0x7F) as u8,
        ((total >> 14) & 0x7F) as u8,
        ((total >> 7) & 0x7F) as u8,
        (total & 0x7F) as u8,
    ]);
    out.extend_from_slice(&body);
    out.extend_from_slice(audio);
    out
}

fn utf16_le_with_bom(text: &str) -> Vec<u8> {
    let mut out = vec![0xFF, 0xFE];
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

#[test]
fn mp3_txxx_comment_reads_replaces_and_removes_across_v23_and_v24() {
    let dir = scratch("mp3-txxx");
    let audio = mpeg_audio(3);

    // ID3v2.4 UTF-8 TXXX comment alongside an unrelated custom TXXX frame.
    let v24_path = dir.join("sample24.mp3");
    fs::write(
        &v24_path,
        mp3_with_frames(
            4,
            &[
                (b"TIT2", b"\x03Orig Title\x00"),
                (b"TXXX", b"\x03comment\x00Orig Comment\x00"),
                (b"TXXX", b"\x03custom_key\x00Keep Me\x00"),
            ],
            &audio,
        ),
    )
    .expect("the v2.4 sample is written");
    let inspect24 = op_ok(json!({"action": "inspect", "source": v24_path.display().to_string()}));
    assert_eq!(inspect24["tags"]["title"], "Orig Title");
    assert_eq!(inspect24["tags"]["comment"], "Orig Comment");

    // Writing a new comment replaces the TXXX comment with UTF-8 COMM and keeps custom TXXX.
    let v24_written = dir.join("sample24-out.mp3");
    op_ok(json!({
        "action": "write",
        "source": v24_path.display().to_string(),
        "output": v24_written.display().to_string(),
        "comment": "C\u{00f6}mment \u{2713}"
    }));
    let reread24 = op_ok(json!({"action": "inspect", "source": v24_written.display().to_string()}));
    assert_eq!(reread24["tags"]["comment"], "C\u{00f6}mment \u{2713}");
    let out_bytes = fs::read(&v24_written).expect("the written mp3 is readable");
    assert!(
        !out_bytes
            .windows(b"Orig Comment".len())
            .any(|w| w == b"Orig Comment"),
        "the stale TXXX comment payload is gone"
    );
    assert!(
        out_bytes.windows(b"Keep Me".len()).any(|w| w == b"Keep Me"),
        "unrelated TXXX frames survive"
    );

    // Setting comment to null removes the TXXX comment cleanly.
    let v24_cleared = dir.join("sample24-cleared.mp3");
    op_ok(json!({
        "action": "write",
        "source": v24_path.display().to_string(),
        "output": v24_cleared.display().to_string(),
        "comment": V::Null
    }));
    let reread_cleared =
        op_ok(json!({"action": "inspect", "source": v24_cleared.display().to_string()}));
    assert_eq!(reread_cleared["tags"]["comment"], V::Null);
    assert_eq!(reread_cleared["tags"]["title"], "Orig Title");

    // Stripping removes the TXXX comment and reports it in removed.
    let v24_stripped = dir.join("sample24-stripped.mp3");
    let stripped = op_ok(json!({
        "action": "strip",
        "source": v24_path.display().to_string(),
        "output": v24_stripped.display().to_string()
    }));
    assert!(
        stripped["removed"]
            .as_array()
            .expect("removed list")
            .iter()
            .any(|tag| tag == "comment"),
        "strip reports the TXXX comment as removed"
    );
    let after_strip =
        op_ok(json!({"action": "inspect", "source": v24_stripped.display().to_string()}));
    assert_eq!(after_strip["tag_count"], 0);

    // ID3v2.3 Latin-1 TXXX comment.
    let v23_latin1 = dir.join("sample23-latin1.mp3");
    fs::write(
        &v23_latin1,
        mp3_with_frames(
            3,
            &[
                (b"TIT2", b"\x00Orig Title\x00"),
                (b"TXXX", b"\x00comment\x00Orig Comment\x00"),
            ],
            &audio,
        ),
    )
    .expect("the v2.3 latin-1 sample is written");
    let inspect23_l1 =
        op_ok(json!({"action": "inspect", "source": v23_latin1.display().to_string()}));
    assert_eq!(inspect23_l1["tags"]["title"], "Orig Title");
    assert_eq!(inspect23_l1["tags"]["comment"], "Orig Comment");

    // ID3v2.3 UTF-16LE with BOM TXXX comment (with > 128 total tag bytes so synchsafe header size is exercised too).
    let mut utf16_txxx = vec![1u8];
    utf16_txxx.extend_from_slice(&utf16_le_with_bom("comment"));
    utf16_txxx.extend_from_slice(&[0x00, 0x00]);
    utf16_txxx.extend_from_slice(&utf16_le_with_bom("C\u{00f6}mment \u{2713}"));
    utf16_txxx.extend_from_slice(&[0x00, 0x00]);
    let v23_utf16 = dir.join("sample23-utf16.mp3");
    fs::write(
        &v23_utf16,
        mp3_with_frames(
            3,
            &[
                (
                    b"TIT2",
                    b"\x00A Long ID3v2.3 Title Pushing Total Header Size Past 128 Bytes\x00",
                ),
                (b"TPE1", b"\x00An Artist Name Also Adding Header Bytes\x00"),
                (b"TXXX", &utf16_txxx),
            ],
            &audio,
        ),
    )
    .expect("the v2.3 utf-16 sample is written");
    let inspect23_u16 =
        op_ok(json!({"action": "inspect", "source": v23_utf16.display().to_string()}));
    assert_eq!(inspect23_u16["tags"]["comment"], "C\u{00f6}mment \u{2713}");
    let v23_out = dir.join("sample23-out.mp3");
    op_ok(json!({
        "action": "write",
        "source": v23_utf16.display().to_string(),
        "output": v23_out.display().to_string(),
        "comment": "Replaced v23"
    }));
    let reread23 = op_ok(json!({"action": "inspect", "source": v23_out.display().to_string()}));
    assert_eq!(reread23["tags"]["comment"], "Replaced v23");
}

#[test]
fn source_and_batch_are_exclusive_and_failed_staging_publishes_nothing() {
    let dir = scratch("staging");
    let source = dir.join("first.wav");
    let second = dir.join("second.wav");
    let original = wave_fixture(&[(b"INAM", "Original")]);
    fs::write(&source, &original).unwrap();
    fs::write(&second, &original).unwrap();
    let both = op_err(json!({"action":"write","source":source,"sources":[second],"title":"Wrong"}));
    assert!(both.contains("either source or sources"));
    assert_eq!(fs::read(&second).unwrap(), original);
    let missing = op_err(json!({
        "action":"write","sources":[source,dir.join("missing.wav")],"title":"Uncommitted"
    }));
    assert!(
        missing.contains("Source 2") && missing.contains("No outputs committed"),
        "{missing}"
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    fs::create_dir(source.with_extension("nfo")).unwrap();
    op_err(
        json!({"action":"write","source":source,"title":"Uncommitted",
        "auto_export_nfo":true,"overwrite":true}),
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(names_in(&dir), ["first.nfo", "first.wav", "second.wav"]);
}

#[test]
fn cancellation_and_explicit_keep_are_local_to_one_request() {
    use disc_library::metadata_tag_editor::{operation_cancellable, operation_with_defaults};
    use std::sync::{atomic::AtomicBool, Arc};
    let dir = scratch("cancel");
    let source = dir.join("source.wav");
    let original = wave_fixture(&[(b"INAM", "Original"), (b"IART", "Artist")]);
    fs::write(&source, &original).unwrap();
    let input = json!({"action":"write","source":source,"title":"Should not persist"});
    let error = operation_cancellable(&input, Arc::new(AtomicBool::new(true))).unwrap_err();
    assert!(error.contains("cancelled"));
    assert_eq!(fs::read(&source).unwrap(), original);
    let mut explicit = json!({"action":"write","source":source,
        "tags":{"title":{"mode":"keep"},"artist":null}});
    let request = explicit.as_object().unwrap().clone();
    let defaults = json!({"title":"Saved title","artist":"Saved artist"});
    explicit
        .as_object_mut()
        .unwrap()
        .extend(defaults.as_object().unwrap().clone());
    operation_with_defaults(&explicit, &request, defaults.as_object().unwrap()).unwrap();
    let tags = op_ok(json!({"source":source}));
    assert_eq!(tags["tags"]["title"], "Original");
    assert!(tags["tags"].get("artist").is_none());
}

#[test]
fn competing_publishers_cannot_replace_the_winning_media_or_sidecar() {
    let dir = scratch("competition");
    let sources = [dir.join("a.wav"), dir.join("b.wav")];
    for (idx, path) in sources.iter().enumerate() {
        fs::write(path, wave_fixture(&[(b"INAM", &format!("Title {idx}"))])).unwrap();
    }
    for action in ["write", "export_sidecar"] {
        let start = std::sync::Barrier::new(2);
        let output = dir.join("exclusive.wav");
        let sidecar = dir.join("exclusive.json");
        let outcomes = std::thread::scope(|scope| {
            let handles = sources.each_ref().map(|source| {
                let request = if action == "write" {
                    json!({"source":source,"action":action,"output":output})
                } else {
                    json!({"source":source,"action":action,"sidecar":sidecar})
                };
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    operation(&request)
                })
            });
            handles.map(|handle| handle.join().unwrap())
        });
        assert_eq!(
            outcomes.iter().filter(|r| r.is_ok()).count(),
            1,
            "{outcomes:?}"
        );
        let winner = outcomes.iter().position(Result::is_ok).unwrap();
        let tags: V = if action == "write" {
            op_ok(json!({"source":output}))
        } else {
            serde_json::from_slice(&fs::read(sidecar).unwrap()).unwrap()
        };
        assert_eq!(tags["tags"]["title"], format!("Title {winner}"));
    }
}

#[test]
fn preview_verifies_per_item_changes_without_publishing_media_or_sidecars() {
    let dir = scratch("preview");
    let first = dir.join("first.wav");
    let second = dir.join("second.wav");
    fs::write(&first, wave_fixture(&[(b"INAM", "Original")])).unwrap();
    fs::write(&second, wave_fixture(&[(b"INAM", "Other")])).unwrap();
    let result = op_ok(
        json!({"action":"write","preview":true,"sources":[first,second],
        "title":"Proposed","auto_export_nfo":true}),
    );
    assert_eq!(result["preview"], true);
    for (index, old) in ["Original", "Other"].iter().enumerate() {
        let entry = &result["results"][index];
        assert_eq!(entry["before"]["title"], *old);
        assert_eq!(entry["after"]["title"], "Proposed");
        assert_eq!(entry["preview"], true);
        assert!(entry.get("applied").is_none());
        assert_eq!(
            op_ok(json!({"source":entry["source"]}))["tags"]["title"],
            *old
        );
    }
    let export = dir.join("projected.wav");
    let strip = op_ok(json!({"action":"strip","source":first,"output":export,"preview":true}));
    assert!(strip["after"].as_object().unwrap().is_empty());
    assert_eq!(names_in(&dir), ["first.wav", "second.wav"]);
}
