//! Round-trip coverage for files the common tools really write.
//!
//! An independent encoder builds fixtures and a separate probe reads them back, so the editor is
//! measured against the bytes a media tool produces rather than against a
//! fixture this repository wrote. The tools are development oracles here: the
//! product code never starts a program of its own.

use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value as V};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join("metadata-tag-editor-roundtrip-scratch")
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

fn encode_fixture(args: &[&str]) {
    let output = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error"])
        .args(args)
        .output()
        .expect("ffmpeg must be available in the test environment");
    assert!(
        output.status.success(),
        "ffmpeg {:?} succeeds: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
}

fn probe_fixture(path: &Path) -> V {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .expect("ffprobe must be available in the test environment");
    assert!(
        output.status.success(),
        "ffprobe reads {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    // A file the tool calls malformed is a file the editor damaged, so the
    // tool must have nothing to say about it.
    assert!(
        String::from_utf8_lossy(&output.stderr).trim().is_empty(),
        "ffprobe has no complaint about {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("ffprobe answers with JSON")
}

fn probe_tag(path: &Path, tag: &str) -> Option<String> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            &format!("format_tags={tag}"),
        ])
        .arg(path)
        .output()
        .expect("ffprobe must be available in the test environment");
    assert!(
        output.status.success(),
        "ffprobe reads the {tag} tag of {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).trim().is_empty(),
        "ffprobe has no complaint about {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: V = serde_json::from_slice(&output.stdout).expect("ffprobe answers with JSON");
    parsed["format"]["tags"][tag].as_str().map(str::to_owned)
}

fn tone(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "pcm_s16le",
        path.to_str().expect("the fixture path is text"),
    ]);
    path
}

// ---------------------------------------------------------------------------
// A small EBML reader, so the positions a Matroska file holds can be checked
// against the elements those positions name.
// ---------------------------------------------------------------------------

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_TARGET_ID: u32 = 0x53AB;
const SEEK_POSITION_ID: u32 = 0x53AC;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0x00BB;
const CUE_TRACK_POSITIONS_ID: u32 = 0x00B7;
const CUE_CLUSTER_POSITION_ID: u32 = 0x00F1;
const CLUSTER_ID: u32 = 0x1F43_B675;

struct Ebml {
    id: u32,
    start: usize,
    data_start: usize,
    data_end: usize,
}

fn ebml_id_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else {
        4
    }
}

fn ebml_size_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else {
        8
    }
}

fn parse_ebml(bytes: &[u8], pos: usize, hi: usize) -> Option<Ebml> {
    if pos >= hi {
        return None;
    }
    let id_len = ebml_id_len(bytes[pos]);
    if pos + id_len + 1 > hi {
        return None;
    }
    let mut id: u32 = 0;
    for index in 0..id_len {
        id = (id << 8) | bytes[pos + index] as u32;
    }
    let size_pos = pos + id_len;
    let size_len = ebml_size_len(bytes[size_pos]);
    if size_pos + size_len > hi {
        return None;
    }
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size = (bytes[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | bytes[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start + size as usize
    };
    if data_end > hi {
        return None;
    }
    Some(Ebml {
        id,
        start: pos,
        data_start,
        data_end,
    })
}

fn walk_ebml(bytes: &[u8], lo: usize, hi: usize) -> Vec<Ebml> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        match parse_ebml(bytes, pos, hi) {
            Some(elem) => {
                pos = elem.data_end;
                out.push(elem);
            }
            None => break,
        }
    }
    out
}

fn read_uint(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0u64, |value, byte| (value << 8) | *byte as u64)
}

#[test]
fn encoded_mkv_round_trip_keeps_the_stream_playable() {
    let dir = scratch("mkv");
    let source = dir.join("clip.mkv");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "libvorbis",
        "-metadata",
        "title=Truth Title",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mkv");
    assert_eq!(inspect["tags"]["title"], "Truth Title");

    let target = dir.join("clip-tagged.mkv");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Written Title",
        "artist": "Written Artist"
    }));
    assert_eq!(written["applied"]["title"], "Written Title");

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Written Title");
    assert_eq!(reread["tags"]["artist"], "Written Artist");

    assert_eq!(
        probe_tag(&target, "title").as_deref(),
        Some("Written Title"),
        "ffprobe reads the title back"
    );

    let probed = probe_fixture(&target);
    assert_eq!(probed["format"]["format_name"], "matroska,webm");
    assert_eq!(
        probed["streams"][0]["codec_name"], "vorbis",
        "the audio stream survives the write"
    );

    let stripped = dir.join("clip-stripped.mkv");
    op_ok(json!({
        "action": "strip",
        "source": target.display().to_string(),
        "output": stripped.display().to_string()
    }));
    let after = op_ok(json!({"action": "inspect", "source": stripped.display().to_string()}));
    assert_eq!(after["tag_count"], 0, "the tags are gone after the strip");
    let probed = probe_fixture(&stripped);
    assert_eq!(probed["streams"][0]["codec_name"], "vorbis");
}

#[test]
fn a_matroska_rewrite_keeps_every_position_true() {
    let dir = scratch("mkv-positions");
    let source = dir.join("clip.mkv");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "libvorbis",
        "-metadata",
        "title=Truth Title",
        source.to_str().expect("the fixture path is text"),
    ]);

    let target = dir.join("clip-tagged.mkv");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "A Much Longer Written Title",
        "album": "An Album"
    }));

    // The positions of the file that was made must be true as well, so that
    // the check below measures the rewrite and not the writer of the
    // fixture.
    for path in [&source, &target] {
        let bytes = fs::read(path).expect("the file is readable");
        let header =
            parse_ebml(&bytes, 0, bytes.len()).expect("the file starts with the EBML header");
        assert_eq!(header.id, EBML_ID);
        let top = walk_ebml(&bytes, header.data_end, bytes.len());
        let segment = top
            .iter()
            .find(|elem| elem.id == SEGMENT_ID)
            .expect("the file carries a segment");
        let children = walk_ebml(&bytes, segment.data_start, segment.data_end);
        let place = |child: &Ebml| (child.start - segment.data_start) as u64;

        // The seek head names the elements a reader may jump to, and each
        // name must point at the element it says.
        let head = children
            .iter()
            .find(|elem| elem.id == SEEK_HEAD_ID)
            .expect("the segment carries a seek head");
        let mut seeks = 0;
        for seek in walk_ebml(&bytes, head.data_start, head.data_end)
            .iter()
            .filter(|elem| elem.id == SEEK_ID)
        {
            let fields = walk_ebml(&bytes, seek.data_start, seek.data_end);
            let named = fields
                .iter()
                .find(|field| field.id == SEEK_TARGET_ID)
                .map(|field| {
                    u32::from_be_bytes(
                        bytes[field.data_start..field.data_end]
                            .try_into()
                            .expect("the target names four bytes"),
                    )
                })
                .expect("the seek names an element");
            let position = fields
                .iter()
                .find(|field| field.id == SEEK_POSITION_ID)
                .map(|field| read_uint(&bytes[field.data_start..field.data_end]))
                .expect("the seek carries a position");
            let start = children
                .iter()
                .find(|child| child.id == named)
                .map(|child| place(child))
                .unwrap_or_else(|| {
                    panic!("the segment holds the element {named:#x} the seek names")
                });
            assert_eq!(
                position, start,
                "the seek position of {named:#x} names the element it says"
            );
            seeks += 1;
        }
        assert!(seeks > 0, "the seek head holds entries");

        // The cue index names the clusters, and each name must point at the
        // cluster it says.
        let cues = children
            .iter()
            .find(|elem| elem.id == CUES_ID)
            .expect("the segment carries a cue index");
        let cluster = children
            .iter()
            .find(|child| child.id == CLUSTER_ID)
            .map(|child| place(child))
            .expect("the segment holds a cluster");
        let mut points = 0;
        for point in walk_ebml(&bytes, cues.data_start, cues.data_end)
            .iter()
            .filter(|elem| elem.id == CUE_POINT_ID)
        {
            let fields = walk_ebml(&bytes, point.data_start, point.data_end);
            let tracks = fields
                .iter()
                .find(|field| field.id == CUE_TRACK_POSITIONS_ID)
                .expect("the cue point names its track positions");
            let inner = walk_ebml(&bytes, tracks.data_start, tracks.data_end);
            let position = inner
                .iter()
                .find(|field| field.id == CUE_CLUSTER_POSITION_ID)
                .map(|field| read_uint(&bytes[field.data_start..field.data_end]))
                .expect("the cue names a cluster");
            assert_eq!(position, cluster, "the cue names the cluster it says");
            points += 1;
        }
        assert!(points > 0, "the cue index holds points");
    }
}

#[test]
fn a_matroska_with_an_unknown_segment_size_round_trips() {
    let dir = scratch("mkv-stream");
    let source = dir.join("stream.mkv");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "libvorbis",
        "-metadata",
        "title=Stream Title",
        "-f",
        "matroska",
        "-live",
        "1",
        source.to_str().expect("the fixture path is text"),
    ]);
    // A streaming file names no length for its segment, so the editor has to
    // read a segment that never says where it ends.
    let bytes = fs::read(&source).expect("the fixture is readable");
    assert!(
        bytes
            .windows(8)
            .any(|window| window == [0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]),
        "the segment names no length"
    );

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mkv");
    assert_eq!(inspect["tags"]["title"], "Stream Title");

    let target = dir.join("stream-tagged.mkv");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Stream Retitled"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Stream Retitled");
    probe_fixture(&target);
    assert_eq!(
        probe_tag(&target, "title").as_deref(),
        Some("Stream Retitled")
    );

    let stripped = dir.join("stream-stripped.mkv");
    op_ok(json!({
        "action": "strip",
        "source": target.display().to_string(),
        "output": stripped.display().to_string()
    }));
    probe_fixture(&stripped);
}

#[test]
fn encoded_webm_round_trip_keeps_the_stream_playable() {
    let dir = scratch("webm");
    let source = dir.join("clip.webm");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "libopus",
        "-metadata",
        "title=Truth Title",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "webm");
    assert_eq!(inspect["tags"]["title"], "Truth Title");

    let target = dir.join("clip-tagged.webm");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Written Title"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Written Title");

    let probed = probe_fixture(&target);
    assert_eq!(probed["format"]["format_name"], "matroska,webm");
    assert_eq!(probed["streams"][0]["codec_name"], "opus");
}

#[test]
fn encoded_mp3_round_trip_writes_utf8_text_frames() {
    let dir = scratch("mp3");
    let source = dir.join("song.mp3");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "128k",
        "-id3v2_version",
        "4",
        "-metadata",
        "title=Truth Title",
        "-metadata",
        "artist=Truth Artist",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mp3");
    assert_eq!(inspect["tags"]["title"], "Truth Title");
    assert_eq!(inspect["tags"]["artist"], "Truth Artist");

    let target = dir.join("song-tagged.mp3");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Névé Titlé",
        "comment": "A comment with an accent: é"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Névé Titlé");
    assert_eq!(reread["tags"]["comment"], "A comment with an accent: é");
    assert_eq!(reread["tags"]["artist"], "Truth Artist");

    assert_eq!(
        probe_tag(&target, "title").as_deref(),
        Some("Névé Titlé"),
        "ffprobe reads the UTF-8 frame back"
    );
    let probed = probe_fixture(&target);
    assert_eq!(
        probed["streams"][0]["codec_name"], "mp3",
        "the audio stream survives the write"
    );
}

#[test]
fn encoded_mp4_round_trip_writes_the_track_total_and_the_season() {
    let dir = scratch("mp4");
    let source = dir.join("truth.m4a");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "aac",
        "-metadata",
        "title=Truth Title",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "m4a");
    assert_eq!(inspect["tags"]["title"], "Truth Title");

    let target = dir.join("truth-tagged.m4a");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "track": "2/5",
        "season": "3",
        "episode": "7"
    }));
    assert_eq!(written["applied"]["track"], "2/5");

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(
        reread["tags"]["track"], "2/5",
        "the track number reads back with its total"
    );
    assert_eq!(
        reread["tags"]["season"], "3",
        "the season reads back as a number"
    );
    assert_eq!(reread["tags"]["episode"], "7");
    assert_eq!(reread["tags"]["title"], "Truth Title");

    let probed = probe_fixture(&target);
    assert_eq!(probed["streams"][0]["codec_name"], "aac");
    assert_eq!(probe_tag(&target, "title").as_deref(), Some("Truth Title"));
}

#[test]
fn encoded_mov_quicktime_tags_read_and_strip() {
    let dir = scratch("mov");
    let source = dir.join("clip.mov");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "aac",
        "-metadata",
        "title=Truth Title",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mov");
    assert_eq!(
        inspect["tags"]["title"], "Truth Title",
        "the QuickTime atom carries the title"
    );

    let target = dir.join("clip-tagged.mov");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Written Title"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Written Title");
    assert_eq!(
        probe_tag(&target, "title").as_deref(),
        Some("Written Title"),
        "ffprobe reads the QuickTime atom back"
    );

    let stripped = dir.join("clip-stripped.mov");
    let removed = op_ok(json!({
        "action": "strip",
        "source": target.display().to_string(),
        "output": stripped.display().to_string()
    }));
    assert!(
        removed["removed"]
            .as_array()
            .expect("the removal list is an array")
            .iter()
            .any(|tag| tag == "title"),
        "the QuickTime title is removed"
    );
    let after = op_ok(json!({"action": "inspect", "source": stripped.display().to_string()}));
    assert_eq!(after["tag_count"], 0, "no tag is left after the strip");
    let probed = probe_fixture(&stripped);
    assert_eq!(probed["streams"][0]["codec_name"], "aac");
}

#[test]
fn encoded_wav_round_trip_keeps_the_info_subchunks() {
    let dir = scratch("wav");
    let source = dir.join("clip.wav");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "pcm_s16le",
        "-metadata",
        "title=Truth Title",
        "-metadata",
        "artist=Truth Artist",
        "-metadata",
        "comment=Truth Comment",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "wav");
    assert_eq!(inspect["tags"]["title"], "Truth Title");
    assert_eq!(inspect["tags"]["artist"], "Truth Artist");
    assert_eq!(inspect["tags"]["comment"], "Truth Comment");

    let target = dir.join("clip-tagged.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Written Title"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Written Title");
    assert_eq!(
        reread["tags"]["comment"], "Truth Comment",
        "the untouched sub-chunk survives the write"
    );
    let probed = probe_fixture(&target);
    assert_eq!(probed["streams"][0]["codec_name"], "pcm_s16le");
    assert_eq!(
        probe_tag(&target, "title").as_deref(),
        Some("Written Title")
    );
}

#[test]
fn encoded_flac_description_reads_as_the_comment() {
    let dir = scratch("flac");
    let source = dir.join("song.flac");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1",
        "-c:a",
        "flac",
        "-metadata",
        "title=Truth Title",
        "-metadata",
        "DESCRIPTION=Truth Description",
        source.to_str().expect("the fixture path is text"),
    ]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "flac");
    assert_eq!(inspect["tags"]["title"], "Truth Title");
    assert_eq!(
        inspect["tags"]["comment"], "Truth Description",
        "the Vorbis comment DESCRIPTION is the comment"
    );

    let target = dir.join("song-tagged.flac");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "comment": "Written Comment"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["comment"], "Written Comment");
    assert_eq!(reread["tags"]["title"], "Truth Title");
    let probed = probe_fixture(&target);
    assert_eq!(probed["streams"][0]["codec_name"], "flac");
}

#[test]
fn encoded_files_that_claim_to_be_audio_are_refused() {
    let dir = scratch("spoof");
    let source = dir.join("random.mp3");
    let mut bytes = vec![0u8; 4096];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = ((index * 37 + 11) % 251) as u8;
    }
    fs::write(&source, &bytes).expect("the random file is written");
    let error = op_err(json!({"action": "inspect", "source": source.display().to_string()}));
    assert!(
        error.contains("MPEG"),
        "a random file is refused as an MPEG file: {error}"
    );

    let wav = tone(&dir, "tone.wav");
    let disguised = dir.join("disguised.mp3");
    fs::copy(&wav, &disguised).expect("the file is copied");
    let error = op_err(json!({"action": "inspect", "source": disguised.display().to_string()}));
    assert!(
        error.contains("MPEG"),
        "a WAV file with an MP3 name is refused: {error}"
    );
}

#[test]
fn encoded_mp3_txxx_comment_round_trip_v24_and_v23() {
    let dir = scratch("mp3-txxx-comment");
    for (label, id3_ver, orig_comment) in [
        ("v24", "4", "Orig Comment"),
        ("v23-ascii", "3", "Orig Comment"),
        ("v23-utf16", "3", "Orig C\u{00f6}mment \u{2713}"),
    ] {
        let source = dir.join(format!("sample-{label}.mp3"));
        encode_fixture(&[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-id3v2_version",
            id3_ver,
            "-metadata",
            "title=Orig Title",
            "-metadata",
            &format!("comment={orig_comment}"),
            source.to_str().expect("the fixture path is text"),
        ]);

        // Inspect matches ffprobe on real ffmpeg TXXX comments.
        assert_eq!(probe_tag(&source, "comment").as_deref(), Some(orig_comment));
        let inspected =
            op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
        assert_eq!(
            inspected["tags"]["comment"], orig_comment,
            "{label}: inspect reads ffmpeg TXXX comment"
        );
        assert_eq!(inspected["tags"]["title"], "Orig Title");

        // Writing comment replaces the TXXX comment so inspect and ffprobe agree.
        let updated = dir.join(format!("updated-{label}.mp3"));
        let new_comment = "C\u{00f6}mment \u{2713}";
        op_ok(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": updated.display().to_string(),
            "comment": new_comment
        }));
        let reread = op_ok(json!({"action": "inspect", "source": updated.display().to_string()}));
        assert_eq!(reread["tags"]["comment"], new_comment);
        assert_eq!(
            probe_tag(&updated, "comment").as_deref(),
            Some(new_comment),
            "{label}: ffprobe sees the updated comment with no stale TXXX comment"
        );
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(&updated)
            .args(["-f", "null", "-"])
            .output()
            .expect("ffmpeg decodes the rewritten mp3");
        assert!(
            decode.status.success(),
            "{label}: decode failed: {}",
            String::from_utf8_lossy(&decode.stderr)
        );

        // Removing comment clears the TXXX comment for both inspect and ffprobe.
        let cleared = dir.join(format!("cleared-{label}.mp3"));
        op_ok(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": cleared.display().to_string(),
            "comment": V::Null
        }));
        let reread_cleared =
            op_ok(json!({"action": "inspect", "source": cleared.display().to_string()}));
        assert_eq!(reread_cleared["tags"]["comment"], V::Null);
        assert_eq!(
            probe_tag(&cleared, "comment"),
            None,
            "{label}: ffprobe sees no comment after null removal"
        );

        // Stripping removes the TXXX comment and reports it in removed.
        let stripped = dir.join(format!("stripped-{label}.mp3"));
        let strip_res = op_ok(json!({
            "action": "strip",
            "source": source.display().to_string(),
            "output": stripped.display().to_string()
        }));
        assert!(
            strip_res["removed"]
                .as_array()
                .expect("removed array")
                .iter()
                .any(|tag| tag == "comment"),
            "{label}: strip reports comment removed"
        );
        let reread_stripped =
            op_ok(json!({"action": "inspect", "source": stripped.display().to_string()}));
        assert_eq!(reread_stripped["tag_count"], 0);
        assert_eq!(probe_tag(&stripped, "comment"), None);
    }
}

#[test]
fn encoded_flac_streaminfo_only_and_nopad_strip_write_roundtrip() {
    let dir = scratch("flac-streaminfo-roundtrip");
    let source = dir.join("sample.flac");
    encode_fixture(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=0.5",
        "-c:a",
        "flac",
        "-metadata",
        "title=Orig Title",
        "-metadata",
        "artist=Orig Artist",
        source.to_str().expect("the fixture path is text"),
    ]);

    // Parse real ffmpeg FLAC metadata blocks and locate the audio frames.
    let raw = fs::read(&source).expect("ffmpeg flac is readable");
    assert_eq!(&raw[0..4], b"fLaC");
    let mut blocks: Vec<(u8, usize, usize)> = Vec::new();
    let mut pos = 4usize;
    loop {
        let first = raw[pos];
        let last = first & 0x80 != 0;
        let ty = first & 0x7F;
        let size = ((raw[pos + 1] as usize) << 16)
            | ((raw[pos + 2] as usize) << 8)
            | (raw[pos + 3] as usize);
        blocks.push((ty, pos, 4 + size));
        pos += 4 + size;
        if last {
            break;
        }
    }
    let audio_frames = &raw[pos..];
    let streaminfo = blocks
        .iter()
        .find(|(ty, _, _)| *ty == 0)
        .expect("STREAMINFO exists");
    let vorbis = blocks
        .iter()
        .find(|(ty, _, _)| *ty == 4)
        .expect("VORBIS_COMMENT exists");

    let verify_ffmpeg_decode = |path: &Path, label: &str| {
        let decode = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(path)
            .args(["-f", "null", "-"])
            .output()
            .expect("ffmpeg decodes the flac");
        assert!(
            decode.status.success(),
            "{label}: ffmpeg decode failed: {}",
            String::from_utf8_lossy(&decode.stderr)
        );
        assert!(
            String::from_utf8_lossy(&decode.stderr).trim().is_empty(),
            "{label}: ffmpeg reported warnings/errors: {}",
            String::from_utf8_lossy(&decode.stderr)
        );
    };

    // 1. STREAMINFO-only FLAC (last=1 on STREAMINFO) + real ffmpeg audio frames.
    let minimal = dir.join("minimal.flac");
    let mut min_bytes = b"fLaC".to_vec();
    let mut si_block = raw[streaminfo.1..streaminfo.1 + streaminfo.2].to_vec();
    si_block[0] = 0x80; // STREAMINFO with LAST_METADATA_BLOCK set
    min_bytes.extend_from_slice(&si_block);
    min_bytes.extend_from_slice(audio_frames);
    fs::write(&minimal, &min_bytes).expect("minimal flac written");
    verify_ffmpeg_decode(&minimal, "minimal fixture");

    let min_tagged = dir.join("minimal-tagged.flac");
    op_ok(json!({
        "action": "write",
        "source": minimal.display().to_string(),
        "output": min_tagged.display().to_string(),
        "title": "MinTitle",
        "comment": "MinComment"
    }));
    let min_inspect = op_ok(json!({"action": "inspect", "source": min_tagged.display().to_string()}));
    assert_eq!(min_inspect["tags"]["title"], "MinTitle");
    assert_eq!(min_inspect["tags"]["comment"], "MinComment");
    assert_eq!(probe_tag(&min_tagged, "TITLE").as_deref(), Some("MinTitle"));
    assert_eq!(probe_tag(&min_tagged, "COMMENT").as_deref(), Some("MinComment"));
    verify_ffmpeg_decode(&min_tagged, "minimal tagged");

    // 1b. import_sidecar into the STREAMINFO-only FLAC also produces valid RFC 9639 FLAC.
    let sidecar = dir.join("minimal.json");
    op_ok(json!({
        "action": "export_sidecar",
        "source": min_tagged.display().to_string(),
        "sidecar": sidecar.display().to_string()
    }));
    let min_imported = dir.join("minimal-imported.flac");
    op_ok(json!({
        "action": "import_sidecar",
        "source": minimal.display().to_string(),
        "sidecar": sidecar.display().to_string(),
        "output": min_imported.display().to_string()
    }));
    assert_eq!(probe_tag(&min_imported, "TITLE").as_deref(), Some("MinTitle"));
    assert_eq!(probe_tag(&min_imported, "COMMENT").as_deref(), Some("MinComment"));
    verify_ffmpeg_decode(&min_imported, "minimal imported");

    // 2. No-PADDING FLAC (STREAMINFO + VORBIS_COMMENT only) -> strip -> write round-trip.
    let nopad = dir.join("nopad.flac");
    let mut nopad_bytes = b"fLaC".to_vec();
    let mut si_not_last = raw[streaminfo.1..streaminfo.1 + streaminfo.2].to_vec();
    si_not_last[0] &= 0x7F;
    let mut vc_last = raw[vorbis.1..vorbis.1 + vorbis.2].to_vec();
    vc_last[0] |= 0x80;
    nopad_bytes.extend_from_slice(&si_not_last);
    nopad_bytes.extend_from_slice(&vc_last);
    nopad_bytes.extend_from_slice(audio_frames);
    fs::write(&nopad, &nopad_bytes).expect("nopad flac written");
    verify_ffmpeg_decode(&nopad, "nopad fixture");

    let nopad_stripped = dir.join("nopad-stripped.flac");
    op_ok(json!({
        "action": "strip",
        "source": nopad.display().to_string(),
        "output": nopad_stripped.display().to_string()
    }));
    verify_ffmpeg_decode(&nopad_stripped, "nopad stripped");

    let nopad_retagged = dir.join("nopad-retagged.flac");
    op_ok(json!({
        "action": "write",
        "source": nopad_stripped.display().to_string(),
        "output": nopad_retagged.display().to_string(),
        "title": "Back",
        "artist": "Returned"
    }));
    let retagged_inspect =
        op_ok(json!({"action": "inspect", "source": nopad_retagged.display().to_string()}));
    assert_eq!(retagged_inspect["tags"]["title"], "Back");
    assert_eq!(retagged_inspect["tags"]["artist"], "Returned");
    assert_eq!(probe_tag(&nopad_retagged, "TITLE").as_deref(), Some("Back"));
    assert_eq!(probe_tag(&nopad_retagged, "ARTIST").as_deref(), Some("Returned"));
    verify_ffmpeg_decode(&nopad_retagged, "nopad retagged");
}

fn decoded_audio(path: &Path, seek: bool) -> Vec<u8> {
    let mut process = Command::new("ffmpeg");
    process.args(["-nostdin", "-v", "error", "-xerror", "-threads", "1"]);
    if seek {
        process.args(["-ss", "0.25"]);
    }
    let output = process.arg("-i").arg(path)
        .args(["-map", "0:a:0", "-f", "s16le", "-"]).output().unwrap();
    assert!(output.status.success(), "{}: {}", path.display(), String::from_utf8_lossy(&output.stderr));
    assert!(!output.stdout.is_empty());
    output.stdout
}

#[test]
fn fragmented_audio_remains_sample_exact_after_growth_shrinkage_and_import() {
    let dir = scratch("fragment-addresses");
    for (layout, flags) in [
        ("absolute", "+frag_keyframe+empty_moov"),
        ("relative", "+frag_keyframe+empty_moov+default_base_moof+dash"),
    ] {
        let source = dir.join(format!("{layout}.mp4"));
        encode_fixture(&[
            "-nostdin", "-filter_threads", "1", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=0.5", "-threads", "1", "-metadata", "title=Old",
            "-c:a", "aac", "-movflags", flags, "-frag_duration", "100000", source.to_str().unwrap(),
        ]);
        let pcm = decoded_audio(&source, false);
        let seek_pcm = decoded_audio(&source, true);
        let sidecar = source.with_extension("json");
        op_ok(json!({"action":"export_sidecar","source":source,"sidecar":sidecar}));
        let title = "A much longer title for an indexed recording ".repeat(5);
        let copy = dir.join(format!("{layout}-copy.mp4"));
        for request in [
            json!({"action":"write","source":source,"title":title,"output":copy}),
            json!({"action":"write","source":copy,"title":"S"}),
            json!({"action":"strip","source":copy}),
            json!({"action":"import_sidecar","source":copy,"sidecar":sidecar}),
        ] {
            op_ok(request);
            assert_eq!(decoded_audio(&copy, false), pcm);
            assert_eq!(decoded_audio(&copy, true), seek_pcm);
            assert_eq!(probe_tag(&copy, "encoder"), None);
        }
        assert_eq!(probe_tag(&copy, "title").as_deref(), Some("Old"));
    }
}
