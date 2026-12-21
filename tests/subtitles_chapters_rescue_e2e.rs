//! End-to-end tests for subtitle tracks, chapter markers, chapter rescue and
//! chapter audio.
//!
//! Every test drives the shipped command the way a user does and then reads
//! the bytes that came out, so the whole loop is proved: the operation is
//! registered, the engine runs it, and the file on disk holds what the
//! receipt claims.

use disc_library::disc_optical::ifo::{
    build_vmg_ifo, build_vts_ifo, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec,
    PgcSpec, VtsSpec,
};
use disc_library::media_pipeline::ac3::{generate_ac3_stream, split_syncframes, Ac3Role};
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::RealH264Encoder;
use disc_library::media_pipeline::mp4::{read_tracks, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A scratch directory inside the work tree, unique to one test and process.
fn scratch(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("subtitles-rescue-{tag}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run the shipped command in the given data directory and read its receipt.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Run the shipped command and return the failure it reported.
fn cli_failure(dir: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "{args:?} was accepted but should have been refused"
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// A media file with one picture track and one AC-3 sound track.
fn media_file(dir: &Path) -> PathBuf {
    let path = dir.join("source.mp4");
    let mut writer = Mp4Writer::create(&path, 64, 32, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 32, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    let sound = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
    writer.set_audio_frame_samples(sound, 1536);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (y, u, v) = (vec![100; 64 * 32], vec![128; 32 * 16], vec![128; 32 * 16]);
    let packets = split_syncframes(&generate_ac3_stream(25, Ac3Role::Main)).frames;
    for (index, packet) in packets.iter().enumerate() {
        let (video, _) = encoder.encode_yuv420p(
            &topology,
            &y,
            &u,
            &v,
            index as u64 * 40_000,
            index == 0,
        );
        writer.write_video_sample(&video.avcc_sample, video.keyframe).unwrap();
        writer.write_audio_sample(sound, packet).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// A subtitle file with two cues.
fn subtitle_file(dir: &Path) -> PathBuf {
    let path = dir.join("english.srt");
    fs::write(
        &path,
        "1\n00:00:00,000 --> 00:00:00,400\nThe first line of dialogue\n\n\
         2\n00:00:00,500 --> 00:00:00,800\nThe second line of dialogue\n",
    )
    .unwrap();
    path
}

/// The bytes of the first box of the given type inside the bytes.
fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if size < 8 || at + size > data.len() {
            return None;
        }
        if &data[at + 4..at + 8] == fourcc {
            return Some(&data[at..at + size]);
        }
        at += size;
    }
    None
}

/// The boxes inside a box, which are the bytes the box holds.
fn children<'a>(box_: &'a [u8]) -> &'a [u8] {
    &box_[8..]
}

#[test]
fn the_attach_writes_a_file_that_carries_the_subtitles_and_the_chapters() {
    let dir = scratch("attach");
    let source = media_file(&dir);
    let subtitles = subtitle_file(&dir);
    let target = dir.join("with-subtitles.mp4");

    let receipt = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({
                "action": "attach",
                "source": source.to_string_lossy(),
                "output": target.to_string_lossy(),
                "subtitles": [
                    {"path": subtitles.to_string_lossy(), "language": "eng", "name": "English"}
                ],
                "chapters": [
                    {"start_ms": 0, "label": "Opening"},
                    {"start_ms": 500, "label": "Closing"}
                ],
            })
            .to_string(),
        ],
    );

    assert_eq!(receipt["video_tracks"], 1);
    assert_eq!(receipt["audio_tracks"], 1);
    assert_eq!(receipt["subtitle_tracks"], 1);
    assert_eq!(receipt["cues"], 2);
    assert_eq!(receipt["chapters"], 2);
    assert_eq!(receipt["languages"][0], "eng");
    assert_eq!(receipt["duration_ms"], 1000);
    assert!(target.is_file());

    // The file on disk holds the tracks the receipt claims.
    let tracks = read_tracks(&target).unwrap();
    assert_eq!(tracks.iter().filter(|track| track.is_video()).count(), 1);
    assert_eq!(tracks.iter().filter(|track| track.handler == *b"soun").count(), 1);
    let text: Vec<_> = tracks
        .iter()
        .filter(|track| track.handler == *b"text")
        .collect();
    assert_eq!(text.len(), 1);
    assert_eq!(text[0].language, *b"eng");
    assert_eq!(text[0].name, "English");
    assert_eq!(text[0].sizes.len(), 4);

    // The chapter index is in the file, in the box players read it from.
    let bytes = fs::read(&target).unwrap();
    let moov = find_box(&bytes, b"moov").expect("the file must hold a movie box");
    let udta = find_box(children(moov), b"udta").expect("the movie box must hold a user data box");
    let chpl =
        find_box(children(udta), b"chpl").expect("the user data box must hold the chapter index");
    let chapters = disc_library::interchange_atoms::parse_chpl(chpl).unwrap();
    assert_eq!(chapters.len(), 2);
    assert_eq!(chapters[0].start_ms, 0);
    assert_eq!(chapters[0].label, "Opening");
    assert_eq!(chapters[1].start_ms, 500);
    assert_eq!(chapters[1].label, "Closing");
}

#[test]
fn the_read_reports_the_subtitles_the_file_carries() {
    let dir = scratch("read");
    let source = media_file(&dir);
    let subtitles = subtitle_file(&dir);
    let target = dir.join("with-subtitles.mp4");
    cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({
                "action": "attach",
                "source": source.to_string_lossy(),
                "output": target.to_string_lossy(),
                "subtitles": [
                    {"path": subtitles.to_string_lossy(), "language": "eng", "name": "English"}
                ],
                "chapters": [{"start_ms": 0, "label": "Opening"}],
            })
            .to_string(),
        ],
    );

    let receipt = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({"action": "read", "source": target.to_string_lossy()}).to_string(),
        ],
    );

    let tracks = receipt["tracks"].as_array().expect("the read must list tracks");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["language"], "eng");
    assert_eq!(tracks[0]["name"], "English");
    let cues = tracks[0]["cues"].as_array().expect("the track must list cues");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0]["start_ms"], 0);
    assert_eq!(cues[0]["end_ms"], 400);
    assert_eq!(cues[0]["text"], "The first line of dialogue");
    assert_eq!(cues[1]["start_ms"], 500);
    assert_eq!(cues[1]["end_ms"], 800);
    assert_eq!(cues[1]["text"], "The second line of dialogue");
}

#[test]
fn an_attach_without_the_media_file_is_refused() {
    let dir = scratch("refused");
    let failure = cli_failure(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({"action": "attach", "output": dir.join("out.mp4").to_string_lossy()})
                .to_string(),
        ],
    );
    assert!(
        failure.contains("needs the media file"),
        "the refusal must name what is missing: {failure}"
    );
}

#[test]
fn the_chapter_rescue_reads_the_navigation_data_of_a_disc() {
    let dir = scratch("rescue");
    let vts = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 0,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Ac3,
            channels: 2,
            language: "en".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 3,
            cells: vec![
                CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 999,
                    duration_secs: 10,
                },
                CellSpec {
                    vob_id: 1,
                    cell_id: 2,
                    first_sector: 1000,
                    last_sector: 2999,
                    duration_secs: 20,
                },
                CellSpec {
                    vob_id: 1,
                    cell_id: 3,
                    first_sector: 3000,
                    last_sector: 5999,
                    duration_secs: 30,
                },
            ],
            vm_commands: Vec::new(),
        }],
    };
    let disc = dir.join("disc");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).unwrap();
    fs::write(video_ts.join("VIDEO_TS.IFO"), build_vmg_ifo(&[vts.clone()], &[])).unwrap();
    fs::write(video_ts.join("VTS_01_0.IFO"), build_vts_ifo(&vts)).unwrap();

    let receipt = cli(
        &dir,
        &[
            "--chapter-rescue",
            &json!({"source": disc.to_string_lossy(), "title": 1}).to_string(),
        ],
    );

    assert_eq!(receipt["count"], 3);
    let chapters = receipt["chapters"].as_array().expect("the rescue must list chapters");
    assert_eq!(chapters.len(), 3);
    assert_eq!(chapters[0]["start_ms"], 0);
    assert_eq!(chapters[0]["label"], "Chapter 1");
    assert_eq!(chapters[1]["start_ms"], 10_000);
    assert_eq!(chapters[1]["label"], "Chapter 2");
    assert_eq!(chapters[2]["start_ms"], 30_000);
    assert_eq!(chapters[2]["label"], "Chapter 3");
}

#[test]
fn a_rescue_of_a_title_the_disc_does_not_hold_is_refused() {
    let dir = scratch("rescue-missing");
    let failure = cli_failure(
        &dir,
        &["--chapter-rescue", &json!({"source": dir.to_string_lossy()}).to_string()],
    );
    assert!(
        failure.contains("VIDEO_TS.IFO") || failure.contains("Cannot read"),
        "the refusal must name what could not be read: {failure}"
    );
}

#[test]
fn the_chapter_audio_cuts_whole_sound_frames() {
    let dir = scratch("audio");
    let program = dir.join("title.ac3");
    let stream = generate_ac3_stream(20, Ac3Role::Main);
    fs::write(&program, &stream).unwrap();
    let target = dir.join("chapter.ac3");

    let receipt = cli(
        &dir,
        &[
            "--chapter-audio",
            &json!({
                "program": program.to_string_lossy(),
                "output": target.to_string_lossy(),
                "start_ms": 64,
                "end_ms": 160,
            })
            .to_string(),
        ],
    );

    // A frame is 32 ms, so the chapter holds the frames that carry it whole.
    assert_eq!(receipt["audio_ms"], 96);
    assert_eq!(receipt["bytes"], 2304);
    assert_eq!(receipt["start_ms"], 64);
    assert_eq!(receipt["end_ms"], 160);
    let digest = receipt["sha256"].as_str().expect("the receipt must carry a digest");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));

    // The sound that was written is the sound of the chapter, frame for frame.
    let written = fs::read(&target).unwrap();
    assert_eq!(written.len(), 2304);
    assert_eq!(&written[..], &stream[1536..3840]);
    assert_eq!(&written[..2], &[0x0B, 0x77]);
}

#[test]
fn a_chapter_that_ends_before_it_begins_is_refused() {
    let dir = scratch("audio-refused");
    let program = dir.join("title.ac3");
    fs::write(&program, generate_ac3_stream(5, Ac3Role::Main)).unwrap();
    let failure = cli_failure(
        &dir,
        &[
            "--chapter-audio",
            &json!({
                "program": program.to_string_lossy(),
                "output": dir.join("chapter.ac3").to_string_lossy(),
                "start_ms": 160,
                "end_ms": 64,
            })
            .to_string(),
        ],
    );
    assert!(
        failure.contains("ends before it begins"),
        "the refusal must name what is wrong: {failure}"
    );
}

/// The served bridge, killed when the guard goes out of scope.
struct Server(std::process::Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn the_served_bridge_runs_the_subtitle_and_chapter_operation() {
    let dir = scratch("serve");
    let source = media_file(&dir);
    let subtitles = subtitle_file(&dir);
    let target = dir.join("with-subtitles.mp4");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    let rpc = |method: &str, params: Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        reply["result"].clone()
    };

    let tools = rpc("tools/list", json!({}));
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .expect("the bridge must list its tools")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&"subtitles_chapters"),
        "the bridge must offer the subtitle and chapter operation: {names:?}"
    );

    let call = rpc(
        "tools/call",
        json!({
            "name": "subtitles_chapters",
            "arguments": {
                "input": json!({
                    "action": "attach",
                    "source": source.to_string_lossy(),
                    "output": target.to_string_lossy(),
                    "subtitles": [
                        {"path": subtitles.to_string_lossy(), "language": "eng", "name": "English"}
                    ],
                    "chapters": [{"start_ms": 0, "label": "Opening"}],
                })
                .to_string(),
            },
        }),
    );
    assert_eq!(call["isError"], false, "the call failed: {call}");
    let receipt = &call["structuredContent"];
    assert_eq!(receipt["subtitle_tracks"], 1);
    assert_eq!(receipt["chapters"], 1);
    assert!(target.is_file());
    let tracks = read_tracks(&target).unwrap();
    assert_eq!(
        tracks.iter().filter(|track| track.handler == *b"text").count(),
        1
    );
}
