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

    // The file on disk holds genuine MP4 `ftyp isom` bytes and the tracks the receipt claims.
    let bytes = fs::read(&target).unwrap();
    assert_eq!(&bytes[4..12], b"ftypisom", "MP4 output must carry ftyp isom magic");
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
fn the_attach_writes_genuine_m4v_mov_and_mkv_containers_matching_extension() {
    let dir = scratch("attach-containers");
    let source = media_file(&dir);
    let subtitles = subtitle_file(&dir);

    // 1. M4V (`ftyp M4V `)
    let m4v_target = dir.join("out.m4v");
    let m4v_receipt = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({
                "action": "attach",
                "source": source.to_string_lossy(),
                "output": m4v_target.to_string_lossy(),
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
    assert_eq!(m4v_receipt["subtitle_tracks"], 1);
    let m4v_bytes = fs::read(&m4v_target).unwrap();
    assert_eq!(&m4v_bytes[4..12], b"ftypM4V ", "M4V must carry ftyp M4V  magic");
    disc_library::media_pipeline::metadata::verify_clean_metadata(&m4v_bytes).unwrap();
    let m4v_read = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({"action": "read", "source": m4v_target.to_string_lossy()}).to_string(),
        ],
    );
    assert_eq!(m4v_read["tracks"][0]["cues"][0]["text"], "The first line of dialogue");
    assert_eq!(m4v_read["tracks"][0]["cues"][1]["text"], "The second line of dialogue");

    // 2. QuickTime MOV (`ftyp qt  ` + `mhlr` + `alis`)
    let mov_target = dir.join("out.mov");
    let mov_receipt = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({
                "action": "attach",
                "source": source.to_string_lossy(),
                "output": mov_target.to_string_lossy(),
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
    assert_eq!(mov_receipt["subtitle_tracks"], 1);
    let mov_bytes = fs::read(&mov_target).unwrap();
    assert_eq!(&mov_bytes[4..12], b"ftypqt  ", "MOV must carry QuickTime ftyp qt   magic");
    assert!(mov_bytes.windows(4).any(|w| w == b"mhlr"), "MOV must contain QuickTime mhlr handler");
    assert!(mov_bytes.windows(4).any(|w| w == b"alis"), "MOV must contain QuickTime alis dref");
    disc_library::media_pipeline::metadata::verify_clean_metadata(&mov_bytes).unwrap();
    let mov_tracks = read_tracks(&mov_target).unwrap();
    let mov_text: Vec<_> = mov_tracks.iter().filter(|t| t.handler == *b"text").collect();
    assert_eq!(mov_text.len(), 1);
    assert_eq!(mov_text[0].name, "English");
    let mov_read = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({"action": "read", "source": mov_target.to_string_lossy()}).to_string(),
        ],
    );
    assert_eq!(mov_read["tracks"][0]["language"], "eng");
    assert_eq!(mov_read["tracks"][0]["name"], "English");
    assert_eq!(mov_read["tracks"][0]["cues"][0]["text"], "The first line of dialogue");
    assert_eq!(mov_read["tracks"][0]["cues"][1]["text"], "The second line of dialogue");

    // 3. Matroska MKV (EBML `1A 45 DF A3`, `matroska` DocType, `S_TEXT/UTF8`, native Chapters)
    let mkv_target = dir.join("out.mkv");
    let mkv_receipt = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({
                "action": "attach",
                "source": source.to_string_lossy(),
                "output": mkv_target.to_string_lossy(),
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
    assert_eq!(mkv_receipt["video_tracks"], 1);
    assert_eq!(mkv_receipt["audio_tracks"], 1);
    assert_eq!(mkv_receipt["subtitle_tracks"], 1);
    assert_eq!(mkv_receipt["chapters"], 2);
    let mkv_bytes = fs::read(&mkv_target).unwrap();
    assert_eq!(
        &mkv_bytes[0..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "MKV must start with EBML magic"
    );
    assert!(mkv_bytes.windows(8).any(|w| w == b"matroska"), "MKV must carry matroska DocType");
    assert!(mkv_bytes.windows(15).any(|w| w == b"V_MPEG4/ISO/AVC"));
    assert!(mkv_bytes.windows(5).any(|w| w == b"A_AC3"));
    assert!(mkv_bytes.windows(11).any(|w| w == b"S_TEXT/UTF8"));
    assert!(mkv_bytes.windows(4).any(|w| w == [0x10, 0x43, 0xA7, 0x70]), "MKV must contain Chapters element");
    assert!(mkv_bytes.windows(7).any(|w| w == b"Opening"));
    assert!(mkv_bytes.windows(7).any(|w| w == b"Closing"));
    disc_library::media_pipeline::metadata::verify_clean_metadata(&mkv_bytes).unwrap();
    let probed = disc_library::media_pipeline::containers::probe_matroska(&mkv_target).unwrap();
    assert_eq!(probed.size, (64, 32));
    assert_eq!(probed.video, disc_library::media_pipeline::source::VIDEO_H264);
    assert_eq!(probed.audio, disc_library::media_pipeline::source::AUDIO_AC3);
    let mkv_read = cli(
        &dir,
        &[
            "--subtitles-chapters",
            &json!({"action": "read", "source": mkv_target.to_string_lossy()}).to_string(),
        ],
    );
    let mkv_tracks = mkv_read["tracks"].as_array().unwrap();
    assert_eq!(mkv_tracks.len(), 1);
    assert_eq!(mkv_tracks[0]["language"], "eng");
    assert_eq!(mkv_tracks[0]["name"], "English");
    let mkv_cues = mkv_tracks[0]["cues"].as_array().unwrap();
    assert_eq!(mkv_cues.len(), 2);
    assert_eq!(mkv_cues[0]["start_ms"], 0);
    assert_eq!(mkv_cues[0]["end_ms"], 400);
    assert_eq!(mkv_cues[0]["text"], "The first line of dialogue");
    assert_eq!(mkv_cues[1]["start_ms"], 500);
    assert_eq!(mkv_cues[1]["end_ms"], 800);
    assert_eq!(mkv_cues[1]["text"], "The second line of dialogue");
}

#[test]
fn the_attach_refuses_unsupported_output_extensions_without_writing_any_file() {
    let dir = scratch("attach-unsupported");
    let source = media_file(&dir);
    let subtitles = subtitle_file(&dir);
    let out_dir = dir.join("out");
    fs::create_dir_all(&out_dir).unwrap();

    for name in ["out.webm", "out.avi", "out.flv", "out.ts", "out.txt", "no_extension"] {
        let target = out_dir.join(name);
        let failure = cli_failure(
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
        assert!(
            failure.to_ascii_lowercase().contains("unsupported")
                || failure.to_ascii_lowercase().contains("extension"),
            "refusal for {name} must explain unsupported extension: {failure}"
        );
        assert!(!target.exists(), "refused output {name} must not exist on disk");
    }
    assert!(
        fs::read_dir(&out_dir).unwrap().next().is_none(),
        "no output or scratch files may be created when attach refuses an extension"
    );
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
fn the_chapter_audio_encodes_genuine_wav_flac_and_m4a_and_refuses_unsupported_formats() {
    let dir = scratch("audio-formats");
    let program = dir.join("title.ac3");
    let stream = generate_ac3_stream(20, Ac3Role::Main);
    fs::write(&program, &stream).unwrap();

    // 1. WAV (RIFF/WAVE 16-bit PCM decoded from the 3 chapter AC-3 frames)
    let wav_target = dir.join("chapter.wav");
    let wav_receipt = cli(
        &dir,
        &[
            "--chapter-audio",
            &json!({
                "program": program.to_string_lossy(),
                "output": wav_target.to_string_lossy(),
                "start_ms": 64,
                "end_ms": 160,
            })
            .to_string(),
        ],
    );
    assert_eq!(wav_receipt["audio_ms"], 96);
    let wav_bytes = fs::read(&wav_target).unwrap();
    assert_eq!(wav_receipt["bytes"], wav_bytes.len() as u64);
    assert_eq!(&wav_bytes[0..4], b"RIFF", "WAV must start with RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE", "WAV must carry WAVE form type");
    assert_eq!(&wav_bytes[12..16], b"fmt ", "WAV must carry fmt chunk");
    assert_eq!(u16::from_le_bytes([wav_bytes[20], wav_bytes[21]]), 1, "WAV must be PCM format 1");
    assert_eq!(u16::from_le_bytes([wav_bytes[22], wav_bytes[23]]), 2, "WAV must have 2 channels");
    assert_eq!(u32::from_le_bytes(wav_bytes[24..28].try_into().unwrap()), 48_000);
    assert_eq!(u16::from_le_bytes([wav_bytes[34], wav_bytes[35]]), 16, "WAV must be 16-bit");
    assert_eq!(&wav_bytes[36..40], b"data");
    let data_len = u32::from_le_bytes(wav_bytes[40..44].try_into().unwrap()) as usize;
    // 3 AC-3 frames * 1536 samples/frame * 2 channels * 2 bytes/sample = 18432 bytes.
    assert_eq!(data_len, 3 * 1536 * 2 * 2);
    assert_eq!(wav_bytes.len(), 44 + data_len);
    assert!(
        wav_bytes[44..].iter().any(|&b| b != 0),
        "decoded WAV PCM must carry real non-silent audio samples"
    );

    // 2. FLAC (RFC 9639 `fLaC` + STREAMINFO + `0xFF 0xF8` frames)
    let flac_target = dir.join("chapter.flac");
    let flac_receipt = cli(
        &dir,
        &[
            "--chapter-audio",
            &json!({
                "program": program.to_string_lossy(),
                "output": flac_target.to_string_lossy(),
                "start_ms": 64,
                "end_ms": 160,
            })
            .to_string(),
        ],
    );
    assert_eq!(flac_receipt["audio_ms"], 96);
    let flac_bytes = fs::read(&flac_target).unwrap();
    assert_eq!(flac_receipt["bytes"], flac_bytes.len() as u64);
    assert_eq!(&flac_bytes[0..4], b"fLaC", "FLAC must start with fLaC magic");
    assert_eq!(&flac_bytes[4..8], &[0x80, 0x00, 0x00, 34], "STREAMINFO must be 34 bytes");
    let si = &flac_bytes[8..42];
    let min_blk = u16::from_be_bytes([si[0], si[1]]);
    let max_blk = u16::from_be_bytes([si[2], si[3]]);
    assert_eq!(min_blk, 1536);
    assert_eq!(max_blk, 1536);
    let packed = u32::from_be_bytes([si[10], si[11], si[12], si[13]]);
    let sr = packed >> 12;
    let ch = ((packed >> 9) & 0x07) + 1;
    let bps = ((packed >> 4) & 0x1F) + 1;
    let total_samples = ((u64::from(packed & 0x0F)) << 32)
        | u64::from(u32::from_be_bytes([si[14], si[15], si[16], si[17]]));
    assert_eq!(sr, 48_000);
    assert_eq!(ch, 2);
    assert_eq!(bps, 16);
    assert_eq!(total_samples, 3 * 1536);
    // First FLAC audio frame sync code.
    assert_eq!(&flac_bytes[42..44], &[0xFF, 0xF8], "FLAC frame must start with 0xFFF8 sync");

    // 3. M4A (`ftyp M4A ` ISO BMFF with real AAC-LC audio track)
    let m4a_target = dir.join("chapter.m4a");
    let m4a_receipt = cli(
        &dir,
        &[
            "--chapter-audio",
            &json!({
                "program": program.to_string_lossy(),
                "output": m4a_target.to_string_lossy(),
                "start_ms": 64,
                "end_ms": 160,
            })
            .to_string(),
        ],
    );
    assert_eq!(m4a_receipt["audio_ms"], 96);
    let m4a_bytes = fs::read(&m4a_target).unwrap();
    assert_eq!(m4a_receipt["bytes"], m4a_bytes.len() as u64);
    assert_eq!(&m4a_bytes[4..12], b"ftypM4A ", "M4A must carry ftyp M4A  magic");
    disc_library::media_pipeline::metadata::verify_clean_metadata(&m4a_bytes).unwrap();
    let m4a_tracks = read_tracks(&m4a_target).unwrap();
    assert_eq!(m4a_tracks.len(), 1);
    assert_eq!(m4a_tracks[0].handler, *b"soun");
    assert_eq!(m4a_tracks[0].codec, "mp4a");
    assert_eq!(m4a_tracks[0].sample_rate, 48_000);
    assert_eq!(m4a_tracks[0].channels, 2);
    assert!(!m4a_tracks[0].sizes.is_empty());

    // 4. Unsupported extensions must be refused cleanly with zero files written.
    let refused_dir = dir.join("refused");
    fs::create_dir_all(&refused_dir).unwrap();
    for name in ["chapter.mp3", "chapter.ogg", "chapter.opus", "chapter.txt", "no_extension"] {
        let target = refused_dir.join(name);
        let failure = cli_failure(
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
        assert!(
            failure.to_ascii_lowercase().contains("unsupported")
                || failure.to_ascii_lowercase().contains("extension"),
            "refusal for {name} must explain unsupported extension: {failure}"
        );
        assert!(!target.exists(), "refused chapter audio {name} must not exist on disk");
    }
    assert!(
        fs::read_dir(&refused_dir).unwrap().next().is_none(),
        "no files may be created when chapter_audio refuses an extension"
    );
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

    // Unsupported output extension on RPC must fail with isError: true and write NO file.
    let bad_sub_target = dir.join("spoofed.webm");
    let bad_sub_call = rpc(
        "tools/call",
        json!({
            "name": "subtitles_chapters",
            "arguments": {
                "input": json!({
                    "action": "attach",
                    "source": source.to_string_lossy(),
                    "output": bad_sub_target.to_string_lossy(),
                    "subtitles": [
                        {"path": subtitles.to_string_lossy(), "language": "eng", "name": "English"}
                    ],
                    "chapters": [{"start_ms": 0, "label": "Opening"}],
                })
                .to_string(),
            },
        }),
    );
    assert_eq!(bad_sub_call["isError"], true, "unsupported container on RPC must error: {bad_sub_call}");
    assert!(!bad_sub_target.exists(), "refused RPC attach must write no file");

    let program = dir.join("rpc-title.ac3");
    fs::write(&program, generate_ac3_stream(20, Ac3Role::Main)).unwrap();
    let bad_audio_target = dir.join("spoofed.mp3");
    let bad_audio_call = rpc(
        "tools/call",
        json!({
            "name": "chapter_audio",
            "arguments": {
                "input": json!({
                    "program": program.to_string_lossy(),
                    "output": bad_audio_target.to_string_lossy(),
                    "start_ms": 64,
                    "end_ms": 160,
                })
                .to_string(),
            },
        }),
    );
    assert_eq!(bad_audio_call["isError"], true, "unsupported chapter_audio format on RPC must error: {bad_audio_call}");
    assert!(!bad_audio_target.exists(), "refused RPC chapter_audio must write no file");
}
