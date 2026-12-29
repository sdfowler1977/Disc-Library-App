//! adaptive_stream_export: the adaptive streaming package export, end to end.
//!
//! This file encodes a real H.264 + AAC movie with the product's own
//! encoder, exports it into HLS and MPEG-DASH packages through the operation
//! itself, the command line and the served MCP surface, and reads the written
//! playlists, manifests and segments back off disk. Every claim is measured
//! from the files the export leaves behind; no media asset is read from the
//! repository and no media engine is delegated to an outside program.

#![allow(dead_code)]

use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

// ---------------------------------------------------------------------------
// The product modules, compiled into this harness by path.
// ---------------------------------------------------------------------------

mod media_pipeline {
    pub use disc_library::media_pipeline::*;
}
use disc_library::memory_budget;
use disc_library::overrides;

#[path = "../src/adaptive_stream_export.rs"]
mod adaptive_stream_export;
#[path = "../src/crash_safe_mp4.rs"]
mod crash_safe_mp4;
#[path = "../src/subtitles_chapters.rs"]
mod subtitles_chapters;

use adaptive_stream_export::operation;

// ---------------------------------------------------------------------------
// The fixture: one 128x96, 25 fps, 30 picture movie with a tone track.
// ---------------------------------------------------------------------------

const WIDTH: usize = 128;
const HEIGHT: usize = 96;
const FPS: u32 = 25;
const FRAMES: usize = 30;
/// 30 pictures at 25 fps with 400 ms segments: three full segments of ten
/// pictures each, the grid every assertion below is computed against.
const SEGMENT_MS: u64 = 400;

/// Encodes the fixture movie: every picture is a keyframe so no prediction
/// carries between pictures, and a 440 Hz stereo tone rides the audio track.
fn write_fixture(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 2_000);
    config.rate_control = RateControlMode::Cqp { qp: 4 };
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("the fixture is created");
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48_000, 2, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for index in 0..FRAMES {
        // Every picture differs from its neighbour so the encode is real.
        let level = (16 + (index as u32 * 8) % 224) as u8;
        let luma = vec![level; WIDTH * HEIGHT];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "picture {index} is coded");
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("the video sample is written");
        }
    }
    // 30 frames at 25 fps is 1.2 s of sound: 57 whole AAC frames.
    let total_audio_frames = ((FRAMES * 48_000) / FPS as usize).div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(total_audio_frames * 2);
    for n in 0..total_audio_frames {
        let s =
            ((2.0 * std::f32::consts::PI * 440.0 * (n as f32) / 48_000.0).sin() * 8192.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for encoded in aac.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample(audio_id, &encoded.data)
            .expect("the audio sample is written");
    }
    writer.finish().expect("the fixture is finished");
}

/// Writes the subtitle document the subtitle tests feed to the export: one
/// cue in the first segment and one in the last, both on the package grid.
fn write_subtitles(path: &Path) {
    fs::write(
        path,
        "1\n00:00:00,100 --> 00:00:00,350\nHello from the fixture\n\n2\n00:00:00,900 --> 00:00:01,150\nSecond cue at the tail\n",
    )
    .expect("the subtitle document is written");
}

// ---------------------------------------------------------------------------
// Scratch, command line and served RPC helpers.
// ---------------------------------------------------------------------------

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("adaptive-stream-export-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env_remove("DISC_LIBRARY_ADAPTIVE_STREAM_EXPORT");
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file the served product reads; line index 9 is the MCP door
/// and must be true before --serve will listen.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The content of one JSON member of a `tools/call` answer.
fn call_answer(answer: &Value) -> Value {
    let content = answer["content"]
        .as_array()
        .unwrap_or_else(|| panic!("the call answers with content: {answer}"));
    let text = content
        .iter()
        .find_map(|item| item["text"].as_str())
        .unwrap_or_else(|| panic!("the call answers with a text member: {answer}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("the call answer parses: {e}: {text}"))
}

fn array_of(value: &Value, key: &str) -> Vec<Value> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("the receipt carries {key}: {value}"))
        .clone()
}

/// The text of every file in a written package, keyed by relative path.
fn package_files(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    walk(root, "", &mut files);
    files.sort();
    files
}

fn walk(dir: &Path, prefix: &str, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).expect("the folder lists") {
        let entry = entry.expect("the entry reads");
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            walk(&path, &format!("{prefix}{name}/"), out);
        } else {
            out.push(format!("{prefix}{name}"));
        }
    }
}

// ---------------------------------------------------------------------------
// The export itself: a complete fragmented MP4 package.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_a_complete_fragmented_mp4_package() {
    let scratch = Scratch::new("fmp4-package");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package");

    let receipt = operation(&json!({
        "action": "export",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "formats": ["hls", "dash"],
        "segment_ms": SEGMENT_MS,
    }))
    .expect("the package exports");

    assert_eq!(receipt["operation"], json!("adaptive_stream_export"));
    assert_eq!(receipt["action"], json!("export"));
    assert_eq!(receipt["status"], json!("exported"));
    assert_eq!(receipt["segment_ms"], json!(SEGMENT_MS));
    assert_eq!(receipt["segment_format"], json!("fmp4"));
    assert_eq!(receipt["formats"], json!(["dash", "hls"]));
    assert_eq!(receipt["verified"], json!(true));
    assert_eq!(receipt["segments"], json!(3));
    // The video runs 1.2 s; the sound is padded to the same grid.
    let duration = receipt["duration_us"].as_u64().expect("the duration");
    assert!(
        (1_200_000..=1_300_000).contains(&duration),
        "the package duration {duration} spans the fixture"
    );

    // The automatic ladder over a 96-pixel source holds one rendition.
    let renditions = array_of(&receipt, "video_renditions");
    assert_eq!(renditions.len(), 1);
    assert_eq!(renditions[0]["id"], json!("h264_96p"));
    assert_eq!(renditions[0]["width"], json!(128));
    assert_eq!(renditions[0]["height"], json!(96));
    assert_eq!(renditions[0]["fps"], json!(25));
    assert_eq!(renditions[0]["fps_denominator"], json!(1));
    assert_eq!(renditions[0]["segments"], json!(3));
    assert!(renditions[0]["bitrate_kbps"].as_u64().unwrap_or(0) > 0);

    let tracks = array_of(&receipt, "audio_tracks");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["language"], json!("eng"));
    assert_eq!(tracks[0]["sample_rate"], json!(48_000));
    assert_eq!(tracks[0]["channels"], json!(2));
    assert_eq!(tracks[0]["segments"], json!(3));
    assert!(array_of(&receipt, "subtitle_tracks").is_empty());

    assert_eq!(
        receipt["files_written"],
        json!(array_of(&receipt, "files").len()),
        "the receipt counts the files it wrote"
    );
    assert!(receipt["bytes_written"].as_u64().unwrap_or(0) > 0);

    // Every file the receipt names exists, and the package holds exactly the
    // files a player needs.
    for path in array_of(&receipt, "files") {
        assert!(
            output.join(path.as_str().expect("a path")).is_file(),
            "the receipt names a file that exists: {path}"
        );
    }
    let written = package_files(&output);
    for expected in [
        "master.m3u8",
        "manifest.mpd",
        "video/h264_96p.m3u8",
        "video/h264_96p/init.mp4",
        "video/h264_96p/seg_00001.mp4",
        "video/h264_96p/seg_00002.mp4",
        "video/h264_96p/seg_00003.mp4",
        "audio/eng.m3u8",
        "audio/eng/init.mp4",
        "audio/eng/seg_00001.mp4",
        "audio/eng/seg_00002.mp4",
        "audio/eng/seg_00003.mp4",
    ] {
        assert!(
            written.iter().any(|file| file == expected),
            "the package holds {expected}: {written:?}"
        );
    }
    assert_eq!(
        written.len(),
        12,
        "the package holds nothing else: {written:?}"
    );

    // The master playlist names the rendition, its resolution and the audio
    // group.
    let master = fs::read_to_string(output.join("master.m3u8")).expect("the master reads");
    assert!(master.starts_with("#EXTM3U\n"));
    assert!(master.contains("#EXT-X-VERSION:7\n"));
    assert!(master.contains("RESOLUTION=128x96"));
    assert!(master.contains("CODECS=\"avc1."));
    assert!(master.contains("AUDIO=\"audio\""));
    assert!(master.contains("#EXT-X-MEDIA:TYPE=AUDIO"));
    assert!(master.contains("LANGUAGE=\"eng\""));
    assert!(master.contains("video/h264_96p.m3u8"));
    assert!(master.contains("audio/eng.m3u8"));

    // The media playlist carries the init map and every segment on one grid.
    let playlist =
        fs::read_to_string(output.join("video/h264_96p.m3u8")).expect("the playlist reads");
    assert!(playlist.starts_with("#EXTM3U\n"));
    assert!(playlist.contains("#EXT-X-TARGETDURATION:1\n"));
    assert!(playlist.contains("#EXT-X-MEDIA-SEQUENCE:1\n"));
    assert!(playlist.contains("#EXT-X-PLAYLIST-TYPE:VOD\n"));
    assert!(playlist.contains("#EXT-X-MAP:URI=\"h264_96p/init.mp4\"\n"));
    assert_eq!(playlist.matches("#EXTINF:").count(), 3);
    assert!(playlist.contains("#EXTINF:0.400,\nh264_96p/seg_00001.mp4\n"));
    assert!(playlist.contains("#EXT-X-ENDLIST\n"));

    // The DASH manifest describes the same package on the same grid.
    let manifest = fs::read_to_string(output.join("manifest.mpd")).expect("the manifest reads");
    assert!(manifest.contains("<MPD"));
    assert!(manifest.contains("</MPD>"));
    assert!(manifest.contains("contentType=\"video\""));
    assert!(manifest.contains("contentType=\"audio\""));
    assert!(manifest.contains("h264_96p"));
    assert!(manifest.contains("$Number%05d$"));

    // The init segment starts with a file type box and the segments with
    // movie fragments, so a player can start from either.
    let init = fs::read(output.join("video/h264_96p/init.mp4")).expect("the init reads");
    assert_eq!(&init[4..8], b"ftyp");
    let segment = fs::read(output.join("video/h264_96p/seg_00001.mp4")).expect("the segment reads");
    assert_eq!(&segment[4..8], b"moof");
    let audio_segment =
        fs::read(output.join("audio/eng/seg_00001.mp4")).expect("the audio segment reads");
    assert_eq!(&audio_segment[4..8], b"moof");

    // The written package passes its own check.
    let check = operation(&json!({
        "action": "validate",
        "output": output.display().to_string(),
    }))
    .expect("the package validates");
    assert_eq!(check["status"], json!("valid"), "the receipt: {check}");
    assert_eq!(check["problems"], json!([]));
}

// ---------------------------------------------------------------------------
// The export in MPEG-TS: self-contained segments, no init file.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_self_contained_mpeg_ts_segments() {
    let scratch = Scratch::new("ts-segments");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package-ts");

    let receipt = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "segment_format": "ts",
        "segment_ms": SEGMENT_MS,
    }))
    .expect("the package exports");

    assert_eq!(receipt["segment_format"], json!("ts"));
    assert_eq!(receipt["segments"], json!(3));

    // A TS package carries no init file and its playlists carry no init map:
    // every segment holds its own program tables.
    assert!(!output.join("video/h264_96p/init.ts").exists());
    assert!(!output.join("audio/eng/init.ts").exists());
    let playlist =
        fs::read_to_string(output.join("video/h264_96p.m3u8")).expect("the playlist reads");
    assert!(!playlist.contains("EXT-X-MAP"));
    assert!(playlist.contains("seg_00001.ts"));
    let audio_playlist =
        fs::read_to_string(output.join("audio/eng.m3u8")).expect("the audio playlist reads");
    assert!(!audio_playlist.contains("EXT-X-MAP"));
    assert!(audio_playlist.contains("seg_00001.ts"));

    for segment in 1..=3 {
        let path = output.join(format!("video/h264_96p/seg_{segment:05}.ts"));
        let data = fs::read(&path).expect("the segment reads");
        assert!(!data.is_empty());
        assert_eq!(data.len() % 188, 0, "the segment holds whole packets");
        // The first packet carries the PAT on PID 0.
        assert_eq!(data[0], 0x47);
        assert_eq!(data[1] & 0x1F, 0);
        assert_eq!(data[2], 0);
        assert_eq!(data[5], 0x00, "the PAT table id");
        // A PMT follows on PID 0x1000 and names the H.264 stream.
        let pmt_at = (0..data.len() / 188)
            .find(|index| {
                let pkt = &data[index * 188..index * 188 + 188];
                pkt[0] == 0x47 && (pkt[1] & 0x1F) == 0x10 && pkt[2] == 0x00
            })
            .unwrap_or_else(|| panic!("segment {segment} carries a PMT packet"));
        let pkt = &data[pmt_at * 188..pmt_at * 188 + 188];
        assert_eq!(pkt[5], 0x02, "the PMT table id");
        assert!(
            pkt.windows(3).any(|window| window == [0x1B, 0xE1, 0x00]),
            "the PMT names the H.264 stream on PID 0x100"
        );
        // The picture payload carries an access unit delimiter and the
        // parameter sets travel with the keyframes.
        assert!(data
            .windows(6)
            .any(|window| window == [0, 0, 0, 1, 0x09, 0xF0]));
    }

    // The audio segment names the AAC stream in its own PMT and wraps every
    // frame in an ADTS header.
    let audio = fs::read(output.join("audio/eng/seg_00001.ts")).expect("the audio reads");
    assert_eq!(audio.len() % 188, 0);
    let pmt_at = (0..audio.len() / 188)
        .find(|index| {
            let pkt = &audio[index * 188..index * 188 + 188];
            pkt[0] == 0x47 && (pkt[1] & 0x1F) == 0x10 && pkt[2] == 0x00
        })
        .expect("the audio segment carries a PMT packet");
    let pkt = &audio[pmt_at * 188..pmt_at * 188 + 188];
    assert!(
        pkt.windows(3).any(|window| window == [0x0F, 0xE1, 0x01]),
        "the PMT names the AAC stream on PID 0x101"
    );
    assert!(
        audio.windows(2).any(|window| window == [0xFF, 0xF1]),
        "the ADTS header is present"
    );
}

// ---------------------------------------------------------------------------
// The request fields: renditions, audio re-encoding and subtitles.
// ---------------------------------------------------------------------------

#[test]
fn the_export_honours_renditions_audio_and_subtitle_requests() {
    let scratch = Scratch::new("requests");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let subtitles = scratch.path().join("captions.srt");
    write_subtitles(&subtitles);
    let output = scratch.path().join("package-full");

    let receipt = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "segment_ms": SEGMENT_MS,
        "renditions": "96,48",
        "audio_sample_rate": "44100",
        "audio_channels": 1,
        "audio_bitrate_kbps": 96,
        "subtitles": [subtitles.display().to_string()],
        "subtitle_languages": ["spa"],
    }))
    .expect("the package exports");

    // Two renditions: the source size and a halved picture.
    let renditions = array_of(&receipt, "video_renditions");
    assert_eq!(renditions.len(), 2);
    assert_eq!(renditions[0]["id"], json!("h264_96p"));
    assert_eq!(renditions[0]["width"], json!(128));
    assert_eq!(renditions[0]["height"], json!(96));
    assert_eq!(renditions[1]["id"], json!("h264_48p"));
    assert_eq!(renditions[1]["width"], json!(64));
    assert_eq!(renditions[1]["height"], json!(48));
    for rendition in &renditions {
        assert_eq!(rendition["segments"], json!(3));
    }
    assert!(output.join("video/h264_48p/seg_00003.mp4").is_file());

    // The sound leaves the source layout: one channel at 44.1 kHz, 96 kbps.
    let tracks = array_of(&receipt, "audio_tracks");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["language"], json!("eng"));
    assert_eq!(tracks[0]["sample_rate"], json!(44_100));
    assert_eq!(tracks[0]["channels"], json!(1));
    assert_eq!(tracks[0]["bitrate_kbps"], json!(96));
    assert_eq!(tracks[0]["segments"], json!(3));

    // The subtitle track travels as WebVTT, one file per segment, with the
    // cue timestamps relative to each segment's start.
    let subtitles_receipt = array_of(&receipt, "subtitle_tracks");
    assert_eq!(subtitles_receipt.len(), 1);
    assert_eq!(subtitles_receipt[0]["id"], json!("subtitles_spa"));
    assert_eq!(subtitles_receipt[0]["language"], json!("spa"));
    assert_eq!(subtitles_receipt[0]["cues"], json!(2));
    assert_eq!(subtitles_receipt[0]["segments"], json!(3));

    let first = fs::read_to_string(output.join("subtitles/spa/seg_00001.vtt"))
        .expect("the first subtitle segment reads");
    assert!(first.starts_with("WEBVTT\n"));
    assert!(first.contains("00:00:00.100 --> 00:00:00.350\nHello from the fixture\n"));
    let middle = fs::read_to_string(output.join("subtitles/spa/seg_00002.vtt"))
        .expect("the middle subtitle segment reads");
    assert_eq!(middle, "WEBVTT\n\n", "the middle segment carries no cue");
    let last = fs::read_to_string(output.join("subtitles/spa/seg_00003.vtt"))
        .expect("the last subtitle segment reads");
    assert!(last.contains("00:00:00.100 --> 00:00:00.350\nSecond cue at the tail\n"));

    // The master playlist offers the subtitle group alongside the sound.
    let master = fs::read_to_string(output.join("master.m3u8")).expect("the master reads");
    assert!(master.contains("SUBTITLES=\"subs\""));
    assert!(master.contains("#EXT-X-MEDIA:TYPE=SUBTITLES"));
    assert!(master.contains("LANGUAGE=\"spa\""));
    assert!(master.contains("subtitles/spa.m3u8"));
    assert!(master.contains("#EXT-X-STREAM-INF"));
    assert_eq!(master.matches("#EXT-X-STREAM-INF").count(), 2);

    // The manifest carries a text adaptation set for the subtitles.
    let manifest = fs::read_to_string(output.join("manifest.mpd")).expect("the manifest reads");
    assert!(manifest.contains("contentType=\"text\""));
    assert!(manifest.contains("mimeType=\"text/vtt\""));
    assert!(manifest.contains("lang=\"spa\""));
}

// ---------------------------------------------------------------------------
// Scoped failures: the request is refused before any file is written.
// ---------------------------------------------------------------------------

#[test]
fn the_export_refuses_a_missing_source() {
    let scratch = Scratch::new("missing-source");
    let output = scratch.path().join("package");
    let error = operation(&json!({
        "source": scratch.path().join("nope.mp4").display().to_string(),
        "output": output.display().to_string(),
    }))
    .expect_err("the missing source is refused");
    assert!(
        error.contains("does not exist"),
        "the refusal names the source: {error}"
    );
    assert!(!output.exists(), "nothing is written for a refused request");
}

#[test]
fn the_export_refuses_an_unknown_package_format() {
    let scratch = Scratch::new("unknown-format");
    let source = scratch.path().join("source.bin");
    fs::write(&source, b"not a media file").expect("the placeholder is written");
    let error = operation(&json!({
        "source": source.display().to_string(),
        "output": scratch.path().join("package").display().to_string(),
        "formats": ["hls", "quicktime"],
    }))
    .expect_err("the unknown format is refused");
    assert!(
        error.contains("Unknown package format"),
        "the refusal names the format: {error}"
    );
}

#[test]
fn the_export_refuses_an_unknown_segment_format() {
    let scratch = Scratch::new("unknown-segment-format");
    let source = scratch.path().join("source.bin");
    fs::write(&source, b"not a media file").expect("the placeholder is written");
    let error = operation(&json!({
        "source": source.display().to_string(),
        "output": scratch.path().join("package").display().to_string(),
        "segment_format": "ogv",
    }))
    .expect_err("the unknown segment format is refused");
    assert!(
        error.contains("Unknown segment_format"),
        "the refusal names the segment format: {error}"
    );
}

#[test]
fn the_export_refuses_a_missing_subtitle_file() {
    let scratch = Scratch::new("missing-subtitles");
    let source = scratch.path().join("source.bin");
    fs::write(&source, b"not a media file").expect("the placeholder is written");
    let error = operation(&json!({
        "source": source.display().to_string(),
        "output": scratch.path().join("package").display().to_string(),
        "subtitles": [scratch.path().join("nope.srt").display().to_string()],
    }))
    .expect_err("the missing subtitle file is refused");
    assert!(
        error.contains("does not exist"),
        "the refusal names the subtitle file: {error}"
    );
}

// ---------------------------------------------------------------------------
// Inspect and validate.
// ---------------------------------------------------------------------------

#[test]
fn inspect_describes_the_source_without_encoding() {
    let scratch = Scratch::new("inspect");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);

    let receipt = operation(&json!({
        "action": "inspect",
        "source": source.display().to_string(),
    }))
    .expect("the inspect answers");

    assert_eq!(receipt["operation"], json!("adaptive_stream_export"));
    assert_eq!(receipt["action"], json!("inspect"));
    assert_eq!(receipt["status"], json!("inspected"));
    assert_eq!(receipt["container"], json!("Mp4"));
    assert!(receipt["duration_us"].as_u64().unwrap_or(0) > 0);
    let video = &receipt["video"];
    assert_eq!(video["width"], json!(128));
    assert_eq!(video["height"], json!(96));
    assert_eq!(video["fps_numerator"], json!(25));
    assert_eq!(video["fps_denominator"], json!(1));
    assert_eq!(video["pictures"], json!(FRAMES));
    let tracks = array_of(&receipt, "audio_tracks");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["language"], json!("eng"));
    assert_eq!(tracks[0]["sample_rate"], json!(48_000));
    assert_eq!(tracks[0]["channels"], json!(2));

    let missing = operation(&json!({
        "action": "inspect",
        "source": scratch.path().join("nope.mp4").display().to_string(),
    }))
    .expect_err("the missing source is refused");
    assert!(missing.contains("does not exist"), "the refusal: {missing}");
}

#[test]
fn validate_accepts_a_written_package_and_refuses_a_broken_one() {
    let scratch = Scratch::new("validate");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package");
    operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "segment_ms": SEGMENT_MS,
    }))
    .expect("the package exports");

    let check = operation(&json!({
        "action": "validate",
        "output": output.display().to_string(),
    }))
    .expect("the check answers");
    assert_eq!(check["operation"], json!("adaptive_stream_export"));
    assert_eq!(check["action"], json!("validate"));
    assert_eq!(check["status"], json!("valid"), "the receipt: {check}");
    assert_eq!(check["playlists"], json!(3));
    assert_eq!(check["manifests"], json!(1));
    assert_eq!(check["segments"], json!(6));
    assert_eq!(check["problems"], json!([]));
    assert!(check["files"].as_u64().unwrap_or(0) >= 12);

    // One missing segment breaks the package.
    fs::remove_file(output.join("video/h264_96p/seg_00002.mp4")).expect("the segment is removed");
    let broken = operation(&json!({
        "action": "validate",
        "output": output.display().to_string(),
    }))
    .expect("the check answers");
    assert_eq!(broken["status"], json!("invalid"));
    let problems = array_of(&broken, "problems");
    assert!(
        problems
            .iter()
            .any(|problem| problem.as_str().unwrap_or("").contains("seg_00002.mp4")),
        "the problem names the missing segment: {problems:?}"
    );

    // An empty folder holds no package at all.
    let empty = scratch.path().join("empty");
    fs::create_dir_all(&empty).expect("the folder is created");
    let barren = operation(&json!({
        "action": "validate",
        "output": empty.display().to_string(),
    }))
    .expect("the check answers");
    assert_eq!(barren["status"], json!("invalid"));
    assert!(
        array_of(&barren, "problems")
            .iter()
            .any(|problem| problem.as_str().unwrap_or("").contains("no playlists")),
        "the problem names the empty folder"
    );

    // A missing package folder is refused outright.
    let missing = operation(&json!({
        "action": "validate",
        "output": scratch.path().join("nope").display().to_string(),
    }))
    .expect_err("the missing folder is refused");
    assert!(missing.contains("does not exist"), "the refusal: {missing}");
}

// ---------------------------------------------------------------------------
// The command line.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_drives_the_export() {
    let scratch = Scratch::new("cli");
    let root = scratch.data();
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package-cli");

    // The JSON object request.
    let receipt = cli_ok(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "segment_ms": SEGMENT_MS,
            })
            .to_string(),
        ],
    );
    assert_eq!(receipt["status"], json!("exported"));
    assert_eq!(receipt["segments"], json!(3));
    assert!(output.join("master.m3u8").is_file());
    assert!(output.join("manifest.mpd").is_file());

    // The positional form: source and output folder.
    let positional = scratch.path().join("package-positional");
    let receipt = cli_ok(
        &root,
        &[
            "--adaptive-stream-export",
            source.to_str().expect("a UTF-8 path"),
            positional.to_str().expect("a UTF-8 path"),
        ],
    );
    assert_eq!(receipt["status"], json!("exported"));
    assert!(positional.join("master.m3u8").is_file());

    // Inspect through the command line.
    let inspected = cli_ok(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "action": "inspect",
                "source": source.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(inspected["status"], json!("inspected"));

    // A single path is not a package request.
    let refused = cli_fails(
        &root,
        &[
            "--adaptive-stream-export",
            source.to_str().expect("a UTF-8 path"),
        ],
    );
    assert!(
        refused.contains("SOURCE OUTPUT"),
        "the usage error names the shape: {refused}"
    );

    // An unknown field is refused by the request table.
    let refused = cli_fails(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "source": source.display().to_string(),
                "output": scratch.path().join("nope").display().to_string(),
                "colour": "red",
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("colour") || refused.contains("Unknown"),
        "the refusal names the field: {refused}"
    );
}

// ---------------------------------------------------------------------------
// The served MCP surface.
// ---------------------------------------------------------------------------

#[test]
fn the_served_surface_advertises_and_runs_the_operation() {
    let scratch = Scratch::new("serve");
    let root = scratch.data();
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let server = Server::start(&root);

    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("the tool list");
    let tool = tools
        .iter()
        .find(|item| item["name"].as_str() == Some("adaptive_stream_export"))
        .unwrap_or_else(|| panic!("the operation is advertised: {listed}"));
    let schema = &tool["inputSchema"];
    // The direct alternative carries the closed request table.
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(direct["additionalProperties"], json!(false));
    let properties = direct["properties"]
        .as_object()
        .expect("the schema lists properties");
    for expected in [
        "action",
        "source",
        "output",
        "formats",
        "segment_ms",
        "segment_format",
        "renditions",
        "video_codec",
        "audio_codec",
        "audio_tracks",
        "audio_bitrate_kbps",
        "audio_sample_rate",
        "audio_channels",
        "subtitles",
        "subtitle_languages",
        "fps",
        "naming",
        "verify",
        "resource_mode",
        "workers",
        "encoder_preference",
        "max_frames",
    ] {
        assert!(
            properties.contains_key(expected),
            "the closed schema names {expected}"
        );
    }
    assert_eq!(
        properties["action"]["enum"],
        json!(["export", "inspect", "validate"])
    );
    assert_eq!(properties["segment_format"]["enum"], json!(["fmp4", "ts"]));
    assert_eq!(properties["video_codec"]["enum"], json!(["h264"]));
    assert_eq!(properties["audio_codec"]["enum"], json!(["aac"]));
    assert_eq!(
        properties["resource_mode"]["enum"],
        json!(["auto", "standard", "performance", "yolo"])
    );
    assert_eq!(
        properties["encoder_preference"]["enum"],
        json!(["auto", "hardware", "software"])
    );
    assert_eq!(properties["segment_ms"]["type"], json!("integer"));
    assert_eq!(properties["workers"]["type"], json!("integer"));
    assert_eq!(properties["max_frames"]["type"], json!("integer"));
    assert_eq!(properties["verify"]["type"], json!("boolean"));

    // The export runs over the wire. The wire schema types formats as text,
    // so the request carries the comma separated list.
    let output = scratch.path().join("package-mcp");
    let answer = server.call(
        "adaptive_stream_export",
        json!({
            "action": "export",
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "formats": "hls,dash",
            "segment_ms": SEGMENT_MS,
        }),
    );
    assert_eq!(
        answer["isError"],
        json!(false),
        "the call succeeds: {answer}"
    );
    let receipt = call_answer(&answer);
    assert_eq!(receipt["operation"], json!("adaptive_stream_export"));
    assert_eq!(receipt["status"], json!("exported"));
    assert_eq!(receipt["segment_ms"], json!(SEGMENT_MS));
    assert_eq!(receipt["segments"], json!(3));
    assert!(output.join("master.m3u8").is_file());

    // The wrapped input form carries the same request.
    let wrapped = scratch.path().join("package-mcp-wrapped");
    let answer = server.call(
        "adaptive_stream_export",
        json!({ "input": {
            "source": source.display().to_string(),
            "output": wrapped.display().to_string(),
            "segment_ms": SEGMENT_MS,
        } }),
    );
    assert_eq!(
        answer["isError"],
        json!(false),
        "the call succeeds: {answer}"
    );
    let receipt = call_answer(&answer);
    assert_eq!(receipt["status"], json!("exported"));
    assert!(wrapped.join("master.m3u8").is_file());

    // An unknown field is refused at the wire contract.
    let refused = server.call(
        "adaptive_stream_export",
        json!({ "input": {
            "source": source.display().to_string(),
            "output": scratch.path().join("nope").display().to_string(),
            "colour": "red",
        } }),
    );
    let text = refused.to_string();
    assert!(
        text.contains("colour") || text.contains("Unknown"),
        "the served refusal names the field: {text}"
    );
}

// ---------------------------------------------------------------------------
// The settings registry: a saved blob is a standing default, a request wins.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_registry_carries_the_operation() {
    let scratch = Scratch::new("settings");
    let root = scratch.data();
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);

    // The operation is registered with an empty default document.
    let described = cli_ok(&root, &["--settings-get", "adaptive_stream_export"]);
    let saved = described["value"]
        .as_str()
        .expect("the saved document is text");
    let parsed: Value = serde_json::from_str(saved).expect("the saved document parses");
    assert_eq!(parsed, json!({}), "the built-in default is empty");

    // A saved blob becomes the standing default.
    cli_ok(
        &root,
        &[
            "--settings-set",
            r#"adaptive_stream_export={"segment_ms":600}"#,
        ],
    );
    let described = cli_ok(&root, &["--settings-get", "adaptive_stream_export"]);
    let saved = described["value"]
        .as_str()
        .expect("the saved document is text");
    let parsed: Value = serde_json::from_str(saved).expect("the saved document parses");
    assert_eq!(parsed, json!({ "segment_ms": 600 }));

    // An export that names no segment length rides the saved default.
    let first = scratch.path().join("package-saved");
    let receipt = cli_ok(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "source": source.display().to_string(),
                "output": first.display().to_string(),
            })
            .to_string(),
        ],
    );
    assert_eq!(receipt["status"], json!("exported"));
    assert_eq!(receipt["segment_ms"], json!(600));

    // An explicit request outranks the saved default.
    let second = scratch.path().join("package-explicit");
    let receipt = cli_ok(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "source": source.display().to_string(),
                "output": second.display().to_string(),
                "segment_ms": SEGMENT_MS,
            })
            .to_string(),
        ],
    );
    assert_eq!(receipt["status"], json!("exported"));
    assert_eq!(receipt["segment_ms"], json!(SEGMENT_MS));
}

// ---------------------------------------------------------------------------
// Regression tests for adjudicated audit findings 1-4.
// ---------------------------------------------------------------------------

#[test]
fn naming_path_escape_is_refused_across_direct_cli_and_mcp() {
    let scratch = Scratch::new("naming-escape");
    let root = scratch.data();
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package");
    let escaped = scratch.path().join("escaped-master.m3u8");

    // Direct operation rejects traversal templates without creating files or folders.
    let err = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "naming": { "master": "../escaped-master.m3u8" },
    }))
    .expect_err("path traversal naming must be refused");
    assert!(
        err.contains("escape") || err.contains("traverse") || err.contains("inside"),
        "unexpected refusal message: {err}"
    );
    assert!(!escaped.exists(), "escaped master playlist must not exist");
    assert!(
        !output.exists(),
        "output folder must not be created on refused naming"
    );

    // CLI refuses object and JSON-string naming traversal templates too.
    let cli_err = cli_fails(
        &root,
        &[
            "--adaptive-stream-export",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "naming": { "master": "../escaped-master.m3u8" },
            })
            .to_string(),
        ],
    );
    assert!(
        cli_err.contains("escape") || cli_err.contains("traverse") || cli_err.contains("inside"),
        "CLI refusal: {cli_err}"
    );
    assert!(!escaped.exists(), "CLI must not write escaped file");

    let ts_err = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "segment_format": "ts",
        "naming": { "video_segment": "../seg_{number:05}.ts" },
    }))
    .expect_err("TS segment traversal must be refused");
    assert!(
        ts_err.contains("escape") || ts_err.contains("traverse") || ts_err.contains("inside"),
        "TS refusal: {ts_err}"
    );
    assert!(!scratch.path().join("seg_00001.ts").exists());

    // Served MCP refuses traversal locally and stays healthy for a following request.
    let server = Server::start(&root);
    let refused = server.call(
        "adaptive_stream_export",
        json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "naming": r#"{"master":"../escaped-master.m3u8"}"#,
        }),
    );
    assert_eq!(
        refused["isError"],
        json!(true),
        "MCP must refuse traversal: {refused}"
    );
    assert!(!escaped.exists(), "MCP must not write escaped file");

    let valid_out = scratch.path().join("package-ok");
    let ok = server.call(
        "adaptive_stream_export",
        json!({
            "source": source.display().to_string(),
            "output": valid_out.display().to_string(),
            "segment_ms": SEGMENT_MS,
        }),
    );
    assert_eq!(
        ok["isError"],
        json!(false),
        "MCP remains healthy after refusal: {ok}"
    );
}

#[test]
fn short_source_reports_measured_duration_consistently_in_receipt_mpd_and_hls() {
    let scratch = Scratch::new("short-source-duration");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let output = scratch.path().join("package-default-4s");

    // The fixture is 30 frames at 25 fps = 1.200 s, shorter than the default 4000 ms segment.
    let receipt = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "formats": ["hls", "dash"],
    }))
    .expect("short-source export succeeds");

    assert_eq!(receipt["segments"], json!(1));
    assert_eq!(
        receipt["duration_us"],
        json!(1_200_000),
        "receipt must report measured 1.200s duration, not 4.000s: {receipt}"
    );

    let mpd = fs::read_to_string(output.join("manifest.mpd")).expect("manifest reads");
    assert!(
        mpd.contains("mediaPresentationDuration=\"PT1.200S\""),
        "MPD mediaPresentationDuration must match measured duration: {mpd}"
    );
    assert!(
        mpd.contains("<Period duration=\"PT1.200S\">"),
        "MPD Period duration must match measured duration: {mpd}"
    );
    assert!(
        !mpd.contains("PT4.000S"),
        "MPD must not report false 4.000s duration: {mpd}"
    );

    let video_m3u8 =
        fs::read_to_string(output.join("video/h264_96p.m3u8")).expect("video playlist reads");
    assert!(
        video_m3u8.contains("#EXTINF:1.200,\n"),
        "HLS video playlist must report 1.200s segment: {video_m3u8}"
    );
    let audio_m3u8 =
        fs::read_to_string(output.join("audio/eng.m3u8")).expect("audio playlist reads");
    assert!(
        audio_m3u8.contains("#EXTINF:1.200,\n"),
        "HLS audio playlist must report 1.200s segment: {audio_m3u8}"
    );
}

#[test]
fn subtitle_cue_assignment_follows_frame_rounded_video_segment_grid() {
    let scratch = Scratch::new("subtitle-frame-grid");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);
    let subtitles = scratch.path().join("grid.srt");
    // At 25 fps with segment_ms = 333, each video segment is floor(333/40) = 8 frames = 320 ms.
    // A cue starting at 320 ms belongs at the start of segment 2 (00:00:00.000), NOT segment 1.
    fs::write(
        &subtitles,
        "1\n00:00:00,080 --> 00:00:00,240\nIn segment one\n\n2\n00:00:00,320 --> 00:00:00,520\nStarts on segment two boundary\n",
    )
    .expect("subtitles written");
    let output = scratch.path().join("package-333ms");

    let receipt = operation(&json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "segment_ms": 333,
        "subtitles": [subtitles.display().to_string()],
        "subtitle_languages": ["eng"],
    }))
    .expect("export succeeds");

    assert_eq!(receipt["segments"], json!(4));
    let seg1 = fs::read_to_string(output.join("subtitles/eng/seg_00001.vtt")).expect("seg1 reads");
    let seg2 = fs::read_to_string(output.join("subtitles/eng/seg_00002.vtt")).expect("seg2 reads");
    assert!(seg1.contains("In segment one"), "seg1: {seg1}");
    assert!(
        !seg1.contains("Starts on segment two boundary"),
        "cue at 320ms must not land in 320ms-long segment 1: {seg1}"
    );
    assert!(
        seg2.contains("00:00:00.000 --> 00:00:00.200\nStarts on segment two boundary"),
        "cue at 320ms must land at start of segment 2: {seg2}"
    );

    let sub_m3u8 =
        fs::read_to_string(output.join("subtitles/eng.m3u8")).expect("subtitle playlist reads");
    assert!(
        sub_m3u8.contains("#EXTINF:0.320,\n"),
        "subtitle playlist matches 320ms grid: {sub_m3u8}"
    );
}

#[test]
fn resource_policy_workers_encoder_preference_and_max_frames_are_honored() {
    let scratch = Scratch::new("resource-execution");
    let source = scratch.path().join("source.mp4");
    write_fixture(&source);

    // 1. Explicit resource_mode=yolo, explicit workers=5 (honored without clamping),
    //    and encoder_preference=auto (not forced to software).
    let out_yolo = scratch.path().join("pkg-yolo");
    let yolo = operation(&json!({
        "source": source.display().to_string(),
        "output": out_yolo.display().to_string(),
        "segment_ms": SEGMENT_MS,
        "renditions": "96,48",
        "resource_mode": "yolo",
        "workers": 5,
        "encoder_preference": "auto",
    }))
    .expect("yolo export succeeds");
    assert_eq!(yolo["resource_mode"], json!("yolo"));
    assert_eq!(
        yolo["workers"],
        json!(5),
        "explicit worker count must not be clamped"
    );
    assert_eq!(
        yolo["active_workers"],
        json!(3),
        "2 renditions + 1 audio track = 3 active tasks"
    );
    assert_eq!(yolo["encoder_preference"], json!("auto"));
    assert_eq!(yolo["max_frames"], Value::Null);
    assert_eq!(yolo["truncated"], json!(false));

    // 2. Explicit resource_mode=performance and encoder_preference=software with workers=1.
    let out_perf = scratch.path().join("pkg-perf");
    let perf = operation(&json!({
        "source": source.display().to_string(),
        "output": out_perf.display().to_string(),
        "segment_ms": SEGMENT_MS,
        "resource_mode": "performance",
        "workers": 1,
        "encoder_preference": "software",
    }))
    .expect("performance export succeeds");
    assert_eq!(perf["resource_mode"], json!("performance"));
    assert_eq!(perf["workers"], json!(1));
    assert_eq!(perf["active_workers"], json!(1));
    assert_eq!(perf["encoder_preference"], json!("software"));
    assert_eq!(perf["accelerators_enabled"], json!(false));
    assert_eq!(perf["truncated"], json!(false));

    // 3. Explicit max_frames truncates cleanly and reports truncation truthfully.
    let out_capped = scratch.path().join("pkg-capped");
    let capped = operation(&json!({
        "source": source.display().to_string(),
        "output": out_capped.display().to_string(),
        "segment_ms": SEGMENT_MS,
        "max_frames": 10,
    }))
    .expect("capped export succeeds");
    assert_eq!(capped["max_frames"], json!(10));
    assert_eq!(capped["truncated"], json!(true));
    assert_eq!(capped["segments"], json!(1));
    assert_eq!(capped["duration_us"], json!(400_000));
    let check = operation(&json!({
        "action": "validate",
        "output": out_capped.display().to_string(),
    }))
    .expect("capped package validates");
    assert_eq!(check["status"], json!("valid"), "validate: {check}");
}
