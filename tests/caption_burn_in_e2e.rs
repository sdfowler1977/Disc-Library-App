//! Live closed-caption and subtitle burn-in: the CEA-608/708 capture
//! decoder, the timed-text muxer and the styled glyph burn-in, exercised end
//! to end over the command line and the served RPC surface.
//!
//! The product modules that build and read the container are compiled into
//! this binary through the same `#[path]` convention the other integration
//! tests use, so the fixture recording is written by the product's own
//! encoder and the injected file is read back by the product's own reader.
//! The captions, the capture dumps and the recording are real material: a
//! two-cue sidecar, CEA-608 pop-on and CEA-708 service packets, and an
//! H.264 recording with an AAC soundtrack.

#![allow(dead_code)]

use disc_library::capture_studio_widgets::canonical_digest;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
#[path = "../src/media_pipeline/aac.rs"]
pub mod aac;
#[path = "../src/media_pipeline/aac_lc.rs"]
pub mod aac_lc;
#[path = "../src/media_pipeline/ac3.rs"]
pub mod ac3;
#[path = "../src/media_pipeline/analysis.rs"]
pub mod analysis;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1.rs"]
pub mod av1;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_cdf.rs"]
pub mod av1_cdf;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_dsp.rs"]
pub mod av1_dsp;
#[path = "../src/media_pipeline/compute.rs"]
pub mod compute;
#[path = "../src/media_pipeline/containers.rs"]
pub mod containers;
#[path = "../src/media_pipeline/h264.rs"]
pub mod h264;
#[path = "../src/media_pipeline/h264_cabac.rs"]
pub mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
pub mod h264_deblock;
#[path = "../src/media_pipeline/hardware_decode.rs"]
pub mod hardware_decode;
#[path = "../src/media_pipeline/legacy.rs"]
pub mod legacy;
#[path = "../src/media_pipeline/metadata.rs"]
pub mod metadata;
#[path = "../src/media_pipeline/mp2.rs"]
pub mod mp2;
#[path = "../src/media_pipeline/mp4.rs"]
pub mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/picture_clock.rs"]
pub mod picture_clock;
#[path = "../src/media_pipeline/profile.rs"]
pub mod profile;
#[path = "../src/media_pipeline/ps.rs"]
pub mod ps;
#[path = "../src/media_pipeline/source.rs"]
pub mod source;
#[path = "../src/media_pipeline/transport.rs"]
pub mod transport;
#[path = "../src/media_pipeline/types.rs"]
pub mod types;
mod media_pipeline {
    pub(crate) use crate::{aac, ac3, analysis, compute, h264, mp4, mpeg2, types};

    /// A scratch directory for a test, emptied before the test uses it.
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("caption-burn-in-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> Scratch {
    Scratch::new(label)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir.join("xdg"));
    command.env("CUDA_VISIBLE_DEVICES", "");
    command.env("LIBVA_DRIVERS_PATH", "/nonexistent");
    command
}

/// Runs one caption burn-in request over the command line and answers with
/// the receipt.
fn operation(dir: &Path, request: Value) -> Value {
    let output = process(dir)
        .args(["--caption-burn-in", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{request} gave no JSON receipt: {error}"))
}

/// Runs one caption burn-in request and answers with the refusal.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--caption-burn-in", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

// ---------------------------------------------------------------------------
// Fixtures: real captions and a real recording.
// ---------------------------------------------------------------------------

const SRT: &str = "1\n00:00:00,500 --> 00:00:01,500\nFIRST CAPTION\n\n2\n00:00:01,600 --> 00:00:02,000\nSECOND CAPTION\n\n";

/// Writes the two-cue sidecar and answers with its path.
fn write_sidecar(dir: &Path) -> PathBuf {
    let path = dir.join("captions.srt");
    fs::write(&path, SRT).unwrap();
    path
}

/// Writes a CEA-608 capture dump that decodes to one pop-on cue.
fn write_cea608_capture(dir: &Path) -> PathBuf {
    let text = "# a CEA-608 capture, channel 1\n\
                1000 14 40\n\
                1010 57 48\n\
                1020 41 54\n\
                1030 14 2F\n";
    let path = dir.join("capture-608.txt");
    fs::write(&path, text).unwrap();
    path
}

/// Writes a CEA-708 capture dump that decodes to one service cue.
fn write_cea708_capture(dir: &Path) -> PathBuf {
    let block = [
        0x98u8, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, 0x80, 0x89, 0x01, 0x4F, 0x4B,
    ];
    let mut payload = vec![(1u8 << 5) | block.len() as u8];
    payload.extend_from_slice(&block);
    let hex: String = payload
        .iter()
        .map(|byte| format!("{byte:02X}"))
        .collect::<Vec<_>>()
        .concat();
    let text = format!("# a CEA-708 capture, service 1\n2000 1 {hex}\n");
    let path = dir.join("capture-708.txt");
    fs::write(&path, text).unwrap();
    path
}

/// The recording geometry every video test works with.
const VIDEO_WIDTH: u32 = 128;
const VIDEO_HEIGHT: u32 = 96;
const VIDEO_FPS: u32 = 25;
const VIDEO_FRAMES: usize = 50;

/// Writes an H.264 recording with an AAC soundtrack through the product's own
/// encoder and container writer, and answers with its path.
fn write_recording(dir: &Path) -> PathBuf {
    let path = dir.join("recording.mp4");
    let width = VIDEO_WIDTH as usize;
    let height = VIDEO_HEIGHT as usize;
    let cfg = h264::H264EncoderConfig::new(width, height, VIDEO_FPS, 600);
    let mut enc = h264::RealH264Encoder::with_config(cfg);
    let topo = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, true);
    let mut writer = mp4::Mp4Writer::create(
        &path,
        VIDEO_WIDTH,
        VIDEO_HEIGHT,
        VIDEO_FPS,
        &types::MediaTags::default(),
        &[],
    )
    .expect("the recording writer creates");
    writer.set_picture_rate(VIDEO_FPS, 1).expect("picture rate");
    writer.set_video_config(enc.avcc_record());
    let cw = width / 2;
    let ch = height / 2;
    for f in 0..VIDEO_FRAMES {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = (32 + ((row * 2 + col + f * 5) % 180)) as u8;
            }
        }
        let u = vec![(112 + (f % 16)) as u8; cw * ch];
        let v = vec![(144 - (f % 16)) as u8; cw * ch];
        let pts_us = (f as u64) * 1_000_000 / u64::from(VIDEO_FPS);
        let (sample, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, f == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video sample written");
    }
    let rate = 44_100u32;
    let channels = 1u16;
    let a_enc = aac::AacEncoder::new(rate, channels, 128);
    let asc = a_enc.audio_specific_config();
    let track = writer.add_audio(mp4::AudioTrackSpec::aac(
        "Sound 1", *b"eng", rate, channels, asc,
    ));
    let duration_secs = VIDEO_FRAMES as f64 / f64::from(VIDEO_FPS);
    let total_frames = ((duration_secs * f64::from(rate)).round() as usize).max(2048);
    let mut pcm = Vec::with_capacity(total_frames * usize::from(channels));
    for n in 0..total_frames {
        let s =
            ((2.0 * std::f32::consts::PI * 440.0 * n as f32 / rate as f32).sin() * 18_000.0) as i16;
        for _ in 0..channels {
            pcm.push(s);
        }
    }
    let mut stream = aac::AacPcmStream::new(a_enc);
    for pkt in stream.push(&pcm) {
        writer.set_audio_frame_samples(track, pkt.samples_per_channel as u32);
        writer
            .write_audio_sample(track, &pkt.data)
            .expect("audio sample written");
    }
    for pkt in stream.finish() {
        writer.set_audio_frame_samples(track, pkt.samples_per_channel as u32);
        writer
            .write_audio_sample(track, &pkt.data)
            .expect("tail audio sample written");
    }
    writer.finish().expect("the recording finishes");
    path
}

/// Reads a picture the product wrote back off the disk.
fn read_picture(path: &Path) -> (u32, u32, Vec<(u8, u8, u8)>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut at = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        tokens.push(String::from_utf8(bytes[start..at].to_vec()).unwrap());
    }
    assert_eq!(
        tokens[0], "P6",
        "the operation did not write a picture in the plain sample format"
    );
    let width: u32 = tokens[1].parse().unwrap();
    let height: u32 = tokens[2].parse().unwrap();
    assert_eq!(
        tokens[3], "255",
        "the operation wrote a picture at another peak"
    );
    at += 1;
    let need = width as usize * height as usize;
    assert_eq!(
        bytes.len() - at,
        need * 3,
        "the picture carries the wrong number of samples"
    );
    let pixels = (0..need)
        .map(|index| {
            (
                bytes[at + index * 3],
                bytes[at + index * 3 + 1],
                bytes[at + index * 3 + 2],
            )
        })
        .collect();
    (width, height, pixels)
}

fn white_pixels_in_band(pixels: &[(u8, u8, u8)], width: u32, from_row: u32, to_row: u32) -> usize {
    pixels
        .iter()
        .enumerate()
        .filter(|(index, pixel)| {
            let row = (*index as u32) / width;
            row >= from_row && row < to_row && **pixel == (255u8, 255u8, 255u8)
        })
        .count()
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation reports what it read.
// ---------------------------------------------------------------------------

#[test]
fn report_reports_sidecar_cues_and_style() {
    let dir = scratch("report-sidecar");
    let source = write_sidecar(dir.path());
    let receipt = operation(
        dir.path(),
        json!({"action": "report", "source": source.to_str().unwrap(), "timestamp_ms": 1000}),
    );
    assert_eq!(receipt["action"], json!("report"));
    assert_eq!(receipt["source_kind"], json!("sidecar"));
    assert_eq!(receipt["cue_count"], json!(2));
    let cues = receipt["cues"].as_array().unwrap();
    assert_eq!(cues[0]["text"], json!("FIRST CAPTION"));
    assert_eq!(cues[0]["start_ms"], json!(500));
    assert_eq!(cues[1]["text"], json!("SECOND CAPTION"));
    assert_eq!(cues[1]["end_ms"], json!(2000));
    assert_eq!(receipt["first_cue_ms"], json!(500));
    assert_eq!(receipt["last_cue_ms"], json!(2000));
    // The style rides along with the receipt, and the shipped defaults are
    // the ones an empty request answers with.
    let style = &receipt["style"];
    assert_eq!(style["font_size"], json!(28));
    assert_eq!(style["position"], json!("bottom"));
    assert_eq!(style["anchor"], json!("center"));
    assert_eq!(style["fill_color"], json!("#FFFFFF"));
    assert_eq!(receipt["layout"]["glyph_scale"], json!(4));
    let blocks = receipt["layout"]["blocks"].as_array().unwrap();
    assert!(!blocks.is_empty(), "the report lays the visible cue out");
}

#[test]
fn report_reads_the_style_from_the_request() {
    let dir = scratch("report-style");
    let source = write_sidecar(dir.path());
    let receipt = operation(
        dir.path(),
        json!({
            "action": "report",
            "source": source.to_str().unwrap(),
            "timestamp_ms": 1700,
            "font_size": 14,
            "position": "top",
            "anchor": "right",
            "background_box": true,
            "fill_color": "#FF8800",
            "line_spacing": 3,
            "wrap_chars": 6,
        }),
    );
    let style = &receipt["style"];
    assert_eq!(style["font_size"], json!(14));
    assert_eq!(style["position"], json!("top"));
    assert_eq!(style["anchor"], json!("right"));
    assert_eq!(style["background_box"], json!(true));
    assert_eq!(style["fill_color"], json!("#FF8800"));
    assert_eq!(style["line_spacing"], json!(3));
    assert_eq!(style["wrap_chars"], json!(6));
    assert_eq!(receipt["layout"]["glyph_scale"], json!(2));
    // The cue on screen at 1700 ms is the second one.
    let visible = receipt["visible"].as_array().unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0]["text"], json!("SECOND CAPTION"));
}

// ---------------------------------------------------------------------------
// The CEA captures decode into the same cue model.
// ---------------------------------------------------------------------------

#[test]
fn decode_cea_decodes_a_six_oh_eight_capture() {
    let dir = scratch("decode-608");
    let source = write_cea608_capture(dir.path());
    let report = operation(
        dir.path(),
        json!({"action": "report", "source": source.to_str().unwrap()}),
    );
    assert_eq!(report["source_kind"], json!("cea608"));
    assert_eq!(report["cue_count"], json!(1));
    assert_eq!(report["cues"][0]["text"], json!("WHAT"));
    let output = dir.join("decoded.srt");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "decode_cea",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "format": "srt",
        }),
    );
    assert_eq!(receipt["action"], json!("decode_cea"));
    assert_eq!(receipt["source_kind"], json!("cea608"));
    assert_eq!(receipt["cue_count"], json!(1));
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("WHAT"),
        "the decoded sidecar carries the cue: {text}"
    );
    assert!(
        text.contains("00:00:01,030"),
        "the decoded sidecar keeps the time: {text}"
    );
    assert_eq!(
        receipt["sha256"],
        sha256_hex(&fs::read(&output).unwrap()),
        "the receipt pins the file it wrote"
    );
}

#[test]
fn decode_cea_decodes_a_seven_oh_eight_capture() {
    let dir = scratch("decode-708");
    let source = write_cea708_capture(dir.path());
    let receipt = operation(
        dir.path(),
        json!({
            "action": "decode_cea",
            "source": source.to_str().unwrap(),
            "output": dir.join("decoded.vtt").to_str().unwrap(),
            "format": "vtt",
            "cea_channel": "708",
        }),
    );
    assert_eq!(receipt["source_kind"], json!("cea708"));
    assert_eq!(receipt["cue_count"], json!(1));
    let text = fs::read_to_string(dir.join("decoded.vtt")).unwrap();
    assert!(
        text.starts_with("WEBVTT"),
        "the decoded sidecar is WebVTT: {text}"
    );
    assert!(
        text.contains("OK"),
        "the decoded sidecar carries the cue: {text}"
    );
}

#[test]
fn decode_cea_refuses_a_plain_sidecar_and_an_mp4_output() {
    let dir = scratch("decode-608-refusals");
    let source = write_sidecar(dir.path());
    let refusal = refused(
        dir.path(),
        json!({
            "action": "decode_cea",
            "source": source.to_str().unwrap(),
            "output": dir.join("x.srt").to_str().unwrap(),
            "format": "srt",
        }),
    );
    assert!(
        refusal.contains("CEA"),
        "the refusal names the capture: {refusal}"
    );
    let capture = write_cea608_capture(dir.path());
    let refusal = refused(
        dir.path(),
        json!({
            "action": "decode_cea",
            "source": capture.to_str().unwrap(),
            "output": dir.join("x.mp4").to_str().unwrap(),
            "format": "mp4",
        }),
    );
    assert!(
        refusal.contains("mp4"),
        "the refusal names the format: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The burn-in draws on real pixels.
// ---------------------------------------------------------------------------

#[test]
fn preview_burns_captions_into_a_picture() {
    let dir = scratch("preview-canvas");
    let source = write_sidecar(dir.path());
    let output = dir.join("preview.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "timestamp_ms": 1000,
            "width": 320,
            "height": 180,
            "canvas_color": "#000000",
            "fill_color": "#FFFFFF",
            "position": "bottom",
            "font_size": 28,
        }),
    );
    assert_eq!(receipt["action"], json!("preview"));
    assert_eq!(receipt["picture_source"], json!("canvas"));
    assert_eq!(receipt["width"], json!(320));
    assert_eq!(receipt["height"], json!(180));
    assert!(receipt["glyphs"].as_u64().unwrap() > 0);
    assert!(receipt["lines"].as_u64().unwrap() >= 1);
    assert_eq!(receipt["sha256"], sha256_hex(&fs::read(&output).unwrap()));
    let (width, height, pixels) = read_picture(&output);
    assert_eq!((width, height), (320, 180));
    // The caption sits in the bottom band; the top of the picture is untouched.
    assert!(
        white_pixels_in_band(&pixels, width, 100, 180) > 20,
        "the caption is drawn in the bottom band"
    );
    assert_eq!(
        white_pixels_in_band(&pixels, width, 0, 80),
        0,
        "the top of the picture stays clear"
    );
}

#[test]
fn preview_burns_into_a_decoded_video_frame() {
    let dir = scratch("preview-video");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let output = dir.join("frame.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "timestamp_ms": 1000,
            "fill_color": "#FFFFFF",
            "position": "bottom",
        }),
    );
    assert_eq!(receipt["picture_source"], json!("video"));
    assert_eq!(receipt["width"], json!(VIDEO_WIDTH));
    assert_eq!(receipt["height"], json!(VIDEO_HEIGHT));
    assert_eq!(receipt["video_frame"], json!(25));
    let (width, height, pixels) = read_picture(&output);
    assert_eq!((width, height), (VIDEO_WIDTH, VIDEO_HEIGHT));
    assert!(
        white_pixels_in_band(&pixels, width, 60, 96) > 10,
        "the caption is drawn over the video frame"
    );
}

#[test]
fn burn_writes_a_burned_movie() {
    let dir = scratch("burn-movie");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let output = dir.join("burned.mov");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "fill_color": "#FFFFFF",
            "position": "bottom",
        }),
    );
    assert_eq!(receipt["action"], json!("burn"));
    assert_eq!(receipt["output_format"], json!("mov"));
    assert_eq!(receipt["frames"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["sha256"], sha256_hex(&fs::read(&output).unwrap()));
    // The burned movie carries the recording's tracks and geometry.
    let tracks = mp4::read_tracks(&output).expect("the burned movie reads back");
    let video_tracks: Vec<_> = tracks.iter().filter(|t| t.is_video()).collect();
    assert_eq!(video_tracks.len(), 1);
    assert_eq!(video_tracks[0].width, VIDEO_WIDTH);
    assert_eq!(video_tracks[0].height, VIDEO_HEIGHT);
    assert_eq!(video_tracks[0].sample_durations.len(), VIDEO_FRAMES);
    let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
    assert_eq!(audio_tracks.len(), 1, "the soundtrack rides through");
    assert!(!audio_tracks[0].sizes.is_empty());
}

// ---------------------------------------------------------------------------
// The muxer writes real containers.
// ---------------------------------------------------------------------------

#[test]
fn inject_muxes_captions_and_carries_the_recording() {
    let dir = scratch("inject-mp4");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let source_tracks = mp4::read_tracks(&video).unwrap();
    let source_audio_samples = source_tracks
        .iter()
        .find(|t| t.is_audio())
        .map(|t| t.sizes.len())
        .unwrap();
    let output = dir.join("injected.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "format": "mp4",
        }),
    );
    assert_eq!(receipt["action"], json!("inject"));
    assert_eq!(receipt["output_format"], json!("mp4"));
    assert_eq!(receipt["video_samples"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["audio_samples"], json!(source_audio_samples as u64));
    assert_eq!(receipt["subtitle_samples"], json!(2));
    assert_eq!(receipt["sha256"], sha256_hex(&fs::read(&output).unwrap()));
    // The injected file reads back with the recording's pictures, its sound
    // and a timed-text caption track.
    let tracks = mp4::read_tracks(&output).expect("the injected file reads back");
    let video_tracks: Vec<_> = tracks.iter().filter(|t| t.is_video()).collect();
    assert_eq!(video_tracks.len(), 1);
    assert_eq!(video_tracks[0].width, VIDEO_WIDTH);
    assert_eq!(video_tracks[0].sample_durations.len(), VIDEO_FRAMES);
    let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
    assert_eq!(audio_tracks.len(), 1);
    assert_eq!(audio_tracks[0].sizes.len(), source_audio_samples);
    let subtitle_tracks: Vec<_> = tracks.iter().filter(|t| t.is_subtitle()).collect();
    assert_eq!(subtitle_tracks.len(), 1, "the caption track is muxed in");
    let subtitles = &subtitle_tracks[0];
    let mut file = std::fs::File::open(&output).unwrap();
    let mut found_first = false;
    let mut found_second = false;
    for index in 0..subtitles.sizes.len() {
        let sample = mp4::read_sample(&mut file, subtitles, index).unwrap();
        if sample.len() < 2 {
            continue;
        }
        let length = u16::from_be_bytes([sample[0], sample[1]]) as usize;
        if sample.len() != 2 + length {
            continue;
        }
        let text = String::from_utf8(sample[2..].to_vec()).unwrap();
        if text == "FIRST CAPTION" {
            found_first = true;
        }
        if text == "SECOND CAPTION" {
            found_second = true;
        }
    }
    assert!(
        found_first && found_second,
        "both cues ride in the caption track"
    );
}

#[test]
fn inject_without_video_writes_a_caption_only_mp4() {
    let dir = scratch("inject-caption-only");
    let source = write_sidecar(dir.path());
    let output = dir.join("captions.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "format": "mp4",
            "width": 320,
            "height": 240,
        }),
    );
    assert_eq!(receipt["subtitle_samples"], json!(2));
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.iter().filter(|t| t.is_video()).count(), 0);
    let subtitles: Vec<_> = tracks.iter().filter(|t| t.is_subtitle()).collect();
    assert_eq!(subtitles.len(), 1);
    assert!(!subtitles[0].sizes.is_empty());
}

#[test]
fn inject_writes_sidecars_in_every_format() {
    let dir = scratch("inject-sidecars");
    let source = write_sidecar(dir.path());
    for format in ["srt", "vtt", "ass", "ttml"] {
        let output = dir.join(format!("sidecar.{format}"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "inject",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "format": format,
            }),
        );
        assert_eq!(receipt["output_format"], json!(format));
        let text = fs::read_to_string(&output)
            .unwrap_or_else(|error| panic!("{}: {error}", output.display()));
        assert!(!text.is_empty(), "the {format} sidecar is written");
        match format {
            "srt" => assert!(text.contains("FIRST CAPTION")),
            "vtt" => {
                assert!(text.starts_with("WEBVTT"));
                assert!(text.contains("SECOND CAPTION"));
            }
            "ass" => {
                assert!(text.contains("Dialogue:"));
                assert!(text.contains("FIRST CAPTION"));
            }
            "ttml" => {
                assert!(text.contains("tt"));
                assert!(text.contains("FIRST CAPTION"));
            }
            _ => unreachable!(),
        }
        assert_eq!(receipt["sha256"], sha256_hex(text.as_bytes()));
    }
}

// ---------------------------------------------------------------------------
// Path safety, overwrites and the strict schema.
// ---------------------------------------------------------------------------

#[test]
fn path_safety_and_overwrite_rules() {
    let dir = scratch("path-safety");
    let source = write_sidecar(dir.path());
    // A '..' component in the output is refused.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": dir.join("nested").join("..").join("x.ppm").to_str().unwrap(),
            "width": 64,
            "height": 48,
        }),
    );
    assert!(
        refusal.contains(".."),
        "the refusal names the traversal: {refusal}"
    );
    // An existing output is refused until overwrite is allowed.
    let output = dir.join("picture.ppm");
    let request = json!({
        "action": "preview",
        "source": source.to_str().unwrap(),
        "output": output.to_str().unwrap(),
        "timestamp_ms": 1000,
        "width": 64,
        "height": 48,
    });
    operation(dir.path(), request.clone());
    let refusal = refused(dir.path(), request.clone());
    assert!(
        refusal.contains("overwrite"),
        "the refusal names the rule: {refusal}"
    );
    // With overwrite the picture is replaced.
    let mut replaced_request = request.clone();
    replaced_request["overwrite"] = json!(true);
    let replaced = operation(dir.path(), replaced_request);
    assert_eq!(replaced["sha256"], sha256_hex(&fs::read(&output).unwrap()));
    // A symlink at the destination is refused.
    let link = dir.join("link.ppm");
    let symlink_created = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&output, &link).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(&output, &link).is_ok()
        }
    };
    if symlink_created {
        let refusal = refused(
            dir.path(),
            json!({
                "action": "preview",
                "source": source.to_str().unwrap(),
                "output": link.to_str().unwrap(),
                "overwrite": true,
                "width": 64,
                "height": 48,
            }),
        );
        assert!(
            refusal.contains("symlink"),
            "the refusal names the link: {refusal}"
        );
    }
}

#[test]
fn strict_validation_refuses_bad_requests() {
    let dir = scratch("strict-refusals");
    let source = write_sidecar(dir.path());
    let base = json!({
        "action": "report",
        "source": source.to_str().unwrap(),
    });
    // An unknown field is refused and named.
    let mut unknown = base.clone();
    unknown["no_such_field"] = json!(1);
    let refusal = refused(dir.path(), unknown);
    assert!(refusal.contains("no_such_field"), "{refusal}");
    // A cross-action field is refused: frame does not belong to inject.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "output": dir.join("x.mp4").to_str().unwrap(),
            "format": "mp4",
            "frame": 3,
        }),
    );
    assert!(refusal.contains("frame"), "{refusal}");
    // Bad values are refused with their field named.
    for bad in [
        json!({"action": "report", "source": source.to_str().unwrap(), "font_size": "big"}),
        json!({"action": "report", "source": source.to_str().unwrap(), "fill_opacity": 1.5}),
        json!({"action": "report", "source": source.to_str().unwrap(), "position": "centre"}),
        json!({"action": "report", "source": source.to_str().unwrap(), "fill_color": "#GGHHII"}),
        json!({"action": "report", "source": source.to_str().unwrap(), "anchor": "centre"}),
        json!({"action": "report", "source": source.to_str().unwrap(), "cea_channel": "cc9"}),
    ] {
        let refusal = refused(dir.path(), bad.clone());
        assert!(!refusal.is_empty(), "{bad} must be refused");
    }
    // A missing source is refused.
    let refusal = refused(dir.path(), json!({"action": "report"}));
    assert!(refusal.contains("source"), "{refusal}");
}

#[test]
fn the_yolo_flag_lifts_the_budget_and_the_receipt_says_so() {
    let dir = scratch("yolo-budget");
    let source = write_sidecar(dir.path());
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": dir.join("charged.ppm").to_str().unwrap(),
            "timestamp_ms": 1000,
            "width": 64,
            "height": 48,
        }),
    );
    assert_eq!(receipt["budget"], json!("charged"));
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": dir.join("unbounded.ppm").to_str().unwrap(),
            "timestamp_ms": 1000,
            "width": 64,
            "height": 48,
            "yolo": true,
        }),
    );
    assert_eq!(receipt["budget"], json!("unbounded"));
}

// ---------------------------------------------------------------------------
// The operation is served over RPC and carried by the widget.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("rpc");
    let source = write_sidecar(dir.path());
    let server = Serve::start_in(dir.path());

    // The operation is advertised with a closed schema.
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("caption_burn_in"))
        .unwrap_or_else(|| panic!("the operation is not served: {listed}"));
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("closed-caption")),
        "the served tool must carry the operation's description: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema must forbid additionalProperties: {tool}"
    );
    assert!(
        tool["inputSchema"]["properties"]["input"].is_object(),
        "the served tool must take an input: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["action"]["enum"],
        json!([
            "report",
            "preview",
            "burn",
            "inject",
            "decode_cea",
            "live_start",
            "live_ingest",
            "live_status",
            "live_stop"
        ]),
        "the served schema must carry the actions: {tool}"
    );
    assert!(
        tool["inputSchema"]["properties"]["font_size"].is_object(),
        "the served schema must carry the style: {tool}"
    );

    // The served report is the report the command line gave.
    let served = server.structured(
        "caption_burn_in",
        json!({"input": {"action": "report", "source": source.to_str().unwrap()}}),
    );
    assert_eq!(served["action"], json!("report"));
    assert_eq!(served["cue_count"], json!(2));

    // A refusal reaches the caller as an error rather than as a receipt.
    let refused_unknown = server.call(
        "caption_burn_in",
        json!({"action": "report", "source": source.to_str().unwrap(), "no_such_field": 1}),
    );
    assert_eq!(refused_unknown["isError"], json!(true), "{refused_unknown}");
    assert!(
        refused_unknown.to_string().contains("no_such_field"),
        "the refusal must name the field: {refused_unknown}"
    );

    // Saved caption defaults fill the gaps an empty request leaves, and the
    // registry refuses defaults that could poison studio.json.
    let valid_set = server.structured(
        "settings_set",
        json!({"key": "caption_burn_in", "value": r#"{"font_size":14,"position":"top"}"#}),
    );
    assert_eq!(valid_set["key"], json!("caption_burn_in"));
    let filled = server.structured(
        "caption_burn_in",
        json!({"action": "report", "source": source.to_str().unwrap()}),
    );
    assert_eq!(filled["style"]["font_size"], json!(14));
    assert_eq!(filled["style"]["position"], json!("top"));
    let bad_set = server.call(
        "settings_set",
        json!({"key": "caption_burn_in", "value": r#"{"font_size":"big"}"#}),
    );
    assert_eq!(bad_set["isError"], json!(true), "{bad_set}");
    let bad_set = server.call(
        "settings_set",
        json!({"key": "caption_burn_in", "value": r#"{"format":"mkv"}"#}),
    );
    assert_eq!(bad_set["isError"], json!(true), "{bad_set}");
}

#[test]
fn the_operations_widget_carries_the_operation() {
    const WIDGET: &str = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(WIDGET).expect("the widget parses");
    assert_eq!(
        document["content_digest"].as_str(),
        Some(canonical_digest(WIDGET).as_str()),
        "the widget digest covers the document"
    );
    let entry = &document["controls"]["caption_burn_in"];
    assert!(entry.is_object(), "the widget carries the operation");
    assert!(
        document["controls"]["stream_health"].is_object(),
        "merging master preserves stream_health in the operations widget"
    );
    for master_control in [
        "timecode_slate",
        "legacy_intake",
        "radio_podcast",
        "alpha_channel_export",
        "jpeg2000",
    ] {
        assert!(
            document["controls"][master_control].is_object(),
            "merging master preserves {master_control} in the operations widget"
        );
    }
    assert_eq!(entry["label"], json!("Caption burn-in"));
    let actions = entry["actions"].as_array().unwrap();
    for action in [
        "report",
        "preview",
        "burn",
        "inject",
        "decode_cea",
        "live_start",
        "live_ingest",
        "live_status",
        "live_stop",
    ] {
        assert!(
            actions.iter().any(|item| item == action),
            "the widget carries the {action} action: {entry}"
        );
    }
    let fields: Vec<&str> = entry["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .map(|field| field.split(':').next().unwrap_or(""))
        .collect();
    for field in [
        "source",
        "video",
        "output",
        "embedded_output",
        "burned_output",
        "sidecar_dir",
        "connection",
        "sidecars",
        "format",
        "embed_subtitle",
        "burn_in",
        "cea_channel",
        "output_depth",
        "codec",
        "bitrate_kbps",
        "rate_control",
        "quality",
        "gop",
        "workers",
        "font_size",
        "position",
        "anchor",
        "fill_color",
        "fill_opacity",
        "edge_color",
        "edge_width",
        "edge_opacity",
        "background_box",
        "background_color",
        "background_opacity",
        "box_padding_x",
        "box_padding_y",
        "canvas_color",
        "strip_metadata",
        "overwrite",
        "yolo",
    ] {
        assert!(
            fields.contains(&field),
            "the widget carries {field}: {entry}"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression tests for simultaneous delivery, collision safety, and live RPC.
// ---------------------------------------------------------------------------

#[test]
fn burn_produces_burned_video_embedded_mp4_subtitle_and_sidecar_set_simultaneously() {
    let dir = scratch("simultaneous-burn-mp4");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let output = dir.join("simultaneous.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt", "ass", "ttml"],
            "fill_color": "#FFFFFF",
            "position": "bottom",
            "font_size": 14,
            "bitrate_kbps": 800,
        }),
    );
    assert_eq!(receipt["action"], json!("burn"));
    assert_eq!(receipt["output_format"], json!("mp4"));
    assert_eq!(receipt["burned"], json!(true));
    assert_eq!(receipt["embedded_subtitle"], json!(true));
    assert_eq!(receipt["video_samples"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["subtitle_samples"], json!(2));
    assert_eq!(receipt["sha256"], sha256_hex(&fs::read(&output).unwrap()));

    // Verify the single MP4 carries H.264 video with burned pixels, audio, AND
    // the embedded sbtl/tx3g subtitle track.
    let tracks = mp4::read_tracks(&output).expect("simultaneous burned+embedded MP4 reads back");
    let video_track = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert_eq!(video_track.width, VIDEO_WIDTH);
    assert_eq!(video_track.height, VIDEO_HEIGHT);
    assert_eq!(video_track.sizes.len(), VIDEO_FRAMES);
    let audio_track = tracks.iter().find(|t| t.is_audio()).expect("audio track");
    assert!(!audio_track.sizes.is_empty());
    let sub_track = tracks
        .iter()
        .find(|t| t.is_subtitle())
        .expect("embedded subtitle track");

    // Decode frame 25 (t = 1000 ms, when "FIRST CAPTION" is on screen) and
    // verify high-luma burned pixels appear in the bottom caption band compared
    // to frame 0 (t = 0 ms, before any caption is visible).
    let mut mp4_file = fs::File::open(&output).unwrap();
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video_track.avcc_record)
        .expect("burned H.264 decoder initializes");
    let mut bright_frame0 = 0usize;
    let mut bright_frame25 = 0usize;
    for idx in 0..=25 {
        let sample = mp4::read_sample(&mut mp4_file, video_track, idx).unwrap();
        let decoded = decoder.decode_avcc_sample(&sample).unwrap();
        if idx == 0 || idx == 25 {
            let mut count = 0usize;
            for row in 60..decoded.height {
                for col in 0..decoded.width {
                    if decoded.y[row * decoded.width + col] >= 220 {
                        count += 1;
                    }
                }
            }
            if idx == 0 {
                bright_frame0 = count;
            } else {
                bright_frame25 = count;
            }
        }
    }
    assert!(
        bright_frame25 > bright_frame0 + 20,
        "burned MP4 frame at 1000 ms must carry bright burned caption pixels (frame0={bright_frame0}, frame25={bright_frame25})"
    );

    // Verify embedded subtitle samples carry both cues.
    let mut found_first = false;
    let mut found_second = false;
    for idx in 0..sub_track.sizes.len() {
        let sample = mp4::read_sample(&mut mp4_file, sub_track, idx).unwrap();
        if sample.len() >= 2 {
            let len = u16::from_be_bytes([sample[0], sample[1]]) as usize;
            if sample.len() == 2 + len {
                let text = String::from_utf8(sample[2..].to_vec()).unwrap();
                if text == "FIRST CAPTION" {
                    found_first = true;
                }
                if text == "SECOND CAPTION" {
                    found_second = true;
                }
            }
        }
    }
    assert!(
        found_first && found_second,
        "embedded subtitle track must carry both cues"
    );

    // Verify all four requested sidecars were written simultaneously.
    let sidecars = receipt["sidecars"].as_array().expect("sidecar receipts");
    assert_eq!(sidecars.len(), 4);
    for (idx, fmt) in ["srt", "vtt", "ass", "ttml"].iter().enumerate() {
        assert_eq!(sidecars[idx]["format"], json!(fmt));
        let path = PathBuf::from(sidecars[idx]["output"].as_str().unwrap());
        let text = fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("FIRST CAPTION"),
            "{fmt} sidecar missing FIRST CAPTION: {text}"
        );
        assert!(
            text.contains("SECOND CAPTION"),
            "{fmt} sidecar missing SECOND CAPTION: {text}"
        );
        assert_eq!(sidecars[idx]["sha256"], sha256_hex(text.as_bytes()));
    }
}

#[test]
fn burn_mov_with_separate_embedded_mp4_and_comma_sidecars() {
    let dir = scratch("simultaneous-mov-mp4");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let burned_mov = dir.join("burned.mov");
    let embedded_mp4 = dir.join("embedded.mp4");
    let sidecar_dir = dir.join("subs");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": burned_mov.to_str().unwrap(),
            "embedded_output": embedded_mp4.to_str().unwrap(),
            "sidecars": "srt,vtt",
            "sidecar_dir": sidecar_dir.to_str().unwrap(),
        }),
    );
    assert_eq!(receipt["output_format"], json!("mov"));
    assert_eq!(receipt["frames"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["embedded_output"]["subtitle_samples"], json!(2));
    assert!(burned_mov.is_file());
    assert!(embedded_mp4.is_file());
    assert!(sidecar_dir.join("burned.srt").is_file());
    assert!(sidecar_dir.join("burned.vtt").is_file());
}

#[test]
fn inject_with_overwrite_refuses_video_output_collisions_and_stages_safely() {
    let dir = scratch("inject-collision-safety");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let original_bytes = fs::read(&video).unwrap();
    let original_sha = sha256_hex(&original_bytes);

    // 1. Direct video == output with overwrite=true MUST be refused without deleting video.
    let err = refused(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": video.to_str().unwrap(),
            "format": "mp4",
            "overwrite": true,
        }),
    );
    assert!(
        err.contains("same file"),
        "must report path collision: {err}"
    );
    assert_eq!(
        sha256_hex(&fs::read(&video).expect("video input must remain intact")),
        original_sha,
        "direct collision must never delete or modify the input video"
    );

    // 2. Equivalent path with `./` segment and overwrite=true MUST be refused.
    let dot_equiv = dir.join(".").join("recording.mp4");
    let err = refused(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": dot_equiv.to_str().unwrap(),
            "format": "mp4",
            "overwrite": true,
        }),
    );
    assert!(
        err.contains("same file"),
        "must detect ./ equivalent collision: {err}"
    );
    assert_eq!(sha256_hex(&fs::read(&video).unwrap()), original_sha);

    // 3. Symlinked parent directory alias with overwrite=true MUST be refused.
    let alias_dir = dir.join("alias_parent");
    let dir_symlink_created = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path(), &alias_dir).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(dir.path(), &alias_dir).is_ok()
        }
    };
    if dir_symlink_created {
        let alias_video = alias_dir.join("recording.mp4");
        let err = refused(
            dir.path(),
            json!({
                "action": "inject",
                "source": source.to_str().unwrap(),
                "video": video.to_str().unwrap(),
                "output": alias_video.to_str().unwrap(),
                "format": "mp4",
                "overwrite": true,
            }),
        );
        assert!(
            err.contains("same file"),
            "must detect symlinked-parent collision: {err}"
        );
        assert_eq!(sha256_hex(&fs::read(&video).unwrap()), original_sha);
    }

    // 4. Hard link to the same inode with overwrite=true MUST be refused.
    let hard_video = dir.join("hardlink_recording.mp4");
    fs::hard_link(&video, &hard_video).unwrap();
    let err = refused(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": hard_video.to_str().unwrap(),
            "format": "mp4",
            "overwrite": true,
        }),
    );
    assert!(
        err.contains("same file"),
        "must detect hard-link collision: {err}"
    );
    assert_eq!(sha256_hex(&fs::read(&video).unwrap()), original_sha);
    assert_eq!(sha256_hex(&fs::read(&hard_video).unwrap()), original_sha);

    // 5. Failed overwrite to a separate pre-existing destination must leave that
    // destination intact because MP4 output is staged before publication.
    let bogus_video = dir.join("not-a-video.mp4");
    fs::write(&bogus_video, b"not an mp4 container").unwrap();
    let existing_out = dir.join("keep-me.mp4");
    fs::write(&existing_out, b"original-destination-bytes").unwrap();
    let keep_sha = sha256_hex(b"original-destination-bytes");
    let err = refused(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": bogus_video.to_str().unwrap(),
            "output": existing_out.to_str().unwrap(),
            "format": "mp4",
            "overwrite": true,
        }),
    );
    assert!(!err.is_empty());
    assert_eq!(
        sha256_hex(
            &fs::read(&existing_out).expect("existing output must survive failed overwrite")
        ),
        keep_sha,
        "staged MP4 publication must preserve pre-existing output when muxing fails"
    );
}

#[test]
fn live_caption_rpc_session_ingests_cea_packets_and_emits_mp4_and_sidecars() {
    let dir = scratch("live-rpc-session");
    let video = write_recording(dir.path());
    let server = Serve::start_in(dir.path());

    let started = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_start",
            "cea_channel": "cc1",
            "burn_in": true,
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "font_size": 14,
            "position": "bottom",
        }),
    );
    assert_eq!(started["live"]["active"], json!(true));

    // Push live CEA-608 pop-on packets ("WHAT") over RPC.
    let ingested = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_ingest",
            "timestamp_ms": 1030,
            "packets": [
                {"timestamp_ms": 1000, "packet_hex": "14 20"},
                {"timestamp_ms": 1010, "packet_hex": "57 48"},
                {"timestamp_ms": 1020, "packet_hex": "41 54"},
                {"timestamp_ms": 1030, "packet_hex": "14 2F"}
            ]
        }),
    );
    assert_eq!(ingested["ingested"], json!(4));
    let visible = ingested["live"]["visible"].as_array().unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0]["text"], json!("WHAT"));

    // Stop live session and flush simultaneously into embedded MP4 + SRT + VTT.
    let out_mp4 = dir.join("live_embedded.mp4");
    let stopped = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_stop",
            "video": video.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "timestamp_ms": 1800,
        }),
    );
    assert_eq!(stopped["was_active"], json!(true));
    assert_eq!(stopped["cue_count"], json!(1));
    assert_eq!(stopped["embedded_output"]["subtitle_samples"], json!(1));
    assert_eq!(stopped["sidecars"].as_array().unwrap().len(), 2);

    let tracks = mp4::read_tracks(&out_mp4).unwrap();
    assert_eq!(tracks.iter().filter(|t| t.is_subtitle()).count(), 1);
    assert!(fs::read_to_string(dir.join("live_embedded.srt"))
        .unwrap()
        .contains("WHAT"));
    assert!(fs::read_to_string(dir.join("live_embedded.vtt"))
        .unwrap()
        .contains("WHAT"));
}

#[test]
fn inject_with_burn_in_and_sidecars_produces_all_three_simultaneously() {
    let dir = scratch("simultaneous-inject-burn");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let out_mp4 = dir.join("combined.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "inject",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
            "format": "mp4",
            "burn_in": true,
            "sidecars": ["srt", "vtt", "ass", "ttml"],
            "fill_color": "#FFFFFF",
            "position": "bottom",
            "font_size": 14,
            "bitrate_kbps": 800,
        }),
    );
    assert_eq!(receipt["action"], json!("inject"));
    assert_eq!(receipt["output_format"], json!("mp4"));
    assert_eq!(receipt["burned"], json!(true));
    assert_eq!(receipt["embedded_subtitle"], json!(true));
    assert_eq!(receipt["video_samples"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["subtitle_samples"], json!(2));
    assert_eq!(receipt["sidecars"].as_array().unwrap().len(), 4);

    let tracks = mp4::read_tracks(&out_mp4).unwrap();
    assert_eq!(tracks.iter().filter(|t| t.is_video()).count(), 1);
    assert_eq!(tracks.iter().filter(|t| t.is_audio()).count(), 1);
    assert_eq!(tracks.iter().filter(|t| t.is_subtitle()).count(), 1);
    for fmt in ["srt", "vtt", "ass", "ttml"] {
        let content = fs::read_to_string(dir.join(format!("combined.{fmt}"))).unwrap();
        assert!(content.contains("FIRST CAPTION"), "{fmt} missing caption");
    }
}

// ---------------------------------------------------------------------------
// The registry carries the operation's own defaults.
// ---------------------------------------------------------------------------

fn settings_set(dir: &Path, value: &str) -> std::process::Output {
    process(dir)
        .args(["--settings-set", &format!("caption_burn_in={value}")])
        .output()
        .unwrap()
}

fn settings_get(dir: &Path) -> Value {
    let output = process(dir)
        .args(["--settings-get", "caption_burn_in"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the registry reads the setting: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

const SAVED_DEFAULTS: &str =
    "{\"font_size\":40,\"position\":\"top\",\"fill_color\":\"#00FF00\",\"edge_width\":2,\"background_box\":true}";

#[test]
fn the_settings_registry_carries_the_operations_own_defaults() {
    let dir = scratch("registry");
    let source = write_sidecar(dir.path());

    // The registry knows the operation and ships it with empty defaults, so
    // an untouched install answers with the module's own style.
    let untouched = settings_get(dir.path());
    assert_eq!(untouched["value"], json!("{}"));
    let baseline = operation(
        dir.path(),
        json!({"action": "report", "source": source.to_str().unwrap(), "timestamp_ms": 1000}),
    );
    assert_eq!(baseline["style"]["font_size"], json!(28));

    // Saved defaults reach the operation.
    settings_set(dir.path(), SAVED_DEFAULTS);
    let saved = settings_get(dir.path());
    assert_eq!(saved["origin"], json!("user override"));
    let report = operation(
        dir.path(),
        json!({"action": "report", "source": source.to_str().unwrap(), "timestamp_ms": 1000}),
    );
    let style = &report["style"];
    assert_eq!(style["font_size"], json!(40));
    assert_eq!(style["position"], json!("top"));
    assert_eq!(style["fill_color"], json!("#00FF00"));
    assert_eq!(style["edge_width"], json!(2));
    assert_eq!(style["background_box"], json!(true));

    // A request field still outranks the saved default.
    let explicit = operation(
        dir.path(),
        json!({
            "action": "report",
            "source": source.to_str().unwrap(),
            "timestamp_ms": 1000,
            "font_size": 12,
            "position": "middle",
        }),
    );
    assert_eq!(explicit["style"]["font_size"], json!(12));
    assert_eq!(explicit["style"]["position"], json!("middle"));
    assert_eq!(explicit["style"]["fill_color"], json!("#00FF00"));

    // A saved default the operation cannot read is refused where it is saved.
    let bad = settings_set(dir.path(), r#"{"position":"sideways"}"#);
    assert_eq!(bad.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("Unknown position"),
        "the refusal names the field: {}",
        String::from_utf8_lossy(&bad.stderr)
    );
    assert_eq!(settings_get(dir.path())["value"], json!(SAVED_DEFAULTS));
}

#[test]
fn one_shot_cli_live_caption_session_persists_across_processes_and_flushes_real_media() {
    let dir = scratch("cli-live-persist");
    let video = write_recording(dir.path());

    // Process 1: start live caption session via one-shot CLI (no --serve).
    let started = operation(
        dir.path(),
        json!({
            "action": "live_start",
            "cea_channel": "cc1",
            "burn_in": true,
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "font_size": 14,
            "position": "bottom",
        }),
    );
    assert_eq!(started["action"], json!("live_start"));
    assert_eq!(started["live"]["active"], json!(true));
    assert_eq!(started["live"]["persisted"], json!(true));
    assert_eq!(started["live"]["runtime"], json!("persisted"));
    assert_eq!(started["live"]["capture_attached"], json!(false));
    let state_file = PathBuf::from(started["live"]["state_file"].as_str().unwrap());
    assert!(
        state_file.is_file(),
        "persisted live session state must exist on disk"
    );

    // Process 2: check status via shorthand CLI syntax after Process 1 exited.
    let status_out = process(dir.path())
        .args(["--caption-burn-in", "live_status"])
        .output()
        .unwrap();
    assert!(
        status_out.status.success(),
        "live_status shorthand must succeed: {}",
        String::from_utf8_lossy(&status_out.stderr)
    );
    let status: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status["live"]["active"], json!(true));
    assert_eq!(status["live"]["persisted"], json!(true));
    assert_eq!(status["live"]["runtime"], json!("persisted"));
    assert_eq!(status["live"]["packets_ingested"], json!(0));

    // Process 3: ingest first half of a stateful CEA-608 pop-on cue ("LI").
    let ingest1 = operation(
        dir.path(),
        json!({
            "action": "live_ingest",
            "timestamp_ms": 1010,
            "packets": [
                {"timestamp_ms": 1000, "packet_hex": "14 20"},
                {"timestamp_ms": 1010, "packet_hex": "4C 49"}
            ]
        }),
    );
    assert_eq!(ingest1["ingested"], json!(2));
    assert_eq!(ingest1["live"]["packets_ingested"], json!(2));

    // Process 4: ingest second half + EOC ("VE" + 14 2F) in a separate process!
    let ingest2 = operation(
        dir.path(),
        json!({
            "action": "live_ingest",
            "timestamp_ms": 1030,
            "packets": [
                {"timestamp_ms": 1020, "packet_hex": "56 45"},
                {"timestamp_ms": 1030, "packet_hex": "14 2F"}
            ]
        }),
    );
    assert_eq!(ingest2["ingested"], json!(2));
    assert_eq!(ingest2["live"]["packets_ingested"], json!(4));
    let visible = ingest2["live"]["visible"].as_array().unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0]["text"], json!("LIVE"));

    // Process 5: verify a refused live_stop (video == output collision) keeps
    // the persisted live session intact rather than destroying it.
    let err = refused(
        dir.path(),
        json!({
            "action": "live_stop",
            "video": video.to_str().unwrap(),
            "output": video.to_str().unwrap(),
            "embed_subtitle": true,
            "overwrite": true,
        }),
    );
    assert!(
        err.contains("same file"),
        "collision must be refused: {err}"
    );
    let still_active = operation(
        dir.path(),
        json!({"action": "live_status", "timestamp_ms": 1100}),
    );
    assert_eq!(still_active["live"]["active"], json!(true));
    assert_eq!(still_active["live"]["visible"][0]["text"], json!("LIVE"));

    // Process 6: stop the persisted live session and emit real embedded MP4 + sidecars.
    let out_mp4 = dir.join("cli_live_embedded.mp4");
    let stopped = operation(
        dir.path(),
        json!({
            "action": "live_stop",
            "video": video.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "timestamp_ms": 1800,
        }),
    );
    assert_eq!(stopped["was_active"], json!(true));
    assert_eq!(stopped["persisted_cleared"], json!(true));
    assert_eq!(stopped["cue_count"], json!(1));
    assert_eq!(stopped["embedded_output"]["subtitle_samples"], json!(1));
    assert!(
        !state_file.exists(),
        "live_stop must remove persisted session state"
    );

    let tracks = mp4::read_tracks(&out_mp4).unwrap();
    assert_eq!(tracks.iter().filter(|t| t.is_subtitle()).count(), 1);
    assert!(fs::read_to_string(dir.join("cli_live_embedded.srt"))
        .unwrap()
        .contains("LIVE"));
    assert!(fs::read_to_string(dir.join("cli_live_embedded.vtt"))
        .unwrap()
        .contains("LIVE"));

    // Process 7: status is now truthfully inactive.
    let after_stop = operation(dir.path(), json!({"action": "live_status"}));
    assert_eq!(after_stop["live"]["active"], json!(false));
    assert_eq!(after_stop["live"]["persisted"], json!(false));
}

#[test]
fn one_shot_cli_live_commands_route_to_running_serve_runtime_and_explicit_connection() {
    let dir = scratch("cli-live-route");
    let video = write_recording(dir.path());
    let server = Serve::start_in(dir.path());

    // 1. One-shot CLI live_start automatically discovers and routes to the
    //    running --serve runtime in DISC_LIBRARY_DATA.
    let started = operation(
        dir.path(),
        json!({
            "action": "live_start",
            "cea_channel": "cc1",
            "burn_in": true,
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "font_size": 14,
        }),
    );
    assert_eq!(started["routed"], json!(true));
    assert_eq!(started["live"]["active"], json!(true));
    assert_eq!(started["live"]["runtime"], json!("server"));
    assert_eq!(started["live"]["capture_attached"], json!(true));

    // Confirm --serve directly holds the active session started by CLI.
    let rpc_status = server.structured("caption_burn_in", json!({"action": "live_status"}));
    assert_eq!(rpc_status["live"]["active"], json!(true));
    assert_eq!(rpc_status["live"]["runtime"], json!("server"));

    // 2. Explicit connection file routes CLI live_ingest directly to --serve.
    let explicit_conn = dir.join("explicit_runtime.conn");
    fs::write(
        &explicit_conn,
        format!(
            "http://127.0.0.1:{}/mcp\n{}\n",
            server.port,
            server.key.trim()
        ),
    )
    .unwrap();
    let ingested = operation(
        dir.path(),
        json!({
            "action": "live_ingest",
            "connection": explicit_conn.to_str().unwrap(),
            "timestamp_ms": 1030,
            "packets": [
                {"timestamp_ms": 1000, "packet_hex": "14 20"},
                {"timestamp_ms": 1010, "packet_hex": "57 48"},
                {"timestamp_ms": 1020, "packet_hex": "41 54"},
                {"timestamp_ms": 1030, "packet_hex": "14 2F"}
            ]
        }),
    );
    assert_eq!(ingested["routed"], json!(true));
    assert_eq!(ingested["ingested"], json!(4));
    assert_eq!(ingested["live"]["visible"][0]["text"], json!("WHAT"));

    // Verify --serve directly sees the ingested caption.
    let rpc_after = server.structured(
        "caption_burn_in",
        json!({"action": "live_status", "timestamp_ms": 1100}),
    );
    assert_eq!(rpc_after["live"]["packets_ingested"], json!(4));
    assert_eq!(rpc_after["live"]["visible"][0]["text"], json!("WHAT"));

    // 3. Explicit unreachable connection file MUST fail truthfully (never fake success).
    let dead_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_port = dead_listener.local_addr().unwrap().port();
    drop(dead_listener);
    let dead_conn = dir.join("dead.conn");
    fs::write(
        &dead_conn,
        format!("http://127.0.0.1:{dead_port}/mcp\n{}\n", server.key.trim()),
    )
    .unwrap();
    let dead_err = refused(
        dir.path(),
        json!({
            "action": "live_status",
            "connection": dead_conn.to_str().unwrap(),
        }),
    );
    assert!(
        !dead_err.is_empty(),
        "unreachable explicit connection must fail"
    );

    // 4. Stop via one-shot CLI (auto-routed) and verify real media output +
    //    server transitions to inactive.
    let out_mp4 = dir.join("routed_live.mp4");
    let stopped = operation(
        dir.path(),
        json!({
            "action": "live_stop",
            "video": video.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "timestamp_ms": 1800,
        }),
    );
    assert_eq!(stopped["routed"], json!(true));
    assert_eq!(stopped["was_active"], json!(true));
    assert_eq!(stopped["cue_count"], json!(1));
    assert!(out_mp4.is_file());
    assert!(fs::read_to_string(dir.join("routed_live.srt"))
        .unwrap()
        .contains("WHAT"));

    let rpc_final = server.structured("caption_burn_in", json!({"action": "live_status"}));
    assert_eq!(rpc_final["live"]["active"], json!(false));
}

#[test]
fn production_studio_recording_burns_live_captions_through_packet_sink_onto_real_mp4() {
    let dir = scratch("studio-live-burn-mp4");
    let server = Serve::start_in(dir.path());

    // Create a clean dark backdrop scene so burned white captions are unambiguous.
    let scene = server.structured(
        "scene_new",
        json!({"name": "caption_burn_scene", "width": 160, "height": 96}),
    );
    assert!(
        scene.get("error").is_none(),
        "scene_new must succeed: {scene}"
    );

    // Start live caption burn-in session with burn-in + embedded MP4 subtitle + sidecars.
    let started = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_start",
            "cea_channel": "cc1",
            "burn_in": true,
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "fill_color": "#FFFFFF",
            "font_size": 14,
            "position": "bottom",
            "overwrite": true,
        }),
    );
    assert_eq!(started["live"]["active"], json!(true));

    // Ingest a live caption covering the recording window.
    let ingested = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_ingest",
            "timestamp_ms": 0,
            "duration_ms": 30000,
            "text": "LIVE BURN",
        }),
    );
    assert_eq!(ingested["ingested"], json!(1));

    // Start a real Studio recording in --serve, capture real frames through
    // CaptionBurnInPacketSink, and stop.
    let cap_start = server.structured(
        "capture_start",
        json!({"scene": "caption_burn_scene", "name": "live_caption_take"}),
    );
    assert_eq!(
        cap_start["running"],
        json!(true),
        "capture_start must start a real recording: {cap_start}"
    );

    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        let st = server.structured("caption_burn_in", json!({"action": "live_status"}));
        if st["live"]["frames_burned"].as_u64().unwrap_or(0) >= 3 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "Studio recording never burned frames through CaptionBurnInPacketSink: {st}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }

    let cap_stop = server.structured("capture_stop", json!({}));
    assert_eq!(cap_stop["stopped"], json!(true), "capture_stop: {cap_stop}");
    let recorded_path = PathBuf::from(
        cap_stop["output"]
            .as_str()
            .expect("capture_stop must return output path"),
    );
    assert!(
        recorded_path.is_file(),
        "recorded MP4 must exist at {}",
        recorded_path.display()
    );

    // Confirm live_status truthfully recorded burned frames and glyphs.
    let live_after = server.structured("caption_burn_in", json!({"action": "live_status"}));
    assert!(
        live_after["live"]["frames_burned"].as_u64().unwrap_or(0) >= 3,
        "frames_burned must reflect burned recording frames: {live_after}"
    );
    assert!(
        live_after["live"]["glyphs_burned"].as_u64().unwrap_or(0) > 0,
        "glyphs_burned must be positive: {live_after}"
    );

    // Decode the real recorded MP4 from disk and verify burned bright pixels,
    // embedded timed-text subtitle track, and companion sidecars!
    let tracks = mp4::read_tracks(&recorded_path).expect("real recorded MP4 parses");
    let video_track = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("recorded video track");
    assert!(
        !video_track.sizes.is_empty(),
        "recorded video track must carry frames"
    );
    let sub_track = tracks
        .iter()
        .find(|t| t.is_subtitle())
        .expect("CaptionBurnInPacketSink::finish must embed sbtl/tx3g subtitle track");

    let mut file = fs::File::open(&recorded_path).unwrap();
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video_track.avcc_record)
        .expect("recorded H.264 stream decodes");
    let mut max_bright = 0usize;
    for idx in 0..video_track.sizes.len().min(5) {
        let sample = mp4::read_sample(&mut file, video_track, idx).unwrap();
        let decoded = decoder.decode_avcc_sample(&sample).unwrap();
        let mut bright = 0usize;
        for row in (decoded.height * 5 / 8)..decoded.height {
            for col in 0..decoded.width {
                if decoded.y[row * decoded.width + col] >= 200 {
                    bright += 1;
                }
            }
        }
        max_bright = max_bright.max(bright);
    }
    assert!(
        max_bright > 20,
        "real recorded MP4 frames must carry burned-in bright caption pixels (max_bright={max_bright})"
    );

    let mut found_sub = false;
    for idx in 0..sub_track.sizes.len() {
        let sample = mp4::read_sample(&mut file, sub_track, idx).unwrap();
        if sample.len() >= 2 {
            let len = u16::from_be_bytes([sample[0], sample[1]]) as usize;
            if sample.len() == 2 + len {
                let text = String::from_utf8(sample[2..].to_vec()).unwrap();
                if text.contains("LIVE BURN") {
                    found_sub = true;
                }
            }
        }
    }
    assert!(
        found_sub,
        "recorded MP4 subtitle track must carry LIVE BURN"
    );

    let srt_path = recorded_path.with_extension("srt");
    let vtt_path = recorded_path.with_extension("vtt");
    assert!(fs::read_to_string(&srt_path).unwrap().contains("LIVE BURN"));
    assert!(fs::read_to_string(&vtt_path).unwrap().contains("LIVE BURN"));

    // Cleanly stop the live caption session.
    let stopped = server.structured("caption_burn_in", json!({"action": "live_stop"}));
    assert_eq!(stopped["was_active"], json!(true));
}

#[test]
fn burning_into_mp4_honors_low_requested_bitrate_without_silent_floor() {
    let dir = scratch("low-bitrate-mp4-burn");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let output_low = dir.join("burned_24kbps.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": output_low.to_str().unwrap(),
            "fill_color": "#FFFFFF",
            "position": "bottom",
            "font_size": 14,
            "bitrate_kbps": 24,
        }),
    );
    assert_eq!(receipt["action"], json!("burn"));
    assert_eq!(receipt["output_format"], json!("mp4"));
    assert_eq!(receipt["burned"], json!(true));
    assert_eq!(receipt["video_samples"], json!(VIDEO_FRAMES as u64));
    assert_eq!(
        receipt["sha256"],
        sha256_hex(&fs::read(&output_low).unwrap())
    );

    let tracks = mp4::read_tracks(&output_low).expect("low-bitrate burned MP4 reads back");
    let video_track = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert_eq!(video_track.width, VIDEO_WIDTH);
    assert_eq!(video_track.height, VIDEO_HEIGHT);
    assert_eq!(video_track.sizes.len(), VIDEO_FRAMES);
    assert!(
        tracks.iter().any(|t| t.is_audio()),
        "low-bitrate burned MP4 preserves source audio track"
    );

    let mut mp4_file = fs::File::open(&output_low).unwrap();
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video_track.avcc_record)
        .expect("low-bitrate burned H.264 decoder initializes");
    let mut bright_frame0 = 0usize;
    let mut bright_frame25 = 0usize;
    for idx in 0..=25 {
        let sample = mp4::read_sample(&mut mp4_file, video_track, idx).unwrap();
        let decoded = decoder.decode_avcc_sample(&sample).unwrap();
        if idx == 0 || idx == 25 {
            let mut count = 0usize;
            for row in 60..decoded.height {
                for col in 0..decoded.width {
                    if decoded.y[row * decoded.width + col] >= 180 {
                        count += 1;
                    }
                }
            }
            if idx == 0 {
                bright_frame0 = count;
            } else {
                bright_frame25 = count;
            }
        }
    }
    assert!(
        bright_frame25 > bright_frame0 + 10,
        "low-bitrate burned MP4 frame at 1000 ms must carry burned caption pixels (frame0={bright_frame0}, frame25={bright_frame25})"
    );
}

#[test]
fn analysis_decodes_burned_h264_mp4_and_av1_mp4_through_hardware_decode() {
    let dir = scratch("analysis-hw-decode-av1");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());
    let burned = dir.join("burned_for_analysis.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": burned.to_str().unwrap(),
            "fill_color": "#FFFFFF",
            "position": "bottom",
            "font_size": 14,
        }),
    );
    assert_eq!(receipt["action"], json!("burn"));
    assert_eq!(receipt["burned"], json!(true));
    assert_eq!(
        analysis::count_decoded_frames(&burned).expect("analysis counts burned H.264 frames"),
        VIDEO_FRAMES as u64
    );
    let decoded_h264 = analysis::decode_video(&burned).expect("analysis decodes burned H.264 MP4");
    assert_eq!(decoded_h264.frames.len(), VIDEO_FRAMES);
    assert_eq!(
        (decoded_h264.width, decoded_h264.height),
        (VIDEO_WIDTH as usize, VIDEO_HEIGHT as usize)
    );
    let bright_in_caption_band = |frame: &h264::DecodedYuvFrame| -> usize {
        let mut count = 0usize;
        for row in 60..frame.height {
            for col in 0..frame.width {
                if frame.y[row * frame.width + col] >= 180 {
                    count += 1;
                }
            }
        }
        count
    };
    let bright0 = bright_in_caption_band(&decoded_h264.frames[0]);
    let bright25 = bright_in_caption_band(&decoded_h264.frames[25]);
    assert!(
        bright25 > bright0 + 10,
        "analysis-decoded burned H.264 frame at 1000 ms must carry caption pixels (frame0={bright0}, frame25={bright25})"
    );

    // Exercise the AV1 analysis and hardware_decode path on a real AV1 MP4.
    let (w, h) = (64usize, 64usize);
    let mut enc = av1::RealAv1Encoder::new(w, h, 30, 18, 0);
    let y0 = vec![144u8; w * h];
    let u0 = vec![112u8; (w / 2) * (h / 2)];
    let v0 = vec![148u8; (w / 2) * (h / 2)];
    let y1 = vec![96u8; w * h];
    let u1 = vec![140u8; (w / 2) * (h / 2)];
    let v1 = vec![104u8; (w / 2) * (h / 2)];
    let tu0 = enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF).unwrap();
    let tu1 = enc.encode_yuv420p(&y1, &u1, &v1, false, true, 1).unwrap();
    let av1_mp4 = dir.join("av1_analysis_check.mp4");
    let mut writer = mp4::Mp4Writer::create(
        &av1_mp4,
        w as u32,
        h as u32,
        30,
        &types::MediaTags::default(),
        &[],
    )
    .expect("create av01 MP4");
    writer.set_video_codec(*b"av01", *b"av1C", enc.av1c_record());
    writer
        .write_video_sample(&tu0, true)
        .expect("write av01 keyframe");
    writer
        .write_video_sample(&tu1, false)
        .expect("write av01 inter");
    writer.finish().expect("finish av01 MP4");

    assert_eq!(
        analysis::count_decoded_frames(&av1_mp4).expect("analysis counts AV1 frames"),
        2
    );
    let decoded_av1 = analysis::decode_video(&av1_mp4).expect("analysis decodes AV1 MP4");
    assert_eq!(decoded_av1.frames.len(), 2);
    assert_eq!((decoded_av1.width, decoded_av1.height), (w, h));
    assert!((f64::from(decoded_av1.frames[0].y[0]) - 144.0).abs() < 4.0);
    assert!((f64::from(decoded_av1.frames[1].y[0]) - 96.0).abs() < 4.0);
}

/// Build one real H.264 Annex-B SEI NAL carrying ITU-T T.35 ATSC A/53 GA94
/// `cc_data()` triplets.
fn build_annexb_ga94_sei_hex(triplets: &[[u8; 3]]) -> String {
    let mut payload = Vec::with_capacity(10 + triplets.len() * 3);
    payload.push(0xB5); // ITU-T T.35 USA country code
    payload.extend_from_slice(&[0x00, 0x31]); // ATSC provider code
    payload.extend_from_slice(b"GA94");
    payload.push(0x03); // cc_data user_data_type_code
    payload.push(0x40 | (triplets.len() as u8 & 0x1F)); // process_cc_data_flag=1 | cc_count
    payload.push(0xFF); // em_data
    for t in triplets {
        payload.extend_from_slice(t);
    }
    payload.push(0xFF); // marker_bits

    let mut rbsp = Vec::with_capacity(payload.len() + 8);
    rbsp.push(0x04); // SEI user_data_registered_itu_t_t35
    let mut remaining = payload.len();
    while remaining >= 0xFF {
        rbsp.push(0xFF);
        remaining -= 0xFF;
    }
    rbsp.push(remaining as u8);
    rbsp.extend_from_slice(&payload);
    rbsp.push(0x80); // rbsp_trailing_bits

    // Insert H.264 emulation prevention bytes (00 00 00..03 -> 00 00 03 xx).
    let mut nal = vec![0x00, 0x00, 0x00, 0x01, 0x06];
    let mut zeros = 0u8;
    for byte in rbsp {
        if zeros == 2 && byte <= 0x03 {
            nal.push(0x03);
            zeros = 0;
        }
        nal.push(byte);
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
    }
    let mut hex = String::with_capacity(nal.len() * 2);
    for b in nal {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02X}");
    }
    hex
}

#[test]
fn live_persisted_sei_stream_compacts_incrementally_and_survives_concurrent_rpc_burn_in() {
    let dir = scratch("live-sei-incremental-e2e");
    let video = write_recording(dir.path());
    let server = Serve::start_in(dir.path());

    let started = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_start",
            "cea_channel": "cc1",
            "burn_in": true,
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "font_size": 14,
            "position": "bottom",
        }),
    );
    assert_eq!(started["live"]["active"], json!(true));

    // Send sustained real H.264 Annex-B ATSC A/53 GA94 SEI NALs over RPC,
    // including a mid-cue split across separate RPC calls and compaction.
    let padding_sei = build_annexb_ga94_sei_hex(&[[0xFC, 0x80, 0x80], [0xFC, 0x80, 0x80]]);
    for i in 0u64..60 {
        let res = server.structured(
            "caption_burn_in",
            json!({
                "action": "live_ingest",
                "timestamp_ms": 100 + i * 10,
                "sei_hex": padding_sei,
            }),
        );
        assert_eq!(res["ingested"], json!(1));
    }

    // Split a real CEA-608 pop-on cue ("SYNC") across two separate SEI calls.
    let part1_sei = build_annexb_ga94_sei_hex(&[[0xFC, 0x14, 0x20], [0xFC, 0x53, 0x59]]);
    let part2_sei = build_annexb_ga94_sei_hex(&[[0xFC, 0x4E, 0x43], [0xFC, 0x14, 0x2F]]);
    let r1 = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_ingest",
            "timestamp_ms": 1_000,
            "sei_hex": part1_sei,
        }),
    );
    assert_eq!(r1["ingested"], json!(1));
    let r2 = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_ingest",
            "timestamp_ms": 1_030,
            "sei_hex": part2_sei,
        }),
    );
    assert_eq!(r2["ingested"], json!(1));
    assert_eq!(r2["live"]["visible"][0]["text"], json!("SYNC"));

    // Verify on-disk checkpoint + journal stay compact (no raw full-history log).
    let state_bytes = fs::read(dir.join("live_caption_session.json")).unwrap();
    let journal_len = fs::metadata(dir.join("live_caption_session.journal"))
        .map(|m| m.len())
        .unwrap_or(0);
    assert!(
        state_bytes.len() as u64 + journal_len < 16_384,
        "persisted SEI state + journal must remain compact (state={}, journal={journal_len})",
        state_bytes.len()
    );
    let state_json: Value = serde_json::from_slice(&state_bytes).unwrap();
    assert!(
        state_json["checkpoint_seq"].as_u64().unwrap_or(0) >= 2,
        "sustained SEI stream must trigger geometric checkpoint compaction: {state_json}"
    );
    assert!(
        state_json.get("decoder_state").is_some(),
        "checkpoint must persist lossless decoder_state instead of raw ingest_log"
    );
    assert!(
        state_json.get("ingest_log").is_none(),
        "new checkpoints must not write an unbounded raw ingest_log"
    );

    let out_mp4 = dir.join("live_sei_embedded.mp4");
    let stopped = server.structured(
        "caption_burn_in",
        json!({
            "action": "live_stop",
            "video": video.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
            "embed_subtitle": true,
            "sidecars": ["srt", "vtt"],
            "timestamp_ms": 1_800,
        }),
    );
    assert_eq!(stopped["was_active"], json!(true));
    assert_eq!(stopped["cue_count"], json!(1));
    assert!(fs::read_to_string(dir.join("live_sei_embedded.srt"))
        .unwrap()
        .contains("SYNC"));
    assert!(fs::read_to_string(dir.join("live_sei_embedded.vtt"))
        .unwrap()
        .contains("SYNC"));
    let tracks = mp4::read_tracks(&out_mp4).unwrap();
    assert_eq!(tracks.iter().filter(|t| t.is_subtitle()).count(), 1);
    assert!(!dir.join("live_caption_session.json").exists());
    assert!(!dir.join("live_caption_session.journal").exists());
    assert!(!dir.join("live_caption_session.meta").exists());
}

#[test]
fn burn_cli_and_rpc_honor_runtime_gop_rate_control_and_quality_with_scoped_refusal() {
    let dir = scratch("runtime-gop-cli-rpc");
    let source = write_sidecar(dir.path());
    let video = write_recording(dir.path());

    // 1. CLI ordinary burn with runtime-configured gop=10, rate_control=cqp, quality=24.
    let out_cli = dir.join("burned_gop10.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": out_cli.to_str().unwrap(),
            "gop": 10,
            "rate_control": "cqp",
            "quality": 24,
            "workers": 2,
        }),
    );
    assert_eq!(receipt["output_format"], json!("mp4"));
    assert_eq!(receipt["codec"], json!("h264"));
    assert_eq!(receipt["bit_depth"], json!(8));
    assert_eq!(receipt["gop"], json!(10));
    assert_eq!(receipt["rate_control"], json!("cqp"));
    assert_eq!(receipt["quality"], json!(24));
    assert_eq!(receipt["workers"], json!(2));

    let tracks = mp4::read_tracks(&out_cli).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(v.sizes.len(), VIDEO_FRAMES);
    assert_eq!(
        v.sync_samples,
        vec![1, 11, 21, 31, 41],
        "CLI gop=10 must produce exact 10-frame keyframe cadence across 50 frames"
    );

    // 2. Scoped failure: out-of-range quality refuses locally without disturbing subsequent runs.
    let out_bad = dir.join("bad_quality.mp4");
    let err = refused(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": out_bad.to_str().unwrap(),
            "quality": 99,
        }),
    );
    assert!(
        err.contains("quality") && err.contains("51"),
        "out-of-range quality must produce a clear scoped error: {err}"
    );
    assert!(!out_bad.exists(), "refused burn must leave no output file");

    // 3. RPC ordinary burn with gop=5 succeeds cleanly right after scoped failure.
    let server = Serve::start_in(dir.path());
    let out_rpc = dir.join("rpc_gop5.mp4");
    let rpc_resp = server.structured(
        "caption_burn_in",
        json!({
            "action": "burn",
            "source": source.to_str().unwrap(),
            "video": video.to_str().unwrap(),
            "output": out_rpc.to_str().unwrap(),
            "gop": 5,
            "rate_control": "crf",
            "quality": 22,
            "bitrate_kbps": 900,
        }),
    );
    assert_eq!(rpc_resp["gop"], json!(5));
    assert_eq!(rpc_resp["rate_control"], json!("crf"));
    assert_eq!(rpc_resp["quality"], json!(22));
    assert_eq!(rpc_resp["bitrate_kbps"], json!(900));
    let tracks_rpc = mp4::read_tracks(&out_rpc).unwrap();
    let v_rpc = tracks_rpc.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        v_rpc.sync_samples,
        vec![1, 6, 11, 16, 21, 26, 31, 36, 41, 46],
        "RPC gop=5 must produce exact 5-frame keyframe cadence"
    );
}
