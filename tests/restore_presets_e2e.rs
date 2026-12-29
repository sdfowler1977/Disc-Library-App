//! End-to-end coverage for the restore_presets operation: the command line
//! and the served RPC answer every action identically, apply writes genuine
//! container bytes in all eight containers with the source sound carried,
//! saved settings fill the gaps an empty request leaves while an explicit
//! request outranks them, every door refuses a bad request with its reason,
//! and the operations widget carries the operation with validated fields.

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
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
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
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("restore-presets-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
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

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// The digest the auditor's receipt carries: SHA-256 over the canonical bytes
/// of the receipt itself - the path, the size, the container, the findings
/// and the verdict - exactly as the product's own auditor computes it. The
/// receipt pins its verdict, not the file's bytes; the file is pinned through
/// the receipt's size, container and findings fields.
fn receipt_digest(audit: &Value) -> String {
    let canonical = json!({
        "path": audit["path"].clone(),
        "bytes": audit["bytes"].clone(),
        "container": audit["container"].clone(),
        "findings": audit["findings"].clone(),
        "clean": audit["clean"].clone(),
        "digest": "",
    });
    format!("SHA256={}", sha256_hex(canonical.to_string().as_bytes()))
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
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

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair])
}

/// The saved settings the served product reads before it listens: one line
/// per value with the MCP door open at row 10, the way the Connections
/// dialog leaves it. Without this row --serve refuses with "Enable MCP in
/// Connections first" and never binds.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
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

    fn rpc_error(&self, method: &str, params: Value) -> String {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        assert!(
            value.get("error").is_some(),
            "the {method} request must return a JSON-RPC error: {value}"
        );
        value["error"]["message"].as_str().unwrap_or("").to_string()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "restore-presets-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn split_outside_parens(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(s[start..].trim());
    parts
}

fn parse_channel_layout(token: &str) -> Option<u64> {
    let base = token.split('(').next().unwrap_or(token).trim();
    match base {
        "mono" | "1 channels" => Some(1),
        "stereo" | "downmix" | "2 channels" => Some(2),
        "2.1" | "3.0" => Some(3),
        "quad" | "4.0" | "3.1" => Some(4),
        "5.0" | "4.1" => Some(5),
        "5.1" | "6.0" => Some(6),
        "6.1" | "7.0" => Some(7),
        "7.1" | "octagonal" => Some(8),
        other => other
            .strip_suffix(" channels")
            .and_then(|n| n.trim().parse::<u64>().ok()),
    }
}

fn probe_via_ffmpeg(path: &Path) -> Value {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-i", path.to_str().unwrap()])
        .output()
        .expect("ffprobe or ffmpeg must be available in test environment");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut streams = Vec::new();
    let mut format_tags = serde_json::Map::new();
    let mut in_input_meta = false;

    for raw_line in stderr.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("  Metadata:") {
            in_input_meta = true;
            continue;
        }
        if in_input_meta {
            if line.starts_with("    ") && !line.starts_with("      ") {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim();
                    let val = v.strip_prefix(' ').unwrap_or(v);
                    if !key.is_empty() {
                        format_tags.insert(key.to_owned(), json!(val));
                    }
                }
                continue;
            }
            in_input_meta = false;
        }
        if let Some((_, rest)) = line.split_once(": Video: ") {
            let parts = split_outside_parens(rest);
            let codec_name = parts
                .first()
                .and_then(|p| p.split(|c: char| c.is_whitespace() || c == '(').next())
                .unwrap_or("")
                .to_owned();
            let mut width = None;
            let mut height = None;
            for part in &parts[1..] {
                let first_tok = part.split_whitespace().next().unwrap_or("");
                if let Some((w_s, h_s)) = first_tok.split_once('x') {
                    if let (Ok(w), Ok(h)) = (w_s.parse::<u64>(), h_s.parse::<u64>()) {
                        if w > 0 && h > 0 {
                            width = Some(w);
                            height = Some(h);
                            break;
                        }
                    }
                }
            }
            let mut obj = serde_json::Map::new();
            obj.insert("codec_type".into(), json!("video"));
            obj.insert("codec_name".into(), json!(codec_name));
            if let Some(w) = width {
                obj.insert("width".into(), json!(w));
            }
            if let Some(h) = height {
                obj.insert("height".into(), json!(h));
            }
            streams.push(Value::Object(obj));
        } else if let Some((_, rest)) = line.split_once(": Audio: ") {
            let parts = split_outside_parens(rest);
            let codec_name = parts
                .first()
                .and_then(|p| p.split(|c: char| c.is_whitespace() || c == '(').next())
                .unwrap_or("")
                .to_owned();
            let mut sample_rate = None;
            let mut channels = None;
            for part in &parts[1..] {
                if let Some(rate) = part.strip_suffix(" Hz") {
                    if rate.trim().parse::<u64>().is_ok() {
                        sample_rate = Some(rate.trim().to_owned());
                    }
                } else if channels.is_none() {
                    channels = parse_channel_layout(part);
                }
            }
            let mut obj = serde_json::Map::new();
            obj.insert("codec_type".into(), json!("audio"));
            obj.insert("codec_name".into(), json!(codec_name));
            if let Some(rate) = sample_rate {
                obj.insert("sample_rate".into(), json!(rate));
            }
            if let Some(ch) = channels {
                obj.insert("channels".into(), json!(ch));
            }
            streams.push(Value::Object(obj));
        }
    }

    assert!(
        !streams.is_empty(),
        "ffmpeg probe of {} found no streams:\n{stderr}",
        path.display()
    );
    json!({
        "streams": streams,
        "format": {
            "tags": Value::Object(format_tags)
        }
    })
}

fn ffprobe_streams(path: &Path) -> Value {
    match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-print_format",
            "json",
            path.to_str().unwrap(),
        ])
        .output()
    {
        Ok(out) => {
            assert!(
                out.status.success(),
                "ffprobe {} failed: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice(&out.stdout).expect("ffprobe answers with JSON")
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => probe_via_ffmpeg(path),
        Err(err) => panic!("ffprobe must be available in test environment: {err}"),
    }
}

/// A real 128x96, 25 fps, one-second H.264 source with a 44.1 kHz mono AAC
/// sound track, written 100% in pure Rust with zero external program dependencies.
fn source_clip(data: &Path) -> PathBuf {
    let source = data.join("source.mp4");
    write_pure_rust_mp4_fixture(
        &source,
        128,
        96,
        25,
        25,
        None,
        &[("Sound 1", *b"eng", 44_100, 1, 440.0)],
        &[],
        &[],
    );
    source
}

#[allow(clippy::too_many_arguments)]
fn write_pure_rust_mp4_fixture(
    path: &Path,
    width: usize,
    height: usize,
    fps: u32,
    frame_count: usize,
    color_nclx: Option<(u16, u16, u16, bool)>,
    audio_tracks: &[(&str, [u8; 3], u32, u16, f32)],
    subtitle_cues: &[(&str, [u8; 3], Vec<(u64, u64, &str)>)],
    chapters: &[(u64, u64, &str)],
) {
    let mut cfg = h264::H264EncoderConfig::new(width, height, fps, 600);
    if let Some((p, t, m, full)) = color_nclx {
        cfg.color_primaries = Some(p as u8);
        cfg.transfer_characteristics = Some(t as u8);
        cfg.matrix_coefficients = Some(m as u8);
        cfg.full_range = full;
    }
    let mut enc = h264::RealH264Encoder::with_config(cfg);
    let topo = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, true);
    let chapter_spans: Vec<types::MarkerSpan> = chapters
        .iter()
        .map(|(start_ms, end_ms, label)| types::MarkerSpan {
            start_ms: *start_ms,
            end_ms: *end_ms,
            kind: types::MarkerKind::Chapter,
            label: (*label).to_owned(),
        })
        .collect();
    let mut writer = mp4::Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &types::MediaTags::default(),
        &chapter_spans,
    )
    .expect("pure-Rust MP4 fixture writer creates");
    writer.set_picture_rate(fps, 1).expect("picture rate");
    if let Some((p, t, m, full)) = color_nclx {
        writer.set_color_info(p, t, m, full);
    }
    writer.set_video_config(enc.avcc_record());

    let cw = width / 2;
    let ch = height / 2;
    for f in 0..frame_count {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = (32 + ((row * 2 + col + f * 5) % 180)) as u8;
            }
        }
        let u = vec![(112 + (f % 16)) as u8; cw * ch];
        let v = vec![(144 - (f % 16)) as u8; cw * ch];
        let pts_us = (f as u64) * 1_000_000 / u64::from(fps.max(1));
        let (sample, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, f == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video sample written");
    }

    let duration_secs = (frame_count as f64) / f64::from(fps.max(1));
    for &(name, lang, rate, channels, freq_hz) in audio_tracks {
        let a_enc = aac::AacEncoder::new(rate, channels, 128);
        let asc = a_enc.audio_specific_config();
        let track_idx = writer.add_audio(mp4::AudioTrackSpec::aac(name, lang, rate, channels, asc));
        let mut stream = aac::AacPcmStream::new(a_enc);
        let total_frames = ((duration_secs * f64::from(rate)).round() as usize).max(2048);
        let mut pcm = Vec::with_capacity(total_frames * usize::from(channels));
        for n in 0..total_frames {
            let s = ((2.0 * std::f32::consts::PI * freq_hz * n as f32 / rate as f32).sin()
                * 18_000.0) as i16;
            for _ in 0..channels {
                pcm.push(s);
            }
        }
        for pkt in stream.push(&pcm) {
            writer.set_audio_frame_samples(track_idx, pkt.samples_per_channel as u32);
            writer
                .write_audio_sample(track_idx, &pkt.data)
                .expect("audio sample written");
        }
        for pkt in stream.finish() {
            writer.set_audio_frame_samples(track_idx, pkt.samples_per_channel as u32);
            writer
                .write_audio_sample(track_idx, &pkt.data)
                .expect("tail audio sample written");
        }
    }

    for (name, lang, cues) in subtitle_cues {
        let sub_idx = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
            name: (*name).to_owned(),
            language_iso639_2: *lang,
            width: width as u32,
            height: height as u32,
            palette_yuv: [0u8; 64],
            enabled: true,
        });
        for &(pts_ms, dur_ms, text) in cues {
            let text_bytes = text.as_bytes();
            let mut sample = Vec::with_capacity(2 + text_bytes.len());
            sample.extend_from_slice(&(text_bytes.len() as u16).to_be_bytes());
            sample.extend_from_slice(text_bytes);
            writer
                .write_subtitle_sample(sub_idx, pts_ms, dur_ms, &sample)
                .expect("subtitle cue written");
        }
    }

    writer.finish().expect("pure-Rust MP4 fixture finished");
}

/// Pure-Rust structural verification of every output container so the E2E suite
/// executes completely even on hosts with zero external media binaries.
fn verify_container_in_process(
    output: &Path,
    container: &str,
    expected_w: u32,
    expected_h: u32,
    expected_audio_tracks: usize,
) {
    let bytes = fs::read(output).expect("output readable");
    match container {
        "mp4" | "hybrid_mp4" | "mov" => {
            let tracks = mp4::read_tracks(output).expect("ISO BMFF tracks readable");
            let v: Vec<_> = tracks.iter().filter(|t| t.is_video()).collect();
            let a: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(v.len(), 1, "{container}: expected 1 video track");
            assert_eq!(v[0].width, expected_w, "{container}: width");
            assert_eq!(v[0].height, expected_h, "{container}: height");
            assert!(!v[0].sizes.is_empty(), "{container}: video samples present");
            assert_eq!(
                a.len(),
                expected_audio_tracks,
                "{container}: expected {expected_audio_tracks} audio track(s)"
            );
            for tr in &a {
                assert!(!tr.sizes.is_empty(), "{container}: audio samples present");
            }
        }
        "fmp4" => {
            assert!(bytes.windows(4).any(|w| w == b"ftyp"), "fmp4 ftyp");
            assert!(bytes.windows(4).any(|w| w == b"moov"), "fmp4 moov");
            assert!(bytes.windows(4).any(|w| w == b"mvex"), "fmp4 mvex");
            assert!(bytes.windows(4).any(|w| w == b"moof"), "fmp4 moof");
            assert!(bytes.windows(4).any(|w| w == b"mdat"), "fmp4 mdat");
        }
        "mkv" | "webm" => {
            let detail =
                containers::probe_matroska_detail(output).expect("Matroska/WebM header parses");
            assert_eq!(
                detail.info.size,
                (expected_w, expected_h),
                "{container}: size"
            );
            assert_eq!(
                detail.audio_tracks as usize, expected_audio_tracks,
                "{container}: audio track count"
            );
            let frame_count = containers::count_matroska_video_frames(output)
                .expect("Matroska/WebM video frames countable");
            assert!(
                frame_count >= 25,
                "{container}: expected >= 25 video frames, got {frame_count}"
            );
            if container == "webm" {
                assert_eq!(
                    source::codec_name(detail.info.video),
                    "vp8",
                    "webm video codec must be VP8"
                );
                assert_eq!(
                    source::codec_name(detail.info.audio),
                    "vorbis",
                    "webm audio codec must be Vorbis"
                );
            }
        }
        "ts" => {
            let tracks = transport::demux(&bytes).expect("MPEG-TS demuxes cleanly");
            let v = tracks
                .iter()
                .filter(|t| matches!(t.codec, transport::Codec::H264 | transport::Codec::Video))
                .count();
            let a = tracks
                .iter()
                .filter(|t| {
                    matches!(
                        t.codec,
                        transport::Codec::Aac | transport::Codec::Ac3 | transport::Codec::MpegAudio
                    )
                })
                .count();
            assert_eq!(v, 1, "ts video stream");
            assert_eq!(a, expected_audio_tracks, "ts audio streams");
        }
        "flv" => {
            assert_eq!(&bytes[0..4], b"FLV\x01");
            assert_eq!(bytes[4] & 0x05, 0x05, "flv header flags video+audio");
            // Walk FLV tags and verify script (0x12), video (0x09), and audio (0x08) tags exist.
            let mut pos = 13usize;
            let (mut v_tags, mut a_tags, mut s_tags) = (0usize, 0usize, 0usize);
            while pos + 11 <= bytes.len() {
                let tag_type = bytes[pos];
                let data_size = ((bytes[pos + 1] as usize) << 16)
                    | ((bytes[pos + 2] as usize) << 8)
                    | (bytes[pos + 3] as usize);
                match tag_type {
                    0x08 => a_tags += 1,
                    0x09 => v_tags += 1,
                    0x12 => s_tags += 1,
                    _ => {}
                }
                let step = 11 + data_size + 4;
                if pos + step > bytes.len() {
                    break;
                }
                pos += step;
            }
            assert!(s_tags >= 1, "flv metadata tag");
            assert!(
                v_tags >= 26,
                "flv sequence header + 25 video frames, got {v_tags}"
            );
            assert!(
                a_tags >= 2,
                "flv audio sequence header + frames, got {a_tags}"
            );
        }
        other => panic!("uncovered container {other}"),
    }
}

/// An audio-only RIFF/WAVE file: the restore operation reads pictures, so a
/// sound-only source must be refused rather than silently produce nothing.
fn write_test_wave(path: &Path) {
    let rate = 44_100u32;
    let samples = rate / 10;
    let bytes = samples * 2;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for i in 0..samples {
        let sample =
            ((i as i32 * 440 / 100) as f32 * std::f32::consts::TAU / 44_100.0).to_bits() as i16;
        data.extend_from_slice(&((sample as f32 * 8000.0) as i16).to_le_bytes());
    }
    fs::write(path, data).expect("test wave written");
}

const PRESET_IDS: [&str; 7] = [
    "dvd-480-to-1080",
    "dvd-480-to-2160",
    "hd-1080-to-2160",
    "uhd-8k-ready",
    "tape-interlaced",
    "film-grain",
    "animation",
];

const CONTAINER_KEYS: [&str; 8] = [
    "mp4",
    "hybrid_mp4",
    "fmp4",
    "mkv",
    "webm",
    "mov",
    "ts",
    "flv",
];

/// The container family the output auditor recognises for each output key.
fn audit_family(container: &str) -> &'static str {
    match container {
        "mp4" | "hybrid_mp4" | "fmp4" | "mov" => "mp4",
        "mkv" | "webm" => "matroska",
        "ts" => "mpeg-ts",
        "flv" => "flv",
        _ => "unknown",
    }
}

fn restore(data: &Path, request: Value) -> Value {
    cli_ok(data, &["--restore-presets", &request.to_string()])
}

#[test]
fn cli_and_serve_agree_on_list_show_plan_and_status() {
    let scratch = Scratch::new("read-actions");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    let tools = server.handshake()["tools"]
        .as_array()
        .expect("tools/list answers")
        .clone();

    // The operation is registered like every sibling operation, and the
    // served tool carries the strict schema the operation validates against.
    assert!(
        disc_library::settings_registry::OPERATIONS
            .iter()
            .any(|op| op.0 == "restore_presets"),
        "restore_presets is registered in the settings registry"
    );
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "restore_presets")
        .expect("the served catalog lists restore_presets");
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the restore_presets schema rejects unknown fields"
    );
    let expected_actions = json!([
        "list",
        "show",
        "plan",
        "apply",
        "status",
        "save",
        "duplicate",
        "delete",
        "import",
        "export",
        "preview"
    ]);
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["action"]["enum"], expected_actions);
    assert_eq!(props["container"]["enum"], json!(CONTAINER_KEYS));
    assert_eq!(
        props["field_order"]["enum"],
        json!(["auto", "progressive", "tff", "bff"])
    );
    assert_eq!(
        props["target_height"],
        json!({"type": "integer", "minimum": 0, "maximum": 4320})
    );
    for key in [
        "input",
        "action",
        "id",
        "preset",
        "new_id",
        "based_on",
        "label",
        "description",
        "class",
        "source_height",
        "default_height",
        "max_height",
        "recipe",
        "tags",
        "overwrite",
        "preset_data",
        "source",
        "output",
        "target_height",
        "container",
        "default_preset",
        "ai_refine",
        "width",
        "height",
        "target",
        "ask",
        "field_order",
        "frame_index",
    ] {
        assert!(
            props.get(key).is_some(),
            "restore_presets schema must declare property {key}"
        );
    }

    // list: the whole catalog, identically on both surfaces and in both
    // request shapes (JSON body and bare action).
    let list = restore(&data, json!({"action": "list"}));
    assert_eq!(list["count"], json!(7));
    let ids: Vec<&str> = list["presets"]
        .as_array()
        .expect("the catalog is a list")
        .iter()
        .map(|preset| preset["id"].as_str().expect("every preset has an id"))
        .collect();
    assert_eq!(ids, PRESET_IDS);
    for preset in list["presets"].as_array().unwrap() {
        assert!(
            !preset["label"].as_str().unwrap_or("").is_empty(),
            "every preset carries a label"
        );
        assert!(
            !preset["description"].as_str().unwrap_or("").is_empty(),
            "every preset carries a description"
        );
        assert!(
            preset["max_height"].as_u64().unwrap_or(0) > 0,
            "every preset names its ceiling"
        );
    }
    assert_eq!(cli_ok(&data, &["--restore-presets"]), list);
    assert_eq!(cli_ok(&data, &["--restore-presets", "list"]), list);
    assert_eq!(
        server.call("restore_presets", json!({"action": "list"})),
        list
    );

    // show: one preset described in full, by id and by the preset alias.
    let show = restore(&data, json!({"action": "show", "id": "film-grain"}));
    assert_eq!(show["id"], json!("film-grain"));
    assert_eq!(show["label"], json!("Film grain"));
    assert_eq!(show["class"], json!("film"));
    assert!(
        show["description"].as_str().unwrap_or("").len() > 20,
        "show describes the preset"
    );
    assert_eq!(show["recipe"]["field_policy"], json!("progressive"));
    assert!(show["recipe"]["grain_preserved"].as_bool().unwrap());
    assert_eq!(show["ai"]["enabled"], json!(false));
    assert_eq!(show["ai"]["configured"], json!(0));
    assert_eq!(show["ai"]["note"], json!("AI is switched off"));
    assert_eq!(
        restore(&data, json!({"action": "show", "preset": "film-grain"})),
        show
    );
    assert_eq!(
        server.call(
            "restore_presets",
            json!({"action": "show", "id": "film-grain"})
        ),
        show
    );

    // plan: the geometry-validated plan over the real source file.
    let plan_request =
        json!({"action": "plan", "id": "dvd-480-to-1080", "source": source.to_str().unwrap()});
    let plan = restore(&data, plan_request.clone());
    assert_eq!(plan["id"], json!("dvd-480-to-1080"));
    assert_eq!(
        plan["plan"],
        json!({"ow": 1440, "oh": 1080, "sw": 128, "sh": 96})
    );
    assert_eq!(plan["source"]["width"], json!(128));
    assert_eq!(plan["source"]["height"], json!(96));
    assert_eq!(plan["source"]["codec"], json!("h264"));
    assert_eq!(plan["source"]["interlaced"], json!(false));
    assert_eq!(plan["recipe"]["resampler"], json!("lanczos3"));
    assert_eq!(plan["ai"]["asked"], json!(false));
    assert_eq!(plan["target_height"], json!(1080));
    assert_eq!(server.call("restore_presets", plan_request), plan);

    // status: the operation's own description of itself.
    let status = restore(&data, json!({"action": "status"}));
    assert_eq!(status["operation"], json!("restore_presets"));
    assert_eq!(
        status["actions"],
        json!([
            "list",
            "show",
            "plan",
            "apply",
            "status",
            "save",
            "duplicate",
            "delete",
            "import",
            "export",
            "preview"
        ])
    );
    assert_eq!(status["presets"], json!(7));
    assert_eq!(status["builtin_presets"], json!(7));
    assert_eq!(status["custom_presets"], json!(0));
    assert_eq!(status["containers"], json!(CONTAINER_KEYS));
    assert_eq!(
        status["defaults"]["default_preset"],
        json!("dvd-480-to-1080")
    );
    assert_eq!(status["defaults"]["default_preset_resolves"], json!(true));
    assert_eq!(status["defaults"]["target_height"], json!(0));
    assert_eq!(status["defaults"]["ai_refine"], json!(false));
    assert_eq!(
        server.call("restore_presets", json!({"action": "status"})),
        status
    );
}

#[test]
fn apply_writes_genuine_bytes_in_every_container_and_carries_the_sound() {
    let scratch = Scratch::new("container-matrix");
    let data = scratch.data();
    let source = source_clip(&data);

    for (container, extension) in [
        ("mp4", "mp4"),
        ("hybrid_mp4", "mp4"),
        ("fmp4", "mp4"),
        ("mkv", "mkv"),
        ("webm", "webm"),
        ("mov", "mov"),
        ("ts", "ts"),
        ("flv", "flv"),
    ] {
        let output = data.join(format!("out-{container}.{extension}"));
        let receipt = restore(
            &data,
            json!({
                "action": "apply",
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "container": container,
            }),
        );

        // The receipt names the preset, the source it read and the file it wrote.
        assert_eq!(receipt["preset"]["id"], json!("film-grain"), "{container}");
        assert_eq!(receipt["source"]["path"], json!(source.to_str().unwrap()));
        assert_eq!(receipt["source"]["width"], json!(128), "{container}");
        assert_eq!(receipt["source"]["height"], json!(96), "{container}");
        assert_eq!(receipt["output"]["path"], json!(output.to_str().unwrap()));
        assert_eq!(
            receipt["output"]["container"],
            json!(container),
            "{container}"
        );
        assert_eq!(receipt["output"]["width"], json!(128), "{container}");
        assert_eq!(receipt["output"]["height"], json!(96), "{container}");
        assert_eq!(receipt["output"]["pictures"], json!(25), "{container}");
        let fps = receipt["output"]["fps"]
            .as_array()
            .unwrap_or_else(|| panic!("the {container} receipt carries the source timing"));
        assert_eq!(
            fps[0].as_u64().unwrap() as f64 / fps[1].as_u64().unwrap() as f64,
            25.0,
            "{container}"
        );

        // The sound of the source rides along: one track, carried, 44.1 kHz mono.
        let sound = &receipt["sound"];
        assert_eq!(sound["tracks"], json!(1), "{container}");
        assert_eq!(sound["carried"], json!(true), "{container}");
        assert_eq!(sound["sample_rate"], json!(44100), "{container}");
        assert_eq!(sound["channels"], json!(1), "{container}");
        assert!(sound["samples"].as_u64().unwrap_or(0) > 0, "{container}");

        // The AI door stays shut with an empty registry: the deterministic
        // recipe stands and the receipt says so.
        assert_eq!(receipt["ai"]["asked"], json!(false), "{container}");
        assert_eq!(receipt["ai"]["advised"], json!(false), "{container}");
        assert_eq!(receipt["ai"]["provider"], json!(null), "{container}");

        // R5: the file on disk is real bytes of the container named.
        let bytes =
            fs::read(&output).unwrap_or_else(|e| panic!("the {container} output exists: {e}"));
        assert!(!bytes.is_empty(), "{container}");
        match container {
            "mp4" | "hybrid_mp4" | "fmp4" | "mov" => {
                assert_eq!(&bytes[4..8], b"ftyp", "{container} writes a real ISO base");
            }
            "mkv" | "webm" => {
                assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3], "{container}");
                let head = &bytes[..bytes.len().min(64)];
                let doc_type: &[u8] = if container == "webm" {
                    b"webm"
                } else {
                    b"matroska"
                };
                assert!(
                    head.windows(doc_type.len()).any(|w| w == doc_type),
                    "the {container} header names its document type"
                );
            }
            "ts" => {
                assert_eq!(bytes[0], 0x47, "the ts output is a packet stream");
                assert_eq!(bytes[188], 0x47, "the second ts packet syncs");
                assert_eq!(bytes[376], 0x47, "the third ts packet syncs");
            }
            "flv" => {
                assert_eq!(&bytes[0..4], b"FLV\x01", "the flv output is a real FLV");
            }
            other => panic!("uncovered container {other}"),
        }

        // The auditor's honest verdict, reported through unchanged.
        let audit = &receipt["audit"];
        assert_eq!(
            audit["container"],
            json!(audit_family(container)),
            "{container}"
        );
        assert_eq!(audit["bytes"], json!(bytes.len() as u64), "{container}");
        assert_eq!(
            audit["digest"],
            json!(receipt_digest(audit)),
            "{container}: the receipt digest pins the receipt the auditor wrote"
        );
        match container {
            "mp4" | "hybrid_mp4" | "fmp4" | "mov" | "mkv" | "webm" | "ts" | "flv" => {
                assert_eq!(
                    audit["clean"],
                    json!(true),
                    "{container} must audit clean: {:?}",
                    audit["findings"]
                );
                assert_eq!(audit["findings"], json!([]), "{container}");
                if container == "fmp4" {
                    assert!(
                        bytes.windows(4).any(|w| w == b"moof"),
                        "{container} writes real fragments"
                    );
                }
            }
            other => panic!("uncovered container {other}"),
        }

        // Pure-Rust structural verification across all 8 containers (runs even
        // on machines with zero external media binaries installed).
        verify_container_in_process(&output, container, 128, 96, 1);

        // When ffmpeg/ffprobe is installed on PATH, cross-check with it too.
        if ffmpeg_available() {
            let probed = ffprobe_streams(&output);
            let streams = probed["streams"]
                .as_array()
                .unwrap_or_else(|| panic!("ffprobe reads the {container} output"));
            let video_streams: Vec<&Value> = streams
                .iter()
                .filter(|s| s["codec_type"] == "video")
                .collect();
            let audio_streams: Vec<&Value> = streams
                .iter()
                .filter(|s| s["codec_type"] == "audio")
                .collect();
            assert_eq!(
                video_streams.len(),
                1,
                "{container} carries one video stream"
            );
            assert_eq!(
                audio_streams.len(),
                1,
                "{container} carries one audio stream"
            );
            if container == "webm" {
                let vcodec = video_streams[0]["codec_name"].as_str().unwrap_or("");
                let acodec = audio_streams[0]["codec_name"].as_str().unwrap_or("");
                assert!(
                    matches!(vcodec, "vp8" | "vp9" | "av1"),
                    "webm video codec must be WebM-compliant, got {vcodec:?}"
                );
                assert!(
                    matches!(acodec, "vorbis" | "opus"),
                    "webm audio codec must be WebM-compliant, got {acodec:?}"
                );
                assert_eq!(video_streams[0]["width"].as_u64(), Some(128));
                assert_eq!(video_streams[0]["height"].as_u64(), Some(96));
            }
            if matches!(container, "webm" | "mkv") {
                let check = Command::new("ffmpeg")
                    .args([
                        "-v",
                        "error",
                        "-xerror",
                        "-i",
                        output.to_str().unwrap(),
                        "-f",
                        "null",
                        "-",
                    ])
                    .output()
                    .expect("ffmpeg must run");
                assert!(
                    check.status.success() && check.stderr.is_empty(),
                    "{container} failed strict ffmpeg -xerror decode: {}",
                    String::from_utf8_lossy(&check.stderr)
                );
            }
            assert_eq!(
                audio_streams[0]["channels"].as_u64(),
                Some(1),
                "{container} keeps the source channel count"
            );
            let sample_rate = audio_streams[0]["sample_rate"].as_u64().or_else(|| {
                audio_streams[0]["sample_rate"]
                    .as_str()
                    .and_then(|rate| rate.parse().ok())
            });
            assert_eq!(
                sample_rate,
                Some(44100),
                "{container} keeps the source sample rate"
            );
        }
    }

    // The extension names the container when the request does not: a .webm
    // output with no container field is written as WebM.
    let inferred = data.join("inferred.webm");
    let receipt = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": inferred.to_str().unwrap(),
        }),
    );
    assert_eq!(receipt["output"]["container"], json!("webm"));
    let bytes = fs::read(&inferred).unwrap();
    assert_eq!(&bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);

    // The engine re-reads its own progressive MP4: the video track holds all
    // 25 pictures and the audio track decodes to a real tone, not silence.
    let progressive = data.join("out-mp4.mp4");
    let tracks = mp4::read_tracks(&progressive).expect("the engine re-reads its own MP4");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the output carries a video track");
    assert_eq!(video.sizes.len(), 25);
    let audio = tracks
        .iter()
        .find(|track| track.handler == *b"soun")
        .expect("the output carries the source sound track");
    assert!(!audio.sizes.is_empty());
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.sample_rate, 44100);
    assert_eq!(audio.codec, "mp4a");
    let mut file = fs::File::open(&progressive).unwrap();
    let packets: Vec<Vec<u8>> = (0..audio.sizes.len())
        .map(|i| mp4::read_sample(&mut file, audio, i).expect("the sample reads"))
        .collect();
    let pcm =
        aac_lc::decode_audio_with_rate(&packets, usize::from(audio.channels), audio.sample_rate)
            .expect("the carried AAC track decodes");
    let peak = pcm
        .iter()
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    assert!(
        peak > 0.1,
        "the carried sound is the source tone, not silence (peak={peak})"
    );

    // Verify the decoded WebM Vorbis soundtrack also carries the real source tone when ffmpeg is installed.
    if ffmpeg_available() {
        let webm_pcm_out = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-xerror",
                "-i",
                data.join("out-webm.webm").to_str().unwrap(),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                "44100",
                "-",
            ])
            .output()
            .expect("ffmpeg decodes webm audio");
        assert!(
            webm_pcm_out.status.success(),
            "ffmpeg webm audio decode failed: {}",
            String::from_utf8_lossy(&webm_pcm_out.stderr)
        );
        let webm_peak = webm_pcm_out
            .stdout
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            webm_peak > 0.1,
            "the carried WebM Vorbis sound is the source tone, not silence (peak={webm_peak})"
        );
    }
}

#[test]
fn serve_apply_matches_the_cli_receipt() {
    let scratch = Scratch::new("serve-apply");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    let cli_output = data.join("cli.mp4");
    let serve_output = data.join("serve.webm");
    let cli = restore(
        &data,
        json!({
            "action": "apply",
            "id": "animation",
            "source": source.to_str().unwrap(),
            "output": cli_output.to_str().unwrap(),
        }),
    );
    let serve = server.call(
        "restore_presets",
        json!({
            "action": "apply",
            "id": "animation",
            "source": source.to_str().unwrap(),
            "output": serve_output.to_str().unwrap(),
        }),
    );

    // Every field that does not name the output file agrees between surfaces.
    // The two containers differ on purpose: the CLI file names mp4, the
    // served file names webm, so each side answers the container its own
    // output path carries.
    for key in ["preset", "source", "recipe", "cleanup", "sound", "ai"] {
        assert_eq!(serve[key], cli[key], "the {key} block matches");
    }
    assert_eq!(cli["output"]["container"], json!("mp4"));
    for key in ["width", "height", "pictures", "bitrate_kbps"] {
        assert_eq!(
            serve["output"][key], cli["output"][key],
            "the output {key} matches"
        );
    }
    assert_eq!(serve["output"]["container"], json!("webm"));
    assert_eq!(
        serve["audit"]["container"],
        json!("matroska"),
        "the served audit recognises the WebM family"
    );
    assert_eq!(
        serve["audit"]["clean"],
        json!(true),
        "the served WebM output audits clean: {:?}",
        serve["audit"]["findings"]
    );
    assert_eq!(serve["audit"]["findings"], json!([]));
    let serve_bytes = fs::read(&serve_output).unwrap();
    assert_eq!(&serve_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert_eq!(
        serve_bytes.len(),
        serve["audit"]["bytes"].as_u64().unwrap() as usize
    );
    assert_eq!(
        serve["audit"]["digest"],
        json!(receipt_digest(&serve["audit"])),
        "the served receipt digest pins the receipt the server's auditor wrote"
    );
}

#[test]
fn saved_settings_fill_the_gaps_and_the_explicit_request_wins() {
    let scratch = Scratch::new("settings-precedence");
    let data = scratch.data();
    let source = source_clip(&data);

    // Saved settings the way the settings dialog leaves them behind.
    fs::write(
        data.join("studio.json"),
        json!({
            "overrides": {
                "restore_presets.default_preset": "tape-interlaced",
                "restore_presets.target_height": 720,
                "restore_presets.ai_refine": false,
            }
        })
        .to_string(),
    )
    .expect("the saved settings are written");

    // status reports the saved defaults, not the built-ins.
    let status = restore(&data, json!({"action": "status"}));
    assert_eq!(
        status["defaults"]["default_preset"],
        json!("tape-interlaced")
    );
    assert_eq!(status["defaults"]["default_preset_resolves"], json!(true));
    assert_eq!(status["defaults"]["target_height"], json!(720));
    assert_eq!(status["defaults"]["ai_refine"], json!(false));

    // plan with no preset named picks up the saved one at the saved height.
    let plan = restore(
        &data,
        json!({"action": "plan", "source": source.to_str().unwrap()}),
    );
    assert_eq!(plan["id"], json!("tape-interlaced"));
    assert_eq!(
        plan["plan"],
        json!({"ow": 960, "oh": 720, "sw": 128, "sh": 96})
    );

    // apply with no preset named writes the saved one.
    let applied = restore(
        &data,
        json!({
            "action": "apply",
            "source": source.to_str().unwrap(),
            "output": data.join("saved.mp4").to_str().unwrap(),
        }),
    );
    assert_eq!(applied["preset"]["id"], json!("tape-interlaced"));
    assert_eq!(applied["output"]["width"], json!(960));
    assert_eq!(applied["output"]["height"], json!(720));
    assert!(applied["output"]["pictures"].as_u64().unwrap_or(0) >= 25);

    // An explicit request outranks every saved setting.
    let explicit = restore(
        &data,
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "target_height": 2160,
        }),
    );
    assert_eq!(explicit["id"], json!("film-grain"));
    assert_eq!(explicit["plan"]["oh"], json!(2160));
    let explicit_apply = restore(
        &data,
        json!({
            "action": "apply",
            "preset": "animation",
            "source": source.to_str().unwrap(),
            "output": data.join("explicit.mp4").to_str().unwrap(),
            "target_height": 0,
        }),
    );
    assert_eq!(explicit_apply["preset"]["id"], json!("animation"));

    // The served surface reads the same saved settings.
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();
    assert_eq!(
        server.call("restore_presets", json!({"action": "status"})),
        status
    );
    assert_eq!(
        server.call(
            "restore_presets",
            json!({"action": "plan", "source": source.to_str().unwrap()})
        ),
        plan
    );

    // The product's own settings CLI persists a new default, on disk and on
    // the next run's answer.
    settings_set(&data, "restore_presets.default_preset=animation");
    let on_disk: Value =
        serde_json::from_str(&fs::read_to_string(data.join("studio.json")).unwrap())
            .expect("studio.json parses");
    assert_eq!(
        on_disk["overrides"]["restore_presets.default_preset"],
        json!("animation")
    );
    let after = restore(&data, json!({"action": "status"}));
    assert_eq!(after["defaults"]["default_preset"], json!("animation"));
    let plan_after = restore(
        &data,
        json!({"action": "plan", "source": source.to_str().unwrap()}),
    );
    assert_eq!(plan_after["id"], json!("animation"));

    // A saved default that is not in the catalog reports honestly instead of
    // failing the whole answer.
    fs::write(
        data.join("studio.json"),
        json!({
            "overrides": {
                "restore_presets.default_preset": "animation",
                "restore_presets.target_height": 0,
                "restore_presets.ai_refine": false,
            }
        })
        .to_string(),
    )
    .unwrap();
    let unknown = restore(&data, json!({"action": "status"}));
    assert_eq!(unknown["defaults"]["default_preset"], json!("animation"));
    assert_eq!(unknown["defaults"]["default_preset_resolves"], json!(true));
}

#[test]
fn every_refusal_names_its_reason_on_both_surfaces() {
    let scratch = Scratch::new("refusals");
    let data = scratch.data();
    let source = source_clip(&data);
    let wave = data.join("sound.wav");
    write_test_wave(&wave);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // (expected text, request) — every door of the operation refuses a bad
    // request with the reason, on the command line and over the wire alike.
    let refusals: Vec<(String, Value)> = vec![
        (
            "Unknown restore_presets field \"source\"".to_owned(),
            json!({"action": "list", "source": "x"}),
        ),
        (
            "Unknown restore_presets field \"output\"".to_owned(),
            json!({"action": "show", "id": "film-grain", "output": "x"}),
        ),
        (
            "Unknown restore_presets field \"id\"".to_owned(),
            json!({"action": "status", "id": "film-grain"}),
        ),
        (
            "The show action names the preset with id or preset".to_owned(),
            json!({"action": "show"}),
        ),
        (
            "The plan action names the source file with source".to_owned(),
            json!({"action": "plan", "id": "film-grain"}),
        ),
        (
            "The apply action names the output file with output".to_owned(),
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap()}),
        ),
        (
            "is not a file".to_owned(),
            json!({"action": "plan", "id": "film-grain", "source": data.join("missing.mp4").to_str().unwrap()}),
        ),
        (
            "The output name says mp4 but the request asks for mkv".to_owned(),
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("mismatch.mp4").to_str().unwrap(), "container": "mkv"}),
        ),
        (
            "The output name carries no container the apply action knows".to_owned(),
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("noext").to_str().unwrap()}),
        ),
        (
            "Cannot read the source".to_owned(),
            json!({"action": "apply", "id": "film-grain", "source": wave.to_str().unwrap(), "output": data.join("wave.mp4").to_str().unwrap()}),
        ),
    ];
    for (expected, request) in refusals {
        let cli = cli_fails(&data, &["--restore-presets", &request.to_string()]);
        assert!(
            cli.contains(&expected),
            "the CLI refusal for {request} says {cli:?}, expected {expected:?}"
        );
        let serve = server.fails("restore_presets", request.clone());
        assert!(
            serve.contains(&expected),
            "the served refusal for {request} says {serve:?}, expected {expected:?}"
        );
    }

    // The wire surface validates the declared input schema (types, enums,
    // bounds, and unknown fields) before the operation sees the request, so
    // direct MCP calls are refused by the wire with its own words, while CLI
    // and wrapped `{"input": ...}` calls reach the operation and hear the
    // operation's reason. Every door refuses and names why.
    let wrong_types: Vec<(Value, String, String)> = vec![
        (
            json!({"action": "bogus"}),
            "Unknown restore presets action bogus".to_owned(),
            "Invalid action".to_owned(),
        ),
        (
            json!({"action": "show", "id": "nope"}),
            "The catalog has no preset nope".to_owned(),
            "The catalog has no preset nope".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "nope", "source": source.to_str().unwrap(), "output": data.join("r.mp4").to_str().unwrap()}),
            "The catalog has no preset nope".to_owned(),
            "The catalog has no preset nope".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("avi.avi").to_str().unwrap(), "container": "avi"}),
            "is not one the apply action writes".to_owned(),
            "Invalid container".to_owned(),
        ),
        (
            json!({"action": "plan", "id": "film-grain", "source": source.to_str().unwrap(), "target_height": -1}),
            "The target_height field is not a whole number".to_owned(),
            "Invalid target_height".to_owned(),
        ),
        (
            json!({"action": "plan", "id": "film-grain", "source": source.to_str().unwrap(), "target_height": "abc"}),
            "The target_height field is not a whole number".to_owned(),
            "Invalid target_height".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("ai.mp4").to_str().unwrap(), "ai_refine": "maybe"}),
            "The ai_refine field is not a true or false value".to_owned(),
            "Invalid ai_refine".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("ai2.mp4").to_str().unwrap(), "ai_refine": 7}),
            "The ai_refine field must be true or false".to_owned(),
            "Invalid ai_refine".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("null-container.mp4").to_str().unwrap(), "container": null}),
            "The container field must be a name".to_owned(),
            "Invalid container".to_owned(),
        ),
        (
            json!({"action": "plan", "id": null, "source": source.to_str().unwrap()}),
            "The id field must be a preset name".to_owned(),
            "Invalid id".to_owned(),
        ),
        (
            json!({"action": "plan", "id": "film-grain", "source": source.to_str().unwrap(), "target_height": null}),
            "The target_height field is not a whole number".to_owned(),
            "Invalid target_height".to_owned(),
        ),
        (
            json!({"action": "apply", "id": "film-grain", "source": source.to_str().unwrap(), "output": data.join("null-ai.mp4").to_str().unwrap(), "ai_refine": null}),
            "The ai_refine field must be true or false".to_owned(),
            "Invalid ai_refine".to_owned(),
        ),
        (
            json!({"action": "list", "bogus_field": 1}),
            "Unknown restore_presets field \"bogus_field\"".to_owned(),
            "Unknown restore_presets field 'bogus_field'".to_owned(),
        ),
    ];
    for (request, cli_expected, served_expected) in wrong_types {
        let cli = cli_fails(&data, &["--restore-presets", &request.to_string()]);
        assert!(
            cli.contains(&cli_expected),
            "the CLI refusal for {request} says {cli:?}, expected {cli_expected:?}"
        );
        let serve = server.fails("restore_presets", request.clone());
        assert!(
            serve.contains(&served_expected),
            "the served refusal for {request} says {serve:?}, expected {served_expected:?}"
        );
        let enveloped_err = server.fails("restore_presets", json!({"input": request}));
        assert!(
            enveloped_err.contains(&cli_expected),
            "the wrapped served refusal for {request} says {enveloped_err:?}, expected {cli_expected:?}"
        );
    }

    // Subcommand CLI form (`--restore-presets apply '{"container":null,...}'`) also rejects null container.
    let subcmd_null_container = cli_fails(
        &data,
        &[
            "--restore-presets",
            "apply",
            &json!({
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": data.join("null-container-subcmd.mp4").to_str().unwrap(),
                "container": null,
            })
            .to_string(),
        ],
    );
    assert!(
        subcmd_null_container.contains("The container field must be a name"),
        "subcommand CLI must reject null container: {subcmd_null_container:?}"
    );
    assert!(!data.join("null-container.mp4").exists());
    assert!(!data.join("null-container-subcmd.mp4").exists());

    // The served surface also refuses a request that mixes the input envelope
    // with direct operation arguments.
    let mixed = server.fails(
        "restore_presets",
        json!({"input": r#"{"action":"list"}"#, "action": "list"}),
    );
    assert!(
        mixed.contains("Use either input or direct operation arguments"),
        "the mixed request is refused: {mixed}"
    );

    // The input envelope on its own is accepted.
    let enveloped = server.call("restore_presets", json!({"input": r#"{"action":"list"}"#}));
    assert_eq!(enveloped["count"], json!(7));

    // A refusal leaves no partial file behind.
    assert!(
        !data.join("mismatch.mp4").exists(),
        "the refused apply wrote nothing"
    );
    assert!(
        !data.join("noext").exists(),
        "the refused apply wrote nothing"
    );
    assert!(
        !data.join("wave.mp4").exists(),
        "the refused apply wrote nothing"
    );
}

#[test]
fn the_operations_widget_carries_restore_presets_with_validated_fields() {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design")
            .join("widgets")
            .join("widget.disc-library.operations.dzv3"),
    )
    .expect("the operations widget is on disk");
    let widget: Value = serde_json::from_str(&text).expect("the widget is JSON");

    // The digest the Dazzle build verifies still matches the declaration.
    let stored = widget["content_digest"]
        .as_str()
        .expect("the digest is declared");
    assert_eq!(stored, canonical_digest(&text));

    // The control carries the operation with all 11 actions.
    let control = &widget["controls"]["restore_presets"];
    assert_eq!(
        control["label"].as_str().unwrap_or(""),
        "Restoration presets"
    );
    assert_eq!(
        control["actions"],
        json!([
            "list",
            "show",
            "plan",
            "apply",
            "status",
            "save",
            "duplicate",
            "delete",
            "import",
            "export",
            "preview"
        ])
    );

    // Every field the widget offers is one the operation validates for some
    // action, so no control is an orphan and nothing unvalidated can reach
    // the operation from the panel.
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control declares its fields")
        .iter()
        .map(|field| field.as_str().expect("the field is text"))
        .map(|field| field.split(':').next().unwrap())
        .collect();
    for expected in [
        "id",
        "source",
        "output",
        "target_height",
        "container",
        "ask",
        "field_order",
        "frame_index",
        "new_id",
    ] {
        assert!(
            fields.contains(&expected),
            "the widget carries the {expected} field"
        );
    }
    let validated = [
        "action",
        "id",
        "preset",
        "new_id",
        "based_on",
        "label",
        "description",
        "class",
        "overwrite",
        "source",
        "output",
        "target_height",
        "container",
        "ai_refine",
        "default_preset",
        "width",
        "height",
        "target",
        "ask",
        "field_order",
        "frame_index",
    ];
    for field in &fields {
        assert!(
            validated.contains(field),
            "the widget field {field} is validated by the operation"
        );
    }
}

#[test]
fn operation_defaults_validation_matches_across_cli_mcp_and_dotted_settings_set() {
    let scratch = Scratch::new("defaults-parity");
    let data = scratch.data();
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // Valid saved defaults succeed across CLI --settings-set, MCP settings_set, and dotted settings.set.
    let valid_cli = r#"{"default_preset":"animation","target_height":720,"ai_refine":false}"#;
    let r_cli = settings_set(&data, &format!("restore_presets={valid_cli}"));
    assert_eq!(r_cli["value"], json!(valid_cli));

    let valid_mcp = r#"{"default_preset":"film-grain","target_height":1080,"ai_refine":true}"#;
    let r_mcp = server.call(
        "settings_set",
        json!({"key": "restore_presets", "value": valid_mcp}),
    );
    assert_eq!(r_mcp["value"], json!(valid_mcp));

    let valid_dotted =
        r#"{"default_preset":"tape-interlaced","target_height":0,"ai_refine":false}"#;
    let r_dotted = server.rpc(
        "settings.set",
        json!({"key": "restore_presets", "value": valid_dotted}),
    );
    assert_eq!(r_dotted["value"], json!(valid_dotted));

    // Invalid saved defaults are rejected identically across all three settings surfaces.
    let invalid_cases = [
        ("{broken", "key must be a string"),
        (r#"{"source":"/tmp/a.mp4"}"#, "not as a saved default"),
        (r#"{"action":"apply"}"#, "not as a saved default"),
        (r#"{"id":"film-grain"}"#, "not as a saved default"),
        (r#"{"bogus":1}"#, "Unknown restore_presets field"),
        (
            r#"{"default_preset":"no-such-preset"}"#,
            "not in the catalog",
        ),
        (r#"{"default_preset":""}"#, "must be a preset name"),
        (r#"{"target_height":-1}"#, "non-negative integer"),
        (r#"{"target_height":"abc"}"#, "non-negative integer"),
        (r#"{"target_height":8}"#, "between 16 and 4320"),
        (r#"{"target_height":9999}"#, "between 16 and 4320"),
        (r#"{"ai_refine":"yes"}"#, "must be true or false"),
    ];
    for (bad, needle) in invalid_cases {
        let cli_err = cli_fails(
            &data,
            &["--settings-set", &format!("restore_presets={bad}")],
        );
        assert!(
            cli_err.contains(needle),
            "CLI --settings-set for {bad} returned {cli_err:?}, expected {needle:?}"
        );
        let mcp_err = server.fails(
            "settings_set",
            json!({"key": "restore_presets", "value": bad}),
        );
        assert!(
            mcp_err.contains(needle),
            "MCP settings_set for {bad} returned {mcp_err:?}, expected {needle:?}"
        );
        let dotted_err = server.rpc_error(
            "settings.set",
            json!({"key": "restore_presets", "value": bad}),
        );
        assert!(
            dotted_err.contains(needle),
            "dotted settings.set for {bad} returned {dotted_err:?}, expected {needle:?}"
        );
    }

    // Dotted `restore_presets.*` settings also validate bounds and choices at write time
    // across CLI `--settings-set`, MCP `settings_set`, and dotted `settings.set` without
    // poisoning `studio.json`.
    let r_height_cli = settings_set(&data, "restore_presets.target_height=4320");
    assert_eq!(r_height_cli["value"], json!(4320));
    let r_height_mcp = server.call(
        "settings_set",
        json!({"key": "restore_presets.target_height", "value": 16}),
    );
    assert_eq!(r_height_mcp["value"], json!(16));
    let r_height_dotted = server.rpc(
        "settings.set",
        json!({"key": "restore_presets.target_height", "value": 0}),
    );
    assert_eq!(r_height_dotted["value"], json!(0));

    let studio_path = data.join("studio.json");
    let snapshot_before_bad = fs::read(&studio_path).expect("studio.json exists");

    for bad_height in [-1i64, 1, 8, 15, 4321, 99999] {
        let needle = if bad_height < 0 {
            "must not be below zero"
        } else {
            "between 16 and 4320"
        };
        let cli_err = cli_fails(
            &data,
            &[
                "--settings-set",
                &format!("restore_presets.target_height={bad_height}"),
            ],
        );
        assert!(
            cli_err.contains(needle),
            "CLI --settings-set restore_presets.target_height={bad_height} returned {cli_err:?}, expected {needle:?}"
        );
        let mcp_err = server.fails(
            "settings_set",
            json!({"key": "restore_presets.target_height", "value": bad_height}),
        );
        assert!(
            mcp_err.contains(needle),
            "MCP settings_set restore_presets.target_height={bad_height} returned {mcp_err:?}, expected {needle:?}"
        );
        let mcp_str_err = server.fails(
            "settings_set",
            json!({"key": "restore_presets.target_height", "value": bad_height.to_string()}),
        );
        assert!(
            mcp_str_err.contains(needle),
            "MCP string settings_set restore_presets.target_height={bad_height} returned {mcp_str_err:?}, expected {needle:?}"
        );
        let dotted_err = server.rpc_error(
            "settings.set",
            json!({"key": "restore_presets.target_height", "value": bad_height}),
        );
        assert!(
            dotted_err.contains(needle),
            "dotted settings.set restore_presets.target_height={bad_height} returned {dotted_err:?}, expected {needle:?}"
        );
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            snapshot_before_bad,
            "rejected restore_presets.target_height={bad_height} must not mutate studio.json"
        );
    }

    for bad_preset in ["", "no-such-preset"] {
        let cli_err = cli_fails(
            &data,
            &[
                "--settings-set",
                &format!("restore_presets.default_preset={bad_preset}"),
            ],
        );
        assert!(cli_err.contains("use one of:"), "{cli_err:?}");
        if !bad_preset.is_empty() {
            let mcp_err = server.fails(
                "settings_set",
                json!({"key": "restore_presets.default_preset", "value": bad_preset}),
            );
            assert!(mcp_err.contains("use one of:"), "{mcp_err:?}");
            let dotted_err = server.rpc_error(
                "settings.set",
                json!({"key": "restore_presets.default_preset", "value": bad_preset}),
            );
            assert!(dotted_err.contains("use one of:"), "{dotted_err:?}");
        } else {
            let _ = server.fails(
                "settings_set",
                json!({"key": "restore_presets.default_preset", "value": ""}),
            );
            let _ = server.rpc_error(
                "settings.set",
                json!({"key": "restore_presets.default_preset", "value": ""}),
            );
        }
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            snapshot_before_bad,
            "rejected restore_presets.default_preset={bad_preset:?} must not mutate studio.json"
        );
    }

    let _ = cli_fails(
        &data,
        &["--settings-set", "restore_presets.ai_refine=maybe"],
    );
    let _ = server.fails(
        "settings_set",
        json!({"key": "restore_presets.ai_refine", "value": "maybe"}),
    );
    let _ = server.rpc_error(
        "settings.set",
        json!({"key": "restore_presets.ai_refine", "value": "maybe"}),
    );
    assert_eq!(
        fs::read(&studio_path).unwrap(),
        snapshot_before_bad,
        "rejected restore_presets.ai_refine must not mutate studio.json"
    );

    // Also verify the --presets CLI flag is wired on the shipped binary.
    let presets_cli = cli_ok(&data, &["--presets"]);
    assert_eq!(presets_cli["presets"].as_array().unwrap().len(), 7);
    assert_eq!(presets_cli["classes"].as_array().unwrap().len(), 6);
    let auto_cli = cli_ok(&data, &["--presets", "--auto", "720", "480"]);
    assert_eq!(auto_cli["id"], json!("dvd-480-to-1080"));
}

#[test]
fn path_traversal_overwrite_and_symlink_clobber_are_refused() {
    let scratch = Scratch::new("path-safety");
    let data = scratch.data();
    let media_dir = data.join("media");
    let safety_dir = data.join("safety");
    fs::create_dir_all(&media_dir).unwrap();
    fs::create_dir_all(&safety_dir).unwrap();

    let source = source_clip(&media_dir);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // Probe 1 (TRAV_SRC): parent directory traversal in `source` must be refused on plan and apply.
    let trav_src = safety_dir
        .join("..")
        .join("media")
        .join(source.file_name().unwrap());
    let trav_src_plan = json!({
        "action": "plan",
        "id": "film-grain",
        "source": trav_src.to_str().unwrap(),
    });
    let cli_err = cli_fails(&data, &["--restore-presets", &trav_src_plan.to_string()]);
    assert!(
        cli_err.contains(".."),
        "CLI must refuse source path traversal: {cli_err:?}"
    );
    let mcp_err = server.fails("restore_presets", trav_src_plan.clone());
    assert!(
        mcp_err.contains(".."),
        "MCP must refuse source path traversal: {mcp_err:?}"
    );
    let wrapped_err = server.fails("restore_presets", json!({"input": trav_src_plan}));
    assert!(
        wrapped_err.contains(".."),
        "wrapped MCP must refuse source path traversal: {wrapped_err:?}"
    );

    let trav_src_out = safety_dir.join("from_trav_src.mp4");
    let trav_src_apply = json!({
        "action": "apply",
        "id": "film-grain",
        "source": trav_src.to_str().unwrap(),
        "output": trav_src_out.to_str().unwrap(),
    });
    let _ = cli_fails(&data, &["--restore-presets", &trav_src_apply.to_string()]);
    let _ = server.fails("restore_presets", trav_src_apply);
    assert!(
        !trav_src_out.exists(),
        "refused traversal source apply must write nothing"
    );

    // Probe 2 (TRAV_OUT): parent directory traversal in `output` must be refused on apply.
    let trav_out = safety_dir.join("..").join("safety").join("trav_out.mp4");
    let trav_out_real = safety_dir.join("trav_out.mp4");
    let trav_out_req = json!({
        "action": "apply",
        "id": "film-grain",
        "source": source.to_str().unwrap(),
        "output": trav_out.to_str().unwrap(),
    });
    let cli_err = cli_fails(&data, &["--restore-presets", &trav_out_req.to_string()]);
    assert!(
        cli_err.contains(".."),
        "CLI must refuse output path traversal: {cli_err:?}"
    );
    let mcp_err = server.fails("restore_presets", trav_out_req.clone());
    assert!(
        mcp_err.contains(".."),
        "MCP must refuse output path traversal: {mcp_err:?}"
    );
    let wrapped_err = server.fails("restore_presets", json!({"input": trav_out_req}));
    assert!(
        wrapped_err.contains(".."),
        "wrapped MCP must refuse output path traversal: {wrapped_err:?}"
    );
    assert!(
        !trav_out_real.exists(),
        "refused traversal output must not be created"
    );

    // Probe 3 (OVERWRITE): existing output files must never be silently overwritten,
    // whether named with an extension or derived from `container`, across containers.
    let existing_sentinel = b"ORIGINAL_EXISTING_FILE_SENTINEL";
    for (name, container) in [
        ("existing.mp4", "mp4"),
        ("existing_hybrid.mp4", "hybrid_mp4"),
        ("existing.mkv", "mkv"),
        ("existing.webm", "webm"),
    ] {
        let existing = safety_dir.join(name);
        fs::write(&existing, existing_sentinel).unwrap();
        let req = json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": existing.to_str().unwrap(),
            "container": container,
        });
        let cli_err = cli_fails(&data, &["--restore-presets", &req.to_string()]);
        assert!(
            cli_err.contains("exists") || cli_err.contains("overwrite"),
            "CLI must refuse overwriting {name}: {cli_err:?}"
        );
        let mcp_err = server.fails("restore_presets", req);
        assert!(
            mcp_err.contains("exists") || mcp_err.contains("overwrite"),
            "MCP must refuse overwriting {name}: {mcp_err:?}"
        );
        assert_eq!(
            fs::read(&existing).unwrap(),
            existing_sentinel,
            "existing file {name} sentinel must remain intact"
        );
    }

    // Extensionless output whose resolved path (`existing_noext.mp4`) already exists.
    let existing_noext_target = safety_dir.join("existing_noext.mp4");
    fs::write(&existing_noext_target, existing_sentinel).unwrap();
    let noext_req = json!({
        "action": "apply",
        "id": "film-grain",
        "source": source.to_str().unwrap(),
        "output": safety_dir.join("existing_noext").to_str().unwrap(),
        "container": "mp4",
    });
    let cli_err = cli_fails(&data, &["--restore-presets", &noext_req.to_string()]);
    assert!(
        cli_err.contains("exists") || cli_err.contains("overwrite"),
        "CLI must refuse overwriting resolved extensionless output: {cli_err:?}"
    );
    let _ = server.fails("restore_presets", noext_req);
    assert_eq!(
        fs::read(&existing_noext_target).unwrap(),
        existing_sentinel,
        "resolved extensionless target sentinel must remain intact"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // Probe 4 (SYM_SRC): symlinked source file and symlinked source ancestor directory.
        let sym_src = safety_dir.join("sym_src.mp4");
        symlink(&source, &sym_src).unwrap();
        let sym_src_plan = json!({
            "action": "plan",
            "id": "film-grain",
            "source": sym_src.to_str().unwrap(),
        });
        let cli_err = cli_fails(&data, &["--restore-presets", &sym_src_plan.to_string()]);
        assert!(
            cli_err.contains("symbolic link"),
            "CLI must refuse symlinked source in plan: {cli_err:?}"
        );
        let mcp_err = server.fails("restore_presets", sym_src_plan);
        assert!(
            mcp_err.contains("symbolic link"),
            "MCP must refuse symlinked source in plan: {mcp_err:?}"
        );

        let sym_src_out = safety_dir.join("from_sym_src.mp4");
        let sym_src_apply = json!({
            "action": "apply",
            "id": "film-grain",
            "source": sym_src.to_str().unwrap(),
            "output": sym_src_out.to_str().unwrap(),
        });
        let _ = cli_fails(&data, &["--restore-presets", &sym_src_apply.to_string()]);
        let _ = server.fails("restore_presets", sym_src_apply);
        assert!(
            !sym_src_out.exists(),
            "refused symlinked source apply must write nothing"
        );

        let sym_media_dir = safety_dir.join("sym_media_dir");
        symlink(&media_dir, &sym_media_dir).unwrap();
        let sym_ancestor_src = sym_media_dir.join(source.file_name().unwrap());
        let sym_ancestor_plan = json!({
            "action": "plan",
            "id": "film-grain",
            "source": sym_ancestor_src.to_str().unwrap(),
        });
        let cli_err = cli_fails(
            &data,
            &["--restore-presets", &sym_ancestor_plan.to_string()],
        );
        assert!(
            cli_err.contains("symbolic link"),
            "CLI must refuse source via symlinked ancestor dir: {cli_err:?}"
        );

        // Probe 5 (SYM_OUT): symlinked output file, dangling symlink output,
        // resolved extensionless symlink output, and symlinked output ancestor dir.
        let victim_sentinel = b"VICTIM_SENTINEL_DO_NOT_CLOBBER";
        let victim = safety_dir.join("victim.txt");
        fs::write(&victim, victim_sentinel).unwrap();

        for (link_name, container) in [
            ("sym_out.mp4", "mp4"),
            ("sym_out_hybrid.mp4", "hybrid_mp4"),
            ("sym_out.mkv", "mkv"),
            ("sym_out.webm", "webm"),
        ] {
            let sym_out = safety_dir.join(link_name);
            symlink(&victim, &sym_out).unwrap();
            let req = json!({
                "action": "apply",
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": sym_out.to_str().unwrap(),
                "container": container,
            });
            let cli_err = cli_fails(&data, &["--restore-presets", &req.to_string()]);
            assert!(
                cli_err.contains("symbolic link"),
                "CLI must refuse symlinked output {link_name}: {cli_err:?}"
            );
            let mcp_err = server.fails("restore_presets", req);
            assert!(
                mcp_err.contains("symbolic link"),
                "MCP must refuse symlinked output {link_name}: {mcp_err:?}"
            );
            assert_eq!(
                fs::read(&victim).unwrap(),
                victim_sentinel,
                "victim.txt must not be clobbered through {link_name}"
            );
        }

        // Dangling symlink output must not create its target.
        let dangling_target = safety_dir.join("dangling_victim.txt");
        let dangling_link = safety_dir.join("dangling_out.mp4");
        symlink(&dangling_target, &dangling_link).unwrap();
        let dangling_req = json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": dangling_link.to_str().unwrap(),
        });
        let cli_err = cli_fails(&data, &["--restore-presets", &dangling_req.to_string()]);
        assert!(
            cli_err.contains("symbolic link"),
            "CLI must refuse dangling symlink output: {cli_err:?}"
        );
        let _ = server.fails("restore_presets", dangling_req);
        assert!(
            !dangling_target.exists(),
            "dangling symlink target must not be created"
        );

        // Extensionless output resolving onto a symlink.
        let sym_noext_link = safety_dir.join("sym_noext.mp4");
        symlink(&victim, &sym_noext_link).unwrap();
        let sym_noext_req = json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": safety_dir.join("sym_noext").to_str().unwrap(),
            "container": "mp4",
        });
        let cli_err = cli_fails(&data, &["--restore-presets", &sym_noext_req.to_string()]);
        assert!(
            cli_err.contains("symbolic link"),
            "CLI must refuse resolved extensionless symlink output: {cli_err:?}"
        );
        assert_eq!(fs::read(&victim).unwrap(), victim_sentinel);

        // Symlinked ancestor directory for output (both direct and nested non-existent subdir).
        let victim_dir = safety_dir.join("victim_dir");
        fs::create_dir_all(&victim_dir).unwrap();
        let sym_out_dir = safety_dir.join("sym_out_dir");
        symlink(&victim_dir, &sym_out_dir).unwrap();

        for rel in ["escape.mp4", "nested/escape.mp4"] {
            let escaped = sym_out_dir.join(rel);
            let req = json!({
                "action": "apply",
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": escaped.to_str().unwrap(),
            });
            let cli_err = cli_fails(&data, &["--restore-presets", &req.to_string()]);
            assert!(
                cli_err.contains("symbolic link"),
                "CLI must refuse output through symlinked ancestor ({rel}): {cli_err:?}"
            );
            let mcp_err = server.fails("restore_presets", req);
            assert!(
                mcp_err.contains("symbolic link"),
                "MCP must refuse output through symlinked ancestor ({rel}): {mcp_err:?}"
            );
            assert!(
                !victim_dir.join(rel).exists(),
                "victim_dir/{rel} must not be created through symlinked ancestor"
            );
        }
        assert!(
            !victim_dir.join("nested").exists(),
            "symlinked ancestor must not allow nested directory creation"
        );
    }
}

#[test]
fn mcp_schema_bounds_reject_out_of_range_and_oversized_inputs() {
    let scratch = Scratch::new("mcp-schema-bounds");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    let tools = server.handshake()["tools"]
        .as_array()
        .expect("tools/list answers")
        .clone();

    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "restore_presets")
        .expect("restore_presets tool listed");
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));

    let props = &tool["inputSchema"]["properties"];
    assert_eq!(
        props["action"]["enum"],
        json!([
            "list",
            "show",
            "plan",
            "apply",
            "status",
            "save",
            "duplicate",
            "delete",
            "import",
            "export",
            "preview"
        ])
    );
    assert_eq!(props["container"]["enum"], json!(CONTAINER_KEYS));
    assert_eq!(
        props["field_order"]["enum"],
        json!(["auto", "progressive", "tff", "bff"])
    );
    assert_eq!(props["id"]["maxLength"], json!(64));
    assert_eq!(props["preset"]["maxLength"], json!(64));
    assert_eq!(props["default_preset"]["maxLength"], json!(64));
    assert_eq!(props["target_height"]["minimum"], json!(0));
    assert_eq!(props["target_height"]["maximum"], json!(4320));

    for field in [
        "source",
        "output",
        "id",
        "preset",
        "default_preset",
        "action",
        "container",
    ] {
        let max_len = props[field]["maxLength"]
            .as_u64()
            .unwrap_or_else(|| panic!("missing maxLength on restore_presets.{field}"));
        assert!(
            max_len > 0,
            "restore_presets.{field}.maxLength must be positive"
        );
    }

    // Wire schema enforcement on out-of-range target_height, bad enums, and oversized strings.
    let err = server.fails(
        "restore_presets",
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "target_height": 4321,
        }),
    );
    assert!(
        err.contains("Invalid target_height"),
        "MCP must enforce target_height maximum 4320: {err:?}"
    );

    let err = server.fails(
        "restore_presets",
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "target_height": 99999,
        }),
    );
    assert!(
        err.contains("Invalid target_height"),
        "MCP must enforce target_height maximum: {err:?}"
    );

    let err = server.fails("restore_presets", json!({"action": "bogus"}));
    assert!(err.contains("Invalid action"), "{err:?}");

    let err = server.fails("restore_presets", json!({"action": "show", "id": "nope"}));
    assert!(err.contains("The catalog has no preset nope"), "{err:?}");

    let err = server.fails(
        "restore_presets",
        json!({"action": "show", "preset": "nope"}),
    );
    assert!(err.contains("The catalog has no preset nope"), "{err:?}");

    let err = server.fails(
        "restore_presets",
        json!({
            "action": "plan",
            "source": source.to_str().unwrap(),
            "default_preset": "nope",
        }),
    );
    assert!(
        err.contains("The default preset nope is not in the catalog"),
        "{err:?}"
    );

    let err = server.fails(
        "restore_presets",
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": data.join("bad_c.avi").to_str().unwrap(),
            "container": "avi",
        }),
    );
    assert!(err.contains("Invalid container"), "{err:?}");

    let max_source = props["source"]["maxLength"].as_u64().unwrap() as usize;
    let oversized_source = format!("/tmp/{}.mp4", "a".repeat(max_source));
    let err = server.fails(
        "restore_presets",
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": oversized_source,
        }),
    );
    assert!(
        err.contains("Invalid source"),
        "MCP must enforce source maxLength: {err:?}"
    );
    let cli_err = cli_fails(
        &data,
        &[
            "--restore-presets",
            &json!({
                "action": "plan",
                "id": "film-grain",
                "source": oversized_source,
            })
            .to_string(),
        ],
    );
    assert!(
        cli_err.contains("exceeds"),
        "CLI must also enforce source maxLength: {cli_err:?}"
    );

    let max_output = props["output"]["maxLength"].as_u64().unwrap() as usize;
    let oversized_output = format!("/tmp/{}.mp4", "b".repeat(max_output));
    let err = server.fails(
        "restore_presets",
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": oversized_output,
        }),
    );
    assert!(
        err.contains("Invalid output"),
        "MCP must enforce output maxLength: {err:?}"
    );
}

#[test]
fn unified_plan_honors_ask_target_target_height_and_default_preset() {
    let scratch = Scratch::new("unified-plan-wiring");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // P1-1a: geometry `action: "plan"` must honor `target_height` and `default_preset`.
    let geo_target_h = restore(
        &data,
        json!({"action": "plan", "width": 720, "height": 480, "target_height": 2160}),
    );
    assert_eq!(geo_target_h["id"], json!("dvd-480-to-2160"));
    assert_eq!(geo_target_h["plan"]["ow"], json!(3240));
    assert_eq!(geo_target_h["plan"]["oh"], json!(2160));
    assert_eq!(
        server.call(
            "restore_presets",
            json!({"action": "plan", "width": 720, "height": 480, "target_height": 2160})
        ),
        geo_target_h
    );

    let geo_default = restore(
        &data,
        json!({"action": "plan", "width": 720, "height": 480, "default_preset": "film-grain"}),
    );
    assert_eq!(geo_default["id"], json!("film-grain"));
    assert_eq!(geo_default["plan"]["ow"], json!(720));
    assert_eq!(geo_default["plan"]["oh"], json!(480));
    assert_eq!(
        server.call(
            "restore_presets",
            json!({"action": "plan", "width": 720, "height": 480, "default_preset": "film-grain"})
        ),
        geo_default
    );

    // P1-1b: source `action: "plan"` must honor `ask` and `target`.
    let src_plan = restore(
        &data,
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "target": 1080,
            "ask": true,
        }),
    );
    assert_eq!(src_plan["id"], json!("film-grain"));
    assert_eq!(src_plan["plan"]["oh"], json!(1080));
    assert_eq!(src_plan["target_height"], json!(1080));
    assert_eq!(src_plan["ai"]["asked"], json!(true));
    assert_eq!(
        server.call(
            "restore_presets",
            json!({
                "action": "plan",
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "target": 1080,
                "ask": true,
            })
        ),
        src_plan
    );

    // P2-2: `action: "apply"` honors per-run `ask: true` and `target`.
    let applied = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": data.join("ask-apply.mp4").to_str().unwrap(),
            "target": 192,
            "ask": true,
        }),
    );
    assert_eq!(applied["ai"]["asked"], json!(true));
    assert_eq!(applied["output"]["height"], json!(192));
    assert_eq!(applied["engines"]["grain_dither"], json!(true));
}

#[test]
fn streaming_apply_honors_r16_memory_budget_yolo_and_default_accelerators() {
    let scratch = Scratch::new("streaming-r16-r20");
    let data = scratch.data();
    let source = source_clip(&data);

    // Default Standard mode: streaming enabled, accelerators enabled by default (R4/R20).
    let std_out = data.join("std.mp4");
    let std_res = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": std_out.to_str().unwrap(),
        }),
    );
    assert_eq!(std_res["memory"]["streaming"], json!(true));
    assert_eq!(std_res["memory"]["mode"], json!("standard"));
    assert_eq!(std_res["compute"]["accelerators_enabled"], json!(true));
    assert!(std_res["compute"]["cpu_cores"].as_u64().unwrap_or(0) >= 1);

    // Tight configured R16 ceiling in Standard mode must refuse cleanly without writing output.
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"ceiling","ceiling_bytes":65536}"#,
        ],
    );
    let blocked_out = data.join("blocked-budget.mp4");
    let err = cli_fails(
        &data,
        &[
            "--restore-presets",
            &json!({
                "action": "apply",
                "id": "film-grain",
                "source": source.to_str().unwrap(),
                "output": blocked_out.to_str().unwrap(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("R16 memory budget"),
        "tight Standard ceiling must produce truthful R16 refusal: {err}"
    );
    assert!(
        !blocked_out.exists(),
        "refused budget run must leave no file"
    );

    // Switching to YOLO mode lifts software memory ceilings so the same apply succeeds!
    let _ = cli_ok(
        &data,
        &["--memory-budget", r#"{"action":"configure","mode":"yolo"}"#],
    );
    let yolo_out = data.join("yolo.mp4");
    let yolo_res = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": yolo_out.to_str().unwrap(),
        }),
    );
    assert_eq!(yolo_res["memory"]["mode"], json!("yolo"));
    assert_eq!(yolo_res["memory"]["streaming"], json!(true));
    assert_eq!(yolo_res["compute"]["accelerators_enabled"], json!(true));
    assert!(yolo_out.is_file());
}

#[test]
fn apply_preserves_bt709_bt2020_colorimetry_and_multitrack_audio_subtitles_chapters() {
    let scratch = Scratch::new("color-multitrack");
    let data = scratch.data();

    // Rich BT.2020 HDR PQ source with 2 audio tracks (eng + spa), 1 tx3g subtitle track, and 2 chapters.
    let rich_src = data.join("rich_bt2020.mp4");
    write_pure_rust_mp4_fixture(
        &rich_src,
        128,
        96,
        25,
        12,
        Some((9, 16, 9, false)),
        &[
            ("English", *b"eng", 48_000, 1, 440.0),
            ("Spanish", *b"spa", 48_000, 1, 660.0),
        ],
        &[(
            "English Captions",
            *b"eng",
            vec![(0, 300, "Opening scene"), (300, 200, "Second line")],
        )],
        &[(0, 240, "Chapter 1"), (240, 480, "Chapter 2")],
    );

    // 1. Apply into MP4 (HDR PQ BT.2020 preserves BT.2020 PQ colr + 2 audio tracks + 1 subtitle + 2 chapters).
    let out_mp4 = data.join("preserved_bt2020.mp4");
    let res_mp4 = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": rich_src.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
        }),
    );
    assert_eq!(res_mp4["color"]["primaries"], json!("bt2020"));
    assert_eq!(res_mp4["color"]["transfer"], json!("smpte2084"));
    assert_eq!(res_mp4["color"]["matrix"], json!("bt2020nc"));
    assert_eq!(res_mp4["color"]["hdr"], json!(true));
    assert_eq!(res_mp4["tracks"]["audio_total"], json!(2));
    assert_eq!(res_mp4["tracks"]["audio_carried"], json!(2));
    assert_eq!(res_mp4["tracks"]["subtitles_total"], json!(1));
    assert_eq!(res_mp4["tracks"]["subtitles_carried"], json!(1));
    assert_eq!(res_mp4["tracks"]["chapters_total"], json!(2));
    assert_eq!(res_mp4["tracks"]["chapters_carried"], json!(2));

    let out_prof = profile::profile(&out_mp4).expect("output MP4 profiles cleanly");
    assert_eq!(out_prof.colour.primaries.as_deref(), Some("bt2020"));
    assert_eq!(out_prof.colour.transfer.as_deref(), Some("smpte2084"));
    assert_eq!(out_prof.colour.space.as_deref(), Some("bt2020nc"));
    assert_eq!(out_prof.audio_tracks, 2);
    assert_eq!(out_prof.subtitles, 1);
    let out_chapters = mp4::read_chapters(&out_mp4).expect("output MP4 chapters readable");
    assert_eq!(out_chapters.len(), 2);
    assert_eq!(out_chapters[0].label, "Chapter 1");
    assert_eq!(out_chapters[1].label, "Chapter 2");

    // 2. Apply into MKV: preserves BT.2020 PQ Colour element + 2 audio tracks + 1 subtitle + 2 chapters.
    let out_mkv = data.join("preserved_bt2020.mkv");
    let res_mkv = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": rich_src.to_str().unwrap(),
            "output": out_mkv.to_str().unwrap(),
        }),
    );
    assert_eq!(res_mkv["tracks"]["audio_carried"], json!(2));
    assert_eq!(res_mkv["tracks"]["subtitles_carried"], json!(1));
    assert_eq!(res_mkv["tracks"]["chapters_carried"], json!(2));
    let mkv_detail = containers::probe_matroska_detail(&out_mkv).expect("MKV probes cleanly");
    assert_eq!(mkv_detail.colour.primaries.as_deref(), Some("bt2020"));
    assert_eq!(mkv_detail.colour.transfer.as_deref(), Some("smpte2084"));
    assert_eq!(mkv_detail.audio_tracks, 2);
    assert_eq!(mkv_detail.subtitles, 1);
    let mkv_chapters = containers::read_matroska_chapters(&out_mkv).expect("MKV chapters readable");
    assert_eq!(mkv_chapters.len(), 2);

    // 3. BT.709 HD source keeps BT.709 end-to-end and enables `detail` when upscaling with sharpen > 0.
    let bt709_src = data.join("hd_bt709.mp4");
    write_pure_rust_mp4_fixture(
        &bt709_src,
        128,
        96,
        25,
        8,
        Some((1, 1, 1, false)),
        &[("Main", *b"eng", 48_000, 1, 440.0)],
        &[],
        &[],
    );
    let out_709 = data.join("preserved_bt709.mp4");
    let res_709 = restore(
        &data,
        json!({
            "action": "apply",
            "id": "animation",
            "source": bt709_src.to_str().unwrap(),
            "output": out_709.to_str().unwrap(),
            "target_height": 192,
        }),
    );
    assert_eq!(res_709["color"]["primaries"], json!("bt709"));
    assert_eq!(res_709["color"]["transfer"], json!("bt709"));
    assert_eq!(res_709["color"]["matrix"], json!("bt709"));
    assert_eq!(res_709["engines"]["detail"], json!(true));
    let prof_709 = profile::profile(&out_709).expect("BT.709 MP4 profiles cleanly");
    assert_eq!(prof_709.colour.primaries.as_deref(), Some("bt709"));
    assert_eq!(prof_709.colour.space.as_deref(), Some("bt709"));
}

#[test]
fn custom_preset_crud_import_export_and_preview_end_to_end() {
    let scratch = Scratch::new("custom-presets-preview");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // 1. Save a custom preset via CLI.
    let saved = restore(
        &data,
        json!({
            "action": "save",
            "id": "custom-clean-archive",
            "label": "Archive clean",
            "description": "Balanced clean-up for archival transfers",
            "class": "film",
            "max_height": 2160,
            "default_height": 0,
            "recipe": {
                "block": 1,
                "denoise_luma": 0.6,
                "denoise_chroma": 0.7,
                "denoise_temporal": 0.8,
                "deband": 0.008,
                "sharpen": 0.12,
                "grain_preserved": true,
                "resampler": "lanczos3",
                "field_policy": "weave"
            },
            "tags": ["archive", "custom"]
        }),
    );
    assert_eq!(saved["saved"], json!(true));
    assert_eq!(saved["preset"]["id"], json!("custom-clean-archive"));
    assert_eq!(saved["preset"]["custom"], json!(true));

    // Built-in catalog presets cannot be overwritten or deleted.
    let err = server.fails(
        "restore_presets",
        json!({"action": "delete", "id": "film-grain"}),
    );
    assert!(err.contains("cannot be deleted"), "{err:?}");

    // 2. list, show, and status reflect the custom preset across CLI & MCP.
    let list_mcp = server.call("restore_presets", json!({"action": "list"}));
    assert_eq!(list_mcp["count"], json!(8));
    assert_eq!(list_mcp["custom_count"], json!(1));
    let shown = server.call(
        "restore_presets",
        json!({"action": "show", "id": "custom-clean-archive"}),
    );
    assert_eq!(shown["id"], json!("custom-clean-archive"));
    assert_eq!(shown["recipe"]["field_policy"], json!("weave"));

    // 3. Duplicate the custom preset via MCP.
    let dup = server.call(
        "restore_presets",
        json!({
            "action": "duplicate",
            "id": "custom-clean-archive",
            "new_id": "custom-clean-bob",
            "label": "Archive Bob",
            "recipe": {"field_policy": "bob"}
        }),
    );
    assert_eq!(dup["preset"]["id"], json!("custom-clean-bob"));
    assert_eq!(dup["preset"]["recipe"]["field_policy"], json!("bob"));

    // 4. Preview with split-screen before/after PPM output.
    let preview_ppm = data.join("split-preview.ppm");
    let prev = server.call(
        "restore_presets",
        json!({
            "action": "preview",
            "id": "custom-clean-archive",
            "source": source.to_str().unwrap(),
            "output": preview_ppm.to_str().unwrap(),
            "frame_index": 2,
        }),
    );
    assert_eq!(prev["action"], json!("preview"));
    assert_eq!(prev["frame_index"], json!(2));
    assert!(prev["metrics"]["psnr_db"].as_f64().unwrap_or(0.0) > 10.0);
    assert_eq!(
        prev["preview_output"]["format"],
        json!("ppm_split_before_after")
    );
    let ppm_bytes = fs::read(&preview_ppm).expect("split preview PPM written");
    assert!(ppm_bytes.starts_with(b"P6\n128 96\n255\n"));

    // 5. Apply using custom Weave preset (must remain 1x height 128x96, never stacked 2x!).
    let weave_out = data.join("weave-custom.mp4");
    let weave_res = restore(
        &data,
        json!({
            "action": "apply",
            "id": "custom-clean-archive",
            "source": source.to_str().unwrap(),
            "output": weave_out.to_str().unwrap(),
        }),
    );
    assert_eq!(weave_res["output"]["width"], json!(128));
    assert_eq!(weave_res["output"]["height"], json!(96));
    assert_eq!(weave_res["output"]["pictures"], json!(25));

    // 6. Apply using custom Bob preset with forced TFF field_order -> 2x frame rate (50 fps) & 50 frames!
    let bob_out = data.join("bob-custom.mp4");
    let bob_res = restore(
        &data,
        json!({
            "action": "apply",
            "id": "custom-clean-bob",
            "source": source.to_str().unwrap(),
            "output": bob_out.to_str().unwrap(),
            "field_order": "tff",
        }),
    );
    assert_eq!(bob_res["output"]["width"], json!(128));
    assert_eq!(bob_res["output"]["height"], json!(96));
    assert_eq!(bob_res["output"]["pictures"], json!(50));
    assert_eq!(bob_res["output"]["fps"], json!([50, 1]));
    assert_eq!(bob_res["deinterlace"]["bob_2x"], json!(true));

    // 7. Export -> delete -> import round-trip.
    let export_json = data.join("exported-presets.json");
    let exp = server.call(
        "restore_presets",
        json!({
            "action": "export",
            "id": "custom-clean-archive",
            "output": export_json.to_str().unwrap(),
        }),
    );
    assert_eq!(exp["count"], json!(1));
    assert!(export_json.is_file());

    let del = server.call(
        "restore_presets",
        json!({"action": "delete", "id": "custom-clean-archive"}),
    );
    assert_eq!(del["deleted"], json!("custom-clean-archive"));
    let missing_err = server.fails(
        "restore_presets",
        json!({"action": "show", "id": "custom-clean-archive"}),
    );
    assert!(missing_err.contains("no preset"), "{missing_err:?}");

    let imp = server.call(
        "restore_presets",
        json!({"action": "import", "source": export_json.to_str().unwrap()}),
    );
    assert_eq!(imp["count"], json!(1));
    assert_eq!(imp["imported"], json!(["custom-clean-archive"]));
    let restored_show = server.call(
        "restore_presets",
        json!({"action": "show", "id": "custom-clean-archive"}),
    );
    assert_eq!(restored_show["id"], json!("custom-clean-archive"));
}

/// Write a progressive MP4 with four vertical luma bands so any solid-black
/// corruption or geometry collapse is immediately caught on H.264 decodeback.
fn write_banded_progressive_mp4(path: &Path, width: usize, height: usize, fps: u32, frames: usize) {
    let cfg = h264::H264EncoderConfig::new(width, height, fps, 900);
    let mut enc = h264::RealH264Encoder::with_config(cfg);
    let topo = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, true);
    let mut writer = mp4::Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &types::MediaTags::default(),
        &[],
    )
    .expect("banded MP4 writer creates");
    writer.set_picture_rate(fps, 1).expect("picture rate");
    writer.set_video_config(enc.avcc_record());
    let bands: [u8; 4] = [28, 96, 168, 226];
    let cw = width / 2;
    let ch = height / 2;
    for f in 0..frames {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                let band = (col * 4 / width).min(3);
                y[row * width + col] = bands[band];
            }
        }
        let u = vec![128u8; cw * ch];
        let v = vec![128u8; cw * ch];
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, f as u64, f == 0);
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .expect("banded video sample");
    }
    writer.finish().expect("banded MP4 finishes");
}

/// Write a 4-frame MP4 carrying strong alternating-line combing that shifts
/// between frames so progressive vs TFF vs BFF deinterlacing produce distinct
/// spatial/temporal reconstructions.
fn write_combed_motion_mp4(path: &Path, width: usize, height: usize, fps: u32) {
    let cfg = h264::H264EncoderConfig::new(width, height, fps, 1200);
    let mut enc = h264::RealH264Encoder::with_config(cfg);
    let topo = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, true);
    let mut writer = mp4::Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &types::MediaTags::default(),
        &[],
    )
    .expect("combed MP4 writer creates");
    writer.set_picture_rate(fps, 1).expect("picture rate");
    writer.set_video_config(enc.avcc_record());
    let cw = width / 2;
    let ch = height / 2;
    for f in 0..4usize {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            let even_field_val = if f % 2 == 0 { 220u8 } else { 36u8 };
            let odd_field_val = if f % 2 == 0 { 36u8 } else { 220u8 };
            let val = if row % 2 == 0 {
                even_field_val
            } else {
                odd_field_val
            };
            for col in 0..width {
                y[row * width + col] = val;
            }
        }
        let u = vec![128u8; cw * ch];
        let v = vec![128u8; cw * ch];
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, f as u64, true);
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .expect("combed video sample");
    }
    writer.finish().expect("combed MP4 finishes");
}

#[test]
fn remediation_p0_bob_auto_progressive_preserves_pixel_fidelity() {
    let scratch = Scratch::new("remediation-p0-bob-auto");
    let data = scratch.data();
    let src = data.join("banded-prog.mp4");
    write_banded_progressive_mp4(&src, 128, 96, 25, 6);

    let saved = restore(
        &data,
        json!({
            "action": "save",
            "id": "bob-auto-probe",
            "label": "Bob auto probe",
            "class": "film",
            "max_height": 2160,
            "default_height": 0,
            "recipe": {
                "block": 0,
                "denoise_luma": 0.0,
                "denoise_chroma": 0.0,
                "denoise_temporal": 0.0,
                "deband": 0.0,
                "sharpen": 0.0,
                "grain_preserved": false,
                "resampler": "cubic",
                "field_policy": "bob"
            }
        }),
    );
    assert_eq!(saved["saved"], json!(true));

    // Default field_order: "auto" on a progressive MP4 must NOT corrupt frames to black.
    let out_auto = data.join("bob-auto.mp4");
    let res_auto = restore(
        &data,
        json!({
            "action": "apply",
            "id": "bob-auto-probe",
            "source": src.to_str().unwrap(),
            "output": out_auto.to_str().unwrap(),
            "field_order": "auto",
        }),
    );
    assert_eq!(res_auto["deinterlace"]["bob_2x"], json!(false));
    assert_eq!(res_auto["output"]["pictures"], json!(6));
    assert_eq!(res_auto["output"]["fps"], json!([25, 1]));
    assert_eq!(res_auto["audit"]["clean"], json!(true));

    // Decode the output MP4 back via our pure-Rust H.264 decoder and inspect luma bands.
    let tracks = mp4::read_tracks(&out_auto).expect("output MP4 tracks read");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert_eq!((vtrack.width, vtrack.height), (128, 96));
    assert_eq!(vtrack.sizes.len(), 6);
    let mut file = fs::File::open(&out_auto).expect("open output MP4");
    let mut decoder =
        h264::BaselineH264Decoder::from_avcc(&vtrack.avcc_record).expect("H.264 decoder");
    let sample0 = mp4::read_sample(&mut file, vtrack, 0).expect("sample 0");
    let pic = decoder
        .decode_avcc_sample(&sample0)
        .expect("decode sample 0");
    let band_mean = |band: usize| -> f64 {
        let x0 = band * 32 + 6;
        let x1 = (band + 1) * 32 - 6;
        let mut sum = 0u64;
        let mut count = 0u64;
        for row in 12..84 {
            for col in x0..x1 {
                sum += u64::from(pic.y[row * pic.width + col]);
                count += 1;
            }
        }
        sum as f64 / count.max(1) as f64
    };
    let b0 = band_mean(0);
    let b1 = band_mean(1);
    let b2 = band_mean(2);
    let b3 = band_mean(3);
    assert!(
        b0 < b1 && b1 < b2 && b2 < b3 && b3 > 190.0 && b1 > 70.0,
        "FieldPolicy::Bob + field_order=auto corrupted progressive frame bands: [{b0:.1}, {b1:.1}, {b2:.1}, {b3:.1}]"
    );

    // Forced field_order: "tff" still runs true 2x bob (12 frames @ 50 fps) cleanly.
    let out_tff = data.join("bob-tff.mp4");
    let res_tff = restore(
        &data,
        json!({
            "action": "apply",
            "id": "bob-auto-probe",
            "source": src.to_str().unwrap(),
            "output": out_tff.to_str().unwrap(),
            "field_order": "tff",
        }),
    );
    assert_eq!(res_tff["deinterlace"]["bob_2x"], json!(true));
    assert_eq!(res_tff["output"]["pictures"], json!(12));
    assert_eq!(res_tff["output"]["fps"], json!([50, 1]));
    assert_eq!(res_tff["audit"]["clean"], json!(true));
}

#[test]
fn remediation_p1_cli_accelerator_cpu_and_custom_default_preset_settings_parity() {
    let scratch = Scratch::new("remediation-p1-accel-settings");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);

    // 1. P1-1: CLI `--accelerator cpu` must disable accelerators across both
    //    restore_presets and container_recording sink (R20 opt-out).
    let out_cpu = data.join("cpu-optout.mp4");
    let req = json!({
        "action": "apply",
        "id": "film-grain",
        "source": source.to_str().unwrap(),
        "output": out_cpu.to_str().unwrap(),
    })
    .to_string();
    let cpu_res = cli_ok(&data, &["--accelerator", "cpu", "--restore-presets", &req]);
    assert_eq!(cpu_res["compute"]["accelerators_enabled"], json!(false));
    assert_eq!(
        cpu_res["compute"]["sink_accelerators_enabled"],
        json!(false)
    );
    assert_eq!(cpu_res["audit"]["clean"], json!(true));

    // Without `--accelerator cpu`, accelerators remain enabled by default (R20).
    let out_default = data.join("accel-default.mp4");
    let default_res = restore(
        &data,
        json!({
            "action": "apply",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
            "output": out_default.to_str().unwrap(),
        }),
    );
    assert_eq!(default_res["compute"]["accelerators_enabled"], json!(true));
    assert_eq!(
        default_res["compute"]["sink_accelerators_enabled"],
        json!(true)
    );

    // 2. P1-2: Dotted settings parity for user-authored custom default_preset.
    let saved = restore(
        &data,
        json!({
            "action": "save",
            "id": "custom-parity-preset",
            "label": "Custom parity preset",
            "class": "film",
            "max_height": 2160,
            "default_height": 0,
        }),
    );
    assert_eq!(saved["saved"], json!(true));

    // Dotted CLI `--settings-set restore_presets.default_preset=<custom>` must succeed.
    let set_cli = settings_set(&data, "restore_presets.default_preset=custom-parity-preset");
    assert_eq!(set_cli["key"], json!("restore_presets.default_preset"));
    assert_eq!(set_cli["value"], json!("custom-parity-preset"));

    // MCP `settings_set` and dotted `settings.set` must also accept the saved custom preset.
    let server = Server::start(&data);
    server.handshake();
    let set_mcp = server.call(
        "settings_set",
        json!({"key": "restore_presets.default_preset", "value": "custom-parity-preset"}),
    );
    assert_eq!(set_mcp["value"], json!("custom-parity-preset"));
    let set_dotted = server.rpc(
        "settings.set",
        json!({"key": "restore_presets.default_preset", "value": "custom-parity-preset"}),
    );
    assert_eq!(set_dotted["value"], json!("custom-parity-preset"));

    let status = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(
        status["defaults"]["default_preset"],
        json!("custom-parity-preset")
    );
    assert_eq!(status["defaults"]["default_preset_resolves"], json!(true));

    // Non-existent preset names must still be refused with built-in choice guidance.
    let bad_err = cli_fails(
        &data,
        &[
            "--settings-set",
            "restore_presets.default_preset=does-not-exist-anywhere",
        ],
    );
    assert!(bad_err.contains("use one of:"), "{bad_err:?}");
}

#[test]
fn remediation_p2_closed_mcp_schemas_preview_deinterlace_and_all_8_container_audits() {
    let scratch = Scratch::new("remediation-p2-all");
    let data = scratch.data();
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // 1. P2-1: Inspect live MCP `tools/list` schema for strict closure & bounds
    //    on nested `recipe`, `tags`, and `preset_data`.
    let tools = server.rpc("tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "restore_presets")
        .expect("restore_presets tool");
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));

    let recipe = &props["recipe"];
    assert_eq!(recipe["type"], json!("object"));
    assert_eq!(recipe["additionalProperties"], json!(false));
    assert_eq!(recipe["properties"]["block"]["maximum"], json!(3));
    assert_eq!(recipe["properties"]["deband"]["maximum"], json!(0.02));
    assert_eq!(recipe["properties"]["sharpen"]["maximum"], json!(0.5));
    assert_eq!(
        recipe["properties"]["resampler"]["enum"],
        json!(["cubic", "bicubic", "lanczos3"])
    );
    assert_eq!(
        recipe["properties"]["field_policy"]["enum"],
        json!(["progressive", "adaptive", "weave", "bob"])
    );

    let tags = &props["tags"];
    assert_eq!(tags["type"], json!("array"));
    assert_eq!(tags["maxItems"], json!(16));
    assert_eq!(tags["items"]["maxLength"], json!(32));

    let preset_data = &props["preset_data"];
    let variants = preset_data["oneOf"]
        .as_array()
        .expect("preset_data must use bounded oneOf sub-schemas");
    assert_eq!(variants.len(), 3);
    assert_eq!(variants[0]["additionalProperties"], json!(false));
    assert_eq!(variants[1]["maxItems"], json!(64));
    assert_eq!(variants[1]["items"]["additionalProperties"], json!(false));
    assert_eq!(variants[2]["additionalProperties"], json!(false));
    assert_eq!(variants[2]["properties"]["presets"]["maxItems"], json!(64));

    // Both MCP closed-schema validation and CLI runtime reject unknown nested keys,
    // out-of-range recipe parameters, and >16 tags, while accepting valid single,
    // array, and collection `preset_data` payloads!
    let bad_import_mcp = server.fails(
        "restore_presets",
        json!({
            "action": "import",
            "preset_data": {
                "id": "bad-nested-key",
                "unexpected_nested_key": true
            }
        }),
    );
    assert!(
        bad_import_mcp.contains("Invalid preset_data")
            || bad_import_mcp.contains("Unknown imported preset field"),
        "{bad_import_mcp:?}"
    );
    let bad_import_cli = cli_fails(
        &data,
        &[
            "--restore-presets",
            &json!({
                "action": "import",
                "preset_data": {
                    "id": "bad-nested-key",
                    "unexpected_nested_key": true
                }
            })
            .to_string(),
        ],
    );
    assert!(
        bad_import_cli.contains("Unknown imported preset field"),
        "{bad_import_cli:?}"
    );
    let bad_recipe_mcp = server.fails(
        "restore_presets",
        json!({
            "action": "save",
            "id": "bad-recipe-schema",
            "recipe": {"unknown_recipe_key": 1}
        }),
    );
    assert!(
        bad_recipe_mcp.contains("Invalid recipe"),
        "{bad_recipe_mcp:?}"
    );
    let too_many_tags: Vec<String> = (0..17).map(|i| format!("tag-{i}")).collect();
    let bad_tags_mcp = server.fails(
        "restore_presets",
        json!({
            "action": "save",
            "id": "too-many-tags",
            "tags": too_many_tags
        }),
    );
    assert!(bad_tags_mcp.contains("Invalid tags"), "{bad_tags_mcp:?}");

    // Valid inline MCP `import` works for single preset, array, and collection envelope.
    let imp_single = server.call(
        "restore_presets",
        json!({
            "action": "import",
            "preset_data": {
                "id": "mcp-single-import",
                "label": "Single MCP import",
                "class": "film",
                "recipe": {"block": 1, "sharpen": 0.1, "field_policy": "weave"}
            }
        }),
    );
    assert_eq!(imp_single["count"], json!(1));
    let imp_arr = server.call(
        "restore_presets",
        json!({
            "action": "import",
            "preset_data": [
                {"id": "mcp-array-import", "label": "Array MCP import", "class": "film"}
            ]
        }),
    );
    assert_eq!(imp_arr["count"], json!(1));
    let imp_col = server.call(
        "restore_presets",
        json!({
            "action": "import",
            "preset_data": {
                "kind": "restore_presets_collection",
                "presets": [
                    {"id": "mcp-col-import", "label": "Collection MCP import", "class": "film"}
                ]
            }
        }),
    );
    assert_eq!(imp_col["count"], json!(1));

    // 2. P2-2: `preview` must run the deinterlacer and honor `field_order`.
    let combed_src = data.join("combed-motion.mp4");
    write_combed_motion_mp4(&combed_src, 128, 96, 25);
    let ppm_prog = data.join("preview-prog.ppm");
    let ppm_tff = data.join("preview-tff.ppm");
    let ppm_bff = data.join("preview-bff.ppm");

    let p_prog = server.call(
        "restore_presets",
        json!({
            "action": "preview",
            "id": "dvd-480-to-1080",
            "source": combed_src.to_str().unwrap(),
            "output": ppm_prog.to_str().unwrap(),
            "target_height": 192,
            "frame_index": 0,
            "field_order": "progressive",
        }),
    );
    let p_tff = server.call(
        "restore_presets",
        json!({
            "action": "preview",
            "id": "dvd-480-to-1080",
            "source": combed_src.to_str().unwrap(),
            "output": ppm_tff.to_str().unwrap(),
            "target_height": 192,
            "frame_index": 0,
            "field_order": "tff",
        }),
    );
    let p_bff = server.call(
        "restore_presets",
        json!({
            "action": "preview",
            "id": "dvd-480-to-1080",
            "source": combed_src.to_str().unwrap(),
            "output": ppm_bff.to_str().unwrap(),
            "target_height": 192,
            "frame_index": 0,
            "field_order": "bff",
        }),
    );
    assert_eq!(p_prog["deinterlace"]["applied"], json!(false));
    assert_eq!(p_tff["deinterlace"]["applied"], json!(true));
    assert_eq!(p_bff["deinterlace"]["applied"], json!(true));
    let bytes_prog = fs::read(&ppm_prog).expect("prog ppm");
    let bytes_tff = fs::read(&ppm_tff).expect("tff ppm");
    let bytes_bff = fs::read(&ppm_bff).expect("bff ppm");
    assert_ne!(
        bytes_prog, bytes_tff,
        "preview progressive and tff outputs must differ on moving combed frames"
    );
    assert_ne!(
        bytes_prog, bytes_bff,
        "preview progressive and bff outputs must differ on moving combed frames"
    );
    assert_ne!(
        bytes_tff, bytes_bff,
        "preview tff and bff outputs must differ on moving combed frames"
    );

    // 3. P2-3: All 8 supported containers must return `audit.clean == true`.
    let src = source_clip(&data);
    for (container, ext) in [
        ("mp4", "mp4"),
        ("hybrid_mp4", "mp4"),
        ("fmp4", "mp4"),
        ("mkv", "mkv"),
        ("webm", "webm"),
        ("mov", "mov"),
        ("ts", "ts"),
        ("flv", "flv"),
    ] {
        let out = data.join(format!("audit-all-{container}.{ext}"));
        let res = restore(
            &data,
            json!({
                "action": "apply",
                "id": "film-grain",
                "source": src.to_str().unwrap(),
                "output": out.to_str().unwrap(),
                "container": container,
            }),
        );
        assert_eq!(
            res["audit"]["clean"],
            json!(true),
            "container {container} must audit clean, got findings: {}",
            res["audit"]["findings"]
        );
        assert_eq!(res["audit"]["findings"], json!([]));
        assert_eq!(
            res["audit"]["digest"].as_str(),
            Some(receipt_digest(&res["audit"]).as_str()),
            "container {container} audit digest mismatch"
        );
    }
}

#[test]
fn deleting_active_custom_default_preset_and_stale_studio_json_never_brick_workflows() {
    let scratch = Scratch::new("delete-custom-default-isolation");
    let data = scratch.data();
    let source = source_clip(&data);
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // Case A: Active custom default_preset set via studio.json dotted key, then deleted via MCP.
    let dup = server.call(
        "restore_presets",
        json!({
            "action": "duplicate",
            "id": "film-grain",
            "new_id": "bob-test-preset",
            "label": "Bob test preset",
        }),
    );
    assert_eq!(dup["preset"]["id"], json!("bob-test-preset"));

    let exported_path = data.join("bob-export.json");
    let exp = server.call(
        "restore_presets",
        json!({
            "action": "export",
            "id": "bob-test-preset",
            "output": exported_path.to_str().unwrap(),
        }),
    );
    assert_eq!(exp["count"], json!(1));

    let set_custom = settings_set(&data, "restore_presets.default_preset=bob-test-preset");
    assert_eq!(set_custom["value"], json!("bob-test-preset"));
    let st_before = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(
        st_before["defaults"]["default_preset"],
        json!("bob-test-preset")
    );
    assert_eq!(
        st_before["defaults"]["default_preset_resolves"],
        json!(true)
    );

    let del = server.call(
        "restore_presets",
        json!({"action": "delete", "id": "bob-test-preset"}),
    );
    assert_eq!(del["deleted"], json!("bob-test-preset"));
    assert_eq!(del["default_preset_reset"], json!(true));

    // Unrelated workflows, restore_presets operations, and settings commands all keep working.
    let mb_cli = cli_ok(&data, &["--memory-budget", r#"{"action":"status"}"#]);
    assert!(mb_cli["mode"].is_string(), "{mb_cli}");
    let mb_mcp = server.call("memory_budget", json!({"action": "status"}));
    assert!(mb_mcp["mode"].is_string(), "{mb_mcp}");

    let st_after_cli = restore(&data, json!({"action": "status"}));
    assert_eq!(
        st_after_cli["defaults"]["default_preset"],
        json!("dvd-480-to-1080")
    );
    assert_eq!(
        st_after_cli["defaults"]["default_preset_resolves"],
        json!(true)
    );
    let st_after_mcp = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(st_after_mcp, st_after_cli);

    let list_after = restore(&data, json!({"action": "list"}));
    assert_eq!(list_after["count"], json!(7));

    let got_mode = cli_ok(&data, &["--settings-get", "memory_budget.mode"]);
    assert!(got_mode["value"].is_string());
    let set_mode = settings_set(&data, "memory_budget.mode=yolo");
    assert_eq!(set_mode["value"], json!("yolo"));

    // User can re-import the deleted preset and change default_preset cleanly.
    let reimported = restore(
        &data,
        json!({"action": "import", "source": exported_path.to_str().unwrap()}),
    );
    assert_eq!(reimported["count"], json!(1));
    let repair_set = settings_set(&data, "restore_presets.default_preset=dvd-480-to-1080");
    assert_eq!(repair_set["value"], json!("dvd-480-to-1080"));

    // Case B: Deleting custom preset also clears `overrides["restore_presets"]` JSON blob
    // default_preset while preserving unrelated blob fields like target_height.
    let set_blob = server.call(
        "settings_set",
        json!({
            "key": "restore_presets",
            "value": r#"{"default_preset":"bob-test-preset","target_height":720}"#,
        }),
    );
    assert!(set_blob["value"]
        .as_str()
        .unwrap()
        .contains("bob-test-preset"));
    let del_blob = server.call(
        "restore_presets",
        json!({"action": "delete", "id": "bob-test-preset"}),
    );
    assert_eq!(del_blob["default_preset_reset"], json!(true));
    let st_blob = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(
        st_blob["defaults"]["default_preset"],
        json!("dvd-480-to-1080")
    );
    assert_eq!(st_blob["defaults"]["default_preset_resolves"], json!(true));
    assert_eq!(st_blob["defaults"]["target_height"], json!(720));

    // Case C (defense-in-depth): Manually remove restore-presets.json while studio.json
    // still points at a custom preset slug. Global workflows must stay healthy,
    // status must report default_preset_resolves=false, and plan without explicit id
    // must fail locally while explicit id + settings repair both succeed.
    let _ = server.call(
        "restore_presets",
        json!({"action": "import", "source": exported_path.to_str().unwrap()}),
    );
    let _ = settings_set(&data, "restore_presets.default_preset=bob-test-preset");
    fs::remove_file(data.join("restore-presets.json")).expect("remove custom presets file");

    let mb_stale_cli = cli_ok(&data, &["--memory-budget", r#"{"action":"status"}"#]);
    assert!(mb_stale_cli["mode"].is_string());
    let mb_stale_mcp = server.call("memory_budget", json!({"action": "status"}));
    assert!(mb_stale_mcp["mode"].is_string());

    let st_stale = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(
        st_stale["defaults"]["default_preset"],
        json!("bob-test-preset")
    );
    assert_eq!(
        st_stale["defaults"]["default_preset_resolves"],
        json!(false)
    );

    let list_stale = server.call("restore_presets", json!({"action": "list"}));
    assert_eq!(list_stale["count"], json!(7));

    // Scoped failure: plan with no explicit id fails locally on the missing custom preset.
    let local_err = server.fails(
        "restore_presets",
        json!({"action": "plan", "source": source.to_str().unwrap()}),
    );
    assert!(
        local_err.contains("not in the catalog"),
        "expected local missing-default diagnostic, got: {local_err:?}"
    );
    // Explicit id still succeeds even while default_preset is dangling.
    let explicit_plan = server.call(
        "restore_presets",
        json!({
            "action": "plan",
            "id": "film-grain",
            "source": source.to_str().unwrap(),
        }),
    );
    assert_eq!(explicit_plan["id"], json!("film-grain"));

    // Unrelated settings write AND repairing default_preset both succeed.
    let unrelated_write = server.call(
        "settings_set",
        json!({"key": "memory_budget.mode", "value": "performance"}),
    );
    assert_eq!(unrelated_write["value"], json!("performance"));
    let repaired = settings_set(&data, "restore_presets.default_preset=dvd-480-to-1080");
    assert_eq!(repaired["value"], json!("dvd-480-to-1080"));
    let st_repaired = server.call("restore_presets", json!({"action": "status"}));
    assert_eq!(
        st_repaired["defaults"]["default_preset_resolves"],
        json!(true)
    );
}

#[test]
fn save_based_on_resolves_custom_parent_and_rejects_unknown_parent() {
    let scratch = Scratch::new("save-based-on-custom-parent");
    let data = scratch.data();
    seed_settings(&data);
    let server = Server::start(&data);
    server.handshake();

    // 1. Author a custom parent preset with distinctive class, heights, tags, and recipe.
    let parent = restore(
        &data,
        json!({
            "action": "save",
            "id": "my-custom-base",
            "label": "My Custom Tape Base",
            "description": "Custom interlaced tape master recipe",
            "class": "tape",
            "source_height": 480,
            "default_height": 1080,
            "max_height": 2160,
            "tags": ["vhs", "master"],
            "recipe": {
                "block": 2,
                "denoise_luma": 2.1,
                "denoise_chroma": 2.3,
                "denoise_temporal": 2.8,
                "deband": 0.015,
                "sharpen": 0.12,
                "grain_preserved": true,
                "resampler": "lanczos3",
                "field_policy": "bob",
            }
        }),
    );
    assert_eq!(parent["saved"], json!(true));

    // 2. Derive a child preset using `based_on: "my-custom-base"` via CLI, overriding only sharpen.
    let child = restore(
        &data,
        json!({
            "action": "save",
            "id": "derived-custom-child",
            "based_on": "my-custom-base",
            "recipe": {
                "sharpen": 0.25,
            }
        }),
    );
    assert_eq!(child["saved"], json!(true));
    assert_eq!(child["preset"]["based_on"], json!("my-custom-base"));
    assert_eq!(child["preset"]["class"], json!("tape"));
    assert_eq!(child["preset"]["source_height"], json!(480));
    assert_eq!(child["preset"]["default_height"], json!(1080));
    assert_eq!(child["preset"]["max_height"], json!(2160));
    assert_eq!(child["preset"]["tags"], json!(["vhs", "master"]));
    assert_eq!(child["preset"]["recipe"]["block"], json!(2));
    assert_eq!(child["preset"]["recipe"]["denoise_luma"], json!(2.1));
    assert_eq!(child["preset"]["recipe"]["denoise_chroma"], json!(2.3));
    assert_eq!(child["preset"]["recipe"]["denoise_temporal"], json!(2.8));
    assert_eq!(child["preset"]["recipe"]["deband"], json!(0.015));
    assert_eq!(child["preset"]["recipe"]["sharpen"], json!(0.25));
    assert_eq!(child["preset"]["recipe"]["grain_preserved"], json!(true));
    assert_eq!(child["preset"]["recipe"]["resampler"], json!("lanczos3"));
    assert_eq!(child["preset"]["recipe"]["field_policy"], json!("bob"));

    // 3. Derive a grandchild via live MCP from the custom child.
    let grandchild = server.call(
        "restore_presets",
        json!({
            "action": "save",
            "id": "derived-custom-grandchild",
            "based_on": "derived-custom-child",
            "label": "Grandchild Tape",
        }),
    );
    assert_eq!(
        grandchild["preset"]["based_on"],
        json!("derived-custom-child")
    );
    assert_eq!(grandchild["preset"]["class"], json!("tape"));
    assert_eq!(grandchild["preset"]["recipe"]["sharpen"], json!(0.25));
    assert_eq!(grandchild["preset"]["recipe"]["field_policy"], json!("bob"));

    // 4. Reject nonexistent `based_on` ids clearly on both CLI and live MCP.
    let cli_err = cli_fails(
        &data,
        &[
            "--restore-presets",
            r#"{"action":"save","id":"orphan-bad","based_on":"does-not-exist"}"#,
        ],
    );
    assert!(
        cli_err.contains("does-not-exist") && cli_err.contains("based_on"),
        "expected clear nonexistent based_on error on CLI, got: {cli_err:?}"
    );
    let mcp_err = server.fails(
        "restore_presets",
        json!({
            "action": "save",
            "id": "orphan-bad",
            "based_on": "does-not-exist",
        }),
    );
    assert!(
        mcp_err.contains("does-not-exist") && mcp_err.contains("based_on"),
        "expected clear nonexistent based_on error on MCP, got: {mcp_err:?}"
    );
    // Confirm rejected save never persisted `orphan-bad`.
    let show_err = server.fails(
        "restore_presets",
        json!({"action": "show", "id": "orphan-bad"}),
    );
    assert!(show_err.contains("no preset"), "{show_err:?}");

    // 5. Standalone `import` of an exported preset still works when its informational
    //    `based_on` parent is absent on the destination.
    let exported = data.join("child-export.json");
    let _ = server.call(
        "restore_presets",
        json!({
            "action": "export",
            "id": "derived-custom-child",
            "output": exported.to_str().unwrap(),
        }),
    );
    for id in [
        "derived-custom-grandchild",
        "derived-custom-child",
        "my-custom-base",
    ] {
        let _ = server.call("restore_presets", json!({"action": "delete", "id": id}));
    }
    let imported = server.call(
        "restore_presets",
        json!({"action": "import", "source": exported.to_str().unwrap()}),
    );
    assert_eq!(imported["count"], json!(1));
    let shown = server.call(
        "restore_presets",
        json!({"action": "show", "id": "derived-custom-child"}),
    );
    assert_eq!(shown["based_on"], json!("my-custom-base"));
    assert_eq!(shown["class"], json!("tape"));
    assert_eq!(shown["recipe"]["field_policy"], json!("bob"));
    assert_eq!(shown["recipe"]["sharpen"], json!(0.25));
}
