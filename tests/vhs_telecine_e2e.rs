//! End-to-end tests for VHS 3:2 telecine detection, inverse telecine (IVTC),
//! motion-adaptive deinterlacing, VOB MP2/AC-3 audio preservation,
//! MPEG-2-in-MP4 decoding, `--vhs-restore --telecine`, settings registry, and
//! `--serve` MCP RPC.
//!
//! All media fixtures are real streams generated with `ffmpeg` (allowed in
//! tests) and every finished MP4 is independently verified with `ffprobe` and
//! `ffmpeg -v error -xerror`.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "disc-vhs-telecine-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = ["", "", "", "", "", "", "", "", "", "", ""];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(s: &Scratch) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", &s.0);
    cmd
}

fn cli(s: &Scratch, request: Value) -> Value {
    let output = process(s)
        .args(["--vhs-telecine", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "vhs-telecine {request} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn run_ffmpeg(args: &[&str]) {
    let output = Command::new("ffmpeg")
        .args(["-y", "-v", "error"])
        .args(args)
        .output()
        .expect("ffmpeg must be installed for e2e media tests");
    assert!(
        output.status.success(),
        "ffmpeg {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
}

fn verify_decode_clean(path: &Path) {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("ffmpeg verify");
    assert!(
        output.status.success(),
        "ffmpeg -v error -xerror failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "ffmpeg reported decode errors on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn ffprobe_json(path: &Path) -> Value {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe must be installed");
    assert!(
        output.status.success(),
        "ffprobe failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn parse_rational(s: &str) -> f64 {
    let (n, d) = s.split_once('/').unwrap_or((s, "1"));
    let num: f64 = n.parse().unwrap_or(0.0);
    let den: f64 = d.parse().unwrap_or(1.0);
    if den == 0.0 { 0.0 } else { num / den }
}

/// Independently decode raw YUV420P frames with `ffmpeg` and compute average
/// excess vertical combing across all decoded frames.
fn decoded_mean_combing(path: &Path, width: usize, height: usize) -> (usize, f64) {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .output()
        .expect("ffmpeg rawvideo decode");
    assert!(
        output.status.success(),
        "ffmpeg raw decode failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let y_size = width * height;
    let frame_size = y_size * 3 / 2;
    assert_eq!(output.stdout.len() % frame_size, 0);
    let count = output.stdout.len() / frame_size;
    assert!(count > 0, "no frames decoded from {}", path.display());
    let mut sum = 0.0f64;
    for chunk in output.stdout.chunks_exact(frame_size) {
        let y = &chunk[..y_size];
        let mut excess_sum = 0u64;
        let mut pixels = 0u64;
        for r in 2..height - 2 {
            for x in 0..width {
                let u2 = i32::from(y[(r - 2) * width + x]);
                let u1 = i32::from(y[(r - 1) * width + x]);
                let c = i32::from(y[r * width + x]);
                let d1 = i32::from(y[(r + 1) * width + x]);
                let d2 = i32::from(y[(r + 2) * width + x]);
                let du = c - u1;
                let dd = c - d1;
                if du * dd > 0 {
                    let inter = (du + dd).abs();
                    let intra = (2 * c - u2 - d2).abs();
                    excess_sum += (inter - intra).max(0) as u64;
                }
                pixels += 1;
            }
        }
        sum += excess_sum as f64 / pixels.max(1) as f64;
    }
    (count, sum / count as f64)
}

/// Independently decode audio to mono f32le PCM and measure RMS amplitude to
/// verify real audible signal was preserved (not silence).
fn decoded_audio_rms(path: &Path) -> f64 {
    let output = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-vn",
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ])
        .output()
        .expect("ffmpeg audio decode");
    assert!(
        output.status.success(),
        "ffmpeg audio decode failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let samples: Vec<f32> = output
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert!(!samples.is_empty(), "audio stream decoded to 0 samples");
    let mean_sq = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>()
        / samples.len() as f64;
    mean_sq.sqrt()
}

/// Generate a real 30-frame 29.97 fps hard 3:2 telecined MPEG-2 elementary
/// stream (from 24 progressive 23.976 fps film frames with real moving content).
fn generate_telecined_m2v(s: &Scratch, name: &str, pattern: &str, first_field: &str) -> PathBuf {
    let path = s.path(name);
    let vf = format!("telecine=first_field={first_field}:pattern={pattern}");
    let top_flag = if first_field == "bottom" { "0" } else { "1" };
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-vf",
        &vf,
        "-frames:v",
        "30",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-top",
        top_flag,
        "-b:v",
        "2000k",
        "-f",
        "mpeg2video",
        path.to_str().unwrap(),
    ]);
    path
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    _server: Server,
    addr: String,
    key: String,
}

impl Rpc {
    fn start(s: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(s)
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
        let key = fs::read_to_string(s.path("harness-v2.key")).unwrap();
        Self {
            _server: server,
            addr,
            key,
        }
    }

    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let envelope: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }

    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name":name,"arguments":{"input":input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }

    fn listed(&self, name: &str) {
        let result = self.call("tools/list", json!({}));
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name}: {result}"
        );
    }
}

/// Real `ffmpeg`-generated 3:2 telecine (`pattern=23` TFF, `pattern=32` TFF,
/// and `pattern=23` BFF) is inverse-telecined to exact 4/5 frame count (30 -> 24)
/// at true 23.976 fps (`24000/1001`) with combing removed, over both CLI and
/// `--serve` MCP RPC, and verified cleanly with `ffprobe` and `ffmpeg -v error -xerror`.
#[test]
fn real_ffmpeg_32_telecine_ivtc_over_cli_and_rpc() {
    let s = Scratch::new("real-ivtc");

    for (tag, pattern, first_field, expected_order) in [
        ("tff23", "23", "top", "tff"),
        ("tff32", "32", "top", "tff"),
        ("bff23", "23", "bottom", "bff"),
    ] {
        let source = generate_telecined_m2v(&s, &format!("telecine_{tag}.m2v"), pattern, first_field);
        let (in_count, in_comb) = decoded_mean_combing(&source, 176, 144);
        assert_eq!(in_count, 30, "{tag}: fixture must hold 30 frames");
        assert!(in_comb > 0.8, "{tag}: fixture must carry real combing ({in_comb})");

        let output = s.path(&format!("ivtc_{tag}.mp4"));
        let report = cli(&s, json!({"source": source, "output": output}));
        assert_eq!(report["cadence"], "telecine_32", "{tag}: {report}");
        assert_eq!(report["action"], "inverse telecine", "{tag}: {report}");
        assert_eq!(report["field_order"], expected_order, "{tag}: {report}");
        assert_eq!(report["input_frames"], 30, "{tag}: {report}");
        assert_eq!(report["output_frames"], 24, "{tag}: {report}");
        assert_eq!(report["input_fps"], json!([30_000, 1_001]), "{tag}: {report}");
        assert_eq!(report["output_fps"], json!([24_000, 1_001]), "{tag}: {report}");
        let comb_before = report["combing_before"].as_f64().unwrap();
        let comb_after = report["combing_after"].as_f64().unwrap();
        assert!(
            comb_after < comb_before * 0.55 && comb_after < 0.85,
            "{tag}: combing must drop to progressive floor: {comb_before} -> {comb_after} ({report})"
        );

        verify_decode_clean(&output);
        let probe = ffprobe_json(&output);
        let video = probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .find(|st| st["codec_type"] == "video")
            .expect("video stream");
        assert_eq!(video["codec_name"], "h264", "{tag}: {video}");
        assert_eq!(video["nb_frames"].as_str(), Some("24"), "{tag}: {video}");
        let fps = parse_rational(video["avg_frame_rate"].as_str().unwrap_or("0/1"));
        assert!(
            (fps - 24_000.0 / 1_001.0).abs() < 0.05,
            "{tag}: expected ~23.976 fps, got {fps} ({video})"
        );
        let (out_count, out_comb) = decoded_mean_combing(&output, 176, 144);
        assert_eq!(out_count, 24, "{tag}: decoded frame count must be 24");
        assert!(
            out_comb < in_comb * 0.60 && out_comb < 0.90,
            "{tag}: decoded output combing ({out_comb}) must drop to progressive floor below input ({in_comb})"
        );
    }

    // Also prove the exact same IVTC path over `--serve` MCP RPC.
    let source = s.path("telecine_tff23.m2v");
    let rpc = Rpc::start(&s);
    rpc.listed("vhs_telecine");
    let rpc_output = s.path("ivtc_rpc.mp4");
    let rpc_report = rpc.tool(
        "vhs_telecine",
        json!({"source": source, "output": rpc_output}),
    );
    assert_eq!(rpc_report["cadence"], "telecine_32", "{rpc_report}");
    assert_eq!(rpc_report["action"], "inverse telecine", "{rpc_report}");
    assert_eq!(rpc_report["input_frames"], 30, "{rpc_report}");
    assert_eq!(rpc_report["output_frames"], 24, "{rpc_report}");
    assert_eq!(rpc_report["output_fps"], json!([24_000, 1_001]), "{rpc_report}");
    verify_decode_clean(&rpc_output);
}

/// A real VOB (MPEG-2 Program Stream) with MP2 audio (and one with AC-3 audio)
/// preserves every audio track cleanly while performing real 3:2 IVTC to 23.976 fps.
#[test]
fn vob_mp2_and_ac3_audio_are_preserved_during_ivtc() {
    let s = Scratch::new("vob-audio");

    // 1. VOB with MP2 stereo audio (440 Hz tone) + 3:2 telecined MPEG-2 video.
    let vob_mp2 = s.path("tape_mp2.vob");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1.1",
        "-vf",
        "telecine=pattern=23",
        "-frames:v",
        "30",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-top",
        "1",
        "-b:v",
        "2000k",
        "-ac",
        "2",
        "-c:a",
        "mp2",
        "-b:a",
        "192k",
        "-f",
        "vob",
        vob_mp2.to_str().unwrap(),
    ]);

    let out_mp2 = s.path("tape_mp2_ivtc.mp4");
    let report = cli(&s, json!({"source": vob_mp2, "output": out_mp2}));
    assert_eq!(report["cadence"], "telecine_32", "{report}");
    assert_eq!(report["action"], "inverse telecine", "{report}");
    assert_eq!(report["input_frames"], 30, "{report}");
    assert_eq!(report["output_frames"], 24, "{report}");
    assert_eq!(report["output_fps"], json!([24_000, 1_001]), "{report}");

    let tracks = report["audio_tracks"].as_array().expect("audio tracks");
    assert_eq!(tracks.len(), 1, "VOB MP2 audio must not be dropped: {report}");
    assert_eq!(tracks[0]["source_codec"], "mp2", "{report}");
    assert_eq!(tracks[0]["codec"], "aac", "{report}");
    assert!(tracks[0]["samples"].as_u64().unwrap() > 10, "{report}");

    verify_decode_clean(&out_mp2);
    let probe = ffprobe_json(&out_mp2);
    let streams = probe["streams"].as_array().unwrap();
    let video = streams.iter().find(|st| st["codec_type"] == "video").expect("video");
    let audio = streams.iter().find(|st| st["codec_type"] == "audio").expect("audio");
    assert_eq!(video["nb_frames"].as_str(), Some("24"), "{video}");
    assert_eq!(audio["codec_name"], "aac", "{audio}");
    assert_eq!(audio["sample_rate"].as_str(), Some("48000"), "{audio}");
    assert_eq!(audio["channels"], 2, "{audio}");
    let rms = decoded_audio_rms(&out_mp2);
    assert!(rms > 0.05, "preserved MP2 audio must carry real signal, got RMS {rms}");

    // 2. VOB with AC-3 audio + 3:2 telecined MPEG-2 video.
    let vob_ac3 = s.path("tape_ac3.vob");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1.1",
        "-vf",
        "telecine=pattern=23",
        "-frames:v",
        "30",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-top",
        "1",
        "-b:v",
        "2000k",
        "-ac",
        "2",
        "-c:a",
        "ac3",
        "-b:a",
        "192k",
        "-f",
        "vob",
        vob_ac3.to_str().unwrap(),
    ]);

    let out_ac3 = s.path("tape_ac3_ivtc.mp4");
    let report = cli(&s, json!({"source": vob_ac3, "output": out_ac3}));
    assert_eq!(report["cadence"], "telecine_32", "{report}");
    assert_eq!(report["output_frames"], 24, "{report}");
    let tracks = report["audio_tracks"].as_array().expect("audio tracks");
    assert_eq!(tracks.len(), 1, "VOB AC-3 audio must be preserved: {report}");
    assert_eq!(tracks[0]["codec"], "ac3", "{report}");
    verify_decode_clean(&out_ac3);
}

/// MPEG-2-in-MP4 sources (including those with progressive header flags over
/// hard-telecined 3:2 frames) decode cleanly, detect true TFF cadence, IVTC to
/// 4/5 frames at 23.976 fps, and preserve audio.
#[test]
fn mpeg2_in_mp4_and_h264_in_mp4_telecine_ivtc() {
    let s = Scratch::new("mp4-mpeg2");

    // 1. MPEG-2-in-MP4 (without -flags +ilme so header says progressive while
    // pixels carry hard 3:2 telecine) + AAC audio.
    let mpeg2_mp4 = s.path("mpeg2_telecine.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=520:sample_rate=48000:duration=1.1",
        "-vf",
        "telecine=pattern=23",
        "-frames:v",
        "30",
        "-c:v",
        "mpeg2video",
        "-b:v",
        "2000k",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        mpeg2_mp4.to_str().unwrap(),
    ]);

    let out = s.path("mpeg2_mp4_ivtc.mp4");
    let report = cli(&s, json!({"source": mpeg2_mp4, "output": out}));
    assert_eq!(report["cadence"], "telecine_32", "{report}");
    assert_eq!(report["action"], "inverse telecine", "{report}");
    assert_eq!(report["field_order"], "tff", "{report}");
    assert_eq!(report["input_frames"], 30, "{report}");
    assert_eq!(report["output_frames"], 24, "{report}");
    assert_eq!(report["output_fps"], json!([24_000, 1_001]), "{report}");
    assert_eq!(report["audio_tracks"].as_array().unwrap().len(), 1, "{report}");

    verify_decode_clean(&out);
    let probe = ffprobe_json(&out);
    let video = probe["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|st| st["codec_type"] == "video")
        .unwrap();
    assert_eq!(video["nb_frames"].as_str(), Some("24"), "{video}");
    let fps = parse_rational(video["avg_frame_rate"].as_str().unwrap_or("0/1"));
    assert!((fps - 24_000.0 / 1_001.0).abs() < 0.05, "fps={fps}");

    // 2. H.264-in-MP4 with real 3:2 hard telecine + AAC audio.
    let h264_mp4 = s.path("h264_telecine.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1.1",
        "-vf",
        "telecine=pattern=23",
        "-frames:v",
        "30",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "14",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        h264_mp4.to_str().unwrap(),
    ]);

    let out_h264 = s.path("h264_mp4_ivtc.mp4");
    let report = cli(&s, json!({"source": h264_mp4, "output": out_h264}));
    assert_eq!(report["cadence"], "telecine_32", "{report}");
    assert_eq!(report["action"], "inverse telecine", "{report}");
    assert_eq!(report["input_frames"], 30, "{report}");
    assert_eq!(report["output_frames"], 24, "{report}");
    assert_eq!(report["output_fps"], json!([24_000, 1_001]), "{report}");
    verify_decode_clean(&out_h264);
}

/// Multi-track MP4 audio (French first, English second) preserves both tracks
/// with English moved first so players default to English.
#[test]
fn dual_audio_mp4_preserves_all_tracks_with_english_first() {
    let s = Scratch::new("dual-audio");
    let source = s.path("dual.mp4");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=25:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=0.4",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-metadata:s:a:0",
        "language=fra",
        "-metadata:s:a:1",
        "language=eng",
        source.to_str().unwrap(),
    ]);

    let output = s.path("dual_out.mp4");
    let report = cli(&s, json!({"source": source, "output": output}));
    let tracks = report["audio_tracks"].as_array().expect("audio tracks");
    assert_eq!(tracks.len(), 2, "{report}");
    let langs: Vec<&str> = tracks
        .iter()
        .map(|t| t["language"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(langs, vec!["eng", "fra"], "{report}");

    verify_decode_clean(&output);
    let probe = ffprobe_json(&output);
    let audio_langs: Vec<&str> = probe["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|st| st["codec_type"] == "audio")
        .map(|st| st["tags"]["language"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(audio_langs, vec!["eng", "fra"], "{probe}");
}

/// Saved settings drive `vhs_telecine`, explicit arguments override them, and
/// motion-adaptive deinterlacing removes combing on native interlaced footage.
#[test]
fn settings_override_precedence_and_native_interlaced_deinterlace() {
    let s = Scratch::new("settings-deint");
    let telecined = generate_telecined_m2v(&s, "src.m2v", "23", "top");

    let set = process(&s)
        .args([
            "--settings-set",
            r#"vhs_telecine={"mode":"passthrough","field_order":"auto","bob":false}"#,
        ])
        .output()
        .unwrap();
    assert!(set.status.success(), "{}", String::from_utf8_lossy(&set.stderr));

    let saved = process(&s)
        .args(["--settings-get", "vhs_telecine"])
        .output()
        .unwrap();
    assert!(saved.status.success());
    let saved_json: Value = serde_json::from_slice(&saved.stdout).unwrap();
    let saved_val: Value = serde_json::from_str(saved_json["value"].as_str().unwrap()).unwrap();
    assert_eq!(saved_val["mode"], "passthrough");

    // Omitting `mode` uses the saved passthrough setting.
    let out_saved = s.path("saved.mp4");
    let rep = cli(&s, json!({"source": telecined, "output": out_saved}));
    assert_eq!(rep["mode"], "passthrough", "{rep}");
    assert_eq!(rep["action"], "passthrough", "{rep}");
    assert_eq!(rep["output_frames"], 30, "{rep}");
    verify_decode_clean(&out_saved);

    // Explicit `mode` overrides the saved setting.
    let out_explicit = s.path("explicit.mp4");
    let rep = cli(
        &s,
        json!({"source": telecined, "output": out_explicit, "mode": "force_deinterlace"}),
    );
    assert_eq!(rep["mode"], "force_deinterlace", "{rep}");
    assert_eq!(rep["action"], "deinterlace", "{rep}");
    assert_eq!(rep["output_frames"], 30, "{rep}");
    assert!(
        rep["combing_after"].as_f64().unwrap() < rep["combing_before"].as_f64().unwrap() * 0.5,
        "deinterlace must drop combing: {rep}"
    );
    verify_decode_clean(&out_explicit);

    // Native 29.97i interlaced video (60p fields interleaved, no pulldown) -> Auto deinterlaces.
    let interlaced_src = s.path("native_60i.m2v");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=60000/1001:duration=1",
        "-vf",
        "tinterlace=interleave_top",
        "-frames:v",
        "20",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-top",
        "1",
        "-b:v",
        "2000k",
        "-f",
        "mpeg2video",
        interlaced_src.to_str().unwrap(),
    ]);
    let out_deint = s.path("native_deint.mp4");
    let rep = cli(
        &s,
        json!({"source": interlaced_src, "output": out_deint, "mode": "auto"}),
    );
    assert_eq!(rep["cadence"], "interlaced", "{rep}");
    assert_eq!(rep["action"], "deinterlace", "{rep}");
    assert_eq!(rep["output_frames"], 20, "{rep}");
    assert!(
        rep["combing_after"].as_f64().unwrap() < rep["combing_before"].as_f64().unwrap() * 0.5,
        "native interlaced deinterlace must drop combing: {rep}"
    );
    verify_decode_clean(&out_deint);
}

/// `--vhs-restore --telecine ivtc` runs the telecine IVTC stage ahead of tape
/// restoration, and invalid inputs fail locally with actionable messages.
#[test]
fn vhs_restore_cli_telecine_and_scoped_error_refusals() {
    let s = Scratch::new("restore-and-errors");

    // Generate 30 raw 4:2:0 YUV 3:2 telecined frames via ffmpeg.
    let raw_yuv = s.path("telecine.yuv");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=176x144:rate=24000/1001:duration=2",
        "-vf",
        "telecine=pattern=23",
        "-frames:v",
        "30",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        raw_yuv.to_str().unwrap(),
    ]);
    let restored = s.path("restored.tape");
    let out = process(&s)
        .args([
            "--vhs-restore",
            raw_yuv.to_str().unwrap(),
            restored.to_str().unwrap(),
            "--size",
            "176x144",
            "--field-order",
            "top",
            "--telecine",
            "ivtc",
            "--workers",
            "2",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "--vhs-restore failed:\n{stderr}");
    assert!(stdout.contains("24 pictures"), "expected 4/5 frame count (24): {stdout}");
    assert!(
        stdout.contains("telecine inverse telecine (Three-to-two telecine)"),
        "expected telecine summary: {stdout}"
    );
    assert!(fs::metadata(&restored).unwrap().len() > 100);

    // Scoped failure 1: missing source file.
    let bad_src = process(&s)
        .args([
            "--vhs-telecine",
            &json!({"source": s.path("missing.m2v"), "output": s.path("never.mp4")}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_src.status.success());
    assert!(!String::from_utf8_lossy(&bad_src.stderr).trim().is_empty());

    // Scoped failure 2: unknown telecine mode.
    let src = generate_telecined_m2v(&s, "ok.m2v", "23", "top");
    let bad_mode = process(&s)
        .args([
            "--vhs-telecine",
            &json!({"source": src, "output": s.path("never2.mp4"), "mode": "nonsense"}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_mode.status.success());
    assert!(
        String::from_utf8_lossy(&bad_mode.stderr).contains("telecine mode"),
        "{}",
        String::from_utf8_lossy(&bad_mode.stderr)
    );
}
