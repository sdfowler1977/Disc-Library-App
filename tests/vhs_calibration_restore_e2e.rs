//! End-to-end checks for VHS calibration, tape restoration, legacy intake,
//! and restoration presets across CLI (positional and JSON), settings
//! persistence, served MCP RPC, and real legacy media fixtures (`DISCTAPE1`,
//! `.vob`, `.ifo`, `.m2ts`, NTSC/PAL `.dv`, `.avi`, `.mp4`), verified with
//! external `ffprobe` and `ffmpeg -v error -xerror`.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-vhs-{}-{}-{}",
        tag,
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        Self(scratch_dir(tag))
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn run(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let (success, stdout, stderr) = run(dir, args);
    assert!(success, "{args:?}: {stderr}");
    serde_json::from_str(stdout.trim()).unwrap_or_else(|e| panic!("{args:?}: {e}: {stdout}"))
}

fn cli_text(dir: &Path, args: &[&str]) -> String {
    let (success, stdout, stderr) = run(dir, args);
    assert!(success, "{args:?}: {stderr}");
    stdout
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_mcp_server(dir: &Path) -> (Server, String, String) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir)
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
    (server, addr, key)
}

fn mcp_rpc(addr: &str, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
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
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    reply["result"].clone()
}

fn ffmpeg_run(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-y")
        .args(args)
        .output()
        .expect("ffmpeg must be installed in test environment");
    assert!(
        out.status.success(),
        "ffmpeg {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ffprobe_json(path: &Path) -> Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-print_format",
            "json",
        ])
        .arg(path)
        .output()
        .expect("ffprobe must be installed in test environment");
    assert!(
        out.status.success(),
        "ffprobe {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("ffprobe JSON")
}

fn assert_ffmpeg_decodes_cleanly(path: &Path) {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(path)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg verify");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.trim().is_empty(),
        "ffmpeg -v error -xerror rejected {}: status={:?} stderr={stderr}",
        path.display(),
        out.status
    );
}

// ---------------------------------------------------------------------------
// Synthetic tape / container fixture builders
// ---------------------------------------------------------------------------

const CONTAINER_MAGIC: [u8; 9] = *b"DISCTAPE1";

fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

fn banded_luma(width: usize, height: usize, top: usize, bottom: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 128.0;
            if (x / 16) % 2 == 0 {
                value += 30.0;
            }
            out[y * width + x] = value as u8;
        }
    }
    for y in 0..top {
        for x in 0..width {
            out[y * width + x] =
                (noise(seed + y as u64 * width as u64 + x as u64) * 255.0) as u8;
        }
    }
    for y in (height - bottom)..height {
        for x in 0..width {
            out[y * width + x] = (noise(seed + 100_000 + y as u64 * width as u64 + x as u64)
                * 255.0) as u8;
        }
    }
    out
}

fn neutral_chroma(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let cw = width / 2;
    let ch = height / 2;
    (vec![128; cw * ch], vec![128; cw * ch])
}

fn write_disctape_frames(
    path: &Path,
    width: usize,
    height: usize,
    field_order: u32,
    frames: &[(Vec<u8>, Vec<u8>, Vec<u8>)],
    sound_samples: usize,
    rate: u32,
) {
    let mut out = Vec::new();
    out.extend_from_slice(&CONTAINER_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(width as u32).to_le_bytes());
    out.extend_from_slice(&(height as u32).to_le_bytes());
    out.extend_from_slice(&field_order.to_le_bytes());
    out.extend_from_slice(&(frames.len() as u64).to_le_bytes());
    let channels = if sound_samples > 0 { 2u32 } else { 0u32 };
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(sound_samples as u64).to_le_bytes());
    for (y, cb, cr) in frames {
        out.extend_from_slice(y);
        out.extend_from_slice(cb);
        out.extend_from_slice(cr);
    }
    for frame in 0..sound_samples {
        let t = frame as f64 / rate as f64;
        let hum = 0.3 * (2.0 * std::f64::consts::PI * 50.0 * t).sin()
            + 0.1 * (4.0 * std::f64::consts::PI * 50.0 * t).sin();
        let value = (hum + 0.05 * (noise(frame as u64) - 0.5)).clamp(-1.0, 1.0) as f32;
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

fn tape_capture(
    dir: &Path,
    name: &str,
    width: usize,
    height: usize,
    pictures: usize,
    field_order: u32,
    sound_samples: usize,
    rate: u32,
) -> PathBuf {
    let path = dir.join(name);
    let mut frames = Vec::with_capacity(pictures);
    for index in 0..pictures {
        let y = banded_luma(width, height, 6, 6, index as u64 + 1);
        let (cb, cr) = neutral_chroma(width, height);
        frames.push((y, cb, cr));
    }
    write_disctape_frames(&path, width, height, field_order, &frames, sound_samples, rate);
    path
}

fn riff_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = kind.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff_list(kind: &[u8; 4], chunks: &[u8]) -> Vec<u8> {
    let mut out = b"LIST".to_vec();
    let size = chunks.len() + 4;
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(chunks);
    if size % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff_index_entry(ckid: &[u8; 4], keyframe: bool, offset: u32, size: u32) -> Vec<u8> {
    let mut out = ckid.to_vec();
    out.extend_from_slice(&(if keyframe { 0x10u32 } else { 0x00u32 }).to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out
}

fn build_avi(rate: u32, scale: u32) -> Vec<u8> {
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&320u32.to_le_bytes());
    avih.extend_from_slice(&240u32.to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]);
    let mut video_strh = b"vids".to_vec();
    video_strh.extend_from_slice(b"MJPG");
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&scale.to_le_bytes());
    video_strh.extend_from_slice(&rate.to_le_bytes());
    video_strh.extend_from_slice(&[0u8; 28]);
    let mut video_strf = Vec::new();
    video_strf.extend_from_slice(&40u32.to_le_bytes());
    video_strf.extend_from_slice(&320u32.to_le_bytes());
    video_strf.extend_from_slice(&240u32.to_le_bytes());
    video_strf.extend_from_slice(&1u16.to_le_bytes());
    video_strf.extend_from_slice(&24u16.to_le_bytes());
    video_strf.extend_from_slice(b"MJPG");
    video_strf.extend_from_slice(&[0u8; 20]);
    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
    let mut video_strl = Vec::new();
    video_strl.extend_from_slice(&riff_chunk(b"strh", &video_strh));
    video_strl.extend_from_slice(&riff_chunk(b"strf", &video_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &video_strl));
    let mut audio_strh = b"auds".to_vec();
    audio_strh.extend_from_slice(b"PCM ");
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strh.extend_from_slice(&1u32.to_le_bytes());
    audio_strh.extend_from_slice(&[0u8; 28]);
    let mut audio_strf = Vec::new();
    audio_strf.extend_from_slice(&1u16.to_le_bytes());
    audio_strf.extend_from_slice(&2u16.to_le_bytes());
    audio_strf.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&96_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&4u16.to_le_bytes());
    audio_strf.extend_from_slice(&16u16.to_le_bytes());
    audio_strf.extend_from_slice(&[0u8; 2]);
    let mut audio_strl = Vec::new();
    audio_strl.extend_from_slice(&riff_chunk(b"strh", &audio_strh));
    audio_strl.extend_from_slice(&riff_chunk(b"strf", &audio_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &audio_strl));
    let mut body = Vec::new();
    body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
    body.extend_from_slice(&riff_list(b"movi", &[]));
    let mut idx = Vec::new();
    idx.extend_from_slice(&riff_index_entry(b"00dc", true, 1000, 100));
    idx.extend_from_slice(&riff_index_entry(b"00dc", false, 1100, 100));
    idx.extend_from_slice(&riff_index_entry(b"01wb", false, 3000, 40));
    body.extend_from_slice(&riff_list(b"idx1", &idx));
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"AVI ");
    out.extend_from_slice(&body);
    out
}

fn build_synthetic_dv(frames: u64, timecode: (u8, u8, u8, u8, bool)) -> Vec<u8> {
    let mut out = Vec::new();
    let picture_block = vec![0x96; 80];
    let sound_block = vec![0x76; 80];
    for _ in 0..frames {
        for _ in 0..10 {
            for _ in 0..108 {
                out.extend_from_slice(&picture_block);
            }
            for _ in 0..16 {
                out.extend_from_slice(&sound_block);
            }
            let mut subcode = vec![0x3F; 80];
            subcode[1] = 0x13;
            subcode[4] = if timecode.4 { 0x80 } else { 0x00 };
            subcode[5] = timecode.0;
            subcode[6] = timecode.1;
            subcode[7] = timecode.2;
            subcode[8] = timecode.3;
            out.extend_from_slice(&subcode);
        }
    }
    out
}

fn build_vts_ifo(audio_tracks: &[(u8, u8, [u8; 2])]) -> Vec<u8> {
    let mut ifo = vec![0u8; 2048];
    ifo[..12].copy_from_slice(b"DVDVIDEO-VTS");
    // 0x200: MPEG-2 (01 << 14 = 0x4000), NTSC (00 << 12), 720x480 (00 << 3)
    ifo[0x200..0x202].copy_from_slice(&0x4000u16.to_be_bytes());
    ifo[0x202..0x204].copy_from_slice(&(audio_tracks.len() as u16).to_be_bytes());
    for (i, &(coding, channels, lang)) in audio_tracks.iter().enumerate() {
        let off = 0x204 + i * 8;
        ifo[off] = (coding << 5) | 0x04; // language type present
        ifo[off + 1] = channels.saturating_sub(1) & 7; // 48kHz, channels-1
        ifo[off + 2] = lang[0];
        ifo[off + 3] = lang[1];
    }
    ifo
}

// ---------------------------------------------------------------------------
// Core E2E tests (CLI positional, CLI JSON, Presets, Served MCP RPC)
// ---------------------------------------------------------------------------

#[test]
fn the_calibration_tool_measures_and_corrects_a_tape_capture() {
    let scratch = Scratch::new("calibrate");
    let dir = scratch.path();
    let source = tape_capture(dir, "tape.disctape", 64, 64, 3, 0, 0, 0);
    let output = dir.join("calibrated.raw");
    let source_text = source.to_str().unwrap();
    let output_text = output.to_str().unwrap();

    let report = cli(
        dir,
        &[
            "--vhs-calibrate",
            &json!({"source": source_text, "output": output_text}).to_string(),
        ],
    );
    assert_eq!(report["source"], source_text);
    assert_eq!(report["output"], output_text);
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 64);
    assert_eq!(report["pictures"], 3);
    assert_eq!(report["crop_border"], false);
    assert_eq!(report["border"]["found"], true);
    assert_eq!(report["border"]["bottom_lines"], 6);
    assert!(report["border"]["confidence"].as_f64().unwrap() > 0.5);
    assert!(report["levels"]["black_code"].as_f64().unwrap() > 0.0);
    assert!(report["levels"]["white_code"].as_f64().unwrap() > 0.0);
    assert!(report["levels"]["slope"].as_f64().unwrap() > 0.0);
    assert_eq!(report["verify"]["pictures"].as_u64(), Some(3));
    assert!(report["verify"]["residual_drift"].as_f64().unwrap() < 2.0);
    assert!(report["verify"]["residual_phase_deg"].as_f64().unwrap() < 2.0);
    assert!(report["verify"]["residual_black_code"].as_f64().unwrap() < 2.0);
    assert_eq!(fs::read(&output).unwrap().len(), 3 * 64 * 64 * 3 / 2);

    // Operation flag works identically.
    let second = dir.join("calibrated-2.raw");
    let piped = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": source_text,
                "output": second.to_str().unwrap(),
                "levels": "full",
                "border": true,
                "chroma": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(piped["pictures"], 3);
    assert!(second.is_file());

    // Positional CLI works and carries verify receipt.
    let positional = dir.join("calibrated-3.raw");
    let summary = cli_text(
        dir,
        &[
            "--vhs-calibrate",
            source_text,
            positional.to_str().unwrap(),
            "--size",
            "64x64",
        ],
    );
    assert!(summary.contains("head switch"), "{summary}");
    assert!(summary.contains("verify"), "{summary}");
    assert_eq!(fs::read(&positional).unwrap().len(), 3 * 64 * 64 * 3 / 2);

    // Invalid size rejected on both shapes.
    let (ok, _, stderr) = run(
        dir,
        &[
            "--vhs-calibrate",
            source_text,
            dir.join("never.raw").to_str().unwrap(),
            "--size",
            "sixty-four",
        ],
    );
    assert!(!ok && stderr.contains("WIDTHxHEIGHT"), "{stderr}");
    let (ok, _, stderr) = run(
        dir,
        &[
            "--vhs-calibration",
            &json!({"source": source_text, "output": output_text, "size": "sixty-four"})
                .to_string(),
        ],
    );
    assert!(!ok && stderr.contains("WIDTHxHEIGHT"), "{stderr}");
}

#[test]
fn delay_limit_above_64_honored_and_invalid_rejected_across_settings_cli_and_rpc() {
    let scratch = Scratch::new("delay-limit-uncapped");
    let dir = scratch.path();

    // Construct a 400x32 picture with a single vertical luma edge at x=80
    // (chroma col 40) and a chroma edge shifted by +72 chroma samples (col 112).
    // Any cap at 64 would be mathematically incapable of detecting +72.
    let (w, h) = (400usize, 32usize);
    let mut luma = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            luma[y * w + x] = if x < 80 { 40 } else { 210 };
        }
    }
    let (cw, ch) = (w / 2, h / 2);
    let mut cb = vec![0u8; cw * ch];
    let mut cr = vec![0u8; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let v = if cx < 40 + 72 { 96 } else { 160 };
            cb[cy * cw + cx] = v;
            cr[cy * cw + cx] = v;
        }
    }
    let source = dir.join("shifted72.disctape");
    write_disctape_frames(&source, w, h, 0, &[(luma, cb, cr)], 0, 0);
    let src_s = source.to_str().unwrap();

    // 1. Settings persistence honors delay_limit > 64 and flows into CLI operation.
    cli(
        dir,
        &["--settings-set", r#"vhs_calibration={"delay_limit":80}"#],
    );
    let out_settings = dir.join("out-settings.raw");
    let from_settings = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": src_s,
                "output": out_settings.to_str().unwrap(),
                "border": false,
            })
            .to_string(),
        ],
    );
    assert_eq!(from_settings["chroma"]["delay_limit"], 80, "{from_settings}");
    let measured = from_settings["chroma"]["delay_samples"].as_f64().unwrap();
    assert!(
        (measured - 72.0).abs() < 1.5,
        "Saved delay_limit=80 must measure +72 sample shift, got {measured}"
    );

    // 2. Positional CLI honors --delay-limit 80.
    let out_pos = dir.join("out-pos.raw");
    let pos_text = cli_text(
        dir,
        &[
            "--vhs-calibrate",
            src_s,
            out_pos.to_str().unwrap(),
            "--no-border",
            "--delay-limit",
            "80",
        ],
    );
    assert!(pos_text.contains("limit 80"), "{pos_text}");
    assert!(pos_text.contains("delay +72"), "{pos_text}");

    // 3. Invalid delay_limit and setup values rejected across settings and CLI.
    for bad_json in [
        r#"{"delay_limit":-1}"#,
        r#"{"delay_limit":0}"#,
        r#"{"delay_limit":2.5}"#,
        r#"{"delay_limit":"NaN"}"#,
        r#"{"delay_limit":"inf"}"#,
        r#"{"delay_limit":true}"#,
        r#"{"setup":-5}"#,
        r#"{"setup":105}"#,
        r#"{"setup":"NaN"}"#,
    ] {
        let (ok_set, _, err_set) = run(
            dir,
            &["--settings-set", &format!("vhs_calibration={bad_json}")],
        );
        assert!(
            !ok_set && !err_set.is_empty(),
            "settings-set accepted invalid {bad_json}"
        );

        let mut payload: Value = serde_json::from_str(bad_json).unwrap();
        payload["source"] = json!(src_s);
        payload["output"] = json!(dir.join("never.raw").to_str().unwrap());
        let (ok_op, _, err_op) = run(dir, &["--vhs-calibration", &payload.to_string()]);
        assert!(
            !ok_op && !err_op.is_empty(),
            "--vhs-calibration accepted invalid {bad_json}"
        );
    }

    for bad_cli in ["-1", "0", "2.5", "NaN", "inf", "wide"] {
        let (ok, _, stderr) = run(
            dir,
            &[
                "--vhs-calibrate",
                src_s,
                dir.join("never2.raw").to_str().unwrap(),
                "--delay-limit",
                bad_cli,
            ],
        );
        assert!(
            !ok && !stderr.is_empty(),
            "positional --delay-limit accepted invalid {bad_cli}"
        );
    }

    // 4. Served MCP RPC honors delay_limit > 64 and isolates invalid calls cleanly.
    let (_server, addr, key) = start_mcp_server(dir);
    let out_rpc = dir.join("out-rpc.raw");
    let rpc_ok = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_calibration",
            "arguments": {
                "input": json!({
                    "source": src_s,
                    "output": out_rpc.to_str().unwrap(),
                    "border": false,
                    "delay_limit": 96,
                }).to_string()
            }
        }),
    );
    assert_eq!(rpc_ok["isError"], false, "{rpc_ok}");
    assert_eq!(rpc_ok["structuredContent"]["chroma"]["delay_limit"], 96);
    let rpc_delay = rpc_ok["structuredContent"]["chroma"]["delay_samples"]
        .as_f64()
        .unwrap();
    assert!(
        (rpc_delay - 72.0).abs() < 1.5,
        "RPC delay_limit=96 must measure +72 shift, got {rpc_delay}"
    );

    // Scoped failure on invalid RPC payload must not break subsequent valid calls.
    let rpc_bad = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_calibration",
            "arguments": {
                "input": json!({
                    "source": src_s,
                    "output": dir.join("bad-rpc.raw").to_str().unwrap(),
                    "delay_limit": -5,
                }).to_string()
            }
        }),
    );
    assert_eq!(rpc_bad["isError"], true, "{rpc_bad}");

    // Follow-up valid RPC call still succeeds cleanly.
    let out_rpc2 = dir.join("out-rpc2.raw");
    let rpc_after = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_calibration",
            "arguments": {
                "input": json!({
                    "source": src_s,
                    "output": out_rpc2.to_str().unwrap(),
                    "border": false,
                }).to_string()
            }
        }),
    );
    assert_eq!(rpc_after["isError"], false, "{rpc_after}");
    assert_eq!(rpc_after["structuredContent"]["chroma"]["delay_limit"], 80);
}

#[test]
fn the_restoration_tool_restores_a_tape_capture_and_exports_mp4() {
    let scratch = Scratch::new("restore");
    let dir = scratch.path();
    let source = tape_capture(dir, "worn.disctape", 64, 48, 4, 2, 8_000, 8_000);
    let output = dir.join("restored.disctape");
    let source_text = source.to_str().unwrap();
    let output_text = output.to_str().unwrap();

    let report = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": source_text,
                "output": output_text,
                "field_order": "top",
                "deinterlace": "bob",
                "workers": 1,
                "hum": "auto",
            })
            .to_string(),
        ],
    );
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 48);
    assert_eq!(report["frames"], 4);
    assert_eq!(report["field_order"], "top field first");
    assert_eq!(report["deinterlace"], "bob");
    assert_eq!(report["audio_track_count"], 1);
    let before = report["before"]["hum_level"].as_f64().unwrap();
    let after = report["after"]["hum_level"].as_f64().unwrap();
    assert!(after <= before + 0.5, "hum grew: {before} -> {after}");
    assert!(fs::read(&output).unwrap().starts_with(&CONTAINER_MAGIC));

    // Export the same DISCTAPE1 capture directly to a playable MP4 and verify with ffprobe/ffmpeg.
    let mp4_out = dir.join("restored_tape.mp4");
    let mp4_report = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": source_text,
                "output": mp4_out.to_str().unwrap(),
                "workers": 1,
            })
            .to_string(),
        ],
    );
    assert_eq!(mp4_report["audio_track_count"], 1);
    assert_ffmpeg_decodes_cleanly(&mp4_out);
    let probed = ffprobe_json(&mp4_out);
    let streams = probed["streams"].as_array().unwrap();
    assert!(
        streams.iter().any(|s| s["codec_type"] == "video" && s["codec_name"] == "h264"),
        "{probed}"
    );
    assert_eq!(
        streams.iter().filter(|s| s["codec_type"] == "audio").count(),
        1,
        "{probed}"
    );

    // Positional CLI works too.
    let positional = dir.join("restored-2.disctape");
    let summary = cli_text(
        dir,
        &[
            "--vhs-restore",
            source_text,
            positional.to_str().unwrap(),
            "--workers",
            "1",
        ],
    );
    assert!(summary.contains("top field first"), "{summary}");
    assert!(positional.is_file());
}

#[test]
fn the_legacy_intake_and_presets_and_served_rpc_work_end_to_end() {
    let scratch = Scratch::new("intake-presets-rpc");
    let dir = scratch.path();
    let dv = dir.join("camera.dv");
    fs::write(&dv, build_synthetic_dv(2, (1, 2, 3, 4, false))).unwrap();
    let avi = dir.join("card.avi");
    fs::write(&avi, build_avi(30_000, 1_001)).unwrap();
    let dv_text = dv.to_str().unwrap();
    let avi_text = avi.to_str().unwrap();

    let both = cli(
        dir,
        &[
            "--legacy-intake",
            &json!({"sources": [dv_text, avi_text]}).to_string(),
        ],
    );
    assert_eq!(both["sources"], 2);
    assert_eq!(both["files"][0]["survey"]["family"], "dv");
    assert_eq!(both["files"][0]["survey"]["timecode"]["hours"], 1);
    assert_eq!(both["files"][1]["survey"]["family"], "avi");
    assert_eq!(both["files"][1]["survey"]["audio"][0]["codec"], "pcm");

    // Positional legacy intake
    let positional: Value =
        serde_json::from_str(cli_text(dir, &["--legacy-intake", dv_text]).trim()).unwrap();
    assert_eq!(positional["files"][0]["family"], "dv");

    // Presets CLI + operation parity
    let catalog = cli(dir, &["--presets"]);
    assert_eq!(catalog["presets"].as_array().unwrap().len(), 7);
    let plan = cli(dir, &["--presets", "dvd-480-to-1080", "720", "480", "1080"]);
    let piped = cli(
        dir,
        &[
            "--restore-presets",
            &json!({"preset": "dvd-480-to-1080", "width": 720, "height": 480, "target": 1080})
                .to_string(),
        ],
    );
    assert_eq!(piped, plan);

    // Served MCP RPC lists all 4 operations and executes them cleanly.
    let (_server, addr, key) = start_mcp_server(dir);
    let tools = mcp_rpc(&addr, &key, "tools/list", json!({}));
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for name in [
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
    ] {
        assert!(names.contains(&name), "missing MCP tool {name}");
    }
    let served_catalog = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({"name": "restore_presets", "arguments": {"input": "{}"}}),
    );
    assert_eq!(served_catalog["isError"], false, "{served_catalog}");
    assert_eq!(served_catalog["structuredContent"], catalog);
}

// ---------------------------------------------------------------------------
// Real legacy-format media tests (VOB, IFO, M2TS/MTS, NTSC/PAL DV, MP4)
// verified with external ffprobe and ffmpeg -v error -xerror
// ---------------------------------------------------------------------------

#[test]
fn real_vob_and_ifo_preserve_all_audio_tracks_through_calibration_and_restore() {
    let scratch = Scratch::new("real-vob-ifo");
    let dir = scratch.path();
    let video_ts = dir.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).unwrap();
    let vob = video_ts.join("VTS_01_1.VOB");
    let ifo = video_ts.join("VTS_01_0.IFO");

    // Generate a real DVD-compliant NTSC 720x480 MPEG-2 VOB with TWO audio
    // tracks: AC-3 stereo (440 Hz) and MP2 stereo (880 Hz).
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.4:size=720x480:rate=30000/1001",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.4",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "mpeg2video", "-pix_fmt", "yuv420p", "-b:v", "3500k",
        "-c:a:0", "ac3", "-ac:0", "2", "-ar:0", "48000", "-b:a:0", "192k",
        "-c:a:1", "mp2", "-ac:1", "2", "-ar:1", "48000", "-b:a:1", "192k",
        "-f", "vob",
        vob.to_str().unwrap(),
    ]);
    // Write accompanying VTS_01_0.IFO declaring English AC-3 + French MP2.
    fs::write(&ifo, build_vts_ifo(&[(0, 2, *b"en"), (2, 2, *b"fr")])).unwrap();

    // 1. Legacy intake surveys BOTH the VOB and the IFO with both audio tracks.
    let intake = cli(
        dir,
        &[
            "--legacy-intake",
            &json!({"sources": [vob.to_str().unwrap(), ifo.to_str().unwrap()]}).to_string(),
        ],
    );
    assert_eq!(intake["sources"], 2);
    assert_eq!(intake["files"][0]["survey"]["family"], "vob", "{intake}");
    assert_eq!(intake["files"][0]["survey"]["video"]["width"], 720);
    assert_eq!(intake["files"][0]["survey"]["video"]["height"], 480);
    assert_eq!(
        intake["files"][0]["survey"]["audio"].as_array().unwrap().len(),
        2,
        "VOB intake must report both audio tracks: {intake}"
    );
    assert_eq!(intake["files"][1]["survey"]["family"], "ifo", "{intake}");
    assert_eq!(
        intake["files"][1]["survey"]["audio"].as_array().unwrap().len(),
        2,
        "IFO intake must report both audio tracks: {intake}"
    );

    // 2. Calibrate the VOB directly into a real MP4, verifying BOTH audio tracks survive.
    let cal_mp4 = dir.join("calibrated_vob.mp4");
    let cal = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": vob.to_str().unwrap(),
                "output": cal_mp4.to_str().unwrap(),
                "reference": "bars",
            })
            .to_string(),
        ],
    );
    assert_eq!(cal["format"], "vob");
    assert_eq!(cal["width"], 720);
    assert_eq!(cal["height"], 480);
    assert_eq!(cal["audio_track_count"], 2, "{cal}");
    assert!(cal["pictures"].as_u64().unwrap() >= 8);
    assert_ffmpeg_decodes_cleanly(&cal_mp4);
    let probe_cal = ffprobe_json(&cal_mp4);
    let streams = probe_cal["streams"].as_array().unwrap();
    let vstream = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(vstream["width"], 720);
    assert_eq!(vstream["height"], 480);
    let astreams: Vec<&Value> = streams
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .collect();
    assert_eq!(astreams.len(), 2, "all VOB audio tracks must be preserved: {probe_cal}");
    assert!(astreams.iter().any(|a| a["codec_name"] == "ac3"), "{probe_cal}");
    assert!(astreams.iter().any(|a| a["codec_name"] == "aac"), "{probe_cal}");

    // 3. Restore via the VTS_01_0.IFO file directly into a real MP4, preserving
    // BOTH audio tracks and their IFO language metadata.
    let res_mp4 = dir.join("restored_ifo.mp4");
    let res = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": ifo.to_str().unwrap(),
                "output": res_mp4.to_str().unwrap(),
                "workers": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "ifo");
    assert_eq!(res["width"], 720);
    assert_eq!(res["height"], 480);
    assert_eq!(res["audio_track_count"], 2, "{res}");
    assert_ffmpeg_decodes_cleanly(&res_mp4);
    let probe_res = ffprobe_json(&res_mp4);
    let res_audio: Vec<&Value> = probe_res["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .collect();
    assert_eq!(res_audio.len(), 2, "all IFO/VOB audio tracks must survive restore: {probe_res}");
}

#[test]
fn real_m2ts_and_mts_preserve_all_audio_tracks_through_calibration_and_restore() {
    let scratch = Scratch::new("real-m2ts");
    let dir = scratch.path();
    let m2ts = dir.join("camcorder.m2ts");
    let mts = dir.join("camcorder.mts");

    // Generate a real 192-byte BDAV M2TS file with MPEG-2 video + TWO audio
    // tracks: AC-3 stereo + AAC stereo.
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.4:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.4",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "mpeg2video", "-pix_fmt", "yuv420p", "-b:v", "1500k",
        "-c:a:0", "ac3", "-ac:0", "2", "-ar:0", "48000", "-b:a:0", "192k",
        "-c:a:1", "aac", "-ac:1", "2", "-ar:1", "48000", "-b:a:1", "128k",
        "-mpegts_m2ts_mode", "1",
        "-f", "mpegts",
        m2ts.to_str().unwrap(),
    ]);
    fs::copy(&m2ts, &mts).unwrap();

    // 1. Legacy intake surveys .m2ts and .mts cleanly.
    let intake = cli(
        dir,
        &[
            "--legacy-intake",
            &json!({"sources": [m2ts.to_str().unwrap(), mts.to_str().unwrap()]}).to_string(),
        ],
    );
    assert_eq!(intake["files"][0]["survey"]["family"], "m2ts", "{intake}");
    assert_eq!(intake["files"][0]["survey"]["video"]["width"], 320);
    assert_eq!(intake["files"][0]["survey"]["video"]["height"], 240);
    assert_eq!(
        intake["files"][0]["survey"]["audio"].as_array().unwrap().len(),
        2,
        "{intake}"
    );
    assert_eq!(intake["files"][1]["survey"]["family"], "m2ts", "{intake}");

    // 2. Calibrate .m2ts -> MP4 and verify both audio tracks survive cleanly.
    let cal_mp4 = dir.join("calibrated_m2ts.mp4");
    let cal = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": m2ts.to_str().unwrap(),
                "output": cal_mp4.to_str().unwrap(),
            })
            .to_string(),
        ],
    );
    assert_eq!(cal["format"], "m2ts");
    assert_eq!(cal["audio_track_count"], 2, "{cal}");
    assert_ffmpeg_decodes_cleanly(&cal_mp4);
    let probe_cal = ffprobe_json(&cal_mp4);
    let audio_streams: Vec<&Value> = probe_cal["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .collect();
    assert_eq!(audio_streams.len(), 2, "{probe_cal}");

    // 3. Restore .mts -> MP4 and verify both audio tracks survive cleanly.
    let res_mp4 = dir.join("restored_mts.mp4");
    let res = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": mts.to_str().unwrap(),
                "output": res_mp4.to_str().unwrap(),
                "workers": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "m2ts");
    assert_eq!(res["audio_track_count"], 2, "{res}");
    assert_ffmpeg_decodes_cleanly(&res_mp4);
    let probe_res = ffprobe_json(&res_mp4);
    assert_eq!(
        probe_res["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
        2,
        "{probe_res}"
    );
}

#[test]
fn real_ntsc_and_pal_dv_decode_and_preserve_audio_through_calibration_and_restore() {
    let scratch = Scratch::new("real-dv");
    let dir = scratch.path();
    let ntsc_dv = dir.join("tape_ntsc.dv");
    let pal_dv = dir.join("tape_pal.dv");

    // Real NTSC 720x480 4:1:1 DV25 with 48kHz stereo PCM audio.
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.2:size=720x480:rate=30000/1001",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2",
        "-c:v", "dvvideo", "-pix_fmt", "yuv411p",
        "-c:a", "pcm_s16le", "-ac", "2", "-ar", "48000",
        "-f", "dv",
        ntsc_dv.to_str().unwrap(),
    ]);
    // Real PAL 720x576 4:2:0 DV25 with 48kHz stereo PCM audio.
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.2:size=720x576:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=523:sample_rate=48000:duration=0.2",
        "-c:v", "dvvideo", "-pix_fmt", "yuv420p",
        "-c:a", "pcm_s16le", "-ac", "2", "-ar", "48000",
        "-f", "dv",
        pal_dv.to_str().unwrap(),
    ]);

    // 1. Legacy intake surveys real NTSC and PAL DV with audio & frame counts.
    let intake = cli(
        dir,
        &[
            "--legacy-intake",
            &json!({"sources": [ntsc_dv.to_str().unwrap(), pal_dv.to_str().unwrap()]}).to_string(),
        ],
    );
    assert_eq!(intake["files"][0]["survey"]["family"], "dv", "{intake}");
    assert_eq!(intake["files"][0]["survey"]["video"]["width"], 720);
    assert_eq!(intake["files"][0]["survey"]["video"]["height"], 480);
    assert_eq!(intake["files"][0]["survey"]["audio"][0]["codec"], "pcm");
    assert_eq!(intake["files"][0]["survey"]["audio"][0]["sample_rate"], 48_000);
    assert_eq!(intake["files"][1]["survey"]["family"], "dv", "{intake}");
    assert_eq!(intake["files"][1]["survey"]["video"]["width"], 720);
    assert_eq!(intake["files"][1]["survey"]["video"]["height"], 576);
    assert_eq!(intake["files"][1]["survey"]["audio"][0]["codec"], "pcm");

    // 2. Calibrate real NTSC DV -> playable MP4 with audio preserved.
    let cal_ntsc = dir.join("calibrated_ntsc_dv.mp4");
    let cal = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": ntsc_dv.to_str().unwrap(),
                "output": cal_ntsc.to_str().unwrap(),
                "reference": "bars",
            })
            .to_string(),
        ],
    );
    assert_eq!(cal["format"], "dv");
    assert_eq!(cal["width"], 720);
    assert_eq!(cal["height"], 480);
    assert_eq!(cal["audio_track_count"], 1, "{cal}");
    // Verify genuine colour bar luminance spread was decoded (not flat grey).
    assert!(
        cal["levels"]["white_code"].as_f64().unwrap()
            - cal["levels"]["black_code"].as_f64().unwrap()
            > 100.0,
        "Decoded NTSC DV smptebars must carry full luminance range: {cal}"
    );
    assert_ffmpeg_decodes_cleanly(&cal_ntsc);
    let probe_ntsc = ffprobe_json(&cal_ntsc);
    let streams = probe_ntsc["streams"].as_array().unwrap();
    let v = streams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(v["width"], 720);
    assert_eq!(v["height"], 480);
    assert_eq!(
        streams.iter().filter(|s| s["codec_type"] == "audio").count(),
        1,
        "{probe_ntsc}"
    );

    // 3. Restore real PAL DV -> playable MP4 with audio preserved.
    let res_pal = dir.join("restored_pal_dv.mp4");
    let res = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": pal_dv.to_str().unwrap(),
                "output": res_pal.to_str().unwrap(),
                "workers": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "dv");
    assert_eq!(res["width"], 720);
    assert_eq!(res["height"], 576);
    assert_eq!(res["audio_track_count"], 1, "{res}");
    assert_ffmpeg_decodes_cleanly(&res_pal);
    let probe_pal = ffprobe_json(&res_pal);
    let pstreams = probe_pal["streams"].as_array().unwrap();
    let pv = pstreams.iter().find(|s| s["codec_type"] == "video").unwrap();
    assert_eq!(pv["width"], 720);
    assert_eq!(pv["height"], 576);
    assert_eq!(
        pstreams.iter().filter(|s| s["codec_type"] == "audio").count(),
        1,
        "{probe_pal}"
    );
    // Verify decoded audio in calibrated NTSC DV MP4 is genuinely non-silent
    // (real 440Hz sine decoded by pure-Rust DV audio unshuffler -> AAC-LC).
    let pcm_out = dir.join("ntsc_audio.s16");
    ffmpeg_run(&[
        "-i", cal_ntsc.to_str().unwrap(),
        "-vn", "-f", "s16le", "-acodec", "pcm_s16le",
        pcm_out.to_str().unwrap(),
    ]);
    let pcm_bytes = fs::read(&pcm_out).unwrap();
    let max_amp = pcm_bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]).unsigned_abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_amp > 500,
        "Decoded DV audio track must carry real audio energy, got max amplitude {max_amp}"
    );
}

#[test]
fn real_mp4_and_dv_avi_preserve_all_audio_tracks_through_calibration_and_restore() {
    let scratch = Scratch::new("real-mp4-avi");
    let dir = scratch.path();

    // 1. Real H.264 MP4 with TWO audio tracks (AAC stereo + AC-3 stereo).
    let src_mp4 = dir.join("dual_audio.mp4");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.3:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.3",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-c:a:0", "aac", "-ac", "2", "-ar", "48000", "-b:a:0", "128k",
        "-c:a:1", "ac3", "-ac", "2", "-ar", "48000", "-b:a:1", "192k",
        src_mp4.to_str().unwrap(),
    ]);
    let cal_mp4 = dir.join("cal_dual.mp4");
    let cal = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": src_mp4.to_str().unwrap(),
                "output": cal_mp4.to_str().unwrap(),
            })
            .to_string(),
        ],
    );
    assert_eq!(cal["format"], "mp4");
    assert_eq!(cal["audio_track_count"], 2, "{cal}");
    assert_ffmpeg_decodes_cleanly(&cal_mp4);
    let probe_cal = ffprobe_json(&cal_mp4);
    assert_eq!(
        probe_cal["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
        2,
        "{probe_cal}"
    );

    // 2. Real DV-in-AVI with stereo PCM audio.
    let src_avi = dir.join("capture_dv.avi");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.2:size=720x480:rate=30000/1001",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2",
        "-c:v", "dvvideo", "-pix_fmt", "yuv411p",
        "-c:a", "pcm_s16le", "-ac", "2", "-ar", "48000",
        "-f", "avi",
        src_avi.to_str().unwrap(),
    ]);
    let res_avi_mp4 = dir.join("restored_dv_avi.mp4");
    let res = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": src_avi.to_str().unwrap(),
                "output": res_avi_mp4.to_str().unwrap(),
                "workers": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "avi");
    assert_eq!(res["width"], 720);
    assert_eq!(res["height"], 480);
    assert_eq!(res["audio_track_count"], 1, "{res}");
    assert_ffmpeg_decodes_cleanly(&res_avi_mp4);
    let probe_avi = ffprobe_json(&res_avi_mp4);
    assert_eq!(
        probe_avi["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
        1,
        "{probe_avi}"
    );
}

#[test]
fn operations_widget_preserves_all_39_master_controls_plus_vhs_and_valid_digest() {
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let controls = ops["controls"].as_object().unwrap();
    assert_eq!(
        controls.len(),
        43,
        "Expected 39 master controls + 4 VHS calibration/restore/intake/presets controls"
    );
    for expected in [
        "timeline_edl",
        "hw_encoder_tuning",
        "workload_scheduler",
        "accel_kernels",
        "codec_widgets",
        "crash_safe_recover",
        "network_delivery",
        "memory_budget",
        "library_catalog",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
    ] {
        assert!(
            controls.contains_key(expected),
            "operations.dzv3 missing control {expected}"
        );
    }
    let declared = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}

#[test]
fn audit_regression_field_order_choices_presets_errors_raw_audio_count_and_mp4_non_audio_tracks() {
    let dir_guard = Scratch::new("audit_regressions");
    let dir = dir_guard.path();

    // 1. Real MP4 with 2 audio tracks PLUS a non-audio mov_text subtitle track:
    //    must report and preserve exactly 2 audio tracks (never misclassify subtitles as AAC!).
    let srt_path = dir.join("subs.srt");
    fs::write(
        &srt_path,
        "1\n00:00:00,000 --> 00:00:00,200\nCalibration test caption\n",
    )
    .unwrap();
    let mp4_with_sub = dir.join("multi_audio_plus_sub.mp4");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.25:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.25",
        "-i", srt_path.to_str().unwrap(),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:s:0",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-c:a:0", "aac", "-b:a:0", "128k",
        "-c:a:1", "ac3", "-b:a:1", "192k",
        "-c:s", "mov_text",
        mp4_with_sub.to_str().unwrap(),
    ]);

    // legacy_intake must see exactly 2 audio tracks (not 3).
    let intake = cli(
        dir,
        &[
            "--legacy-intake",
            &json!({"source": mp4_with_sub.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(
        intake["files"][0]["survey"]["audio"]
            .as_array()
            .unwrap()
            .len(),
        2,
        "mov_text subtitle track must not be counted as audio: {intake}"
    );

    // vhs_calibration to MP4 must preserve exactly 2 audio tracks and decode cleanly.
    let cal_mp4 = dir.join("cal_sub_ignored.mp4");
    let cal = cli(
        dir,
        &[
            "--vhs-calibrate",
            &json!({
                "source": mp4_with_sub.to_str().unwrap(),
                "output": cal_mp4.to_str().unwrap(),
                "delay_limit": 80,
            })
            .to_string(),
        ],
    );
    assert_eq!(cal["audio_track_count"], 2, "{cal}");
    assert_ffmpeg_decodes_cleanly(&cal_mp4);
    let probe = ffprobe_json(&cal_mp4);
    assert_eq!(
        probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
        2,
        "{probe}"
    );

    // vhs_calibration to raw .raw must honestly report 0 audio tracks (raw stores video only).
    let cal_raw = dir.join("cal_raw.raw");
    let cal_r = cli(
        dir,
        &[
            "--vhs-calibrate",
            &json!({
                "source": mp4_with_sub.to_str().unwrap(),
                "output": cal_raw.to_str().unwrap(),
            })
            .to_string(),
        ],
    );
    assert_eq!(cal_r["audio_track_count"], 0, "{cal_r}");

    // 2. vhs_restore accepts ALL 4 operations.dzv3 field_order choices + uncapped head_switch + boundary jitter/harmonics.
    for (choice, expected_label) in [
        ("auto", "progressive"),
        ("frames", "progressive"),
        ("top_field_first", "top field first"),
        ("bottom_field_first", "bottom field first"),
    ] {
        let out_mp4 = dir.join(format!("restore_{choice}.mp4"));
        let res = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": mp4_with_sub.to_str().unwrap(),
                    "output": out_mp4.to_str().unwrap(),
                    "field_order": choice,
                    "head_switch": 72,
                    "jitter_limit": 32,
                    "hum_harmonics": 4,
                    "workers": 2,
                })
                .to_string(),
            ],
        );
        assert_eq!(res["field_order"], expected_label, "choice={choice}: {res}");
        assert_eq!(res["audio_track_count"], 2, "choice={choice}: {res}");
    }

    // 3. restore_presets invalid geometry and partial dimensions fail with non-zero CLI exit & MCP isError=true.
    for bad_req in [
        json!({"width": 10, "height": 10}),
        json!({"width": 720}),
        json!({"target": 1080}),
        json!({"preset": "dvd-480-to-1080", "width": 720, "height": 480, "target": 99999}),
    ] {
        let (ok, stdout, _) = run(dir, &["--restore-presets", &bad_req.to_string()]);
        assert!(
            !ok,
            "Expected --restore-presets {bad_req} to exit non-zero, stdout={stdout}"
        );
    }
    let (ok_pos, _, _) = run(dir, &["--presets", "nonexistent-preset"]);
    assert!(
        !ok_pos,
        "Expected --presets nonexistent-preset to exit non-zero"
    );

    // 4. MCP --serve exposes `preset` property on restore_presets and returns isError=true on bad plan.
    let (_server, addr, key) = start_mcp_server(dir);
    let tools = mcp_rpc(&addr, &key, "tools/list", json!({}));
    let preset_tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "restore_presets")
        .expect("restore_presets in tools/list");
    assert!(
        preset_tool["inputSchema"]["properties"]
            .get("preset")
            .is_some(),
        "restore_presets MCP schema must advertise `preset`: {preset_tool}"
    );
    let bad_rpc = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({"name": "restore_presets", "arguments": {"width": 10, "height": 10}}),
    );
    assert_eq!(bad_rpc["isError"], true, "{bad_rpc}");
    // Scoped failure must not break subsequent valid calls.
    let ok_rpc = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({"name": "restore_presets", "arguments": {"preset": "dvd-480-to-1080", "width": 720, "height": 480}}),
    );
    assert_ne!(ok_rpc["isError"], true, "{ok_rpc}");
}

#[test]
fn unsupported_output_extensions_are_refused_without_writing_bogus_files_on_cli_and_rpc() {
    let scratch = Scratch::new("refuse-unsupported-ext");
    let dir = scratch.path();
    let source = tape_capture(dir, "valid.disctape", 64, 48, 2, 2, 2400, 48_000);
    let src_s = source.to_str().unwrap();

    let unsupported = ["mkv", "avi", "webm", "ts", "wav", "flac", "xyz"];

    // 1. CLI positional & JSON refusal for both --vhs-calibrate / --vhs-calibration and --vhs-restore.
    for ext in unsupported {
        let cal_pos = dir.join(format!("cal_pos.{ext}"));
        let (ok, _, stderr) = run(dir, &["--vhs-calibrate", src_s, cal_pos.to_str().unwrap()]);
        assert!(!ok && stderr.contains("Unsupported output"), "ext={ext} stderr={stderr}");
        assert!(!cal_pos.exists(), "CLI positional --vhs-calibrate wrote bogus .{ext}");

        let cal_json = dir.join(format!("cal_json.{ext}"));
        let (ok, _, stderr) = run(
            dir,
            &[
                "--vhs-calibration",
                &json!({"source": src_s, "output": cal_json.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(!ok && stderr.contains("Unsupported output"), "ext={ext} stderr={stderr}");
        assert!(!cal_json.exists(), "CLI JSON --vhs-calibration wrote bogus .{ext}");

        let res_pos = dir.join(format!("res_pos.{ext}"));
        let (ok, _, stderr) = run(dir, &["--vhs-restore", src_s, res_pos.to_str().unwrap()]);
        assert!(!ok && stderr.contains("Unsupported output"), "ext={ext} stderr={stderr}");
        assert!(!res_pos.exists(), "CLI positional --vhs-restore wrote bogus .{ext}");

        let res_json = dir.join(format!("res_json.{ext}"));
        let (ok, _, stderr) = run(
            dir,
            &[
                "--vhs-restore",
                &json!({"source": src_s, "output": res_json.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(!ok && stderr.contains("Unsupported output"), "ext={ext} stderr={stderr}");
        assert!(!res_json.exists(), "CLI JSON --vhs-restore wrote bogus .{ext}");
    }

    // 2. Served MCP RPC refusal with isError:true, zero files created, and scoped-failure isolation.
    let (_server, addr, key) = start_mcp_server(dir);
    for ext in unsupported {
        for (tool, prefix) in [("vhs_calibration", "rpc_cal"), ("vhs_restore", "rpc_res")] {
            let bad_out = dir.join(format!("{prefix}.{ext}"));
            let reply = mcp_rpc(
                &addr,
                &key,
                "tools/call",
                json!({
                    "name": tool,
                    "arguments": {
                        "input": json!({
                            "source": src_s,
                            "output": bad_out.to_str().unwrap(),
                        }).to_string()
                    }
                }),
            );
            assert_eq!(reply["isError"], true, "tool={tool} ext={ext} reply={reply}");
            assert!(!bad_out.exists(), "MCP {tool} wrote bogus .{ext}");
        }
    }

    // Follow-up valid RPC calls still succeed after scoped refusals.
    let good_out = dir.join("after_refusals.disctape");
    let ok_reply = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "input": json!({
                    "source": src_s,
                    "output": good_out.to_str().unwrap(),
                    "workers": 1,
                }).to_string()
            }
        }),
    );
    assert_eq!(ok_reply["isError"], false, "{ok_reply}");
    assert!(good_out.is_file());
}

fn inspect_disctape_audio(path: &Path) -> (u32, u32, u64, f32) {
    let bytes = fs::read(path).expect("read disctape");
    assert!(bytes.len() >= 49 && bytes.starts_with(&CONTAINER_MAGIC));
    let width = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
    let frame_count = u64::from_le_bytes(bytes[25..33].try_into().unwrap()) as usize;
    let channels = u32::from_le_bytes(bytes[33..37].try_into().unwrap());
    let sample_rate = u32::from_le_bytes(bytes[37..41].try_into().unwrap());
    let sound_frames = u64::from_le_bytes(bytes[41..49].try_into().unwrap());
    let video_bytes = frame_count * (width * height * 3 / 2);
    let audio_start = 49 + video_bytes;
    let audio_bytes = (sound_frames as usize) * (channels as usize) * 4;
    assert_eq!(bytes.len(), audio_start + audio_bytes);
    let peak = bytes[audio_start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs())
        .fold(0.0f32, f32::max);
    (channels, sample_rate, sound_frames, peak)
}

#[test]
fn mp4_aac_and_ac3_preserve_nonzero_audio_on_disctape_and_mov_writes_qt_brand() {
    let scratch = Scratch::new("mp4-to-disctape-and-mov");
    let dir = scratch.path();

    // Build three real MP4 sources: AAC-only, AC-3-only, and dual AAC + AC-3.
    let mp4_aac = dir.join("src_aac.mp4");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.3:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-ar", "48000", "-b:a", "128k",
        mp4_aac.to_str().unwrap(),
    ]);

    let mp4_ac3 = dir.join("src_ac3.mp4");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.3:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.3",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-c:a", "ac3", "-ac", "2", "-ar", "48000", "-b:a", "192k",
        mp4_ac3.to_str().unwrap(),
    ]);

    let mp4_dual = dir.join("src_aac_ac3.mp4");
    ffmpeg_run(&[
        "-f", "lavfi", "-i", "smptebars=duration=0.3:size=320x240:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=0.3",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "libx264", "-profile:v", "baseline", "-pix_fmt", "yuv420p",
        "-c:a:0", "aac", "-ac", "2", "-ar", "48000", "-b:a:0", "128k",
        "-c:a:1", "ac3", "-ac", "2", "-ar", "48000", "-b:a:1", "192k",
        mp4_dual.to_str().unwrap(),
    ]);

    for (tag, src) in [("aac", &mp4_aac), ("ac3", &mp4_ac3), ("dual", &mp4_dual)] {
        let cal_tape = dir.join(format!("cal_{tag}.disctape"));
        let cal = cli(
            dir,
            &[
                "--vhs-calibration",
                &json!({
                    "source": src.to_str().unwrap(),
                    "output": cal_tape.to_str().unwrap(),
                })
                .to_string(),
            ],
        );
        assert_eq!(cal["audio_track_count"], 1, "cal {tag}: {cal}");
        let (ch, sr, frames, peak) = inspect_disctape_audio(&cal_tape);
        assert_eq!(ch, 2, "cal {tag} channels");
        assert_eq!(sr, 48_000, "cal {tag} sample_rate");
        assert!(frames >= 8_000, "cal {tag} sound_frames={frames}");
        assert!(peak > 0.05, "cal {tag} decoded PCM must be non-silent, peak={peak}");

        let res_tape = dir.join(format!("res_{tag}.disctape"));
        let res = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src.to_str().unwrap(),
                    "output": res_tape.to_str().unwrap(),
                    "workers": 2,
                })
                .to_string(),
            ],
        );
        assert_eq!(res["audio_track_count"], 1, "res {tag}: {res}");
        let (rch, rsr, rframes, rpeak) = inspect_disctape_audio(&res_tape);
        assert_eq!(rch, 2, "res {tag} channels");
        assert_eq!(rsr, 48_000, "res {tag} sample_rate");
        assert!(rframes >= 8_000, "res {tag} sound_frames={rframes}");
        assert!(rpeak > 0.05, "res {tag} decoded PCM must be non-silent, peak={rpeak}");
    }

    // Round-trip one MP4-derived .disctape back to .mp4 and verify with ffprobe/ffmpeg.
    let roundtrip_mp4 = dir.join("roundtrip_from_disctape.mp4");
    let rt = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": dir.join("cal_dual.disctape").to_str().unwrap(),
                "output": roundtrip_mp4.to_str().unwrap(),
                "workers": 1,
            })
            .to_string(),
        ],
    );
    assert_eq!(rt["audio_track_count"], 1, "{rt}");
    assert_ffmpeg_decodes_cleanly(&roundtrip_mp4);

    // QuickTime .mov outputs from both calibration and restore must carry `qt  ` major brand.
    for (flag, out_name) in [
        ("--vhs-calibration", "calibrated_dual.mov"),
        ("--vhs-restore", "restored_dual.mov"),
    ] {
        let mov_path = dir.join(out_name);
        let rep = cli(
            dir,
            &[
                flag,
                &json!({
                    "source": mp4_dual.to_str().unwrap(),
                    "output": mov_path.to_str().unwrap(),
                })
                .to_string(),
            ],
        );
        assert_eq!(rep["audio_track_count"], 2, "{flag}: {rep}");
        let mov_bytes = fs::read(&mov_path).unwrap();
        assert_eq!(&mov_bytes[4..12], b"ftypqt  ", "{out_name} must use qt   major brand");
        assert_ffmpeg_decodes_cleanly(&mov_path);
        let probed = ffprobe_json(&mov_path);
        assert_eq!(
            probed["format"]["tags"]["major_brand"].as_str(),
            Some("qt  "),
            "{probed}"
        );
    }
}

#[test]
fn relocated_binary_runs_outside_repo_without_design_directory() {
    let ext_dir = std::env::temp_dir().join(format!(
        "disc-vhs-relocated-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&ext_dir).unwrap();
    struct CleanTmp(PathBuf);
    impl Drop for CleanTmp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = CleanTmp(ext_dir.clone());

    let bin_src = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let bin_name = bin_src.file_name().unwrap();
    let bin_dst = ext_dir.join(bin_name);
    fs::copy(bin_src, &bin_dst).unwrap();

    let tape = tape_capture(&ext_dir, "in.disctape", 64, 48, 2, 2, 1600, 48_000);
    let out_tape = ext_dir.join("out.disctape");

    for args in [
        vec![
            "--vhs-calibration".to_owned(),
            json!({"source": tape.to_str().unwrap(), "output": ext_dir.join("cal.disctape").to_str().unwrap()}).to_string(),
        ],
        vec![
            "--vhs-restore".to_owned(),
            json!({"source": tape.to_str().unwrap(), "output": out_tape.to_str().unwrap(), "workers": 1}).to_string(),
        ],
        vec![
            "--legacy-intake".to_owned(),
            json!({"source": tape.to_str().unwrap()}).to_string(),
        ],
        vec![
            "--restore-presets".to_owned(),
            json!({"preset": "dvd-480-to-1080", "width": 720, "height": 480}).to_string(),
        ],
    ] {
        let out = Command::new(&bin_dst)
            .current_dir(&ext_dir)
            .env("DISC_LIBRARY_DATA", &ext_dir)
            .args(&args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "relocated binary failed on {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn mcp_rpc_envelope(addr: &str, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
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
    serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
}

#[test]
fn interlaced_h264_mp4_and_mov_auto_detect_field_order_and_deinterlace() {
    let scratch = Scratch::new("interlaced-h264-mp4-mov");
    let dir = scratch.path();

    // Synthesize fast horizontally moving vertical bars at 50p and interlace
    // them into 25i TFF and 25i BFF H.264 MP4 and MOV containers so each coded
    // frame has strong field-to-field combing.
    let moving_50p = "geq=lum='if(lt(mod(X+N*12\\,64)\\,32)\\,220\\,36)':cb=128:cr=128";
    let tff_mp4 = dir.join("interlaced_tff.mp4");
    let tff_mov = dir.join("interlaced_tff.mov");
    let bff_mp4 = dir.join("interlaced_bff.mp4");
    let bff_mov = dir.join("interlaced_bff.mov");

    for (out, tinterlace_mode, x264_flag) in [
        (&tff_mp4, "interleave_top", "tff=1"),
        (&tff_mov, "interleave_top", "tff=1"),
        (&bff_mp4, "interleave_bottom", "bff=1"),
        (&bff_mov, "interleave_bottom", "bff=1"),
    ] {
        let vf = format!("{moving_50p},tinterlace=mode={tinterlace_mode}");
        ffmpeg_run(&[
            "-f", "lavfi",
            "-i", "color=c=black:s=160x120:r=50:d=0.32,format=yuv420p",
            "-vf", &vf,
            "-c:v", "libx264",
            "-flags", "+ilme+ildct",
            "-x264-params", x264_flag,
            "-pix_fmt", "yuv420p",
            out.to_str().unwrap(),
        ]);
    }

    // Also build a baseline frame_mbs_only_flag==1 H.264 MP4 whose interlacing
    // is signaled strictly by the container `fiel` box (detail 9 = TFF, 14 = BFF).
    let raw_combed = dir.join("combed_base.mp4");
    let vf_top = format!("{moving_50p},tinterlace=mode=interleave_top");
    ffmpeg_run(&[
        "-f", "lavfi",
        "-i", "color=c=black:s=160x120:r=50:d=0.32,format=yuv420p",
        "-vf", &vf_top,
        "-c:v", "libx264",
        "-profile:v", "baseline",
        "-pix_fmt", "yuv420p",
        raw_combed.to_str().unwrap(),
    ]);
    let fiel_tff_mp4 = dir.join("fiel_tff.mp4");
    let _ = cli(
        dir,
        &[
            "--interchange-atoms",
            &json!({
                "source": raw_combed.to_str().unwrap(),
                "output": fiel_tff_mp4.to_str().unwrap(),
                "fields": 2,
                "field_detail": 9,
            })
            .to_string(),
        ],
    );
    let fiel_bff_mp4 = dir.join("fiel_bff.mp4");
    let _ = cli(
        dir,
        &[
            "--interchange-atoms",
            &json!({
                "source": raw_combed.to_str().unwrap(),
                "output": fiel_bff_mp4.to_str().unwrap(),
                "fields": 2,
                "field_detail": 14,
            })
            .to_string(),
        ],
    );

    for (tag, src, expected_label, forced_choice) in [
        ("tff_mp4", &tff_mp4, "top field first", "top_field_first"),
        ("tff_mov", &tff_mov, "top field first", "top_field_first"),
        ("bff_mp4", &bff_mp4, "bottom field first", "bottom_field_first"),
        ("bff_mov", &bff_mov, "bottom field first", "bottom_field_first"),
        ("fiel_tff", &fiel_tff_mp4, "top field first", "top_field_first"),
        ("fiel_bff", &fiel_bff_mp4, "bottom field first", "bottom_field_first"),
    ] {
        let out_default = dir.join(format!("restored_default_{tag}.disctape"));
        let rep_default = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src.to_str().unwrap(),
                    "output": out_default.to_str().unwrap(),
                    "deinterlace": "bob",
                    "workers": 2,
                })
                .to_string(),
            ],
        );
        assert_eq!(
            rep_default["field_order"], expected_label,
            "{tag} default field_order should detect {expected_label}: {rep_default}"
        );
        let before_combing = rep_default["before"]["combing"].as_f64().unwrap();
        let after_combing = rep_default["after"]["combing"].as_f64().unwrap();
        assert!(
            before_combing > 0.3,
            "{tag} fixture must exhibit real interlace combing before restore, got {before_combing}"
        );
        assert!(
            after_combing < before_combing * 0.4,
            "{tag} auto restore must deinterlace combing ({before_combing} -> {after_combing})"
        );

        let out_forced = dir.join(format!("restored_forced_{tag}.disctape"));
        let rep_forced = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src.to_str().unwrap(),
                    "output": out_forced.to_str().unwrap(),
                    "field_order": forced_choice,
                    "deinterlace": "bob",
                    "workers": 2,
                })
                .to_string(),
            ],
        );
        let forced_after = rep_forced["after"]["combing"].as_f64().unwrap();
        assert!(
            (after_combing - forced_after).abs() < 1e-6,
            "{tag} auto combing ({after_combing}) must match forced {forced_choice} ({forced_after})"
        );
    }
}

#[test]
fn settings_set_and_dotted_settings_set_enforce_operation_defaults_parity() {
    let scratch = Scratch::new("settings-operation-defaults-parity");
    let dir = scratch.path();
    let (_server, addr, key) = start_mcp_server(dir);

    let invalid_cases: &[(&str, Value)] = &[
        ("vhs_calibration", json!({"bogus": 1})),
        ("vhs_calibration", json!({"setup": 200})),
        ("vhs_calibration", json!({"delay_limit": 0})),
        ("vhs_calibration", json!({"setup": null})),
        ("vhs_calibration", json!({"levels": ""})),
        ("vhs_calibration", json!({"source": "/tmp/in.disctape"})),
        ("vhs_restore", json!({"bogus": 1})),
        ("vhs_restore", json!({"luma": 2.0})),
        ("vhs_restore", json!({"jitter_limit": 0})),
        ("vhs_restore", json!({"jitter_limit": 33})),
        ("vhs_restore", json!({"jitter_limit": 99_999_999})),
        ("vhs_restore", json!({"hum_harmonics": 5})),
        ("vhs_restore", json!({"hum_harmonics": 99})),
        ("vhs_restore", json!({"click_threshold": 0.0})),
        ("vhs_restore", json!({"click_threshold": 1.49})),
        ("vhs_restore", json!({"click_threshold": 12.01})),
        ("vhs_restore", json!({"click_threshold": 1e6})),
        ("vhs_restore", json!({"click_threshold": "NaN"})),
        ("vhs_restore", json!({"click_threshold": "inf"})),
        ("vhs_restore", json!({"workers": 257})),
        ("vhs_restore", json!({"workers": 100_000})),
        ("vhs_restore", json!({"hum": "   "})),
        ("vhs_restore", json!({"deinterlace": null})),
        ("legacy_intake", json!({"bogus": 1})),
        ("legacy_intake", json!({"sources": [""]})),
        ("legacy_intake", json!({"source": "/tmp/in.dv"})),
        ("restore_presets", json!({"bogus": 1})),
        ("restore_presets", json!({"preset": "no-such-preset"})),
        ("restore_presets", json!({"width": 720})),
        ("restore_presets", json!({"ask": null})),
    ];

    for (op_key, bad_obj) in invalid_cases {
        let bad_text = bad_obj.to_string();

        // 1. CLI --settings-set refuses invalid defaults.
        let (ok_cli, _, stderr_cli) =
            run(dir, &["--settings-set", &format!("{op_key}={bad_text}")]);
        assert!(
            !ok_cli && !stderr_cli.trim().is_empty(),
            "CLI --settings-set accepted invalid {op_key}={bad_text}"
        );

        // 2. MCP tools/call settings_set refuses both string and object values.
        for val in [Value::String(bad_text.clone()), bad_obj.clone()] {
            let reply = mcp_rpc(
                &addr,
                &key,
                "tools/call",
                json!({
                    "name": "settings_set",
                    "arguments": { "key": op_key, "value": val }
                }),
            );
            assert_eq!(
                reply["isError"], true,
                "MCP settings_set accepted invalid {op_key}={bad_text}: {reply}"
            );
        }

        // 3. MCP dotted JSON-RPC `settings.set` refuses both string and object values.
        for val in [Value::String(bad_text.clone()), bad_obj.clone()] {
            let env = mcp_rpc_envelope(
                &addr,
                &key,
                "settings.set",
                json!({ "key": op_key, "value": val }),
            );
            assert!(
                env.get("error").is_some(),
                "MCP dotted settings.set accepted invalid {op_key}={bad_text}: {env}"
            );
        }
    }

    // Valid defaults still succeed across CLI, MCP settings_set, and dotted settings.set.
    let (ok_valid_cli, _, stderr_v) =
        run(dir, &["--settings-set", r#"vhs_calibration={"setup":7.5}"#]);
    assert!(ok_valid_cli, "{stderr_v}");

    let ok_mcp_set = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": { "key": "vhs_restore", "value": r#"{"workers":2,"hum":"auto"}"# }
        }),
    );
    assert_eq!(ok_mcp_set["isError"], false, "{ok_mcp_set}");

    let ok_dotted = mcp_rpc_envelope(
        &addr,
        &key,
        "settings.set",
        json!({ "key": "restore_presets", "value": {"preset": "tape-interlaced"} }),
    );
    assert!(ok_dotted.get("error").is_none(), "{ok_dotted}");
}

#[test]
fn mcp_tools_list_schemas_dzv3_sources_parity_and_delay_limit_minimum() {
    let scratch = Scratch::new("mcp-schema-dzv3-parity");
    let dir = scratch.path();
    let (_server, addr, key) = start_mcp_server(dir);

    let tools_reply = mcp_rpc(&addr, &key, "tools/list", json!({}));
    let tools = tools_reply["tools"].as_array().unwrap();
    let find_tool = |name: &str| -> &Value {
        tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("missing tool {name}"))
    };

    for name in ["vhs_calibration", "vhs_restore", "legacy_intake", "restore_presets"] {
        let schema = &find_tool(name)["inputSchema"];
        assert_eq!(
            schema["additionalProperties"], false,
            "{name} inputSchema must set additionalProperties=false: {schema}"
        );
    }

    let cal_props = &find_tool("vhs_calibration")["inputSchema"]["properties"];
    assert_eq!(cal_props["delay_limit"]["type"], "integer");
    assert_eq!(cal_props["delay_limit"]["minimum"], 1);
    assert!(cal_props["delay_limit"].get("maximum").is_none());
    for k in [
        "input",
        "source",
        "output",
        "size",
        "levels",
        "setup",
        "border",
        "chroma",
        "delay_limit",
        "reference",
        "crop_border",
    ] {
        assert!(cal_props.get(k).is_some(), "vhs_calibration missing {k}");
    }

    let res_props = &find_tool("vhs_restore")["inputSchema"]["properties"];
    assert_eq!(
        res_props["jitter_limit"],
        json!({"type": "integer", "minimum": 1, "maximum": 32})
    );
    assert_eq!(
        res_props["hum_harmonics"],
        json!({"type": "integer", "minimum": 0, "maximum": 4})
    );
    assert_eq!(
        res_props["click_threshold"],
        json!({"type": "number", "minimum": 1.5, "maximum": 12.0})
    );
    assert_eq!(
        res_props["workers"],
        json!({"type": "integer", "minimum": 0, "maximum": 256})
    );

    let intake_props = &find_tool("legacy_intake")["inputSchema"]["properties"];
    assert_eq!(intake_props["source"]["type"], "string");
    assert_eq!(intake_props["sources"]["type"], "array");
    assert_eq!(intake_props["sources"]["items"]["type"], "string");

    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let intake_fields: Vec<&str> = ops["controls"]["legacy_intake"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        intake_fields.iter().any(|f| f.starts_with("sources:")),
        "operations.dzv3 legacy_intake must declare sources: {intake_fields:?}"
    );

    // Direct MCP arguments form works for legacy_intake with `sources` array,
    // while unknown fields are rejected across all 3 MCP forms and direct RPC.
    let dv = dir.join("clip_a.dv");
    let avi = dir.join("clip_b.avi");
    fs::write(&dv, build_synthetic_dv(1, (0, 0, 0, 0, false))).unwrap();
    fs::write(&avi, build_avi(25, 1)).unwrap();

    let ok_sources = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "legacy_intake",
            "arguments": {
                "sources": [dv.to_str().unwrap(), avi.to_str().unwrap()]
            }
        }),
    );
    assert_eq!(ok_sources["isError"], false, "{ok_sources}");
    assert_eq!(ok_sources["structuredContent"]["sources"], 2);

    for (tool, args) in [
        ("vhs_calibration", json!({"source": dv.to_str().unwrap(), "output": dir.join("o.raw").to_str().unwrap(), "bogus": 1})),
        ("vhs_restore", json!({"source": dv.to_str().unwrap(), "output": dir.join("o.disctape").to_str().unwrap(), "bogus": 1})),
        ("legacy_intake", json!({"source": dv.to_str().unwrap(), "bogus": 1})),
        ("restore_presets", json!({"preset": "film-grain", "bogus": 1})),
    ] {
        for wrapped in [
            args.clone(),
            json!({"input": args}),
            json!({"input": args.to_string()}),
        ] {
            let bad = mcp_rpc(
                &addr,
                &key,
                "tools/call",
                json!({"name": tool, "arguments": wrapped}),
            );
            assert_eq!(bad["isError"], true, "tool={tool} args={wrapped}: {bad}");
        }
        let direct_env = mcp_rpc_envelope(&addr, &key, tool, args);
        assert!(direct_env.get("error").is_some(), "direct RPC {tool}: {direct_env}");
    }
}

#[test]
fn present_null_empty_and_blank_optionals_and_duplicate_cli_flags_are_refused() {
    let scratch = Scratch::new("null-blank-duplicate-refusal");
    let dir = scratch.path();
    let source = tape_capture(dir, "in.disctape", 64, 48, 2, 2, 1600, 48_000);
    let src_s = source.to_str().unwrap();
    let out_cal = dir.join("cal.disctape");
    let out_res = dir.join("res.disctape");
    let out_cal_s = out_cal.to_str().unwrap();
    let out_res_s = out_res.to_str().unwrap();

    let (_server, addr, key) = start_mcp_server(dir);

    for bad_val in [Value::Null, json!(""), json!("   ")] {
        for cal_field in [
            "setup",
            "delay_limit",
            "levels",
            "border",
            "size",
            "reference",
            "crop_border",
            "chroma",
        ] {
            let mut payload = json!({"source": src_s, "output": out_cal_s});
            payload[cal_field] = bad_val.clone();

            let (ok_cli, _, stderr) = run(dir, &["--vhs-calibration", &payload.to_string()]);
            assert!(
                !ok_cli && !stderr.trim().is_empty(),
                "CLI --vhs-calibration accepted {cal_field}={bad_val}"
            );

            for wrapped in [
                payload.clone(),
                json!({"input": payload}),
                json!({"input": payload.to_string()}),
            ] {
                let rep = mcp_rpc(
                    &addr,
                    &key,
                    "tools/call",
                    json!({"name": "vhs_calibration", "arguments": wrapped}),
                );
                assert_eq!(
                    rep["isError"], true,
                    "MCP vhs_calibration accepted {cal_field}={bad_val} in {wrapped}: {rep}"
                );
            }
        }

        for res_field in [
            "size",
            "field_order",
            "deinterlace",
            "motion",
            "luma",
            "chroma",
            "temporal",
            "tracking",
            "jitter_limit",
            "head_switch",
            "chroma_alignment",
            "hum",
            "hum_harmonics",
            "hiss",
            "clicks",
            "click_threshold",
            "dc",
            "workers",
            "tune",
        ] {
            let mut payload = json!({"source": src_s, "output": out_res_s});
            payload[res_field] = bad_val.clone();

            let (ok_cli, _, stderr) = run(dir, &["--vhs-restore", &payload.to_string()]);
            assert!(
                !ok_cli && !stderr.trim().is_empty(),
                "CLI --vhs-restore accepted {res_field}={bad_val}"
            );

            for wrapped in [
                payload.clone(),
                json!({"input": payload}),
                json!({"input": payload.to_string()}),
            ] {
                let rep = mcp_rpc(
                    &addr,
                    &key,
                    "tools/call",
                    json!({"name": "vhs_restore", "arguments": wrapped}),
                );
                assert_eq!(
                    rep["isError"], true,
                    "MCP vhs_restore accepted {res_field}={bad_val} in {wrapped}: {rep}"
                );
            }
        }
    }

    // Duplicate CLI flags must be refused as duplicate-option errors.
    for dup_args in [
        vec!["--vhs-calibrate", src_s, out_cal_s, "--setup", "0", "--setup", "50"],
        vec!["--vhs-calibrate", src_s, out_cal_s, "--levels", "legal", "--levels", "full"],
        vec!["--vhs-calibrate", src_s, out_cal_s, "--no-border", "--no-border"],
        vec!["--vhs-calibrate", src_s, out_cal_s, "--crop-border", "--crop-border"],
        vec!["--vhs-calibrate", src_s, out_cal_s, "--delay-limit", "2", "--delay-limit", "8"],
        vec!["--vhs-restore", src_s, out_res_s, "--deinterlace", "bob", "--deinterlace", "none"],
        vec!["--vhs-restore", src_s, out_res_s, "--luma", "0.2", "--luma", "0.5"],
        vec!["--vhs-restore", src_s, out_res_s, "--field-order", "auto", "--field-order", "tff"],
        vec!["--vhs-restore", src_s, out_res_s, "--no-chroma-align", "--no-chroma-align"],
        vec!["--presets", "--ask", "--ask"],
    ] {
        let (ok, _, stderr) = run(dir, &dup_args);
        assert!(
            !ok && stderr.to_ascii_lowercase().contains("duplicate"),
            "expected duplicate option refusal for {dup_args:?}, stderr={stderr}"
        );
    }
}

#[test]
fn out_of_range_restore_numeric_bounds_rejected_across_cli_rpc_and_settings() {
    let scratch = Scratch::new("out-of-range-restore-bounds");
    let dir = scratch.path();
    // Use 320x240 specifically so workers=100000 cannot silently cap to row count 240.
    let source = tape_capture(dir, "in_240p.disctape", 320, 240, 2, 2, 1600, 48_000);
    let src_s = source.to_str().unwrap();

    // 1. Positional CLI refuses all out-of-range values with non-zero exit and writes no output.
    let bad_cli_flags: &[(&str, &str)] = &[
        ("--jitter-limit", "0"),
        ("--jitter-limit", "33"),
        ("--jitter-limit", "99999999"),
        ("--jitter-limit", "-1"),
        ("--hum-harmonics", "5"),
        ("--hum-harmonics", "99"),
        ("--hum-harmonics", "-1"),
        ("--click-threshold", "0"),
        ("--click-threshold", "1.49"),
        ("--click-threshold", "12.01"),
        ("--click-threshold", "1e6"),
        ("--click-threshold", "NaN"),
        ("--click-threshold", "inf"),
        ("--click-threshold", "-inf"),
        ("--workers", "257"),
        ("--workers", "100000"),
        ("--workers", "-1"),
    ];
    for (idx, (flag, bad)) in bad_cli_flags.iter().enumerate() {
        let never_out = dir.join(format!("never_cli_{idx}.disctape"));
        let (ok, stdout, stderr) = run(
            dir,
            &["--vhs-restore", src_s, never_out.to_str().unwrap(), flag, bad],
        );
        assert!(
            !ok && !stderr.trim().is_empty(),
            "Positional CLI accepted {flag} {bad}: stdout={stdout} stderr={stderr}"
        );
        assert!(
            !never_out.exists(),
            "Failed positional CLI {flag} {bad} must not create output"
        );
    }

    // 2. JSON CLI and --serve RPC (all 3 MCP forms + direct JSON-RPC) refuse out-of-range values.
    let (_server, addr, key) = start_mcp_server(dir);
    let bad_json_fields: &[(&str, Value)] = &[
        ("jitter_limit", json!(0)),
        ("jitter_limit", json!(33)),
        ("jitter_limit", json!(99_999_999)),
        ("jitter_limit", json!("0")),
        ("jitter_limit", json!("99999999")),
        ("hum_harmonics", json!(5)),
        ("hum_harmonics", json!(99)),
        ("hum_harmonics", json!("99")),
        ("click_threshold", json!(0.0)),
        ("click_threshold", json!(1.0)),
        ("click_threshold", json!(1.49)),
        ("click_threshold", json!(12.01)),
        ("click_threshold", json!(1e6)),
        ("click_threshold", json!("1e6")),
        ("click_threshold", json!("NaN")),
        ("click_threshold", json!("inf")),
        ("click_threshold", json!("-inf")),
        ("workers", json!(257)),
        ("workers", json!(100_000)),
        ("workers", json!("100000")),
    ];
    for (idx, (field, bad_val)) in bad_json_fields.iter().enumerate() {
        let never_out = dir.join(format!("never_json_{idx}.disctape"));
        let mut payload = json!({
            "source": src_s,
            "output": never_out.to_str().unwrap(),
        });
        payload[*field] = bad_val.clone();

        let (ok_cli, stdout, stderr) = run(dir, &["--vhs-restore", &payload.to_string()]);
        assert!(
            !ok_cli && !stderr.trim().is_empty(),
            "JSON CLI accepted {field}={bad_val}: stdout={stdout} stderr={stderr}"
        );

        for wrapped in [
            payload.clone(),
            json!({"input": payload}),
            json!({"input": payload.to_string()}),
        ] {
            let reply = mcp_rpc(
                &addr,
                &key,
                "tools/call",
                json!({"name": "vhs_restore", "arguments": wrapped}),
            );
            assert_eq!(
                reply["isError"], true,
                "MCP tools/call vhs_restore accepted {field}={bad_val} in {wrapped}: {reply}"
            );
        }

        let direct_env = mcp_rpc_envelope(&addr, &key, "vhs_restore", payload);
        assert!(
            direct_env.get("error").is_some(),
            "Direct JSON-RPC vhs_restore accepted {field}={bad_val}: {direct_env}"
        );
        assert!(
            !never_out.exists(),
            "Failed RPC {field}={bad_val} must not write output"
        );
    }

    // 3. Valid boundary values (including workers=0 auto and workers=256) succeed cleanly.
    let out_lo = dir.join("valid_lo.disctape");
    let rep_lo = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_s,
                "output": out_lo.to_str().unwrap(),
                "jitter_limit": 1,
                "hum_harmonics": 0,
                "click_threshold": 1.5,
                "workers": 0,
            }
        }),
    );
    assert_eq!(rep_lo["isError"], false, "{rep_lo}");
    assert!(rep_lo["structuredContent"]["workers"].as_u64().unwrap() >= 1);

    let out_hi = dir.join("valid_hi.disctape");
    let rep_hi = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_s,
                "output": out_hi.to_str().unwrap(),
                "jitter_limit": 32,
                "hum_harmonics": 4,
                "click_threshold": 12.0,
                "workers": 256,
            }
        }),
    );
    assert_eq!(rep_hi["isError"], false, "{rep_hi}");
}
