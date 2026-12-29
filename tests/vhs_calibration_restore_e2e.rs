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
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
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
        .args(["-hide_banner", "-i"])
        .arg(path)
        .output()
        .expect("ffprobe or ffmpeg must be installed in test environment");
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

fn ffprobe_json(path: &Path) -> Value {
    match Command::new("ffprobe")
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
    {
        Ok(out) => {
            assert!(
                out.status.success(),
                "ffprobe {} failed: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            serde_json::from_slice(&out.stdout).expect("ffprobe JSON")
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => probe_via_ffmpeg(path),
        Err(err) => panic!("ffprobe must be installed in test environment: {err}"),
    }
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
            out[y * width + x] = (noise(seed + y as u64 * width as u64 + x as u64) * 255.0) as u8;
        }
    }
    for y in (height - bottom)..height {
        for x in 0..width {
            out[y * width + x] =
                (noise(seed + 100_000 + y as u64 * width as u64 + x as u64) * 255.0) as u8;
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
    write_disctape_frames(
        &path,
        width,
        height,
        field_order,
        &frames,
        sound_samples,
        rate,
    );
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
    assert_eq!(
        from_settings["chroma"]["delay_limit"], 80,
        "{from_settings}"
    );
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
        streams
            .iter()
            .any(|s| s["codec_type"] == "video" && s["codec_name"] == "h264"),
        "{probed}"
    );
    assert_eq!(
        streams
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.4:size=720x480:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=0.4",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "3500k",
        "-c:a:0",
        "ac3",
        "-ac:0",
        "2",
        "-ar:0",
        "48000",
        "-b:a:0",
        "192k",
        "-c:a:1",
        "mp2",
        "-ac:1",
        "2",
        "-ar:1",
        "48000",
        "-b:a:1",
        "192k",
        "-f",
        "vob",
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
        intake["files"][0]["survey"]["audio"]
            .as_array()
            .unwrap()
            .len(),
        2,
        "VOB intake must report both audio tracks: {intake}"
    );
    assert_eq!(intake["files"][1]["survey"]["family"], "ifo", "{intake}");
    assert_eq!(
        intake["files"][1]["survey"]["audio"]
            .as_array()
            .unwrap()
            .len(),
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
    assert_eq!(
        astreams.len(),
        2,
        "all VOB audio tracks must be preserved: {probe_cal}"
    );
    assert!(
        astreams.iter().any(|a| a["codec_name"] == "ac3"),
        "{probe_cal}"
    );
    assert!(
        astreams.iter().any(|a| a["codec_name"] == "aac"),
        "{probe_cal}"
    );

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
    assert_eq!(
        res_audio.len(),
        2,
        "all IFO/VOB audio tracks must survive restore: {probe_res}"
    );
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.4:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=0.4",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "1500k",
        "-c:a:0",
        "ac3",
        "-ac:0",
        "2",
        "-ar:0",
        "48000",
        "-b:a:0",
        "192k",
        "-c:a:1",
        "aac",
        "-ac:1",
        "2",
        "-ar:1",
        "48000",
        "-b:a:1",
        "128k",
        "-mpegts_m2ts_mode",
        "1",
        "-f",
        "mpegts",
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
        intake["files"][0]["survey"]["audio"]
            .as_array()
            .unwrap()
            .len(),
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.2:size=720x480:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.2",
        "-c:v",
        "dvvideo",
        "-pix_fmt",
        "yuv411p",
        "-c:a",
        "pcm_s16le",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-f",
        "dv",
        ntsc_dv.to_str().unwrap(),
    ]);
    // Real PAL 720x576 4:2:0 DV25 with 48kHz stereo PCM audio.
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.2:size=720x576:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=523:sample_rate=48000:duration=0.2",
        "-c:v",
        "dvvideo",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-f",
        "dv",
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
    assert_eq!(
        intake["files"][0]["survey"]["audio"][0]["sample_rate"],
        48_000
    );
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
        streams
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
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
    let pv = pstreams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .unwrap();
    assert_eq!(pv["width"], 720);
    assert_eq!(pv["height"], 576);
    assert_eq!(
        pstreams
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count(),
        1,
        "{probe_pal}"
    );
    // Verify decoded audio in calibrated NTSC DV MP4 is genuinely non-silent
    // (real 440Hz sine decoded by pure-Rust DV audio unshuffler -> AAC-LC).
    let pcm_out = dir.join("ntsc_audio.s16");
    ffmpeg_run(&[
        "-i",
        cal_ntsc.to_str().unwrap(),
        "-vn",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=0.3",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a:0",
        "aac",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a:0",
        "128k",
        "-c:a:1",
        "ac3",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a:1",
        "192k",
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.2:size=720x480:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.2",
        "-c:v",
        "dvvideo",
        "-pix_fmt",
        "yuv411p",
        "-c:a",
        "pcm_s16le",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-f",
        "avi",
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
fn operations_widget_preserves_all_40_master_controls_plus_vhs_and_valid_digest() {
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let controls = ops["controls"].as_object().unwrap();
    assert!(
        controls.len() >= 48,
        "Expected at least 39 master controls + layout_scaling + scene_collections + 4 VHS calibration/restore/intake/presets controls + recording_pause + captions + streaming_outputs + disc_mastering + live_chapter_markers + whep_studio + color_scopes, got {}",
        controls.len()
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
        "layout_scaling",
        "scene_collections",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
        "captions",
        "streaming_outputs",
        "disc_mastering",
        "live_chapter_markers",
        "recording_pause",
        "whep_studio",
        "color_scopes",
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
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.25:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=0.25",
        "-i",
        srt_path.to_str().unwrap(),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-map",
        "3:s:0",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a:0",
        "aac",
        "-b:a:0",
        "128k",
        "-c:a:1",
        "ac3",
        "-b:a:1",
        "192k",
        "-c:s",
        "mov_text",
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
        assert!(
            !ok && stderr.contains("Unsupported output"),
            "ext={ext} stderr={stderr}"
        );
        assert!(
            !cal_pos.exists(),
            "CLI positional --vhs-calibrate wrote bogus .{ext}"
        );

        let cal_json = dir.join(format!("cal_json.{ext}"));
        let (ok, _, stderr) = run(
            dir,
            &[
                "--vhs-calibration",
                &json!({"source": src_s, "output": cal_json.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(
            !ok && stderr.contains("Unsupported output"),
            "ext={ext} stderr={stderr}"
        );
        assert!(
            !cal_json.exists(),
            "CLI JSON --vhs-calibration wrote bogus .{ext}"
        );

        let res_pos = dir.join(format!("res_pos.{ext}"));
        let (ok, _, stderr) = run(dir, &["--vhs-restore", src_s, res_pos.to_str().unwrap()]);
        assert!(
            !ok && stderr.contains("Unsupported output"),
            "ext={ext} stderr={stderr}"
        );
        assert!(
            !res_pos.exists(),
            "CLI positional --vhs-restore wrote bogus .{ext}"
        );

        let res_json = dir.join(format!("res_json.{ext}"));
        let (ok, _, stderr) = run(
            dir,
            &[
                "--vhs-restore",
                &json!({"source": src_s, "output": res_json.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(
            !ok && stderr.contains("Unsupported output"),
            "ext={ext} stderr={stderr}"
        );
        assert!(
            !res_json.exists(),
            "CLI JSON --vhs-restore wrote bogus .{ext}"
        );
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
            assert_eq!(
                reply["isError"], true,
                "tool={tool} ext={ext} reply={reply}"
            );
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
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a",
        "128k",
        mp4_aac.to_str().unwrap(),
    ]);

    let mp4_ac3 = dir.join("src_ac3.mp4");
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=0.3",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "ac3",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a",
        "192k",
        mp4_ac3.to_str().unwrap(),
    ]);

    let mp4_dual = dir.join("src_aac_ac3.mp4");
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=0.3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=0.3",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a:0",
        "aac",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a:0",
        "128k",
        "-c:a:1",
        "ac3",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-b:a:1",
        "192k",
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
        assert!(
            peak > 0.05,
            "cal {tag} decoded PCM must be non-silent, peak={peak}"
        );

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
        assert!(
            rpeak > 0.05,
            "res {tag} decoded PCM must be non-silent, peak={rpeak}"
        );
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
        assert_eq!(
            &mov_bytes[4..12],
            b"ftypqt  ",
            "{out_name} must use qt   major brand"
        );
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
        // Under multi-threaded test execution on Linux, a concurrent sibling
        // `fork()` while `fs::copy` had `bin_dst` open can briefly return
        // ETXTBSY (os error 26) until the sibling child completes `execve`.
        let out = {
            let mut attempt = 0u32;
            loop {
                match Command::new(&bin_dst)
                    .current_dir(&ext_dir)
                    .env("DISC_LIBRARY_DATA", &ext_dir)
                    .args(&args)
                    .output()
                {
                    Ok(output) => break output,
                    Err(e) if e.raw_os_error() == Some(26) && attempt < 40 => {
                        attempt += 1;
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    Err(e) => panic!("failed to execute relocated binary: {e}"),
                }
            }
        };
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
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:r=50:d=0.32,format=yuv420p",
            "-vf",
            &vf,
            "-c:v",
            "libx264",
            "-flags",
            "+ilme+ildct",
            "-x264-params",
            x264_flag,
            "-pix_fmt",
            "yuv420p",
            out.to_str().unwrap(),
        ]);
    }

    // Also build a baseline frame_mbs_only_flag==1 H.264 MP4 whose interlacing
    // is signaled strictly by the container `fiel` box (detail 9 = TFF, 14 = BFF).
    let raw_combed = dir.join("combed_base.mp4");
    let vf_top = format!("{moving_50p},tinterlace=mode=interleave_top");
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x120:r=50:d=0.32,format=yuv420p",
        "-vf",
        &vf_top,
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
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
        (
            "bff_mp4",
            &bff_mp4,
            "bottom field first",
            "bottom_field_first",
        ),
        (
            "bff_mov",
            &bff_mov,
            "bottom field first",
            "bottom_field_first",
        ),
        (
            "fiel_tff",
            &fiel_tff_mp4,
            "top field first",
            "top_field_first",
        ),
        (
            "fiel_bff",
            &fiel_bff_mp4,
            "bottom field first",
            "bottom_field_first",
        ),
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

    for name in [
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
    ] {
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
        (
            "vhs_calibration",
            json!({"source": dv.to_str().unwrap(), "output": dir.join("o.raw").to_str().unwrap(), "bogus": 1}),
        ),
        (
            "vhs_restore",
            json!({"source": dv.to_str().unwrap(), "output": dir.join("o.disctape").to_str().unwrap(), "bogus": 1}),
        ),
        (
            "legacy_intake",
            json!({"source": dv.to_str().unwrap(), "bogus": 1}),
        ),
        (
            "restore_presets",
            json!({"preset": "film-grain", "bogus": 1}),
        ),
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
        assert!(
            direct_env.get("error").is_some(),
            "direct RPC {tool}: {direct_env}"
        );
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
            "tbc",
            "hum",
            "hum_harmonics",
            "hiss",
            "wow_flutter",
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
        vec![
            "--vhs-calibrate",
            src_s,
            out_cal_s,
            "--setup",
            "0",
            "--setup",
            "50",
        ],
        vec![
            "--vhs-calibrate",
            src_s,
            out_cal_s,
            "--levels",
            "legal",
            "--levels",
            "full",
        ],
        vec![
            "--vhs-calibrate",
            src_s,
            out_cal_s,
            "--no-border",
            "--no-border",
        ],
        vec![
            "--vhs-calibrate",
            src_s,
            out_cal_s,
            "--crop-border",
            "--crop-border",
        ],
        vec![
            "--vhs-calibrate",
            src_s,
            out_cal_s,
            "--delay-limit",
            "2",
            "--delay-limit",
            "8",
        ],
        vec![
            "--vhs-restore",
            src_s,
            out_res_s,
            "--deinterlace",
            "bob",
            "--deinterlace",
            "none",
        ],
        vec![
            "--vhs-restore",
            src_s,
            out_res_s,
            "--luma",
            "0.2",
            "--luma",
            "0.5",
        ],
        vec![
            "--vhs-restore",
            src_s,
            out_res_s,
            "--field-order",
            "auto",
            "--field-order",
            "tff",
        ],
        vec![
            "--vhs-restore",
            src_s,
            out_res_s,
            "--no-chroma-align",
            "--no-chroma-align",
        ],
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
            &[
                "--vhs-restore",
                src_s,
                never_out.to_str().unwrap(),
                flag,
                bad,
            ],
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

fn decode_mp4_audio_track_mono_f32(path: &Path, track_index: usize, rate: u32) -> Vec<f32> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().unwrap(),
            "-map",
            &format!("0:a:{track_index}"),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            &rate.to_string(),
            "-",
        ])
        .output()
        .expect("ffmpeg decode audio track");
    assert!(
        out.status.success(),
        "ffmpeg decode audio track {track_index} of {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn goertzel_amplitude(samples: &[f32], rate: f64, target_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len() as f64;
    let mean = samples.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let w = 2.0 * std::f64::consts::PI * target_hz / rate;
    for (i, &s) in samples.iter().enumerate() {
        let x = s as f64 - mean;
        let angle = w * i as f64;
        re += x * angle.cos();
        im -= x * angle.sin();
    }
    2.0 * (re * re + im * im).sqrt() / n
}

fn write_wav_stereo_i16(path: &Path, rate: u32, left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    let frames = left.len();
    let data_bytes = (frames * 4) as u32;
    let riff_size = 36 + data_bytes;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&2u16.to_le_bytes()); // stereo
    buf.extend_from_slice(&rate.to_le_bytes());
    buf.extend_from_slice(&(rate * 4).to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let l = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let r = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&l.to_le_bytes());
        buf.extend_from_slice(&r.to_le_bytes());
    }
    fs::write(path, buf).unwrap();
}

#[test]
fn multitrack_vob_ac3_and_mp2_never_clobber_secondary_track_on_restore() {
    let scratch = Scratch::new("multitrack-ac3-mp2-no-clobber");
    let dir = scratch.path();
    let mix_vob = dir.join("mix.vob");

    // Track 0 = AC-3 (440 Hz), Track 1 = MP2 (1200 Hz, decoded internally to PCM).
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=64x48:rate=25:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1200:sample_rate=48000:duration=0.4",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "800k",
        "-c:a:0",
        "ac3",
        "-b:a:0",
        "192k",
        "-ac:a:0",
        "2",
        "-c:a:1",
        "mp2",
        "-b:a:1",
        "192k",
        "-ac:a:1",
        "2",
        "-f",
        "vob",
        mix_vob.to_str().unwrap(),
    ]);

    for (tag, extra) in [
        (
            "passthrough",
            json!({"hum": "off", "clicks": false, "dc": false, "hiss": 0.0}),
        ),
        (
            "cleaned",
            json!({"hum": "auto", "clicks": true, "dc": true, "hiss": 0.2}),
        ),
    ] {
        let out_mp4 = dir.join(format!("mix_{tag}.mp4"));
        let mut payload = json!({
            "source": mix_vob.to_str().unwrap(),
            "output": out_mp4.to_str().unwrap(),
        });
        for (k, v) in extra.as_object().unwrap() {
            payload[k] = v.clone();
        }
        let rep = cli(dir, &["--vhs-restore", &payload.to_string()]);
        assert_eq!(rep["audio_track_count"], 2, "{tag}: {rep}");
        assert_ffmpeg_decodes_cleanly(&out_mp4);

        let t0 = decode_mp4_audio_track_mono_f32(&out_mp4, 0, 48_000);
        let t1 = decode_mp4_audio_track_mono_f32(&out_mp4, 1, 48_000);
        let t0_440 = goertzel_amplitude(&t0, 48_000.0, 440.0);
        let t0_1200 = goertzel_amplitude(&t0, 48_000.0, 1200.0);
        let t1_440 = goertzel_amplitude(&t1, 48_000.0, 440.0);
        let t1_1200 = goertzel_amplitude(&t1, 48_000.0, 1200.0);

        assert!(
            t0_440 > 0.03 && t0_440 > t0_1200 * 10.0,
            "{tag}: Track 0 must carry 440 Hz (got 440={t0_440:.4}, 1200={t0_1200:.4})"
        );
        assert!(
            t1_1200 > 0.03 && t1_1200 > t1_440 * 10.0,
            "{tag}: Track 1 must carry 1200 Hz and NEVER be overwritten by Track 0's 440 Hz (got 440={t1_440:.4}, 1200={t1_1200:.4})"
        );
    }
}

#[test]
fn compressed_aac_and_ac3_tracks_are_genuinely_cleaned_and_reencoded_matching_report() {
    let scratch = Scratch::new("aac-ac3-genuine-clean");
    let dir = scratch.path();

    let rate = 48_000usize;
    let frames = 24_576usize;
    let mut sig = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f64 / rate as f64;
        let v = 0.35 * (2.0 * std::f64::consts::PI * 60.0 * t).sin()
            + 0.12 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
            + 0.20;
        sig.push(v as f32);
    }
    for idx in [4_800usize, 12_000, 18_000] {
        sig[idx] = 0.98;
    }
    let wav_path = dir.join("dirty_48k.wav");
    write_wav_stereo_i16(&wav_path, rate as u32, &sig, &sig);

    let aac_in = dir.join("aac_in.mp4");
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=0.512",
        "-i",
        wav_path.to_str().unwrap(),
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ar",
        "48000",
        "-ac",
        "2",
        aac_in.to_str().unwrap(),
    ]);

    let ac3_in = dir.join("ac3_in.mp4");
    ffmpeg_run(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=0.512",
        "-i",
        wav_path.to_str().unwrap(),
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "ac3",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        ac3_in.to_str().unwrap(),
    ]);

    for (codec_tag, src_mp4, hum_arg) in [
        ("aac_explicit60", &aac_in, json!(60.0)),
        ("aac_auto", &aac_in, json!("auto")),
        ("ac3_auto", &ac3_in, json!("auto")),
    ] {
        let in_pcm = decode_mp4_audio_track_mono_f32(src_mp4, 0, 48_000);
        let in_dc = (in_pcm.iter().copied().sum::<f32>() / in_pcm.len() as f32).abs();
        let in_60 = goertzel_amplitude(&in_pcm, 48_000.0, 60.0);
        let in_440 = goertzel_amplitude(&in_pcm, 48_000.0, 440.0);

        let out_mp4 = dir.join(format!("cleaned_{codec_tag}.mp4"));
        let rep = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src_mp4.to_str().unwrap(),
                    "output": out_mp4.to_str().unwrap(),
                    "hum": hum_arg,
                    "clicks": true,
                    "dc": true,
                    "hiss": 0.0,
                })
                .to_string(),
            ],
        );
        assert_ffmpeg_decodes_cleanly(&out_mp4);

        let before_hum = rep["before"]["hum_level"].as_f64().unwrap();
        let after_hum = rep["after"]["hum_level"].as_f64().unwrap();
        let clicks = rep["after"]["clicks"].as_u64().unwrap();
        assert!(
            after_hum < before_hum - 10.0,
            "{codec_tag}: report hum_level must drop by >10 dB, got {before_hum:.2} -> {after_hum:.2}"
        );
        assert!(
            clicks <= 20,
            "{codec_tag}: click detector must not hallucinate hundreds of clicks on compressed tones, got {clicks}"
        );

        let out_pcm = decode_mp4_audio_track_mono_f32(&out_mp4, 0, 48_000);
        let out_dc = (out_pcm.iter().copied().sum::<f32>() / out_pcm.len() as f32).abs();
        let out_60 = goertzel_amplitude(&out_pcm, 48_000.0, 60.0);
        let out_440 = goertzel_amplitude(&out_pcm, 48_000.0, 440.0);

        assert!(
            out_dc < 0.03 && out_dc < in_dc * 0.2,
            "{codec_tag}: decoded output DC offset must be removed (in={in_dc:.4}, out={out_dc:.4})"
        );
        assert!(
            out_60 < in_60 * 0.15,
            "{codec_tag}: decoded output 60 Hz hum must actually drop >85% (in={in_60:.4}, out={out_60:.4})"
        );
        assert!(
            out_440 > in_440 * 0.65,
            "{codec_tag}: 440 Hz programme tone must survive (in={in_440:.4}, out={out_440:.4})"
        );
    }
}

#[test]
fn hum_auto_detects_50_and_60_hz_at_48k_and_44k1_and_leaves_clean_tone_alone() {
    let scratch = Scratch::new("hum-auto-48k-44k1");
    let dir = scratch.path();

    let build_hum_tape = |name: &str, rate: u32, hum_hz: Option<f64>| -> PathBuf {
        let frames = (rate as usize) / 2; // 0.5s
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            let mut s = 0.20 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
            if let Some(hz) = hum_hz {
                s += 0.35 * (2.0 * std::f64::consts::PI * hz * t).sin();
            }
            samples.push(s as f32);
            samples.push(s as f32);
        }
        let y = vec![128u8; 64 * 48];
        let c = vec![128u8; 32 * 24];
        let mut raw = Vec::new();
        raw.extend_from_slice(b"DISCTAPE1");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&64u32.to_le_bytes());
        raw.extend_from_slice(&48u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes()); // progressive
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&rate.to_le_bytes());
        raw.extend_from_slice(&(frames as u64).to_le_bytes());
        raw.extend_from_slice(&y);
        raw.extend_from_slice(&c);
        raw.extend_from_slice(&c);
        for v in &samples {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let p = dir.join(name);
        fs::write(&p, raw).unwrap();
        p
    };

    let read_disctape_mono = |path: &Path| -> Vec<f32> {
        let bytes = fs::read(path).unwrap();
        let w = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
        let h = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
        let fcount = u64::from_le_bytes(bytes[25..33].try_into().unwrap()) as usize;
        let ch = u32::from_le_bytes(bytes[33..37].try_into().unwrap()) as usize;
        let audio_start = 49 + fcount * (w * h * 3 / 2);
        bytes[audio_start..]
            .chunks_exact(4 * ch)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    for (rate, hz) in [
        (48_000u32, 60.0),
        (48_000, 50.0),
        (44_100, 60.0),
        (44_100, 50.0),
    ] {
        let hz_u = hz as u32;
        let src = build_hum_tape(&format!("in_{rate}_{hz_u}.disctape"), rate, Some(hz));
        let dst = dir.join(format!("out_{rate}_{hz_u}.disctape"));
        let before_mono = read_disctape_mono(&src);
        let in_hum = goertzel_amplitude(&before_mono, rate as f64, hz);

        let rep = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src.to_str().unwrap(),
                    "output": dst.to_str().unwrap(),
                    "hum": "auto",
                    "hiss": 0.0,
                    "clicks": false,
                    "dc": false,
                    "luma": 0.0,
                    "chroma": 0.0,
                    "temporal": 0.0,
                    "tracking": 0.0,
                })
                .to_string(),
            ],
        );
        let after_mono = read_disctape_mono(&dst);
        let out_hum = goertzel_amplitude(&after_mono, rate as f64, hz);
        let out_440 = goertzel_amplitude(&after_mono, rate as f64, 440.0);
        assert!(
            out_hum < in_hum * 0.10,
            "sr={rate} hz={hz}: hum:auto must suppress {hz} Hz by >90% (in={in_hum:.4}, out={out_hum:.4})"
        );
        assert!(
            out_440 > 0.18,
            "sr={rate} hz={hz}: 440 Hz tone must stay intact, got {out_440:.4}"
        );
        assert!(
            rep["after"]["hum_level"].as_f64().unwrap()
                < rep["before"]["hum_level"].as_f64().unwrap() - 12.0,
            "sr={rate} hz={hz}: report hum_level must reflect >12 dB drop: {rep}"
        );
    }

    // Hum-free 48 kHz 440 Hz clip must not trigger false hum removal.
    let clean_src = build_hum_tape("clean_48k.disctape", 48_000, None);
    let clean_dst = dir.join("clean_48k_out.disctape");
    let _ = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": clean_src.to_str().unwrap(),
                "output": clean_dst.to_str().unwrap(),
                "hum": "auto",
                "hiss": 0.0,
                "clicks": false,
                "dc": false,
            })
            .to_string(),
        ],
    );
    let clean_out = read_disctape_mono(&clean_dst);
    assert!(
        goertzel_amplitude(&clean_out, 48_000.0, 440.0) > 0.19,
        "clean 440 Hz tone must remain untouched"
    );
}

#[test]
fn destructive_file_safety_guards_cli_and_rpc_across_all_containers_and_scratch_symlinks() {
    let scratch = Scratch::new("file-safety-matrix");
    let dir = scratch.path();
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).unwrap();

    let src_tape = tape_capture(dir, "safe_in.disctape", 64, 48, 2, 2, 1600, 48_000);
    let src_bytes = fs::read(&src_tape).unwrap();
    let (_server, addr, key) = start_mcp_server(dir);

    // 1. Path traversal (`..`) rejected across positional CLI, JSON CLI, and MCP RPC.
    for ext in ["mp4", "mov", "disctape", "raw"] {
        let escaped_cal = format!("{}/../escaped_cal.{ext}", sub.display());
        let escaped_res = format!("{}/../escaped_res.{ext}", sub.display());
        let (ok1, _, _) = run(
            dir,
            &["--vhs-calibrate", src_tape.to_str().unwrap(), &escaped_cal],
        );
        assert!(!ok1 && !dir.join(format!("escaped_cal.{ext}")).exists());
        let (ok2, _, _) = run(
            dir,
            &["--vhs-restore", src_tape.to_str().unwrap(), &escaped_res],
        );
        assert!(!ok2 && !dir.join(format!("escaped_res.{ext}")).exists());

        let r1 = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({"name": "vhs_calibration", "arguments": {"source": src_tape.to_str().unwrap(), "output": escaped_cal}}),
        );
        assert_eq!(r1["isError"], true, "{r1}");
        let r2 = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({"name": "vhs_restore", "arguments": {"source": src_tape.to_str().unwrap(), "output": escaped_res}}),
        );
        assert_eq!(r2["isError"], true, "{r2}");
    }
    let dotdot_src = format!("{}/../safe_in.disctape", sub.display());
    let (ok_intake_pos, _, _) = run(dir, &["--legacy-intake", &dotdot_src]);
    assert!(!ok_intake_pos, "positional legacy_intake must reject ..");
    let r_intake = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({"name": "legacy_intake", "arguments": {"source": dotdot_src}}),
    );
    assert_eq!(r_intake["isError"], true, "{r_intake}");

    // 2. Existing regular file overwrite refused across .mp4, .mov, .disctape, .raw.
    let sentinel = b"SENTINEL_DO_NOT_OVERWRITE";
    for ext in ["mp4", "mov", "disctape", "raw"] {
        let existing = dir.join(format!("existing.{ext}"));
        fs::write(&existing, sentinel).unwrap();

        let (ok_cal, _, _) = run(
            dir,
            &[
                "--vhs-calibrate",
                src_tape.to_str().unwrap(),
                existing.to_str().unwrap(),
            ],
        );
        assert!(!ok_cal);
        assert_eq!(fs::read(&existing).unwrap(), sentinel);

        let (ok_res, _, _) = run(
            dir,
            &[
                "--vhs-restore",
                src_tape.to_str().unwrap(),
                existing.to_str().unwrap(),
            ],
        );
        assert!(!ok_res);
        assert_eq!(fs::read(&existing).unwrap(), sentinel);

        let rpc_res = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({"name": "vhs_restore", "arguments": {"source": src_tape.to_str().unwrap(), "output": existing.to_str().unwrap()}}),
        );
        assert_eq!(rpc_res["isError"], true, "{rpc_res}");
        assert_eq!(fs::read(&existing).unwrap(), sentinel);
    }

    // 3. `source == output` clobber refused; source remains byte-exact.
    let (ok_self_cal, _, _) = run(
        dir,
        &[
            "--vhs-calibrate",
            src_tape.to_str().unwrap(),
            src_tape.to_str().unwrap(),
        ],
    );
    assert!(!ok_self_cal);
    let (ok_self_res, _, _) = run(
        dir,
        &[
            "--vhs-restore",
            src_tape.to_str().unwrap(),
            src_tape.to_str().unwrap(),
        ],
    );
    assert!(!ok_self_res);
    assert_eq!(fs::read(&src_tape).unwrap(), src_bytes);

    // 4. Symlink output, dangling symlink output, hardlink output, scratch symlink, and symlink source.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let victim = dir.join("victim.txt");
        fs::write(&victim, sentinel).unwrap();

        for ext in ["mp4", "mov", "disctape", "raw"] {
            let sym_out = dir.join(format!("sym_out.{ext}"));
            symlink(&victim, &sym_out).unwrap();
            let (ok_sym_cal, _, _) = run(
                dir,
                &[
                    "--vhs-calibrate",
                    src_tape.to_str().unwrap(),
                    sym_out.to_str().unwrap(),
                ],
            );
            assert!(!ok_sym_cal);
            assert_eq!(fs::read(&victim).unwrap(), sentinel);

            let rpc_sym_res = mcp_rpc(
                &addr,
                &key,
                "tools/call",
                json!({"name": "vhs_restore", "arguments": {"source": src_tape.to_str().unwrap(), "output": sym_out.to_str().unwrap()}}),
            );
            assert_eq!(rpc_sym_res["isError"], true);
            assert_eq!(fs::read(&victim).unwrap(), sentinel);

            let missing_target = dir.join(format!("missing_target.{ext}"));
            let dangling = dir.join(format!("dangling_out.{ext}"));
            symlink(&missing_target, &dangling).unwrap();
            let (ok_dang, _, _) = run(
                dir,
                &[
                    "--vhs-restore",
                    src_tape.to_str().unwrap(),
                    dangling.to_str().unwrap(),
                ],
            );
            assert!(!ok_dang && !missing_target.exists());
        }

        // Hardlink output (`nlink == 2`) refused without touching victim.
        let hardlink_out = dir.join("hardlink_out.mp4");
        fs::hard_link(&victim, &hardlink_out).unwrap();
        let (ok_hard, _, _) = run(
            dir,
            &[
                "--vhs-restore",
                src_tape.to_str().unwrap(),
                hardlink_out.to_str().unwrap(),
            ],
        );
        assert!(!ok_hard);
        assert_eq!(fs::read(&victim).unwrap(), sentinel);

        // Pre-planted `<output>.part.video` and `<output>.part.audio0` scratch symlinks
        // must NEVER clobber `victim.txt` when writing `<output>.mp4`!
        let clean_mp4_out = dir.join("scratch_guarded.mp4");
        symlink(&victim, dir.join("scratch_guarded.mp4.part.video")).unwrap();
        symlink(&victim, dir.join("scratch_guarded.mp4.part.audio0")).unwrap();
        let _ = cli(
            dir,
            &[
                "--vhs-restore",
                &json!({
                    "source": src_tape.to_str().unwrap(),
                    "output": clean_mp4_out.to_str().unwrap(),
                })
                .to_string(),
            ],
        );
        assert!(clean_mp4_out.exists());
        assert_eq!(
            fs::read(&victim).unwrap(),
            sentinel,
            "Predictable .part.video / .part.audio0 symlinks must never be touched!"
        );

        // Symlink source refused across vhs_calibration, vhs_restore, and legacy_intake.
        let sym_src = dir.join("sym_source.disctape");
        symlink(&src_tape, &sym_src).unwrap();
        let (ok_ss_cal, _, _) = run(
            dir,
            &[
                "--vhs-calibrate",
                sym_src.to_str().unwrap(),
                dir.join("never_ss1.mp4").to_str().unwrap(),
            ],
        );
        assert!(!ok_ss_cal && !dir.join("never_ss1.mp4").exists());
        let (ok_ss_res, _, _) = run(
            dir,
            &[
                "--vhs-restore",
                sym_src.to_str().unwrap(),
                dir.join("never_ss2.mp4").to_str().unwrap(),
            ],
        );
        assert!(!ok_ss_res && !dir.join("never_ss2.mp4").exists());
        let (ok_ss_int, _, _) = run(dir, &["--legacy-intake", sym_src.to_str().unwrap()]);
        assert!(!ok_ss_int);
        let rpc_ss_int = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({"name": "legacy_intake", "arguments": {"source": sym_src.to_str().unwrap()}}),
        );
        assert_eq!(rpc_ss_int["isError"], true);
    }
}

#[test]
fn legacy_intake_rejects_corrupt_avi_overflowing_disctape_and_magic_only_mkv_asf_in_cli_and_rpc() {
    let scratch = Scratch::new("legacy-intake-anti-spoof");
    let dir = scratch.path();
    let (_server, addr, key) = start_mcp_server(dir);

    // 1. Corrupt RIFF AVI carrying a header with no frame index (`demux` failure).
    let fake_avi = dir.join("fake_riff_avi.avi");
    {
        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&40_000u32.to_le_bytes());
        avih[16..20].copy_from_slice(&1u32.to_le_bytes());
        avih[32..36].copy_from_slice(&64u32.to_le_bytes());
        avih[36..40].copy_from_slice(&48u32.to_le_bytes());
        let hdrl = riff_list(b"hdrl", &riff_chunk(b"avih", &avih));
        let movi = riff_list(b"movi", &[]);
        let mut body = Vec::new();
        body.extend_from_slice(b"AVI ");
        body.extend_from_slice(&hdrl);
        body.extend_from_slice(&movi);
        let mut riff = b"RIFF".to_vec();
        riff.extend_from_slice(&(body.len() as u32).to_le_bytes());
        riff.extend_from_slice(&body);
        fs::write(&fake_avi, riff).unwrap();
    }

    // 2. Overflowing DISCTAPE1 sound_frames and video frame_count.
    let overflow_sound = dir.join("overflow_sound.disctape");
    {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"DISCTAPE1");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&64u32.to_le_bytes());
        hdr.extend_from_slice(&48u32.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes());
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&48_000u32.to_le_bytes());
        hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&overflow_sound, hdr).unwrap();
    }
    let overflow_frames = dir.join("overflow_frames.disctape");
    {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"DISCTAPE1");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&64u32.to_le_bytes());
        hdr.extend_from_slice(&48u32.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&overflow_frames, hdr).unwrap();
    }

    // 3. Magic-only garbage .mkv (`\x1a\x45\xdf\xa3` + 32 x `\xff`) and .asf (ASF GUID + 32 x `\xff`).
    let bad_mkv = dir.join("bad.mkv");
    {
        let mut b = vec![0x1A, 0x45, 0xDF, 0xA3];
        b.extend(std::iter::repeat_n(0xFFu8, 32));
        fs::write(&bad_mkv, b).unwrap();
    }
    let bad_asf = dir.join("bad.asf");
    {
        let mut b = vec![
            0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62,
            0xCE, 0x6C,
        ];
        b.extend(std::iter::repeat_n(0xFFu8, 32));
        fs::write(&bad_asf, b).unwrap();
    }

    for bad in [
        &fake_avi,
        &overflow_sound,
        &overflow_frames,
        &bad_mkv,
        &bad_asf,
    ] {
        let s = bad.to_str().unwrap();
        let (ok_pos, stdout_pos, _) = run(dir, &["--legacy-intake", s]);
        assert!(
            !ok_pos,
            "positional --legacy-intake must exit non-zero on {s}, stdout={stdout_pos}"
        );
        let (ok_json, stdout_json, _) =
            run(dir, &["--legacy-intake", &json!({"source": s}).to_string()]);
        assert!(
            !ok_json,
            "JSON --legacy-intake must exit non-zero on {s}, stdout={stdout_json}"
        );
        let rpc = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({"name": "legacy_intake", "arguments": {"source": s}}),
        );
        assert_eq!(
            rpc["isError"], true,
            "MCP tools/call legacy_intake must reject {s}: {rpc}"
        );
    }
}

#[test]
fn head_switch_bounds_calibration_border_levels_tbc_sine_jitter_and_live_r16_memory_policy() {
    let scratch = Scratch::new("p2-bounds-cal-tbc-r16");
    let dir = scratch.path();
    let src_tape = tape_capture(dir, "base.disctape", 64, 48, 2, 2, 1600, 48_000);
    let (_server, addr, key) = start_mcp_server(dir);

    // 1. Unbounded head_switch (9999999) and >= height/2 (24 on 64x48) rejected across CLI, RPC, and settings_set.
    let (ok_pos_hs, _, _) = run(
        dir,
        &[
            "--vhs-restore",
            src_tape.to_str().unwrap(),
            dir.join("never_hs1.disctape").to_str().unwrap(),
            "--head-switch",
            "9999999",
        ],
    );
    assert!(!ok_pos_hs && !dir.join("never_hs1.disctape").exists());

    let rpc_hs_huge = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_tape.to_str().unwrap(),
                "output": dir.join("never_hs2.disctape").to_str().unwrap(),
                "head_switch": 9999999
            }
        }),
    );
    assert_eq!(rpc_hs_huge["isError"], true, "{rpc_hs_huge}");

    let rpc_hs_half = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_tape.to_str().unwrap(),
                "output": dir.join("never_hs3.disctape").to_str().unwrap(),
                "head_switch": 24
            }
        }),
    );
    assert_eq!(rpc_hs_half["isError"], true, "{rpc_hs_half}");

    let (ok_set_hs, _, _) = run(
        dir,
        &["--settings-set", r#"vhs_restore={"head_switch":9999999}"#],
    );
    assert!(!ok_set_hs);

    // 2. Calibration active-picture levels & drift unpolluted by noisy bottom border + 72-sample chroma delay.
    let (w, h) = (400usize, 64usize);
    let (cw, ch) = (w / 2, h / 2);
    let mut y_plane = vec![36u8; w * h];
    for y in 0..(h - 6) {
        for x in 100..w {
            y_plane[y * w + x] = 205;
        }
    }
    // Bottom 6 lines hold noisy head-switch switching codes 16 / 240.
    for y in (h - 6)..h {
        for x in 0..w {
            y_plane[y * w + x] = if (x + y * 3) % 2 == 0 { 16 } else { 240 };
        }
    }
    // Symmetric left/right opposite chroma lobes around neutral 128, delayed by +72 samples.
    let mut cb_true = vec![128u8; cw * ch];
    for cy in 0..(ch - 3) {
        for cx in 0..cw {
            cb_true[cy * cw + cx] = if cx < 50 { 96 } else { 139 };
        }
    }
    // Shift chroma right by +72 samples (`delayed[cx] = true[cx - 72]`) + +6 DC drift.
    let mut cb_delayed = vec![128u8; cw * ch];
    let cr_delayed = vec![134u8; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let src_cx = cx.saturating_sub(72);
            cb_delayed[cy * cw + cx] = (cb_true[cy * cw + src_cx] as i32 + 6).clamp(0, 255) as u8;
        }
    }
    let cal_in = dir.join("border_delay72.raw");
    let mut raw_pic = Vec::with_capacity(w * h + 2 * cw * ch);
    raw_pic.extend_from_slice(&y_plane);
    raw_pic.extend_from_slice(&cb_delayed);
    raw_pic.extend_from_slice(&cr_delayed);
    fs::write(&cal_in, &raw_pic).unwrap();

    let cal_out = dir.join("border_delay72_out.raw");
    let cal_rep = cli(
        dir,
        &[
            "--vhs-calibration",
            &json!({
                "source": cal_in.to_str().unwrap(),
                "output": cal_out.to_str().unwrap(),
                "size": "400x64",
                "delay_limit": 80,
                "crop_border": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(cal_rep["output_height"], 58, "{cal_rep}");
    assert!(
        (cal_rep["chroma"]["delay_samples"].as_f64().unwrap() - 72.0).abs() < 1.5,
        "{cal_rep}"
    );
    assert!(
        cal_rep["verify"]["residual_black_code"].as_f64().unwrap() < 2.0,
        "border noise must not pollute active picture black calibration: {cal_rep}"
    );
    assert!(
        cal_rep["verify"]["residual_drift"].as_f64().unwrap() < 2.0,
        "delay-aligned active picture must have near-zero residual chroma drift: {cal_rep}"
    );

    // 3. TBC horizontal sine-jitter stabilization on 128x64 (`±3 px` 6-line sine period).
    let (jw, jh) = (128usize, 64usize);
    let mut j_y = vec![40u8; jw * jh];
    for y in 0..jh {
        let shift = (3.0 * (2.0 * std::f64::consts::PI * y as f64 / 6.0).sin()).round() as i32;
        let edge = (64 + shift) as usize;
        for x in edge..jw {
            j_y[y * jw + x] = 210;
        }
    }
    let edge_std = |plane: &[u8]| -> f64 {
        let cols: Vec<f64> = (2..jh - 2)
            .map(|y| (0..jw).find(|&x| plane[y * jw + x] >= 125).unwrap_or(64) as f64)
            .collect();
        let mean = cols.iter().sum::<f64>() / cols.len() as f64;
        (cols.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / cols.len() as f64).sqrt()
    };
    let before_std = edge_std(&j_y);
    let j_c = vec![128u8; (jw / 2) * (jh / 2)];
    let mut j_tape = Vec::new();
    j_tape.extend_from_slice(b"DISCTAPE1");
    j_tape.extend_from_slice(&1u32.to_le_bytes());
    j_tape.extend_from_slice(&(jw as u32).to_le_bytes());
    j_tape.extend_from_slice(&(jh as u32).to_le_bytes());
    j_tape.extend_from_slice(&1u32.to_le_bytes());
    j_tape.extend_from_slice(&1u64.to_le_bytes());
    j_tape.extend_from_slice(&0u32.to_le_bytes());
    j_tape.extend_from_slice(&0u32.to_le_bytes());
    j_tape.extend_from_slice(&0u64.to_le_bytes());
    j_tape.extend_from_slice(&j_y);
    j_tape.extend_from_slice(&j_c);
    j_tape.extend_from_slice(&j_c);
    let jitter_in = dir.join("sine_jitter.disctape");
    let jitter_out = dir.join("sine_jitter_out.disctape");
    fs::write(&jitter_in, &j_tape).unwrap();

    let _ = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": jitter_in.to_str().unwrap(),
                "output": jitter_out.to_str().unwrap(),
                "deinterlace": "none",
                "head_switch": "off",
                "tracking": 1.0,
                "jitter_limit": 8,
                "luma": 0.0,
                "chroma": 0.0,
                "temporal": 0.0,
            })
            .to_string(),
        ],
    );
    let restored_bytes = fs::read(&jitter_out).unwrap();
    let after_std = edge_std(&restored_bytes[49..49 + jw * jh]);
    assert!(
        after_std < before_std * 0.55,
        "TBC stabilization must substantially cut 6-line sine jitter std ({before_std:.2} -> {after_std:.2} px)"
    );

    // 4. R16 live MemoryPolicy (`performance` and `--yolo` CLI flags + tight ceiling enforcement in Standard vs YOLO).
    let perf_mp4 = dir.join("perf_mode.mp4");
    let (ok_perf, _, err_perf) = run(
        dir,
        &[
            "--memory-budget-mode",
            "performance",
            "--vhs-restore",
            &json!({"source": src_tape.to_str().unwrap(), "output": perf_mp4.to_str().unwrap()})
                .to_string(),
        ],
    );
    assert!(
        ok_perf && perf_mp4.exists(),
        "performance mode failed: {err_perf}"
    );

    let yolo_mp4 = dir.join("yolo_mode.mp4");
    let (ok_yolo, _, err_yolo) = run(
        dir,
        &[
            "--yolo",
            "--vhs-calibration",
            &json!({"source": src_tape.to_str().unwrap(), "output": yolo_mp4.to_str().unwrap()})
                .to_string(),
        ],
    );
    assert!(ok_yolo && yolo_mp4.exists(), "yolo mode failed: {err_yolo}");

    // Configure a tiny 1 KiB ceiling via MCP `memory_budget` in Standard mode -> tape read is refused;
    // then switch `memory_budget` to `yolo` -> software ceiling is lifted and restore succeeds!
    let cfg_tight = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "memory_budget",
            "arguments": {"action": "configure", "mode": "standard", "ceiling_bytes": 1024}
        }),
    );
    assert_eq!(cfg_tight["isError"], false, "{cfg_tight}");

    let tight_refused = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_tape.to_str().unwrap(),
                "output": dir.join("tight_blocked.mp4").to_str().unwrap()
            }
        }),
    );
    assert_eq!(
        tight_refused["isError"], true,
        "Standard mode with 1 KiB ceiling must refuse multi-KiB tape buffer: {tight_refused}"
    );
    assert!(!dir.join("tight_blocked.mp4").exists());

    let cfg_yolo = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "memory_budget",
            "arguments": {"action": "configure", "mode": "yolo"}
        }),
    );
    assert_eq!(cfg_yolo["isError"], false, "{cfg_yolo}");

    let yolo_unbounded_out = dir.join("yolo_unbounded.mp4");
    let yolo_passed = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": src_tape.to_str().unwrap(),
                "output": yolo_unbounded_out.to_str().unwrap()
            }
        }),
    );
    assert_eq!(
        yolo_passed["isError"], false,
        "YOLO mode must lift software budget ceiling and succeed: {yolo_passed}"
    );
    assert!(yolo_unbounded_out.exists());
}

// ---------------------------------------------------------------------------
// P1-1: the wired transport correction stabilizes a speed-drifted tape
// ---------------------------------------------------------------------------

/// A cubic interpolation of `signal` at the fractional position `position`,
/// by the Catmull-Rom kernel through the four surrounding samples. Positions
/// outside the signal clamp to its ends.
fn cubic_sample(signal: &[f64], position: f64) -> f64 {
    let n = signal.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return signal[0];
    }
    let position = position.clamp(0.0, (n - 1) as f64);
    let base = position.floor() as usize;
    let base = base.min(n - 2);
    let t = position - base as f64;
    let at = |index: usize| signal[index.min(n - 1)];
    let y1 = at(base);
    let y2 = at(base + 1);
    let y0 = if base == 0 {
        2.0 * y1 - y2
    } else {
        at(base - 1)
    };
    let y3 = if base + 2 >= n {
        2.0 * y2 - y1
    } else {
        at(base + 2)
    };
    y1 + 0.5
        * t
        * (y2 - y0 + t * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 + t * (3.0 * (y1 - y2) + y3 - y0)))
}

/// The largest windowed offset between two copies of the same tone, in
/// samples, found by cross-correlating short windows with parabolic peak
/// interpolation. A tape that wanders in speed shifts different windows by
/// different amounts; this measures the size of that wobble.
fn largest_offset(reference: &[f64], measured: &[f64]) -> f64 {
    let window = 1024;
    let hop = 512;
    let max_lag = 8;
    let n = reference.len().min(measured.len());
    let mut worst: f64 = 0.0;
    let mut scores = vec![0.0; 2 * max_lag + 1];
    let mut start = 0;
    while start + window <= n {
        let a = &reference[start..start + window];
        let b = &measured[start..start + window];
        let mut mean_a = 0.0;
        let mut mean_b = 0.0;
        for value in a {
            mean_a += *value;
        }
        for value in b {
            mean_b += *value;
        }
        mean_a /= window as f64;
        mean_b /= window as f64;
        for (position, lag) in (-(max_lag as i64)..=(max_lag as i64)).enumerate() {
            let (left, right) = if lag >= 0 {
                let l = lag as usize;
                (&a[l..], &b[..window - l])
            } else {
                let l = (-lag) as usize;
                (&a[..window - l], &b[l..])
            };
            let mut score = 0.0;
            for k in 0..left.len() {
                score += (left[k] - mean_a) * (right[k] - mean_b);
            }
            scores[position] = score;
        }
        let mut best = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (position, score) in scores.iter().enumerate() {
            if *score > best_score {
                best = position;
                best_score = *score;
            }
        }
        let mut offset = (best as i64 - max_lag as i64) as f64;
        if best > 0 && best + 1 < scores.len() {
            let (yl, ym, yr) = (scores[best - 1], scores[best], scores[best + 1]);
            let denominator = yl - 2.0 * ym + yr;
            if denominator.abs() >= 1e-12 {
                offset += (0.5 * (yl - yr) / denominator).clamp(-0.5, 0.5);
            }
        }
        worst = worst.max(offset.abs());
        start += hop;
    }
    worst
}

/// The amplitude of one frequency by Goertzel's recurrence, over one second
/// of the signal starting at the given sample.
fn amplitude_at(samples: &[f64], rate: f64, frequency: f64) -> f64 {
    let start = samples.len() / 4;
    let count = rate as usize;
    let omega = 2.0 * std::f64::consts::PI * frequency / rate;
    let coefficient = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for value in samples[start..start + count].iter() {
        let current = *value + coefficient * s1 - s2;
        s2 = s1;
        s1 = current;
    }
    let power = s1 * s1 + s2 * s2 - coefficient * s1 * s2;
    (power.max(0.0) / (count * count) as f64).sqrt() * 2.0
}

/// The interleaved f32 audio of one DISCTAPE1 file, as one vector per channel.
fn read_disctape_channels(path: &Path) -> (u32, Vec<Vec<f64>>) {
    let bytes = fs::read(path).expect("read disctape");
    assert!(bytes.len() >= 49 && bytes.starts_with(&CONTAINER_MAGIC));
    let width = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let height = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
    let frame_count = u64::from_le_bytes(bytes[25..33].try_into().unwrap()) as usize;
    let channels = u32::from_le_bytes(bytes[33..37].try_into().unwrap()) as usize;
    let sample_rate = u32::from_le_bytes(bytes[37..41].try_into().unwrap());
    let sound_frames = u64::from_le_bytes(bytes[41..49].try_into().unwrap()) as usize;
    let video_bytes = frame_count * (width * height * 3 / 2);
    let audio_start = 49 + video_bytes;
    let audio_bytes = sound_frames * channels * 4;
    assert_eq!(bytes.len(), audio_start + audio_bytes);
    let mut out = vec![Vec::with_capacity(sound_frames); channels.max(1)];
    for (index, chunk) in bytes[audio_start..].chunks_exact(4).enumerate() {
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
        out[index % channels.max(1)].push(sample);
    }
    (sample_rate, out)
}

/// A tape recorded at a wobbling speed must come back pitch-stabilized: the
/// wired transport correction resamples the wobble around the programme
/// tempo back to a steady rate, while the pitch centre of the tone survives.
#[test]
fn a_speed_drifted_tape_is_pitch_stabilized_by_the_wired_transport_correction() {
    let scratch = Scratch::new("speed-drift");
    let dir = scratch.path();
    let rate = 48_000f64;
    let count = (rate * 4.0) as usize;

    // A 440 Hz tone whose playback speed wobbles by a four-sample delay
    // swing at three Hz — the way a tape transport that wanders warps a
    // steady pitch. The warp is applied through the same cubic resampler the
    // correction runs, so the measurement below sees the real signal.
    let base: Vec<f64> = (0..count)
        .map(|m| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * m as f64 / rate).sin())
        .collect();
    let drift = |m: f64| 4.0 * (2.0 * std::f64::consts::PI * 3.0 * m / rate).sin();
    let warped: Vec<f64> = (0..count)
        .map(|m| cubic_sample(&base, m as f64 - drift(m as f64)))
        .collect();
    let before = largest_offset(&base, &warped);
    assert!(before > 2.0, "the tape must carry the wobble: {before}");

    // The tape: two striped frames plus the warped tone on both channels.
    let (tw, th) = (48usize, 24usize);
    let mut tape = Vec::new();
    tape.extend_from_slice(b"DISCTAPE1");
    tape.extend_from_slice(&1u32.to_le_bytes());
    tape.extend_from_slice(&(tw as u32).to_le_bytes());
    tape.extend_from_slice(&(th as u32).to_le_bytes());
    tape.extend_from_slice(&1u32.to_le_bytes());
    tape.extend_from_slice(&2u64.to_le_bytes());
    tape.extend_from_slice(&2u32.to_le_bytes());
    tape.extend_from_slice(&48_000u32.to_le_bytes());
    tape.extend_from_slice(&(count as u64).to_le_bytes());
    for _ in 0..2 {
        for _y in 0..th {
            for x in 0..tw {
                tape.push(if (x / 8) % 2 == 0 { 200 } else { 60 });
            }
        }
        tape.extend_from_slice(&vec![128u8; (tw / 2) * (th / 2)]);
        tape.extend_from_slice(&vec![128u8; (tw / 2) * (th / 2)]);
    }
    for m in 0..count {
        let sample = warped[m].clamp(-1.0, 1.0) as f32;
        tape.extend_from_slice(&sample.to_le_bytes());
        tape.extend_from_slice(&sample.to_le_bytes());
    }
    let tape_in = dir.join("speed_drift.disctape");
    fs::write(&tape_in, &tape).unwrap();
    let (_rate_in, channels_in) = read_disctape_channels(&tape_in);
    let input_before = largest_offset(&base, &channels_in[0]);
    assert!(
        input_before > 2.0,
        "the written tape must carry the wobble: {input_before}"
    );

    // Only the transport correction runs: every other sound repair is off.
    let tape_out = dir.join("speed_drift_out.disctape");
    let report = cli(
        dir,
        &[
            "--vhs-restore",
            &json!({
                "source": tape_in.to_str().unwrap(),
                "output": tape_out.to_str().unwrap(),
                "wow_flutter": 1.0,
                "clicks": false,
                "dc": false,
                "hiss": 0.0,
                "hum": "off",
            })
            .to_string(),
        ],
    );
    assert_eq!(report["format"], "disctape", "{report}");
    assert!(report["error"].is_null(), "{report}");

    let (rate_out, channels_out) = read_disctape_channels(&tape_out);
    assert_eq!(rate_out, 48_000, "the repair must not change the rate");
    assert_eq!(
        channels_out[0].len(),
        count,
        "the repair must not change the length"
    );
    let after = largest_offset(&base, &channels_out[0]);
    assert!(
        after < input_before * 0.5,
        "the speed wobble must be cut by at least half: {input_before} -> {after}"
    );
    let pitch = amplitude_at(&channels_out[0], rate_out as f64, 440.0);
    assert!(
        (pitch - 0.5).abs() < 0.05,
        "the pitch centre must survive the correction: {pitch}"
    );
}

// ---------------------------------------------------------------------------
// P1-2 + P2-1: the wired sub-pixel TBC stage beats the integer-shift baseline
// ---------------------------------------------------------------------------

/// The wired sub-pixel time-base stage must reduce the measured jitter below
/// the integer-shift baseline on the same tape, and its sub-modules must run
/// in the production path, not only in the harness.
#[test]
fn the_wired_tbc_stage_reduces_measured_jitter_below_the_integer_shift_baseline() {
    let scratch = Scratch::new("tbc-differential");
    let dir = scratch.path();
    let (jw, jh) = (128usize, 64usize);
    // A six-line period edge sweep of plus or minus three pixels around a
    // fractional mean. The edge rides at a sub-pixel position, encoded in a
    // coverage boundary pixel, so the linear-resample integer baseline is
    // left with a residual it cannot straighten away and the engine's cubic
    // sub-pixel stage removes. An integer-edge tape would let both paths tie
    // at zero and prove nothing.
    let mut j_y = vec![40u8; jw * jh];
    for y in 0..jh {
        let edge = 64.2 + 3.0 * (2.0 * std::f64::consts::PI * y as f64 / 6.0).sin();
        for x in 0..jw {
            let coverage = ((x + 1) as f64 - edge).clamp(0.0, 1.0);
            j_y[y * jw + x] = (40.0 + 170.0 * coverage).round() as u8;
        }
    }
    let edge_std = |plane: &[u8]| -> f64 {
        let cols: Vec<f64> = (2..jh - 2)
            .map(|y| (0..jw).find(|&x| plane[y * jw + x] >= 125).unwrap_or(64) as f64)
            .collect();
        let mean = cols.iter().sum::<f64>() / cols.len() as f64;
        (cols.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / cols.len() as f64).sqrt()
    };
    let before_std = edge_std(&j_y);
    assert!(
        before_std > 1.5,
        "the tape must carry the jitter: {before_std}"
    );

    let mut j_tape = Vec::new();
    j_tape.extend_from_slice(b"DISCTAPE1");
    j_tape.extend_from_slice(&1u32.to_le_bytes());
    j_tape.extend_from_slice(&(jw as u32).to_le_bytes());
    j_tape.extend_from_slice(&(jh as u32).to_le_bytes());
    j_tape.extend_from_slice(&1u32.to_le_bytes());
    j_tape.extend_from_slice(&1u64.to_le_bytes());
    j_tape.extend_from_slice(&0u32.to_le_bytes());
    j_tape.extend_from_slice(&0u32.to_le_bytes());
    j_tape.extend_from_slice(&0u64.to_le_bytes());
    j_tape.extend_from_slice(&j_y);
    j_tape.extend_from_slice(&vec![128u8; (jw / 2) * (jh / 2)]);
    j_tape.extend_from_slice(&vec![128u8; (jw / 2) * (jh / 2)]);
    let tape_in = dir.join("sine_jitter_tbc.disctape");
    fs::write(&tape_in, &j_tape).unwrap();

    let payload = |output: &Path, tbc: bool| {
        json!({
            "source": tape_in.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "deinterlace": "none",
            "head_switch": "off",
            "tracking": 1.0,
            "jitter_limit": 8,
            "luma": 0.0,
            "chroma": 0.0,
            "temporal": 0.0,
            "tbc": tbc,
        })
        .to_string()
    };

    // The integer-shift baseline: the wired integer stage alone.
    let base_out = dir.join("sine_jitter_tbc_base.disctape");
    let base_report = cli(dir, &["--vhs-restore", &payload(&base_out, false)]);
    assert!(base_report["error"].is_null(), "{base_report}");
    assert_eq!(base_report["tbc"], json!(false), "{base_report}");
    assert!(
        base_report["tbc_report"].is_null(),
        "the baseline carries no engine report: {base_report}"
    );
    let base_bytes = fs::read(&base_out).unwrap();
    let base_std = edge_std(&base_bytes[49..49 + jw * jh]);
    assert!(
        base_std < before_std * 0.55,
        "the integer stage must cut the jitter itself: {before_std:.2} -> {base_std:.2}"
    );

    // The wired sub-pixel stage: the engine runs first, then the integer stage.
    let engine_out = dir.join("sine_jitter_tbc_engine.disctape");
    let engine_report = cli(dir, &["--vhs-restore", &payload(&engine_out, true)]);
    assert!(engine_report["error"].is_null(), "{engine_report}");
    assert_eq!(engine_report["tbc"], json!(true), "{engine_report}");
    let engine = &engine_report["tbc_report"];
    assert!(
        !engine.is_null(),
        "the engine report must be carried by the operation: {engine_report}"
    );
    let strips = engine["after"]["refinement_strips"].as_u64().unwrap_or(0);
    assert!(
        strips > 0,
        "the sub-line stage must run in the production path: {engine}"
    );
    let engine_before = engine["before"]["jitter"].as_f64().expect("engine jitter");
    let engine_after = engine["after"]["jitter"].as_f64().expect("engine jitter");
    assert!(
        engine_before > 0.5,
        "the engine must measure the tape's jitter: {engine}"
    );
    assert!(
        engine_after < engine_before,
        "the engine must cut its own residual: {engine}"
    );
    let engine_bytes = fs::read(&engine_out).unwrap();
    let engine_std = edge_std(&engine_bytes[49..49 + jw * jh]);
    assert!(
        engine_std < base_std,
        "the wired stage must reduce measured jitter below the integer-shift baseline: {base_std:.2} -> {engine_std:.2}"
    );
}

#[test]
fn artifact_free_execution_and_scoped_failure_isolation() {
    let dir_guard = Scratch::new("artifact_free_closure");
    let dir_abs = std::path::absolute(dir_guard.path()).unwrap();
    let dir = dir_abs.as_path();
    let cwd = dir.join("clean_cwd");
    fs::create_dir_all(&cwd).unwrap();

    // Plant a deliberately stale non-safety declaration bookkeeping file in the
    // working directory to confirm production CLI/MCP operations are never
    // gated on declaration content digests or external closure artifacts.
    let stale_widgets = cwd.join("design").join("widgets");
    fs::create_dir_all(&stale_widgets).unwrap();
    fs::write(
        stale_widgets.join("widget.disc-library.capture-studio.dzv3"),
        r#"{"content_digest":"sha256:0000000000000000000000000000000000000000000000000000000000000000"}"#,
    )
    .unwrap();
    fs::write(
        stale_widgets.join("widget.disc-library.vhs-restore.dzv3"),
        r#"{"id":"widget.disc-library.vhs-restore"}"#,
    )
    .unwrap();

    let (w, h) = (64usize, 64usize);
    let mut luma = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            luma[y * w + x] = if x < 20 {
                32
            } else if x >= 44 {
                216
            } else {
                128
            };
        }
    }
    let mut tape = Vec::new();
    tape.extend_from_slice(b"DISCTAPE1");
    tape.extend_from_slice(&1u32.to_le_bytes());
    tape.extend_from_slice(&(w as u32).to_le_bytes());
    tape.extend_from_slice(&(h as u32).to_le_bytes());
    tape.extend_from_slice(&1u32.to_le_bytes());
    tape.extend_from_slice(&1u64.to_le_bytes());
    tape.extend_from_slice(&0u32.to_le_bytes());
    tape.extend_from_slice(&0u32.to_le_bytes());
    tape.extend_from_slice(&0u64.to_le_bytes());
    tape.extend_from_slice(&luma);
    tape.extend_from_slice(&vec![128u8; (w / 2) * (h / 2)]);
    tape.extend_from_slice(&vec![128u8; (w / 2) * (h / 2)]);

    let src = cwd.join("sample.disctape");
    fs::write(&src, &tape).unwrap();
    let cal_out = cwd.join("sample_cal.disctape");
    let res_out = cwd.join("sample_res.disctape");

    // 0. Directly prove runtime declaration loaders do not gate on absent or
    // corrupted `content_digest` bookkeeping hashes by stripping and mutating
    // the actual embedded declaration documents before runtime loading.
    {
        let mutate_digest = |src: &str, stale: bool| -> String {
            let mut doc: serde_json::Value = serde_json::from_str(src).unwrap();
            let map = doc.as_object_mut().unwrap();
            if stale {
                map.insert(
                    "content_digest".to_owned(),
                    json!(
                        "sha256:0000000000000000000000000000000000000000000000000000000000000000"
                    ),
                );
            } else {
                map.remove("content_digest");
            }
            serde_json::to_string(&doc).unwrap()
        };

        for stale in [false, true] {
            let cs_src = mutate_digest(
                disc_library::capture_studio_widgets::CAPTURE_STUDIO_SOURCE,
                stale,
            );
            disc_library::capture_studio_widgets::validate_declaration_runtime(
                &cs_src,
                disc_library::capture_studio_widgets::CAPTURE_STUDIO_WIDGET,
                &disc_library::capture_studio_widgets::CAPTURE_STUDIO_COMMANDS,
            )
            .expect("capture studio runtime loader must not gate on declaration digest");

            let picker_src = mutate_digest(disc_library::monitor_picker::DECLARATION, stale);
            disc_library::monitor_picker::validate_source_runtime(&picker_src)
                .expect("monitor picker runtime loader must not gate on declaration digest");

            let hdr_src =
                mutate_digest(disc_library::hdr_replay_widgets::HDR_TONEMAP_SOURCE, stale);
            disc_library::hdr_replay_widgets::parse_declaration_runtime(
                &hdr_src,
                disc_library::hdr_replay_widgets::HDR_TONEMAP_WIDGET_ID,
            )
            .expect("hdr tonemap runtime loader must not gate on declaration digest");

            let mixer_src = mutate_digest(
                disc_library::studio_mixer_widgets::AUDIO_MIXER_SOURCE,
                stale,
            );
            disc_library::studio_mixer_widgets::parse_declaration_runtime(
                &mixer_src,
                disc_library::studio_mixer_widgets::AUDIO_MIXER_WIDGET_ID,
            )
            .expect("studio mixer runtime loader must not gate on declaration digest");

            let mut scale_doc = disc_library::scaling_widgets::load_widget(
                disc_library::scaling_widgets::DISPLAY_SCALE_WIDGET_PATH,
            )
            .unwrap();
            if stale {
                scale_doc["content_digest"] = json!(
                    "sha256:0000000000000000000000000000000000000000000000000000000000000000"
                );
            } else {
                scale_doc.as_object_mut().unwrap().remove("content_digest");
            }
            disc_library::scaling_widgets::validate_widget_runtime(
                &scale_doc,
                disc_library::scaling_widgets::DISPLAY_SCALE_WIDGET_ID,
                &disc_library::scaling_widgets::DISPLAY_SCALE_ACTIONS,
                disc_library::scaling_widgets::DISPLAY_SCALE_DATA_CONTRACT,
            )
            .expect("display scale runtime validator must not gate on declaration digest");
        }
    }

    // 1. Ordinary positional & JSON CLI executions succeed from the isolated
    // working directory with stale/missing bookkeeping digests present.
    let cal_pos = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .current_dir(&cwd)
        .env("DISC_LIBRARY_DATA", dir)
        .args([
            "--vhs-calibrate",
            src.to_str().unwrap(),
            cal_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cal_pos.status.success(),
        "positional --vhs-calibrate must not be gated: {}",
        String::from_utf8_lossy(&cal_pos.stderr)
    );
    assert!(cal_out.is_file());

    let res_json = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .current_dir(&cwd)
        .env("DISC_LIBRARY_DATA", dir)
        .args([
            "--vhs-restore",
            &json!({
                "source": src.to_str().unwrap(),
                "output": res_out.to_str().unwrap(),
                "tbc": true,
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        res_json.status.success(),
        "JSON --vhs-restore must not be gated: {}",
        String::from_utf8_lossy(&res_json.stderr)
    );
    assert!(res_out.is_file());

    // 2. Scoped failure over live MCP server fails locally without degrading
    // backend readiness or blocking subsequent unrelated operations.
    let data = dir.join("mcp_data");
    fs::create_dir_all(&data).unwrap();
    let (_server, addr, key) = {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            Command::new(env!("CARGO_BIN_EXE_disc-library"))
                .current_dir(&cwd)
                .env("DISC_LIBRARY_DATA", &data)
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
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        (server, addr, key)
    };
    let missing = cwd.join("does_not_exist.disctape");
    let bad_out = cwd.join("never_written.disctape");
    let failed = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_restore",
            "arguments": {
                "source": missing.to_str().unwrap(),
                "output": bad_out.to_str().unwrap(),
            }
        }),
    );
    let is_error = failed["isError"].as_bool().unwrap_or(false)
        || failed["result"]["isError"].as_bool().unwrap_or(false)
        || !failed["error"].is_null();
    assert!(is_error, "missing source must fail locally: {failed}");
    assert!(!bad_out.exists());

    // Unrelated connected operations (memory_budget, capture_studio_widgets,
    // codec_widgets, layout_scaling) immediately succeed on the same live server.
    let healthy = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "memory_budget",
            "arguments": { "action": "status" }
        }),
    );
    assert!(
        healthy["error"].is_null() && healthy["isError"] != json!(true),
        "scoped failure must not degrade server readiness: {healthy}"
    );
    for (tool_name, args) in [
        ("capture_studio_widgets", json!({})),
        ("codec_widgets", json!({})),
        ("layout_scaling", json!({ "action": "profile" })),
    ] {
        let resp = mcp_rpc(
            &addr,
            &key,
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": args
            }),
        );
        assert!(
            resp["error"].is_null() && resp["isError"] != json!(true),
            "connected tool {tool_name} must succeed without closure-gate refusal: {resp}"
        );
    }
    let good_out = cwd.join("mcp_ok_cal.disctape");
    let cal_ok = mcp_rpc(
        &addr,
        &key,
        "tools/call",
        json!({
            "name": "vhs_calibration",
            "arguments": {
                "source": src.to_str().unwrap(),
                "output": good_out.to_str().unwrap(),
            }
        }),
    );
    assert!(
        cal_ok["error"].is_null() && cal_ok["isError"] != json!(true),
        "vhs_calibration must succeed after scoped vhs_restore refusal: {cal_ok}"
    );
    assert!(good_out.is_file());
}
