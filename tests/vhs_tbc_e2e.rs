//! End-to-end wiring of the VHS time-base correction engine: the shipped
//! binary restores a degraded capture from the command line, the served
//! JSON-RPC surface lists and runs the operation, a real video file is read
//! back through the native media pipeline and never spoofs the container it
//! is written under, the time-base knobs resolve through the runtime
//! configuration chain, and the Dazzle widget declaration carries the
//! contract the product surface dispatches.
//!
//! Every check runs the real binary or the production modules compiled
//! through path declarations - no mocks and no re-implementation. The
//! degraded capture carries the damage the engine exists for: a per-line
//! time-base error, head-switching bands at both edges, a dropout run, a
//! lost whole row and a chroma delay.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value as V};

// The widget declaration parser, compiled into this harness through its path
// declaration, so the contract check runs the production parser over the
// shipped declaration.
#[path = "../src/design_widgets.rs"]
#[allow(dead_code)]
mod design_widgets;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A private scratch directory under the project's own target tree, named by
/// its label, the process id and a counter, so parallel tests never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!(
            "vhs-tbc-e2e-{}-{seq}-{label}",
            std::process::id()
        ));
    std::fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

// ------------------------------------------------------- capture helpers

/// Deterministic values in 0..1, so every case is reproducible.
fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// The mean absolute error between two pictures, in code values.
fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as i64 - *y as i64).unsigned_abs())
        .sum::<u64>() as f64
        / a.len() as f64
}

/// A picture with horizontal structure on every line and no vertical
/// structure: the texture the time-base tracker matches against on every
/// line, and the band floor the head-switch detector reads.
fn engine_texture(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for _ in 0..height {
        for x in 0..width {
            let u = x as f64 / width as f64;
            let value = 70.0
                + 80.0 * u
                + 35.0 * (12.0 * std::f64::consts::TAU * u).sin()
                + 20.0 * (5.0 * std::f64::consts::TAU * u + 1.0).sin();
            out.push(value.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// A heavy noise band of `lines` rows at one edge of a plane: the head
/// switching noise the detector must find and the inpaint must rebuild.
fn damage_band(plane: &mut [u8], w: usize, h: usize, from_top: bool, lines: usize, seed: u64) {
    let range: Vec<usize> = if from_top {
        (0..lines).collect()
    } else {
        (h - lines..h).collect()
    };
    for &y in &range {
        for x in 0..w {
            let i = y * w + x;
            let n = (noise(seed + i as u64) - 0.5) * 90.0;
            plane[i] = (plane[i] as f64 + n).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// The 2-by-2 box average of a plane onto half-rate geometry, in full
/// precision: the chroma a capture records carries the reduced luma.
fn reduce_luma(plane: &[u8], w: usize, cw: usize, ch: usize) -> Vec<f64> {
    let mut reduced = vec![0f64; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let sum = plane[(2 * y) * w + 2 * x] as f64
                + plane[(2 * y) * w + 2 * x + 1] as f64
                + plane[(2 * y + 1) * w + 2 * x] as f64
                + plane[(2 * y + 1) * w + 2 * x + 1] as f64;
            reduced[y * cw + x] = sum / 4.0;
        }
    }
    reduced
}

/// A chroma plane carrying the reduced luma displaced `shift` samples to the
/// right, interpolated so a fractional shift is exact.
fn displaced_chroma(reduced: &[f64], cw: usize, ch: usize, shift: f64) -> Vec<u8> {
    let mut chroma = vec![0u8; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let pos = x as f64 - shift;
            let lo = pos.floor() as i64;
            let t = pos - lo as f64;
            let a = reduced[y * cw + lo.clamp(0, cw as i64 - 1) as usize];
            let b = reduced[y * cw + (lo + 1).clamp(0, cw as i64 - 1) as usize];
            chroma[y * cw + x] = (a + (b - a) * t).round().clamp(0.0, 255.0) as u8;
        }
    }
    chroma
}

/// A degraded capture: a textured picture with a per-line time-base error,
/// head-switching bands at both edges, a dropout run, a lost whole row and a
/// chroma delay - the damage the whole engine exists for. Returns the three
/// planes of the capture and the clean source it was built from, so every
/// check measures against the truth.
fn degraded_planes(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w, h) = (width, height);
    let base = engine_texture(w, h);
    // Four runs of a constant sideways offset, the way a tape wanders: the
    // wander is symmetric around the picture mean, which is the tape
    // reference the engine recentres on.
    let mut luma = base.clone();
    for (y, row) in luma.chunks_mut(w).enumerate() {
        let shift: i64 = match y / (h / 4) {
            0 => 0,
            1 => 3,
            2 => -2,
            _ => -1,
        };
        let source = base[y * w..(y + 1) * w].to_vec();
        for x in 0..w {
            row[x] = if shift >= 0 {
                source[x.saturating_sub(shift as usize)]
            } else {
                source[(x + (-shift) as usize).min(w - 1)]
            };
        }
    }
    // Reduce the jittered luma to the chroma geometry before the bands and
    // the dropouts damage it, so the chroma carries the same time base as
    // the luma and the only offset between them is the chroma delay.
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    let reduced = reduce_luma(&luma, w, cw, ch);
    // Head-switching bands at both edges.
    damage_band(&mut luma, w, h, true, 5, 11);
    damage_band(&mut luma, w, h, false, 5, 977);
    // A dropout run and a lost whole row.
    for x in 10..13 {
        luma[(h / 3) * w + x] = 255;
    }
    let lost = h / 2 + 8;
    for x in 0..w {
        luma[lost * w + x] = (noise(lost as u64 * 131 + x as u64) * 255.0) as u8;
    }
    // A chroma delay of two samples on both chroma planes.
    let cb = displaced_chroma(&reduced, cw, ch, 2.0);
    (luma, cb.clone(), cb, base)
}

/// Write one raw 4:2:0 planar picture, the layout --size reads.
fn write_raw(path: &Path, luma: &[u8], cb: &[u8], cr: &[u8]) {
    let mut out = Vec::with_capacity(luma.len() + cb.len() + cr.len());
    out.extend_from_slice(luma);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    std::fs::write(path, out).expect("the capture is written");
}

/// Write one picture in the tape container layout the product reads.
fn write_container_file(path: &Path, w: usize, h: usize, luma: &[u8], cb: &[u8], cr: &[u8]) {
    let mut out = Vec::with_capacity(49 + luma.len() + cb.len() + cr.len());
    out.extend_from_slice(b"DISCTAPE1");
    out.extend_from_slice(&1u32.to_le_bytes()); // container version
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // field order: progressive
    out.extend_from_slice(&1u64.to_le_bytes()); // one picture
    out.extend_from_slice(&0u32.to_le_bytes()); // no sound channels
    out.extend_from_slice(&0u32.to_le_bytes()); // no sample rate
    out.extend_from_slice(&0u64.to_le_bytes()); // no sound frames
    out.extend_from_slice(luma);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    std::fs::write(path, out).expect("the container is written");
}

/// The container a written file holds, named by the bytes it carries rather
/// than by the name it was given: R5 is about the bytes, never the label.
fn container_of(path: &Path) -> &'static str {
    let bytes = std::fs::read(path).expect("the written file exists");
    if bytes.starts_with(b"DISCTAPE1") {
        "tape capture"
    } else if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        if &bytes[8..12] == b"qt  " {
            "MOV"
        } else {
            "MP4"
        }
    } else if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        "EBML"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
        "AVI"
    } else if bytes.starts_with(&[0x00, 0x00, 0x01, 0xBA]) {
        "MPEG-PS"
    } else if bytes.len() >= 188 && bytes[0] == 0x47 {
        "MPEG-TS"
    } else if bytes.len() >= 192 && bytes[4] == 0x47 {
        "M2TS"
    } else {
        "unknown"
    }
}

/// Run external `ffmpeg` to synthesize fixtures or verify strict decoding.
fn ffmpeg(args: &[&str]) -> std::process::Output {
    Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-nostdin")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("external ffmpeg executes")
}

/// Verify an output media file decodes completely with zero errors via external `ffmpeg -v error`.
fn assert_ffmpeg_decodes_cleanly(path: &Path) {
    let out = ffmpeg(&[
        "-v",
        "error",
        "-i",
        path.to_str().unwrap(),
        "-f",
        "null",
        "-",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.trim().is_empty(),
        "external ffmpeg reported decode errors on {}: status={:?} stderr={stderr}",
        path.display(),
        out.status.code()
    );
}

/// Probe a media file with external `ffprobe` returning parsed JSON streams and format.
fn ffprobe_json(path: &Path) -> V {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("external ffprobe executes");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("ffprobe output is valid JSON")
}

/// Compute independent audio RMS energy of stream `0:a:{track_idx}` via external `ffmpeg`.
fn audio_track_rms(path: &Path, track_idx: usize) -> f64 {
    let map = format!("0:a:{track_idx}");
    let out = ffmpeg(&[
        "-v",
        "error",
        "-i",
        path.to_str().unwrap(),
        "-map",
        &map,
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]);
    assert!(
        out.status.success(),
        "ffmpeg audio decode failed on {} ({map}): {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let samples = out.stdout.len() / 2;
    assert!(samples > 0, "decoded audio stream {map} in {} is empty", path.display());
    let sum_sq: f64 = out
        .stdout
        .chunks_exact(2)
        .map(|c| {
            let s = i16::from_le_bytes([c[0], c[1]]) as f64;
            s * s
        })
        .sum();
    (sum_sq / samples as f64).sqrt()
}

/// Decode a media file to raw YUV420p bytes via external `ffmpeg` and compute per-plane PSNR.
fn external_yuv420p_psnr(reference: &Path, candidate: &Path, width: usize, height: usize) -> (f64, f64, f64) {
    let decode = |p: &Path| -> Vec<u8> {
        let out = ffmpeg(&[
            "-v",
            "error",
            "-i",
            p.to_str().unwrap(),
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
        assert!(
            out.status.success(),
            "ffmpeg rawvideo decode failed on {}: {}",
            p.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    let a = decode(reference);
    let b = decode(candidate);
    let y_len = width * height;
    let c_len = (width / 2) * (height / 2);
    let frame_len = y_len + 2 * c_len;
    assert!(a.len() >= frame_len && b.len() >= frame_len, "raw YUV buffers too small");
    let frames = (a.len() / frame_len).min(b.len() / frame_len);
    assert!(frames >= 1);
    let mut mse_y = 0.0f64;
    let mut mse_u = 0.0f64;
    let mut mse_v = 0.0f64;
    for f in 0..frames {
        let off = f * frame_len;
        for i in 0..y_len {
            let d = a[off + i] as f64 - b[off + i] as f64;
            mse_y += d * d;
        }
        for i in 0..c_len {
            let du = a[off + y_len + i] as f64 - b[off + y_len + i] as f64;
            let dv = a[off + y_len + c_len + i] as f64 - b[off + y_len + c_len + i] as f64;
            mse_u += du * du;
            mse_v += dv * dv;
        }
    }
    let to_psnr = |sum_sq: f64, count: usize| -> f64 {
        let mse = sum_sq / count as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    };
    (
        to_psnr(mse_y, frames * y_len),
        to_psnr(mse_u, frames * c_len),
        to_psnr(mse_v, frames * c_len),
    )
}

/// Read the luma plane back out of a written container.
fn read_container_luma(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("the output container exists");
    assert_eq!(&bytes[..9], b"DISCTAPE1", "the output is a tape capture");
    let w = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
    // The header runs to the first picture: magic, version, width, height,
    // field order, picture count, channels, sample rate and sound frames.
    let header = 9 + 4 * 4 + 8 + 4 + 4 + 8;
    bytes[header..header + w * h].to_vec()
}

/// The sixteen positional base rows a settings file carries, with the MCP
/// switch at its tenth row turned on or off.
fn base_rows(mcp: bool) -> String {
    let mut rows: Vec<&str> = vec![
        "", "1080", "false", "false", "true", "false", "", "", "false", "false", "false",
        "false", "cpu", "false", "normal", "off",
    ];
    rows[9] = if mcp { "true" } else { "false" };
    rows.join("\n")
}

// ------------------------------------------------------- the command line

/// Run the shipped binary over a capture and answer with its whole output.
fn run_restore(
    data: Option<&Path>,
    extra_env: &[(&str, &str)],
    args: &[&str],
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.arg("--vhs-restore");
    for a in args {
        cmd.arg(a);
    }
    if let Some(d) = data {
        cmd.env("DISC_LIBRARY_DATA", d);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.output().expect("the command line runs")
}

/// Read a report file the binary wrote.
fn read_report(path: &Path) -> V {
    let text = std::fs::read_to_string(path).expect("the report file is written");
    serde_json::from_str(&text).expect("the report is JSON")
}

// ------------------------------------------------------------------ serve

/// A running server on a free port, with its bearer key and scratch.
struct Harness {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
}

impl Harness {
    /// Start the server over a prepared data directory.
    fn start(data: &Path) -> Self {
        let port = {
            let l = TcpListener::bind("127.0.0.1:0").expect("a port can be had");
            l.local_addr().expect("the port is read").port()
        };
        let child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server spawns");
        let mut child = child;
        // The server prints its address on startup; read it so the test
        // waits for the listener rather than racing it.
        let stdout = child.stdout.take().expect("the server has a stdout");
        let address = BufReader::new(stdout)
            .lines()
            .map(|l| l.expect("the address line reads"))
            .find(|l| l.contains("127.0.0.1:"))
            .unwrap_or_else(|| format!("http://127.0.0.1:{port}"));
        let bound: u16 = address["http://127.0.0.1:".len()..]
            .split('/')
            .next()
            .expect("the address carries a port")
            .parse()
            .expect("the port is a number");
        // The bearer key the server writes into its data directory.
        let key_path = data.join("harness-v2.key");
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(k) = std::fs::read_to_string(&key_path) {
                let k = k.trim().to_owned();
                if k.len() == 64 && k.bytes().all(|b| b.is_ascii_hexdigit()) {
                    key = k;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!key.is_empty(), "the server writes its bearer key");
        Self {
            port: bound,
            key,
            data: data.to_path_buf(),
            child,
        }
    }

    /// One request to the server, answered with its complete response body.
    /// A reply without a body, such as the 202 to a notification, answers
    /// Null.
    fn post(&self, body: &V) -> V {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server listens");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(request.as_bytes())
            .expect("the request is sent");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the answer arrives");
        let split = response
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head = String::from_utf8_lossy(&response[..split]).to_string();
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let raw = &response[split + 4..];
        if raw.is_empty() {
            assert_eq!(status, 202, "the server accepts the notification: {head}");
            return V::Null;
        }
        assert_eq!(status, 200, "the server answers with 200: {head}");
        serde_json::from_slice(raw).unwrap_or_else(|e| {
            panic!("the response parses: {e}: {}", String::from_utf8_lossy(raw))
        })
    }

    fn initialize(&self) {
        let answer = self.post(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "vhs-tbc-e2e", "version": "1"}}
        }));
        let result = answer["result"].clone();
        assert!(
            result["serverInfo"]["name"].as_str().is_some(),
            "the server answers the handshake: {result}"
        );
        self.post(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    /// Call a tool and answer with its structured content.
    fn ok(&self, name: &str, arguments: V) -> V {
        let answer = self.post(&json!({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }));
        let result = &answer["result"];
        assert_ne!(
            result["isError"], json!(true),
            "the call of {name} succeeds: {result}"
        );
        match result.get("structuredContent") {
            Some(content) => content.clone(),
            None => panic!("the answer carries structured content: {result}"),
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.data);
    }
}

// ------------------------------------------------------------------ tests

/// The command line restores a degraded capture end to end: the report the
/// binary writes carries the engine's own outcome over the capture it ran
/// on, the restored capture comes back toward the clean source, and the
/// same capture with every time-base stage switched off comes back with an
/// engine report that holds nothing but the untouched condition.
#[test]
fn the_command_line_restores_a_degraded_capture_end_to_end() {
    let dir = scratch("cli");
    let (luma, cb, cr, base) = degraded_planes(96, 64);
    let input = dir.join("tape.raw");
    write_raw(&input, &luma, &cb, &cr);

    // The pipeline's own stabilizer is left at zero and the head switch off,
    // so the time-base error and the bands stay for the engine to carry.
    let output = dir.join("restored.rcv");
    let report_path = dir.join("report.json");
    let result = run_restore(None, &[], &[
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--size",
        "96x64",
        "--field-order",
        "progressive",
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout).to_string();
    assert!(
        stdout.contains("time-base jitter"),
        "the summary carries the time-base condition: {stdout}"
    );
    assert!(output.is_file(), "the restored capture is written");

    let report = read_report(&report_path);
    assert_eq!(report["frames"], json!(1));
    assert_eq!(
        report["tbc"]["frames"],
        json!(1),
        "the pipeline report carries the engine's own outcome"
    );
    let before_jitter = report["tbc"]["before"]["jitter"]
        .as_f64()
        .expect("the time-base error is measured");
    let after_jitter = report["tbc"]["after"]["jitter"]
        .as_f64()
        .expect("the time-base error is measured");
    assert!(
        before_jitter > 0.5,
        "the engine measures the time-base error: {before_jitter}"
    );
    assert!(
        after_jitter < before_jitter,
        "the engine reduces the time-base error: {before_jitter} -> {after_jitter}"
    );
    let before_chroma = report["tbc"]["before"]["chroma_delay"]
        .as_f64()
        .expect("the chroma delay is measured");
    let after_chroma = report["tbc"]["after"]["chroma_delay"]
        .as_f64()
        .expect("the chroma delay is measured");
    assert!(
        before_chroma > 1.0,
        "the engine measures the chroma delay: {before_chroma}"
    );
    assert!(
        after_chroma < before_chroma,
        "the engine reduces the chroma delay: {before_chroma} -> {after_chroma}"
    );
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the engine finds the head-switch band the capture carries"
    );
    assert!(
        report["tbc"]["after"]["head_switch_lines"].as_u64().expect("the band size") >= 10,
        "the engine rebuilds the bands it found"
    );
    // The report carries the stage measurements: the refinement ran and
    // measured the picture it corrected, and the served document carries
    // every measurement the engine makes.
    assert!(
        report["tbc"]["after"]["refine_strips"].as_u64().expect("the strips") >= 1,
        "the refinement stage ran on the capture"
    );
    for key in [
        "crosstalk_removed",
        "combed_pixels",
        "comb_backed_off",
        "dot_crawl_before",
        "dot_crawl_after",
        "refine_confidence",
        "refine_jitter_before",
        "refine_jitter_after",
        "refine_jitter_peak_before",
        "refine_jitter_peak_after",
        "refine_chroma_misalignment_before",
        "refine_chroma_misalignment_after",
    ] {
        assert!(
            report["tbc"]["after"][key].is_number(),
            "the report carries the {key} measurement"
        );
    }

    // The restored capture comes back toward the clean source.
    let restored = read_container_luma(&output);
    let raw_error = mae(&luma, &base);
    let restored_error = mae(&restored, &base);
    assert!(
        restored_error < raw_error,
        "the restoration raises the picture quality: {raw_error} -> {restored_error}"
    );

    // Control: every time-base stage off through the command line leaves the
    // engine's report empty - no band, no dropout, no delay, no jitter.
    let control_output = dir.join("control.rcv");
    let control_report = dir.join("control.json");
    let control = run_restore(None, &[], &[
        input.to_str().unwrap(),
        control_output.to_str().unwrap(),
        "--size",
        "96x64",
        "--field-order",
        "progressive",
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--tbc-crosstalk",
        "off",
        "--tbc-head-switch",
        "off",
        "--tbc-head-switch-inpaint",
        "off",
        "--tbc-dropouts",
        "off",
        "--tbc-temporal-reference",
        "off",
        "--tbc-chroma-align",
        "off",
        "--tbc-jitter-limit",
        "0",
        "--report",
        control_report.to_str().unwrap(),
    ]);
    assert!(
        control.status.success(),
        "the control pass succeeds: {}",
        String::from_utf8_lossy(&control.stderr)
    );
    let control = read_report(&control_report);
    assert_eq!(control["tbc"]["after"]["head_switch_lines"], json!(0));
    assert_eq!(control["tbc"]["after"]["head_switch_frames"], json!(0));
    assert_eq!(control["tbc"]["after"]["dropouts"], json!(0));
    assert_eq!(
        control["tbc"]["before"]["jitter"].as_f64().expect("the jitter"),
        0.0,
        "a gated-off engine measures no time-base error"
    );
    assert_eq!(
        control["tbc"]["after"]["jitter"].as_f64().expect("the jitter"),
        0.0
    );
    assert_eq!(
        control["tbc"]["after"]["chroma_delay"]
            .as_f64()
            .expect("the chroma delay"),
        0.0
    );
    // The control gates every stage off: no stage measurement is recorded.
    assert_eq!(control["tbc"]["after"]["refine_strips"], json!(0));
    assert_eq!(control["tbc"]["after"]["comb_backed_off"], json!(0));
    assert_eq!(control["tbc"]["after"]["combed_pixels"], json!(0));
    assert_eq!(
        control["tbc"]["after"]["crosstalk_removed"]
            .as_f64()
            .expect("the crosstalk"),
        0.0
    );
    assert_eq!(
        control["tbc"]["after"]["refine_confidence"]
            .as_f64()
            .expect("the confidence"),
        0.0
    );
}

/// The time-base knobs resolve through the runtime configuration chain: a
/// saved choice in the settings file reaches the engine, the command line
/// outranks the saved choice, the environment outranks the saved choice and
/// the command line outranks the environment.
#[test]
fn the_time_base_knobs_resolve_through_the_configuration_chain() {
    let dir = scratch("chain");
    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let input = dir.join("tape.raw");
    write_raw(&input, &luma, &cb, &cr);
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    let settings_path = data.join("settings");

    // Run the pass and answer with the engine part of its report. Each run
    // writes to its own output so no run inherits another's pictures.
    let mut seq = 0u64;
    let mut run = |envs: &[(&str, &str)], knobs: &[&str]| -> V {
        seq += 1;
        let output = dir.join(format!("out{seq}.rcv"));
        let report_path = dir.join(format!("report{seq}.json"));
        let mut args: Vec<&str> = vec![
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--size",
            "96x64",
            "--field-order",
            "progressive",
            "--tracking",
            "0",
            "--head-switch",
            "off",
        ];
        args.extend_from_slice(knobs);
        args.push("--report");
        args.push(report_path.to_str().unwrap());
        let result = run_restore(Some(&data), envs, &args);
        assert!(
            result.status.success(),
            "the pass succeeds: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        read_report(&report_path)
    };

    // The saved choice gates the head-switch stage off: no flag, no
    // environment, the settings file alone.
    std::fs::write(
        &settings_path,
        format!("{}\nadv.tbc_head_switch=false\n", base_rows(false)),
    )
    .expect("the settings file is written");
    let report = run(&[], &[]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(0),
        "the saved choice reaches the engine"
    );

    // The command line outranks the saved choice.
    let report = run(&[], &["--tbc-head-switch", "on"]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the command line outranks the saved choice"
    );

    // The environment outranks the saved choice, and the command line
    // outranks the environment.
    std::fs::write(
        &settings_path,
        format!("{}\nadv.tbc_head_switch=true\n", base_rows(false)),
    )
    .expect("the settings file is written");
    let report = run(&[("DISC_TBC_HEAD_SWITCH", "off")], &[]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(0),
        "the environment outranks the saved choice"
    );
    let report = run(&[("DISC_TBC_HEAD_SWITCH", "off")], &["--tbc-head-switch", "on"]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the command line outranks the environment"
    );
}

/// The served JSON-RPC surface lists the operation the registry carries and
/// runs it end to end: the persisted time-base choice reaches the engine
/// through the served call, and an explicit request outranks it.
#[test]
fn the_served_surface_lists_and_runs_the_vhs_tbc_operation() {
    let dir = scratch("serve");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    // The tenth row is the MCP switch this harness turns on.
    std::fs::write(data.join("settings"), base_rows(true))
        .expect("the settings file is written");
    std::fs::write(
        data.join("studio.json"),
        json!({"overrides": {"tbc.jitter_strength": 0.0}}).to_string(),
    )
    .expect("the studio settings are written");

    // The capture the served operation restores.
    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let source = dir.join("tape.rcv");
    write_container_file(&source, 96, 64, &luma, &cb, &cr);

    let server = Harness::start(&data);
    server.initialize();

    // The served catalog carries the operation the registry carries.
    let listed = server.post(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let tools = listed["result"]["tools"].clone();
    let names: Vec<&str> = tools
        .as_array()
        .expect("the catalog is a list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&"vhs_tbc"),
        "the served catalog carries the vhs_tbc operation: {names:?}"
    );
    for (name, _, _) in disc_library::settings_registry::OPERATIONS {
        assert!(
            names.contains(name),
            "the served catalog carries the registered operation {name}"
        );
    }

    // The served run restores the capture and the saved choice reaches the
    // engine: the jitter stage stays gated off.
    let output = dir.join("served.rcv");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "field_order": "progressive",
        }}),
    );
    assert_eq!(report["frames"], json!(1), "the served pass runs");
    assert_eq!(
        report["tbc"]["frames"], json!(1),
        "the served report carries the engine's own outcome"
    );
    assert!(output.is_file(), "the served pass writes its output");
    assert_eq!(
        report["tbc"]["before"]["jitter"].as_f64().expect("the jitter"),
        0.0,
        "the saved choice gates the jitter stage off"
    );
    assert_eq!(
        report["tbc"]["after"]["jitter"].as_f64().expect("the jitter"),
        0.0
    );

    // An explicit request outranks the saved choice: the engine measures and
    // reduces the time-base error on the same capture.
    let explicit_output = dir.join("served-explicit.rcv");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": source.to_str().unwrap(),
            "output": explicit_output.to_str().unwrap(),
            "field_order": "progressive",
            "jitter_strength": 0.8,
        }}),
    );
    let before = report["tbc"]["before"]["jitter"].as_f64().expect("the jitter");
    let after = report["tbc"]["after"]["jitter"].as_f64().expect("the jitter");
    assert!(
        before > 0.0,
        "the explicit request re-opens the jitter stage: {before}"
    );
    assert!(
        after < before,
        "the engine reduces the time-base error: {before} -> {after}"
    );
    assert!(
        explicit_output.is_file(),
        "the explicit pass writes its output"
    );
}

/// A real video file is restored and never spoofs the container it is written
/// under. The binary reads an MP4 the media pipeline wrote, the owned decoder
/// feeds the engine with the pictures it holds, and the bytes written always
/// match the container the destination names: an MP4 under `.mp4`, a tape
/// capture under `.bin`, and a clean refusal that leaves no file behind for a
/// container this path does not write. The served surface holds the same
/// contract, so neither route can pass off one container's bytes as another's.
#[test]
fn a_real_video_file_is_restored_and_never_spoofs_its_container() {
    let dir = scratch("video");
    let (luma, cb, cr, _base) = degraded_planes(96, 64);
    let capture = dir.join("capture.bin");
    write_container_file(&capture, 96, 64, &luma, &cb, &cr);

    // The binary reads the tape capture and writes a real MP4: the owned
    // encoder codes the pictures and the owned muxer writes the file.
    // Leave the TBC stages off on this initial transcode so `tape.mp4`
    // retains the degraded tape's jitter for the decode-and-restore check below.
    let movie = dir.join("tape.mp4");
    let result = run_restore(None, &[], &[
        capture.to_str().unwrap(),
        movie.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--tbc-jitter-limit",
        "0",
        "--tbc-head-switch",
        "off",
        "--tbc-dropouts",
        "off",
        "--tbc-chroma-align",
        "off",
        "--tbc-crosstalk",
        "off",
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = std::fs::read(&movie).expect("the MP4 is written");
    assert_eq!(
        container_of(&movie),
        "MP4",
        "an MP4 destination holds an MP4, not a tape capture"
    );
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "the file carries the ISO base media brand box every MP4 opens with"
    );
    assert!(
        !bytes.starts_with(b"DISCTAPE1"),
        "no capture bytes are written under an MP4 name"
    );

    // The same file read back. The owned decoder feeds the engine, so the
    // report carries the engine's own measurements over a decoded picture and
    // the decoded pictures still carry the tape's time-base error.
    let again = dir.join("again.mp4");
    let report_path = dir.join("again.json");
    let result = run_restore(None, &[], &[
        movie.to_str().unwrap(),
        again.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "a real video file is restored: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read_report(&report_path);
    assert_eq!(report["frames"], json!(1), "the decoded picture is restored");
    assert_eq!(
        report["tbc"]["frames"],
        json!(1),
        "the engine runs over the decoded picture"
    );
    assert!(
        report["tbc"]["before"]["jitter"]
            .as_f64()
            .expect("the time-base error is measured")
            > 0.0,
        "the decoded pictures carry the time-base error the capture was written with"
    );
    assert_eq!(container_of(&again), "MP4");

    // R5 in the other direction: a decoded video file written back under a
    // tape capture name holds a tape capture, never MP4 bytes, and the
    // pictures that survive the round trip are the pictures that went in.
    let back = dir.join("back.bin");
    let result = run_restore(None, &[], &[
        movie.to_str().unwrap(),
        back.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        container_of(&back),
        "tape capture",
        "a capture destination holds a capture, not MP4 bytes"
    );
    let round_tripped = read_container_luma(&back);
    assert!(
        mae(&round_tripped, &luma) < 40.0,
        "the decoded pictures are the pictures the capture held: {}",
        mae(&round_tripped, &luma)
    );

    // Multi-container outputs: .mkv, .mov, .avi, .webm all write genuine bytes
    // for their requested container and decode cleanly via external ffprobe/ffmpeg.
    for (extension, expected_kind) in [
        ("mkv", "EBML"),
        ("mov", "MOV"),
        ("avi", "AVI"),
        ("webm", "EBML"),
    ] {
        let target = dir.join(format!("real.{extension}"));
        let result = run_restore(None, &[], &[
            capture.to_str().unwrap(),
            target.to_str().unwrap(),
            "--tracking",
            "0",
            "--head-switch",
            "off",
        ]);
        assert!(
            result.status.success(),
            "the {extension} destination writes genuine {extension} bytes: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            container_of(&target),
            expected_kind,
            "the {extension} file carries genuine {expected_kind} header bytes"
        );
        assert_ffmpeg_decodes_cleanly(&target);
    }

    // R5 strict refusal: unsupported / audio-only / raw extensions are refused
    // cleanly with a non-zero exit and leave NO file behind.
    for extension in ["wav", "flac", "mp3", "m4a", "aac", "ogg", "yuv", "txt"] {
        let target = dir.join(format!("refuse.{extension}"));
        let result = run_restore(None, &[], &[
            capture.to_str().unwrap(),
            target.to_str().unwrap(),
            "--tracking",
            "0",
            "--head-switch",
            "off",
        ]);
        assert!(
            !result.status.success(),
            "the {extension} destination must be refused, not filled with another container"
        );
        let stderr = String::from_utf8_lossy(&result.stderr).to_string();
        assert!(
            stderr.contains(extension),
            "the refusal names what was asked for: {stderr}"
        );
        assert!(
            !target.exists(),
            "a refused pass leaves no {extension} file behind"
        );
    }

    // The served surface holds the same contract on both sides.
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    // The tenth row is the MCP switch this harness turns on.
    std::fs::write(data.join("settings"), base_rows(true))
        .expect("the settings file is written");
    let server = Harness::start(&data);
    server.initialize();

    let served = dir.join("served.mp4");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": movie.to_str().unwrap(),
            "output": served.to_str().unwrap(),
            "field_order": "progressive",
        }}),
    );
    assert_eq!(
        report["frames"],
        json!(1),
        "the served pass restores the real video file"
    );
    assert_eq!(
        container_of(&served),
        "MP4",
        "the served MP4 destination holds an MP4"
    );
    assert_ffmpeg_decodes_cleanly(&served);

    let served_mkv = dir.join("served.mkv");
    let report_mkv = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": movie.to_str().unwrap(),
            "output": served_mkv.to_str().unwrap(),
            "field_order": "progressive",
        }}),
    );
    assert_eq!(report_mkv["frames"], json!(1));
    assert_eq!(container_of(&served_mkv), "EBML");
    assert_ffmpeg_decodes_cleanly(&served_mkv);

    for extension in ["wav", "flac", "mp3", "m4a", "aac", "ogg", "yuv"] {
        let refused = dir.join(format!("served.{extension}"));
        let answer = server.post(&json!({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "vhs_tbc", "arguments": {"input": {
                "source": capture.to_str().unwrap(),
                "output": refused.to_str().unwrap(),
                "field_order": "progressive",
            }}}
        }));
        let result = &answer["result"];
        assert_eq!(
            result["isError"],
            json!(true),
            "the served refusal for .{extension} answers as an error: {result}"
        );
        assert!(
            result.to_string().contains(extension),
            "the served refusal names .{extension}: {result}"
        );
        assert!(
            !refused.exists(),
            "a served refusal leaves no .{extension} file behind"
        );
    }
}

/// Real H.264 Main, High, progressive and interlaced (MBAFF TFF) MP4 inputs
/// decode and restore cleanly through CLI and `--serve` without panicking,
/// verified by external `ffmpeg -v error` and `ffprobe`.
#[test]
fn real_h264_main_high_and_interlaced_mp4_decode_via_cli_and_serve() {
    let dir = scratch("h264-profiles");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");
    std::fs::write(data.join("settings"), base_rows(true)).expect("settings");

    let cases: [(&str, &[&str]); 4] = [
        ("main_prog", &["-profile:v", "main"]),
        ("high_prog", &["-profile:v", "high"]),
        ("main_mbaff", &["-profile:v", "main", "-flags", "+ilme+ildct", "-top", "1"]),
        ("high_mbaff", &["-profile:v", "high", "-flags", "+ilme+ildct", "-top", "1"]),
    ];

    let mut high_mbaff_input = PathBuf::new();
    for (name, extra) in cases {
        let src = dir.join(format!("{name}.mp4"));
        let dst = dir.join(format!("{name}_out.mp4"));
        let mut args = vec![
            "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=0.20",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ];
        args.extend_from_slice(extra);
        args.push(src.to_str().unwrap());
        let gen = ffmpeg(&args);
        assert!(
            gen.status.success(),
            "ffmpeg fixture {name} failed: {}",
            String::from_utf8_lossy(&gen.stderr)
        );
        if name == "high_mbaff" {
            high_mbaff_input = src.clone();
        }
        let res = run_restore(Some(&data), &[], &[
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
        ]);
        assert!(
            res.status.success(),
            "CLI --vhs-restore failed on {name}: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert_ffmpeg_decodes_cleanly(&dst);
        let probe = ffprobe_json(&dst);
        let v = probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["codec_type"] == "video")
            .expect("restored output has video stream");
        assert_eq!(v["width"], json!(160));
        assert_eq!(v["height"], json!(120));
    }

    // Verify interlaced High-profile MP4 through --serve JSON-RPC without panicking.
    let server = Harness::start(&data);
    server.initialize();
    let served_out = dir.join("high_mbaff_served.mp4");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": high_mbaff_input.to_str().unwrap(),
            "output": served_out.to_str().unwrap(),
        }}),
    );
    assert!(report["frames"].as_u64().unwrap_or(0) >= 4);
    assert_ffmpeg_decodes_cleanly(&served_out);
}

/// Multi-container outputs (.mp4, .m4v, .mov, .mkv, .webm, .ts, .m2ts, .avi, .vob)
/// preserve 29.97 fps (`30000/1001`) and multi-language audio tracks (`eng` + `fra`),
/// and unified-union inputs (.mkv, .mov, .ts, .avi, .webm, .vob, .m2v) restore cleanly,
/// all verified externally by `ffprobe` and `ffmpeg -v error`.
#[test]
fn multi_container_io_preserves_multitrack_audio_and_real_fps() {
    let dir = scratch("multi-container");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");

    // 29.97 fps High-profile MP4 with 2 distinct audio tracks (eng 440 Hz + fra 880 Hz).
    let src_mp4 = dir.join("ntsc_dual_audio.mp4");
    let gen = ffmpeg(&[
        "-y", "-v", "error",
        "-f", "lavfi", "-i", "smptebars=s=160x120:r=30000/1001:d=0.20",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=0.20",
        "-f", "lavfi", "-i", "sine=f=880:r=48000:d=0.20",
        "-map", "0:v", "-map", "1:a", "-map", "2:a",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-metadata:s:a:0", "language=eng",
        "-metadata:s:a:1", "language=fra",
        "-shortest",
        src_mp4.to_str().unwrap(),
    ]);
    assert!(gen.status.success(), "{}", String::from_utf8_lossy(&gen.stderr));

    // Restore to every supported output container and verify externally.
    for (ext, expect_fmt_substr, check_lang) in [
        ("mp4", "mp4", true),
        ("m4v", "mp4", true),
        ("mov", "mov", true),
        ("mkv", "matroska", true),
        ("webm", "webm", true),
        ("ts", "mpegts", true),
        ("m2ts", "mpegts", true),
        ("avi", "avi", false),
        ("vob", "mpeg", false),
    ] {
        let out = dir.join(format!("restored.{ext}"));
        let res = run_restore(Some(&data), &[], &[
            src_mp4.to_str().unwrap(),
            out.to_str().unwrap(),
        ]);
        assert!(
            res.status.success(),
            "output .{ext} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert_ffmpeg_decodes_cleanly(&out);
        let probe = ffprobe_json(&out);
        let fmt_name = probe["format"]["format_name"].as_str().unwrap_or("");
        assert!(
            fmt_name.contains(expect_fmt_substr),
            ".{ext} format_name={fmt_name:?} expected {expect_fmt_substr:?}"
        );
        let streams = probe["streams"].as_array().unwrap();
        let v = streams.iter().find(|s| s["codec_type"] == "video").expect("video stream");
        let fps = v["r_frame_rate"].as_str().unwrap_or("");
        assert_eq!(
            fps, "30000/1001",
            ".{ext} lost 29.97 source frame rate (got {fps:?})"
        );
        let audio: Vec<&V> = streams.iter().filter(|s| s["codec_type"] == "audio").collect();
        assert_eq!(
            audio.len(),
            2,
            ".{ext} dropped audio tracks (expected 2, got {})",
            audio.len()
        );
        if check_lang {
            let l0 = audio[0]["tags"]["language"].as_str().unwrap_or("");
            let l1 = audio[1]["tags"]["language"].as_str().unwrap_or("");
            assert_eq!((l0, l1), ("eng", "fra"), ".{ext} audio languages mismatch");
        }
        for idx in 0..2 {
            let rms = audio_track_rms(&out, idx);
            assert!(rms > 500.0, ".{ext} audio track {idx} is silent (rms={rms})");
        }
    }

    // Unified-union inputs: verify real ffmpeg-generated .mkv, .mov, .ts, .avi, .webm, .vob, .m2v
    // all restore cleanly to .mp4 with external ffmpeg/ffprobe verification.
    let input_specs: [(&str, &[&str], bool); 7] = [
        ("in.mkv", &["-c:v", "libx264", "-profile:v", "high", "-c:a", "aac"], true),
        ("in.mov", &["-c:v", "libx264", "-profile:v", "main", "-c:a", "aac"], true),
        ("in.ts", &["-c:v", "libx264", "-profile:v", "main", "-c:a", "aac"], true),
        ("in.avi", &["-c:v", "libx264", "-profile:v", "main", "-c:a", "pcm_s16le"], true),
        ("in.webm", &["-c:v", "libvpx", "-b:v", "400k", "-c:a", "libvorbis"], true),
        ("in.vob", &["-f", "vob", "-c:v", "mpeg2video", "-c:a", "pcm_s16be", "-ar", "48000", "-ac", "2"], true),
        ("in.m2v", &["-an", "-c:v", "mpeg2video", "-f", "mpeg2video"], false),
    ];
    for (filename, codec_args, has_audio) in input_specs {
        let src = dir.join(filename);
        let dst = dir.join(format!("from_{filename}.mp4"));
        let mut args = vec![
            "-y", "-v", "error",
            "-f", "lavfi", "-i", "smptebars=s=160x120:r=25:d=0.16",
        ];
        if has_audio {
            args.extend_from_slice(&["-f", "lavfi", "-i", "sine=f=440:r=48000:d=0.16"]);
        }
        args.extend_from_slice(&["-pix_fmt", "yuv420p"]);
        args.extend_from_slice(codec_args);
        if has_audio {
            args.push("-shortest");
        }
        args.push(src.to_str().unwrap());
        let gen = ffmpeg(&args);
        assert!(
            gen.status.success(),
            "generating unified-union input {filename} failed: {}",
            String::from_utf8_lossy(&gen.stderr)
        );
        let res = run_restore(Some(&data), &[], &[
            src.to_str().unwrap(),
            dst.to_str().unwrap(),
        ]);
        assert!(
            res.status.success(),
            "restoring unified-union input {filename} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert_ffmpeg_decodes_cleanly(&dst);
        let probe = ffprobe_json(&dst);
        let streams = probe["streams"].as_array().unwrap();
        assert!(streams.iter().any(|s| s["codec_type"] == "video"));
        if has_audio {
            assert!(
                streams.iter().any(|s| s["codec_type"] == "audio"),
                "restoring {filename} lost audio track"
            );
            assert!(
                audio_track_rms(&dst, 0) > 200.0,
                "restoring {filename} produced silent audio"
            );
        }
    }
}

/// Interlaced TFF input restored with `--deinterlace none` preserves both its
/// 29.97 fps (`30000/1001`) rate and TFF field order (`fiel` atom -> `field_order=tt`)
/// in MP4 and MOV, verified externally by `ffprobe` and `ffmpeg -v error`.
#[test]
fn interlaced_field_order_and_fiel_atom_preserved_when_deinterlace_none() {
    let dir = scratch("fiel-preserve");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");
    std::fs::write(data.join("settings"), base_rows(true)).expect("settings");

    let src = dir.join("ntsc_tff.mp4");
    let gen = ffmpeg(&[
        "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=s=160x120:r=30000/1001:d=0.20",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-flags", "+ilme+ildct", "-top", "1",
        src.to_str().unwrap(),
    ]);
    assert!(gen.status.success(), "{}", String::from_utf8_lossy(&gen.stderr));

    for ext in ["mp4", "mov", "mkv"] {
        let out = dir.join(format!("tff_out.{ext}"));
        let res = run_restore(Some(&data), &[], &[
            src.to_str().unwrap(),
            out.to_str().unwrap(),
            "--deinterlace",
            "none",
        ]);
        assert!(
            res.status.success(),
            "deinterlace none -> .{ext} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert_ffmpeg_decodes_cleanly(&out);
        let probe = ffprobe_json(&out);
        let v = probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["codec_type"] == "video")
            .expect("video stream");
        assert_eq!(v["field_order"], json!("tt"), ".{ext} lost TFF field order");
        assert_eq!(v["r_frame_rate"], json!("30000/1001"), ".{ext} lost 29.97 fps");
        if ext == "mp4" || ext == "mov" {
            let bytes = std::fs::read(&out).unwrap();
            assert!(
                bytes.windows(4).any(|w| w == b"fiel"),
                ".{ext} is missing the QuickTime/ISO fiel atom"
            );
        }
    }

    // Also verify `--serve` with `"deinterlace": "none"` preserves TFF `fiel` atom.
    let server = Harness::start(&data);
    server.initialize();
    let served_out = dir.join("served_tff.mp4");
    let _ = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": src.to_str().unwrap(),
            "output": served_out.to_str().unwrap(),
            "deinterlace": "none",
        }}),
    );
    assert_ffmpeg_decodes_cleanly(&served_out);
    let probe = ffprobe_json(&served_out);
    let v = probe["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["codec_type"] == "video")
        .unwrap();
    assert_eq!(v["field_order"], json!("tt"));
    assert_eq!(v["r_frame_rate"], json!("30000/1001"));
}

/// Clean progressive video restored with default settings maintains high Y/U/V PSNR
/// (measured via independent external `ffmpeg` raw YUV decoding) without chroma
/// corruption or false dropout concealment.
#[test]
fn clean_progressive_video_default_pass_preserves_high_psnr() {
    let dir = scratch("clean-psnr");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");

    let bars_in = dir.join("smptebars.mp4");
    let bars_out = dir.join("smptebars_out.mp4");
    let bars_rep = dir.join("smptebars_rep.json");
    let gen = ffmpeg(&[
        "-y", "-v", "error",
        "-f", "lavfi", "-i", "smptebars=s=160x120:r=25:d=0.16",
        "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
        bars_in.to_str().unwrap(),
    ]);
    assert!(gen.status.success(), "{}", String::from_utf8_lossy(&gen.stderr));

    let res = run_restore(Some(&data), &[], &[
        bars_in.to_str().unwrap(),
        bars_out.to_str().unwrap(),
        "--report",
        bars_rep.to_str().unwrap(),
    ]);
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    assert_ffmpeg_decodes_cleanly(&bars_out);
    let (py, pu, pv) = external_yuv420p_psnr(&bars_in, &bars_out, 160, 120);
    assert!(py >= 40.0, "smptebars Y PSNR degraded: {py:.2} dB");
    assert!(pu >= 40.0, "smptebars U PSNR degraded: {pu:.2} dB");
    assert!(pv >= 40.0, "smptebars V PSNR degraded: {pv:.2} dB");
    let rep = read_report(&bars_rep);
    assert_eq!(rep["tbc"]["after"]["dropouts"], json!(0), "false dropouts on clean smptebars: {rep}");
    assert!(rep["tbc"]["before"]["jitter"].as_f64().unwrap() < 0.1);

    let testsrc_in = dir.join("testsrc2.mp4");
    let testsrc_out = dir.join("testsrc2_out.mp4");
    let testsrc_rep = dir.join("testsrc2_rep.json");
    let gen2 = ffmpeg(&[
        "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=0.16",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        testsrc_in.to_str().unwrap(),
    ]);
    assert!(gen2.status.success(), "{}", String::from_utf8_lossy(&gen2.stderr));

    let res2 = run_restore(Some(&data), &[], &[
        testsrc_in.to_str().unwrap(),
        testsrc_out.to_str().unwrap(),
        "--report",
        testsrc_rep.to_str().unwrap(),
    ]);
    assert!(res2.status.success(), "{}", String::from_utf8_lossy(&res2.stderr));
    assert_ffmpeg_decodes_cleanly(&testsrc_out);
    let (py2, pu2, pv2) = external_yuv420p_psnr(&testsrc_in, &testsrc_out, 320, 240);
    assert!(py2 >= 32.0, "testsrc2 Y PSNR degraded: {py2:.2} dB");
    assert!(pu2 >= 34.0, "testsrc2 U PSNR degraded: {pu2:.2} dB");
    assert!(pv2 >= 32.0, "testsrc2 V PSNR degraded: {pv2:.2} dB");
    let rep2 = read_report(&testsrc_rep);
    assert!(
        rep2["tbc"]["before"]["jitter"].as_f64().unwrap() < 0.1,
        "false jitter on clean testsrc2: {rep2}"
    );
    assert!(
        rep2["tbc"]["after"]["dropouts"].as_u64().unwrap() < 30,
        "excessive false dropouts on clean testsrc2: {rep2}"
    );
}

/// Persisted `studio.json` settings written via `--settings-set` reach `--vhs-restore`
/// and `--serve`, while a corrupt `studio.json` fails explicitly with non-zero exit /
/// `isError: true` and leaves no output file behind.
#[test]
fn studio_json_roundtrip_and_corrupt_failure_across_cli_and_serve() {
    let dir = scratch("studio-json");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");
    std::fs::write(data.join("settings"), base_rows(true)).expect("settings");

    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let capture = dir.join("degraded.rcv");
    write_container_file(&capture, 96, 64, &luma, &cb, &cr);

    // Write tbc.jitter_strength=0.5 and tbc.workers=3 via --settings-set.
    for pair in ["tbc.jitter_strength=0.5", "tbc.workers=3"] {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(["--settings-set", pair])
            .env("DISC_LIBRARY_DATA", &data)
            .output()
            .expect("settings-set runs");
        assert!(
            out.status.success(),
            "--settings-set {pair} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // --vhs-restore honors saved studio.json without any TBC CLI flags.
    let out_half = dir.join("half.rcv");
    let rep_half = dir.join("half.json");
    let res = run_restore(Some(&data), &[], &[
        capture.to_str().unwrap(),
        out_half.to_str().unwrap(),
        "--tracking", "0",
        "--head-switch", "off",
        "--report", rep_half.to_str().unwrap(),
    ]);
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    let r_half = read_report(&rep_half);
    assert_eq!(r_half["tbc"]["workers"], json!(3), "saved tbc.workers did not reach --vhs-restore");
    let jitter_before = r_half["tbc"]["before"]["jitter"].as_f64().unwrap();
    let jitter_half = r_half["tbc"]["after"]["jitter"].as_f64().unwrap();

    // Compare against explicit strength=1.0 on the same capture: strength=0.5 leaves more residual jitter.
    let out_full = dir.join("full.rcv");
    let rep_full = dir.join("full.json");
    let res_full = run_restore(Some(&data), &[], &[
        capture.to_str().unwrap(),
        out_full.to_str().unwrap(),
        "--tracking", "0",
        "--head-switch", "off",
        "--tbc-jitter-strength", "1.0",
        "--report", rep_full.to_str().unwrap(),
    ]);
    assert!(res_full.status.success());
    let jitter_full = read_report(&rep_full)["tbc"]["after"]["jitter"].as_f64().unwrap();
    assert!(
        jitter_half < jitter_before && jitter_half > jitter_full,
        "saved tbc.jitter_strength=0.5 did not take effect: before={jitter_before}, half={jitter_half}, full={jitter_full}"
    );

    // Corrupt studio.json fails cleanly on CLI --vhs-restore and --serve, leaving no output.
    std::fs::write(data.join("studio.json"), "{corrupt").expect("write corrupt studio.json");
    let bad_cli_out = dir.join("bad_cli.mp4");
    let bad_cli = run_restore(Some(&data), &[], &[
        capture.to_str().unwrap(),
        bad_cli_out.to_str().unwrap(),
    ]);
    assert!(!bad_cli.status.success(), "corrupt studio.json must fail --vhs-restore");
    assert!(
        String::from_utf8_lossy(&bad_cli.stderr).contains("studio.json"),
        "stderr must name studio.json: {}",
        String::from_utf8_lossy(&bad_cli.stderr)
    );
    assert!(!bad_cli_out.exists(), "corrupt studio.json left output behind");

    let server = Harness::start(&data);
    server.initialize();
    let bad_serve_out = dir.join("bad_serve.mp4");
    let ans = server.post(&json!({
        "jsonrpc": "2.0", "id": 12, "method": "tools/call",
        "params": {"name": "vhs_tbc", "arguments": {"input": {
            "source": capture.to_str().unwrap(),
            "output": bad_serve_out.to_str().unwrap(),
        }}}
    }));
    assert_eq!(ans["result"]["isError"], json!(true), "corrupt studio.json must fail --serve: {ans}");
    assert!(ans["result"].to_string().contains("studio.json"), "{ans}");
    assert!(!bad_serve_out.exists());
}

/// Unknown RPC keys, negative limits and invalid ranges are rejected on CLI and `--serve`,
/// and worker counts above 64 are honoured without any invented 64-worker cap.
#[test]
fn validation_rejects_unknown_keys_and_negative_limits_without_worker_cap() {
    let dir = scratch("validation");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("data dir");
    std::fs::write(data.join("settings"), base_rows(true)).expect("settings");

    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let capture = dir.join("cap.rcv");
    write_container_file(&capture, 96, 64, &luma, &cb, &cr);

    // Negative --jitter-limit and --tbc-jitter-limit rejected on CLI.
    for flag in ["--jitter-limit", "--tbc-jitter-limit"] {
        let out = dir.join(format!("neg_{}.rcv", flag.trim_start_matches("--")));
        let res = run_restore(Some(&data), &[], &[
            capture.to_str().unwrap(),
            out.to_str().unwrap(),
            flag,
            "-4",
        ]);
        assert!(!res.status.success(), "{flag} -4 must fail");
        assert!(!out.exists(), "{flag} -4 left output behind");
    }

    // Workers > 64 honoured without capping.
    let high_out = dir.join("workers96.rcv");
    let high_rep = dir.join("workers96.json");
    let res = run_restore(Some(&data), &[], &[
        capture.to_str().unwrap(),
        high_out.to_str().unwrap(),
        "--workers", "96",
        "--tbc-workers", "96",
        "--report", high_rep.to_str().unwrap(),
    ]);
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    let rep = read_report(&high_rep);
    assert_eq!(rep["workers"], json!(96), "workers > 64 must not be capped");
    assert_eq!(rep["tbc"]["workers"], json!(96), "tbc.workers > 64 must not be capped");

    // --serve rejects unknown RPC key (`jitter_strenght`) and negative `jitter_limit`,
    // and honours `workers: 96`.
    let server = Harness::start(&data);
    server.initialize();

    let typo_out = dir.join("typo.rcv");
    let typo_ans = server.post(&json!({
        "jsonrpc": "2.0", "id": 20, "method": "tools/call",
        "params": {"name": "vhs_tbc", "arguments": {"input": {
            "source": capture.to_str().unwrap(),
            "output": typo_out.to_str().unwrap(),
            "jitter_strenght": 0.5,
        }}}
    }));
    assert_eq!(typo_ans["result"]["isError"], json!(true), "unknown key must fail: {typo_ans}");
    assert!(!typo_out.exists());

    let neg_out = dir.join("neg_rpc.rcv");
    let neg_ans = server.post(&json!({
        "jsonrpc": "2.0", "id": 21, "method": "tools/call",
        "params": {"name": "vhs_tbc", "arguments": {"input": {
            "source": capture.to_str().unwrap(),
            "output": neg_out.to_str().unwrap(),
            "jitter_limit": -4,
        }}}
    }));
    assert_eq!(neg_ans["result"]["isError"], json!(true), "negative jitter_limit must fail: {neg_ans}");
    assert!(!neg_out.exists());

    let rpc_w96 = dir.join("rpc_w96.rcv");
    let w96 = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": capture.to_str().unwrap(),
            "output": rpc_w96.to_str().unwrap(),
            "workers": 96,
        }}),
    );
    assert_eq!(w96["tbc"]["workers"], json!(96));
}

/// The Dazzle widget and page declarations carry the time-base, preview,
/// preset media restoration and operations contracts with valid SHA-256 digests.
#[test]
fn the_dazzle_declaration_carries_the_time_base_contract() {
    let source = include_str!("../design/widgets/widget.disc-library.vhs-restore.dzv3");
    let declaration = design_widgets::parse(
        source,
        &design_widgets::WIDGET,
        design_widgets::WIDGET_CATALOG,
        "widget",
    )
    .expect("the shipped declaration parses against its catalog");

    // The content slot carries five groups: field order, deinterlacing,
    // correction, time base, and before/after picture preview.
    assert_eq!(declaration.slot_children("content").len(), 5);
    assert!(
        declaration
            .node("content.disc-library.vhs_restore.preview")
            .is_some(),
        "the VHS restore declaration carries the picture preview group"
    );

    let group = declaration
        .node("content.disc-library.vhs_restore.time_base")
        .expect("the declaration carries the time-base group");
    let index = declaration
        .nodes
        .iter()
        .position(|node| node.id == group.id)
        .expect("the group is in the node list");
    let children = declaration.children(index);
    assert_eq!(children.len(), 15, "the engine exposes fifteen knobs");

    let expected: [(&str, &str); 15] = [
        ("crosstalk", "set_tbc_crosstalk"),
        ("head_switch", "set_tbc_head_switch"),
        ("head_switch_inpaint", "set_tbc_head_switch_inpaint"),
        ("dropouts", "set_tbc_dropouts"),
        ("temporal_reference", "set_tbc_temporal_reference"),
        ("chroma_align", "set_tbc_chroma_align"),
        ("jitter_limit", "set_tbc_jitter_limit"),
        ("jitter_strength", "set_tbc_jitter_strength"),
        ("jitter_confidence", "set_tbc_jitter_confidence"),
        ("chroma_delay_limit", "set_tbc_chroma_delay_limit"),
        ("head_switch_max_lines", "set_tbc_head_switch_max_lines"),
        ("dropout_threshold", "set_tbc_dropout_threshold"),
        ("dropout_max_run", "set_tbc_dropout_max_run"),
        ("temporal_motion_limit", "set_tbc_temporal_motion_limit"),
        ("workers", "set_tbc_workers"),
    ];
    for (field, command) in expected {
        let node = children
            .iter()
            .find(|node| node.text("field") == Some(field))
            .unwrap_or_else(|| panic!("the {field} time-base control is declared"));
        assert_eq!(
            node.text("command"),
            Some(command),
            "the {field} control dispatches {command}"
        );
    }
    assert_eq!(
        children
            .iter()
            .filter(|node| node.widget_class == "switch")
            .count(),
        6,
        "six of the time-base controls are switches"
    );
    assert_eq!(
        children
            .iter()
            .filter(|node| node.widget_class == "text_field")
            .count(),
        9,
        "nine of the time-base controls are text fields"
    );

    const COMMANDS: [&str; 23] = [
        "select_field_order",
        "select_deinterlace",
        "set_head_switch",
        "set_chroma_alignment",
        "set_tbc_crosstalk",
        "set_tbc_head_switch",
        "set_tbc_head_switch_inpaint",
        "set_tbc_dropouts",
        "set_tbc_temporal_reference",
        "set_tbc_chroma_align",
        "set_tbc_jitter_limit",
        "set_tbc_jitter_strength",
        "set_tbc_jitter_confidence",
        "set_tbc_chroma_delay_limit",
        "set_tbc_head_switch_max_lines",
        "set_tbc_dropout_threshold",
        "set_tbc_dropout_max_run",
        "set_tbc_temporal_motion_limit",
        "set_tbc_workers",
        "select_preview_mode",
        "set_preview_split",
        "restore_capture",
        "export_report",
    ];
    let mut declared: Vec<&str> = Vec::new();
    for node in &declaration.nodes {
        if let Some(command) = node.text("command") {
            if !declared.contains(&command) {
                declared.push(command);
            }
        }
    }
    declared.sort();
    let mut expected_commands: Vec<&str> = COMMANDS.to_vec();
    expected_commands.sort();
    assert_eq!(declared, expected_commands, "the declaration and the surface carry one contract");

    let status = declaration
        .node("status.disc-library.vhs_restore.report")
        .expect("the declaration carries the report status");
    let fields = status
        .properties
        .get("fields")
        .and_then(V::as_array)
        .expect("the status declares its fields");
    assert!(
        fields.iter().any(|field| field.as_str() == Some("tbc")),
        "the report status names the time-base section: {fields:?}"
    );

    // Restore presets widget declaration parses with matching digest and restore_media action.
    let presets_decl = design_widgets::parse(
        include_str!("../design/widgets/widget.disc-library.restore-presets.dzv3"),
        &design_widgets::WIDGET,
        design_widgets::WIDGET_CATALOG,
        "widget",
    )
    .expect("restore-presets declaration parses with matching digest");
    assert!(
        presets_decl
            .nodes
            .iter()
            .any(|n| n.text("command") == Some("restore_media")),
        "restore-presets declaration must declare restore_media"
    );

    // Operations declaration carries vhs_tbc with deinterlace and field_order choices.
    let ops: V = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .expect("operations declaration parses as JSON");
    let vhs_fields: Vec<&str> = ops["controls"]["vhs_tbc"]["fields"]
        .as_array()
        .expect("vhs_tbc fields")
        .iter()
        .filter_map(V::as_str)
        .collect();
    assert!(
        vhs_fields.iter().any(|f| f.starts_with("deinterlace:choice:")),
        "operations declaration vhs_tbc must include deinterlace choice: {vhs_fields:?}"
    );

    // Restore page declaration parses cleanly with matching SHA-256 digest.
    let page_raw = include_str!("../design/pages/page.disc-library.restore.dzv3");
    let page: V = serde_json::from_str(page_raw).expect("restore page parses as JSON");
    assert_eq!(page["id"], json!("page.disc-library.restore"));
    assert_eq!(page["layout"]["output_picker"], json!("file_save"));
    assert_eq!(page["layout"]["preview"], json!("before_after_split"));
    let declared_digest = page["content_digest"].as_str().expect("page has content_digest");
    let mut body = page.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(canonical.as_bytes());
    let computed = format!(
        "sha256:{}",
        digest.iter().map(|b| format!("{b:02x}")).collect::<String>()
    );
    assert_eq!(declared_digest, computed, "restore page digest must match");
}