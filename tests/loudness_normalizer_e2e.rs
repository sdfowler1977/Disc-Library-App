//! End-to-end coverage of the Broadcast Loudness & True-Peak Normalizer:
//! the compiled binary's command line against generated fixture audio, the
//! saved-settings merge, the strict request contract, and the served MCP
//! surface. Every claim here is measured from the shipped binary; the
//! fixtures are synthesized in this file so the suite needs no media assets,
//! and every normalized output is re-measured with an independent
//! implementation of the published K-weighting, gating and oversampled
//! true-peak rules.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture rate every assertion below is computed against.
const RATE: u32 = 48_000;
/// Six seconds of programme: long enough for the three-second short-term
/// window to produce gated blocks.
const PROGRAMME_SECONDS: usize = 6;

// The published K-weighting constants (ITU-R BS.1770-4), re-derived here so
// the test measures the product's output with its own implementation.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;
const LOUDNESS_OFFSET: f64 = -0.691;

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
            .join("loudness-normalizer-scratch")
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

// ---------------------------------------------------------------------------
// Fixtures: generated in-process, read back by the product's own decoders.
// ---------------------------------------------------------------------------

/// A stereo interleaved two-tone programme at the given amplitudes.
fn stereo_programme(amp_a: f64, freq_a: f64, amp_b: f64, freq_b: f64) -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let value = amp_a * (std::f64::consts::TAU * freq_a * time).sin()
            + amp_b * (std::f64::consts::TAU * freq_b * time).sin();
        let sample = (value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        samples.push(sample);
        samples.push(sample);
    }
    samples
}

/// Write a little-endian PCM WAV file.
fn write_wav(path: &Path, samples: &[i16], channels: u16, rate: u32) {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    bytes.extend_from_slice(&(channels * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).expect("the fixture WAV is written");
}

/// A quiet steady programme: the normalizer must lift it toward the target.
fn quiet_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("quiet-programme.wav");
    write_wav(
        &path,
        &stereo_programme(0.025, 1_000.0, 0.0125, 250.0),
        2,
        RATE,
    );
    path
}

/// A loud programme whose own true peak already sits above the delivery
/// ceiling: the true-peak limiter must hold it down.
fn hot_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("hot-programme.wav");
    write_wav(
        &path,
        &stereo_programme(0.52, 1_000.0, 0.47, 250.0),
        2,
        RATE,
    );
    path
}

/// A six-second stereo WAV with three seconds at `amp_high` followed by three
/// seconds `drop_db` lower (the variable-level audit reproduction fixture).
fn variable_level_wav(root: &Path, name: &str, amp_high: f64, drop_db: f64) -> PathBuf {
    let path = root.join(name);
    let half_frames = 3 * RATE as usize;
    let amp_low = amp_high * 10f64.powf(-drop_db / 20.0);
    let mut samples = Vec::with_capacity(half_frames * 2 * 2);
    for index in 0..(half_frames * 2) {
        let time = index as f64 / RATE as f64;
        let amp = if index < half_frames {
            amp_high
        } else {
            amp_low
        };
        let value = amp * (std::f64::consts::TAU * 1_000.0 * time).sin();
        let sample = (value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        samples.push(sample);
        samples.push(sample);
    }
    write_wav(&path, &samples, 2, RATE);
    path
}

// ---------------------------------------------------------------------------
// Independent measurement of a written WAV file.
// ---------------------------------------------------------------------------

/// Read a little-endian WAV file back into interleaved f32 samples, decoding
/// whichever PCM or floating point format the file carries. The product
/// delivers floating point WAV; the fixtures carry 16-bit PCM.
fn read_wav(path: &Path) -> (Vec<f32>, usize, u32) {
    let bytes = fs::read(path).expect("the written file exists");
    assert_eq!(
        &bytes[..4],
        b"RIFF",
        "{} is not a RIFF file",
        path.display()
    );
    assert_eq!(
        &bytes[8..12],
        b"WAVE",
        "{} is not a WAV file",
        path.display()
    );
    let mut pos = 12usize;
    let mut channels = 0usize;
    let mut rate = 0u32;
    let mut format = 0u16;
    let mut bits = 0u16;
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size =
            u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("a chunk size")) as usize;
        let body = &bytes[pos + 8..pos + 8 + size];
        if id == b"fmt " {
            format = u16::from_le_bytes(body[0..2].try_into().expect("the format"));
            channels = u16::from_le_bytes(body[2..4].try_into().expect("channels")) as usize;
            rate = u32::from_le_bytes(body[4..8].try_into().expect("rate"));
            bits = u16::from_le_bytes(body[14..16].try_into().expect("the bit depth"));
        } else if id == b"data" {
            data = body;
        }
        pos += 8 + size + (size & 1);
    }
    assert!(!data.is_empty(), "{} carries no audio data", path.display());
    let samples: Vec<f32> = match (format, bits) {
        (1, 16) => data
            .chunks_exact(2)
            .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
            .collect(),
        (1, 32) => data
            .chunks_exact(4)
            .map(|quad| {
                (f64::from(i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
                    / 2_147_483_648.0) as f32
            })
            .collect(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect(),
        (3, 64) => data
            .chunks_exact(8)
            .map(|octet| f64::from_le_bytes(octet.try_into().expect("an f64")) as f32)
            .collect(),
        other => panic!(
            "{} carries WAV format code {} at {} bits",
            path.display(),
            other.0,
            other.1
        ),
    };
    (samples, channels, rate)
}

/// One biquad section in direct form one, over f64.
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn new(coefficients: [f64; 5]) -> Self {
        Self {
            b0: coefficients[0],
            b1: coefficients[1],
            b2: coefficients[2],
            a1: coefficients[3],
            a2: coefficients[4],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The published K-weighting filter coefficients at one rate.
fn k_weighting(rate: f64) -> (Biquad, Biquad) {
    let tangent = (std::f64::consts::PI * SHELF_CUTOFF / rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    let shelf = Biquad::new([
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]);
    let rumble_tangent = (std::f64::consts::PI * RUMBLE_CUTOFF / rate).tan();
    let rumble_share = rumble_tangent / RUMBLE_RESONANCE;
    let rumble_scale = 1.0 + rumble_share + rumble_tangent * rumble_tangent;
    let rumble = Biquad::new([
        1.0,
        -2.0,
        1.0,
        2.0 * (rumble_tangent * rumble_tangent - 1.0) / rumble_scale,
        (1.0 - rumble_share + rumble_tangent * rumble_tangent) / rumble_scale,
    ]);
    (shelf, rumble)
}

/// Independent ITU-R BS.1770-4 gated integrated loudness meter:
/// per-channel K-weighting filters, 400 ms gating blocks with 75% overlap
/// (100 ms hop), absolute gate at -70 LUFS, single relative threshold 10 LU
/// below the linear-power mean of absolute-gated blocks, and linear-power
/// integration of surviving blocks.
fn gated_integrated_lufs(samples: &[f32], channels: usize, rate: u32) -> f64 {
    let frames = samples.len() / channels;
    let mut frame_power = vec![0.0f64; frames];
    for ch in 0..channels {
        let (mut shelf, mut rumble) = k_weighting(f64::from(rate));
        for frame in 0..frames {
            let x = f64::from(samples[frame * channels + ch]);
            let y = rumble.process(shelf.process(x));
            frame_power[frame] += y * y;
        }
    }
    let block = (0.4 * f64::from(rate)).round() as usize;
    let hop = (0.1 * f64::from(rate)).round() as usize;
    let mut block_powers: Vec<f64> = Vec::new();
    let mut start = 0usize;
    while start + block <= frames {
        let mean_square = frame_power[start..start + block].iter().sum::<f64>() / block as f64;
        block_powers.push(mean_square);
        start += hop;
    }
    let to_lufs = |z: f64| LOUDNESS_OFFSET + 10.0 * z.max(f64::MIN_POSITIVE).log10();
    let above_absolute: Vec<f64> = block_powers
        .into_iter()
        .filter(|&z| z > 0.0 && to_lufs(z) > -70.0)
        .collect();
    let abs_mean_power = above_absolute.iter().sum::<f64>() / above_absolute.len() as f64;
    let rel_threshold = to_lufs(abs_mean_power) - 10.0;
    let kept: Vec<f64> = above_absolute
        .into_iter()
        .filter(|&z| to_lufs(z) >= rel_threshold)
        .collect();
    let kept_mean_power = kept.iter().sum::<f64>() / kept.len() as f64;
    to_lufs(kept_mean_power)
}

/// Independent EBU Tech 3342 loudness range meter (3 s short-term blocks at
/// 100 ms hop, -70 LUFS absolute gate, -20 LU relative gate in linear power,
/// 95th minus 10th percentile).
fn ebu_tech_3342_lra(samples: &[f32], channels: usize, rate: u32) -> f64 {
    let frames = samples.len() / channels;
    let mut frame_power = vec![0.0f64; frames];
    for ch in 0..channels {
        let (mut shelf, mut rumble) = k_weighting(f64::from(rate));
        for frame in 0..frames {
            let x = f64::from(samples[frame * channels + ch]);
            let y = rumble.process(shelf.process(x));
            frame_power[frame] += y * y;
        }
    }
    let block = (3.0 * f64::from(rate)).round() as usize;
    let hop = (0.1 * f64::from(rate)).round() as usize;
    let to_lufs = |z: f64| LOUDNESS_OFFSET + 10.0 * z.max(f64::MIN_POSITIVE).log10();
    let mut abs_powers = Vec::new();
    let mut start = 0usize;
    while start + block <= frames {
        let mean_square = frame_power[start..start + block].iter().sum::<f64>() / block as f64;
        if mean_square > 0.0 && to_lufs(mean_square) > -70.0 {
            abs_powers.push(mean_square);
        }
        start += hop;
    }
    let abs_mean = abs_powers.iter().sum::<f64>() / abs_powers.len() as f64;
    let rel_threshold = to_lufs(abs_mean) - 20.0;
    let mut gated: Vec<f64> = abs_powers
        .into_iter()
        .map(to_lufs)
        .filter(|&l| l >= rel_threshold)
        .collect();
    gated.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |f: f64| -> f64 {
        let pos = (f / 100.0) * (gated.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            gated[lo]
        } else {
            gated[lo] + (gated[hi] - gated[lo]) * (pos - lo as f64)
        }
    };
    pct(95.0) - pct(10.0)
}

/// The greatest sample peak of an interleaved programme, in dBFS.
fn sample_peak_db(samples: &[f32]) -> f64 {
    let peak = samples
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
        .max(f32::MIN_POSITIVE);
    20.0 * f64::from(peak).log10()
}

/// The true peak of an interleaved programme at four times the sample rate by
/// per-channel interpolation, in dBTP.
fn true_peak_db(samples: &[f32], channels: usize) -> f64 {
    let frames = samples.len() / channels;
    let mut peak = 0.0f64;
    for channel in 0..channels {
        let mut previous = f64::from(samples[channel]);
        peak = peak.max(previous.abs());
        for frame in 1..frames {
            let next = f64::from(samples[frame * channels + channel]);
            for step in 1..4 {
                let interpolated = previous + (next - previous) * (step as f64 / 4.0);
                peak = peak.max(interpolated.abs());
            }
            peak = peak.max(next.abs());
            previous = next;
        }
    }
    20.0 * peak.max(f64::MIN_POSITIVE).log10()
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 2] {
    [
        "DISC_LIBRARY_LOUDNESS_NORMALIZER",
        "DISC_LIBRARY_LOUDNESS_NORMALIZER_TARGET_LUFS",
    ]
}

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in operation_envs() {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
    command
}

fn run_cli(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    command(data, args, envs)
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

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run one normalization request and return the operation result.
fn normalize(data: &Path, request: &Value) -> Value {
    let body = request.to_string();
    cli_ok(data, &["--loudness-normalizer", &body], &[])
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key], &[])
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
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
        let mut child = command(data, &["--serve", &port.to_string()], &[])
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
            .set_read_timeout(Some(Duration::from_secs(120)))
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

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn a_single_file_normalizes_to_the_ebu_target() {
    let scratch = Scratch::new("ebu");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let output = root.join("normalized.wav");
    let report = root.join("audit.json");

    let result = normalize(
        &scratch.data(),
        &json!({"source": source, "output": output, "report": report}),
    );

    assert_eq!(result["operation"], json!("loudness_normalizer"));
    assert_eq!(result["profile"], json!("ebu_r128"));
    assert_eq!(result["target_lufs"], json!(-23.0));
    assert_eq!(result["ceiling_db"], json!(-1.0));
    assert_eq!(result["oversample"], json!(4));
    assert_eq!(
        result["summary"],
        json!({"sources": 1, "written": 1, "failed": 0})
    );

    let files = result["files"].as_array().expect("one file entry");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file["source"], json!(source.display().to_string()));
    assert_eq!(file["output"], json!(output.display().to_string()));
    assert_eq!(file["channels"], json!(2));
    assert_eq!(file["sample_rate"], json!(RATE));
    assert_eq!(file["passes"], json!(1));

    // The engine converged on the EBU R128 target and lifted the quiet
    // programme toward it.
    let output_lufs = file["output_lufs"]
        .as_f64()
        .expect("the delivered loudness");
    assert!(
        (output_lufs - -23.0).abs() <= 0.6,
        "the delivered loudness {output_lufs} must sit on the -23 LUFS target"
    );
    assert!(
        file["applied_gain_db"].as_f64().expect("the applied gain") > 0.0,
        "a quiet programme is normalized upward"
    );
    assert!(
        file["measured_lufs"]
            .as_f64()
            .expect("the measured loudness")
            < output_lufs,
        "the loudness rose toward the target"
    );
    assert!(
        file["true_peak_after_dbtp"]
            .as_f64()
            .expect("the true peak")
            <= -1.0 + 1e-3,
        "the delivered true peak holds the -1 dBTP ceiling"
    );
    let pass_log = file["pass_log"].as_array().expect("the pass log");
    assert_eq!(
        pass_log.len(),
        file["passes"].as_u64().expect("the passes") as usize
    );

    // The audit report is the same document the operation returned.
    let text = fs::read_to_string(&report).expect("the audit report is written");
    let written: Value = serde_json::from_str(&text).expect("the report is JSON");
    assert_eq!(written["summary"], result["summary"]);
    assert_eq!(written["files"][0]["output_lufs"], file["output_lufs"]);
    assert_eq!(written["files"][0]["output"], file["output"]);

    // The written file is re-measured with the independent implementation.
    let (samples, channels, rate) = read_wav(&output);
    assert_eq!(channels, 2);
    assert_eq!(rate, RATE);
    let independent = gated_integrated_lufs(&samples, channels, rate);
    assert!(
        (independent - output_lufs).abs() <= 0.35,
        "the independent measurement {independent} must agree with the report {output_lufs}"
    );
    assert!(
        (independent - -23.0).abs() <= 0.9,
        "the independent measurement {independent} must sit on the -23 LUFS target"
    );
    let independent_peak = true_peak_db(&samples, channels);
    assert!(
        independent_peak <= -1.0 + 0.4,
        "the independent true peak {independent_peak} holds the ceiling"
    );
    assert!(
        sample_peak_db(&samples) <= independent_peak + 0.01,
        "the true peak is never below the sample peak"
    );
    assert!(
        sample_peak_db(&samples) <= file["true_peak_after_dbtp"].as_f64().expect("tp") + 0.01,
        "the reported true peak covers the sample peak"
    );
}

#[test]
fn the_atsc_profile_targets_minus_24_and_reports_the_range() {
    let scratch = Scratch::new("atsc");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let output = root.join("atsc.wav");

    let result = normalize(
        &scratch.data(),
        &json!({"source": source, "output": output, "profile": "atsc_a85"}),
    );

    assert_eq!(result["profile"], json!("atsc_a85"));
    assert_eq!(result["target_lufs"], json!(-24.0));
    assert_eq!(result["ceiling_db"], json!(-2.0));
    assert_eq!(result["summary"]["written"], json!(1));

    let file = &result["files"][0];
    let output_lufs = file["output_lufs"]
        .as_f64()
        .expect("the delivered loudness");
    assert!(
        (output_lufs - -24.0).abs() <= 0.6,
        "the ATSC A/85 delivery sits on -24 LKFS, measured {output_lufs}"
    );
    assert!(
        file["true_peak_after_dbtp"]
            .as_f64()
            .expect("the true peak")
            <= -2.0 + 1e-3,
        "the ATSC ceiling of -2 dBTP holds"
    );

    // A steady programme has an almost zero loudness range, and the
    // three-second short-term window produced blocks for the six-second file.
    let range = file["range_after_lu"].as_f64().expect("the loudness range");
    assert!(
        range < 1.0,
        "a steady programme measures a near-zero range: {range}"
    );
    assert!(
        file["max_short_term_lufs"].as_f64().is_some(),
        "the short-term measurement produced blocks"
    );

    let (samples, channels, rate) = read_wav(&output);
    let independent = gated_integrated_lufs(&samples, channels, rate);
    assert!(
        (independent - -24.0).abs() <= 0.9,
        "the independent measurement {independent} sits on the ATSC target"
    );
}

#[test]
fn a_batch_renders_the_name_template_and_reports_every_file() {
    let scratch = Scratch::new("batch");
    let root = scratch.path();
    let first = root.join("opening.wav");
    let second = root.join("closing.wav");
    write_wav(
        &first,
        &stereo_programme(0.03, 1_000.0, 0.015, 250.0),
        2,
        RATE,
    );
    write_wav(
        &second,
        &stereo_programme(0.02, 1_000.0, 0.01, 250.0),
        2,
        RATE,
    );
    let directory = root.join("batch-out");
    fs::create_dir_all(&directory).expect("the output directory exists");
    let report = root.join("batch-report.json");

    let result = normalize(
        &scratch.data(),
        &json!({
            "sources": [first, second],
            "output_directory": directory,
            "name_template": "{name}_loud",
            "report": report,
        }),
    );

    assert_eq!(
        result["summary"],
        json!({"sources": 2, "written": 2, "failed": 0})
    );
    let files = result["files"].as_array().expect("two file entries");
    assert_eq!(files.len(), 2);
    assert!(files[0]["output"]
        .as_str()
        .expect("the first output")
        .ends_with("opening_loud.wav"));
    assert!(files[1]["output"]
        .as_str()
        .expect("the second output")
        .ends_with("closing_loud.wav"));
    for file in files {
        let output_lufs = file["output_lufs"]
            .as_f64()
            .expect("the delivered loudness");
        assert!(
            (output_lufs - -23.0).abs() <= 0.6,
            "every batch member lands on the target, measured {output_lufs}"
        );
        assert!(file["true_peak_after_dbtp"].as_f64().expect("tp") <= -1.0 + 1e-3);
    }
    assert!(directory.join("opening_loud.wav").is_file());
    assert!(directory.join("closing_loud.wav").is_file());

    let text = fs::read_to_string(&report).expect("the batch report is written");
    let written: Value = serde_json::from_str(&text).expect("the report is JSON");
    assert_eq!(written["summary"]["written"], json!(2));
    assert_eq!(written["files"].as_array().expect("report files").len(), 2);
}

#[test]
fn the_limiter_holds_the_true_peak_ceiling() {
    let scratch = Scratch::new("limiter");
    let root = scratch.path();
    let source = hot_programme_wav(root);
    let output = root.join("limited.wav");

    let result = normalize(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "target_lufs": -1.0,
            "ceiling_db": -0.5,
        }),
    );

    assert_eq!(result["summary"]["written"], json!(1));
    let file = &result["files"][0];

    // The source already runs hotter than the delivery ceiling, and the gain
    // the target needs drives it further past; the brickwall limiter pulls it
    // back.
    assert!(
        file["true_peak_before_dbtp"]
            .as_f64()
            .expect("the source peak")
            > -0.5,
        "the source carried peaks above the -0.5 dBTP ceiling"
    );
    assert!(
        file["true_peak_after_dbtp"]
            .as_f64()
            .expect("the delivered peak")
            <= -0.5 + 1e-3,
        "the limiter holds the -0.5 dBTP ceiling"
    );
    assert!(
        file["limiter_reduction_db"]
            .as_f64()
            .expect("the reduction")
            > 0.0,
        "the limiter actually reduced peak amplitude"
    );
    let output_lufs = file["output_lufs"]
        .as_f64()
        .expect("the delivered loudness");
    assert!(
        output_lufs <= -1.0 + 0.6,
        "ceiling-bound delivery never exceeds target plus tolerance: {output_lufs}"
    );

    let (samples, channels, rate) = read_wav(&output);
    let independent_peak = true_peak_db(&samples, channels);
    assert!(
        independent_peak <= -0.5 + 0.4,
        "the independent true peak {independent_peak} holds the ceiling"
    );
    let independent = gated_integrated_lufs(&samples, channels, rate);
    assert!(
        (independent - output_lufs).abs() <= 0.5,
        "the independent measurement {independent} agrees with the report {output_lufs}"
    );
}

#[test]
fn the_overwrite_guard_and_a_rerun_to_a_used_output() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let output = root.join("guarded.wav");

    // A first run to a new path succeeds.
    let first = normalize(
        &scratch.data(),
        &json!({"source": source, "output": &output}),
    );
    assert_eq!(first["summary"]["written"], json!(1));

    // Normalizing a file onto itself is refused.
    let in_place = cli_fails(
        &scratch.data(),
        &[
            "--loudness-normalizer",
            &json!({"source": &source, "output": &source}).to_string(),
        ],
        &[],
    );
    assert!(
        in_place.contains("is the source itself"),
        "the in-place request names the collision: {in_place}"
    );

    // Rerunning onto the used output without overwrite is a per-file failure:
    // the request itself succeeds and the report names the collision.
    let rerun = normalize(
        &scratch.data(),
        &json!({"source": &source, "output": &output}),
    );
    assert_eq!(
        rerun["summary"],
        json!({"sources": 1, "written": 0, "failed": 1})
    );
    let error = rerun["files"][0]["error"]
        .as_str()
        .expect("the per-file error");
    assert!(
        error.contains("Output must be a new path"),
        "the used output is refused without overwrite: {error}"
    );

    // With overwrite the run replaces the output and succeeds.
    let replaced = normalize(
        &scratch.data(),
        &json!({"source": &source, "output": &output, "overwrite": true}),
    );
    assert_eq!(replaced["summary"]["written"], json!(1));
    assert!(output.is_file());
    let (samples, channels, rate) = read_wav(&output);
    let independent = gated_integrated_lufs(&samples, channels, rate);
    assert!(
        (independent - -23.0).abs() <= 0.9,
        "the replaced output sits on the target: {independent}"
    );
}

#[test]
fn the_saved_settings_document_seeds_the_target() {
    let scratch = Scratch::new("saved");
    let root = scratch.path();
    let source = quiet_programme_wav(root);

    // A saved document replaces the built-in target.
    let saved = settings_set(
        &scratch.data(),
        r#"loudness_normalizer={"target_lufs":-16}"#,
    );
    assert_eq!(saved["key"], json!("loudness_normalizer"));
    let seeded = normalize(
        &scratch.data(),
        &json!({"source": &source, "output": root.join("seeded.wav")}),
    );
    assert_eq!(seeded["target_lufs"], json!(-16.0));
    let output_lufs = seeded["files"][0]["output_lufs"]
        .as_f64()
        .expect("the loudness");
    assert!(
        (output_lufs - -16.0).abs() <= 0.6,
        "the saved target drives the run, measured {output_lufs}"
    );

    // An explicit request field wins over the saved document.
    let explicit = normalize(
        &scratch.data(),
        &json!({"source": &source, "output": root.join("explicit.wav"), "target_lufs": -14.0}),
    );
    assert_eq!(explicit["target_lufs"], json!(-14.0));
    let output_lufs = explicit["files"][0]["output_lufs"]
        .as_f64()
        .expect("the loudness");
    assert!(
        (output_lufs - -14.0).abs() <= 0.6,
        "the explicit target wins, measured {output_lufs}"
    );

    // The saved document reads back through the registry.
    let row = settings_get(&scratch.data(), "loudness_normalizer");
    let document: Value =
        serde_json::from_str(row["value"].as_str().expect("the saved text")).expect("the document");
    assert_eq!(document["target_lufs"].as_f64(), Some(-16.0));

    // A saved document the operation does not read is refused at write time.
    let unknown = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"loudness_normalizer={"bogus":1}"#],
        &[],
    );
    assert!(
        unknown.contains("Unknown loudness_normalizer field"),
        "the unknown saved field is named: {unknown}"
    );

    // A request-specific field cannot travel as a saved default.
    let request_specific = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"loudness_normalizer={"source":"x"}"#],
        &[],
    );
    assert!(
        request_specific.contains("Provide source with the operation"),
        "the request field is refused as a saved default: {request_specific}"
    );

    // The whole registry still describes cleanly with the document saved.
    let output = run_cli(&scratch.data(), &["--settings-describe"], &[]);
    assert!(
        output.status.success(),
        "--settings-describe validates every saved document: {}",
        combined(&output)
    );
}

#[test]
fn the_strict_contract_refuses_bad_requests() {
    let scratch = Scratch::new("strict");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let output = root.join("strict.wav");
    let source_text = source.display().to_string();
    let output_text = output.display().to_string();

    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"source": &source_text, "output": &output_text, "bogus": 1}),
            "Unknown loudness_normalizer field",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "action": "run"}),
            "Unknown loudness_normalizer action",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "profile": "custom"}),
            "the custom profile carries no target loudness",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "output_directory": root}),
            "both output and output_directory",
        ),
        (
            json!({"sources": [&source_text, &source_text], "report": root.join("r.json")}),
            "needs output_directory",
        ),
        (
            json!({"output": &output_text}),
            "the request carries no source",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "tolerance_lu": -1.0}),
            "tolerance_lu",
        ),
        (
            json!({"source": "sub/../quiet-programme.wav", "output": &output_text}),
            "'..' segments are not accepted",
        ),
        (
            json!({"source": &source_text, "output": "out/../strict.wav"}),
            "'..' segments are not accepted",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "dynamics_ratio": 0.5}),
            "dynamics_ratio",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "max_passes": 0}),
            "max_passes",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "oversample": 0}),
            "oversample",
        ),
        (
            json!({"source": &source_text, "output": &output_text, "format": "bogus"}),
            "format",
        ),
    ];
    for (request, needle) in cases {
        let body = request.to_string();
        let failure = cli_fails(&scratch.data(), &["--loudness-normalizer", &body], &[]);
        assert!(
            failure.contains(needle),
            "the request {body} must fail with {needle:?}: {failure}"
        );
    }

    // A missing source is a per-file failure, not a refused request: the
    // report names the missing file and the summary counts the failure.
    let missing = normalize(
        &scratch.data(),
        &json!({"source": root.join("missing.wav"), "output": &output_text}),
    );
    assert_eq!(
        missing["summary"],
        json!({"sources": 1, "written": 0, "failed": 1})
    );
    let error = missing["files"][0]["error"]
        .as_str()
        .expect("the per-file error");
    assert!(
        error.contains("No such file or directory"),
        "the missing source is named: {error}"
    );

    // A custom profile that names both targets is accepted.
    let custom = normalize(
        &scratch.data(),
        &json!({
            "source": &source_text,
            "output": root.join("custom.wav"),
            "profile": "custom",
            "target_lufs": -18.0,
            "ceiling_db": -2.0,
            "target_range_lu": 8.0,
        }),
    );
    assert_eq!(custom["profile"], json!("custom"));
    assert_eq!(custom["target_lufs"], json!(-18.0));
    assert_eq!(custom["summary"]["written"], json!(1));
}

#[test]
fn strip_metadata_clears_the_track_name() {
    let scratch = Scratch::new("metadata");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let tagged = root.join("tagged.flac");

    // The product's own converter writes the title into the FLAC comments.
    let convert = run_cli(
        &scratch.data(),
        &[
            "--convert",
            &source.display().to_string(),
            &tagged.display().to_string(),
            "--format",
            "flac",
            "--title",
            "Program One",
        ],
        &[],
    );
    assert!(
        convert.status.success(),
        "the fixture conversion succeeds: {}",
        combined(&convert)
    );
    let bytes = fs::read(&tagged).expect("the tagged FLAC exists");
    assert!(
        bytes.windows(11).any(|window| window == b"Program One"),
        "the tagged fixture carries its title"
    );

    // Keeping metadata carries the title into the delivery.
    let keep = normalize(
        &scratch.data(),
        &json!({"source": tagged, "output": root.join("kept.flac"), "strip_metadata": false}),
    );
    assert_eq!(keep["summary"]["written"], json!(1));
    let kept = fs::read(root.join("kept.flac")).expect("the kept output exists");
    assert!(
        kept.windows(11).any(|window| window == b"Program One"),
        "strip_metadata false carries the title through"
    );

    // The default strips it, so no encoder or descriptive string travels.
    let strip = normalize(
        &scratch.data(),
        &json!({"source": tagged, "output": root.join("stripped.flac")}),
    );
    assert_eq!(strip["summary"]["written"], json!(1));
    let stripped = fs::read(root.join("stripped.flac")).expect("the stripped output exists");
    assert!(
        !stripped.windows(11).any(|window| window == b"Program One"),
        "strip_metadata true removes the descriptive text"
    );
}

#[test]
fn the_served_surface_lists_and_runs_the_operation() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let source_text = source.display().to_string();
    let server = Server::start(&scratch.data());

    // The operation is in the served catalog with a strict closed schema
    // matching every runtime constraint.
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("the tool catalog")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("loudness_normalizer"))
        .unwrap_or_else(|| panic!("the loudness normalizer is served: {}", tools.len()));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(
        schema["properties"]["profile"]["enum"],
        json!(["ebu_r128", "atsc_a85", "custom"])
    );
    for path_key in ["source", "output", "output_directory", "report"] {
        assert_eq!(schema["properties"][path_key]["type"], json!("string"));
        assert_eq!(schema["properties"][path_key]["minLength"], json!(1));
    }
    assert_eq!(schema["properties"]["sources"]["type"], json!("array"));
    assert_eq!(
        schema["properties"]["sources"]["items"]["type"],
        json!("string")
    );
    for flag_key in [
        "downmix",
        "overwrite",
        "strip_metadata",
        "limit",
        "shape_range",
        "yolo",
    ] {
        assert_eq!(schema["properties"][flag_key]["type"], json!("boolean"));
    }
    assert_eq!(schema["properties"]["target_lufs"]["type"], json!("number"));
    assert!(schema["properties"]["target_lufs"].get("maximum").is_none());
    assert_eq!(schema["properties"]["ceiling_db"]["type"], json!("number"));
    assert!(schema["properties"]["ceiling_db"].get("maximum").is_none());
    assert_eq!(schema["properties"]["oversample"]["minimum"], json!(1));
    assert!(schema["properties"]["oversample"].get("maximum").is_none());
    assert_eq!(schema["properties"]["max_passes"]["minimum"], json!(1));
    assert!(schema["properties"]["max_passes"].get("maximum").is_none());
    assert_eq!(schema["properties"]["workers"]["minimum"], json!(0));
    assert!(schema["properties"]["workers"].get("maximum").is_none());
    assert_eq!(
        schema["properties"]["range_relative_gate_lu"]["minimum"],
        json!(0)
    );

    // A direct tools/call normalizes the file.
    let output = root.join("served.wav");
    let called = server.call(
        "loudness_normalizer",
        json!({"source": &source_text, "output": output}),
    );
    assert_eq!(called["isError"], json!(false), "{called}");
    let content = called["structuredContent"]
        .as_object()
        .expect("the structured content")
        .clone();
    assert_eq!(content["operation"], json!("loudness_normalizer"));
    assert_eq!(content["summary"]["written"], json!(1));
    let output_lufs = content["files"][0]["output_lufs"]
        .as_f64()
        .expect("the loudness");
    assert!(
        (output_lufs - -23.0).abs() <= 0.6,
        "the served run lands on the target, measured {output_lufs}"
    );
    assert!(output.is_file());

    // The wrapped input envelope works alongside the direct form.
    let envelope_output = root.join("served-envelope.wav");
    let envelope = server.call(
        "loudness_normalizer",
        json!({"input": format!(r#"{{"source":"{source_text}","output":"{}"}}"#, envelope_output.display())}),
    );
    assert_eq!(envelope["isError"], json!(false), "{envelope}");
    assert_eq!(
        envelope["structuredContent"]["summary"]["written"],
        json!(1)
    );
    assert!(envelope_output.is_file());

    // The direct JSON-RPC method works alongside tools/call.
    let direct_output = root.join("served-direct.wav");
    let direct = server.rpc(
        "loudness_normalizer",
        json!({"source": &source_text, "output": direct_output}),
    );
    assert_eq!(direct["operation"], json!("loudness_normalizer"));
    assert_eq!(direct["summary"]["written"], json!(1));

    // YOLO runs uncapped through the served surface, including high explicit worker counts.
    let yolo_output = root.join("served-yolo.wav");
    let yolo = server.call(
        "loudness_normalizer",
        json!({"source": &source_text, "output": yolo_output, "yolo": true, "workers": 1025}),
    );
    assert_eq!(yolo["isError"], json!(false), "{yolo}");
    assert_eq!(yolo["structuredContent"]["yolo"], json!(true));
    assert_eq!(yolo["structuredContent"]["resource_mode"], json!("yolo"));
    assert_eq!(
        yolo["structuredContent"]["software_caps_lifted"],
        json!(true)
    );
    assert_eq!(yolo["structuredContent"]["workers"], json!(1025));
    assert!(yolo_output.is_file());

    // Unknown and domain-invalid arguments are refused by strict validation.
    for bad_args in [
        json!({"source": &source_text, "output": root.join("bad1.wav"), "bogus": 1}),
        json!({"source": &source_text, "output": root.join("bad2.wav"), "tolerance_lu": -1.0}),
        json!({"source": &source_text, "output": root.join("bad3.wav"), "profile": "nope"}),
        json!({"source": &source_text, "output": root.join("bad4.wav"), "oversample": 0}),
    ] {
        let bad = server.call("loudness_normalizer", bad_args.clone());
        assert_eq!(
            bad["isError"],
            json!(true),
            "strict MCP validation must refuse {bad_args}: {bad}"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression tests for BS.1770-4 gating, YOLO uncapping, range shaping,
// batch format selection, and post-encode delivered measurement.
// ---------------------------------------------------------------------------

#[test]
fn variable_level_audio_matches_bs1770_oracle_and_audio_master_check() {
    let scratch = Scratch::new("variable-bs1770");
    let root = scratch.path();
    // Exact reproduction fixture: 6s 48 kHz stereo WAV, 3s at 0.4 then 3s 15 dB lower.
    let source = variable_level_wav(root, "variable-15db.wav", 0.4, 15.0);
    let output = root.join("variable-15db-norm.wav");

    let result = normalize(
        &scratch.data(),
        &json!({"source": &source, "output": &output, "profile": "ebu_r128"}),
    );
    assert_eq!(
        result["summary"],
        json!({"sources": 1, "written": 1, "failed": 0})
    );
    let file = &result["files"][0];
    let output_lufs = file["output_lufs"].as_f64().expect("output_lufs");
    assert!(
        (output_lufs - -23.0).abs() <= 0.5,
        "variable-level output_lufs must land on -23.0 LUFS: got {output_lufs}"
    );

    // Verify against independent BS.1770-4 meter on the written WAV.
    let (samples, channels, rate) = read_wav(&output);
    let independent = gated_integrated_lufs(&samples, channels, rate);
    assert!(
        (independent - output_lufs).abs() <= 0.15,
        "independent BS.1770-4 meter {independent} must match output_lufs {output_lufs}"
    );
    assert!(
        (independent - -23.0).abs() <= 0.5,
        "independent BS.1770-4 meter {independent} must land on -23.0 LUFS"
    );

    // Verify against the product's own --audio-master-check meter.
    let check = cli_ok(
        &scratch.data(),
        &["--audio-master-check", &output.display().to_string()],
        &[],
    );
    let master_lufs = check["loudness"]["integrated"]
        .as_f64()
        .unwrap_or_else(|| panic!("--audio-master-check missing loudness.integrated: {check}"));
    assert!(
        (master_lufs - -23.0).abs() <= 0.5,
        "--audio-master-check measured {master_lufs} LUFS, expected -23.0 +/- 0.5"
    );
    assert!(
        (master_lufs - output_lufs).abs() <= 0.2,
        "--audio-master-check {master_lufs} must match normalizer output_lufs {output_lufs}"
    );
}

#[test]
fn yolo_activates_uncapped_resources_and_accepts_high_operational_values() {
    let scratch = Scratch::new("yolo-uncapped");
    let root = scratch.path();
    let first = quiet_programme_wav(root);
    let second = root.join("quiet-two.wav");
    write_wav(
        &second,
        &stereo_programme(0.03, 1_000.0, 0.015, 250.0),
        2,
        RATE,
    );
    let dir_std = root.join("std-out");
    let dir_yolo = root.join("yolo-out");
    fs::create_dir_all(&dir_std).unwrap();
    fs::create_dir_all(&dir_yolo).unwrap();

    let std_run = normalize(
        &scratch.data(),
        &json!({
            "sources": [&first, &second],
            "output_directory": &dir_std,
            "yolo": false,
        }),
    );
    assert_eq!(std_run["resource_mode"], json!("standard"));
    assert_eq!(std_run["yolo"], json!(false));
    assert_eq!(std_run["software_caps_lifted"], json!(false));
    assert_eq!(std_run["summary"]["written"], json!(2));

    let yolo_run = normalize(
        &scratch.data(),
        &json!({
            "sources": [&first, &second],
            "output_directory": &dir_yolo,
            "yolo": true,
        }),
    );
    assert_eq!(yolo_run["resource_mode"], json!("yolo"));
    assert_eq!(yolo_run["yolo"], json!(true));
    assert_eq!(yolo_run["software_caps_lifted"], json!(true));
    assert!(yolo_run["memory_ceiling_bytes"].is_null());
    assert_eq!(yolo_run["workers"], yolo_run["cpu_cores"]);
    assert!(
        yolo_run["workers"].as_u64().unwrap() >= std_run["workers"].as_u64().unwrap(),
        "YOLO must allocate at least as many workers as Standard mode"
    );
    assert_eq!(yolo_run["summary"]["written"], json!(2));

    // CLI request with yolo:true, workers:1025 and values above old caps must succeed.
    let uncapped_out = root.join("uncapped.wav");
    let uncapped = normalize(
        &scratch.data(),
        &json!({
            "source": &first,
            "output": &uncapped_out,
            "yolo": true,
            "workers": 1025,
            "max_passes": 80,
            "oversample": 8,
        }),
    );
    assert_eq!(uncapped["summary"]["written"], json!(1));
    assert_eq!(uncapped["workers"], json!(1025));
    assert_eq!(uncapped["requested_workers"], json!(1025));
    assert_eq!(uncapped["software_caps_lifted"], json!(true));
    assert!(uncapped_out.is_file());
}

#[test]
fn range_shaping_reduces_lra_chronologically_and_respects_dynamics_ratio() {
    let scratch = Scratch::new("range-shaping");
    let root = scratch.path();
    let source = variable_level_wav(root, "variable-range.wav", 0.4, 15.0);
    let out_r1 = root.join("shaped-r1.wav");
    let out_r2 = root.join("shaped-r2.wav");
    let out_r100 = root.join("shaped-r100.wav");

    let run = |out: &Path, ratio: f64| -> Value {
        normalize(
            &scratch.data(),
            &json!({
                "source": &source,
                "output": out,
                "profile": "ebu_r128",
                "target_range_lu": 2.0,
                "shape_range": true,
                "dynamics_ratio": ratio,
            }),
        )
    };

    let r1 = run(&out_r1, 1.0);
    let r2 = run(&out_r2, 2.0);
    let r100 = run(&out_r100, 100.0);

    let before_lra = r1["files"][0]["range_before_lu"]
        .as_f64()
        .expect("range_before_lu");
    let lra_r1 = r1["files"][0]["range_after_lu"]
        .as_f64()
        .expect("range_after_lu r1");
    let lra_r2 = r2["files"][0]["range_after_lu"]
        .as_f64()
        .expect("range_after_lu r2");
    let lra_r100 = r100["files"][0]["range_after_lu"]
        .as_f64()
        .expect("range_after_lu r100");

    assert!(
        before_lra > 6.0,
        "fixture should carry wide LRA: {before_lra}"
    );
    assert!(
        (lra_r1 - before_lra).abs() <= 0.25,
        "dynamics_ratio=1 should not compress range: before={before_lra}, r1={lra_r1}"
    );
    assert!(
        lra_r2 < before_lra - 1.5,
        "dynamics_ratio=2 must reduce LRA: before={before_lra}, r2={lra_r2}"
    );
    assert!(
        lra_r100 < lra_r2 - 1.0 && lra_r100 <= 2.5,
        "dynamics_ratio=100 must compress LRA further toward 2 LU: r2={lra_r2}, r100={lra_r100}"
    );
    assert_eq!(r100["files"][0]["range_ratio"], json!(100.0));

    // Written files for dynamics_ratio=1 vs 100 must differ, and independent
    // EBU Tech 3342 measurement must confirm the range reduction and target loudness.
    assert_ne!(fs::read(&out_r1).unwrap(), fs::read(&out_r100).unwrap());
    let (s100, ch100, rate100) = read_wav(&out_r100);
    let indep_lra = ebu_tech_3342_lra(&s100, ch100, rate100);
    assert!(
        indep_lra < before_lra - 4.0 && indep_lra <= 2.5,
        "independent EBU Tech 3342 LRA must confirm reduction: {indep_lra} (before {before_lra})"
    );
    let indep_lufs = gated_integrated_lufs(&s100, ch100, rate100);
    assert!(
        (indep_lufs - -23.0).abs() <= 0.6,
        "range-shaped delivery must still hit -23.0 LUFS: {indep_lufs}"
    );
}

#[test]
fn batch_output_format_uses_requested_format_extension() {
    let scratch = Scratch::new("batch-flac");
    let root = scratch.path();
    let first = root.join("track_a.wav");
    let second = root.join("track_b.wav");
    write_wav(
        &first,
        &stereo_programme(0.03, 1_000.0, 0.015, 250.0),
        2,
        RATE,
    );
    write_wav(
        &second,
        &stereo_programme(0.02, 1_000.0, 0.01, 250.0),
        2,
        RATE,
    );
    let out_dir = root.join("flac-out");
    fs::create_dir_all(&out_dir).unwrap();

    let result = normalize(
        &scratch.data(),
        &json!({
            "sources": [&first, &second],
            "output_directory": &out_dir,
            "format": "flac",
        }),
    );
    assert_eq!(
        result["summary"],
        json!({"sources": 2, "written": 2, "failed": 0})
    );
    for stem in ["track_a", "track_b"] {
        let flac_path = out_dir.join(format!("{stem}.flac"));
        assert!(
            flac_path.is_file(),
            "{} must be written",
            flac_path.display()
        );
        let magic = fs::read(&flac_path).unwrap();
        assert_eq!(&magic[..4], b"fLaC", "written file must be real FLAC");
    }
    for file in result["files"].as_array().unwrap() {
        assert!(file["output"].as_str().unwrap().ends_with(".flac"));
        let lufs = file["output_lufs"].as_f64().unwrap();
        assert!(
            (lufs - -23.0).abs() <= 0.6,
            "FLAC batch output_lufs: {lufs}"
        );
    }
}

#[test]
fn lossy_output_after_metrics_are_measured_from_encoded_delivery() {
    let scratch = Scratch::new("lossy-after");
    let root = scratch.path();
    let source = variable_level_wav(root, "lossy-src.wav", 0.35, 10.0);
    let output = root.join("delivered.mp3");

    let result = normalize(
        &scratch.data(),
        &json!({
            "source": &source,
            "output": &output,
            "format": "mp3",
            "bitrate_kbps": 128,
            "profile": "ebu_r128",
        }),
    );
    assert_eq!(
        result["summary"],
        json!({"sources": 1, "written": 1, "failed": 0})
    );
    assert!(output.is_file());
    let file = &result["files"][0];
    let reported_lufs = file["output_lufs"].as_f64().expect("reported output_lufs");

    // Re-measure the actual written MP3 with --audio-master-check and confirm
    // the normalizer's after metrics match the decoded encoded file (loudness,
    // true peak, and post-encode duration including codec frame padding).
    let check = cli_ok(
        &scratch.data(),
        &["--audio-master-check", &output.display().to_string()],
        &[],
    );
    let master_lufs = check["loudness"]["integrated"]
        .as_f64()
        .unwrap_or_else(|| panic!("--audio-master-check missing loudness.integrated: {check}"));
    assert!(
        (reported_lufs - master_lufs).abs() <= 0.25,
        "lossy output_lufs ({reported_lufs}) must match decoded MP3 measurement ({master_lufs})"
    );
    let reported_tp = file["true_peak_after_dbtp"]
        .as_f64()
        .expect("true_peak_after_dbtp");
    let master_tp = check["loudness"]["max_true_peak"]
        .as_f64()
        .unwrap_or_else(|| panic!("--audio-master-check missing loudness.max_true_peak: {check}"));
    assert!(
        (reported_tp - master_tp).abs() <= 0.35,
        "lossy true_peak_after_dbtp ({reported_tp}) must match decoded MP3 true peak ({master_tp})"
    );
    let reported_after_seconds = file["after"]["seconds"].as_f64().unwrap();
    let master_seconds = check["seconds"].as_f64().unwrap();
    assert!(
        (reported_after_seconds - master_seconds).abs() < 1e-3,
        "after.seconds ({reported_after_seconds}) must match decoded MP3 duration ({master_seconds})"
    );
}

#[test]
fn overwrite_rejection_preserves_existing_destination_intact() {
    let scratch = Scratch::new("overwrite-preserve");
    let root = scratch.path();
    let source = quiet_programme_wav(root);

    // Valid existing WAV destination.
    let preserve_wav = root.join("preserve.wav");
    write_wav(
        &preserve_wav,
        &stereo_programme(0.18, 440.0, 0.05, 880.0),
        2,
        RATE,
    );
    let original_wav_bytes = fs::read(&preserve_wav).expect("existing WAV reads");

    // Exact audit reproduction: format=mp3 against .wav output with overwrite=true
    // must report the per-file error and preserve the existing file byte-for-byte.
    let mismatch = normalize(
        &scratch.data(),
        &json!({
            "source": &source,
            "output": &preserve_wav,
            "format": "mp3",
            "overwrite": true,
        }),
    );
    assert_eq!(
        mismatch["summary"],
        json!({"sources": 1, "written": 0, "failed": 1})
    );
    let err = mismatch["files"][0]["error"]
        .as_str()
        .expect("format mismatch error");
    assert!(
        err.contains("does not match output extension"),
        "unexpected mismatch error: {err}"
    );
    assert!(
        preserve_wav.is_file(),
        "rejected overwrite must not delete existing {}",
        preserve_wav.display()
    );
    assert_eq!(
        fs::read(&preserve_wav).unwrap(),
        original_wav_bytes,
        "rejected overwrite must leave existing destination bytes intact"
    );

    // A later-stage write_media failure (invalid MP3 bitrate) with overwrite=true
    // must also preserve an existing MP3 destination intact.
    let preserve_mp3 = root.join("preserve.mp3");
    let seed = normalize(
        &scratch.data(),
        &json!({
            "source": &source,
            "output": &preserve_mp3,
            "format": "mp3",
            "bitrate_kbps": 128,
        }),
    );
    assert_eq!(seed["summary"]["written"], json!(1));
    let original_mp3_bytes = fs::read(&preserve_mp3).expect("existing MP3 reads");

    let bad_bitrate = normalize(
        &scratch.data(),
        &json!({
            "source": &source,
            "output": &preserve_mp3,
            "format": "mp3",
            "bitrate_kbps": 5,
            "overwrite": true,
        }),
    );
    assert_eq!(
        bad_bitrate["summary"],
        json!({"sources": 1, "written": 0, "failed": 1})
    );
    let br_err = bad_bitrate["files"][0]["error"]
        .as_str()
        .expect("bitrate error");
    assert!(
        br_err.contains("bitrate_kbps"),
        "unexpected error: {br_err}"
    );
    assert_eq!(
        fs::read(&preserve_mp3).unwrap(),
        original_mp3_bytes,
        "rejected bitrate overwrite must preserve existing MP3 bytes"
    );

    // Valid overwrite replaces the destination atomically with normalized audio.
    let valid_overwrite = normalize(
        &scratch.data(),
        &json!({
            "source": &source,
            "output": &preserve_wav,
            "format": "wav",
            "overwrite": true,
        }),
    );
    assert_eq!(
        valid_overwrite["summary"],
        json!({"sources": 1, "written": 1, "failed": 0})
    );
    let (samples, ch, rate) = read_wav(&preserve_wav);
    let lufs = gated_integrated_lufs(&samples, ch, rate);
    assert!(
        (lufs - -23.0).abs() <= 0.5,
        "valid overwrite must write normalized audio: got {lufs}"
    );

    // No stray staging files left behind.
    let stray: Vec<_> = fs::read_dir(root)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".loudness-stage-")
        })
        .collect();
    assert!(stray.is_empty(), "stray staging files found: {stray:?}");
}

#[test]
fn oversized_bitrate_kbps_is_rejected_without_wrapping() {
    let scratch = Scratch::new("bitrate-overflow");
    let root = scratch.path();
    let source = quiet_programme_wav(root);
    let out_mp3 = root.join("overflow.mp3");

    // Exact audit reproduction: 2^32 + 128 must be refused instead of wrapping to 128.
    let req = json!({
        "source": &source,
        "output": &out_mp3,
        "format": "mp3",
        "bitrate_kbps": 4_294_967_424u64,
    })
    .to_string();
    let failure = cli_fails(&scratch.data(), &["--loudness-normalizer", &req], &[]);
    assert!(
        failure.contains("bitrate_kbps"),
        "overflow bitrate_kbps must fail explicitly: {failure}"
    );
    assert!(
        !out_mp3.exists(),
        "rejected overflow bitrate_kbps must not write {}",
        out_mp3.display()
    );

    // Saved settings must also reject overflowing bitrate_kbps.
    let settings_failure = cli_fails(
        &scratch.data(),
        &[
            "--settings-set",
            r#"loudness_normalizer={"bitrate_kbps":4294967424}"#,
        ],
        &[],
    );
    assert!(
        settings_failure.contains("bitrate_kbps"),
        "saved overflow bitrate_kbps must fail: {settings_failure}"
    );

    // Served MCP surface schema must bound bitrate_kbps to u32::MAX and refuse overflow.
    let server = Server::start(&scratch.data());
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("tools list")
        .clone();
    let tool = tools
        .iter()
        .find(|t| t["name"] == json!("loudness_normalizer"))
        .expect("loudness_normalizer tool");
    assert_eq!(
        tool["inputSchema"]["properties"]["bitrate_kbps"]["maximum"],
        json!(u32::MAX)
    );
    let bad_call = server.call(
        "loudness_normalizer",
        json!({
            "source": &source,
            "output": &out_mp3,
            "format": "mp3",
            "bitrate_kbps": 4_294_967_424u64,
        }),
    );
    assert_eq!(bad_call["isError"], json!(true), "{bad_call}");
    assert!(!out_mp3.exists());
}

#[test]
fn standard_memory_budget_enforces_pre_read_and_aggregate_batch_while_yolo_lifts_caps() {
    let scratch = Scratch::new("memory-budget-r16");
    let root = scratch.path();
    let data = scratch.data();

    let mut sources = Vec::new();
    for idx in 0..4 {
        let p = root.join(format!("prog_{idx}.wav"));
        write_wav(
            &p,
            &stereo_programme(0.03 + 0.005 * idx as f64, 1_000.0, 0.015, 250.0),
            2,
            RATE,
        );
        sources.push(p);
    }

    // 6s stereo 48 kHz WAV = 576,000 samples -> ~23.0 MB working set per file.
    // 1. Set Standard ceiling to 8 MB: single file must be refused BEFORE reading.
    let set_tight = cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=8000000"],
        &[],
    );
    assert_eq!(set_tight["value"], json!(8_000_000));

    let refused_out = root.join("refused-tight.wav");
    let tight = normalize(
        &data,
        &json!({
            "source": &sources[0],
            "output": &refused_out,
        }),
    );
    assert_eq!(
        tight["summary"],
        json!({"sources": 1, "written": 0, "failed": 1})
    );
    let err = tight["files"][0]["error"]
        .as_str()
        .expect("memory budget error");
    assert!(
        err.contains("memory budget"),
        "tight ceiling must return truthful memory budget error: {err}"
    );
    assert!(!refused_out.exists());

    // 2. Same 8 MB Standard ceiling with yolo:true must lift software budget caps and succeed.
    let yolo_out = root.join("yolo-uncapped-tight.wav");
    let yolo = normalize(
        &data,
        &json!({
            "source": &sources[0],
            "output": &yolo_out,
            "yolo": true,
        }),
    );
    assert_eq!(
        yolo["summary"],
        json!({"sources": 1, "written": 1, "failed": 0})
    );
    assert_eq!(yolo["software_caps_lifted"], json!(true));
    assert!(yolo["memory_ceiling_bytes"].is_null());
    assert!(yolo_out.is_file());
    let (ys, ych, yrate) = read_wav(&yolo_out);
    assert!((gated_integrated_lufs(&ys, ych, yrate) - -23.0).abs() <= 0.5);

    // 3. Set Standard ceiling to 28 MB (fits 1 file ~23 MB, NOT 4 concurrent ~92 MB).
    // Running all 4 files with workers:4 must coordinate aggregate memory cleanly
    // and write all 4 valid normalized files without exceeding the ceiling.
    let set_batch = cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=28000000"],
        &[],
    );
    assert_eq!(set_batch["value"], json!(28_000_000));

    let batch_dir = root.join("batch-bounded");
    fs::create_dir_all(&batch_dir).unwrap();
    let batch = normalize(
        &data,
        &json!({
            "sources": &sources,
            "output_directory": &batch_dir,
            "workers": 4,
        }),
    );
    assert_eq!(
        batch["summary"],
        json!({"sources": 4, "written": 4, "failed": 0}),
        "aggregate-bounded batch must succeed cleanly: {batch}"
    );
    assert_eq!(batch["resource_mode"], json!("standard"));
    assert_eq!(batch["memory_ceiling_bytes"], json!(28_000_000));
    for idx in 0..4 {
        let out = batch_dir.join(format!("prog_{idx}.wav"));
        assert!(out.is_file(), "{} must be written", out.display());
        let (s, ch, rate) = read_wav(&out);
        let lufs = gated_integrated_lufs(&s, ch, rate);
        assert!(
            (lufs - -23.0).abs() <= 0.5,
            "prog_{idx} must land on -23 LUFS: {lufs}"
        );
    }

    // 4. Verify budget status remains healthy in Standard mode after failures and batch.
    let status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(status["mode"], json!("Standard"));
}

#[test]
fn batch_cross_index_source_output_collision_refuses_without_modifying_sources() {
    let scratch = Scratch::new("batch-cross-index-collision");
    let root = scratch.path();
    let a_wav = root.join("a.wav");
    let a_norm_wav = root.join("a_norm.wav");

    // Exact audit reproduction fixtures: 6s PCM16 stereo 48 kHz WAVs with
    // distinct tones so any overwrite would be immediately visible.
    write_wav(&a_wav, &stereo_programme(0.035, 440.0, 0.0, 250.0), 2, RATE);
    write_wav(
        &a_norm_wav,
        &stereo_programme(0.22, 1_500.0, 0.0, 250.0),
        2,
        RATE,
    );
    let original_a_bytes = fs::read(&a_wav).expect("a.wav reads");
    let original_a_norm_bytes = fs::read(&a_norm_wav).expect("a_norm.wav reads");
    let would_be_second = root.join("a_norm_norm.wav");

    // Forward order with overwrite=true and workers=1: outputs[0] == sources[1].
    let req_forward = json!({
        "sources": [&a_wav, &a_norm_wav],
        "output_directory": root,
        "name_template": "{name}_norm",
        "format": "wav",
        "overwrite": true,
        "workers": 1,
    })
    .to_string();
    let forward_err = cli_fails(
        &scratch.data(),
        &["--loudness-normalizer", &req_forward],
        &[],
    );
    assert!(
        forward_err.contains("collides with batch source"),
        "cross-index batch collision must be refused explicitly: {forward_err}"
    );
    assert_eq!(
        fs::read(&a_wav).unwrap(),
        original_a_bytes,
        "a.wav must remain byte-for-byte untouched"
    );
    assert_eq!(
        fs::read(&a_norm_wav).unwrap(),
        original_a_norm_bytes,
        "a_norm.wav must NEVER be overwritten by a.wav's output"
    );
    assert!(
        !would_be_second.exists(),
        "collision must be refused before writing any output in the batch"
    );

    // Reversed order with overwrite=true and multiple workers: outputs[1] == sources[0].
    let req_reverse = json!({
        "sources": [&a_norm_wav, &a_wav],
        "output_directory": root,
        "name_template": "{name}_norm",
        "format": "wav",
        "overwrite": true,
        "workers": 2,
    })
    .to_string();
    let reverse_err = cli_fails(
        &scratch.data(),
        &["--loudness-normalizer", &req_reverse],
        &[],
    );
    assert!(
        reverse_err.contains("collides with batch source"),
        "reversed cross-index batch collision must be refused explicitly: {reverse_err}"
    );
    assert_eq!(fs::read(&a_wav).unwrap(), original_a_bytes);
    assert_eq!(fs::read(&a_norm_wav).unwrap(), original_a_norm_bytes);
    assert!(!would_be_second.exists());

    // Served MCP surface must also refuse the collision and leave sources intact.
    let server = Server::start(&scratch.data());
    let served = server.call(
        "loudness_normalizer",
        json!({
            "sources": [a_wav.display().to_string(), a_norm_wav.display().to_string()],
            "output_directory": root.display().to_string(),
            "name_template": "{name}_norm",
            "format": "wav",
            "overwrite": true,
        }),
    );
    assert_eq!(served["isError"], json!(true), "{served}");
    assert_eq!(fs::read(&a_norm_wav).unwrap(), original_a_norm_bytes);
    assert!(!would_be_second.exists());
}

#[test]
fn lossy_deliveries_enforce_requested_true_peak_ceiling_across_formats() {
    let scratch = Scratch::new("lossy-true-peak-ceiling");
    let root = scratch.path();
    let data = scratch.data();

    // Exact audit reproduction fixture: 6s PCM16 stereo 48 kHz two-tone
    // (1000 Hz @ 0.52 + 250 Hz @ 0.47) normalized hot against -0.5 dBTP ceiling.
    let source = hot_programme_wav(root);
    let ceiling_db = -0.5f64;

    let cases: &[(&str, u32)] = &[
        ("mp3", 32),
        ("mp3", 128),
        ("mp2", 128),
        ("aac", 96),
        ("m4a", 96),
        ("ac3", 128),
        ("ogg", 96),
        ("opus", 64),
    ];

    for &(fmt, bitrate) in cases {
        let output = root.join(format!("hot-{fmt}-{bitrate}.{fmt}"));
        let result = normalize(
            &data,
            &json!({
                "source": &source,
                "output": &output,
                "profile": "custom",
                "target_lufs": -1.0,
                "ceiling_db": ceiling_db,
                "format": fmt,
                "bitrate_kbps": bitrate,
            }),
        );
        assert_eq!(
            result["summary"],
            json!({"sources": 1, "written": 1, "failed": 0}),
            "{fmt}@{bitrate} must succeed within ceiling: {result}"
        );
        assert!(output.is_file(), "{} must be published", output.display());

        let file = &result["files"][0];
        let reported_tp = file["true_peak_after_dbtp"]
            .as_f64()
            .unwrap_or_else(|| panic!("{fmt}@{bitrate} missing true_peak_after_dbtp: {file}"));
        assert!(
            reported_tp <= ceiling_db,
            "{fmt}@{bitrate}: reported true_peak_after_dbtp ({reported_tp}) exceeded ceiling ({ceiling_db})"
        );

        // Independently verify the published lossy file on disk with --audio-master-check.
        let check = cli_ok(
            &data,
            &["--audio-master-check", &output.display().to_string()],
            &[],
        );
        let master_tp = check["loudness"]["max_true_peak"]
            .as_f64()
            .unwrap_or_else(|| {
                panic!("{fmt}@{bitrate} --audio-master-check missing max_true_peak: {check}")
            });
        assert!(
            master_tp <= ceiling_db,
            "{fmt}@{bitrate}: --audio-master-check max_true_peak ({master_tp}) exceeded ceiling ({ceiling_db})"
        );
    }

    // No stray temporary staging files remain in the output directory.
    let stray: Vec<_> = fs::read_dir(root)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".loudness-stage-")
        })
        .collect();
    assert!(
        stray.is_empty(),
        "stray staging files left behind: {stray:?}"
    );
}
