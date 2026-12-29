//! End-to-end coverage of the Room Acoustics & Reverb operation: the
//! compiled binary's command line against generated fixture audio, the
//! saved-settings merge, the strict request contract, and the served MCP
//! surface. Every claim here is measured from the shipped binary; the
//! fixtures are synthesized in this file so the suite needs no media assets,
//! and every delivery is re-measured with an independent implementation of
//! the published room figures: the envelope of the wet signal is measured
//! again here and its reverberation time is compared against the figure the
//! operation reported.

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

/// The length of the programme the fixtures carry.
const PROGRAMME_SECONDS: usize = 1;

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
            .join("audio-reverb-scratch")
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

/// A stereo programme: a short two-tone burst that falls silent, so the
/// reverb tail is the only thing left standing at the end of the file.
fn stereo_programme() -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let envelope = if time < 0.2 { 1.0 } else { 0.0 };
        let value = envelope
            * (0.4 * (std::f64::consts::TAU * 1_000.0 * time).sin()
                + 0.2 * (std::f64::consts::TAU * 250.0 * time).sin());
        let sample = (value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        samples.push(sample);
        samples.push(sample);
    }
    samples
}

/// A programme that sounds all the way through, used to prove the
/// convolution engine rings on past the end of the material.
fn sustained_programme() -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let value = 0.4 * (std::f64::consts::TAU * 440.0 * time).sin()
            + 0.2 * (std::f64::consts::TAU * 220.0 * time).sin();
        let sample = (value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        samples.push(sample);
        samples.push(sample);
    }
    samples
}

/// A mono programme, used to prove the engine keeps a mono track in mono.
fn mono_programme() -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let mut samples = Vec::with_capacity(frames);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let envelope = if time < 0.2 { 1.0 } else { 0.0 };
        let value = envelope * (0.4 * (std::f64::consts::TAU * 997.0 * time).sin());
        samples.push((value * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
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

/// The programme the reverb runs against.
fn programme_wav(root: &Path) -> PathBuf {
    let path = root.join("programme.wav");
    write_wav(&path, &stereo_programme(), 2, RATE);
    path
}

/// A second programme, used to prove a batch writes one delivery per source.
fn second_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("second.wav");
    write_wav(&path, &stereo_programme(), 2, RATE);
    path
}

/// A mono programme, used to prove the engine keeps a mono track in mono.
fn mono_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("mono.wav");
    write_wav(&path, &mono_programme(), 1, RATE);
    path
}

/// A programme that sounds all the way through, used to prove the
/// convolution engine rings on past the end of the material.
fn sustained_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("sustained.wav");
    write_wav(&path, &sustained_programme(), 2, RATE);
    path
}

/// An impulse response: a decaying noise burst, the shape a real room
/// response has.
fn impulse_response_wav(root: &Path, frames: usize) -> PathBuf {
    let path = root.join("impulse.wav");
    let mut samples = Vec::with_capacity(frames);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    for index in 0..frames {
        // A small deterministic generator, so the fixture never differs
        // between runs.
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let noise = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        let decay = (-(index as f64) / (frames as f64 / 6.0)).exp();
        samples.push(
            (noise * decay * 20_000.0)
                .round()
                .clamp(-32_768.0, 32_767.0) as i16,
        );
    }
    write_wav(&path, &samples, 1, RATE);
    path
}

// ---------------------------------------------------------------------------
// The independent measurement of the delivered file.
// ---------------------------------------------------------------------------

/// A decoded WAV file.
struct Wav {
    samples: Vec<f32>,
    channels: u16,
    rate: u32,
}

/// Read a WAV file, whatever the sample format it carries.
fn read_wav(path: &Path) -> Wav {
    let bytes = fs::read(path).expect("the WAV file is read");
    assert!(bytes.len() > 44, "the WAV file carries a header");
    assert_eq!(&bytes[0..4], b"RIFF", "the WAV file is a RIFF");
    assert_eq!(&bytes[8..12], b"WAVE", "the WAV file is a wave");
    let mut offset = 12usize;
    let mut format = 0u16;
    let mut channels = 0u16;
    let mut rate = 0u32;
    let mut bits = 0u16;
    let mut data: Option<(usize, usize)> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body = offset + 8;
        if id == b"fmt " {
            format = u16::from_le_bytes([bytes[body], bytes[body + 1]]);
            channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
            rate = u32::from_le_bytes([
                bytes[body + 4],
                bytes[body + 5],
                bytes[body + 6],
                bytes[body + 7],
            ]);
            bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
        } else if id == b"data" {
            data = Some((body, size));
        }
        offset = body + size + (size & 1);
    }
    let (start, size) = data.expect("the WAV file carries a data chunk");
    let samples = match (format, bits) {
        (1, 16) => bytes[start..start + size]
            .chunks_exact(2)
            .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0)
            .collect(),
        (3, 32) => bytes[start..start + size]
            .chunks_exact(4)
            .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
            .collect(),
        (1, 32) => bytes[start..start + size]
            .chunks_exact(4)
            .map(|quad| {
                i32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]) as f32 / 2_147_483_648.0
            })
            .collect(),
        other => panic!("the WAV file carries an unexpected format {other:?}"),
    };
    Wav {
        samples,
        channels,
        rate,
    }
}

/// The peak of a decoded file, in decibels below full scale.
fn peak_dbfs(wav: &Wav) -> f64 {
    let peak = wav
        .samples
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs())) as f64;
    if peak <= 0.0 {
        return -120.0;
    }
    20.0 * peak.log10()
}

/// The reverberation time of a decoded file, measured from its envelope.
///
/// The envelope is read over twenty-millisecond windows. The loudest window
/// is the reference, and the measurement finds the moment the envelope has
/// fallen sixty decibels below it. The crossing is interpolated between the
/// two windows that straddle it.
fn measure_rt60(wav: &Wav) -> Option<f64> {
    let channels = usize::from(wav.channels);
    let frames = wav.samples.len() / channels.max(1);
    let window = (0.02 * f64::from(wav.rate)).round() as usize;
    if window == 0 || frames < window * 4 {
        return None;
    }
    let windows = frames / window;
    let mut envelope = Vec::with_capacity(windows);
    for index in 0..windows {
        let mut sum = 0.0f64;
        for frame in index * window..(index + 1) * window {
            for channel in 0..channels {
                let value = wav.samples[frame * channels + channel] as f64;
                sum += value * value;
            }
        }
        envelope.push((sum / (window * channels) as f64).sqrt());
    }
    let loudest = envelope.iter().cloned().fold(0.0f64, f64::max);
    if loudest <= 0.0 {
        return None;
    }
    let floor = loudest * 10f64.powf(-60.0 / 20.0);
    let peak_index = envelope
        .iter()
        .position(|value| *value >= loudest)
        .unwrap_or(0);
    let mut last = None;
    for (index, value) in envelope.iter().enumerate().skip(peak_index) {
        if *value >= floor {
            last = Some(index);
        }
    }
    let last = last?;
    let window_seconds = window as f64 / f64::from(wav.rate);
    let crossing = if last + 1 < envelope.len() {
        let above = envelope[last];
        let below = envelope[last + 1];
        if above > below && below < floor {
            let fraction = (above - floor) / (above - below);
            (last as f64 + fraction) * window_seconds
        } else {
            (last as f64 + 1.0) * window_seconds
        }
    } else {
        (last as f64 + 1.0) * window_seconds
    };
    let peak_time = (peak_index as f64 + 0.5) * window_seconds;
    let measured = crossing - peak_time;
    if measured > 0.0 {
        Some(measured)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 2] {
    [
        "DISC_LIBRARY_AUDIO_REVERB",
        "DISC_LIBRARY_AUDIO_REVERB_ROOM",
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

/// Run one reverb request and return the operation result.
fn reverb(data: &Path, request: &Value) -> Value {
    let body = request.to_string();
    cli_ok(data, &["--audio-reverb", &body], &[])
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

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn a_room_is_applied_to_a_programme() {
    let scratch = Scratch::new("room");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("room.wav");
    let report = root.join("room.json");

    let result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "report": report,
            "room": "hall",
            "decay_s": 1.2,
            "damping": 0.0,
            "mix": 1.0,
            "predelay_ms": 0.0,
        }),
    );

    assert_eq!(result["processed"], json!(1));
    assert_eq!(result["engine"], json!("algorithmic"));
    assert_eq!(result["room"], json!("hall"));
    let files = result["files"].as_array().expect("one file entry");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file["source"], json!(source.display().to_string()));
    assert_eq!(file["output"], json!(output.display().to_string()));

    let report_body = &file["report"];
    assert_eq!(report_body["engine"], json!("algorithmic"));
    assert_eq!(report_body["room"], json!("hall"));
    assert_eq!(report_body["decay_s"], json!(1.2));
    assert_eq!(report_body["damping"], json!(0.0));
    assert_eq!(report_body["channels"], json!(2));
    assert_eq!(report_body["sample_rate"], json!(RATE));
    assert_eq!(
        report_body["input_frames"],
        json!(PROGRAMME_SECONDS * RATE as usize)
    );
    assert!(
        report_body["output_frames"]
            .as_u64()
            .expect("the output frames")
            > report_body["input_frames"]
                .as_u64()
                .expect("the input frames"),
        "the room adds a tail to the programme"
    );

    // The delivery exists and carries the tail the room promised.
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 2);
    assert_eq!(delivered.rate, RATE);
    assert_eq!(
        delivered.samples.len() / 2,
        report_body["output_frames"]
            .as_u64()
            .expect("the output frames") as usize,
        "the delivery is as long as the report says"
    );

    // The independent measurement of the delivered file agrees with the
    // figure the operation reported.
    let reported = report_body["measured_rt60_s"]
        .as_f64()
        .expect("a measured decay");
    let independent = measure_rt60(&delivered).expect("an independent measurement");
    assert!(
        (independent - reported).abs() <= 0.25 * reported + 0.1,
        "the independent measurement {independent} must agree with the reported {reported}"
    );
    assert!(
        (independent - 1.2).abs() <= 0.3,
        "the room decays in {independent} seconds against the requested 1.2"
    );

    // The written report is the same document the operation returned.
    let text = fs::read_to_string(&report).expect("the report is written");
    let written: Value = serde_json::from_str(&text).expect("the report is JSON");
    assert_eq!(written["processed"], json!(1));
    assert_eq!(written["room"], json!("hall"));
    assert_eq!(
        written["files"][0]["report"]["measured_rt60_s"],
        report_body["measured_rt60_s"]
    );
}

#[test]
fn damping_shortens_the_decay_the_room_delivers() {
    let scratch = Scratch::new("damping");
    let root = scratch.path();
    let source = programme_wav(root);

    let open = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("open.wav"),
            "decay_s": 1.0,
            "damping": 0.0,
            "mix": 1.0,
        }),
    );
    let damped = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("damped.wav"),
            "decay_s": 1.0,
            "damping": 0.9,
            "mix": 1.0,
        }),
    );

    let open_decay = open["files"][0]["report"]["measured_rt60_s"]
        .as_f64()
        .expect("the open room decays");
    let damped_decay = damped["files"][0]["report"]["measured_rt60_s"]
        .as_f64()
        .expect("the damped room decays");
    assert!(
        damped_decay < open_decay,
        "the damped room decays in {damped_decay} seconds against {open_decay}"
    );

    // The independent measurement of the two deliveries agrees.
    let open_measured = measure_rt60(&read_wav(&root.join("open.wav"))).expect("a measurement");
    let damped_measured = measure_rt60(&read_wav(&root.join("damped.wav"))).expect("a measurement");
    assert!(
        damped_measured < open_measured,
        "the damped delivery decays in {damped_measured} seconds against {open_measured}"
    );
}

#[test]
fn the_mix_control_trades_the_dry_against_the_wet() {
    let scratch = Scratch::new("mix");
    let root = scratch.path();
    let source = programme_wav(root);

    // A dry mix leaves the programme alone.
    let dry = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("dry.wav"),
            "mix": 0.0,
            "peak_ceiling_db": 0.0,
        }),
    );
    assert_eq!(dry["files"][0]["report"]["mix"], json!(0.0));
    let dry_wav = read_wav(&root.join("dry.wav"));
    let source_wav = read_wav(&source);
    let overlap = source_wav.samples.len().min(dry_wav.samples.len());
    for index in 0..overlap {
        assert!(
            (dry_wav.samples[index] - source_wav.samples[index]).abs() < 1e-4,
            "the dry delivery keeps the programme at sample {index}"
        );
    }

    // A wet mix leaves nothing of the programme but the room.
    let wet = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("wet.wav"),
            "mix": 1.0,
        }),
    );
    assert_eq!(wet["files"][0]["report"]["mix"], json!(1.0));
    let wet_wav = read_wav(&root.join("wet.wav"));
    // The reported peak is the peak of the file that was written.
    let reported_peak = wet["files"][0]["report"]["output_peak_dbfs"]
        .as_f64()
        .expect("the report carries the peak");
    assert!(
        (peak_dbfs(&wet_wav) - reported_peak).abs() < 0.1,
        "the delivery peaks at {} decibels against a reported {reported_peak}",
        peak_dbfs(&wet_wav)
    );
    let tail = wet_wav.samples.len() - source_wav.samples.len();
    assert!(
        tail > 0,
        "the wet delivery carries a tail the dry programme does not"
    );
    // The programme itself has already stopped by the end of its own length,
    // so the wet delivery is still ringing there.
    let burst_samples = (0.2 * f64::from(RATE)) as usize * 2;
    let quiet_at = source_wav.samples[burst_samples..]
        .iter()
        .all(|value| value.abs() < 1e-3);
    assert!(quiet_at, "the fixture programme falls silent");
    let ringing = wet_wav.samples[source_wav.samples.len() - 1_000..source_wav.samples.len()]
        .iter()
        .any(|value| value.abs() > 1e-3);
    assert!(
        ringing,
        "the wet delivery still rings where the programme has stopped"
    );
}

#[test]
fn a_mono_programme_stays_in_mono() {
    let scratch = Scratch::new("mono");
    let root = scratch.path();
    let source = mono_programme_wav(root);
    let output = root.join("mono-room.wav");

    let result = reverb(
        &scratch.data(),
        &json!({"source": source, "output": output, "room": "studio"}),
    );
    assert_eq!(result["files"][0]["report"]["channels"], json!(1));
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 1, "the delivery stays in mono");
}

#[test]
fn the_convolution_engine_uses_the_impulse_response() {
    let scratch = Scratch::new("convolution");
    let root = scratch.path();
    // The programme sounds right through to its own end, so the delivery
    // carries a tail that only the response can have produced.
    let source = sustained_programme_wav(root);
    let impulse = impulse_response_wav(root, 8_000);
    let output = root.join("convolved.wav");

    let result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "engine": "convolution",
            "impulse_response": impulse,
            "mix": 1.0,
            "predelay_ms": 0.0,
        }),
    );

    assert_eq!(result["engine"], json!("convolution"));
    let report = &result["files"][0]["report"];
    assert_eq!(
        report["impulse_response"],
        json!(impulse.display().to_string())
    );
    let input_frames = report["input_frames"].as_u64().expect("the input frames");
    let output_frames = report["output_frames"].as_u64().expect("the output frames");
    assert_eq!(
        output_frames,
        input_frames + 8_000 - 1,
        "the delivery is the programme convolved with the response"
    );

    let delivered = read_wav(&output);
    assert_eq!(delivered.samples.len() / 2, output_frames as usize);
    // The tail of the delivery is the response itself, so it is not silent.
    let tail = &delivered.samples[input_frames as usize * 2..];
    let loudest = tail
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()));
    assert!(loudest > 1e-3, "the response rings on past the programme");
}

#[test]
fn a_batch_writes_one_delivery_per_source() {
    let scratch = Scratch::new("batch");
    let root = scratch.path();
    let first = programme_wav(root);
    let second = second_programme_wav(root);
    let deliveries = root.join("deliveries");
    let report = root.join("batch.json");

    let result = reverb(
        &scratch.data(),
        &json!({
            "sources": [first, second],
            "output_directory": deliveries,
            "report": report,
            "name_template": "{name}-room",
            "room": "plate",
        }),
    );

    assert_eq!(result["processed"], json!(2));
    assert_eq!(result["room"], json!("plate"));
    let files = result["files"].as_array().expect("two file entries");
    assert_eq!(files.len(), 2);
    assert_eq!(
        files[0]["output"],
        json!(deliveries.join("programme-room.wav").display().to_string())
    );
    assert_eq!(
        files[1]["output"],
        json!(deliveries.join("second-room.wav").display().to_string())
    );
    for file in files {
        let path = file["output"].as_str().expect("the output path");
        assert!(Path::new(path).exists(), "{path} is written");
    }
    let written: Value =
        serde_json::from_str(&fs::read_to_string(&report).expect("the report is written"))
            .expect("the report is JSON");
    assert_eq!(written["processed"], json!(2));
}

#[test]
fn the_saved_settings_document_seeds_the_room() {
    let scratch = Scratch::new("saved");
    let root = scratch.path();
    let source = programme_wav(root);

    // A saved document replaces the built-in room.
    let saved = settings_set(&scratch.data(), r#"audio_reverb={"room":"cathedral"}"#);
    assert_eq!(saved["key"], json!("audio_reverb"));
    let seeded = reverb(
        &scratch.data(),
        &json!({"source": source, "output": root.join("seeded.wav")}),
    );
    assert_eq!(seeded["room"], json!("cathedral"));
    assert_eq!(seeded["files"][0]["report"]["room"], json!("cathedral"));

    // An explicit request field wins over the saved document.
    let explicit = reverb(
        &scratch.data(),
        &json!({"source": source, "output": root.join("explicit.wav"), "room": "studio"}),
    );
    assert_eq!(explicit["room"], json!("studio"));

    // The saved document reads back through the registry.
    let row = settings_get(&scratch.data(), "audio_reverb");
    let document: Value =
        serde_json::from_str(row["value"].as_str().expect("the saved text")).expect("the document");
    assert_eq!(document["room"], json!("cathedral"));

    // A saved document the operation does not read is refused at write time.
    let unknown = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"audio_reverb={"bogus":1}"#],
        &[],
    );
    assert!(
        unknown.contains("Unknown audio_reverb field"),
        "the unknown saved field is named: {unknown}"
    );

    // A request-specific field cannot travel as a saved default.
    let request_specific = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"audio_reverb={"source":"x"}"#],
        &[],
    );
    assert!(
        request_specific.contains("Provide source with the operation"),
        "the request field is refused as a saved default: {request_specific}"
    );
}

// ---------------------------------------------------------------------------
// The scoped failures: each one names what it refused and why.
// ---------------------------------------------------------------------------

#[test]
fn an_unknown_field_is_refused_and_named() {
    let scratch = Scratch::new("unknown");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({"source": source, "output": root.join("out.wav"), "colour": "blue"})
                .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("colour"),
        "the unknown field is named: {failure}"
    );
}

#[test]
fn a_request_without_a_source_is_refused() {
    let scratch = Scratch::new("nosource");
    let failure = cli_fails(&scratch.data(), &["--audio-reverb", "{}"], &[]);
    assert!(
        failure.contains("no source"),
        "the missing source is named: {failure}"
    );
}

#[test]
fn the_convolution_engine_refuses_to_run_without_a_response() {
    let scratch = Scratch::new("noimpulse");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({
                "source": source,
                "output": root.join("out.wav"),
                "engine": "convolution",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("impulse response"),
        "the missing response is named: {failure}"
    );
}

#[test]
fn an_out_of_range_number_is_refused() {
    let scratch = Scratch::new("range");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({"source": source, "output": root.join("out.wav"), "mix": 4.0}).to_string(),
        ],
        &[],
    );
    assert!(failure.contains("mix"), "the field is named: {failure}");
}

#[test]
fn an_unknown_room_is_refused_and_named() {
    let scratch = Scratch::new("roomname");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({"source": source, "output": root.join("out.wav"), "room": "bathtub"})
                .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("bathtub"),
        "the unknown room is named: {failure}"
    );
}

#[test]
fn an_existing_delivery_is_never_written_over_by_accident() {
    let scratch = Scratch::new("overwrite");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("out.wav");
    fs::write(&output, b"the delivery already stands here").expect("the file is written");

    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({"source": source, "output": output}).to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("already exists"),
        "the standing delivery is named: {failure}"
    );
    assert_eq!(
        fs::read(&output).expect("the file is read"),
        b"the delivery already stands here",
        "the standing delivery is untouched"
    );

    // The operator may ask for the delivery to be replaced.
    let replaced = reverb(
        &scratch.data(),
        &json!({"source": source, "output": output, "overwrite": true}),
    );
    assert_eq!(replaced["processed"], json!(1));
    assert!(
        read_wav(&output).samples.len() > 44,
        "the delivery is a WAV file"
    );
}

#[test]
fn a_missing_source_file_is_refused() {
    let scratch = Scratch::new("missing");
    let root = scratch.path();
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({
                "source": root.join("nowhere.wav"),
                "output": root.join("out.wav"),
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("nowhere.wav"),
        "the missing source is named: {failure}"
    );
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

#[test]
fn the_served_mcp_surface_publishes_the_room() {
    let scratch = Scratch::new("mcp");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("served.wav");

    let server = Server::start(&scratch.data());

    let tools = server.tools_list();
    let listed = tools["tools"].as_array().expect("the tools are listed");
    let entry = listed
        .iter()
        .find(|tool| tool["name"] == json!("audio_reverb"))
        .expect("the room acoustics tool is published");
    assert!(
        entry["description"]
            .as_str()
            .expect("the tool carries a description")
            .contains("reverb"),
        "the tool describes the room"
    );
    let schema = &entry["inputSchema"];
    let properties = schema["properties"]
        .as_object()
        .expect("the schema has properties");
    for field in [
        "source",
        "output",
        "room",
        "decay_s",
        "damping",
        "mix",
        "impulse_response",
    ] {
        assert!(
            properties.contains_key(field),
            "the schema publishes {field}"
        );
    }

    let answer = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": output,
            "room": "chamber",
            "mix": 0.5,
        }),
    );
    let text = answer["content"][0]["text"]
        .as_str()
        .expect("the answer carries text")
        .to_owned();
    let delivered: Value = serde_json::from_str(&text).expect("the answer is JSON");
    assert_eq!(delivered["processed"], json!(1));
    assert_eq!(delivered["room"], json!("chamber"));
    assert_eq!(
        delivered["files"][0]["report"]["mix"],
        json!(0.5),
        "the served run honours the request"
    );
    assert!(output.exists(), "the served run writes its delivery");
}

// ---------------------------------------------------------------------------
// The room's own parameters, and the live room.
// ---------------------------------------------------------------------------

/// The energy of a whole delivery, in full scale squared.
fn delivery_energy(wav: &Wav) -> f64 {
    wav.samples
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum()
}

#[test]
fn the_diffusion_thins_the_room_from_the_command_line() {
    let scratch = Scratch::new("diffusion");
    let root = scratch.path();
    let source = programme_wav(root);

    let mut energies: Vec<(f64, f64)> = Vec::new();
    for diffusion in [0.0, 1.0] {
        let output = root.join(format!("diffusion-{diffusion}.wav"));
        let result = reverb(
            &scratch.data(),
            &json!({
                "source": source,
                "output": output,
                "room": "hall",
                "decay_s": 1.0,
                "mix": 1.0,
                "diffusion": diffusion,
                "peak_ceiling_db": 0.0,
            }),
        );
        assert_eq!(
            result["files"][0]["report"]["diffusion"],
            json!(diffusion),
            "the delivery reports the diffusion it was given"
        );
        let delivered = read_wav(&output);
        energies.push((diffusion, delivery_energy(&delivered)));
    }

    let thin = energies[0].1;
    let dense = energies[1].1;
    assert!(
        dense > thin,
        "a diffuse room spreads the sound over more reflections: {dense} against {thin}"
    );
}

#[test]
fn an_out_of_range_diffusion_is_refused_and_named() {
    let scratch = Scratch::new("diffusion-range");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("refused.wav");

    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({
                "source": source,
                "output": output,
                "diffusion": 1.5,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("diffusion"),
        "the failure names the field: {failure}"
    );
    assert!(!output.exists(), "the refused request writes no delivery");
}

#[test]
fn the_live_room_plays_the_programme() {
    let scratch = Scratch::new("monitor");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("monitored.wav");

    let result = reverb(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "source": source,
            "output": output,
            "hardware": false,
            "room": "cathedral",
            "decay_s": 1.0,
            "mix": 0.5,
        }),
    );

    assert_eq!(result["action"], json!("monitor"));
    assert_eq!(result["processed"], json!(1));
    let files = result["files"].as_array().expect("one file entry");
    let report = &files[0]["report"];
    assert!(
        report["backend"]
            .as_str()
            .is_some_and(|backend| !backend.is_empty()),
        "the receipt names the backend: {report}"
    );
    assert_eq!(report["hardware_active"], json!(false));
    assert_eq!(
        report["frames_in"],
        json!(PROGRAMME_SECONDS as u64 * u64::from(RATE)),
        "the room read the whole programme"
    );
    assert!(
        report["samples_written"]
            .as_u64()
            .expect("the sink took the sound")
            >= u64::from(RATE),
        "the sink took the programme: {report}"
    );
    assert_eq!(
        report["latency_frames"],
        json!((30.0 / 1000.0 * f64::from(RATE)).round() as u64),
        "the room holds the programme back by the pre-delay"
    );
    assert!(!output.exists(), "the live room writes no delivery");
}

#[test]
fn the_live_room_follows_the_room_the_panel_holds() {
    let scratch = Scratch::new("monitor-panel");
    let root = scratch.path();
    let source = programme_wav(root);

    // The panel holds no room of its own, so the room the request names is
    // the room that plays.
    let asked = reverb(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "source": source,
            "hardware": false,
            "room": "cathedral",
        }),
    );
    let report = &asked["files"][0]["report"];
    assert_eq!(report["room"], json!("cathedral"));
    assert_eq!(
        report["latency_frames"],
        json!((30.0 / 1000.0 * f64::from(RATE)).round() as u64),
        "the room the request named holds the programme back by its own pre-delay"
    );

    // A room saved in the panel is the room that plays when the request
    // leaves the room out.
    settings_set(&scratch.data(), r#"audio_reverb={"room":"plate"}"#);
    let saved = reverb(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "source": source,
            "hardware": false,
        }),
    );
    let report = &saved["files"][0]["report"];
    assert_eq!(report["room"], json!("plate"));
    assert_eq!(
        report["latency_frames"],
        json!((5.0 / 1000.0 * f64::from(RATE)).round() as u64),
        "the room the panel holds holds the programme back by its own pre-delay"
    );

    // A room the request names is the request's to decide.
    let asked_again = reverb(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "source": source,
            "hardware": false,
            "room": "studio",
        }),
    );
    let report = &asked_again["files"][0]["report"];
    assert_eq!(report["room"], json!("studio"));
    assert_eq!(
        report["latency_frames"],
        json!((6.0 / 1000.0 * f64::from(RATE)).round() as u64),
        "the request's room stands against the panel's"
    );
}

#[test]
fn an_unknown_action_is_refused_and_named() {
    let scratch = Scratch::new("action");
    let root = scratch.path();
    let source = programme_wav(root);

    let failure = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({
                "action": "play",
                "source": source,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("action") && failure.contains("render"),
        "the failure names the field and the actions it reads: {failure}"
    );
}

#[test]
fn the_served_mcp_surface_recovers_after_a_scoped_failure() {
    let scratch = Scratch::new("mcp-recover");
    let root = scratch.path();
    let source = programme_wav(root);
    let refused_out = root.join("refused.wav");
    let refused_mode_out = root.join("refused-mode.wav");
    let recovered_out = root.join("recovered.wav");
    let yolo_out = root.join("yolo.wav");
    let after_yolo_out = root.join("after-yolo.wav");

    let server = Server::start(&scratch.data());

    // Verify published schema includes resource_mode and has no 256 worker cap.
    let tools = server.tools_list();
    let entry = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|tool| tool["name"] == json!("audio_reverb"))
        .expect("audio_reverb tool");
    let props = entry["inputSchema"]["properties"]
        .as_object()
        .expect("schema properties");
    assert!(
        props.contains_key("resource_mode"),
        "schema must publish resource_mode"
    );
    assert!(
        props["workers"].get("maximum").is_none(),
        "schema must not cap workers at 256: {}",
        props["workers"]
    );

    // 1. Trigger a scoped failure (out-of-range diffusion on a valid WAV).
    let failed = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": refused_out,
            "diffusion": 1.5,
        }),
    );
    assert_eq!(
        failed["isError"],
        json!(true),
        "scoped failure must report isError=true: {failed}"
    );
    let err_text = failed["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        err_text.contains("diffusion"),
        "scoped failure must name offending field: {err_text}"
    );
    assert!(
        !refused_out.exists(),
        "scoped failure must not write a delivery"
    );

    // 2. Trigger a second scoped failure (invalid resource_mode).
    let bad_mode = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": refused_mode_out,
            "resource_mode": "bogus",
        }),
    );
    assert_eq!(bad_mode["isError"], json!(true), "{bad_mode}");
    assert!(!refused_mode_out.exists());

    // 3. Retry a valid operation on the exact same live server without restart.
    let recovered = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": recovered_out,
            "room": "chamber",
            "mix": 0.5,
            "resource_mode": "performance",
        }),
    );
    assert_eq!(
        recovered["isError"],
        json!(false),
        "same server must recover immediately after scoped failures: {recovered}"
    );
    let rec_json: Value = serde_json::from_str(
        recovered["content"][0]["text"]
            .as_str()
            .expect("recovered response text"),
    )
    .expect("recovered response JSON");
    assert_eq!(rec_json["processed"], json!(1));
    assert_eq!(rec_json["room"], json!("chamber"));
    assert_eq!(rec_json["resource_mode"], json!("performance"));
    assert!(recovered_out.exists(), "recovered delivery must be written");
    let rec_wav = read_wav(&recovered_out);
    assert_eq!(rec_wav.channels, 2);
    assert!(rec_wav.samples.len() / 2 > PROGRAMME_SECONDS * RATE as usize);

    // 4. Per-request YOLO override + workers > 256 succeeds and does not mutate
    //    the server's global resource_mode for subsequent requests.
    let yolo = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": yolo_out,
            "room": "studio",
            "resource_mode": "yolo",
            "workers": 300,
        }),
    );
    assert_eq!(yolo["isError"], json!(false), "{yolo}");
    let yolo_json: Value =
        serde_json::from_str(yolo["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(yolo_json["resource_mode"], json!("yolo"));
    assert!(yolo_out.exists());

    let follow_up = server.call(
        "audio_reverb",
        json!({
            "source": source,
            "output": after_yolo_out,
            "room": "studio",
        }),
    );
    assert_eq!(follow_up["isError"], json!(false), "{follow_up}");
    let follow_json: Value =
        serde_json::from_str(follow_up["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        follow_json["resource_mode"],
        json!("standard"),
        "per-request yolo must not mutate the server's global resource mode"
    );
    assert!(after_yolo_out.exists());
}

#[test]
fn multichannel_programme_is_reverberated_without_forced_downmix() {
    let scratch = Scratch::new("multichannel");
    let root = scratch.path();
    let channels = 6u16;
    let frames = RATE as usize / 2;
    let mut samples = Vec::with_capacity(frames * usize::from(channels));
    for frame in 0..frames {
        let t = frame as f64 / f64::from(RATE);
        let env = if t < 0.15 { 1.0 } else { 0.0 };
        for ch in 0..usize::from(channels) {
            let hz = 220.0 + 110.0 * ch as f64;
            let v = env * 0.35 * (std::f64::consts::TAU * hz * t).sin();
            samples.push((v * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
        }
    }
    let source = root.join("surround51.wav");
    write_wav(&source, &samples, channels, RATE);

    let output = root.join("surround51-room.wav");
    let result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "room": "hall",
            "decay_s": 0.6,
            "mix": 0.5,
        }),
    );
    assert_eq!(result["files"][0]["report"]["channels"], json!(6));
    let delivered = read_wav(&output);
    assert_eq!(
        delivered.channels, 6,
        "5.1 delivery must keep all 6 channels"
    );
    let out_frames = delivered.samples.len() / 6;
    assert!(out_frames > frames, "5.1 delivery must carry a reverb tail");
    for ch in 0..6usize {
        let tail_peak = (frames..out_frames)
            .map(|f| delivered.samples[f * 6 + ch].abs())
            .fold(0.0f32, f32::max);
        assert!(
            tail_peak > 1e-3,
            "channel {ch} must carry reverb tail energy"
        );
    }

    // Explicit downmix: true still folds 6 channels down to stereo.
    let downmixed = root.join("surround51-downmix.wav");
    let dm_result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": downmixed,
            "downmix": true,
            "room": "studio",
        }),
    );
    assert_eq!(dm_result["files"][0]["report"]["channels"], json!(2));
    assert_eq!(read_wav(&downmixed).channels, 2);
}

#[test]
fn convolution_resamples_mismatched_impulse_response_rate_e2e() {
    let scratch = Scratch::new("ir-resample");
    let root = scratch.path();
    // 48 kHz programme with a short burst at t = 0.
    let prog_frames = RATE as usize / 2;
    let mut prog = vec![0i16; prog_frames];
    prog[0] = 28_000;
    let source = root.join("impulse-prog.wav");
    write_wav(&source, &prog, 1, RATE);

    // 24 kHz impulse response, 0.1 s long (2,400 frames) with echo at 0.05 s (frame 1,200).
    let ir_rate = 24_000u32;
    let ir_frames = (0.1 * f64::from(ir_rate)) as usize;
    let mut ir = vec![0i16; ir_frames];
    ir[1_200] = 28_000;
    let impulse = root.join("ir-24k.wav");
    write_wav(&impulse, &ir, 1, ir_rate);

    let output = root.join("resampled-conv.wav");
    let result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "engine": "convolution",
            "impulse_response": impulse,
            "mix": 1.0,
            "predelay_ms": 0.0,
            "low_cut_hz": 0.0,
            "peak_ceiling_db": 0.0,
        }),
    );
    let expected_ir_48k = 4_800u64;
    assert_eq!(
        result["files"][0]["report"]["output_frames"],
        json!(prog_frames as u64 + expected_ir_48k - 1),
        "24 kHz IR must be resampled to 48 kHz frame count"
    );
    let delivered = read_wav(&output);
    assert_eq!(delivered.rate, RATE);
    let peak_idx = delivered
        .samples
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(
        peak_idx, 2_400,
        "0.05 s echo from 24 kHz IR must land at frame 2,400 at 48 kHz, got {peak_idx}"
    );
}

#[test]
fn long_impulse_response_over_ten_seconds_and_high_workers_succeed() {
    let scratch = Scratch::new("long-ir-workers");
    let root = scratch.path();
    let prog_frames = 4_096usize;
    let mut prog = vec![0i16; prog_frames * 2];
    prog[0] = 24_000;
    prog[1] = 24_000;
    let source = root.join("click.wav");
    write_wav(&source, &prog, 2, RATE);

    // 11-second impulse response at 48 kHz (528,000 frames > previous 10 s cap).
    let ir_frames = 11 * RATE as usize;
    let mut ir = vec![0i16; ir_frames];
    ir[0] = 20_000;
    ir[10 * RATE as usize + 24_000] = 20_000; // echo at 10.5 s
    let impulse = root.join("long-ir-11s.wav");
    write_wav(&impulse, &ir, 1, RATE);

    let output = root.join("long-conv.wav");
    let result = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "engine": "convolution",
            "impulse_response": impulse,
            "mix": 1.0,
            "predelay_ms": 0.0,
            "low_cut_hz": 0.0,
            "workers": 300,
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(result["processed"], json!(1));
    assert_eq!(result["resource_mode"], json!("yolo"));
    assert_eq!(
        result["files"][0]["report"]["output_frames"],
        json!(prog_frames as u64 + ir_frames as u64 - 1)
    );
    let delivered = read_wav(&output);
    let echo_frame = 10 * RATE as usize + 24_000;
    assert!(
        delivered.samples[echo_frame * 2].abs() > 0.1,
        "10.5 s echo must be present in delivery"
    );
}

#[test]
fn offline_memory_budget_refuses_under_tight_ceiling_and_yolo_override_preserves_setting() {
    let scratch = Scratch::new("budget-override");
    let root = scratch.path();
    let source = programme_wav(root);
    let refused_out = root.join("refused-budget.wav");
    let yolo_out = root.join("yolo-budget.wav");

    // Configure a tight Standard resident ceiling in settings.
    settings_set(&scratch.data(), "memory_budget.mode=standard");
    settings_set(&scratch.data(), "memory_budget.ceiling_bytes=65536");

    // Offline render in Standard mode must refuse cleanly without writing output.
    let err = cli_fails(
        &scratch.data(),
        &[
            "--audio-reverb",
            &json!({
                "source": source,
                "output": refused_out,
                "room": "hall",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        err.contains("memory") && err.contains("standard"),
        "tight Standard ceiling must fail offline render truthfully: {err}"
    );
    assert!(
        !refused_out.exists(),
        "refused render must not write a file"
    );

    // Per-request resource_mode="yolo" lifts the ceiling and writes the delivery.
    let ok = reverb(
        &scratch.data(),
        &json!({
            "source": source,
            "output": yolo_out,
            "room": "hall",
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(ok["processed"], json!(1));
    assert_eq!(ok["resource_mode"], json!("yolo"));
    assert!(yolo_out.exists());

    // The persisted memory_budget.mode setting remains untouched ("standard").
    let mode_row = settings_get(&scratch.data(), "memory_budget.mode");
    assert_eq!(mode_row["value"], json!("standard"));
}
