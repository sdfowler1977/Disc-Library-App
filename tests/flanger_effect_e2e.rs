//! End-to-end coverage of the Flanger Effect operation: the compiled
//! binary's command line against generated fixture audio, the saved-settings
//! merge, the strict request contract, and the served MCP surface. Every
//! claim here is measured from the shipped binary; the fixtures are
//! synthesized in this file so the suite needs no media assets, and the
//! delivered file is re-measured with an independent implementation of the
//! published delay figure: the delivery is lined up against the source by
//! cross-correlation and the shift that best lines the two up is the delay
//! the flanger actually delivered.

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
            .join("flanger-effect-scratch")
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

/// A deterministic noise generator, so the fixture never differs between
/// runs and the cross-correlation below has one unambiguous peak.
fn noise_burst(seconds: f64) -> Vec<f32> {
    let frames = (seconds * f64::from(RATE)) as usize;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut samples = Vec::with_capacity(frames);
    for _ in 0..frames {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let noise = ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        samples.push((noise * 0.4) as f32);
    }
    samples
}

/// A stereo programme that sounds all the way through.
fn stereo_programme() -> Vec<i16> {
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

/// A stereo programme that opens with a burst of noise and then falls
/// silent, so the delay the flanger delivers can be lined up against it.
fn burst_programme() -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let burst = noise_burst(0.02);
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let sample = if index < burst.len() {
            (f64::from(burst[index]) * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16
        } else {
            0
        };
        samples.push(sample);
        samples.push(sample);
    }
    samples
}

/// A mono programme, used to prove the flanger keeps a mono track in mono.
fn mono_programme() -> Vec<i16> {
    let frames = PROGRAMME_SECONDS * RATE as usize;
    let mut samples = Vec::with_capacity(frames);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let value = 0.4 * (std::f64::consts::TAU * 997.0 * time).sin();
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

/// The programme the flanger runs against.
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

/// A mono programme, used to prove the flanger keeps a mono track in mono.
fn mono_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("mono.wav");
    write_wav(&path, &mono_programme(), 1, RATE);
    path
}

/// A programme that opens with a burst of noise, used to measure the delay
/// the flanger delivers.
fn burst_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("burst.wav");
    write_wav(&path, &burst_programme(), 2, RATE);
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

/// The delay between the source and the delivery, in frames.
///
/// The two are lined up by cross-correlation: the shift that makes the
/// product of the two series the largest is the delay that was delivered.
/// The fixture opens with a burst of noise and then falls silent, so the
/// series has one unambiguous peak.
fn measure_delay_frames(source: &Wav, delivery: &Wav, max_lag: usize) -> usize {
    let source_mono: Vec<f32> = (0..source.samples.len() / usize::from(source.channels))
        .map(|frame| {
            (0..usize::from(source.channels))
                .map(|channel| source.samples[frame * usize::from(source.channels) + channel])
                .sum::<f32>()
        })
        .collect();
    let delivery_mono: Vec<f32> = (0..delivery.samples.len() / usize::from(delivery.channels))
        .map(|frame| {
            (0..usize::from(delivery.channels))
                .map(|channel| delivery.samples[frame * usize::from(delivery.channels) + channel])
                .sum::<f32>()
        })
        .collect();
    let mut best_lag = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for lag in 0..=max_lag {
        let count = source_mono.len().min(delivery_mono.len().saturating_sub(lag));
        if count == 0 {
            break;
        }
        let mut score = 0.0f64;
        for index in 0..count {
            score += f64::from(source_mono[index]) * f64::from(delivery_mono[index + lag]);
        }
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    best_lag
}

/// The largest difference between two decoded files, sample for sample.
fn largest_difference(first: &Wav, second: &Wav) -> f64 {
    let mut largest = 0.0f64;
    for (before, after) in first.samples.iter().zip(second.samples.iter()) {
        let difference = f64::from(before - after).abs();
        if difference > largest {
            largest = difference;
        }
    }
    largest
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 1] {
    ["DISC_LIBRARY_FLANGER_EFFECT"]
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

/// Run one flanger request and return the operation result.
fn flanger(data: &Path, request: &Value) -> Value {
    let body = request.to_string();
    cli_ok(data, &["--flanger-effect", &body], &[])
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
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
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
        stdout.read_line(&mut line).expect("the address line arrives");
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
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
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
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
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
fn a_flanger_is_applied_to_a_programme() {
    let scratch = Scratch::new("apply");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("flanged.wav");
    let report = root.join("flanged.json");

    let result = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "report": report,
            "rate_hz": 0.5,
            "depth_ms": 3.0,
            "base_delay_ms": 1.0,
            "feedback": 0.5,
            "mix": 0.5,
            "waveform": "sine",
        }),
    );

    assert_eq!(result["processed"], json!(1));
    assert_eq!(result["action"], json!("render"));
    let files = result["files"].as_array().expect("one file entry");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file["source"], json!(source.display().to_string()));
    assert_eq!(file["output"], json!(output.display().to_string()));

    let report_body = &file["report"];
    assert_eq!(report_body["channels"], json!(2));
    assert_eq!(report_body["sample_rate"], json!(RATE));
    assert_eq!(
        report_body["input_frames"],
        json!(PROGRAMME_SECONDS * RATE as usize),
        "the report counts the frames that arrived"
    );
    assert_eq!(
        report_body["output_frames"],
        report_body["input_frames"],
        "the flanger keeps the frame count, so a delivery stays in step with its picture"
    );
    assert_eq!(report_body["video_preserved"], json!(false));

    // The delivery exists and carries exactly the frames the report says.
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 2);
    assert_eq!(delivered.rate, RATE);
    assert_eq!(
        delivered.samples.len() / 2,
        report_body["output_frames"].as_u64().expect("the output frames") as usize,
        "the delivery is as long as the report says"
    );

    // The independent measurement of the delivered peak agrees with the
    // figure the operation reported.
    let reported = report_body["output_peak_dbfs"].as_f64().expect("an output peak");
    let independent = peak_dbfs(&delivered);
    assert!(
        (independent - reported).abs() <= 0.2,
        "the independent peak {independent} must agree with the reported {reported}"
    );

    // The written report is the same document the operation returned.
    let text = fs::read_to_string(&report).expect("the report is written");
    let written: Value = serde_json::from_str(&text).expect("the report is JSON");
    assert_eq!(written["processed"], json!(1));
    assert_eq!(
        written["files"][0]["report"]["output_frames"],
        report_body["output_frames"]
    );
}

#[test]
fn the_monitor_reports_dry_and_wet_peaks_and_delay_span() {
    let scratch = Scratch::new("monitor");
    let source = scratch.path().join("impulses.wav");
    let mut samples = vec![0i16; 4_800];
    // The sweep reaches 5 ms (240 frames) at frame 2,400. Only the
    // quieter impulse has time to reach the delay output before playback ends.
    samples[2_400 - 240] = 8_192;
    samples[4_799] = 16_384;
    write_wav(&source, &samples, 1, RATE);
    let result = flanger(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "hardware": false,
            "workers": 8,
            "source": source,
            "waveform": "triangle",
            "rate_hz": 10.0,
            "base_delay_ms": 1.0,
            "depth_ms": 4.0,
            "feedback": 0.0,
            "mix": 0.25,
        }),
    );
    let report = &result["files"][0]["report"];
    assert_eq!(report["hardware_active"], false);
    assert_eq!(report["workers"], 1);
    assert_eq!(result["workers"], 1);
    assert_eq!(report["frames_in"], samples.len());
    for (field, expected) in [
        ("input_peak_dbfs", 20.0 * 0.5f64.log10()),
        ("wet_peak_dbfs", 20.0 * 0.25f64.log10()),
        ("peak_dbfs", 20.0 * 0.375f64.log10()),
        ("min_delay_ms", 1.0),
        ("max_delay_ms", 5.0),
    ] {
        let measured = report[field].as_f64().expect(field);
        assert!((measured - expected).abs() < 0.001, "{field}: {measured}");
    }
}

#[test]
fn served_stereo_monitor_uses_only_available_channel_workers() {
    let scratch = Scratch::new("served-monitor");
    let source = programme_wav(scratch.path());
    let server = Server::start(&scratch.data());
    let monitor = |workers| {
        let answer = server.call(
            "flanger_effect",
            json!({"action": "monitor", "hardware": false, "source": source, "workers": workers}),
        );
        assert_eq!(answer["isError"], false, "{answer}");
        answer["structuredContent"].clone()
    };
    let serial = monitor(1);
    assert_eq!(serial["workers"], 1);
    let expected_auto = std::thread::available_parallelism().map_or(1, |n| n.get().min(2));
    for (workers, expected) in [(0, expected_auto), (300, 2)] {
        let result = monitor(workers);
        let report = &result["files"][0]["report"];
        assert_eq!(result["workers"], expected);
        assert_eq!(report["workers"], expected);
        assert_eq!(report["frames_in"], RATE);
        assert_eq!(report["samples_written"], RATE);
        for key in [
            "peak_dbfs",
            "input_peak_dbfs",
            "wet_peak_dbfs",
            "min_delay_ms",
            "max_delay_ms",
        ] {
            assert_eq!(report[key], serial["files"][0]["report"][key], "{key}");
        }
    }
}

#[test]
fn the_delivery_carries_the_delay_the_operation_promised() {
    let scratch = Scratch::new("delay");
    let root = scratch.path();
    let source = burst_programme_wav(root);
    let output = root.join("delayed.wav");

    // Five milliseconds at forty-eight kilohertz is two hundred and forty
    // frames, and the sweep is held still so the delay is measurable.
    let result = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "base_delay_ms": 5.0,
            "depth_ms": 0.0,
            "feedback": 0.0,
            "mix": 1.0,
        }),
    );
    let report = &result["files"][0]["report"];
    assert_eq!(report["min_delay_ms"].as_f64().unwrap(), 5.0);
    assert_eq!(report["max_delay_ms"].as_f64().unwrap(), 5.0);

    let delivered = read_wav(&output);
    let origin = read_wav(&source);
    let frames = measure_delay_frames(&origin, &delivered, 4_000);
    let measured_ms = frames as f64 * 1_000.0 / f64::from(RATE);
    assert!(
        (measured_ms - 5.0).abs() <= 0.05,
        "the delivery carries a {measured_ms} ms delay against the promised 5 ms"
    );
}

#[test]
fn the_sweep_moves_the_delay_between_the_base_and_the_depth() {
    let scratch = Scratch::new("sweep");
    let root = scratch.path();
    let source = burst_programme_wav(root);
    let output = root.join("swept.wav");

    let result = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "base_delay_ms": 2.0,
            "depth_ms": 6.0,
            "rate_hz": 8.0,
            "feedback": 0.0,
            "mix": 1.0,
        }),
    );
    let report = &result["files"][0]["report"];
    let shortest = report["min_delay_ms"].as_f64().expect("a shortest delay");
    let longest = report["max_delay_ms"].as_f64().expect("a longest delay");
    assert!(
        (shortest - 2.0).abs() <= 0.2,
        "the sweep runs down to {shortest} ms against the promised 2 ms"
    );
    assert!(
        (longest - 8.0).abs() <= 0.2,
        "the sweep runs up to {longest} ms against the promised 8 ms"
    );
}

#[test]
fn the_mix_control_trades_the_dry_against_the_wet() {
    let scratch = Scratch::new("mix");
    let root = scratch.path();
    let source = programme_wav(root);

    let dry = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("dry.wav"),
            "mix": 0.0,
        }),
    );
    assert_eq!(dry["files"][0]["report"]["output_frames"], json!(PROGRAMME_SECONDS * RATE as usize));

    let origin = read_wav(&source);
    let dry_delivery = read_wav(&root.join("dry.wav"));
    let difference = largest_difference(&origin, &dry_delivery);
    assert!(
        difference < 0.002,
        "a dry mix leaves the programme alone, but it differs by {difference}"
    );

    let wet = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("wet.wav"),
            "mix": 1.0,
            "feedback": 0.7,
        }),
    );
    assert_eq!(wet["files"][0]["report"]["output_frames"], json!(PROGRAMME_SECONDS * RATE as usize));
    let wet_delivery = read_wav(&root.join("wet.wav"));
    let difference = largest_difference(&origin, &wet_delivery);
    assert!(
        difference > 0.05,
        "a full mix changes the programme, but it differs by only {difference}"
    );
}

#[test]
fn a_mono_programme_stays_in_mono() {
    let scratch = Scratch::new("mono");
    let root = scratch.path();
    let source = mono_programme_wav(root);
    let output = root.join("mono-flanged.wav");

    let result = flanger(
        &scratch.data(),
        &json!({"source": source, "output": output, "mix": 1.0}),
    );
    assert_eq!(result["files"][0]["report"]["channels"], json!(1));
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 1);
    assert_eq!(
        delivered.samples.len(),
        PROGRAMME_SECONDS * RATE as usize,
        "the delivery is as long as the source"
    );
}

#[test]
fn linked_channels_run_together_and_independent_channels_run_apart() {
    let scratch = Scratch::new("channels");
    let root = scratch.path();
    let source = programme_wav(root);

    let linked = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("linked.wav"),
            "link_channels": true,
            "mix": 1.0,
        }),
    );
    assert_eq!(linked["files"][0]["report"]["channels"], json!(2));
    let linked_delivery = read_wav(&root.join("linked.wav"));
    let mut apart = 0usize;
    for frame in 0..linked_delivery.samples.len() / 2 {
        if (linked_delivery.samples[frame * 2] - linked_delivery.samples[frame * 2 + 1]).abs()
            > 1e-5
        {
            apart += 1;
        }
    }
    assert_eq!(apart, 0, "linked channels drifted apart");

    let independent = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("independent.wav"),
            "link_channels": false,
            "stereo_spread": 1.0,
            "mix": 1.0,
        }),
    );
    assert_eq!(independent["files"][0]["report"]["channels"], json!(2));
    let independent_delivery = read_wav(&root.join("independent.wav"));
    let mut apart = 0usize;
    for frame in 0..independent_delivery.samples.len() / 2 {
        if (independent_delivery.samples[frame * 2]
            - independent_delivery.samples[frame * 2 + 1])
            .abs()
            > 1e-5
        {
            apart += 1;
        }
    }
    assert!(apart > 0, "independent channels ran together");
}

#[test]
fn the_peak_ceiling_holds_the_delivery() {
    let scratch = Scratch::new("ceiling");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("held.wav");

    let result = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "mix": 1.0,
            "feedback": 0.9,
            "depth_ms": 6.0,
            "peak_ceiling_db": -12.0,
        }),
    );
    let report = &result["files"][0]["report"];
    let trim = report["ceiling_trim_db"].as_f64().expect("a trim");
    assert!(trim < 0.0, "the ceiling trimmed the delivery by {trim} dB");
    let delivered = read_wav(&output);
    let reported = report["output_peak_dbfs"].as_f64().unwrap();
    let measured = peak_dbfs(&delivered);
    assert!(
        (reported - measured).abs() < 1e-9,
        "{reported} vs {measured}"
    );
    let ceiling = 10f64.powf(-12.0 / 20.0);
    let loudest = delivered
        .samples
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs())) as f64;
    assert!(
        loudest <= ceiling + 0.001,
        "the delivery ran over the ceiling at {loudest}"
    );
}

#[test]
fn the_render_budget_covers_the_whole_programme_before_publication() {
    let scratch = Scratch::new("render-budget");
    let data = scratch.data();
    let source = programme_wav(scratch.path());
    let output = scratch.path().join("limited.wav");
    // The mix and delivery fit on their own (96,000 * 12 bytes), but the
    // decoded source still occupies at least 96,000 * 4 bytes during mixing.
    settings_set(&data, "memory_budget.ceiling_bytes=1300000");
    for mode in ["standard", "performance"] {
        let request = json!({"source": source, "output": output, "resource_mode": mode});
        let error = cli_fails(&data, &["--flanger-effect", &request.to_string()], &[]);
        assert!(
            error.contains("offline flanger render") && error.contains(mode),
            "{error}"
        );
        assert!(!output.exists());
    }
    let uncapped = scratch.path().join("uncapped.wav");
    let run = flanger(
        &data,
        &json!({
            "source": source, "output": uncapped, "resource_mode": "yolo"
        }),
    );
    assert_eq!(run["resource_mode"], "yolo");
    assert_eq!(read_wav(&uncapped).samples.len(), RATE as usize * 2);

    settings_set(&data, "memory_budget.ceiling_bytes=16777216");
    let result = flanger(&data, &json!({"source": source, "output": output}));
    assert_eq!(result["processed"], 1);
    assert_eq!(read_wav(&output).samples.len(), RATE as usize * 2);
}

#[test]
fn a_batch_writes_one_delivery_per_source() {
    let scratch = Scratch::new("batch");
    let root = scratch.path();
    let first = programme_wav(root);
    let second = second_programme_wav(root);
    let output_directory = root.join("deliveries");

    let result = flanger(
        &scratch.data(),
        &json!({
            "sources": [first, second],
            "output_directory": output_directory,
            "name_template": "{name}-flanged",
        }),
    );
    assert_eq!(result["processed"], json!(2));
    let files = result["files"].as_array().expect("the file entries");
    assert_eq!(files.len(), 2);
    for file in files {
        let output = file["output"].as_str().expect("an output path");
        assert!(Path::new(output).exists(), "the delivery {output} exists");
        assert!(
            Path::new(output)
                .file_name()
                .and_then(|name| name.to_str())
                .expect("a file name")
                .ends_with("-flanged.wav"),
            "the delivery {output} carries the requested name"
        );
    }
}

#[test]
fn the_saved_settings_document_seeds_the_flanger() {
    let scratch = Scratch::new("saved");
    let root = scratch.path();
    let source = programme_wav(root);

    // A saved document replaces the built-in figures.
    let saved = settings_set(
        &scratch.data(),
        r#"flanger_effect={"rate_hz":24.0,"feedback":4.0,"smoothing_ms":1500.0,"waveform":"triangle","mix":0.75}"#,
    );
    assert_eq!(saved["key"], json!("flanger_effect"));
    let seeded = flanger(
        &scratch.data(),
        &json!({"source": source, "output": root.join("seeded.wav")}),
    );
    assert_eq!(seeded["resource_mode"], json!("standard"));
    let seeded_report = &seeded["files"][0]["report"];
    assert!(
        seeded_report["min_delay_ms"].as_f64().unwrap() >= 0.0,
        "the seeded run reports its delay"
    );

    // The saved document reads back through the registry.
    let row = settings_get(&scratch.data(), "flanger_effect");
    let document: Value =
        serde_json::from_str(row["value"].as_str().expect("the saved text")).expect("the document");
    assert_eq!(document["rate_hz"], json!(24.0));
    assert_eq!(document["feedback"], json!(4.0));
    assert_eq!(document["smoothing_ms"], json!(1_500.0));
    assert_eq!(document["waveform"], json!("triangle"));

    // A saved document the operation does not read is refused at write time.
    let unknown = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"flanger_effect={"bogus":1}"#],
        &[],
    );
    assert!(
        unknown.contains("Unknown flanger_effect field"),
        "the unknown saved field is named: {unknown}"
    );

    // A request-specific field cannot travel as a saved default.
    let request_specific = cli_fails(
        &scratch.data(),
        &["--settings-set", r#"flanger_effect={"source":"x"}"#],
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
            "--flanger-effect",
            &json!({"source": source, "output": root.join("out.wav"), "colour": "blue"}).to_string(),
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
    let failure = cli_fails(&scratch.data(), &["--flanger-effect", "{}"], &[]);
    assert!(
        failure.contains("no source"),
        "the missing source is named: {failure}"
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
            "--flanger-effect",
            &json!({"source": source, "output": root.join("out.wav"), "mix": 4.0}).to_string(),
        ],
        &[],
    );
    assert!(failure.contains("mix"), "the field is named: {failure}");
}

#[test]
fn a_slow_rate_and_a_wide_trim_are_read() {
    let scratch = Scratch::new("slow-rate");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("slow.wav");

    // The oscillator advances by the rate reduced into one turn of the
    // track's cycle, so a rate below a tenth of a hertz is readable, and the
    // trim names no reference, so it runs over the whole finite range.
    let delivered = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "rate_hz": 0.001,
            "output_gain_db": 36.0,
            "peak_ceiling_db": -6.0,
        }),
    );
    assert_eq!(delivered["processed"], json!(1));
    assert!(output.exists(), "the delivery is written");
    let report = &delivered["files"][0]["report"];
    let peak = report["output_peak_dbfs"].as_f64().expect("a peak");
    assert!(
        peak <= -6.0 + 1e-3,
        "the ceiling holds the delivery: {peak}"
    );

    // A rate below zero is still refused, because a rate cannot run backwards.
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--flanger-effect",
            &json!({"source": source, "output": root.join("negative.wav"), "rate_hz": -1.0})
                .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("rate_hz"),
        "the refused rate is named: {failure}"
    );
}

#[test]
fn an_unknown_waveform_is_refused_and_named() {
    let scratch = Scratch::new("waveform");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--flanger-effect",
            &json!({"source": source, "output": root.join("out.wav"), "waveform": "square"})
                .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("waveform"),
        "the unknown waveform is named: {failure}"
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
            "--flanger-effect",
            &json!({"source": source, "output": root.join("out.wav"), "action": "bounce"}).to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("action"),
        "the unknown action is named: {failure}"
    );
}

#[test]
fn an_existing_delivery_is_never_written_over_by_accident() {
    let scratch = Scratch::new("existing");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("taken.wav");
    fs::write(&output, b"not the delivery").expect("the file is written");

    let failure = cli_fails(
        &scratch.data(),
        &[
            "--flanger-effect",
            &json!({"source": source, "output": output}).to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("already exists"),
        "the refusal names the existing delivery: {failure}"
    );
    assert_eq!(
        fs::read(&output).expect("the file is read"),
        b"not the delivery",
        "the existing delivery was left alone"
    );

    // The overwrite flag says yes, and the delivery is then written.
    let overwritten = flanger(
        &scratch.data(),
        &json!({"source": source, "output": output, "overwrite": true}),
    );
    assert_eq!(overwritten["processed"], json!(1));
    assert_eq!(
        overwritten["files"][0]["bytes"],
        fs::metadata(&output).unwrap().len()
    );
    assert!(read_wav(&output).samples.len() > 44, "the delivery was written");
}

#[test]
fn a_video_delivery_must_be_able_to_hold_the_video() {
    let scratch = Scratch::new("video-format");
    let root = scratch.path();
    let source = programme_wav(root);
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--flanger-effect",
            &json!({
                "source": source,
                "output": root.join("out.mp4"),
                "format": "wav",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.contains("format") || failure.contains("wav"),
        "the refusal names the format: {failure}"
    );
}

#[test]
fn a_missing_source_file_is_refused() {
    let scratch = Scratch::new("missing");
    let root = scratch.path();
    let failure = cli_fails(
        &scratch.data(),
        &[
            "--flanger-effect",
            &json!({
                "source": root.join("nowhere.wav"),
                "output": root.join("out.wav"),
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failure.to_lowercase().contains("nowhere"),
        "the missing source is named: {failure}"
    );
}

// ---------------------------------------------------------------------------
// The served MCP surface.
// ---------------------------------------------------------------------------

#[test]
fn the_served_mcp_surface_publishes_the_flanger() {
    let scratch = Scratch::new("mcp");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("served.wav");

    let server = Server::start(&scratch.data());

    let tools = server.tools_list();
    let listed = tools["tools"].as_array().expect("the tools are listed");
    let entry = listed
        .iter()
        .find(|tool| tool["name"] == json!("flanger_effect"))
        .expect("the flanger tool is published");
    assert!(
        entry["description"]
            .as_str()
            .expect("the tool carries a description")
            .contains("flanger"),
        "the tool describes the flanger"
    );
    let schema = &entry["inputSchema"];
    let properties = schema["properties"].as_object().expect("the schema has properties");
    for field in [
        "source",
        "output",
        "rate_hz",
        "depth_ms",
        "base_delay_ms",
        "feedback",
        "mix",
        "waveform",
        "phase",
        "link_channels",
        "stereo_spread",
        "output_gain_db",
        "peak_ceiling_db",
        "smoothing_ms",
        "resource_mode",
    ] {
        assert!(
            properties.contains_key(field),
            "the schema publishes {field}"
        );
    }
    assert!(
        properties["workers"].get("maximum").is_none(),
        "the schema does not cap the worker count: {}",
        properties["workers"]
    );
    assert!(
        properties["base_delay_ms"].get("maximum").is_none(),
        "the schema does not cap base_delay_ms: {}",
        properties["base_delay_ms"]
    );
    assert!(
        properties["depth_ms"].get("maximum").is_none(),
        "the schema does not cap depth_ms: {}",
        properties["depth_ms"]
    );
    for field in ["rate_hz", "feedback", "smoothing_ms"] {
        assert!(
            properties[field].get("maximum").is_none(),
            "the schema does not cap {field}: {}",
            properties[field]
        );
    }
    assert_eq!(
        properties["rate_hz"]["minimum"],
        json!(0),
        "the rate is held to zero hertz and no higher: {}",
        properties["rate_hz"]
    );
    for field in ["output_gain_db", "peak_ceiling_db"] {
        assert!(
            properties[field].get("minimum").is_none(),
            "the schema does not floor {field}: {}",
            properties[field]
        );
    }
    assert_eq!(
        properties["peak_ceiling_db"]["maximum"],
        json!(0),
        "the ceiling is held to full scale: {}",
        properties["peak_ceiling_db"]
    );
    for field in [
        "rate_hz",
        "depth_ms",
        "base_delay_ms",
        "feedback",
        "mix",
        "phase",
        "stereo_spread",
        "output_gain_db",
        "peak_ceiling_db",
        "smoothing_ms",
    ] {
        assert!(
            properties[field]
                .get("description")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|text| !text.is_empty()),
            "the schema names the reference {field} carries: {}",
            properties[field]
        );
    }

    let answer = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": output,
            "rate_hz": 24.0,
            "feedback": 4.0,
            "smoothing_ms": 1_500.0,
            "mix": 0.75,
            "peak_ceiling_db": -18.0,
        }),
    );
    assert_eq!(answer["isError"], json!(false), "{answer}");
    let text = answer["content"][0]["text"]
        .as_str()
        .expect("the answer carries text")
        .to_owned();
    let delivered: Value = serde_json::from_str(&text).expect("the answer is JSON");
    assert_eq!(delivered["processed"], json!(1));
    assert_eq!(delivered["action"], json!("render"));
    let report = &delivered["files"][0]["report"];
    assert!(report["ceiling_trim_db"].as_f64().unwrap() < 0.0);
    assert!(
        (report["output_peak_dbfs"].as_f64().unwrap() - peak_dbfs(&read_wav(&output))).abs() < 1e-9
    );
    assert_eq!(
        delivered["files"][0]["report"]["output_frames"],
        json!(PROGRAMME_SECONDS * RATE as usize),
        "the served run honours the request"
    );
    assert_eq!(
        delivered["files"][0]["bytes"],
        fs::metadata(&output).unwrap().len()
    );
}

#[cfg(unix)]
#[test]
fn a_post_write_metadata_error_stays_local_to_the_flanger() {
    let scratch = Scratch::new("metadata");
    let source = programme_wav(scratch.path());
    let server = Server::start(&scratch.data());

    // The same link names the directory and the destination. Publishing the
    // WAV replaces that link, so the original path can no longer be measured.
    let alias = scratch.path().join("delivery.wav");
    std::os::unix::fs::symlink(".", &alias).unwrap();
    let output = alias.join("delivery.wav");
    let failed = server.call(
        "flanger_effect",
        json!({"source": source, "output": output, "overwrite": true}),
    );
    assert!(!read_wav(&alias).samples.is_empty());
    let cause = output.metadata().unwrap_err();
    assert_eq!(failed["isError"], true, "{failed}");
    let error = failed["content"][0]["text"].as_str().unwrap();
    assert!(error.contains(&output.display().to_string()), "{error}");
    assert!(error.contains(&cause.to_string()), "{error}");

    let saved = server.call(
        "replay_save",
        json!({"duration_seconds": 1, "width": 64, "height": 48, "source_wav": source}),
    );
    assert_eq!(saved["isError"], false, "{saved}");
    let replay = Path::new(saved["structuredContent"]["saved"].as_str().unwrap());
    assert!(replay.metadata().unwrap().len() > 0);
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

    // 1. A scoped failure: feedback is below its supported minimum.
    let failed = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": refused_out,
            "feedback": -1.0,
        }),
    );
    assert_eq!(
        failed["isError"],
        json!(true),
        "the scoped failure reports isError=true: {failed}"
    );
    let err_text = failed["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        err_text.contains("feedback"),
        "the scoped failure names the offending figure: {err_text}"
    );
    assert!(
        !refused_out.exists(),
        "the scoped failure writes no delivery"
    );

    // 2. A second scoped failure: an unknown resource mode.
    let bad_mode = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": refused_mode_out,
            "resource_mode": "bogus",
        }),
    );
    assert_eq!(bad_mode["isError"], json!(true), "{bad_mode}");
    assert!(!refused_mode_out.exists());

    // 3. The same live server recovers at once.
    let recovered = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": recovered_out,
            "rate_hz": 1.0,
            "mix": 0.5,
            "resource_mode": "performance",
        }),
    );
    assert_eq!(
        recovered["isError"],
        json!(false),
        "the server recovers immediately after the scoped failures: {recovered}"
    );
    let recovered_json: Value = serde_json::from_str(
        recovered["content"][0]["text"]
            .as_str()
            .expect("the recovered answer carries text"),
    )
    .expect("the recovered answer is JSON");
    assert_eq!(recovered_json["processed"], json!(1));
    assert_eq!(recovered_json["resource_mode"], json!("performance"));
    assert!(recovered_out.exists(), "the recovered delivery is written");
    let recovered_wav = read_wav(&recovered_out);
    assert_eq!(recovered_wav.channels, 2);
    assert_eq!(
        recovered_wav.samples.len() / 2,
        PROGRAMME_SECONDS * RATE as usize
    );

    // 4. A per-request YOLO override runs, and does not change the server's
    //    own resource mode for the requests that follow.
    let yolo = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": yolo_out,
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
        "flanger_effect",
        json!({
            "source": source,
            "output": after_yolo_out,
        }),
    );
    assert_eq!(follow_up["isError"], json!(false), "{follow_up}");
    let follow_json: Value =
        serde_json::from_str(follow_up["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        follow_json["resource_mode"],
        json!("standard"),
        "the per-request YOLO does not change the server's own resource mode"
    );
    assert!(after_yolo_out.exists());
}

// ---------------------------------------------------------------------------
// The video the delivery has to carry through.
// ---------------------------------------------------------------------------

#[test]
fn the_video_is_carried_through_with_its_timing() {
    let scratch = Scratch::new("video");
    let root = scratch.path();
    let source = programme_wav(root);

    let server = Server::start(&scratch.data());

    // The product's own replay writer produces a real H.264 picture with an
    // AAC programme under it.
    let saved = server.call(
        "replay_save",
        json!({
            "duration_seconds": 2,
            "width": 64,
            "height": 48,
            "name": "flanger_input",
            "source_wav": source,
        }),
    );
    assert_eq!(saved["isError"], json!(false), "{saved}");
    let video_mp4 = PathBuf::from(
        saved["structuredContent"]["saved"]
            .as_str()
            .expect("the saved path"),
    );
    assert!(video_mp4.is_file(), "the picture is written");

    let before = cli_ok(&scratch.data(), &["--audio-master-check", &video_mp4.to_string_lossy()], &[]);
    assert_eq!(before["has_video"], json!(true), "{before}");
    let before_seconds = before["seconds"].as_f64().expect("the source seconds");

    let output = root.join("flanged-video.mp4");
    let result = flanger(
        &scratch.data(),
        &json!({
            "source": video_mp4,
            "output": output,
            "mix": 0.75,
            "rate_hz": 1.0,
        }),
    );
    assert_eq!(result["processed"], json!(1));
    let report = &result["files"][0]["report"];
    assert_eq!(
        report["video_preserved"],
        json!(true),
        "the delivery carries the picture: {report}"
    );
    assert_eq!(
        report["output_frames"],
        report["input_frames"],
        "the delivery keeps the programme's length, so the sound stays in step with the picture"
    );

    let after = cli_ok(&scratch.data(), &["--audio-master-check", &output.to_string_lossy()], &[]);
    assert_eq!(after["has_video"], json!(true), "{after}");
    let after_seconds = after["seconds"].as_f64().expect("the delivery seconds");
    assert!(
        (after_seconds - before_seconds).abs() <= 0.35,
        "the picture's timing moved from {before_seconds}s to {after_seconds}s"
    );
}

#[test]
fn multi_source_monitor_runs_without_output_directory() {
    let scratch = Scratch::new("multi-monitor");
    let root = scratch.path();
    let first = programme_wav(root);
    let second = second_programme_wav(root);

    // CLI multi-source monitor with no output or output_directory.
    let cli_result = flanger(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "hardware": false,
            "sources": [first, second],
        }),
    );
    assert_eq!(cli_result["action"], json!("monitor"));
    assert_eq!(cli_result["processed"], json!(2));
    assert_eq!(cli_result["files"].as_array().unwrap().len(), 2);

    // Served MCP multi-source monitor with no output or output_directory.
    let server = Server::start(&scratch.data());
    let answer = server.call(
        "flanger_effect",
        json!({
            "action": "monitor",
            "hardware": false,
            "sources": [first, second],
        }),
    );
    assert_eq!(answer["isError"], json!(false), "{answer}");
    let served = &answer["structuredContent"];
    assert_eq!(served["action"], json!("monitor"));
    assert_eq!(served["processed"], json!(2));
    assert_eq!(served["files"].as_array().unwrap().len(), 2);
}

#[test]
fn large_delay_without_ceiling_delivers_exact_measured_delay() {
    let scratch = Scratch::new("large-delay");
    let root = scratch.path();
    let source = burst_programme_wav(root);
    let output = root.join("delayed-120ms.wav");

    // 120 ms base delay exceeds the removed 50 ms ceiling (5,760 frames at 48 kHz).
    let result = flanger(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "base_delay_ms": 120.0,
            "depth_ms": 0.0,
            "feedback": 0.0,
            "mix": 1.0,
        }),
    );
    let report = &result["files"][0]["report"];
    assert_eq!(report["min_delay_ms"].as_f64().unwrap(), 120.0);
    assert_eq!(report["max_delay_ms"].as_f64().unwrap(), 120.0);

    let delivered = read_wav(&output);
    let origin = read_wav(&source);
    let frames = measure_delay_frames(&origin, &delivered, 8_000);
    let measured_ms = frames as f64 * 1_000.0 / f64::from(RATE);
    assert!(
        (measured_ms - 120.0).abs() <= 0.1,
        "measured {measured_ms} ms against 120 ms"
    );

    // Served MCP accepts both base_delay_ms > 50 and depth_ms > 20.
    let server = Server::start(&scratch.data());
    let swept_out = root.join("swept-large.wav");
    let answer = server.call(
        "flanger_effect",
        json!({
            "source": source,
            "output": swept_out,
            "base_delay_ms": 60.0,
            "depth_ms": 40.0,
            "rate_hz": 4.0,
            "feedback": 0.0,
            "mix": 1.0,
        }),
    );
    assert_eq!(answer["isError"], json!(false), "{answer}");
    let swept_report = &answer["structuredContent"]["files"][0]["report"];
    assert!(swept_report["min_delay_ms"].as_f64().unwrap() >= 59.5);
    assert!(swept_report["max_delay_ms"].as_f64().unwrap() >= 99.5);
}

#[test]
fn offline_render_wet_peak_matches_monitor_and_comb_wet_signal() {
    let scratch = Scratch::new("wet-peak-parity");
    let source = scratch.path().join("impulses.wav");
    let mut samples = vec![0i16; 4_800];
    samples[2_400 - 240] = 8_192;
    samples[4_799] = 16_384;
    write_wav(&source, &samples, 1, RATE);

    let output = scratch.path().join("dry-render.wav");
    let rendered = flanger(
        &scratch.data(),
        &json!({
            "action": "render",
            "source": source,
            "output": output,
            "waveform": "triangle",
            "rate_hz": 10.0,
            "base_delay_ms": 1.0,
            "depth_ms": 4.0,
            "feedback": 0.0,
            "mix": 0.0,
            "peak_ceiling_db": 0.0,
        }),
    );
    let monitored = flanger(
        &scratch.data(),
        &json!({
            "action": "monitor",
            "hardware": false,
            "source": source,
            "waveform": "triangle",
            "rate_hz": 10.0,
            "base_delay_ms": 1.0,
            "depth_ms": 4.0,
            "feedback": 0.0,
            "mix": 0.0,
        }),
    );
    let render_report = &rendered["files"][0]["report"];
    let monitor_report = &monitored["files"][0]["report"];
    let expected_wet = 20.0 * 0.25f64.log10();
    let expected_dry = 20.0 * 0.5f64.log10();
    assert!((render_report["input_peak_dbfs"].as_f64().unwrap() - expected_dry).abs() < 0.001);
    assert!((render_report["output_peak_dbfs"].as_f64().unwrap() - expected_dry).abs() < 0.001);
    assert!((render_report["wet_peak_dbfs"].as_f64().unwrap() - expected_wet).abs() < 0.001);
    assert!(
        (render_report["wet_peak_dbfs"].as_f64().unwrap()
            - monitor_report["wet_peak_dbfs"].as_f64().unwrap())
        .abs()
            < 1e-6
    );
}
