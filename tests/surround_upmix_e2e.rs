//! End-to-end coverage of the Surround Upmix operation: the compiled
//! binary's command line against generated fixture audio, the saved-settings
//! merge, the strict request contract, and the served MCP surface.
//!
//! Every claim here is measured from the shipped binary. The fixtures are
//! synthesized in this file so the suite needs no media assets, and the
//! delivered file is re-measured here with an independent implementation:
//! the channel count, the frame count and the peak are read back out of the
//! written file rather than taken from the operation's own report.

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

/// The frame count of the fixture programme.
const FRAMES: usize = PROGRAMME_SECONDS * RATE as usize;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the target directory, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("surround-upmix-scratch")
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

/// A stereo programme whose two channels hold the same dialogue, so the
/// mid carries everything and the side stays empty. A second tone that
/// only the right channel plays gives the side something to steer.
fn stereo_programme() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for index in 0..FRAMES {
        let time = index as f64 / f64::from(RATE);
        let dialogue = 0.35 * (std::f64::consts::TAU * 220.0 * time).sin();
        let right_only = 0.20 * (std::f64::consts::TAU * 1_300.0 * time).sin();
        let left = dialogue;
        let right = dialogue + right_only;
        samples.push((left * 32_767.0).round() as i16);
        samples.push((right * 32_767.0).round() as i16);
    }
    samples
}

/// A mono programme, used to prove the engine upmixes mono as well.
fn mono_programme() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES);
    for index in 0..FRAMES {
        let time = index as f64 / f64::from(RATE);
        let value = 0.35 * (std::f64::consts::TAU * 220.0 * time).sin();
        samples.push((value * 32_767.0).round() as i16);
    }
    samples
}

/// A loud programme, loud enough that the limiter has to take gain away.
fn loud_programme() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for index in 0..FRAMES {
        let time = index as f64 / f64::from(RATE);
        let value = 0.97 * (std::f64::consts::TAU * 220.0 * time).sin();
        samples.push((value * 32_767.0).round() as i16);
        samples.push((value * 32_767.0).round() as i16);
    }
    samples
}

/// A programme whose low band carries a tone of its own, so the low
/// frequency channel can be measured rather than assumed.
fn bass_programme() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for index in 0..FRAMES {
        let time = index as f64 / f64::from(RATE);
        let low = 0.50 * (std::f64::consts::TAU * 50.0 * time).sin();
        let high = 0.20 * (std::f64::consts::TAU * 500.0 * time).sin();
        samples.push(((low + high) * 32_767.0).round() as i16);
        samples.push(((low + high) * 32_767.0).round() as i16);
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

/// The programme the upmix runs against.
fn programme_wav(root: &Path) -> PathBuf {
    let path = root.join("programme.wav");
    write_wav(&path, &stereo_programme(), 2, RATE);
    path
}

/// A mono programme, used to prove the engine upmixes mono as well.
fn mono_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("mono.wav");
    write_wav(&path, &mono_programme(), 1, RATE);
    path
}

/// A second programme, used to prove a batch writes one delivery per source.
fn second_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("second.wav");
    write_wav(&path, &stereo_programme(), 2, RATE);
    path
}

/// A loud programme, used to prove the limiter takes gain away.
fn loud_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("loud.wav");
    write_wav(&path, &loud_programme(), 2, RATE);
    path
}

/// A programme with a tone of its own in the low band.
fn bass_programme_wav(root: &Path) -> PathBuf {
    let path = root.join("bass.wav");
    write_wav(&path, &bass_programme(), 2, RATE);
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
    channel_mask: Option<u32>,
}

impl Wav {
    /// The frames of one channel.
    fn channel(&self, index: usize) -> Vec<f32> {
        let channels = usize::from(self.channels);
        self.samples
            .iter()
            .skip(index)
            .step_by(channels)
            .copied()
            .collect()
    }

    /// The frame count of the file.
    fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels).max(1)
    }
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
    let mut channel_mask: Option<u32> = None;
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
            if size >= 24 {
                let cb_size = u16::from_le_bytes([bytes[body + 16], bytes[body + 17]]);
                if cb_size >= 22 {
                    channel_mask = Some(u32::from_le_bytes([
                        bytes[body + 20],
                        bytes[body + 21],
                        bytes[body + 22],
                        bytes[body + 23],
                    ]));
                }
            }
            if format == 0xfffe && size >= 26 {
                format = u16::from_le_bytes([bytes[body + 24], bytes[body + 25]]);
            }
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
            .map(|quad| {
                f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])
            })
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
        channel_mask,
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

/// The root mean square level of one channel, in decibels below full scale.
fn rms_dbfs(channel: &[f32]) -> f64 {
    if channel.is_empty() {
        return -120.0;
    }
    let sum: f64 = channel.iter().map(|value| *value as f64 * *value as f64).sum();
    let rms = (sum / channel.len() as f64).sqrt();
    if rms <= 0.0 {
        return -120.0;
    }
    20.0 * rms.log10()
}

/// The correlation of two channels, measured here rather than taken from
/// the operation's report.
fn correlation(left: &[f32], right: &[f32]) -> f64 {
    let count = left.len().min(right.len());
    if count == 0 {
        return 0.0;
    }
    let mut sum_left = 0.0f64;
    let mut sum_right = 0.0f64;
    for index in 0..count {
        sum_left += left[index] as f64;
        sum_right += right[index] as f64;
    }
    let mean_left = sum_left / count as f64;
    let mean_right = sum_right / count as f64;
    let mut cross = 0.0f64;
    let mut power_left = 0.0f64;
    let mut power_right = 0.0f64;
    for index in 0..count {
        let left_value = left[index] as f64 - mean_left;
        let right_value = right[index] as f64 - mean_right;
        cross += left_value * right_value;
        power_left += left_value * left_value;
        power_right += right_value * right_value;
    }
    if power_left <= 0.0 || power_right <= 0.0 {
        return 0.0;
    }
    cross / (power_left.sqrt() * power_right.sqrt())
}

/// The amplitude of one tone inside a channel, measured with a Goertzel
/// filter so the claim is about the delivered file and not about the
/// operation's own report.
fn tone_amplitude(channel: &[f32], rate: u32, hz: f64) -> f64 {
    let count = channel.len();
    if count == 0 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * hz / f64::from(rate);
    let coefficient = 2.0 * omega.cos();
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    for value in channel {
        let s0 = *value as f64 + coefficient * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let real = s1 - s2 * omega.cos();
    let imaginary = s2 * omega.sin();
    2.0 * (real * real + imaginary * imaginary).sqrt() / count as f64
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 2] {
    [
        "DISC_LIBRARY_SURROUND_UPMIX",
        "DISC_LIBRARY_SURROUND_UPMIX_LAYOUT",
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

/// Run one upmix request and return the operation result.
fn upmix(data: &Path, request: &Value) -> Value {
    let body = request.to_string();
    cli_ok(data, &["--surround-upmix", &body], &[])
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

/// The settings file the served product reads; line index 9 is the MCP door
/// and must be true before --serve will listen.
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
fn a_stereo_programme_is_upmixed_to_surround() {
    let scratch = Scratch::new("stereo");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("surround.wav");
    let report = root.join("surround.json");
    let before = fs::read(&source).expect("the source is read");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "report": report,
            "layout": "5.1",
        }),
    );

    assert_eq!(result["processed"], json!(1));
    assert_eq!(result["layout"], json!("5.1"));
    assert_eq!(result["mode"], json!("dpl"));
    let files = result["files"].as_array().expect("one file entry");
    assert_eq!(files.len(), 1);
    let file = &files[0];
    assert_eq!(file["source"], json!(source.display().to_string()));
    assert_eq!(file["output"], json!(output.display().to_string()));

    let body = &file["report"];
    assert_eq!(body["layout"], json!("5.1"));
    assert_eq!(body["channels"], json!(6));
    assert_eq!(body["source_channels"], json!(2));
    assert_eq!(body["sample_rate"], json!(RATE));
    assert_eq!(body["source_frames"], json!(FRAMES));
    assert_eq!(body["output_frames"], json!(FRAMES));
    assert_eq!(
        body["channel_order"],
        json!(["FL", "FR", "FC", "LFE", "SL", "SR"])
    );
    assert_eq!(
        body["channel_groups"],
        json!({
            "front": ["FL", "FR", "FC"],
            "low_frequency": ["LFE"],
            "surround": ["SL", "SR"],
        })
    );

    // The delivery is measured here, not taken from the report: it carries
    // the six channels of the layout, the rate of the source, and exactly
    // as many frames, so nothing drifts against the picture.
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 6, "the delivery carries six channels");
    assert_eq!(delivered.rate, RATE, "the delivery keeps the source rate");
    assert_eq!(
        delivered.frames(),
        FRAMES,
        "the delivery is frame for frame with the source"
    );
    assert!(
        (peak_dbfs(&delivered) - body["output_peak_dbfs"].as_f64().expect("a peak")).abs() < 0.2,
        "the reported peak is the peak of the file that was written"
    );

    // The source is untouched: the delivery was written beside it.
    assert_eq!(
        fs::read(&source).expect("the source is read again"),
        before,
        "the source is not written over"
    );

    // The written report is the same document the operation returned.
    let text = fs::read_to_string(&report).expect("the report is written");
    let written: Value = serde_json::from_str(&text).expect("the report is JSON");
    assert_eq!(written["processed"], json!(1));
    assert_eq!(written["layout"], json!("5.1"));
    assert_eq!(written["files"][0]["report"]["channels"], json!(6));
}

#[test]
fn the_layout_decides_the_channel_count() {
    let scratch = Scratch::new("layouts");
    let root = scratch.path();
    let source = programme_wav(root);

    for (layout, channels) in [
        ("2.0", 2usize),
        ("5.0", 5),
        ("5.1", 6),
        ("6.1", 7),
        ("7.1", 8),
        ("5.1.2", 8),
        ("7.1.4", 12),
    ] {
        let output = root.join(format!("{layout}.wav"));
        let result = upmix(
            &scratch.data(),
            &json!({
                "source": source,
                "output": output,
                "layout": layout,
            }),
        );
        assert_eq!(result["layout"], json!(layout));
        let delivered = read_wav(&output);
        assert_eq!(
            delivered.channels, channels as u16,
            "the {layout} layout carries {channels} channels"
        );
        assert_eq!(delivered.frames(), FRAMES, "{layout} keeps the frame count");
    }
}

#[test]
fn a_mono_programme_is_upmixed() {
    let scratch = Scratch::new("mono");
    let root = scratch.path();
    let source = mono_programme_wav(root);
    let output = root.join("mono-surround.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
        }),
    );

    assert_eq!(result["processed"], json!(1));
    assert_eq!(result["files"][0]["report"]["source_channels"], json!(1));
    assert_eq!(result["files"][0]["report"]["channels"], json!(6));
    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 6);
    assert_eq!(delivered.frames(), FRAMES);
}

#[test]
fn the_centre_carries_the_dialogue_and_the_surround_stays_apart() {
    let scratch = Scratch::new("centre");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("centred.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "center_extract": 0.9,
        }),
    );
    let body = &result["files"][0]["report"];
    assert!(
        body["measured_correlation"].as_f64().expect("a correlation") > 0.5,
        "the fixture correlates: {}",
        body["measured_correlation"]
    );

    let delivered = read_wav(&output);
    let centre = delivered.channel(2);
    let surround_left = delivered.channel(4);
    let surround_right = delivered.channel(5);
    assert!(
        rms_dbfs(&centre) > rms_dbfs(&surround_left),
        "the centre is louder than the surround: {} against {}",
        rms_dbfs(&centre),
        rms_dbfs(&surround_left)
    );
    assert!(
        rms_dbfs(&surround_left) > -80.0 && rms_dbfs(&surround_right) > -80.0,
        "the surround pair carries the ambience: {} and {}",
        rms_dbfs(&surround_left),
        rms_dbfs(&surround_right)
    );

    // The decorrelator keeps the surround pair apart, measured here.
    let surround_correlation = correlation(&surround_left, &surround_right);
    assert!(
        surround_correlation.abs() < 0.9,
        "the surround pair is decorrelated: {surround_correlation}"
    );
}

#[test]
fn the_low_frequency_channel_carries_the_low_band() {
    let scratch = Scratch::new("lfe");
    let root = scratch.path();
    let source = bass_programme_wav(root);
    let output = root.join("bass-upmix.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "lfe_source": "extract",
            "crossover_hz": 120,
            "bass_management": true,
        }),
    );
    assert_eq!(result["files"][0]["report"]["lfe_source"], json!("extract"));

    let delivered = read_wav(&output);
    let lfe = delivered.channel(3);
    let front_left = delivered.channel(0);
    let centre = delivered.channel(2);

    // The programme carries a 50 hertz tone. The low frequency channel
    // holds it, and the bass management has taken it out of the fronts.
    let in_lfe = tone_amplitude(&lfe, delivered.rate, 50.0);
    let in_front = tone_amplitude(&front_left, delivered.rate, 50.0);
    let in_centre = tone_amplitude(&centre, delivered.rate, 50.0);
    assert!(
        in_lfe > 0.05,
        "the low frequency channel carries the low band: {in_lfe}"
    );
    assert!(
        in_lfe > in_front * 4.0,
        "the low frequency channel holds what the fronts gave up: {in_lfe} against {in_front}"
    );
    assert!(
        in_front < 0.05,
        "the bass management took the low band out of the front: {in_front}"
    );
    assert!(
        in_lfe > in_centre * 4.0,
        "the low frequency channel holds what the centre gave up: {in_lfe} against {in_centre}"
    );

    // The mid band still reaches the fronts.
    let mid_in_front = tone_amplitude(&front_left, delivered.rate, 500.0);
    assert!(
        mid_in_front > 0.02,
        "the front still carries the mid band: {mid_in_front}"
    );
}

#[test]
fn the_bass_management_can_be_left_off() {
    let scratch = Scratch::new("nobass");
    let root = scratch.path();
    let source = bass_programme_wav(root);
    let output = root.join("nobass.wav");

    upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "lfe_source": "extract",
            "bass_management": false,
        }),
    );
    let delivered = read_wav(&output);
    let in_front = tone_amplitude(&delivered.channel(0), delivered.rate, 50.0);
    let in_lfe = tone_amplitude(&delivered.channel(3), delivered.rate, 50.0);
    assert!(
        in_front > 0.05,
        "without the bass management the front keeps the low band: {in_front}"
    );
    assert!(
        in_lfe > 0.05,
        "the low frequency channel still holds the low band: {in_lfe}"
    );
}

#[test]
fn the_synthesised_sub_carries_its_own_fundamental() {
    let scratch = Scratch::new("sub");
    let root = scratch.path();
    let source = mono_programme_wav(root);
    let output = root.join("sub.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "lfe_source": "synthesize",
            "sub_amount": 0.8,
        }),
    );
    let body = &result["files"][0]["report"];
    assert_eq!(body["lfe_source"], json!("synthesize"));
    let fundamental = body["sub_fundamental_hz"]
        .as_f64()
        .expect("the report carries the sub fundamental");
    assert!(
        fundamental > 20.0 && fundamental < 120.0,
        "the sub fundamental sits under the programme: {fundamental}"
    );
}

#[test]
fn the_limiter_holds_the_ceiling() {
    let scratch = Scratch::new("ceiling");
    let root = scratch.path();
    let source = loud_programme_wav(root);
    let output = root.join("limited.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "peak_ceiling_db": -6.0,
            "limiter": true,
        }),
    );
    let body = &result["files"][0]["report"];
    assert_eq!(body["limiter"], json!(true));
    assert!(
        body["input_peak_dbfs"].as_f64().expect("an input peak") > -6.0,
        "the programme starts above the ceiling: {}",
        body["input_peak_dbfs"]
    );
    let reduction = body["limiter_reduction_db"].as_f64().expect("a reduction");
    assert!(reduction < 0.0, "the limiter takes gain away: {reduction}");

    // The delivered file is measured here: it holds the ceiling.
    let delivered = read_wav(&output);
    assert!(
        peak_dbfs(&delivered) <= -5.9,
        "the delivery holds the ceiling: {}",
        peak_dbfs(&delivered)
    );
    assert_eq!(delivered.frames(), FRAMES, "the limiter adds no latency");
}

#[test]
fn the_binaural_renderer_folds_to_two_channels() {
    let scratch = Scratch::new("binaural");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("binaural.wav");

    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "7.1",
            "binaural": true,
        }),
    );
    let body = &result["files"][0]["report"];
    assert_eq!(body["binaural"], json!(true));
    assert_eq!(body["channels"], json!(2));
    assert_eq!(body["channel_order"], json!(["ear_left", "ear_right"]));

    let delivered = read_wav(&output);
    assert_eq!(delivered.channels, 2, "the binaural delivery carries two ears");
    assert_eq!(delivered.frames(), FRAMES);
}

#[test]
fn the_ambience_is_configurable() {
    let scratch = Scratch::new("ambience");
    let root = scratch.path();
    let source = programme_wav(root);

    // A dry back field and a wet one, measured from the deliveries.
    let mut levels = Vec::new();
    for (ambience, name) in [(0.0, "dry"), (0.8, "wet")] {
        let output = root.join(format!("{name}.wav"));
        let result = upmix(
            &scratch.data(),
            &json!({
                "source": source,
                "output": output,
                "layout": "5.1",
                "ambience": ambience,
            }),
        );
        assert_eq!(result["files"][0]["report"]["ambience"], json!(ambience));
        let delivered = read_wav(&output);
        levels.push(rms_dbfs(&delivered.channel(4)));
    }
    assert!(
        levels[1] > levels[0] + 3.0,
        "the ambience parameter reaches the surround bus: {} against {}",
        levels[1],
        levels[0]
    );
}

#[test]
fn the_channel_gains_are_applied() {
    let scratch = Scratch::new("gains");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("gained.wav");

    upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
            "layout": "5.1",
            "front_center_gain_db": -12.0,
            "surround_left_gain_db": 6.0,
        }),
    );
    let delivered = read_wav(&output);
    let centre = rms_dbfs(&delivered.channel(2));
    let surround_left = rms_dbfs(&delivered.channel(4));
    assert!(
        surround_left > centre + 6.0,
        "the surround gain is applied against the centre: {surround_left} against {centre}"
    );
}

#[test]
fn a_batch_writes_one_delivery_per_source() {
    let scratch = Scratch::new("batch");
    let root = scratch.path();
    let first = programme_wav(root);
    let second = second_programme_wav(root);
    let directory = root.join("deliveries");

    let result = upmix(
        &scratch.data(),
        &json!({
            "sources": [first, second],
            "output_directory": directory,
            "layout": "5.1",
        }),
    );
    assert_eq!(result["processed"], json!(2));
    let files = result["files"].as_array().expect("two file entries");
    assert_eq!(files.len(), 2);
    for file in files {
        let path = PathBuf::from(file["output"].as_str().expect("an output path"));
        assert!(path.exists(), "{} is written", path.display());
        assert_eq!(read_wav(&path).channels, 6);
    }
}

#[test]
fn the_operation_refuses_to_write_over_its_source() {
    let scratch = Scratch::new("guard");
    let root = scratch.path();
    let source = programme_wav(root);
    let before = fs::read(&source).expect("the source is read");

    let message = cli_fails(
        &scratch.data(),
        &[
            "--surround-upmix",
            &json!({"source": source, "output": source}).to_string(),
        ],
        &[],
    );
    assert!(
        message.contains("must not be the source"),
        "the refusal names the reason: {message}"
    );
    assert_eq!(
        fs::read(&source).expect("the source is read again"),
        before,
        "the source is untouched"
    );
}

#[test]
fn the_operation_refuses_an_output_that_already_stands_there() {
    let scratch = Scratch::new("existing");
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("delivery.wav");
    fs::write(&output, b"already here").expect("the output is written");

    let message = cli_fails(
        &scratch.data(),
        &[
            "--surround-upmix",
            &json!({"source": source, "output": output}).to_string(),
        ],
        &[],
    );
    assert!(
        message.contains("must be a new path"),
        "the refusal names the reason: {message}"
    );
    assert_eq!(
        fs::read(&output).expect("the output is read again"),
        b"already here",
        "the standing file is not written over"
    );
}

#[test]
fn the_operation_refuses_an_unknown_field() {
    let scratch = Scratch::new("unknown");
    let root = scratch.path();
    let source = programme_wav(root);

    let message = cli_fails(
        &scratch.data(),
        &[
            "--surround-upmix",
            &json!({
                "source": source,
                "output": root.join("delivery.wav"),
                "reverb_amount": 0.5,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        message.contains("reverb_amount"),
        "the refusal names the field: {message}"
    );
}

#[test]
fn the_operation_refuses_an_unknown_layout() {
    let scratch = Scratch::new("layout");
    let root = scratch.path();
    let source = programme_wav(root);

    let message = cli_fails(
        &scratch.data(),
        &[
            "--surround-upmix",
            &json!({
                "source": source,
                "output": root.join("delivery.wav"),
                "layout": "9.1",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        message.contains("9.1") && message.contains("layout"),
        "the refusal names the reason: {message}"
    );
}

#[test]
fn the_saved_settings_carry_the_layout() {
    let scratch = Scratch::new("settings");
    let saved = settings_set(&scratch.data(), r#"surround_upmix={"layout":"7.1"}"#);
    assert_eq!(saved["key"], json!("surround_upmix"));

    let row = settings_get(&scratch.data(), "surround_upmix");
    let document: Value = serde_json::from_str(row["value"].as_str().expect("the saved text"))
        .expect("the saved document is JSON");
    assert_eq!(document["layout"], json!("7.1"));

    // The saved layout is the one the operation uses.
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("from-settings.wav");
    let result = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": output,
        }),
    );
    assert_eq!(result["layout"], json!("7.1"));
    assert_eq!(read_wav(&output).channels, 8);

    // An explicit request field still wins over the saved document.
    let explicit = upmix(
        &scratch.data(),
        &json!({
            "source": source,
            "output": root.join("explicit.wav"),
            "layout": "5.1",
        }),
    );
    assert_eq!(explicit["layout"], json!("5.1"));
    assert_eq!(read_wav(&root.join("explicit.wav")).channels, 6);
}

#[test]
fn the_served_surface_publishes_the_operation() {
    let scratch = Scratch::new("served");
    let server = Server::start(&scratch.data());

    let tools = server.tools_list();
    let list = tools["tools"].as_array().expect("a tool list");
    let tool = list
        .iter()
        .find(|tool| tool["name"] == json!("surround_upmix"))
        .unwrap_or_else(|| panic!("the operation is published: {tools}"));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"].as_object().expect("properties");
    for field in [
        "source",
        "sources",
        "output",
        "layout",
        "mode",
        "center_extract",
        "surround_level",
        "crossover_hz",
        "binaural",
        "peak_ceiling_db",
    ] {
        assert!(
            properties.contains_key(field),
            "the schema publishes {field}: {properties:?}"
        );
    }

    // The tool runs the operation over the served surface.
    let root = scratch.path();
    let source = programme_wav(root);
    let output = root.join("served.wav");
    let answer = server.call(
        "surround_upmix",
        json!({
            "source": source,
            "output": output,
            "layout": "5.1",
        }),
    );
    let text = answer["content"][0]["text"]
        .as_str()
        .expect("the tool answers with text")
        .to_owned();
    let payload: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the tool answers with JSON: {e}: {text}"));
    assert_eq!(payload["processed"], json!(1));
    assert_eq!(payload["layout"], json!("5.1"));
    assert!(output.exists(), "the served call writes its delivery");
    let served_wav = read_wav(&output);
    assert_eq!(served_wav.channels, 6);
    assert_eq!(
        served_wav.channel_mask,
        Some(0x0000_060F),
        "served 5.1 WAV writes FL FR FC LFE SL SR channel mask"
    );

    // A scoped missing-source failure over served MCP must not write an output
    // and must leave the server live for subsequent calls.
    let missing = root.join("does-not-exist.wav");
    let bad_out = root.join("never-written.wav");
    let failure = server.call(
        "surround_upmix",
        json!({
            "source": missing,
            "output": bad_out,
            "layout": "5.1",
        }),
    );
    assert_eq!(
        failure["isError"],
        json!(true),
        "missing source returns a scoped MCP tool error: {failure}"
    );
    assert!(!bad_out.exists(), "failed call must not write a delivery");
    let post_tools = server.tools_list();
    assert!(
        post_tools["tools"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|t| t["name"] == json!("surround_upmix"))),
        "server remains healthy after scoped failure"
    );
    let recovery_out = root.join("recovered.wav");
    let recovery = server.call(
        "surround_upmix",
        json!({
            "source": source,
            "output": recovery_out,
            "layout": "7.1.4",
        }),
    );
    assert_ne!(recovery["isError"], json!(true), "{recovery}");
    let rec_wav = read_wav(&recovery_out);
    assert_eq!(rec_wav.channels, 12);
    assert_eq!(rec_wav.channel_mask, Some(0x0002_D63F));
}

#[test]
fn wav_channel_masks_match_requested_speaker_layouts() {
    let scratch = Scratch::new("channel-masks");
    let root = scratch.path();
    let source = programme_wav(root);

    let cases: &[(&str, u16, u32)] = &[
        ("5.0", 5, 0x0000_0607),
        ("5.1", 6, 0x0000_060F),
        ("6.1", 7, 0x0000_070F),
        ("7.1", 8, 0x0000_063F),
        ("5.1.2", 8, 0x0000_560F),
        ("5.1.4", 10, 0x0002_D60F),
        ("7.1.4", 12, 0x0002_D63F),
        ("5.1.6", 12, 0x000E_D60F),
        ("7.1.6", 14, 0x000E_D63F),
    ];
    for &(layout, channels, expected_mask) in cases {
        let output = root.join(format!("mask-{layout}.wav"));
        let result = upmix(
            &scratch.data(),
            &json!({
                "source": source,
                "output": output,
                "layout": layout,
            }),
        );
        assert_eq!(
            result["files"][0]["report"]["channel_mask"],
            json!(expected_mask),
            "{layout} report channel_mask"
        );
        let delivered = read_wav(&output);
        assert_eq!(delivered.channels, channels, "{layout} channels");
        assert_eq!(
            delivered.channel_mask,
            Some(expected_mask),
            "{layout} WAV header dwChannelMask must match requested speaker layout"
        );
        assert_eq!(
            expected_mask.count_ones() as u16,
            channels,
            "{layout} mask bit count"
        );
    }
    // Same-channel-count layouts write distinct masks.
    assert_ne!(
        read_wav(&root.join("mask-7.1.wav")).channel_mask,
        read_wav(&root.join("mask-5.1.2.wav")).channel_mask
    );
    assert_ne!(
        read_wav(&root.join("mask-7.1.4.wav")).channel_mask,
        read_wav(&root.join("mask-5.1.6.wav")).channel_mask
    );
}

#[test]
fn standard_memory_budget_refuses_oversized_programme_and_yolo_lifts_ceiling() {
    let scratch = Scratch::new("memory-budget");
    let data = scratch.data();
    let root = scratch.path();
    let source = programme_wav(root);

    // Configure a tight 1 MiB Standard resident-memory ceiling via saved settings.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=1048576");

    let refused_out = root.join("refused-714.wav");
    let err = cli_fails(
        &data,
        &[
            "--surround-upmix",
            &json!({
                "source": source,
                "output": refused_out,
                "layout": "7.1.4",
                "resource_mode": "standard",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        err.contains("memory") && err.contains("standard"),
        "tight Standard ceiling must refuse full-programme upmix: {err}"
    );
    assert!(
        !refused_out.exists(),
        "refused Standard upmix must not write a partial delivery"
    );

    // Per-request YOLO mode lifts the software memory ceiling and delivers valid 7.1.4 audio.
    let yolo_out = root.join("yolo-714.wav");
    let yolo = upmix(
        &data,
        &json!({
            "source": source,
            "output": yolo_out,
            "layout": "7.1.4",
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo["resource_mode"], json!("yolo"));
    let report = &yolo["files"][0]["report"];
    assert!(
        report["memory_budget_bytes"].as_u64().unwrap_or(0) > 1_048_576,
        "full-programme memory accounting must exceed the 1 MiB ceiling: {report}"
    );
    let delivered = read_wav(&yolo_out);
    assert_eq!(delivered.channels, 12);
    assert_eq!(delivered.frames(), FRAMES);
    assert_eq!(delivered.channel_mask, Some(0x0002_D63F));
}

#[test]
fn single_source_respects_runtime_workers_and_is_bit_exact() {
    let scratch = Scratch::new("single-source-workers");
    let data = scratch.data();
    let root = scratch.path();
    let source = programme_wav(root);

    let out_serial = root.join("single-w1.wav");
    let serial = upmix(
        &data,
        &json!({
            "source": source,
            "output": out_serial,
            "layout": "7.1.4",
            "workers": 1,
        }),
    );
    assert_eq!(serial["workers"], json!(1));
    assert_eq!(serial["files"][0]["report"]["processing_workers"], json!(1));

    let out_parallel = root.join("single-w4.wav");
    let parallel = upmix(
        &data,
        &json!({
            "source": source,
            "output": out_parallel,
            "layout": "7.1.4",
            "workers": 4,
        }),
    );
    assert_eq!(parallel["workers"], json!(4));
    assert_eq!(parallel["files"][0]["report"]["processing_workers"], json!(4));

    // Single-source parallel output must be bit-identical to serial output.
    let wav1 = read_wav(&out_serial);
    let wav4 = read_wav(&out_parallel);
    assert_eq!(wav1.channels, 12);
    assert_eq!(wav4.channels, 12);
    assert_eq!(wav1.channel_mask, Some(0x0002_D63F));
    assert_eq!(wav4.channel_mask, Some(0x0002_D63F));
    assert_eq!(
        wav1.samples, wav4.samples,
        "single-source workers=4 output must be bit-identical to workers=1"
    );

    // Explicit user-requested worker counts are honored without artificial clamping.
    let out_high = root.join("single-w32.wav");
    let high = upmix(
        &data,
        &json!({
            "source": source,
            "output": out_high,
            "layout": "5.1",
            "workers": 32,
        }),
    );
    assert_eq!(high["workers"], json!(32));
    assert_eq!(high["files"][0]["report"]["processing_workers"], json!(32));

    // YOLO without explicit workers uses all available CPU cores.
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let out_yolo = root.join("single-yolo.wav");
    let yolo = upmix(
        &data,
        &json!({
            "source": source,
            "output": out_yolo,
            "layout": "5.1",
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo["workers"], json!(host_cores));
    assert_eq!(
        yolo["files"][0]["report"]["processing_workers"],
        json!(host_cores)
    );
}

#[test]
fn passthrough_mode_leaves_front_channels_intact_and_non_front_channels_silent() {
    let scratch = Scratch::new("passthrough");
    let data = scratch.data();
    let root = scratch.path();
    let source = programme_wav(root);
    let src_wav = read_wav(&source);
    let src_l = src_wav.channel(0);
    let src_r = src_wav.channel(1);

    let pt_out = root.join("passthrough.wav");
    let pt_result = upmix(
        &data,
        &json!({
            "source": source,
            "output": pt_out,
            "layout": "5.1",
            "mode": "passthrough",
            "lfe_source": "off",
            "bass_management": false,
            "limiter": false,
        }),
    );
    assert_eq!(pt_result["mode"], json!("passthrough"));
    assert_eq!(
        pt_result["files"][0]["report"]["center_level_dbfs"],
        json!(-120.0)
    );
    assert_eq!(
        pt_result["files"][0]["report"]["lfe_level_dbfs"],
        json!(-120.0)
    );

    let mat_out = root.join("matrix.wav");
    let mat_result = upmix(
        &data,
        &json!({
            "source": source,
            "output": mat_out,
            "layout": "5.1",
            "mode": "matrix",
            "lfe_source": "off",
            "bass_management": false,
            "limiter": false,
        }),
    );
    assert_eq!(mat_result["mode"], json!("matrix"));

    let dpl_out = root.join("dpl.wav");
    upmix(
        &data,
        &json!({
            "source": source,
            "output": dpl_out,
            "layout": "5.1",
            "mode": "dpl",
            "lfe_source": "off",
            "bass_management": false,
            "limiter": false,
        }),
    );

    let pt_bytes = fs::read(&pt_out).expect("passthrough WAV bytes");
    let mat_bytes = fs::read(&mat_out).expect("matrix WAV bytes");
    let dpl_bytes = fs::read(&dpl_out).expect("dpl WAV bytes");
    assert_ne!(pt_bytes, mat_bytes, "passthrough must not be identical to matrix");
    assert_ne!(pt_bytes, dpl_bytes, "passthrough must not be identical to dpl");
    assert_ne!(mat_bytes, dpl_bytes, "matrix must differ from decorrelated dpl");

    let pt_wav = read_wav(&pt_out);
    assert_eq!(pt_wav.channels, 6);
    assert_eq!(pt_wav.frames(), FRAMES);
    let fl = pt_wav.channel(0);
    let fr = pt_wav.channel(1);
    for i in 0..FRAMES {
        assert!(
            (fl[i] - src_l[i]).abs() < 1e-4,
            "passthrough FL drifted from source at frame {i}: {} vs {}",
            fl[i],
            src_l[i]
        );
        assert!(
            (fr[i] - src_r[i]).abs() < 1e-4,
            "passthrough FR drifted from source at frame {i}: {} vs {}",
            fr[i],
            src_r[i]
        );
    }
    for (idx, name) in [(2, "FC"), (3, "LFE"), (4, "SL"), (5, "SR")] {
        let level = rms_dbfs(&pt_wav.channel(idx));
        assert!(
            level <= -119.0,
            "passthrough {name} channel must be silent, measured {level} dBFS"
        );
    }

    // Matrix mode must actually populate center and surround channels.
    let mat_wav = read_wav(&mat_out);
    assert!(
        rms_dbfs(&mat_wav.channel(2)) > -35.0,
        "matrix FC must carry extracted centre: {}",
        rms_dbfs(&mat_wav.channel(2))
    );
    assert!(
        rms_dbfs(&mat_wav.channel(4)) > -45.0 && rms_dbfs(&mat_wav.channel(5)) > -45.0,
        "matrix SL/SR must carry surround signal"
    );

    // Passthrough on 7.1.4 with default LFE/bass management enabled must still
    // leave all 10 non-front channels completely silent.
    let pt_714 = root.join("passthrough-714.wav");
    upmix(
        &data,
        &json!({
            "source": source,
            "output": pt_714,
            "layout": "7.1.4",
            "mode": "passthrough",
            "limiter": false,
        }),
    );
    let wav_714 = read_wav(&pt_714);
    assert_eq!(wav_714.channels, 12);
    assert!(rms_dbfs(&wav_714.channel(0)) > -20.0);
    assert!(rms_dbfs(&wav_714.channel(1)) > -20.0);
    for ch in 2..12 {
        assert!(
            rms_dbfs(&wav_714.channel(ch)) <= -119.0,
            "7.1.4 passthrough channel {ch} must be silent"
        );
    }
}

#[test]
fn dsp_parameters_are_configurable_across_cli_settings_and_served_mcp() {
    let scratch = Scratch::new("dsp-config");
    let data = scratch.data();
    let root = scratch.path();

    // Rich stereo fixture with low bass, mid dialogue, stereo side, and high air.
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for i in 0..FRAMES {
        let t = i as f64 / f64::from(RATE);
        let env = if (i / 4_800) % 2 == 0 { 1.0 } else { 0.25 };
        let low = 0.35 * (std::f64::consts::TAU * 75.0 * t).sin();
        let mid = 0.30 * env * (std::f64::consts::TAU * 330.0 * t).sin();
        let high = 0.25 * (std::f64::consts::TAU * 4_500.0 * t).sin();
        let side = 0.25 * (std::f64::consts::TAU * 1_200.0 * t).sin();
        samples.push(((low + mid + high) * 32_767.0).round() as i16);
        samples.push(((low + mid + high + side) * 32_767.0).round() as i16);
    }
    let source = root.join("rich.wav");
    write_wav(&source, &samples, 2, RATE);

    let default_out = root.join("dsp-default.wav");
    let default_res = upmix(
        &data,
        &json!({
            "source": source,
            "output": default_out,
            "layout": "7.1.6",
            "lfe_source": "synthesize",
            "peak_ceiling_db": -6.0,
            "limiter": true,
        }),
    );
    let default_wav = read_wav(&default_out);

    let tuned_out = root.join("dsp-tuned.wav");
    let tuned_res = upmix(
        &data,
        &json!({
            "source": source,
            "output": tuned_out,
            "layout": "7.1.6",
            "lfe_source": "synthesize",
            "peak_ceiling_db": -6.0,
            "limiter": true,
            "center_gain_db": -9.0,
            "correlation_window_ms": 10.0,
            "correlation_smooth_ms": 5.0,
            "surround_side_gain": 1.6,
            "modulation_depth_ms": 10.0,
            "modulation_hz": 3.5,
            "surround_side_offset_ms": 6.5,
            "back_delay_ms": 22.0,
            "back_share": 1.3,
            "height_delay_ms": 16.0,
            "height_corner_hz": 5000.0,
            "height_front_share": 0.4,
            "height_middle_share": 1.4,
            "height_rear_share": 1.2,
            "sub_fundamental_min_hz": 30.0,
            "sub_fundamental_max_hz": 200.0,
            "sub_envelope_ms": 180.0,
            "limiter_lookahead_ms": 18.0,
            "limiter_release_ms": 300.0,
        }),
    );
    let report = &tuned_res["files"][0]["report"];
    assert_eq!(report["center_gain_db"], json!(-9.0));
    assert_eq!(report["correlation_window_ms"], json!(10.0));
    assert_eq!(report["correlation_smooth_ms"], json!(5.0));
    assert_eq!(report["surround_side_gain"], json!(1.6));
    assert_eq!(report["modulation_depth_ms"], json!(10.0));
    assert_eq!(report["modulation_hz"], json!(3.5));
    assert_eq!(report["surround_side_offset_ms"], json!(6.5));
    assert_eq!(report["back_delay_ms"], json!(22.0));
    assert_eq!(report["back_share"], json!(1.3));
    assert_eq!(report["height_delay_ms"], json!(16.0));
    assert_eq!(report["height_corner_hz"], json!(5000.0));
    assert_eq!(report["height_front_share"], json!(0.4));
    assert_eq!(report["height_middle_share"], json!(1.4));
    assert_eq!(report["height_rear_share"], json!(1.2));
    assert_eq!(report["sub_fundamental_min_hz"], json!(30.0));
    assert_eq!(report["sub_fundamental_max_hz"], json!(200.0));
    assert_eq!(report["sub_envelope_ms"], json!(180.0));
    assert_eq!(report["limiter_lookahead_ms"], json!(18.0));
    assert_eq!(report["limiter_release_ms"], json!(300.0));

    let tuned_wav = read_wav(&tuned_out);
    assert_eq!(tuned_wav.channels, 14);
    assert_ne!(
        default_wav.samples, tuned_wav.samples,
        "configured DSP parameters must produce audibly distinct output"
    );
    // Center gain of -9 dB must lower reported and delivered center level.
    assert!(
        report["center_level_dbfs"].as_f64().unwrap()
            < default_res["files"][0]["report"]["center_level_dbfs"]
                .as_f64()
                .unwrap()
                - 6.0,
        "center_gain_db=-9 must reduce centre level"
    );
    // Height rear share increased (0.4 -> 1.2) vs front share reduced (1.0 -> 0.4)
    // must invert the rear/front height RMS relationship.
    let def_hf = rms_dbfs(&default_wav.channel(8));
    let def_hr = rms_dbfs(&default_wav.channel(12));
    let tun_hf = rms_dbfs(&tuned_wav.channel(8));
    let tun_hr = rms_dbfs(&tuned_wav.channel(12));
    assert!(def_hf > def_hr, "default HFL ({def_hf}) > HRL ({def_hr})");
    assert!(tun_hr > tun_hf, "tuned HRL ({tun_hr}) > HFL ({tun_hf})");

    // Saved settings persist the new DSP parameters and apply them to runs.
    settings_set(
        &data,
        r#"surround_upmix={"back_delay_ms":19.0,"height_corner_hz":3200.0,"limiter_release_ms":140.0}"#,
    );
    let from_settings_out = root.join("from-dsp-settings.wav");
    let from_settings = upmix(
        &data,
        &json!({
            "source": source,
            "output": from_settings_out,
            "layout": "7.1.2",
        }),
    );
    let rep_s = &from_settings["files"][0]["report"];
    assert_eq!(rep_s["back_delay_ms"], json!(19.0));
    assert_eq!(rep_s["height_corner_hz"], json!(3200.0));
    assert_eq!(rep_s["limiter_release_ms"], json!(140.0));

    // Invalid inverted sub search range is refused cleanly without writing output.
    let bad_sub_out = root.join("bad-sub.wav");
    let bad_err = cli_fails(
        &data,
        &[
            "--surround-upmix",
            &json!({
                "source": source,
                "output": bad_sub_out,
                "sub_fundamental_min_hz": 200.0,
                "sub_fundamental_max_hz": 100.0,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        bad_err.contains("sub_fundamental_min_hz"),
        "expected sub range refusal: {bad_err}"
    );
    assert!(!bad_sub_out.exists());

    // Served MCP surface publishes all new DSP properties and accepts them in calls.
    let server = Server::start(&data);
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("surround_upmix"))
        .unwrap();
    let props = tool["inputSchema"]["properties"].as_object().unwrap();
    for key in [
        "correlation_window_ms",
        "correlation_smooth_ms",
        "surround_side_gain",
        "modulation_depth_ms",
        "modulation_hz",
        "surround_side_offset_ms",
        "back_delay_ms",
        "back_share",
        "height_delay_ms",
        "height_corner_hz",
        "height_front_share",
        "height_middle_share",
        "height_rear_share",
        "sub_fundamental_min_hz",
        "sub_fundamental_max_hz",
        "sub_envelope_ms",
        "binaural_notch_depth",
        "limiter_lookahead_ms",
        "limiter_release_ms",
    ] {
        assert!(props.contains_key(key), "MCP schema missing {key}");
    }
    let mcp_out = root.join("mcp-dsp.wav");
    let mcp_ans = server.call(
        "surround_upmix",
        json!({
            "source": source,
            "output": mcp_out,
            "layout": "5.1.2",
            "modulation_depth_ms": 8.0,
            "modulation_hz": 2.0,
            "surround_side_offset_ms": 4.0,
            "height_corner_hz": 3500.0,
            "limiter_lookahead_ms": 12.0,
            "limiter_release_ms": 150.0,
        }),
    );
    assert_ne!(mcp_ans["isError"], json!(true), "{mcp_ans}");
    let mcp_payload: Value =
        serde_json::from_str(mcp_ans["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        mcp_payload["files"][0]["report"]["modulation_depth_ms"],
        json!(8.0)
    );
    assert_eq!(
        mcp_payload["files"][0]["report"]["limiter_lookahead_ms"],
        json!(12.0)
    );
    assert!(mcp_out.exists());
}
