//! End-to-end coverage of the Spectral Audio Editor operation: the compiled
//! binary's command line against a synthesized stereo fixture, the rendered
//! exports read back and measured, the session lifecycle, the saved-settings
//! and environment merge, and the served MCP surface. Every claim here is
//! measured from the shipped binary; the fixture is synthesized in this file
//! so the suite needs no media assets.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture's sample rate.
const RATE: u32 = 44_100;
/// One second of stereo material: 44100 frames per channel.
const FRAMES: usize = 44_100;
/// The left channel's tone and amplitude.
const LEFT_HZ: f64 = 440.0;
const LEFT_AMPLITUDE: f64 = 0.5;
/// The right channel's tone and amplitude.
const RIGHT_HZ: f64 = 1000.0;
const RIGHT_AMPLITUDE: f64 = 0.3;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("spectral-audio-editor-scratch")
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

/// One second of stereo material: a 440 Hz tone at 0.5 on the left and a
/// 1000 Hz tone at 0.3 on the right, interleaved as 16-bit PCM.
fn stereo_fixture_samples() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for frame in 0..FRAMES {
        let time = frame as f64 / f64::from(RATE);
        let left = (std::f64::consts::TAU * LEFT_HZ * time).sin() * LEFT_AMPLITUDE;
        let right = (std::f64::consts::TAU * RIGHT_HZ * time).sin() * RIGHT_AMPLITUDE;
        samples.push((left * 32_767.0).round() as i16);
        samples.push((right * 32_767.0).round() as i16);
    }
    samples
}

/// The stereo fixture, written once per scratch folder.
fn stereo_fixture(root: &Path) -> PathBuf {
    let path = root.join("stereo_fixture.wav");
    let samples = stereo_fixture_samples();
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&RATE.to_le_bytes());
    data.extend_from_slice(&(RATE * 4).to_le_bytes());
    data.extend_from_slice(&4u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in &samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&path, data).expect("the stereo fixture is written");
    path
}

/// Read a RIFF/WAVE file back into per-channel float samples, decoding both
/// the 16-bit PCM the fixture uses and the IEEE float the product exports.
fn read_wav(path: &Path) -> (u32, usize, Vec<Vec<f32>>) {
    let bytes = fs::read(path)
        .unwrap_or_else(|error| panic!("{} must be readable: {error}", path.display()));
    assert!(bytes.len() > 12, "{} carries a header", path.display());
    assert_eq!(&bytes[0..4], b"RIFF", "{} is a RIFF file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE", "{} is a WAVE file", path.display());
    let mut offset = 12usize;
    let mut format = 0u16;
    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data: Vec<u8> = Vec::new();
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let end = (offset + 8 + size).min(bytes.len());
        let payload = &bytes[offset + 8..end];
        match id {
            b"fmt " => {
                assert!(payload.len() >= 16, "the fmt chunk is complete");
                format = u16::from_le_bytes([payload[0], payload[1]]);
                channels = u16::from_le_bytes([payload[2], payload[3]]) as usize;
                sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                bits = u16::from_le_bytes([payload[14], payload[15]]);
            }
            b"data" => data = payload.to_vec(),
            _ => {}
        }
        offset += 8 + size + (size & 1);
    }
    assert!(channels > 0 && sample_rate > 0, "the fmt chunk was found");
    let mut flat: Vec<f32> = Vec::with_capacity(data.len() / 2);
    match (format, bits) {
        (1, 16) => {
            for chunk in data.chunks_exact(2) {
                let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
                flat.push(f32::from(sample) / 32_768.0);
            }
        }
        (3, 32) => {
            for chunk in data.chunks_exact(4) {
                flat.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        (other, depth) => panic!("{} holds format {other} at {depth} bits", path.display()),
    }
    let mut per_channel = vec![Vec::new(); channels];
    for (index, value) in flat.iter().enumerate() {
        per_channel[index % channels].push(*value);
    }
    (sample_rate, channels, per_channel)
}

// ---------------------------------------------------------------------------
// Measurement helpers.
// ---------------------------------------------------------------------------

/// The power of one frequency in a segment, measured with a Goertzel
/// transform. Only ratios between two measurements of the same frequency are
/// asserted, so the normalization constant cancels.
fn goertzel_power(samples: &[f32], sample_rate: u32, frequency: f64) -> f64 {
    let count = samples.len();
    if count == 0 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * frequency / f64::from(sample_rate);
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &value in samples {
        let s0 = f64::from(value) + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    let count_f64 = count as f64;
    (power / (count_f64 * count_f64)).max(0.0)
}

/// The samples of one channel between two times, in milliseconds.
fn segment(samples: &[f32], start_ms: f64, end_ms: f64) -> Vec<f32> {
    let rate = f64::from(RATE);
    let start = (start_ms * rate / 1000.0)
        .round()
        .clamp(0.0, samples.len() as f64) as usize;
    let end = (end_ms * rate / 1000.0)
        .round()
        .clamp(start as f64, samples.len() as f64) as usize;
    samples[start..end].to_vec()
}

/// The root-mean-square level of a segment.
fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum();
    (sum / samples.len() as f64).sqrt()
}

/// The fixture's per-channel float view, the baseline every ratio compares
/// against.
fn fixture_channels() -> (Vec<f32>, Vec<f32>) {
    let samples = stereo_fixture_samples();
    let mut left = Vec::with_capacity(FRAMES);
    let mut right = Vec::with_capacity(FRAMES);
    for pair in samples.chunks_exact(2) {
        left.push(f32::from(pair[0]) / 32_768.0);
        right.push(f32::from(pair[1]) / 32_768.0);
    }
    (left, right)
}

fn approx(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-3
}

fn between(actual: f64, low: f64, high: f64) -> bool {
    actual >= low && actual <= high
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 5] {
    [
        "DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR",
        "DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_FFT_SIZE",
        "DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_HOP_SIZE",
        "DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_FADE_MS",
        "DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_HISTORY_LIMIT",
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

fn spectral_request(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let mut all = vec!["--spectral-audio-editor"];
    all.extend(args);
    cli_ok(data, &all, envs)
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
// The analysis.
// ---------------------------------------------------------------------------

#[test]
fn analyze_reports_the_multichannel_spectrum() {
    let scratch = Scratch::new("analyze");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();

    let answer = spectral_request(
        root,
        &[&format!(r#"{{"action":"analyze","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(answer["action"], json!("analyze"));
    assert_eq!(answer["source"], json!(source));
    assert_eq!(answer["track"], json!(0));
    assert_eq!(answer["sample_rate"], json!(RATE));
    assert_eq!(answer["channels"], json!(2));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert!(approx(
        answer["duration_seconds"].as_f64().expect("a duration"),
        1.0
    ));

    let spectrogram = &answer["spectrogram"];
    assert_eq!(spectrogram["fft_size"], json!(2048));
    assert_eq!(spectrogram["hop_size"], json!(512));
    assert_eq!(spectrogram["window"], json!("sqrt-hann"));
    assert_eq!(spectrogram["bin_count"], json!(1025));
    assert!(spectrogram["frame_count"].as_u64().expect("a frame count") > 0);
    // 22050 Hz of Nyquist over 1024 bins resolves 21.533 Hz per bin.
    assert!(approx(
        spectrogram["bin_resolution_hz"]
            .as_f64()
            .expect("a resolution"),
        22_050.0 / 1024.0
    ));

    let reports = answer["channel_reports"]
        .as_array()
        .expect("two channel reports");
    assert_eq!(reports.len(), 2);
    for (index, report) in reports.iter().enumerate() {
        assert_eq!(report["channel"], json!(index));
        assert!(report["peak_dbfs"].as_f64().expect("a peak").is_finite());
        assert!(report["rms_dbfs"].as_f64().expect("an rms").is_finite());
        assert!(report["integrated_lufs"]
            .as_f64()
            .expect("a lufs")
            .is_finite());
        assert!(report["true_peak_dbfs"]
            .as_f64()
            .expect("a true peak")
            .is_finite());
    }
    // Each channel's loudest frequency is its own tone, within one bin.
    let left_peak = reports[0]["peak_frequency_hz"]
        .as_f64()
        .expect("a peak frequency");
    let right_peak = reports[1]["peak_frequency_hz"]
        .as_f64()
        .expect("a peak frequency");
    assert!(
        (left_peak - LEFT_HZ).abs() < 50.0,
        "the left channel peaks near 440 Hz, measured {left_peak}"
    );
    assert!(
        (right_peak - RIGHT_HZ).abs() < 50.0,
        "the right channel peaks near 1000 Hz, measured {right_peak}"
    );
    // The measured levels sit at the fixture's amplitudes.
    let left_db = reports[0]["peak_dbfs"].as_f64().expect("a peak");
    let right_db = reports[1]["peak_dbfs"].as_f64().expect("a peak");
    assert!(
        between(
            left_db,
            20.0 * LEFT_AMPLITUDE.log10() - 0.5,
            20.0 * LEFT_AMPLITUDE.log10() + 0.5
        ),
        "the left peak is near -6 dBFS, measured {left_db}"
    );
    assert!(
        between(
            right_db,
            20.0 * RIGHT_AMPLITUDE.log10() - 0.5,
            20.0 * RIGHT_AMPLITUDE.log10() + 0.5
        ),
        "the right peak is near -10.5 dBFS, measured {right_db}"
    );

    // A fresh source carries no session.
    assert_eq!(answer["edits"], json!(0));
    assert_eq!(answer["selection"], json!(Value::Null));
}

// ---------------------------------------------------------------------------
// The edits, measured from the exported audio.
// ---------------------------------------------------------------------------

#[test]
fn attenuate_lowers_only_the_selected_band() {
    let scratch = Scratch::new("attenuate");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let output = root.join("attenuated.wav");

    let edited = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"attenuate","source":"{source}","channel":0,"start_ms":200,"end_ms":800,"low_hz":400,"high_hz":480,"gain_db":-20}}"#
        )],
        &[],
    );
    assert_eq!(edited["action"], json!("attenuate"));
    assert_eq!(edited["edits"], json!(1));
    let edit = &edited["edit"];
    assert_eq!(edit["kind"], json!("attenuate"));
    assert_eq!(edit["gain_db"], json!(-20.0));
    assert_eq!(edit["selection"]["channel"], json!(0));
    assert_eq!(edit["selection"]["start_ms"], json!(200.0));
    assert_eq!(edit["selection"]["end_ms"], json!(800.0));
    assert_eq!(edit["selection"]["low_hz"], json!(400.0));
    assert_eq!(edit["selection"]["high_hz"], json!(480.0));

    let receipt = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            output.display()
        )],
        &[],
    );
    assert_eq!(receipt["action"], json!("export"));
    assert_eq!(receipt["streaming"], json!(true));

    let (rate, channels, exported) = read_wav(&output);
    assert_eq!(rate, RATE);
    assert_eq!(channels, 2);
    let (fixture_left, fixture_right) = fixture_channels();

    // The left channel's 440 Hz tone drops by the -20 dB gain inside the
    // selection's interior, well clear of the fade boundaries.
    let interior = (300.0, 700.0);
    let before = goertzel_power(
        &segment(&fixture_left, interior.0, interior.1),
        RATE,
        LEFT_HZ,
    );
    let after = goertzel_power(
        &segment(&exported[0], interior.0, interior.1),
        RATE,
        LEFT_HZ,
    );
    assert!(before > 0.0, "the fixture carries the tone");
    let ratio = after / before;
    assert!(
        between(ratio, 0.002, 0.05),
        "the attenuated tone power is near 1 percent, measured {ratio}"
    );
    // The band RMS falls by the same amplitude gain.
    let rms_ratio = rms(&segment(&exported[0], interior.0, interior.1))
        / rms(&segment(&fixture_left, interior.0, interior.1));
    assert!(
        between(rms_ratio, 0.05, 0.2),
        "the attenuated band amplitude is near 0.1, measured {rms_ratio}"
    );

    // The right channel is untouched: its 1000 Hz tone holds its level.
    let right_before = goertzel_power(
        &segment(&fixture_right, interior.0, interior.1),
        RATE,
        RIGHT_HZ,
    );
    let right_after = goertzel_power(
        &segment(&exported[1], interior.0, interior.1),
        RATE,
        RIGHT_HZ,
    );
    let right_ratio = right_after / right_before;
    assert!(
        between(right_ratio, 0.8, 1.25),
        "the untouched channel holds its level, measured {right_ratio}"
    );

    // The left channel outside the time selection is untouched as well.
    for outside in [(10.0, 150.0), (850.0, 990.0)] {
        let held = goertzel_power(&segment(&fixture_left, outside.0, outside.1), RATE, LEFT_HZ);
        let kept = goertzel_power(&segment(&exported[0], outside.0, outside.1), RATE, LEFT_HZ);
        let held_ratio = kept / held;
        assert!(
            between(held_ratio, 0.8, 1.25),
            "the time region {outside:?} outside the selection is untouched, measured {held_ratio}"
        );
    }
}

#[test]
fn remove_silences_the_selected_time_region() {
    let scratch = Scratch::new("remove");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let output = root.join("removed.wav");

    let edited = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"remove","source":"{source}","start_ms":400,"end_ms":600}}"#
        )],
        &[],
    );
    assert_eq!(edited["action"], json!("remove"));
    assert_eq!(edited["edits"], json!(1));
    assert_eq!(edited["edit"]["kind"], json!("remove"));
    // No channel names every channel; no band names the whole spectrum.
    assert_eq!(edited["edit"]["selection"]["channel"], json!(Value::Null));
    assert_eq!(edited["edit"]["selection"]["low_hz"], json!(0.0));
    assert_eq!(edited["edit"]["selection"]["high_hz"], json!(Value::Null));

    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            output.display()
        )],
        &[],
    );

    let (_rate, _channels, exported) = read_wav(&output);
    let (fixture_left, fixture_right) = fixture_channels();

    // The interior of the selection is silent on both channels: every frame
    // covering these samples has its centre inside the selection at full
    // weight, and its magnitude was zeroed.
    for channel in [&exported[0], &exported[1]] {
        let inside = segment(channel, 440.0, 560.0);
        let level = rms(&inside);
        assert!(
            level < 0.002,
            "the removed region is silent, measured RMS {level}"
        );
    }

    // The tones outside the selection hold their levels on both channels.
    for (channel_index, tone) in [LEFT_HZ, RIGHT_HZ].into_iter().enumerate() {
        for outside in [(20.0, 350.0), (650.0, 980.0)] {
            let before = goertzel_power(
                &segment(
                    &[&fixture_left, &fixture_right][channel_index],
                    outside.0,
                    outside.1,
                ),
                RATE,
                tone,
            );
            let after = goertzel_power(
                &segment(&exported[channel_index], outside.0, outside.1),
                RATE,
                tone,
            );
            let ratio = after / before;
            assert!(
                between(ratio, 0.8, 1.25),
                "channel {channel_index} holds its tone outside the removal at {outside:?}, measured {ratio}"
            );
        }
    }
}

#[test]
fn heal_rebuilds_the_selected_band_from_its_edges() {
    let scratch = Scratch::new("heal");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();

    // Healing a band the tone does not live in leaves the tone alone.
    let off_band = root.join("healed_off_band.wav");
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"heal","source":"{source}","channel":0,"start_ms":0,"end_ms":1000,"low_hz":2000,"high_hz":3000}}"#
        )],
        &[],
    );
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            off_band.display()
        )],
        &[],
    );
    let (_, _, exported_off_band) = read_wav(&off_band);
    let (fixture_left, fixture_right) = fixture_channels();
    let held = goertzel_power(&segment(&fixture_left, 20.0, 980.0), RATE, LEFT_HZ);
    let kept = goertzel_power(&segment(&exported_off_band[0], 20.0, 980.0), RATE, LEFT_HZ);
    let held_ratio = kept / held;
    assert!(
        between(held_ratio, 0.9, 1.1),
        "healing a band away from the tone leaves it alone, measured {held_ratio}"
    );
    let right_held = goertzel_power(&segment(&fixture_right, 20.0, 980.0), RATE, RIGHT_HZ);
    let right_kept = goertzel_power(&segment(&exported_off_band[1], 20.0, 980.0), RATE, RIGHT_HZ);
    assert!(
        between(right_kept / right_held, 0.9, 1.1),
        "the right channel is untouched"
    );

    // Healing the tone's own band replaces its peak with the interpolated
    // neighbourhood: the tone drops but is not silenced, which is what
    // separates healing from removal.
    let on_band = root.join("healed_on_band.wav");
    let healed = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"heal","source":"{source}","channel":0,"start_ms":0,"end_ms":1000,"low_hz":420,"high_hz":460}}"#
        )],
        &[],
    );
    assert_eq!(healed["edits"], json!(2));
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            on_band.display()
        )],
        &[],
    );
    let (_, _, exported_on_band) = read_wav(&on_band);
    let healed_power = goertzel_power(&segment(&exported_on_band[0], 20.0, 980.0), RATE, LEFT_HZ);
    assert!(
        healed_power > 0.0,
        "the healed band is not silent: {healed_power}"
    );
    assert!(
        healed_power < held * 0.9,
        "the healed band lost its peak, measured {healed_power} against {held}"
    );
    // Healing rebuilds the notched bins from their neighbours instead of
    // dropping them. The notched bins held nearly all of the tone, so the
    // healed level lands at the neighbourhood's, a small fraction of the
    // source; the contract is the separation from what a removal leaves, so
    // the same band is removed on a reset session and the two measured.
    let healed_left_rms = rms(&segment(&exported_on_band[0], 20.0, 980.0));
    spectral_request(
        root,
        &[&format!(r#"{{"action":"reset","source":"{source}"}}"#)],
        &[],
    );
    let removed = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"remove","source":"{source}","channel":0,"start_ms":0,"end_ms":1000,"low_hz":420,"high_hz":460}}"#
        )],
        &[],
    );
    assert_eq!(removed["edits"], json!(1));
    let removed_path = root.join("removed_band.wav");
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            removed_path.display()
        )],
        &[],
    );
    let (_, _, exported_removed) = read_wav(&removed_path);
    let removed_left_rms = rms(&segment(&exported_removed[0], 20.0, 980.0));
    assert!(
        healed_left_rms > 3.0 * removed_left_rms,
        "the healed band is not well clear of the removal floor: {healed_left_rms} against {removed_left_rms}"
    );
    let right_healed = goertzel_power(&segment(&exported_on_band[1], 20.0, 980.0), RATE, RIGHT_HZ);
    assert!(
        between(right_healed / right_held, 0.9, 1.1),
        "the right channel is untouched by the second heal, measured {}",
        right_healed / right_held
    );
}

#[test]
fn undo_and_redo_move_the_edit_script() {
    let scratch = Scratch::new("undo_redo");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();

    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"attenuate","source":"{source}","channel":0,"start_ms":200,"end_ms":800,"low_hz":400,"high_hz":480,"gain_db":-20}}"#
        )],
        &[],
    );
    let status = spectral_request(
        root,
        &[&format!(r#"{{"action":"status","source":"{source}"}}"#)],
        &[],
    );
    let session = &status["session"];
    assert_eq!(session["edits"].as_array().expect("the edits").len(), 1);
    assert_eq!(session["redo"].as_array().expect("the redo stack").len(), 0);

    let undone = spectral_request(
        root,
        &[&format!(r#"{{"action":"undo","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(undone["action"], json!("undo"));
    assert_eq!(undone["undone"]["kind"], json!("attenuate"));
    assert_eq!(undone["edits"], json!(0));
    assert_eq!(undone["redo"], json!(1));

    let restored = root.join("restored.wav");
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            restored.display()
        )],
        &[],
    );
    let (_, _, exported) = read_wav(&restored);
    let (fixture_left, _) = fixture_channels();
    let before = goertzel_power(&segment(&fixture_left, 300.0, 700.0), RATE, LEFT_HZ);
    let after = goertzel_power(&segment(&exported[0], 300.0, 700.0), RATE, LEFT_HZ);
    let ratio = after / before;
    assert!(
        between(ratio, 0.8, 1.25),
        "undo restores the source level, measured {ratio}"
    );

    let redone = spectral_request(
        root,
        &[&format!(r#"{{"action":"redo","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(redone["action"], json!("redo"));
    assert_eq!(redone["redone"]["kind"], json!("attenuate"));
    assert_eq!(redone["edits"], json!(1));
    assert_eq!(redone["redo"], json!(0));

    let attenuated_again = root.join("attenuated_again.wav");
    spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            attenuated_again.display()
        )],
        &[],
    );
    let (_, _, exported_again) = read_wav(&attenuated_again);
    let after_again = goertzel_power(&segment(&exported_again[0], 300.0, 700.0), RATE, LEFT_HZ);
    let ratio_again = after_again / before;
    assert!(
        between(ratio_again, 0.002, 0.05),
        "redo re-applies the attenuation, measured {ratio_again}"
    );

    // An empty session refuses both directions.
    spectral_request(
        root,
        &[&format!(r#"{{"action":"reset","source":"{source}"}}"#)],
        &[],
    );
    let empty_undo = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"undo","source":"{source}"}}"#),
        ],
        &[],
    );
    assert!(
        empty_undo.contains("No spectral editing session exists"),
        "undo without a session says so: {empty_undo}"
    );
}

// ---------------------------------------------------------------------------
// The receipt actions.
// ---------------------------------------------------------------------------

#[test]
fn preview_returns_an_honest_receipt() {
    let scratch = Scratch::new("preview");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();

    let receipt = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"preview","source":"{source}","hardware":false}}"#
        )],
        &[],
    );
    assert_eq!(receipt["action"], json!("preview"));
    assert_eq!(receipt["source"], json!(source));
    let backend = receipt["backend"].as_str().expect("a backend name");
    assert!(!backend.is_empty(), "the backend is named: {backend}");
    assert_eq!(receipt["hardware_active"], json!(false));
    assert_eq!(receipt["sample_rate"], json!(RATE));
    assert_eq!(receipt["channels"], json!(2));
    assert_eq!(receipt["frames"], json!(FRAMES));
    assert_eq!(receipt["samples_written"], json!(FRAMES as u64));
    assert!(approx(
        receipt["duration_seconds"].as_f64().expect("a duration"),
        1.0
    ));
    // The loudest sample is the left tone at 0.5 full scale.
    let peak = receipt["peak_dbfs"].as_f64().expect("a peak");
    assert!(
        between(
            peak,
            20.0 * LEFT_AMPLITUDE.log10() - 0.5,
            20.0 * LEFT_AMPLITUDE.log10() + 0.5
        ),
        "the preview peak is the fixture's, measured {peak}"
    );
    assert_eq!(receipt["edits"], json!(0));
}

#[test]
fn export_streams_wav_and_reads_back() {
    let scratch = Scratch::new("export");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let output = root.join("copy.wav");

    let receipt = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
            output.display()
        )],
        &[],
    );
    assert_eq!(receipt["action"], json!("export"));
    assert_eq!(receipt["format"], json!("wav"));
    assert_eq!(receipt["frames"], json!(FRAMES));
    assert_eq!(receipt["channels"], json!(2));
    assert_eq!(receipt["sample_rate"], json!(RATE));
    assert_eq!(receipt["streaming"], json!(true));
    assert_eq!(receipt["writer"], json!("streaming-wav"));
    // The streaming writer counts the sample bytes it streamed; the file
    // carries the 44-byte RIFF header on top of them.
    let bytes_written = receipt["bytes_written"].as_u64().expect("a byte count");
    assert_eq!(bytes_written, (FRAMES * 2 * 4) as u64);
    let on_disk = fs::metadata(&output).expect("the export exists").len();
    assert_eq!(
        on_disk,
        bytes_written + 44,
        "the file carries the header plus the streamed bytes"
    );

    // The copy reads back as the fixture it claims to be.
    let (rate, channels, copied) = read_wav(&output);
    assert_eq!(rate, RATE);
    assert_eq!(channels, 2);
    let (fixture_left, fixture_right) = fixture_channels();
    for (index, tone) in [LEFT_HZ, RIGHT_HZ].into_iter().enumerate() {
        let before = goertzel_power(
            &segment(&[&fixture_left, &fixture_right][index], 20.0, 980.0),
            RATE,
            tone,
        );
        let after = goertzel_power(&segment(&copied[index], 20.0, 980.0), RATE, tone);
        assert!(
            between(after / before, 0.9, 1.1),
            "the exported copy carries the {} Hz tone unchanged",
            tone
        );
    }

    // A second export to the same path is refused, never overwritten.
    let refused = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(
                r#"{{"action":"export","source":"{source}","output":"{}"}}"#,
                output.display()
            ),
        ],
        &[],
    );
    assert!(
        !refused.trim().is_empty(),
        "the refused export explains itself: {refused}"
    );

    // The non-streaming branch encodes a FLAC copy of the same material.
    let flac_output = root.join("copy.flac");
    let flac_receipt = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"export","source":"{source}","output":"{}","format":"flac"}}"#,
            flac_output.display()
        )],
        &[],
    );
    assert_eq!(flac_receipt["format"], json!("flac"));
    assert_eq!(flac_receipt["streaming"], json!(false));
    assert_eq!(flac_receipt["writer"], json!("media-program"));
    let flac_bytes = fs::read(&flac_output).expect("the FLAC export exists");
    assert_eq!(&flac_bytes[..4], b"fLaC", "the export is a FLAC stream");
    assert_eq!(
        flac_receipt["bytes_written"]
            .as_u64()
            .expect("a byte count"),
        flac_bytes.len() as u64
    );
    // The product reads its own export back.
    let round_trip = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"analyze","source":"{}"}}"#,
            flac_output.display()
        )],
        &[],
    );
    assert_eq!(round_trip["sample_rate"], json!(RATE));
    assert_eq!(round_trip["channels"], json!(2));
    let flac_frames = round_trip["frames"].as_u64().expect("a frame count");
    assert!(
        flac_frames.abs_diff(FRAMES as u64) <= 2,
        "the FLAC round trip keeps the length, measured {flac_frames}"
    );
}

#[test]
fn status_and_reset_walk_the_session_lifecycle() {
    let scratch = Scratch::new("lifecycle");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();

    // Before any edit, the status reports the decoded track and no session.
    let fresh = spectral_request(
        root,
        &[&format!(r#"{{"action":"status","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(fresh["action"], json!("status"));
    assert_eq!(fresh["session"], json!(Value::Null));
    assert_eq!(fresh["sample_rate"], json!(RATE));
    assert_eq!(fresh["channels"], json!(2));
    assert_eq!(fresh["frames"], json!(FRAMES));
    assert_eq!(fresh["edits"], json!(0));
    assert_eq!(fresh["selection"], json!(Value::Null));

    // A selection opens the session and persists it.
    let selected = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"select","source":"{source}","start_ms":100,"end_ms":200,"low_hz":300,"high_hz":500,"channel":0}}"#
        )],
        &[],
    );
    assert_eq!(selected["action"], json!("select"));
    let selection = &selected["selection"];
    assert_eq!(selection["start_ms"], json!(100.0));
    assert_eq!(selection["end_ms"], json!(200.0));
    assert_eq!(selection["low_hz"], json!(300.0));
    assert_eq!(selection["high_hz"], json!(500.0));
    assert_eq!(selection["channel"], json!(0));
    let session_file = selected["session_file"].as_str().expect("a session file");
    assert!(
        session_file.contains("spectral-editor"),
        "the session lives under its own folder: {session_file}"
    );
    assert!(
        Path::new(session_file).exists(),
        "the session file is written"
    );

    let with_session = spectral_request(
        root,
        &[&format!(r#"{{"action":"status","source":"{source}"}}"#)],
        &[],
    );
    let session = &with_session["session"];
    assert!(session.is_object(), "the session is reported");
    assert_eq!(session["selection"]["start_ms"], json!(100.0));
    assert_eq!(session["edits"].as_array().expect("the edits").len(), 0);
    assert_eq!(session["channels"], json!(2));
    assert_eq!(session["frames"], json!(FRAMES));

    // A selection that ends before it starts is refused.
    let backwards = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"select","source":"{source}","start_ms":500,"end_ms":200}}"#),
        ],
        &[],
    );
    assert!(
        backwards.contains("not after its start"),
        "the backwards selection is refused: {backwards}"
    );
    // A channel past the last is refused.
    let ghost_channel = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(
                r#"{{"action":"select","source":"{source}","start_ms":0,"end_ms":100,"channel":5}}"#
            ),
        ],
        &[],
    );
    assert!(
        ghost_channel.contains("past the last of the 2 channels"),
        "the ghost channel is refused: {ghost_channel}"
    );

    // Reset clears the session; a second reset has nothing left to clear.
    let cleared = spectral_request(
        root,
        &[&format!(r#"{{"action":"reset","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(cleared["action"], json!("reset"));
    assert_eq!(cleared["cleared"], json!(true));
    assert!(
        !Path::new(session_file).exists(),
        "the session file is removed"
    );
    let after_reset = spectral_request(
        root,
        &[&format!(r#"{{"action":"status","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(after_reset["session"], json!(Value::Null));
    let cleared_again = spectral_request(
        root,
        &[&format!(r#"{{"action":"reset","source":"{source}"}}"#)],
        &[],
    );
    assert_eq!(cleared_again["cleared"], json!(false));
}

// ---------------------------------------------------------------------------
// The settings surfaces.
// ---------------------------------------------------------------------------

#[test]
fn saved_defaults_and_environment_seed_the_settings() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let analyze = || format!(r#"{{"action":"analyze","source":"{source}"}}"#);

    // A saved whole-operation document replaces the built-in defaults.
    let saved = settings_set(
        root,
        r#"spectral_audio_editor={"fft_size":1024,"hop_size":256,"fade_ms":5.0,"history_limit":8}"#,
    );
    assert_eq!(saved["key"], json!("spectral_audio_editor"));
    let saved_run = spectral_request(root, &[&analyze()], &[]);
    assert_eq!(saved_run["spectrogram"]["fft_size"], json!(1024));
    assert_eq!(saved_run["spectrogram"]["hop_size"], json!(256));

    // A dotted key beats the whole-operation document for the same field.
    settings_set(root, "spectral_audio_editor.fft_size=4096");
    let dotted_run = spectral_request(root, &[&analyze()], &[]);
    assert_eq!(dotted_run["spectrogram"]["fft_size"], json!(4096));

    // An explicit request field beats both.
    let explicit_run = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"analyze","source":"{source}","fft_size":8192}}"#
        )],
        &[],
    );
    assert_eq!(explicit_run["spectrogram"]["fft_size"], json!(8192));

    // The environment beats the saved setting and loses to a request field.
    let env_run = spectral_request(
        root,
        &[&analyze()],
        &[("DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_FFT_SIZE", "1024")],
    );
    assert_eq!(
        env_run["spectrogram"]["fft_size"],
        json!(1024),
        "the environment beats the saved setting"
    );
    let env_refused = spectral_request(
        root,
        &[&format!(
            r#"{{"action":"analyze","source":"{source}","fft_size":2048}}"#
        )],
        &[("DISC_LIBRARY_SPECTRAL_AUDIO_EDITOR_FFT_SIZE", "1024")],
    );
    assert_eq!(
        env_refused["spectrogram"]["fft_size"],
        json!(2048),
        "the explicit field beats the environment"
    );

    // The settings surface reports the saved row.
    let row = settings_get(root, "spectral_audio_editor.fft_size");
    assert_eq!(row["key"], json!("spectral_audio_editor.fft_size"));
    assert_eq!(row["value"], json!(4096));

    // Persistence refuses values the runtime would refuse, and leaves the
    // settings file untouched when it does.
    let studio_json = root.join("studio.json");
    let before = fs::read_to_string(&studio_json).expect("studio.json exists");
    for rejected in [
        r#"spectral_audio_editor={"fft_size":3000}"#,
        r#"spectral_audio_editor={"source":"/tmp/foreign.wav"}"#,
        r#"spectral_audio_editor.fft_size=abc"#,
        r#"spectral_audio_editor.fade_ms=-1.0"#,
    ] {
        let error = cli_fails(root, &["--settings-set", rejected], &[]);
        assert!(
            !error.trim().is_empty(),
            "--settings-set must explain {rejected}: {error}"
        );
        let after = fs::read_to_string(&studio_json).expect("studio.json is readable");
        assert_eq!(
            after, before,
            "the refused {rejected} does not poison studio.json"
        );
    }
    let power_of_two = cli_fails(
        root,
        &[
            "--settings-set",
            r#"spectral_audio_editor={"fft_size":3000}"#,
        ],
        &[],
    );
    assert!(
        power_of_two.contains("power of two"),
        "the non-power-of-two refusal names the rule: {power_of_two}"
    );

    // The runtime refuses the same bad values at the request layer.
    let bad_fft = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"analyze","source":"{source}","fft_size":3000}}"#),
        ],
        &[],
    );
    assert!(
        bad_fft.contains("power of two"),
        "the request layer refuses a non-power-of-two fft_size: {bad_fft}"
    );
    let bad_hop = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(
                r#"{{"action":"analyze","source":"{source}","fft_size":1024,"hop_size":2048}}"#
            ),
        ],
        &[],
    );
    assert!(
        bad_hop.contains("hop_size"),
        "the request layer refuses a hop past the transform: {bad_hop}"
    );
    let bad_fade = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"analyze","source":"{source}","fade_ms":-1.0}}"#),
        ],
        &[],
    );
    assert!(
        bad_fade.contains("fade_ms"),
        "the request layer refuses a negative fade: {bad_fade}"
    );
    // A selection with a missing end is refused too.
    let missing_end = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"remove","source":"{source}","start_ms":10}}"#),
        ],
        &[],
    );
    assert!(
        missing_end.contains("end_ms"),
        "the selection refuses a missing end: {missing_end}"
    );
    // An unknown action is refused by name.
    let unknown_action = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"wobble","source":"{source}"}}"#),
        ],
        &[],
    );
    assert!(
        unknown_action.contains("Unknown spectral audio editor action"),
        "the unknown action is refused by name: {unknown_action}"
    );
    // An unknown field is refused by name.
    let unknown_field = cli_fails(
        root,
        &[
            "--spectral-audio-editor",
            &format!(r#"{{"action":"analyze","source":"{source}","bogus":1}}"#),
        ],
        &[],
    );
    assert!(
        unknown_field.contains("bogus"),
        "the unknown field is refused by name: {unknown_field}"
    );
}

// ---------------------------------------------------------------------------
// The served MCP surface.
// ---------------------------------------------------------------------------

#[test]
fn served_mcp_carries_the_operation() {
    let scratch = Scratch::new("serve");
    let root = scratch.path();
    let data = scratch.data();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let server = Server::start(&data);

    // The operation is in the served catalog with a strict closed schema.
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("the tool catalog")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("spectral_audio_editor"))
        .unwrap_or_else(|| panic!("the spectral audio editor is served: {}", tools.len()));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(schema["oneOf"][0]["required"], json!(["source"]));
    assert_eq!(
        schema["oneOf"][1]["properties"]["input"]["anyOf"][0]["required"],
        json!(["source"])
    );
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!([
            "analyze",
            "select",
            "attenuate",
            "remove",
            "heal",
            "undo",
            "redo",
            "preview",
            "export",
            "status",
            "reset",
        ])
    );
    assert_eq!(
        schema["properties"]["input"]["type"],
        json!(["object", "string"])
    );
    assert_eq!(schema["properties"]["fft_size"]["minimum"], json!(64));
    assert_eq!(schema["properties"]["hop_size"]["minimum"], json!(1));
    assert_eq!(
        schema["properties"]["high_hz"]["exclusiveMinimum"],
        json!(0)
    );
    assert_eq!(
        schema["properties"]["spectrogram_columns"]["minimum"],
        json!(0)
    );
    assert!(schema["properties"]["spectrogram_columns"]
        .get("maximum")
        .is_none());
    assert_eq!(
        schema["properties"]["spectrogram_rows"]["minimum"],
        json!(0)
    );
    assert!(schema["properties"]["spectrogram_rows"]
        .get("maximum")
        .is_none());

    // Omitting the required `source` field is refused cleanly without breaking the server.
    let missing_source = server.call("spectral_audio_editor", json!({ "action": "analyze" }));
    assert_eq!(missing_source["isError"], json!(true), "{missing_source}");
    assert!(missing_source.get("structuredContent").is_none());

    // A tools/call analyzes the real fixture with default resolution and with
    // uncapped full per-frame / per-bin resolution (0 = no pooling ceiling).
    let analyzed = server.call(
        "spectral_audio_editor",
        json!({ "action": "analyze", "source": source }),
    );
    assert_eq!(analyzed["isError"], json!(false), "{analyzed}");
    assert_eq!(analyzed["structuredContent"]["channels"], json!(2));
    assert_eq!(analyzed["structuredContent"]["frames"], json!(FRAMES));
    assert_eq!(
        analyzed["structuredContent"]["spectrogram"]["fft_size"],
        json!(2048)
    );

    let full_res = server.call(
        "spectral_audio_editor",
        json!({
            "action": "analyze",
            "source": source,
            "hop_size": 256,
            "spectrogram_columns": 0,
            "spectrogram_rows": 0,
        }),
    );
    assert_eq!(full_res["isError"], json!(false), "{full_res}");
    let full_spec = &full_res["structuredContent"]["spectrogram"];
    let frame_count = full_spec["frame_count"].as_u64().unwrap();
    let bin_count = full_spec["bin_count"].as_u64().unwrap();
    assert!(
        frame_count > 128,
        "expected >128 frames at hop 256, got {frame_count}"
    );
    assert_eq!(bin_count, 1025);
    assert_eq!(full_spec["columns"], json!(frame_count));
    assert_eq!(full_spec["rows"], json!(bin_count));
    let ch0_grid = full_spec["channels"][0]["magnitudes_db"]
        .as_array()
        .unwrap();
    assert_eq!(ch0_grid.len() as u64, frame_count);
    assert_eq!(ch0_grid[0].as_array().unwrap().len() as u64, bin_count);

    // The direct RPC method works alongside tools/call.
    let direct = server.rpc(
        "spectral_audio_editor",
        json!({ "action": "analyze", "source": source }),
    );
    assert_eq!(direct["channels"], json!(2));

    // A failure is reported through content with no structured payload.
    let failed = server.call(
        "spectral_audio_editor",
        json!({ "action": "analyze", "source": root.join("absent.wav").display().to_string() }),
    );
    assert_eq!(failed["isError"], json!(true));
    assert!(failed.get("structuredContent").is_none());
    assert!(
        !failed["content"][0]["text"]
            .as_str()
            .expect("the error text")
            .trim()
            .is_empty(),
        "the error names what failed"
    );

    // The strict contract holds over MCP: an unknown field and an
    // out-of-range value are both refused.
    for bad_args in [
        json!({ "action": "analyze", "source": source, "bogus": 1 }),
        json!({ "action": "analyze", "source": source, "fft_size": 32 }),
        json!({ "action": "wobble", "source": source }),
    ] {
        let bad = server.call("spectral_audio_editor", bad_args.clone());
        assert_eq!(
            bad["isError"],
            json!(true),
            "strict MCP must refuse {bad_args}: {bad}"
        );
    }
}

#[test]
fn hop_equals_fft_size_export_preserves_every_sample_without_corruption() {
    let scratch = Scratch::new("hop-equals-fft");
    let root = scratch.path();
    let data = scratch.data();
    let fixture = stereo_fixture(root);
    let source = fixture.display().to_string();
    let (orig_left, orig_right) = fixture_channels();

    for (label, hop_size, expected_window) in [
        ("hop2048", 2048, "rectangular"),
        ("hop1536", 1536, "sqrt-tukey"),
    ] {
        let output = root.join(format!("unedited-{label}.wav"));
        let analysis = cli_ok(
            &data,
            &[
                "--spectral-audio-editor",
                &json!({
                    "action": "analyze",
                    "source": source,
                    "fft_size": 2048,
                    "hop_size": hop_size,
                })
                .to_string(),
            ],
            &[],
        );
        assert_eq!(analysis["spectrogram"]["window"], json!(expected_window));

        let exported = cli_ok(
            &data,
            &[
                "--spectral-audio-editor",
                &json!({
                    "action": "export",
                    "source": source,
                    "output": output.display().to_string(),
                    "fft_size": 2048,
                    "hop_size": hop_size,
                })
                .to_string(),
            ],
            &[],
        );
        assert_eq!(exported["action"], json!("export"));
        let (rate, channels, rendered) = read_wav(&output);
        assert_eq!(rate, RATE);
        assert_eq!(channels, 2);
        assert_eq!(rendered[0].len(), FRAMES);
        assert_eq!(rendered[1].len(), FRAMES);

        let mut corrupted = 0usize;
        let mut max_err = 0.0f32;
        for i in 0..FRAMES {
            let el = (rendered[0][i] - orig_left[i]).abs();
            let er = (rendered[1][i] - orig_right[i]).abs();
            if el > 2e-5 {
                corrupted += 1;
            }
            if er > 2e-5 {
                corrupted += 1;
            }
            max_err = max_err.max(el).max(er);
        }
        assert_eq!(
            corrupted, 0,
            "{label}: {corrupted} samples exceeded 2e-5 error (max_err={max_err})"
        );
    }
}

#[test]
fn analyze_reports_true_silence_regions_and_spectrogram_magnitudes() {
    let scratch = Scratch::new("silence-and-spectrogram");
    let root = scratch.path();
    let data = scratch.data();
    let fixture = stereo_fixture(root);

    // 1. Continuous audible stereo fixture must have zero silence_regions and rich spectrogram data.
    let answer = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "analyze",
                "source": fixture.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(
        answer["silence_regions"]
            .as_array()
            .expect("silence_regions array")
            .len(),
        0,
        "continuous audible tones must not be reported as silence: {}",
        answer["silence_regions"]
    );
    let spec = &answer["spectrogram"];
    let cols = spec["columns"].as_u64().expect("spectrogram columns") as usize;
    let rows = spec["rows"].as_u64().expect("spectrogram rows") as usize;
    assert!(
        cols > 10 && rows > 16,
        "spectrogram grid dimensions {cols}x{rows}"
    );
    let chs = spec["channels"].as_array().expect("spectrogram channels");
    assert_eq!(chs.len(), 2);
    let mid = cols / 2;
    let left_col = chs[0]["magnitudes_db"][mid].as_array().unwrap();
    let right_col = chs[1]["magnitudes_db"][mid].as_array().unwrap();
    let (l_peak_row, l_peak_db) = left_col
        .iter()
        .enumerate()
        .map(|(i, v)| (i, v.as_f64().unwrap()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let (r_peak_row, r_peak_db) = right_col
        .iter()
        .enumerate()
        .map(|(i, v)| (i, v.as_f64().unwrap()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(
        r_peak_row > l_peak_row,
        "right 1000 Hz band ({r_peak_row}) must sit above left 440 Hz band ({l_peak_row})"
    );
    assert!(l_peak_db > -10.0, "left peak dB {l_peak_db}");
    assert!(r_peak_db > -15.0, "right peak dB {r_peak_db}");

    // 2. Real WAV with a 400 ms silent gap between two audible stretches must report that exact gap.
    let gapped_path = root.join("tone_with_silence_gap.wav");
    let mut pcm = Vec::with_capacity(FRAMES);
    let gap_start = (0.3 * RATE as f64) as usize;
    let gap_end = (0.7 * RATE as f64) as usize;
    for frame in 0..FRAMES {
        if frame >= gap_start && frame < gap_end {
            pcm.push(0i16);
        } else {
            let t = frame as f64 / f64::from(RATE);
            let sample = (std::f64::consts::TAU * 440.0 * t).sin() * 0.5;
            pcm.push((sample * 32_767.0).round() as i16);
        }
    }
    let bytes = (pcm.len() * 2) as u32;
    let mut wav = Vec::with_capacity(pcm.len() * 2 + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(bytes + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&bytes.to_le_bytes());
    for s in &pcm {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&gapped_path, wav).unwrap();

    let gapped = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "analyze",
                "source": gapped_path.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    let regions = gapped["silence_regions"].as_array().unwrap();
    assert_eq!(
        regions.len(),
        1,
        "expected one 400 ms silent gap: {regions:?}"
    );
    let start_ms = regions[0]["start_ms"].as_f64().unwrap();
    let end_ms = regions[0]["end_ms"].as_f64().unwrap();
    assert!((start_ms - 300.0).abs() < 5.0, "start_ms={start_ms}");
    assert!((end_ms - 700.0).abs() < 5.0, "end_ms={end_ms}");
}

#[test]
fn mono_cli_multicore_resolution_and_memory_budget_end_to_end() {
    let scratch = Scratch::new("mono-multicore-budget");
    let root = scratch.path();
    let data = scratch.data();

    // Synthesize a real 2-second mono WAV with 440 Hz + 1500 Hz tones.
    let mono_frames = RATE as usize * 2;
    let mono_path = root.join("mono_2s.wav");
    let data_bytes = (mono_frames * 2) as u32;
    let mut wav = Vec::with_capacity(mono_frames * 2 + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(data_bytes + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for frame in 0..mono_frames {
        let t = frame as f64 / f64::from(RATE);
        let s = (std::f64::consts::TAU * 440.0 * t).sin() * 0.4
            + (std::f64::consts::TAU * 1500.0 * t).sin() * 0.35;
        wav.extend_from_slice(&((s * 32_767.0).round() as i16).to_le_bytes());
    }
    fs::write(&mono_path, wav).expect("mono fixture written");
    let source = mono_path.display().to_string();

    // 1. CLI analyze with uncapped resolution (0x0) on mono audio runs across
    // multiple CPU cores and returns every STFT frame and every FFT bin.
    let analyzed = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "analyze",
                "source": source,
                "spectrogram_columns": 0,
                "spectrogram_rows": 0,
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(analyzed["channels"], json!(1));
    let spec = &analyzed["spectrogram"];
    let frame_count = spec["frame_count"].as_u64().unwrap();
    let bin_count = spec["bin_count"].as_u64().unwrap();
    assert!(frame_count > 128);
    assert_eq!(bin_count, 1025);
    assert_eq!(spec["columns"], json!(frame_count));
    assert_eq!(spec["rows"], json!(bin_count));
    let compute = &analyzed["compute"];
    assert!(!compute["isa"].as_str().unwrap_or("").is_empty());
    let host_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if host_cpus > 1 {
        assert!(compute["tasks"].as_u64().unwrap() > 1, "{compute}");
        assert!(compute["threads"].as_u64().unwrap() > 1, "{compute}");
        assert_eq!(compute["engine"], json!("cpu-multicore"));
    }

    // 2. Apply mono edit and stream-export WAV; verify multicore render,
    // RIFF format tag, and measured attenuation on the read-back WAV.
    let _ = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "attenuate",
                "source": source,
                "start_ms": 400.0,
                "end_ms": 1400.0,
                "low_hz": 1200.0,
                "high_hz": 1800.0,
                "gain_db": -24.0,
            })
            .to_string(),
        ],
        &[],
    );
    let out_wav = root.join("mono_edited.wav");
    let exported = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "export",
                "source": source,
                "output": out_wav.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(exported["streaming"], json!(true));
    assert_eq!(exported["wav_format"], json!("riff"));
    if host_cpus > 1 {
        assert!(
            exported["compute"]["tasks"].as_u64().unwrap() > 1,
            "{exported}"
        );
        assert!(
            exported["compute"]["threads"].as_u64().unwrap() > 1,
            "{exported}"
        );
    }
    let (_, orig_ch, orig_samples) = read_wav(&mono_path);
    let (_, out_ch, out_samples) = read_wav(&out_wav);
    assert_eq!(orig_ch, 1);
    assert_eq!(out_ch, 1);
    let before = goertzel_power(&segment(&orig_samples[0], 500.0, 1300.0), RATE, 1500.0);
    let after = goertzel_power(&segment(&out_samples[0], 500.0, 1300.0), RATE, 1500.0);
    assert!(
        after < before * 0.05,
        "mono CLI attenuation failed: {after} vs {before}"
    );

    // 3. R16 memory budget enforcement through the real CLI: a tight Standard
    // ceiling refuses the uncapped analysis cleanly, and switching to YOLO lifts
    // software budget caps so the exact same command succeeds.
    let _ = cli_ok(
        &data,
        &["--settings-set", "memory_budget.mode=standard"],
        &[],
    );
    let _ = cli_ok(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=65536"],
        &[],
    );
    let refused = cli_fails(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "analyze",
                "source": source,
                "spectrogram_columns": 0,
                "spectrogram_rows": 0,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        refused.contains("memory budget") || refused.contains("resident memory"),
        "expected truthful R16 memory budget refusal, got: {refused}"
    );

    let _ = cli_ok(&data, &["--settings-set", "memory_budget.mode=yolo"], &[]);
    let yolo_ok = cli_ok(
        &data,
        &[
            "--spectral-audio-editor",
            &json!({
                "action": "analyze",
                "source": source,
                "spectrogram_columns": 0,
                "spectrogram_rows": 0,
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(yolo_ok["spectrogram"]["columns"], json!(frame_count));
    assert_eq!(yolo_ok["spectrogram"]["rows"], json!(bin_count));
}
