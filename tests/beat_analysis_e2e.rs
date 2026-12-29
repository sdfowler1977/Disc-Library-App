//! End-to-end coverage of the music beat and tempo analyzer: the compiled
//! binary's command line against click-track fixtures this file encodes as
//! plain RIFF/WAVE files, the saved and dotted settings merge, the
//! environment overrides, the strict request contract, the export files,
//! the BPM sidecar tag, the audio split, and the served MCP surface. Every
//! claim is measured from the shipped binary; no media asset is read from
//! the repository.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture rate: every fixture is mono 16-bit PCM at this rate.
const SAMPLE_RATE: u32 = 44_100;
/// The fixture duration in seconds.
const DURATION_SECONDS: f64 = 12.0;
/// The fixture length in samples: twelve seconds at the fixture rate.
const TOTAL_FRAMES: usize = (SAMPLE_RATE as f64 * DURATION_SECONDS) as usize;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("beat-analysis-scratch")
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
// The fixtures: click tracks encoded as plain mono 16-bit wave files.
// ---------------------------------------------------------------------------

/// Writes one mono 16-bit PCM wave file at the fixture rate: the canonical
/// RIFF layout the product's own reader parses.
fn write_wav(path: &Path, samples: &[f32]) {
    let body = samples.len() * 2;
    let mut out = Vec::with_capacity(body + 46);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((body + 38) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&18u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(body as u32).to_le_bytes());
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        out.extend_from_slice(&((clamped * 32767.0).round() as i16).to_le_bytes());
    }
    fs::write(path, out).expect("the fixture wave is written");
}

/// One click track: a Hann-windowed tone burst at every named time, at the
/// named amplitude, over a silent timeline of the fixture duration.
fn click_track(clicks: &[(f64, f64)]) -> Vec<f32> {
    let mut samples = vec![0f32; TOTAL_FRAMES];
    let burst = (SAMPLE_RATE as f64 * 0.003).round() as usize;
    for (time, amplitude) in clicks {
        let start = (time * SAMPLE_RATE as f64).round() as usize;
        for offset in 0..burst {
            let index = start + offset;
            if index >= samples.len() {
                break;
            }
            let phase = 2.0 * std::f64::consts::PI * 800.0 * offset as f64 / SAMPLE_RATE as f64;
            let envelope = if burst <= 1 {
                1.0
            } else {
                0.5 * (1.0
                    - (2.0 * std::f64::consts::PI * offset as f64 / (burst - 1) as f64).cos())
            };
            samples[index] += (amplitude * phase.sin() * envelope) as f32;
        }
    }
    samples
}

/// Fixture A: a steady 120 BPM click track — one click every half second,
/// every fourth click accented, so the bar opens on the accent.
fn steady_fixture(root: &Path) -> PathBuf {
    let path = root.join("steady_120.wav");
    let clicks: Vec<(f64, f64)> = (0..24)
        .map(|index| (0.5 * index as f64, if index % 4 == 0 { 0.9 } else { 0.45 }))
        .collect();
    write_wav(&path, &click_track(&clicks));
    path
}

/// Fixture B: 120 BPM for the first five seconds, then 90 BPM — the one
/// tempo change the run segmentation must surface as a run boundary.
fn changing_fixture(root: &Path) -> PathBuf {
    let path = root.join("changing_120_90.wav");
    let mut clicks: Vec<(f64, f64)> = (0..10)
        .map(|index| (0.5 * index as f64, if index % 4 == 0 { 0.9 } else { 0.45 }))
        .collect();
    clicks.extend((0..10).map(|index| {
        (
            5.0 + (2.0 / 3.0) * index as f64,
            if index % 3 == 0 { 0.9 } else { 0.45 },
        )
    }));
    write_wav(&path, &click_track(&clicks));
    path
}

/// The click times of fixture A: one every half second for twelve seconds.
fn steady_click_times() -> Vec<f64> {
    (0..24).map(|index| 0.5 * index as f64).collect()
}

/// The click times of fixture B: 120 BPM for five seconds, then 90 BPM.
fn changing_click_times() -> Vec<f64> {
    let mut times: Vec<f64> = (0..10).map(|index| 0.5 * index as f64).collect();
    times.extend((0..10).map(|index| 5.0 + (2.0 / 3.0) * index as f64));
    times
}

/// The distance from one time to the nearest entry of a list of times.
fn nearest_distance(time: f64, times: &[f64]) -> f64 {
    times
        .iter()
        .map(|entry| (entry - time).abs())
        .fold(f64::MAX, f64::min)
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's fields.
fn operation_envs() -> [&'static str; 12] {
    [
        "DISC_LIBRARY_BEAT_ANALYSIS",
        "DISC_LIBRARY_BEAT_ANALYSIS_BEATS_PER_BAR",
        "DISC_LIBRARY_BEAT_ANALYSIS_SENSITIVITY",
        "DISC_LIBRARY_BEAT_ANALYSIS_SPLIT_FORMAT",
        "DISC_LIBRARY_BEAT_ANALYSIS_SPLIT_MODE",
        "DISC_LIBRARY_BEAT_ANALYSIS_TEMPO_CHANGE_TOLERANCE_PERCENT",
        "DISC_LIBRARY_BEAT_ANALYSIS_TEMPO_MAX_BPM",
        "DISC_LIBRARY_BEAT_ANALYSIS_TEMPO_MIN_BPM",
        "DISC_LIBRARY_BEAT_ANALYSIS_TEMPO_WINDOW_SECONDS",
        "DISC_LIBRARY_BEAT_ANALYSIS_WINDOW_MS",
        "DISC_LIBRARY_BEAT_ANALYSIS_WORKERS",
        "DISC_LIBRARY_BEAT_ANALYSIS_WRITE_BPM_TAG",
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

fn scan(data: &Path, request: &Value) -> Value {
    let text = request.to_string();
    cli_ok(data, &["--beat-analysis", text.as_str()], &[])
}

fn analyze(data: &Path, source: &Path) -> Value {
    scan(data, &json!({ "action": "analyze", "input": source }))
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key], &[])
}

fn settings_describe(data: &Path) -> Value {
    cli_ok(data, &["--settings-describe"], &[])
}

fn array_of(answer: &Value, key: &str) -> Vec<Value> {
    answer[key]
        .as_array()
        .unwrap_or_else(|| panic!("the answer carries {key}: {answer}"))
        .clone()
}

/// Reads one numeric field of a report as a float.
fn number(answer: &Value, key: &str) -> f64 {
    answer[key]
        .as_f64()
        .unwrap_or_else(|| panic!("the answer carries the number {key}: {answer}"))
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file the served product reads; line index 9 is the MCP door
/// and must be true before --serve will listen.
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

/// The content of one JSON member of a `tools/call` answer.
fn call_answer(answer: &Value) -> Value {
    let content = answer["content"]
        .as_array()
        .unwrap_or_else(|| panic!("the call answers with content: {answer}"));
    let text = content
        .iter()
        .find_map(|item| item["text"].as_str())
        .unwrap_or_else(|| panic!("the call answers with a text member: {answer}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("the call answer parses: {e}: {text}"))
}

/// Asserts one wave segment header: the RIFF wrapper, the canonical fmt
/// chunk, and the data chunk carrying exactly the reported sample count.
fn assert_wave_segment(path: &Path, samples: usize, code: u16, bits: u16) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    assert_eq!(&bytes[0..4], b"RIFF", "{} is a RIFF file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE", "{} is a wave file", path.display());
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(riff_size, bytes.len() - 8, "the RIFF size covers the body");
    assert_eq!(&bytes[12..16], b"fmt ", "the fmt chunk follows the wrapper");
    assert_eq!(
        u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        18,
        "the fmt chunk is canonical"
    );
    assert_eq!(
        u16::from_le_bytes(bytes[20..22].try_into().unwrap()),
        code,
        "the format code names the encoding"
    );
    assert_eq!(
        u16::from_le_bytes(bytes[22..24].try_into().unwrap()),
        1,
        "the segment is mono"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        SAMPLE_RATE,
        "the segment carries the fixture rate"
    );
    assert_eq!(
        u16::from_le_bytes(bytes[34..36].try_into().unwrap()),
        bits,
        "the segment carries its bit depth"
    );
    assert_eq!(&bytes[38..42], b"data", "the data chunk follows the fmt");
    let body = samples * (bits as usize / 8);
    assert_eq!(
        u32::from_le_bytes(bytes[42..46].try_into().unwrap()) as usize,
        body,
        "the data chunk carries exactly the reported samples"
    );
    assert_eq!(bytes.len(), 46 + body, "the file is header plus body");
}

/// The number of split boundaries the report's own beats name: every beat,
/// or every downbeat, strictly inside the timeline.
fn interior_boundaries(answer: &Value, downbeat_only: bool) -> usize {
    let duration = number(answer, "duration_seconds");
    array_of(answer, "beats")
        .iter()
        .filter(|beat| !downbeat_only || beat["downbeat"] == json!(true))
        .filter(|beat| {
            let time = beat["time_seconds"].as_f64().unwrap_or(0.0);
            time > 1e-9 && time < duration - 1e-9
        })
        .count()
}

/// The measurement slice of one report: everything the detection measured,
/// which must not depend on the worker count.
fn measurement(answer: &Value) -> Value {
    json!({
        "onsets": answer["onsets"],
        "beats": answer["beats"],
        "tempo_runs": answer["tempo_runs"],
        "tempo_changes": answer["tempo_changes"],
        "tempo_bpm": answer["tempo_bpm"],
        "tempo_confidence": answer["tempo_confidence"],
    })
}

// ---------------------------------------------------------------------------
// The analysis itself.
// ---------------------------------------------------------------------------

#[test]
fn the_analysis_reports_the_tempo_the_beats_and_the_downbeats() {
    let scratch = Scratch::new("analyze");
    let root = scratch.path();
    let source = steady_fixture(root);

    let answer = analyze(&root, &source);
    assert_eq!(answer["operation"], json!("beat_analysis"));
    assert_eq!(answer["action"], json!("analyze"));
    assert_eq!(answer["input"], json!(source.display().to_string()));

    // The measurement describes the fixture exactly.
    assert_eq!(answer["sample_rate"], json!(SAMPLE_RATE));
    assert_eq!(answer["channels"], json!(1));
    assert_eq!(answer["frames"], json!(TOTAL_FRAMES));
    assert!((number(&answer, "duration_seconds") - DURATION_SECONDS).abs() < 1e-9);

    // The shipped analysis window: 46 ms rounds to 2048 samples at the
    // fixture rate, with a quarter-window hop.
    assert_eq!(answer["window_samples"], json!(2048));
    assert_eq!(answer["hop_samples"], json!(512));
    assert_eq!(answer["frame_count"], json!(1030));
    assert_eq!(answer["sensitivity"], json!(1.0));
    assert_eq!(answer["tempo_min_bpm"], json!(40));
    assert_eq!(answer["tempo_max_bpm"], json!(220));
    assert_eq!(answer["beats_per_bar"], json!(4));
    assert_eq!(answer["tempo_window_seconds"], json!(5.0));
    assert_eq!(answer["tempo_change_tolerance_percent"], json!(5));
    assert!(answer["workers"].as_u64().unwrap_or(0) >= 1);

    // The tempo of a steady 120 BPM track, with a measured confidence.
    let tempo = number(&answer, "tempo_bpm");
    assert!(
        (tempo - 120.0).abs() <= 2.0,
        "the tempo reads 120 BPM within two: {tempo}"
    );
    assert!(
        number(&answer, "tempo_confidence") > 0.0,
        "the tempo carries a measured confidence"
    );

    let clicks = steady_click_times();
    let onsets = array_of(&answer, "onsets");
    assert_eq!(answer["onset_count"], json!(onsets.len() as u64));
    assert!(
        (22..=26).contains(&onsets.len()),
        "every click of the steady track is an onset: {:?}",
        onsets
    );
    for (position, onset) in onsets.iter().enumerate() {
        assert_eq!(onset["index"], json!(position as u64));
        let time = onset["time_seconds"].as_f64().expect("an onset time");
        assert!(
            nearest_distance(time, &clicks) <= 0.07,
            "onset {position} at {time}s sits on a click: {onset:?}"
        );
        let strength = onset["strength"].as_f64().expect("an onset strength");
        assert!(
            strength > 0.0 && strength <= 1.0,
            "the strength is normalised"
        );
    }
    for click in &clicks {
        assert!(
            onsets.iter().any(|onset| {
                (onset["time_seconds"].as_f64().unwrap_or(f64::MAX) - click).abs() <= 0.07
            }),
            "the click at {click}s is detected as an onset"
        );
    }

    // Every beat is fitted on the grid: the beats inside the click region
    // snap to detected onsets, and the grid may carry on past the last onset
    // as far as the end of the timeline.
    let beats = array_of(&answer, "beats");
    assert_eq!(answer["beat_count"], json!(beats.len() as u64));
    assert!(
        (20..=26).contains(&beats.len()),
        "the beat grid spans the track: {:?}",
        beats
    );
    let last_onset = onsets
        .iter()
        .filter_map(|onset| onset["time_seconds"].as_f64())
        .fold(f64::MIN, f64::max);
    for (position, beat) in beats.iter().enumerate() {
        assert_eq!(beat["index"], json!(position as u64));
        let time = beat["time_seconds"].as_f64().expect("a beat time");
        let snapped = onsets.iter().any(|onset| {
            (onset["time_seconds"].as_f64().unwrap_or(f64::MAX) - time).abs() <= 0.002
        });
        if snapped {
            assert!(
                nearest_distance(time, &clicks) <= 0.07,
                "the snapped beat at {time}s sits on the click grid: {beat:?}"
            );
        } else {
            assert!(
                time > last_onset && time <= DURATION_SECONDS + 1e-9,
                "the beat at {time}s either snaps to an onset or trails the last one: {beat:?}"
            );
        }
        assert!(beat["bar"].as_u64().unwrap_or(0) >= 1);
        let beat_in_bar = beat["beat_in_bar"].as_u64().unwrap_or(0);
        assert!((1..=4).contains(&beat_in_bar), "the bar position is named");
        assert_eq!(
            beat["downbeat"] == json!(true),
            beat_in_bar == 1,
            "the downbeat flag names the bar head: {beat:?}"
        );
    }

    // Beat 1 opens bar 1 at t = 0.0 s (never dropped to beat 2).
    assert!(
        beats[0]["time_seconds"].as_f64().unwrap_or(f64::MAX) <= 0.07,
        "beat 0 must preserve the initial click at 0.0s: {:?}",
        beats[0]
    );
    assert_eq!(
        beats[0]["bar"],
        json!(1),
        "beat 0 opens bar 1: {:?}",
        beats[0]
    );
    assert_eq!(
        beats[0]["beat_in_bar"],
        json!(1),
        "beat 0 is beat 1 of bar 1: {:?}",
        beats[0]
    );
    assert_eq!(
        beats[0]["downbeat"],
        json!(true),
        "beat 0 is the initial downbeat: {:?}",
        beats[0]
    );

    // The accented first beat of every bar is the downbeat (0, 2, 4, 6, 8, 10 s),
    // and the bars count up from one.
    let downbeats: Vec<&Value> = beats
        .iter()
        .filter(|beat| beat["downbeat"] == json!(true))
        .collect();
    assert_eq!(answer["downbeat_count"], json!(downbeats.len() as u64));
    assert_eq!(
        downbeats.len(),
        6,
        "all six accented bar heads at 0..10s open the bars: {downbeats:?}"
    );
    for (position, downbeat) in downbeats.iter().enumerate() {
        assert_eq!(
            downbeat["bar"].as_u64(),
            Some(position as u64 + 1),
            "the bars count up from one: {downbeat:?}"
        );
        let time = downbeat["time_seconds"].as_f64().expect("a downbeat time");
        let expected_bar_head = position as f64 * 2.0;
        assert!(
            (time - expected_bar_head).abs() <= 0.08,
            "downbeat {position} at {time}s must match accented bar head {expected_bar_head}s"
        );
    }

    // A steady track is one tempo run and no tempo change.
    let runs = array_of(&answer, "tempo_runs");
    assert_eq!(runs.len(), 1, "one tempo run: {runs:?}");
    assert!((number(&runs[0], "bpm") - 120.0).abs() <= 2.0);
    assert!(number(&runs[0], "start_seconds").abs() < 1e-9);
    assert!((number(&runs[0], "end_seconds") - DURATION_SECONDS).abs() < 1e-9);
    assert_eq!(array_of(&answer, "tempo_changes").len(), 0);
}

#[test]
fn the_tempo_change_surfaces_as_a_run_boundary() {
    let scratch = Scratch::new("change");
    let root = scratch.path();
    let source = changing_fixture(root);

    let answer = analyze(&root, &source);
    assert_eq!(answer["operation"], json!("beat_analysis"));

    let clicks = changing_click_times();
    let onsets = array_of(&answer, "onsets");
    for (position, onset) in onsets.iter().enumerate() {
        assert_eq!(onset["index"], json!(position as u64));
        let time = onset["time_seconds"].as_f64().expect("an onset time");
        assert!(
            nearest_distance(time, &clicks) <= 0.07,
            "onset {position} at {time}s sits on a click: {onset:?}"
        );
    }

    // The two tempos surface as two runs with one boundary between them.
    let runs = array_of(&answer, "tempo_runs");
    assert_eq!(runs.len(), 2, "two tempo runs: {runs:?}");
    assert!(
        (number(&runs[0], "bpm") - 120.0).abs() <= 2.0,
        "the first run carries the opening tempo: {:?}",
        runs[0]
    );
    assert!(
        (number(&runs[1], "bpm") - 90.0).abs() <= 2.0,
        "the second run carries the closing tempo: {:?}",
        runs[1]
    );
    assert!(number(&runs[0], "start_seconds").abs() < 1e-9);
    assert!((number(&runs[0], "end_seconds") - 5.0).abs() < 1e-9);
    assert!((number(&runs[1], "start_seconds") - 5.0).abs() < 1e-9);
    assert!((number(&runs[1], "end_seconds") - DURATION_SECONDS).abs() < 1e-9);

    let changes = array_of(&answer, "tempo_changes");
    assert_eq!(changes.len(), 1, "one tempo change: {changes:?}");
    assert!((number(&changes[0], "at_seconds") - 5.0).abs() < 0.001);
    assert!((number(&changes[0], "from_bpm") - 120.0).abs() <= 2.0);
    assert!((number(&changes[0], "to_bpm") - 90.0).abs() <= 2.0);

    // The reported tempo is the opening run's, and the beats follow both
    // grids: the beats inside the click region snap to onsets, and the grid
    // may carry on past the last onset as far as the end of the timeline.
    assert!((number(&answer, "tempo_bpm") - 120.0).abs() <= 2.0);
    let beats = array_of(&answer, "beats");
    assert!(
        (16..=24).contains(&beats.len()),
        "the beats span both tempos: {:?}",
        beats
    );
    let last_onset = onsets
        .iter()
        .filter_map(|onset| onset["time_seconds"].as_f64())
        .fold(f64::MIN, f64::max);
    for beat in &beats {
        let time = beat["time_seconds"].as_f64().expect("a beat time");
        let snapped = onsets.iter().any(|onset| {
            (onset["time_seconds"].as_f64().unwrap_or(f64::MAX) - time).abs() <= 0.002
        });
        if snapped {
            assert!(
                nearest_distance(time, &clicks) <= 0.07,
                "the snapped beat at {time}s sits on a click: {beat:?}"
            );
        } else {
            assert!(
                time > last_onset && time <= DURATION_SECONDS + 1e-9,
                "the beat at {time}s either snaps to an onset or trails the last one: {beat:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The export, the sidecar tag, and the split.
// ---------------------------------------------------------------------------

#[test]
fn the_export_writes_the_five_files_and_refuses_to_replace() {
    let scratch = Scratch::new("export");
    let root = scratch.path();
    let source = steady_fixture(root);
    let out = root.join("out");

    let answer = scan(
        &root,
        &json!({ "action": "export", "input": source, "output": out }),
    );
    assert_eq!(answer["action"], json!("export"));
    let exports = array_of(&answer, "exports");
    assert_eq!(exports.len(), 5, "five export files: {exports:?}");
    let names: Vec<&str> = exports
        .iter()
        .map(|file| file["file"].as_str().expect("a file name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "report.json",
            "beats.csv",
            "onsets.csv",
            "tempo.csv",
            "chapters.txt"
        ]
    );
    for file in &exports {
        let written = out.join(file["file"].as_str().expect("a file name"));
        let bytes = fs::metadata(&written).expect("the exported file exists");
        assert_eq!(
            bytes.len() as u64,
            file["bytes"].as_u64().expect("a byte count"),
            "{} carries the reported size",
            written.display()
        );
    }
    assert_eq!(
        fs::read_dir(&out).expect("the folder lists").count(),
        5,
        "nothing but the five exports is written"
    );

    let beats = array_of(&answer, "beats");
    let onsets = array_of(&answer, "onsets");
    let runs = array_of(&answer, "tempo_runs");
    let changes = array_of(&answer, "tempo_changes");
    let downbeats = beats
        .iter()
        .filter(|beat| beat["downbeat"] == json!(true))
        .count();

    let report: Value =
        serde_json::from_str(&fs::read_to_string(out.join("report.json")).expect("report.json"))
            .expect("report.json parses");
    assert_eq!(report["operation"], json!("beat_analysis"));
    assert_eq!(report["action"], json!("export"));
    assert_eq!(array_of(&report, "beats").len(), beats.len());
    assert_eq!(array_of(&report, "onsets").len(), onsets.len());
    assert_eq!(array_of(&report, "tempo_runs").len(), runs.len());

    let beats_csv = fs::read_to_string(out.join("beats.csv")).expect("beats.csv reads back");
    let csv_lines: Vec<&str> = beats_csv.lines().collect();
    assert_eq!(
        csv_lines[0],
        "index,time_seconds,timecode,bar,beat_in_bar,downbeat,strength"
    );
    assert_eq!(csv_lines.len(), beats.len() + 1, "one line per beat");
    assert!(
        csv_lines[1].starts_with("0,"),
        "the first beat carries index zero"
    );

    let onsets_csv = fs::read_to_string(out.join("onsets.csv")).expect("onsets.csv reads back");
    let onset_lines: Vec<&str> = onsets_csv.lines().collect();
    assert_eq!(onset_lines[0], "index,time_seconds,timecode,strength");
    assert_eq!(onset_lines.len(), onsets.len() + 1, "one line per onset");

    let tempo_csv = fs::read_to_string(out.join("tempo.csv")).expect("tempo.csv reads back");
    let tempo_lines: Vec<&str> = tempo_csv.lines().collect();
    assert_eq!(
        tempo_lines[0],
        "kind,index,start_seconds,end_seconds,bpm,onset_count"
    );
    assert_eq!(
        tempo_lines.len(),
        runs.len() + changes.len() + 1,
        "one line per run and per change"
    );
    assert!(
        tempo_lines[1].starts_with("run,0,"),
        "the run leads: {tempo_lines:?}"
    );

    let chapters = fs::read_to_string(out.join("chapters.txt")).expect("chapters.txt reads back");
    let chapter_lines: Vec<&str> = chapters.lines().collect();
    assert_eq!(
        chapter_lines[0],
        "number\tlabel\tstart_timecode\tend_timecode"
    );
    assert_eq!(
        chapter_lines.len(),
        downbeats + 1,
        "one chapter per bar: {chapters}"
    );
    assert!(
        chapter_lines[1].starts_with("1\tBar 1 @ "),
        "the first chapter labels the first bar: {:?}",
        chapter_lines[1]
    );
    for line in &chapter_lines[1..] {
        assert_eq!(
            line.split('\t').count(),
            4,
            "every chapter carries four fields"
        );
    }

    // The occupied folder refuses the second export, and the replace switch
    // lifts the refusal without duplicating a file.
    let request = json!({ "action": "export", "input": source, "output": out });
    let refused = cli_fails(
        &root,
        &["--beat-analysis", request.to_string().as_str()],
        &[],
    );
    assert!(
        refused.contains("already exists") && refused.contains("overwrite"),
        "the refusal names the occupied files and the switch: {refused}"
    );
    assert_eq!(
        fs::read_dir(&out).expect("the folder lists").count(),
        5,
        "the first export's files are untouched"
    );

    scan(
        &root,
        &json!({ "action": "export", "input": source, "output": out, "overwrite": true }),
    );
    assert_eq!(
        fs::read_dir(&out).expect("the folder lists").count(),
        5,
        "the replace leaves exactly five files"
    );
}

#[test]
fn the_bpm_sidecar_is_written_next_to_the_source_and_guarded() {
    let scratch = Scratch::new("sidecar");
    let root = scratch.path();
    let source = steady_fixture(root);
    let sidecar = root.join("steady_120.bpm.txt");

    let answer = scan(
        &root,
        &json!({ "action": "analyze", "input": source, "write_bpm_tag": true }),
    );
    assert_eq!(
        answer["bpm_sidecar"],
        json!(sidecar.display().to_string()),
        "the sidecar is the report's own tag path"
    );
    let text = fs::read_to_string(&sidecar).expect("the sidecar exists");
    assert!(text.ends_with('\n'), "the tag ends with a line break");
    let trimmed = text.trim();
    assert!(
        trimmed.chars().all(|c| c.is_ascii_digit() || c == '.')
            && trimmed.matches('.').count() == 1,
        "the tag is a plain decimal BPM: {text:?}"
    );
    let bpm: f64 = trimmed
        .parse()
        .unwrap_or_else(|e| panic!("the tag parses as a BPM: {e}: {text:?}"));
    assert!(
        (bpm - 120.0).abs() <= 2.0,
        "the tag carries the measured tempo: {bpm}"
    );

    // The occupied tag refuses the second write, and the replace switch
    // lifts the refusal. The analyze action carries no replace switch of its
    // own, so the replacement travels with an export.
    let request = json!({ "action": "analyze", "input": source, "write_bpm_tag": true });
    let refused = cli_fails(
        &root,
        &["--beat-analysis", request.to_string().as_str()],
        &[],
    );
    assert!(
        refused.contains("already exists") && refused.contains("overwrite"),
        "the refusal names the occupied tag and the switch: {refused}"
    );
    let tagged = root.join("tagged_export");
    let answer = scan(
        &root,
        &json!({
            "action": "export",
            "input": source,
            "output": tagged,
            "write_bpm_tag": true,
            "overwrite": true,
        }),
    );
    assert_eq!(
        answer["bpm_sidecar"],
        json!(sidecar.display().to_string()),
        "the export reports the replaced tag"
    );
    assert!(sidecar.is_file(), "the replaced tag is still there");

    // Without the switch no tag is written or reported.
    let plain = analyze(&root, &source);
    assert!(
        plain.get("bpm_sidecar").is_none(),
        "the plain analysis reports no tag: {plain}"
    );
}

#[test]
fn the_split_cuts_the_audio_at_beats_and_at_bars() {
    let scratch = Scratch::new("split");
    let root = scratch.path();
    let source = steady_fixture(root);

    // The beat split: one segment per beat boundary, closed by the timeline.
    let beat_dir = root.join("beat_segments");
    let answer = scan(
        &root,
        &json!({
            "action": "split",
            "input": source,
            "output": beat_dir,
            "split_mode": "beats",
            "split_format": "pcm16",
        }),
    );
    assert_eq!(answer["action"], json!("split"));
    assert_eq!(answer["split_mode"], json!("beats"));
    assert_eq!(answer["split_format"], json!("pcm16"));
    let files = array_of(&answer, "files");
    let expected = interior_boundaries(&answer, false) + 1;
    assert_eq!(
        files.len(),
        expected,
        "one segment per beat boundary: {:?}",
        files
    );
    assert!(expected >= 20, "the steady track splits into many segments");
    assert_eq!(
        fs::read_dir(&beat_dir).expect("the folder lists").count(),
        files.len(),
        "nothing but the segments is written"
    );
    let mut total_samples = 0usize;
    for (position, file) in files.iter().enumerate() {
        assert_eq!(file["index"], json!(position as u64));
        assert_eq!(
            file["file"],
            json!(format!("segment_{:04}.wav", position)),
            "the segments are named in order"
        );
        let path = PathBuf::from(file["path"].as_str().expect("a segment path"));
        assert!(path.is_file(), "the segment exists: {}", path.display());
        let samples = file["samples"].as_u64().expect("a sample count") as usize;
        assert!(samples > 0, "the segment carries audio");
        assert_wave_segment(&path, samples, 1, 16);
        let bytes = fs::metadata(&path).expect("the segment measures");
        assert_eq!(
            bytes.len() as u64,
            file["bytes"].as_u64().expect("a byte count"),
            "the segment carries the reported size"
        );
        if position > 0 {
            let previous = number(&files[position - 1], "end_seconds");
            assert!(
                (previous - number(file, "start_seconds")).abs() < 1e-9,
                "the segments are contiguous: {file:?}"
            );
        }
        total_samples += samples;
    }
    assert_eq!(
        number(&files[0], "start_seconds"),
        0.0,
        "the first segment opens the timeline"
    );
    assert!(
        (number(&files[files.len() - 1], "end_seconds") - DURATION_SECONDS).abs() < 1e-9,
        "the last segment closes the timeline"
    );
    assert_eq!(
        total_samples, TOTAL_FRAMES,
        "the segments carry the whole timeline without overlap"
    );

    // The bar split: one segment per downbeat boundary.
    let bar_dir = root.join("bar_segments");
    let bars = scan(
        &root,
        &json!({
            "action": "split",
            "input": source,
            "output": bar_dir,
            "split_mode": "bars",
        }),
    );
    assert_eq!(bars["split_mode"], json!("bars"));
    let bar_files = array_of(&bars, "files");
    let bar_expected = interior_boundaries(&bars, true) + 1;
    assert_eq!(
        bar_files.len(),
        bar_expected,
        "one segment per bar boundary: {bar_files:?}"
    );
    assert!(
        bar_files.len() < files.len(),
        "the bars are fewer than the beats"
    );
    let mut bar_total = 0usize;
    for (position, file) in bar_files.iter().enumerate() {
        assert_eq!(file["index"], json!(position as u64));
        let path = PathBuf::from(file["path"].as_str().expect("a segment path"));
        let samples = file["samples"].as_u64().expect("a sample count") as usize;
        assert_wave_segment(&path, samples, 1, 16);
        let seconds = samples as f64 / SAMPLE_RATE as f64;
        if position + 1 == bar_files.len() {
            // The grid may carry a final bar head past the last accent, so
            // the closing segment may be a sliver inside the timeline.
            assert!(
                seconds > 0.0 && seconds <= 2.8,
                "the closing bar segment stays inside the timeline: {seconds}"
            );
        } else {
            assert!(
                (1.2..=2.8).contains(&seconds),
                "bar {position} lasts about two seconds: {seconds}"
            );
        }
        bar_total += samples;
    }
    assert_eq!(bar_total, TOTAL_FRAMES, "the bars carry the whole timeline");

    // The float encoding writes four bytes per sample and names its code.
    let float_dir = root.join("float_segments");
    let floats = scan(
        &root,
        &json!({
            "action": "split",
            "input": source,
            "output": float_dir,
            "split_format": "float32",
        }),
    );
    let float_files = array_of(&floats, "files");
    assert!(!float_files.is_empty());
    for file in &float_files {
        let path = PathBuf::from(file["path"].as_str().expect("a segment path"));
        let samples = file["samples"].as_u64().expect("a sample count") as usize;
        assert_wave_segment(&path, samples, 3, 32);
        let bytes = fs::metadata(&path).expect("the segment measures");
        assert_eq!(
            bytes.len(),
            (46 + samples * 4) as u64,
            "the float segment carries four-byte samples"
        );
    }
}

// ---------------------------------------------------------------------------
// The settings surface, the environment, and the request contract.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_surface_lists_and_validates_the_operation() {
    let scratch = Scratch::new("registry");
    let root = scratch.data();

    // The describe answer is one JSON row per setting, and the operation is
    // one of them: a text row carrying the whole default document.
    let described = settings_describe(&root);
    let rows = described
        .as_array()
        .unwrap_or_else(|| panic!("the describe answer is a list of rows: {described}"));
    let row = |key: &str| -> Value {
        rows.iter()
            .find(|item| item["key"].as_str() == Some(key))
            .unwrap_or_else(|| panic!("the setting {key} is registered: {described}"))
            .clone()
    };
    let operation = row("beat_analysis");
    let defaults = operation["value"]
        .as_str()
        .or_else(|| operation["default"].as_str())
        .unwrap_or_else(|| panic!("the operation carries a default document: {operation}"));
    let parsed: Value = serde_json::from_str(defaults).expect("the default document parses");
    assert_eq!(parsed["beats_per_bar"], json!(4));
    assert_eq!(parsed["sensitivity"], json!(1.0));
    assert_eq!(parsed["split_format"], json!("pcm16"));
    assert_eq!(parsed["split_mode"], json!("beats"));
    assert_eq!(parsed["tempo_change_tolerance_percent"], json!(5));
    assert_eq!(parsed["tempo_max_bpm"], json!(220));
    assert_eq!(parsed["tempo_min_bpm"], json!(40));
    assert_eq!(parsed["tempo_window_seconds"], json!(5.0));
    assert_eq!(parsed["window_ms"], json!(46.0));
    assert_eq!(parsed["workers"], json!(0));
    assert_eq!(parsed["write_bpm_tag"], json!(false));

    // Every knob the analyzer reads is a setting of its own, held at the
    // value the analyzer ships with.
    for (key, value) in [
        ("beat_analysis.beats_per_bar", json!(4)),
        ("beat_analysis.sensitivity", json!(1.0)),
        ("beat_analysis.split_format", json!("pcm16")),
        ("beat_analysis.split_mode", json!("beats")),
        ("beat_analysis.tempo_change_tolerance_percent", json!(5)),
        ("beat_analysis.tempo_max_bpm", json!(220)),
        ("beat_analysis.tempo_min_bpm", json!(40)),
        ("beat_analysis.tempo_window_seconds", json!(5.0)),
        ("beat_analysis.window_ms", json!(46.0)),
        ("beat_analysis.workers", json!(0)),
        ("beat_analysis.write_bpm_tag", json!(false)),
    ] {
        assert_eq!(
            row(key)["value"],
            value,
            "{key} carries its shipped default"
        );
    }

    // The saved values round-trip through the settings surface.
    settings_set(&root, "beat_analysis.beats_per_bar=2");
    assert_eq!(
        settings_get(&root, "beat_analysis.beats_per_bar")["value"],
        json!(2)
    );
    settings_set(&root, "beat_analysis.sensitivity=2.5");
    assert_eq!(
        settings_get(&root, "beat_analysis.sensitivity")["value"],
        json!(2.5)
    );
    settings_set(&root, "beat_analysis.split_mode=bars");
    assert_eq!(
        settings_get(&root, "beat_analysis.split_mode")["value"],
        json!("bars")
    );
    settings_set(&root, "beat_analysis.write_bpm_tag=true");
    assert_eq!(
        settings_get(&root, "beat_analysis.write_bpm_tag")["value"],
        json!(true)
    );

    // Values outside a knob's range are refused where they are written.
    for (pair, named) in [
        ("beat_analysis.workers=-1", "workers"),
        ("beat_analysis.beats_per_bar=0", "beats_per_bar"),
        ("beat_analysis.beats_per_bar=65", "beats_per_bar"),
        ("beat_analysis.tempo_max_bpm=0", "tempo_max_bpm"),
        ("beat_analysis.tempo_min_bpm=10001", "tempo_min_bpm"),
        ("beat_analysis.sensitivity=0", "sensitivity"),
        ("beat_analysis.window_ms=0", "window_ms"),
        (
            "beat_analysis.tempo_window_seconds=0",
            "tempo_window_seconds",
        ),
        (
            "beat_analysis.tempo_change_tolerance_percent=101",
            "tempo_change_tolerance_percent",
        ),
        ("beat_analysis.split_mode=quarters", "split_mode"),
        ("beat_analysis.split_format=wav", "split_format"),
        ("beat_analysis.write_bpm_tag=maybe", "write_bpm_tag"),
    ] {
        let refused = cli_fails(&root, &["--settings-set", pair], &[]);
        assert!(
            refused.contains(named)
                || refused.contains("boolean")
                || refused.contains("true or false"),
            "the refusal of {pair} names the field: {refused}"
        );
    }

    // The whole document is a setting too, and it validates on the write.
    settings_set(&root, r#"beat_analysis={"beats_per_bar":3}"#);
    let saved: Value = serde_json::from_str(
        settings_get(&root, "beat_analysis")["value"]
            .as_str()
            .expect("the saved document is text"),
    )
    .expect("the saved document parses");
    assert_eq!(saved["beats_per_bar"], json!(3));

    // A request-only field never belongs to a saved document.
    let refused = cli_fails(
        &root,
        &[
            "--settings-set",
            r#"beat_analysis={"input":"C:/music/song.wav"}"#,
        ],
        &[],
    );
    assert!(
        refused.contains("input"),
        "the saved document refuses the request field: {refused}"
    );
    let refused = cli_fails(
        &root,
        &["--settings-set", r#"beat_analysis={"action":"analyze"}"#],
        &[],
    );
    assert!(
        refused.contains("action"),
        "the saved document refuses the action: {refused}"
    );
}

#[test]
fn a_dotted_setting_and_the_environment_reach_the_operation() {
    let scratch = Scratch::new("dotted");
    let root = scratch.data();
    let source = steady_fixture(scratch.path());

    // The saved document reaches the operation.
    settings_set(&root, "beat_analysis.beats_per_bar=2");
    let answer = analyze(&root, &source);
    assert_eq!(answer["beats_per_bar"], json!(2));
    assert!(
        answer["downbeat_count"].as_u64().unwrap_or(0) >= 8,
        "a two-beat bar opens more downbeats: {answer}"
    );

    // The environment reaches the operation the same way.
    let answer = scan_with_env(
        &root,
        &source,
        &[("DISC_LIBRARY_BEAT_ANALYSIS_SENSITIVITY", "7.5")],
    );
    assert_eq!(
        answer["sensitivity"],
        json!(7.5),
        "the environment sensitivity is read"
    );

    let answer = scan_with_env(
        &root,
        &source,
        &[("DISC_LIBRARY_BEAT_ANALYSIS_BEATS_PER_BAR", "2")],
    );
    assert_eq!(
        answer["beats_per_bar"],
        json!(2),
        "the environment bar length is read"
    );

    // A field the request names itself outranks the environment.
    let request = json!({ "action": "analyze", "input": source, "sensitivity": 3 });
    let answer = cli_ok(
        &root,
        &["--beat-analysis", request.to_string().as_str()],
        &[("DISC_LIBRARY_BEAT_ANALYSIS_SENSITIVITY", "7.5")],
    );
    assert_eq!(
        answer["sensitivity"],
        json!(3.0),
        "the request outranks the environment"
    );

    // A saved setting loses to the environment.
    settings_set(&root, "beat_analysis.sensitivity=9");
    let answer = scan_with_env(
        &root,
        &source,
        &[("DISC_LIBRARY_BEAT_ANALYSIS_SENSITIVITY", "7.5")],
    );
    assert_eq!(
        answer["sensitivity"],
        json!(7.5),
        "the environment outranks the saved setting"
    );

    // A value the analyzer refuses is refused where it is written.
    let refused = cli_fails(
        &root,
        &["--beat-analysis", request.to_string().as_str()],
        &[("DISC_LIBRARY_BEAT_ANALYSIS_BEATS_PER_BAR", "999")],
    );
    assert!(
        refused.contains("BEATS_PER_BAR"),
        "the refusal names the environment variable: {refused}"
    );
}

fn scan_with_env(data: &Path, source: &Path, envs: &[(&str, &str)]) -> Value {
    let request = json!({ "action": "analyze", "input": source });
    cli_ok(
        data,
        &["--beat-analysis", request.to_string().as_str()],
        envs,
    )
}

#[test]
fn the_request_contract_is_strict() {
    let scratch = Scratch::new("strict");
    let root = scratch.data();
    let source = steady_fixture(scratch.path());
    let source_text = source.display().to_string();

    let missing = cli_fails(&root, &["--beat-analysis", r#"{"action":"analyze"}"#], &[]);
    assert!(
        missing.contains("input"),
        "an analysis without a source is refused: {missing}"
    );

    let unknown = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "analyze", "input": source_text, "colour": 1 })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        unknown.contains("colour"),
        "an unknown field is refused: {unknown}"
    );

    let bad_action = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "dance", "input": source_text })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        bad_action.contains("action"),
        "an unknown action is refused: {bad_action}"
    );

    let missing_output = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "export", "input": source_text })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        missing_output.contains("output"),
        "an export without a destination is refused: {missing_output}"
    );

    let missing_split_output = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "split", "input": source_text })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        missing_split_output.contains("output"),
        "a split without a destination is refused: {missing_split_output}"
    );

    // An analysis request carries no destination, so one is refused too.
    let analyze_with_output = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "analyze", "input": source_text, "output": root })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        analyze_with_output.contains("output"),
        "an analysis request carries no destination: {analyze_with_output}"
    );

    // The split fields never belong to an analysis.
    let analyze_with_split = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "analyze", "input": source_text, "split_mode": "bars" })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        analyze_with_split.contains("split_mode"),
        "an analysis request carries no split mode: {analyze_with_split}"
    );

    // The tempo range must ascend.
    let flat_range = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({
                "action": "analyze",
                "input": source_text,
                "tempo_min_bpm": 220,
                "tempo_max_bpm": 220,
            })
            .to_string()
            .as_str(),
        ],
        &[],
    );
    assert!(
        flat_range.contains("lower bound"),
        "a flat tempo range is refused: {flat_range}"
    );
    let crossed_range = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({
                "action": "analyze",
                "input": source_text,
                "tempo_min_bpm": 300,
                "tempo_max_bpm": 220,
            })
            .to_string()
            .as_str(),
        ],
        &[],
    );
    assert!(
        crossed_range.contains("lower bound"),
        "a crossed tempo range is refused: {crossed_range}"
    );

    // Every numeric knob refuses values outside its range.
    for (field, value) in [
        ("sensitivity", json!(0)),
        ("sensitivity", json!(-1)),
        ("window_ms", json!(0.5)),
        ("window_ms", json!(10001)),
        ("beats_per_bar", json!(0)),
        ("beats_per_bar", json!(65)),
        ("tempo_window_seconds", json!(0.1)),
        ("tempo_window_seconds", json!(601)),
        ("tempo_change_tolerance_percent", json!(101)),
        ("tempo_max_bpm", json!(0)),
    ] {
        let refused = cli_fails(
            &root,
            &[
                "--beat-analysis",
                json!({ "action": "analyze", "input": source_text, field: value })
                    .to_string()
                    .as_str(),
            ],
            &[],
        );
        assert!(
            refused.contains(field),
            "the refusal of {field}={value} names the field: {refused}"
        );
    }

    // The choice fields refuse unknown values, and the shapes are read.
    let bad_split = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({
                "action": "split",
                "input": source_text,
                "output": root.join("nope"),
                "split_mode": "quarters",
            })
            .to_string()
            .as_str(),
        ],
        &[],
    );
    assert!(
        bad_split.contains("split_mode"),
        "an unknown split mode is refused: {bad_split}"
    );
    let bad_format = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({
                "action": "split",
                "input": source_text,
                "output": root.join("nope"),
                "split_format": "wav",
            })
            .to_string()
            .as_str(),
        ],
        &[],
    );
    assert!(
        bad_format.contains("split_format"),
        "an unknown split format is refused: {bad_format}"
    );
    let bad_switch = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "analyze", "input": source_text, "write_bpm_tag": "yes" })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        bad_switch.contains("write_bpm_tag"),
        "a non-switch tag switch is refused: {bad_switch}"
    );
    let bad_path = cli_fails(
        &root,
        &["--beat-analysis", r#"{"action":"analyze","input":42}"#],
        &[],
    );
    assert!(
        bad_path.contains("input"),
        "a numeric source path is refused: {bad_path}"
    );
    let bad_workers = cli_fails(
        &root,
        &[
            "--beat-analysis",
            json!({ "action": "analyze", "input": source_text, "workers": -1 })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        bad_workers.contains("workers"),
        "a negative worker count is refused: {bad_workers}"
    );
}

#[test]
fn the_served_surface_advertises_and_runs_the_operation() {
    let scratch = Scratch::new("serve");
    let root = scratch.data();
    let source = steady_fixture(scratch.path());
    let source_text = source.display().to_string();
    let server = Server::start(&root);

    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("the tool list");
    let tool = tools
        .iter()
        .find(|item| item["name"].as_str() == Some("beat_analysis"))
        .unwrap_or_else(|| panic!("the operation is advertised: {listed}"));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"]
        .as_object()
        .expect("the schema lists properties");
    for expected in [
        "action",
        "input",
        "output",
        "overwrite",
        "sensitivity",
        "tempo_min_bpm",
        "tempo_max_bpm",
        "window_ms",
        "beats_per_bar",
        "tempo_window_seconds",
        "tempo_change_tolerance_percent",
        "split_mode",
        "split_format",
        "write_bpm_tag",
        "workers",
    ] {
        assert!(
            properties.contains_key(expected),
            "the closed schema names {expected}"
        );
    }
    assert_eq!(
        properties["action"]["enum"],
        json!(["analyze", "export", "split"])
    );
    assert_eq!(properties["sensitivity"]["exclusiveMinimum"], json!(0.0));
    assert!(
        properties["sensitivity"].get("maximum").is_none(),
        "sensitivity carries no artificial ceiling: {}",
        properties["sensitivity"]
    );
    for bounded in [
        ("tempo_min_bpm", json!(1), json!(10000)),
        ("tempo_max_bpm", json!(1), json!(10000)),
        ("window_ms", json!(1.0), json!(10000.0)),
        ("beats_per_bar", json!(1), json!(64)),
        ("tempo_window_seconds", json!(0.25), json!(600.0)),
        ("tempo_change_tolerance_percent", json!(0), json!(100)),
    ] {
        assert_eq!(properties[bounded.0]["minimum"], bounded.1);
        assert_eq!(properties[bounded.0]["maximum"], bounded.2);
    }
    assert_eq!(properties["split_mode"]["enum"], json!(["beats", "bars"]));
    assert_eq!(
        properties["split_format"]["enum"],
        json!(["pcm16", "float32"])
    );
    assert_eq!(properties["workers"]["minimum"], json!(0));
    assert!(
        properties["workers"].get("maximum").is_none(),
        "workers carries no artificial ceiling: {}",
        properties["workers"]
    );
    assert!(
        schema["allOf"].is_array(),
        "action-specific schema constraints are advertised: {schema}"
    );
    assert_eq!(
        schema["oneOf"].as_array().expect("two call forms").len(),
        2,
        "the direct and wrapped call forms are both advertised"
    );

    // The flat form: the source path as a plain string beside the fields.
    let answer = server.call(
        "beat_analysis",
        json!({ "input": source_text, "action": "analyze" }),
    );
    assert_eq!(
        answer["isError"],
        json!(false),
        "the flat call succeeds: {answer}"
    );
    let report = call_answer(&answer);
    assert_eq!(report["operation"], json!("beat_analysis"));
    assert!((number(&report, "tempo_bpm") - 120.0).abs() <= 2.0);
    assert!(array_of(&report, "beats").len() >= 20);

    // The wrapped form: every field inside the input object.
    let wrapped = server.call(
        "beat_analysis",
        json!({ "input": { "input": source_text, "action": "analyze" } }),
    );
    assert_eq!(
        wrapped["isError"],
        json!(false),
        "the wrapped call succeeds: {wrapped}"
    );
    assert_eq!(call_answer(&wrapped)["operation"], json!("beat_analysis"));

    // Positive sensitivities above the old 1000 cap and below 0.01 are
    // accepted by the served handler just as the schema advertises.
    for sensitivity in [0.001, 1001.0, 5000.0] {
        let answer = server.call(
            "beat_analysis",
            json!({
                "input": source_text,
                "action": "analyze",
                "sensitivity": sensitivity,
            }),
        );
        assert_eq!(
            answer["isError"],
            json!(false),
            "served handler must honor sensitivity={sensitivity}: {answer}"
        );
        assert_eq!(call_answer(&answer)["sensitivity"], json!(sensitivity));
    }

    // The wire contract refuses what the core refuses.
    for invalid in [
        json!({ "action": "analyze", "input": source_text, "output": scratch.path().join("nope") }),
        json!({ "action": "analyze", "input": source_text, "colour": 1 }),
        json!({ "action": "dance", "input": source_text }),
        json!({ "action": "analyze", "input": source_text, "sensitivity": 0 }),
        json!({ "action": "analyze", "input": source_text, "beats_per_bar": 65 }),
        json!({
            "action": "split",
            "input": source_text,
            "output": scratch.path().join("nope"),
            "split_mode": "quarters",
        }),
        json!({ "input": { "action": "dance", "input": source_text } }),
        json!({
            "action": "analyze",
            "input": source_text,
            "tempo_min_bpm": 220,
            "tempo_max_bpm": 220,
        }),
    ] {
        let refused = server.call("beat_analysis", invalid.clone());
        assert_eq!(
            refused["isError"],
            json!(true),
            "the wire must reject {invalid}: {refused}"
        );
    }

    // The server stays up and answers after every refusal.
    let alive = server.call(
        "beat_analysis",
        json!({ "input": source_text, "action": "analyze" }),
    );
    assert_eq!(
        alive["isError"],
        json!(false),
        "the server stays up: {alive}"
    );
    assert_eq!(call_answer(&alive)["operation"], json!("beat_analysis"));
}

#[test]
fn the_worker_count_never_changes_the_measurement() {
    let scratch = Scratch::new("workers");
    let root = scratch.path();
    let source = steady_fixture(root);

    let mut measurements = Vec::new();
    let host_cpus = std::thread::available_parallelism()
        .map(|count| count.get() as u64)
        .unwrap_or(1);
    let above_host_cpus = host_cpus + 4;
    for workers in [1u64, 3, 8, above_host_cpus] {
        let request = json!({ "action": "analyze", "input": source, "workers": workers });
        let answer = scan(&root, &request);
        assert_eq!(
            answer["workers"],
            json!(workers),
            "the report names the exact active worker count without clamping to host CPUs"
        );
        measurements.push(measurement(&answer));
    }
    assert_eq!(
        measurements[0], measurements[1],
        "one worker and three workers measure identically"
    );
    assert_eq!(
        measurements[1], measurements[2],
        "three workers and eight workers measure identically"
    );
    assert_eq!(
        measurements[2], measurements[3],
        "explicit workers above host CPUs measure identically"
    );

    // When requested workers exceed frame_count, the report accurately names
    // the frame-bounded active worker count that actually ran.
    let over_frames = scan(
        &root,
        &json!({ "action": "analyze", "input": source, "workers": 5000 }),
    );
    assert_eq!(
        over_frames["workers"],
        over_frames["frame_count"],
        "report workers must match actual active workers when request exceeds frame_count: {over_frames}"
    );
    assert_eq!(
        measurement(&over_frames),
        measurements[0],
        "frame-bounded workers still measure identically"
    );

    // The automatic worker count measures the same measurement.
    let automatic = analyze(&root, &source);
    let expected_auto = host_cpus.min(automatic["frame_count"].as_u64().unwrap_or(1));
    assert_eq!(automatic["workers"], json!(expected_auto));
    assert_eq!(
        measurement(&automatic),
        measurements[0],
        "the automatic worker count measures identically"
    );
}

#[test]
fn the_runtime_settings_accept_values_across_the_whole_domain() {
    let scratch = Scratch::new("domain");
    let root = scratch.data();
    let source = steady_fixture(scratch.path());
    let source_text = source.display().to_string();

    // Every knob accepts its whole documented range where it is saved,
    // including positive sensitivities above 1000 without an artificial cap.
    for pair in [
        "beat_analysis.sensitivity=0.001",
        "beat_analysis.sensitivity=0.01",
        "beat_analysis.sensitivity=1000",
        "beat_analysis.sensitivity=5000",
        "beat_analysis.window_ms=1",
        "beat_analysis.window_ms=10000",
        "beat_analysis.tempo_min_bpm=1",
        "beat_analysis.tempo_max_bpm=10000",
        "beat_analysis.beats_per_bar=1",
        "beat_analysis.beats_per_bar=64",
        "beat_analysis.tempo_window_seconds=0.25",
        "beat_analysis.tempo_window_seconds=600",
        "beat_analysis.tempo_change_tolerance_percent=0",
        "beat_analysis.tempo_change_tolerance_percent=100",
        "beat_analysis.workers=1000000",
        "beat_analysis.split_mode=bars",
        "beat_analysis.split_format=float32",
    ] {
        settings_set(&root, pair);
    }

    // Large windows are honored without a 32,768-sample cap, and worker counts
    // report actual active workers (bounded by frame_count, not host CPUs).
    let one_sec = scan(
        &root,
        &json!({ "action": "analyze", "input": source_text, "window_ms": 1000, "workers": 4 }),
    );
    assert_eq!(
        one_sec["window_samples"],
        json!(65536),
        "1000 ms at 44.1 kHz must round to 65536 samples without a 32768 cap: {one_sec}"
    );
    assert_eq!(one_sec["workers"], json!(4));

    let ten_sec = scan(
        &root,
        &json!({ "action": "analyze", "input": source_text, "window_ms": 10000, "workers": 8 }),
    );
    assert_eq!(
        ten_sec["window_samples"],
        json!(524288),
        "10000 ms at 44.1 kHz must round to 524288 samples without a 32768 cap: {ten_sec}"
    );
    assert_eq!(ten_sec["frame_count"], json!(1));
    assert_eq!(
        ten_sec["workers"],
        json!(1),
        "single-frame analysis must report 1 active worker, not the 8 requested: {ten_sec}"
    );

    // Every knob accepts its extremes in a live request, and the analyzer
    // answers every one of them with a report.
    for extra in [
        json!({ "sensitivity": 0.001 }),
        json!({ "sensitivity": 1000 }),
        json!({ "sensitivity": 5000 }),
        json!({ "window_ms": 1 }),
        json!({ "window_ms": 10000 }),
        json!({ "tempo_min_bpm": 1, "tempo_max_bpm": 10000 }),
        json!({ "beats_per_bar": 64 }),
        json!({ "tempo_window_seconds": 0.25 }),
        json!({ "tempo_change_tolerance_percent": 100 }),
        json!({ "workers": 1024 }),
    ] {
        let mut request = json!({ "action": "analyze", "input": source_text });
        for (key, value) in extra.as_object().expect("an object of extremes") {
            request[key.clone()] = value.clone();
        }
        let answer = scan(&root, &request);
        assert_eq!(
            answer["operation"],
            json!("beat_analysis"),
            "{extra} is answered"
        );
        assert_eq!(answer["action"], json!("analyze"));
        assert!(answer["frame_count"].as_u64().unwrap_or(0) >= 1);
    }

    // The extremes the saved document holds reach a live analysis too.
    let answer = analyze(&root, &source);
    assert_eq!(answer["operation"], json!("beat_analysis"));
}
