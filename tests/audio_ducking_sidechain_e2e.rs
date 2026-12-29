//! End-to-end coverage of the broadcast sidechain ducking and per-source
//! routing operation: real WAV fixtures in, a ducked program with routed
//! output tracks (default 6, runtime-configurable without a hardcoded
//! ceiling), a monitor mix and per-track stems out, through the CLI and the
//! served MCP surface alike.
//!
//! Every test runs the shipped `disc-library` binary against fixtures this
//! file writes itself, so the assertions exercise the real engine rather than
//! a stand-in: the sidechain detector closes on the voice source, the routing
//! matrix spreads the sources across the configured recording tracks, and no
//! sample is ever dropped.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

const RATE: u32 = 44_100;

// ---------------------------------------------------------------------------
// Scratch folder: every test owns a fresh directory inside the work tree.
// ---------------------------------------------------------------------------

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir()
            .join("audio-ducking-scratch")
            .join(format!("{label}-{}-{id}", std::process::id()));
        fs::create_dir_all(&root).expect("the scratch folder is created");
        Scratch { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn data(&self) -> PathBuf {
        self.root.join("data")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------
// Fixtures: pure tones written as 16-bit PCM WAV files.
// ---------------------------------------------------------------------------

fn tone_samples_at(rate: u32, channels: u16, seconds: f64, freq: f64, amplitude: f64) -> Vec<i16> {
    let frames = (seconds * f64::from(rate)) as usize;
    let ch = usize::from(channels.max(1));
    let mut samples = Vec::with_capacity(frames * ch);
    for index in 0..frames {
        let phase = std::f64::consts::TAU * freq * (index as f64 / f64::from(rate));
        let value = (amplitude * 32_767.0 * phase.sin()).round() as i16;
        for _ in 0..ch {
            samples.push(value);
        }
    }
    samples
}

fn tone_samples(seconds: f64, freq: f64, amplitude: f64) -> Vec<i16> {
    tone_samples_at(RATE, 1, seconds, freq, amplitude)
}

fn write_wav_channels_at(path: &Path, rate: u32, channels: u16, samples: &[i16]) {
    let channels = channels.max(1);
    let block_align = channels * 2;
    let byte_rate = rate * u32::from(block_align);
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&channels.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&byte_rate.to_le_bytes());
    data.extend_from_slice(&block_align.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

fn write_wav_at(path: &Path, rate: u32, samples: &[i16]) {
    write_wav_channels_at(path, rate, 1, samples);
}

/// Two seconds of 220 Hz music bed at 0.4 full scale.
fn music_wav(root: &Path) -> PathBuf {
    let path = root.join("music.wav");
    write_wav_at(&path, RATE, &tone_samples(2.0, 220.0, 0.4));
    path
}

/// Two seconds of 440 Hz voice at 0.4 full scale: loud enough to sit well
/// above the -24 dB threshold and drive the sidechain shut.
fn voice_wav(root: &Path) -> PathBuf {
    let path = root.join("voice.wav");
    write_wav_at(&path, RATE, &tone_samples(2.0, 440.0, 0.4));
    path
}

/// One second of 440 Hz voice followed by one second of silence: the key
/// speaks, then goes quiet, which is what the hold control must survive.
fn voice_burst_wav(root: &Path) -> PathBuf {
    let path = root.join("voice_burst.wav");
    let mut samples = tone_samples(1.0, 440.0, 0.4);
    samples.extend(std::iter::repeat_n(0i16, RATE as usize));
    write_wav_at(&path, RATE, &samples);
    path
}

/// Two seconds of 220 Hz at 0.02 full scale: far below the threshold, so it
/// can never trigger the duck.
fn quiet_wav(root: &Path) -> PathBuf {
    let path = root.join("quiet.wav");
    write_wav_at(&path, RATE, &tone_samples(2.0, 220.0, 0.02));
    path
}

/// One second of 220 Hz: shorter than the program, so its track must be
/// zero-padded rather than truncated.
fn short_wav(root: &Path) -> PathBuf {
    let path = root.join("short.wav");
    write_wav_at(&path, RATE, &tone_samples(1.0, 220.0, 0.4));
    path
}

/// Two seconds of 440 Hz mono voice at 22.05 kHz for mixed-rate regression coverage.
fn voice_22k_mono_wav(root: &Path) -> PathBuf {
    let path = root.join("voice_22k_mono.wav");
    write_wav_channels_at(
        &path,
        22_050,
        1,
        &tone_samples_at(22_050, 1, 2.0, 440.0, 0.45),
    );
    path
}

/// Two seconds of 48 kHz stereo music bed (220 Hz left, 330 Hz right).
fn music_48k_stereo_wav(root: &Path) -> PathBuf {
    let path = root.join("music_48k_stereo.wav");
    let rate = 48_000u32;
    let frames = (2.0 * f64::from(rate)) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let t = index as f64 / f64::from(rate);
        let left = (0.4 * 32_767.0 * (std::f64::consts::TAU * 220.0 * t).sin()).round() as i16;
        let right = (0.4 * 32_767.0 * (std::f64::consts::TAU * 330.0 * t).sin()).round() as i16;
        samples.push(left);
        samples.push(right);
    }
    write_wav_channels_at(&path, rate, 2, &samples);
    path
}

/// Read back the WAV header `(sample_rate, channels, frames)` and RMS amplitude.
fn read_wav_info_and_rms(path: &Path) -> (u32, u16, usize, f64) {
    let data = fs::read(path).expect("the output reads back");
    assert_eq!(&data[..4], b"RIFF", "the output is a RIFF wave");
    assert_eq!(&data[8..12], b"WAVE", "the output is a wave file");
    let mut pos = 12;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits = 0u16;
    let mut data_offset = None;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        if id == b"fmt " {
            audio_format = u16::from_le_bytes([data[pos + 8], data[pos + 9]]);
            channels = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
            sample_rate = u32::from_le_bytes([
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            bits = u16::from_le_bytes([data[pos + 22], data[pos + 23]]);
        } else if id == b"data" {
            data_offset = Some((pos + 8, size));
            break;
        }
        pos += 8 + size + (size & 1);
    }
    let (start, size) = data_offset.expect("the wave carries a data chunk");
    let width = usize::from(bits) / 8;
    assert!(width > 0, "the fmt chunk names a sample width");
    assert!(channels > 0, "the fmt chunk names a channel count");
    let total_samples = size / width;
    let frames = total_samples / usize::from(channels);
    let mut sum_sq = 0.0_f64;
    for index in 0..total_samples {
        let at = start + index * width;
        let sample = match audio_format {
            3 => f32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as f64,
            1 => i16::from_le_bytes([data[at], data[at + 1]]) as f64 / 32_768.0,
            other => panic!("the wave format {other} is not read by this test"),
        };
        sum_sq += sample * sample;
    }
    (
        sample_rate,
        channels,
        frames,
        (sum_sq / total_samples as f64).sqrt(),
    )
}

fn read_wav_rms(path: &Path) -> f64 {
    read_wav_info_and_rms(path).3
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's saved fields. Each
/// test strips them so a host export cannot move the assertions.
fn operation_envs() -> [&'static str; 8] {
    [
        "DISC_LIBRARY_AUDIO_DUCKING",
        "DISC_LIBRARY_AUDIO_DUCKING_ENABLED",
        "DISC_LIBRARY_AUDIO_DUCKING_THRESHOLD_DB",
        "DISC_LIBRARY_AUDIO_DUCKING_RATIO",
        "DISC_LIBRARY_AUDIO_DUCKING_AMOUNT_DB",
        "DISC_LIBRARY_AUDIO_DUCKING_ATTACK_MS",
        "DISC_LIBRARY_AUDIO_DUCKING_RELEASE_MS",
        "DISC_LIBRARY_AUDIO_DUCKING_HOLD_MS",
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

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key], &[])
}

/// Run the operation through the CLI flag and answer with its JSON report.
fn ducking(data: &Path, request: &str) -> Value {
    cli_ok(data, &["--audio-ducking", request], &[])
}

fn ducking_fails(data: &Path, request: &str) -> String {
    cli_fails(data, &["--audio-ducking", request], &[])
}

/// Build a request object for the operation. The output path is unique per
/// call so repeated runs never collide with a previous output.
fn request(root: &Path, name: &str, action: &str, sources: Value, extra: Value) -> String {
    let out = root.join(format!("{name}.wav"));
    let mut body = json!({
        "action": action,
        "sources": sources,
        "output": out.display().to_string(),
    });
    if let Value::Object(map) = extra {
        for (key, value) in map {
            body[key] = value;
        }
    }
    body.to_string()
}

fn source(path: &Path) -> Value {
    json!({ "source": path.display().to_string() })
}

// ---------------------------------------------------------------------------
// Served MCP helpers.
// ---------------------------------------------------------------------------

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

/// The status action answers with the effective controls and needs no files.
#[test]
fn status_answers_with_the_effective_controls() {
    let scratch = Scratch::new("status");
    let root = scratch.path();
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    let answer = ducking(root, r#"{"action":"status"}"#);
    assert_eq!(answer["operation"], json!("audio_ducking"));
    assert_eq!(answer["action"], json!("status"));
    assert_eq!(answer["max_output_tracks"], json!(6));
    assert_eq!(answer["roles"], json!(["key", "ducked"]));
    assert_eq!(answer["actions"], json!(["duck", "route", "status"]));
    assert_eq!(answer["ducking"]["threshold_db"], json!(-24.0));
    assert_eq!(answer["ducking"]["ratio"], json!(4.0));
    assert_eq!(answer["ducking"]["amount_db"], json!(18.0));
    assert_eq!(answer["ducking"]["attack_ms"], json!(10.0));
    assert_eq!(answer["ducking"]["release_ms"], json!(250.0));
    assert_eq!(answer["ducking"]["hold_ms"], json!(120.0));

    // The request outranks nothing here: explicit controls are echoed back.
    let explicit = ducking(
        root,
        r#"{"action":"status","threshold_db":-30.0,"ratio":8.0,"amount_db":12.0,
            "attack_ms":20.0,"release_ms":400.0,"hold_ms":250.0,"max_output_tracks":16}"#,
    );
    assert_eq!(explicit["max_output_tracks"], json!(16));
    assert_eq!(explicit["ducking"]["threshold_db"], json!(-30.0));
    assert_eq!(explicit["ducking"]["ratio"], json!(8.0));
    assert_eq!(explicit["ducking"]["amount_db"], json!(12.0));
    assert_eq!(explicit["ducking"]["attack_ms"], json!(20.0));
    assert_eq!(explicit["ducking"]["release_ms"], json!(400.0));
    assert_eq!(explicit["ducking"]["hold_ms"], json!(250.0));

    // A status run touches no file at all: the only entry is the data folder.
    let entries: Vec<String> = fs::read_dir(root)
        .expect("the scratch is readable")
        .map(|entry| {
            entry
                .expect("the entry reads")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(
        entries.iter().all(|name| name == "data"),
        "the status action writes nothing into the scratch folder: {entries:?}"
    );
}

/// The duck lowers the music while the voice is up, the route leaves every
/// source alone, and a quiet key never triggers the duck at all.
#[test]
fn duck_lowers_the_music_while_the_voice_is_up() {
    let scratch = Scratch::new("duck-lowers-music");
    let root = scratch.path();
    let music = music_wav(root);
    let voice = voice_wav(root);
    let quiet = quiet_wav(root);
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    // The duck: the music is ducked, the voice is the key.
    let ducked_dir = root.join("duck-tracks");
    let ducked_monitor = root.join("duck-monitor.wav");
    let ducked = ducking(
        root,
        &request(
            root,
            "ducked",
            "duck",
            json!([source(&music), { "source": voice.display().to_string(), "role": "key" }]),
            json!({
                "tracks_dir": ducked_dir.display().to_string(),
                "monitor": ducked_monitor.display().to_string(),
            }),
        ),
    );
    assert_eq!(ducked["action"], json!("duck"));
    assert_eq!(ducked["ducking"]["applied"], json!(true));
    assert_eq!(ducked["frames"], json!(88_200));
    assert_eq!(ducked["duration_ms"], json!(2_000));
    assert_eq!(ducked["channels"], json!(1));
    assert_eq!(ducked["sample_rate"], json!(RATE));
    assert_eq!(ducked["audio_preserved"], json!(true));

    let ducked_sources = ducked["sources"].as_array().expect("the source audit");
    assert_eq!(ducked_sources.len(), 2);
    assert_eq!(ducked_sources[0]["role"], json!("ducked"));
    assert_eq!(ducked_sources[0]["track"], json!(1));
    assert_eq!(ducked_sources[1]["role"], json!("key"));
    assert_eq!(ducked_sources[1]["track"], json!(2));
    // The music track was actively ducked for essentially the whole program:
    // the voice speaks for two seconds at -11 dBFS, far above the -24 dB
    // threshold.
    let ducked_frames = ducked_sources[0]["ducked_frames"]
        .as_u64()
        .expect("ducked frames");
    assert!(
        ducked_frames > 80_000,
        "the music is ducked for the voice, got {ducked_frames} of 88200 frames"
    );
    let reduction = ducked_sources[0]["max_reduction_db"]
        .as_f64()
        .expect("reduction");
    assert!(
        reduction > 6.0,
        "the duck reduces the music by more than 6 dB, got {reduction}"
    );
    assert_eq!(ducked_sources[1]["ducked_frames"], json!(0));
    assert_eq!(ducked_sources[1]["max_reduction_db"], json!(0.0));

    // The route: the same two sources, no ducking at all.
    let routed_dir = root.join("route-tracks");
    let routed = ducking(
        root,
        &request(
            root,
            "routed",
            "route",
            json!([source(&music), { "source": voice.display().to_string(), "role": "key" }]),
            json!({ "tracks_dir": routed_dir.display().to_string() }),
        ),
    );
    assert_eq!(routed["action"], json!("route"));
    assert_eq!(routed["ducking"]["applied"], json!(false));
    assert_eq!(routed["audio_preserved"], json!(true));
    let routed_sources = routed["sources"].as_array().expect("the source audit");
    assert_eq!(routed_sources[0]["ducked_frames"], json!(0));
    assert_eq!(routed_sources[0]["max_reduction_db"], json!(0.0));

    // The music track is measurably quieter when ducked: the integrated
    // loudness of track 1 must fall by well over 6 dB, while the voice track
    // is untouched by the duck.
    let ducked_music_lufs = ducked["tracks"][0]["loudness_lufs"]
        .as_f64()
        .expect("ducked LUFS");
    let routed_music_lufs = routed["tracks"][0]["loudness_lufs"]
        .as_f64()
        .expect("route LUFS");
    assert!(
        routed_music_lufs - ducked_music_lufs > 6.0,
        "the ducked music track is quieter than the routed one, got {} vs {}",
        ducked_music_lufs,
        routed_music_lufs
    );
    let ducked_voice_lufs = ducked["tracks"][1]["loudness_lufs"]
        .as_f64()
        .expect("voice LUFS");
    let routed_voice_lufs = routed["tracks"][1]["loudness_lufs"]
        .as_f64()
        .expect("voice LUFS");
    assert!(
        (ducked_voice_lufs - routed_voice_lufs).abs() < 0.5,
        "the voice track is never ducked, got {} vs {}",
        ducked_voice_lufs,
        routed_voice_lufs
    );

    // The written program really moved: the ducked mix is quieter than the
    // routed mix over the whole two seconds.
    let ducked_rms = read_wav_rms(&root.join("ducked.wav"));
    let routed_rms = read_wav_rms(&root.join("routed.wav"));
    assert!(
        ducked_rms < routed_rms * 0.92,
        "the ducked program is quieter than the routed one, got {ducked_rms} vs {routed_rms}"
    );

    // A quiet key never triggers the duck.
    let quiet_key = ducking(
        root,
        &request(
            root,
            "quiet-key",
            "duck",
            json!([source(&music), { "source": quiet.display().to_string(), "role": "key" }]),
            json!({}),
        ),
    );
    let quiet_sources = quiet_key["sources"].as_array().expect("the source audit");
    assert_eq!(quiet_sources[0]["ducked_frames"], json!(0));
    assert_eq!(quiet_sources[0]["max_reduction_db"], json!(0.0));
    assert_eq!(quiet_key["audio_preserved"], json!(true));
}

/// Seven sources spread across the six recording tracks: auto-assignment
/// round-robins, an explicit track is honoured, a short source is zero-padded
/// on its own track, the monitor and stem outputs are written, and the mute
/// and gain fields are reported honestly.
#[test]
fn route_spreads_sources_across_six_tracks_and_writes_monitor_and_stems() {
    let scratch = Scratch::new("route-matrix");
    let root = scratch.path();
    let music = music_wav(root);
    let voice = voice_wav(root);
    let quiet = quiet_wav(root);
    let short = short_wav(root);
    let tracks_dir = root.join("stems");
    let monitor = root.join("monitor.wav");
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    // Sources 0 and 1 auto-assign to tracks 1 and 2; source 2 names track 6
    // explicitly with a -6 dB trim and monitor send; sources 3 to 6 auto-fill
    // tracks 3, 4, 5 and then wrap onto 6.
    let sources = json!([
        { "source": music.display().to_string(), "monitor": true },
        { "source": voice.display().to_string(), "role": "key", "monitor": true },
        { "source": quiet.display().to_string(), "track": 6, "gain_db": -6.0, "monitor": true },
        { "source": short.display().to_string() },
        { "source": music.display().to_string() },
        { "source": voice.display().to_string(), "role": "key", "gain_db": -6.0 },
        { "source": quiet.display().to_string(), "mute": true },
    ]);
    let answer = ducking(
        root,
        &request(
            root,
            "routed",
            "route",
            sources,
            json!({
                "tracks_dir": tracks_dir.display().to_string(),
                "monitor": monitor.display().to_string(),
            }),
        ),
    );
    assert_eq!(answer["action"], json!("route"));
    assert_eq!(answer["frames"], json!(88_200));
    assert_eq!(answer["audio_preserved"], json!(true));
    assert_eq!(answer["tracks"].as_array().expect("tracks").len(), 6);

    let reported = answer["sources"].as_array().expect("the source audit");
    assert_eq!(reported.len(), 7);
    let tracks: Vec<u64> = reported
        .iter()
        .map(|entry| entry["track"].as_u64().expect("track"))
        .collect();
    assert_eq!(tracks, vec![1, 2, 6, 3, 4, 5, 6]);
    assert_eq!(reported[2]["gain_db"], json!(-6.0));
    assert_eq!(reported[5]["gain_db"], json!(-6.0));
    assert_eq!(reported[6]["muted"], json!(true));
    // The short source keeps its own frames; its track is padded to the
    // program length so no sample is dropped.
    assert_eq!(reported[3]["frames"], json!(44_100));

    let track_plans = answer["tracks"].as_array().expect("the track plan");
    let plan_sources: Vec<Vec<u64>> = track_plans
        .iter()
        .map(|plan| {
            plan["sources"]
                .as_array()
                .expect("plan sources")
                .iter()
                .map(|index| index.as_u64().expect("index"))
                .collect()
        })
        .collect();
    assert_eq!(
        plan_sources,
        vec![vec![0], vec![1], vec![3], vec![4], vec![5], vec![2, 6]]
    );
    for plan in track_plans {
        assert_eq!(plan["frames"], json!(88_200));
    }
    assert_eq!(track_plans[2]["sources"], json!([3]));
    assert_eq!(track_plans[2]["frames"], json!(88_200));

    // Every stem is written as WAV at the full program length.
    let stems = answer["stems"].as_array().expect("the stems");
    assert_eq!(stems.len(), 6);
    for (position, stem) in stems.iter().enumerate() {
        assert_eq!(stem["format"], json!("wav"));
        assert_eq!(stem["frames"], json!(88_200));
        assert_eq!(stem["channels"], json!(1));
        let path = Path::new(stem["output"].as_str().expect("stem path"));
        assert!(
            path.is_file(),
            "stem {} exists at {}",
            position,
            path.display()
        );
        assert_eq!(
            stem["track"],
            json!(u64::try_from(position + 1).expect("track"))
        );
    }

    // The monitor mix carries every monitored source at the program length.
    assert_eq!(answer["monitor"]["written"], json!(true));
    let monitor_path = Path::new(answer["monitor"]["path"].as_str().expect("monitor path"));
    assert!(monitor_path.is_file(), "the monitor mix exists");
    assert_eq!(answer["monitor"]["frames"], json!(88_200));

    // The program itself is written at the routed length.
    assert!(
        root.join("routed.wav").is_file(),
        "the routed program exists"
    );
}

/// The hold control keeps the duck closed after the voice stops: with a long
/// hold the music stays down through the silent tail, with a short hold the
/// duck releases and the music comes back up.
#[test]
fn hold_keeps_the_duck_closed_after_the_voice_stops() {
    let scratch = Scratch::new("hold");
    let root = scratch.path();
    let music = music_wav(root);
    let burst = voice_burst_wav(root);
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    let run = |name: &str, hold_ms: f64| -> Value {
        ducking(
            root,
            &request(
                root,
                name,
                "duck",
                json!([source(&music), { "source": burst.display().to_string(), "role": "key" }]),
                json!({
                    "threshold_db": -30.0,
                    "ratio": 8.0,
                    "amount_db": 18.0,
                    "attack_ms": 10.0,
                    "release_ms": 20.0,
                    "hold_ms": hold_ms,
                }),
            ),
        )
    };
    let held = run("held", 5_000.0);
    let released = run("released", 10.0);

    assert_eq!(held["ducking"]["hold_ms"], json!(5_000.0));
    assert_eq!(released["ducking"]["hold_ms"], json!(10.0));
    assert_eq!(held["audio_preserved"], json!(true));
    assert_eq!(released["audio_preserved"], json!(true));

    let held_frames = held["sources"][0]["ducked_frames"]
        .as_u64()
        .expect("held frames");
    let released_frames = released["sources"][0]["ducked_frames"]
        .as_u64()
        .expect("released frames");
    assert!(
        held_frames > 80_000,
        "the long hold keeps the duck shut through the silent tail, got {held_frames}"
    );
    assert!(
        held_frames > released_frames + 20_000,
        "the hold keeps the music down for at least 20000 more frames than no hold, got {held_frames} vs {released_frames}"
    );
    // Both runs duck the music just as deeply while the voice speaks.
    assert!(
        held["sources"][0]["max_reduction_db"]
            .as_f64()
            .expect("held depth")
            > 10.0
    );
    assert!(
        released["sources"][0]["max_reduction_db"]
            .as_f64()
            .expect("released depth")
            > 10.0
    );
}

/// Every invalid request is refused with a non-zero exit and an error that
/// names the offending field. Every structured case serializes JSON through
/// `serde_json` so Windows paths with backslashes are always escaped properly.
#[test]
fn invalid_requests_are_refused_with_a_nonzero_exit() {
    let scratch = Scratch::new("invalid");
    let root = scratch.path();
    let music = music_wav(root);
    let music_text = music.display().to_string();
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    let out = |name: &str| root.join(format!("{name}.wav")).display().to_string();
    let mut cases: Vec<(String, &str)> = Vec::new();

    // A missing or empty sources list, including a Windows-style backslash path
    // to guard against unescaped path interpolation regressions.
    cases.push((
        json!({ "action": "duck", "output": out("no-sources") }).to_string(),
        "needs a sources list",
    ));
    cases.push((
        json!({ "action": "duck", "output": r"C:\Users\studio\audio\no-sources.wav" }).to_string(),
        "needs a sources list",
    ));
    cases.push((
        json!({ "action": "route", "sources": [], "output": out("empty") }).to_string(),
        "sources",
    ));
    cases.push((
        json!({ "action": "route", "sources": {}, "output": out("not-array") }).to_string(),
        "sources must be an array",
    ));
    cases.push((
        json!({ "action": "route", "sources": [42], "output": out("not-object") }).to_string(),
        "sources[0] must be a JSON object",
    ));

    // Unknown fields at both levels.
    cases.push((
        json!({ "action": "status", "nope": 1 }).to_string(),
        r#"Unknown audio_ducking field "nope""#,
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text, "nope": 1 }],
            "output": out("unknown-source-field"),
        })
        .to_string(),
        r#"Unknown audio_ducking sources[0] field "nope""#,
    ));

    // Bad roles, tracks and gains.
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text, "role": "loud" }],
            "output": out("bad-role"),
        })
        .to_string(),
        "role",
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text, "track": 0 }],
            "output": out("track-zero"),
        })
        .to_string(),
        "track",
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text, "track": 7 }],
            "output": out("track-seven"),
        })
        .to_string(),
        "track",
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text, "gain_db": 25 }],
            "output": out("gain-high"),
        })
        .to_string(),
        "gain_db",
    ));

    // Every ducking control outside its bound.
    for (field, value, needle) in [
        ("threshold_db", json!(-71), "threshold_db"),
        ("threshold_db", json!(0.5), "threshold_db"),
        ("ratio", json!(0.5), "ratio"),
        ("ratio", json!(21), "ratio"),
        ("amount_db", json!(41), "amount_db"),
        ("amount_db", json!(-1), "amount_db"),
        ("attack_ms", json!(0), "attack_ms"),
        ("attack_ms", json!(1001), "attack_ms"),
        ("release_ms", json!(0), "release_ms"),
        ("release_ms", json!(5001), "release_ms"),
        ("hold_ms", json!(-1), "hold_ms"),
        ("hold_ms", json!(5001), "hold_ms"),
    ] {
        let mut req = json!({
            "action": "duck",
            "sources": [{ "source": music_text }],
            "output": out(&format!("control-{field}-{value}")),
        });
        req[field] = value;
        cases.push((req.to_string(), needle));
    }

    // A missing output, a missing source file, and collisions.
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text }],
        })
        .to_string(),
        "Missing output",
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": root.join("absent.wav").display().to_string() }],
            "output": out("absent-source"),
        })
        .to_string(),
        "sources[0]",
    ));
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text }],
            "output": music_text,
        })
        .to_string(),
        "must be a new path",
    ));
    let same_dir = out("same-dir");
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text }],
            "output": same_dir,
            "tracks_dir": same_dir,
        })
        .to_string(),
        "tracks_dir: must differ",
    ));
    let same_monitor = out("same-monitor");
    cases.push((
        json!({
            "action": "route",
            "sources": [{ "source": music_text }],
            "output": same_monitor,
            "monitor": same_monitor,
        })
        .to_string(),
        "monitor: must differ",
    ));

    // An unknown action and a duck with no key.
    cases.push((
        json!({ "action": "mix", "output": out("bad-action") }).to_string(),
        r#"Unknown audio_ducking action "mix": expected duck, route or status"#,
    ));
    cases.push((
        json!({
            "action": "duck",
            "sources": [{ "source": music_text }],
            "output": out("no-key"),
        })
        .to_string(),
        "at least one source must carry the key role",
    ));

    // Malformed JSON never reaches the engine.
    cases.push((r#"{"action":"status""#.to_string(), "parsing"));

    let mut counter = 0;
    for (request_text, needle) in &cases {
        counter += 1;
        let error = ducking_fails(root, request_text);
        assert!(
            error.contains(needle),
            "case {counter} ({request_text}) must mention {needle:?}, got: {error}"
        );
    }
}

/// Mixed sample rates and channel counts (22.05 kHz mono voice key, 48 kHz
/// stereo music bed, and 44.1 kHz mono short pad) are conformed by resampling
/// and remixing to the highest rate and channel width, ducked, and written
/// cleanly to program, stems, and monitor WAVs.
#[test]
fn mixed_sample_rates_and_channel_counts_resample_and_remix_end_to_end() {
    let scratch = Scratch::new("mixed-rate-channel");
    let root = scratch.path();
    let music = music_48k_stereo_wav(root);
    let voice = voice_22k_mono_wav(root);
    let pad = short_wav(root);
    fs::create_dir_all(scratch.data()).expect("the data folder exists");

    let sources = json!([
        { "source": music.display().to_string(), "role": "ducked", "track": 1, "monitor": true },
        { "source": voice.display().to_string(), "role": "key", "track": 2, "monitor": true },
        { "source": pad.display().to_string(), "role": "ducked", "track": 3 },
    ]);

    let ducked_dir = root.join("mixed-duck-stems");
    let ducked_monitor = root.join("mixed-duck-monitor.wav");
    let ducked = ducking(
        root,
        &request(
            root,
            "mixed-ducked",
            "duck",
            sources.clone(),
            json!({
                "tracks_dir": ducked_dir.display().to_string(),
                "monitor": ducked_monitor.display().to_string(),
            }),
        ),
    );
    assert_eq!(ducked["action"], json!("duck"));
    assert_eq!(ducked["sample_rate"], json!(48_000));
    assert_eq!(ducked["channels"], json!(2));
    assert_eq!(ducked["frames"], json!(96_000));
    assert_eq!(ducked["duration_ms"], json!(2_000));
    assert_eq!(ducked["audio_preserved"], json!(true));
    assert!(
        ducked["compute"]["threads"].as_u64().unwrap_or(0) >= 1,
        "compute receipt reports worker count: {}",
        ducked["compute"]
    );

    let ducked_sources = ducked["sources"].as_array().expect("source audit");
    assert_eq!(ducked_sources.len(), 3);
    assert_eq!(ducked_sources[0]["original_sample_rate"], json!(48_000));
    assert_eq!(ducked_sources[0]["original_channels"], json!(2));
    assert_eq!(ducked_sources[0]["resampled"], json!(false));
    assert_eq!(ducked_sources[0]["remixed"], json!(false));

    assert_eq!(ducked_sources[1]["original_sample_rate"], json!(22_050));
    assert_eq!(ducked_sources[1]["original_channels"], json!(1));
    assert_eq!(ducked_sources[1]["resampled"], json!(true));
    assert_eq!(ducked_sources[1]["remixed"], json!(true));
    assert_eq!(ducked_sources[1]["frames"], json!(96_000));

    assert_eq!(ducked_sources[2]["original_sample_rate"], json!(44_100));
    assert_eq!(ducked_sources[2]["original_channels"], json!(1));
    assert_eq!(ducked_sources[2]["resampled"], json!(true));
    assert_eq!(ducked_sources[2]["remixed"], json!(true));
    assert_eq!(ducked_sources[2]["frames"], json!(48_000));

    assert!(
        ducked_sources[0]["ducked_frames"]
            .as_u64()
            .expect("music ducked frames")
            > 85_000,
        "resampled mono voice key must duck 48 kHz stereo music: {}",
        ducked_sources[0]
    );
    assert!(
        ducked_sources[0]["max_reduction_db"]
            .as_f64()
            .expect("music reduction")
            > 6.0,
        "expected >6 dB ducking reduction: {}",
        ducked_sources[0]
    );

    let routed = ducking(
        root,
        &request(root, "mixed-routed", "route", sources, json!({})),
    );
    assert_eq!(routed["sample_rate"], json!(48_000));
    assert_eq!(routed["channels"], json!(2));
    assert_eq!(routed["frames"], json!(96_000));
    assert_eq!(routed["audio_preserved"], json!(true));

    let ducked_music_lufs = ducked["tracks"][0]["loudness_lufs"]
        .as_f64()
        .expect("ducked LUFS");
    let routed_music_lufs = routed["tracks"][0]["loudness_lufs"]
        .as_f64()
        .expect("routed LUFS");
    assert!(
        routed_music_lufs - ducked_music_lufs > 6.0,
        "mixed-format ducking must lower music track LUFS: {ducked_music_lufs} vs {routed_music_lufs}"
    );
    let ducked_voice_lufs = ducked["tracks"][1]["loudness_lufs"]
        .as_f64()
        .expect("voice LUFS");
    let routed_voice_lufs = routed["tracks"][1]["loudness_lufs"]
        .as_f64()
        .expect("voice LUFS");
    assert!(
        (ducked_voice_lufs - routed_voice_lufs).abs() < 0.5,
        "resampled voice key track must stay untouched by ducking: {ducked_voice_lufs} vs {routed_voice_lufs}"
    );

    // Read back the real written WAV files from disk and verify header geometry & RMS.
    let (p_rate, p_ch, p_frames, ducked_rms) =
        read_wav_info_and_rms(&root.join("mixed-ducked.wav"));
    assert_eq!((p_rate, p_ch, p_frames), (48_000, 2, 96_000));
    let (r_rate, r_ch, r_frames, routed_rms) =
        read_wav_info_and_rms(&root.join("mixed-routed.wav"));
    assert_eq!((r_rate, r_ch, r_frames), (48_000, 2, 96_000));
    assert!(
        ducked_rms < routed_rms * 0.92,
        "mixed-format ducked program RMS must be quieter than routed RMS: {ducked_rms} vs {routed_rms}"
    );

    let (m_rate, m_ch, m_frames, _) = read_wav_info_and_rms(&ducked_monitor);
    assert_eq!((m_rate, m_ch, m_frames), (48_000, 2, 96_000));
    for track_num in 1..=3 {
        let stem = ducked_dir.join(format!("track_{track_num:02}.wav"));
        let (s_rate, s_ch, s_frames, _) = read_wav_info_and_rms(&stem);
        assert_eq!((s_rate, s_ch, s_frames), (48_000, 2, 96_000));
    }
}

/// The served MCP surface lists the same schema the CLI enforces, executes
/// the same engine, and refuses the same invalid arguments.
#[test]
fn served_rpc_executes_the_same_path() {
    let scratch = Scratch::new("rpc");
    let root = scratch.path();
    let data = scratch.data();
    let music = music_wav(root);
    let voice = voice_wav(root);
    fs::create_dir_all(&data).expect("the data folder exists");

    let server = Server::start(&data);

    // The tools/list entry carries the strict schema.
    let listed = server
        .tools_list()
        .get("tools")
        .and_then(Value::as_array)
        .expect("the tools array")
        .iter()
        .find(|tool| tool["name"] == json!("audio_ducking"))
        .expect("audio_ducking is listed")
        .clone();
    let schema = listed["inputSchema"].clone();
    assert_eq!(schema["type"], json!("object"));
    assert_eq!(schema["additionalProperties"], json!(false));
    let props = schema["properties"].as_object().expect("the properties");
    assert!(props.contains_key("input"));
    assert_eq!(props["action"]["enum"], json!(["duck", "route", "status"]));
    assert_eq!(props["output"]["type"], json!("string"));
    assert_eq!(props["tracks_dir"]["type"], json!("string"));
    assert_eq!(props["monitor"]["type"], json!("string"));
    assert_eq!(props["bitrate_kbps"]["minimum"], json!(16));
    assert_eq!(props["bitrate_kbps"]["maximum"], json!(2304));
    // The number bounds carry float literals; serde_json compares a number
    // only against the same representation, so the literals must match.
    assert_eq!(props["threshold_db"]["minimum"], json!(-70.0));
    assert_eq!(props["threshold_db"]["maximum"], json!(0.0));
    assert_eq!(props["ratio"]["minimum"], json!(1.0));
    assert_eq!(props["ratio"]["maximum"], json!(20.0));
    assert_eq!(props["amount_db"]["minimum"], json!(0.0));
    assert_eq!(props["amount_db"]["maximum"], json!(40.0));
    assert_eq!(props["attack_ms"]["exclusiveMinimum"], json!(0.0));
    assert_eq!(props["attack_ms"]["maximum"], json!(1000.0));
    assert_eq!(props["release_ms"]["exclusiveMinimum"], json!(0.0));
    assert_eq!(props["release_ms"]["maximum"], json!(5000.0));
    assert_eq!(props["hold_ms"]["minimum"], json!(0.0));
    assert_eq!(props["hold_ms"]["maximum"], json!(5000.0));
    assert_eq!(props["max_output_tracks"]["type"], json!("integer"));
    assert_eq!(props["max_output_tracks"]["minimum"], json!(1));
    assert!(
        props["max_output_tracks"].get("maximum").is_none(),
        "max_output_tracks must not impose a hardcoded ceiling"
    );
    let format_choices: Vec<Value> = disc_library::audio_codecs::FORMAT_CHOICES
        .iter()
        .map(|choice| json!(choice))
        .collect();
    assert_eq!(props["format"]["enum"], Value::Array(format_choices));
    let sources = props["sources"].as_object().expect("the sources schema");
    assert_eq!(sources["type"], json!("array"));
    assert_eq!(sources["minItems"], json!(1));
    let item = sources["items"]
        .as_object()
        .expect("the source item schema");
    assert_eq!(item["additionalProperties"], json!(false));
    assert_eq!(item["required"], json!(["source"]));
    let item_props = item["properties"]
        .as_object()
        .expect("the source properties");
    assert_eq!(item_props["role"]["enum"], json!(["key", "ducked"]));
    assert_eq!(item_props["track"]["minimum"], json!(1));
    assert!(
        item_props["track"].get("maximum").is_none(),
        "source track must not impose a hardcoded six-track ceiling"
    );
    assert_eq!(item_props["gain_db"]["minimum"], json!(-24.0));
    assert_eq!(item_props["gain_db"]["maximum"], json!(24.0));
    assert_eq!(item_props["monitor"]["type"], json!("boolean"));
    assert_eq!(item_props["mute"]["type"], json!("boolean"));
    assert_eq!(item_props["audio_track"]["minimum"], json!(0));

    // The CLI and the RPC execute the same engine on the same request.
    let duck_settings = json!({
        "threshold_db": -30.0,
        "ratio": 8.0,
        "amount_db": 18.0,
        "attack_ms": 10.0,
        "release_ms": 20.0,
        "hold_ms": 120.0,
    });
    let cli_sources = json!([
        source(&music),
        { "source": voice.display().to_string(), "role": "key" },
    ]);
    let cli_dir = root.join("cli-tracks");
    let cli_monitor = root.join("cli-monitor.wav");
    let cli_out = root.join("cli-ducked.wav");
    let cli_request = {
        let mut merged = json!({
            "action": "duck",
            "sources": cli_sources,
            "output": cli_out.display().to_string(),
            "tracks_dir": cli_dir.display().to_string(),
            "monitor": cli_monitor.display().to_string(),
        })
        .as_object()
        .expect("the request")
        .clone();
        for (key, value) in duck_settings.as_object().expect("the settings") {
            merged.insert(key.clone(), value.clone());
        }
        Value::Object(merged)
    };
    let cli_answer = cli_ok(&data, &["--audio-ducking", &cli_request.to_string()], &[]);

    let rpc_dir = root.join("rpc-tracks");
    let rpc_monitor = root.join("rpc-monitor.wav");
    let rpc_out = root.join("rpc-ducked.wav");
    let mut rpc_request = cli_request.as_object().expect("the request").clone();
    rpc_request.insert("output".into(), json!(rpc_out.display().to_string()));
    rpc_request.insert("tracks_dir".into(), json!(rpc_dir.display().to_string()));
    rpc_request.insert("monitor".into(), json!(rpc_monitor.display().to_string()));
    let rpc_answer = server.call("audio_ducking", Value::Object(rpc_request));
    assert_eq!(rpc_answer["isError"], json!(false), "the RPC call succeeds");
    let rpc_result = rpc_answer["structuredContent"].clone();

    assert_eq!(rpc_result["action"], json!("duck"));
    assert_eq!(rpc_result["ducking"]["applied"], json!(true));
    assert_eq!(rpc_result["frames"], cli_answer["frames"]);
    assert_eq!(rpc_result["duration_ms"], cli_answer["duration_ms"]);
    assert_eq!(rpc_result["channels"], cli_answer["channels"]);
    assert_eq!(rpc_result["sample_rate"], cli_answer["sample_rate"]);
    assert_eq!(rpc_result["audio_preserved"], cli_answer["audio_preserved"]);
    assert_eq!(rpc_result["ducking"], cli_answer["ducking"]);
    let cli_sources_report = cli_answer["sources"].as_array().expect("the CLI sources");
    let rpc_sources_report = rpc_result["sources"].as_array().expect("the RPC sources");
    assert_eq!(rpc_sources_report.len(), cli_sources_report.len());
    for (cli_source, rpc_source) in cli_sources_report.iter().zip(rpc_sources_report.iter()) {
        for field in [
            "index",
            "role",
            "track",
            "frames",
            "gain_db",
            "muted",
            "ducked_frames",
            "max_reduction_db",
        ] {
            assert_eq!(
                rpc_source[field], cli_source[field],
                "source field {field} matches between CLI and RPC"
            );
        }
    }
    let cli_tracks = cli_answer["tracks"].as_array().expect("the CLI tracks");
    let rpc_tracks = rpc_result["tracks"].as_array().expect("the RPC tracks");
    assert_eq!(rpc_tracks.len(), cli_tracks.len());
    for (cli_track, rpc_track) in cli_tracks.iter().zip(rpc_tracks.iter()) {
        for field in [
            "track",
            "sources",
            "frames",
            "ducked_frames",
            "max_reduction_db",
        ] {
            assert_eq!(
                rpc_track[field], cli_track[field],
                "track field {field} matches between CLI and RPC"
            );
        }
    }
    assert_eq!(rpc_result["monitor"]["written"], json!(true));
    assert!(rpc_out.is_file(), "the RPC run writes its own program");
    assert!(rpc_monitor.is_file(), "the RPC run writes its own monitor");

    // The direct JSON-RPC form serves the status action without the MCP
    // envelope, and the nested input envelope reaches the same operation.
    let direct = server.rpc("audio_ducking", json!({ "action": "status" }));
    assert_eq!(direct["operation"], json!("audio_ducking"));
    assert_eq!(direct["ducking"]["threshold_db"], json!(-24.0));
    let nested = server.call("audio_ducking", json!({ "input": { "action": "status" } }));
    assert_eq!(nested["isError"], json!(false));
    assert_eq!(nested["structuredContent"]["action"], json!("status"));
    let mixed = server.call(
        "audio_ducking",
        json!({ "input": { "action": "status" }, "action": "duck" }),
    );
    assert_eq!(mixed["isError"], json!(true));

    // The strict schema refuses the same arguments the CLI refuses.
    for refusal in [
        json!({ "action": "route", "sources": [{ "source": music.display().to_string(), "track": 7 }], "output": root.join("r1.wav").display().to_string() }),
        json!({ "action": "status", "nope": 1 }),
        json!({ "action": "route", "sources": [{ "source": music.display().to_string(), "nope": 1 }], "output": root.join("r2.wav").display().to_string() }),
        json!({ "action": "duck", "sources": [{ "source": music.display().to_string() }], "output": root.join("r3.wav").display().to_string(), "ratio": 0.5 }),
        json!({ "action": "duck", "sources": [{ "source": music.display().to_string() }], "output": root.join("r4.wav").display().to_string(), "threshold_db": 5 }),
        json!({ "action": "duck", "sources": [{ "source": music.display().to_string() }], "output": root.join("r5.wav").display().to_string(), "hold_ms": -1 }),
        json!({ "action": "mix" }),
        json!({ "action": "route", "sources": [], "output": root.join("r6.wav").display().to_string() }),
    ] {
        let refused = server.call("audio_ducking", refusal.clone());
        assert_eq!(
            refused["isError"],
            json!(true),
            "the strict MCP validation refuses {refusal}"
        );
        let text = refused["content"][0]["text"]
            .as_str()
            .expect("the error text");
        assert!(!text.is_empty(), "the refusal carries an explanation");
    }
}

/// Saved `audio_ducking.*` settings seed the operation's defaults, the live
/// toggle is settable, and every invalid value is refused without poisoning
/// studio.json.
#[test]
fn saved_settings_seed_the_operation_and_refuse_invalid_values() {
    let scratch = Scratch::new("saved-settings");
    let root = scratch.path();
    let music = music_wav(root);
    fs::create_dir_all(scratch.data()).expect("the data folder exists");
    let data = scratch.data();

    // The saved defaults seed the operation.
    let saved = settings_set(&data, "audio_ducking.threshold_db=-30");
    assert_eq!(saved["key"], json!("audio_ducking.threshold_db"));
    assert_eq!(saved["value"], json!(-30.0));
    let saved = settings_set(&data, "audio_ducking.hold_ms=0");
    assert_eq!(saved["key"], json!("audio_ducking.hold_ms"));
    assert_eq!(saved["value"], json!(0.0));
    let saved = settings_set(&data, "audio_ducking.max_output_tracks=12");
    assert_eq!(saved["key"], json!("audio_ducking.max_output_tracks"));
    assert_eq!(saved["value"], json!(12));
    // The live-capture toggle is settable through the registry even though
    // the offline operation never reads it.
    let saved = settings_set(&data, "audio_ducking.enabled=true");
    assert_eq!(saved["key"], json!("audio_ducking.enabled"));
    assert_eq!(saved["value"], json!(true));

    let row = settings_get(&data, "audio_ducking.threshold_db");
    assert_eq!(row["key"], json!("audio_ducking.threshold_db"));
    assert_eq!(row["value"], json!(-30.0));
    let track_row = settings_get(&data, "audio_ducking.max_output_tracks");
    assert_eq!(track_row["key"], json!("audio_ducking.max_output_tracks"));
    assert_eq!(track_row["value"], json!(12));

    // The status action reports the seeded controls; the untouched controls
    // keep their built-in values.
    let answer = ducking(&data, r#"{"action":"status"}"#);
    assert_eq!(answer["max_output_tracks"], json!(12));
    assert_eq!(answer["ducking"]["threshold_db"], json!(-30.0));
    assert_eq!(answer["ducking"]["hold_ms"], json!(0.0));
    assert_eq!(answer["ducking"]["ratio"], json!(4.0));
    assert_eq!(answer["ducking"]["amount_db"], json!(18.0));

    // A request outranks the saved setting.
    let explicit = ducking(&data, r#"{"action":"status","threshold_db":-18.0}"#);
    assert_eq!(explicit["ducking"]["threshold_db"], json!(-18.0));

    // An environment override seeds the operation the same way.
    let env_answer = cli_ok(
        &data,
        &["--audio-ducking", r#"{"action":"status"}"#],
        &[("DISC_LIBRARY_AUDIO_DUCKING_AMOUNT_DB", "20")],
    );
    assert_eq!(env_answer["ducking"]["amount_db"], json!(20.0));
    let bad_env = cli_fails(
        &data,
        &["--audio-ducking", r#"{"action":"status"}"#],
        &[("DISC_LIBRARY_AUDIO_DUCKING_ATTACK_MS", "0")],
    );
    assert!(
        bad_env.contains("DISC_LIBRARY_AUDIO_DUCKING_ATTACK_MS"),
        "the invalid environment value names its variable: {bad_env}"
    );

    // Every invalid value is refused, and studio.json is untouched.
    let studio_before = fs::read(data.join("studio.json")).expect("studio.json exists");
    for (pair, needle) in [
        ("audio_ducking.threshold_db=5", "threshold_db"),
        ("audio_ducking.ratio=0", "ratio"),
        ("audio_ducking.attack_ms=0", "attack_ms"),
        ("audio_ducking.release_ms=5001", "release_ms"),
        ("audio_ducking.hold_ms=-1", "hold_ms"),
        ("audio_ducking.max_output_tracks=0", "max_output_tracks"),
        ("audio_ducking.enabled=maybe", "true or false"),
        ("audio_ducking.nope=1", "nope"),
    ] {
        let error = cli_fails(&data, &["--settings-set", pair], &[]);
        assert!(
            error.contains(needle),
            "the refused setting {pair} mentions {needle:?}: {error}"
        );
    }
    let studio_after = fs::read(data.join("studio.json")).expect("studio.json still exists");
    assert_eq!(
        studio_before, studio_after,
        "a refused value leaves studio.json untouched"
    );

    // The seeded settings still drive a real run: the music is ducked at the
    // saved threshold.
    let voice = voice_wav(root);
    let ducked = ducking(
        &data,
        &request(
            root,
            "seeded-duck",
            "duck",
            json!([source(&music), { "source": voice.display().to_string(), "role": "key" }]),
            json!({ "ratio": 8.0, "amount_db": 18.0 }),
        ),
    );
    assert_eq!(ducked["ducking"]["threshold_db"], json!(-30.0));
    assert_eq!(ducked["ducking"]["hold_ms"], json!(0.0));
    assert!(
        ducked["sources"][0]["ducked_frames"]
            .as_u64()
            .expect("ducked frames")
            > 80_000,
        "the seeded threshold still ducks the music"
    );
}

/// Routing to tracks greater than 6 works end-to-end on real WAV fixtures when
/// configured via CLI request, saved settings, and served RPC, with real stem
/// files written and verified on disk and no hardcoded ceiling.
#[test]
fn route_and_duck_supports_tracks_above_six_via_cli_settings_and_rpc() {
    let scratch = Scratch::new("tracks-above-six");
    let root = scratch.path();
    let data = scratch.data();
    let music = music_wav(root);
    let voice = voice_wav(root);
    let quiet = quiet_wav(root);
    let short = short_wav(root);
    fs::create_dir_all(&data).expect("the data folder exists");

    // 1. CLI request with max_output_tracks=12 routes sources to tracks 1, 7, 8, and 12.
    let cli_stems = root.join("cli-12-stems");
    let cli_monitor = root.join("cli-12-monitor.wav");
    let cli_sources = json!([
        { "source": voice.display().to_string(), "role": "key", "track": 1, "monitor": true },
        { "source": music.display().to_string(), "role": "ducked", "track": 7, "monitor": true },
        { "source": short.display().to_string(), "role": "ducked", "track": 8 },
        { "source": quiet.display().to_string(), "role": "ducked", "track": 12 },
    ]);
    let answer = ducking(
        &data,
        &request(
            root,
            "duck-12-tracks",
            "duck",
            cli_sources,
            json!({
                "max_output_tracks": 12,
                "tracks_dir": cli_stems.display().to_string(),
                "monitor": cli_monitor.display().to_string(),
            }),
        ),
    );
    assert_eq!(answer["action"], json!("duck"));
    assert_eq!(answer["max_output_tracks"], json!(12));
    assert_eq!(answer["audio_preserved"], json!(true));
    let track_nums: Vec<u64> = answer["tracks"]
        .as_array()
        .expect("tracks array")
        .iter()
        .map(|entry| entry["track"].as_u64().expect("track number"))
        .collect();
    assert_eq!(track_nums, vec![1, 7, 8, 12]);
    let stems = answer["stems"].as_array().expect("stems array");
    assert_eq!(stems.len(), 4);
    for expected_track in [1u64, 7, 8, 12] {
        let stem_path = cli_stems.join(format!("track_{expected_track:02}.wav"));
        assert!(
            stem_path.is_file(),
            "stem for track {expected_track} must be written at {}",
            stem_path.display()
        );
        let (rate, ch, frames, rms) = read_wav_info_and_rms(&stem_path);
        assert_eq!((rate, ch, frames), (RATE, 1, 88_200));
        assert!(
            rms > 0.0,
            "stem for track {expected_track} must carry non-zero audio, got rms={rms}"
        );
    }
    assert!(root.join("duck-12-tracks.wav").is_file());
    assert!(cli_monitor.is_file());
    assert!(
        answer["sources"][1]["ducked_frames"].as_u64().unwrap_or(0) > 80_000,
        "track 7 music must be ducked by track 1 voice"
    );
    assert!(
        answer["sources"][1]["max_reduction_db"]
            .as_f64()
            .unwrap_or(0.0)
            > 6.0,
        "track 7 reduction must exceed 6 dB"
    );

    // Exceeding the runtime-configured limit (13 > 12) is still refused cleanly.
    let overflow_err = ducking_fails(
        &data,
        &request(
            root,
            "duck-12-overflow",
            "route",
            json!([{ "source": music.display().to_string(), "track": 13 }]),
            json!({ "max_output_tracks": 12 }),
        ),
    );
    assert!(
        overflow_err.contains("1..=12"),
        "overflow error should name configured track limit: {overflow_err}"
    );

    // 2. Saved setting audio_ducking.max_output_tracks=20 enables tracks 15 and 20
    // without passing max_output_tracks in the request.
    let saved = settings_set(&data, "audio_ducking.max_output_tracks=20");
    assert_eq!(saved["value"], json!(20));
    let settings_stems = root.join("settings-20-stems");
    let seeded = ducking(
        &data,
        &request(
            root,
            "route-20-tracks",
            "route",
            json!([
                { "source": voice.display().to_string(), "role": "key", "track": 15 },
                { "source": music.display().to_string(), "role": "ducked", "track": 20 },
            ]),
            json!({ "tracks_dir": settings_stems.display().to_string() }),
        ),
    );
    assert_eq!(seeded["max_output_tracks"], json!(20));
    assert_eq!(seeded["audio_preserved"], json!(true));
    for expected_track in [15u64, 20] {
        let stem_path = settings_stems.join(format!("track_{expected_track:02}.wav"));
        assert!(
            stem_path.is_file(),
            "saved-setting stem track_{expected_track:02}.wav must exist"
        );
        let (rate, ch, frames, rms) = read_wav_info_and_rms(&stem_path);
        assert_eq!((rate, ch, frames), (RATE, 1, 88_200));
        assert!(rms > 0.0);
    }

    // 3. Served RPC supports higher runtime-configured track counts (32) with no
    // hardcoded ceiling and writes track_32.wav on disk.
    let server = Server::start(&data);
    let rpc_stems = root.join("rpc-32-stems");
    let rpc_out = root.join("rpc-32-out.wav");
    let rpc_answer = server.call(
        "audio_ducking",
        json!({
            "action": "duck",
            "max_output_tracks": 32,
            "sources": [
                { "source": voice.display().to_string(), "role": "key", "track": 1 },
                { "source": music.display().to_string(), "role": "ducked", "track": 32 },
            ],
            "output": rpc_out.display().to_string(),
            "tracks_dir": rpc_stems.display().to_string(),
        }),
    );
    assert_eq!(
        rpc_answer["isError"],
        json!(false),
        "RPC with 32 tracks succeeds: {rpc_answer}"
    );
    let content = &rpc_answer["structuredContent"];
    assert_eq!(content["max_output_tracks"], json!(32));
    assert_eq!(content["audio_preserved"], json!(true));
    let track_32 = rpc_stems.join("track_32.wav");
    assert!(
        track_32.is_file(),
        "RPC stem track_32.wav must exist on disk"
    );
    let (rate, ch, frames, rms) = read_wav_info_and_rms(&track_32);
    assert_eq!((rate, ch, frames), (RATE, 1, 88_200));
    assert!(rms > 0.0);
    assert!(rpc_out.is_file());
}
