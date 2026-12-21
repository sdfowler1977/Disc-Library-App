//! End-to-end proofs of the sound editor and the caption surface.
//!
//! The program is run as it ships: the command line writes real files and
//! the served surface answers real requests over the network. Every file the
//! program writes is read back here and checked against what was asked for.
//! Nothing in this file stands in for the program - the binary that ships is
//! the binary that runs, and the sound and the captions it is given are real
//! files on disk.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

/// The program as it ships.
const BINARY: &str = env!("CARGO_BIN_EXE_disc-library");

// ---------------------------------------------------------------------------
// Running the program
// ---------------------------------------------------------------------------

/// What a run of the program left behind.
struct Run {
    status: i32,
    stdout: String,
    stderr: String,
}

impl Run {
    /// The report the program printed, read as the JSON it is.
    fn report(&self) -> Value {
        serde_json::from_str(self.stdout.trim()).unwrap_or_else(|error| {
            panic!(
                "the report is JSON ({error})\nstdout: {}\nstderr: {}",
                self.stdout, self.stderr
            )
        })
    }
}

/// Run the program with the given arguments.
fn run(args: &[&str]) -> Run {
    run_with(&[], args)
}

/// Run the program with the given environment and arguments.
fn run_with(envs: &[(&str, &str)], args: &[&str]) -> Run {
    let mut command = Command::new(BINARY);
    command.args(args);
    for (key, value) in envs {
        command.env(key, value);
    }
    let output = command.output().expect("the program runs");
    Run {
        status: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// A directory of this run's own, so two runs never share a file.
///
/// The files live under the package's own scratch tree, so a run leaves
/// nothing outside the work tree.
fn scratch(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is set")
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("e2e")
        .join(format!(
            "disc-library-e2e-{tag}-{}-{stamp}",
            std::process::id()
        ));
    fs::create_dir_all(&path).expect("the scratch directory is made");
    path
}

// ---------------------------------------------------------------------------
// The sound the program is given
// ---------------------------------------------------------------------------

/// Write a wave file with real sound in it.
fn write_wave(path: &Path, rate: u32, channels: u16, samples: &[i16]) {
    let body = samples.len() * 2;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + body) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&(channels * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(body as u32).to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).expect("the wave file is written");
}

/// A tone of a quarter of a second, at half scale.
fn tone(rate: u32, milliseconds: u32) -> Vec<i16> {
    let frames = (rate * milliseconds / 1_000) as usize;
    (0..frames)
        .map(|frame| {
            let phase = (frame as f64 / rate as f64) * 440.0 * std::f64::consts::TAU;
            (phase.sin() * 0.5 * 32767.0) as i16
        })
        .collect()
}

/// Read a wave file back: the rate it carries, its channels and its samples.
fn read_wave(path: &Path) -> (u32, u16, Vec<i16>) {
    let bytes = fs::read(path).expect("the wave file is read");
    assert_eq!(&bytes[0..4], b"RIFF", "the file is a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "the file holds a wave form");
    let mut rate = 0u32;
    let mut channels = 0u16;
    let mut samples = Vec::new();
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let id = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
        let size =
            u32::from_le_bytes(bytes[at + 4..at + 8].try_into().expect("four bytes")) as usize;
        let body = at + 8;
        match &id {
            b"fmt " => {
                channels = u16::from_le_bytes(bytes[body..body + 2].try_into().expect("two bytes"));
                rate =
                    u32::from_le_bytes(bytes[body + 4..body + 8].try_into().expect("four bytes"));
            }
            b"data" => {
                samples = bytes[body..body + size]
                    .chunks_exact(2)
                    .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                    .collect();
            }
            _ => {}
        }
        at = body + size + (size % 2);
    }
    (rate, channels, samples)
}

// ---------------------------------------------------------------------------
// The captions the program is given
// ---------------------------------------------------------------------------

/// Write a caption file with real cues in it.
fn write_srt(path: &Path, cues: &[(&str, &str)]) {
    let mut text = String::new();
    for (index, (timing, line)) in cues.iter().enumerate() {
        text.push_str(&format!("{}\n{}\n{}\n\n", index + 1, timing, line));
    }
    fs::write(path, text).expect("the caption file is written");
}

/// The timing of every cue of a caption file.
fn timings(text: &str) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some((from, to)) = line.split_once(" --> ") {
            out.push((milliseconds(from), milliseconds(to)));
        }
    }
    out
}

/// The milliseconds of a caption timestamp.
fn milliseconds(stamp: &str) -> u64 {
    let stamp = stamp.trim();
    let (clock, fraction) = stamp
        .split_once(',')
        .or_else(|| stamp.split_once('.'))
        .unwrap();
    let mut parts = clock
        .split(':')
        .map(|part| part.parse::<u64>().expect("a number"));
    let hours = parts.next().expect("an hour");
    let minutes = parts.next().expect("a minute");
    let seconds = parts.next().expect("a second");
    let fraction = fraction.trim_end_matches('|').trim();
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<u64>().expect("a fraction")
    };
    (hours * 3_600 + minutes * 60 + seconds) * 1_000 + fraction
}

// ---------------------------------------------------------------------------
// The settings the program reads
// ---------------------------------------------------------------------------

/// Write the settings file the program reads, with the rows the settings
/// hold named after the sixteen rows the file always carries.
fn write_settings(data: &Path, rows: &[&str]) {
    fs::create_dir_all(data).expect("the data directory is made");
    let mut text = String::new();
    for row in [
        "", "1080", "false", "false", "true", "false", "", "", "false", "true", "false", "false",
        "cpu", "false", "", "",
    ] {
        text.push_str(row);
        text.push('\n');
    }
    for row in rows {
        text.push_str(row);
        text.push('\n');
    }
    fs::write(data.join("settings"), text).expect("the settings file is written");
}

/// Write the document the window's choices are kept in.
fn write_registry(data: &Path, choices: &[(&str, &str)]) {
    let mut overrides = serde_json::Map::new();
    for (key, value) in choices {
        overrides.insert((*key).to_owned(), Value::String((*value).to_owned()));
    }
    let document = json!({ "overrides": Value::Object(overrides) });
    fs::write(data.join("settings-registry.json"), document.to_string())
        .expect("the registry document is written");
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

/// A port of this run's own.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is free");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}

/// Ask the surface once with this run's key. The program this run started
/// accepts it; a foreign program that holds the port denies it.
fn answers_with_key(port: u16, key: &str) -> bool {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {},
    })
    .to_string();
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let head = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {key}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {length}\r\n\
         Connection: close\r\n\r\n",
        length = body.len(),
    );
    if stream.write_all(head.as_bytes()).is_err()
        || stream.write_all(body.as_bytes()).is_err()
        || stream.flush().is_err()
    {
        return false;
    }
    let mut raw = Vec::new();
    if stream.read_to_end(&mut raw).is_err() {
        return false;
    }
    !String::from_utf8_lossy(&raw).contains("Access denied")
}

/// The served program, stopped when the test ends.
struct Server {
    child: Child,
    port: u16,
    key: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    /// Start the served program and wait for it to answer.
    ///
    /// A full test load can leave another server holding the port this run
    /// picked, so the surface is trusted only once it answers with this run's
    /// own key; a foreign answer sends the run back for a fresh port.
    fn start(data: &Path) -> Server {
        for _ in 0..4 {
            let port = free_port();
            let mut child = Command::new(BINARY)
                .arg("--serve")
                .arg(port.to_string())
                .env("DISC_LIBRARY_DATA", data)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("the served program starts");
            let key_path = data.join("harness-v2.key");
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut ready = false;
            while Instant::now() < deadline {
                if key_path.exists() && TcpStream::connect(("127.0.0.1", port)).is_ok() {
                    ready = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            assert!(ready, "the served program answers on its port");
            let key = fs::read_to_string(&key_path)
                .expect("the key of the served surface is written")
                .trim()
                .to_owned();
            if answers_with_key(port, &key) {
                return Server { child, port, key };
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        panic!("the served program answers on its port with its own key");
    }

    /// Ask the served program something, the way a client does.
    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("the read times out");
        let head = format!(
            "POST /mcp HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Authorization: Bearer {key}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {length}\r\n\
             Connection: close\r\n\r\n",
            port = self.port,
            key = self.key,
            length = body.len(),
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request is written");
        stream
            .write_all(body.as_bytes())
            .expect("the body is written");
        stream.flush().expect("the request is flushed");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the answer is read");
        let text = String::from_utf8_lossy(&raw).to_string();
        let (head, body) = text
            .split_once("\r\n\r\n")
            .expect("the answer has a head and a body");
        assert!(
            head.starts_with("HTTP/1.1 200 OK"),
            "the request is answered: {head}"
        );
        serde_json::from_str(body).expect("the answer is JSON")
    }

    /// Carry out a tool call and return what the tool reported.
    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let answer = self.call(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        let result = &answer["result"];
        assert_eq!(
            result["isError"], false,
            "the tool carries the work out: {result}"
        );
        result["structuredContent"].clone()
    }
}

// ---------------------------------------------------------------------------
// The sound editor
// ---------------------------------------------------------------------------

#[test]
fn the_audio_editor_writes_a_wave_file_that_is_read_back() {
    let dir = scratch("audio-edit");
    let input = dir.join("tone.wav");
    let output = dir.join("edited.wav");
    write_wave(&input, 48_000, 1, &tone(48_000, 1_000));

    let result = run(&[
        "--audio-edit",
        input.to_str().expect("a path"),
        "--out",
        output.to_str().expect("a path"),
        "--trim-start",
        "100",
        "--trim-end",
        "900",
        "--fade-in",
        "50",
        "--fade-out",
        "50",
        "--fade-curve",
        "linear",
    ]);
    assert_eq!(
        result.status, 0,
        "the edit is carried out: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["input_frames"], 48_000);
    assert_eq!(report["frames"], 38_400);
    assert_eq!(report["duration_ms"], 800);
    assert_eq!(report["source_frames"], 48_000);
    assert_eq!(report["fade_curve"]["name"], "linear");
    assert_eq!(report["output"]["path"], output.to_str().expect("a path"));

    assert!(output.is_file(), "the edited sound is written");
    let (rate, channels, samples) = read_wave(&output);
    assert_eq!(rate, 48_000, "the sound keeps its rate");
    assert_eq!(channels, 1, "the sound keeps its channels");
    assert_eq!(
        samples.len(),
        38_400,
        "the sound is as long as the edit asked for"
    );
    assert_eq!(samples[0], 0, "the fade in starts from silence");
    assert_eq!(
        samples[samples.len() - 1],
        0,
        "the fade out ends in silence"
    );
}

#[test]
fn the_audio_editor_measures_the_sound_and_writes_the_peak_envelope() {
    let dir = scratch("audio-measure");
    let input = dir.join("tone.wav");
    let peaks = dir.join("peaks.json");
    write_wave(&input, 48_000, 2, &tone(48_000, 500));

    let result = run(&[
        "--audio-edit",
        input.to_str().expect("a path"),
        "--measure",
        "--peaks",
        peaks.to_str().expect("a path"),
        "--peak-buckets",
        "16",
    ]);
    assert_eq!(result.status, 0, "the sound is measured: {}", result.stderr);
    let report = result.report();
    assert_eq!(report["sample_rate"], 48_000);
    assert_eq!(report["channels"], 2);
    assert_eq!(report["measure"]["sample_peak_dbfs"].is_number(), true);
    assert_eq!(report["peaks"]["path"], peaks.to_str().expect("a path"));
    assert_eq!(report["peaks"]["buckets"], 16);

    assert!(peaks.is_file(), "the envelope is written");
    let envelope = fs::read_to_string(&peaks).expect("the envelope is read");
    let envelope: Value = serde_json::from_str(&envelope).expect("the envelope is JSON");
    let buckets = envelope["peaks"]
        .as_array()
        .expect("the envelope holds buckets");
    assert_eq!(
        buckets.len(),
        16,
        "the envelope holds the buckets that were asked for"
    );
    let loudest = buckets
        .iter()
        .map(|bucket| bucket["peak_dbfs"].as_f64().unwrap_or(f64::MIN))
        .fold(f64::MIN, f64::max);
    assert!(loudest > -7.0, "the tone is near half scale: {loudest}");
}

#[test]
fn the_audio_editor_normalises_the_sound_to_the_level_that_was_asked_for() {
    let dir = scratch("audio-normalise");
    let input = dir.join("tone.wav");
    let output = dir.join("loud.wav");
    write_wave(&input, 48_000, 1, &tone(48_000, 500));

    let result = run(&[
        "--audio-edit",
        input.to_str().expect("a path"),
        "--out",
        output.to_str().expect("a path"),
        "--normalize-peak",
        "-3",
    ]);
    assert_eq!(
        result.status, 0,
        "the sound is brought up: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["output"]["path"], output.to_str().expect("a path"));

    let (_, _, samples) = read_wave(&output);
    let peak = samples
        .iter()
        .map(|sample| (*sample as f64).abs())
        .fold(0.0f64, f64::max);
    let expected = 10f64.powf(-3.0 / 20.0) * 32768.0;
    assert!(
        (peak - expected).abs() <= 4.0,
        "the loudest sample sits at -3 dBFS: {peak} against {expected}"
    );
}

#[test]
fn the_settings_the_editor_follows_come_from_the_layer_that_named_them() {
    let dir = scratch("audio-settings");
    let data = dir.join("data");
    let input = dir.join("tone.wav");
    write_wave(&input, 48_000, 1, &tone(48_000, 500));

    // The settings file names the curve.
    write_settings(&data, &["audio.fade_curve=s-curve"]);
    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-in",
            "50",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the edit is carried out: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["settings"]["fade_curve"]["value"], "s-curve");
    assert_eq!(report["settings"]["fade_curve"]["layer"], "settings file");
    assert_eq!(report["fade_curve"]["name"], "s-curve");

    // The environment names it over the settings file.
    let result = run_with(
        &[
            ("DISC_LIBRARY_DATA", data.to_str().expect("a path")),
            ("DISC_AUDIO_FADE_CURVE", "equal-power"),
        ],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-in",
            "50",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the edit is carried out: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["settings"]["fade_curve"]["value"], "equal-power");
    assert_eq!(report["settings"]["fade_curve"]["layer"], "environment");

    // The window names it when nothing else does.
    write_settings(&data, &[]);
    write_registry(&data, &[("audio.fade_curve", "exponential")]);
    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-in",
            "50",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the edit is carried out: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["settings"]["fade_curve"]["value"], "exponential");
    assert_eq!(report["settings"]["fade_curve"]["layer"], "window");

    // The command line names it over every other layer.
    let result = run_with(
        &[
            ("DISC_LIBRARY_DATA", data.to_str().expect("a path")),
            ("DISC_AUDIO_FADE_CURVE", "equal-power"),
        ],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-in",
            "50",
            "--fade-curve",
            "linear",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the edit is carried out: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["fade_curve"]["name"], "linear");
    assert!(
        report["settings"].is_null(),
        "the command line named the curve, so no layer was read"
    );
}

#[test]
fn the_lengths_of_a_fade_come_from_the_settings_when_the_command_line_names_none() {
    let dir = scratch("audio-fade-lengths");
    let data = dir.join("data");
    let input = dir.join("tone.wav");
    let output = dir.join("faded.wav");
    write_settings(&data, &["audio.fade_in_ms=120", "audio.fade_out_ms=180"]);
    write_wave(&input, 48_000, 1, &tone(48_000, 500));

    // The command line names the curve and no length, so both lengths come
    // from the settings file.
    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--out",
            output.to_str().expect("a path"),
            "--fade-curve",
            "linear",
        ],
    );
    assert_eq!(result.status, 0, "the sound is faded: {}", result.stderr);
    let report = result.report();
    assert_eq!(report["settings"]["fade_in_ms"]["value"], 120.0);
    assert_eq!(report["settings"]["fade_in_ms"]["layer"], "settings file");
    assert_eq!(report["settings"]["fade_out_ms"]["value"], 180.0);
    assert_eq!(report["settings"]["fade_out_ms"]["layer"], "settings file");
    assert_eq!(report["fade_curve"]["name"], "linear");

    // The sound that was written really does fade at both ends.
    assert!(output.is_file(), "the faded sound is written");
    let (rate, channels, samples) = read_wave(&output);
    assert_eq!(rate, 48_000, "the sound keeps its rate");
    assert_eq!(channels, 1, "the sound keeps its channels");
    assert_eq!(samples.len(), 24_000, "the sound is as long as it was");
    assert_eq!(samples[0], 0, "the fade in starts from silence");
    assert_eq!(
        samples[samples.len() - 1],
        0,
        "the fade out ends in silence"
    );

    // The environment names the lengths over the settings file.
    let result = run_with(
        &[
            ("DISC_LIBRARY_DATA", data.to_str().expect("a path")),
            ("DISC_AUDIO_FADE_IN_MS", "40"),
        ],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-curve",
            "linear",
        ],
    );
    assert_eq!(result.status, 0, "the sound is faded: {}", result.stderr);
    let report = result.report();
    assert_eq!(report["settings"]["fade_in_ms"]["value"], 40.0);
    assert_eq!(report["settings"]["fade_in_ms"]["layer"], "environment");
    assert_eq!(report["settings"]["fade_out_ms"]["value"], 180.0);

    // The command line names a length of its own, so the setting is not read.
    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--fade-curve",
            "linear",
            "--fade-in",
            "50",
        ],
    );
    assert_eq!(result.status, 0, "the sound is faded: {}", result.stderr);
    let report = result.report();
    assert!(
        report["settings"]["fade_in_ms"].is_null(),
        "the command line named the length, so no layer was read: {report}"
    );
}

#[test]
fn a_flag_that_carries_no_value_of_its_own_takes_the_setting() {
    let dir = scratch("audio-flag");
    let data = dir.join("data");
    let input = dir.join("tone.wav");
    let output = dir.join("loud.wav");
    write_settings(&data, &["audio.loudness_target_lufs=-16"]);
    write_wave(&input, 48_000, 1, &tone(48_000, 500));

    // The flag carries no value, so the loudness comes from the settings and
    // the flag that follows it is still read as a flag.
    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--audio-edit",
            input.to_str().expect("a path"),
            "--out",
            output.to_str().expect("a path"),
            "--normalize-loudness",
            "--measure",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the sound is brought up: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["settings"]["loudness_target_lufs"]["value"], -16.0);
    assert_eq!(
        report["settings"]["loudness_target_lufs"]["layer"],
        "settings file"
    );
    assert!(output.is_file(), "the sound is written");
}

// ---------------------------------------------------------------------------
// The caption surface
// ---------------------------------------------------------------------------

#[test]
fn the_caption_surface_writes_a_caption_file_that_is_read_back() {
    let dir = scratch("captions");
    let input = dir.join("cues.srt");
    let output = dir.join("cues.vtt");
    write_srt(
        &input,
        &[
            ("00:00:01,000 --> 00:00:03,000", "The first line."),
            ("00:00:04,500 --> 00:00:06,000", "The second line."),
        ],
    );

    let result = run(&[
        "--captions",
        input.to_str().expect("a path"),
        "--out",
        output.to_str().expect("a path"),
        "--format",
        "vtt",
    ]);
    assert_eq!(
        result.status, 0,
        "the cues are converted: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["source_format"], "srt");
    assert_eq!(report["source_cues"], 2);
    assert_eq!(report["target_format"], "vtt");
    assert_eq!(report["cues"], 2);
    assert_eq!(report["output"]["path"], output.to_str().expect("a path"));

    assert!(output.is_file(), "the converted captions are written");
    let text = fs::read_to_string(&output).expect("the captions are read");
    assert!(
        text.starts_with("WEBVTT"),
        "the file is a web video text track"
    );
    assert!(text.contains("The first line."), "the text is carried over");
    let cues = timings(&text);
    assert_eq!(cues.len(), 2, "both cues are in the file");
    assert_eq!(cues[0], (1_000, 3_000));
    assert_eq!(cues[1], (4_500, 6_000));
}

#[test]
fn the_caption_surface_conforms_the_timings_to_the_rate_that_was_asked_for() {
    let dir = scratch("captions-conform");
    let input = dir.join("cues.srt");
    let output = dir.join("conformed.srt");
    write_srt(
        &input,
        &[
            ("00:00:01,000 --> 00:00:03,017", "The first line."),
            ("00:00:04,470 --> 00:00:06,000", "The second line."),
        ],
    );

    let result = run(&[
        "--captions",
        input.to_str().expect("a path"),
        "--out",
        output.to_str().expect("a path"),
        "--conform",
        "25",
    ]);
    assert_eq!(
        result.status, 0,
        "the cues are conformed: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["to_rate"], "25");
    assert_eq!(report["to_frames_per_second"], 25.0);
    assert_eq!(report["snapped_to_frame_grid"], true);

    let text = fs::read_to_string(&output).expect("the captions are read");
    let cues = timings(&text);
    assert_eq!(cues.len(), 2, "both cues are in the file");
    for &(from, to) in &cues {
        assert_eq!(from % 40, 0, "the cue starts on a frame of 25 fps: {from}");
        assert_eq!(to % 40, 0, "the cue ends on a frame of 25 fps: {to}");
    }
    assert_eq!(cues[0], (1_000, 3_000));
    assert_eq!(cues[1], (4_480, 6_000));
}

#[test]
fn the_caption_surface_takes_the_rate_and_the_format_from_the_settings() {
    let dir = scratch("captions-settings");
    let data = dir.join("data");
    let input = dir.join("cues.srt");
    let output = dir.join("cues.vtt");
    write_settings(
        &data,
        &["captions.format=vtt", "captions.frame_rate=30000/1001"],
    );
    write_srt(
        &input,
        &[("00:00:01,000 --> 00:00:03,000", "The first line.")],
    );

    let result = run_with(
        &[("DISC_LIBRARY_DATA", data.to_str().expect("a path"))],
        &[
            "--captions",
            input.to_str().expect("a path"),
            "--out",
            output.to_str().expect("a path"),
            "--conform",
        ],
    );
    assert_eq!(
        result.status, 0,
        "the cues are converted: {}",
        result.stderr
    );
    let report = result.report();
    assert_eq!(report["target_format"], "vtt");
    assert_eq!(report["settings"]["format"]["value"], "vtt");
    assert_eq!(report["settings"]["format"]["layer"], "settings file");
    assert_eq!(report["settings"]["frame_rate"]["value"], "29.97");
    assert_eq!(report["settings"]["frame_rate"]["layer"], "settings file");
    assert_eq!(report["to_rate"], "29.97");
    assert_eq!(report["to_rate_fraction"], "30000/1001");

    let text = fs::read_to_string(&output).expect("the captions are read");
    assert!(
        text.starts_with("WEBVTT"),
        "the file is a web video text track"
    );
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

#[test]
fn the_served_surface_lists_and_carries_out_the_sound_and_caption_work() {
    let dir = scratch("serve");
    let data = dir.join("data");
    let input = dir.join("tone.wav");
    let sound_out = dir.join("served.wav");
    let captions_in = dir.join("cues.srt");
    let captions_out = dir.join("served.vtt");
    write_settings(&data, &[]);
    write_wave(&input, 48_000, 1, &tone(48_000, 500));
    write_srt(
        &captions_in,
        &[("00:00:01,000 --> 00:00:03,000", "The first line.")],
    );

    let server = Server::start(&data);

    // The catalog carries the sound and the caption tools.
    let answer = server.call("tools/list", json!({}));
    let tools = answer["result"]["tools"]
        .as_array()
        .expect("the catalog is a list of tools");
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for name in [
        "audio_edit",
        "audio_measure",
        "audio_peaks",
        "captions_convert",
        "captions_extract",
    ] {
        assert!(names.contains(&name), "the catalog carries {name}");
    }
    let schema = tools
        .iter()
        .find(|tool| tool["name"] == "audio_edit")
        .expect("the sound editor is in the catalog");
    let required = schema["inputSchema"]["required"]
        .as_array()
        .expect("the schema names what it needs");
    assert!(
        required.iter().any(|name| name == "input"),
        "the sound editor needs a file to work on"
    );

    // The sound editor carries the work out and writes the file.
    let report = server.call_tool(
        "audio_edit",
        json!({
            "input": input.to_str().expect("a path"),
            "output": sound_out.to_str().expect("a path"),
            "trim_start_ms": 100,
            "trim_end_ms": 400,
            "fade_in_ms": 50,
            "fade_out_ms": 50,
            "fade_curve": "linear",
        }),
    );
    assert_eq!(
        report["output"]["path"],
        sound_out.to_str().expect("a path")
    );
    assert_eq!(report["frames"], 14_400);
    assert!(sound_out.is_file(), "the served edit writes the sound");
    let (rate, channels, samples) = read_wave(&sound_out);
    assert_eq!(rate, 48_000);
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), 14_400);
    assert_eq!(samples[0], 0, "the fade in starts from silence");

    // The measurement of the sound is real.
    let report = server.call_tool(
        "audio_measure",
        json!({ "input": input.to_str().expect("a path") }),
    );
    assert_eq!(report["sample_rate"], 48_000);
    assert_eq!(report["measure"]["sample_peak_dbfs"].is_number(), true);

    // The envelope of the sound is written.
    let envelope_out = dir.join("served-peaks.json");
    let report = server.call_tool(
        "audio_peaks",
        json!({
            "input": input.to_str().expect("a path"),
            "peaks": envelope_out.to_str().expect("a path"),
            "peak_buckets": 8,
        }),
    );
    assert_eq!(report["peaks"]["buckets"], 8);
    assert!(envelope_out.is_file(), "the served envelope is written");

    // The caption conversion writes a caption file.
    let report = server.call_tool(
        "captions_convert",
        json!({
            "input": captions_in.to_str().expect("a path"),
            "output": captions_out.to_str().expect("a path"),
            "format": "vtt",
        }),
    );
    assert_eq!(report["target_format"], "vtt");
    assert_eq!(report["cues"], 1);
    assert!(
        captions_out.is_file(),
        "the served conversion writes the captions"
    );
    let text = fs::read_to_string(&captions_out).expect("the captions are read");
    assert!(
        text.starts_with("WEBVTT"),
        "the file is a web video text track"
    );
    assert!(text.contains("The first line."), "the text is carried over");
}

// These are development-time decoders only. The shipped application is still
// exercised through its own command line and served tools above.
fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("-version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn probe_audio(path: &Path) -> Value {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels:format=duration:format_tags=major_brand",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("ffprobe runs");
    assert!(
        output.status.success(),
        "ffprobe reads {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let value: Value = serde_json::from_slice(&output.stdout).expect("probe is JSON");
    assert!(
        value["streams"][0]["codec_name"].is_string(),
        "the result has a real audio stream: {value}"
    );
    value
}

fn decode_audio(path: &Path) {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"])
        .output()
        .expect("ffmpeg runs");
    assert!(
        output.status.success(),
        "the sound decodes: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stdout.len() >= 4_800,
        "the decoded sound has samples"
    );
    let energy: f64 = output
        .stdout
        .chunks_exact(4)
        .map(|sample| f32::from_le_bytes(sample.try_into().expect("four bytes")).abs() as f64)
        .sum();
    assert!(energy > 1.0, "the decoded sound is not silent");
}

#[test]
fn every_caption_format_is_written_and_read_through_cli_and_rpc() {
    let dir = scratch("caption-formats");
    let data = dir.join("data");
    write_settings(&data, &[]);
    let source = dir.join("source.srt");
    write_srt(
        &source,
        &[
            ("00:00:01,000 --> 00:00:03,000", "First caption"),
            ("00:00:04,000 --> 00:00:06,000", "Second caption"),
        ],
    );
    let server = Server::start(&data);
    for format in ["srt", "vtt", "ass", "scc", "mcc", "ttml"] {
        let cli_path = dir.join(format!("cli.{format}"));
        let result = run(&[
            "--captions",
            source.to_str().expect("path"),
            "--out",
            cli_path.to_str().expect("path"),
            "--format",
            format,
        ]);
        assert_eq!(result.status, 0, "CLI writes {format}: {}", result.stderr);
        assert_eq!(result.report()["target_format"], format);
        let text = fs::read_to_string(&cli_path).expect("CLI output exists");
        assert!(!text.trim().is_empty(), "{format} has content");
        let parsed = run(&["--captions", cli_path.to_str().expect("path")]);
        assert_eq!(parsed.status, 0, "CLI reads {format}: {}", parsed.stderr);
        assert_eq!(
            parsed.report()["source_cues"],
            2,
            "{format} keeps both cues"
        );

        let rpc_path = dir.join(format!("rpc.{format}"));
        let report = server.call_tool(
            "captions_convert",
            json!({
                "input": source.to_str().expect("path"),
                "output": rpc_path.to_str().expect("path"),
                "format": format,
            }),
        );
        assert_eq!(report["target_format"], format);
        assert_eq!(report["cues"], 2);
        assert!(rpc_path.is_file(), "RPC writes {format}");
        let parsed = server.call_tool(
            "captions_convert",
            json!({
                "input": rpc_path.to_str().expect("path"),
            }),
        );
        assert_eq!(parsed["source_cues"], 2, "RPC reads {format}");
    }
}

#[test]
fn ringtone_outputs_are_real_decodable_audio() {
    let dir = scratch("ringtones");
    let source = dir.join("source.wav");
    write_wave(&source, 48_000, 1, &tone(48_000, 2_000));
    // WAV is the portable parser path and remains covered without optional
    // development tools installed.
    let wave = dir.join("ring.wav");
    let result = run(&[
        "--audio-edit",
        source.to_str().expect("path"),
        "--out",
        wave.to_str().expect("path"),
        "--ringtone",
        "1000",
        "--ringtone-start",
        "250",
    ]);
    assert_eq!(result.status, 0, "wave ringtone writes: {}", result.stderr);
    let (rate, channels, samples) = read_wave(&wave);
    assert_eq!((rate, channels, samples.len()), (48_000, 1, 48_000));
    assert!(samples.iter().any(|sample| sample.abs() > 1_000));

    if !(tool_available("ffmpeg") && tool_available("ffprobe")) {
        return;
    }
    for extension in ["mp3", "m4a", "m4r", "mp4"] {
        let output = dir.join(format!("ring.{extension}"));
        let result = run(&[
            "--audio-edit",
            source.to_str().expect("path"),
            "--out",
            output.to_str().expect("path"),
            "--ringtone",
            "1000",
            "--ringtone-start",
            "250",
        ]);
        assert_eq!(result.status, 0, "{extension} writes: {}", result.stderr);
        assert!(output.is_file(), "{extension} file is present");
        let probe = probe_audio(&output);
        let codec = probe["streams"][0]["codec_name"].as_str().expect("codec");
        assert_eq!(codec, if extension == "mp3" { "mp3" } else { "aac" });
        assert_eq!(probe["streams"][0]["sample_rate"], "48000");
        assert_eq!(probe["streams"][0]["channels"], 1);
        let duration = probe["format"]["duration"]
            .as_str()
            .expect("duration")
            .parse::<f64>()
            .expect("duration is numeric");
        assert!(
            (0.9..=1.2).contains(&duration),
            "{extension} has a one second window: {duration}"
        );
        if extension == "m4r" {
            assert_eq!(probe["format"]["tags"]["major_brand"], "M4R ");
        }
        decode_audio(&output);
    }
}

fn pts(milliseconds: u64) -> [u8; 5] {
    let ticks = milliseconds * 90;
    [
        0x20 | (((ticks >> 30) as u8 & 7) << 1) | 1,
        (ticks >> 22) as u8,
        (((ticks >> 15) as u8 & 0x7f) << 1) | 1,
        (ticks >> 7) as u8,
        ((ticks as u8 & 0x7f) << 1) | 1,
    ]
}

fn caption_pes(at_ms: u64, marker: &[u8], records: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut picture = vec![0, 0, 1, 0xb2];
    picture.extend_from_slice(marker);
    if marker == b"GA94\x03" {
        picture.extend_from_slice(&[0x40 | records.len() as u8, 0xff]);
        for &(field, first, second) in records {
            picture.extend_from_slice(&[0xfc | field, first, second]);
        }
        picture.push(0xff);
    } else {
        picture.extend_from_slice(&[0xf8, 0x80 | records.len() as u8]);
        for &(field, first, second) in records {
            picture.extend_from_slice(&[if field == 0 { 0xff } else { 0xfe }, first, second]);
        }
    }
    let length = 3 + 5 + picture.len();
    let mut pes = vec![
        0,
        0,
        1,
        0xe0,
        (length >> 8) as u8,
        length as u8,
        0x80,
        0x80,
        5,
    ];
    pes.extend_from_slice(&pts(at_ms));
    pes.extend_from_slice(&picture);
    pes
}

fn video_fixture(path: &Path) {
    if tool_available("ffmpeg") {
        let output = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x120:rate=25",
                "-t",
                "1",
                "-c:v",
                "mpeg2video",
                "-f",
                "vob",
                "-y",
            ])
            .arg(path)
            .output()
            .expect("ffmpeg runs");
        assert!(
            output.status.success(),
            "MPEG-2 fixture is made: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        if tool_available("ffprobe") {
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                ])
                .arg(path)
                .output()
                .expect("ffprobe runs");
            assert!(probe.status.success());
            assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "mpeg2video");
        }
    } else {
        fs::write(path, []).expect("empty MPEG-2 transport shell is made");
    }
}

fn append_caption(path: &Path, at_ms: u64, marker: &[u8], records: &[(u8, u8, u8)]) {
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(path)
        .expect("media is open");
    file.write_all(&caption_pes(at_ms, marker, records))
        .expect("caption transport is appended");
}

#[test]
fn mpeg2_vob_ga94_and_dvd_closed_captions_reach_cli_and_rpc() {
    let dir = scratch("vob-captions");
    let data = dir.join("data");
    write_settings(&data, &[]);
    let server = Server::start(&data);
    for (label, marker) in [
        ("ga94", b"GA94\x03".as_slice()),
        ("dvd", b"CC\x01".as_slice()),
    ] {
        let media = dir.join(format!("{label}.vob"));
        video_fixture(&media);
        append_caption(&media, 1_000, marker, &[(0, 0x14, 0x40)]);
        append_caption(&media, 1_020, marker, &[(0, b'H', b'I')]);
        append_caption(&media, 1_200, marker, &[(0, 0x14, 0x2f)]);
        append_caption(&media, 1_500, marker, &[(0, 0x14, 0x2c)]);
        let output = dir.join(format!("{label}.srt"));
        let cli = run(&[
            "--captions",
            "--extract-608",
            media.to_str().expect("path"),
            "--out",
            output.to_str().expect("path"),
            "--format",
            "srt",
        ]);
        assert_eq!(cli.status, 0, "{label} CLI extracts: {}", cli.stderr);
        let report = cli.report();
        assert!(
            report["extracted"]["count"].as_u64().unwrap_or(0) > 0,
            "{label} holds a 608 cue: {report}"
        );
        assert!(fs::read_to_string(&output)
            .expect("caption output")
            .contains("HI"));
        let rpc = server.call_tool(
            "captions_extract",
            json!({
                "media": media.to_str().expect("path"), "extract": "eia608", "channel": 1
            }),
        );
        assert_eq!(rpc["extracted"]["count"], report["extracted"]["count"]);
    }
}

#[test]
fn mpeg2_vob_ga94_digital_service_reaches_cli_and_rpc() {
    let dir = scratch("vob-digital");
    let media = dir.join("digital.vob");
    video_fixture(&media);
    let block = [0x98, 0x20, 0, 0, 1, 0x13, 0, 0x80, 0x89, 1, b'O', b'K'];
    let mut packet = vec![0x20 | block.len() as u8];
    packet.extend_from_slice(&block);
    let mut records = vec![(3, ((packet.len() + 1) / 2) as u8, packet[0])];
    records.extend(
        packet[1..]
            .chunks_exact(2)
            .map(|pair| (2, pair[0], pair[1])),
    );
    append_caption(&media, 2_000, b"GA94\x03", &records);
    let cli = run(&[
        "--captions",
        "--extract-708",
        media.to_str().expect("path"),
        "--service",
        "1",
    ]);
    assert_eq!(cli.status, 0, "708 CLI extracts: {}", cli.stderr);
    let report = cli.report();
    assert!(
        report["extracted"]["count"].as_u64().unwrap_or(0) > 0,
        "digital cue exists: {report}"
    );
    let data = dir.join("data");
    write_settings(&data, &[]);
    let server = Server::start(&data);
    let rpc = server.call_tool(
        "captions_extract",
        json!({
            "media": media.to_str().expect("path"), "extract": "dtvcc", "service": 1
        }),
    );
    assert_eq!(rpc["extracted"]["count"], report["extracted"]["count"]);
}

#[test]
fn compressed_sound_sources_make_ringtones_through_cli_and_rpc() {
    let dir = scratch("compressed-ringtones");
    let wave = dir.join("source.wav");
    write_wave(&wave, 48_000, 1, &tone(48_000, 2_000));
    if !(tool_available("ffmpeg") && tool_available("ffprobe")) {
        return;
    }
    let data = dir.join("data");
    write_settings(&data, &[]);
    let server = Server::start(&data);
    for extension in ["mp3", "m4a", "m4r", "mp4"] {
        let input = dir.join(format!("source.{extension}"));
        let codec = if extension == "mp3" {
            "libmp3lame"
        } else {
            "aac"
        };
        let format = if extension == "mp3" { "mp3" } else { "mp4" };
        let created = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(&wave)
            .args(["-c:a", codec, "-f", format, "-y"])
            .arg(&input)
            .output()
            .expect("ffmpeg runs");
        assert!(
            created.status.success(),
            "{extension} source is encoded: {}",
            String::from_utf8_lossy(&created.stderr)
        );
        probe_audio(&input);
        let cli_output = dir.join(format!("cli-ring.{extension}"));
        let cli = run(&[
            "--audio-edit",
            input.to_str().expect("path"),
            "--ringtone",
            "1000",
            "--ringtone-start",
            "250",
            "--out",
            cli_output.to_str().expect("path"),
        ]);
        assert_eq!(cli.status, 0, "{extension} ringtone CLI: {}", cli.stderr);
        assert!(
            cli.report()["ringtone"].is_object(),
            "{extension} ringtone work is reported: {}",
            cli.stdout
        );
        decode_audio(&cli_output);
        let rpc_output = dir.join(format!("rpc-ring.{extension}"));
        let report = server.call_tool(
            "audio_edit",
            json!({
                "input": input.to_str().expect("path"),
                "output": rpc_output.to_str().expect("path"),
                "ringtone_ms": 1000, "ringtone_start_ms": 250,
            }),
        );
        assert!(
            report["ringtone"].is_object(),
            "RPC reports {extension} ringtone: {report}"
        );
        decode_audio(&rpc_output);
    }
}

#[test]
fn picture_embedded_ga94_survives_dvd_mux_and_extracts() {
    if !(tool_available("ffmpeg") && tool_available("ffprobe")) {
        return;
    }
    let dir = scratch("picture-captions");
    let elementary = dir.join("pictures.m2v");
    let created = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=720x480:rate=30000/1001",
            "-t",
            "2",
            "-c:v",
            "mpeg2video",
            "-f",
            "mpeg2video",
            "-y",
        ])
        .arg(&elementary)
        .output()
        .expect("ffmpeg runs");
    assert!(
        created.status.success(),
        "MPEG-2 pictures encode: {}",
        String::from_utf8_lossy(&created.stderr)
    );
    let mut data = fs::read(&elementary).expect("elementary video exists");
    let parity = |byte: u8| byte | if byte.count_ones() % 2 == 0 { 0x80 } else { 0 };
    let pairs = [(0x14, 0x20), (0x14, 0x2e), (b'H', b'I'), (0x14, 0x2f)];
    let mut insertions = Vec::new();
    let mut picture = false;
    for at in 0..data.len().saturating_sub(4) {
        if &data[at..at + 4] == b"\0\0\x01\x00" {
            picture = true;
        }
        if picture && &data[at..at + 4] == b"\0\0\x01\x01" {
            insertions.push(at);
            picture = false;
        }
    }
    assert!(
        insertions.len() > 30,
        "the MPEG-2 video has thirty pictures"
    );
    let clear = caption_pes(0, b"GA94\x03", &[(0, parity(0x14), parity(0x2c))]);
    data.splice(insertions[30]..insertions[30], clear[14..].iter().copied());
    let at = insertions[0];
    let records: Vec<_> = pairs
        .iter()
        .map(|&(first, second)| (0, parity(first), parity(second)))
        .collect();
    let pes = caption_pes(0, b"GA94\x03", &records);
    data.splice(at..at, pes[14..].iter().copied());
    fs::write(&elementary, data).expect("picture user data is written");
    let media = dir.join("film.vob");
    let muxed = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-fflags",
            "+genpts",
            "-r",
            "30000/1001",
            "-i",
        ])
        .arg(&elementary)
        .args(["-c:v", "copy", "-f", "dvd", "-y"])
        .arg(&media)
        .output()
        .expect("ffmpeg runs");
    assert!(
        muxed.status.success(),
        "VOB muxes: {}",
        String::from_utf8_lossy(&muxed.stderr)
    );
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(&media)
        .output()
        .expect("ffprobe runs");
    assert!(probe.status.success());
    assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "mpeg2video");
    let result = run(&["--captions", "--extract-608", media.to_str().expect("path")]);
    assert_eq!(
        result.status, 0,
        "picture captions extract: {}",
        result.stderr
    );
    let report = result.report();
    assert!(
        report["extracted"]["count"].as_u64().unwrap_or(0) > 0,
        "picture embedded caption is read: {report}"
    );
    let external = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i"])
        .arg(format!("movie={}[out0+subcc]", media.display()))
        .args(["-map", "0:s:0", "-c:s", "srt", "-f", "srt", "-"])
        .output()
        .expect("ffmpeg runs");
    assert!(
        external.status.success(),
        "external decoder sees closed captions: {}",
        String::from_utf8_lossy(&external.stderr)
    );
    assert!(
        String::from_utf8_lossy(&external.stdout).contains("HI"),
        "external decoder reads HI"
    );
}

#[test]
fn mp4_picture_ga94_extracts_with_the_movies_own_timing() {
    if !(tool_available("ffmpeg") && tool_available("ffprobe")) {
        return;
    }
    let dir = scratch("mp4-captions");
    let data = dir.join("data");
    write_settings(&data, &[]);
    let server = Server::start(&data);

    // A real MPEG-2 movie: twenty-five frames a second for two seconds.
    let elementary = dir.join("pictures.m2v");
    let created = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25",
            "-t",
            "2",
            "-c:v",
            "mpeg2video",
            "-f",
            "mpeg2video",
            "-y",
        ])
        .arg(&elementary)
        .output()
        .expect("ffmpeg runs");
    assert!(
        created.status.success(),
        "MPEG-2 pictures encode: {}",
        String::from_utf8_lossy(&created.stderr)
    );

    // The captions ride inside the picture samples as user data, the way a
    // movie carries them when it holds no caption track of its own. One cue
    // loads at the twenty-fifth picture (one second) and the next at the
    // fortieth (one and a half seconds).
    let mut data = fs::read(&elementary).expect("elementary video exists");
    let parity = |byte: u8| byte | if byte.count_ones() % 2 == 0 { 0x80 } else { 0 };
    let mut pictures = Vec::new();
    let mut from = 0;
    while let Some(at) = find_bytes(&data[from..], b"\0\0\x01\x00").map(|p| p + from) {
        pictures.push(at);
        from = at + 4;
    }
    assert!(
        pictures.len() >= 45,
        "the MPEG-2 video has at least forty-five pictures, found {}",
        pictures.len()
    );
    // Inserted from the back so the earlier picture offsets stay true.
    for (picture, text) in [(40usize, "BY"), (25, "HI")] {
        let records: Vec<(u8, u8, u8)> = [
            (0x14, 0x2e),
            (0x14, 0x60),
            (text.as_bytes()[0], text.as_bytes()[1]),
            (0x14, 0x2f),
        ]
        .iter()
        .map(|&(first, second)| (0, parity(first), parity(second)))
        .collect();
        let payload = caption_pes(0, b"GA94\x03", &records);
        // The user data goes in front of the picture's first slice, after
        // the picture header and its coding extension.
        let slice = find_bytes(&data[pictures[picture]..], b"\0\0\x01\x01")
            .map(|p| pictures[picture] + p)
            .expect("the picture holds a first slice");
        data.splice(slice..slice, payload[14..].iter().copied());
    }
    fs::write(&elementary, data).expect("picture user data is written");
    let media = dir.join("film.mp4");
    let muxed = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&elementary)
        .args(["-c", "copy", "-y"])
        .arg(&media)
        .output()
        .expect("ffmpeg runs");
    assert!(
        muxed.status.success(),
        "the movie muxes: {}",
        String::from_utf8_lossy(&muxed.stderr)
    );
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(&media)
        .output()
        .expect("ffprobe runs");
    assert!(probe.status.success());
    assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "mpeg2video");

    let output = dir.join("film.srt");
    let cli = run(&[
        "--captions",
        "--extract-608",
        media.to_str().expect("path"),
        "--out",
        output.to_str().expect("path"),
        "--format",
        "srt",
    ]);
    assert_eq!(
        cli.status,
        0,
        "picture captions of a movie extract: {}",
        cli.stderr
    );
    let report = cli.report();
    let cues = report["extracted"]["cues"]
        .as_array()
        .expect("the report holds the cues");
    assert_eq!(cues.len(), 2, "both captions are read: {report}");
    // The timings come from the movie's own track tables, one and one and a
    // half seconds in; a frame of slack covers a false start code.
    let first = cues[0]["start_ms"].as_u64().expect("a start time");
    assert!(
        (900..=1300).contains(&first),
        "the first cue starts at the second it was loaded on: {first}"
    );
    let second = cues[1]["start_ms"].as_u64().expect("a start time");
    assert!(
        (1500..=1900).contains(&second),
        "the second cue starts at the time it was loaded on: {second}"
    );
    let document = fs::read_to_string(&output).expect("the caption file is read");
    assert!(document.contains("HI"), "the first caption reads HI: {document}");
    assert!(document.contains("BY"), "the second caption reads BY: {document}");

    let rpc = server.call_tool(
        "captions_extract",
        json!({
            "media": media.to_str().expect("path"), "extract": "eia608", "channel": 1
        }),
    );
    assert_eq!(
        rpc["extracted"]["count"],
        report["extracted"]["count"],
        "the served surface reads the same captions: {rpc}"
    );
}

/// The offset of the first occurrence of the bytes in the slice.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}
