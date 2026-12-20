//! End-to-end checks for the multi-stream audio capture suite.
//!
//! Every check drives the compiled product: the command line verbs run the
//! real binary against real WAV inputs and read the real output files back
//! through the suite's own parsers; the serving peer is spawned over
//! JSON-RPC and exercised through its registered tool. The settings
//! precedence is measured through the real environment and the real saved
//! document, and the stream count is measured past the old sixteen-stream
//! ceiling.

use disc_library::audio_capture_suite::{
    md5_digest, parse_flac, parse_mp4_tracks, parse_wav, render_wav, resample_interleaved,
    StreamFormat,
};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Fixtures and shared helpers
// ---------------------------------------------------------------------------

/// The compiled product binary.
fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// A scratch directory inside the project tree, unique to one check and
/// removed before the check runs so reruns start clean.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

/// Builds a sixteen-bit PCM WAV file from interleaved samples using the
/// suite's own renderer, so every input is a file the product parsers own.
fn pcm16_wav(rate: u32, channels: u16, samples: &[i32]) -> Vec<u8> {
    let pcm: Vec<u8> = samples
        .iter()
        .flat_map(|sample| (*sample as i16).to_le_bytes())
        .collect();
    render_wav(&StreamFormat::new(rate, channels, 16), &pcm)
}

/// One second and a half of voiced capture, half a second of near-silent
/// capture, then one second and a half of voiced capture at forty-eight
/// kilohertz stereo. The silent frames sit at one hundred, below the
/// forty-eight decibel threshold of a sixteen-bit capture and above the
/// sixty decibel threshold.
fn segmented_capture_wav() -> Vec<u8> {
    let mut samples = Vec::new();
    for _ in 0..48_000 {
        samples.push(5_000);
        samples.push(-5_000);
    }
    for _ in 0..24_000 {
        samples.push(100);
        samples.push(-100);
    }
    for _ in 0..48_000 {
        samples.push(-5_000);
        samples.push(5_000);
    }
    pcm16_wav(48_000, 2, &samples)
}

/// A second capture in a different shape: ten thousand mono frames at
/// forty-four point one kilohertz from a fixed seed.
fn plain_capture_wav() -> Vec<u8> {
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut samples = Vec::with_capacity(10_000);
    for _ in 0..10_000 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        samples.push((((state >> 32) as i32) >> 18).clamp(-16_000, 16_000));
    }
    pcm16_wav(44_100, 1, &samples)
}

fn md5_hex(digest: &[u8; 16]) -> String {
    digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Writes one file and returns its path.
fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).expect("the fixture is written");
    path
}

/// Reads one JSON file.
fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("the file is readable"))
        .unwrap_or_else(|error| panic!("{} is JSON: {error}", path.display()))
}

/// A command for the product with an isolated data directory: the saved
/// document and the capture environment start empty unless a check sets
/// them.
fn product(dir: &Path) -> Command {
    let mut command = Command::new(binary());
    command
        .env("DISC_LIBRARY_DATA", dir)
        .env_remove("DISC_LIBRARY_AUDIO_CAPTURE_STREAMS")
        .env_remove("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB")
        .env_remove("DISC_LIBRARY_AUDIO_CAPTURE_MIN_SILENCE_MS")
        .env_remove("DISC_LIBRARY_AUDIO_CAPTURE_MIN_SEGMENT_MS");
    command
}

/// Runs one command line and requires success, returning the standard
/// output parsed as JSON.
fn run_json(dir: &Path, args: &[&str]) -> Value {
    let output = product(dir)
        .args(args)
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the command succeeds: {} {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("the output is text");
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("the answer is JSON: {error}: {text}"))
}

/// Runs one command line and requires failure, returning the error text.
fn run_error(dir: &Path, args: &[&str]) -> String {
    let output = product(dir)
        .args(args)
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the command fails: {}",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// Runs one operation invocation and parses its JSON answer.
fn operation_ok(dir: &Path, input: &Value) -> Value {
    let text = input.to_string();
    run_json(dir, &["--audio-capture-suite", &text])
}

/// Writes a saved settings document into a data directory.
fn write_studio_json(dir: &Path, overrides: Value) {
    std::fs::write(
        dir.join("studio.json"),
        json!({"overrides": overrides}).to_string(),
    )
    .expect("the saved document is written");
}

// ---------------------------------------------------------------------------
// The serving peer
// ---------------------------------------------------------------------------

/// One free loopback port, taken and released for the peer to bind.
fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// A spawned headless peer, its port, bearer key and one JSON-RPC client.
struct ServePeer {
    child: Child,
    stdout: Mutex<BufReader<std::process::ChildStdout>>,
    port: u16,
    key: String,
}

impl ServePeer {
    fn new(dir: &Path, environment: &[(&str, &str)]) -> Self {
        // The server reads the line-based settings file at start; the tenth
        // line is the MCP switch, which the peer needs to serve.
        std::fs::write(
            dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings file is written");
        let port = free_port();
        let mut command = product(dir);
        for &(name, value) in environment {
            command.env(name, value);
        }
        let mut child = command
            .arg("--serve")
            .arg(port.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the peer starts");
        let mut reader = BufReader::new(child.stdout.take().expect("the peer announces itself"));
        let mut announced = String::new();
        for _ in 0..64 {
            announced.clear();
            let read = reader
                .read_line(&mut announced)
                .expect("the address line arrives");
            assert!(read > 0, "the peer announces its address");
            if announced.contains("://") {
                break;
            }
        }
        let address = announced
            .split('"')
            .nth(1)
            .unwrap_or_else(|| announced.trim())
            .trim_end_matches('/')
            .to_string();
        assert!(
            address.starts_with(&format!("http://127.0.0.1:{port}")),
            "the peer serves on loopback: {}",
            announced.trim()
        );
        let key =
            std::fs::read_to_string(dir.join("harness-v2.key")).expect("the peer writes its bearer key");
        let key = key.trim().to_string();
        assert_eq!(key.len(), 64, "the bearer key is 64 hex characters");
        assert!(key.bytes().all(|byte| byte.is_ascii_hexdigit()));
        Self {
            child,
            stdout: Mutex::new(reader),
            port,
            key,
        }
    }

    fn post(&self, body: &Value) -> Value {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the peer is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("the timeout is set");
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            payload.len(),
            payload
        );
        stream
            .write_all(request.as_bytes())
            .expect("the request is sent");
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .expect("the answer arrives");
        let text = String::from_utf8_lossy(&raw);
        let (_, body) = text
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("the answer carries a body: {text}"));
        serde_json::from_str(body)
            .unwrap_or_else(|error| panic!("the answer is JSON: {error}: {body}"))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let answer = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }));
        answer
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {answer}"))
            .clone()
    }

    /// One tools/call that must succeed, answered with its structured content.
    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    /// One tools/call that must fail, answered with its error text.
    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    /// The registered tool names.
    fn tool_names(&self) -> Vec<String> {
        let answer = self.post(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        let tools = answer["result"]["tools"]
            .as_array()
            .unwrap_or_else(|| panic!("the catalog is a list: {answer}"));
        tools
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_string))
            .collect()
    }
}

impl Drop for ServePeer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // Read the announcement pipe to its end so the stopped peer leaves
        // nothing behind.
        let mut reader = self.stdout.lock().unwrap();
        let mut drained = String::new();
        let _ = reader.read_to_string(&mut drained);
    }
}

// ---------------------------------------------------------------------------
// The command line verbs
// ---------------------------------------------------------------------------

#[test]
fn the_encode_verb_writes_a_real_multitrack_alac_movie() {
    let dir = scratch("encode-multitrack");
    let first = write_file(&dir, "first.wav", &segmented_capture_wav());
    let second = write_file(&dir, "second.wav", &plain_capture_wav());
    let out = dir.join("capture.mp4");

    let answer = run_json(
        &dir,
        &[
            "--audio-capture-encode",
            out.to_str().unwrap(),
            first.to_str().unwrap(),
            second.to_str().unwrap(),
            "--title",
            "Night Watch",
            "--artist",
            "Blue Note Trio",
        ],
    );

    assert_eq!(answer["action"], json!("encode"));
    assert_eq!(answer["format"], json!("mp4"));
    assert_eq!(answer["tracks"], json!(2));
    assert_eq!(answer["output"], json!(out.to_string_lossy().into_owned()));
    let captures = answer["captures"].as_array().expect("the captures");
    assert_eq!(captures.len(), 2);
    assert_eq!(captures[0]["sample_rate"], json!(48_000));
    assert_eq!(captures[0]["channels"], json!(2));
    assert_eq!(captures[0]["bit_depth"], json!(16));
    assert_eq!(captures[0]["duration_ms"], json!(2_500));
    assert_eq!(captures[1]["sample_rate"], json!(44_100));
    assert_eq!(captures[1]["channels"], json!(1));

    // The real file exists and its digest matches the report.
    let bytes = std::fs::read(&out).expect("the movie is on disk");
    assert_eq!(answer["md5"], json!(md5_hex(&md5_digest(&bytes))));
    assert_eq!(answer["bytes"], json!(bytes.len()));

    // The movie carries both tracks with their own shapes. One metadata
    // request describes the whole movie, so every track carries it.
    let tracks = parse_mp4_tracks(&bytes).expect("the movie parses");
    assert_eq!(tracks.len(), 2);
    let first_wav = parse_wav(&std::fs::read(&first).unwrap()).expect("the source parses");
    let second_wav = parse_wav(&std::fs::read(&second).unwrap()).expect("the source parses");
    let expected_comments = vec![
        ("TITLE".to_string(), "Night Watch".to_string()),
        ("ARTIST".to_string(), "Blue Note Trio".to_string()),
    ];
    assert_eq!(tracks[0].format, first_wav.format);
    assert_eq!(tracks[0].samples, first_wav.samples);
    assert_eq!(tracks[0].comments, expected_comments);
    assert_eq!(tracks[1].format, second_wav.format);
    assert_eq!(tracks[1].samples, second_wav.samples);
    assert_eq!(tracks[1].comments, expected_comments);
}

#[test]
fn the_encode_verb_writes_tagged_flac_and_a_resampled_wav() {
    let dir = scratch("encode-flac-wav");
    let source = write_file(&dir, "source.wav", &segmented_capture_wav());
    let source_wav = parse_wav(&std::fs::read(&source).unwrap()).expect("the source parses");

    // FLAC carries the requested Vorbis comments, verifies its own checksum
    // and decodes back to the original samples.
    let flac = dir.join("capture.flac");
    let answer = run_json(
        &dir,
        &[
            "--audio-capture-encode",
            flac.to_str().unwrap(),
            source.to_str().unwrap(),
            "--title",
            "After Hours",
            "--artist",
            "Blue Note Trio",
            "--album",
            "Night Watch",
        ],
    );
    assert_eq!(answer["format"], json!("flac"));
    assert_eq!(answer["tracks"], json!(1));
    let flac_audio =
        parse_flac(&std::fs::read(&flac).expect("the FLAC is on disk")).expect("the FLAC parses");
    assert!(flac_audio.md5_matches, "the seek table checksum verifies");
    assert_eq!(flac_audio.format, source_wav.format);
    assert_eq!(flac_audio.samples, source_wav.samples);
    assert_eq!(
        flac_audio.comments,
        vec![
            ("TITLE".to_string(), "After Hours".to_string()),
            ("ARTIST".to_string(), "Blue Note Trio".to_string()),
            ("ALBUM".to_string(), "Night Watch".to_string()),
        ]
    );

    // The WAV branch resamples to the requested rate through the fixed-point
    // stage and writes the result.
    let resampled = dir.join("resampled.wav");
    let answer = run_json(
        &dir,
        &[
            "--audio-capture-encode",
            resampled.to_str().unwrap(),
            source.to_str().unwrap(),
            "--rate",
            "24000",
        ],
    );
    assert_eq!(answer["format"], json!("wav"));
    assert_eq!(answer["captures"][0]["sample_rate"], json!(24_000));
    let written = parse_wav(&std::fs::read(&resampled).expect("the WAV is on disk"))
        .expect("the WAV parses");
    assert_eq!(written.format.sample_rate, 24_000);
    assert_eq!(
        written.samples,
        resample_interleaved(&source_wav.samples, &source_wav.format, 24_000)
    );
    assert_eq!(written.samples.len(), source_wav.samples.len() / 2);
}

#[test]
fn the_encode_verb_refuses_a_missing_source() {
    let dir = scratch("encode-missing");
    let absent = dir.join("absent.wav");
    let error = run_error(
        &dir,
        &[
            "--audio-capture-encode",
            dir.join("out.mp4").to_str().unwrap(),
            absent.to_str().unwrap(),
        ],
    );
    assert!(
        error.contains("absent.wav"),
        "the error names the missing input: {error}"
    );
    assert!(
        error.contains("No such file"),
        "the error reports the operating system failure: {error}"
    );
    assert!(!dir.join("out.mp4").exists(), "no output is written");
}

#[test]
fn the_segment_verb_writes_a_real_manifest() {
    let dir = scratch("segment");
    let source = write_file(&dir, "segmented.wav", &segmented_capture_wav());
    let manifest = dir.join("segments.json");

    // An explicit threshold beats the environment: at sixty decibels the
    // near-silent frames count as voiced and the capture stays whole, so
    // the explicit forty-eight decibels is what produces the cut.
    let output = product(&dir)
        .env("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB", "-60")
        .args([
            "--audio-capture-segment",
            source.to_str().unwrap(),
            manifest.to_str().unwrap(),
            "-48",
            "250",
            "0",
        ])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value =
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON");
    assert_eq!(answer["action"], json!("segment"));
    assert_eq!(answer["source"], json!(source.to_string_lossy().into_owned()));
    assert_eq!(answer["manifest"], json!(manifest.to_string_lossy().into_owned()));
    assert_eq!(answer["threshold_db"].as_f64().unwrap(), -48.0);
    assert_eq!(answer["segment_count"], json!(2));

    // The manifest is a real file: two songs around the silent run, with the
    // exact sample boundaries, timings and peaks.
    let report = read_json(&manifest);
    assert_eq!(report["source"], json!(source.to_string_lossy().into_owned()));
    assert_eq!(report["sample_rate"], json!(48_000));
    assert_eq!(report["channels"], json!(2));
    assert_eq!(report["bit_depth"], json!(16));
    assert_eq!(report["total_samples"], json!(120_000), "the frame count");
    assert_eq!(report["total_ms"], json!(2_500));
    assert_eq!(report["threshold_db"].as_f64().unwrap(), -48.0);
    assert_eq!(report["threshold"], json!(130), "the sixteen-bit threshold");
    assert_eq!(report["min_silence_ms"], json!(250));
    assert_eq!(report["min_segment_ms"], json!(0));
    assert_eq!(report["segment_count"], json!(2));
    let segments = report["segments"].as_array().expect("the segments");
    let expected: [(usize, usize); 2] = [(0, 48_000), (72_000, 120_000)];
    for (segment, (start, end)) in segments.iter().zip(&expected) {
        assert_eq!(segment["start_sample"], json!(*start));
        assert_eq!(segment["end_sample"], json!(*end));
        assert_eq!(segment["start_ms"], json!((start * 1000 / 48_000) as u64));
        assert_eq!(segment["end_ms"], json!((end * 1000 / 48_000) as u64));
        assert_eq!(segment["duration_ms"], json!(((end - start) * 1000 / 48_000) as u64));
        assert_eq!(segment["peak"], json!(5_000), "the voiced peak");
    }

    // Without an explicit threshold the environment at sixty decibels keeps
    // the near-silent run voiced: one whole capture.
    let whole = dir.join("whole.json");
    let output = product(&dir)
        .env("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB", "-60")
        .args([
            "--audio-capture-segment",
            source.to_str().unwrap(),
            whole.to_str().unwrap(),
        ])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value =
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON");
    assert_eq!(answer["segment_count"], json!(1), "the environment holds");
    let report = read_json(&whole);
    assert_eq!(report["threshold_db"].as_f64().unwrap(), -60.0);
    assert_eq!(report["threshold"], json!(33));
    assert_eq!(report["segments"].as_array().unwrap().len(), 1);
}

#[test]
fn the_schedule_verb_writes_a_real_manifest_past_the_sixteen_stream_ceiling() {
    let dir = scratch("schedule");
    let source = write_file(&dir, "source.wav", &plain_capture_wav());
    let out = dir.join("schedule.json");

    // With a source file, every file seeds one stream whose format is read
    // from the file.
    let answer = run_json(
        &dir,
        &[
            "--audio-capture-schedule",
            "--out",
            out.to_str().unwrap(),
            source.to_str().unwrap(),
        ],
    );
    assert_eq!(answer["action"], json!("schedule"));
    assert_eq!(answer["stream_count"], json!(1));
    assert_eq!(answer["output"], json!(out.to_string_lossy().into_owned()));
    assert_eq!(answer["total_bytes_per_second"], json!(44_100u64 * 1 * 2));

    // The manifest is a real file: the sourced stream keeps its own shape.
    let plan = read_json(&out);
    assert_eq!(plan["stream_count"], json!(1));
    let streams = plan["streams"].as_array().expect("the streams");
    assert_eq!(streams[0]["id"], json!("stream-0"));
    assert_eq!(streams[0]["sample_rate"], json!(44_100));
    assert_eq!(streams[0]["channels"], json!(1));
    assert_eq!(streams[0]["bit_depth"], json!(16));
    assert_eq!(streams[0]["bytes_per_second"], json!(44_100u64 * 1 * 2));

    // Without sources the requested count seeds the default capture format.
    // Forty is past the old sixteen-stream ceiling; nothing caps it.
    let seeded = dir.join("seeded.json");
    let answer = run_json(
        &dir,
        &[
            "--audio-capture-schedule",
            "--streams",
            "40",
            "--out",
            seeded.to_str().unwrap(),
        ],
    );
    assert_eq!(answer["stream_count"], json!(40), "the count passes sixteen");
    let plan = read_json(&seeded);
    let streams = plan["streams"].as_array().expect("the streams");
    assert_eq!(streams.len(), 40);
    assert!(streams.iter().all(|stream| stream["sample_rate"] == json!(96_000)
        && stream["channels"] == json!(2)
        && stream["bit_depth"] == json!(24)));
    assert_eq!(plan["total_bytes_per_second"], json!(40 * 96_000u64 * 2 * 3));
    assert_eq!(answer["total_bytes_per_second"], json!(40 * 96_000u64 * 2 * 3));
}

// ---------------------------------------------------------------------------
// Settings precedence
// ---------------------------------------------------------------------------

#[test]
fn settings_precede_from_explicit_requests_to_the_environment_to_the_saved_document() {
    let dir = scratch("settings-precedence");
    let source = write_file(&dir, "segmented.wav", &segmented_capture_wav());

    // With an empty data directory the built-in default seeds the schedule.
    let answer = operation_ok(&dir, &json!({"action": "schedule"}));
    assert_eq!(answer["stream_count"], json!(16), "the built-in default holds");

    // The saved document lifts the count above the built-in default.
    write_studio_json(&dir, json!({"audio_capture.streams": 20}));
    let answer = operation_ok(&dir, &json!({"action": "schedule"}));
    assert_eq!(answer["stream_count"], json!(20), "the saved document holds");

    // The environment beats the saved document.
    let text = r#"{"action":"schedule"}"#.to_string();
    let output = product(&dir)
        .env("DISC_LIBRARY_AUDIO_CAPTURE_STREAMS", "33")
        .args(["--audio-capture-suite", &text])
        .output()
        .expect("the product runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let answer: Value =
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON");
    assert_eq!(answer["stream_count"], json!(33), "the environment holds");

    // An explicit request beats the environment.
    let answer: Value = {
        let text = r#"{"action":"schedule","streams":5}"#.to_string();
        let mut command = product(&dir);
        command.env("DISC_LIBRARY_AUDIO_CAPTURE_STREAMS", "33");
        let output = command
            .args(["--audio-capture-suite", &text])
            .output()
            .expect("the product runs");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON")
    };
    assert_eq!(answer["stream_count"], json!(5), "the explicit request holds");

    // The same ladder governs the segmentation threshold. The saved document
    // at sixty decibels keeps the near-silent run voiced; the environment at
    // forty-eight decibels cuts it; an explicit request overrides the
    // environment again.
    write_studio_json(
        &dir,
        json!({"audio_capture.streams": 20, "audio_capture.threshold_db": -60.0}),
    );
    let input = json!({"action": "segment", "source": source});
    let report = operation_ok(&dir, &input);
    assert_eq!(report["threshold_db"].as_f64().unwrap(), -60.0);
    assert_eq!(report["threshold"], json!(33));
    assert_eq!(
        report["segment_count"],
        json!(1),
        "the saved threshold keeps the capture whole"
    );

    let text = input.to_string();
    let output = product(&dir)
        .env("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB", "-48")
        .args(["--audio-capture-suite", &text])
        .output()
        .expect("the product runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: Value =
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON");
    assert_eq!(report["threshold_db"].as_f64().unwrap(), -48.0);
    assert_eq!(report["threshold"], json!(130));
    assert_eq!(
        report["segment_count"],
        json!(2),
        "the environment threshold cuts the capture"
    );

    let input = json!({"action": "segment", "source": source, "threshold_db": -48.0});
    let text = input.to_string();
    let output = product(&dir)
        .env("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB", "-60")
        .args(["--audio-capture-suite", &text])
        .output()
        .expect("the product runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: Value =
        serde_json::from_str(&String::from_utf8(output.stdout).unwrap()).expect("JSON");
    assert_eq!(report["threshold_db"].as_f64().unwrap(), -48.0);
    assert_eq!(
        report["segment_count"],
        json!(2),
        "the explicit threshold cuts the capture"
    );
}

// ---------------------------------------------------------------------------
// The serving peer
// ---------------------------------------------------------------------------

#[test]
fn the_serve_peer_answers_every_audio_capture_action() {
    let dir = scratch("serve");
    let first = write_file(&dir, "first.wav", &segmented_capture_wav());
    let second = write_file(&dir, "second.wav", &plain_capture_wav());
    let peer = ServePeer::new(&dir, &[]);

    // The operation is a registered tool.
    assert!(
        peer.tool_names().contains(&"audio_capture_suite".to_string()),
        "the operation is served"
    );

    // Status reports the effective configuration.
    let status = peer.ok("audio_capture_suite", json!({"input": {"action": "status"}}));
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["stream_count"], json!(16));
    assert_eq!(status["default_format"]["sample_rate"], json!(96_000));
    assert_eq!(status["default_format"]["channels"], json!(2));
    assert_eq!(status["default_format"]["bit_depth"], json!(24));
    assert_eq!(status["threshold_db"].as_f64().unwrap(), -48.0);
    assert_eq!(status["min_silence_ms"], json!(250));
    assert_eq!(status["min_segment_ms"], json!(0));
    assert_eq!(status["metadata_policy"]["enabled"], json!(false));

    // Schedule derives one stream per source.
    let schedule = peer.ok(
        "audio_capture_suite",
        json!({"input": {"action": "schedule", "inputs": [first, second]}}),
    );
    assert_eq!(schedule["stream_count"], json!(2));
    let streams = schedule["streams"].as_array().expect("the streams");
    assert_eq!(streams[0]["sample_rate"], json!(48_000));
    assert_eq!(streams[0]["channels"], json!(2));
    assert_eq!(streams[1]["sample_rate"], json!(44_100));
    assert_eq!(streams[1]["channels"], json!(1));

    // Encode writes a real movie the parsers read back.
    let movie = dir.join("served.mp4");
    let encode = peer.ok(
        "audio_capture_suite",
        json!({"input": {"action": "encode", "output": movie, "inputs": [first]}}),
    );
    assert_eq!(encode["action"], json!("encode"));
    assert_eq!(encode["format"], json!("mp4"));
    assert_eq!(encode["tracks"], json!(1));
    let bytes = std::fs::read(&movie).expect("the served movie is on disk");
    assert_eq!(encode["md5"], json!(md5_hex(&md5_digest(&bytes))));
    let tracks = parse_mp4_tracks(&bytes).expect("the served movie parses");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].format.sample_rate, 48_000);
    let first_wav = parse_wav(&std::fs::read(&first).unwrap()).expect("the source parses");
    assert_eq!(tracks[0].samples, first_wav.samples);

    // Segment answers with the real boundaries of the real file.
    let segment = peer.ok(
        "audio_capture_suite",
        json!({"input": {"action": "segment", "source": first}}),
    );
    assert_eq!(segment["action"], json!("segment"));
    assert_eq!(segment["segment_count"], json!(2));
    let segments = segment["segments"].as_array().expect("the segments");
    assert_eq!(segments[0]["start_sample"], json!(0));
    assert_eq!(segments[0]["end_sample"], json!(48_000));
    assert_eq!(segments[1]["start_sample"], json!(72_000));
    assert_eq!(segments[1]["end_sample"], json!(120_000));

    // Resample writes a real WAV at the target rate.
    let resampled = dir.join("served-resampled.wav");
    let answer = peer.ok(
        "audio_capture_suite",
        json!({"input": {"action": "resample", "source": first, "target_rate": 24_000, "output": resampled}}),
    );
    assert_eq!(answer["action"], json!("resample"));
    assert_eq!(answer["source_rate"], json!(48_000));
    assert_eq!(answer["target_rate"], json!(24_000));
    assert_eq!(answer["samples_in"], json!(240_000));
    assert_eq!(answer["samples_out"], json!(120_000));
    let written = parse_wav(&std::fs::read(&resampled).expect("the served WAV"))
        .expect("the served WAV parses");
    assert_eq!(written.format.sample_rate, 24_000);
    assert_eq!(
        written.samples,
        resample_interleaved(&first_wav.samples, &first_wav.format, 24_000)
    );

    // Match scores the capture against the wish list.
    let matched = peer.ok(
        "audio_capture_suite",
        json!({"input": {
            "action": "match",
            "title": "Night Watch",
            "artist": "Blue Note Trio",
            "wishes": [
                {"id": "first", "title": "Night Watch"},
                {"id": "second", "title": "Daylight"},
            ],
        }}),
    );
    assert_eq!(matched["action"], json!("match"));
    let matches = matched["matches"].as_array().expect("the matches");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0]["entry_id"], json!("first"));
    assert_eq!(matches[0]["score"], json!(1));

    // A missing input fails with a real error and writes nothing.
    let failure = peer.fails(
        "audio_capture_suite",
        json!({"input": {"action": "encode", "output": dir.join("absent.mp4"), "inputs": [dir.join("absent.wav")]}}),
    );
    assert!(
        failure.contains("absent.wav"),
        "the error names the input: {failure}"
    );
    assert!(!dir.join("absent.mp4").exists());
}

#[test]
fn the_serve_peer_reads_its_settings_from_the_environment() {
    let dir = scratch("serve-env");
    let first = write_file(&dir, "first.wav", &segmented_capture_wav());
    let peer = ServePeer::new(
        &dir,
        &[
            ("DISC_LIBRARY_AUDIO_CAPTURE_STREAMS", "20"),
            ("DISC_LIBRARY_AUDIO_CAPTURE_THRESHOLD_DB", "-60"),
        ],
    );

    // The status action reports the environment-backed configuration.
    let status = peer.ok("audio_capture_suite", json!({"input": {"action": "status"}}));
    assert_eq!(status["stream_count"], json!(20));
    assert_eq!(status["threshold_db"].as_f64().unwrap(), -60.0);

    // A schedule without sources takes the environment-backed count.
    let schedule = peer.ok("audio_capture_suite", json!({"input": {"action": "schedule"}}));
    assert_eq!(schedule["stream_count"], json!(20));

    // The segmentation threshold comes from the environment too.
    let segment = peer.ok(
        "audio_capture_suite",
        json!({"input": {"action": "segment", "source": first}}),
    );
    assert_eq!(segment["threshold_db"].as_f64().unwrap(), -60.0);
    assert_eq!(segment["threshold"], json!(33));
    assert_eq!(segment["segment_count"], json!(1));
}