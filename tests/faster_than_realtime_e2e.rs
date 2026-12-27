//! Faster-than-real-time recording through the command line, the served
//! bridge and the settings registry.
//!
//! The recording runs on real media: a real H.264 picture with real sound,
//! written by the product's own writer, and the finished file is read back
//! with the product's own reader. The claims under test are that a capture
//! which runs faster than real time keeps the duration and the timestamps of
//! the source instead of the length of the recording session, that the sound
//! stays with the picture, and that a capture at real time still takes the
//! time the source plays.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use disc_library::{hevc_av1, memory_budget, overrides};

// ---------------------------------------------------------------------------
// The product modules, compiled into this harness by path.
// ---------------------------------------------------------------------------

mod media_pipeline {
    pub use disc_library::media_pipeline::*;

    pub fn active_topology(accelerators: bool) -> compute::ComputeTopology {
        compute::ComputeTopology::discover(types::MemoryPolicy::Standard, accelerators)
    }

    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}-{tag}",
            std::process::id(),
            stamp.as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }
}

#[path = "../src/aacs.rs"]
mod aacs;
#[path = "../src/audio_mastering.rs"]
mod audio_mastering;
#[path = "support/bdmv_shim.rs"]
mod bdmv_reader;
#[path = "../src/css.rs"]
mod css;
#[path = "../src/disc.rs"]
mod disc;
#[path = "../src/disc_optical/mod.rs"]
mod disc_optical;
#[path = "../src/dvd_reader.rs"]
mod dvd_reader;
// Resolve children relative to the production module directory.
#[path = "../src"]
mod readers {
    pub mod legacy_footage;
}
use readers::legacy_footage;
#[path = "../src/footage.rs"]
mod footage;

// The shipped audio-routing half of the playback module: `src/playback.rs`
// includes this file verbatim behind these imports, and `footage` reaches
// `iso639_2` through it.
mod playback {
    use crate::disc::R;
    use serde_json::json;
    use std::{fs, path::Path};
    include!("../src/audio_route.rs");
}

#[path = "support/container_input.rs"]
mod container_input;

use audio_mastering::Soundtrack;
use footage::Clip;
use media_pipeline::types::MediaTags;

// ---------------------------------------------------------------------------
// The house work harness: a dedicated data folder and the installed binary.
// ---------------------------------------------------------------------------

struct Work(PathBuf);

impl Work {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "faster-than-realtime-e2e-{}-{stamp}-{label}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut settings = [""; 16];
        settings[9] = "true";
        fs::write(
            path.join("settings"),
            format!(
                "{}\nadv.serve_acp=true\nadv.serve_a2a=true",
                settings.join("\n")
            ),
        )
        .unwrap();
        // The product keeps data of its own outside this folder; give it
        // empty directories of its own so a run never reaches the data of
        // another run or of the machine.
        for dir in ["xdg-data/DiscLibrary", "xdg-config", "xdg-cache"] {
            fs::create_dir_all(path.join(dir)).unwrap();
        }
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("XDG_DATA_HOME", self.0.join("xdg-data"))
            .env("XDG_CONFIG_HOME", self.0.join("xdg-config"))
            .env("XDG_CACHE_HOME", self.0.join("xdg-cache"))
            .env("LIBVA_DRIVERS_PATH", "/nonexistent");
        command
    }
    fn run(&self, args: &[&str]) -> std::process::Output {
        self.command().args(args).output().unwrap()
    }
    fn cli(&self, name: &str, input: Value) -> Value {
        let flag = format!("--{}", name.replace('_', "-"));
        let output = self.run(&[&flag, &input.to_string()]);
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
    fn cli_fail(&self, name: &str, raw: &str) -> String {
        let flag = format!("--{}", name.replace('_', "-"));
        let output = self.run(&[&flag, raw]);
        assert!(
            !output.status.success(),
            "{name} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }
    fn settings_json(&self, args: &[&str]) -> Value {
        let output = self.run(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The served bridge.
// ---------------------------------------------------------------------------

struct Server {
    child: Child,
    addr: String,
    key: String,
}

impl Server {
    fn start(work: &Work) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut server = Self {
            child,
            addr,
            key: String::new(),
        };
        for path in ["mcp", "acp", "a2a"] {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), format!("http://{}/{path}", server.addr));
        }
        server.key = fs::read_to_string(work.file("server.key")).unwrap();
        server
    }
    fn rpc(&self, path: &str, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(stream, "POST /{path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", self.addr, self.key.trim(), body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }
    /// One tools/call over HTTP; returns the result envelope unchecked.
    fn call_raw(&self, name: &str, arguments: Value) -> Value {
        let envelope = self.rpc(
            "mcp",
            "tools/call",
            json!({"name":name,"arguments":arguments}),
        );
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }
    /// The JSON-text input spelling.
    fn tool(&self, name: &str, input: Value) -> Value {
        self.checked(name, self.call_raw(name, json!({"input": input.to_string()})))
    }
    /// The nested-object input spelling.
    fn tool_object(&self, name: &str, input: Value) -> Value {
        self.checked(name, self.call_raw(name, json!({"input": input})))
    }
    /// The direct-arguments spelling.
    fn tool_direct(&self, name: &str, arguments: Value) -> Value {
        self.checked(name, self.call_raw(name, arguments))
    }
    fn checked(&self, name: &str, result: Value) -> Value {
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }
    /// A refused call: the transport succeeds, the operation reports an error.
    fn tool_fail(&self, name: &str, input: Value) -> String {
        let result = self.call_raw(name, json!({"input": input.to_string()}));
        assert_eq!(result["isError"], true, "{name}: {result}");
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Real media, written and read by the product's own code.
// ---------------------------------------------------------------------------

/// A moving-gradient picture with a two-tone sound: real frames for the
/// recorder to time and real samples for it to keep in step.
fn synth_clip(
    width: usize,
    height: usize,
    frames: usize,
    fps: (u32, u32),
    sample_rate: u32,
    channels: usize,
    audio_frames: usize,
    phase: usize,
) -> Clip {
    let frames = (0..frames)
        .map(|index| {
            (0..height)
                .flat_map(|row| {
                    (0..width).flat_map(move |col| {
                        let x = (col + index * 3 + phase) % 256;
                        let y = (row + index) % 256;
                        let value = ((x * 7 + y * 13) % 256) as u8;
                        [value, value, value]
                    })
                })
                .collect()
        })
        .collect();
    let samples = (0..audio_frames)
        .flat_map(|index| {
            (0..channels).map(move |channel| {
                let t = index as f32 / sample_rate as f32;
                (t * 440.0 * (channel as f32 + 1.0) * std::f32::consts::TAU).sin() * 0.25
            })
        })
        .collect();
    Clip {
        width,
        height,
        fps,
        frames,
        audio: vec![Soundtrack::new(sample_rate, channels, samples)],
    }
}

/// A real MP4 source: H.264 picture plus AAC sound, written by the product's
/// own footage writer.
fn source_movie(work: &Work, name: &str, frames: usize) -> PathBuf {
    let path = work.file(name);
    let clip = synth_clip(
        64,
        32,
        frames,
        (25, 1),
        48_000,
        2,
        frames * 48_000 / 25,
        0,
    );
    footage::write(&path, &clip, 600).unwrap();
    path
}

/// A real Matroska source: H.264 picture plus float PCM, written by the
/// shipped container writer.
fn matroska_source(work: &Work, name: &str, frames: usize) -> PathBuf {
    let path = work.file(name);
    let clip = synth_clip(
        64,
        32,
        frames,
        (25, 1),
        48_000,
        2,
        frames * 48_000 / 25,
        5,
    );
    container_input::write(&path, &clip, 400, &MediaTags::default()).unwrap();
    path
}

/// The boxes of a file, in the order the container holds them.
fn boxes(bytes: &[u8]) -> Vec<(String, &[u8])> {
    let mut found = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let mut size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).into_owned();
        let mut header = 8usize;
        if size == 1 {
            if pos + 16 > bytes.len() {
                break;
            }
            size = u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap()) as usize;
            header = 16;
        }
        if size < header || pos + size > bytes.len() {
            break;
        }
        found.push((kind, &bytes[pos + header..pos + size]));
        pos += size;
    }
    found
}

/// The duration the MP4 container itself declares, in milliseconds.
///
/// This is the file's own statement about its length, read from the movie
/// header rather than measured by the clock that recorded it.
fn container_duration_ms(path: &Path) -> u64 {
    let bytes = fs::read(path).unwrap();
    let moov = boxes(&bytes)
        .into_iter()
        .find(|(kind, _)| kind == "moov")
        .expect("the file carries no movie box")
        .1;
    let header = boxes(moov)
        .into_iter()
        .find(|(kind, _)| kind == "mvhd")
        .expect("the movie box carries no movie header")
        .1;
    assert!(header.len() >= 20, "the movie header is too short to read");
    let version = header[0];
    let (timescale, duration) = if version == 1 {
        (
            u32::from_be_bytes(header[20..24].try_into().unwrap()) as u64,
            u64::from_be_bytes(header[24..32].try_into().unwrap()),
        )
    } else {
        (
            u32::from_be_bytes(header[12..16].try_into().unwrap()) as u64,
            u32::from_be_bytes(header[16..20].try_into().unwrap()) as u64,
        )
    };
    assert!(timescale > 0, "the movie header names no time scale");
    duration * 1000 / timescale
}

/// The product's own audit of a finished file: it must find no watermark,
/// no geodata, no encoder string and no creation stamp.
fn assert_clean_output(work: &Work, path: &Path) {
    let output = work.run(&["--output-audit", path.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "the audit of {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    let findings = receipt["findings"].as_array().cloned().unwrap_or_default();
    assert!(
        findings.is_empty(),
        "the recorded file carries findings: {findings:?}"
    );
    assert_eq!(receipt["clean"], true, "{receipt}");
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

#[test]
fn a_capture_that_runs_faster_than_real_time_keeps_the_duration_of_the_source() {
    let work = Work::new("faster");
    let source = source_movie(&work, "source.mp4", 50);
    let output = work.file("recorded.mp4");
    let source_duration = container_duration_ms(&source);
    assert!(
        (1900..=2100).contains(&source_duration),
        "the source runs {source_duration} ms, not the two seconds it holds"
    );

    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 4.0}),
    );

    // The source is two seconds of picture. The recording carries all of it.
    assert_eq!(result["frames"], 50, "{result}");
    assert_eq!(result["source_duration_ms"], 2000, "{result}");
    assert_eq!(result["recorded_duration_ms"], 2000, "{result}");
    assert_eq!(result["audio_tracks"], 1, "{result}");
    assert_eq!(result["frame_rate"], "25/1", "{result}");

    // The file itself says how long it is, and it says two seconds: the
    // timestamps follow the source and not the length of the session.
    let duration = container_duration_ms(&output);
    assert!(
        (1950..=2050).contains(&duration),
        "the recorded file runs {duration} ms, not the {source_duration} ms of the source"
    );
    assert_clean_output(&work, &output);

    // The session took a fraction of the time the source plays.
    let wall = result["wall_time_ms"].as_u64().unwrap();
    assert!(
        wall < 1000,
        "the recording took {wall} ms, which is not faster than real time"
    );
    let achieved = result["achieved_multiplier"].as_f64().unwrap();
    assert!(
        achieved > 2.0,
        "the recording reached {achieved} times real time, which is not faster than real time"
    );
    let measured = 2000.0 / wall as f64;
    assert!(
        (measured - achieved).abs() < 0.05,
        "the reported rate {achieved} does not match the measured {measured}"
    );

    // The product's own reader finds the picture and the sound of the source
    // in the recorded file.
    let source_clip = footage::read(&source).unwrap();
    let clip = footage::read(&output).unwrap();
    assert_eq!(clip.frames.len(), 50, "the recording lost picture");
    let rate = |fps: (u32, u32)| f64::from(fps.0) / f64::from(fps.1);
    assert!(
        (rate(clip.fps) - rate(source_clip.fps)).abs() < 0.001,
        "the recording changed the frame rate: {} against {}",
        rate(clip.fps),
        rate(source_clip.fps)
    );
    let sound = &clip.audio[0];
    let sound_ms = sound.frames() as u64 * 1000 / u64::from(sound.sample_rate);
    assert!(
        (1900..=2200).contains(&sound_ms),
        "the recorded sound runs {sound_ms} ms, out of step with the picture"
    );
}

#[test]
fn a_capture_beyond_four_times_real_time_keeps_the_duration_of_the_source() {
    let work = Work::new("beyond");
    let source = source_movie(&work, "source.mp4", 50);
    let output = work.file("recorded.mp4");
    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 16.0}),
    );
    assert_eq!(result["frames"], 50, "{result}");
    assert_eq!(result["speed_multiplier"], 16.0, "{result}");
    assert_eq!(result["recorded_duration_ms"], 2000, "{result}");
    let wall = result["wall_time_ms"].as_u64().unwrap();
    assert!(
        wall < 800,
        "the recording took {wall} ms at sixteen times real time"
    );
    let achieved = result["achieved_multiplier"].as_f64().unwrap();
    assert!(
        achieved > 4.0,
        "the recording reached {achieved} times real time, which is not beyond four"
    );
    // The file still carries the length of the source, not the length of the
    // session that recorded it.
    let duration = container_duration_ms(&output);
    assert!(
        (1950..=2050).contains(&duration),
        "the recorded file runs {duration} ms, not the two seconds of the source"
    );
    assert_clean_output(&work, &output);
}

#[test]
fn a_capture_at_real_time_still_takes_the_time_the_source_plays() {
    let work = Work::new("realtime");
    let source = source_movie(&work, "source.mp4", 50);
    let output = work.file("recorded.mp4");
    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 1.0}),
    );
    assert_eq!(result["frames"], 50, "{result}");
    assert_eq!(result["recorded_duration_ms"], 2000, "{result}");
    assert_eq!(result["speed_multiplier"], 1.0, "{result}");
    let wall = result["wall_time_ms"].as_u64().unwrap();
    assert!(
        (1900..=2600).contains(&wall),
        "the recording took {wall} ms, which is not the two seconds of the source"
    );
    let achieved = result["achieved_multiplier"].as_f64().unwrap();
    assert!(
        (0.7..=1.2).contains(&achieved),
        "the recording reached {achieved} times real time"
    );
    let duration = container_duration_ms(&output);
    assert!(
        (1950..=2050).contains(&duration),
        "the recorded file runs {duration} ms, not the two seconds of the source"
    );
    let clip = footage::read(&output).unwrap();
    assert_eq!(clip.frames.len(), 50, "the recording lost picture");
}

#[test]
fn a_recording_writes_the_container_the_output_names() {
    let work = Work::new("container");
    let source = matroska_source(&work, "source.mkv", 25);
    let output = work.file("recorded.mkv");
    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 2.0}),
    );
    assert_eq!(result["frames"], 25, "{result}");
    assert_eq!(result["recorded_duration_ms"], 1000, "{result}");
    assert!(output.exists(), "the recording wrote no Matroska file");
    let bytes = fs::read(&output).unwrap();
    assert!(
        bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]),
        "the recording is not a Matroska file"
    );
    let clip = footage::read(&output).unwrap();
    assert_eq!(clip.frames.len(), 25, "the recording lost picture");
    assert_clean_output(&work, &output);
}

#[test]
fn the_saved_pace_is_runtime_configurable() {
    let work = Work::new("setting");
    let source = source_movie(&work, "source.mp4", 50);
    let output = work.file("recorded.mp4");

    // The saved setting names the pace, and the operation reads it.
    let set = work.run(&["--settings-set", "capture.speed_multiplier=4"]);
    assert!(
        set.status.success(),
        "the setting was not saved: {}",
        String::from_utf8_lossy(&set.stderr)
    );
    let described = work.settings_json(&["--settings-get", "capture.speed_multiplier"]);
    assert_eq!(
        described["value"].as_f64(),
        Some(4.0),
        "the setting did not hold the pace: {described}"
    );

    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output}),
    );
    assert_eq!(result["speed_multiplier"], 4.0, "{result}");
    assert_eq!(result["recorded_duration_ms"], 2000, "{result}");
    let wall = result["wall_time_ms"].as_u64().unwrap();
    assert!(
        wall < 1000,
        "the recording took {wall} ms, so the saved pace did not reach it"
    );
    let duration = container_duration_ms(&output);
    assert!(
        (1950..=2050).contains(&duration),
        "the recorded file runs {duration} ms, not the two seconds of the source"
    );
}

#[test]
fn the_served_bridge_publishes_and_runs_the_recording_operation() {
    let work = Work::new("bridge");
    let source = source_movie(&work, "source.mp4", 50);
    let server = Server::start(&work);

    let catalog = server.rpc("mcp", "tools/list", json!({}));
    let tools = catalog["result"]["tools"].as_array().unwrap();
    let entry = tools
        .iter()
        .find(|tool| tool["name"] == "faster_than_realtime")
        .unwrap_or_else(|| panic!("the served catalog does not publish the recording operation"));
    let schema = &entry["inputSchema"];
    assert_eq!(schema["additionalProperties"], false, "{schema}");
    let properties = schema["properties"].as_object().unwrap();
    for field in [
        "source",
        "output",
        "speed_multiplier",
        "bitrate_kbps",
        "overwrite",
    ] {
        assert!(
            properties.contains_key(field),
            "the published schema does not carry {field}: {schema}"
        );
    }
    assert_eq!(
        properties["speed_multiplier"]["type"], "number",
        "the published schema does not type the pace: {schema}"
    );
    assert_eq!(
        properties["bitrate_kbps"]["type"], "integer",
        "the published schema does not type the bitrate: {schema}"
    );
    assert_eq!(
        properties["overwrite"]["type"], "boolean",
        "the published schema does not type the overwrite flag: {schema}"
    );
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(direct["additionalProperties"], false, "{direct}");
    for field in [
        "source",
        "output",
        "speed_multiplier",
        "bitrate_kbps",
        "overwrite",
    ] {
        assert_eq!(
            direct["properties"][field], properties[field],
            "the direct contract and the published schema disagree about {field}"
        );
    }

    // The three input spellings all reach the recorder.
    for (name, output) in [
        ("text", work.file("text.mp4")),
        ("object", work.file("object.mp4")),
        ("direct", work.file("direct.mp4")),
    ] {
        let request = json!({"source": source, "output": output, "speed_multiplier": 4.0});
        let receipt = match name {
            "text" => server.tool("faster_than_realtime", request),
            "object" => server.tool_object("faster_than_realtime", request),
            _ => server.tool_direct("faster_than_realtime", request),
        };
        assert_eq!(receipt["frames"], 50, "{name}: {receipt}");
        assert_eq!(receipt["recorded_duration_ms"], 2000, "{name}: {receipt}");
        assert!(
            receipt["wall_time_ms"].as_u64().unwrap() < 1000,
            "{name}: the recording took as long as the source plays"
        );
        let duration = container_duration_ms(&output);
        assert!(
            (1950..=2050).contains(&duration),
            "{name}: the recorded file runs {duration} ms, not the two seconds of the source"
        );
    }

    let refused = server.tool_fail(
        "faster_than_realtime",
        json!({"source": source, "output": work.file("refused.mp4"), "speed_multiplier": 0.0}),
    );
    assert!(
        refused.to_lowercase().contains("above zero"),
        "the bridge did not refuse a pace of zero: {refused}"
    );
}

#[test]
fn the_agent_surfaces_run_the_recording_operation() {
    let work = Work::new("agents");
    let source = source_movie(&work, "source.mp4", 25);
    let server = Server::start(&work);

    let session = server.rpc("acp", "session/new", json!({}));
    let id = session["result"]["sessionId"].as_str().unwrap();
    let output = work.file("acp.mp4");
    let text = json!({
        "operation": "faster_than_realtime",
        "arguments": {"source": source, "output": output, "speed_multiplier": 4.0}
    })
    .to_string();
    let reply = server.rpc(
        "acp",
        "session/prompt",
        json!({"sessionId":id,"prompt":[{"type":"text","text":text}]}),
    );
    assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
    let receipt: Value =
        serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["frames"], 25, "{receipt}");
    assert_eq!(receipt["recorded_duration_ms"], 1000, "{receipt}");

    let output = work.file("a2a.mp4");
    let task = server.rpc(
        "a2a",
        "message/send",
        json!({"message":{
            "kind":"message","role":"user","messageId":"recording",
            "parts":[{"kind":"text","text":json!({
                "operation":"faster_than_realtime",
                "arguments":{"source":source,"output":output,"speed_multiplier":4.0}
            }).to_string()}]
        }}),
    );
    assert_eq!(task["result"]["status"]["state"], "completed", "{task}");
    let retrieved = server.rpc("a2a", "tasks/get", json!({"id":task["result"]["id"]}));
    let result = &retrieved["result"]["artifacts"][0]["parts"][0]["text"];
    let receipt: Value = serde_json::from_str(result.as_str().unwrap()).unwrap();
    assert_eq!(receipt["frames"], 25, "{receipt}");
    assert_eq!(receipt["recorded_duration_ms"], 1000, "{receipt}");
}

#[test]
fn a_pace_that_names_no_rate_is_refused() {
    let work = Work::new("refuse");
    let source = source_movie(&work, "source.mp4", 10);
    let output = work.file("recorded.mp4");
    for pace in [0.0, -1.0] {
        let message = work.cli_fail(
            "faster_than_realtime",
            &json!({"source": source, "output": output, "speed_multiplier": pace}).to_string(),
        );
        assert!(
            message.to_lowercase().contains("above zero"),
            "a pace of {pace} was accepted: {message}"
        );
    }
    assert!(
        !output.exists(),
        "the recording wrote a file for a pace that names no rate"
    );
}

#[test]
fn a_recording_refuses_to_replace_a_file_unless_it_is_told_to() {
    let work = Work::new("overwrite");
    let source = source_movie(&work, "source.mp4", 10);
    let output = work.file("recorded.mp4");
    work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 4.0}),
    );
    assert!(output.exists());

    let message = work.cli_fail(
        "faster_than_realtime",
        &json!({"source": source, "output": output, "speed_multiplier": 4.0}).to_string(),
    );
    assert!(
        message.to_lowercase().contains("already exists"),
        "the recording replaced a file without being asked to: {message}"
    );

    let result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": output, "speed_multiplier": 4.0, "overwrite": true}),
    );
    assert_eq!(result["frames"], 10, "{result}");
}

#[test]
fn failed_overwrite_never_deletes_an_existing_output_or_the_source() {
    let work = Work::new("safe-overwrite");
    let source = source_movie(&work, "source.mp4", 10);
    let source_bytes = fs::read(&source).unwrap();
    let existing = work.file("existing.mp4");
    let sentinel = b"existing-recording-must-stay-intact";
    fs::write(&existing, sentinel).unwrap();

    // Missing source with overwrite=true must fail without removing the existing output.
    let missing = work.file("missing.mp4");
    let err = work.cli_fail(
        "faster_than_realtime",
        &json!({
            "source": missing,
            "output": existing,
            "speed_multiplier": 4.0,
            "overwrite": true
        })
        .to_string(),
    );
    assert!(
        err.to_lowercase().contains("does not exist"),
        "expected missing-source refusal, got: {err}"
    );
    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "failed overwrite deleted or modified the existing output"
    );

    // Output equal to source (directly and via a `.` path alias) with overwrite=true
    // must fail without touching the source.
    for target in [source.clone(), work.0.join(".").join("source.mp4")] {
        let err = work.cli_fail(
            "faster_than_realtime",
            &json!({
                "source": source,
                "output": target,
                "speed_multiplier": 4.0,
                "overwrite": true
            })
            .to_string(),
        );
        assert!(
            err.to_lowercase().contains("same file"),
            "expected same-file refusal, got: {err}"
        );
        assert_eq!(
            fs::read(&source).unwrap(),
            source_bytes,
            "failed overwrite targeting the source deleted or modified the source"
        );
    }

    // Corrupt source with overwrite=true must fail without removing the existing output.
    let corrupt = work.file("corrupt.mp4");
    fs::write(&corrupt, b"not valid media").unwrap();
    let _ = work.cli_fail(
        "faster_than_realtime",
        &json!({
            "source": corrupt,
            "output": existing,
            "speed_multiplier": 4.0,
            "overwrite": true
        })
        .to_string(),
    );
    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "corrupt source with overwrite=true deleted the existing output"
    );

    // Unsupported container extension with overwrite=true must leave the existing file intact.
    let existing_bin = work.file("existing.bin");
    fs::write(&existing_bin, sentinel).unwrap();
    let _ = work.cli_fail(
        "faster_than_realtime",
        &json!({
            "source": source,
            "output": existing_bin,
            "speed_multiplier": 4.0,
            "overwrite": true
        })
        .to_string(),
    );
    assert_eq!(
        fs::read(&existing_bin).unwrap(),
        sentinel,
        "unsupported container with overwrite=true deleted the existing file"
    );
}

#[test]
fn multi_track_recording_preserves_every_soundtrack_and_reports_written_count() {
    let work = Work::new("multitrack");
    let frames = 25usize;
    let sample_rate = 48_000u32;
    let channels = 2usize;
    let audio_frames = frames * sample_rate as usize / 25;
    let mut clip = synth_clip(64, 32, frames, (25, 1), sample_rate, channels, audio_frames, 3);
    clip.audio[0].name = "Main".into();
    clip.audio[0].language = *b"eng";

    let make_track = |name: &str, lang: [u8; 3], freq_hz: f32| {
        let samples = (0..audio_frames)
            .flat_map(|index| {
                (0..channels).map(move |channel| {
                    let t = index as f32 / sample_rate as f32;
                    (t * freq_hz * (channel as f32 + 1.0) * std::f32::consts::TAU).sin() * 0.2
                })
            })
            .collect();
        let mut track = Soundtrack::new(sample_rate, channels, samples);
        track.name = name.into();
        track.language = lang;
        track
    };
    clip.audio.push(make_track("French", *b"fra", 660.0));
    clip.audio.push(make_track("Commentary", *b"spa", 880.0));

    let source = work.file("multitrack-source.mp4");
    footage::write(&source, &clip, 600).unwrap();

    // MP4 carries every soundtrack and reports the exact written track count.
    let mp4_out = work.file("multitrack-recorded.mp4");
    let mp4_result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": mp4_out, "speed_multiplier": 4.0}),
    );
    assert_eq!(mp4_result["audio_tracks"], 3, "{mp4_result}");
    let tracks = media_pipeline::mp4::read_tracks(&mp4_out).unwrap();
    let sound_tracks: Vec<_> = tracks
        .iter()
        .filter(|track| &track.handler == b"soun")
        .collect();
    assert_eq!(
        sound_tracks.len(),
        3,
        "MP4 output dropped soundtracks: {:?}",
        sound_tracks.iter().map(|t| &t.name).collect::<Vec<_>>()
    );
    assert_eq!(
        sound_tracks
            .iter()
            .map(|t| (t.name.as_str(), t.language))
            .collect::<Vec<_>>(),
        vec![
            ("Main", *b"eng"),
            ("French", *b"fra"),
            ("Commentary", *b"spa"),
        ]
    );
    let reopened = footage::read(&mp4_out).unwrap();
    assert_eq!(reopened.audio.len(), 3, "reopened MP4 lost soundtracks");
    assert_clean_output(&work, &mp4_out);

    // Matroska carries every soundtrack and reports the exact written track count.
    let mkv_out = work.file("multitrack-recorded.mkv");
    let mkv_result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": mkv_out, "speed_multiplier": 4.0}),
    );
    assert_eq!(mkv_result["audio_tracks"], 3, "{mkv_result}");
    let reopened_mkv = footage::read(&mkv_out).unwrap();
    assert_eq!(
        reopened_mkv.audio.len(),
        3,
        "reopened MKV lost soundtracks"
    );
    assert_clean_output(&work, &mkv_out);

    // FLV only supports a single audio stream, so the response reports the actual
    // written track count (1) rather than over-reporting dropped source tracks.
    let flv_out = work.file("multitrack-recorded.flv");
    let flv_result = work.cli(
        "faster_than_realtime",
        json!({"source": source, "output": flv_out, "speed_multiplier": 4.0}),
    );
    assert_eq!(flv_result["audio_tracks"], 1, "{flv_result}");
}
