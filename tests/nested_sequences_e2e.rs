//! Nested sequences through CLI and MCP on real media: a sequence placed
//! inside another one keeps its timing, carries its sound, and renders
//! through the export and the preview.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// The product modules, compiled into this harness by path.
// ---------------------------------------------------------------------------

use disc_library::{hevc_av1, memory_budget, overrides};

mod media_pipeline {
    pub use disc_library::media_pipeline::*;

    pub fn active_topology(accelerators: bool) -> compute::ComputeTopology {
        compute::ComputeTopology::discover(types::MemoryPolicy::Standard, accelerators)
    }

    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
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
#[path = "../src"]
mod readers {
    pub mod legacy_footage;
}
use readers::legacy_footage;
#[path = "../src/footage.rs"]
mod footage;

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

/// The picture of one flat brightness, written by the product's own writer:
/// two seconds of a dark frame and two seconds of a bright one.
fn flat_movie(work: &Work, name: &str, level: u8) -> PathBuf {
    let path = work.file(name);
    let frames = (0..50)
        .map(|_| vec![level; 64 * 32 * 3])
        .collect::<Vec<Vec<u8>>>();
    let clip = Clip {
        width: 64,
        height: 32,
        fps: (25, 1),
        frames,
        audio: vec![],
    };
    footage::write(&path, &clip, 600).unwrap();
    path
}

/// A real tone in a real wave file: the sound a nested sequence carries.
fn tone(work: &Work, name: &str) -> PathBuf {
    let path = work.file(name);
    let rate = 48_000u32;
    let samples = (0..96_000)
        .map(|index| {
            let t = index as f32 / rate as f32;
            (t * 440.0 * std::f32::consts::TAU).sin() * 0.25
        })
        .collect::<Vec<f32>>();
    let track = Soundtrack::new(rate, 1, samples);
    crate::audio_mastering::write_wave(&path, &track, crate::audio_mastering::WaveFormat::Float32)
        .unwrap();
    path
}

/// The cut of the sequence that is placed inside the other one: a picture
/// on its own reel and a sound on another.
const INNER: &str = "TITLE: Inner\n\
FCM: NON-DROP FRAME\n\
\n\
001  REEL03   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n\
002  REEL02   AA    C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";

/// The cut that holds the other one.
const ROOT: &str = "TITLE: Root\n\
FCM: NON-DROP FRAME\n\
\n\
001  REEL01   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";

/// The cut that holds itself, which no library may accept.
const CIRCLE: &str = "TITLE: Circle\n\
FCM: NON-DROP FRAME\n\
\n\
001  REEL01   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n\
* SEQUENCE: Circle\n";

/// The request that renders the nested cut.
fn request(
    picture: &Path,
    bright: &Path,
    sound: &Path,
    output: &Path,
    preview: &Path,
) -> Value {
    json!({
        "source_path": picture,
        "output": output,
        "preview": preview,
        "fps": 25,
        "denominator": 1,
        "root": "Root",
        "sequences": {"Root": ROOT, "Inner": INNER},
        "placements": [{"parent": "Root", "track": 0, "sequence": "Inner", "at": 2.0}],
        "sources": {
            "REEL01": picture,
            "REEL02": sound,
            "REEL03": bright,
        },
        "bitrate_kbps": 600,
    })
}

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
            "nested-sequences-e2e-{}-{stamp}-{label}",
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
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0);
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

    /// One tools/call over HTTP; returns the result envelope unchecked.
    fn call_raw(&self, name: &str, arguments: Value) -> Value {
        let envelope = self.rpc(
            "mcp",
            "tools/call",
            json!({"name":name,"arguments":arguments}),
        );
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope
    }

    /// One tools/call whose content must not be an error.
    fn tool_direct(&self, name: &str, arguments: Value) -> Value {
        let envelope = self.call_raw(name, arguments);
        let content = &envelope["result"]["content"];
        let text = content
            .as_array()
            .and_then(|items| items.first())
            .and_then(|item| item["text"].as_str())
            .unwrap_or_default();
        assert!(!text.is_empty(), "{name}: {envelope}");
        assert!(!text.contains("\"isError\":true"), "{name}: {text}");
        serde_json::from_str(text).unwrap()
    }

    fn rpc(&self, path: &str, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let request = format!(
            "POST /{path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
             Authorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.addr,
            self.key,
            body.len(),
            body
        );
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let text = String::from_utf8_lossy(&response).into_owned();
        let start = text.find('{').expect("a JSON body");
        serde_json::from_str(&text[start..]).unwrap()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The proof that a nested sequence renders through the export.
// ---------------------------------------------------------------------------

#[test]
fn a_nested_sequence_renders_through_the_export_on_real_media() {
    let work = Work::new("export");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");
    let output = work.file("nested.mp4");
    let preview = work.file("nested.png");

    let receipt = work.cli(
        "nested_sequences",
        request(&dark, &bright, &sound, &output, &preview),
    );

    // The receipt names the cut it resolved.
    assert_eq!(receipt["sequences"], json!(["Inner", "Root"]));
    assert_eq!(receipt["instances"], json!(1));
    assert_eq!(receipt["clips"], json!(2));
    assert_eq!(receipt["frames"], json!(100), "the nested cut is four seconds: {receipt}");
    assert_eq!(receipt["audio_tracks"], json!(1), "the sound of the nested sequence: {receipt}");
    assert_eq!(receipt["output"], json!(output.to_string_lossy().as_ref()));

    // The export carries the picture of the root and then the picture of the
    // sequence placed inside it.
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.frames.len(), 100);
    let mean = |frame: &Vec<u8>| -> f64 {
        frame.iter().map(|value| *value as f64).sum::<f64>() / frame.len() as f64
    };
    let dark_mean = mean(&rendered.frames[10]);
    let bright_mean = mean(&rendered.frames[90]);
    assert!(dark_mean < 100.0, "the root keeps its own picture: {dark_mean}");
    assert!(bright_mean > 150.0, "the nested picture is placed inside it: {bright_mean}");

    // The sound of the nested sequence is carried and lands where the
    // sequence sits.
    assert_eq!(rendered.audio.len(), 1, "{receipt}");
    let samples = &rendered.audio[0].samples;
    assert!(samples.len() >= 190_000, "the carried sound is two seconds");
    let energy = |from: usize, to: usize| -> f32 {
        samples[from..to].iter().map(|s| s.abs()).sum()
    };
    assert!(energy(0, 40_000) < 1.0, "the root carries no sound of its own");
    assert!(energy(120_000, 180_000) > 1.0, "the nested sound is carried");

    // The preview shows the first frame of the resolved cut.
    let png = fs::read(&preview).unwrap();
    assert_eq!(&png[1..4], b"PNG", "the preview is a picture");
    let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    assert_eq!((width, height), (64, 32), "the preview holds the cut's picture");
}

// ---------------------------------------------------------------------------
// The proof that every instance follows the change of its source.
// ---------------------------------------------------------------------------

#[test]
fn every_instance_of_a_nested_sequence_follows_the_change_of_its_source() {
    let work = Work::new("update");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");
    let output = work.file("updated.mp4");
    let preview = work.file("updated.png");

    let mut request = request(&dark, &bright, &sound, &output, &preview);
    // The same sequence placed twice, and then a change of its source.
    request["placements"] = json!([
        {"parent": "Root", "track": 0, "sequence": "Inner", "at": 2.0},
        {"parent": "Root", "track": 0, "sequence": "Inner", "at": 3.0},
    ]);
    request["changes"] = json!({
        "Inner": "TITLE: Inner\nFCM: NON-DROP FRAME\n\n\
                  001  REEL03   V     C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n\
                  002  REEL02   AA    C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n",
    });
    let receipt = work.cli("nested_sequences", request);

    assert_eq!(receipt["instances"], json!(2));
    let updated = receipt["updated"].as_array().expect("the change is reported");
    assert_eq!(updated.len(), 1, "{receipt}");
    assert_eq!(updated[0]["sequence"], json!("Inner"));
    let touched = updated[0]["instances"].as_array().expect("the touched instances");
    assert_eq!(touched.len(), 2, "both instances follow the change: {receipt}");
    assert_eq!(touched[0]["parent"], json!("Root"));

    // The changed source is one second long now: both instances follow.
    assert_eq!(receipt["frames"], json!(100), "two seconds and two one-second instances: {receipt}");
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.frames.len(), 100);
}

// ---------------------------------------------------------------------------
// The proof that a circle is refused.
// ---------------------------------------------------------------------------

#[test]
fn a_circular_nesting_is_refused() {
    let work = Work::new("circle");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let output = work.file("circle.mp4");
    let error = work.cli_fail(
        "nested_sequences",
        &json!({
            "source_path": dark,
            "output": output,
            "fps": 25,
            "denominator": 1,
            "root": "Circle",
            "sequences": {"Circle": CIRCLE},
            "placements": [],
            "sources": {"REEL01": dark},
        })
        .to_string(),
    );
    assert!(error.contains("circle"), "the circle is named: {error}");
    assert!(!output.exists(), "the refused cut wrote nothing");
}

// ---------------------------------------------------------------------------
// The proof that the served bridge renders the nested cut too.
// ---------------------------------------------------------------------------

#[test]
fn the_served_bridge_renders_the_nested_cut_on_real_media() {
    let work = Work::new("bridge");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");
    let output = work.file("served.mp4");
    let preview = work.file("served.png");

    let server = Server::start(&work);
    let receipt = server.tool_direct(
        "nested_sequences",
        request(&dark, &bright, &sound, &output, &preview),
    );
    assert_eq!(receipt["instances"], json!(1));
    assert_eq!(receipt["frames"], json!(100), "{receipt}");
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.frames.len(), 100);
    assert!(output.exists());
    assert!(preview.exists());
}

// ---------------------------------------------------------------------------
// The proof that the runtime settings carry the nested cut.
// ---------------------------------------------------------------------------

#[test]
fn the_runtime_settings_carry_the_nested_cut() {
    let work = Work::new("settings");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");
    let output = work.file("settings.mp4");
    let preview = work.file("settings.png");

    // The switch is a saved setting that the operation reads at runtime.
    let set = work.settings_json(&["--settings-set", "nested_sequences.mix_audio=false"]);
    assert_eq!(set["key"], json!("nested_sequences.mix_audio"));
    assert_eq!(set["value"], json!(false));
    let got = work.settings_json(&["--settings-get", "nested_sequences.mix_audio"]);
    assert_eq!(got["value"], json!(false));

    let receipt = work.cli(
        "nested_sequences",
        request(&dark, &bright, &sound, &output, &preview),
    );
    assert_eq!(receipt["audio_tracks"], json!(0), "the sound stays behind: {receipt}");
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.audio.len(), 0, "{receipt}");

    // The request outranks the saved setting.
    let second = work.file("explicit.mp4");
    let mut request = request(&dark, &bright, &sound, &second, &preview);
    request["mix_audio"] = json!(true);
    let receipt = work.cli("nested_sequences", request);
    assert_eq!(receipt["audio_tracks"], json!(1), "the request wins: {receipt}");
}

#[test]
fn root_audio_track_and_nested_audio_mix_on_real_media() {
    let work = Work::new("root-audio-mix");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let root_tone = tone(&work, "root_tone.wav");
    let inner_tone = tone(&work, "inner_tone.wav");
    let output_both = work.file("both.mp4");
    let output_root_only = work.file("root_only.mp4");

    let root_with_audio = "TITLE: Root\nFCM: NON-DROP FRAME\n\n\
        001  REEL01   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n\
        002  REEL04   AA    C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";

    // Both Root's own audio (0..2s) and Inner's carried audio (2..4s) must be heard.
    let receipt_both = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": output_both,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_with_audio, "Inner": INNER},
            "placements": [{"parent": "Root", "track": 0, "sequence": "Inner", "at": 2.0}],
            "sources": {
                "REEL01": dark,
                "REEL02": inner_tone,
                "REEL03": bright,
                "REEL04": root_tone,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(receipt_both["audio_tracks"], json!(1), "{receipt_both}");
    let rendered_both = footage::read(&output_both).unwrap();
    let samples = &rendered_both.audio[0].samples;
    let energy = |slice: &[f32]| -> f32 { slice.iter().map(|s| s.abs()).sum() };
    assert!(
        energy(&samples[10_000..70_000]) > 1.0,
        "root audio track must not be dropped"
    );
    assert!(
        energy(&samples[120_000..180_000]) > 1.0,
        "nested sequence audio must also be mixed"
    );

    // With mix_audio=false, Root's own audio stays while Inner's audio is omitted.
    let receipt_root = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": output_root_only,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "mix_audio": false,
            "sequences": {"Root": root_with_audio, "Inner": INNER},
            "placements": [{"parent": "Root", "track": 0, "sequence": "Inner", "at": 2.0}],
            "sources": {
                "REEL01": dark,
                "REEL02": inner_tone,
                "REEL03": bright,
                "REEL04": root_tone,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(receipt_root["audio_tracks"], json!(1), "{receipt_root}");
    let rendered_root = footage::read(&output_root_only).unwrap();
    let root_samples = &rendered_root.audio[0].samples;
    assert!(
        energy(&root_samples[10_000..70_000]) > 1.0,
        "root audio track stays when mix_audio=false"
    );
    let tail_start = 120_000.min(root_samples.len());
    assert!(
        energy(&root_samples[tail_start..]) < 1.0,
        "nested audio stays behind when mix_audio=false"
    );
}

#[test]
fn t_prefixed_edl_path_omitted_placements_array_sources_and_dissolve_work_on_real_media() {
    let work = Work::new("wiring-e2e");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");

    // 1. EDL files whose relative paths start with 'T' (previously misclassified as inline EDL)
    //    and Root already references Inner via * SEQUENCE: Inner with NO placements array,
    //    using array-form sources and omitting source/source_path.
    let root_with_seq = "TITLE: Root\nFCM: NON-DROP FRAME\n\n\
        001  REEL01   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n\
        002  INNER    V     C      01:00:00:00 01:00:02:00 00:00:02:00 00:00:04:00\n\
        * SEQUENCE: Inner\n";
    fs::write(work.file("TimelineRoot.edl"), root_with_seq).unwrap();
    fs::write(work.file("TimelineInner.edl"), INNER).unwrap();
    let output_no_placements = work.file("from_edl_files.mp4");

    let receipt = work.cli(
        "nested_sequences",
        json!({
            "output": output_no_placements,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {
                "Root": "TimelineRoot.edl",
                "Inner": "TimelineInner.edl",
            },
            "sources": [
                {"reel": "REEL01", "path": dark},
                {"reel": "REEL02", "path": sound},
                {"reel": "REEL03", "path": bright},
            ],
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(receipt["instances"], json!(1), "{receipt}");
    assert_eq!(receipt["frames"], json!(100), "{receipt}");
    let rendered = footage::read(&output_no_placements).unwrap();
    assert_eq!(rendered.frames.len(), 100);

    // 2. Nested sequence placed with a 1-second dissolve transition ("D") overlapping Root.
    let output_dissolve = work.file("dissolve.mp4");
    let receipt_d = work.cli(
        "nested_sequences",
        json!({
            "source": dark,
            "output": output_dissolve,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": ROOT, "Inner": INNER},
            "placements": [{
                "parent": "Root",
                "track": 0,
                "sequence": "Inner",
                "at": 1.0,
                "transition": "D",
            }],
            "sources": [
                {"reel": "REEL01", "path": dark},
                {"reel": "REEL02", "path": sound},
                {"reel": "REEL03", "path": bright},
            ],
            "bitrate_kbps": 600,
        }),
    );
    // 2s root + 2s inner with 1s overlap = 3s = 75 frames.
    assert_eq!(receipt_d["frames"], json!(75), "{receipt_d}");
    let rendered_d = footage::read(&output_dissolve).unwrap();
    assert_eq!(rendered_d.frames.len(), 75);
    let mean = |frame: &Vec<u8>| -> f64 {
        frame.iter().map(|v| *v as f64).sum::<f64>() / frame.len() as f64
    };
    let start_mean = mean(&rendered_d.frames[5]);
    let mid_dissolve_mean = mean(&rendered_d.frames[37]);
    let end_mean = mean(&rendered_d.frames[65]);
    assert!(start_mean < 80.0, "before dissolve should be dark: {start_mean}");
    assert!(
        (80.0..170.0).contains(&mid_dissolve_mean),
        "mid-dissolve frame should blend dark and bright: {mid_dissolve_mean}"
    );
    assert!(end_mean > 160.0, "after dissolve should be bright: {end_mean}");
}

#[test]
fn invalid_preview_and_env_precedence_over_saved_defaults_are_enforced() {
    let work = Work::new("precedence-and-preview");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");

    // Invalid preview extension must fail BEFORE creating output MP4.
    let bad_output = work.file("should_not_exist.mp4");
    let bad_preview = work.file("bad.jpg");
    let err = work.cli_fail(
        "nested_sequences",
        &request(&dark, &bright, &sound, &bad_output, &bad_preview).to_string(),
    );
    assert!(err.contains("png"), "expected png refusal: {err}");
    assert!(
        !bad_output.exists(),
        "invalid preview must not leave an exported mp4 behind"
    );

    // Conflicting source and source_path must be refused.
    let conflict_out = work.file("conflict.mp4");
    let mut conflict_req = request(&dark, &bright, &sound, &conflict_out, &work.file("c.png"));
    conflict_req["source"] = json!(bright);
    let conflict_err = work.cli_fail("nested_sequences", &conflict_req.to_string());
    assert!(
        conflict_err.contains("Conflicting source"),
        "expected conflicting source error: {conflict_err}"
    );

    // Environment override must beat saved nested_sequences operation defaults.
    let _ = work.settings_json(&[
        "--settings-set",
        r#"nested_sequences={"fps":25,"denominator":1,"mix_audio":true}"#,
    ]);
    let env_out = work.file("env_override.mp4");
    let env_preview = work.file("env_override.png");
    let mut cmd = work.command();
    cmd.env("DISC_LIBRARY_NESTED_SEQUENCES_MIX_AUDIO", "false");
    let req_str = request(&dark, &bright, &sound, &env_out, &env_preview).to_string();
    let out = cmd.args(["--nested-sequences", &req_str]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let receipt: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        receipt["audio_tracks"],
        json!(0),
        "env var must beat saved operation default: {receipt}"
    );
}
