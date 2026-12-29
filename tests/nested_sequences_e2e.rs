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
#[path = "../src/color_scopes.rs"]
mod color_scopes;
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
fn request(picture: &Path, bright: &Path, sound: &Path, output: &Path, preview: &Path) -> Value {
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
    assert_eq!(
        receipt["frames"],
        json!(100),
        "the nested cut is four seconds: {receipt}"
    );
    assert_eq!(
        receipt["audio_tracks"],
        json!(1),
        "the sound of the nested sequence: {receipt}"
    );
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
    assert!(
        dark_mean < 100.0,
        "the root keeps its own picture: {dark_mean}"
    );
    assert!(
        bright_mean > 150.0,
        "the nested picture is placed inside it: {bright_mean}"
    );

    // The sound of the nested sequence is carried and lands where the
    // sequence sits.
    assert_eq!(rendered.audio.len(), 1, "{receipt}");
    let samples = &rendered.audio[0].samples;
    assert!(samples.len() >= 190_000, "the carried sound is two seconds");
    let energy =
        |from: usize, to: usize| -> f32 { samples[from..to].iter().map(|s| s.abs()).sum() };
    assert!(
        energy(0, 40_000) < 1.0,
        "the root carries no sound of its own"
    );
    assert!(
        energy(120_000, 180_000) > 1.0,
        "the nested sound is carried"
    );

    // The preview shows the first frame of the resolved cut.
    let png = fs::read(&preview).unwrap();
    assert_eq!(&png[1..4], b"PNG", "the preview is a picture");
    let width = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    assert_eq!(
        (width, height),
        (64, 32),
        "the preview holds the cut's picture"
    );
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
    let updated = receipt["updated"]
        .as_array()
        .expect("the change is reported");
    assert_eq!(updated.len(), 1, "{receipt}");
    assert_eq!(updated[0]["sequence"], json!("Inner"));
    let touched = updated[0]["instances"]
        .as_array()
        .expect("the touched instances");
    assert_eq!(
        touched.len(),
        2,
        "both instances follow the change: {receipt}"
    );
    assert_eq!(touched[0]["parent"], json!("Root"));
    assert_eq!(touched[0]["source_in"], json!(0.0), "{receipt}");
    assert_eq!(touched[0]["source_out"], json!(1.0), "{receipt}");
    assert_eq!(touched[0]["duration"], json!(1.0), "{receipt}");
    assert_eq!(touched[1]["source_in"], json!(0.0), "{receipt}");
    assert_eq!(touched[1]["source_out"], json!(1.0), "{receipt}");
    assert_eq!(touched[1]["duration"], json!(1.0), "{receipt}");

    // The changed source is one second long now: both instances follow.
    assert_eq!(
        receipt["frames"],
        json!(100),
        "two seconds and two one-second instances: {receipt}"
    );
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
    assert_eq!(
        receipt["audio_tracks"],
        json!(0),
        "the sound stays behind: {receipt}"
    );
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.audio.len(), 0, "{receipt}");

    // The request outranks the saved setting.
    let second = work.file("explicit.mp4");
    let mut request = request(&dark, &bright, &sound, &second, &preview);
    request["mix_audio"] = json!(true);
    let receipt = work.cli("nested_sequences", request);
    assert_eq!(
        receipt["audio_tracks"],
        json!(1),
        "the request wins: {receipt}"
    );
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
    assert!(
        start_mean < 80.0,
        "before dissolve should be dark: {start_mean}"
    );
    assert!(
        (80.0..170.0).contains(&mid_dissolve_mean),
        "mid-dissolve frame should blend dark and bright: {mid_dissolve_mean}"
    );
    assert!(
        end_mean > 160.0,
        "after dissolve should be bright: {end_mean}"
    );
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

#[test]
fn nested_placement_on_secondary_track_with_empty_first_track_renders_and_decodes_pixels() {
    let work = Work::new("secondary-track-empty-first");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let sound = tone(&work, "tone.wav");
    let output = work.file("track1_only.mp4");
    let preview = work.file("track1_only.png");

    let root_xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"Root\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Picture 1\" timebase=\"25/1\"></track>\n\
  <track kind=\"video\" name=\"Picture 2\" timebase=\"25/1\"></track>\n\
</timeline>\n";

    let receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": output,
            "preview": preview,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_xml, "Inner": INNER},
            "placements": [{"parent": "Root", "track": 1, "sequence": "Inner", "at": 0.0}],
            "sources": {
                "REEL01": dark,
                "REEL02": sound,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );

    assert_eq!(receipt["instances"], json!(1), "{receipt}");
    assert_eq!(receipt["clips"], json!(1), "{receipt}");
    assert_eq!(receipt["frames"], json!(50), "{receipt}");
    assert_eq!(receipt["audio_tracks"], json!(1), "{receipt}");

    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.frames.len(), 50);
    let mean = |frame: &Vec<u8>| -> f64 {
        frame.iter().map(|v| *v as f64).sum::<f64>() / frame.len() as f64
    };
    let first_mean = mean(&rendered.frames[5]);
    let last_mean = mean(&rendered.frames[45]);
    assert!(
        first_mean > 150.0 && last_mean > 150.0,
        "secondary track nested pixels must be present in exported MP4: first={first_mean}, last={last_mean}"
    );
    assert_eq!(rendered.audio.len(), 1);
    let energy: f32 = rendered.audio[0].samples.iter().map(|s| s.abs()).sum();
    assert!(energy > 1.0, "secondary track nested audio must be carried");
    let png = fs::read(&preview).unwrap();
    assert_eq!(&png[1..4], b"PNG");

    // Also verify the same secondary-track render through the served MCP bridge,
    // placed after a leading gap so leading frames are black and nested frames are bright.
    let mcp_output = work.file("track1_gap_mcp.mp4");
    let server = Server::start(&work);
    let mcp_receipt = server.tool_direct(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": mcp_output,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_xml, "Inner": INNER},
            "placements": [{"parent": "Root", "track": 1, "sequence": "Inner", "at": 1.0}],
            "sources": {
                "REEL01": dark,
                "REEL02": sound,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(mcp_receipt["frames"], json!(75), "{mcp_receipt}");
    let mcp_rendered = footage::read(&mcp_output).unwrap();
    assert_eq!(mcp_rendered.frames.len(), 75);
    assert!(
        mean(&mcp_rendered.frames[5]) < 25.0,
        "gap before secondary-track nested clip must be black"
    );
    assert!(
        mean(&mcp_rendered.frames[50]) > 150.0,
        "nested clip on secondary track over MCP must decode bright pixels"
    );
}

#[test]
fn root_clip_on_track_0_and_nested_clip_on_track_1_composite_in_order_on_real_media() {
    let work = Work::new("track0-and-track1-composite");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let mid = flat_movie(&work, "mid.mp4", 125);
    let bright = flat_movie(&work, "bright.mp4", 210);
    let sound = tone(&work, "tone.wav");

    let mean = |frame: &Vec<u8>| -> f64 {
        frame.iter().map(|v| *v as f64).sum::<f64>() / frame.len() as f64
    };

    // 1. Sequential: Root clip on track 0 (0..2s) + nested clip on track 1 (2..4s).
    let root_xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"Root\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Picture 1\" timebase=\"25/1\">\n\
    <clip name=\"RootBase\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"2/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <track kind=\"video\" name=\"Picture 2\" timebase=\"25/1\"></track>\n\
</timeline>\n";

    let seq_output = work.file("track0_then_track1.mp4");
    let seq_receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": seq_output,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_xml, "Inner": INNER},
            "placements": [{"parent": "Root", "track": 1, "sequence": "Inner", "at": 2.0}],
            "sources": {
                "REEL01": dark,
                "REEL02": sound,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(seq_receipt["instances"], json!(1), "{seq_receipt}");
    assert_eq!(seq_receipt["clips"], json!(2), "{seq_receipt}");
    assert_eq!(seq_receipt["frames"], json!(100), "{seq_receipt}");
    let seq_rendered = footage::read(&seq_output).unwrap();
    assert_eq!(seq_rendered.frames.len(), 100);
    assert!(
        mean(&seq_rendered.frames[10]) < 80.0,
        "track 0 root frames must remain dark: {}",
        mean(&seq_rendered.frames[10])
    );
    assert!(
        mean(&seq_rendered.frames[75]) > 160.0,
        "track 1 nested frames must appear after track 0: {}",
        mean(&seq_rendered.frames[75])
    );

    // 2. Overlapping compositing order: track 0 dark (0..2s) with 1s nested bright on
    //    track 1 at 0.4..1.4s (frames 10..35). Track 1 composites over track 0, and
    //    track 0 shows through before and after track 1.
    let short_inner = "TITLE: InnerShort\nFCM: NON-DROP FRAME\n\n\
        001  REEL03   V     C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n";
    let overlap_output = work.file("track1_over_track0.mp4");
    let overlap_receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": overlap_output,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_xml, "InnerShort": short_inner},
            "placements": [{"parent": "Root", "track": 1, "sequence": "InnerShort", "at": 0.4}],
            "sources": {
                "REEL01": dark,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(overlap_receipt["frames"], json!(50), "{overlap_receipt}");
    assert_eq!(overlap_receipt["clips"], json!(2), "{overlap_receipt}");
    let overlap_rendered = footage::read(&overlap_output).unwrap();
    assert_eq!(overlap_rendered.frames.len(), 50);
    assert!(
        mean(&overlap_rendered.frames[5]) < 80.0,
        "before track 1 clip, track 0 dark must show through: {}",
        mean(&overlap_rendered.frames[5])
    );
    assert!(
        mean(&overlap_rendered.frames[22]) > 160.0,
        "during track 1 clip, track 1 bright must composite over track 0: {}",
        mean(&overlap_rendered.frames[22])
    );
    assert!(
        mean(&overlap_rendered.frames[42]) < 80.0,
        "after track 1 clip ends, track 0 dark must show through again: {}",
        mean(&overlap_rendered.frames[42])
    );

    // 3. Multi-video-track nested sequence inside Root track 0, below Root track 1:
    //    Inner base (dark 0..2s) < Inner overlay (bright 0.4..1.6s) < Root upper (mid 0.8..1.2s).
    let inner_two_tracks = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"InnerMulti\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Inner Base\" timebase=\"25/1\">\n\
    <clip name=\"Dark\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"2/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <track kind=\"video\" name=\"Inner Overlay\" timebase=\"25/1\">\n\
    <clip name=\"Bright\" reel=\"REEL03\" source-in=\"0/1\" source-out=\"6/5\" timeline-in=\"2/5\"/>\n\
  </track>\n\
</timeline>\n";
    let root_with_top = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"RootTop\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Root Base\" timebase=\"25/1\"></track>\n\
  <track kind=\"video\" name=\"Root Upper\" timebase=\"25/1\">\n\
    <clip name=\"MidTop\" reel=\"REEL04\" source-in=\"0/1\" source-out=\"2/5\" timeline-in=\"4/5\"/>\n\
  </track>\n\
</timeline>\n";
    let stack_output = work.file("multi_track_stack.mp4");
    let stack_receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": stack_output,
            "fps": 25,
            "denominator": 1,
            "root": "RootTop",
            "sequences": {"RootTop": root_with_top, "InnerMulti": inner_two_tracks},
            "placements": [{"parent": "RootTop", "track": 0, "sequence": "InnerMulti", "at": 0.0}],
            "sources": {
                "REEL01": dark,
                "REEL03": bright,
                "REEL04": mid,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(stack_receipt["frames"], json!(50), "{stack_receipt}");
    assert_eq!(stack_receipt["clips"], json!(3), "{stack_receipt}");
    let stack_rendered = footage::read(&stack_output).unwrap();
    assert_eq!(stack_rendered.frames.len(), 50);
    let m5 = mean(&stack_rendered.frames[5]);
    let m15 = mean(&stack_rendered.frames[15]);
    let m25 = mean(&stack_rendered.frames[25]);
    let m35 = mean(&stack_rendered.frames[35]);
    let m45 = mean(&stack_rendered.frames[45]);
    assert!(m5 < 75.0, "frame 5 should be InnerV1 dark: {m5}");
    assert!(
        m15 > 165.0,
        "frame 15 should be InnerV2 bright over InnerV1: {m15}"
    );
    assert!(
        (90.0..155.0).contains(&m25),
        "frame 25 should be RootV2 mid over InnerV2 and InnerV1: {m25}"
    );
    assert!(
        m35 > 165.0,
        "frame 35 should return to InnerV2 bright: {m35}"
    );
    assert!(m45 < 75.0, "frame 45 should return to InnerV1 dark: {m45}");

    // 4. Cross-track dissolve: Root clip on track 0 (0..2s) + nested clip on track 1
    //    at 1.0s with transition="D" dissolves across frames 25..50.
    let dissolve_output = work.file("cross_track_dissolve.mp4");
    let dissolve_receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": dissolve_output,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "sequences": {"Root": root_xml, "Inner": INNER},
            "placements": [{
                "parent": "Root",
                "track": 1,
                "sequence": "Inner",
                "at": 1.0,
                "transition": "D",
            }],
            "sources": {
                "REEL01": dark,
                "REEL02": sound,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );
    assert_eq!(dissolve_receipt["frames"], json!(75), "{dissolve_receipt}");
    let dissolve_rendered = footage::read(&dissolve_output).unwrap();
    assert_eq!(dissolve_rendered.frames.len(), 75);
    assert!(mean(&dissolve_rendered.frames[5]) < 80.0);
    let mid_dissolve = mean(&dissolve_rendered.frames[37]);
    assert!(
        (80.0..175.0).contains(&mid_dissolve),
        "cross-track dissolve midpoint should blend dark and bright: {mid_dissolve}"
    );
    assert!(mean(&dissolve_rendered.frames[65]) > 160.0);
}

#[test]
fn cropped_curves_unique_curve_names_subtitles_and_shrunk_receipt_work_on_real_media() {
    use disc_library::timeline_edl::{Rational, Timeline, TrackKind};

    let work = Work::new("curves-subtitles-shrunk-receipt");
    let dark = flat_movie(&work, "dark.mp4", 40);
    let bright = flat_movie(&work, "bright.mp4", 200);
    let output = work.file("cropped_curves_subs.mp4");

    let root_xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"Root\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Picture\" timebase=\"25/1\">\n\
    <clip name=\"RootClip\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"1/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <track kind=\"subtitle\" name=\"English\" timebase=\"25/1\">\n\
    <clip name=\"OpeningSub\" reel=\"SUBEN\" source-in=\"0/1\" source-out=\"1/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <curves>\n\
    <curve name=\"Grade\">\n\
      <key time=\"0/1\" value=\"0.5\" interpolation=\"linear\"/>\n\
    </curve>\n\
  </curves>\n\
</timeline>\n";

    let inner_xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<timeline format=\"timeline.interchange\" title=\"Inner\" frame-rate=\"25/1\">\n\
  <track kind=\"video\" name=\"Picture\" timebase=\"25/1\">\n\
    <clip name=\"InnerClip\" reel=\"REEL03\" source-in=\"0/1\" source-out=\"2/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <track kind=\"subtitle\" name=\"English\" timebase=\"25/1\">\n\
    <clip name=\"NestedLine\" reel=\"SUBEN\" source-in=\"0/1\" source-out=\"2/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <track kind=\"subtitle\" name=\"French\" timebase=\"25/1\">\n\
    <clip name=\"Ligne\" reel=\"SUBFR\" source-in=\"0/1\" source-out=\"2/1\" timeline-in=\"0/1\"/>\n\
  </track>\n\
  <curves>\n\
    <curve name=\"Grade\">\n\
      <key time=\"0/1\" value=\"0\" interpolation=\"bezier\" from-x=\"0.42\" from-y=\"0\" to-x=\"0.58\" to-y=\"1\"/>\n\
      <key time=\"2/1\" value=\"1\" interpolation=\"linear\"/>\n\
    </curve>\n\
  </curves>\n\
</timeline>\n";

    let inner_original = Timeline::from_xml(inner_xml).expect("source xml parses");
    let source_curve = inner_original.curve("Grade").expect("source curve exists");

    // Place Inner TWICE with cropped windows strictly between the curve keys (0s and 2s):
    // [0.4s, 1.2s] at 1.0s, and [0.6s, 1.4s] at 1.8s.
    let receipt = work.cli(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": output,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "follow_source_length": false,
            "sequences": {"Root": root_xml, "Inner": inner_xml},
            "placements": [
                {"parent": "Root", "track": 0, "sequence": "Inner", "at": 1.0, "source_in": 0.4, "source_out": 1.2},
                {"parent": "Root", "track": 0, "sequence": "Inner", "at": 1.8, "source_in": 0.6, "source_out": 1.4},
            ],
            "sources": {
                "REEL01": dark,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );

    // 1.0s root + 0.8s + 0.8s = 2.6s = 65 frames.
    assert_eq!(receipt["frames"], json!(65), "{receipt}");
    assert_eq!(receipt["curves"], json!(2), "{receipt}");
    let rendered = footage::read(&output).unwrap();
    assert_eq!(rendered.frames.len(), 65);

    let flat_xml = receipt["xml"].as_str().expect("xml receipt");
    let flat = Timeline::from_xml(flat_xml).expect("flattened xml parses");

    // All three curves ("Grade" from Root + two repeated instances of Inner) have unique names.
    assert_eq!(flat.curves.len(), 3, "{flat_xml}");
    let unique_names: std::collections::BTreeSet<&str> =
        flat.curves.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        unique_names.len(),
        3,
        "curve names must be unique: {unique_names:?}"
    );

    let c1 = flat.curve("Inner.Grade").expect("first instance curve");
    let c2 = flat.curve("Inner.Grade.2").expect("second instance curve");
    // Check Bezier boundary & midpoint fidelity for first instance ([0.4..1.2] -> [1.0..1.8]).
    for &(src_num, flat_num) in &[(2, 5), (3, 6), (4, 7), (5, 8), (6, 9)] {
        let expected = source_curve.value_at(Rational::new(src_num, 5)).unwrap();
        let actual = c1.value_at(Rational::new(flat_num, 5)).unwrap();
        assert!(
            (actual - expected).abs() < 1e-5,
            "first cropped bezier curve mismatch: expected={expected} actual={actual}"
        );
    }
    // Check second instance ([0.6..1.4] -> [1.8..2.6]).
    for &(src_num, flat_num) in &[(3, 9), (5, 11), (7, 13)] {
        let expected = source_curve.value_at(Rational::new(src_num, 5)).unwrap();
        let actual = c2.value_at(Rational::new(flat_num, 5)).unwrap();
        assert!(
            (actual - expected).abs() < 1e-5,
            "second cropped bezier curve mismatch: expected={expected} actual={actual}"
        );
    }

    // Subtitles from both English (merged with Root) and French (carried) are present and clipped.
    let sub_tracks: Vec<_> = flat
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Subtitle)
        .collect();
    assert_eq!(sub_tracks.len(), 2, "{flat_xml}");
    let en = sub_tracks.iter().find(|t| t.name == "English").unwrap();
    assert_eq!(
        en.clips.len(),
        3,
        "root + two nested English clips: {flat_xml}"
    );
    assert_eq!(en.clips[1].timeline_in, Rational::new(1, 1));
    assert_eq!(en.clips[1].duration(), Rational::new(4, 5));
    assert_eq!(en.clips[2].timeline_in, Rational::new(9, 5));
    assert_eq!(en.clips[2].duration(), Rational::new(4, 5));
    let fr = sub_tracks.iter().find(|t| t.name == "French").unwrap();
    assert_eq!(fr.clips.len(), 2, "two nested French clips: {flat_xml}");

    // Now verify shrunk update receipts over the served MCP bridge with follow_source_length=false.
    let shrunk_inner = "TITLE: Inner\nFCM: NON-DROP FRAME\n\n\
        001  REEL03   V     C      01:00:00:00 01:00:00:20 00:00:00:00 00:00:00:20\n";
    let shrunk_out = work.file("shrunk_mcp.mp4");
    let server = Server::start(&work);
    let mcp_receipt = server.tool_direct(
        "nested_sequences",
        json!({
            "source_path": dark,
            "output": shrunk_out,
            "fps": 25,
            "denominator": 1,
            "root": "Root",
            "follow_source_length": false,
            "sequences": {"Root": root_xml, "Inner": inner_xml},
            "placements": [
                {"parent": "Root", "track": 0, "sequence": "Inner", "at": 1.0, "source_in": 0.4, "source_out": 1.6},
            ],
            "changes": {"Inner": shrunk_inner},
            "sources": {
                "REEL01": dark,
                "REEL03": bright,
            },
            "bitrate_kbps": 600,
        }),
    );
    // Inner shrunk from 2.0s to 0.8s (20 frames at 25fps), so [0.4, 1.6] clamps to [0.4, 0.8] (duration 0.4s = 10 frames).
    // Total frames: 25 (Root 1.0s) + 10 (Inner 0.4s) = 35 frames.
    assert_eq!(mcp_receipt["frames"], json!(35), "{mcp_receipt}");
    let inst = &mcp_receipt["updated"][0]["instances"][0];
    assert!(
        (inst["source_in"].as_f64().unwrap() - 0.4).abs() < 1e-6,
        "{mcp_receipt}"
    );
    assert!(
        (inst["source_out"].as_f64().unwrap() - 0.8).abs() < 1e-6,
        "{mcp_receipt}"
    );
    assert!(
        (inst["duration"].as_f64().unwrap() - 0.4).abs() < 1e-6,
        "{mcp_receipt}"
    );
    let shrunk_rendered = footage::read(&shrunk_out).unwrap();
    assert_eq!(shrunk_rendered.frames.len(), 35);
}
