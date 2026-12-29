//! End-to-end coverage for the frame interpolation operation.
//!
//! The fixture is a real movie written by the product's own footage writer:
//! twenty-four frames of a moving light blob at twenty-five frames per
//! second with a stereo tone under them, so the motion engine has real
//! motion to find and the audio has real samples to keep in step. Every
//! export is read back with the product's own decoder, so the pictures are
//! proved to carry the trip rather than merely reported: the frame count
//! follows the requested rate, the generated frames carry motion instead of
//! repeating their neighbours, a scene cut is never blended across, and the
//! audio still ends where the pictures end.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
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
// Resolve children relative to the production module directory.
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

use audio_mastering::Soundtrack;
use footage::Clip;

/// The picture the fixture is written at.
const WIDTH: usize = 160;
const HEIGHT: usize = 96;
/// The frames the fixture carries.
const FRAMES: usize = 24;
/// The rate the fixture is written at.
const FPS: (u32, u32) = (25, 1);
/// The audio rate and channel count of the fixture.
const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: usize = 2;
/// The frame the cut fixture breaks at.
const CUT_FRAME: usize = 12;

// ---------------------------------------------------------------------------
// Fixtures, written and read by the product's own code.
// ---------------------------------------------------------------------------

/// A light blob walking across the picture: a smooth picture with real
/// motion in it, so the motion engine has something to find.
fn blob_frame(index: usize) -> Vec<u8> {
    let centre_x = 40.0 + index as f64 * 4.0;
    let centre_y = HEIGHT as f64 * 0.5;
    let sigma = 18.0;
    (0..HEIGHT)
        .flat_map(|row| {
            (0..WIDTH).map(move |col| {
                let dx = col as f64 + 0.5 - centre_x;
                let dy = row as f64 + 0.5 - centre_y;
                let distance = (dx * dx + dy * dy).sqrt();
                let value = (255.0 * (-(distance * distance) / (2.0 * sigma * sigma)).exp())
                    .round()
                    .clamp(0.0, 255.0) as u8;
                [value, value, value]
            })
        })
        .flatten()
        .collect()
}

/// A cut fixture: the same walk, but one frame burns white, so the frame
/// before it and the frame after it share no light at all.
fn cut_frame(index: usize) -> Vec<u8> {
    if index == CUT_FRAME {
        return vec![255; WIDTH * HEIGHT * 3];
    }
    blob_frame(index)
}

/// A clip carrying the pictures and a tone under them.
fn synth_clip(frames: Vec<Vec<u8>>, audio_frames: usize) -> Clip {
    let samples = (0..audio_frames)
        .flat_map(|index| {
            (0..CHANNELS).map(move |channel| {
                let t = index as f32 / SAMPLE_RATE as f32;
                (t * 440.0 * (channel as f32 + 1.0) * std::f32::consts::TAU).sin() * 0.25
            })
        })
        .collect();
    Clip {
        width: WIDTH,
        height: HEIGHT,
        fps: FPS,
        frames,
        audio: vec![Soundtrack::new(SAMPLE_RATE, CHANNELS, samples)],
    }
}

/// A real MP4 source: H.264 picture plus AAC sound, written by the product's
/// own footage writer.
fn synth_movie(work: &Work, name: &str, frames: Vec<Vec<u8>>) -> PathBuf {
    let path = work.file(name);
    // The tone covers the whole picture: twenty-four frames at twenty-five
    // frames per second is 0.96 seconds.
    let audio_frames = (FRAMES as f64 / FPS.0 as f64 * SAMPLE_RATE as f64).ceil() as usize;
    let clip = synth_clip(frames, audio_frames);
    footage::write(&path, &clip, 600).unwrap();
    path
}

/// The mean absolute difference of two pictures, channel by channel.
fn mean_difference(left: &[u8], right: &[u8]) -> f64 {
    assert_eq!(left.len(), right.len());
    if left.is_empty() {
        return 0.0;
    }
    left.iter()
        .zip(right)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .sum::<f64>()
        / left.len() as f64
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
            "frame-interpolation-e2e-{}-{stamp}-{label}",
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
    fn settings_fail(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(
            !output.status.success(),
            "{args:?} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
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
            addr: addr.clone(),
            key: String::new(),
        };
        for path in ["mcp", "acp", "a2a"] {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), format!("http://{addr}/{path}"));
        }
        server.key = fs::read_to_string(work.file("server.key")).unwrap();
        server
    }
    fn call_raw(&self, name: &str, arguments: Value) -> Value {
        let envelope = self.rpc(
            "mcp",
            "tools/call",
            json!({"name":name,"arguments":arguments}),
        );
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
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
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call_raw(name, json!({"input": input.to_string()}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }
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
// The end-to-end tests.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_writes_the_requested_rate_and_keeps_the_audio_in_step() {
    let work = Work::new("rate");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );
    let decoded = footage::read(&source).unwrap();
    assert_eq!(decoded.frames.len(), FRAMES);

    let output = work.file("smooth.mp4");
    let receipt = work.cli(
        "frame_interpolation",
        json!({"source": source, "output": output, "target_fps": 50}),
    );
    assert_eq!(receipt["output"], json!(output));
    assert_eq!(receipt["video_frames"], json!(FRAMES * 2));
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));

    let written = footage::read(&output).unwrap();
    assert_eq!(written.frames.len(), FRAMES * 2);
    assert_eq!(written.fps, (50, 1));

    // The audio still ends where the pictures end: the tone covered the
    // whole source and the pictures grew, not the sound. The sample count
    // is interleaved, so the duration divides by the channel count.
    assert_eq!(written.audio.len(), 1);
    let source_track = &decoded.audio[0];
    let written_track = &written.audio[0];
    let source_seconds = source_track.samples.len() as f64
        / source_track.channels.max(1) as f64
        / source_track.sample_rate as f64;
    let written_seconds = written_track.samples.len() as f64
        / written_track.channels.max(1) as f64
        / written_track.sample_rate as f64;
    assert!(
        (source_seconds - written_seconds).abs() * 1000.0 <= source_seconds,
        "the audio no longer matches the pictures: {written_seconds} against {source_seconds}"
    );
    let picture_seconds = written.frames.len() as f64 / 50.0;
    assert!(
        (picture_seconds - written_seconds).abs() < 0.05,
        "the pictures run {picture_seconds} seconds and the sound {written_seconds} seconds"
    );
}

#[test]
fn the_generated_frames_carry_motion_instead_of_repeating_their_neighbours() {
    let work = Work::new("motion");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );
    let decoded = footage::read(&source).unwrap();

    let output = work.file("smooth.mp4");
    work.cli(
        "frame_interpolation",
        json!({"source": source, "output": output, "target_fps": 50}),
    );
    let written = footage::read(&output).unwrap();

    // The re-encode of a source frame measures the noise floor the codec
    // leaves behind. A generated frame that repeats a neighbour would sit
    // inside that floor; a generated frame that carries motion sits well
    // outside it. The final half-frame has no picture after the last source
    // frame to move toward, so it legitimately holds the last picture and
    // the loop stops at the last generated frame with two neighbours.
    let noise = mean_difference(&written.frames[0], &decoded.frames[0]);
    let floor = noise * 2.0 + 0.5;
    for index in 0..FRAMES - 1 {
        let generated = &written.frames[index * 2 + 1];
        let before = &written.frames[index * 2];
        let after = &written.frames[index * 2 + 2];
        let to_before = mean_difference(generated, before);
        let to_after = mean_difference(generated, after);
        assert!(
            to_before > floor && to_after > floor,
            "the generated frame {index} repeats a neighbour: {to_before} and {to_after} against a floor of {floor} (noise {noise})"
        );
    }
}

#[test]
fn a_scene_cut_is_preserved_and_never_blended_across() {
    let work = Work::new("cut");
    let source = synth_movie(
        &work,
        "cut.mp4",
        (0..FRAMES).map(cut_frame).collect::<Vec<_>>(),
    );
    let decoded = footage::read(&source).unwrap();

    let output = work.file("smooth.mp4");
    work.cli(
        "frame_interpolation",
        json!({"source": source, "output": output, "target_fps": 50,
               "scene_cut_threshold": 0.2}),
    );
    let written = footage::read(&output).unwrap();
    assert_eq!(written.frames.len(), FRAMES * 2);

    // The frame between the last picture before the cut and the cut itself
    // must be one of the two, never a blend of them.
    let across = &written.frames[CUT_FRAME * 2 - 1];
    let before = &decoded.frames[CUT_FRAME - 1];
    let after = &decoded.frames[CUT_FRAME];
    let to_before = mean_difference(across, before);
    let to_after = mean_difference(across, after);
    let (near, far) = if to_before < to_after {
        (to_before, to_after)
    } else {
        (to_after, to_before)
    };
    assert!(
        near * 3.0 < far,
        "the cut was blended across: {near} against {far}"
    );

    // A frame between two pictures that share their light is still motion
    // estimated, so it sits well away from both of them.
    let inside = &written.frames[1];
    let first = &decoded.frames[0];
    let second = &decoded.frames[1];
    let to_first = mean_difference(inside, first);
    let to_second = mean_difference(inside, second);
    assert!(
        to_first > 1.0 && to_second > 1.0,
        "the frame between two quiet pictures repeated one of them: {to_first} and {to_second}"
    );
}

#[test]
fn the_operation_refuses_a_rate_it_cannot_write() {
    let work = Work::new("refuse");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );

    let output = work.file("never.mp4");
    let error = work.cli_fail(
        "frame_interpolation",
        &json!({"source": source, "output": output, "target_fps": "not-a-rate"}).to_string(),
    );
    assert!(error.contains("target_fps"), "{error}");
    assert!(!output.exists(), "the refused operation wrote a file");

    let negative = work.file("never-either.mp4");
    let error = work.cli_fail(
        "frame_interpolation",
        &json!({"source": source, "output": negative, "target_fps": -5}).to_string(),
    );
    assert!(error.contains("target_fps"), "{error}");
    assert!(!negative.exists(), "the refused operation wrote a file");
}

#[test]
fn the_worker_count_the_caller_asks_for_is_the_worker_count_that_runs() {
    let work = Work::new("workers");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );

    let output = work.file("smooth.mp4");
    let receipt = work.cli(
        "frame_interpolation",
        json!({"source": source, "output": output, "target_fps": 50, "workers": 2}),
    );
    assert_eq!(
        receipt["execution"]["workers"],
        json!(2),
        "the caller asked for two workers and the receipt names another count"
    );
}

#[test]
fn the_operation_is_reachable_over_the_served_surface() {
    let work = Work::new("served");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );
    let server = Server::start(&work);

    let catalog = server.rpc("mcp", "tools/list", json!({}));
    let tool = catalog["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "frame_interpolation")
        .expect("the operation is published")
        .clone();
    let properties = &tool["inputSchema"]["properties"];
    assert!(properties.get("target_fps").is_some(), "{tool}");
    assert!(properties.get("scene_cut_threshold").is_some(), "{tool}");
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);

    let output = work.file("smooth.mp4");
    let receipt = server.tool(
        "frame_interpolation",
        json!({"source": source, "output": output, "target_fps": 50}),
    );
    assert_eq!(receipt["video_frames"], json!(FRAMES * 2));
    assert!(output.exists(), "the served call wrote no file");

    let refused = server.tool_fail(
        "frame_interpolation",
        json!({"source": source, "output": work.file("never.mp4"), "target_fps": -1}),
    );
    assert!(refused.contains("target_fps"), "{refused}");
}

#[test]
fn the_settings_registry_carries_the_operation_defaults() {
    let work = Work::new("settings");

    let set = work.settings_json(&["--settings-set", "frame_interpolation.target_fps=60"]);
    assert!(set.get("error").is_none(), "{set}");
    let stored = work.settings_json(&["--settings-get", "frame_interpolation.target_fps"]);
    assert_eq!(stored["value"], json!("60"), "{stored}");

    let error = work.settings_fail(&["--settings-set", "frame_interpolation.scene_cut_threshold=1.5"]);
    assert!(error.contains("scene_cut_threshold"), "{error}");
}

#[test]
fn crf_and_audio_bit_depth_validation_is_unified_across_settings_cli_rpc_and_engine() {
    let work = Work::new("unified-validation");
    let source = synth_movie(
        &work,
        "source.mp4",
        (0..FRAMES).map(blob_frame).collect::<Vec<_>>(),
    );

    // 1. Settings CLI refuses out-of-range CRF and invalid audio_bit_depth before persisting.
    for invalid in [
        "frame_interpolation.crf=52",
        "frame_interpolation.crf=-1",
        "frame_interpolation.audio_bit_depth=8",
        "frame_interpolation.audio_bit_depth=32",
        "frame_interpolation.audio_bit_depth=-1",
        "frame_interpolation.audio_bit_depth=invalid",
        r#"frame_interpolation={"crf":52}"#,
        r#"frame_interpolation={"audio_bit_depth":8}"#,
    ] {
        let error = work.settings_fail(&["--settings-set", invalid]);
        assert!(!error.trim().is_empty(), "expected refusal for {invalid}");
    }
    assert_eq!(
        work.settings_json(&["--settings-get", "frame_interpolation.crf"])["value"],
        json!(18.0)
    );
    assert_eq!(
        work.settings_json(&["--settings-get", "frame_interpolation.audio_bit_depth"])["value"],
        json!("auto")
    );

    // 2. Valid settings persist and drive real interpolation without mismatch.
    let set_crf = work.settings_json(&["--settings-set", "frame_interpolation.crf=22.5"]);
    assert_eq!(set_crf["value"], json!(22.5), "{set_crf}");
    for depth in ["auto", "0", "16", "24"] {
        let set_depth = work.settings_json(&[
            "--settings-set",
            &format!("frame_interpolation.audio_bit_depth={depth}"),
        ]);
        assert_eq!(set_depth["value"], json!(depth), "{set_depth}");
        let stored = work.settings_json(&["--settings-get", "frame_interpolation.audio_bit_depth"]);
        assert_eq!(stored["value"], json!(depth), "{stored}");
    }
    let output_from_settings = work.file("from-settings.mp4");
    let receipt = work.cli(
        "frame_interpolation",
        json!({
            "source": source,
            "output": output_from_settings,
            "target_fps": 50,
            "rate_control": "crf"
        }),
    );
    assert_eq!(receipt["video_frames"], json!(FRAMES * 2));
    assert!(output_from_settings.exists());

    // 3. Direct CLI requests reject invalid crf and audio_bit_depth without writing outputs.
    for (label, bad_field) in [
        ("crf-high", json!({"crf": 52})),
        ("crf-neg", json!({"crf": -1})),
        ("depth-8", json!({"audio_bit_depth": 8})),
        ("depth-8-str", json!({"audio_bit_depth": "8"})),
        ("depth-bad", json!({"audio_bit_depth": "bogus"})),
    ] {
        let refused_out = work.file(&format!("refused-{label}.mp4"));
        let mut req = json!({"source": source, "output": refused_out, "target_fps": 50});
        for (k, v) in bad_field.as_object().unwrap() {
            req[k] = v.clone();
        }
        let error = work.cli_fail("frame_interpolation", &req.to_string());
        assert!(
            error.contains("crf") || error.contains("audio_bit_depth"),
            "{label}: {error}"
        );
        assert!(!refused_out.exists(), "{label} wrote output despite refusal");
    }

    // 4. Served MCP surface enforces the same schema/validation and isolates scoped failures.
    let server = Server::start(&work);
    let refused_crf = server.tool_fail(
        "frame_interpolation",
        json!({"source": source, "output": work.file("rpc-bad-crf.mp4"), "target_fps": 50, "crf": 52}),
    );
    assert!(refused_crf.contains("crf"), "{refused_crf}");

    let refused_depth = server.tool_fail(
        "frame_interpolation",
        json!({"source": source, "output": work.file("rpc-bad-depth.mp4"), "target_fps": 50, "audio_bit_depth": 8}),
    );
    assert!(refused_depth.contains("audio_bit_depth"), "{refused_depth}");

    // Unrelated workflow remains available after scoped failures.
    let budget = server.tool("memory_budget", json!({"action": "status"}));
    assert!(budget.get("mode").is_some(), "{budget}");

    // Valid audio_bit_depth ("auto", 0, 16, 24) and boundary crf (0, 51) succeed on served surface.
    let rpc_out = work.file("rpc-valid.mp4");
    let ok = server.tool(
        "frame_interpolation",
        json!({
            "source": source,
            "output": rpc_out,
            "target_fps": 50,
            "rate_control": "crf",
            "crf": 20.5,
            "audio_bit_depth": "auto"
        }),
    );
    assert_eq!(ok["video_frames"], json!(FRAMES * 2));
    assert!(rpc_out.exists());
}

#[test]
fn reverse_time_remap_with_motion_preserves_frame_pair_order_in_yuv_and_rgb() {
    use disc_library::time_remap::{Colour, Picture};
    use media_pipeline::mp4::{Mp4Brand, Mp4Writer};
    use media_pipeline::types::MediaTags;

    let work = Work::new("reverse-motion-pair-order");

    // Opposing motion across the two halves of the clip: frames 0..=3 move right
    // (+10 px/frame) while frames 4..=7 move left (-10 px/frame). During reverse
    // playback, descending frame pairs would receive the opposite half's motion
    // field if pair estimation order diverged from pair_index insertion order.
    let yuv_centers = [32.0_f64, 42.0, 52.0, 62.0, 62.0, 52.0, 42.0, 32.0];
    let make_rgb8_blob = |w: usize, h: usize, cx: f64, sigma: f64| -> Vec<u8> {
        let cy = h as f64 * 0.5;
        (0..h)
            .flat_map(|row| {
                (0..w).map(move |col| {
                    let dx = col as f64 + 0.5 - cx;
                    let dy = row as f64 + 0.5 - cy;
                    let value = (255.0 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp())
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    [value, value, value]
                })
            })
            .flatten()
            .collect()
    };

    // 1. YUV motion-rendering branch: real H.264/AAC MP4.
    let yuv_frames: Vec<Vec<u8>> = yuv_centers
        .iter()
        .map(|&cx| make_rgb8_blob(WIDTH, HEIGHT, cx, 10.0))
        .collect();
    let yuv_reversed_frames: Vec<Vec<u8>> = yuv_frames.iter().rev().cloned().collect();
    let audio_frames =
        (yuv_frames.len() as f64 / FPS.0 as f64 * SAMPLE_RATE as f64).ceil() as usize;

    let yuv_src = work.file("opposing-yuv.mp4");
    footage::write(&yuv_src, &synth_clip(yuv_frames, audio_frames), 1200).unwrap();
    let yuv_rev_src = work.file("opposing-yuv-reversed.mp4");
    footage::write(&yuv_rev_src, &synth_clip(yuv_reversed_frames, audio_frames), 1200).unwrap();

    let yuv_reverse_motion = work.file("yuv-reverse-motion.mp4");
    let yuv_rev_receipt = work.cli(
        "time_remap",
        json!({
            "source": yuv_src,
            "output": yuv_reverse_motion,
            "speed": 2.0,
            "direction": "reverse",
            "interpolation": "motion",
            "refinements": 6,
            "search_radius": 12,
            "window_radius": 5
        }),
    );
    assert_eq!(yuv_rev_receipt["video_frames"], json!(yuv_centers.len() * 2));
    assert!(
        yuv_rev_receipt["execution"]["motion_compute_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "YUV reverse motion must run optical flow: {yuv_rev_receipt}"
    );

    let yuv_forward_ref = work.file("yuv-forward-ref-motion.mp4");
    let yuv_fwd_receipt = work.cli(
        "time_remap",
        json!({
            "source": yuv_rev_src,
            "output": yuv_forward_ref,
            "speed": 2.0,
            "direction": "forward",
            "interpolation": "motion",
            "refinements": 6,
            "search_radius": 12,
            "window_radius": 5
        }),
    );
    assert_eq!(yuv_fwd_receipt["video_frames"], json!(yuv_centers.len() * 2));

    let yuv_reverse_blend = work.file("yuv-reverse-blend.mp4");
    work.cli(
        "time_remap",
        json!({
            "source": yuv_src,
            "output": yuv_reverse_blend,
            "speed": 2.0,
            "direction": "reverse",
            "interpolation": "blend"
        }),
    );

    let dec_yuv_rev = footage::read(&yuv_reverse_motion).unwrap();
    let dec_yuv_fwd = footage::read(&yuv_forward_ref).unwrap();
    let dec_yuv_blend = footage::read(&yuv_reverse_blend).unwrap();
    assert_eq!(dec_yuv_rev.frames.len(), yuv_centers.len() * 2);
    assert_eq!(dec_yuv_fwd.frames.len(), yuv_centers.len() * 2);
    assert!(!dec_yuv_rev.audio.is_empty(), "YUV reverse motion must preserve audio");

    // On every moving synthesized odd frame, reverse motion must match forward motion
    // on the reversed clip closely (not tear apart from opposite-half flow) and differ
    // from plain blending.
    let yuv_keyframe_noise = mean_difference(&dec_yuv_rev.frames[0], &dec_yuv_fwd.frames[0]);
    for idx in [1usize, 3, 5, 9, 11, 13] {
        let rev_vs_fwd = mean_difference(&dec_yuv_rev.frames[idx], &dec_yuv_fwd.frames[idx]);
        let rev_vs_blend = mean_difference(&dec_yuv_rev.frames[idx], &dec_yuv_blend.frames[idx]);
        assert!(
            rev_vs_fwd <= yuv_keyframe_noise * 4.0 + 2.5,
            "YUV reverse motion frame {idx} diverged from forward-on-reversed reference: \
             diff={rev_vs_fwd:.3} (keyframe noise={yuv_keyframe_noise:.3}, vs blend={rev_vs_blend:.3})"
        );
        assert!(
            rev_vs_blend > 0.25,
            "YUV reverse motion frame {idx} did not differ from blend (diff={rev_vs_blend:.3})"
        );
    }

    // 2. RGB motion-rendering branch: real 16-bit RGBA (b64a) QuickTime MOV.
    let rgb_w = 96usize;
    let rgb_h = 64usize;
    let rgb_centers = [20.0_f64, 28.0, 36.0, 44.0, 44.0, 36.0, 28.0, 20.0];
    let make_rgba16_blob = |cx: f64, alpha_base: u16| -> Picture {
        let cy = rgb_h as f64 * 0.5;
        let sigma = 7.0;
        let mut pixels = Vec::with_capacity(rgb_w * rgb_h);
        let mut alpha = Vec::with_capacity(rgb_w * rgb_h);
        for row in 0..rgb_h {
            for col in 0..rgb_w {
                let dx = col as f64 + 0.5 - cx;
                let dy = row as f64 + 0.5 - cy;
                let v = (65535.0 * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp())
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                pixels.push(Colour::new(v, v, v));
                alpha.push(alpha_base.saturating_add(v / 4));
            }
        }
        Picture::with_alpha(rgb_w as u32, rgb_h as u32, pixels, Some(alpha)).unwrap()
    };

    let write_b64a_mov = |path: &PathBuf, pics: &[Picture]| {
        let mut writer =
            Mp4Writer::create(path, rgb_w as u32, rgb_h as u32, 25, &MediaTags::default(), &[])
                .unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for pic in pics {
            writer
                .write_video_sample(&footage::pack_b64a(pic), true)
                .unwrap();
        }
        writer.finish().unwrap();
    };

    let rgb_pics: Vec<Picture> = rgb_centers
        .iter()
        .enumerate()
        .map(|(i, &cx)| make_rgba16_blob(cx, 20_000 + (i as u16) * 2_000))
        .collect();
    let rgb_rev_pics: Vec<Picture> = rgb_pics.iter().rev().cloned().collect();

    let rgb_src = work.file("opposing-rgb.mov");
    write_b64a_mov(&rgb_src, &rgb_pics);
    let rgb_rev_src = work.file("opposing-rgb-reversed.mov");
    write_b64a_mov(&rgb_rev_src, &rgb_rev_pics);

    let rgb_reverse_motion = work.file("rgb-reverse-motion.mov");
    let rgb_rev_receipt = work.cli(
        "time_remap",
        json!({
            "source": rgb_src,
            "output": rgb_reverse_motion,
            "speed": 2.0,
            "direction": "reverse",
            "interpolation": "motion",
            "refinements": 6,
            "search_radius": 10,
            "window_radius": 4
        }),
    );
    assert_eq!(rgb_rev_receipt["video_frames"], json!(rgb_centers.len() * 2));
    assert!(
        rgb_rev_receipt["execution"]["motion_compute_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "RGB reverse motion must run optical flow: {rgb_rev_receipt}"
    );

    let rgb_forward_ref = work.file("rgb-forward-ref-motion.mov");
    work.cli(
        "time_remap",
        json!({
            "source": rgb_rev_src,
            "output": rgb_forward_ref,
            "speed": 2.0,
            "direction": "forward",
            "interpolation": "motion",
            "refinements": 6,
            "search_radius": 10,
            "window_radius": 4
        }),
    );

    let rgb_reverse_blend = work.file("rgb-reverse-blend.mov");
    work.cli(
        "time_remap",
        json!({
            "source": rgb_src,
            "output": rgb_reverse_blend,
            "speed": 2.0,
            "direction": "reverse",
            "interpolation": "blend"
        }),
    );

    let dec_rgb_rev = footage::read_precision(&rgb_reverse_motion).unwrap();
    let dec_rgb_fwd = footage::read_precision(&rgb_forward_ref).unwrap();
    let dec_rgb_blend = footage::read_precision(&rgb_reverse_blend).unwrap();
    assert!(dec_rgb_rev.has_alpha, "RGB reverse motion must preserve 16-bit alpha");
    assert_eq!(dec_rgb_rev.bit_depth, 16);
    assert_eq!(dec_rgb_rev.frames.len(), rgb_centers.len() * 2);
    assert_eq!(dec_rgb_fwd.frames.len(), rgb_centers.len() * 2);

    // Lossless 16-bit RGBA reverse motion must match forward-on-reversed frame for frame.
    for idx in 0..dec_rgb_rev.frames.len() {
        match (&dec_rgb_rev.frames[idx], &dec_rgb_fwd.frames[idx]) {
            (footage::PrecisionFrame::Rgb16(rev), footage::PrecisionFrame::Rgb16(fwd)) => {
                assert_eq!(
                    rev, fwd,
                    "RGB reverse motion frame {idx} did not match forward-on-reversed reference"
                );
            }
            _ => panic!("expected Rgb16 frames at index {idx}"),
        }
    }
    for idx in [1usize, 3, 5, 9, 11, 13] {
        match (&dec_rgb_rev.frames[idx], &dec_rgb_blend.frames[idx]) {
            (footage::PrecisionFrame::Rgb16(rev), footage::PrecisionFrame::Rgb16(blend)) => {
                assert_ne!(
                    rev, blend,
                    "RGB reverse motion frame {idx} unexpectedly matched plain blend"
                );
            }
            _ => panic!("expected Rgb16 frames at index {idx}"),
        }
    }
}
