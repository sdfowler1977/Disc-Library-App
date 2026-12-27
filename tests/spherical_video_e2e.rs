//! End-to-end tests for the spherical video editor operation: the six
//! actions run against real media written and read by the product's own
//! footage code, over the library entry point, the command line and the
//! served bridge, with the playback metadata travelling through a real
//! container.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use disc_library::{hevc_av1, keyframe_motion, memory_budget, motion_graphics, overrides};

// ---------------------------------------------------------------------------
// The shipped modules the operation reaches, compiled into this crate.
// ---------------------------------------------------------------------------

mod media_pipeline {
    pub use disc_library::media_pipeline::*;

    pub fn active_topology(accelerators: bool) -> compute::ComputeTopology {
        compute::ComputeTopology::discover(types::MemoryPolicy::Standard, accelerators)
    }

    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("disc-library-{prefix}-{tag}-{}", std::process::id()))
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
#[path = "../src/spherical_video/mod.rs"]
mod spherical_video;

use audio_mastering::Soundtrack;
use footage::Clip;
use media_pipeline::types::MediaTags;
use spherical_video::metadata::{build_xmp, read_spherical_meta, SphericalMeta};
use spherical_video::projection::{Projection, StereoLayout};

// ---------------------------------------------------------------------------
// Fixtures, written and read by the product's own code.
// ---------------------------------------------------------------------------

/// A moving-gradient picture: real frames the horizon measurement has
/// structure to match.
fn gradient_frames(width: usize, height: usize, count: usize, phase: usize) -> Vec<Vec<u8>> {
    (0..count)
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
        .collect()
}

/// The same picture turned a few degrees further every frame: the horizon
/// measurement has a real roll to find.
fn rotated_frames(width: usize, height: usize, count: usize, degrees: f64) -> Vec<Vec<u8>> {
    let centre_x = (width as f64 - 1.0) / 2.0;
    let centre_y = (height as f64 - 1.0) / 2.0;
    (0..count)
        .map(|index| {
            let angle = (degrees * index as f64).to_radians();
            let (sin, cos) = angle.sin_cos();
            (0..height)
                .flat_map(|row| {
                    (0..width)
                        .map(move |col| {
                            let dx = col as f64 - centre_x;
                            let dy = row as f64 - centre_y;
                            let qx = (dx * cos + dy * sin) + centre_x;
                            let qy = (-dx * sin + dy * cos) + centre_y;
                            let sx = qx.round().rem_euclid(width as f64) as usize;
                            let sy = qy.round().clamp(0.0, (height - 1) as f64) as usize;
                            let value = ((sx * 7 + sy * 13) % 256) as u8;
                            [value, value, value]
                        })
                        .collect::<Vec<_>>()
                })
                .flatten()
                .collect()
        })
        .collect()
}

/// A clip with one short stereo sound track, so the operation has real audio
/// to trim and carry.
fn with_sound(width: usize, height: usize, frames: Vec<Vec<u8>>) -> Clip {
    let sample_rate = 48_000;
    let channels = 2;
    let audio_frames = 4_800;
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
        fps: (25, 1),
        frames,
        audio: vec![Soundtrack::new(sample_rate, channels, samples)],
    }
}

/// A real MP4 carrying the spherical playback metadata: the equirectangular
/// picture, monoscopic or packed side by side, written by the product's own
/// footage writer.
fn spherical_movie(
    work: &Work,
    name: &str,
    width: usize,
    height: usize,
    frames: Vec<Vec<u8>>,
    stereo: StereoLayout,
) -> PathBuf {
    let path = work.file(name);
    let clip = with_sound(width, height, frames);
    let meta = SphericalMeta::new(Projection::Equirectangular, stereo, false, false);
    footage::write_with_audio(
        &path,
        &clip,
        600,
        &MediaTags::default(),
        None,
        Some(build_xmp(&meta).as_bytes()),
    )
    .unwrap();
    path
}

/// A real MP4 with no playback metadata at all: the settings name its layout.
fn plain_movie(work: &Work, name: &str, width: usize, height: usize, frames: usize) -> PathBuf {
    let path = work.file(name);
    let clip = with_sound(width, height, gradient_frames(width, height, frames, 0));
    footage::write(&path, &clip, 600).unwrap();
    path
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
            "spherical-video-e2e-{}-{stamp}-{label}",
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

// ---------------------------------------------------------------------------
// The served bridge harness.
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
        let body =
            json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(
            stream,
            "POST /{path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }
    fn tool(&self, name: &str, input: Value) -> Value {
        self.checked(name, self.call_raw(name, json!({"input": input.to_string()})))
    }
    fn tool_object(&self, name: &str, input: Value) -> Value {
        self.checked(name, self.call_raw(name, json!({"input": input})))
    }
    fn checked(&self, name: &str, result: Value) -> Value {
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }
    fn tool_fail(&self, name: &str, input: Value) -> String {
        let result = self.call_raw(name, json!({"input": input.to_string()}));
        assert_eq!(result["isError"], true, "{name}: {result}");
        result["content"][0]["text"].as_str().unwrap_or_default().to_owned()
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

/// The operation entry point the library, the command line and the bridge all
/// reach: build a request, run it, and assert on the receipt.
fn run(input: Value) -> Value {
    spherical_video::operation(&input).unwrap_or_else(|error| panic!("{error}"))
}

fn run_err(input: Value) -> String {
    spherical_video::operation(&input).expect_err("the request must be refused")
}

/// Read a picture the operation wrote and assert its geometry.
fn assert_picture(path: &Path, width: usize, height: usize, frames: usize) {
    assert!(path.exists(), "the operation wrote no {}", path.display());
    let clip = footage::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(clip.width, width, "the picture width");
    assert_eq!(clip.height, height, "the picture height");
    assert_eq!(clip.frames.len(), frames, "the picture frame count");
}

#[test]
fn inspect_reports_the_geometry_and_the_defaults() {
    let work = Work::new("inspect-defaults");
    let source = plain_movie(&work, "source.mp4", 128, 64, 8);
    let receipt = run(json!({"action": "inspect", "source": source}));
    assert_eq!(receipt["operation"], "spherical_video");
    assert_eq!(receipt["action"], "inspect");
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["width"], 128);
    assert_eq!(receipt["height"], 64);
    assert_eq!(receipt["frames"], 8);
    assert_eq!(receipt["fps_num"], 25);
    assert_eq!(receipt["fps_den"], 1);
    assert_eq!(receipt["audio_tracks"], 1);
    assert!(receipt["metadata"].is_null(), "a plain file carries no metadata");
    assert_eq!(receipt["effective"]["projection"], "equirectangular");
    assert_eq!(receipt["effective"]["stereo"], "monoscopic");
    assert_eq!(receipt["effective"]["stereo_half"], false);
    assert_eq!(receipt["effective"]["swapped_eyes"], false);
}

#[test]
fn inspect_reads_the_carried_playback_metadata() {
    let work = Work::new("inspect-carried");
    let source = spherical_movie(
        &work,
        "stereo.mp4",
        256,
        64,
        rotated_frames(256, 64, 6, 0.0),
        StereoLayout::SideBySide,
    );
    let receipt = run(json!({"action": "inspect", "source": source}));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["width"], 256);
    assert_eq!(receipt["metadata"]["projection"], "equirectangular");
    assert_eq!(receipt["metadata"]["stereo"], "side_by_side");
    assert_eq!(receipt["metadata"]["stereo_half"], false);
    assert_eq!(receipt["metadata"]["swapped_eyes"], false);
    // The file names the layout, so the effective layout follows it.
    assert_eq!(receipt["effective"]["stereo"], "side_by_side");
}

#[test]
fn preview_renders_a_flat_view_of_the_picture() {
    let work = Work::new("preview");
    let source = plain_movie(&work, "source.mp4", 128, 64, 8);
    let output = work.file("preview.mp4");
    let receipt = run(json!({
        "action": "preview",
        "source": source,
        "output": output,
        "width": 64,
        "height": 32,
        "view_fov": 90,
    }));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["action"], "preview");
    assert_eq!(receipt["projection"], "equirectangular");
    assert_eq!(receipt["stereo"], "monoscopic");
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 32);
    assert_eq!(receipt["frames"], 8);
    assert_eq!(receipt["metadata_written"], false);
    let written = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_picture(&written, 64, 32, 8);
}

#[test]
fn still_writes_a_single_picture_as_a_png() {
    let work = Work::new("still");
    let source = plain_movie(&work, "source.mp4", 128, 64, 8);
    let output = work.file("still.png");
    let receipt = run(json!({
        "action": "still",
        "source": source,
        "output": output,
        "width": 64,
        "height": 32,
    }));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["action"], "still");
    let written = PathBuf::from(receipt["output"].as_str().unwrap());
    let bytes = fs::read(&written).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the still is a real PNG");
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 32);
    assert_eq!(receipt["frames"], 1);
}

#[test]
fn stabilize_measures_the_horizon_and_writes_metadata() {
    let work = Work::new("stabilize");
    // Eight pictures turned two degrees further every frame: a real roll.
    let source = spherical_movie(
        &work,
        "tilted.mp4",
        128,
        64,
        rotated_frames(128, 64, 8, 2.0),
        StereoLayout::Monoscopic,
    );
    let output = work.file("stabilized.mp4");
    let receipt = run(json!({
        "action": "stabilize",
        "source": source,
        "output": output,
    }));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["action"], "stabilize");
    assert_eq!(receipt["frames"], 8);
    assert_eq!(receipt["metadata_written"], true);
    let horizon = &receipt["horizon"];
    assert_eq!(horizon["corrections"], 8);
    let measured = horizon["measured_max_degrees"].as_f64().unwrap();
    assert!(measured > 0.0, "the tilted picture must carry a roll, got {measured}");
    let written = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_picture(&written, 128, 64, 8);
    // The metadata travelled through the container.
    let bytes = fs::read(&written).unwrap();
    let meta = read_spherical_meta(&bytes).expect("the output carries metadata");
    assert_eq!(meta.projection, Projection::Equirectangular);
    assert_eq!(meta.stereo, StereoLayout::Monoscopic);
}

#[test]
fn reframe_runs_between_view_keyframes() {
    let work = Work::new("reframe");
    let source = plain_movie(&work, "source.mp4", 128, 64, 10);
    let output = work.file("reframed.mp4");
    let receipt = run(json!({
        "action": "reframe",
        "source": source,
        "output": output,
        "width": 64,
        "height": 32,
        "view_keyframes": [
            {"millis": 0, "yaw": 0, "pitch": 0, "roll": 0, "fov": 90, "easing": "linear"},
            {"millis": 400, "yaw": 90, "pitch": 10, "roll": 0, "fov": 60, "easing": "smooth"}
        ]
    }));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["action"], "reframe");
    assert_eq!(receipt["frames"], 10);
    let written = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_picture(&written, 64, 32, 10);
}

#[test]
fn convert_carries_the_metadata_and_packs_stereo() {
    let work = Work::new("convert");
    let source = plain_movie(&work, "source.mp4", 128, 64, 6);
    // Convert to a packed side-by-side picture with the metadata written.
    let output = work.file("converted.mp4");
    let receipt = run(json!({
        "action": "convert",
        "source": source,
        "output": output,
        "stereo": "side_by_side",
        "write_metadata": true,
    }));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["action"], "convert");
    assert_eq!(receipt["stereo"], "side_by_side");
    assert_eq!(receipt["frames"], 6);
    assert_eq!(receipt["metadata_written"], true);
    let written = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_picture(&written, 128, 64, 6);
    let bytes = fs::read(&written).unwrap();
    let meta = read_spherical_meta(&bytes).expect("the output carries metadata");
    assert_eq!(meta.projection, Projection::Equirectangular);
    assert_eq!(meta.stereo, StereoLayout::SideBySide);

    // The same convert without the metadata writes none.
    let bare = work.file("bare.mp4");
    let receipt = run(json!({
        "action": "convert",
        "source": source,
        "output": bare,
        "write_metadata": false,
    }));
    assert_eq!(receipt["metadata_written"], false);
    let bytes = fs::read(&bare).unwrap();
    assert!(read_spherical_meta(&bytes).is_none(), "the bare convert carries none");
}

#[test]
fn the_error_paths_refuse_a_bad_request() {
    let work = Work::new("errors");
    let source = plain_movie(&work, "source.mp4", 128, 64, 6);

    // No source at all.
    let error = run_err(json!({"action": "inspect"}));
    assert!(error.contains("needs a source"), "{error}");

    // An unknown action.
    let error = run_err(json!({"action": "warp", "source": source}));
    assert!(error.contains("unknown action"), "{error}");

    // A field of view past the whole sphere.
    let error = run_err(json!({
        "action": "preview", "source": source, "view_fov": 200
    }));
    assert!(error.contains("view_fov"), "{error}");

    // An odd output width.
    let error = run_err(json!({
        "action": "preview", "source": source, "width": 63
    }));
    assert!(error.contains("width"), "{error}");

    // A start before the first picture.
    let error = run_err(json!({
        "action": "preview", "source": source, "start_seconds": -1.0
    }));
    assert!(error.contains("start_seconds"), "{error}");

    // A projection that is not a projection.
    let error = run_err(json!({
        "action": "convert", "source": source, "projection": "cylindrical"
    }));
    assert!(error.contains("projection") || error.contains("Unknown"), "{error}");

    // A source that is not a file.
    let error = run_err(json!({
        "action": "inspect", "source": work.file("missing.mp4")
    }));
    assert!(error.contains("cannot read") || error.contains("missing"), "{error}");
}

#[test]
fn a_second_run_replaces_its_own_output() {
    let work = Work::new("overwrite");
    let source = plain_movie(&work, "source.mp4", 128, 64, 6);
    let output = work.file("preview.mp4");
    for round in 0..2 {
        let receipt = run(json!({
            "action": "preview",
            "source": source,
            "output": output,
            "width": 64,
            "height": 32,
        }));
        assert_eq!(receipt["status"], "ok", "round {round}");
        assert_picture(&output, 64, 32, 6);
    }
}

#[test]
fn the_command_line_runs_the_operation() {
    let work = Work::new("cli");
    let source = plain_movie(&work, "source.mp4", 128, 64, 8);

    // Inspect over the command line.
    let receipt = work.cli("spherical_video", json!({"action": "inspect", "source": source}));
    assert_eq!(receipt["status"], "ok");
    assert_eq!(receipt["width"], 128);
    assert_eq!(receipt["height"], 64);

    // A preview over the command line.
    let output = work.file("cli-preview.mp4");
    let receipt = work.cli(
        "spherical_video",
        json!({
            "action": "preview",
            "source": source,
            "output": output,
            "width": 64,
            "height": 32,
        }),
    );
    assert_eq!(receipt["status"], "ok");
    assert_picture(&output, 64, 32, 8);

    // A refused request reports the reason and writes nothing.
    let refused = work.file("refused.mp4");
    let error = work.cli_fail(
        "spherical_video",
        &json!({"action": "preview", "source": source, "output": refused, "view_fov": 200})
            .to_string(),
    );
    assert!(error.contains("view_fov"), "{error}");
    assert!(!refused.exists(), "the refused run wrote a file");
}

#[test]
fn saved_settings_shape_the_operation() {
    let work = Work::new("settings");
    let source = plain_movie(&work, "source.mp4", 128, 64, 6);

    // An unknown key is refused and leaves the saved file untouched.
    let error = work.settings_fail(&["--settings-set", "spherical_video.nonsense=1"]);
    assert!(!error.is_empty(), "{error}");

    // A saved choice is refused when it is not a choice.
    let error = work.settings_fail(&["--settings-set", "spherical_video.projection=cylindrical"]);
    assert!(!error.is_empty(), "{error}");

    // A saved projection shapes the effective layout of a plain file.
    work.settings_json(&["--settings-set", "spherical_video.projection=half_equirectangular"]);
    let saved = work.settings_json(&["--settings-get", "spherical_video.projection"]);
    assert_eq!(
        saved["value"],
        json!("half_equirectangular"),
        "the saved setting: {saved}"
    );
    assert_eq!(saved["origin"], json!("user override"), "the saved origin: {saved}");
    let receipt = work.cli("spherical_video", json!({"action": "inspect", "source": source}));
    assert_eq!(receipt["effective"]["projection"], "half_equirectangular");

    // The saved field of view reaches the render.
    work.settings_json(&["--settings-set", "spherical_video.view_fov=100"]);
    let output = work.file("fov.mp4");
    let receipt = work.cli(
        "spherical_video",
        json!({"action": "preview", "source": source, "output": output, "width": 64, "height": 32}),
    );
    assert_eq!(receipt["status"], "ok");
    assert_picture(&output, 64, 32, 6);
}

#[test]
fn the_served_bridge_runs_the_operation_under_every_input_spelling() {
    let work = Work::new("served");
    let source = plain_movie(&work, "source.mp4", 128, 64, 6);
    let server = Server::start(&work);

    // The JSON-text spelling.
    let text_out = work.file("text.mp4");
    let receipt = server.tool(
        "spherical_video",
        json!({
            "action": "preview",
            "source": source,
            "output": text_out,
            "width": 64,
            "height": 32,
        }),
    );
    assert_eq!(receipt["status"], "ok");
    assert_picture(&text_out, 64, 32, 6);

    // The nested-object spelling.
    let object_out = work.file("object.mp4");
    let receipt = server.tool_object(
        "spherical_video",
        json!({
            "action": "preview",
            "source": source,
            "output": object_out,
            "width": 64,
            "height": 32,
        }),
    );
    assert_eq!(receipt["status"], "ok");
    assert_picture(&object_out, 64, 32, 6);

    // A refused call over the bridge reports the reason.
    let error = server.tool_fail(
        "spherical_video",
        json!({"action": "preview", "source": source, "view_fov": 200}),
    );
    assert!(error.contains("view_fov"), "{error}");
}