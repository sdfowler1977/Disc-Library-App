//! Teleprompter overlay: a script that scrolls up over a picture, exercised
//! end to end over the command line and the served RPC surface.
//!
//! The fixture is a real recording written by the product's own encoder: an
//! H.264 picture with an AAC soundtrack. The prompter is burned into it with
//! the product's own renderer and read back with the product's own decoder, so
//! the picture is proved to survive the trip rather than merely reported. The
//! live session is driven from both surfaces, and every refusal is checked
//! for the scope it claims.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::aac::{AacEncoder, AacPcmStream};
use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{DecodedYuvFrame, H264EncoderConfig, RealH264Encoder};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FPS: u32 = 30;
const FRAMES: usize = 60;

/// The script the prompter scrolls.
const SCRIPT: &str = "WELCOME TO THE SHOW\nSOMEONE SAYS SOMETHING ELSE\nAND THE SHOW GOES ON";

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the build tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("teleprompter-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> Scratch {
    Scratch::new(label)
}

/// Builds the product command with the environment the tests run in.
fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir.join("xdg"));
    command.env("CUDA_VISIBLE_DEVICES", "");
    command.env("LIBVA_DRIVERS_PATH", "/nonexistent");
    command
}

/// Runs one teleprompter request over the command line and answers with the
/// receipt.
fn operation(dir: &Path, request: Value) -> Value {
    let output = process(dir)
        .args(["--teleprompter-overlay", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{request} gave no JSON receipt: {error}"))
}

/// Runs one teleprompter request over the command line and answers with the
/// refusal.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--teleprompter-overlay", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

// ---------------------------------------------------------------------------
// Fixture: a real recording with a real soundtrack.
// ---------------------------------------------------------------------------

/// Writes a real H.264 recording with an AAC soundtrack and answers with its
/// path.
fn write_recording(dir: &Path) -> PathBuf {
    let path = dir.join("recording.mp4");
    let width = WIDTH as usize;
    let height = HEIGHT as usize;
    let config = H264EncoderConfig::new(width, height, FPS, 900);
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer = Mp4Writer::create(&path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the recording writer creates");
    writer.set_picture_rate(FPS, 1).expect("picture rate");
    writer.set_video_config(encoder.avcc_record());
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    for frame in 0..FRAMES {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for column in 0..width {
                y[row * width + column] = (40 + ((row * 3 + column + frame * 7) % 160)) as u8;
            }
        }
        let u = vec![(112 + (frame % 16)) as u8; chroma_width * chroma_height];
        let v = vec![(144 - (frame % 16)) as u8; chroma_width * chroma_height];
        let pts_us = (frame as u64) * 1_000_000 / u64::from(FPS);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video sample written");
    }
    let rate = 44_100u32;
    let channels = 1u16;
    let mut pcm = Vec::new();
    let total_samples = (FRAMES as f64 / f64::from(FPS) * f64::from(rate)) as usize;
    for sample in 0..total_samples {
        let value = ((2.0 * std::f32::consts::PI * 440.0 * sample as f32 / rate as f32).sin()
            * 18_000.0) as i16;
        for _ in 0..channels {
            pcm.push(value);
        }
    }
    let audio_encoder = AacEncoder::new(rate, channels, 128);
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound 1",
        *b"eng",
        rate,
        channels,
        audio_encoder.audio_specific_config(),
    ));
    let mut stream = AacPcmStream::new(audio_encoder);
    for packet in stream.push(&pcm) {
        writer.set_audio_frame_samples(track, packet.samples_per_channel);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("audio sample written");
    }
    for packet in stream.finish() {
        writer.set_audio_frame_samples(track, packet.samples_per_channel);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("tail audio sample written");
    }
    writer.finish().expect("the recording finishes");
    path
}

/// Counts the bright pixels of the lower part of one decoded picture.
fn bright_pixels(frame: &DecodedYuvFrame) -> usize {
    let top = frame.height * 4 / 5;
    let mut count = 0;
    for row in top..frame.height {
        for column in 0..frame.width {
            if frame.y[row * frame.width + column] >= 190 {
                count += 1;
            }
        }
    }
    count
}

/// A digest of the lower part of one decoded picture, so two pictures can be
/// compared for the same pixels.
fn band_digest(frame: &DecodedYuvFrame) -> u64 {
    let top = frame.height * 4 / 5;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for row in top..frame.height {
        for column in 0..frame.width {
            hash ^= u64::from(frame.y[row * frame.width + column]);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Decodes a file with the product's own software decoder.
fn decode(path: &Path) -> analysis::VideoTrack {
    analysis::decode_video_software(path).unwrap_or_else(|error| panic!("{path:?}: {error}"))
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation reports what it read.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_reports_its_configuration() {
    let dir = scratch("report");
    let receipt = operation(dir.path(), json!({"action": "report"}));
    assert_eq!(receipt["operation"], json!("teleprompter_overlay"));
    assert_eq!(
        receipt["actions"],
        json!([
            "report",
            "preview",
            "render",
            "start",
            "pause",
            "resume",
            "restart",
            "status",
            "stop"
        ])
    );
    assert_eq!(receipt["alignments"], json!(["left", "center", "right"]));
    let config = &receipt["config"];
    assert_eq!(config["alignment"], json!("center"));
    assert_eq!(config["font_size"], json!(6));
    assert_eq!(config["text_color"], json!("#FFFFFF"));
    assert_eq!(config["mirror"], json!(false));

    // A request changes the configuration the report answers with.
    let tuned = operation(
        dir.path(),
        json!({"action": "report", "speed": 2.5, "alignment": "left", "mirror": true}),
    );
    assert_eq!(tuned["config"]["speed"], json!(2.5));
    assert_eq!(tuned["config"]["alignment"], json!("left"));
    assert_eq!(tuned["config"]["mirror"], json!(true));
}

// ---------------------------------------------------------------------------
// The prompter is burned into a new video.
// ---------------------------------------------------------------------------

#[test]
fn the_prompter_is_burned_into_a_video_that_keeps_the_original() {
    let dir = scratch("render");
    let source = write_recording(dir.path());
    let source_bytes = fs::read(&source).unwrap();
    let output = dir.path().join("prompter.mp4");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "speed": 1.0,
        }),
    );
    assert_eq!(receipt["action"], json!("render"));
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    assert_eq!(receipt["frames"], json!(FRAMES as u64));
    assert!(receipt["audio_samples"].as_u64().unwrap() > 0);
    assert_eq!(receipt["source_unchanged"], json!(true));
    assert!(output.is_file(), "the rendered video must exist");

    // The original recording is untouched.
    assert_eq!(fs::read(&source).unwrap(), source_bytes);

    // The rendered video holds the same number of pictures at the same size.
    let rendered = decode(&output);
    assert_eq!(rendered.frames.len(), FRAMES);
    assert_eq!(
        (rendered.width, rendered.height),
        (WIDTH as usize, HEIGHT as usize)
    );

    // The prompter band carries script pixels the original did not have.
    let original = decode(&source);
    let bright_before = bright_pixels(&original.frames[0]);
    let bright_after = bright_pixels(&rendered.frames[0]);
    assert!(
        bright_after > bright_before + 50,
        "the prompter must draw script pixels (before={bright_before}, after={bright_after})"
    );

    // The script travels: the band holds different pixels later on.
    assert_ne!(
        band_digest(&rendered.frames[0]),
        band_digest(&rendered.frames[30]),
        "the script must scroll over the picture"
    );
}

#[test]
fn the_render_honours_the_worker_count_it_is_given() {
    let dir = scratch("render-workers");
    let source = write_recording(dir.path());

    // An explicit worker count is taken as asked rather than clamped.
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": dir.path().join("workers.mp4").to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "workers": 3,
        }),
    );
    assert_eq!(receipt["workers"], json!(3));

    // Without one, every available resource is used.
    let cores = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": dir.path().join("yolo.mp4").to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "yolo": true,
        }),
    );
    assert_eq!(receipt["workers"], json!(cores));
}

#[test]
fn the_rendered_video_keeps_the_original_soundtrack() {
    let dir = scratch("render-audio");
    let source = write_recording(dir.path());
    let output = dir.path().join("prompter.mp4");
    operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
        }),
    );

    let tracks = |path: &Path| {
        disc_library::media_pipeline::mp4::read_tracks(path).expect("the tracks are read")
    };
    let source_audio = tracks(&source)
        .into_iter()
        .find(|track| track.handler == *b"soun")
        .expect("the source holds a soundtrack");
    let rendered_audio = tracks(&output)
        .into_iter()
        .find(|track| track.handler == *b"soun")
        .expect("the rendered video holds the soundtrack");
    assert_eq!(
        rendered_audio.sizes.len(),
        source_audio.sizes.len(),
        "the soundtrack must ride along unchanged"
    );
    assert_eq!(rendered_audio.sample_rate, source_audio.sample_rate);
    assert_eq!(rendered_audio.channels, source_audio.channels);
}

#[test]
fn a_mirrored_prompter_draws_the_script_the_other_way_round() {
    let dir = scratch("render-mirror");
    let source = write_recording(dir.path());

    let plain = dir.path().join("plain.mp4");
    let mirrored = dir.path().join("mirrored.mp4");
    for (output, mirror) in [(&plain, false), (&mirrored, true)] {
        operation(
            dir.path(),
            json!({
                "action": "render",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "text": "ABCDEFGH",
                "font_size": 4,
                "alignment": "left",
                "mirror": mirror,
            }),
        );
    }
    let plain_frames = decode(&plain).frames;
    let mirrored_frames = decode(&mirrored).frames;

    // The script is drawn in a different place when the prompter is mirrored.
    let column_of = |frame: &DecodedYuvFrame| {
        let top = frame.height * 4 / 5;
        (0..frame.width).find(|column| frame.y[top * frame.width + column] >= 190)
    };
    assert_ne!(
        column_of(&plain_frames[0]),
        column_of(&mirrored_frames[0]),
        "the mirrored prompter must draw the script the other way round"
    );
}

// ---------------------------------------------------------------------------
// The prompter previews as a still picture.
// ---------------------------------------------------------------------------

#[test]
fn the_prompter_previews_as_a_still_picture() {
    let dir = scratch("preview");
    let source = write_recording(dir.path());
    let preview = dir.path().join("preview.png");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": preview.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "at_ms": 0,
        }),
    );
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    let bytes = fs::read(&preview).expect("the preview exists");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the preview is a PNG");
    assert!(bytes.len() > 1000, "the preview holds a picture");

    // A preview without a source is drawn on a neutral picture of the size
    // that was asked for.
    let plain = dir.path().join("plain.png");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "output": plain.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(receipt["width"], json!(320));
    assert_eq!(receipt["height"], json!(180));
    assert!(plain.is_file(), "the plain preview exists");
}

// ---------------------------------------------------------------------------
// The live session.
// ---------------------------------------------------------------------------

#[test]
fn the_live_session_runs_pauses_and_resumes() {
    let dir = scratch("session");
    let started = operation(
        dir.path(),
        json!({"action": "start", "session": "prompter", "text": SCRIPT, "speed": 2.0}),
    );
    assert_eq!(started["session"]["state"], json!("running"));
    assert_eq!(started["session"]["config"]["speed"], json!(2.0));

    let paused = operation(dir.path(), json!({"action": "pause", "session": "prompter"}));
    assert_eq!(paused["session"]["state"], json!("paused"));
    let held = paused["session"]["elapsed_ms"].as_u64().unwrap();

    let status = operation(dir.path(), json!({"action": "status", "session": "prompter"}));
    assert_eq!(status["session"]["state"], json!("paused"));
    assert_eq!(
        status["session"]["elapsed_ms"].as_u64().unwrap(),
        held,
        "a paused session must not travel"
    );

    let resumed = operation(dir.path(), json!({"action": "resume", "session": "prompter"}));
    assert_eq!(resumed["session"]["state"], json!("running"));

    let restarted = operation(dir.path(), json!({"action": "restart", "session": "prompter"}));
    assert_eq!(restarted["session"]["state"], json!("running"));
    assert!(
        restarted["session"]["elapsed_ms"].as_u64().unwrap() < held + 1_000,
        "a restarted session starts over"
    );

    let stopped = operation(dir.path(), json!({"action": "stop", "session": "prompter"}));
    assert_eq!(stopped["stopped"], json!(true));
    let refusal = refused(dir.path(), json!({"action": "status", "session": "prompter"}));
    assert!(
        refusal.contains("session"),
        "a stopped session must be gone: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The scoped failures.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_refuses_a_scoped_failure() {
    let dir = scratch("refusals");
    let source = write_recording(dir.path());
    let output = dir.path().join("prompter.mp4");

    // A render without a source names the source.
    let no_source = refused(dir.path(), json!({"action": "render"}));
    assert!(no_source.contains("source"), "{no_source}");

    // A render over a source that is not there names the path.
    let missing = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": dir.path().join("absent.mp4").to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
        }),
    );
    assert!(missing.contains("absent.mp4"), "{missing}");

    // An unknown action names itself.
    let unknown = refused(dir.path(), json!({"action": "wobble"}));
    assert!(unknown.contains("wobble"), "{unknown}");

    // A colour that is not a colour is refused.
    let colour = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "text_color": "green",
        }),
    );
    assert!(colour.contains("#RRGGBB"), "{colour}");

    // An existing output is not replaced unless the caller says so.
    fs::write(&output, b"held").unwrap();
    let held = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
        }),
    );
    assert!(held.contains("already exists"), "{held}");
    assert_eq!(fs::read(&output).unwrap(), b"held", "the output is untouched");

    // With overwrite the output is replaced.
    operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "overwrite": true,
        }),
    );
    assert_eq!(
        decode(&output).frames.len(),
        FRAMES,
        "the output was replaced"
    );
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("rpc");
    let source = write_recording(dir.path());
    let server = Serve::start_in(dir.path());

    // The operation is advertised with a closed schema.
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("teleprompter_overlay"))
        .unwrap_or_else(|| panic!("the operation is not served: {listed}"));
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("Teleprompter")),
        "the served tool must carry the operation's description: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema must forbid additionalProperties: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["action"]["enum"],
        json!([
            "report",
            "preview",
            "render",
            "start",
            "pause",
            "resume",
            "restart",
            "status",
            "stop"
        ]),
        "the served schema must carry the actions: {tool}"
    );
    for field in [
        "source",
        "output",
        "text",
        "speed",
        "font_size",
        "alignment",
        "mirror",
    ] {
        assert!(
            tool["inputSchema"]["properties"][field].is_object(),
            "the served schema must carry {field}: {tool}"
        );
    }

    // The served report is the report the command line gave.
    let served = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "report", "speed": 3.0}}),
    );
    assert_eq!(served["operation"], json!("teleprompter_overlay"));
    assert_eq!(served["config"]["speed"], json!(3.0));

    // The served render burns the prompter just as the command line does.
    let output = dir.path().join("rpc.mp4");
    let rendered = server.structured(
        "teleprompter_overlay",
        json!({
            "input": {
                "action": "render",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "text": SCRIPT,
                "font_size": 4,
            }
        }),
    );
    assert_eq!(rendered["frames"], json!(FRAMES as u64));
    assert!(output.is_file(), "the served render wrote the video");
    assert!(
        bright_pixels(&decode(&output).frames[0]) > 50,
        "the served render drew the script"
    );

    // A refusal reaches the caller as an error rather than as a receipt.
    let refused_call = server.call(
        "teleprompter_overlay",
        json!({"input": {"action": "render"}}),
    );
    assert_eq!(refused_call["isError"], json!(true), "{refused_call}");
    assert!(
        refused_call.to_string().contains("source"),
        "the refusal must name the source: {refused_call}"
    );
}

#[test]
fn the_live_session_is_served_over_rpc() {
    let dir = scratch("rpc-session");
    let server = Serve::start_in(dir.path());
    let started = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "start", "session": "rpc-prompter", "text": SCRIPT}}),
    );
    assert_eq!(started["session"]["state"], json!("running"));
    let paused = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "pause", "session": "rpc-prompter"}}),
    );
    assert_eq!(paused["session"]["state"], json!("paused"));
    let stopped = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "stop", "session": "rpc-prompter"}}),
    );
    assert_eq!(stopped["stopped"], json!(true));
}

// ---------------------------------------------------------------------------
// The widget and the settings registry.
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_carries_the_operation() {
    const WIDGET: &str = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(WIDGET).expect("the widget parses");
    assert_eq!(
        document["content_digest"].as_str(),
        Some(disc_library::capture_studio_widgets::canonical_digest(WIDGET).as_str()),
        "the widget digest covers the document"
    );
    let entry = &document["controls"]["teleprompter_overlay"];
    assert!(entry.is_object(), "the widget carries the operation");
    assert_eq!(entry["label"], json!("Teleprompter overlay"));
    assert_eq!(
        entry["actions"],
        json!([
            "report",
            "preview",
            "render",
            "start",
            "pause",
            "resume",
            "restart",
            "status",
            "stop"
        ])
    );
    let fields = entry["fields"].as_array().unwrap();
    for field in [
        "source:path",
        "output:path",
        "text:text",
        "speed:float",
        "font_size:uint",
        "alignment:choice:left|center|right",
        "mirror:bool",
    ] {
        assert!(
            fields.contains(&json!(field)),
            "the widget must carry {field}: {fields:?}"
        );
    }
}

#[test]
fn the_settings_registry_carries_the_operation() {
    let operation = disc_library::settings_registry::OPERATIONS
        .iter()
        .find(|(key, _, _)| *key == "teleprompter_overlay")
        .expect("the registry carries the operation");
    assert!(operation.1.contains("Teleprompter"));
    let defaults: Value = serde_json::from_str(operation.2).expect("the defaults parse");
    assert_eq!(defaults["font_size"], json!(6));
    assert_eq!(defaults["alignment"], json!("center"));
}
