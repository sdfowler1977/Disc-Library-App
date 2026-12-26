//! Time remapping through CLI, MCP, ACP and A2A. Check the resulting files
//! with the product's readers, including picture timing and audio samples.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// The product modules, compiled into this harness by path.
// ---------------------------------------------------------------------------

use disc_library::{hevc_av1, memory_budget, overrides};

// Use the library's actual codecs, including nested HEVC decoder modules.
// Only the fixture encoder needs a topology here. The child process resolves
// its own saved resource policy when it executes the operation.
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
use media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use media_pipeline::types::MediaTags;

// ---------------------------------------------------------------------------
// Fixtures, written and read by the product's own code.
// ---------------------------------------------------------------------------

/// A moving-gradient picture with a two-tone audio track: real frames the
/// retiming engines have motion to find, and real samples to retime.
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
fn synth_movie(work: &Work, name: &str) -> PathBuf {
    let path = work.file(name);
    let clip = synth_clip(64, 32, 24, (25, 1), 48_000, 2, 8192, 0);
    footage::write(&path, &clip, 600).unwrap();
    path
}

/// A real EBML Matroska source: H.264 picture plus float PCM, written by the
/// shipped container writer.
fn mkv_source(work: &Work) -> PathBuf {
    let path = work.file("source.mkv");
    let clip = synth_clip(64, 32, 24, (25, 1), 48_000, 2, 8192, 5);
    container_input::write(&path, &clip, 400, &MediaTags::default()).unwrap();
    path
}

/// A real MPEG-2 elementary stream, not an MP4 and not a wrapper at all.
fn m2v_source(work: &Work) -> PathBuf {
    let path = work.file("source.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 24,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    assert!(
        bytes.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xB3]),
        "the elementary stream must carry a real MPEG-2 sequence header"
    );
    fs::write(&path, bytes).unwrap();
    path
}

/// The picture-and-count mirror of `sound::media_operation`: build the very
/// ramp the product builds from the very clip the product reads, and read the
/// counts the product's layout computes. Same code, same floating point.
fn expected_counts(source: &Clip, points: Option<&[(f64, f64)]>, speed: f64) -> (usize, usize) {
    use disc_library::time_remap::{Direction, RampSegment, RampShape, SpeedProfile, SpeedRamp};
    let media_rate = source.fps.0 as f64 / source.fps.1 as f64;
    let duration = (source.frames.len() as f64) / media_rate;
    let ramp = match points {
        None => SpeedRamp::constant(duration, speed).unwrap(),
        Some(points) => {
            let mut ramp = SpeedRamp::new();
            for (index, point) in points.iter().enumerate() {
                let end = points.get(index + 1).map(|next| next.0).unwrap_or(duration);
                let to = points.get(index + 1).map(|next| next.1).unwrap_or(point.1);
                ramp.push(RampSegment::Play {
                    start: point.0,
                    end,
                    direction: Direction::Forward,
                    profile: SpeedProfile::Ramp {
                        from: point.1,
                        to,
                        shape: RampShape::Linear,
                    },
                })
                .unwrap();
            }
            ramp
        }
    };
    let layout = ramp.layout();
    let video = (layout.output_duration() * media_rate).ceil() as usize;
    let audio = if source.audio.is_empty() {
        0
    } else {
        (layout.output_duration() * source.audio[0].sample_rate as f64).ceil() as usize
    };
    (video, audio)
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
            "time-remap-e2e-{}-{stamp}-{label}",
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
        envelope["result"].clone()
    }
    fn rpc(&self, path: &str, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(stream, "POST /{path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", self.addr, self.key.trim(), body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }
    /// The JSON-text input spelling.
    fn tool(&self, name: &str, input: Value) -> Value {
        self.checked(
            name,
            self.call_raw(name, json!({"input": input.to_string()})),
        )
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
// Real-container byte checks.
// ---------------------------------------------------------------------------

fn box_count(bytes: &[u8], kind: &[u8; 4]) -> usize {
    fn scan(bytes: &[u8], kind: &[u8; 4]) -> usize {
        let mut pos = 0;
        let mut count = 0;
        while pos + 8 <= bytes.len() {
            let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            if size < 8 || pos + size > bytes.len() {
                break;
            }
            let tag = &bytes[pos + 4..pos + 8];
            if tag == kind {
                count += 1;
            }
            if matches!(tag, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
                count += scan(&bytes[pos + 8..pos + size], kind);
            }
            pos += size;
        }
        count
    }
    scan(bytes, kind)
}
fn movie(path: &Path) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 100, "{} is empty", path.display());
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "{} is not a real MP4",
        path.display()
    );
    for kind in [b"ftyp", b"moov", b"mdat", b"stsz"] {
        assert!(
            box_count(&bytes, kind) > 0,
            "{} lacks {:?}",
            path.display(),
            kind
        );
    }
    assert!(
        box_count(&bytes, b"stsz") > 0 && sample_count(&bytes) > 0,
        "{} has no indexed media packets",
        path.display()
    );
    assert!(
        bytes.windows(4).any(|w| w == b"avc1"),
        "{} has no video stream",
        path.display()
    );
    bytes
}
fn sample_count(bytes: &[u8]) -> u64 {
    let mut pos = 0;
    let mut count = 0;
    while pos + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > bytes.len() {
            break;
        }
        let tag = &bytes[pos + 4..pos + 8];
        if tag == b"stsz" && size >= 20 {
            count += u64::from(u32::from_be_bytes(
                bytes[pos + 16..pos + 20].try_into().unwrap(),
            ));
        }
        if matches!(tag, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
            count += sample_count(&bytes[pos + 8..pos + size]);
        }
        pos += size;
    }
    count
}

/// Assert a receipt carries exactly the media-operation shape and nothing
/// else - no timestamps, no host names, no provenance beyond the output path.
fn assert_receipt_shape(receipt: &Value) {
    let keys: BTreeSet<&str> = receipt
        .as_object()
        .unwrap_or_else(|| panic!("the receipt is not an object: {receipt}"))
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        [
            "output",
            "video_frames",
            "audio_frames",
            "audio_tracks",
            "width",
            "height"
        ]
        .into_iter()
        .collect(),
        "the receipt leaked or dropped a field: {receipt}"
    );
}

/// Decode a written file through the product's own reader and pin the frames
/// and audio the receipt promised.
fn assert_decodes(path: &Path, source: &Clip, video: usize, audio: usize) {
    let decoded = footage::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        decoded.frames.len(),
        video,
        "{} frame count",
        path.display()
    );
    assert_eq!(decoded.width, source.width);
    assert_eq!(decoded.height, source.height);
    for frame in &decoded.frames {
        assert_eq!(frame.len(), source.width * source.height * 3);
    }
    assert!(
        decoded.frames.windows(2).any(|pair| pair[0] != pair[1]),
        "{} is frozen: the retimed picture never changes",
        path.display()
    );
    if audio == 0 {
        assert!(
            decoded.audio.is_empty(),
            "{} grew an audio track",
            path.display()
        );
    } else {
        assert_eq!(decoded.audio.len(), 1);
        // The MP4 sound track is AAC: the encoder emits whole 1024-sample
        // frames, so the decoded track carries the promised frames padded up
        // to the next frame boundary. The receipt pins the exact retimed
        // count; the file carries the frame-aligned one.
        assert_eq!(
            decoded.audio[0].frames(),
            audio.div_ceil(1024) * 1024,
            "{} audio does not match the retimed count",
            path.display()
        );
        assert_eq!(
            decoded.audio[0].sample_rate,
            source.audio[0].sample_rate,
            "{} changed the sample rate",
            path.display()
        );
    }
}

// ---------------------------------------------------------------------------
// The end-to-end tests.
// ---------------------------------------------------------------------------

#[test]
fn constant_speed_retimes_video_and_audio_through_the_cli() {
    let work = Work::new("constant-cli");
    let source = synth_movie(&work, "source.mp4");
    let src = footage::read(&source).unwrap();
    assert_eq!(src.frames.len(), 24);
    assert_eq!(src.audio.len(), 1);

    let output = work.file("fast.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": output, "speed": 2.0}),
    );
    assert_receipt_shape(&receipt);
    assert_eq!(receipt["output"], json!(output));
    let (video, audio) = expected_counts(&src, None, 2.0);
    assert_eq!(receipt["video_frames"], json!(video));
    assert_eq!(receipt["audio_frames"], json!(audio));
    assert_eq!(receipt["audio_tracks"], json!(1));
    assert_eq!(receipt["width"], json!(src.width));
    assert_eq!(receipt["height"], json!(src.height));

    let bytes = movie(&output);
    assert!(bytes.windows(4).any(|w| w == b"avc1"), "no video stream");
    assert!(bytes.windows(4).any(|w| w == b"soun"), "no sound track");
    assert!(bytes.windows(4).any(|w| w == b"mp4a"), "no AAC stream");
    assert_decodes(&output, &src, video, audio);

    // The audio really was retimed: the first frame survives the AAC round
    // trip within the codec's noise floor, and the length follows the speed.
    // The retiming map hands the output its
    // first frame from the source's first frame, so a zeroed or shifted head
    // would stand far outside this tolerance.
    let decoded = footage::read(&output).unwrap();
    let channels = src.audio[0].channels;
    for (channel, (&got, &want)) in decoded.audio[0].samples[..channels]
        .iter()
        .zip(&src.audio[0].samples[..channels])
        .enumerate()
    {
        assert!(
            (got - want).abs() < 1e-3,
            "the retimed audio lost its first frame at channel {channel}: {got} vs {want}"
        );
    }
    assert_ne!(
        decoded.audio[0].samples.len(),
        src.audio[0].samples.len(),
        "the audio length ignored the speed"
    );

    // Slowing down follows the same contract in the other direction.
    let slow = work.file("slow.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": slow, "speed": 0.5}),
    );
    assert_receipt_shape(&receipt);
    let (video, audio) = expected_counts(&src, None, 0.5);
    assert_eq!(receipt["video_frames"], json!(video));
    assert_eq!(receipt["audio_frames"], json!(audio));
    movie(&slow);
    assert_decodes(&slow, &src, video, audio);
}

#[test]
fn the_served_bridge_retimes_media_under_every_input_spelling() {
    let work = Work::new("rpc-spellings");
    let source = synth_movie(&work, "source.mp4");
    let src = footage::read(&source).unwrap();
    let server = Server::start(&work);
    let (video, audio) = expected_counts(&src, None, 2.0);

    // The JSON-text spelling.
    let text_out = work.file("text.mp4");
    let text_receipt = server.tool(
        "time_remap",
        json!({"source": source, "output": text_out, "speed": 2.0}),
    );
    assert_eq!(text_receipt["video_frames"], json!(video));
    assert_eq!(text_receipt["audio_frames"], json!(audio));
    movie(&text_out);
    assert_decodes(&text_out, &src, video, audio);

    // The nested-object spelling.
    let object_out = work.file("object.mp4");
    let object_receipt = server.tool_object(
        "time_remap",
        json!({"source": source, "output": object_out, "speed": 2.0}),
    );
    assert_eq!(object_receipt["video_frames"], json!(video));
    assert_eq!(object_receipt["audio_frames"], json!(audio));
    movie(&object_out);

    // The direct-arguments spelling.
    let direct_out = work.file("direct.mp4");
    let direct_receipt = server.tool_direct(
        "time_remap",
        json!({"source": source, "output": direct_out, "speed": 2.0}),
    );
    assert_eq!(direct_receipt["video_frames"], json!(video));
    assert_eq!(direct_receipt["audio_frames"], json!(audio));
    movie(&direct_out);

    // A refused call over the bridge writes no file either.
    let refused = work.file("refused.mp4");
    let error = server.tool_fail(
        "time_remap",
        json!({"source": source, "output": refused, "speed": 0.0}),
    );
    assert!(error.contains("speed must be positive"), "{error}");
    assert!(!refused.exists(), "the refused call wrote a file");
}

#[test]
fn speed_ramp_curves_follow_the_shipped_profile_math() {
    let work = Work::new("ramp");
    let source = synth_movie(&work, "source.mp4");
    let src = footage::read(&source).unwrap();
    // Each point names a source time and a duration ratio.
    let curve = [(0.0_f64, 4.0_f64), (0.48, 1.0)];
    let points = json!([
        {"at_seconds": curve[0].0, "speed": curve[0].1},
        {"at_seconds": curve[1].0, "speed": curve[1].1},
    ]);

    // The ramp result, mirrored from the shipped profile math.
    let output = work.file("ramp.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": output, "speed_points": points}),
    );
    assert_receipt_shape(&receipt);
    let (video, audio) = expected_counts(&src, Some(&curve), 1.0);
    assert_eq!(receipt["video_frames"], json!(video));
    assert_eq!(receipt["audio_frames"], json!(audio));
    movie(&output);
    assert_decodes(&output, &src, video, audio);

    // The curve sits strictly between the two constant-speed results, and a
    // constant `speed` riding along in the request does not override it.
    let constant_fast = expected_counts(&src, None, 4.0).0;
    let constant_slow = expected_counts(&src, None, 1.0).0;
    assert!(
        video > constant_slow && video < constant_fast,
        "the ramp left its constant-speed bounds: {video} not in ({constant_slow}, {constant_fast})"
    );
    let mixed = work.file("ramp-mixed.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": mixed, "speed": 4.0, "speed_points": points}),
    );
    assert_eq!(receipt["video_frames"], json!(video));
    assert_ne!(
        receipt["video_frames"],
        json!(constant_fast),
        "the constant speed overrode the curve"
    );

    // The same curve over the served bridge.
    let server = Server::start(&work);
    let rpc_out = work.file("ramp-rpc.mp4");
    let rpc_receipt = server.tool(
        "time_remap",
        json!({"source": source, "output": rpc_out, "speed_points": points}),
    );
    assert_eq!(rpc_receipt["video_frames"], json!(video));
    assert_eq!(rpc_receipt["audio_frames"], json!(audio));
    movie(&rpc_out);
    assert_decodes(&rpc_out, &src, video, audio);
}

#[test]
fn interpolation_modes_and_refinement_knobs_retime_real_media() {
    let work = Work::new("interpolation");
    let source = synth_movie(&work, "source.mp4");
    let src = footage::read(&source).unwrap();
    let (video, audio) = expected_counts(&src, None, 2.0);

    let blend = work.file("blend.mp4");
    let blend_receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": blend, "speed": 2.0,
               "interpolation": "blend", "refinements": 6,
               "search_radius": 9, "window_radius": 5}),
    );
    assert_eq!(blend_receipt["video_frames"], json!(video));
    assert_eq!(blend_receipt["audio_frames"], json!(audio));
    movie(&blend);
    assert_decodes(&blend, &src, video, audio);

    let motion = work.file("motion.mp4");
    let motion_receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": motion, "speed": 2.0,
               "interpolation": "motion", "refinements": 6,
               "search_radius": 9, "window_radius": 5}),
    );
    assert_eq!(motion_receipt["video_frames"], json!(video));
    assert_eq!(motion_receipt["audio_frames"], json!(audio));
    movie(&motion);
    assert_decodes(&motion, &src, video, audio);

    // The two engines retime the same clip differently; the counts and the
    // knobs agree, the pictures do not.
    assert_ne!(
        movie(&motion),
        movie(&blend),
        "motion compensation and blending produced the same picture"
    );

    // The knobs travel over the served bridge too.
    let server = Server::start(&work);
    let rpc_out = work.file("rpc-knobs.mp4");
    let rpc_receipt = server.tool(
        "time_remap",
        json!({"source": source, "output": rpc_out, "speed": 2.0,
               "interpolation": "motion", "refinements": 2,
               "search_radius": 5, "window_radius": 3}),
    );
    assert_eq!(rpc_receipt["video_frames"], json!(video));
    assert_eq!(rpc_receipt["audio_frames"], json!(audio));
    movie(&rpc_out);
    assert_decodes(&rpc_out, &src, video, audio);
}

#[test]
fn non_mp4_containers_are_not_refused() {
    let work = Work::new("containers");

    // A real MPEG-2 elementary stream: no MP4 anywhere in the input.
    let m2v = m2v_source(&work);
    let m2v_src = footage::read(&m2v).unwrap();
    assert!(m2v_src.audio.is_empty(), "the elementary stream grew sound");
    let m2v_out = work.file("m2v.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": m2v, "output": m2v_out, "speed": 2.0}),
    );
    assert_receipt_shape(&receipt);
    let (video, _) = expected_counts(&m2v_src, None, 2.0);
    assert_eq!(receipt["video_frames"], json!(video));
    assert_eq!(receipt["audio_frames"], json!(0));
    assert_eq!(receipt["audio_tracks"], json!(0));
    assert_eq!(receipt["width"], json!(m2v_src.width));
    movie(&m2v_out);
    assert_decodes(&m2v_out, &m2v_src, video, 0);

    // A real EBML Matroska source with sound, over the CLI and the bridge.
    let mkv = mkv_source(&work);
    let mkv_bytes = fs::read(&mkv).unwrap();
    assert_eq!(
        &mkv_bytes[..4],
        [0x1A, 0x45, 0xDF, 0xA3],
        "the source is not real EBML"
    );
    let mkv_src = footage::read(&mkv).unwrap();
    assert_eq!(mkv_src.frames.len(), 24);
    assert_eq!(mkv_src.audio.len(), 1);
    let mkv_out = work.file("mkv.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": mkv, "output": mkv_out, "speed": 2.0}),
    );
    assert_receipt_shape(&receipt);
    let (video, audio) = expected_counts(&mkv_src, None, 2.0);
    assert_eq!(receipt["video_frames"], json!(video));
    assert_eq!(receipt["audio_frames"], json!(audio));
    assert_eq!(receipt["audio_tracks"], json!(1));
    movie(&mkv_out);
    assert_decodes(&mkv_out, &mkv_src, video, audio);

    let server = Server::start(&work);
    let rpc_out = work.file("mkv-rpc.mp4");
    let rpc_receipt = server.tool(
        "time_remap",
        json!({"source": mkv, "output": rpc_out, "speed": 2.0}),
    );
    assert_eq!(rpc_receipt["video_frames"], json!(video));
    assert_eq!(rpc_receipt["audio_frames"], json!(audio));
    assert_eq!(rpc_receipt["audio_tracks"], json!(1));
    movie(&rpc_out);
    assert_decodes(&rpc_out, &mkv_src, video, audio);
}

#[test]
fn agent_requests_share_defaults_and_isolate_failed_renders() {
    let work = Work::new("agents");
    let source = m2v_source(&work);
    let clip = footage::read(&source).unwrap();
    let server = Server::start(&work);
    let catalog = server.rpc("mcp", "tools/list", json!({}));
    let schema = &catalog["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "time_remap")
        .unwrap()["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let props = &schema["properties"];
    assert_eq!(
        props["speed_points"]["items"]["required"],
        json!(["at_seconds", "speed"])
    );
    assert_eq!(
        props["speed_points"]["items"]["additionalProperties"],
        false
    );
    assert_eq!(props["interpolation"]["enum"], json!(["motion", "blend"]));
    assert_eq!(props["source_path"]["type"], "string");
    let session = server.rpc("acp", "session/new", json!({}));
    let id = session["result"]["sessionId"].as_str().unwrap();
    let prompt = |operation: &str, arguments: Value| {
        let text = json!({"operation":operation, "arguments":arguments}).to_string();
        server.rpc(
            "acp",
            "session/prompt",
            json!({
                "sessionId":id, "prompt":[{"type":"text","text":text}]
            }),
        )
    };
    let send = |message: &str, arguments: Value| {
        let text = json!({"operation":"time_remap","arguments":arguments}).to_string();
        server.rpc(
            "a2a",
            "message/send",
            json!({"message":{
                "kind":"message","role":"user","messageId":message,
                "parts":[{"kind":"text","text":text}]
            }}),
        )
    };
    for (key, value) in [
        ("speed", "0.5"),
        ("interpolation", "blend"),
        ("search_radius", "6"),
        ("window_radius", "2"),
    ] {
        let setting = format!("time_remap.{key}");
        let reply = prompt("settings_set", json!({"key":setting,"value":value}));
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
        let stored = server.tool_direct("settings_get", json!({"key":setting}));
        assert_eq!(
            stored["value"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| stored["value"].to_string()),
            value
        );
    }
    let refused = work.file("refused.mp4");
    let invalid =
        json!({"source":source,"output":refused,"speed_points":[{"at_seconds":0,"speed":0}]});
    for result in [
        prompt("time_remap", invalid.clone()),
        send("invalid", invalid),
    ] {
        assert_eq!(result["error"]["code"], -32602, "{result}");
        assert_eq!(
            result["error"]["message"], "Invalid speed_points",
            "{result}"
        );
        assert!(!refused.exists());
    }
    let acp = work.file("acp.mp4");
    let reply = prompt("time_remap", json!({"source_path":source, "output":acp}));
    assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
    let receipt: Value =
        serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["video_frames"], 12);
    assert_decodes(&acp, &clip, 12, 0);

    let a2a = work.file("task.mp4");
    let task = send(
        "valid",
        json!({"input":{"source":source, "output":a2a, "speed":1.5}}),
    );
    assert_eq!(task["result"]["status"]["state"], "completed", "{task}");
    let retrieved = server.rpc("a2a", "tasks/get", json!({"id":task["result"]["id"]}));
    let result = &retrieved["result"]["artifacts"][0]["parts"][0]["text"];
    let receipt: Value = serde_json::from_str(result.as_str().unwrap()).unwrap();
    assert_eq!(receipt["video_frames"], 36);
    assert_eq!(receipt["output"], json!(a2a));
    assert_decodes(&a2a, &clip, 36, 0);
    let cli = work.file("cli.mp4");
    work.cli(
        "time_remap",
        json!({"source":source, "output":cli, "speed":1.5, "interpolation":"blend"}),
    );
    assert_eq!(
        footage::read(&a2a).unwrap().frames,
        footage::read(&cli).unwrap().frames
    );
    assert_eq!(server.rpc("mcp", "ping", json!({}))["result"], json!({}));
    let caps = server.tool_direct("get_capabilities", json!({}));
    assert!(caps["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool == "time_remap"));
}

#[test]
fn render_queue_retimes_all_soundtracks_with_the_saved_step() {
    let work = Work::new("queue");
    let source = work.file("two-tracks.mp4");
    let mut clip = synth_clip(64, 32, 8, (25, 1), 48_000, 2, 15_360, 0);
    clip.audio[0].name = "Main".into();
    clip.audio[0].language = *b"eng";
    let mut alternate = clip.audio[0].clone();
    alternate.name = "Alternate".into();
    alternate.language = *b"fra";
    alternate.samples.iter_mut().for_each(|s| *s *= -1.0);
    clip.audio.push(alternate);
    footage::write(&source, &clip, 600).unwrap();
    let step = json!([{"operation":"time_remap","speed":1.5,"interpolation":"blend"}]);
    work.settings_json(&["--settings-set", &format!("pipeline.steps={step}")]);
    let stored = work.settings_json(&["--settings-get", "pipeline.steps"]);
    let steps: Value = serde_json::from_str(stored["value"].as_str().unwrap()).unwrap();
    assert_eq!(steps, step);
    let output = work.file("delivery.mp4");
    let result = work.cli(
        "render_queue",
        json!({"action":"render","source":source,
        "output":output,"steps":steps,"workers":1,"height":0,"bitrate_kbps":600}),
    );
    assert_eq!(result["state"], "completed", "{result}");
    assert_eq!(result["frames"], 12);
    let decoded = footage::read(&output).unwrap();
    assert_eq!(decoded.frames.len(), 12);
    assert_eq!(decoded.audio.len(), 2);
    assert_eq!(decoded.audio[0].name, "Main");
    assert_eq!(decoded.audio[1].name, "Alternate");
    assert_eq!(decoded.audio[1].language, *b"fra");
    assert_ne!(decoded.audio[0].samples, decoded.audio[1].samples);
    for track in decoded.audio {
        assert_eq!(track.frames(), 23 * 1024);
    }
}

#[test]
fn audio_settings_follow_environment_and_request_precedence_across_resource_modes() {
    let work = Work::new("resource-modes");
    let source = work.file("source.wav");
    wave(&source, 16);
    work.settings_json(&["--settings-set", "time_remap.speed=2"]);
    let run = |file: &str, speed: Option<f64>| {
        let output = work.file(file);
        let mut request = json!({"source":source,"output":output});
        if let Some(value) = speed {
            request["speed"] = json!(value);
        }
        let process = work
            .command()
            .env("DISC_LIBRARY_TIME_REMAP_SPEED", "0.5")
            .args(["--time-remap", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            process.status.success(),
            "{}",
            String::from_utf8_lossy(&process.stderr)
        );
        let result: Value = serde_json::from_slice(&process.stdout).unwrap();
        let decoded = audio_mastering::read_wave(&output).unwrap();
        assert_eq!(result["frames"], decoded.frames());
        decoded
    };
    let standard = run("standard.wav", None);
    assert_eq!(standard.frames(), 4096);
    for mode in ["performance", "yolo"] {
        work.settings_json(&["--settings-set", &format!("memory_budget.mode={mode}")]);
        let track = run(&format!("{mode}.wav"), None);
        assert_eq!(track.samples, standard.samples);
    }
    assert_eq!(run("explicit.wav", Some(1.5)).frames(), 12_288);
}

#[test]
fn audio_curve_retimes_real_samples_without_a_video_track() {
    let work = Work::new("audio-curve");
    let source = work.file("original.wav");
    wave(&source, 11);
    let output = work.file("stretched.wav");
    let points = json!([{"at_seconds":0,"speed":1},{"at_seconds":0.0625,"speed":2}]);
    let receipt = work.cli(
        "time_remap",
        json!({"source_path":source, "output":output,
        "speed_points":points,"format":"wav"}),
    );
    // 3,000 input samples at a mean ratio of 1.5, then 5,192 at 2.
    assert_eq!(receipt["frames"], 14_884);
    assert_eq!(receipt["detail"]["speed_points"], points);
    let decoded = audio_mastering::read_wave(&output).unwrap();
    let original = audio_mastering::read_wave(&source).unwrap();
    assert_eq!(
        (decoded.frames(), decoded.channels, decoded.sample_rate),
        (14_884, 2, 48_000)
    );
    for (out_frame, in_frame) in [(0, 0), (4500, 3000), (8500, 5000)] {
        for channel in 0..2 {
            assert!(
                (decoded.samples[out_frame * 2 + channel]
                    - original.samples[in_frame * 2 + channel])
                    .abs()
                    < 0.0001
            );
        }
    }
    let failed = work.file("invalid.wav");
    let server = Server::start(&work);
    let error = server.tool_fail(
        "time_remap",
        json!({"source":source,"output":failed,"speed_points":[null]}),
    );
    assert!(error.contains("Invalid speed point"), "{error}");
    assert!(!failed.exists());
    let second = work.file("second.wav");
    server.tool_direct(
        "time_remap",
        json!({"source":source,"output":second,"speed_points":points}),
    );
    assert_eq!(fs::read(second).unwrap(), fs::read(output).unwrap());
}

#[test]
fn strict_validation_refuses_before_writing_any_file() {
    let work = Work::new("validation");
    let source = synth_movie(&work, "source.mp4");
    let wav = work.file("audio.wav");
    wave(&wav, 0);
    let existing = work.file("existing.mp4");
    footage::write(
        &existing,
        &synth_clip(64, 32, 4, (25, 1), 48_000, 2, 1024, 1),
        600,
    )
    .unwrap();

    let mut refused = 0usize;
    let mut case = |input: Value, expected: &str| {
        refused += 1;
        let target = work.file(&format!("refused-{refused}.mp4"));
        let mut input = input;
        let output = {
            let object = input.as_object_mut().unwrap();
            object.insert("source".into(), json!(source));
            if !object.contains_key("output") && !object.contains_key("source_path") {
                object.insert("output".into(), json!(target));
            }
            object
                .get("output")
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let raw = input.to_string();
        let error = work.cli_fail("time_remap", &raw);
        assert!(
            error.contains(expected),
            "{raw}\nrefused with: {error}\nexpected: {expected}"
        );
        if let Some(out) = output {
            assert!(
                !Path::new(&out).exists(),
                "{raw} wrote a file before refusing"
            );
        }
    };

    // Speed and curve validation, on the media path and the WAV path.
    case(json!({"speed": 0.0}), "speed must be positive");
    case(json!({"speed": -1.0}), "speed must be positive");
    case(json!({"speed": "fast"}), "Invalid speed");
    case(json!({"speed": 1e30}), "Output duration overflow");
    case(json!({"speed_points": [[0, 1]]}), "Invalid speed point");
    case(
        json!({"speed_points": [{"at_seconds": 0}]}),
        "Invalid speed point",
    );
    case(
        json!({"speed_points": [{"at_seconds": 0, "speed": 1, "extra": true}]}),
        "Invalid speed point",
    );
    case(
        json!({"speed_points": [{"at_seconds": 0, "speed": 1}, {"at_seconds": 9, "speed": 1}]}),
        "Invalid speed point",
    );
    case(json!({"interpolation": 1}), "Unknown interpolation method");
    case(
        json!({"source_path": wav, "output": work.file("conflict.mp4")}),
        "Conflicting source",
    );
    case(json!({"unknown": 1}), "Unknown time_remap field");
    case(json!({"media": "yes"}), "Invalid media");
    case(json!({"bitrate_kbps": -1}), "Invalid bitrate_kbps");
    case(json!({"format": "wav"}), "requires MP4");
    case(
        json!({"speed_points": []}),
        "speed_points must not be empty",
    );
    case(
        json!({"speed_points": "no"}),
        "speed_points must be an array",
    );
    case(
        json!({"speed_points": [{"at_seconds": 0.5, "speed": 2.0}]}),
        "First speed point must start at zero",
    );
    case(
        json!({"speed_points": [{"at_seconds": 0.0, "speed": 2.0}, {"at_seconds": 0.0, "speed": 1.0}]}),
        "Speed points must increase",
    );
    case(
        json!({"speed_points": [{"at_seconds": 0.0, "speed": 0.0}]}),
        "Invalid speed point",
    );

    // Refinement-knob types and ranges.
    case(json!({"refinements": 1.5}), "Invalid refinements");
    case(json!({"refinements": "4"}), "Invalid refinements");
    case(json!({"search_radius": true}), "Invalid search_radius");
    case(json!({"window_radius": 1.5}), "Invalid window_radius");
    case(
        json!({"interpolation": "warp"}),
        "Unknown interpolation method",
    );

    // A fresh output path with an unsupported suffix is refused.
    case(
        json!({"output": work.file("bad-suffix.xyz")}),
        "Output requires a .mp4 path",
    );

    // Missing and conflicting paths. The two collision cases name paths that
    // already exist for their own reasons, so only the refusal is the proof.
    let bare = work.cli_fail(
        "time_remap",
        &json!({"output": work.file("no-source.mp4")}).to_string(),
    );
    refused += 1;
    assert!(
        bare.contains("Missing source"),
        "{bare} (refusal #{refused})"
    );
    let no_output = work.cli_fail("time_remap", &json!({"source": source}).to_string());
    refused += 1;
    assert!(
        no_output.contains("Missing output"),
        "{no_output} (refusal #{refused})"
    );
    let collide = work.cli_fail(
        "time_remap",
        &json!({"source": source, "output": source}).to_string(),
    );
    refused += 1;
    assert!(
        collide.contains("Output must be a new path, distinct from the sources"),
        "{collide} (refusal #{refused})"
    );
    let occupied = work.cli_fail(
        "time_remap",
        &json!({"source": source, "output": existing}).to_string(),
    );
    refused += 1;
    assert!(
        occupied.contains("Output must be a new path, distinct from the sources"),
        "{occupied} (refusal #{refused})"
    );

    // The audio-only path carries its own speed contract.
    let wav_target = work.file("refused-wav.wav");
    let wav_error = work.cli_fail(
        "time_remap",
        &json!({"source": wav, "output": wav_target, "speed": 0.0}).to_string(),
    );
    refused += 1;
    assert!(
        wav_error.contains("speed must be positive"),
        "{wav_error} (refusal #{refused})"
    );
    assert!(
        !wav_target.exists(),
        "the WAV path wrote a file before refusing"
    );

    // A malformed argument never reaches the operation at all.
    refused += 1;
    let malformed = work.cli_fail("time_remap", "not json");
    assert!(
        malformed.contains("Expected a JSON object"),
        "{malformed} (refusal #{refused})"
    );
    assert_eq!(refused, 31, "every refusal case ran");
    let duplicate = work.cli_fail("time_remap", r#"{"speed":1,"speed":2}"#);
    assert!(
        duplicate.to_lowercase().contains("duplicate"),
        "{duplicate}"
    );

    // The same refusals over the served bridge.
    let server = Server::start(&work);
    let bridge_out = work.file("bridge-refused.mp4");
    let error = server.tool_fail(
        "time_remap",
        json!({"source": source, "output": bridge_out, "interpolation": "warp"}),
    );
    assert!(error.contains("Unknown interpolation method"), "{error}");
    assert!(
        !bridge_out.exists(),
        "the bridge wrote a file before refusing"
    );
    let error = server.tool_fail(
        "time_remap",
        json!({"source": source, "output": work.file("bridge-refused-2.mp4"), "speed": "fast"}),
    );
    assert!(error.contains("Invalid speed"), "{error}");
}

#[test]
fn settings_registry_configures_time_remap_at_runtime() {
    let work = Work::new("settings");
    let source = synth_movie(&work, "source.mp4");
    let src = footage::read(&source).unwrap();

    // The refinements descriptor accepts a non-negative integer and reports
    // it back with its origin.
    let set = work.settings_json(&["--settings-set", "time_remap.refinements=8"]);
    assert_eq!(set["key"], json!("time_remap.refinements"));
    assert_eq!(set["value"], json!(8));
    let got = work.settings_json(&["--settings-get", "time_remap.refinements"]);
    assert_eq!(got["value"], json!(8));
    assert_ne!(
        got["origin"],
        json!("BuiltInDefault"),
        "the save did not stick"
    );

    // The descriptor's rule and type refuse the rest: the range refuses a
    // negative value by name, the integer type refuses non-numeric text.
    let error = work.settings_fail(&["--settings-set", "time_remap.refinements=-1"]);
    assert!(error.contains("time_remap.refinements"), "{error}");
    let error = work.settings_fail(&["--settings-set", "time_remap.refinements=abc"]);
    assert!(error.contains("whole number"), "{error}");

    // A saved operation default reaches a request that omits the field.
    let set = work.settings_json(&["--settings-set", "time_remap={\"speed\":2}"]);
    assert!(
        set["value"].as_str().unwrap_or_default().contains("speed"),
        "{set}"
    );
    let (video, audio) = expected_counts(&src, None, 2.0);
    let implicit = work.file("saved-default.mp4");
    let receipt = work.cli("time_remap", json!({"source": source, "output": implicit}));
    assert_eq!(
        receipt["video_frames"],
        json!(video),
        "the saved speed default did not reach the operation: {receipt}"
    );
    assert_eq!(receipt["audio_frames"], json!(audio));

    // An explicit request outranks the saved default.
    let (video, audio) = expected_counts(&src, None, 0.5);
    let explicit = work.file("explicit-request.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": explicit, "speed": 0.5}),
    );
    assert_eq!(
        receipt["video_frames"],
        json!(video),
        "the saved default overrode the explicit request: {receipt}"
    );
    assert_eq!(receipt["audio_frames"], json!(audio));

    // The settings travel over the served bridge too.
    let server = Server::start(&work);
    let set = server.tool_direct(
        "settings_set",
        json!({"key": "time_remap.refinements", "value": "6"}),
    );
    assert_eq!(set["key"], json!("time_remap.refinements"));
    assert_eq!(set["value"], json!(6));
    let got = server.tool_direct("settings_get", json!({"key": "time_remap.refinements"}));
    assert_eq!(got["key"], json!("time_remap.refinements"));
    assert_eq!(got["value"], json!(6));

    // Over the CLI a saved default that smuggles a request field is refused
    // at set time, before anything persists; the good default survives.
    let error = work.settings_fail(&["--settings-set", "time_remap={\"source\":\"somewhere\"}"]);
    assert!(error.contains("not as a saved default"), "{error}");
    let (video, audio) = expected_counts(&src, None, 2.0);
    let after = work.file("after-refused-default.mp4");
    let receipt = work.cli("time_remap", json!({"source": source, "output": after}));
    assert_eq!(
        receipt["video_frames"],
        json!(video),
        "the refused default changed the saved operation default: {receipt}"
    );
    assert_eq!(receipt["audio_frames"], json!(audio));

    // All entry points must refuse invalid defaults before persistence.
    let before = fs::read(work.file("studio.json")).unwrap();
    for (key, value) in [
        ("time_remap", r#"{"source":"somewhere"}"#),
        ("time_remap", r#"{"speed_points":[null]}"#),
        ("time_remap", r#"{"speed":0}"#),
        ("time_remap", r#"{"interpolation":"warp"}"#),
        ("time_remap", r#"{"refinements":4294967296}"#),
        ("time_remap", r#"{"speed":1,"speed":2}"#),
        ("time_remap.speed", "0"),
        ("time_remap.interpolation", "warp"),
        ("time_remap.window_radius", "-1"),
        ("time_remap.search_radius", "4294967296"),
        ("time_remap.refinements", "4294967296"),
        (
            "pipeline.steps",
            r#"[{"operation":"time_remap","speed_points":[]}]"#,
        ),
    ] {
        work.settings_fail(&["--settings-set", &format!("{key}={value}")]);
        let refused = server.call_raw("settings_set", json!({"key": key, "value": value}));
        assert_eq!(refused["isError"], true, "{key}={value}: {refused}");
        assert_eq!(fs::read(work.file("studio.json")).unwrap(), before);
    }
    let after = work.file("after-rejection.mp4");
    let result = server.tool_direct("time_remap", json!({"source_path":source, "output":after}));
    assert_eq!(result["video_frames"], video);
    assert_decodes(&after, &src, video, audio);
    work.settings_json(&[
        "--settings-set",
        r#"time_remap={"speed_points":[{"at_seconds":0,"speed":2}]}"#,
    ]);
    let output = work.file("constant-over-curve.mp4");
    let result = work.cli(
        "time_remap",
        json!({"source":source, "output":output, "speed":0.5}),
    );
    assert_eq!(result["video_frames"], 12);
    assert_eq!(footage::read(&output).unwrap().frames.len(), 12);
}

// ---------------------------------------------------------------------------
// The hand-written WAV the validation table feeds to the audio-only path.
// ---------------------------------------------------------------------------

fn wave(path: &Path, phase: usize) {
    let rate = 48_000u32;
    let frames = 8192usize;
    let mut bytes = Vec::with_capacity(44 + frames * 4);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
    for index in 0..frames {
        let value = (((index + phase) % 97) as i16 - 48) * 400;
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes.extend_from_slice(&(-value).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}
