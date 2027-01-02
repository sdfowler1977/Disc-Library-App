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
#[path = "../src/color_scopes.rs"]
mod color_scopes;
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

/// The six pictures span exactly fifteen 30000/1001 frames and 24,024
/// samples at 48 kHz. Luma advances by 1000 codes per 1001/60000 second.
fn variable_movie(work: &Work, pcm: &[i32]) -> PathBuf {
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    use media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer};

    let path = work.file("variable.mov");
    let mut writer = Mp4Writer::create(&path, 32, 16, 12, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(60_000, 1001).unwrap();
    writer.set_video_codec(*b"Y416", [0; 4], Vec::new());
    let audio = (!pcm.is_empty())
        .then(|| writer.add_audio(AudioTrackSpec::pcm("Sound", *b"eng", 48_000, 2, 24)));
    for level in [10_001, 13_001, 17_001, 23_001, 30_001, 38_001] {
        let frame = YuvPicture::new(
            32,
            16,
            16,
            ChromaSubsampling::Yuv444,
            ColorMetadata::bt709(),
            vec![level; 32 * 16],
            vec![24_001; 32 * 16],
            vec![40_003; 32 * 16],
            None,
        )
        .unwrap();
        let (_, packed) = footage::pack_yuv16(&frame).unwrap();
        writer.write_video_sample(&packed, true).unwrap();
    }
    writer
        .set_video_durations(&[3003, 4004, 6006, 7007, 8008, 2002])
        .unwrap();
    if let Some(track) = audio {
        assert_eq!(pcm.len(), 24_024 * 2);
        for samples in pcm.chunks(1024 * 2) {
            let mut bytes = Vec::with_capacity(samples.len() * 3);
            for sample in samples {
                bytes.extend_from_slice(&sample.to_be_bytes()[1..]);
            }
            writer
                .write_audio_sample_with_duration(track, &bytes, (samples.len() / 2) as u32)
                .unwrap();
        }
    }
    writer.finish().unwrap();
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
            .set_read_timeout(Some(Duration::from_secs(180)))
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

/// Assert a receipt carries exactly the media-operation shape and R20
/// execution telemetry, and nothing else - no wall-clock timestamps, no host
/// names, no user names, no provenance beyond the output path.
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
            "height",
            "execution",
        ]
        .into_iter()
        .collect(),
        "the receipt leaked or dropped a field: {receipt}"
    );
    let exec = receipt["execution"]
        .as_object()
        .unwrap_or_else(|| panic!("receipt execution telemetry is not an object: {receipt}"));
    let exec_keys: BTreeSet<&str> = exec.keys().map(String::as_str).collect();
    assert_eq!(
        exec_keys,
        [
            "timing",
            "device_id",
            "device_name",
            "engine",
            "accelerator_requested",
            "discovered_accelerators",
            "discovered_devices",
            "executed_devices",
            "topology",
            "pipeline_stages",
            "workers",
            "simd_tier",
            "residency",
            "audio_residency",
            "memory_policy",
            "memory_ceiling_bytes",
            "planned_working_set_bytes",
            "peak_working_set_bytes",
            "process_memory_measured",
            "process_working_set_bytes",
            "process_peak_working_set_bytes",
            "chunk_frames",
            "bytes_read",
            "video_render_bytes",
            "motion_compute_bytes",
            "audio_compute_bytes",
            "codec_encode_input_bytes",
            "codec_encode_output_bytes",
            "accelerator_compute_bytes",
            "bytes_computed",
            "bytes_written",
            "bytes_processed",
            "host_device_transfers",
            "host_device_transfer_bytes",
            "accelerator_dispatches",
            "fallback_used",
            "fallback_reason",
            "elapsed_us",
            "precision",
        ]
        .into_iter()
        .collect(),
        "execution telemetry leaked or dropped a field: {receipt}"
    );
    assert!(
        !exec["device_id"].as_str().unwrap_or("").is_empty(),
        "execution.device_id must be non-empty: {receipt}"
    );
    assert!(
        !exec["device_name"].as_str().unwrap_or("").is_empty(),
        "execution.device_name must be non-empty: {receipt}"
    );
    assert!(
        !exec["engine"].as_str().unwrap_or("").is_empty(),
        "execution.engine must be non-empty: {receipt}"
    );
    assert!(
        exec["discovered_devices"].is_array(),
        "execution.discovered_devices must be an array: {receipt}"
    );
    for dev in exec["discovered_devices"].as_array().unwrap() {
        for key in [
            "id",
            "name",
            "backend",
            "unified_memory",
            "numa_node",
            "media_engines",
            "peer_paths",
            "interconnect",
            "cache_coherency_domain",
            "fabric",
            "self_owned_execution_verified",
        ] {
            assert!(
                dev.get(key).is_some(),
                "discovered_devices row missing R20 topology field {key}: {dev}"
            );
        }
    }
    assert!(
        exec["executed_devices"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty()),
        "execution.executed_devices must record executed devices: {receipt}"
    );
    let topo = exec["topology"]
        .as_object()
        .unwrap_or_else(|| panic!("execution.topology must be an object: {receipt}"));
    assert!(
        topo["cpu"]["numa_nodes"].as_u64().unwrap_or(0) >= 1,
        "execution.topology.cpu.numa_nodes must be >= 1: {receipt}"
    );
    assert!(
        topo["cpu"]["logical_cores"].as_u64().unwrap_or(0) >= 1,
        "execution.topology.cpu.logical_cores must be >= 1: {receipt}"
    );
    assert!(
        topo["cpu"]["isa_extensions"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "execution.topology.cpu.isa_extensions must be non-empty: {receipt}"
    );
    assert!(
        !topo["fabric"].as_str().unwrap_or("").is_empty(),
        "execution.topology.fabric must be non-empty: {receipt}"
    );
    assert_eq!(
        topo["external_sdk_dependencies"],
        json!([]),
        "execution.topology.external_sdk_dependencies must be empty under R1/R20: {receipt}"
    );
    let stages = exec["pipeline_stages"]
        .as_array()
        .unwrap_or_else(|| panic!("execution.pipeline_stages must be an array: {receipt}"));
    assert_eq!(
        stages.len(),
        5,
        "execution.pipeline_stages must report all 5 video pipeline stages: {receipt}"
    );
    assert!(
        exec["workers"].as_u64().unwrap_or(0) >= 1,
        "execution.workers must be >= 1: {receipt}"
    );
    assert!(
        exec["chunk_frames"].as_u64().unwrap_or(0) >= 1,
        "execution.chunk_frames must be >= 1: {receipt}"
    );
    assert!(
        matches!(
            exec["audio_residency"].as_str(),
            Some("none" | "in-memory" | "disk-spooled")
        ),
        "execution.audio_residency must be valid: {receipt}"
    );
    let b_read = exec["bytes_read"].as_u64().unwrap_or(0);
    let b_vid = exec["video_render_bytes"].as_u64().unwrap_or(0);
    let b_mot = exec["motion_compute_bytes"].as_u64().unwrap_or(0);
    let b_aud = exec["audio_compute_bytes"].as_u64().unwrap_or(0);
    let b_cin = exec["codec_encode_input_bytes"].as_u64().unwrap_or(0);
    let b_cout = exec["codec_encode_output_bytes"].as_u64().unwrap_or(0);
    let b_acc = exec["accelerator_compute_bytes"].as_u64().unwrap_or(0);
    let b_comp = exec["bytes_computed"].as_u64().unwrap_or(0);
    let b_written = exec["bytes_written"].as_u64().unwrap_or(0);
    let b_total = exec["bytes_processed"].as_u64().unwrap_or(0);
    assert!(b_read > 0, "execution.bytes_read must be measured > 0: {receipt}");
    assert!(b_written > 0, "execution.bytes_written must be measured > 0: {receipt}");
    assert!(
        b_cin > 0 && b_cout > 0,
        "execution must measure non-zero codec_encode_input_bytes and codec_encode_output_bytes: {receipt}"
    );
    assert_eq!(
        b_comp,
        b_vid
            .saturating_add(b_mot)
            .saturating_add(b_aud)
            .saturating_add(b_cin)
            .saturating_add(b_cout)
            .saturating_add(b_acc),
        "execution.bytes_computed must equal sum of measured stage/codec/accelerator compute bytes: {receipt}"
    );
    assert_eq!(
        b_total,
        b_read.saturating_add(b_comp).saturating_add(b_written),
        "execution.bytes_processed must equal bytes_read + bytes_computed + bytes_written: {receipt}"
    );
    let proc_measured = exec["process_memory_measured"]
        .as_bool()
        .expect("process_memory_measured must be bool");
    if proc_measured {
        assert!(
            exec["process_working_set_bytes"].as_u64().unwrap_or(0) > 0,
            "execution.process_working_set_bytes must be > 0 when measured: {receipt}"
        );
        assert!(
            exec["process_peak_working_set_bytes"].as_u64().unwrap_or(0) > 0,
            "execution.process_peak_working_set_bytes must be > 0 when measured: {receipt}"
        );
    } else {
        assert!(
            exec["process_working_set_bytes"].is_null()
                && exec["process_peak_working_set_bytes"].is_null(),
            "unmeasured process memory must be null, never fabricated zero: {receipt}"
        );
    }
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
        let msg = result["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.starts_with("Invalid speed_points") && msg.contains("speed_points[0].speed"),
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
    // Default pitch-preserving mode produces non-silent stereo audio of exact length.
    let energy: f64 = decoded.samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    assert!(energy > 1.0, "pitch-preserving retimed audio lost energy");

    // Explicit `audio_mode: "resample"` preserves exact varispeed sample mapping.
    let resampled_path = work.file("resampled.wav");
    let resample_receipt = work.cli(
        "time_remap",
        json!({"source_path":source, "output":resampled_path,
        "speed_points":points,"format":"wav","audio_mode":"resample"}),
    );
    assert_eq!(resample_receipt["frames"], 14_884);
    let resampled = audio_mastering::read_wave(&resampled_path).unwrap();
    for (out_frame, in_frame) in [(0, 0), (4500, 3000), (8500, 5000)] {
        for channel in 0..2 {
            assert!(
                (resampled.samples[out_frame * 2 + channel]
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
    case(json!({"format": "wav"}), "requires a video container");
    case(
        json!({"bitrate_kbps": 4000, "max_bitrate_kbps": 2000}),
        "max_bitrate_kbps",
    );
    case(json!({"rate_control": "magic"}), "Unknown rate_control");
    case(json!({"video_codec": "bogus"}), "Unknown video_codec");
    case(json!({"audio_codec": "bogus"}), "Unknown audio_codec");
    case(json!({"audio_mode": "bogus"}), "Unknown audio_mode");
    case(json!({"direction": "sideways"}), "Unknown direction");
    case(json!({"ramp_shape": "zigzag"}), "Unknown ramp_shape");
    case(json!({"bit_depth": 9}), "Invalid bit_depth");
    case(json!({"chroma": "411"}), "Unknown chroma");
    case(
        json!({"cfr": false, "target_fps": "30000/1001"}),
        "target_fps",
    );
    case(json!({"qp": 99}), "Invalid qp");
    case(json!({"crf": 60.0}), "Invalid crf");
    case(json!({"passes": 3}), "Invalid passes");
    case(json!({"accelerator": "quantum"}), "Unknown accelerator");
    case(json!({"audio_resync": "guess"}), "Unknown audio_resync");
    case(json!({"video_codec": "v210"}), "requires MOV");
    case(json!({"video_codec": "vp8"}), "requires WebM");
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
        "Unsupported video output",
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
    assert_eq!(refused, 48, "every refusal case ran");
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

fn tone_wave(path: &Path, freq_hz: f64, frames: usize) {
    let rate = 48_000u32;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * std::f64::consts::PI * freq_hz * i as f64 / f64::from(rate)).sin() as f32 * 0.4;
        samples.push(s);
        samples.push(s);
    }
    let track = Soundtrack::new(rate, 2, samples);
    audio_mastering::write_wave(path, &track, audio_mastering::WaveFormat::Float32).unwrap();
}

fn spectral_strength(samples: &[f32], channels: usize, freq_hz: f64, rate: f64) -> f64 {
    let n = samples.len() / channels.max(1);
    let mut real = 0.0f64;
    let mut imag = 0.0f64;
    for i in 0..n {
        let s = f64::from(samples[i * channels]);
        let angle = 2.0 * std::f64::consts::PI * freq_hz * i as f64 / rate;
        real += s * angle.cos();
        imag -= s * angle.sin();
    }
    real.hypot(imag) / (n.max(1) as f64)
}

#[test]
fn multi_container_and_multitrack_audio_export_round_trips() {
    let work = Work::new("multi-container");
    let source = work.file("six-track.mp4");
    let mut clip = synth_clip(64, 32, 8, (25, 1), 48_000, 2, 15_360, 0);
    clip.audio[0].name = "Track 1".into();
    clip.audio[0].language = *b"eng";
    for (idx, lang) in [b"fra", b"deu", b"spa", b"ita", b"jpn"].iter().enumerate() {
        let mut tr = clip.audio[0].clone();
        tr.name = format!("Track {}", idx + 2);
        tr.language = **lang;
        clip.audio.push(tr);
    }
    footage::write(&source, &clip, 800).unwrap();

    // 1. QuickTime MOV with PCM audio preserving all 6 audio tracks
    let mov_out = work.file("out.mov");
    let r_mov = work.cli(
        "time_remap",
        json!({"source": source, "output": mov_out, "speed": 1.5, "audio_codec": "pcm", "audio_bit_depth": 24}),
    );
    assert_receipt_shape(&r_mov);
    assert_eq!(r_mov["video_frames"], 12);
    assert_eq!(r_mov["audio_tracks"], 6);
    let mov_bytes = fs::read(&mov_out).unwrap();
    assert_eq!(&mov_bytes[4..12], b"ftypqt  ");
    assert!(mov_bytes.windows(4).any(|w| w == b"in24"));
    let mov_dec = footage::read(&mov_out).unwrap();
    assert_eq!(mov_dec.frames.len(), 12);
    assert_eq!(mov_dec.audio.len(), 6);

    // 2. Matroska MKV with FLAC audio preserving all 6 audio tracks + zero provenance
    let mkv_out = work.file("out.mkv");
    let r_mkv = work.cli(
        "time_remap",
        json!({"source": source, "output": mkv_out, "speed": 1.5, "audio_codec": "flac"}),
    );
    assert_eq!(r_mkv["video_frames"], 12);
    assert_eq!(r_mkv["audio_tracks"], 6);
    let mkv_bytes = fs::read(&mkv_out).unwrap();
    assert_eq!(&mkv_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(mkv_bytes.windows(6).any(|w| w == b"A_FLAC"));
    let mkv_dec = footage::read(&mkv_out).unwrap();
    assert_eq!(mkv_dec.frames.len(), 12);
    assert_eq!(mkv_dec.audio.len(), 6);

    // 3. WebM (VP8 + Vorbis)
    let webm_out = work.file("out.webm");
    let r_webm = work.cli(
        "time_remap",
        json!({"source": source, "output": webm_out, "speed": 1.5}),
    );
    assert_eq!(r_webm["video_frames"], 12);
    let webm_bytes = fs::read(&webm_out).unwrap();
    assert_eq!(&webm_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(webm_bytes.windows(4).any(|w| w == b"webm"));
    assert!(webm_bytes.windows(5).any(|w| w == b"V_VP8"));
    assert!(webm_bytes.windows(8).any(|w| w == b"A_VORBIS"));

    // 4. AVI (H.264 + 6-track PCM)
    let avi_out = work.file("out.avi");
    let r_avi = work.cli(
        "time_remap",
        json!({"source": source, "output": avi_out, "speed": 1.5}),
    );
    assert_eq!(r_avi["video_frames"], 12);
    assert_eq!(r_avi["audio_tracks"], 6);
    let avi_dec = footage::read(&avi_out).unwrap();
    assert_eq!(avi_dec.frames.len(), 12);
    assert_eq!(avi_dec.audio.len(), 6);

    // 5. MPEG-TS and FLV
    let ts_out = work.file("out.ts");
    let r_ts = work.cli(
        "time_remap",
        json!({"source": source, "output": ts_out, "speed": 1.5}),
    );
    assert_eq!(r_ts["video_frames"], 12);
    let ts_bytes = fs::read(&ts_out).unwrap();
    assert!(ts_bytes.len() >= 188 && ts_bytes[0] == 0x47 && ts_bytes[188] == 0x47);

    let flv_out = work.file("out.flv");
    let r_flv = work.cli(
        "time_remap",
        json!({"source": source, "output": flv_out, "speed": 1.5}),
    );
    assert_eq!(r_flv["video_frames"], 12);
    assert_eq!(r_flv["audio_tracks"], 6);
    let flv_bytes = fs::read(&flv_out).unwrap();
    assert_eq!(&flv_bytes[..4], b"FLV\x01");
    let flv_dec = footage::read(&flv_out).unwrap();
    assert_eq!(flv_dec.frames.len(), 12);
    assert_eq!(flv_dec.audio.len(), 6);
    for (idx, tr) in flv_dec.audio.iter().enumerate() {
        assert_eq!(tr.sample_rate, 48_000, "FLV track {idx} sample rate");
        assert_eq!(tr.channels, 2, "FLV track {idx} channels");
        let rms = (tr.samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>()
            / (tr.samples.len().max(1) as f64))
            .sqrt();
        assert!(rms > 0.01, "FLV track {idx} decoded audio must be non-silent, rms={rms}");
    }
    assert_eq!(flv_dec.audio[1].name, "Track 2");
    assert_eq!(flv_dec.audio[1].language, *b"fra");
    assert_eq!(flv_dec.audio[5].name, "Track 6");
    assert_eq!(flv_dec.audio[5].language, *b"jpn");

    // 6. Hybrid MP4 and Fragmented MP4
    let fmp4_out = work.file("out-fmp4.mp4");
    let r_fmp4 = work.cli(
        "time_remap",
        json!({"source": source, "output": fmp4_out, "speed": 1.5, "container": "fmp4"}),
    );
    assert_eq!(r_fmp4["video_frames"], 12);
    let fmp4_bytes = fs::read(&fmp4_out).unwrap();
    assert!(fmp4_bytes.windows(4).any(|w| w == b"moof"));
}

#[test]
fn flv_sound_format_9_enhanced_audio_legacy_codecs_and_scoped_errors() {
    let work = Work::new("flv-sound-format-9");

    // 1. Build a real 3-track source where each track carries a distinct tone
    //    (440 Hz, 880 Hz, 1320 Hz) and export to FLV via the product CLI.
    let source = work.file("three-tone.mp4");
    let mut clip = synth_clip(64, 32, 10, (25, 1), 48_000, 2, 19_200, 0);
    let make_tone = |freq_hz: f64, frames: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (2.0 * std::f64::consts::PI * freq_hz * (i as f64) / 48_000.0).sin() as f32 * 0.4;
            out.push(v);
            out.push(v);
        }
        out
    };
    clip.audio[0].name = "Tone 440".into();
    clip.audio[0].language = *b"eng";
    clip.audio[0].samples = make_tone(440.0, 19_200);
    for (idx, (freq, name, lang)) in [
        (880.0, "Tone 880", *b"fra"),
        (1320.0, "Tone 1320", *b"deu"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut tr = Soundtrack::new(48_000, 2, make_tone(freq, 19_200));
        tr.name = name.into();
        tr.language = lang;
        clip.audio.push(tr);
        let _ = idx;
    }
    footage::write(&source, &clip, 800).unwrap();

    let flv_multi = work.file("three-tone.flv");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": flv_multi, "speed": 1.0}),
    );
    assert_eq!(receipt["video_frames"], 10);
    assert_eq!(receipt["audio_tracks"], 3);

    // Confirm the exported FLV actually carries Enhanced FLV SoundFormat=9 (0x95) tags
    // alongside legacy primary AAC (0xAF), and decodes all 3 distinct tracks cleanly.
    let multi_bytes = fs::read(&flv_multi).unwrap();
    assert_eq!(&multi_bytes[..4], b"FLV\x01");
    let mut saw_legacy_aac = false;
    let mut saw_enhanced_multitrack = false;
    let mut video_tags: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut aac_asc = Vec::new();
    let mut aac_frames: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut pos = u32::from_be_bytes(multi_bytes[5..9].try_into().unwrap()) as usize + 4;
    while pos + 11 <= multi_bytes.len() {
        let kind = multi_bytes[pos];
        let size = ((multi_bytes[pos + 1] as usize) << 16)
            | ((multi_bytes[pos + 2] as usize) << 8)
            | (multi_bytes[pos + 3] as usize);
        let ts = (u32::from(multi_bytes[pos + 7]) << 24)
            | (u32::from(multi_bytes[pos + 4]) << 16)
            | (u32::from(multi_bytes[pos + 5]) << 8)
            | u32::from(multi_bytes[pos + 6]);
        let body = &multi_bytes[pos + 11..pos + 11 + size];
        if kind == 9 {
            video_tags.push((ts, body.to_vec()));
        } else if kind == 8 && !body.is_empty() {
            match body[0] >> 4 {
                10 => {
                    saw_legacy_aac = true;
                    if body.get(1) == Some(&0) {
                        aac_asc = body[2..].to_vec();
                    } else if body.get(1) == Some(&1) {
                        aac_frames.push((ts, body[2..].to_vec()));
                    }
                }
                9 if body[0] == 0x95 => {
                    saw_enhanced_multitrack = true;
                }
                _ => {}
            }
        }
        pos += 11 + size + 4;
    }
    assert!(saw_legacy_aac, "multitrack FLV must carry primary legacy AAC (0xAF)");
    assert!(
        saw_enhanced_multitrack,
        "multitrack FLV must carry Enhanced FLV SoundFormat=9 multitrack (0x95) tags"
    );
    assert!(!aac_asc.is_empty() && !aac_frames.is_empty());

    let dec_multi = footage::read(&flv_multi).unwrap();
    assert_eq!(dec_multi.frames.len(), 10);
    assert_eq!(dec_multi.audio.len(), 3);
    assert_eq!(dec_multi.audio[1].name, "Tone 880");
    assert_eq!(dec_multi.audio[1].language, *b"fra");
    assert_eq!(dec_multi.audio[2].name, "Tone 1320");
    assert_eq!(dec_multi.audio[2].language, *b"deu");
    for (track_idx, expected_hz) in [(0, 440.0), (1, 880.0), (2, 1320.0)] {
        let target_mag =
            spectral_strength(&dec_multi.audio[track_idx].samples, 2, expected_hz, 48_000.0);
        let other_hz = if expected_hz == 440.0 { 1320.0 } else { 440.0 };
        let other_mag =
            spectral_strength(&dec_multi.audio[track_idx].samples, 2, other_hz, 48_000.0);
        assert!(
            target_mag > other_mag * 3.0 && target_mag > 0.05,
            "FLV track {track_idx} expected {expected_hz} Hz tone (target={target_mag:.4}, other={other_mag:.4})"
        );
    }

    // Helper to build a real FLV file from the real H.264 video tags + custom audio tags.
    let write_flv_tags = |path: &Path, audio_tags: &[(u32, Vec<u8>)]| {
        let mut out = vec![b'F', b'L', b'V', 0x01, 0x05, 0, 0, 0, 9, 0, 0, 0, 0];
        let push_tag = |buf: &mut Vec<u8>, kind: u8, ts: u32, payload: &[u8]| {
            let sz = payload.len() as u32;
            buf.push(kind);
            buf.push(((sz >> 16) & 0xFF) as u8);
            buf.push(((sz >> 8) & 0xFF) as u8);
            buf.push((sz & 0xFF) as u8);
            buf.push(((ts >> 16) & 0xFF) as u8);
            buf.push(((ts >> 8) & 0xFF) as u8);
            buf.push((ts & 0xFF) as u8);
            buf.push(((ts >> 24) & 0xFF) as u8);
            buf.extend_from_slice(&[0, 0, 0]);
            buf.extend_from_slice(payload);
            buf.extend_from_slice(&(11 + sz).to_be_bytes());
        };
        for (ts, v) in &video_tags {
            push_tag(&mut out, 9, *ts, v);
        }
        for (ts, a) in audio_tags {
            push_tag(&mut out, 8, *ts, a);
        }
        fs::write(path, out).unwrap();
    };

    // 2. Real single-track Enhanced FLV SoundFormat=9 (0x90 SequenceStart / 0x91 CodedFrames / 0x92 SequenceEnd).
    let flv_ex_single = work.file("enhanced-single.flv");
    let mut single_tags = Vec::new();
    let mut seq = vec![0x90];
    seq.extend_from_slice(b"mp4a");
    seq.extend_from_slice(&aac_asc);
    single_tags.push((0, seq));
    for (ts, frame) in &aac_frames {
        let mut pkt = vec![0x91];
        pkt.extend_from_slice(b"mp4a");
        pkt.extend_from_slice(frame);
        single_tags.push((*ts, pkt));
    }
    let mut eos = vec![0x92];
    eos.extend_from_slice(b"mp4a");
    single_tags.push((400, eos));
    write_flv_tags(&flv_ex_single, &single_tags);
    let dec_single = footage::read(&flv_ex_single).unwrap();
    assert_eq!(dec_single.frames.len(), 10);
    assert_eq!(dec_single.audio.len(), 1);
    assert_eq!(dec_single.audio[0].sample_rate, 48_000);
    assert!(!dec_single.audio[0].samples.is_empty());

    // 3. Real Enhanced FLV ManyTracks (0x95 0x10 / 0x11) wrapped in ModEx (0x97).
    let flv_many = work.file("enhanced-manytracks-modex.flv");
    let mut many_tags = Vec::new();
    let mut mt_seq = vec![
        0x97, 2, 0x00, 0x00, 0x01, // ModEx: 3-byte nano timestamp offset
        0x05, // ModExType=0 | next AudioPacketType=5 (Multitrack)
        0x10, // AvMultitrackType::ManyTracks(1) | SequenceStart(0)
        b'm', b'p', b'4', b'a',
    ];
    for tid in [1u8, 2u8] {
        mt_seq.push(tid);
        let len = aac_asc.len() as u32;
        mt_seq.extend_from_slice(&[((len >> 16) & 0xFF) as u8, ((len >> 8) & 0xFF) as u8, (len & 0xFF) as u8]);
        mt_seq.extend_from_slice(&aac_asc);
    }
    many_tags.push((0, mt_seq));
    for (ts, frame) in &aac_frames {
        let mut mt_pkt = vec![0x95, 0x11, b'm', b'p', b'4', b'a'];
        for tid in [1u8, 2u8] {
            mt_pkt.push(tid);
            let len = frame.len() as u32;
            mt_pkt.extend_from_slice(&[((len >> 16) & 0xFF) as u8, ((len >> 8) & 0xFF) as u8, (len & 0xFF) as u8]);
            mt_pkt.extend_from_slice(frame);
        }
        many_tags.push((*ts, mt_pkt));
    }
    write_flv_tags(&flv_many, &many_tags);
    let dec_many = footage::read(&flv_many).unwrap();
    assert_eq!(dec_many.frames.len(), 10);
    assert_eq!(dec_many.audio.len(), 2);
    assert_eq!(dec_many.audio[0].sample_rate, 48_000);
    assert_eq!(dec_many.audio[1].sample_rate, 48_000);

    // 4. Preserve existing legacy FLV PCM codecs (SoundFormat=3 LE and SoundFormat=0 BE).
    let pcm_samples_i16: Vec<i16> = (0..4410)
        .flat_map(|i| {
            let v = ((2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 44_100.0).sin() * 12_000.0) as i16;
            [v, v]
        })
        .collect();
    let flv_pcm_le = work.file("legacy-pcm-le.flv");
    let mut le_tag = vec![(3u8 << 4) | (3u8 << 2) | (1u8 << 1) | 1u8];
    for s in &pcm_samples_i16 {
        le_tag.extend_from_slice(&s.to_le_bytes());
    }
    write_flv_tags(&flv_pcm_le, &[(0, le_tag)]);
    let dec_pcm_le = footage::read(&flv_pcm_le).unwrap();
    assert_eq!(dec_pcm_le.audio.len(), 1);
    assert_eq!(dec_pcm_le.audio[0].sample_rate, 44_100);
    assert_eq!(dec_pcm_le.audio[0].channels, 2);

    let flv_pcm_be = work.file("legacy-pcm-be.flv");
    let mut be_tag = vec![(0u8 << 4) | (3u8 << 2) | (1u8 << 1) | 1u8];
    for s in &pcm_samples_i16 {
        be_tag.extend_from_slice(&s.to_be_bytes());
    }
    write_flv_tags(&flv_pcm_be, &[(0, be_tag)]);
    let dec_pcm_be = footage::read(&flv_pcm_be).unwrap();
    assert_eq!(dec_pcm_be.audio.len(), 1);
    assert_eq!(dec_pcm_be.audio[0].sample_rate, 44_100);

    // 5. Keep scoped errors for genuinely unsupported FLV codecs (legacy and Enhanced FLV).
    let flv_nelly = work.file("unsupported-nellymoser.flv");
    write_flv_tags(&flv_nelly, &[(0, vec![(4u8 << 4) | 0x0E, 0x01, 0x02])]);
    let err_nelly = footage::read(&flv_nelly).unwrap_err();
    assert!(
        err_nelly.contains("Unsupported FLV audio codec 4"),
        "expected scoped unsupported legacy codec error, got: {err_nelly}"
    );

    let flv_speex = work.file("unsupported-speex.flv");
    write_flv_tags(&flv_speex, &[(0, vec![(11u8 << 4) | 0x06, 0x01, 0x02])]);
    let err_speex = footage::read(&flv_speex).unwrap_err();
    assert!(
        err_speex.contains("Unsupported FLV audio codec 11"),
        "expected scoped unsupported legacy codec error, got: {err_speex}"
    );

    let flv_bad_fourcc = work.file("unsupported-enhanced-fourcc.flv");
    write_flv_tags(&flv_bad_fourcc, &[(0, vec![0x95, 0x01, b'e', b'c', b'-', b'3', 1, 0x01])]);
    let err_fourcc = footage::read(&flv_bad_fourcc).unwrap_err();
    assert!(
        err_fourcc.contains("Unsupported Enhanced FLV audio codec ec-3"),
        "expected scoped unsupported Enhanced FLV FourCC error, got: {err_fourcc}"
    );

    let flv_bad_pkt = work.file("unsupported-enhanced-pkt.flv");
    write_flv_tags(&flv_bad_pkt, &[(0, vec![0x93, b'm', b'p', b'4', b'a'])]);
    let err_pkt = footage::read(&flv_bad_pkt).unwrap_err();
    assert!(
        err_pkt.contains("Unsupported Enhanced FLV audio packet type 3"),
        "expected scoped unsupported Enhanced FLV packet type error, got: {err_pkt}"
    );

    // Confirm scoped-failure isolation: reading valid FLV after failures succeeds.
    let reread = footage::read(&flv_multi).unwrap();
    assert_eq!(reread.frames.len(), 10);
    assert_eq!(reread.audio.len(), 3);

    // 6. Verify connected readers (`legacy_intake` and `premiere_ingest`) also
    //    parse both multitrack (0x95) and single-track (0x90/0x91) Enhanced FLV audio.
    let survey_multi = disc_library::legacy_intake::probe(&flv_multi).unwrap();
    assert_eq!(survey_multi.audio.len(), 3);
    assert!(survey_multi
        .audio
        .iter()
        .all(|t| t.codec == disc_library::legacy_intake::LegacyCodec::Aac));

    let survey_single = disc_library::legacy_intake::probe(&flv_ex_single).unwrap();
    assert_eq!(survey_single.audio.len(), 1);
    assert_eq!(
        survey_single.audio[0].codec,
        disc_library::legacy_intake::LegacyCodec::Aac
    );
    assert_eq!(survey_single.audio[0].sample_rate, Some(48_000));

    let pi_multi = disc_library::premiere_ingest::operation(&json!({
        "action": "analyze",
        "input": flv_multi.to_string_lossy(),
    }))
    .unwrap();
    assert_eq!(pi_multi["audio_tracks"].as_array().map(Vec::len), Some(3));

    let pi_single = disc_library::premiere_ingest::operation(&json!({
        "action": "analyze",
        "input": flv_ex_single.to_string_lossy(),
    }))
    .unwrap();
    assert_eq!(pi_single["audio_tracks"].as_array().map(Vec::len), Some(1));
}

#[test]
fn rate_control_modes_vbr_1pass_2pass_cbr_cqp_crf_lossless_and_cfr_fps() {
    let work = Work::new("rate-control");
    let source = synth_movie(&work, "source.mp4");

    // VBR 1-pass and VBR 2-pass with target + max bitrate
    let vbr1 = work.file("vbr1.mp4");
    let r1 = work.cli(
        "time_remap",
        json!({"source": source, "output": vbr1, "speed": 1.0, "rate_control": "vbr_1pass",
               "bitrate_kbps": 1200, "max_bitrate_kbps": 2000}),
    );
    assert_eq!(r1["video_frames"], 24);
    assert_eq!(footage::read(&vbr1).unwrap().frames.len(), 24);

    let vbr2 = work.file("vbr2.mp4");
    let r2 = work.cli(
        "time_remap",
        json!({"source": source, "output": vbr2, "speed": 1.0, "rate_control": "vbr_2pass",
               "bitrate_kbps": 1200, "max_bitrate_kbps": 2000}),
    );
    assert_eq!(r2["video_frames"], 24);
    assert_eq!(footage::read(&vbr2).unwrap().frames.len(), 24);

    // CBR
    let cbr = work.file("cbr.mp4");
    work.cli(
        "time_remap",
        json!({"source": source, "output": cbr, "speed": 1.0, "rate_control": "cbr", "bitrate_kbps": 1500}),
    );
    assert_eq!(footage::read(&cbr).unwrap().frames.len(), 24);

    // CQP low vs high QP changes bitrate significantly
    let cqp_hi = work.file("cqp-hi.mp4");
    let cqp_lo = work.file("cqp-lo.mp4");
    work.cli(
        "time_remap",
        json!({"source": source, "output": cqp_hi, "speed": 1.0, "rate_control": "cqp", "qp": 14}),
    );
    work.cli(
        "time_remap",
        json!({"source": source, "output": cqp_lo, "speed": 1.0, "rate_control": "cqp", "qp": 40}),
    );
    assert!(
        fs::metadata(&cqp_hi).unwrap().len() > fs::metadata(&cqp_lo).unwrap().len(),
        "CQP 14 must be larger than CQP 40"
    );

    // CRF low vs high CRF changes bitrate significantly
    let crf_hi = work.file("crf-hi.mp4");
    let crf_lo = work.file("crf-lo.mp4");
    work.cli(
        "time_remap",
        json!({"source": source, "output": crf_hi, "speed": 1.0, "rate_control": "crf", "crf": 14.0}),
    );
    work.cli(
        "time_remap",
        json!({"source": source, "output": crf_lo, "speed": 1.0, "rate_control": "crf", "crf": 38.0}),
    );
    assert!(
        fs::metadata(&crf_hi).unwrap().len() > fs::metadata(&crf_lo).unwrap().len(),
        "CRF 14.0 must be larger than CRF 38.0"
    );

    // Lossless + H.264 intraframe (every frame is an IDR sync sample in stss!)
    let intra = work.file("intra.mp4");
    work.cli(
        "time_remap",
        json!({"source": source, "output": intra, "speed": 1.0,
               "video_codec": "h264_intra", "rate_control": "lossless"}),
    );
    let tracks = media_pipeline::mp4::read_tracks(&intra).unwrap();
    let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vtrack.sizes.len(), 24);
    assert_eq!(
        vtrack.sync_samples.len(),
        24,
        "h264_intra must mark every frame as an IDR keyframe"
    );

    // Target CFR frame rate conversion (25 fps -> 50 fps doubles frame count; 24000/1001 writes exact rational clock)
    let fps50 = work.file("cfr50.mp4");
    let r50 = work.cli(
        "time_remap",
        json!({"source": source, "output": fps50, "speed": 1.0, "target_fps": 50, "cfr": true}),
    );
    assert_eq!(r50["video_frames"], 48);
    let dec50 = footage::read(&fps50).unwrap();
    assert_eq!(dec50.frames.len(), 48);
    assert_eq!(dec50.fps, (50, 1));

    let ntsc = work.file("ntsc.mp4");
    work.cli(
        "time_remap",
        json!({"source": source, "output": ntsc, "speed": 1.0, "target_fps": "24000/1001"}),
    );
    let dec_ntsc = footage::read(&ntsc).unwrap();
    assert_eq!(dec_ntsc.fps, (24_000, 1001));
}

#[test]
fn variable_movie_preserves_intervals_and_samples_rational_cfr_by_presentation_time() {
    let work = Work::new("variable-timing");
    let source = variable_movie(&work, &[]);
    // Round each absolute boundary, including the last end. The last picture
    // lasts a quarter as long as its predecessor.
    let starts = [
        0,
        50_050_000,
        116_783_333,
        216_883_333,
        333_666_667,
        467_133_333,
        500_500_000,
    ];
    let header = footage::probe_precision_header(&source).unwrap();
    assert_eq!(header.presentation_ns().unwrap(), starts);

    let avi = work.file("intervals.avi");
    let error = work.cli_fail(
        "time_remap",
        &json!({"source": source, "output": avi, "speed": 1.0, "cfr": false}).to_string(),
    );
    assert!(error.contains("variable frame"), "{error}");
    assert!(!avi.exists());

    let variable = work.file("intervals.mkv");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": variable, "speed": 1.0,
               "interpolation": "blend", "cfr": false}),
    );
    assert_eq!(receipt["video_frames"], 6);
    let index = legacy_footage::probe_matroska_precision_index(&variable).unwrap();
    assert_eq!(index.video_presentation_ns, starts);
    let timing = &receipt["execution"]["timing"];
    assert_eq!(timing["mode"], "preserve");
    assert_eq!(timing["source_presentation_times"], true);
    assert_eq!(timing["duration_ns"], starts[6]);

    let reverse = work.file("reverse.mkv");
    work.cli(
        "time_remap",
        json!({"source": source, "output": reverse, "speed": 1.0,
               "direction": "reverse", "interpolation": "blend", "cfr": false}),
    );
    let index = legacy_footage::probe_matroska_precision_index(&reverse).unwrap();
    let reversed: Vec<_> = starts.iter().rev().map(|&ns| 500_500_000 - ns).collect();
    assert_eq!(index.video_presentation_ns, reversed);

    let constant = work.file("rational.mkv");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": constant, "speed": 1.0,
               "interpolation": "blend", "cfr": true, "target_fps": "30000/1001"}),
    );
    assert_eq!(receipt["video_frames"], 15);
    let index = legacy_footage::probe_matroska_precision_index(&constant).unwrap();
    let clock: Vec<_> = (0..=15u64)
        .map(|i| (i * 1001 * 1_000_000_000 + 15_000) / 30_000)
        .collect();
    assert_eq!(index.video_presentation_ns, clock);
    let timing = &receipt["execution"]["timing"];
    assert_eq!(timing["mode"], "constant");
    assert_eq!(timing["nominal_fps_num"], 30_000);
    assert_eq!(timing["nominal_fps_den"], 1001);
    assert_eq!(timing["duration_ns"], clock[15]);

    let levels = [10_001u16, 13_001, 17_001, 23_001, 30_001, 38_001];
    for (path, expected) in [
        (variable, levels.to_vec()),
        (reverse, levels.into_iter().rev().collect()),
        (constant, (0..15).map(|i| 10_001 + i * 2000).collect()),
    ] {
        let clip = footage::read_precision(&path).unwrap();
        assert_eq!(clip.frames.len(), expected.len());
        for (i, (picture, level)) in clip.frames.iter().zip(expected).enumerate() {
            let footage::PrecisionFrame::Yuv(frame) = picture else {
                panic!("expected YUV")
            };
            assert_eq!(frame.bit_depth(), 16);
            assert!(
                frame.y().iter().all(|&v| v == level),
                "{path:?} frame {i} expected {level}, got {}",
                frame.y()[0]
            );
            assert_eq!(frame.cb(), &[24_001; 32 * 16]);
            assert_eq!(frame.cr(), &[40_003; 32 * 16]);
        }
    }
}

#[test]
fn concurrent_remaps_publish_one_complete_movie_without_replacing_the_winner() {
    let work = Work::new("publication");
    let source = variable_movie(&work, &[]);
    let directory = work.file("destination");
    fs::create_dir(&directory).unwrap();
    let output = directory.join("movie.mov");
    let start = std::sync::Barrier::new(2);
    let render = |direction: &str| {
        let request = json!({
            "source": source, "output": output, "speed": 1.0, "direction": direction,
            "cfr": false, "interpolation": "blend", "accelerator": "cpu"
        })
        .to_string();
        start.wait();
        work.run(&["--time-remap", &request])
    };
    let (forward, reverse) = std::thread::scope(|scope| {
        let reverse = scope.spawn(|| render("reverse"));
        (render("forward"), reverse.join().unwrap())
    });
    assert_ne!(
        forward.status.success(),
        reverse.status.success(),
        "expected one publisher, got forward {forward:?} and reverse {reverse:?}"
    );
    let mut expected = footage::read_precision(&source).unwrap().frames;
    let (winner, loser) = if forward.status.success() {
        (forward, reverse)
    } else {
        expected.reverse();
        (reverse, forward)
    };
    let refusal = String::from_utf8_lossy(&loser.stderr).to_ascii_lowercase();
    assert!(
        [
            "new path",
            "exists",
            "overwrite",
            "os error 17)",
            "os error 80)",
            "os error 183)"
        ]
        .iter()
        .any(|reason| refusal.contains(reason)),
        "expected an output collision, got {refusal}"
    );
    let receipt: Value = serde_json::from_slice(&winner.stdout).unwrap();
    assert_eq!(receipt["output"], json!(output));
    assert_eq!(
        receipt["execution"]["bytes_written"],
        fs::metadata(&output).unwrap().len()
    );
    let actual = footage::read_precision(&output).unwrap().frames;
    assert_eq!(actual.len(), expected.len());
    for (i, (left, right)) in actual.iter().zip(&expected).enumerate() {
        let (footage::PrecisionFrame::Yuv(left), footage::PrecisionFrame::Yuv(right)) =
            (left, right)
        else {
            panic!("expected YUV")
        };
        assert_eq!(
            left, right,
            "published picture {i} differs from the winning edit"
        );
    }
    let files: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(files, [output], "publication left temporary files");
}

#[test]
fn pcm_precision_and_signed_codes_survive_movie_and_matroska_remapping() {
    let work = Work::new("pcm-precision");
    let mut codes: Vec<i32> = (0..24_024)
        .flat_map(|i| [i * 257 + 1, -(i * 271 + 1)])
        .collect();
    codes[2..4].copy_from_slice(&[8_388_607, -8_388_608]);
    let source = variable_movie(&work, &codes);
    let source_clock = footage::probe_precision_header(&source).unwrap();
    let matroska = work.file("sound.mkv");
    let movie = work.file("sound.mov");
    // Leave both audio codec and sample depth unset on each leg. The
    // Matroska reader must recover the precision for the return trip.
    for (input, output) in [(&source, &matroska), (&matroska, &movie)] {
        let receipt = work.cli(
            "time_remap",
            json!({"source": input, "output": output, "speed": 1.0, "cfr": false,
                   "audio_mode": "resample", "interpolation": "blend"}),
        );
        assert_eq!(receipt["audio_frames"], 24_024);
        assert_eq!(receipt["execution"]["precision"]["audio_codec"], "pcm");
        assert_eq!(receipt["execution"]["precision"]["audio_bit_depth"], 24);
        let header = footage::probe_precision_header(output).unwrap();
        assert_eq!(header.presentation_ns(), source_clock.presentation_ns());
        let clip = footage::read_precision(output).unwrap();
        assert_eq!(clip.audio.len(), 1);
        let track = &clip.audio[0];
        assert_eq!((track.sample_rate, track.channels), (48_000, 2));
        assert_eq!(track.source_pcm_bits, Some(24));
        assert_eq!(track.samples.len(), codes.len());
        for (i, (&sample, &code)) in track.samples.iter().zip(&codes).enumerate() {
            assert_eq!(sample * 8_388_608.0, code as f32, "{output:?} sample {i}");
        }
    }
}

#[test]
fn precision_mezzanine_10bit_12bit_422_444_alpha_and_hdr_survive_end_to_end() {
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
    use media_pipeline::mp4::{Mp4Brand, Mp4Writer};

    let work = Work::new("precision");
    let w = 32usize;
    let h = 16usize;

    // 1. 10-bit 4:2:2 v210 MOV with BT.2020 PQ colr -> time_remap -> verify sub-8-bit 10-bit values & HDR survive
    let v210_src = work.file("src-v210.mov");
    let pq = ColorMetadata::bt2020_pq();
    {
        let mut writer = Mp4Writer::create(&v210_src, w as u32, h as u32, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(24, 1).unwrap();
        writer.set_video_codec(*b"v210", [0; 4], Vec::new());
        writer.set_color_info(pq.primaries, pq.transfer_characteristics, pq.matrix_coefficients, pq.full_range);
        for i in 0..4u16 {
            let y_val = 501 + i * 2; // odd 10-bit codes (501, 503, 505, 507) -> midpoint 502!
            let yuv = YuvPicture::new(
                w as u32,
                h as u32,
                10,
                ChromaSubsampling::Yuv422,
                pq,
                vec![y_val; w * h],
                vec![401 + i * 2; (w / 2) * h],
                vec![601 + i * 2; (w / 2) * h],
                None,
            )
            .unwrap();
            writer.write_video_sample(&footage::pack_v210(&yuv).unwrap(), true).unwrap();
        }
        writer.finish().unwrap();
    }
    let v210_out = work.file("out-v210.mov");
    work.cli(
        "time_remap",
        json!({"source": v210_src, "output": v210_out, "speed": 2.0, "interpolation": "blend"}),
    );
    let dec_v210 = footage::read_precision(&v210_out).unwrap();
    assert_eq!(dec_v210.bit_depth, 10);
    assert_eq!(dec_v210.chroma, ChromaSubsampling::Yuv422);
    assert_eq!(dec_v210.color, pq);
    assert_eq!(dec_v210.frames.len(), 8);
    match &dec_v210.frames[1] {
        footage::PrecisionFrame::Yuv(frame) => {
            assert_eq!(frame.bit_depth(), 10);
            assert_eq!(frame.chroma(), ChromaSubsampling::Yuv422);
            assert_eq!(frame.y()[0], 502, "10-bit midpoint 502 must survive without 8-bit quantization");
        }
        _ => panic!("expected Yuv frame from v210 MOV"),
    }

    // 2. 12-bit 4:4:4 HEVC intraframe MKV with BT.2020 HLG -> decode back with full 12-bit 4:4:4 precision
    let hevc_out = work.file("out-hevc12.mkv");
    work.cli(
        "time_remap",
        json!({"source": v210_src, "output": hevc_out, "speed": 2.0,
               "video_codec": "hevc_intra", "bit_depth": 12, "chroma": "444", "interpolation": "blend"}),
    );
    let dec_hevc = footage::read_precision(&hevc_out).unwrap();
    assert_eq!(dec_hevc.bit_depth, 12);
    assert_eq!(dec_hevc.chroma, ChromaSubsampling::Yuv444);
    assert_eq!(dec_hevc.color, pq);
    assert_eq!(dec_hevc.frames.len(), 8);

    // 3. 16-bit RGBA+Alpha b64a MOV -> time_remap -> verify 16-bit alpha survives end-to-end
    let alpha_src = work.file("src-alpha.mov");
    {
        let mut writer = Mp4Writer::create(&alpha_src, w as u32, h as u32, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(24, 1).unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for i in 0..4u16 {
            let pic = Picture::with_alpha(
                w as u32,
                h as u32,
                vec![Colour::new(10_000 + i * 2000, 20_000, 30_000); w * h],
                Some(vec![12_000 + i * 10_000; w * h]),
            )
            .unwrap();
            writer.write_video_sample(&footage::pack_b64a(&pic), true).unwrap();
        }
        writer.finish().unwrap();
    }
    let alpha_out = work.file("out-alpha.mov");
    work.cli(
        "time_remap",
        json!({"source": alpha_src, "output": alpha_out, "speed": 2.0, "interpolation": "blend"}),
    );
    let dec_alpha = footage::read_precision(&alpha_out).unwrap();
    assert!(dec_alpha.has_alpha, "b64a output must preserve alpha channel");
    assert_eq!(dec_alpha.bit_depth, 16);
    assert_eq!(dec_alpha.frames.len(), 8);
    match &dec_alpha.frames[1] {
        footage::PrecisionFrame::Rgb16(pic) => {
            let a = pic.alpha_at(0, 0).expect("alpha plane");
            assert!(
                (i32::from(a) - 17_000).abs() <= 4,
                "interpolated 16-bit alpha should be ~17000, got {a}"
            );
        }
        _ => panic!("expected Rgb16 frame from b64a MOV"),
    }
}

#[test]
fn reverse_hold_bezier_segments_pitch_preserving_audio_and_sync_resync() {
    let work = Work::new("curves-resync");

    // Source movie with strictly increasing brightness per frame so reverse/hold/bezier are directly observable.
    let src_path = work.file("ramp-src.mp4");
    let frames: Vec<Vec<u8>> = (0..12u8)
        .map(|i| vec![30 + i * 16; 32 * 32 * 3])
        .collect();
    let audio_frames = 24_000usize;
    let audio_samples: Vec<f32> = (0..audio_frames)
        .flat_map(|i| {
            let s = (2.0 * std::f64::consts::PI * 468.75 * i as f64 / 48_000.0).sin() as f32 * 0.35;
            [s, s]
        })
        .collect();
    footage::write(
        &src_path,
        &Clip {
            width: 32,
            height: 32,
            fps: (24, 1),
            frames,
            audio: vec![Soundtrack::new(48_000, 2, audio_samples)],
        },
        1500,
    )
    .unwrap();

    // 1. Reverse playback walks brightness backwards
    let rev_out = work.file("reverse.mp4");
    work.cli(
        "time_remap",
        json!({"source": src_path, "output": rev_out, "speed": 1.0, "direction": "reverse", "interpolation": "blend"}),
    );
    let rev_dec = footage::read(&rev_out).unwrap();
    assert_eq!(rev_dec.frames.len(), 12);
    let luma = |f: &[u8]| f.iter().step_by(3).map(|&b| u64::from(b)).sum::<u64>() / (f.len() as u64 / 3);
    assert!(
        luma(&rev_dec.frames[0]) > luma(&rev_dec.frames[11]) + 80,
        "reverse playback must start bright and end dark"
    );

    // 2. Explicit segments: Play forward -> Hold freeze -> Play reverse
    let seg_out = work.file("segments.mp4");
    let r_seg = work.cli(
        "time_remap",
        json!({
            "source": src_path,
            "output": seg_out,
            "interpolation": "blend",
            "segments": [
                {"kind": "play", "start": 0.0, "end": 0.25, "from_speed": 1.0, "to_speed": 2.0, "shape": "ease_in_out"},
                {"kind": "hold", "at": 0.25, "duration": 0.25},
                {"kind": "play", "start": 0.25, "end": 0.5, "speed": 1.0, "direction": "reverse"}
            ]
        }),
    );
    // 0.25 * 1.5 + 0.25 + 0.25 * 1.0 = 0.875 s * 24 fps = 21 frames
    assert_eq!(r_seg["video_frames"], 21);
    let seg_dec = footage::read(&seg_out).unwrap();
    assert_eq!(seg_dec.frames.len(), 21);

    // 3. Pitch-preserving audio on pure 468.75 Hz tone at speed 2.0 (Phase & WSOLA keep 468.75 Hz, Resample halves to 234.375 Hz)
    let tone_src = work.file("tone.wav");
    tone_wave(&tone_src, 468.75, 24_000);
    for mode in ["phase", "wsola"] {
        let out = work.file(&format!("tone-{mode}.wav"));
        work.cli(
            "time_remap",
            json!({"source": tone_src, "output": out, "speed": 2.0, "audio_mode": mode}),
        );
        let dec = audio_mastering::read_wave(&out).unwrap();
        assert_eq!(dec.frames(), 48_000);
        let at_orig = spectral_strength(&dec.samples, 2, 468.75, 48_000.0);
        let at_half = spectral_strength(&dec.samples, 2, 234.375, 48_000.0);
        assert!(
            at_orig > at_half * 5.0,
            "{mode} must preserve 468.75 Hz pitch at speed 2.0: {at_orig} vs {at_half}"
        );
    }
    let varispeed = work.file("tone-resample.wav");
    work.cli(
        "time_remap",
        json!({"source": tone_src, "output": varispeed, "speed": 2.0, "audio_mode": "resample"}),
    );
    let vs_dec = audio_mastering::read_wave(&varispeed).unwrap();
    let vs_orig = spectral_strength(&vs_dec.samples, 2, 468.75, 48_000.0);
    let vs_half = spectral_strength(&vs_dec.samples, 2, 234.375, 48_000.0);
    assert!(
        vs_half > vs_orig * 5.0,
        "resample varispeed should halve pitch to 234.375 Hz: {vs_half} vs {vs_orig}"
    );

    // 4. Waveform-aligned audio resync: +40 ms shift adds exactly 1,920 samples at 48 kHz,
    // and GCC-PHAT `sync_reference` recovers and removes a waveform delay automatically.
    let shifted_out = work.file("resync-offset.wav");
    work.cli(
        "time_remap",
        json!({"source": tone_src, "output": shifted_out, "speed": 1.0, "audio_sync_offset_ms": 40}),
    );
    let shifted_dec = audio_mastering::read_wave(&shifted_out).unwrap();
    assert_eq!(shifted_dec.frames(), 24_000 + 1_920);
    let head_peak = shifted_dec.samples[..1920 * 2]
        .iter()
        .map(|s| s.abs())
        .fold(0.0f32, f32::max);
    assert!(head_peak < 1e-6, "positive 40ms offset should prepend clean silence");

    // Broadband burst source delayed by +50 ms -> auto-resynced against original reference via GCC-PHAT.
    let burst_ref = work.file("burst-ref.wav");
    let burst_frames = 24_000usize;
    let mut burst_samples = vec![0.0f32; burst_frames * 2];
    for i in 4800..9600 {
        let t = i as f64 / 48_000.0;
        let v = ((t * 310.0 * std::f64::consts::TAU).sin()
            + 0.7 * (t * 733.0 * std::f64::consts::TAU).sin()
            + 0.5 * (t * 1190.0 * std::f64::consts::TAU).cos()) as f32
            * 0.25;
        burst_samples[i * 2] = v;
        burst_samples[i * 2 + 1] = v;
    }
    audio_mastering::write_wave(
        &burst_ref,
        &Soundtrack::new(48_000, 2, burst_samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    let burst_delayed = work.file("burst-delayed.wav");
    work.cli(
        "time_remap",
        json!({"source": burst_ref, "output": burst_delayed, "speed": 1.0, "audio_sync_offset_ms": 50}),
    );
    let burst_aligned = work.file("burst-aligned.wav");
    work.cli(
        "time_remap",
        json!({"source": burst_delayed, "output": burst_aligned, "speed": 1.0,
               "audio_resync": "auto", "sync_reference": burst_ref}),
    );
    let aligned_dec = audio_mastering::read_wave(&burst_aligned).unwrap();
    let delayed_dec = audio_mastering::read_wave(&burst_delayed).unwrap();
    assert!(
        aligned_dec.frames() < delayed_dec.frames() - 1_800,
        "GCC-PHAT sync_reference must trim the ~50ms delay (delayed={}, aligned={})",
        delayed_dec.frames(),
        aligned_dec.frames()
    );

    // 5. Accelerator override (`auto` vs `cpu`) produces clean deterministic outputs
    let auto_out = work.file("accel-auto.mp4");
    let cpu_out = work.file("accel-cpu.mp4");
    work.cli(
        "time_remap",
        json!({"source": src_path, "output": auto_out, "speed": 1.5, "accelerator": "auto"}),
    );
    work.cli(
        "time_remap",
        json!({"source": src_path, "output": cpu_out, "speed": 1.5, "accelerator": "cpu"}),
    );
    assert_eq!(footage::read(&auto_out).unwrap().frames.len(), 18);
    assert_eq!(footage::read(&cpu_out).unwrap().frames.len(), 18);
}

#[test]
fn ac3_real_pcm_encoding_roundtrips_tone_in_mp4_mkv_and_ts() {
    let work = Work::new("ac3-real-pcm");

    // 1. Stereo 600 Hz tone movie -> AC-3 in MP4, MKV, and MPEG-TS
    let src_stereo = work.file("tone-stereo.mp4");
    let frames: Vec<Vec<u8>> = (0..12u8)
        .map(|i| vec![40 + i * 12; 32 * 32 * 3])
        .collect();
    let audio_frames = 24_000usize;
    let stereo_samples: Vec<f32> = (0..audio_frames)
        .flat_map(|i| {
            let s = (std::f64::consts::TAU * 600.0 * i as f64 / 48_000.0).sin() as f32 * 0.45;
            [s, s]
        })
        .collect();
    footage::write(
        &src_stereo,
        &Clip {
            width: 32,
            height: 32,
            fps: (24, 1),
            frames: frames.clone(),
            audio: vec![Soundtrack::new(48_000, 2, stereo_samples)],
        },
        1200,
    )
    .unwrap();

    for ext in ["mp4", "mkv"] {
        let out = work.file(&format!("ac3-stereo.{ext}"));
        let receipt = work.cli(
            "time_remap",
            json!({
                "source": src_stereo,
                "output": out,
                "speed": 1.0,
                "audio_codec": "ac3",
                "audio_bitrate_kbps": 192,
                "interpolation": "blend"
            }),
        );
        assert_receipt_shape(&receipt);
        assert_eq!(receipt["execution"]["precision"]["audio_codec"], "ac3");
        let raw = fs::read(&out).unwrap();
        if ext == "mp4" {
            assert!(raw.windows(4).any(|w| w == b"ac-3"), "MP4 must carry ac-3 sample entry");
            assert!(raw.windows(4).any(|w| w == b"dac3"), "MP4 must carry dac3 config box");
        } else {
            assert!(raw.windows(5).any(|w| w == b"A_AC3"), "MKV must carry A_AC3 codec id");
        }
        let dec = footage::read(&out).unwrap();
        assert_eq!(dec.frames.len(), 12);
        assert_eq!(dec.audio.len(), 1);
        assert_eq!(dec.audio[0].sample_rate, 48_000);
        assert_eq!(dec.audio[0].channels, 2);
        let at_600 = spectral_strength(&dec.audio[0].samples, 2, 600.0, 48_000.0);
        let at_300 = spectral_strength(&dec.audio[0].samples, 2, 300.0, 48_000.0);
        assert!(
            at_600 > 0.08 && at_600 > at_300 * 6.0,
            "{ext} AC-3 output must encode real 600 Hz PCM (got 600Hz={at_600:.4}, 300Hz={at_300:.4})"
        );
    }

    // 2. MPEG-TS with AC-3 audio carries real AC-3 syncframes (0x0B 0x77) and PMT stream type 0x81
    let ts_out = work.file("ac3-stereo.ts");
    let r_ts = work.cli(
        "time_remap",
        json!({
            "source": src_stereo,
            "output": ts_out,
            "speed": 1.5,
            "audio_codec": "ac3",
            "audio_bitrate_kbps": 192,
            "interpolation": "blend"
        }),
    );
    assert_receipt_shape(&r_ts);
    assert_eq!(r_ts["video_frames"], 18);
    let ts_bytes = fs::read(&ts_out).unwrap();
    assert!(ts_bytes.len() >= 188 && ts_bytes[0] == 0x47 && ts_bytes[188] == 0x47);
    assert!(
        ts_bytes.windows(2).any(|w| w == [0x0B, 0x77]),
        "MPEG-TS AC-3 output must contain ATSC A/52 syncframes"
    );

    // 3. 6-channel 5.1 surround AC-3 in MKV preserves all 6 channels and real tone
    let src_51 = work.file("tone-51.mov");
    {
        use disc_library::time_remap::{Colour, Picture};
        use media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer};

        let mut writer =
            Mp4Writer::create(&src_51, 32, 32, 24, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(24, 1).unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for i in 0..12u16 {
            let pic = Picture::with_alpha(
                32,
                32,
                vec![Colour::new(10_000 + i * 2000, 20_000, 30_000); 32 * 32],
                None,
            )
            .unwrap();
            writer.write_video_sample(&footage::pack_b64a(&pic), true).unwrap();
        }
        let a_idx = writer.add_audio(AudioTrackSpec::pcm("5.1", *b"eng", 48_000, 6, 16));
        writer.set_audio_frame_samples(a_idx, 1024);
        let pcm_frames = 24_576usize; // 24 * 1024
        for block in 0..(pcm_frames / 1024) {
            let mut raw = Vec::with_capacity(1024 * 6 * 2);
            for k in 0..1024 {
                let i = block * 1024 + k;
                let main =
                    ((std::f64::consts::TAU * 500.0 * i as f64 / 48_000.0).sin() * 0.4 * 32767.0)
                        .round() as i16;
                let lfe =
                    ((std::f64::consts::TAU * 60.0 * i as f64 / 48_000.0).sin() * 0.25 * 32767.0)
                        .round() as i16;
                let surr = (f64::from(main) * 0.5).round() as i16;
                for s in [main, main, main, lfe, surr, surr] {
                    raw.extend_from_slice(&s.to_le_bytes());
                }
            }
            writer.write_audio_sample(a_idx, &raw).unwrap();
        }
        writer.finish().unwrap();
    }
    let out_51 = work.file("ac3-51.mkv");
    work.cli(
        "time_remap",
        json!({
            "source": src_51,
            "output": out_51,
            "speed": 1.0,
            "video_codec": "h264",
            "bit_depth": 8,
            "chroma": "420",
            "preserve_alpha": false,
            "audio_codec": "ac3",
            "audio_bitrate_kbps": 448,
            "interpolation": "blend"
        }),
    );
    let dec_51 = footage::read(&out_51).unwrap();
    assert_eq!(dec_51.audio.len(), 1);
    assert_eq!(dec_51.audio[0].channels, 6, "5.1 AC-3 must preserve all 6 channels");
    let at_500 = spectral_strength(&dec_51.audio[0].samples, 6, 500.0, 48_000.0);
    let at_250 = spectral_strength(&dec_51.audio[0].samples, 6, 250.0, 48_000.0);
    assert!(
        at_500 > 0.08 && at_500 > at_250 * 6.0,
        "5.1 AC-3 output must encode real 500 Hz PCM (got 500Hz={at_500:.4}, 250Hz={at_250:.4})"
    );
}

#[test]
fn h264_lossless_mode_roundtrips_yuv420p_with_zero_pixel_error() {
    let work = Work::new("h264-lossless");
    let source = synth_movie(&work, "src.mp4");

    let lossless = work.file("lossless.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({
            "source": source,
            "output": lossless,
            "speed": 1.0,
            "video_codec": "h264",
            "rate_control": "lossless",
            "interpolation": "blend"
        }),
    );
    assert_receipt_shape(&receipt);
    assert_eq!(receipt["execution"]["precision"]["rate_control"], "lossless");

    let mut src_file = fs::File::open(&source).unwrap();
    let src_tracks = media_pipeline::mp4::read_tracks(&source).unwrap();
    let src_v = src_tracks.iter().find(|t| t.is_video()).unwrap();
    let mut src_dec =
        media_pipeline::h264::BaselineH264Decoder::from_avcc(&src_v.avcc_record).unwrap();

    let mut out_file = fs::File::open(&lossless).unwrap();
    let out_tracks = media_pipeline::mp4::read_tracks(&lossless).unwrap();
    let out_v = out_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(out_v.sizes.len(), src_v.sizes.len());
    assert_eq!(
        out_v.sync_samples.len(),
        out_v.sizes.len(),
        "H.264 lossless I_PCM must mark every frame as an IDR sync sample"
    );
    let mut out_dec =
        media_pipeline::h264::BaselineH264Decoder::from_avcc(&out_v.avcc_record).unwrap();

    for i in 0..src_v.sizes.len() {
        let s_pkt = media_pipeline::mp4::read_sample(&mut src_file, src_v, i).unwrap();
        let o_pkt = media_pipeline::mp4::read_sample(&mut out_file, out_v, i).unwrap();
        let p_src = src_dec.decode_avcc_sample(&s_pkt).unwrap();
        let p_out = out_dec.decode_avcc_sample(&o_pkt).unwrap();
        assert_eq!(p_out.y, p_src.y, "H.264 lossless Y plane differed on frame {i}");
        assert_eq!(p_out.u, p_src.u, "H.264 lossless U plane differed on frame {i}");
        assert_eq!(p_out.v, p_src.v, "H.264 lossless V plane differed on frame {i}");
    }
}

#[test]
fn reordered_matroska_avc_remaps_the_decoded_pictures_in_display_order() {
    use media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
    use media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};

    let work = Work::new("picture-order");
    let source = work.file("reordered.mkv");
    let topology = media_pipeline::active_topology(false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig {
        b_frames: 1,
        ..H264EncoderConfig::new(64, 48, 25, 4000)
    });
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: encoder.avcc_record(),
        language: *b"und",
        name: "Picture".into(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: 64,
            height: 48,
            default_duration_ns: 40_000_000,
            colour: Default::default(),
            bits_per_channel: 8,
        },
    };
    let mut decoder = BaselineH264Decoder::from_avcc(&track.codec_private).unwrap();
    let mut writer = MkvWriter::create(&source, "", &[track]).unwrap();
    let mut coded = Vec::new();
    for i in 0..7u8 {
        coded.extend(encoder.encode_picture(
            &topology,
            &[40 + i * 25; 64 * 48],
            &[90 + i * 6; 32 * 24],
            &[160 - i * 5; 32 * 24],
            u64::from(i) * 40_000,
            i == 0,
        ));
    }
    coded.extend(encoder.flush_pictures(&topology));
    let mut reference = Vec::new();
    let mut b_pictures = 0;
    for (frame, _) in coded {
        if frame.composition_offset_frames < 0 {
            // The first slice starts at macroblock zero and carries B slice
            // type 1 or 6 (unsigned Exp-Golomb), with no reference priority.
            assert_eq!(frame.avcc_sample[4], 1);
            let prefix = frame.avcc_sample[5];
            assert!(prefix & 0xf0 == 0xa0 || prefix & 0xfc == 0x9c);
            b_pictures += 1;
        }
        writer
            .write_block(1, frame.pts_us / 1000, frame.keyframe, &frame.avcc_sample)
            .unwrap();
        // Establish the reference before opening the container. Decode in
        // coded order, then associate each reconstruction with its own PTS.
        let picture = decoder.decode_avcc_sample(&frame.avcc_sample).unwrap();
        reference.push((frame.pts_us, (picture.y, picture.u, picture.v)));
    }
    writer.finish(Some(280)).unwrap();
    assert_eq!(b_pictures, 3);
    reference.sort_by_key(|(pts, _)| *pts);
    assert!(reference.windows(2).all(|pair| pair[0].1 != pair[1].1));
    let index = legacy_footage::probe_matroska_precision_index(&source).unwrap();
    assert_eq!(index.video_display_to_decode, [0, 2, 1, 4, 3, 6, 5]);
    let starts: Vec<_> = (0..=7u64).map(|i| i * 40_000_000).collect();
    assert_eq!(index.video_presentation_ns, starts);

    // Seek across anchor pictures with fewer cache entries than the GOP.
    let mut reader = footage::PrecisionVideoReader::open(&source, 2).unwrap();
    for i in [6, 1, 2, 5, 4, 0, 3] {
        let footage::PrecisionFrame::Yuv(frame) = reader.load_frame(i).unwrap() else {
            panic!("expected YUV")
        };
        assert_eq!(frame.to_yuv420p8(), reference[i].1, "seek to picture {i}");
    }

    let output = work.file("display.mp4");
    let receipt = work.cli(
        "time_remap",
        json!({"source": source, "output": output, "speed": 1.0,
               "video_codec": "h264", "rate_control": "lossless", "interpolation": "blend"}),
    );
    assert_eq!(receipt["video_frames"], 7);
    let header = footage::probe_precision_header(&output).unwrap();
    assert_eq!(header.presentation_ns().unwrap(), starts);
    let result = footage::read_precision(&output).unwrap();
    assert_eq!(result.frames.len(), reference.len());
    for (frame, (pts, expected)) in result.frames.iter().zip(reference) {
        let footage::PrecisionFrame::Yuv(yuv) = frame else {
            panic!("expected YUV")
        };
        assert_eq!(yuv.to_yuv420p8(), expected, "picture at {pts} µs");
    }
}

#[test]
fn precision_yuv16_and_strict_precision_refusals() {
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    use media_pipeline::mp4::{Mp4Brand, Mp4Writer};

    let work = Work::new("precision-yuv16");
    let (w, h) = (32usize, 16usize);
    let pq = ColorMetadata::bt2020_pq();

    // Create 16-bit 4:4:4 Y416 MOV source with odd 16-bit luma codes (32001, 32003, 32005, 32007)
    // so blend midpoint 32002 cannot survive any 8/10/12-bit truncation.
    let src_y416 = work.file("src-y416.mov");
    {
        let mut writer =
            Mp4Writer::create(&src_y416, w as u32, h as u32, 24, &MediaTags::default(), &[])
                .unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(24, 1).unwrap();
        writer.set_video_codec(*b"Y416", [0; 4], Vec::new());
        writer.set_color_info(
            pq.primaries,
            pq.transfer_characteristics,
            pq.matrix_coefficients,
            pq.full_range,
        );
        for i in 0..4u16 {
            let yuv = YuvPicture::new(
                w as u32,
                h as u32,
                16,
                ChromaSubsampling::Yuv444,
                pq,
                vec![32_001 + i * 2; w * h],
                vec![24_001 + i * 2; w * h],
                vec![40_001 + i * 2; w * h],
                None,
            )
            .unwrap();
            let (_, packed) = footage::pack_yuv16(&yuv).unwrap();
            writer.write_video_sample(&packed, true).unwrap();
        }
        writer.finish().unwrap();
    }

    // 1. Auto codec in MOV preserves full 16-bit 4:4:4 Y416 with exact midpoint 32002
    let mov_out = work.file("out-y416.mov");
    let r_mov = work.cli(
        "time_remap",
        json!({"source": src_y416, "output": mov_out, "speed": 2.0, "interpolation": "blend"}),
    );
    assert_receipt_shape(&r_mov);
    assert_eq!(r_mov["execution"]["precision"]["bit_depth"], 16);
    assert_eq!(r_mov["execution"]["precision"]["chroma"], "444");
    assert_eq!(r_mov["execution"]["precision"]["video_codec"], "yuv16");
    let dec_mov = footage::read_precision(&mov_out).unwrap();
    assert_eq!(dec_mov.bit_depth, 16);
    assert_eq!(dec_mov.chroma, ChromaSubsampling::Yuv444);
    assert_eq!(dec_mov.color, pq);
    match &dec_mov.frames[1] {
        footage::PrecisionFrame::Yuv(frame) => {
            assert_eq!(frame.bit_depth(), 16);
            assert_eq!(frame.y()[0], 32_002, "16-bit midpoint 32002 must survive without truncation");
        }
        _ => panic!("expected Yuv frame from Y416 MOV"),
    }

    // 2. Explicit yuv16 4:2:2 in MKV (`Y216`) and 4:2:0 in AVI (`P016`) preserve exact 16-bit midpoint
    let mkv_out = work.file("out-y216.mkv");
    work.cli(
        "time_remap",
        json!({
            "source": src_y416,
            "output": mkv_out,
            "speed": 2.0,
            "video_codec": "yuv16",
            "bit_depth": 16,
            "chroma": "422",
            "interpolation": "blend"
        }),
    );
    let dec_mkv = footage::read_precision(&mkv_out).unwrap();
    assert_eq!(dec_mkv.bit_depth, 16);
    assert_eq!(dec_mkv.chroma, ChromaSubsampling::Yuv422);
    match &dec_mkv.frames[1] {
        footage::PrecisionFrame::Yuv(frame) => assert_eq!(frame.y()[0], 32_002),
        _ => panic!("expected Yuv frame from Y216 MKV"),
    }

    let avi_out = work.file("out-p016.avi");
    work.cli(
        "time_remap",
        json!({
            "source": src_y416,
            "output": avi_out,
            "speed": 2.0,
            "video_codec": "yuv16",
            "bit_depth": 16,
            "chroma": "420",
            "interpolation": "blend"
        }),
    );
    let dec_avi = footage::read_precision(&avi_out).unwrap();
    assert_eq!(dec_avi.bit_depth, 16);
    assert_eq!(dec_avi.chroma, ChromaSubsampling::Yuv420);
    match &dec_avi.frames[1] {
        footage::PrecisionFrame::Yuv(frame) => assert_eq!(frame.y()[0], 32_002),
        _ => panic!("expected Yuv frame from P016 AVI"),
    }

    // 3. Explicit refusals (never silently downgrade 16-bit -> 12-bit or 10-bit -> 8-bit)
    for (name, req, expect) in [
        (
            "refuse-16bit-mp4-auto.mp4",
            json!({"source": src_y416, "speed": 1.0}),
            "16-bit",
        ),
        (
            "refuse-16bit-hevc.mkv",
            json!({"source": src_y416, "speed": 1.0, "video_codec": "hevc_intra"}),
            "refuses silent downgrade",
        ),
        (
            "refuse-10bit-h264.mp4",
            json!({"source": src_y416, "speed": 1.0, "video_codec": "h264", "bit_depth": 10}),
            "8-bit",
        ),
        (
            "refuse-16bit-avi-rgba.avi",
            json!({"source": src_y416, "speed": 1.0, "video_codec": "rgba16", "bit_depth": 16}),
            "8-bit",
        ),
    ] {
        let out = work.file(name);
        let mut body = req;
        body["output"] = json!(out);
        let err = work.cli_fail("time_remap", &body.to_string());
        assert!(err.contains(expect), "{name} error was {err:?} (expected {expect:?})");
        assert!(!out.exists(), "refused call {name} must not create output file");
    }

    // Opting into one reduction must never implicitly opt into the other.
    for (codec, extension, depth, chroma) in [
        ("h264", "mp4", 8, "420"),
        ("vp8", "webm", 8, "420"),
        ("v210", "mov", 10, "422"),
    ] {
        for (field, value, missing) in [
            ("bit_depth", json!(depth), "chroma"),
            ("chroma", json!(chroma), "bit_depth"),
        ] {
            let out = work.file(&format!("implicit-{codec}-{missing}.{extension}"));
            let mut request = json!({
                "source": src_y416, "output": out, "speed": 1.0, "video_codec": codec
            });
            request[field] = value;
            let err = work.cli_fail("time_remap", &request.to_string());
            assert!(
                err.contains(missing),
                "expected {missing} guidance for {codec}, got {err}"
            );
            assert!(
                !out.exists(),
                "implicit {missing} reduction published {out:?}"
            );
        }
    }
    let explicit = work.file("reduced.mp4");
    work.cli(
        "time_remap",
        json!({"source": src_y416, "output": explicit, "speed": 1.0,
               "video_codec": "h264", "bit_depth": 8, "chroma": "420"}),
    );
    let clip = footage::read_precision(&explicit).unwrap();
    assert_eq!(
        (clip.bit_depth, clip.chroma),
        (8, ChromaSubsampling::Yuv420)
    );
    assert_eq!(clip.frames.len(), 4);
}

#[test]
fn measured_bitrate_enforcement_across_h264_hevc_vp8_and_mezzanine_refusal() {
    let work = Work::new("rc-measured");

    // 48-frame (2 seconds @ 24 fps) high-detail moving texture clip so rate control & 1s window work hard
    let (w, h) = (96usize, 64usize);
    let src = work.file("complex.mp4");
    let frames: Vec<Vec<u8>> = (0..48usize)
        .map(|f| {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for r in 0..h {
                for c in 0..w {
                    let v1 = (((r * 19 + c * 31 + f * 23) ^ (r * 7 + f * 11)) % 256) as u8;
                    let v2 = (((r * 13 + c * 17 + f * 37) % 256)) as u8;
                    let v3 = (255 - ((r * 29 + c * 11 + f * 19) % 256)) as u8;
                    rgb.extend_from_slice(&[v1, v2, v3]);
                }
            }
            rgb
        })
        .collect();
    footage::write(
        &src,
        &Clip {
            width: w,
            height: h,
            fps: (24, 1),
            frames,
            audio: Vec::new(),
        },
        4000,
    )
    .unwrap();

    let mp4_video_metrics = |path: &Path| -> (f64, f64, usize) {
        let tracks = media_pipeline::mp4::read_tracks(path).unwrap();
        let vt = tracks.iter().find(|t| t.is_video()).unwrap();
        let total_bytes: usize = vt.sizes.iter().map(|&s| s as usize).sum();
        let duration_s = vt.sizes.len() as f64 / 24.0;
        let avg_kbps = (total_bytes as f64 * 8.0) / (duration_s * 1000.0);
        let mut peak_1s_kbps = 0.0f64;
        for win in vt.sizes.windows(24) {
            let win_bytes: usize = win.iter().map(|&s| s as usize).sum();
            peak_1s_kbps = peak_1s_kbps.max((win_bytes as f64 * 8.0) / 1000.0);
        }
        (avg_kbps, peak_1s_kbps, total_bytes)
    };

    // Parse EBML WebM SimpleBlocks (track 1 = video) to measure exact VP8 average and 1s peak bitrate.
    let webm_video_metrics = |path: &Path| -> (f64, f64, usize, usize) {
        fn read_vint(buf: &[u8], pos: usize, strip_marker: bool) -> Option<(u64, usize)> {
            let b0 = *buf.get(pos)?;
            if b0 == 0 {
                return None;
            }
            let len = b0.leading_zeros() as usize + 1;
            if len > 8 || pos + len > buf.len() {
                return None;
            }
            let mut val = if strip_marker {
                if len >= 8 {
                    0
                } else {
                    u64::from(b0 & (0xFFu8 >> len))
                }
            } else {
                u64::from(b0)
            };
            for &b in &buf[pos + 1..pos + len] {
                val = (val << 8) | u64::from(b);
            }
            Some((val, len))
        }
        fn collect_track1_blocks(buf: &[u8], out: &mut Vec<usize>) {
            let mut pos = 0usize;
            while pos < buf.len() {
                let Some((id, id_len)) = read_vint(buf, pos, false) else {
                    break;
                };
                let Some((size, sz_len)) = read_vint(buf, pos + id_len, true) else {
                    break;
                };
                let data_start = pos + id_len + sz_len;
                let unknown_size = size == (1u64 << (7 * sz_len)) - 1;
                let data_end = if unknown_size {
                    buf.len()
                } else {
                    data_start.saturating_add(size as usize).min(buf.len())
                };
                match id {
                    // Segment, Cluster, BlockGroup -> recurse
                    0x1853_8067 | 0x1F43_B675 | 0xA0 => {
                        collect_track1_blocks(&buf[data_start..data_end], out);
                    }
                    // SimpleBlock (0xA3) or Block (0xA1): track_num vint + 2-byte timecode + 1-byte flags
                    0xA3 | 0xA1 => {
                        let block = &buf[data_start..data_end];
                        if let Some((track_num, tlen)) = read_vint(block, 0, true) {
                            if track_num == 1 && block.len() >= tlen + 3 {
                                out.push(block.len() - (tlen + 3));
                            }
                        }
                    }
                    _ => {}
                }
                if data_end <= pos {
                    break;
                }
                pos = data_end;
            }
        }
        let bytes = fs::read(path).unwrap();
        let mut sizes = Vec::new();
        collect_track1_blocks(&bytes, &mut sizes);
        assert!(
            !sizes.is_empty(),
            "WebM output {} contained no track-1 video blocks",
            path.display()
        );
        let total_bytes: usize = sizes.iter().sum();
        let duration_s = sizes.len() as f64 / 24.0;
        let avg_kbps = (total_bytes as f64 * 8.0) / (duration_s * 1000.0);
        let mut peak_1s_kbps = 0.0f64;
        for win in sizes.windows(24) {
            let win_bytes: usize = win.iter().sum();
            peak_1s_kbps = peak_1s_kbps.max((win_bytes as f64 * 8.0) / 1000.0);
        }
        (avg_kbps, peak_1s_kbps, total_bytes, sizes.len())
    };

    // 1. H.264 2-pass VBR, 1-pass VBR, CBR, and CRF+max strict ceiling enforcement (ZERO overshoot)
    let h264_lo = work.file("h264-vbr2-lo.mp4");
    let h264_hi = work.file("h264-vbr2-hi.mp4");
    let h264_vbr1 = work.file("h264-vbr1-lo.mp4");
    let h264_cbr = work.file("h264-cbr.mp4");
    let h264_crf_cap = work.file("h264-crf-cap.mp4");
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": h264_lo, "speed": 1.0, "interpolation": "blend",
            "rate_control": "vbr_2pass", "bitrate_kbps": 180, "max_bitrate_kbps": 260
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": h264_hi, "speed": 1.0, "interpolation": "blend",
            "rate_control": "vbr_2pass", "bitrate_kbps": 1800, "max_bitrate_kbps": 2600
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": h264_vbr1, "speed": 1.0, "interpolation": "blend",
            "rate_control": "vbr_1pass", "bitrate_kbps": 180, "max_bitrate_kbps": 260
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": h264_cbr, "speed": 1.0, "interpolation": "blend",
            "rate_control": "cbr", "bitrate_kbps": 240
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": h264_crf_cap, "speed": 1.0, "interpolation": "blend",
            "rate_control": "crf", "crf": 18.0, "max_bitrate_kbps": 260
        }),
    );
    let (lo_avg, lo_peak, lo_bytes) = mp4_video_metrics(&h264_lo);
    let (hi_avg, hi_peak, hi_bytes) = mp4_video_metrics(&h264_hi);
    let (vbr1_avg, vbr1_peak, _) = mp4_video_metrics(&h264_vbr1);
    let (cbr_avg, cbr_peak, _) = mp4_video_metrics(&h264_cbr);
    let (_, crf_cap_peak, _) = mp4_video_metrics(&h264_crf_cap);
    assert!(
        lo_bytes < hi_bytes && lo_avg < hi_avg,
        "H.264 2-pass VBR 180 kbps ({lo_bytes} B, avg={lo_avg:.1}) must be smaller than 1800 kbps ({hi_bytes} B, avg={hi_avg:.1})"
    );
    assert!(
        lo_peak <= 260.0,
        "H.264 2-pass VBR peak 1s bitrate ({lo_peak:.2} kbps) exceeded strict max_bitrate_kbps=260 ceiling"
    );
    assert!(
        hi_peak <= 2600.0,
        "H.264 2-pass VBR high peak 1s bitrate ({hi_peak:.2} kbps) exceeded strict max_bitrate_kbps=2600 ceiling"
    );
    assert!(
        lo_avg <= 260.0 && lo_avg >= 40.0,
        "H.264 2-pass VBR average ({lo_avg:.2} kbps) must conform near target 180 kbps without overshoot"
    );
    assert!(
        vbr1_peak <= 260.0 && vbr1_avg <= 260.0,
        "H.264 1-pass VBR peak ({vbr1_peak:.2}) / avg ({vbr1_avg:.2}) exceeded strict max_bitrate_kbps=260 ceiling"
    );
    assert!(
        cbr_peak <= 240.0 && cbr_avg <= 240.0,
        "H.264 CBR peak ({cbr_peak:.2}) / avg ({cbr_avg:.2}) exceeded strict bitrate_kbps=240 ceiling"
    );
    assert!(
        crf_cap_peak <= 260.0,
        "H.264 CRF+max peak 1s bitrate ({crf_cap_peak:.2} kbps) exceeded strict max_bitrate_kbps=260 ceiling"
    );
    assert_eq!(footage::read(&h264_lo).unwrap().frames.len(), 48);
    assert_eq!(footage::read(&h264_cbr).unwrap().frames.len(), 48);

    // 2. HEVC 10-bit CQP (low QP >> high QP bytes) and VBR 2-pass strict ceiling enforcement
    let hevc_q14 = work.file("hevc10-q14.mp4");
    let hevc_q42 = work.file("hevc10-q42.mp4");
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": hevc_q14, "speed": 1.0, "interpolation": "blend",
            "video_codec": "hevc_intra", "bit_depth": 10, "rate_control": "cqp", "qp": 14
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": hevc_q42, "speed": 1.0, "interpolation": "blend",
            "video_codec": "hevc_intra", "bit_depth": 10, "rate_control": "cqp", "qp": 42
        }),
    );
    let (_, _, hevc_q14_bytes) = mp4_video_metrics(&hevc_q14);
    let (_, _, hevc_q42_bytes) = mp4_video_metrics(&hevc_q42);
    assert!(
        hevc_q14_bytes > hevc_q42_bytes,
        "HEVC 10-bit CQP 14 ({hevc_q14_bytes} B) must exceed CQP 42 ({hevc_q42_bytes} B)"
    );
    assert_eq!(footage::read_precision(&hevc_q14).unwrap().bit_depth, 10);

    let hevc_vbr_lo = work.file("hevc10-vbr2-lo.mp4");
    let hevc_vbr_hi = work.file("hevc10-vbr2-hi.mp4");
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": hevc_vbr_lo, "speed": 1.0, "interpolation": "blend",
            "video_codec": "hevc_intra", "bit_depth": 10,
            "rate_control": "vbr_2pass", "bitrate_kbps": 350, "max_bitrate_kbps": 500
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": hevc_vbr_hi, "speed": 1.0, "interpolation": "blend",
            "video_codec": "hevc_intra", "bit_depth": 10,
            "rate_control": "vbr_2pass", "bitrate_kbps": 2500, "max_bitrate_kbps": 3500
        }),
    );
    let (hevc_lo_avg, hevc_lo_peak, hevc_lo_bytes) = mp4_video_metrics(&hevc_vbr_lo);
    let (hevc_hi_avg, hevc_hi_peak, hevc_hi_bytes) = mp4_video_metrics(&hevc_vbr_hi);
    assert!(
        hevc_lo_bytes < hevc_hi_bytes && hevc_lo_avg < hevc_hi_avg,
        "HEVC 2-pass VBR 350 kbps ({hevc_lo_bytes} B, avg={hevc_lo_avg:.1}) must be smaller than 2500 kbps ({hevc_hi_bytes} B, avg={hevc_hi_avg:.1})"
    );
    assert!(
        hevc_lo_peak <= 500.0 && hevc_lo_avg <= 500.0,
        "HEVC 2-pass VBR peak ({hevc_lo_peak:.2} kbps) / avg ({hevc_lo_avg:.2} kbps) exceeded strict max_bitrate_kbps=500 ceiling"
    );
    assert!(
        hevc_hi_peak <= 3500.0,
        "HEVC 2-pass VBR high peak ({hevc_hi_peak:.2} kbps) exceeded strict max_bitrate_kbps=3500 ceiling"
    );
    assert_eq!(footage::read_precision(&hevc_vbr_lo).unwrap().frames.len(), 48);

    // 3. VP8 WebM CQP and 2-pass VBR strict ceiling enforcement (measured directly from EBML blocks)
    let vp8_q12 = work.file("vp8-q12.webm");
    let vp8_q44 = work.file("vp8-q44.webm");
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": vp8_q12, "speed": 1.0, "interpolation": "blend",
            "rate_control": "cqp", "qp": 12
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": vp8_q44, "speed": 1.0, "interpolation": "blend",
            "rate_control": "cqp", "qp": 44
        }),
    );
    assert!(
        fs::metadata(&vp8_q12).unwrap().len() > fs::metadata(&vp8_q44).unwrap().len(),
        "VP8 WebM CQP 12 must exceed CQP 44"
    );

    let vp8_lo = work.file("vp8-vbr2-lo.webm");
    let vp8_hi = work.file("vp8-vbr2-hi.webm");
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": vp8_lo, "speed": 1.0, "interpolation": "blend",
            "rate_control": "vbr_2pass", "bitrate_kbps": 220, "max_bitrate_kbps": 340
        }),
    );
    work.cli(
        "time_remap",
        json!({
            "source": src, "output": vp8_hi, "speed": 1.0, "interpolation": "blend",
            "rate_control": "vbr_2pass", "bitrate_kbps": 2200, "max_bitrate_kbps": 3200
        }),
    );
    let (vp8_lo_avg, vp8_lo_peak, vp8_lo_bytes, vp8_lo_frames) = webm_video_metrics(&vp8_lo);
    let (vp8_hi_avg, vp8_hi_peak, vp8_hi_bytes, vp8_hi_frames) = webm_video_metrics(&vp8_hi);
    assert_eq!(vp8_lo_frames, 48);
    assert_eq!(vp8_hi_frames, 48);
    assert!(
        vp8_lo_bytes < vp8_hi_bytes && vp8_lo_avg < vp8_hi_avg,
        "VP8 2-pass VBR 220 kbps ({vp8_lo_bytes} B, avg={vp8_lo_avg:.1}) must be smaller than 2200 kbps ({vp8_hi_bytes} B, avg={vp8_hi_avg:.1})"
    );
    assert!(
        vp8_lo_peak <= 340.0 && vp8_lo_avg <= 340.0,
        "VP8 2-pass VBR peak ({vp8_lo_peak:.2} kbps) / avg ({vp8_lo_avg:.2} kbps) exceeded strict max_bitrate_kbps=340 ceiling"
    );
    assert!(
        vp8_hi_peak <= 3200.0,
        "VP8 2-pass VBR high peak ({vp8_hi_peak:.2} kbps) exceeded strict max_bitrate_kbps=3200 ceiling"
    );

    // 4. Impossible bitrate ceilings refuse explicitly across all lossy codecs and leave no output file
    for (name, req) in [
        (
            "impossible-h264.mp4",
            json!({"source": src, "speed": 1.0, "interpolation": "blend", "rate_control": "cbr", "bitrate_kbps": 1}),
        ),
        (
            "impossible-hevc.mp4",
            json!({"source": src, "speed": 1.0, "interpolation": "blend", "video_codec": "hevc_intra", "bit_depth": 10, "rate_control": "cbr", "bitrate_kbps": 1}),
        ),
        (
            "impossible-vp8.webm",
            json!({"source": src, "speed": 1.0, "interpolation": "blend", "rate_control": "cbr", "bitrate_kbps": 1}),
        ),
    ] {
        let out = work.file(name);
        let mut body = req;
        body["output"] = json!(out);
        let err = work.cli_fail("time_remap", &body.to_string());
        assert!(
            err.to_ascii_lowercase().contains("bitrate")
                || err.to_ascii_lowercase().contains("ceiling"),
            "{name} impossible ceiling should report a bitrate ceiling error, got: {err}"
        );
        assert!(
            !out.exists(),
            "impossible ceiling refusal {name} must clean up partial output file"
        );
    }

    // 5. Scoped refusals for VP8 lossless & lossy rate control on uncompressed mezzanine codecs
    for (name, req, expect) in [
        (
            "refuse-vp8-lossless.webm",
            json!({"source": src, "speed": 1.0, "rate_control": "lossless"}),
            "VP8 does not support lossless",
        ),
        (
            "refuse-v210-cbr.mov",
            json!({"source": src, "speed": 1.0, "video_codec": "v210", "rate_control": "cbr", "bitrate_kbps": 4000}),
            "Uncompressed mezzanine",
        ),
        (
            "refuse-yuv16-qp.mov",
            json!({"source": src, "speed": 1.0, "video_codec": "yuv16", "bit_depth": 16, "qp": 20}),
            "Uncompressed mezzanine",
        ),
        (
            "refuse-rgba16-2pass.mov",
            json!({"source": src, "speed": 1.0, "video_codec": "rgba16", "passes": 2}),
            "Uncompressed mezzanine",
        ),
    ] {
        let out = work.file(name);
        let mut body = req;
        body["output"] = json!(out);
        let err = work.cli_fail("time_remap", &body.to_string());
        assert!(err.contains(expect), "{name} error was {err:?}");
        assert!(!out.exists(), "refused call {name} wrote a file");
    }
}

#[test]
fn r16_predecode_memory_budget_streaming_and_r20_execution_receipt() {
    let work = Work::new("r16-r20");
    let (w, h) = (64usize, 48usize);
    let src = work.file("stream48-multitrack.mp4");
    // Real 48-frame 2-second clip WITH 2 stereo 48 kHz audio tracks (~1.5 MiB uncompressed f32 PCM)
    // so resident audio MUST be accounted for in R16 budgets (never omitted).
    let mut clip = synth_clip(w, h, 48, (24, 1), 48_000, 2, 96_000, 0);
    clip.audio[0].name = "Dialogue".into();
    clip.audio[0].language = *b"eng";
    let mut alt = clip.audio[0].clone();
    alt.name = "Music".into();
    alt.language = *b"fra";
    alt.samples = (0..96_000usize)
        .flat_map(|i| {
            let s = (std::f64::consts::TAU * 660.0 * i as f64 / 48_000.0).sin() as f32 * 0.30;
            [s, s]
        })
        .collect();
    clip.audio.push(alt);
    footage::write(&src, &clip, 800).unwrap();

    // Also build real Matroska (MKV) and AVI sources with 2 audio tracks so streaming audio readers
    // (File::seek, never std::fs::read whole-file buffering) are tested end-to-end.
    let src_mkv = work.file("stream48-multitrack.mkv");
    let src_avi = work.file("stream48-multitrack.avi");
    work.cli(
        "time_remap",
        json!({"source": src, "output": src_mkv, "speed": 1.0, "interpolation": "blend", "audio_codec": "pcm"}),
    );
    work.cli(
        "time_remap",
        json!({"source": src, "output": src_avi, "speed": 1.0, "interpolation": "blend", "audio_codec": "pcm"}),
    );

    // 1. Pre-decode R16 refusal when ceiling is below minimum streaming working set (16 KiB)
    work.settings_json(&["--settings-set", "memory_budget.mode=standard"]);
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=16384"]);
    let refused = work.file("too-tight.mp4");
    let err = work.cli_fail(
        "time_remap",
        &json!({"source": src, "output": refused, "speed": 1.0, "interpolation": "blend"})
            .to_string(),
    );
    assert!(
        err.contains("exceeds the current memory budget"),
        "expected R16 pre-decode memory refusal, got: {err}"
    );
    assert!(!refused.exists(), "R16 pre-decode refusal must not write output file");

    // 2. Bounded chunked streaming WITH 2 real audio tracks (~1.54 MiB combined PCM) under a
    //    tight 1.2 MiB ceiling (STRICTLY LESS than the 1.54 MiB combined audio PCM!):
    //    succeeds across MP4, MKV, and AVI because audio streams sequentially into disk spools
    //    and video streams in bounded chunks, keeping measured peak <= 1.2 MiB.
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=1200000"]);
    for (tag, source_path, out_ext) in [
        ("mp4", &src, "mp4"),
        ("mkv", &src_mkv, "mkv"),
        ("avi", &src_avi, "avi"),
    ] {
        let streamed = work.file(&format!("streamed-{tag}.{out_ext}"));
        let r_stream = work.cli(
            "time_remap",
            json!({
                "source": source_path,
                "output": streamed,
                "speed": 1.0,
                "interpolation": "blend",
                "audio_mode": "resample",
                "accelerator": "cpu"
            }),
        );
        assert_receipt_shape(&r_stream);
        assert_eq!(r_stream["video_frames"], 48, "{tag} identity frame count");
        assert_eq!(r_stream["audio_tracks"], 2);
        assert_eq!(r_stream["execution"]["memory_policy"], "standard");
        assert_eq!(r_stream["execution"]["memory_ceiling_bytes"], 1_200_000);
        assert_eq!(
            r_stream["execution"]["audio_residency"], "disk-spooled",
            "{tag} multi-track audio exceeding 1.2 MiB ceiling must spool sequentially to disk: {r_stream}"
        );
        assert_eq!(r_stream["execution"]["accelerator_requested"], "cpu");
        assert_eq!(r_stream["execution"]["device_id"], "cpu:0");
        assert_eq!(r_stream["execution"]["fallback_used"], false);
        assert!(
            r_stream["execution"]["peak_working_set_bytes"].as_u64().unwrap() <= 1_200_000,
            "{tag} measured peak_working_set_bytes exceeded ceiling: {r_stream}"
        );
        assert_eq!(
            r_stream["execution"]["bytes_written"].as_u64().unwrap(),
            fs::metadata(&streamed).unwrap().len(),
            "{tag} bytes_written must match exact output file size"
        );
        let dec = footage::read(&streamed).unwrap();
        assert_eq!(dec.frames.len(), 48);
        assert_eq!(dec.audio.len(), 2, "{tag} must preserve both audio tracks");
        let tone1 = spectral_strength(&dec.audio[0].samples, 2, 440.0, 48_000.0);
        let tone2 = spectral_strength(&dec.audio[1].samples, 2, 660.0, 48_000.0);
        assert!(tone1 > 0.05 && tone2 > 0.05, "{tag} spooled audio tones lost: {tone1}, {tone2}");
    }

    // Also test a very tight ceiling (140 KiB) on video-only MP4 to verify chunk_frames < 48
    let video_only_src = work.file("video-only-48.mp4");
    let mut vo = clip.clone();
    vo.audio.clear();
    footage::write(&video_only_src, &vo, 800).unwrap();
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=140000"]);
    let vo_streamed = work.file("vo-streamed.mp4");
    let r_vo = work.cli(
        "time_remap",
        json!({
            "source": video_only_src,
            "output": vo_streamed,
            "speed": 1.0,
            "interpolation": "blend",
            "accelerator": "cpu"
        }),
    );
    assert_receipt_shape(&r_vo);
    assert_eq!(r_vo["execution"]["residency"], "chunked-streaming");
    assert_eq!(r_vo["execution"]["audio_residency"], "none");
    assert!(
        r_vo["execution"]["chunk_frames"].as_u64().unwrap() < 48,
        "tight ceiling must stream in chunks < 48 frames: {r_vo}"
    );
    assert!(
        r_vo["execution"]["peak_working_set_bytes"].as_u64().unwrap() <= 140_000,
        "measured peak_working_set_bytes exceeded 140 KiB ceiling: {r_vo}"
    );

    // 3. YOLO mode lifts BOTH the tight 16 KiB software ceiling AND fixed 32/16 chunk caps!
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=16384"]);
    work.settings_json(&["--settings-set", "memory_budget.mode=yolo"]);
    let yolo_out = work.file("yolo.mp4");
    let r_yolo = work.cli(
        "time_remap",
        json!({
            "source": src,
            "output": yolo_out,
            "speed": 1.0,
            "interpolation": "blend",
            "accelerator": "auto"
        }),
    );
    assert_receipt_shape(&r_yolo);
    assert_eq!(r_yolo["execution"]["memory_policy"], "yolo");
    assert_eq!(
        r_yolo["execution"]["chunk_frames"], 48,
        "YOLO mode must NOT impose fixed 32/16 frame chunk caps: {r_yolo}"
    );
    assert_eq!(
        r_yolo["execution"]["residency"], "yolo-unbounded",
        "YOLO mode must run uncapped without software streaming cap: {r_yolo}"
    );
    assert!(
        r_yolo["execution"]["memory_ceiling_bytes"].as_u64().unwrap() > 16_384,
        "YOLO mode must lift the configured software memory cap: {r_yolo}"
    );
    let yolo_dec = footage::read(&yolo_out).unwrap();
    assert_eq!(yolo_dec.frames.len(), 48);
    assert_eq!(yolo_dec.audio.len(), 2);

    // 4. Explicit auto/gpu/npu routing reports real live device identity + measured execution
    work.settings_json(&["--settings-set", "memory_budget.mode=standard"]);
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=0"]);
    for req_accel in ["auto", "gpu", "npu"] {
        let out = work.file(&format!("accel-{req_accel}.mp4"));
        let r = work.cli(
            "time_remap",
            json!({
                "source": video_only_src,
                "output": out,
                "speed": 1.0,
                "interpolation": "motion",
                "accelerator": req_accel
            }),
        );
        assert_receipt_shape(&r);
        let exec = &r["execution"];
        assert_eq!(exec["accelerator_requested"], req_accel);
        assert!(exec["bytes_processed"].as_u64().unwrap() > 0);
        // Live OS working set is reported on Windows and Linux
        assert!(
            exec["process_working_set_bytes"].as_u64().unwrap() > 0,
            "live process_working_set_bytes should be > 0: {r}"
        );
        // If any hardware dispatches ran, executed_devices must record real hardware device identity
        if exec["accelerator_dispatches"].as_u64().unwrap_or(0) > 0 {
            let hw = exec["executed_devices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|d| d["backend"].as_str() != Some("cpu"))
                .expect("accelerator_dispatches > 0 must list hardware device in executed_devices");
            assert!(
                hw["dispatches"].as_u64().unwrap_or(0) > 0,
                "executed hardware device must have measured dispatches: {r}"
            );
            assert!(
                !hw["name"].as_str().unwrap_or("").is_empty(),
                "executed hardware device must report real device name: {r}"
            );
        }
        if exec["fallback_used"].as_bool().unwrap() {
            assert!(
                !exec["fallback_reason"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty(),
                "fallback_used=true must report a truthful fallback_reason: {r}"
            );
        }
        assert_eq!(footage::read(&out).unwrap().frames.len(), 48);
    }

    // 4b. Verify real fractional-frame optical-flow hardware offload when an OS-native GPU
    //     is discovered (small 4-frame clip so explicit GPU dispatch finishes in a few seconds).
    let mut short_vo = vo.clone();
    short_vo.frames.truncate(4);
    let short_src = work.file("video-only-4.mp4");
    footage::write(&short_src, &short_vo, 800).unwrap();
    let gpu_motion_out = work.file("accel-gpu-motion.mp4");
    let r_gpu_motion = work.cli(
        "time_remap",
        json!({
            "source": short_src,
            "output": gpu_motion_out,
            "speed": 2.0,
            "interpolation": "motion",
            "refinements": 1,
            "accelerator": "gpu"
        }),
    );
    assert_receipt_shape(&r_gpu_motion);
    let gm_exec = &r_gpu_motion["execution"];
    let has_gpu = gm_exec["discovered_devices"]
        .as_array()
        .is_some_and(|devs| devs.iter().any(|d| d["backend"].as_str() == Some("gpu")));
    if has_gpu {
        assert!(
            gm_exec["accelerator_dispatches"].as_u64().unwrap_or(0) > 0,
            "explicit GPU optical-flow remap on a GPU host must record accelerator_dispatches > 0: {r_gpu_motion}"
        );
        assert!(
            gm_exec["accelerator_compute_bytes"].as_u64().unwrap_or(0) > 0,
            "explicit GPU optical-flow remap must record accelerator_compute_bytes > 0: {r_gpu_motion}"
        );
        assert!(
            gm_exec["executed_devices"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["backend"].as_str() == Some("gpu") && d["dispatches"].as_u64().unwrap_or(0) > 0),
            "executed_devices must include GPU device with measured dispatches: {r_gpu_motion}"
        );
    }
    assert!(footage::read(&gpu_motion_out).unwrap().frames.len() >= 4);

    // 5. Artifact-free ordinary execution + scoped-failure isolation (no leftover spool/temp files)
    let clean_work = Work::new("r8-clean");
    let clean_src = synth_movie(&clean_work, "in.mp4");
    let bad_out = clean_work.file("failed.mp4");
    let _ = clean_work.cli_fail(
        "time_remap",
        &json!({"source": clean_src, "output": bad_out, "speed": 1.0, "rate_control": "cbr", "bitrate_kbps": 1}).to_string(),
    );
    assert!(!bad_out.exists(), "scoped failure left behind partial output");
    let good_out = clean_work.file("ok.mp4");
    let r_good = clean_work.cli(
        "time_remap",
        json!({"source": clean_src, "output": good_out, "speed": 1.0, "interpolation": "blend"}),
    );
    assert_receipt_shape(&r_good);
    assert_eq!(footage::read(&good_out).unwrap().frames.len(), 24);
    let stray: Vec<_> = fs::read_dir(&clean_work.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("spool") || name.ends_with(".tmp"))
        .collect();
    assert!(
        stray.is_empty(),
        "ordinary execution left stray temporary/spool artifacts: {stray:?}"
    );

    // 6. Compressed+decoded audio peak accounting: probe header reports non-zero
    //    compressed & decode peak bytes; AC-3 contiguous buffer peak exceeds raw PCM
    //    estimate, while streaming AAC/ALAC decodes packet-by-packet without full
    //    compressed-track overlap; tight ceiling strictly below decode peak refuses
    //    before writing output.
    let alac_src = work.file("alac-peak.mov");
    let ac3_src = work.file("ac3-peak.mp4");
    work.cli(
        "time_remap",
        json!({"source": src, "output": alac_src, "speed": 1.0, "interpolation": "blend", "audio_codec": "alac"}),
    );
    work.cli(
        "time_remap",
        json!({"source": src, "output": ac3_src, "speed": 1.0, "interpolation": "blend", "audio_codec": "ac3"}),
    );
    let hdr_aac = footage::probe_precision_header(&src).unwrap();
    let hdr_alac = footage::probe_precision_header(&alac_src).unwrap();
    let hdr_ac3 = footage::probe_precision_header(&ac3_src).unwrap();
    for (label, hdr) in [("aac", &hdr_aac), ("alac", &hdr_alac), ("ac3", &hdr_ac3)] {
        assert_eq!(hdr.audio_tracks, 2, "{label} track count");
        assert_eq!(hdr.audio_track_decode_peak_bytes.len(), 2, "{label} decode peak len");
        for i in 0..2 {
            assert!(
                hdr.audio_track_compressed_bytes[i] > 0,
                "{label} track {i} compressed bytes must be > 0"
            );
            assert!(
                hdr.audio_track_decode_peak_bytes[i] > hdr.audio_track_estimated_bytes[i],
                "{label} track {i} decode peak ({}) must exceed raw PCM estimate ({})",
                hdr.audio_track_decode_peak_bytes[i],
                hdr.audio_track_estimated_bytes[i]
            );
        }
    }
    // Contiguous-buffer AC-3 decode peak must explicitly include full compressed buffer + PCM.
    assert!(
        hdr_ac3.audio_track_decode_peak_bytes[0]
            >= hdr_ac3.audio_track_estimated_bytes[0] + hdr_ac3.audio_track_compressed_bytes[0],
        "AC-3 decode peak must include full compressed buffer + decoded PCM"
    );
    // Streaming AAC/ALAC decode peak stays strictly below full compressed + PCM overlap when
    // compressed track exceeds 64 KiB, or accounts for at least max_packet + PCM.
    let alac_out = work.file("alac-remapped.mov");
    work.settings_json(&["--settings-set", "memory_budget.mode=standard"]);
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=1200000"]);
    let r_alac = work.cli(
        "time_remap",
        json!({
            "source": alac_src,
            "output": alac_out,
            "speed": 1.0,
            "interpolation": "blend",
            "audio_mode": "resample",
            "audio_codec": "alac",
            "accelerator": "cpu"
        }),
    );
    assert_receipt_shape(&r_alac);
    assert!(
        r_alac["execution"]["peak_working_set_bytes"].as_u64().unwrap() <= 1_200_000,
        "streaming ALAC remap peak exceeded 1.2 MiB ceiling: {r_alac}"
    );
    assert_eq!(footage::read(&alac_out).unwrap().audio.len(), 2);

    // Budget set strictly between raw PCM and AC-3 decode peak must refuse cleanly before write.
    let ac3_tight = hdr_ac3.audio_track_estimated_bytes[0] + 1024;
    if ac3_tight < hdr_ac3.audio_track_decode_peak_bytes[0] {
        work.settings_json(&[
            "--settings-set",
            &format!("memory_budget.ceiling_bytes={ac3_tight}"),
        ]);
        let refused_ac3 = work.file("ac3-refused.mp4");
        let err_ac3 = work.cli_fail(
            "time_remap",
            &json!({
                "source": ac3_src,
                "output": refused_ac3,
                "speed": 1.0,
                "interpolation": "blend",
                "audio_mode": "resample",
                "accelerator": "cpu"
            })
            .to_string(),
        );
        assert!(
            err_ac3.contains("memory budget"),
            "AC-3 compressed+decoded overlap over ceiling must be refused: {err_ac3}"
        );
        assert!(!refused_ac3.exists(), "refused AC-3 remap must not write output");
    }
}

#[test]
fn target_fps_above_1000_uses_presentation_clock_representability_across_cli_settings_and_rpc() {
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    use media_pipeline::mp4::{Mp4Brand, Mp4Writer};

    let work = Work::new("target-fps-high");
    // Short 4-frame clip at 400 fps (10 ms duration) so 1,200 fps and 2,400 fps
    // produce compact 12- and 24-frame real MKV outputs quickly.
    let src = work.file("fast-src.mov");
    let mut writer = Mp4Writer::create(&src, 32, 16, 400, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(400, 1).unwrap();
    writer.set_video_codec(*b"Y416", [0; 4], Vec::new());
    for i in 0..4u16 {
        let frame = YuvPicture::new(
            32,
            16,
            16,
            ChromaSubsampling::Yuv444,
            ColorMetadata::bt709(),
            vec![10_000 + i * 8_000; 32 * 16],
            vec![32_768; 32 * 16],
            vec![32_768; 32 * 16],
            None,
        )
        .unwrap();
        let (_, packed) = footage::pack_yuv16(&frame).unwrap();
        writer.write_video_sample(&packed, true).unwrap();
    }
    writer.finish().unwrap();

    // 1. CLI accepts numeric and rational target_fps > 1000.
    let out_1200 = work.file("out-1200.mkv");
    let r1200 = work.cli(
        "time_remap",
        json!({
            "source": src,
            "output": out_1200,
            "speed": 1.0,
            "interpolation": "blend",
            "cfr": true,
            "target_fps": 1200,
            "video_codec": "yuv16"
        }),
    );
    assert_eq!(r1200["video_frames"], 12);
    assert_eq!(r1200["execution"]["timing"]["nominal_fps_num"], 1200);
    assert_eq!(r1200["execution"]["timing"]["nominal_fps_den"], 1);
    assert_eq!(footage::read(&out_1200).unwrap().frames.len(), 12);

    let out_rat = work.file("out-2400-rat.mkv");
    let r_rat = work.cli(
        "time_remap",
        json!({
            "source": src,
            "output": out_rat,
            "speed": 1.0,
            "interpolation": "blend",
            "cfr": true,
            "target_fps": "24000/10",
            "video_codec": "yuv16"
        }),
    );
    assert_eq!(r_rat["video_frames"], 24);
    assert_eq!(r_rat["execution"]["timing"]["nominal_fps_num"], 2400);
    assert_eq!(r_rat["execution"]["timing"]["nominal_fps_den"], 1);

    // 2. Settings + RPC/MCP accept target_fps > 1000 and reject rates above the 1 GHz presentation clock.
    work.settings_json(&["--settings-set", "time_remap.target_fps=1500"]);
    let server = Server::start(&work);
    let out_rpc = work.file("out-rpc-1500.mkv");
    let r_rpc = server.tool(
        "time_remap",
        json!({
            "source": src,
            "output": out_rpc,
            "speed": 1.0,
            "interpolation": "blend",
            "cfr": true,
            "video_codec": "yuv16"
        }),
    );
    assert_eq!(r_rpc["video_frames"], 15);
    assert_eq!(r_rpc["execution"]["timing"]["nominal_fps_num"], 1500);
    assert_eq!(r_rpc["execution"]["timing"]["nominal_fps_den"], 1);

    let bad_out = work.file("bad-fps.mkv");
    let err_num = server.tool_fail(
        "time_remap",
        json!({
            "source": src,
            "output": bad_out,
            "speed": 1.0,
            "cfr": true,
            "target_fps": 1_000_000_001u64
        }),
    );
    assert!(
        err_num.contains("presentation clock"),
        "rate above 1 GHz presentation clock must fail truthfully: {err_num}"
    );
    let err_rat = work.cli_fail(
        "time_remap",
        &json!({
            "source": src,
            "output": bad_out,
            "speed": 1.0,
            "cfr": true,
            "target_fps": "1000000001/1"
        })
        .to_string(),
    );
    assert!(
        err_rat.contains("presentation clock"),
        "rational rate above 1 GHz presentation clock must fail truthfully: {err_rat}"
    );
    assert!(!bad_out.exists());
}

#[test]
fn audio_sync_offset_range_is_runtime_configurable_without_fixed_60s_cap() {
    let work = Work::new("sync-offset-configurable");
    // Compact 8 kHz mono 1 s WAV so +65,000 ms shift stays small (~2.1 MiB).
    let src = work.file("tone-8k.wav");
    let samples: Vec<f32> = (0..8_000)
        .map(|i| (std::f64::consts::TAU * 440.0 * i as f64 / 8_000.0).sin() as f32 * 0.4)
        .collect();
    audio_mastering::write_wave(
        &src,
        &Soundtrack::new(8_000, 1, samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // 1. Default uncapped mode accepts +65,000 ms (beyond old 60 s cap) via settings & CLI.
    work.settings_json(&["--settings-set", "time_remap.audio_sync_offset_ms=65000"]);
    let out_65s = work.file("shifted-65s.wav");
    let receipt = work.cli(
        "time_remap",
        json!({"source": src, "output": out_65s, "speed": 1.0, "audio_mode": "resample"}),
    );
    assert_eq!(receipt["frames"], 8_000 + 65 * 8_000);
    let dec_65s = audio_mastering::read_wave(&out_65s).unwrap();
    assert_eq!(dec_65s.frames(), 8_000 + 65 * 8_000);
    assert!(
        dec_65s.samples[..65 * 8_000].iter().all(|&s| s.abs() < 1e-6),
        "positive 65 s shift must prepend silence"
    );

    // 2. Runtime-configurable audio_sync_max_offset_ms enforces user-chosen bounds.
    work.settings_json(&["--settings-set", "time_remap.audio_sync_offset_ms=0"]);
    work.settings_json(&["--settings-set", "time_remap.audio_sync_max_offset_ms=5000"]);
    let refused = work.file("refused-6s.wav");
    let err = work.cli_fail(
        "time_remap",
        &json!({
            "source": src,
            "output": refused,
            "speed": 1.0,
            "audio_sync_offset_ms": 6000
        })
        .to_string(),
    );
    assert!(
        err.contains("audio_sync_max_offset_ms"),
        "configured max offset must reject 6000 ms: {err}"
    );
    assert!(!refused.exists());

    // Raising audio_sync_max_offset_ms in the request allows -65,000 ms cleanly.
    let out_neg = work.file("shifted-neg-65s.wav");
    work.cli(
        "time_remap",
        json!({
            "source": out_65s,
            "output": out_neg,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_sync_max_offset_ms": 70000,
            "audio_sync_offset_ms": -65000
        }),
    );
    assert_eq!(audio_mastering::read_wave(&out_neg).unwrap().frames(), 8_000);

    // 3. MCP tool schema exposes audio_sync_max_offset_ms and audio_resync_horizon_ms
    //    and has no hardcoded -60000..=60000 bounds on audio_sync_offset_ms.
    let server = Server::start(&work);
    let catalog = server.rpc("mcp", "tools/list", json!({}));
    let tools = catalog["result"]["tools"].as_array().unwrap();
    let remap_tool = tools
        .iter()
        .find(|t| t["name"] == "time_remap")
        .expect("time_remap MCP tool");
    let props = &remap_tool["inputSchema"]["properties"];
    assert!(props["audio_sync_offset_ms"].get("minimum").is_none());
    assert!(props["audio_sync_offset_ms"].get("maximum").is_none());
    assert_eq!(props["audio_sync_max_offset_ms"]["type"], "integer");
    assert_eq!(props["audio_resync_horizon_ms"]["type"], "integer");
}

#[test]
fn audio_resync_horizon_ms_discovers_offsets_beyond_five_seconds() {
    let work = Work::new("resync-horizon");
    // 14-second 8 kHz mono reference with a broadband burst at 2.0..2.6 s.
    let sr = 8_000usize;
    let total_frames = 14 * sr;
    let mut ref_samples = vec![0.0f32; total_frames];
    for i in (2 * sr)..(2 * sr + sr * 6 / 10) {
        let t = i as f64 / sr as f64;
        let env = ((i - 2 * sr) as f64 / (sr * 6 / 10) as f64 * std::f64::consts::PI).sin();
        let v = ((t * 211.0 * std::f64::consts::TAU).sin()
            + 0.7 * (t * 487.0 * std::f64::consts::TAU).sin()
            + 0.5 * (t * 823.0 * std::f64::consts::TAU).cos())
            * 0.28
            * env;
        ref_samples[i] = v as f32;
    }
    let ref_path = work.file("horizon-ref.wav");
    audio_mastering::write_wave(
        &ref_path,
        &Soundtrack::new(sr as u32, 1, ref_samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // Delay by +6,500 ms (beyond the old hardcoded 5 s search horizon).
    let delayed_path = work.file("horizon-delayed-6500ms.wav");
    work.cli(
        "time_remap",
        json!({
            "source": ref_path,
            "output": delayed_path,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_sync_offset_ms": 6500
        }),
    );
    let delayed_frames = audio_mastering::read_wave(&delayed_path).unwrap().frames();
    assert_eq!(delayed_frames, total_frames + 6500 * sr / 1000);

    // With explicit 8,000 ms horizon, GCC-PHAT discovers and removes the 6.5 s delay.
    let aligned_8s = work.file("horizon-aligned-8s.wav");
    work.cli(
        "time_remap",
        json!({
            "source": delayed_path,
            "output": aligned_8s,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "audio_resync_horizon_ms": 8000,
            "sync_reference": ref_path
        }),
    );
    let aligned_8s_frames = audio_mastering::read_wave(&aligned_8s).unwrap().frames();
    assert!(
        aligned_8s_frames.abs_diff(total_frames) <= sr / 20,
        "8 s horizon must recover 6.5 s offset (expected ~{total_frames}, got {aligned_8s_frames})"
    );

    // Via saved setting `time_remap.audio_resync_horizon_ms=0` (full overlap),
    // the 6.5 s delay is also recovered automatically without specifying a per-call horizon.
    work.settings_json(&["--settings-set", "time_remap.audio_resync_horizon_ms=0"]);
    let aligned_auto = work.file("horizon-aligned-full.wav");
    work.cli(
        "time_remap",
        json!({
            "source": delayed_path,
            "output": aligned_auto,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "sync_reference": ref_path
        }),
    );
    let aligned_auto_frames = audio_mastering::read_wave(&aligned_auto).unwrap().frames();
    assert!(
        aligned_auto_frames.abs_diff(total_frames) <= sr / 20,
        "zero horizon (full overlap) must recover 6.5 s offset (expected ~{total_frames}, got {aligned_auto_frames})"
    );
}

#[test]
fn fallible_allocation_and_sync_shift_budget_accounting_protect_phase_wsola_and_yolo() {
    let work = Work::new("fallible-alloc-sync-budget");
    let src = work.file("tone-budget.wav");
    let sr = 48_000usize;
    let samples: Vec<f32> = (0..sr / 4)
        .flat_map(|i| {
            let s = (std::f64::consts::TAU * 440.0 * i as f64 / sr as f64).sin() as f32 * 0.35;
            [s, s]
        })
        .collect();
    audio_mastering::write_wave(
        &src,
        &Soundtrack::new(sr as u32, 2, samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // 1. Standard mode: retimed audio (96 KiB) + scratch fits inside 600 KiB,
    //    but a +3,000 ms positive sync shift (~1.15 MiB) exceeds the budget and
    //    must be rejected truthfully BEFORE allocation.
    work.settings_json(&["--settings-set", "memory_budget.mode=standard"]);
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=600000"]);
    let budget_out = work.file("sync-over-budget.wav");
    let err_budget = work.cli_fail(
        "time_remap",
        &json!({
            "source": src,
            "output": budget_out,
            "speed": 1.0,
            "audio_mode": "phase",
            "audio_sync_offset_ms": 3000
        })
        .to_string(),
    );
    assert!(
        err_budget.contains("memory budget"),
        "positive sync shift over ceiling must be rejected before allocation: {err_budget}"
    );
    assert!(!budget_out.exists());

    // 2. YOLO mode lifts the software memory budget ceiling (valid 3 s shift succeeds),
    //    while impossible sample/allocation sizes return truthful errors without aborting.
    work.settings_json(&["--settings-set", "memory_budget.mode=yolo"]);
    let yolo_ok = work.file("sync-yolo-ok.wav");
    work.cli(
        "time_remap",
        json!({
            "source": src,
            "output": yolo_ok,
            "speed": 1.0,
            "audio_mode": "wsola",
            "audio_sync_offset_ms": 3000
        }),
    );
    assert_eq!(
        audio_mastering::read_wave(&yolo_ok).unwrap().frames(),
        sr / 4 + 3 * sr
    );

    for mode in ["phase", "wsola"] {
        let huge_shift_out = work.file(&format!("yolo-huge-shift-{mode}.wav"));
        let err_shift = work.cli_fail(
            "time_remap",
            &json!({
                "source": src,
                "output": huge_shift_out,
                "speed": 1.0,
                "audio_mode": mode,
                "audio_sync_offset_ms": 1_000_000_000_000_000i64
            })
            .to_string(),
        );
        assert!(
            err_shift.contains("overflow") || err_shift.contains("Cannot allocate"),
            "YOLO impossible sync shift in {mode} must return truthful error, not abort: {err_shift}"
        );
        assert!(!huge_shift_out.exists());

        let huge_speed_out = work.file(&format!("yolo-huge-speed-{mode}.wav"));
        let err_speed = work.cli_fail(
            "time_remap",
            &json!({
                "source": src,
                "output": huge_speed_out,
                "speed": 1e14,
                "audio_mode": mode
            })
            .to_string(),
        );
        assert!(
            err_speed.contains("overflow")
                || err_speed.contains("Cannot allocate")
                || err_speed.contains("cannot allocate"),
            "YOLO impossible audio stretch in {mode} must return truthful error, not abort: {err_speed}"
        );
        assert!(!huge_speed_out.exists());
    }
}

#[test]
fn resample_mono_runs_multicore_and_reports_actual_workers() {
    let work = Work::new("resample-mono-multicore");
    let sr = 48_000usize;
    let total_frames = sr / 2;
    let mono_samples: Vec<f32> = (0..total_frames)
        .map(|i| {
            let t = i as f64 / sr as f64;
            ((t * 440.0 * std::f64::consts::TAU).sin() * 0.35
                + (t * 880.0 * std::f64::consts::TAU).cos() * 0.2) as f32
        })
        .collect();
    let mono_src = work.file("mono-source.wav");
    audio_mastering::write_wave(
        &mono_src,
        &Soundtrack::new(sr as u32, 1, mono_samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // 1. Mono AudioStretchMode::Resample parallelizes across independent output
    //    samples and reports actual worker usage & engine truthfully.
    let resample_out = work.file("mono-resample.wav");
    let resample_receipt = work.cli(
        "time_remap",
        json!({
            "source": mono_src,
            "output": resample_out,
            "audio_mode": "resample",
            "segments": [
                {"kind": "play", "start": 0.0, "end": 0.25, "from_speed": 0.8, "to_speed": 1.6, "shape": "linear"},
                {"kind": "play", "start": 0.25, "end": 0.5, "speed": 1.25, "direction": "reverse"}
            ]
        }),
    );
    let resample_exec = &resample_receipt["detail"]["execution"];
    let resample_workers = resample_exec["workers"].as_u64().unwrap();
    let resample_sched = resample_exec["topology"]["cpu"]["scheduled_workers"]
        .as_u64()
        .unwrap();
    let resample_dev = &resample_exec["executed_devices"][0];
    let resample_dispatches = resample_dev["dispatches"].as_u64().unwrap();
    assert_eq!(resample_workers, resample_sched);
    assert!(resample_dispatches >= resample_workers);
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if host_cores >= 2 {
        assert!(
            resample_workers >= 2,
            "mono resample on {host_cores}-core host must parallelize across output samples (got workers={resample_workers}): {resample_exec}"
        );
        assert_eq!(resample_dev["engine"], "owned-multicore-cpu-dsp");
    } else {
        assert_eq!(resample_workers, 1);
        assert_eq!(resample_dev["engine"], "owned-cpu-dsp");
    }
    let rendered_mono = audio_mastering::read_wave(&resample_out).unwrap();
    assert_eq!(rendered_mono.channels, 1);
    assert!(rendered_mono.frames() > sr / 4);
    assert!(rendered_mono.samples.iter().any(|s| s.abs() > 0.05));

    // 2. Mono Phase stretching only has 1 channel (single worker) and must
    //    truthfully report 1 worker and single-core DSP engine rather than
    //    claiming multicore execution.
    let phase_out = work.file("mono-phase.wav");
    let phase_receipt = work.cli(
        "time_remap",
        json!({
            "source": mono_src,
            "output": phase_out,
            "speed": 1.25,
            "audio_mode": "phase"
        }),
    );
    let phase_exec = &phase_receipt["detail"]["execution"];
    assert_eq!(phase_exec["workers"], 1);
    assert_eq!(phase_exec["topology"]["cpu"]["scheduled_workers"], 1);
    assert_eq!(phase_exec["executed_devices"][0]["dispatches"], 1);
    assert_eq!(phase_exec["executed_devices"][0]["engine"], "owned-cpu-dsp");
}

#[test]
fn audio_resync_horizon_exceeds_half_common_length_explicit_and_zero() {
    let work = Work::new("resync-beyond-half");
    let sr = 8_000usize;
    let total_frames = 10 * sr; // 10 s common length -> old silent cap was 5.0 s (common / 2).

    let make_burst = |len: usize| -> Vec<f32> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let bits = (state >> 40) as i32 - (1 << 23);
                let noise = f64::from(bits) / f64::from(1 << 23);
                let env = (i as f64 / len as f64 * std::f64::consts::PI).sin();
                (noise * env * 0.45) as f32
            })
            .collect()
    };
    let burst = make_burst(sr * 6 / 10);

    // Reference: 10 s with burst at 1.0..1.6 s.
    let mut ref_samples = vec![0.0f32; total_frames];
    ref_samples[sr..sr + burst.len()].copy_from_slice(&burst);
    let ref_path = work.file("ref-10s.wav");
    audio_mastering::write_wave(
        &ref_path,
        &Soundtrack::new(sr as u32, 1, ref_samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // Subcase A: Equal-length 10 s target with burst at 8.0..8.6 s
    // (lag = -7,000 ms, which is 70% of common = 10 s, strictly beyond old 5.0 s cap).
    let mut late_samples = vec![0.0f32; total_frames];
    late_samples[8 * sr..8 * sr + burst.len()].copy_from_slice(&burst);
    let late_path = work.file("target-10s-late-7s.wav");
    audio_mastering::write_wave(
        &late_path,
        &Soundtrack::new(sr as u32, 1, late_samples),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();

    // A1: Explicit 8,000 ms horizon discovers the -7,000 ms lag (> common / 2 = 5,000 ms).
    let aligned_explicit = work.file("aligned-explicit-8s.wav");
    work.cli(
        "time_remap",
        json!({
            "source": late_path,
            "output": aligned_explicit,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "audio_resync_horizon_ms": 8000,
            "sync_reference": ref_path
        }),
    );
    let explicit_frames = audio_mastering::read_wave(&aligned_explicit).unwrap().frames();
    assert!(
        explicit_frames.abs_diff(3 * sr) <= sr / 20,
        "8 s horizon must recover 7 s lag on 10 s clip (expected ~{}, got {explicit_frames})",
        3 * sr
    );

    // A2: Zero horizon (full nonzero-overlap range) also discovers the -7,000 ms lag.
    let aligned_zero = work.file("aligned-zero-horizon.wav");
    work.cli(
        "time_remap",
        json!({
            "source": late_path,
            "output": aligned_zero,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "audio_resync_horizon_ms": 0,
            "sync_reference": ref_path
        }),
    );
    let zero_frames = audio_mastering::read_wave(&aligned_zero).unwrap().frames();
    assert!(
        zero_frames.abs_diff(3 * sr) <= sr / 20,
        "zero horizon must search full overlap and recover 7 s lag (expected ~{}, got {zero_frames})",
        3 * sr
    );

    // A3: Configured smaller horizon (4,000 ms < 7,000 ms) is honored and must NOT
    //     search out to 7,000 ms.
    let bounded_4s = work.file("bounded-4s-horizon.wav");
    work.cli(
        "time_remap",
        json!({
            "source": late_path,
            "output": bounded_4s,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "audio_resync_horizon_ms": 4000,
            "sync_reference": ref_path
        }),
    );
    let bounded_frames = audio_mastering::read_wave(&bounded_4s).unwrap().frames();
    assert!(
        bounded_frames >= 6 * sr,
        "4 s horizon must not trim a 7 s offset beyond configured horizon (got {bounded_frames} frames)"
    );

    // Subcase B: Delay the 10 s reference by +11,000 ms (21 s target, burst at 12.0 s —
    // beyond the entire 10 s common length!). Both explicit 12,000 ms and zero horizon
    // (including via MCP) must recover and remove the 11 s delay cleanly.
    let delayed_11s = work.file("delayed-11s.wav");
    work.cli(
        "time_remap",
        json!({
            "source": ref_path,
            "output": delayed_11s,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_sync_offset_ms": 11000
        }),
    );
    assert_eq!(
        audio_mastering::read_wave(&delayed_11s).unwrap().frames(),
        total_frames + 11 * sr
    );

    let aligned_11s_explicit = work.file("aligned-11s-explicit.wav");
    work.cli(
        "time_remap",
        json!({
            "source": delayed_11s,
            "output": aligned_11s_explicit,
            "speed": 1.0,
            "audio_mode": "resample",
            "audio_resync": "auto",
            "audio_resync_horizon_ms": 12000,
            "sync_reference": ref_path
        }),
    );
    let aligned_11s_frames = audio_mastering::read_wave(&aligned_11s_explicit).unwrap().frames();
    assert!(
        aligned_11s_frames.abs_diff(total_frames) <= sr / 20,
        "12 s horizon must recover 11 s delay beyond common length (expected ~{total_frames}, got {aligned_11s_frames})"
    );

    work.settings_json(&["--settings-set", "time_remap.audio_resync_horizon_ms=0"]);
    let server = Server::start(&work);
    let aligned_11s_mcp = work.file("aligned-11s-mcp.wav");
    let mcp_reply = server.rpc(
        "mcp",
        "tools/call",
        json!({
            "name": "time_remap",
            "arguments": {
                "source": delayed_11s,
                "output": aligned_11s_mcp,
                "speed": 1.0,
                "audio_mode": "resample",
                "audio_resync": "auto",
                "sync_reference": ref_path
            }
        }),
    );
    assert!(
        mcp_reply["result"]["isError"] != json!(true),
        "MCP time_remap zero-horizon resync failed: {mcp_reply}"
    );
    let aligned_11s_mcp_frames = audio_mastering::read_wave(&aligned_11s_mcp).unwrap().frames();
    assert!(
        aligned_11s_mcp_frames.abs_diff(total_frames) <= sr / 20,
        "MCP saved zero horizon must recover 11 s delay (expected ~{total_frames}, got {aligned_11s_mcp_frames})"
    );
}

#[test]
fn disk_spooled_cpu_resample_matches_in_memory_on_real_wav_material() {
    let work = Work::new("disk-spooled-resample-wav");
    let sr = 48_000usize;
    let frames = 96_000usize; // 2.0 s @ 48 kHz

    // Write two real RIFF/WAVE 16-bit PCM files on disk (track 0: 440+880 Hz stereo,
    // track 1: 660+330 Hz stereo) and decode them back through the real WAV reader.
    let wav_a = work.file("real-track-a.wav");
    let wav_b = work.file("real-track-b.wav");
    let samples_a: Vec<f32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / sr as f64;
            let l = ((std::f64::consts::TAU * 440.0 * t).sin() * 0.45
                + (std::f64::consts::TAU * 880.0 * t).cos() * 0.2) as f32;
            let r = ((std::f64::consts::TAU * 523.25 * t).sin() * 0.4) as f32;
            [l, r]
        })
        .collect();
    let samples_b: Vec<f32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / sr as f64;
            let l = ((std::f64::consts::TAU * 660.0 * t).sin() * 0.4
                - (std::f64::consts::TAU * 330.0 * t).cos() * 0.2) as f32;
            let r = ((std::f64::consts::TAU * 784.0 * t).sin() * 0.35) as f32;
            [l, r]
        })
        .collect();
    audio_mastering::write_wave(
        &wav_a,
        &Soundtrack::new(sr as u32, 2, samples_a),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    audio_mastering::write_wave(
        &wav_b,
        &Soundtrack::new(sr as u32, 2, samples_b),
        audio_mastering::WaveFormat::Float32,
    )
    .unwrap();
    assert_eq!(&fs::read(&wav_a).unwrap()[..4], b"RIFF");
    assert_eq!(&fs::read(&wav_b).unwrap()[..4], b"RIFF");

    let track_a = audio_mastering::read_wave(&wav_a).unwrap();
    let track_b = audio_mastering::read_wave(&wav_b).unwrap();
    assert_eq!(track_a.frames(), frames);
    assert_eq!(track_b.frames(), frames);

    // Mux the real decoded WAV material with a 48-frame 24 fps clip (~1.54 MiB combined PCM).
    let src_mp4 = work.file("wav-backed-2track.mp4");
    let mut clip = synth_clip(64, 48, 48, (24, 1), 48_000, 2, frames, 0);
    clip.audio = vec![track_a, track_b];
    footage::write(&src_mp4, &clip, 600).unwrap();

    // Exercise forward ramp + hold + reverse + sync offset on CPU-only Resample.
    let segments = json!([
        {"kind": "play", "start": 0.0, "end": 0.8, "from_speed": 0.75, "to_speed": 1.25, "direction": "forward", "shape": "linear"},
        {"kind": "hold", "at": 0.8, "duration": 0.1},
        {"kind": "play", "start": 0.8, "end": 1.8, "speed": 1.25, "direction": "reverse"}
    ]);

    // 1. In-memory baseline under an ample budget.
    work.settings_json(&["--settings-set", "memory_budget.mode=standard"]);
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=67108864"]);
    let in_mem_out = work.file("in-memory-resample.mov");
    let r_mem = work.cli(
        "time_remap",
        json!({
            "source": src_mp4,
            "output": in_mem_out,
            "segments": segments,
            "interpolation": "blend",
            "audio_mode": "resample",
            "audio_codec": "pcm",
            "audio_bit_depth": 24,
            "audio_sync_offset_ms": 20,
            "accelerator": "cpu"
        }),
    );
    assert_receipt_shape(&r_mem);
    assert_eq!(r_mem["execution"]["audio_residency"], "in-memory");
    assert_eq!(r_mem["execution"]["accelerator_requested"], "cpu");
    assert_eq!(r_mem["execution"]["device_id"], "cpu:0");
    assert_eq!(r_mem["execution"]["fallback_used"], false);

    // 2. Disk-spooled run under a tight 1.2 MiB ceiling (< combined 2-track PCM).
    work.settings_json(&["--settings-set", "memory_budget.ceiling_bytes=1200000"]);
    let spooled_out = work.file("disk-spooled-resample.mov");
    let r_spool = work.cli(
        "time_remap",
        json!({
            "source": src_mp4,
            "output": spooled_out,
            "segments": segments,
            "interpolation": "blend",
            "audio_mode": "resample",
            "audio_codec": "pcm",
            "audio_bit_depth": 24,
            "audio_sync_offset_ms": 20,
            "accelerator": "cpu"
        }),
    );
    assert_receipt_shape(&r_spool);
    assert_eq!(r_spool["execution"]["memory_ceiling_bytes"], 1_200_000);
    assert_eq!(
        r_spool["execution"]["audio_residency"], "disk-spooled",
        "tight ceiling must force disk-spooled AudioStretchMode::Resample: {r_spool}"
    );
    assert_eq!(r_spool["execution"]["accelerator_requested"], "cpu");
    assert_eq!(r_spool["execution"]["device_id"], "cpu:0");
    assert_eq!(r_spool["execution"]["fallback_used"], false);
    assert!(
        r_spool["execution"]["peak_working_set_bytes"].as_u64().unwrap() <= 1_200_000,
        "disk-spooled peak working set exceeded ceiling: {r_spool}"
    );
    assert_eq!(r_spool["audio_frames"], r_mem["audio_frames"]);
    assert_eq!(r_spool["audio_tracks"], 2);

    // Both PCM outputs must decode identically sample-for-sample across both tracks.
    let dec_mem = footage::read(&in_mem_out).unwrap();
    let dec_spool = footage::read(&spooled_out).unwrap();
    assert_eq!(dec_spool.audio.len(), 2);
    assert_eq!(dec_mem.audio.len(), 2);
    for t in 0..2 {
        assert_eq!(
            dec_spool.audio[t].samples.len(),
            dec_mem.audio[t].samples.len(),
            "track {t} sample length mismatch between disk-spooled and in-memory resample"
        );
        let max_diff = dec_spool.audio[t]
            .samples
            .iter()
            .zip(dec_mem.audio[t].samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-6,
            "track {t} disk-spooled PCM diverged from in-memory CPU resample (max_diff={max_diff})"
        );
    }
}

#[test]
fn webm_default_codec_selects_vp8_and_rejects_incompatible_explicit_codecs() {
    let work = Work::new("webm-default-codec");
    let source = synth_movie(&work, "source.mp4");

    // 1. Default `.webm` output with no `video_codec` chooses VP8 + Vorbis via CLI.
    let default_webm = work.file("default.webm");
    let r_default = work.cli(
        "time_remap",
        json!({"source": source, "output": default_webm, "speed": 1.0, "interpolation": "blend"}),
    );
    assert_eq!(r_default["video_frames"], 24);
    assert_eq!(r_default["execution"]["precision"]["video_codec"], "vp8");
    assert_eq!(r_default["execution"]["precision"]["audio_codec"], "vorbis");
    let default_bytes = fs::read(&default_webm).unwrap();
    assert_eq!(&default_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(default_bytes.windows(4).any(|w| w == b"webm"));
    assert!(default_bytes.windows(5).any(|w| w == b"V_VP8"));
    assert!(default_bytes.windows(8).any(|w| w == b"A_VORBIS"));
    let default_track = media_pipeline::mkv::extract_mkv_video_any(&default_webm)
        .unwrap()
        .expect("default WebM video track must parse");
    assert_eq!(default_track.codec_id, "V_VP8");
    assert_eq!(default_track.packets.len(), 24);

    // 2. Explicit compatible `video_codec: "vp8"` on `.webm` is preserved.
    let explicit_vp8 = work.file("explicit-vp8.webm");
    let r_vp8 = work.cli(
        "time_remap",
        json!({
            "source": source,
            "output": explicit_vp8,
            "speed": 1.0,
            "interpolation": "blend",
            "video_codec": "vp8"
        }),
    );
    assert_eq!(r_vp8["video_frames"], 24);
    assert_eq!(r_vp8["execution"]["precision"]["video_codec"], "vp8");
    let vp8_bytes = fs::read(&explicit_vp8).unwrap();
    assert!(vp8_bytes.windows(4).any(|w| w == b"webm"));
    assert!(vp8_bytes.windows(5).any(|w| w == b"V_VP8"));
    let vp8_track = media_pipeline::mkv::extract_mkv_video_any(&explicit_vp8)
        .unwrap()
        .expect("explicit VP8 WebM video track must parse");
    assert_eq!(vp8_track.codec_id, "V_VP8");
    assert_eq!(vp8_track.packets.len(), 24);

    // 3. Explicit incompatible codecs on `.webm` fail with a scoped error and leave no file.
    for bad_codec in ["h264", "h264_intra", "hevc_intra"] {
        let bad_out = work.file(&format!("reject-{bad_codec}.webm"));
        let err = work.cli_fail(
            "time_remap",
            &json!({
                "source": source,
                "output": bad_out,
                "speed": 1.0,
                "interpolation": "blend",
                "video_codec": bad_codec
            })
            .to_string(),
        );
        assert!(
            err.to_ascii_lowercase().contains("webm"),
            "incompatible WebM codec {bad_codec} must report a scoped WebM error, got: {err}"
        );
        assert!(
            !bad_out.exists(),
            "rejected WebM output for {bad_codec} must not leave a partial file"
        );
    }

    // 4. Default behavior for other containers (e.g. `.mp4`) remains H.264.
    let default_mp4 = work.file("default.mp4");
    let r_mp4 = work.cli(
        "time_remap",
        json!({"source": source, "output": default_mp4, "speed": 1.0, "interpolation": "blend"}),
    );
    assert_eq!(r_mp4["video_frames"], 24);
    assert_eq!(r_mp4["execution"]["precision"]["video_codec"], "h264");
    assert_eq!(footage::read(&default_mp4).unwrap().frames.len(), 24);

    // 5. Served RPC (MCP) ordinary WebM success + scoped incompatible failure + healthy recovery.
    let server = Server::start(&work);
    let rpc_bad = work.file("rpc-reject-h264.webm");
    let rpc_err = server.tool_fail(
        "time_remap",
        json!({
            "source": source,
            "output": rpc_bad,
            "speed": 1.0,
            "interpolation": "blend",
            "video_codec": "h264"
        }),
    );
    assert!(
        rpc_err.to_ascii_lowercase().contains("webm"),
        "served RPC must reject explicit h264 for WebM with a scoped error, got: {rpc_err}"
    );
    assert!(!rpc_bad.exists());

    // After the scoped failure, the same served RPC instance still serves an ordinary `.webm` export.
    let rpc_ok = work.file("rpc-default.webm");
    let r_rpc = server.tool(
        "time_remap",
        json!({"source": source, "output": rpc_ok, "speed": 1.0, "interpolation": "blend"}),
    );
    assert_eq!(r_rpc["video_frames"], 24);
    assert_eq!(r_rpc["execution"]["precision"]["video_codec"], "vp8");
    assert_eq!(r_rpc["execution"]["precision"]["audio_codec"], "vorbis");
    let rpc_bytes = fs::read(&rpc_ok).unwrap();
    assert!(rpc_bytes.windows(4).any(|w| w == b"webm"));
    assert!(rpc_bytes.windows(5).any(|w| w == b"V_VP8"));
    let rpc_track = media_pipeline::mkv::extract_mkv_video_any(&rpc_ok)
        .unwrap()
        .expect("served RPC WebM video track must parse");
    assert_eq!(rpc_track.codec_id, "V_VP8");
    assert_eq!(rpc_track.packets.len(), 24);
}
