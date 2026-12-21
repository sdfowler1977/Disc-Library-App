//! End-to-end tests for the VHS telecine operation.
//!
//! These tests drive the shipped binary the way a user or an RPC client
//! does. Every fixture is real media produced by the shipped generators: an
//! MPEG-2 elementary stream with a three-to-two telecined cadence, and a
//! movie that carries two sound tracks. Nothing is mocked — the engine, the
//! command line, the served entry point, the settings registry and the
//! writers are the ones the product ships, and each finished movie is read
//! back off the disk.
//!
//! What is proved here, end to end:
//!
//! * a three-to-two telecined source is detected and rebuilt under inverse
//!   telecine over both the command line and the served entry point, and the
//!   rebuilt movie is a real file with the expected number of pictures;
//! * the saved operation settings drive a run, and an explicit request beats
//!   them;
//! * every sound track of a movie is carried, with the English track first so
//!   the finished file opens on it;
//! * a missing source or a refused mode fails with a message a user can act on.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

// The shipped modules the fixture below builds a source movie from, included
// by path exactly as the product builds them. The package has no library
// target that exposes the media pipeline, so an integration test reaches the
// code the way the other tests in this directory do: each file is included at
// the root of the test crate, and the modules reach each other through
// `super::`, exactly as they reach each other in the product.
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

// The shipped code reaches its sibling modules through `super::`, which the
// root inclusion above satisfies. The product's own tests, however, reach
// them through `crate::media_pipeline::*`. This shim re-exports the included
// modules under that name so those tests compile here too.
mod media_pipeline {
    pub(crate) use crate::compute;
    pub(crate) use crate::h264;
    pub(crate) use crate::mp4;
    pub(crate) use crate::mpeg2;
    pub(crate) use crate::types;
}

use media_pipeline::compute::ComputeTopology;
use media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy};

/// A private data directory for one test, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "disc-vhs-telecine-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = ["", "", "", "", "", "", "", "", "", "", ""];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(s: &Scratch) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", &s.0);
    cmd
}

/// Run the operation over the command line and hand back its report.
fn cli(s: &Scratch, request: Value) -> Value {
    let output = process(s)
        .args(["--vhs-telecine", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "vhs-telecine {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A three-to-two telecined MPEG-2 stream with a known cadence: twenty
/// pictures that carry four film pictures every five, the signature the
/// analysis reads as a three-to-two telecine.
fn telecined_clip(s: &Scratch) -> PathBuf {
    let path = s.path("telecined.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 176,
        height: 144,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 20,
        telecined: true,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    fs::write(&path, bytes).unwrap();
    path
}

/// A movie that carries two sound tracks, French first and English second, so
/// the test can prove the finished file opens on the English track.
fn dual_audio_movie(s: &Scratch) -> PathBuf {
    let path = s.path("dual.mp4");
    let (width, height, fps) = (64u32, 32u32, 25u32);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        400,
    ));
    let mut writer = Mp4Writer::create(
        &path,
        width,
        height,
        fps,
        &MediaTags {
            title: "Dual sound".into(),
            ..MediaTags::default()
        },
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 1_000,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }],
    )
    .expect("the writer");
    writer.set_video_config(encoder.avcc_record());
    // French first, English second: the order a source might carry them in.
    let french = writer.add_audio(AudioTrackSpec::aac(
        "Francais",
        *b"fra",
        48_000,
        2,
        [0x11, 0x90],
    ));
    let english = writer.add_audio(AudioTrackSpec::aac(
        "English",
        *b"eng",
        48_000,
        2,
        [0x11, 0x90],
    ));
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..4u64 {
        let luma = vec![(64 + index * 8) as u8; (width * height) as usize];
        let chroma = vec![128u8; ((width / 2) * (height / 2)) as usize];
        let (sample, _) = encoder.encode_yuv420p(
            &topo,
            &luma,
            &chroma,
            &chroma,
            index * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("the video sample");
        for track in [french, english] {
            writer.set_audio_frame_samples(track, 1024);
            writer
                .write_audio_sample(track, &[0x21, 0x10, 0x04, 0x60])
                .expect("the audio sample");
        }
    }
    writer.finish().expect("the writer finishes");
    path
}

/// The number of video samples a finished movie indexes, read back off the
/// disk by walking the sample size boxes.
fn sample_count(path: &Path) -> u32 {
    fn scan(bytes: &[u8]) -> u32 {
        let mut offset = 0;
        let mut samples = 0;
        while offset + 8 <= bytes.len() {
            let size =
                u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            if size < 8 || offset + size > bytes.len() {
                break;
            }
            let kind = &bytes[offset + 4..offset + 8];
            let payload = &bytes[offset + 8..offset + size];
            if kind == b"stsz" && payload.len() >= 12 {
                samples += u32::from_be_bytes(payload[8..12].try_into().unwrap());
            }
            if matches!(kind, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
                samples += scan(payload);
            }
            offset += size;
        }
        samples
    }
    scan(&fs::read(path).unwrap())
}

/// Assert a finished movie is a real file a player can open.
fn assert_media(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 100, "{} is empty", path.display());
    assert!(
        bytes.windows(4).any(|w| w == b"ftyp"),
        "{} is not an MP4",
        path.display()
    );
    assert!(
        bytes.windows(4).any(|w| w == b"mdat"),
        "{} has no media samples",
        path.display()
    );
    assert!(
        sample_count(path) > 0,
        "{} has no indexed video frames",
        path.display()
    );
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    _server: Server,
    addr: String,
    key: String,
}

impl Rpc {
    fn start(s: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(s)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(s.path("harness-v2.key")).unwrap();
        Self {
            _server: server,
            addr,
            key,
        }
    }
    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let envelope: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name":name,"arguments":{"input":input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }
    fn listed(&self, name: &str) {
        let result = self.call("tools/list", json!({}));
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name}: {result}"
        );
    }
}

/// A three-to-two telecined source is rebuilt under inverse telecine over the
/// command line, and the same source over the served entry point reaches the
/// same rebuild. Both finished movies are real files.
#[test]
fn three_to_two_telecine_is_rebuilt_over_cli_and_rpc() {
    let s = Scratch::new("cli-rpc");
    let source = telecined_clip(&s);

    let output = s.path("rebuilt.mp4");
    let report = cli(&s, json!({"source": source, "output": output}));
    assert_eq!(report["cadence"], "telecine_32", "{report}");
    assert_eq!(report["action"], "inverse telecine", "{report}");
    assert_eq!(report["input_frames"], 20, "{report}");
    assert_eq!(report["output_frames"], 16, "{report}");
    assert_eq!(report["field_order"], "tff", "{report}");
    assert_eq!(report["input_fps"], json!([30000, 1001]), "{report}");
    assert_eq!(report["output_fps"], json!([24000, 1001]), "{report}");
    assert_media(&output);
    assert_eq!(sample_count(&output), 16, "{report}");

    // The same source over the served entry point reaches the same rebuild.
    let rpc = Rpc::start(&s);
    rpc.listed("vhs_telecine");
    let rpc_output = s.path("rebuilt-rpc.mp4");
    let rpc_report = rpc.tool(
        "vhs_telecine",
        json!({"source": source, "output": rpc_output}),
    );
    assert_eq!(rpc_report["cadence"], "telecine_32", "{rpc_report}");
    assert_eq!(rpc_report["action"], "inverse telecine", "{rpc_report}");
    assert_eq!(rpc_report["output_frames"], 16, "{rpc_report}");
    assert_media(&rpc_output);
    assert_eq!(sample_count(&rpc_output), 16, "{rpc_report}");
}

/// The saved operation settings drive a run, an explicit request beats them,
/// and the saved value reads back.
#[test]
fn settings_drive_the_operation_and_an_explicit_request_wins() {
    let s = Scratch::new("settings");
    let source = telecined_clip(&s);

    // Save a passthrough mode: the operation then carries the source through.
    let set = process(&s)
        .args([
            "--settings-set",
            r#"vhs_telecine={"mode":"passthrough","field_order":"auto","bob":false}"#,
        ])
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );

    let saved = process(&s)
        .args(["--settings-get", "vhs_telecine"])
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let saved: Value = serde_json::from_slice(&saved.stdout).unwrap();
    // The operation is saved as one text setting holding its JSON, so the
    // saved value reads back as a string that must be parsed.
    let saved_value: Value = serde_json::from_str(
        saved["value"]
            .as_str()
            .expect("the saved operation is a text setting"),
    )
    .unwrap();
    assert_eq!(
        saved_value["mode"], "passthrough",
        "the saved mode must read back: {saved}"
    );

    // With no explicit mode, the saved passthrough drives the run.
    let output = s.path("saved.mp4");
    let report = cli(&s, json!({"source": source, "output": output}));
    assert_eq!(report["mode"], "passthrough", "{report}");
    assert_eq!(report["action"], "passthrough", "{report}");
    assert_eq!(report["output_frames"], 20, "{report}");
    assert_media(&output);

    // An explicit mode beats the saved one.
    let output = s.path("explicit.mp4");
    let report = cli(
        &s,
        json!({"source": source, "output": output, "mode": "force_deinterlace"}),
    );
    assert_eq!(report["mode"], "force_deinterlace", "{report}");
    assert_eq!(report["action"], "deinterlace", "{report}");
    assert_media(&output);
}

/// Every sound track of a movie is carried into the finished file, and the
/// English track leads so the file opens on it.
#[test]
fn dual_audio_is_carried_with_english_first() {
    let s = Scratch::new("dual-audio");
    let source = dual_audio_movie(&s);
    let output = s.path("dual-out.mp4");
    let report = cli(&s, json!({"source": source, "output": output}));

    let tracks = report["audio_tracks"].as_array().expect("the sound tracks");
    assert_eq!(tracks.len(), 2, "both sound tracks are carried: {report}");
    let languages: Vec<&str> = tracks
        .iter()
        .map(|t| t["language"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        languages,
        vec!["eng", "fra"],
        "the English track must lead: {report}"
    );
    assert_media(&output);
}

/// A missing source or a refused mode fails with a message a user can act on.
#[test]
fn a_missing_source_or_a_bad_mode_is_refused() {
    let s = Scratch::new("errors");
    let missing = s.path("absent.m2v");

    let output = process(&s)
        .args([
            "--vhs-telecine",
            &json!({"source": missing, "output": s.path("out.mp4")}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "a missing source must be refused"
    );
    let reason = String::from_utf8_lossy(&output.stderr);
    assert!(!reason.trim().is_empty(), "the refusal must carry a message");

    let source = telecined_clip(&s);
    let output = process(&s)
        .args([
            "--vhs-telecine",
            &json!({"source": source, "output": s.path("out.mp4"), "mode": "nonsense"}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "a refused mode must be refused"
    );
    let reason = String::from_utf8_lossy(&output.stderr);
    assert!(
        reason.contains("telecine mode"),
        "the refusal must name the mode: {reason}"
    );
}