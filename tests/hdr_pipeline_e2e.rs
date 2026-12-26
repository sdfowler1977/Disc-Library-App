//! End-to-end verification of `hdr_tone_map`, `hdr_gainmap`, and
//! `hdr_dynamic_meta` across CLI, `--serve` MCP RPC, `settings_registry`, and
//! saved `operation_defaults` against real in-process MPEG-2 and MP4/H.264
//! media frames.

#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/overrides.rs"]
pub mod overrides;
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
#[path = "../src/media_pipeline/mp2.rs"]
mod mp2;
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
#[path = "../src/media_pipeline/ac3.rs"]
mod ac3;
#[path = "../src/media_pipeline/legacy.rs"]
mod legacy;
#[path = "../src/media_pipeline/transport.rs"]
mod transport;
#[path = "../src/media_pipeline/source.rs"]
mod source;
#[path = "../src/media_pipeline/profile.rs"]
mod profile;
#[path = "../src/media_pipeline/containers.rs"]
mod containers;
#[path = "../src/media_pipeline/ps.rs"]
mod ps;
#[path = "../src/media_pipeline/analysis.rs"]
mod analysis;

// The shipped code reaches its sibling modules through `super::`, which the
// root inclusion above satisfies. The product's own tests reach them through
// `crate::media_pipeline::*`. This shim re-exports the included modules under
// that name and carries the scratch directory the product's tests call,
// copied from `src/media_pipeline.rs`, which this test does not include.
mod media_pipeline {
    pub(crate) use crate::{ac3, analysis, compute, h264, mp4, mpeg2, types};

    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}

use compute::ComputeTopology;
use h264::RealH264Encoder;
use mp4::Mp4Writer;
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use types::{MediaTags, MemoryPolicy};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(name: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "disc-library-hdr-e2e-{name}-{}-{n}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_refuses(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        !output.status.success(),
        "{args:?} unexpectedly succeeded with stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn dir_entries(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

fn scene_clip(dir: &Path) -> PathBuf {
    let path = dir.join("scene.m2v");
    let clip = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 6,
        telecined: false,
        letterboxed: false,
        luma_level: 128,
    });
    fs::write(&path, &clip).unwrap();
    path
}

fn single_frame_scene_clip(dir: &Path) -> PathBuf {
    let path = dir.join("scene-still.m2v");
    let clip = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 1,
        telecined: false,
        letterboxed: false,
        luma_level: 128,
    });
    fs::write(&path, &clip).unwrap();
    path
}

fn single_frame_colorful_clip(dir: &Path) -> PathBuf {
    let path = dir.join("color-still.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1200);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y: Vec<u8> = (0..64 * 48)
        .map(|index| if (index % 64) < 32 { 220 } else { 150 })
        .collect();
    let u: Vec<u8> = (0..32 * 24)
        .map(|index| if (index % 32) < 16 { 64 } else { 200 })
        .collect();
    let v: Vec<u8> = (0..32 * 24)
        .map(|index| if (index % 32) < 16 { 210 } else { 70 })
        .collect();
    let (video, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, 0, true);
    writer
        .write_video_sample(&video.avcc_sample, video.keyframe)
        .unwrap();
    writer.finish().unwrap();
    path
}

fn bright_clip(dir: &Path) -> PathBuf {
    let path = dir.join("scene.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y: Vec<u8> = (0..64 * 48)
        .map(|index| {
            let (col, row) = (index % 64, index / 64);
            if (16..48).contains(&col) && (12..36).contains(&row) {
                250
            } else {
                96
            }
        })
        .collect();
    let (u, v) = (vec![128u8; 32 * 24], vec![128u8; 32 * 24]);
    for frame in 0..6u64 {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, frame * 40_000, frame == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

fn colorful_clip(dir: &Path) -> PathBuf {
    let path = dir.join("color.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1200);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y: Vec<u8> = (0..64 * 48)
        .map(|index| {
            let col = index % 64;
            if col < 32 { 220 } else { 150 }
        })
        .collect();
    let u: Vec<u8> = (0..32 * 24)
        .map(|index| if index % 32 < 16 { 64 } else { 200 })
        .collect();
    let v: Vec<u8> = (0..32 * 24)
        .map(|index| if index % 32 < 16 { 210 } else { 70 })
        .collect();
    for frame in 0..4u64 {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, frame * 40_000, frame == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

struct McpServer {
    child: Child,
    addr: String,
    key: String,
}

impl McpServer {
    fn start(dir: &Path) -> Self {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(dir.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut endpoint = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        if endpoint.trim() != format!("http://{addr}/mcp") {
            let mut err = String::new();
            let _ = child.stderr.take().unwrap().read_to_string(&mut err);
            panic!("--serve failed to start on {addr}: stdout={endpoint:?} stderr={err:?}");
        }
        let key = fs::read_to_string(dir.join("server.key")).unwrap();
        Self { child, addr, key }
    }

    fn rpc_raw(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            self.addr,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let reply = self.rpc_raw(method, params);
        assert!(reply.get("error").is_none(), "{method} failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_dynamic_metadata_operation_measures_the_light_a_source_carries() {
    let dir = ScratchDir::new("dynamic-meta");
    let media_dir = ScratchDir::new("dynamic-meta-media");
    let m2v = scene_clip(media_dir.path());
    let mp4 = bright_clip(media_dir.path());
    let m2v_s = m2v.to_str().unwrap().to_owned();
    let mp4_s = mp4.to_str().unwrap().to_owned();

    // Read-only invariant: data folder starts empty and must stay empty (no
    // studio.json, no studio.lock, no stray files) across JSON & positional runs.
    assert!(dir_entries(dir.path()).is_empty());

    let answer = cli(
        dir.path(),
        &["--hdr-dynamic-meta", &json!({"source": m2v_s}).to_string()],
    );
    assert_eq!(answer["source"], json!("scene.m2v"));
    assert_eq!(answer["pictures"], json!(6));
    assert!(answer["max_content_light_level"].as_f64().unwrap_or(0.0) > 0.0, "{answer}");
    assert!(answer["percentiles"]["p50"].as_f64().unwrap_or(-1.0) >= 0.0, "{answer}");
    assert_eq!(answer["frames"].as_array().unwrap().len(), 6);

    let mp4_answer = cli(
        dir.path(),
        &["--hdr-dynamic-meta", &json!({"source": mp4_s}).to_string()],
    );
    assert_eq!(mp4_answer["source"], json!("scene.mp4"));
    assert_eq!(mp4_answer["pictures"], json!(6));
    assert!(
        mp4_answer["max_content_light_level"].as_f64().unwrap_or(0.0)
            > answer["max_content_light_level"].as_f64().unwrap_or(0.0),
        "bright H.264 MP4 carries higher peak light than midtone clip: {mp4_answer}"
    );

    let positional = cli(dir.path(), &["--hdr-dynamic-meta", &m2v_s]);
    assert_eq!(positional, answer);

    let peaked = cli(
        dir.path(),
        &[
            "--hdr-dynamic-meta",
            &json!({"source": mp4_s, "display_peak_nits": 400.0}).to_string(),
        ],
    );
    assert_eq!(peaked["display_peak"].as_f64().unwrap_or(0.0), 400.0);

    // Still zero files created in data folder!
    assert!(
        dir_entries(dir.path()).is_empty(),
        "hdr_dynamic_meta must never mutate studio.json or write stray files: {:?}",
        dir_entries(dir.path())
    );

    // When studio.json already exists, hdr_dynamic_meta leaves it byte-for-byte intact.
    let studio_path = dir.path().join("studio.json");
    let sentinel = r#"{"overrides":{"hdr.dynamic_meta.display_peak_nits":550.0}}"#;
    fs::write(&studio_path, sentinel).unwrap();
    let from_saved = cli(
        dir.path(),
        &["--hdr-dynamic-meta", &json!({"source": mp4_s}).to_string()],
    );
    assert_eq!(from_saved["display_peak"].as_f64().unwrap_or(0.0), 550.0);
    assert_eq!(fs::read_to_string(&studio_path).unwrap(), sentinel);

    // Strict rejections: missing/blank/null/wrong-type fields, unknown fields,
    // action: null/blank/invalid, out-of-range peaks, missing/corrupt source,
    // and extra positional args.
    let corrupt = media_dir.path().join("corrupt.mp4");
    fs::write(&corrupt, b"not a valid video file").unwrap();
    let missing = media_dir.path().join("does-not-exist.mp4");

    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta"]).contains("--hdr-dynamic-meta"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", "{}"]).contains("source"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": ""}).to_string()]).contains("empty"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": "   "}).to_string()]).contains("empty"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": null}).to_string()]).contains("null"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": 123}).to_string()]).contains("text"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": missing.to_str().unwrap()}).to_string()]).contains("does-not-exist"));
    assert!(cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": media_dir.path().to_str().unwrap()}).to_string()]).contains("regular file"));
    assert!(!cli_refuses(dir.path(), &["--hdr-dynamic-meta", &json!({"source": corrupt.to_str().unwrap()}).to_string()]).is_empty());

    for bad_peak in [json!(0.0), json!(-10.0), json!("400"), json!(null), json!(true), json!(1e300), json!(1e-300)] {
        assert!(
            !cli_refuses(
                dir.path(),
                &["--hdr-dynamic-meta", &json!({"source": mp4_s, "display_peak_nits": bad_peak}).to_string()]
            )
            .is_empty(),
            "must refuse display_peak_nits={bad_peak}"
        );
    }
    for bad_payload in [
        json!({"source": mp4_s, "bogus": 1}),
        json!({"source": mp4_s, "output": "x.bin"}),
        json!({"source": mp4_s, "action": null}),
        json!({"source": mp4_s, "action": ""}),
        json!({"source": mp4_s, "action": "   "}),
        json!({"source": mp4_s, "action": "inspect"}),
    ] {
        assert!(
            !cli_refuses(dir.path(), &["--hdr-dynamic-meta", &bad_payload.to_string()]).is_empty(),
            "must refuse {bad_payload}"
        );
    }
    assert!(
        cli_refuses(dir.path(), &["--hdr-dynamic-meta", &mp4_s, "extra-arg"]).contains("extra"),
        "extra positional arg must be refused"
    );
    assert!(
        !cli_refuses(
            dir.path(),
            &["--hdr-dynamic-meta", &json!({"source": mp4_s}).to_string(), "extra-arg"]
        )
        .is_empty(),
        "extra arg after JSON object must be refused"
    );
}

#[test]
fn the_gain_map_operation_builds_the_map_and_expands_it() {
    let dir = ScratchDir::new("gainmap");
    let clip = bright_clip(dir.path());
    let dark = scene_clip(dir.path());
    let source = clip.to_str().unwrap().to_owned();
    let dark_s = dark.to_str().unwrap().to_owned();
    let output = dir.path().join("scene.map");

    let answer = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(answer["source"], json!("scene.mp4"));
    assert_eq!(answer["width"], json!(64));
    assert_eq!(answer["height"], json!(48));
    assert_eq!(answer["pixels"], json!(64 * 48));
    assert_eq!(answer["frames"], json!(6));
    assert!(answer["max_gain"].as_f64().unwrap_or(0.0) > 1.0, "{answer}");
    let expected_container_bytes = 44 + 6 * 64 * 48 * 2;
    assert_eq!(answer["encoded_bytes"], json!(expected_container_bytes));
    assert!(
        answer["round_trip_worst_sample_error"].as_f64().unwrap_or(1.0) < 0.05,
        "round trip holds the picture: {answer}"
    );
    let encoded_bytes = fs::read(&output).unwrap();
    assert_eq!(encoded_bytes.len(), expected_container_bytes);
    assert_eq!(&encoded_bytes[0..4], b"GMAP", "self-describing GMAP container header");
    assert_eq!(u32::from_be_bytes(encoded_bytes[4..8].try_into().unwrap()), 64);
    assert_eq!(u32::from_be_bytes(encoded_bytes[8..12].try_into().unwrap()), 48);
    assert_eq!(u32::from_be_bytes(encoded_bytes[12..16].try_into().unwrap()), 6);
    assert!(
        encoded_bytes[44..].iter().any(|&b| b != 0),
        "encoded gain map payload holds non-zero gain codes"
    );

    // Midtone/dark clip without highlights above the knee encodes cleanly at neutral gain.
    let dark_out = dir.path().join("dark.map");
    let dark_answer = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({"source": dark_s, "output": dark_out.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(dark_answer["max_gain"].as_f64().unwrap_or(0.0), 1.0);
    assert_eq!(fs::read(&dark_out).unwrap().len(), expected_container_bytes);

    // Positional CLI form matches operation form and writes real map.
    let positional_output = dir.path().join("positional.map");
    let positional = cli(
        dir.path(),
        &["--hdr-gainmap", &source, positional_output.to_str().unwrap()],
    );
    assert_eq!(fs::read(&positional_output).unwrap(), encoded_bytes);
    assert!(positional["max_gain"].as_f64().unwrap_or(0.0) > 1.0);

    // Partial intensity withholds lift.
    let partial = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({"source": source, "output": output.to_str().unwrap(), "intensity": 0.5})
                .to_string(),
        ],
    );
    assert_eq!(partial["intensity"].as_f64().unwrap_or(0.0), 0.5);
    assert!(
        partial["round_trip_worst_sample_error"].as_f64().unwrap_or(0.0)
            > answer["round_trip_worst_sample_error"].as_f64().unwrap_or(1.0),
        "half intensity withholds light: {partial}"
    );

    // Strict rejections must fail cleanly AND never write output.
    let refused_out = dir.path().join("must-not-exist.map");
    let refused_s = refused_out.to_str().unwrap().to_owned();
    let corrupt = dir.path().join("corrupt.mp4");
    fs::write(&corrupt, b"corrupt bytes").unwrap();

    assert!(cli_refuses(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": refused_s, "intensity": 1.5}).to_string()]
    ).contains("intensity"));
    assert!(cli_refuses(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": refused_s, "intensity": -0.01}).to_string()]
    ).contains("intensity"));
    assert!(cli_refuses(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": refused_s, "source_peak_nits": 1000.0, "target_peak_nits": 100.0}).to_string()]
    ).contains("target peak"));
    assert!(cli_refuses(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": refused_s, "source_peak_nits": 500.0, "target_peak_nits": 500.0}).to_string()]
    ).contains("target peak"));
    assert!(cli_refuses(dir.path(), &["--hdr-gainmap", "{}"]).contains("source"));

    for bad_payload in [
        json!({"source": source, "output": refused_s, "intensity": "0.5"}),
        json!({"source": source, "output": refused_s, "intensity": null}),
        json!({"source": source, "output": refused_s, "intensity": true}),
        json!({"source": source, "output": refused_s, "source_peak_nits": 0.0}),
        json!({"source": source, "output": refused_s, "source_peak_nits": -5.0}),
        json!({"source": source, "output": refused_s, "source_peak_nits": "100"}),
        json!({"source": source, "output": refused_s, "target_peak_nits": 0.0}),
        json!({"source": source, "output": refused_s, "target_peak_nits": null}),
        json!({"source": source, "output": refused_s, "bogus": 1}),
        json!({"source": source, "output": refused_s, "action": null}),
        json!({"source": source, "output": refused_s, "action": ""}),
        json!({"source": source, "output": refused_s, "action": "   "}),
        json!({"source": source, "output": refused_s, "action": "expand"}),
        json!({"source": source, "output": "   "}),
        json!({"source": source, "output": dir.path().to_str().unwrap()}),
        json!({"source": corrupt.to_str().unwrap(), "output": refused_s}),
    ] {
        assert!(
            !cli_refuses(dir.path(), &["--hdr-gainmap", &bad_payload.to_string()]).is_empty(),
            "must refuse {bad_payload}"
        );
    }
    assert!(cli_refuses(dir.path(), &["--hdr-gainmap", &source]).contains("--hdr-gainmap"));
    assert!(cli_refuses(dir.path(), &["--hdr-gainmap", &source, &refused_s, "extra"]).contains("extra"));
    assert!(!cli_refuses(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": refused_s}).to_string(), "extra"]
    ).is_empty());
    assert!(!refused_out.exists(), "invalid calls must never write output file");
}

#[test]
fn the_tone_map_operation_brings_the_picture_down_to_the_display() {
    let dir = ScratchDir::new("tone-map");
    let m2v = single_frame_scene_clip(dir.path());
    let m2v_multi = scene_clip(dir.path());
    let color_mp4 = single_frame_colorful_clip(dir.path());
    let source = m2v.to_str().unwrap().to_owned();
    let multi_source = m2v_multi.to_str().unwrap().to_owned();
    let color_source = color_mp4.to_str().unwrap().to_owned();
    let output = dir.path().join("tone-map.ppm");

    let answer = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": source, "output": output.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(answer["source"], json!("scene-still.m2v"));
    assert_eq!(answer["width"], json!(64));
    assert_eq!(answer["height"], json!(48));
    assert_eq!(answer["pixels"], json!(64 * 48));
    assert_eq!(answer["gamut"], json!("wide"));
    assert_eq!(answer["transfer"], json!("auto"));
    let changed = answer["changed_pixels"].as_u64().unwrap_or(0);
    assert!(
        changed > 0 && changed <= 64 * 48,
        "changed_pixels must count moved RGB pixels (<= pixels): {answer}"
    );
    assert!(answer["max_source_signal"].as_f64().unwrap_or(0.0) > 0.0, "{answer}");

    let frame = fs::read(&output).unwrap();
    assert!(frame.starts_with(b"P6\n64 48\n255\n"));
    assert_eq!(frame.len(), 13 + 64 * 48 * 3);

    // Multi-frame MPEG-2 video tone-maps all 6 frames into an MP4 container.
    let multi_out = dir.path().join("scene-multi.mp4");
    let multi_ans = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": multi_source, "output": multi_out.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(multi_ans["frames"], json!(6));

    // Colorful real MP4/H.264 single-frame clip preserves real RGB chroma through tone mapping.
    let color_out = dir.path().join("color-tone-map.ppm");
    let color_ans = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": color_source, "output": color_out.to_str().unwrap(), "transfer": "pq", "gamut": "wide", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}).to_string(),
        ],
    );
    assert_eq!(color_ans["source"], json!("color-still.mp4"));
    let color_ppm = fs::read(&color_out).unwrap();
    assert!(color_ppm.starts_with(b"P6\n64 48\n255\n"));
    assert_eq!(color_ppm.len(), 13 + 64 * 48 * 3);
    let has_chroma = color_ppm[13..]
        .chunks_exact(3)
        .any(|rgb| rgb[0] != rgb[1] || rgb[1] != rgb[2]);
    assert!(has_chroma, "tone mapped colorful MP4 must retain real non-greyscale RGB pixels");

    // Named HLG transfer and standard gamut honored and produce distinct pixels.
    let hlg_out = dir.path().join("hlg-tone-map.ppm");
    let named = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": color_source, "output": hlg_out.to_str().unwrap(), "transfer": "hlg", "gamut": "standard", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}).to_string(),
        ],
    );
    assert_eq!(named["transfer"], json!("hlg"));
    assert_eq!(named["gamut"], json!("standard"));
    assert_ne!(fs::read(&hlg_out).unwrap(), color_ppm);

    // Strict rejections must never create output.
    let refused_out = dir.path().join("bad-tone-map.ppm");
    let refused_s = refused_out.to_str().unwrap().to_owned();
    assert!(cli_refuses(
        dir.path(),
        &["--hdr-tone-map", &json!({"source": source, "output": refused_s, "gamut": "rec2020"}).to_string()]
    ).contains("gamut"));
    assert!(cli_refuses(dir.path(), &["--hdr-tone-map", "{}"]).contains("source"));

    for bad_payload in [
        json!({"source": source, "output": refused_s, "gamut": ""}),
        json!({"source": source, "output": refused_s, "gamut": " wide "}),
        json!({"source": source, "output": refused_s, "gamut": null}),
        json!({"source": source, "output": refused_s, "gamut": 1}),
        json!({"source": source, "output": refused_s, "transfer": "linear"}),
        json!({"source": source, "output": refused_s, "transfer": ""}),
        json!({"source": source, "output": refused_s, "transfer": null}),
        json!({"source": source, "output": refused_s, "source_peak_nits": 0.0}),
        json!({"source": source, "output": refused_s, "source_peak_nits": -100.0}),
        json!({"source": source, "output": refused_s, "source_peak_nits": "1000"}),
        json!({"source": source, "output": refused_s, "target_peak_nits": 0.0}),
        json!({"source": source, "output": refused_s, "target_peak_nits": null}),
        json!({"source": source, "output": refused_s, "bogus": true}),
        json!({"source": source, "output": refused_s, "action": null}),
        json!({"source": source, "output": refused_s, "action": ""}),
        json!({"source": source, "output": refused_s, "action": "   "}),
        json!({"source": source, "output": refused_s, "action": "convert"}),
        json!({"source": source, "output": dir.path().to_str().unwrap()}),
        json!({"source": dir.path().join("missing.mp4").to_str().unwrap(), "output": refused_s}),
    ] {
        assert!(
            !cli_refuses(dir.path(), &["--hdr-tone-map", &bad_payload.to_string()]).is_empty(),
            "must refuse {bad_payload}"
        );
    }
    assert!(!cli_refuses(
        dir.path(),
        &["--hdr-tone-map", &json!({"source": source, "output": refused_s}).to_string(), "extra"]
    ).is_empty());
    assert!(!refused_out.exists(), "invalid tone map calls must not create output");
}

#[test]
fn mcp_serve_schemas_call_forms_and_validation_match_cli() {
    let dir = ScratchDir::new("mcp-parity");
    let media_dir = ScratchDir::new("mcp-parity-media");
    let mp4 = bright_clip(media_dir.path());
    let color = single_frame_colorful_clip(media_dir.path());
    let mp4_s = mp4.to_str().unwrap().to_owned();
    let color_s = color.to_str().unwrap().to_owned();

    let server = McpServer::start(dir.path());
    let tools = server.rpc("tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
        .clone();

    let find_tool = |name: &str| {
        tools
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("missing MCP tool {name}"))
            .clone()
    };

    // 1. Explicit MCP schemas with additionalProperties: false and exact properties.
    let tm = find_tool("hdr_tone_map");
    assert_eq!(tm["inputSchema"]["additionalProperties"], json!(false));
    let tm_props = tm["inputSchema"]["properties"].as_object().unwrap();
    assert_eq!(
        tm_props.keys().cloned().collect::<BTreeSet<_>>(),
        [
            "gamut",
            "gamut_fit",
            "input",
            "intensity",
            "operator",
            "output",
            "source",
            "source_peak_nits",
            "target_peak_nits",
            "transfer",
            "white_point",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    );
    assert_eq!(tm_props["gamut"]["enum"], json!(["standard", "wide"]));
    assert_eq!(tm_props["transfer"]["enum"], json!(["auto", "pq", "hlg", "sdr"]));
    assert_eq!(tm_props["operator"]["enum"], json!(["bt2390", "reinhard", "hable"]));
    assert_eq!(tm_props["source_peak_nits"]["exclusiveMinimum"], json!(0));

    let gm = find_tool("hdr_gainmap");
    assert_eq!(gm["inputSchema"]["additionalProperties"], json!(false));
    let gm_props = gm["inputSchema"]["properties"].as_object().unwrap();
    assert_eq!(
        gm_props.keys().cloned().collect::<BTreeSet<_>>(),
        [
            "curve",
            "gamut",
            "input",
            "intensity",
            "output",
            "source",
            "source_peak_nits",
            "target_peak_nits",
            "transfer",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    );
    assert_eq!(gm_props["intensity"]["minimum"], json!(0));
    assert_eq!(gm_props["intensity"]["maximum"], json!(1));
    assert_eq!(gm_props["transfer"]["enum"], json!(["pq", "hlg"]));
    assert_eq!(gm_props["curve"]["enum"], json!(["highlight", "scene"]));
    assert_eq!(gm_props["gamut"]["enum"], json!(["wide", "standard"]));

    let dm = find_tool("hdr_dynamic_meta");
    assert_eq!(dm["inputSchema"]["additionalProperties"], json!(false));
    let dm_props = dm["inputSchema"]["properties"].as_object().unwrap();
    assert_eq!(
        dm_props.keys().cloned().collect::<BTreeSet<_>>(),
        ["display_peak_nits", "input", "source"]
            .into_iter()
            .map(String::from)
            .collect()
    );
    assert_eq!(dm_props["display_peak_nits"]["exclusiveMinimum"], json!(0));

    // 2. All call forms (direct, input object, input text, direct RPC method) match CLI identically.
    let cli_dm = cli(
        dir.path(),
        &["--hdr-dynamic-meta", &json!({"source": mp4_s, "display_peak_nits": 600.0}).to_string()],
    );
    let dm_direct = server.call("hdr_dynamic_meta", json!({"source": mp4_s, "display_peak_nits": 600.0}));
    assert_eq!(dm_direct["isError"], false, "{dm_direct}");
    assert_eq!(dm_direct["structuredContent"], cli_dm);

    let dm_obj = server.call("hdr_dynamic_meta", json!({"input": {"source": mp4_s, "display_peak_nits": 600.0}}));
    assert_eq!(dm_obj["isError"], false, "{dm_obj}");
    assert_eq!(dm_obj["structuredContent"], cli_dm);

    let dm_txt = server.call(
        "hdr_dynamic_meta",
        json!({"input": json!({"source": mp4_s, "display_peak_nits": 600.0}).to_string()}),
    );
    assert_eq!(dm_txt["isError"], false, "{dm_txt}");
    assert_eq!(dm_txt["structuredContent"], cli_dm);

    let dm_rpc = server.rpc("hdr_dynamic_meta", json!({"source": mp4_s, "display_peak_nits": 600.0}));
    assert_eq!(dm_rpc, cli_dm);

    // Read-only check over MCP: studio.json must NOT be created!
    assert!(!dir.path().join("studio.json").exists(), "hdr_dynamic_meta over MCP must not create studio.json");

    // hdr_tone_map parity across CLI + all 4 MCP forms.
    let tm_cli_out = media_dir.path().join("tm-cli.ppm");
    let tm_direct_out = media_dir.path().join("tm-direct.ppm");
    let tm_obj_out = media_dir.path().join("tm-obj.ppm");
    let tm_txt_out = media_dir.path().join("tm-txt.ppm");
    let tm_rpc_out = media_dir.path().join("tm-rpc.ppm");
    let cli_tm = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": color_s, "output": tm_cli_out.to_str().unwrap(), "gamut": "wide", "transfer": "pq", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}).to_string(),
        ],
    );
    let cli_tm_bytes = fs::read(&tm_cli_out).unwrap();

    for (mode, res, out_path) in [
        (
            "direct",
            server.call("hdr_tone_map", json!({"source": color_s, "output": tm_direct_out.to_str().unwrap(), "gamut": "wide", "transfer": "pq", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}))["structuredContent"].clone(),
            &tm_direct_out,
        ),
        (
            "input-obj",
            server.call("hdr_tone_map", json!({"input": {"source": color_s, "output": tm_obj_out.to_str().unwrap(), "gamut": "wide", "transfer": "pq", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}}))["structuredContent"].clone(),
            &tm_obj_out,
        ),
        (
            "input-txt",
            server.call("hdr_tone_map", json!({"input": json!({"source": color_s, "output": tm_txt_out.to_str().unwrap(), "gamut": "wide", "transfer": "pq", "source_peak_nits": 1000.0, "target_peak_nits": 100.0}).to_string()}))["structuredContent"].clone(),
            &tm_txt_out,
        ),
        (
            "rpc",
            server.rpc("hdr_tone_map", json!({"source": color_s, "output": tm_rpc_out.to_str().unwrap(), "gamut": "wide", "transfer": "pq", "source_peak_nits": 1000.0, "target_peak_nits": 100.0})),
            &tm_rpc_out,
        ),
    ] {
        let mut expected = cli_tm.clone();
        expected["output"] = json!(out_path.file_name().unwrap().to_str().unwrap());
        assert_eq!(res, expected, "hdr_tone_map mismatch for {mode}");
        assert_eq!(fs::read(out_path).unwrap(), cli_tm_bytes, "pixel mismatch for {mode}");
    }

    // hdr_gainmap parity across CLI + all 4 MCP forms.
    let gm_cli_out = media_dir.path().join("gm-cli.map");
    let gm_direct_out = media_dir.path().join("gm-direct.map");
    let gm_obj_out = media_dir.path().join("gm-obj.map");
    let gm_txt_out = media_dir.path().join("gm-txt.map");
    let gm_rpc_out = media_dir.path().join("gm-rpc.map");
    let cli_gm = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({"source": mp4_s, "output": gm_cli_out.to_str().unwrap(), "intensity": 0.75}).to_string(),
        ],
    );
    let cli_gm_bytes = fs::read(&gm_cli_out).unwrap();

    for (mode, res, out_path) in [
        (
            "direct",
            server.call("hdr_gainmap", json!({"source": mp4_s, "output": gm_direct_out.to_str().unwrap(), "intensity": 0.75}))["structuredContent"].clone(),
            &gm_direct_out,
        ),
        (
            "input-obj",
            server.call("hdr_gainmap", json!({"input": {"source": mp4_s, "output": gm_obj_out.to_str().unwrap(), "intensity": 0.75}}))["structuredContent"].clone(),
            &gm_obj_out,
        ),
        (
            "input-txt",
            server.call("hdr_gainmap", json!({"input": json!({"source": mp4_s, "output": gm_txt_out.to_str().unwrap(), "intensity": 0.75}).to_string()}))["structuredContent"].clone(),
            &gm_txt_out,
        ),
        (
            "rpc",
            server.rpc("hdr_gainmap", json!({"source": mp4_s, "output": gm_rpc_out.to_str().unwrap(), "intensity": 0.75})),
            &gm_rpc_out,
        ),
    ] {
        let mut expected = cli_gm.clone();
        expected["output"] = json!(out_path.file_name().unwrap().to_str().unwrap());
        assert_eq!(res, expected, "hdr_gainmap mismatch for {mode}");
        assert_eq!(fs::read(out_path).unwrap(), cli_gm_bytes, "map mismatch for {mode}");
    }

    // 3. Strict MCP rejections across direct, input object, and input text.
    let bad_out = media_dir.path().join("mcp-must-not-write.ppm");
    let bad_out_s = bad_out.to_str().unwrap().to_owned();
    let bad_calls: Vec<(&str, Value)> = vec![
        ("hdr_tone_map", json!({"input": {"source": color_s, "output": bad_out_s}, "source": color_s})),
        ("hdr_tone_map", json!({"input": null})),
        ("hdr_tone_map", json!({"input": 123})),
        ("hdr_tone_map", json!({"input": ""})),
        ("hdr_tone_map", json!({"source": color_s, "output": bad_out_s, "bogus": 1})),
        ("hdr_tone_map", json!({"input": {"source": color_s, "output": bad_out_s, "bogus": 1}})),
        ("hdr_tone_map", json!({"input": json!({"source": color_s, "output": bad_out_s, "action": null}).to_string()})),
        ("hdr_tone_map", json!({"source": color_s, "output": bad_out_s, "action": ""})),
        ("hdr_tone_map", json!({"source": color_s, "output": bad_out_s, "source_peak_nits": -5.0})),
        ("hdr_tone_map", json!({"input": {"source": color_s, "output": bad_out_s, "source_peak_nits": "1000"}})),
        ("hdr_gainmap", json!({"source": mp4_s, "output": bad_out_s, "intensity": 1.2})),
        ("hdr_gainmap", json!({"input": {"source": mp4_s, "output": bad_out_s, "intensity": -0.1}})),
        ("hdr_gainmap", json!({"input": json!({"source": mp4_s, "output": bad_out_s, "action": "   "}).to_string()})),
        ("hdr_gainmap", json!({"source": mp4_s, "output": bad_out_s, "source_peak_nits": 1000, "target_peak_nits": 100})),
        ("hdr_dynamic_meta", json!({"source": mp4_s, "display_peak_nits": 0})),
        ("hdr_dynamic_meta", json!({"input": {"source": mp4_s, "bogus": 1}})),
        ("hdr_dynamic_meta", json!({"input": json!({"source": mp4_s, "action": null}).to_string()})),
        ("hdr_dynamic_meta", json!({"source": mp4_s, "display_peak_nits": "400"})),
    ];
    for (tool, args) in bad_calls {
        let reply = server.call(tool, args.clone());
        assert_eq!(reply["isError"], true, "{tool}({args}) unexpectedly succeeded: {reply}");
    }
    // Direct RPC method must also return JSON-RPC -32602 error for invalid args.
    let rpc_err = server.rpc_raw("hdr_tone_map", json!({"source": color_s, "output": bad_out_s, "bogus": 1}));
    assert_eq!(rpc_err["error"]["code"], json!(-32602), "{rpc_err}");
    assert!(!bad_out.exists(), "refused MCP calls must not write output");
}

#[test]
fn saved_settings_and_operation_defaults_parity_across_cli_mcp_and_dotted_rpc() {
    let dir = ScratchDir::new("settings-parity");
    let media_dir = ScratchDir::new("settings-parity-media");
    let clip = bright_clip(media_dir.path());
    let source = clip.to_str().unwrap().to_owned();
    let gm_out = media_dir.path().join("gm.map");
    let tm_out = media_dir.path().join("tm.mp4");

    let server = McpServer::start(dir.path());

    // 1. Scalar hdr.* settings reach operations and are outranked by explicit args.
    cli(dir.path(), &["--settings-set", "hdr.gain_map.intensity=0.25"]);
    let gm = cli(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": gm_out.to_str().unwrap()}).to_string()],
    );
    assert_eq!(gm["intensity"].as_f64().unwrap(), 0.25);

    let explicit = cli(
        dir.path(),
        &["--hdr-gainmap", &json!({"source": source, "output": gm_out.to_str().unwrap(), "intensity": 1.0}).to_string()],
    );
    assert_eq!(explicit["intensity"].as_f64().unwrap(), 1.0);

    // 2. Valid operation_defaults across CLI --settings-set, MCP settings_set, and dotted settings.set.
    cli(
        dir.path(),
        &["--settings-set", r#"hdr_tone_map={"gamut":"standard","transfer":"hlg","target_peak_nits":250}"#],
    );
    let tm = cli(
        dir.path(),
        &["--hdr-tone-map", &json!({"source": source, "output": tm_out.to_str().unwrap()}).to_string()],
    );
    assert_eq!(tm["gamut"], json!("standard"));
    assert_eq!(tm["transfer"], json!("hlg"));
    assert_eq!(tm["target_peak_nits"].as_f64().unwrap(), 250.0);

    let mcp_set_dm = server.call(
        "settings_set",
        json!({"key": "hdr_dynamic_meta", "value": r#"{"display_peak_nits":450}"#}),
    );
    assert_eq!(mcp_set_dm["isError"], false, "{mcp_set_dm}");
    let dm = server.call("hdr_dynamic_meta", json!({"source": source}));
    assert_eq!(dm["isError"], false, "{dm}");
    assert_eq!(dm["structuredContent"]["display_peak"].as_f64().unwrap(), 450.0);

    let dotted_set_gm = server.rpc(
        "settings.set",
        json!({"key": "hdr_gainmap", "value": r#"{"target_peak_nits":2000,"intensity":0.6}"#}),
    );
    assert_eq!(dotted_set_gm["key"], json!("hdr_gainmap"));
    // Reset hdr.gain_map.intensity back via dotted settings.set so operation_defaults or scalar applies cleanly.
    let _ = server.rpc("settings.set", json!({"key": "hdr.gain_map.intensity", "value": 0.6}));
    let gm2 = server.call("hdr_gainmap", json!({"source": source, "output": gm_out.to_str().unwrap()}));
    assert_eq!(gm2["isError"], false, "{gm2}");
    assert_eq!(gm2["structuredContent"]["target_peak_nits"].as_f64().unwrap(), 2000.0);
    assert_eq!(gm2["structuredContent"]["intensity"].as_f64().unwrap(), 0.6);

    // 3. Invalid operation_defaults MUST be rejected identically on CLI, MCP settings_set,
    //    and dotted settings.set, AND must never poison studio.json or break later calls!
    let bad_defaults: &[(&str, &str)] = &[
        ("hdr_tone_map", r#"{"bogus":1}"#),
        ("hdr_tone_map", r#"{"source":"a.mp4"}"#),
        ("hdr_tone_map", r#"{"output":"b.ppm"}"#),
        ("hdr_tone_map", r#"{"action":null}"#),
        ("hdr_tone_map", r#"{"action":""}"#),
        ("hdr_tone_map", r#"{"source_peak_nits":0}"#),
        ("hdr_tone_map", r#"{"source_peak_nits":-5}"#),
        ("hdr_tone_map", r#"{"source_peak_nits":"1000"}"#),
        ("hdr_tone_map", r#"{"source_peak_nits":null}"#),
        ("hdr_tone_map", r#"{"target_peak_nits":0}"#),
        ("hdr_tone_map", r#"{"gamut":"rec2020"}"#),
        ("hdr_tone_map", r#"{"gamut":""}"#),
        ("hdr_tone_map", r#"{"gamut":null}"#),
        ("hdr_tone_map", r#"{"transfer":"linear"}"#),
        ("hdr_tone_map", r#"not-json"#),
        ("hdr_gainmap", r#"{"bogus":1}"#),
        ("hdr_gainmap", r#"{"source":"a.mp4"}"#),
        ("hdr_gainmap", r#"{"output":"b.map"}"#),
        ("hdr_gainmap", r#"{"action":"run"}"#),
        ("hdr_gainmap", r#"{"intensity":1.5}"#),
        ("hdr_gainmap", r#"{"intensity":-0.1}"#),
        ("hdr_gainmap", r#"{"intensity":"0.5"}"#),
        ("hdr_gainmap", r#"{"intensity":null}"#),
        ("hdr_gainmap", r#"{"source_peak_nits":1000,"target_peak_nits":100}"#),
        ("hdr_gainmap", r#"{"target_peak_nits":50}"#),
        ("hdr_gainmap", r#"{"source_peak_nits":2000}"#),
        ("hdr_gainmap", r#"{"source_peak_nits":0}"#),
        ("hdr_dynamic_meta", r#"{"bogus":1}"#),
        ("hdr_dynamic_meta", r#"{"source":"a.mp4"}"#),
        ("hdr_dynamic_meta", r#"{"action":null}"#),
        ("hdr_dynamic_meta", r#"{"display_peak_nits":0}"#),
        ("hdr_dynamic_meta", r#"{"display_peak_nits":-10}"#),
        ("hdr_dynamic_meta", r#"{"display_peak_nits":"400"}"#),
        ("hdr_dynamic_meta", r#"{"display_peak_nits":null}"#),
        ("hdr_dynamic_meta", r#"{"display_peak_nits":1e300}"#),
        ("hdr_dynamic_meta", r#""#),
    ];

    for &(key, bad_val) in bad_defaults {
        // CLI --settings-set
        let cli_err = cli_refuses(dir.path(), &["--settings-set", &format!("{key}={bad_val}")]);
        assert!(!cli_err.is_empty(), "CLI must refuse {key}={bad_val}");

        // MCP tools/call settings_set
        let mcp_err = server.call("settings_set", json!({"key": key, "value": bad_val}));
        assert_eq!(mcp_err["isError"], true, "MCP settings_set must refuse {key}={bad_val}: {mcp_err}");

        // Dotted JSON-RPC settings.set
        let dotted_err = server.rpc_raw("settings.set", json!({"key": key, "value": bad_val}));
        assert!(dotted_err.get("error").is_some(), "dotted settings.set must refuse {key}={bad_val}: {dotted_err}");
    }

    // 4. Invalid scalar hdr.* values rejected across CLI, MCP settings_set, and dotted settings.set.
    let bad_scalars: &[(&str, &str, Value)] = &[
        ("hdr.tone_map.source_peak_nits", "0", json!(0.0)),
        ("hdr.tone_map.source_peak_nits", "-10", json!(-10.0)),
        ("hdr.tone_map.source_peak_nits", "NaN", json!("NaN")),
        ("hdr.tone_map.source_peak_nits", "inf", json!("inf")),
        ("hdr.tone_map.target_peak_nits", "0", json!(0.0)),
        ("hdr.tone_map.gamut", "rec2020", json!("rec2020")),
        ("hdr.tone_map.gamut", "", json!("")),
        ("hdr.tone_map.transfer", "linear", json!("linear")),
        ("hdr.gain_map.intensity", "1.5", json!(1.5)),
        ("hdr.gain_map.intensity", "-0.1", json!(-0.1)),
        ("hdr.gain_map.intensity", "NaN", json!("NaN")),
        ("hdr.dynamic_meta.display_peak_nits", "0", json!(0.0)),
        ("hdr.dynamic_meta.display_peak_nits", "1e300", json!(1e300)),
    ];
    for &(key, cli_val, ref rpc_val) in bad_scalars {
        assert!(!cli_refuses(dir.path(), &["--settings-set", &format!("{key}={cli_val}")]).is_empty());
        let mcp_err = server.call("settings_set", json!({"key": key, "value": rpc_val}));
        assert_eq!(mcp_err["isError"], true, "MCP settings_set must refuse {key}={rpc_val}: {mcp_err}");
        let dotted_err = server.rpc_raw("settings.set", json!({"key": key, "value": rpc_val}));
        assert!(dotted_err.get("error").is_some(), "dotted settings.set must refuse {key}={rpc_val}: {dotted_err}");
    }

    // 5. Non-poisoning verification: every operation still works cleanly after all refused writes!
    let tm_after = server.call("hdr_tone_map", json!({"source": source, "output": tm_out.to_str().unwrap()}));
    assert_eq!(tm_after["isError"], false, "{tm_after}");
    assert_eq!(tm_after["structuredContent"]["gamut"], json!("standard"));
    assert_eq!(tm_after["structuredContent"]["target_peak_nits"].as_f64().unwrap(), 250.0);

    let gm_after = server.call("hdr_gainmap", json!({"source": source, "output": gm_out.to_str().unwrap()}));
    assert_eq!(gm_after["isError"], false, "{gm_after}");
    assert_eq!(gm_after["structuredContent"]["intensity"].as_f64().unwrap(), 0.6);

    let dm_after = server.call("hdr_dynamic_meta", json!({"source": source}));
    assert_eq!(dm_after["isError"], false, "{dm_after}");
    assert_eq!(dm_after["structuredContent"]["display_peak"].as_f64().unwrap(), 450.0);
}

fn colorful_still_ppm(dir: &Path) -> PathBuf {
    let path = dir.join("still.ppm");
    let (w, h) = (32usize, 32usize);
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    for row in 0..h {
        for col in 0..w {
            let rgb: [u8; 3] = match (row < h / 2, col < w / 2) {
                (true, true) => [250, 250, 250],   // bright white highlight
                (true, false) => [235, 30, 30],    // saturated red
                (false, true) => [30, 235, 30],    // saturated green
                (false, false) => [30, 30, 235],   // saturated blue
            };
            bytes.extend_from_slice(&rgb);
        }
    }
    fs::write(&path, bytes).unwrap();
    path
}

fn tricolor_clip(dir: &Path) -> PathBuf {
    let path = dir.join("tricolor.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1600);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut y = vec![128u8; 64 * 48];
    let mut u = vec![128u8; 32 * 24];
    let mut v = vec![128u8; 32 * 24];
    for row in 0..48 {
        for col in 0..64 {
            // Three distinct chromatic quadrants (red, green, blue) + bright white.
            let (yv, uv, vv) = match (row < 24, col < 32) {
                (true, true) => (81u8, 90u8, 240u8),   // BT.709 red
                (true, false) => (145u8, 54u8, 34u8),  // BT.709 green
                (false, true) => (41u8, 240u8, 110u8), // BT.709 blue
                (false, false) => (235u8, 128u8, 128u8),
            };
            y[row * 64 + col] = yv;
            u[(row / 2) * 32 + (col / 2)] = uv;
            v[(row / 2) * 32 + (col / 2)] = vv;
        }
    }
    for frame in 0..4u64 {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, frame * 40_000, frame == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

fn dark_then_bright_clip(dir: &Path) -> PathBuf {
    let path = dir.join("dark-then-bright.mp4");
    let mut writer =
        Mp4Writer::create(&path, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1200);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y_dark = vec![64u8; 64 * 48];
    let y_bright: Vec<u8> = (0..64 * 48)
        .map(|idx| {
            let (col, row) = (idx % 64, idx / 64);
            if (16..48).contains(&col) && (12..36).contains(&row) {
                250
            } else {
                64
            }
        })
        .collect();
    let (u, v) = (vec![128u8; 32 * 24], vec![128u8; 32 * 24]);
    for (frame, y) in [(&y_dark, 0u64), (&y_bright, 1u64)] {
        let (video, _) =
            encoder.encode_yuv420p(&topology, frame, &u, &v, y * 40_000, y == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

#[test]
fn dynamic_meta_decodes_hdr10_hevc_16bit_png_ppm_reports_gamut_and_refuses_unsafe_paths() {
    let dir = ScratchDir::new("dm-hdr-inputs");
    let media_dir = ScratchDir::new("dm-hdr-inputs-media");
    let still = colorful_still_ppm(media_dir.path());
    let color_mp4 = tricolor_clip(media_dir.path());

    // Produce real 10-bit HEVC HDR10 MP4, 16-bit HDR PQ PNG, and 16-bit HDR PQ PPM
    // through our own hdr_gainmap pipeline.
    let hdr_mp4 = media_dir.path().join("hdr10.mp4");
    let hdr_png = media_dir.path().join("hdr16.png");
    let hdr_ppm = media_dir.path().join("hdr16.ppm");
    for out in [&hdr_mp4, &hdr_png, &hdr_ppm] {
        cli(
            dir.path(),
            &[
                "--hdr-gainmap",
                &json!({
                    "source": still.to_str().unwrap(),
                    "output": out.to_str().unwrap(),
                    "source_peak_nits": 100.0,
                    "target_peak_nits": 1000.0,
                    "intensity": 1.0
                })
                .to_string(),
            ],
        );
    }

    // 1. 10-bit HEVC HDR10 MP4, 16-bit HDR PQ PNG, and 16-bit HDR PQ PPM all decode
    //    at full precision with real HDR peak light (> 200 nits) and non-null gamut occupancy.
    for (label, path) in [
        ("HEVC HDR10 MP4", &hdr_mp4),
        ("16-bit HDR PQ PNG", &hdr_png),
        ("16-bit HDR PQ PPM", &hdr_ppm),
    ] {
        let meta = cli(
            dir.path(),
            &["--hdr-dynamic-meta", path.to_str().unwrap()],
        );
        assert_eq!(meta["pictures"], json!(1), "{label}: {meta}");
        assert!(
            meta["max_content_light_level"].as_f64().unwrap_or(0.0) > 200.0,
            "{label} must report true HDR peak luminance (>200 nits): {meta}"
        );
        let gamut = meta["gamut_occupancy"]
            .as_f64()
            .unwrap_or_else(|| panic!("{label} must report non-null gamut_occupancy: {meta}"));
        assert!(
            gamut > 0.05 && gamut <= 1.0,
            "{label} gamut_occupancy must reflect real chroma coverage: {gamut}"
        );
    }

    // 2. Colorful H.264 MP4 also reports non-null gamut occupancy.
    let h264_meta = cli(
        dir.path(),
        &["--hdr-dynamic-meta", color_mp4.to_str().unwrap()],
    );
    assert_eq!(h264_meta["pictures"], json!(4));
    let h264_gamut = h264_meta["gamut_occupancy"]
        .as_f64()
        .unwrap_or_else(|| panic!("H.264 colorful clip must report non-null gamut_occupancy: {h264_meta}"));
    assert!(
        h264_gamut > 0.0 && h264_gamut <= 1.0,
        "H.264 gamut_occupancy out of range: {h264_gamut}"
    );

    // 3. Parent-directory traversal ('..') must be refused.
    let sub = media_dir.path().join("nested");
    fs::create_dir_all(&sub).unwrap();
    let traversal = format!("{}/../tricolor.mp4", sub.display());
    let trav_err = cli_refuses(dir.path(), &["--hdr-dynamic-meta", &traversal]);
    assert!(
        trav_err.contains("..") || trav_err.to_ascii_lowercase().contains("traversal"),
        "expected traversal refusal, got: {trav_err}"
    );

    // 4. Symlink source must be refused.
    #[cfg(unix)]
    {
        let sym_src = media_dir.path().join("sym-src.mp4");
        std::os::unix::fs::symlink(&color_mp4, &sym_src).unwrap();
        let sym_err = cli_refuses(dir.path(), &["--hdr-dynamic-meta", sym_src.to_str().unwrap()]);
        assert!(
            sym_err.to_ascii_lowercase().contains("symbolic link")
                || sym_err.to_ascii_lowercase().contains("symlink"),
            "expected symlink refusal, got: {sym_err}"
        );
    }
}

#[cfg(unix)]
#[test]
fn tone_map_and_gainmap_refuse_symlink_outputs_without_clobbering() {
    let dir = ScratchDir::new("symlink-out");
    let media_dir = ScratchDir::new("symlink-out-media");
    let still = colorful_still_ppm(media_dir.path());
    let still_s = still.to_str().unwrap().to_owned();

    let victim = media_dir.path().join("victim.txt");
    fs::write(&victim, b"DO NOT CLOBBER").unwrap();

    let sym_tm_png = media_dir.path().join("sym-tm.png");
    let sym_gm_png = media_dir.path().join("sym-gm.png");
    let dangling_tm = media_dir.path().join("dangling-tm.ppm");
    let dangling_gm = media_dir.path().join("dangling-gm.mp4");
    std::os::unix::fs::symlink(&victim, &sym_tm_png).unwrap();
    std::os::unix::fs::symlink(&victim, &sym_gm_png).unwrap();
    std::os::unix::fs::symlink(media_dir.path().join("missing-tm.ppm"), &dangling_tm).unwrap();
    std::os::unix::fs::symlink(media_dir.path().join("missing-gm.mp4"), &dangling_gm).unwrap();

    for (flag, out) in [
        ("--hdr-tone-map", &sym_tm_png),
        ("--hdr-tone-map", &dangling_tm),
        ("--hdr-gainmap", &sym_gm_png),
        ("--hdr-gainmap", &dangling_gm),
    ] {
        let err = cli_refuses(
            dir.path(),
            &[
                flag,
                &json!({"source": still_s, "output": out.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(
            err.to_ascii_lowercase().contains("symbolic link")
                || err.to_ascii_lowercase().contains("symlink"),
            "{flag} must refuse symlink {}: {err}",
            out.display()
        );
        assert!(
            fs::symlink_metadata(out)
                .expect("symlink must remain intact")
                .file_type()
                .is_symlink(),
            "{flag} clobbered symlink {}",
            out.display()
        );
    }
    assert_eq!(fs::read(&victim).unwrap(), b"DO NOT CLOBBER");
}

#[test]
fn multi_frame_video_refuses_single_image_outputs_without_dropping_frames() {
    let dir = ScratchDir::new("mf-single-refuse");
    let media_dir = ScratchDir::new("mf-single-refuse-media");
    let clip = colorful_clip(media_dir.path());
    let clip_s = clip.to_str().unwrap().to_owned();

    for (flag, name) in [
        ("--hdr-tone-map", "drop-tm.png"),
        ("--hdr-tone-map", "drop-tm.ppm"),
        ("--hdr-gainmap", "drop-gm.png"),
        ("--hdr-gainmap", "drop-gm.ppm"),
    ] {
        let out = media_dir.path().join(name);
        let err = cli_refuses(
            dir.path(),
            &[
                flag,
                &json!({"source": clip_s, "output": out.to_str().unwrap()}).to_string(),
            ],
        );
        assert!(
            err.contains("single-image") || err.contains("drop frames"),
            "{flag} -> {name} should refuse multi-frame truncation, got: {err}"
        );
        assert!(!out.exists(), "refused {name} must not be written");
    }

    // Container outputs preserve all 4 frames.
    let tm_mp4 = media_dir.path().join("all-tm.mp4");
    let tm_res = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({"source": clip_s, "output": tm_mp4.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(tm_res["frames"], json!(4));

    let gm_mp4 = media_dir.path().join("all-gm.mp4");
    let gm_res = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({"source": clip_s, "output": gm_mp4.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(gm_res["frames"], json!(4));
}

#[test]
fn multi_frame_gainmap_expands_each_frame_with_its_own_gain_map() {
    let dir = ScratchDir::new("mf-per-frame-gm");
    let media_dir = ScratchDir::new("mf-per-frame-gm-media");
    let clip = dark_then_bright_clip(media_dir.path());
    let out_mp4 = media_dir.path().join("per-frame-hdr.mp4");

    let gm_res = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({
                "source": clip.to_str().unwrap(),
                "output": out_mp4.to_str().unwrap(),
                "source_peak_nits": 100.0,
                "target_peak_nits": 1000.0,
                "intensity": 1.0
            })
            .to_string(),
        ],
    );
    assert_eq!(gm_res["frames"], json!(2));
    assert!(
        gm_res["max_gain"].as_f64().unwrap_or(0.0) > 2.0,
        "frame 1 highlight must produce >2x gain even when frame 0 is dark: {gm_res}"
    );

    let dm_res = cli(
        dir.path(),
        &["--hdr-dynamic-meta", out_mp4.to_str().unwrap()],
    );
    assert_eq!(dm_res["pictures"], json!(2), "{dm_res}");
    let frames = dm_res["frames"].as_array().unwrap();
    let f0_peak = frames[0]["peak"].as_f64().unwrap();
    let f1_peak = frames[1]["peak"].as_f64().unwrap();
    assert!(
        f0_peak < 35.0,
        "dark frame 0 must stay dark (<35 nits), got {f0_peak} nits: {dm_res}"
    );
    assert!(
        f1_peak > 400.0,
        "bright frame 1 must expand to HDR (>400 nits) with its own gain map, got {f1_peak} nits: {dm_res}"
    );
}

// ---------------------------------------------------------------------------
// EBML / ISO BMFF / ITU-T H.265 PREFIX_SEI_NUT Inspection Helpers
// ---------------------------------------------------------------------------

fn test_read_ebml_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let b0 = *data.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for k in 0..len {
        id = (id << 8) | u32::from(data[pos + k]);
    }
    Some((id, len))
}

fn test_read_ebml_size(data: &[u8], pos: usize) -> Option<(Option<usize>, usize)> {
    let b0 = *data.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 { 0u8 } else { (1u8 << (8 - len)) - 1 };
    let first = b0 & mask;
    let mut val = u64::from(first);
    let mut all_ones = first == mask;
    for k in 1..len {
        let b = data[pos + k];
        if b != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | u64::from(b);
    }
    if all_ones {
        Some((None, len))
    } else {
        usize::try_from(val).ok().map(|v| (Some(v), len))
    }
}

/// Extract child element IDs inside Matroska `Segment -> Info` and the first
/// video track (track 1) payload bytes from `Segment -> Cluster -> SimpleBlock`.
fn inspect_mkv_info_and_first_video_sample(bytes: &[u8]) -> (Vec<u32>, Vec<u8>) {
    assert!(
        bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]),
        "missing EBML header magic"
    );
    let mut pos = 0usize;
    let mut seg_range = None;
    while pos < bytes.len() {
        let (id, il) = test_read_ebml_id(bytes, pos).expect("top EBML id");
        let (so, sl) = test_read_ebml_size(bytes, pos + il).expect("top EBML size");
        let start = pos + il + sl;
        let end = so.map_or(bytes.len(), |s| (start + s).min(bytes.len()));
        if id == 0x1853_8067 {
            seg_range = Some((start, end));
            break;
        }
        pos = end;
    }
    let (seg_start, seg_end) = seg_range.expect("Matroska Segment element");
    let mut info_child_ids = Vec::new();
    let mut first_video_sample = None;
    let mut sp = seg_start;
    while sp < seg_end {
        let (id, il) = test_read_ebml_id(bytes, sp).expect("segment child id");
        let (so, sl) = test_read_ebml_size(bytes, sp + il).expect("segment child size");
        let start = sp + il + sl;
        let end = so.map_or(seg_end, |s| (start + s).min(seg_end));
        if id == 0x1549_A966 {
            let mut ip = start;
            while ip < end {
                let (cid, cil) = test_read_ebml_id(bytes, ip).expect("Info child id");
                let (cso, csl) = test_read_ebml_size(bytes, ip + cil).expect("Info child size");
                info_child_ids.push(cid);
                let cstart = ip + cil + csl;
                ip = cso.map_or(end, |s| (cstart + s).min(end));
            }
        } else if id == 0x1F43_B675 && first_video_sample.is_none() {
            let mut cp = start;
            while cp < end {
                let (cid, cil) = test_read_ebml_id(bytes, cp).expect("Cluster child id");
                let (cso, csl) = test_read_ebml_size(bytes, cp + cil).expect("Cluster child size");
                let cstart = cp + cil + csl;
                let cend = cso.map_or(end, |s| (cstart + s).min(end));
                if cid == 0xA3 && first_video_sample.is_none() {
                    let blk = &bytes[cstart..cend];
                    let (tn_opt, tlen) = test_read_ebml_size(blk, 0).expect("SimpleBlock track");
                    if tn_opt == Some(1) && blk.len() > tlen + 3 {
                        first_video_sample = Some(blk[tlen + 3..].to_vec());
                    }
                }
                cp = cend;
            }
        }
        sp = end;
    }
    (
        info_child_ids,
        first_video_sample.expect("first Matroska video SimpleBlock"),
    )
}

fn find_iso_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        let tag = &data[pos + 4..pos + 8];
        if size < 8 || pos + size > data.len() {
            break;
        }
        let body = &data[pos + 8..pos + size];
        if tag == fourcc {
            return Some(body);
        }
        pos += size;
    }
    None
}

fn extract_iso_mdcv_clli(mp4_bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let moov = find_iso_box(mp4_bytes, b"moov").expect("moov");
    let trak = find_iso_box(moov, b"trak").expect("trak");
    let mdia = find_iso_box(trak, b"mdia").expect("mdia");
    let minf = find_iso_box(mdia, b"minf").expect("minf");
    let stbl = find_iso_box(minf, b"stbl").expect("stbl");
    let stsd = find_iso_box(stbl, b"stsd").expect("stsd");
    // stsd fullbox: 4-byte version/flags + 4-byte entry_count, then hvc1 sample entry (78-byte visual header)
    let entry_len = u32::from_be_bytes([stsd[8], stsd[9], stsd[10], stsd[11]]) as usize;
    let entry_tag = &stsd[12..16];
    assert!(
        entry_tag == b"hvc1" || entry_tag == b"hev1",
        "expected HEVC sample entry, got {:?}",
        String::from_utf8_lossy(entry_tag)
    );
    let entry_body = &stsd[16..8 + entry_len];
    let children = &entry_body[78..];
    let mdcv = find_iso_box(children, b"mdcv").expect("mdcv box in hvc1");
    let clli = find_iso_box(children, b"clli").expect("clli box in hvc1");
    (mdcv.to_vec(), clli.to_vec())
}

/// Strictly parse an ITU-T H.265 Clause 7.3.5 / Annex D PREFIX_SEI_NUT NAL unit
/// and return `(mdcv_24_bytes, clli_4_bytes, raw_rbsp)`.
fn parse_strict_itu_h265_prefix_sei(nal: &[u8]) -> ([u8; 24], [u8; 4], Vec<u8>) {
    assert!(nal.len() >= 3, "PREFIX_SEI_NUT too short");
    assert_eq!(nal[0], 0x4E, "expected PREFIX_SEI_NUT byte 0 == 0x4E (nal_unit_type=39)");
    assert_eq!(nal[1], 0x01, "expected PREFIX_SEI_NUT byte 1 == 0x01 (temporal_id_plus1=1)");

    // Strict emulation-prevention check & unescaping.
    let body = &nal[2..];
    let mut rbsp = Vec::with_capacity(body.len());
    let mut zeros = 0usize;
    let mut i = 0usize;
    while i < body.len() {
        let b = body[i];
        if zeros >= 2 {
            assert!(
                b > 0x02,
                "unescaped start-code emulation 00 00 {b:02X} in PREFIX_SEI_NUT"
            );
            if b == 0x03 {
                let next = *body.get(i + 1).expect("dangling EPB");
                assert!(next <= 0x03, "invalid byte {next:02X} after EPB");
                zeros = 0;
                i += 1;
                continue;
            }
        }
        rbsp.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
        i += 1;
    }

    assert_eq!(
        rbsp.len(),
        33,
        "expected exact 33-byte ITU-T H.265 sei_rbsp (1+1+24 MDCV + 1+1+4 CLLI + 1 trailing), got {} bytes: {rbsp:02X?}",
        rbsp.len()
    );
    assert_eq!(rbsp[32], 0x80, "expected rbsp_trailing_bits 0x80");

    let payload_area = &rbsp[..32];
    let mut pos = 0usize;
    let mut mdcv_out: Option<[u8; 24]> = None;
    let mut clli_out: Option<[u8; 4]> = None;

    while pos < payload_area.len() {
        let mut ptype = 0usize;
        while payload_area[pos] == 0xFF {
            ptype += 255;
            pos += 1;
        }
        ptype += usize::from(payload_area[pos]);
        pos += 1;

        let mut psize = 0usize;
        while payload_area[pos] == 0xFF {
            psize += 255;
            pos += 1;
        }
        psize += usize::from(payload_area[pos]);
        pos += 1;

        assert!(
            pos + psize <= payload_area.len(),
            "SEI message type={ptype} size={psize} overflows RBSP (pos={pos}, len={})",
            payload_area.len()
        );
        let payload = &payload_area[pos..pos + psize];
        pos += psize;

        match ptype {
            137 => {
                assert_eq!(psize, 24, "Annex D.2.28 MDCV payloadSize must be 24");
                mdcv_out = Some(payload.try_into().unwrap());
            }
            144 => {
                assert_eq!(psize, 4, "Annex D.2.35 CLLI payloadSize must be 4");
                clli_out = Some(payload.try_into().unwrap());
            }
            other => panic!("unexpected SEI payloadType {other}"),
        }
    }
    assert_eq!(pos, payload_area.len());

    (
        mdcv_out.expect("missing MDCV (137) SEI message"),
        clli_out.expect("missing CLLI (144) SEI message"),
        rbsp,
    )
}

fn extract_prefix_sei_from_hvcc_sample(sample: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    let mut found_sei = None;
    let mut found_idr = false;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        assert!(pos + len <= sample.len(), "truncated HVCC NAL unit");
        let nal = &sample[pos..pos + len];
        pos += len;
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type == 39 {
            found_sei = Some(nal.to_vec());
        } else if nal_type == 19 || nal_type == 20 {
            found_idr = true;
        }
    }
    assert_eq!(pos, sample.len());
    assert!(found_idr, "sample 0 must carry an HEVC IDR NAL unit");
    found_sei.expect("sample 0 must carry an ITU-T H.265 PREFIX_SEI_NUT (type 39) NAL unit")
}

#[test]
fn mkv_outputs_round_trip_and_pass_clean_metadata_for_tone_map_and_gainmap() {
    let dir = ScratchDir::new("mkv-e2e");
    let media_dir = ScratchDir::new("mkv-e2e-media");
    let clip = tricolor_clip(media_dir.path());
    let clip_s = clip.to_str().unwrap().to_owned();

    // 1. hdr_tone_map -> .mkv
    let tm_mkv = media_dir.path().join("tone-mapped.mkv");
    let tm_res = cli(
        dir.path(),
        &[
            "--hdr-tone-map",
            &json!({
                "source": clip_s,
                "output": tm_mkv.to_str().unwrap(),
                "source_peak_nits": 1000.0,
                "target_peak_nits": 100.0,
                "gamut": "wide",
                "transfer": "pq"
            })
            .to_string(),
        ],
    );
    assert_eq!(tm_res["frames"], json!(4), "{tm_res}");
    assert_eq!(tm_res["output_format"], json!("mkv"), "{tm_res}");
    let tm_bytes = fs::read(&tm_mkv).expect("read tone-mapped.mkv");
    metadata::verify_clean_metadata(&tm_bytes).expect("tone-mapped.mkv must pass verify_clean_metadata");
    let (tm_info_ids, _) = inspect_mkv_info_and_first_video_sample(&tm_bytes);
    for forbidden in [0x4D80u32, 0x5741, 0x4461, 0x73A4] {
        assert!(
            !tm_info_ids.contains(&forbidden),
            "tone-mapped.mkv Info must not contain 0x{forbidden:04X}: {tm_info_ids:04X?}"
        );
    }
    let tm_roundtrip = cli(dir.path(), &["--hdr-dynamic-meta", tm_mkv.to_str().unwrap()]);
    assert_eq!(tm_roundtrip["pictures"], json!(4), "{tm_roundtrip}");
    assert_eq!(tm_roundtrip["source_bit_depth"], json!(8), "{tm_roundtrip}");
    assert!(
        tm_roundtrip["max_content_light_level"].as_f64().unwrap_or(0.0) > 10.0,
        "decoded SDR MKV must carry real non-zero luminance: {tm_roundtrip}"
    );

    // 2. hdr_gainmap -> .mkv
    let gm_mkv = media_dir.path().join("gainmap-hdr10.mkv");
    let gm_res = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({
                "source": clip_s,
                "output": gm_mkv.to_str().unwrap(),
                "source_peak_nits": 100.0,
                "target_peak_nits": 1000.0,
                "intensity": 1.0
            })
            .to_string(),
        ],
    );
    assert_eq!(gm_res["frames"], json!(4), "{gm_res}");
    assert_eq!(gm_res["output_format"], json!("mkv"), "{gm_res}");
    let gm_bytes = fs::read(&gm_mkv).expect("read gainmap-hdr10.mkv");
    metadata::verify_clean_metadata(&gm_bytes).expect("gainmap-hdr10.mkv must pass verify_clean_metadata");
    let (gm_info_ids, _) = inspect_mkv_info_and_first_video_sample(&gm_bytes);
    for forbidden in [0x4D80u32, 0x5741, 0x4461, 0x73A4] {
        assert!(
            !gm_info_ids.contains(&forbidden),
            "gainmap-hdr10.mkv Info must not contain 0x{forbidden:04X}: {gm_info_ids:04X?}"
        );
    }
    let gm_roundtrip = cli(dir.path(), &["--hdr-dynamic-meta", gm_mkv.to_str().unwrap()]);
    assert_eq!(gm_roundtrip["pictures"], json!(4), "{gm_roundtrip}");
    assert_eq!(gm_roundtrip["source_bit_depth"], json!(10), "{gm_roundtrip}");
    assert!(
        gm_roundtrip["max_content_light_level"].as_f64().unwrap_or(0.0) > 200.0,
        "decoded HDR10 MKV must preserve HDR peak luminance (>200 nits): {gm_roundtrip}"
    );
    let gamut = gm_roundtrip["gamut_occupancy"].as_f64().unwrap_or(0.0);
    assert!(
        gamut > 0.05 && gamut <= 1.0,
        "decoded HDR10 MKV gamut_occupancy must reflect real chroma coverage: {gamut}"
    );
}

#[test]
fn gainmap_hevc_outputs_emit_spec_compliant_itu_h265_prefix_sei_across_all_containers() {
    let dir = ScratchDir::new("hevc-sei-e2e");
    let media_dir = ScratchDir::new("hevc-sei-e2e-media");
    let still = colorful_still_ppm(media_dir.path());
    let still_s = still.to_str().unwrap().to_owned();

    let mut reference_sei_nal: Option<Vec<u8>> = None;

    for ext in ["mp4", "m4v", "mov", "mkv"] {
        let out_path = media_dir.path().join(format!("hdr10-sei.{ext}"));
        let res = cli(
            dir.path(),
            &[
                "--hdr-gainmap",
                &json!({
                    "source": still_s,
                    "output": out_path.to_str().unwrap(),
                    "source_peak_nits": 100.0,
                    "target_peak_nits": 1000.0,
                    "intensity": 1.0
                })
                .to_string(),
            ],
        );
        assert_eq!(res["frames"], json!(1), "{ext}: {res}");
        assert_eq!(res["output_format"], json!(ext), "{ext}: {res}");

        let bytes = fs::read(&out_path).expect("read gainmap container");
        metadata::verify_clean_metadata(&bytes)
            .unwrap_or_else(|e| panic!("{ext} failed verify_clean_metadata: {e}"));

        let (sample0, iso_boxes) = if ext == "mkv" {
            let (_info_ids, pkt0) = inspect_mkv_info_and_first_video_sample(&bytes);
            (pkt0, None)
        } else {
            let tracks = mp4::read_tracks(&out_path).expect("read ISO BMFF tracks");
            let vtrack = tracks
                .iter()
                .find(|t| t.handler == *b"vide")
                .expect("video track");
            let mut file = fs::File::open(&out_path).expect("open ISO BMFF container");
            let pkt0 = mp4::read_sample(&mut file, vtrack, 0).expect("read video sample 0");
            let boxes = extract_iso_mdcv_clli(&bytes);
            (pkt0, Some(boxes))
        };

        let sei_nal = extract_prefix_sei_from_hvcc_sample(&sample0);
        let (mdcv, clli, rbsp) = parse_strict_itu_h265_prefix_sei(&sei_nal);

        // Verify exact Annex D.2.28 BT.2020 GBR + D65 White chromaticities and 1000/0.005 nit luminances.
        assert_eq!(&mdcv[0..2], &8500u16.to_be_bytes(), "{ext}: Green x");
        assert_eq!(&mdcv[2..4], &39850u16.to_be_bytes(), "{ext}: Green y");
        assert_eq!(&mdcv[4..6], &6550u16.to_be_bytes(), "{ext}: Blue x");
        assert_eq!(&mdcv[6..8], &2300u16.to_be_bytes(), "{ext}: Blue y");
        assert_eq!(&mdcv[8..10], &35400u16.to_be_bytes(), "{ext}: Red x");
        assert_eq!(&mdcv[10..12], &14600u16.to_be_bytes(), "{ext}: Red y");
        assert_eq!(&mdcv[12..14], &15635u16.to_be_bytes(), "{ext}: White x");
        assert_eq!(&mdcv[14..16], &16450u16.to_be_bytes(), "{ext}: White y");
        assert_eq!(&mdcv[16..20], &10_000_000u32.to_be_bytes(), "{ext}: max luminance");
        assert_eq!(&mdcv[20..24], &50u32.to_be_bytes(), "{ext}: min luminance");

        // Verify Annex D.2.35 4-byte u16 MaxCLL / MaxFALL.
        let max_cll = u16::from_be_bytes([clli[0], clli[1]]);
        let max_fall = u16::from_be_bytes([clli[2], clli[3]]);
        assert!(
            max_cll > 200 && max_cll <= 1000,
            "{ext}: unexpected u16 MaxCLL {max_cll}"
        );
        assert!(
            max_fall > 0 && max_fall <= max_cll,
            "{ext}: unexpected u16 MaxFALL {max_fall} vs MaxCLL {max_cll}"
        );
        assert_eq!(rbsp[0], 137);
        assert_eq!(rbsp[1], 24);
        assert_eq!(rbsp[26], 144);
        assert_eq!(rbsp[27], 4);
        assert_eq!(rbsp[32], 0x80);

        // ISO BMFF containers must agree byte-for-byte between `mdcv`/`clli` boxes and SEI RBSP.
        if let Some((box_mdcv, box_clli)) = iso_boxes {
            assert_eq!(box_mdcv.as_slice(), mdcv.as_slice(), "{ext}: mdcv box vs SEI mismatch");
            assert_eq!(box_clli.as_slice(), clli.as_slice(), "{ext}: clli box vs SEI mismatch");
        }

        // All 4 containers must emit the exact same spec-compliant PREFIX_SEI_NUT NAL unit.
        if let Some(ref expected) = reference_sei_nal {
            assert_eq!(&sei_nal, expected, "{ext}: PREFIX_SEI_NUT differs from mp4 reference");
        } else {
            reference_sei_nal = Some(sei_nal);
        }

        // Round-trip through hdr_dynamic_meta to prove the full container decodes cleanly.
        let dm = cli(dir.path(), &["--hdr-dynamic-meta", out_path.to_str().unwrap()]);
        assert_eq!(dm["pictures"], json!(1), "{ext}: {dm}");
        assert_eq!(dm["source_bit_depth"], json!(10), "{ext}: {dm}");
        assert!(
            dm["max_content_light_level"].as_f64().unwrap_or(0.0) > 200.0,
            "{ext}: {dm}"
        );
    }
}

#[test]
fn tone_map_pixel_continuity_has_zero_shadow_cliff_for_bt2390_hable_and_reinhard() {
    let dir = ScratchDir::new("tonemap-continuity");
    let media_dir = ScratchDir::new("tonemap-continuity-media");

    // 256x2 16-bit smooth PQ grayscale ramp spanning 0..=65535 (0..10,000 nits).
    let w = 256usize;
    let h = 2usize;
    let ramp_path = media_dir.path().join("pq_ramp16.ppm");
    let mut ppm = format!("P6\n{w} {h}\n65535\n").into_bytes();
    for _row in 0..h {
        for x in 0..w {
            let code = ((x * 65_535) / (w - 1)) as u16;
            let be = code.to_be_bytes();
            ppm.extend_from_slice(&be);
            ppm.extend_from_slice(&be);
            ppm.extend_from_slice(&be);
        }
    }
    fs::write(&ramp_path, &ppm).unwrap();

    for op in ["bt2390", "hable", "reinhard"] {
        let out_ppm = media_dir.path().join(format!("sdr_{op}.ppm"));
        let res = cli(
            dir.path(),
            &[
                "--hdr-tone-map",
                &json!({
                    "source": ramp_path.to_str().unwrap(),
                    "output": out_ppm.to_str().unwrap(),
                    "source_peak_nits": 1000.0,
                    "target_peak_nits": 100.0,
                    "gamut": "wide",
                    "transfer": "pq",
                    "operator": op,
                    "intensity": 1.0,
                    "gamut_fit": true
                })
                .to_string(),
            ],
        );
        assert_eq!(res["operator"], json!(op), "{res}");
        assert_eq!(res["target_signal"], json!("piecewise display curve"), "{res}");
        assert_eq!(res["target_colour_space"], json!("high definition"), "{res}");
        assert_eq!(res["compute"]["accelerators_enabled"], json!(true), "{res}");

        let raw = fs::read(&out_ppm).unwrap();
        let header_end = raw
            .windows(4)
            .position(|w4| w4 == b"255\n")
            .expect("P6 255 header")
            + 4;
        let pixels = &raw[header_end..];
        assert_eq!(pixels.len(), w * h * 3);

        let row0: Vec<u8> = (0..w).map(|x| pixels[x * 3]).collect();
        assert_eq!(row0[0], 0, "{op}: black must remain 0");
        assert!(
            row0[1] <= 4,
            "{op}: near-black step 1 must not jump abruptly (got {})",
            row0[1]
        );
        let mut max_step = 0u8;
        for pair in row0.windows(2) {
            assert!(
                pair[1] >= pair[0],
                "{op}: tone-map ramp must be monotonic non-decreasing ({} -> {})",
                pair[0],
                pair[1]
            );
            max_step = max_step.max(pair[1] - pair[0]);
        }
        assert!(
            max_step <= 8,
            "{op}: tone-map ramp must have zero shadow cliff (max adjacent u8 step = {max_step})"
        );
        assert!(
            row0[255] >= 240,
            "{op}: peak highlight must reach near-white (got {})",
            row0[255]
        );
    }
}

#[test]
fn hdr_gainmap_compressed_hevc_main10_hlg_and_metadata_preservation_e2e() {
    let dir = ScratchDir::new("hevc-compressed-e2e");
    let media_dir = ScratchDir::new("hevc-compressed-e2e-media");
    let clip = bright_clip(media_dir.path());
    let clip_s = clip.to_str().unwrap().to_owned();

    // 1. Compressed 10-bit HEVC Main 10 HDR10 MKV must be far smaller than raw 10-bit PCM.
    let hdr_mkv = media_dir.path().join("compressed-hdr10.mkv");
    let gm_pq = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({
                "source": clip_s,
                "output": hdr_mkv.to_str().unwrap(),
                "source_peak_nits": 100.0,
                "target_peak_nits": 1000.0,
                "intensity": 1.0,
                "transfer": "pq",
                "curve": "scene",
                "gamut": "wide"
            })
            .to_string(),
        ],
    );
    assert_eq!(gm_pq["transfer"], json!("pq"), "{gm_pq}");
    assert_eq!(gm_pq["curve"], json!("scene"), "{gm_pq}");
    assert_eq!(gm_pq["gamut"], json!("wide"), "{gm_pq}");
    assert!(gm_pq["roll_off_knee_nits"].as_f64().unwrap_or(0.0) > 0.0, "{gm_pq}");
    let mkv_size = fs::metadata(&hdr_mkv).unwrap().len() as usize;
    // 6 frames of 64x48 = 6 * (4*3 CTUs) * 480 B = 34,560 bytes uncompressed PCM video alone.
    let raw_pcm_video_bytes = 6 * (64 / 16) * (48 / 16) * 480;
    assert!(
        mkv_size < raw_pcm_video_bytes / 2,
        "compressed 10-bit HEVC Main 10 MKV ({mkv_size} B) must beat raw PCM ({raw_pcm_video_bytes} B)"
    );

    // 2. Round-trip HDR metadata preservation & ST 2094-40 SEI generation via hdr_dynamic_meta.
    let dm = cli(dir.path(), &["--hdr-dynamic-meta", hdr_mkv.to_str().unwrap()]);
    assert_eq!(dm["incoming_hdr_metadata"]["present"], json!(true), "{dm}");
    assert_eq!(
        dm["incoming_hdr_metadata"]["mastering_display"]["max_luminance"],
        json!(1000.0),
        "{dm}"
    );
    assert_eq!(dm["st2094_40_sei_frames"], json!(6), "{dm}");
    assert!(dm["st2094_40_sei_bytes"].as_u64().unwrap_or(0) > 100, "{dm}");

    // 3. HLG 10-bit HEVC MP4 + standard-gamut option end-to-end.
    let hlg_mp4 = media_dir.path().join("compressed-hlg.mp4");
    let gm_hlg = cli(
        dir.path(),
        &[
            "--hdr-gainmap",
            &json!({
                "source": clip_s,
                "output": hlg_mp4.to_str().unwrap(),
                "source_peak_nits": 100.0,
                "target_peak_nits": 1000.0,
                "intensity": 1.0,
                "transfer": "hlg",
                "curve": "highlight",
                "gamut": "standard"
            })
            .to_string(),
        ],
    );
    assert_eq!(gm_hlg["transfer"], json!("hlg"), "{gm_hlg}");
    assert_eq!(gm_hlg["gamut"], json!("standard"), "{gm_hlg}");
    let hlg_dm = cli(dir.path(), &["--hdr-dynamic-meta", hlg_mp4.to_str().unwrap()]);
    assert_eq!(hlg_dm["pictures"], json!(6), "{hlg_dm}");
    assert_eq!(hlg_dm["source_bit_depth"], json!(10), "{hlg_dm}");
    assert_eq!(hlg_dm["incoming_hdr_metadata"]["present"], json!(true), "{hlg_dm}");
}

#[test]
fn hdr_r20_default_on_accelerator_discovery_and_cpu_override() {
    let dir = ScratchDir::new("r20-accel-e2e");
    let media_dir = ScratchDir::new("r20-accel-media");
    let clip = bright_clip(media_dir.path());
    let clip_s = clip.to_str().unwrap().to_owned();

    let default_res = cli(dir.path(), &["--hdr-dynamic-meta", &clip_s]);
    assert_eq!(default_res["compute"]["accelerator_policy"], json!("auto"), "{default_res}");
    assert_eq!(default_res["compute"]["accelerators_enabled"], json!(true), "{default_res}");
    assert!(default_res["compute"]["cpu_cores"].as_u64().unwrap_or(0) >= 1, "{default_res}");
    assert_eq!(default_res["compute"]["accelerator_probe"], json!("probed"), "{default_res}");
    let discovered = default_res["compute"]["discovered_accelerators"]
        .as_u64()
        .expect("discovered_accelerators count");
    let summary = default_res["compute"]["discovered_accelerator_summary"]
        .as_array()
        .expect("discovered_accelerator_summary array");
    assert_eq!(summary.len() as u64, discovered, "{default_res}");
    let expected_fallback = if discovered == 0 {
        "no_gpu_npu_accelerator_detected_cpu_simd_multicore_fallback"
    } else if summary
        .iter()
        .any(|s| s.as_str().is_some_and(|v| v.ends_with("(ready)")))
    {
        "gpu_npu_hdr_kernel_not_available_cpu_simd_multicore_fallback"
    } else {
        "discovered_gpu_npu_accelerator_unavailable_cpu_simd_multicore_fallback"
    };
    assert_eq!(
        default_res["compute"]["fallback_reason"],
        json!(expected_fallback),
        "{default_res}"
    );

    let cpu_res = cli(
        dir.path(),
        &["--accelerator", "cpu", "--hdr-dynamic-meta", &clip_s],
    );
    assert_eq!(cpu_res["compute"]["accelerator_policy"], json!("cpu_only"), "{cpu_res}");
    assert_eq!(cpu_res["compute"]["accelerators_enabled"], json!(false), "{cpu_res}");
    assert_eq!(cpu_res["compute"]["accelerator_probe"], json!("skipped_cpu_only"), "{cpu_res}");
    assert_eq!(cpu_res["compute"]["discovered_accelerators"], json!(0), "{cpu_res}");
    assert_eq!(
        cpu_res["compute"]["fallback_reason"],
        json!("accelerators_disabled_by_user_policy"),
        "{cpu_res}"
    );
}

#[test]
fn hdr_operations_work_over_live_mcp_acp_a2a_and_agent_card() {
    let dir = ScratchDir::new("interop-e2e");
    let media_dir = ScratchDir::new("interop-e2e-media");
    let clip = tricolor_clip(media_dir.path());
    let clip_s = clip.to_str().unwrap().to_owned();
    let server = McpServer::start(dir.path());

    let http_req = |method: &str, path: &str, body: Option<&str>| -> Value {
        let mut stream = TcpStream::connect(&server.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let payload = body.unwrap_or("");
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{payload}",
            server.addr,
            server.key.trim(),
            payload.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{method} {path}: {resp}");
        serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    // 1. A2A Agent Card discovery (/.well-known/agent-card.json)
    let card = http_req("GET", "/.well-known/agent-card.json", None);
    assert_eq!(card["protocolVersion"], json!("1.0"), "{card}");
    assert_eq!(card["endpoints"]["acp"], json!("/acp"), "{card}");
    assert_eq!(card["endpoints"]["a2a"], json!("/a2a"), "{card}");
    let skills = card["skills"].as_array().unwrap();
    for hdr_tool in ["hdr_tone_map", "hdr_gainmap", "hdr_dynamic_meta"] {
        assert!(
            skills.iter().any(|s| s["id"] == hdr_tool),
            "Agent Card missing {hdr_tool}"
        );
    }

    // 2. ACP session lifecycle + hdr_dynamic_meta execution + scoped failure isolation
    let acp_init = http_req(
        "POST",
        "/acp",
        Some(&json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).to_string()),
    );
    assert_eq!(acp_init["result"]["protocolVersion"], json!("1.0"), "{acp_init}");
    let acp_sess = http_req(
        "POST",
        "/acp",
        Some(&json!({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {}}).to_string()),
    );
    let sid = acp_sess["result"]["sessionId"].as_str().unwrap().to_owned();
    let acp_run = http_req(
        "POST",
        "/acp",
        Some(
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": sid,
                    "prompt": [{"type": "text", "text": json!({"tool": "hdr_dynamic_meta", "arguments": {"source": clip_s}}).to_string()}]
                }
            })
            .to_string(),
        ),
    );
    assert_eq!(acp_run["result"]["isError"], json!(false), "{acp_run}");
    assert_eq!(acp_run["result"]["stopReason"], json!("end_turn"), "{acp_run}");
    assert_eq!(acp_run["result"]["structuredContent"]["pictures"], json!(4), "{acp_run}");

    // Scoped failure over ACP leaves server healthy.
    let acp_err = http_req(
        "POST",
        "/acp",
        Some(
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session/prompt",
                "params": {
                    "sessionId": sid,
                    "tool": "hdr_dynamic_meta",
                    "arguments": {"source": clip_s, "display_peak_nits": -10.0}
                }
            })
            .to_string(),
        ),
    );
    assert_eq!(acp_err["result"]["isError"], json!(true), "{acp_err}");

    // 3. A2A message/send + tasks/get executing hdr_tone_map
    let a2a_out = media_dir.path().join("a2a-tonemap.mkv");
    let a2a_run = http_req(
        "POST",
        "/a2a",
        Some(
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "message/send",
                "params": {
                    "message": {
                        "role": "user",
                        "parts": [{
                            "kind": "data",
                            "data": {
                                "tool": "hdr_tone_map",
                                "arguments": {
                                    "source": clip_s,
                                    "output": a2a_out.to_str().unwrap(),
                                    "operator": "hable",
                                    "transfer": "pq"
                                }
                            }
                        }]
                    }
                }
            })
            .to_string(),
        ),
    );
    assert_eq!(a2a_run["result"]["status"]["state"], json!("completed"), "{a2a_run}");
    let task_id = a2a_run["result"]["id"].as_str().unwrap().to_owned();
    assert_eq!(
        a2a_run["result"]["artifacts"][0]["parts"][1]["data"]["operator"],
        json!("hable"),
        "{a2a_run}"
    );
    assert!(a2a_out.is_file(), "A2A hdr_tone_map wrote real MKV output");

    let a2a_get = http_req(
        "POST",
        "/a2a",
        Some(&json!({"jsonrpc": "2.0", "id": 6, "method": "tasks/get", "params": {"id": task_id}}).to_string()),
    );
    assert_eq!(a2a_get["result"]["id"], json!(task_id), "{a2a_get}");
    assert_eq!(a2a_get["result"]["status"]["state"], json!("completed"), "{a2a_get}");
}

#[test]
fn untagged_16bit_png_defaults_to_sdr_srgb_not_10000nit_pq() {
    let dir = ScratchDir::new("png16-sdr-e2e");
    let media_dir = ScratchDir::new("png16-sdr-media");
    // Build a genuine untagged 16-bit RGB PNG (IHDR + uncompressed zlib IDAT + IEND, mid-gray 0x8000).
    let w = 4u32;
    let h = 4u32;
    let mut raw = Vec::new();
    for _ in 0..h {
        raw.push(0u8); // filter None
        for _ in 0..w {
            raw.extend_from_slice(&[0x80, 0x00, 0x80, 0x00, 0x80, 0x00]);
        }
    }
    let mut zlib = vec![0x78, 0x01, 0x01];
    let len = raw.len() as u16;
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in tag.iter().chain(data.iter()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
    };
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = 2;
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    let png_path = media_dir.path().join("untagged16.png");
    fs::write(&png_path, &png).unwrap();

    // Untouched untagged 16-bit PNG mid-gray (~0.5 sRGB) must measure ~21 nits SDR, NOT ~92 nits PQ!
    let dm = cli(dir.path(), &["--hdr-dynamic-meta", png_path.to_str().unwrap()]);
    let max_cll = dm["max_content_light_level"].as_f64().unwrap_or(0.0);
    assert!(
        max_cll > 15.0 && max_cll < 30.0,
        "untagged 16-bit mid-gray PNG must decode as sRGB (~21.4 nits), not PQ (~92 nits): {dm}"
    );
}

#[test]
fn hdr_touched_contracts_use_neutral_names_digests_and_server_key() {
    use sha2::{Digest, Sha256};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "design/widgets/widget.disc-library.operations.dzv3",
        "design/widgets/widget.disc-library.hdr-tonemap.dzv3",
        "design/widgets/widget.disc-library.replay-clip.dzv3",
    ] {
        let raw = fs::read_to_string(root.join(rel)).expect("read widget declaration");
        assert!(
            !raw.to_ascii_lowercase().contains("dazzle"),
            "{rel} must not contain legacy brand tokens"
        );
        let doc: Value = serde_json::from_str(&raw).expect("parse widget JSON");
        assert_eq!(
            doc["format"],
            json!("disc-library.widget.source"),
            "{rel} must declare neutral widget format"
        );
        let declared = doc["content_digest"]
            .as_str()
            .expect("content_digest")
            .to_owned();
        let mut body = doc.clone();
        body.as_object_mut().unwrap().remove("content_digest");
        let canonical = serde_json::to_string(&body).unwrap();
        let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
        assert_eq!(declared, computed, "{rel} content_digest mismatch");
    }

    // Live --serve writes neutral server.key and never creates legacy versioned key filenames.
    let dir = ScratchDir::new("neutral-server-key");
    let _server = McpServer::start(dir.path());
    assert!(dir.path().join("server.key").is_file());
    assert!(!dir.path().join("harness-v2.key").exists());
}
