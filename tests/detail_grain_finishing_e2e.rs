//! End-to-end ownership of detail reconstruction and grain/dither finishing
//! through the command line, the served RPC surface, runtime settings and the
//! Operations Dazzle widget.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const BASELINE_CONTROLS: [&str; 38] = [
    "timeline_edl",
    "video_filters",
    "capture_playbooks",
    "multicam_sync",
    "studio_audio_mixer",
    "hotkey_macros",
    "proxy_smartrender",
    "time_remap",
    "keyframe_motion",
    "interchange_atoms",
    "media_organizer",
    "scene_transitions",
    "mixer_widgets",
    "capture_studio_widgets",
    "hw_encoder_tuning",
    "workload_scheduler",
    "accel_kernels",
    "codec_widgets",
    "motion_graphics",
    "audio_restoration",
    "dvd_nav",
    "replay_save",
    "crash_safe_recover",
    "capture_start",
    "capture_stop",
    "scene_new",
    "scene_switch",
    "source_switch",
    "audio_mute",
    "audio_gain",
    "studio_status",
    "transport_srt",
    "drive_health",
    "drive_watch",
    "disc_identify",
    "render_queue",
    "network_delivery",
    "memory_budget",
];

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("the clock is after the epoch")
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("bloat/tmp/detail-grain-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).expect("the scratch directory is created");
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).expect("the settings enable MCP");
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

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(s: &Scratch, args: &[String]) -> Output {
    Command::new(binary())
        .args(args)
        .env("DISC_LIBRARY_DATA", &s.0)
        .output()
        .expect("the binary runs")
}

fn cli_json(s: &Scratch, args: &[String]) -> Value {
    let output = run_cli(s, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

fn operation(s: &Scratch, name: &str, request: Value) -> Value {
    let flag = format!("--{}", name.replace('_', "-"));
    cli_json(s, &[flag, request.to_string()])
}

fn ppm_bytes(width: u16, height: u16, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut data = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 40) & 0x3) as i32 - 1;
            let r = (40 + i32::from(x) * 4 + noise).clamp(0, 255) as u8;
            let g = (60 + i32::from(y) * 6 + noise).clamp(0, 255) as u8;
            let b = (100 + i32::from(x + y) * 2 + noise).clamp(0, 255) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(&data);
    bytes
}

fn write_ppm_pair(s: &Scratch) -> (PathBuf, PathBuf) {
    let first = s.path("copy-a.ppm");
    let second = s.path("copy-b.ppm");
    fs::write(&first, ppm_bytes(32, 16, 11)).expect("the first PPM is written");
    fs::write(&second, ppm_bytes(32, 16, 29)).expect("the second PPM is written");
    (first, second)
}

fn sample_count(bytes: &[u8]) -> u32 {
    fn scan(bytes: &[u8]) -> u32 {
        let mut offset = 0;
        let mut samples = 0;
        while offset + 8 <= bytes.len() {
            let size = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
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
    scan(bytes)
}

fn assert_mp4(path: &Path, frames: u32) {
    let bytes = fs::read(path).expect("the MP4 is readable");
    assert!(bytes.len() > 100, "{} is too small for an MP4", path.display());
    assert!(bytes.windows(4).any(|w| w == b"ftyp"), "{} has no ftyp", path.display());
    assert!(bytes.windows(4).any(|w| w == b"mdat"), "{} has no mdat", path.display());
    assert!(
        sample_count(&bytes) >= frames,
        "{} indexes {} samples for {frames} frames",
        path.display(),
        sample_count(&bytes)
    );
}

fn assert_mov(path: &Path) {
    let bytes = fs::read(path).expect("the MOV is readable");
    assert!(bytes.len() > 100, "{} is too small for a MOV", path.display());
    assert!(bytes.windows(4).any(|w| w == b"ftyp"), "{} has no ftyp", path.display());
    assert!(bytes.windows(4).any(|w| w == b"qt  "), "{} is not QuickTime", path.display());
    assert!(bytes.windows(4).any(|w| w == b"moov"), "{} has no moov", path.display());
}

fn assert_mkv(path: &Path) {
    let bytes = fs::read(path).expect("the MKV is readable");
    assert!(bytes.len() > 100, "{} is too small for an MKV", path.display());
    assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3], "{} has no EBML header", path.display());
    assert!(
        bytes.windows(8).any(|w| w == b"matroska"),
        "{} has no Matroska document type",
        path.display()
    );
}

fn assert_png(path: &Path, width: u32, height: u32) {
    let bytes = fs::read(path).expect("the PNG is readable");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{} has no PNG signature", path.display());
    assert_eq!(&bytes[12..16], b"IHDR", "{} has no IHDR", path.display());
    assert_eq!(
        u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        width,
        "{} has the wrong width",
        path.display()
    );
    assert_eq!(
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
        height,
        "{} has the wrong height",
        path.display()
    );
}

fn assert_ppm(path: &Path, width: u32, height: u32) -> Vec<u8> {
    let bytes = fs::read(path).expect("the PPM is readable");
    let header = format!("P6\n{width} {height}\n255\n").into_bytes();
    assert!(bytes.starts_with(&header), "{} has no PPM header", path.display());
    let pixels = &bytes[header.len()..];
    assert_eq!(
        pixels.len(),
        width as usize * height as usize * 3,
        "{} carries the wrong pixel count",
        path.display()
    );
    pixels.to_vec()
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(s: &Scratch) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &s.0)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut address = String::new();
        BufReader::new(child.stdout.take().expect("the server prints its address"))
            .read_line(&mut address)
            .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key = fs::read_to_string(s.path("harness-v2.key")).expect("the harness key exists");
        Self { child, port, key }
    }

    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply");
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn detail_grain_finishing_writes_every_native_container_from_real_inputs() {
    let s = Scratch::new();
    let (first, second) = write_ppm_pair(&s);

    for extension in ["mp4", "mov", "mkv", "png", "ppm"] {
        let output = s.path(&format!("still.{extension}"));
        let request = json!({
            "source": first,
            "copies": [second],
            "output": output,
            "workers": 1,
        });
        let answer = operation(&s, "detail_grain_finishing", request);
        assert_eq!(answer["format"], extension);
        assert_eq!(answer["container"], extension);
        assert_eq!(answer["width"], 32);
        assert_eq!(answer["height"], 16);
        assert_eq!(answer["frames"], 1);
        assert_eq!(answer["copies"], 2);
        assert_eq!(answer["detail_reconstruction"]["frames"], 1);
        assert_eq!(answer["detail_reconstruction"]["copies"], 2);
        assert!(answer["detail_reconstruction"]["changed_pixels"].as_u64().unwrap() > 0);
        assert!(answer["grain_dither"]["changed_luma_samples"].as_u64().unwrap() > 0);
        match extension {
            "mp4" => assert_mp4(&output, 1),
            "mov" => assert_mov(&output),
            "mkv" => assert_mkv(&output),
            "png" => assert_png(&output, 32, 16),
            "ppm" => {
                let pixels = assert_ppm(&output, 32, 16);
                let source = &fs::read(&first).unwrap()[format!("P6\n32 16\n255\n").len()..];
                assert_ne!(pixels, source, "grain and dither must touch the picture");
            }
            _ => unreachable!(),
        }
    }

    let clip_a = s.path("clip-a.m2v");
    let clip_b = s.path("clip-b.m2v");
    for (path, luma) in [(&clip_a, 90u8), (&clip_b, 110u8)] {
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 2,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        });
        assert!(bytes.len() > 100);
        fs::write(path, bytes).unwrap();
    }
    for extension in ["mp4", "mov", "mkv"] {
        let output = s.path(&format!("motion.{extension}"));
        let answer = operation(
            &s,
            "detail_grain_finishing",
            json!({
                "source": clip_a,
                "copies": [clip_b],
                "output": output,
                "workers": 1,
                "block_size": 16,
                "search_radius": 1,
            }),
        );
        assert_eq!(answer["format"], extension);
        assert_eq!(answer["frames"], 2);
        assert_eq!(answer["width"], 64);
        assert_eq!(answer["height"], 32);
        match extension {
            "mp4" => assert_mp4(&output, 2),
            "mov" => assert_mov(&output),
            "mkv" => assert_mkv(&output),
            _ => unreachable!(),
        }
    }

    let png_from_motion = s.path("motion.png");
    let failed = run_cli(
        &s,
        &[
            "--detail-grain-finishing".to_string(),
            json!({
                "source": clip_a,
                "copies": [clip_b],
                "output": png_from_motion,
                "workers": 1,
            })
            .to_string(),
        ],
    );
    assert!(!failed.status.success());
    assert!(!png_from_motion.exists(), "a refused still write must leave no file");
}

#[test]
fn copies_drive_reconstruction_and_runtime_settings_reach_the_finishing_chain() {
    let s = Scratch::new();
    let (first, second) = write_ppm_pair(&s);

    let base_request = |output: &Path, copies: Value, grain: Option<f64>| {
        let mut request = json!({
            "source": first,
            "copies": copies,
            "output": output,
            "workers": 1,
            "deband_iterations": 1,
            "deband_strength": 0.0,
            "grain_chroma_scale": 0.0,
            "dither_matrix_side": 2,
        });
        if let Some(amplitude) = grain {
            request["grain_amplitude"] = json!(amplitude);
        }
        request
    };

    let same = s.path("same.ppm");
    let same_answer = operation(
        &s,
        "detail_grain_finishing",
        base_request(&same, json!([first]), Some(0.0)),
    );
    let different = s.path("different.ppm");
    let different_answer = operation(
        &s,
        "detail_grain_finishing",
        base_request(&different, json!([second]), Some(0.0)),
    );
    assert_eq!(same_answer["detail_reconstruction"]["changed_pixels"], 0);
    assert!(
        different_answer["detail_reconstruction"]["changed_pixels"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        fs::read(&same).unwrap() != fs::read(&different).unwrap(),
        "the reconstruction copies must change the output"
    );

    let set = cli_json(
        &s,
        &[
            "--settings-set".to_string(),
            "grain_dither.grain_amplitude=8.0".to_string(),
        ],
    );
    assert_eq!(set["key"], "grain_dither.grain_amplitude");
    let get = cli_json(
        &s,
        &[
            "--settings-get".to_string(),
            "grain_dither.grain_amplitude".to_string(),
        ],
    );
    assert_eq!(get["value"], 8.0);
    let detail_get = cli_json(
        &s,
        &[
            "--settings-get".to_string(),
            "detail_reconstruct.block_size".to_string(),
        ],
    );
    assert_eq!(detail_get["value"], 16);

    let saved = s.path("saved.ppm");
    let saved_answer = operation(&s, "detail_grain_finishing", base_request(&saved, json!([second]), None));
    assert_eq!(saved_answer["grain_dither"]["grain_amplitude"], 8.0);
    assert!(
        fs::read(&same).unwrap() != fs::read(&saved).unwrap(),
        "the saved grain amplitude must change the picture"
    );

    let single = s.path("single.mp4");
    let failed = run_cli(
        &s,
        &[
            "--detail-grain-finishing".to_string(),
            json!({"source": first, "output": single, "workers": 1}).to_string(),
        ],
    );
    assert!(!failed.status.success());
    assert!(!single.exists(), "a refused reconstruction must leave no file");
}

#[test]
fn rpc_serve_exposes_the_operation_and_rejects_unsupported_formats() {
    let s = Scratch::new();
    let (first, second) = write_ppm_pair(&s);
    let server = Serve::start(&s);

    let listed = server.call("tools/list", json!({}));
    assert!(
        listed["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|tool| tool["name"] == "detail_grain_finishing"),
        "{listed}"
    );

    let output = s.path("rpc.mp4");
    let result = server.call(
        "tools/call",
        json!({
            "name": "detail_grain_finishing",
            "arguments": {
                "input": json!({
                    "source": first,
                    "copies": [second],
                    "output": output,
                    "workers": 1,
                })
                .to_string()
            }
        }),
    );
    assert_eq!(result["isError"], false, "{result}");
    assert_eq!(result["structuredContent"]["format"], "mp4");
    assert_mp4(&output, 1);

    let bad = s.path("rpc.avi");
    let rejected = server.call(
        "tools/call",
        json!({
            "name": "detail_grain_finishing",
            "arguments": {
                "input": json!({
                    "source": first,
                    "copies": [second],
                    "output": bad,
                    "workers": 1,
                })
                .to_string()
            }
        }),
    );
    assert_eq!(rejected["isError"], true, "{rejected}");
    assert!(!bad.exists(), "the RPC refusal must leave no file");
}

#[test]
fn operations_widget_keeps_every_control_and_matches_its_canonical_digest() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let controls = widget["controls"].as_object().expect("the controls are an object");
    for name in BASELINE_CONTROLS {
        assert!(controls.contains_key(name), "the existing control {name} was removed");
    }
    let entry = controls
        .get("detail_grain_finishing")
        .expect("the new operation is selectable in the Operations widget");
    let fields: Vec<&str> = entry["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    for required in [
        "source:path",
        "output:path",
        "copies:list:source.path",
        "grain_amplitude:float",
        "dither_matrix_side:uint",
        "block_size:uint",
    ] {
        assert!(fields.contains(&required), "missing field {required}");
    }
    assert_eq!(controls.len(), BASELINE_CONTROLS.len() + 1);

    let declared = widget["content_digest"].as_str().expect("content_digest");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}
