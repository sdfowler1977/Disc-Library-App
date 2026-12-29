//! End-to-end coverage of the Universal Auto Stream Capture & Shared Automation.
//!
//! The sources are real files the product's own encoders author - a
//! letterboxed MP4 with black bars on all four sides around a bright gradient
//! picture with a moving box - plus, for the live leg, the real desktop.
//! Every leg runs the shipped binary over the CLI and the `--serve` MCP
//! interface: no mocks, no program outside the package. The legs prove each
//! requirement: service-agnostic capture, automatic screen/window/region
//! grabbing with multi-monitor support, black-bar detection and cropping with
//! zero residual on all four sides, upscaling at the broadcast minimum standard
//! under every resource profile, the shared automation in both modes, and the
//! complete wiring into CLI, bridge/RPC/MCP, the settings registry, and the
//! native UI widget declaration.

use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use disc_library::media_pipeline::mp4::Mp4Writer;
use disc_library::media_pipeline::profile::Colour;
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};

fn host_cpu_cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

fn expected_standard_workers(cores: usize) -> usize {
    if cores <= 1 {
        1
    } else {
        (cores / 2).max(2).min(cores)
    }
}
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join("universal-auto-capture-e2e")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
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

fn cli_text(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn plan_request(source: &Path) -> Value {
    json!({"action": "plan", "source": source.to_string_lossy()})
}

fn run_plan(dir: &Path, source: &Path) -> Value {
    let request = plan_request(source);
    cli(dir, &["--universal-auto-capture", &request.to_string()])
}

/// Author a real letterboxed MP4 with the product's own encoders: black bars
/// on all four sides around a bright gradient picture with a moving box, so
/// the bar detector has bars on every side to find and the shared automation
/// has motion to see. The geometry is 320x240 with 24-pixel bars, leaving a
/// 272x192 picture - small enough that the plan must upscale it, large enough
/// that the bars survive the encoder.
fn letterboxed_source(dir: &Path, name: &str) -> PathBuf {
    const W: usize = 320;
    const H: usize = 240;
    const BARS: usize = 24;
    const FRAMES: usize = 12;
    const FPS: u32 = 30;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let mut planes = Vec::new();
    for frame in 0..FRAMES {
        let mut y = vec![0u8; W * H];
        let mut u = vec![128u8; W * H / 4];
        let mut v = vec![128u8; W * H / 4];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                y[row * W + col] = (120 + col * 255 / cw) as u8;
            }
        }
        for cy in BARS / 2..BARS / 2 + ch / 2 {
            for cx in BARS / 2..BARS / 2 + cw / 2 {
                u[cy * (W / 2) + cx] = 100;
                v[cy * (W / 2) + cx] = 160;
            }
        }
        // A moving box gives the automation motion to measure.
        let bw = 48usize;
        let bh = 32usize;
        let bx = BARS + (frame * 12) % (cw - bw);
        let by = BARS + (frame * 8) % (ch - bh);
        for row in by..by + bh {
            for col in bx..bx + bw {
                y[row * W + col] = if ((col + row + frame) / 4) % 2 == 0 {
                    250
                } else {
                    60
                };
            }
        }
        planes.push((y, u, v));
    }

    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let frame_us = 1_000_000 / u64::from(FPS);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 18 },
        keyframe_interval: 6,
        use_cabac: false,
        ..H264EncoderConfig::new(W, H, FPS, 4_000)
    };
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut coded = Vec::new();
    for (index, (y, u, v)) in planes.iter().enumerate() {
        coded.extend(encoder.encode_picture(&topo, y, u, v, index as u64 * frame_us, index == 0));
    }
    coded.extend(encoder.flush_pictures(&topo));
    assert_eq!(
        coded.len(),
        FRAMES,
        "the source encoder must emit every frame"
    );

    let path = dir.join(name);
    let mut writer = Mp4Writer::create(&path, W as u32, H as u32, FPS, &MediaTags::default(), &[])
        .expect("create Mp4Writer");
    writer.set_video_config(encoder.avcc_record());
    for (decode_index, (coded_frame, _receipt)) in coded.iter().enumerate() {
        let display = ((coded_frame.pts_us + frame_us / 2) / frame_us) as i32;
        writer
            .write_video_sample_at(
                &coded_frame.avcc_sample,
                coded_frame.keyframe,
                display - decode_index as i32,
            )
            .expect("write video sample");
    }
    writer.finish().expect("finish the source MP4");
    path
}

/// The `--serve` MCP surface of one scratch home, driven over JSON-RPC.
struct Serve {
    child: Child,
    address: String,
    key: String,
}

impl Serve {
    fn start(data: PathBuf) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        // The MCP door is a saved setting: the served surface refuses to
        // listen until line 10 of the 16-line settings file turns it on.
        let settings =
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(data.join("settings"), settings).expect("the settings file is written");
        let mut child = process(&data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let address = loop {
            line.clear();
            let read = reader.read_line(&mut line).unwrap();
            if read > 0 && line.contains("127.0.0.1") {
                break line
                    .split_whitespace()
                    .find(|part| part.contains("127.0.0.1"))
                    .unwrap()
                    .to_string();
            }
            assert!(
                Instant::now() < deadline,
                "server did not announce its address"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(10);
        let key = loop {
            if let Ok(key) = fs::read_to_string(&key_path) {
                if !key.trim().is_empty() {
                    break key.trim().to_string();
                }
            }
            assert!(
                Instant::now() < deadline,
                "server did not write its bearer key"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let address = address
            .trim_end_matches("/mcp")
            .trim_end_matches('/')
            .to_string();
        Serve {
            child,
            address,
            key,
        }
    }

    fn post(&self, body: &Value) -> (u16, Vec<u8>) {
        let host = self
            .address
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.key,
            payload.len()
        );
        let mut stream = TcpStream::connect(host).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("an HTTP response has headers");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, raw[split + 4..].to_vec())
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
        let (status, bytes) = self.post(&body);
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        serde_json::from_slice(&bytes).unwrap()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(
            reply.get("error").is_none(),
            "transport error for {name}: {reply}"
        );
        reply["result"].clone()
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], json!(false), "{name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Requirement 3 and 4: the plan measures the bars on every side of the real
/// letterboxed source and plans the broadcast-floor upscaling, never the native
/// 192-pixel height.
#[test]
fn the_plan_measures_bars_on_every_side_and_plans_the_broadcast_floor() {
    let scratch = Scratch::new("plan");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let receipt = run_plan(&scratch.dir, &source);

    assert_eq!(receipt["operation"], json!("universal_auto_capture"));
    assert_eq!(receipt["action"], json!("plan"));
    // Requirement 1: the operation is service-agnostic by construction.
    assert_eq!(receipt["service_agnostic"], json!(true));

    let bars = &receipt["bars"]["median"];
    assert_eq!(bars["top"], json!(24), "the top bar must measure 24");
    assert_eq!(bars["bottom"], json!(24), "the bottom bar must measure 24");
    assert_eq!(bars["left"], json!(24), "the left bar must measure 24");
    assert_eq!(bars["right"], json!(24), "the right bar must measure 24");
    assert_eq!(receipt["bars"]["measured_frames"], json!(8));
    // The content rectangle is what the bars leave.
    let content = &receipt["bars"]["content"];
    assert_eq!(content["x"], json!(24));
    assert_eq!(content["y"], json!(24));
    assert_eq!(content["width"], json!(272));
    assert_eq!(content["height"], json!(192));

    let plan = &receipt["output"];
    assert_eq!(plan["timing"], json!("cfr"));
    assert_eq!(plan["container"], json!("mp4"));
    assert_eq!(plan["codec"], json!("h264"));
    assert_eq!(plan["rate_control"], json!("cbr"));
    assert_eq!(plan["fps"], json!(30));
    // The 192-pixel-tall picture is upscaled to the 720p floor, never left
    // native, and the width follows the aspect, even as every encoder plane
    // requires.
    assert_eq!(plan["content_width"], json!(272));
    assert_eq!(plan["content_height"], json!(192));
    assert_eq!(plan["height"], json!(720));
    assert_eq!(plan["width"], json!(1020));
    assert!(plan["scale"].as_f64().unwrap() > 1.0);
    // The broadcast minimum standard for 720p30: the ladder's 4500 kbps floor.
    assert_eq!(plan["bitrate_kbps"], json!(4500));
    assert_eq!(plan["keyframe_interval_seconds"], json!(2));
    // Requirement 4: the Standard profile envelope derives bounded multicore
    // workers from host CPU topology (R4/R16), never hardcoded single-core on
    // a multicore host.
    let cores = host_cpu_cores();
    let std_workers = expected_standard_workers(cores);
    assert_eq!(plan["resource_profile"], json!("standard"));
    assert_eq!(plan["cpu_cores"], json!(cores));
    assert_eq!(plan["workers"], json!(std_workers));
    assert_eq!(plan["queue_depth"], json!((std_workers * 2).max(4)));
    assert_eq!(plan["queue_uncapped"], json!(false));
    assert_eq!(plan["memory_uncapped"], json!(false));
    assert_eq!(plan["lookahead"], json!(0));
    assert_eq!(plan["auto_upscale"], json!(true));
    assert_eq!(plan["upscaled"], json!(true));
    assert_eq!(plan["bitrate_overridden"], json!(false));

    // The automation block is shared and fully on in Standard Auto.
    let automation = &receipt["automation"];
    assert_eq!(automation["shared"], json!(true));
    assert_eq!(automation["mode"], json!("standard_auto"));
    assert_eq!(automation["auto_start"], json!(true));
    assert_eq!(automation["auto_stop"], json!(true));
    assert_eq!(automation["auto_crop"], json!(true));
    assert_eq!(automation["auto_upscale"], json!(true));
    assert_eq!(automation["manual_crop"], json!(false));
}

/// Requirement 3 and 4, end to end: the capture writes one edit-ready
/// MP4 with the bars cropped to zero residual and the picture upscaled, and a
/// second pass over the written file finds no bar left at all.
#[test]
fn the_capture_writes_a_cropped_upscaled_mp4_and_leaves_zero_residual_bars() {
    let scratch = Scratch::new("capture");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let output = scratch.dir.join("capture.mp4");
    let request = json!({
        "action": "capture",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "max_frames": 20,
    });
    let receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &request.to_string()],
    );

    assert_eq!(receipt["action"], json!("capture"));
    assert!(output.is_file(), "the capture must write its output");
    let head = fs::read(&output).unwrap();
    assert!(head.len() > 8, "the output is not empty");
    assert_eq!(&head[4..8], b"ftyp", "the output is a real MP4");
    assert_eq!(receipt["container"], json!("mp4"));
    assert_eq!(receipt["timing"], json!("cfr"));
    assert_eq!(receipt["bytes"], json!(head.len() as u64));

    // The automation started on the content streak and stopped when the
    // source ran out; every recorded frame is in the file.
    assert_eq!(receipt["automation"]["started"], json!(true));
    let events = receipt["automation"]["events"].as_array().unwrap();
    assert_eq!(events[0]["event"], json!("started"));
    assert_eq!(events.last().unwrap()["event"], json!("stopped"));
    assert_eq!(events.last().unwrap()["cause"], json!("playback_ended"));
    // Four frames of the content streak start the recording; the source has
    // twelve frames, so eight frames plus the start frame are recorded.
    assert_eq!(receipt["frames"], json!(9));
    assert_eq!(receipt["automation"]["frames_recorded"], json!(9));
    assert_eq!(receipt["duration_ms"], json!(8 * 33));

    // The first crop saw the bars on every side.
    let first_crop = &receipt["bars"]["first_crop"];
    assert_eq!(first_crop["manual"], json!(false));
    let insets = &first_crop["insets"];
    assert_eq!(insets["top"], json!(24));
    assert_eq!(insets["bottom"], json!(24));
    assert_eq!(insets["left"], json!(24));
    assert_eq!(insets["right"], json!(24));
    assert_eq!(first_crop["content"]["width"], json!(272));
    assert_eq!(first_crop["content"]["height"], json!(192));
    assert_eq!(receipt["bars"]["cropped_frames"], json!(9));

    // Zero residual: planning the written file finds no bar at all, on any
    // side, because the crop cut every bar the first pass saw.
    let recheck = run_plan(&scratch.dir, &output);
    let bars = &recheck["bars"]["median"];
    assert_eq!(bars["top"], json!(0));
    assert_eq!(bars["bottom"], json!(0));
    assert_eq!(bars["left"], json!(0));
    assert_eq!(bars["right"], json!(0));
    assert_eq!(recheck["bars"]["content"]["width"], json!(1020));
    assert_eq!(recheck["bars"]["content"]["height"], json!(720));
}

/// Requirement 4: the resource profiles shape the plan envelope from host
/// CPU topology - bounded multicore Standard, full-core Performance, and
/// uncapped YOLO - while the picture and bitrate floor stay put.
#[test]
fn the_resource_profiles_shape_the_plan_envelope() {
    let scratch = Scratch::new("profiles");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let source_text = source.to_string_lossy().to_string();
    let cores = host_cpu_cores();
    let std_workers = expected_standard_workers(cores);

    for (profile, workers, queue_depth, queue_uncapped, memory_uncapped, lookahead) in [
        (
            "standard",
            std_workers,
            (std_workers * 2).max(4),
            false,
            false,
            0usize,
        ),
        ("performance", cores, (cores * 4).max(8), false, false, 8),
        ("yolo", cores, 0, true, true, 24),
    ] {
        let request = json!({
            "action": "plan",
            "source": source_text,
            "resource_profile": profile,
        });
        let receipt = cli(
            &scratch.dir,
            &["--universal-auto-capture", &request.to_string()],
        );
        let plan = &receipt["output"];
        assert_eq!(plan["resource_profile"], json!(profile));
        assert_eq!(plan["cpu_cores"], json!(cores));
        assert_eq!(plan["workers"], json!(workers));
        assert_eq!(plan["queue_depth"], json!(queue_depth));
        assert_eq!(plan["queue_uncapped"], json!(queue_uncapped));
        assert_eq!(plan["memory_uncapped"], json!(memory_uncapped));
        assert_eq!(plan["lookahead"], json!(lookahead));
        // The picture and the floor do not move with the profile.
        assert_eq!(plan["height"], json!(720));
        assert_eq!(plan["bitrate_kbps"], json!(4500));
    }
}

/// Requirement 5: Professional adds the manual crop on top of the shared
/// automation - the manual crop wins over the automatic one, and the
/// automation still starts, records, and stops by itself.
#[test]
fn professional_mode_applies_the_manual_crop_and_keeps_the_automation_shared() {
    let scratch = Scratch::new("professional");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let output = scratch.dir.join("professional.mp4");
    let request = json!({
        "action": "capture",
        "mode": "professional",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "max_frames": 20,
        "crop_top": 10,
        "crop_bottom": 10,
        "crop_left": 10,
        "crop_right": 10,
    });
    let receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &request.to_string()],
    );

    assert_eq!(receipt["mode"], json!("professional"));
    assert!(output.is_file());
    let first_crop = &receipt["bars"]["first_crop"];
    assert_eq!(first_crop["manual"], json!(true));
    let insets = &first_crop["insets"];
    assert_eq!(insets["top"], json!(10));
    assert_eq!(insets["bottom"], json!(10));
    assert_eq!(insets["left"], json!(10));
    assert_eq!(insets["right"], json!(10));
    // The automation is still the same shared machine in Professional.
    let automation = &receipt["automation"];
    assert_eq!(automation["shared"], json!(true));
    assert_eq!(automation["mode"], json!("professional"));
    assert_eq!(automation["started"], json!(true));
    let events = automation["events"].as_array().unwrap();
    assert_eq!(events[0]["event"], json!("started"));
    assert_eq!(receipt["frames"], json!(9));
}

/// Requirement 5: with the auto start off, the capture request itself is the
/// operator's start - the manual start is the only start that policy ever
/// sees, every frame is recorded from the first picture, and the request's
/// own limit stops the recording by the operator's hand.
#[test]
fn auto_start_off_records_every_frame_from_the_manual_start() {
    let scratch = Scratch::new("manual-start");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let output = scratch.dir.join("manual-start.mp4");
    let request = json!({
        "action": "capture",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "auto_start": false,
        "max_frames": 12,
    });
    let receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &request.to_string()],
    );

    assert!(output.is_file());
    assert_eq!(receipt["frames"], json!(12));
    let automation = &receipt["automation"];
    assert_eq!(automation["auto_start"], json!(false));
    assert_eq!(automation["started"], json!(true));
    assert_eq!(automation["frames_recorded"], json!(12));
    let events = automation["events"].as_array().unwrap();
    assert_eq!(events[0]["event"], json!("started"));
    assert_eq!(events[0]["pts_ms"], json!(0));
    assert_eq!(events.last().unwrap()["event"], json!("stopped"));
    // The request's own limit ended the recording: the operator stopped it.
    assert_eq!(events.last().unwrap()["cause"], json!("manual"));
}

/// Requirement 6: the settings registry carries the seven automation
/// descriptors with their defaults, and an operator change persists across
/// processes and reaches the operation.
#[test]
fn the_settings_registry_carries_the_defaults_and_accepts_an_operator_change() {
    let scratch = Scratch::new("settings");

    let described = cli(&scratch.dir, &["--settings-describe"]);
    let rows = described.as_array().expect("describe is an array");
    for (key, default) in [
        ("cap.universal_auto.auto_start", json!(true)),
        ("cap.universal_auto.auto_stop", json!(true)),
        ("cap.universal_auto.auto_crop", json!(true)),
        ("cap.universal_auto.auto_upscale", json!(true)),
        ("cap.universal_auto.black_luma", json!(25)),
        ("cap.universal_auto.min_area_fraction", json!(0.1)),
        ("cap.universal_auto.resource_profile", json!("standard")),
        ("cap.universal_auto.workers", json!(0)),
        ("cap.universal_auto.queue_depth", json!(0)),
        ("cap.universal_auto.lookahead", json!(-1)),
        ("cap.universal_auto.stop_after_seconds", json!(0)),
        ("cap.universal_auto.duration_seconds", json!(0)),
    ] {
        let row = rows
            .iter()
            .find(|row| row["key"] == json!(key))
            .unwrap_or_else(|| panic!("{key} is missing from the registry"));
        assert_eq!(row["default"], default, "{key} default");
        assert_eq!(row["value"], default, "{key} value");
        assert_eq!(row["visible"], json!(true), "{key} visibility");
    }

    let before = cli(
        &scratch.dir,
        &["--settings-get", "cap.universal_auto.auto_start"],
    );
    assert_eq!(before["value"], json!(true));

    // An operator change persists and the next process reads it back.
    let set = cli(
        &scratch.dir,
        &["--settings-set", "cap.universal_auto.black_luma=30"],
    );
    assert_eq!(set["key"], json!("cap.universal_auto.black_luma"));
    assert_eq!(set["value"], json!(30));
    let after = cli(
        &scratch.dir,
        &["--settings-get", "cap.universal_auto.black_luma"],
    );
    assert_eq!(after["value"], json!(30));
    assert!(scratch.dir.join("studio.json").is_file());

    // The saved setting reaches the operation: a plan that stays silent
    // about the profile runs under the operator's saved profile, and an
    // explicit request field still wins over it.
    let set = cli(
        &scratch.dir,
        &["--settings-set", "cap.universal_auto.resource_profile=yolo"],
    );
    assert_eq!(set["value"], json!("yolo"));
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let request = json!({"action": "plan", "source": source.to_string_lossy()});
    let receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &request.to_string()],
    );
    let cores = host_cpu_cores();
    let std_workers = expected_standard_workers(cores);
    assert_eq!(
        receipt["output"]["resource_profile"],
        json!("yolo"),
        "the silent plan runs under the saved profile"
    );
    assert_eq!(receipt["output"]["workers"], json!(cores));
    assert_eq!(receipt["output"]["queue_uncapped"], json!(true));

    let request = json!({
        "action": "plan",
        "source": source.to_string_lossy(),
        "resource_profile": "standard",
    });
    let receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &request.to_string()],
    );
    assert_eq!(
        receipt["output"]["resource_profile"],
        json!("standard"),
        "the request field wins over the saved setting"
    );
    assert_eq!(receipt["output"]["workers"], json!(std_workers));
}

/// Requirement 6: the CLI publishes the operation flag, and the operation's
/// own defaults stay empty so the registry, not the catalog, owns the values.
#[test]
fn the_cli_publishes_the_flag_and_the_catalog_entry_is_complete() {
    let scratch = Scratch::new("cli");
    let help = cli_text(&scratch.dir, &["--help"]);
    assert!(
        help.contains("--universal-auto-capture"),
        "the help must publish the operation flag: {help}"
    );

    // An unknown field is refused by name, on every action.
    let bad = process(&scratch.dir)
        .args([
            "--universal-auto-capture",
            r#"{"action":"plan","nonsense":true}"#,
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "an unknown field must be refused");
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("nonsense"),
        "the refusal names the field: {stderr}"
    );

    // The catalog entry: the operation is registered with its full field
    // description and empty defaults.
    let entry = disc_library::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "universal_auto_capture")
        .expect("universal_auto_capture is a registered operation");
    assert!(entry.1.contains("Universal auto capture"));
    assert!(entry.1.contains("resource_profile"));
    assert!(entry.1.contains("min_area_fraction"));
    assert_eq!(entry.2, "{}");
}

/// Requirement 6: the MCP surface lists the typed tool - the action enum and
/// the field types come from the widget declaration - and drives a real plan.
#[test]
fn the_mcp_surface_lists_the_typed_tool_and_drives_a_real_plan() {
    let scratch = Scratch::new("mcp");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let server = Serve::start(scratch.dir.clone());

    let listed = server.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("universal_auto_capture"))
        .expect("universal_auto_capture is listed as a tool");
    let props = tool["inputSchema"]["properties"]
        .as_object()
        .expect("properties");
    assert!(
        props.contains_key("input"),
        "the tool accepts the input envelope"
    );
    assert_eq!(
        props["action"]["enum"],
        json!(["plan", "capture"]),
        "the action enum comes from the widget declaration"
    );
    assert_eq!(
        props["resource_profile"]["enum"],
        json!(["standard", "performance", "yolo"]),
        "the profile choice comes from the widget declaration"
    );
    assert_eq!(props["auto_start"]["type"], json!("boolean"));
    assert_eq!(props["fps"]["type"], json!("integer"));
    assert_eq!(props["min_area_fraction"]["type"], json!("number"));

    // A real plan over MCP: the receipt matches the CLI receipt.
    let receipt = server.ok(
        "universal_auto_capture",
        json!({"input": {"action": "plan", "source": source.to_string_lossy()}}),
    );
    assert_eq!(receipt["operation"], json!("universal_auto_capture"));
    assert_eq!(receipt["action"], json!("plan"));
    assert_eq!(receipt["bars"]["median"]["top"], json!(24));
    assert_eq!(receipt["output"]["height"], json!(720));

    // A real capture over MCP writes the file too.
    let output = scratch.dir.join("mcp-capture.mp4");
    let receipt = server.ok(
        "universal_auto_capture",
        json!({
            "input": {
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "max_frames": 20,
            }
        }),
    );
    assert_eq!(receipt["action"], json!("capture"));
    assert!(output.is_file());
    assert_eq!(receipt["frames"], json!(9));
}

/// Requirement 6: the native UI widget declaration carries the typed control
/// for the operation, with the same actions and fields the engine allowlists,
/// and its content digest still covers the whole document.
#[test]
fn the_widget_declaration_carries_the_typed_control() {
    let document: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .expect("the operations widget declaration parses");
    let control = document["controls"]["universal_auto_capture"]
        .as_object()
        .expect("the operations widget carries the universal_auto_capture control");
    assert_eq!(control["label"], json!("Universal auto capture"));
    assert_eq!(control["actions"], json!(["plan", "capture"]));

    let fields = control["fields"]
        .as_array()
        .expect("the control has fields");
    let field_names: Vec<&str> = fields
        .iter()
        .filter_map(|field| field.as_str())
        .map(|field| field.split(':').next().unwrap_or_default())
        .collect();
    // Every engine field is declared, and the declaration matches the
    // engine's per-action allowlists.
    for field in [
        "mode",
        "source",
        "monitor",
        "window",
        "region",
        "fps",
        "output_height",
        "bitrate_kbps",
        "codec",
        "container",
        "rate_control",
        "keyframe_interval_seconds",
        "audio_bitrate_kbps",
        "resource_profile",
        "accelerators",
        "workers",
        "queue_depth",
        "lookahead",
        "black_luma",
        "min_area_fraction",
        "motion_threshold",
        "silence_threshold_db",
        "content_start_streak",
        "content_end_streak",
        "stop_after_seconds",
        "auto_start",
        "auto_stop",
        "auto_crop",
        "auto_upscale",
        "output",
        "duration_seconds",
        "max_frames",
        "crop_top",
        "crop_bottom",
        "crop_left",
        "crop_right",
    ] {
        assert!(
            field_names.contains(&field),
            "the widget declaration is missing the {field} field"
        );
    }

    // The digest covers the whole document minus itself.
    use sha2::{Digest, Sha256};
    let mut body = document.as_object().unwrap().clone();
    let stored = body
        .remove("content_digest")
        .and_then(|value| value.as_str().map(str::to_owned))
        .expect("the declaration carries its content digest");
    let canonical = serde_json::to_string(&body).expect("canonical serialization");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        stored, computed,
        "the content digest must cover the document"
    );
}

/// Requirements 1 and 2, on the real desktop: the live leg locks a target on
/// the real displays, measures it, and plans the output - no service, no
/// source file, no pinned spec. The screen is woken first, because a blanked
/// screen measures as one giant bar.
#[test]
fn the_live_desktop_locks_a_target_and_measures_it() {
    let scratch = Scratch::new("live");
    // Wake the screen so the grab sees the desktop, not the blanker.
    let _ = Command::new("xset").args(["dpms", "force", "on"]).output();

    let mut receipt: Option<Value> = None;
    let mut last_error = String::new();
    for attempt in 0..3 {
        let output = process(&scratch.dir)
            .args(["--universal-auto-capture", r#"{"action":"plan"}"#])
            .output()
            .unwrap();
        if output.status.success() {
            receipt = Some(serde_json::from_slice(&output.stdout).unwrap());
            break;
        }
        last_error = String::from_utf8_lossy(&output.stderr).into_owned();
        if attempt < 2 {
            std::thread::sleep(Duration::from_millis(300));
            let _ = Command::new("xset").args(["dpms", "force", "on"]).output();
        }
    }
    let receipt = receipt.unwrap_or_else(|| {
        panic!("the live plan never succeeded after three attempts: {last_error}")
    });

    assert_eq!(receipt["action"], json!("plan"));
    assert_eq!(receipt["service_agnostic"], json!(true));
    // The lock-on resolved a target on the real desktop.
    let target = &receipt["target"];
    assert!(target.is_object(), "the live leg locked a target: {target}");
    let kind = target["kind"].as_str().expect("the target has a kind");
    assert!(
        matches!(kind, "monitor" | "window" | "region"),
        "the target kind is a real target: {kind}"
    );
    assert!(
        target["monitor_count"].as_u64().unwrap() >= 1,
        "the desktop reports at least one display"
    );
    let rect = &target["rect"];
    assert!(rect["width"].as_u64().unwrap() > 0);
    assert!(rect["height"].as_u64().unwrap() > 0);
    // The live picture is planned like any other: the broadcast floor and the
    // shared automation.
    let plan = &receipt["output"];
    assert_eq!(plan["timing"], json!("cfr"));
    assert_eq!(plan["container"], json!("mp4"));
    assert!(plan["height"].as_u64().unwrap() >= 720);
    assert_eq!(receipt["automation"]["shared"], json!(true));
}

/// Regression 1: `auto_upscale` and `bitrate_kbps` are live wired controls
/// across both `plan` and `capture`. Turning `auto_upscale` off keeps the
/// native cropped dimensions (no upscaling to 720p), and `bitrate_kbps`
/// drives real CBR encoder output size and bitrate.
#[test]
fn auto_upscale_false_and_bitrate_kbps_override_control_real_encode() {
    let scratch = Scratch::new("upscale-bitrate");
    let source = letterboxed_source(&scratch.dir, "source.mp4");

    // Plan honors auto_upscale=false and explicit bitrate_kbps.
    let plan_req = json!({
        "action": "plan",
        "source": source.to_string_lossy(),
        "auto_upscale": false,
        "bitrate_kbps": 750,
    });
    let plan_receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &plan_req.to_string()],
    );
    let out_plan = &plan_receipt["output"];
    assert_eq!(out_plan["width"], json!(272));
    assert_eq!(out_plan["height"], json!(192));
    assert_eq!(out_plan["auto_upscale"], json!(false));
    assert_eq!(out_plan["upscaled"], json!(false));
    assert_eq!(out_plan["scale"], json!(1.0));
    assert_eq!(out_plan["bitrate_kbps"], json!(750));
    assert_eq!(out_plan["bitrate_overridden"], json!(true));

    // Capture with auto_upscale=false and two distinct bitrate_kbps overrides.
    let low_out = scratch.dir.join("low.mp4");
    let low_req = json!({
        "action": "capture",
        "source": source.to_string_lossy(),
        "output": low_out.to_string_lossy(),
        "auto_upscale": false,
        "auto_start": false,
        "bitrate_kbps": 300,
        "max_frames": 12,
    });
    let low_receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &low_req.to_string()],
    );
    assert_eq!(low_receipt["output_plan"]["width"], json!(272));
    assert_eq!(low_receipt["output_plan"]["height"], json!(192));
    assert_eq!(low_receipt["output_plan"]["bitrate_kbps"], json!(300));
    assert_eq!(
        low_receipt["output_plan"]["bitrate_overridden"],
        json!(true)
    );

    let high_out = scratch.dir.join("high.mp4");
    let high_req = json!({
        "action": "capture",
        "source": source.to_string_lossy(),
        "output": high_out.to_string_lossy(),
        "auto_upscale": false,
        "auto_start": false,
        "bitrate_kbps": 6000,
        "max_frames": 12,
    });
    let high_receipt = cli(
        &scratch.dir,
        &["--universal-auto-capture", &high_req.to_string()],
    );
    assert_eq!(high_receipt["output_plan"]["width"], json!(272));
    assert_eq!(high_receipt["output_plan"]["height"], json!(192));
    assert_eq!(high_receipt["output_plan"]["bitrate_kbps"], json!(6000));
    assert_eq!(
        high_receipt["output_plan"]["bitrate_overridden"],
        json!(true)
    );

    let low_bytes = low_receipt["bytes"].as_u64().unwrap();
    let high_bytes = high_receipt["bytes"].as_u64().unwrap();
    assert!(
        high_bytes > low_bytes,
        "6000 kbps CBR output ({high_bytes} bytes) must exceed 300 kbps CBR output ({low_bytes} bytes)"
    );

    // Reopen both outputs to prove the real encoded rasters stayed at 272x192
    // (never upscaled to 1020x720) with zero residual bars.
    for path in [&low_out, &high_out] {
        let recheck = run_plan(&scratch.dir, path);
        assert_eq!(recheck["bars"]["content"]["width"], json!(272));
        assert_eq!(recheck["bars"]["content"]["height"], json!(192));
        assert_eq!(recheck["bars"]["median"]["top"], json!(0));
        assert_eq!(recheck["bars"]["median"]["bottom"], json!(0));
        assert_eq!(recheck["bars"]["median"]["left"], json!(0));
        assert_eq!(recheck["bars"]["median"]["right"], json!(0));
    }
}

/// Author a 24-frame letterboxed MP4 with a clean mid-clip scene cut and
/// spatial complexity jump so lookahead analysis can measure real scene cuts
/// and complexity variation across the buffer.
fn scene_cut_source(dir: &Path, name: &str) -> PathBuf {
    const W: usize = 256;
    const H: usize = 192;
    const BARS: usize = 16;
    const FRAMES: usize = 24;
    const FPS: u32 = 30;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let mut planes = Vec::new();
    for frame in 0..FRAMES {
        let mut y = vec![0u8; W * H];
        let mut u = vec![128u8; W * H / 4];
        let mut v = vec![128u8; W * H / 4];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                if frame < 12 {
                    // Calm dark-mid gradient scene.
                    y[row * W + col] = (55 + ((col - BARS) * 40 / cw)) as u8;
                } else {
                    // Sharp scene cut to high-contrast bright checkerboard.
                    let checker = (((row / 4) + (col / 4) + frame) % 2) == 0;
                    y[row * W + col] = if checker { 235 } else { 150 };
                }
            }
        }
        for cy in BARS / 2..BARS / 2 + ch / 2 {
            for cx in BARS / 2..BARS / 2 + cw / 2 {
                u[cy * (W / 2) + cx] = if frame < 12 { 110 } else { 160 };
                v[cy * (W / 2) + cx] = if frame < 12 { 145 } else { 95 };
            }
        }
        planes.push((y, u, v));
    }

    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let frame_us = 1_000_000 / u64::from(FPS);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 18 },
        keyframe_interval: 12,
        use_cabac: false,
        ..H264EncoderConfig::new(W, H, FPS, 4_000)
    };
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut coded = Vec::new();
    for (index, (y, u, v)) in planes.iter().enumerate() {
        coded.extend(encoder.encode_picture(&topo, y, u, v, index as u64 * frame_us, index == 0));
    }
    coded.extend(encoder.flush_pictures(&topo));

    let path = dir.join(name);
    let mut writer = Mp4Writer::create(&path, W as u32, H as u32, FPS, &MediaTags::default(), &[])
        .expect("create Mp4Writer");
    writer.set_video_config(encoder.avcc_record());
    for (decode_index, (coded_frame, _)) in coded.iter().enumerate() {
        let display = ((coded_frame.pts_us + frame_us / 2) / frame_us) as i32;
        writer
            .write_video_sample_at(
                &coded_frame.avcc_sample,
                coded_frame.keyframe,
                display - decode_index as i32,
            )
            .expect("write video sample");
    }
    writer.finish().expect("finish scene cut MP4");
    path
}

/// Regression 2: resource profiles (Standard / Performance / YOLO) and
/// runtime `workers` / `queue_depth` / `lookahead` overrides genuinely control
/// parallel scheduling, in-flight batching, memory policy, and lookahead
/// analysis, verified via real execution receipts on real encoded media.
#[test]
fn resource_profiles_and_runtime_overrides_drive_real_execution() {
    let scratch = Scratch::new("profile-exec");
    let source = scene_cut_source(&scratch.dir, "scene-cut.mp4");
    let cores = host_cpu_cores();
    let std_workers = expected_standard_workers(cores);

    // 1. Standard with explicit queue_depth=4: bounded batches, multicore prep, 0 lookahead.
    let std_out = scratch.dir.join("standard.mp4");
    let std_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": std_out.to_string_lossy(),
                "resource_profile": "standard",
                "auto_upscale": false,
                "auto_start": false,
                "queue_depth": 4,
                "max_frames": 24,
            })
            .to_string(),
        ],
    );
    let std_exec = &std_receipt["execution"];
    assert_eq!(std_exec["resource_profile"], json!("standard"));
    assert_eq!(std_exec["planned_workers"], json!(std_workers));
    assert_eq!(std_exec["queue_depth_configured"], json!(4));
    assert_eq!(std_exec["queue_uncapped"], json!(false));
    assert_eq!(std_exec["memory_uncapped"], json!(false));
    assert_eq!(std_exec["batches_executed"], json!(6));
    assert_eq!(std_exec["max_in_flight_frames"], json!(4));
    assert_eq!(std_exec["lookahead_configured"], json!(0));
    assert_eq!(std_exec["lookahead_max_buffered"], json!(0));
    assert_eq!(std_exec["lookahead_frames_analyzed"], json!(0));
    if cores > 1 {
        assert!(
            std_exec["prepare_threads_peak"].as_u64().unwrap() >= 2,
            "Standard must run multicore on multicore host: {std_exec}"
        );
        assert_eq!(std_exec["prepare_engine"], json!("cpu-multicore"));
    }

    // 2. Performance: all cores, real 8-frame lookahead analyzing scene cut.
    let perf_out = scratch.dir.join("performance.mp4");
    let perf_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": perf_out.to_string_lossy(),
                "resource_profile": "performance",
                "auto_upscale": false,
                "auto_start": false,
                "max_frames": 24,
            })
            .to_string(),
        ],
    );
    let perf_exec = &perf_receipt["execution"];
    assert_eq!(perf_exec["resource_profile"], json!("performance"));
    assert_eq!(perf_exec["planned_workers"], json!(cores));
    assert_eq!(perf_exec["lookahead_configured"], json!(8));
    assert_eq!(perf_exec["lookahead_max_buffered"], json!(8));
    assert_eq!(perf_exec["lookahead_frames_analyzed"], json!(24));
    assert!(
        perf_exec["lookahead_scene_cuts"].as_u64().unwrap() >= 1,
        "Performance lookahead must detect the real mid-clip scene cut: {perf_exec}"
    );

    // 3. YOLO: lifts software queue & memory caps (single uncapped batch) and
    // runs deep 24-frame lookahead (23 frames ahead of frame 0 on 24-frame clip).
    let yolo_out = scratch.dir.join("yolo.mp4");
    let yolo_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": yolo_out.to_string_lossy(),
                "resource_profile": "yolo",
                "auto_upscale": false,
                "auto_start": false,
                "max_frames": 24,
            })
            .to_string(),
        ],
    );
    let yolo_exec = &yolo_receipt["execution"];
    assert_eq!(yolo_exec["resource_profile"], json!("yolo"));
    assert_eq!(yolo_exec["planned_workers"], json!(cores));
    assert_eq!(yolo_exec["queue_uncapped"], json!(true));
    assert_eq!(yolo_exec["memory_uncapped"], json!(true));
    assert_eq!(yolo_exec["batches_executed"], json!(1));
    assert_eq!(yolo_exec["max_in_flight_frames"], json!(24));
    assert_eq!(yolo_exec["lookahead_configured"], json!(24));
    assert_eq!(yolo_exec["lookahead_max_buffered"], json!(23));
    assert_eq!(yolo_exec["lookahead_frames_analyzed"], json!(24));
    assert!(yolo_exec["lookahead_scene_cuts"].as_u64().unwrap() >= 1);

    // 4. Runtime overrides on Standard (explicit workers=2, lookahead=6).
    let ovr_out = scratch.dir.join("override.mp4");
    let ovr_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": ovr_out.to_string_lossy(),
                "resource_profile": "standard",
                "auto_upscale": false,
                "auto_start": false,
                "workers": 2,
                "queue_depth": 6,
                "lookahead": 6,
                "max_frames": 24,
            })
            .to_string(),
        ],
    );
    let ovr_exec = &ovr_receipt["execution"];
    assert_eq!(ovr_exec["requested_workers"], json!(2));
    assert_eq!(ovr_exec["planned_workers"], json!(2.min(cores)));
    assert_eq!(ovr_exec["batches_executed"], json!(4));
    assert_eq!(ovr_exec["lookahead_configured"], json!(6));
    assert_eq!(ovr_exec["lookahead_max_buffered"], json!(6));
}

/// Regression 3: stepped black borders that require more than four crop passes
/// converge cleanly to verified zero residual on a real encoded MP4 (no 4-pass
/// false success).
#[test]
fn multi_pass_stepped_bars_converge_past_four_passes_on_real_mp4() {
    let scratch = Scratch::new("multipass-crop");
    const SIZE: usize = 384;
    const FRAMES: usize = 6;
    const FPS: u32 = 30;

    let mut y = vec![0u8; SIZE * SIZE];
    let mut u = vec![128u8; SIZE * SIZE / 4];
    let mut v = vec![128u8; SIZE * SIZE / 4];
    // Bright inner picture at [60..SIZE) x [60..SIZE)
    for row in 60..SIZE {
        for col in 60..SIZE {
            y[row * SIZE + col] = 190;
        }
    }
    for cy in 30..SIZE / 2 {
        for cx in 30..SIZE / 2 {
            u[cy * (SIZE / 2) + cx] = 104;
            v[cy * (SIZE / 2) + cx] = 152;
        }
    }
    // 6 alternating horizontal/vertical stepped blockers (10px steps -> >4 passes).
    // Each blocker is 10px along the blocked axis (>2% of 384) and 2px wide on
    // the cutting axis (<2% of 384) so it survives H.264 lossless coding cleanly.
    for step in 0..6usize {
        let start = step * 10;
        for row in start..start + 10 {
            y[row * SIZE + start] = 240;
            y[row * SIZE + start + 1] = 240;
        }
        let block_row = start + 10;
        if block_row < 60 {
            for col in start..start + 10 {
                y[block_row * SIZE + col] = 240;
                y[(block_row + 1) * SIZE + col] = 240;
            }
        }
    }

    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut cfg = H264EncoderConfig::new(SIZE, SIZE, FPS, 10_000);
    cfg.rate_control = RateControlMode::Lossless;
    cfg.keyframe_interval = 6;
    let mut encoder = RealH264Encoder::with_config(cfg);

    let source = scratch.dir.join("stepped.mp4");
    let mut writer = Mp4Writer::create(
        &source,
        SIZE as u32,
        SIZE as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("create stepped Mp4Writer");
    writer.set_video_config(encoder.avcc_record());
    for i in 0..FRAMES {
        let (coded, _) = encoder.encode_yuv420p(&topo, &y, &u, &v, i as u64 * frame_us, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write stepped sample");
    }
    writer.finish().expect("finish stepped MP4");

    let output = scratch.dir.join("stepped-cropped.mp4");
    let receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "auto_start": false,
                "auto_upscale": false,
                "max_frames": 6,
            })
            .to_string(),
        ],
    );
    let first_crop = &receipt["bars"]["first_crop"];
    let passes = first_crop["passes"].as_u64().unwrap();
    assert!(
        passes > 4,
        "stepped MP4 must require more than 4 crop passes, got {passes}: {first_crop}"
    );
    assert_eq!(first_crop["insets"]["top"], json!(60));
    assert_eq!(first_crop["insets"]["left"], json!(60));
    assert_eq!(receipt["output_plan"]["width"], json!(324));
    assert_eq!(receipt["output_plan"]["height"], json!(324));

    // Reopen written output and verify zero residual bars on all four sides.
    let recheck = run_plan(&scratch.dir, &output);
    assert_eq!(recheck["bars"]["median"]["top"], json!(0));
    assert_eq!(recheck["bars"]["median"]["bottom"], json!(0));
    assert_eq!(recheck["bars"]["median"]["left"], json!(0));
    assert_eq!(recheck["bars"]["median"]["right"], json!(0));
    assert_eq!(recheck["bars"]["content"]["width"], json!(324));
    assert_eq!(recheck["bars"]["content"]["height"], json!(324));
}

/// Author a real letterboxed Matroska (.mkv) source with H.264 video using
/// Disc Library's own H.264 encoder and MkvWriter.
fn letterboxed_mkv(dir: &Path, name: &str) -> PathBuf {
    const W: usize = 320;
    const H: usize = 240;
    const BARS: usize = 24;
    const FRAMES: usize = 8;
    const FPS: u32 = 25;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(W, H, FPS, 4_000);
    cfg.rate_control = RateControlMode::Cqp { qp: 18 };
    cfg.use_cabac = false;
    cfg.keyframe_interval = 4;
    let mut enc = RealH264Encoder::with_config(cfg);

    let mut samples = Vec::new();
    for frame in 0..FRAMES {
        let mut y = vec![0u8; W * H];
        let mut u = vec![128u8; W * H / 4];
        let mut v = vec![128u8; W * H / 4];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                y[row * W + col] = (110 + ((col - BARS + frame * 7) * 120 / cw) % 120) as u8;
            }
        }
        for cy in BARS / 2..BARS / 2 + ch / 2 {
            for cx in BARS / 2..BARS / 2 + cw / 2 {
                u[cy * (W / 2) + cx] = 104;
                v[cy * (W / 2) + cx] = 156;
            }
        }
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, frame as u64 * 40_000, frame == 0);
        samples.push((coded.avcc_sample, coded.keyframe));
    }

    let path = dir.join(name);
    let tracks = [MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: enc.avcc_record(),
        language: *b"und",
        name: String::new(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: W as u32,
            height: H as u32,
            default_duration_ns: 40_000_000,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    }];
    let mut writer = MkvWriter::create(&path, "", &tracks).expect("create MkvWriter");
    for (i, (sample, keyframe)) in samples.iter().enumerate() {
        writer
            .write_block(1, i as u64 * 40, *keyframe, sample)
            .expect("write MKV block");
    }
    writer.finish(Some(FRAMES as u64 * 40)).expect("finish MKV");
    path
}

/// Author a real letterboxed RIFF AVI (.avi) source with uncompressed I420
/// video frames.
fn letterboxed_avi(dir: &Path, name: &str) -> PathBuf {
    const W: usize = 320;
    const H: usize = 240;
    const BARS: usize = 24;
    const FRAMES: usize = 8;
    const FPS: u32 = 25;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let ylen = W * H;
    let clen = (W / 2) * (H / 2);

    let mut movi_body = Vec::new();
    movi_body.extend_from_slice(b"movi");
    for i in 0..FRAMES {
        let mut frame = vec![0u8; ylen + 2 * clen];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                frame[row * W + col] = (120 + ((col - BARS + i * 9) * 100 / cw) % 100) as u8;
            }
        }
        for c in &mut frame[ylen..ylen + clen] {
            *c = 128;
        }
        for c in &mut frame[ylen + clen..] {
            *c = 128;
        }
        movi_body.extend_from_slice(b"00dc");
        movi_body.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&frame);
        if frame.len() % 2 == 1 {
            movi_body.push(0);
        }
    }

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&(1_000_000u32 / FPS).to_le_bytes());
    avih[16..20].copy_from_slice(&(FRAMES as u32).to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes());
    avih[32..36].copy_from_slice(&(W as u32).to_le_bytes());
    avih[36..40].copy_from_slice(&(H as u32).to_le_bytes());

    let mut v_strh = vec![0u8; 56];
    v_strh[0..4].copy_from_slice(b"vids");
    v_strh[4..8].copy_from_slice(b"I420");
    v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    v_strh[24..28].copy_from_slice(&FPS.to_le_bytes());
    v_strh[32..36].copy_from_slice(&(FRAMES as u32).to_le_bytes());

    let mut v_strf = vec![0u8; 40];
    v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    v_strf[4..8].copy_from_slice(&(W as u32).to_le_bytes());
    v_strf[8..12].copy_from_slice(&(H as u32).to_le_bytes());
    v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    v_strf[14..16].copy_from_slice(&12u16.to_le_bytes());
    v_strf[16..20].copy_from_slice(b"I420");

    let mut v_strl = Vec::new();
    v_strl.extend_from_slice(b"strl");
    v_strl.extend_from_slice(b"strh");
    v_strl.extend_from_slice(&(v_strh.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strh);
    v_strl.extend_from_slice(b"strf");
    v_strl.extend_from_slice(&(v_strf.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(v_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&v_strl);

    let mut riff = Vec::new();
    riff.extend_from_slice(b"AVI ");
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    riff.extend_from_slice(&hdrl);
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(movi_body.len() as u32).to_le_bytes());
    riff.extend_from_slice(&movi_body);

    let mut file = Vec::new();
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(riff.len() as u32).to_le_bytes());
    file.extend_from_slice(&riff);

    let path = dir.join(name);
    fs::write(&path, &file).expect("write AVI");
    path
}

/// Author a real letterboxed raw H.264 Annex-B elementary stream (.h264).
fn letterboxed_h264_annexb(dir: &Path, name: &str) -> PathBuf {
    const W: usize = 320;
    const H: usize = 240;
    const BARS: usize = 24;
    const FRAMES: usize = 8;
    const FPS: u32 = 30;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(W, H, FPS, 4_000);
    cfg.rate_control = RateControlMode::Cqp { qp: 18 };
    cfg.use_cabac = false;
    cfg.keyframe_interval = 4;
    let mut enc = RealH264Encoder::with_config(cfg);

    let mut stream = Vec::new();
    // Extract SPS and PPS from avcC record into Annex-B start-code format.
    let avcc = enc.avcc_record();
    let num_sps = usize::from(avcc[5] & 0x1F);
    let mut pos = 6usize;
    for _ in 0..num_sps {
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(&avcc[pos..pos + len]);
        pos += len;
    }
    let num_pps = usize::from(avcc[pos]);
    pos += 1;
    for _ in 0..num_pps {
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(&avcc[pos..pos + len]);
        pos += len;
    }

    for frame in 0..FRAMES {
        let mut y = vec![0u8; W * H];
        let u = vec![128u8; W * H / 4];
        let v = vec![128u8; W * H / 4];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                y[row * W + col] = (130 + ((col - BARS + frame * 5) * 90 / cw) % 90) as u8;
            }
        }
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, frame as u64 * 33_333, frame == 0);
        // Convert 4-byte AVCC length-prefixed NALs to Annex-B start codes.
        let mut p = 0usize;
        while p + 4 <= coded.avcc_sample.len() {
            let nlen = u32::from_be_bytes([
                coded.avcc_sample[p],
                coded.avcc_sample[p + 1],
                coded.avcc_sample[p + 2],
                coded.avcc_sample[p + 3],
            ]) as usize;
            p += 4;
            if p + nlen > coded.avcc_sample.len() {
                break;
            }
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&coded.avcc_sample[p..p + nlen]);
            p += nlen;
        }
    }

    let path = dir.join(name);
    fs::write(&path, &stream).expect("write raw H.264 Annex-B");
    path
}

/// Regression 4: file capture supports broadened native formats beyond H.264
/// MP4/MPEG-2 — verified end to end on real letterboxed Matroska (.mkv),
/// RIFF AVI (.avi), and raw H.264 Annex-B (.h264) files.
#[test]
fn broadened_source_formats_decode_matroska_avi_and_raw_h264_sources() {
    let scratch = Scratch::new("broad-formats");
    let mkv = letterboxed_mkv(&scratch.dir, "source.mkv");
    let avi = letterboxed_avi(&scratch.dir, "source.avi");
    let h264 = letterboxed_h264_annexb(&scratch.dir, "source.h264");

    for (label, source, expected_format) in [
        ("mkv", mkv, "matroska"),
        ("avi", avi, "avi"),
        ("h264", h264, "h264_annexb"),
    ] {
        let plan = run_plan(&scratch.dir, &source);
        assert_eq!(
            plan["source_format"],
            json!(expected_format),
            "{label} format label"
        );
        assert_eq!(plan["bars"]["median"]["top"], json!(24), "{label} top bar");
        assert_eq!(
            plan["bars"]["median"]["bottom"],
            json!(24),
            "{label} bottom bar"
        );
        assert_eq!(
            plan["bars"]["median"]["left"],
            json!(24),
            "{label} left bar"
        );
        assert_eq!(
            plan["bars"]["median"]["right"],
            json!(24),
            "{label} right bar"
        );

        let output = scratch.dir.join(format!("{label}-captured.mp4"));
        let capture = cli(
            &scratch.dir,
            &[
                "--universal-auto-capture",
                &json!({
                    "action": "capture",
                    "source": source.to_string_lossy(),
                    "output": output.to_string_lossy(),
                    "auto_start": false,
                    "auto_upscale": false,
                    "max_frames": 8,
                })
                .to_string(),
            ],
        );
        assert_eq!(capture["source_format"], json!(expected_format));
        assert_eq!(capture["frames"], json!(8), "{label} captured frames");
        assert!(output.is_file(), "{label} output exists");

        // Reopen written MP4 and verify zero residual bars at native 272x192.
        let recheck = run_plan(&scratch.dir, &output);
        assert_eq!(
            recheck["bars"]["content"]["width"],
            json!(272),
            "{label} width"
        );
        assert_eq!(
            recheck["bars"]["content"]["height"],
            json!(192),
            "{label} height"
        );
        assert_eq!(
            recheck["bars"]["median"]["top"],
            json!(0),
            "{label} residual top"
        );
        assert_eq!(
            recheck["bars"]["median"]["bottom"],
            json!(0),
            "{label} residual bottom"
        );
        assert_eq!(
            recheck["bars"]["median"]["left"],
            json!(0),
            "{label} residual left"
        );
        assert_eq!(
            recheck["bars"]["median"]["right"],
            json!(0),
            "{label} residual right"
        );
    }
}

/// Author a real letterboxed MP4 containing both H.264 video AND a real
/// 48 kHz stereo AAC audio track (`loud_frames` frames of 440 Hz sine wave at
/// -6 dBFS followed by `total_frames - loud_frames` frames of digital silence).
fn letterboxed_audiovisual_source(
    dir: &Path,
    name: &str,
    total_frames: usize,
    loud_frames: usize,
) -> PathBuf {
    use disc_library::media_pipeline::aac::AacEncoder;
    use disc_library::media_pipeline::mp4::AudioTrackSpec;

    const W: usize = 320;
    const H: usize = 240;
    const BARS: usize = 24;
    const FPS: u32 = 30;
    const SAMPLE_RATE: u32 = 48_000;
    const CHANNELS: usize = 2;

    let cw = W - 2 * BARS;
    let ch = H - 2 * BARS;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let frame_us = 1_000_000 / u64::from(FPS);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 22 },
        keyframe_interval: 15,
        use_cabac: false,
        ..H264EncoderConfig::new(W, H, FPS, 2_500)
    };
    let mut encoder = RealH264Encoder::with_config(cfg);

    let path = dir.join(name);
    let aac_encoder = AacEncoder::new(SAMPLE_RATE, CHANNELS as u16, 192);
    let mut writer = Mp4Writer::create(&path, W as u32, H as u32, FPS, &MediaTags::default(), &[])
        .expect("create audiovisual Mp4Writer");
    writer.set_video_config(encoder.avcc_record());
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"und",
        SAMPLE_RATE,
        CHANNELS as u16,
        aac_encoder.audio_specific_config(),
    ));

    for frame in 0..total_frames {
        let mut y = vec![0u8; W * H];
        let mut u = vec![128u8; W * H / 4];
        let mut v = vec![128u8; W * H / 4];
        for row in BARS..BARS + ch {
            for col in BARS..BARS + cw {
                y[row * W + col] = (120 + ((col - BARS + frame * 5) * 110 / cw) % 110) as u8;
            }
        }
        for cy in BARS / 2..BARS / 2 + ch / 2 {
            for cx in BARS / 2..BARS / 2 + cw / 2 {
                u[cy * (W / 2) + cx] = 104;
                v[cy * (W / 2) + cx] = 156;
            }
        }
        let (coded, _) =
            encoder.encode_yuv420p(&topo, &y, &u, &v, frame as u64 * frame_us, frame % 15 == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write video sample");
    }

    // Build real PCM: 440 Hz stereo tone during `0..loud_frames`, digital
    // silence during `loud_frames..total_frames`.
    let samples_per_frame = (SAMPLE_RATE / FPS) as usize;
    let total_audio_frames = total_frames * samples_per_frame;
    let loud_audio_frames = loud_frames.min(total_frames) * samples_per_frame;
    let mut pcm = vec![0.0f32; total_audio_frames * CHANNELS];
    for i in 0..loud_audio_frames {
        let t = i as f32 / SAMPLE_RATE as f32;
        let sample = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        pcm[i * CHANNELS] = sample;
        pcm[i * CHANNELS + 1] = sample;
    }
    for aframe in aac_encoder.encode_pcm_f32(&pcm, 0) {
        writer
            .write_audio_sample_with_duration(audio_track, &aframe.data, aframe.samples_per_channel)
            .expect("write AAC audio sample");
    }
    writer.finish().expect("finish audiovisual source MP4");
    path
}

/// Regression 5 (Finding 2): Out-of-range and overflowing numeric inputs
/// (`fps=4294967326`, `duration_seconds=4294967295`, etc.) return clean scoped
/// validation errors instead of wrapping or panicking (exit 101), across both
/// CLI and MCP, without affecting subsequent valid operations.
#[test]
fn overflowing_numeric_inputs_return_scoped_errors_across_cli_and_mcp() {
    let scratch = Scratch::new("numeric-overflow");
    let source = letterboxed_source(&scratch.dir, "source.mp4");
    let output = scratch.dir.join("never-written.mp4");

    // 1. CLI: fps = 4294967326 ((1<<32)+30) must be rejected with exit 1, not wrapped to 30.
    let bad_fps = process(&scratch.dir)
        .args([
            "--universal-auto-capture",
            &json!({
                "action": "plan",
                "source": source.to_string_lossy(),
                "fps": 4_294_967_326u64,
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        bad_fps.status.code(),
        Some(1),
        "fps=4294967326 must exit 1 (scoped error), got {:?}: {}",
        bad_fps.status.code(),
        String::from_utf8_lossy(&bad_fps.stderr)
    );
    assert!(
        String::from_utf8_lossy(&bad_fps.stderr).contains("fps"),
        "stderr must identify fps: {}",
        String::from_utf8_lossy(&bad_fps.stderr)
    );

    // 2. CLI: duration_seconds = 4294967295 must exit 1, never panic with exit 101.
    let bad_dur = process(&scratch.dir)
        .args([
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "duration_seconds": 4_294_967_295u64,
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        bad_dur.status.code(),
        Some(1),
        "duration_seconds=4294967295 must exit 1 (never exit 101 panic), got {:?}: {}",
        bad_dur.status.code(),
        String::from_utf8_lossy(&bad_dur.stderr)
    );
    assert!(!output.exists(), "refused capture must not create output");

    // 3. CLI: other numeric overflow / range checks.
    for bad_req in [
        json!({"action": "plan", "source": source.to_string_lossy(), "stop_after_seconds": 4_294_967_295u64}),
        json!({"action": "plan", "source": source.to_string_lossy(), "black_luma": 300}),
        json!({"action": "plan", "source": source.to_string_lossy(), "motion_threshold": 2.0}),
        json!({"action": "capture", "source": source.to_string_lossy(), "output": output.to_string_lossy(), "max_frames": 4_294_967_326u64}),
    ] {
        let res = process(&scratch.dir)
            .args(["--universal-auto-capture", &bad_req.to_string()])
            .output()
            .unwrap();
        assert_eq!(
            res.status.code(),
            Some(1),
            "invalid numeric request {bad_req} must exit 1, got {:?}",
            res.status.code()
        );
    }

    // 4. MCP: scoped errors on fps/duration overflow leave MCP healthy for
    // subsequent valid plan calls and unrelated list_jobs calls.
    let server = Serve::start(scratch.dir.clone());
    let mcp_bad_fps = server.call(
        "universal_auto_capture",
        json!({"input": {"action": "plan", "source": source.to_string_lossy(), "fps": 4_294_967_326u64}}),
    );
    assert_eq!(mcp_bad_fps["isError"], json!(true));

    let mcp_bad_dur = server.call(
        "universal_auto_capture",
        json!({"input": {"action": "capture", "source": source.to_string_lossy(), "output": output.to_string_lossy(), "duration_seconds": 4_294_967_295u64}}),
    );
    assert_eq!(mcp_bad_dur["isError"], json!(true));

    let valid_plan = server.ok(
        "universal_auto_capture",
        json!({"input": {"action": "plan", "source": source.to_string_lossy()}}),
    );
    assert_eq!(valid_plan["output"]["fps"], json!(30));

    let jobs = server.ok("list_jobs", json!({}));
    assert!(jobs.is_object() || jobs.is_array());
}

/// Regression 6 (Finding 1): Long capture streams encoded frames directly to
/// disk while running, inside pre-allocated memory budget reservations,
/// without buffering the entire recording in RAM before writing output.
#[test]
fn long_streaming_capture_writes_output_while_running_within_memory_budget() {
    let scratch = Scratch::new("streaming-budget");
    let source = letterboxed_audiovisual_source(&scratch.dir, "long-source.mp4", 120, 120);
    let output = scratch.dir.join("streamed.mp4");

    let req = json!({
        "action": "capture",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "resource_profile": "standard",
        "auto_start": false,
        "auto_upscale": false,
        "queue_depth": 4,
        "max_frames": 120,
    });
    let mut child = process(&scratch.dir)
        .args(["--universal-auto-capture", &req.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn streaming capture");

    // Observe the output file on disk while the capture process is still live.
    let mut observed_mid_run_bytes = 0u64;
    let mut observed_growth_steps = 0u64;
    let mut last_size = 0u64;
    loop {
        if let Ok(meta) = fs::metadata(&output) {
            let len = meta.len();
            if len > last_size {
                observed_growth_steps += 1;
                last_size = len;
            }
            if len > 0 {
                observed_mid_run_bytes = observed_mid_run_bytes.max(len);
            }
        }
        if child.try_wait().unwrap().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "streaming capture failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let receipt: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(receipt["frames"], json!(120));

    let exec = &receipt["execution"];
    assert_eq!(exec["streaming_write"], json!(true));
    assert_eq!(exec["max_in_flight_frames"], json!(4));
    assert_eq!(exec["batches_executed"], json!(30));
    assert!(
        exec["disk_flushes"].as_u64().unwrap() >= 30,
        "expected per-batch disk flushes during 120-frame capture: {exec}"
    );
    assert!(
        exec["bytes_written_during_capture"].as_u64().unwrap() > 0,
        "output bytes must be written to disk during capture: {exec}"
    );
    assert!(
        observed_mid_run_bytes > 0 && observed_growth_steps >= 1,
        "output file must exist and grow while capture runs (mid_run={observed_mid_run_bytes}, steps={observed_growth_steps})"
    );
    let reservations = exec["memory_reservations_made"].as_u64().unwrap();
    let peak_reserved = exec["peak_reserved_bytes"].as_u64().unwrap();
    let ceiling = exec["memory_ceiling_bytes"].as_u64().unwrap();
    assert!(
        reservations >= 30,
        "every capture batch must be covered by a pre-allocation memory reservation: {exec}"
    );
    assert!(
        peak_reserved > 0 && peak_reserved < ceiling,
        "peak_reserved_bytes ({peak_reserved}) must stay inside active memory ceiling ({ceiling})"
    );
}

/// Regression 7 (Finding 3): Source audio is genuinely captured, observed by
/// silence automation (stopping on `audio_silence` while video remains bright),
/// and muxed as a real decodable AAC audio track in the output MP4.
#[test]
fn source_audio_is_observed_by_silence_automation_and_muxed_into_output() {
    use disc_library::media_pipeline::aac_lc::decode_audio;
    use disc_library::media_pipeline::mp4::{read_sample, read_tracks};

    let scratch = Scratch::new("audio-silence");
    // 45 frames total: first 18 frames carry real 440 Hz tone, remaining 27
    // frames carry digital silence while video content remains bright.
    let source = letterboxed_audiovisual_source(&scratch.dir, "av-silence.mp4", 45, 18);

    // Plan reports real source audio presence.
    let plan = run_plan(&scratch.dir, &source);
    assert_eq!(plan["audio"]["present"], json!(true));
    assert_eq!(plan["audio"]["source"], json!("source_track"));
    assert_eq!(plan["audio"]["codec"], json!("aac"));

    // Capture with silence automation enabled and short end streak (6 frames).
    let output = scratch.dir.join("av-captured.mp4");
    let receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "auto_start": false,
                "auto_stop": true,
                "auto_upscale": false,
                "content_end_streak": 6,
                "silence_threshold_db": -45.0,
                "max_frames": 45,
            })
            .to_string(),
        ],
    );

    // Automation must have stopped via audio_silence BEFORE reaching frame 45.
    let events = receipt["automation"]["events"].as_array().unwrap();
    assert_eq!(
        events.last().unwrap()["cause"],
        json!("audio_silence"),
        "silence automation must fire on real source audio silence: {events:?}"
    );
    let recorded_frames = receipt["frames"].as_u64().unwrap();
    assert!(
        recorded_frames >= 18 && recorded_frames < 38,
        "capture should stop shortly after 6 silent frames (got {recorded_frames})"
    );

    // Receipt reports real measured audio RMS (NOT -200) and encoded audio frames.
    let audio = &receipt["audio"];
    assert_eq!(audio["present"], json!(true));
    assert_eq!(audio["source"], json!("source_track"));
    assert!(audio["frames_written"].as_u64().unwrap() > 0);
    assert!(
        audio["peak_rms_db"].as_f64().unwrap() > -20.0,
        "peak RMS must reflect the real 440 Hz source tone: {audio}"
    );
    assert!(
        audio["silent_frames"].as_u64().unwrap() >= 6,
        "silent frame count must reflect observed silence: {audio}"
    );

    // Reopen written MP4 and verify the muxed AAC audio track decodes to real sound.
    let tracks = read_tracks(&output).expect("read written MP4 tracks");
    let audio_track = tracks
        .iter()
        .find(|t| !t.is_video())
        .expect("written MP4 must contain a real audio track");
    assert_eq!(audio_track.codec, "mp4a");
    assert!(!audio_track.sizes.is_empty());

    let mut file = fs::File::open(&output).expect("open written MP4");
    let mut raw_samples = Vec::with_capacity(audio_track.sizes.len());
    for i in 0..audio_track.sizes.len() {
        raw_samples.push(read_sample(&mut file, audio_track, i).expect("read AAC sample"));
    }
    let decoded = decode_audio(&raw_samples, usize::from(audio_track.channels.max(1)))
        .expect("decode written AAC audio track");
    assert!(!decoded.is_empty());
    let peak = decoded.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(
        peak > 0.1,
        "decoded output audio track must carry the real source tone (peak={peak})"
    );
}

/// Regression 8 (Finding 5): Automation streaks, `stop_after_seconds`,
/// `motion_threshold` persistence, `silence_threshold_db`, `codec` (`h264`,
/// `hevc`, `av1`), `container` (`mp4`, `mkv`, `mov`), `rate_control`,
/// `keyframe_interval_seconds`, `audio_bitrate_kbps`, and `accelerators` are
/// all runtime-configurable via settings, CLI, and MCP.
#[test]
fn runtime_configurable_automation_and_output_formats_work_via_cli_settings_and_mcp() {
    use disc_library::media_pipeline::mp4::read_tracks;

    let scratch = Scratch::new("runtime-config");
    let source = letterboxed_audiovisual_source(&scratch.dir, "av-config.mp4", 40, 40);

    // 1. Settings registry carries all new runtime descriptors and persists changes.
    let described = cli(&scratch.dir, &["--settings-describe"]);
    let rows = described.as_array().unwrap();
    for (key, default) in [
        ("cap.universal_auto.content_start_streak", json!(4)),
        ("cap.universal_auto.content_end_streak", json!(45)),
        ("cap.universal_auto.stop_after_seconds", json!(0)),
        ("cap.universal_auto.motion_threshold", json!(0.02)),
        ("cap.universal_auto.silence_threshold_db", json!(-50.0)),
        ("cap.universal_auto.codec", json!("h264")),
        ("cap.universal_auto.container", json!("mp4")),
        ("cap.universal_auto.rate_control", json!("cbr")),
        ("cap.universal_auto.keyframe_interval_seconds", json!(2)),
        ("cap.universal_auto.audio_bitrate_kbps", json!(192)),
        ("cap.universal_auto.accelerators", json!("auto")),
    ] {
        let row = rows
            .iter()
            .find(|r| r["key"] == json!(key))
            .unwrap_or_else(|| panic!("missing setting descriptor {key}"));
        assert_eq!(row["default"], default, "{key} default");
    }

    // Persist motion_threshold, content_start_streak, codec, rate_control, keyframe interval.
    cli(
        &scratch.dir,
        &["--settings-set", "cap.universal_auto.motion_threshold=0.07"],
    );
    cli(
        &scratch.dir,
        &[
            "--settings-set",
            "cap.universal_auto.content_start_streak=2",
        ],
    );
    cli(
        &scratch.dir,
        &[
            "--settings-set",
            "cap.universal_auto.keyframe_interval_seconds=1",
        ],
    );
    cli(
        &scratch.dir,
        &["--settings-set", "cap.universal_auto.rate_control=vbr"],
    );
    let plan = run_plan(&scratch.dir, &source);
    assert!((plan["automation"]["motion_threshold"].as_f64().unwrap() - 0.07).abs() < 1e-4);
    assert_eq!(plan["automation"]["content_start_streak"], json!(2));
    assert_eq!(plan["output"]["keyframe_interval_seconds"], json!(1));
    assert_eq!(plan["output"]["rate_control"], json!("vbr"));

    // 2. Runtime stop_after_seconds stops capture with cause == "duration_limit".
    let dur_out = scratch.dir.join("stop-after.mp4");
    let dur_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": dur_out.to_string_lossy(),
                "auto_start": true,
                "auto_stop": true,
                "auto_upscale": false,
                "content_start_streak": 2,
                "stop_after_seconds": 1,
                "max_frames": 40,
            })
            .to_string(),
        ],
    );
    let dur_events = dur_receipt["automation"]["events"].as_array().unwrap();
    assert_eq!(dur_events.last().unwrap()["cause"], json!("duration_limit"));
    assert_eq!(dur_receipt["automation"]["stop_after_seconds"], json!(1));

    // 3. HEVC in MP4 with VBR and 1s keyframe interval.
    let hevc_out = scratch.dir.join("hevc-out.mp4");
    let hevc_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": hevc_out.to_string_lossy(),
                "auto_start": false,
                "auto_upscale": false,
                "codec": "hevc",
                "container": "mp4",
                "rate_control": "vbr",
                "keyframe_interval_seconds": 1,
                "max_frames": 6,
            })
            .to_string(),
        ],
    );
    assert_eq!(hevc_receipt["codec"], json!("hevc"));
    assert_eq!(hevc_receipt["container"], json!("mp4"));
    assert_eq!(hevc_receipt["rate_control"], json!("vbr"));
    let hevc_tracks = read_tracks(&hevc_out).expect("read HEVC MP4 tracks");
    assert!(hevc_tracks
        .iter()
        .any(|t| t.is_video() && t.codec == "hvc1"));
    assert!(hevc_tracks
        .iter()
        .any(|t| !t.is_video() && t.codec == "mp4a"));

    // 4. AV1 in MKV with CRF + AAC audio.
    let av1_out = scratch.dir.join("av1-out.mkv");
    let av1_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": av1_out.to_string_lossy(),
                "auto_start": false,
                "auto_upscale": false,
                "codec": "av1",
                "container": "mkv",
                "rate_control": "crf",
                "max_frames": 6,
            })
            .to_string(),
        ],
    );
    assert_eq!(av1_receipt["codec"], json!("av1"));
    assert_eq!(av1_receipt["container"], json!("mkv"));
    assert_eq!(av1_receipt["rate_control"], json!("crf"));
    let mkv_bytes = fs::read(&av1_out).expect("read MKV output");
    assert_eq!(&mkv_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(mkv_bytes.windows(5).any(|w| w == b"V_AV1"));
    assert!(mkv_bytes.windows(5).any(|w| w == b"A_AAC"));

    // 5. H.264 in QuickTime MOV with CQP.
    let mov_out = scratch.dir.join("h264-out.mov");
    let mov_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": mov_out.to_string_lossy(),
                "auto_start": false,
                "auto_upscale": false,
                "codec": "h264",
                "container": "mov",
                "rate_control": "cqp",
                "max_frames": 6,
            })
            .to_string(),
        ],
    );
    assert_eq!(mov_receipt["container"], json!("mov"));
    let mov_bytes = fs::read(&mov_out).expect("read MOV output");
    assert_eq!(&mov_bytes[4..8], b"ftyp");
    assert_eq!(&mov_bytes[8..12], b"qt  ");
}

/// Regression 9 (Finding 4): Hardware accelerators (GPU/NPU/media) are enabled
/// and discovered by default without opt-in, YOLO wires ComputeMemoryMode::Yolo,
/// and unavailable hardware falls back truthfully to multicore CPU.
#[test]
fn accelerators_enabled_by_default_with_yolo_compute_and_truthful_cpu_fallback() {
    let scratch = Scratch::new("accelerators");
    let source = letterboxed_source(&scratch.dir, "accel-source.mp4");

    // 1. Default plan (no accelerators field): hardware accelerators enabled by default.
    let plan = run_plan(&scratch.dir, &source);
    assert_eq!(plan["accelerators"]["policy"], json!("auto"));
    assert_eq!(plan["accelerators"]["enabled"], json!(true));
    assert!(
        !plan["accelerators"]["cpu_simd"]
            .as_array()
            .unwrap()
            .is_empty(),
        "CPU SIMD inventory must be reported"
    );

    // 2. YOLO capture with no opt-in: accelerators enabled + YOLO compute memory mode.
    let yolo_out = scratch.dir.join("yolo-accel.mp4");
    let yolo_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": yolo_out.to_string_lossy(),
                "resource_profile": "yolo",
                "auto_start": false,
                "auto_upscale": false,
                "max_frames": 8,
            })
            .to_string(),
        ],
    );
    let yolo_exec = &yolo_receipt["execution"];
    assert_eq!(yolo_exec["accelerators_enabled"], json!(true));
    assert_eq!(yolo_exec["accelerator_policy"], json!("auto"));
    assert_eq!(yolo_exec["compute_memory_mode"], json!("yolo"));
    assert!(yolo_exec["encode_engine"].as_str().is_some());
    assert!(yolo_exec["accelerator_fallbacks"].is_array());

    // 3. Explicit cpu opt-out disables hardware accelerators cleanly.
    let cpu_out = scratch.dir.join("cpu-only.mp4");
    let cpu_receipt = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": cpu_out.to_string_lossy(),
                "accelerators": "cpu",
                "auto_start": false,
                "auto_upscale": false,
                "max_frames": 8,
            })
            .to_string(),
        ],
    );
    let cpu_exec = &cpu_receipt["execution"];
    assert_eq!(cpu_exec["accelerators_enabled"], json!(false));
    assert_eq!(cpu_exec["accelerator_policy"], json!("cpu"));
    assert!(
        cpu_exec["encode_engine"]
            .as_str()
            .unwrap()
            .starts_with("cpu-"),
        "explicit cpu policy must use CPU encoder: {cpu_exec}"
    );
}

/// Regression 10 (R16): Capture duration has no artificial 30-minute ceiling,
/// is runtime-configurable through settings, CLI, and RPC/MCP, and stays
/// unbounded under YOLO and explicit `stop_after_seconds` on real media.
#[test]
fn duration_is_runtime_configurable_and_unbounded_under_yolo_and_stop_after() {
    let scratch = Scratch::new("duration-r16");

    // Author a real 4-second (60 frames @ 15 fps) letterboxed H.264 MP4 fixture.
    let source = scratch.dir.join("four-seconds.mp4");
    {
        let (w, h, bars, fps, total_frames) = (320usize, 240usize, 24usize, 15u32, 60usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(w, h, fps, 1_500);
        cfg.rate_control = RateControlMode::Cqp { qp: 22 };
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer =
            Mp4Writer::create(&source, w as u32, h as u32, fps, &MediaTags::default(), &[])
                .expect("create 4-second source MP4");
        writer.set_video_config(enc.avcc_record());
        let mut rgb = vec![0u8; w * h * 3];
        for frame_idx in 0..total_frames {
            rgb.fill(0);
            for row in bars..h - bars {
                for col in bars..w - bars {
                    let off = (row * w + col) * 3;
                    rgb[off] = (120 + ((col + frame_idx * 5) % 100)) as u8;
                    rgb[off + 1] = (100 + ((row + frame_idx * 3) % 100)) as u8;
                    rgb[off + 2] = 170;
                }
            }
            let (y, u, v) = disc_library::media_pipeline::color::rgb24_to_yuv420p(&rgb, w, h)
                .expect("rgb to yuv");
            let pts_us = frame_idx as u64 * (1_000_000 / u64::from(fps));
            let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, frame_idx % 15 == 0);
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .expect("write sample");
        }
        writer.finish().expect("finish 4-second source MP4");
    }

    // 1. Default plan has no artificial cap (unbounded = true).
    let default_plan = run_plan(&scratch.dir, &source);
    assert_eq!(default_plan["duration_limit"]["unbounded"], json!(true));
    assert_eq!(default_plan["duration_limit"]["source"], json!("unbounded"));
    assert_eq!(default_plan["duration_limit"]["frame_limit"], Value::Null);

    // 2. Settings runtime configuration: set cap.universal_auto.duration_seconds=1.
    let set = cli(
        &scratch.dir,
        &["--settings-set", "cap.universal_auto.duration_seconds=1"],
    );
    assert_eq!(set["value"], json!(1));

    let settings_plan = run_plan(&scratch.dir, &source);
    assert_eq!(settings_plan["duration_limit"]["unbounded"], json!(false));
    assert_eq!(
        settings_plan["duration_limit"]["duration_seconds"],
        json!(1)
    );
    assert_eq!(
        settings_plan["duration_limit"]["source"],
        json!("settings_duration_seconds")
    );
    assert_eq!(settings_plan["duration_limit"]["frame_limit"], json!(15));

    // Real capture under Standard honors saved duration_seconds=1 (15 frames).
    let settings_out = scratch.dir.join("settings-1s.mp4");
    let settings_cap = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": settings_out.to_string_lossy(),
                "auto_start": false,
                "auto_stop": false,
                "auto_upscale": false,
            })
            .to_string(),
        ],
    );
    assert_eq!(settings_cap["frames"], json!(15));
    assert_eq!(settings_cap["duration_limit"]["unbounded"], json!(false));
    assert_eq!(
        settings_cap["execution"]["duration_limit_source"],
        json!("settings_duration_seconds")
    );
    assert!(settings_out.is_file());

    // 3. YOLO lifts the saved default duration cap and captures the full 60 frames.
    let yolo_out = scratch.dir.join("yolo-unbounded.mp4");
    let yolo_cap = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": yolo_out.to_string_lossy(),
                "resource_profile": "yolo",
                "auto_start": false,
                "auto_stop": false,
                "auto_upscale": false,
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_cap["frames"], json!(60));
    assert_eq!(yolo_cap["duration_limit"]["unbounded"], json!(true));
    assert_eq!(
        yolo_cap["duration_limit"]["source"],
        json!("yolo_unbounded")
    );
    assert_eq!(yolo_cap["execution"]["duration_unbounded"], json!(true));
    assert!(yolo_out.is_file());

    // 4. RPC/MCP: explicit duration_seconds=0 overrides saved setting to unbounded;
    //    explicit duration_seconds=2 captures 30 frames; explicit stop_after_seconds
    //    above 30 minutes (7200s) is accepted without a 30-minute ceiling.
    let server = Serve::start(scratch.dir.clone());
    let rpc_unbounded_out = scratch.dir.join("rpc-unbounded.mp4");
    let rpc_unbounded = server.ok(
        "universal_auto_capture",
        json!({
            "input": {
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": rpc_unbounded_out.to_string_lossy(),
                "duration_seconds": 0,
                "auto_start": false,
                "auto_stop": false,
                "auto_upscale": false,
            }
        }),
    );
    assert_eq!(rpc_unbounded["frames"], json!(60));
    assert_eq!(rpc_unbounded["duration_limit"]["unbounded"], json!(true));

    let rpc_2s_out = scratch.dir.join("rpc-2s.mp4");
    let rpc_2s = server.ok(
        "universal_auto_capture",
        json!({
            "input": {
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": rpc_2s_out.to_string_lossy(),
                "duration_seconds": 2,
                "auto_start": false,
                "auto_stop": false,
                "auto_upscale": false,
            }
        }),
    );
    assert_eq!(rpc_2s["frames"], json!(30));
    assert_eq!(rpc_2s["duration_limit"]["duration_seconds"], json!(2));
    assert_eq!(
        rpc_2s["duration_limit"]["source"],
        json!("duration_seconds")
    );

    let rpc_long_plan = server.ok(
        "universal_auto_capture",
        json!({
            "input": {
                "action": "plan",
                "source": source.to_string_lossy(),
                "stop_after_seconds": 7200,
            }
        }),
    );
    assert_eq!(rpc_long_plan["duration_limit"]["unbounded"], json!(true));
    assert_eq!(
        rpc_long_plan["duration_limit"]["source"],
        json!("stop_after_seconds")
    );
    assert_eq!(
        rpc_long_plan["automation"]["stop_after_seconds"],
        json!(7200)
    );

    // 5. Explicit stop_after_seconds=2 with auto_stop=false stops cleanly at ~2s
    //    via DurationLimit without being overridden by saved duration_seconds=1.
    let stop_after_out = scratch.dir.join("stop-after-2s.mp4");
    let stop_after_cap = cli(
        &scratch.dir,
        &[
            "--universal-auto-capture",
            &json!({
                "action": "capture",
                "source": source.to_string_lossy(),
                "output": stop_after_out.to_string_lossy(),
                "stop_after_seconds": 2,
                "auto_start": false,
                "auto_stop": false,
                "auto_upscale": false,
            })
            .to_string(),
        ],
    );
    let stop_frames = stop_after_cap["frames"].as_u64().unwrap();
    assert!(
        (29..=32).contains(&stop_frames),
        "stop_after_seconds=2 at 15fps must record ~30 frames (not 15 or 60), got {stop_frames}"
    );
    assert_eq!(
        stop_after_cap["duration_limit"]["source"],
        json!("stop_after_seconds")
    );
    let events = stop_after_cap["automation"]["events"].as_array().unwrap();
    assert!(
        events.iter().any(|e| e["cause"] == json!("duration_limit")),
        "stop_after_seconds must record a duration_limit stop event: {events:?}"
    );
    assert!(stop_after_out.is_file());
}
