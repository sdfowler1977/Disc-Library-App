//! End-to-end tests for custom capture profiles across CLI, runtime settings,
//! real-media capture/recording/streaming execution, scoped failure isolation,
//! built-in delivery profile preservation, and served `--serve` RPC.

use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mkv,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join("custom-capture-profiles-e2e")
            .join(format!("{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch directory");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data);
    cmd.args(args);
    cmd
}

fn run_raw(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("execute disc-library")
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let out = run_raw(data, args);
    assert!(
        out.status.success(),
        "{args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON from {args:?}: {e}\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn profile_op(data: &Path, body: Value) -> Value {
    cli_json(data, &["--custom-capture-profiles", &body.to_string()])
}

fn profile_op_err(data: &Path, body: Value) -> String {
    let out = run_raw(data, &["--custom-capture-profiles", &body.to_string()]);
    assert!(
        !out.status.success(),
        "expected failure for {body}, got success:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Author a real playable H.264 + AC-3 stereo MP4 fixture with in-house encoders.
fn author_real_media_mp4(path: &Path, width: usize, height: usize, frames: usize) {
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 20 },
        keyframe_interval: 4,
        use_cabac: false,
        ..H264EncoderConfig::new(width, height, 30, 2_000)
    };
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("create Mp4Writer");
    writer.set_picture_rate(30_000, 1_001).unwrap();
    writer.set_video_config(enc.avcc_record());
    for i in 0..frames {
        let mut y = vec![0u8; width * height];
        for r in 0..height {
            for c in 0..width {
                y[r * width + c] = ((40 + (c * 140 / width) + (r * 40 / height) + i * 15) % 235) as u8;
            }
        }
        let uv = vec![128u8; (width / 2) * (height / 2)];
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, (i as u64) * 33_367, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write video sample");
    }
    let audio_track = writer.add_audio(AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
    let ac3_stream = ac3::generate_ac3_stream(8, ac3::Ac3Role::Main);
    let packets = ac3::split_syncframes(&ac3_stream).frames;
    assert!(!packets.is_empty());
    for packet in &packets {
        writer.set_audio_frame_samples(audio_track, 1536);
        writer
            .write_audio_sample(audio_track, packet)
            .expect("write audio sample");
    }
    writer.finish().expect("finish Mp4Writer");
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("read local addr").port()
}

fn seed_serve_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("write settings");
}

struct ServedNode {
    port: u16,
    key: String,
    child: Child,
}

impl ServedNode {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_serve_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().expect("capture stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read server address");
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected server startup output: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key"))
            .expect("read server.key")
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn post_mcp(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("connect to --serve");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("set timeout");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("write HTTP head");
        stream.write_all(payload.as_bytes()).expect("write HTTP body");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read HTTP response");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response separator");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let parsed = serde_json::from_slice(&raw[split + 4..]).expect("parse JSON response");
        (status, parsed)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, val) = self.post_mcp(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "MCP {method} HTTP status: {val}");
        val.get("result")
            .unwrap_or_else(|| panic!("MCP {method} missing result: {val}"))
            .clone()
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for ServedNode {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_full_lifecycle_preserves_builtin_delivery_profiles() {
    let s = Scratch::new("lifecycle");
    let export_path = s.dir.join("exported").join("cinema-profile.json");

    // 1. Initial list shows 0 custom profiles and all preserved built-in delivery profiles.
    let initial = cli_json(&s.dir, &["--custom-capture-profiles", "list"]);
    assert_eq!(initial["action"], "list");
    assert_eq!(initial["count"], 0);
    let builtins = initial["delivery_profiles"].as_array().unwrap();
    assert!(
        builtins.len() >= 5,
        "built-in delivery profiles must be preserved: {builtins:?}"
    );
    assert!(builtins.iter().any(|b| b["id"] == "archival-master"));
    assert!(builtins.iter().any(|b| b["id"] == "living-room-1080p"));
    assert!(builtins.iter().any(|b| b["id"] == "portable"));

    // 2. Built-in delivery profiles are protected from creation/rename/deletion collisions.
    let err_create_builtin = profile_op_err(
        &s.dir,
        json!({ "action": "create", "name": "archival-master" }),
    );
    assert!(err_create_builtin.to_ascii_lowercase().contains("built-in"), "{err_create_builtin}");
    let err_del_builtin = profile_op_err(
        &s.dir,
        json!({ "action": "delete", "profile": "living-room-1080p" }),
    );
    assert!(err_del_builtin.to_ascii_lowercase().contains("built-in"), "{err_del_builtin}");

    // 3. Create a custom profile seeded from a built-in delivery profile with fractional fps and custom audio.
    let created = profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Cinema-23976",
            "from_builtin": "living-room-1080p",
            "container": "mkv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "crf",
            "quality": 19,
            "bitrate_kbps": 10000,
            "width": 1280,
            "height": 720,
            "scaling_mode": "fit",
            "scaling_filter": "lanczos",
            "fps_num": 24000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 256
        }),
    );
    assert_eq!(created["action"], "create");
    assert_eq!(created["name"], "Cinema-23976");
    assert_eq!(created["profile"]["fps_text"], "24000/1001");
    assert_eq!(created["profile"]["video"]["scaling_filter"], "lanczos");

    // 4. Duplicate with studio archival overrides.
    let dup = profile_op(
        &s.dir,
        json!({
            "action": "duplicate",
            "profile": "Cinema-23976",
            "new_name": "Archival-Master-Copy",
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac",
            "audio_channels": "surround_5_1",
            "targets": ["studio"]
        }),
    );
    assert_eq!(dup["action"], "duplicate");
    assert_eq!(dup["name"], "Archival-Master-Copy");
    assert_eq!(dup["profile"]["video"]["codec"], "ffv1");
    assert_eq!(dup["profile"]["audio"]["codec"], "flac");
    assert_eq!(dup["profile"]["audio"]["channels"], 6);

    // 5. Rename the duplicated profile.
    let renamed = profile_op(
        &s.dir,
        json!({
            "action": "rename",
            "profile": "Archival-Master-Copy",
            "new_name": "Studio-Archival-51"
        }),
    );
    assert_eq!(renamed["action"], "rename");
    assert_eq!(renamed["from"], "Archival-Master-Copy");
    assert_eq!(renamed["name"], "Studio-Archival-51");

    // 6. Export and verify standalone JSON with zero digital trail + safe path rejection.
    let exported = profile_op(
        &s.dir,
        json!({
            "action": "export",
            "profile": "Studio-Archival-51",
            "path": export_path.to_string_lossy()
        }),
    );
    assert_eq!(exported["action"], "export");
    assert!(exported["bytes"].as_u64().unwrap() > 0);
    assert!(export_path.is_file());
    let exported_text = fs::read_to_string(&export_path).unwrap();
    assert!(exported_text.contains("disc-library.capture-profile"));
    assert!(!exported_text.contains("created_by"));

    // Path traversal on export is refused.
    let traversal_err = profile_op_err(
        &s.dir,
        json!({
            "action": "export",
            "profile": "Studio-Archival-51",
            "path": "../escape.json"
        }),
    );
    assert!(traversal_err.contains(".."), "{traversal_err}");

    // 7. Import under a new name and verify round-trip fidelity.
    let imported = profile_op(
        &s.dir,
        json!({
            "action": "import",
            "path": export_path.to_string_lossy(),
            "new_name": "Imported-Archival-51"
        }),
    );
    assert_eq!(imported["action"], "import");
    assert_eq!(imported["name"], "Imported-Archival-51");
    assert_eq!(imported["profile"]["video"]["codec"], "ffv1");
    assert_eq!(imported["profile"]["audio"]["channels"], 6);

    // 8. Delete removes profile from active list while preserving it in archive.
    let deleted = profile_op(
        &s.dir,
        json!({
            "action": "delete",
            "profile": "Imported-Archival-51"
        }),
    );
    assert_eq!(deleted["action"], "delete");
    assert_eq!(deleted["removed"], true);
    assert!(Path::new(deleted["archived"].as_str().unwrap()).is_file());

    let after = profile_op(&s.dir, json!({ "action": "list" }));
    assert_eq!(after["count"], 2);
}

#[test]
fn real_media_apply_basic_studio_streaming_and_scoped_failures() {
    let s = Scratch::new("real-media");
    let source = s.dir.join("real-source.mp4");
    let basic_out = s.dir.join("basic-out.mp4");
    let studio_out = s.dir.join("studio-out.mkv");
    let stream_out = s.dir.join("stream-out.flv");

    author_real_media_mp4(&source, 96, 64, 6);

    // 1. Ordinary success: Basic capture profile with scaling, fractional fps (30000/1001), H.264 + AAC.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Basic-Scaled-NTSC",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "vbr",
            "bitrate_kbps": 3200,
            "width": 128,
            "height": 80,
            "scaling_mode": "stretch",
            "scaling_filter": "lanczos",
            "fps_num": 30000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    let basic_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Basic-Scaled-NTSC",
            "target": "basic",
            "source": source.to_string_lossy(),
            "output": basic_out.to_string_lossy()
        }),
    );
    assert_eq!(basic_res["action"], "apply");
    assert_eq!(basic_res["target"], "basic");
    assert_eq!(basic_res["applied_settings"]["capture.basic_profile"], "Basic-Scaled-NTSC");
    assert_eq!(basic_res["applied_settings"]["video.fps_num"], 30000);
    assert_eq!(basic_res["applied_settings"]["video.fps_den"], 1001);
    assert_eq!(basic_res["execution"]["frames_encoded"], 6);
    assert_eq!(basic_res["execution"]["width"], 128);
    assert_eq!(basic_res["execution"]["height"], 80);
    assert_eq!(basic_res["execution"]["fps_num"], 30000);
    assert_eq!(basic_res["execution"]["fps_den"], 1001);
    assert!(basic_out.is_file());

    // Parse real MP4 output to confirm real video + audio tracks and exact scaled geometry.
    let mp4_tracks = mp4::read_tracks(&basic_out).expect("parse encoded MP4");
    let vtrack = mp4_tracks.iter().find(|t| t.is_video()).expect("video track");
    let atrack = mp4_tracks.iter().find(|t| !t.is_video()).expect("audio track");
    assert_eq!(vtrack.width, 128);
    assert_eq!(vtrack.height, 80);
    assert_eq!(vtrack.sizes.len(), 6);
    assert!(!atrack.sizes.is_empty());

    // 2. Ordinary success: Studio recording profile with MKV + FFV1 + FLAC + 5.1 surround + 24000/1001 fps.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Studio-FFV1-Surround",
            "targets": ["studio"],
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac",
            "rate_control": "lossless",
            "bitrate_kbps": 20000,
            "width": 64,
            "height": 48,
            "scaling_mode": "stretch",
            "scaling_filter": "bicubic",
            "fps_num": 24000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "surround_5_1",
            "audio_sample_rate_hz": 48000,
            "audio_bit_depth": 24
        }),
    );
    let studio_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Studio-FFV1-Surround",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": studio_out.to_string_lossy()
        }),
    );
    assert_eq!(studio_res["target"], "studio");
    assert_eq!(studio_res["applied_settings"]["capture.studio_profile"], "Studio-FFV1-Surround");
    assert_eq!(studio_res["execution"]["container"], "mkv");
    assert_eq!(studio_res["execution"]["video_codec"], "ffv1");
    assert_eq!(studio_res["execution"]["audio_channels"], 6);
    assert_eq!(studio_res["execution"]["frames_encoded"], 6);
    assert!(studio_out.is_file());
    let parsed_mkv = mkv::read_mkv_media(&studio_out).expect("parse encoded MKV");
    let mkv_video = parsed_mkv
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    assert_eq!(mkv_video.width, 64);
    assert_eq!(mkv_video.height, 48);

    // 3. Ordinary success: Streaming profile (RTMPS + H.264 + AAC CBR) produces real FLV stream bytes.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Stream-RTMPS-CBR",
            "container": "flv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cbr",
            "bitrate_kbps": 4500,
            "keyframe_interval_sec": 2,
            "width": 96,
            "height": 64,
            "scaling_mode": "source",
            "fps_num": 30,
            "fps_den": 1,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 160,
            "stream_protocol": "rtmps",
            "endpoint": "rtmps://ingest.example.invalid/live/streamkey"
        }),
    );
    let stream_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Stream-RTMPS-CBR",
            "target": "streaming",
            "source": source.to_string_lossy(),
            "output": stream_out.to_string_lossy()
        }),
    );
    assert_eq!(stream_res["target"], "streaming");
    assert_eq!(stream_res["applied_settings"]["capture.stream_profile"], "Stream-RTMPS-CBR");
    assert_eq!(stream_res["execution"]["container"], "flv");
    assert_eq!(stream_res["execution"]["stream_protocol"], "rtmps");
    assert_eq!(stream_res["execution"]["frames_encoded"], 6);
    let flv_bytes = fs::read(&stream_out).expect("read FLV output");
    assert!(flv_bytes.starts_with(b"FLV\x01"), "streaming output must carry a real FLV header");

    // 4. Scoped failure: incompatible combinations are rejected without corrupting settings or state.
    let bad_vp8_mp4 = profile_op_err(
        &s.dir,
        json!({
            "action": "create",
            "name": "Bad-VP8-MP4",
            "container": "mp4",
            "video_codec": "vp8",
            "audio_codec": "aac"
        }),
    );
    assert!(
        bad_vp8_mp4.to_ascii_lowercase().contains("vp8"),
        "expected scoped VP8/MP4 error: {bad_vp8_mp4}"
    );

    let bad_flac_flv = profile_op_err(
        &s.dir,
        json!({
            "action": "create",
            "name": "Bad-FLAC-FLV",
            "container": "flv",
            "video_codec": "h264",
            "audio_codec": "flac"
        }),
    );
    assert!(
        bad_flac_flv.to_ascii_lowercase().contains("flv"),
        "expected scoped FLAC/FLV error: {bad_flac_flv}"
    );

    // Applying studio-only FFV1/FLAC profile to streaming or basic fails cleanly with scoped error.
    let bad_stream_apply = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Studio-FFV1-Surround",
            "target": "streaming",
            "stream_protocol": "rtmps"
        }),
    );
    assert!(
        bad_stream_apply.to_ascii_lowercase().contains("streaming")
            || bad_stream_apply.to_ascii_lowercase().contains("not enabled"),
        "{bad_stream_apply}"
    );

    // Even when a profile enables all targets, applying an incompatible FFV1/FLAC profile to streaming is rejected.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "AllTargets-FFV1",
            "targets": ["basic", "studio", "streaming"],
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac"
        }),
    );
    let bad_codec_stream = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "AllTargets-FFV1",
            "target": "streaming",
            "stream_protocol": "rtmps"
        }),
    );
    assert!(
        bad_codec_stream.to_ascii_lowercase().contains("incompatible"),
        "{bad_codec_stream}"
    );
    let bad_codec_basic = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "AllTargets-FFV1",
            "target": "basic"
        }),
    );
    assert!(
        bad_codec_basic.to_ascii_lowercase().contains("incompatible"),
        "{bad_codec_basic}"
    );

    // Verify previously applied streaming & basic profiles in studio.json were NOT mutated by scoped failures.
    let active_stream = cli_json(&s.dir, &["--settings-get", "capture.stream_profile"]);
    assert_eq!(active_stream["value"], "Stream-RTMPS-CBR");
    let active_basic = cli_json(&s.dir, &["--settings-get", "capture.basic_profile"]);
    assert_eq!(active_basic["value"], "Basic-Scaled-NTSC");
}

#[test]
fn served_rpc_advertises_executes_ordinary_and_isolates_scoped_failure() {
    let s = Scratch::new("served-rpc");
    let source = s.dir.join("rpc-source.mp4");
    let output = s.dir.join("rpc-recorded.mp4");
    author_real_media_mp4(&source, 64, 48, 5);

    let server = ServedNode::start(&s.dir);

    // 1. tools/list advertises custom_capture_profiles with strict schema.
    let tools = server.rpc("tools/list", json!({}));
    let list = tools["tools"].as_array().expect("tools array");
    let tool = list
        .iter()
        .find(|t| t["name"] == "custom_capture_profiles")
        .expect("custom_capture_profiles registered on /mcp");
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
    assert!(tool["inputSchema"]["properties"]["container"].is_object());
    assert!(tool["inputSchema"]["properties"]["fps_num"].is_object());
    assert!(tool["inputSchema"]["properties"]["audio_channels"].is_object());

    // 2. Ordinary success over served RPC: create + apply + real-media record.
    let create_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "create",
            "name": "RPC-Broadcast",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "vbr",
            "bitrate_kbps": 3000,
            "width": 96,
            "height": 64,
            "scaling_mode": "stretch",
            "scaling_filter": "lanczos",
            "fps_num": 30000,
            "fps_den": 1001,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    assert_ne!(create_resp["isError"], json!(true), "{create_resp}");
    let created_payload: Value =
        serde_json::from_str(create_resp["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(created_payload["name"], "RPC-Broadcast");

    // 3. Scoped failure over served RPC: incompatible container+codec returns isError without breaking the server.
    let fail_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "create",
            "name": "RPC-Bad-Combo",
            "container": "webm",
            "video_codec": "h264",
            "audio_codec": "aac"
        }),
    );
    assert_eq!(fail_resp["isError"], json!(true), "incompatible WebM/H.264 must fail: {fail_resp}");

    // 4. Server remains healthy and executes real-media recording via RPC immediately after the scoped failure.
    let record_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "record",
            "profile": "RPC-Broadcast",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy()
        }),
    );
    assert_ne!(record_resp["isError"], json!(true), "{record_resp}");
    let rec_payload: Value =
        serde_json::from_str(record_resp["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(rec_payload["action"], "record");
    assert_eq!(rec_payload["frames_encoded"], 5);
    assert_eq!(rec_payload["width"], 96);
    assert_eq!(rec_payload["height"], 64);
    assert!(output.is_file());
    let tracks = mp4::read_tracks(&output).expect("parse RPC recorded MP4");
    assert_eq!(tracks.iter().find(|t| t.is_video()).unwrap().width, 96);
}

#[test]
fn overwrite_atomic_publish_apply_rollback_and_scaling_mode_persistence() {
    let s = Scratch::new("atomic-rollback-scaling");
    let real_source = s.dir.join("real-source.mp4");
    let corrupt_source = s.dir.join("corrupt-source.mp4");
    let existing_output = s.dir.join("existing-output.mp4");
    let sentinel = b"PREEXISTING-SENTINEL-OUTPUT-PAYLOAD";

    author_real_media_mp4(&real_source, 96, 64, 5);
    fs::write(&corrupt_source, b"not-an-mp4-at-all").expect("write corrupt source");
    fs::write(&existing_output, sentinel).expect("write sentinel destination");

    // 1. Create and apply Baseline-Fit profile (scaling_mode = "fit").
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Baseline-Fit",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 128,
            "height": 80,
            "scaling_mode": "fit",
            "scaling_filter": "bicubic",
            "fps_num": 30000,
            "fps_den": 1001,
            "bitrate_kbps": 3000,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    let base_applied = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Baseline-Fit",
            "target": "all"
        }),
    );
    assert_eq!(base_applied["applied_settings"]["video.scaling_mode"], "fit");
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );
    let cap_settings_base = fs::read_to_string(s.dir.join("capture-settings"))
        .expect("capture-settings written after apply");
    assert!(
        cap_settings_base.contains("cap.basic.scaling_mode=fit"),
        "basic scaling_mode must persist in capture-settings:\n{cap_settings_base}"
    );
    assert!(
        cap_settings_base.contains("cap.adv.scaling_mode=fit"),
        "studio scaling_mode must persist in capture-settings:\n{cap_settings_base}"
    );

    // 2. Create Candidate-Upscale profile (scaling_mode = "upscale").
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Candidate-Upscale",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 128,
            "height": 96,
            "scaling_mode": "upscale",
            "scaling_filter": "lanczos",
            "fps_num": 30,
            "fps_den": 1,
            "bitrate_kbps": 3500,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );

    // 3. Apply with source-only or output-only fails BEFORE persisting settings.
    let err_src_only = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "source": real_source.to_string_lossy()
        }),
    );
    assert!(
        err_src_only.contains("source") && err_src_only.contains("output"),
        "{err_src_only}"
    );
    let err_out_only = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "output": existing_output.to_string_lossy()
        }),
    );
    assert!(
        err_out_only.contains("source") && err_out_only.contains("output"),
        "{err_out_only}"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "capture.studio_profile"])["value"],
        "Baseline-Fit"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );

    // 4. Record with overwrite=true and malformed source fails without deleting existing output.
    let err_bad_record = profile_op_err(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "source": corrupt_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert!(!err_bad_record.is_empty());
    assert_eq!(
        fs::read(&existing_output).expect("existing output must remain intact"),
        sentinel
    );
    // Scoped failure isolation: unrelated list succeeds immediately afterwards.
    let listed = profile_op(&s.dir, json!({ "action": "list" }));
    assert_eq!(listed["count"], 2);

    // 5. Apply with overwrite=true and malformed source rolls back settings AND preserves existing output.
    let err_bad_apply = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "all",
            "source": corrupt_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert!(
        err_bad_apply.to_ascii_lowercase().contains("mp4"),
        "expected media decode error on bad apply, got: {err_bad_apply}"
    );
    assert_eq!(
        fs::read(&existing_output).expect("existing output must remain intact after failed apply"),
        sentinel
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "capture.studio_profile"])["value"],
        "Baseline-Fit"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );
    let cap_settings_after_fail = fs::read_to_string(s.dir.join("capture-settings"))
        .expect("capture-settings rolled back");
    assert!(cap_settings_after_fail.contains("cap.adv.scaling_mode=fit"));
    assert!(!cap_settings_after_fail.contains("cap.adv.scaling_mode=upscale"));

    // 6. Apply with overwrite=true and a real playable source succeeds, atomically replaces output,
    // persists scaling_mode="upscale", and leaves zero staging files behind.
    let ok_apply = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "all",
            "source": real_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert_eq!(ok_apply["applied_settings"]["video.scaling_mode"], "upscale");
    assert_eq!(ok_apply["execution"]["frames_encoded"], 5);
    assert_eq!(ok_apply["execution"]["width"], 128);
    assert_eq!(ok_apply["execution"]["height"], 96);
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "upscale"
    );
    let cap_settings_ok = fs::read_to_string(s.dir.join("capture-settings"))
        .expect("capture-settings updated");
    assert!(cap_settings_ok.contains("cap.basic.scaling_mode=upscale"));
    assert!(cap_settings_ok.contains("cap.adv.scaling_mode=upscale"));

    let tracks = mp4::read_tracks(&existing_output).expect("replaced output is a valid MP4");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert_eq!(vtrack.width, 128);
    assert_eq!(vtrack.height, 96);
    for entry in fs::read_dir(&s.dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(".tmp."),
            "no staging temp file may remain after atomic publish: {name}"
        );
    }
}
