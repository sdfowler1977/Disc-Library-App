//! Live capture and recording performance monitoring across the four
//! operator surfaces: the command line refuses unrecorded status reads and
//! unknown fields while answering threshold patches through both the flat
//! and the nested spellings; a real recording reports honest render,
//! encoder, write-lag, dropped-frame and underrun measurements and leaves a
//! measurements-only diagnostic summary next to the media; fired warnings
//! never stop or discard the recording; the served `--serve` MCP/RPC tool
//! carries the same closed schema and isolates scoped failures; and the
//! operations panel declares the operation with a valid content digest.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

struct Scratch(PathBuf);

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &'static str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        // Lane rule: every test artifact stays under this worktree's bloat/
        // directory, next to the build tree cargo itself uses.
        let root = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("target")
            });
        let dir = root.join(format!(
            "capture-performance-e2e-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is made");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data directory is made");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn verify_picture(path: &Path) {
    use disc_library::media_pipeline::{h264::BaselineH264Decoder, mp4};
    let tracks = mp4::read_tracks(path).expect("read recording");
    let video = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert!(!video.sizes.is_empty());
    let mut file = fs::File::open(path).unwrap();
    let bytes = mp4::read_sample(&mut file, video, 0).expect("read picture");
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    decoder
        .decode_avcc_sample_checked(&bytes)
        .expect("decode recorded picture");
    assert_eq!(
        (decoder.width(), decoder.height()),
        (video.width as usize, video.height as usize)
    );
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    for key in [
        "DISC_LIBRARY_DATA",
        "DISC_LIVE_HOME",
        "DISC_NODE_HOME",
        "DISC_CLIENT_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "HOME",
    ] {
        command.env_remove(key);
    }
    command.env("DISC_LIBRARY_DATA", data);
    if !display_available() {
        command.env_remove("DISPLAY");
    }
    command
}

fn display_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| !disc_os_ffi::capture_devices::enumerate_monitors().is_empty())
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

fn cp_ok(data: &Path, request: Value) -> Value {
    let output = command(data)
        .args(["--capture-performance", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the command line refused a valid request {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "the reply parses: {error}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cp_err(data: &Path, request: Value) -> String {
    let output = command(data)
        .args(["--capture-performance", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the command line accepted an invalid request {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn settings_set(data: &Path, key: &str, value: &str) {
    let output = command(data)
        .args(["--settings-set", &format!("{key}={value}")])
        .output()
        .expect("the settings command runs");
    assert!(
        output.status.success(),
        "the settings command set {key}={value}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

// ---------------------------------------------------------------------------
// The served tool
// ---------------------------------------------------------------------------

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Write the connections file the headless server reads, with the served
/// endpoint switched on. The server refuses to start until one is enabled.
fn seed_connections(data: &Path) {
    // The rows are positional: the served endpoint is the tenth.
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the connections file is written");
}

fn server(data: &Path) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let mut child = command(data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product serves");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server announces its address");
    let address = line.trim().to_string();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "the server did not serve on loopback: {address:?}"
    );
    let key = fs::read_to_string(data.join("server.key"))
        .unwrap_or_else(|error| panic!("the bearer key is written: {error}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let stream = TcpStream::connect(("127.0.0.1", port)).expect("the server accepts");
    stream
        .set_read_timeout(Some(Duration::from_secs(90)))
        .unwrap();
    let mut writer =
        std::io::BufWriter::new(stream.try_clone().expect("the connection is duplicated"));
    write!(
        writer,
        "POST /mcp HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nauthorization: Bearer {key}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("the request is written");
    writer.flush().expect("the request is flushed");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .expect("the status line arrives");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|part| part.parse().ok())
        .unwrap_or(0);
    let mut length = 0_usize;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).expect("a header arrives");
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0_u8; length];
    if length > 0 {
        std::io::Read::read_exact(&mut reader, &mut body).expect("the whole body arrives");
    }
    assert_eq!(
        code,
        200,
        "the server answered {code}: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).unwrap_or_else(|error| {
        panic!(
            "the reply parses: {error}: {}",
            String::from_utf8_lossy(&body)
        )
    })
}

/// One tools/call that must succeed, answered with its structured content.
fn rpc_ok(server: &Server, name: &str, args: Value) -> Value {
    let called = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": args}
        }),
    );
    let result = &called["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "the served {name} call succeeds: {}",
        result["content"][0]["text"]
    );
    result["structuredContent"].clone()
}

/// One tools/call that must fail, answered with its error text.
fn rpc_err(server: &Server, name: &str, args: Value) -> String {
    let called = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": args}
        }),
    );
    let result = &called["result"];
    assert_eq!(
        result["isError"],
        json!(true),
        "the served {name} call fails with a scoped error: {called}"
    );
    result["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

// ---------------------------------------------------------------------------
// The command line surface
// ---------------------------------------------------------------------------

#[test]
fn the_idle_surface_reports_thresholds_and_refuses_an_unrecorded_status() {
    let scratch = Scratch::new("idle");
    let data = scratch.data();

    // No capture has ever run in this data directory: status and summary
    // refuse honestly instead of inventing a record.
    let status_err = cp_err(&data, json!({"action": "status"}));
    assert!(
        status_err.contains("no recorded status"),
        "the unrecorded status refusal is scoped: {status_err}"
    );
    let summary_err = cp_err(&data, json!({"action": "summary"}));
    assert!(
        summary_err.contains("no recorded summary"),
        "the unrecorded summary refusal is scoped: {summary_err}"
    );

    // The threshold levels answer even with nothing recorded: the runtime
    // settings carry them, and no capture is active.
    let thresholds = cp_ok(&data, json!({"action": "thresholds"}));
    assert_eq!(thresholds["operation"], "capture_performance");
    assert_eq!(thresholds["action"], "thresholds");
    assert_eq!(thresholds["active"], false);
    assert_eq!(thresholds["frames"], 0);
    for field in [
        "cpu_warn_percent",
        "cpu_critical_percent",
        "memory_warn_percent",
        "memory_critical_percent",
        "encoder_ms_warn",
        "encoder_ms_critical",
        "render_ms_warn",
        "render_ms_critical",
        "write_lag_ms_warn",
        "write_lag_ms_critical",
        "dropped_frames_warn",
        "dropped_frames_critical",
        "audio_underruns_warn",
        "audio_underruns_critical",
        "window_frames",
        "ring_capacity",
    ] {
        assert!(
            thresholds["thresholds"][field].is_number(),
            "the idle threshold view carries {field}: {thresholds}"
        );
    }

    // Scoped refusals: an unknown action, an unknown field, a negative
    // level, a self-contradicting level pair and a non-numeric level each
    // fail on their own without touching the recorded state.
    let unknown_action = cp_err(&data, json!({"action": "nonsense"}));
    assert!(
        unknown_action.contains("has no nonsense action"),
        "the unknown action refusal names the action: {unknown_action}"
    );
    let unknown_field = cp_err(&data, json!({"action": "thresholds", "nonsense": 1}));
    assert!(
        unknown_field.contains("has no nonsense field"),
        "the unknown field refusal names the field: {unknown_field}"
    );
    let negative = cp_err(
        &data,
        json!({"action": "thresholds", "dropped_frames_warn": -5}),
    );
    assert!(
        negative.contains("at least zero"),
        "the negative level refusal is scoped: {negative}"
    );
    let contradicted = cp_err(
        &data,
        json!({"action": "thresholds", "cpu_warn_percent": 95.0, "cpu_critical_percent": 90.0}),
    );
    assert!(
        contradicted.contains("cpu_warn_percent"),
        "the contradicting level refusal names the field: {contradicted}"
    );
    let not_a_number = cp_err(
        &data,
        json!({"action": "thresholds", "cpu_warn_percent": "hot"}),
    );
    assert!(
        not_a_number.contains("must be a number"),
        "the non-numeric level refusal is scoped: {not_a_number}"
    );

    // The refusals changed nothing: the levels are still the defaults.
    let after = cp_ok(&data, json!({"action": "thresholds"}));
    assert_eq!(after["thresholds"]["cpu_warn_percent"], 70.0);
    assert_eq!(after["thresholds"]["encoder_ms_warn"], 33.0);
}

#[test]
fn malformed_persisted_status_is_refused_without_disrupting_other_requests() {
    let scratch = Scratch::new("malformed-status");
    let data = scratch.data();
    let path = data.join("capture_performance.json");
    fs::write(&path, br#"{"active":true}"#).unwrap();
    let error = cp_err(&data, json!({"action": "status"}));
    assert!(
        error.contains("capture_performance") && error.contains("status"),
        "{error}"
    );

    seed_connections(&data);
    let server = server(&data);
    rpc_ok(&server, "capture_performance", json!({"action": "reset"}));
    let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    record["status"]["ok"] = json!(false);
    fs::write(&path, record.to_string()).unwrap();
    let error = rpc_err(&server, "capture_performance", json!({"action": "status"}));
    assert!(
        error.contains("capture_performance") && error.contains("status"),
        "{error}"
    );
    let summary = rpc_ok(&server, "capture_performance", json!({"action": "summary"}));
    assert_eq!(summary["frames"], 0);
    assert!(rpc_ok(&server, "stream_health", json!({"action": "status"})).is_object());

    rpc_ok(&server, "capture_performance", json!({"action": "reset"}));
    let status = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(status["ok"], true);
    assert_eq!(status["active"], false);
    assert_eq!(status["source"], "persisted");
}

#[test]
fn malformed_persisted_summary_is_refused_without_disrupting_other_requests() {
    let scratch = Scratch::new("malformed-summary");
    let data = scratch.data();
    let path = data.join("capture_performance.json");
    // Exact incomplete fabricated summary record: must be refused, never
    // returned with ok:true.
    fs::write(
        &path,
        br#"{"active":false,"summary":{"ok":true,"operation":"capture_performance","action":"summary","frames":0}}"#,
    )
    .unwrap();
    let error = cp_err(&data, json!({"action": "summary"}));
    assert!(
        error.contains("capture_performance") && error.contains("summary"),
        "{error}"
    );

    seed_connections(&data);
    let server = server(&data);
    let error = rpc_err(&server, "capture_performance", json!({"action": "summary"}));
    assert!(
        error.contains("capture_performance") && error.contains("summary"),
        "{error}"
    );
    // Scoped failure isolation: unrelated operations stay healthy.
    assert!(rpc_ok(&server, "stream_health", json!({"action": "status"})).is_object());

    // After a valid reset, corrupting only the summary must refuse summary
    // while keeping the valid status and unrelated operations working.
    rpc_ok(&server, "capture_performance", json!({"action": "reset"}));
    let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    record["summary"]["measured"]["encoder_ms"] = json!(true);
    fs::write(&path, record.to_string()).unwrap();
    let error = rpc_err(&server, "capture_performance", json!({"action": "summary"}));
    assert!(
        error.contains("capture_performance") && error.contains("summary"),
        "{error}"
    );
    let status = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(status["frames"], 0);
    assert_eq!(status["source"], "persisted");
    assert!(rpc_ok(&server, "stream_health", json!({"action": "status"})).is_object());

    // A fresh reset restores a valid persisted summary.
    rpc_ok(&server, "capture_performance", json!({"action": "reset"}));
    let summary = rpc_ok(&server, "capture_performance", json!({"action": "summary"}));
    assert_eq!(summary["ok"], true);
    assert_eq!(summary["active"], false);
    assert_eq!(summary["source"], "persisted");
    assert_eq!(summary["frames"], 0);
}

#[test]
fn threshold_patches_round_trip_through_flat_and_nested_spellings() {
    let scratch = Scratch::new("patch");
    let data = scratch.data();

    // The flat spellings the settings panel binds update the levels.
    let flat = cp_ok(
        &data,
        json!({
            "action": "thresholds",
            "cpu_warn_percent": 42.0,
            "encoder_ms_warn": 12.5,
            "dropped_frames_warn": 9
        }),
    );
    assert_eq!(flat["thresholds"]["cpu_warn_percent"], 42.0);
    assert_eq!(flat["thresholds"]["encoder_ms_warn"], 12.5);
    assert_eq!(flat["thresholds"]["dropped_frames_warn"], 9);

    // The nested object carries the same levels.
    let nested = cp_ok(
        &data,
        json!({
            "action": "thresholds",
            "thresholds": {"render_ms_warn": 21.0, "window_frames": 12}
        }),
    );
    assert_eq!(nested["thresholds"]["render_ms_warn"], 21.0);
    assert_eq!(nested["thresholds"]["window_frames"], 12);
    // The previous patch survives: the registry keeps every level.
    assert_eq!(nested["thresholds"]["cpu_warn_percent"], 42.0);

    // When one request carries both spellings, the flat fields win.
    let both = cp_ok(
        &data,
        json!({
            "action": "thresholds",
            "thresholds": {"encoder_ms_warn": 99.0},
            "encoder_ms_warn": 7.0
        }),
    );
    assert_eq!(
        both["thresholds"]["encoder_ms_warn"], 7.0,
        "the flat spelling wins when a request carries both: {both}"
    );

    // A reset persists a fresh record built from the registry, and the
    // status read from another process carries the patched levels.
    let reset = cp_ok(&data, json!({"action": "reset"}));
    assert_eq!(reset["reset"], true);
    let status = cp_ok(&data, json!({"action": "status"}));
    assert_eq!(status["source"], "persisted");
    assert_eq!(status["frames"], 0);
    assert_eq!(status["thresholds"]["cpu_warn_percent"], 42.0);
    assert_eq!(status["thresholds"]["encoder_ms_warn"], 7.0);

    // The enable and disable actions flip the recorded switch and report it.
    let disabled = cp_ok(&data, json!({"action": "disable"}));
    assert_eq!(disabled["enabled"], false);
    let enabled = cp_ok(&data, json!({"action": "enable"}));
    assert_eq!(enabled["enabled"], true);
}

// ---------------------------------------------------------------------------
// Real media
// ---------------------------------------------------------------------------

// File-backed Studio capture uses the same live compositor and output writer
// when the host session has no available desktop. Feed a playable elementary
// video stream through the product's media reader, never canned measurements.
fn start_media_scene(server: &Server, data: &Path, name: &str) -> Value {
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    // The file is the only source. Do not open a microphone or wait for
    // another session to release an unrelated desktop audio device.
    for key in ["audio.mic_device_1", "audio.desktop_device_1"] {
        rpc_ok(server, "settings_set", json!({"key":key, "value":"Disabled"}));
    }
    let video = data.join("source.m2v");
    fs::write(
        &video,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 160,
            height: 96,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 90,
            telecined: false,
            letterboxed: false,
            luma_level: 112,
        }),
    )
    .unwrap();
    rpc_ok(
        server,
        "scene_new",
        json!({"name":"Performance","width":160,"height":96}),
    );
    rpc_ok(
        server,
        "source_switch",
        json!({"kind":"media","id":video,"scene":"Performance"}),
    );
    rpc_ok(
        server,
        "capture_start",
        json!({"name":name,"scene":"Performance"}),
    )
}

fn record_clip(data: &Path, name: &str, block_summary: bool) -> PathBuf {
    let media = if display_available() {
        let path = data.join(format!("{name}.mp4"));
        if block_summary {
            fs::create_dir(path.with_extension("capture-performance.json")).unwrap();
        }
        let output = command(data)
            .args(["--capture-test", path.to_str().unwrap(), "2"])
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.status.success() && text.contains("Captured"),
            "{text}"
        );
        assert!(
            text.contains("moov=true") && text.contains("mdat=true"),
            "{text}"
        );
        path
    } else {
        seed_connections(data);
        let server = server(data);
        let started = start_media_scene(&server, data, name);
        let directory = Path::new(started["output_directory"].as_str().unwrap());
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let path = loop {
            let path = fs::read_dir(directory)
                .unwrap()
                .flatten()
                .map(|entry| entry.path())
                .find(|p| p.extension().is_some_and(|ext| ext == "mp4"));
            if let Some(path) = path {
                break path;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no recording in {directory:?}"
            );
            thread::sleep(Duration::from_millis(50));
        };
        if block_summary {
            fs::create_dir(path.with_extension("capture-performance.json")).unwrap();
        }
        thread::sleep(Duration::from_secs(2));
        let stopped = rpc_ok(&server, "capture_stop", json!({}));
        assert_eq!(stopped["output"].as_str().unwrap(), path.to_str().unwrap());
        path
    };
    verify_picture(&media);
    media
}

#[test]
fn a_real_recording_reports_metrics_and_writes_the_diagnostic_sidecar() {
    let scratch = Scratch::new("record");
    let data = scratch.data();
    // The operator asks for a diagnostic summary next to the media.
    settings_set(&data, "capture_performance.record_summary", "true");

    let out = record_clip(&data, "proof", false);
    let sidecar = out.with_extension("capture-performance.json");
    let sidecar_text = fs::read_to_string(&sidecar).expect("the sidecar reads");
    let summary: Value = serde_json::from_str(&sidecar_text).expect("the sidecar parses");
    assert_eq!(summary["ok"], json!(true));
    assert_eq!(summary["operation"], "capture_performance");
    assert!(
        summary["frames"].as_u64().unwrap_or(0) >= 1,
        "the summary counts real frames: {summary}"
    );
    assert!(
        summary["thresholds"].is_object(),
        "the summary carries its levels"
    );
    assert!(
        summary["warnings"].is_object(),
        "the summary carries its warnings"
    );
    assert!(
        summary["measured"].is_object(),
        "the summary carries its measurement flags"
    );
    assert!(
        !sidecar_text.contains(&scratch.0.display().to_string()),
        "the sidecar leaks the scratch path: {sidecar_text}"
    );

    // The persisted record answers status and summary from another process.
    let status = cp_ok(&data, json!({"action": "status"}));
    assert_eq!(status["operation"], "capture_performance");
    assert_eq!(status["source"], "persisted");
    assert_eq!(status["active"], false);
    for key in [
        "cpu_load_percent",
        "memory_load_percent",
        "render_ms",
        "encoder_ms",
        "write_lag_ms",
    ] {
        assert_eq!(status["measured"][key], true, "{key} missing from {status}");
        assert!(
            status["latest"][key].is_number(),
            "missing latest {key}: {status}"
        );
    }
    assert!(
        status["frames"].as_u64().unwrap_or(0) >= 1,
        "the record counts frames: {status}"
    );
    assert!(
        status["dropped_frames"].is_number() && status["audio_underruns"].is_number(),
        "the record counts drops and underruns: {status}"
    );
    assert!(status["thresholds"].is_object());
    let summary_view = cp_ok(&data, json!({"action": "summary"}));
    assert_eq!(summary_view["source"], "persisted");
    assert!(
        summary_view["frames"].as_u64().unwrap_or(0) >= 1,
        "the persisted summary counts frames: {summary_view}"
    );
}

#[test]
fn unavailable_sidecar_leaves_playable_media_and_a_scoped_diagnostic() {
    let scratch = Scratch::new("blocked-sidecar");
    let data = scratch.data();
    settings_set(&data, "capture_performance.record_summary", "true");
    settings_set(&data, "capture_performance.sample_every_frames", "2");
    let media = record_clip(&data, "recording", true);
    assert!(media.with_extension("capture-performance.json").is_dir());
    let summary = cp_ok(&data, json!({"action": "summary"}));
    assert!(summary["sidecar_error"].is_string());
    assert_eq!(summary["active"], false);
    assert_eq!(
        summary["memory_load_percent"]["samples"].as_u64().unwrap(),
        summary["frames"].as_u64().unwrap().div_ceil(2)
    );
    let status = cp_ok(&data, json!({"action": "status"}));
    assert_eq!(status["frames"], summary["frames"]);
}

#[test]
fn warnings_never_stop_the_recording() {
    let scratch = Scratch::new("warn");
    let data = scratch.data();
    // An encoder level of zero fires on every frame: the recording must
    // complete anyway, carrying the warnings in its diagnostic summary.
    settings_set(&data, "capture_performance.encoder_ms_warn", "0");
    settings_set(&data, "capture_performance.record_summary", "true");

    let out = record_clip(&data, "noisy", false);
    let sidecar = out.with_extension("capture-performance.json");
    let summary: Value =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("the sidecar reads"))
            .expect("the sidecar parses");
    let warnings = summary["warnings"]["history"]
        .as_array()
        .unwrap_or_else(|| panic!("the summary keeps its warning history: {summary}"));
    assert!(
        !warnings.is_empty(),
        "the zero encoder level fires a warning: {summary}"
    );
    assert!(
        warnings.iter().any(|w| w["metric"] == "encoder_ms"),
        "the zero encoder level fires an encoder_ms warning: {summary}"
    );
    for warning in warnings {
        assert!(
            warning["metric"].as_str().is_some_and(|m| !m.is_empty()),
            "the fired warning names its metric: {warning}"
        );
        assert!(
            warning["severity"]
                .as_str()
                .is_some_and(|s| s == "warning" || s == "critical"),
            "the fired warning carries a severity: {warning}"
        );
        assert!(
            warning["message"].as_str().is_some_and(|m| !m.is_empty()),
            "the fired warning carries a message: {warning}"
        );
    }

    // The record survives the warnings: the status read reports them.
    let status = cp_ok(&data, json!({"action": "status"}));
    assert!(
        status["warnings"]["total"].as_u64().unwrap_or(0) >= 1,
        "the record counts the fired warnings: {status}"
    );
}

// ---------------------------------------------------------------------------
// The served tool
// ---------------------------------------------------------------------------

#[test]
fn the_served_tool_carries_a_closed_schema_and_isolates_scoped_failures() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    seed_connections(&data);
    let server = server(&data);

    let tools = post(
        server.port,
        &server.key,
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}),
    );
    let listed = tools["result"]["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let tool = listed
        .iter()
        .find(|tool| tool["name"] == "capture_performance")
        .cloned()
        .unwrap_or_else(|| panic!("the served tool list carries capture_performance: {listed:?}"));

    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"], false,
        "the served schema is closed"
    );
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let actions: Vec<String> = actions
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for expected in [
        "status",
        "thresholds",
        "enable",
        "disable",
        "reset",
        "summary",
    ] {
        assert!(
            actions.iter().any(|action| action == expected),
            "the served schema declares {expected}: {actions:?}"
        );
    }
    // The flat threshold fields the panel binds are declared, and the
    // percentage levels enforce the physical [0, 100] range while the
    // millisecond and count levels carry no invented ceiling.
    for field in [
        "cpu_warn_percent",
        "cpu_critical_percent",
        "memory_warn_percent",
        "memory_critical_percent",
        "encoder_ms_warn",
        "encoder_ms_critical",
        "render_ms_warn",
        "render_ms_critical",
        "write_lag_ms_warn",
        "write_lag_ms_critical",
        "dropped_frames_warn",
        "dropped_frames_critical",
        "audio_underruns_warn",
        "audio_underruns_critical",
        "window_frames",
        "ring_capacity",
    ] {
        let prop = &schema["properties"][field];
        assert!(prop.is_object(), "the served schema declares {field}");
        if field.ends_with("_percent") {
            assert_eq!(
                prop.get("maximum"),
                Some(&json!(100)),
                "percentage field {field} must enforce the physical 100% bound"
            );
        } else {
            assert!(
                prop.get("maximum").is_none(),
                "field {field} carries no artificial ceiling"
            );
        }
    }
    // The nested thresholds object is declared and closed.
    assert_eq!(
        schema["properties"]["thresholds"]["additionalProperties"],
        false
    );

    // The unrecorded status refuses with a scoped error over the wire...
    let unrecorded = rpc_err(&server, "capture_performance", json!({"action": "status"}));
    assert!(
        unrecorded.contains("no recorded status"),
        "the served unrecorded refusal is scoped: {unrecorded}"
    );
    // ...a reset records a clean state...
    let reset = rpc_ok(&server, "capture_performance", json!({"action": "reset"}));
    assert_eq!(reset["reset"], true);
    // ...and the status then answers from the persisted record.
    let status = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(status["source"], "persisted");
    assert_eq!(status["frames"], 0);

    // A threshold patch answers over the wire.
    let patched = rpc_ok(
        &server,
        "capture_performance",
        json!({"action": "thresholds", "cpu_warn_percent": 55.0}),
    );
    assert_eq!(patched["thresholds"]["cpu_warn_percent"], 55.0);

    // Scoped failure isolation on the same live server: an unknown action
    // fails locally without affecting subsequent valid calls.
    let bad_action = rpc_err(
        &server,
        "capture_performance",
        json!({"action": "nonsense"}),
    );
    assert!(
        bad_action.contains("has no nonsense action"),
        "the served unknown-action refusal names the action: {bad_action}"
    );
    let after = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(
        after["source"], "persisted",
        "capture_performance stays healthy after a scoped failure: {after}"
    );

    // An unrelated operation remains unaffected.
    let unrelated = rpc_ok(&server, "stream_health", json!({"action": "status"}));
    assert!(
        unrelated.is_object(),
        "unrelated operations remain available: {unrelated}"
    );
}

#[test]
fn the_served_capture_records_frames_and_a_summary_over_rpc() {
    let scratch = Scratch::new("rpc-capture");
    let data = scratch.data();
    seed_connections(&data);
    let server = server(&data);
    // The operator asks the served settings for a diagnostic summary next
    // to the recorded media.
    rpc_ok(
        &server,
        "settings_set",
        json!({"key": "capture_performance.record_summary", "value": "true"}),
    );

    start_media_scene(&server, &data, "perf-proof");
    // A slow source can still be initializing when capture_start returns.
    // The first request must already address this recording, without a retry.
    let initial = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(initial["source"], "live");
    assert_eq!(initial["active"], true);
    // A scoped refusal during recording must leave the same capture running.
    let refusal = rpc_err(
        &server,
        "capture_performance",
        json!({
            "action": "thresholds", "window_frames": 0
        }),
    );
    assert!(refusal.contains("window_frames"), "{refusal}");
    let updated = rpc_ok(
        &server,
        "capture_performance",
        json!({
            "action": "thresholds", "window_frames": 1, "encoder_ms_warn": 0.0
        }),
    );
    assert_eq!(updated["active"], true);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let live = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
        assert_eq!(live["source"], "live");
        assert_eq!(live["active"], true);
        if live["warnings"]["active"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["metric"] == "encoder_ms")
        {
            assert!(live["latest"]["encoder_ms"].is_number());
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "missing live warning: {live}"
        );
        thread::sleep(Duration::from_millis(100));
    }
    let stopped = rpc_ok(&server, "capture_stop", json!({}));
    let output = stopped["output"]
        .as_str()
        .unwrap_or_else(|| panic!("the stop reports the recorded media: {stopped}"));
    let media = PathBuf::from(output);
    assert!(
        media.is_file(),
        "the served recording lands on disk: {output}"
    );
    verify_picture(&media);

    // The monitor watched the served recording: the persisted record
    // counts its frames and carries the summary.
    let status = rpc_ok(&server, "capture_performance", json!({"action": "status"}));
    assert_eq!(status["operation"], "capture_performance");
    assert_eq!(status["active"], false);
    assert_eq!(status["audio_underruns"], 0, "video-only recording");
    assert!(
        status["frames"].as_u64().unwrap_or(0) >= 1,
        "the served recording reports live frames: {status}"
    );
    assert!(status["thresholds"].is_object());
    let summary = rpc_ok(&server, "capture_performance", json!({"action": "summary"}));
    assert!(
        summary["frames"].as_u64().unwrap_or(0) >= 1,
        "the served recording reports its summary: {summary}"
    );

    // The diagnostic sidecar rode next to the served media.
    let stem = media
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("capture")
        .to_owned();
    let sidecar = media
        .parent()
        .unwrap_or(data.as_path())
        .join(format!("{stem}.capture-performance.json"));
    assert!(
        sidecar.is_file(),
        "the served recording writes its diagnostic summary next to the media: {}",
        sidecar.display()
    );
    let sidecar_text = fs::read_to_string(&sidecar).expect("the sidecar reads");
    let sidecar_summary: Value = serde_json::from_str(&sidecar_text).expect("the sidecar parses");
    assert_eq!(sidecar_summary["ok"], json!(true));
    assert!(
        sidecar_summary["frames"].as_u64().unwrap_or(0) >= 1,
        "the sidecar counts the served recording's frames: {sidecar_summary}"
    );
    assert!(
        !sidecar_text.contains(&scratch.0.display().to_string()),
        "the sidecar leaks the scratch path: {sidecar_text}"
    );
}

// ---------------------------------------------------------------------------
// The operations panel declaration
// ---------------------------------------------------------------------------

#[test]
fn the_operations_panel_declares_capture_performance_with_a_valid_digest() {
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 parses");
    let control = &doc["controls"]["capture_performance"];
    assert_eq!(control["label"], "Capture performance");
    let actions: Vec<String> = control["actions"]
        .as_array()
        .expect("the control carries its actions")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for expected in [
        "status",
        "thresholds",
        "enable",
        "disable",
        "reset",
        "summary",
    ] {
        assert!(
            actions.iter().any(|action| action == expected),
            "the panel declares {expected}: {actions:?}"
        );
    }
    let fields: Vec<String> = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for name in [
        "cpu_warn_percent",
        "cpu_critical_percent",
        "memory_warn_percent",
        "memory_critical_percent",
        "encoder_ms_warn",
        "encoder_ms_critical",
        "render_ms_warn",
        "render_ms_critical",
        "write_lag_ms_warn",
        "write_lag_ms_critical",
        "dropped_frames_warn",
        "dropped_frames_critical",
        "audio_underruns_warn",
        "audio_underruns_critical",
        "window_frames",
        "ring_capacity",
    ] {
        assert!(
            fields
                .iter()
                .any(|field| field.starts_with(&format!("{name}:"))),
            "the panel declares {name}: {fields:?}"
        );
    }

    // The declared digest still matches the document.
    use sha2::{Digest, Sha256};
    let declared = doc["content_digest"]
        .as_str()
        .expect("content_digest")
        .to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must stay valid"
    );
}
