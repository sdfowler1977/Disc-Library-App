//! End-to-end tests for broadcast SDI input with key/fill (parity item O8).
//!
//! Exercises the real shipped `disc-library` binary across:
//! - Hardware probe & truthful scoped-error reporting when no SDI card is present
//! - Settings Registry runtime configuration (`cap.pro.sdi_*`)
//! - CLI (`--sdi-input`, `--settings-get`, `--settings-set`, `--widget-diagnostics`)
//! - Live MCP/JSON-RPC `--serve` endpoint (strict schema, artifact-free execution,
//!   and scoped-failure isolation)
//! - Recorded SDI frame/key/timecode/audio fixtures (10-bit V210 + 8-bit UYVY8,
//!   single-file and dual-link paired fill+key files) through the exact same
//!   `SdiFrameSource` interface used for live OS hardware
//! - Studio compositor key/fill compositing over a backdrop, SMPTE RP 188/LTC
//!   timecode decoding, multi-channel embedded audio channel extraction, real
//!   MP4 & MKV recordings with clean playback-only metadata (no watermarks,
//!   geodata, or encoder strings)
//! - GUI `.dzv3` widget declarations (`widget.disc-library.sdi-input.dzv3` and
//!   `widget.disc-library.operations.dzv3`) and Rust binding (`sdi_widgets`).
//!
//! Limitation note: where no physical SDI capture card is installed on this
//! host, hardware discovery is verified against the real OS probe (returning
//! 0 devices and a clear scoped error on live capture), while the full capture,
//! key/fill, timecode, embedded audio, compositor, and recording path is tested
//! with recorded SDI fixtures through the identical `SdiFrameSource` interface.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "dl-sdi-e2e-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", dir);
    cmd.env("XDG_DATA_HOME", dir);
    cmd
}

fn run_cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let out = process(dir)
        .args(args)
        .output()
        .expect("spawn disc-library");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn cli_json(dir: &Path, args: &[&str]) -> Value {
    let (ok, stdout, stderr) = run_cli(dir, args);
    assert!(ok, "{args:?} failed:\nstdout: {stdout}\nstderr: {stderr}");
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{args:?} returned non-JSON: {e}\n{stdout}"))
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn seed_mcp_settings(dir: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(dir.join("settings"), settings).unwrap();
}

struct McpServer {
    port: u16,
    key: String,
    child: Child,
}

impl McpServer {
    fn start(dir: &Path) -> Self {
        seed_mcp_settings(dir);
        let port = free_port();
        let mut child = process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected --serve startup line: {line:?}"
        );
        let key = fs::read_to_string(dir.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            payload.len(),
            payload
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        let text = String::from_utf8_lossy(&raw);
        let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let parsed: Value = serde_json::from_str(body_part)
            .unwrap_or_else(|e| panic!("invalid MCP response JSON: {e}\n{body_part}"));
        (status, parsed)
    }

    fn call_tool(&self, id: u64, name: &str, arguments: Value) -> (bool, Value) {
        let (status, resp) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments,
            }
        }));
        assert_eq!(status, 200, "MCP HTTP status: {resp}");
        if let Some(err) = resp.get("error") {
            return (false, err.clone());
        }
        let result = &resp["result"];
        let is_err = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()));
        (!is_err, parsed)
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Measure dominant signal frequency in Hz from a 16-bit PCM WAV file (channel 0).
fn wav_channel0_freq_hz(path: &Path) -> (u16, u32, f64) {
    let bytes = fs::read(path).expect("read WAV");
    assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    // Locate "data" chunk.
    let mut off = 12usize;
    let mut data_slice: &[u8] = &[];
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        if id == b"data" {
            data_slice = &bytes[off + 8..(off + 8 + sz).min(bytes.len())];
            break;
        }
        off += 8 + sz + (sz & 1);
    }
    let ch = usize::from(channels.max(1));
    let samples: Vec<i16> = data_slice
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let frame_count = samples.len() / ch;
    let mut crossings = 0usize;
    for i in 1..frame_count {
        let prev = samples[(i - 1) * ch];
        let cur = samples[i * ch];
        if (prev < 0 && cur >= 0) || (prev >= 0 && cur < 0) {
            crossings += 1;
        }
    }
    let duration_sec = frame_count as f64 / f64::from(sample_rate);
    let freq_hz = (crossings as f64) / (2.0 * duration_sec.max(1e-6));
    (channels, sample_rate, freq_hz)
}

fn assert_no_forbidden_metadata(path: &Path) {
    let bytes = fs::read(path).expect("read media output");
    let lower = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
    for forbidden in [
        "lavf",
        "lavc",
        "x264",
        "handbrake",
        "ffmpeg",
        "disc library",
        "c2pa",
    ] {
        assert!(
            !lower.contains(forbidden),
            "output {} must not contain forbidden provenance string '{forbidden}'",
            path.display()
        );
    }
}

#[test]
fn sdi_cli_settings_key_fill_timecode_audio_and_clean_recordings_e2e() {
    let dir = scratch("cli-full");

    // 1. Widget diagnostics passes including shipped SDI input .dzv3 widget.
    let (ok, stdout, stderr) = run_cli(&dir, &["--widget-diagnostics"]);
    assert!(ok, "--widget-diagnostics failed: {stdout} {stderr}");

    // 2. Hardware probe & truthful scoped failure when no SDI hardware exists.
    let probe = cli_json(&dir, &["--sdi-input", r#"{"action":"probe"}"#]);
    assert_eq!(probe["status"], "ok");
    if probe["hardware_available"] == false {
        let (cap_ok, _, cap_err) = run_cli(
            &dir,
            &[
                "--sdi-input",
                r#"{"action":"capture_frame","device":"SDI-Missing"}"#,
            ],
        );
        assert!(
            !cap_ok,
            "must refuse live SDI capture when hardware is absent"
        );
        assert!(
            cap_err.contains("SDI source") && cap_err.contains("unavailable"),
            "must report clear scoped SDI unavailability error, got: {cap_err}"
        );
    }

    // 3. Configure every operational SDI setting at runtime and verify persistence.
    let fill_fix = dir.join("sdi_v210_fill.sdifix");
    let key_fix = dir.join("sdi_v210_key.sdifix");
    let cfg_res = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "configure",
                "device": "SDI Capture 1",
                "key_device": "SDI Capture 2",
                "input_format": "1080p29.97",
                "key_fill_mode": "external_key_fill",
                "audio_channels": "3+4",
                "timecode_source": "rp188_vitc",
                "timecode_drop_frame": "drop_frame",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string(),
                "workers": 4,
                "key_fill_max_skew_ms": 15,
                "key_fill_sync_policy": "align"
            })
            .to_string(),
        ],
    );
    assert_eq!(cfg_res["config"]["device"], "SDI Capture 1");
    assert_eq!(cfg_res["config"]["key_device"], "SDI Capture 2");
    assert_eq!(cfg_res["config"]["workers"], 4);
    assert_eq!(cfg_res["config"]["key_fill_max_skew_ms"], 15);
    assert_eq!(cfg_res["config"]["key_fill_sync_policy"], "align");
    assert_eq!(cfg_res["config"]["input_format"], "1080p29.97");
    assert_eq!(cfg_res["config"]["key_fill_mode"], "external_key_fill");
    assert_eq!(cfg_res["config"]["audio_channels"], "3+4");
    assert_eq!(cfg_res["config"]["timecode_source"], "rp188_vitc");
    assert_eq!(cfg_res["config"]["timecode_drop_frame"], "drop_frame");

    // Verify persisted settings are readable through --settings-get as well.
    let (ok, got, err) = run_cli(&dir, &["--settings-get", "cap.pro.sdi_key_fill_mode"]);
    assert!(ok, "--settings-get failed: {err}");
    assert!(
        got.contains("external_key_fill"),
        "unexpected --settings-get: {got}"
    );

    // 4. Create recorded 10-bit V210 SDI fixtures (dual-link separate fill & key files)
    //    carrying 8-channel embedded audio (440/660/880/1100 Hz) + drop-frame RP188/LTC.
    let created = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": fill_fix.display().to_string(),
                "key_output": key_fix.display().to_string(),
                "width": 64,
                "height": 32,
                "fps_num": 30000,
                "fps_den": 1001,
                "frames": 10,
                "pixel_format": "v210",
                "include_key": false,
                "embedded_audio_channels": 8,
                "start_timecode": "01:02:03;04"
            })
            .to_string(),
        ],
    );
    assert_eq!(created["frames"], 10);
    assert_eq!(created["pixel_format"], "v210");
    assert!(fill_fix.is_file() && key_fix.is_file());

    // 5. Capture frame via dual-link External Key/Fill over magenta backdrop (#FF00FF),
    //    verifying matte transparency, inverted key mode, fill-only mode, timecode, and audio pairs!
    let snap_ext = dir.join("sdi_external_key.png");
    let wav_pair1 = dir.join("sdi_audio_1_2.wav");
    let cap_ext = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "input_format": "64x32@30p",
                "key_fill_mode": "external_key_fill",
                "audio_channels": "1+2",
                "timecode_source": "rp188_vitc",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string(),
                "backdrop_color": "#FF00FF",
                "output": snap_ext.display().to_string(),
                "audio_output": wav_pair1.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(cap_ext["source_backend"], "fixture");
    assert_eq!(cap_ext["timecode"], "01:02:03;04");
    assert_eq!(cap_ext["timecode_carrier"], "rp188_vitc");
    assert_eq!(cap_ext["audio_channels"], 2);
    // Top-right has black key -> reveals magenta backdrop (BGRA = [255, 0, 255, 255]).
    assert_eq!(cap_ext["top_right_bgra"], json!([255, 0, 255, 255]));
    // Bottom-left has white key -> shows fill (orange/gold, B < 80, G > 140, R > 200).
    let bl = cap_ext["bottom_left_bgra"].as_array().unwrap();
    assert!(
        bl[0].as_u64().unwrap() < 80 && bl[2].as_u64().unwrap() > 200,
        "bottom_left fill: {bl:?}"
    );
    let png_bytes = fs::read(&snap_ext).unwrap();
    assert_eq!(&png_bytes[..4], b"\x89PNG");

    // Verify inverted key reverses keyed vs opaque regions, and audio pair 3+4 carries 660 Hz!
    let wav_pair2 = dir.join("sdi_audio_3_4.wav");
    let cap_inv = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "input_format": "auto",
                "key_fill_mode": "external_key_inverted",
                "audio_channels": "3+4",
                "timecode_source": "ltc",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string(),
                "backdrop_color": "#FF00FF",
                "audio_output": wav_pair2.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(cap_inv["timecode"], "01:02:03;04");
    assert_eq!(cap_inv["timecode_carrier"], "ltc");
    assert_eq!(cap_inv["bottom_left_bgra"], json!([255, 0, 255, 255]));

    let (ch1, sr1, freq1) = wav_channel0_freq_hz(&wav_pair1);
    let (ch2, sr2, freq2) = wav_channel0_freq_hz(&wav_pair2);
    assert_eq!((ch1, sr1), (2, 48_000));
    assert_eq!((ch2, sr2), (2, 48_000));
    assert!(
        (freq1 - 440.0).abs() < 40.0,
        "pair 1+2 should be ~440 Hz, got {freq1}"
    );
    assert!(
        (freq2 - 660.0).abs() < 40.0,
        "pair 3+4 should be ~660 Hz, got {freq2}"
    );

    // 6. Register SourceKind::Sdi into Studio SceneSet and verify persistence.
    let reg_scene = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "register_scene",
                "layer": "Broadcast Lower Third",
                "key_fill_mode": "external_key_fill",
                "audio_channels": "3+4",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(reg_scene["source_kind"], "sdi");
    assert!(reg_scene["source_id"]
        .as_str()
        .unwrap()
        .starts_with("sdi:fixture:"));
    let scenes_raw = fs::read_to_string(dir.join("capture-scenes")).unwrap();
    assert!(scenes_raw.contains("\"kind\": \"sdi\""));

    // 7. Full StudioSession + Compositor + SdiFrameSource recording to real MP4 and MKV!
    let mp4_out = dir.join("sdi_program.mp4");
    let rec_mp4 = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "record",
                "output": mp4_out.display().to_string(),
                "frames": 10,
                "bitrate_kbps": 1200,
                "input_format": "auto",
                "key_fill_mode": "external_key_fill",
                "audio_channels": "1+2",
                "timecode_source": "rp188_vitc",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string(),
                "backdrop_color": "#00FF00"
            })
            .to_string(),
        ],
    );
    assert_eq!(rec_mp4["frames_recorded"], 10);
    assert_eq!(rec_mp4["audio_channels"], 2);
    assert_eq!(rec_mp4["start_timecode"], "01:02:03;04");
    assert_eq!(rec_mp4["end_timecode"], "01:02:03;13");
    assert_eq!(rec_mp4["metadata_clean"], true);
    // Green backdrop (#00FF00 -> BGRA [0, 255, 0, 255]) shows through black-keyed top-right!
    assert_eq!(rec_mp4["top_right_bgra"], json!([0, 255, 0, 255]));
    assert!(fs::metadata(&mp4_out).unwrap().len() > 512);
    assert_no_forbidden_metadata(&mp4_out);

    let mkv_out = dir.join("sdi_program.mkv");
    let rec_mkv = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "record",
                "output": mkv_out.display().to_string(),
                "frames": 8,
                "bitrate_kbps": 1200,
                "input_format": "auto",
                "key_fill_mode": "external_key_fill",
                "audio_channels": "1-6",
                "timecode_source": "rp188_vitc",
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(rec_mkv["frames_recorded"], 8);
    assert_eq!(rec_mkv["audio_channels"], 6);
    assert_eq!(rec_mkv["metadata_clean"], true);
    assert!(fs::metadata(&mkv_out).unwrap().len() > 512);
    assert_no_forbidden_metadata(&mkv_out);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sdi_mcp_rpc_schema_execution_and_scoped_failure_isolation_e2e() {
    let dir = scratch("mcp-rpc");
    let server = McpServer::start(&dir);

    // Initialize MCP handshake.
    let (status, _) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "sdi-e2e", "version": "1"}
        }
    }));
    assert_eq!(status, 200);

    // Confirm `sdi_input` tool is published with strict schema (`additionalProperties: false`).
    let (status, list_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    assert_eq!(status, 200);
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let sdi_tool = tools
        .iter()
        .find(|t| t["name"] == "sdi_input")
        .expect("sdi_input tool must be published in MCP tools/list");
    assert_eq!(sdi_tool["inputSchema"]["additionalProperties"], false);
    assert!(sdi_tool["inputSchema"]["properties"]
        .get("key_fill_mode")
        .is_some());
    assert!(sdi_tool["inputSchema"]["properties"]
        .get("audio_channels")
        .is_some());
    assert!(sdi_tool["inputSchema"]["properties"]
        .get("timecode_source")
        .is_some());

    // Reject unknown field strictly.
    let (ok, _) = server.call_tool(
        3,
        "sdi_input",
        json!({"action": "probe", "bogus_field": 123}),
    );
    assert!(!ok, "unknown field must be rejected by strict MCP schema");

    // Create UYVY8 single-file SDI fixture with embedded key plane over MCP.
    let uyvy_fix = dir.join("mcp_sdi_uyvy.sdifix");
    let (ok, created) = server.call_tool(
        4,
        "sdi_input",
        json!({
            "action": "create_fixture",
            "output": uyvy_fix.display().to_string(),
            "width": 64,
            "height": 32,
            "frames": 6,
            "pixel_format": "uyvy8",
            "include_key": true,
            "embedded_audio_channels": 4,
            "start_timecode": "02:10:00.00"
        }),
    );
    assert!(ok, "create_fixture over MCP failed: {created}");

    // Capture frame over MCP with case-insensitive action/mode normalization.
    let (ok, cap) = server.call_tool(
        5,
        "sdi_input",
        json!({
            "action": "CAPTURE_FRAME",
            "key_fill_mode": "EXTERNAL_KEY_FILL",
            "audio_channels": "3+4",
            "timecode_source": "RP188_VITC",
            "fixture_path": uyvy_fix.display().to_string(),
            "backdrop_color": "#0000FF"
        }),
    );
    assert!(ok, "capture_frame over MCP failed: {cap}");
    assert_eq!(cap["timecode"], "02:10:00.00");
    assert_eq!(cap["audio_channels"], 2);
    // Blue backdrop (#0000FF -> BGRA [255, 0, 0, 255]) shows through black key!
    assert_eq!(cap["top_right_bgra"], json!([255, 0, 0, 255]));

    // Trigger a legitimate scoped hardware-absent error over MCP and verify
    // it stays completely local: subsequent MCP calls (`probe`, `studio_status`) still succeed!
    let (probe_ok, probe_res) = server.call_tool(6, "sdi_input", json!({"action": "probe"}));
    assert!(probe_ok, "probe failed: {probe_res}");
    if probe_res["hardware_available"] == false {
        let (fail_ok, fail_body) = server.call_tool(
            7,
            "sdi_input",
            json!({"action": "capture_frame", "device": "NonExistent-SDI-Card"}),
        );
        assert!(
            !fail_ok,
            "missing hardware must return scoped error: {fail_body}"
        );
    }
    let (after_ok, after_probe) = server.call_tool(8, "sdi_input", json!({"action": "probe"}));
    assert!(
        after_ok,
        "scoped failure must not degrade backend: {after_probe}"
    );
    let (studio_ok, studio_res) = server.call_tool(9, "studio_status", json!({}));
    assert!(
        studio_ok,
        "unrelated studio_status must stay healthy: {studio_res}"
    );

    drop(server);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sdi_gui_widget_binding_and_operations_declaration_e2e() {
    disc_library::sdi_widgets::diagnose_shipped_declaration()
        .expect("shipped widget.disc-library.sdi-input.dzv3 must validate");
    assert_eq!(disc_library::sdi_widgets::focus_order().count(), 13);

    let mut reg = disc_library::settings_registry::SettingsRegistry::new();
    let mut surface = disc_library::sdi_widgets::SdiInputWidgetSurface::from_registry(&reg);
    surface
        .dispatch("probe_sdi_devices", None, None)
        .expect("probe command succeeds");
    surface
        .dispatch("select_sdi_input_format", Some(&json!("2160p59.94")), None)
        .unwrap();
    surface
        .dispatch(
            "select_sdi_key_fill_mode",
            Some(&json!("external_key_inverted")),
            None,
        )
        .unwrap();
    surface
        .dispatch("select_sdi_audio_channels", Some(&json!("5+6")), None)
        .unwrap();
    surface
        .dispatch(
            "select_sdi_timecode_source",
            Some(&json!("rp188_ltc")),
            None,
        )
        .unwrap();
    surface
        .dispatch(
            "select_sdi_timecode_drop_frame",
            Some(&json!("drop_frame")),
            None,
        )
        .unwrap();
    surface
        .dispatch(
            "select_sdi_key_fill_sync_policy",
            Some(&json!("nearest")),
            None,
        )
        .unwrap();
    surface
        .dispatch("select_sdi_key_fill_max_skew_ms", Some(&json!(15)), None)
        .unwrap();
    surface
        .dispatch("select_sdi_workers", Some(&json!(8)), None)
        .unwrap();
    surface
        .dispatch("select_sdi_yolo", Some(&json!(true)), None)
        .unwrap();
    let applied = surface
        .dispatch("apply_sdi_settings", None, Some(&mut reg))
        .unwrap();
    assert_eq!(applied["sdi.input.format"], "2160p59.94");
    assert_eq!(applied["sdi.input.key_fill_mode"], "external_key_inverted");
    assert_eq!(applied["sdi.input.audio_channels"], "5+6");
    assert_eq!(applied["sdi.input.key_fill_sync_policy"], "nearest");
    assert_eq!(applied["sdi.input.key_fill_max_skew_ms"], 15);
    assert_eq!(applied["sdi.input.workers"], 8);
    assert_eq!(applied["sdi.input.yolo"], true);
    assert_eq!(
        reg.get_text("cap.pro.sdi_input_format").unwrap(),
        "2160p59.94"
    );
    assert_eq!(reg.get_text("cap.pro.sdi_audio_channels").unwrap(), "5+6");
    assert_eq!(
        reg.get_text("cap.pro.sdi_key_fill_sync_policy").unwrap(),
        "nearest"
    );
    assert_eq!(reg.get_int("cap.pro.sdi_key_fill_max_skew_ms").unwrap(), 15);
    assert_eq!(reg.get_int("cap.pro.sdi_workers").unwrap(), 8);
    assert!(reg.get_bool("cap.pro.sdi_yolo").unwrap());
}

#[test]
fn sdi_regression_mixed_formats_eof_clear_config_and_strict_validation_e2e() {
    let dir = scratch("regression");
    let fill_v210 = dir.join("reg_fill_v210.sdifix");
    let key_dummy = dir.join("reg_dummy_uyvy.sdifix");
    let key_uyvy = dir.join("reg_key_uyvy.sdifix");

    // Create v210 fill (5 frames, 8ch audio) + uyvy8 paired key (5 frames).
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": fill_v210.display().to_string(),
                "width": 32,
                "height": 16,
                "frames": 5,
                "pixel_format": "v210",
                "include_key": false,
                "embedded_audio_channels": 8,
                "start_timecode": "01:00:00.00"
            })
            .to_string(),
        ],
    );
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": key_dummy.display().to_string(),
                "key_output": key_uyvy.display().to_string(),
                "width": 32,
                "height": 16,
                "frames": 5,
                "pixel_format": "uyvy8",
                "include_key": false,
                "embedded_audio_channels": 2,
                "start_timecode": "01:00:00.00"
            })
            .to_string(),
        ],
    );

    // 1. Mixed-format dual-link capture & non-looping record stops at EOF (5 frames, not 25)
    //    and reports truthful MP4 folded audio channels (2 out of 8 input channels).
    let mp4_out = dir.join("reg_mixed.mp4");
    let rec_mp4 = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "record",
                "output": mp4_out.display().to_string(),
                "frames": 25,
                "bitrate_kbps": 1000,
                "key_fill_mode": "external_key_fill",
                "audio_channels": "1-8",
                "fixture_path": fill_v210.display().to_string(),
                "key_fixture_path": key_uyvy.display().to_string(),
                "loop_fixture": false,
                "backdrop_color": "#00FF00"
            })
            .to_string(),
        ],
    );
    assert_eq!(rec_mp4["frames_recorded"], 5);
    assert_eq!(rec_mp4["audio_channels"], 2);
    assert_eq!(rec_mp4["input_audio_channels"], 8);
    assert_eq!(rec_mp4["top_right_bgra"], json!([0, 255, 0, 255]));
    assert_no_forbidden_metadata(&mp4_out);

    // 2. Configure fixture_path then explicitly clear it ("") and verify status reflects cleared state.
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "configure",
                "fixture_path": fill_v210.display().to_string(),
                "input_format": "1080p59.94",
                "timecode_drop_frame": "drop_frame"
            })
            .to_string(),
        ],
    );
    let st_set = cli_json(&dir, &["--sdi-input", r#"{"action":"status"}"#]);
    assert_eq!(st_set["fixture_configured"], true);

    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "configure",
                "fixture_path": ""
            })
            .to_string(),
        ],
    );
    let st_cleared = cli_json(&dir, &["--sdi-input", r#"{"action":"status"}"#]);
    assert_eq!(st_cleared["fixture_configured"], false);
    assert_eq!(st_cleared["config"]["fixture_path"], "");

    // 3. register_scene encodes input_format and timecode_drop_frame into source_id.
    let reg = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "register_scene",
                "layer": "SDI Keyed Graphic",
                "input_format": "1080p59.94",
                "timecode_drop_frame": "drop_frame",
                "fixture_path": fill_v210.display().to_string(),
                "key_fixture_path": key_uyvy.display().to_string()
            })
            .to_string(),
        ],
    );
    let sid = reg["source_id"].as_str().unwrap();
    assert!(sid.contains("|format=1080p59.94"), "{sid}");
    assert!(sid.contains("|drop_frame=drop_frame"), "{sid}");

    // 4. Strict validation rejects invalid backdrop_color and odd width cleanly.
    let (bad_bg_ok, _, bad_bg_err) = run_cli(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "fixture_path": fill_v210.display().to_string(),
                "backdrop_color": "not-a-hex-color"
            })
            .to_string(),
        ],
    );
    assert!(!bad_bg_ok, "invalid backdrop_color must be rejected");
    assert!(bad_bg_err.contains("backdrop_color"), "{bad_bg_err}");

    let (bad_w_ok, _, bad_w_err) = run_cli(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": dir.join("odd.sdifix").display().to_string(),
                "width": 15,
                "height": 8
            })
            .to_string(),
        ],
    );
    assert!(!bad_w_ok, "odd width must be rejected");
    assert!(bad_w_err.contains("width"), "{bad_w_err}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sdi_10bit_mov_16bit_png_key_fill_timestamp_sync_and_yolo_parallelism_e2e() {
    let dir = scratch("precision-sync-yolo");
    let fill_fix = dir.join("offset_fill_v210.sdifix");
    let key_fix = dir.join("offset_key_v210.sdifix");

    // Create 10-bit V210 dual-link fixture where key starts 66 ms (~2 frames) late!
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": fill_fix.display().to_string(),
                "key_output": key_fix.display().to_string(),
                "width": 64,
                "height": 32,
                "fps_num": 30,
                "fps_den": 1,
                "frames": 8,
                "pixel_format": "v210",
                "include_key": false,
                "embedded_audio_channels": 4,
                "start_timecode": "01:00:00.00",
                "key_pts_offset_ms": 66
            })
            .to_string(),
        ],
    );

    // 1. Align mode must drop the 2 lagging fill frames and align fill & key at ~66ms,
    //    preserve 10-bit precision into a 16-bit RGBA PNG, and honor uncapped YOLO workers!
    let snap16 = dir.join("sdi_10bit_aligned.png");
    let cap = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "key_fill_mode": "external_key_fill",
                "key_fill_sync_policy": "align",
                "key_fill_max_skew_ms": 10,
                "workers": 6,
                "yolo": true,
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string(),
                "backdrop_color": "#00FF00",
                "output": snap16.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(cap["processing_bit_depth"], 10);
    assert_eq!(cap["output_bit_depth"], 10);
    assert_eq!(cap["workers_used"], 6);
    assert_eq!(cap["yolo_mode"], true);
    assert_eq!(cap["key_fill_dropped_fill"], 2);
    assert_eq!(
        cap["key_fill_sync_delta_us"].as_i64().unwrap().abs() <= 10_000,
        true
    );
    assert_eq!(cap["top_right_bgra"], json!([0, 255, 0, 255]));
    // Verify PNG IHDR bit depth is 16 (byte 24 in PNG file = IHDR bit depth)!
    let png_bytes = fs::read(&snap16).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        png_bytes[24], 16,
        "10-bit V210 capture_frame must write a 16-bit PNG"
    );

    // 2. Strict sync mode must refuse the 66 ms offset instead of pairing wrong instants!
    let (strict_ok, _, strict_err) = run_cli(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "key_fill_mode": "external_key_fill",
                "key_fill_sync_policy": "strict",
                "key_fill_max_skew_ms": 10,
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string()
            })
            .to_string(),
        ],
    );
    assert!(!strict_ok, "strict sync mode must reject 66 ms offset");
    assert!(
        strict_err.contains("skew") && strict_err.contains("strict"),
        "{strict_err}"
    );

    // 3. Record 10-bit V210 end-to-end into a MOV ProRes 4444 (.mov) container!
    let mov_out = dir.join("sdi_10bit_master.mov");
    let rec_mov = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "record",
                "output": mov_out.display().to_string(),
                "frames": 6,
                "key_fill_mode": "external_key_fill",
                "key_fill_sync_policy": "align",
                "key_fill_max_skew_ms": 10,
                "workers": 4,
                "yolo": true,
                "fixture_path": fill_fix.display().to_string(),
                "key_fixture_path": key_fix.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(rec_mov["processing_bit_depth"], 10);
    assert_eq!(rec_mov["output_bit_depth"], 10);
    assert_eq!(rec_mov["video_codec"], "prores_4444");
    assert_eq!(rec_mov["metadata_clean"], true);
    assert!(rec_mov["frames_recorded"].as_u64().unwrap() >= 4);
    assert!(fs::metadata(&mov_out).unwrap().len() > 512);
    assert_no_forbidden_metadata(&mov_out);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sdi_12bit_y212_r210_8k_4320p60_and_yolo_persistence_e2e() {
    let dir = scratch("12bit-8k-yolo");

    // 1. Configure 8K UHD-2 (4320p60, SMPTE ST 2082-12) and YOLO persistence through CLI.
    let cfg = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "configure",
                "input_format": "4320p60",
                "workers": 4,
                "yolo": true,
                "key_fill_max_skew_ms": 12,
                "key_fill_sync_policy": "align"
            })
            .to_string(),
        ],
    );
    assert_eq!(cfg["config"]["input_format"], "4320p60");
    assert!(
        cfg["config"]["link_standard"]
            .as_str()
            .unwrap_or("")
            .contains("ST 2082-12"),
        "{cfg}"
    );
    assert_eq!(cfg["config"]["workers"], 4);
    assert_eq!(cfg["config"]["yolo"], true);

    let status = cli_json(&dir, &["--sdi-input", r#"{"action":"status"}"#]);
    assert_eq!(status["config"]["input_format"], "4320p60");
    assert_eq!(status["config"]["yolo"], true);

    // 2. 12-bit Y212 fill + 10-bit R210 key dual-link capture preserves 12-bit depth into 16-bit PNG
    //    and records a clean 12-bit ProRes 4444 MOV container.
    let fill_y212 = dir.join("fill_y212.sdifix");
    let key_r210 = dir.join("key_r210.sdifix");
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": fill_y212.display().to_string(),
                "width": 64,
                "height": 32,
                "fps_num": 60,
                "fps_den": 1,
                "frames": 4,
                "pixel_format": "y212",
                "include_key": false,
                "embedded_audio_channels": 4,
                "start_timecode": "02:00:00.00"
            })
            .to_string(),
        ],
    );
    cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "create_fixture",
                "output": key_r210.display().to_string(),
                "width": 64,
                "height": 32,
                "fps_num": 60,
                "fps_den": 1,
                "frames": 4,
                "pixel_format": "r210",
                "include_key": true,
                "embedded_audio_channels": 2,
                "start_timecode": "02:00:00.00"
            })
            .to_string(),
        ],
    );

    let snap16 = dir.join("y212_12bit.png");
    let cap = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "capture_frame",
                "input_format": "auto",
                "key_fill_mode": "external_key_fill",
                "fixture_path": fill_y212.display().to_string(),
                "key_fixture_path": key_r210.display().to_string(),
                "backdrop_color": "#00FF00",
                "output": snap16.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(cap["processing_bit_depth"], 12);
    assert_eq!(cap["output_bit_depth"], 12);
    assert_eq!(cap["workers_used"], 4);
    assert_eq!(cap["yolo_mode"], true);
    let png_bytes = fs::read(&snap16).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        png_bytes[24], 16,
        "12-bit Y212 capture must emit 16-bit PNG"
    );

    let mov_out = dir.join("y212_12bit_master.mov");
    let rec = cli_json(
        &dir,
        &[
            "--sdi-input",
            &json!({
                "action": "record",
                "input_format": "auto",
                "output": mov_out.display().to_string(),
                "frames": 4,
                "key_fill_mode": "external_key_fill",
                "fixture_path": fill_y212.display().to_string(),
                "key_fixture_path": key_r210.display().to_string()
            })
            .to_string(),
        ],
    );
    assert_eq!(rec["processing_bit_depth"], 12);
    assert_eq!(rec["output_bit_depth"], 12);
    assert_eq!(rec["video_codec"], "prores_4444");
    assert_eq!(rec["metadata_clean"], true);
    assert_eq!(rec["frames_recorded"], 4);
    assert!(fs::metadata(&mov_out).unwrap().len() > 512);
    assert_no_forbidden_metadata(&mov_out);

    let _ = fs::remove_dir_all(&dir);
}
