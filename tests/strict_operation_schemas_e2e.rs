//! The strict-schema contract for every operation MCP tool.
//!
//! The audit (P2-3, P2-8) measured 25 of the 36 operation tools advertising
//! `additionalProperties: true` while the engine silently ignored undeclared
//! fields, so a mistyped key became a default-valued success. This file pins
//! the repaired contract on every surface:
//!
//! - `tools/list` advertises a strict schema for every operation tool, with
//!   the wrapped `input` form kept alongside the declared fields;
//! - a mistyped or unknown field on `dvd_nav` returns an error, not a
//!   default-valued success, and the wrapped form still reaches the engine;
//! - every operation tool rejects an unknown field over `tools/call`;
//! - the direct JSON-RPC method surface rejects unknown fields the same way;
//! - the engine command line rejects the same unknown fields, while the
//!   engine-only keys its modules consume still pass.

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

/// Every operation the settings registry serves. The list is pinned here so a
/// new operation without a declaration fails this file's first test.
const OPERATIONS: [&str; 47] = [
    "accel_kernels",
    "audio_loudness",
    "audio_mastering",
    "audio_restoration",
    "audio_route",
    "audio_track_splitter",
    "captions",
    "capture_playbooks",
    "capture_studio_widgets",
    "codec_widgets",
    "crash_safe_recover",
    "disc_identify",
    "disc_mastering",
    "drive_health",
    "drive_watch",
    "dvd_nav",
    "hotkey_macros",
    "hw_encoder_tuning",
    "interchange_atoms",
    "keyframe_motion",
    "layout_scaling",
    "legacy_intake",
    "library_catalog",
    "live_chapter_markers",
    "media_organizer",
    "memory_budget",
    "mixer_widgets",
    "motion_graphics",
    "multicam_sync",
    "network_delivery",
    "output_projector",
    "proxy_smartrender",
    "recording_pause",
    "render_queue",
    "restore_presets",
    "scene_collections",
    "scene_transitions",
    "streaming_outputs",
    "studio_audio_mixer",
    "time_remap",
    "timeline_edl",
    "transport_srt",
    "vhs_calibration",
    "vhs_restore",
    "video_filters",
    "whep_studio",
    "workload_scheduler",
];

fn scratch(name: &str) -> PathBuf {
    let root = std::env::current_dir()
        .unwrap()
        .join("bloat/tmp")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", data);
    command.args(args);
    command
}

/// One invocation of the shipped binary that must fail; the fault text.
fn cli_failure(data: &Path, flag: &str, input: Value) -> String {
    let output = command(data, &[flag, &input.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "{flag} {input} unexpectedly succeeded"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file with MCP enabled, so the headless server starts.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "strict-schemas-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails: {result}");
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn every_operation_tool_is_strict_and_dvd_nav_declares_its_full_surface() {
    let data = scratch("strict-schemas");
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    for name in OPERATIONS {
        let tool = tools
            .iter()
            .find(|tool| tool["name"] == json!(name))
            .unwrap_or_else(|| panic!("the {name} tool is served"));
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["additionalProperties"],
            json!(false),
            "{name} advertises a strict schema"
        );
        let input_types = schema["properties"]["input"]["type"]
            .as_array()
            .unwrap_or_else(|| panic!("{name} keeps the wrapped input form: {schema}"));
        assert!(
            input_types.contains(&json!("object")) && input_types.contains(&json!("string")),
            "{name} keeps the wrapped input form: {schema}"
        );
    }

    // The dvd_nav schema carries the whole engine surface: every navigation
    // action, the menu and subpicture fields, each with its declared type.
    let dvd = tools
        .iter()
        .find(|tool| tool["name"] == json!("dvd_nav"))
        .expect("the dvd_nav tool");
    let props = &dvd["inputSchema"]["properties"];
    assert_eq!(
        props["action"]["enum"],
        json!([
            "play",
            "next_chapter",
            "previous_chapter",
            "next_angle",
            "previous_angle",
            "next_audio",
            "previous_audio",
            "next_subtitle",
            "previous_subtitle",
            "subtitles_off",
            "advance",
            "open_menu",
            "menu_picture",
            "subpicture_png"
        ]),
        "the dvd_nav action enum lists every engine action"
    );
    for key in ["source", "output", "packet", "palette"] {
        assert_eq!(
            props[key]["type"],
            json!("string"),
            "the dvd_nav {key} field is a path"
        );
    }
    for key in [
        "title",
        "chapter",
        "angle",
        "audio",
        "subtitle",
        "millis",
        "menu_title",
        "menu_number",
        "button",
    ] {
        assert_eq!(
            props[key]["type"],
            json!("integer"),
            "the dvd_nav {key} field is a whole number"
        );
    }
    assert_eq!(
        props["state"]["enum"],
        json!(["selected", "activated", "plain"]),
        "the dvd_nav state field is the menu button state"
    );
}

#[test]
fn dvd_nav_mistyped_and_unknown_fields_error_instead_of_defaults() {
    let data = scratch("strict-dvd-nav");
    let server = Server::start(&data);
    let _ = server.handshake();

    // The audit probe: a mistyped field returns an error, not a success on
    // values the client did not intend.
    let mistyped = server.fails("dvd_nav", json!({"titel": "1"}));
    assert!(mistyped.contains("Unknown dvd_nav field 'titel'"), "{mistyped}");
    let unknown = server.fails("dvd_nav", json!({"bogus": 1}));
    assert!(unknown.contains("Unknown dvd_nav field 'bogus'"), "{unknown}");
    let wrong_type = server.fails("dvd_nav", json!({"title": "x"}));
    assert!(wrong_type.contains("Invalid title"), "{wrong_type}");
    let mixed = server.fails("dvd_nav", json!({"input": "{}", "title": 1}));
    assert!(
        mixed.contains("Use either input or direct operation arguments"),
        "{mixed}"
    );

    // The wrapped form is still accepted: the engine parses the text and its
    // own table rejects the mistyped key inside it.
    let wrapped = server.fails("dvd_nav", json!({"input": "{\"titel\":1}"}));
    assert!(wrapped.contains("unknown field \"titel\""), "{wrapped}");

    // A well-formed wrapped request passes the schema layer and reaches the
    // engine; whatever stops it there is the disc, not the schema.
    let reached = server.rpc(
        "tools/call",
        json!({"name": "dvd_nav", "arguments": {"input": "{\"action\":\"play\",\"source\":\"/nonexistent-disc\"}"}}),
    );
    assert!(reached.get("error").is_none(), "no transport error: {reached}");
    if reached["result"]["isError"] == json!(true) {
        let text = reached["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        assert!(!text.contains("Use either input or direct"), "{text}");
        assert!(!text.starts_with("Invalid"), "{text}");
        assert!(!text.starts_with("Unknown dvd_nav field"), "{text}");
    }
}

#[test]
fn every_operation_tool_rejects_an_unknown_field_over_mcp() {
    let data = scratch("strict-unknown-fields");
    let server = Server::start(&data);
    let _ = server.handshake();
    for name in OPERATIONS {
        let payload = match name {
            "audio_loudness" | "audio_mastering" => {
                json!({"source": "missing.wav", "output": "out.wav", "zzz_bogus": true})
            }
            "audio_route" => {
                json!({"sources": [{"source": "missing.wav"}], "output": "out.wav", "zzz_bogus": true})
            }
            _ => json!({"zzz_bogus": true}),
        };
        let error = server.fails(name, payload);
        // The schema layer names the unknown key; the vhs family's own arm and
        // the module-validated operations word their unknown-field rejection
        // differently, and all are errors rather than a silent drop.
        let rejected = error.contains("Invalid zzz_bogus")
            || error.contains(&format!("Unknown {name} field 'zzz_bogus'"))
            || error.contains(&format!("Unknown {name} field \"zzz_bogus\""))
            || error.contains(&format!("{name}: unknown field \"zzz_bogus\""));
        assert!(
            rejected,
            "{name} rejects the unknown field: {error}"
        );
    }
}

#[test]
fn direct_json_rpc_rejects_unknown_fields_on_operation_methods() {
    let data = scratch("strict-direct-rpc");
    let server = Server::start(&data);
    let _ = server.handshake();
    for name in [
        "dvd_nav",
        "transport_srt",
        "hotkey_macros",
        "timeline_edl",
        "render_queue",
        "output_projector",
        "audio_track_splitter",
        "library_catalog",
    ] {
        let (status, reply) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": name,
            "params": {"zzz_bogus": 1},
        }));
        assert_eq!(status, 200, "{name} is answered");
        assert_eq!(
            reply["error"]["code"],
            json!(-32602),
            "{name} rejects the unknown field: {reply}"
        );
    }
}

#[test]
fn engine_cli_rejects_unknown_fields_on_every_surface() {
    let data = scratch("strict-cli");
    // The table-driven operations refuse a key no module consumes, on the
    // command line exactly as they do over MCP.
    for (flag, input) in [
        ("--dvd-nav", json!({"titel": 1})),
        ("--audio-restoration", json!({"source": "x.wav", "bogus": 1})),
        ("--transport-srt", json!({"action": "listen", "zzz": 1})),
        ("--timeline-edl", json!({"text": "x", "bogus": 1})),
        ("--hotkey-macros", json!({"stroke": "ctrl+q", "bogus": 1})),
    ] {
        let error = cli_failure(&data, flag, input);
        assert!(
            error.contains("unknown field"),
            "{flag} rejects the unknown field: {error}"
        );
    }
    // An engine-only key its module consumes still passes the table: the
    // media writer reads bitrate_kbps, so only the missing file stops it.
    let error = cli_failure(
        &data,
        "--audio-restoration",
        json!({"source": "missing.wav", "bitrate_kbps": 320}),
    );
    assert!(!error.contains("unknown field"), "{error}");
}