//! End-to-end ownership of the DVD/BD virtual remote: the shipped binary is
//! driven through both the command line and the served local RPC surface
//! against a synthetic two-title DVD, and the registry, widget and digest
//! contracts that carry the operation are held to the same disc.

#[path = "support/remote_disc.rs"]
mod remote_disc;
use disc_library::settings_registry::{self, Origin, SettingValue, SettingsRegistry};
use remote_disc::{
    bluray_fixture, disc_fixture, dvd_iso_fixture, long_progressive_dvd_fixture,
    lpcm_dts_dvd_fixture, unsupported_vm_dvd_fixture, warning_intro_dvd_fixture,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct Workspace(PathBuf);

impl std::ops::Deref for Workspace {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace(name: &str) -> Workspace {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the system clock runs")
        .as_micros();
    let root =
        std::env::temp_dir().join(format!("dvd-remote-{name}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&root).expect("the workspace is created");
    Workspace(root)
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> std::process::Output {
    fs::create_dir_all(data).expect("the command data directory");
    Command::new(binary())
        .current_dir(data)
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the product binary runs")
}

fn cli_json(data: &Path, args: &[String]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

fn cli_error(data: &Path, args: &[String]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "command {args:?} must refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

fn remote_cli(data: &Path, payload: Value) -> Value {
    cli_json(data, &["--dvd-remote".to_owned(), payload.to_string()])
}

fn press(data: &Path, disc: &Path, button: &str) -> Value {
    remote_cli(
        data,
        json!({"source": disc, "action": "press", "button": button}),
    )
}

/// The served product surface: one HTTP request per connection, bearer key
/// from the data directory, Host header naming the port.
struct Serve {
    child: Child,
    port: u16,
    key: String,
    stderr_log: PathBuf,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n\nadv.serve_acp=true\nadv.serve_a2a=true\n",
        )
        .expect("the settings enable MCP");
        let stderr_log = data.join("serve.stderr.log");
        let stderr_file = fs::File::create(&stderr_log).expect("stderr log file");
        let child = Command::new(binary())
            .current_dir(data)
            .arg("--serve")
            .arg("0")
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr_file))
            .spawn()
            .expect("the RPC server starts");
        let mut server = Self {
            child,
            port: 0,
            key: String::new(),
            stderr_log,
        };
        let mut address = String::new();
        BufReader::new(
            server
                .child
                .stdout
                .take()
                .expect("the server prints its address"),
        )
        .read_line(&mut address)
        .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        server.port = address
            .trim()
            .strip_prefix("http://127.0.0.1:")
            .and_then(|rest| rest.split('/').next())
            .and_then(|p| p.parse::<u16>().ok())
            .expect("the printed server address carries a valid port");
        server.key = fs::read_to_string(data.join("server.key")).expect("the server key exists");
        server
    }

    fn rpc(&self, route: &str, method: &str, params: Value) -> Value {
        let request =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /{route} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        if let Err(err) = stream.read_to_end(&mut response) {
            let log = fs::read_to_string(&self.stderr_log).unwrap_or_default();
            panic!(
                "the reply is read: {err:?} (partial={} bytes: {:?}; server stderr: {log:?})",
                response.len(),
                String::from_utf8_lossy(&response)
            );
        }
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        serde_json::from_slice(&response[split + 4..]).expect("the JSON-RPC reply")
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let reply = self.rpc("mcp", method, params);
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC operation failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn assert_structured_report(report: &Value) {
    assert_eq!(report["operation"], "dvd_remote", "{report}");
    assert_eq!(report["disc"], "dvd", "{report}");
    assert_eq!(report["title_count"], 2, "{report}");
}

fn assert_titles(report: &Value) {
    let titles = report["titles"].as_array().expect("the titles array");
    assert_eq!(titles.len(), 2, "{report}");
    let first = &titles[0];
    assert_eq!(first["title"], 1);
    assert_eq!(first["vts"], 1);
    assert_eq!(first["chapters"], 3);
    assert_eq!(first["angles"], 2);
    assert_eq!(first["aspect"], "16:9");
    assert_eq!(first["subtitle_tracks"], 2);
    assert_eq!(first["menu"], true);
    let audio = first["audio_tracks"].as_array().expect("title one audio");
    assert_eq!(audio.len(), 2);
    assert_eq!(audio[0]["index"], 1);
    assert_eq!(audio[0]["language"], "en");
    assert_eq!(audio[0]["channels"], 6);
    assert_eq!(audio[0]["coding"], "AC-3");
    assert_eq!(audio[0]["role"], "main");
    assert_eq!(audio[1]["index"], 2);
    assert_eq!(audio[1]["language"], "fr");
    assert_eq!(audio[1]["channels"], 2);
    assert_eq!(audio[1]["coding"], "AC-3");
    assert_eq!(audio[1]["role"], "visually-impaired");
    let second = &titles[1];
    assert_eq!(second["title"], 2);
    assert_eq!(second["vts"], 2);
    assert_eq!(second["chapters"], 2);
    assert_eq!(second["angles"], 1);
    assert_eq!(second["aspect"], "4:3");
    assert_eq!(second["subtitle_tracks"], 0);
    assert_eq!(second["menu"], false);
    let audio = second["audio_tracks"].as_array().expect("title two audio");
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0]["index"], 1);
    assert_eq!(audio[0]["language"], "ja");
    assert_eq!(audio[0]["channels"], 6);
    assert_eq!(audio[0]["coding"], "DTS");
    assert_eq!(audio[0]["role"], "main");
}

/// The report both entrypoints must agree on, before any button is pressed.
fn assert_fresh_inspect(report: &Value, source: &Path) {
    assert_structured_report(report);
    assert_eq!(report["action"], "inspect");
    assert_eq!(
        report["source"],
        fs::canonicalize(source)
            .expect("the disc canonicalizes")
            .display()
            .to_string(),
        "{report}"
    );
    assert_titles(report);
    assert_eq!(report["current_title"], 1);
    assert_eq!(report["current_chapter"], 1);
    assert_eq!(report["current_angle"], 1);
    assert_eq!(report["current_audio"], 0);
    assert_eq!(report["current_subtitle"], 0);
    assert_eq!(report["in_title"], false);
    assert_eq!(report["menu_open"], true);
    assert_eq!(report["paused"], false);
    assert_eq!(report["position_ms"], 0);
    let detail = &report["title"];
    assert_eq!(detail["duration_ms"], 180_180, "{report}");
    let chapters = detail["chapters"].as_array().expect("the chapter table");
    assert_eq!(chapters.len(), 3);
    assert_eq!(chapters[0]["number"], 1);
    assert_eq!(chapters[0]["start_ms"], 0);
    assert_eq!(chapters[1]["start_ms"], 60_060);
    assert_eq!(chapters[2]["start_ms"], 120_120);
    let warnings = report["warnings"].as_array().expect("the warnings");
    assert_eq!(warnings.len(), 2, "{report}");
    assert_eq!(warnings[0]["kind"], "multi_angle");
    assert_eq!(warnings[0]["title"], 1);
    assert_eq!(warnings[1]["kind"], "interactive_menu");
    assert_eq!(warnings[1]["title"], 1);
    assert_eq!(report["repeat_delay_ms"], 250);
    assert_eq!(report["keymap"], json!({"select": "enter"}));
}

#[test]
fn inspect_reports_the_real_disc_through_command_and_rpc() {
    let root = workspace("inspect");
    let data = root.join("data");
    let disc = disc_fixture(&root);

    let cli = remote_cli(&data, json!({"source": disc}));
    assert_fresh_inspect(&cli, &disc);

    // The status action answers the same structure under its own label.
    let status = remote_cli(&data, json!({"source": disc, "action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["title_count"], 2);
    for field in [
        "source",
        "disc",
        "titles",
        "current_title",
        "warnings",
        "repeat_delay_ms",
        "keymap",
    ] {
        assert_eq!(cli[field], status[field], "status diverges at {field}");
    }

    // The served product answers the identical document, and its tool schema
    // is generated from the design widget declaration.
    let server = Serve::start(&data);
    let rpc = server.structured("dvd_remote", json!({"source": disc}));
    assert_eq!(cli, rpc, "the command and the served product must agree");

    let catalog = server.request("tools/list", json!({}));
    let tools = catalog["tools"].as_array().expect("the tool catalog");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "dvd_remote")
        .expect("the remote is a served tool");
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(
        properties["action"]["enum"],
        json!(["inspect", "press", "jump", "keymap", "status", "frame", "window", "unload"]),
        "{tool}"
    );
    for field in ["source", "button", "alias"] {
        assert_eq!(properties[field]["type"], "string", "{field}: {tool}");
    }
    assert_eq!(
        properties["keymap"]["enum"],
        json!(["load", "apply"]),
        "{tool}"
    );
    for field in ["title", "chapter", "angle", "audio", "subtitle"] {
        assert_eq!(properties[field]["type"], "integer", "{field}: {tool}");
    }
    for (field, kind) in [
        ("default_audio_language", "string"),
        ("default_subtitle_language", "string"),
        ("auto_skip_warnings", "boolean"),
        ("resume_last_position", "boolean"),
        ("repeat_delay_ms", "integer"),
    ] {
        assert_eq!(properties[field]["type"], kind, "{field}: {tool}");
    }
}

#[test]
fn remote_sessions_span_studio_mcp_acp_and_a2a_and_recover_from_bad_input() {
    let root = workspace("peers");
    let disc = disc_fixture(&root);
    let data = root.join("data");
    // An incomplete local design tree must not take unrelated commands offline.
    let widgets = data.join("design/widgets");
    fs::create_dir_all(&widgets).unwrap();
    fs::write(
        widgets.join("widget.disc-library.capture-monitor-picker.dzv3"),
        b"{}",
    )
    .unwrap();
    let server = Serve::start(&data);
    let connection = root.join("connection");
    fs::write(
        &connection,
        format!("127.0.0.1:{}\n{}\n", server.port, server.key.trim()),
    )
    .unwrap();
    let inspected = cli_json(
        &data,
        &[
            "--studio".into(),
            connection.display().to_string(),
            "dvd_remote".into(),
            json!({"source": disc}).to_string(),
        ],
    );
    assert_fresh_inspect(&inspected, &disc);

    let card = server.rpc("a2a", "agent/card", json!({}));
    assert!(card["result"]["skills"]
        .as_array()
        .unwrap()
        .iter()
        .any(|skill| skill["id"] == "dvd_remote"));
    let hello = server.rpc("acp", "initialize", json!({"protocolVersion":"1"}));
    assert!(hello.get("error").is_none(), "{hello}");
    let session = server.rpc("acp", "session/new", json!({}));
    let id = session["result"]["sessionId"]
        .as_str()
        .expect("ACP session");
    let command = |args: Value| json!({"operation":"dvd_remote","arguments":args}).to_string();
    let prompt = |args| {
        server.rpc(
            "acp",
            "session/prompt",
            json!({
                "sessionId":id, "prompt":[{"type":"text","text":command(args)}]
            }),
        )
    };
    let send = |args| {
        server.rpc(
            "a2a",
            "message/send",
            json!({
                "message":{"kind":"message","messageId":"remote","role":"user",
                           "parts":[{"kind":"text","text":command(args)}]}
            }),
        )
    };
    let started = prompt(json!({"source":disc,"action":"press","button":"enter",
        "default_audio_language":"fr","default_subtitle_language":"en"}));
    let started: Value = serde_json::from_str(
        started["result"]["content"][0]["text"]
            .as_str()
            .expect("ACP response"),
    )
    .unwrap();
    assert_eq!(started["current_audio"], 2);
    assert_eq!(started["current_subtitle"], 1);
    let bad = json!({"source":disc,"action":"jump","chapter":4});
    for refusal in [send(bad.clone()), prompt(bad)] {
        assert_eq!(
            refusal["error"]["message"], "chapter 4 is not on title 1 (3 chapters)",
            "{refusal}"
        );
    }
    let next = send(json!({"input":{"source":disc,"action":"press","button":"next"}}));
    assert_eq!(next["result"]["status"]["state"], "completed", "{next}");
    let advanced: Value = serde_json::from_str(
        next["result"]["artifacts"][0]["parts"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(advanced["position_ms"], 60_060);
    let status = server.structured(
        "dvd_remote",
        json!({
            "source":disc,"action":"status",
            "auto_skip_warnings":true,"repeat_delay_ms":125
        }),
    );
    assert_eq!(status["current_chapter"], 2);
    assert_eq!(status["warnings"], json!([]));
    assert_eq!(status["repeat_delay_ms"], 125);
    let recovered = prompt(json!({"action":"keymap"}));
    assert_eq!(recovered["result"]["stopReason"], "end_turn");
    assert!(server.structured("list_jobs", json!({}))["jobs"].is_array());
}

#[test]
fn settings_and_action_arguments_reach_the_same_remote() {
    let root = workspace("preferences");
    let disc = disc_fixture(&root);
    let data = root.join("data");
    let server = Serve::start(&data);
    cli_json(
        &data,
        &[
            "--settings-set".into(),
            "dvd_remote.default_audio_language=fr".into(),
        ],
    );
    let saved = server.structured(
        "settings_get",
        json!({"key":"dvd_remote.default_audio_language"}),
    );
    assert_eq!(saved["value"], "fr", "{saved}");
    for (key, value) in [
        ("default_subtitle_language", json!("fr")),
        ("auto_skip_warnings", json!(true)),
        ("resume_last_position", json!(true)),
        ("repeat_delay_ms", json!(480)),
    ] {
        server.structured(
            "settings_set",
            json!({"key":format!("dvd_remote.{key}"),"value":value}),
        );
    }
    let entered = cli_json(
        &data,
        &[
            "--dvd-remote".into(),
            "press".into(),
            json!({"source":disc,"button":"enter"}).to_string(),
        ],
    );
    assert_eq!(entered["current_audio"], 2);
    assert_eq!(entered["current_subtitle"], 2);
    assert_eq!(entered["warnings"], json!([]));
    assert_eq!(entered["repeat_delay_ms"], 480);
    let status = server.structured(
        "dvd_remote",
        json!({"input":json!({"source":disc,"action":"status"}).to_string()}),
    );
    assert_eq!(status["in_title"], true);
    let refused = server.call(
        "settings_set",
        json!({"key":"dvd_remote","value":{"repeat_delay_ms":-1}}),
    );
    assert_eq!(refused["isError"], true, "{refused}");
    let keymap = server.structured(
        "dvd_remote",
        json!({
            "action":"keymap","keymap":"apply","alias":"confirm","button":"select"
        }),
    );
    assert_eq!(keymap["keymap"]["confirm"], "select");
    press(&data, &disc, "menu");
    assert_eq!(press(&data, &disc, "confirm")["in_title"], true);
    for payload in [
        json!({"action":"inspect","source":disc,"repeat_delay_ms":-1}),
        json!({"action":"press","source":disc,"auto_skip_warnings":"yes"}),
        json!({"action":"jump","source":disc,"chaper":2}),
    ] {
        assert_eq!(
            server.call("dvd_remote", json!({"input":payload}))["isError"],
            true
        );
        cli_error(&data, &["--dvd-remote".into(), payload.to_string()]);
    }
    for (payload, expected) in [
        (json!({"source":disc}), 180),
        (json!({"source":disc,"repeat_delay_ms":0}), 0),
    ] {
        let result = Command::new(binary())
            .args(["--dvd-remote", "inspect", &payload.to_string()])
            .env("DISC_LIBRARY_DATA", &data)
            .env("DISC_LIBRARY_DVD_REMOTE_REPEAT_DELAY_MS", "180")
            .output()
            .unwrap();
        assert!(result.status.success());
        assert_eq!(
            serde_json::from_slice::<Value>(&result.stdout).unwrap()["repeat_delay_ms"],
            expected
        );
    }
    assert_eq!(
        remote_cli(&data, json!({"source":disc}))["repeat_delay_ms"],
        480
    );
}

#[test]
fn simultaneous_presses_advance_one_shared_session() {
    let root = workspace("concurrent");
    let data = root.join("data");
    let disc = disc_fixture(&root);
    press(&data, &disc, "enter");
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let step = || {
            barrier.wait();
            disc_library::dvd_remote::operation_in(
                &json!({"source":disc,"action":"press","button":"next"}),
                &data,
            )
            .unwrap()["current_chapter"]
                .as_u64()
                .unwrap()
        };
        let peer = scope.spawn(step);
        let mut chapters = [step(), peer.join().unwrap()];
        chapters.sort();
        assert_eq!(chapters, [2, 3]);
    });
    let status = remote_cli(
        &data,
        json!({"source":disc,"action":"status","resume_last_position":true}),
    );
    assert_eq!(status["position_ms"], 120_120);
}

#[test]
fn press_drives_every_button_across_both_entrypoints() {
    let root = workspace("press");
    let disc = disc_fixture(&root);
    let cli_data = root.join("cli-data");
    let rpc_data = root.join("rpc-data");

    // Every one of the sixteen buttons, on the command entrypoint, with the
    // session state each press must leave behind.
    let report = press(&cli_data, &disc, "select");
    assert_eq!(report["button"], "select");
    assert_eq!(report["in_title"], true, "{report}");
    assert_eq!(report["menu_open"], false);
    assert_eq!(report["current_title"], 1);
    assert_eq!(report["current_chapter"], 1);
    assert_eq!(report["current_angle"], 1);
    assert_eq!(report["current_audio"], 1);
    assert_eq!(report["current_subtitle"], 0);
    assert_eq!(report["position_ms"], 0);
    assert_eq!(report["paused"], false);

    let report = press(&cli_data, &disc, "pause");
    assert_eq!(report["paused"], true, "{report}");
    let report = press(&cli_data, &disc, "play");
    assert_eq!(report["paused"], false, "{report}");

    let report = press(&cli_data, &disc, "next");
    assert_eq!(report["current_chapter"], 2, "{report}");
    assert_eq!(report["position_ms"], 60_060);
    let report = press(&cli_data, &disc, "next");
    assert_eq!(report["current_chapter"], 3);
    assert_eq!(report["position_ms"], 120_120);
    let report = press(&cli_data, &disc, "next");
    assert_eq!(report["current_chapter"], 3, "the last chapter holds");
    assert_eq!(report["position_ms"], 120_120);
    let report = press(&cli_data, &disc, "previous");
    assert_eq!(report["current_chapter"], 2);
    assert_eq!(report["position_ms"], 60_060);

    let report = press(&cli_data, &disc, "angle");
    assert_eq!(report["current_angle"], 2, "{report}");
    let report = press(&cli_data, &disc, "angle");
    assert_eq!(report["current_angle"], 1);

    let report = press(&cli_data, &disc, "audio");
    assert_eq!(report["current_audio"], 2, "{report}");
    let report = press(&cli_data, &disc, "audio");
    assert_eq!(report["current_audio"], 1);

    let report = press(&cli_data, &disc, "subtitle");
    assert_eq!(report["current_subtitle"], 1, "{report}");
    let report = press(&cli_data, &disc, "subtitle");
    assert_eq!(report["current_subtitle"], 2);
    let report = press(&cli_data, &disc, "subtitle");
    assert_eq!(report["current_subtitle"], 0, "subtitles cycle back to off");

    let report = press(&cli_data, &disc, "menu");
    assert_eq!(report["menu_open"], true, "{report}");
    assert_eq!(report["in_title"], false);
    assert_eq!(report["paused"], false);

    // Menu highlighting walks the title list and applies each title's defaults.
    let report = press(&cli_data, &disc, "down");
    assert_eq!(report["current_title"], 2, "{report}");
    assert_eq!(report["current_chapter"], 1);
    assert_eq!(report["current_angle"], 1);
    assert_eq!(report["current_audio"], 1);
    assert_eq!(report["current_subtitle"], 0);
    let report = press(&cli_data, &disc, "up");
    assert_eq!(report["current_title"], 1);
    let report = press(&cli_data, &disc, "left");
    assert_eq!(report["current_title"], 2);
    let report = press(&cli_data, &disc, "right");
    assert_eq!(report["current_title"], 1);

    let report = press(&cli_data, &disc, "title");
    assert_eq!(report["current_title"], 2, "title steps to the next title");
    let report = press(&cli_data, &disc, "top_menu");
    assert_eq!(report["menu_open"], true);
    let report = press(&cli_data, &disc, "enter");
    assert_eq!(report["in_title"], true, "{report}");
    assert_eq!(report["menu_open"], false);
    assert_eq!(report["current_title"], 2);
    assert_eq!(report["current_chapter"], 1);
    assert_eq!(report["position_ms"], 0);

    // Inside a title with the menu closed, the direction buttons are inert.
    let before = report.clone();
    let report = press(&cli_data, &disc, "up");
    assert_eq!(report["current_title"], before["current_title"]);
    assert_eq!(report["in_title"], true);

    let report = press(&cli_data, &disc, "pause");
    assert_eq!(report["paused"], true);
    let report = press(&cli_data, &disc, "play");
    assert_eq!(report["paused"], false);

    // The served product drives the same session through the same operation.
    let server = Serve::start(&rpc_data);
    let mut rpc_final = None;
    for button in ["select", "next", "angle", "audio", "subtitle"] {
        let report = server.structured(
            "dvd_remote",
            json!({"source": disc, "action": "press", "button": button}),
        );
        rpc_final = Some(report);
    }
    let mut cli_final = None;
    for button in ["select", "next", "angle", "audio", "subtitle"] {
        cli_final = Some(press(&root.join("cli-equiv"), &disc, button));
    }
    let cli_last = cli_final.expect("the CLI final report");
    let last = rpc_final.expect("the RPC final report");
    for field in [
        "operation",
        "contract",
        "contract_version",
        "action",
        "button",
        "disc",
        "title_count",
        "current_title",
        "current_chapter",
        "current_angle",
        "current_audio",
        "current_subtitle",
        "in_title",
        "menu_open",
        "paused",
        "keymap",
        "warnings",
    ] {
        assert_eq!(cli_last[field], last[field], "CLI/RPC diverged at {field}");
    }
    assert_eq!(cli_last["playback"]["media_backed"], true);
    assert_eq!(last["playback"]["media_backed"], true);
    assert_eq!(
        cli_last["playback"]["active_cell"],
        last["playback"]["active_cell"]
    );
    assert_eq!(
        cli_last["playback"]["audio_substream"],
        last["playback"]["audio_substream"]
    );
    assert_eq!(
        cli_last["playback"]["subtitle_active"],
        last["playback"]["subtitle_active"]
    );
    assert!(
        last["position_ms"].as_u64().unwrap() >= cli_last["position_ms"].as_u64().unwrap(),
        "live RPC clock must not run behind CLI seek point"
    );
    assert_eq!(last["in_title"], true);
    assert_eq!(last["current_chapter"], 2);
    assert_eq!(last["current_angle"], 2);
    assert_eq!(last["current_audio"], 2);
    assert_eq!(last["current_subtitle"], 1);
}

#[test]
fn jump_selects_validated_streams_and_refuses_the_rest() {
    let root = workspace("jump");
    let data = root.join("data");
    let disc = disc_fixture(&root);

    let report = remote_cli(&data, json!({"source": disc, "action": "jump", "title": 2}));
    assert_eq!(report["action"], "jump");
    assert_eq!(report["current_title"], 2, "{report}");
    assert_eq!(report["current_chapter"], 1);
    assert_eq!(report["current_angle"], 1);
    assert_eq!(report["current_audio"], 1);
    assert_eq!(
        report["current_subtitle"], 0,
        "title two carries no subtitles"
    );
    assert_eq!(report["in_title"], false, "a jump selects without starting");

    let report = remote_cli(
        &data,
        json!({"source": disc, "action": "jump", "title": 1, "chapter": 2, "angle": 2, "audio": 2, "subtitle": 1}),
    );
    assert_eq!(report["current_title"], 1);
    assert_eq!(report["current_chapter"], 2);
    assert_eq!(report["current_angle"], 2);
    assert_eq!(report["current_audio"], 2);
    assert_eq!(report["current_subtitle"], 1);

    // Every refusal names the stream and the disc's real capacity, and the
    // refused jump leaves the session exactly as it was.
    let refusals = [
        (
            json!({"title": 3}),
            "title 3 is not on this disc (2 titles)",
        ),
        (
            json!({"title": 1, "chapter": 4}),
            "chapter 4 is not on title 1 (3 chapters)",
        ),
        (
            json!({"title": 2, "angle": 2}),
            "angle 2 is not on title 2 (1 angles)",
        ),
        (
            json!({"title": 1, "audio": 3}),
            "audio track 3 is not on title 1 (2 tracks)",
        ),
        (
            json!({"title": 2, "subtitle": 1}),
            "subtitle 1 is not on title 2 (0 streams)",
        ),
        (
            json!({"title": 0}),
            "title 0 is not on this disc (2 titles)",
        ),
    ];
    for (payload, message) in refusals {
        let mut input = json!({"source": disc, "action": "jump"});
        input
            .as_object_mut()
            .expect("object")
            .extend(payload.as_object().cloned().unwrap());
        let error = cli_error(&data, &["--dvd-remote".to_owned(), input.to_string()]);
        assert!(error.contains(message), "{error} must carry {message:?}");
    }
    let after = remote_cli(&data, json!({"source": disc}));
    assert_eq!(after["current_title"], 1);
    assert_eq!(after["current_chapter"], 2);
    assert_eq!(after["current_angle"], 2);
    assert_eq!(after["current_audio"], 2);
    assert_eq!(after["current_subtitle"], 1);

    // The same refusals surface over RPC with isError and the same text.
    let server = Serve::start(&root.join("rpc-data"));
    for (payload, message) in [
        (
            json!({"title": 3}),
            "title 3 is not on this disc (2 titles)",
        ),
        (
            json!({"title": 2, "subtitle": 1}),
            "subtitle 1 is not on title 2 (0 streams)",
        ),
    ] {
        let mut input = json!({"source": disc, "action": "jump"});
        input
            .as_object_mut()
            .expect("object")
            .extend(payload.as_object().cloned().unwrap());
        let result = server.call("dvd_remote", input);
        assert_eq!(result["isError"], true, "{result}");
        assert_eq!(result["content"][0]["text"], message, "{result}");
    }
}

#[test]
fn starting_a_title_keeps_menu_choices_and_status_reports_live_playback() {
    let root = workspace("menu-choices");
    let disc = disc_fixture(&root);
    let data = root.join("data");
    for button in ["play", "enter"] {
        press(&data, &disc, "menu");
        remote_cli(
            &data,
            json!({"source":disc,"action":"jump","title":1,"chapter":2,"angle":2}),
        );
        remote_cli(
            &data,
            json!({"source":disc,"action":"jump","audio":2,"subtitle":0}),
        );
        let started = remote_cli(
            &data,
            json!({
                "source":disc,"action":"press","button":button,
                "default_audio_language":"en","default_subtitle_language":"fr"
            }),
        );
        assert_eq!(started["in_title"], true);
        assert_eq!(started["current_chapter"], 2);
        assert_eq!(started["position_ms"], 60_060);
        assert_eq!(started["current_angle"], 2);
        assert_eq!(started["current_audio"], 2);
        assert_eq!(started["current_subtitle"], 0);
        press(&data, &disc, "pause");
        let live = remote_cli(&data, json!({"source":disc,"action":"status"}));
        assert_eq!(live["current_chapter"], 2);
        assert_eq!(live["paused"], true);
    }
    press(&data, &disc, "menu");
    press(&data, &disc, "angle");
    press(&data, &disc, "subtitle");
    let entered = press(&data, &disc, "select");
    assert_eq!(entered["current_angle"], 1);
    assert_eq!(entered["current_subtitle"], 1);
    assert_eq!(entered["current_chapter"], 1);
    press(&data, &disc, "menu");
    remote_cli(
        &data,
        json!({"source":disc,"action":"jump","chapter":3,"angle":2}),
    );
    press(&data, &disc, "down");
    let other_title = press(&data, &disc, "enter");
    assert_eq!(other_title["current_title"], 2);
    assert_eq!(other_title["current_chapter"], 1);
    assert_eq!(other_title["current_angle"], 1);
}

#[test]
fn keymap_loads_applies_and_overrides_aliases() {
    let root = workspace("keymap");
    let data = root.join("data");
    let disc = disc_fixture(&root);

    let report = remote_cli(&data, json!({"source": disc, "action": "keymap"}));
    assert_eq!(report["action"], "keymap");
    assert_eq!(report["keymap"], json!({"select": "enter"}), "{report}");

    let report = remote_cli(
        &data,
        json!({"source": disc, "action": "keymap", "keymap": "apply", "alias": "ok", "button": "enter"}),
    );
    assert_eq!(
        report["keymap"],
        json!({"ok": "enter", "select": "enter"}),
        "{report}"
    );
    let saved: Value = serde_json::from_str(
        &fs::read_to_string(data.join("dvd-remote-keymap.json")).expect("the keymap file"),
    )
    .expect("the keymap is JSON");
    assert_eq!(saved["contract"], "disc_library.dvd_remote.keymap");
    assert_eq!(saved["schema_version"], 2);
    assert_eq!(saved["aliases"], json!({"ok": "enter"}));

    // The applied alias drives the disc through the command entrypoint.
    let report = press(&data, &disc, "ok");
    assert_eq!(report["button"], "ok");
    assert_eq!(report["in_title"], true, "{report}");

    let error = cli_error(&data, &[
        "--dvd-remote".to_owned(),
        json!({"source": disc, "action": "keymap", "keymap": "apply", "alias": "x", "button": "warp"}).to_string(),
    ]);
    assert!(error.contains("Unknown button \"warp\""), "{error}");

    let error = cli_error(
        &data,
        &[
            "--dvd-remote".to_owned(),
            json!({"source": disc, "action": "keymap", "keymap": "save"}).to_string(),
        ],
    );
    assert!(error.contains("Unknown keymap mode \"save\""), "{error}");

    let error = cli_error(
        &data,
        &[
            "--dvd-remote".to_owned(),
            json!({"source": disc, "action": "keymap", "keymap": "apply", "button": "enter"})
                .to_string(),
        ],
    );
    assert!(error.contains("keymap apply requires an alias"), "{error}");
}

#[test]
fn settings_select_defaults_and_suppress_warnings() {
    let root = workspace("settings");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("the data directory");
    let disc = disc_fixture(&root);
    fs::write(
        data.join("studio.json"),
        json!({"overrides": {
            "dvd_remote.default_audio_language": "fr",
            "dvd_remote.default_subtitle_language": "fr",
            "dvd_remote.auto_skip_warnings": true,
            "dvd_remote.repeat_delay_ms": 500,
        }})
        .to_string(),
    )
    .expect("the settings store");

    // The registry values reach the remote through the command merge: the
    // warnings are suppressed and the repeat delay is the configured one.
    let report = remote_cli(&data, json!({"source": disc}));
    assert_eq!(report["repeat_delay_ms"], 500, "{report}");
    assert_eq!(report["warnings"], json!([]), "{report}");

    // Anchoring a title selects the configured languages from the real tracks.
    let report = press(&data, &disc, "enter");
    assert_eq!(report["current_audio"], 2, "French is the second track");
    assert_eq!(report["current_subtitle"], 2, "French is the second stream");

    // An explicit request field outranks the saved setting.
    press(&data, &disc, "menu");
    let report = remote_cli(
        &data,
        json!({"source": disc, "action": "press", "button": "enter", "default_audio_language": "en"}),
    );
    assert_eq!(report["current_audio"], 1, "the request names English");

    // The engine itself reads the registry when called through the library,
    // with no command merge in front of it.
    let direct_data = root.join("direct");
    fs::create_dir_all(&direct_data).expect("the direct data directory");
    fs::write(
        direct_data.join("studio.json"),
        json!({"overrides": {
            "dvd_remote.default_audio_language": "fr",
            "dvd_remote.auto_skip_warnings": true,
            "dvd_remote.repeat_delay_ms": 500,
        }})
        .to_string(),
    )
    .expect("the direct settings store");
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _guard = ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("the env lock");
    let previous = std::env::var("DISC_LIBRARY_DATA").ok();
    std::env::set_var("DISC_LIBRARY_DATA", &direct_data);
    let direct = disc_library::dvd_remote::operation(&json!({"source": disc, "action": "status"}))
        .expect("the engine answers through the library");
    let direct_press = disc_library::dvd_remote::operation(
        &json!({"source": disc, "action": "press", "button": "enter"}),
    )
    .expect("the engine presses through the library");
    match previous {
        Some(value) => std::env::set_var("DISC_LIBRARY_DATA", value),
        None => std::env::remove_var("DISC_LIBRARY_DATA"),
    }
    assert_eq!(direct["repeat_delay_ms"], 500, "{direct}");
    assert_eq!(direct["warnings"], json!([]), "{direct}");
    assert_eq!(direct_press["current_audio"], 2, "{direct_press}");
}

#[test]
fn session_persists_and_honours_resume_last_position() {
    let root = workspace("session");
    let disc = disc_fixture(&root);
    let source = fs::canonicalize(&disc)
        .expect("the disc canonicalizes")
        .to_string_lossy()
        .into_owned();

    // The first data directory keeps the default resume behaviour.
    let plain = root.join("plain");
    press(&plain, &disc, "enter");
    press(&plain, &disc, "next");
    let saved: Value = serde_json::from_str(
        &fs::read_to_string(plain.join("dvd-remote-session.json")).expect("the session file"),
    )
    .expect("the session is JSON");
    assert_eq!(saved["contract"], "disc_library.dvd_remote.session");
    assert_eq!(saved["schema_version"], 2);
    let entry = &saved["sessions"][source.as_str()];
    assert_eq!(entry["current_title"], 1);
    assert_eq!(entry["current_chapter"], 2);
    assert_eq!(entry["position_ms"], 60_060);
    assert_eq!(entry["in_title"], true);

    // Without resume the next invocation keeps the selection but restarts the
    // title from its menu.
    let report = remote_cli(&plain, json!({"source": disc}));
    assert_eq!(report["current_title"], 1, "{report}");
    assert_eq!(report["current_chapter"], 1, "{report}");
    assert_eq!(report["position_ms"], 0, "{report}");
    assert_eq!(report["in_title"], false, "{report}");
    assert_eq!(report["menu_open"], true, "{report}");

    // With resume the very same session comes back across invocations.
    let resuming = root.join("resuming");
    fs::create_dir_all(&resuming).expect("the resuming data directory");
    fs::write(
        resuming.join("studio.json"),
        json!({"overrides": {"dvd_remote.resume_last_position": true}}).to_string(),
    )
    .expect("the settings store");
    press(&resuming, &disc, "enter");
    press(&resuming, &disc, "next");
    let report = remote_cli(&resuming, json!({"source": disc}));
    assert_eq!(report["current_chapter"], 2, "{report}");
    assert_eq!(report["position_ms"], 60_060, "{report}");
    assert_eq!(report["in_title"], true, "{report}");
    assert_eq!(report["menu_open"], false, "{report}");

    // A session written by hand beyond the disc's capacity is clamped, not
    // trusted.
    let clamped = root.join("clamped");
    fs::create_dir_all(&clamped).expect("the clamped data directory");
    let mut clamped_session = serde_json::Map::new();
    clamped_session.insert(
        source.clone(),
        json!({
            "current_title": 99,
            "current_chapter": 5,
            "current_angle": 9,
            "current_audio": 9,
            "current_subtitle": 9,
            "in_title": true,
            "menu_open": false,
            "paused": false,
            "position_ms": 999_999,
        }),
    );
    fs::write(
        clamped.join("dvd-remote-session.json"),
        serde_json::to_string(&clamped_session).expect("the clamped session"),
    )
    .expect("the clamped session is written");
    let report = remote_cli(&clamped, json!({"source": disc}));
    assert_eq!(report["current_title"], 1, "{report}");
    assert_eq!(report["current_chapter"], 1, "{report}");
    assert_eq!(report["current_angle"], 1, "{report}");
    assert_eq!(report["current_audio"], 2, "clamped to the disc's tracks");
    assert_eq!(report["current_subtitle"], 0, "clamped to off");
}

#[test]
fn refuses_bad_input_identically_on_cli_and_rpc() {
    let root = workspace("refusals");
    let data = root.join("data");
    let disc = disc_fixture(&root);
    let empty = root.join("empty");
    fs::create_dir_all(&empty).expect("an empty directory");

    let refusals: Vec<(Value, &str)> = vec![
        (json!({}), "Provide a source disc path"),
        (
            json!({"source": root.join("not-there")}),
            "holds no disc structure",
        ),
        (
            json!({"source": empty}),
            "no DVD or Blu-ray structure found at",
        ),
        (
            json!({"source": disc, "action": "warp"}),
            "Unknown dvd_remote action \"warp\"",
        ),
        (
            json!({"source": disc, "action": "press"}),
            "A press needs a button",
        ),
        (
            json!({"source": disc, "action": "press", "button": "warp"}),
            "Unknown button \"warp\"",
        ),
        (
            json!({"source": disc, "action": "jump", "title": 1, "chapter": 0}),
            "chapter 0 is not on title 1 (3 chapters)",
        ),
    ];
    let server = Serve::start(&data);
    for (payload, message) in &refusals {
        let input = payload.clone();
        let error = cli_error(&data, &["--dvd-remote".to_owned(), input.to_string()]);
        assert!(error.contains(message), "{error} must carry {message:?}");
        let result = server.call("dvd_remote", input);
        assert_eq!(result["isError"], true, "{result}");
        assert_eq!(
            result["content"][0]["text"],
            error.trim(),
            "the served product must refuse identically"
        );
    }
}

#[test]
fn widget_registry_and_catalog_carry_the_operation() {
    let source = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("the operations widget declaration");
    let document: Value = serde_json::from_str(&source).expect("the widget is JSON");
    let control = &document["controls"]["dvd_remote"];
    assert_eq!(control["label"], "Virtual remote", "{control}");
    assert_eq!(
        control["actions"],
        json!(["inspect", "press", "jump", "keymap", "status", "frame", "window", "unload"]),
        "{control}"
    );
    let fields: Vec<String> = control["fields"]
        .as_array()
        .expect("the fields")
        .iter()
        .map(|field| field.as_str().expect("a field name").to_owned())
        .collect();
    for expected in [
        "source:path",
        "button:text",
        "alias:text",
        "keymap:choice:load|apply",
        "title:uint",
        "chapter:uint",
        "angle:uint",
        "audio:uint",
        "subtitle:uint",
    ] {
        assert!(
            fields.iter().any(|field| field == expected),
            "the panel is missing {expected}: {fields:?}"
        );
    }

    // The digest is the canonical digest of the whole declaration.
    assert_eq!(
        document["content_digest"],
        disc_library::capture_studio_widgets::canonical_digest(&source),
        "the widget digest must cover the new control"
    );

    // No control is orphaned: every one is served through OPERATIONS or a
    // studio action.
    const STUDIO_ACTIONS: &[&str] = &[
        "replay_save",
        "capture_start",
        "capture_stop",
        "scene_new",
        "scene_switch",
        "source_switch",
        "audio_mute",
        "audio_gain",
        "studio_status",
    ];
    let operations: Vec<&str> = settings_registry::OPERATIONS
        .iter()
        .map(|op| op.0)
        .collect();
    for name in document["controls"]
        .as_object()
        .expect("the controls")
        .keys()
    {
        assert!(
            operations.contains(&name.as_str()) || STUDIO_ACTIONS.contains(&name.as_str()),
            "control {name} has no backend wiring"
        );
    }
    let entry = settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "dvd_remote")
        .expect("the remote is a registered operation");
    assert_eq!(
        entry.2, r#"{"contract_version":2}"#,
        "the operation declares a versioned default request contract"
    );

    // The registry holds the five runtime settings with their defaults, and
    // validates what the settings store may carry.
    let registry = SettingsRegistry::new();
    assert_eq!(
        registry
            .get_text("dvd_remote.default_audio_language")
            .expect("the default"),
        ""
    );
    assert_eq!(
        registry
            .get_text("dvd_remote.default_subtitle_language")
            .expect("the default"),
        ""
    );
    assert!(!registry
        .get_bool("dvd_remote.auto_skip_warnings")
        .expect("the default"));
    assert!(!registry
        .get_bool("dvd_remote.resume_last_position")
        .expect("the default"));
    assert_eq!(
        registry
            .get_int("dvd_remote.repeat_delay_ms")
            .expect("the default"),
        250
    );
    let mut registry = SettingsRegistry::new();
    registry
        .set(
            "dvd_remote.repeat_delay_ms",
            SettingValue::Int(-1),
            Origin::UserOverride,
        )
        .expect_err("a negative repeat delay must be refused");
    registry
        .set(
            "dvd_remote.auto_skip_warnings",
            SettingValue::Text("yes".into()),
            Origin::UserOverride,
        )
        .expect_err("a non-boolean must be refused");
    registry
        .set(
            "dvd_remote.default_audio_language",
            SettingValue::Text("fr".into()),
            Origin::UserOverride,
        )
        .expect("a language is free text");

    // The engine exposes exactly the sixteen canonical buttons.
    assert_eq!(
        disc_library::dvd_remote::BUTTONS,
        [
            "up", "down", "left", "right", "enter", "select", "menu", "title", "next", "previous",
            "angle", "audio", "subtitle", "top_menu", "play", "pause",
        ]
    );

    // The panel's four actions all drive the real disc end to end.
    let data = workspace("widget-registry");
    let disc = disc_fixture(&data);
    for action in [
        "inspect", "press", "jump", "keymap", "status", "frame", "window", "unload",
    ] {
        let mut payload = json!({"source": disc, "action": action});
        if action == "press" {
            payload["button"] = json!("enter");
        }
        if action == "window" {
            payload["window"] = json!("status");
        }
        let report = remote_cli(&data, payload);
        assert_eq!(report["action"], action, "{report}");
        assert_eq!(report["contract"], "disc_library.dvd_remote");
        assert_eq!(report["contract_version"], 2);
    }
}

#[test]
fn live_playback_decodes_real_video_audio_subtitles_and_advances_real_clock() {
    let root = workspace("live-playback");
    let data = root.join("data");
    let disc = disc_fixture(&root);
    let server = Serve::start(&data);

    // 1. Inspect renders the real authored PCI DVD menu VOB with 2 buttons.
    let menu1 = server.structured("dvd_remote", json!({"source": disc, "action": "inspect"}));
    assert_eq!(menu1["playback"]["media_backed"], true, "{menu1}");
    assert_eq!(menu1["playback"]["state"], "menu");
    assert_eq!(menu1["playback"]["video_codec"], "mpeg2");
    assert_eq!(menu1["playback"]["width"], 64);
    assert_eq!(menu1["playback"]["height"], 48);
    assert_eq!(menu1["playback"]["menu_buttons"], 2);
    assert_eq!(menu1["highlighted_button"], 1);
    let menu1_digest = menu1["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();

    // Moving down on the PCI menu changes highlighted button AND re-renders the highlight pixels.
    let menu2 = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "down"}),
    );
    assert_eq!(menu2["highlighted_button"], 2);
    assert_eq!(menu2["current_title"], 2);
    let menu2_digest = menu2["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(
        menu1_digest, menu2_digest,
        "PCI menu highlight navigation must change the rendered menu pixels"
    );

    // Move back up to button 1 and press Enter -> executes real VM JumpTT 1 + PGC SetGPRM r0 = 7!
    server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "up"}),
    );
    let playing = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "enter"}),
    );
    assert_eq!(playing["in_title"], true);
    assert_eq!(playing["playback"]["state"], "playing");
    assert_eq!(playing["playback"]["media_backed"], true);
    assert_eq!(playing["playback"]["clock_running"], true);
    assert!(playing["playback"]["frames_decoded"].as_u64().unwrap() >= 4);
    assert!(
        playing["playback"]["audio_samples_decoded"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(playing["playback"]["audio_codec"], "ac3");
    assert_eq!(playing["playback"]["audio_substream"], "0x80");
    assert!(
        playing["playback"]["vm_commands_executed"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert_eq!(
        playing["playback"]["gprm"][0], 7,
        "PGC VM command must update GPRM[0]"
    );
    let ang1_digest = playing["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();

    // 2. Real monotonic playback clock advances while playing and freezes on pause!
    std::thread::sleep(Duration::from_millis(180));
    let running = server.structured("dvd_remote", json!({"source": disc, "action": "status"}));
    let pos_running = running["position_ms"].as_u64().unwrap();
    assert!(
        pos_running >= 80,
        "live playback clock must advance while playing, got {pos_running} ms ({running})"
    );
    assert!(running["playback"]["frames_presented"].as_u64().unwrap() > 1);

    let paused = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "pause"}),
    );
    assert_eq!(paused["paused"], true);
    assert_eq!(paused["playback"]["state"], "paused");
    assert_eq!(paused["playback"]["clock_running"], false);
    let frozen_ms = paused["position_ms"].as_u64().unwrap();
    std::thread::sleep(Duration::from_millis(160));
    let still_paused = server.structured("dvd_remote", json!({"source": disc, "action": "status"}));
    assert_eq!(
        still_paused["position_ms"].as_u64().unwrap(),
        frozen_ms,
        "playback clock must remain frozen while paused"
    );

    // Resume playback -> clock advances strictly past the frozen point.
    server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "play"}),
    );
    std::thread::sleep(Duration::from_millis(140));
    let resumed = server.structured("dvd_remote", json!({"source": disc, "action": "status"}));
    assert!(
        resumed["position_ms"].as_u64().unwrap() > frozen_ms,
        "resumed playback clock must advance past {frozen_ms} ms ({resumed})"
    );

    // 3. Angle, audio, and subtitle switches re-decode different real media streams!
    let ang2 = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "angle"}),
    );
    assert_eq!(ang2["current_angle"], 2);
    assert_eq!(ang2["playback"]["active_cell"], 2);
    let ang2_digest = ang2["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(
        ang1_digest, ang2_digest,
        "switching angle must decode the alternate angle cell video"
    );

    let aud2 = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "audio"}),
    );
    assert_eq!(aud2["current_audio"], 2);
    assert_eq!(aud2["playback"]["audio_substream"], "0x81");
    assert!(aud2["playback"]["audio_samples_decoded"].as_u64().unwrap() > 0);

    let sub_on = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "subtitle"}),
    );
    assert_eq!(sub_on["current_subtitle"], 1);
    assert_eq!(sub_on["playback"]["subtitle_active"], true);
    assert!(
        sub_on["playback"]["subtitle_cues_decoded"]
            .as_u64()
            .unwrap()
            >= 1
    );
    let sub_digest = sub_on["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(
        ang2_digest, sub_digest,
        "enabling SPU subtitle stream must composite onto the decoded video frame"
    );

    // 4. Frame action writes a real lossless PNG of the decoded frame.
    let frame_png = root.join("live-frame.png");
    let frame_res = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "frame", "output": frame_png}),
    );
    assert_eq!(frame_res["frame"]["width"], 64);
    assert_eq!(frame_res["frame"]["height"], 48);
    let png_bytes = fs::read(&frame_png).expect("exported frame PNG");
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 5. Native remote window lifecycle (`open` -> `status` -> `pause` -> `close`) runs live over RPC
    //    and delivers real decoded PCM audio samples into the native OS AudioOutputSink.
    let win_open = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "window", "window": "open", "hidden": true}),
    );
    assert_eq!(win_open["window_open"], true, "{win_open}");
    assert_eq!(win_open["frame_width"], 64);
    assert_eq!(win_open["frame_height"], 48);
    assert_eq!(win_open["audio_output"]["backend"], "headless_monitor");
    assert_eq!(win_open["audio_output"]["sample_rate"], 48000);
    assert_eq!(win_open["audio_output"]["channels"], 2);
    assert!(
        win_open["audio_output"]["samples_written"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "live DVD remote window must write real decoded PCM samples to AudioOutputSink: {win_open}"
    );
    assert!(
        win_open["audio_output"]["chunks_written"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "live DVD remote window must deliver at least one PCM chunk: {win_open}"
    );
    let win_status = server.structured(
        "dvd_remote",
        json!({"action": "window", "window": "status"}),
    );
    assert_eq!(win_status["window_open"], true, "{win_status}");
    assert_eq!(win_status["audio_output"]["paused"], false);

    // Pausing playback immediately pauses and flushes the native audio sink.
    let _ = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "press", "button": "pause"}),
    );
    let win_paused = server.structured(
        "dvd_remote",
        json!({"action": "window", "window": "status"}),
    );
    assert_eq!(win_paused["audio_output"]["paused"], true, "{win_paused}");

    let win_close = server.structured("dvd_remote", json!({"action": "window", "window": "close"}));
    assert_eq!(win_close["window_open"], false, "{win_close}");
}

#[test]
fn iso_bluray_warning_skip_migration_and_local_failure_isolation() {
    let root = workspace("iso-bd-migrate");
    let data = root.join("data");

    // 1. Direct DVD ISO 9660 + UDF 1.02 image playback (without extracting!).
    let dvd_iso = dvd_iso_fixture(&root);
    let iso_inspect = remote_cli(&data, json!({"source": dvd_iso}));
    assert_eq!(iso_inspect["disc"], "dvd");
    assert_eq!(iso_inspect["source_kind"], "iso_image");
    assert_eq!(iso_inspect["playback"]["media_backed"], true);
    assert_eq!(iso_inspect["playback"]["menu_buttons"], 2);
    let iso_play = press(&data, &dvd_iso, "enter");
    assert_eq!(iso_play["in_title"], true);
    assert_eq!(iso_play["playback"]["state"], "playing");
    assert_eq!(iso_play["playback"]["audio_codec"], "ac3");
    assert!(
        iso_play["playback"]["audio_samples_decoded"]
            .as_u64()
            .unwrap()
            > 0
    );

    // 2. Direct Blu-ray UDF 2.50 ISO image playback with MovieObject, multi-angle, PGS, and pop-up menu!
    let bd_iso = bluray_fixture(&root, true);
    let bd_inspect = remote_cli(&data, json!({"source": bd_iso}));
    assert_eq!(bd_inspect["disc"], "bluray");
    assert_eq!(bd_inspect["source_kind"], "iso_image");
    let bd_play = press(&data, &bd_iso, "enter");
    assert_eq!(bd_play["in_title"], true);
    assert_eq!(bd_play["playback"]["media_backed"], true);
    assert_eq!(bd_play["playback"]["video_codec"], "mpeg2");
    assert_eq!(bd_play["playback"]["audio_codec"], "ac3");
    assert_eq!(bd_play["playback"]["active_clip"], "00000");
    assert!(
        bd_play["playback"]["vm_commands_executed"]
            .as_u64()
            .unwrap()
            >= 1
    );
    let bd_ang1_digest = bd_play["playback"]["frame_digest"]
        .as_str()
        .unwrap()
        .to_owned();

    // Switch Blu-ray angle -> decodes alternate clip `00001.m2ts`!
    let bd_ang2 = press(&data, &bd_iso, "angle");
    assert_eq!(bd_ang2["current_angle"], 2);
    assert_eq!(bd_ang2["playback"]["active_clip"], "00001");
    assert_ne!(
        bd_ang1_digest,
        bd_ang2["playback"]["frame_digest"].as_str().unwrap()
    );

    // Toggle Blu-ray PGS subtitle -> composites PGS display set onto frame!
    let bd_sub = press(&data, &bd_iso, "subtitle");
    assert_eq!(bd_sub["current_subtitle"], 1);
    assert!(
        bd_sub["playback"]["subtitle_cues_decoded"]
            .as_u64()
            .unwrap()
            >= 1
    );

    // Press `menu` during Blu-ray playback -> toggles interactive Pop-up Menu overlay!
    let bd_popup = press(&data, &bd_iso, "menu");
    assert_eq!(bd_popup["in_title"], true);
    assert_eq!(bd_popup["menu_open"], true);
    assert_eq!(bd_popup["menu_domain"], "popup_menu");
    assert_eq!(bd_popup["playback"]["state"], "popup_menu");
    press(&data, &bd_iso, "down");
    let bd_ch2 = press(&data, &bd_iso, "enter");
    assert_eq!(bd_ch2["menu_open"], false);
    assert_eq!(bd_ch2["current_chapter"], 2);

    // 3. Real `auto_skip_warnings` skips a leading 5-second silent warning intro title!
    let warn_disc = warning_intro_dvd_fixture(&root);
    let warn_data = root.join("warn-data");
    let skipped = remote_cli(
        &warn_data,
        json!({"source": warn_disc, "action": "inspect", "auto_skip_warnings": true}),
    );
    assert_eq!(
        skipped["current_title"], 2,
        "must skip warning title 1: {skipped}"
    );
    assert!(skipped["playback"]["warnings_skipped"].as_u64().unwrap() >= 1);

    // 4. Versioned R21 contract negotiation and legacy unversioned file migration.
    let mig_data = root.join("migrate-data");
    fs::create_dir_all(&mig_data).unwrap();
    let canon_iso = fs::canonicalize(&dvd_iso)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    // Write legacy unversioned session & keymap JSON files.
    fs::write(
        mig_data.join("dvd-remote-session.json"),
        json!({
            canon_iso: {
                "current_title": 1,
                "current_chapter": 2,
                "current_angle": 1,
                "current_audio": 1,
                "current_subtitle": 0,
                "in_title": true,
                "menu_open": false,
                "paused": true,
                "position_ms": 60_060,
            }
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        mig_data.join("dvd-remote-keymap.json"),
        json!({"go": "enter"}).to_string(),
    )
    .unwrap();
    let migrated = remote_cli(
        &mig_data,
        json!({"source": dvd_iso, "action": "status", "contract_version": 1}),
    );
    assert_eq!(migrated["contract_version"], 1);
    assert_eq!(migrated["migrated_from"], "legacy_unversioned");
    assert_eq!(migrated["current_chapter"], 2);
    assert_eq!(migrated["keymap"]["go"], "enter");
    let persisted_session: Value = serde_json::from_str(
        &fs::read_to_string(mig_data.join("dvd-remote-session.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(persisted_session["schema_version"], 2);
    assert_eq!(
        persisted_session["contract"],
        "disc_library.dvd_remote.session"
    );

    // Unsupported future contract version is locally refused without breaking valid calls.
    let bad_ver = cli_error(
        &mig_data,
        &[
            "--dvd-remote".into(),
            json!({"source": dvd_iso, "contract_version": 99}).to_string(),
        ],
    );
    assert!(
        bad_ver.contains("Unsupported dvd_remote contract 99"),
        "{bad_ver}"
    );

    // 5. Scoped local failure isolation: corrupt VOB fails locally without affecting healthy disc or server.
    let corrupt_disc = disc_fixture(&root.join("corrupt-wrap"));
    fs::write(
        corrupt_disc.join("VIDEO_TS/VTS_01_1.VOB"),
        vec![0xDEu8; 4096],
    )
    .unwrap();
    let server = Serve::start(&root.join("iso-server-data"));
    let bad_play = server.call(
        "dvd_remote",
        json!({"source": corrupt_disc, "action": "press", "button": "enter"}),
    );
    assert_eq!(
        bad_play["isError"], true,
        "corrupt VOB must refuse truthfully: {bad_play}"
    );
    // Optical drive selector for nonexistent drive fails locally.
    let bad_drive = server.call(
        "dvd_remote",
        json!({"source": "drive:99", "action": "inspect"}),
    );
    assert_eq!(bad_drive["isError"], true, "{bad_drive}");
    // Healthy DVD ISO and unrelated `list_jobs` still succeed cleanly afterward!
    let healthy = server.structured(
        "dvd_remote",
        json!({"source": dvd_iso, "action": "inspect"}),
    );
    assert_eq!(healthy["playback"]["media_backed"], true);
    assert!(server.structured("list_jobs", json!({}))["jobs"].is_array());
}

#[test]
fn progressive_playback_reaches_eos_without_looping_unloads_on_demand_and_reports_audio_truthfully()
{
    let root = workspace("progressive-audio-r16");
    let data = root.join("data");
    let server = Serve::start(&data);

    // 1. Long 40-frame multi-cell DVD plays progressively past 24 frames across cells
    //    and stops truthfully at end-of-stream (`state: "ended"`, `end_of_stream: true`)
    //    instead of modulo-looping a 24-frame prefix.
    let long_disc = long_progressive_dvd_fixture(&root);
    let started = server.structured(
        "dvd_remote",
        json!({"source": long_disc, "action": "press", "button": "enter"}),
    );
    assert_eq!(started["in_title"], true);
    assert_eq!(started["playback"]["state"], "playing");
    assert_eq!(started["playback"]["end_of_stream"], false);
    assert!(started["playback"]["frames_decoded"].as_u64().unwrap() >= 1);
    assert!(started["playback"]["resident_bytes"].as_u64().unwrap() > 0);
    assert!(started["playback"]["active_players"].as_u64().unwrap() >= 1);

    // Wait ~1.55s (> 40 frames / 29.97 fps = 1.335s) to traverse all 40 frames across both cells to EOS.
    std::thread::sleep(Duration::from_millis(1600));
    let ended = server.structured(
        "dvd_remote",
        json!({"source": long_disc, "action": "status"}),
    );
    assert_eq!(
        ended["playback"]["end_of_stream"], true,
        "40-frame title must reach truthful EOS without modulo-looping: {ended}"
    );
    assert_eq!(ended["playback"]["state"], "ended", "{ended}");
    assert_eq!(ended["playback"]["clock_running"], false, "{ended}");
    assert_eq!(
        ended["playback"]["total_frames_decoded"].as_u64().unwrap(),
        40,
        "must progressively decode all 40 frames across both cells: {ended}"
    );
    assert_eq!(
        ended["playback"]["frames_presented"].as_u64().unwrap(),
        40,
        "frames_presented must stop at EOS rather than growing modulo-forever: {ended}"
    );
    assert_eq!(ended["playback"]["active_cell"], 2, "{ended}");

    // On-demand R16 unload frees the cached player and resident frame buffer cleanly.
    let unloaded = server.structured(
        "dvd_remote",
        json!({"source": long_disc, "action": "unload"}),
    );
    assert_eq!(unloaded["action"], "unload");
    assert_eq!(unloaded["unloaded"], true, "{unloaded}");
    assert_eq!(unloaded["active_players"], 0, "{unloaded}");
    assert_eq!(unloaded["resident_bytes"], 0, "{unloaded}");

    // 2. Truthful audio telemetry: 24-bit 96 kHz DVD LPCM decodes real PCM preserving
    //    sample rate & bit depth; DTS reports `audio_decoded: false`, `audio_decode_status:
    //    "bitstream_only"`, `audio_samples_decoded: 0` with real bitstream header metadata.
    let audio_disc = lpcm_dts_dvd_fixture(&root);
    let lpcm_play = server.structured(
        "dvd_remote",
        json!({"source": audio_disc, "action": "press", "button": "enter"}),
    );
    assert_eq!(lpcm_play["playback"]["audio_codec"], "lpcm", "{lpcm_play}");
    assert_eq!(lpcm_play["playback"]["audio_decoded"], true, "{lpcm_play}");
    assert_eq!(lpcm_play["playback"]["audio_decode_status"], "decoded");
    assert_eq!(
        lpcm_play["playback"]["audio_sample_rate"], 96_000,
        "{lpcm_play}"
    );
    assert_eq!(lpcm_play["playback"]["audio_bit_depth"], 24, "{lpcm_play}");
    assert_eq!(lpcm_play["playback"]["audio_channels"], 2, "{lpcm_play}");
    assert!(
        lpcm_play["playback"]["audio_samples_decoded"]
            .as_u64()
            .unwrap()
            >= 16,
        "{lpcm_play}"
    );

    server.structured(
        "dvd_remote",
        json!({"source": audio_disc, "action": "jump", "title": 2}),
    );
    let dts_play = server.structured(
        "dvd_remote",
        json!({"source": audio_disc, "action": "status"}),
    );
    assert_eq!(dts_play["playback"]["audio_codec"], "dts", "{dts_play}");
    assert_eq!(dts_play["playback"]["audio_decoded"], false, "{dts_play}");
    assert_eq!(
        dts_play["playback"]["audio_decode_status"], "bitstream_only",
        "{dts_play}"
    );
    assert_eq!(
        dts_play["playback"]["audio_samples_decoded"], 0,
        "DTS must never fabricate decoded PCM sample counts: {dts_play}"
    );
    assert_eq!(dts_play["playback"]["audio_sample_rate"], 0, "{dts_play}");
    assert_eq!(dts_play["playback"]["audio_channels"], 0, "{dts_play}");
    assert_eq!(
        dts_play["playback"]["audio_bitstream_frames"], 1,
        "{dts_play}"
    );
    assert_eq!(
        dts_play["playback"]["audio_stream_sample_rate"], 48_000,
        "{dts_play}"
    );
    assert_eq!(
        dts_play["playback"]["audio_stream_channels"], 6,
        "{dts_play}"
    );
    assert_eq!(
        dts_play["playback"]["audio_stream_bit_depth"], 24,
        "{dts_play}"
    );

    // 3. Unsupported DVD VM opcode refuses locally with explicit diagnostic without harming other discs.
    let bad_vm_disc = unsupported_vm_dvd_fixture(&root.join("bad-vm"));
    let bad_vm = server.call(
        "dvd_remote",
        json!({"source": bad_vm_disc, "action": "press", "button": "enter"}),
    );
    assert_eq!(
        bad_vm["isError"], true,
        "unsupported VM opcode must fail: {bad_vm}"
    );
    assert!(
        bad_vm["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains("unsupported DVD VM"),
        "must report unsupported DVD VM opcode: {bad_vm}"
    );
    // Healthy disc still works cleanly after VM refusal.
    let still_ok = server.structured(
        "dvd_remote",
        json!({"source": audio_disc, "action": "status"}),
    );
    assert_eq!(still_ok["playback"]["media_backed"], true);
}

#[test]
fn frame_export_rejects_existing_files_hardlinks_symlinks_and_parent_traversal_over_cli_and_mcp() {
    let root = workspace("frame-safe-write");
    let data = root.join("data");
    let disc = disc_fixture(&root);
    let server = Serve::start(&data);

    // Move into title playback so a real decoded video frame is ready for export.
    let _ = remote_cli(
        &data,
        json!({"source": disc, "action": "press", "button": "enter"}),
    );

    // 1. Fresh non-existent PNG paths succeed cleanly via both CLI and MCP.
    let fresh_cli_png = root.join("fresh-cli.png");
    let cli_ok = remote_cli(
        &data,
        json!({"source": disc, "action": "frame", "output": fresh_cli_png}),
    );
    assert_eq!(cli_ok["frame"]["width"], 64, "{cli_ok}");
    assert_eq!(cli_ok["frame"]["height"], 48, "{cli_ok}");
    let png_bytes = fs::read(&fresh_cli_png).expect("fresh CLI PNG exists");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let fresh_mcp_png = root.join("fresh-mcp.png");
    let mcp_ok = server.structured(
        "dvd_remote",
        json!({"source": disc, "action": "frame", "output": fresh_mcp_png}),
    );
    assert_eq!(mcp_ok["frame"]["width"], 64, "{mcp_ok}");
    assert_eq!(mcp_ok["frame"]["height"], 48, "{mcp_ok}");
    assert!(fs::read(&fresh_mcp_png)
        .expect("fresh MCP PNG exists")
        .starts_with(b"\x89PNG\r\n\x1a\n"));

    // 2. Existing target file MUST be refused over both CLI and MCP without clobbering bytes.
    let sentinel = b"SENTINEL_EXISTING_FRAME_DO_NOT_OVERWRITE";
    let existing_png = root.join("existing.png");
    fs::write(&existing_png, sentinel).expect("write existing sentinel");

    let cli_exist_err = cli_error(
        &data,
        &[
            "--dvd-remote".to_owned(),
            json!({"source": disc, "action": "frame", "output": existing_png}).to_string(),
        ],
    );
    assert!(
        cli_exist_err.to_ascii_lowercase().contains("exist")
            || cli_exist_err.to_ascii_lowercase().contains("overwrite"),
        "CLI must refuse existing frame target: {cli_exist_err}"
    );
    assert_eq!(
        fs::read(&existing_png).unwrap(),
        sentinel,
        "CLI refusal must leave existing file untouched"
    );

    let mcp_exist = server.call(
        "dvd_remote",
        json!({"source": disc, "action": "frame", "output": existing_png}),
    );
    assert_eq!(
        mcp_exist["isError"], true,
        "MCP must refuse existing frame target: {mcp_exist}"
    );
    assert_eq!(
        fs::read(&existing_png).unwrap(),
        sentinel,
        "MCP refusal must leave existing file untouched"
    );

    // 3. Hardlink target MUST be refused over both CLI and MCP without clobbering linked bytes.
    let hardlink_origin = root.join("hardlink-origin.png");
    let hardlink_target = root.join("hardlink-target.png");
    let hardlink_sentinel = b"SENTINEL_HARDLINK_TARGET";
    fs::write(&hardlink_origin, hardlink_sentinel).expect("write hardlink origin");
    fs::hard_link(&hardlink_origin, &hardlink_target).expect("create hardlink");

    let cli_hl_err = cli_error(
        &data,
        &[
            "--dvd-remote".to_owned(),
            json!({"source": disc, "action": "frame", "output": hardlink_target}).to_string(),
        ],
    );
    assert!(
        cli_hl_err.to_ascii_lowercase().contains("exist")
            || cli_hl_err.to_ascii_lowercase().contains("hardlink")
            || cli_hl_err.to_ascii_lowercase().contains("overwrite"),
        "CLI must refuse hardlink target: {cli_hl_err}"
    );
    assert_eq!(fs::read(&hardlink_origin).unwrap(), hardlink_sentinel);

    let mcp_hl = server.call(
        "dvd_remote",
        json!({"source": disc, "action": "frame", "output": hardlink_target}),
    );
    assert_eq!(
        mcp_hl["isError"], true,
        "MCP must refuse hardlink target: {mcp_hl}"
    );
    assert_eq!(fs::read(&hardlink_origin).unwrap(), hardlink_sentinel);

    // 4. Parent-directory traversal ('..') MUST be refused over both CLI and MCP.
    let traversal_path = root.join("nested").join("..").join("escaped.png");
    let escaped_real = root.join("escaped.png");
    let cli_trav_err = cli_error(
        &data,
        &[
            "--dvd-remote".to_owned(),
            json!({"source": disc, "action": "frame", "output": traversal_path}).to_string(),
        ],
    );
    assert!(
        cli_trav_err.contains(".."),
        "CLI must reject '..' traversal: {cli_trav_err}"
    );
    assert!(
        !escaped_real.exists(),
        "CLI traversal must not create escaped file"
    );

    let mcp_trav = server.call(
        "dvd_remote",
        json!({"source": disc, "action": "frame", "output": traversal_path}),
    );
    assert_eq!(
        mcp_trav["isError"], true,
        "MCP must reject '..' traversal: {mcp_trav}"
    );
    assert!(
        mcp_trav["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .contains(".."),
        "MCP traversal error must mention '..': {mcp_trav}"
    );
    assert!(
        !escaped_real.exists(),
        "MCP traversal must not create escaped file"
    );

    // 5. Symbolic link target (valid + dangling) and symlinked parent directory MUST be refused
    //    over both CLI and MCP whenever the OS environment permits creating symlinks.
    let sym_target = root.join("symlink-victim.png");
    let sym_sentinel = b"SENTINEL_SYMLINK_VICTIM";
    fs::write(&sym_target, sym_sentinel).expect("write symlink victim");
    let sym_link = root.join("symlink-out.png");
    let dangling_target = root.join("dangling-victim.png");
    let dangling_link = root.join("dangling-out.png");
    let real_dir = root.join("real-dir");
    fs::create_dir_all(&real_dir).expect("create real dir");
    let sym_dir = root.join("sym-dir");

    #[cfg(unix)]
    let (file_sym_ok, dir_sym_ok) = (
        std::os::unix::fs::symlink(&sym_target, &sym_link).is_ok()
            && std::os::unix::fs::symlink(&dangling_target, &dangling_link).is_ok(),
        std::os::unix::fs::symlink(&real_dir, &sym_dir).is_ok(),
    );
    #[cfg(windows)]
    let (file_sym_ok, dir_sym_ok) = (
        std::os::windows::fs::symlink_file(&sym_target, &sym_link).is_ok()
            && std::os::windows::fs::symlink_file(&dangling_target, &dangling_link).is_ok(),
        std::os::windows::fs::symlink_dir(&real_dir, &sym_dir).is_ok(),
    );

    if file_sym_ok {
        let _ = cli_error(
            &data,
            &[
                "--dvd-remote".to_owned(),
                json!({"source": disc, "action": "frame", "output": sym_link}).to_string(),
            ],
        );
        let mcp_sym = server.call(
            "dvd_remote",
            json!({"source": disc, "action": "frame", "output": sym_link}),
        );
        assert_eq!(
            mcp_sym["isError"], true,
            "MCP must refuse symlink target: {mcp_sym}"
        );
        assert_eq!(fs::read(&sym_target).unwrap(), sym_sentinel);

        let _ = cli_error(
            &data,
            &[
                "--dvd-remote".to_owned(),
                json!({"source": disc, "action": "frame", "output": dangling_link}).to_string(),
            ],
        );
        let mcp_dangling = server.call(
            "dvd_remote",
            json!({"source": disc, "action": "frame", "output": dangling_link}),
        );
        assert_eq!(
            mcp_dangling["isError"], true,
            "MCP must refuse dangling symlink target: {mcp_dangling}"
        );
        assert!(
            !dangling_target.exists(),
            "dangling symlink target must never be created"
        );
    }

    if dir_sym_ok {
        let via_sym_dir = sym_dir.join("inside.png");
        let _ = cli_error(
            &data,
            &[
                "--dvd-remote".to_owned(),
                json!({"source": disc, "action": "frame", "output": via_sym_dir}).to_string(),
            ],
        );
        let mcp_sym_dir = server.call(
            "dvd_remote",
            json!({"source": disc, "action": "frame", "output": via_sym_dir}),
        );
        assert_eq!(
            mcp_sym_dir["isError"], true,
            "MCP must refuse symlink parent dir: {mcp_sym_dir}"
        );
        assert!(!real_dir.join("inside.png").exists());
    }
}
