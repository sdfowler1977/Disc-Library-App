//! End-to-end ownership of the DVD/BD virtual remote: the shipped binary is
//! driven through both the command line and the served local RPC surface
//! against a synthetic two-title DVD, and the registry, widget and digest
//! contracts that carry the operation are held to the same disc.

use disc_library::{
    disc_optical::ifo::{
        build_vmg_ifo, build_vts_ifo, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec,
        PgcSpec, VtsSpec,
    },
    settings_registry::{self, Origin, SettingValue, SettingsRegistry},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the system clock runs")
        .as_micros();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("dvd-remote-{name}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&root).expect("the workspace is created");
    root
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> std::process::Output {
    Command::new(binary())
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
    cli_json(
        data,
        &["--dvd-remote".to_owned(), payload.to_string()],
    )
}

fn press(data: &Path, disc: &Path, button: &str) -> Value {
    remote_cli(data, json!({"source": disc, "action": "press", "button": button}))
}

/// The served product surface: one HTTP request per connection, bearer key
/// from the data directory, Host header naming the port.
struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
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
        let key =
            fs::read_to_string(data.join("harness-v2.key")).expect("the harness key exists");
        Self { child, port, key }
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).expect("the JSON-RPC reply");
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

/// A synthetic two-title DVD. Title one carries three chapters of one minute,
/// two angles, English and French audio, English and French subtitles and one
/// menu VM command; title two carries two chapters, one angle and Japanese
/// audio. Every count and duration below is read back from the IFO bytes the
/// builders write, never asserted from a constant alone.
fn disc_fixture(root: &Path) -> PathBuf {
    let disc = root.join("disc");
    let video_ts = disc.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");
    let first = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 2,
        audio_tracks: vec![
            AudioTrack {
                index: 0,
                coding: AudioCoding::Ac3,
                channels: 6,
                language: "en".to_string(),
                role: AudioRole::Normal,
            },
            AudioTrack {
                index: 1,
                coding: AudioCoding::Ac3,
                channels: 2,
                language: "fr".to_string(),
                role: AudioRole::VisuallyImpaired,
            },
        ],
        pgcs: vec![PgcSpec {
            chapters: 3,
            cells: vec![
                CellSpec { vob_id: 1, cell_id: 1, first_sector: 0, last_sector: 90_000, duration_secs: 60 },
                CellSpec { vob_id: 1, cell_id: 2, first_sector: 90_001, last_sector: 180_000, duration_secs: 60 },
                CellSpec { vob_id: 1, cell_id: 3, first_sector: 180_001, last_sector: 270_000, duration_secs: 60 },
            ],
            vm_commands: vec![[0xE9, 0x01, 0, 0, 0, 0, 0, 0]],
        }],
    };
    let second = VtsSpec {
        vts_number: 2,
        aspect: AspectRatio::Ratio4x3,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Dts,
            channels: 6,
            language: "ja".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 2,
            cells: vec![
                CellSpec { vob_id: 2, cell_id: 1, first_sector: 0, last_sector: 67_500, duration_secs: 45 },
                CellSpec { vob_id: 2, cell_id: 2, first_sector: 67_501, last_sector: 135_000, duration_secs: 45 },
            ],
            vm_commands: vec![],
        }],
    };
    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        build_vmg_ifo(&[first.clone(), second.clone()], &[]),
    )
    .expect("the VMG IFO is written");
    let mut first_ifo = build_vts_ifo(&first);
    // The VTS subtitle pointer table at 0x254: a stream count followed by
    // six-byte entries whose language lives at entry + 2.
    first_ifo[0x254..0x256].copy_from_slice(&2u16.to_be_bytes());
    first_ifo[0x258..0x25A].copy_from_slice(b"en");
    first_ifo[0x25E..0x260].copy_from_slice(b"fr");
    fs::write(video_ts.join("VTS_01_0.IFO"), first_ifo).expect("the first VTS IFO is written");
    fs::write(video_ts.join("VTS_02_0.IFO"), build_vts_ifo(&second))
        .expect("the second VTS IFO is written");
    disc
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
        fs::canonicalize(source).expect("the disc canonicalizes").display().to_string(),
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
        "source", "disc", "titles", "current_title", "warnings", "repeat_delay_ms", "keymap",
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
        json!(["inspect", "press", "jump", "keymap"]),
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
    assert_eq!(cli_final, rpc_final, "both entrypoints drive one session");
    let last = rpc_final.expect("the final report");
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
    assert_eq!(report["current_subtitle"], 0, "title two carries no subtitles");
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
        (json!({"title": 3}), "title 3 is not on this disc (2 titles)"),
        (json!({"title": 1, "chapter": 4}), "chapter 4 is not on title 1 (3 chapters)"),
        (json!({"title": 2, "angle": 2}), "angle 2 is not on title 2 (1 angles)"),
        (json!({"title": 1, "audio": 3}), "audio track 3 is not on title 1 (2 tracks)"),
        (json!({"title": 2, "subtitle": 1}), "subtitle 1 is not on title 2 (0 streams)"),
        (json!({"title": 0}), "title 0 is not on this disc (2 titles)"),
    ];
    for (payload, message) in refusals {
        let mut input = json!({"source": disc, "action": "jump"});
        input.as_object_mut().expect("object").extend(payload.as_object().cloned().unwrap());
        let error = cli_error(&data, &[
            "--dvd-remote".to_owned(),
            input.to_string(),
        ]);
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
        (json!({"title": 3}), "title 3 is not on this disc (2 titles)"),
        (json!({"title": 2, "subtitle": 1}), "subtitle 1 is not on title 2 (0 streams)"),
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
    assert_eq!(report["keymap"], json!({"ok": "enter", "select": "enter"}), "{report}");
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(data.join("dvd-remote-keymap.json")).expect("the keymap file"))
            .expect("the keymap is JSON");
    assert_eq!(saved, json!({"ok": "enter"}));

    // The applied alias drives the disc through the command entrypoint.
    let report = press(&data, &disc, "ok");
    assert_eq!(report["button"], "ok");
    assert_eq!(report["in_title"], true, "{report}");

    let error = cli_error(&data, &[
        "--dvd-remote".to_owned(),
        json!({"source": disc, "action": "keymap", "keymap": "apply", "alias": "x", "button": "warp"}).to_string(),
    ]);
    assert!(error.contains("Unknown button \"warp\""), "{error}");

    let error = cli_error(&data, &[
        "--dvd-remote".to_owned(),
        json!({"source": disc, "action": "keymap", "keymap": "save"}).to_string(),
    ]);
    assert!(error.contains("Unknown keymap mode \"save\""), "{error}");

    let error = cli_error(&data, &[
        "--dvd-remote".to_owned(),
        json!({"source": disc, "action": "keymap", "keymap": "apply", "button": "enter"}).to_string(),
    ]);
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
    let direct_press = disc_library::dvd_remote::operation(&json!({"source": disc, "action": "press", "button": "enter"}))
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
    let entry = &saved[source.as_str()];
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
        (json!({"source": empty}), "no DVD or Blu-ray structure found at"),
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
        let error = cli_error(
            &data,
            &["--dvd-remote".to_owned(), input.to_string()],
        );
        assert!(error.contains(message), "{error} must carry {message:?}");
        let result = server.call("dvd_remote", input);
        assert_eq!(result["isError"], true, "{result}");
        assert_eq!(
            result["content"][0]["text"], error.trim(),
            "the served product must refuse identically"
        );
    }
}

#[test]
fn widget_registry_and_catalog_carry_the_operation() {
    let source = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("the operations widget declaration");
    let document: Value = serde_json::from_str(&source).expect("the widget is JSON");
    let control = &document["controls"]["dvd_remote"];
    assert_eq!(control["label"], "Virtual remote", "{control}");
    assert_eq!(
        control["actions"],
        json!(["inspect", "press", "jump", "keymap"]),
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
        assert!(fields.iter().any(|field| field == expected), "the panel is missing {expected}: {fields:?}");
    }

    // The digest is the canonical digest of the whole declaration.
    assert_eq!(
        document["content_digest"],
        disc_library::dazzle_capture_studio_widgets::canonical_digest(&source),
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
    let operations: Vec<&str> = settings_registry::OPERATIONS.iter().map(|op| op.0).collect();
    for name in document["controls"].as_object().expect("the controls").keys() {
        assert!(
            operations.contains(&name.as_str()) || STUDIO_ACTIONS.contains(&name.as_str()),
            "control {name} has no backend wiring"
        );
    }
    let entry = settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "dvd_remote")
        .expect("the remote is a registered operation");
    assert_eq!(entry.2, "{}", "the operation carries no mandatory request fields");

    // The registry holds the five runtime settings with their defaults, and
    // validates what the settings store may carry.
    let registry = SettingsRegistry::new();
    assert_eq!(registry.get_text("dvd_remote.default_audio_language").expect("the default"), "");
    assert_eq!(registry.get_text("dvd_remote.default_subtitle_language").expect("the default"), "");
    assert!(!registry.get_bool("dvd_remote.auto_skip_warnings").expect("the default"));
    assert!(!registry.get_bool("dvd_remote.resume_last_position").expect("the default"));
    assert_eq!(registry.get_int("dvd_remote.repeat_delay_ms").expect("the default"), 250);
    let mut registry = SettingsRegistry::new();
    registry
        .set("dvd_remote.repeat_delay_ms", SettingValue::Int(-1), Origin::UserOverride)
        .expect_err("a negative repeat delay must be refused");
    registry
        .set("dvd_remote.auto_skip_warnings", SettingValue::Text("yes".into()), Origin::UserOverride)
        .expect_err("a non-boolean must be refused");
    registry
        .set("dvd_remote.default_audio_language", SettingValue::Text("fr".into()), Origin::UserOverride)
        .expect("a language is free text");

    // The engine exposes exactly the sixteen canonical buttons.
    assert_eq!(
        disc_library::dvd_remote::BUTTONS,
        [
            "up", "down", "left", "right", "enter", "select", "menu", "title", "next",
            "previous", "angle", "audio", "subtitle", "top_menu", "play", "pause",
        ]
    );

    // The panel's four actions all drive the real disc end to end.
    let data = workspace("widget-registry");
    let disc = disc_fixture(&data);
    for action in ["inspect", "press", "jump", "keymap"] {
        let mut payload = json!({"source": disc, "action": action});
        if action == "press" {
            payload["button"] = json!("enter");
        }
        let report = remote_cli(&data, payload);
        assert_eq!(report["action"], action, "{report}");
    }
}