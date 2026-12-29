//! Exercise the served operation catalog, protocol envelopes, CLI, and their effects.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

use disc_library::settings_registry::OPERATIONS;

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
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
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
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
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
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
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

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name":name,"arguments":arguments}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result
            .get("structuredContent")
            .expect("missing operation payload")
            .clone()
    }

    fn rejects(&self, name: &str, arguments: Value, field: &str) {
        let message = self.fails(name, arguments.clone());
        assert!(
            message.contains(field),
            "{name}: {message}, expected {field}"
        );
        self.call("list_jobs", json!({}));
        let (_, reply) =
            self.post(&json!({"jsonrpc":"2.0","id":7,"method":name,"params":arguments}));
        assert_eq!(reply["error"]["code"], -32602, "{name}: {reply}");
        assert!(
            reply["error"]["message"].as_str().unwrap().contains(field),
            "{name}: {reply}"
        );
        self.call("list_jobs", json!({}));
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(true),
            "the {name} call fails: {result}"
        );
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
    for &(name, _, _) in OPERATIONS {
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
        assert_eq!(schema["oneOf"][1]["required"], json!(["input"]));
        assert_eq!(schema["oneOf"][1]["maxProperties"], 1);
        let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
        assert_eq!(direct["additionalProperties"], false);
        for key in direct["properties"]
            .as_object()
            .unwrap()
            .keys()
            .filter(|k| *k != "input")
        {
            assert_eq!(
                direct["properties"][key], schema["properties"][key],
                "{name}.{key}"
            );
        }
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
            "menu_picture",
            "subpicture_png",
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
            "open_menu"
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
    assert_eq!(props["subtitle"]["type"], json!(["integer", "null"]));
    assert!(tools.iter().any(|t| t["name"] == "settings_describe"));
    for (name, keys) in [
        ("audio_restoration","downmix format maximum_gain_db media minimum_gain_db source_path track"),
        ("capture_playbooks","limits source_path"),
        ("capture_studio_widgets","live state"),
        ("codec_widgets","bitrate_kbps codec frame_rate hardware height quality width"),
        ("drive_watch","cancel_job"),
        ("hotkey_macros","mute persist save_path scene shortcut source_name source_path track source_wav resource_mode"),
        ("interchange_atoms","drop_frame pixel_aspect_ratio rate source_path timecode"),
        ("keyframe_motion","source_path"),
        ("media_organizer","album apply artist directory extensions genre probe_content source_path track undo year"),
        ("mixer_widgets","format maximum_gain_db media minimum_gain_db source_path tracks"),
        ("motion_graphics","degrees easing end_degrees end_opacity end_x end_y keyframes opacity position scale source_path start_opacity start_x start_y"),
        ("multicam_sync","format media source_path"),
        ("proxy_smartrender","source_path"),
        ("render_queue","ids name persistent preset queue settings"),
        ("scene_transitions","format media source_path"),
        ("studio_audio_mixer","format maximum_gain_db media minimum_gain_db source_path"),
        ("time_remap","format media source_path"),
        ("timeline_edl","source_path"),
        ("transport_srt","source_path"),
        ("video_filters","effects source_path"),
    ] {
        let schema = &tools.iter().find(|tool|tool["name"] == name).unwrap()["inputSchema"];
        for key in keys.split_whitespace() {
            assert!(schema["properties"].get(key).is_some(),"{name}.{key}");
        }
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
    assert!(
        mistyped.contains("Unknown dvd_nav field 'titel'"),
        "{mistyped}"
    );
    let unknown = server.fails("dvd_nav", json!({"bogus": 1}));
    assert!(
        unknown.contains("Unknown dvd_nav field 'bogus'"),
        "{unknown}"
    );
    let wrong_type = server.fails("dvd_nav", json!({"title": "x"}));
    assert!(wrong_type.contains("Invalid title"), "{wrong_type}");
    let mixed = server.fails("dvd_nav", json!({"input": "{}", "title": 1}));
    assert!(
        mixed.contains("Use either input or direct operation arguments"),
        "{mixed}"
    );

    server.rejects("dvd_nav", json!({"input":"{\"titel\":1}"}), "titel");
    let mut packet = vec![
        0, 0, 0, 4, 0, 0x5a, 0, 0, 0, 1, 2, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0,
        0x1e, 0, 0x21, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
    ];
    let len = packet.len() as u16;
    packet[..2].copy_from_slice(&len.to_be_bytes());
    let spu = data.join("menu.spu");
    let clut = data.join("palette.clut");
    fs::write(&spu, packet).unwrap();
    let mut colors = [0u8; 48];
    colors[42..45].copy_from_slice(&[255, 128, 128]);
    fs::write(&clut, colors).unwrap();
    for i in 0..3 {
        let output = data.join(format!("menu-{i}.png"));
        let request =
            json!({"action":"subpicture_png","packet":spu,"palette":clut,"output":output});
        let result = server.call("dvd_nav", forms(&request)[i].clone());
        assert!(result.is_object(), "{result}");
        let bytes = fs::read(output).unwrap();
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&bytes[16..24], &[0, 0, 0, 4, 0, 0, 0, 2]);
    }
}

fn forms(request: &Value) -> [Value; 3] {
    [
        request.clone(),
        json!({"input":request}),
        json!({"input":request.to_string()}),
    ]
}

#[test]
fn all_registered_operations_reject_unknown_keys_before_execution() {
    let data = scratch("strict-requests");
    let server = Server::start(&data);
    server.handshake();
    for &(name, _, _) in OPERATIONS {
        let request = json!({"zzz_bogus":true});
        for payload in forms(&request) {
            server.rejects(name, payload, "zzz_bogus");
        }
        let flag = format!("--{}", name.replace('_', "-"));
        let error = cli_failure(&data, &flag, request);
        assert!(error.contains("zzz_bogus"), "{name}: {error}");
        assert!(command(&data, &["--settings-get", "capture.mode"])
            .output()
            .unwrap()
            .status
            .success());
    }
}

#[test]
fn unnamed_budget_modules_keep_the_engine_diagnostic_without_changing_residency() {
    let data = scratch("strict-modules");
    let server = Server::start(&data);
    server.handshake();
    let status = || server.call("memory_budget", json!({"action":"status"}))["modules"].clone();
    let before = status();
    assert!(before.is_array());
    for action in ["load", "touch", "unload"] {
        for payload in forms(&json!({"action":action, "name":""})) {
            server.rejects("memory_budget", payload.clone(), "names no module");
            let message = cli_failure(&data, "--memory-budget", payload);
            assert!(message.contains("names no module"), "{message}");
            assert_eq!(status(), before);
        }
    }
}

#[test]
fn live_hotkey_typos_and_key_up_do_not_fire_actions() {
    let data = scratch("strict-keys");
    // Automatic track allocation starts with no tracks on a fresh server.
    assert!(command(&data, &["--settings-set", "studio.audio_tracks=1"])
        .output()
        .unwrap()
        .status
        .success());
    let server = Server::start(&data);
    server.handshake();
    let muted = || {
        let status = server.call("studio_status", json!({}));
        status["audio_tracks"][0]["muted"]
            .as_bool()
            .unwrap_or_else(|| panic!("missing track 1 mute state: {status}"))
    };
    let before = muted();
    assert!(!before);
    let binding = json!({"stroke":"ctrl+q","bindings":{"ctrl+q":{"kind":"toggle_source_mute"}}});
    let mut typo = binding.clone();
    typo["preesed"] = json!(false);
    let mut nested = binding.clone();
    nested["bindings"]["ctrl+q"]["muted"] = json!(true);
    let mut keyup = binding.clone();
    keyup["pressed"] = json!(false);
    for i in 0..3 {
        for (bad, field) in [(&typo, "preesed"), (&nested, "bindings.ctrl+q.muted")] {
            server.rejects("hotkey_macros", forms(bad)[i].clone(), field);
            assert_eq!(muted(), before);
        }
        let result = server.call("hotkey_macros", forms(&keyup)[i].clone());
        assert_eq!(result["actions_run"], 0);
        assert_eq!(muted(), before);
        let result = server.rpc("hotkey_macros", forms(&binding)[i].clone());
        assert_eq!(result["actions_run"], 1);
        assert_ne!(muted(), before);
        server.call("hotkey_macros", forms(&binding)[i].clone());
        assert_eq!(muted(), before);
    }
    let list = json!([{"stroke":"ctrl+q","operation":{"kind":"toggle_source_mute"}}]);
    for args in [
        json!({"stroke":"ctrl+q","bindings":list}),
        json!({"stroke":"ctrl+q","bindings":list.to_string()}),
        json!({"stroke":"ctrl+q","profile":{"format":"hotkey-macro-profile",
               "bindings":list,"macros":[],"rules":[]}}),
    ] {
        let mut bad = args.clone();
        bad["focused"] = json!(false);
        bad["preesed"] = json!(false);
        server.rejects("hotkey_macros", json!({"input":bad}), "preesed");
        assert_eq!(muted(), before);
        assert_eq!(server.call("hotkey_macros", args)["actions_run"], 1);
        assert_ne!(muted(), before);
        server.call("hotkey_macros", binding.clone());
        assert_eq!(muted(), before);
    }
    server.rejects(
        "hotkey_macros",
        json!({"stroke":"ctrl+q",
        "bindings":nested["bindings"].to_string()}),
        "bindings.ctrl+q.muted",
    );
    assert_eq!(muted(), before);
}

#[test]
fn capture_and_filter_nested_errors_are_atomic() {
    let data = scratch("strict-fields");
    let server = Server::start(&data);
    server.handshake();
    let source = data.join("image.ppm");
    let mut ppm = b"P6\n4 2\n255\n".to_vec();
    ppm.extend(0u8..24);
    fs::write(&source, ppm).unwrap();
    for i in 0..3 {
        let snapshot = server.call(
            "capture_studio_widgets",
            forms(&json!({"state":{},"live":{"recording":true}}))[i].clone(),
        );
        assert_eq!(snapshot["live"]["recording"], false);
        let saved = fs::read(data.join("studio.json")).unwrap();
        for (bad, field) in [
            (
                json!({"state":{"widget.disc-library.capture-studio":{"coedc":"av1"}}}),
                "state.widget.disc-library.capture-studio.coedc",
            ),
            (
                json!({"commands":[{"command":"set_frame_rate","parameter":"60"},{"command":"start_capture","preesed":false}]}),
                "commands[1].preesed",
            ),
            (
                json!({"commands":[{"command":"select_codec","parameter":"hevc","rows":2}]}),
                "commands[0].rows",
            ),
        ] {
            server.rejects("capture_studio_widgets", forms(&bad)[i].clone(), field);
            assert_eq!(fs::read(data.join("studio.json")).unwrap(), saved);
            assert_eq!(
                server.call("capture_studio_widgets", json!({}))["state"],
                snapshot["state"]
            );
        }
        let output = data.join(format!("crop-{i}.ppm"));
        let mut crop = json!({"source":source,"output":output,"effects":[{"effect":"crop_pad","crop_width":2,"crop_height":2}]});
        crop["effects"][0]["crop_widht"] = json!(3);
        server.rejects(
            "video_filters",
            forms(&crop)[i].clone(),
            "effects[0].crop_widht",
        );
        assert!(!output.exists());
        crop["effects"][0]
            .as_object_mut()
            .unwrap()
            .remove("crop_widht");
        server.call("video_filters", forms(&crop)[i].clone());
        let bytes = fs::read(&output).unwrap();
        assert!(bytes.starts_with(b"P6\n2 2\n255\n"), "{bytes:?}");
        assert_eq!(&bytes[11..], &[0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]);
    }
}

fn tone(path: &Path) {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend(16_036u32.to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(8_000u32.to_le_bytes());
    bytes.extend(16_000u32.to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(16_000u32.to_le_bytes());
    for i in 0..8000 {
        bytes.extend(
            ((5000.0 * (std::f64::consts::TAU * 440.0 * i as f64 / 8000.0).sin()) as i16)
                .to_le_bytes(),
        );
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn mixer_bounds_and_multiline_playbooks_publish_audio_on_each_route() {
    let data = scratch("strict-sound");
    let server = Server::start(&data);
    server.handshake();
    let source = data.join("in.wav");
    tone(&source);
    for (op, mut request, frames) in [
        (
            "studio_audio_mixer",
            json!({"source":source,"gain_db":2,"minimum_gain_db":-10,"maximum_gain_db":6}),
            8000,
        ),
        (
            "capture_playbooks",
            json!({"source":source,"limits":{"playbook_lines":5},"text":"# Recording\n```action\ntrim start_ms=0 end_ms=100\n```\n"}),
            800,
        ),
    ] {
        let mut reference = None;
        for i in 0..7 {
            let output = data.join(format!("{op}-{i}.wav"));
            request["output"] = json!(output);
            let mut typo = request.clone();
            let field = if op == "capture_playbooks" {
                typo["limits"]["playbok_lines"] = json!(7);
                "limits.playbok_lines"
            } else {
                typo["max_gain_dbb"] = json!(5);
                "max_gain_dbb"
            };
            let flag = format!("--{}", op.replace('_', "-"));
            let payload = forms(&request)[i % 3].clone();
            if i == 6 {
                assert!(cli_failure(&data, &flag, typo).contains(field));
            } else {
                server.rejects(op, forms(&typo)[i % 3].clone(), field);
            }
            assert!(!output.exists());
            let result: Value = match i {
                0..=2 => server.call(op, payload),
                3..=5 => server.rpc(op, payload),
                _ => {
                    let answer = command(&data, &[&flag, &request.to_string()])
                        .output()
                        .unwrap();
                    assert!(
                        answer.status.success(),
                        "{}",
                        String::from_utf8_lossy(&answer.stderr)
                    );
                    serde_json::from_slice(&answer.stdout).unwrap()
                }
            };
            assert_eq!(result["frames"], frames, "{result}");
            if op == "capture_playbooks" {
                assert_eq!(result["actions_run"], 1);
            }
            let bytes = fs::read(output).unwrap();
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(&bytes[24..28], &8000u32.to_le_bytes());
            let align = u16::from_le_bytes(bytes[32..34].try_into().unwrap()) as usize;
            let start = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
            assert_eq!(bytes.len() - start, align * frames);
            assert!(bytes[start..].iter().any(|&b| b != 0));
            assert_eq!(&bytes, reference.get_or_insert_with(|| bytes.clone()));
        }
    }
}

#[test]
fn rejected_saved_defaults_leave_last_working_values_in_place() {
    let data = scratch("strict-settings");
    let server = Server::start(&data);
    server.handshake();
    for (key, good, bad) in [
        (
            "capture_studio_widgets",
            json!({"state":{}}),
            json!({"state":{},"commands":[{"command":"start_capture"}]}),
        ),
        (
            "dvd_nav",
            json!({"title":2,"subtitle":null}),
            json!({"titel":7}),
        ),
        (
            "video_filters",
            json!({"amount":1.25}),
            json!({"ammount":5}),
        ),
        (
            "video_filters",
            json!({"amount":1.25}),
            json!({"effects":[{"effect":"crop_pad","crop_widht":3}]}),
        ),
        (
            "capture_playbooks",
            json!({"limits":{"playbook_lines":5}}),
            json!({"limits":{"playbok_lines":5}}),
        ),
        (
            "interchange_atoms",
            json!({"timecode":{"rate":"24","hours":1}}),
            json!({"timecode":{"rate":"24","hours":1},"timecode_hours":2}),
        ),
        (
            "interchange_atoms",
            json!({"timecode_rate":"24","timecode_hours":1}),
            json!({"timecode":{"rate":"24"},"drop_frame":true}),
        ),
        (
            "interchange_atoms",
            json!({"pixel_aspect_ratio":{"horizontal":4,"vertical":3}}),
            json!({"pixel_aspect_ratio":{"horizontal":4,"vertical":3},"horizontal":16}),
        ),
    ] {
        let result = command(&data, &["--settings-set", &format!("{key}={good}")])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let previous = fs::read(data.join("studio.json")).unwrap();
        assert!(
            !command(&data, &["--settings-set", &format!("{key}={bad}")])
                .output()
                .unwrap()
                .status
                .success()
        );
        assert_eq!(fs::read(data.join("studio.json")).unwrap(), previous);
        let stored = server.call("settings_get", json!({"key":key}));
        assert_eq!(
            serde_json::from_str::<Value>(stored["value"].as_str().unwrap()).unwrap(),
            good
        );
        server.fails("settings_set", json!({"key":key,"value":bad.to_string()}));
        assert_eq!(fs::read(data.join("studio.json")).unwrap(), previous);
        server.call("list_jobs", json!({}));
    }
}

#[test]
fn interchange_atoms_rejects_mixed_timecode_and_par_before_media_work_and_preserves_valid_forms() {
    let data = scratch("strict-interchange-timecode");
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "interchange_atoms")
        .expect("interchange_atoms tool");
    let schema = &tool["inputSchema"];
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert!(
        schema["allOf"].as_array().is_some_and(|a| a.len() == 2),
        "interchange_atoms must advertise mutual-exclusion constraints: {schema}"
    );
    assert_eq!(schema["allOf"], direct["allOf"]);

    // Build a real MP4 source via photo_slideshow so media writes are genuine.
    let ppm = data.join("frame.ppm");
    let mut bytes = b"P6\n64 32\n255\n".to_vec();
    for y in 0..32u8 {
        for x in 0..64u8 {
            bytes.extend_from_slice(&[x.wrapping_mul(4), y.wrapping_mul(8), 40]);
        }
    }
    fs::write(&ppm, bytes).unwrap();
    let movie = data.join("source.mp4");
    server.call(
        "photo_slideshow",
        json!({
            "images": [ppm],
            "output": movie,
            "width": 64,
            "height": 32,
            "fps": 24,
            "duration_ms": 200
        }),
    );
    assert!(fs::metadata(&movie).unwrap().len() > 200);

    // Mixed nested + flat timecode and mixed nested + flat PAR must be rejected
    // before media work on MCP tools/call, direct JSON-RPC (-32602), and CLI.
    let missing_source = data.join("never-exists.mp4");
    for (mixed, expected) in [
        (
            json!({
                "source": missing_source,
                "output": data.join("mixed-hours.mp4"),
                "timecode": {"rate": "24", "hours": 1},
                "timecode_hours": 2
            }),
            "Use either timecode or flat timecode fields",
        ),
        (
            json!({
                "source": movie,
                "output": data.join("mixed-rate.mp4"),
                "timecode": {"rate": "24", "hours": 1},
                "timecode_rate": "29.97"
            }),
            "Use either timecode or flat timecode fields",
        ),
        (
            json!({
                "source": movie,
                "output": data.join("mixed-drop.mp4"),
                "timecode": {"rate": "29.97", "hours": 1},
                "drop_frame": true
            }),
            "Use either timecode or flat timecode fields",
        ),
        (
            json!({
                "source": movie,
                "output": data.join("mixed-par.mp4"),
                "pixel_aspect_ratio": {"horizontal": 4, "vertical": 3},
                "horizontal": 16
            }),
            "Use either pixel_aspect_ratio or flat spacing fields",
        ),
    ] {
        let out = PathBuf::from(mixed["output"].as_str().unwrap());
        for payload in forms(&mixed) {
            server.rejects("interchange_atoms", payload, expected);
            assert!(!out.exists());
        }
        let err = cli_failure(&data, "--interchange-atoms", mixed);
        assert!(err.contains(expected), "{err}");
        assert!(!out.exists());
    }

    // Valid nested-only and flat-only forms succeed on real MP4 across MCP,
    // direct JSON-RPC, and CLI, producing identical MP4 bytes and tmcd atoms.
    let nested_out = data.join("valid-nested.mp4");
    let flat_out = data.join("valid-flat.mp4");
    let rpc_out = data.join("valid-rpc.mp4");
    let nested_res = server.call(
        "interchange_atoms",
        json!({"source": movie, "output": nested_out, "timecode": {"rate": "24", "hours": 1}}),
    );
    let flat_res = server.call(
        "interchange_atoms",
        json!({"input": {"source": movie, "output": flat_out, "timecode_rate": "24", "timecode_hours": 1}}),
    );
    let rpc_res = server.rpc(
        "interchange_atoms",
        json!({"source": movie, "output": rpc_out, "rate": "24", "timecode_hours": 1}),
    );
    assert_eq!(
        nested_res["atoms"]["timecode"],
        flat_res["atoms"]["timecode"]
    );
    assert_eq!(
        nested_res["atoms"]["timecode"],
        rpc_res["atoms"]["timecode"]
    );
    assert_eq!(
        nested_res["atoms"]["timecode"],
        json!({"rate": "24", "hours": 1, "minutes": 0, "seconds": 0, "frames": 0, "drop_frame": false})
    );
    assert_eq!(fs::read(&nested_out).unwrap(), fs::read(&flat_out).unwrap());
    assert_eq!(fs::read(&nested_out).unwrap(), fs::read(&rpc_out).unwrap());
}
