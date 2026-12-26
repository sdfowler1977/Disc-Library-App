//! The preview viewport vertical: one operation wired from the crate root
//! through the command line, the served RPC surface, the settings registry and
//! the operations widget. Every check here drives the shipped binary - no
//! stubs, no mocks, no second implementation of the framing math.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "preview-viewport-{name}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&path).expect("the scratch directory is created");
    path
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    Command::new(binary())
        .args(args)
        .current_dir(data)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the binary runs")
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

/// Write one solid-colour binary P6 PPM picture, the format the preview
/// viewport reads and writes.
fn ppm(path: &Path, width: u32, height: u32, rgb: [u8; 3]) {
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for _ in 0..(width as usize * height as usize) {
        bytes.extend_from_slice(&rgb);
    }
    fs::write(path, bytes).expect("the fixture is written");
}

fn operation(data: &Path, payload: Value) -> Value {
    cli_json(data, &["--preview-viewport", &payload.to_string()])
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        let mut rows = [""; 16];
        rows[9] = "true";
        fs::write(
            data.join("settings"),
            format!(
                "{}\nadv.serve_acp=true\nadv.serve_a2a=true\n",
                rows.join("\n")
            ),
        )
        .expect("enable all three local endpoints");
        let mut child = Command::new(binary())
            .args(["--serve", "0"])
            .current_dir(data)
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let mut server = Self {
            child,
            port: 0,
            key: String::new(),
        };
        for endpoint in ["mcp", "acp", "a2a"] {
            let mut address = String::new();
            output.read_line(&mut address).unwrap();
            let port: u16 = address
                .trim()
                .strip_prefix("http://127.0.0.1:")
                .and_then(|s| s.strip_suffix(&format!("/{endpoint}")))
                .unwrap_or_else(|| panic!("unexpected {endpoint} address {address:?}"))
                .parse()
                .unwrap();
            assert_ne!(port, 0);
            if server.port != 0 {
                assert_eq!(port, server.port);
            }
            server.port = port;
        }
        server.key = fs::read_to_string(data.join("server.key")).unwrap();
        server
    }

    fn request(&self, endpoint: &str, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /{endpoint} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply")
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let reply = self.request("mcp", method, params);
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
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

fn settings_of(result: &Value) -> Value {
    result["settings"].clone()
}

#[test]
fn inspect_reports_the_picture_framing_guides_and_live_settings() {
    let root = workspace("inspect");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let source = root.join("a.ppm");
    ppm(&source, 4, 4, [255, 0, 0]);

    // The single JSON-object spelling.
    let result = operation(&data, json!({"action": "inspect", "source": source}));
    assert_eq!(result["action"], "inspect");
    assert_eq!(result["picture"]["width"], 4);
    assert_eq!(result["picture"]["height"], 4);
    assert_eq!(result["viewport"]["width"], 4);
    assert_eq!(result["framing"]["fit"], "fit");
    assert_eq!(result["framing"]["zoom"], 100.0);
    // The five configurable settings are read from the registry at run time.
    let settings = settings_of(&result);
    assert_eq!(settings["default_fit_mode"], "fit");
    assert_eq!(settings["show_safe_guides"], true);
    assert_eq!(settings["split_compare_ratio"], 0.5);
    assert_eq!(settings["zoom_step_percent"], 25);
    assert_eq!(settings["checkerboard_alpha"], false);
    // Safe guides and the split point are present even without a render.
    assert!(result["safe_guides"]["title_safe"].is_object());
    assert!(result["safe_guides"]["action_safe"].is_object());
    assert!(result["split"]["x"].is_number());

    // An inspect without a source reports a null picture and the given viewport.
    let bare = operation(&data, json!({"action": "inspect", "width": 6, "height": 6}));
    assert_eq!(bare["action"], "inspect");
    assert_eq!(bare["viewport"]["width"], 6);
    assert!(bare["picture"].is_null());

    // The action-then-body spelling resolves through the same operation.
    let spelled = cli_json(
        &data,
        &[
            "--preview-viewport",
            "inspect",
            &json!({"source": source}).to_string(),
        ],
    );
    assert_eq!(spelled["picture"]["width"], 4);
}

#[test]
fn transform_writes_a_framed_ppm_and_compare_measures_two_pictures() {
    let root = workspace("transform");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let red = root.join("a.ppm");
    let blue = root.join("b.ppm");
    ppm(&red, 4, 4, [255, 0, 0]);
    ppm(&blue, 4, 4, [0, 0, 255]);

    let out = root.join("framed.ppm");
    let result = operation(
        &data,
        json!({
            "action": "transform",
            "source": red,
            "output": out,
            "width": 8,
            "height": 8,
            "fit": "fill"
        }),
    );
    assert_eq!(result["action"], "transform");
    assert_eq!(result["viewport"]["width"], 8);
    assert_eq!(result["framing"]["fit"], "fill");
    assert_eq!(result["format"], "ppm");
    assert_eq!(result["guides_drawn"], true);
    // A real picture lands on disk, at the requested viewport size.
    let written = fs::read(&out).expect("the framed picture is written");
    assert!(written.starts_with(b"P6\n8 8\n255\n"));
    assert_eq!(written.len(), 11 + 8 * 8 * 3);

    // Compare reports a metric pair and honours the split/wipe modes.
    let split = operation(
        &data,
        json!({
            "action": "compare",
            "source_a": red,
            "source_b": blue,
            "output": root.join("split.ppm"),
            "compare_mode": "split"
        }),
    );
    assert_eq!(split["action"], "compare");
    assert_eq!(split["compare_mode"], "split");
    assert!(split["metrics"]["mae"].as_f64().is_some());
    assert!(split["metrics"]["psnr_db"].as_f64().is_some());
    assert!(root.join("split.ppm").exists());

    let wipe = operation(
        &data,
        json!({
            "action": "compare",
            "source_a": red,
            "source_b": blue,
            "compare_mode": "wipe",
            "split_ratio": 0.25
        }),
    );
    assert_eq!(wipe["compare_mode"], "wipe");
    assert_eq!(wipe["split"]["ratio"], 0.25);
}

#[test]
fn guides_return_safe_rects_thirds_crosshair_and_mattes() {
    let root = workspace("guides");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let source = root.join("a.ppm");
    ppm(&source, 8, 8, [10, 20, 30]);

    let result = operation(
        &data,
        json!({"action": "guides", "source": source, "width": 8, "height": 8}),
    );
    assert_eq!(result["action"], "guides");
    let guides = &result["guides"];
    assert!(guides["title_safe"].is_object());
    assert!(guides["action_safe"].is_object());
    assert!(guides["thirds"]["horizontal"].as_array().is_some());
    assert!(guides["thirds"]["vertical"].as_array().is_some());
    assert!(guides["crosshair"].is_object());
    assert!(guides["mattes"]["sixteen_by_nine"].is_object());
    assert!(guides["mattes"]["four_by_three"].is_object());
    // Guides never write a file; they are a report.
    assert!(result.get("output").is_none());
}

#[test]
fn preview_viewport_refuses_bad_actions_sizes_and_mismatched_pairs() {
    let root = workspace("errors");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let red = root.join("a.ppm");
    let wide = root.join("wide.ppm");
    ppm(&red, 4, 4, [255, 0, 0]);
    ppm(&wide, 8, 4, [0, 255, 0]);

    let unknown = run_cli(&data, &["--preview-viewport", "frobnicate"]);
    assert!(!unknown.status.success());
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("frobnicate"));

    // inspect defaults the action and its source is optional; transform needs one.
    let missing = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "transform"}).to_string(),
        ],
    );
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("The source is required"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );

    let bad_fit = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "inspect", "source": red, "fit": "diagonal"}).to_string(),
        ],
    );
    assert!(!bad_fit.status.success());
    assert!(
        String::from_utf8_lossy(&bad_fit.stderr).contains("Unknown framing"),
        "{}",
        String::from_utf8_lossy(&bad_fit.stderr)
    );

    let mismatch = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "compare", "source_a": red, "source_b": wide}).to_string(),
        ],
    );
    assert!(!mismatch.status.success());
    assert!(
        String::from_utf8_lossy(&mismatch.stderr).contains("same dimensions"),
        "{}",
        String::from_utf8_lossy(&mismatch.stderr)
    );

    let bad_mode = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "compare", "source_a": red, "source_b": red, "compare_mode": "fold"})
                .to_string(),
        ],
    );
    assert!(!bad_mode.status.success());
    assert!(
        String::from_utf8_lossy(&bad_mode.stderr).contains("Unknown compare mode"),
        "{}",
        String::from_utf8_lossy(&bad_mode.stderr)
    );
}

#[test]
fn the_five_settings_are_registered_and_read_at_run_time() {
    let root = workspace("settings");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let source = root.join("a.ppm");
    ppm(&source, 4, 4, [255, 0, 0]);

    // Each setting is a live registry entry with a validation rule.
    for (key, kind) in [
        ("preview_viewport.default_fit_mode", "text"),
        ("preview_viewport.show_safe_guides", "switch"),
        ("preview_viewport.split_compare_ratio", "number"),
        ("preview_viewport.zoom_step_percent", "whole number"),
        ("preview_viewport.checkerboard_alpha", "switch"),
    ] {
        let described = cli_json(&data, &["--settings-get", key]);
        assert_eq!(described["key"], key);
        assert_eq!(described["type"], kind, "{key} has the wrong kind");
        assert!(
            described["readers"].as_u64().unwrap_or(0) >= 1,
            "{key} is a dead key"
        );
    }

    // An out-of-range value is refused by the registry rule.
    let bad = run_cli(
        &data,
        &["--settings-set", "preview_viewport.split_compare_ratio=1.5"],
    );
    assert!(!bad.status.success());

    // Turning the guides off and shrinking the zoom step changes the run.
    cli_json(
        &data,
        &["--settings-set", "preview_viewport.show_safe_guides=false"],
    );
    cli_json(
        &data,
        &["--settings-set", "preview_viewport.zoom_step_percent=10"],
    );
    let result = operation(
        &data,
        json!({
            "action": "transform",
            "source": source,
            "output": root.join("framed.ppm"),
            "width": 8,
            "height": 8,
            "zoom_steps": 3
        }),
    );
    let settings = settings_of(&result);
    assert_eq!(settings["show_safe_guides"], false);
    assert_eq!(settings["zoom_step_percent"], 10);
    assert_eq!(result["guides_drawn"], false);
    // 100 + 3 * 10 percent, the runtime setting driving the framing.
    assert_eq!(result["framing"]["zoom"], 130.0);
}

#[test]
fn preview_viewport_is_served_over_rpc_and_its_widget_entry_self_verifies() {
    let root = workspace("served");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let red = root.join("a.ppm");
    let blue = root.join("b.ppm");
    ppm(&red, 4, 4, [255, 0, 0]);
    ppm(&blue, 4, 4, [0, 0, 255]);

    // Check the actual operation inventory without freezing the size of the catalog.
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value =
        serde_json::from_str(&fs::read_to_string(&widget_path).expect("the widget reads")).unwrap();
    let control = widget["controls"]["preview_viewport"]
        .as_object()
        .expect("preview_viewport is a control");
    assert_eq!(control["label"], "Preview viewport");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("actions")
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(actions, ["inspect", "transform", "compare", "guides"]);
    assert!(control["fields"].as_array().unwrap().len() >= 4);
    for &(name, _, _) in disc_library::settings_registry::OPERATIONS {
        assert!(widget["controls"][name].is_object(), "missing {name}");
    }

    let declared = widget["content_digest"].as_str().expect("content_digest");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );

    let server = Serve::start(&data);

    // The operation is advertised as a tool with its action enum.
    let tools = server.rpc("tools/list", json!({}));
    let advertised = tools["tools"]
        .as_array()
        .expect("the tool list")
        .iter()
        .find(|tool| tool["name"] == "preview_viewport")
        .expect("served viewport");
    let schema = &advertised["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["action"]["enum"], control["actions"]);
    for spec in control["fields"].as_array().unwrap() {
        let key = spec.as_str().unwrap().split(':').next().unwrap();
        assert!(schema["properties"][key].is_object(), "{key}");
    }
    assert_eq!(schema["properties"]["split_ratio"]["maximum"], 1);
    assert_eq!(schema["properties"]["width"]["minimum"], 1);
    assert_eq!(schema["properties"]["zoom_step_percent"]["minimum"], 1);

    // inspect and compare run over RPC and answer with structured content.
    let inspected = server.structured(
        "preview_viewport",
        json!({"action": "inspect", "source": red}),
    );
    assert_eq!(inspected["action"], "inspect");
    assert_eq!(inspected["picture"]["width"], 4);

    let compared = server.structured(
        "preview_viewport",
        json!({"action": "compare", "source_a": red, "source_b": blue}),
    );
    assert_eq!(compared["action"], "compare");
    assert!(compared["metrics"]["mae"].as_f64().is_some());

    // A refused call sets isError and surfaces the fault in content.
    let refused = server.call("preview_viewport", json!({"action": "frobnicate"}));
    assert_eq!(refused["isError"], true, "{refused}");
    let message = refused["content"][0]["text"].as_str().unwrap_or("");
    assert!(message.contains("frobnicate"), "{message}");
}

#[test]
fn local_sessions_share_the_viewport_and_recover_from_scoped_failures() {
    let root = workspace("sessions");
    let data = root.join("data");
    let red = root.join("before.ppm");
    let blue = root.join("after.ppm");
    ppm(&red, 8, 2, [255, 0, 0]);
    ppm(&blue, 8, 2, [0, 0, 255]);
    let widgets = data.join("design/widgets");
    fs::create_dir_all(&widgets).unwrap();
    // A stale optional sidecar in the working directory must not affect the
    // local operation, any listener, or another command on the same listener.
    fs::write(
        widgets.join("widget.disc-library.capture-monitor-picker.dzv3"),
        br#"{"content_digest":"stale"}"#,
    )
    .unwrap();
    let server = Serve::start(&data);
    let peer = root.join("studio.peer");
    fs::write(
        &peer,
        format!("127.0.0.1:{}\n{}\n", server.port, server.key.trim()),
    )
    .unwrap();
    for (field, value) in [
        ("show_safe_guides", json!(false)),
        ("split_compare_ratio", json!(0.25)),
        ("default_fit_mode", json!("actual")),
        ("zoom_step_percent", json!(10)),
        ("checkerboard_alpha", json!(true)),
    ] {
        let key = format!("preview_viewport.{field}");
        server.structured("settings_set", json!({"key":key, "value":value}));
        let saved = server.structured("settings_get", json!({"key":key}));
        assert_eq!(saved["value"], value, "{saved}");
    }
    let inspect = json!({"source":red,"zoom_steps":2});
    let expected = operation(&data, inspect.clone());
    assert_eq!(expected["framing"]["zoom"], 120.0);
    assert_eq!(expected["framing"]["fit"], "actual");
    assert_eq!(expected["settings"]["checkerboard_alpha"], true);
    assert_eq!(server.rpc("preview_viewport", inspect.clone()), expected);
    assert_eq!(
        cli_json(
            &data,
            &[
                "--studio",
                peer.to_str().unwrap(),
                "preview_viewport",
                &inspect.to_string()
            ]
        ),
        expected
    );
    for input in [inspect.clone(), json!(inspect.to_string())] {
        assert_eq!(
            server.structured("preview_viewport", json!({"input":input})),
            expected
        );
    }
    for bad in [
        json!({"input":inspect, "width":8}),
        json!({"input":{"source":red, "bad_field":2}}),
        json!({"input":"{\"action\":\"guides\",\"width\":4,\"width\":8,\"height\":4}"}),
        json!({"action":"compare", "source_a":red}),
        json!({"action":"inspect", "width":1, "height":1, "split_compare_ratio":1.2}),
    ] {
        assert_eq!(server.call("preview_viewport", bad)["isError"], true);
    }
    assert_eq!(
        server.request("acp", "initialize", json!({"protocolVersion":"1"}))["result"]
            ["protocolVersion"],
        "1"
    );
    let session = server.request("acp", "session/new", json!({}))["result"]["sessionId"].clone();
    let acp = |args: Value| {
        let command = json!({"operation":"preview_viewport","arguments":args});
        server.request(
            "acp",
            "session/prompt",
            json!({"sessionId":session,
            "prompt":[{"type":"text","text":command.to_string()}]}),
        )
    };
    assert!(acp(json!({"action":"transform"}))["error"]["message"]
        .as_str()
        .unwrap()
        .contains("source"));
    let reply = acp(inspect);
    assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
    let answer: Value =
        serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(answer, expected);
    let a2a = |id: &str, args: Value| {
        let command = json!({"operation":"preview_viewport","arguments":args});
        server.request(
            "a2a",
            "message/send",
            json!({"message":{"kind":"message","role":"user",
            "messageId":id,"parts":[{"kind":"text","text":command.to_string()}]}}),
        )
    };
    assert!(a2a("missing", json!({"action":"compare","source_a":red}))["error"].is_object());
    let out = root.join("split.ppm");
    let task = a2a(
        "split",
        json!({"action":"compare","source_a":red,"source_b":blue,"output":out}),
    );
    assert_eq!(task["result"]["status"]["state"], "completed", "{task}");
    let fetched = server.request("a2a", "tasks/get", json!({"id":task["result"]["id"]}));
    let answer: Value = serde_json::from_str(
        fetched["result"]["artifacts"][0]["parts"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(answer["split"]["x"], 2);
    assert_eq!(answer["metrics"]["mae"], 170.0);
    let bytes = fs::read(out).unwrap();
    let row = [[255, 0, 0].repeat(2), [0, 0, 255].repeat(6)].concat();
    assert_eq!(&bytes[b"P6\n8 2\n255\n".len()..], &row.repeat(2));
    assert_eq!(
        server.structured("list_jobs", json!({})),
        json!({"total":0,"jobs":[]})
    );
    assert!(server.rpc("resources/list", json!({}))["resources"].is_array());
    assert_eq!(
        server.structured(
            "preview_viewport",
            json!({"action":"guides","width":1920,"height":1080})
        )["guides"]["mattes"]["four_by_three"],
        json!({"x":240,"y":0,"width":1440,"height":1080})
    );
}

#[test]
fn defaults_and_explicit_parameters_are_checked_before_publication() {
    let root = workspace("defaults");
    let data = root.join("data");
    fs::create_dir_all(&data).unwrap();
    let source = root.join("one.ppm");
    fs::write(&source, b"P6\r\n# one pixel\r\n1 1\r\n255\r\n\n #").unwrap();
    let out = root.join("image.ppm");
    for invalid in [
        json!({"source_a":source}),
        json!({"source_b":source}),
        json!({"wrong":1}),
        json!({"zoom_step_percent":0}),
        json!({"split_compare_ratio":-0.1}),
        json!({"default_fit_mode":"circle"}),
        json!({"width":1}),
        json!({"zoom":0}),
    ] {
        assert!(!run_cli(
            &data,
            &["--settings-set", &format!("preview_viewport={invalid}")]
        )
        .status
        .success());
    }
    cli_json(
        &data,
        &[
            "--settings-set",
            r#"preview_viewport={"zoom":120,"show_safe_guides":false,"compare_mode":"wipe"}"#,
        ],
    );
    for invalid in [
        json!({"width":4}),
        json!({"height":4}),
        json!({"width":0,"height":1}),
        json!({"width":4294967295u64,"height":2}),
        json!({"zoom":0}),
        json!({"zoom_steps":-8}),
        json!({"split_ratio":0.7}),
        json!({"pan_x":null}),
        json!({"bogus":false}),
    ] {
        let mut request = json!({"source":source,"output":out});
        request
            .as_object_mut()
            .unwrap()
            .extend(invalid.as_object().unwrap().clone());
        assert!(!run_cli(
            &data,
            &["--preview-viewport", "transform", &request.to_string()]
        )
        .status
        .success());
        assert!(!out.exists());
    }
    let request = json!({"action":"transform","source":source,"output":out,"width":3,"height":3,
        "fit":"actual","zoom":100,"checkerboard_alpha":true});
    let rendered = operation(&data, request.clone());
    assert_eq!(rendered["framing"]["zoom"], 100.0);
    let bytes = fs::read(&out).unwrap();
    let raster = &bytes[b"P6\n3 3\n255\n".len()..];
    assert_eq!(&raster[..3], &[64; 3]);
    assert_eq!(&raster[12..15], b"\n #");
    assert!(
        !run_cli(&data, &["--preview-viewport", &request.to_string()])
            .status
            .success()
    );
    assert_eq!(fs::read(&out).unwrap(), bytes);
    let result = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_PREVIEW_VIEWPORT_ZOOM_STEP_PERCENT", "5")
        .args([
            "--preview-viewport",
            "inspect",
            r#"{"width":8,"height":4,"zoom_steps":2}"#,
        ])
        .output()
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["framing"]["zoom"],
        130.0
    );
}

#[test]
fn large_rasters_keep_exact_rows_and_honor_the_current_memory_mode() {
    let root = workspace("bands");
    let source = root.join("green.ppm");
    let other = root.join("red.ppm");
    ppm(&source, 257, 259, [0, 255, 0]);
    ppm(&other, 257, 259, [255, 0, 0]);
    let output = root.join("transformed.ppm");
    let transform = json!({"action":"transform", "source":source, "output":output,
        "show_safe_guides":false})
    .to_string();
    let run = |mode: &str| {
        Command::new(binary())
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &root)
            .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "300000")
            .args([
                "--memory-budget-mode",
                mode,
                "--preview-viewport",
                &transform,
            ])
            .output()
            .unwrap()
    };
    let refused = run("standard");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("memory budget"));
    assert!(!output.exists());
    let rendered = run("yolo");
    assert!(
        rendered.status.success(),
        "{}",
        String::from_utf8_lossy(&rendered.stderr)
    );
    assert_eq!(fs::read(&output).unwrap(), fs::read(&source).unwrap());

    let split = root.join("compared.ppm");
    let report = operation(
        &root,
        json!({"action":"compare", "source_a":source,
        "source_b":other, "split_ratio":0.5, "output":split, "show_safe_guides":false}),
    );
    assert_eq!(report["metrics"]["mae"], 170.0);
    assert_eq!(report["split"]["x"], 129);
    let bytes = fs::read(split).unwrap();
    let row = [[0, 255, 0].repeat(129), [255, 0, 0].repeat(128)].concat();
    assert_eq!(&bytes[b"P6\n257 259\n255\n".len()..], &row.repeat(259));
    let report = operation(
        &root,
        json!({"action":"compare", "source_a":source, "source_b":source}),
    );
    assert_eq!(report["metrics"], json!({"mae":0.0,"psnr_db":null}));
}
