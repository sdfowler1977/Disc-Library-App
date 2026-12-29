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

struct TempWorkspace(PathBuf);

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("the clock is after the epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "preview-viewport-{name}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("the scratch directory is created");
        Self(path)
    }

    fn join<P: AsRef<Path>>(&self, path: P) -> PathBuf {
        self.0.join(path)
    }
}

impl std::ops::Deref for TempWorkspace {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<Path> for TempWorkspace {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<std::ffi::OsStr> for TempWorkspace {
    fn as_ref(&self) -> &std::ffi::OsStr {
        self.0.as_os_str()
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        for _ in 0..12 {
            match fs::remove_dir_all(&self.0) {
                Ok(()) => return,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
                Err(_) => std::thread::sleep(Duration::from_millis(25)),
            }
        }
    }
}

fn workspace(name: &str) -> TempWorkspace {
    TempWorkspace::new(name)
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
        ("preview_viewport.resampler", "text"),
        ("preview_viewport.tone_map", "text"),
        ("preview_viewport.accelerator", "text"),
        ("preview_viewport.cache_max_frames", "whole number"),
        ("preview_viewport.cache_max_bytes", "whole number"),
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
    assert_eq!(
        actions,
        ["inspect", "transform", "compare", "guides", "scopes"]
    );
    assert_eq!(widget["format"], "dazzle.source.v3");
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
    assert_eq!(report["metrics"]["mae"], 0.0);
    assert!(report["metrics"]["psnr_db"].is_null());
    assert_eq!(report["metrics"]["ssim"], 1.0);
}

fn write_solid_mp4(path: &Path, width: usize, height: usize, frames_yuv: &[(u8, u8, u8)]) {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::RealH264Encoder,
        mp4::Mp4Writer,
        types::{MediaTags, MemoryPolicy},
    };
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(width, height, 24, 1000);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        24,
        &MediaTags::default(),
        &[],
    )
    .expect("create MP4 writer");
    writer.set_picture_rate(24, 1).expect("set picture rate");
    writer.set_video_config(enc.avcc_record());
    for (i, &(y_val, u_val, v_val)) in frames_yuv.iter().enumerate() {
        let y = vec![y_val; width * height];
        let u = vec![u_val; (width / 2) * (height / 2)];
        let v = vec![v_val; (width / 2) * (height / 2)];
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, i as u64, i == 0);
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .expect("write video sample");
    }
    writer.finish().expect("finish MP4");
}

#[test]
fn media_pipeline_mp4_and_mpeg2_frames_carry_timing_color_and_scopes() {
    let root = workspace("media-pipeline");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    let mp4_path = root.join("clip.mp4");
    write_solid_mp4(
        &mp4_path,
        32,
        16,
        &[(60, 128, 128), (150, 128, 128), (220, 128, 128)],
    );

    // Inspect frame 2 via explicit index and frame 1 via SMPTE timecode.
    let inspected = operation(
        &data,
        json!({"action": "inspect", "source": mp4_path, "frame": 2, "include_scopes": true}),
    );
    assert_eq!(inspected["media"]["kind"], "video");
    assert_eq!(inspected["media"]["container"], "mp4");
    assert_eq!(inspected["media"]["codec"], "h264");
    assert_eq!(inspected["media"]["frame_count"], 3);
    assert_eq!(inspected["media"]["frame_index"], 2);
    assert_eq!(inspected["media"]["timecode"], "00:00:00:02");
    assert_eq!(inspected["media"]["fps"], json!([24, 1]));
    assert!(inspected["color"]["space"].is_string());
    assert!(inspected["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .is_some());
    assert!(inspected["execution"]["selected"].is_string());

    let by_tc = operation(
        &data,
        json!({"action": "inspect", "source": mp4_path, "timecode": "00:00:00:01"}),
    );
    assert_eq!(by_tc["media"]["frame_index"], 1);
    assert_eq!(by_tc["media"]["timecode"], "00:00:00:01");

    // Transform an MP4 frame into a real PNG output with Lanczos scaling.
    let png_out = root.join("mp4_frame.png");
    let transformed = operation(
        &data,
        json!({
            "action": "transform",
            "source": mp4_path,
            "frame": 2,
            "output": png_out,
            "width": 64,
            "height": 32,
            "resampler": "lanczos",
            "show_safe_guides": false
        }),
    );
    assert_eq!(transformed["format"], "png");
    assert_eq!(transformed["media"]["container"], "mp4");
    let png_bytes = fs::read(&png_out).expect("PNG output written");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    // Compare frame 0 vs frame 2 of the same MP4 video in difference mode.
    let diff_out = root.join("mp4_diff.png");
    let compared = operation(
        &data,
        json!({
            "action": "compare",
            "source_a": mp4_path,
            "source_b": mp4_path,
            "frame_a": 0,
            "frame_b": 2,
            "compare_mode": "difference",
            "output": diff_out,
            "show_safe_guides": false
        }),
    );
    assert_eq!(compared["compare_mode"], "difference");
    assert!(compared["metrics"]["mae"].as_f64().unwrap() > 10.0);
    assert!(compared["metrics"]["ssim"].as_f64().unwrap() < 0.99);
    assert!(diff_out.is_file());

    // Scopes action on a real MPEG-2 elementary stream decoded through media_pipeline.
    let mpeg2_path = root.join("clip.m2v");
    let mpeg2_bytes = disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
        &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
            width: 32,
            height: 16,
            aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio16x9,
            frame_count: 2,
            telecined: false,
            letterboxed: false,
            luma_level: 160,
        },
    );
    fs::write(&mpeg2_path, mpeg2_bytes).expect("write MPEG-2 clip");
    let scopes = operation(
        &data,
        json!({"action": "scopes", "source": mpeg2_path, "frame": 1}),
    );
    assert_eq!(scopes["action"], "scopes");
    assert_eq!(scopes["media"]["container"], "mpeg2_es");
    assert_eq!(scopes["media"]["codec"], "mpeg2video");
    assert_eq!(scopes["media"]["frame_index"], 1);
    assert_eq!(scopes["scopes"]["precision_bits"], 16);
    assert_eq!(scopes["scopes"]["histogram"]["bins"], 256);
    assert!(scopes["scopes"]["parade"]["red"]["mean_16"]
        .as_f64()
        .is_some());
}

#[test]
fn alpha_checkerboard_composites_real_transparency_and_preserves_16bit_hdr() {
    use disc_library::preview_media_io::{
        encode_png_rgba, ColorMetadata, FrameData, MediaMetadata,
    };
    let root = workspace("alpha-hdr");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 16x8 RGBA16 PNG:
    // - (0, 0) fully transparent (alpha = 0) -> dark checkerboard cell [64,64,64]
    // - (8, 0) fully transparent (alpha = 0) -> light checkerboard cell [128,128,128]
    // - (1, 0) 50% semi-transparent red (r=65535, g=0, b=0, a=32768) over dark cell [64,64,64] -> [160,32,32]
    // - (2, 0) 100% opaque blue (r=0, g=0, b=65535, a=65535) -> [0,0,255]
    let w = 16u32;
    let h = 8u32;
    let mut rgba16 = vec![0u16; (w * h * 4) as usize];
    // (1, 0) semi-transparent red
    rgba16[4] = 65_535;
    rgba16[7] = 32_768;
    // (2, 0) opaque blue with non-8-bit 16-bit green nuance (12345)
    rgba16[9] = 12_345;
    rgba16[10] = 65_535;
    rgba16[11] = 65_535;
    let src_frame = FrameData::from_rgba16(
        w,
        h,
        rgba16,
        16,
        true,
        ColorMetadata::default(),
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: true,
            ..Default::default()
        },
    )
    .unwrap();
    let alpha_png = root.join("alpha16.png");
    fs::write(&alpha_png, encode_png_rgba(&src_frame, 16)).unwrap();

    // Checkerboard ON composites alpha over the 8x8 checkerboard inside the image!
    let comp_ppm = root.join("alpha_checked.ppm");
    let res = operation(
        &data,
        json!({
            "action": "transform",
            "source": alpha_png,
            "output": comp_ppm,
            "checkerboard_alpha": true,
            "show_safe_guides": false,
            "output_bit_depth": "8"
        }),
    );
    assert_eq!(res["picture"]["has_alpha"], true);
    assert_eq!(res["picture"]["bit_depth"], 16);
    let raw = fs::read(&comp_ppm).unwrap();
    let hdr = b"P6\n16 8\n255\n";
    let raster = &raw[hdr.len()..];
    assert_eq!(
        &raster[0..3],
        &[64, 64, 64],
        "alpha=0 in cell (0,0) shows dark checkerboard"
    );
    assert_eq!(
        &raster[8 * 3..8 * 3 + 3],
        &[128, 128, 128],
        "alpha=0 in cell (1,0) shows light checkerboard"
    );
    let semi = &raster[3..6];
    assert!(
        (semi[0] as i32 - 160).abs() <= 1
            && (semi[1] as i32 - 32).abs() <= 1
            && (semi[2] as i32 - 32).abs() <= 1,
        "50% red over dark checkerboard expected ~[160,32,32], got {semi:?}"
    );
    assert_eq!(raster[2 * 3 + 2], 255, "opaque blue channel preserved");

    // Checkerboard OFF + 16-bit PAM output preserves full 16-bit precision & alpha!
    let pam_out = root.join("preserved16.pam");
    let res16 = operation(
        &data,
        json!({
            "action": "transform",
            "source": alpha_png,
            "output": pam_out,
            "checkerboard_alpha": false,
            "show_safe_guides": false,
            "output_bit_depth": "16"
        }),
    );
    assert_eq!(res16["format"], "pam");
    assert_eq!(res16["output_bit_depth"], 16);
    let reread = disc_library::preview_viewport::read_source_frame(
        &pam_out,
        &disc_library::preview_viewport::FrameSelector::default(),
        0,
    )
    .unwrap();
    assert_eq!(reread.bit_depth, 16);
    assert!(reread.has_alpha);
    assert_eq!(reread.rgba16[3], 0, "pixel (0,0) kept alpha=0");
    assert_eq!(
        reread.rgba16[7], 32_768,
        "pixel (1,0) kept 16-bit alpha=32768"
    );
    assert_eq!(
        reread.rgba16[9], 12_345,
        "pixel (2,0) kept exact 16-bit sample 12345"
    );

    // HDR PQ BT.2020 16-bit PNG -> BT.709 SDR tone mapping via hdr_color::ToneMapper::Bt2390.
    let mut hdr_color = ColorMetadata {
        space: "bt2020".into(),
        transfer: "pq".into(),
        primaries: "bt2020".into(),
        matrix: "rgb".into(),
        range: "full".into(),
        hdr: true,
        content_peak_nits: 1000.0,
        display_peak_nits: 1000.0,
        target_space: "bt2020".into(),
        target_transfer: "pq".into(),
        ..Default::default()
    };
    hdr_color.max_cll = Some(1000);
    let hdr_frame = FrameData::from_rgba16(
        4,
        4,
        vec![49_151, 32_768, 16_384, 65_535].repeat(16),
        16,
        false,
        hdr_color,
        MediaMetadata {
            container: "png".into(),
            bit_depth: 16,
            channels: 4,
            has_alpha: false,
            ..Default::default()
        },
    )
    .unwrap();
    let hdr_png = root.join("hdr_pq.png");
    fs::write(&hdr_png, encode_png_rgba(&hdr_frame, 16)).unwrap();
    let hdr_mapped = operation(
        &data,
        json!({
            "action": "transform",
            "source": hdr_png,
            "tone_map": "bt2390",
            "target_color_space": "bt709",
            "display_peak_nits": 100.0,
            "show_safe_guides": false
        }),
    );
    assert_eq!(hdr_mapped["color"]["hdr"], true);
    assert_eq!(hdr_mapped["color"]["tone_mapped"], true);
    assert_eq!(hdr_mapped["color"]["tone_map"], "bt2390");
    assert_eq!(hdr_mapped["color"]["target_space"], "bt709");
}

#[test]
fn mismatched_dimensions_align_and_accelerators_report_measured_execution() {
    let root = workspace("align-accel");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let small = root.join("small.ppm");
    let large = root.join("large.ppm");
    ppm(&small, 16, 8, [200, 40, 20]);
    ppm(&large, 32, 16, [20, 40, 200]);

    // Compare mismatched inputs cleanly using compare_align + side_by_side PNG output.
    let sbs_out = root.join("sbs.png");
    let cmp = operation(
        &data,
        json!({
            "action": "compare",
            "source_a": small,
            "source_b": large,
            "compare_align": "match_a",
            "compare_mode": "side_by_side",
            "output": sbs_out,
            "show_safe_guides": false
        }),
    );
    assert_eq!(cmp["compare_align"], "match_a");
    assert_eq!(cmp["compare_mode"], "side_by_side");
    assert_eq!(cmp["picture"]["width"], 32);
    assert_eq!(cmp["picture"]["height"], 8);
    assert!(cmp["metrics"]["ssim"].as_f64().is_some());
    assert!(sbs_out.is_file());

    // Verify measured execution receipt across auto, simd, and deterministic cpu scalar paths.
    let simd_out = root.join("scaled_simd.ppm");
    let cpu_out = root.join("scaled_cpu.ppm");
    let auto_res = operation(
        &data,
        json!({
            "action": "transform",
            "source": small,
            "width": 32,
            "height": 16,
            "resampler": "lanczos",
            "accelerator": "auto",
            "show_safe_guides": false
        }),
    );
    let simd_res = operation(
        &data,
        json!({
            "action": "transform",
            "source": small,
            "output": simd_out,
            "width": 24,
            "height": 12,
            "resampler": "bicubic",
            "accelerator": "simd",
            "show_safe_guides": false
        }),
    );
    let cpu_res = operation(
        &data,
        json!({
            "action": "transform",
            "source": small,
            "output": cpu_out,
            "width": 24,
            "height": 12,
            "resampler": "bicubic",
            "accelerator": "cpu",
            "show_safe_guides": false
        }),
    );
    assert!(auto_res["execution"]["selected"].is_string());
    assert!(auto_res["execution"]["cpu_isa"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));
    assert!(
        auto_res["execution"]["resident_bytes"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert_eq!(cpu_res["execution"]["selected"], "cpu_scalar");
    assert_eq!(
        fs::read(&simd_out).unwrap(),
        fs::read(&cpu_out).unwrap(),
        "SIMD and scalar resamplers must produce bit-identical output"
    );
    assert!(simd_res["execution"]["workers"].as_u64().unwrap_or(0) >= 1);
}

#[test]
fn pure_rust_vp9_and_av1_keyframes_and_inter_frames_preview_without_private_markers() {
    use disc_library::media_pipeline::{av1, vp9};

    let root = workspace("vp9-av1-inter");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    let (w, h) = (32usize, 16usize);
    let cw = w / 2;
    let ch = h / 2;
    let y0 = vec![70u8; w * h];
    let u0 = vec![128u8; cw * ch];
    let v0 = vec![128u8; cw * ch];
    let y1 = vec![200u8; w * h];
    let u1 = vec![128u8; cw * ch];
    let v1 = vec![128u8; cw * ch];

    let write_ivf = |path: &Path, fourcc: &[u8; 4], packets: &[Vec<u8>]| {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.extend_from_slice(&24u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(packets.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for (pts, pkt) in packets.iter().enumerate() {
            out.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
            out.extend_from_slice(&(pts as u64).to_le_bytes());
            out.extend_from_slice(pkt);
        }
        fs::write(path, out).expect("write IVF");
    };

    // 1. Real VP9 keyframe + inter-coded P-frame (no VP9R marker anywhere)
    let vp9_kf = vp9::encode_vp9_frame(w, h, &y0, &u0, &v0, 20, None).unwrap();
    let mut vp9_dec = vp9::Vp9Decoder::new();
    let vp9_ref0 = vp9_dec.decode_packet(&vp9_kf).unwrap();
    let vp9_pf = vp9::encode_vp9_frame(w, h, &y1, &u1, &v1, 20, Some(&vp9_ref0)).unwrap();
    assert!(!vp9_kf.windows(4).any(|s| s == b"VP9R"));
    assert!(!vp9_pf.windows(4).any(|s| s == b"VP9R"));

    let vp9_ivf = root.join("real_vp9.ivf");
    write_ivf(&vp9_ivf, b"VP90", &[vp9_kf, vp9_pf]);

    let vp9_f0 = operation(
        &data,
        json!({"action": "inspect", "source": vp9_ivf, "frame": 0, "include_scopes": true}),
    );
    let vp9_f1 = operation(
        &data,
        json!({"action": "inspect", "source": vp9_ivf, "frame": 1, "include_scopes": true}),
    );
    assert_eq!(vp9_f0["media"]["codec"], "vp9");
    assert_eq!(vp9_f1["media"]["codec"], "vp9");
    assert_eq!(vp9_f1["media"]["frame_count"], 2);
    let ire_vp9_0 = vp9_f0["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    let ire_vp9_1 = vp9_f1["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    assert!(
        ire_vp9_1 > ire_vp9_0 + 40.0,
        "VP9 inter P-frame luma must brighten vs keyframe (f0={ire_vp9_0:.1}, f1={ire_vp9_1:.1})"
    );

    // 2. Real AV1 keyframe + inter-coded P-frame (no AV1R marker anywhere)
    let av1_kf = av1::encode_av1_frame_packet(w, h, &y0, &u0, &v0, 20, None, true).unwrap();
    let mut av1_dec = av1::Av1Decoder::new();
    let av1_ref0 = av1_dec.decode_packet(&av1_kf).unwrap();
    let av1_pf =
        av1::encode_av1_frame_packet(w, h, &y1, &u1, &v1, 20, Some(&av1_ref0), false).unwrap();
    assert!(!av1_kf.windows(4).any(|s| s == b"AV1R"));
    assert!(!av1_pf.windows(4).any(|s| s == b"AV1R"));

    let av1_ivf = root.join("real_av1.ivf");
    write_ivf(&av1_ivf, b"AV01", &[av1_kf, av1_pf]);

    let av1_f0 = operation(
        &data,
        json!({"action": "inspect", "source": av1_ivf, "frame": 0, "include_scopes": true}),
    );
    let av1_f1 = operation(
        &data,
        json!({"action": "inspect", "source": av1_ivf, "frame": 1, "include_scopes": true}),
    );
    assert_eq!(av1_f0["media"]["codec"], "av1");
    assert_eq!(av1_f1["media"]["codec"], "av1");
    assert_eq!(av1_f1["media"]["frame_count"], 2);
    let ire_av1_0 = av1_f0["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    let ire_av1_1 = av1_f1["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    assert!(
        ire_av1_1 > ire_av1_0 + 40.0,
        "AV1 inter P-frame luma must brighten vs keyframe (f0={ire_av1_0:.1}, f1={ire_av1_1:.1})"
    );
}

#[test]
fn preview_readers_enforce_standard_memory_ceiling_and_stream_large_y4m_within_budget() {
    let root = workspace("r16-preview-budget");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // Configure a tight Standard mode ceiling (128 KiB) via CLI settings.
    let _ = run_cli(&data, &["--settings-set", "memory_budget.mode=standard"]);
    let _ = run_cli(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=131072"],
    );

    // 1. A 256 KiB P5 PGM still image exceeds the 128 KiB Standard ceiling and MUST
    //    fail cleanly BEFORE loading the entire file into RAM.
    let big_pgm = root.join("oversized.pgm");
    let mut pgm = b"P5\n512 512\n255\n".to_vec();
    pgm.resize(pgm.len() + 512 * 512, 128);
    fs::write(&big_pgm, &pgm).unwrap();
    let out = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "inspect", "source": big_pgm}).to_string(),
        ],
    );
    assert!(
        !out.status.success(),
        "oversized still image must be refused under 128 KiB Standard ceiling"
    );
    let err_text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        err_text.contains("memory budget"),
        "refusal must cite R16 memory budget, got: {err_text}"
    );

    // 2. A 240 KiB multi-frame Y4M video (80 frames of 64x32 = 3072 B/frame) exceeds the
    //    128 KiB ceiling as a whole file, yet MUST stream and preview frame 60 cleanly
    //    because read_y4m_frame seeks instead of reading the entire file!
    let big_y4m = root.join("streamed_80f.y4m");
    let mut y4m = b"YUV4MPEG2 W64 H32 F24:1 Ip A1:1 C420\n".to_vec();
    for f in 0..80u8 {
        y4m.extend_from_slice(b"FRAME\n");
        y4m.extend(std::iter::repeat_n(40u8.saturating_add(f * 2), 64 * 32));
        y4m.extend(std::iter::repeat_n(128u8, 32 * 16 * 2));
    }
    assert!(
        y4m.len() > 240_000,
        "Y4M fixture must exceed 128 KiB ceiling"
    );
    fs::write(&big_y4m, &y4m).unwrap();
    let streamed = operation(
        &data,
        json!({"action": "inspect", "source": big_y4m, "frame": 60}),
    );
    assert_eq!(streamed["media"]["container"], "y4m");
    assert_eq!(streamed["media"]["frame_count"], 80);
    assert_eq!(streamed["media"]["frame_index"], 60);
    assert_eq!(streamed["picture"]["width"], 64);
    assert_eq!(streamed["picture"]["height"], 32);
}

#[test]
fn preview_mkv_streams_within_standard_ceiling_and_mezzanine_enforces_standard_vs_yolo_budget() {
    use disc_library::media_pipeline::{
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        profile::Colour,
    };
    use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};

    let root = workspace("r16-mkv-mezzanine-budget");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // Configure a tight 128 KiB Standard mode ceiling via CLI settings.
    let _ = run_cli(&data, &["--settings-set", "memory_budget.mode=standard"]);
    let _ = run_cli(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=131072"],
    );

    // 1. Multi-frame MKV container carrying 32 valid 64x32 ProRes frames padded to >180 KiB
    //    total file size (> 128 KiB Standard ceiling), where each individual frame decodes
    //    well inside 128 KiB (~50 KiB working+output planes).
    let (sw, sh) = (64usize, 32usize);
    let mut small_rgba = vec![0u16; sw * sh * 4];
    for y in 0..sh {
        for x in 0..sw {
            let i = (y * sw + x) * 4;
            small_rgba[i] = ((x * 900) as u16).min(65_535);
            small_rgba[i + 1] = ((y * 1800) as u16).min(65_535);
            small_rgba[i + 2] = 32_768;
            small_rgba[i + 3] = 65_535;
        }
    }
    let small_prores =
        encode_prores_rgba16(&small_rgba, sw, sh, false, ProResProfile::Standard, 1, 1, 1)
            .expect("encode 64x32 ProRes");
    let big_mkv = root.join("streamed_prores.mkv");
    {
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_PRORES".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "ProRes".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: sw as u32,
                height: sh as u32,
                default_duration_ns: 41_666_667,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        };
        let mut w =
            MkvWriter::create(&big_mkv, "Streamed ProRes MKV", &[track]).expect("create MKV");
        // Write enough frames so container size exceeds 160 KiB (> 128 KiB Standard ceiling).
        let needed_frames = (165 * 1024 / small_prores.len().max(1)).max(24);
        for idx in 0..needed_frames {
            w.write_block(1, (idx as u64) * 42, true, &small_prores)
                .expect("write ProRes frame");
        }
        w.finish(Some((needed_frames as u64) * 42))
            .expect("finish MKV");
    }
    let mkv_len = fs::metadata(&big_mkv).unwrap().len();
    assert!(
        mkv_len > 150 * 1024,
        "MKV fixture must exceed 128 KiB ceiling (got {mkv_len} bytes)"
    );
    let inspected = operation(
        &data,
        json!({"action": "inspect", "source": big_mkv, "frame": 12}),
    );
    assert_eq!(inspected["media"]["container"], "mkv");
    assert_eq!(inspected["media"]["frame_index"], 12);
    assert_eq!(inspected["picture"]["width"], sw);
    assert_eq!(inspected["picture"]["height"], sh);

    // 2. Compact MKV carrying a single 128x96 ProRes 4444 + alpha frame: compressed file is
    //    tiny (well under 128 KiB), but decoded float Y/U/V + alpha + RGBA16 planes require
    //    ~417 KiB (> 128 KiB Standard ceiling). Must be refused in Standard mode BEFORE
    //    allocating decoded planes, and MUST succeed when YOLO mode lifts software caps!
    let (mw, mh) = (128usize, 96usize);
    let mut med_rgba = vec![0u16; mw * mh * 4];
    for y in 0..mh {
        for x in 0..mw {
            let i = (y * mw + x) * 4;
            med_rgba[i] = 48_000;
            med_rgba[i + 1] = 24_000;
            med_rgba[i + 2] = 52_000;
            med_rgba[i + 3] = if x < mw / 2 { 32_768 } else { 65_535 };
        }
    }
    let prores_4444 =
        encode_prores_rgba16(&med_rgba, mw, mh, true, ProResProfile::Yuv4444, 1, 1, 1)
            .expect("encode 128x96 ProRes 4444");
    let mezz_mkv = root.join("prores_4444_decoded_over_budget.mkv");
    {
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_PRORES".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "ProRes 4444".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: mw as u32,
                height: mh as u32,
                default_duration_ns: 41_666_667,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        };
        let mut w = MkvWriter::create(&mezz_mkv, "ProRes 4444 Decoded Budget Check", &[track])
            .expect("create mezzanine MKV");
        w.write_block(1, 0, true, &prores_4444)
            .expect("write 4444 frame");
        w.finish(Some(42)).expect("finish mezzanine MKV");
    }
    assert!(
        fs::metadata(&mezz_mkv).unwrap().len() < 128 * 1024,
        "compressed MKV must be smaller than 128 KiB so refusal proves decoded-plane budgeting"
    );

    let refused = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "inspect", "source": mezz_mkv}).to_string(),
        ],
    );
    assert!(
        !refused.status.success(),
        "decoded 128x96 ProRes 4444 footprint must be refused under 128 KiB Standard ceiling"
    );
    let refused_text = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(
        refused_text.contains("memory budget"),
        "ProRes 4444 refusal must report R16 memory budget, got: {refused_text}"
    );

    // Performance mode must also enforce the configured 128 KiB ceiling.
    let _ = run_cli(&data, &["--settings-set", "memory_budget.mode=performance"]);
    let perf_refused = run_cli(
        &data,
        &[
            "--preview-viewport",
            &json!({"action": "inspect", "source": mezz_mkv}).to_string(),
        ],
    );
    assert!(
        !perf_refused.status.success(),
        "decoded 128x96 ProRes 4444 footprint must be refused under 128 KiB Performance ceiling"
    );
    let perf_text = format!(
        "{}{}",
        String::from_utf8_lossy(&perf_refused.stdout),
        String::from_utf8_lossy(&perf_refused.stderr)
    );
    assert!(
        perf_text.contains("memory budget"),
        "Performance ProRes 4444 refusal must report R16 memory budget, got: {perf_text}"
    );

    // Switch to YOLO mode: the exact same file must decode cleanly without software cap refusal.
    let _ = run_cli(&data, &["--settings-set", "memory_budget.mode=yolo"]);
    let yolo_ok = operation(&data, json!({"action": "inspect", "source": mezz_mkv}));
    assert_eq!(yolo_ok["media"]["container"], "mkv");
    assert_eq!(yolo_ok["picture"]["width"], mw);
    assert_eq!(yolo_ok["picture"]["height"], mh);
    assert_eq!(yolo_ok["media"]["has_alpha"], true);
}

#[test]
fn preview_av1_decodes_segmented_and_film_grain_streams_end_to_end() {
    use disc_library::media_pipeline::av1::{
        self, Av1EncodeTools, Av1FilmGrainParams, Av1SegmentationParams, SEG_LVL_ALT_Q,
        SEG_LVL_SKIP,
    };

    let root = workspace("av1-seg-grain-e2e");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    let write_ivf = |path: &Path, w: usize, h: usize, packets: &[Vec<u8>]| {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"AV01");
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.extend_from_slice(&24u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(packets.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for (pts, pkt) in packets.iter().enumerate() {
            out.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
            out.extend_from_slice(&(pts as u64).to_le_bytes());
            out.extend_from_slice(pkt);
        }
        fs::write(path, out).expect("write AV1 IVF");
    };

    // 1. Segmented AV1 keyframe (ALT_Q) + inter P-frame (SEG_LVL_SKIP)
    let (w, h) = (32usize, 16usize);
    let (cw, ch) = (w / 2, h / 2);
    let y0 = vec![64u8; w * h];
    let mut y1 = y0.clone();
    for r in 0..h {
        for c in (w / 2)..w {
            y1[r * w + c] = 204;
        }
    }
    let u = vec![128u8; cw * ch];
    let v = vec![128u8; cw * ch];

    let mut seg0 = Av1SegmentationParams {
        enabled: true,
        update_map: true,
        update_data: true,
        ..Default::default()
    };
    seg0.feature_enabled[0][SEG_LVL_ALT_Q] = true;
    seg0.feature_data[0][SEG_LVL_ALT_Q] = -24; // lossless left
    seg0.feature_enabled[1][SEG_LVL_ALT_Q] = true;
    seg0.feature_data[1][SEG_LVL_ALT_Q] = 12;
    seg0.recompute_derived();
    let mi_cols = w / 4;
    let mi_rows = h / 4;
    let mut seg_map0 = vec![0u8; mi_cols * mi_rows];
    for r in 0..mi_rows {
        for c in (mi_cols / 2)..mi_cols {
            seg_map0[r * mi_cols + c] = 1;
        }
    }
    let pkt_seg_0 = av1::encode_av1_frame_packet_with_tools(
        w,
        h,
        &y0,
        &u,
        &v,
        24,
        None,
        true,
        &Av1EncodeTools {
            segmentation: Some((seg0, seg_map0)),
            film_grain: None,
        },
    )
    .expect("encode segmented AV1 keyframe");

    let mut dec = av1::Av1Decoder::new();
    let ref0 = dec.decode_packet(&pkt_seg_0).expect("decode ref0");

    let mut seg1 = Av1SegmentationParams {
        enabled: true,
        update_map: true,
        update_data: true,
        ..Default::default()
    };
    seg1.feature_enabled[1][SEG_LVL_SKIP] = true;
    seg1.recompute_derived();
    let mut seg_map1 = vec![0u8; mi_cols * mi_rows];
    for r in 0..mi_rows {
        for c in 0..(mi_cols / 2) {
            seg_map1[r * mi_cols + c] = 1; // SKIP left half
        }
    }
    let pkt_seg_1 = av1::encode_av1_frame_packet_with_tools(
        w,
        h,
        &y1,
        &u,
        &v,
        16,
        Some(&ref0),
        false,
        &Av1EncodeTools {
            segmentation: Some((seg1, seg_map1)),
            film_grain: None,
        },
    )
    .expect("encode segmented AV1 inter frame");

    let seg_ivf = root.join("segmented_av1.ivf");
    write_ivf(&seg_ivf, w, h, &[pkt_seg_0, pkt_seg_1]);

    let seg_f0 = operation(
        &data,
        json!({"action": "inspect", "source": seg_ivf, "frame": 0, "include_scopes": true}),
    );
    let seg_f1 = operation(
        &data,
        json!({"action": "inspect", "source": seg_ivf, "frame": 1, "include_scopes": true}),
    );
    assert_eq!(seg_f0["media"]["codec"], "av1");
    assert_eq!(seg_f1["media"]["codec"], "av1");
    assert_eq!(seg_f1["media"]["frame_count"], 2);
    let ire0 = seg_f0["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    let ire1 = seg_f1["scopes"]["waveform"]["statistics"]["mean_ire"]
        .as_f64()
        .unwrap();
    assert!(
        ire1 > ire0 + 20.0,
        "segmented AV1 inter frame must brighten right half (f0={ire0:.1}, f1={ire1:.1})"
    );

    // 2. AV1 Film Grain stream (keyframe + inherited-grain inter P-frame)
    let (gw, gh) = (64usize, 32usize);
    let gy = vec![128u8; gw * gh];
    let gu = vec![128u8; (gw / 2) * (gh / 2)];
    let gv = vec![128u8; (gw / 2) * (gh / 2)];
    let mut fg = Av1FilmGrainParams {
        apply_grain: true,
        grain_seed: 0x3377,
        update_grain: true,
        num_y_points: 2,
        chroma_scaling_from_luma: true,
        grain_scaling_minus_8: 1,
        ar_coeff_lag: 1,
        ar_coeff_shift_minus_6: 1,
        grain_scale_shift: 1,
        overlap_flag: true,
        clip_to_restricted_range: true,
        ..Default::default()
    };
    fg.point_y_value[0] = 16;
    fg.point_y_scaling[0] = 88;
    fg.point_y_value[1] = 235;
    fg.point_y_scaling[1] = 88;
    fg.ar_coeffs_y[0] = 12;
    fg.ar_coeffs_y[3] = 20;

    let pkt_fg_0 = av1::encode_av1_frame_packet_with_tools(
        gw,
        gh,
        &gy,
        &gu,
        &gv,
        0,
        None,
        true,
        &Av1EncodeTools {
            segmentation: None,
            film_grain: Some(fg),
        },
    )
    .expect("encode AV1 film grain keyframe");
    let fg_ivf = root.join("film_grain_av1.ivf");
    write_ivf(&fg_ivf, gw, gh, &[pkt_fg_0]);

    let fg_out = operation(
        &data,
        json!({"action": "inspect", "source": fg_ivf, "frame": 0, "include_scopes": true}),
    );
    assert_eq!(fg_out["media"]["codec"], "av1");
    assert_eq!(fg_out["picture"]["width"], gw);
    assert_eq!(fg_out["picture"]["height"], gh);
    let high_ire = fg_out["scopes"]["waveform"]["statistics"]["high_ire"]
        .as_f64()
        .unwrap();
    let low_ire = fg_out["scopes"]["waveform"]["statistics"]["low_ire"]
        .as_f64()
        .unwrap();
    assert!(
        high_ire > low_ire + 1.0,
        "AV1 film grain preview must synthesize visible luminance texture (low={low_ire:.2}, high={high_ire:.2})"
    );
}

#[test]
fn mezzanine_preview_enforces_r16_decoded_working_memory_and_isolates_malformed_headers() {
    use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};

    let root = workspace("r16-mezzanine-budget");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 1. Valid 256x128 ProRes 422 HQ frame: tiny compressed size (< 64 KiB),
    //    but decoded working planes + RGBA16 require ~786 KiB (> 128 KiB ceiling).
    let w = 256usize;
    let h = 128usize;
    let rgba16 = vec![32_768u16; w * h * 4];
    let prores_bytes = encode_prores_rgba16(&rgba16, w, h, false, ProResProfile::Hq, 1, 1, 1)
        .expect("encode 256x128 ProRes");
    assert!(
        prores_bytes.len() < 65_536,
        "compressed ProRes must stay well under 128 KiB so decoded budget is what triggers (got {})",
        prores_bytes.len()
    );
    let valid_path = root.join("valid_256x128.prores");
    fs::write(&valid_path, &prores_bytes).unwrap();

    let valid_payload = json!({"action": "inspect", "source": valid_path}).to_string();
    let run_budgeted = |mode: &str, ceiling: Option<&str>, payload: &str| {
        let mut cmd = Command::new(binary());
        cmd.current_dir(&data)
            .env("DISC_LIBRARY_DATA", &data)
            .args(["--memory-budget-mode", mode, "--preview-viewport", payload]);
        if let Some(c) = ceiling {
            cmd.env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", c);
        }
        cmd.output().expect("run preview CLI")
    };

    // Standard and Performance modes must refuse the ~786 KiB decoded allocation under 128 KiB ceiling.
    for mode in ["standard", "performance"] {
        let out = run_budgeted(mode, Some("131072"), &valid_payload);
        assert!(
            !out.status.success(),
            "{mode} mode must refuse ProRes decoded working memory exceeding 128 KiB ceiling"
        );
        let err = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            err.contains("memory budget"),
            "{mode} mezzanine refusal must cite memory budget, got: {err}"
        );
    }

    // YOLO mode lifts software caps and decodes the valid 256x128 ProRes frame cleanly.
    let yolo_ok = run_budgeted("yolo", Some("131072"), &valid_payload);
    assert!(
        yolo_ok.status.success(),
        "YOLO mode must decode valid ProRes frame: {}",
        String::from_utf8_lossy(&yolo_ok.stderr)
    );
    let decoded: Value = serde_json::from_slice(&yolo_ok.stdout).expect("valid JSON");
    assert_eq!(decoded["picture"]["width"], w as u64);
    assert_eq!(decoded["picture"]["height"], h as u64);

    // 2. Tiny 44-byte malformed ProRes header claiming 65535x65535 4:4:4 + alpha (~146 GB):
    //    must be rejected locally in Standard, Performance, and YOLO without crashing or
    //    disabling subsequent unrelated preview workflows.
    let mut crafted = vec![0u8; 44];
    crafted[0..4].copy_from_slice(&(44u32).to_be_bytes());
    crafted[4..8].copy_from_slice(b"icpf");
    crafted[8..10].copy_from_slice(&(20u16).to_be_bytes());
    crafted[10..12].copy_from_slice(&(1u16).to_be_bytes());
    crafted[12..16].copy_from_slice(b"disc");
    crafted[16..18].copy_from_slice(&u16::MAX.to_be_bytes());
    crafted[18..20].copy_from_slice(&u16::MAX.to_be_bytes());
    crafted[20] = 3 << 6;
    crafted[25] = 2;
    crafted[28] = 8 << 3;
    crafted[33..35].copy_from_slice(&(1u16).to_be_bytes());
    crafted[35] = 3 << 4;
    crafted[36..38].copy_from_slice(&(6u16).to_be_bytes());
    crafted[38] = 6 << 3;
    let malformed_path = root.join("malformed_65535.prores");
    fs::write(&malformed_path, &crafted).unwrap();
    let malformed_payload = json!({"action": "inspect", "source": malformed_path}).to_string();

    for mode in ["standard", "performance", "yolo"] {
        let out = run_budgeted(mode, None, &malformed_payload);
        assert!(
            !out.status.success(),
            "{mode} mode must cleanly reject malformed 65535x65535 ProRes header"
        );
        let err = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        if mode != "yolo" {
            assert!(
                err.contains("memory budget"),
                "{mode} malformed header refusal should cite memory budget, got: {err}"
            );
        }
    }

    // 3. Unrelated preview workflow in the same data directory continues unaffected.
    let healthy_ppm = root.join("healthy.ppm");
    ppm(&healthy_ppm, 32, 24, [40, 180, 90]);
    let healthy = operation(&data, json!({"action": "inspect", "source": healthy_ppm}));
    assert_eq!(healthy["picture"]["width"], 32);
    assert_eq!(healthy["picture"]["height"], 24);
}

#[test]
fn temp_workspace_cleans_up_on_drop() {
    let dir_path = {
        let ws = workspace("cleanup-check");
        fs::write(ws.join("marker.txt"), b"scratch").unwrap();
        assert!(ws.exists());
        ws.to_path_buf()
    };
    assert!(
        !dir_path.exists(),
        "TempWorkspace must remove its scratch directory on drop: {}",
        dir_path.display()
    );
}

#[test]
fn preview_output_rejects_parent_directory_traversal_over_cli() {
    let root = workspace("preview-output-traversal");
    let data = root.join("data");
    fs::create_dir_all(&data).unwrap();
    let source = root.join("source.ppm");
    ppm(&source, 8, 8, [20, 140, 220]);

    for bad_out in ["../escape.png", "sub/../escape.ppm"] {
        let body = json!({
            "source": source,
            "output": bad_out,
            "width": 8,
            "height": 8,
        })
        .to_string();
        let out = run_cli(&data, &["--preview-viewport", "transform", &body]);
        assert!(
            !out.status.success(),
            "output path {bad_out:?} must be refused"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(".."),
            "refusal for {bad_out:?} should mention parent traversal: {stderr}"
        );
    }

    // Also verify registered radio_recorder op runs cleanly through the shipped CLI.
    let store_path = root.join("radio_store.json");
    let rr_body = json!({"store_path": store_path}).to_string();
    let rr_out = run_cli(&data, &["--radio-recorder", "status", &rr_body]);
    assert!(
        rr_out.status.success(),
        "registered radio_recorder CLI op must succeed: {}",
        String::from_utf8_lossy(&rr_out.stderr)
    );
    let rr_json: Value = serde_json::from_slice(&rr_out.stdout).expect("radio_recorder JSON");
    assert_eq!(rr_json["action"], "status");
}

#[test]
fn prores_quicktime_mkv_high_fps_and_radio_concurrency_cli_e2e() {
    use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
    use disc_library::media_pipeline::profile::Colour;
    use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};

    let root = workspace("prores-qt-highfps-radio");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 1. Build a real ProRes HQ Matroska file using standard `V_QUICKTIME` + 86-byte
    //    QuickTime ImageDescription (`apch`) at 300 fps (above the old 240 fps clamp).
    let (w, h) = (64usize, 48usize);
    let mut rgba16 = vec![0u16; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            rgba16[i] = ((x * 65_535) / (w - 1)) as u16;
            rgba16[i + 1] = ((y * 65_535) / (h - 1)) as u16;
            rgba16[i + 2] = 40_000;
            rgba16[i + 3] = 65_535;
        }
    }
    let prores_pkt = encode_prores_rgba16(&rgba16, w, h, false, ProResProfile::Hq, 1, 1, 1)
        .expect("encode ProRes HQ frame");
    let mut img_desc = vec![0u8; 86];
    img_desc[0..4].copy_from_slice(&86u32.to_be_bytes());
    img_desc[4..8].copy_from_slice(b"apch");
    img_desc[32..34].copy_from_slice(&(w as u16).to_be_bytes());
    img_desc[34..36].copy_from_slice(&(h as u16).to_be_bytes());
    let qt_mkv = root.join("prores_hq_300fps.mkv");
    {
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_QUICKTIME".to_owned(),
            codec_private: img_desc,
            language: *b"und",
            name: "ProRes HQ 300fps".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 3_333_333,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        };
        let mut writer =
            MkvWriter::create(&qt_mkv, "ProRes V_QUICKTIME 300fps", &[track]).expect("create mkv");
        for idx in 0..4u64 {
            writer
                .write_block(1, idx * 3, true, &prores_pkt)
                .expect("write prores frame");
        }
        writer.finish(Some(13)).expect("finish mkv");
    }

    // Inspect & transform via the shipped CLI binary on Linux (in-house decoder, zero OS fallback error).
    let inspected = operation(
        &data,
        json!({
            "action": "inspect",
            "source": qt_mkv,
            "frame": 2,
        }),
    );
    assert_eq!(inspected["media"]["container"], "mkv");
    assert!(
        inspected["media"]["codec"]
            .as_str()
            .is_some_and(|c| c.starts_with("prores")),
        "expected prores codec, got {}",
        inspected["media"]["codec"]
    );
    assert_eq!(inspected["media"]["frame_index"], 2);
    assert_eq!(inspected["media"]["frame_count"], 4);
    assert_eq!(
        inspected["media"]["fps"],
        json!([300, 1]),
        "Matroska preview metadata must report actual 300 fps without clamping to 240"
    );

    let transformed_out = root.join("prores_qt_out.png");
    let transformed = operation(
        &data,
        json!({
            "action": "transform",
            "source": qt_mkv,
            "output": transformed_out,
            "frame": 1,
            "width": 32,
            "height": 24,
        }),
    );
    assert!(
        transformed["media"]["codec"]
            .as_str()
            .is_some_and(|c| c.starts_with("prores")),
        "expected prores codec, got {}",
        transformed["media"]["codec"]
    );
    assert_eq!(transformed["viewport"]["width"], 32);
    assert_eq!(transformed["viewport"]["height"], 24);
    assert!(transformed_out.exists(), "transformed PNG must be written");

    // 2. Radio station concurrency: runtime-configurable in Standard/Performance without
    //    clamping > 100, and uncapped in YOLO via CLI.
    let store_path = root.join("radio_cli_store.json");
    let rr_body = json!({"store_path": store_path}).to_string();

    cli_json(
        &data,
        &["--settings-set", "radio.max_parallel_stations=175"],
    );
    let rr_std = cli_json(&data, &["--radio-recorder", "status", &rr_body]);
    assert_eq!(rr_std["max_concurrent_stations"], 175);
    assert_eq!(rr_std["configured_max_concurrent_stations"], 175);
    assert_eq!(rr_std["concurrency_uncapped"], false);

    let rr_yolo = cli_json(
        &data,
        &[
            "--memory-budget-mode",
            "yolo",
            "--radio-recorder",
            "status",
            &rr_body,
        ],
    );
    assert!(
        rr_yolo["max_concurrent_stations"].is_null(),
        "YOLO radio status must report uncapped concurrency (null), got {rr_yolo}"
    );
    assert_eq!(rr_yolo["concurrency_uncapped"], true);
    assert_eq!(rr_yolo["yolo_mode"], true);
}

#[test]
fn ppm_inspect_enforces_total_live_budget_parallelizes_decode_and_keeps_yolo_uncapped() {
    let root = workspace("ppm-budget-workers");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 257 x 259 = 66,563 pixels:
    // - 8-bit PPM file: 199,704 bytes
    // - RGBA16 buffer:  532,504 bytes (8 B/px)
    // - RGB8 buffer:    199,689 bytes (3 B/px)
    // - Total FrameData: 732,193 bytes (11 B/px)
    let w = 257u32;
    let h = 259u32;
    let pixels = (w * h) as u64;
    let rgba16_bytes = pixels * 8;
    let total_frame_bytes = pixels * 11;

    let ppm8 = root.join("sample8.ppm");
    ppm(&ppm8, w, h, [40, 180, 90]);

    let ppm16 = root.join("sample16.ppm");
    {
        let mut bytes = format!("P6\n{w} {h}\n65535\n").into_bytes();
        for i in 0..(pixels as usize) {
            let r = ((i * 3) % 65_536) as u16;
            let g = ((i * 7) % 65_536) as u16;
            let b = ((i * 13) % 65_536) as u16;
            bytes.extend_from_slice(&r.to_be_bytes());
            bytes.extend_from_slice(&g.to_be_bytes());
            bytes.extend_from_slice(&b.to_be_bytes());
        }
        fs::write(&ppm16, bytes).expect("write 16-bit PPM");
    }

    let run_inspect = |source: &Path, mode: &str, ceiling_bytes: u64| {
        let payload = json!({"action": "inspect", "source": source}).to_string();
        Command::new(binary())
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .env(
                "DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES",
                ceiling_bytes.to_string(),
            )
            .args(["--memory-budget-mode", mode, "--preview-viewport", &payload])
            .output()
            .expect("run inspect")
    };

    // 1. Standard ceiling between RGBA16 (532,504) and RGBA16+RGB (732,193):
    //    must refuse in Standard mode and succeed uncapped in YOLO mode!
    let between_ceiling = 600_000u64;
    assert!(between_ceiling > rgba16_bytes && between_ceiling < total_frame_bytes);
    let std_refused = run_inspect(&ppm8, "standard", between_ceiling);
    assert!(
        !std_refused.status.success(),
        "Standard mode must refuse inspect when RGBA16+RGB ({total_frame_bytes}) exceeds {between_ceiling}"
    );
    assert!(
        String::from_utf8_lossy(&std_refused.stderr).contains("memory budget"),
        "expected memory budget refusal, got: {}",
        String::from_utf8_lossy(&std_refused.stderr)
    );

    let yolo_ok = run_inspect(&ppm8, "yolo", between_ceiling);
    assert!(
        yolo_ok.status.success(),
        "YOLO mode must lift ceiling: {}",
        String::from_utf8_lossy(&yolo_ok.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_ok.stdout).expect("JSON");
    assert_eq!(yolo_json["execution"]["memory_mode"], "yolo");
    assert_eq!(
        yolo_json["execution"]["resident_bytes"].as_u64(),
        Some(total_frame_bytes)
    );

    // 2. Standard ceiling = 750,000 (> 732,193 streamed FrameData, < 931,897 unstreamed):
    //    streaming 8-bit PPM succeeds within budget, reports exact 732,193 bytes, and
    //    parallelizes pixel conversion across >1 CPU workers on multicore hosts.
    let tight_ok_ceiling = 750_000u64;
    let std_ok = run_inspect(&ppm8, "standard", tight_ok_ceiling);
    assert!(
        std_ok.status.success(),
        "Streamed 8-bit PPM inspect must fit in {tight_ok_ceiling} bytes: {}",
        String::from_utf8_lossy(&std_ok.stderr)
    );
    let std_json: Value = serde_json::from_slice(&std_ok.stdout).expect("JSON");
    assert_eq!(
        std_json["execution"]["resident_bytes"].as_u64(),
        Some(total_frame_bytes),
        "inspect must report actual RGBA16+RGB memory, got {}",
        std_json["execution"]
    );
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let workers = std_json["execution"]["workers"].as_u64().unwrap() as usize;
    if cores > 1 {
        assert!(
            workers > 1 && workers <= cores,
            "default inspect decode must use multiple CPU workers (got {workers} on {cores} cores)"
        );
    } else {
        assert_eq!(workers, 1);
    }

    // 3. 16-bit PPM (~399 KB on disk + 732 KB FrameData = 1.13 MB if unstreamed):
    //    streams cleanly within 800,000 byte Standard ceiling and reports actual peak memory & workers.
    let std16_ok = run_inspect(&ppm16, "standard", 800_000);
    assert!(
        std16_ok.status.success(),
        "Streamed 16-bit PPM inspect must fit in 800,000 bytes: {}",
        String::from_utf8_lossy(&std16_ok.stderr)
    );
    let std16_json: Value = serde_json::from_slice(&std16_ok.stdout).expect("JSON");
    let res16 = std16_json["execution"]["resident_bytes"].as_u64().unwrap();
    assert!(
        res16 >= total_frame_bytes && res16 <= 800_000,
        "16-bit PPM peak memory {res16} must lie in [{total_frame_bytes}, 800000]"
    );
    let workers16 = std16_json["execution"]["workers"].as_u64().unwrap() as usize;
    if cores > 1 {
        assert!(
            workers16 > 1 && workers16 <= cores,
            "16-bit PPM inspect must use multiple CPU workers (got {workers16} on {cores} cores)"
        );
    }

    // 4. MCP/RPC inspect reports the same actual memory and multicore workers.
    let server = Serve::start(&data);
    let rpc_res = server.structured(
        "preview_viewport",
        json!({"input": {"action": "inspect", "source": ppm8}}),
    );
    assert_eq!(
        rpc_res["execution"]["resident_bytes"].as_u64(),
        Some(total_frame_bytes)
    );
    let rpc_workers = rpc_res["execution"]["workers"].as_u64().unwrap() as usize;
    if cores > 1 {
        assert!(rpc_workers > 1 && rpc_workers <= cores);
    }

    // 5. 16-bit PPM streaming chunk size is runtime-configurable via CLI, settings, and RPC/MCP,
    //    and YOLO mode lifts the 256 KiB chunk cap and saturates ALL available CPU cores.
    let payload16_bytes = pixels * 6; // 399,378 bytes (> 256 KiB)
    let default_chunk_get = Command::new(binary())
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--settings-get", "preview_viewport.decode_chunk_bytes"])
        .output()
        .expect("settings-get decode_chunk_bytes");
    assert!(default_chunk_get.status.success());
    let default_chunk_json: Value =
        serde_json::from_slice(&default_chunk_get.stdout).expect("JSON");
    assert_eq!(default_chunk_json["value"].as_i64(), Some(262_144));

    // Configure 65,532 bytes via CLI settings and verify Standard 16-bit inspect honors it.
    let set_small = Command::new(binary())
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            "preview_viewport.decode_chunk_bytes=65532",
        ])
        .output()
        .expect("settings-set small chunk");
    assert!(set_small.status.success());
    let std16_small = run_inspect(&ppm16, "standard", 2_000_000);
    assert!(
        std16_small.status.success(),
        "Standard 16-bit inspect with 65532-byte chunk failed: {}",
        String::from_utf8_lossy(&std16_small.stderr)
    );
    let std16_small_json: Value = serde_json::from_slice(&std16_small.stdout).expect("JSON");
    assert_eq!(
        std16_small_json["settings"]["decode_chunk_bytes"].as_i64(),
        Some(65_532)
    );
    assert_eq!(
        std16_small_json["execution"]["decode_chunk_bytes"].as_u64(),
        Some(65_532)
    );

    // Configure 524,288 bytes (> 256 KiB!) via CLI settings -> proves no artificial 256 KiB cap.
    let set_large = Command::new(binary())
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            "preview_viewport.decode_chunk_bytes=524288",
        ])
        .output()
        .expect("settings-set large chunk");
    assert!(set_large.status.success());
    let std16_large = run_inspect(&ppm16, "standard", 2_000_000);
    assert!(std16_large.status.success());
    let std16_large_json: Value = serde_json::from_slice(&std16_large.stdout).expect("JSON");
    assert_eq!(
        std16_large_json["execution"]["decode_chunk_bytes"].as_u64(),
        Some(payload16_bytes)
    );

    // Per-request CLI override takes precedence over persisted setting.
    let override_payload = json!({
        "action": "inspect",
        "source": ppm16,
        "decode_chunk_bytes": 16_380
    })
    .to_string();
    let std16_override = Command::new(binary())
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "2000000")
        .args([
            "--memory-budget-mode",
            "standard",
            "--preview-viewport",
            &override_payload,
        ])
        .output()
        .expect("run inspect with override");
    assert!(std16_override.status.success());
    let std16_override_json: Value = serde_json::from_slice(&std16_override.stdout).expect("JSON");
    assert_eq!(
        std16_override_json["execution"]["decode_chunk_bytes"].as_u64(),
        Some(16_380)
    );

    // YOLO mode lifts BOTH the configured ceiling (1024 B) AND the 256 KiB / 16 KiB chunk cap,
    // reads the full 399,378-byte 16-bit payload in one pass, and executes across ALL CPU cores!
    let yolo16_out = Command::new(binary())
        .current_dir(&root)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "1024")
        .args([
            "--memory-budget-mode",
            "yolo",
            "--preview-viewport",
            &override_payload,
        ])
        .output()
        .expect("run 16-bit YOLO inspect");
    assert!(
        yolo16_out.status.success(),
        "YOLO 16-bit inspect must succeed uncapped: {}",
        String::from_utf8_lossy(&yolo16_out.stderr)
    );
    let yolo16_json: Value = serde_json::from_slice(&yolo16_out.stdout).expect("JSON");
    assert_eq!(yolo16_json["execution"]["memory_mode"], "yolo");
    assert_eq!(
        yolo16_json["execution"]["decode_chunk_bytes"].as_u64(),
        Some(payload16_bytes),
        "YOLO must lift software chunk cap and decode full 16-bit payload ({payload16_bytes} B)"
    );
    assert_eq!(
        yolo16_json["execution"]["workers"].as_u64(),
        Some(cores as u64),
        "YOLO 16-bit PPM inspect must saturate all {cores} logical CPU cores, got {}",
        yolo16_json["execution"]
    );
    assert_eq!(
        yolo_json["execution"]["workers"].as_u64(),
        Some(cores as u64),
        "YOLO 8-bit PPM inspect must saturate all {cores} logical CPU cores, got {}",
        yolo_json["execution"]
    );

    // RPC/MCP exposes and honors decode_chunk_bytes via settings and direct request fields.
    let rpc_chunk_res = server.structured(
        "preview_viewport",
        json!({"input": {"action": "inspect", "source": ppm16, "decode_chunk_bytes": 32_766}}),
    );
    assert_eq!(
        rpc_chunk_res["execution"]["decode_chunk_bytes"].as_u64(),
        Some(32_766)
    );

    // 6. Validation and decoding consistency for decode_chunk_bytes:
    //    1..=5 are rejected consistently across settings, CLI, and RPC/MCP; 6 and 7 succeed on 16-bit PPM.
    for bad in 1..=5usize {
        let bad_set = Command::new(binary())
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--settings-set",
                &format!("preview_viewport.decode_chunk_bytes={bad}"),
            ])
            .output()
            .expect("settings-set invalid decode_chunk_bytes");
        assert!(
            !bad_set.status.success(),
            "settings-set must reject decode_chunk_bytes={bad}"
        );

        let bad_payload = json!({
            "action": "inspect",
            "source": ppm16,
            "decode_chunk_bytes": bad
        })
        .to_string();
        let bad_cli = Command::new(binary())
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "2000000")
            .args([
                "--memory-budget-mode",
                "standard",
                "--preview-viewport",
                &bad_payload,
            ])
            .output()
            .expect("run inspect with invalid chunk");
        assert!(
            !bad_cli.status.success(),
            "CLI preview_viewport must reject decode_chunk_bytes={bad}"
        );
        let bad_stderr = String::from_utf8_lossy(&bad_cli.stderr);
        assert!(
            !bad_stderr.contains("memory budget"),
            "CLI refusal for decode_chunk_bytes={bad} must not blame memory budget: {bad_stderr}"
        );

        let bad_rpc = server.call(
            "preview_viewport",
            json!({
                "input": {
                    "action": "inspect",
                    "source": ppm16,
                    "decode_chunk_bytes": bad
                }
            }),
        );
        assert_eq!(
            bad_rpc["isError"].as_bool(),
            Some(true),
            "RPC/MCP must reject decode_chunk_bytes={bad}, got {bad_rpc}"
        );
        let rpc_err_text = bad_rpc["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            rpc_err_text.contains("decode_chunk_bytes")
                && !rpc_err_text.contains("memory budget")
                && !rpc_err_text.contains("Unknown tool"),
            "RPC/MCP refusal for decode_chunk_bytes={bad} should cite decode_chunk_bytes validation, got: {bad_rpc}"
        );
    }

    for (good, expected_chunk) in [(6usize, 6u64), (7usize, 6u64)] {
        let good_payload = json!({
            "action": "inspect",
            "source": ppm16,
            "decode_chunk_bytes": good
        })
        .to_string();
        let good_cli = Command::new(binary())
            .current_dir(&root)
            .env("DISC_LIBRARY_DATA", &data)
            .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "2000000")
            .args([
                "--memory-budget-mode",
                "standard",
                "--preview-viewport",
                &good_payload,
            ])
            .output()
            .expect("run inspect with minimum valid chunk");
        assert!(
            good_cli.status.success(),
            "16-bit PPM inspect with decode_chunk_bytes={good} failed: {}",
            String::from_utf8_lossy(&good_cli.stderr)
        );
        let good_json: Value = serde_json::from_slice(&good_cli.stdout).expect("JSON");
        assert_eq!(
            good_json["execution"]["decode_chunk_bytes"].as_u64(),
            Some(expected_chunk)
        );
    }
}

#[test]
fn concurrent_preview_inspect_enforces_shared_memory_budget_across_threads() {
    use disc_library::memory_budget::{
        apply_shared_config, shared_config, BudgetConfig, Ceiling, ResourceMode,
    };
    use std::sync::{Arc, Barrier};

    struct BudgetRestore(BudgetConfig);
    impl Drop for BudgetRestore {
        fn drop(&mut self) {
            let _ = apply_shared_config(self.0);
        }
    }
    let _restore = BudgetRestore(shared_config());

    let root = workspace("concurrent-inspect-budget");
    // 512 x 512 8-bit PPM -> FrameData retained = 2,883,584 bytes (~2.75 MiB).
    let w = 512u32;
    let h = 512u32;
    let frame_bytes = (w as usize) * (h as usize) * 11;
    let ppm_path = root.join("concurrent_inspect.ppm");
    ppm(&ppm_path, w, h, [32, 160, 224]);

    // Standard ceiling allows 1 live inspect frame (2.75 MiB), NOT 2 simultaneously (5.5 MiB).
    let ceiling = (frame_bytes + frame_bytes / 3) as u64;
    let _ = apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(ceiling),
        reserve: None,
    });

    let threads = 4usize;
    let launch = Arc::new(Barrier::new(threads));
    let hold = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let req = json!({"action": "inspect", "source": ppm_path});
        let b_launch = Arc::clone(&launch);
        let b_hold = Arc::clone(&hold);
        handles.push(std::thread::spawn(move || {
            b_launch.wait();
            let result = disc_library::preview_viewport::operation_with_views(&req);
            // Keep the returned PreviewOperationOutput (and its live FrameData RAII lease)
            // alive across the barrier so all concurrent operations overlap.
            b_hold.wait();
            let summary = match &result {
                Ok(out) => Ok(out.receipt["execution"]["resident_bytes"]
                    .as_u64()
                    .unwrap_or(0)),
                Err(err) => Err(err.clone()),
            };
            drop(result);
            summary
        }));
    }

    let mut succeeded = 0usize;
    let mut refused = 0usize;
    for handle in handles {
        match handle.join().expect("thread finished") {
            Ok(bytes) => {
                assert_eq!(bytes, frame_bytes as u64);
                succeeded += 1;
            }
            Err(err) => {
                assert!(
                    err.contains("memory budget"),
                    "concurrent refusal must cite memory budget, got: {err}"
                );
                refused += 1;
            }
        }
    }
    assert_eq!(
        succeeded, 1,
        "only one concurrent inspect may hold {frame_bytes} bytes inside {ceiling}-byte ceiling"
    );
    assert_eq!(refused, threads - 1);

    // After all concurrent outputs drop, headroom is released and a new inspect succeeds.
    let recovery = disc_library::preview_viewport::operation_with_views(
        &json!({"action": "inspect", "source": ppm_path}),
    )
    .expect("inspect must succeed once prior RAII reservations drop");
    assert_eq!(
        recovery.receipt["execution"]["resident_bytes"].as_u64(),
        Some(frame_bytes as u64)
    );
}
