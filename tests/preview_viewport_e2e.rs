//! The preview viewport vertical: one operation wired from the crate root
//! through the command line, the served RPC surface, the settings registry and
//! the operations widget. Every check here drives the shipped binary - no
//! stubs, no mocks, no second implementation of the framing math.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("bloat/tmp/preview-viewport-{name}-{stamp}"));
    fs::create_dir_all(&path).expect("the scratch directory is created");
    path
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    Command::new(binary())
        .args(args)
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
    cli_json(
        data,
        &["--preview-viewport", &payload.to_string()],
    )
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        // The MCP door is line index 9 of the sixteen-line queue config.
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

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value =
            serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply");
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        )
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
    let result = operation(
        &data,
        json!({"action": "inspect", "source": source}),
    );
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
        &["--preview-viewport", &json!({"action": "transform"}).to_string()],
    );
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("The source is required"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );

    let bad_fit = run_cli(
        &data,
        &["--preview-viewport", &json!({"action": "inspect", "source": red, "fit": "diagonal"}).to_string()],
    );
    assert!(!bad_fit.status.success());
    assert!(
        String::from_utf8_lossy(&bad_fit.stderr).contains("Unknown framing"),
        "{}",
        String::from_utf8_lossy(&bad_fit.stderr)
    );

    let mismatch = run_cli(
        &data,
        &["--preview-viewport", &json!({"action": "compare", "source_a": red, "source_b": wide}).to_string()],
    );
    assert!(!mismatch.status.success());
    assert!(
        String::from_utf8_lossy(&mismatch.stderr).contains("same dimensions"),
        "{}",
        String::from_utf8_lossy(&mismatch.stderr)
    );

    let bad_mode = run_cli(
        &data,
        &["--preview-viewport", &json!({"action": "compare", "source_a": red, "source_b": red, "compare_mode": "fold"}).to_string()],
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
        assert!(described["readers"].as_u64().unwrap_or(0) >= 1, "{key} is a dead key");
    }

    // An out-of-range value is refused by the registry rule.
    let bad = run_cli(&data, &["--settings-set", "preview_viewport.split_compare_ratio=1.5"]);
    assert!(!bad.status.success());

    // Turning the guides off and shrinking the zoom step changes the run.
    let data_dir = data.clone();
    run_cli(&data_dir, &["--settings-set", "preview_viewport.show_safe_guides=false"]);
    run_cli(&data_dir, &["--settings-set", "preview_viewport.zoom_step_percent=10"]);
    let result = operation(
        &data_dir,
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

    // The operations widget carries the preview viewport as its 39th control (the 38 controls of master 3413e76 plus preview_viewport) and its digest is real.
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
    assert_eq!(widget["controls"].as_object().unwrap().len(), 39);

    let declared = widget["content_digest"].as_str().expect("content_digest");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");

    let server = Serve::start(&data);

    // The operation is advertised as a tool with its action enum.
    let tools = server.rpc("tools/list", json!({}));
    let advertised = tools["tools"]
        .as_array()
        .expect("the tool list")
        .iter()
        .any(|tool| tool["name"] == "preview_viewport");
    assert!(advertised, "preview_viewport is not served");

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