//! End-to-end coverage for the native game capture source.
//!
//! Every case drives the real shipped binary over the command line and over
//! the served JSON-RPC MCP surface, against the desktop this host actually
//! runs. Where a desktop answers, the test enumerates the real windows,
//! follows one of them, and reads the picture back off the filesystem: the
//! PNG magic and header fields, the geometry against the window the engine
//! reported, and a size floor a flat fill cannot reach, so a blank picture
//! cannot pass for a captured one. Where no desktop answers, the same
//! requests must report the honest scoped unavailability, write nothing, and
//! leave every other operation working.
//!
//! Nothing is mocked: the windows are real, the pictures are the product's
//! own files, and the served catalog is the one the product hands out.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime};

use disc_library::settings_registry::OPERATIONS;

/// The operation the game capture surface is reached through everywhere.
const OPERATION: &str = "game_capture";

/// Every capture route the engine declares, in the order it advertises them.
const METHODS: [&str; 4] = ["auto", "graphics", "hook", "window"];

/// The settings the operation reads at runtime, and the values the product
/// starts with before an operator has configured any of them.
const BUILT_IN: [(&str, &str); 6] = [
    ("cursor", "false"),
    ("fallback", "true"),
    ("follow", "true"),
    ("method", "auto"),
    ("poll_ms", "33"),
    ("target", ""),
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

/// One scratch folder that removes itself, so a finished run leaves nothing
/// behind for the next lane to trip over.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        Self(scratch(name))
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// A command for the shipped binary that sees an isolated data folder,
    /// no hardware video drivers, and the live display of this host. The
    /// display is inherited rather than invented: the windows under test are
    /// the ones this machine is actually running.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .current_dir(&self.0);
        command
    }

    fn run(&self, arguments: Value) -> Run {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(arguments.to_string())
            .output()
            .expect("the shipped binary runs");
        Run {
            status: output.status,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        }
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_GAME_CAPTURE_E2E").is_none() {
            self.cleanup();
        }
    }
}

struct Run {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

impl Run {
    fn ok(&self) -> Value {
        assert!(
            self.status.success(),
            "the operation failed: {}",
            self.stderr.trim()
        );
        serde_json::from_str(&self.stdout)
            .unwrap_or_else(|e| panic!("the operation reports JSON: {e}: {}", self.stdout))
    }

    fn error(&self) -> String {
        assert!(
            !self.status.success(),
            "the operation was expected to be refused, and reported {}",
            self.stdout.trim()
        );
        let text = if self.stderr.trim().is_empty() {
            self.stdout.trim()
        } else {
            self.stderr.trim()
        };
        assert!(!text.is_empty(), "the refusal carries a reason");
        text.to_owned()
    }
}

/// The windows the desktop reports, or `None` when it reports none at all.
/// An empty list is a fact about this host, not a failure, so every case
/// below branches on it instead of assuming a window exists.
fn live_targets(data: &Scratch) -> Option<Value> {
    let report = data.run(json!({"action": "list_targets"})).ok();
    let targets = report["targets"].as_array()?.clone();
    (!targets.is_empty()).then_some(report)
}

/// The honest sentence a desktop with no window must report.
fn assert_scoped_unavailable(text: &str) {
    assert!(
        text.contains("No game or application window"),
        "the unavailability is scoped to the game capture source: {text}"
    );
    assert!(
        !text.contains("settings") && !text.contains("encoder"),
        "the unavailability names no unrelated subsystem: {text}"
    );
}

/// The decoded header fields of one PNG the product wrote.
struct Picture {
    width: u32,
    height: u32,
    colour_type: u8,
    bytes: usize,
}

fn read_picture(path: &Path) -> Picture {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} is written: {e}", path.display()));
    assert!(
        bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]),
        "the capture carries the PNG signature"
    );
    assert!(
        bytes.len() > 8 + 25,
        "the capture carries a header and a closed body"
    );
    assert_eq!(
        &bytes[12..16],
        b"IHDR",
        "the first chunk after the signature is the header"
    );
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    let colour_type = bytes[25];
    assert!(
        bytes.ends_with(&[0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82]),
        "the capture ends with the PNG close"
    );
    Picture {
        width,
        height,
        colour_type,
        bytes: bytes.len(),
    }
}

/// A picture the engine wrote for a region with nothing in it compresses to
/// a few kilobytes however large it is; a captured window carries the detail
/// of the window it followed. The floor is a fraction of the pixel count so
/// it scales with the picture instead of pinning one geometry.
fn assert_carries_detail(picture: &Picture) {
    let floor = ((picture.width as usize * picture.height as usize) / 64).max(4096);
    assert!(
        picture.bytes > floor,
        "the captured picture carries detail: {} bytes against a {} byte flat-fill floor",
        picture.bytes,
        floor
    );
}

// ---------------------------------------------------------------------------
// The command line surface
// ---------------------------------------------------------------------------

#[test]
fn the_game_capture_operation_enumerates_the_real_windows() {
    let data = Scratch::new("game-capture-targets");
    let report = data.run(json!({"action": "list_targets"})).ok();
    let targets = report["targets"].as_array().expect("the target list");
    assert_eq!(report["count"], json!(targets.len()), "the count is the list");
    assert!(
        report.get("available").is_none(),
        "the enumeration reports the windows and leaves availability to the status report: {report}"
    );

    let mut previous: Option<(u32, u32)> = None;
    for target in targets {
        for key in ["id", "title", "class"] {
            assert!(
                target[key].as_str().is_some_and(|v| !v.is_empty()),
                "every window names itself: {target}"
            );
        }
        assert!(
            target["pid"].as_u64().is_some_and(|pid| pid > 0),
            "every window names the process that owns it: {target}"
        );
        assert!(
            target["x"].as_i64().is_some() && target["y"].as_i64().is_some(),
            "every window is placed on the desktop: {target}"
        );
        let width = target["width"].as_u64().expect("the window width");
        let height = target["height"].as_u64().expect("the window height");
        assert!(
            width > 0 && height > 0,
            "a reported window has a picture: {target}"
        );
        assert!(
            matches!(target["visible"], json!(true) | json!(false)),
            "visibility is a fact, not an omission: {target}"
        );
        assert!(
            matches!(target["fullscreen"], json!(true) | json!(false)),
            "fullscreen state is a fact, not an omission: {target}"
        );
        assert!(
            matches!(target["focused"], json!(true) | json!(false)),
            "focus is a fact, not an omission: {target}"
        );

        let methods = target["methods"].as_array().expect("the methods");
        assert!(!methods.is_empty(), "a window is reachable by some route: {target}");
        for method in methods {
            let label = method.as_str().unwrap_or_default();
            assert!(
                METHODS.contains(&label),
                "a route is one the engine declares: {method}"
            );
        }

        // The largest windows come first, so an operator picking "the game"
        // is offered the fullscreen candidate before a floating panel.
        let area = width as u64 * height as u64;
        if let Some((previous_width, previous_height)) = previous {
            assert!(
                area <= previous_width as u64 * previous_height as u64,
                "the windows are ordered largest first: {target} followed {previous_width}x{previous_height}"
            );
        }
        previous = Some((width as u32, height as u32));
    }
}

#[test]
fn the_game_capture_operation_reports_what_it_is_following() {
    let data = Scratch::new("game-capture-status");
    let live = match live_targets(&data) {
        Some(live) => live,
        None => {
            let report = data.run(json!({"action": "status"})).ok();
            assert_eq!(report["available"], json!(false));
            assert_scoped_unavailable(report["reason"].as_str().unwrap_or_default());
            assert_eq!(report["targets"], json!([]));
            return;
        }
    };

    let report = data.run(json!({"action": "status"})).ok();
    assert_eq!(report["available"], json!(true));
    assert!(
        report["reason"].is_null(),
        "a followed window leaves no reason behind: {report}"
    );

    let target = &report["target"];
    let id = target["id"].as_str().expect("the followed window id");
    assert!(
        live["targets"]
            .as_array()
            .unwrap()
            .iter()
            .any(|found| found["id"] == json!(id)),
        "the followed window is one the desktop reported: {report}"
    );
    let methods = target["methods"].as_array().expect("the methods");
    assert!(
        METHODS.contains(&report["method"].as_str().unwrap_or_default()),
        "the engine uses a route it declares: {report}"
    );
    assert!(
        report["requested"] == json!("auto")
            || methods.contains(&report["requested"]),
        "the report names the route the request asked for: {report}"
    );

    let preferences = &report["preferences"];
    for (key, value) in BUILT_IN {
        assert_eq!(
            preferences[key],
            match key {
                "poll_ms" => json!(value.parse::<i64>().unwrap()),
                "cursor" | "fallback" | "follow" => json!(value == "true"),
                _ => json!(value),
            },
            "the built-in starting values are the ones the report carries"
        );
    }
    assert_eq!(
        preferences.as_object().map(|o| o.len()),
        Some(BUILT_IN.len()),
        "the report carries every setting the operation reads and nothing else"
    );

    // Naming a window by a fragment of its title follows that window.
    let title = live["targets"][0]["title"].as_str().unwrap().to_owned();
    let fragment: String = title.chars().take(4).collect();
    let named = data
        .run(json!({"action": "status", "target": fragment}))
        .ok();
    assert_eq!(
        named["available"],
        json!(true),
        "a title fragment resolves: {named}"
    );
    assert!(
        named["target"]["title"]
            .as_str()
            .unwrap_or_default()
            .to_lowercase()
            .contains(&fragment.to_lowercase()),
        "the fragment resolves to the window whose title carries it: {named}"
    );
}

#[test]
fn the_capture_writes_the_followed_window_at_its_own_size() {
    let data = Scratch::new("game-capture-write");
    if live_targets(&data).is_none() {
        let refused = data.run(json!({"action": "capture", "output": "picture.png"}));
        assert_scoped_unavailable(&refused.error());
        assert!(
            !data.path().join("picture.png").exists(),
            "a refused capture writes no file"
        );
        return;
    }

    let status = data.run(json!({"action": "status"})).ok();
    let followed = &status["target"];
    let id = followed["id"].as_str().expect("the followed window id");
    let width = followed["width"].as_u64().expect("the window width") as u32;
    let height = followed["height"].as_u64().expect("the window height") as u32;

    let output = data.path().join("followed.png");
    let report = data
        .run(json!({"action": "capture", "target": id, "output": output}))
        .ok();
    assert_eq!(
        report["target"]["id"],
        json!(id),
        "the report names the window it captured"
    );
    assert!(
        METHODS.contains(&report["method"].as_str().unwrap_or_default()),
        "the report names the route it used: {report}"
    );
    assert_eq!(report["width"], json!(width), "the report names the picture width");
    assert_eq!(report["height"], json!(height), "the report names the picture height");
    assert_eq!(
        report["output"],
        json!(output.to_str().expect("the output path")),
        "the report names the file it wrote"
    );

    let picture = read_picture(&output);
    assert_eq!(picture.width, width, "the picture is the whole window");
    assert_eq!(picture.height, height, "the picture is the whole window");
    assert_eq!(picture.colour_type, 2, "the picture carries the studio's colour");
    assert_eq!(
        report["bytes"].as_u64().expect("the reported byte count") as usize,
        picture.bytes,
        "the reported size is the size on disk"
    );
    assert_carries_detail(&picture);
}

#[test]
fn the_capture_follows_the_requested_route_and_cursor() {
    let data = Scratch::new("game-capture-routes");
    if live_targets(&data).is_none() {
        return;
    }
    let status = data.run(json!({"action": "status"})).ok();
    let id = status["target"]["id"].as_str().expect("the window id").to_owned();

    // Every route the window itself declares produces a picture of that
    // window, and the cursor setting changes nothing but the cursor.
    for method in ["graphics", "hook", "window"] {
        let output = data.path().join(format!("{method}.png"));
        let report = data
            .run(json!({
                "action": "capture",
                "target": &id,
                "method": method,
                "output": output,
            }))
            .ok();
        assert_eq!(report["method"], json!(method), "the named route is used");
        let picture = read_picture(&output);
        assert_eq!(picture.width, status["target"]["width"], "{method} captures the window");
        assert_eq!(
            picture.height,
            status["target"]["height"],
            "{method} captures the window"
        );
        assert_carries_detail(&picture);
    }

    let cursorless = data.path().join("no-cursor.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "cursor": false,
        "output": cursorless,
    }))
    .ok();
    let with_cursor = data.path().join("with-cursor.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "cursor": true,
        "output": with_cursor,
    }))
    .ok();
    let plain = read_picture(&cursorless);
    let drawn = read_picture(&with_cursor);
    assert_eq!(plain.width, drawn.width, "the cursor does not resize the picture");
    assert_eq!(plain.height, drawn.height, "the cursor does not resize the picture");
}

#[test]
fn the_capture_scales_the_window_it_follows() {
    let data = Scratch::new("game-capture-scale");
    if live_targets(&data).is_none() {
        return;
    }
    let status = data.run(json!({"action": "status"})).ok();
    let id = status["target"]["id"].as_str().expect("the window id").to_owned();
    let width = status["target"]["width"].as_u64().expect("the width") as u32;
    let height = status["target"]["height"].as_u64().expect("the height") as u32;

    let output = data.path().join("scaled.png");
    data.run(json!({
        "action": "capture",
        "target": &id,
        "width": width / 2,
        "height": height / 2,
        "output": output,
    }))
    .ok();
    let picture = read_picture(&output);
    assert_eq!(
        picture.width,
        width / 2,
        "the requested width is the picture width"
    );
    assert_eq!(
        picture.height,
        height / 2,
        "the requested height is the picture height"
    );
}

#[test]
fn a_missing_window_is_reported_by_the_game_capture_alone() {
    let data = Scratch::new("game-capture-missing");
    let desktop_has_windows = live_targets(&data).is_some();

    // A status request for a window that is not there answers rather than
    // failing: the operator asked what the source is following, and the honest
    // answer is that it is following nothing. A desktop that runs no window at
    // all says so instead of naming a window that was never on it.
    let report = data
        .run(json!({"action": "status", "target": "no-window-carries-this-name"}))
        .ok();
    assert_eq!(report["available"], json!(false), "nothing is being followed");
    let reason = report["reason"].as_str().expect("the reason").to_owned();
    assert!(
        reason.contains("window"),
        "the reason is about a window: {reason}"
    );
    if desktop_has_windows {
        assert!(
            reason.contains("no-window-carries-this-name"),
            "the reason names the window that was asked for: {reason}"
        );
    } else {
        assert!(
            reason.contains("No game or application window"),
            "an empty desktop reports the desktop, not a window: {reason}"
        );
    }

    // A capture that cannot find its window fails and writes nothing, instead
    // of leaving an empty or stale file behind for the recorder to encode.
    let capture = data
        .run(json!({
            "action": "capture",
            "target": "no-window-carries-this-name",
            "output": "missing.png",
        }))
        .error();
    if desktop_has_windows {
        assert!(
            capture.contains("no-window-carries-this-name"),
            "a refused capture names the window too: {capture}"
        );
    } else {
        assert_scoped_unavailable(&capture);
    }
    assert!(
        !data.path().join("missing.png").exists(),
        "a refused capture writes no file"
    );

    // The rest of the product is untouched by one missing window: another
    // capture operation answers in the same conditions.
    let other = data
        .command()
        .arg("--per_app_audio")
        .arg(r#"{"action":"list_sessions"}"#)
        .output()
        .expect("the shipped binary runs");
    assert!(
        other.status.success(),
        "another operation still runs: {}",
        String::from_utf8_lossy(&other.stderr)
    );
}

#[test]
fn the_game_capture_settings_are_configured_at_runtime() {
    let data = Scratch::new("game-capture-settings");
    if live_targets(&data).is_none() {
        return;
    }

    // An operator who has configured the source changes what it does without
    // rebuilding it: the saved settings decide the route, the cursor, the
    // follow behaviour, the poll interval and the window.
    fs::write(
        data.path().join("studio.json"),
        r#"{"overrides":{
            "capture.game_capture_method":"window",
            "capture.game_capture_cursor":true,
            "capture.game_capture_follow":false,
            "capture.game_capture_poll_ms":66,
            "capture.game_capture_target":"e"
        }}"#,
    )
    .expect("the saved settings are written");

    let report = data.run(json!({"action": "status"})).ok();
    let preferences = &report["preferences"];
    assert_eq!(preferences["method"], json!("window"), "the saved route is used");
    assert_eq!(report["method"], json!("window"), "the engine follows it");
    assert_eq!(preferences["cursor"], json!(true), "the saved cursor is used");
    assert_eq!(preferences["follow"], json!(false), "the saved follow is used");
    assert_eq!(preferences["poll_ms"], json!(66), "the saved interval is used");
    assert_eq!(preferences["target"], json!("e"), "the saved window is used");

    // The registry enforces the operation's own bounds on a saved value, so a
    // typo in a settings file is reported where it was written.
    fs::write(
        data.path().join("studio.json"),
        r#"{"overrides":{"capture.game_capture_poll_ms":0}}"#,
    )
    .expect("the out-of-range settings are written");
    let refused = data.run(json!({"action": "status"})).error();
    assert!(
        refused.contains("capture.game_capture_poll_ms") && refused.contains("larger than zero"),
        "the registry refuses the out-of-range value where it was written: {refused}"
    );
}

#[test]
fn the_request_surface_is_strict_about_actions_and_fields() {
    let data = Scratch::new("game-capture-strict");

    let unknown_action = data
        .run(json!({"action": "replay", "target": "x"}))
        .error();
    assert!(
        unknown_action.contains("Unknown game_capture action"),
        "an undeclared action is refused: {unknown_action}"
    );

    let unknown_field = data
        .run(json!({"action": "status", "colour_space": "rec709"}))
        .error();
    assert!(
        unknown_field.contains("Unknown game_capture field"),
        "an undeclared field is refused: {unknown_field}"
    );

    // A field the capture action does not accept is refused for the actions
    // that do not read it, even though the operation declares it.
    let wrong_action = data
        .run(json!({"action": "status", "output": "x.png"}))
        .error();
    assert!(
        wrong_action.contains("Unknown game_capture field"),
        "a capture-only field is refused for the status action: {wrong_action}"
    );

    // Every operation the registry declares is reachable through this flag,
    // including this one.
    assert!(
        OPERATIONS.iter().any(|(name, _, _)| *name == OPERATION),
        "the operation is registered in the shared catalog"
    );
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

/// The settings file with the served surface switched on, so the headless
/// server starts.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Scratch) -> Self {
        seed_settings(data.path());
        let port = free_port();
        let mut child = data
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server serves on loopback: {address:?}"
        );
        let key = fs::read_to_string(data.path().join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port, self.key, payload.len()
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
                "clientInfo": { "name": "game-capture-e2e", "version": "1.0" },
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

    fn call(&self, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({"name": OPERATION, "arguments": arguments}),
        );
        assert_eq!(result["isError"], false, "{OPERATION}: {result}");
        result
            .get("structuredContent")
            .expect("the operation payload is structured")
            .clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_carries_the_game_capture_tool() {
    let data = Scratch::new("game-capture-served");
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!(OPERATION))
        .unwrap_or_else(|| panic!("the {OPERATION} tool is served"));

    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "the tool is strict about the fields it declares"
    );
    let props = &schema["properties"];
    assert_eq!(
        props["action"]["enum"],
        json!(["list_targets", "status", "capture"]),
        "the tool declares every action the engine answers"
    );
    assert_eq!(
        props["method"]["enum"],
        json!(METHODS),
        "the tool declares every capture route"
    );
    for key in ["cursor", "fallback", "follow"] {
        assert_eq!(props[key]["type"], json!("boolean"), "{key} is a switch");
    }
    assert_eq!(props["poll_ms"]["type"], json!("integer"));
    assert_eq!(
        props["poll_ms"]["minimum"],
        json!(1),
        "the poll interval the tool advertises is the one the engine enforces"
    );
    for key in ["target", "output"] {
        assert_eq!(props[key]["type"], json!("string"));
        assert_eq!(
            props[key]["minLength"],
            json!(1),
            "{key} the tool advertises is the one the engine enforces"
        );
    }
    for key in ["width", "height"] {
        assert_eq!(props[key]["type"], json!("integer"));
        assert_eq!(
            props[key]["minimum"],
            json!(1),
            "{key} the tool advertises is the one the engine enforces"
        );
    }

    // The served operation is the same operation: it enumerates the windows
    // this desktop really runs and captures one of them.
    let listed = server.call(json!({"action": "list_targets"}));
    let targets = listed["targets"].as_array().expect("the served target list");
    assert_eq!(listed["count"], json!(targets.len()));
    for target in targets {
        assert!(
            target["id"].as_str().is_some_and(|id| !id.is_empty()),
            "a served window names itself: {target}"
        );
        assert!(
            !target["methods"].as_array().map(|m| m.is_empty()).unwrap_or(true),
            "a served window is reachable: {target}"
        );
    }

    if let Some(live) = live_targets(&data) {
        assert_eq!(
            listed["targets"], live["targets"],
            "the served surface reports the same windows as the command line"
        );

        let status = server.call(json!({"action": "status"}));
        assert_eq!(status["available"], json!(true), "the served source follows a window");
        let id = status["target"]["id"].as_str().expect("the window id").to_owned();
        let output = data.path().join("served.png");
        let captured = server.call(json!({
            "action": "capture",
            "target": id,
            "output": output.to_str().expect("the output path"),
        }));
        assert_eq!(
            captured["target"]["id"],
            json!(id),
            "the served capture names the window it followed"
        );
        let picture = read_picture(&output);
        assert_eq!(
            picture.width,
            status["target"]["width"].as_u64().expect("the width") as u32,
            "the served capture is the followed window"
        );
        assert_eq!(
            picture.height,
            status["target"]["height"].as_u64().expect("the height") as u32,
            "the served capture is the followed window"
        );
        assert_carries_detail(&picture);
    }

    // An undeclared field is refused before the operation runs, and the next
    // request still works, so one bad request does not poison the session.
    let refused = server.rpc(
        "tools/call",
        json!({"name": OPERATION, "arguments": {"action": "status", "colour_space": "rec709"}}),
    );
    assert_eq!(refused["isError"], json!(true), "an undeclared field is refused");
    let message = refused["content"][0]["text"].as_str().unwrap_or_default().to_owned();
    assert!(
        message.contains("Unknown"),
        "the refusal says what was refused: {message}"
    );
    server.call(json!({"action": "list_targets"}));
}