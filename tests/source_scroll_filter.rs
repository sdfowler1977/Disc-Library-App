//! The source scroll filter end to end: the core scroll engine and control,
//! the command line, the served operation surface with its closed schema,
//! and the settings the scroll is kept in.

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

use serde_json::{json, Value};

use disc_library::source_scroll_filter::{
    self, ScrollAxisBounds, ScrollControl, ScrollEdgeMode, ScrollEngine, ScrollSpec,
};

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

/// The answer of the shipped command line.
fn cli(data: &Path, input: Value) -> Value {
    let output = command(data, &["--source-scroll", &input.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--source-scroll {input} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

/// The fault of the shipped command line.
fn cli_failure(data: &Path, input: Value) -> String {
    let output = command(data, &["--source-scroll", &input.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "--source-scroll {input} unexpectedly succeeded"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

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
                "clientInfo": { "name": "source-scroll-e2e", "version": "1.0" },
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
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name":name,"arguments":arguments}));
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
fn the_scroll_engine_carries_a_picture_at_the_set_rate() {
    let mut engine = ScrollEngine::new();
    assert!(!engine.has_spec(), "a new engine carries no scroll");

    let mut spec = ScrollSpec::new(100.0, -50.0);
    spec.edge_mode = ScrollEdgeMode::Wrap;
    engine.advance(0);
    engine.set_spec(spec).expect("the scroll is accepted");
    assert!(engine.has_spec());

    // The first sight of the timeline records the clock; every later sight
    // moves the picture by the speed times the time that has passed.
    engine.advance(100);
    let (off_x, off_y) = engine.offset();
    assert!(
        (off_x - 10.0).abs() < 1e-9,
        "one tenth of a second at 100 px per second: {off_x}"
    );
    assert!(
        (off_y + 5.0).abs() < 1e-9,
        "one tenth of a second at -50 px per second: {off_y}"
    );
    assert_eq!(engine.elapsed_ms(), 100);
    engine.advance(200);
    assert!(
        (engine.offset().0 - 20.0).abs() < 1e-9 && (engine.offset().1 + 10.0).abs() < 1e-9,
        "the picture travels at the set rate: {:?}",
        engine.offset()
    );
    assert_eq!(engine.elapsed_ms(), 200);

    // A paused scroll holds its position; the clock stands still with it.
    let mut paused = spec;
    paused.paused = true;
    engine.set_spec(paused).expect("the pause is accepted");
    engine.advance(300);
    engine.advance(400);
    assert_eq!(engine.offset().0, 20.0, "the paused picture holds");
    assert_eq!(engine.offset().1, -10.0, "the paused picture holds");
    assert_eq!(engine.elapsed_ms(), 200, "the paused clock stands still");

    // A reset takes the picture back to its start and keeps the scroll.
    engine.reset();
    assert_eq!(engine.offset(), (0.0, 0.0));
    assert_eq!(engine.elapsed_ms(), 0);
    assert!(engine.has_spec(), "the reset keeps the scroll");
    engine.advance(500);
    assert_eq!(engine.offset(), (0.0, 0.0), "the reset clock starts over");

    // A report names the source and its true position.
    let report = engine.report("camera:0").expect("the report");
    assert_eq!(report.source, "camera:0");
    assert!(report.paused);
    assert_eq!(report.edge_mode, ScrollEdgeMode::Wrap);

    // High finite speeds are accepted and advance accurately; non-finite
    // speeds are refused.
    let mut fast = ScrollSpec::new(5000.0, -25_000.0);
    fast.edge_mode = ScrollEdgeMode::Transparent;
    engine.set_spec(fast).expect("any finite speed is accepted");
    engine.advance(600);
    assert!((engine.offset().0 - 500.0).abs() < 1e-9);
    assert!((engine.offset().1 + 2500.0).abs() < 1e-9);
    assert!(
        engine.set_spec(ScrollSpec::new(f64::NAN, 0.0)).is_err(),
        "a speed that is not a number is refused"
    );
    assert!(
        engine
            .set_spec(ScrollSpec::new(0.0, f64::INFINITY))
            .is_err(),
        "an infinite speed is refused"
    );

    // Clearing takes the scroll and the position away together.
    engine.clear();
    assert!(!engine.has_spec());
    assert!(engine.report("camera:0").is_none());
}

#[test]
fn the_control_carries_the_scroll_of_every_source() {
    let mut control = ScrollControl::new();
    assert!(
        !control.default_spec().enabled,
        "a new control scrolls nothing"
    );

    control.set_default(ScrollSpec::new(200.0, 0.0));
    control.set("camera:0", ScrollSpec::new(40.0, -10.0));
    assert_eq!(
        control
            .spec("camera:0")
            .map(|spec| (spec.speed_x, spec.speed_y)),
        Some((40.0, -10.0)),
        "the source carries its own scroll"
    );
    assert_eq!(
        control.spec("screen:0").map(|spec| spec.speed_x),
        Some(200.0),
        "another source falls back to the default"
    );
    assert_eq!(
        control.own_spec("screen:0").map(|spec| spec.speed_x),
        None,
        "only camera:0 carries a scroll of its own"
    );

    let generation = control.generation();
    assert!(control.clear("camera:0"), "the scroll was there to clear");
    assert!(!control.clear("camera:0"), "it is gone now");
    assert!(
        control.generation() > generation,
        "changing the scrolls moves the generation"
    );
    assert_eq!(
        control.spec("camera:0").map(|spec| spec.speed_x),
        Some(200.0),
        "cleared, the source falls back to the default"
    );

    control.request_reset();
    assert_eq!(control.reset_epoch(), 1, "the reset epoch moves");
    control.request_reset_source("camera:0");
    assert_eq!(
        control.source_reset_epochs().get("camera:0"),
        Some(&1),
        "the per-source reset epoch moves"
    );
    assert!(
        !control.source_reset_epochs().contains_key("screen:0"),
        "a source never reset on its own is absent from the map"
    );

    control.clear_all();
    assert!(control.specs().is_empty());
    assert!(!control.default_spec().enabled, "every scroll is gone");
}

#[test]
fn the_scroll_is_kept_in_the_settings_registry() {
    let data = scratch("source-scroll-settings");
    let answer = cli(
        &data,
        json!({"action":"set","speed_x":40,"edge_mode":"wrap"}),
    );
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("set"));
    assert_eq!(answer["scroll"]["speed_x"], json!(40.0));
    assert_eq!(answer["scroll"]["speed_y"], json!(0.0));
    assert_eq!(answer["scroll"]["edge_mode"], json!("wrap"));
    assert_eq!(answer["scroll"]["enabled"], json!(true));
    assert_eq!(answer["scroll"]["paused"], json!(false));
    assert_eq!(answer["capture_running"], json!(false));

    // The scroll is kept across restarts.
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["speed_x"], json!(40.0));
    assert_eq!(answer["default"]["edge_mode"], json!("wrap"));

    // A source carries a scroll of its own.
    let answer = cli(
        &data,
        json!({"action":"set","source":"camera:0","speed_x":80,"speed_y":-20,"edge_mode":"transparent"}),
    );
    assert_eq!(answer["source"], json!("camera:0"));
    assert_eq!(answer["scroll"]["speed_x"], json!(80.0));
    assert_eq!(answer["scroll"]["speed_y"], json!(-20.0));
    assert_eq!(answer["scroll"]["edge_mode"], json!("transparent"));
    let answer = cli(&data, json!({"action":"list"}));
    let listed = answer["sources"].as_array().expect("the listed sources");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["source"], json!("camera:0"));
    assert_eq!(listed[0]["speed_x"], json!(80.0));

    // Clearing the source's scroll leaves the default alone.
    let answer = cli(&data, json!({"action":"clear","source":"camera:0"}));
    assert_eq!(answer["removed"], json!(true));
    let answer = cli(&data, json!({"action":"list"}));
    assert_eq!(
        answer["sources"]
            .as_array()
            .expect("the listed sources")
            .len(),
        0
    );
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["speed_x"], json!(40.0));

    // Clearing without a source clears every scroll.
    let answer = cli(&data, json!({"action":"clear"}));
    assert_eq!(answer["ok"], json!(true));
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["enabled"], json!(false));
    assert_eq!(answer["default"]["speed_x"], json!(0.0));

    // The saved document holds the scroll, and the registry reads it back.
    let saved = fs::read_to_string(data.join("studio.json")).expect("the settings are saved");
    let document: Value = serde_json::from_str(&saved).expect("the saved settings are JSON");
    let overrides = document["overrides"].as_object().expect("the overrides");
    assert!(overrides.contains_key("source_scroll.speed_x"));
    assert!(overrides.contains_key("source_scroll.enabled"));
    assert!(overrides.contains_key("source_scroll.edge_mode"));
    assert!(overrides.contains_key("source_scroll.sources"));
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_saved_scroll_document_holds_the_speed_and_bounds_it_names() {
    let data = scratch("source-scroll-saved");
    let answer = cli(
        &data,
        json!({"action":"set","speed_x":60,"bounds_x":{"min":0,"max":120},"bounds_y":{"min":-30,"max":30}}),
    );
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["scroll"]["bounds_x"], json!({"min":0.0,"max":120.0}));
    assert_eq!(
        answer["scroll"]["bounds_y"],
        json!({"min":-30.0,"max":30.0})
    );

    let saved = fs::read_to_string(data.join("studio.json")).expect("the settings are saved");
    let document: Value = serde_json::from_str(&saved).expect("the saved settings are JSON");
    let overrides = document["overrides"].as_object().expect("the overrides");
    assert_eq!(
        overrides["source_scroll.speed_x"].as_f64(),
        Some(60.0),
        "the saved speed reads back"
    );
    assert_eq!(overrides["source_scroll.enabled"].as_bool(), Some(true));

    // A restart reads the saved scroll back.
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["speed_x"], json!(60.0));
    assert_eq!(
        answer["default"]["bounds_x"],
        json!({"min":0.0,"max":120.0})
    );
    assert_eq!(
        answer["default"]["bounds_y"],
        json!({"min":-30.0,"max":30.0})
    );
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_command_line_takes_the_action_on_its_own() {
    let data = scratch("source-scroll-action-form");

    // The action may stand alone, the way every other action-bearing
    // operation on the command line takes it.
    let output = command(&data, &["--source-scroll", "status"])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--source-scroll status failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value = serde_json::from_slice(&output.stdout).expect("the answer is JSON");
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("status"));

    // The action and a body of fields are taken together as well.
    let output = command(&data, &["--source-scroll", "set", r#"{"speed_x":90}"#])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--source-scroll set failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value = serde_json::from_slice(&output.stdout).expect("the answer is JSON");
    assert_eq!(answer["scroll"]["speed_x"], json!(90.0));

    // The action may also stand in the body, but the two must agree.
    let output = command(
        &data,
        &["--source-scroll", "status", r#"{"action":"list"}"#],
    )
    .output()
    .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "--source-scroll status with an action of list unexpectedly succeeded"
    );
    let fault = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        fault.contains("twice"),
        "the fault must say the action was given twice: {fault}"
    );

    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_command_line_refuses_a_field_the_operation_does_not_read() {
    let data = scratch("source-scroll-strict");
    let fault = cli_failure(&data, json!({"action":"set","speed_x":120,"nonsense":1}));
    assert!(
        fault.contains("nonsense"),
        "the fault must name the field it refuses: {fault}"
    );
    // The status action reads no scroll field, so one is refused there too.
    let fault = cli_failure(&data, json!({"action":"status","speed_x":120}));
    assert!(
        fault.contains("speed_x"),
        "the fault must name the field it refuses: {fault}"
    );
    // An unknown action is refused.
    let fault = cli_failure(&data, json!({"action":"dance"}));
    assert!(
        fault.contains("dance"),
        "the fault must name the action it refuses: {fault}"
    );
    // High finite speeds above 4096 px/s are accepted and persisted.
    let answer = cli(
        &data,
        json!({"action":"set","speed_x":5000,"speed_y":-100000}),
    );
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["scroll"]["speed_x"], json!(5000.0));
    assert_eq!(answer["scroll"]["speed_y"], json!(-100000.0));
    // Backwards bounds are refused truthfully.
    let fault = cli_failure(
        &data,
        json!({"action":"set","bounds_x":{"min":50,"max":10}}),
    );
    assert!(
        fault.contains("backwards"),
        "the fault must say the bounds run backwards: {fault}"
    );
    // An edge mode the filter does not know is refused.
    let fault = cli_failure(&data, json!({"action":"set","edge_mode":"sideways"}));
    assert!(
        fault.contains("sideways"),
        "the fault must name the edge mode it refuses: {fault}"
    );
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_command_line_pauses_resumes_and_resets_a_scroll() {
    let data = scratch("source-scroll-pause-cli");
    let answer = cli(
        &data,
        json!({"action":"set","speed_x":100,"source":"camera:0"}),
    );
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["scroll"]["paused"], json!(false));

    // Pausing stands the source's scroll still where it is.
    let answer = cli(&data, json!({"action":"pause","source":"camera:0"}));
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("pause"));
    assert_eq!(answer["scroll"]["paused"], json!(true));
    assert_eq!(answer["scroll"]["speed_x"], json!(100.0), "the speed stays");

    // Resuming carries on from where the picture stands.
    let answer = cli(&data, json!({"action":"resume","source":"camera:0"}));
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("resume"));
    assert_eq!(answer["scroll"]["paused"], json!(false));

    // A reset takes the picture back to its start and keeps the scroll; no
    // capture runs in the command line, so nothing was applied.
    let answer = cli(&data, json!({"action":"reset","source":"camera:0"}));
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("reset"));
    assert_eq!(answer["applied"], json!(false));
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(
        answer["sources"].as_array().expect("the listed sources")[0]["speed_x"],
        json!(100.0),
        "the reset keeps the scroll the source carries"
    );

    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_served_operation_carries_a_closed_schema_and_works() {
    let data = scratch("source-scroll-served");
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("source_scroll"))
        .expect("the source_scroll tool is served");
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "the served schema is closed: {schema}"
    );
    let properties = schema["properties"].as_object().expect("the properties");
    for key in [
        "action",
        "source",
        "speed_x",
        "speed_y",
        "edge_mode",
        "bounds_x",
        "bounds_y",
        "paused",
        "enabled",
    ] {
        assert!(
            properties.contains_key(key),
            "the schema declares {key}: {properties:?}"
        );
    }
    assert_eq!(properties["speed_x"]["type"], json!("number"));
    assert_eq!(properties["speed_y"]["type"], json!("number"));
    assert_eq!(properties["paused"]["type"], json!("boolean"));
    assert_eq!(properties["enabled"]["type"], json!("boolean"));
    assert_eq!(properties["source"]["type"], json!("string"));
    assert_eq!(
        properties["edge_mode"]["enum"],
        json!(["wrap", "transparent"]),
        "the edge mode is one of the two the filter reads"
    );
    assert_eq!(
        properties["bounds_x"]["type"],
        json!(["object", "null"]),
        "a null bound axis leaves the bound the scroll carries"
    );
    assert_eq!(properties["bounds_y"]["type"], json!(["object", "null"]));
    let actions = properties["action"]["enum"]
        .as_array()
        .expect("the action enum");
    for action in ["set", "clear", "pause", "resume", "reset", "status", "list"] {
        assert!(
            actions.iter().any(|listed| listed == action),
            "the schema declares the {action} action: {actions:?}"
        );
    }

    // The operation works over the wire.
    let answer = server.call(
        "source_scroll",
        json!({"action":"set","speed_x":120,"edge_mode":"wrap"}),
    );
    let payload = &answer["structuredContent"];
    assert_eq!(payload["ok"], json!(true), "{answer}");
    assert_eq!(payload["scroll"]["speed_x"], json!(120.0));
    assert_eq!(payload["scroll"]["edge_mode"], json!("wrap"));
    assert_eq!(payload["scroll"]["enabled"], json!(true));

    // Pausing and resuming work over the wire too.
    let answer = server.call("source_scroll", json!({"action":"pause"}));
    assert_eq!(
        answer["structuredContent"]["scroll"]["paused"],
        json!(true),
        "{answer}"
    );
    let answer = server.call("source_scroll", json!({"action":"resume"}));
    assert_eq!(
        answer["structuredContent"]["scroll"]["paused"],
        json!(false),
        "{answer}"
    );
    let answer = server.call("source_scroll", json!({"action":"status"}));
    assert_eq!(
        answer["structuredContent"]["default"]["speed_x"],
        json!(120.0)
    );

    // A field the schema does not declare is refused.
    let fault = server.fails(
        "source_scroll",
        json!({"action":"set","speed_x":120,"nonsense":1}),
    );
    assert!(
        fault.contains("nonsense"),
        "the served surface must refuse the field: {fault}"
    );

    // A field the chosen action does not read is refused.
    let fault = server.fails("source_scroll", json!({"action":"status","speed_x":120}));
    assert!(
        fault.contains("speed_x"),
        "the served surface must refuse the field: {fault}"
    );

    // High finite speeds above 4096 px/s work over the served RPC surface.
    let answer = server.call(
        "source_scroll",
        json!({"action":"set","speed_x":5000,"speed_y":-25000,"bounds_x":{"min":0,"max":1920}}),
    );
    assert_eq!(answer["structuredContent"]["ok"], json!(true), "{answer}");
    assert_eq!(
        answer["structuredContent"]["scroll"]["speed_x"],
        json!(5000.0)
    );
    assert_eq!(
        answer["structuredContent"]["scroll"]["speed_y"],
        json!(-25000.0)
    );

    // Backwards bounds are refused truthfully over the wire.
    let fault = server.fails(
        "source_scroll",
        json!({"action":"set","bounds_x":{"min":100,"max":10}}),
    );
    assert!(
        fault.contains("backwards"),
        "the served surface must refuse backwards bounds: {fault}"
    );
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_saved_sources_document_names_the_scroll_of_each_source() {
    let mut specs = BTreeMap::new();
    specs.insert("camera:0".to_owned(), ScrollSpec::new(120.0, 0.0));
    let mut slow = ScrollSpec::new(-40.0, 10.0);
    slow.edge_mode = ScrollEdgeMode::Transparent;
    slow.bounds.x = Some(ScrollAxisBounds {
        min: 0.0,
        max: 64.0,
    });
    specs.insert("screen:0".to_owned(), slow);
    let document = source_scroll_filter::sources_to_json(&specs);
    let text = document.to_string();
    let read = source_scroll_filter::parse_sources_json(&text).expect("the document reads");
    assert_eq!(read.len(), 2);
    assert_eq!(read.get("camera:0").map(|spec| spec.speed_x), Some(120.0));
    assert_eq!(
        read.get("screen:0")
            .map(|spec| (spec.speed_x, spec.speed_y)),
        Some((-40.0, 10.0))
    );
    assert_eq!(
        read.get("screen:0").map(|spec| spec.edge_mode),
        Some(ScrollEdgeMode::Transparent)
    );
    assert_eq!(
        read.get("screen:0")
            .and_then(|spec| spec.bounds.x)
            .map(|bounds| (bounds.min, bounds.max)),
        Some((0.0, 64.0))
    );
    // High finite speeds are accepted; invalid documents are refused.
    let fast_sources = source_scroll_filter::parse_sources_json(r#"{"camera:0":{"speed_x":9999}}"#)
        .expect("any finite speed is accepted");
    assert_eq!(
        fast_sources.get("camera:0").map(|spec| spec.speed_x),
        Some(9999.0)
    );
    assert!(
        source_scroll_filter::parse_sources_json(r#"{"camera:0":{"speed_x":"fast"}}"#).is_err()
    );
    assert!(source_scroll_filter::parse_sources_json(
        r#"{"camera:0":{"bounds_x":{"min":10,"max":2}}}"#
    )
    .is_err());
    assert!(source_scroll_filter::parse_sources_json(r#"{"camera:0":{"unknown":1}}"#).is_err());
    assert!(source_scroll_filter::parse_sources_json("not json").is_err());
    assert!(source_scroll_filter::parse_sources_json("").is_ok());
}
