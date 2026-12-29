//! The render delay filter end to end: the core holdback queue, the command
//! line, the served operation surface with its closed schema, and the
//! settings the delay is kept in.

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

use disc_library::render_delay_filter::{
    self, DelayUnit, RenderDelayBuffer, RenderDelayControl, RenderDelaySpec,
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
    let output = command(data, &["--render-delay", &input.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--render-delay {input} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

/// The fault of the shipped command line.
fn cli_failure(data: &Path, input: Value) -> String {
    let output = command(data, &["--render-delay", &input.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "--render-delay {input} unexpectedly succeeded"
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
                "clientInfo": { "name": "render-delay-e2e", "version": "1.0" },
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
fn the_holdback_queue_releases_a_picture_once_the_clock_passes_it() {
    let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
    assert!(buffer.push(0, 4, 0));
    assert!(buffer.push(40, 4, 1));
    assert!(buffer.push(80, 4, 2));
    // Nothing is due before the clock has passed the delay.
    assert!(buffer.take_due(99).is_none());
    // The picture that is due is the one the delay covers.
    assert_eq!(buffer.take_due(100).map(|held| held.payload), Some(0));
    assert_eq!(buffer.take_due(140).map(|held| held.payload), Some(1));
    assert_eq!(buffer.take_due(180).map(|held| held.payload), Some(2));
    assert_eq!(buffer.queued(), 0);
    assert_eq!(buffer.released_frames(), 3);
}

#[test]
fn a_frame_delay_is_converted_with_the_frame_rate() {
    let spec = RenderDelaySpec::frames(3, 30, 1);
    assert_eq!(spec.effective_delay_ms(), 100);
    let ntsc = RenderDelaySpec::frames(3, 30_000, 1_001);
    assert_eq!(ntsc.effective_delay_ms(), 100);
    assert_eq!(
        DelayUnit::parse("frames").expect("a unit"),
        DelayUnit::Frames
    );
    assert_eq!(
        DelayUnit::parse("milliseconds").expect("a unit"),
        DelayUnit::Milliseconds
    );
    assert!(DelayUnit::parse("fortnights").is_err());
}

#[test]
fn the_delay_is_kept_in_the_settings_registry() {
    let data = scratch("render-delay-settings");
    let answer = cli(
        &data,
        json!({"action":"set","delay_ms":120,"unit":"milliseconds"}),
    );
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["delay"]["effective_delay_ms"], json!(120));
    assert_eq!(answer["delay"]["enabled"], json!(true));
    assert_eq!(answer["capture_running"], json!(false));

    // The delay is kept across restarts.
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["effective_delay_ms"], json!(120));
    assert_eq!(answer["default"]["unit"], json!("milliseconds"));

    // A source carries a delay of its own.
    let answer = cli(
        &data,
        json!({"action":"set","source":"camera:0","delay_frames":3,"unit":"frames","frame_rate_num":30,"frame_rate_den":1}),
    );
    assert_eq!(answer["source"], json!("camera:0"));
    assert_eq!(answer["delay"]["effective_delay_ms"], json!(100));
    let answer = cli(&data, json!({"action":"list"}));
    let listed = answer["sources"].as_array().expect("the listed sources");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0]["source"], json!("camera:0"));
    assert_eq!(listed[0]["effective_delay_ms"], json!(100));

    // Clearing the source's delay leaves the default alone.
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
    assert_eq!(answer["default"]["effective_delay_ms"], json!(120));

    // Clearing without a source clears every delay.
    let answer = cli(&data, json!({"action":"clear"}));
    assert_eq!(answer["ok"], json!(true));
    let answer = cli(&data, json!({"action":"status"}));
    assert_eq!(answer["default"]["enabled"], json!(false));

    // The saved document holds the delay, and the registry reads it back.
    let saved = fs::read_to_string(data.join("studio.json")).expect("the settings are saved");
    let document: Value = serde_json::from_str(&saved).expect("the saved settings are JSON");
    assert_eq!(document["overrides"]["render_delay.delay_ms"], json!(120));
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_command_line_takes_the_action_on_its_own() {
    let data = scratch("render-delay-action-form");

    // The action may stand alone, the way every other action-bearing
    // operation on the command line takes it.
    let output = command(&data, &["--render-delay", "status"])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--render-delay status failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value = serde_json::from_slice(&output.stdout).expect("the answer is JSON");
    assert_eq!(answer["ok"], json!(true));
    assert_eq!(answer["action"], json!("status"));

    // The action and a body of fields are taken together as well.
    let output = command(&data, &["--render-delay", "set", r#"{"delay_ms":90}"#])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "--render-delay set failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let answer: Value = serde_json::from_slice(&output.stdout).expect("the answer is JSON");
    assert_eq!(answer["delay"]["effective_delay_ms"], json!(90));

    // The action may also stand in the body, but the two must agree.
    let output = command(&data, &["--render-delay", "status", r#"{"action":"list"}"#])
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "--render-delay status with an action of list unexpectedly succeeded"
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
    let data = scratch("render-delay-strict");
    let fault = cli_failure(&data, json!({"action":"set","delay_ms":120,"nonsense":1}));
    assert!(
        fault.contains("nonsense"),
        "the fault must name the field it refuses: {fault}"
    );
    // The status action reads no delay field, so one is refused there too.
    let fault = cli_failure(&data, json!({"action":"status","delay_ms":120}));
    assert!(
        fault.contains("delay_ms"),
        "the fault must name the field it refuses: {fault}"
    );
    // An unknown action is refused.
    let fault = cli_failure(&data, json!({"action":"dance"}));
    assert!(
        fault.contains("dance"),
        "the fault must name the action it refuses: {fault}"
    );
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_served_operation_carries_a_closed_schema_and_works() {
    let data = scratch("render-delay-served");
    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("render_delay"))
        .expect("the render_delay tool is served");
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
        "delay_ms",
        "delay_frames",
        "unit",
        "enabled",
        "frame_rate_num",
        "frame_rate_den",
    ] {
        assert!(
            properties.contains_key(key),
            "the schema declares {key}: {properties:?}"
        );
    }
    assert_eq!(properties["delay_ms"]["type"], json!("integer"));
    assert_eq!(properties["delay_frames"]["type"], json!("integer"));
    assert_eq!(properties["enabled"]["type"], json!("boolean"));
    assert_eq!(properties["source"]["type"], json!("string"));
    assert_eq!(
        properties["unit"]["enum"],
        json!(["milliseconds", "frames"]),
        "the unit is one of the two the filter reads"
    );

    // The operation works over the wire.
    let answer = server.call(
        "render_delay",
        json!({"action":"set","delay_ms":120,"unit":"milliseconds"}),
    );
    let payload = &answer["structuredContent"];
    assert_eq!(payload["ok"], json!(true), "{answer}");
    assert_eq!(payload["delay"]["effective_delay_ms"], json!(120));

    // A field the schema does not declare is refused.
    let fault = server.fails(
        "render_delay",
        json!({"action":"set","delay_ms":120,"nonsense":1}),
    );
    assert!(
        fault.contains("nonsense"),
        "the served surface must refuse the field: {fault}"
    );

    // A field the chosen action does not read is refused.
    let fault = server.fails("render_delay", json!({"action":"status","delay_ms":120}));
    assert!(
        fault.contains("delay_ms"),
        "the served surface must refuse the field: {fault}"
    );
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn the_saved_sources_document_names_the_delay_of_each_source() {
    let mut specs = BTreeMap::new();
    specs.insert("camera:0".to_owned(), RenderDelaySpec::milliseconds(120));
    specs.insert("screen:0".to_owned(), RenderDelaySpec::frames(3, 30, 1));
    let document = render_delay_filter::sources_to_json(&specs);
    let text = document.to_string();
    let read = render_delay_filter::parse_sources_json(&text).expect("the document reads");
    assert_eq!(read.len(), 2);
    assert_eq!(
        read.get("camera:0").map(|spec| spec.effective_delay_ms()),
        Some(120)
    );
    assert_eq!(
        read.get("screen:0").map(|spec| spec.effective_delay_ms()),
        Some(100)
    );
    // A document the filter cannot read is refused.
    assert!(render_delay_filter::parse_sources_json(r#"{"camera:0":{"delay_ms":-1}}"#).is_err());
    assert!(render_delay_filter::parse_sources_json(r#"{"camera:0":{"unknown":1}}"#).is_err());
    assert!(render_delay_filter::parse_sources_json("not json").is_err());
}

#[test]
fn the_control_carries_the_delay_of_every_source() {
    let mut control = RenderDelayControl::new();
    control.set_default(RenderDelaySpec::milliseconds(80));
    control.set("camera:0", RenderDelaySpec::milliseconds(200));
    assert_eq!(
        control
            .spec("camera:0")
            .map(|spec| spec.effective_delay_ms()),
        Some(200)
    );
    assert_eq!(
        control
            .spec("screen:0")
            .map(|spec| spec.effective_delay_ms()),
        Some(80)
    );
    assert_eq!(
        control
            .own_spec("screen:0")
            .map(|spec| spec.effective_delay_ms()),
        None
    );
}

#[test]
fn render_delay_cli_and_mcp_enforce_memory_budget_modes_and_preserve_yolo_uncapped() {
    let data = scratch("render-delay-budget-cli");

    // Configure a tight 16 MiB Standard ceiling (~1 frame at 1920x1080 BGRA = 8.3 MiB).
    let set_ceiling = command(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=16777216"],
    )
    .output()
    .expect("settings-set runs");
    assert!(
        set_ceiling.status.success(),
        "settings-set ceiling failed: {}",
        String::from_utf8_lossy(&set_ceiling.stderr)
    );

    // 30 ms at 30 fps = 1 frame (~8.3 MiB <= 16 MiB) succeeds in Standard mode.
    let ok = cli(
        &data,
        json!({"action":"set","delay_ms":30,"unit":"milliseconds"}),
    );
    assert_eq!(ok["ok"], json!(true));
    assert_eq!(ok["delay"]["effective_delay_ms"], json!(30));
    assert_eq!(ok["memory_budget"]["mode"], json!("Standard"));

    // 500 ms at 30 fps = 15 frames (~124 MiB > 16 MiB) is refused truthfully in
    // Standard mode and leaves the saved 30 ms delay and --memory-budget intact.
    let fault = cli_failure(
        &data,
        json!({"action":"set","delay_ms":500,"unit":"milliseconds"}),
    );
    assert!(
        fault.contains("Standard") && fault.contains("ceiling"),
        "expected truthful Standard budget refusal, got: {fault}"
    );
    let after_refusal = cli(&data, json!({"action":"status"}));
    assert_eq!(after_refusal["default"]["effective_delay_ms"], json!(30));

    let budget_status = command(&data, &["--memory-budget", "status"])
        .output()
        .expect("memory-budget status runs");
    assert!(
        budget_status.status.success(),
        "unrelated memory-budget status must remain available: {}",
        String::from_utf8_lossy(&budget_status.stderr)
    );

    // YOLO mode lifts software caps so the same 500 ms delay succeeds.
    let yolo_out = command(
        &data,
        &[
            "--yolo",
            "--render-delay",
            "set",
            r#"{"delay_ms":500,"unit":"milliseconds"}"#,
        ],
    )
    .output()
    .expect("yolo render-delay runs");
    assert!(
        yolo_out.status.success(),
        "--yolo --render-delay set failed: {}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_out.stdout).expect("yolo output parses");
    assert_eq!(yolo_json["ok"], json!(true));
    assert_eq!(yolo_json["delay"]["effective_delay_ms"], json!(500));
    assert_eq!(yolo_json["memory_budget"]["mode"], json!("YOLO"));

    // MCP server also enforces Standard budget on over-budget render_delay set
    // while keeping unrelated tools healthy.
    let server = Server::start(&data);
    let _ = server.handshake();
    let mcp_fault = server.fails(
        "render_delay",
        json!({"action":"set","delay_ms":500,"unit":"milliseconds"}),
    );
    assert!(
        mcp_fault.contains("Standard") && mcp_fault.contains("ceiling"),
        "MCP render_delay set must enforce Standard ceiling: {mcp_fault}"
    );
    let mcp_status = server.call("render_delay", json!({"action":"status"}));
    assert_eq!(mcp_status["structuredContent"]["ok"], json!(true));

    let _ = fs::remove_dir_all(&data);
}
