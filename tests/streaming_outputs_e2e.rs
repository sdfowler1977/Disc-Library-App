//! End-to-end coverage for multi-destination live streaming outputs: the
//! command line drives the whole loop over the persisted state, the served
//! RPC surface and the studio client drive the same state through the same
//! operation, the stream key never leaves the machine in a reply, and the
//! operations widget carries the contract the operation and the panel share.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// A scratch directory under `target/`, removed and made again per test.
struct Scratch(PathBuf);

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &'static str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
        let dir = root.join(format!("streaming-outputs-e2e-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is made");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data directory is made");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    // The product reads its data directory from the environment, and a
    // variable left over from the shell must not redirect it.
    command.env_remove("DISC_LIBRARY_DATA");
    command.env_remove("DISC_LIVE_HOME");
    command.env_remove("DISC_NODE_HOME");
    command.env_remove("DISC_CLIENT_HOME");
    command.env_remove("XDG_CONFIG_HOME");
    command.env_remove("XDG_DATA_HOME");
    command.env_remove("HOME");
    command.env("DISC_LIBRARY_DATA", data);
    command
}

/// Run one operation over the command line and parse the reply.
fn cli_ok(data: &Path, request: Value) -> Value {
    let output = command(data)
        .args(["--streaming-outputs", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the command line refused a request the operation carries: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "the reply parses: {e}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// Run one operation over the command line and read the refusal.
fn cli_err(data: &Path, request: Value) -> String {
    let output = command(data)
        .args(["--streaming-outputs", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the command line accepted a request the operation must refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn read_exact<R: Read>(reader: &mut R, len: usize) -> Vec<u8> {
    let mut out = vec![0_u8; len];
    reader.read_exact(&mut out).expect("the whole body arrives");
    out
}

fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server listens");
    stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("the request is written");
    let _ = body.as_bytes();
    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).expect("the status line arrives");
    let mut length = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("a header line arrives");
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok();
            }
        }
    }
    let bytes = read_exact(&mut reader, length.unwrap_or(0));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("the reply parses: {e}"))
}

/// The running product, reached the way the MCP client reaches it.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let response = post(self.port, &self.key, body);
        response["result"].clone()
    }

    fn tools(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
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

fn server(data: &Path) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let mut child = command(data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product serves");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout.read_line(&mut line).expect("the server announces its address");
    let address = line.trim().to_string();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "the server did not serve on loopback: {address:?}"
    );
    let key = fs::read_to_string(data.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the bearer key is written: {e}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

/// Seed the settings so the served product opens its MCP door: `mcp` is line
/// index 9 of the settings document and must read true before `--serve`
/// starts listening.
fn seed_settings(data: &Path) {
    fs::create_dir_all(data).unwrap();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
}

const ACTIONS: [&str; 10] = [
    "add",
    "remove",
    "list",
    "status",
    "fanout",
    "rate_step",
    "reconnect",
    "record_template",
    "vcam",
    "hotkey",
];

/// The fields each action reads, as the operation carries them. The union of
/// these lists is exactly what the operations widget declares.
const ACTION_FIELDS: [&[&str]; 10] = [
    &[
        "id",
        "name",
        "url",
        "protocol",
        "stream_key",
        "enabled",
        "bitrate_kbps",
        "width",
        "height",
        "frame_rate",
    ],
    &["id", "name"],
    &[],
    &["id"],
    &["targets", "frames"],
    &["direction", "rung", "rtt_ms", "packet_loss_percent", "send_buffer_percent"],
    &["id", "outcome", "now_ms"],
    &[
        "name",
        "pattern",
        "remove",
        "render",
        "date",
        "time",
        "scene_name",
        "profile",
        "title",
        "ext",
    ],
    &[
        "width",
        "height",
        "frame_rate",
        "buffer_frames",
        "preferred_format",
        "supported_formats",
        "publish",
    ],
    &["chord", "binding", "focus", "remove", "trigger"],
];

/// The command line drives the whole loop: destinations are added, carried,
/// stepped, reconnected, templated, handed a camera and bound to keys, and
/// every reply keeps the stream key to itself while the state persists.
#[test]
fn cli_drives_the_whole_streaming_loop_and_keeps_the_key_out_of_every_reply() {
    let scratch = Scratch::new("cli-loop");
    let data = scratch.data();
    let key = "sk_live_9f3a7c1e5b";

    // The empty surface lists nothing.
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["action"], json!("list"));
    assert_eq!(listing["count"], json!(0));
    assert_eq!(listing["targets"], json!([]));

    // The first destination is added; the reply masks the key it was given.
    let added = cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "main",
            "name": "main",
            "url": "rtmp://live.example.org/live",
            "stream_key": key
        }),
    );
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["target"]["id"], json!("main"));
    assert_eq!(added["target"]["name"], json!("main"));
    assert_eq!(added["target"]["protocol"], json!("rtmp"));
    assert_eq!(added["target"]["stream_key"], json!("[redacted]"));
    assert_eq!(added["target"]["has_stream_key"], json!(true));
    assert_eq!(added["target"]["state"], json!("disconnected"));
    assert_eq!(added["count"], json!(1));
    let added_text = added.to_string();
    assert!(
        !added_text.contains(key),
        "the add reply leaks the stream key: {added_text}"
    );

    // The two-argument form of the command line is the same call.
    let output = command(&data)
        .args([
            "--streaming-outputs",
            "add",
            &json!({
                "id": "backup",
                "name": "backup",
                "url": "srt://backup.example.org:9000",
                "stream_key": "sk_backup_2d8e"
            })
            .to_string(),
        ])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the two-argument form fails: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let second: Value = serde_json::from_slice(&output.stdout).expect("the reply parses");
    assert_eq!(second["action"], json!("add"));
    assert_eq!(second["target"]["id"], json!("backup"));
    assert_eq!(second["count"], json!(2));
    assert!(!output_to_string(&output.stdout).contains("sk_backup_2d8e"));

    // The state is persisted with the key held inside the studio document.
    let studio = fs::read_to_string(data.join("studio.json")).expect("the state persists");
    assert!(
        studio.contains(key),
        "the persisted state carries the stream key: {studio}"
    );

    // A second process reads the same destinations back.
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["count"], json!(2));
    let ids: Vec<String> = listing["targets"]
        .as_array()
        .expect("the targets are a list")
        .iter()
        .map(|target| target["id"].as_str().expect("the id is text").to_string())
        .collect();
    assert_eq!(ids, vec!["main".to_string(), "backup".to_string()]);
    for target in listing["targets"].as_array().expect("the targets are a list") {
        assert_eq!(target["stream_key"], json!("[redacted]"));
        assert_eq!(target["has_stream_key"], json!(true));
    }
    let listing_text = listing.to_string();
    assert!(
        !listing_text.contains(key) && !listing_text.contains("sk_backup_2d8e"),
        "the listing leaks a stream key: {listing_text}"
    );

    // The status surface reports the ladder, the reconnect policy and the
    // camera, and names every destination it holds.
    let status = cli_ok(&data, json!({"action": "status"}));
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["count"], json!(2));
    assert_eq!(status["live_count"], json!(0));
    assert!(status["vcam"].is_object());
    assert!(status["ladder"].is_object());
    assert!(status["reconnect"].is_object());
    assert!(status["fanout"].is_object());
    assert_eq!(status["ladder"]["rungs"], json!([1000, 2000, 4000, 8000]));
    assert_eq!(status["ladder"]["rung"], json!(1));
    // The reconnect policy holds the program's own defaults: back off from
    // one second, double each time, and never give up on the destination.
    assert_eq!(status["reconnect"]["max_attempts"], json!(null));
    assert_eq!(status["reconnect"]["initial_delay_ms"], json!(1000));
    assert_eq!(status["reconnect"]["growth"], json!(2.0));
    assert!(!status.to_string().contains(key));

    // The single-destination status names the one destination.
    let one = cli_ok(&data, json!({"action": "status", "id": "main"}));
    assert_eq!(one["target"]["id"], json!("main"));
    assert_eq!(one["count"], json!(2));

    // The fan-out publishes pictures to the destination named, and the
    // counters it reports are the ones the destination received.
    let frame_bytes = 1920 * 1080 * 3 / 2; // one I420 frame at 1920x1080
    let fanout = cli_ok(
        &data,
        json!({"action": "fanout", "targets": ["main"], "frames": 3}),
    );
    assert_eq!(fanout["action"], json!("fanout"));
    assert_eq!(fanout["frames"], json!(3));
    assert_eq!(fanout["published"], json!(3));
    assert_eq!(fanout["coverage_percent"], json!(100.0));
    assert_eq!(fanout["frames_published"], json!(3));
    assert_eq!(fanout["refused"], json!([]));
    assert_eq!(fanout["targets"][0]["id"], json!("main"));
    assert_eq!(fanout["targets"][0]["state"], json!("live"));
    assert_eq!(fanout["targets"][0]["frames_sent"], json!(3));
    assert_eq!(fanout["targets"][0]["bytes_sent"], json!(3 * frame_bytes));
    assert_eq!(fanout["bytes"], json!(3 * frame_bytes));
    assert!(!fanout.to_string().contains(key));

    // The rate steps down the ladder under a congested reading and back up
    // once the network reads as clear.
    let down = cli_ok(&data, json!({"action": "rate_step", "direction": "down"}));
    assert_eq!(down["previous_rung"], json!(1));
    assert_eq!(down["previous_bitrate_kbps"], json!(2000));
    assert_eq!(down["rung"], json!(0));
    assert_eq!(down["bitrate_kbps"], json!(1000));
    assert_eq!(down["decision"]["decision"], json!("stepped_down"));
    assert_eq!(down["decision"]["from_kbps"], json!(2000));
    assert_eq!(down["decision"]["to_kbps"], json!(1000));

    let up = cli_ok(&data, json!({"action": "rate_step", "direction": "up"}));
    assert_eq!(up["previous_rung"], json!(0));
    assert_eq!(up["rung"], json!(1));
    assert_eq!(up["bitrate_kbps"], json!(2000));
    assert_eq!(up["decision"]["decision"], json!("stepped_up"));

    // An explicit rung rebuilds the controller at that rung.
    let pinned = cli_ok(&data, json!({"action": "rate_step", "rung": 3}));
    assert_eq!(pinned["rung"], json!(3));
    assert_eq!(pinned["bitrate_kbps"], json!(8000));

    // A dropped connection waits longer after every try, and the wait it
    // reports is the one the policy holds.
    let failed = cli_ok(
        &data,
        json!({"action": "reconnect", "id": "main", "outcome": "failure", "now_ms": 5000}),
    );
    assert_eq!(failed["id"], json!("main"));
    assert_eq!(failed["outcome"], json!("failure"));
    assert_eq!(failed["state"], json!("reconnecting"));
    assert_eq!(failed["attempts"], json!(1));
    assert_eq!(failed["given_up"], json!(false));
    let delay = failed["delay_ms"].as_u64().expect("the wait is reported");
    assert!(
        (801..=1000).contains(&delay),
        "the first wait sits outside the jittered share of one second: {delay}"
    );
    let at = failed["at_ms"].as_u64().expect("the retry time is reported");
    assert_eq!(at, 5000 + delay);

    let recovered = cli_ok(&data, json!({"action": "reconnect", "id": "main", "outcome": "success"}));
    assert_eq!(recovered["state"], json!("live"));
    assert_eq!(recovered["attempts"], json!(0));

    // The recording template is held, and it renders the name the request
    // asks for.
    let saved = cli_ok(
        &data,
        json!({"action": "record_template", "name": "show", "pattern": "{date}_{scene}_{profile}.{ext}"}),
    );
    assert_eq!(saved["template"]["name"], json!("show"));
    assert_eq!(saved["template"]["pattern"], json!("{date}_{scene}_{profile}.{ext}"));
    assert_eq!(saved["tokens"], json!(["date", "time", "scene", "profile", "title", "ext"]));
    assert_eq!(saved["count"], json!(1));

    let rendered = cli_ok(
        &data,
        json!({
            "action": "record_template",
            "name": "show",
            "render": true,
            "date": "2026-12-21",
            "scene_name": "launch",
            "profile": "1080p",
            "ext": "mp4"
        }),
    );
    assert_eq!(rendered["rendered"], json!("2026-12-21_launch_1080p.mp4"));

    // The camera is configured and handed a picture.
    let camera = cli_ok(
        &data,
        json!({"action": "vcam", "width": 1280, "height": 720, "frame_rate": 25, "publish": true}),
    );
    assert_eq!(camera["action"], json!("vcam"));
    assert_eq!(camera["published"], json!(true));
    assert_eq!(camera["accepted"], json!(true));
    assert_eq!(camera["overwrote"], json!(false));
    assert_eq!(camera["dropped_frames"], json!(0));
    assert_eq!(camera["vcam"]["width"], json!(1280));
    assert_eq!(camera["vcam"]["height"], json!(720));
    assert_eq!(camera["vcam"]["frame_rate"], json!(25));
    assert_eq!(camera["vcam"]["preferred_format"], json!("i420"));
    assert_eq!(camera["vcam"]["published"], json!(true));

    // The key is bound, listed, pressed and released.
    let bound = cli_ok(
        &data,
        json!({"action": "hotkey", "chord": "F13", "binding": "toggle-record"}),
    );
    assert_eq!(bound["bound"]["chord"], json!("f13"));
    assert_eq!(bound["bound"]["binding"], json!("toggle-record"));
    assert_eq!(bound["bound"]["focus"], json!("always"));
    assert_eq!(bound["count"], json!(1));
    assert_eq!(bound["conflicts"], json!([]));

    let listed = cli_ok(&data, json!({"action": "hotkey"}));
    assert_eq!(listed["count"], json!(1));
    assert_eq!(listed["bindings"][0]["chord"], json!("f13"));

    let triggered = cli_ok(
        &data,
        json!({"action": "hotkey", "chord": "F13", "trigger": true}),
    );
    assert_eq!(triggered["triggered"], json!(true));
    assert_eq!(triggered["chord"], json!("f13"));
    assert_eq!(triggered["acted"], json!(true));

    let unbound = cli_ok(&data, json!({"action": "hotkey", "chord": "F13", "remove": true}));
    assert_eq!(unbound["removed"]["chord"], json!("f13"));
    assert_eq!(unbound["count"], json!(0));

    // A destination is released, and the count follows.
    let removed = cli_ok(&data, json!({"action": "remove", "name": "backup"}));
    assert_eq!(removed["removed"]["id"], json!("backup"));
    assert_eq!(removed["count"], json!(1));

    // A field the action does not read is refused before the action runs.
    let unknown = cli_err(
        &data,
        json!({"action": "add", "name": "third", "url": "rtmp://x/live", "bogus": 1}),
    );
    assert!(
        unknown.contains("does not read the field(s) 'bogus'"),
        "the unknown field is refused: {unknown}"
    );

    // An unknown action is refused.
    let teleport = cli_err(&data, json!({"action": "teleport"}));
    assert!(teleport.contains("'teleport' is not known"), "{teleport}");

    // A destination the program cannot connect to is refused.
    let broken = cli_err(&data, json!({"action": "add", "name": "third", "url": "gopher://nope"}));
    assert!(broken.contains("unknown transport"), "{broken}");

    // A destination that is not held is refused.
    let nobody = cli_err(&data, json!({"action": "fanout", "targets": ["nobody"]}));
    assert!(
        nobody.contains("no destination named 'nobody' is held"),
        "{nobody}"
    );

    // The refused calls left the state as it was.
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["count"], json!(1));
    assert_eq!(listing["targets"][0]["id"], json!("main"));
}

fn output_to_string(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

/// The served surface and the studio client drive the same state the command
/// line drives, through one operation over one persisted document.
#[test]
fn the_served_surface_and_the_studio_client_drive_the_same_state() {
    let scratch = Scratch::new("served");
    let data = scratch.data();
    seed_settings(&data);
    let server = server(&data);
    let port = server.port;

    // The served catalogue offers the operation with its ten actions, and
    // the key field is marked write-only in the served schema.
    let tools = server.tools();
    let operation = tools["tools"]
        .as_array()
        .expect("the catalogue is a list")
        .iter()
        .find(|tool| tool["name"] == "streaming_outputs")
        .expect("streaming_outputs is served");
    let schema = &operation["inputSchema"];
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum is a list");
    assert_eq!(actions.len(), ACTIONS.len());
    for (position, action) in ACTIONS.iter().enumerate() {
        assert_eq!(
            actions[position],
            json!(action),
            "the served action enum drifted from the operation"
        );
    }
    assert_eq!(schema["properties"]["stream_key"]["type"], json!("string"));
    assert_eq!(schema["properties"]["stream_key"]["writeOnly"], json!(true));

    // A destination added by the command line is visible to the server.
    let added = cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "main",
            "name": "main",
            "url": "rtmp://live.example.org/live",
            "stream_key": "sk_served_71ab"
        }),
    );
    assert_eq!(added["count"], json!(1));
    let listed = server.call("streaming_outputs", json!({"action": "list"}));
    assert_eq!(listed["action"], json!("list"));
    assert_eq!(listed["count"], json!(1));
    assert_eq!(listed["targets"][0]["id"], json!("main"));
    assert_eq!(listed["targets"][0]["stream_key"], json!("[redacted]"));
    assert!(!listed.to_string().contains("sk_served_71ab"));

    // The wrapped input form carries the same request.
    let second = server.call(
        "streaming_outputs",
        json!({"input": {
            "action": "add",
            "id": "backup",
            "name": "backup",
            "url": "srt://backup.example.org:9000",
            "stream_key": "sk_served_backup"
        }}),
    );
    assert_eq!(second["action"], json!("add"));
    assert_eq!(second["count"], json!(2));
    assert!(!second.to_string().contains("sk_served_backup"));

    // A destination added by the server is visible to the command line.
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["count"], json!(2));

    // A field the action does not read is refused on the served surface, in
    // both argument shapes.
    let refused_text = server.fails(
        "streaming_outputs",
        json!({"action": "add", "name": "third", "url": "rtmp://x/live", "bogus": 1}),
    );
    assert!(
        refused_text.contains("does not read the field(s) 'bogus'"),
        "{refused_text}"
    );
    let refused_wrapped_text = server.fails(
        "streaming_outputs",
        json!({"input": {"action": "list", "bogus": 1}}),
    );
    assert!(
        refused_wrapped_text.contains("does not read the field(s) 'bogus'"),
        "{refused_wrapped_text}"
    );

    // The studio client drives the same operation over the same server.
    let connection = data.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{}\n", server.key)).expect("the connection is written");
    let studio = command(&data)
        .args([
            "--studio",
            connection.to_str().expect("the path is text"),
            "streaming_outputs",
            r#"{"action":"status"}"#,
        ])
        .output()
        .expect("the studio client runs");
    assert!(
        studio.status.success(),
        "the studio client failed: {}",
        String::from_utf8_lossy(&studio.stderr)
    );
    let status: Value = serde_json::from_slice(&studio.stdout).expect("the studio reply parses");
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["count"], json!(2));
    assert!(!studio_to_string(&studio.stdout).contains("sk_served_71ab"));

    // The server gives the destinations back to the command line.
    for id in ["main", "backup"] {
        let removed = server.call("streaming_outputs", json!({"action": "remove", "id": id}));
        assert_eq!(removed["removed"]["id"], json!(id), "{removed}");
    }
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["count"], json!(0));
}

fn studio_to_string(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

/// The canonical digest of the declaration: the whole document minus the
/// digest field, serialized with object keys sorted, hashed as SHA-256.
fn canonical_digest(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut document: Value = serde_json::from_str(text).expect("the declaration parses");
    if let Value::Object(map) = &mut document {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&document).expect("the document serializes");
    let digest = Sha256::digest(canonical.as_bytes());
    format!(
        "sha256:{}",
        digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
    )
}

/// The operations widget carries the contract the operation and the panel
/// share: the same ten actions in the same order, exactly the fields the
/// operation reads and nothing else, the key marked secret, and a digest
/// that covers the whole declaration.
#[test]
fn the_operations_widget_carries_the_streaming_contract() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(source).expect("the operations declaration parses");
    let control = document["controls"]["streaming_outputs"]
        .as_object()
        .expect("the declaration carries the streaming_outputs control");

    // The panel offers exactly the actions the operation carries, in order.
    let actions = control["actions"]
        .as_array()
        .expect("the control carries its actions");
    assert_eq!(actions.len(), ACTIONS.len());
    for (position, action) in ACTIONS.iter().enumerate() {
        assert_eq!(
            actions[position],
            json!(action),
            "the panel action {position} drifted from the operation"
        );
    }

    // Every field the operation reads is declared, and every declared field
    // is one the operation reads.
    let declared: Vec<String> = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .map(|field| {
            field
                .as_str()
                .expect("the field is text")
                .split(':')
                .next()
                .expect("the field carries a name")
                .to_string()
        })
        .collect();
    let mut expected: Vec<&str> = Vec::new();
    for fields in ACTION_FIELDS {
        for field in fields {
            if !expected.contains(field) {
                expected.push(field);
            }
        }
    }
    expected.sort();
    let mut sorted_declared = declared.clone();
    sorted_declared.sort();
    sorted_declared.dedup();
    assert_eq!(
        sorted_declared, expected,
        "the declared fields drifted from the operation's fields"
    );

    // The key is a secret, the destination rows carry an id, the camera
    // layouts carry a format, and the scene field is named the way the
    // operation stores it.
    let fields = control["fields"].as_array().expect("the control carries its fields");
    assert!(
        fields.contains(&json!("stream_key:secret")),
        "the stream key is declared secret"
    );
    assert!(
        fields.contains(&json!("targets:list:id.text")),
        "the fan-out rows carry an id"
    );
    assert!(
        fields.contains(&json!("supported_formats:list:format.text")),
        "the camera layouts carry a format"
    );
    assert!(
        fields.contains(&json!("scene_name:text")),
        "the scene field is named the way the operation stores it"
    );
    assert!(
        !fields
            .iter()
            .any(|field| field.as_str().expect("the field is text") == "scene:text"),
        "the bare scene name collides with the panel's special casing"
    );

    // The declaration's digest covers the whole document.
    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries a digest");
    assert_eq!(canonical_digest(source), stored, "the declaration digest is stale");
}