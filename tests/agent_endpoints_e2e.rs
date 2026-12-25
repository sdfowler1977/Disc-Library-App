//! End-to-end tests for the three interoperability endpoints the serve
//! surface carries: MCP, ACP and A2A.
//!
//! Every test drives the real relocated binary over real HTTP with an
//! isolated data directory. Nothing is mocked or faked: the routes, the
//! schema validation, the structured operation path and the scoped refusal
//! of a switched-off endpoint are the product's own, on the real host.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory inside the project work tree, per the standing
/// rule that all scratch stays under `bloat/`.
fn scratch_dir(tag: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("agent-endpoints-e2e");
    std::fs::create_dir_all(&root).expect("the scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let dir = root.join(format!("{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Write a settings file with the sixteen positional rows the configuration
/// parser consumes, then the advanced endpoint switches. Row 9 is the MCP
/// endpoint; ACP and A2A travel as `adv.serve_acp` and `adv.serve_a2a`.
fn write_settings(data_dir: &Path, on: [bool; 3]) {
    let mut rows = [""; 16];
    rows[9] = if on[0] { "true" } else { "false" };
    let mut text = rows.join("\n");
    if on[1] {
        text.push_str("\nadv.serve_acp=true");
    }
    if on[2] {
        text.push_str("\nadv.serve_a2a=true");
    }
    std::fs::write(data_dir.join("settings"), text).expect("the settings write");
}

/// Copy the compiled binary into a fresh directory that holds no design/
/// tree, write the settings, and start `--serve` on a free port.
fn start_relocated_serve(tag: &str, on: [bool; 3]) -> (TempDir, ChildGuard, u16, String) {
    let reloc = TempDir(scratch_dir(tag));
    let data_dir = reloc.0.join("data");
    std::fs::create_dir_all(&data_dir).expect("the data dir creates");
    let copied_bin = reloc.0.join("disc-library");
    std::fs::copy(BIN, &copied_bin).expect("copy binary to temp dir");
    assert!(
        !reloc.0.join("design").exists(),
        "relocated directory must hold no design/ tree"
    );
    write_settings(&data_dir, on);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(&copied_bin)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", &data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = std::fs::read_to_string(data_dir.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (reloc, child, port, key.trim().to_owned())
}

/// One JSON-RPC request to one endpoint over a fresh connection.
fn post(port: u16, key: &str, path: &str, body: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    response
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("bad reply for {path}: {response}"))
        .1
        .to_owned()
}

fn rpc(port: u16, key: &str, path: &str, call: Value) -> Value {
    serde_json::from_str(&post(port, key, path, &call.to_string()))
        .unwrap_or_else(|e| panic!("bad reply for {path}: {e}"))
}

fn call(port: u16, key: &str, path: &str, method: &str, params: Value) -> Value {
    rpc(port, key, path, json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
}

#[test]
fn relocated_binary_serves_mcp_acp_and_a2a_together() {
    let (_reloc, _serve, port, key) = start_relocated_serve("all-three", [true, true, true]);
    let ping = call(port, &key, "/mcp", "ping", json!({}));
    assert_eq!(ping["result"], json!({}));
    let hello = call(
        port,
        &key,
        "/acp",
        "initialize",
        json!({"protocolVersion": "1", "clientInfo": {"name": "harness", "version": "1"}}),
    );
    assert_eq!(hello["result"]["protocolVersion"], "1");
    assert_eq!(hello["result"]["serverInfo"]["name"], "disc-library");
    let session = call(port, &key, "/acp", "session/new", json!({"cwd": "/tmp"}));
    let id = session["result"]["sessionId"]
        .as_str()
        .unwrap_or_else(|| panic!("the session carries an id: {session}"))
        .to_owned();
    let prompt = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "{\"operation\": \"get_capabilities\"}"}]}),
    );
    assert_eq!(prompt["result"]["stopReason"], "end_turn");
    let answer: Value = serde_json::from_str(
        prompt["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("the answer carries text: {prompt}")),
    )
    .expect("the answer parses");
    assert_eq!(answer["server"], "disc-library");
    let closed = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "describe the disc"}]}),
    );
    assert_eq!(
        closed["error"]["code"], -32603,
        "the AI path refuses in its own scope: {closed}"
    );
    let task = call(
        port,
        &key,
        "/a2a",
        "message/send",
        json!({"message": {"role": "user", "messageId": "m-1", "parts": [{"kind": "text", "text": "{\"operation\": \"get_capabilities\"}"}]}}),
    );
    assert_eq!(task["result"]["kind"], "task");
    assert_eq!(task["result"]["status"]["state"], "completed");
    let text = task["result"]["artifacts"][0]["parts"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("the artifact carries text: {task}"));
    let answer: Value = serde_json::from_str(text).expect("the artifact parses");
    assert_eq!(answer["server"], "disc-library");
}

#[test]
fn a_switched_off_endpoint_refuses_only_its_own_route() {
    let (_reloc, _serve, port, key) = start_relocated_serve("mcp-only", [true, false, false]);
    let ping = call(port, &key, "/mcp", "ping", json!({}));
    assert_eq!(ping["result"], json!({}));
    let acp_off = call(port, &key, "/acp", "initialize", json!({"protocolVersion": "1"}));
    assert_eq!(acp_off["error"]["code"], -32601);
    assert_eq!(
        acp_off["error"]["message"],
        json!("The ACP endpoint is switched off")
    );
    let a2a_off = call(
        port,
        &key,
        "/a2a",
        "message/send",
        json!({"message": {"role": "user", "messageId": "m-1", "parts": [{"kind": "text", "text": "x"}]}}),
    );
    assert_eq!(a2a_off["error"]["code"], -32601);
    assert_eq!(
        a2a_off["error"]["message"],
        json!("The A2A endpoint is switched off")
    );
}

#[test]
fn serve_refuses_to_start_when_every_endpoint_is_off() {
    let data = TempDir(scratch_dir("all-off"));
    let data_dir = data.0.join("data");
    std::fs::create_dir_all(&data_dir).expect("the data dir creates");
    write_settings(&data_dir, [false, false, false]);
    let copied_bin = data.0.join("disc-library");
    std::fs::copy(BIN, &copied_bin).expect("copy binary to temp dir");
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let output = Command::new(&copied_bin)
        .args(["--serve", &port.to_string()])
        .env("DISC_LIBRARY_DATA", &data_dir)
        .output()
        .expect("spawn --serve");
    assert!(
        !output.status.success(),
        "--serve should refuse every endpoint off"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Enable MCP, ACP or A2A in Connections first"),
        "the refusal names the fix: {stderr}"
    );
}