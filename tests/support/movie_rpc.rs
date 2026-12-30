use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");
pub struct ChildGuard(pub Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The serve bridge only answers peers once MCP is enabled in the settings.
pub fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(data_dir.join("settings"), rows.join("\n")).expect("the settings write");
}

/// Start `--serve` on a free port with an isolated data directory and return
/// the child guard, the port and the pairing key.
pub fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .env("DISC_LIBRARY_DISABLE_ACCELERATORS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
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
    let key = fs::read_to_string(data_dir.join("server.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}

pub fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    rpc_reply(port, key, method, params)["result"].clone()
}

/// Call one JSON-RPC method and return the whole reply, so a refusal can
/// be read from the error member.
pub fn rpc_reply(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("the reply reads");
    serde_json::from_str(
        response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("bad RPC reply: {response}"))
            .1,
    )
    .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"))
}

/// Call one operation over the RPC and return its structured content.
pub fn tool_call(port: u16, key: &str, name: &str, arguments: Value) -> Value {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(
        result["isError"],
        json!(false),
        "the tool call for {name} failed: {result}"
    );
    result["structuredContent"].clone()
}
