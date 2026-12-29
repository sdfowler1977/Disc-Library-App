//!
//! End-to-end checks for the WHEP studio viewer endpoint.
//!
//! The endpoint is driven three ways:
//! - the command line (`--whep-studio`), which starts the endpoint, reports
//!   its state and refuses fields the operation does not accept;
//! - the MCP `--serve` surface, whose tool schema is strict and whose started
//!   endpoint answers a publisher offer with an SDP answer;
//! - the shipped operations widget declaration, whose digest and control
//!   fields describe the same operation.

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime},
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

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// A command that runs a binary copied away from the source tree, from a
/// working directory that holds nothing of the product.
fn relocated(binary: &Path, dir: &Path, cwd: &Path) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(cwd);
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn run_cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let (ok, stdout, stderr) = run_cli(dir, args);
    assert!(ok, "{args:?} failed: {stderr}");
    serde_json::from_str(&stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}\n{stdout}"))
}

/// A publisher offer in the shape a WHIP client sends.
fn publisher_offer() -> String {
    "v=0\r\n\
     o=- 1 2 IN IP4 127.0.0.1\r\n\
     s=-\r\n\
     t=0 0\r\n\
     a=group:BUNDLE 0\r\n\
     m=video 40000 UDP/TLS/RTP/SAVPF 96\r\n\
     c=IN IP4 127.0.0.1\r\n\
     a=ice-ufrag:pubufr\r\n\
     a=ice-pwd:publisherpassword1234\r\n\
     a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n\
     a=setup:actpass\r\n\
     a=mid:0\r\n\
     a=sendonly\r\n\
     a=rtcp-mux\r\n\
     a=rtpmap:96 H264/90000\r\n\
     a=candidate:1 1 udp 2122260223 127.0.0.1 40000 typ host\r\n"
        .to_string()
}

/// POST a publisher offer and read the whole HTTP answer.
fn post_offer(port: u16, resource: &str, offer: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let request = format!(
        "POST /whep/{resource} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{offer}",
        offer.len()
    );
    stream.write_all(request.as_bytes()).expect("the request is sent");
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    String::from_utf8_lossy(&raw).into_owned()
}

/// A free TCP port on the loopback interface.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

/// Enable the MCP surface in the saved settings of a data directory.
fn seed_settings(data: &Path) {
    let mut lines = vec!["0".to_string(); 16];
    lines[9] = "true".to_string();
    let text = lines.join("\n") + "\n";
    fs::write(data.join("settings"), text).unwrap();
}

struct Serve {
    child: Child,
    address: String,
    key: String,
}

impl Serve {
    fn start(data: PathBuf) -> Self {
        Serve::start_with(process(&data), data)
    }

    /// Start the MCP surface from the given command line.
    fn start_with(mut command: Command, data: PathBuf) -> Self {
        seed_settings(&data);
        command.env("DISC_LIBRARY_DATA", &data);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = command
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let address = loop {
            line.clear();
            let read = reader.read_line(&mut line).unwrap();
            if read > 0 && line.contains("127.0.0.1") {
                break line
                    .split_whitespace()
                    .find(|part| part.contains("127.0.0.1"))
                    .unwrap()
                    .to_string();
            }
            assert!(Instant::now() < deadline, "server did not announce its address");
            std::thread::sleep(Duration::from_millis(20));
        };
        let key_path = data.join("harness-v2.key");
        let deadline = Instant::now() + Duration::from_secs(10);
        let key = loop {
            if let Ok(key) = fs::read_to_string(&key_path) {
                if !key.trim().is_empty() {
                    break key.trim().to_string();
                }
            }
            assert!(Instant::now() < deadline, "server did not write its bearer key");
            std::thread::sleep(Duration::from_millis(20));
        };
        let address = address.trim_end_matches("/mcp").trim_end_matches('/').to_string();
        Serve {
            child,
            address,
            key,
        }
    }

    fn post(&self, body: &Value) -> (u16, Vec<u8>) {
        let host = self
            .address
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.key,
            payload.len()
        );
        let mut stream = TcpStream::connect(host).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("an HTTP response has headers");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, raw[split + 4..].to_vec())
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
        let (status, bytes) = self.post(&body);
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        serde_json::from_slice(&bytes).unwrap()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(reply.get("error").is_none(), "transport error for {name}: {reply}");
        reply["result"].clone()
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], json!(false), "{name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn whep_studio_command_line_starts_the_endpoint_and_refuses_unknown_fields() {
    let data = scratch("whep-cli");

    let receipt = cli(
        &data,
        &[
            "--whep-studio",
            "start",
            r#"{"name":"cam1","bind":"127.0.0.1","http_port":0}"#,
        ],
    );
    assert_eq!(receipt["endpoint"], "cam1");
    assert_eq!(receipt["state"], "listening");
    assert!(
        receipt["http_port"].as_u64().unwrap_or(0) > 0,
        "the endpoint reports its signaling port: {receipt}"
    );
    assert!(
        !receipt["fingerprint"].as_str().unwrap_or_default().is_empty(),
        "the endpoint publishes its certificate fingerprint: {receipt}"
    );
    assert_eq!(receipt["resource_mode"], "standard");

    // The endpoint lives in the process that started it, so a fresh command
    // line reports that no endpoint is running.
    let status = cli(&data, &["--whep-studio", "status"]);
    assert_eq!(status["state"], "absent");
    assert_eq!(status["sessions"], json!([]));

    // The strict field list refuses anything the operation does not accept.
    let (ok, _, stderr) = run_cli(
        &data,
        &["--whep-studio", "start", r#"{"name":"cam1","unknown_field":1}"#],
    );
    assert!(!ok, "an unknown field is refused");
    assert!(
        stderr.contains("unknown_field"),
        "the refusal names the unknown field: {stderr}"
    );

    let (ok, _, stderr) = run_cli(&data, &["--whep-studio", "rewind"]);
    assert!(!ok, "an unknown action is refused");
    assert!(
        stderr.contains("start, stop, status or sessions"),
        "the refusal names the accepted actions: {stderr}"
    );

    let _ = fs::remove_dir_all(&data);
}

#[test]
fn whep_studio_mcp_surface_answers_a_publisher_over_a_strict_schema() {
    let data = scratch("whep-mcp");
    let server = Serve::start(data.clone());

    let tools = server.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == "whep_studio")
        .cloned()
        .expect("the WHEP studio tool is published");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"].as_object().expect("the schema has properties");
    for field in ["action", "name", "http_port", "bind", "token", "yolo"] {
        assert!(
            properties.contains_key(field),
            "the schema exposes {field}: {properties:?}"
        );
    }
    assert_eq!(
        properties["action"]["enum"],
        json!(["start", "stop", "status", "sessions"])
    );

    // The started endpoint answers a publisher offer with an SDP answer.
    let port = free_port();
    let started = server.ok(
        "whep_studio",
        json!({
            "action": "start",
            "name": "cam1",
            "bind": "127.0.0.1",
            "http_port": port,
        }),
    );
    assert_eq!(started["state"], "listening");
    assert_eq!(started["http_port"], json!(port));

    let answered = post_offer(port, "camera1", &publisher_offer());
    assert!(
        answered.starts_with("HTTP/1.1 201"),
        "the publisher is answered: {answered}"
    );
    assert!(
        answered.contains("Location: /whep/camera1"),
        "the answer names the resource: {answered}"
    );
    assert!(
        answered.contains("a=setup:passive"),
        "the endpoint is the DTLS server: {answered}"
    );
    assert!(
        answered.contains("a=recvonly"),
        "the endpoint only receives: {answered}"
    );
    let media_port = answered
        .lines()
        .find_map(|line| line.strip_prefix("m=video "))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|port| port.parse::<u16>().ok())
        .expect("the answer names the media port");
    assert_ne!(media_port, port, "the media port is separate from the signaling port");
    assert!(
        answered.contains(&format!(
            "a=candidate:1 1 udp 2122260223 127.0.0.1 {media_port} typ host"
        )),
        "the answer advertises the media candidate: {answered}"
    );

    let status = server.ok("whep_studio", json!({"action": "status", "name": "cam1"}));
    assert_eq!(status["state"], "listening");
    assert_eq!(status["sessions"], json!([]));

    let stopped = server.ok("whep_studio", json!({"action": "stop", "name": "cam1"}));
    assert_eq!(stopped["state"], "stopped");

    drop(server);
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn whep_studio_operations_widget_declares_the_control() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("the operations widget ships");
    let declaration: Value = serde_json::from_str(&raw).expect("the widget is JSON");
    let digest = declaration["content_digest"]
        .as_str()
        .expect("the widget carries its digest")
        .to_string();
    let body = declaration.clone();
    let mut body = body.as_object().unwrap().clone();
    body.remove("content_digest");
    let recomputed = format!(
        "sha256:{}",
        {
            let canonical = serde_json::to_string(&Value::Object(body)).unwrap();
            let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
            sha2::Digest::update(&mut hasher, canonical.as_bytes());
            let out = sha2::Digest::finalize(hasher);
            out.iter().map(|b| format!("{b:02x}")).collect::<String>()
        }
    );
    assert_eq!(digest, recomputed, "the widget digest matches its content");

    let controls = declaration["controls"].as_object().expect("the widget has controls");
    let control = controls
        .get("whep_studio")
        .expect("the WHEP studio control is declared");
    assert_eq!(control["label"], "WHEP studio viewer");
    assert_eq!(
        control["actions"],
        json!(["start", "stop", "status", "sessions"])
    );
    assert_eq!(
        control["fields"],
        json!([
            "name:text",
            "http_port:uint",
            "bind:text",
            "token:secret",
            "yolo:bool"
        ])
    );
}

#[test]
fn whep_studio_relocated_binary_serves_the_endpoint_from_a_foreign_directory() {
    let root = scratch("whep-relocated");
    let data = root.join("data");
    let install = root.join("install");
    let outside = root.join("outside");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&install).unwrap();
    fs::create_dir_all(&outside).unwrap();

    // The binary is copied away from the source tree and runs from a
    // directory that holds nothing of the product.
    let source = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let binary = install.join(source.file_name().unwrap());
    fs::copy(source, &binary).unwrap();

    let output = relocated(&binary, &data, &outside)
        .args([
            "--whep-studio",
            "start",
            r#"{"name":"cam1","bind":"127.0.0.1","http_port":0}"#,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the relocated command line failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).expect("the receipt is JSON");
    assert_eq!(receipt["state"], "listening");
    assert!(
        receipt["http_port"].as_u64().unwrap_or(0) > 0,
        "the relocated endpoint reports its port: {receipt}"
    );
    assert!(
        !receipt["fingerprint"].as_str().unwrap_or_default().is_empty(),
        "the relocated endpoint publishes its certificate: {receipt}"
    );

    // The MCP surface of the same relocated binary answers a publisher.
    let server = Serve::start_with(relocated(&binary, &data, &outside), data.clone());
    let port = free_port();
    let started = server.ok(
        "whep_studio",
        json!({
            "action": "start",
            "name": "cam1",
            "bind": "127.0.0.1",
            "http_port": port,
        }),
    );
    assert_eq!(started["state"], "listening");
    assert_eq!(started["http_port"], json!(port));

    let answered = post_offer(port, "camera1", &publisher_offer());
    assert!(
        answered.starts_with("HTTP/1.1 201"),
        "the relocated endpoint answers the publisher: {answered}"
    );
    assert!(
        answered.contains("a=recvonly"),
        "the relocated endpoint only receives: {answered}"
    );
    assert!(
        answered.contains("a=fingerprint:sha-256 "),
        "the relocated endpoint answers with its certificate: {answered}"
    );

    drop(server);
    let _ = fs::remove_dir_all(&root);
}
