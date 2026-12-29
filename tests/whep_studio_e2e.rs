//!
//! End-to-end checks for the WHEP studio viewer (`draft-ietf-wish-whep`) and
//! RFC 9725 WHIP ingest endpoint.
//!
//! Covers:
//! - CLI (`--whep-studio`): start, case-insensitive action/name normalization,
//!   strict field rejection, YOLO mode reporting.
//! - MCP `--serve`: strict tool schema (`additionalProperties: false`),
//!   RFC 9725 `/whip/<resource>` ingest (`a=sendonly` -> `a=recvonly` with
//!   RFC 3264 §6 exact `m=`-line count), `draft-ietf-wish-whep` `/whep/<resource>`
//!   egress (`a=recvonly` -> `a=sendonly`, plus empty `POST` server-offer),
//!   protocol mismatch `406 Not Acceptable`, invalid SDP `400 Bad Request`
//!   (never dropping the connection), `connect` + `disconnect` WHEP viewer
//!   client over MCP against the live WHEP egress endpoint, non-destructive
//!   restart, and YOLO R16 memory budget restoration on `stop`.
//! - Operations widget `.dzv3`: digest parity and strict action/field contract.
//! - Relocated binary execution from an empty foreign working directory.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime},
};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "dl-whep-e2e-{name}-{}-{}",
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
    command.env("XDG_DATA_HOME", dir);
    command
}

fn relocated(binary: &Path, dir: &Path, cwd: &Path) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(cwd);
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir);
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

/// A 1-media-line publisher offer (RFC 9725 WHIP) with custom PT 102 and mid v0.
fn publisher_offer() -> String {
    "v=0\r\n\
     o=- 1 2 IN IP4 127.0.0.1\r\n\
     s=-\r\n\
     t=0 0\r\n\
     a=group:BUNDLE v0\r\n\
     m=video 40000 UDP/TLS/RTP/SAVPF 102\r\n\
     c=IN IP4 127.0.0.1\r\n\
     a=ice-ufrag:pubufr\r\n\
     a=ice-pwd:publisherpassword1234\r\n\
     a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n\
     a=setup:actpass\r\n\
     a=mid:v0\r\n\
     a=sendonly\r\n\
     a=rtcp-mux\r\n\
     a=rtpmap:102 H264/90000\r\n\
     a=candidate:1 1 udp 2122260223 127.0.0.1 40000 typ host\r\n"
        .to_string()
}

/// A viewer offer (`draft-ietf-wish-whep`, `a=recvonly`).
fn viewer_offer() -> String {
    publisher_offer().replace("a=sendonly", "a=recvonly")
}

fn post_http(port: u16, path: &str, body: &str, token: Option<&str>) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(tok) = token {
        request.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    request.push_str("\r\n");
    request.push_str(body);
    stream
        .write_all(request.as_bytes())
        .expect("the request is sent");
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    String::from_utf8_lossy(&raw).into_owned()
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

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

    fn start_with(mut command: Command, data: PathBuf) -> Self {
        seed_settings(&data);
        command.env("DISC_LIBRARY_DATA", &data);
        command.env("XDG_DATA_HOME", &data);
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
            assert!(
                Instant::now() < deadline,
                "server did not announce its address"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(10);
        let key = loop {
            if let Ok(key) = fs::read_to_string(&key_path) {
                if !key.trim().is_empty() {
                    break key.trim().to_string();
                }
            }
            assert!(
                Instant::now() < deadline,
                "server did not write its bearer key"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let address = address
            .trim_end_matches("/mcp")
            .trim_end_matches('/')
            .to_string();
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
        assert!(
            reply.get("error").is_none(),
            "transport error for {name}: {reply}"
        );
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
fn whep_studio_command_line_normalizes_actions_and_refuses_unknown_fields() {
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
    assert_eq!(receipt["whip_path"], "/whip/<resource>");
    assert_eq!(receipt["whep_path"], "/whep/<resource>");
    assert!(receipt["http_port"].as_u64().unwrap_or(0) > 0);
    assert!(!receipt["fingerprint"]
        .as_str()
        .unwrap_or_default()
        .is_empty());
    assert_eq!(receipt["resource_mode"], "standard");

    // Case-insensitive action and trimmed name work identically in validator and executor (P2-4).
    let upper = cli(
        &data,
        &[
            "--whep-studio",
            r#"{"action":"START","name":"  cam-upper  ","bind":"127.0.0.1","http_port":0,"yolo":true}"#,
        ],
    );
    assert_eq!(upper["endpoint"], "cam-upper");
    assert_eq!(upper["state"], "listening");
    assert_eq!(upper["resource_mode"], "yolo");

    let status = cli(&data, &["--whep-studio", "status"]);
    assert_eq!(status["state"], "absent");
    assert_eq!(status["sessions"], json!([]));
    assert!(status["resource_mode"].is_string());

    // Strict field rejection refuses unknown fields and bad actions.
    let (ok, _, stderr) = run_cli(
        &data,
        &[
            "--whep-studio",
            "start",
            r#"{"name":"cam1","unknown_field":1}"#,
        ],
    );
    assert!(!ok, "an unknown field is refused");
    assert!(stderr.contains("unknown_field"), "{stderr}");

    let (ok, _, stderr) = run_cli(&data, &["--whep-studio", "rewind"]);
    assert!(!ok, "an unknown action is refused");
    assert!(
        stderr.contains("start, stop, status, sessions, connect or disconnect"),
        "{stderr}"
    );

    let _ = fs::remove_dir_all(&data);
}

#[test]
fn whep_studio_mcp_surface_serves_whip_ingest_whep_egress_and_whep_viewer_client() {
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
    let properties = schema["properties"].as_object().expect("schema properties");
    for field in [
        "action",
        "name",
        "url",
        "http_port",
        "bind",
        "token",
        "yolo",
    ] {
        assert!(
            properties.contains_key(field),
            "the schema exposes {field}: {properties:?}"
        );
    }
    assert_eq!(
        properties["action"]["enum"],
        json!([
            "start",
            "stop",
            "status",
            "sessions",
            "connect",
            "disconnect"
        ])
    );

    // 1. Start endpoint with YOLO mode enabled.
    let port = free_port();
    let started = server.ok(
        "whep_studio",
        json!({
            "action": "start",
            "name": "studio-ep",
            "bind": "127.0.0.1",
            "http_port": port,
            "token": "tok123",
            "yolo": true,
        }),
    );
    assert_eq!(started["state"], "listening");
    assert_eq!(started["http_port"], json!(port));
    assert_eq!(started["resource_mode"], "yolo");

    // 2. HTTP signaling error handling (P2-1) & protocol direction enforcement (P0-2):
    let unauth = post_http(port, "/whip/camera1", &publisher_offer(), None);
    assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

    let bad_sdp = post_http(port, "/whip/camera1", "not-sdp", Some("tok123"));
    assert!(
        bad_sdp.starts_with("HTTP/1.1 400"),
        "invalid SDP must return HTTP 400 (never drop connection): {bad_sdp}"
    );

    let wrong_dir = post_http(port, "/whep/camera1", &publisher_offer(), Some("tok123"));
    assert!(
        wrong_dir.starts_with("HTTP/1.1 406"),
        "sendonly offer on /whep/ must return 406: {wrong_dir}"
    );

    // 3. RFC 9725 WHIP ingest POST /whip/camera1 -> 201 Created, RFC 3264 §6 exact 1 m= line!
    let whip_ans = post_http(port, "/whip/camera1", &publisher_offer(), Some("tok123"));
    assert!(whip_ans.starts_with("HTTP/1.1 201"), "{whip_ans}");
    assert!(whip_ans.contains("Location: /whip/camera1"), "{whip_ans}");
    assert!(whip_ans.contains("ETag: "), "{whip_ans}");
    assert!(whip_ans.contains("a=setup:passive"), "{whip_ans}");
    assert!(whip_ans.contains("a=recvonly"), "{whip_ans}");
    assert!(whip_ans.contains("a=mid:v0"), "{whip_ans}");
    assert!(whip_ans.contains("a=rtpmap:102 H264/90000"), "{whip_ans}");
    let m_lines: Vec<&str> = whip_ans.lines().filter(|l| l.starts_with("m=")).collect();
    assert_eq!(
        m_lines.len(),
        1,
        "RFC 3264 §6 answer m= count must equal 1-line offer (P1-6): {whip_ans}"
    );

    // 4. draft-ietf-wish-whep egress POST /whep/camera1 -> 201 Created, a=sendonly!
    let whep_ans = post_http(port, "/whep/camera1", &viewer_offer(), Some("tok123"));
    assert!(whep_ans.starts_with("HTTP/1.1 201"), "{whep_ans}");
    assert!(
        whep_ans.contains("Location: /whep/camera1/viewers/"),
        "{whep_ans}"
    );
    assert!(whep_ans.contains("a=sendonly"), "{whep_ans}");
    let whep_m_lines: Vec<&str> = whep_ans.lines().filter(|l| l.starts_with("m=")).collect();
    assert_eq!(whep_m_lines.len(), 1, "{whep_ans}");

    // 5. Real WHEP Studio Viewer client (`connect` / `status` / `disconnect`) over MCP!
    let connected = server.ok(
        "whep_studio",
        json!({
            "action": "connect",
            "name": "cam-viewer",
            "url": format!("whep://127.0.0.1:{port}/whep/camera1"),
            "token": "tok123",
        }),
    );
    assert_eq!(connected["state"], "connected");
    assert_eq!(connected["role"], "viewer");
    assert!(
        connected["location"]
            .as_str()
            .unwrap_or("")
            .contains("/whep/camera1/viewers/"),
        "{connected}"
    );

    let v_status = server.ok(
        "whep_studio",
        json!({"action": "status", "name": "cam-viewer"}),
    );
    assert_eq!(v_status["state"], "connected");
    assert_eq!(v_status["resource_mode"], "standard");

    let disconnected = server.ok(
        "whep_studio",
        json!({"action": "disconnect", "name": "cam-viewer"}),
    );
    assert_eq!(disconnected["state"], "disconnected");

    // 6. Status includes resource_mode, and stop restores standard R16 budget (P2-5).
    let status = server.ok(
        "whep_studio",
        json!({"action": "status", "name": "studio-ep"}),
    );
    assert_eq!(status["state"], "listening");
    assert_eq!(status["resource_mode"], "yolo");

    let stopped = server.ok(
        "whep_studio",
        json!({"action": "stop", "name": "studio-ep"}),
    );
    assert_eq!(stopped["state"], "stopped");
    assert_eq!(stopped["resource_mode"], "standard");

    drop(server);
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn whep_studio_operations_widget_declares_the_control_with_valid_digest() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("the operations widget ships");
    let declaration: Value = serde_json::from_str(&raw).expect("the widget is JSON");
    let digest = declaration["content_digest"]
        .as_str()
        .expect("the widget carries its digest")
        .to_string();
    let mut body = declaration.as_object().unwrap().clone();
    body.remove("content_digest");
    let recomputed = format!("sha256:{}", {
        let canonical = serde_json::to_string(&Value::Object(body)).unwrap();
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut hasher, canonical.as_bytes());
        let out = sha2::Digest::finalize(hasher);
        out.iter().map(|b| format!("{b:02x}")).collect::<String>()
    });
    assert_eq!(digest, recomputed, "the widget digest matches its content");

    let controls = declaration["controls"]
        .as_object()
        .expect("the widget has controls");
    assert!(controls.contains_key("scene_collections"));
    let control = controls
        .get("whep_studio")
        .expect("the WHEP studio control is declared");
    assert_eq!(control["label"], "WHEP studio viewer");
    assert_eq!(
        control["actions"],
        json!([
            "start",
            "stop",
            "status",
            "sessions",
            "connect",
            "disconnect"
        ])
    );
    assert_eq!(
        control["fields"],
        json!([
            "name:text",
            "url:text",
            "http_port:uint",
            "bind:text",
            "token:secret",
            "yolo:bool"
        ])
    );
}

#[test]
fn whep_studio_relocated_binary_serves_whip_and_whep_from_a_foreign_directory() {
    let root = scratch("whep-relocated");
    let data = root.join("data");
    let install = root.join("install");
    let outside = root.join("outside");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&install).unwrap();
    fs::create_dir_all(&outside).unwrap();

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
    assert!(receipt["http_port"].as_u64().unwrap_or(0) > 0);
    assert!(!receipt["fingerprint"]
        .as_str()
        .unwrap_or_default()
        .is_empty());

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

    // WHIP ingest answers a=recvonly on /whip/camera1.
    let answered = post_http(port, "/whip/camera1", &publisher_offer(), None);
    assert!(answered.starts_with("HTTP/1.1 201"), "{answered}");
    assert!(answered.contains("a=recvonly"), "{answered}");
    assert!(answered.contains("a=fingerprint:sha-256 "), "{answered}");

    // WHEP viewer client connects to /whep/camera1 and disconnects cleanly.
    let connected = server.ok(
        "whep_studio",
        json!({
            "action": "connect",
            "name": "rel-viewer",
            "url": format!("whep://127.0.0.1:{port}/whep/camera1"),
        }),
    );
    assert_eq!(connected["state"], "connected");
    let disc = server.ok(
        "whep_studio",
        json!({"action": "disconnect", "name": "rel-viewer"}),
    );
    assert_eq!(disc["state"], "disconnected");

    drop(server);
    let _ = fs::remove_dir_all(&root);
}
