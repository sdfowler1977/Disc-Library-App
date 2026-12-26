//! End-to-end coverage of the provider-agnostic optional AI peer registry.
//!
//! Every leg here drives the shipped binary: the `--ai-providers` operation
//! on the command line, the `--serve` JSON-RPC surface, and the settings
//! registry that supplies the operation's defaults. The peers are real - a
//! local socket answers one of them - so no mock stands in for a peer and no
//! program outside the package is started.
//!
//! The registry is neutral: nothing in the product names a vendor, a provider
//! or a model, and every endpoint and credential comes from user
//! configuration. A run with no configuration must therefore report the AI
//! door closed and name the reason, which is what the first test holds.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{mpsc, Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, SystemTime},
};

/// The settings file the headless server needs before it will serve. It is
/// the same file every other headless harness in this package writes.
const SERVE_SETTINGS: &str =
    "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";

/// A scratch directory inside the project work tree, removed by the caller.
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

fn remove(dir: &Path) {
    let _ = fs::remove_dir_all(dir);
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// Run one command line and require a JSON receipt.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

/// Run one command line that must be refused, and return what it said.
fn refused(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        !output.status.success(),
        "{args:?} must be refused: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

/// Run one `ai_providers` operation on the command line.
fn operation(dir: &Path, fields: Value) -> Value {
    cli(dir, &["--ai-providers", &fields.to_string()])
}

/// Run one `ai_providers` operation that must be refused.
fn refused_operation(dir: &Path, fields: Value) -> String {
    refused(dir, &["--ai-providers", &fields.to_string()])
}

/// One wire shape, the capability a peer of that shape carries by default,
/// and the protocol revision this build understands for it.
const WIRE_SHAPES: [(&str, &str, &str); 7] = [
    ("api-key", "text", "1"),
    ("oauth", "text", "1"),
    ("chat", "text", "1"),
    ("mcp", "tool", "2025-11-25"),
    ("acp", "agent", "1"),
    ("a2a", "agent", "0.3"),
    ("workflow", "image", "1"),
];

fn register(dir: &Path, id: &str, kind: &str, url: &str, capabilities: &[&str]) -> Value {
    let mut provider = json!({
        "id": id,
        "kind": kind,
        "url": url,
    });
    if !capabilities.is_empty() {
        provider["capabilities"] = json!(capabilities);
    }
    operation(dir, json!({"action": "register", "provider": provider}))
}

/// The AI door must be shut, and the report must say why, before anything is
/// configured and while the switch is off.
#[test]
fn the_ai_door_is_closed_before_anything_is_configured() {
    let dir = scratch("ai-door-closed");
    let report = operation(&dir, json!({"action": "status"}));
    assert_eq!(report["ai_enabled"], json!(false));
    assert_eq!(report["configured"], json!(0));
    assert_eq!(report["usable"], json!(0));
    assert_eq!(report["note"], json!("AI is switched off"));
    assert_eq!(report["stored"], json!(false));
    assert_eq!(report["written"], json!(false));
    assert!(
        report["path"].as_str().unwrap().ends_with("providers.json"),
        "the report must name the record it read: {report}"
    );
    let selection = report["selection"].as_object().unwrap();
    assert_eq!(selection.len(), 7, "every capability must be reported");
    for (capability, entry) in selection {
        assert_eq!(entry["ready"], json!(false), "capability {capability}");
        assert_eq!(
            entry["reason"],
            json!("disabled"),
            "capability {capability}"
        );
        assert!(
            !entry["note"].as_str().unwrap().is_empty(),
            "capability {capability} must name the reason"
        );
    }
    assert_eq!(
        operation(&dir, json!({"action": "select", "capability": "text"}))["selection"]["reason"],
        json!("disabled")
    );
    remove(&dir);
}

/// Every wire shape registers, is listed, is selected for the capability it
/// carries, and negotiates a protocol revision this build understands.
#[test]
fn every_wire_shape_is_registered_selected_and_negotiated() {
    let dir = scratch("ai-wire-shapes");
    for (index, (kind, _, _)) in WIRE_SHAPES.iter().enumerate() {
        let receipt = register(
            &dir,
            &format!("peer-{index}"),
            kind,
            "http://127.0.0.1:9400",
            &[],
        );
        assert_eq!(receipt["written"], json!(true));
        assert_eq!(
            receipt["providers"].as_array().unwrap().len(),
            index as usize + 1
        );
    }
    // A peer that carries the two capabilities no wire shape carries by
    // default, so every capability has a peer behind it.
    register(
        &dir,
        "peer-planner",
        "chat",
        "http://127.0.0.1:9401",
        &["plan", "critique"],
    );

    let listed = operation(&dir, json!({"action": "list"}));
    let providers = listed["providers"].as_array().unwrap();
    assert_eq!(providers.len(), 8);
    for (index, (kind, _, _)) in WIRE_SHAPES.iter().enumerate() {
        let peer = providers
            .iter()
            .find(|peer| peer["id"] == json!(format!("peer-{index}")))
            .unwrap_or_else(|| panic!("peer {index} is missing from the listing"));
        assert_eq!(peer["kind"], json!(kind), "the wire shape must round-trip");
        assert_eq!(peer["enabled"], json!(true));
        assert_eq!(peer["ready"], json!(true));
    }

    // Selection follows the capability, not the name of anything. The switch
    // is off until it is turned on, which is what the first test holds.
    assert_eq!(
        operation(&dir, json!({"action": "select", "capability": "tool"}))["selection"]["reason"],
        json!("disabled")
    );
    operation(&dir, json!({"action": "enable"}));

    let selection = operation(&dir, json!({"action": "select", "capability": "tool"}));
    assert_eq!(selection["selection"]["ready"], json!(true));
    assert_eq!(selection["selection"]["provider"], json!("peer-3"));

    let selection = operation(&dir, json!({"action": "select", "capability": "image"}));
    assert_eq!(selection["selection"]["provider"], json!("peer-6"));

    let selection = operation(&dir, json!({"action": "select", "capability": "plan"}));
    assert_eq!(selection["selection"]["provider"], json!("peer-planner"));

    let selection = operation(&dir, json!({"action": "select", "capability": "critique"}));
    assert_eq!(selection["selection"]["provider"], json!("peer-planner"));

    // Negotiation reports the revisions the build understands, the revisions
    // the peer declared, and the one they agree on.
    let negotiated = operation(&dir, json!({"action": "negotiate"}));
    let peers = negotiated["providers"].as_array().unwrap();
    assert_eq!(peers.len(), 8);
    for (index, (_, _, revision)) in WIRE_SHAPES.iter().enumerate() {
        let peer = peers
            .iter()
            .find(|peer| peer["id"] == json!(format!("peer-{index}")))
            .unwrap();
        assert!(
            peer["understood"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry == revision),
            "peer {index} must understand {revision}: {peer}"
        );
        assert_eq!(peer["negotiated"], json!(revision));
    }

    // A peer that declares an older revision negotiates down to it.
    register(&dir, "peer-declared", "mcp", "http://127.0.0.1:9402", &[]);
    operation(
        &dir,
        json!({
            "action": "register",
            "provider": {
                "id": "peer-declared",
                "kind": "mcp",
                "url": "http://127.0.0.1:9402",
                "protocols": ["2025-06-18"],
            },
        }),
    );
    let negotiated = operation(&dir, json!({"action": "negotiate", "id": "peer-declared"}));
    assert_eq!(
        negotiated["providers"][0]["negotiated"],
        json!("2025-06-18"),
        "a declared revision must win over the newest one"
    );
    remove(&dir);
}

/// The settings registry supplies what the operation omits: the switch, the
/// location of the record and the peer list, each validated by its
/// descriptor before it reaches the operation.
#[test]
fn the_settings_supply_what_the_operation_omits() {
    let dir = scratch("ai-settings-defaults");
    fs::write(dir.join("settings"), SERVE_SETTINGS).unwrap();
    let described = cli(&dir, &["--settings-describe"]);
    let rows = described.as_array().unwrap();
    for key in [
        "ai_providers.enabled",
        "ai_providers.path",
        "ai_providers.peers",
    ] {
        assert!(
            rows.iter().any(|row| row["key"] == json!(key)),
            "{key} must be a registered setting: {described}"
        );
    }
    let switch = rows
        .iter()
        .find(|row| row["key"] == json!("ai_providers.enabled"))
        .unwrap();
    assert_eq!(switch["default"], json!(false), "the AI switch ships off");
    assert_eq!(switch["type"], json!("switch"));

    // With no record on disk, the settings decide the first run.
    let unset = operation(&dir, json!({"action": "status"}));
    assert_eq!(unset["ai_enabled"], json!(false));
    assert_eq!(unset["stored"], json!(false));

    cli(&dir, &["--settings-set", "ai_providers.enabled=true"]);
    cli(
        &dir,
        &[
            "--settings-set",
            "ai_providers.peers=[{\"id\":\"from-settings\",\"kind\":\"mcp\",\"url\":\"http://127.0.0.1:9403\",\"protocols\":[\"2025-03-26\"]}]",
        ],
    );
    let seeded = operation(&dir, json!({"action": "status"}));
    assert_eq!(seeded["ai_enabled"], json!(true));
    assert_eq!(seeded["stored"], json!(false), "a read must not write");
    assert_eq!(seeded["configured"], json!(1));
    assert_eq!(seeded["providers"][0]["id"], json!("from-settings"));

    let selected = operation(&dir, json!({"action": "select", "capability": "tool"}));
    assert_eq!(selected["selection"]["provider"], json!("from-settings"));
    let negotiated = operation(&dir, json!({"action": "negotiate"}));
    assert_eq!(
        negotiated["providers"][0]["negotiated"],
        json!("2025-03-26")
    );

    // Once the record exists it is the record: the settings no longer mask
    // a switch the file carries.
    operation(&dir, json!({"action": "enable"}));
    assert!(dir.join("providers.json").exists());
    let reread = operation(&dir, json!({"action": "status"}));
    assert_eq!(reread["stored"], json!(true));
    assert_eq!(reread["ai_enabled"], json!(true));
    remove(&dir);
}

#[test]
fn persisted_switch_beats_seed_and_invalid_input_cannot_change_it() {
    let dir = scratch("peer-precedence");
    let custom = dir.join("chosen.json");
    let set_path = format!("ai_providers.path={}", custom.display());
    cli(&dir, &["--settings-set", &set_path]);
    cli(&dir, &["--settings-set", "ai_providers.enabled=true"]);
    let seed = r#"ai_providers.peers=[{"id":"one","kind":"chat","url":"http://localhost:9"}]"#;
    cli(&dir, &["--settings-set", seed]);
    assert_eq!(
        cli(&dir, &["--providers"])["selection"]["text"]["provider"],
        "one"
    );
    assert!(!custom.exists());
    cli(&dir, &["--ai-providers", "disable"]);
    assert_eq!(cli(&dir, &["--providers"])["ai_enabled"], false);
    assert_eq!(operation(&dir, json!({"enabled":true}))["ai_enabled"], true);
    assert_eq!(operation(&dir, json!({}))["ai_enabled"], false);
    let before = fs::read(&custom).unwrap();
    for bad in [
        json!({"action":"enable","id":null}),
        json!({"action":"enable","id":" "}),
        json!({"action":"enable","enabled":"true"}),
        json!({"action":"enable","path":7}),
        json!({"action":"register","provider":{"kind":"chat","id":"bad","url":"http://localhost","priority":-1}}),
        json!({"action":"register","provider":{"kind":"chat","id":"bad","url":"http://localhost","protocols":false}}),
    ] {
        refused_operation(&dir, bad);
    }
    refused(
        &dir,
        &["--ai-providers", r#"{"action":"list","action":"enable"}"#],
    );
    refused(&dir, &["--settings-set", "ai_providers.peers=broken"]);
    refused(
        &dir,
        &["--settings-set", r#"ai_providers={"action":"enable"}"#],
    );
    refused(
        &dir,
        &[
            "--settings-set",
            r#"ai_providers.peers=[{"id":"a","kind":"chat","url":"http://localhost","key":"private"}]"#,
        ],
    );
    assert_eq!(fs::read(&custom).unwrap(), before);
    assert!(!dir.join("providers.json").exists());
    let env = process(&dir)
        .env("DISC_LIBRARY_AI_PROVIDERS_ENABLED", "true")
        .args(["--ai-providers", "status"])
        .output()
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&env.stdout).unwrap()["ai_enabled"],
        true
    );
    assert_eq!(
        cli(&dir, &["--memory-budget", "status"])["mode"],
        "Standard"
    );
    remove(&dir);
}

#[test]
fn edits_preserve_external_secrets_extensions_and_concurrent_registrations() {
    let dir = scratch("peer-edits");
    let path = dir.join("providers.json");
    fs::write(dir.join("key"), "private-key").unwrap();
    fs::write(
        dir.join("token"),
        r#"{"access_token":"private-access","refresh_token":"private-refresh"}"#,
    )
    .unwrap();
    let original = json!({"enabled":true, "extension": [1,2], "providers":[
        {"id":"keyed","kind":"api-key","url":"http://localhost:9","key_file":"key","extra":32},
        {"id":"token","kind":"oauth","url":"http://localhost:9","token_file":"token"}
    ]});
    fs::write(&path, original.to_string()).unwrap();
    let mut children = Vec::new();
    for i in 0..4 {
        let fields =
            json!({"provider":{"id":format!("peer-{i}"),"kind":"chat","url":"http://localhost:9"}});
        children.push(
            process(&dir)
                .args(["--ai-providers", "register", &fields.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }
    for child in children {
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        assert!(!String::from_utf8_lossy(&out.stdout).contains("private-"));
    }
    operation(&dir, json!({"action":"disable","id":"keyed"}));
    let loaded = fs::read_to_string(&path).unwrap();
    assert!(!loaded.contains("private-"));
    let saved: Value = serde_json::from_str(&loaded).unwrap();
    assert_eq!(saved["extension"], original["extension"]);
    assert_eq!(saved["providers"][0]["extra"], 32);
    assert_eq!(saved["providers"][0]["key_file"], "key");
    assert_eq!(saved["providers"][1], original["providers"][1]);
    assert_eq!(saved["providers"].as_array().unwrap().len(), 6);
    remove(&dir);
}

/// A peer answers over a real socket. The credential the configuration
/// carries travels on the wire, and the report never prints it.
#[test]
fn a_peer_answers_over_a_real_socket() {
    let dir = scratch("ai-real-socket");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let capture = Arc::clone(&seen);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let peer: JoinHandle<()> = thread::spawn(move || {
        for stream in listener.incoming().take(1) {
            let mut stream = stream.unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(30)))
                .unwrap();
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 4096];
            let head_end = loop {
                let read = stream.read(&mut chunk).unwrap_or(0);
                if read == 0 {
                    break None;
                }
                buffer.extend_from_slice(&chunk[..read]);
                if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                    break Some(position + 4);
                }
            };
            let head_end = head_end.unwrap_or(buffer.len());
            let head = String::from_utf8_lossy(&buffer[..head_end]).to_owned();
            let authorization = head
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .starts_with("authorization:")
                        .then(|| line["authorization:".len()..].trim().to_owned())
                })
                .unwrap_or_default();
            capture.lock().unwrap().push(authorization);
            let body = json!({"text": "the peer answered"}).to_string();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Write);
        }
    });

    register(
        &dir,
        "socket-peer",
        "chat",
        &format!("http://127.0.0.1:{port}"),
        &["text"],
    );
    operation(
        &dir,
        json!({
            "action": "register",
            "provider": {
                "id": "keyed-peer",
                "kind": "api-key",
                "url": &format!("http://127.0.0.1:{port}"),
                "key": "a-credential-that-must-not-be-printed",
                "capabilities": ["text"],
                "priority": 1,
            },
        }),
    );
    operation(&dir, json!({"action": "enable"}));

    let report = operation(&dir, json!({"action": "status"}));
    assert_eq!(report["ai_enabled"], json!(true));
    assert_eq!(report["usable"], json!(2));
    let printed = report.to_string();
    assert!(
        !printed.contains("a-credential-that-must-not-be-printed"),
        "the report must never carry the credential: {printed}"
    );

    // The keyed peer outranks the chat peer, so asking for text reaches it
    // over the socket and the credential arrives on the wire.
    let asked = operation(
        &dir,
        json!({"action": "ask", "capability": "text", "question": "are you there"}),
    );
    assert_eq!(asked["ready"], json!(true), "the ask must reach a peer");
    assert_eq!(asked["provider"], json!("keyed-peer"));
    assert_eq!(asked["protocol"], json!("1"));
    assert_eq!(asked["text"], json!("the peer answered"));
    peer.join().unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.first().map(String::as_str),
        Some("Bearer a-credential-that-must-not-be-printed"),
        "the configured credential must travel on the wire: {seen:?}"
    );
    remove(&dir);
}

/// Disabling and removing follow the record, and a field the action does not
/// name is refused rather than ignored.
#[test]
fn disabling_and_removing_follow_the_record() {
    let dir = scratch("ai-record-follows");
    register(
        &dir,
        "only-peer",
        "chat",
        "http://127.0.0.1:9404",
        &["text"],
    );
    operation(&dir, json!({"action": "enable"}));
    assert_eq!(
        operation(&dir, json!({"action": "select", "capability": "text"}))["selection"]["ready"],
        json!(true)
    );

    // The switch closes the door for every capability at once.
    let off = operation(&dir, json!({"action": "disable"}));
    assert_eq!(off["ai_enabled"], json!(false));
    let selection = operation(&dir, json!({"action": "select", "capability": "text"}));
    assert_eq!(selection["selection"]["reason"], json!("disabled"));

    // A peer switched off is skipped while the switch stays open.
    operation(&dir, json!({"action": "enable"}));
    let peer_off = operation(&dir, json!({"action": "disable", "id": "only-peer"}));
    assert_eq!(peer_off["ai_enabled"], json!(true));
    assert_eq!(peer_off["providers"][0]["enabled"], json!(false));
    let selection = operation(&dir, json!({"action": "select", "capability": "text"}));
    assert_eq!(selection["selection"]["ready"], json!(false));
    assert_eq!(selection["selection"]["reason"], json!("no-capability"));

    // The record is written at every step, and removing empties it.
    let stored: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("providers.json")).unwrap()).unwrap();
    assert_eq!(stored["enabled"], json!(true));
    assert_eq!(stored["providers"][0]["enabled"], json!(false));

    let removed = operation(&dir, json!({"action": "remove", "id": "only-peer"}));
    assert_eq!(removed["written"], json!(true));
    assert_eq!(removed["providers"].as_array().unwrap().len(), 0);
    let stored: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("providers.json")).unwrap()).unwrap();
    assert_eq!(stored["providers"].as_array().unwrap().len(), 0);

    // An unknown action, an unknown field and an unknown id are refused.
    let error = refused_operation(&dir, json!({"action": "nonsense"}));
    assert!(
        error.contains("nonsense"),
        "the refusal must name the action: {error}"
    );
    let error = refused_operation(
        &dir,
        json!({"action": "select", "capability": "text", "question": "why"}),
    );
    assert!(
        error.contains("question"),
        "the refusal must name the field: {error}"
    );
    let error = refused_operation(&dir, json!({"action": "remove", "id": "nobody"}));
    assert!(
        error.contains("nobody"),
        "the refusal must name the peer: {error}"
    );
    remove(&dir);
}

/// The headless server exposes the same operation as the command line, with
/// the same report, over JSON-RPC.
#[test]
fn the_serve_surface_answers_the_same_operation() {
    let dir = scratch("ai-serve-surface");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("settings"), SERVE_SETTINGS).unwrap();
    let mut child = process(&dir)
        .arg("--serve")
        .arg("0")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut address = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "unexpected serve output: {address:?}"
    );
    let port = address.trim().strip_prefix("http://127.0.0.1:").unwrap()
        .split('/').next().unwrap().parse::<u16>().unwrap();
    let key = fs::read_to_string(dir.join("server.key")).unwrap().trim().to_owned();
    let mut server = Serve { child, port, key };

    let listed = server.call("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let exposed = tools
        .iter()
        .find(|tool| tool["name"] == json!("ai_providers"))
        .unwrap_or_else(|| panic!("the operation must be exposed: {listed}"));
    let schema = exposed["inputSchema"]["properties"].as_object().unwrap();
    for field in ["action", "path", "capability", "id", "question", "provider"] {
        assert!(
            schema.contains_key(field),
            "{field} must be described on the surface: {exposed}"
        );
    }
    let actions = exposed["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap();
    assert_eq!(actions.len(), 9, "every action must be advertised");

    let status = server.structured("ai_providers", json!({"action": "status"}));
    assert_eq!(status["ai_enabled"], json!(false));
    assert_eq!(status["note"], json!("AI is switched off"));
    assert_eq!(
        Path::new(status["path"].as_str().unwrap()).file_name().unwrap(),
        "providers.json"
    );

    register(
        &dir,
        "served-peer",
        "workflow",
        "http://127.0.0.1:9405",
        &["image"],
    );
    let enabled = server.structured("ai_providers", json!({"input": {"action": "enable"}}));
    assert_eq!(enabled["ai_enabled"], true);
    let selected = server.structured(
        "ai_providers",
        json!({"action": "select", "capability": "image"}),
    );
    assert_eq!(selected["selection"]["ready"], json!(true));
    assert_eq!(selected["selection"]["provider"], json!("served-peer"));

    let negotiated = server.structured("ai_providers", json!({"action": "negotiate"}));
    assert_eq!(negotiated["providers"][0]["negotiated"], json!("1"));

    server.stop();
    remove(&dir);
}

/// One running headless server, spoken to over JSON-RPC.
struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn call(&self, method: &str, params: Value) -> Value {
        let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let (sender, receiver) = mpsc::channel();
        let request = request.to_string();
        let port = self.port;
        let key = self.key.clone();
        thread::spawn(move || {
            let reply = (|| -> std::io::Result<Value> {
                let mut stream = TcpStream::connect(("127.0.0.1", port))?;
                stream.set_read_timeout(Some(Duration::from_secs(120)))?;
                write!(
                    stream,
                    "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    request.len(),
                    request
                )?;
                stream.flush()?;
                let mut response = Vec::new();
                stream.read_to_end(&mut response)?;
                let split = response
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .expect("the peer sent a header separator");
                Ok(serde_json::from_slice(&response[split + 4..])?)
            })();
            let _ = sender.send(reply);
        })
        .join()
        .unwrap();
        let reply: Value = receiver.recv().unwrap().unwrap();
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call("tools/call", json!({"name": name, "arguments": arguments}));
        let result = &result["result"];
        assert_eq!(
            result["isError"],
            json!(false),
            "RPC {name} failed: {result}"
        );
        result["structuredContent"].clone()
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
