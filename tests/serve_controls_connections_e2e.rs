//! End-to-end ownership of the Serve Controls & Connections surface.
//!
//! Every leg here drives the compiled binary the way the product is driven:
//! the four serve CLI operations, the settings registry that drives them, a
//! real listener answering MCP, ACP and A2A on real sockets, the real peer
//! file, a real mDNS discovery, and the Connections page that renders the
//! serve panel. Each test runs with its own DISC_LIBRARY_DATA so nothing
//! touches the real home.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// A port whose neighbour is free too, so a "nothing listens here" leg
/// cannot collide with a neighbouring service.
fn free_port_pair() -> (u16, u16) {
    for _ in 0..64 {
        let port = free_port();
        if port < u16::MAX && TcpListener::bind(("127.0.0.1", port + 1)).is_ok() {
            return (port, port + 1);
        }
    }
    panic!("no free port pair found");
}

fn parse_host_port(url: &str) -> (String, u16) {
    let host_port = url.split("://").nth(1).unwrap_or(url);
    let host_port = host_port.split('/').next().unwrap_or(host_port);
    match host_port.rsplit_once(':') {
        Some((host, port)) => (host.to_owned(), port.parse().unwrap_or(0)),
        None => (host_port.to_owned(), 0),
    }
}

/// An isolated data directory plus the binary under test.
struct Scratch {
    dir: PathBuf,
    bin: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Scratch {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/serve-connections-e2e-scratch");
        fs::create_dir_all(&root).unwrap();
        let dir = root.join(format!(
            "{label}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        Scratch {
            dir,
            bin: PathBuf::from(env!("CARGO_BIN_EXE_disc-library")),
        }
    }

    fn child(&self) -> Command {
        let mut child = Command::new(&self.bin);
        child.env("DISC_LIBRARY_DATA", &self.dir);
        // The environment must not carry a serve port into the test.
        child.env_remove("DISC_SERVE_PORT");
        child
    }

    /// Run the binary and report (stdout, stderr, ok).
    fn cli(&self, args: &[&str]) -> (String, String, bool) {
        let out = self.child().args(args).output().unwrap();
        (
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
            out.status.success(),
        )
    }

    /// Run one serve operation and answer with its parsed JSON.
    fn operation(&self, flag: &str) -> Value {
        let (stdout, stderr, ok) = self.cli(&[flag, "{}"]);
        assert!(ok, "{flag} failed: {stderr}");
        serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("{flag}: bad JSON ({e}): {stdout}"))
    }

    /// Set one registry setting and report (stdout, stderr, ok).
    fn settings_set(&self, key: &str, value: &str) -> (String, String, bool) {
        self.cli(&["--settings-set", &format!("{key}={value}")])
    }

    /// Set one registry setting and answer with the written row.
    fn settings_set_ok(&self, key: &str, value: &str) -> Value {
        let (stdout, stderr, ok) = self.settings_set(key, value);
        assert!(ok, "--settings-set {key}={value} failed: {stderr}");
        serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("--settings-set {key}: bad JSON ({e}): {stdout}"))
    }

    /// Write the saved configuration the listener and the reports read.
    fn write_config(
        &self,
        mcp: bool,
        share: bool,
        advertise: bool,
        port: Option<u16>,
        acp: bool,
        a2a: bool,
    ) {
        let flag = |on: bool| if on { "true" } else { "false" };
        let mut rows = vec![String::new(); 16];
        rows[9] = flag(mcp).to_owned();
        rows[10] = flag(share).to_owned();
        rows[11] = flag(advertise).to_owned();
        let mut extra = Vec::new();
        if let Some(port) = port {
            extra.push(format!("adv.serve_port={port}"));
        }
        if acp {
            extra.push("adv.serve_acp=true".to_owned());
        }
        if a2a {
            extra.push("adv.serve_a2a=true".to_owned());
        }
        let mut text = rows.join("\n");
        text.push('\n');
        for line in extra {
            text.push_str(&line);
            text.push('\n');
        }
        fs::write(self.dir.join("settings"), text).unwrap();
    }

    fn write_peer_file(&self, contents: &str) {
        fs::write(self.dir.join("worker.peer"), contents).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// A running `--serve` listener: the real product answering real sockets.
struct LiveServe {
    child: Child,
    banner: String,
    port: u16,
    key: String,
}

impl LiveServe {
    fn start(scratch: &Scratch, port_arg: Option<u16>) -> LiveServe {
        let mut command = scratch.child();
        command.arg("--serve");
        if let Some(port) = port_arg {
            command.arg(port.to_string());
        }
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        let read = BufReader::new(child.stdout.take().unwrap()).read_line(&mut line);
        let banner = match read {
            Ok(0) => {
                let mut stderr = String::new();
                let _ = BufReader::new(child.stderr.take().unwrap()).read_to_string(&mut stderr);
                let status = child.wait().unwrap();
                panic!("--serve exited before listening ({status}): {stderr}");
            }
            Ok(_) => line.trim().to_owned(),
            Err(e) => panic!("reading the serve banner: {e}"),
        };
        assert!(
            banner.starts_with("http://"),
            "the serve banner is not an address: {banner:?}"
        );
        let (host, port) = parse_host_port(&banner);
        assert!(
            !host.is_empty() && port > 0,
            "the serve banner carries no address: {banner:?}"
        );
        let key = fs::read_to_string(scratch.dir.join("harness-v2.key"))
            .unwrap()
            .trim()
            .to_owned();
        assert!(!key.is_empty(), "no bearer key was written");
        LiveServe {
            child,
            banner,
            port,
            key,
        }
    }

    fn host(&self) -> String {
        parse_host_port(&self.banner).0
    }

    /// POST one request and report (status line, body).
    fn post(&self, path: &str, body: &str, bearer: &str, host: &str) -> (String, String) {
        let mut stream = TcpStream::connect_timeout(
            &format!("127.0.0.1:{}", self.port)
                .parse()
                .unwrap(),
            Duration::from_secs(10),
        )
        .unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let text = String::from_utf8_lossy(&response).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        (
            head.lines().next().unwrap_or_default().to_owned(),
            body.to_owned(),
        )
    }

    fn rpc(&self, path: &str, body: &str) -> Value {
        let (status, body) =
            self.post(path, body, &self.key, &format!("127.0.0.1:{}", self.port));
        assert!(
            status.contains("200"),
            "unexpected status for {path}: {status}"
        );
        serde_json::from_str(body.trim())
            .unwrap_or_else(|e| panic!("{path}: bad JSON ({e}): {body}"))
    }

    /// Call one serve operation over MCP and answer with its structured content.
    fn call(&self, name: &str) -> Value {
        let answer = self.rpc(
            "/mcp",
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": {"input": {}}}
            })
            .to_string(),
        );
        let result = &answer["result"];
        assert_ne!(result["isError"], json!(true), "{name} failed: {result}");
        result["structuredContent"].clone()
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LiveServe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn serve_controls_cli_registry_and_peer_file_end_to_end() {
    let s = Scratch::new("serve-cli");

    // A pristine data directory reports the shipped defaults honestly.
    let status = s.operation("--serve-status");
    assert_eq!(status["endpoints"]["mcp"], json!(false));
    assert_eq!(status["endpoints"]["acp"], json!(false));
    assert_eq!(status["endpoints"]["a2a"], json!(false));
    assert_eq!(status["port"], json!(18767));
    // The default port belongs to the whole machine: a neighbouring lane may
    // hold it. The report must measure what really listens there, so the
    // harness claims the port when it is free and the report must see that
    // listener, and a port a neighbour holds is reported honestly instead.
    match TcpListener::bind(("127.0.0.1", 18767)) {
        Ok(listener) => {
            let status = s.operation("--serve-status");
            assert_eq!(
                status["listening"],
                json!(true),
                "the pristine report did not see the listener on the default port"
            );
            drop(listener);
        }
        Err(_) => {
            let open = TcpStream::connect(("127.0.0.1", 18767)).is_ok();
            let status = s.operation("--serve-status");
            assert_eq!(
                status["listening"],
                json!(open),
                "the pristine report did not measure the port a neighbour holds"
            );
        }
    }
    assert_eq!(status["paired"], json!(false));
    assert_eq!(status["binding"], json!("This machine"));
    assert_eq!(status["address"], json!("127.0.0.1"));
    assert_eq!(status["discovery"], json!(false));
    assert_eq!(status["announce"], json!(false));
    assert_eq!(status["bind_address"], json!(null));
    assert_eq!(status["node_home"], json!(null));

    // Every endpoint is listed with the address it would carry.
    let endpoints = s.operation("--serve-endpoints");
    let list = endpoints["endpoints"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    for (entry, name, path) in [
        (0usize, "MCP", "/mcp"),
        (1, "ACP", "/acp"),
        (2, "A2A", "/a2a"),
    ] {
        assert_eq!(list[entry]["name"], json!(name));
        assert_eq!(list[entry]["path"], json!(path));
        assert_eq!(list[entry]["enabled"], json!(false));
        assert!(
            list[entry]["summary"].as_str().is_some_and(|t| !t.is_empty()),
            "endpoint {name} carries no summary"
        );
        assert_eq!(
            list[entry]["url"],
            json!(format!("http://127.0.0.1:18767{path}"))
        );
    }
    assert_eq!(endpoints["port"], json!(18767));
    assert_eq!(endpoints["binding"], json!("This machine"));

    // No peer file means unpaired.
    let peers = s.operation("--serve-peers");
    assert_eq!(peers["paired"], json!(false));
    assert_eq!(peers["peers"].as_array().unwrap().len(), 0);

    // A real mDNS browse runs even with nothing to advertise.
    let discover = s.operation("--serve-discover");
    assert_eq!(discover["advertise"], json!(false));
    assert!(discover["peers"].is_array());

    // Every daemon setting is registered with validation: a boolean that is
    // not a boolean and a port that is not a port are both refused.
    let (_, err, ok) = s.settings_set("daemon.mcp", "banana");
    assert!(!ok, "daemon.mcp=banana was accepted: {err}");
    assert!(!err.is_empty(), "daemon.mcp=banana was refused silently");
    let (_, err, ok) = s.settings_set("daemon.serve_port", "99999");
    assert!(
        !ok && err.contains("port must be between"),
        "daemon.serve_port=99999 was not refused by the port rule: {err}"
    );

    // Settings that stick: the registry persists and the reports follow it.
    let row = s.settings_set_ok("daemon.mcp", "true");
    assert_eq!(row["key"], json!("daemon.mcp"));
    assert_eq!(row["value"], json!(true));
    let stored: Value = serde_json::from_str(
        fs::read_to_string(s.dir.join("studio.json"))
            .unwrap()
            .trim(),
    )
    .unwrap();
    assert_eq!(
        stored["overrides"]["daemon.mcp"],
        json!(true),
        "the registry setting did not persist"
    );
    let status = s.operation("--serve-status");
    assert_eq!(
        status["endpoints"]["mcp"],
        json!(true),
        "the report did not follow the registry"
    );

    s.settings_set_ok("daemon.acp", "true");
    s.settings_set_ok("daemon.a2a", "true");
    s.settings_set_ok("daemon.serve_port", "28767");
    let status = s.operation("--serve-status");
    assert_eq!(status["endpoints"]["acp"], json!(true));
    assert_eq!(status["endpoints"]["a2a"], json!(true));
    assert_eq!(status["port"], json!(28767));
    let endpoints = s.operation("--serve-endpoints");
    let list = endpoints["endpoints"].as_array().unwrap();
    assert_eq!(list[0]["enabled"], json!(true));
    assert_eq!(list[1]["enabled"], json!(true));
    assert_eq!(list[2]["enabled"], json!(true));

    // A read-back through the settings surface agrees with the store.
    let (stdout, stderr, ok) = s.cli(&["--settings-get", "daemon.acp"]);
    assert!(ok, "--settings-get failed: {stderr}");
    let row: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(row["key"], json!("daemon.acp"));
    assert_eq!(row["value"], json!(true));

    // The peer file is real: a written peer is read back, a corrupt one is
    // refused, and an absent one reports unpaired.
    let key = "70879e1ba873be0b000000000000000000000000000000000000000000000000";
    s.write_peer_file(&format!("127.0.0.1:28767\n{key}\n"));
    let peers = s.operation("--serve-peers");
    assert_eq!(peers["paired"], json!(true));
    let list = peers["peers"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["url"], json!("http://127.0.0.1:28767/mcp"));
    assert_eq!(list[0]["role"], json!("paired"));
    assert_eq!(list[0]["trusted"], json!(true));

    s.write_peer_file("127.0.0.1:28767\nnot-a-key\n");
    let (_, err, ok) = s.cli(&["--serve-peers", "{}"]);
    assert!(!ok, "a corrupt peer file was accepted: {err}");

    fs::remove_file(s.dir.join("worker.peer")).unwrap();
    let peers = s.operation("--serve-peers");
    assert_eq!(peers["paired"], json!(false));
}

#[test]
fn serve_endpoints_sockets_and_runtime_changes_end_to_end() {
    let s = Scratch::new("serve-sockets");
    let (port, other_port) = free_port_pair();
    s.write_config(true, false, false, Some(port), true, true);
    s.settings_set_ok("daemon.mcp", "true");
    s.settings_set_ok("daemon.acp", "true");
    s.settings_set_ok("daemon.a2a", "true");
    s.settings_set_ok("daemon.serve_port", &port.to_string());

    // With no endpoint on, the listener refuses to start.
    let off = Scratch::new("serve-off");
    let (_, err, ok) = off.cli(&["--serve"]);
    assert!(!ok, "a listener started with no endpoint on: {err}");
    assert!(
        err.contains("Enable an endpoint"),
        "the refusal does not name the endpoint switches: {err}"
    );

    // The saved port is the port the listener actually opens: --serve with
    // no argument binds the saved setting, and the banner proves it.
    let mut srv = LiveServe::start(&s, None);
    assert_eq!(
        srv.port, port,
        "the listener did not open the saved port (banner {})",
        srv.banner
    );

    // MCP: the four serve operations are published tools.
    let tools = srv.rpc(
        "/mcp",
        &json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string(),
    );
    let names: Vec<String> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap_or_default().to_owned())
        .collect();
    for name in ["serve_status", "serve_endpoints", "serve_discover", "serve_peers"] {
        assert!(
            names.iter().any(|n| n == name),
            "{name} is not a published tool: {names:?}"
        );
    }

    // serve_status over the socket reports the real listener state.
    let status = srv.call("serve_status");
    assert_eq!(status["endpoints"]["mcp"], json!(true));
    assert_eq!(status["endpoints"]["acp"], json!(true));
    assert_eq!(status["endpoints"]["a2a"], json!(true));
    assert_eq!(
        status["listening"],
        json!(true),
        "the status did not measure the live listener"
    );
    assert_eq!(status["port"], json!(port));
    assert_eq!(status["address"], json!("127.0.0.1"));
    assert_eq!(status["binding"], json!("This machine"));
    assert_eq!(status["paired"], json!(false));

    // serve_endpoints over the socket lists the three live paths.
    let endpoints = srv.call("serve_endpoints");
    let list = endpoints["endpoints"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    for (entry, path) in [(0usize, "/mcp"), (1, "/acp"), (2, "/a2a")] {
        assert_eq!(list[entry]["path"], json!(path));
        assert_eq!(list[entry]["enabled"], json!(true));
    }

    // ACP: a real handshake and a real tool list.
    let init = srv.rpc(
        "/acp",
        &json!({
            "jsonrpc":"2.0","id":2,"method":"initialize",
            "params":{"protocolVersion":"2025-06-18"}
        })
        .to_string(),
    );
    assert_eq!(init["result"]["protocolVersion"], json!("acp/1"));
    assert_eq!(init["result"]["agentInfo"]["name"], json!("disc-library"));
    let acp_tools = srv.rpc(
        "/acp",
        &json!({"jsonrpc":"2.0","id":3,"method":"tools/list"}).to_string(),
    );
    let tool_names: Vec<String> = acp_tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap_or_default().to_owned())
        .collect();
    assert!(
        tool_names.iter().any(|n| n == "serve_status"),
        "the ACP tool list does not carry the serve operations: {tool_names:?}"
    );

    // A2A: a real agent card and a real operation executed over the socket.
    let card = srv.rpc(
        "/a2a",
        &json!({"jsonrpc":"2.0","id":4,"method":"agent/card"}).to_string(),
    );
    assert_eq!(card["result"]["protocol"], json!("a2a/1"));
    assert_eq!(card["result"]["name"], json!("disc-library"));
    let skills: Vec<String> = card["result"]["skills"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sk| sk["id"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert!(
        skills.iter().any(|id| id == "serve_status"),
        "the A2A card does not describe the serve operations: {skills:?}"
    );

    let sent = srv.rpc(
        "/a2a",
        &json!({
            "jsonrpc":"2.0","id":5,"method":"message/send",
            "params":{"message":{"parts":[{"text":"serve_status {}"}]}}
        })
        .to_string(),
    );
    let text = sent["result"]["parts"][0]["text"]
        .as_str()
        .unwrap()
        .to_owned();
    let ran: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(ran["listening"], json!(true));
    assert_eq!(ran["endpoints"]["mcp"], json!(true));
    assert_eq!(sent["result"]["metadata"]["operation"], json!("serve_status"));

    // An unknown operation over A2A is a real error, not a silent success.
    let unknown = srv.rpc(
        "/a2a",
        &json!({
            "jsonrpc":"2.0","id":6,"method":"message/send",
            "params":{"message":{"parts":[{"text":"no_such_operation {}"}]}}
        })
        .to_string(),
    );
    assert_eq!(unknown["error"]["code"], json!(-32603));

    // Auth: a wrong bearer and a wrong Host are both refused.
    let (status, _) = srv.post(
        "/mcp",
        &json!({"jsonrpc":"2.0","id":7,"method":"tools/list"}).to_string(),
        "deadbeef",
        &format!("127.0.0.1:{port}"),
    );
    assert!(status.contains("403"), "a wrong bearer was accepted: {status}");
    let (status, _) = srv.post(
        "/mcp",
        &json!({"jsonrpc":"2.0","id":8,"method":"tools/list"}).to_string(),
        &srv.key,
        "elsewhere.example:1",
    );
    assert!(status.contains("403"), "a wrong host was accepted: {status}");

    // A runtime settings change: the registry value the user sets wins over
    // the saved configuration, and the report follows it over the socket.
    s.settings_set_ok("daemon.serve_port", &other_port.to_string());
    let status = srv.call("serve_status");
    assert_eq!(
        status["port"],
        json!(other_port),
        "the runtime change did not reach the report"
    );
    assert_eq!(
        status["listening"],
        json!(false),
        "nothing listens on the new port yet, but the report says so anyway"
    );
    s.settings_set_ok("daemon.serve_port", &port.to_string());
    let status = srv.call("serve_status");
    assert_eq!(status["port"], json!(port));
    assert_eq!(
        status["listening"],
        json!(true),
        "the listener came back with the saved port"
    );

    // The endpoint switch gates its own path: ACP off refuses on /acp while
    // the other endpoints keep answering after a restart.
    srv.stop();
    s.write_config(true, false, false, Some(port), false, true);
    s.settings_set_ok("daemon.acp", "false");
    let mut srv = LiveServe::start(&s, None);
    assert_eq!(srv.port, port);
    let acp = srv.rpc(
        "/acp",
        &json!({"jsonrpc":"2.0","id":9,"method":"tools/list"}).to_string(),
    );
    assert_eq!(acp["error"]["code"], json!(-32601));
    assert!(
        acp["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("ACP endpoint is switched off")),
        "the ACP refusal does not name the switch: {acp}"
    );
    let mcp = srv.rpc(
        "/mcp",
        &json!({"jsonrpc":"2.0","id":10,"method":"tools/list"}).to_string(),
    );
    assert!(
        mcp["result"]["tools"].is_array(),
        "MCP stopped answering when ACP was switched off: {mcp}"
    );
    let a2a = srv.rpc(
        "/a2a",
        &json!({"jsonrpc":"2.0","id":11,"method":"agent/card"}).to_string(),
    );
    assert_eq!(a2a["result"]["protocol"], json!("a2a/1"));
    srv.stop();
}

#[test]
fn serve_discovery_binding_and_connections_gui_end_to_end() {
    let s = Scratch::new("serve-discovery");
    let port = free_port();
    s.write_config(true, true, true, Some(port), false, false);
    s.settings_set_ok("daemon.mcp", "true");
    s.settings_set_ok("daemon.serve_port", &port.to_string());

    // With private network access on, the binding is detected for real: a
    // tailnet address when one exists, loopback otherwise, and the banner
    // carries the address the listener opened.
    let srv = LiveServe::start(&s, None);
    assert_eq!(srv.port, port);
    let host = srv.host();
    let announced = host != "127.0.0.1";
    let status = srv.call("serve_status");
    assert_eq!(
        status["address"],
        json!(host),
        "the report does not carry the address the listener opened"
    );
    assert_eq!(
        status["binding"],
        json!(if announced { "Private network" } else { "This machine" }),
        "the binding was not detected from the saved configuration"
    );
    assert_eq!(status["discovery"], json!(true));
    assert_eq!(
        status["announce"],
        json!(announced),
        "an announcement needs an address to announce"
    );

    // A real mDNS browse finds the advertising peer, and the discovered
    // address answers a real request.
    std::thread::sleep(Duration::from_secs(2));
    let discover = s.operation("--serve-discover");
    assert_eq!(discover["advertise"], json!(true));
    let my_url = format!("http://{host}:{port}/mcp");
    let peers = discover["peers"].as_array().unwrap();
    assert!(
        peers.iter().any(|p| p["url"] == json!(my_url)),
        "the advertising peer was not discovered: {peers:?}"
    );
    let (peer_host, peer_port) = parse_host_port(&my_url);
    let mut peer = TcpStream::connect_timeout(
        &format!("{peer_host}:{peer_port}")
            .parse()
            .unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string();
    write!(
        peer,
        "POST /mcp HTTP/1.1\r\nHost: {peer_host}:{peer_port}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        srv.key,
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    peer.read_to_string(&mut response).unwrap();
    assert!(
        response.contains("\"result\""),
        "the discovered peer did not answer: {response}"
    );

    // The Connections page renders the serve panel in the real GUI.
    let g = Scratch::new("serve-gui");
    g.write_config(true, true, false, Some(free_port()), true, true);
    let png = g.dir.join("connections.png");
    let out = g
        .child()
        .arg("--snapshot")
        .arg(&png)
        .arg("connections")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "the Connections snapshot failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&png).unwrap();
    assert!(bytes.len() > 1024, "the snapshot is too small: {}", bytes.len());
    assert_eq!(
        &bytes[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "the snapshot is not a PNG"
    );
}