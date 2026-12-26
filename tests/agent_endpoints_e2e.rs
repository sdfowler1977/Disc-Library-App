//! End-to-end tests for the three interoperability endpoints the serve
//! surface carries: MCP, ACP and A2A.
//!
//! Every test drives the real relocated binary over real HTTP with an
//! isolated data directory under the system temp directory. Nothing is faked:
//! the routes, strict schema validation, structured operation path, optional
//! AI provider bridge (vision, OAuth refresh, live cancellation), Agent Card
//! discovery, version negotiation, and scoped endpoint refusal are exercised
//! end-to-end on the real host.

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join("disc-library-agent-endpoints-e2e");
    std::fs::create_dir_all(&root).expect("the temp scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let dir = root.join(format!("{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

fn copy_relocated_binary(dir: &Path) -> PathBuf {
    let bin_name = Path::new(BIN)
        .file_name()
        .expect("compiled binary has a file name");
    let copied = dir.join(bin_name);
    std::fs::copy(BIN, &copied).expect("copy binary to isolated temp dir");
    copied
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

/// Copy the compiled binary into a fresh directory that holds no `design/`
/// tree, write the settings, and start `--serve` on a free port.
fn start_relocated_serve_with_setup<F>(
    tag: &str,
    on: [bool; 3],
    setup: F,
) -> (TempDir, ChildGuard, u16, String, Vec<String>)
where
    F: FnOnce(&Path),
{
    let reloc = TempDir(scratch_dir(tag));
    let data_dir = reloc.0.join("data");
    std::fs::create_dir_all(&data_dir).expect("the data dir creates");
    let copied_bin = copy_relocated_binary(&reloc.0);
    assert!(
        !reloc.0.join("design").exists(),
        "relocated directory must hold no design/ tree"
    );
    write_settings(&data_dir, on);
    setup(&data_dir);
    let port = TcpListener::bind("127.0.0.1:0")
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
    let expected_lines = on.iter().filter(|&&enabled| enabled).count();
    let mut reader = BufReader::new(child.0.stdout.take().expect("stdout"));
    let mut advertised = Vec::new();
    for _ in 0..expected_lines {
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .expect("the serve output reads");
        let trimmed = line.trim().to_owned();
        assert!(
            trimmed.starts_with("http://127.0.0.1:"),
            "unexpected --serve banner line: {trimmed:?}"
        );
        advertised.push(trimmed);
    }
    let key = std::fs::read_to_string(data_dir.join("server.key"))
        .unwrap_or_else(|e| panic!("server.key writes: {e}"));
    (reloc, child, port, key.trim().to_owned(), advertised)
}

fn start_relocated_serve(
    tag: &str,
    on: [bool; 3],
) -> (TempDir, ChildGuard, u16, String, Vec<String>) {
    start_relocated_serve_with_setup(tag, on, |_| {})
}

fn http_raw(
    port: u16,
    key: &str,
    verb: &str,
    path: &str,
    extra_headers: &str,
    body: &str,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "{verb} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n{extra_headers}\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    let (head, payload) = response
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("bad reply for {verb} {path}: {response}"));
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_owned(), payload.to_owned())
}

fn post(port: u16, key: &str, path: &str, body: &str) -> String {
    let (_status, _head, payload) = http_raw(
        port,
        key,
        "POST",
        path,
        "Content-Type: application/json\r\n",
        body,
    );
    payload
}

fn rpc(port: u16, key: &str, path: &str, call: Value) -> Value {
    let raw = post(port, key, path, &call.to_string());
    serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("bad JSON reply for {path}: {e} (raw={raw:?})"))
}

fn call(port: u16, key: &str, path: &str, method: &str, params: Value) -> Value {
    rpc(
        port,
        key,
        path,
        json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
    )
}

#[test]
fn nle_export_is_consistent_across_relocated_endpoints_after_a_refusal() {
    let (reloc, _server, port, key, _) = start_relocated_serve("interchange", [true; 3]);
    let rpc = |path, method, params| call(port, &key, path, method, params);
    let mcp = |name: &str, arguments: Value| {
        rpc("/mcp", "tools/call", json!({"name": name, "arguments": arguments}))["result"].clone()
    };
    let listed = rpc("/mcp", "tools/list", json!({}));
    let tool = listed["result"]["tools"].as_array().unwrap().iter()
        .find(|tool| tool["name"] == "nle_export").unwrap();
    let fields = &tool["inputSchema"]["properties"];
    assert_eq!(fields["action"]["enum"], json!(["export","validate","import","status","formats"]));
    assert_eq!(fields["format"]["enum"], json!(["edl","xmeml","fcpxml","aaf","omf","drt","otio","ale","cdl"]));
    assert_eq!(fields["reels"]["type"], json!(["object","array"]));
    assert_eq!(fields["clips"]["items"]["properties"]["channels"]["type"], "array");
    assert!(fields.get("reel_audio").is_none());
    assert_eq!(mcp("settings_set", json!({"key":"nle_export.format","value":"fcpxml"}))["isError"], false);
    assert_eq!(mcp("settings_set", json!({"key":"nle_export.timebase","value":"25"}))["isError"], false);
    assert_eq!(mcp("settings_set", json!({"key":"nle_export.timebase","value":"0/0"}))["isError"], true);
    assert_eq!(mcp("settings_get", json!({"key":"nle_export.timebase"}))["structuredContent"]["value"], "25");
    let mut request = json!({
        "action":"export","reel_prefix":"","reels":{"Take":{"frame_rate":"25","duration":"9","width":720,"height":576}},
        "clips":[{"name":"Intro","reel":"Take","video_track":1,"source_in":"00:00:00:00",
            "source_out":"00:00:01:00","record_in":"00:00:00:00"}],
        "markers":[{"name":"First frame","time":"00:00:00:00"}]
    });
    let command = |body: &Value| json!({"operation":"nle_export","arguments":body}).to_string();
    let project = |name: &str| reloc.0.join(format!("{name}.fcpxml"));
    request["output"] = json!(project("mcp"));
    let reply = mcp("nle_export", request.clone());
    assert_eq!(reply["isError"], false, "{reply}");
    assert_eq!(reply["structuredContent"]["timecode"]["frames"], 25);
    let expected = std::fs::read(project("mcp")).unwrap();
    assert!(std::str::from_utf8(&expected).unwrap().contains("<fcpxml "));

    let mut bad = request.clone();
    bad["clips"][0]["reel"] = json!("Missing");
    assert_eq!(mcp("nle_export", json!({"input":bad}))["isError"], true);
    assert_eq!(std::fs::read(project("mcp")).unwrap(), expected);
    assert_eq!(rpc("/mcp", "ping", json!({}))["result"], json!({}));
    assert_eq!(mcp("get_capabilities", json!({}))["isError"], false);
    let session = rpc("/acp", "session/new", json!({"cwd":reloc.0}));
    let acp = |body: &Value| rpc("/acp", "session/prompt", json!({
        "sessionId":session["result"]["sessionId"],"prompt":[{"type":"text","text":command(body)}]
    }));
    assert!(acp(&bad).get("error").is_some());
    request["output"] = json!(project("acp"));
    let reply = acp(&request);
    assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
    assert_eq!(std::fs::read(project("acp")).unwrap(), expected);
    let a2a = |id: &str, body: &Value| rpc("/a2a", "message/send", json!({
        "message":{"kind":"message","role":"user","messageId":id,
            "parts":[{"kind":"text","text":command(body)}]}
    }));
    let failed = a2a("bad", &bad);
    assert!(failed.get("error").is_some() || failed["result"]["status"]["state"] == "failed", "{failed}");
    request["output"] = json!(project("a2a"));
    let reply = a2a("export", &request);
    assert_eq!(reply["result"]["status"]["state"], "completed", "{reply}");
    assert_eq!(std::fs::read(project("a2a")).unwrap(), expected);
    request["action"] = json!("validate");
    request["output"] = json!(project("unused"));
    let check = mcp("nle_export", json!({"input":request.to_string()}));
    assert_eq!(check["structuredContent"]["action"], "validate", "{check}");
    assert!(!project("unused").exists());
    let imported = mcp("nle_export", json!({"action":"import","source":project("mcp")}));
    assert_eq!(imported["isError"], false, "{imported}");
    assert_eq!(imported["structuredContent"]["source_format"], "fcpxml");
    assert_eq!(imported["structuredContent"]["clip_count"], 1);
}

#[test]
fn relocated_binary_serves_mcp_acp_and_a2a_together() {
    let (reloc, _serve, port, key, advertised) =
        start_relocated_serve("all-three", [true, true, true]);
    assert_eq!(
        advertised,
        vec![
            format!("http://127.0.0.1:{port}/mcp"),
            format!("http://127.0.0.1:{port}/acp"),
            format!("http://127.0.0.1:{port}/a2a"),
        ]
    );
    assert!(reloc.0.join("data").join("server.key").is_file());
    assert!(
        !reloc.0.join("data").join("harness-v2.key").exists(),
        "fresh server must write neutral server.key, never legacy harness-v2.key"
    );

    // 1. MCP ping + strict tools/list verification (zero loose additionalProperties:true tools).
    let ping = call(port, &key, "/mcp", "ping", json!({}));
    assert_eq!(ping["result"], json!({}));
    let listed = call(port, &key, "/mcp", "tools/list", json!({}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools array");
    assert!(!tools.is_empty());
    let loose: Vec<&str> = tools
        .iter()
        .filter(|tool| tool["inputSchema"]["additionalProperties"] != json!(false))
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        loose.is_empty(),
        "every MCP tool must enforce additionalProperties:false; loose={loose:?}"
    );
    assert!(
        tools.iter().any(|t| t["name"] == "settings_describe"),
        "settings_describe must be advertised in tools/list"
    );

    // 2. ACP initialize (clientCapabilities + version negotiation), session/new, strict prompts.
    let hello = call(
        port,
        &key,
        "/acp",
        "initialize",
        json!({
            "protocolVersion": "1",
            "clientCapabilities": {"fs": {"readTextFile": true}},
            "clientInfo": {"name": "harness", "version": "1"}
        }),
    );
    assert_eq!(hello["result"]["protocolVersion"], "1");
    assert_eq!(hello["result"]["supportedProtocolVersions"], json!(["1"]));
    assert_eq!(hello["result"]["serverInfo"]["name"], "disc-library");

    let bad_ver = call(
        port,
        &key,
        "/acp",
        "initialize",
        json!({"protocolVersion": "999"}),
    );
    assert_eq!(bad_ver["error"]["code"], -32602, "{bad_ver}");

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

    // settings.describe parity over ACP.
    let acp_desc = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "{\"operation\": \"settings.describe\"}"}]}),
    );
    assert_eq!(acp_desc["result"]["stopReason"], "end_turn", "{acp_desc}");
    let desc_rows: Value =
        serde_json::from_str(acp_desc["result"]["content"][0]["text"].as_str().unwrap())
            .expect("settings.describe parses");
    assert!(desc_rows.is_array() && !desc_rows.as_array().unwrap().is_empty());

    // Strict envelope & parameter validation errors must return -32602 (never silent success or -32603).
    let bogus_top_key = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "{\"operation\": \"get_capabilities\", \"args\": {\"bogus\": 1}}"}]}),
    );
    assert_eq!(bogus_top_key["error"]["code"], -32602, "{bogus_top_key}");

    let bad_upload_args = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "{\"operation\": \"begin_upload\", \"arguments\": {\"size\": -1}}"}]}),
    );
    assert_eq!(bad_upload_args["error"]["code"], -32602, "{bad_upload_args}");

    let bad_mime = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "describe"}, {"type": "image", "data": "AAAA", "mimeType": 123}]}),
    );
    assert_eq!(bad_mime["error"]["code"], -32602, "{bad_mime}");

    let bad_resource = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": id, "prompt": [{"type": "text", "text": "describe"}, {"type": "resource", "resource": {"uri": "file:///a", "extra": true}}]}),
    );
    assert_eq!(bad_resource["error"]["code"], -32602, "{bad_resource}");

    // Duplicate JSON keys rejected on /acp and /a2a.
    for ep in ["/acp", "/a2a"] {
        let dup_raw = post(
            port,
            &key,
            ep,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","method":"initialize","params":{}}"#,
        );
        let dup: Value = serde_json::from_str(&dup_raw).expect("dup error JSON");
        assert_eq!(dup["error"]["code"], -32602, "{ep}: {dup}");
    }

    // Closed AI path refuses in its own scope (-32603).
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

    // 3. A2A Agent Card discovery, version negotiation, v0.3 Message, Task.id, tasks/get, tasks/cancel, message/stream.
    for card_path in ["/.well-known/agent-card.json", "/.well-known/agent.json"] {
        let (status, head, payload) = http_raw(port, &key, "GET", card_path, "", "");
        assert_eq!(status, 200, "{card_path} -> {status} {payload}");
        assert!(head.contains("A2A-Version: 0.3"), "{head}");
        let card: Value = serde_json::from_str(&payload).expect("agent card parses");
        assert_eq!(card["name"], "disc-library");
        assert_eq!(card["protocolVersion"], "0.3");
        assert_eq!(card["supportedVersions"], json!(["0.3", "0.2"]));
    }

    let (bad_a2a_ver_status, _, _) = http_raw(
        port,
        &key,
        "POST",
        "/a2a",
        "Content-Type: application/json\r\nA2A-Version: 9.9\r\n",
        r#"{"jsonrpc":"2.0","id":1,"method":"tasks/get","params":{"id":"x"}}"#,
    );
    assert_eq!(bad_a2a_ver_status, 400);

    let task = call(
        port,
        &key,
        "/a2a",
        "message/send",
        json!({
            "message": {
                "kind": "message",
                "role": "user",
                "messageId": "m-1",
                "contextId": "ctx-e2e-1",
                "parts": [{
                    "kind": "text",
                    "text": "{\"operation\": \"settings.describe\"}",
                    "metadata": {"source": "e2e"}
                }]
            }
        }),
    );
    assert_eq!(task["result"]["kind"], "task", "{task}");
    assert_eq!(task["result"]["status"]["state"], "completed");
    assert_eq!(task["result"]["contextId"], "ctx-e2e-1");
    let task_id = task["result"]["id"]
        .as_str()
        .unwrap_or_else(|| panic!("standard Task.id must be present: {task}"))
        .to_owned();
    assert!(!task_id.is_empty());
    let text = task["result"]["artifacts"][0]["parts"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("the artifact carries text: {task}"));
    let a2a_desc: Value = serde_json::from_str(text).expect("a2a settings.describe parses");
    assert!(a2a_desc.is_array());

    let got = call(port, &key, "/a2a", "tasks/get", json!({"id": task_id}));
    assert_eq!(got["result"]["id"], task_id, "{got}");
    assert_eq!(got["result"]["status"]["state"], "completed");

    let cancel_done = call(port, &key, "/a2a", "tasks/cancel", json!({"id": task_id}));
    assert_eq!(cancel_done["error"]["code"], -32002, "{cancel_done}");

    let (stream_status, stream_head, stream_body) = http_raw(
        port,
        &key,
        "POST",
        "/a2a",
        "Content-Type: application/json\r\nA2A-Version: 0.3\r\n",
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "message/stream",
            "params": {
                "message": {
                    "kind": "message",
                    "role": "user",
                    "messageId": "m-stream",
                    "parts": [{"kind": "text", "text": "{\"operation\": \"get_capabilities\"}"}]
                }
            }
        })
        .to_string(),
    );
    assert_eq!(stream_status, 200);
    assert!(stream_head.contains("text/event-stream"), "{stream_head}");
    assert!(stream_body.contains("\"status-update\""), "{stream_body}");
    assert!(stream_body.contains("\"artifact-update\""), "{stream_body}");
    assert!(stream_body.contains("\"completed\""), "{stream_body}");
}

#[test]
fn switched_off_endpoints_refuse_scoped_and_never_advertise_mcp_when_off() {
    // 1. MCP-only: advertises /mcp only, refuses ACP/A2A and Agent Card.
    let (_reloc1, _serve1, port1, key1, adv1) =
        start_relocated_serve("mcp-only", [true, false, false]);
    assert_eq!(adv1, vec![format!("http://127.0.0.1:{port1}/mcp")]);
    let ping = call(port1, &key1, "/mcp", "ping", json!({}));
    assert_eq!(ping["result"], json!({}));
    let acp_off = call(port1, &key1, "/acp", "initialize", json!({"protocolVersion": "1"}));
    assert_eq!(acp_off["error"]["code"], -32601);
    assert_eq!(
        acp_off["error"]["message"],
        json!("The ACP endpoint is switched off")
    );
    let a2a_off = call(
        port1,
        &key1,
        "/a2a",
        "message/send",
        json!({"message": {"role": "user", "messageId": "m-1", "parts": [{"kind": "text", "text": "x"}]}}),
    );
    assert_eq!(a2a_off["error"]["code"], -32601);
    assert_eq!(
        a2a_off["error"]["message"],
        json!("The A2A endpoint is switched off")
    );
    let (card_status, _, _) = http_raw(port1, &key1, "GET", "/.well-known/agent-card.json", "", "");
    assert_eq!(card_status, 404);

    // 2. MCP OFF, ACP+A2A ON: banner must NEVER mention /mcp!
    let (_reloc2, _serve2, port2, key2, adv2) =
        start_relocated_serve("agents-only", [false, true, true]);
    assert_eq!(
        adv2,
        vec![
            format!("http://127.0.0.1:{port2}/acp"),
            format!("http://127.0.0.1:{port2}/a2a"),
        ]
    );
    assert!(
        adv2.iter().all(|line| !line.contains("/mcp")),
        "switched-off /mcp must never be advertised: {adv2:?}"
    );
    let mcp_off = call(port2, &key2, "/mcp", "ping", json!({}));
    assert_eq!(mcp_off["error"]["code"], -32601);
    assert_eq!(
        mcp_off["error"]["message"],
        json!("The MCP endpoint is switched off")
    );
    let acp_ok = call(port2, &key2, "/acp", "initialize", json!({"protocolVersion": "1"}));
    assert_eq!(acp_ok["result"]["protocolVersion"], "1");
    let (card_ok, _, _) = http_raw(port2, &key2, "GET", "/.well-known/agent-card.json", "", "");
    assert_eq!(card_ok, 200);
}

#[test]
fn live_ai_provider_supports_vision_oauth_refresh_and_acp_cancel() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("mock AI listener binds");
    let ai_port = listener.local_addr().unwrap().port();
    let stop_ai = Arc::new(AtomicBool::new(false));
    let slow_entered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let oauth_refresh_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let stop_flag = stop_ai.clone();
    let slow_flag = slow_entered.clone();
    let refresh_flag = oauth_refresh_count.clone();

    let ai_thread = thread::spawn(move || {
        let _ = listener.set_nonblocking(true);
        while !stop_flag.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                thread::sleep(Duration::from_millis(10));
                continue;
            };
            let stop_inner = stop_flag.clone();
            let slow_inner = slow_flag.clone();
            let refresh_inner = refresh_flag.clone();
            thread::spawn(move || {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut content_len = 0usize;
                let mut head_end = None;
                loop {
                    let Ok(n) = stream.read(&mut buf) else { break };
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if head_end.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            head_end = Some(pos + 4);
                            let head = String::from_utf8_lossy(&raw[..pos]);
                            for line in head.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = head_end {
                        if raw.len() >= end + content_len {
                            break;
                        }
                    }
                }
                let Some(end) = head_end else { return };
                let head = String::from_utf8_lossy(&raw[..end - 4]).into_owned();
                let body = String::from_utf8_lossy(&raw[end..]).into_owned();
                let path = head
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let auth = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim().eq_ignore_ascii_case("authorization").then(|| v.trim().to_owned())
                    })
                    .unwrap_or_default();

                let (status, reply_body) = match path {
                    "/oauth/token" => {
                        let count = refresh_inner.fetch_add(1, Ordering::Relaxed);
                        if count == 0 && body.contains("refresh_token=r-1") {
                            (
                                "200 OK",
                                json!({
                                    "access_token": "fresh-tok-42",
                                    "refresh_token": "r-2",
                                    "token_type": "Bearer",
                                    "expires_at": 4_102_444_800u64
                                })
                                .to_string(),
                            )
                        } else {
                            (
                                "400 Bad Request",
                                json!({"error": "rotating_refresh_token_already_burned"}).to_string(),
                            )
                        }
                    }
                    "/v1/text" => {
                        if body.contains("SLOW_CANCEL_PROBE") {
                            slow_inner.fetch_add(1, Ordering::Relaxed);
                            let deadline = Instant::now() + Duration::from_secs(10);
                            while Instant::now() < deadline && !stop_inner.load(Ordering::Relaxed) {
                                thread::sleep(Duration::from_millis(25));
                            }
                            ("200 OK", json!({"text": "LATE_REPLY"}).to_string())
                        } else if auth != "Bearer fresh-tok-42" {
                            (
                                "401 Unauthorized",
                                json!({"error": format!("bad auth: {auth}")}).to_string(),
                            )
                        } else {
                            ("200 OK", json!({"text": "OAUTH_TEXT_OK"}).to_string())
                        }
                    }
                    "/v1/vision" => {
                        let parsed: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                        let content = parsed["messages"][0]["content"].as_str().unwrap_or("");
                        if content.contains("data:image/png;base64,") {
                            (
                                "200 OK",
                                json!({"choices": [{"message": {"content": "VISION_OK"}}]}).to_string(),
                            )
                        } else {
                            (
                                "400 Bad Request",
                                json!({"error": format!("missing image data URI in {body}")}).to_string(),
                            )
                        }
                    }
                    _ => ("404 Not Found", json!({"error": path}).to_string()),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply_body}",
                    reply_body.len()
                );
            });
        }
    });

    let (reloc, _serve, port, key, _adv) = start_relocated_serve_with_setup(
        "live-ai-vision-oauth-cancel",
        [false, true, true],
        |data_dir| {
            let providers = json!({
                "enabled": true,
                "providers": [
                    {
                        "id": "oauth-text",
                        "kind": "oauth",
                        "url": format!("http://127.0.0.1:{ai_port}"),
                        "path": "/v1/text",
                        "capabilities": ["text"],
                        "priority": 1,
                        "token": {
                            "access_token": "expired-tok",
                            "refresh_token": "r-1",
                            "token_type": "Bearer",
                            "expires_at": 1
                        },
                        "token_url": format!("http://127.0.0.1:{ai_port}/oauth/token"),
                        "client_id": "disc-lib"
                    },
                    {
                        "id": "vision-only",
                        "kind": "chat",
                        "url": format!("http://127.0.0.1:{ai_port}"),
                        "path": "/v1/vision",
                        "capabilities": ["vision"],
                        "priority": 2
                    }
                ]
            });
            std::fs::write(data_dir.join("providers.json"), providers.to_string())
                .expect("providers.json writes");
        },
    );

    // 1. Open ACP session and send text prompt -> triggers OAuth token refresh and succeeds!
    let sid = call(port, &key, "/acp", "session/new", json!({}))["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_owned();
    let text_reply = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": sid, "prompt": [{"type": "text", "text": "hello text"}]}),
    );
    assert_eq!(
        text_reply["result"]["content"][0]["text"],
        json!("OAUTH_TEXT_OK"),
        "{text_reply}"
    );
    assert_eq!(
        oauth_refresh_count.load(Ordering::Relaxed),
        1,
        "expired OAuth token must refresh once"
    );
    // Verify the rotated OAuth token was persisted back to providers.json on disk
    // and that a second live prompt succeeds without reusing the burned r-1 token.
    let persisted: Value = serde_json::from_str(
        &std::fs::read_to_string(reloc.0.join("data").join("providers.json"))
            .expect("providers.json readable"),
    )
    .expect("providers.json valid JSON");
    assert_eq!(persisted["providers"][0]["token"]["access_token"], "fresh-tok-42");
    assert_eq!(persisted["providers"][0]["token"]["refresh_token"], "r-2");
    let text_reply_2 = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({"sessionId": sid, "prompt": [{"type": "text", "text": "hello again"}]}),
    );
    assert_eq!(
        text_reply_2["result"]["content"][0]["text"],
        json!("OAUTH_TEXT_OK"),
        "{text_reply_2}"
    );
    assert_eq!(
        oauth_refresh_count.load(Ordering::Relaxed),
        1,
        "second prompt must reuse persisted refreshed token without burning refresh token again"
    );

    // 2. ACP image prompt selects the vision-only provider and passes data:image/png;base64,...!
    let b64_img = B64.encode(b"\x89PNG\r\n\x1a\n");
    let acp_vision = call(
        port,
        &key,
        "/acp",
        "session/prompt",
        json!({
            "sessionId": sid,
            "prompt": [
                {"type": "text", "text": "describe image"},
                {"type": "image", "data": b64_img, "mimeType": "image/png"}
            ]
        }),
    );
    assert_eq!(
        acp_vision["result"]["content"][0]["text"],
        json!("VISION_OK"),
        "{acp_vision}"
    );

    // 3. A2A inline file.bytes image part also routes to Capability::Vision!
    let a2a_vision = call(
        port,
        &key,
        "/a2a",
        "message/send",
        json!({
            "message": {
                "kind": "message",
                "role": "user",
                "messageId": "m-vis",
                "parts": [
                    {"kind": "text", "text": "describe image"},
                    {"kind": "file", "file": {"bytes": b64_img, "mimeType": "image/png"}}
                ]
            }
        }),
    );
    assert_eq!(
        a2a_vision["result"]["artifacts"][0]["parts"][0]["text"],
        json!("VISION_OK"),
        "{a2a_vision}"
    );

    // 4. Two overlapping live ACP session/prompt calls on the SAME sessionId are
    // BOTH aborted promptly by a single session/cancel notification.
    let cancel_key_1 = key.clone();
    let cancel_sid_1 = sid.clone();
    let prompt_thread_1 = thread::spawn(move || {
        call(
            port,
            &cancel_key_1,
            "/acp",
            "session/prompt",
            json!({"sessionId": cancel_sid_1, "prompt": [{"type": "text", "text": "SLOW_CANCEL_PROBE 1"}]}),
        )
    });
    let cancel_key_2 = key.clone();
    let cancel_sid_2 = sid.clone();
    let prompt_thread_2 = thread::spawn(move || {
        call(
            port,
            &cancel_key_2,
            "/acp",
            "session/prompt",
            json!({"sessionId": cancel_sid_2, "prompt": [{"type": "text", "text": "SLOW_CANCEL_PROBE 2"}]}),
        )
    });
    let wait_start = Instant::now();
    while slow_entered.load(Ordering::Relaxed) < 2 && wait_start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(15));
    }
    assert!(
        slow_entered.load(Ordering::Relaxed) >= 2,
        "both overlapping slow AI probes must have started before cancellation"
    );
    let (notif_status, _, notif_body) = http_raw(
        port,
        &key,
        "POST",
        "/acp",
        "Content-Type: application/json\r\n",
        &json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": sid}
        })
        .to_string(),
    );
    assert_eq!(notif_status, 202);
    assert!(notif_body.is_empty());
    let t_cancel = Instant::now();
    let cancelled_1 = prompt_thread_1.join().unwrap();
    let cancelled_2 = prompt_thread_2.join().unwrap();
    assert_eq!(cancelled_1["result"]["stopReason"], "cancelled", "{cancelled_1}");
    assert_eq!(cancelled_2["result"]["stopReason"], "cancelled", "{cancelled_2}");
    assert!(
        t_cancel.elapsed() < Duration::from_secs(3),
        "overlapping cancellation must abort both turns promptly"
    );

    // 5. Live A2A message/stream slow task canceled mid-flight via tasks/cancel
    // emits final `canceled` SSE status and stays strictly `canceled` on tasks/get.
    let mut sse_stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect A2A SSE");
    sse_stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("SSE timeout");
    let sse_payload = json!({
        "jsonrpc": "2.0",
        "id": 91,
        "method": "message/stream",
        "params": {
            "message": {
                "kind": "message",
                "role": "user",
                "messageId": "m-slow-sse",
                "parts": [{"kind": "text", "text": "SLOW_CANCEL_PROBE SSE"}]
            }
        }
    })
    .to_string();
    write!(
        sse_stream,
        "POST /a2a HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse_payload}",
        sse_payload.len()
    )
    .expect("write A2A SSE request");
    let mut reader = BufReader::new(sse_stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("SSE HTTP status");
    assert!(status_line.contains("200"), "SSE status: {status_line}");
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).expect("SSE header");
        if h == "\r\n" || h.is_empty() {
            break;
        }
    }
    let mut first_evt_line = String::new();
    while !first_evt_line.starts_with("data: ") {
        first_evt_line.clear();
        let n = reader.read_line(&mut first_evt_line).expect("first SSE data");
        assert!(n > 0, "expected working status-update SSE event");
    }
    let working_evt: Value =
        serde_json::from_str(first_evt_line.trim_start_matches("data: ").trim())
            .expect("valid SSE working JSON");
    assert_eq!(working_evt["result"]["status"]["state"], "working");
    let sse_task_id = working_evt["result"]["taskId"]
        .as_str()
        .expect("taskId")
        .to_owned();

    let t_a2a_cancel = Instant::now();
    let cancel_res = call(port, &key, "/a2a", "tasks/cancel", json!({"id": sse_task_id}));
    assert_eq!(cancel_res["result"]["status"]["state"], "canceled", "{cancel_res}");

    let mut rest_sse = String::new();
    reader.read_to_string(&mut rest_sse).expect("read remaining SSE");
    assert!(
        t_a2a_cancel.elapsed() < Duration::from_secs(3),
        "A2A tasks/cancel must abort live SSE stream promptly"
    );
    let final_events: Vec<Value> = rest_sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|j| serde_json::from_str::<Value>(j).ok())
        .collect();
    assert!(
        final_events
            .iter()
            .any(|e| e["result"]["status"]["state"] == "canceled" && e["result"]["final"] == true),
        "SSE must emit final canceled status-update, got: {final_events:?}"
    );
    assert!(
        !final_events
            .iter()
            .any(|e| e["result"]["status"]["state"] == "completed"),
        "canceled SSE task must never emit completed: {final_events:?}"
    );
    let after_get = call(port, &key, "/a2a", "tasks/get", json!({"id": sse_task_id}));
    assert_eq!(after_get["result"]["status"]["state"], "canceled", "{after_get}");
    assert_eq!(after_get["result"]["artifacts"].as_array().unwrap().len(), 0);

    stop_ai.store(true, Ordering::Relaxed);
    let _ = ai_thread.join();
}

#[test]
fn daemon_settings_cli_legacy_key_migration_and_all_off_refusal() {
    let dir = TempDir(scratch_dir("cli-settings-migration"));
    let data_dir = dir.0.join("data");
    std::fs::create_dir_all(&data_dir).expect("data dir creates");
    let copied_bin = copy_relocated_binary(&dir.0);

    // 1. All-off --serve refuses cleanly.
    write_settings(&data_dir, [false, false, false]);
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let output = Command::new(&copied_bin)
        .args(["--serve", &port.to_string()])
        .env("DISC_LIBRARY_DATA", &data_dir)
        .output()
        .expect("spawn --serve");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Enable MCP, ACP or A2A in Connections first"),
        "refusal names the fix: {stderr}"
    );

    // 2. CLI --settings-get / --settings-set for daemon.acp and daemon.a2a syncs both stores.
    for key_name in ["daemon.acp", "daemon.a2a"] {
        let get_out = Command::new(&copied_bin)
            .args(["--settings-get", key_name])
            .env("DISC_LIBRARY_DATA", &data_dir)
            .output()
            .expect("settings-get runs");
        assert!(
            get_out.status.success(),
            "settings-get {key_name} failed: {}",
            String::from_utf8_lossy(&get_out.stderr)
        );
        let row: Value = serde_json::from_slice(&get_out.stdout).expect("settings-get JSON");
        assert_eq!(row["key"], key_name);
        assert_eq!(row["value"], false);
    }

    let set_acp = Command::new(&copied_bin)
        .args(["--settings-set", "daemon.acp=true"])
        .env("DISC_LIBRARY_DATA", &data_dir)
        .output()
        .expect("settings-set daemon.acp runs");
    assert!(
        set_acp.status.success(),
        "settings-set daemon.acp failed: {}",
        String::from_utf8_lossy(&set_acp.stderr)
    );

    // 3. Bounded legacy key migration: pre-seed harness-v2.key, verify --serve migrates to server.key.
    let legacy_key = "a".repeat(64);
    std::fs::write(data_dir.join("harness-v2.key"), &legacy_key).expect("seed legacy key");
    let mut child = ChildGuard(
        Command::new(&copied_bin)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", &data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve after daemon.acp=true"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("read banner");
    assert_eq!(line.trim(), format!("http://127.0.0.1:{port}/acp"));
    let migrated = std::fs::read_to_string(data_dir.join("server.key"))
        .expect("server.key created via bounded legacy migration");
    assert_eq!(migrated.trim(), legacy_key);
    let hello = call(port, &legacy_key, "/acp", "initialize", json!({"protocolVersion": "1"}));
    assert_eq!(hello["result"]["protocolVersion"], "1");
}

#[test]
fn served_broadcast_scheduler_runs_automatically_and_studio_accepts_all_parity_sources() {
    let (reloc, _server, port, key, _) = start_relocated_serve("broadcast-auto-sched", [true, false, false]);
    let mcp = |name: &str, arguments: Value| {
        call(
            port,
            &key,
            "/mcp",
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        )["result"]
            .clone()
    };

    // 1. Background recurring timer scheduler is automatically running inside --serve (P1-02).
    let status = mcp("broadcast_capture", json!({"action": "status"}));
    assert_eq!(status["isError"], false, "{status}");
    assert_eq!(
        status["structuredContent"]["scheduler"]["running"],
        json!(true),
        "headless --serve must run the automatic recurring timer scheduler: {status}"
    );

    // 2. Scoped failure isolation: a failing widget or invalid broadcast call must not degrade unrelated routes (P1-06).
    let bad = mcp("broadcast_capture", json!({"action": "station_add"}));
    assert_eq!(bad["isError"], true);
    let ok_nle = mcp("nle_export", json!({"action": "formats"}));
    assert_eq!(ok_nle["isError"], false, "{ok_nle}");

    // 3. Studio source_switch accepts Game, Text, Browser, and Image sources end-to-end (P1-07).
    let img_path = reloc.0.join("badge.ppm");
    std::fs::write(&img_path, b"P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff").unwrap();
    for (kind, id) in [
        ("game", "game:fullscreen"),
        ("text", "text:On Air"),
        ("browser", "html:<h1>Ticker</h1>"),
        ("image", img_path.to_str().unwrap()),
    ] {
        let sw = mcp("source_switch", json!({"kind": kind, "id": id, "layer": format!("layer-{kind}")}));
        assert_eq!(sw["isError"], false, "source_switch {kind} failed: {sw}");
    }
}
