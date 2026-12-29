//! The autopilot and the automatic workflow, end to end on real files.
//!
//! Every check drives the shipped program: the command line, the served RPC
//! and the settings store. Each one reads back what the run wrote, so a green
//! run means the decision reached the disk and the disk gave it back.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

/// The declaration the operations panel reads its controls from.
const OPERATIONS_WIDGET: &str = "design/widgets/widget.disc-library.operations.dzv3";

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A private data folder for one run, removed when the run ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = std::env::temp_dir().join(format!(
            "autopilot-{label}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = [""; 16];
        rows[9] = "true";
        let settings = format!(
            "{}\nadv.serve_acp=true\nadv.serve_a2a=true",
            rows.join("\n")
        );
        fs::write(path.join("settings"), settings).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.0);
        command.env_remove("DISC_LIBRARY_AUTOPILOT_PEER_ACCESS");
        command.current_dir(&self.0);
        command
    }

    /// A real MPEG-2 elementary stream the container survey reads.
    fn clip(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        });
        assert!(bytes.len() > 100, "the generated clip is empty");
        fs::write(&path, bytes).unwrap();
        path
    }

    /// The receipt journal the autopilot appends one line to per decision.
    fn journal(&self) -> PathBuf {
        self.path("autopilot-receipts.log")
    }

    /// The decision documents the autopilot keeps, one per subject.
    fn documents(&self) -> Vec<PathBuf> {
        let store = self.path("autopilot");
        let mut found = match fs::read_dir(&store) {
            Ok(entries) => entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .collect::<Vec<_>>(),
            Err(_) => Vec::new(),
        };
        found.sort();
        found
    }

    /// The finished work the engine filed, one folder per subject.
    fn filed(&self) -> Vec<PathBuf> {
        let root = self.path("Library");
        let mut found = match fs::read_dir(&root) {
            Ok(entries) => entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .collect::<Vec<_>>(),
            Err(_) => Vec::new(),
        };
        found.sort();
        found
    }

    /// Run the shipped program and read its JSON answer.
    fn cli(&self, args: &[&str]) -> Value {
        let output = self.command().args(args).output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout).to_string();
        assert!(
            output.status.success(),
            "disc-library {args:?} failed: {}{text}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("disc-library {args:?} did not answer JSON: {e}\n{text}"))
    }

    /// Run the shipped program and read the refusal it answers with.
    fn refused(&self, args: &[&str]) -> String {
        let output = self.command().args(args).output().unwrap();
        assert!(
            !output.status.success(),
            "disc-library {args:?} was accepted: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).to_string()
    }

    /// Ask the autopilot operation one question.
    fn autopilot(&self, request: Value) -> Value {
        let text = request.to_string();
        self.cli(&["--autopilot", &text])
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The hex encoding of a digest.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from_digit((byte >> 4) as u32, 16).unwrap_or('0'));
        out.push(char::from_digit((byte & 0x0f) as u32, 16).unwrap_or('0'));
    }
    out
}

/// The canonical content digest of a declaration: the body without its
/// `content_digest` field, serialized as compact JSON with sorted object keys,
/// hashed with SHA-256 and prefixed with the algorithm name.
fn declared_digest(text: &str) -> String {
    let mut document: Value = serde_json::from_str(text).unwrap();
    if let Value::Object(map) = &mut document {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&document).unwrap();
    format!("sha256:{}", hex(&Sha256::digest(canonical.as_bytes())))
}

/// A running `--serve` server over the same data folder.
struct Rpc {
    server: Child,
    addr: String,
    key: String,
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.server.kill();
        let _ = self.server.wait();
    }
}

impl Rpc {
    fn start(scratch: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let server = scratch
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut rpc = Self {
            server,
            addr: format!("127.0.0.1:{port}"),
            key: String::new(),
        };
        let mut reader = BufReader::new(rpc.server.stdout.take().unwrap());
        for path in ["mcp", "acp", "a2a"] {
            let mut endpoint = String::new();
            reader.read_line(&mut endpoint).unwrap();
            assert_eq!(endpoint.trim(), format!("http://{}/{path}", rpc.addr));
        }
        rpc.key = fs::read_to_string(scratch.path("server.key")).unwrap();
        rpc
    }

    fn reply(&self, path: &str, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /{path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn call(&self, method: &str, params: Value) -> Value {
        let envelope = self.reply("mcp", method, params);
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }

    /// Call one served tool and read its structured answer.
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name": name, "arguments": {"input": input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }

    /// The names the served catalog offers.
    fn listed(&self) -> Vec<String> {
        let result = self.call("tools/list", json!({}));
        result["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }
}

/// The row the settings catalog describes for one operation.
fn described(scratch: &Scratch, key: &str) -> Value {
    let described = scratch.cli(&["--settings-describe"]);
    described
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == key)
        .cloned()
        .unwrap_or_else(|| panic!("the settings catalog does not describe {key}"))
}

#[test]
fn the_autopilot_is_a_catalog_operation_on_every_surface() {
    let scratch = Scratch::new("catalog");

    let row = described(&scratch, "autopilot");
    assert_eq!(row["value"], json!(r#"{"peer_access":true}"#));
    assert_eq!(row["default"], json!(r#"{"peer_access":true}"#));

    let help = String::from_utf8_lossy(&scratch.command().arg("--help").output().unwrap().stdout)
        .to_string();
    assert!(help.contains("--autopilot JSON"), "{help}");

    let rpc = Rpc::start(&scratch);
    assert!(
        rpc.listed().iter().any(|name| name == "autopilot"),
        "the served catalog does not offer the autopilot"
    );

    // The operations panel reads its controls from the shipped declaration,
    // and the digest binds the document to what it declares.
    let text =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(OPERATIONS_WIDGET)).unwrap();
    let widget: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        declared_digest(&text),
        widget["content_digest"].as_str().unwrap()
    );
    let control = &widget["controls"]["autopilot"];
    assert_eq!(control["label"], "Autopilot");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|action| action.as_str().unwrap())
        .collect();
    assert_eq!(
        actions,
        ["status", "propose", "accept", "execute", "plan", "undo"]
    );
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert!(fields.contains(&"source:path"), "{fields:?}");
    assert!(fields.contains(&"peer_access:bool"), "{fields:?}");
    assert!(fields.contains(&"proposal_id:text"), "{fields:?}");
    assert!(fields.contains(&"execute:bool"), "{fields:?}");
}

#[test]
fn a_plan_measures_a_real_file_files_the_work_and_writes_its_receipt() {
    let scratch = Scratch::new("plan");
    let clip = scratch.clip("Holiday Movie.m2v");

    let answer = scratch.autopilot(json!({"action": "plan", "source": clip}));
    assert_eq!(answer["action"], "plan");
    assert_eq!(answer["file"], json!(clip.display().to_string()));
    assert_eq!(answer["source"], "deterministic");
    assert_eq!(answer["peer_access"], true);

    // The measurement is the real container survey of the real file: the
    // receipt carries the geometry the file states and nothing else.
    let plan = &answer["plan"];
    let compute = &answer["compute"];
    assert!(compute["cpu_cores"].as_u64().unwrap() >= 1);
    assert!(compute["worker_threads"].as_u64().unwrap() >= 1);
    let hw_avail = compute["hardware_encoder_available"].as_bool().unwrap();
    let expected_encoder = if hw_avail { "hardware" } else { "software" };
    assert_eq!(plan["label"], "Holiday Movie");
    assert_eq!(plan["source_class"], "broadcast");
    assert_eq!(plan["tier"], "faithful");
    assert_eq!(plan["target"], "1080p");
    assert_eq!(plan["chaptering"], "none");
    assert_eq!(plan["encoder"], expected_encoder);
    assert_eq!(plan["output_format"], "mp4");
    assert_eq!(plan["destination"], json!("Broadcasts/Holiday Movie"));
    assert_eq!(
        answer["receipt"],
        json!("broadcast, 32 lines -> faithful 1080p, save to Broadcasts/Holiday Movie")
    );
    assert_eq!(answer["delivery"]["height"], 1080);
    assert_eq!(answer["delivery"]["hardware_encoder"], hw_avail);

    // The filing the decision put in force exists on disk.
    let destination = PathBuf::from(answer["destination"].as_str().unwrap());
    assert!(destination.is_dir(), "the filing was not created");
    assert_eq!(
        destination,
        scratch
            .path("Library")
            .join("Broadcasts")
            .join("Holiday Movie")
    );

    // The receipt journal carries the decision, and the decision document
    // beside it is the very answer the caller was given.
    let journal = fs::read_to_string(scratch.journal()).unwrap();
    let lines: Vec<&str> = journal.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(lines.len(), 1, "the journal holds {journal}");
    let filed: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(filed["subject"], "Holiday Movie");
    assert_eq!(filed["receipt"], answer["receipt"]);
    assert_eq!(filed["plan"], *plan);
    assert_eq!(filed["destination"], json!("Broadcasts/Holiday Movie"));
    assert_eq!(filed["created"], true);
    assert_eq!(filed["previous"], Value::Null);

    let documents = scratch.documents();
    assert_eq!(documents.len(), 1);
    assert_eq!(
        documents[0],
        scratch.path("autopilot").join("Holiday Movie.json")
    );
    let kept: Value = serde_json::from_str(&fs::read_to_string(&documents[0]).unwrap()).unwrap();
    let mut expected = answer.as_object().unwrap().clone();
    expected.remove("decision_document");
    assert_eq!(kept, Value::Object(expected));
    assert_eq!(
        answer["decision_document"],
        json!(documents[0].display().to_string())
    );
}

#[test]
fn the_served_tool_and_the_command_line_agree_on_one_file() {
    let scratch = Scratch::new("parity");
    let clip = scratch.clip("Agreement.m2v");

    let rpc = Rpc::start(&scratch);
    let served = rpc.tool(
        "autopilot",
        json!({"action": "plan", "source": clip.display().to_string()}),
    );
    let asked = scratch.autopilot(json!({"action": "plan", "source": clip}));

    for key in [
        "action",
        "source",
        "file",
        "subject",
        "plan",
        "destination",
        "receipt",
    ] {
        assert_eq!(
            served[key], asked[key],
            "{key} differs between the served tool and the command line"
        );
    }
    assert_eq!(served["decision_document"], asked["decision_document"]);

    // Both runs filed the same subject and wrote one decision document.
    assert_eq!(scratch.filed().len(), 1);
    assert_eq!(scratch.documents().len(), 1);
    let journal = fs::read_to_string(scratch.journal()).unwrap();
    assert_eq!(journal.lines().filter(|line| !line.is_empty()).count(), 2);
}

#[test]
fn the_peer_access_setting_is_persisted_and_honoured() {
    let scratch = Scratch::new("peer-access");
    let clip = scratch.clip("Closed Door.m2v");

    scratch.cli(&["--settings-set", r#"autopilot={"peer_access":false}"#]);
    let saved = scratch.cli(&["--settings-get", "autopilot"])["value"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        serde_json::from_str::<Value>(&saved).unwrap(),
        json!({"peer_access": false})
    );

    let closed = scratch.autopilot(json!({"action": "plan", "source": clip.clone()}));
    assert_eq!(closed["peer_access"], false);
    assert_eq!(closed["peer_ready"], false);

    scratch.cli(&["--settings-set", r#"autopilot={"peer_access":true}"#]);
    let opened = scratch.autopilot(json!({"action": "plan", "source": clip}));
    assert_eq!(opened["peer_access"], true);

    // The saved setting survives a read of the catalog it was written to.
    let row = described(&scratch, "autopilot");
    assert_eq!(row["value"], json!(r#"{"peer_access":true}"#));
}

#[test]
fn undo_takes_the_last_decision_back() {
    let scratch = Scratch::new("undo");
    let clip = scratch.clip("Taken Back.m2v");

    let answer = scratch.autopilot(json!({"action": "plan", "source": clip}));
    let destination = PathBuf::from(answer["destination"].as_str().unwrap());
    assert!(destination.is_dir());
    assert_eq!(scratch.documents().len(), 1);

    let undone = scratch.autopilot(json!({"action": "undo"}));
    assert_eq!(undone["action"], "undo");
    assert_eq!(undone["undone"], "Taken Back");
    assert_eq!(undone["receipt"], json!("undid the filing of Taken Back"));
    assert_eq!(undone["removed"], json!(destination.display().to_string()));
    // Nothing was in force before the decision, so there is nothing to put back.
    assert_eq!(undone["restored"], Value::Null);

    assert!(!destination.exists(), "the filing outlived its undo");
    assert!(
        scratch.documents().is_empty(),
        "the decision document outlived its undo"
    );
    let journal = fs::read_to_string(scratch.journal()).unwrap();
    assert!(
        journal.lines().all(|line| line.is_empty()),
        "the receipt outlived its undo: {journal}"
    );

    let status = scratch.autopilot(json!({"action": "status"}));
    assert_eq!(status["filed"], 0);
    assert_eq!(status["plans_in_force"].as_array().unwrap().len(), 0);
}

#[test]
fn status_reports_what_the_engine_holds() {
    let scratch = Scratch::new("status");
    let clip = scratch.clip("Standing Report.m2v");

    let before = scratch.autopilot(json!({"action": "status"}));
    assert_eq!(before["action"], "status");
    assert_eq!(before["filed"], 0);
    assert_eq!(
        before["library_root"],
        json!(scratch.path("Library").display().to_string())
    );
    assert_eq!(
        before["journal"],
        json!(scratch.journal().display().to_string())
    );
    assert_eq!(
        before["store"],
        json!(scratch.path("autopilot").display().to_string())
    );

    let answer = scratch.autopilot(json!({"action": "plan", "source": clip}));
    let after = scratch.autopilot(json!({"action": "status"}));
    assert_eq!(after["filed"], 1);
    let plans = after["plans_in_force"].as_array().unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0]["subject"], "Standing Report");
    assert_eq!(plans[0]["plan"], answer["plan"]);
}

#[test]
fn the_command_line_advisor_still_plans_a_dropped_file() {
    let scratch = Scratch::new("advisor");
    let clip = scratch.clip("Dropped File.m2v");

    let planned = scratch.cli(&["--autopilot", clip.display().to_string().as_str()]);
    assert_eq!(planned["plan"]["label"], "Dropped File");
    assert_eq!(planned["source"], "deterministic");
    assert_eq!(
        planned["receipt"],
        json!("broadcast, 32 lines -> faithful 1080p, save to Broadcasts/Dropped File")
    );
    assert!(PathBuf::from(planned["destination"].as_str().unwrap()).is_dir());

    let status = scratch.autopilot(json!({"action": "status"}));
    assert_eq!(status["filed"], 1);

    let undone = scratch.cli(&["--autopilot", "--undo"]);
    assert_eq!(undone["undone"], "Dropped File");
    assert!(!PathBuf::from(undone["removed"].as_str().unwrap()).exists());
}

#[test]
fn a_refused_action_and_a_missing_source_are_reported() {
    let scratch = Scratch::new("refused");
    let clip = scratch.clip("Refused.m2v");

    let bad_action = scratch.refused(&["--autopilot", r#"{"action":"decide"}"#]);
    assert!(
        bad_action.contains("status, propose, accept, execute, plan, undo"),
        "{bad_action}"
    );

    let no_source = scratch.refused(&["--autopilot", r#"{"action":"plan"}"#]);
    assert!(no_source.contains("names no source file"), "{no_source}");

    let missing = scratch.refused(&[
        "--autopilot",
        r#"{"action":"plan","source":"/no/such/file.m2v"}"#,
    ]);
    assert!(missing.to_lowercase().contains("file"), "{missing}");

    let nothing = scratch.refused(&["--autopilot", r#"{"action":"undo"}"#]);
    assert!(nothing.contains("nothing to undo"), "{nothing}");

    // A plan that was refused wrote nothing at all.
    assert!(scratch.filed().is_empty());
    assert!(scratch.documents().is_empty());
    assert!(!scratch.journal().exists());
    assert!(clip.exists());
}

#[test]
fn agent_protocols_share_one_plan_history_and_isolate_refusals() {
    let scratch = Scratch::new("agents");
    let clip = scratch.clip("Field recording.m2v");
    // A stale design copy at the working directory must not close any endpoint.
    let widget = scratch.path(disc_library::monitor_picker::DOCUMENT_PATH);
    fs::create_dir_all(widget.parent().unwrap()).unwrap();
    fs::write(&widget, r#"{"content_digest":"stale"}"#).unwrap();
    assert_eq!(scratch.cli(&["--autopilot"])["filed"], 0);
    let rpc = Rpc::start(&scratch);
    let catalog = rpc.call("tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "autopilot")
        .unwrap();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["status", "propose", "accept", "execute", "plan", "undo"])
    );
    assert_eq!(schema["properties"]["peer_access"]["type"], "boolean");
    assert_eq!(schema["properties"]["source"]["type"], "string");
    let card = rpc.reply("a2a", "agent/card", json!({}));
    assert!(card["result"]["skills"]
        .as_array()
        .unwrap()
        .iter()
        .any(|skill| skill["id"] == "autopilot"));
    let session = rpc.reply("acp", "session/new", json!({}));
    let id = session["result"]["sessionId"]
        .as_str()
        .expect("ACP session");
    let command = |args: Value| json!({"operation":"autopilot","arguments":args}).to_string();
    let acp = |args: Value| {
        rpc.reply(
            "acp",
            "session/prompt",
            json!({
                "sessionId":id, "prompt":[{"type":"text","text":command(args)}]
            }),
        )
    };
    let a2a = |id: &str, args: Value| {
        rpc.reply(
            "a2a",
            "message/send",
            json!({
                "message":{"kind":"message","messageId":id,"role":"user",
                    "parts":[{"kind":"text","text":command(args)}]}
            }),
        )
    };
    let bad = acp(json!({"action":"plan","source":scratch.path("missing.m2v")}));
    assert!(
        bad["error"]["message"].as_str().unwrap().contains("file"),
        "{bad}"
    );
    assert!(!scratch.journal().exists());
    let plan = acp(json!({"action":"plan","source":clip,"peer_access":false}));
    assert_eq!(plan["result"]["stopReason"], "end_turn", "{plan}");
    let planned: Value =
        serde_json::from_str(plan["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(planned["subject"], "Field recording");
    assert!(Path::new(planned["decision_document"].as_str().unwrap()).is_file());
    let invalid = a2a("invalid", json!({"action":"undo","extra":true}));
    assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
    let status = rpc.call("autopilot", json!({"action":"status"}));
    assert_eq!(status["plans_in_force"][0]["plan"], planned["plan"]);
    let pair = scratch.path("connection");
    fs::write(&pair, format!("{}\n{}\n", rpc.addr, rpc.key.trim())).unwrap();
    let studio = scratch.cli(&[
        "--studio",
        pair.to_str().unwrap(),
        "autopilot",
        r#"{"action":"status"}"#,
    ]);
    assert_eq!(studio, status);
    let task = a2a("undo", json!({"input":{"action":"undo"}}));
    assert_eq!(task["result"]["status"]["state"], "completed", "{task}");
    let fetched = rpc.reply("a2a", "tasks/get", json!({"id":task["result"]["id"]}));
    let undone: Value = serde_json::from_str(
        fetched["result"]["artifacts"][0]["parts"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(undone["undone"], planned["subject"]);
    assert!(scratch.documents().is_empty());
    assert_eq!(rpc.tool("autopilot", json!({}))["filed"], 0);
    assert_eq!(rpc.call("ping", json!({})), json!({}));
    assert_eq!(
        rpc.call("tools/call", json!({"name":"get_capabilities"}))["structuredContent"]["server"],
        "disc-library"
    );
}

#[test]
fn invalid_preferences_and_envelopes_do_not_change_state_or_allow_peer_access() {
    let scratch = Scratch::new("preferences");
    let clip = scratch.clip("Local only.m2v");
    let rpc = Rpc::start(&scratch);
    let settings = |value: &str| {
        rpc.call(
            "tools/call",
            json!({
                "name":"settings_set", "arguments":{"key":"autopilot","value":value}
            }),
        )
    };
    let saved = settings(r#"{"peer_access":false}"#);
    assert_eq!(saved["isError"], false, "{saved}");
    let path = scratch.path("studio.json");
    let before = fs::read(&path).unwrap();
    for bad in [
        r#"{"peer_access":"false"}"#,
        r#"{"peer_access":null}"#,
        r#"{"peer_access":0}"#,
        r#"{"unknown":false}"#,
        r#"{"action":"undo"}"#,
        r#"{"source":"wrong"}"#,
        r#"{"peer_access":true,"peer_access":false}"#,
    ] {
        scratch.refused(&["--settings-set", &format!("autopilot={bad}")]);
        assert_eq!(settings(bad)["isError"], true, "{bad}");
        assert_eq!(fs::read(&path).unwrap(), before);
    }
    for args in [
        json!({"action":"plan","source":clip,"peer_access":"false"}),
        json!({"input":{"action":"plan","source":clip,"peer_access":0}}),
        json!({"input":json!({"action":"plan","source":clip,"extra":0}).to_string()}),
        json!({"input":{},"action":"undo"}),
        json!({"action":null}),
        json!({"action":"status","source":clip}),
    ] {
        let result = rpc.call("tools/call", json!({"name":"autopilot","arguments":args}));
        assert_eq!(result["isError"], true, "{args}: {result}");
    }
    scratch.refused(&["--autopilot", "plan", r#"{"action":"undo"}"#]);
    scratch.refused(&["--autopilot", "plan", r#"{"source":"one","source":"two"}"#]);
    assert!(!scratch.journal().exists());
    let dropped = scratch.cli(&["--autopilot", clip.to_str().unwrap()]);
    assert_eq!(dropped["peer_access"], false);
    let explicit = rpc.call(
        "autopilot",
        json!({"action":"plan","source":clip,"peer_access":true}),
    );
    assert_eq!(explicit["peer_access"], true);
    let from_env = scratch
        .command()
        .env("DISC_LIBRARY_AUTOPILOT_PEER_ACCESS", "true")
        .args(["--autopilot", "status"])
        .output()
        .unwrap();
    assert!(from_env.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&from_env.stdout).unwrap()["peer_access"],
        true
    );
    assert_eq!(
        scratch.cli(&["--autopilot", "status"])["peer_access"],
        false
    );
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn undo_restores_a_replaced_document_even_across_processes() {
    let scratch = Scratch::new("repeated");
    let clip = scratch.clip("Same reel.m2v");
    let first = scratch.cli(&[
        "--autopilot",
        "plan",
        &json!({"source":clip,"peer_access":false}).to_string(),
    ]);
    let doc = PathBuf::from(first["decision_document"].as_str().unwrap());
    let original = fs::read(&doc).unwrap();
    let second = scratch.autopilot(json!({"action":"plan","source":clip,"peer_access":true}));
    assert_ne!(fs::read(&doc).unwrap(), original);
    assert_eq!(second["destination"], first["destination"]);
    let undo = scratch.cli(&["--autopilot", "--undo"]);
    assert_eq!(undo["restored"], first["plan"]);
    assert_eq!(fs::read(&doc).unwrap(), original);
    assert!(Path::new(first["destination"].as_str().unwrap()).is_dir());
    let mut record: Value = serde_json::from_slice(&fs::read(scratch.journal()).unwrap()).unwrap();
    record.as_object_mut().unwrap().remove("receipt");
    fs::write(scratch.journal(), format!("{record}\n")).unwrap();
    fs::remove_file(doc).unwrap();
    assert_eq!(scratch.cli(&["--autopilot", "status"])["filed"], 1);
    assert_eq!(scratch.cli(&["--autopilot", "undo"])["undone"], "Same reel");
    assert!(clip.exists());
}

#[test]
fn output_errors_are_scoped_and_do_not_publish_a_filing() {
    let scratch = Scratch::new("output");
    let clip = scratch.clip("Blocked.m2v");
    let request = json!({"action":"plan","source":clip,"peer_access":false}).to_string();
    fs::write(scratch.path("Library"), b"preserve").unwrap();
    scratch.refused(&["--autopilot", &request]);
    assert_eq!(fs::read(scratch.path("Library")).unwrap(), b"preserve");
    assert!(!scratch.journal().exists());
    fs::remove_file(scratch.path("Library")).unwrap();
    fs::write(scratch.path("autopilot"), b"preserve").unwrap();
    scratch.refused(&["--autopilot", &request]);
    assert_eq!(scratch.cli(&["--autopilot", "status"])["filed"], 0);
    assert!(!scratch.path("Library/Broadcasts/Blocked").exists());
    fs::remove_file(scratch.path("autopilot")).unwrap();
    assert_eq!(
        scratch.cli(&["--autopilot", &request])["subject"],
        "Blocked"
    );
    assert_eq!(scratch.cli(&["--autopilot", "undo"])["undone"], "Blocked");
    for flag in ["--disc", "--capture"] {
        let result = scratch.cli(&["--autopilot", flag, "Raw source"]);
        assert_eq!(result["plan"]["label"], "Raw source");
        assert_eq!(
            scratch.cli(&["--autopilot", "--undo"])["undone"],
            "Raw source"
        );
    }
}

#[test]
fn overlapping_plans_share_the_configured_library_and_protect_user_files() {
    let scratch = Scratch::new("shared");
    let library = scratch.path("Movie library");
    scratch.cli(&[
        "--settings-set",
        &format!("disc.movie_folder={}", library.display()),
    ]);
    let clip = scratch.clip("Camera roll.m2v");
    let mut children = Vec::new();
    for access in [true, false] {
        children.push(
            scratch
                .command()
                .args([
                    "--autopilot",
                    "plan",
                    &json!({"source":clip,"peer_access":access}).to_string(),
                ])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }
    for child in children {
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        let decision: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(decision["library_root"], json!(library));
    }
    let folder = library.join("Broadcasts/Camera roll");
    let movie = folder.join("saved.m2v");
    fs::copy(&clip, &movie).unwrap();
    let status = scratch.cli(&["--autopilot", "status"]);
    assert_eq!(status["filed"], 2);
    assert_eq!(status["plans_in_force"].as_array().unwrap().len(), 1);
    let first_undo = scratch.cli(&["--autopilot", "undo"]);
    assert!(first_undo["restored"].is_object());
    assert!(first_undo["removed"].is_null());
    let second_undo = scratch.cli(&["--autopilot", "undo"]);
    assert!(second_undo["removed"].is_null());
    assert!(second_undo["folder_error"].is_string());
    assert_eq!(fs::read(movie).unwrap(), fs::read(clip).unwrap());
    assert_eq!(scratch.cli(&["--autopilot", "status"])["filed"], 0);
}

#[test]
fn undo_never_uses_an_untrusted_history_path_as_a_removal_target() {
    let scratch = Scratch::new("paths");
    let clip = scratch.clip("Archive.m2v");
    let decision = scratch.autopilot(json!({"action":"plan","source":clip}));
    let protected = scratch.path("outside");
    fs::create_dir(&protected).unwrap();
    let mut entry: Value = serde_json::from_slice(&fs::read(scratch.journal()).unwrap()).unwrap();
    entry["destination"] = json!(protected);
    fs::write(scratch.journal(), format!("{entry}\n")).unwrap();
    scratch.refused(&["--autopilot", "undo"]);
    assert!(protected.is_dir());
    assert!(Path::new(decision["destination"].as_str().unwrap()).is_dir());
    assert!(Path::new(decision["decision_document"].as_str().unwrap()).is_file());
    assert_eq!(scratch.cli(&["--autopilot", "status"])["filed"], 1);
}

/// Start a bounded local HTTP mock AI peer returning `content`.
fn start_mock_ai_peer(content: &str, responses: usize) -> (String, std::thread::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let payload = json!({"choices": [{"message": {"content": content}}]}).to_string();
    let handle = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let mut served = 0usize;
        while served < responses && std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    served += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
        served
    });
    (format!("http://{addr}"), handle)
}

fn configure_local_ai_peer(scratch: &Scratch, url: &str) {
    let config = json!({
        "enabled": true,
        "providers": [{
            "id": "local-peer",
            "kind": "chat",
            "url": url,
            "path": "/v1/chat/completions",
            "capabilities": ["plan", "text"],
            "priority": 0,
            "enabled": true
        }]
    });
    fs::write(
        scratch.path("providers.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();
}

#[test]
fn ai_refined_plan_requires_user_acceptance_before_filing_and_executes_verified_mp4() {
    let scratch = Scratch::new("r13-ai-accept-exec");
    let clip = scratch.clip("Evening Reel.m2v");
    let (url, peer_thread) = start_mock_ai_peer(
        r#"{"tier":"archival","target":"1080p","output_format":"mov"}"#,
        1,
    );
    configure_local_ai_peer(&scratch, &url);

    // R13: `plan` with an active AI peer MUST NOT auto-apply or create library folders.
    let staged = scratch.autopilot(json!({
        "action": "plan",
        "source": clip,
        "peer_access": true
    }));
    let _ = peer_thread.join();
    assert_eq!(staged["status"], "pending_acceptance");
    assert_eq!(staged["applied"], false);
    assert_eq!(staged["acceptance_required"], true);
    assert_eq!(staged["source"], "refined");
    assert_eq!(staged["plan"]["tier"], "archival");
    assert_eq!(staged["plan"]["output_format"], "mov");
    assert!(!staged["changes"].as_array().unwrap().is_empty());
    assert!(
        scratch.filed().is_empty(),
        "AI proposal must not create library folder before acceptance"
    );
    assert!(
        !scratch.journal().exists(),
        "AI proposal must not write journal before acceptance"
    );

    // R13: attempting `execute` while an unaccepted AI proposal is pending must be refused.
    let blocked = scratch.refused(&[
        "--autopilot",
        &json!({"action": "execute", "subject": "Evening Reel"}).to_string(),
    ]);
    assert!(blocked.contains("acceptance"), "{blocked}");

    // User reviews, edits target to `keep` and container to `mp4`, accepts, and executes.
    let pid = staged["proposal_id"].as_str().unwrap();
    let accepted = scratch.autopilot(json!({
        "action": "accept",
        "proposal_id": pid,
        "target": "keep",
        "output_format": "mp4",
        "execute": true
    }));
    assert_eq!(accepted["status"], "accepted");
    assert_eq!(accepted["accepted_by_user"], true);
    assert_eq!(accepted["plan"]["target"], "keep");
    assert_eq!(accepted["plan"]["output_format"], "mp4");
    let exec = &accepted["execution"];
    assert_eq!(exec["verified"], true);
    assert_eq!(exec["verified_container"], "iso-base-media");
    assert_eq!(exec["verified_video"]["width"], 64);
    assert_eq!(exec["verified_video"]["height"], 32);
    assert!(exec["bytes"].as_u64().unwrap() > 100);
    assert_eq!(exec["sha256"].as_str().unwrap().len(), 64);
    let out_path = PathBuf::from(exec["output_path"].as_str().unwrap());
    assert!(
        out_path.is_file(),
        "verified output artifact must exist on disk"
    );

    // R14: Undo preserves produced media files and non-empty destination folder.
    let undone = scratch.autopilot(json!({"action": "undo"}));
    assert_eq!(undone["undone"], "Evening Reel");
    assert!(undone["removed"].is_null());
    assert!(
        out_path.is_file(),
        "undo must preserve produced media artifact"
    );
}

#[test]
fn ai_peer_semantically_incompatible_suggestion_is_rejected_for_measured_source() {
    let scratch = Scratch::new("r13-semantic-reject");
    let clip = scratch.clip("Silent Master.m2v");
    // `.m2v` has video only (no audio track): proposing audio-only `flac` is physically impossible.
    let (url, peer_thread) = start_mock_ai_peer(r#"{"output_format":"flac"}"#, 1);
    configure_local_ai_peer(&scratch, &url);

    let answer = scratch.autopilot(json!({
        "action": "propose",
        "source": clip,
        "peer_access": true
    }));
    let _ = peer_thread.join();
    assert_eq!(answer["source"], "deterministic");
    assert_eq!(answer["plan"]["output_format"], "mp4");
    let fb = answer["fallback"].as_str().unwrap_or("");
    assert!(
        fb.contains("audio-only"),
        "expected semantic rejection reason, got {fb:?}"
    );
}

fn stereo_recording(wav: &Path) {
    let sample_rate = 48_000u32;
    let samples = 24_000usize;
    let data_bytes = (samples * 4) as u32;
    let mut raw = Vec::with_capacity(44 + data_bytes as usize);
    raw.extend_from_slice(b"RIFF");
    raw.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    raw.extend_from_slice(b"WAVE");
    raw.extend_from_slice(b"fmt ");
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&sample_rate.to_le_bytes());
    raw.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(b"data");
    raw.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        let s = (((i as f32 / sample_rate as f32) * 440.0 * std::f32::consts::TAU).sin() * 10_000.0)
            as i16;
        raw.extend_from_slice(&s.to_le_bytes());
        raw.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(wav, raw).unwrap();
}

#[test]
fn audio_source_propose_accept_execute_produces_verified_flac() {
    let scratch = Scratch::new("audio-flac-e2e");
    let wav = scratch.path("Acoustic Session.wav");
    stereo_recording(&wav);

    let proposed = scratch.autopilot(json!({
        "action": "propose",
        "source": wav,
        "peer_access": false
    }));
    assert_eq!(proposed["status"], "pending_acceptance");
    assert_eq!(proposed["plan"]["output_format"], "flac");
    assert_eq!(proposed["plan"]["target"], "keep");
    assert_eq!(proposed["plan"]["encoder"], "software");

    let accepted = scratch.autopilot(json!({
        "action": "accept",
        "proposal_id": proposed["proposal_id"],
    }));
    assert_eq!(accepted["accepted_by_user"], true);

    let executed = scratch.autopilot(json!({
        "action": "execute",
        "subject": "Acoustic Session",
    }));
    assert_eq!(executed["status"], "executed");
    let exec = &executed["execution"];
    assert_eq!(exec["verified"], true);
    assert_eq!(exec["verified_container"], "flac");
    assert_eq!(exec["verified_audio"]["codec"], "flac");
    assert_eq!(exec["verified_audio"]["sample_rate"], 48_000);
    let flac_path = PathBuf::from(exec["output_path"].as_str().unwrap());
    let head = fs::read(&flac_path).unwrap();
    assert!(
        head.starts_with(b"fLaC"),
        "output must be a genuine FLAC bitstream"
    );

    let status = scratch.autopilot(json!({"action": "status"}));
    assert_eq!(status["executed_artifacts"].as_array().unwrap().len(), 1);
}

#[test]
fn premiere_export_controls_measured_quality_and_r2_review_relocation_work_end_to_end() {
    let scratch = Scratch::new("premiere-exports-r2-r18");
    let clip = scratch.clip("Studio Master.m2v");

    // 1. Propose + accept WITHOUT execute must NOT fabricate quality_delta = 0.0 into RecipeHistory.
    let proposed = scratch.autopilot(json!({
        "action": "propose",
        "source": clip,
        "peer_access": false,
        "target": "keep",
        "rate_control": "vbr_2pass",
        "target_bitrate_kbps": 1800,
        "max_bitrate_kbps": 3200,
        "constant_frame_rate": true,
        "frame_rate": "30"
    }));
    assert_eq!(proposed["status"], "pending_acceptance");
    assert_eq!(proposed["plan"]["rate_control"], "vbr_2pass");
    assert_eq!(proposed["plan"]["target_bitrate_kbps"], 1800);
    assert_eq!(proposed["plan"]["max_bitrate_kbps"], 3200);
    assert_eq!(proposed["plan"]["constant_frame_rate"], true);

    let accepted = scratch.autopilot(json!({
        "action": "accept",
        "proposal_id": proposed["proposal_id"],
    }));
    assert_eq!(accepted["quality_measured"], false);
    assert_eq!(accepted["recipe_history"]["recorded"], false);
    // R2: consumed staged proposal was relocated to review folder, not deleted.
    assert!(
        scratch
            .path("review")
            .join("autopilot")
            .join("accepted-proposals")
            .is_dir(),
        "consumed proposal must be relocated to review folder under R2"
    );

    // 2. Execute VBR 2-pass with target + max bitrate + CFR and verify real measured PSNR quality.
    let exec_2pass = scratch.autopilot(json!({
        "action": "execute",
        "subject": "Studio Master",
    }));
    assert_eq!(exec_2pass["status"], "executed");
    assert_eq!(exec_2pass["quality_measured"], true);
    let e = &exec_2pass["execution"];
    assert_eq!(e["verified"], true);
    assert_eq!(e["export"]["rate_control"], "vbr_2pass");
    assert_eq!(e["export"]["passes_executed"], 2);
    assert_eq!(e["export"]["target_bitrate_kbps"], 1800);
    assert_eq!(e["export"]["max_bitrate_kbps"], 3200);
    assert_eq!(e["export"]["constant_frame_rate"], true);
    assert_eq!(e["verified_video"]["constant_frame_rate"], true);
    let psnr = e["quality_metrics"]["psnr_db"]
        .as_f64()
        .expect("real luma PSNR must be measured on decoded output");
    assert!(
        psnr.is_finite() && psnr > 15.0,
        "expected real finite PSNR, got {psnr}"
    );
    let delta = e["measured_quality_delta"].as_f64().unwrap();
    assert!(delta.is_finite());
    assert_eq!(exec_2pass["recipe_history"]["recorded"], true);

    // 3. Edit-ready All-Intra mezzanine (`video_codec: "h264_intra"`): every frame is a keyframe.
    let intra_out = scratch.path("mezzanine-intra.mp4");
    let exec_intra = scratch.autopilot(json!({
        "action": "execute",
        "source": clip,
        "output": intra_out,
        "target": "keep",
        "video_codec": "h264_intra",
        "encoder": "software",
        "constant_frame_rate": true,
        "frame_rate": "24000/1001"
    }));
    let ei = &exec_intra["execution"];
    assert_eq!(ei["verified"], true);
    assert_eq!(ei["export"]["video_codec"], "h264_intra");
    assert_eq!(ei["export"]["all_intra"], true);
    assert_eq!(ei["verified_video"]["all_intra"], true);
    assert_eq!(
        ei["verified_video"]["keyframes"],
        ei["verified_video"]["frames"]
    );
    assert!(
        ei["verified_video"]["frames"].as_u64().unwrap() >= 2,
        "25fps->23.976fps CFR resampling of 3 source frames yields >= 2 all-intra frames: {ei}"
    );

    // 4. CRF, CQP, and CBR rate-control modes execute truthfully.
    for (label, extra, expected_rc) in [
        (
            "crf.mp4",
            json!({"rate_control": "crf", "crf": 20.0, "encoder": "software"}),
            "crf",
        ),
        (
            "cqp.mp4",
            json!({"rate_control": "cqp", "cqp": 18, "encoder": "software"}),
            "cqp",
        ),
        (
            "cbr.mp4",
            json!({"rate_control": "cbr", "target_bitrate_kbps": 2400, "encoder": "software"}),
            "cbr",
        ),
    ] {
        let out = scratch.path(label);
        let mut req = json!({
            "action": "execute",
            "source": clip,
            "output": out,
            "target": "keep",
            "video_codec": "h264",
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let res = scratch.autopilot(req);
        assert_eq!(res["execution"]["verified"], true, "{label}: {res}");
        assert_eq!(
            res["execution"]["export"]["rate_control"], expected_rc,
            "{label}: {res}"
        );
        assert!(out.is_file());
    }

    // 5. R2 undo relocation on an empty filed folder: moved to review folder, never permanently deleted.
    let clip2 = scratch.clip("Undo Review Reel.m2v");
    let filed = scratch.autopilot(json!({"action": "plan", "source": clip2, "peer_access": false}));
    let dest_dir = PathBuf::from(filed["destination"].as_str().unwrap());
    assert!(dest_dir.is_dir());
    let undone = scratch.autopilot(json!({"action": "undo"}));
    assert_eq!(undone["review_policy"], "relocated_to_review");
    assert!(!dest_dir.exists());
    let relocated_folder = PathBuf::from(undone["relocated_to"].as_str().expect("relocated_to"));
    let relocated_doc = PathBuf::from(
        undone["document_relocated_to"]
            .as_str()
            .expect("document_relocated_to"),
    );
    assert!(
        relocated_folder.is_dir(),
        "empty folder must be preserved in review folder"
    );
    assert!(
        relocated_doc.is_file(),
        "decision document must be preserved in review folder"
    );
}

#[test]
fn long_names_and_same_basename_sources_preserve_identities_and_never_overwrite() {
    let scratch = Scratch::new("unique-identities-e2e");

    // 1. Two real MPEG-2 clips whose names exceed 64 characters and share the
    //    exact same first 72 characters must preserve their full names and
    //    produce distinct destinations, outputs, and decision documents.
    let long_a_name =
        "Family_Archive_1998_Summer_Vacation_Tape_Transfer_Master_Reel_Collection_Part_001";
    let long_b_name =
        "Family_Archive_1998_Summer_Vacation_Tape_Transfer_Master_Reel_Collection_Part_002";
    assert!(long_a_name.len() > 64);
    assert_eq!(&long_a_name[..72], &long_b_name[..72]);

    let clip_a = scratch.clip(&format!("{long_a_name}.m2v"));
    let clip_b = scratch.clip(&format!("{long_b_name}.m2v"));

    let res_a = scratch.autopilot(json!({
        "action": "plan",
        "source": clip_a,
        "peer_access": false,
        "target": "keep",
        "encoder": "software",
        "execute": true
    }));
    let res_b = scratch.autopilot(json!({
        "action": "plan",
        "source": clip_b,
        "peer_access": false,
        "target": "keep",
        "encoder": "software",
        "execute": true
    }));

    assert_eq!(res_a["subject"], long_a_name);
    assert_eq!(res_b["subject"], long_b_name);
    assert_eq!(res_a["plan"]["label"], long_a_name);
    assert_eq!(res_b["plan"]["label"], long_b_name);
    assert_ne!(res_a["destination"], res_b["destination"]);
    assert_ne!(res_a["decision_document"], res_b["decision_document"]);
    assert_ne!(
        res_a["execution"]["output_path"],
        res_b["execution"]["output_path"]
    );
    assert!(Path::new(res_a["execution"]["output_path"].as_str().unwrap()).is_file());
    assert!(Path::new(res_b["execution"]["output_path"].as_str().unwrap()).is_file());
    assert!(Path::new(res_a["decision_document"].as_str().unwrap()).is_file());
    assert!(Path::new(res_b["decision_document"].as_str().unwrap()).is_file());

    // 2. Two real WAV files with the EXACT same filename in different folders
    //    and different audio waveforms must receive unique identities, never
    //    overwrite each other, and report genuinely measured audio SNR.
    let dir_one = scratch.path("reel_one");
    let dir_two = scratch.path("reel_two");
    fs::create_dir_all(&dir_one).unwrap();
    fs::create_dir_all(&dir_two).unwrap();
    let wav_one = dir_one.join("Studio Session.wav");
    let wav_two = dir_two.join("Studio Session.wav");

    let write_tone = |path: &Path, freq_hz: f32| {
        let sample_rate = 48_000u32;
        let samples = 24_000usize;
        let data_bytes = (samples * 4) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..samples {
            let t = i as f32 / sample_rate as f32;
            let s = ((t * freq_hz * std::f32::consts::TAU).sin() * 12_000.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(path, out).unwrap();
    };
    write_tone(&wav_one, 440.0);
    write_tone(&wav_two, 880.0);

    let audio_one = scratch.autopilot(json!({
        "action": "plan",
        "source": wav_one,
        "peer_access": false,
        "execute": true
    }));
    let audio_two = scratch.autopilot(json!({
        "action": "plan",
        "source": wav_two,
        "peer_access": false,
        "execute": true
    }));

    assert_ne!(audio_one["subject"], audio_two["subject"]);
    assert_ne!(audio_one["destination"], audio_two["destination"]);
    assert_ne!(
        audio_one["decision_document"],
        audio_two["decision_document"]
    );
    assert_ne!(
        audio_one["execution"]["output_path"],
        audio_two["execution"]["output_path"]
    );
    assert_ne!(
        audio_one["execution"]["sha256"],
        audio_two["execution"]["sha256"]
    );
    assert_eq!(audio_one["quality_measured"], true);
    assert_eq!(audio_two["quality_measured"], true);
    assert_eq!(
        audio_one["execution"]["quality_metrics"]["method"],
        "decoded_audio_snr"
    );
    assert!(
        audio_one["execution"]["quality_metrics"]["samples_compared"]
            .as_u64()
            .unwrap()
            > 0
    );

    // Re-verifying file 1's bytes after file 2 ran proves zero overwrite.
    let bytes_one = fs::read(audio_one["execution"]["output_path"].as_str().unwrap()).unwrap();
    let bytes_two = fs::read(audio_two["execution"]["output_path"].as_str().unwrap()).unwrap();
    assert!(bytes_one.starts_with(b"fLaC"));
    assert!(bytes_two.starts_with(b"fLaC"));
    assert_eq!(
        hex(&Sha256::digest(&bytes_one)),
        audio_one["execution"]["sha256"].as_str().unwrap()
    );
    assert_eq!(
        hex(&Sha256::digest(&bytes_two)),
        audio_two["execution"]["sha256"].as_str().unwrap()
    );
}

#[test]
fn operations_dzv3_restored_with_all_master_and_branch_operations() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dzv3_path = manifest_dir.join("design/widgets/widget.disc-library.operations.dzv3");
    let old_json_path = manifest_dir.join("design/widgets/widget.disc-library.operations.json");
    assert!(dzv3_path.is_file(), "operations.dzv3 must exist");
    assert!(
        !old_json_path.exists(),
        "renamed operations.json must not remain"
    );

    let text = fs::read_to_string(&dzv3_path).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        declared_digest(&text),
        doc["content_digest"].as_str().unwrap(),
        "operations.dzv3 content_digest must match canonical body"
    );
    let controls = doc["controls"].as_object().unwrap();
    for expected in [
        "autopilot",
        "radio_podcast",
        "broadcast_capture",
        "stream_health",
        "time_remap",
        "color_scopes",
        "photo_slideshow",
        "dvd_remote",
        "streaming_outputs",
        "audio_track_splitter",
    ] {
        assert!(
            controls.contains_key(expected),
            "operations.dzv3 missing expected control {expected}"
        );
    }
}

#[test]
fn output_path_aliases_cannot_overwrite_source_through_shipped_cli() {
    let scratch = Scratch::new("alias-overwrite-e2e");
    let media_dir = scratch.path("reel");
    fs::create_dir_all(&media_dir).unwrap();
    let wav = media_dir.join("Original Take.wav");

    // Write a real 48 kHz stereo PCM WAV source.
    let sample_rate = 48_000u32;
    let samples = 12_000usize;
    let data_bytes = (samples * 4) as u32;
    let mut raw = Vec::with_capacity(44 + data_bytes as usize);
    raw.extend_from_slice(b"RIFF");
    raw.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    raw.extend_from_slice(b"WAVEfmt ");
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&sample_rate.to_le_bytes());
    raw.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(b"data");
    raw.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..samples {
        let s = (((i as f32 / sample_rate as f32) * 523.25 * std::f32::consts::TAU).sin()
            * 11_000.0) as i16;
        raw.extend_from_slice(&s.to_le_bytes());
        raw.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&wav, &raw).unwrap();
    let expected_sha = hex(&Sha256::digest(&raw));

    // 1. Relative path alias (with current_dir = scratch root).
    let rel_alias = PathBuf::from("reel").join("Original Take.wav");
    let dotdot_alias = media_dir.join("..").join("reel").join("Original Take.wav");
    // 2. Hard link alias.
    let hard_alias = scratch.path("Hard Take.wav");
    fs::hard_link(&wav, &hard_alias).unwrap();

    let mut aliases = vec![rel_alias, dotdot_alias, hard_alias];

    // 3. File symlink and directory symlink aliases.
    let sym_alias = scratch.path("Sym Take.wav");
    let dir_link = scratch.path("reel-symlink");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&wav, &sym_alias).unwrap();
        std::os::unix::fs::symlink(&media_dir, &dir_link).unwrap();
    }
    #[cfg(windows)]
    {
        let _ = std::os::windows::fs::symlink_file(&wav, &sym_alias);
        let _ = std::os::windows::fs::symlink_dir(&media_dir, &dir_link);
    }
    if fs::symlink_metadata(&sym_alias).is_ok() {
        aliases.push(sym_alias);
    }
    if fs::symlink_metadata(&dir_link).is_ok() {
        aliases.push(dir_link.join("Original Take.wav"));
    }

    for alias in aliases {
        let req = json!({
            "action": "execute",
            "source": wav,
            "output": alias,
            "peer_access": false
        })
        .to_string();
        let refusal = scratch.refused(&["--autopilot", &req]);
        assert!(
            refusal.contains("overwrite the source"),
            "expected overwrite refusal for alias {}, got: {refusal}",
            alias.display()
        );
    }

    // Confirm source bytes remain 100% identical after every refused attempt.
    let after = fs::read(&wav).unwrap();
    assert_eq!(hex(&Sha256::digest(&after)), expected_sha);
}

#[test]
fn multi_frame_video_execute_measures_sampled_quality_end_to_end() {
    let scratch = Scratch::new("multi-frame-sampled-quality-e2e");
    let m2v = scratch.path("Long Reel.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 18,
        telecined: false,
        letterboxed: false,
        luma_level: 130,
    });
    fs::write(&m2v, bytes).unwrap();

    // First pass: 18-frame MPEG-2 -> 18-frame all-intra MP4.
    let stage1_out = scratch.path("stage1.mp4");
    let stage1 = scratch.autopilot(json!({
        "action": "execute",
        "source": m2v,
        "output": stage1_out,
        "target": "keep",
        "video_codec": "h264_intra",
        "encoder": "software",
        "peer_access": false
    }));
    assert_eq!(stage1["execution"]["verified"], true);
    assert_eq!(stage1["quality_measured"], true);
    assert_eq!(stage1["execution"]["quality_metrics"]["frames_compared"], 6);
    assert!(
        stage1["execution"]["quality_metrics"]["psnr_db"]
            .as_f64()
            .unwrap()
            > 15.0
    );

    // Second pass: 18-frame MP4 -> 18-frame MP4 (both sides indexed streaming).
    let stage2_out = scratch.path("stage2.mp4");
    let stage2 = scratch.autopilot(json!({
        "action": "execute",
        "source": stage1_out,
        "output": stage2_out,
        "target": "keep",
        "video_codec": "h264_intra",
        "encoder": "software",
        "peer_access": false
    }));
    assert_eq!(stage2["execution"]["verified"], true);
    assert_eq!(stage2["quality_measured"], true);
    assert_eq!(stage2["execution"]["quality_metrics"]["frames_compared"], 6);
    assert!(
        stage2["execution"]["quality_metrics"]["psnr_db"]
            .as_f64()
            .unwrap()
            > 20.0
    );
}

#[test]
fn long_audio_source_propose_accept_execute_measures_bounded_snr_e2e() {
    let scratch = Scratch::new("long-audio-bounded-e2e");
    let wav = scratch.path("Long Recital.wav");
    let sample_rate = 48_000u32;
    // 6 seconds at 48 kHz stereo = 288,000 frames (6x the 48,000-sample quality window, ~1.15 MB).
    let frames = 288_000usize;
    let data_bytes = (frames * 4) as u32;
    let mut raw = Vec::with_capacity(44 + data_bytes as usize);
    raw.extend_from_slice(b"RIFF");
    raw.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    raw.extend_from_slice(b"WAVE");
    raw.extend_from_slice(b"fmt ");
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&sample_rate.to_le_bytes());
    raw.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(b"data");
    raw.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let t = i as f32 / sample_rate as f32;
        let l = ((t * 330.0 * std::f32::consts::TAU).sin() * 12_000.0) as i16;
        let r = ((t * 550.0 * std::f32::consts::TAU).sin() * 10_000.0) as i16;
        raw.extend_from_slice(&l.to_le_bytes());
        raw.extend_from_slice(&r.to_le_bytes());
    }
    fs::write(&wav, raw).unwrap();

    let proposed = scratch.autopilot(json!({
        "action": "propose",
        "source": wav,
        "peer_access": false
    }));
    assert_eq!(proposed["status"], "pending_acceptance");
    assert_eq!(proposed["plan"]["output_format"], "flac");

    let accepted = scratch.autopilot(json!({
        "action": "accept",
        "proposal_id": proposed["proposal_id"],
    }));
    assert_eq!(accepted["accepted_by_user"], true);

    let executed = scratch.autopilot(json!({
        "action": "execute",
        "subject": "Long Recital",
    }));
    assert_eq!(executed["status"], "executed");
    assert_eq!(executed["quality_measured"], true);
    let exec = &executed["execution"];
    assert_eq!(exec["verified"], true);
    assert_eq!(exec["verified_container"], "flac");
    assert_eq!(exec["quality_metrics"]["measured"], true);
    assert_eq!(exec["quality_metrics"]["method"], "decoded_audio_snr");
    assert_eq!(exec["quality_metrics"]["samples_compared"], 48_000);
    assert!(
        exec["quality_metrics"]["audio_snr_db"].as_f64().unwrap() > 60.0,
        "lossless FLAC SNR must exceed 60 dB: {}",
        exec["quality_metrics"]
    );
}

#[test]
fn served_export_preserves_existing_outputs_and_reports_unwritable_learning_state() {
    let scratch = Scratch::new("export-isolation");
    let source = scratch.clip("Archive.m2v");
    let output = scratch.path("Cut.mov");
    let rpc = Rpc::start(&scratch);
    // No reports, test manifests, prior receipts, or recipe database are required.
    let proposal = rpc.tool(
        "autopilot",
        json!({
            "action":"propose", "source":source, "target":"keep", "peer_access":false,
            "encoder":"software", "rate_control":"crf", "crf":17.4, "frame_rate":"30000/1001"
        }),
    );
    let accept = json!({
        "action":"accept", "proposal_id":proposal["proposal_id"], "execute":true, "output":output
    });
    fs::write(&output, b"existing user media").unwrap();
    let failed = rpc.reply("mcp", "autopilot", accept.clone());
    assert!(failed.get("error").is_some(), "{failed}");
    assert_eq!(fs::read(&output).unwrap(), b"existing user media");
    assert_eq!(
        rpc.tool("autopilot", json!({"action":"status"}))["filed"],
        0
    );
    assert!(rpc.listed().contains(&"memory_budget".to_owned()));
    assert!(rpc
        .tool("memory_budget", json!({"action":"status"}))
        .is_object());

    fs::rename(&output, scratch.path("Original.mov")).unwrap();
    fs::create_dir_all(scratch.path("autopilot/recipe-history.json")).unwrap();
    let accepted = rpc.tool("autopilot", accept.clone());
    let execution = &accepted["execution"];
    assert_eq!(execution["verified"], true, "{accepted}");
    assert_eq!(execution["output_format"], "mov");
    assert_eq!(execution["output_path"], json!(output));
    assert_eq!(execution["export"]["frame_rate"], "30000/1001");
    assert!((execution["export"]["crf"].as_f64().unwrap() - 17.4).abs() < 0.001);
    assert!(execution["verified_video"]["frames"].as_u64().unwrap() > 0);
    assert_eq!(execution["quality_measured"], true);
    assert_eq!(accepted["recipe_history"]["recorded"], false);
    assert!(accepted["recipe_history"]["reason"].is_string());
    let bytes = fs::read(&output).unwrap();
    assert_eq!(execution["sha256"], hex(&Sha256::digest(&bytes)));
    assert_eq!(&bytes[4..8], b"ftyp");
    let saved: Value =
        serde_json::from_slice(&fs::read(accepted["decision_document"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(saved["execution"], *execution);
    let repeated = rpc.reply(
        "mcp",
        "autopilot",
        json!({
            "action":"execute", "subject":"Archive", "output":output
        }),
    );
    assert!(repeated.get("error").is_some(), "{repeated}");
    assert_eq!(fs::read(output).unwrap(), bytes);
    assert_eq!(
        rpc.tool("autopilot", json!({"action":"status"}))["filed"],
        1
    );
}

#[test]
fn acceptance_needs_one_live_source_and_one_unambiguous_proposal() {
    let scratch = Scratch::new("proposal-selection");
    let source = scratch.clip("Film.m2v");
    let first = scratch.autopilot(json!({
        "action":"propose", "source":source, "peer_access":false, "target":"keep",
        "target_bitrate_kbps":600_000, "frame_rate":"300"
    }));
    assert_eq!(first["plan"]["target_bitrate_kbps"], 600_000);
    assert_eq!(first["plan"]["frame_rate"], "300");
    let other = scratch.clip("Short.m2v");
    let second = scratch.autopilot(json!({
        "action":"propose", "source":other, "peer_access":false, "target":"keep"
    }));
    assert!(scratch
        .refused(&["--autopilot", "accept"])
        .contains("proposal_id"));
    fs::rename(&source, scratch.path("Moved.m2v")).unwrap();
    let failure = scratch.refused(&[
        "--autopilot",
        "accept",
        &json!({"proposal_id":first["proposal_id"]}).to_string(),
    ]);
    assert!(failure.contains("source file"), "{failure}");
    assert!(!scratch.journal().exists());
    let accepted = scratch.autopilot(json!({
        "action":"accept", "proposal_id":second["proposal_id"]
    }));
    assert_eq!(accepted["subject"], "Short");
    assert_eq!(
        scratch.autopilot(json!({"action":"status"}))["pending_proposals"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn audio_exports_are_readable_sources_and_do_not_replace_the_learning_store() {
    use disc_library::media_pipeline::{ac3, mp4};
    let scratch = Scratch::new("soundtrack");
    let source = scratch.path("recipe-history.wav");
    stereo_recording(&source);
    let proposal = scratch.autopilot(json!({
        "action":"propose", "source":"recipe-history.wav", "peer_access":false
    }));
    assert_eq!(proposal["file"], json!(source));
    let mut command = scratch.command();
    let output = command
        .current_dir(scratch.path("autopilot"))
        .args([
            "--autopilot",
            "accept",
            &json!({"proposal_id":proposal["proposal_id"],
            "execute":true, "output":scratch.path("Sound.ac3")})
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let accepted: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(accepted["execution"]["verified_audio"]["codec"], "ac3");
    assert_eq!(accepted["execution"]["verified_audio"]["channels"], 2);
    let raw = fs::read(scratch.path("Sound.ac3")).unwrap();
    let checked = ac3::validate_stream(&raw).unwrap();
    assert_eq!(checked.crc_errors, 0);
    assert!(checked.frames > 1);
    assert_eq!(checked.sample_rate, 48_000);
    assert_ne!(
        accepted["decision_document"],
        json!(scratch.path("autopilot/recipe-history.json"))
    );
    assert!(scratch.path("autopilot/recipe-history.json").is_file());
    let converted = scratch.autopilot(json!({
        "action":"execute", "source":scratch.path("Sound.ac3"), "output":scratch.path("Track.m4a")
    }));
    let audio = &converted["execution"]["verified_audio"];
    assert_eq!(audio["codec"], "aac");
    assert_eq!(audio["channels"], 2);
    assert_eq!(audio["sample_rate"], 48_000);
    let tracks = mp4::read_tracks(&scratch.path("Track.m4a")).unwrap();
    assert!(tracks.iter().any(|t| t.is_audio() && t.sizes.len() > 1));
    let wav = scratch.autopilot(json!({
        "action":"execute", "source":scratch.path("Track.m4a"), "output":scratch.path("Return.wav")
    }));
    assert_eq!(wav["execution"]["verified_audio"]["codec"], "pcm");
    assert_eq!(wav["execution"]["verified_audio"]["channels"], 2);
    assert!(fs::metadata(scratch.path("Return.wav")).unwrap().len() > 44);
}

#[test]
fn failed_export_rolls_back_and_the_same_proposal_can_be_retried() {
    let scratch = Scratch::new("retry");
    let source = scratch.clip("Cut.m2v");
    let rpc = Rpc::start(&scratch);
    let first = rpc.tool(
        "autopilot",
        json!({
            "action":"plan","source":source,"peer_access":false,"target":"keep","encoder":"software"
        }),
    );
    let decision = Path::new(first["decision_document"].as_str().unwrap());
    let original = fs::read(decision).unwrap();
    let proposal = rpc.tool(
        "autopilot",
        json!({
            "action":"propose","source":source,"peer_access":false,"target":"keep",
            "encoder":"software","video_codec":"h264_intra","output_format":"mkv"
        }),
    );
    let blocked = scratch.path("exports");
    fs::write(&blocked, b"preserve this file").unwrap();
    let request = json!({"action":"accept","proposal_id":proposal["proposal_id"],
        "execute":true,"output":blocked.join("Cut.mkv")});
    let failed = rpc.reply("mcp", "autopilot", request.clone());
    assert!(failed.get("error").is_some(), "{failed}");
    assert_eq!(fs::read(&blocked).unwrap(), b"preserve this file");
    assert_eq!(fs::read(decision).unwrap(), original);
    let status = rpc.tool("autopilot", json!({"action":"status"}));
    assert_eq!(status["filed"], 1);
    assert_eq!(
        status["pending_proposals"][0]["proposal_id"],
        proposal["proposal_id"]
    );
    assert_eq!(status["executed_artifacts"], json!([]));
    assert!(rpc
        .tool("memory_budget", json!({"action":"status"}))
        .is_object());
    fs::rename(&blocked, scratch.path("Original")).unwrap();
    let accepted = rpc.tool("autopilot", request);
    assert_eq!(accepted["execution"]["verified_container"], "matroska");
    let video = &accepted["execution"]["verified_video"];
    assert_eq!(video["frames"], 3);
    assert_eq!(video["keyframes"], video["frames"]);
    assert_eq!(video["constant_frame_rate"], true);
    assert_eq!(video["all_intra"], true);
    assert!(blocked.join("Cut.mkv").is_file());
    let edited = rpc.tool(
        "autopilot",
        json!({
            "action":"execute","subject":"Cut","output":blocked.join("Edited.mov"),
            "rate_control":"crf","crf":18.3
        }),
    );
    assert_eq!(edited["plan_in_force"], edited["plan"]);
    assert_eq!(edited["delivery"]["output_format"], "mov");
    let status = rpc.tool("autopilot", json!({"action":"status"}));
    assert_eq!(status["plans_in_force"][0]["plan"], edited["plan"]);
    assert_eq!(status["pending_proposals"], json!([]));
    rpc.tool("autopilot", json!({"action":"undo"}));
    let restored: Value = serde_json::from_slice(&fs::read(decision).unwrap()).unwrap();
    assert_eq!(restored["execution"], accepted["execution"]);
    assert!(blocked.join("Edited.mov").is_file());
}
