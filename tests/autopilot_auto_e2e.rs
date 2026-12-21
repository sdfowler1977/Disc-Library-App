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
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("autopilot-auto-e2e")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let mut rows = ["", "", "", "", "", "", "", "", "", "true", ""];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.0);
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
        let mut server = scratch
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut endpoint = String::new();
        BufReader::new(server.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"), "{endpoint}");
        let key = fs::read_to_string(scratch.path("harness-v2.key")).unwrap();
        Self {
            server,
            addr,
            key,
        }
    }

    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let envelope: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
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

    /// Call one served tool expecting an error (`isError: true`).
    fn tool_refused(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name": name, "arguments": {"input": input.to_string()}}),
        );
        assert_eq!(result["isError"], true, "expected isError:true for {name} {input}, got: {result}");
        result
    }

    /// Call one served tool with raw structured arguments expecting `isError: true`.
    fn raw_tool_refused(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        assert_eq!(result["isError"], true, "expected isError:true for {name} {arguments}, got: {result}");
        result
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

    let help = String::from_utf8_lossy(
        &scratch.command().arg("--help").output().unwrap().stdout,
    )
    .to_string();
    assert!(help.contains("--autopilot JSON"), "{help}");

    let rpc = Rpc::start(&scratch);
    assert!(
        rpc.listed().iter().any(|name| name == "autopilot"),
        "the served catalog does not offer the autopilot"
    );

    // The operations panel reads its controls from the shipped declaration,
    // and the digest binds the document to what it declares.
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join(OPERATIONS_WIDGET),
    )
    .unwrap();
    let widget: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(declared_digest(&text), widget["content_digest"].as_str().unwrap());
    let control = &widget["controls"]["autopilot"];
    assert_eq!(control["label"], "Autopilot");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|action| action.as_str().unwrap())
        .collect();
    assert_eq!(actions, ["status", "plan", "undo"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    assert_eq!(fields, ["source:path", "peer_access:bool"]);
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
    assert_eq!(plan["label"], "Holiday Movie");
    assert_eq!(plan["source_class"], "broadcast");
    assert_eq!(plan["tier"], "faithful");
    assert_eq!(plan["target"], "1080p");
    assert_eq!(plan["chaptering"], "none");
    assert_eq!(plan["encoder"], "software");
    assert_eq!(plan["destination"], json!("Broadcasts/Holiday Movie"));
    assert_eq!(
        answer["receipt"],
        json!("broadcast, 32 lines -> faithful 1080p, save to Broadcasts/Holiday Movie")
    );
    assert_eq!(answer["delivery"]["height"], 1080);
    assert_eq!(answer["delivery"]["hardware_encoder"], false);

    // The filing the decision put in force exists on disk.
    let destination = PathBuf::from(answer["destination"].as_str().unwrap());
    assert!(destination.is_dir(), "the filing was not created");
    assert_eq!(
        destination,
        scratch.path("Library").join("Broadcasts").join("Holiday Movie")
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
    assert_eq!(documents[0], scratch.path("autopilot").join("Holiday Movie.json"));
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

    for key in ["action", "source", "file", "subject", "plan", "destination", "receipt"] {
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
    assert_eq!(serde_json::from_str::<Value>(&saved).unwrap(), json!({"peer_access": false}));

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
    assert!(scratch.documents().is_empty(), "the decision document outlived its undo");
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
    assert!(bad_action.contains("status, plan, undo"), "{bad_action}");

    let no_source = scratch.refused(&["--autopilot", r#"{"action":"plan"}"#]);
    assert!(no_source.contains("names no source file"), "{no_source}");

    let missing = scratch.refused(&["--autopilot", r#"{"action":"plan","source":"/no/such/file.m2v"}"#]);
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
fn strict_json_validation_and_settings_defaults_reject_bad_types_and_unknown_fields() {
    let scratch = Scratch::new("strict-json");
    let clip = scratch.clip("Strict.m2v");
    let clip_str = clip.display().to_string();

    let bad_requests = [
        json!({"action": 123}),
        json!({"action": null}),
        json!({"action": true}),
        json!({"action": "status", "bogus": 1}),
        json!({"peer_access": "false"}),
        json!({"action": "plan", "source": clip_str, "peer_access": "false"}),
        json!({"action": "plan", "source": 123}),
        json!({"action": "status", "source": clip_str}),
        json!({"action": "undo", "source": clip_str}),
    ];

    // 1. CLI must exit with code 1 and write nothing for every invalid JSON request.
    for req in &bad_requests {
        let text = req.to_string();
        let output = scratch.command().args(["--autopilot", &text]).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "CLI --autopilot {text} must exit 1, stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // 2. RPC --serve must return isError: true for every invalid JSON request.
    let rpc = Rpc::start(&scratch);
    for req in &bad_requests {
        rpc.tool_refused("autopilot", req.clone());
    }

    // 3. --settings-set and RPC settings_set must validate autopilot defaults at set time.
    let bad_defaults = [
        r#"{"peer_access":"false"}"#,
        r#"{"peer_access":1}"#,
        r#"{"peer_access":null}"#,
        r#"{"bogus":1}"#,
        r#"{"action":"plan"}"#,
        r#"{"source":"/tmp/clip.m2v"}"#,
    ];
    for bad in bad_defaults {
        let arg = format!("autopilot={bad}");
        let output = scratch
            .command()
            .args(["--settings-set", &arg])
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "--settings-set {arg} must exit 1, stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        rpc.raw_tool_refused("settings_set", json!({"key": "autopilot", "value": bad}));
    }
    drop(rpc);

    // 4. Corrupt persisted autopilot defaults in studio.json must fail without overwriting studio.json.
    let studio_path = scratch.path("studio.json");
    for corrupt in [
        r#"{"overrides":{"autopilot":"{\"bogus\":1}"}}"#,
        r#"{"overrides":{"autopilot":"{\"peer_access\":\"false\"}"}}"#,
    ] {
        fs::write(&studio_path, corrupt).unwrap();
        let output = scratch
            .command()
            .args(["--autopilot", r#"{"action":"status"}"#])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "corrupt studio.json must fail: {corrupt}");
        assert_eq!(fs::read_to_string(&studio_path).unwrap(), corrupt);
    }
    let _ = fs::remove_file(&studio_path);

    // None of the rejected requests created any library filing, decision document, or receipt.
    assert!(scratch.filed().is_empty());
    assert!(scratch.documents().is_empty());
    assert!(!scratch.journal().exists());
}

#[test]
fn bare_cli_autopilot_exits_nonzero_and_writes_nothing_on_invalid_or_dangling_inputs() {
    let scratch = Scratch::new("bare-cli-refused");
    let missing = scratch.path("nonexistent.m2v").display().to_string();

    let bad_invocations: Vec<Vec<&str>> = vec![
        vec!["--autopilot"],
        vec!["--autopilot", "--bogus"],
        vec!["--autopilot", &missing],
        vec!["--autopilot", "--disc"],
        vec!["--autopilot", "--capture"],
        vec!["--autopilot", "--undo"],
    ];

    for args in bad_invocations {
        let output = scratch.command().args(&args).output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(1),
            "disc-library {args:?} must exit 1, stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !String::from_utf8_lossy(&output.stderr).trim().is_empty(),
            "disc-library {args:?} must write an error to stderr"
        );
        assert!(
            !scratch.path("Library").exists(),
            "disc-library {args:?} must not create Library/"
        );
        assert!(
            !scratch.journal().exists(),
            "disc-library {args:?} must not create autopilot-receipts.log"
        );
        assert!(
            scratch.documents().is_empty(),
            "disc-library {args:?} must not create decision documents"
        );
    }
}
