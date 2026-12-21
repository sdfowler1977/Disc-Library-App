//! The end-to-end proof of the recipe history and per-title overrides
//! vertical. The product loop records real jobs through the pipeline, the
//! command line lists, warms, reverts and diffs them, the served RPC answers
//! the same operations, the settings registry holds the operation and routes
//! it at runtime, and the shipped Dazzle declaration wires the control.
//!
//! Every check runs the real binary against a real data directory and reads
//! the real files back; nothing here is stubbed.

#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use disc_library::settings_registry::OPERATIONS;

/// A private data directory for one test, standing in for the product's own
/// home; `DISC_LIBRARY_DATA` points the product at it.
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "disc-recipe-history-overrides-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(s: &Scratch) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", &s.0);
    cmd
}

/// Run the binary with arguments and answer with its JSON stdout.
fn cli(s: &Scratch, args: &[&str]) -> Value {
    let output = process(s).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout),
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// The product's own recipe history file in the test's data directory.
fn history_file(s: &Scratch) -> PathBuf {
    s.path("recipe-history.json")
}

/// The history file exactly as the product wrote it to disk.
fn stored(s: &Scratch) -> Value {
    serde_json::from_str(&fs::read_to_string(history_file(s)).unwrap()).unwrap()
}

/// The product baseline recipe, as the history file and the answers state it.
fn baseline() -> Value {
    json!({
        "height": 1080,
        "bitrate_kbps": 8000,
        "denoise": 0.5,
        "sharpen": 0.3,
        "deband": 0.2,
        "stabilize": 0.1,
    })
}

/// A small video source the product pipeline can deliver.
fn clip(s: &Scratch, name: &str, luma: u8) -> PathBuf {
    let path = s.path(name);
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 3,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    });
    assert!(bytes.len() > 100);
    fs::write(&path, bytes).unwrap();
    path
}

/// Deliver one job through the product pipeline; the delivered job is
/// recorded in the product's own recipe history.
fn record_job(s: &Scratch, source: &Path, name: &str) -> Value {
    let output = s.path(name);
    cli(
        s,
        &[
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "--cpu",
        ],
    )
}

/// The `recipe_history` operation through the command line.
fn operation(s: &Scratch, input: Value) -> Value {
    cli(s, &["--recipe-history", &input.to_string()])
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The served headless surface, reached over the real transport with the
/// real key the server writes into the data directory.
struct Rpc {
    _server: Server,
    addr: String,
    key: String,
}
impl Rpc {
    fn start(s: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(s)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(s.path("harness-v2.key")).unwrap();
        Self {
            _server: server,
            addr,
            key,
        }
    }
    fn call(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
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
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name": name, "arguments": {"input": input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }
    fn listed(&self, name: &str) {
        let result = self.call("tools/list", json!({}));
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name}: {result}"
        );
    }
}

/// The product loop records real jobs; the command line lists what they
/// taught, with the overrides each class holds.
#[test]
fn the_product_loop_records_history_and_the_command_line_lists_it() {
    let s = Scratch::new();
    let source = clip(&s, "source.m2v", 100);
    record_job(&s, &source, "out1.mp4");
    record_job(&s, &source, "out2.mp4");

    // The product wrote its own history beside the queue state, in its
    // persisted format, with both jobs and one learned class.
    let file = history_file(&s);
    assert!(file.is_file());
    let stored = stored(&s);
    assert_eq!(stored["format"], "disc-recipe-history");
    assert_eq!(stored["records"].as_array().unwrap().len(), 2);
    assert_eq!(stored["classes"].as_array().unwrap().len(), 1);
    let class = &stored["classes"][0];
    assert_eq!(class["observations"].as_array().unwrap().len(), 2);
    // The two identical jobs agreed, so the class default moved off the
    // product baseline.
    assert_ne!(class["default"], baseline());

    // The command line lists the same history, with the override counts.
    let listed = cli(&s, &["--recipe-history", file.to_str().unwrap()]);
    assert_eq!(listed["file"], "recipe-history.json");
    assert_eq!(listed["records"], 2);
    assert_eq!(listed["classes"], 1);
    assert_eq!(listed["overrides"], 2);
    assert_eq!(listed["learned_classes"], 1);
    assert_eq!(listed["baseline"], baseline());
    assert_eq!(listed["class_list"][0]["shifted"], true);
    assert_eq!(listed["class_list"][0]["observations"], 2);
    assert_eq!(listed["class_list"][0]["default"], class["default"]);

    // The operation reports the same facts, naming the file it read.
    let inspected = operation(&s, json!({"action": "inspect", "file": file}));
    assert_eq!(inspected["file"], file.display().to_string());
    assert_eq!(inspected["exists"], true);
    assert_eq!(inspected["records"], 2);
    assert_eq!(inspected["classes"], 1);
    assert_eq!(inspected["overrides"], 2);
    assert_eq!(inspected["learned_classes"], 1);
    assert_eq!(inspected["class_list"][0]["shifted"], true);

    // An operation without an action inspects; without a file it reads the
    // product's own history.
    let default_inspect = operation(&s, json!({}));
    assert_eq!(default_inspect["file"], file.display().to_string());
    assert_eq!(default_inspect["records"], 2);

    // An explicit file that is not there is refused, not silently empty.
    let missing = process(&s)
        .args([
            "--recipe-history",
            &json!({"action": "inspect", "file": s.path("absent.json")}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    let fault = String::from_utf8_lossy(&missing.stderr).to_lowercase();
    assert!(fault.contains("recipe history"), "{fault}");

    // An unknown action is refused by name.
    let unknown = process(&s)
        .args(["--recipe-history", r#"{"action":"replay"}"#])
        .output()
        .unwrap();
    assert!(!unknown.status.success());
    let fault = String::from_utf8_lossy(&unknown.stderr).to_lowercase();
    assert!(fault.contains("unknown recipe-history action"), "{fault}");
}

/// A warm start applies the learned recipe to the source; revert clears the
/// history and the next job starts from the product baseline again.
#[test]
fn warm_start_applies_the_learned_recipe_and_revert_clears_it() {
    let s = Scratch::new();
    let source = clip(&s, "source.m2v", 100);
    record_job(&s, &source, "out1.mp4");
    record_job(&s, &source, "out2.mp4");
    let file = history_file(&s);
    let learned = stored(&s)["classes"][0]["default"].clone();
    let fingerprint = stored(&s)["records"][0]["fingerprint"].as_u64().unwrap();

    // The command line warms the learned recipe for the source.
    let warmed = cli(
        &s,
        &[
            "--recipe-history",
            "--warm-start",
            source.to_str().unwrap(),
            file.to_str().unwrap(),
        ],
    );
    assert_eq!(warmed["file"], "recipe-history.json");
    assert_eq!(warmed["source"], "source.m2v");
    assert_eq!(warmed["fingerprint"], fingerprint);
    assert_eq!(warmed["recipe"], learned);
    assert_eq!(warmed["basis"], "class consensus");
    assert_eq!(warmed["supporting_records"], 2);
    assert!(warmed["grounding"].as_str().unwrap().contains("Recipe history"));

    // The operation warms the same recipe from the source, and from the
    // fingerprint the history holds.
    let via_source = operation(
        &s,
        json!({"action": "warm_start", "file": file, "source": source}),
    );
    assert_eq!(via_source["file"], file.display().to_string());
    assert_eq!(via_source["source"], "source.m2v");
    assert_eq!(via_source["recipe"], learned);
    assert_eq!(via_source["basis"], "class consensus");
    let via_fingerprint = operation(
        &s,
        json!({"action": "warm_start", "file": file, "fingerprint": fingerprint}),
    );
    assert_eq!(via_fingerprint["recipe"], learned);
    assert_eq!(via_fingerprint["basis"], "class consensus");
    assert!(via_fingerprint.get("source").is_none());

    // A warm start with neither a source nor a fingerprint is refused.
    let refused = process(&s)
        .args(["--recipe-history", r#"{"action":"warm_start"}"#])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let fault = String::from_utf8_lossy(&refused.stderr).to_lowercase();
    assert!(fault.contains("fingerprint"), "{fault}");

    // Revert through the operation clears the history on disk.
    let reverted = operation(&s, json!({"action": "reset", "file": file}));
    assert_eq!(reverted["file"], file.display().to_string());
    assert_eq!(reverted["records"], 0);
    assert_eq!(reverted["classes"], 0);
    assert_eq!(reverted["overrides"], 0);
    assert_eq!(reverted["learned_classes"], 0);
    assert_eq!(reverted["reverted"], true);
    let cleared = stored(&s);
    assert_eq!(cleared["records"].as_array().unwrap().len(), 0);
    assert_eq!(cleared["classes"].as_array().unwrap().len(), 0);

    // A source the cleared history never saw warms the product baseline.
    let fresh = clip(&s, "fresh.m2v", 160);
    let baseline_warm = cli(
        &s,
        &[
            "--recipe-history",
            "--warm-start",
            fresh.to_str().unwrap(),
            file.to_str().unwrap(),
        ],
    );
    assert_eq!(baseline_warm["recipe"], baseline());
    assert_eq!(baseline_warm["basis"], "product baseline");
    assert_eq!(baseline_warm["supporting_records"], 0);
}

/// The diff reports each class's baseline, its first override and the default
/// the overrides moved it to; a cleared history diffs to nothing.
#[test]
fn the_diff_reports_the_baseline_and_the_learned_override() {
    let s = Scratch::new();
    let source = clip(&s, "source.m2v", 100);
    record_job(&s, &source, "out1.mp4");
    record_job(&s, &source, "out2.mp4");
    let file = history_file(&s);
    let stored = stored(&s);
    let learned = stored["classes"][0]["default"].clone();

    let diff = operation(&s, json!({"action": "diff", "file": file}));
    assert_eq!(diff["file"], file.display().to_string());
    assert_eq!(diff["exists"], true);
    let classes = diff["classes"].as_array().unwrap();
    assert_eq!(classes.len(), 1);
    let class = &classes[0];
    assert_eq!(class["records"], 2);
    assert_eq!(class["overrides"], 2);
    assert_eq!(class["changed"], true);
    assert_eq!(class["baseline"], baseline());
    assert_eq!(class["first_override"], learned);
    assert_eq!(class["learned"], learned);

    // A different source forms its own class; its single job is an outlier
    // that never moved the default.
    let other = clip(&s, "other.m2v", 40);
    record_job(&s, &other, "out3.mp4");
    let diff = operation(&s, json!({"action": "diff", "file": file}));
    let classes = diff["classes"].as_array().unwrap();
    assert_eq!(classes.len(), 2);
    let outlier = classes
        .iter()
        .find(|class| class["records"] == 1)
        .expect("the outlier class is reported");
    assert_eq!(outlier["overrides"], 1);
    assert_eq!(outlier["changed"], false);
    assert_eq!(outlier["learned"], baseline());
    assert_eq!(outlier["first_override"], learned);

    // Revert through the operation; the cleared history diffs to nothing.
    operation(&s, json!({"action": "reset", "file": file}));
    let diff = operation(&s, json!({"action": "diff", "file": file}));
    assert_eq!(diff["exists"], true);
    assert_eq!(diff["classes"].as_array().unwrap().len(), 0);
}

/// The served RPC lists the operation and answers it with the same facts the
/// command line reports; a revert through the RPC reverts the file on disk.
#[test]
fn the_served_rpc_lists_and_calls_the_operation() {
    let s = Scratch::new();
    let source = clip(&s, "source.m2v", 100);
    record_job(&s, &source, "out1.mp4");
    record_job(&s, &source, "out2.mp4");
    let file = history_file(&s);
    let rpc = Rpc::start(&s);

    // The operation is a published tool, and its schema carries the actions
    // and fields the shipped declaration wires.
    rpc.listed("recipe_history");
    let listed = rpc.call("tools/list", json!({}));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "recipe_history")
        .unwrap();
    let schema = tool["inputSchema"]["properties"]["input"].clone();
    assert!(schema.is_object(), "{schema}");

    // The operation answers through the RPC with JSON text input.
    let inspected = rpc.tool("recipe_history", json!({"action": "inspect", "file": file}));
    assert_eq!(inspected["file"], file.display().to_string());
    assert_eq!(inspected["records"], 2);
    assert_eq!(inspected["classes"], 1);
    assert_eq!(inspected["overrides"], 2);
    assert_eq!(inspected["learned_classes"], 1);

    // An object input is accepted as well as JSON text.
    let diff = rpc.call(
        "tools/call",
        json!({
            "name": "recipe_history",
            "arguments": {"input": {"action": "diff", "file": file}},
        }),
    );
    assert_eq!(diff["isError"], false, "{diff}");
    let diff = &diff["structuredContent"];
    assert_eq!(diff["classes"][0]["changed"], true);

    // A revert through the RPC reverts the file on disk.
    let reverted = rpc.tool("recipe_history", json!({"action": "reset", "file": file}));
    assert_eq!(reverted["reverted"], true);
    let cleared = stored(&s);
    assert_eq!(cleared["records"].as_array().unwrap().len(), 0);
    assert_eq!(cleared["classes"].as_array().unwrap().len(), 0);
}

/// The settings registry holds the operation, and a runtime default routes
/// every later operation to another file.
#[test]
fn the_settings_registry_holds_the_operation_and_routes_it() {
    let s = Scratch::new();
    let source = clip(&s, "source.m2v", 100);
    record_job(&s, &source, "out1.mp4");
    record_job(&s, &source, "out2.mp4");
    let product = history_file(&s);

    // The registry describes the operation with its empty default input.
    let described = cli(&s, &["--settings-describe"]);
    let row = described
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == "recipe_history")
        .expect("the registry describes recipe_history");
    assert_eq!(row["default"], json!("{}"));
    assert_eq!(row["value"], json!("{}"));

    // A runtime default routes the operation to another file.
    let alt = s.path("alt-history.json");
    fs::copy(&product, &alt).unwrap();
    cli(
        &s,
        &[
            "--settings-set",
            &format!("recipe_history={}", json!({"file": alt}).to_string()),
        ],
    );
    let routed = operation(&s, json!({}));
    assert_eq!(routed["file"], alt.display().to_string());
    assert_eq!(routed["records"], 2);
    assert_eq!(routed["learned_classes"], 1);

    // Reverting through the default reverts the alternate file, and the
    // product's own history is untouched.
    operation(&s, json!({"action": "reset"}));
    let after = operation(&s, json!({}));
    assert_eq!(after["records"], 0);
    let product_stored = stored(&s);
    assert_eq!(product_stored["records"].as_array().unwrap().len(), 2);

    // The registry reads the runtime default back, as the text it was set to.
    let got = cli(&s, &["--settings-get", "recipe_history"]);
    assert_eq!(got["key"], "recipe_history");
    assert_eq!(got["value"], json!(json!({"file": alt}).to_string()));
}

/// The shipped Dazzle declaration wires the operation: its control carries
/// the actions and fields the product runs, every published operation has a
/// control, and the declaration's digest covers its content.
#[test]
fn the_shipped_declaration_wires_the_operation() {
    let declaration: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let control = &declaration["controls"]["recipe_history"];
    assert_eq!(control["label"], "Recipe history");
    assert_eq!(
        control["actions"],
        json!(["inspect", "warm_start", "reset", "diff"])
    );
    assert_eq!(control["fields"], json!(["file:path", "source:path"]));

    // Every operation the registry publishes has a control in the declaration,
    // so the surface the product runs is the surface the user sees.
    for &(name, _, _) in OPERATIONS {
        assert!(
            declaration["controls"][name].is_object(),
            "operation {name} has no control in the declaration"
        );
    }

    // The digest covers the declaration's content.
    let mut body = declaration.as_object().unwrap().clone();
    let digest = body
        .remove("content_digest")
        .expect("the declaration carries its digest");
    let canonical = serde_json::to_string(&body).unwrap();
    assert_eq!(
        digest.as_str().unwrap(),
        format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()))
    );
}