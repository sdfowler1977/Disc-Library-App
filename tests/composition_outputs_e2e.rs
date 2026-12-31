//! End-to-end coverage for simultaneous composition outputs.
//!
//! Every test drives the shipped binary, so the whole path is exercised: the
//! CLI flag and the served MCP tool reach `composition_outputs`, the operation
//! names each composition, binds its own streaming destination, its own
//! recording destination, its own preview sink and its own resource budget, and
//! starts it while the other compositions and the shared outputs keep running.
//! The operations widget declaration and the feature document are checked
//! against the same contract, and a refused request leaves the saved show alone.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/movie_rpc.rs"]
mod rpc;

const NAME: &str = "composition_outputs";
const CLI: &str = "--composition-outputs";
const DOCUMENT: &str = "docs/composition-outputs.md";
const WIDGET: &str = "design/widgets/widget.disc-library.operations.dzv3";
const FORMAT: &str = "composition-outputs";

/// Every action the operation answers to, in the order the declaration lists.
const ACTIONS: [&str; 14] = [
    "status",
    "list",
    "add",
    "remove",
    "rename",
    "enable",
    "disable",
    "bind",
    "unbind",
    "budget",
    "start",
    "stop",
    "restart",
    "check",
];

/// Every field a composition can be configured with, and the two the show owns.
const FIELDS: [&str; 15] = [
    "id",
    "name",
    "scene",
    "kind",
    "target",
    "workers",
    "width",
    "height",
    "frame_rate",
    "video_bitrate_kbps",
    "audio_bitrate_kbps",
    "sample_rate",
    "buffer_frames",
    "shared_preview",
    "shared_program",
];

/// One isolated data directory, removed when the test ends.
struct Scratch {
    root: PathBuf,
    data: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("the clock reads")
            .as_millis();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("composition-outputs-{tag}-{}-{stamp}", std::process::id()));
        let data = root.join("data");
        fs::create_dir_all(&data).expect("the scratch data directory");
        Self { root, data }
    }

    fn data(&self) -> &Path {
        &self.data
    }

    fn state(&self) -> PathBuf {
        self.data.join("composition-outputs.json")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(env!("CARGO_MANIFEST_DIR"));
    for key in [
        "DISC_LIBRARY_DATA",
        "DISC_LIBRARY_QUEUE",
        "DISC_LIBRARY_CONFIG",
        "DISC_LIBRARY_STATE",
        "DISC_LIBRARY_CACHE",
    ] {
        command.env_remove(key);
    }
    command.env("DISC_LIBRARY_DATA", data);
    command
}

/// Run one CLI request and return its report, or the refusal it earned.
fn cli(data: &Path, args: &[&str]) -> Result<Value, String> {
    let output = command(data)
        .arg(CLI)
        .args(args)
        .output()
        .map_err(|error| format!("the CLI does not start: {error}"))?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() {
        return Err(format!(
            "the CLI exited {}: {}",
            output
                .status
                .code()
                .map(|code| code.to_string())
                .unwrap_or_else(|| "a signal".to_owned()),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_str(&text)
        .map_err(|error| format!("the CLI reply is not JSON: {error}: {text}"))
}

/// Run one CLI request that has to succeed.
fn call(data: &Path, request: Value) -> Value {
    let body = request.to_string();
    cli(data, &[body.as_str()])
        .unwrap_or_else(|error| panic!("the CLI refused {body}: {error}"))
}

/// Run one CLI request that has to be refused, and return the reason.
fn refused(data: &Path, request: Value) -> String {
    let body = request.to_string();
    cli(data, &[body.as_str()])
        .err()
        .unwrap_or_else(|| panic!("the CLI accepted {body}"))
}

/// One composition of a report.
fn composition<'a>(report: &'a Value, id: &str) -> &'a Value {
    report["compositions"]
        .as_array()
        .unwrap_or_else(|| panic!("the report lists no compositions: {report}"))
        .iter()
        .find(|entry| entry["id"] == id)
        .unwrap_or_else(|| panic!("the report holds no composition {id}: {report}"))
}

/// Every warning of a report.
fn warnings(report: &Value) -> Vec<String> {
    report["warnings"]
        .as_array()
        .unwrap_or_else(|| panic!("the report carries no warnings: {report}"))
        .iter()
        .map(|warning| warning.as_str().unwrap_or_default().to_owned())
        .collect()
}

#[test]
fn the_feature_document_describes_the_composition_outputs() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(DOCUMENT);
    let document =
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{} does not ship: {error}", path.display()));
    for expected in [
        NAME,
        CLI,
        "streaming",
        "recording",
        "preview",
        "workers",
        "## Method notes",
    ] {
        assert!(
            document.contains(expected),
            "{DOCUMENT} does not describe {expected}"
        );
    }
    assert!(
        !document.contains("http://") && !document.contains("https://"),
        "{DOCUMENT} points at a system outside the application"
    );
}

#[test]
fn the_operations_widget_declares_the_composition_outputs_contract() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(WIDGET);
    let text =
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{} does not ship: {error}", path.display()));
    let document: Value =
        serde_json::from_str(&text).expect("the operations declaration parses");
    let block = document["controls"][NAME]
        .as_object()
        .unwrap_or_else(|| panic!("the declaration carries no {NAME} block"));
    let listed = |key: &str| -> Vec<String> {
        block[key]
            .as_array()
            .unwrap_or_else(|| panic!("the {NAME} block declares no {key}"))
            .iter()
            .map(|value| value.as_str().unwrap_or_default().to_owned())
            .collect()
    };
    assert_eq!(
        listed("actions"),
        ACTIONS.iter().map(|action| action.to_string()).collect::<Vec<_>>(),
        "the declared actions differ from the actions the operation answers to"
    );
    let fields: Vec<String> = listed("fields")
        .into_iter()
        .map(|field| field.split(':').next().unwrap_or_default().to_owned())
        .collect();
    for expected in FIELDS {
        assert!(
            fields.iter().any(|field| field == expected),
            "the declaration leaves {expected} unexposed: {fields:?}"
        );
    }
    assert_eq!(
        fields.len(),
        FIELDS.len(),
        "the declaration exposes a field the operation does not read: {fields:?}"
    );
    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries a content digest");
    assert_eq!(
        stored,
        disc_library::capture_studio_widgets::canonical_digest(&text),
        "the declaration content digest is stale"
    );
}

#[test]
fn the_cli_creates_two_compositions_and_starts_one_at_a_time() {
    let scratch = Scratch::new("cli");
    let data = scratch.data();

    let added = call(data, json!({"action":"add","id":"main","name":"Main delivery","scene":"Main"}));
    assert_eq!(added["format"], FORMAT);
    assert_eq!(added["count"], 1);
    let second = call(data, json!({"action":"add","id":"backup","name":"Backup delivery"}));
    assert_eq!(composition(&second, "backup")["state"], "stopped");
    assert_eq!(
        composition(&second, "backup")["budget"]["workers"],
        0,
        "an untouched composition asks for the whole host"
    );
    let cores = std::thread::available_parallelism().map_or(1, |count| count.get());
    assert_eq!(
        composition(&second, "backup")["workers"],
        json!(cores),
        "the report publishes the workers the untouched composition resolves to"
    );
    let both = call(data, json!({"action":"list"}));
    assert_eq!(both["count"], 2, "the second composition is not in the show");

    // The action may also stand outside the request object.
    let body = json!({"id":"main","kind":"streaming","target":"rtmp://live.example/main"});
    let bound = cli(data, &["bind", &body.to_string()])
        .unwrap_or_else(|error| panic!("the CLI refused to bind: {error}"));
    assert_eq!(bound["format"], FORMAT);
    assert_eq!(composition(&bound, "main")["streaming"], json!({"kind":"streaming","target":"rtmp://live.example/main"}));
    assert!(composition(&bound, "main")["recording"].is_null());

    let recorded = call(
        data,
        json!({"action":"bind","id":"main","kind":"recording","target":format!("{}/main.mp4", data.display())}),
    );
    assert_eq!(composition(&recorded, "main")["recording"]["kind"], "recording");

    let previewed = call(data, json!({"action":"bind","id":"main","kind":"preview","target":"monitor"}));
    assert_eq!(composition(&previewed, "main")["preview"]["target"], "monitor");

    let budgeted = call(
        data,
        json!({"action":"budget","id":"main","workers":4,"width":1280,"height":720,"frame_rate":30,"video_bitrate_kbps":4000,"audio_bitrate_kbps":192,"sample_rate":48000,"buffer_frames":8}),
    );
    assert_eq!(
        composition(&budgeted, "main")["budget"],
        json!({"workers":4,"width":1280,"height":720,"frame_rate":30,"video_bitrate_kbps":4000,"audio_bitrate_kbps":192,"sample_rate":48000,"buffer_frames":8}),
        "the budget of one composition does not carry every figure it was given"
    );
    let whole_show = call(data, json!({"action":"status"}));
    assert_eq!(
        composition(&whole_show, "backup")["budget"]["workers"],
        0,
        "the budget of one composition reached the other"
    );
    assert_eq!(
        composition(&whole_show, "backup")["workers"],
        json!(cores),
        "the untouched composition keeps reporting the whole host"
    );
    assert_eq!(
        composition(&whole_show, "main")["budget"]["workers"],
        4,
        "the budget of the composition that was configured is not reported"
    );

    let started = call(data, json!({"action":"start","id":"main"}));
    assert_eq!(started["receipt"]["id"], "main");
    assert_eq!(started["receipt"]["state"], "running");
    assert_eq!(started["receipt"]["runs"], 1);
    assert_eq!(started["receipt"]["untouched"], json!(["backup:stopped"]));
    assert_eq!(started["receipt"]["shared"]["available"], true);
    assert_eq!(started["receipt"]["shared"]["preview"], "viewport");

    let scoped = call(data, json!({"action":"status","id":"main"}));
    assert_eq!(scoped["count"], 1);
    assert_eq!(composition(&scoped, "main")["state"], "running");

    let listed = call(data, json!({"action":"list"}));
    assert_eq!(listed["count"], 2);
    let entry = listed["compositions"]
        .as_array()
        .expect("the list carries compositions")
        .iter()
        .find(|entry| entry["id"] == "main")
        .expect("the list carries the started composition");
    assert!(
        entry.get("budget").is_none(),
        "the list reports the whole budget of a composition: {entry}"
    );

    let second_started = call(data, json!({"action":"start","id":"backup"}));
    assert_eq!(second_started["receipt"]["untouched"], json!(["main:running"]));

    let checked = call(data, json!({"action":"check"}));
    let found = warnings(&checked);
    assert!(
        found.iter().any(|warning| warning.starts_with("backup")),
        "check does not report the running composition that delivers nowhere: {found:?}"
    );

    let stopped = call(data, json!({"action":"stop","id":"main"}));
    assert_eq!(stopped["receipt"]["state"], "stopped");
    assert_eq!(stopped["receipt"]["untouched"], json!(["backup:running"]));
    let restarted = call(data, json!({"action":"restart","id":"main"}));
    assert_eq!(restarted["receipt"]["runs"], 2);
    assert_eq!(restarted["receipt"]["state"], "running");

    let disabled = call(data, json!({"action":"disable","id":"backup"}));
    assert_eq!(composition(&disabled, "backup")["enabled"], false);
    let enabled = call(data, json!({"action":"enable","id":"backup"}));
    assert_eq!(composition(&enabled, "backup")["enabled"], true);

    let renamed = call(data, json!({"action":"rename","id":"backup","name":"Second delivery"}));
    assert_eq!(composition(&renamed, "backup")["name"], "Second delivery");

    let unbound = call(data, json!({"action":"unbind","id":"main","kind":"streaming"}));
    assert!(composition(&unbound, "main")["streaming"].is_null());
    assert!(!composition(&unbound, "main")["recording"].is_null());

    let removed = call(data, json!({"action":"remove","id":"backup"}));
    assert_eq!(removed["count"], 0, "the removed composition is still reported");
    let left = call(data, json!({"action":"list"}));
    assert_eq!(left["count"], 1, "the removal left the wrong compositions");
    assert_eq!(left["compositions"][0]["id"], "main");
}

#[test]
fn the_saved_show_survives_a_refused_request() {
    let scratch = Scratch::new("refused");
    let data = scratch.data();
    call(data, json!({"action":"add","id":"main","name":"Main delivery"}));
    call(
        data,
        json!({"action":"bind","id":"main","kind":"streaming","target":"rtmp://live.example/main"}),
    );
    call(data, json!({"action":"start","id":"main"}));
    let before = fs::read(scratch.state()).expect("the show is saved");

    for request in [
        json!({"action":"status","nonsense":true}),
        json!({"action":"frobnicate","id":"main"}),
        json!({"action":"add","id":"main","name":"Twice"}),
        json!({"action":"add","id":"program","name":"The shared program"}),
        json!({"action":"add","id":"two words","name":"Spaced"}),
        json!({"action":"bind","id":"main","kind":"streaming","target":"ftp://live.example/main"}),
        json!({"action":"bind","id":"main","kind":"recording","target":"main.avi"}),
        json!({"action":"bind","id":"missing","kind":"streaming","target":"rtmp://live.example/x"}),
        json!({"action":"bind","id":"main","kind":"streaming"}),
        json!({"action":"budget","id":"main","workers":65}),
        json!({"action":"budget","id":"main","width":127}),
        json!({"action":"budget","id":"main","sample_rate":44000}),
        json!({"action":"budget","id":"main","workers":"four"}),
        json!({"action":"start","id":"missing"}),
        json!({"action":"remove","id":"missing"}),
        json!({"action":"status","shared_preview":"somewhere"}),
    ] {
        let reason = refused(data, request.clone());
        assert!(!reason.is_empty(), "{} was refused without a reason", request);
        assert_eq!(
            fs::read(scratch.state()).expect("the show is still saved"),
            before,
            "{} changed the saved show",
            request
        );
    }

    // A stranger document on disk is refused rather than trusted.
    let stranger = scratch.state().with_file_name("stranger.json");
    fs::write(&stranger, b"{\"compositions\":[]}").expect("the stranger writes");
    let moved = scratch.state();
    fs::rename(&stranger, &moved).expect("the stranger moves into place");
    let reason = refused(data, json!({"action":"list"}));
    assert!(!reason.is_empty(), "a stranger document is trusted");
}

#[test]
fn the_shared_outputs_outlive_every_composition_action() {
    let scratch = Scratch::new("shared");
    let data = scratch.data();
    call(data, json!({"action":"add","id":"main","name":"Main delivery"}));
    let shared = call(
        data,
        json!({"action":"status","shared_preview":"multiview","shared_program":"Main"}),
    );
    assert_eq!(shared["shared"]["available"], true);
    assert_eq!(shared["shared"]["preview"], "multiview");
    assert_eq!(shared["shared"]["program"], "Main");

    let started = call(data, json!({"action":"start","id":"main"}));
    assert_eq!(started["receipt"]["shared"]["preview"], "multiview");
    assert_eq!(started["receipt"]["shared"]["program"], "Main");

    let removed = call(data, json!({"action":"remove","id":"main"}));
    assert_eq!(removed["count"], 0);
    assert_eq!(removed["shared"]["preview"], "multiview");
    assert_eq!(removed["shared"]["program"], "Main");

    let checked = call(data, json!({"action":"check"}));
    assert_eq!(checked["shared"]["preview"], "multiview");
    assert_eq!(checked["shared"]["program"], "Main");
}

#[test]
fn served_rpc_creates_binds_and_starts_composition_outputs() {
    let scratch = Scratch::new("served");
    let data = scratch.data();
    rpc::enable_mcp_settings(data);
    let (_server, port, key) = rpc::start_serve(data);

    let tools = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("the server lists no tools: {tools}"))
        .iter()
        .find(|tool| tool["name"] == NAME)
        .unwrap_or_else(|| panic!("the served tool list omits {NAME}: {tools}"));
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema does not refuse a field it does not describe"
    );
    let enumerated = |property: &str| -> Vec<String> {
        tool["inputSchema"]["properties"][property]["enum"]
            .as_array()
            .unwrap_or_else(|| panic!("the served schema does not enumerate {property}"))
            .iter()
            .map(|value| value.as_str().unwrap_or_default().to_owned())
            .collect()
    };
    assert_eq!(
        enumerated("action"),
        ACTIONS.iter().map(|action| action.to_string()).collect::<Vec<_>>(),
        "the served schema does not describe every action"
    );
    assert_eq!(
        enumerated("kind"),
        vec!["streaming".to_owned(), "recording".to_owned(), "preview".to_owned()],
        "the served schema does not describe every destination kind"
    );
    for expected in FIELDS {
        assert!(
            tool["inputSchema"]["properties"][expected].is_object(),
            "the served schema leaves {expected} undescribed"
        );
    }

    let call = |request: Value| rpc::tool_call(port, &key, NAME, request);
    let added = call(json!({"action":"add","id":"main","name":"Main delivery"}));
    assert_eq!(added["format"], FORMAT);
    let second = call(json!({"action":"add","id":"backup","name":"Backup delivery"}));
    assert_eq!(composition(&second, "backup")["state"], "stopped");
    let both = call(json!({"action":"list"}));
    assert_eq!(both["count"], 2, "the second composition is not in the show");

    call(
        json!({"action":"bind","id":"main","kind":"streaming","target":"rtmp://live.example/rpc"}),
    );
    let budgeted = call(
        json!({"action":"budget","id":"main","workers":6,"width":640,"height":360}),
    );
    assert_eq!(composition(&budgeted, "main")["budget"]["workers"], 6);
    assert_eq!(composition(&budgeted, "main")["budget"]["width"], 640);

    let started = call(json!({"action":"start","id":"main"}));
    assert_eq!(started["receipt"]["id"], "main");
    assert_eq!(started["receipt"]["state"], "running");
    assert_eq!(started["receipt"]["untouched"], json!(["backup:stopped"]));

    let status = call(json!({"action":"status","id":"main"}));
    assert_eq!(composition(&status, "main")["state"], "running");
    assert_eq!(composition(&status, "main")["streaming"]["target"], "rtmp://live.example/rpc");

    let stopped = call(json!({"action":"stop","id":"main"}));
    assert_eq!(stopped["receipt"]["state"], "stopped");

    // One bad request is refused and leaves the show the earlier ones saved.
    let before = fs::read(scratch.state()).expect("the show is saved");
    for request in [
        json!({"action":"status","nonsense":true}),
        json!({"action":"bind","id":"main","kind":"streaming","target":"ftp://live.example/rpc"}),
        json!({"action":"start","id":"missing"}),
    ] {
        let reply = rpc::rpc_reply(port, &key, "tools/call", json!({"name":NAME,"arguments":request}));
        assert!(
            reply.get("error").is_some() || reply["result"]["isError"] == true,
            "the server accepted {request}: {reply}"
        );
        assert_eq!(
            fs::read(scratch.state()).expect("the show is still saved"),
            before,
            "{request} changed the saved show"
        );
    }
}