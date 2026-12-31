//! End-to-end coverage of the Series Planner, the Episode Clock and the
//! box-set batch queueing, from the shipped binary outwards.
//!
//! Five contracts are held at once, each observed through a surface the
//! product actually ships:
//!
//! 1. The dedicated `--series-plan FILE` flag plans one series library and
//!    prints the plan the series planner produced.
//! 2. The registry operation `--series-planner JSON` reaches the same engine
//!    through the generic operation path every other operation uses, so the
//!    two spellings cannot drift apart.
//! 3. The `--serve` RPC surface lists `series_planner` among its tools and
//!    answers a call to it with the same plan.
//! 4. The operation is registered: the settings registry carries it, the
//!    operations design widget hosts its control, and the Series Planner page
//!    is compiled into the design surface.
//! 5. The planner itself: real season and episode ordering across discs, real
//!    runtime matching against the measured chapter clocks, and a real
//!    multi-disc batch where a repeated episode is set aside with a reason.
//!
//! Scope: the engine is reached only by running the real binary, so nothing
//! here stands in for a production call. The registration is checked as
//! source text and through the shipped declarations, the way the release
//! gates do it.

use std::{
    fs,
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The repository root (the package manifest directory).
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// Read a source file of the product.
fn source(rel: &str) -> String {
    fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("cannot read {rel}: {e}"))
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory inside the project work tree, removed on drop.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = std::env::temp_dir()
            .join("series-planner-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("create scratch {}: {e}", path.display()));
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Write a request file and return its path.
fn request(dir: &Path, name: &str, value: serde_json::Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, value.to_string()).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    path
}

/// Run the real binary with a dedicated data folder.
fn run_binary(args: &[&str], data: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("run the shipped binary")
}

/// Run the real binary and require it to succeed, returning its stdout.
fn plan(args: &[&str], data: &Path) -> serde_json::Value {
    let out = run_binary(args, data);
    let status = out.status;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        status.success(),
        "the binary failed with {status}\nstdout: {stdout}\nstderr: {stderr}"
    );
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("the plan is not JSON ({e}): {stdout}"))
}

/// One episode of a planned library.
fn episode<'a>(value: &'a serde_json::Value, index: usize) -> &'a serde_json::Value {
    &value["episodes"][index]
}

// The request every planning test starts from: one disc carrying two
// episodes, whose chapter clocks are the measurement the planner reads.
fn two_episode_request(library: &Path) -> serde_json::Value {
    serde_json::json!({
        "show": "Example Show",
        "destination": library,
        "discs": [{
            "label": "EXAMPLE SHOW S01 D1",
            "disc": 1,
            "titles": [
                {"title": 1, "expected_ms": 2700000, "start_ms": [0, 60000]},
                {"title": 2, "expected_ms": 2640000, "start_ms": [0, 55000]}
            ]
        }]
    })
}

/// Contract 1: the dedicated flag plans the library from a request file.
#[test]
fn the_dedicated_flag_plans_one_series_library() {
    let data = TempDir::new("dedicated-flag");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let file = request(data.path(), "series.json", two_episode_request(&library));

    let value = plan(&["--series-plan", file.to_str().unwrap()], data.path());

    assert_eq!(value["show_folder"], "Example Show");
    assert_eq!(value["destination"].as_str(), library.to_str());
    assert_eq!(value["ordering"], "disc-numbers");
    assert_eq!(value["validation"]["ok"], true, "{:?}", value["validation"]);
    assert_eq!(value["episodes"].as_array().unwrap().len(), 2);
    assert_eq!(episode(&value, 0)["file"], "Example Show - S01E01.mp4");
    assert_eq!(episode(&value, 1)["file"], "Example Show - S01E02.mp4");
    assert_eq!(
        episode(&value, 0)["path"].as_str(),
        Some(
            format!(
                "{}/Example Show/Season 01/Example Show - S01E01.mp4",
                library.display()
            )
            .as_str()
        )
    );
}

/// Contract 1: the flag names the file it needs, and refuses a request the
/// engine cannot read rather than planning something from it.
#[test]
fn the_dedicated_flag_refuses_a_request_it_cannot_read() {
    let data = TempDir::new("refused-request");

    let out = run_binary(&["--series-plan"], data.path());
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !out.status.success(),
        "the flag without a file must fail the command"
    );
    assert!(
        stderr.contains("--series-plan"),
        "the refusal must name the flag: {stderr}"
    );

    let missing = data.path().join("absent.json");
    let out = run_binary(&["--series-plan", missing.to_str().unwrap()], data.path());
    let status = out.status;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !status.success(),
        "an absent request file must fail the command"
    );
    assert!(
        stdout.trim().is_empty(),
        "a refusal must not print a plan: {stdout}"
    );
    assert!(
        stderr.contains("absent.json"),
        "the refusal must name the file it could not read: {stderr}"
    );

    let blank = request(data.path(), "blank.json", serde_json::json!({"show": "  "}));
    let out = run_binary(&["--series-plan", blank.to_str().unwrap()], data.path());
    let status = out.status;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(
        !status.success(),
        "a request without a series name must fail"
    );
    assert!(
        stdout.trim().is_empty(),
        "a refused request must not print a plan: {stdout}"
    );
    assert!(
        stderr.contains("series"),
        "the refusal must say what is missing: {stderr}"
    );
}

/// Contract 2: the registry operation reaches the same engine, so the two
/// spellings of the command cannot drift apart.
#[test]
fn the_registry_operation_reaches_the_same_engine() {
    let data = TempDir::new("registry-operation");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let by_file = plan(
        &[
            "--series-plan",
            request(data.path(), "a.json", two_episode_request(&library))
                .to_str()
                .unwrap(),
        ],
        data.path(),
    );
    let by_flag = plan(
        &[
            "--series-planner",
            &two_episode_request(&library).to_string(),
        ],
        data.path(),
    );
    assert_eq!(
        by_flag, by_file,
        "both spellings must plan the same library"
    );

    // The operation is registered, so the generated help advertises it and
    // the registry carries its descriptor.
    let help = run_binary(&["--help"], data.path());
    let stdout = String::from_utf8_lossy(&help.stdout).to_string();
    assert!(
        stdout.contains("--series-planner"),
        "the help must advertise the registered operation: {stdout}"
    );
    let registry = source("src/settings_registry.rs");
    assert!(
        registry.contains("\"series_planner\""),
        "the operation must stay registered in the settings registry"
    );
}

/// Contract 2: Operations-panel-shaped input carrying `request_file` (with no
/// inline `discs`) succeeds through `--series-planner`, applies overrides, and
/// produces scoped refusals when `request_file` cannot be read.
#[test]
fn the_operations_panel_request_file_plans_and_overrides() {
    let data = TempDir::new("op-request-file");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let file = request(data.path(), "panel.json", two_episode_request(&library));

    let by_dedicated = plan(&["--series-plan", file.to_str().unwrap()], data.path());
    let by_panel_shape = plan(
        &[
            "--series-planner",
            &serde_json::json!({
                "request_file": file
            })
            .to_string(),
        ],
        data.path(),
    );
    assert_eq!(
        by_panel_shape, by_dedicated,
        "Operations-panel request_file input must produce the exact same plan"
    );

    let alt_library = data.path().join("alt-library");
    fs::create_dir_all(&alt_library).unwrap();
    let overridden = plan(
        &[
            "--series-planner",
            &serde_json::json!({
                "request_file": file,
                "show": "Panel Override",
                "year": 2024,
                "destination": alt_library,
                "extension": "mkv"
            })
            .to_string(),
        ],
        data.path(),
    );
    assert_eq!(overridden["show_folder"], "Panel Override (2024)");
    assert_eq!(overridden["destination"].as_str(), alt_library.to_str());
    assert_eq!(
        episode(&overridden, 0)["file"],
        "Panel Override - S01E01.mkv"
    );
    assert_eq!(
        episode(&overridden, 1)["file"],
        "Panel Override - S01E02.mkv"
    );

    // Season override applies when the disc label does not carry a season.
    let seasonless = request(
        data.path(),
        "seasonless.json",
        serde_json::json!({
            "show": "Example Show",
            "destination": library,
            "discs": [{
                "label": "EXAMPLE SHOW DISC 1",
                "disc": 1,
                "titles": [
                    {"title": 1, "expected_ms": 2700000, "start_ms": [0, 60000]}
                ]
            }]
        }),
    );
    let season_override = plan(
        &[
            "--series-planner",
            &serde_json::json!({
                "request_file": seasonless,
                "season": 3
            })
            .to_string(),
        ],
        data.path(),
    );
    assert_eq!(
        episode(&season_override, 0)["file"],
        "Example Show - S03E01.mp4"
    );

    let missing = data.path().join("missing-panel.json");
    let out = run_binary(
        &[
            "--series-planner",
            &serde_json::json!({"request_file": missing}).to_string(),
        ],
        data.path(),
    );
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success(), "missing request_file must fail");
    assert!(
        stdout.trim().is_empty(),
        "refusal must not print a plan: {stdout}"
    );
    assert!(
        stderr.contains("missing-panel.json"),
        "refusal must name the missing file: {stderr}"
    );
}

/// Contract 2: a refusal from the engine is reported, not swallowed.
#[test]
fn the_registry_operation_reports_an_engine_refusal() {
    let data = TempDir::new("engine-refusal");
    let out = run_binary(
        &["--series-planner", r#"{"show":"Example Show","discs":[]}"#],
        data.path(),
    );
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success(), "an empty request must fail");
    assert!(
        stderr.contains("disc"),
        "the refusal must say what is missing: {stderr}"
    );
}

/// Contract 3: the served RPC surface lists the operation and answers a call
/// to it with the plan the engine produces.
#[test]
fn the_served_rpc_surface_carries_the_operation() {
    let data = TempDir::new("served-rpc");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();

    // The MCP door is a saved setting, so it is written into the data folder
    // the same way the product persists it.
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.path().join("settings"), settings).unwrap();
    let req_file = request(
        data.path(),
        "rpc-series.json",
        two_episode_request(&library),
    );

    // The port is taken from an ephemeral bind, so a parallel run of the suite
    // cannot hand two servers the same one.
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve a port");
        listener.local_addr().expect("the reserved port").port()
    };
    let mut server: Child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", data.path())
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the served product");
    serve_round_trip(
        &mut server,
        port,
        &two_episode_request(&library),
        &req_file,
        &library,
        data.path(),
    );
    let _ = server.kill();
    let _ = server.wait();
}

/// Query the served product until it answers, then read the plan back.
fn serve_round_trip(
    server: &mut Child,
    port: u16,
    request: &serde_json::Value,
    req_file: &Path,
    library: &Path,
    data: &Path,
) {
    let address = format!("127.0.0.1:{port}");
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while TcpStream::connect(&address).is_err() {
        let exited = server.try_wait().ok().flatten();
        assert!(
            exited.is_none(),
            "the served product exited before answering on {address}: {exited:?}"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "the served product never answered on {address}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // The bearer key is written into the data folder once the server is up.
    let key_path = data.join("server.key");
    let mut key = None;
    while key.is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "the served product never wrote its bearer key"
        );
        key = fs::read_to_string(&key_path).ok();
        if key.is_none() {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let key = key.unwrap().trim().to_owned();

    let tools = post(
        &address,
        &key,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    );
    let names: Vec<String> = tools["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("tools/list returned no tools: {tools}"))
        .iter()
        .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
        .collect();
    assert!(
        names.iter().any(|name| name == "series_planner"),
        "the served surface must list series_planner: {names:?}"
    );

    // Every registered operation is served through its `input` argument, so
    // the request the command line reads from a file is the request the server
    // plans from here.
    let called = post(
        &address,
        &key,
        &format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"series_planner","arguments":{{"input":{request}}}}}}}"#
        ),
    );
    let text = called["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("the call returned no content: {called}"));
    let value: serde_json::Value = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("the call is not a plan ({e}): {text}"));
    assert_eq!(value["show_folder"], "Example Show");
    assert_eq!(value["ordering"], "disc-numbers");
    assert_eq!(episode(&value, 0)["file"], "Example Show - S01E01.mp4");
    assert_eq!(episode(&value, 1)["file"], "Example Show - S01E02.mp4");
    assert_eq!(value["destination"].as_str(), library.to_str());

    // Direct request_file form (Operations-panel shape) also succeeds over RPC.
    let direct_file_call = post(
        &address,
        &key,
        &serde_json::json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "series_planner",
                "arguments": {
                    "request_file": req_file,
                    "show": "RPC Override"
                }
            }
        })
        .to_string(),
    );
    let direct_text = direct_file_call["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| {
            panic!("the direct request_file call returned no content: {direct_file_call}")
        });
    let direct_plan: serde_json::Value = serde_json::from_str(direct_text)
        .unwrap_or_else(|e| panic!("the direct call is not a plan ({e}): {direct_text}"));
    assert_eq!(direct_plan["show_folder"], "RPC Override");
    assert_eq!(
        episode(&direct_plan, 0)["file"],
        "RPC Override - S01E01.mp4"
    );

    // A scoped refusal on a missing request_file must stay local and leave
    // unrelated tools healthy.
    let refused = post(
        &address,
        &key,
        &serde_json::json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "series_planner",
                "arguments": {
                    "request_file": data.join("no-such-rpc.json")
                }
            }
        })
        .to_string(),
    );
    assert_eq!(
        refused["result"]["isError"],
        serde_json::json!(true),
        "{refused}"
    );
    let jobs = post(
        &address,
        &key,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"list_jobs","arguments":{}}}"#,
    );
    assert_ne!(jobs["result"]["isError"], serde_json::json!(true), "{jobs}");
}

/// One JSON-RPC POST over a plain socket, read to the end of the frame.
///
/// The server closes every connection after one answer, so each call carries
/// its own connection, and the Host header must name the port the server
/// listens on or the request is refused.
fn post(address: &str, key: &str, body: &str) -> serde_json::Value {
    let mut stream = TcpStream::connect(address).expect("connect to the served product");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("bound the read");
    let request = format!(
        "POST /mcp HTTP/1.1\r\nhost: {address}\r\nauthorization: Bearer {key}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .expect("write the request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read the response");
    let raw = String::from_utf8_lossy(&raw).to_string();
    let body = raw
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
        .unwrap_or_else(|| panic!("the response carried no body: {raw}"));
    serde_json::from_str(body.trim_end())
        .unwrap_or_else(|e| panic!("the response is not JSON ({e}): {body}"))
}

/// Contract 4: the operation is registered on every surface the product
/// reaches it through.
#[test]
fn the_operation_is_registered_on_every_surface() {
    // The operations design widget hosts the control the Operations panel
    // derives its list from. The conformance layer recomputes its digest on
    // every read, which is what keeps a stale one from being served.
    let widget = source("design/widgets/widget.disc-library.operations.dzv3");
    let widget: serde_json::Value =
        serde_json::from_str(&widget).expect("the operations widget must be valid JSON");
    let control = widget["controls"]["series_planner"]
        .as_object()
        .unwrap_or_else(|| {
            panic!(
                "the operations widget must host the series_planner control: {}",
                widget["controls"]
            )
        });
    assert_eq!(control["label"].as_str(), Some("Series planner"));
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap_or_else(|| panic!("the control must declare its fields: {control:?}"))
        .iter()
        .filter_map(|field| field.as_str())
        .collect();
    assert!(
        fields.contains(&"show:text"),
        "the control must declare the request the engine reads: {fields:?}"
    );
    let stored = widget["content_digest"].as_str().expect("a content digest");
    let digest = stored.strip_prefix("sha256:").expect("a sha256 digest");
    assert_eq!(digest.len(), 64, "the digest is not a sha256: {stored}");
    assert!(
        digest.chars().all(|c| c.is_ascii_hexdigit()),
        "the digest is not hex: {stored}"
    );

    // The Series Planner page is compiled into the design surface, and the
    // product builds the page identity from it.
    let build = source("build.rs");
    assert!(
        build.contains("\"series\""),
        "the Series Planner page must be compiled into the design surface"
    );
    let page = source("design/pages/page.disc-library.series.dzv3");
    let page: serde_json::Value =
        serde_json::from_str(&page).expect("the Series Planner page must be valid JSON");
    assert_eq!(page["title"], serde_json::json!("Series Planner"));

    // The page is wired into the window and reaches the engine.
    let ui = source("src/ui.rs");
    assert!(
        ui.contains("Series,"),
        "the window must carry a Series page"
    );
    assert!(
        ui.contains("include!(\"ui_series_tab.rs\");"),
        "the Series Planner page must be compiled into the window"
    );
    let tab = source("src/ui_series_tab.rs");
    assert!(
        tab.contains("crate::series_planner::plan("),
        "the page must plan through the series planner"
    );
    assert!(
        tab.contains("check_space("),
        "the page must check the box set against the volume"
    );

    // The CLI and the RPC surface both reach the operation.
    let main = source("src/main.rs");
    assert!(
        main.contains("--series-plan"),
        "the binary must carry the dedicated flag"
    );
    let bridge = source("src/bridge.rs");
    assert!(
        bridge.contains("settings_registry::OPERATIONS"),
        "the served surface must enumerate the registered operations"
    );
}

/// Contract 5: real season and episode ordering across a multi-disc batch,
/// with a repeated episode set aside and a reason recorded.
#[test]
fn a_multi_disc_batch_orders_episodes_and_sets_repeats_aside() {
    let data = TempDir::new("multi-disc-batch");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let value = serde_json::json!({
        "show": "Example Show",
        "year": 2019,
        "destination": library,
        "discs": [
            {
                "label": "EXAMPLE SHOW S01 D2",
                "disc": 2,
                "titles": [
                    {"title": 1, "expected_ms": 2760000, "start_ms": [0, 70000]},
                    {"title": 2, "expected_ms": 2640000, "start_ms": [0, 65000]}
                ]
            },
            {
                "label": "EXAMPLE SHOW S01 D1",
                "disc": 1,
                "titles": [
                    {"title": 1, "expected_ms": 2700000, "start_ms": [0, 60000]},
                    {"title": 2, "expected_ms": 2640000, "start_ms": [0, 55000]},
                    {"title": 3, "expected_ms": 45000, "start_ms": [0, 20000]}
                ]
            },
            {
                "label": "EXAMPLE SHOW S01 D3",
                "disc": 3,
                "first": 1,
                "titles": [
                    {"title": 1, "expected_ms": 2700000, "start_ms": [0, 60000]},
                    {"title": 2, "expected_ms": 2640000, "start_ms": [0, 55000]}
                ]
            }
        ]
    });
    let file = request(data.path(), "batch.json", value.clone());
    let planned = plan(&["--series-plan", file.to_str().unwrap()], data.path());

    // The discs are ordered by their disc numbers, not by the order they were
    // handed over in, and every episode carries the disc it was read from.
    let discs = planned["discs"].as_array().unwrap();
    let labels: Vec<&str> = discs
        .iter()
        .map(|disc| disc["label"].as_str().unwrap())
        .collect();
    assert_eq!(
        labels,
        [
            "EXAMPLE SHOW S01 D1",
            "EXAMPLE SHOW S01 D2",
            "EXAMPLE SHOW S01 D3"
        ],
        "the batch must be ordered by the disc numbers the discs carry"
    );

    // The episodes are numbered in order across the whole batch: the first
    // disc's two episodes are 01 and 02 and the second disc continues at 03.
    let episodes = planned["episodes"].as_array().unwrap();
    let files: Vec<&str> = episodes
        .iter()
        .map(|entry| entry["file"].as_str().unwrap())
        .collect();
    assert_eq!(
        files,
        vec![
            "Example Show - S01E01.mp4",
            "Example Show - S01E02.mp4",
            "Example Show - S01E03.mp4",
            "Example Show - S01E04.mp4",
        ],
        "the batch must be numbered in episode order"
    );
    assert_eq!(
        episodes
            .iter()
            .map(|entry| entry["disc"].as_i64())
            .collect::<Vec<_>>(),
        vec![Some(1), Some(1), Some(2), Some(2)],
        "every episode must carry the disc it was read from"
    );
    assert!(
        episodes
            .iter()
            .all(|entry| entry["season"].as_i64() == Some(1)),
        "every episode of one season belongs to one season"
    );

    // The third title of the first disc is too short to be an episode: it is
    // set aside with the measurement that set it aside.
    let excluded: Vec<&serde_json::Value> = discs
        .iter()
        .flat_map(|disc| disc["excluded"].as_array().unwrap().iter())
        .collect();
    assert_eq!(
        excluded.len(),
        1,
        "the short title must be set aside: {planned}"
    );
    assert_eq!(excluded[0]["title"], 3);
    assert_eq!(excluded[0]["role"], "short");
    assert!(
        excluded[0]["reason"].as_str().unwrap().contains("45000"),
        "the reason must carry the measurement: {:?}",
        excluded[0]["reason"]
    );

    // The last disc repeats the episodes the first two discs already carry:
    // it is set aside whole, with a reason on every entry and a note on the
    // plan, instead of being numbered a second time.
    assert_eq!(
        discs[2]["episodes"].as_array().unwrap().len(),
        0,
        "a disc that repeats planned episodes carries no episode of its own"
    );
    let repeats: Vec<&serde_json::Value> = discs
        .iter()
        .flat_map(|disc| disc["duplicates"].as_array().unwrap().iter())
        .collect();
    assert_eq!(
        repeats.len(),
        2,
        "both repeated titles must be set aside: {planned}"
    );
    for entry in &repeats {
        assert_eq!(entry["role"], "episode");
        assert!(
            entry["reason"].as_str().unwrap().contains("repeats"),
            "a repeated title must carry its reason: {:?}",
            entry["reason"]
        );
    }
    let notes: Vec<&str> = planned["notes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|note| note.as_str())
        .collect();
    assert!(
        notes
            .iter()
            .any(|note| note.contains("repeats episodes already planned")),
        "the plan must record the repeat: {notes:?}"
    );

    // The show folder carries the year the request named.
    assert_eq!(planned["show_folder"], "Example Show (2019)");
    assert_eq!(planned["ordering"], "disc-numbers");
    assert_eq!(
        planned["validation"]["ok"], true,
        "{:?}",
        planned["validation"]
    );

    // The same batch planned through the registry operation is identical.
    let by_flag = plan(&["--series-planner", &value.to_string()], data.path());
    assert_eq!(by_flag, planned);
}

/// Contract 5: the episode clock reads the measured chapter clocks, so a
/// boundary the discs agree on is reported as a hint with its measurements.
#[test]
fn the_episode_clock_reads_the_measured_chapter_clocks() {
    let data = TempDir::new("episode-clock");
    let library = data.path().join("library");
    fs::create_dir_all(&library).unwrap();
    let value = serde_json::json!({
        "show": "Example Show",
        "destination": library,
        "discs": [{
            "label": "EXAMPLE SHOW S01 D1",
            "disc": 1,
            "titles": [
                {"title": 1, "expected_ms": 2700000, "start_ms": [0, 60000, 2640000]},
                {"title": 2, "expected_ms": 2640000, "start_ms": [0, 55000, 2585000]},
                {"title": 3, "expected_ms": 2700000, "start_ms": [0, 61000, 2639000]}
            ]
        }]
    });
    let file = request(data.path(), "clock.json", value);
    let planned = plan(&["--series-plan", file.to_str().unwrap()], data.path());

    let hints = planned["hints"].as_array().unwrap();
    assert!(
        !hints.is_empty(),
        "the chapter clocks must produce a boundary hint: {planned}"
    );
    for hint in hints {
        let kind = hint["kind"].as_str().unwrap();
        assert!(
            ["opening", "recap", "credits"].contains(&kind),
            "an unknown hint kind was reported: {kind}"
        );
        assert!(hint["length_ms"].as_u64().unwrap() > 0);
        assert!(hint["min_ms"].as_u64().unwrap() <= hint["length_ms"].as_u64().unwrap());
        assert!(hint["length_ms"].as_u64().unwrap() <= hint["max_ms"].as_u64().unwrap());
        assert!(hint["agreement"].as_u64().unwrap() >= 1);
    }
}
