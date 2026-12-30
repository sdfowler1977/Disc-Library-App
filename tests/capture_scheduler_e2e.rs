//! End-to-end proof of the stream capture scheduler and the automatic split.
//!
//! Everything here drives the real product: the `--capture-scheduler`
//! operation on the command line, the same operation over the `--serve` MCP
//! and JSON-RPC surfaces, the saved settings that drive the split rules, and
//! the shipped automatic-split engine that cuts a recording into its tracks,
//! episodes or chapters. There are no mocks and no stubs.
//!
//! The recording exercises a real product-owned in-process Studio capture
//! scene (encoded with the product's own H.264/AAC encoders and decoded by
//! `MediaFileSource`) alongside the boundary detector, fade-safe cut points,
//! and output naming so every test runs end-to-end without any external display
//! server or outside program.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::capture_splitter::{
    name_segments, naming_template, plan, BoundaryDetector, BoundaryKind, SplitRules, SplitTick,
    SplitUnit, DEFAULT_NAMING_TEMPLATE,
};
use disc_library::settings_registry::{Mode, Origin, SettingValue, SettingsRegistry};
use disc_library::streaming_outputs::FileNameTemplate;
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// The scratch space every test works in
// ---------------------------------------------------------------------------

struct Scratch(PathBuf);

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir();
        let dir = root.join(format!("capture-scheduler-e2e-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is made");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data directory is made");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The product, run against one data directory.
fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    command.env_remove("DISC_LIVE_HOME");
    command.env_remove("DISC_NODE_HOME");
    command.env_remove("DISC_CLIENT_HOME");
    command.env_remove("XDG_CONFIG_HOME");
    command.env_remove("XDG_DATA_HOME");
    command.env_remove("HOME");
    command.env("DISC_LIBRARY_DATA", data);
    command
}

/// Run the operation on the command line and return its report.
fn run(data: &Path, request: &Value) -> Result<Value, String> {
    let output = command(data)
        .arg("--capture-scheduler")
        .arg(request.to_string())
        .output()
        .expect("the product runs");
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_owned());
    }
    serde_json::from_slice(&output.stdout).map_err(|e| {
        format!(
            "the report is not JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// Run the operation on the command line and return its refusal.
fn refused(data: &Path, request: &Value) -> String {
    match run(data, request) {
        Ok(report) => panic!("the request was accepted: {report}"),
        Err(message) => message,
    }
}

/// Save a setting on the command line.
fn set_setting(data: &Path, key: &str, value: &str) {
    let output = command(data)
        .args(["--settings-set", &format!("{key}={value}")])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the setting {key} was refused: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The file the scheduler keeps its schedules in.
fn schedule_file(data: &Path) -> PathBuf {
    data.join("capture-schedules.json")
}

// ---------------------------------------------------------------------------
// The schedules
// ---------------------------------------------------------------------------

#[test]
fn a_schedule_survives_the_command_line_and_the_saved_file() {
    let scratch = Scratch::new("crud");
    let data = scratch.data();
    let folder = data.join("recordings");

    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Evening news",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30,
            "folder": folder.to_string_lossy(),
            "mode": "studio",
            "split": true
        }),
    )
    .expect("the schedule is added");
    let schedule = &added["schedule"];
    assert_eq!(schedule["name"], "Evening news");
    assert_eq!(schedule["trigger"]["kind"], "at");
    assert_eq!(schedule["trigger"]["minute"], 600);
    assert_eq!(schedule["duration_minutes"], 30);
    assert_eq!(schedule["enabled"], true);
    assert_eq!(schedule["split"], true);
    assert_eq!(schedule["mode"], "studio");
    assert_eq!(schedule["folder"], folder.to_string_lossy().as_ref());
    let id = schedule["id"].as_str().expect("the schedule is named").to_owned();
    assert!(!id.is_empty(), "the schedule carries an identity");

    // The list holds the schedule the product just saved.
    let listed = run(&data, &json!({"action": "list"})).expect("the list reads");
    let schedules = listed["schedules"].as_array().expect("the list is an array");
    assert_eq!(schedules.len(), 1, "the list holds the one schedule");
    assert_eq!(schedules[0]["id"], id);

    // The schedule is on disk, not only in the answer.
    let saved: Value =
        serde_json::from_slice(&fs::read(schedule_file(&data)).expect("the scheduler saved its file"))
            .expect("the saved file is JSON");
    let saved_schedules = saved["schedules"].as_array().expect("the file holds schedules");
    assert_eq!(saved_schedules.len(), 1);
    assert_eq!(saved_schedules[0]["name"], "Evening news");

    // A new name and a new length are kept.
    let updated = run(
        &data,
        &json!({
            "action": "update",
            "id": id,
            "name": "Evening news replay",
            "duration_minutes": 45
        }),
    )
    .expect("the schedule is updated");
    assert_eq!(updated["schedule"]["name"], "Evening news replay");
    assert_eq!(updated["schedule"]["duration_minutes"], 45);

    // The schedule can be turned off and on again.
    let disabled = run(&data, &json!({"action": "disable", "id": id}))
        .expect("the schedule is disabled");
    assert_eq!(disabled["schedule"]["enabled"], false);
    let enabled = run(&data, &json!({"action": "enable", "id": id}))
        .expect("the schedule is enabled");
    assert_eq!(enabled["schedule"]["enabled"], true);

    // And it can be taken away.
    let removed = run(&data, &json!({"action": "remove", "id": id}))
        .expect("the schedule is removed");
    assert_eq!(removed["id"], id);
    assert_eq!(removed["removed"], true);
    let listed = run(&data, &json!({"action": "list"})).expect("the list reads");
    assert!(
        listed["schedules"].as_array().expect("the list is an array").is_empty(),
        "the schedule is gone"
    );
    let saved: Value =
        serde_json::from_slice(&fs::read(schedule_file(&data)).expect("the scheduler saved its file"))
            .expect("the saved file is JSON");
    assert!(
        saved["schedules"].as_array().expect("the file holds schedules").is_empty(),
        "the saved file holds no schedule"
    );
}

#[test]
fn two_schedules_that_can_never_run_together_are_refused() {
    let scratch = Scratch::new("conflict");
    let data = scratch.data();

    run(
        &data,
        &json!({
            "action": "add",
            "name": "Evening news",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30
        }),
    )
    .expect("the first schedule is added");

    // The same minute would have the recorder in two places at once.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Late news",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("600") || message.contains("overlap"),
        "the refusal names the clash: {message}"
    );

    // A repeating schedule that runs over the one-shot is refused too.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Nightly round-up",
            "trigger": {"kind": "every", "every_minutes": 30, "from_minute": 600},
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("600") || message.contains("overlap"),
        "the refusal names the clash: {message}"
    );

    // A schedule that runs at another time of the day is fine.
    run(
        &data,
        &json!({
            "action": "add",
            "name": "Late news",
            "trigger": {"kind": "at", "minute": 700},
            "duration_minutes": 30
        }),
    )
    .expect("the second schedule is added");
    let listed = run(&data, &json!({"action": "list"})).expect("the list reads");
    assert_eq!(
        listed["schedules"].as_array().expect("the list is an array").len(),
        2,
        "both schedules are kept"
    );
}

#[test]
fn a_repeating_schedule_that_reaches_a_later_schedule_is_refused() {
    let scratch = Scratch::new("conflict-late");
    let data = scratch.data();

    run(
        &data,
        &json!({
            "action": "add",
            "name": "Evening news",
            "trigger": {"kind": "at", "minute": 960},
            "duration_minutes": 30
        }),
    )
    .expect("the first schedule is added");

    // The repeating schedule fires at 600, 960, 1320 and so on, so it
    // reaches the one-shot schedule at 960 even though it starts far away
    // from it.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Nightly round-up",
            "trigger": {"kind": "every", "every_minutes": 360, "from_minute": 600},
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("960"),
        "the refusal names the minute of the day: {message}"
    );
}

#[test]
fn a_request_the_scheduler_cannot_honour_is_refused() {
    let scratch = Scratch::new("refusals");
    let data = scratch.data();

    // An action the scheduler does not know.
    let message = refused(&data, &json!({"action": "fly"}));
    assert!(
        message.contains("fly") || message.contains("action"),
        "the refusal names the action: {message}"
    );

    // A field no action reads.
    let message = refused(&data, &json!({"action": "list", "colour": "blue"}));
    assert!(
        message.contains("colour"),
        "the refusal names the field: {message}"
    );

    // A trigger the scheduler cannot read.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Broken",
            "trigger": {"kind": "whenever"},
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("whenever"),
        "the refusal names the trigger: {message}"
    );

    // A signal the scheduler cannot watch for.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Broken",
            "trigger": {"kind": "on_start", "signal": {"kind": "moon_phase"}},
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("moon_phase"),
        "the refusal names the signal: {message}"
    );

    // A schedule with no trigger at all.
    let message = refused(&data, &json!({"action": "add", "name": "Broken"}));
    assert!(
        message.contains("trigger"),
        "the refusal names the trigger: {message}"
    );

    // A timed schedule with no length would never stop.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Broken",
            "trigger": {"kind": "at", "minute": 600}
        }),
    );
    assert!(
        message.contains("length"),
        "the refusal names the missing length: {message}"
    );
}

#[test]
fn a_recording_that_is_not_measured_cannot_be_cut_into_parts() {
    let scratch = Scratch::new("measured");
    let data = scratch.data();

    // The plain recording carries no sound and is not measured while it
    // runs, so the product refuses to promise a cut it cannot deliver.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Plain grab",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30,
            "mode": "automatic",
            "split": true
        }),
    );
    assert!(
        message.contains("studio"),
        "the refusal names the way out: {message}"
    );

    // Without the cut the plain recording is fine.
    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Plain grab",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30,
            "mode": "automatic"
        }),
    )
    .expect("the plain recording is added");
    assert_eq!(added["schedule"]["split"], false);
    assert_eq!(added["schedule"]["mode"], "automatic");
}

#[test]
fn the_panel_shape_of_a_trigger_makes_the_same_schedule() {
    let scratch = Scratch::new("flat");
    let data = scratch.data();

    // The one-shot trigger the panel offers.
    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Evening news",
            "trigger_kind": "at",
            "minute": 600,
            "duration_minutes": 30
        }),
    )
    .expect("the schedule is added");
    assert_eq!(added["schedule"]["trigger"]["kind"], "at");
    assert_eq!(added["schedule"]["trigger"]["minute"], 600);

    // The repeating trigger the panel offers. It runs at another time of the
    // day, so it does not fight the one-shot schedule above.
    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Nightly round-up",
            "trigger_kind": "every",
            "every_minutes": 30,
            "from_minute": 900,
            "duration_minutes": 30
        }),
    )
    .expect("the schedule is added");
    assert_eq!(added["schedule"]["trigger"]["kind"], "every");
    assert_eq!(added["schedule"]["trigger"]["every_minutes"], 30);
    assert_eq!(added["schedule"]["trigger"]["from_minute"], 900);

    // The start trigger the panel offers.
    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Record the player",
            "trigger_kind": "on_start",
            "signal": "window_title",
            "contains": "Streamer",
            "duration_minutes": 30
        }),
    )
    .expect("the schedule is added");
    assert_eq!(added["schedule"]["trigger"]["kind"], "on_start");
    assert_eq!(added["schedule"]["trigger"]["signal"]["kind"], "window_title");
    assert_eq!(added["schedule"]["trigger"]["signal"]["contains"], "Streamer");

    // A repeating schedule needs to say how often it comes back.
    let message = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Broken",
            "trigger_kind": "every",
            "duration_minutes": 30
        }),
    );
    assert!(
        message.contains("every_minutes"),
        "the refusal names the missing field: {message}"
    );
}

// ---------------------------------------------------------------------------
// The rules the automatic split runs on
// ---------------------------------------------------------------------------

#[test]
fn the_split_rules_follow_the_saved_settings() {
    let scratch = Scratch::new("rules");
    let data = scratch.data();

    // The product's own defaults.
    let rules = run(&data, &json!({"action": "rules"})).expect("the rules read");
    assert_eq!(rules["rules"]["enabled"], true);
    assert_eq!(rules["rules"]["unit"], "track");
    assert_eq!(rules["rules"]["silence_dbfs"], -45.0);
    assert_eq!(rules["rules"]["min_silence_ms"], 1200);
    assert_eq!(rules["rules"]["scene_ratio_percent"], 400);
    assert_eq!(rules["rules"]["min_segment_ms"], 30000);
    assert_eq!(rules["rules"]["pre_roll_ms"], 250);
    assert_eq!(rules["rules"]["post_roll_ms"], 250);
    assert_eq!(rules["rules"]["naming_template"], DEFAULT_NAMING_TEMPLATE);

    // The professional mode's own knobs. They are only reachable in the
    // professional mode, so the mode is switched first.
    set_setting(&data, "capture.mode", "professional");
    set_setting(&data, "capture_scheduler.min_silence_ms", "900");
    set_setting(&data, "capture_scheduler.split_unit", "episode");
    set_setting(&data, "capture_scheduler.silence_db", "-38.5");
    set_setting(&data, "capture_scheduler.pre_roll_ms", "400");
    set_setting(&data, "capture_scheduler.naming_template", "{scene}-{index}");

    let rules = run(&data, &json!({"action": "rules"})).expect("the rules read");
    assert_eq!(rules["rules"]["enabled"], true);
    assert_eq!(rules["rules"]["unit"], "episode");
    assert_eq!(rules["rules"]["silence_dbfs"], -38.5);
    assert_eq!(rules["rules"]["min_silence_ms"], 900);
    assert_eq!(rules["rules"]["pre_roll_ms"], 400);
    assert_eq!(
        rules["rules"]["naming_template"], "{scene}-{index}",
        "the saved naming template is the one the split uses"
    );

    // And the switch itself.
    set_setting(&data, "capture_scheduler.auto_split", "false");
    let rules = run(&data, &json!({"action": "rules"})).expect("the rules read");
    assert_eq!(rules["rules"]["enabled"], false);
}

#[test]
fn the_saved_settings_describe_the_split_knobs() {
    let scratch = Scratch::new("describe");
    let data = scratch.data();
    let output = command(&data)
        .arg("--settings-describe")
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the settings describe: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let entries: Vec<Value> =
        serde_json::from_slice(&output.stdout).expect("the report is a list of settings");
    let keys: Vec<&str> = entries
        .iter()
        .filter_map(|entry| entry["key"].as_str())
        .collect();
    for key in [
        "capture_scheduler.auto_split",
        "capture_scheduler.split_unit",
        "capture_scheduler.silence_db",
        "capture_scheduler.min_silence_ms",
        "capture_scheduler.scene_ratio",
        "capture_scheduler.min_segment_ms",
        "capture_scheduler.pre_roll_ms",
        "capture_scheduler.post_roll_ms",
        "capture_scheduler.naming_template",
        "capture_scheduler.episode_title",
        "capture_scheduler.split_metrics_queue_capacity",
        "capture_scheduler.tick_interval_ms",
        "capture_scheduler.split_poll_interval_ms",
        "capture_scheduler.settings_refresh_polls",
        "capture_scheduler.signal_cooldown_seconds",
        "capture_scheduler.lease_ttl_ms",
        "capture_scheduler.max_duration_minutes",
        "capture_scheduler.scene_confirm_frames",
        "capture_scheduler.motion_average_weight",
    ] {
        assert!(keys.contains(&key), "the settings describe {key}");
    }
}

// ---------------------------------------------------------------------------
// The served product
// ---------------------------------------------------------------------------

/// The served product, with the door it opens.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn rpc(&self, method: &str, params: Value) -> Value {
        let response = post(
            self.port,
            &self.key,
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
        );
        assert!(
            response.get("error").is_none(),
            "unexpected JSON-RPC error on {method}: {response}"
        );
        response["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(true),
            "the {name} call must fail for {arguments}: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Start the product on the loopback interface and open its door.
fn server(data: &Path) -> Server {
    server_with_env_and_args(data, &[], &[])
}

fn server_with_env_and_args(data: &Path, envs: &[(&str, &str)], extra_args: &[&str]) -> Server {
    server_with_options(data, envs, &[], extra_args)
}

fn server_headless(data: &Path) -> Server {
    server_with_options(data, &[], &["DISPLAY", "WAYLAND_DISPLAY"], &[])
}

fn server_headless_with_env_and_args(
    data: &Path,
    envs: &[(&str, &str)],
    extra_args: &[&str],
) -> Server {
    server_with_options(data, envs, &["DISPLAY", "WAYLAND_DISPLAY"], extra_args)
}

fn server_with_options(
    data: &Path,
    envs: &[(&str, &str)],
    remove_envs: &[&str],
    extra_args: &[&str],
) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let mut cmd = command(data);
    for &k in remove_envs {
        cmd.env_remove(k);
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let mut args: Vec<String> = vec!["--serve".to_owned(), port.to_string()];
    args.extend(extra_args.iter().map(|s| (*s).to_owned()));
    let mut child = cmd
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product serves");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server announces its address");
    let address = line.trim().to_string();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "the server did not serve on loopback: {address:?}"
    );
    let key = fs::read_to_string(data.join("server.key"))
        .unwrap_or_else(|e| panic!("the bearer key is written: {e}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

/// Ask the served product one thing and return its answer.
fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server listens");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("the read times out");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("the request is written");
    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).expect("the status line arrives");
    let mut length = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("a header line arrives");
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok();
            }
        }
    }
    let mut bytes = vec![0_u8; length.unwrap_or(0)];
    reader
        .read_exact(&mut bytes)
        .expect("the whole body arrives");
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("the reply parses: {e}"))
}

#[test]
fn the_served_product_exposes_the_scheduler() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    // The MCP door is a saved setting, and the server writes its key once
    // it is up.
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    let server = server(&data);

    // The tool is offered with the strict schema.
    let tools = server.rpc("tools/list", json!({}));
    let tools = tools["tools"].as_array().expect("the tools are listed");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "capture_scheduler")
        .expect("the scheduler is offered");
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    let actions = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("the actions are listed");
    for action in [
        "list",
        "add",
        "update",
        "remove",
        "enable",
        "disable",
        "arm",
        "disarm",
        "status",
        "start",
        "stop",
        "rules",
        "due",
    ] {
        assert!(
            actions.iter().any(|value| value == action),
            "the schema offers {action}"
        );
    }

    // The operation answers over the same door.
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Served schedule",
            "trigger": {"kind": "at", "minute": 700},
            "duration_minutes": 30
        }),
    );
    assert_eq!(added["schedule"]["name"], "Served schedule");

    let listed = server.call("capture_scheduler", json!({"action": "list"}));
    assert_eq!(
        listed["schedules"].as_array().expect("the list is an array").len(),
        1,
        "the served product kept the schedule"
    );

    // A field no action reads is refused over the door as well.
    let message = server.fails("capture_scheduler", json!({"action": "list", "colour": "blue"}));
    assert!(
        message.contains("colour"),
        "the refusal names the field: {message}"
    );

    // The served product arms and disarms cleanly without deadlocking.
    let armed = server.call("capture_scheduler", json!({"action": "arm"}));
    assert_eq!(armed["armed"], json!(true));
    let disarmed = server.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], json!(false));

    // The direct JSON-RPC method answers too.
    let direct = server.rpc("capture_scheduler", json!({"action": "status"}));
    assert!(
        direct.get("schedules").is_some() || direct.get("running").is_some(),
        "the direct method answers: {direct}"
    );
}

// ---------------------------------------------------------------------------
// Real-media helpers and the split engine
// ---------------------------------------------------------------------------

fn write_real_mp4(path: &Path, fps: u32, frame_lumas: &[u8]) {
    use disc_library::media_pipeline::aac::AacEncoder;
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

    let width = 64u32;
    let height = 48u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
    cfg.use_cabac = false;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer =
        Mp4Writer::create(path, width, height, fps, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(enc.avcc_record());
    let frame_us = 1_000_000u64 / u64::from(fps.max(1));
    for (i, &luma) in frame_lumas.iter().enumerate() {
        let y = vec![luma; (width * height) as usize];
        let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
        let (pkt, _) =
            enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
        writer
            .write_video_sample(&pkt.avcc_sample, pkt.keyframe)
            .unwrap();
    }
    let sample_rate = 48_000u32;
    let channels = 2u16;
    let aac = AacEncoder::new(sample_rate, channels, 128);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Audio".to_owned(),
        *b"eng",
        sample_rate,
        channels,
        aac.audio_specific_config(),
    ));
    let total_samples =
        ((frame_lumas.len() as u64) * u64::from(sample_rate)) / u64::from(fps.max(1));
    let aac_frames = (total_samples / 1024).max(1) as usize;
    let pcm = vec![2_000i16; aac_frames * 1024 * usize::from(channels)];
    for frame in aac.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(audio_track, &frame.data).unwrap();
    }
    writer.finish().unwrap();
}

fn decode_mp4_luma_summary(path: &Path) -> (u8, u8, usize, u64) {
    use disc_library::media_pipeline::h264::BaselineH264Decoder;
    use disc_library::media_pipeline::mp4;

    let tracks = mp4::read_tracks(path).expect("mp4 tracks read");
    let video = tracks.iter().find(|t| t.is_video()).expect("video track");
    let dur_ms = (video.duration_ticks * 1_000) / u64::from(video.timescale.max(1));
    let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record).expect("decoder");
    let mut file = fs::File::open(path).unwrap();
    let mut buf = Vec::new();
    let mut first = 0u8;
    let mut last = 0u8;
    for idx in 0..video.sizes.len() {
        mp4::read_sample_into(&mut file, video, idx, &mut buf).unwrap();
        let pic = dec.decode_avcc_sample(&buf).expect("frame decodes");
        let mean = (pic.y.iter().map(|&v| u64::from(v)).sum::<u64>() / pic.y.len().max(1) as u64) as u8;
        if idx == 0 {
            first = mean;
        }
        last = mean;
    }
    (first, last, video.sizes.len(), dur_ms)
}

/// Write a real, playable H.264/AAC MP4 using the product's own encoders and
/// register it as the active Studio capture scene (`<data>/capture-scenes`) so
/// live Studio capture and automatic splitting run completely in-process
/// through the product with zero display server or external programs.
fn install_in_process_capture_scene(scratch_root: &Path, data: &Path) -> PathBuf {
    let source_mp4 = scratch_root.join("in-process-capture-source.mp4");
    let mut lumas = Vec::with_capacity(20);
    for idx in 0..20usize {
        lumas.push(if idx < 10 { 48u8 } else { 208u8 });
    }
    write_real_mp4(&source_mp4, 10, &lumas);
    let scenes = json!({
        "version": 1,
        "active": 0,
        "scenes": [{
            "name": "In-Process Capture Source",
            "width": 64,
            "height": 48,
            "layers": [{
                "name": "Media Feed",
                "source": {
                    "kind": "media",
                    "id": source_mp4.to_string_lossy()
                },
                "x": 0,
                "y": 0,
                "width": 64,
                "height": 48,
                "visible": true
            }]
        }]
    });
    fs::write(
        data.join("capture-scenes"),
        serde_json::to_string_pretty(&scenes).expect("scene JSON serializes"),
    )
    .expect("capture-scenes written");
    source_mp4
}

#[test]
fn the_split_engine_cuts_a_recording_into_its_parts() {
    let mut rules = SplitRules::default();
    rules.min_segment_ms = 2_000;
    rules.min_silence_ms = 1_000;
    rules.pre_roll_ms = 300;
    rules.post_roll_ms = 300;

    // A quiet stretch of two seconds is a cut.
    let mut detector = BoundaryDetector::new(rules.clone());
    detector.feed(&SplitTick {
        at_ms: 0,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 10,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 2_000,
        audio_dbfs_tenths: Some(-700),
        motion_energy: 10,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 3_000,
        audio_dbfs_tenths: Some(-700),
        motion_energy: 10,
        episode_title: None,
    });
    let silence = detector
        .feed(&SplitTick {
            at_ms: 4_000,
            audio_dbfs_tenths: Some(-200),
            motion_energy: 10,
            episode_title: None,
        })
        .expect("the quiet stretch is a boundary");
    assert_eq!(silence.kind, BoundaryKind::Silence);
    assert_eq!(silence.at_ms, 3_000);

    // A jump in the picture within the real 0..=765 mean_channel_motion metric
    // range is a cut as well.
    let mut detector = BoundaryDetector::new(rules.clone());
    detector.feed(&SplitTick {
        at_ms: 0,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 12,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 1_000,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 14,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 3_000,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 280,
        episode_title: None,
    });
    let scene = detector
        .feed(&SplitTick {
            at_ms: 3_100,
            audio_dbfs_tenths: Some(-200),
            motion_energy: 310,
            episode_title: None,
        })
        .expect("the change in the picture within 0..=765 is a boundary");
    assert_eq!(scene.kind, BoundaryKind::SceneChange);

    // The parts are planned with the fade-safe overlap around each cut.
    let segments = plan(&[silence], 6_000, &rules);
    assert_eq!(segments.len(), 2, "the recording is cut in two");
    assert_eq!(segments[0].index, 1);
    assert_eq!(segments[0].start_ms, 0);
    assert_eq!(segments[0].end_ms, 3_300);
    assert_eq!(segments[1].index, 2);
    assert_eq!(segments[1].start_ms, 2_700);
    assert_eq!(segments[1].end_ms, 6_000);
    assert_eq!(segments[0].end_ms - segments[1].start_ms, 600);

    // Real encoded H.264 + AAC MP4 parts on disk (segment 1 at base = dark
    // 0..3000ms, rotated segment 2 at _part2 = bright 3000..6000ms).
    let scratch = Scratch::new("real-media-split");
    let data = scratch.data();
    let folder = scratch.0.join("recordings");
    fs::create_dir_all(&folder).expect("the folder is made");
    let base = folder.join("capture.mp4");
    let second = folder.join("capture_part2.mp4");
    write_real_mp4(&base, 10, &vec![32u8; 30]);
    write_real_mp4(&second, 10, &vec![224u8; 30]);

    let template = FileNameTemplate::parse("{scene}-{index}").expect("the template reads");
    let names = name_segments(
        &base,
        &segments,
        &template,
        "2026-12-26",
        "20-00-00",
        "Evening news",
        "Studio",
    )
    .expect("the real media parts are materialized with roll timing and named");
    assert_eq!(names.len(), 2);
    assert_eq!(
        names[0].file_name().expect("the name reads").to_string_lossy(),
        "Evening-news-1.mp4"
    );
    assert_eq!(
        names[1].file_name().expect("the name reads").to_string_lossy(),
        "Evening-news-2.mp4"
    );
    assert!(base.exists(), "raw base recording must be preserved on disk");
    assert!(second.exists(), "raw _part2 recording must be preserved on disk");

    // Verify real MP4 probing via the shipped CLI binary and decode the actual
    // output frames to confirm pre/post-roll overlap is physically encoded.
    for path in &names {
        let probe = command(&data)
            .args(["--probe", path.to_str().unwrap()])
            .output()
            .expect("probe runs");
        assert!(
            probe.status.success(),
            "disc-library --probe failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
    }
    let (p1_first, p1_last, p1_frames, p1_dur) = decode_mp4_luma_summary(&names[0]);
    let (p2_first, p2_last, p2_frames, p2_dur) = decode_mp4_luma_summary(&names[1]);
    assert!(p1_dur >= 3_200, "part 1 must include 300ms post-roll (got {p1_dur} ms)");
    assert!(p2_dur >= 3_200, "part 2 must include 300ms pre-roll (got {p2_dur} ms)");
    assert!(p1_frames >= 33, "part 1 frame count with post-roll: {p1_frames}");
    assert!(p2_frames >= 33, "part 2 frame count with pre-roll: {p2_frames}");
    assert!(p1_first < 80, "part 1 starts in dark scene: {p1_first}");
    assert!(p1_last > 180, "part 1 ends with bright post-roll frames: {p1_last}");
    assert!(p2_first < 80, "part 2 starts with dark pre-roll frames: {p2_first}");
    assert!(p2_last > 180, "part 2 ends in bright scene: {p2_last}");

    // A missing expected part must fail loudly, not be silently skipped.
    let missing_base = folder.join("incomplete.mp4");
    write_real_mp4(&missing_base, 10, &vec![40u8; 30]);
    let err = name_segments(
        &missing_base,
        &segments,
        &template,
        "2026-12-26",
        "20-00-00",
        "Missing check",
        "Studio",
    )
    .expect_err("missing _part2 must fail");
    assert!(
        err.contains("part 2") || err.contains("incomplete_part2.mp4"),
        "error must identify the missing part: {err}"
    );
}

#[test]
fn the_split_rules_allow_uncapped_r16_values_and_episode_title() {
    let scratch = Scratch::new("r16-uncapped");
    let data = scratch.data();

    set_setting(&data, "capture_scheduler.min_silence_ms", "60000");
    set_setting(&data, "capture_scheduler.scene_ratio", "5000");
    set_setting(&data, "capture_scheduler.min_segment_ms", "1200000");
    set_setting(&data, "capture_scheduler.pre_roll_ms", "15000");
    set_setting(&data, "capture_scheduler.post_roll_ms", "15000");
    set_setting(&data, "capture_scheduler.episode_title", "Show S01E01");
    set_setting(
        &data,
        "capture_scheduler.split_metrics_queue_capacity",
        "16384",
    );

    let rules = run(&data, &json!({"action": "rules"})).expect("rules read");
    assert_eq!(rules["rules"]["min_silence_ms"], 60_000);
    assert_eq!(rules["rules"]["scene_ratio_percent"], 5_000);
    assert_eq!(rules["rules"]["min_segment_ms"], 1_200_000);
    assert_eq!(rules["rules"]["pre_roll_ms"], 15_000);
    assert_eq!(rules["rules"]["post_roll_ms"], 15_000);
    assert_eq!(rules["rules"]["episode_title"], "Show S01E01");
    assert_eq!(rules["rules"]["split_metrics_queue_capacity"], 16_384);
    assert_eq!(rules["rules"]["split_metrics_queue_uncapped"], false);

    // YOLO mode lifts the split metrics queue cap automatically.
    set_setting(&data, "memory_budget.mode", "yolo");
    let yolo_rules = run(&data, &json!({"action": "rules"})).expect("yolo rules read");
    assert_eq!(yolo_rules["rules"]["yolo"], true);
    assert_eq!(yolo_rules["rules"]["split_metrics_queue_uncapped"], true);

    // Explicit 0 capacity also uncaps outside YOLO mode.
    set_setting(&data, "memory_budget.mode", "standard");
    set_setting(&data, "capture_scheduler.split_metrics_queue_capacity", "0");
    let zero_rules = run(&data, &json!({"action": "rules"})).expect("zero cap rules read");
    assert_eq!(zero_rules["rules"]["split_metrics_queue_capacity"], 0);
    assert_eq!(zero_rules["rules"]["split_metrics_queue_uncapped"], true);

    // Schedule add/update carries episode_title, split_metrics_queue_capacity, and yolo cleanly through CLI.
    let added = run(
        &data,
        &json!({
            "action": "add",
            "name": "Series Capture",
            "trigger": {"kind": "at", "minute": 800},
            "duration_minutes": 60,
            "episode_title": "Pilot",
            "split_metrics_queue_capacity": 8192,
            "yolo": true
        }),
    )
    .expect("schedule with episode_title adds");
    assert_eq!(added["schedule"]["episode_title"], "Pilot");
    assert_eq!(added["schedule"]["split_metrics_queue_capacity"], 8192);
    assert_eq!(added["schedule"]["yolo"], true);
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();
    let updated = run(
        &data,
        &json!({
            "action": "update",
            "id": id,
            "episode_title": "Episode 2",
            "split_metrics_queue_capacity": 0,
            "yolo": false
        }),
    )
    .expect("schedule episode_title updates");
    assert_eq!(updated["schedule"]["episode_title"], "Episode 2");
    assert_eq!(updated["schedule"]["split_metrics_queue_capacity"], 0);
    assert_eq!(updated["schedule"]["yolo"], false);
}

#[test]
fn cross_midnight_overlapping_schedules_are_refused_via_cli() {
    let scratch = Scratch::new("cross-midnight-cli");
    let data = scratch.data();

    // 23:30 (minute 1410) for 120 minutes runs until 01:30 (minute 90) the next day.
    run(
        &data,
        &json!({
            "action": "add",
            "name": "Late Night Broadcast",
            "trigger": {"kind": "at", "minute": 1410},
            "duration_minutes": 120
        }),
    )
    .expect("late-night schedule adds");

    // 00:30 (minute 30) for 30 minutes overlaps 00:30..01:00 and MUST be refused.
    let err = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Early Morning Replay",
            "trigger": {"kind": "at", "minute": 30},
            "duration_minutes": 30
        }),
    );
    assert!(
        err.contains("Late Night Broadcast") && (err.contains("30") || err.contains("60")),
        "cross-midnight overlap refusal must name the clashing schedule and window: {err}"
    );

    // 01:30 (minute 90) starts right when the first recording finishes, so it MUST succeed.
    let after = run(
        &data,
        &json!({
            "action": "add",
            "name": "After Midnight Clear",
            "trigger": {"kind": "at", "minute": 90},
            "duration_minutes": 30
        }),
    )
    .expect("non-overlapping 01:30 schedule adds");
    let after_id = after["schedule"]["id"].as_str().unwrap().to_owned();

    // Updating the 01:30 schedule backward to 01:00 (minute 60) must be refused as cross-midnight overlap.
    let update_err = refused(
        &data,
        &json!({
            "action": "update",
            "id": after_id,
            "trigger": {"kind": "at", "minute": 60}
        }),
    );
    assert!(
        update_err.contains("Late Night Broadcast"),
        "cross-midnight overlap on update must be refused: {update_err}"
    );
}

#[test]
fn scheduled_start_failure_records_last_error_and_keeps_served_scheduler_available() {
    let scratch = Scratch::new("scheduled-start-failure-rpc");
    let data = scratch.data();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");
    // Create a real regular file where the output folder should be so scheduled launch fails authentically.
    let blocked_folder = scratch.0.join("blocked-output-folder");
    fs::write(&blocked_folder, b"not-a-directory").expect("blocking file written");

    let server = server(&data);
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Blocked Scheduled Show",
            "trigger": {"kind": "every", "every_minutes": 1, "from_minute": 0},
            "duration_minutes": 1,
            "folder": blocked_folder.to_string_lossy(),
            "mode": "studio",
            "split": false
        }),
    );
    assert_eq!(added["schedule"]["name"], "Blocked Scheduled Show");

    let armed = server.call("capture_scheduler", json!({"action": "arm"}));
    assert_eq!(armed["armed"], true);

    // Poll status until the armed clock thread fires the due schedule and records the launch failure.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut observed_error: Option<String> = None;
    let mut last_status = Value::Null;
    while std::time::Instant::now() < deadline {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        last_status = st.clone();
        if let Some(err) = st["last_error"].as_str().filter(|s| !s.is_empty()) {
            observed_error = Some(err.to_owned());
            break;
        }
        std::thread::sleep(Duration::from_millis(150));
    }

    let err = observed_error.unwrap_or_else(|| {
        panic!("scheduled start failure was discarded; status stayed: {last_status}")
    });
    assert!(
        err.contains("Blocked Scheduled Show") && err.contains("Could not create"),
        "last_error must surface the actual scheduled start failure: {err}"
    );
    assert_eq!(
        last_status["armed"], true,
        "scoped failure must leave scheduler armed: {last_status}"
    );
    assert_eq!(
        last_status["running"],
        json!([]),
        "failed start must not leave phantom running entry: {last_status}"
    );

    // A local launch failure must not change an unrelated settings operation.
    let unrelated_setting = server.call(
        "settings_get",
        json!({"key": "capture_scheduler.auto_split"}),
    );
    assert_eq!(
        unrelated_setting["value"],
        json!(true),
        "the scoped launch failure must leave an unrelated settings read available"
    );

    // Scoped failure isolation: subsequent list and disarm operations continue working cleanly.
    let listed = server.call("capture_scheduler", json!({"action": "list"}));
    assert_eq!(listed["count"], 1);
    let disarmed = server.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], false);
}

/// Serialize live display-capture E2E tests within this test binary so
/// concurrent tests do not contend on the single X11 display / CPU encoder
/// under default `cargo test` parallelism.
fn live_capture_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[test]
fn the_served_product_splits_real_live_capture_into_parts_with_roll() {
    let _live_guard = live_capture_guard();
    let scratch = Scratch::new("live-split-rpc");
    let data = scratch.data();
    let recordings = scratch.0.join("recordings");
    fs::create_dir_all(&recordings).expect("recordings dir");
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    // Configure fast episode splitting with non-zero pre/post-roll so a live
    // recording splits into real MP4 parts with verified roll overlap.
    // Run in YOLO mode with an explicit split metrics queue capacity so the
    // live capture also proves R16 queue uncapping end to end.
    set_setting(&data, "memory_budget.mode", "yolo");
    set_setting(
        &data,
        "capture_scheduler.split_metrics_queue_capacity",
        "4096",
    );
    set_setting(&data, "capture_scheduler.auto_split", "true");
    set_setting(&data, "capture_scheduler.split_unit", "episode");
    set_setting(&data, "capture_scheduler.min_segment_ms", "800");
    set_setting(&data, "capture_scheduler.pre_roll_ms", "200");
    set_setting(&data, "capture_scheduler.post_roll_ms", "200");
    set_setting(&data, "capture_scheduler.naming_template", "{title}-{index}");
    install_in_process_capture_scene(&scratch.0, &data);

    let server = server_headless(&data);
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Live Split E2E",
            "trigger": {"kind": "at", "minute": 900},
            "duration_minutes": 5,
            "folder": recordings.to_string_lossy(),
            "mode": "studio",
            "split": true,
            "episode_title": "Live Episode 1",
            "split_metrics_queue_capacity": 4096,
            "yolo": true
        }),
    );
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();
    assert_eq!(added["schedule"]["split_metrics_queue_capacity"], 4096);
    assert_eq!(added["schedule"]["yolo"], true);

    server.call("capture_scheduler", json!({"action": "start", "id": id}));

    // Wait until the studio recorder has actually entered Recording state so
    // Part 1 captures real frames before the live episode transition.
    let wait_start = std::time::Instant::now();
    loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let running = st["running"].as_array().and_then(|arr| arr.first());
        let state = running
            .map(|r| r["state"].clone())
            .unwrap_or(Value::Null);
        if state == json!("recording") {
            assert!(
                running
                    .and_then(|r| r["latest_metrics_pts_ms"].as_u64())
                    .is_some(),
                "capture state must not report recording before it publishes a measured frame: {st}"
            );
            break;
        }
        if state.is_object() {
            panic!("live capture failed during startup: {st}");
        }
        assert!(
            wait_start.elapsed() < Duration::from_secs(30),
            "live capture did not reach recording state in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Record Part 1 until the live metrics timeline advances past min_segment_ms (800 ms).
    let part1_deadline = std::time::Instant::now() + Duration::from_secs(30);
    let pts_before_change: u64 = loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let pts = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|r| r["latest_metrics_pts_ms"].as_u64());
        if let Some(pts_ms) = pts {
            if pts_ms >= 1_200 {
                break pts_ms;
            }
        }
        assert!(
            std::time::Instant::now() < part1_deadline,
            "live capture metrics timeline did not reach 1200ms in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    // Switch live episode_title -> triggers Episode boundary on the metrics
    // timeline -> live _part2.mp4 rotation!
    let updated = server.call(
        "capture_scheduler",
        json!({
            "action": "update",
            "id": id,
            "episode_title": "Live Episode 2"
        }),
    );
    assert_eq!(updated["schedule"]["episode_title"], "Live Episode 2");

    // Wait until the live split monitor observes the Episode boundary on the
    // metrics timeline and capture the metrics pts right around the change.
    let split_deadline = std::time::Instant::now() + Duration::from_secs(10);
    let (live_boundary_ms, pts_after_change) = loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let running = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .cloned()
            .unwrap_or(Value::Null);
        let boundary = running["boundaries"].as_array().and_then(|arr| {
            arr.iter()
                .find(|b| b["kind"] == json!("episode") && b["title"] == json!("Live Episode 2"))
                .cloned()
        });
        if let Some(b) = boundary {
            let at_ms = b["at_ms"].as_u64().expect("boundary at_ms");
            let pts_now = running["latest_metrics_pts_ms"].as_u64().unwrap_or(at_ms);
            break (at_ms, pts_now);
        }
        assert!(
            std::time::Instant::now() < split_deadline,
            "live episode-title change did not produce a split boundary on the metrics timeline: {st}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        live_boundary_ms >= pts_before_change,
        "episode split boundary ({live_boundary_ms} ms) must not be backdated before title change ({pts_before_change} ms)"
    );
    assert!(
        live_boundary_ms <= pts_after_change.saturating_add(500),
        "episode split boundary ({live_boundary_ms} ms) must match the metrics timeline around the title change ({pts_after_change} ms)"
    );

    // Record Part 2 for ~1.5 seconds so _part2.mp4 encodes real video & audio frames.
    std::thread::sleep(Duration::from_millis(1_500));

    // Stop joins the worker, materializes roll timing, tags titles, and returns the parts.
    let stopped = server.call("capture_scheduler", json!({"action": "stop"}));
    assert_eq!(stopped["stopped"], json!(1));
    let boundaries = stopped["boundaries"]
        .as_array()
        .expect("stop returns observed split boundaries");
    let ep_boundary = boundaries
        .iter()
        .find(|b| b["kind"] == json!("episode") && b["title"] == json!("Live Episode 2"))
        .unwrap_or_else(|| panic!("stop must report the Live Episode 2 boundary: {stopped}"));
    assert_eq!(ep_boundary["at_ms"].as_u64(), Some(live_boundary_ms));
    let parts = stopped["parts"]
        .as_array()
        .expect("stop returns materialized parts array");
    assert!(
        parts.len() >= 2,
        "live auto-split must produce at least 2 real media parts, got: {stopped}"
    );
    let part_names: Vec<String> = parts
        .iter()
        .map(|p| {
            PathBuf::from(p.as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(
        part_names.iter().any(|n| n.contains("Live-Episode-1")),
        "part 1 must carry initial episode title: {part_names:?}"
    );
    assert!(
        part_names.iter().any(|n| n.contains("Live-Episode-2")),
        "part 2 must carry updated episode title: {part_names:?}"
    );
    for part_val in parts {
        let part_path = PathBuf::from(part_val.as_str().expect("part path is string"));
        assert!(
            part_path.is_file(),
            "split part must exist on disk: {}",
            part_path.display()
        );
        let probe = command(&data)
            .args(["--probe", part_path.to_str().unwrap()])
            .output()
            .expect("probe runs");
        assert!(
            probe.status.success(),
            "disc-library --probe failed on live split part {}: {}",
            part_path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&part_path)
            .expect("live split part is readable MP4");
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .expect("live split part has video track");
        assert!(
            !video.sizes.is_empty(),
            "live split part {} has video frames",
            part_path.display()
        );
    }

    // Confirm status also preserves and reports the finalized parts and boundaries.
    let status_after_stop = server.call("capture_scheduler", json!({"action": "status"}));
    assert_eq!(status_after_stop["running"], json!([]));
    assert_eq!(status_after_stop["last_error"], Value::Null);
    assert_eq!(status_after_stop["last_parts"], stopped["parts"]);
    assert_eq!(status_after_stop["last_boundaries"], stopped["boundaries"]);
}

#[test]
fn live_settings_episode_title_change_splits_at_corresponding_metrics_timeline_point() {
    let _live_guard = live_capture_guard();
    let scratch = Scratch::new("live-settings-episode-split");
    let data = scratch.data();
    let recordings = scratch.0.join("recordings");
    fs::create_dir_all(&recordings).expect("recordings dir");
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    set_setting(&data, "memory_budget.mode", "yolo");
    set_setting(&data, "capture_scheduler.auto_split", "true");
    set_setting(&data, "capture_scheduler.split_unit", "episode");
    set_setting(&data, "capture_scheduler.min_segment_ms", "800");
    set_setting(&data, "capture_scheduler.pre_roll_ms", "150");
    set_setting(&data, "capture_scheduler.post_roll_ms", "150");
    set_setting(&data, "capture_scheduler.naming_template", "{title}-{index}");
    set_setting(&data, "capture_scheduler.episode_title", "Timeline Ep 1");
    install_in_process_capture_scene(&scratch.0, &data);

    let server = server_headless(&data);
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Settings Timeline Split",
            "trigger": {"kind": "at", "minute": 920},
            "duration_minutes": 5,
            "folder": recordings.to_string_lossy(),
            "mode": "studio",
            "split": true
        }),
    );
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();

    server.call("capture_scheduler", json!({"action": "start", "id": id}));

    // Wait until live recording reaches at least 1200ms on the metrics timeline.
    let deadline = std::time::Instant::now() + Duration::from_secs(35);
    let pts_before_settings_change: u64 = loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let running = st["running"].as_array().and_then(|arr| arr.first());
        if let Some(run) = running {
            if run["state"].is_object() {
                panic!("live capture failed during startup: {st}");
            }
            if run["state"] == json!("recording") {
                if let Some(pts) = run["latest_metrics_pts_ms"].as_u64() {
                    if pts >= 1_200 {
                        break pts;
                    }
                }
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "live capture did not reach 1200ms on metrics timeline: {st}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    // Change capture_scheduler.episode_title via MCP settings_set during live capture.
    let set_res = server.call(
        "settings_set",
        json!({
            "key": "capture_scheduler.episode_title",
            "value": "Timeline Ep 2"
        }),
    );
    assert_eq!(set_res["value"], json!("Timeline Ep 2"));

    // Confirm the live boundary triggers at the corresponding metrics-timeline timestamp.
    let split_deadline = std::time::Instant::now() + Duration::from_secs(10);
    let (boundary_at_ms, pts_after_settings_change) = loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let running = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .cloned()
            .unwrap_or(Value::Null);
        let found = running["boundaries"].as_array().and_then(|arr| {
            arr.iter()
                .find(|b| b["kind"] == json!("episode") && b["title"] == json!("Timeline Ep 2"))
                .cloned()
        });
        if let Some(b) = found {
            let at_ms = b["at_ms"].as_u64().expect("boundary at_ms");
            let pts_now = running["latest_metrics_pts_ms"].as_u64().unwrap_or(at_ms);
            break (at_ms, pts_now);
        }
        assert!(
            std::time::Instant::now() < split_deadline,
            "settings_set episode_title change did not split live capture on metrics timeline: {st}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    assert!(
        boundary_at_ms >= pts_before_settings_change,
        "split boundary ({boundary_at_ms} ms) must not precede settings change ({pts_before_settings_change} ms)"
    );
    assert!(
        boundary_at_ms <= pts_after_settings_change.saturating_add(500),
        "split boundary ({boundary_at_ms} ms) must align with metrics timeline ({pts_after_settings_change} ms)"
    );

    // Record Part 2 for ~1.5s, then stop and verify both MP4 parts.
    std::thread::sleep(Duration::from_millis(1_500));
    let stopped = server.call("capture_scheduler", json!({"action": "stop"}));
    assert_eq!(stopped["stopped"], json!(1));
    let parts = stopped["parts"].as_array().expect("parts array");
    assert!(
        parts.len() >= 2,
        "live settings episode_title split must produce at least 2 MP4 parts: {stopped}"
    );
    let names: Vec<String> = parts
        .iter()
        .map(|p| {
            PathBuf::from(p.as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert!(
        names.iter().any(|n| n.contains("Timeline-Ep-1")),
        "part 1 must carry Timeline Ep 1: {names:?}"
    );
    assert!(
        names.iter().any(|n| n.contains("Timeline-Ep-2")),
        "part 2 must carry Timeline Ep 2: {names:?}"
    );
    for p in parts {
        let path = PathBuf::from(p.as_str().unwrap());
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&path)
            .expect("split part is valid MP4");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert!(!video.sizes.is_empty(), "split part has encoded frames");
    }
}

#[test]
fn the_split_rules_read_the_settings_the_product_saved() {
    let mut registry = SettingsRegistry::new();
    // The numbers behind the split are the professional mode's controls.
    registry.set_mode(Mode::Professional);
    let save = |registry: &mut SettingsRegistry, key: &str, value: SettingValue| {
        registry
            .set(key, value, Origin::UserOverride)
            .unwrap_or_else(|e| panic!("the setting {key} is saved: {e}"));
    };
    save(
        &mut registry,
        "capture_scheduler.auto_split",
        SettingValue::Bool(true),
    );
    save(
        &mut registry,
        "capture_scheduler.split_unit",
        SettingValue::Text("chapter".to_owned()),
    );
    save(
        &mut registry,
        "capture_scheduler.silence_db",
        SettingValue::Float(-30.0),
    );
    save(
        &mut registry,
        "capture_scheduler.min_silence_ms",
        SettingValue::Int(800),
    );
    save(
        &mut registry,
        "capture_scheduler.scene_ratio",
        SettingValue::Int(250),
    );
    save(
        &mut registry,
        "capture_scheduler.min_segment_ms",
        SettingValue::Int(15_000),
    );
    save(
        &mut registry,
        "capture_scheduler.pre_roll_ms",
        SettingValue::Int(100),
    );
    save(
        &mut registry,
        "capture_scheduler.post_roll_ms",
        SettingValue::Int(300),
    );

    let rules = SplitRules::from_registry(&registry);
    assert!(rules.enabled);
    assert_eq!(rules.unit, SplitUnit::Chapter);
    assert_eq!(rules.silence_dbfs, -30.0f32);
    assert_eq!(rules.min_silence_ms, 800);
    assert_eq!(rules.scene_ratio_percent, 250);
    assert_eq!(rules.min_segment_ms, 15_000);
    assert_eq!(rules.pre_roll_ms, 100);
    assert_eq!(rules.post_roll_ms, 300);

    // The naming template follows the saved one, and the product's own
    // default is the one the split falls back on.
    assert_eq!(DEFAULT_NAMING_TEMPLATE, "{title}-{index}");
    let mut registry = SettingsRegistry::new();
    registry.set_mode(Mode::Professional);
    save(
        &mut registry,
        "capture_scheduler.naming_template",
        SettingValue::Text("{scene}-{index}".to_owned()),
    );
    let template = naming_template(&registry).expect("the template reads");
    assert_eq!(template.as_str(), "{scene}-{index}");
}

#[test]
fn the_served_product_preserves_parts_when_disarmed_during_live_recording() {
    let _live_guard = live_capture_guard();
    let scratch = Scratch::new("live-disarm-results");
    let data = scratch.data();
    let recordings = scratch.0.join("recordings");
    fs::create_dir_all(&recordings).expect("recordings dir");
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    set_setting(&data, "capture_scheduler.auto_split", "false");
    install_in_process_capture_scene(&scratch.0, &data);

    let server = server_headless(&data);
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Disarm Live Capture",
            "trigger": {"kind": "at", "minute": 940},
            "duration_minutes": 5,
            "folder": recordings.to_string_lossy(),
            "mode": "studio",
            "split": false
        }),
    );
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();

    let armed = server.call("capture_scheduler", json!({"action": "arm"}));
    assert_eq!(armed["armed"], json!(true));

    server.call("capture_scheduler", json!({"action": "start", "id": id}));

    // Wait until the real Studio capture is actively recording frames.
    let wait_start = std::time::Instant::now();
    loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let state = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .map(|r| r["state"].clone())
            .unwrap_or(Value::Null);
        if state == json!("recording") {
            break;
        }
        if state.is_object() {
            panic!("live capture failed during startup: {st}");
        }
        assert!(
            wait_start.elapsed() < Duration::from_secs(30),
            "live capture did not reach recording state in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_millis(1_500));

    // Disarm while recording is live: must join worker and deliver final parts.
    let disarmed = server.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], json!(false));
    assert_eq!(disarmed["stopped"], json!(1));
    assert_eq!(disarmed["last_error"], Value::Null);
    let disarm_parts = disarmed["parts"]
        .as_array()
        .expect("disarm returns finalized parts array");
    assert!(
        !disarm_parts.is_empty(),
        "disarm during live recording must preserve final parts: {disarmed}"
    );
    assert_eq!(disarmed["last_parts"], disarmed["parts"]);

    // Subsequent status must also preserve the finalized parts with running=[].
    let st = server.call("capture_scheduler", json!({"action": "status"}));
    assert_eq!(st["armed"], json!(false));
    assert_eq!(st["running"], json!([]));
    assert_eq!(st["last_error"], Value::Null);
    assert_eq!(st["last_parts"], disarmed["parts"]);

    for part_val in disarm_parts {
        let part_path = PathBuf::from(part_val.as_str().expect("part path string"));
        assert!(
            part_path.is_file(),
            "disarm output part must exist on disk: {}",
            part_path.display()
        );
        let probe = command(&data)
            .args(["--probe", part_path.to_str().unwrap()])
            .output()
            .expect("probe runs");
        assert!(
            probe.status.success(),
            "disc-library --probe failed on disarm output {}: {}",
            part_path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&part_path)
            .expect("disarm output is valid MP4");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert!(!video.sizes.is_empty(), "disarm output has real video frames");
    }
}

#[test]
fn the_served_product_preserves_parts_on_scheduled_duration_expiry() {
    let _live_guard = live_capture_guard();
    let scratch = Scratch::new("live-duration-expiry");
    let data = scratch.data();
    let recordings = scratch.0.join("recordings");
    fs::create_dir_all(&recordings).expect("recordings dir");
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    set_setting(&data, "capture_scheduler.auto_split", "false");
    install_in_process_capture_scene(&scratch.0, &data);

    let server = server_headless(&data);
    let added = server.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "One Minute Expiry Capture",
            "trigger": {"kind": "at", "minute": 950},
            "duration_minutes": 1,
            "folder": recordings.to_string_lossy(),
            "mode": "studio",
            "split": false
        }),
    );
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();

    let armed = server.call("capture_scheduler", json!({"action": "arm"}));
    assert_eq!(armed["armed"], json!(true));

    server.call("capture_scheduler", json!({"action": "start", "id": id}));

    // Confirm recording starts cleanly.
    let start_deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        let state = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .map(|r| r["state"].clone())
            .unwrap_or(Value::Null);
        if state == json!("recording") {
            break;
        }
        if state.is_object() {
            panic!("live capture failed during startup: {st}");
        }
        assert!(
            std::time::Instant::now() < start_deadline,
            "live capture did not reach recording state in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Wait for the armed scheduler clock to expire the 1-minute recording and
    // join its worker atomically.
    let expiry_deadline = std::time::Instant::now() + Duration::from_secs(95);
    let expired_status = loop {
        let st = server.call("capture_scheduler", json!({"action": "status"}));
        if st["running"].as_array().is_some_and(|arr| arr.is_empty()) {
            break st;
        }
        assert!(
            std::time::Instant::now() < expiry_deadline,
            "1-minute scheduled capture did not expire and finalize in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(250));
    };

    // On the very first status poll after running becomes empty, last_parts
    // must already be populated and last_error must be null.
    assert_eq!(expired_status["armed"], json!(true));
    assert_eq!(expired_status["last_error"], Value::Null);
    let parts = expired_status["last_parts"]
        .as_array()
        .expect("status reports last_parts array after duration expiry");
    assert!(
        !parts.is_empty(),
        "duration expiry must preserve finalized output parts in status: {expired_status}"
    );
    for part_val in parts {
        let part_path = PathBuf::from(part_val.as_str().expect("part path string"));
        assert!(
            part_path.is_file(),
            "duration-expiry part must exist on disk: {}",
            part_path.display()
        );
        let probe = command(&data)
            .args(["--probe", part_path.to_str().unwrap()])
            .output()
            .expect("probe runs");
        assert!(
            probe.status.success(),
            "disc-library --probe failed on duration-expiry output {}: {}",
            part_path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&part_path)
            .expect("duration-expiry output is valid MP4");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert!(
            !video.sizes.is_empty(),
            "duration-expiry output has real video frames"
        );
    }

    // Disarming cleanly afterward preserves the finalized parts.
    let disarmed = server.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], json!(false));
    assert_eq!(disarmed["stopped"], json!(0));
    assert_eq!(disarmed["last_parts"], expired_status["last_parts"]);
}

// ---------------------------------------------------------------------------
// The operations widget
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_declares_the_scheduler() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let declaration: Value =
        serde_json::from_slice(&fs::read(&path).expect("the operations widget is shipped"))
            .expect("the declaration is JSON");
    let control = &declaration["controls"]["capture_scheduler"];
    assert!(
        !control.is_null(),
        "the operations widget declares the scheduler"
    );
    let actions = control["actions"].as_array().expect("the actions are listed");
    for action in [
        "list",
        "add",
        "update",
        "remove",
        "enable",
        "disable",
        "arm",
        "disarm",
        "status",
        "start",
        "stop",
        "rules",
        "due",
    ] {
        assert!(
            actions.iter().any(|value| value == action),
            "the widget offers {action}"
        );
    }
    let fields = control["fields"].as_array().expect("the fields are listed");
    for field in [
        "name:text",
        "trigger_kind:choice:at|every|on_start",
        "minute:uint",
        "every_minutes:uint",
        "signal:choice:content|window_title|process",
        "contains:text",
        "duration_minutes:uint",
        "folder:path",
        "mode:choice:automatic|studio",
        "split:bool",
        "episode_title:text",
        "split_metrics_queue_capacity:uint",
        "tick_interval_ms:uint",
        "yolo:bool",
    ] {
        assert!(
            fields.iter().any(|value| value == field),
            "the widget offers {field}"
        );
    }
}

#[test]
fn malformed_schedule_store_is_refused_without_overwriting_and_stays_scoped() {
    let scratch = Scratch::new("malformed-store");
    let data = scratch.data();
    let corrupt = "{ malformed schedule store json";
    fs::write(schedule_file(&data), corrupt).expect("corrupt store written");

    // CLI list, add, and due must fail loudly rather than returning count: 0.
    let list_err = refused(&data, &json!({"action": "list"}));
    assert!(
        list_err.contains("Could not parse schedule store"),
        "list must report malformed store: {list_err}"
    );
    let add_err = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Must Not Overwrite",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30
        }),
    );
    assert!(
        add_err.contains("Could not parse schedule store"),
        "add must report malformed store: {add_err}"
    );
    let due_err = refused(&data, &json!({"action": "due", "minute": 600}));
    assert!(
        due_err.contains("Could not parse schedule store"),
        "due must report malformed store: {due_err}"
    );

    // The corrupted file must remain untouched on disk.
    assert_eq!(
        fs::read_to_string(schedule_file(&data)).unwrap(),
        corrupt,
        "malformed schedule store must not be overwritten"
    );

    // Scoped failure isolation: unrelated operations (`rules`, `disarm`) still succeed.
    let rules = run(&data, &json!({"action": "rules"})).expect("rules succeeds");
    assert_eq!(rules["action"], "rules");
    let disarmed = run(&data, &json!({"action": "disarm"})).expect("disarm succeeds");
    assert_eq!(disarmed["armed"], false);
}

#[test]
fn scheduler_timing_and_lease_settings_are_runtime_configurable_without_caps() {
    let scratch = Scratch::new("r16-timing");
    let data = scratch.data();

    set_setting(&data, "capture_scheduler.tick_interval_ms", "1500");
    set_setting(&data, "capture_scheduler.split_poll_interval_ms", "45");
    set_setting(&data, "capture_scheduler.settings_refresh_polls", "20");
    set_setting(&data, "capture_scheduler.signal_cooldown_seconds", "180");
    set_setting(&data, "capture_scheduler.lease_ttl_ms", "30000");
    set_setting(&data, "capture_scheduler.scene_confirm_frames", "4");
    set_setting(&data, "capture_scheduler.motion_average_weight", "0.25");

    let rules = run(&data, &json!({"action": "rules"})).expect("rules read");
    assert_eq!(rules["rules"]["tick_interval_ms"], 1500);
    assert_eq!(rules["rules"]["split_poll_interval_ms"], 45);
    assert_eq!(rules["rules"]["settings_refresh_polls"], 20);
    assert_eq!(rules["rules"]["signal_cooldown_seconds"], 180);
    assert_eq!(rules["rules"]["lease_ttl_ms"], 30000);
    assert_eq!(rules["rules"]["scene_confirm_frames"], 4);
    assert_eq!(rules["rules"]["motion_average_weight"], 0.25);

    let st = run(&data, &json!({"action": "status"})).expect("status reads");
    assert_eq!(st["cadence_ms"], 1500);
    assert_eq!(st["lease_ttl_ms"], 30000);
    assert_eq!(st["timing"]["split_poll_interval_ms"], 45);
    assert_eq!(st["timing"]["settings_refresh_polls"], 20);
    assert_eq!(st["timing"]["signal_cooldown_seconds"], 180);
}

#[test]
fn durable_armed_state_resumes_across_served_restarts_with_writer_lease() {
    let scratch = Scratch::new("durable-resume-rpc");
    let data = scratch.data();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");
    set_setting(&data, "capture_scheduler.lease_ttl_ms", "150");

    // 1. Arm on first server instance with custom cadence.
    {
        let srv1 = server(&data);
        let armed = srv1.call(
            "capture_scheduler",
            json!({"action": "arm", "tick_interval_ms": 120}),
        );
        assert_eq!(armed["armed"], true);
        assert_eq!(armed["persisted_armed"], true);
        assert_eq!(armed["cadence_ms"], 120);
        let state_file = data.join("capture-scheduler-state.json");
        assert!(
            state_file.is_file(),
            "durable scheduler state must be written on arm"
        );
    }

    // 2. Wait for the old process's bounded lease TTL to expire, then start a
    //    second server against the same data directory and confirm auto-resume.
    std::thread::sleep(Duration::from_millis(350));
    let srv2 = server(&data);
    let st = srv2.call("capture_scheduler", json!({"action": "status"}));
    assert_eq!(st["armed"], true, "second server must resume durable armed state: {st}");
    assert_eq!(st["persisted_armed"], true);
    assert_eq!(st["continuation_active"], true);
    assert_eq!(st["cadence_ms"], 120);

    // 3. Stale expired writer lease file is reclaimed automatically by `add`.
    let lease_file = data.join("capture-schedules.lease.json");
    fs::write(
        &lease_file,
        json!({
            "pid": 888888,
            "token": 7,
            "acquired_epoch_ms": 1,
            "expires_epoch_ms": 2
        })
        .to_string(),
    )
    .expect("stale lease written");
    let added = srv2.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "After Stale Lease",
            "trigger": {"kind": "at", "minute": 720},
            "duration_minutes": 15
        }),
    );
    assert_eq!(added["schedule"]["name"], "After Stale Lease");
    assert!(!lease_file.exists(), "writer lease must be released after add");

    let disarmed = srv2.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], false);
    assert_eq!(disarmed["persisted_armed"], false);
}

#[test]
fn consecutive_due_scheduled_start_preserves_previous_results_over_served_rpc() {
    let scratch = Scratch::new("consecutive-preserve-rpc");
    let data = scratch.data();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");

    // Pre-seed durable state with finalized results from a prior finished capture.
    let prior_part = scratch.0.join("Prior-Capture-1.mp4");
    fs::write(
        data.join("capture-scheduler-state.json"),
        json!({
            "armed": false,
            "tick_interval_ms": 50,
            "owner_pid": null,
            "lease_expires_epoch_ms": null,
            "fired": {},
            "last_parts": [prior_part.to_string_lossy()],
            "last_boundaries": [{
                "at_ms": 12000,
                "kind": "episode",
                "title": "Prior Ep 2",
                "pre_roll_ms": 200,
                "post_roll_ms": 200
            }],
            "last_error": null
        })
        .to_string(),
    )
    .expect("prior durable state written");

    // Add a due every-1-minute schedule whose output folder is blocked so the
    // scheduled start attempt executes deterministically even without a display.
    let blocked_folder = scratch.0.join("blocked-consecutive-folder");
    fs::write(&blocked_folder, b"blocking-file").expect("blocking file written");

    let srv = server(&data);
    srv.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Consecutive Due Show",
            "trigger": {"kind": "every", "every_minutes": 1, "from_minute": 0},
            "duration_minutes": 1,
            "folder": blocked_folder.to_string_lossy(),
            "mode": "studio",
            "split": false
        }),
    );
    srv.call(
        "capture_scheduler",
        json!({"action": "arm", "tick_interval_ms": 50}),
    );

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let observed = loop {
        let st = srv.call("capture_scheduler", json!({"action": "status"}));
        if st["last_error"]
            .as_str()
            .is_some_and(|e| e.contains("Consecutive Due Show"))
        {
            break st;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "scheduled due start did not fire in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };

    assert_eq!(
        observed["last_parts"],
        json!([prior_part.to_string_lossy()]),
        "scheduled start attempt must preserve prior capture's last_parts: {observed}"
    );
    assert_eq!(
        observed["last_boundaries"].as_array().unwrap().len(),
        1,
        "scheduled start attempt must preserve prior capture's last_boundaries: {observed}"
    );

    let disarmed = srv.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], false);
    assert_eq!(disarmed["last_parts"], json!([prior_part.to_string_lossy()]));
}

#[test]
fn duration_minutes_schema_core_minimum_and_runtime_bound_e2e() {
    let scratch = Scratch::new("duration-schema-bound");
    let data = scratch.data();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the settings are written");
    let srv = server(&data);

    // 1. Inspect tools/list schema for capture_scheduler: minimum == 1, no hardcoded 1440 cap.
    let tools = srv.rpc("tools/list", json!({}));
    let sched_tool = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "capture_scheduler")
        .expect("capture_scheduler tool listed");
    let dur_schema = &sched_tool["inputSchema"]["properties"]["duration_minutes"];
    assert_eq!(
        dur_schema["minimum"],
        json!(1),
        "schema minimum must match core minimum of 1: {dur_schema}"
    );
    assert!(
        dur_schema.get("maximum").is_none(),
        "schema must not hardcode a 1440 maximum: {dur_schema}"
    );

    // 2. duration_minutes: 0 is rejected consistently via CLI and served RPC.
    let cli_zero = refused(
        &data,
        &json!({
            "action": "add",
            "name": "Zero",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 0
        }),
    );
    assert!(
        cli_zero.contains("at least 1") || cli_zero.contains("out of range") || cli_zero.contains("minimum"),
        "CLI zero refusal: {cli_zero}"
    );
    let rpc_zero = srv.fails(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Zero",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 0
        }),
    );
    assert!(
        rpc_zero.contains("at least 1") || rpc_zero.contains("out of range") || rpc_zero.contains("minimum"),
        "RPC zero refusal: {rpc_zero}"
    );

    // 3. Explicit duration > 1440 succeeds by default (capture_scheduler.max_duration_minutes = 0).
    let long = srv.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Two Day Marathon",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 2880
        }),
    );
    assert_eq!(long["schedule"]["duration_minutes"], 2880);
    let id = long["schedule"]["id"].as_str().unwrap().to_owned();

    // 4. Runtime max_duration_minutes cap is enforced for non-YOLO and lifted for YOLO.
    set_setting(&data, "capture_scheduler.max_duration_minutes", "120");
    let capped = srv.fails(
        "capture_scheduler",
        json!({
            "action": "update",
            "id": id,
            "duration_minutes": 180
        }),
    );
    assert!(
        capped.contains("max_duration_minutes") && capped.contains("120"),
        "configured cap refusal: {capped}"
    );

    let yolo_lifted = srv.call(
        "capture_scheduler",
        json!({
            "action": "update",
            "id": id,
            "duration_minutes": 4320,
            "yolo": true
        }),
    );
    assert_eq!(yolo_lifted["schedule"]["duration_minutes"], 4320);
    assert_eq!(yolo_lifted["schedule"]["yolo"], true);
}

#[test]
fn scheduler_launched_capture_honors_env_and_cli_container_overrides_with_split_roll() {
    let _live_guard = live_capture_guard();
    let scratch = Scratch::new("sched-container-e2e");
    let data = scratch.data();
    let rec_mkv = scratch.0.join("rec-mkv");
    let rec_mov = scratch.0.join("rec-mov");
    fs::create_dir_all(&rec_mkv).unwrap();
    fs::create_dir_all(&rec_mov).unwrap();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
    set_setting(&data, "capture_scheduler.auto_split", "true");
    set_setting(&data, "capture_scheduler.split_unit", "episode");
    set_setting(&data, "capture_scheduler.min_segment_ms", "800");
    set_setting(&data, "capture_scheduler.pre_roll_ms", "200");
    set_setting(&data, "capture_scheduler.post_roll_ms", "200");
    set_setting(&data, "capture_scheduler.naming_template", "{title}-{index}");
    install_in_process_capture_scene(&scratch.0, &data);

    // 1. DISC_CAPTURE_CONTAINER=mkv produces real MKV parts with pre/post-roll
    //    overlap AND preserves the raw recorded MKV files on disk.
    {
        let srv = server_headless_with_env_and_args(&data, &[("DISC_CAPTURE_CONTAINER", "mkv")], &[]);
        let added = srv.call(
            "capture_scheduler",
            json!({
                "action": "add",
                "name": "Mkv Override E2E",
                "trigger": {"kind": "at", "minute": 900},
                "duration_minutes": 5,
                "folder": rec_mkv.to_string_lossy(),
                "mode": "studio",
                "split": true,
                "episode_title": "Mkv Ep 1"
            }),
        );
        let id = added["schedule"]["id"].as_str().unwrap().to_owned();
        srv.call("capture_scheduler", json!({"action": "start", "id": id}));

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let st = srv.call("capture_scheduler", json!({"action": "status"}));
            let pts = st["running"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|r| r["latest_metrics_pts_ms"].as_u64());
            if pts.is_some_and(|p| p >= 1_200) {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "MKV capture did not advance: {st}");
            std::thread::sleep(Duration::from_millis(50));
        }

        srv.call(
            "capture_scheduler",
            json!({"action": "update", "id": id, "episode_title": "Mkv Ep 2"}),
        );
        let split_deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let st = srv.call("capture_scheduler", json!({"action": "status"}));
            let has_ep2 = st["running"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|r| r["boundaries"].as_array())
                .is_some_and(|bs| bs.iter().any(|b| b["title"] == json!("Mkv Ep 2")));
            if has_ep2 {
                break;
            }
            assert!(std::time::Instant::now() < split_deadline, "MKV live split did not fire: {st}");
            std::thread::sleep(Duration::from_millis(50));
        }
        std::thread::sleep(Duration::from_millis(1_500));

        let stopped = srv.call("capture_scheduler", json!({"action": "stop"}));
        let parts = stopped["parts"].as_array().expect("parts returned");
        assert!(parts.len() >= 2, "MKV live split produced parts: {stopped}");
        for p in parts {
            let path = PathBuf::from(p.as_str().unwrap());
            assert_eq!(
                path.extension().and_then(|e| e.to_str()),
                Some("mkv"),
                "DISC_CAPTURE_CONTAINER=mkv must produce .mkv split parts: {}",
                path.display()
            );
            let probe = command(&data).args(["--probe", path.to_str().unwrap()]).output().unwrap();
            assert!(probe.status.success(), "--probe failed for MKV part {}: {}", path.display(), String::from_utf8_lossy(&probe.stderr));
            let media = disc_library::media_pipeline::mkv::read_mkv_media(&path).expect("MKV part readable");
            assert!(media.duration_ms > 0, "MKV part carries real duration");
        }
        // Raw recorded MKV files must still exist beside the named parts.
        let mkv_files: Vec<PathBuf> = fs::read_dir(&rec_mkv)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("mkv"))
            .collect();
        assert!(
            mkv_files.len() >= parts.len() + 2,
            "raw MKV recordings must be preserved alongside named split parts: {mkv_files:?}"
        );
    }

    // 2. CLI --capture-container mov outranks DISC_CAPTURE_CONTAINER=mkv on the scheduler path.
    {
        let srv = server_headless_with_env_and_args(
            &data,
            &[("DISC_CAPTURE_CONTAINER", "mkv")],
            &["--capture-container", "mov"],
        );
        let added = srv.call(
            "capture_scheduler",
            json!({
                "action": "add",
                "name": "Mov Override E2E",
                "trigger": {"kind": "at", "minute": 1000},
                "duration_minutes": 5,
                "folder": rec_mov.to_string_lossy(),
                "mode": "studio",
                "split": false
            }),
        );
        let id = added["schedule"]["id"].as_str().unwrap().to_owned();
        srv.call("capture_scheduler", json!({"action": "start", "id": id}));
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let st = srv.call("capture_scheduler", json!({"action": "status"}));
            let state = st["running"]
                .as_array()
                .and_then(|arr| arr.first())
                .map(|r| r["state"].clone())
                .unwrap_or(Value::Null);
            if state == json!("recording") {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "MOV capture did not start: {st}");
            std::thread::sleep(Duration::from_millis(50));
        }
        std::thread::sleep(Duration::from_millis(1_000));
        let stopped = srv.call("capture_scheduler", json!({"action": "stop"}));
        let parts = stopped["parts"].as_array().expect("parts returned");
        assert_eq!(parts.len(), 1, "MOV capture returned output: {stopped}");
        let mov_path = PathBuf::from(parts[0].as_str().unwrap());
        assert_eq!(
            mov_path.extension().and_then(|e| e.to_str()),
            Some("mov"),
            "--capture-container mov must outrank DISC_CAPTURE_CONTAINER=mkv: {}",
            mov_path.display()
        );
        let probe = command(&data).args(["--probe", mov_path.to_str().unwrap()]).output().unwrap();
        assert!(probe.status.success(), "--probe failed for MOV output: {}", String::from_utf8_lossy(&probe.stderr));
    }
}

#[cfg(unix)]
#[test]
fn gui_host_resumes_armed_scheduler_across_restart() {
    struct ChildGuard(Option<Child>);
    impl ChildGuard {
        fn id(&self) -> u32 {
            self.0.as_ref().unwrap().id()
        }
        fn terminate_cleanly(&mut self) -> std::process::ExitStatus {
            let mut child = self.0.take().expect("child still running");
            disc_os_ffi::fs::send_sigterm(child.id())
                .expect("OS API SIGTERM delivered to GUI host");
            let deadline = std::time::Instant::now() + Duration::from_secs(15);
            loop {
                if let Some(status) = child.try_wait().expect("try_wait") {
                    return status;
                }
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    return child.wait().expect("wait after kill");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let scratch = Scratch::new("gui-resume-restart");
    let data = scratch.data();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
    set_setting(&data, "capture_scheduler.lease_ttl_ms", "5000");

    // Pre-seed durable armed state (as produced by arming and cleanly exiting).
    fs::write(
        data.join("capture-scheduler-state.json"),
        json!({
            "armed": true,
            "tick_interval_ms": 120,
            "owner_pid": null,
            "lease_expires_epoch_ms": null,
            "fired": {},
            "last_parts": [],
            "last_boundaries": [],
            "last_error": null
        })
        .to_string(),
    )
    .unwrap();

    // Launch the product's own hidden GUI host with no display server attached,
    // exercising the full GUI startup/resume/SIGTERM-shutdown loop in pure Rust.
    let spawn_gui = |data: &Path| -> ChildGuard {
        let child = command(data)
            .arg("--hidden")
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("hidden GUI host launches");
        ChildGuard(Some(child))
    };

    // 1. Launch GUI host #1 and confirm capture_scheduler::resume_if_armed()
    //    claims the active runner lease with GUI host #1's PID.
    let mut gui1 = spawn_gui(&data);
    let pid1 = gui1.id();
    let deadline1 = std::time::Instant::now() + Duration::from_secs(20);
    let st1 = loop {
        let st = run(&data, &json!({"action": "status"})).expect("CLI status reads");
        if st["continuation_active"] == json!(true)
            && st["active_runner_pid"] == json!(pid1)
        {
            break st;
        }
        assert!(
            std::time::Instant::now() < deadline1,
            "GUI host #1 (pid {pid1}) did not resume armed scheduler in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(st1["persisted_armed"], json!(true));
    assert_eq!(st1["cadence_ms"], json!(120));

    // 2. Cleanly terminate GUI host #1 via OS API SIGTERM and verify shutdown()
    //    releases the runner lease while preserving durable armed intent.
    let exit1 = gui1.terminate_cleanly();
    assert!(exit1.success(), "GUI host #1 did not exit cleanly: {exit1}");
    let st_between = run(&data, &json!({"action": "status"})).expect("CLI status between restarts");
    assert_eq!(st_between["persisted_armed"], json!(true));
    assert_eq!(st_between["continuation_active"], json!(false));
    assert_eq!(st_between["active_runner_pid"], Value::Null);

    // 3. Restart GUI host #2 and verify it resumes automatically with its own PID.
    let mut gui2 = spawn_gui(&data);
    let pid2 = gui2.id();
    assert_ne!(pid1, pid2);
    let deadline2 = std::time::Instant::now() + Duration::from_secs(20);
    let st2 = loop {
        let st = run(&data, &json!({"action": "status"})).expect("CLI status reads");
        if st["continuation_active"] == json!(true)
            && st["active_runner_pid"] == json!(pid2)
        {
            break st;
        }
        assert!(
            std::time::Instant::now() < deadline2,
            "GUI host #2 (pid {pid2}) did not resume armed scheduler across restart: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(st2["persisted_armed"], json!(true));
    assert_eq!(st2["cadence_ms"], json!(120));

    let exit2 = gui2.terminate_cleanly();
    assert!(exit2.success(), "GUI host #2 did not exit cleanly: {exit2}");
}

#[test]
fn live_scheduled_capture_does_not_overflow_desktop_audio_queue_under_cpu_load() {
    let _live_guard = live_capture_guard();

    struct CpuLoadGuard {
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        workers: Vec<std::thread::JoinHandle<()>>,
    }
    impl Drop for CpuLoadGuard {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Release);
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }

    // Drive sustained pure-Rust CPU load across available cores so the Studio
    // video compositor and software encoder face real scheduling contention.
    let load_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let load_threads = std::thread::available_parallelism()
        .map(|n| n.get().max(2))
        .unwrap_or(2);
    let workers = (0..load_threads)
        .map(|seed| {
            let stop = std::sync::Arc::clone(&load_stop);
            std::thread::spawn(move || {
                let mut x: u64 = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for _ in 0..16_384 {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    }
                    std::hint::black_box(x);
                    std::thread::yield_now();
                }
            })
        })
        .collect();
    let _cpu_load = CpuLoadGuard {
        stop: load_stop,
        workers,
    };

    let scratch = Scratch::new("live-load-no-overflow");
    let data = scratch.data();
    let recordings = scratch.0.join("recordings");
    fs::create_dir_all(&recordings).expect("recordings dir");
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("settings written");
    set_setting(&data, "capture_scheduler.auto_split", "false");
    install_in_process_capture_scene(&scratch.0, &data);

    let srv = server_headless(&data);
    let added = srv.call(
        "capture_scheduler",
        json!({
            "action": "add",
            "name": "Loaded Studio Capture",
            "trigger": {"kind": "at", "minute": 960},
            "duration_minutes": 5,
            "folder": recordings.to_string_lossy(),
            "mode": "studio",
            "split": false
        }),
    );
    let id = added["schedule"]["id"].as_str().unwrap().to_owned();
    let armed = srv.call("capture_scheduler", json!({"action": "arm"}));
    assert_eq!(armed["armed"], json!(true));
    srv.call("capture_scheduler", json!({"action": "start", "id": id}));

    let wait_start = std::time::Instant::now();
    loop {
        let st = srv.call("capture_scheduler", json!({"action": "status"}));
        let state = st["running"]
            .as_array()
            .and_then(|arr| arr.first())
            .map(|r| r["state"].clone())
            .unwrap_or(Value::Null);
        if state == json!("recording") {
            break;
        }
        if state.is_object() {
            panic!("loaded live capture failed during startup: {st}");
        }
        assert!(
            wait_start.elapsed() < Duration::from_secs(30),
            "loaded live capture did not reach recording state in time: {st}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Sustain live recording under CPU contention for 3 seconds.
    std::thread::sleep(Duration::from_secs(3));
    let mid = srv.call("capture_scheduler", json!({"action": "status"}));
    assert_eq!(
        mid["last_error"],
        Value::Null,
        "desktop audio queue must not overflow under CPU load: {mid}"
    );
    let mid_state = mid["running"]
        .as_array()
        .and_then(|arr| arr.first())
        .map(|r| r["state"].clone())
        .unwrap_or(Value::Null);
    assert_eq!(
        mid_state,
        json!("recording"),
        "loaded capture must remain actively recording: {mid}"
    );

    let disarmed = srv.call("capture_scheduler", json!({"action": "disarm"}));
    assert_eq!(disarmed["armed"], json!(false));
    assert_eq!(disarmed["stopped"], json!(1));
    assert_eq!(disarmed["last_error"], Value::Null);
    let parts = disarmed["parts"]
        .as_array()
        .expect("disarm returns finalized parts");
    assert!(!parts.is_empty(), "loaded capture produced output: {disarmed}");
    for part_val in parts {
        let part_path = PathBuf::from(part_val.as_str().expect("part path"));
        assert!(part_path.is_file(), "output exists: {}", part_path.display());
        let probe = command(&data)
            .args(["--probe", part_path.to_str().unwrap()])
            .output()
            .expect("probe runs");
        assert!(
            probe.status.success(),
            "disc-library --probe failed on {}: {}",
            part_path.display(),
            String::from_utf8_lossy(&probe.stderr)
        );
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&part_path)
            .expect("valid MP4 output");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert!(!video.sizes.is_empty(), "real video frames recorded under load");
    }
}

#[test]
fn scheduler_e2e_spawns_only_product_binary_and_uses_os_api_termination() {
    let source = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/capture_scheduler_e2e.rs"),
    )
    .expect("read capture_scheduler_e2e.rs");
    let spawn_prefix = concat!("Command::", "new(");
    let forbidden_display_server = concat!("Xv", "fb");
    assert!(
        !source.contains(forbidden_display_server),
        "capture_scheduler_e2e.rs must not depend on an external virtual display server"
    );
    for line in source.lines() {
        if let Some(after) = line.split(spawn_prefix).nth(1) {
            assert!(
                after.starts_with("env!(\"CARGO_BIN_EXE_disc-library\")"),
                "capture_scheduler_e2e.rs must spawn only the product binary, found: {line}"
            );
        }
    }
    #[cfg(unix)]
    {
        let err = disc_os_ffi::fs::send_sigterm(0).expect_err("OS API send_sigterm rejects pid 0");
        assert!(err.contains("0"), "unexpected error: {err}");
    }
}
