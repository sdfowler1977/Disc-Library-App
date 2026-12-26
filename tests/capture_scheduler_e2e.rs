//! End-to-end proof of the stream capture scheduler and the automatic split.
//!
//! Everything here drives the real product: the `--capture-scheduler`
//! operation on the command line, the same operation over the `--serve` MCP
//! and JSON-RPC surfaces, the saved settings that drive the split rules, and
//! the shipped automatic-split engine that cuts a recording into its tracks,
//! episodes or chapters. There are no mocks and no stubs.
//!
//! The recording itself needs a display, so the parts that need one are
//! proved through the engine's own measurements: the boundary detector, the
//! fade-safe cut points and the names the parts are given.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::auto_split::{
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
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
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
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let mut child = command(data)
        .args(["--serve", &port.to_string()])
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
// The split engine
// ---------------------------------------------------------------------------

#[test]
fn the_split_engine_cuts_a_recording_into_its_parts() {
    let rules = SplitRules::default();

    // A quiet stretch of four seconds is a cut.
    let mut detector = BoundaryDetector::new(rules.clone());
    detector.feed(&SplitTick {
        at_ms: 0,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 500,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 31_000,
        audio_dbfs_tenths: Some(-700),
        motion_energy: 100,
        episode_title: None,
    });
    detector.feed(&SplitTick {
        at_ms: 33_000,
        audio_dbfs_tenths: Some(-700),
        motion_energy: 100,
        episode_title: None,
    });
    let silence = detector
        .feed(&SplitTick {
            at_ms: 35_000,
            audio_dbfs_tenths: Some(-200),
            motion_energy: 500,
            episode_title: None,
        })
        .expect("the quiet stretch is a boundary");
    assert_eq!(silence.kind, BoundaryKind::Silence);
    assert!(
        (31_000..=35_000).contains(&silence.at_ms),
        "the cut sits in the quiet stretch: {}",
        silence.at_ms
    );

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
        at_ms: 31_000,
        audio_dbfs_tenths: Some(-200),
        motion_energy: 280,
        episode_title: None,
    });
    let scene = detector
        .feed(&SplitTick {
            at_ms: 32_000,
            audio_dbfs_tenths: Some(-200),
            motion_energy: 310,
            episode_title: None,
        })
        .expect("the change in the picture within 0..=765 is a boundary");
    assert_eq!(scene.kind, BoundaryKind::SceneChange);

    // The parts are planned with the fade-safe overlap around each cut.
    let segments = plan(&[silence], 60_000, &rules);
    assert_eq!(segments.len(), 2, "the recording is cut in two");
    assert_eq!(segments[0].index, 1);
    assert_eq!(segments[0].start_ms, 0);
    assert_eq!(segments[1].index, 2);
    assert_eq!(segments[1].end_ms, 60_000);
    // The first part ends where the second begins, less the keep-after.
    assert_eq!(segments[0].end_ms, 33_250);
    assert_eq!(segments[1].start_ms, 32_750);
    // The two parts overlap by the keep-before and the keep-after, so the
    // cut fades instead of jumping.
    assert_eq!(segments[0].end_ms - segments[1].start_ms, 500);

    // The parts are named with the template the operator chose, and the
    // files on disk (segment 1 at base, rotated segments at _part2, _part3, ...)
    // are renamed to those names.
    let scratch = Scratch::new("names");
    let folder = scratch.0.join("recordings");
    fs::create_dir_all(&folder).expect("the folder is made");
    let base = folder.join("capture.mp4");
    let second = folder.join("capture_part2.mp4");
    fs::write(&base, b"first").expect("the first file is written");
    fs::write(&second, b"second").expect("the second file is written");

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
    .expect("the parts are named");
    assert_eq!(names.len(), 2);
    assert_eq!(
        names[0].file_name().expect("the name reads").to_string_lossy(),
        "Evening-news-1.mp4"
    );
    assert_eq!(
        names[1].file_name().expect("the name reads").to_string_lossy(),
        "Evening-news-2.mp4"
    );
    assert_eq!(fs::read(&names[0]).unwrap(), b"first");
    assert_eq!(fs::read(&names[1]).unwrap(), b"second");
    for name in &names {
        assert!(
            name.exists(),
            "the file {} is on disk with that name",
            name.display()
        );
    }
    assert!(
        !base.exists(),
        "the recording keeps its own name under the parts"
    );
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
    ] {
        assert!(
            fields.iter().any(|value| value == field),
            "the widget offers {field}"
        );
    }
}
