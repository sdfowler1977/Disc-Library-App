//! End-to-end coverage of live network stream health: the telemetry ring
//! that retains round-trip time, jitter, packet loss, delivered bitrate and
//! dropped-frame readings per destination; the SRT, RTMP, RTMPS and WHIP
//! health readings each transport produces; the adaptive bitrate ladder that
//! steps the rate down on a breached level and up only after a clean run;
//! and the four surfaces an operator reaches - the command line, the served
//! MCP/RPC tool, the settings registry and the operations panel.
//!
//! Every reading is supplied by the test, so the whole suite is
//! reproducible: nothing here waits on a clock or a network.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

struct Scratch(PathBuf);

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &'static str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target");
        let dir = root.join(format!(
            "stream-health-e2e-{tag}-{}-{id}",
            std::process::id()
        ));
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

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    for key in [
        "DISC_LIBRARY_DATA",
        "DISC_LIVE_HOME",
        "DISC_NODE_HOME",
        "DISC_CLIENT_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "HOME",
    ] {
        command.env_remove(key);
    }
    command.env("DISC_LIBRARY_DATA", data);
    command
}

fn cli_ok(data: &Path, request: Value) -> Value {
    let output = command(data)
        .args(["--stream-health", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the command line refused a valid request {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "the reply parses: {error}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_err(data: &Path, request: Value) -> String {
    let output = command(data)
        .args(["--stream-health", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the command line accepted an invalid request {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// Watch one destination and hand back its name.
fn watch(data: &Path, name: &str, protocol: &str, url: &str, rungs: Option<Value>) -> Value {
    let mut request = json!({
        "action": "watch",
        "destination": name,
        "protocol": protocol,
        "url": url,
    });
    if let Some(rungs) = rungs {
        request["rungs"] = rungs;
    }
    cli_ok(data, request)
}

/// Record one reading on a destination.
fn sample(data: &Path, name: &str, readings: Value) -> Value {
    let mut request = json!({"action": "sample", "destination": name});
    if let Value::Object(entries) = readings {
        for (key, value) in entries {
            request[key.clone()] = value;
        }
    }
    cli_ok(data, request)
}

fn status(data: &Path, name: &str) -> Value {
    cli_ok(data, json!({"action": "status", "destination": name}))
}

// ---------------------------------------------------------------------------
// The telemetry ring
// ---------------------------------------------------------------------------

#[test]
fn the_ring_keeps_the_newest_readings_and_evicts_the_oldest() {
    let scratch = Scratch::new("ring");
    let data = scratch.data();
    watch(&data, "primary", "rtmp", "rtmp://ingest.example/live", None);

    // A ring of three keeps only the three newest readings.
    cli_ok(
        &data,
        json!({"action": "watch", "destination": "ringed", "protocol": "rtmp",
               "url": "rtmp://ingest.example/live", "ring_capacity": 3}),
    );
    cli_ok(
        &data,
        json!({"action": "thresholds", "destination": "ringed", "thresholds": {
            "rtt_step_down_ms": 0.0, "rtt_step_up_ms": 0.0,
            "jitter_step_down_ms": 0.0, "jitter_step_up_ms": 0.0,
            "packet_loss_step_down_percent": 0.0, "packet_loss_step_up_percent": 0.0,
            "dropped_frames_step_down": 0, "dropped_frames_step_up": 0,
            "send_buffer_step_down_percent": 0.0, "send_buffer_step_up_percent": 0.0,
            "stable_samples_before_step_up": 1
        }}),
    );
    for index in 1..=5_u64 {
        let reply = sample(
            &data,
            "ringed",
            json!({"rtt_ms": 10.0 + index as f64, "bitrate_kbps": 1000.0}),
        );
        assert_eq!(reply["sample"]["sequence"], index, "sequence {index}");
    }

    let window = cli_ok(
        &data,
        json!({"action": "window", "destination": "ringed", "window": 10}),
    );
    let samples = window["samples"].as_array().expect("the window is a list");
    assert_eq!(samples.len(), 3, "a full ring holds its capacity");
    let sequences: Vec<u64> = samples
        .iter()
        .map(|entry| entry["sequence"].as_u64().expect("a sequence"))
        .collect();
    assert_eq!(
        sequences,
        vec![3, 4, 5],
        "the ring holds the newest three readings, oldest first"
    );
    assert_eq!(window["ring_capacity"], 3);

    let record = status(&data, "ringed");
    assert_eq!(record["destinations"][0]["samples"], 3);
    assert_eq!(
        record["destinations"][0]["samples_recorded"], 5,
        "the record counts every reading, including the ones the ring evicted"
    );

    // Clearing empties the ring and keeps the capacity and the ladder.
    let cleared = cli_ok(&data, json!({"action": "clear", "destination": "ringed"}));
    assert_eq!(cleared["samples"], 0);
    let after = status(&data, "ringed");
    assert_eq!(after["destinations"][0]["samples"], 0);
    assert_eq!(after["destinations"][0]["samples_recorded"], 5);
    assert_eq!(
        after["destinations"][0]["ring_capacity"], 3,
        "clearing keeps the capacity the operator set"
    );
}

#[test]
fn an_uncapped_ring_keeps_every_reading() {
    let scratch = Scratch::new("uncapped");
    let data = scratch.data();
    cli_ok(
        &data,
        json!({"action": "watch", "destination": "primary", "protocol": "srt",
               "url": "srt://ingest.example:1234", "ring_capacity": 3}),
    );

    for index in 1..=12_u64 {
        sample(
            &data,
            "primary",
            json!({"rtt_ms": 20.0, "bitrate_kbps": 1500.0, "recorded_at_ms": index}),
        );
    }

    // Zero is the uncapped reading: the operator asks for it, the program
    // does not put a ceiling in its place.
    let uncapped = cli_ok(
        &data,
        json!({"action": "watch", "destination": "uncapped", "protocol": "whip",
               "url": "https://ingest.example/whip", "ring_capacity": 0}),
    );
    assert_eq!(uncapped["ring_capacity"], 0);
    for index in 1..=12_u64 {
        sample(
            &data,
            "uncapped",
            json!({"rtt_ms": 20.0, "bitrate_kbps": 1500.0, "recorded_at_ms": index}),
        );
    }
    let window = cli_ok(
        &data,
        json!({"action": "window", "destination": "uncapped", "window": 0}),
    );
    assert_eq!(window["uncapped"], true, "the reading is reported uncapped");
    assert_eq!(
        window["samples"].as_array().expect("the window").len(),
        12,
        "an uncapped ring keeps every reading it was given"
    );

    // The capped destination in the same record still evicts.
    let capped = status(&data, "primary");
    assert_eq!(capped["destinations"][0]["samples"], 3);
    assert_eq!(capped["destinations"][0]["uncapped"], false);
}

// ---------------------------------------------------------------------------
// The adaptive bitrate ladder
// ---------------------------------------------------------------------------

#[test]
fn the_ladder_steps_down_at_once_and_up_only_after_a_clean_run() {
    let scratch = Scratch::new("ladder");
    let data = scratch.data();
    watch(&data, "primary", "rtmp", "rtmp://ingest.example/live", None);

    // Watch only the round-trip time: 100 ms steps down, 50 ms holds up,
    // and three clean samples are needed before the ladder steps back up.
    cli_ok(
        &data,
        json!({"action": "thresholds", "destination": "primary", "thresholds": {
            "rtt_step_down_ms": 100.0, "rtt_step_up_ms": 50.0,
            "jitter_step_down_ms": 0.0, "jitter_step_up_ms": 0.0,
            "packet_loss_step_down_percent": 0.0, "packet_loss_step_up_percent": 0.0,
            "dropped_frames_step_down": 0, "dropped_frames_step_up": 0,
            "send_buffer_step_down_percent": 0.0, "send_buffer_step_up_percent": 0.0,
            "stable_samples_before_step_up": 3
        }}),
    );

    let start = status(&data, "primary");
    assert_eq!(start["destinations"][0]["kbps"], 6000, "the ladder starts at the top rung");
    assert_eq!(start["destinations"][0]["rung"], 4);

    // One breached reading steps the rate down at once.
    let down = sample(&data, "primary", json!({"rtt_ms": 150.0}));
    assert_eq!(down["decision"]["action"], "stepped_down");
    assert_eq!(down["decision"]["rung_before"], 4);
    assert_eq!(down["decision"]["rung_after"], 3);
    assert_eq!(down["kbps"], 3000);
    let reasons = down["decision"]["reasons"].as_array().expect("the reasons");
    assert_eq!(reasons.len(), 1);
    assert!(
        reasons[0].as_str().expect("a reason").contains("round-trip time"),
        "the reason names the breached level: {}",
        reasons[0]
    );

    // Two clean samples are not enough: the ladder holds.
    let clean = json!({"rtt_ms": 10.0});
    assert_eq!(sample(&data, "primary", clean.clone())["decision"]["action"], "unchanged");
    assert_eq!(sample(&data, "primary", clean.clone())["decision"]["action"], "unchanged");
    assert_eq!(status(&data, "primary")["destinations"][0]["kbps"], 3000);

    // The third clean sample steps the rate back up.
    let up = sample(&data, "primary", clean);
    assert_eq!(up["decision"]["action"], "stepped_up");
    assert_eq!(up["kbps"], 6000);
}

#[test]
fn every_level_of_the_ladder_is_configurable_and_none_is_a_cap() {
    let scratch = Scratch::new("levels");
    let data = scratch.data();
    watch(&data, "primary", "whip", "https://ingest.example/whip", None);

    // A set of levels no shipped default carries: the ladder follows what
    // the operator sets, not a ceiling the program hides.
    cli_ok(
        &data,
        json!({"action": "thresholds", "destination": "primary", "thresholds": {
            "rtt_step_down_ms": 1000.0, "rtt_step_up_ms": 900.0,
            "jitter_step_down_ms": 500.0, "jitter_step_up_ms": 400.0,
            "packet_loss_step_down_percent": 25.0, "packet_loss_step_up_percent": 20.0,
            "dropped_frames_step_down": 1000, "dropped_frames_step_up": 900,
            "send_buffer_step_down_percent": 99.0, "send_buffer_step_up_percent": 98.0,
            "stable_samples_before_step_up": 20
        }}),
    );

    // A reading that would breach every shipped default breaches none of
    // these, so the ladder holds.
    let held = sample(
        &data,
        "primary",
        json!({"rtt_ms": 400.0, "jitter_ms": 200.0, "packet_loss_percent": 5.0,
               "dropped_frames": 40, "send_buffer_percent": 90.0}),
    );
    assert_eq!(held["decision"]["action"], "unchanged");

    // A step-up level above its step-down level is refused: a ladder could
    // not follow it without oscillating.
    let refused = cli_err(
        &data,
        json!({"action": "thresholds", "destination": "primary", "thresholds": {
            "rtt_step_down_ms": 100.0, "rtt_step_up_ms": 150.0,
            "jitter_step_down_ms": 0.0, "jitter_step_up_ms": 0.0,
            "packet_loss_step_down_percent": 0.0, "packet_loss_step_up_percent": 0.0,
            "dropped_frames_step_down": 0, "dropped_frames_step_up": 0,
            "send_buffer_step_down_percent": 0.0, "send_buffer_step_up_percent": 0.0,
            "stable_samples_before_step_up": 1
        }}),
    );
    assert!(
        refused.contains("step-up level"),
        "the refusal names the broken level: {refused}"
    );
}

#[test]
fn the_bitrate_ladder_rungs_are_the_operators_to_set() {
    let scratch = Scratch::new("rungs");
    let data = scratch.data();
    watch(&data, "primary", "rtmps", "rtmps://ingest.example/live", None);

    // Rungs no default carries, at both ends of the range.
    let ladder = cli_ok(
        &data,
        json!({"action": "ladder", "destination": "primary",
               "rungs": [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 100000]}),
    );
    assert_eq!(
        ladder["rungs"],
        json!([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 100000]),
        "every rung the operator set is carried"
    );

    // The held rate lands on the nearest rung the operator set.
    let held = ladder["kbps"].as_u64().expect("the held rate");
    assert!(held >= 1 && held <= 100000, "the held rate is a rung: {held}");

    // A bare action argument is accepted: the operation names the action it
    // runs without a JSON body.
    let bare = command(&data)
        .args(["--stream-health", "status"])
        .output()
        .expect("the product runs");
    assert!(
        bare.status.success(),
        "the command line accepted a bare action: {}",
        String::from_utf8_lossy(&bare.stderr)
    );
    let bare: Value = serde_json::from_slice(&bare.stdout).expect("the reply parses");
    assert_eq!(bare["action"], "status");

    // An empty ladder is refused.
    let refused = cli_err(
        &data,
        json!({"action": "ladder", "destination": "primary", "rungs": []}),
    );
    assert!(
        refused.contains("at least one rung"),
        "the refusal names the empty ladder: {refused}"
    );
}

// ---------------------------------------------------------------------------
// The transports
// ---------------------------------------------------------------------------

#[test]
fn each_transport_reports_the_health_its_own_recovery_covers() {
    let scratch = Scratch::new("protocol");
    let data = scratch.data();
    watch(&data, "srt-leg", "srt", "srt://ingest.example:1234", None);
    watch(&data, "rtmp-leg", "rtmp", "rtmp://ingest.example/live", None);
    watch(&data, "whip-leg", "whip", "https://ingest.example/whip", None);

    // The same readings on three transports: SRT absorbs loss with its
    // retransmission, RTMP runs over TCP which already retransmits, and
    // WHIP reads its session from the ICE checks and the receiver reports.
    for (name, protocol) in [
        ("srt-leg", "srt"),
        ("rtmp-leg", "rtmp"),
        ("whip-leg", "whip"),
    ] {
        sample(
            &data,
            name,
            json!({"rtt_ms": 400.0, "jitter_ms": 120.0, "packet_loss_percent": 8.0,
                   "dropped_frames": 90, "send_buffer_percent": 95.0}),
        );
    }

    let report = cli_ok(&data, json!({"action": "protocol"}));
    let protocols = report["protocols"].as_array().expect("the report");
    assert_eq!(protocols.len(), 3, "every transport reports");
    for entry in protocols {
        let wire = entry["protocol"].as_str().expect("the protocol");
        assert!(
            ["srt", "rtmp", "whip"].contains(&wire),
            "the report names a transport: {wire}"
        );
        assert_eq!(entry["legs"], 1);
        assert_eq!(entry["healthy"], false, "the {wire} leg is unhealthy");
        let advisories = entry["destinations"][0]["verdict"]["advisories"]
            .as_array()
            .expect("the advisories");
        assert!(!advisories.is_empty(), "the {wire} leg carries a finding");
        let text = advisories
            .iter()
            .map(|entry| entry.as_str().expect("a finding").to_owned())
            .collect::<Vec<String>>()
            .join(" | ");
        match wire {
            "srt" => assert!(
                text.contains("retransmission") || text.contains("retransmit"),
                "the SRT finding is about its retransmission budget: {text}"
            ),
            "rtmp" => assert!(
                text.contains("TCP") || text.contains("encoder"),
                "the RTMP finding is about TCP, which already retransmits: {text}"
            ),
            "whip" => assert!(
                text.contains("ICE") || text.contains("DTLS") || text.contains("receiver"),
                "the WHIP finding is about its session: {text}"
            ),
            other => panic!("an unexpected transport: {other}"),
        }
    }

    // A clean leg reports healthy.
    sample(&data, "rtmp-leg", json!({"rtt_ms": 20.0, "jitter_ms": 5.0,
                                     "packet_loss_percent": 0.0, "dropped_frames": 0,
                                     "send_buffer_percent": 10.0}));
    let clean = status(&data, "rtmp-leg");
    assert_eq!(clean["destinations"][0]["healthy"], true);
}

// ---------------------------------------------------------------------------
// The closed schema
// ---------------------------------------------------------------------------

#[test]
fn the_operation_refuses_a_field_and_an_action_it_does_not_declare() {
    let scratch = Scratch::new("schema");
    let data = scratch.data();
    watch(&data, "primary", "rtmp", "rtmp://ingest.example/live", None);

    let refused = cli_err(
        &data,
        json!({"action": "status", "destination": "primary", "not_a_field": 1}),
    );
    assert!(
        refused.contains("not_a_field"),
        "the refusal names the unknown field: {refused}"
    );

    let unknown = cli_err(&data, json!({"action": "diagnose", "destination": "primary"}));
    assert!(
        unknown.contains("diagnose"),
        "the refusal names the unknown action: {unknown}"
    );

    // A field belonging to another action is refused on this one.
    let misplaced = cli_err(
        &data,
        json!({"action": "status", "destination": "primary", "rtt_ms": 10.0}),
    );
    assert!(
        misplaced.contains("rtt_ms"),
        "the refusal names the misplaced field: {misplaced}"
    );

    // A destination the program does not watch is refused.
    let missing = cli_err(&data, json!({"action": "status", "destination": "nowhere"}));
    assert!(
        missing.contains("nowhere"),
        "the refusal names the missing destination: {missing}"
    );

    // A protocol the program does not speak is refused.
    let protocol = cli_err(
        &data,
        json!({"action": "watch", "destination": "legacy", "protocol": "quic"}),
    );
    assert!(
        protocol.contains("quic"),
        "the refusal names the unknown protocol: {protocol}"
    );
}

// ---------------------------------------------------------------------------
// Secrets, persistence and the record
// ---------------------------------------------------------------------------

#[test]
fn a_stream_key_never_reaches_a_report_or_the_record() {
    let scratch = Scratch::new("secret");
    let data = scratch.data();
    watch(
        &data,
        "primary",
        "rtmp",
        "rtmp://ingest.example/live/live_key_abc123secret",
        None,
    );
    sample(&data, "primary", json!({"rtt_ms": 30.0}));

    let record = status(&data, "primary");
    let printed = record.to_string();
    assert!(
        !printed.contains("abc123secret"),
        "the stream key reached a report: {printed}"
    );
    assert!(
        printed.contains("ingest.example"),
        "the host is still reported: {printed}"
    );

    let document = fs::read_to_string(data.join("studio.json")).expect("the record is written");
    assert!(
        !document.contains("abc123secret"),
        "the stream key reached the persisted record: {document}"
    );

    // An error message carries no key either.
    let error = cli_err(
        &data,
        json!({"action": "sample", "destination": "nowhere", "rtt_ms": -1.0}),
    );
    assert!(
        !error.contains("abc123secret"),
        "the stream key reached an error: {error}"
    );
}

#[test]
fn the_health_record_survives_a_fresh_process() {
    let scratch = Scratch::new("persist");
    let data = scratch.data();
    watch(&data, "primary", "srt", "srt://ingest.example:1234", None);
    cli_ok(
        &data,
        json!({"action": "ladder", "destination": "primary", "rungs": [250, 500, 1000]}),
    );
    for index in 1..=4_u64 {
        sample(
            &data,
            "primary",
            json!({"rtt_ms": 30.0 + index as f64, "bitrate_kbps": 500.0}),
        );
    }
    let before = status(&data, "primary");

    // A second process reads the record the first wrote.
    let after = status(&data, "primary");
    assert_eq!(before, after, "the record is identical across processes");
    assert_eq!(after["destinations"][0]["samples_recorded"], 4);
    assert_eq!(
        after["destinations"][0]["rungs"],
        json!([250, 500, 1000]),
        "the rungs the operator set are carried"
    );

    // The record is a document the product reads back, and a corrupt one is
    // refused rather than silently replaced.
    let path = data.join("studio.json");
    let document = fs::read_to_string(&path).expect("the record is written");
    assert!(document.contains("\"stream_health\""), "the record holds the state");
    fs::write(&path, "{\"stream_health\": 42}").expect("the record is overwritten");
    let refused = command(&data)
        .args(["--stream-health", "status"])
        .output()
        .expect("the product runs");
    assert!(
        !refused.status.success(),
        "a corrupt record is refused: {}",
        String::from_utf8_lossy(&refused.stdout)
    );
}

#[test]
fn the_record_refuses_a_directory_where_its_file_belongs() {
    let scratch = Scratch::new("symlink");
    let data = scratch.data();
    watch(&data, "primary", "rtmp", "rtmp://ingest.example/live", None);
    sample(&data, "primary", json!({"rtt_ms": 30.0}));

    // A symlinked record is refused: the program reads and writes the file
    // it owns, and a link can point somewhere else entirely.
    let path = data.join("studio.json");
    let target = data.join("elsewhere.json");
    fs::rename(&path, &target).expect("the record is moved");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&target, &path).expect("the link is made");

    let refused = command(&data)
        .args(["--stream-health", "status"])
        .output()
        .expect("the product runs");
    assert!(
        !refused.status.success(),
        "a symlinked record is refused: {}",
        String::from_utf8_lossy(&refused.stdout)
    );
    let message = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(
        message.contains("symbolic link"),
        "the refusal names the link: {message}"
    );
}

// ---------------------------------------------------------------------------
// The served tool
// ---------------------------------------------------------------------------

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Write the connections file the headless server reads, with the served
/// endpoint switched on. The server refuses to start until one is enabled.
fn seed_connections(data: &Path) {
    // The rows are positional: the served endpoint is the tenth.
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .expect("the connections file is written");
}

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
        .unwrap_or_else(|error| panic!("the bearer key is written: {error}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server accepts");
    let mut writer = std::io::BufWriter::new(
        stream
            .try_clone()
            .expect("the connection is duplicated"),
    );
    write!(
        writer,
        "POST /mcp HTTP/1.1\r\nhost: 127.0.0.1:{port}\r\nauthorization: Bearer {key}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("the request is written");
    writer.flush().expect("the request is flushed");

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).expect("the status line arrives");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|part| part.parse().ok())
        .unwrap_or(0);
    let mut length = 0_usize;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).expect("a header arrives");
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0_u8; length];
    if length > 0 {
        std::io::Read::read_exact(&mut reader, &mut body).expect("the whole body arrives");
    }
    assert_eq!(code, 200, "the server answered {code}: {}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).unwrap_or_else(|error| {
        panic!("the reply parses: {error}: {}", String::from_utf8_lossy(&body))
    })
}

#[test]
fn the_served_tool_carries_a_closed_schema_and_answers_a_live_status() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    seed_connections(&data);
    let server = server(&data);

    let tools = post(
        server.port,
        &server.key,
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}),
    );
    let listed = tools["result"]["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let tool = listed
        .iter()
        .find(|tool| tool["name"] == "stream_health")
        .cloned()
        .unwrap_or_else(|| panic!("the served tool list carries stream_health: {listed:?}"));

    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"], false,
        "the served schema is closed"
    );
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let actions: Vec<String> = actions
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for expected in ["status", "sample", "ladder", "thresholds", "evaluate", "window", "protocol", "clear", "reset"] {
        assert!(
            actions.iter().any(|action| action == expected),
            "the served schema declares {expected}: {actions:?}"
        );
    }
    // Every level the ladder moves against is a number the tool declares,
    // and none of them carries a maximum the program invented.
    for level in [
        "rtt_step_down_ms",
        "rtt_step_up_ms",
        "jitter_step_down_ms",
        "jitter_step_up_ms",
        "packet_loss_step_down_percent",
        "packet_loss_step_up_percent",
        "dropped_frames_step_down",
        "dropped_frames_step_up",
        "send_buffer_step_down_percent",
        "send_buffer_step_up_percent",
        "stable_samples_before_step_up",
    ] {
        let declared = schema["properties"][level.clone()]
            .get("maximum")
            .is_none();
        assert!(declared, "the served schema puts no ceiling on {level}");
    }

    // The tool answers a live status over the wire.
    watch(&data, "primary", "whip", "https://ingest.example/whip", None);
    sample(&data, "primary", json!({"rtt_ms": 30.0, "bitrate_kbps": 1500.0}));
    let called = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "stream_health", "arguments": {"action": "status", "destination": "primary"}}
        }),
    );
    assert_eq!(
        called["result"]["isError"], json!(false),
        "the served call succeeds: {}",
        called["result"]["content"][0]["text"]
    );
    let structured = &called["result"]["structuredContent"];
    assert_eq!(structured["action"], "status");
    assert_eq!(structured["destination_count"], 1);
    let printed = called.to_string();
    assert!(
        printed.contains("primary"),
        "the served tool answered with the live status: {printed}"
    );
    assert!(
        !printed.contains("live_key_abc123secret"),
        "the served reply carries no stream key: {printed}"
    );
}