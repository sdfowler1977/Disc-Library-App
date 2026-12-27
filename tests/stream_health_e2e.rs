//! End-to-end coverage of live network stream health: real loopback SRT and
//! WHIP transport telemetry and live adaptive bitrate adaptation through the
//! streaming outputs pipeline; the telemetry ring and configurable decision
//! history retention (with YOLO uncapped); the SRT, RTMP, RTMPS and WHIP
//! health readings each transport produces; truthful handling of missing
//! telemetry and physical percentage bounds; secret-free URL redaction across
//! path, userinfo, and query forms; side-effect-free window evaluation; and
//! the four operator surfaces (CLI, `--serve` MCP/RPC with scoped failure
//! isolation, settings registry, and operations panel declaration).

#[path = "support/whip_loopback.rs"]
mod whip_loopback;

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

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

    // A clean leg with all required protocol readings reports healthy.
    sample(&data, "rtmp-leg", json!({"rtt_ms": 20.0, "jitter_ms": 5.0,
                                     "packet_loss_percent": 0.0, "bitrate_kbps": 3000.0,
                                     "dropped_frames": 0, "send_buffer_percent": 10.0}));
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
    let watch_rtmp = watch(
        &data,
        "primary",
        "rtmp",
        "rtmp://user:rawpass99@ingest.example/live/live_key_abc123secret?stream_key=q_secret_sk_42",
        None,
    );
    let watch_whip = watch(
        &data,
        "whip-q",
        "whip",
        "https://ingest.example/whip?access_token=tok_secret_888&auth_token=at_secret_777&mode=live",
        None,
    );
    let watch_srt = watch(
        &data,
        "srt-q",
        "srt",
        "srt://ingest.example:9000?passphrase=srt_pass_555&latency=120&pbkeylen=16",
        None,
    );
    sample(&data, "primary", json!({"rtt_ms": 30.0}));

    let record = status(&data, "primary");
    let all_status = cli_ok(&data, json!({"action": "status"}));
    let document = fs::read_to_string(data.join("studio.json")).expect("the record is written");
    let combined = format!(
        "{} | {} | {} | {} | {} | {}",
        watch_rtmp, watch_whip, watch_srt, record, all_status, document
    );
    for secret in [
        "abc123secret",
        "rawpass99",
        "q_secret_sk_42",
        "tok_secret_888",
        "at_secret_777",
        "srt_pass_555",
    ] {
        assert!(
            !combined.contains(secret),
            "secret '{secret}' leaked into response or persisted record: {combined}"
        );
    }
    assert!(
        record.to_string().contains("ingest.example"),
        "the host is still reported: {record}"
    );
    // Non-secret transport query parameters survive redaction.
    assert!(
        watch_srt["url"].as_str().unwrap().contains("latency=120")
            && watch_srt["url"].as_str().unwrap().contains("pbkeylen=16")
            && watch_srt["url"].as_str().unwrap().contains("passphrase=[redacted]"),
        "SRT URL redaction must keep non-secret params and redact passphrase: {}",
        watch_srt["url"]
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
    // Unbounded levels carry no invented maximum; percentage levels enforce
    // the physical [0, 100] range.
    for level in [
        "rtt_step_down_ms",
        "rtt_step_up_ms",
        "jitter_step_down_ms",
        "jitter_step_up_ms",
        "dropped_frames_step_down",
        "dropped_frames_step_up",
        "stable_samples_before_step_up",
        "rungs_per_step",
        "ring_capacity",
        "decision_capacity",
    ] {
        let prop = &schema["properties"][level];
        assert!(prop.is_object(), "the served schema must declare {level}");
        assert!(
            prop.get("maximum").is_none(),
            "the served schema puts no artificial ceiling on {level}"
        );
    }
    for pct in [
        "packet_loss_percent",
        "send_buffer_percent",
        "packet_loss_step_down_percent",
        "packet_loss_step_up_percent",
        "send_buffer_step_down_percent",
        "send_buffer_step_up_percent",
    ] {
        let prop = &schema["properties"][pct];
        assert!(prop.is_object(), "the served schema must declare {pct}");
        assert_eq!(
            prop.get("maximum"),
            Some(&json!(100)),
            "percentage field {pct} must enforce physical 100% bound"
        );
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

    // Scoped failure isolation on the same live server: a malformed call
    // returns isError=true locally without affecting subsequent valid
    // stream_health calls or unrelated operations.
    let malformed = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "stream_health", "arguments": {"action": "sample", "destination": "primary", "packet_loss_percent": 150.0}}
        }),
    );
    assert_eq!(
        malformed["result"]["isError"], json!(true),
        "impossible percentage must be refused locally on the served RPC: {malformed}"
    );

    let after_err = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "stream_health", "arguments": {"action": "status", "destination": "primary"}}
        }),
    );
    assert_eq!(
        after_err["result"]["isError"], json!(false),
        "stream_health must stay healthy after a scoped failure: {after_err}"
    );

    let unrelated = post(
        server.port,
        &server.key,
        json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "streaming_outputs", "arguments": {"action": "list"}}
        }),
    );
    assert_eq!(
        unrelated["result"]["isError"], json!(false),
        "unrelated operations must remain unaffected after a scoped stream_health failure: {unrelated}"
    );
}

// ---------------------------------------------------------------------------
// Audit regression coverage: missing telemetry, evaluate purity,
// rungs_per_step, decision history retention + YOLO, percentage bounds,
// and real loopback live streaming telemetry + live ABR bitrate adaptation
// ---------------------------------------------------------------------------

#[test]
fn missing_telemetry_is_never_fabricated_as_zero_and_cannot_step_up_or_report_healthy() {
    let scratch = Scratch::new("missing-telemetry");
    let data = scratch.data();
    watch(&data, "primary", "srt", "srt://ingest.example:9000", None);

    // Completely empty sample (no measured metrics) is refused.
    let empty_err = cli_err(&data, json!({"action": "sample", "destination": "primary"}));
    assert!(
        empty_err.contains("at least one measured metric"),
        "empty sample must be refused: {empty_err}"
    );

    // Step down with a complete measured bad sample.
    let bad = sample(
        &data,
        "primary",
        json!({
            "rtt_ms": 300.0,
            "jitter_ms": 10.0,
            "packet_loss_percent": 0.0,
            "bitrate_kbps": 3000.0,
            "dropped_frames": 0,
            "send_buffer_percent": 10.0
        }),
    );
    assert_eq!(bad["decision"]["action"], "stepped_down");
    assert_eq!(bad["kbps"], 3000);

    // Send 8 partial samples with ONLY rtt_ms=10.0 (omitting jitter, loss, dropped, buffer).
    // Missing metrics must remain null (never fabricated as 0), must NOT step up,
    // and status must NOT report healthy: true.
    for _ in 0..8 {
        let partial = sample(&data, "primary", json!({"rtt_ms": 10.0}));
        assert_eq!(partial["sample"]["jitter_ms"], Value::Null);
        assert_eq!(partial["sample"]["packet_loss_percent"], Value::Null);
        assert_eq!(partial["sample"]["dropped_frames"], Value::Null);
        assert_eq!(partial["sample"]["send_buffer_percent"], Value::Null);
        assert_eq!(partial["decision"]["action"], "unchanged");
        assert_eq!(partial["kbps"], 3000);
    }

    let st = status(&data, "primary");
    assert_eq!(st["destinations"][0]["kbps"], 3000, "partial samples must never step up");
    assert_eq!(
        st["destinations"][0]["healthy"], false,
        "unmeasured SRT metrics must never report healthy: {st}"
    );
}

#[test]
fn evaluate_is_side_effect_free_and_repeatable() {
    let scratch = Scratch::new("evaluate-pure");
    let data = scratch.data();
    watch(&data, "primary", "rtmp", "rtmp://ingest.example/live", None);
    sample(
        &data,
        "primary",
        json!({
            "rtt_ms": 400.0,
            "jitter_ms": 10.0,
            "packet_loss_percent": 0.0,
            "bitrate_kbps": 3000.0,
            "dropped_frames": 0,
            "send_buffer_percent": 10.0
        }),
    );
    let before = status(&data, "primary");
    let studio_before = fs::read_to_string(data.join("studio.json")).expect("studio.json");

    let eval1 = cli_ok(&data, json!({"action": "evaluate", "destination": "primary", "window": 0}));
    let eval2 = cli_ok(&data, json!({"action": "evaluate", "destination": "primary", "window": 0}));
    let eval3 = cli_ok(&data, json!({"action": "evaluate", "destination": "primary", "window": 0}));
    assert_eq!(eval1, eval2);
    assert_eq!(eval2, eval3);

    let after = status(&data, "primary");
    let studio_after = fs::read_to_string(data.join("studio.json")).expect("studio.json");
    assert_eq!(before, after, "evaluate must not mutate live monitor state");
    assert_eq!(studio_before, studio_after, "evaluate must not alter persisted state");
}

#[test]
fn rungs_per_step_moves_multiple_rungs_and_flat_thresholds_and_dzv3_match() {
    let scratch = Scratch::new("rungs-per-step");
    let data = scratch.data();
    watch(&data, "primary", "srt", "srt://ingest.example:9000", None);

    // Zero rungs_per_step is refused.
    let zero_err = cli_err(
        &data,
        json!({"action": "ladder", "destination": "primary", "rungs_per_step": 0}),
    );
    assert!(zero_err.contains("rungs_per_step"), "{zero_err}");

    // Set rungs_per_step=2 without needing to re-send rungs.
    let lad = cli_ok(
        &data,
        json!({"action": "ladder", "destination": "primary", "rungs_per_step": 2}),
    );
    assert_eq!(lad["rungs_per_step"], 2);
    assert_eq!(lad["kbps"], 6000);

    // Flat threshold fields on the thresholds action update levels directly.
    let thr = cli_ok(
        &data,
        json!({
            "action": "thresholds",
            "destination": "primary",
            "rtt_step_down_ms": 100.0,
            "rtt_step_up_ms": 50.0,
            "jitter_step_down_ms": 0.0,
            "jitter_step_up_ms": 0.0,
            "packet_loss_step_down_percent": 0.0,
            "packet_loss_step_up_percent": 0.0,
            "dropped_frames_step_down": 0,
            "dropped_frames_step_up": 0,
            "send_buffer_step_down_percent": 0.0,
            "send_buffer_step_up_percent": 0.0,
            "stable_samples_before_step_up": 2
        }),
    );
    assert_eq!(thr["thresholds"]["rtt_step_down_ms"], 100.0);
    assert_eq!(thr["thresholds"]["stable_samples_before_step_up"], 2);

    // One breached sample jumps 2 rungs down: index 4 (6000) -> index 2 (1500).
    let down = sample(&data, "primary", json!({"rtt_ms": 150.0}));
    assert_eq!(down["decision"]["action"], "stepped_down");
    assert_eq!(down["decision"]["rung_before"], 4);
    assert_eq!(down["decision"]["rung_after"], 2);
    assert_eq!(down["kbps"], 1500);

    // Two clean samples jump 2 rungs back up: index 2 (1500) -> index 4 (6000).
    assert_eq!(sample(&data, "primary", json!({"rtt_ms": 20.0}))["decision"]["action"], "unchanged");
    let up = sample(&data, "primary", json!({"rtt_ms": 20.0}));
    assert_eq!(up["decision"]["action"], "stepped_up");
    assert_eq!(up["decision"]["rung_before"], 2);
    assert_eq!(up["decision"]["rung_after"], 4);
    assert_eq!(up["kbps"], 6000);

    // Verify operations .dzv3 exposes rungs_per_step & decision_capacity with valid digest.
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 parses");
    let fields: Vec<String> = doc["controls"]["stream_health"]["fields"]
        .as_array()
        .expect("stream_health fields")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    assert!(fields.iter().any(|f| f == "rungs_per_step:uint"), "dzv3 must expose rungs_per_step");
    assert!(fields.iter().any(|f| f == "decision_capacity:uint"), "dzv3 must expose decision_capacity");

    use sha2::{Digest, Sha256};
    let declared = doc["content_digest"].as_str().expect("content_digest").to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(declared, computed, "operations.dzv3 content_digest must stay valid");
}

#[test]
fn decision_history_is_bounded_by_configurable_retention_and_uncapped_in_yolo() {
    let scratch = Scratch::new("decision-retention");
    let data = scratch.data();

    cli_ok(
        &data,
        json!({
            "action": "watch",
            "destination": "bounded",
            "protocol": "srt",
            "url": "srt://ingest.example:9000",
            "ring_capacity": 4,
            "decision_capacity": 3
        }),
    );
    for seq in 1..=10_u64 {
        sample(
            &data,
            "bounded",
            json!({
                "rtt_ms": 20.0 + seq as f64,
                "jitter_ms": 2.0,
                "packet_loss_percent": 0.0,
                "bitrate_kbps": 3000.0,
                "dropped_frames": 0,
                "send_buffer_percent": 10.0,
                "recorded_at_ms": seq
            }),
        );
    }
    let st = status(&data, "bounded");
    assert_eq!(st["destinations"][0]["decision_capacity"], 3);
    assert_eq!(st["destinations"][0]["decisions_held"], 3);
    assert_eq!(st["destinations"][0]["decisions_recorded"], 10);
    assert_eq!(st["destinations"][0]["decisions_uncapped"], false);

    // Persisted studio.json holds only the bounded 3 decisions for "bounded".
    let studio: Value =
        serde_json::from_str(&fs::read_to_string(data.join("studio.json")).unwrap()).unwrap();
    let sh_state: Value =
        serde_json::from_str(studio["overrides"]["stream_health"].as_str().unwrap()).unwrap();
    assert_eq!(
        sh_state["destinations"]["bounded"]["decisions"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // YOLO keeps both sample ring AND decision history uncapped.
    let yolo_watch = cli_ok(
        &data,
        json!({
            "action": "watch",
            "destination": "yolo-leg",
            "protocol": "whip",
            "url": "https://ingest.example/whip",
            "yolo": true
        }),
    );
    assert_eq!(yolo_watch["ring_capacity"], 0);
    assert_eq!(yolo_watch["decision_capacity"], 0);
    assert_eq!(yolo_watch["decisions_uncapped"], true);
    for seq in 1..=10_u64 {
        sample(
            &data,
            "yolo-leg",
            json!({
                "rtt_ms": 15.0,
                "jitter_ms": 1.0,
                "packet_loss_percent": 0.0,
                "bitrate_kbps": 3000.0,
                "dropped_frames": 0,
                "send_buffer_percent": 5.0,
                "recorded_at_ms": seq
            }),
        );
    }
    let yst = status(&data, "yolo-leg");
    assert_eq!(yst["destinations"][0]["uncapped"], true);
    assert_eq!(yst["destinations"][0]["decisions_uncapped"], true);
    assert_eq!(yst["destinations"][0]["samples"], 10);
    assert_eq!(yst["destinations"][0]["decisions_held"], 10);
    assert_eq!(yst["destinations"][0]["decisions_recorded"], 10);
}

#[test]
fn percentage_fields_reject_values_above_100() {
    let scratch = Scratch::new("pct-bounds");
    let data = scratch.data();
    watch(&data, "primary", "srt", "srt://ingest.example:9000", None);

    let err1 = cli_err(
        &data,
        json!({"action": "sample", "destination": "primary", "packet_loss_percent": 100.1}),
    );
    assert!(err1.contains("0 and 100"), "{err1}");

    let err2 = cli_err(
        &data,
        json!({"action": "sample", "destination": "primary", "send_buffer_percent": 150.0}),
    );
    assert!(err2.contains("0 and 100"), "{err2}");

    let err3 = cli_err(
        &data,
        json!({
            "action": "thresholds",
            "destination": "primary",
            "packet_loss_step_down_percent": 120.0
        }),
    );
    assert!(err3.contains("0 and 100"), "{err3}");

    let err4 = cli_err(
        &data,
        json!({
            "action": "thresholds",
            "destination": "primary",
            "send_buffer_step_down_percent": 101.0
        }),
    );
    assert!(err4.contains("0 and 100"), "{err4}");
}

fn spawn_srt_listener(data: &Path, passphrase: &str, packet_count: usize) -> (u16, Child) {
    let sock = UdpSocket::bind("127.0.0.1:0").expect("reserve UDP port");
    let port = sock.local_addr().unwrap().port();
    drop(sock);
    let req = json!({
        "action": "live-receive",
        "role": "listener",
        "bind": format!("127.0.0.1:{port}"),
        "passphrase": passphrase,
        "count": packet_count,
        "timeout_ms": 120000
    });
    let child = command(data)
        .args(["--transport-srt", &req.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn disc-library --transport-srt listener");
    let deadline = Instant::now() + Duration::from_secs(10);
    while UdpSocket::bind(("127.0.0.1", port)).is_ok() {
        assert!(
            Instant::now() < deadline,
            "SRT listener did not bind UDP port {port}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    (port, child)
}

#[test]
fn live_stream_fanout_collects_real_transport_telemetry_and_adapts_live_bitrate() {
    let scratch = Scratch::new("live-abr-loopback");
    let data = scratch.data();
    let srt_passphrase = "srt_live_abr_secret_987654";
    let whip_bearer = "whip_live_abr_secret_123456";

    // Start real loopback SRT (UDP) and WHIP (HTTP SDP + ICE/STUN + DTLS + SRTP) listeners.
    // Video-only (audio_tracks=0): Frame 0 emits Config + IDR (2 packets); after live ABR
    // step-downs on Frames 0 and 1, the software encoder reconfigures and emits fresh
    // Config + IDR on Frames 1 and 2 (2 + 2 + 2 = 6 packets total).
    let (srt_port, srt_child) = spawn_srt_listener(&data, srt_passphrase, 6);
    let (whip_port, whip_server) = whip_loopback::spawn_loopback_whip_server(3);

    // 1. Configure live SRT and WHIP destinations in streaming_outputs.
    let add_srt = command(&data)
        .args([
            "--streaming-outputs",
            &json!({
                "action": "add",
                "id": "srt-live",
                "name": "srt-live",
                "url": format!("srt://127.0.0.1:{srt_port}"),
                "stream_key": srt_passphrase,
                "width": 160,
                "height": 120,
                "bitrate_kbps": 6000,
                "frame_rate": 30,
                "audio_tracks": 0
            })
            .to_string(),
        ])
        .output()
        .expect("add srt destination");
    assert!(
        add_srt.status.success(),
        "add srt failed: {}",
        String::from_utf8_lossy(&add_srt.stderr)
    );

    let add_whip = command(&data)
        .args([
            "--streaming-outputs",
            &json!({
                "action": "add",
                "id": "whip-live",
                "name": "whip-live",
                "url": format!("whip://127.0.0.1:{whip_port}/ingest"),
                "stream_key": whip_bearer,
                "width": 160,
                "height": 120,
                "bitrate_kbps": 6000,
                "frame_rate": 30,
                "audio_tracks": 0
            })
            .to_string(),
        ])
        .output()
        .expect("add whip destination");
    assert!(
        add_whip.status.success(),
        "add whip failed: {}",
        String::from_utf8_lossy(&add_whip.stderr)
    );

    // 2. Watch srt-live in stream_health with rungs_per_step=2 and a tight RTT
    //    step-down threshold (0.0001 ms) so real measured loopback SRT RTT triggers
    //    real live mid-stream ABR step-down on the live encoder.
    cli_ok(
        &data,
        json!({
            "action": "watch",
            "destination": "srt-live",
            "protocol": "srt",
            "url": format!("srt://127.0.0.1:{srt_port}?passphrase={srt_passphrase}"),
            "rungs": [400, 800, 1500, 3000, 6000],
            "rungs_per_step": 2,
            "decision_capacity": 16
        }),
    );
    cli_ok(
        &data,
        json!({
            "action": "thresholds",
            "destination": "srt-live",
            "rtt_step_down_ms": 0.0001,
            "rtt_step_up_ms": 0.0,
            "jitter_step_down_ms": 0.0,
            "jitter_step_up_ms": 0.0,
            "packet_loss_step_down_percent": 0.0,
            "packet_loss_step_up_percent": 0.0,
            "dropped_frames_step_down": 0,
            "dropped_frames_step_up": 0,
            "send_buffer_step_down_percent": 0.0,
            "send_buffer_step_up_percent": 0.0,
            "stable_samples_before_step_up": 3
        }),
    );

    // 3. Publish 3 live encoded frames to both real loopback destinations.
    let fanout_out = command(&data)
        .args([
            "--streaming-outputs",
            &json!({
                "action": "fanout",
                "targets": ["srt-live", "whip-live"],
                "frames": 3
            })
            .to_string(),
        ])
        .output()
        .expect("live fanout executes");
    assert!(
        fanout_out.status.success(),
        "live fanout failed: {}",
        String::from_utf8_lossy(&fanout_out.stderr)
    );
    let fanout: Value = serde_json::from_slice(&fanout_out.stdout).expect("fanout JSON parses");
    assert_eq!(fanout["published"], 6, "both live destinations took all 3 frames: {fanout}");

    // Wait for both real network listeners to finish receiving real wire packets.
    let srt_output = srt_child.wait_with_output().expect("wait srt listener");
    assert!(
        srt_output.status.success(),
        "SRT listener failed: {}",
        String::from_utf8_lossy(&srt_output.stderr)
    );
    let whip_capture = whip_server.join().expect("WHIP loopback capture");
    assert!(
        !whip_capture.video_rtp_packets.is_empty(),
        "WHIP server must receive real encrypted SRTP video packets"
    );
    assert!(whip_capture.deleted, "WHIP session must execute RFC 9725 DELETE teardown");

    // 4. Verify live ABR adapted srt-live's encoder bitrate mid-stream
    //    (6000 -> 1500 -> 400 with rungs_per_step=2) and persisted the real
    //    transport telemetry for BOTH srt-live and whip-live into stream_health.
    let srt_target = &fanout["targets"][0];
    assert_eq!(srt_target["id"], "srt-live");
    assert_eq!(srt_target["bitrate_adapted"], true, "SRT target must adapt bitrate live: {srt_target}");
    assert_eq!(
        srt_target["applied_bitrate_kbps"], 400,
        "2-rung steps over 3 breached frames move 6000 -> 1500 -> 400: {srt_target}"
    );
    assert_eq!(srt_target["stream_health"]["samples_recorded"], 3);
    assert!(
        srt_target["stream_health"]["step_downs"].as_u64().unwrap() >= 2,
        "real SRT telemetry drove ABR step-downs: {srt_target}"
    );

    let srt_status = status(&data, "srt-live");
    let srt_dest = &srt_status["destinations"][0];
    assert_eq!(srt_dest["samples_recorded"], 3);
    assert_eq!(srt_dest["kbps"], 400);
    assert!(srt_dest["latest"]["rtt_ms"].as_f64().is_some_and(|v| v > 0.0));
    assert!(srt_dest["latest"]["bitrate_kbps"].as_f64().is_some_and(|v| v > 0.0));
    assert_eq!(srt_dest["latest"]["frames_sent"], 3);
    assert!(srt_dest["latest"]["bytes_sent"].as_u64().is_some_and(|v| v > 0));

    let whip_status = status(&data, "whip-live");
    let whip_dest = &whip_status["destinations"][0];
    assert_eq!(whip_dest["samples_recorded"], 3);
    assert!(whip_dest["latest"]["rtt_ms"].as_f64().is_some_and(|v| v >= 0.0));
    assert!(whip_dest["latest"]["bitrate_kbps"].as_f64().is_some_and(|v| v > 0.0));
    assert_eq!(whip_dest["latest"]["frames_sent"], 3);
    assert!(whip_dest["latest"]["bytes_sent"].as_u64().is_some_and(|v| v > 0));
    assert_eq!(whip_dest["healthy"], true, "healthy loopback WHIP leg reports healthy: {whip_dest}");

    // streaming_outputs persisted target bitrate reflects the live ABR adaptation.
    let list_out = command(&data)
        .args(["--streaming-outputs", r#"{"action":"list"}"#])
        .output()
        .expect("list targets");
    assert!(list_out.status.success());
    let listed: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    let srt_listed = listed["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == "srt-live")
        .expect("srt-live listed");
    assert_eq!(
        srt_listed["bitrate_kbps"], 400,
        "streaming_outputs persisted target bitrate must match live ABR result"
    );

    // Zero stream keys/passphrases leaked into any response or studio.json.
    let studio = fs::read_to_string(data.join("studio.json")).expect("studio.json");
    assert!(
        !studio.contains(srt_passphrase) && !studio.contains(whip_bearer),
        "live fanout + stream_health persistence leaked secrets into studio.json!"
    );
}