//! End-to-end for the conversion queue completion actions. The command line,
//! the served MCP surface, the settings registry, and the durable conversion
//! queue hook all answer from one saved policy, and every countdown in these
//! tests runs on the simulated backend, so no test ever sleeps or powers the
//! machine down.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const OPERATION: &str = "conversion_queue_completion_actions";

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// A new isolated data home with a watch inbox and a delivery directory.
struct Scratch {
    data: PathBuf,
    inbox: PathBuf,
    out: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let root = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!(
                "queue-completion-actions-e2e-{tag}-{}-{}-{}",
                std::process::id(),
                SCRATCHES.fetch_add(1, Ordering::Relaxed),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        let inbox = root.join("inbox");
        let out = root.join("out");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&out).unwrap();
        Scratch {
            data: root,
            inbox,
            out,
        }
    }

    fn command(&self) -> Command {
        let mut command = Command::new(binary());
        command.env("DISC_LIBRARY_DATA", &self.data);
        command.env("XDG_DATA_HOME", &self.data);
        command.env("CUDA_VISIBLE_DEVICES", "");
        command.env("LIBVA_DRIVERS_PATH", "/nonexistent");
        command
    }

    fn store_dir(&self) -> PathBuf {
        self.data.join("queue-completion")
    }

    fn pending_path(&self) -> PathBuf {
        self.store_dir().join("pending.json")
    }

    /// One invocation of the shipped binary; success, stdout text, stderr.
    fn run_raw(&self, args: &[&str]) -> (bool, String, String) {
        let output = self
            .command()
            .args(args)
            .output()
            .expect("the binary spawns");
        (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    /// One operation request on the command line; the parsed result.
    fn operation(&self, request: Value) -> Value {
        let (ok, stdout, stderr) = self.run_raw(&[
            "--conversion-queue-completion-actions",
            &request.to_string(),
        ]);
        assert!(ok, "the operation must succeed: {stderr}");
        let parsed: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("the result parses: {e}: {stdout}"));
        assert!(parsed.get("error").is_none(), "the bridge failed: {parsed}");
        parsed
    }

    /// One operation request that must be refused; the refusal names the fault.
    fn operation_refused(&self, request: Value, expected: &str) {
        let (ok, stdout, stderr) = self.run_raw(&[
            "--conversion-queue-completion-actions",
            &request.to_string(),
        ]);
        assert!(
            !ok,
            "the command line accepted what should have been refused: {stdout}"
        );
        let text = format!("{stderr} {stdout}");
        assert!(
            text.contains(expected),
            "the refusal {text:?} does not name {expected:?}"
        );
    }

    /// The watch folder `run` action against this scratch's inbox.
    fn watch_run(&self, extra: Value) -> Value {
        let mut body = json!({
            "action": "run",
            "folders": [self.inbox.display().to_string()],
            "output_dir": self.out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "include_subfolders": false,
            "move_originals": false,
        });
        if let (Some(map), Some(fields)) = (body.as_object_mut(), extra.as_object()) {
            for (key, value) in fields {
                map.insert(key.clone(), value.clone());
            }
        }
        let (ok, stdout, stderr) =
            self.run_raw(&["--watch-folder-auto-convert", &body.to_string()]);
        assert!(ok, "the watch run must succeed: {stderr} {stdout}");
        serde_json::from_str(&stdout).expect("the watch run reports JSON")
    }

    /// Wait for the countdown owner to post its durable notice.
    fn wait_for_pending(&self) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !self.pending_path().exists() {
            assert!(
                Instant::now() < deadline,
                "the countdown never posted its notice"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// A file the queue must name but the converter cannot decode.
fn garbage_video(path: &Path) {
    fs::write(
        path,
        b"this is not really a video, but the queue must still name it",
    )
    .unwrap();
}

/// One second of 440 Hz stereo 16-bit 44.1 kHz PCM audio as a genuine RIFF/WAVE file.
fn write_tone_wav(path: &Path) {
    let rate = 44_100u32;
    let frames = rate as usize;
    let mut data = Vec::with_capacity(frames * 4);
    for i in 0..frames {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32;
        let value = (phase.sin() * i16::MAX as f32) as i16;
        data.extend_from_slice(&value.to_le_bytes());
        data.extend_from_slice(&value.to_le_bytes());
    }
    let mut wav = Vec::with_capacity(data.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    fs::write(path, wav).unwrap();
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file with MCP enabled, so the headless server starts.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = Command::new(binary())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "queue-completion-actions-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result
            .get("structuredContent")
            .unwrap_or_else(|| panic!("{name}: missing operation payload: {result}"))
            .clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(true),
            "the {name} call fails: {result}"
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

/// The default policy is silent: the status reports `none`, and the queue
/// hook adds nothing to the watch summaries.
#[test]
fn the_default_policy_is_silent_and_leaves_queue_summaries_unchanged() {
    let scratch = Scratch::new("default-silent");
    let status = scratch.operation(json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["policy"]["power"], "none");
    assert_eq!(status["policy"]["countdown_seconds"], 60);
    assert_eq!(status["policy"]["failed_jobs"], "skip");
    assert_eq!(status["policy"]["backend"], "os");
    assert!(status["pending"].is_null(), "no countdown is pending");
    assert_eq!(status["receipts"].as_array().unwrap().len(), 0);

    let response = scratch.watch_run(json!({}));
    assert!(
        response.get("completion").is_none(),
        "the default policy must add nothing to the summary: {response}"
    );
    let counts = response["counts"].as_object().expect("the counts report");
    for key in ["queued", "running", "completed", "failed", "cancelled"] {
        assert_eq!(counts[key], 0, "the empty queue reports {key}=0");
    }
}

/// Configure saves the policy into the settings registry; status reads it
/// back, and a later configure is a patch that keeps the absent fields.
#[test]
fn configure_persists_a_policy_and_status_reports_it() {
    let scratch = Scratch::new("configure");
    let configured = scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));
    assert_eq!(configured["action"], "configure");
    assert_eq!(configured["policy"]["power"], "sleep");
    assert_eq!(configured["policy"]["countdown_seconds"], 0);
    assert_eq!(configured["policy"]["failed_jobs"], "proceed");
    assert_eq!(configured["policy"]["backend"], "simulated");

    // The saved document reaches the settings registry the operation reads.
    let (ok, stdout, stderr) = scratch.run_raw(&["--settings-get", OPERATION]);
    assert!(ok, "--settings-get must read the saved policy: {stderr}");
    assert!(
        stdout.contains("sleep"),
        "--settings-get must show the saved power action: {stdout}"
    );

    // A patch keeps the absent fields at their saved values.
    let patched = scratch.operation(json!({"action": "configure", "failed_jobs": "skip"}));
    assert_eq!(patched["policy"]["power"], "sleep");
    assert_eq!(patched["policy"]["countdown_seconds"], 0);
    assert_eq!(patched["policy"]["failed_jobs"], "skip");
    assert_eq!(patched["policy"]["backend"], "simulated");

    let status = scratch.operation(json!({"action": "status"}));
    assert_eq!(status["policy"]["power"], "sleep");
    assert_eq!(status["policy"]["failed_jobs"], "skip");
}

/// With the policy opted in, the finished queue hook issues a simulated
/// countdown and records its receipt; the notice leaves nothing pending.
#[test]
fn the_queue_hook_issues_a_simulated_countdown() {
    let scratch = Scratch::new("hook-issued");
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));

    let response = scratch.watch_run(json!({}));
    let completion = response
        .get("completion")
        .unwrap_or_else(|| panic!("the opt-in policy must add a completion: {response}"))
        .clone();
    assert_eq!(completion["outcome"], "issued");
    assert_eq!(completion["power"], "sleep");
    assert_eq!(completion["backend"], "simulated");
    assert!(
        completion["id"].as_u64().unwrap_or(0) >= 1,
        "the issued countdown carries an id: {completion}"
    );
    assert!(
        !scratch.pending_path().exists(),
        "a finished countdown leaves no pending notice"
    );

    let status = scratch.operation(json!({"action": "status"}));
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["receipt"], "issued");
    assert_eq!(receipts[0]["power"], "sleep");
    assert_eq!(receipts[0]["backend"], "simulated");
    assert_eq!(receipts[0]["counts"]["completed"], 0);
    assert_eq!(receipts[0]["counts"]["failed"], 0);
}

/// The failed-jobs policy gates the countdown: `skip` refuses to run after
/// failures and leaves a receipt; `proceed` issues despite the same failures.
#[test]
fn the_failed_jobs_policy_gates_the_countdown() {
    let scratch = Scratch::new("failed-jobs");
    garbage_video(&scratch.inbox.join("broken.mp4"));
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "skip",
        "backend": "simulated",
    }));

    let skipped = scratch.watch_run(json!({"max_attempts": 1}));
    let completion = skipped
        .get("completion")
        .unwrap_or_else(|| panic!("the failed queue must report a completion: {skipped}"))
        .clone();
    assert_eq!(completion["outcome"], "skipped_failed_jobs");
    assert_eq!(completion["failed"], 1);

    let status = scratch.operation(json!({"action": "status"}));
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["receipt"], "skipped_failed_jobs");
    assert_eq!(receipts[0]["counts"]["failed"], 1);

    // The same failed queue now proceeds and issues.
    scratch.operation(json!({"action": "configure", "failed_jobs": "proceed"}));
    let issued = scratch.watch_run(json!({"max_attempts": 1}));
    let completion = issued
        .get("completion")
        .unwrap_or_else(|| panic!("the proceeded queue must report a completion: {issued}"))
        .clone();
    assert_eq!(completion["outcome"], "issued");
    assert_eq!(completion["backend"], "simulated");

    let status = scratch.operation(json!({"action": "status"}));
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 2);
    // The receipt history reports newest first: the issued receipt leads and
    // the earlier skip follows.
    assert_eq!(receipts[0]["receipt"], "issued");
    assert_eq!(receipts[0]["counts"]["failed"], 1);
    assert_eq!(receipts[1]["receipt"], "skipped_failed_jobs");
}

/// A job still waiting for its retry keeps the queue incomplete, and the
/// countdown reports that instead of pretending the queue is finished.
#[test]
fn a_job_waiting_for_retry_reports_queue_not_complete() {
    let scratch = Scratch::new("not-complete");
    garbage_video(&scratch.inbox.join("broken.mp4"));
    scratch.operation(json!({
        "action": "configure",
        "power": "shutdown",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));

    // The default three attempts leave the job queued for its backoff retry.
    let response = scratch.watch_run(json!({}));
    let completion = response
        .get("completion")
        .unwrap_or_else(|| panic!("the incomplete queue must report a completion: {response}"))
        .clone();
    assert_eq!(completion["outcome"], "queue_not_complete");
    assert_eq!(completion["queued"], 1);
    // The job waiting for its retry stands in the queued state, so the
    // failed count stays at zero until every attempt is spent.
    assert_eq!(completion["failed"], 0);

    let status = scratch.operation(json!({"action": "status"}));
    assert!(status["pending"].is_null());
    assert_eq!(status["receipts"].as_array().unwrap().len(), 0);
}

/// A countdown owned by one process is cancelled by another: the canceller
/// reports the cancellation, the owner records its own receipt, and the
/// notice is gone.
#[test]
fn cancel_reaches_a_countdown_owned_by_another_process() {
    let scratch = Scratch::new("cross-process-cancel");
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 3600,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));
    let request = json!({
        "action": "start",
        "power": "sleep",
        "countdown_seconds": 3600,
        "backend": "simulated",
    });
    let owner = scratch
        .command()
        .arg("--conversion-queue-completion-actions")
        .arg(request.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the countdown owner spawns");
    scratch.wait_for_pending();

    let cancelled = scratch.operation(json!({"action": "cancel"}));
    assert_eq!(cancelled["action"], "cancel");
    assert_eq!(cancelled["outcome"], "cancelled");
    assert_eq!(cancelled["power"], "sleep");

    let output = owner.wait_with_output().expect("the owner finishes");
    assert!(
        output.status.success(),
        "the cancelled owner exits cleanly: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let owner_result: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("the owner reports JSON: {e}"));
    assert_eq!(owner_result["outcome"], "cancelled");
    assert_eq!(owner_result["id"], cancelled["id"]);

    let status = scratch.operation(json!({"action": "status"}));
    assert!(status["pending"].is_null());
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["receipt"], "cancelled");
    assert_eq!(receipts[0]["by"], "owner");
}

/// The refusals name the offending field on the command line.
#[test]
fn refusals_name_the_offending_field() {
    let scratch = Scratch::new("refusals");
    scratch.operation_refused(
        json!({"action": "configure", "power": "hibernate"}),
        "hibernate",
    );
    scratch.operation_refused(json!({"action": "reboot"}), "reboot");
    scratch.operation_refused(
        json!({"action": "configure", "countdown_seconds": -1}),
        "-1",
    );
    scratch.operation_refused(
        json!({"action": "configure", "countdown_seconds": "soon"}),
        "soon",
    );
    scratch.operation_refused(json!({"action": "cancel", "id": "seven"}), "seven");
    scratch.operation_refused(json!({"action": "status", "offset": -1}), "-1");
    scratch.operation_refused(json!({"action": "status", "limit": "ten"}), "ten");
    scratch.operation_refused(json!({"action": "status", "queue": "/tmp/x"}), "'queue'");
}

/// Countdowns above 86,400 seconds are accepted without an artificial upper
/// cap, persist cleanly, and cancel cleanly across processes.
#[test]
fn countdown_accepts_values_above_86400_and_cancels_cleanly() {
    let scratch = Scratch::new("unbounded-countdown");
    let configured = scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 100_000,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));
    assert_eq!(configured["policy"]["countdown_seconds"], 100_000);

    let status = scratch.operation(json!({"action": "status"}));
    assert_eq!(status["policy"]["countdown_seconds"], 100_000);

    let owner = scratch
        .command()
        .arg("--conversion-queue-completion-actions")
        .arg(json!({"action": "start"}).to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the countdown owner spawns");
    scratch.wait_for_pending();

    let live_status = scratch.operation(json!({"action": "status"}));
    assert_eq!(live_status["pending"]["countdown_seconds"], 100_000);
    assert!(
        live_status["pending"]["deadline_ms"].as_u64().unwrap()
            > live_status["pending"]["started_ms"].as_u64().unwrap()
    );

    let cancelled = scratch.operation(json!({"action": "cancel"}));
    assert_eq!(cancelled["outcome"], "cancelled");

    let output = owner.wait_with_output().expect("the owner finishes");
    assert!(
        output.status.success(),
        "the cancelled owner exits cleanly: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let owner_result: Value =
        serde_json::from_slice(&output.stdout).expect("the owner reports JSON");
    assert_eq!(owner_result["outcome"], "cancelled");
    assert_eq!(owner_result["id"], cancelled["id"]);
    assert!(!scratch.pending_path().exists());
}

/// Status returns the complete receipt log newest first without truncating
/// at twenty entries.
#[test]
fn status_reports_more_than_twenty_receipts_without_truncation() {
    let scratch = Scratch::new("untruncated-receipts");
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));
    for _ in 0..25 {
        let started = scratch.operation(json!({"action": "start"}));
        assert_eq!(started["outcome"], "issued");
    }
    let status = scratch.operation(json!({"action": "status"}));
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 25, "all 25 receipts must be returned");
    assert_eq!(receipts[0]["id"], 25);
    assert_eq!(receipts[24]["id"], 1);
}

/// Real decodable audio converts through the watch-folder queue into a real
/// encoded output file and triggers the configured completion action safely
/// on the simulated backend without suspending or shutting down the host.
#[test]
fn real_decodable_audio_converts_and_triggers_completion_safely() {
    let scratch = Scratch::new("real-audio-complete");
    write_tone_wav(&scratch.inbox.join("tone.wav"));
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "skip",
        "backend": "simulated",
    }));

    let response = scratch.watch_run(json!({}));
    assert_eq!(response["counts"]["completed"], 1, "run: {response}");
    assert_eq!(response["counts"]["failed"], 0, "run: {response}");
    assert_eq!(response["counts"]["queued"], 0, "run: {response}");
    assert_eq!(response["counts"]["running"], 0, "run: {response}");

    let jobs = response["jobs"].as_array().expect("the converted jobs");
    assert_eq!(jobs.len(), 1, "run: {response}");
    assert_eq!(jobs[0]["state"], "completed", "job: {}", jobs[0]);
    assert_eq!(jobs[0]["kind"], "audio", "job: {}", jobs[0]);

    let delivered = PathBuf::from(
        jobs[0]["output"]
            .as_str()
            .expect("the completed job names its output"),
    );
    assert_eq!(delivered, scratch.out.join("tone.m4a"));
    let meta = fs::metadata(&delivered).expect("the converted audio file exists");
    assert!(
        meta.len() > 1_000,
        "the converted audio file must hold real encoded audio, got {} bytes",
        meta.len()
    );

    // Probe the delivered file through the product binary to confirm it is
    // genuinely decodable output without invoking any external tool or playback.
    let (probed_ok, probed_out, probed_err) =
        scratch.run_raw(&["--probe", &delivered.display().to_string()]);
    assert!(
        probed_ok,
        "--probe must accept the converted output: {probed_err} {probed_out}"
    );

    let completion = response
        .get("completion")
        .unwrap_or_else(|| panic!("the completed queue must report completion: {response}"));
    assert_eq!(completion["outcome"], "issued");
    assert_eq!(completion["power"], "sleep");
    assert_eq!(completion["backend"], "simulated");
    let id = completion["id"].as_u64().unwrap_or(0);
    assert!(id >= 1);
    assert!(!scratch.pending_path().exists());

    let status = scratch.operation(json!({"action": "status"}));
    assert!(status["pending"].is_null());
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["receipt"], "issued");
    assert_eq!(receipts[0]["id"], id);
    assert_eq!(receipts[0]["power"], "sleep");
    assert_eq!(receipts[0]["backend"], "simulated");
    assert_eq!(receipts[0]["counts"]["completed"], 1);
    assert_eq!(receipts[0]["counts"]["failed"], 0);
}

/// Real decodable audio paired with a terminal broken file converts the valid
/// source while honouring the `failed_jobs` policy (`skip` then `proceed`) on
/// the simulated backend.
#[test]
fn real_material_with_terminal_failure_honours_failed_jobs_policy() {
    let scratch = Scratch::new("real-audio-and-failure");
    write_tone_wav(&scratch.inbox.join("tone.wav"));
    garbage_video(&scratch.inbox.join("broken.mp4"));
    scratch.operation(json!({
        "action": "configure",
        "power": "shutdown",
        "countdown_seconds": 0,
        "failed_jobs": "skip",
        "backend": "simulated",
    }));

    let skipped = scratch.watch_run(json!({"max_attempts": 1}));
    assert_eq!(skipped["counts"]["completed"], 1, "run: {skipped}");
    assert_eq!(skipped["counts"]["failed"], 1, "run: {skipped}");
    assert!(
        fs::metadata(scratch.out.join("tone.m4a"))
            .map(|m| m.len() > 1_000)
            .unwrap_or(false),
        "the valid audio must still convert even when a sibling file fails"
    );
    assert_eq!(skipped["completion"]["outcome"], "skipped_failed_jobs");
    assert_eq!(skipped["completion"]["failed"], 1);

    // Switching to `proceed` issues the simulated shutdown with both counts recorded.
    scratch.operation(json!({"action": "configure", "failed_jobs": "proceed"}));
    let issued = scratch.watch_run(json!({"max_attempts": 1}));
    assert_eq!(issued["completion"]["outcome"], "issued");
    assert_eq!(issued["completion"]["power"], "shutdown");
    assert_eq!(issued["completion"]["backend"], "simulated");

    let status = scratch.operation(json!({"action": "status"}));
    let receipts = status["receipts"].as_array().expect("the receipts report");
    assert_eq!(receipts.len(), 2);
    assert_eq!(receipts[0]["receipt"], "issued");
    assert_eq!(receipts[0]["power"], "shutdown");
    assert_eq!(receipts[0]["counts"]["completed"], 1);
    assert_eq!(receipts[0]["counts"]["failed"], 1);
    assert_eq!(receipts[1]["receipt"], "skipped_failed_jobs");
    assert_eq!(receipts[1]["counts"]["completed"], 1);
    assert_eq!(receipts[1]["counts"]["failed"], 1);
}

/// The served RPC surface publishes the declared schema and answers the same
/// requests the command line does, from the same saved policy.
#[test]
fn the_served_rpc_surface_answers_like_the_command_line() {
    let scratch = Scratch::new("served-rpc");
    let server = Server::start(&scratch.data);
    let catalog = server.handshake();

    let tool = catalog["tools"]
        .as_array()
        .expect("the tool catalog")
        .iter()
        .find(|entry| entry["name"] == OPERATION)
        .unwrap_or_else(|| panic!("{OPERATION} is published as a tool: {catalog}"))
        .clone();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(
        schema["properties"]["power"]["enum"],
        json!(["none", "sleep", "shutdown"])
    );
    assert_eq!(
        schema["properties"]["failed_jobs"]["enum"],
        json!(["skip", "proceed"])
    );
    assert_eq!(
        schema["properties"]["backend"]["enum"],
        json!(["os", "simulated"])
    );
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["status", "configure", "start", "cancel"])
    );
    assert_eq!(
        schema["properties"]["countdown_seconds"]["type"],
        json!("integer")
    );
    assert_eq!(schema["properties"]["offset"]["type"], json!("integer"));
    assert_eq!(schema["properties"]["limit"]["type"], json!("integer"));
    assert_eq!(schema["oneOf"][1]["required"], json!(["input"]));

    let configured = server.call(
        OPERATION,
        json!({
            "action": "configure",
            "power": "sleep",
            "countdown_seconds": 0,
            "failed_jobs": "proceed",
            "backend": "simulated",
        }),
    );
    assert_eq!(configured["action"], "configure");
    assert_eq!(configured["policy"]["power"], "sleep");

    let status = server.call(OPERATION, json!({"action": "status"}));
    assert_eq!(status["policy"]["power"], "sleep");
    assert_eq!(status["policy"]["backend"], "simulated");

    let started = server.call(OPERATION, json!({"action": "start"}));
    assert_eq!(started["outcome"], "issued");
    assert_eq!(started["backend"], "simulated");

    // The finished countdown leaves nothing pending, so cancel refuses.
    let message = server.fails(OPERATION, json!({"action": "cancel"}));
    assert!(
        message.contains("pending"),
        "the served refusal must name the missing notice: {message}"
    );

    let message = server.fails(OPERATION, json!({"action": "configure", "power": "hover"}));
    assert!(
        message.contains("hover"),
        "the served refusal must name the offending power: {message}"
    );

    let message = server.fails(OPERATION, json!({"action": "status", "bogus_field": 1}));
    assert!(
        message.contains("bogus_field"),
        "the served refusal must name the unknown field: {message}"
    );

    let paged = server.call(
        OPERATION,
        json!({"action": "status", "offset": 0, "limit": 1}),
    );
    assert_eq!(paged["receipts"].as_array().unwrap().len(), 1);
    assert_eq!(paged["offset"], 0);
    assert_eq!(paged["limit"], 1);
    assert_eq!(paged["has_more"], false);
}

/// F1 regression: when `receipts.jsonl` cannot be opened or appended (here
/// blocked by a directory at the receipt path), real media conversion and the
/// completion outcome are preserved and returned alongside a scoped
/// `receipt_error` on both the `issued` and `skipped_failed_jobs` paths.
#[test]
fn receipt_write_failure_preserves_real_conversion_and_completion_results() {
    let scratch = Scratch::new("receipt-write-failure");
    write_tone_wav(&scratch.inbox.join("tone.wav"));
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));

    // Block `queue-completion/receipts.jsonl` by creating it as a directory.
    fs::create_dir_all(scratch.store_dir().join("receipts.jsonl")).unwrap();

    let response = scratch.watch_run(json!({}));
    assert_eq!(response["counts"]["completed"], 1, "run: {response}");
    assert_eq!(response["counts"]["failed"], 0, "run: {response}");
    let delivered = scratch.out.join("tone.m4a");
    assert!(
        fs::metadata(&delivered)
            .map(|m| m.len() > 1_000)
            .unwrap_or(false),
        "real audio conversion output must exist"
    );
    let (probed_ok, probed_out, probed_err) =
        scratch.run_raw(&["--probe", &delivered.display().to_string()]);
    assert!(
        probed_ok,
        "--probe must accept converted output: {probed_err} {probed_out}"
    );

    let completion = response
        .get("completion")
        .unwrap_or_else(|| panic!("completion result must be preserved: {response}"));
    assert_eq!(completion["outcome"], "issued", "completion: {completion}");
    assert_eq!(completion["power"], "sleep", "completion: {completion}");
    assert_eq!(
        completion["backend"], "simulated",
        "completion: {completion}"
    );
    assert!(
        completion["receipt_error"]
            .as_str()
            .is_some_and(|msg| msg.contains("receipts.jsonl")),
        "scoped receipt_error must report the receipt open failure: {completion}"
    );

    // Terminal failure branch (`skipped_failed_jobs`) must also preserve both
    // the queue counts and the skipped completion outcome with `receipt_error`.
    garbage_video(&scratch.inbox.join("broken.mp4"));
    scratch.operation(json!({"action": "configure", "failed_jobs": "skip"}));
    let skipped = scratch.watch_run(json!({"max_attempts": 1}));
    assert_eq!(skipped["counts"]["completed"], 1, "run: {skipped}");
    assert_eq!(skipped["counts"]["failed"], 1, "run: {skipped}");
    assert_eq!(
        skipped["completion"]["outcome"], "skipped_failed_jobs",
        "completion: {}",
        skipped["completion"]
    );
    assert_eq!(skipped["completion"]["failed"], 1);
    assert!(
        skipped["completion"]["receipt_error"]
            .as_str()
            .is_some_and(|msg| msg.contains("receipts.jsonl")),
        "scoped receipt_error must be present on skipped_failed_jobs: {}",
        skipped["completion"]
    );

    // Status still reports the truthful saved policy and pending state with a
    // scoped receipt error instead of hiding them.
    let status = scratch.operation(json!({"action": "status"}));
    assert_eq!(status["policy"]["power"], "sleep");
    assert_eq!(status["policy"]["failed_jobs"], "skip");
    assert!(status["pending"].is_null());
    assert!(status["receipt_error"].as_str().is_some());
}

/// F2 regression: receipt history streams and paginates newest-first without
/// deleting receipts, enforces the active Standard-mode R16 memory ceiling
/// across CLI invocations, and lifts the software ceiling in YOLO mode.
#[test]
fn status_streams_paginates_and_enforces_standard_memory_ceiling() {
    let scratch = Scratch::new("stream-paginate-r16");
    scratch.operation(json!({
        "action": "configure",
        "power": "sleep",
        "countdown_seconds": 0,
        "failed_jobs": "proceed",
        "backend": "simulated",
    }));

    // Seed 120 durable receipt records, then run a real `start` so `next_id`
    // streams the log and issues id 121.
    fs::create_dir_all(scratch.store_dir()).unwrap();
    let receipts_path = scratch.store_dir().join("receipts.jsonl");
    let mut seeded = String::new();
    for id in 1..=120u64 {
        let entry = json!({
            "receipt": "issued",
            "id": id,
            "power": "sleep",
            "backend": "simulated",
            "by": "owner",
            "at_ms": 1_700_000_000_000u64 + id,
            "counts": {"completed": 1, "failed": 0, "queued": 0, "running": 0, "cancelled": 0},
        });
        seeded.push_str(&entry.to_string());
        seeded.push('\n');
    }
    fs::write(&receipts_path, &seeded).unwrap();

    let started = scratch.operation(json!({"action": "start"}));
    assert_eq!(started["outcome"], "issued");
    assert_eq!(started["id"], 121);

    // Explicit offset/limit pagination retrieves all 121 receipts newest-first.
    let mut explicit_ids = Vec::new();
    let mut offset = 0u64;
    loop {
        let page = scratch.operation(json!({"action": "status", "offset": offset, "limit": 30}));
        assert_eq!(page["offset"], offset);
        assert_eq!(page["limit"], 30);
        assert_eq!(page["memory_limited"], false);
        let items = page["receipts"].as_array().unwrap();
        assert_eq!(page["returned"], items.len());
        for item in items {
            explicit_ids.push(item["id"].as_u64().unwrap());
        }
        if page["has_more"] == json!(true) {
            offset = page["next_offset"].as_u64().unwrap();
        } else {
            assert!(page["next_offset"].is_null());
            break;
        }
    }
    let expected: Vec<u64> = (1..=121).rev().collect();
    assert_eq!(explicit_ids, expected);

    // Enforce a tight Standard-mode R16 memory ceiling (8,192 bytes) through
    // the product's settings registry and paginate with no `limit` field.
    let (ok, _, err) = scratch.run_raw(&["--settings-set", "memory_budget.mode", "standard"]);
    assert!(ok, "set standard mode: {err}");
    let (ok, _, err) = scratch.run_raw(&["--settings-set", "memory_budget.ceiling_bytes", "8192"]);
    assert!(ok, "set ceiling_bytes: {err}");

    let mut budgeted_ids = Vec::new();
    let mut offset = 0u64;
    let mut pages = 0usize;
    loop {
        let page = scratch.operation(json!({"action": "status", "offset": offset}));
        assert!(
            page.get("receipt_error").is_none(),
            "memory-bounded pagination must succeed cleanly: {page}"
        );
        let items = page["receipts"].as_array().unwrap();
        assert!(
            !items.is_empty(),
            "every page must make forward progress: {page}"
        );
        if pages == 0 {
            assert_eq!(
                page["memory_limited"], true,
                "first page must respect 8 KiB ceiling: {page}"
            );
            assert_eq!(page["has_more"], true);
            assert!(
                items.len() < 121,
                "first page must be bounded under 8 KiB, got {}",
                items.len()
            );
        }
        pages += 1;
        for item in items {
            budgeted_ids.push(item["id"].as_u64().unwrap());
        }
        if page["has_more"] == json!(true) {
            offset = page["next_offset"].as_u64().unwrap();
        } else {
            assert!(page["next_offset"].is_null());
            break;
        }
    }
    assert!(
        pages > 1,
        "expected multiple memory-bounded pages, got {pages}"
    );
    assert_eq!(budgeted_ids, expected);

    // YOLO mode lifts software memory ceiling caps and returns all 121 in one page.
    let (ok, _, err) = scratch.run_raw(&["--settings-set", "memory_budget.mode", "yolo"]);
    assert!(ok, "set yolo mode: {err}");
    let yolo = scratch.operation(json!({"action": "status"}));
    assert_eq!(yolo["memory_limited"], false);
    assert_eq!(yolo["has_more"], false);
    assert_eq!(yolo["receipts"].as_array().unwrap().len(), 121);

    // Every receipt remains intact on disk.
    let on_disk = fs::read_to_string(&receipts_path).unwrap();
    assert_eq!(on_disk.lines().count(), 121);
}
