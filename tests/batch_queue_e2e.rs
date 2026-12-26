//! End-to-end ownership of the persistent batch queue through the CLI and the
//! `--serve` RPC surface, with real audio and video jobs and the Dazzle
//! operations widget.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("batch-queue-e2e-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }

    fn work(&self) -> PathBuf {
        let work = self.0.join("work");
        fs::create_dir_all(&work).expect("the work folder is created");
        work
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in [
        "DISC_LIBRARY_MEMORY_BUDGET_MODE",
        "DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES",
        "DISC_LIBRARY_MEMORY_BUDGET_RESERVE_BYTES",
    ] {
        command.env_remove(name);
    }
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_json(data: &Path, args: &[String]) -> Value {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = run_cli(data, &refs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_error(data: &Path, args: &[String]) -> String {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = run_cli(data, &refs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stderr).expect("the error answer is UTF-8");
    assert!(
        !text.trim().is_empty(),
        "the failing command {args:?} reports on stderr"
    );
    text
}

/// One batch queue action through the documented CLI flag. The object form
/// carries the action inside the JSON, exactly as the MCP surface does.
fn actions(data: &Path, action: &str, fields: Value) -> Value {
    let mut object = fields;
    if let Value::Object(map) = &mut object {
        map.insert("action".into(), json!(action));
    }
    cli_json(data, &["--batch-queue".to_owned(), object.to_string()])
}

fn operation_error(data: &Path, fields: Value) -> String {
    cli_error(data, &["--batch-queue".to_owned(), fields.to_string()])
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_json(data, &["--settings-set".to_owned(), pair.to_owned()])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_json(data, &["--settings-get".to_owned(), key.to_owned()])
}

/// A real 16 bit PCM mono wave the audio execution path can master.
fn write_wav(path: &Path, samples: u32, rate: u32) {
    let bytes = samples * 2;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVE");
    data.extend_from_slice(b"fmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for index in 0..samples {
        let sample = ((index as i32 % 64) * 320) as i16;
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the wave is written");
}

fn job<'a>(response: &'a Value, id: &str) -> &'a Value {
    response["jobs"]
        .as_array()
        .and_then(|jobs| {
            jobs.iter()
                .find(|job| job["id"].as_str() == Some(id))
        })
        .unwrap_or_else(|| panic!("job {id} is present in {response}"))
}

fn job_ids(response: &Value) -> Vec<String> {
    response["jobs"]
        .as_array()
        .expect("jobs array")
        .iter()
        .map(|job| job["id"].as_str().expect("string id").to_owned())
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The saved settings file that opens the MCP door: `mcp` is true at line
/// index 9 of the 16 line queue format.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .or_else(|_| fs::read_to_string(data.join("harness-v2.key")))
            .expect("the bearer key exists once the server starts");
        Server { port, key: key.trim().to_string(), child }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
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

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_queue_lifecycle_runs_real_audio_jobs_and_persists() {
    let scratch = Scratch::new("cli-lifecycle");
    let data = scratch.data();
    let work = scratch.work();
    let source_a = work.join("alpha.wav");
    let source_b = work.join("bravo.wav");
    let source_c = work.join("charlie.wav");
    let source_fail = work.join("delta.wav");
    write_wav(&source_a, 4800, 48_000);
    write_wav(&source_b, 4800, 44_100);
    write_wav(&source_c, 4800, 48_000);
    write_wav(&source_fail, 4800, 48_000);
    let out_a = work.join("out-alpha.wav");
    let out_b = work.join("out-bravo.wav");
    let out_c = work.join("out-charlie.wav");
    let out_fail = work.join("out-delta.wav");

    let first = actions(
        &data,
        "enqueue",
        json!({
            "source": source_a,
            "output": out_a,
            "preset": "audio",
            "title": "Alpha",
            "priority": 1,
            "retry_limit": 2,
            "retry_backoff_ms": 15,
        }),
    );
    let id_a = first["id"].as_str().expect("an id").to_owned();
    assert_eq!(first["enqueued"], 1);
    assert_eq!(first["counts"]["queued"], 1);

    let batch = actions(
        &data,
        "enqueue",
        json!({
            "jobs": [
                {"source": source_b, "output": out_b, "preset": "audio", "title": "Bravo", "priority": 5},
                {"source": source_c, "output": out_c, "preset": "audio", "title": "Charlie", "priority": 2},
                {"source": source_fail, "output": out_fail, "preset": "audio", "title": "Delta", "priority": 9, "retry_limit": 1, "retry_backoff_ms": 5}
            ]
        }),
    );
    let ids = batch["enqueued_ids"].as_array().expect("ids array");
    assert_eq!(ids.len(), 3);
    let id_b = ids[0].as_str().unwrap().to_owned();
    let id_c = ids[1].as_str().unwrap().to_owned();
    let id_fail = ids[2].as_str().unwrap().to_owned();
    assert_eq!(batch["counts"]["queued"], 4);
    assert_eq!(batch["policy"]["retry_limit"], 3);
    assert_eq!(batch["policy"]["max_concurrent_jobs"], 1);
    assert!(data.join("batch-queue.json").is_file());

    let listed = actions(&data, "list", json!({}));
    let order = job_ids(&listed);
    assert_eq!(order.len(), 4);
    assert_eq!(order[0], id_fail, "highest priority dispatches first");
    assert_eq!(order[1], id_b);
    assert_eq!(order[2], id_c);
    assert_eq!(order[3], id_a);
    assert_eq!(job(&listed, &id_fail)["retry_limit"], 1);
    assert_eq!(job(&listed, &id_a)["retry_limit"], 2);
    assert_eq!(job(&listed, &id_a)["retry_backoff_ms"], 15);

    let status = actions(&data, "status", json!({"job_id": id_a}));
    assert_eq!(status["item"]["id"], id_a);
    assert_eq!(status["item"]["state"], "queued");
    assert_eq!(status["item"]["preset"], "audio");

    // Reorder explicitly and observe the new dispatch order in a fresh process.
    let reordered = actions(
        &data,
        "reorder",
        json!({"order": [id_a, id_c, id_b, id_fail]}),
    );
    let order = job_ids(&reordered);
    assert_eq!(
        order,
        vec![id_a.clone(), id_c.clone(), id_b.clone(), id_fail.clone()]
    );

    // Queue-level pause survives a restart, and item hold/release transitions.
    let paused = actions(&data, "pause", json!({}));
    assert_eq!(paused["paused"], true);
    assert_eq!(paused["state"], "paused");
    let fresh = actions(&data, "list", json!({}));
    assert_eq!(fresh["paused"], true);
    let resumed = actions(&data, "resume", json!({}));
    assert_eq!(resumed["paused"], false);
    let held = actions(&data, "pause", json!({"id": id_b}));
    assert_eq!(job(&held, &id_b)["state"], "held");
    assert_eq!(held["counts"]["held"], 1);
    let released = actions(&data, "resume", json!({"job_id": id_b}));
    assert_eq!(job(&released, &id_b)["state"], "queued");

    // Cancel, retry a cancelled job, and refuse honest invalid transitions.
    let cancelled = actions(&data, "cancel", json!({"id": id_c}));
    assert_eq!(job(&cancelled, &id_c)["state"], "cancelled");
    assert_eq!(cancelled["counts"]["cancelled"], 1);
    let retried = actions(&data, "retry", json!({"job_id": id_c}));
    assert_eq!(job(&retried, &id_c)["state"], "queued");
    assert_eq!(retried["counts"]["queued"], 4);
    assert!(operation_error(&data, json!({"action": "cancel", "id": "missing-id"}))
        .contains("missing-id"));

    // Delta fails when the output path becomes a directory: its per-job
    // retry_limit of one attempt lands it in Failed with a real error.
    fs::create_dir_all(&out_fail).unwrap();
    let drained = actions(&data, "drain", json!({}));
    assert_eq!(drained["executed"], 4);
    assert_eq!(drained["completed"], 3);
    assert_eq!(drained["failed"], 1);
    assert_eq!(job(&drained, &id_fail)["state"], "failed");
    assert!(job(&drained, &id_fail)["error"]
        .as_str()
        .unwrap()
        .contains("Cannot land audio output"));
    assert_eq!(job(&drained, &id_fail)["attempts"], 1);
    assert!(!out_fail.is_file());
    assert!(operation_error(&data, json!({"action": "cancel", "id": id_a}))
        .contains("already completed"));
    assert!(operation_error(&data, json!({"action": "retry", "id": id_a}))
        .contains("not failed"));

    for output in [&out_a, &out_b, &out_c] {
        assert!(output.is_file(), "{} was written", output.display());
        assert!(fs::metadata(output).unwrap().len() > 44);
        let track = disc_library::audio_mastering::read_wave(output)
            .unwrap_or_else(|error| panic!("{} is a real wave: {error}", output.display()));
        assert!(track.frames() > 0);
        assert!(track.channels >= 1);
        assert!(track.sample_rate > 0);
    }

    // Repair the blocking path, retry the failed job, and drain again.
    fs::remove_dir(&out_fail).unwrap();
    let retried = actions(&data, "retry", json!({"id": id_fail}));
    assert_eq!(job(&retried, &id_fail)["state"], "queued");
    assert_eq!(job(&retried, &id_fail)["attempts"], 0);
    let redrained = actions(&data, "drain", json!({}));
    assert_eq!(redrained["executed"], 1);
    assert_eq!(redrained["completed"], 1);
    assert_eq!(redrained["failed"], 0);
    assert_eq!(job(&redrained, &id_fail)["state"], "done");
    let repaired = disc_library::audio_mastering::read_wave(&out_fail).unwrap();
    assert!(repaired.frames() > 0);

    // The finished queue is visible from a new process, then cleared.
    let persisted = actions(&data, "list", json!({}));
    assert_eq!(persisted["counts"]["done"], 4);
    assert_eq!(persisted["counts"]["total"], 4);
    let cleared = actions(&data, "clear_completed", json!({}));
    assert_eq!(cleared["removed"], 4);
    assert_eq!(cleared["counts"]["total"], 0);
    let empty = actions(&data, "list", json!({}));
    assert_eq!(empty["jobs"].as_array().unwrap().len(), 0);
    assert_eq!(empty["state"], "idle");
}

#[test]
fn cli_runs_a_real_video_transcode_and_verifies_the_mp4() {
    let scratch = Scratch::new("cli-video");
    let data = scratch.data();
    let work = scratch.work();
    let source = work.join("clip.m2v");
    let output = work.join("clip.mp4");
    fs::write(
        &source,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 4,
            telecined: false,
            letterboxed: false,
            luma_level: 110,
        }),
    )
    .unwrap();
    let enqueued = actions(
        &data,
        "enqueue",
        json!({
            "source": source,
            "output": output,
            "preset": "video",
            "title": "Clip",
        }),
    );
    let id = enqueued["id"].as_str().unwrap().to_owned();
    assert_eq!(job(&enqueued, &id)["preset"], "video");
    let drained = actions(&data, "drain", json!({}));
    assert_eq!(drained["executed"], 1, "{drained}");
    assert_eq!(drained["completed"], 1, "{drained}");
    assert_eq!(drained["failed"], 0, "{drained}");
    assert_eq!(job(&drained, &id)["state"], "done");
    assert!(output.is_file());
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&output)
        .expect("the batch output is a readable MP4");
    let video = tracks
        .iter()
        .find(|track| track.is_video() && track.codec == "avc1")
        .expect("the output holds H.264 video");
    assert_eq!(video.sizes.len(), 4);
    assert!(video.sizes.iter().all(|size| *size > 0));
}

#[test]
fn cli_rejects_invalid_inputs_honestly() {
    let scratch = Scratch::new("cli-r5");
    let data = scratch.data();
    let work = scratch.work();
    let source = work.join("input.wav");
    write_wav(&source, 2400, 48_000);
    let empty_file = work.join("empty.wav");
    fs::write(&empty_file, b"").unwrap();
    let directory = work.join("folder");
    fs::create_dir_all(&directory).unwrap();
    let output = work.join("out.wav");
    let mismatched = work.join("out.mp4");

    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"action": "enqueue", "source": "", "output": output, "preset": "audio"}),
            "source",
        ),
        (
            json!({"action": "enqueue", "source": work.join("absent.wav"), "output": output, "preset": "audio"}),
            "Invalid source",
        ),
        (
            json!({"action": "enqueue", "source": empty_file, "output": output, "preset": "audio"}),
            "empty",
        ),
        (
            json!({"action": "enqueue", "source": directory, "output": output, "preset": "audio"}),
            "not a regular file",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": source, "preset": "audio"}),
            "must differ from its source",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": mismatched, "preset": "audio"}),
            "requires .wav",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": work.join("out.ogg")}),
            "must end with .mp4",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": output, "preset": "film"}),
            "Unknown batch preset",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": work.join("bad-video.mp4"), "preset": "video"}),
            "video source",
        ),
        (
            json!({"action": "enqueue", "source": source, "output": directory, "preset": "audio"}),
            "directory",
        ),
        (
            json!({"action": "enqueue", "jobs": [], "source": source, "output": output, "preset": "audio"}),
            "at least one job",
        ),
        (json!({"action": "launch"}), "Unknown batch queue action"),
        (json!({"action": "cancel", "id": "nope"}), "No batch item"),
        (json!({"action": "retry", "job_id": "nope"}), "No batch item"),
        (json!({"action": "pause", "id": "nope"}), "No batch item"),
        (json!({"action": "reorder", "order": ["nope"]}), "No batch item"),
        (json!({"action": "reorder", "id": "nope", "index": 0}), "No batch item"),
    ];
    for (input, expected) in cases {
        let error = operation_error(&data, input.clone());
        assert!(
            error.contains(expected),
            "input {input} produced {error:?}, expected {expected:?}"
        );
    }
    // Failed enqueues never create phantom jobs.
    let listed = actions(&data, "list", json!({}));
    assert_eq!(listed["jobs"].as_array().unwrap().len(), 0);
    // The action form of the CLI flag reaches the same operation path.
    let flag = "--batch-queue".to_owned();
    let listed = cli_json(&data, &[flag.clone(), "list".to_owned()]);
    assert_eq!(listed["counts"]["total"], 0);
    let enqueued = cli_json(&data, &[
        flag.clone(),
        "enqueue".to_owned(),
        json!({"source": source, "output": output, "preset": "audio"}).to_string(),
    ]);
    assert_eq!(enqueued["enqueued"], 1);
    // Invalid action names are also refused on the non-zero exit path.
    let error = cli_error(&data, &[flag, "nonsense".to_owned()]);
    assert!(error.contains("Unknown batch queue action"));
}

#[test]
fn settings_registry_drives_batch_queue_at_runtime() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();
    let work = scratch.work();
    let source = work.join("input.wav");
    write_wav(&source, 4800, 48_000);
    let output = work.join("out.wav");

    // The registry describes the five batch queue settings from day one.
    let describe = cli_json(&data, &["--settings-describe".to_owned()]);
    let items = describe.as_array().expect("settings-describe answers an array");
    let keys: Vec<&str> = items
        .iter()
        .filter_map(|item| item["key"].as_str())
        .collect();
    for key in [
        "batch_queue.max_concurrent_jobs",
        "batch_queue.retry_limit",
        "batch_queue.retry_backoff_ms",
        "batch_queue.auto_start",
        "batch_queue.stop_on_error",
    ] {
        assert!(keys.contains(&key), "--settings-describe missing {key}");
    }
    for key in [
        "batch_queue.auto_start",
        "batch_queue.stop_on_error",
    ] {
        let got = settings_get(&data, key);
        assert_eq!(got["value"], json!(false), "{key} starts off");
    }

    // Saved settings drive the next enqueue in a fresh process.
    settings_set(&data, "batch_queue.max_concurrent_jobs=2");
    settings_set(&data, "batch_queue.retry_limit=4");
    settings_set(&data, "batch_queue.retry_backoff_ms=20");
    settings_set(&data, "batch_queue.auto_start=true");
    settings_set(&data, "batch_queue.stop_on_error=true");
    let enqueued = actions(
        &data,
        "enqueue",
        json!({"source": source, "output": output, "preset": "audio"}),
    );
    assert_eq!(enqueued["enqueued"], 1);
    assert_eq!(enqueued["policy"]["max_concurrent_jobs"], 2);
    assert_eq!(enqueued["policy"]["retry_limit"], 4);
    assert_eq!(enqueued["policy"]["retry_backoff_ms"], 20);
    assert_eq!(enqueued["executed"], 1, "auto_start runs the queue");
    assert_eq!(enqueued["completed"], 1);
    assert_eq!(enqueued["failed"], 0);
    assert!(output.is_file());

    // Request fields outrank the saved settings.
    let source_b = work.join("input-b.wav");
    write_wav(&source_b, 4800, 48_000);
    let overridden = actions(
        &data,
        "enqueue",
        json!({
            "source": source_b,
            "output": work.join("out-b.wav"),
            "preset": "audio",
            "retry_limit": 7,
            "max_concurrent_jobs": 3
        }),
    );
    assert_eq!(overridden["policy"]["retry_limit"], 7);
    assert_eq!(overridden["policy"]["max_concurrent_jobs"], 3);
    assert_eq!(overridden["executed"], 1);
    assert_eq!(overridden["completed"], 1);
}

#[test]
fn serve_rpc_and_cli_share_one_batch_queue_checkpoint() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    let work = scratch.work();
    seed_settings(&data);
    let source = work.join("input.wav");
    write_wav(&source, 4800, 48_000);
    let output = work.join("out.wav");

    let server = Server::start(&data);
    let listed = server.rpc("tools/list", json!({}));
    let tools = listed["tools"].as_array().expect("the catalog is an array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "batch_queue")
        .unwrap_or_else(|| panic!("the batch_queue tool is registered: {tools:?}"));
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "the batch queue schema is strict"
    );
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum is declared")
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    for action in [
        "list",
        "enqueue",
        "run",
        "drain",
        "pause",
        "resume",
        "cancel",
        "retry",
        "reorder",
        "clear_completed",
    ] {
        assert!(
            actions.contains(&action),
            "the tool declares {action}: {actions:?}"
        );
    }

    let enqueued = server.call(
        "batch_queue",
        json!({
            "action": "enqueue",
            "source": source,
            "output": output,
            "preset": "audio",
            "title": "Served"
        }),
    );
    assert_eq!(enqueued["enqueued"], 1);
    assert_eq!(enqueued["counts"]["queued"], 1);

    // The CLI process sees the same checkpoint the server wrote.
    let listed_cli = cli_json(&data, &["--batch-queue".to_owned(), "list".to_owned()]);
    assert_eq!(listed_cli["counts"]["total"], 1);
    assert_eq!(
        listed_cli["checkpoint"],
        data.join("batch-queue.json").display().to_string()
    );

    let drained = server.call("batch_queue", json!({"action": "drain"}));
    assert_eq!(drained["executed"], 1);
    assert_eq!(drained["completed"], 1);
    let id = enqueued["id"].as_str().unwrap().to_owned();
    assert_eq!(job(&drained, &id)["state"], "done");
    assert!(output.is_file());

    // A refused call surfaces as a tool error, not a fake success.
    let missing = server.rpc(
        "tools/call",
        json!({"name": "batch_queue", "arguments": {"action": "cancel", "id": "nope"}}),
    );
    assert_eq!(missing["isError"], json!(true));
    assert!(missing["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .contains("No batch item"));
}

#[test]
fn operations_widget_carries_the_master_controls_plus_batch_queue() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("the widget declaration is read");
    let widget: Value = serde_json::from_str(&raw).expect("the widget parses");
    assert_eq!(widget["format"], json!("dazzle.source.v3"));
    assert_eq!(widget["declaration_kind"], json!("widget"));
    assert_eq!(widget["id"], json!("widget.disc-library.operations"));
    let controls = widget["controls"].as_object().expect("controls object");
    assert_eq!(controls.len(), 57, "master's 56 operations controls plus batch_queue");
    let control = &controls["batch_queue"];
    assert_eq!(control["label"], json!("Batch queue"));
    assert_eq!(
        control["actions"],
        json!(["list", "enqueue", "run", "drain", "pause", "resume", "cancel", "retry", "reorder", "clear_completed"])
    );
    assert_eq!(
        control["fields"],
        json!([
            "source:path",
            "output:path",
            "preset:choice:video|audio",
            "title:text",
            "priority:int",
            "retry_limit:uint",
            "retry_backoff_ms:uint",
            "id:uint",
            "job_id:uint",
            "index:uint"
        ])
    );
    for kept in [
        "capture_start",
        "capture_stop",
        "render_queue",
        "transport_srt",
        "dvd_nav",
        "hotkey_macros",
        "capture_playbooks",
        "codec_widgets",
        "hw_encoder_tuning",
        "workload_scheduler",
        "accel_kernels",
        "layout_scaling",
        "network_delivery",
        "memory_budget",
        "library_catalog",
        "recording_pause",
        "crash_safe_recover",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
    ] {
        assert!(
            controls.contains_key(kept),
            "master control {kept} must survive the merge"
        );
    }
    // The declaration self-verifies: the digest covers the whole document.
    let declared = widget["content_digest"]
        .as_str()
        .expect("content_digest");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}
