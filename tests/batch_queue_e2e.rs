//! End-to-end ownership of the persistent batch queue through the CLI and the
//! `--serve` RPC surface, with real audio and video jobs and the Dazzle
//! operations widget.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace(name: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    let sequence = SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "target/batch-queue-e2e/{name}-{stamp}-{sequence}"
    ));
    fs::create_dir_all(&path).expect("the scratch directory is created");
    path
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        Self(workspace(name))
    }
    fn data(&self) -> PathBuf {
        self.0.join("data")
    }
    fn work(&self) -> PathBuf {
        self.0.join("work")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> Output {
    Command::new(binary())
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the binary runs")
}

fn cli_json(data: &Path, args: &[String]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

fn cli_error(data: &Path, args: &[String]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "command {args:?} unexpectedly succeeded: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn operation(data: &Path, value: Value) -> Value {
    let flag = "--batch-queue".to_owned();
    let body = value.to_string();
    cli_json(data, &[flag, body])
}

fn operation_error(data: &Path, value: Value) -> String {
    let flag = "--batch-queue".to_owned();
    let body = value.to_string();
    cli_error(data, &[flag, body])
}

fn actions(data: &Path, action: &str, body: Value) -> Value {
    let mut map = body.as_object().cloned().unwrap_or_default();
    map.insert("action".into(), json!(action));
    operation(data, Value::Object(map))
}

fn write_wav(path: &Path, frames: usize, sample_rate: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity(frames * 2);
    for index in 0..frames {
        let sample = ((index % 400) as i32 - 200) * 80;
        data.extend_from_slice(&(sample as i16).to_le_bytes());
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);
    fs::write(path, &bytes).expect("the wave fixture is written");
    bytes
}

fn job_ids(snapshot: &Value) -> Vec<String> {
    snapshot["jobs"]
        .as_array()
        .expect("jobs is an array")
        .iter()
        .map(|job| job["id"].as_str().expect("a job id").to_owned())
        .collect()
}

fn job<'a>(snapshot: &'a Value, id: &str) -> &'a Value {
    snapshot["jobs"]
        .as_array()
        .expect("jobs is an array")
        .iter()
        .find(|job| job["id"] == id)
        .unwrap_or_else(|| panic!("job {id} is present in {snapshot}"))
}

fn set_setting(data: &Path, pair: &str) {
    let flag = "--settings-set".to_owned();
    let value = cli_json(data, &[flag, pair.to_owned()]);
    assert!(value.get("key").is_some(), "settings reply: {value}");
}

fn setting_value(data: &Path, key: &str) -> Value {
    let flag = "--settings-get".to_owned();
    cli_json(data, &[flag, key.to_owned()])["value"].clone()
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut address = String::new();
        BufReader::new(child.stdout.take().expect("the server prints its address"))
            .read_line(&mut address)
            .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key")).expect("the harness key exists");
        Self { child, port, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply");
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        assert_eq!(result["isError"], false, "RPC operation failed: {result}");
        result["structuredContent"].clone()
    }

    fn refused(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        assert_eq!(result["isError"], true, "RPC operation was not refused: {result}");
        result
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_queue_lifecycle_runs_real_audio_jobs_and_persists() {
    let scratch = Scratch::new("cli-audio");
    let data = scratch.data();
    fs::create_dir_all(&data).unwrap();
    let work = scratch.work();
    fs::create_dir_all(&work).unwrap();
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
    assert_eq!(order, vec![id_a.clone(), id_c.clone(), id_b.clone(), id_fail.clone()]);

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
    fs::create_dir_all(&data).unwrap();
    let work = scratch.work();
    fs::create_dir_all(&work).unwrap();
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
    fs::create_dir_all(&data).unwrap();
    let work = scratch.work();
    fs::create_dir_all(&work).unwrap();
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
    fs::create_dir_all(&data).unwrap();
    let work = scratch.work();
    fs::create_dir_all(&work).unwrap();
    let source = work.join("input.wav");
    write_wav(&source, 4800, 48_000);

    set_setting(&data, "batch_queue.max_concurrent_jobs=2");
    set_setting(&data, "batch_queue.retry_limit=4");
    set_setting(&data, "batch_queue.retry_backoff_ms=20");
    set_setting(&data, "batch_queue.auto_start=false");
    set_setting(&data, "batch_queue.stop_on_error=false");
    assert_eq!(setting_value(&data, "batch_queue.max_concurrent_jobs"), 2);
    assert_eq!(setting_value(&data, "batch_queue.retry_limit"), 4);
    assert_eq!(setting_value(&data, "batch_queue.retry_backoff_ms"), 20);
    assert_eq!(setting_value(&data, "batch_queue.auto_start"), false);
    assert_eq!(setting_value(&data, "batch_queue.stop_on_error"), false);

    let flag = "--settings-set".to_owned();
    let refused = cli_error(&data, &[flag.clone(), "batch_queue.max_concurrent_jobs=0".to_owned()]);
    assert!(refused.contains("larger than zero"), "{refused}");
    let refused = cli_error(&data, &[flag.clone(), "batch_queue.retry_limit=0".to_owned()]);
    assert!(refused.contains("larger than zero"), "{refused}");
    let refused = cli_error(&data, &[flag.clone(), "batch_queue.retry_backoff_ms=-1".to_owned()]);
    assert!(refused.contains("below zero"), "{refused}");
    let refused = cli_error(&data, &[flag, "batch_queue.auto_start=maybe".to_owned()]);
    assert!(!refused.is_empty());

    let listed = actions(&data, "list", json!({}));
    assert_eq!(listed["policy"]["max_concurrent_jobs"], 2);
    assert_eq!(listed["policy"]["retry_limit"], 4);
    assert_eq!(listed["policy"]["retry_backoff_ms"], 20);
    assert_eq!(listed["policy"]["auto_start"], false);
    assert_eq!(listed["policy"]["stop_on_error"], false);

    // Request fields outrank the saved settings.
    let overridden = actions(&data, "list", json!({"retry_limit": 7, "max_concurrent_jobs": 3}));
    assert_eq!(overridden["policy"]["retry_limit"], 7);
    assert_eq!(overridden["policy"]["max_concurrent_jobs"], 3);

    // The descriptor inventory includes every batch_queue key.
    let flag = "--settings-describe".to_owned();
    let described = cli_json(&data, &[flag]);
    let keys: Vec<String> = described
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| row["key"].as_str().map(str::to_owned))
        .collect();
    for key in [
        "batch_queue.max_concurrent_jobs",
        "batch_queue.retry_limit",
        "batch_queue.retry_backoff_ms",
        "batch_queue.auto_start",
        "batch_queue.stop_on_error",
    ] {
        assert!(keys.iter().any(|candidate| candidate == key), "{key}");
    }

    // stop_on_error from the saved settings halts the wave after the first
    // failure; the request override runs the rest.
    set_setting(&data, "batch_queue.max_concurrent_jobs=1");
    set_setting(&data, "batch_queue.stop_on_error=true");
    let good_source = work.join("good.wav");
    let good_output = work.join("good-out.wav");
    let failing_source = work.join("failing.wav");
    let failing_output = work.join("failing-out.wav");
    write_wav(&good_source, 4800, 48_000);
    write_wav(&failing_source, 4800, 48_000);
    let enqueued = actions(
        &data,
        "enqueue",
        json!({
            "jobs": [
                {"source": failing_source, "output": failing_output, "preset": "audio", "priority": 10, "retry_limit": 1},
                {"source": good_source, "output": good_output, "preset": "audio", "priority": 1}
            ]
        }),
    );
    let failing_id = enqueued["enqueued_ids"][0].as_str().unwrap().to_owned();
    let good_id = enqueued["enqueued_ids"][1].as_str().unwrap().to_owned();
    fs::create_dir_all(&failing_output).unwrap();
    let stopped = actions(&data, "drain", json!({}));
    assert_eq!(stopped["executed"], 1);
    assert_eq!(stopped["failed"], 1);
    assert_eq!(stopped["stopped"], "stopped_on_error");
    assert_eq!(job(&stopped, &failing_id)["state"], "failed");
    assert_eq!(job(&stopped, &good_id)["state"], "queued");
    assert!(!good_output.exists());

    fs::remove_dir(&failing_output).unwrap();
    actions(&data, "retry", json!({"id": failing_id}));
    let drained = actions(&data, "drain", json!({"stop_on_error": false}));
    assert_eq!(drained["executed"], 2, "{drained}");
    assert_eq!(drained["completed"], 2, "{drained}");
    assert_eq!(drained["failed"], 0, "{drained}");
    assert_eq!(drained["stopped"], "idle");
    assert!(good_output.is_file());
    assert!(failing_output.is_file());

    // auto_start executes jobs as part of the enqueue call itself.
    let auto_source = work.join("auto.wav");
    let auto_output = work.join("auto-out.wav");
    write_wav(&auto_source, 2400, 48_000);
    set_setting(&data, "batch_queue.auto_start=true");
    let started = actions(
        &data,
        "enqueue",
        json!({"source": auto_source, "output": auto_output, "preset": "audio"}),
    );
    assert_eq!(started["executed"], 1);
    assert_eq!(started["completed"], 1);
    assert_eq!(started["job"]["state"], "done");
    assert!(auto_output.is_file());
    let listed = actions(&data, "list", json!({}));
    assert_eq!(listed["policy"]["auto_start"], true);
    assert_eq!(listed["counts"]["done"], 3);
}

#[test]
fn serve_rpc_and_cli_share_one_batch_queue_checkpoint() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    let work = scratch.work();
    fs::create_dir_all(&work).unwrap();
    let serve = Serve::start(&data);

    let tools = serve.rpc("tools/list", json!({}));
    assert!(
        tools.to_string().contains("\"batch_queue\""),
        "tools/list lacks batch_queue: {tools}"
    );

    let source_a = work.join("rpc-a.wav");
    let source_b = work.join("rpc-b.wav");
    let out_a = work.join("rpc-a-out.wav");
    let out_b = work.join("rpc-b-out.wav");
    write_wav(&source_a, 4800, 48_000);
    write_wav(&source_b, 4800, 48_000);

    let enqueued = serve.structured(
        "batch_queue",
        json!({
            "action": "enqueue",
            "jobs": [
                {"source": source_a, "output": out_a, "preset": "audio", "title": "Rpc A", "priority": 1},
                {"source": source_b, "output": out_b, "preset": "audio", "title": "Rpc B", "priority": 2}
            ]
        }),
    );
    assert_eq!(enqueued["enqueued"], 2);
    let id_a = enqueued["enqueued_ids"][0].as_str().unwrap().to_owned();
    let id_b = enqueued["enqueued_ids"][1].as_str().unwrap().to_owned();

    let listed = serve.structured("batch_queue", json!({"action": "list"}));
    assert_eq!(listed["counts"]["queued"], 2);
    assert_eq!(job_ids(&listed), vec![id_b.clone(), id_a.clone()]);

    let reordered = serve.structured(
        "batch_queue",
        json!({"action": "reorder", "order": [id_a.clone(), id_b.clone()]}),
    );
    assert_eq!(job_ids(&reordered), vec![id_a.clone(), id_b.clone()]);

    let paused = serve.structured("batch_queue", json!({"action": "pause"}));
    assert_eq!(paused["paused"], true);
    let held = serve.structured("batch_queue", json!({"action": "pause", "id": id_b.clone()}));
    assert_eq!(job(&held, &id_b)["state"], "held");
    let resumed = serve.structured("batch_queue", json!({"action": "resume"}));
    assert_eq!(resumed["paused"], false);
    let released = serve.structured("batch_queue", json!({"action": "resume", "id": id_b.clone()}));
    assert_eq!(job(&released, &id_b)["state"], "queued");

    let cancelled = serve.structured("batch_queue", json!({"action": "cancel", "id": id_b.clone()}));
    assert_eq!(job(&cancelled, &id_b)["state"], "cancelled");
    let retried = serve.structured("batch_queue", json!({"action": "retry", "id": id_b.clone()}));
    assert_eq!(job(&retried, &id_b)["state"], "queued");

    let drained = serve.structured("batch_queue", json!({"action": "drain"}));
    assert_eq!(drained["executed"], 2, "{drained}");
    assert_eq!(drained["completed"], 2, "{drained}");
    assert_eq!(drained["failed"], 0, "{drained}");
    assert!(out_a.is_file());
    assert!(out_b.is_file());
    assert!(disc_library::audio_mastering::read_wave(&out_a).unwrap().frames() > 0);
    assert!(disc_library::audio_mastering::read_wave(&out_b).unwrap().frames() > 0);

    // Honest RPC errors for invalid actions and identifiers.
    let refused = serve.refused("batch_queue", json!({"action": "explode"}));
    assert!(refused.to_string().contains("Unknown batch queue action"), "{refused}");
    let refused = serve.refused("batch_queue", json!({"action": "cancel", "id": "missing"}));
    assert!(refused.to_string().contains("No batch item"), "{refused}");

    // The CLI reads the exact checkpoint the server wrote.
    let listed = cli_json(
        &data,
        &["--batch-queue".to_owned(), r#"{"action":"list"}"#.to_owned()],
    );
    assert_eq!(listed["counts"]["done"], 2);
    assert_eq!(job_ids(&listed).len(), 2);

    // And the server sees state the CLI then mutates.
    let cleared = cli_json(
        &data,
        &["--batch-queue".to_owned(), r#"{"action":"clear_completed"}"#.to_owned()],
    );
    assert_eq!(cleared["removed"], 2);
    let listed = serve.structured("batch_queue", json!({"action": "list"}));
    assert_eq!(listed["counts"]["total"], 0);
    drop(serve);

    // State persists after the server stops and a new CLI process opens it.
    let persisted = actions(&data, "list", json!({}));
    assert_eq!(persisted["counts"]["total"], 0);
    assert_eq!(persisted["checkpoint"], data.join("batch-queue.json").display().to_string());
}

fn canonical_widget_digest(document: &Value) -> String {
    let mut copy = document.clone();
    copy.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&copy).expect("the document serialises");
    let digest = Sha256::digest(canonical.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    format!("sha256:{hex}")
}

#[test]
fn operations_widget_carries_only_the_base_controls_plus_batch_queue() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = fs::read_to_string(root.join("design/widgets/widget.disc-library.operations.dzv3"))
        .expect("the operations widget exists");
    let document: Value = serde_json::from_str(&text).expect("the widget is JSON");
    let controls = document["controls"].as_object().expect("controls map");
    let mut keys: Vec<&str> = controls.keys().map(String::as_str).collect();
    keys.sort_unstable();
    let base = [
        "audio_gain",
        "audio_mute",
        "audio_restoration",
        "capture_playbooks",
        "capture_start",
        "capture_stop",
        "capture_studio_widgets",
        "disc_identify",
        "drive_health",
        "drive_watch",
        "dvd_nav",
        "hotkey_macros",
        "interchange_atoms",
        "keyframe_motion",
        "media_organizer",
        "mixer_widgets",
        "motion_graphics",
        "multicam_sync",
        "proxy_smartrender",
        "render_queue",
        "replay_save",
        "scene_new",
        "scene_switch",
        "scene_transitions",
        "source_switch",
        "studio_audio_mixer",
        "studio_status",
        "time_remap",
        "timeline_edl",
        "transport_srt",
        "video_filters",
    ];
    let mut expected: Vec<&str> = base.to_vec();
    expected.push("batch_queue");
    expected.sort_unstable();
    assert_eq!(keys, expected);

    let control = &controls["batch_queue"];
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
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
        assert!(actions.contains(&action), "{action} is missing from {actions:?}");
    }
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for field in [
        "source:path",
        "output:path",
        "preset:choice:video|audio",
        "retry_limit:uint",
        "retry_backoff_ms:uint",
    ] {
        assert!(fields.contains(&field), "{field} is missing from {fields:?}");
    }

    let stored = document["content_digest"].as_str().expect("a content digest");
    assert_eq!(stored, canonical_widget_digest(&document));

    // The Dazzle operations tab wires batch_queue actions and response rows.
    let tab = fs::read_to_string(root.join("src/ui_operation_tab.rs")).unwrap();
    assert!(tab.contains("\"batch_queue\""));
    let registry = fs::read_to_string(root.join("src/settings_registry.rs")).unwrap();
    assert!(registry.contains("\"batch_queue\""));
    assert!(registry.contains("batch_queue.max_concurrent_jobs"));
}
