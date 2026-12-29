//! End-to-end coverage for the self-verifying saved-media workflow. Every
//! scenario drives the real product surface — the CLI operation flag, the
//! saved settings knobs, the conversion save hook and the served RPC
//! endpoint — on real H264/AC3 material. Verification only reads the media;
//! these tests also prove the source and the saved file are never rewritten.

use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------

/// An isolated data directory: every CLI call sees its own settings store and
/// verification queue, exactly like a fresh Studio profile.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("the clock is past the epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-post-save-verification-e2e-{tag}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("the scratch directory is created");
        Self(dir)
    }

    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .expect("the CLI runs");
        assert!(
            out.status.success(),
            "CLI failed\ncommand: {args:?}\nstatus: {:?}\nstdout: {}\nstderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap_or_else(|error| {
            panic!(
                "the CLI result is JSON: {error}\n{}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    fn cli_raw(&self, args: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .expect("the CLI runs")
    }

    fn verify(&self, request: Value) -> Value {
        self.cli(&["--post-save-verification", &request.to_string()])
    }

    fn settings_set(&self, pair: &str) {
        let out = self.cli_raw(&["--settings-set", pair]);
        assert!(
            out.status.success(),
            "the settings write failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// The default review queue lives under the data directory.
    fn verification_queue(&self) -> PathBuf {
        self.0.join("verification")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real H264 video with an optional AC3 commentary track and a chapter
/// table — the material the verification engine measures.
fn movie(path: &Path, chapters: usize, audio: bool, frames: usize) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(64, 48, 30, 1500);
    config.use_cabac = false;
    let mut encoder = RealH264Encoder::with_config(config);
    let spans: Vec<MarkerSpan> = (0..chapters)
        .map(|index| MarkerSpan {
            start_ms: (index as u64) * 40,
            end_ms: (index as u64 + 1) * 40,
            kind: MarkerKind::Chapter,
            label: format!("Chapter {}", index + 1),
        })
        .collect();
    let mut writer = Mp4Writer::create(path, 64, 48, 30, &MediaTags::default(), &spans)
        .expect("the fixture writer starts");
    // The media timescale is the rate numerator: 30000 ticks per second keeps
    // every 1001-tick sample at 33 ms, the true 30 fps picture duration.
    writer
        .set_picture_rate(30000, 1000)
        .expect("the picture rate is set");
    writer.set_video_config(encoder.avcc_record());
    for index in 0..frames {
        let y = vec![if index < frames / 2 { 50 } else { 208 }; 64 * 48];
        let uv = vec![128; 32 * 24];
        let (frame, _) = encoder.encode_yuv420p(&topology, &y, &uv, &uv, index as u64 * 33367, true);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .expect("the video sample is written");
    }
    let durations = vec![1001u32; frames];
    writer.set_video_durations(&durations).expect("the durations are set");
    if audio {
        let track = writer.add_audio(AudioTrackSpec::ac3("Commentary", *b"eng", 48000, 2));
        writer.set_audio_frame_samples(track, 1536);
        let frame = ac3::build_silent_frame(48000, 2, 192).expect("the silent frame builds");
        for _ in 0..4 {
            writer.write_audio_sample(track, &frame).expect("the audio sample is written");
        }
    }
    writer.finish().expect("the fixture is finalized");
}

fn find_check(receipt: &Value, name: &str) -> Value {
    receipt["checks"]
        .as_array()
        .unwrap_or_else(|| panic!("the checks array is present: {receipt}"))
        .iter()
        .find(|check| check["name"] == name)
        .cloned()
        .unwrap_or_else(|| panic!("the {name} check is reported: {receipt}"))
}

// ---------------------------------------------------------------------------
// The served product
// ---------------------------------------------------------------------------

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
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n\nadv.serve_acp=true\nadv.serve_a2a=true\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut address = String::new();
        BufReader::new(child.stdout.as_mut().expect("the server prints its address"))
            .read_line(&mut address)
            .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(30);
        let key = loop {
            if let Ok(text) = fs::read_to_string(&key_path) {
                let text = text.trim().to_string();
                if !text.is_empty() {
                    break text;
                }
            }
            assert!(Instant::now() < deadline, "no bearer key appeared");
            thread::sleep(Duration::from_millis(50));
        };
        Serve { child, port, key }
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn rpc_raw(&self, body: &Value) -> Value {
        let payload = serde_json::to_vec(body).unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        )
        .expect("the request is written");
        stream.write_all(&payload).expect("the request is sent");
        stream.flush().expect("the request is flushed");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply")
    }

    fn rpc(&self, body: &Value) -> Value {
        let reply = self.rpc_raw(body);
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }))
    }

    fn tools(&self) -> Value {
        self.rpc(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
        }))["tools"]
            .clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

/// A byte-identical saved copy verifies as passed on every check, the quality
/// check is genuinely measured, the record persists, and verification never
/// touches the source or the saved media.
#[test]
fn a_clean_copy_verifies_passed_and_the_media_is_never_touched() {
    let scratch = Scratch::new("clean-copy");
    let source = scratch.0.join("movie.mp4");
    movie(&source, 3, true, 8);
    let saved = scratch.0.join("saved.mp4");
    fs::copy(&source, &saved).expect("the saved copy is made");
    let source_before = fs::read(&source).expect("the source reads");
    let saved_before = fs::read(&saved).expect("the saved file reads");

    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": source,
        "output": saved,
        "job": "the evening rip",
        "expected_chapters": 3,
        "audio_languages": "eng",
    }));

    assert_eq!(receipt["status"], "passed", "{receipt}");
    assert_eq!(receipt["job"], "the evening rip");
    assert_eq!(receipt["reviewed"], false);
    for name in ["chapters", "runtime", "tracks", "timing", "languages", "quality"] {
        let check = find_check(&receipt, name);
        assert_eq!(check["status"], "passed", "{check}");
    }
    let quality = find_check(&receipt, "quality");
    let compared = quality["detail"]["frames_compared"]
        .as_u64()
        .expect("the quality check measured frames");
    assert!(compared > 0, "{quality}");
    assert!(receipt["quality"].is_object(), "the quality report is persisted");

    // The record persists in the review queue under the data directory.
    let queue = scratch.verification_queue();
    let records = fs::read_dir(&queue)
        .expect("the review queue exists")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
        .count();
    assert_eq!(records, 1, "exactly one verification record persists");

    // Verification never deletes or rewrites the source or the saved media.
    assert_eq!(fs::read(&source).expect("the source re-reads"), source_before);
    assert_eq!(fs::read(&saved).expect("the saved file re-reads"), saved_before);
}

/// A saved file that lost chapters and its commentary track fails exactly the
/// checks that caught the loss, each with an issue and a suggested fix, and
/// the review queue walks verify → list → review → reverify.
#[test]
fn a_scoped_failure_reports_the_loss_and_the_queue_closes_on_review() {
    let scratch = Scratch::new("scoped-failure");
    let source = scratch.0.join("movie.mp4");
    movie(&source, 3, true, 8);
    let lossy = scratch.0.join("lossy.mp4");
    movie(&lossy, 1, false, 8);
    let source_before = fs::read(&source).expect("the source reads");
    let lossy_before = fs::read(&lossy).expect("the lossy file reads");

    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": source,
        "output": lossy,
        "job": "the rescued rip",
        "expected_chapters": 3,
        "audio_languages": "eng",
    }));

    assert_eq!(receipt["status"], "issues", "{receipt}");
    let chapters = find_check(&receipt, "chapters");
    assert_eq!(chapters["status"], "failed", "{chapters}");
    assert!(chapters["issue"].as_str().is_some_and(|text| !text.is_empty()));
    assert!(chapters["fix"].as_str().is_some_and(|text| !text.is_empty()));
    let tracks = find_check(&receipt, "tracks");
    assert_eq!(tracks["status"], "failed", "{tracks}");
    assert!(tracks["issue"]
        .as_str()
        .unwrap_or_default()
        .contains("eng"));
    // The runtime is unchanged, so that check must not fire.
    let runtime = find_check(&receipt, "runtime");
    assert_eq!(runtime["status"], "passed", "{runtime}");
    let id = receipt["id"].as_str().expect("the record carries an id").to_owned();

    let listing = scratch.verify(json!({"action": "list"}));
    assert_eq!(listing["count"], 1);
    assert_eq!(listing["open"], 1);
    assert_eq!(listing["records"][0]["id"], id);
    assert!(listing["records"][0]["first_issue"]
        .as_str()
        .is_some_and(|text| !text.is_empty()));

    let reviewed = scratch.verify(json!({
        "action": "review",
        "id": id,
        "status": "reviewed",
        "note": "accepted the chapter loss",
    }));
    assert_eq!(reviewed["reviewed"], true);
    assert_eq!(reviewed["review_note"], "accepted the chapter loss");
    assert_eq!(reviewed["status"], "issues", "the review never re-measures");

    let listing = scratch.verify(json!({"action": "list"}));
    assert_eq!(listing["open"], 0);

    let reverified = scratch.verify(json!({"action": "reverify", "id": id}));
    assert_eq!(reverified["id"], id);
    assert_eq!(reverified["reviewed"], false);
    assert_eq!(reverified["status"], "issues");

    // The whole walk is read-only with respect to the media.
    assert_eq!(fs::read(&source).expect("the source re-reads"), source_before);
    assert_eq!(fs::read(&lossy).expect("the lossy file re-reads"), lossy_before);
}

/// Every operational parameter is runtime-configurable through the saved
/// settings: a tightened tolerance fails the same pair that passed, and a
/// disabled check reports as disabled while the rest still verifies.
#[test]
fn runtime_knobs_change_what_the_engine_measures() {
    let scratch = Scratch::new("knobs");
    let full = scratch.0.join("full.mp4");
    movie(&full, 3, true, 8);
    let trimmed = scratch.0.join("trimmed.mp4");
    movie(&trimmed, 1, true, 8);
    let short = scratch.0.join("short.mp4");
    movie(&short, 1, false, 1);

    // With the shipped 500 ms allowance the shortfall sits inside budget.
    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": full,
        "output": short,
    }));
    let runtime = find_check(&receipt, "runtime");
    assert_eq!(runtime["status"], "passed", "{runtime}");

    // A saved knob tightens the tolerance at runtime; the same pair fails.
    scratch.settings_set("post_save_verification.runtime_tolerance_ms=100");
    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": full,
        "output": short,
    }));
    assert_eq!(receipt["status"], "issues", "{receipt}");
    let runtime = find_check(&receipt, "runtime");
    assert_eq!(runtime["status"], "failed", "{runtime}");

    // Another saved knob turns a check off entirely: the chapter loss that
    // failed before now verifies as passed with the check disabled.
    scratch.settings_set("post_save_verification.check_chapters=false");
    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": full,
        "output": trimmed,
        "expected_chapters": 3,
    }));
    assert_eq!(receipt["status"], "passed", "{receipt}");
    let chapters = find_check(&receipt, "chapters");
    assert_eq!(chapters["status"], "disabled", "{chapters}");

    // The registry exposes the persisted values and the shipped defaults.
    let row = scratch.cli(&["--settings-get", "post_save_verification.runtime_tolerance_ms"]);
    assert_eq!(row["value"], 100, "{row}");
    let row = scratch.cli(&["--settings-get", "post_save_verification.auto_verify"]);
    assert_eq!(row["value"], true, "{row}");
}

/// The conversion save hook fires on a real `--convert`: the saved file is
/// verified against the source without an explicit verification call.
#[test]
fn auto_verify_fires_after_a_conversion_save() {
    let scratch = Scratch::new("conversion-hook");
    let source = scratch.0.join("movie.mp4");
    movie(&source, 3, true, 8);
    let converted = scratch.0.join("converted.mp4");
    let source_before = fs::read(&source).expect("the source reads");

    // `--convert` prints its human-readable execution receipt on stdout; the
    // verification hook is what this test measures, not the receipt format.
    let converted_run = scratch.cli_raw(&[
        "--convert",
        source.to_str().expect("a path"),
        converted.to_str().expect("a path"),
    ]);
    assert!(
        converted_run.status.success(),
        "the conversion runs: {}",
        String::from_utf8_lossy(&converted_run.stderr)
    );
    assert!(
        !converted_run.stdout.is_empty(),
        "the conversion reports its execution receipt"
    );
    assert!(converted.is_file(), "the conversion saved its output");

    let listing = scratch.verify(json!({"action": "list"}));
    assert_eq!(listing["count"], 1, "the conversion save verified itself");
    let record = &listing["records"][0];
    assert_eq!(record["job"], "movie");
    assert!(record["output"]
        .as_str()
        .unwrap_or_default()
        .ends_with("converted.mp4"));
    let status = record["status"].as_str().expect("the status");
    assert!(
        status == "passed" || status == "issues",
        "the record measured the conversion: {record}"
    );

    // The hook is read-only: the source media is untouched.
    assert_eq!(fs::read(&source).expect("the source re-reads"), source_before);
}

/// The served RPC surface advertises the operation with its full contract and
/// runs the same verification as the CLI, in both argument shapes.
#[test]
fn the_served_rpc_exposes_and_runs_verification() {
    let scratch = Scratch::new("rpc");
    let data = scratch.0.clone();
    let source = data.join("movie.mp4");
    movie(&source, 3, true, 8);
    let saved = data.join("saved.mp4");
    fs::copy(&source, &saved).expect("the saved copy is made");
    let saved_before = fs::read(&saved).expect("the saved file reads");

    let server = Serve::start(&data);
    let tool = server
        .tools()
        .as_array()
        .expect("the tool catalog is an array")
        .iter()
        .find(|tool| tool["name"] == "post_save_verification")
        .cloned()
        .expect("the operation is advertised over RPC");
    let schema = &tool["inputSchema"];
    for field in ["action", "source", "output", "check_quality", "psnr_floor_db"] {
        assert!(
            schema["properties"][field].is_object(),
            "the schema declares {field}: {schema}"
        );
    }
    assert_eq!(schema["additionalProperties"], false);

    // The wrapped shape the bridge documents.
    let result = server.call(
        "post_save_verification",
        json!({"input": {
            "action": "verify",
            "source": source,
            "output": saved,
            "job": "the served rip",
            "expected_chapters": 3,
            "audio_languages": "eng",
        }}),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    let receipt = &result["structuredContent"];
    assert_eq!(receipt["status"], "passed", "{receipt}");
    assert_eq!(receipt["job"], "the served rip");

    // The direct shape works as well.
    let result = server.call(
        "post_save_verification",
        json!({
            "action": "verify",
            "source": source,
            "output": saved,
        }),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    assert_eq!(result["structuredContent"]["status"], "passed", "{result}");

    let result = server.call("post_save_verification", json!({"action": "list"}));
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    assert_eq!(result["structuredContent"]["count"], 2);

    let result = server.call(
        "post_save_verification",
        json!({"input": {"action": "bogus", "source": source, "output": saved}}),
    );
    assert_eq!(result["isError"], true, "the refused call is marked: {result}");

    assert_eq!(fs::read(&saved).expect("the saved file re-reads"), saved_before);
}

/// Malformed requests are refused by the CLI instead of silently verifying.
#[test]
fn the_cli_refuses_malformed_verification_requests() {
    let scratch = Scratch::new("refusals");
    let source = scratch.0.join("movie.mp4");
    movie(&source, 1, false, 2);
    let saved = scratch.0.join("saved.mp4");
    fs::copy(&source, &saved).expect("the saved copy is made");

    let out = scratch.cli_raw(&[
        "--post-save-verification",
        &json!({"action": "verify", "source": source}).to_string(),
    ]);
    assert!(!out.status.success(), "the missing output is refused");
    let error = String::from_utf8_lossy(&out.stderr).to_lowercase();
    assert!(error.contains("output"), "the refusal names the field: {error}");

    let out = scratch.cli_raw(&[
        "--post-save-verification",
        &json!({
            "action": "verify",
            "source": source,
            "output": saved,
            "bogus": 1,
        })
        .to_string(),
    ]);
    assert!(!out.status.success(), "the unknown field is refused");
    let error = String::from_utf8_lossy(&out.stderr).to_lowercase();
    assert!(error.contains("bogus"), "the refusal names the field: {error}");
}

/// Values above the old fixed tolerance, quality-sample, and worker ceilings
/// are accepted across settings persistence, the CLI operation, and served RPC.
#[test]
fn uncapped_tolerances_samples_and_workers_run_across_settings_cli_and_rpc() {
    let scratch = Scratch::new("uncapped");
    let data = scratch.0.clone();
    let source = data.join("movie.mp4");
    movie(&source, 3, true, 8);
    let saved = data.join("saved.mp4");
    fs::copy(&source, &saved).expect("the saved copy is made");

    scratch.settings_set("post_save_verification.runtime_tolerance_ms=10000000");
    scratch.settings_set("post_save_verification.chapter_tolerance=5000");
    scratch.settings_set("post_save_verification.timing_tolerance_ms=300000");
    scratch.settings_set("post_save_verification.quality_samples=1000");
    scratch.settings_set("post_save_verification.workers=4096");

    let receipt = scratch.verify(json!({
        "action": "verify",
        "source": source,
        "output": saved,
        "job": "uncapped-cli",
    }));
    assert_eq!(receipt["status"], "passed", "{receipt}");
    assert_eq!(receipt["settings"]["runtime_tolerance_ms"], 10_000_000);
    assert_eq!(receipt["settings"]["chapter_tolerance"], 5_000);
    assert_eq!(receipt["settings"]["timing_tolerance_ms"], 300_000);
    assert_eq!(receipt["settings"]["quality_samples"], 1_000);
    assert_eq!(receipt["settings"]["workers"], 4_096);

    let server = Serve::start(&data);
    let tool = server
        .tools()
        .as_array()
        .expect("the tool catalog is an array")
        .iter()
        .find(|tool| tool["name"] == "post_save_verification")
        .cloned()
        .expect("the operation is advertised over RPC");
    for field in [
        "runtime_tolerance_ms",
        "chapter_tolerance",
        "timing_tolerance_ms",
        "quality_samples",
        "workers",
    ] {
        assert!(
            tool["inputSchema"]["properties"][field]
                .get("maximum")
                .is_none(),
            "{field} RPC schema must not carry an artificial maximum: {}",
            tool["inputSchema"]["properties"][field]
        );
    }

    let result = server.call(
        "post_save_verification",
        json!({
            "action": "verify",
            "source": source,
            "output": saved,
            "job": "uncapped-rpc",
            "runtime_tolerance_ms": 12_000_000,
            "chapter_tolerance": 6_000,
            "timing_tolerance_ms": 400_000,
            "quality_samples": 2_048,
            "workers": 8_192,
        }),
    );
    assert_eq!(result["isError"], Value::Bool(false), "{result}");
    let rpc_receipt = &result["structuredContent"];
    assert_eq!(rpc_receipt["status"], "passed", "{rpc_receipt}");
    assert_eq!(rpc_receipt["settings"]["runtime_tolerance_ms"], 12_000_000);
    assert_eq!(rpc_receipt["settings"]["chapter_tolerance"], 6_000);
    assert_eq!(rpc_receipt["settings"]["timing_tolerance_ms"], 400_000);
    assert_eq!(rpc_receipt["settings"]["quality_samples"], 2_048);
    assert_eq!(rpc_receipt["settings"]["workers"], 8_192);
}