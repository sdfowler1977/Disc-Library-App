//! End-to-end coverage for network delivery and the runtime memory budget:
//! the command line, the saved settings and environment overrides, the
//! served RPC tools and the operations widget catalog.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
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
            .join("network-delivery-memory-budget-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|index| (index % 251) as u8).collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in [
        "DISC_LIBRARY_NETWORK_DELIVERY_CHUNK_BYTES",
        "DISC_LIBRARY_NETWORK_DELIVERY_MAX_ATTEMPTS",
        "DISC_LIBRARY_NETWORK_DELIVERY_RETRY_BACKOFF_MS",
        "DISC_LIBRARY_NETWORK_DELIVERY_RESERVE_BYTES",
        "DISC_LIBRARY_MEMORY_BUDGET_MODE",
        "DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES",
        "DISC_LIBRARY_MEMORY_BUDGET_RESERVE_BYTES",
    ] {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
    command
}

fn run_cli(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    command(data, args, envs)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn cli_fails_json(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stderr).expect("the error answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the failing command {args:?} answers with JSON: {e}: {text}"))
}

#[cfg(target_os = "linux")]
fn host_meminfo_bytes() -> (u64, u64) {
    let text = fs::read_to_string("/proc/meminfo").expect("/proc/meminfo is readable");
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .map(|k| k * 1024);
        }
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .map(|k| k * 1024);
        }
    }
    (
        total.expect("MemTotal present"),
        available.expect("MemAvailable present"),
    )
}

fn write_test_wave(path: &Path) {
    let rate = 48_000u32;
    let samples = rate / 2;
    let bytes = samples * 2;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for i in 0..samples {
        let sample = if (i / 100) % 2 == 0 {
            4000i16
        } else {
            -4000i16
        };
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("test wave written");
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

fn seed_settings(data: &Path, overrides: Option<Value>) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
    if let Some(overrides) = overrides {
        fs::write(
            data.join("studio.json"),
            json!({ "overrides": overrides }).to_string(),
        )
        .expect("the saved settings are written");
    }
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()], &[])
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
                "clientInfo": { "name": "delivery-budget-e2e", "version": "1.0" },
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

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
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

#[test]
fn conversion_profiles_served_ingest_and_scoped_errors() {
    let scratch = Scratch::new("conversion-profiles");
    seed_settings(&scratch.data(), None);
    let server = Server::start(&scratch.data());
    let tools = server.handshake();
    let method = "conversion_profiles";
    assert!(tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == method
            && t["inputSchema"]["properties"]["overrides"]["properties"]["codec"].is_object()));
    assert!(server
        .rpc("settings.describe", json!({}))
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["key"] == method));
    let src = scratch.path().join("program.m2v");
    fs::write(
        &src,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 96,
        }),
    )
    .unwrap();
    let movie = scratch.path().join("editor.mov");
    let saved = server.call(
        method,
        json!({"action":"save","profile":"edit","name":"daily",
        "overrides":{"codec":"prores_422"}}),
    );
    assert_eq!(
        saved,
        server.rpc(method, json!({"action":"load","profile":"daily"}))
    );
    let bad = server.fails(
        method,
        json!({"action":"apply","profile":"daily","source":src,
        "output":movie,"markers":[{"kind":"cut","frame":600,"label":"Outside"}]}),
    );
    assert!(bad.contains("timeline"), "{bad}");
    assert!(!movie.exists());
    let result = server.rpc(
        method,
        json!({"action":"apply","source":src,"output":movie,
        "profile":"daily","markers":[{"kind":"chapter","label":"Act one","frame":1}]}),
    );
    assert_eq!(result["frames"], 6);
    assert_eq!(result["profile"]["codec"], "prores_422");
    let export = server.call(
        method,
        json!({"action":"export","source":movie,
        "output":scratch.path().join("second.xml"),"start_frame":17982}),
    );
    let xml = fs::read_to_string(export["xml"].as_str().unwrap()).unwrap();
    assert!(xml.contains("00:10:00;00") && xml.contains("<name>Act one</name>"));
    assert!(server
        .fails(
            method,
            json!({"action":"validate","profile":"share",
        "overrides":{"target_kbps":20000,"max_kbps":1000}})
        )
        .contains("max_kbps"));
    assert!(server.rpc("settings.describe", json!({})).is_array());
    assert_eq!(
        server.call(method, json!({"action":"list"}))["saved"],
        json!(["daily"])
    );

    // Mixed audio-only WAV + colliding video extensions over served MCP/RPC.
    let batch_in = scratch.path().join("mixed_in");
    let batch_out = scratch.path().join("mixed_out");
    fs::create_dir_all(&batch_in).unwrap();
    fs::copy(&src, batch_in.join("clip.m2v")).unwrap();
    fs::copy(&movie, batch_in.join("clip.mov")).unwrap();
    // Write a genuine 16-bit stereo RIFF WAV (48 kHz, 0.2 s tone).
    let frames = 9_600usize;
    let data_bytes = (frames * 4) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let s = (0.3 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin() * 32767.0)
            .round() as i16;
        wav.extend_from_slice(&s.to_le_bytes());
        wav.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(batch_in.join("clip.wav"), &wav).unwrap();

    let batch = server.call(
        method,
        json!({"action":"apply","profile":"daily","source":batch_in,"output":batch_out}),
    );
    assert_eq!(
        (batch["converted"].as_u64(), batch["failed"].as_u64()),
        (Some(3), Some(0)),
        "MCP mixed colliding batch must convert all 3 files: {batch}"
    );
    assert!(batch_out.join("clip-m2v.mov").is_file());
    assert!(batch_out.join("clip-mov.mov").is_file());
    assert!(batch_out.join("clip-wav.mov").is_file());
}

#[test]
fn cli_delivers_verifies_recovers_and_reports_an_empty_target() {
    let scratch = Scratch::new("delivery-cli");
    let data = scratch.data();
    let destination = scratch.path().join("dest");
    fs::create_dir_all(&destination).unwrap();
    let source = scratch.path().join("movie.bin");
    let bytes = source_bytes(2_300_000);
    fs::write(&source, &bytes).unwrap();
    let digest = sha256_hex(&bytes);

    let receipt = cli_ok(
        &data,
        &[
            "--verify-delivery",
            source.to_str().unwrap(),
            destination.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(receipt["verified"], json!(true));
    assert_eq!(receipt["kind"], json!("local"));
    assert_eq!(receipt["network_root"], Value::Null);
    assert_eq!(receipt["size"], json!(bytes.len()));
    assert_eq!(receipt["digest"], json!(digest));
    assert_eq!(receipt["chunks"], json!(3));
    assert_eq!(receipt["attempts"], json!(1));
    assert_eq!(receipt["resumed"], json!(false));
    assert!(receipt["job"].as_str().is_some_and(|job| !job.is_empty()));
    let delivered = destination.join("movie.bin");
    assert_eq!(
        Path::new(receipt["destination"].as_str().unwrap()),
        delivered
    );
    assert_eq!(fs::read(&delivered).unwrap(), bytes);

    let second_source = scratch.path().join("custom.src");
    let second_bytes = source_bytes(1_048_576);
    fs::write(&second_source, &second_bytes).unwrap();
    let second_digest = sha256_hex(&second_bytes);
    let delivered_second = cli_ok(
        &data,
        &[
            "--deliver-network",
            second_source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "custom.bin",
        ],
        &[],
    );
    assert_eq!(delivered_second["verified"], json!(true));
    assert_eq!(delivered_second["digest"], json!(second_digest));
    assert_eq!(delivered_second["chunks"], json!(1));
    assert_eq!(delivered_second["size"], json!(1_048_576));
    assert_eq!(
        Path::new(delivered_second["destination"].as_str().unwrap()),
        destination.join("custom.bin")
    );
    assert_eq!(
        fs::read(destination.join("custom.bin")).unwrap(),
        second_bytes
    );

    let repeated = cli_ok(
        &data,
        &[
            "--deliver-network",
            second_source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "custom.bin",
        ],
        &[],
    );
    assert_eq!(repeated["verified"], json!(true));
    assert_eq!(repeated["digest"], json!(second_digest));
    assert_eq!(repeated["attempts"], json!(1));
    assert_eq!(
        fs::read(destination.join("custom.bin")).unwrap(),
        second_bytes
    );

    let empty = scratch.path().join("empty");
    fs::create_dir_all(&empty).unwrap();
    let report = cli_ok(
        &data,
        &["--verify-network-target", empty.to_str().unwrap()],
        &[],
    );
    assert_eq!(report["root"], json!(empty.display().to_string()));
    assert_eq!(report["kind"], json!("local"));
    assert_eq!(report["network_root"], Value::Null);
    assert_eq!(report["verified"], json!(0));
    assert_eq!(report["failed"], json!(0));
    assert_eq!(report["untracked"], json!(0));
    assert_eq!(report["files"], json!([]));
    assert!(report["free_bytes"].as_u64().is_some());
    if cfg!(target_os = "linux") {
        assert!(report["fstype"]
            .as_str()
            .is_some_and(|kind| !kind.is_empty()));
    }

    let recovery = cli_ok(
        &data,
        &[
            "--network-delivery",
            "recover",
            &json!({ "output": empty.display().to_string() }).to_string(),
        ],
        &[],
    );
    assert_eq!(recovery["jobs"], json!([]));

    let recovered = cli_ok(
        &data,
        &[
            "--network-delivery",
            "recover",
            &json!({ "output": destination.display().to_string() }).to_string(),
        ],
        &[],
    );
    let jobs = recovered["jobs"]
        .as_array()
        .expect("the recovery reports jobs");
    assert_eq!(jobs.len(), 3);
    for job in jobs {
        assert_eq!(job["action"], json!("confirmed"));
        assert!(job["job"].as_str().is_some_and(|id| !id.is_empty()));
        assert!(job["note"].as_str().is_some_and(|note| !note.is_empty()));
    }
}

#[test]
fn verify_target_hashes_tracked_untracked_nested_and_tampered_files() {
    let scratch = Scratch::new("verify-target");
    let data = scratch.data();
    let destination = scratch.path().join("dest");
    fs::create_dir_all(&destination).unwrap();
    let first = scratch.path().join("first.bin");
    let first_bytes = source_bytes(512);
    fs::write(&first, &first_bytes).unwrap();
    let first_receipt = cli_ok(
        &data,
        &[
            "--deliver-network",
            first.to_str().unwrap(),
            destination.to_str().unwrap(),
        ],
        &[],
    );
    let second = scratch.path().join("second.bin");
    let second_bytes = source_bytes(768);
    fs::write(&second, &second_bytes).unwrap();
    let second_receipt = cli_ok(
        &data,
        &[
            "--deliver-network",
            second.to_str().unwrap(),
            destination.to_str().unwrap(),
        ],
        &[],
    );

    // Before tampering, verifying the clean target exits zero.
    let clean_report = cli_ok(
        &data,
        &["--verify-network-target", destination.to_str().unwrap()],
        &[],
    );
    assert_eq!(clean_report["verified"], json!(2));
    assert_eq!(clean_report["failed"], json!(0));

    let extra = b"untracked bytes".to_vec();
    fs::write(destination.join("extra.txt"), &extra).unwrap();
    fs::create_dir_all(destination.join("nested")).unwrap();
    let nested = b"nested untracked bytes".to_vec();
    fs::write(destination.join("nested").join("deep.txt"), &nested).unwrap();
    let tampered = source_bytes(768);
    let tampered: Vec<u8> = tampered.into_iter().map(|byte| byte ^ 0x5a).collect();
    fs::write(destination.join("second.bin"), &tampered).unwrap();

    // With failed > 0, --verify-network-target and --network-delivery verify exit non-zero
    // while still returning the complete JSON report.
    let report = cli_fails_json(
        &data,
        &["--verify-network-target", destination.to_str().unwrap()],
        &[],
    );
    let op_report = cli_fails_json(
        &data,
        &[
            "--network-delivery",
            "verify",
            &json!({ "output": destination.display().to_string() }).to_string(),
        ],
        &[],
    );
    assert_eq!(op_report["failed"], json!(1));
    assert_eq!(report["kind"], json!("local"));
    assert_eq!(report["verified"], json!(1));
    assert_eq!(report["failed"], json!(1));
    assert_eq!(report["untracked"], json!(2));
    let files = report["files"].as_array().expect("the report lists files");
    let find = |name: &str| {
        files
            .iter()
            .find(|file| file["name"] == json!(name))
            .unwrap_or_else(|| panic!("the report lists {name}: {files:?}"))
    };
    let first_entry = find("first.bin");
    assert_eq!(first_entry["verified"], json!(true));
    assert_eq!(first_entry["digest"], json!(sha256_hex(&first_bytes)));
    assert_eq!(first_entry["job"], first_receipt["job"]);
    assert_eq!(first_entry["size"], json!(512));
    assert_eq!(
        first_entry["note"],
        json!("The bytes match the delivered digest.")
    );

    let second_entry = find("second.bin");
    assert_eq!(second_entry["verified"], json!(false));
    assert_eq!(second_entry["digest"], json!(sha256_hex(&tampered)));
    assert_eq!(second_entry["job"], second_receipt["job"]);
    assert_eq!(second_entry["size"], json!(768));
    assert!(second_entry["note"]
        .as_str()
        .is_some_and(|note| !note.is_empty()));

    let extra_entry = find("extra.txt");
    assert_eq!(extra_entry["verified"], json!(false));
    assert_eq!(extra_entry["digest"], json!(sha256_hex(&extra)));
    assert_eq!(extra_entry["job"], Value::Null);
    assert_eq!(extra_entry["size"], json!(extra.len()));
    assert!(extra_entry["note"]
        .as_str()
        .is_some_and(|note| note.contains("does not name")));

    let nested_entry = find("nested/deep.txt");
    assert_eq!(nested_entry["verified"], json!(false));
    assert_eq!(nested_entry["digest"], json!(sha256_hex(&nested)));
    assert_eq!(nested_entry["size"], json!(nested.len()));

    fs::remove_file(destination.join("first.bin")).unwrap();
    let after = cli_fails_json(
        &data,
        &["--verify-network-target", destination.to_str().unwrap()],
        &[],
    );
    assert_eq!(after["verified"], json!(0));
    assert_eq!(after["failed"], json!(2));
    let missing = after["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|file| file["name"] == json!("first.bin"))
        .expect("the missing file is still journaled");
    assert_eq!(missing["verified"], json!(false));
    assert_eq!(missing["digest"], json!(""));
    assert_eq!(
        missing["note"],
        json!("The target does not hold the delivered file.")
    );
}

#[test]
fn delivery_settings_and_overrides_drive_the_chunk_plan_and_refusals() {
    let scratch = Scratch::new("delivery-settings");
    let data = scratch.data();
    let destination = scratch.path().join("dest");
    fs::create_dir_all(&destination).unwrap();
    let source = scratch.path().join("input.bin");
    let bytes = source_bytes(2_500);
    fs::write(&source, &bytes).unwrap();

    let row = settings_set(&data, "network_delivery.chunk_bytes=1024");
    assert_eq!(row["value"], json!(1024));
    assert_eq!(row["unit"], json!("bytes"));
    settings_set(&data, "network_delivery.max_attempts=2");
    settings_set(&data, "network_delivery.retry_backoff_ms=0");
    settings_set(&data, "network_delivery.reserve_bytes=0");

    let receipt = cli_ok(
        &data,
        &[
            "--deliver-network",
            source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "saved.bin",
        ],
        &[],
    );
    assert_eq!(receipt["chunks"], json!(3));
    assert_eq!(receipt["size"], json!(2_500));
    assert_eq!(receipt["verified"], json!(true));

    let overridden = cli_ok(
        &data,
        &[
            "--network-delivery",
            "deliver",
            &json!({
                "source": source.display().to_string(),
                "output": destination.display().to_string(),
                "file_name": "explicit.bin",
                "chunk_bytes": 600,
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(overridden["chunks"], json!(5));
    assert_eq!(
        Path::new(overridden["destination"].as_str().unwrap()),
        destination.join("explicit.bin")
    );

    let env_receipt = cli_ok(
        &data,
        &[
            "--network-delivery",
            "deliver",
            &json!({
                "source": source.display().to_string(),
                "output": destination.display().to_string(),
                "file_name": "env.bin",
            })
            .to_string(),
        ],
        &[("DISC_LIBRARY_NETWORK_DELIVERY_CHUNK_BYTES", "500")],
    );
    assert_eq!(env_receipt["chunks"], json!(5));

    let failed = cli_fails(
        &data,
        &[
            "--network-delivery",
            "deliver",
            &json!({
                "source": source.display().to_string(),
                "output": destination.display().to_string(),
                "file_name": "zero.bin",
                "chunk_bytes": 0,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failed.contains("chunk_bytes must be at least one"),
        "{failed}"
    );

    let missing = scratch.path().join("absent");
    let failed = cli_fails(
        &data,
        &[
            "--deliver-network",
            source.to_str().unwrap(),
            missing.to_str().unwrap(),
            "missing.bin",
        ],
        &[],
    );
    assert!(failed.contains("destination folder"), "{failed}");
    assert!(!missing.exists());

    let failed = cli_fails(
        &data,
        &[
            "--deliver-network",
            source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "nested/name.bin",
        ],
        &[],
    );
    assert!(failed.contains("plain file name"), "{failed}");

    let failed = cli_fails(
        &data,
        &[
            "--deliver-network",
            source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "huge-reserve.bin",
        ],
        &[(
            "DISC_LIBRARY_NETWORK_DELIVERY_RESERVE_BYTES",
            "9000000000000000000",
        )],
    );
    assert!(failed.contains("free bytes"), "{failed}");
    assert!(failed.contains("needs"), "{failed}");

    let failed = cli_fails(
        &data,
        &[
            "--deliver-network",
            source.to_str().unwrap(),
            destination.to_str().unwrap(),
            "bad-env.bin",
        ],
        &[("DISC_LIBRARY_NETWORK_DELIVERY_CHUNK_BYTES", "zero")],
    );
    assert!(
        failed.contains("DISC_LIBRARY_NETWORK_DELIVERY_CHUNK_BYTES"),
        "{failed}"
    );

    // Item 7: max_attempts above u32::MAX is refused up front at --settings-set.
    for bad in ["4294967296", "5000000000"] {
        let failed = cli_fails(
            &data,
            &[
                "--settings-set",
                &format!("network_delivery.max_attempts={bad}"),
            ],
            &[],
        );
        assert!(failed.contains("4294967295"), "{bad}: {failed}");
        assert_eq!(
            cli_ok(
                &data,
                &["--settings-get", "network_delivery.max_attempts"],
                &[]
            )["value"],
            json!(2)
        );
    }
    let max_ok = settings_set(&data, "network_delivery.max_attempts=4294967295");
    assert_eq!(max_ok["value"], json!(4294967295u64));

    // Item 8: unknown fields are refused on CLI for network_delivery.
    let failed = cli_fails(
        &data,
        &[
            "--network-delivery",
            "deliver",
            &json!({
                "source": source.display().to_string(),
                "output": destination.display().to_string(),
                "file_name": "bogus.bin",
                "bogus": 1,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        failed.contains("Unknown network_delivery field"),
        "{failed}"
    );
}

#[test]
fn memory_budget_cli_settings_actions_and_refusals() {
    let scratch = Scratch::new("budget-cli");
    let data = scratch.data();

    let initial = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(initial["mode"], json!("Standard"));
    assert_eq!(initial["ceiling"], json!("Automatic"));
    assert_eq!(initial["ceiling_source"], json!("auto"));
    assert_eq!(initial["ceiling_bytes"], Value::Null);
    assert_eq!(initial["reserve_bytes"], json!(2u64 << 30));
    assert_eq!(initial["modules"], json!([]));

    let policy = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"policy","mode":"performance"}"#,
        ],
        &[],
    );
    assert_eq!(policy["mode"], json!("Performance"));
    assert_eq!(policy["ceiling"], json!("Automatic"));
    assert_eq!(policy["bounded"], json!(true));
    assert_eq!(policy["reserve_bytes"], json!(2u64 << 30));
    let performance_ceiling = policy["system_ceiling"].as_u64().unwrap();
    assert!(performance_ceiling > 0);

    let saved = settings_set(&data, "memory_budget.mode=performance");
    assert_eq!(saved["value"], json!("performance"));
    settings_set(&data, "memory_budget.ceiling_bytes=104857600");
    settings_set(&data, "memory_budget.reserve_bytes=8192");
    let status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(status["mode"], json!("Performance"));
    assert_eq!(status["ceiling"], json!("Configured"));
    assert_eq!(status["ceiling_source"], json!("configured"));
    assert_eq!(status["ceiling_bytes"], json!(104_857_600));
    assert_eq!(status["reserve_bytes"], json!(8192));
    assert_eq!(status["system_ceiling"], json!(104_857_600));
    let operation_status = cli_ok(&data, &["--memory-budget", r#"{"action":"status"}"#], &[]);
    assert_eq!(operation_status["mode"], json!("Performance"));
    assert_eq!(operation_status["ceiling_bytes"], json!(104_857_600));

    let explicit = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"policy","mode":"standard"}"#,
        ],
        &[],
    );
    assert_eq!(explicit["mode"], json!("Standard"));
    let env_status = cli_ok(
        &data,
        &["--memory-budget-status"],
        &[("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard")],
    );
    assert_eq!(env_status["mode"], json!("Standard"));
    assert_eq!(env_status["ceiling_bytes"], json!(104_857_600));

    cli_fails(
        &data,
        &["--memory-budget-status"],
        &[("DISC_LIBRARY_MEMORY_BUDGET_MODE", "warp")],
    );
    let failed = cli_fails(&data, &["--settings-set", "memory_budget.mode=warp"], &[]);
    assert!(failed.contains("memory_budget.mode"), "{failed}");
    cli_fails(
        &data,
        &["--settings-set", "memory_budget.ceiling_bytes=-1"],
        &[],
    );
    let failed = cli_fails(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"configure","ceiling_bytes":"big"}"#,
        ],
        &[],
    );
    assert!(failed.contains("memory ceiling"), "{failed}");
    let failed = cli_fails(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"configure","reserve_bytes":-1}"#,
        ],
        &[],
    );
    assert!(failed.contains("memory reservation"), "{failed}");

    let configured = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"configure","mode":"performance","ceiling_bytes":104857600,"reserve_bytes":4096}"#,
        ],
        &[],
    );
    assert_eq!(configured["mode"], json!("Performance"));
    assert_eq!(configured["ceiling_source"], json!("configured"));
    assert_eq!(configured["ceiling_system"], json!(104_857_600));
    assert_eq!(configured["status"]["ceiling"], json!("Configured"));
    assert_eq!(configured["status"]["ceiling_bytes"], json!(104_857_600));
    assert_eq!(configured["status"]["reserve_bytes"], json!(4096));
    let loaded = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"load","name":"fixture","system_bytes":1048576}"#,
        ],
        &[],
    );
    assert_eq!(loaded["name"], json!("fixture"));
    assert_eq!(loaded["resident_system"], json!(1_048_576));
    assert_eq!(loaded["headroom_system"], json!(104_857_600 - 1_048_576));
    assert_eq!(loaded["status"]["modules"].as_array().unwrap().len(), 1);

    let touched = cli_ok(
        &data,
        &["--memory-budget", r#"{"action":"touch","name":"fixture"}"#],
        &[],
    );
    assert_eq!(touched["resident"], json!(false));

    let released = cli_ok(
        &data,
        &["--memory-budget", r#"{"action":"unload","name":"fixture"}"#],
        &[],
    );
    assert_eq!(released["released"], json!(false));
    assert_eq!(released["status"]["modules"], json!([]));

    let reserve = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"reserve","reserve_bytes":8192}"#,
        ],
        &[],
    );
    assert_eq!(reserve["status"]["reserve_bytes"], json!(8192));
    let uncapped = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"ceiling","ceiling_bytes":null}"#,
        ],
        &[],
    );
    assert_eq!(uncapped["status"]["ceiling"], json!("Uncapped"));
    assert_eq!(uncapped["status"]["ceiling_bytes"], Value::Null);
    assert_eq!(uncapped["status"]["ceiling_source"], json!("configured"));
    assert_eq!(uncapped["status"]["mode"], "Performance");
    assert_eq!(uncapped["status"]["mode_clamped"], true);
    let measured = uncapped["status"]["measured"]["system_total"]
        .as_u64()
        .unwrap();
    assert_eq!(uncapped["status"]["system_ceiling"], measured - 8192);
    let automatic = cli_ok(
        &data,
        &[
            "--memory-budget",
            r#"{"action":"ceiling","ceiling_bytes":0}"#,
        ],
        &[],
    );
    assert_eq!(automatic["status"]["ceiling"], json!("Automatic"));
    assert_eq!(automatic["status"]["ceiling_source"], json!("auto"));

    // Item 2: measured.system_total stays equal to host MemTotal when a 1 GiB ceiling is configured.
    settings_set(&data, "memory_budget.ceiling_bytes=1073741824");
    let capped_status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(capped_status["ceiling_bytes"], json!(1_073_741_824u64));
    assert_eq!(capped_status["system_ceiling"], json!(1_073_741_824u64));
    #[cfg(target_os = "linux")]
    {
        let (mem_total, _) = host_meminfo_bytes();
        assert_eq!(capped_status["measured"]["system_total"], json!(mem_total));
    }

    // Item 8: unknown fields are refused on CLI for memory_budget.
    let failed = cli_fails(
        &data,
        &["--memory-budget", r#"{"action":"status","bogus_field":1}"#],
        &[],
    );
    assert!(failed.contains("Unknown memory_budget field"), "{failed}");

    // Item 9: empty load name, missing reserve_bytes, and missing ceiling_bytes are refused.
    for empty_name in ["", "   "] {
        let failed = cli_fails(
            &data,
            &[
                "--memory-budget",
                &json!({"action": "load", "name": empty_name, "system_bytes": 1024}).to_string(),
            ],
            &[],
        );
        assert!(failed.contains("names no module"), "{failed}");
    }
    let failed = cli_fails(&data, &["--memory-budget", r#"{"action":"reserve"}"#], &[]);
    assert!(failed.contains("names no byte count"), "{failed}");
    let failed = cli_fails(&data, &["--memory-budget", r#"{"action":"ceiling"}"#], &[]);
    assert!(failed.contains("names no byte count"), "{failed}");
}

#[test]
fn served_cancellation_releases_reservations_and_job_identity() {
    let scratch = Scratch::new("dispatch-cancellation");
    let data = scratch.data();
    seed_settings(&data, None);
    let server = Server::start(&data);
    server.handshake();
    let headroom = || {
        server.call("memory_budget", json!({"action":"status"}))["headroom_system"]
            .as_u64()
            .unwrap()
    };
    let before = headroom();
    std::thread::scope(|scope| {
        let active = scope.spawn(|| {
            server.fails(
                "accel_kernels",
                json!({
                    "action":"dispatch", "job_id":37, "width":2048, "height":2048,
                    "tile_width":1, "tile_height":1, "kernel":"lanczos3"
                }),
            )
        });
        let start = std::time::Instant::now();
        while headroom() == before {
            assert!(!active.is_finished() && start.elapsed() < Duration::from_secs(15));
            std::thread::sleep(Duration::from_millis(5));
        }
        let result = server.call("accel_kernels", json!({"action":"cancel","job_id":37}));
        assert_eq!(result["cancellation_requested"], true);
        assert!(active.join().unwrap().contains("cancelled"));
    });
    assert_eq!(headroom(), before);
    let retry = server.call(
        "accel_kernels",
        json!({
            "action":"dispatch","job_id":37,"width":9,"height":9,
            "tile_width":1,"tile_height":1,"kernel":"nearest","receipt_offset":256
        }),
    );
    assert_eq!(retry["receipt"]["dispatches"][0]["id"], 256);
    assert_eq!(retry["receipt"]["next_offset"], Value::Null);
}

#[test]
fn served_resizes_and_tile_admission_share_committed_residency() {
    let scratch = Scratch::new("resident-resize");
    let data = scratch.data();
    seed_settings(&data, None);
    let server = Server::start(&data);
    server.handshake();
    let dispatch = json!({"action":"dispatch","width":9,"height":9,"kernel":"nearest"});
    let footprint = server.call("accel_kernels", dispatch.clone())["receipt"]["working_set_bytes"]
        .as_u64()
        .unwrap();
    server.call(
        "memory_budget",
        json!({"action":"configure","mode":"standard","ceiling_bytes":1000}),
    );
    let load = |name: &str, bytes: u64| json!({"action":"load","name":name,"system_bytes":bytes});
    assert_eq!(
        server.call("memory_budget", load("sample", 500))["resident_system"],
        500
    );
    for name in ["sample", "other"] {
        let err: Value =
            serde_json::from_str(&server.fails("memory_budget", load(name, 2000))).unwrap();
        assert_eq!(err["evicted"], json!([]));
        let now = server.call("memory_budget", json!({"action":"status"}));
        assert_eq!(now["modules"][0]["name"], "sample");
        assert_eq!(now["resident_system"], 500);
        assert!(server
            .fails("accel_kernels", dispatch.clone())
            .contains("ceiling"));
    }
    let ceiling = |bytes: u64| json!({"action":"ceiling","ceiling_bytes":bytes});
    server.call("memory_budget", ceiling(footprint + 500));
    assert_eq!(
        server.call("accel_kernels", dispatch.clone())["receipt"]["deterministic"],
        true
    );
    server.call("memory_budget", load("sample", 501));
    assert!(server
        .fails("accel_kernels", dispatch.clone())
        .contains("ceiling"));
    server.call("memory_budget", load("sample", 500));
    assert_eq!(
        server.call("accel_kernels", dispatch)["receipt"]["output"]["bytes"],
        324
    );
}

#[test]
fn served_rpc_exposes_delivery_and_budget_tools_with_their_state() {
    let scratch = Scratch::new("serve-rpc");
    let data = scratch.data();
    seed_settings(&data, Some(json!({ "memory_budget.mode": "performance" })));
    let server = Server::start(&data);
    let catalog = server.handshake();

    let tools = catalog["tools"]
        .as_array()
        .expect("the catalog lists tools");
    let delivery_tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("network_delivery"))
        .expect("the catalog exposes network_delivery");
    assert!(delivery_tool["description"]
        .as_str()
        .is_some_and(|text| text.contains("Deliver a file")));
    assert_eq!(
        delivery_tool["inputSchema"]["additionalProperties"],
        json!(false)
    );
    let budget_tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("memory_budget"))
        .expect("the catalog exposes memory_budget");
    assert!(budget_tool["description"]
        .as_str()
        .is_some_and(|text| text.contains("memory budget")));
    assert_eq!(
        budget_tool["inputSchema"]["additionalProperties"],
        json!(false)
    );

    let status = server.call("memory_budget", json!({}));
    assert_eq!(status["mode"], json!("Performance"));
    assert_eq!(status["ceiling"], json!("Automatic"));
    assert_eq!(status["reserve_bytes"], json!(2u64 << 30));
    assert_eq!(status["modules"], json!([]));

    let configured = server.call(
        "memory_budget",
        json!({
            "action": "configure",
            "mode": "standard",
            "ceiling_bytes": 104857600,
            "reserve_bytes": 4096,
        }),
    );
    assert_eq!(configured["mode"], json!("Standard"));
    assert_eq!(configured["ceiling_source"], json!("configured"));
    let status = server.call("memory_budget", json!({ "action": "status" }));
    assert_eq!(status["mode"], json!("Standard"));
    assert_eq!(status["ceiling"], json!("Configured"));
    assert_eq!(status["ceiling_bytes"], json!(104_857_600));
    assert_eq!(status["reserve_bytes"], json!(4096));

    let loaded = server.call(
        "memory_budget",
        json!({ "action": "load", "name": "fixture", "system_bytes": 1048576 }),
    );
    assert_eq!(loaded["name"], json!("fixture"));
    assert_eq!(loaded["resident_system"], json!(1_048_576));
    let loaded = server.call(
        "memory_budget",
        json!({ "action": "load", "name": "second", "system_bytes": 2097152 }),
    );
    assert_eq!(loaded["resident_system"], json!(3_145_728));
    assert_eq!(loaded["status"]["modules"].as_array().unwrap().len(), 2);
    let touched = server.call(
        "memory_budget",
        json!({ "action": "touch", "name": "fixture" }),
    );
    assert_eq!(touched["resident"], json!(true));
    let touched = server.call(
        "memory_budget",
        json!({ "action": "touch", "name": "absent" }),
    );
    assert_eq!(touched["resident"], json!(false));

    let refused = server.fails(
        "memory_budget",
        json!({
            "action": "load",
            "name": "too-big",
            "system_bytes": 104_857_601u64,
        }),
    );
    let refused: Value = serde_json::from_str(&refused).expect("the refusal is JSON");
    assert_eq!(
        refused["error"],
        json!("the module does not fit the budget")
    );
    assert_eq!(refused["name"], json!("too-big"));
    assert_eq!(refused["binding"], json!("system"));
    assert_eq!(refused["ceiling"], json!(104_857_600));
    let status = server.call("memory_budget", json!({ "action": "status" }));
    assert_eq!(status["modules"].as_array().unwrap().len(), 2);
    let refused = server.fails(
        "memory_budget",
        json!({ "action": "load", "name": "bad-size", "system_bytes": -1 }),
    );
    assert!(refused.contains("system_bytes"), "{refused}");

    let released = server.call(
        "memory_budget",
        json!({ "action": "unload", "name": "fixture" }),
    );
    assert_eq!(released["released"], json!(true));
    assert_eq!(released["status"]["modules"].as_array().unwrap().len(), 1);
    let released = server.call(
        "memory_budget",
        json!({ "action": "unload", "name": "second" }),
    );
    assert_eq!(released["released"], json!(true));
    assert_eq!(released["status"]["modules"], json!([]));

    let reserved = server.call(
        "memory_budget",
        json!({ "action": "reserve", "reserve_bytes": 8192 }),
    );
    assert_eq!(reserved["status"]["reserve_bytes"], json!(8192));
    let uncapped = server.call(
        "memory_budget",
        json!({ "action": "ceiling", "ceiling_bytes": null }),
    );
    assert_eq!(uncapped["status"]["ceiling"], json!("Uncapped"));
    assert_eq!(uncapped["status"]["mode"], "Standard");
    assert_eq!(uncapped["status"]["mode_clamped"], true);
    assert_eq!(
        uncapped["status"]["system_ceiling"],
        uncapped["status"]["measured"]["system_total"]
            .as_u64()
            .unwrap()
            / 2
    );
    let automatic = server.call(
        "memory_budget",
        json!({ "action": "ceiling", "ceiling_bytes": 0 }),
    );
    assert_eq!(automatic["status"]["ceiling"], json!("Automatic"));
    let policy = server.call(
        "memory_budget",
        json!({ "action": "policy", "mode": "performance" }),
    );
    assert_eq!(policy["mode"], json!("Performance"));
    let refused = server.fails("memory_budget", json!({ "action": "jump" }));
    assert!(
        refused.contains("Unknown memory budget action"),
        "{refused}"
    );

    let destination = scratch.path().join("rpc-dest");
    fs::create_dir_all(&destination).unwrap();
    let source = scratch.path().join("rpc-source.bin");
    let bytes = source_bytes(4096);
    fs::write(&source, &bytes).unwrap();
    let digest = sha256_hex(&bytes);
    let receipt = server.call(
        "network_delivery",
        json!({
            "action": "deliver",
            "source": source.display().to_string(),
            "output": destination.display().to_string(),
            "file_name": "rpc.bin",
            "chunk_bytes": 1024,
        }),
    );
    assert_eq!(receipt["verified"], json!(true));
    assert_eq!(receipt["kind"], json!("local"));
    assert_eq!(receipt["size"], json!(4096));
    assert_eq!(receipt["digest"], json!(digest));
    assert_eq!(receipt["chunks"], json!(4));
    assert_eq!(receipt["attempts"], json!(1));
    assert_eq!(fs::read(destination.join("rpc.bin")).unwrap(), bytes);

    let report = server.call(
        "network_delivery",
        json!({ "action": "verify", "output": destination.display().to_string() }),
    );
    assert_eq!(report["kind"], json!("local"));
    assert_eq!(report["verified"], json!(1));
    assert_eq!(report["failed"], json!(0));
    assert_eq!(report["untracked"], json!(0));
    let files = report["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["name"], json!("rpc.bin"));
    assert_eq!(files[0]["verified"], json!(true));
    assert_eq!(files[0]["digest"], json!(digest));

    let recovery = server.call(
        "network_delivery",
        json!({ "action": "recover", "output": destination.display().to_string() }),
    );
    let jobs = recovery["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0]["action"], json!("confirmed"));

    let refused = server.fails(
        "network_delivery",
        json!({
            "action": "deliver",
            "source": source.display().to_string(),
            "output": destination.display().to_string(),
            "file_name": "nested/name.bin",
        }),
    );
    assert!(refused.contains("plain file name"), "{refused}");
    let refused = server.fails("network_delivery", json!({ "action": "teleport" }));
    assert!(
        refused.contains("Unknown network delivery action"),
        "{refused}"
    );
    let refused = server.fails(
        "memory_budget",
        json!({ "action": "configure", "mode": "warp" }),
    );
    assert!(refused.contains("Unknown memory budget mode"), "{refused}");

    // Item 2 over --serve: ceiling_bytes never overwrites measured.system_total,
    // and status re-measures live host MemAvailable across calls.
    let one_gib: u64 = 1_073_741_824;
    let capped = server.call(
        "memory_budget",
        json!({ "action": "ceiling", "ceiling_bytes": one_gib }),
    );
    assert_eq!(capped["status"]["ceiling_bytes"], json!(one_gib));
    assert_eq!(capped["status"]["system_ceiling"], json!(one_gib));
    #[cfg(target_os = "linux")]
    {
        let (mem_total, _) = host_meminfo_bytes();
        assert_eq!(
            capped["status"]["measured"]["system_total"],
            json!(mem_total)
        );
        let before = server.call("memory_budget", json!({ "action": "status" }));
        assert_eq!(before["measured"]["system_total"], json!(mem_total));
        // Allocate and touch real pages in this process so host MemAvailable moves,
        // then confirm --serve re-measures rather than returning a frozen snapshot.
        let mut pressure = vec![0u8; 48 * 1024 * 1024];
        for chunk in pressure.chunks_mut(4096) {
            chunk[0] = 0xA5;
        }
        let (_, proc_avail_under_pressure) = host_meminfo_bytes();
        let during = server.call("memory_budget", json!({ "action": "status" }));
        let during_avail = during["measured"]["system_available"].as_u64().unwrap();
        let before_avail = before["measured"]["system_available"].as_u64().unwrap();
        assert_ne!(
            during_avail, before_avail,
            "served status must re-measure MemAvailable instead of staying frozen"
        );
        let diff = during_avail.abs_diff(proc_avail_under_pressure);
        assert!(
            diff < 256 * 1024 * 1024,
            "served MemAvailable ({during_avail}) drifted far from /proc/meminfo ({proc_avail_under_pressure})"
        );
        drop(pressure);
    }

    // Item 8 over --serve: unknown fields are rejected with isError:true.
    let _ = server.fails(
        "memory_budget",
        json!({ "action": "status", "bogus_field": 1 }),
    );
    let _ = server.fails(
        "memory_budget",
        json!({ "input": { "action": "status", "bogus_field": 1 } }),
    );
    let _ = server.fails(
        "network_delivery",
        json!({
            "action": "deliver",
            "source": source.display().to_string(),
            "output": destination.display().to_string(),
            "bogus": 1,
        }),
    );

    // Item 9 over --serve: empty load name, missing reserve_bytes, and tampered verify fail honestly.
    let _ = server.fails(
        "memory_budget",
        json!({ "action": "load", "name": "", "system_bytes": 4096 }),
    );
    let _ = server.fails(
        "memory_budget",
        json!({ "action": "load", "name": "   ", "system_bytes": 4096 }),
    );
    let _ = server.fails("memory_budget", json!({ "action": "reserve" }));
    let _ = server.fails("memory_budget", json!({ "action": "ceiling" }));

    fs::write(destination.join("rpc.bin"), vec![0xFFu8; 4096]).unwrap();
    let failed_verify = server.fails(
        "network_delivery",
        json!({ "action": "verify", "output": destination.display().to_string() }),
    );
    let failed_verify: Value =
        serde_json::from_str(&failed_verify).expect("failed verify returns JSON");
    assert_eq!(failed_verify["failed"], json!(1));
}

#[test]
fn saved_memory_budget_governs_pipeline_batch_accelerator_and_capture_ring() {
    let scratch = Scratch::new("budget-governs-engines");
    let data = scratch.data();
    seed_settings(&data, None);

    // Real MPEG-2 source clip for --pipeline.
    let clip = scratch.path().join("source.m2v");
    fs::write(
        &clip,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();

    // Real PPM frame for --accel-bench.
    let ppm = scratch.path().join("frame.ppm");
    fs::write(
        &ppm,
        b"P6\n2 2\n255\n\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\xc0",
    )
    .unwrap();

    // Real WAV source for replay_save.
    let wav = scratch.path().join("tone.wav");
    write_test_wave(&wav);

    // 1. Save a 1-byte ceiling: real pipeline, batch queue, accelerator bench,
    //    and capture ring must all enforce it.
    settings_set(&data, "memory_budget.ceiling_bytes=1");

    let blocked_out = scratch.path().join("blocked.mp4");
    let err = cli_fails(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            blocked_out.to_str().unwrap(),
            "living-room-1080p",
            "--cpu",
        ],
        &[],
    );
    assert!(err.contains("budget allows 1"), "{err}");
    assert!(
        !blocked_out.exists(),
        "pipeline must not write output when budget refuses"
    );

    let queue_status = cli_ok(&data, &["--batch-queue-status"], &[]);
    assert_eq!(queue_status["budget"]["ceiling_bytes"], json!(1));

    let bench_out = scratch.path().join("bench-blocked");
    let bench_err = cli_fails(
        &data,
        &[
            "--accel-bench",
            ppm.to_str().unwrap(),
            "--out",
            bench_out.to_str().unwrap(),
            "--scale",
            "2",
        ],
        &[],
    );
    assert!(bench_err.contains("1 allowed"), "{bench_err}");

    {
        let server = Server::start(&data);
        server.handshake();
        let studio = server.call("studio_status", json!({}));
        assert_eq!(studio["replay"]["budget_bytes"], json!(1));
        let replay_err = server.fails(
            "replay_save",
            json!({
                "duration_seconds": 1,
                "name": "blocked-replay",
                "source_wav": wav.display().to_string(),
            }),
        );
        assert!(replay_err.contains("1 allowed"), "{replay_err}");
    }

    // 2. Restore Automatic ceiling: pipeline, accelerator bench, and capture ring succeed,
    //    and switching to Performance mode raises the ceiling on real runs.
    settings_set(&data, "memory_budget.ceiling_bytes=0");
    settings_set(&data, "memory_budget.mode=standard");

    let std_out = scratch.path().join("standard.mp4");
    let std_report = cli_ok(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            std_out.to_str().unwrap(),
            "living-room-1080p",
            "--cpu",
        ],
        &[],
    );
    assert!(std_out.is_file());
    let std_ceiling = std_report["ceiling_system"].as_u64().unwrap();
    #[cfg(target_os = "linux")]
    {
        let (mem_total, _) = host_meminfo_bytes();
        assert_eq!(std_ceiling, mem_total / 2);
    }

    settings_set(&data, "memory_budget.mode=performance");
    let perf_out = scratch.path().join("performance.mp4");
    let perf_report = cli_ok(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            perf_out.to_str().unwrap(),
            "living-room-1080p",
            "--cpu",
        ],
        &[],
    );
    assert!(perf_out.is_file());
    let perf_ceiling = perf_report["ceiling_system"].as_u64().unwrap();
    assert!(
        perf_ceiling > std_ceiling,
        "Performance ceiling ({perf_ceiling}) should exceed Standard ({std_ceiling})"
    );

    let bench_ok_dir = scratch.path().join("bench-ok");
    let bench_res = cli_ok(
        &data,
        &[
            "--accel-bench",
            ppm.to_str().unwrap(),
            "--out",
            bench_ok_dir.to_str().unwrap(),
            "--scale",
            "2",
        ],
        &[],
    );
    assert!(bench_res["output"].as_str().is_some());

    {
        let server = Server::start(&data);
        server.handshake();
        let studio_perf = server.call("studio_status", json!({}));
        assert_eq!(studio_perf["replay"]["resource_mode"], json!("Performance"));
        let perf_ring_budget = studio_perf["replay"]["budget_bytes"].as_u64().unwrap();
        assert!(
            perf_ring_budget > (256u64 << 20),
            "Performance capture ring budget ({perf_ring_budget}) should rise above 256 MiB Standard baseline"
        );
        // Selecting Standard per capture ring via replay_save switches the ring back to Standard.
        let saved_clip = server.call(
            "replay_save",
            json!({
                "duration_seconds": 1,
                "name": "std-ring-clip",
                "source_wav": wav.display().to_string(),
                "resource_mode": "standard",
            }),
        );
        assert!(Path::new(saved_clip["saved"].as_str().unwrap()).is_file());
        let studio_std = server.call("studio_status", json!({}));
        assert_eq!(studio_std["replay"]["resource_mode"], json!("Standard"));
        assert_eq!(studio_std["replay"]["budget_bytes"], json!(256u64 << 20));
    }
}

#[test]
fn settings_describe_lists_the_delivery_and_budget_controls() {
    let scratch = Scratch::new("settings-describe");
    let data = scratch.data();
    let rows = cli_ok(&data, &["--settings-describe"], &[]);
    let rows = rows.as_array().expect("the describe answer is an array");
    let find = |key: &str| {
        rows.iter()
            .find(|row| row["key"] == json!(key))
            .unwrap_or_else(|| panic!("the describe answer lists {key}"))
    };
    let chunk = find("network_delivery.chunk_bytes");
    assert_eq!(chunk["value"], json!(1_048_576));
    assert_eq!(chunk["unit"], json!("bytes"));
    let attempts = find("network_delivery.max_attempts");
    assert_eq!(attempts["value"], json!(5));
    let backoff = find("network_delivery.retry_backoff_ms");
    assert_eq!(backoff["value"], json!(250));
    assert_eq!(backoff["unit"], json!("milliseconds"));
    let reserve = find("network_delivery.reserve_bytes");
    assert_eq!(reserve["value"], json!(64u64 << 20));
    let mode = find("memory_budget.mode");
    assert_eq!(mode["value"], json!("standard"));
    assert_eq!(mode["unit"], json!("choice"));
    let ceiling = find("memory_budget.ceiling_bytes");
    assert_eq!(ceiling["value"], json!(0));
    assert_eq!(ceiling["unit"], json!("bytes"));
    let budget_reserve = find("memory_budget.reserve_bytes");
    assert_eq!(budget_reserve["value"], json!(2u64 << 30));
    let delivery = find("network_delivery");
    assert_eq!(delivery["value"], json!("{}"));
    let budget = find("memory_budget");
    assert_eq!(budget["value"], json!("{}"));
}

#[test]
fn yolo_cli_flags_runtime_caps_and_standard_restore() {
    let scratch = Scratch::new("yolo-cli-runtime");
    let data = scratch.data();
    seed_settings(&data, None);
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
        .max(1);

    // 1. CLI flags: --memory-budget-mode yolo, --memory-budget-mode=yolo, and --yolo shorthand.
    for args in [
        vec!["--memory-budget-mode", "yolo", "--memory-budget-status"],
        vec!["--memory-budget-mode=yolo", "--memory-budget-status"],
        vec!["--yolo", "--memory-budget-status"],
        vec!["--memory-budget-status", "--yolo"],
    ] {
        let status = cli_ok(&data, &args, &[]);
        assert_eq!(status["mode"], json!("YOLO"), "{args:?}");
        assert_eq!(status["system_ceiling"], json!(u64::MAX), "{args:?}");
        assert_eq!(status["accelerator_ceiling"], json!(u64::MAX), "{args:?}");
        assert_eq!(status["combined_ceiling"], json!(u64::MAX), "{args:?}");
        assert_eq!(status["effective_reserve_bytes"], json!(0), "{args:?}");
        assert_eq!(
            status["runtime"]["software_caps_lifted"],
            json!(true),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["queue_memory_capped"],
            json!(false),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["accelerators_uncapped"],
            json!(true),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["replay_ring_bytes"],
            json!(u64::MAX),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["io_chunk_bytes"],
            json!(16u64 << 20),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["io_sync_each_chunk"],
            json!(false),
            "{args:?}"
        );
        assert_eq!(
            status["runtime"]["parallel_encodes"],
            json!(host_cores),
            "{args:?}"
        );
    }

    // Strict CLI flag refusals: unknown mode, missing value, duplicates, and conflicts.
    for bad_args in [
        vec!["--memory-budget-mode", "warp", "--memory-budget-status"],
        vec!["--memory-budget-mode=turbo", "--memory-budget-status"],
        vec!["--memory-budget-mode", "--memory-budget-status"],
        vec!["--yolo", "--yolo", "--memory-budget-status"],
        vec![
            "--memory-budget-mode",
            "standard",
            "--yolo",
            "--memory-budget-status",
        ],
    ] {
        let err = cli_fails(&data, &bad_args, &[]);
        assert!(!err.is_empty(), "expected error for {bad_args:?}");
    }

    // Real MPEG-2 source clip, PPM frame, and 2.3 MiB delivery payload.
    let clip = scratch.path().join("source.m2v");
    fs::write(
        &clip,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    let ppm = scratch.path().join("frame.ppm");
    fs::write(
        &ppm,
        b"P6\n2 2\n255\n\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\xc0",
    )
    .unwrap();

    // 2. Save tight software caps: 1-byte memory ceiling + render.workers=1.
    settings_set(&data, "memory_budget.ceiling_bytes=1");
    settings_set(&data, "render.workers=1");

    // Standard refuses pipeline and accel-bench under the 1-byte cap, and caps render_queue to 1 worker.
    let blocked_mp4 = scratch.path().join("blocked.mp4");
    let err = cli_fails(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            blocked_mp4.to_str().unwrap(),
            "living-room-1080p",
            "--cpu",
        ],
        &[],
    );
    assert!(err.contains("budget allows 1"), "{err}");
    assert!(!blocked_mp4.exists());

    let bench_blocked = scratch.path().join("bench-blocked");
    let err = cli_fails(
        &data,
        &[
            "--accel-bench",
            ppm.to_str().unwrap(),
            "--out",
            bench_blocked.to_str().unwrap(),
            "--scale",
            "2",
        ],
        &[],
    );
    assert!(err.contains("1 allowed"), "{err}");

    let std_queue = cli_ok(&data, &["--batch-queue-status"], &[]);
    assert_eq!(std_queue["budget"]["ceiling_bytes"], json!(1));

    let std_render_out = scratch.path().join("render-std.mp4");
    let std_render = cli_ok(
        &data,
        &[
            "--render-queue",
            "render",
            &json!({
                "source": clip.display().to_string(),
                "output": std_render_out.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(std_render["workers"], json!(1));
    assert!(std_render_out.is_file());

    // 3. YOLO lifts EVERY cap on real runs: pipeline, accel-bench, batch-queue, render-queue, and delivery I/O.
    let yolo_mp4 = scratch.path().join("yolo.mp4");
    let yolo_pipe = cli_ok(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            yolo_mp4.to_str().unwrap(),
            "living-room-1080p",
            "--cpu",
            "--yolo",
        ],
        &[],
    );
    assert!(yolo_mp4.is_file());
    assert_eq!(yolo_pipe["ceiling_system"], json!(u64::MAX));

    // Conflicting --standard and --yolo on --pipeline must fail cleanly.
    let conflict_mp4 = scratch.path().join("conflict.mp4");
    let conflict_err = cli_fails(
        &data,
        &[
            "--pipeline",
            clip.to_str().unwrap(),
            conflict_mp4.to_str().unwrap(),
            "living-room-1080p",
            "--standard",
            "--yolo",
        ],
        &[],
    );
    assert!(conflict_err.contains("Conflicting"), "{conflict_err}");

    let bench_yolo = scratch.path().join("bench-yolo");
    let bench_ok = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "yolo",
            "--accel-bench",
            ppm.to_str().unwrap(),
            "--out",
            bench_yolo.to_str().unwrap(),
            "--scale",
            "2",
        ],
        &[],
    );
    assert!(Path::new(bench_ok["output"].as_str().unwrap()).is_file());

    let yolo_queue = cli_ok(&data, &["--yolo", "--batch-queue-status"], &[]);
    assert_eq!(yolo_queue["budget"]["ceiling_bytes"], json!(u64::MAX));

    let yolo_render_out = scratch.path().join("render-yolo.mp4");
    let yolo_render = cli_ok(
        &data,
        &[
            "--yolo",
            "--render-queue",
            "render",
            &json!({
                "source": clip.display().to_string(),
                "output": yolo_render_out.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(yolo_render["workers"], json!(host_cores));
    assert!(yolo_render_out.is_file());

    // Delivery I/O: 2.3 MiB file splits into 3x 1 MiB chunks in Standard, 1x 16 MiB chunk in YOLO.
    let dest = scratch.path().join("delivery-dest");
    fs::create_dir_all(&dest).unwrap();
    let payload = source_bytes(2_300_000);
    let payload_path = scratch.path().join("payload.bin");
    fs::write(&payload_path, &payload).unwrap();
    let digest = sha256_hex(&payload);

    let std_delivery = cli_ok(
        &data,
        &[
            "--deliver-network",
            payload_path.to_str().unwrap(),
            dest.to_str().unwrap(),
            "std-payload.bin",
        ],
        &[],
    );
    assert_eq!(std_delivery["verified"], json!(true));
    assert_eq!(std_delivery["digest"], json!(digest));
    assert_eq!(std_delivery["chunks"], json!(3));

    let yolo_delivery = cli_ok(
        &data,
        &[
            "--yolo",
            "--deliver-network",
            payload_path.to_str().unwrap(),
            dest.to_str().unwrap(),
            "yolo-payload.bin",
        ],
        &[],
    );
    assert_eq!(yolo_delivery["verified"], json!(true));
    assert_eq!(yolo_delivery["digest"], json!(digest));
    assert_eq!(yolo_delivery["chunks"], json!(1));
    assert_eq!(fs::read(dest.join("yolo-payload.bin")).unwrap(), payload);

    // 4. Persisting YOLO via --settings-set and switching back to Standard restores the 50% budget.
    settings_set(&data, "memory_budget.ceiling_bytes=0");
    let saved_yolo = settings_set(&data, "memory_budget.mode=yolo");
    assert_eq!(saved_yolo["value"], json!("yolo"));
    let yolo_status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(yolo_status["mode"], json!("YOLO"));
    assert_eq!(yolo_status["system_ceiling"], json!(u64::MAX));

    settings_set(&data, "memory_budget.mode=standard");
    let restored_status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(restored_status["mode"], json!("Standard"));
    assert_eq!(
        restored_status["runtime"]["software_caps_lifted"],
        json!(false)
    );
    assert_eq!(
        restored_status["runtime"]["io_chunk_bytes"],
        json!(1u64 << 20)
    );
    let expected_std_encodes = disc_library::memory_budget::auto_parallel_encodes(
        disc_library::memory_budget::ResourceMode::Standard,
        host_cores as usize,
    );
    assert_eq!(
        restored_status["runtime"]["parallel_encodes"],
        json!(expected_std_encodes)
    );
    #[cfg(target_os = "linux")]
    {
        let (mem_total, _) = host_meminfo_bytes();
        assert_eq!(restored_status["system_ceiling"], json!(mem_total / 2));
    }
}

#[test]
fn yolo_serve_mcp_dotted_rpc_zero_split_brain_and_strict_validation() {
    let scratch = Scratch::new("yolo-serve-rpc");
    let data = scratch.data();
    seed_settings(&data, None);
    let wav = scratch.path().join("tone.wav");
    write_test_wave(&wav);

    let server = Server::start(&data);
    server.handshake();

    // 1. MCP settings_set -> "yolo" updates settings_get, dotted settings.get,
    //    memory_budget, studio_status, AND fresh CLI --memory-budget-status with zero split-brain.
    let set_mcp = server.call(
        "settings_set",
        json!({ "key": "memory_budget.mode", "value": "yolo" }),
    );
    assert_eq!(set_mcp["value"], json!("yolo"));

    let get_mcp = server.call("settings_get", json!({ "key": "memory_budget.mode" }));
    assert_eq!(get_mcp["value"], json!("yolo"));

    let get_dotted = server.rpc("settings.get", json!({ "key": "memory_budget.mode" }));
    assert_eq!(get_dotted["value"], json!("yolo"));

    let budget_status = server.call("memory_budget", json!({ "action": "status" }));
    assert_eq!(budget_status["mode"], json!("YOLO"));
    assert_eq!(budget_status["system_ceiling"], json!(u64::MAX));
    assert_eq!(budget_status["accelerator_ceiling"], json!(u64::MAX));
    assert_eq!(
        budget_status["runtime"]["software_caps_lifted"],
        json!(true)
    );

    let studio_yolo = server.call("studio_status", json!({}));
    assert_eq!(studio_yolo["replay"]["resource_mode"], json!("YOLO"));
    assert_eq!(studio_yolo["replay"]["budget_bytes"], json!(u64::MAX));

    let cli_status = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(cli_status["mode"], json!("YOLO"));
    assert_eq!(cli_status["system_ceiling"], json!(u64::MAX));

    // Oversized module loads cleanly in YOLO (exceeding host RAM & VRAM) with zero eviction.
    let loaded = server.call(
        "memory_budget",
        json!({
            "action": "load",
            "name": "yolo-giant",
            "system_bytes": 512u64 << 30,
            "accelerator_bytes": 64u64 << 30,
        }),
    );
    assert_eq!(loaded["name"], json!("yolo-giant"));
    assert_eq!(loaded["evicted"], json!([]));
    assert_eq!(loaded["resident_system"], json!(512u64 << 30));

    // 2. Dotted settings.set -> "standard" immediately restores Standard (50% ceiling,
    //    256 MiB replay ring) across every surface and evicts the oversized module.
    let set_dotted = server.rpc(
        "settings.set",
        json!({ "key": "memory_budget.mode", "value": "standard" }),
    );
    assert_eq!(set_dotted["value"], json!("standard"));

    assert_eq!(
        server.call("settings_get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("standard")
    );
    assert_eq!(
        server.rpc("settings.get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("standard")
    );
    let back_status = server.call("memory_budget", json!({ "action": "status" }));
    assert_eq!(back_status["mode"], json!("Standard"));
    assert_eq!(back_status["modules"], json!([]));
    #[cfg(target_os = "linux")]
    {
        let (mem_total, _) = host_meminfo_bytes();
        assert_eq!(back_status["system_ceiling"], json!(mem_total / 2));
    }
    let studio_std = server.call("studio_status", json!({}));
    assert_eq!(studio_std["replay"]["resource_mode"], json!("Standard"));
    assert_eq!(studio_std["replay"]["budget_bytes"], json!(256u64 << 20));
    assert_eq!(
        cli_ok(&data, &["--memory-budget-status"], &[])["mode"],
        json!("Standard")
    );

    // 3. memory_budget configure -> "yolo" ALSO persists to studio.json (zero split-brain!).
    let configured = server.call(
        "memory_budget",
        json!({ "action": "configure", "mode": "yolo" }),
    );
    assert_eq!(configured["mode"], json!("YOLO"));
    assert_eq!(configured["ceiling_system"], json!(u64::MAX));
    assert_eq!(
        server.call("settings_get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("yolo")
    );
    assert_eq!(
        server.rpc("settings.get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("yolo")
    );
    assert_eq!(
        server.call("studio_status", json!({}))["replay"]["resource_mode"],
        json!("YOLO")
    );
    assert_eq!(
        cli_ok(&data, &["--memory-budget-status"], &[])["mode"],
        json!("YOLO")
    );

    // 4. replay_save with resource_mode: "yolo" lifts even a 1-byte saved ceiling.
    server.call(
        "memory_budget",
        json!({ "action": "configure", "mode": "standard", "ceiling_bytes": 1 }),
    );
    let blocked_replay = server.fails(
        "replay_save",
        json!({
            "duration_seconds": 1,
            "name": "std-blocked-clip",
            "source_wav": wav.display().to_string(),
        }),
    );
    assert!(blocked_replay.contains("1 allowed"), "{blocked_replay}");

    let yolo_clip = server.call(
        "replay_save",
        json!({
            "duration_seconds": 1,
            "name": "yolo-clip",
            "source_wav": wav.display().to_string(),
            "resource_mode": "yolo",
        }),
    );
    assert!(Path::new(yolo_clip["saved"].as_str().unwrap()).is_file());
    assert_eq!(
        server.call("studio_status", json!({}))["replay"]["resource_mode"],
        json!("YOLO")
    );

    // 5. Strict validation over --serve: reject unknown modes, wrong JSON types, unknown fields.
    for bad_args in [
        json!({ "key": "memory_budget.mode", "value": "turbo" }),
        json!({ "key": "memory_budget.mode", "value": 123 }),
        json!({ "key": "memory_budget.mode", "value": true }),
        json!({ "key": "memory_budget.mode", "value": "yolo", "extra": 1 }),
    ] {
        let _ = server.fails("settings_set", bad_args.clone());
        let (http, resp) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "settings.set",
            "params": bad_args,
        }));
        assert_eq!(http, 200);
        assert!(
            resp.get("error").is_some(),
            "settings.set must reject {resp}"
        );
    }
    let (_, bad_get) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 100,
        "method": "settings.get",
        "params": { "key": "memory_budget.mode", "bogus": 1 },
    }));
    assert!(
        bad_get.get("error").is_some(),
        "settings.get must reject unknown fields: {bad_get}"
    );

    // Dotted settings.describe accepts {} and rejects unknown fields with -32602.
    let described = server.rpc("settings.describe", json!({}));
    assert!(
        described.is_array(),
        "settings.describe returns descriptor array: {described}"
    );
    let (http_desc, bad_desc) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "settings.describe",
        "params": { "bogus": 1 },
    }));
    assert_eq!(http_desc, 200);
    assert_eq!(
        bad_desc["error"]["code"],
        json!(-32602),
        "settings.describe must reject unknown fields: {bad_desc}"
    );

    // Dotted settings.set wrong type gives a clear type error message (not document parse wording).
    let (_, bad_type_set) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 102,
        "method": "settings.set",
        "params": { "key": "memory_budget.mode", "value": 5 },
    }));
    let bad_type_msg = bad_type_set["error"]["message"].as_str().unwrap_or("");
    assert!(bad_type_msg.contains("expects text"), "{bad_type_set}");

    // Consistent canonical lowercase mode handling across all surfaces: uppercase "YOLO" is rejected everywhere.
    let _ = server.fails(
        "settings_set",
        json!({ "key": "memory_budget.mode", "value": "YOLO" }),
    );
    let (_, bad_case_set) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 103,
        "method": "settings.set",
        "params": { "key": "memory_budget.mode", "value": "YOLO" },
    }));
    assert!(
        bad_case_set.get("error").is_some(),
        "settings.set must reject uppercase YOLO: {bad_case_set}"
    );
    let _ = server.fails(
        "memory_budget",
        json!({ "action": "configure", "mode": "YOLO" }),
    );
    let _ = server.fails(
        "memory_budget",
        json!({ "action": "policy", "mode": "YOLO" }),
    );
    let _ = server.fails(
        "replay_save",
        json!({
            "duration_seconds": 1,
            "name": "bad-case",
            "source_wav": wav.display().to_string(),
            "resource_mode": "YOLO",
        }),
    );
    let _ = cli_fails(
        &data,
        &["--memory-budget-mode", "YOLO", "--memory-budget-status"],
        &[],
    );
    let _ = cli_fails(
        &data,
        &["--memory-budget", r#"{"action":"configure","mode":"YOLO"}"#],
        &[],
    );

    for bad_budget in [
        json!({ "action": "configure", "mode": "warp" }),
        json!({ "action": "configure", "mode": 123 }),
        json!({ "action": "configure", "mode": true }),
        json!({ "action": "policy", "mode": 42 }),
        json!({ "action": "configure", "mode": "yolo", "bogus": 1 }),
    ] {
        let _ = server.fails("memory_budget", bad_budget);
    }

    drop(server);

    // 6. Launch --serve with --yolo CLI flag: starts in YOLO across all endpoints,
    //    and dotted settings.set -> "standard" supersedes it with zero split-brain.
    let cli_data = scratch.path().join("serve-cli-yolo-data");
    fs::create_dir_all(&cli_data).unwrap();
    seed_settings(&cli_data, None);
    let port = free_port();
    let mut child = command(&cli_data, &["--yolo", "--serve", &port.to_string()], &[])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("server starts with --yolo");
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    assert!(line.trim().starts_with("http://127.0.0.1:"), "{line}");
    let key = fs::read_to_string(cli_data.join("server.key")).unwrap();
    let yolo_server = Server {
        port,
        key: key.trim().to_string(),
        child,
    };
    yolo_server.handshake();
    assert_eq!(
        yolo_server.call("memory_budget", json!({ "action": "status" }))["mode"],
        json!("YOLO")
    );
    assert_eq!(
        yolo_server.call("settings_get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("yolo")
    );
    assert_eq!(
        yolo_server.rpc("settings.get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("yolo")
    );
    yolo_server.rpc(
        "settings.set",
        json!({ "key": "memory_budget.mode", "value": "standard" }),
    );
    assert_eq!(
        yolo_server.call("memory_budget", json!({ "action": "status" }))["mode"],
        json!("Standard")
    );
    assert_eq!(
        yolo_server.rpc("settings.get", json!({ "key": "memory_budget.mode" }))["value"],
        json!("standard")
    );

    // 7. Verify both .dzv3 widget declarations include yolo and self-verify content_digest.
    for rel in [
        "design/widgets/widget.disc-library.operations.dzv3",
        "design/widgets/widget.disc-library.memory-budget.dzv3",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        let raw = fs::read_to_string(&path).expect("read dzv3");
        assert!(raw.contains("yolo"), "{rel} must declare yolo");
        let doc: Value = serde_json::from_str(&raw).expect("parse dzv3");
        let declared = doc["content_digest"].as_str().expect("content_digest");
        let mut body = doc.clone();
        body.as_object_mut().unwrap().remove("content_digest");
        let canonical = serde_json::to_string(&body).unwrap();
        let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
        assert_eq!(declared, computed, "{rel} content_digest mismatch");
    }
}

#[test]
fn workload_scheduler_accel_kernels_three_modes_and_all_consumers_yolo_walk() {
    let scratch = Scratch::new("scheduler-kernels-three-modes");
    let data = scratch.data();
    seed_settings(&data, None);

    // Measure host Standard and Performance ceilings from --memory-budget-status.
    let std_budget = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(std_budget["mode"], json!("Standard"));
    let total_bytes = std_budget["measured"]["system_total"].as_u64().unwrap();
    let std_ceiling = std_budget["system_ceiling"].as_u64().unwrap();
    assert_eq!(std_ceiling, total_bytes / 2);

    settings_set(&data, "memory_budget.mode=performance");
    let perf_budget = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(perf_budget["mode"], json!("Performance"));
    let perf_ceiling = perf_budget["system_ceiling"].as_u64().unwrap();
    assert!(
        perf_ceiling > std_ceiling,
        "perf={perf_ceiling} std={std_ceiling}"
    );

    // 1. workload_scheduler across all 3 saved modes + --yolo override.
    settings_set(&data, "memory_budget.mode=standard");
    let ws_std = cli_ok(&data, &["--workload-scheduler", "{}"], &[]);
    assert_eq!(ws_std["budget"]["mode"], json!("standard"));
    assert_eq!(ws_std["budget"]["system_ceiling_bytes"], json!(std_ceiling));

    // Standard refuses 200000x200000 (480 GB per sample) as CPU (over budget).
    let ws_std_huge_err = cli_fails(
        &data,
        &[
            "--workload-scheduler",
            r#"{"action":"schedule","width":200000,"height":200000}"#,
        ],
        &[],
    );
    assert!(
        ws_std_huge_err.contains("over budget"),
        "Standard must refuse 200000x200000 workload_scheduler: {ws_std_huge_err}"
    );

    // Compute a square FP16 3-channel workload whose per-sample footprint
    // (2 * 3 * w * w * 2 = 12 * w^2 bytes) sits strictly between Standard's
    // 50% ceiling and Performance's elevated ceiling.
    let target_mid_bytes = std_ceiling + (perf_ceiling - std_ceiling) / 2;
    let mid_side = (((target_mid_bytes as f64) / 12.0).sqrt() as u64).max(16);
    let mid_payload = json!({
        "action": "schedule",
        "width": mid_side,
        "height": mid_side,
        "channels": 3,
        "preferred": "cpu",
    })
    .to_string();
    let ws_std_mid_err = cli_fails(&data, &["--workload-scheduler", &mid_payload], &[]);
    assert!(ws_std_mid_err.contains("over budget"), "{ws_std_mid_err}");

    // Saved Performance: exposes mode="performance" and perf_ceiling, admits mid workload,
    // still refuses 200000x200000 (480 GB > perf_ceiling on typical hosts; if host RAM > 500 GB skip huge refusal).
    settings_set(&data, "memory_budget.mode=performance");
    let ws_perf = cli_ok(&data, &["--workload-scheduler", "{}"], &[]);
    assert_eq!(ws_perf["budget"]["mode"], json!("performance"));
    assert_eq!(
        ws_perf["budget"]["system_ceiling_bytes"],
        json!(perf_ceiling)
    );
    let ws_perf_mid = cli_ok(&data, &["--workload-scheduler", &mid_payload], &[]);
    assert_eq!(ws_perf_mid["selected"], json!("CPU"));
    assert_eq!(ws_perf_mid["schedule"]["budget_bytes"], json!(perf_ceiling));
    if 480_000_000_000u64 > perf_ceiling {
        let ws_perf_huge_err = cli_fails(
            &data,
            &[
                "--workload-scheduler",
                r#"{"action":"schedule","width":200000,"height":200000}"#,
            ],
            &[],
        );
        assert!(
            ws_perf_huge_err.contains("over budget"),
            "{ws_perf_huge_err}"
        );
    }

    // Saved YOLO: exposes mode="yolo" and u64::MAX, and schedules 200000x200000 cleanly.
    settings_set(&data, "memory_budget.mode=yolo");
    let ws_yolo = cli_ok(&data, &["--workload-scheduler", "{}"], &[]);
    assert_eq!(ws_yolo["budget"]["mode"], json!("yolo"));
    assert_eq!(ws_yolo["budget"]["system_ceiling_bytes"], json!(u64::MAX));
    let ws_yolo_huge = cli_ok(
        &data,
        &[
            "--workload-scheduler",
            r#"{"action":"schedule","width":200000,"height":200000,"preferred":"cpu"}"#,
        ],
        &[],
    );
    assert_eq!(ws_yolo_huge["budget"]["mode"], json!("yolo"));
    assert_eq!(ws_yolo_huge["selected"], json!("CPU"));
    assert_eq!(ws_yolo_huge["schedule"]["budget_bytes"], json!(u64::MAX));
    assert!(
        ws_yolo_huge["schedule"]["total_dispatches"]
            .as_u64()
            .unwrap()
            > 0
    );

    // --yolo CLI flag overrides saved Standard without rewriting studio.json.
    settings_set(&data, "memory_budget.mode=standard");
    let ws_flag_yolo = cli_ok(
        &data,
        &[
            "--yolo",
            "--workload-scheduler",
            r#"{"action":"schedule","width":200000,"height":200000,"preferred":"cpu"}"#,
        ],
        &[],
    );
    assert_eq!(ws_flag_yolo["budget"]["mode"], json!("yolo"));
    assert_eq!(ws_flag_yolo["selected"], json!("CPU"));
    assert_eq!(ws_flag_yolo["schedule"]["budget_bytes"], json!(u64::MAX));
    assert_eq!(
        cli_ok(&data, &["--workload-scheduler", "{}"], &[])["budget"]["mode"],
        json!("standard")
    );

    // 2. accel_kernels across all 3 saved modes + --yolo override.
    //    Scan exposes active mode and ceiling in all three modes.
    let ak_std_scan = cli_ok(&data, &["--accel-kernels", r#"{"action":"scan"}"#], &[]);
    assert_eq!(ak_std_scan["budget"]["mode"], json!("standard"));
    assert_eq!(
        ak_std_scan["budget"]["system_ceiling_bytes"],
        json!(std_ceiling)
    );

    // Standard refuses 200000x200000 (360 GB working set) at Standard's 50% ceiling.
    let ak_std_huge_err = cli_fails(
        &data,
        &[
            "--accel-kernels",
            r#"{"action":"dispatch","width":200000,"height":200000}"#,
        ],
        &[],
    );
    assert!(
        ak_std_huge_err.contains(&format!("exceeding the {std_ceiling}-byte memory ceiling")),
        "Standard must refuse at {std_ceiling}-byte ceiling: {ak_std_huge_err}"
    );

    // Performance exposes mode="performance" and refuses 200000x200000 at perf_ceiling (NOT std_ceiling).
    settings_set(&data, "memory_budget.mode=performance");
    let ak_perf_scan = cli_ok(&data, &["--accel-kernels", r#"{"action":"scan"}"#], &[]);
    assert_eq!(ak_perf_scan["budget"]["mode"], json!("performance"));
    assert_eq!(
        ak_perf_scan["budget"]["system_ceiling_bytes"],
        json!(perf_ceiling)
    );
    if 360_000_000_000u64 > perf_ceiling {
        let ak_perf_huge_err = cli_fails(
            &data,
            &[
                "--accel-kernels",
                r#"{"action":"dispatch","width":200000,"height":200000}"#,
            ],
            &[],
        );
        assert!(
            ak_perf_huge_err.contains(&format!("exceeding the {perf_ceiling}-byte memory ceiling")),
            "Performance must enforce {perf_ceiling}-byte ceiling (not Standard): {ak_perf_huge_err}"
        );
        assert!(
            !ak_perf_huge_err.contains(&std_ceiling.to_string()),
            "Performance must not report Standard ceiling: {ak_perf_huge_err}"
        );
    }

    // YOLO lifts the software ceiling completely:
    // (a) scan reports mode="yolo" and u64::MAX.
    settings_set(&data, "memory_budget.mode=yolo");
    let ak_yolo_scan = cli_ok(&data, &["--accel-kernels", r#"{"action":"scan"}"#], &[]);
    assert_eq!(ak_yolo_scan["budget"]["mode"], json!("yolo"));
    assert_eq!(
        ak_yolo_scan["budget"]["system_ceiling_bytes"],
        json!(u64::MAX)
    );

    // (b) 200000x200000 (360 GB) is NEVER refused by the 50% Standard ceiling or any
    //     software memory ceiling; on a host with < 360 GB RAM it recovers cleanly via
    //     fallible allocation (zero abort/crash).
    let ak_yolo_huge = run_cli(
        &data,
        &[
            "--accel-kernels",
            r#"{"action":"dispatch","width":200000,"height":200000}"#,
        ],
        &[],
    );
    let ak_yolo_huge_text = combined(&ak_yolo_huge);
    assert!(
        !ak_yolo_huge_text.contains("memory ceiling")
            && !ak_yolo_huge_text.contains(&std_ceiling.to_string()),
        "YOLO must never refuse accel_kernels on the Standard ceiling: {ak_yolo_huge_text}"
    );
    if !ak_yolo_huge.status.success() {
        assert!(
            ak_yolo_huge_text.contains("allocation failed"),
            "host exhaustion must report truthful allocation failure: {ak_yolo_huge_text}"
        );
    }

    // (c) With a configured 1 MB ceiling, a real 512x512 dispatch (2,359,296 bytes working set)
    //     is refused in Standard and Performance, and SUCCEEDS deterministically in saved YOLO and --yolo.
    settings_set(&data, "memory_budget.ceiling_bytes=1000000");
    settings_set(&data, "memory_budget.mode=standard");
    let ak_capped_std = cli_fails(
        &data,
        &[
            "--accel-kernels",
            r#"{"action":"dispatch","width":512,"height":512}"#,
        ],
        &[],
    );
    assert!(
        ak_capped_std.contains("exceeding the 1000000-byte memory ceiling"),
        "{ak_capped_std}"
    );
    settings_set(&data, "memory_budget.mode=performance");
    let ak_capped_perf = cli_fails(
        &data,
        &[
            "--accel-kernels",
            r#"{"action":"dispatch","width":512,"height":512}"#,
        ],
        &[],
    );
    assert!(
        ak_capped_perf.contains("exceeding the 1000000-byte memory ceiling"),
        "{ak_capped_perf}"
    );

    settings_set(&data, "memory_budget.mode=yolo");
    let ak_yolo_real = cli_ok(
        &data,
        &[
            "--accel-kernels",
            r#"{"action":"dispatch","width":512,"height":512}"#,
        ],
        &[],
    );
    assert_eq!(ak_yolo_real["budget"]["mode"], json!("yolo"));
    assert_eq!(
        ak_yolo_real["budget"]["system_ceiling_bytes"],
        json!(u64::MAX)
    );
    assert_eq!(ak_yolo_real["receipt"]["deterministic"], json!(true));

    // --yolo CLI flag over saved Standard + configured 1 MB ceiling also succeeds.
    settings_set(&data, "memory_budget.mode=standard");
    let ak_flag_real = cli_ok(
        &data,
        &[
            "--yolo",
            "--accel-kernels",
            r#"{"action":"dispatch","width":512,"height":512}"#,
        ],
        &[],
    );
    assert_eq!(ak_flag_real["budget"]["mode"], json!("yolo"));
    assert_eq!(ak_flag_real["receipt"]["deterministic"], json!(true));

    // 3. Walk EVERY budget consumer under YOLO and verify --serve parity + Standard restoration.
    settings_set(&data, "memory_budget.ceiling_bytes=0");
    settings_set(&data, "memory_budget.mode=yolo");
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);

    // Consumer A: memory_budget status & ledger
    let mb_yolo = cli_ok(&data, &["--memory-budget-status"], &[]);
    assert_eq!(mb_yolo["mode"], json!("YOLO"));
    assert_eq!(mb_yolo["system_ceiling"], json!(u64::MAX));
    assert_eq!(mb_yolo["effective_reserve_bytes"], json!(0));
    assert_eq!(mb_yolo["runtime"]["parallel_encodes"], json!(host_cores));
    assert_eq!(mb_yolo["runtime"]["replay_ring_bytes"], json!(u64::MAX));
    assert_eq!(
        mb_yolo["runtime"]["io_chunk_bytes"],
        json!(16 * 1024 * 1024)
    );
    assert_eq!(mb_yolo["runtime"]["software_caps_lifted"], json!(true));

    // Consumer B: batch_queue
    let bq_yolo = cli_ok(&data, &["--batch-queue-status"], &[]);
    assert_eq!(bq_yolo["budget"]["ceiling_bytes"], json!(u64::MAX));

    // Consumer C: network_delivery (2.3 MiB payload -> 1 chunk of 16 MiB in YOLO)
    let delivery_src = scratch.path().join("walk-payload.bin");
    let delivery_dest = scratch.path().join("walk-dest");
    fs::create_dir_all(&delivery_dest).unwrap();
    let payload_bytes = source_bytes(2_300_000);
    fs::write(&delivery_src, &payload_bytes).unwrap();
    let delivered = cli_ok(
        &data,
        &[
            "--deliver-network",
            delivery_src.to_str().unwrap(),
            delivery_dest.to_str().unwrap(),
            "walk-yolo.bin",
        ],
        &[],
    );
    assert_eq!(delivered["chunks"], json!(1));
    assert_eq!(delivered["digest"], json!(sha256_hex(&payload_bytes)));

    // Consumers D/E/F/G over live --serve: workload_scheduler, accel_kernels, studio_status replay ring, memory_budget
    let server = Server::start(&data);
    server.handshake();
    let rpc_ws = server.call(
        "workload_scheduler",
        json!({ "action": "schedule", "width": 200000, "height": 200000, "preferred": "cpu" }),
    );
    assert_eq!(rpc_ws["budget"]["mode"], json!("yolo"));
    assert_eq!(rpc_ws["selected"], json!("CPU"));
    assert_eq!(rpc_ws["schedule"]["budget_bytes"], json!(u64::MAX));

    let rpc_ak = server.call("accel_kernels", json!({ "action": "scan" }));
    assert_eq!(rpc_ak["budget"]["mode"], json!("yolo"));
    assert_eq!(rpc_ak["budget"]["system_ceiling_bytes"], json!(u64::MAX));

    let rpc_studio = server.call("studio_status", json!({}));
    assert_eq!(rpc_studio["replay"]["resource_mode"], json!("YOLO"));

    // Restore Standard via RPC and verify EVERY consumer immediately drops back to the 50% Standard ceiling.
    server.call(
        "settings_set",
        json!({ "key": "memory_budget.mode", "value": "standard" }),
    );
    let rpc_ws_std = server.call("workload_scheduler", json!({ "action": "status" }));
    assert_eq!(rpc_ws_std["budget"]["mode"], json!("standard"));
    assert_eq!(
        rpc_ws_std["budget"]["system_ceiling_bytes"],
        json!(std_ceiling)
    );

    let rpc_ak_std = server.call("accel_kernels", json!({ "action": "scan" }));
    assert_eq!(rpc_ak_std["budget"]["mode"], json!("standard"));
    assert_eq!(
        rpc_ak_std["budget"]["system_ceiling_bytes"],
        json!(std_ceiling)
    );

    let rpc_mb_std = server.call("memory_budget", json!({ "action": "status" }));
    assert_eq!(rpc_mb_std["mode"], json!("Standard"));
    assert_eq!(rpc_mb_std["system_ceiling"], json!(std_ceiling));

    drop(server);

    // Fresh CLI process confirms Standard restoration across all consumers.
    assert_eq!(
        cli_ok(&data, &["--memory-budget-status"], &[])["system_ceiling"],
        json!(std_ceiling)
    );
    assert_eq!(
        cli_ok(&data, &["--workload-scheduler", "{}"], &[])["budget"]["system_ceiling_bytes"],
        json!(std_ceiling)
    );
    assert_eq!(
        cli_ok(&data, &["--accel-kernels", r#"{"action":"scan"}"#], &[])["budget"]
            ["system_ceiling_bytes"],
        json!(std_ceiling)
    );
}

#[test]
fn saved_operation_defaults_three_surfaces_mcp_schemas_and_action_null_refusal() {
    let scratch = Scratch::new("operation-defaults-schemas-polish");
    let data = scratch.data();
    seed_settings(&data, None);

    let server = Server::start(&data);
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("tools array");

    // 1. MCP tools/list schemas for memory_budget, workload_scheduler, and accel_kernels
    //    must advertise additionalProperties: false and exact declared properties/types.
    let find_tool = |name: &str| -> &Value {
        tools
            .iter()
            .find(|t| t["name"] == json!(name))
            .unwrap_or_else(|| panic!("missing tool {name}"))
    };

    let mb_schema = &find_tool("memory_budget")["inputSchema"];
    assert_eq!(mb_schema["additionalProperties"], json!(false));
    assert_eq!(
        mb_schema["properties"],
        json!({
            "input": {"type": ["object", "string"]},
            "action": {"type": "string"},
            "mode": {"type": "string"},
            "ceiling_bytes": {"type": ["integer", "null"]},
            "reserve_bytes": {"type": "integer"},
            "name": {"type": "string"},
            "system_bytes": {"type": "integer"},
            "accelerator_bytes": {"type": "integer"}
        })
    );

    let ws_schema = &find_tool("workload_scheduler")["inputSchema"];
    assert_eq!(ws_schema["additionalProperties"], json!(false));
    assert_eq!(
        ws_schema["properties"],
        json!({
            "input": {"type": ["object", "string"]},
            "action": {"type": "string"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "channels": {"type": "integer"},
            "preferred": {"type": "string"}
        })
    );

    let ak_schema = &find_tool("accel_kernels")["inputSchema"];
    assert_eq!(ak_schema["additionalProperties"], json!(false));
    assert_eq!(
        ak_schema["properties"],
        json!({
            "input": {"type": ["object", "string"]},
            "action": {"type": "string"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "kernel": {"type": "string"},
            "tile_width": {"type": "integer"},
            "receipt_offset": {"type": "integer"},
            "job_id": {"type": "integer"},
            "tile_height": {"type": "integer"}
        })
    );

    // Unknown fields and mixed input+direct arguments are rejected on MCP tools/call
    // and direct JSON-RPC for all three operations.
    for (tool_name, mixed) in [
        ("memory_budget", json!({"input": {}, "mode": "yolo"})),
        ("workload_scheduler", json!({"input": {}, "width": 640})),
        ("accel_kernels", json!({"input": {}, "width": 64})),
    ] {
        let bogus_err = server.fails(tool_name, json!({"bogus": 1}));
        assert!(
            bogus_err.contains(&format!("Unknown {tool_name} field 'bogus'")),
            "{tool_name}: {bogus_err}"
        );
        let mixed_err = server.fails(tool_name, mixed);
        assert!(
            mixed_err.contains("Use either input or direct operation arguments"),
            "{tool_name}: {mixed_err}"
        );
        let (status, direct_rpc) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 77,
            "method": tool_name,
            "params": {"bogus": 1},
        }));
        assert_eq!(status, 200);
        assert_eq!(
            direct_rpc["error"]["code"],
            json!(-32602),
            "{tool_name}: {direct_rpc}"
        );
    }

    // 2. Saved operation_defaults validation for memory_budget, workload_scheduler,
    //    and accel_kernels across ALL THREE write surfaces:
    //    (a) CLI --settings-set
    //    (b) MCP tools/call settings_set
    //    (c) dotted JSON-RPC settings.set
    let assert_rejected_all_three_surfaces = |key: &str, bad_json: &str| {
        let cli_err = cli_fails(
            &data,
            &["--settings-set", &format!("{key}={bad_json}")],
            &[],
        );
        assert!(
            !cli_err.trim().is_empty(),
            "CLI must reject {key}={bad_json}"
        );

        let mcp_err = server.fails("settings_set", json!({ "key": key, "value": bad_json }));
        assert!(
            !mcp_err.trim().is_empty(),
            "MCP settings_set must reject {key}={bad_json}"
        );

        let (status, dotted_resp) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 88,
            "method": "settings.set",
            "params": { "key": key, "value": bad_json },
        }));
        assert_eq!(status, 200);
        assert_eq!(
            dotted_resp["error"]["code"],
            json!(-32602),
            "dotted settings.set must reject {key}={bad_json}: {dotted_resp}"
        );
    };

    for bad_mb in [
        r#"{"bogus":1}"#,
        r#"{"action":"status"}"#,
        r#"{"name":"fixture"}"#,
        r#"{"system_bytes":1024}"#,
        r#"{"accelerator_bytes":1024}"#,
        r#"{"mode":"YOLO"}"#,
        r#"{"mode":"Standard"}"#,
        r#"{"mode":"Performance"}"#,
        r#"{"mode":"turbo"}"#,
        r#"{"mode":"   "}"#,
        r#"{"mode":null}"#,
        r#"{"mode":123}"#,
        r#"{"ceiling_bytes":"abc"}"#,
        r#"{"ceiling_bytes":-1}"#,
        r#"{"ceiling_bytes":1.5}"#,
        r#"{"ceiling_bytes":true}"#,
        r#"{"reserve_bytes":-1}"#,
        r#"{"reserve_bytes":null}"#,
        r#"{"reserve_bytes":"abc"}"#,
        r#"{"reserve_bytes":1.5}"#,
        "not-json",
        "[]",
    ] {
        assert_rejected_all_three_surfaces("memory_budget", bad_mb);
    }

    for bad_ws in [
        r#"{"bogus":1}"#,
        r#"{"action":"status"}"#,
        r#"{"mode":"YOLO"}"#,
        r#"{"ceiling_bytes":"abc"}"#,
        r#"{"width":"abc"}"#,
        r#"{"width":0}"#,
        r#"{"width":-1}"#,
        r#"{"width":null}"#,
        r#"{"height":"abc"}"#,
        r#"{"height":0}"#,
        r#"{"channels":0}"#,
        r#"{"channels":-1}"#,
        r#"{"tile_width":-1}"#,
        r#"{"preferred":"CPU"}"#,
        r#"{"preferred":"NPU"}"#,
        r#"{"preferred":"GPU"}"#,
        r#"{"preferred":"AUTO"}"#,
        r#"{"preferred":"YOLO"}"#,
        r#"{"preferred":"dsp"}"#,
        r#"{"preferred":123}"#,
        r#"{"preferred":null}"#,
        "not-json",
    ] {
        assert_rejected_all_three_surfaces("workload_scheduler", bad_ws);
    }

    for bad_ak in [
        r#"{"bogus":1}"#,
        r#"{"action":"scan"}"#,
        r#"{"mode":"YOLO"}"#,
        r#"{"ceiling_bytes":"abc"}"#,
        r#"{"width":"abc"}"#,
        r#"{"width":0}"#,
        r#"{"width":-1}"#,
        r#"{"width":null}"#,
        r#"{"width":3000000000}"#,
        r#"{"height":"abc"}"#,
        r#"{"height":0}"#,
        r#"{"tile_width":-1}"#,
        r#"{"tile_width":0}"#,
        r#"{"tile_width":"abc"}"#,
        r#"{"tile_width":null}"#,
        r#"{"tile_height":-1}"#,
        r#"{"tile_height":0}"#,
        r#"{"kernel":"LANCZOS3"}"#,
        r#"{"kernel":"Nearest"}"#,
        r#"{"kernel":"YOLO"}"#,
        r#"{"kernel":123}"#,
        r#"{"kernel":null}"#,
        "not-json",
    ] {
        assert_rejected_all_three_surfaces("accel_kernels", bad_ak);
    }

    // Confirm none of the rejected writes poisoned studio.json or subsequent calls.
    assert_eq!(
        server.call("settings_get", json!({"key": "memory_budget"}))["value"],
        json!("{}")
    );
    assert_eq!(
        server.call("settings_get", json!({"key": "workload_scheduler"}))["value"],
        json!("{}")
    );
    assert_eq!(
        server.call("settings_get", json!({"key": "accel_kernels"}))["value"],
        json!("{}")
    );
    assert_eq!(
        server.call("memory_budget", json!({"action": "status"}))["mode"],
        json!("Standard")
    );
    assert_eq!(
        server.call("workload_scheduler", json!({"action": "status"}))["operation"],
        json!("workload_scheduler")
    );
    assert_eq!(
        server.call("accel_kernels", json!({"action": "scan"}))["operation"],
        json!("accel_kernels")
    );

    // Valid defaults (including nullable ceiling_bytes: null) succeed on all three
    // write surfaces and apply cleanly without poisoning status/scan calls.
    settings_set(
        &data,
        r#"memory_budget={"mode":"yolo","ceiling_bytes":null,"reserve_bytes":8192}"#,
    );
    assert_eq!(
        cli_ok(&data, &["--memory-budget", r#"{"action":"policy"}"#], &[])["mode"],
        json!("YOLO")
    );
    assert_eq!(
        cli_ok(&data, &["--memory-budget", r#"{"action":"status"}"#], &[])["mode"],
        json!("Standard")
    );

    server.call(
        "settings_set",
        json!({
            "key": "workload_scheduler",
            "value": r#"{"width":640,"height":360,"channels":3,"preferred":"cpu"}"#,
        }),
    );
    let ws_with_saved = server.call("workload_scheduler", json!({"action": "schedule"}));
    assert_eq!(ws_with_saved["workload"]["width"], json!(640));
    assert_eq!(ws_with_saved["workload"]["height"], json!(360));
    assert_eq!(ws_with_saved["selected"], json!("CPU"));

    server.rpc(
        "settings.set",
        json!({
            "key": "accel_kernels",
            "value": r#"{"width":64,"height":48,"kernel":"nearest","tile_width":32,"tile_height":32}"#,
        }),
    );
    let ak_with_saved = server.call("accel_kernels", json!({"action": "bind"}));
    assert_eq!(ak_with_saved["tile"]["width"], json!(32));
    assert_eq!(ak_with_saved["tile"]["height"], json!(32));
    assert_eq!(
        ak_with_saved["graph"]["stages"][0]["kernel"],
        json!("Nearest")
    );
    assert_eq!(
        ak_with_saved["graph"]["stages"][0]["target_width"],
        json!(128)
    );
    assert_eq!(
        ak_with_saved["graph"]["stages"][0]["target_height"],
        json!(96)
    );

    // Reset operation defaults back to "{}" across the three surfaces.
    settings_set(&data, "memory_budget={}");
    server.call(
        "settings_set",
        json!({"key": "workload_scheduler", "value": "{}"}),
    );
    server.rpc(
        "settings.set",
        json!({"key": "accel_kernels", "value": "{}"}),
    );

    // 3. Non-blocking polish #1: action: null is refused on workload_scheduler,
    //    accel_kernels, and memory_budget across CLI, direct MCP, and wrapped MCP.
    for (flag, tool_name) in [
        ("--workload-scheduler", "workload_scheduler"),
        ("--accel-kernels", "accel_kernels"),
        ("--memory-budget", "memory_budget"),
    ] {
        let cli_null = cli_fails(&data, &[flag, r#"{"action":null}"#], &[]);
        assert!(cli_null.contains("action"), "{flag}: {cli_null}");
        let direct_null = server.fails(tool_name, json!({"action": null}));
        assert!(
            direct_null.contains("action"),
            "{tool_name} direct: {direct_null}"
        );
        let wrapped_null = server.fails(tool_name, json!({"input": {"action": null}}));
        assert!(
            wrapped_null.contains("action"),
            "{tool_name} wrapped: {wrapped_null}"
        );
    }

    // 4. Non-blocking polish #2: MCP direct memory_budget on invalid values for known
    //    fields reports an invalid value error rather than "Unknown memory_budget field".
    for (bad_args, expected_field) in [
        (json!({"mode": "   "}), "mode"),
        (json!({"action": "configure", "mode": "   "}), "mode"),
        (json!({"ceiling_bytes": -1}), "ceiling"),
        (
            json!({"action": "configure", "ceiling_bytes": -1}),
            "ceiling",
        ),
        (json!({"reserve_bytes": -5}), "reserve"),
        (
            json!({"action": "configure", "reserve_bytes": -5}),
            "reserve",
        ),
    ] {
        let err_text = server.fails("memory_budget", bad_args.clone());
        assert!(
            !err_text.contains("Unknown memory_budget field"),
            "must not report Unknown memory_budget field for {bad_args}: {err_text}"
        );
        assert!(
            err_text.to_ascii_lowercase().contains("invalid")
                && err_text.to_ascii_lowercase().contains(expected_field),
            "expected invalid value error mentioning {expected_field} for {bad_args}: {err_text}"
        );
    }
}
