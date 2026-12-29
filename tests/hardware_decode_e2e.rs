//! End-to-end checks for the hardware video decode operation.
//!
//! The operation is driven over the three surfaces it is wired to: the
//! command line, the served MCP surface and a relocated copy of the binary.
//! The decode check reads a real movie the product's own MP4 reader parses,
//! and accepts either of the two honest outcomes: pictures decoded through a
//! measured interface, or pictures decoded through the product's own
//! software decoder, which is the path a machine with no interface takes.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory inside the project work tree, per the standing
/// rule that all scratch stays under `bloat/`.
fn scratch_dir(tag: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("hardware-decode-e2e");
    std::fs::create_dir_all(&root).expect("the scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let dir = root.join(format!("{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The serve bridge only answers peers once MCP is enabled in the settings.
fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    std::fs::write(data_dir.join("settings"), rows.join("\n")).expect("the settings write");
}

fn run_cli_args(data_dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(BIN)
        .args(args)
        .env("DISC_LIBRARY_DATA", data_dir)
        .output()
        .expect("the binary starts")
}

/// Run one operation through the CLI flag path and return its JSON output.
fn run_cli(data_dir: &Path, flag: &str, input: Value) -> Value {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        output.status.success(),
        "{flag} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{flag} printed invalid JSON: {e}\n{stdout}"))
}

/// Run one operation through the CLI and return the refusal text.
fn run_cli_failure(data_dir: &Path, flag: &str, input: Value) -> String {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        !output.status.success(),
        "{flag} should fail but printed {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

/// Start `--serve` on a free port with an isolated data directory and return
/// the child guard, the port and the pairing key.
fn start_serve(binary: &Path, data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(binary)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = std::fs::read_to_string(data_dir.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}

fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    let reply: Value = serde_json::from_str(
        response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("bad RPC reply: {response}"))
            .1,
    )
    .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"));
    reply["result"].clone()
}

/// Call one operation over the RPC and return its structured content.
fn tool_call(port: u16, key: &str, name: &str, arguments: Value) -> Value {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(
        result["isError"],
        json!(false),
        "the tool call for {name} failed: {result}"
    );
    result["structuredContent"].clone()
}

/// The interfaces the probe receipt names, as `(name, available)` pairs.
fn probed_backends(receipt: &Value) -> Vec<(String, bool)> {
    receipt["backends"]
        .as_array()
        .unwrap_or_else(|| panic!("the receipt carries the interfaces: {receipt}"))
        .iter()
        .map(|backend| {
            (
                backend["backend"].as_str().unwrap_or_default().to_string(),
                backend["available"].as_bool().unwrap_or(false),
            )
        })
        .collect()
}

/// The interfaces the receipt says decode `codec`.
fn backends_for_codec(receipt: &Value, codec: &str) -> Vec<String> {
    receipt["backends"]
        .as_array()
        .unwrap_or_else(|| panic!("the receipt carries the interfaces: {receipt}"))
        .iter()
        .filter(|backend| {
            backend["available"].as_bool().unwrap_or(false)
                && backend["codecs"]
                    .as_array()
                    .map(|list| list.iter().any(|name| name == codec))
                    .unwrap_or(false)
        })
        .map(|backend| backend["backend"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// Build a real movie with the codec named, through the encoder the machine
/// carries.
fn make_movie(path: &Path, encoder: &str, extra: &[&str]) -> bool {
    let mut command = Command::new("ffmpeg");
    command.args([
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25",
        "-frames:v",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        encoder,
    ]);
    command.args(extra);
    command.arg(path);
    let output = command.output().expect("ffmpeg runs");
    output.status.success()
}

#[test]
fn the_probe_action_names_every_interface_over_the_cli() {
    let data = scratch_dir("probe-cli");

    let probe = run_cli(&data, "--hardware-decode", json!({"action": "probe"}));
    assert_eq!(probe["operation"], "hardware_decode");
    assert_eq!(probe["action"], "probe");
    let mode = probe["mode"].as_str().expect("the resource mode");
    assert!(
        ["standard", "performance", "yolo"].contains(&mode),
        "unknown resource mode {mode:?}"
    );
    assert!(probe["workers"].as_u64().unwrap_or(0) >= 1);

    // Every interface the product knows is named, with the reason it is or is
    // not usable. Nothing is reported on faith.
    let backends = probed_backends(&probe);
    let names: Vec<&str> = backends.iter().map(|(name, _)| name.as_str()).collect();
    for expected in [
        "va-api",
        "nvdec",
        "vulkan-video-decode",
        "d3d11-video",
    ] {
        assert!(names.contains(&expected), "the probe omits {expected}: {names:?}");
    }
    let entries = probe["backends"].as_array().expect("the interfaces");
    for backend in entries {
        assert!(backend["available"].is_boolean());
        assert!(
            backend["detail"].as_str().is_some_and(|d| !d.is_empty()),
            "an interface without a reason: {backend}"
        );
        assert!(backend["codecs"].is_array());
        assert!(backend["engine"].is_string());
        if backend["available"].as_bool().unwrap_or(false) {
            assert!(
                !backend["codecs"].as_array().unwrap().is_empty(),
                "an available interface that decodes nothing: {backend}"
            );
        }
    }
    let available = entries
        .iter()
        .filter(|backend| backend["available"].as_bool().unwrap_or(false))
        .count();
    assert_eq!(
        probe["available"].as_u64(),
        Some(available as u64),
        "the receipt counts the available interfaces: {probe}"
    );

    // The probe is the same receipt over the served surface.
    enable_mcp_settings(&data);
    let (_child, port, key) = start_serve(Path::new(BIN), &data);
    let served = tool_call(port, &key, "hardware_decode", json!({"action": "probe"}));
    assert_eq!(served["operation"], "hardware_decode");
    assert_eq!(served["action"], "probe");
    assert_eq!(
        probed_backends(&served),
        probed_backends(&probe),
        "the served probe and the command line probe disagree"
    );
}

#[test]
fn an_unknown_field_and_an_unknown_action_are_refused_on_both_surfaces() {
    let data = scratch_dir("strict");
    enable_mcp_settings(&data);

    let invalid = [
        json!({"action": "probe", "bitrate": 5}),
        json!({"action": "transcode"}),
        json!({"action": "decode", "codec": "mpeg2"}),
        json!({"action": "decode", "backend": "quicktime"}),
        json!({"action": "decode"}),
    ];
    for payload in &invalid {
        let cli_error = run_cli_failure(&data, "--hardware-decode", payload.clone());
        assert!(!cli_error.is_empty(), "{payload} must print a reason");
    }

    let (_child, port, key) = start_serve(Path::new(BIN), &data);
    for payload in &invalid {
        let result = rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name": "hardware_decode", "arguments": payload.clone()}),
        );
        assert_eq!(
            result["isError"],
            json!(true),
            "the served surface accepted {payload}: {result}"
        );
    }
}

#[test]
fn the_decode_action_reads_pictures_out_of_a_real_movie() {
    let data = scratch_dir("decode");
    let movie = data.join("picture.mp4");
    assert!(
        make_movie(&movie, "libx264", &["-g", "4"]),
        "the machine could not encode an H.264 movie"
    );

    let probe = run_cli(&data, "--hardware-decode", json!({"action": "probe"}));
    let decoders = backends_for_codec(&probe, "h264");

    // The picture count is bounded on both ends, with a real movie in hand so
    // the refusal can only come from the bound.
    for frames in [json!(0), json!(100_000)] {
        let refusal = run_cli_failure(
            &data,
            "--hardware-decode",
            json!({"action": "decode", "source": movie.to_str().unwrap(), "frames": frames}),
        );
        assert!(
            refusal.contains("picture") || refusal.contains("frame"),
            "the refusal must name the bound it broke: {refusal}"
        );
    }

    // The product's own software decoder is always offered, so a machine
    // with no interface at all still produces pictures.
    assert!(
        decoders.iter().any(|name| name == "cpu"),
        "the probe must offer the software decoder: {decoders:?}"
    );

    // Asking for the software decoder by name decodes through it, and the
    // receipt says so.
    let software = run_cli(
        &data,
        "--hardware-decode",
        json!({
            "action": "decode",
            "source": movie.to_str().unwrap(),
            "frames": 2,
            "backend": "cpu",
        }),
    );
    assert_eq!(software["backend"], "cpu");
    assert_eq!(software["engine"], "cpu");
    assert_eq!(software["pictures"].as_u64(), Some(2));
    assert_eq!(software["width"].as_u64(), Some(128));
    assert_eq!(software["height"].as_u64(), Some(96));
    assert_ne!(
        software["luma_checksum"].as_u64(),
        Some(0),
        "the software decoder carried no luma"
    );

    let decode = run_cli(
        &data,
        "--hardware-decode",
        json!({"action": "decode", "source": movie.to_str().unwrap(), "frames": 2}),
    );
    assert_eq!(decode["operation"], "hardware_decode");
    assert_eq!(decode["action"], "decode");
    assert_eq!(decode["codec"], "h264");
    let backend = decode["backend"].as_str().expect("the interface");
    assert!(
        decoders.iter().any(|name| name == backend),
        "the decode used {backend}, which the probe did not offer: {decoders:?}"
    );
    assert_eq!(decode["pictures"].as_u64(), Some(2));
    assert_eq!(decode["width"].as_u64(), Some(128));
    assert_eq!(decode["height"].as_u64(), Some(96));
    assert_ne!(
        decode["luma_checksum"].as_u64(),
        Some(0),
        "the decoded pictures carried no luma"
    );

    // The same movie through the same interface twice decodes to the same
    // pictures, so the checksum is a measurement and not a counter.
    let again = run_cli(
        &data,
        "--hardware-decode",
        json!({"action": "decode", "source": movie.to_str().unwrap(), "frames": 2}),
    );
    assert_eq!(decode["luma_checksum"], again["luma_checksum"]);
}

#[test]
fn the_relocated_binary_runs_the_hardware_decode_operation() {
    let data = scratch_dir("relocated");
    let relocated = data.join("relocated-disc-library");
    std::fs::copy(BIN, &relocated).expect("the binary copies");

    let output = Command::new(&relocated)
        .args(["--hardware-decode", &json!({"action": "probe"}).to_string()])
        .env("DISC_LIBRARY_DATA", &data)
        .output()
        .expect("the relocated binary starts");
    assert!(
        output.status.success(),
        "the relocated binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let probe: Value = serde_json::from_slice(&output.stdout).expect("the relocated receipt parses");
    assert_eq!(probe["operation"], "hardware_decode");
    assert_eq!(probe["action"], "probe");
    assert_eq!(probe["backends"].as_array().map(|list| list.len()), Some(5));

    // The relocated copy serves the operation too.
    enable_mcp_settings(&data);
    let (_child, port, key) = start_serve(&relocated, &data);
    let served = tool_call(port, &key, "hardware_decode", json!({"action": "probe"}));
    assert_eq!(served["operation"], "hardware_decode");
    assert_eq!(
        probed_backends(&served),
        probed_backends(&probe),
        "the relocated serve and the relocated command line disagree"
    );
}
