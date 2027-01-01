//! The copy repair operation, end to end.
//!
//! The fixtures are real MPEG-2 clips written by the product's own encoder,
//! and the damage is made by zeroing byte ranges the way worn sectors read.
//! The repairs are driven through the command line and the served RPC
//! surface, and every written file is read back by this test's own file
//! read, so the repair is proved rather than merely reported. A different
//! source is refused, an uncovered tail is reported honestly, and a disc
//! folder is repaired file by file.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::mpeg2::{
    decode_mpeg2, generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
};

/// The clip geometry every fixture shares: large enough that a 2048 byte
/// sector covers many blocks and the damage spans whole sectors.
const WIDTH: u16 = 640;
const HEIGHT: u16 = 480;
const FRAMES: u32 = 12;

/// The measured sector the operation judges by.
const BLOCK: u64 = 2048;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("copy-repair-scratch")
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

// ---------------------------------------------------------------------------
// Fixtures: real MPEG-2 clips written by the product's own encoder.
// ---------------------------------------------------------------------------

/// A real MPEG-2 clip at the shared geometry, at one luma level.
fn clip(luma: u8) -> Vec<u8> {
    clip_at(luma, FRAMES)
}

/// A real MPEG-2 clip at the shared geometry with a chosen frame count.
fn clip_at(luma: u8, frames: u32) -> Vec<u8> {
    generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: WIDTH,
        height: HEIGHT,
        aspect: VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    })
}

/// The clip with the given byte ranges zeroed, the way damaged sectors read.
fn zeroed(bytes: &[u8], ranges: &[(usize, usize)]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for (start, end) in ranges {
        out[*start..*end].iter_mut().for_each(|byte| *byte = 0);
    }
    out
}

/// Write one fixture file and return its path.
fn write(path: &Path, bytes: &[u8]) -> PathBuf {
    fs::write(path, bytes).expect("the fixture is written");
    path.to_path_buf()
}

// ---------------------------------------------------------------------------
// The command line surface.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    for name in [
        "DISC_LIBRARY_COPY_REPAIR_BLOCK_SIZE",
        "DISC_LIBRARY_COPY_REPAIR_MIN_MATCH_PERCENT",
        "DISC_LIBRARY_COPY_REPAIR_WORKERS",
        "DISC_LIBRARY_COPY_REPAIR_OVERWRITE",
        "DISC_LIBRARY_COPY_REPAIR_RESOURCE_MODE",
    ] {
        command.env_remove(name);
    }
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = command(data, args)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn repair_cli(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--copy-repair", &payload])
}

/// The files a folder holds, sorted by name.
fn files_in(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(folder)
        .expect("the folder is read")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port is free");
    let port = listener.local_addr().expect("the port is reported").port();
    drop(listener);
    port
}

/// The settings file the served product reads; line index 9 opens the door.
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
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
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

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The JSON report a served answer carries.
fn answer(answer: &Value) -> Value {
    let text = answer["content"]
        .as_array()
        .expect("the answer carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("the answer is JSON: {e}: {text}"))
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_previews_a_repair_and_writes_nothing() {
    let scratch = Scratch::new("preview");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact);

    let answer = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "preview",
        }),
    );

    assert_eq!(answer["operation"], json!("copy_repair"));
    assert_eq!(answer["action"], json!("preview"));
    assert_eq!(answer["kind"], json!("file"));
    assert_eq!(answer["written"], json!(false), "a preview writes nothing");
    assert_eq!(answer["preserved_original"], json!(true));
    assert_eq!(
        answer["output"],
        json!(root.join("source-repaired.mpg").to_string_lossy()),
        "the default output sits beside the source"
    );
    assert_eq!(answer["block_size"], json!(BLOCK));
    assert_eq!(answer["min_match_percent"], json!(51));
    assert!(answer["workers"].as_u64().unwrap_or(0) > 0);
    assert_eq!(answer["resource_mode"], json!("standard"));
    assert_eq!(
        answer["blocks"]["total"],
        json!((intact.len() as u64 + BLOCK - 1) / BLOCK),
        "every sector of the source is judged"
    );
    assert!(
        answer["blocks"]["repaired"].as_u64().unwrap_or(0) > 0,
        "the zeroed region is planned for repair"
    );
    assert!(
        answer["blocks"]["intact"].as_u64().unwrap_or(0) > 0,
        "the undamaged regions are verified intact"
    );
    assert!(answer["bytes_recovered"].as_u64().unwrap_or(0) > 0);
    assert_eq!(answer["copies"][0]["same_content"], json!(true));
    assert_eq!(answer["copies"][0]["sidecar_verified"], json!(false));
    assert!(answer["copies"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("matches"));
    assert_eq!(answer["media"]["kind"], json!("mpeg2"));
    assert_eq!(answer["media"]["written"], json!(false));
    assert_eq!(answer["media_source"]["kind"], json!("mpeg2"));
    assert_eq!(
        answer["media_source"]["playable"],
        json!(false),
        "the damaged source does not play cleanly"
    );
    let regions = answer["regions"]
        .as_array()
        .expect("the regions are listed");
    assert!(
        regions
            .iter()
            .any(|region| region["state"] == json!("repaired")),
        "the preview shows the repairable regions"
    );
    assert!(
        regions
            .iter()
            .all(|region| region["state"].as_str().is_some()),
        "every region carries a state"
    );
    assert!(
        !root.join("source-repaired.mpg").exists(),
        "a preview places no file"
    );
}

#[test]
fn the_command_line_repairs_a_damaged_clip_and_preserves_the_original() {
    let scratch = Scratch::new("repair");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact);
    let output = root.join("repaired.mpg");

    let answer = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": output.to_string_lossy(),
        }),
    );

    assert_eq!(answer["action"], json!("repair"));
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["preserved_original"], json!(true));
    assert!(answer["blocks"]["repaired"].as_u64().unwrap_or(0) > 0);
    assert_eq!(
        answer["blocks"]["unrecoverable"],
        json!(0),
        "the whole source is covered by the verified copy"
    );
    assert!(
        answer["copies"][0]["agreement_percent"]
            .as_f64()
            .unwrap_or(0.0)
            > 50.0
    );

    // The written file is read back by this test's own read: every byte the
    // verified copy proves is restored, and the original is untouched.
    let repaired_bytes = fs::read(&output).expect("the repaired file exists");
    assert_eq!(repaired_bytes, intact, "every verified byte is restored");
    assert_eq!(
        fs::read(&source).expect("the source is still there"),
        damaged,
        "the original is preserved untouched"
    );

    let frames = decode_mpeg2(&intact)
        .expect("the intact clip decodes")
        .len();
    assert_eq!(answer["media"]["written"], json!(true));
    assert_eq!(answer["media"]["playable"], json!(true));
    assert_eq!(answer["media"]["frames"], json!(frames as u64));
    assert_eq!(answer["media"]["concealed_macroblocks"], json!(0));
    assert_eq!(answer["media"]["skipped_packets"], json!(0));
    assert_eq!(answer["media"]["resynced_packets"], json!(0));

    // A second repair into an output that already holds a different file is
    // refused until the caller makes the explicit choice.
    let clash = root.join("clash.mpg");
    write(&clash, b"an unrelated file");
    let refused = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [copy.to_string_lossy()],
                "action": "repair",
                "output": clash.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("already exists as a different file"),
        "the clash is reported honestly: {refused}"
    );
    assert_eq!(fs::read(&clash).unwrap(), b"an unrelated file");

    // With the explicit choice the clash is replaced, and in place the same
    // choice is what allows the original itself to be repaired.
    let forced = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": clash.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(forced["written"], json!(true));
    assert_eq!(fs::read(&clash).expect("the clash is replaced"), intact);

    let refused = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [copy.to_string_lossy()],
                "action": "repair",
                "output": source.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("repairing in place replaces the original"),
        "in place without the explicit choice is refused: {refused}"
    );
    let forced = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": source.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert_eq!(forced["preserved_original"], json!(false));
    assert_eq!(fs::read(&source).expect("the source reads"), intact);
}

#[test]
fn a_truncated_copy_leaves_the_uncovered_tail_unrecoverable() {
    let scratch = Scratch::new("truncated");
    let root = scratch.path();
    let data = scratch.data();
    // A longer clip gives the sector count enough headroom that the covered
    // damage still outnumbers the damage the truncated copy cannot reach.
    let intact = clip_at(100, 60);
    let len = intact.len();
    let middle = (len / 4, len / 2);
    let tail = (len * 3 / 4, len);
    // The damage covers the middle and the tail; the copy stops before the
    // tail, so the tail cannot be verified by anything.
    let damaged = zeroed(&intact, &[middle, tail]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact[..len * 3 / 4]);

    let answer = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
        }),
    );

    assert_eq!(answer["copies"][0]["same_content"], json!(true));
    assert!(
        answer["copies"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("truncated"),
        "the truncation is named honestly"
    );
    assert!(
        answer["blocks"]["repaired"].as_u64().unwrap_or(0) > 0,
        "the covered damage is repaired"
    );
    assert!(
        answer["blocks"]["unrecoverable"].as_u64().unwrap_or(0) > 0,
        "the uncovered tail is reported unrecoverable"
    );
    let unrecoverable: Vec<&Value> = answer["regions"]
        .as_array()
        .expect("the regions are listed")
        .iter()
        .filter(|region| region["state"] == json!("unrecoverable"))
        .collect();
    assert!(!unrecoverable.is_empty());
    assert!(
        unrecoverable.iter().all(|region| region["reason"]
            .as_str()
            .unwrap()
            .contains("no matching copy covers")),
        "the reason names the honest cause"
    );

    // The written file restores the covered damage and keeps the uncovered
    // tail exactly as the damaged source held it.
    let repaired_bytes = fs::read(root.join("source-repaired.mpg")).expect("the repair is written");
    assert_eq!(
        &repaired_bytes[middle.0..middle.1],
        &intact[middle.0..middle.1],
        "the covered damage is restored"
    );
    assert_eq!(
        &repaired_bytes[tail.0..tail.1],
        &damaged[tail.0..tail.1],
        "the uncovered tail honestly keeps the damaged bytes"
    );
    assert_ne!(repaired_bytes, intact);
    assert_eq!(
        answer["media"]["playable"],
        json!(false),
        "the uncovered tail keeps the clip from playing cleanly"
    );
    assert_eq!(
        fs::read(&source).expect("the source reads"),
        damaged,
        "the original is preserved untouched"
    );
}

#[test]
fn a_different_copy_is_refused_before_anything_is_written() {
    let scratch = Scratch::new("refused");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    // A copy at another luma level is a different source, not a copy of it.
    let other = write(&root.join("other.mpg"), &clip(200));

    let refused = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [other.to_string_lossy()],
                "action": "repair",
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("same source content"),
        "the refusal names the honest cause: {refused}"
    );
    assert!(
        !root.join("source-repaired.mpg").exists(),
        "nothing is written when no copy carries the same content"
    );

    // A preview of the same pair still reports honestly instead of failing.
    let answer = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [other.to_string_lossy()],
            "action": "preview",
        }),
    );
    assert_eq!(answer["copies"][0]["same_content"], json!(false));
    assert!(answer["copies"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("different source"));
    assert!(answer["note"]
        .as_str()
        .unwrap()
        .contains("no candidate copy carries the same source content"));
    assert_eq!(
        answer["blocks"]["unrecoverable"].as_u64().unwrap_or(0),
        (intact.len() as u64 + BLOCK - 1) / BLOCK
    );
}

#[test]
fn the_served_surface_publishes_the_operation_and_repairs_over_rpc() {
    let scratch = Scratch::new("served");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact);
    let other = write(&root.join("other.mpg"), &clip(200));
    let output = root.join("served-repaired.mpg");

    let server = Server::start(&data);

    // The operation is published with every field it accepts.
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("copy_repair"))
        .cloned()
        .expect("the operation is published");
    let schema = &tool["inputSchema"];
    let properties = &schema["properties"];
    for field in [
        "source",
        "copies",
        "output",
        "action",
        "workers",
        "block_size",
        "min_match_percent",
        "expected_sha256",
        "overwrite",
        "resource_mode",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the {field} field is published"
        );
    }
    assert_eq!(properties["action"]["enum"], json!(["preview", "repair"]));
    assert_eq!(
        properties["resource_mode"]["enum"],
        json!(["standard", "performance", "yolo"])
    );
    // Copies accepts one path, a list of paths, and the GUI list rows.
    let copies = &properties["copies"];
    assert_eq!(copies["type"], json!(["string", "array"]));
    assert_eq!(copies["minLength"], json!(1));
    assert_eq!(copies["minItems"], json!(1));
    let items = copies["items"]["anyOf"]
        .as_array()
        .expect("each copy is one path or one GUI row");
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["type"], json!("string"));
    assert_eq!(items[0]["minLength"], json!(1));
    assert_eq!(items[1]["type"], json!("object"));
    assert_eq!(items[1]["properties"]["copies"]["type"], json!("string"));
    assert_eq!(items[1]["additionalProperties"], json!(false));
    assert_eq!(properties["source"]["type"], json!("string"));
    assert_eq!(properties["source"]["minLength"], json!(1));
    assert_eq!(properties["overwrite"]["type"], json!("boolean"));
    assert_eq!(properties["workers"]["type"], json!("integer"));
    assert_eq!(properties["workers"]["minimum"], json!(0));
    assert_eq!(properties["block_size"]["minimum"], json!(1));
    assert!(
        properties["block_size"].get("maximum").is_none(),
        "block_size must not have an artificial 64 MiB cap"
    );
    assert_eq!(properties["min_match_percent"]["minimum"], json!(51));
    assert_eq!(properties["min_match_percent"]["maximum"], json!(100));
    assert_eq!(properties["expected_sha256"]["type"], json!("string"));
    assert_eq!(properties["expected_sha256"]["minLength"], json!(64));
    assert_eq!(properties["expected_sha256"]["maxLength"], json!(64));

    // The direct and wrapped alternatives are disjoint, and the wrapped form
    // carries the same contract.
    assert_eq!(schema["oneOf"][0]["not"]["required"], json!(["input"]));
    assert_eq!(schema["oneOf"][1]["maxProperties"], json!(1));
    let wrapped = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(
        wrapped["properties"]["action"]["enum"],
        json!(["preview", "repair"]),
        "the wrapped form carries the same action contract"
    );

    // The wrapped request form, with the GUI list rows, previews the repair.
    let preview = server.call(
        "copy_repair",
        json!({
            "input": json!({
                "source": source.to_string_lossy(),
                "copies": [{"copies": copy.to_string_lossy()}],
                "action": "preview",
            })
            .to_string(),
        }),
    );
    assert_ne!(
        preview["isError"],
        json!(true),
        "the preview is answered: {preview}"
    );
    let preview = answer(&preview);
    assert_eq!(preview["action"], json!("preview"));
    assert_eq!(preview["written"], json!(false));
    assert!(preview["blocks"]["repaired"].as_u64().unwrap_or(0) > 0);
    assert_eq!(preview["copies"][0]["same_content"], json!(true));

    // The direct request form repairs, and the served answer proves it.
    let repair = server.call(
        "copy_repair",
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": output.to_string_lossy(),
        }),
    );
    assert_ne!(
        repair["isError"],
        json!(true),
        "the repair is answered: {repair}"
    );
    let repair = answer(&repair);
    assert_eq!(repair["written"], json!(true));
    assert_eq!(repair["preserved_original"], json!(true));
    assert_eq!(
        fs::read(&output).expect("the served repair is written"),
        intact,
        "the served repair restores every verified byte"
    );
    let frames = decode_mpeg2(&intact)
        .expect("the intact clip decodes")
        .len();
    assert_eq!(repair["media"]["playable"], json!(true));
    assert_eq!(repair["media"]["frames"], json!(frames as u64));

    // A different source is refused over RPC too, and nothing is written.
    let refused = server.call(
        "copy_repair",
        json!({
            "source": source.to_string_lossy(),
            "copies": [other.to_string_lossy()],
            "action": "repair",
            "output": root.join("never.mpg").to_string_lossy(),
        }),
    );
    assert_eq!(
        refused["isError"],
        json!(true),
        "the refusal is honest: {refused}"
    );
    let text = refused["content"]
        .as_array()
        .expect("the refusal carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        text.contains("same source content"),
        "the refusal names the honest cause: {text}"
    );
    assert!(!root.join("never.mpg").exists());
}

#[test]
fn planner_refusal_is_local_to_the_fragmented_repair_over_cli_and_rpc() {
    let scratch = Scratch::new("report-budget");
    let root = scratch.path();
    let data = scratch.data();
    // Use the same encoded media for both requests. Sector mode isolates the
    // planner from the decoder's own memory requirements.
    let stream = clip(100);
    let intact = stream.repeat((256usize * 512).div_ceil(stream.len()));
    let blocks = intact.len().div_ceil(512);
    let mut damaged = intact.clone();
    for block in damaged.chunks_mut(512).skip(1).step_by(3) {
        block[0] ^= 1;
    }
    let source = write(&root.join("source.bin"), &damaged);
    let copy_a = write(&root.join("copy-a.bin"), &intact);
    let copy_b = write(&root.join("copy-b.bin"), &intact);
    let output = root.join("output.bin");
    let setting = format!("memory_budget.ceiling_bytes={}", blocks * 160);
    let set = command(&data, &["--settings-set", &setting])
        .output()
        .unwrap();
    assert!(set.status.success(), "{}", combined(&set));
    let request = json!({
        "source": source, "copies": [copy_a, copy_b], "action": "repair",
        "output": output, "block_size": 512, "workers": 1,
    });
    let error = cli_fails(&data, &["--copy-repair", &request.to_string()]);
    assert!(error.contains("memory budget"), "{error}");
    assert!(!output.exists());

    let server = Server::start(&data);
    let refused = server.call("copy_repair", request.clone());
    assert_eq!(refused["isError"], true, "{refused}");
    assert!(refused["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("memory budget"));
    assert!(!output.exists());
    assert!(!root.join("output.bin.part").exists());
    assert_eq!(fs::read(&source).unwrap(), damaged);
    let profile = server.call("layout_scaling", json!({"action": "profile"}));
    assert_eq!(profile["isError"], false, "{profile}");

    // The same server and ceiling can repair a contiguous damaged range.
    write(&source, &zeroed(&intact, &[(512, 1024)]));
    let repaired = server.call("copy_repair", request);
    assert_eq!(repaired["isError"], false, "{repaired}");
    let report = answer(&repaired);
    assert_eq!(report["written"], true);
    assert_eq!(report["copies"][0]["sidecar_verified"], false);
    assert_eq!(fs::read(output).unwrap(), intact);
}

#[test]
fn a_disc_folder_is_repaired_file_by_file() {
    let scratch = Scratch::new("folder");
    let root = scratch.path();
    let data = scratch.data();
    let intact_one = clip(100);
    let intact_two = clip(140);
    let damaged_one = zeroed(&intact_one, &[(intact_one.len() / 4, intact_one.len() / 2)]);

    let disc = root.join("disc");
    fs::create_dir_all(&disc).expect("the source folder is created");
    write(&disc.join("VTS_01_1.VOB"), &damaged_one);
    write(&disc.join("VTS_01_2.VOB"), &intact_two);
    let donor = root.join("donor");
    fs::create_dir_all(&donor).expect("the donor folder is created");
    write(&donor.join("VTS_01_1.VOB"), &intact_one);
    write(&donor.join("VTS_01_2.VOB"), &intact_two);
    let output = root.join("repaired-disc");

    let answer = repair_cli(
        &data,
        json!({
            "source": disc.to_string_lossy(),
            "copies": [donor.to_string_lossy()],
            "action": "repair",
            "output": output.to_string_lossy(),
        }),
    );

    assert_eq!(answer["operation"], json!("copy_repair"));
    assert_eq!(answer["kind"], json!("folder"));
    assert_eq!(answer["written"], json!(true));
    assert_eq!(answer["preserved_original"], json!(true));
    assert_eq!(answer["files_repaired"], json!(1));
    assert_eq!(
        files_in(&output),
        vec!["VTS_01_1.VOB".to_string(), "VTS_01_2.VOB".to_string()],
        "the repaired folder holds every file"
    );

    let files = answer["files"].as_array().expect("the per-file reports");
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["path"], json!("VTS_01_1.VOB"));
    assert!(files[0]["blocks"]["repaired"].as_u64().unwrap_or(0) > 0);
    assert_eq!(files[0]["blocks"]["unrecoverable"], json!(0));
    assert_eq!(
        files[0]["copies"][0]["kind"],
        json!("file"),
        "the folder candidate resolves to the file it is named after"
    );
    assert_eq!(files[0]["copies"][0]["same_content"], json!(true));
    assert_eq!(files[1]["path"], json!("VTS_01_2.VOB"));
    assert_eq!(files[1]["blocks"]["repaired"], json!(0));
    assert_eq!(files[1]["blocks"]["unrecoverable"], json!(0));
    assert_eq!(
        files[1]["blocks"]["intact"].as_u64().unwrap_or(0),
        (intact_two.len() as u64 + BLOCK - 1) / BLOCK
    );

    // Every written file is read back by this test's own read.
    assert_eq!(
        fs::read(output.join("VTS_01_1.VOB")).expect("the first file is written"),
        intact_one,
        "the damaged file is restored from the verified folder copy"
    );
    assert_eq!(
        fs::read(output.join("VTS_01_2.VOB")).expect("the second file is written"),
        intact_two
    );
    assert_eq!(
        fs::read(disc.join("VTS_01_1.VOB")).expect("the original reads"),
        damaged_one,
        "the original disc is preserved untouched"
    );

    assert_eq!(answer["media"]["kind"], json!("mpeg2"));
    assert_eq!(answer["media"]["file"], json!("VTS_01_1.VOB"));
    assert_eq!(
        answer["media"]["playable"],
        json!(false),
        "the source media does not play cleanly"
    );
    let frames = decode_mpeg2(&intact_one)
        .expect("the intact clip decodes")
        .len();
    assert_eq!(answer["media"]["repaired_playable"], json!(true));
    assert_eq!(answer["media"]["repaired_frames"], json!(frames as u64));
}

#[test]
fn a_mismatched_donor_folder_is_refused_without_writing_over_cli_and_rpc() {
    let scratch = Scratch::new("folder-mismatch");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let different = clip(200);

    let disc = root.join("disc");
    fs::create_dir_all(&disc).expect("the source folder is created");
    write(&disc.join("VTS_01_1.VOB"), &damaged);

    let donor = root.join("donor");
    fs::create_dir_all(&donor).expect("the donor folder is created");
    write(&donor.join("VTS_01_1.VOB"), &different);

    let cli_output = root.join("cli-never-written");
    let refused = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": disc.to_string_lossy(),
                "copies": [donor.to_string_lossy()],
                "action": "repair",
                "output": cli_output.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("same source content"),
        "mismatched folder donor must fail honestly: {refused}"
    );
    assert!(
        !cli_output.exists(),
        "no output folder may be created when a folder repair fixes nothing"
    );

    // Preview on the same mismatched folder succeeds and reports honestly.
    let preview = repair_cli(
        &data,
        json!({
            "source": disc.to_string_lossy(),
            "copies": [donor.to_string_lossy()],
            "action": "preview",
            "output": cli_output.to_string_lossy(),
        }),
    );
    assert_eq!(preview["operation"], json!("copy_repair"));
    assert_eq!(preview["kind"], json!("folder"));
    assert_eq!(preview["written"], json!(false));
    assert_eq!(preview["files_repaired"], json!(0));
    assert_eq!(preview["blocks"]["repaired"], json!(0));
    assert!(preview["blocks"]["unrecoverable"].as_u64().unwrap_or(0) > 0);
    assert_eq!(
        preview["files"][0]["copies"][0]["same_content"],
        json!(false)
    );
    assert!(!cli_output.exists());

    // Over live RPC, the mismatched folder repair returns a scoped error and
    // leaves the server healthy for subsequent unrelated operations.
    let server = Server::start(&data);
    let rpc_output = root.join("rpc-never-written");
    let rpc_refused = server.call(
        "copy_repair",
        json!({
            "source": disc.to_string_lossy(),
            "copies": [donor.to_string_lossy()],
            "action": "repair",
            "output": rpc_output.to_string_lossy(),
        }),
    );
    assert_eq!(
        rpc_refused["isError"],
        json!(true),
        "mismatched folder repair over RPC must fail: {rpc_refused}"
    );
    let refusal_text = rpc_refused["content"]
        .as_array()
        .expect("the refusal carries content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    assert!(
        refusal_text.contains("same source content"),
        "the RPC refusal names the honest cause: {refusal_text}"
    );
    assert!(!rpc_output.exists());

    // An unrelated operation on the same live server still succeeds.
    let unrelated = server.call("layout_scaling", json!({ "action": "profile" }));
    assert_ne!(
        unrelated["isError"],
        json!(true),
        "scoped folder refusal must not impair unrelated RPC operations: {unrelated}"
    );
}

#[test]
fn repeated_identical_repair_is_truthful_and_block_size_above_64_mib_works() {
    let scratch = Scratch::new("repeat-and-large-block");
    let root = scratch.path();
    let data = scratch.data();
    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact);
    let output = root.join("repaired.mpg");

    let first = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(first["written"], json!(true));
    assert_eq!(first["media"]["written"], json!(true));

    // A second identical repair to the already-repaired output writes nothing.
    let second = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(second["written"], json!(false));
    assert_eq!(second["media"]["written"], json!(false));

    // Settings and CLI both accept block_size above the old 64 MiB cap.
    let large_block: u64 = 128 * 1024 * 1024;
    let set_out = command(
        &data,
        &[
            "--settings-set",
            &format!("copy_repair.block_size={large_block}"),
        ],
    )
    .output()
    .expect("setting copy_repair.block_size succeeds");
    assert!(
        set_out.status.success(),
        "copy_repair.block_size must accept > 64 MiB: {}",
        combined(&set_out)
    );

    let preview = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "preview",
        }),
    );
    assert_eq!(preview["block_size"], json!(large_block));
}

#[test]
fn explicit_worker_count_above_host_cores_is_honored_over_cli_settings_and_rpc() {
    let scratch = Scratch::new("explicit-workers-e2e");
    let root = scratch.path();
    let data = scratch.data();
    let cores = disc_library::memory_budget::host_cpu_cores();
    let requested_standard = cores + 4;
    let requested_performance = cores + 6;
    let requested_setting = cores + 5;

    let intact = clip(100);
    let damaged = zeroed(&intact, &[(intact.len() / 4, intact.len() / 2)]);
    let source = write(&root.join("source.mpg"), &damaged);
    let copy = write(&root.join("copy.mpg"), &intact);
    let frames = decode_mpeg2(&intact)
        .expect("the intact clip decodes")
        .len();

    // 1. CLI repair in Standard mode honours an explicit worker count above host cores.
    let standard_out = root.join("standard-workers.mpg");
    let standard = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": standard_out.to_string_lossy(),
            "resource_mode": "standard",
            "workers": requested_standard,
        }),
    );
    assert_eq!(standard["resource_mode"], json!("standard"));
    assert_eq!(standard["workers"], json!(requested_standard));
    assert_eq!(standard["written"], json!(true));
    assert_eq!(standard["media"]["playable"], json!(true));
    assert_eq!(standard["media"]["frames"], json!(frames as u64));
    assert_eq!(fs::read(&standard_out).unwrap(), intact);

    // 2. CLI preview in Performance mode also honours an explicit worker count above host cores.
    let performance = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "preview",
            "resource_mode": "performance",
            "workers": requested_performance,
        }),
    );
    assert_eq!(performance["resource_mode"], json!("performance"));
    assert_eq!(performance["workers"], json!(requested_performance));

    // 3. Configured copy_repair.workers setting above host cores is honoured in Standard mode.
    let set_workers = command(
        &data,
        &[
            "--settings-set",
            &format!("copy_repair.workers={requested_setting}"),
        ],
    )
    .output()
    .expect("setting copy_repair.workers succeeds");
    assert!(
        set_workers.status.success(),
        "copy_repair.workers must accept values above host cores: {}",
        combined(&set_workers)
    );
    let from_setting = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "preview",
            "resource_mode": "standard",
        }),
    );
    assert_eq!(from_setting["resource_mode"], json!("standard"));
    assert_eq!(from_setting["workers"], json!(requested_setting));

    // Reset copy_repair.workers to 0 so automatic YOLO defaults to all host cores.
    let reset_workers = command(&data, &["--settings-set", "copy_repair.workers=0"])
        .output()
        .expect("resetting copy_repair.workers succeeds");
    assert!(
        reset_workers.status.success(),
        "{}",
        combined(&reset_workers)
    );

    // 4. Served RPC honours explicit workers above host cores in Standard mode
    // and defaults YOLO without an explicit worker count to all available cores.
    let server = Server::start(&data);
    let rpc_out = root.join("rpc-workers.mpg");
    let rpc_standard = server.call(
        "copy_repair",
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "repair",
            "output": rpc_out.to_string_lossy(),
            "resource_mode": "standard",
            "workers": requested_standard,
        }),
    );
    assert_ne!(rpc_standard["isError"], json!(true), "{rpc_standard}");
    let rpc_standard = answer(&rpc_standard);
    assert_eq!(rpc_standard["resource_mode"], json!("standard"));
    assert_eq!(rpc_standard["workers"], json!(requested_standard));
    assert_eq!(rpc_standard["written"], json!(true));
    assert_eq!(fs::read(&rpc_out).unwrap(), intact);

    let rpc_yolo_auto = server.call(
        "copy_repair",
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy.to_string_lossy()],
            "action": "preview",
            "resource_mode": "yolo",
        }),
    );
    assert_ne!(rpc_yolo_auto["isError"], json!(true), "{rpc_yolo_auto}");
    let rpc_yolo_auto = answer(&rpc_yolo_auto);
    assert_eq!(rpc_yolo_auto["resource_mode"], json!("yolo"));
    assert_eq!(rpc_yolo_auto["workers"], json!(cores));
}

#[test]
fn unproven_candidates_and_self_asserted_sidecars_cannot_corrupt_over_cli_and_rpc() {
    use sha2::{Digest, Sha256};

    let scratch = Scratch::new("proof-integrity-e2e");
    let root = scratch.path();
    let data = scratch.data();

    // Probe 1: 8,192-byte source of zeroes vs half zeroes / half 0xff.
    let source_bytes = vec![0x00u8; 4 * 2048];
    let mut half_corrupt = vec![0x00u8; 4 * 2048];
    half_corrupt[2 * 2048..].fill(0xff);
    let source = write(&root.join("source.bin"), &source_bytes);
    let copy_half = write(&root.join("copy-half.bin"), &half_corrupt);
    let out_half = root.join("out-half.bin");

    let refused_half = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [copy_half.to_string_lossy()],
                "output": out_half.to_string_lossy(),
                "action": "repair",
            })
            .to_string(),
        ],
    );
    assert!(
        refused_half.contains("same source content"),
        "{refused_half}"
    );
    assert!(!out_half.exists());
    assert_eq!(fs::read(&source).unwrap(), source_bytes);

    // Probe 2: candidate with one 0xff block and its own self-consistent .sha256.
    let mut one_bad = vec![0x00u8; 4 * 2048];
    one_bad[2048..4096].fill(0xff);
    let copy_sidecar = write(&root.join("copy-sidecar.bin"), &one_bad);
    let bad_hex: String = Sha256::digest(&one_bad)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    fs::write(
        root.join("copy-sidecar.bin.sha256"),
        format!("{bad_hex}  copy-sidecar.bin\n"),
    )
    .unwrap();
    let out_sidecar = root.join("out-sidecar.bin");

    let preview_sidecar = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy_sidecar.to_string_lossy()],
            "output": out_sidecar.to_string_lossy(),
            "action": "preview",
        }),
    );
    assert_eq!(
        preview_sidecar["copies"][0]["sidecar_verified"],
        json!(false)
    );
    assert_eq!(preview_sidecar["blocks"]["repaired"], json!(0));
    assert_eq!(preview_sidecar["bytes_recovered"], json!(0));

    let refused_sidecar = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [copy_sidecar.to_string_lossy()],
                "output": out_sidecar.to_string_lossy(),
                "action": "repair",
            })
            .to_string(),
        ],
    );
    assert!(
        refused_sidecar.contains("can be verified and repaired"),
        "{refused_sidecar}"
    );
    assert!(!out_sidecar.exists());

    // Probe 3: over live RPC, both corruption probes fail locally while a
    // source-tied expected_sha256 repair and unrelated operations succeed.
    let server = Server::start(&data);
    let rpc_refused = server.call(
        "copy_repair",
        json!({
            "source": source.to_string_lossy(),
            "copies": [copy_sidecar.to_string_lossy()],
            "output": out_sidecar.to_string_lossy(),
            "action": "repair",
        }),
    );
    assert_eq!(rpc_refused["isError"], json!(true), "{rpc_refused}");
    assert!(!out_sidecar.exists());

    let unrelated = server.call("layout_scaling", json!({ "action": "profile" }));
    assert_ne!(unrelated["isError"], json!(true), "{unrelated}");

    // Genuine source-tied expected_sha256 repair succeeds and restores exact bytes.
    let intact = clip(110);
    let damaged = zeroed(&intact, &[(0, intact.len() * 3 / 4)]);
    let dmg_source = write(&root.join("heavy.bin"), &damaged);
    let good_copy = write(&root.join("heavy-good.bin"), &intact);
    let good_out = root.join("heavy-repaired.bin");
    let intact_hex: String = Sha256::digest(&intact)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let rpc_ok = server.call(
        "copy_repair",
        json!({
            "source": dmg_source.to_string_lossy(),
            "copies": [good_copy.to_string_lossy()],
            "output": good_out.to_string_lossy(),
            "action": "repair",
            "expected_sha256": intact_hex,
        }),
    );
    assert_ne!(rpc_ok["isError"], json!(true), "{rpc_ok}");
    let rep = answer(&rpc_ok);
    assert_eq!(rep["written"], json!(true));
    assert_eq!(rep["copies"][0]["sidecar_verified"], json!(true));
    assert_eq!(fs::read(&good_out).unwrap(), intact);
}

#[test]
fn hard_link_alias_cannot_forge_consensus_and_sub_512_block_size_repairs_via_cli() {
    let dir = Scratch::new("hard-link-and-small-block");
    let root = dir.path();
    let data = dir.data();

    // 1. One candidate plus a hard-link alias of that same physical file must
    // never produce a consensus proof or write an output file.
    let mut intact = Vec::with_capacity(6 * 2048);
    for idx in 0..(6 * 2048usize) {
        intact.push((idx.wrapping_mul(37).wrapping_add(11)) as u8);
    }
    let mut corrupt = intact.clone();
    corrupt[2 * 2048..3 * 2048].fill(0xee);
    let source = write(&root.join("source.bin"), &intact);
    let candidate = write(&root.join("cand.bin"), &corrupt);
    let candidate_link = root.join("cand-hardlink.bin");
    fs::hard_link(&candidate, &candidate_link).unwrap();
    let forged_out = root.join("forged-output.bin");

    let preview = repair_cli(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "copies": [candidate.to_string_lossy(), candidate_link.to_string_lossy()],
            "output": forged_out.to_string_lossy(),
            "action": "preview",
        }),
    );
    assert_eq!(preview["blocks"]["repaired"], json!(0));
    assert_eq!(preview["blocks"]["unrecoverable"], json!(1));
    assert_eq!(preview["bytes_recovered"], json!(0));

    let refused = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": source.to_string_lossy(),
                "copies": [candidate.to_string_lossy(), candidate_link.to_string_lossy()],
                "output": forged_out.to_string_lossy(),
                "action": "repair",
            })
            .to_string(),
        ],
    );
    assert!(
        refused.contains("can be verified and repaired"),
        "{refused}"
    );
    assert!(!forged_out.exists());

    // 2. Sub-512 block sizes (down to 1 byte) repair cleanly through the CLI,
    // while block_size=0 is rejected.
    let small_intact: Vec<u8> = (0u8..128)
        .map(|i| i.wrapping_mul(29).wrapping_add(7))
        .collect();
    let mut small_damaged = small_intact.clone();
    small_damaged[17] ^= 0xff;
    small_damaged[93] ^= 0xaa;
    let small_src = write(&root.join("small.bin"), &small_damaged);
    let small_a = write(&root.join("small-a.bin"), &small_intact);
    let small_b = write(&root.join("small-b.bin"), &small_intact);
    let small_out = root.join("small-repaired.bin");

    let repaired = repair_cli(
        &data,
        json!({
            "source": small_src.to_string_lossy(),
            "copies": [small_a.to_string_lossy(), small_b.to_string_lossy()],
            "output": small_out.to_string_lossy(),
            "action": "repair",
            "block_size": 1,
        }),
    );
    assert_eq!(repaired["block_size"], json!(1));
    assert_eq!(repaired["written"], json!(true));
    assert_eq!(repaired["blocks"]["repaired"], json!(2));
    assert_eq!(repaired["bytes_recovered"], json!(2));
    assert_eq!(fs::read(&small_out).unwrap(), small_intact);

    let zero_block_err = cli_fails(
        &data,
        &[
            "--copy-repair",
            &json!({
                "source": small_src.to_string_lossy(),
                "copies": [small_a.to_string_lossy()],
                "block_size": 0,
            })
            .to_string(),
        ],
    );
    assert!(
        zero_block_err.contains("block_size")
            && (zero_block_err.contains("out of range") || zero_block_err.contains("at least 1")),
        "{zero_block_err}"
    );
}
