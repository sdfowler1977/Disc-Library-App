//! End-to-end tests for the capture batch rename operation.
//!
//! Every fixture here is synthesized in this file: real wave files with
//! real headers, a capture manifest that names the songs inside them, a
//! library index that lists them and a queued job that points at them.
//! Nothing here reaches the network and nothing here needs a media asset.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::media_organizer::{MediaCatalog, MediaTags};

/// The fixture rate every wave below is written at.
const RATE: u32 = 8_000;

/// The names the two captured items carry.
const FIRST: &str = "01 - Quiet Town.wav";
const SECOND: &str = "02 - Bright Field.wav";

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("test-scratch")
            .join("capture-batch-rename")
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
// Fixtures.
// ---------------------------------------------------------------------------

/// One second of a tone, as the samples of a wave file.
fn tone(frequency: f64) -> Vec<i16> {
    (0..RATE)
        .map(|index| {
            let time = index as f64 / RATE as f64;
            let value = (std::f64::consts::TAU * frequency * time).sin() * 6_000.0;
            value.round() as i16
        })
        .collect()
}

/// Write a real wave file: a RIFF header and the samples themselves.
fn write_wav(path: &Path, samples: &[i16]) {
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&RATE.to_le_bytes());
    data.extend_from_slice(&(RATE * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

/// The captured library: two real waves and the sidecar beside the first.
fn library(root: &Path) -> PathBuf {
    let dir = root.join("library");
    fs::create_dir_all(&dir).expect("the library folder is created");
    write_wav(&dir.join(FIRST), &tone(220.0));
    write_wav(&dir.join(SECOND), &tone(330.0));
    fs::write(dir.join("01 - Quiet Town.cue"), b"REM TITLE Quiet Town\n")
        .expect("the sidecar is written");
    dir
}

/// The capture manifest that names the songs of the capture.
fn manifest(dir: &Path) {
    let document = json!({
        "version": 1,
        "station": "Nightwave",
        "genre": "Ambient",
        "album": "Field Notes",
        "segments": [
            {
                "path": FIRST,
                "artist": "Aria Vale",
                "title": "Quiet Town",
                "album": "Field Notes",
                "track_number": 1,
                "genre": "Ambient",
                "start_seconds": 0.0,
                "duration_seconds": 1.0
            },
            {
                "path": SECOND,
                "artist": "Aria Vale",
                "title": "Bright Field",
                "album": "Field Notes",
                "track_number": 2,
                "genre": "Ambient",
                "start_seconds": 1.0,
                "duration_seconds": 1.0
            }
        ]
    });
    fs::write(
        dir.join("capture-manifest.json"),
        serde_json::to_vec_pretty(&document).expect("the manifest is written"),
    )
    .expect("the manifest is written");
}

/// The library index that lists the captured items.
fn catalog(data: &Path, dir: &Path) -> PathBuf {
    let path = data.join("media-catalog.json");
    let mut catalog = MediaCatalog::new();
    catalog
        .add_path(&dir.join(FIRST), MediaTags::default(), None)
        .expect("the first item joins the index");
    catalog
        .add_path(&dir.join(SECOND), MediaTags::default(), None)
        .expect("the second item joins the index");
    catalog.save(&path).expect("the index is written");
    path
}

/// A queued job that points at one of the captured items.
fn queued_job(data: &Path, dir: &Path) -> PathBuf {
    let cache = data.join("cache").join("job-42");
    fs::create_dir_all(&cache).expect("the queue cache is created");
    let source = dir.join(FIRST).display().to_string();
    let body = format!(
        "Rip\nCaptured Item\n{source}\n{source}\n{source}\nSaved\n\n1\n\n\n\n\n"
    );
    fs::write(cache.join("job"), body).expect("the queued job is written");
    cache.join("job")
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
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

/// Run the operation from the command line and read back its answer.
fn cli_ok(data: &Path, action: &str, request: Value) -> Value {
    let body = request.to_string();
    let output = run_cli(data, &["--capture-batch-rename", action, &body]);
    assert!(
        output.status.success(),
        "the {action} command succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the {action} command answers with JSON: {e}: {text}"))
}

/// Run the operation from the command line and read back its refusal.
fn cli_err(data: &Path, action: &str, request: Value) -> String {
    let body = request.to_string();
    let output = run_cli(data, &["--capture-batch-rename", action, &body]);
    assert!(
        !output.status.success(),
        "the {action} command fails: {}",
        combined(&output)
    );
    combined(&output)
}

/// The names the library folder holds, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .expect("the library folder reads")
        .map(|entry| entry.expect("the entry reads").file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("a loopback port is free")
        .local_addr()
        .expect("the port has an address")
        .port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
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
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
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
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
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

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation on the command line.
// ---------------------------------------------------------------------------

#[test]
fn the_status_names_what_the_operation_can_do() {
    let scratch = Scratch::new("status");
    let answer = cli_ok(&scratch.data(), "status", json!({}));
    assert_eq!(answer["action"], json!("status"));
    assert_eq!(
        answer["actions"],
        json!(["status", "items", "preview", "apply", "undo"])
    );
    assert_eq!(answer["default_template"], json!("{sequence:03} - {title}"));
    assert_eq!(answer["collision_policies"], json!(["skip", "suffix", "abort"]));
    let placeholders = answer["placeholders"].as_array().expect("the placeholders are listed");
    for expected in [
        "title",
        "genre",
        "capture_date",
        "season",
        "episode",
        "sequence",
        "artist",
        "album",
        "year",
        "track",
        "original_stem",
    ] {
        assert!(
            placeholders.iter().any(|value| value == expected),
            "the status names the {expected} placeholder: {placeholders:?}"
        );
    }
}

#[test]
fn the_items_action_lists_the_captured_library() {
    let scratch = Scratch::new("items");
    let dir = library(scratch.path());
    manifest(&dir);
    let answer = cli_ok(
        &scratch.data(),
        "items",
        json!({ "library_dir": dir.display().to_string() }),
    );
    assert_eq!(answer["count"], json!(2));
    let items = answer["items"].as_array().expect("the items are listed");
    assert_eq!(items[0]["file_name"], json!(FIRST));
    assert_eq!(items[0]["captured"], json!(true));
    assert_eq!(items[0]["values"]["title"], json!("Quiet Town"));
    assert_eq!(items[0]["values"]["artist"], json!("Aria Vale"));
    assert_eq!(items[0]["values"]["genre"], json!("Ambient"));
    assert_eq!(items[0]["values"]["album"], json!("Field Notes"));
    assert_eq!(items[0]["values"]["track"], json!("1"));
    assert_eq!(items[0]["values"]["sequence"], json!("1"));
    let capture_date = items[0]["values"]["capture_date"].as_str().expect("the capture date is text");
    assert_eq!(
        capture_date.len(),
        10,
        "the capture date is a day: {capture_date}"
    );
}

#[test]
fn a_preview_names_the_old_and_the_new_name_and_writes_nothing() {
    let scratch = Scratch::new("preview");
    let dir = library(scratch.path());
    manifest(&dir);
    let before = fs::read(dir.join(FIRST)).expect("the item reads");
    let answer = cli_ok(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(answer["action"], json!("preview"));
    assert_eq!(answer["selected"], json!(2));
    assert_eq!(answer["ready"], json!(2));
    assert_eq!(answer["collisions"], json!(0));
    assert_eq!(answer["invalid"], json!(0));
    assert_eq!(answer["applied"], json!(false));
    let entries = answer["entries"].as_array().expect("the entries are listed");
    assert_eq!(entries[0]["from"], json!(FIRST));
    assert_eq!(entries[0]["to"], json!("001 - Quiet Town.wav"));
    assert_eq!(entries[0]["status"], json!("ready"));
    assert_eq!(entries[1]["from"], json!(SECOND));
    assert_eq!(entries[1]["to"], json!("002 - Bright Field.wav"));
    // The preview wrote nothing.
    assert_eq!(names(&dir), vec![
        "01 - Quiet Town.cue".to_owned(),
        FIRST.to_owned(),
        SECOND.to_owned(),
        "capture-manifest.json".to_owned(),
    ]);
    assert_eq!(fs::read(dir.join(FIRST)).expect("the item reads"), before);
}

#[test]
fn a_batch_renames_the_selected_items_and_keeps_the_bytes() {
    let scratch = Scratch::new("apply");
    let dir = library(scratch.path());
    manifest(&dir);
    let before = fs::read(dir.join(FIRST)).expect("the item reads");
    let answer = cli_ok(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(answer["action"], json!("apply"));
    assert_eq!(answer["applied"], json!(2));
    assert_eq!(answer["undo_available"], json!(true));
    // The media bytes are untouched: only the name changed.
    assert_eq!(fs::read(dir.join("001 - Quiet Town.wav")).expect("the item reads"), before);
    assert!(dir.join("002 - Bright Field.wav").is_file());
    assert!(!dir.join(FIRST).exists());
}

#[test]
fn a_batch_carries_the_sidecar_and_the_capture_manifest_with_it() {
    let scratch = Scratch::new("companions");
    let dir = library(scratch.path());
    manifest(&dir);
    cli_ok(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    // The sidecar travels with the item it belongs to.
    assert!(dir.join("001 - Quiet Town.cue").is_file());
    assert!(!dir.join("01 - Quiet Town.cue").exists());
    // The capture manifest names the items under their new names.
    let document: Value = serde_json::from_slice(
        &fs::read(dir.join("capture-manifest.json")).expect("the manifest reads"),
    )
    .expect("the manifest is JSON");
    let segments = document["segments"].as_array().expect("the segments are listed");
    assert_eq!(segments[0]["path"], json!("001 - Quiet Town.wav"));
    assert_eq!(segments[1]["path"], json!("002 - Bright Field.wav"));
}

#[test]
fn an_undo_puts_the_names_the_bytes_and_the_manifest_back() {
    let scratch = Scratch::new("undo");
    let dir = library(scratch.path());
    manifest(&dir);
    let before = fs::read(dir.join(FIRST)).expect("the item reads");
    cli_ok(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    let answer = cli_ok(
        &scratch.data(),
        "undo",
        json!({ "library_dir": dir.display().to_string() }),
    );
    assert_eq!(answer["action"], json!("undo"));
    assert_eq!(answer["undone"], json!(true));
    assert_eq!(answer["restored_count"], json!(3));
    assert_eq!(answer["undo_available"], json!(false));
    assert_eq!(answer["remaining_batches"], json!(0));
    assert!(dir.join(FIRST).is_file());
    assert!(dir.join(SECOND).is_file());
    assert!(dir.join("01 - Quiet Town.cue").is_file());
    assert_eq!(fs::read(dir.join(FIRST)).expect("the item reads"), before);
    // The capture manifest names the items under their old names again.
    let document: Value = serde_json::from_slice(
        &fs::read(dir.join("capture-manifest.json")).expect("the manifest reads"),
    )
    .expect("the manifest is JSON");
    let segments = document["segments"].as_array().expect("the segments are listed");
    assert_eq!(segments[0]["path"], json!(FIRST));
    assert_eq!(segments[1]["path"], json!(SECOND));
}

#[test]
fn the_library_index_and_the_queued_reference_follow_the_rename() {
    let scratch = Scratch::new("index");
    let data = scratch.data();
    let dir = library(scratch.path());
    let catalog_path = catalog(&data, &dir);
    let job = queued_job(&data, &dir);
    let answer = cli_ok(
        &data,
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(answer["catalog_entries_updated"], json!(1));
    assert_eq!(answer["queued_references_updated"], json!(1));
    // The index names the item under its new path.
    let catalog = MediaCatalog::load(&catalog_path).expect("the index reads");
    let entries = catalog.entries();
    assert_eq!(entries.len(), 2);
    assert!(
        entries
            .iter()
            .any(|entry| entry.file_name == "001 - Quiet Town.wav"
                && entry.path.as_deref() == Some(dir.join("001 - Quiet Town.wav").to_str().unwrap())),
        "the index holds the renamed item: {entries:?}"
    );
    assert!(
        !entries.iter().any(|entry| entry.file_name == FIRST),
        "the index no longer holds the old name: {entries:?}"
    );
    // The queued job points at the new name.
    let text = fs::read_to_string(&job).expect("the queued job reads");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[2], dir.join("001 - Quiet Town.wav").to_str().unwrap());
    assert_eq!(lines[3], dir.join("001 - Quiet Town.wav").to_str().unwrap());
    assert_eq!(lines[4], dir.join("001 - Quiet Town.wav").to_str().unwrap());
}

// ---------------------------------------------------------------------------
// Scoped failures: the batch refuses what it must, and nothing else moves.
// ---------------------------------------------------------------------------

#[test]
fn a_collision_leaves_the_other_items_of_the_batch_alone() {
    let scratch = Scratch::new("collision");
    let dir = library(scratch.path());
    // The name the first item would take is already taken.
    fs::copy(dir.join(FIRST), dir.join("001 - Quiet Town.wav")).expect("the name is taken");
    let taken = fs::read(dir.join("001 - Quiet Town.wav")).expect("the taken file reads");
    let answer = cli_ok(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(answer["collisions"], json!(1));
    assert_eq!(answer["ready"], json!(1));
    let entries = answer["entries"].as_array().expect("the entries are listed");
    assert_eq!(entries[0]["status"], json!("collision"));
    assert!(
        entries[0]["reason"]
            .as_str()
            .expect("the collision says why")
            .contains("already exists"),
        "the collision says why: {entries:?}"
    );
    assert_eq!(entries[1]["status"], json!("ready"));
    // The batch still renames the item that can be renamed, and leaves the
    // taken name alone.
    let applied = cli_ok(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(applied["applied"], json!(1));
    assert_eq!(applied["collisions"], json!(1));
    // The item whose name was taken stayed where it was, and the item whose
    // name was free was renamed.
    assert!(dir.join(FIRST).is_file());
    assert!(!dir.join(SECOND).exists());
    assert!(dir.join("002 - Bright Field.wav").is_file());
    // The file that was already there was not overwritten.
    assert_eq!(
        fs::read(dir.join("001 - Quiet Town.wav")).expect("the taken file reads"),
        taken
    );
}

#[test]
fn the_abort_policy_leaves_every_item_alone() {
    let scratch = Scratch::new("abort");
    let dir = library(scratch.path());
    fs::copy(dir.join(FIRST), dir.join("001 - Quiet Town.wav")).expect("the name is taken");
    let message = cli_err(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
            "collision_policy": "abort",
        }),
    );
    assert!(
        message.contains("collision policy is abort"),
        "the refusal says why: {message}"
    );
    assert!(dir.join(FIRST).is_file());
    assert!(dir.join(SECOND).is_file());
    assert!(!dir.join("002 - Bright Field.wav").exists());
}

#[test]
fn the_suffix_policy_takes_a_free_variant_of_a_taken_name() {
    let scratch = Scratch::new("suffix");
    let dir = library(scratch.path());
    manifest(&dir);
    fs::copy(dir.join(FIRST), dir.join("001 - Quiet Town.wav")).expect("the name is taken");
    let taken = fs::read(dir.join("001 - Quiet Town.wav")).expect("the taken file reads");
    let answer = cli_ok(
        &scratch.data(),
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:03} - {title}",
            "collision_policy": "suffix",
        }),
    );
    assert_eq!(answer["applied"], json!(1));
    assert_eq!(answer["collisions"], json!(0));
    // The item took the next free variant of the name the template gave.
    assert!(dir.join("001 - Quiet Town (2).wav").is_file());
    assert!(!dir.join(FIRST).exists());
    // The file that was already there was not overwritten.
    assert_eq!(
        fs::read(dir.join("001 - Quiet Town.wav")).expect("the taken file reads"),
        taken
    );
    // The sidecar and the manifest follow the variant.
    assert!(dir.join("001 - Quiet Town (2).cue").is_file());
    let document: Value = serde_json::from_slice(
        &fs::read(dir.join("capture-manifest.json")).expect("the manifest reads"),
    )
    .expect("the manifest is JSON");
    let segments = document["segments"].as_array().expect("the segments are listed");
    assert_eq!(segments[0]["path"], json!("001 - Quiet Town (2).wav"));
}

#[test]
fn the_suffix_policy_leaves_a_free_name_alone() {
    let scratch = Scratch::new("suffixfree");
    let dir = library(scratch.path());
    let answer = cli_ok(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:03} - {title}",
            "collision_policy": "suffix",
        }),
    );
    assert_eq!(answer["collisions"], json!(0));
    assert_eq!(answer["ready"], json!(1));
    let entries = answer["entries"].as_array().expect("the entries are listed");
    assert_eq!(entries[0]["to"], json!("001 - Quiet Town.wav"));
}

#[test]
fn an_unknown_placeholder_is_refused_and_nothing_is_renamed() {
    let scratch = Scratch::new("placeholder");
    let dir = library(scratch.path());
    let message = cli_err(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{mood} - {title}",
        }),
    );
    assert!(
        message.contains("mood"),
        "the refusal names the placeholder it does not carry: {message}"
    );
    assert!(dir.join(FIRST).is_file());
    assert!(!dir.join("001 - Quiet Town.wav").exists());
}

#[test]
fn an_item_outside_the_library_is_refused_and_nothing_is_renamed() {
    let scratch = Scratch::new("outside");
    let dir = library(scratch.path());
    let other = scratch.path().join("elsewhere");
    fs::create_dir_all(&other).expect("the other folder is created");
    write_wav(&other.join("99 - Stranger.wav"), &tone(440.0));
    let message = cli_err(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [other.join("99 - Stranger.wav").display().to_string()],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert!(
        message.contains("outside the library folder"),
        "the refusal says why: {message}"
    );
    assert!(dir.join(FIRST).is_file());
    assert!(other.join("99 - Stranger.wav").is_file());
}

#[test]
fn a_missing_item_is_refused_and_nothing_is_renamed() {
    let scratch = Scratch::new("missing");
    let dir = library(scratch.path());
    let message = cli_err(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": ["03 - Never Recorded.wav"],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert!(
        message.contains("is not a file"),
        "the refusal says why: {message}"
    );
    assert!(dir.join(FIRST).is_file());
    assert!(dir.join(SECOND).is_file());
}

#[test]
fn a_missing_library_folder_is_refused() {
    let scratch = Scratch::new("nolibrary");
    let message = cli_err(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": scratch.path().join("nowhere").display().to_string(),
            "items": [FIRST],
        }),
    );
    assert!(
        message.contains("library folder does not exist"),
        "the refusal says why: {message}"
    );
}

#[test]
fn an_empty_selection_is_refused() {
    let scratch = Scratch::new("empty");
    let dir = library(scratch.path());
    let message = cli_err(
        &scratch.data(),
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [],
        }),
    );
    assert!(
        message.contains("no library items were selected"),
        "the refusal says why: {message}"
    );
}

#[test]
fn a_gui_shaped_request_carries_every_field_at_once() {
    let scratch = Scratch::new("guishape");
    let dir = library(scratch.path());
    // The native form holds every field of the operation at once, whatever
    // action it is about to run.
    let answer = cli_ok(
        &scratch.data(),
        "status",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:03} - {title}",
            "sequence_start": 1,
            "collision_policy": "skip",
            "catalog_path": scratch.data().join("media-catalog.json").display().to_string(),
        }),
    );
    assert_eq!(answer["action"], json!("status"));
}

// ---------------------------------------------------------------------------
// The operation on the served RPC door.
// ---------------------------------------------------------------------------

#[test]
fn the_served_tool_list_carries_the_operation() {
    let scratch = Scratch::new("tools");
    let server = Server::start(&scratch.data());
    let tools = server.tools_list();
    let tools = tools["tools"].as_array().expect("the tools are listed");
    let entry = tools
        .iter()
        .find(|tool| tool["name"] == json!("capture_batch_rename"))
        .expect("the operation is served: {tools:?}");
    let schema = &entry["inputSchema"]["properties"];
    assert_eq!(
        schema["items"]["items"]["type"],
        json!("string"),
        "the served schema takes the items as names: {schema}"
    );
    assert_eq!(
        schema["collision_policy"]["enum"],
        json!(["skip", "suffix", "abort"]),
        "the served schema names the collision policies: {schema}"
    );
    assert_eq!(
        schema["action"]["enum"],
        json!(["status", "items", "preview", "apply", "undo"]),
        "the served schema names the actions: {schema}"
    );
    assert_eq!(
        schema["sequence_start"]["minimum"],
        json!(0),
        "the served schema holds the sequence start: {schema}"
    );
}

#[test]
fn the_served_operation_renames_a_batch() {
    let scratch = Scratch::new("rpc");
    let data = scratch.data();
    let dir = library(scratch.path());
    manifest(&dir);
    let server = Server::start(&data);
    let before = fs::read(dir.join(FIRST)).expect("the item reads");

    let preview = server.call(
        "capture_batch_rename",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
            "action": "preview",
        }),
    );
    let text = preview["content"]
        .as_array()
        .expect("the answer holds content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let report: Value = serde_json::from_str(&text).expect("the answer is JSON");
    assert_eq!(report["selected"], json!(2));
    assert_eq!(report["ready"], json!(2));
    assert!(dir.join(FIRST).is_file());

    let applied = server.call(
        "capture_batch_rename",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
            "action": "apply",
        }),
    );
    let text = applied["content"]
        .as_array()
        .expect("the answer holds content")
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<String>();
    let report: Value = serde_json::from_str(&text).expect("the answer is JSON");
    assert_eq!(report["applied"], json!(2));
    assert!(dir.join("001 - Quiet Town.wav").is_file());
    assert!(dir.join("002 - Bright Field.wav").is_file());
    assert_eq!(
        fs::read(dir.join("001 - Quiet Town.wav")).expect("the item reads"),
        before
    );
}

#[test]
fn the_served_operation_reports_a_scoped_failure() {
    let scratch = Scratch::new("rpcfailure");
    let data = scratch.data();
    let dir = library(scratch.path());
    let server = Server::start(&data);
    let answer = server.call(
        "capture_batch_rename",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{mood} - {title}",
            "action": "preview",
        }),
    );
    assert_eq!(
        answer["isError"],
        json!(true),
        "the served answer names the refusal: {answer}"
    );
    // Nothing was renamed.
    assert!(dir.join(FIRST).is_file());
    assert!(!dir.join("001 - Quiet Town.wav").exists());
}

// ---------------------------------------------------------------------------
// Regression tests for audit blockers.
// ---------------------------------------------------------------------------

#[test]
fn a_parent_traversal_item_is_refused_and_never_renamed_outside_library() {
    let scratch = Scratch::new("traversal");
    let data = scratch.data();
    let dir = library(scratch.path());
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).expect("the nested folder is created");
    let outside = scratch.path().join("runtime-traversal-outside.wav");
    write_wav(&outside, &tone(520.0));
    let outside_before = fs::read(&outside).expect("the outside wave reads");

    for bad_item in [
        "../runtime-traversal-outside.wav",
        "..\\runtime-traversal-outside.wav",
        "sub/../../runtime-traversal-outside.wav",
        "sub/../01 - Quiet Town.wav",
    ] {
        for action in ["preview", "apply"] {
            let message = cli_err(
                &data,
                action,
                json!({
                    "library_dir": dir.display().to_string(),
                    "items": [bad_item],
                    "name_template": "{sequence:03} - {title}",
                }),
            );
            assert!(
                message.contains("..") || message.contains("outside the library folder"),
                "the {action} refusal for {bad_item:?} says why: {message}"
            );
        }
    }

    // Served MCP RPC also refuses traversal without breaking subsequent valid calls.
    let server = Server::start(&data);
    let rpc_err = server.call(
        "capture_batch_rename",
        json!({
            "library_dir": dir.display().to_string(),
            "items": ["../runtime-traversal-outside.wav"],
            "name_template": "{sequence:03} - {title}",
            "action": "apply",
        }),
    );
    assert_eq!(
        rpc_err["isError"],
        json!(true),
        "served RPC refuses traversal: {rpc_err}"
    );

    // The outside file is untouched and no renamed file escaped the library.
    assert_eq!(
        fs::read(&outside).expect("the outside wave still reads"),
        outside_before
    );
    assert!(!scratch.path().join("001 - runtime-traversal-outside.wav").exists());
    assert!(dir.join(FIRST).is_file());

    // Scoped failure isolation: a legitimate call still works on the same server.
    let status = server.call("capture_batch_rename", json!({ "action": "status" }));
    assert_ne!(status["isError"], json!(true), "server remains healthy: {status}");
}

#[test]
fn a_template_width_above_six_renders_applies_and_undoes_cleanly() {
    let scratch = Scratch::new("width7");
    let data = scratch.data();
    let dir = library(scratch.path());
    manifest(&dir);
    let before = fs::read(dir.join(FIRST)).expect("the item reads");

    let preview = cli_ok(
        &data,
        "preview",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:07} - {title}",
        }),
    );
    assert_eq!(preview["ready"], json!(1));
    assert_eq!(preview["entries"][0]["to"], json!("0000001 - Quiet Town.wav"));

    let applied = cli_ok(
        &data,
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST],
            "name_template": "{sequence:07} - {title}",
        }),
    );
    assert_eq!(applied["applied"], json!(1));
    assert_eq!(
        fs::read(dir.join("0000001 - Quiet Town.wav")).expect("the renamed item reads"),
        before
    );

    let undone = cli_ok(
        &data,
        "undo",
        json!({ "library_dir": dir.display().to_string() }),
    );
    assert_eq!(undone["undone"], json!(true));
    assert!(dir.join(FIRST).is_file());
}

#[test]
fn a_journal_write_failure_rolls_back_files_manifest_catalog_and_queue() {
    let scratch = Scratch::new("applyrollback");
    let data = scratch.data();
    let dir = library(scratch.path());
    manifest(&dir);
    let catalog_path = catalog(&data, &dir);
    let job_path = queued_job(&data, &dir);

    let first_before = fs::read(dir.join(FIRST)).expect("first wave reads");
    let sidecar_before = fs::read(dir.join("01 - Quiet Town.cue")).expect("sidecar reads");
    let manifest_before = fs::read(dir.join("capture-manifest.json")).expect("manifest reads");
    let catalog_before = fs::read(&catalog_path).expect("catalog reads");
    let job_before = fs::read(&job_path).expect("queued job reads");

    // Block organizer_append_journal_batch by placing a regular file where the
    // organizer's `libraries` directory must be created.
    fs::write(data.join("libraries"), b"not-a-directory")
        .expect("block libraries store creation");

    let message = cli_err(
        &data,
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [FIRST, SECOND],
            "name_template": "{sequence:03} - {title}",
            "catalog_path": catalog_path.display().to_string(),
        }),
    );
    assert!(
        !message.is_empty(),
        "apply must report the journal persistence error"
    );

    // Every file, sidecar, manifest, catalog, and queued job must be fully restored.
    assert!(dir.join(FIRST).is_file());
    assert!(dir.join(SECOND).is_file());
    assert!(dir.join("01 - Quiet Town.cue").is_file());
    assert!(!dir.join("001 - Quiet Town.wav").exists());
    assert!(!dir.join("002 - Bright Field.wav").exists());
    assert!(!dir.join("001 - Quiet Town.cue").exists());
    assert_eq!(fs::read(dir.join(FIRST)).expect("first wave reads"), first_before);
    assert_eq!(
        fs::read(dir.join("01 - Quiet Town.cue")).expect("sidecar reads"),
        sidecar_before
    );
    assert_eq!(
        fs::read(dir.join("capture-manifest.json")).expect("manifest reads"),
        manifest_before,
        "capture manifest must be rolled back when apply fails"
    );
    assert_eq!(
        fs::read(&catalog_path).expect("catalog reads"),
        catalog_before,
        "media catalog must be rolled back when apply fails"
    );
    assert_eq!(
        fs::read(&job_path).expect("queued job reads"),
        job_before,
        "queued job must be rolled back when apply fails"
    );
}

#[test]
fn an_undo_failure_rolls_back_files_manifests_and_journal() {
    let scratch = Scratch::new("undorollback");
    let data = scratch.data();
    let dir = scratch.path().join("library");
    let disc1 = dir.join("disc1");
    let disc2 = dir.join("disc2");
    fs::create_dir_all(&disc1).expect("disc1 created");
    fs::create_dir_all(&disc2).expect("disc2 created");
    write_wav(&disc1.join(FIRST), &tone(220.0));
    fs::write(disc1.join("01 - Quiet Town.cue"), b"REM TITLE Quiet Town\n")
        .expect("disc1 sidecar written");
    write_wav(&disc2.join(SECOND), &tone(330.0));

    let manifest1 = json!({
        "version": 1,
        "station": "Nightwave",
        "segments": [{ "path": FIRST, "title": "Quiet Town", "track_number": 1 }]
    });
    let manifest2 = json!({
        "version": 1,
        "station": "Nightwave",
        "segments": [{ "path": SECOND, "title": "Bright Field", "track_number": 2 }]
    });
    fs::write(
        disc1.join("capture-manifest.json"),
        serde_json::to_vec_pretty(&manifest1).unwrap(),
    )
    .unwrap();
    fs::write(
        disc2.join("capture-manifest.json"),
        serde_json::to_vec_pretty(&manifest2).unwrap(),
    )
    .unwrap();

    let applied = cli_ok(
        &data,
        "apply",
        json!({
            "library_dir": dir.display().to_string(),
            "items": [format!("disc1/{FIRST}"), format!("disc2/{SECOND}")],
            "name_template": "{sequence:03} - {title}",
        }),
    );
    assert_eq!(applied["applied"], json!(2));
    let journal_path = PathBuf::from(applied["journal_path"].as_str().unwrap());

    let manifest1_post_apply = fs::read(disc1.join("capture-manifest.json")).unwrap();
    let manifest2_post_apply = fs::read(disc2.join("capture-manifest.json")).unwrap();
    let journal_post_apply = fs::read(&journal_path).unwrap();

    // Case 1: Undo reverses entries in reverse order (disc2 first, then disc1).
    // Replacing disc1's manifest with a directory lets disc2's manifest rewrite
    // succeed and then forces a failure on disc1, verifying that disc2's already-
    // rewritten manifest and all renamed files are rolled back together.
    fs::remove_file(disc1.join("capture-manifest.json")).unwrap();
    fs::create_dir(disc1.join("capture-manifest.json")).unwrap();
    let err1 = cli_err(
        &data,
        "undo",
        json!({ "library_dir": dir.display().to_string() }),
    );
    assert!(
        err1.contains("Undo rolled back"),
        "expected rollback message on manifest failure: {err1}"
    );
    // Both renamed files, sidecar, manifest 2 (already rewritten before failure),
    // and the undo journal must remain at post-apply state.
    assert!(disc1.join("001 - Quiet Town.wav").is_file());
    assert!(disc1.join("001 - Quiet Town.cue").is_file());
    assert!(disc2.join("002 - Bright Field.wav").is_file());
    assert!(!disc1.join(FIRST).exists());
    assert!(!disc2.join(SECOND).exists());
    assert_eq!(
        fs::read(disc2.join("capture-manifest.json")).unwrap(),
        manifest2_post_apply,
        "manifest 2 must be rolled back when manifest 1 fails later during undo"
    );
    assert_eq!(
        fs::read(&journal_path).unwrap(),
        journal_post_apply,
        "undo journal must remain intact when undo fails"
    );

    // Restore manifest 1 so manifests succeed, then trigger a failure on catalog save
    // AFTER the undo journal has been rewritten.
    fs::remove_dir(disc1.join("capture-manifest.json")).unwrap();
    fs::write(disc1.join("capture-manifest.json"), &manifest1_post_apply).unwrap();

    let bad_catalog_dir = scratch.path().join("catalog-is-a-dir");
    fs::create_dir_all(&bad_catalog_dir).unwrap();
    let err2 = cli_err(
        &data,
        "undo",
        json!({
            "library_dir": dir.display().to_string(),
            "catalog_path": bad_catalog_dir.display().to_string(),
        }),
    );
    assert!(
        err2.contains("Undo rolled back"),
        "expected rollback message on catalog refresh failure: {err2}"
    );
    // Files, both manifests, AND the undo journal must all be restored to post-apply state.
    assert!(disc1.join("001 - Quiet Town.wav").is_file());
    assert!(disc1.join("001 - Quiet Town.cue").is_file());
    assert!(disc2.join("002 - Bright Field.wav").is_file());
    assert_eq!(
        fs::read(disc1.join("capture-manifest.json")).unwrap(),
        manifest1_post_apply
    );
    assert_eq!(
        fs::read(disc2.join("capture-manifest.json")).unwrap(),
        manifest2_post_apply
    );
    assert_eq!(
        fs::read(&journal_path).unwrap(),
        journal_post_apply,
        "undo journal must be restored when later catalog refresh fails"
    );

    // Once the catalog path is valid again, the undo succeeds cleanly!
    let undone = cli_ok(
        &data,
        "undo",
        json!({ "library_dir": dir.display().to_string() }),
    );
    assert_eq!(undone["undone"], json!(true));
    assert!(disc1.join(FIRST).is_file());
    assert!(disc1.join("01 - Quiet Town.cue").is_file());
    assert!(disc2.join(SECOND).is_file());
}
