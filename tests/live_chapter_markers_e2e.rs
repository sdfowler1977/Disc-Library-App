//! End-to-end proof for the live chapter marker operation.
//!
//! Every case drives the real compiled binary: the command line for the offline
//! actions and the request validation, `--serve` for a recording that runs while
//! markers are dropped on it over RPC and through a hotkey profile stroke, and a
//! killed server for the crash case. The finished files are read back by a box
//! and element parser that belongs to this test alone, so a chapter that only
//! the product's own reader can see does not pass; `ffprobe` is run here and
//! nowhere in the product.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

static SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let dir = std::env::temp_dir()
            .join("disc-library-live-chapter-markers-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    /// Run the binary once against this scratch data dir and return its JSON.
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .env("XDG_DATA_HOME", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
        assert!(
            out.status.success(),
            "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|error| {
            panic!(
                "CLI {args:?} returned non-JSON ({error}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Run the binary once and return whether it succeeded and what it said.
    fn cli_status(&self, args: &[&str]) -> (bool, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .env("XDG_DATA_HOME", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct LiveServer {
    port: u16,
    key: String,
    child: Child,
}

impl LiveServer {
    /// Start `--serve` against `data`, opening the MCP door the way the product
    /// requires it: `mcp` is line 9 of the saved settings file.
    fn start(data: &Path) -> Self {
        // `mcp` is line 9 of the saved settings file; the door stays shut
        // until the product's own settings say it is open.
        let rows = ["", "", "", "", "", "", "", "", "", "true"];
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .expect("read server URL");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = fs::read_to_string(data.join("server.key"))
            .unwrap_or_else(|error| panic!("the serve bearer key never appeared: {error}"))
            .trim()
            .to_owned();
        let server = Self { port, key, child };
        server.ok(
            "settings.set",
            json!({"key": "capture.mode", "value": "professional"}),
        );
        server.ok("settings.set", json!({"key": "cap.pro.fps", "value": 5}));
        server.ok(
            "settings.set",
            json!({"key": "output.replay_buffer_enabled", "value": false}),
        );
        // Exercise the recorder and container writers with a deterministic
        // source independent of the host's desktop size and display session.
        server.ok(
            "scene_new",
            json!({"name": format!("Chapters-{port}"), "width": 64, "height": 64}),
        );
        server
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (_, json_body) = resp.split_once("\r\n\r\n").expect("HTTP separator");
        let parsed: Value = serde_json::from_str(json_body).expect("JSON-RPC reply");
        parsed["result"].clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }

    fn ok(&self, name: &str, args: Value) -> Value {
        let res = self.call(name, args);
        assert_ne!(res["isError"], json!(true), "{name} failed: {res}");
        res["structuredContent"].clone()
    }

    /// A marker uses the recording clock. On a busy host a constant-rate
    /// encoder may still have fewer frames than that timestamp represents.
    fn stop_after_markers(&self) -> Value {
        let status = self.ok("live_chapter_markers", json!({"action": "status"}));
        if let Some(last) = status["markers"].as_array().and_then(|items| items.last()) {
            let at = last["at_ms"].as_u64().unwrap();
            let studio = self.ok("studio_status", json!({}));
            let fps = studio["capture_settings"]["fps"].as_u64().unwrap();
            let frames = (at * fps).div_ceil(1000) + 2;
            wait_for_capture_frames(self, frames, Duration::from_secs(90));
        }
        self.ok("capture_stop", json!({}))
    }

    /// The error a refused call carries, as text.
    fn refused(&self, name: &str, args: Value) -> String {
        let res = self.call(name, args);
        assert_eq!(res["isError"], json!(true), "{name} was not refused: {res}");
        let text = res["content"]
            .as_array()
            .and_then(|items| items.first())
            .and_then(|item| item["text"].as_str())
            .unwrap_or_default()
            .to_owned();
        assert!(!text.trim().is_empty(), "{name} refused without a message");
        text
    }

    /// End the server without letting it finish the recording.
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Wait until the live marker session is registered (`recording == true`)
/// without requiring the first video frame to have finished encoding.
fn wait_for_marker_session_ready(server: &LiveServer, timeout: Duration) {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let status = server.ok("live_chapter_markers", json!({"action": "status"}));
        if status["recording"] == json!(true) {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "live marker session did not become active within {timeout:?}: {status}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Wait until the active capture session has encoded at least `min_frames`
/// video frames so pause, split, and stop assertions are deterministic under
/// parallel CPU contention.
fn wait_for_capture_frames(server: &LiveServer, min_frames: u64, timeout: Duration) -> u64 {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let status = server.ok("studio_status", json!({}));
        let frames = status["capture"]["frames"].as_u64().unwrap_or(0);
        if frames >= min_frames {
            return frames;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "capture did not reach {min_frames} frame(s) within {timeout:?} (frames={frames}, status={status})"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Start a recording, drop one marker every `beat`, and stop it.
fn record_with_markers(server: &LiveServer, labels: &[&str], beat: Duration) -> PathBuf {
    server.ok("capture_start", json!({"name": "chapter-run"}));
    wait_for_capture_frames(server, 1, Duration::from_secs(15));
    for label in labels {
        std::thread::sleep(beat);
        server.ok(
            "live_chapter_markers",
            json!({"action": "add_marker", "label": label, "source": "rpc"}),
        );
    }
    // Leave the recording running past the last marker so the chapter index
    // covers the whole file rather than cutting it short.
    std::thread::sleep(beat);
    let receipt = server.stop_after_markers();
    let output = receipt
        .get("output")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("the stop receipt carries no output: {receipt}"));
    PathBuf::from(output)
}

// ---------------------------------------------------------------------------
// An independent reader for the two chapter indexes
// ---------------------------------------------------------------------------

/// One ISO BMFF box: where its payload starts and where it ends.
fn box_range(bytes: &[u8], at: usize) -> Option<(usize, usize)> {
    if at + 8 > bytes.len() {
        return None;
    }
    let size =
        u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
    let mut header = 8;
    let payload = if size == 1 {
        if at + 16 > bytes.len() {
            return None;
        }
        header = 16;
        u64::from_be_bytes([
            bytes[at + 8],
            bytes[at + 9],
            bytes[at + 10],
            bytes[at + 11],
            bytes[at + 12],
            bytes[at + 13],
            bytes[at + 14],
            bytes[at + 15],
        ]) as usize
    } else if size == 0 {
        bytes.len() - at
    } else {
        size
    };
    if payload < header || at + payload > bytes.len() {
        return None;
    }
    Some((at + header, at + payload))
}

fn box_tag(bytes: &[u8], at: usize) -> [u8; 4] {
    let mut tag = [0u8; 4];
    tag.copy_from_slice(&bytes[at + 4..at + 8]);
    tag
}

/// The first child of `bytes[start..end]` carrying `wanted`.
fn box_child(bytes: &[u8], start: usize, end: usize, wanted: [u8; 4]) -> Option<(usize, usize)> {
    let mut cursor = start;
    while cursor < end {
        let Some((payload_start, payload_end)) = box_range(bytes, cursor) else {
            return None;
        };
        if box_tag(bytes, cursor) == wanted {
            return Some((payload_start, payload_end));
        }
        cursor = payload_end;
    }
    None
}

/// The chapter index of a finished MP4 or QuickTime recording, read without the
/// product's own reader: the `chpl` box the recording carries inside
/// `moov`/`udta`, whose payload opens with the full-box version and flags, four
/// reserved bytes and one count byte, and whose entries are a start in units of
/// one ten-thousandth of a second followed by a length-prefixed label.
fn iso_chapters(bytes: &[u8]) -> Vec<(u64, String)> {
    let Some((moov_start, moov_end)) = box_child(bytes, 0, bytes.len(), *b"moov") else {
        panic!("the recording carries no moov box");
    };
    let Some((udta_start, udta_end)) = box_child(bytes, moov_start, moov_end, *b"udta") else {
        return Vec::new();
    };
    let Some((chpl_start, chpl_end)) = box_child(bytes, udta_start, udta_end, *b"chpl") else {
        return Vec::new();
    };
    let body = &bytes[chpl_start + 4..chpl_end];
    let count = body[4] as usize;
    let mut chapters = Vec::with_capacity(count);
    let mut at = 5;
    for _ in 0..count {
        let start_100ns = u64::from_be_bytes(body[at..at + 8].try_into().unwrap());
        at += 8;
        let len = body[at] as usize;
        at += 1;
        chapters.push((
            start_100ns / 10_000,
            String::from_utf8(body[at..at + len].to_vec()).expect("a chapter label is UTF-8"),
        ));
        at += len;
    }
    chapters
}

const EBML_SEGMENT: u32 = 0x18_53_80_67;
const EBML_CHAPTERS: u32 = 0x10_43_A7_70;
const EBML_EDITION_ENTRY: u32 = 0x45_B9;
const EBML_CHAPTER_ATOM: u32 = 0xB6;
const EBML_CHAPTER_TIME_START: u32 = 0x91;
const EBML_CHAPTER_DISPLAY: u32 = 0x80;
const EBML_CHAPTER_STRING: u32 = 0x85;

/// The width of an EBML variable-size integer whose first byte is `first`.
fn ebml_width(first: u8) -> usize {
    1 + first.leading_zeros() as usize
}

/// Read the variable-size integer at `at`, keeping or dropping its marker bit
/// according to `keep_marker`.
fn ebml_vint(bytes: &[u8], at: usize, keep_marker: bool) -> Option<(u64, usize)> {
    if at >= bytes.len() {
        return None;
    }
    let width = ebml_width(bytes[at]);
    if at + width > bytes.len() {
        return None;
    }
    let mask = if keep_marker {
        0xFFu8
    } else {
        !(0x80u8 >> (width - 1))
    };
    let mut value = (u64::from(bytes[at]) & u64::from(mask)) as u64;
    for index in 1..width {
        value = (value << 8) | u64::from(bytes[at + index]);
    }
    Some((value, width))
}

fn ebml_uint(bytes: &[u8], start: usize, end: usize) -> u64 {
    let mut value = 0u64;
    for byte in &bytes[start..end] {
        value = (value << 8) | u64::from(*byte);
    }
    value
}

/// Every child element of `bytes[start..end]` as (id, payload start, payload end).
fn ebml_children(bytes: &[u8], start: usize, end: usize) -> Vec<(u32, usize, usize)> {
    let mut out = Vec::new();
    let mut cursor = start;
    while cursor < end {
        let Some((id, id_len)) = ebml_vint(bytes, cursor, true) else {
            break;
        };
        let Some((size, size_len)) = ebml_vint(bytes, cursor + id_len, false) else {
            break;
        };
        let body = cursor + id_len + size_len;
        let payload_end = match size {
            u64::MAX => end,
            size => (body + size as usize).min(end),
        };
        out.push((id as u32, body, payload_end));
        cursor = payload_end;
    }
    out
}

/// The chapter index of a finished Matroska recording, read without the
/// product's own reader: the `Chapters` element the recording carries inside its
/// segment, an `EditionEntry` holding one `ChapterAtom` per chapter with a
/// `ChapterTimeStart` in nanoseconds and a `ChapterDisplay` naming it.
fn mkv_chapters(bytes: &[u8]) -> Vec<(u64, String)> {
    let Some((_, id_len)) = ebml_vint(bytes, 0, true) else {
        panic!("the recording opens with no EBML element id");
    };
    let Some((header_size, size_len)) = ebml_vint(bytes, id_len, false) else {
        panic!("the EBML header carries no size");
    };
    let segment_at = id_len + size_len + header_size as usize;
    let Some((segment_id, seg_id_len)) = ebml_vint(bytes, segment_at, true) else {
        panic!("the recording carries no segment");
    };
    assert_eq!(
        segment_id as u32, EBML_SEGMENT,
        "the recording's first element is not a segment"
    );
    let Some((segment_size, seg_size_len)) = ebml_vint(bytes, segment_at + seg_id_len, false)
    else {
        panic!("the segment carries no size");
    };
    let body = segment_at + seg_id_len + seg_size_len;
    let end = match segment_size {
        u64::MAX => bytes.len(),
        size => (body + size as usize).min(bytes.len()),
    };
    let Some((_, chapters_start, chapters_end)) = ebml_children(bytes, body, end)
        .into_iter()
        .find(|(id, _, _)| *id == EBML_CHAPTERS)
    else {
        return Vec::new();
    };
    let mut chapters = Vec::new();
    for (edition_id, edition_start, edition_stop) in
        ebml_children(bytes, chapters_start, chapters_end)
    {
        if edition_id != EBML_EDITION_ENTRY {
            continue;
        }
        for (id, start, stop) in ebml_children(bytes, edition_start, edition_stop) {
            if id != EBML_CHAPTER_ATOM {
                continue;
            }
            let mut at_ms = None;
            let mut label = None;
            for (child_id, child_start, child_stop) in ebml_children(bytes, start, stop) {
                match child_id {
                    EBML_CHAPTER_TIME_START => {
                        at_ms = Some(ebml_uint(bytes, child_start, child_stop) / 1_000_000)
                    }
                    EBML_CHAPTER_DISPLAY => {
                        for (grand_id, grand_start, grand_stop) in
                            ebml_children(bytes, child_start, child_stop)
                        {
                            if grand_id == EBML_CHAPTER_STRING {
                                label = Some(
                                    String::from_utf8_lossy(&bytes[grand_start..grand_stop])
                                        .into_owned(),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let (Some(at_ms), Some(label)) = (at_ms, label) {
                chapters.push((at_ms, label));
            }
        }
    }
    chapters
}

/// The chapters a finished recording carries, read by this test's own parser.
fn chapters_of(path: &Path) -> Vec<(u64, String)> {
    let bytes = fs::read(path).unwrap_or_else(|error| {
        panic!("{} could not be read: {error}", path.display());
    });
    if bytes.starts_with(&[0x1Au8, 0x45, 0xDF, 0xA3]) {
        mkv_chapters(&bytes)
    } else {
        iso_chapters(&bytes)
    }
}

/// The chapter starts and titles `ffprobe` reports for a finished recording.
/// `ffprobe` is a test instrument here: the product starts no external program.
fn ffprobe_chapters(path: &Path) -> Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_chapters",
            "-of",
            "json",
            path.to_str().expect("a UTF-8 recording path"),
        ])
        .output()
        .unwrap_or_else(|error| panic!("ffprobe could not run: {error}"));
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("ffprobe JSON")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[test]
fn recording_identifiers_become_padding_without_moving_media() {
    let scratch = Scratch::new("recording-padding");
    let path = scratch.path().join("recording.mp4");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&24u32.to_be_bytes());
    bytes.extend_from_slice(b"uuid");
    bytes.extend_from_slice(&[7; 16]);
    bytes.extend_from_slice(&12u32.to_be_bytes());
    bytes.extend_from_slice(b"mdatuuid");
    bytes.extend_from_slice(&1u32.to_be_bytes());
    bytes.extend_from_slice(b"uuid");
    bytes.extend_from_slice(&32u64.to_be_bytes());
    bytes.extend_from_slice(&[9; 16]);
    fs::write(&path, &bytes).unwrap();
    disc_library::live_chapter_markers::clear_recording_identifiers(&path).unwrap();
    bytes[4..8].copy_from_slice(b"free");
    bytes[8..24].fill(0);
    bytes[40..44].copy_from_slice(b"free");
    bytes[52..68].fill(0);
    assert_eq!(fs::read(&path).unwrap(), bytes);
}

/// A recording carries the markers dropped on it into every container the
/// product can finish in, read back by this test's own parser and cross-checked
/// against `ffprobe`.
#[test]
fn a_live_recording_carries_its_markers_into_every_chapter_container() {
    for container in ["mp4", "mov", "mkv"] {
        let scratch = Scratch::new(&format!("container-{container}"));
        scratch.cli(&["--settings-set", &format!("output.container={container}")]);
        let server = LiveServer::start(scratch.path());
        let output = record_with_markers(
            &server,
            &["Opening", "Middle", "Closing"],
            Duration::from_millis(1100),
        );
        assert_eq!(
            fs::metadata(&output).map(|m| m.len()).unwrap_or(0) > 0,
            true,
            "{} carries no bytes",
            output.display()
        );

        let chapters = chapters_of(&output);
        let labels: Vec<&str> = chapters.iter().map(|(_, label)| label.as_str()).collect();
        assert_eq!(
            labels,
            vec!["Opening", "Middle", "Closing"],
            "{container}: the finished {} does not carry the dropped markers: {chapters:?}",
            output.display()
        );
        let starts: Vec<u64> = chapters.iter().map(|(start, _)| *start).collect();
        for pair in starts.windows(2) {
            assert!(
                pair[0] < pair[1],
                "{container}: chapter starts are not increasing: {starts:?}"
            );
        }
        // The journal is the recording's own record of where each marker
        // landed. The worker begins the recording a little after the start
        // receipt comes back, so the positions are measured against the
        // journal's clock rather than the test's wall clock: the finished file
        // must carry the chapters exactly where the journal says the markers
        // fell.
        let journal = fs::read_to_string(output.with_file_name(format!(
                "{}.markers.json",
                output
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .expect("the recording carries no file name")
            )))
        .unwrap_or_else(|error| {
            panic!(
                "{}: the journal could not be read: {error}",
                output.display()
            )
        });
        let journal_starts: Vec<u64> = journal
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|record| record["kind"] == json!("marker"))
            .map(|record| {
                record["at_ms"]
                    .as_u64()
                    .expect("a journal marker record carries no at_ms")
            })
            .collect();
        assert_eq!(
            starts, journal_starts,
            "{container}: the file's chapters do not sit where the journal says the markers landed: {journal}"
        );

        let probed = ffprobe_chapters(&output);
        let probed_labels: Vec<String> = probed["chapters"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|chapter| chapter["tags"]["title"].as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(
            probed_labels,
            vec![
                "Opening".to_owned(),
                "Middle".to_owned(),
                "Closing".to_owned()
            ],
            "{container}: ffprobe does not see the chapters of {}: {probed}",
            output.display()
        );
    }
}

/// A hotkey profile stroke runs the operation the marker module binds, so the
/// key a user edits and the marker it drops cannot drift apart.
#[test]
fn a_hotkey_profile_stroke_adds_a_marker_and_splits_the_recording() {
    let scratch = Scratch::new("hotkey");
    // The split stroke asks the recording to split by hand, and the setting
    // that governs splitting must name the manual mode before the recording
    // starts; a recording that splits on none or on a timer refuses the ask.
    scratch.cli(&["--settings-set", "output.split_mode=manual"]);
    let profile = scratch.path().join("markers-profile.json");
    fs::write(
        &profile,
        serde_json::to_string_pretty(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+shift+c",
                 "operation": {"kind": "add_chapter_marker", "label": "From a key"}},
                {"stroke": "control+shift+x",
                 "operation": {"kind": "split_recording"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();

    let server = LiveServer::start(scratch.path());
    server.ok(
        "hotkey_profile_load",
        json!({"path": profile.to_str().unwrap()}),
    );
    server.ok("capture_start", json!({"name": "hotkey-run"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(1100));

    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+c", "pressed": true}),
    );
    assert_eq!(
        pressed["matched"],
        json!(true),
        "the stroke matched nothing: {pressed}"
    );
    assert_eq!(
        pressed["results"][0]["marker"]["label"],
        json!("From a key"),
        "the stroke did not drop the marker: {pressed}"
    );
    assert_eq!(
        pressed["results"][0]["marker"]["source"],
        json!("hotkey"),
        "hotkey/macro trigger must attribute marker source as hotkey: {pressed}"
    );

    let split = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+x", "pressed": true}),
    );
    assert_eq!(
        split["matched"],
        json!(true),
        "the split stroke matched nothing"
    );

    let listed = server.ok("live_chapter_markers", json!({"action": "list_markers"}));
    assert_eq!(
        listed["marker_count"],
        json!(1),
        "the recording does not hold the marker the stroke dropped: {listed}"
    );
    assert_eq!(
        listed["markers"][0]["source"],
        json!("hotkey"),
        "list_markers must retain source=hotkey: {listed}"
    );

    std::thread::sleep(Duration::from_millis(1100));
    let receipt = server.ok("capture_stop", json!({}));
    let output = PathBuf::from(
        receipt["output"]
            .as_str()
            .expect("the stop receipt carries no output"),
    );
    let journal_path = output.with_file_name(format!(
        "{}.markers.json",
        output.file_stem().unwrap().to_str().unwrap()
    ));
    let journal_text = fs::read_to_string(&journal_path).expect("journal written");
    assert!(
        journal_text.contains("\"source\":\"hotkey\""),
        "journal did not record source=hotkey: {journal_text}"
    );
    let chapters = chapters_of(&output);
    assert!(
        chapters.iter().any(|(_, label)| label == "From a key"),
        "the finished {} does not carry the marker the stroke dropped: {chapters:?}",
        output.display()
    );
}

/// The command line validates a request before it reaches the recording, refuses
/// a live action when no recording runs here, and carries the offline actions.
#[test]
fn the_command_line_validates_refuses_and_carries_the_offline_actions() {
    let scratch = Scratch::new("cli");

    // The action-then-body spelling reaches the operation.
    let status = scratch.cli(&["--live-chapter-markers", "status"]);
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["recording"], json!(false));
    assert_eq!(status["marker_count"], json!(0));

    // A live action is refused rather than answered from nothing.
    let (ok, stdout, stderr) =
        scratch.cli_status(&["--live-chapter-markers", r#"{"action":"list_markers"}"#]);
    assert!(
        !ok,
        "a live action was answered with no recording: {stdout}{stderr}"
    );
    let message = format!("{stdout}{stderr}");
    assert!(
        message.contains("No recording is running"),
        "the refusal does not name the missing recording: {message}"
    );

    // A field the operation does not read is refused at the gate.
    let (ok, stdout, stderr) = scratch.cli_status(&[
        "--live-chapter-markers",
        r#"{"action":"add_marker","label":"Late","bogus":true}"#,
    ]);
    assert!(!ok, "an unknown field passed the gate: {stdout}{stderr}");
    assert!(
        format!("{stdout}{stderr}").contains("bogus"),
        "the refusal does not name the unknown field: {stdout}{stderr}"
    );

    // A marker object carries no field the chapter writer does not read.
    let (ok, stdout, stderr) = scratch.cli_status(&[
        "--live-chapter-markers",
        r#"{"action":"embed_chapters","source":"none","output":"unused.mp4",
            "markers":[{"id":1,"at_ms":0,"label":"First","bogus":true}]}"#,
    ]);
    assert!(
        !ok,
        "a marker field the writer does not read passed: {stdout}{stderr}"
    );
    assert!(
        format!("{stdout}{stderr}").contains("bogus"),
        "the refusal does not name the marker field: {stdout}{stderr}"
    );

    // An action the operation does not know is refused by name.
    let (ok, stdout, stderr) =
        scratch.cli_status(&["--live-chapter-markers", r#"{"action":"teleport"}"#]);
    assert!(!ok, "an unknown action passed the gate: {stdout}{stderr}");
    assert!(
        format!("{stdout}{stderr}").contains("teleport"),
        "the refusal does not name the unknown action: {stdout}{stderr}"
    );

    // The offline actions carry a finished recording.
    let server = LiveServer::start(scratch.path());

    // The same gate holds over RPC: an unknown action is refused by name.
    let message = server.refused("live_chapter_markers", json!({"action": "teleport"}));
    assert!(
        message.contains("teleport"),
        "the RPC refusal does not name the unknown action: {message}"
    );

    let output = record_with_markers(
        &server,
        &["Opening", "Closing"],
        Duration::from_millis(1100),
    );
    drop(server);

    let embedded = scratch.path().join("embedded.mp4");
    let result = scratch.cli(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": embedded.to_str().unwrap(),
            "markers": [
                {"id": 1, "at_ms": 0, "label": "Opening"},
                {"id": 2, "at_ms": 1500, "label": "Closing"}
            ]
        })
        .to_string(),
    ]);
    assert_eq!(result["output"], json!(embedded.to_str().unwrap()));
    assert_eq!(result["chapters"], json!(2));
    let chapters = chapters_of(&embedded);
    assert_eq!(
        chapters,
        vec![
            (0u64, "Opening".to_owned()),
            (1500u64, "Closing".to_owned())
        ],
        "the offline embed did not write the requested chapters: {chapters:?}"
    );

    // A recording with no chapter index refuses the offline embed.
    let plain = scratch.path().join("plain.bin");
    fs::write(&plain, b"not a container").unwrap();
    let (ok, stdout, stderr) = scratch.cli_status(&[
        "--live-chapter-markers",
        &json!({
            "action": "embed_chapters",
            "source": plain.to_str().unwrap(),
            "output": scratch.path().join("out.bin").to_str().unwrap(),
            "markers": [{"id": 1, "at_ms": 0, "label": "Opening"}]
        })
        .to_string(),
    ]);
    assert!(
        !ok,
        "a file that is no container was embedded: {stdout}{stderr}"
    );
}

/// A recording killed mid-flight keeps the markers already dropped, and the
/// directory scan lists it for recovery.
#[test]
fn a_killed_recording_keeps_its_markers_and_is_listed_for_recovery() {
    let scratch = Scratch::new("crash");
    let server = LiveServer::start(scratch.path());
    server.ok("capture_start", json!({"name": "doomed-run"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(1100));
    server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "Before the crash"}),
    );
    std::thread::sleep(Duration::from_millis(1100));
    server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "Also before it"}),
    );
    std::thread::sleep(Duration::from_millis(400));
    let mut server = server;
    server.kill();

    let captures = scratch.path().join("captures");
    let journals: Vec<PathBuf> = fs::read_dir(&captures)
        .unwrap_or_else(|error| panic!("the recordings directory is gone: {error}"))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    assert_eq!(
        journals.len(),
        1,
        "the crash left {} journals: {journals:?}",
        journals.len()
    );

    // The journal is a crash-safe log: the records written before the kill are
    // the ones that survive, read here without the product's reader.
    let journal_text = fs::read_to_string(&journals[0]).unwrap();
    let records: Vec<Value> = journal_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let dropped: Vec<&str> = records
        .iter()
        .filter(|record| record["kind"] == json!("marker"))
        .filter_map(|record| record["label"].as_str())
        .collect();
    assert_eq!(
        dropped,
        vec!["Before the crash", "Also before it"],
        "the journal lost the markers dropped before the kill: {records:?}"
    );
    // The journal is unfinished exactly when it never reached its terminal
    // record: a "final" line here would claim a finish the crash never got to,
    // and the recovery scan below would skip the recording.
    assert!(
        records
            .iter()
            .all(|record| record["kind"] != json!("final")),
        "the killed recording's journal claims a finish the crash never reached: {records:?}"
    );

    let recovered = scratch.cli(&[
        "--live-chapter-markers",
        &json!({"action": "recover", "directory": captures.to_str().unwrap()}).to_string(),
    ]);
    let listed: Vec<&str> = recovered["recordings"]
        .as_array()
        .unwrap_or_else(|| panic!("the recovery lists nothing: {recovered}"))
        .iter()
        .filter_map(|entry| entry["recording"].as_str())
        .collect();
    assert_eq!(
        listed.len(),
        1,
        "the recovery does not list the killed recording: {recovered}"
    );
    assert!(
        listed[0].ends_with(".mp4") || listed[0].ends_with(".mkv") || listed[0].ends_with(".mov"),
        "the recovery lists {} which is not a recording",
        listed[0]
    );
}

/// The shipped widget declarations still carry the digest of their own body, so
/// a control the binding runs cannot be added without re-signing the document.
#[test]
fn the_shipped_widget_declarations_carry_their_content_digests() {
    let widgets = [
        "design/widgets/widget.disc-library.operations.dzv3",
        "design/widgets/widget.disc-library.pro-studio-workspace.dzv3",
    ];
    for widget in widgets {
        let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(widget))
            .unwrap_or_else(|error| panic!("{widget} could not be read: {error}"));
        let mut document: Value = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("{widget} is not JSON: {error}"));
        let stored = document["content_digest"]
            .as_str()
            .unwrap_or_else(|| panic!("{widget} carries no content digest"))
            .to_owned();
        document.as_object_mut().unwrap().remove("content_digest");
        let canonical = serde_json::to_string(&document).unwrap();
        let digest = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
        assert_eq!(
            digest, stored,
            "{widget} does not carry the digest of its own body"
        );

        // The two new controls are bound in the declaration the control surface
        // validates against.
        if widget.ends_with("pro-studio-workspace.dzv3") {
            assert!(
                text.contains("pro:chapter_marker"),
                "{widget} binds no chapter marker control"
            );
            assert!(
                text.contains("pro:split_recording"),
                "{widget} binds no split control"
            );
        }
    }

    let catalog =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/settings_registry.rs"))
            .unwrap();
    assert!(
        catalog.contains("\"live_chapter_markers\""),
        "the operations catalog does not name the operation"
    );
}

// ---------------------------------------------------------------------------
// Regression tests for audited P0/P1/P2 defects
// ---------------------------------------------------------------------------

/// Decode every media frame of `path` with `ffmpeg` to prove chunk offsets and
/// container structure are intact, not merely readable by `-show_chapters`.
fn assert_ffmpeg_decodes_cleanly(path: &Path) {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            path.to_str().expect("UTF-8 path"),
            "-f",
            "null",
            "-",
        ])
        .output()
        .unwrap_or_else(|error| panic!("ffmpeg could not run: {error}"));
    assert!(
        out.status.success(),
        "ffmpeg decode failed on {} (rc={:?}):\nstderr: {}",
        path.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.trim().is_empty(),
        "ffmpeg emitted decode errors on {}:\n{stderr}",
        path.display()
    );
}

/// Independent ISO BMFF inspection: return `(mdat_payload_start, mdat_end)` and
/// all chunk offsets from `stco`/`co64` inside `moov`.
fn iso_mdat_and_chunk_offsets(bytes: &[u8]) -> ((usize, usize), Vec<u64>) {
    let mdat = box_child(bytes, 0, bytes.len(), *b"mdat").expect("ISO file carries mdat");
    let moov = box_child(bytes, 0, bytes.len(), *b"moov").expect("ISO file carries moov");
    let mut stack = vec![moov];
    let mut offsets = Vec::new();
    while let Some((start, end)) = stack.pop() {
        let mut cursor = start;
        while cursor < end {
            let Some((payload_start, payload_end)) = box_range(bytes, cursor) else {
                break;
            };
            let tag = box_tag(bytes, cursor);
            if tag == *b"stco" {
                let count = u32::from_be_bytes(
                    bytes[payload_start + 4..payload_start + 8]
                        .try_into()
                        .unwrap(),
                ) as usize;
                for i in 0..count {
                    let at = payload_start + 8 + i * 4;
                    offsets.push(u64::from(u32::from_be_bytes(
                        bytes[at..at + 4].try_into().unwrap(),
                    )));
                }
            } else if tag == *b"co64" {
                let count = u32::from_be_bytes(
                    bytes[payload_start + 4..payload_start + 8]
                        .try_into()
                        .unwrap(),
                ) as usize;
                for i in 0..count {
                    let at = payload_start + 8 + i * 8;
                    offsets.push(u64::from_be_bytes(bytes[at..at + 8].try_into().unwrap()));
                }
            } else if matches!(
                &tag,
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"dinf"
            ) {
                stack.push((payload_start, payload_end));
            }
            cursor = payload_end;
        }
    }
    (mdat, offsets)
}

/// Independent Matroska inspection: return `(cluster_rel_positions, cue_cluster_positions)`.
fn mkv_clusters_and_cue_positions(bytes: &[u8]) -> (Vec<u64>, Vec<u64>) {
    let (_, id_len) = ebml_vint(bytes, 0, true).expect("EBML id");
    let (hdr_size, sz_len) = ebml_vint(bytes, id_len, false).expect("EBML size");
    let seg_at = id_len + sz_len + hdr_size as usize;
    let (seg_id, seg_id_len) = ebml_vint(bytes, seg_at, true).expect("Segment id");
    assert_eq!(seg_id as u32, EBML_SEGMENT);
    let (seg_size, seg_sz_len) =
        ebml_vint(bytes, seg_at + seg_id_len, false).expect("Segment size");
    let seg_body = seg_at + seg_id_len + seg_sz_len;
    let seg_end = if seg_size == (1u64 << (7 * seg_sz_len)) - 1 {
        bytes.len()
    } else {
        (seg_body + seg_size as usize).min(bytes.len())
    };
    let mut clusters = Vec::new();
    let mut cues_positions = Vec::new();
    let mut cursor = seg_body;
    while cursor < seg_end {
        let Some((id, il)) = ebml_vint(bytes, cursor, true) else {
            break;
        };
        let Some((sz, sl)) = ebml_vint(bytes, cursor + il, false) else {
            break;
        };
        let body = cursor + il + sl;
        let payload_end = if sz == (1u64 << (7 * sl)) - 1 {
            seg_end
        } else {
            (body + sz as usize).min(seg_end)
        };
        match id as u32 {
            0x1F_43_B6_75 => clusters.push((cursor - seg_body) as u64),
            0x1C_53_BB_6B => {
                for (pid, ps, pe) in ebml_children(bytes, body, payload_end) {
                    if pid != 0xBB {
                        continue;
                    }
                    for (tid, ts, te) in ebml_children(bytes, ps, pe) {
                        if tid != 0xB7 {
                            continue;
                        }
                        for (cid, cs, ce) in ebml_children(bytes, ts, te) {
                            if cid == 0xF1 {
                                cues_positions.push(ebml_uint(bytes, cs, ce));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        cursor = payload_end;
    }
    (clusters, cues_positions)
}

fn push_test_ebml_id(out: &mut Vec<u8>, id: u32) {
    if id <= 0xFF {
        out.push(id as u8);
    } else if id <= 0xFFFF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else if id <= 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes()[1..4]);
    } else {
        out.extend_from_slice(&id.to_be_bytes());
    }
}

fn push_test_ebml_elem(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    push_test_ebml_id(out, id);
    if body.len() < 0x7F {
        out.push(0x80 | body.len() as u8);
    } else if body.len() < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | body.len() as u16).to_be_bytes());
    } else {
        let raw = (0x20_0000u32 | body.len() as u32).to_be_bytes();
        out.extend_from_slice(&raw[1..4]);
    }
    out.extend_from_slice(body);
}

fn push_test_ebml_uint(out: &mut Vec<u8>, id: u32, val: u64) {
    let raw = val.to_be_bytes();
    let first = raw.iter().position(|b| *b != 0).unwrap_or(7);
    push_test_ebml_elem(out, id, &raw[first..]);
}

/// Build a valid Matroska file with a 4-byte definite Segment size, a 4-byte
/// `f32` Duration, a custom `TimestampScale`, one Cluster, and Cues pointing to
/// that Cluster.
fn build_4byte_segment_f32_duration_mkv(timestamp_scale_ns: u64, duration_ticks: f32) -> Vec<u8> {
    let mut ebml_body = Vec::new();
    push_test_ebml_elem(&mut ebml_body, 0x4282, b"matroska");
    let mut file = Vec::new();
    push_test_ebml_elem(&mut file, 0x1A45_DFA3, &ebml_body);

    // Segment body: Info + Cluster + Cues.
    let mut info_body = Vec::new();
    push_test_ebml_uint(&mut info_body, 0x2A_D7_B1, timestamp_scale_ns);
    push_test_ebml_elem(&mut info_body, 0x4489, &duration_ticks.to_be_bytes());
    let mut seg_body = Vec::new();
    push_test_ebml_elem(&mut seg_body, 0x1549_A966, &info_body);

    let cluster_rel_pos = seg_body.len() as u64;
    let mut cluster_body = Vec::new();
    push_test_ebml_uint(&mut cluster_body, 0xE7, 0);
    push_test_ebml_elem(&mut seg_body, 0x1F43_B675, &cluster_body);

    let mut cue_track_pos = Vec::new();
    push_test_ebml_uint(&mut cue_track_pos, 0xF7, 1);
    push_test_ebml_uint(&mut cue_track_pos, 0xF1, cluster_rel_pos);
    let mut cue_point = Vec::new();
    push_test_ebml_uint(&mut cue_point, 0xB3, 0);
    push_test_ebml_elem(&mut cue_point, 0xB7, &cue_track_pos);
    let mut cues_body = Vec::new();
    push_test_ebml_elem(&mut cues_body, 0xBB, &cue_point);
    push_test_ebml_elem(&mut seg_body, 0x1C53_BB6B, &cues_body);

    // Segment header with 4-byte definite VINT size (marker 0x10).
    push_test_ebml_id(&mut file, EBML_SEGMENT);
    let seg_len_vint4 = 0x1000_0000u32 | (seg_body.len() as u32);
    file.extend_from_slice(&seg_len_vint4.to_be_bytes());
    file.extend_from_slice(&seg_body);
    file
}

/// P0-1 regression: faststart `hybrid_mp4` and `mp4` live recordings with
/// markers—and offline `embed_chapters` on a faststart recording—must shift
/// every `stco`/`co64` chunk offset into the moved `mdat` and decode cleanly.
#[test]
fn faststart_mp4_and_hybrid_mp4_decode_cleanly_after_chapter_embedding() {
    for container in ["hybrid_mp4", "mp4"] {
        let scratch = Scratch::new(&format!("p0-1-{container}"));
        scratch.cli(&["--settings-set", &format!("output.container={container}")]);
        let server = LiveServer::start(scratch.path());
        let output =
            record_with_markers(&server, &["Opening", "Closing"], Duration::from_millis(600));
        let bytes = fs::read(&output).unwrap();
        let ((mdat_payload, mdat_end), offsets) = iso_mdat_and_chunk_offsets(&bytes);
        assert!(
            !offsets.is_empty(),
            "{container}: expected non-empty stco/co64 offsets"
        );
        for offset in &offsets {
            assert!(
                (*offset as usize) >= mdat_payload && (*offset as usize) < mdat_end,
                "{container}: chunk offset {offset} outside mdat payload [{mdat_payload}, {mdat_end})"
            );
        }
        assert_ffmpeg_decodes_cleanly(&output);
        let chapters = chapters_of(&output);
        let labels: Vec<&str> = chapters.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(labels, vec!["Opening", "Closing"]);
    }

    // Also test offline embed_chapters on a clean 0-marker faststart hybrid_mp4.
    let scratch = Scratch::new("p0-1-offline");
    scratch.cli(&["--settings-set", "output.container=hybrid_mp4"]);
    let server = LiveServer::start(scratch.path());
    let clean = record_with_markers(&server, &[], Duration::from_millis(600));
    drop(server);
    assert_ffmpeg_decodes_cleanly(&clean);

    let embedded = scratch.path().join("offline-faststart.mp4");
    scratch.cli(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": clean.to_str().unwrap(),
            "output": embedded.to_str().unwrap(),
            "markers": [
                {"id": 1, "at_ms": 0, "label": "Start"},
                {"id": 2, "at_ms": 400, "label": "Part Two"}
            ]
        })
        .to_string(),
    ]);
    let bytes = fs::read(&embedded).unwrap();
    let ((mdat_payload, mdat_end), offsets) = iso_mdat_and_chunk_offsets(&bytes);
    for offset in &offsets {
        assert!(
            (*offset as usize) >= mdat_payload && (*offset as usize) < mdat_end,
            "offline faststart chunk offset {offset} outside mdat payload [{mdat_payload}, {mdat_end})"
        );
    }
    assert_ffmpeg_decodes_cleanly(&embedded);
}

/// P0-2a regression: embedding or replacing chapters in Matroska must keep
/// every `CueClusterPosition` aligned with actual `Cluster` offsets.
#[test]
fn matroska_cues_remain_aligned_after_live_and_offline_chapter_embedding() {
    let scratch = Scratch::new("p0-2a-mkv-cues");
    scratch.cli(&["--settings-set", "output.container=mkv"]);
    let server = LiveServer::start(scratch.path());
    let output = record_with_markers(&server, &["Intro", "Outro"], Duration::from_millis(600));
    drop(server);

    let bytes = fs::read(&output).unwrap();
    let (clusters, cue_positions) = mkv_clusters_and_cue_positions(&bytes);
    assert!(!clusters.is_empty(), "MKV must carry at least one Cluster");
    assert!(!cue_positions.is_empty(), "MKV must carry Cues");
    for pos in &cue_positions {
        assert!(
            clusters.contains(pos),
            "live MKV CueClusterPosition {pos} does not match any Cluster offset {clusters:?}"
        );
    }
    assert_ffmpeg_decodes_cleanly(&output);

    // Offline replace with larger chapter payload must keep Cues aligned too.
    let replaced = scratch.path().join("replaced.mkv");
    scratch.cli(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": replaced.to_str().unwrap(),
            "markers": [
                {"id": 1, "at_ms": 0, "label": "A much longer replacement chapter one"},
                {"id": 2, "at_ms": 300, "label": "Second replacement chapter"},
                {"id": 3, "at_ms": 600, "label": "Third replacement chapter"}
            ]
        })
        .to_string(),
    ]);
    let replaced_bytes = fs::read(&replaced).unwrap();
    let (clusters2, cue_positions2) = mkv_clusters_and_cue_positions(&replaced_bytes);
    for pos in &cue_positions2 {
        assert!(
            clusters2.contains(pos),
            "offline replaced MKV CueClusterPosition {pos} does not match any Cluster offset {clusters2:?}"
        );
    }
    assert_ffmpeg_decodes_cleanly(&replaced);
}

/// P0-2b, P0-2c, P0-2d regression: 4-byte definite Segment VINT size preserves
/// its marker bit, 4-byte f32 Duration + TimestampScale computes exact duration
/// for `recover(finalize=true)`, and 1-char chapters (`start_ms=0`, `"A"`) read
/// back cleanly.
#[test]
fn matroska_definite_segment_4byte_float_duration_and_short_chapters() {
    let scratch = Scratch::new("p0-2bcd-mkv");
    // 4000.0 ticks * 500_000 ns/tick = 2_000_000_000 ns = 2000 ms.
    let raw_mkv = build_4byte_segment_f32_duration_mkv(500_000, 4000.0f32);
    let source = scratch.path().join("short-seg.mkv");
    fs::write(&source, &raw_mkv).unwrap();

    // Offline embed with 1-char labels and start_ms=0 (3-byte EBML elements).
    let embedded = scratch.path().join("short-seg-embedded.mkv");
    let res = scratch.cli(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": source.to_str().unwrap(),
            "output": embedded.to_str().unwrap(),
            "markers": [
                {"id": 1, "at_ms": 0, "label": "A"},
                {"id": 2, "at_ms": 1000, "label": "B"}
            ]
        })
        .to_string(),
    ]);
    assert_eq!(res["chapters"], json!(2));
    assert_eq!(
        chapters_of(&embedded),
        vec![(0, "A".to_owned()), (1000, "B".to_owned())]
    );
    let embedded_bytes = fs::read(&embedded).unwrap();
    let (clusters, cues) = mkv_clusters_and_cue_positions(&embedded_bytes);
    assert_eq!(
        cues, clusters,
        "Cues must track shifted Cluster on 4-byte Segment MKV"
    );

    // Salvage recover(finalize=true) on a copy with unfinished journal.
    let salvage_dir = scratch.path().join("salvage");
    fs::create_dir_all(&salvage_dir).unwrap();
    let rec_mkv = salvage_dir.join("clip.mkv");
    fs::write(&rec_mkv, &raw_mkv).unwrap();
    let journal_path = salvage_dir.join("clip.markers.json");
    fs::write(
        &journal_path,
        "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":500,\"label\":\"Halfway\",\"source\":\"rpc\",\"metadata\":null}\n",
    )
    .unwrap();

    let recovered = scratch.cli(&[
        "--live-chapter-markers",
        "recover",
        &json!({
            "action": "recover",
            "directory": salvage_dir.to_str().unwrap(),
            "finalize": true
        })
        .to_string(),
    ]);
    assert_eq!(recovered["unfinished"], json!(1));
    assert_eq!(recovered["finalized"][0]["duration_ms"], json!(2000));
    assert_eq!(recovered["finalized"][0]["chapters"], json!(1));
    assert_eq!(chapters_of(&rec_mkv), vec![(500, "Halfway".to_owned())]);
}

/// P1-1 regression: direct MCP schema exposes `pause`, `resume`, `markers`,
/// `journal`, `finalize`, omits rejected `at_ms`/`chapters`, and refuses mixed
/// `input` + direct arguments.
#[test]
fn mcp_direct_schema_supports_embed_recover_pause_resume_and_refuses_mixed_input() {
    let scratch = Scratch::new("p1-1-mcp");
    let server = LiveServer::start(scratch.path());

    // Inspect advertised tools/list schema.
    let listed = server.tools_list();
    let tool = listed["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == json!("live_chapter_markers"))
        .expect("live_chapter_markers tool");
    let actions: Vec<&str> = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("action enum")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        actions.contains(&"pause"),
        "MCP schema missing pause: {actions:?}"
    );
    assert!(
        actions.contains(&"resume"),
        "MCP schema missing resume: {actions:?}"
    );
    let props = tool["inputSchema"]["properties"]
        .as_object()
        .expect("properties");
    assert!(props.contains_key("markers"), "MCP schema missing markers");
    assert!(props.contains_key("journal"), "MCP schema missing journal");
    assert!(
        props.contains_key("finalize"),
        "MCP schema missing finalize"
    );
    assert!(
        !props.contains_key("at_ms"),
        "MCP schema should not advertise rejected at_ms"
    );
    assert!(
        !props.contains_key("chapters"),
        "MCP schema should not advertise rejected chapters"
    );

    // Mixed `input` + direct arguments must be refused.
    let mixed_err = server.refused(
        "live_chapter_markers",
        json!({"input": {"action": "status"}, "action": "status"}),
    );
    assert!(
        mixed_err.contains("input") || mixed_err.contains("direct"),
        "unexpected mixed-input error: {mixed_err}"
    );

    // Direct pause and resume on a live recording.
    server.ok("capture_start", json!({"name": "mcp-pause-run"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(250));
    server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "Before Pause"}),
    );
    let paused = server.ok("live_chapter_markers", json!({"action": "pause"}));
    assert_eq!(paused["action"], json!("pause"));
    std::thread::sleep(Duration::from_millis(200));
    let resumed = server.ok("live_chapter_markers", json!({"action": "resume"}));
    assert_eq!(resumed["action"], json!("resume"));
    std::thread::sleep(Duration::from_millis(400));
    let receipt = server.stop_after_markers();
    let output = PathBuf::from(receipt["output"].as_str().unwrap());
    let journal = output.with_file_name(format!(
        "{}.markers.json",
        output.file_stem().unwrap().to_str().unwrap()
    ));

    // Direct MCP embed_chapters with `markers`.
    let out_markers = scratch.path().join("mcp-markers.mp4");
    let embedded_m = server.ok(
        "live_chapter_markers",
        json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": out_markers.to_str().unwrap(),
            "markers": [
                {"id": 1, "at_ms": 0, "label": "One"},
                {"id": 2, "at_ms": 300, "label": "Two"}
            ]
        }),
    );
    assert_eq!(embedded_m["chapters"], json!(2));

    // Direct MCP embed_chapters with `journal`.
    let out_journal = scratch.path().join("mcp-journal.mp4");
    let embedded_j = server.ok(
        "live_chapter_markers",
        json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": out_journal.to_str().unwrap(),
            "journal": journal.to_str().unwrap()
        }),
    );
    assert_eq!(embedded_j["chapters"], json!(1));

    // Direct MCP recover with `finalize: true`.
    let rec_dir = scratch.path().join("mcp-recover");
    fs::create_dir_all(&rec_dir).unwrap();
    let rec_file = rec_dir.join("unfinished.mp4");
    fs::copy(&output, &rec_file).unwrap();
    fs::write(
        rec_dir.join("unfinished.markers.json"),
        "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":10,\"label\":\"Recovered\",\"source\":\"rpc\",\"metadata\":null}\n",
    )
    .unwrap();
    let salvaged = server.ok(
        "live_chapter_markers",
        json!({
            "action": "recover",
            "directory": rec_dir.to_str().unwrap(),
            "finalize": true
        }),
    );
    assert_eq!(
        salvaged["unfinished"],
        json!(1),
        "salvage result: {salvaged}"
    );
    assert!(
        salvaged["finalized"][0]["duration_ms"]
            .as_u64()
            .unwrap_or(0)
            >= 10,
        "salvage duration_ms too short: {salvaged}"
    );
    assert_eq!(
        salvaged["finalized"][0]["chapters"],
        json!(1),
        "salvage did not write chapter: {salvaged}"
    );
}

/// P1-4 regression: attempting two markers at the same frozen timestamp while
/// paused must not break `capture_stop` or leave global `CURRENT` stuck.
#[test]
fn duplicate_timestamp_while_paused_does_not_fail_stop_or_stick_session() {
    let scratch = Scratch::new("p1-4-dup-paused");
    let server = LiveServer::start(scratch.path());
    server.ok("capture_start", json!({"name": "dup-paused-run"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(250));
    server.ok("live_chapter_markers", json!({"action": "pause"}));
    let first = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "M1"}),
    );
    assert_eq!(first["marker"]["label"], json!("M1"));
    // A second marker at the identical frozen paused timestamp must be refused
    // cleanly rather than poisoning `capture_stop`.
    let _dup_refusal = server.refused(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "M2"}),
    );
    server.ok("live_chapter_markers", json!({"action": "resume"}));
    std::thread::sleep(Duration::from_millis(400));
    let receipt = server.stop_after_markers();
    let output = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_eq!(
        chapters_of(&output)
            .into_iter()
            .map(|(_, l)| l)
            .collect::<Vec<_>>(),
        vec!["M1".to_owned()]
    );
    let status = server.ok("live_chapter_markers", json!({"action": "status"}));
    assert_eq!(
        status["recording"],
        json!(false),
        "global marker session stayed stuck after stop: {status}"
    );
}

/// P2-3 regression: offline `embed_chapters` with empty `markers: []` refuses
/// without writing an orphan file, and same resolved path (`./`) is refused.
#[test]
fn offline_embed_refuses_empty_markers_without_orphan_and_refuses_same_resolved_path() {
    let scratch = Scratch::new("p2-3-offline");
    let server = LiveServer::start(scratch.path());
    let output = record_with_markers(&server, &["One"], Duration::from_millis(500));
    drop(server);

    let orphan = scratch.path().join("should-not-exist.mp4");
    let (ok, stdout, stderr) = scratch.cli_status(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": orphan.to_str().unwrap(),
            "markers": []
        })
        .to_string(),
    ]);
    assert!(!ok, "empty markers must be refused: {stdout}{stderr}");
    assert!(
        !orphan.exists(),
        "failed offline embed left orphan file behind at {}",
        orphan.display()
    );

    let same_via_dot = output
        .parent()
        .unwrap()
        .join(".")
        .join(output.file_name().unwrap());
    let (ok2, stdout2, stderr2) = scratch.cli_status(&[
        "--live-chapter-markers",
        "embed_chapters",
        &json!({
            "action": "embed_chapters",
            "source": output.to_str().unwrap(),
            "output": same_via_dot.to_str().unwrap(),
            "markers": [{"id": 1, "at_ms": 0, "label": "Overwrite"}]
        })
        .to_string(),
    ]);
    assert!(
        !ok2,
        "resolved same-path embed via `.` must be refused: {stdout2}{stderr2}"
    );
}

/// P1-1 regression: pausing via `recording_pause` freezes `live_chapter_markers`
/// `timeline_ms`, refuses duplicate paused timestamps, excludes the paused span
/// from post-resume markers, and pausing via `live_chapter_markers` pauses
/// `PauseController` (`recording_pause` + `studio_status`) in exact agreement.
#[test]
fn recording_pause_and_live_chapter_markers_stay_in_sync_end_to_end() {
    let scratch = Scratch::new("p1-1-pause-sync");
    let server = LiveServer::start(scratch.path());

    server.ok("capture_start", json!({"name": "pause-sync-e2e"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(250));

    // 1. Pause via `recording_pause` and verify `live_chapter_markers` pauses immediately.
    let rec_paused = server.ok("recording_pause", json!({"action": "pause"}));
    assert_eq!(rec_paused["state"], json!("paused"));
    assert_eq!(rec_paused["paused"], json!(true));
    assert_eq!(rec_paused["pause_count"], json!(1));

    let lcm_paused = server.ok("live_chapter_markers", json!({"action": "status"}));
    assert_eq!(
        lcm_paused["paused"],
        json!(true),
        "live_chapter_markers did not pause when recording_pause paused: {lcm_paused}"
    );
    let frozen_ms = lcm_paused["timeline_ms"].as_u64().unwrap();

    // First marker while paused succeeds; duplicate at same frozen timestamp is refused.
    let m1 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "DuringRecPause"}),
    );
    assert_eq!(m1["marker"]["at_ms"].as_u64().unwrap(), frozen_ms);
    let dup_err = server.refused(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "DupDuringRecPause"}),
    );
    assert!(
        dup_err.contains("while paused"),
        "expected paused duplicate refusal, got: {dup_err}"
    );

    // Sleep 1200ms while paused: timeline_ms must stay frozen and paused_ms must grow.
    std::thread::sleep(Duration::from_millis(1200));
    let lcm_still_paused = server.ok("live_chapter_markers", json!({"action": "status"}));
    assert_eq!(lcm_still_paused["paused"], json!(true));
    assert_eq!(
        lcm_still_paused["timeline_ms"].as_u64().unwrap(),
        frozen_ms,
        "timeline_ms drifted while paused via recording_pause: {lcm_still_paused}"
    );
    assert!(
        lcm_still_paused["paused_ms"].as_u64().unwrap() >= 1100,
        "paused_ms did not accumulate while paused via recording_pause: {lcm_still_paused}"
    );

    // 2. Resume via `recording_pause` and verify post-resume marker excludes the 1.2s pause.
    let rec_resumed = server.ok("recording_pause", json!({"action": "resume"}));
    assert_eq!(rec_resumed["state"], json!("recording"));
    assert_eq!(rec_resumed["paused"], json!(false));

    std::thread::sleep(Duration::from_millis(80));
    let m2 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "AfterRecPause"}),
    );
    let after_ms = m2["marker"]["at_ms"].as_u64().unwrap();
    assert!(
        after_ms > frozen_ms && after_ms < frozen_ms + 700,
        "post-resume marker at {after_ms}ms failed to exclude 1200ms pause (frozen={frozen_ms}ms)"
    );

    // 3. Reverse direction: pause via `live_chapter_markers` -> `recording_pause` & `studio_status` agree.
    let lcm_p2 = server.ok("live_chapter_markers", json!({"action": "pause"}));
    assert_eq!(lcm_p2["action"], json!("pause"));
    let rec_status = server.ok("recording_pause", json!({"action": "status"}));
    assert_eq!(
        rec_status["paused"],
        json!(true),
        "recording_pause did not pause when live_chapter_markers paused: {rec_status}"
    );
    assert_eq!(rec_status["state"], json!("paused"));
    assert_eq!(rec_status["pause_count"], json!(2));
    let studio_st = server.ok("studio_status", json!({}));
    assert_eq!(studio_st["capture"]["paused"], json!(true));
    assert_eq!(studio_st["capture"]["state"], json!("paused"));

    // 4. Resume via `recording_pause` -> `live_chapter_markers` resumes cleanly.
    std::thread::sleep(Duration::from_millis(200));
    let rec_r2 = server.ok("recording_pause", json!({"action": "resume"}));
    assert_eq!(rec_r2["paused"], json!(false));
    let lcm_r2 = server.ok("live_chapter_markers", json!({"action": "status"}));
    assert_eq!(lcm_r2["paused"], json!(false));
    assert!(
        lcm_r2["paused_ms"].as_u64().unwrap() >= 1300,
        "paused_ms missing second pause span: {lcm_r2}"
    );

    std::thread::sleep(Duration::from_millis(400));
    let receipt = server.stop_after_markers();
    let output = PathBuf::from(receipt["output"].as_str().unwrap());
    assert_ffmpeg_decodes_cleanly(&output);
    let chapters = chapters_of(&output);
    let labels: Vec<&str> = chapters.iter().map(|(_, l)| l.as_str()).collect();
    assert_eq!(labels, vec!["DuringRecPause", "AfterRecPause"]);
    let duration_ms = receipt["duration_ms"].as_u64().unwrap();
    assert!(
        chapters[1].0 <= duration_ms + 100,
        "chapter AfterRecPause ({}ms) landed past recorded duration ({}ms)",
        chapters[1].0,
        duration_ms
    );

    let idle = server.ok("live_chapter_markers", json!({"action": "status"}));
    assert_eq!(idle["recording"], json!(false));
}

/// P2-2 regression: a macro `add_chapter_marker` step attributes `source: "hotkey"`
/// in live responses and the crash-safe journal.
#[test]
fn macro_add_chapter_marker_attributes_hotkey_source() {
    let scratch = Scratch::new("p2-2-macro-hk");
    let profile = scratch.path().join("macro-profile.json");
    fs::write(
        &profile,
        serde_json::to_string_pretty(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [],
            "macros": [
                {
                    "name": "drop-mark",
                    "steps": [
                        {"delay_ms": 0, "operation": {"kind": "add_chapter_marker", "label": "From a macro"}}
                    ]
                }
            ],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    let server = LiveServer::start(scratch.path());
    server.ok(
        "hotkey_profile_load",
        json!({"path": profile.to_str().unwrap()}),
    );
    server.ok("capture_start", json!({"name": "macro-hk-run"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(15));
    std::thread::sleep(Duration::from_millis(250));

    let ran = server.ok("macro_run", json!({"name": "drop-mark"}));
    assert_eq!(ran["actions_run"], json!(1), "{ran}");
    assert_eq!(
        ran["results"][0]["marker"]["label"],
        json!("From a macro"),
        "{ran}"
    );
    assert_eq!(
        ran["results"][0]["marker"]["source"],
        json!("hotkey"),
        "macro add_chapter_marker must attribute source=hotkey: {ran}"
    );

    std::thread::sleep(Duration::from_millis(350));
    let receipt = server.ok("capture_stop", json!({}));
    let output = PathBuf::from(receipt["output"].as_str().unwrap());
    let journal_path = output.with_file_name(format!(
        "{}.markers.json",
        output.file_stem().unwrap().to_str().unwrap()
    ));
    let journal_text = fs::read_to_string(&journal_path).expect("journal written");
    assert!(
        journal_text.contains("\"source\":\"hotkey\""),
        "macro marker missing source=hotkey in journal: {journal_text}"
    );
}

/// P0-1 regression: `SIGKILL`ing a live recording in the default crash-safe
/// `hybrid_mp4` container (both clean-fragment-boundary and torn trailing
/// `mdat`) followed by `recover(finalize=true)` salvages surviving fragments,
/// embeds every surviving chapter marker, decodes cleanly under `ffmpeg`, and
/// exposes every chapter via `ffprobe`.
#[test]
fn crashed_hybrid_mp4_and_torn_tail_recover_finalize_preserves_all_chapters() {
    let scratch = Scratch::new("p0-1-hybrid-crash-salvage");
    scratch.cli(&["--settings-set", "output.container=hybrid_mp4"]);
    let mut server = LiveServer::start(scratch.path());
    server.ok("capture_start", json!({"name": "crash-hybrid"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(20));
    let m1 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "SurvivedOne"}),
    );
    let m1_ms = m1["marker"]["at_ms"].as_u64().unwrap();
    std::thread::sleep(Duration::from_millis(350));
    let m2 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "SurvivedTwo"}),
    );
    let m2_ms = m2["marker"]["at_ms"].as_u64().unwrap();
    assert!(m2_ms > m1_ms);

    // Wait until a durable `moof` fragment covering `m2_ms` has flushed to disk.
    let captures = scratch.path().join("captures");
    let status = server.ok("live_chapter_markers", json!({"action": "status"}));
    let crashed_mp4 = PathBuf::from(status["output"].as_str().unwrap());
    let crashed_journal = PathBuf::from(status["journal"].as_str().unwrap());
    assert_eq!(crashed_mp4.extension().unwrap(), "mp4");
    assert_eq!(crashed_mp4.parent(), Some(captures.as_path()));
    let frames_at_m2 = wait_for_capture_frames(&server, 1, Duration::from_secs(20));
    let target_frames = frames_at_m2 + 7;
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let frames = server.ok("studio_status", json!({}))["capture"]["frames"]
            .as_u64()
            .unwrap_or(0);
        let dur_ok = disc_library::live_chapter_markers::media_duration_ms(&crashed_mp4)
            .is_ok_and(|ms| ms >= m2_ms);
        if frames >= target_frames && dur_ok {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "hybrid_mp4 did not flush a fragment past {m2_ms}ms within 30s (frames={frames}/{target_frames}, dur={:?})",
            disc_library::live_chapter_markers::media_duration_ms(&crashed_mp4)
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    server.kill();

    assert!(crashed_mp4.is_file(), "crashed hybrid_mp4 missing");
    assert!(crashed_journal.is_file(), "crashed journal missing");

    // Prepare a second copy simulating mid-write power loss with a torn
    // trailing `mdat` (declared 4096 bytes, truncated after 20 bytes).
    let torn_dir = scratch.path().join("torn-hybrid");
    fs::create_dir_all(&torn_dir).unwrap();
    let torn_mp4 = torn_dir.join("torn-hybrid.mp4");
    let mut torn_bytes = fs::read(&crashed_mp4).unwrap();
    torn_bytes.extend_from_slice(&4096u32.to_be_bytes());
    torn_bytes.extend_from_slice(b"mdat");
    torn_bytes.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44]);
    fs::write(&torn_mp4, &torn_bytes).unwrap();
    fs::copy(&crashed_journal, torn_dir.join("torn-hybrid.markers.json")).unwrap();

    for (label, dir, media) in [
        ("sigkill-hybrid", &captures, &crashed_mp4),
        ("torn-tail-hybrid", &torn_dir, &torn_mp4),
    ] {
        let salvaged = scratch.cli(&[
            "--live-chapter-markers",
            "recover",
            &json!({
                "action": "recover",
                "directory": dir.to_str().unwrap(),
                "finalize": true
            })
            .to_string(),
        ]);
        assert_eq!(salvaged["unfinished"], json!(1), "{label}: {salvaged}");
        assert_eq!(
            salvaged["finalized"][0]["recovered"],
            json!(true),
            "{label}: {salvaged}"
        );
        assert!(
            salvaged["finalized"][0]["duration_ms"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "{label}: duration_ms must be > 0: {salvaged}"
        );
        assert_eq!(
            salvaged["finalized"][0]["chapters"],
            json!(2),
            "{label}: both surviving markers must be embedded: {salvaged}"
        );
        assert_ffmpeg_decodes_cleanly(media);
        let probed = ffprobe_chapters(media);
        let titles: Vec<&str> = probed["chapters"]
            .as_array()
            .expect("ffprobe chapters array")
            .iter()
            .filter_map(|c| c["tags"]["title"].as_str())
            .collect();
        assert_eq!(
            titles,
            vec!["SurvivedOne", "SurvivedTwo"],
            "{label}: ffprobe chapters mismatch: {probed}"
        );
    }
}

/// P0-1 regression: `SIGKILL`ing a live `mkv` recording (with flushed clusters)
/// and a torn trailing `Cluster` copy recovers real duration, embeds every
/// surviving marker, and decodes cleanly under `ffmpeg`/`ffprobe`; while a
/// 0-frame crashed `hybrid_mp4` or `mkv` leaves its unfinished journal intact
/// rather than sealing `chapters: 0`.
#[test]
fn crashed_mkv_and_zero_frame_media_recover_finalize_behavior() {
    let scratch = Scratch::new("p0-1-mkv-crash-salvage");
    scratch.cli(&["--settings-set", "output.container=mkv"]);
    let mut server = LiveServer::start(scratch.path());
    server.ok("capture_start", json!({"name": "crash-mkv"}));
    wait_for_capture_frames(&server, 1, Duration::from_secs(20));
    let m1 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "MkvMarkOne"}),
    );
    let m1_ms = m1["marker"]["at_ms"].as_u64().unwrap();
    std::thread::sleep(Duration::from_millis(350));
    let m2 = server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "MkvMarkTwo"}),
    );
    let m2_ms = m2["marker"]["at_ms"].as_u64().unwrap();
    assert!(m2_ms > m1_ms);

    // Wait until durable Matroska Clusters covering `m2_ms` are flushed on disk.
    let captures = scratch.path().join("captures");
    let status = server.ok("live_chapter_markers", json!({"action": "status"}));
    let crashed_mkv = PathBuf::from(status["output"].as_str().unwrap());
    let crashed_journal = PathBuf::from(status["journal"].as_str().unwrap());
    assert_eq!(crashed_mkv.extension().unwrap(), "mkv");
    assert_eq!(crashed_mkv.parent(), Some(captures.as_path()));
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let dur_ok = disc_library::live_chapter_markers::media_duration_ms(&crashed_mkv)
            .is_ok_and(|ms| ms >= m2_ms);
        if dur_ok {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "mkv did not flush clusters past {m2_ms}ms within 30s (dur={:?})",
            disc_library::live_chapter_markers::media_duration_ms(&crashed_mkv)
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    server.kill();

    assert!(crashed_mkv.is_file(), "crashed mkv missing");

    // Make a torn-trailing-cluster copy as well.
    let torn_dir = scratch.path().join("torn-mkv");
    fs::create_dir_all(&torn_dir).unwrap();
    let torn_mkv = torn_dir.join("torn-mkv.mkv");
    let mut torn_bytes = fs::read(&crashed_mkv).unwrap();
    // Append truncated Cluster header claiming 2048 bytes with only 4 trailing bytes.
    torn_bytes.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75, 0x48, 0x00, 0xE7, 0x81, 0x01, 0xAA]);
    fs::write(&torn_mkv, &torn_bytes).unwrap();
    fs::copy(&crashed_journal, torn_dir.join("torn-mkv.markers.json")).unwrap();

    for (label, dir, media) in [
        ("sigkill-mkv", &captures, &crashed_mkv),
        ("torn-tail-mkv", &torn_dir, &torn_mkv),
    ] {
        let salvaged = scratch.cli(&[
            "--live-chapter-markers",
            "recover",
            &json!({
                "action": "recover",
                "directory": dir.to_str().unwrap(),
                "finalize": true
            })
            .to_string(),
        ]);
        assert_eq!(salvaged["unfinished"], json!(1), "{label}: {salvaged}");
        assert_eq!(
            salvaged["finalized"][0]["recovered"],
            json!(true),
            "{label}: {salvaged}"
        );
        assert!(
            salvaged["finalized"][0]["duration_ms"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "{label}: duration_ms must be > 0: {salvaged}"
        );
        assert_eq!(
            salvaged["finalized"][0]["chapters"],
            json!(2),
            "{label}: both surviving MKV markers must be embedded: {salvaged}"
        );
        assert_ffmpeg_decodes_cleanly(media);
        let probed = ffprobe_chapters(media);
        let titles: Vec<&str> = probed["chapters"]
            .as_array()
            .expect("ffprobe chapters array")
            .iter()
            .filter_map(|c| c["tags"]["title"].as_str())
            .collect();
        assert_eq!(
            titles,
            vec!["MkvMarkOne", "MkvMarkTwo"],
            "{label}: {probed}"
        );
    }

    // Zero-frame unfinalized MKV with markers must NOT seal journal as final=0.
    let zero_dir = scratch.path().join("zero-frame-mkv");
    fs::create_dir_all(&zero_dir).unwrap();
    let mut zero_mkv = Vec::new();
    let mut ebml_body = Vec::new();
    push_test_ebml_elem(&mut ebml_body, 0x4282, b"matroska");
    push_test_ebml_elem(&mut zero_mkv, 0x1A45_DFA3, &ebml_body);
    push_test_ebml_id(&mut zero_mkv, EBML_SEGMENT);
    zero_mkv.extend_from_slice(&0x01FF_FFFF_FFFF_FFFFu64.to_be_bytes());
    let mut info_body = Vec::new();
    push_test_ebml_uint(&mut info_body, 0x2A_D7_B1, 1_000_000);
    info_body.extend_from_slice(&[0x44, 0x89, 0x88]);
    info_body.extend_from_slice(&0.0f64.to_be_bytes());
    push_test_ebml_elem(&mut zero_mkv, 0x1549_A966, &info_body);
    fs::write(zero_dir.join("empty.mkv"), &zero_mkv).unwrap();
    fs::write(
        zero_dir.join("empty.markers.json"),
        "{\"v\":1,\"kind\":\"marker\",\"id\":1,\"at_ms\":200,\"label\":\"KeepOpen\",\"source\":\"rpc\",\"metadata\":null}\n",
    )
    .unwrap();
    let zero_salvage = scratch.cli(&[
        "--live-chapter-markers",
        "recover",
        &json!({
            "action": "recover",
            "directory": zero_dir.to_str().unwrap(),
            "finalize": true
        })
        .to_string(),
    ]);
    assert_eq!(
        zero_salvage["finalized"][0]["recovered"],
        json!(false),
        "{zero_salvage}"
    );
    assert_eq!(
        zero_salvage["finalized"][0]["chapters"],
        json!(0),
        "{zero_salvage}"
    );
    let still_open = scratch.cli(&[
        "--live-chapter-markers",
        "recover",
        &json!({
            "action": "recover",
            "directory": zero_dir.to_str().unwrap(),
            "finalize": false
        })
        .to_string(),
    ]);
    assert_eq!(
        still_open["recordings"].as_array().map(Vec::len),
        Some(1),
        "zero-frame recovery must leave unfinished journal intact: {still_open}"
    );
}

/// P1-1 + P2-2a regression: offline `embed_chapters` rejects `at_ms = u64::MAX`
/// on both MP4 and MKV without panicking or writing an orphan output file.
#[test]
fn offline_embed_rejects_overflowing_timestamps_cleanly_on_mp4_and_mkv() {
    let scratch = Scratch::new("p1-1-overflow");
    let server = LiveServer::start(scratch.path());
    let mp4 = record_with_markers(&server, &[], Duration::from_millis(300));
    drop(server);

    let mkv = scratch.path().join("clean.mkv");
    fs::write(
        &mkv,
        build_4byte_segment_f32_duration_mkv(1_000_000, 2000.0f32),
    )
    .unwrap();

    for (label, source, ext) in [("mp4", &mp4, "mp4"), ("mkv", &mkv, "mkv")] {
        let out = scratch.path().join(format!("overflow-{label}.{ext}"));
        let (ok, stdout, stderr) = scratch.cli_status(&[
            "--live-chapter-markers",
            "embed_chapters",
            &json!({
                "action": "embed_chapters",
                "source": source.to_str().unwrap(),
                "output": out.to_str().unwrap(),
                "markers": [
                    {"id": 1, "at_ms": u64::MAX, "label": "TooFar"}
                ]
            })
            .to_string(),
        ]);
        assert!(
            !ok,
            "{label}: u64::MAX timestamp must be refused: {stdout}{stderr}"
        );
        assert!(
            format!("{stdout}{stderr}")
                .to_ascii_lowercase()
                .contains("overflow"),
            "{label}: refusal must name overflow: {stdout}{stderr}"
        );
        assert!(
            !out.exists(),
            "{label}: refused embed left orphan file at {}",
            out.display()
        );
    }
}

/// P2-1 regression: issuing `split_now` immediately after `capture_start` (when
/// segment 1 may still be at 0 frames) preserves the split request until at
/// least one frame is encoded instead of rotating a 0-frame segment and failing
/// the recording.
#[test]
fn early_manual_split_before_first_frame_produces_valid_segments_and_chapters() {
    let scratch = Scratch::new("p2-1-early-split");
    scratch.cli(&["--settings-set", "output.split_mode=manual"]);
    let server = LiveServer::start(scratch.path());

    server.ok("capture_start", json!({"name": "early-split-run"}));
    wait_for_marker_session_ready(&server, Duration::from_secs(15));
    server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "EarlySegOne"}),
    );
    std::thread::sleep(Duration::from_millis(5));
    // Issue split_now immediately without waiting for frame 0!
    server.ok("live_chapter_markers", json!({"action": "split_now"}));
    wait_for_capture_frames(&server, 4, Duration::from_secs(20));
    std::thread::sleep(Duration::from_millis(250));
    server.ok(
        "live_chapter_markers",
        json!({"action": "add_marker", "label": "EarlySegTwo"}),
    );
    std::thread::sleep(Duration::from_millis(350));

    let receipt = server.ok("capture_stop", json!({}));
    let seg1 = PathBuf::from(receipt["output"].as_str().unwrap());
    let seg2 = seg1.with_file_name(format!(
        "{}_part2.{}",
        seg1.file_stem().unwrap().to_str().unwrap(),
        seg1.extension().unwrap().to_str().unwrap()
    ));
    assert!(seg1.is_file(), "segment 1 missing at {}", seg1.display());
    assert!(seg2.is_file(), "segment 2 missing at {}", seg2.display());
    assert_ffmpeg_decodes_cleanly(&seg1);
    assert_ffmpeg_decodes_cleanly(&seg2);
    let ch1: Vec<String> = chapters_of(&seg1).into_iter().map(|(_, l)| l).collect();
    let ch2: Vec<String> = chapters_of(&seg2).into_iter().map(|(_, l)| l).collect();
    assert_eq!(ch1, vec!["EarlySegOne".to_owned()]);
    assert_eq!(ch2, vec!["EarlySegTwo".to_owned()]);
}
