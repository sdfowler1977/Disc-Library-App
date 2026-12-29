//! End-to-end checks for the subtitle image recognition: real VobSub
//! material carrying rendered words, read over the command line and the
//! served MCP surface, together with a failure that stays scoped to the
//! operation.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-subtitle-image-recognition-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--subtitle-image-recognition", &request.to_string()])
        .output()
        .expect("run disc-library --subtitle-image-recognition");
    assert!(
        out.status.success(),
        "CLI subtitle_image_recognition failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--subtitle-image-recognition", &request.to_string()])
        .output()
        .expect("run disc-library --subtitle-image-recognition");
    assert!(
        !out.status.success(),
        "CLI subtitle_image_recognition was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

// ---------------------------------------------------------------------------
// Real subtitle material
// ---------------------------------------------------------------------------

/// The words drawn into the picture, and the space between them.
const WORDS: [&str; 2] = ["HELLO", "WORLD"];

/// The width of one letter cell, and the column that follows it.
const CELL: usize = 6;
/// The column a word starts at.
const MARGIN: usize = 2;
/// The columns between two letters of one word.
const LETTER_GAP: usize = 1;
/// The columns between two words.
const WORD_GAP: usize = 3;
/// The rows the picture holds.
const ROWS: usize = 11;

/// Draw the words into a picture of colour codes, with the background at
/// zero and the ink at one.
///
/// The letters are drawn with the same six-by-nine cells the built-in font
/// draws with, so the picture holds the very shapes the reader is given.
fn draw_words() -> Vec<u8> {
    let cells: usize = WORDS
        .iter()
        .map(|word| word.chars().count())
        .sum::<usize>()
        * CELL
        + LETTER_GAP * (WORDS.iter().map(|word| word.chars().count() - 1).sum::<usize>())
        + WORD_GAP * (WORDS.len() - 1);
    let width = MARGIN * 2 + cells;
    let mut picture = vec![0u8; width * ROWS];
    let mut pen = MARGIN;
    for (number, word) in WORDS.iter().enumerate() {
        if number > 0 {
            pen += WORD_GAP;
        }
        for ch in word.chars() {
            let (rows, _) = disc_library::ui_font::glyph_6x9(ch);
            for (y, row) in rows.iter().enumerate() {
                for x in 0..CELL {
                    if row & (1 << (5 - x)) == 0 {
                        continue;
                    }
                    let column = pen + x;
                    if column < width && y < ROWS {
                        picture[y * width + column] = 1;
                    }
                }
            }
            pen += CELL + LETTER_GAP;
        }
    }
    picture
}

/// The runs of one row, in the two-bit form a VobSub stream carries.
///
/// A run of up to three pixels is written in one nibble, a run of up to
/// fifteen in two, and a longer run in three, and the end of the row is
/// written as the code that fills the rest of the line.
fn encode_row(row: &[u8]) -> Vec<u8> {
    let mut nibbles: Vec<u8> = Vec::new();
    let mut column = 0usize;
    while column < row.len() {
        let colour = row[column] & 3;
        let mut length = 1usize;
        while column + length < row.len() && (row[column + length] & 3) == colour {
            length += 1;
        }
        let mut left = length;
        while left > 0 {
            let take = left.min(63);
            let value = (take << 2) | colour as usize;
            if value < 16 {
                nibbles.push(value as u8);
            } else if value < 64 {
                nibbles.push((value >> 4) as u8);
                nibbles.push((value & 15) as u8);
            } else {
                nibbles.push(0);
                nibbles.push((value >> 4) as u8);
                nibbles.push((value & 15) as u8);
            }
            left -= take;
        }
        column += length;
    }
    // The code that fills the rest of the line, which ends the row.
    nibbles.push(0);
    nibbles.push(0);
    nibbles.push(0);
    nibbles.push(0);
    pack_nibbles(&nibbles)
}

/// The nibbles, most significant first, packed into bytes.
fn pack_nibbles(nibbles: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(nibbles.len() / 2 + 1);
    let mut index = 0usize;
    while index < nibbles.len() {
        let high = nibbles[index] & 0x0F;
        let low = nibbles.get(index + 1).copied().unwrap_or(0) & 0x0F;
        bytes.push((high << 4) | low);
        index += 2;
    }
    bytes
}

/// A raw VobSub stream that carries the words as one subtitle.
fn vobsub_stream() -> Vec<u8> {
    let picture = draw_words();
    let width = picture.len() / ROWS;
    let mut rle = Vec::new();
    for y in 0..ROWS {
        rle.extend_from_slice(&encode_row(&picture[y * width..(y + 1) * width]));
    }
    let mut stream = Vec::new();
    // The time of the subtitle, in the ninety-kilohertz count the stream uses.
    let ticks: u32 = 90_000;
    stream.extend_from_slice(&[
        ((ticks >> 24) & 0x3F) as u8,
        (ticks >> 16) as u8,
        (ticks >> 8) as u8,
        ticks as u8,
    ]);
    stream.extend_from_slice(&(rle.len() as u16).to_be_bytes());
    stream.extend_from_slice(&rle);
    stream
}

/// Write the words into a real VobSub stream and hand back its path.
fn write_source(folder: &Path) -> PathBuf {
    let path = folder.join("words.sub");
    fs::write(&path, vobsub_stream()).unwrap();
    path
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_reads_the_words_of_image_subtitles() {
    let scratch = ScratchDir::new("cli");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "language": "eng",
        }),
    );
    assert_eq!(result["kind"], json!("vobsub-stream"));
    assert_eq!(result["cues"], json!(1));
    assert_eq!(result["words"], json!(2));
    assert!(
        result["confidence"].as_f64().unwrap_or(0.0) > 0.5,
        "the words should be read with confidence, got {result}"
    );
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("HELLO") && text.contains("WORLD"),
        "the subtitles should hold the words that were drawn, got {text:?}"
    );
    assert!(
        text.starts_with("1\n00:00:01,000 -->"),
        "the subtitle should carry the time of the frame, got {text:?}"
    );
}

#[test]
fn the_command_line_writes_the_format_that_was_asked_for() {
    let scratch = ScratchDir::new("cli-vtt");
    let source = write_source(&scratch);
    let output = scratch.join("words.vtt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "format": "vtt",
        }),
    );
    assert_eq!(result["format"], json!("webvtt"));
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.starts_with("WEBVTT"),
        "the timed text should carry its own heading, got {text:?}"
    );
}

#[test]
fn the_command_line_moves_the_cues_by_the_offset_that_was_asked_for() {
    let scratch = ScratchDir::new("cli-offset");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "offset_ms": 1500,
        }),
    );
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("00:00:02,500 -->"),
        "the cue should be moved by the offset, got {text:?}"
    );
}

#[test]
fn the_command_line_reads_the_frames_with_the_workers_that_were_asked_for() {
    let scratch = ScratchDir::new("cli-workers");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "workers": 1,
        }),
    );
    assert_eq!(
        result["workers"],
        json!(1),
        "the worker count that was asked for should be used, got {result}"
    );
}

#[test]
fn the_command_line_writes_a_report_when_one_is_asked_for() {
    let scratch = ScratchDir::new("cli-report");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let report = scratch.join("words.json");
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "report": report.display().to_string(),
        }),
    );
    let text = fs::read_to_string(&report).unwrap();
    let written: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(written["cues"], json!(1));
    assert!(written["summary"].as_str().unwrap().contains("subtitles"));
}

#[test]
fn a_source_that_is_not_there_is_reported_and_nothing_is_written() {
    let scratch = ScratchDir::new("cli-missing");
    let output = scratch.join("words.srt");
    let error = cli_err(
        &scratch,
        &json!({
            "source": scratch.join("nowhere.sub").display().to_string(),
            "output": output.display().to_string(),
        }),
    );
    assert!(
        error.contains("subtitle_image_recognition"),
        "the error should name the operation, got {error:?}"
    );
    assert!(
        !output.exists(),
        "no subtitles should be written when the source cannot be read"
    );
}

#[test]
fn an_output_that_is_already_there_is_left_alone() {
    let scratch = ScratchDir::new("cli-kept");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    fs::write(&output, "keep me").unwrap();
    let error = cli_err(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
        }),
    );
    assert!(
        error.contains("already there"),
        "the error should say the output is already there, got {error:?}"
    );
    assert_eq!(
        fs::read_to_string(&output).unwrap(),
        "keep me",
        "the file that was already there should not be touched"
    );
    // The same request goes through once the caller asks for it to be
    // written over.
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "overwrite": true,
        }),
    );
    assert_ne!(
        fs::read_to_string(&output).unwrap(),
        "keep me",
        "the subtitles should be written over the file that was there"
    );
}

#[test]
fn an_unknown_format_is_refused_before_anything_is_read() {
    let scratch = ScratchDir::new("cli-format");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let error = cli_err(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "format": "ass",
        }),
    );
    assert!(
        error.contains("subtitle_image_recognition.format") && error.contains("ass"),
        "the error should name the format of the operation and the value that was refused, got {error:?}"
    );
    assert!(
        !output.exists(),
        "the subtitles should not be written when the format is refused"
    );
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("subtitle_image_recognition", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC subtitle_image_recognition success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("subtitle_image_recognition", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC subtitle_image_recognition error for {arguments}, got {res}"
        );
        res.to_string()
    }

    fn tool_names(&self) -> Vec<String> {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool(&self, name: &str) -> Value {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .find(|tool| tool["name"].as_str() == Some(name))
            .cloned()
            .unwrap_or_else(|| panic!("the catalog does not carry {name}"))
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_reads_the_words_of_image_subtitles() {
    let scratch = ScratchDir::new("serve");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let server = ServeHarness::start(&scratch);
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "subtitle_image_recognition"),
        "the catalog should carry the operation"
    );
    let tool = server.tool("subtitle_image_recognition");
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the operation holds its fields");
    for field in [
        "source",
        "output",
        "format",
        "mode",
        "language",
        "offset_ms",
        "minimum_confidence",
        "review_threshold",
        "space_gap",
        "workers",
        "overwrite",
        "report",
    ] {
        assert!(
            properties.contains_key(field),
            "the operation should hold the {field} field, got {:?}",
            properties.keys().collect::<Vec<_>>()
        );
    }
    let result = server.call_ok(json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
    }));
    assert_eq!(result["cues"], json!(1));
    assert_eq!(result["words"], json!(2));
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("HELLO") && text.contains("WORLD"),
        "the subtitles should hold the words that were drawn, got {text:?}"
    );
}

#[test]
fn the_served_surface_reports_a_source_that_is_not_there() {
    let scratch = ScratchDir::new("serve-missing");
    let server = ServeHarness::start(&scratch);
    let error = server.call_err(json!({
        "source": scratch.join("nowhere.sub").display().to_string(),
        "output": scratch.join("words.srt").display().to_string(),
    }));
    assert!(
        error.contains("subtitle_image_recognition"),
        "the error should name the operation, got {error}"
    );
    assert!(
        !scratch.join("words.srt").exists(),
        "no subtitles should be written when the source cannot be read"
    );
    // The server is still standing and still holds the operation.
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "subtitle_image_recognition"),
        "the catalog should still carry the operation"
    );
}
