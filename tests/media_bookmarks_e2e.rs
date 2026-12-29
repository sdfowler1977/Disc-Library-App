//! End-to-end proof for the local media bookmark operation.
//!
//! Every case drives the real compiled binary: the command line for the
//! offline actions, `--serve` for the same actions over RPC, and real media
//! files for the exports. `ffprobe` is run here and nowhere in the product,
//! so a chapter or a range that only the product's own writer can see does
//! not pass.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A scratch folder that holds the data directory and the media of one case.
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
            .join("disc-library-media-bookmarks-e2e-scratch")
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

    /// Run the binary once and return what it said when it failed.
    fn cli_failure(&self, args: &[&str]) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .env("XDG_DATA_HOME", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
        assert!(
            !out.status.success(),
            "CLI {args:?} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        format!("{stderr}{stdout}")
    }

    /// Run one bookmark action with the action named in the body.
    fn marks(&self, action: &str, fields: Value) -> Value {
        let mut body = fields.as_object().cloned().unwrap_or_default();
        body.insert("action".into(), json!(action));
        let text = Value::Object(body).to_string();
        self.cli(&["--media-bookmarks", &text])
    }

    /// Run one bookmark action with the action named beside the body.
    fn marks_with_action(&self, action: &str, fields: Value) -> Value {
        let text = fields.to_string();
        self.cli(&["--media-bookmarks", action, &text])
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// A running `--serve` the cases call over RPC.
struct LiveServer {
    port: u16,
    key: String,
    child: Child,
}

impl LiveServer {
    /// Start `--serve` against `data`, opening the MCP door the way the
    /// product requires it: `mcp` is line 9 of the saved settings file.
    fn start(data: &Path) -> Self {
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
            .unwrap_or_else(|error| {
                panic!("the serve bearer key never appeared: {error}")
            })
            .trim()
            .to_owned();
        Self { port, key, child }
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
            .set_read_timeout(Some(Duration::from_secs(120)))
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

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "media-bookmarks-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        self.rpc("tools/list", json!({}))
    }

    /// Call one tool and return the payload it produced.
    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    }

    /// Call one tool that must fail and return what it said.
    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(true),
            "the {name} call was expected to fail: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A real MP4 the product itself writes, so the exports read real media.
fn build_movie(scratch: &Scratch) -> PathBuf {
    let ppm = scratch.path().join("frame.ppm");
    let mut bytes = b"P6\n64 32\n255\n".to_vec();
    for y in 0..32u8 {
        for x in 0..64u8 {
            bytes.extend_from_slice(&[x.wrapping_mul(4), y.wrapping_mul(8), 40]);
        }
    }
    fs::write(&ppm, bytes).unwrap();
    let movie = scratch.path().join("source.mp4");
    scratch.cli(&[
        "--photo-slideshow",
        &json!({
            "images": [ppm],
            "output": movie,
            "width": 64,
            "height": 32,
            "fps": 24,
            "duration_ms": 1000
        })
        .to_string(),
    ]);
    assert!(fs::metadata(&movie).unwrap().len() > 200);
    movie
}

/// A real wave file the audio path can decode.
fn build_wave(scratch: &Scratch) -> PathBuf {
    let wave = scratch.path().join("tone.wav");
    let rate = 8_000u32;
    let channels = 1u16;
    let seconds = 4u32;
    let samples = rate * seconds * u32::from(channels);
    let mut data = Vec::with_capacity((samples * 2) as usize);
    for index in 0..samples {
        let value = ((index * 37) % 2000) as i16 - 1000;
        data.extend_from_slice(&value.to_le_bytes());
    }
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    bytes.extend_from_slice(&(u16::from(channels) * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);
    fs::write(&wave, bytes).unwrap();
    wave
}

/// Ask `ffprobe` about a media file.
///
/// `ffprobe` is a test instrument here: the product starts no external
/// program.
fn ffprobe(args: &[&str]) -> Value {
    let out = Command::new("ffprobe")
        .args(args)
        .output()
        .expect("ffprobe runs");
    assert!(
        out.status.success(),
        "ffprobe {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|error| {
        panic!(
            "ffprobe {args:?} returned non-JSON ({error}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

/// The length of a media file in milliseconds, as `ffprobe` measures it.
fn probed_duration_ms(path: &Path) -> u64 {
    let probed = ffprobe(&[
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        &path.display().to_string(),
    ]);
    let seconds: f64 = probed["format"]["duration"]
        .as_str()
        .expect("a duration")
        .parse()
        .expect("a number of seconds");
    (seconds * 1000.0) as u64
}

/// The chapters `ffprobe` reads from a media file.
fn probed_chapters(path: &Path) -> Value {
    ffprobe(&[
        "-v",
        "error",
        "-show_chapters",
        "-of",
        "json",
        &path.display().to_string(),
    ])
}

/// The places the keyframes of a media file sit, in milliseconds.
///
/// A range is cut by copying the streams, so the copy begins at the keyframe
/// before the range and carries the material in front of it as well.
fn probed_keyframes_ms(path: &Path) -> Vec<u64> {
    let probed = ffprobe(&[
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_entries",
        "frame=pts_time",
        "-of",
        "json",
        &path.display().to_string(),
    ]);
    let mut times: Vec<f64> = probed["frames"]
        .as_array()
        .map(|frames| {
            frames
                .iter()
                .filter_map(|frame| frame["pts_time"].as_str()?.parse::<f64>().ok())
                .collect()
        })
        .unwrap_or_default();
    times.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    times
        .into_iter()
        .map(|time| (time * 1000.0).round() as u64)
        .collect()
}

/// The length of one frame of a media file, in milliseconds.
fn probed_frame_ms(path: &Path) -> u64 {
    let probed = ffprobe(&[
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate",
        "-of",
        "json",
        &path.display().to_string(),
    ]);
    let rate = probed["streams"][0]["avg_frame_rate"]
        .as_str()
        .unwrap_or("0/0");
    let mut parts = rate.split('/');
    let count: f64 = parts.next().unwrap_or("0").parse().unwrap_or(0.0);
    let span: f64 = parts.next().unwrap_or("0").parse().unwrap_or(0.0);
    if count <= 0.0 {
        return 0;
    }
    (1000.0 * span / count) as u64
}

/// The names of the media kinds `ffprobe` finds in a file.
fn probed_formats(path: &Path) -> Vec<String> {
    let probed = ffprobe(&[
        "-v",
        "error",
        "-show_entries",
        "stream=codec_name,codec_type",
        "-of",
        "json",
        &path.display().to_string(),
    ]);
    probed["streams"]
        .as_array()
        .expect("a stream array")
        .iter()
        .filter_map(|stream| {
            Some(format!(
                "{}:{}",
                stream["codec_type"].as_str()?,
                stream["codec_name"].as_str()?
            ))
        })
        .collect()
}

#[test]
fn the_command_line_creates_renames_reorders_navigates_and_deletes_marks() {
    let scratch = Scratch::new("cli");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();
    let before = fs::read(&movie).unwrap();

    // Two bookmarks are added, the second one through the action named
    // beside the body.
    let first = scratch.marks(
        "add_bookmark",
        json!({"source": source, "position_ms": 100, "label": "Opening"}),
    );
    assert_eq!(first["count"], json!(1));
    assert_eq!(first["bookmarks"][0]["label"], json!("Opening"));
    assert_eq!(first["bookmarks"][0]["position_ms"], json!(100));
    let first_id = first["bookmarks"][0]["id"].as_u64().expect("an id");

    let second = scratch.marks_with_action(
        "add_bookmark",
        json!({"source": source, "position_ms": 400, "label": "Middle"}),
    );
    assert_eq!(second["count"], json!(2));
    let second_id = second["bookmarks"][1]["id"].as_u64().expect("an id");
    assert_ne!(first_id, second_id);

    // A bookmark is renamed in place.
    let renamed = scratch.marks(
        "rename_bookmark",
        json!({"source": source, "id": first_id, "label": "Cold open"}),
    );
    assert_eq!(renamed["bookmarks"][0]["label"], json!("Cold open"));
    assert_eq!(renamed["bookmarks"][0]["id"], json!(first_id));

    // A bookmark moves to another place in the list.
    let reordered = scratch.marks(
        "reorder_bookmark",
        json!({"source": source, "id": first_id, "index": 1}),
    );
    assert_eq!(reordered["bookmarks"][1]["id"], json!(first_id));
    assert_eq!(reordered["bookmarks"][0]["id"], json!(second_id));

    // Navigation follows the order the list shows.
    let forward = scratch.marks(
        "navigate",
        json!({"source": source, "direction": "next", "kind": "bookmark", "at_ms": 0}),
    );
    assert_eq!(forward["entry"]["id"], json!(second_id));
    let backward = scratch.marks(
        "navigate",
        json!({"source": source, "direction": "previous", "kind": "bookmark", "at_ms": 1000}),
    );
    assert_eq!(backward["entry"]["id"], json!(first_id));

    // Ranges are added, renamed, reordered and navigated in the same way.
    let ranges = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 200, "end_ms": 600, "label": "Scene"}),
    );
    assert_eq!(ranges["count"], json!(3));
    let range_id = ranges["ranges"][0]["id"].as_u64().expect("an id");
    let renamed_range = scratch.marks(
        "rename_range",
        json!({"source": source, "id": range_id, "label": "Scene two"}),
    );
    assert_eq!(renamed_range["ranges"][0]["label"], json!("Scene two"));
    let second_range = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 700, "end_ms": 900}),
    );
    let second_range_id = second_range["ranges"][1]["id"].as_u64().expect("an id");
    let reordered_range = scratch.marks(
        "reorder_range",
        json!({"source": source, "id": range_id, "index": 1}),
    );
    assert_eq!(reordered_range["ranges"][1]["id"], json!(range_id));
    let navigated = scratch.marks(
        "navigate",
        json!({"source": source, "direction": "next", "kind": "range", "at_ms": 0}),
    );
    assert_eq!(navigated["entry"]["id"], json!(second_range_id));

    // The marks are deleted one at a time, and the store holds what is left.
    let deleted = scratch.marks(
        "delete_bookmark",
        json!({"source": source, "id": first_id}),
    );
    assert_eq!(deleted["bookmarks"].as_array().unwrap().len(), 1);
    let deleted_range = scratch.marks(
        "delete_range",
        json!({"source": source, "id": second_range_id}),
    );
    assert_eq!(deleted_range["ranges"].as_array().unwrap().len(), 1);

    // Clearing leaves the store empty but in place.
    let cleared = scratch.marks("clear", json!({"source": source}));
    assert_eq!(cleared["count"], json!(0));
    assert_eq!(cleared["bookmarks"].as_array().unwrap().len(), 0);
    assert_eq!(cleared["ranges"].as_array().unwrap().len(), 0);

    let listed = scratch.marks("list", json!({"source": source}));
    assert_eq!(listed["count"], json!(0));

    // The media file is untouched by every one of those actions.
    assert_eq!(fs::read(&movie).unwrap(), before, "the media file was changed");
}

#[test]
fn a_served_request_creates_and_reads_marks_over_rpc() {
    let scratch = Scratch::new("rpc");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();
    let server = LiveServer::start(scratch.path());
    let catalog = server.handshake();
    let tools = catalog["tools"].as_array().expect("the tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("media_bookmarks"))
        .expect("the media_bookmarks tool is served");
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the tool advertises a strict schema"
    );

    // A mark is added over RPC and read back over RPC.
    let added = server.ok(
        "media_bookmarks",
        json!({"action": "add_bookmark", "source": source, "position_ms": 250, "label": "Choir"}),
    );
    assert_eq!(added["count"], json!(1));
    let id = added["bookmarks"][0]["id"].as_u64().expect("an id");
    let listed = server.ok("media_bookmarks", json!({"action": "list", "source": source}));
    assert_eq!(listed["bookmarks"][0]["label"], json!("Choir"));
    assert_eq!(listed["bookmarks"][0]["position_ms"], json!(250));

    // The wrapped form of the request carries the same body.
    let wrapped = server.ok(
        "media_bookmarks",
        json!({"input": {"action": "add_bookmark", "source": source, "position_ms": 500}}),
    );
    assert_eq!(wrapped["count"], json!(2));

    // The command line sees the same store the server wrote.
    let from_cli = scratch.marks("list", json!({"source": source}));
    assert_eq!(from_cli["count"], json!(2));
    assert_eq!(from_cli["bookmarks"][0]["id"], json!(id));

    // A field the action does not read is refused over RPC.
    let refused = server.fails(
        "media_bookmarks",
        json!({"action": "list", "source": source, "position_ms": 10}),
    );
    assert!(
        refused.contains("position_ms"),
        "the refusal names the field: {refused}"
    );
}

#[test]
fn a_range_exports_to_a_file_of_its_own_and_leaves_the_source_alone() {
    let scratch = Scratch::new("export-range");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();
    let before = fs::read(&movie).unwrap();

    let added = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 200, "end_ms": 600, "label": "Scene"}),
    );
    let id = added["ranges"][0]["id"].as_u64().expect("an id");

    // The range is exported into a file of its own.
    let cut = scratch.marks(
        "export_range",
        json!({"source": source, "id": id, "container": "mp4"}),
    );
    let output = PathBuf::from(cut["output"].as_str().expect("an output path"));
    assert!(output.is_file(), "{} was not written", output.display());
    assert_eq!(cut["container"], json!("mp4"));
    assert_eq!(cut["start_ms"], json!(200));
    assert_eq!(cut["end_ms"], json!(600));
    assert_eq!(cut["label"], json!("Scene"));

    // The exported file is a real media file that holds the whole range. The
    // cut copies the streams, so it begins at the keyframe before the range
    // and carries the material in front of it as well.
    let keyframes = probed_keyframes_ms(&movie);
    let cut_start = keyframes
        .iter()
        .copied()
        .filter(|at| *at <= 200)
        .max()
        .unwrap_or(0);
    let expected = 600 - cut_start;
    let frame = probed_frame_ms(&movie);
    let duration = probed_duration_ms(&output);
    assert!(
        duration >= expected && duration <= expected + 2 * frame + 2,
        "the exported range is {duration} ms long, past the {expected} ms from {cut_start} ms"
    );
    let formats = probed_formats(&output);
    assert!(
        formats.iter().any(|format| format.starts_with("video:")),
        "the exported file carries video: {formats:?}"
    );

    // The source file is untouched.
    assert_eq!(fs::read(&movie).unwrap(), before, "the media file was changed");
}

#[test]
fn a_range_exports_into_a_matroska_file_when_that_container_is_asked_for() {
    let scratch = Scratch::new("export-range-mkv");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();

    let added = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 100, "end_ms": 400}),
    );
    let id = added["ranges"][0]["id"].as_u64().expect("an id");
    let cut = scratch.marks(
        "export_range",
        json!({"source": source, "id": id, "container": "mkv"}),
    );
    let output = PathBuf::from(cut["output"].as_str().expect("an output path"));
    assert!(output.is_file(), "{} was not written", output.display());
    assert_eq!(cut["container"], json!("mkv"));

    let keyframes = probed_keyframes_ms(&movie);
    let cut_start = keyframes
        .iter()
        .copied()
        .filter(|at| *at <= 100)
        .max()
        .unwrap_or(0);
    let expected = 400 - cut_start;
    let frame = probed_frame_ms(&movie);
    let duration = probed_duration_ms(&output);
    assert!(
        duration >= expected && duration <= expected + 2 * frame + 2,
        "the exported range is {duration} ms long, past the {expected} ms from {cut_start} ms"
    );
    let formats = probed_formats(&output);
    assert!(
        formats.iter().any(|format| format.starts_with("video:")),
        "the exported file carries video: {formats:?}"
    );
}

#[test]
fn an_audio_range_exports_to_a_file_of_its_own() {
    let scratch = Scratch::new("export-audio");
    let wave = build_wave(&scratch);
    let source = wave.display().to_string();
    let before = fs::read(&wave).unwrap();

    let added = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 1000, "end_ms": 3000, "label": "Phrase"}),
    );
    let id = added["ranges"][0]["id"].as_u64().expect("an id");

    // The range is written into a Matroska file of its own.
    let cut = scratch.marks(
        "export_range",
        json!({"source": source, "id": id, "container": "mkv"}),
    );
    let output = PathBuf::from(cut["output"].as_str().expect("an output path"));
    assert!(output.is_file(), "{} was not written", output.display());
    let formats = probed_formats(&output);
    assert!(
        formats.iter().any(|format| format.starts_with("audio:")),
        "the exported file carries audio: {formats:?}"
    );
    let duration = probed_duration_ms(&output);
    assert!(
        (1800..=2200).contains(&duration),
        "the exported range is {duration} ms long"
    );

    // The same range is written into a file of the MP4 family.
    let mp4 = scratch.marks(
        "export_range",
        json!({"source": source, "id": id, "container": "mp4"}),
    );
    let mp4_path = PathBuf::from(mp4["output"].as_str().expect("an output path"));
    assert!(mp4_path.is_file(), "{} was not written", mp4_path.display());
    let formats = probed_formats(&mp4_path);
    assert!(
        formats.iter().any(|format| format.starts_with("audio:")),
        "the exported file carries audio: {formats:?}"
    );

    // The wave file is untouched.
    assert_eq!(fs::read(&wave).unwrap(), before, "the audio file was changed");
}

#[test]
fn the_bookmarks_export_as_chapters_a_player_can_read() {
    let scratch = Scratch::new("chapters");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();
    let before = fs::read(&movie).unwrap();

    scratch.marks(
        "add_bookmark",
        json!({"source": source, "position_ms": 100, "label": "Opening"}),
    );
    scratch.marks(
        "add_bookmark",
        json!({"source": source, "position_ms": 500, "label": "Middle"}),
    );

    // The chapters are written into a copy that carries them.
    let exported = scratch.marks(
        "export_chapters",
        json!({"source": source, "format": "index"}),
    );
    let output = PathBuf::from(exported["output"].as_str().expect("an output path"));
    assert!(output.is_file(), "{} was not written", output.display());
    assert_eq!(exported["format"], json!("index"));
    assert_eq!(exported["chapters"], json!(2));

    // A player reads the chapters back out of the copy.
    let probed = probed_chapters(&output);
    let chapters = probed["chapters"].as_array().expect("a chapter array");
    assert_eq!(chapters.len(), 2, "ffprobe sees two chapters: {probed}");
    let titles: Vec<&str> = chapters
        .iter()
        .filter_map(|chapter| chapter["tags"]["title"].as_str())
        .collect();
    assert!(titles.contains(&"Opening"), "the titles are {titles:?}");
    assert!(titles.contains(&"Middle"), "the titles are {titles:?}");

    // The same chapters are written as a metadata sidecar.
    let sidecar = scratch.marks(
        "export_chapters",
        json!({"source": source, "format": "metadata"}),
    );
    let sidecar_path = PathBuf::from(sidecar["output"].as_str().expect("an output path"));
    assert!(
        sidecar_path.is_file(),
        "{} was not written",
        sidecar_path.display()
    );
    assert_eq!(sidecar["format"], json!("metadata"));
    let text = fs::read_to_string(&sidecar_path).unwrap();
    assert!(text.starts_with(";FFMETADATA1"), "the sidecar reads {text:?}");
    assert!(text.contains("title=Opening"), "the sidecar reads {text:?}");
    assert!(text.contains("START=100"), "the sidecar reads {text:?}");

    // The media file the chapters came from is untouched.
    assert_eq!(fs::read(&movie).unwrap(), before, "the media file was changed");
}

#[test]
fn the_store_holds_no_viewer_and_no_provenance() {
    let scratch = Scratch::new("anonymous");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();

    scratch.marks(
        "add_bookmark",
        json!({"source": source, "position_ms": 100, "label": "Opening"}),
    );
    scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 100, "end_ms": 400, "label": "Scene"}),
    );

    let store = scratch
        .path()
        .join("source.disc-library-bookmarks.json");
    let text = fs::read_to_string(&store).unwrap();
    for forbidden in [
        "viewer", "owner", "author", "user", "profile", "host", "machine", "device", "created",
        "modified", "timestamp", "session", "telemetry", "remote", "account", "email",
    ] {
        assert!(
            !text.to_lowercase().contains(forbidden),
            "the store names a {forbidden}: {text}"
        );
    }

    // A label that names a person is refused.
    let refused = scratch.cli_failure(&[
        "--media-bookmarks",
        &json!({
            "action": "add_bookmark",
            "source": source,
            "position_ms": 200,
            "label": "marked by shawn@host"
        })
        .to_string(),
    ]);
    assert!(
        refused.contains("media_bookmarks"),
        "the refusal comes from the operation: {refused}"
    );
}

#[test]
fn a_saved_default_the_action_does_not_read_is_left_out_of_the_request() {
    let scratch = Scratch::new("saved-default");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();

    let added = scratch.marks(
        "add_range",
        json!({"source": source, "start_ms": 100, "end_ms": 400}),
    );
    let id = added["ranges"][0]["id"].as_u64().expect("an id");

    // A standing container choice is saved for the operation.
    scratch.cli(&["--settings-set", "media_bookmarks={\"container\":\"mkv\"}"]);

    // The list action does not read the container, so the saved default is
    // left out of its request rather than carried into a request the action
    // would refuse.
    let listed = scratch.marks("list", json!({"source": source}));
    assert_eq!(listed["count"], json!(1));

    // The export action does read it, so the export lands in that container.
    let cut = scratch.marks("export_range", json!({"source": source, "id": id}));
    assert_eq!(cut["container"], json!("mkv"));
    let output = PathBuf::from(cut["output"].as_str().expect("an output path"));
    assert!(output.is_file(), "{} was not written", output.display());
}

#[test]
fn the_operation_refuses_a_field_the_action_does_not_read() {
    let scratch = Scratch::new("strict");
    let movie = build_movie(&scratch);
    let source = movie.display().to_string();

    let refused = scratch.cli_failure(&[
        "--media-bookmarks",
        &json!({"action": "list", "source": source, "position_ms": 10}).to_string(),
    ]);
    assert!(
        refused.contains("position_ms"),
        "the refusal names the field: {refused}"
    );

    // The action itself is refused when it is not one the operation knows.
    let unknown = scratch.cli_failure(&[
        "--media-bookmarks",
        &json!({"action": "teleport", "source": source}).to_string(),
    ]);
    assert!(
        unknown.contains("teleport"),
        "the refusal names the action: {unknown}"
    );
}
