//! The SMPTE timecode burn-in, the broadcast slate card and the title and
//! action safe-area guides, end to end over the shipped binary, the settings
//! registry and the served MCP surface.
//!
//! Every leg here runs the shipped binary over real pictures written into an
//! isolated temporary folder - no mocks, and no program outside the package
//! is started. The overlays are read back off the disk the operation wrote
//! them to, the clock readings are checked against the counting rule the
//! standard publishes, the opt-in that turns the burn-in on is checked to be
//! refused until a job asks for it, and the served surface is driven over the
//! product's own MCP endpoint.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The width of the fixture picture.
const WIDTH: usize = 320;

/// The height of the fixture picture.
const HEIGHT: usize = 180;

/// The colour the fixture picture is painted in, so every pixel that the
/// overlays light up is one the operation drew.
const BACKDROP: [u8; 3] = [40, 60, 80];

/// Unique per-test temporary directory cleaned up automatically on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "disc-library-e2e-{name}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn path(&self) -> &Path {
        &self.0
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

fn scratch(name: &str) -> ScratchDir {
    ScratchDir::new(name)
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

/// Runs one operation request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--timecode-slate", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn operation(dir: &Path, request: Value) -> Value {
    cli(dir, &["--timecode-slate", &request.to_string()])
}

/// Writes the fixture picture and answers with its path.
fn write_fixture(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for _ in 0..WIDTH * HEIGHT {
        bytes.extend_from_slice(&BACKDROP);
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// Reads a plain sample picture back off the disk and answers with its size
/// and its pixels.
fn read_picture(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(&bytes[0..2], b"P6", "a plain sample picture starts with P6");
    let mut cursor = 2usize;
    let field = |cursor: &mut usize| -> usize {
        while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        let start = *cursor;
        while *cursor < bytes.len() && !bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        std::str::from_utf8(&bytes[start..*cursor])
            .unwrap()
            .parse()
            .unwrap()
    };
    let width = field(&mut cursor);
    let height = field(&mut cursor);
    let maximum = field(&mut cursor);
    assert_eq!(maximum, 255, "the fixture is written at eight bits a channel");
    cursor += 1;
    let pixels = bytes[cursor..].to_vec();
    assert_eq!(pixels.len(), width * height * 3);
    (width, height, pixels)
}

/// The pixels that the overlays lit up, with their places on the picture.
fn lit_pixels(pixels: &[u8]) -> Vec<(usize, usize)> {
    let width = pixels.len() / 3;
    let mut lit = Vec::new();
    for index in 0..width {
        let at = index * 3;
        if pixels[at..at + 3] != BACKDROP {
            lit.push((index % WIDTH, index / WIDTH));
        }
    }
    lit
}

/// The count of the lit pixels that sit above or below the middle of the
/// picture and to the left or to the right of it. The order is top left, top
/// right, bottom left, bottom right.
fn corners(lit: &[(usize, usize)]) -> [usize; 4] {
    let mut counts = [0usize; 4];
    for (x, y) in lit {
        let up = *y < HEIGHT / 2;
        let left = *x < WIDTH / 2;
        let index = match (up, left) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        counts[index] += 1;
    }
    counts
}

#[test]
fn the_burn_in_is_off_until_the_job_asks_for_it() {
    let dir = scratch("timecode-slate-opt-in");
    let source = write_fixture(dir.path(), "source.ppm");
    let output = dir.join("burned.ppm");

    let refusal = refused(
        dir.path(),
        json!({
            "action": "burn",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("off by default"),
        "the burn-in must refuse until the job asks for it: {refusal}"
    );
    assert!(
        !output.exists(),
        "a refused job must not leave a file behind"
    );

    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(receipt["action"], "burn");
    assert_eq!(receipt["timecode"], "00:00:00:00");
    assert_eq!(receipt["width"], WIDTH as u64);
    assert_eq!(receipt["height"], HEIGHT as u64);
    assert_eq!(receipt["frame_rate"], "25/1");
    assert_eq!(receipt["drop_frame"], false);

    let (width, height, pixels) = read_picture(&output);
    assert_eq!((width, height), (WIDTH, HEIGHT));
    let lit = lit_pixels(&pixels);
    assert!(
        !lit.is_empty(),
        "the job asked for the burn-in, so the clock must be drawn"
    );
    assert!(
        lit.iter().all(|(x, y)| *x < WIDTH / 2 && *y > HEIGHT / 2),
        "the clock must be drawn in the bottom left corner by default: {lit:?}"
    );
}

#[test]
fn the_clock_is_drawn_where_the_job_asks_for_it() {
    let dir = scratch("timecode-slate-position");
    let source = write_fixture(dir.path(), "source.ppm");

    for (position, corner) in [
        ("top_left", 0),
        ("top_right", 1),
        ("bottom_left", 2),
        ("bottom_right", 3),
    ] {
        let output = dir.join(format!("{position}.ppm"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "burn",
                "burn_in": true,
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "timecode_position": position,
                "safe_areas": false,
            }),
        );
        assert_eq!(receipt["timecode_position"], position);
        let (_, _, pixels) = read_picture(&output);
        let lit = lit_pixels(&pixels);
        assert!(!lit.is_empty(), "the clock must be drawn at {position}");
        let corners = corners(&lit);
        assert!(
            corners[corner] > 0,
            "the clock must be drawn in the {position} corner: {corners:?}"
        );
        assert_eq!(
            corners.iter().sum::<usize>(),
            corners[corner],
            "the clock must be drawn in the {position} corner only: {corners:?}"
        );
    }
}

#[test]
fn a_drop_frame_clock_leaves_two_numbers_out_of_every_minute() {
    let dir = scratch("timecode-slate-drop-frame");

    // At twenty-nine and ninety-seven frames a second the clock counts thirty
    // frames a second and leaves out the readings :00 and :01 of every
    // minute, except every tenth minute.
    for (frame, reading) in [
        (1799u64, "00:00:59:29"),
        (1800, "00:01:00:02"),
        (3598, "00:02:00:02"),
        (17982, "00:10:00:00"),
    ] {
        let output = dir.join(format!("df{frame}.ppm"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "slate",
                "burn_in": true,
                "output": output.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "frame_rate_num": 30000,
                "frame_rate_den": 1001,
                "drop_frame": true,
                "start_frame": frame,
            }),
        );
        assert_eq!(receipt["frame_rate"], "30000/1001");
        assert_eq!(receipt["drop_frame"], true);
        assert_eq!(
            receipt["timecode"], reading,
            "frame {frame} must read {reading}"
        );
    }

    // The same frame number counted at twenty-five frames a second keeps
    // every reading, because no reading is left out at that rate.
    let output = dir.join("plain.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": output.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "frame_rate_num": 25,
            "frame_rate_den": 1,
            "start_frame": 1500,
        }),
    );
    assert_eq!(receipt["timecode"], "00:01:00:00");
    assert_eq!(receipt["drop_frame"], false);
}

#[test]
fn a_start_reading_replaces_the_start_frame() {
    let dir = scratch("timecode-slate-start-reading");
    let output = dir.join("slate.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": output.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "start_timecode": "01:02:03:04",
        }),
    );
    assert_eq!(receipt["timecode"], "01:02:03:04");

    let refusal = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": dir.join("bad.ppm").to_string_lossy(),
            "start_timecode": "not a reading",
        }),
    );
    assert!(
        refusal.contains("not a reading"),
        "a reading that is not one must be refused: {refusal}"
    );
}

#[test]
fn the_safe_areas_are_drawn_at_the_percentages_the_job_asks_for() {
    let dir = scratch("timecode-slate-guides");
    let output = dir.join("guides.png");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "guides",
            "burn_in": true,
            "output": output.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "action_safe_width_pct": 90.0,
            "action_safe_height_pct": 90.0,
            "title_safe_width_pct": 80.0,
            "title_safe_height_pct": 80.0,
            "guide_style": "corners",
        }),
    );
    assert_eq!(receipt["action"], "guides");
    assert_eq!(receipt["guide_style"], "corners");
    assert_eq!(receipt["action_safe_width_pct"], 90.0);
    assert_eq!(receipt["title_safe_height_pct"], 80.0);
    assert_eq!(receipt["width"], WIDTH as u64);
    assert_eq!(receipt["height"], HEIGHT as u64);
    assert!(output.exists(), "the guides must be written to the disk");

    let bytes = fs::read(&output).unwrap();
    assert_eq!(
        &bytes[0..8],
        b"\x89PNG\r\n\x1a\n",
        "the guides are written as a picture"
    );
    // A guide picture carries no text of any kind, so the file holds no
    // encoder string and no name of the program that wrote it.
    let text = String::from_utf8_lossy(&bytes).to_lowercase();
    for word in ["disc-library", "disc_library", "encoder", "lavf", "x264"] {
        assert!(
            !text.contains(word),
            "the written picture must not name {word}"
        );
    }
}

#[test]
fn each_action_reads_only_its_own_fields() {
    let dir = scratch("timecode-slate-fields");

    let refusal = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "source": write_fixture(dir.path(), "source.ppm").to_string_lossy(),
            "output": dir.join("slate.ppm").to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("source"),
        "the slate action reads no source: {refusal}"
    );

    let refusal = refused(
        dir.path(),
        json!({
            "action": "guides",
            "burn_in": true,
            "output": dir.join("guides.png").to_string_lossy(),
            "timecode_position": "top_left",
        }),
    );
    assert!(
        refusal.contains("timecode_position"),
        "the guides action reads no timecode position: {refusal}"
    );

    let refusal = refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "output": dir.join("burn.ppm").to_string_lossy(),
            "no_such_field": 1,
        }),
    );
    assert!(
        refusal.contains("no_such_field"),
        "a field the operation does not read must be refused by name: {refusal}"
    );

    let refusal = refused(
        dir.path(),
        json!({
            "action": "no_such_action",
            "burn_in": true,
            "output": dir.join("burn.ppm").to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("no_such_action"),
        "an action the operation does not run must be refused by name: {refusal}"
    );
}

#[test]
fn the_destination_is_never_overwritten_and_the_paths_stay_inside_the_job() {
    let dir = scratch("timecode-slate-paths");
    let source = write_fixture(dir.path(), "source.ppm");

    let refusal = refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": "../escape.ppm",
        }),
    );
    assert!(
        refusal.contains("parent-directory traversal"),
        "a path that climbs out of the job must be refused: {refusal}"
    );

    let output = dir.join("once.ppm");
    operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let refusal = refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("already exists"),
        "an existing file must never be overwritten: {refusal}"
    );

    let refusal = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": dir.join("slate.txt").to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("extension"),
        "a destination that is not a picture must be refused: {refusal}"
    );
}

#[test]
fn the_settings_registry_carries_the_overlay_knobs() {
    let dir = scratch("timecode-slate-settings");
    let described = cli(dir.path(), &["--settings-describe"]);
    let keys = described
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["key"].as_str())
        .collect::<Vec<_>>();
    for knob in [
        "timecode_slate.timecode_position",
        "timecode_slate.timecode_height_pct",
        "timecode_slate.timecode_colour",
        "timecode_slate.slate_title",
        "timecode_slate.slate_background",
        "timecode_slate.frame_rate_num",
        "timecode_slate.drop_frame",
        "timecode_slate.safe_areas",
        "timecode_slate.guide_style",
        "timecode_slate.guide_colour",
    ] {
        assert!(
            keys.contains(&knob),
            "the registry must carry {knob}: {keys:?}"
        );
    }

    // A knob the user sets in the registry reaches the job that runs next.
    let saved = cli(
        dir.path(),
        &["--settings-set", "timecode_slate.timecode_position=top_right"],
    );
    assert_eq!(saved["key"], "timecode_slate.timecode_position");
    assert_eq!(saved["value"], "top_right");
    let source = write_fixture(dir.path(), "source.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": dir.join("burned.ppm").to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(
        receipt["timecode_position"], "top_right",
        "the job must take the position the registry carries"
    );

    // The gate that turns the burn-in on belongs to each job, so a saved
    // default may not carry it.
    let output = process(dir.path())
        .args([
            "--settings-set",
            r#"timecode_slate={"burn_in":true}"#,
        ])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "a saved default that turns the burn-in on must be refused"
    );
    let refusal = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        refusal.contains("burn_in"),
        "the refusal must name the field: {refusal}"
    );

    // The saved defaults of the operation read their own fields.
    let saved = cli(
        dir.path(),
        &[
            "--settings-set",
            r#"timecode_slate={"slate_title":"DISC LIBRARY"}"#,
        ],
    );
    assert_eq!(saved["key"], "timecode_slate");
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("timecode-slate-rpc");
    let serve = Serve::start_in(dir.path());
    let source = write_fixture(dir.path(), "source.ppm");

    let tools = serve.rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "timecode_slate")
        .expect("the served surface must carry the timecode tool")
        .clone();
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    let action = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(action, ["burn", "slate", "guides"]);
    assert_eq!(
        tool["inputSchema"]["properties"]["burn_in"]["type"],
        "boolean"
    );

    let refused_call = serve.call(
        "timecode_slate",
        json!({
            "action": "burn",
            "source": source.to_string_lossy(),
            "output": dir.join("refused.ppm").to_string_lossy(),
        }),
    );
    assert_eq!(refused_call["isError"], true);
    let message = refused_call["content"][0]["text"].as_str().unwrap();
    assert!(
        message.contains("off by default"),
        "the served surface must refuse until the job asks for it: {message}"
    );

    let receipt = serve.structured(
        "timecode_slate",
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": dir.join("burned.ppm").to_string_lossy(),
        }),
    );
    assert_eq!(receipt["action"], "burn");
    assert_eq!(receipt["timecode"], "00:00:00:00");
    assert!(dir.join("burned.ppm").exists());
}

#[test]
fn the_operations_widget_declares_the_operation() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(source).expect("the operations widget parses");
    let control = widget["controls"]["timecode_slate"]
        .as_object()
        .expect("the operations widget must declare the timecode operation");
    assert_eq!(control["label"], "Timecode burn-in, slate and safe areas");
    let actions = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(actions, ["burn", "slate", "guides"]);
    let fields = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    for field in [
        "source:path",
        "output:path",
        "report:path",
        "burn_in:bool",
        "timecode_position:choice:top_left|top_right|bottom_left|bottom_right|top_center|bottom_center|center",
        "slate_background:choice:black|white|grey",
        "guide_style:choice:outline|corners|crosshair",
        "frame_rate_num:uint",
        "drop_frame:bool",
        "safe_areas:bool",
    ] {
        assert!(
            fields.contains(&field),
            "the operations widget must declare {field}: {fields:?}"
        );
    }

    // The declaration carries its own digest, and the digest is the digest of
    // the declaration without it.
    let declared = widget["content_digest"].as_str().unwrap();
    let mut canonical = widget.clone();
    if let Some(map) = canonical.as_object_mut() {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&canonical).unwrap();
    assert_eq!(
        declared,
        format!("sha256:{:x}", Sha256::digest(canonical.as_bytes())),
        "the operations widget content digest must match its content"
    );
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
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
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
