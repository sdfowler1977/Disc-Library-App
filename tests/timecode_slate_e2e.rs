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
    command
        .env("DISC_LIBRARY_DATA", dir)
        .env("XDG_DATA_HOME", dir);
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
    assert_eq!(
        maximum, 255,
        "the fixture is written at eight bits a channel"
    );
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
    // frames a second and leaves out the readings ;00 and ;01 of every
    // minute, except every tenth minute, formatted with the drop-frame ';'.
    for (frame, reading) in [
        (1799u64, "00:00:59;29"),
        (1800, "00:01:00;02"),
        (3598, "00:02:00;02"),
        (17982, "00:10:00;00"),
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
        "timecode_slate.output_depth",
        "timecode_slate.codec",
        "timecode_slate.bitrate_kbps",
        "timecode_slate.rate_control",
        "timecode_slate.quality",
        "timecode_slate.gop",
    ] {
        assert!(
            keys.contains(&knob),
            "the registry must carry {knob}: {keys:?}"
        );
    }

    // A knob the user sets in the registry reaches the job that runs next.
    let saved = cli(
        dir.path(),
        &[
            "--settings-set",
            "timecode_slate.timecode_position=top_right",
        ],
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
        .args(["--settings-set", r#"timecode_slate={"burn_in":true}"#])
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
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(
        props["codec"]["enum"],
        json!([
            "auto",
            "h264",
            "prores",
            "prores_4444",
            "prores_4444_xq",
            "png"
        ]),
        "strict RPC schema must advertise codec choices: {props}"
    );
    assert_eq!(
        props["rate_control"]["enum"],
        json!(["auto", "crf", "cqp", "vbr", "cbr"]),
        "strict RPC schema must advertise rate_control choices: {props}"
    );
    assert_eq!(props["bitrate_kbps"]["type"], "integer");
    assert_eq!(props["bitrate_kbps"]["minimum"], 0);
    assert_eq!(props["quality"]["type"], "integer");
    assert_eq!(props["quality"]["minimum"], 0);
    assert_eq!(props["quality"]["maximum"], 51);
    assert_eq!(props["gop"]["type"], "integer");
    assert_eq!(props["gop"]["minimum"], 0);

    // Strict RPC validation refuses invalid video encoding choices/ranges before touching media.
    for bad_args in [
        json!({"action": "burn", "burn_in": true, "source": source.to_string_lossy(), "output": dir.join("bad_q.mp4").to_string_lossy(), "quality": 52}),
        json!({"action": "burn", "burn_in": true, "source": source.to_string_lossy(), "output": dir.join("bad_c.mp4").to_string_lossy(), "codec": "vp9"}),
        json!({"action": "burn", "burn_in": true, "source": source.to_string_lossy(), "output": dir.join("bad_rc.mp4").to_string_lossy(), "rate_control": "bogus"}),
    ] {
        let rejected = serve.call("timecode_slate", bad_args);
        assert_eq!(
            rejected["isError"], true,
            "strict RPC schema must reject invalid encoding control: {rejected}"
        );
    }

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
    assert!(
        widget["controls"]["dvd_remote"].is_object(),
        "the operations widget must preserve master's dvd_remote operation"
    );
    assert!(
        widget["controls"]["stream_health"].is_object(),
        "the operations widget must preserve master's stream_health operation"
    );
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
        "output_depth:choice:source|8|10|12|16",
        "codec:choice:auto|h264|prores|prores_4444|prores_4444_xq|png",
        "bitrate_kbps:uint",
        "rate_control:choice:auto|crf|cqp|vbr|cbr",
        "quality:uint",
        "gop:uint",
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

/// Reads a P6 PPM of either 8-bit (`maxval=255`) or 16-bit (`maxval=65535`).
fn read_ppm_any_depth(path: &Path) -> (usize, usize, usize, Vec<u16>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(&bytes[0..2], b"P6");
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
    let maxval = field(&mut cursor);
    cursor += 1;
    let payload = &bytes[cursor..];
    if maxval == 65535 {
        assert_eq!(payload.len(), width * height * 6);
        let samples = payload
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        (width, height, maxval, samples)
    } else {
        assert_eq!(maxval, 255);
        assert_eq!(payload.len(), width * height * 3);
        let samples = payload.iter().map(|&b| u16::from(b)).collect();
        (width, height, maxval, samples)
    }
}

#[test]
fn real_video_burn_publishes_playable_output_with_burned_timecode() {
    let dir = scratch("timecode-slate-video-burn");
    let slide = write_fixture(dir.path(), "slide.ppm");
    let source_mp4 = dir.join("source.mp4");

    // Generate a real 8-bit H.264 MP4 using the shipped photo_slideshow operation.
    let made = cli(
        dir.path(),
        &[
            "--photo-slideshow",
            &json!({
                "images": [slide.to_string_lossy()],
                "output": source_mp4.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "fps": 25,
                "denominator": 1,
                "duration_ms": 400,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "codec": "h264",
                "container": "mp4",
                "fade_in_ms": 0,
                "fade_out_ms": 0
            })
            .to_string(),
        ],
    );
    let source_frames = made["frames"].as_u64().unwrap();
    assert!(
        source_frames >= 8,
        "expected multi-frame source video: {made}"
    );
    assert!(source_mp4.is_file());

    let burned_mp4 = dir.join("burned.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source_mp4.to_string_lossy(),
            "output": burned_mp4.to_string_lossy(),
            "slate_frames": 2,
            "slate_title": "REEL ONE",
            "timecode_position": "bottom_left",
            "safe_areas": false,
        }),
    );

    assert!(
        burned_mp4.is_file(),
        "P1-1: burned video output must exist on disk after reported success"
    );
    assert!(
        fs::metadata(&burned_mp4).unwrap().len() > 0,
        "burned video output must be non-empty"
    );
    assert_eq!(receipt["frames"], source_frames + 2);
    assert_eq!(receipt["first_timecode"], "00:00:00:00");
    assert_eq!(receipt["bit_depth"], 8);
    assert_eq!(receipt["codec"], "h264");

    // Decode actual frames back from burned.mp4 via color_scopes to verify
    // the burned timecode pixels exist and advance across frames.
    let frame_early = dir.join("frame2.ppm");
    let frame_later = dir.join("frame7.ppm");
    let g2 = cli(
        dir.path(),
        &[
            "--color-scopes",
            &json!({
                "action": "grade",
                "source": burned_mp4.to_string_lossy(),
                "output": frame_early.to_string_lossy(),
                "frame": 2
            })
            .to_string(),
        ],
    );
    assert_eq!(g2["frames"], source_frames + 2);
    cli(
        dir.path(),
        &[
            "--color-scopes",
            &json!({
                "action": "grade",
                "source": burned_mp4.to_string_lossy(),
                "output": frame_later.to_string_lossy(),
                "frame": 7
            })
            .to_string(),
        ],
    );

    let (w2, h2, _, p2) = read_ppm_any_depth(&frame_early);
    let (w7, h7, _, p7) = read_ppm_any_depth(&frame_later);
    assert_eq!((w2, h2), (WIDTH, HEIGHT));
    assert_eq!((w7, h7), (WIDTH, HEIGHT));

    // Bottom-left region must contain bright timecode pixels far above the dark backdrop.
    let mut bright_bottom_left = 0usize;
    let mut diff_bottom_left = 0usize;
    for y in (HEIGHT / 2)..HEIGHT {
        for x in 0..(WIDTH / 2) {
            let off = (y * WIDTH + x) * 3;
            if p2[off] > 180 && p2[off + 1] > 180 && p2[off + 2] > 180 {
                bright_bottom_left += 1;
            }
            if p2[off].abs_diff(p7[off]) > 40 {
                diff_bottom_left += 1;
            }
        }
    }
    assert!(
        bright_bottom_left > 50,
        "burned video frame must contain bright burned timecode pixels in bottom-left (got {bright_bottom_left})"
    );
    assert!(
        diff_bottom_left > 20,
        "consecutive video frames must show advancing timecode digits (diff pixels={diff_bottom_left})"
    );
}

#[test]
fn invalid_and_skipped_drop_frame_timecodes_are_refused() {
    let dir = scratch("timecode-slate-invalid-df");

    // Skipped drop-frame labels at 29.97 DF must be refused, never silently renumbered.
    for bad in ["00:01:00:00", "00:01:00;00", "00:01:00:01", "00:01:00;01"] {
        let out = dir.join("skipped.ppm");
        let err = refused(
            dir.path(),
            json!({
                "action": "slate",
                "burn_in": true,
                "output": out.to_string_lossy(),
                "width": WIDTH,
                "height": HEIGHT,
                "frame_rate_num": 30000,
                "frame_rate_den": 1001,
                "drop_frame": true,
                "start_timecode": bad,
            }),
        );
        assert!(
            err.contains("skipped drop-frame"),
            "{bad} must be refused as skipped drop-frame: {err}"
        );
        assert!(!out.exists());
    }

    // Frame label >= nominal rate must be refused.
    let err = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": dir.join("oob.ppm").to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "frame_rate_num": 25,
            "frame_rate_den": 1,
            "start_timecode": "00:00:00:25",
        }),
    );
    assert!(
        err.contains("outside 0..25"),
        "out-of-range frame must be refused: {err}"
    );

    // Semicolon separator when drop_frame is disabled must be refused.
    let err = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": dir.join("semi.ppm").to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "frame_rate_num": 25,
            "frame_rate_den": 1,
            "drop_frame": false,
            "start_timecode": "00:01:00;02",
        }),
    );
    assert!(
        err.contains("drop-frame separator"),
        "unexpected semicolon must be refused: {err}"
    );

    // Valid drop-frame start_timecode succeeds and preserves exact reading with ';'.
    let df_out = dir.join("valid_df.ppm");
    let nd_out = dir.join("valid_nd.ppm");
    let df_receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": df_out.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "frame_rate_num": 30000,
            "frame_rate_den": 1001,
            "drop_frame": true,
            "start_timecode": "00:01:00;02",
            "safe_areas": false,
        }),
    );
    assert_eq!(df_receipt["timecode"], "00:01:00;02");

    let nd_receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": nd_out.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
            "frame_rate_num": 30,
            "frame_rate_den": 1,
            "drop_frame": false,
            "start_timecode": "00:01:00:02",
            "safe_areas": false,
        }),
    );
    assert_eq!(nd_receipt["timecode"], "00:01:00:02");

    // P2-2: Pixel-level check that drop-frame ';' renders differently from non-drop-frame ':'.
    let (_, _, _, df_px) = read_ppm_any_depth(&df_out);
    let (_, _, _, nd_px) = read_ppm_any_depth(&nd_out);
    assert_ne!(
        df_px, nd_px,
        "drop-frame overlay must visually distinguish ';' from ':'"
    );
}

#[test]
fn high_bit_depth_precision_is_preserved_through_burn_slate_guides_and_video() {
    let dir = scratch("timecode-slate-hbd");

    // 1. 16-bit P6 PPM still source with fine 16-bit values that would collapse in 8-bit.
    let src16 = dir.join("source16.ppm");
    let mut ppm16 = format!("P6\n{WIDTH} {HEIGHT}\n65535\n").into_bytes();
    for i in 0..(WIDTH * HEIGHT) {
        let (r, g, b): (u16, u16, u16) = if i % 2 == 0 {
            (10001, 20003, 30007)
        } else {
            (10002, 20004, 30008)
        };
        ppm16.extend_from_slice(&r.to_be_bytes());
        ppm16.extend_from_slice(&g.to_be_bytes());
        ppm16.extend_from_slice(&b.to_be_bytes());
    }
    fs::write(&src16, ppm16).unwrap();

    let out16_ppm = dir.join("burned16.ppm");
    let r_ppm = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src16.to_string_lossy(),
            "output": out16_ppm.to_string_lossy(),
            "timecode_position": "bottom_left",
            "safe_areas": false,
        }),
    );
    assert_eq!(r_ppm["bit_depth"], 16);
    let (w, h, maxval, px) = read_ppm_any_depth(&out16_ppm);
    assert_eq!((w, h, maxval), (WIDTH, HEIGHT, 65535));
    // Top-right untouched pixels must retain exact 16-bit values with zero 8-bit quantization!
    let even_idx = (10 * WIDTH + (WIDTH - 10)) * 3;
    let odd_idx = (10 * WIDTH + (WIDTH - 9)) * 3;
    assert_eq!(&px[even_idx..even_idx + 3], &[10001, 20003, 30007]);
    assert_eq!(&px[odd_idx..odd_idx + 3], &[10002, 20004, 30008]);

    let out16_png = dir.join("burned16.png");
    let r_png = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src16.to_string_lossy(),
            "output": out16_png.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(r_png["bit_depth"], 16);
    let png_bytes = fs::read(&out16_png).unwrap();
    assert_eq!(
        png_bytes[24], 16,
        "burned 16-bit PNG IHDR must declare depth 16"
    );

    // 2. High-bit-depth standalone slate and guides (output_depth: 16).
    let slate16 = dir.join("slate16.png");
    let r_slate = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": slate16.to_string_lossy(),
            "width": 160,
            "height": 96,
            "output_depth": "16",
            "slate_title": "HDR SLATE",
        }),
    );
    assert_eq!(r_slate["bit_depth"], 16);
    assert_eq!(fs::read(&slate16).unwrap()[24], 16);

    let guides16 = dir.join("guides16.png");
    let r_guides = operation(
        dir.path(),
        json!({
            "action": "guides",
            "burn_in": true,
            "output": guides16.to_string_lossy(),
            "width": 160,
            "height": 96,
            "output_depth": "16",
            "guide_style": "corners",
        }),
    );
    assert_eq!(r_guides["bit_depth"], 16);
    let g_bytes = fs::read(&guides16).unwrap();
    assert_eq!(
        g_bytes[24], 16,
        "16-bit guides PNG IHDR must declare depth 16"
    );
    assert_eq!(
        g_bytes[25], 6,
        "16-bit guides PNG must carry RGBA transparency"
    );

    // 3. 10-bit ProRes MOV video burn preserves high bit depth in .mov and refuses silent 8-bit .mp4 narrowing.
    let src10_mov = dir.join("source10.mov");
    cli(
        dir.path(),
        &[
            "--photo-slideshow",
            &json!({
                "images": [src16.to_string_lossy()],
                "output": src10_mov.to_string_lossy(),
                "width": 160,
                "height": 96,
                "fps": 25,
                "denominator": 1,
                "duration_ms": 160,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "codec": "prores",
                "container": "mov",
                "fade_in_ms": 0,
                "fade_out_ms": 0
            })
            .to_string(),
        ],
    );

    // Refuses silent downgrade to 8-bit .mp4.
    let err = refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src10_mov.to_string_lossy(),
            "output": dir.join("downgraded.mp4").to_string_lossy(),
        }),
    );
    assert!(
        err.contains(".mov"),
        "10-bit video burn to .mp4 must refuse silent 8-bit narrowing: {err}"
    );

    // Preserves 10-bit precision into lossless 16-bit PNG-in-MOV.
    let burned10_mov = dir.join("burned10.mov");
    let r_mov = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src10_mov.to_string_lossy(),
            "output": burned10_mov.to_string_lossy(),
            "slate_frames": 1,
            "safe_areas": false,
        }),
    );
    assert!(burned10_mov.is_file());
    assert_eq!(r_mov["bit_depth"], 10);
    assert_eq!(r_mov["codec"], "png");

    // Extract frame 1 back via color_scopes and verify 16-bit output and burned timecode.
    let extracted16 = dir.join("extracted10_frame1.ppm");
    cli(
        dir.path(),
        &[
            "--color-scopes",
            &json!({
                "action": "grade",
                "source": burned10_mov.to_string_lossy(),
                "output": extracted16.to_string_lossy(),
                "frame": 1
            })
            .to_string(),
        ],
    );
    let (_, _, max16, _) = read_ppm_any_depth(&extracted16);
    assert_eq!(
        max16, 65535,
        "10-bit burned MOV must decode back at 16-bit depth"
    );
}

#[test]
fn oversubscribed_dimensions_fail_truthfully_under_memory_budget() {
    let dir = scratch("timecode-slate-mem-budget");
    let out = dir.join("huge.png");
    let err = refused(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": out.to_string_lossy(),
            "width": 500000,
            "height": 500000,
        }),
    );
    assert!(
        err.contains("memory") || err.contains("allocate") || err.contains("overflow"),
        "oversized picture must fail with a truthful memory error: {err}"
    );
    assert!(
        !out.exists(),
        "failed allocation must not leave an output file"
    );
}

#[test]
fn corners_guide_renders_right_edge_flush_to_safe_area_boundary() {
    let dir = scratch("timecode-slate-corners-pixels");
    let source = write_fixture(dir.path(), "source.ppm");
    let out = dir.join("corners.ppm");
    operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": source.to_string_lossy(),
            "output": out.to_string_lossy(),
            "timecode_opacity": 0.0,
            "timecode_box": false,
            "safe_areas": true,
            "action_safe_width_pct": 80.0,
            "action_safe_height_pct": 80.0,
            "title_safe_width_pct": 80.0,
            "title_safe_height_pct": 80.0,
            "guide_style": "corners",
            "guide_width_pct": 1.0,
            "guide_opacity": 1.0,
            "guide_colour": "#00FF00",
        }),
    );
    let (w, h, _, px) = read_ppm_any_depth(&out);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    // 80% of 320x180 = 256x144, left = 32, top = 18, right_edge = 287, bottom_edge = 161.
    let at = |x: usize, y: usize| -> [u16; 3] {
        let off = (y * WIDTH + x) * 3;
        [px[off], px[off + 1], px[off + 2]]
    };
    assert_eq!(at(32, 18), [0, 255, 0], "top-left corner must be lit");
    assert_eq!(
        at(287, 18),
        [0, 255, 0],
        "top-right corner must sit flush at right edge 287"
    );
    assert_eq!(at(32, 161), [0, 255, 0], "bottom-left corner must be lit");
    assert_eq!(
        at(287, 161),
        [0, 255, 0],
        "bottom-right corner must sit flush at right edge 287"
    );
    // Outside right edge must remain backdrop.
    assert_eq!(at(288, 18), [40, 60, 80]);
}

#[test]
fn ten_bit_hevc_mp4_burn_preserves_exact_ten_bit_precision_in_mov() {
    fn hex_bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect()
    }
    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    // Real 8-frame reordered 10-bit HEVC Main 10 (128x128) where frame 0 has
    // 10-bit luma code 131 (not divisible by 4 -> exact 16-bit value 5012,
    // whereas 8-bit narrowing would shift it to 5087).
    let config = hex_bytes(concat!(
        "0102200000009000000000001ef000fcfdfafa00000f03",
        "a00001001840010c01ffff02200000030090000003000003001e959409",
        "a10001002c42010102200000030090000003000003001ea01020204d96565924caf016a122012080000003008000000c84",
        "a2000100074401c172b42240"
    ));
    let raw = hex_bytes(concat!(
        "000000142801af1d80f70209fffce36fb1c007f44ca50918",
        "0000000e0201d02149e292602918ecf98be80000000a0201e044957861248d53",
        "0000000b0001e024fd7e8b0a608bc20000000b0001e066b5fd4614408bc2",
        "000000100201d0389755f72920602198e4f98be80000001a0201e0c22555fdc612c0d39e3358ff193b24674c0a23d049e20e",
        "0000000b0001e0a6f5ff48b0a28bc2"
    ));
    let mut samples = Vec::new();
    let mut slice = raw.as_slice();
    while !slice.is_empty() {
        let len = u32::from_be_bytes(slice[..4].try_into().unwrap()) as usize + 4;
        samples.push(slice[..len].to_vec());
        slice = &slice[len..];
    }
    let times = [0i32, 160, 80, 40, 120, 280, 240, 200];
    let count = samples.len() as u32;
    let duration = count * 40;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &samples.concat());

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&duration.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&duration.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&(128u32 << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&(128u32 << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&duration.to_be_bytes());
    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut hvc1 = vec![0u8; 78];
    hvc1[6..8].copy_from_slice(&1u16.to_be_bytes());
    hvc1[24..26].copy_from_slice(&128u16.to_be_bytes());
    hvc1[26..28].copy_from_slice(&128u16.to_be_bytes());
    hvc1[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    hvc1[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    hvc1[40..42].copy_from_slice(&1u16.to_be_bytes());
    hvc1[74..76].copy_from_slice(&24u16.to_be_bytes());
    hvc1[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    hvc1.extend(mp4_box(b"hvcC", &config));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_box(b"hvc1", &hvc1));
    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&40u32.to_be_bytes());
    let mut ctts = vec![1, 0, 0, 0];
    ctts.extend(count.to_be_bytes());
    for (i, &pts) in times.iter().enumerate() {
        ctts.extend(1u32.to_be_bytes());
        ctts.extend((pts - 40 * i as i32).to_be_bytes());
    }
    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());
    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for s in &samples {
        stsz.extend_from_slice(&(s.len() as u32).to_be_bytes());
    }
    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());
    let mut stss = vec![0u8; 12];
    stss[4..8].copy_from_slice(&1u32.to_be_bytes());
    stss[8..12].copy_from_slice(&1u32.to_be_bytes());

    let mut stbl = Vec::new();
    stbl.extend(mp4_box(b"stsd", &stsd));
    stbl.extend(mp4_box(b"stts", &stts));
    stbl.extend(mp4_box(b"ctts", &ctts));
    stbl.extend(mp4_box(b"stsc", &stsc));
    stbl.extend(mp4_box(b"stsz", &stsz));
    stbl.extend(mp4_box(b"stco", &stco));
    stbl.extend(mp4_box(b"stss", &stss));
    let mut minf = Vec::new();
    minf.extend(mp4_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf.extend(mp4_box(b"stbl", &stbl));
    let mut mdia = Vec::new();
    mdia.extend(mp4_box(b"mdhd", &mdhd));
    mdia.extend(mp4_box(b"hdlr", &hdlr));
    mdia.extend(mp4_box(b"minf", &minf));
    let mut trak = Vec::new();
    trak.extend(mp4_box(b"tkhd", &tkhd));
    trak.extend(mp4_box(b"mdia", &mdia));
    let mut moov = Vec::new();
    moov.extend(mp4_box(b"mvhd", &mvhd));
    moov.extend(mp4_box(b"trak", &trak));
    let mut mp4 = Vec::new();
    mp4.extend(ftyp);
    mp4.extend(mdat);
    mp4.extend(mp4_box(b"moov", &moov));

    let dir = scratch("timecode-slate-hevc10");
    let src_hevc = dir.join("hevc10.mp4");
    fs::write(&src_hevc, mp4).unwrap();

    // Refuses silent 8-bit narrowing to .mp4.
    let err = refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_hevc.to_string_lossy(),
            "output": dir.join("narrowed.mp4").to_string_lossy(),
        }),
    );
    assert!(err.contains("10-bit") && err.contains(".mov"), "{err}");

    // Preserves exact 10-bit precision into lossless 16-bit PNG-in-MOV.
    let out_mov = dir.join("burned_hevc10.mov");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_hevc.to_string_lossy(),
            "output": out_mov.to_string_lossy(),
            "timecode_position": "bottom_left",
            "safe_areas": false,
        }),
    );
    assert!(out_mov.is_file());
    assert_eq!(receipt["bit_depth"], 10);
    assert_eq!(receipt["codec"], "png");
    assert_eq!(receipt["frames"], 8);

    // Decode frame 0 back to 16-bit PPM and verify exact 10-bit code 131 -> 5012
    // survives untouched in top-right (never rounded to 8-bit 5087) AND bottom-left
    // carries the burned timecode.
    let f0 = dir.join("hevc10_f0.ppm");
    cli(
        dir.path(),
        &[
            "--color-scopes",
            &json!({
                "action": "grade",
                "source": out_mov.to_string_lossy(),
                "output": f0.to_string_lossy(),
                "frame": 0
            })
            .to_string(),
        ],
    );
    let (w, h, maxval, px) = read_ppm_any_depth(&f0);
    assert_eq!((w, h, maxval), (128, 128, 65535));
    let expected_10bit = ((131.0_f64 - 64.0) * 65535.0 / 876.0).round() as u16; // 5012
    let top_right = (4 * 128 + 120) * 3;
    assert_eq!(
        &px[top_right..top_right + 3],
        &[expected_10bit, expected_10bit, expected_10bit],
        "10-bit HEVC sample 131 must survive as exact 16-bit {expected_10bit} without 8-bit rounding"
    );
    let mut lit_tc = 0usize;
    for y in 64..128 {
        for x in 0..128 {
            let off = (y * 128 + x) * 3;
            if px[off] == 65535 && px[off + 1] == 65535 && px[off + 2] == 65535 {
                lit_tc += 1;
            }
        }
    }
    assert!(
        lit_tc > 20,
        "10-bit HEVC burned MOV frame must carry burned white timecode pixels (got {lit_tc})"
    );
}

#[test]
fn real_90khz_2997_mp4_with_aac_audio_preserves_drop_frame_sync_and_clock_override() {
    use disc_library::media_pipeline::{
        aac::AacEncoder,
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };

    let dir = scratch("timecode-slate-90khz-audio");
    let src_mp4 = dir.join("ntsc_90khz_audio.mp4");
    let w = 160u32;
    let h = 96u32;
    let total_video_frames = 6u64;

    // Build a real 90kHz-timescale 29.97fps (90000/3003) H.264 + AAC-LC MP4
    // using the product's own encoders.
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(w as usize, h as usize, 30, 1200);
    cfg.rate_control = RateControlMode::Crf { crf: 18 };
    cfg.full_range = false;
    let mut h264_enc = RealH264Encoder::with_config(cfg);
    let aac_enc = AacEncoder::new(48_000, 2, 128);

    let mut writer = Mp4Writer::create(&src_mp4, w, h, 30, &MediaTags::default(), &[]).unwrap();
    // 90000/3003 is mathematically identical to 30000/1001 (NTSC 29.97 drop-frame).
    writer.set_picture_rate(90_000, 3_003).unwrap();
    writer.set_video_config(h264_enc.avcc_record());
    let a_idx = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        48_000,
        2,
        aac_enc.audio_specific_config(),
    ));

    let y = vec![64u8; (w * h) as usize];
    let u = vec![128u8; ((w * h) / 4) as usize];
    let v = vec![128u8; ((w * h) / 4) as usize];
    for i in 0..total_video_frames {
        let pts_us = i * 33_367;
        let (sample, _) = h264_enc.encode_yuv420p(&topology, &y, &u, &v, pts_us, i == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }

    // Generate ~200ms of real 440 Hz stereo PCM and encode as AAC-LC samples.
    let mut pcm = Vec::with_capacity(9600 * 2);
    for n in 0..9600usize {
        let s = ((n as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin() * 12_000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    let aac_frames = aac_enc.encode_pcm(&pcm, 0);
    assert!(
        !aac_frames.is_empty(),
        "AAC encoder must produce real packets"
    );
    for frame in &aac_frames {
        writer
            .write_audio_sample_with_duration(a_idx, &frame.data, 1024)
            .unwrap();
    }
    writer.finish().unwrap();

    // 1. Burn crossing the 00:00:59;29 -> 00:01:00;02 drop-frame boundary with 2 slate frames.
    let burned_df = dir.join("burned_df_audio.mp4");
    let report_json = dir.join("burned_df_report.json");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": burned_df.to_string_lossy(),
            "report": report_json.to_string_lossy(),
            "drop_frame": true,
            "start_frame": 1798,
            "slate_frames": 2,
            "slate_title": "NTSC AUDIO",
            "safe_areas": false,
        }),
    );
    assert_eq!(receipt["frame_rate"], "30000/1001");
    assert_eq!(receipt["drop_frame"], true);
    assert_eq!(receipt["first_timecode"], "00:00:59;28");
    // 8 frames starting at 1798: 1798 (59;28), 1799 (59;29), 1800 (01:00;02), ..., 1805 (01:00;07).
    assert_eq!(receipt["last_timecode"], "00:01:00;07");
    assert_eq!(receipt["audio_tracks"], 1);
    assert!(report_json.is_file(), "JSON report must be written");
    let report_val: Value =
        serde_json::from_str(&fs::read_to_string(&report_json).unwrap()).unwrap();
    assert_eq!(report_val["last_timecode"], "00:01:00;07");

    // Verify published MP4 carries intact AAC samples delayed by the 2-frame slate (~66ms).
    let out_tracks = mp4::read_tracks(&burned_df).unwrap();
    let out_video = out_tracks.iter().find(|t| t.is_video()).unwrap();
    let out_audio = out_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(out_video.sizes.len() as u64, total_video_frames + 2);
    assert_eq!(out_audio.codec, "mp4a");
    assert_eq!(out_audio.sizes.len(), aac_frames.len());
    assert!(
        out_audio.start_delay_ms >= 60 && out_audio.start_delay_ms <= 75,
        "2-frame NTSC slate must delay audio by ~66ms, got {}ms",
        out_audio.start_delay_ms
    );

    // 2. Overriding the SMPTE clock rate (frame_rate_source=false, 24/1) must
    // count timecode at 24fps while preserving the exact 90kHz source media
    // clock (90000/3003 = 30000/1001) so the audio track stays synchronized.
    let burned_override = dir.join("burned_clock_override.mp4");
    let override_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": burned_override.to_string_lossy(),
            "frame_rate_source": false,
            "frame_rate_num": 24,
            "frame_rate_den": 1,
            "start_frame": 22,
            "safe_areas": false,
        }),
    );
    assert_eq!(override_receipt["frame_rate"], "24/1");
    assert_eq!(override_receipt["first_timecode"], "00:00:00:22");
    assert_eq!(override_receipt["last_timecode"], "00:00:01:03");
    let override_tracks = mp4::read_tracks(&burned_override).unwrap();
    let ov_video = override_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((ov_video.timescale, ov_video.sample_delta), (90_000, 3_003));
    assert_eq!(ov_video.duration_ticks, total_video_frames * 3_003);
}

#[test]
fn real_vfr_mp4_preserves_media_clock_frame_durations_audio_sync_and_distinct_timecode_clock() {
    use disc_library::media_pipeline::{
        aac::AacEncoder,
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };

    let dir = scratch("timecode-slate-vfr");
    let src_vfr = dir.join("source_vfr_600ms.mp4");
    let w = 160u32;
    let h = 96u32;
    // 4 frames with variable durations [100, 200, 100, 200] ms on a 1000 Hz
    // media clock = 600 ms total (a bug discarding VFR durations collapses this
    // to 4 * 100 ms = 400 ms).
    let vfr_durations: Vec<u32> = vec![100, 200, 100, 200];
    let total_vfr_ms: u64 = vfr_durations.iter().map(|&d| u64::from(d)).sum();
    assert_eq!(total_vfr_ms, 600);

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(w as usize, h as usize, 10, 1200);
    cfg.rate_control = RateControlMode::Crf { crf: 18 };
    cfg.full_range = false;
    let mut h264_enc = RealH264Encoder::with_config(cfg);
    let aac_enc = AacEncoder::new(48_000, 2, 128);

    let mut writer = Mp4Writer::create(&src_vfr, w, h, 10, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(1000, 100).unwrap();
    writer.set_video_config(h264_enc.avcc_record());
    let a_idx = writer.add_audio(AudioTrackSpec::aac(
        "VFR Audio",
        *b"eng",
        48_000,
        2,
        aac_enc.audio_specific_config(),
    ));

    let mut pts_ms = 0u64;
    for (i, &dur_ms) in vfr_durations.iter().enumerate() {
        let luma = 50u8.saturating_add((i as u8) * 35);
        let y = vec![luma; (w * h) as usize];
        let u = vec![128u8; ((w * h) / 4) as usize];
        let v = vec![128u8; ((w * h) / 4) as usize];
        let (sample, _) = h264_enc.encode_yuv420p(&topology, &y, &u, &v, pts_ms * 1000, i == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
        pts_ms += u64::from(dur_ms);
    }
    writer.set_video_durations(&vfr_durations).unwrap();

    // 600 ms of real stereo 440 Hz PCM encoded as AAC-LC to match the 600 ms VFR video.
    let pcm_samples = 48_000 * 600 / 1000;
    let mut pcm = Vec::with_capacity(pcm_samples * 2);
    for n in 0..pcm_samples {
        let s = ((n as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin() * 12_000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    let aac_frames = aac_enc.encode_pcm(&pcm, 0);
    assert!(!aac_frames.is_empty());
    for frame in &aac_frames {
        writer
            .write_audio_sample_with_duration(a_idx, &frame.data, 1024)
            .unwrap();
    }
    writer.finish().unwrap();

    // Sanity-check source VFR track before burning.
    let src_tracks = mp4::read_tracks(&src_vfr).unwrap();
    let src_video = src_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(src_video.timescale, 1000);
    assert_eq!(src_video.sample_durations, vfr_durations);
    assert_eq!(src_video.duration_ticks, 600);

    // 1. Direct VFR burn without slate: 600 ms source MUST stay 600 ms with exact
    //    [100, 200, 100, 200] durations, timescale 1000, and audio in sync.
    let burned_vfr = dir.join("burned_vfr_600ms.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_vfr.to_string_lossy(),
            "output": burned_vfr.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(receipt["frames"], 4);
    assert_eq!(receipt["audio_tracks"], 1);
    let out_tracks = mp4::read_tracks(&burned_vfr).unwrap();
    let out_video = out_tracks.iter().find(|t| t.is_video()).unwrap();
    let out_audio = out_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(
        out_video.timescale, 1000,
        "source media timescale must be preserved"
    );
    assert_eq!(
        out_video.sample_durations, vfr_durations,
        "every VFR frame duration must be preserved verbatim"
    );
    assert_eq!(
        out_video.duration_ticks, 600,
        "600 ms VFR source must remain 600 ms (never collapsed to 400 ms)"
    );
    assert_eq!(out_audio.codec, "mp4a");
    assert_eq!(out_audio.sizes.len(), aac_frames.len());
    assert_eq!(out_audio.start_delay_ms, 0);

    // 2. VFR burn WITH 2-frame slate AND distinct SMPTE timecode clock override (24/1):
    //    timecode counts at 24fps while container keeps 1000 Hz media clock,
    //    [100, 100, 100, 200, 100, 200] durations (800 ms), and audio delayed by exact 200 ms.
    let burned_vfr_slate = dir.join("burned_vfr_slate_24tc.mp4");
    let slate_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_vfr.to_string_lossy(),
            "output": burned_vfr_slate.to_string_lossy(),
            "slate_frames": 2,
            "slate_title": "VFR SLATE",
            "frame_rate_source": false,
            "frame_rate_num": 24,
            "frame_rate_den": 1,
            "start_frame": 22,
            "safe_areas": false,
        }),
    );
    assert_eq!(slate_receipt["frame_rate"], "24/1");
    assert_eq!(slate_receipt["first_timecode"], "00:00:00:22");
    assert_eq!(slate_receipt["last_timecode"], "00:00:01:03");
    assert_eq!(slate_receipt["frames"], 6);

    let slate_tracks = mp4::read_tracks(&burned_vfr_slate).unwrap();
    let sl_video = slate_tracks.iter().find(|t| t.is_video()).unwrap();
    let sl_audio = slate_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(sl_video.timescale, 1000);
    assert_eq!(
        sl_video.sample_durations,
        vec![100, 100, 100, 200, 100, 200]
    );
    assert_eq!(sl_video.duration_ticks, 800);
    assert_eq!(
        sl_audio.start_delay_ms, 200,
        "audio lead must match exact 200 ms slate duration on source media clock"
    );
    assert_eq!(sl_audio.sizes.len(), aac_frames.len());
}

#[test]
fn video_burn_honors_user_configured_accelerator_scheduling_and_yolo_memory_mode() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::Mp4Writer,
        types::{MediaTags, MemoryPolicy},
    };

    let dir = scratch("timecode-slate-accel-yolo");
    let src_mp4 = dir.join("small.mp4");
    let w = 64u32;
    let h = 64u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(w as usize, h as usize, 25, 800);
    cfg.rate_control = RateControlMode::Crf { crf: 18 };
    cfg.full_range = false;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(&src_mp4, w, h, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_video_config(enc.avcc_record());
    let y = vec![80u8; (w * h) as usize];
    let u = vec![128u8; ((w * h) / 4) as usize];
    let v = vec![128u8; ((w * h) / 4) as usize];
    for i in 0..3u64 {
        let (sample, _) = enc.encode_yuv420p(&topology, &y, &u, &v, i * 40_000, i == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();

    // 1. Default scheduling enables accelerators per policy (R20), delegates
    //    dimension capability checks directly to hardware adapters without a
    //    blanket 128x128 precheck, and ALWAYS reports the actual execution
    //    device from the encoder receipt (never reporting
    //    accelerators_enabled=true when encoding ran on CPU).
    let make_limited_h264_mp4 = |path: &Path, width: u32, height: u32, bitrate_kbps: u32| {
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, 25, bitrate_kbps);
        cfg.rate_control = RateControlMode::Crf { crf: 18 };
        cfg.full_range = false;
        let mut enc_local = RealH264Encoder::with_config(cfg);
        let mut writer_local =
            Mp4Writer::create(path, width, height, 25, &MediaTags::default(), &[]).unwrap();
        writer_local.set_picture_rate(25, 1).unwrap();
        writer_local.set_video_config(enc_local.avcc_record());
        let y_l = vec![80u8; (width * height) as usize];
        let u_l = vec![128u8; ((width * height) / 4) as usize];
        let v_l = vec![128u8; ((width * height) / 4) as usize];
        for i in 0..3u64 {
            let (sample, _) =
                enc_local.encode_yuv420p(&topology, &y_l, &u_l, &v_l, i * 40_000, i == 0);
            writer_local
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer_local.finish().unwrap();
    };

    let src_sub128_min = dir.join("hw_probe_16x16.mp4");
    make_limited_h264_mp4(&src_sub128_min, 16, 16, 64);
    let src_sub128_rect = dir.join("hw_probe_96x64.mp4");
    make_limited_h264_mp4(&src_sub128_rect, 96, 64, 600);
    let src_hw_eligible = dir.join("hw_eligible_160x128.mp4");
    make_limited_h264_mp4(&src_hw_eligible, 160, 128, 1200);

    for (label, source_path, expected_w, expected_h) in [
        ("sub128_16x16", &src_sub128_min, 16u32, 16u32),
        ("small_64x64", &src_mp4, 64u32, 64u32),
        ("sub128_96x64", &src_sub128_rect, 96u32, 64u32),
        ("hw_eligible_160x128", &src_hw_eligible, 160u32, 128u32),
    ] {
        let out_default = dir.join(format!("accel_default_{label}.mp4"));
        let default_receipt = operation(
            dir.path(),
            json!({
                "action": "burn",
                "burn_in": true,
                "source": source_path.to_string_lossy(),
                "output": out_default.to_string_lossy(),
                "safe_areas": false,
            }),
        );
        assert_eq!(default_receipt["width"], expected_w);
        assert_eq!(default_receipt["height"], expected_h);
        assert_eq!(default_receipt["frames"], 3);
        assert!(out_default.is_file());
        let out_tracks = disc_library::media_pipeline::mp4::read_tracks(&out_default).unwrap();
        let out_video = out_tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(out_video.codec, "avc1");
        assert_eq!(out_video.width, expected_w);
        assert_eq!(out_video.height, expected_h);
        assert_eq!(out_video.sizes.len(), 3);
        assert!(out_video.sizes.iter().all(|&sz| sz > 0));
        assert_eq!(
            default_receipt["accelerators_policy_enabled"], true,
            "{label}: default scheduling policy must permit accelerators per R20"
        );
        let hw_used = default_receipt["hardware_accelerated"]
            .as_bool()
            .expect("hardware_accelerated bool");
        assert_eq!(
            default_receipt["accelerators_enabled"], hw_used,
            "{label}: accelerators_enabled must equal actual hardware_accelerated execution, never policy flag alone"
        );
        let dev = default_receipt["execution_device"]
            .as_str()
            .expect("execution_device string");
        let eng = default_receipt["execution_engine"]
            .as_str()
            .expect("execution_engine string");
        if hw_used {
            assert!(
                dev.starts_with("gpu:"),
                "{label}: hardware receipt must name GPU device, got {dev}"
            );
            assert_eq!(default_receipt["fallback_used"], false);
            assert!(default_receipt["fallback_reason"].is_null());
        } else {
            assert_eq!(
                dev, "cpu:0",
                "{label}: CPU fallback must report actual cpu:0 device from encoder receipt"
            );
            assert_eq!(eng, "owned-h264-dct-cavlc");
            assert_eq!(default_receipt["fallback_used"], true);
            let reason = default_receipt["fallback_reason"]
                .as_str()
                .expect("CPU fallback must carry a truthful fallback_reason");
            assert!(
                !reason.is_empty(),
                "{label}: CPU fallback must carry a non-empty fallback_reason: {default_receipt}"
            );
            assert!(
                !reason.contains("requires dimensions >= 128x128"),
                "{label}: must not bypass hardware capability checks with a blanket 128x128 precheck: {reason}"
            );
        }
    }

    // 2. CLI `--accelerator cpu` explicitly disables accelerators (no fallback).
    let out_cpu_cli = dir.join("accel_cpu_cli.mp4");
    let cpu_req = json!({
        "action": "burn",
        "burn_in": true,
        "source": src_hw_eligible.to_string_lossy(),
        "output": out_cpu_cli.to_string_lossy(),
        "safe_areas": false,
    })
    .to_string();
    let cpu_receipt = cli(
        dir.path(),
        &["--accelerator", "cpu", "--timecode-slate", &cpu_req],
    );
    assert_eq!(cpu_receipt["accelerators_policy_enabled"], false);
    assert_eq!(cpu_receipt["accelerators_enabled"], false);
    assert_eq!(cpu_receipt["hardware_accelerated"], false);
    assert_eq!(cpu_receipt["execution_device"], "cpu:0");
    assert_eq!(cpu_receipt["execution_engine"], "owned-h264-dct-cavlc");
    assert_eq!(cpu_receipt["fallback_used"], false);
    assert!(cpu_receipt["fallback_reason"].is_null());

    // 3. Persisted `enc.device=cpu` disables accelerators without CLI flag.
    cli(dir.path(), &["--settings-set", "enc.device=cpu"]);
    let out_cpu_cfg = dir.join("accel_cpu_cfg.mp4");
    let cfg_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_hw_eligible.to_string_lossy(),
            "output": out_cpu_cfg.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(cfg_receipt["accelerators_policy_enabled"], false);
    assert_eq!(cfg_receipt["accelerators_enabled"], false);
    assert_eq!(cfg_receipt["hardware_accelerated"], false);
    assert_eq!(cfg_receipt["execution_device"], "cpu:0");
    assert_eq!(cfg_receipt["fallback_used"], false);

    // 4. Tight memory ceiling refuses Standard burn cleanly (including MP4
    //    per-sample metadata parsing/writing) while YOLO remains uncapped.
    let mem_dir = scratch("timecode-slate-tight-budget");
    cli(
        mem_dir.path(),
        &["--settings-set", "memory_budget.ceiling_bytes=1024"],
    );
    let out_refused = mem_dir.join("tight_std.mp4");
    let err = refused(
        mem_dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": out_refused.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(
        err.contains("memory") || err.contains("budget"),
        "tight Standard budget must refuse cleanly: {err}"
    );
    assert!(!out_refused.exists());

    // Per-request `"yolo": true` bypasses software cap and succeeds.
    let out_yolo_req = mem_dir.join("tight_yolo_req.mp4");
    let yolo_req_receipt = operation(
        mem_dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": out_yolo_req.to_string_lossy(),
            "safe_areas": false,
            "yolo": true,
        }),
    );
    assert_eq!(yolo_req_receipt["frames"], 3);
    assert!(out_yolo_req.is_file());

    // Global `--yolo` CLI flag also keeps burn uncapped.
    let out_yolo_cli = mem_dir.join("tight_yolo_cli.mp4");
    let yolo_cli_req = json!({
        "action": "burn",
        "burn_in": true,
        "source": src_mp4.to_string_lossy(),
        "output": out_yolo_cli.to_string_lossy(),
        "safe_areas": false,
    })
    .to_string();
    let yolo_cli_receipt = cli(
        mem_dir.path(),
        &["--yolo", "--timecode-slate", &yolo_cli_req],
    );
    assert_eq!(yolo_cli_receipt["frames"], 3);
    assert!(out_yolo_cli.is_file());

    // 5. Real multi-frame MP4 whose single-frame working set fits inside the
    //    configured Standard ceiling (16x16 * 48 = 12,288 bytes < 16,384 bytes)
    //    MUST still be refused when its per-sample MP4 metadata tables exceed
    //    the ceiling, and MUST succeed uncapped in YOLO mode.
    let meta_mp4 = dir.join("many_samples_16x16.mp4");
    {
        let mut cfg = H264EncoderConfig::new(16, 16, 25, 800);
        cfg.rate_control = RateControlMode::Crf { crf: 24 };
        let mut enc_small = RealH264Encoder::with_config(cfg);
        let mut writer_small =
            Mp4Writer::create(&meta_mp4, 16, 16, 25, &MediaTags::default(), &[]).unwrap();
        writer_small.set_picture_rate(25, 1).unwrap();
        writer_small.set_video_config(enc_small.avcc_record());
        let y_s = vec![64u8; 16 * 16];
        let u_s = vec![128u8; 8 * 8];
        let v_s = vec![128u8; 8 * 8];
        let (idr, _) = enc_small.encode_yuv420p(&topology, &y_s, &u_s, &v_s, 0, true);
        for _ in 0..500usize {
            writer_small
                .write_video_sample(&idr.avcc_sample, true)
                .unwrap();
        }
        writer_small.finish().unwrap();
    }
    let meta_budget_dir = scratch("timecode-slate-mp4-metadata-budget");
    cli(
        meta_budget_dir.path(),
        &["--settings-set", "memory_budget.ceiling_bytes=16384"],
    );
    let out_meta_refused = meta_budget_dir.join("meta_std_refused.mp4");
    let meta_err = refused(
        meta_budget_dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": meta_mp4.to_string_lossy(),
            "output": out_meta_refused.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(
        meta_err.contains("memory") || meta_err.contains("budget"),
        "MP4 per-sample metadata exceeding ceiling must refuse in Standard mode: {meta_err}"
    );
    assert!(!out_meta_refused.exists());

    let out_meta_yolo = meta_budget_dir.join("meta_yolo_ok.mp4");
    let meta_yolo_receipt = operation(
        meta_budget_dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": meta_mp4.to_string_lossy(),
            "output": out_meta_yolo.to_string_lossy(),
            "safe_areas": false,
            "yolo": true,
        }),
    );
    assert_eq!(meta_yolo_receipt["frames"], 500);
    assert!(out_meta_yolo.is_file());
}

#[test]
fn missing_or_unwritable_descriptive_report_never_blocks_media_execution() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };

    let dir = scratch("timecode-slate-report-decoupled");
    let src_ppm = write_fixture(dir.path(), "source.ppm");
    let src_mp4 = dir.join("clip.mp4");
    {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(160, 96, 25, 1000);
        cfg.rate_control = RateControlMode::Crf { crf: 18 };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer =
            Mp4Writer::create(&src_mp4, 160, 96, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_picture_rate(1000, 40).unwrap();
        writer.set_video_config(enc.avcc_record());
        let y = vec![70u8; 160 * 96];
        let u = vec![128u8; 160 * 96 / 4];
        let v = vec![128u8; 160 * 96 / 4];
        for i in 0..3u64 {
            let (sample, _) = enc.encode_yuv420p(&topology, &y, &u, &v, i * 40_000, i == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer.set_video_durations(&[40, 80, 40]).unwrap();
        writer.finish().unwrap();
    }

    // 1. Missing parent directory for optional `report` MUST NOT block video burn.
    let missing_dir = dir.join("does-not-exist-parent");
    let missing_report = missing_dir.join("report.json");
    let out_video = dir.join("burned_despite_missing_report_parent.mp4");
    let video_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": out_video.to_string_lossy(),
            "report": missing_report.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(
        out_video.is_file(),
        "missing descriptive report parent must never block MP4 output creation"
    );
    let out_tracks = mp4::read_tracks(&out_video).unwrap();
    let out_vid = out_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(out_vid.sample_durations, vec![40, 80, 40]);
    assert_eq!(out_vid.duration_ticks, 160);
    assert_eq!(video_receipt["report_written"], false);
    assert!(
        video_receipt["report_error"]
            .as_str()
            .is_some_and(|e| e.contains("does not exist") || e.contains("inaccessible")),
        "descriptive report failure must be reported separately: {video_receipt}"
    );
    assert!(
        !missing_dir.exists(),
        "missing report parent must not be created implicitly"
    );
    assert!(!missing_report.exists());

    // 2. Missing report parent on still burn, slate, and guides also produces media cleanly.
    let out_still = dir.join("still_despite_missing_report.ppm");
    let still_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_ppm.to_string_lossy(),
            "output": out_still.to_string_lossy(),
            "report": missing_report.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(out_still.is_file());
    assert_eq!(still_receipt["report_written"], false);
    assert!(still_receipt["report_error"].is_string());

    let out_slate = dir.join("slate_despite_missing_report.ppm");
    let slate_receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": out_slate.to_string_lossy(),
            "report": missing_report.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
        }),
    );
    assert!(out_slate.is_file());
    assert_eq!(slate_receipt["report_written"], false);
    assert!(slate_receipt["report_error"].is_string());

    let out_guides = dir.join("guides_despite_missing_report.png");
    let guides_receipt = operation(
        dir.path(),
        json!({
            "action": "guides",
            "burn_in": true,
            "output": out_guides.to_string_lossy(),
            "report": missing_report.to_string_lossy(),
            "width": WIDTH,
            "height": HEIGHT,
        }),
    );
    assert!(out_guides.is_file());
    assert_eq!(guides_receipt["report_written"], false);
    assert!(guides_receipt["report_error"].is_string());

    // 3. Pre-existing report file is never overwritten, yet media output still succeeds.
    let existing_report = dir.join("existing_report.json");
    fs::write(&existing_report, b"{\"prior\":true}").unwrap();
    let out_with_existing_report = dir.join("burned_with_existing_report.ppm");
    let existing_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_ppm.to_string_lossy(),
            "output": out_with_existing_report.to_string_lossy(),
            "report": existing_report.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(out_with_existing_report.is_file());
    assert_eq!(fs::read(&existing_report).unwrap(), b"{\"prior\":true}");
    assert_eq!(existing_receipt["report_written"], false);
    assert!(
        existing_receipt["report_error"]
            .as_str()
            .is_some_and(|e| e.contains("already exists")),
        "existing report refusal must appear in report_error: {existing_receipt}"
    );

    // 4. Report path equal to output path produces intact media and records report_error
    //    without clobbering the media file.
    let same_path = dir.join("same_out.ppm");
    let same_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_ppm.to_string_lossy(),
            "output": same_path.to_string_lossy(),
            "report": same_path.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    let (w, h, _) = read_picture(&same_path);
    assert_eq!((w, h), (WIDTH, HEIGHT));
    assert_eq!(same_receipt["report_written"], false);
    assert!(same_receipt["report_error"].is_string());

    // 5. MCP served surface exhibits the exact same decoupled behavior and remains
    //    healthy for subsequent valid requests (scoped-failure isolation).
    let serve_data = scratch("timecode-slate-mcp-report-isolation");
    let serve = Serve::start_in(serve_data.path());
    let mcp_out = dir.join("mcp_burned_missing_report.ppm");
    let mcp_res = serve.structured(
        "timecode_slate",
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_ppm.to_string_lossy(),
            "output": mcp_out.to_string_lossy(),
            "report": missing_report.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(mcp_out.is_file());
    assert_eq!(mcp_res["report_written"], false);
    assert!(mcp_res["report_error"].is_string());

    let mcp_ok_out = dir.join("mcp_followup_ok.ppm");
    let mcp_ok_report = dir.join("mcp_followup_ok.json");
    let mcp_ok = serve.structured(
        "timecode_slate",
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_ppm.to_string_lossy(),
            "output": mcp_ok_out.to_string_lossy(),
            "report": mcp_ok_report.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert!(mcp_ok_out.is_file());
    assert!(mcp_ok_report.is_file());
    assert_eq!(mcp_ok["report_written"], true);
    assert!(mcp_ok.get("report_error").is_none());
}

#[test]
fn dotted_settings_and_saved_defaults_refuse_malformed_and_redirect_values() {
    let dir = scratch("timecode-slate-dotted-validation");

    // Malformed dotted settings must be refused at --settings-set time.
    for bad in [
        "timecode_slate.timecode_colour=not_hex",
        "timecode_slate.guide_colour=#12345",
        "timecode_slate.start_timecode=99:99:99:99",
        "timecode_slate.timecode_height_pct=150.0",
        "timecode_slate.action_safe_width_pct=120.0",
        "timecode_slate.codec=vp9",
        "timecode_slate.rate_control=bogus",
        "timecode_slate.quality=52",
        "timecode_slate.quality=-1",
    ] {
        let out = process(dir.path())
            .args(["--settings-set", bad])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "malformed dotted setting {bad} must be refused: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // Saved defaults must refuse request-only path/action fields.
    for bad_json in [
        r#"timecode_slate={"output":"/tmp/redirect.ppm"}"#,
        r#"timecode_slate={"source":"/tmp/in.ppm"}"#,
        r#"timecode_slate={"report":"/tmp/r.json"}"#,
        r#"timecode_slate={"action":"burn"}"#,
    ] {
        let out = process(dir.path())
            .args(["--settings-set", bad_json])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "request-only saved default {bad_json} must be refused"
        );
    }

    // Valid high worker count is not blocked by an artificial cap.
    let out_ppm = dir.join("uncapped_workers.ppm");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "slate",
            "burn_in": true,
            "output": out_ppm.to_string_lossy(),
            "width": 160,
            "height": 90,
            "workers": 2048,
        }),
    );
    assert!(out_ppm.is_file());
    assert!(receipt["workers"].as_u64().unwrap() >= 1);
}

fn avcc_sample_is_idr(sample: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        let nal_type = sample[pos] & 0x1F;
        if nal_type == 5 {
            return true;
        }
        pos += len;
    }
    false
}

fn idr_frame_indices(path: &Path) -> Vec<usize> {
    use disc_library::media_pipeline::mp4;
    let tracks = mp4::read_tracks(path).expect("read MP4 tracks");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("MP4 carries video track");
    let mut file = fs::File::open(path).expect("open MP4");
    let mut out = Vec::new();
    for idx in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, idx).expect("read sample");
        if avcc_sample_is_idr(&sample) {
            out.push(idx);
        }
    }
    out
}

#[test]
fn video_encoding_controls_remove_bitrate_floor_and_configure_codec_rate_control_quality_and_gop() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, Mp4Writer},
        prores,
        types::{MediaTags, MemoryPolicy},
    };

    let dir = scratch("timecode-slate-encoding-controls");
    let src_mp4 = dir.join("textured_source.mp4");
    let w = 160usize;
    let h = 128usize;
    let fps = 25u32;
    let total_frames = 8usize;

    // Build a real 8-frame textured H.264 MP4 fixture with gentle frame-to-frame
    // motion (below scene-cut threshold so GOP cadence is strictly controlled by `gop`).
    {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(w, h, fps, 1200);
        cfg.rate_control = RateControlMode::Crf { crf: 18 };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer = Mp4Writer::create(
            &src_mp4,
            w as u32,
            h as u32,
            fps,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_picture_rate(1000, 40).unwrap();
        writer.set_video_config(enc.avcc_record());
        writer.set_color_info(6, 6, 6, false);
        let mut y = vec![0u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for frame in 0..total_frames {
            for row in 0..h {
                for col in 0..w {
                    let wave = ((col.wrapping_add(frame * 2) * 5 + row * 3) & 0x7F) as u8;
                    let checker = if ((col / 8) + (row / 8)) % 2 == 0 {
                        24
                    } else {
                        0
                    };
                    y[row * w + col] = 32u8.saturating_add(wave).saturating_add(checker);
                }
            }
            let (sample, _) =
                enc.encode_yuv420p(&topo, &y, &u, &v, (frame as u64) * 40_000, frame == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer.finish().unwrap();
    }

    // 1. Artificial 800 kbps floor is removed: explicit low bitrate (120 kbps)
    // and proportional auto bitrate on 160x128 @ 25fps (128 kbps) both pass through.
    let cbr_low = dir.join("cbr_120.mp4");
    let cbr_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": cbr_low.to_string_lossy(),
            "codec": "h264",
            "rate_control": "cbr",
            "bitrate_kbps": 120,
            "gop": 4,
            "safe_areas": false,
        }),
    );
    assert!(cbr_low.is_file());
    assert_eq!(cbr_receipt["codec"], "h264");
    assert_eq!(cbr_receipt["rate_control"], "cbr");
    assert_eq!(cbr_receipt["bitrate_kbps"], 120);
    assert_eq!(cbr_receipt["gop"], 4);

    // Sub-128 kbps CBR request (64 kbps) must also pass through truthfully
    // without silently raising to a 128 kbps floor.
    let cbr_64 = dir.join("cbr_64.mp4");
    let cbr_64_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": cbr_64.to_string_lossy(),
            "codec": "h264",
            "rate_control": "cbr",
            "bitrate_kbps": 64,
            "gop": 4,
            "safe_areas": false,
        }),
    );
    assert!(cbr_64.is_file());
    assert_eq!(cbr_64_receipt["codec"], "h264");
    assert_eq!(cbr_64_receipt["rate_control"], "cbr");
    assert_eq!(cbr_64_receipt["bitrate_kbps"], 64);
    assert_eq!(cbr_64_receipt["gop"], 4);
    assert_eq!(idr_frame_indices(&cbr_64), vec![0, 4]);

    let vbr_auto = dir.join("vbr_auto_128.mp4");
    let vbr_receipt = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": vbr_auto.to_string_lossy(),
            "codec": "h264",
            "rate_control": "vbr",
            "bitrate_kbps": 0,
            "gop": 4,
            "safe_areas": false,
        }),
    );
    assert!(vbr_auto.is_file());
    assert_eq!(vbr_receipt["rate_control"], "vbr");
    assert_eq!(
        vbr_receipt["bitrate_kbps"], 128,
        "160x128@25fps proportional auto bitrate must be 128 kbps with no 800 kbps floor: {vbr_receipt}"
    );

    // 2. Configurable GOP is actually honored in the written H.264 bitstream.
    let gop1_mp4 = dir.join("gop_1.mp4");
    let gop2_mp4 = dir.join("gop_2.mp4");
    let gop10_mp4 = dir.join("gop_10.mp4");
    let gop1_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": gop1_mp4.to_string_lossy(),
            "rate_control": "crf",
            "quality": 22,
            "gop": 1,
            "safe_areas": false,
        }),
    );
    let gop2_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": gop2_mp4.to_string_lossy(),
            "rate_control": "crf",
            "quality": 22,
            "gop": 2,
            "safe_areas": false,
        }),
    );
    let gop10_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": gop10_mp4.to_string_lossy(),
            "rate_control": "crf",
            "quality": 22,
            "gop": 10,
            "safe_areas": false,
        }),
    );
    assert_eq!(gop1_rec["gop"], 1);
    assert_eq!(gop2_rec["gop"], 2);
    assert_eq!(gop10_rec["gop"], 10);
    assert_eq!(idr_frame_indices(&gop1_mp4), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(idr_frame_indices(&gop2_mp4), vec![0, 2, 4, 6]);
    assert_eq!(idr_frame_indices(&gop10_mp4), vec![0]);

    // 3. Configurable CRF and CQP quality actually govern encoder quantization
    // (no longer hardcoded to CRF 18).
    let crf10_mp4 = dir.join("crf_10.mp4");
    let crf42_mp4 = dir.join("crf_42.mp4");
    let crf10_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": crf10_mp4.to_string_lossy(),
            "rate_control": "crf",
            "quality": 10,
            "gop": 10,
            "safe_areas": false,
        }),
    );
    let crf42_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": crf42_mp4.to_string_lossy(),
            "rate_control": "crf",
            "quality": 42,
            "gop": 10,
            "safe_areas": false,
        }),
    );
    assert_eq!(crf10_rec["rate_control"], "crf");
    assert_eq!(crf10_rec["quality"], 10);
    assert_eq!(crf42_rec["rate_control"], "crf");
    assert_eq!(crf42_rec["quality"], 42);
    let crf10_bytes: u64 = mp4::read_tracks(&crf10_mp4)
        .unwrap()
        .iter()
        .find(|t| t.is_video())
        .unwrap()
        .sizes
        .iter()
        .map(|&s| u64::from(s))
        .sum();
    let crf42_bytes: u64 = mp4::read_tracks(&crf42_mp4)
        .unwrap()
        .iter()
        .find(|t| t.is_video())
        .unwrap()
        .sizes
        .iter()
        .map(|&s| u64::from(s))
        .sum();
    assert!(
        crf10_bytes > crf42_bytes * 2,
        "CRF 10 ({crf10_bytes} B) must code substantially more detail than CRF 42 ({crf42_bytes} B)"
    );

    let cqp_mp4 = dir.join("cqp_28.mp4");
    let cqp_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": cqp_mp4.to_string_lossy(),
            "rate_control": "cqp",
            "quality": 28,
            "gop": 4,
            "safe_areas": false,
        }),
    );
    assert_eq!(cqp_rec["rate_control"], "cqp");
    assert_eq!(cqp_rec["quality"], 28);
    assert_eq!(idr_frame_indices(&cqp_mp4), vec![0, 4]);

    // 4. Configurable codec: ProRes HQ (.mov) and lossless QuickTime PNG (.mov),
    // plus honest refusals for mismatched container or bit depth.
    let prores_mov = dir.join("burned_prores.mov");
    let prores_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": prores_mov.to_string_lossy(),
            "codec": "prores",
            "safe_areas": false,
        }),
    );
    assert_eq!(prores_rec["codec"], "prores");
    assert_eq!(prores_rec["bit_depth"], 10);
    assert_eq!(prores_rec["rate_control"], "intra");
    assert_eq!(prores_rec["gop"], 1);
    let pr_tracks = mp4::read_tracks(&prores_mov).unwrap();
    let pr_video = pr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(pr_video.codec, "apch");
    assert_eq!(pr_video.sizes.len(), total_frames);
    let mut pr_file = fs::File::open(&prores_mov).unwrap();
    let pr_sample0 = mp4::read_sample(&mut pr_file, pr_video, 0).unwrap();
    let pr_decoded = prores::decode_prores_frame(&pr_sample0).expect("decode burned ProRes frame");
    assert_eq!((pr_decoded.width, pr_decoded.height), (w, h));

    let png_mov = dir.join("burned_png8.mov");
    let png_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": png_mov.to_string_lossy(),
            "codec": "png",
            "safe_areas": false,
        }),
    );
    assert_eq!(png_rec["codec"], "png");
    assert_eq!(png_rec["bit_depth"], 8);
    assert_eq!(png_rec["rate_control"], "lossless");
    assert_eq!(png_rec["gop"], 1);
    let png_tracks = mp4::read_tracks(&png_mov).unwrap();
    let png_video = png_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(png_video.codec, "png ");
    assert_eq!(png_video.sizes.len(), total_frames);

    // Mismatched container / depth refusals.
    let bad_prores_mp4 = dir.join("bad_prores.mp4");
    assert!(refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": bad_prores_mp4.to_string_lossy(),
            "codec": "prores",
        }),
    )
    .contains(".mov"));
    assert!(!bad_prores_mp4.exists());

    let bad_h264_16 = dir.join("bad_h264_16.mov");
    assert!(refused(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": bad_h264_16.to_string_lossy(),
            "codec": "h264",
            "output_depth": "16",
        }),
    )
    .contains("8-bit"));
    assert!(!bad_h264_16.exists());

    // 5. Dotted settings flow into CLI and MCP RPC runs, and explicit request
    // parameters override saved settings cleanly.
    cli(
        dir.path(),
        &["--settings-set", "timecode_slate.rate_control=crf"],
    );
    cli(dir.path(), &["--settings-set", "timecode_slate.quality=30"]);
    cli(dir.path(), &["--settings-set", "timecode_slate.gop=3"]);

    let saved_cli_mp4 = dir.join("saved_settings_cli.mp4");
    let saved_cli_rec = operation(
        dir.path(),
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": saved_cli_mp4.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(saved_cli_rec["rate_control"], "crf");
    assert_eq!(saved_cli_rec["quality"], 30);
    assert_eq!(saved_cli_rec["gop"], 3);
    assert_eq!(idr_frame_indices(&saved_cli_mp4), vec![0, 3, 6]);

    let serve = Serve::start_in(dir.path());
    let rpc_mp4 = dir.join("saved_settings_rpc.mp4");
    let rpc_rec = serve.structured(
        "timecode_slate",
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": rpc_mp4.to_string_lossy(),
            "safe_areas": false,
        }),
    );
    assert_eq!(rpc_rec["rate_control"], "crf");
    assert_eq!(rpc_rec["quality"], 30);
    assert_eq!(rpc_rec["gop"], 3);
    assert_eq!(idr_frame_indices(&rpc_mp4), vec![0, 3, 6]);

    let override_mp4 = dir.join("override_rpc.mp4");
    let override_rec = serve.structured(
        "timecode_slate",
        json!({
            "action": "burn",
            "burn_in": true,
            "source": src_mp4.to_string_lossy(),
            "output": override_mp4.to_string_lossy(),
            "rate_control": "cqp",
            "quality": 20,
            "gop": 4,
            "safe_areas": false,
        }),
    );
    assert_eq!(override_rec["rate_control"], "cqp");
    assert_eq!(override_rec["quality"], 20);
    assert_eq!(override_rec["gop"], 4);
    assert_eq!(idr_frame_indices(&override_mp4), vec![0, 4]);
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
            .env("XDG_DATA_HOME", data)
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
