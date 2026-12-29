//! End-to-end coverage of the scene-cut, black-frame and freeze-frame
//! detector: the compiled binary's command line against fixture pictures
//! this file encodes with the product's own H.264 encoder, the saved and
//! dotted settings merge, the strict request contract, the five export
//! files, and the served MCP surface. Every claim is measured from the
//! shipped binary; no media asset is read from the repository.

use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::prores::{ProResEncoder, ProResProfile};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture picture size: four macroblocks wide, so one 16-pixel block
/// is one macroblock and every block measurement is exact.
const WIDTH: usize = 64;
const HEIGHT: usize = 64;
const FPS: u32 = 25;
/// Three flat fields of sixteen pictures each. The only change between two
/// pictures is the field itself, so the detector's two cuts, three chapters,
/// one black run and three freeze runs are exact.
const FRAMES: usize = 48;
const FIRST_FIELD: usize = 16;
const SECOND_FIELD: usize = 32;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("scene-cut-scratch")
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
// The fixture: three flat fields, encoded by the product's own encoder.
// ---------------------------------------------------------------------------

/// Writes a picture sequence of flat fields, one level per picture, at the
/// fixed rate. Every picture is a keyframe, so no prediction carries a
/// level into the next picture and the decoded field is the level asked for.
fn write_levels(path: &Path, levels: &[u8]) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 4_000);
    config.rate_control = RateControlMode::Lossless;
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("the fixture is created");
    writer.set_video_config(encoder.avcc_record());
    let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for (index, level) in levels.iter().enumerate() {
        let luma = vec![*level; WIDTH * HEIGHT];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "picture {index} is coded");
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("the sample is written");
        }
    }
    writer.finish().expect("the fixture is finished");
}

/// The three-field fixture every assertion below is computed against.
fn three_field_fixture(root: &Path) -> PathBuf {
    let path = root.join("three_field.mp4");
    let mut levels = Vec::with_capacity(FRAMES);
    for _ in 0..FIRST_FIELD {
        levels.push(235);
    }
    for _ in 0..(SECOND_FIELD - FIRST_FIELD) {
        levels.push(128);
    }
    for _ in 0..(FRAMES - SECOND_FIELD) {
        levels.push(0);
    }
    assert_eq!(levels.len(), FRAMES);
    write_levels(&path, &levels);
    path
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's fields.
fn operation_envs() -> [&'static str; 18] {
    [
        "DISC_LIBRARY_SCENE_CUT",
        "DISC_LIBRARY_SCENE_CUT_ADAPTIVE_WINDOW",
        "DISC_LIBRARY_SCENE_CUT_BITRATE_KBPS",
        "DISC_LIBRARY_SCENE_CUT_BLACK_MIN_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_BLACK_SPREAD",
        "DISC_LIBRARY_SCENE_CUT_BLACK_THRESHOLD",
        "DISC_LIBRARY_SCENE_CUT_BLOCK_CHANGE_PERCENT",
        "DISC_LIBRARY_SCENE_CUT_BLOCK_DELTA",
        "DISC_LIBRARY_SCENE_CUT_BLOCK_SIZE",
        "DISC_LIBRARY_SCENE_CUT_CUT_GAP_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_CUT_MARGIN_PERCENT",
        "DISC_LIBRARY_SCENE_CUT_CUT_MODE",
        "DISC_LIBRARY_SCENE_CUT_FREEZE_MIN_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_FREEZE_THRESHOLD",
        "DISC_LIBRARY_SCENE_CUT_HISTOGRAM_BINS",
        "DISC_LIBRARY_SCENE_CUT_MAX_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_STREAM_COPY",
        "DISC_LIBRARY_SCENE_CUT_WORKERS",
    ]
}

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in operation_envs() {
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

fn scan(data: &Path, request: &Value) -> Value {
    let text = request.to_string();
    cli_ok(data, &["--scene-cut", text.as_str()], &[])
}

fn analyze(data: &Path, source: &Path) -> Value {
    scan(data, &json!({ "action": "analyze", "source": source }))
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key], &[])
}

fn settings_describe(data: &Path) -> Value {
    cli_ok(data, &["--settings-describe"], &[])
}

fn array_of(answer: &Value, key: &str) -> Vec<Value> {
    answer[key]
        .as_array()
        .unwrap_or_else(|| panic!("the answer carries {key}: {answer}"))
        .clone()
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file the served product reads; line index 9 is the MCP door
/// and must be true before --serve will listen.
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
            .set_read_timeout(Some(Duration::from_secs(180)))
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

/// The content of one JSON member of a `tools/call` answer.
fn call_answer(answer: &Value) -> Value {
    let content = answer["content"]
        .as_array()
        .unwrap_or_else(|| panic!("the call answers with content: {answer}"));
    let text = content
        .iter()
        .find_map(|item| item["text"].as_str())
        .unwrap_or_else(|| panic!("the call answers with a text member: {answer}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("the call answer parses: {e}: {text}"))
}

// ---------------------------------------------------------------------------
// The scan itself.
// ---------------------------------------------------------------------------

#[test]
fn the_scan_reports_every_cut_chapter_black_run_and_freeze_run() {
    let scratch = Scratch::new("scan");
    let root = scratch.path();
    let source = three_field_fixture(root);

    let answer = analyze(&root, &source);
    assert_eq!(answer["operation"], json!("scene_cut"));
    assert_eq!(answer["action"], json!("analyze"));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["frame_rate"], json!([FPS, 1]));

    let cuts = array_of(&answer, "cuts");
    assert_eq!(cuts.len(), 2, "two hard cuts: {cuts:?}");
    assert_eq!(cuts[0]["frame"], json!(FIRST_FIELD));
    assert_eq!(cuts[1]["frame"], json!(SECOND_FIELD));
    assert_eq!(cuts[0]["index"], json!(1));
    assert_eq!(cuts[1]["index"], json!(2));
    assert!(
        cuts[0]["histogram_distance"].as_u64().unwrap_or(0) > 0,
        "the cut carries a measured histogram distance: {:?}",
        cuts[0]
    );
    assert!(
        cuts[0]["luma_delta_hundredths"].as_u64().unwrap_or(0) > 0,
        "the cut carries a measured luma change: {:?}",
        cuts[0]
    );

    let chapters = array_of(&answer, "chapters");
    assert_eq!(chapters.len(), 3, "three chapters: {chapters:?}");
    // A chapter reports an inclusive last picture: it ends on the picture
    // before the next cut declares.
    let spans = [
        (0u64, FIRST_FIELD as u64 - 1),
        (FIRST_FIELD as u64, SECOND_FIELD as u64 - 1),
        (SECOND_FIELD as u64, FRAMES as u64 - 1),
    ];
    for (position, chapter) in chapters.iter().enumerate() {
        assert_eq!(chapter["index"], json!(position as u64 + 1));
        assert_eq!(chapter["first_frame"], json!(spans[position].0));
        assert_eq!(chapter["last_frame"], json!(spans[position].1));
    }

    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "the dark field is one black run: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(SECOND_FIELD));
    assert_eq!(black[0]["last_frame"], json!(FRAMES - 1));
    assert_eq!(black[0]["frames"], json!((FRAMES - SECOND_FIELD) as u64));
    assert_eq!(black[0]["index"], json!(1));

    let freeze = array_of(&answer, "freeze_runs");
    assert_eq!(freeze.len(), 3, "three frozen fields: {freeze:?}");
    for (position, run) in freeze.iter().enumerate() {
        assert_eq!(run["index"], json!(position as u64 + 1));
        assert_eq!(run["first_frame"], json!(spans[position].0));
        assert_eq!(run["last_frame"], json!(spans[position].1));
        assert_eq!(
            run["frames"],
            json!(spans[position].1 - spans[position].0 + 1)
        );
    }

    // The clock readings follow the source's own rate.
    assert_eq!(cuts[0]["timecode"], json!("00:00:00:16"));
    assert_eq!(chapters[2]["start_timecode"], json!("00:00:01:07"));
}

#[test]
fn the_export_writes_the_chapters_the_edl_and_both_reports() {
    let scratch = Scratch::new("export");
    let root = scratch.path();
    let source = three_field_fixture(root);
    let out = root.join("out");

    let answer = scan(
        &root,
        &json!({
            "action": "export",
            "source": source,
            "output": out,
        }),
    );
    assert_eq!(answer["action"], json!("export"));
    assert_eq!(answer["output"], json!(out.display().to_string()));
    let exports = array_of(&answer, "exports");
    assert_eq!(exports.len(), 5, "five export files: {exports:?}");
    let names: Vec<&str> = exports
        .iter()
        .map(|file| file["file"].as_str().expect("a file name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "chapters.txt",
            "chapters.xml",
            "chapters.edl",
            "report.csv",
            "report.json"
        ]
    );
    for file in &exports {
        let written = out.join(file["file"].as_str().expect("a file name"));
        let bytes = fs::metadata(&written).expect("the exported file exists");
        assert_eq!(
            bytes.len() as u64,
            file["bytes"].as_u64().expect("a byte count"),
            "{} carries the reported size",
            written.display()
        );
    }

    let chapters = fs::read_to_string(out.join("chapters.txt")).expect("chapters.txt reads back");
    let lines: Vec<&str> = chapters.lines().collect();
    assert_eq!(lines[0], "number\tlabel\tstart_timecode\tend_timecode");
    assert_eq!(lines.len(), 4, "one line per chapter: {chapters}");
    assert!(lines[1].starts_with("1\tScene 1\t00:00:00:00\t"));
    assert!(lines[3].starts_with("3\tScene 3\t00:00:01:07\t"));

    let xml = fs::read_to_string(out.join("chapters.xml")).expect("chapters.xml reads back");
    assert!(
        xml.starts_with("<?xml"),
        "the chapter list is an XML document"
    );
    assert!(
        xml.contains("<Chapters>"),
        "the document carries its chapters"
    );
    assert_eq!(
        xml.matches("<ChapterAtom>").count(),
        3,
        "three chapters in the XML"
    );
    assert_eq!(
        xml.matches("<ChapterString>Scene ").count(),
        3,
        "every chapter carries its label"
    );
    assert!(xml.trim_end().ends_with("</Chapters>"));

    let edl = fs::read_to_string(out.join("chapters.edl")).expect("chapters.edl reads back");
    assert!(
        edl.contains("TITLE: three_field"),
        "the EDL carries a title: {edl}"
    );
    assert!(
        edl.contains("FCM: NON-DROP FRAME"),
        "the EDL states its clock"
    );
    let events = edl
        .lines()
        .filter(|line| {
            line.trim_start()
                .chars()
                .next()
                .is_some_and(|character| character.is_ascii_digit())
        })
        .count();
    assert_eq!(events, 3, "three EDL events: {edl}");
    assert_eq!(edl.matches("* FROM CLIP NAME: three_field").count(), 3);

    let csv = fs::read_to_string(out.join("report.csv")).expect("report.csv reads back");
    let csv_lines: Vec<&str> = csv.lines().collect();
    assert!(csv_lines[0].starts_with("kind,index,first_frame"));
    // Two cuts, three chapters, one black run and three freeze runs.
    assert_eq!(
        csv_lines.len(),
        10,
        "one report line per measurement: {csv}"
    );
    assert_eq!(
        csv_lines
            .iter()
            .filter(|line| line.starts_with("cut,"))
            .count(),
        2
    );
    assert_eq!(
        csv_lines
            .iter()
            .filter(|line| line.starts_with("chapter,"))
            .count(),
        3
    );
    assert_eq!(
        csv_lines
            .iter()
            .filter(|line| line.starts_with("black,"))
            .count(),
        1
    );
    assert_eq!(
        csv_lines
            .iter()
            .filter(|line| line.starts_with("freeze,"))
            .count(),
        3
    );

    let report: Value =
        serde_json::from_str(&fs::read_to_string(out.join("report.json")).expect("report.json"))
            .expect("report.json parses");
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(array_of(&report, "cuts").len(), 2);
    assert_eq!(array_of(&report, "chapters").len(), 3);
    assert_eq!(array_of(&report, "black_runs").len(), 1);
    assert_eq!(array_of(&report, "freeze_runs").len(), 3);
}

#[test]
fn the_export_refuses_to_replace_without_the_switch() {
    let scratch = Scratch::new("collision");
    let root = scratch.path();
    let source = three_field_fixture(root);
    let out = root.join("out");

    let request = json!({
        "action": "export",
        "source": source,
        "output": out,
    });
    scan(&root, &request);
    let refused = cli_fails(&root, &["--scene-cut", request.to_string().as_str()], &[]);
    assert!(
        refused.contains("already exists") && refused.contains("overwrite"),
        "the refusal names the occupied file and the switch: {refused}"
    );
    assert_eq!(
        fs::read_dir(&out).expect("the folder lists").count(),
        5,
        "the first export's files are untouched"
    );

    scan(
        &root,
        &json!({
            "action": "export",
            "source": source,
            "output": out,
            "overwrite": true,
        }),
    );
}

#[test]
fn saved_settings_change_what_the_scan_reports() {
    let scratch = Scratch::new("saved");
    let root = scratch.data();
    let source = three_field_fixture(scratch.path());

    // The shipped threshold reads only the dark field.
    let answer = analyze(&root, &source);
    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "one dark field: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(SECOND_FIELD));
    assert_eq!(array_of(&answer, "cuts").len(), 2);

    // A threshold wide enough to read the middle field as dark folds it into
    // the same run: a run never splits at a cut.
    settings_set(&root, r#"scene_cut={"black_threshold":200}"#);
    let answer = analyze(&root, &source);
    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "one folded run: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(FIRST_FIELD));
    assert_eq!(black[0]["last_frame"], json!(FRAMES - 1));

    // A threshold above every field reads the whole picture as dark.
    settings_set(&root, r#"scene_cut={"black_threshold":255}"#);
    let answer = analyze(&root, &source);
    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "the whole picture is dark: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(0));
    assert_eq!(black[0]["last_frame"], json!(FRAMES - 1));

    // A saved gap wide enough to swallow the second cut leaves one break.
    settings_set(&root, r#"scene_cut={"cut_gap_frames":40}"#);
    let answer = analyze(&root, &source);
    assert_eq!(
        array_of(&answer, "cuts").len(),
        1,
        "the wide gap holds: {answer}"
    );

    // Both request fields outrank the saved document.
    let answer = scan(
        &root,
        &json!({
            "action": "analyze",
            "source": source,
            "black_threshold": 4,
            "cut_gap_frames": 0,
        }),
    );
    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "the request threshold wins: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(SECOND_FIELD));
    assert_eq!(array_of(&answer, "cuts").len(), 2, "the request gap wins");
}

#[test]
fn a_dotted_setting_reaches_the_operation() {
    let scratch = Scratch::new("dotted");
    let root = scratch.data();
    let source = three_field_fixture(scratch.path());

    settings_set(&root, "scene_cut.black_threshold=4");
    assert_eq!(
        settings_get(&root, "scene_cut.black_threshold")["value"],
        json!(4)
    );
    let answer = analyze(&root, &source);
    let black = array_of(&answer, "black_runs");
    assert_eq!(black.len(), 1, "the dotted threshold is read: {black:?}");
    assert_eq!(black[0]["first_frame"], json!(SECOND_FIELD));

    // The environment reaches the operation the same way.
    let answer = scan_with_env(
        &root,
        &source,
        &[("DISC_LIBRARY_SCENE_CUT_BLACK_THRESHOLD", "4")],
    );
    assert_eq!(array_of(&answer, "black_runs").len(), 1);

    // A value the detector refuses is refused where it is written.
    let refused = cli_fails(
        &root,
        &["--settings-set", "scene_cut.black_threshold=900"],
        &[],
    );
    assert!(
        refused.contains("black_threshold"),
        "the refusal names the field: {refused}"
    );
}

fn scan_with_env(data: &Path, source: &Path, envs: &[(&str, &str)]) -> Value {
    let request = json!({ "action": "analyze", "source": source });
    cli_ok(data, &["--scene-cut", request.to_string().as_str()], envs)
}

#[test]
fn the_request_contract_is_strict() {
    let scratch = Scratch::new("strict");
    let root = scratch.data();
    let source = three_field_fixture(scratch.path());

    let missing = cli_fails(&root, &["--scene-cut", r#"{"action":"analyze"}"#], &[]);
    assert!(
        missing.contains("source"),
        "a scan without a source is refused: {missing}"
    );

    let unknown = cli_fails(
        &root,
        &[
            "--scene-cut",
            r#"{"action":"analyze","source":"/tmp/x.mp4","colour":1}"#,
        ],
        &[],
    );
    assert!(
        unknown.contains("colour"),
        "an unknown field is refused: {unknown}"
    );

    let bad_action = cli_fails(
        &root,
        &["--scene-cut", r#"{"action":"merge","source":"/tmp/x.mp4"}"#],
        &[],
    );
    assert!(
        bad_action.contains("action"),
        "an unknown action is refused: {bad_action}"
    );

    let missing_output = cli_fails(
        &root,
        &[
            "--scene-cut",
            json!({ "action": "export", "source": source })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        missing_output.contains("output"),
        "an export without a destination is refused: {missing_output}"
    );

    // An analyse request carries no destination, so one is refused too.
    let analyse_with_output = cli_fails(
        &root,
        &[
            "--scene-cut",
            json!({ "action": "analyze", "source": source, "output": root })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        analyse_with_output.contains("output"),
        "an analyse request carries no destination: {analyse_with_output}"
    );
}

#[test]
fn the_destination_refuses_parent_traversal() {
    let scratch = Scratch::new("traversal");
    let root = scratch.path();
    let source = three_field_fixture(root);

    // The path walks out of the scratch folder and back in, so the only
    // thing standing between it and `root/outside` is the traversal guard.
    let escaping = root.join("inside").join("..").join("outside");
    let request = json!({
        "action": "export",
        "source": source,
        "output": escaping,
    })
    .to_string();
    let refused = cli_fails(&root, &["--scene-cut", request.as_str()], &[]);
    assert!(
        refused.contains("traversal"),
        "the refusal names the traversal: {refused}"
    );
    assert!(
        !root.join("outside").exists(),
        "nothing is written at the path the traversal would reach"
    );
    assert!(
        !root.join("inside").exists(),
        "the refused destination leaves no folder behind"
    );
}

#[test]
fn the_settings_surface_lists_and_validates_the_operation() {
    let scratch = Scratch::new("registry");
    let root = scratch.data();

    // The describe answer is one JSON row per setting, and the operation is
    // one of them: a text row carrying the whole default document.
    let described = settings_describe(&root);
    let rows = described
        .as_array()
        .unwrap_or_else(|| panic!("the describe answer is a list of rows: {described}"));
    let row = |key: &str| -> Value {
        rows.iter()
            .find(|item| item["key"].as_str() == Some(key))
            .unwrap_or_else(|| panic!("the setting {key} is registered: {described}"))
            .clone()
    };
    let operation = row("scene_cut");
    let defaults = operation["value"]
        .as_str()
        .or_else(|| operation["default"].as_str())
        .unwrap_or_else(|| panic!("the operation carries a default document: {operation}"));
    let parsed: Value = serde_json::from_str(defaults).expect("the default document parses");
    assert_eq!(parsed["histogram_bins"], json!(64));
    assert_eq!(parsed["black_threshold"], json!(16));
    assert_eq!(parsed["workers"], json!(0));

    // Every knob the detector reads is a setting of its own, held at the
    // value the detector ships with.
    for (key, value) in [
        ("scene_cut.adaptive_window", json!(96)),
        ("scene_cut.bitrate_kbps", json!(4000)),
        ("scene_cut.black_min_frames", json!(1)),
        ("scene_cut.black_spread", json!(8)),
        ("scene_cut.black_threshold", json!(16)),
        ("scene_cut.block_change_percent", json!(35)),
        ("scene_cut.block_delta", json!(8)),
        ("scene_cut.block_size", json!(16)),
        ("scene_cut.cut_gap_frames", json!(12)),
        ("scene_cut.cut_margin_percent", json!(250)),
        ("scene_cut.cut_mode", json!("segments")),
        ("scene_cut.freeze_min_frames", json!(2)),
        ("scene_cut.freeze_threshold", json!(1)),
        ("scene_cut.histogram_bins", json!(64)),
        ("scene_cut.max_frames", json!(0)),
        ("scene_cut.stream_copy", json!(true)),
        ("scene_cut.workers", json!(0)),
    ] {
        assert_eq!(
            row(key)["value"],
            value,
            "{key} carries its shipped default"
        );
    }

    settings_set(&root, "scene_cut.histogram_bins=8");
    assert_eq!(
        settings_get(&root, "scene_cut.histogram_bins")["value"],
        json!(8)
    );
    settings_set(&root, "scene_cut.block_change_percent=42");
    assert_eq!(
        settings_get(&root, "scene_cut.block_change_percent")["value"],
        json!(42)
    );
    settings_set(&root, "scene_cut.cut_mode=chaptered");
    assert_eq!(
        settings_get(&root, "scene_cut.cut_mode")["value"],
        json!("chaptered")
    );
    let refused = cli_fails(&root, &["--settings-set", "scene_cut.workers=-1"], &[]);
    assert!(
        refused.contains("workers"),
        "the refusal names the field: {refused}"
    );
    let refused = cli_fails(
        &root,
        &["--settings-set", "scene_cut.histogram_bins=999"],
        &[],
    );
    assert!(
        refused.contains("histogram_bins"),
        "the refusal names the field: {refused}"
    );
    let refused = cli_fails(&root, &["--settings-set", "scene_cut.block_size=1"], &[]);
    assert!(
        refused.contains("block_size"),
        "block_size=1 is refused by settings registry: {refused}"
    );
    let refused = cli_fails(
        &root,
        &["--settings-set", "scene_cut.adaptive_window=1"],
        &[],
    );
    assert!(
        refused.contains("adaptive_window"),
        "adaptive_window=1 is refused by settings registry: {refused}"
    );

    // The whole document is a setting too, and it validates on the write.
    settings_set(&root, r#"scene_cut={"black_threshold":32}"#);
    let saved: Value = serde_json::from_str(
        settings_get(&root, "scene_cut")["value"]
            .as_str()
            .expect("the saved document is text"),
    )
    .expect("the saved document parses");
    assert_eq!(saved["black_threshold"], json!(32));
}

#[test]
fn the_served_surface_advertises_and_runs_the_operation() {
    let scratch = Scratch::new("serve");
    let root = scratch.data();
    let source = three_field_fixture(scratch.path());
    let server = Server::start(&root);

    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("the tool list");
    let tool = tools
        .iter()
        .find(|item| item["name"].as_str() == Some("scene_cut"))
        .unwrap_or_else(|| panic!("the operation is advertised: {listed}"));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"]
        .as_object()
        .expect("the schema lists properties");
    for expected in [
        "action",
        "source",
        "output",
        "overwrite",
        "cut_mode",
        "bitrate_kbps",
        "stream_copy",
        "workers",
        "max_frames",
        "histogram_bins",
        "block_size",
        "block_delta",
        "block_change_percent",
        "adaptive_window",
        "cut_margin_percent",
        "cut_gap_frames",
        "black_threshold",
        "black_spread",
        "black_min_frames",
        "freeze_threshold",
        "freeze_min_frames",
    ] {
        assert!(
            properties.contains_key(expected),
            "the closed schema names {expected}"
        );
    }
    // SC-04: MCP schema bounds match the core validation ranges exactly, with
    // inherent domain bounds preserved and zero artificial ceilings.
    assert_eq!(
        properties["action"]["enum"],
        json!(["analyze", "export", "cut"])
    );
    assert_eq!(properties["block_size"]["minimum"], json!(2));
    assert!(
        properties["block_size"].get("maximum").is_none(),
        "block_size carries no artificial maximum: {}",
        properties["block_size"]
    );
    assert_eq!(properties["adaptive_window"]["minimum"], json!(2));
    assert!(
        properties["adaptive_window"].get("maximum").is_none(),
        "adaptive_window carries no artificial maximum: {}",
        properties["adaptive_window"]
    );
    for uncapped in [
        "workers",
        "max_frames",
        "cut_margin_percent",
        "cut_gap_frames",
        "black_min_frames",
        "freeze_min_frames",
    ] {
        assert_eq!(properties[uncapped]["minimum"], json!(0));
        assert!(
            properties[uncapped].get("maximum").is_none(),
            "{uncapped} carries no artificial maximum: {}",
            properties[uncapped]
        );
    }
    assert_eq!(properties["block_change_percent"]["minimum"], json!(0));
    assert_eq!(properties["block_change_percent"]["maximum"], json!(100));
    assert_eq!(properties["histogram_bins"]["minimum"], json!(4));
    assert_eq!(properties["histogram_bins"]["maximum"], json!(256));
    assert!(
        schema["allOf"].is_array(),
        "action-specific schema constraints are advertised: {schema}"
    );

    let answer = server.call(
        "scene_cut",
        json!({ "input": { "action": "analyze", "source": source } }),
    );
    let report = call_answer(&answer);
    assert_eq!(report["operation"], json!("scene_cut"));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(array_of(&report, "cuts").len(), 2);
    assert_eq!(array_of(&report, "chapters").len(), 3);
    assert_eq!(array_of(&report, "black_runs").len(), 1);
    assert_eq!(array_of(&report, "freeze_runs").len(), 3);

    // SC-04: out-of-range block_size / adaptive_window and output on analyze are refused at the wire contract.
    for invalid in [
        json!({ "action": "analyze", "source": source, "block_size": 1 }),
        json!({ "action": "analyze", "source": source, "adaptive_window": 1 }),
        json!({ "action": "analyze", "source": source, "output": scratch.path().join("nope") }),
        json!({ "action": "analyze", "source": source, "overwrite": true }),
        json!({ "action": "export", "source": source, "output": scratch.path().join("nope"), "cut_mode": "segments" }),
    ] {
        let refused = server.call("scene_cut", invalid.clone());
        assert_eq!(
            refused["isError"],
            json!(true),
            "schema must reject invalid MCP request {invalid}: {refused}"
        );
    }

    // SC-01 over MCP: cut real segments via tools/call.
    let mcp_cut_dir = scratch.path().join("mcp-segments");
    let cut_reply = server.call(
        "scene_cut",
        json!({ "action": "cut", "source": source, "output": mcp_cut_dir, "cut_mode": "segments" }),
    );
    assert_eq!(
        cut_reply["isError"],
        json!(false),
        "MCP cut succeeds: {cut_reply}"
    );
    let cut_report = call_answer(&cut_reply);
    assert_eq!(array_of(&cut_report, "segments").len(), 3);
    assert!(mcp_cut_dir.join("scene_001.mp4").is_file());
    assert!(mcp_cut_dir.join("scene_002.mp4").is_file());
    assert!(mcp_cut_dir.join("scene_003.mp4").is_file());

    // The same operation over the wire with an unknown field is refused.
    let refused = server.call(
        "scene_cut",
        json!({ "input": { "action": "analyze", "source": source, "colour": 1 } }),
    );
    let text = refused.to_string();
    assert!(
        text.contains("colour") || text.contains("Unknown"),
        "the served refusal names the field: {text}"
    );
}

// ---------------------------------------------------------------------------
// SC-01: Real media cutting (segments + chaptered, stream-copy + re-encode,
// audio preservation, and playback-only metadata hygiene).
// ---------------------------------------------------------------------------

/// Builds an H.264 + AAC MP4 fixture with 3 scenes and a continuous tone audio
/// track so cutting verifies both video splitting and audio preservation.
fn three_field_av_fixture(root: &Path, keyframe_interval: u32) -> PathBuf {
    let path = root.join(format!("three_field_av_gop{keyframe_interval}.mp4"));
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 2_000);
    config.rate_control = RateControlMode::Cqp { qp: 4 };
    config.keyframe_interval = keyframe_interval;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("the av fixture is created");
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48_000, 2, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for index in 0..FRAMES {
        let level: u8 = if index < FIRST_FIELD {
            220
        } else if index < SECOND_FIELD {
            128
        } else {
            16
        };
        let luma = vec![level; WIDTH * HEIGHT];
        let force_key = (index as u32) % keyframe_interval == 0;
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            force_key,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("video sample written");
        }
    }
    // 48 frames at 25 fps = 1.92 seconds -> 92160 stereo samples (90 AAC frames of 1024).
    let total_audio_frames = ((FRAMES * 48_000) / FPS as usize).div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(total_audio_frames * 2);
    for n in 0..total_audio_frames {
        let s =
            ((2.0 * std::f32::consts::PI * 440.0 * (n as f32) / 48_000.0).sin() * 8192.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for encoded in aac.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample(audio_id, &encoded.data)
            .expect("audio sample written");
    }
    writer.finish().expect("av fixture finished");
    path
}

fn assert_clean_mp4_metadata(path: &Path) {
    let bytes = fs::read(path).expect("output mp4 reads");
    assert!(bytes.len() > 64, "output mp4 is non-empty");
    assert_eq!(&bytes[4..8], b"ftyp", "output starts with ftyp box");
    for forbidden in [
        b"Lavf".as_slice(),
        b"Lavc".as_slice(),
        b"x264".as_slice(),
        b"ffmpeg".as_slice(),
        b"disc-library".as_slice(),
        b"\xa9too".as_slice(),
        b"\xa9xyz".as_slice(),
        b"c2pa".as_slice(),
    ] {
        assert!(
            !bytes.windows(forbidden.len()).any(|w| w == forbidden),
            "output {} must not contain metadata/watermark token {:?}",
            path.display(),
            String::from_utf8_lossy(forbidden)
        );
    }
}

#[test]
fn the_cut_action_splits_real_segments_and_strips_non_playback_metadata() {
    let scratch = Scratch::new("cut-segments");
    let root = scratch.path();
    let data = scratch.data();
    // 1. Keyframe-aligned source -> fast lossless stream_copy segments.
    let aligned_source = three_field_fixture(root);
    let copy_dir = root.join("segments_copy");
    let answer = scan(
        &data,
        &json!({
            "action": "cut",
            "source": aligned_source,
            "output": copy_dir,
            "cut_mode": "segments",
            "stream_copy": true,
        }),
    );
    assert_eq!(answer["action"], json!("cut"));
    let segments = array_of(&answer, "segments");
    assert_eq!(segments.len(), 3, "three cut segments: {segments:?}");
    let expected_luma = [235u8, 128u8, 0u8];
    for (idx, seg) in segments.iter().enumerate() {
        assert_eq!(seg["method"], json!("stream_copy"));
        assert_eq!(seg["frames"], json!(16));
        let seg_path = PathBuf::from(seg["path"].as_str().expect("segment path"));
        assert!(seg_path.is_file(), "segment exists: {}", seg_path.display());
        assert_clean_mp4_metadata(&seg_path);
        let tracks = mp4::read_tracks(&seg_path).expect("segment MP4 parses");
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .expect("segment has video");
        assert_eq!(video.sizes.len(), 16, "segment {idx} holds exact 16 frames");
        let mut f = fs::File::open(&seg_path).unwrap();
        let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
        let sample = mp4::read_sample(&mut f, video, 0).unwrap();
        let frame = dec.decode_avcc_sample(&sample).unwrap();
        let mean = frame.y.iter().map(|&p| u64::from(p)).sum::<u64>() / frame.y.len() as u64;
        assert!(
            mean.abs_diff(u64::from(expected_luma[idx])) <= 4,
            "segment {idx} mean luma {mean} matches scene level {}",
            expected_luma[idx]
        );
    }

    // Overwrite refusal on cut.
    let refused = cli_fails(
        &data,
        &[
            "--scene-cut",
            json!({ "action": "cut", "source": aligned_source, "output": copy_dir })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(refused.contains("already exists") && refused.contains("overwrite"));

    // Parent traversal refusal on cut.
    let escaping = root.join("sub").join("..").join("escape_cut");
    let refused = cli_fails(
        &data,
        &[
            "--scene-cut",
            json!({ "action": "cut", "source": aligned_source, "output": escaping })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(refused.contains("traversal"));

    // 2. Non-keyframe cuts + audio track -> frame-accurate re-encode with audio preserved.
    let av_source = three_field_av_fixture(root, 24);
    let reencode_dir = root.join("segments_reencode");
    let re_answer = scan(
        &data,
        &json!({
            "action": "cut",
            "source": av_source,
            "output": reencode_dir,
            "cut_mode": "segments",
            "stream_copy": false,
            "bitrate_kbps": 1500,
        }),
    );
    let re_segments = array_of(&re_answer, "segments");
    assert_eq!(
        re_segments.len(),
        3,
        "three re-encoded segments: {re_segments:?}"
    );
    for (idx, seg) in re_segments.iter().enumerate() {
        assert_eq!(seg["method"], json!("reencode"));
        assert_eq!(seg["frames"], json!(16));
        let seg_path = PathBuf::from(seg["path"].as_str().expect("segment path"));
        assert_clean_mp4_metadata(&seg_path);
        let tracks = mp4::read_tracks(&seg_path).expect("re-encoded segment MP4 parses");
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .expect("segment has video");
        let audio = tracks
            .iter()
            .find(|t| &t.handler == b"soun")
            .expect("segment preserves audio");
        assert_eq!(
            video.sizes.len(),
            16,
            "re-encoded segment {idx} holds exact 16 frames"
        );
        assert!(
            !audio.sizes.is_empty(),
            "re-encoded segment {idx} carries audio samples"
        );
    }
}

#[test]
fn the_cut_action_writes_chaptered_mp4_with_chpl_markers() {
    let scratch = Scratch::new("cut-chaptered");
    let root = scratch.path();
    let data = scratch.data();
    let source = three_field_fixture(root);
    let out_file = root.join("scenes_chaptered.mp4");

    let answer = scan(
        &data,
        &json!({
            "action": "cut",
            "source": source,
            "output": out_file,
            "cut_mode": "chaptered",
            "stream_copy": true,
        }),
    );
    let segments = array_of(&answer, "segments");
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0]["frames"], json!(FRAMES));
    assert!(out_file.is_file());
    assert_clean_mp4_metadata(&out_file);
    let bytes = fs::read(&out_file).unwrap();
    assert!(
        bytes.windows(4).any(|w| w == b"chpl"),
        "chaptered MP4 embeds a Nero chpl chapter box"
    );
    assert!(
        bytes.windows(7).any(|w| w == b"Scene 1")
            && bytes.windows(7).any(|w| w == b"Scene 2")
            && bytes.windows(7).any(|w| w == b"Scene 3"),
        "chaptered MP4 carries all three scene labels"
    );
    let tracks = mp4::read_tracks(&out_file).expect("chaptered MP4 parses");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("chaptered MP4 has video");
    assert_eq!(video.sizes.len(), FRAMES);
}

// ---------------------------------------------------------------------------
// SC-05: Spatial block_change_percent rejects localized motion / flicker
// false positives while detecting genuine scene cuts.
// ---------------------------------------------------------------------------

#[test]
fn spatial_block_change_rejects_local_motion_and_detects_real_cuts() {
    let scratch = Scratch::new("spatial-motion");
    let root = scratch.path();
    let data = scratch.data();
    let w = 160usize;
    let h = 128usize;
    let total_frames = 90usize;
    let path = root.join("local_motion_two_cuts.mp4");

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(w, h, FPS, 3_000);
    config.rate_control = RateControlMode::Cqp { qp: 4 };
    config.keyframe_interval = 15;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer = Mp4Writer::create(&path, w as u32, h as u32, FPS, &MediaTags::default(), &[])
        .expect("motion fixture created");
    writer.set_video_config(encoder.avcc_record());
    let chroma = vec![128u8; (w / 2) * (h / 2)];

    for idx in 0..total_frames {
        let mut luma = vec![0u8; w * h];
        if idx < 30 {
            // Scene 1: calm gradient background with a bright 16x16 moving object
            // that suddenly pops in and moves on frame 15 (~1-3% of blocks changed,
            // never a scene cut!).
            for y in 0..h {
                for x in 0..w {
                    luma[y * w + x] = (40 + (x / 4) as u8).min(100);
                }
            }
            if idx >= 15 {
                let bx = ((idx - 15) * 8) % (w - 16);
                let by = 48;
                for y in by..by + 16 {
                    for x in bx..bx + 16 {
                        luma[y * w + x] = 235;
                    }
                }
            }
        } else if idx < 60 {
            // Scene 2: completely different bright vertical stripe texture with a
            // small moving dark square (~2% of blocks changed).
            for y in 0..h {
                for x in 0..w {
                    luma[y * w + x] = if (x / 16) % 2 == 0 { 205 } else { 170 };
                }
            }
            if idx >= 45 {
                let bx = ((idx - 45) * 6) % (w - 16);
                for y in 16..32 {
                    for x in bx..bx + 16 {
                        luma[y * w + x] = 20;
                    }
                }
            }
        } else {
            // Scene 3: dark checkerboard pattern.
            for y in 0..h {
                for x in 0..w {
                    luma[y * w + x] = if ((x / 16) + (y / 16)) % 2 == 0 {
                        32
                    } else {
                        88
                    };
                }
            }
        }
        let force_key = idx % 15 == 0;
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (idx as u64) * frame_us,
            force_key,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("sample written");
        }
    }
    writer.finish().expect("motion fixture finished");

    let answer = analyze(&data, &path);
    let cuts = array_of(&answer, "cuts");
    let cut_frames: Vec<u64> = cuts.iter().map(|c| c["frame"].as_u64().unwrap()).collect();
    assert_eq!(
        cut_frames,
        vec![30, 60],
        "localized moving object must produce 0 false cuts and both real cuts must fire: {cuts:?}"
    );
    for cut in &cuts {
        assert!(
            cut["block_change_percent"].as_u64().unwrap_or(0) >= 35,
            "every declared cut carries >= 35% spatial block change: {cut:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// SC-02: Multicore GOP-parallel decoding produces bit-for-bit identical
// results to single-worker decoding.
// ---------------------------------------------------------------------------

#[test]
fn multicore_gop_parallel_matches_single_worker_exactly() {
    let scratch = Scratch::new("gop-parallel");
    let root = scratch.path();
    let data = scratch.data();
    // Multi-GOP H.264 stream (6 GOPs of 16 frames = 96 frames) with 3 real cuts.
    let path = root.join("multi_gop.mp4");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 2_000);
    config.rate_control = RateControlMode::Cqp { qp: 6 };
    config.keyframe_interval = 16;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for idx in 0..96usize {
        let level: u8 = match idx / 24 {
            0 => 220,
            1 => 140,
            2 => 64,
            _ => 200,
        };
        let luma = vec![level; WIDTH * HEIGHT];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (idx as u64) * frame_us,
            idx % 16 == 0,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .unwrap();
        }
    }
    writer.finish().unwrap();

    let single = scan(
        &data,
        &json!({ "action": "analyze", "source": path, "workers": 1 }),
    );
    let parallel = scan(
        &data,
        &json!({ "action": "analyze", "source": path, "workers": 0 }),
    );
    assert_eq!(single["frames"], json!(96));
    assert_eq!(single["cuts"], parallel["cuts"]);
    assert_eq!(single["chapters"], parallel["chapters"]);
    assert_eq!(single["black_runs"], parallel["black_runs"]);
    assert_eq!(single["freeze_runs"], parallel["freeze_runs"]);
    assert_eq!(array_of(&parallel, "cuts").len(), 3);
}

// ---------------------------------------------------------------------------
// SC-03: Memory budget accounts for scan reservations and keeps YOLO uncapped.
// ---------------------------------------------------------------------------

#[test]
fn scan_memory_budget_enforces_standard_ceiling_and_keeps_yolo_uncapped() {
    let scratch = Scratch::new("budget-yolo");
    let root = scratch.path();
    let data = scratch.data();
    let source = three_field_fixture(root);

    // Configure an intentionally tiny ceiling (1024 bytes) in Standard mode.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=1024");
    let refused = cli_fails(
        &data,
        &[
            "--scene-cut",
            json!({ "action": "analyze", "source": source })
                .to_string()
                .as_str(),
        ],
        &[],
    );
    assert!(
        refused.contains("memory budget") || refused.contains("resident memory"),
        "Standard mode truthfully refuses when scan reservation exceeds ceiling: {refused}"
    );

    // Switch to YOLO mode with the exact same tiny ceiling: YOLO must stay uncapped.
    settings_set(&data, "memory_budget.mode=yolo");
    let ok = analyze(&data, &source);
    assert_eq!(ok["frames"], json!(FRAMES));
    assert_eq!(array_of(&ok, "cuts").len(), 2);
}

// ---------------------------------------------------------------------------
// SC-07: Non-H.264 MP4 video codecs (ProRes, v210, P016, b64a) decode and cut.
// ---------------------------------------------------------------------------

#[test]
fn scene_cut_decodes_and_cuts_prores_v210_p016_and_b64a_mp4_sources() {
    let scratch = Scratch::new("mp4-codecs");
    let root = scratch.path();
    let data = scratch.data();

    let levels: Vec<u8> = (0..FRAMES)
        .map(|i| {
            if i < FIRST_FIELD {
                220
            } else if i < SECOND_FIELD {
                120
            } else {
                20
            }
        })
        .collect();

    // 1. Apple ProRes 422 HQ (`apch`) in MOV/MP4.
    let prores_path = root.join("prores_scenes.mov");
    {
        let mut enc = ProResEncoder::new(WIDTH, HEIGHT, ProResProfile::Hq).with_fps((FPS, 1));
        let mut writer = Mp4Writer::create(
            &prores_path,
            WIDTH as u32,
            HEIGHT as u32,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"apch", [0; 4], Vec::new());
        let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
        for &lv in &levels {
            let y = vec![lv; WIDTH * HEIGHT];
            let frame = enc.encode_yuv420p(&y, &chroma, &chroma);
            writer.write_video_sample(&frame, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let prores_report = analyze(&data, &prores_path);
    assert_eq!(prores_report["frames"], json!(FRAMES));
    let prores_cuts: Vec<u64> = array_of(&prores_report, "cuts")
        .iter()
        .map(|c| c["frame"].as_u64().unwrap())
        .collect();
    assert_eq!(prores_cuts, vec![FIRST_FIELD as u64, SECOND_FIELD as u64]);

    // Also cut real playable MP4 segments directly from the ProRes source!
    let prores_cut_dir = root.join("prores_cut_out");
    let prores_cut = scan(
        &data,
        &json!({
            "action": "cut",
            "source": prores_path,
            "output": prores_cut_dir,
            "cut_mode": "segments",
        }),
    );
    assert_eq!(array_of(&prores_cut, "segments").len(), 3);
    assert!(prores_cut_dir.join("scene_001.mp4").is_file());
    assert!(prores_cut_dir.join("scene_003.mp4").is_file());

    // 2. Uncompressed 16-bit planar YUV 4:2:0 (`P016`) in MP4.
    let p016_path = root.join("p016_scenes.mp4");
    {
        let mut writer = Mp4Writer::create(
            &p016_path,
            WIDTH as u32,
            HEIGHT as u32,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"P016", [0; 4], Vec::new());
        let cw = WIDTH / 2;
        let ch = HEIGHT / 2;
        for &lv in &levels {
            let y16 = u16::from(lv) << 8;
            let mut sample = Vec::with_capacity((WIDTH * HEIGHT + 2 * cw * ch) * 2);
            for _ in 0..(WIDTH * HEIGHT) {
                sample.extend_from_slice(&y16.to_le_bytes());
            }
            for _ in 0..(2 * cw * ch) {
                sample.extend_from_slice(&32768u16.to_le_bytes());
            }
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let p016_report = analyze(&data, &p016_path);
    assert_eq!(p016_report["frames"], json!(FRAMES));
    assert_eq!(array_of(&p016_report, "cuts").len(), 2);

    // 3. Uncompressed 16-bit ARGB (`b64a`) in MOV/MP4.
    let b64a_path = root.join("b64a_scenes.mov");
    {
        let mut writer = Mp4Writer::create(
            &b64a_path,
            WIDTH as u32,
            HEIGHT as u32,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for &lv in &levels {
            let c16 = u16::from(lv) << 8;
            let mut sample = Vec::with_capacity(WIDTH * HEIGHT * 8);
            for _ in 0..(WIDTH * HEIGHT) {
                sample.extend_from_slice(&65535u16.to_be_bytes());
                sample.extend_from_slice(&c16.to_be_bytes());
                sample.extend_from_slice(&c16.to_be_bytes());
                sample.extend_from_slice(&c16.to_be_bytes());
            }
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let b64a_report = analyze(&data, &b64a_path);
    assert_eq!(b64a_report["frames"], json!(FRAMES));
    assert_eq!(array_of(&b64a_report, "cuts").len(), 2);

    // 4. QuickTime 10-bit 4:2:2 (`v210`) in MOV/MP4.
    let v210_path = root.join("v210_scenes.mov");
    {
        let mut writer = Mp4Writer::create(
            &v210_path,
            WIDTH as u32,
            HEIGHT as u32,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"v210", [0; 4], Vec::new());
        let row_bytes = WIDTH.div_ceil(48) * 128;
        let groups = WIDTH.div_ceil(6);
        for &lv in &levels {
            let y10 = u32::from(lv) << 2;
            let cb10 = 512u32;
            let cr10 = 512u32;
            let mut sample = vec![0u8; row_bytes * HEIGHT];
            let w0 = cb10 | (y10 << 10) | (cr10 << 20);
            let w1 = y10 | (cb10 << 10) | (y10 << 20);
            let w2 = cr10 | (y10 << 10) | (cb10 << 20);
            let w3 = y10 | (cr10 << 10) | (y10 << 20);
            for row in 0..HEIGHT {
                let dst = &mut sample[row * row_bytes..(row + 1) * row_bytes];
                for g in 0..groups {
                    let off = g * 16;
                    dst[off..off + 4].copy_from_slice(&w0.to_le_bytes());
                    dst[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
                    dst[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
                    dst[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());
                }
            }
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let v210_report = analyze(&data, &v210_path);
    assert_eq!(v210_report["frames"], json!(FRAMES));
    assert_eq!(array_of(&v210_report, "cuts").len(), 2);
}

// ---------------------------------------------------------------------------
// Regression tests for single-worker completeness, streaming re-encode memory
// budgeting, and removal of artificial hard ceilings.
// ---------------------------------------------------------------------------

#[test]
fn single_worker_scans_full_multi_chunk_intra_mp4_and_multi_gop_matroska() {
    let scratch = Scratch::new("single-worker-all-paths");
    let root = scratch.path();
    let data = scratch.data();

    // 1. Intra-only ProRes MOV spanning 60 frames (3 chunks > INTRA_CHUNK_FRAMES=24).
    let prores_frames = 60usize;
    let prores_path = root.join("prores_60f.mov");
    {
        let mut enc = ProResEncoder::new(WIDTH, HEIGHT, ProResProfile::Hq).with_fps((FPS, 1));
        let mut writer = Mp4Writer::create(
            &prores_path,
            WIDTH as u32,
            HEIGHT as u32,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"apch", [0; 4], Vec::new());
        let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
        for idx in 0..prores_frames {
            let lv: u8 = match idx / 20 {
                0 => 220,
                1 => 120,
                _ => 24,
            };
            let y = vec![lv; WIDTH * HEIGHT];
            let sample = enc.encode_yuv420p(&y, &chroma, &chroma);
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
    }
    let prores_single = scan(
        &data,
        &json!({ "action": "analyze", "source": prores_path, "workers": 1 }),
    );
    let prores_parallel = scan(
        &data,
        &json!({ "action": "analyze", "source": prores_path, "workers": 0 }),
    );
    assert_eq!(prores_single["frames"], json!(prores_frames));
    assert_eq!(prores_single["cuts"], prores_parallel["cuts"]);
    assert_eq!(prores_single["chapters"], prores_parallel["chapters"]);
    assert_eq!(array_of(&prores_single, "cuts").len(), 2);

    // 2. Multi-GOP Matroska (.mkv) H.264 stream (64 frames = 4 GOPs of 16 frames).
    let mkv_frames = 64usize;
    let mkv_path = root.join("multi_gop_64f.mkv");
    {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 2_000);
        config.rate_control = RateControlMode::Cqp { qp: 6 };
        config.keyframe_interval = 16;
        config.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(config);
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: encoder.avcc_record(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: WIDTH as u32,
                height: HEIGHT as u32,
                default_duration_ns: 40_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        };
        let mut writer = MkvWriter::create(&mkv_path, "", &[track]).unwrap();
        let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
        let frame_us = 1_000_000 / u64::from(FPS);
        for idx in 0..mkv_frames {
            let lv: u8 = match idx / 16 {
                0 => 220,
                1 => 140,
                2 => 48,
                _ => 200,
            };
            let luma = vec![lv; WIDTH * HEIGHT];
            let mut batch = encoder.encode_picture(
                &topology,
                &luma,
                &chroma,
                &chroma,
                (idx as u64) * frame_us,
                idx % 16 == 0,
            );
            batch.append(&mut encoder.flush_pictures(&topology));
            for (coded, _) in &batch {
                writer
                    .write_block(1, coded.pts_us / 1000, coded.keyframe, &coded.avcc_sample)
                    .unwrap();
            }
        }
        writer
            .finish(Some((mkv_frames as u64) * 1000 / u64::from(FPS)))
            .unwrap();
    }
    let mkv_single = scan(
        &data,
        &json!({ "action": "analyze", "source": mkv_path, "workers": 1 }),
    );
    let mkv_parallel = scan(
        &data,
        &json!({ "action": "analyze", "source": mkv_path, "workers": 0 }),
    );
    assert_eq!(mkv_single["frames"], json!(mkv_frames));
    assert_eq!(mkv_single["cuts"], mkv_parallel["cuts"]);
    assert_eq!(mkv_single["chapters"], mkv_parallel["chapters"]);
    assert_eq!(array_of(&mkv_single, "cuts").len(), 3);

    // Also verify streaming re-encode cutting on the Matroska source.
    let mkv_cut_dir = root.join("mkv_cut_segments");
    let mkv_cut = scan(
        &data,
        &json!({
            "action": "cut",
            "source": mkv_path,
            "output": mkv_cut_dir,
            "cut_mode": "segments",
            "stream_copy": false,
        }),
    );
    let segs = array_of(&mkv_cut, "segments");
    assert_eq!(segs.len(), 4);
    let total_cut_frames: u64 = segs.iter().map(|s| s["frames"].as_u64().unwrap()).sum();
    assert_eq!(total_cut_frames, mkv_frames as u64);
}

#[test]
fn reencode_cut_streams_within_tight_memory_budget_and_keeps_yolo_uncapped() {
    let scratch = Scratch::new("cut-budget-streaming");
    let root = scratch.path();
    let data = scratch.data();

    // Build a 160x128, 120-frame H.264 + AAC MP4 with 3 scenes (cuts at 40 and 80)
    // and GOP=30 so cuts are non-keyframe-aligned, exercising streaming re-encode.
    // Full-clip RGB24 materialization would need 120 * 160 * 128 * 3 = 7,372,800 bytes (~7.0 MiB).
    let w = 160usize;
    let h = 128usize;
    let total_frames = 120usize;
    let source = root.join("long_120f_av.mp4");
    {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut config = H264EncoderConfig::new(w, h, FPS, 1_500);
        config.rate_control = RateControlMode::Cqp { qp: 10 };
        config.keyframe_interval = 30;
        config.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(config);
        let frame_us = 1_000_000 / u64::from(FPS);
        let mut writer =
            Mp4Writer::create(&source, w as u32, h as u32, FPS, &MediaTags::default(), &[])
                .unwrap();
        writer.set_video_config(encoder.avcc_record());
        let aac = AacEncoder::new(48_000, 2, 128);
        let audio_id = writer.add_audio(AudioTrackSpec::aac(
            "Main",
            *b"eng",
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));
        let chroma = vec![128u8; (w / 2) * (h / 2)];
        for idx in 0..total_frames {
            let lv: u8 = if idx < 40 {
                220
            } else if idx < 80 {
                128
            } else {
                20
            };
            let luma = vec![lv; w * h];
            let mut batch = encoder.encode_picture(
                &topology,
                &luma,
                &chroma,
                &chroma,
                (idx as u64) * frame_us,
                idx % 30 == 0,
            );
            batch.append(&mut encoder.flush_pictures(&topology));
            for (coded, _) in &batch {
                writer
                    .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                    .unwrap();
            }
        }
        let total_audio_frames = ((total_frames * 48_000) / FPS as usize).div_ceil(1024) * 1024;
        let mut pcm = Vec::with_capacity(total_audio_frames * 2);
        for n in 0..total_audio_frames {
            let s = ((2.0 * std::f32::consts::PI * 440.0 * (n as f32) / 48_000.0).sin() * 6000.0)
                as i16;
            pcm.push(s);
            pcm.push(s);
        }
        for encoded in aac.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(audio_id, &encoded.data).unwrap();
        }
        writer.finish().unwrap();
    }

    // 1. Standard mode with 2 MiB ceiling (< 1/3 of full-clip RGB24's 7.37 MiB!).
    // Streaming re-encode keeps peak memory O(1) and succeeds cleanly for both
    // segments and chaptered modes while preserving audio and metadata hygiene.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=2097152");

    let seg_dir = root.join("streamed_segments");
    let seg_report = scan(
        &data,
        &json!({
            "action": "cut",
            "source": source,
            "output": seg_dir,
            "cut_mode": "segments",
            "stream_copy": false,
            "workers": 1,
        }),
    );
    let segs = array_of(&seg_report, "segments");
    assert_eq!(segs.len(), 3, "three streamed re-encode segments: {segs:?}");
    let mut sum_frames = 0u64;
    for seg in &segs {
        assert_eq!(seg["method"], json!("reencode"));
        let seg_frames = seg["frames"].as_u64().unwrap();
        sum_frames += seg_frames;
        let seg_path = PathBuf::from(seg["path"].as_str().unwrap());
        assert_clean_mp4_metadata(&seg_path);
        let tracks = mp4::read_tracks(&seg_path).expect("segment parses");
        let video = tracks.iter().find(|t| t.is_video()).expect("segment video");
        let audio = tracks
            .iter()
            .find(|t| &t.handler == b"soun")
            .expect("segment audio");
        assert_eq!(video.sizes.len() as u64, seg_frames);
        assert!(
            !audio.sizes.is_empty(),
            "streamed re-encode preserves audio"
        );
    }
    assert_eq!(sum_frames, total_frames as u64);

    let chap_file = root.join("streamed_chaptered.mp4");
    let chap_report = scan(
        &data,
        &json!({
            "action": "cut",
            "source": source,
            "output": chap_file,
            "cut_mode": "chaptered",
            "stream_copy": false,
            "workers": 1,
        }),
    );
    assert_eq!(
        array_of(&chap_report, "segments")[0]["method"],
        json!("reencode")
    );
    assert_clean_mp4_metadata(&chap_file);
    let reanalyzed = scan(
        &data,
        &json!({ "action": "analyze", "source": chap_file, "workers": 1 }),
    );
    assert_eq!(reanalyzed["frames"], json!(total_frames));

    // 2. Standard mode with a ceiling large enough for single-worker scan (~125 KB)
    // but smaller than the cut lease (~640 KB): cutting must truthfully refuse
    // against the memory budget and leave zero staging or target files behind.
    settings_set(&data, "memory_budget.ceiling_bytes=250000");
    let ok_scan = scan(
        &data,
        &json!({ "action": "analyze", "source": source, "workers": 1 }),
    );
    assert_eq!(ok_scan["frames"], json!(total_frames));

    let refused_dir = root.join("budget_refused_segments");
    let refused = cli_fails(
        &data,
        &[
            "--scene-cut",
            json!({
                "action": "cut",
                "source": source,
                "output": refused_dir,
                "cut_mode": "segments",
                "stream_copy": false,
                "workers": 1,
            })
            .to_string()
            .as_str(),
        ],
        &[],
    );
    assert!(
        refused.contains("memory budget") || refused.contains("resident memory"),
        "Standard mode must refuse re-encode cut when lease exceeds ceiling: {refused}"
    );
    let remaining_files = fs::read_dir(&refused_dir).map(|it| it.count()).unwrap_or(0);
    assert_eq!(
        remaining_files, 0,
        "refused cut must leave zero partial or staging files behind"
    );

    // 3. Switch to YOLO mode with the exact same tiny 250 KB ceiling: YOLO stays uncapped.
    settings_set(&data, "memory_budget.mode=yolo");
    let yolo_dir = root.join("yolo_uncapped_segments");
    let yolo_report = scan(
        &data,
        &json!({
            "action": "cut",
            "source": source,
            "output": yolo_dir,
            "cut_mode": "segments",
            "stream_copy": false,
            "workers": 1,
        }),
    );
    assert_eq!(array_of(&yolo_report, "segments").len(), 3);
}

#[test]
fn runtime_and_persisted_settings_accept_values_above_removed_arbitrary_ceilings() {
    let scratch = Scratch::new("no-artificial-caps");
    let root = scratch.path();
    let data = scratch.data();
    let source = three_field_fixture(root);

    // 1. CLI request accepts values above the previously hard-coded ceilings
    // (block_size > 128, adaptive_window > 4096, run/gap > 1_000_000,
    // cut_margin_percent > 10_000, workers > 4096).
    let report = scan(
        &data,
        &json!({
            "action": "analyze",
            "source": source,
            "block_size": 256,
            "adaptive_window": 10_000,
            "cut_gap_frames": 2_000_000,
            "black_min_frames": 2_000_000,
            "freeze_min_frames": 2_000_000,
            "cut_margin_percent": 25_000,
            "workers": 8_192,
        }),
    );
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["settings"]["block_size"], json!(256));
    assert_eq!(report["settings"]["adaptive_window"], json!(10_000));
    assert_eq!(report["settings"]["cut_gap_frames"], json!(2_000_000));
    assert_eq!(report["settings"]["black_min_frames"], json!(2_000_000));
    assert_eq!(report["settings"]["freeze_min_frames"], json!(2_000_000));
    assert_eq!(report["settings"]["cut_margin_percent"], json!(25_000));
    assert_eq!(report["settings"]["workers"], json!(8_192));

    // 2. Settings registry (dotted & whole JSON) accepts the same values.
    for kv in [
        "scene_cut.block_size=256",
        "scene_cut.adaptive_window=10000",
        "scene_cut.cut_gap_frames=2000000",
        "scene_cut.black_min_frames=2000000",
        "scene_cut.freeze_min_frames=2000000",
        "scene_cut.cut_margin_percent=25000",
        "scene_cut.workers=8192",
    ] {
        settings_set(&data, kv);
    }
    settings_set(
        &data,
        r#"scene_cut={"block_size":512,"adaptive_window":65536,"cut_gap_frames":3000000}"#,
    );

    // 3. MCP server accepts the same values without artificial schema rejection.
    let server = Server::start(&data);
    let reply = server.call(
        "scene_cut",
        json!({
            "action": "analyze",
            "source": source,
            "block_size": 256,
            "adaptive_window": 10_000,
            "cut_gap_frames": 2_000_000,
            "black_min_frames": 2_000_000,
            "freeze_min_frames": 2_000_000,
            "cut_margin_percent": 25_000,
        }),
    );
    assert_eq!(
        reply["isError"],
        json!(false),
        "MCP accepts uncapped settings: {reply}"
    );
    let mcp_report = call_answer(&reply);
    assert_eq!(mcp_report["frames"], json!(FRAMES));

    // 4. Inherent domain bounds remain strictly enforced.
    for invalid in [
        "scene_cut.block_size=1",
        "scene_cut.adaptive_window=1",
        "scene_cut.histogram_bins=257",
        "scene_cut.black_threshold=256",
        "scene_cut.block_change_percent=101",
    ] {
        let _ = cli_fails(&data, &["--settings-set", invalid], &[]);
    }
}

#[test]
fn export_and_cut_preserve_colliding_sentinel_staging_and_backup_files() {
    let scratch = Scratch::new("sentinel-preservation");
    let root = scratch.path();
    let data = scratch.data();
    let source = three_field_fixture(root);

    // 1. Export: place sentinel files at every predictable staging and backup name
    //    previously deleted by write_exports and publish_staged.
    let out = root.join("export-out");
    fs::create_dir_all(&out).expect("export output dir created");
    let export_names = [
        "chapters.txt",
        "chapters.xml",
        "chapters.edl",
        "report.csv",
        "report.json",
    ];
    let mut export_sentinels: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    for name in export_names {
        let staging_sentinel = out.join(format!(".{name}.scene-cut-staging"));
        let staging_bytes = format!("user-staging-sentinel:{name}").into_bytes();
        fs::write(&staging_sentinel, &staging_bytes).expect("staging sentinel written");
        export_sentinels.push((staging_sentinel, staging_bytes));

        let backup_sentinel = out.join(format!(".{name}-backup"));
        let backup_bytes = format!("user-backup-sentinel:{name}").into_bytes();
        fs::write(&backup_sentinel, &backup_bytes).expect("backup sentinel written");
        export_sentinels.push((backup_sentinel, backup_bytes));
    }

    // Fresh export with overwrite=false must succeed and preserve every sentinel.
    scan(
        &data,
        &json!({
            "action": "export",
            "source": source,
            "output": out,
            "overwrite": false,
        }),
    );
    for name in export_names {
        assert!(
            fs::metadata(out.join(name))
                .expect("export file created")
                .len()
                > 0,
            "export file {name} must be non-empty"
        );
    }
    for (path, expected) in &export_sentinels {
        let actual = fs::read(path).unwrap_or_else(|e| {
            panic!("sentinel {} must survive fresh export: {e}", path.display())
        });
        assert_eq!(
            &actual,
            expected,
            "sentinel {} contents must be unchanged after fresh export",
            path.display()
        );
    }
    assert_eq!(
        fs::read_dir(&out).expect("list export out").count(),
        export_names.len() + export_sentinels.len(),
        "no leftover temporary staging or backup files after fresh export"
    );

    // Overwrite export exercises backup creation in publish_staged; every sentinel
    // (including .{target}-backup) must still survive untouched.
    scan(
        &data,
        &json!({
            "action": "export",
            "source": source,
            "output": out,
            "overwrite": true,
        }),
    );
    for name in export_names {
        assert!(
            fs::metadata(out.join(name))
                .expect("overwritten export file exists")
                .len()
                > 0,
            "overwritten export file {name} must be non-empty"
        );
    }
    for (path, expected) in &export_sentinels {
        let actual = fs::read(path).unwrap_or_else(|e| {
            panic!(
                "sentinel {} must survive overwrite export: {e}",
                path.display()
            )
        });
        assert_eq!(
            &actual,
            expected,
            "sentinel {} contents must be unchanged after overwrite export",
            path.display()
        );
    }
    assert_eq!(
        fs::read_dir(&out)
            .expect("list export out after overwrite")
            .count(),
        export_names.len() + export_sentinels.len(),
        "no leftover temporary staging or backup files after overwrite export"
    );

    // 2. Cut: place sentinel files at predictable cut staging and backup names.
    let cut_out = root.join("cut-out");
    fs::create_dir_all(&cut_out).expect("cut output dir created");
    let segment_names = ["scene_001.mp4", "scene_002.mp4", "scene_003.mp4"];
    let mut cut_sentinels: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    for name in segment_names {
        for (label, filename) in [
            ("legacy-cut-staging", format!(".scene-cut-staging-{name}")),
            ("dot-staging", format!(".{name}.scene-cut-staging")),
            ("dot-backup", format!(".{name}-backup")),
        ] {
            let path = cut_out.join(filename);
            let bytes = format!("user-{label}-sentinel:{name}").into_bytes();
            fs::write(&path, &bytes).expect("cut sentinel written");
            cut_sentinels.push((path, bytes));
        }
    }

    for overwrite in [false, true] {
        let cut_report = scan(
            &data,
            &json!({
                "action": "cut",
                "source": source,
                "output": cut_out,
                "cut_mode": "segments",
                "overwrite": overwrite,
            }),
        );
        assert_eq!(array_of(&cut_report, "segments").len(), segment_names.len());
        for name in segment_names {
            assert!(
                fs::metadata(cut_out.join(name))
                    .expect("cut segment exists")
                    .len()
                    > 0,
                "cut segment {name} must be non-empty"
            );
        }
        for (path, expected) in &cut_sentinels {
            let actual = fs::read(path).unwrap_or_else(|e| {
                panic!(
                    "cut sentinel {} must survive cut (overwrite={overwrite}): {e}",
                    path.display()
                )
            });
            assert_eq!(
                &actual,
                expected,
                "cut sentinel {} contents must be unchanged (overwrite={overwrite})",
                path.display()
            );
        }
        assert_eq!(
            fs::read_dir(&cut_out).expect("list cut out").count(),
            segment_names.len() + cut_sentinels.len(),
            "no leftover temporary files after cut (overwrite={overwrite})"
        );
    }
}

#[test]
fn spherical_video_and_scene_cut_coexist_across_cli_settings_mcp_and_widget() {
    use sha2::{Digest, Sha256};

    let scratch = Scratch::new("coexist-spherical");
    let root = scratch.path();
    let data = scratch.data();
    let source = three_field_fixture(root);

    // 1. Operations widget declaration carries both operations and a valid canonical content_digest.
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw_widget = fs::read_to_string(&widget_path).expect("operations.dzv3 reads");
    let widget: Value = serde_json::from_str(&raw_widget).expect("operations.dzv3 parses");
    let controls = widget["controls"]
        .as_object()
        .expect("operations.dzv3 has controls object");
    assert!(
        controls.contains_key("scene_cut"),
        "operations.dzv3 must keep scene_cut"
    );
    assert!(
        controls.contains_key("spherical_video"),
        "operations.dzv3 must keep spherical_video"
    );
    let declared = widget["content_digest"]
        .as_str()
        .expect("operations.dzv3 declares content_digest");
    let mut body = widget.clone();
    body.as_object_mut()
        .expect("widget root is object")
        .remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("widget canonicalizes");
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let computed = format!(
        "sha256:{}",
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match canonical merged document"
    );

    // 2. CLI runs both scene_cut and spherical_video on real encoded media.
    let sc_cli = analyze(&data, &source);
    assert_eq!(sc_cli["operation"], json!("scene_cut"));
    assert_eq!(sc_cli["frames"], json!(FRAMES));

    let sv_req = json!({ "action": "inspect", "source": source }).to_string();
    let sv_cli = cli_ok(&data, &["--spherical-video", sv_req.as_str()], &[]);
    assert_eq!(sv_cli["operation"], json!("spherical_video"));
    assert_eq!(sv_cli["frames"], json!(FRAMES));

    // 3. Settings registry preserves both operation families.
    settings_set(&data, "scene_cut.black_threshold=4");
    assert_eq!(
        settings_get(&data, "scene_cut.black_threshold")["value"],
        json!(4)
    );
    settings_set(&data, "spherical_video.projection=half_equirectangular");
    assert_eq!(
        settings_get(&data, "spherical_video.projection")["value"],
        json!("half_equirectangular")
    );

    // 4. Served MCP surface advertises and executes both operations on real media.
    let server = Server::start(&data);
    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("tools array");
    assert!(
        tools
            .iter()
            .any(|t| t["name"].as_str() == Some("scene_cut")),
        "MCP tools/list must advertise scene_cut"
    );
    assert!(
        tools
            .iter()
            .any(|t| t["name"].as_str() == Some("spherical_video")),
        "MCP tools/list must advertise spherical_video"
    );

    let sc_mcp = server.call(
        "scene_cut",
        json!({ "action": "analyze", "source": source }),
    );
    assert_eq!(sc_mcp["isError"], json!(false), "MCP scene_cut: {sc_mcp}");
    assert_eq!(call_answer(&sc_mcp)["frames"], json!(FRAMES));

    let sv_mcp = server.call(
        "spherical_video",
        json!({ "action": "inspect", "source": source }),
    );
    assert_eq!(
        sv_mcp["isError"],
        json!(false),
        "MCP spherical_video: {sv_mcp}"
    );
    assert_eq!(call_answer(&sv_mcp)["frames"], json!(FRAMES));
}
