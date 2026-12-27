//! End-to-end coverage of the scene-cut, black-frame and freeze-frame
//! detector: the compiled binary's command line against fixture pictures
//! this file encodes with the product's own H.264 encoder, the saved and
//! dotted settings merge, the strict request contract, the five export
//! files, and the served MCP surface. Every claim is measured from the
//! shipped binary; no media asset is read from the repository.

use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::mp4::Mp4Writer;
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
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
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
    config.rate_control = RateControlMode::Cqp { qp: 0 };
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer =
        Mp4Writer::create(path, WIDTH as u32, HEIGHT as u32, FPS, &MediaTags::default(), &[])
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
fn operation_envs() -> [&'static str; 14] {
    [
        "DISC_LIBRARY_SCENE_CUT",
        "DISC_LIBRARY_SCENE_CUT_ADAPTIVE_WINDOW",
        "DISC_LIBRARY_SCENE_CUT_BLACK_MIN_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_BLACK_SPREAD",
        "DISC_LIBRARY_SCENE_CUT_BLACK_THRESHOLD",
        "DISC_LIBRARY_SCENE_CUT_BLOCK_DELTA",
        "DISC_LIBRARY_SCENE_CUT_BLOCK_SIZE",
        "DISC_LIBRARY_SCENE_CUT_CUT_GAP_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_CUT_MARGIN_PERCENT",
        "DISC_LIBRARY_SCENE_CUT_FREEZE_MIN_FRAMES",
        "DISC_LIBRARY_SCENE_CUT_FREEZE_THRESHOLD",
        "DISC_LIBRARY_SCENE_CUT_HISTOGRAM_BINS",
        "DISC_LIBRARY_SCENE_CUT_MAX_FRAMES",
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
        let mut child = command(data, &["--serve", &port.to_string()], &[])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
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
            .set_read_timeout(Some(Duration::from_secs(180)))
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
        vec!["chapters.txt", "chapters.xml", "chapters.edl", "report.csv", "report.json"]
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
    assert!(xml.starts_with("<?xml"), "the chapter list is an XML document");
    assert!(xml.contains("<Chapters>"), "the document carries its chapters");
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
    assert!(edl.contains("TITLE: three_field"), "the EDL carries a title: {edl}");
    assert!(edl.contains("FCM: NON-DROP FRAME"), "the EDL states its clock");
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
    assert_eq!(csv_lines.len(), 10, "one report line per measurement: {csv}");
    assert_eq!(csv_lines.iter().filter(|line| line.starts_with("cut,")).count(), 2);
    assert_eq!(
        csv_lines.iter().filter(|line| line.starts_with("chapter,")).count(),
        3
    );
    assert_eq!(
        csv_lines.iter().filter(|line| line.starts_with("black,")).count(),
        1
    );
    assert_eq!(
        csv_lines.iter().filter(|line| line.starts_with("freeze,")).count(),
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
    assert_eq!(array_of(&answer, "cuts").len(), 1, "the wide gap holds: {answer}");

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
    let refused = cli_fails(&root, &["--settings-set", "scene_cut.black_threshold=900"], &[]);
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
        &["--scene-cut", r#"{"action":"analyze","source":"/tmp/x.mp4","colour":1}"#],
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
            json!({ "action": "export", "source": source }).to_string().as_str(),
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
        ("scene_cut.black_min_frames", json!(1)),
        ("scene_cut.black_spread", json!(8)),
        ("scene_cut.black_threshold", json!(16)),
        ("scene_cut.block_delta", json!(8)),
        ("scene_cut.block_size", json!(16)),
        ("scene_cut.cut_gap_frames", json!(12)),
        ("scene_cut.cut_margin_percent", json!(250)),
        ("scene_cut.freeze_min_frames", json!(2)),
        ("scene_cut.freeze_threshold", json!(1)),
        ("scene_cut.histogram_bins", json!(64)),
        ("scene_cut.max_frames", json!(0)),
        ("scene_cut.workers", json!(0)),
    ] {
        assert_eq!(row(key)["value"], value, "{key} carries its shipped default");
    }

    settings_set(&root, "scene_cut.histogram_bins=8");
    assert_eq!(
        settings_get(&root, "scene_cut.histogram_bins")["value"],
        json!(8)
    );
    let refused = cli_fails(&root, &["--settings-set", "scene_cut.workers=-1"], &[]);
    assert!(refused.contains("workers"), "the refusal names the field: {refused}");
    let refused = cli_fails(&root, &["--settings-set", "scene_cut.histogram_bins=999"], &[]);
    assert!(
        refused.contains("histogram_bins"),
        "the refusal names the field: {refused}"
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
    let properties = schema["properties"].as_object().expect("the schema lists properties");
    for expected in [
        "action",
        "source",
        "output",
        "overwrite",
        "workers",
        "max_frames",
        "histogram_bins",
        "block_size",
        "block_delta",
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

    let answer = server.call("scene_cut", json!({ "input": { "action": "analyze", "source": source } }));
    let report = call_answer(&answer);
    assert_eq!(report["operation"], json!("scene_cut"));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(array_of(&report, "cuts").len(), 2);
    assert_eq!(array_of(&report, "chapters").len(), 3);
    assert_eq!(array_of(&report, "black_runs").len(), 1);
    assert_eq!(array_of(&report, "freeze_runs").len(), 3);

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