//! End-to-end ownership of the NLE project interchange export.
//!
//! Every check here drives the shipped binary: the `--nle-export` command
//! line and the `--serve` RPC surface, both of which reach the same operation
//! through the same settings merge. Nothing in this file re-implements the
//! module under test. The one exception is the media behind a reel, which is
//! built with the real media pipeline from the library so the export can be
//! proved to measure a file rather than trust a stated number.
//!
//! The frame arithmetic is checked against the SMPTE rule worked out here,
//! independently of the module: a dropping clock skips two frame numbers at
//! the start of every minute except every tenth minute.

use ac3::{generate_ac3_stream, split_syncframes, Ac3Role};
use compute::ComputeTopology;
use disc_library::media_pipeline::{ac3, compute, h264, mp4, types};
use h264::RealH264Encoder;
use mp4::{AudioTrackSpec, Mp4Writer};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use types::{MediaTags, MemoryPolicy};

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

fn workspace(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    let ordinal = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!("nle-export-{name}-{stamp}-{ordinal}"));
    fs::create_dir_all(&path).expect("the scratch directory is created");
    path
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> Output {
    Command::new(binary())
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the binary runs")
}

fn export(data: &Path, request: &Value) -> Value {
    let args = vec![
        "--nle-export".to_owned(),
        serde_json::to_string(request).expect("the request is JSON"),
    ];
    let output = run_cli(data, &args);
    assert!(
        output.status.success(),
        "the export failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the receipt is JSON")
}

fn refuses(data: &Path, request: &Value) -> String {
    let args = vec![
        "--nle-export".to_owned(),
        serde_json::to_string(request).expect("the request is JSON"),
    ];
    let output = run_cli(data, &args);
    assert!(
        !output.status.success(),
        "the request was accepted: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut server = Self {
            child,
            port,
            key: String::new(),
        };
        let mut address = String::new();
        BufReader::new(
            server
                .child
                .stdout
                .take()
                .expect("the server prints its address"),
        )
        .read_line(&mut address)
        .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        server.key = fs::read_to_string(data.join("server.key")).expect("the server key exists");
        server
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply");
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "the RPC call failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The frame arithmetic, worked out here and nowhere else
// ---------------------------------------------------------------------------

/// The frame index one SMPTE clock reading names.
///
/// A dropping clock skips two frame numbers at the start of every minute
/// except every tenth minute, so the first minute of an hour holds 1798 frame
/// indices rather than 1800. A clock that does not drop skips none.
fn frame_index(rate: &str, hours: u32, minutes: u32, seconds: u32, frames: u32) -> i64 {
    let (frames_per_second, dropping) = match rate {
        "24000/1001" => (24i64, false),
        "30000/1001" => (30i64, true),
        "60000/1001" => (60i64, true),
        _ => (25i64, false),
    };
    let total_minutes = i64::from(hours * 60 + minutes);
    let skipped = if dropping {
        let per_minute = if frames_per_second == 30 { 2 } else { 4 };
        per_minute * (total_minutes - total_minutes / 10)
    } else {
        0
    };
    total_minutes * frames_per_second * 60 - skipped
        + i64::from(seconds) * frames_per_second
        + i64::from(frames)
}

/// The greatest common divisor of two whole numbers.
fn gcd(mut left: i64, mut right: i64) -> i64 {
    while right != 0 {
        let hold = left % right;
        left = right;
        right = hold;
    }
    left.abs().max(1)
}

/// The exact number of seconds one frame count runs, written the way an
/// interchange document writes it: a reduced fraction over the frame duration.
fn seconds_of(frames: i64, rate: &str) -> String {
    let (numerator, denominator) = match rate {
        "24000/1001" => (1001i64, 24000i64),
        "30000/1001" => (1001i64, 30000i64),
        "60000/1001" => (1001i64, 60000i64),
        _ => (1i64, 25i64),
    };
    let whole = frames * numerator;
    let divisor = gcd(whole, denominator);
    let numerator = whole / divisor;
    let denominator = denominator / divisor;
    if denominator == 1 {
        format!("{numerator}s")
    } else {
        format!("{numerator}/{denominator}s")
    }
}

// ---------------------------------------------------------------------------
// The sequence every check cuts
// ---------------------------------------------------------------------------

fn reel(width: u32, height: u32) -> Value {
    json!({
        "width": width,
        "height": height,
        "frame_rate": "30000/1001",
        "duration": "60",
        "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}],
    })
}

fn cut(name: &str, reel: &str, source_in: &str, source_out: &str, record_in: &str) -> Value {
    json!({
        "name": name,
        "reel": reel,
        "video_track": 1,
        "audio_track": 1,
        "channels": [1, 2],
        "source_in": source_in,
        "source_out": source_out,
        "record_in": record_in,
    })
}

fn sequence(clip: Value) -> Value {
    json!({
        "title": "Lane Demo",
        "timebase": "30000/1001",
        "reels": {"A": reel(1920, 1080)},
        "clips": [clip],
    })
}

fn xml_text(document: &Path) -> String {
    fs::read_to_string(document).unwrap_or_else(|e| panic!("{}: {e}", document.display()))
}

/// The value of one attribute of the first element with a name.
fn attribute_of(text: &str, element: &str, attribute: &str) -> Option<String> {
    let open = text.find(&format!("<{element}"))?;
    let tail = &text[open..];
    let end = tail.find('>')?;
    let head = &tail[..end];
    let marker = format!("{attribute}=\"");
    let start = head.find(&marker)? + marker.len();
    let stop = head[start..].find('"')? + start;
    Some(head[start..stop].to_owned())
}

// ---------------------------------------------------------------------------
// The three documents
// ---------------------------------------------------------------------------

#[test]
fn every_format_writes_a_real_document() {
    let work = workspace("documents");
    let data = work.join("data");
    let clip = cut("Open", "A", "00:00:10:00", "00:00:15:00", "00:00:00:00");

    // The edit decision list is a line format: a title, a frame count mode,
    // then one numbered event per cut with its clip name under it.
    let mut request = sequence(clip.clone());
    request["format"] = json!("edl");
    request["output"] = json!(work.join("demo.edl").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["format"], "edl");
    assert_eq!(receipt["validation"], "passed");
    let edl = xml_text(&work.join("demo.edl"));
    assert!(edl.starts_with("TITLE: Lane Demo\n"), "{edl}");
    assert!(edl.contains("FCM: DROP FRAME\n"), "{edl}");
    assert!(
        edl.contains("001  A         AA/V  C  00:00:10;00 00:00:15;00 00:00:00;00 00:00:05;00\n"),
        "{edl}"
    );
    assert!(edl.contains("* FROM CLIP NAME: Open\n"), "{edl}");

    // The XMEML document is an XMEML version 5 sequence whose clip items
    // carry record and source frames and point at the real media.
    let mut request = sequence(clip.clone());
    request["format"] = json!("xmeml");
    request["output"] = json!(work.join("demo.xmeml").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["format"], "xmeml");
    assert_eq!(receipt["validation"], "passed");
    let xmeml = xml_text(&work.join("demo.xmeml"));
    assert!(xmeml.contains("<xmeml version=\"5\">"), "{xmeml}");
    assert!(xmeml.contains("<name>Lane Demo</name>"), "{xmeml}");
    assert!(xmeml.contains("<name>Open</name>"), "{xmeml}");
    assert!(xmeml.contains("<timebase>30</timebase>"));
    assert!(xmeml.contains("<ntsc>TRUE</ntsc>"));
    assert!(xmeml.contains("<displayformat>DF</displayformat>"));
    assert!(xmeml.contains("<pathurl>file://A.mp4</pathurl>"), "{xmeml}");
    assert!(xmeml.contains("<clipitem id=\"clipitem-1\">"), "{xmeml}");
    assert!(xmeml.contains("<clipitem id=\"clipitem-2\">"), "{xmeml}");
    // One cut that carries picture and sound is one clip item on each track,
    // and the sound one names the channels it uses.
    assert!(xmeml.contains("<channelgroup>"), "{xmeml}");
    assert!(xmeml.contains("<name>1,2</name>"), "{xmeml}");

    // The project document is FCPXML 1.11 with a resource per reel and one
    // story element per cut.
    let mut request = sequence(clip);
    request["format"] = json!("fcpxml");
    request["output"] = json!(work.join("demo.fcpxml").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["format"], "fcpxml");
    assert_eq!(receipt["validation"], "passed");
    let fcpxml = xml_text(&work.join("demo.fcpxml"));
    assert!(fcpxml.contains("<fcpxml version=\"1.11\">"), "{fcpxml}");
    assert!(fcpxml.contains("<format id=\"r1\""), "{fcpxml}");
    assert!(fcpxml.contains("<asset id=\"a1\" name=\"A\""), "{fcpxml}");
    assert_eq!(
        attribute_of(&fcpxml, "asset", "duration").as_deref(),
        Some("60s")
    );
    assert!(fcpxml.contains("<asset-clip ref=\"a1\""), "{fcpxml}");
    assert!(fcpxml.contains("<spine>"), "{fcpxml}");
}

#[test]
fn the_command_line_and_the_served_surface_agree() {
    let work = workspace("parity");
    let data = work.join("data");
    let request = sequence(cut(
        "Open",
        "A",
        "00:00:10:00",
        "00:00:15:00",
        "00:00:00:00",
    ));

    let mut via_cli = request.clone();
    via_cli["format"] = json!("fcpxml");
    via_cli["output"] = json!(work.join("cli.fcpxml").display().to_string());
    let cli_receipt = export(&data, &via_cli);

    let server_data = work.join("serve");
    let server = Serve::start(&server_data);
    let mut via_rpc = request.clone();
    via_rpc["format"] = json!("fcpxml");
    via_rpc["output"] = json!(work.join("rpc.fcpxml").display().to_string());
    let rpc_receipt = server.structured("nle_export", via_rpc);

    // The two surfaces produce the same document and the same receipt.
    assert_eq!(
        fs::read(work.join("cli.fcpxml")).expect("the CLI wrote it"),
        fs::read(work.join("rpc.fcpxml")).expect("the RPC wrote it")
    );
    assert_eq!(cli_receipt["format"], rpc_receipt["format"]);
    assert_eq!(cli_receipt["bytes"], rpc_receipt["bytes"]);
    assert_eq!(cli_receipt["clips"], rpc_receipt["clips"]);
    assert_eq!(cli_receipt["timecode"], rpc_receipt["timecode"]);
    assert_eq!(cli_receipt["validation"], "passed");

    // The served surface answers the other sub-actions too.
    let formats = server.structured("nle_export", json!({"action": "formats"}));
    let listed = formats["formats"]
        .as_array()
        .expect("the formats are listed");
    assert_eq!(listed.len(), 3);
    let names: Vec<&str> = listed
        .iter()
        .map(|entry| entry["format"].as_str().expect("a format name"))
        .collect();
    assert_eq!(names, ["edl", "xmeml", "fcpxml"]);

    let status = server.structured("nle_export", json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["timebase"], "30000/1001");
    assert_eq!(status["drop_frame"], true);

    let connection = work.join("connection");
    fs::write(
        &connection,
        format!("127.0.0.1:{}\n{}", server.port, server.key),
    )
    .unwrap();
    let remote = run_cli(
        &data,
        &[
            "--studio".into(),
            connection.display().to_string(),
            "nle_export".into(),
            json!({"action":"status"}).to_string(),
        ],
    );
    assert!(
        remote.status.success(),
        "{}",
        String::from_utf8_lossy(&remote.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&remote.stdout).unwrap(),
        status
    );
}

#[test]
fn positional_actions_validate_preferences_and_protect_existing_projects() {
    let work = workspace("actions");
    let data = work.join("data");
    let run = |args: &[&str]| {
        run_cli(
            &data,
            &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )
    };
    for config in [
        "nle_export.timebase=0/0",
        "nle_export.timebase=123",
        "nle_export.timebase=18446744073709551615",
        r#"nle_export={"output":"wrong.edl"}"#,
        r#"nle_export={"clips":[]}"#,
        r#"nle_export={"pretty_print":"true"}"#,
    ] {
        assert!(
            !run(&["--settings-set", config]).status.success(),
            "{config}"
        );
    }
    let defaults = r#"nle_export={"format":"edl","drop_frame":true,"pretty_print":false,"reel_prefix":"Tape"}"#;
    assert!(run(&["--settings-set", defaults]).status.success());
    assert!(run(&["--settings-set", "nle_export.timebase=25"])
        .status
        .success());
    let status = run(&["--nle-export", "status"]);
    let status: Value = serde_json::from_slice(&status.stdout).unwrap();
    assert_eq!(status["format"], "edl");
    assert_eq!(status["drop_frame"], false);
    assert_eq!(status["pretty_print"], false);
    assert!(!run(&["--nle-export", "status", r#"{"action":"export"}"#])
        .status
        .success());
    assert!(!run(&[
        "--nle-export",
        "status",
        r#"{"format":"edl","format":"fcpxml"}"#
    ])
    .status
    .success());
    assert!(run(&["--nle-export", "formats"]).status.success());
    let mut body = sequence(cut(
        "Opening",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:00:00:00",
    ));
    body["reels"] = json!([{"reel":"A","width":1920,"height":1080,"frame_rate":"25","duration":"5",
        "audio":[{"channels":2,"sample_rate":48000}]}]);
    let output = work.join("project.edl");
    fs::write(&output, b"original").unwrap();
    body["output"] = json!(output);
    let validation = run(&["--nle-export", "validate", &body.to_string()]);
    assert!(
        validation.status.success(),
        "{}",
        String::from_utf8_lossy(&validation.stderr)
    );
    assert_eq!(fs::read(&output).unwrap(), b"original");
    let mut duplicate = body.clone();
    duplicate["reels"]
        .as_array_mut()
        .unwrap()
        .push(json!({"reel":"A"}));
    assert!(refuses(&data, &duplicate).contains("Duplicate reel"));
    let mut invalid = body.clone();
    invalid["clips"][0]["name"] = json!("Opening\nInvalid event");
    assert!(!run(&["--nle-export", "export", &invalid.to_string()])
        .status
        .success());
    assert_eq!(fs::read(&output).unwrap(), b"original");
    assert!(run(&["--nle-export", "export", &body.to_string()])
        .status
        .success());
    assert!(xml_text(&output).contains("TapeA"));
    assert!(fs::read_dir(&work).unwrap().all(|entry| entry
        .unwrap()
        .path()
        .extension()
        .is_none_or(|ext| ext != "tmp")));
}

// ---------------------------------------------------------------------------
// The clocks
// ---------------------------------------------------------------------------

#[test]
fn the_smpte_clocks_place_a_cut_where_smpte_puts_it() {
    let work = workspace("clocks");
    let data = work.join("data");

    // One minute into a dropping 29.97 sequence the clock has skipped the
    // frame numbers 00 and 01, so the first reading the minute carries is
    // 00:01:00;02 and a cut placed there lands at frame index 1800 rather
    // than the 1798 a reading of 00:01:00;00 would name. The receipt carries
    // the clock and the FCPXML carries the exact seconds, which is where the
    // difference shows.
    let mut dropping = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:01:00;02",
    ));
    dropping["format"] = json!("fcpxml");
    dropping["output"] = json!(work.join("drop.fcpxml").display().to_string());
    let receipt = export(&data, &dropping);
    assert_eq!(receipt["timecode"]["start"], "00:01:00;02");
    assert_eq!(receipt["timecode"]["drop_frame"], true);
    let document = xml_text(&work.join("drop.fcpxml"));
    // The record clock of the sequence carries the skip: the cut sits at
    // frame index 1800, written as exact seconds.
    assert_eq!(
        attribute_of(&document, "sequence", "tcStart"),
        Some(seconds_of(
            frame_index("30000/1001", 0, 1, 0, 2),
            "30000/1001"
        )),
        "{document}"
    );
    // The SMPTE rule itself: 1798 frames into the first dropping minute, and
    // no skip at the tenth minute or at the top of the hour.
    assert_eq!(frame_index("30000/1001", 0, 1, 0, 0), 1798);
    assert_eq!(frame_index("30000/1001", 0, 10, 0, 0), 17982);
    assert_eq!(frame_index("30000/1001", 1, 0, 0, 0), 107892);

    // A reading the skipping clock never reaches is refused rather than
    // silently repaired: 00:01:00;00 and 00:01:00;01 do not exist on the
    // dropping clock.
    let mut unreachable = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:01:00:00",
    ));
    unreachable["format"] = json!("fcpxml");
    unreachable["output"] = json!(work.join("unreachable.fcpxml").display().to_string());
    let reason = refuses(&data, &unreachable);
    assert!(reason.contains("never reaches"), "{reason}");

    let mut steady = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:01:00:00",
    ));
    steady["timebase"] = json!("30000/1001");
    steady["drop_frame"] = json!(false);
    steady["format"] = json!("fcpxml");
    steady["output"] = json!(work.join("steady.fcpxml").display().to_string());
    let receipt = export(&data, &steady);
    assert_eq!(receipt["timecode"]["drop_frame"], false);
    let document = xml_text(&work.join("steady.fcpxml"));
    // On the clock that skips nothing the same reading sits at frame index
    // 1800, two frames further along than the dropping clock places it.
    assert_eq!(
        attribute_of(&document, "sequence", "tcStart"),
        Some(seconds_of(1800, "30000/1001")),
        "{document}"
    );
    assert_ne!(
        seconds_of(frame_index("30000/1001", 0, 1, 0, 0), "30000/1001"),
        seconds_of(1800, "30000/1001")
    );

    // A 25 grid has no dropping clock, so a request that asks for one is
    // answered with the only clock the grid carries.
    let mut fixed = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:00:00:00",
    ));
    fixed["timebase"] = json!("25");
    fixed["drop_frame"] = json!(true);
    fixed["format"] = json!("fcpxml");
    fixed["output"] = json!(work.join("fixed.fcpxml").display().to_string());
    let receipt = export(&data, &fixed);
    assert_eq!(receipt["timecode"]["drop_frame"], false);
    assert_eq!(receipt["timecode"]["timebase"], "25");
    let document = xml_text(&work.join("fixed.fcpxml"));
    assert_eq!(
        attribute_of(&document, "format", "frameDuration"),
        Some("1/25s".to_owned()),
        "{document}"
    );
}

#[test]
fn fcpxml_carries_exact_rational_durations() {
    let work = workspace("rationals");
    let data = work.join("data");

    // A cut that takes three seconds of a 29.97 reel and a cut that takes two
    // seconds of another, with a gap between them. Every duration is the exact
    // number of seconds the frame count runs, never a decimal approximation.
    let mut request = sequence(cut(
        "Open",
        "A",
        "00:00:10:00",
        "00:00:13:00",
        "00:00:00:00",
    ));
    request["reels"]["B"] = reel(1920, 1080);
    request["clips"].as_array_mut().expect("the cuts").push(cut(
        "Middle",
        "B",
        "00:00:05:00",
        "00:00:07:00",
        "00:00:05:00",
    ));
    request["format"] = json!("fcpxml");
    request["output"] = json!(work.join("exact.fcpxml").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["validation"], "passed");
    assert_eq!(receipt["clips"], 2);

    let document = xml_text(&work.join("exact.fcpxml"));
    // The frame duration of the sequence grid.
    assert_eq!(
        attribute_of(&document, "format", "frameDuration"),
        Some("1001/30000s".to_owned()),
        "{document}"
    );
    // Every cut sits where the record clock puts it and runs the exact
    // number of seconds its frame count carries.
    let spine = |attribute: &str| -> Vec<String> {
        document
            .match_indices("<asset-clip ")
            .map(|(at, _)| {
                let tail = &document[at..];
                let end = tail.find('>').expect("the element closes");
                let head = &tail[..end];
                let marker = format!("{attribute}=\"");
                let start = head.find(&marker).expect("the attribute is carried") + marker.len();
                head[start..start + head[start..].find('"').expect("the value closes")].to_owned()
            })
            .collect()
    };
    assert_eq!(
        spine("offset"),
        vec![
            seconds_of(0, "30000/1001"),
            seconds_of(frame_index("30000/1001", 0, 0, 5, 0), "30000/1001"),
        ],
        "{document}"
    );
    assert_eq!(
        spine("duration"),
        vec![seconds_of(90, "30000/1001"), seconds_of(60, "30000/1001"),],
        "{document}"
    );
    // A gap fills the space between the two cuts.
    assert!(document.contains("<gap "), "{document}");
    // The whole sequence runs from the first record frame to the end of the
    // last cut: the second cut starts at five seconds and runs sixty frames.
    let sequence_duration =
        attribute_of(&document, "sequence", "duration").expect("the sequence carries a duration");
    assert_eq!(
        sequence_duration,
        seconds_of(frame_index("30000/1001", 0, 0, 5, 0) + 60, "30000/1001"),
        "{document}"
    );
}

// ---------------------------------------------------------------------------
// The media behind a reel
// ---------------------------------------------------------------------------

/// Builds a real MP4 with one picture track and one sound track.
fn mp4_fixture(path: &Path) -> PathBuf {
    let path = path.to_path_buf();
    let mut writer =
        Mp4Writer::create(&path, 640, 360, 25, &MediaTags::default(), &[]).expect("the file opens");
    let mut encoder = RealH264Encoder::new(640, 360, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    let sound = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"eng", 48_000, 2));
    writer.set_audio_frame_samples(sound, 1536);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (y, u, v) = (
        vec![96; 640 * 360],
        vec![128; 360 * 180],
        vec![128; 360 * 180],
    );
    // Thirty sound frames make the picture track run past one second, so the
    // cut below fits inside the file.
    let packets = split_syncframes(&generate_ac3_stream(30, Ac3Role::Main)).frames;
    for (index, packet) in packets.iter().enumerate() {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, index as u64 * 40_000, index == 0);
        writer
            .write_video_sample(&video.avcc_sample, video.keyframe)
            .unwrap();
        writer.write_audio_sample(sound, packet).unwrap();
    }
    writer.finish().expect("the file is closed");
    path
}

#[test]
fn a_real_mp4_is_measured_and_a_contradiction_is_refused() {
    let work = workspace("probe");
    let data = work.join("data");
    let media = mp4_fixture(&work.join("source.mp4"));

    // The numbers come out of the file, so the request need not state any.
    let mut request = json!({
        "title": "Probed",
        "timebase": "25",
        "reels": {"A": {"path": media.display().to_string()}},
        "clips": [cut("Open", "A", "00:00:00:00", "00:00:01:00", "00:00:00:00")],
    });
    request["format"] = json!("fcpxml");
    request["output"] = json!(work.join("probed.fcpxml").display().to_string());
    let receipt = export(&data, &request);
    let reels = receipt["reels"].as_array().expect("the reels are reported");
    assert_eq!(reels.len(), 1);
    assert_eq!(reels[0]["probed"], true);
    assert_eq!(reels[0]["width"], 640);
    assert_eq!(reels[0]["height"], 360);
    assert_eq!(reels[0]["frame_rate"], "25");
    let audio = reels[0]["audio_tracks"]
        .as_array()
        .expect("the sound tracks");
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0]["channels"], 2);
    assert_eq!(audio[0]["sample_rate"], 48000);
    #[cfg(windows)]
    assert!(xml_text(&work.join("probed.fcpxml")).contains("src=\"file:///"));
    let mut same = request.clone();
    same["output"] = json!(media);
    let original = fs::read(&media).unwrap();
    assert!(refuses(&data, &same).contains("overwrite reel"));
    assert_eq!(fs::read(&media).unwrap(), original);

    // A stated number that contradicts the file is refused rather than
    // reconciled, because the document would otherwise lie about the media.
    let mut contradicted = request.clone();
    contradicted["reels"]["A"]["width"] = json!(1920);
    let reason = refuses(&data, &contradicted);
    assert!(reason.contains("stated as"), "{reason}");
    assert!(reason.contains("the file carries"), "{reason}");

    // A stated number the file agrees with is accepted.
    let mut agreed = request.clone();
    agreed["reels"]["A"]["width"] = json!(640);
    agreed["reels"]["A"]["height"] = json!(360);
    agreed["reels"]["A"]["frame_rate"] = json!("25");
    agreed["output"] = json!(work.join("agreed.fcpxml").display().to_string());
    let receipt = export(&data, &agreed);
    assert_eq!(receipt["validation"], "passed");

    // A reel that names a file that is not there is refused.
    let mut missing = request.clone();
    missing["reels"]["A"]["path"] = json!(work.join("nowhere.mp4").display().to_string());
    missing["output"] = json!(work.join("missing.fcpxml").display().to_string());
    let reason = refuses(&data, &missing);
    assert!(reason.contains("nowhere.mp4"), "{reason}");
}

// ---------------------------------------------------------------------------
// The settings
// ---------------------------------------------------------------------------

#[test]
fn saved_settings_move_the_default() {
    let work = workspace("settings");
    let data = work.join("data");
    fs::create_dir_all(&data).expect("the data directory is created");
    let clip = cut("Open", "A", "00:00:00:00", "00:00:01:00", "00:00:00:00");

    // With nothing saved the module's own default answers: an XMEML document.
    let mut request = sequence(clip.clone());
    request["output"] = json!(work.join("default.xmeml").display().to_string());
    assert_eq!(export(&data, &request)["format"], "xmeml");

    // A saved preference reaches the export without the request naming one.
    let output = run_cli(
        &data,
        &[
            "--settings-set".to_owned(),
            "nle_export.format=edl".to_owned(),
        ],
    );
    assert!(
        output.status.success(),
        "the setting was refused: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let described = run_cli(
        &data,
        &["--settings-get".to_owned(), "nle_export.format".to_owned()],
    );
    let described: Value = serde_json::from_slice(&described.stdout).expect("the setting reads");
    assert_eq!(described["value"], "edl");
    assert_eq!(described["origin"], "user override");

    let mut request = sequence(clip.clone());
    request["output"] = json!(work.join("saved.edl").display().to_string());
    assert_eq!(export(&data, &request)["format"], "edl");

    // A saved frame rate reaches the export too, and the document it writes
    // carries that grid. The request names no timebase, so the saved one
    // answers; the reel is described on the same grid.
    let output = run_cli(
        &data,
        &[
            "--settings-set".to_owned(),
            "nle_export.timebase=25".to_owned(),
        ],
    );
    assert!(
        output.status.success(),
        "the setting was refused: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut request = json!({
        "title": "Lane Demo",
        "reels": {"A": {
            "width": 1920,
            "height": 1080,
            "frame_rate": "25",
            "duration": "60",
            "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}],
        }},
        "clips": [clip],
    });
    request["format"] = json!("fcpxml");
    request["output"] = json!(work.join("saved-rate.fcpxml").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["timecode"]["timebase"], "25");
    let document = xml_text(&work.join("saved-rate.fcpxml"));
    assert_eq!(
        attribute_of(&document, "format", "frameDuration"),
        Some("1/25s".to_owned()),
        "{document}"
    );

    // A value the descriptor does not carry is refused at the door.
    let refused = run_cli(
        &data,
        &[
            "--settings-set".to_owned(),
            "nle_export.format=quicktime".to_owned(),
        ],
    );
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("edl, xmeml, fcpxml"),
        "{}",
        String::from_utf8_lossy(&refused.stderr)
    );
}

// ---------------------------------------------------------------------------
// The refusals and the widget
// ---------------------------------------------------------------------------

#[test]
fn a_refusal_names_what_was_wrong() {
    let work = workspace("refusals");
    let data = work.join("data");

    let mut request = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:00:00:00",
    ));
    request["format"] = json!("quicktime");
    request["output"] = json!(work.join("none.edl").display().to_string());
    let reason = refuses(&data, &request);
    assert!(reason.contains("quicktime"), "{reason}");
    assert!(reason.contains("edl, xmeml, fcpxml"), "{reason}");

    // A cut that names a reel the request does not describe.
    let mut orphan = sequence(cut(
        "Open",
        "Z",
        "00:00:00:00",
        "00:00:01:00",
        "00:00:00:00",
    ));
    orphan["format"] = json!("edl");
    orphan["output"] = json!(work.join("orphan.edl").display().to_string());
    let reason = refuses(&data, &orphan);
    assert!(reason.contains("does not describe"), "{reason}");

    // A cut that takes its source out before its source in.
    let mut reversed = sequence(cut(
        "Open",
        "A",
        "00:00:05:00",
        "00:00:02:00",
        "00:00:00:00",
    ));
    reversed["format"] = json!("edl");
    reversed["output"] = json!(work.join("reversed.edl").display().to_string());
    let reason = refuses(&data, &reversed);
    assert!(reason.contains("not above zero"), "{reason}");

    // Two cuts on one track that overlap.
    let mut overlapping = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:05:00",
        "00:00:00:00",
    ));
    overlapping["clips"]
        .as_array_mut()
        .expect("the cuts")
        .push(cut(
            "Second",
            "A",
            "00:00:00:00",
            "00:00:05:00",
            "00:00:03:00",
        ));
    overlapping["format"] = json!("edl");
    overlapping["output"] = json!(work.join("overlap.edl").display().to_string());
    let reason = refuses(&data, &overlapping);
    assert!(reason.contains("overlap"), "{reason}");

    // A clock reading the grid cannot name.
    let mut impossible = sequence(cut(
        "Open",
        "A",
        "00:00:00:00",
        "00:00:01:00",
        "00:99:00:00",
    ));
    impossible["format"] = json!("edl");
    impossible["output"] = json!(work.join("impossible.edl").display().to_string());
    let reason = refuses(&data, &impossible);
    assert!(reason.contains("00:99:00:00"), "{reason}");

    // A sequence with no cuts at all.
    let mut empty = json!({
        "title": "Empty",
        "timebase": "30000/1001",
        "reels": {"A": reel(1920, 1080)},
        "clips": [],
    });
    empty["format"] = json!("edl");
    empty["output"] = json!(work.join("empty.edl").display().to_string());
    let reason = refuses(&data, &empty);
    assert!(reason.contains("no cuts"), "{reason}");

    // An action the module does not carry.
    let reason = refuses(&data, &json!({"action": "import"}));
    assert!(reason.contains("import"), "{reason}");
    assert!(
        reason.contains("export, validate, status or formats"),
        "{reason}"
    );
}

#[test]
fn the_operations_widget_binds_the_operation() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&path).expect("the widget declaration reads");
    let document: Value = serde_json::from_str(&text).expect("the declaration is JSON");

    // The control exists and carries the sub-actions and the fields.
    let control = document["controls"]["nle_export"]
        .as_object()
        .expect("the operation has a control");
    assert_eq!(control["label"], "NLE interchange export");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("the control carries actions")
        .iter()
        .map(|entry| entry.as_str().expect("an action name"))
        .collect();
    assert_eq!(actions, ["export", "validate", "status", "formats"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control carries fields")
        .iter()
        .map(|entry| entry.as_str().expect("a field spec"))
        .collect();
    for expected in [
        "output:path",
        "format:choice:edl|xmeml|fcpxml",
        "timebase:choice:24000/1001|24000/1000|25|30000/1001|30|50|60000/1001|60",
        "drop_frame:bool",
        "include_markers:bool",
        "reel_prefix:text",
        "pretty_print:bool",
    ] {
        assert!(fields.contains(&expected), "{fields:?}");
    }

    // The stored digest is the canonical digest of the body: the document
    // without its digest, compact JSON with sorted keys, hashed.
    let stored = document["content_digest"].as_str().expect("a digest");
    let mut body = document.as_object().expect("an object").clone();
    body.remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("the body serialises");
    let computed = canonical_digest(&canonical);
    assert_eq!(
        stored, computed,
        "the declared digest does not bind the body"
    );
}

/// The canonical digest of a declaration body: compact JSON with sorted
/// object keys, hashed with SHA-256 and prefixed with the algorithm name.
fn canonical_digest(canonical: &str) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;
    let digest = Sha256::digest(canonical.as_bytes());
    let mut out = String::from("sha256:");
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}
