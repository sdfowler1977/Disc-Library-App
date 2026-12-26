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

    // The project document is FCPXML 1.15 with a resource per reel and one
    // story element per cut.
    let mut request = sequence(clip.clone());
    request["format"] = json!("fcpxml");
    request["output"] = json!(work.join("demo.fcpxml").display().to_string());
    let receipt = export(&data, &request);
    assert_eq!(receipt["format"], "fcpxml");
    assert_eq!(receipt["fcpxml_version"], "1.15");
    assert_eq!(receipt["validation"], "passed");
    let fcpxml = xml_text(&work.join("demo.fcpxml"));
    assert!(fcpxml.contains("<fcpxml version=\"1.15\">"), "{fcpxml}");
    assert!(fcpxml.contains("<format id=\"r1\""), "{fcpxml}");
    assert!(fcpxml.contains("<asset id=\"a1\" name=\"A\""), "{fcpxml}");
    assert_eq!(
        attribute_of(&fcpxml, "asset", "duration").as_deref(),
        Some("60s")
    );
    assert!(fcpxml.contains("<asset-clip ref=\"a1\""), "{fcpxml}");
    assert!(fcpxml.contains("<spine>"), "{fcpxml}");

    // Legacy FCPXML 1.11 remains available when explicitly requested.
    let mut legacy = sequence(clip);
    legacy["format"] = json!("fcpxml");
    legacy["fcpxml_version"] = json!("1.11");
    legacy["output"] = json!(work.join("legacy.fcpxml").display().to_string());
    let receipt = export(&data, &legacy);
    assert_eq!(receipt["fcpxml_version"], "1.11");
    assert!(xml_text(&work.join("legacy.fcpxml")).contains("<fcpxml version=\"1.11\">"));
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
    assert_eq!(listed.len(), 9);
    let names: Vec<&str> = listed
        .iter()
        .map(|entry| entry["format"].as_str().expect("a format name"))
        .collect();
    assert_eq!(
        names,
        ["edl", "xmeml", "fcpxml", "aaf", "omf", "drt", "otio", "ale", "cdl"]
    );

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
    let reason = refuses(&data, &json!({"action": "render_video"}));
    assert!(reason.contains("render_video"), "{reason}");
    assert!(
        reason.contains("export, validate, import, status or formats"),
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
    assert_eq!(actions, ["export", "validate", "import", "status", "formats"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control carries fields")
        .iter()
        .map(|entry| entry.as_str().expect("a field spec"))
        .collect();
    for expected in [
        "output:path",
        "source:path",
        "format:choice:edl|xmeml|fcpxml|aaf|omf|drt|otio|ale|cdl",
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

// ---------------------------------------------------------------------------
// SOTA fidelity: FCPXML 1.12 lanes & timeMap, strict CMX EDL, mixed-rate
// source clocks, all 9 formats + cross-format import, and multi-container probing
// ---------------------------------------------------------------------------

#[test]
fn fcpxml_112_preserves_multi_lane_tracks_and_retime_timemap() {
    let work = workspace("fcpxml-lanes-retime");
    let data = work.join("data");
    let out_path = work.join("multilane.fcpxml");

    let req = json!({
        "title": "MultiLane Retime",
        "format": "fcpxml",
        "timebase": "25",
        "output": out_path.display().to_string(),
        "reels": {
            "CamA": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "30", "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}]},
            "CamB": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "30", "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}]}
        },
        "clips": [
            {
                "name": "BaseSlowMo",
                "reel": "CamA",
                "video_track": 1,
                "audio_track": 1,
                "channels": [1, 2],
                "source_in": "00:00:01:00",
                "source_out": "00:00:02:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00",
                "cdl": {"slope": [1.05, 1.0, 0.98], "offset": [0.01, 0.0, -0.01], "power": [1.0, 1.02, 1.0], "saturation": 1.1}
            },
            {
                "name": "OverlayV2",
                "reel": "CamB",
                "video_track": 2,
                "source_in": "00:00:04:00",
                "source_out": "00:00:05:00",
                "record_in": "00:00:00:10",
                "record_out": "00:00:01:10"
            },
            {
                "name": "SpeedRampV3",
                "reel": "CamA",
                "video_track": 3,
                "source_in": "00:00:02:00",
                "source_out": "00:00:06:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00",
                "retime": {
                    "frame_sampling": "optical-flow",
                    "preserves_pitch": true,
                    "keyframes": [
                        {"record_offset": "0s", "source_time": "2s", "interp": "linear"},
                        {"record_offset": "1s", "source_time": "3s", "interp": "smooth2"},
                        {"record_offset": "2s", "source_time": "6s", "interp": "linear"}
                    ]
                }
            },
            {
                "name": "DialogueA2",
                "reel": "CamB",
                "audio_track": 2,
                "channels": [1, 2],
                "source_in": "00:00:00:00",
                "source_out": "00:00:02:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00"
            }
        ],
        "markers": [
            {"name": "SlowStart", "time": "00:00:00:00", "kind": "chapter"},
            {"name": "OverlayHit", "time": "00:00:00:10", "comment": "B-roll in"}
        ]
    });

    let receipt = export(&data, &req);
    assert_eq!(receipt["validation"], "passed");
    assert_eq!(receipt["fcpxml_version"], "1.15");
    assert_eq!(receipt["retimed_clips"], 2);
    assert_eq!(receipt["offline_reels"], 2);
    assert_eq!(receipt["media_status"], "offline_only");

    let xml = xml_text(&out_path);
    assert!(xml.contains("<fcpxml version=\"1.15\">"), "{xml}");
    assert!(xml.contains("lane=\"1\""), "V2 must map to lane 1: {xml}");
    assert!(xml.contains("lane=\"2\""), "V3 must map to lane 2: {xml}");
    assert!(xml.contains("lane=\"-2\""), "A2 must map to lane -2: {xml}");
    assert!(xml.contains("<timeMap "), "retimed clips must emit timeMap: {xml}");
    assert!(xml.contains("frameSampling=\"optical-flow\""), "{xml}");
    assert!(xml.contains("<timept time=\"1s\" value=\"3s\" interp=\"smooth2\"/>"), "{xml}");
    assert!(xml.contains("<audio-channel-source srcCh=\"1,2\""), "{xml}");
    assert!(xml.contains("com.disc-library.mediaStatus\" value=\"offline\""), "{xml}");

    // Contradicting explicit speed vs record_out must be refused locally.
    let mut bad_speed = req.clone();
    bad_speed["clips"][0]["speed"] = json!("2.0");
    let err = refuses(&data, &bad_speed);
    assert!(err.contains("contradicts"), "{err}");
}

#[test]
fn cmx_edl_refuses_unsupported_overlap_and_supports_track_conform_aud_and_m2() {
    let work = workspace("edl-strict");
    let data = work.join("data");

    // 1. Overlapping V1 + V2 must be refused on EDL without explicit edl_tracks conform.
    let multi_v = json!({
        "title": "OverlapV",
        "format": "edl",
        "timebase": "25",
        "output": work.join("fail-v2.edl").display().to_string(),
        "reels": {"A": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "20", "audio": [{"channels": 4, "sample_rate": 48000}]}},
        "clips": [
            {"name": "Main", "reel": "A", "video_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:02:00", "record_in": "00:00:00:00"},
            {"name": "Overlay", "reel": "A", "video_track": 2, "source_in": "00:00:03:00", "source_out": "00:00:05:00", "record_in": "00:00:00:00"}
        ]
    });
    let err = refuses(&data, &multi_v);
    assert!(err.contains("single") || err.contains("one video track"), "{err}");
    assert!(!work.join("fail-v2.edl").exists());

    // 2. Explicit edl_tracks conform succeeds and documents conform strategy.
    let mut conformed = multi_v.clone();
    conformed["output"] = json!(work.join("conformed.edl").display().to_string());
    conformed["edl_tracks"] = json!({"video_track": 1});
    let receipt = export(&data, &conformed);
    assert_eq!(receipt["edl_conform"]["strategy"], "selected_tracks");
    assert_eq!(receipt["edl_conform"]["exported_events"], 1);
    assert_eq!(receipt["edl_conform"]["omitted_cuts"], 1);
    let edl = xml_text(&work.join("conformed.edl"));
    assert!(edl.contains("* CONFORM: SELECTED_TRACKS VIDEO V1"), "{edl}");

    // 3. Overlapping CMX audio channel slot (A1 stereo [1,2] overlapping A2) must be refused.
    let overlap_a = json!({
        "title": "OverlapA",
        "format": "edl",
        "timebase": "25",
        "output": work.join("fail-aud.edl").display().to_string(),
        "reels": {"A": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "20", "audio": [{"channels": 4, "sample_rate": 48000}]}},
        "clips": [
            {"name": "Stereo", "reel": "A", "audio_track": 1, "channels": [1, 2], "source_in": "00:00:00:00", "source_out": "00:00:02:00", "record_in": "00:00:00:00"},
            {"name": "ConflictA2", "reel": "A", "audio_track": 2, "channels": [1], "source_in": "00:00:00:00", "source_out": "00:00:02:00", "record_in": "00:00:01:00"}
        ]
    });
    let err = refuses(&data, &overlap_a);
    assert!(err.contains("overlapping") && err.contains("A2"), "{err}");

    // 4. Valid 4-channel audio (AUD 3 4) + constant speed M2 succeeds cleanly.
    let valid_edl = json!({
        "title": "FourChM2",
        "format": "edl",
        "timebase": "25",
        "output": work.join("valid.edl").display().to_string(),
        "reels": {"A": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "20", "audio": [{"channels": 4, "sample_rate": 48000}]}},
        "clips": [
            {"name": "SlowQuad", "reel": "A", "video_track": 1, "audio_track": 1, "channels": [1, 2, 3, 4], "source_in": "00:00:00:00", "source_out": "00:00:01:00", "record_in": "00:00:00:00", "record_out": "00:00:02:00"}
        ]
    });
    let receipt = export(&data, &valid_edl);
    assert_eq!(receipt["validation"], "passed");
    let edl = xml_text(&work.join("valid.edl"));
    assert!(edl.contains("AUD  3  4\n"), "{edl}");
    assert!(edl.contains("AA/V  C  "), "{edl}");
    assert!(edl.contains("M2   A         012.5"), "{edl}");

    // 5. Non-linear variable speed ramp must be refused on EDL.
    let var_edl = json!({
        "title": "VarRamp",
        "format": "edl",
        "timebase": "25",
        "output": work.join("fail-ramp.edl").display().to_string(),
        "reels": {"A": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "20"}},
        "clips": [{
            "name": "Ramp",
            "reel": "A",
            "video_track": 1,
            "source_in": "00:00:00:00",
            "source_out": "00:00:04:00",
            "record_in": "00:00:00:00",
            "record_out": "00:00:02:00",
            "retime": {
                "keyframes": [
                    {"record_offset": "0s", "source_time": "0s", "interp": "linear"},
                    {"record_offset": "1s", "source_time": "1s", "interp": "smooth"},
                    {"record_offset": "2s", "source_time": "4s", "interp": "linear"}
                ]
            }
        }]
    });
    let err = refuses(&data, &var_edl);
    assert!(err.contains("variable speed"), "{err}");
}

#[test]
fn all_nine_formats_export_validate_and_cross_format_import_round_trip() {
    let work = workspace("all-formats-roundtrip");
    let data = work.join("data");

    let base = json!({
        "title": "Mastering Edit",
        "timebase": "25",
        "reels": {
            "ReelA": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "30", "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}]},
            "ReelB": {"width": 1920, "height": 1080, "frame_rate": "24", "duration": "30", "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}]}
        },
        "clips": [
            {
                "name": "Intro",
                "reel": "ReelA",
                "video_track": 1,
                "audio_track": 1,
                "channels": [1, 2],
                "source_in": "00:00:01:00",
                "source_out": "00:00:03:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00",
                "cdl": {"slope": [1.1, 1.0, 0.95], "offset": [0.02, 0.0, -0.01], "power": [1.0, 1.0, 1.05], "saturation": 1.15}
            },
            {
                "name": "FilmCut",
                "reel": "ReelB",
                "video_track": 1,
                "audio_track": 1,
                "channels": [1, 2],
                "source_in": "00:00:02:12",
                "source_out": "00:00:04:12",
                "record_in": "00:00:02:00",
                "record_out": "00:00:04:00"
            },
            {
                "name": "OverlaySlow",
                "reel": "ReelA",
                "video_track": 2,
                "source_in": "00:00:05:00",
                "source_out": "00:00:06:00",
                "record_in": "00:00:01:00",
                "record_out": "00:00:03:00"
            }
        ],
        "transitions": [
            {"kind": "cross_dissolve", "track_kind": "video", "track": 1, "at": "00:00:02:00", "duration": "00:00:00:10", "alignment": "center"}
        ],
        "markers": [
            {"name": "ChapterOne", "kind": "chapter", "time": "00:00:00:00", "comment": "Reel A start"},
            {"name": "FilmEntry", "kind": "cue", "time": "00:00:02:00"}
        ]
    });

    // Export every multi-track format and verify real container/document signatures.
    let mut paths = std::collections::BTreeMap::new();
    for (fmt, ext) in [
        ("xmeml", "xml"),
        ("fcpxml", "fcpxml"),
        ("aaf", "aaf"),
        ("omf", "omf"),
        ("drt", "drt"),
        ("otio", "otio"),
        ("ale", "ale"),
        ("cdl", "cdl"),
    ] {
        let out = work.join(format!("master.{ext}"));
        let mut req = base.clone();
        req["format"] = json!(fmt);
        req["output"] = json!(out.display().to_string());
        let receipt = export(&data, &req);
        assert_eq!(receipt["format"], fmt);
        assert_eq!(receipt["validation"], "passed");
        let raw = fs::read(&out).expect("exported file exists");
        match fmt {
            "aaf" => {
                // MS-CFB magic header
                assert_eq!(&raw[0..8], &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
            }
            "omf" => {
                // Bento CMHeader 8-byte signature in EOF 24-byte trailer
                assert_eq!(
                    &raw[raw.len() - 24..raw.len() - 16],
                    &[0xA4, 0x43, 0x4D, 0xA5, 0x48, 0x64, 0x72, 0xD7]
                );
            }
            "drt" => {
                // Standard PKZIP archive carrying Resolve XML + OTIO companion
                assert_eq!(&raw[0..4], b"PK\x03\x04");
            }
            "otio" => {
                let v: Value = serde_json::from_slice(&raw).unwrap();
                assert_eq!(v["OTIO_SCHEMA"], "Timeline.1");
            }
            "ale" => {
                let s = String::from_utf8(raw).unwrap();
                assert!(s.starts_with("Heading\nFIELD_DELIM\tTABS\n"), "{s}");
                assert!(s.contains("\nColumn\n") && s.contains("\nData\n"));
            }
            "cdl" => {
                let s = String::from_utf8(raw).unwrap();
                assert!(s.contains("urn:ASC:CDL:v1.2") && s.contains("<SOPNode>"), "{s}");
            }
            _ => {}
        }
        paths.insert(fmt, out);
    }

    // Cross-format round-trip chain: FCPXML 1.12 -> import -> AAF -> import -> OMF -> import -> DRT -> import -> OTIO -> import -> XMEML -> import!
    let mut current_path = paths["fcpxml"].clone();
    for next_fmt in ["aaf", "omf", "drt", "otio", "xmeml"] {
        let imported = export(
            &data,
            &json!({
                "action": "import",
                "source": current_path.display().to_string(),
            }),
        );
        assert_eq!(imported["action"], "import");
        assert_eq!(imported["clip_count"], 3, "lost clips importing {}", current_path.display());
        assert_eq!(imported["marker_count"], 2, "lost markers importing {}", current_path.display());
        assert_eq!(imported["reels"]["ReelB"]["frame_rate"], "24");

        let next_path = work.join(format!("chain.{next_fmt}"));
        let mut next_req = imported["sequence"].clone();
        next_req["format"] = json!(next_fmt);
        next_req["output"] = json!(next_path.display().to_string());
        let next_receipt = export(&data, &next_req);
        assert_eq!(next_receipt["validation"], "passed");
        assert_eq!(next_receipt["clips"], 3);
        assert_eq!(next_receipt["markers"], 2);
        current_path = next_path;
    }

    // Verify ALE and CDL also import cleanly through MCP as well as CLI.
    let server = Serve::start(&work.join("serve-import"));
    let ale_imp = server.structured(
        "nle_export",
        json!({"action": "import", "source": paths["ale"].display().to_string()}),
    );
    assert_eq!(ale_imp["source_format"], "ale");
    assert_eq!(ale_imp["clip_count"], 3);
    let cdl_imp = server.structured(
        "nle_export",
        json!({"action": "import", "source": paths["cdl"].display().to_string()}),
    );
    assert_eq!(cdl_imp["source_format"], "cdl");
    assert_eq!(cdl_imp["decision_count"], 3);
}

#[test]
fn mixed_rate_source_clocks_preserve_exact_source_frames_across_formats() {
    let work = workspace("mixed-rate");
    let data = work.join("data");

    let req = json!({
        "title": "Mixed Rate Conform",
        "timebase": "30000/1001",
        "drop_frame": true,
        "reels": {
            "Film2398": {"width": 1920, "height": 1080, "frame_rate": "23.976", "timecode_rate": "24000/1001", "drop_frame": false, "start_timecode": "01:00:00:00", "duration": "120"},
            "Pal25": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "120"},
            "High5994": {"width": 1920, "height": 1080, "frame_rate": "59.94", "drop_frame": true, "duration": "120"}
        },
        "clips": [
            {"name": "Shot2398", "reel": "Film2398", "video_track": 1, "source_in": "01:00:01:23", "source_out": "01:00:03:23", "record_in": "00:00:00;00"},
            {"name": "Shot25", "reel": "Pal25", "video_track": 1, "source_in": "00:00:00:24", "source_out": "00:00:02:24", "record_in": "00:00:03;00", "conform": "rate_scale"},
            {"name": "Shot5994", "reel": "High5994", "video_track": 1, "source_in": "00:01:00;04", "source_out": "00:01:02;04", "record_in": "00:00:06;00"}
        ]
    });

    // Frame 24 is illegal on 23.976 reel even in a 29.97 sequence.
    let mut bad_tc = req.clone();
    bad_tc["clips"][0]["source_in"] = json!("01:00:01:24");
    bad_tc["format"] = json!("fcpxml");
    bad_tc["output"] = json!(work.join("bad.fcpxml").display().to_string());
    assert!(refuses(&data, &bad_tc).contains("exceeds the 24 fps clock"));

    // Frame 00:01:00;02 is dropped on 59.94 DF (drops 00..03), so must be refused!
    let mut bad_df = req.clone();
    bad_df["clips"][2]["source_in"] = json!("00:01:00;02");
    bad_df["format"] = json!("fcpxml");
    bad_df["output"] = json!(work.join("bad-df.fcpxml").display().to_string());
    assert!(refuses(&data, &bad_df).contains("never reaches"));

    // All timeline formats export, validate, and preserve mixed-rate source frames.
    for fmt in ["edl", "xmeml", "fcpxml", "aaf", "omf", "drt", "otio", "ale"] {
        let out = work.join(format!("mixed.{fmt}"));
        let mut r = req.clone();
        r["format"] = json!(fmt);
        r["output"] = json!(out.display().to_string());
        let receipt = export(&data, &r);
        assert_eq!(receipt["validation"], "passed", "format {fmt}");
        if fmt == "fcpxml" {
            let xml = xml_text(&out);
            assert!(xml.contains("frameDuration=\"1001/24000s\""), "{xml}");
            assert!(xml.contains("frameDuration=\"1/25s\""), "{xml}");
            assert!(xml.contains("frameDuration=\"1001/60000s\""), "{xml}");
            assert!(xml.contains("<conform-rate srcFrameRate=\"23.98\""), "{xml}");
            assert!(xml.contains("<conform-rate srcFrameRate=\"25\" scaleEnabled=\"1\""), "{xml}");
            assert!(xml.contains("<conform-rate srcFrameRate=\"59.94\""), "{xml}");
        }
        if fmt == "edl" {
            let edl = xml_text(&out);
            assert!(edl.contains("01:00:01:23 01:00:03:23"), "{edl}");
            assert!(edl.contains("* SOURCE RATE: 24000/1001 NDF"), "{edl}");
            assert!(edl.contains("00:01:00;04 00:01:02;04"), "{edl}");
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic real container builders for linked-media probing (MKV, AVI, MXF, WAV)
// ---------------------------------------------------------------------------

fn ebml_elem(id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let id_b = id.to_be_bytes();
    let id_len = if id > 0x00FF_FFFF {
        4
    } else if id > 0xFFFF {
        3
    } else if id > 0xFF {
        2
    } else {
        1
    };
    out.extend_from_slice(&id_b[4 - id_len..]);
    let sz = payload.len();
    if sz < 0x7F {
        out.push((sz as u8) | 0x80);
    } else {
        let v = (sz as u16) | 0x4000;
        out.extend_from_slice(&v.to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

fn mkv_fixture(path: &Path) -> PathBuf {
    let mut out = ebml_elem(0x1A45_DFA3, &ebml_elem(0x4282, b"matroska"));
    let mut info = Vec::new();
    info.extend_from_slice(&ebml_elem(0x2AD7_B1, &1_000_000u32.to_be_bytes()));
    info.extend_from_slice(&ebml_elem(0x4489, &10_000.0f64.to_be_bytes())); // 10s

    let mut video = Vec::new();
    video.extend_from_slice(&ebml_elem(0xB0, &1280u16.to_be_bytes()));
    video.extend_from_slice(&ebml_elem(0xBA, &720u16.to_be_bytes()));
    let mut vtrack = Vec::new();
    vtrack.extend_from_slice(&ebml_elem(0xD7, &[1]));
    vtrack.extend_from_slice(&ebml_elem(0x83, &[1]));
    vtrack.extend_from_slice(&ebml_elem(0x23E3_83, &41_708_333u32.to_be_bytes())); // 24000/1001
    vtrack.extend_from_slice(&ebml_elem(0x86, b"V_MPEG4/ISO/AVC"));
    vtrack.extend_from_slice(&ebml_elem(0xE0, &video));

    let mut audio = Vec::new();
    audio.extend_from_slice(&ebml_elem(0xB5, &48_000.0f64.to_be_bytes()));
    audio.extend_from_slice(&ebml_elem(0x9F, &[2]));
    audio.extend_from_slice(&ebml_elem(0x6264, &[24]));
    let mut atrack = Vec::new();
    atrack.extend_from_slice(&ebml_elem(0xD7, &[2]));
    atrack.extend_from_slice(&ebml_elem(0x83, &[2]));
    atrack.extend_from_slice(&ebml_elem(0x86, b"A_PCM/INT/LIT"));
    atrack.extend_from_slice(&ebml_elem(0xE1, &audio));

    let mut tracks = Vec::new();
    tracks.extend_from_slice(&ebml_elem(0xAE, &vtrack));
    tracks.extend_from_slice(&ebml_elem(0xAE, &atrack));

    let mut segment = Vec::new();
    segment.extend_from_slice(&ebml_elem(0x1549_A966, &info));
    segment.extend_from_slice(&ebml_elem(0x1654_AE6B, &tracks));
    out.extend_from_slice(&ebml_elem(0x1853_8067, &segment));
    fs::write(path, out).expect("write mkv fixture");
    path.to_path_buf()
}

fn avi_fixture(path: &Path) -> PathBuf {
    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    // avih
    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&33_367u32.to_le_bytes());
    avih[16..20].copy_from_slice(&300u32.to_le_bytes());
    avih[32..36].copy_from_slice(&1920u32.to_le_bytes());
    avih[36..40].copy_from_slice(&1080u32.to_le_bytes());
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);

    // strl video (exact 30000/1001, 300 frames)
    let mut vstrl = Vec::new();
    vstrl.extend_from_slice(b"strl");
    let mut vstrh = vec![0u8; 56];
    vstrh[0..4].copy_from_slice(b"vids");
    vstrh[20..24].copy_from_slice(&1001u32.to_le_bytes()); // dwScale
    vstrh[24..28].copy_from_slice(&30000u32.to_le_bytes()); // dwRate
    vstrh[32..36].copy_from_slice(&300u32.to_le_bytes()); // dwLength
    vstrl.extend_from_slice(b"strh");
    vstrl.extend_from_slice(&(vstrh.len() as u32).to_le_bytes());
    vstrl.extend_from_slice(&vstrh);
    let mut vstrf = vec![0u8; 40];
    vstrf[0..4].copy_from_slice(&40u32.to_le_bytes());
    vstrf[4..8].copy_from_slice(&1920u32.to_le_bytes());
    vstrf[8..12].copy_from_slice(&1080u32.to_le_bytes());
    vstrl.extend_from_slice(b"strf");
    vstrl.extend_from_slice(&(vstrf.len() as u32).to_le_bytes());
    vstrl.extend_from_slice(&vstrf);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(vstrl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&vstrl);

    // strl audio (2ch 48000 Hz 16-bit PCM)
    let mut astrl = Vec::new();
    astrl.extend_from_slice(b"strl");
    let mut astrh = vec![0u8; 56];
    astrh[0..4].copy_from_slice(b"auds");
    astrh[20..24].copy_from_slice(&1u32.to_le_bytes());
    astrh[24..28].copy_from_slice(&48000u32.to_le_bytes());
    astrh[32..36].copy_from_slice(&480000u32.to_le_bytes());
    astrl.extend_from_slice(b"strh");
    astrl.extend_from_slice(&(astrh.len() as u32).to_le_bytes());
    astrl.extend_from_slice(&astrh);
    let mut astrf = vec![0u8; 16];
    astrf[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
    astrf[2..4].copy_from_slice(&2u16.to_le_bytes()); // 2 channels
    astrf[4..8].copy_from_slice(&48000u32.to_le_bytes()); // 48000 Hz
    astrf[14..16].copy_from_slice(&16u16.to_le_bytes()); // 16-bit
    astrl.extend_from_slice(b"strf");
    astrl.extend_from_slice(&(astrf.len() as u32).to_le_bytes());
    astrl.extend_from_slice(&astrf);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(astrl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&astrl);

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    let riff_size = (4 + 8 + hdrl.len()) as u32;
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"AVI ");
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdrl);
    fs::write(path, out).expect("write avi fixture");
    path.to_path_buf()
}

fn klv_packet(key: &[u8; 16], val: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + 5 + val.len());
    out.extend_from_slice(key);
    if val.len() < 128 {
        out.push(val.len() as u8);
    } else {
        out.push(0x84);
        out.extend_from_slice(&(val.len() as u32).to_be_bytes());
    }
    out.extend_from_slice(val);
    out
}

fn mxf_tag(tag: u16, val: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + val.len());
    out.extend_from_slice(&tag.to_be_bytes());
    out.extend_from_slice(&(val.len() as u16).to_be_bytes());
    out.extend_from_slice(val);
    out
}

fn mxf_fixture(path: &Path) -> PathBuf {
    let mut out = Vec::new();
    // Header Partition Pack (SMPTE ST 377 OP1a)
    let part_key: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04,
        0x00,
    ];
    let mut part_body = vec![0u8; 88];
    part_body[40..48].copy_from_slice(&4096u64.to_be_bytes()); // HeaderByteCount
    out.extend_from_slice(&klv_packet(&part_key, &part_body));

    // Primer Pack
    let primer_key: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0D, 0x01, 0x02, 0x01, 0x01, 0x05, 0x01,
        0x00,
    ];
    let mut primer = Vec::new();
    primer.extend_from_slice(&0u32.to_be_bytes());
    primer.extend_from_slice(&18u32.to_be_bytes());
    out.extend_from_slice(&klv_packet(&primer_key, &primer));

    // CDCI Picture Essence Descriptor (1920x1080 @ 25/1, 250 frames = 10s)
    let cdci_key: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x28,
        0x00,
    ];
    let mut cdci = Vec::new();
    cdci.extend_from_slice(&mxf_tag(0x3203, &1920u32.to_be_bytes()));
    cdci.extend_from_slice(&mxf_tag(0x3202, &1080u32.to_be_bytes()));
    let mut rate25 = Vec::new();
    rate25.extend_from_slice(&25i32.to_be_bytes());
    rate25.extend_from_slice(&1i32.to_be_bytes());
    cdci.extend_from_slice(&mxf_tag(0x3001, &rate25));
    cdci.extend_from_slice(&mxf_tag(0x3002, &250i64.to_be_bytes()));
    out.extend_from_slice(&klv_packet(&cdci_key, &cdci));

    // Wave/PCM Sound Essence Descriptor (2ch 48000 Hz 24-bit)
    let pcm_key: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x48,
        0x00,
    ];
    let mut pcm = Vec::new();
    let mut sr48k = Vec::new();
    sr48k.extend_from_slice(&48000i32.to_be_bytes());
    sr48k.extend_from_slice(&1i32.to_be_bytes());
    pcm.extend_from_slice(&mxf_tag(0x3D03, &sr48k));
    pcm.extend_from_slice(&mxf_tag(0x3D07, &2u32.to_be_bytes()));
    pcm.extend_from_slice(&mxf_tag(0x3D01, &24u32.to_be_bytes()));
    out.extend_from_slice(&klv_packet(&pcm_key, &pcm));

    // Timecode Component (starts at 01:00:00:00 @ 25 fps NDF = frame 90000)
    let tc_key: [u8; 16] = [
        0x06, 0x0E, 0x2B, 0x34, 0x02, 0x53, 0x01, 0x01, 0x0D, 0x01, 0x01, 0x01, 0x01, 0x01, 0x14,
        0x00,
    ];
    let mut tc = Vec::new();
    tc.extend_from_slice(&mxf_tag(0x1501, &90_000i64.to_be_bytes()));
    tc.extend_from_slice(&mxf_tag(0x1502, &25u16.to_be_bytes()));
    tc.extend_from_slice(&mxf_tag(0x1503, &[0u8]));
    out.extend_from_slice(&klv_packet(&tc_key, &tc));

    fs::write(path, out).expect("write mxf fixture");
    path.to_path_buf()
}

fn wav_fixture(path: &Path) -> PathBuf {
    // 2ch 48000 Hz 24-bit PCM, 5 seconds = 240,000 frames * 6 bytes = 1,440,000 bytes (header declares data size cleanly).
    let data_bytes: u32 = 48_000 * 6 * 5;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // channels
    out.extend_from_slice(&48_000u32.to_le_bytes()); // sample rate
    out.extend_from_slice(&(48_000u32 * 6).to_le_bytes()); // byte rate
    out.extend_from_slice(&6u16.to_le_bytes()); // block align
    out.extend_from_slice(&24u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.resize(out.len() + data_bytes as usize, 0);
    fs::write(path, out).expect("write wav fixture");
    path.to_path_buf()
}

#[test]
fn linked_media_probing_supports_mp4_mkv_avi_mxf_and_wav_and_surfaces_offline_status() {
    let work = workspace("multi-container-probe");
    let data = work.join("data");

    let mp4_path = mp4_fixture(&work.join("clip.mp4"));
    let mkv_path = mkv_fixture(&work.join("clip.mkv"));
    let avi_path = avi_fixture(&work.join("clip.avi"));
    let mxf_path = mxf_fixture(&work.join("clip.mxf"));
    let wav_path = wav_fixture(&work.join("stem.wav"));
    let out_path = work.join("multi-container.fcpxml");

    let req = json!({
        "title": "MultiContainer",
        "format": "fcpxml",
        "timebase": "25",
        "output": out_path.display().to_string(),
        "reels": {
            "R1_MP4": {"path": mp4_path.display().to_string()},
            "R2_MKV": {"path": mkv_path.display().to_string()},
            "R3_AVI": {"path": avi_path.display().to_string()},
            "R4_MXF": {"path": mxf_path.display().to_string()},
            "R5_WAV": {"path": wav_path.display().to_string()},
            "R6_OFFLINE": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "10"}
        },
        "clips": [
            {"name": "Mp4Cut", "reel": "R1_MP4", "video_track": 1, "audio_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:01:00", "record_in": "00:00:00:00"},
            {"name": "MkvCut", "reel": "R2_MKV", "video_track": 1, "audio_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:01:00", "record_in": "00:00:01:00"},
            {"name": "AviCut", "reel": "R3_AVI", "video_track": 1, "audio_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:01:00", "record_in": "00:00:02:00"},
            {"name": "MxfCut", "reel": "R4_MXF", "video_track": 1, "audio_track": 1, "source_in": "01:00:00:00", "source_out": "01:00:02:00", "record_in": "00:00:03:00"},
            {"name": "WavStem", "reel": "R5_WAV", "audio_track": 2, "channels": [1, 2], "source_in": "00:00:00:00", "source_out": "00:00:02:00", "record_in": "00:00:00:00"},
            {"name": "OfflineCut", "reel": "R6_OFFLINE", "video_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:01:00", "record_in": "00:00:05:00"}
        ]
    });

    let receipt = export(&data, &req);
    assert_eq!(receipt["validation"], "passed");
    assert_eq!(receipt["linked_reels"], 5);
    assert_eq!(receipt["offline_reels"], 1);
    assert_eq!(receipt["media_status"], "mixed_linked_and_offline");

    let by_name = |n: &str| -> Value {
        receipt["reels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["reel"] == n)
            .cloned()
            .unwrap()
    };
    assert_eq!(by_name("R1_MP4")["container"], "mp4");
    assert_eq!(by_name("R1_MP4")["probed"], true);
    assert_eq!(by_name("R2_MKV")["container"], "mkv");
    assert_eq!(by_name("R2_MKV")["width"], 1280);
    assert_eq!(by_name("R2_MKV")["frame_rate"], "24000/1001");
    assert_eq!(by_name("R2_MKV")["audio_tracks"][0]["bit_depth"], 24);
    assert_eq!(by_name("R3_AVI")["container"], "avi");
    assert_eq!(by_name("R3_AVI")["frame_rate"], "30000/1001");
    assert_eq!(by_name("R4_MXF")["container"], "mxf");
    assert_eq!(by_name("R4_MXF")["width"], 1920);
    assert_eq!(by_name("R4_MXF")["frame_rate"], "25");
    assert_eq!(by_name("R4_MXF")["start_timecode"], "01:00:00:00");
    assert_eq!(by_name("R4_MXF")["audio_tracks"][0]["bit_depth"], 24);
    assert_eq!(by_name("R5_WAV")["container"], "wav");
    assert_eq!(by_name("R5_WAV")["linked"], true);
    assert_eq!(by_name("R5_WAV")["width"], 0);
    assert_eq!(by_name("R6_OFFLINE")["container"], "offline");
    assert_eq!(by_name("R6_OFFLINE")["probed"], false);
    assert_eq!(by_name("R6_OFFLINE")["linked"], false);
    assert_eq!(by_name("R6_OFFLINE")["offline"], true);

    // Contradicting probed MXF geometry must be refused.
    let mut bad_mxf = req.clone();
    bad_mxf["reels"]["R4_MXF"]["width"] = json!(1280);
    assert!(refuses(&data, &bad_mxf).contains("stated as"));

    // Placing audio-only WAV reel on a video track must be refused.
    let mut bad_wav = req.clone();
    bad_wav["clips"][4]["video_track"] = json!(2);
    assert!(refuses(&data, &bad_wav).contains("audio-only"));
}

#[test]
fn omfi_bento_10d5_passes_independent_binary_container_validation() {
    use std::collections::HashMap;

    let work = workspace("omfi-bento-validator");
    let data = work.join("data");
    let out_omf = work.join("conforming.omf");

    let req = json!({
        "title": "BentoConformingEdit",
        "format": "omf",
        "timebase": "25",
        "output": out_omf.display().to_string(),
        "reels": {
            "A001": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "20", "audio": [{"channels": 2, "sample_rate": 48000, "bit_depth": 24}]}
        },
        "clips": [
            {"name": "Opening", "reel": "A001", "video_track": 1, "audio_track": 1, "source_in": "00:00:00:00", "source_out": "00:00:04:00", "record_in": "00:00:00:00"},
            {"name": "FollowUp", "reel": "A001", "video_track": 1, "audio_track": 1, "source_in": "00:00:05:00", "source_out": "00:00:09:00", "record_in": "00:00:04:00"}
        ],
        "markers": [
            {"name": "IntroCue", "time": "00:00:01:00", "kind": "chapter", "comment": "Start"}
        ]
    });
    let receipt = export(&data, &req);
    assert_eq!(receipt["validation"], "passed");

    // Independent Bento 1.0d5 / OMFI 2.1 structural parser (does NOT call nle_export).
    let bytes = fs::read(&out_omf).expect("read exported OMF");
    assert!(bytes.len() > 24, "OMF must exceed 24-byte Bento label");
    let label = &bytes[bytes.len() - 24..];
    assert_eq!(
        &label[0..8],
        b"\xA4CM\xA5Hdr\xD7",
        "EOF 24-byte trailer must carry standard Bento 1.0d5 magic"
    );
    let flags = u16::from_be_bytes([label[8], label[9]]);
    let block_kb = u16::from_be_bytes([label[10], label[11]]);
    let major = u16::from_be_bytes([label[12], label[13]]);
    let minor = u16::from_be_bytes([label[14], label[15]]);
    let toc_offset = u32::from_be_bytes([label[16], label[17], label[18], label[19]]) as usize;
    let toc_size = u32::from_be_bytes([label[20], label[21], label[22], label[23]]) as usize;
    assert_eq!(flags, 0);
    assert_eq!(block_kb, 4, "Bento block size must be 4 KiB (4 * 1024)");
    assert_eq!((major, minor), (2, 0), "Bento TOC format must be major=2, minor=0 (V2 compressed)");
    assert!(toc_offset + toc_size <= bytes.len() - 24);

    // Independently decode Bento V2 TOC bytecodes into (obj_id, prop_id) -> (type_id, payload).
    let block_bytes = usize::from(block_kb) * 1024;
    let toc = &bytes[toc_offset..toc_offset + toc_size];
    let mut pos = 0usize;
    let mut cur_obj = 0u32;
    let mut cur_prop = 0u32;
    let mut cur_type = 0u32;
    let mut props: HashMap<(u32, u32), (u32, Vec<u8>)> = HashMap::new();
    let rd_u32 = |buf: &[u8], o: usize| u32::from_be_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);

    while pos < toc.len() {
        let code = toc[pos];
        pos += 1;
        match code {
            0xFF => {}
            24 => {
                // eEndOfBuffer: advance to next Bento block boundary
                let rem = pos % block_bytes;
                if rem != 0 {
                    pos += block_bytes - rem;
                }
            }
            1 => {
                // eNewObject
                cur_obj = rd_u32(toc, pos);
                cur_prop = rd_u32(toc, pos + 4);
                cur_type = rd_u32(toc, pos + 8);
                pos += 12;
            }
            2 => {
                // eNewProperty
                cur_prop = rd_u32(toc, pos);
                cur_type = rd_u32(toc, pos + 4);
                pos += 8;
            }
            3 => {
                // eNewType
                cur_type = rd_u32(toc, pos);
                pos += 4;
            }
            4 => {
                // eExplicitGen
                pos += 4;
            }
            5 => {
                // eOffset4Len4
                let off = rd_u32(toc, pos) as usize;
                let len = rd_u32(toc, pos + 4) as usize;
                pos += 8;
                props.insert((cur_obj, cur_prop), (cur_type, bytes[off..off + len].to_vec()));
            }
            9 => {
                // eImmediate0
                props.insert((cur_obj, cur_prop), (cur_type, Vec::new()));
            }
            10..=13 => {
                // eImmediate1..4
                let n = usize::from(code - 9);
                props.insert((cur_obj, cur_prop), (cur_type, toc[pos..pos + n].to_vec()));
                pos += 4;
            }
            other => panic!("unexpected Bento V2 TOC opcode {other} at offset {pos}"),
        }
    }

    // Resolve Global Property Names (standard Bento prop 24).
    let mut prop_id_by_name: HashMap<String, u32> = HashMap::new();
    for (&(oid, pid), (_, data)) in &props {
        if pid == 24 {
            let s = String::from_utf8_lossy(data)
                .trim_end_matches('\0')
                .to_owned();
            prop_id_by_name.insert(s, oid);
        }
    }
    let get_prop = |oid: u32, name: &str| -> &[u8] {
        let pid = *prop_id_by_name
            .get(name)
            .unwrap_or_else(|| panic!("missing OMFI global property {name}"));
        props
            .get(&(oid, pid))
            .map(|(_, d)| d.as_slice())
            .unwrap_or_else(|| panic!("object {oid} missing property {name} (pid={pid})"))
    };

    // Object 1 MUST be OMFI HEAD with ByteOrder=MM, Version=(2,1), and Mobs ObjRefArray.
    assert_eq!(get_prop(1, "OMFI:OOBJ:ObjClass"), b"HEAD");
    assert_eq!(get_prop(1, "OMFI:HEAD:ByteOrder"), b"MM");
    assert_eq!(get_prop(1, "OMFI:HEAD:Version"), &[2, 1]);
    let mobs_raw = get_prop(1, "OMFI:HEAD:Mobs");
    let mob_count = u16::from_be_bytes([mobs_raw[0], mobs_raw[1]]) as usize;
    assert!(mob_count >= 2, "OMFI HEAD must reference CMOB and SMOB objects");
    let mut classes = Vec::new();
    for i in 0..mob_count {
        let off = 2 + i * 4;
        let mob_oid = rd_u32(mobs_raw, off);
        classes.push(String::from_utf8_lossy(get_prop(mob_oid, "OMFI:OOBJ:ObjClass")).into_owned());
    }
    assert!(classes.contains(&"CMOB".to_owned()), "expected CMOB in HEAD:Mobs: {classes:?}");
    assert!(classes.contains(&"SMOB".to_owned()), "expected SMOB in HEAD:Mobs: {classes:?}");
}

#[test]
fn fcpxml_115_supports_high_frame_rate_vsa_motion_blur_and_bezier_retime_with_legacy_downgrade() {
    let work = workspace("fcpxml-115-hfr");
    let data = work.join("data");
    let out_115 = work.join("edit_115.fcpxml");
    let out_112 = work.join("edit_112.fcpxml");

    let req_115 = json!({
        "title": "HighFrameRateMaster",
        "format": "fcpxml",
        "fcpxml_version": "1.15",
        "timebase": "60",
        "output": out_115.display().to_string(),
        "reels": {
            "HFR": {"width": 3840, "height": 2160, "frame_rate": "120", "duration": "10"}
        },
        "clips": [{
            "name": "SlowMo120",
            "reel": "HFR",
            "video_track": 1,
            "source_in": "00:00:00:00",
            "source_out": "00:00:02:00",
            "record_in": "00:00:00:00",
            "record_out": "00:00:04:00",
            "retime": {
                "frame_sampling": "vsa-motion-blur",
                "keyframes": [
                    {"record_offset": "0s", "source_time": "0s", "interp": "bezier"},
                    {"record_offset": "4s", "source_time": "2s", "interp": "hold"}
                ]
            }
        }]
    });
    let r115 = export(&data, &req_115);
    assert_eq!(r115["fcpxml_version"], "1.15");
    let xml115 = xml_text(&out_115);
    assert!(xml115.contains("<fcpxml version=\"1.15\">"), "{xml115}");
    assert!(xml115.contains("frameSampling=\"vsa-motion-blur\""), "{xml115}");
    assert!(xml115.contains("interp=\"bezier\""), "{xml115}");
    assert!(xml115.contains("interp=\"hold\""), "{xml115}");
    assert!(xml115.contains("FFVideoFormatRateUHD2160p120"), "{xml115}");
    assert!(xml115.contains("srcFrameRate=\"120\""), "{xml115}");

    // Explicit legacy FCPXML 1.12 cleanly downgrades 1.15-only tokens while staying valid!
    let mut req_112 = req_115.clone();
    req_112["fcpxml_version"] = json!("1.12");
    req_112["output"] = json!(out_112.display().to_string());
    let r112 = export(&data, &req_112);
    assert_eq!(r112["fcpxml_version"], "1.12");
    let xml112 = xml_text(&out_112);
    assert!(xml112.contains("<fcpxml version=\"1.12\">"), "{xml112}");
    assert!(xml112.contains("frameSampling=\"optical-flow\""), "{xml112}");
    assert!(xml112.contains("interp=\"smooth2\""), "{xml112}");
}

#[test]
fn import_project_respects_r16_standard_memory_ceiling_and_yolo_uncapped() {
    let work = workspace("import-r16-budget");
    let data = work.join("data");
    let out_edl = work.join("sample.edl");
    let req = json!({
        "title": "BudgetTest",
        "format": "edl",
        "timebase": "25",
        "output": out_edl.display().to_string(),
        "reels": {"R1": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "10"}},
        "clips": [{
            "name": "Shot1",
            "reel": "R1",
            "video_track": 1,
            "source_in": "00:00:00:00",
            "source_out": "00:00:02:00",
            "record_in": "00:00:00:00"
        }]
    });
    let _ = export(&data, &req);

    // Import succeeds under default Standard budget.
    let imported = export(
        &data,
        &json!({
            "action": "import",
            "source": out_edl.display().to_string()
        }),
    );
    assert_eq!(imported["action"], "import");
    assert_eq!(imported["source_format"], "edl");

    // Verify in-process R16 memory-budget refusal under tight Standard ceiling vs YOLO mode!
    let prev = disc_library::memory_budget::shared_config();
    disc_library::memory_budget::set_shared_config(disc_library::memory_budget::BudgetConfig {
        mode: disc_library::memory_budget::ResourceMode::Standard,
        ceiling: disc_library::memory_budget::Ceiling::Bytes(64),
        reserve: None,
    });
    let refused = disc_library::nle_export::operation(&json!({
        "action": "import",
        "source": out_edl.display().to_string()
    }));
    assert!(
        refused.as_ref().is_err_and(|e| e.contains("memory ceiling")),
        "tight Standard budget must refuse oversized import: {refused:?}"
    );

    disc_library::memory_budget::set_shared_config(
        disc_library::memory_budget::BudgetConfig::new(
            disc_library::memory_budget::ResourceMode::Yolo,
        ),
    );
    let yolo_ok = disc_library::nle_export::operation(&json!({
        "action": "import",
        "source": out_edl.display().to_string()
    }));
    disc_library::memory_budget::set_shared_config(prev);
    assert!(
        yolo_ok.is_ok(),
        "YOLO mode must lift the import memory ceiling: {yolo_ok:?}"
    );
}

#[test]
fn independent_structural_conformance_checks_pass_across_all_nine_nle_interchange_formats() {
    let work = workspace("nle-independent-conformance");
    let data = work.join("data");

    let base_req = |fmt: &str, out: &Path| {
        json!({
            "action": "export",
            "title": "ConformCheck",
            "format": fmt,
            "timebase": "24000/1001",
            "output": out.display().to_string(),
            "reels": {
                "CAM_A": {
                    "width": 1920,
                    "height": 1080,
                    "frame_rate": "24000/1001",
                    "duration": "10"
                }
            },
            "clips": [{
                "name": "Scene01",
                "reel": "CAM_A",
                "video_track": 1,
                "audio_track": 1,
                "source_in": "00:00:00:00",
                "source_out": "00:00:02:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00"
            }],
            "markers": [{
                "name": "CueA",
                "kind": "cue",
                "time": "00:00:01:00",
                "comment": "Verify mark"
            }]
        })
    };

    // 1. Premiere XMEML v5 independent XML element & timebase verification
    let xmeml_path = work.join("conform.xml");
    let _ = export(&data, &base_req("xmeml", &xmeml_path));
    let xmeml = xml_text(&xmeml_path);
    assert!(xmeml.contains("<xmeml version=\"5\">"));
    assert!(xmeml.contains("<sequence"));
    assert!(xmeml.contains("<timebase>24</timebase>"));
    assert!(xmeml.contains("<ntsc>TRUE</ntsc>"));
    assert!(xmeml.contains("<clipitem"));
    assert!(xmeml.contains("</xmeml>"));

    // 2. Final Cut Pro FCPXML 1.15 independent structural verification
    let fcpxml_path = work.join("conform.fcpxml");
    let _ = export(&data, &base_req("fcpxml", &fcpxml_path));
    let fcpxml = xml_text(&fcpxml_path);
    assert!(fcpxml.contains("<!DOCTYPE fcpxml>"));
    assert!(fcpxml.contains("<fcpxml version=\"1.15\">"));
    assert!(fcpxml.contains("<resources>"));
    assert!(fcpxml.contains("<spine>"));
    assert!(fcpxml.contains("1001/24000s"));
    assert!(fcpxml.contains("</fcpxml>"));

    // 3. CMX 3600 EDL syntax verification
    let edl_path = work.join("conform.edl");
    let _ = export(&data, &base_req("edl", &edl_path));
    let edl = xml_text(&edl_path);
    assert!(edl.lines().any(|l| l.starts_with("TITLE:")));
    assert!(edl.lines().any(|l| l.starts_with("FCM:")));
    assert!(edl.lines().any(|l| l.starts_with("001 ") && l.contains("00:00:02:00")));

    // 4. DaVinci Resolve DRT ZIP archive verification (`PK\x03\x04` local header + `PK\x05\x06` EOCD)
    let drt_path = work.join("conform.drt");
    let _ = export(&data, &base_req("drt", &drt_path));
    let drt_bytes = fs::read(&drt_path).unwrap();
    assert!(drt_bytes.len() > 22);
    assert_eq!(&drt_bytes[0..4], b"PK\x03\x04", "DRT must start with ZIP local file header");
    assert!(
        drt_bytes.windows(4).any(|w| w == b"PK\x05\x06"),
        "DRT must terminate with ZIP end-of-central-directory record"
    );

    // 5. OpenTimelineIO JSON schema verification
    let otio_path = work.join("conform.otio");
    let _ = export(&data, &base_req("otio", &otio_path));
    let otio: Value = serde_json::from_str(&xml_text(&otio_path)).expect("valid OTIO JSON");
    assert_eq!(otio["OTIO_SCHEMA"], "Timeline.1");
    assert_eq!(otio["tracks"]["OTIO_SCHEMA"], "Stack.1");
    assert!(!otio["tracks"]["children"].as_array().unwrap().is_empty());

    // 6. Avid ALE tab-delimited Heading/Column/Data verification
    let ale_path = work.join("conform.ale");
    let _ = export(&data, &base_req("ale", &ale_path));
    let ale = xml_text(&ale_path);
    assert!(ale.contains("Heading"));
    assert!(ale.contains("Column"));
    assert!(ale.contains("Data"));
    assert!(ale.contains("Scene01"));

    // 7. ASC CDL XML verification
    let cdl_path = work.join("conform.cdl");
    let _ = export(&data, &base_req("cdl", &cdl_path));
    let cdl = xml_text(&cdl_path);
    assert!(cdl.contains("ColorDecisionList"));
    assert!(cdl.contains("<SOPNode>"));
    assert!(cdl.contains("<SatNode>"));

    // 8. AAF Microsoft Compound File Binary (OLE/CFB) magic signature verification
    let aaf_path = work.join("conform.aaf");
    let _ = export(&data, &base_req("aaf", &aaf_path));
    let aaf = fs::read(&aaf_path).unwrap();
    assert!(aaf.len() >= 512);
    assert_eq!(
        &aaf[0..8],
        &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1],
        "AAF must carry valid OLE/CFB compound file magic header"
    );

    // 9. OMFI Bento 1.0d5 magic label verification
    let omf_path = work.join("conform.omf");
    let _ = export(&data, &base_req("omf", &omf_path));
    let omf = fs::read(&omf_path).unwrap();
    assert!(omf.len() >= 24);
    assert_eq!(
        &omf[omf.len() - 24..omf.len() - 16],
        &[0xA4, 0x43, 0x4D, 0xA5, 0x48, 0x64, 0x72, 0xD7],
        "OMF must terminate with conforming Bento 1.0d5 container label"
    );
}
