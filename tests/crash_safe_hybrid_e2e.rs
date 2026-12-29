//! End-to-end coverage of the crash-safe hybrid MP4 delivery.
//!
//! The delivery pipeline records through the crash-safe hybrid writer: every
//! group of pictures is flushed as a durable fragment, a run that ends
//! cleanly leaves a standard faststart file, and a run interrupted by a
//! crash leaves fragments that the `crash_safe_recover` operation finishes
//! into a standard file. Every leg here runs the shipped binary over a real
//! MPEG-2 source built by the product's own generator - no mocks, and no
//! program outside the package is started.

use serde_json::{json, Value};
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime},
};

/// The pictures a killed run must have delivered before the process dies.
/// The portable profile's group of pictures is one second long, so at any
/// rate the product carries the first fragments are durable well before
/// this count is reached.
const KILL_AFTER_DELIVERIES: u64 = 150;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::current_dir()
        .unwrap()
        .join("bloat/tmp")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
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

fn generate_source(dir: &Path, name: &str, frames: u32) -> PathBuf {
    let source = dir.join(name);
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: frames,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    source
}

/// The boxes of one container level, in file order: kind, body offset, body
/// length. A file that does not end on a box boundary is refused when
/// `strict`; otherwise the bytes a crash left of the final box are reported
/// as that box's surviving body.
fn box_walk(data: &[u8], strict: bool) -> Vec<([u8; 4], usize, usize)> {
    let mut result = Vec::new();
    let mut at = 0;
    while at < data.len() {
        if data.len() - at < 8 {
            assert!(
                strict,
                "the file ends with {} unnamed bytes",
                data.len() - at
            );
            break;
        }
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if size >= 8 && size <= data.len() - at {
            result.push((data[at + 4..at + 8].try_into().unwrap(), at + 8, size - 8));
            at += size;
        } else if strict {
            panic!(
                "a box of {size} bytes overruns the {} bytes that remain",
                data.len() - at
            );
        } else {
            result.push((
                data[at + 4..at + 8].try_into().unwrap(),
                at + 8,
                data.len() - at - 8,
            ));
            break;
        }
    }
    result
}

fn top_kinds(data: &[u8], strict: bool) -> Vec<[u8; 4]> {
    box_walk(data, strict)
        .into_iter()
        .map(|(kind, _, _)| kind)
        .collect()
}

fn find<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    box_walk(data, false)
        .into_iter()
        .find(|(box_kind, _, _)| *box_kind == *kind)
        .map(|(_, offset, len)| &data[offset..offset + len])
}

/// The sample count of the first track, read from its sample size table.
fn first_track_samples(data: &[u8]) -> u64 {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    let trak = box_walk(moov, false)
        .into_iter()
        .find(|(kind, _, _)| *kind == *b"trak")
        .map(|(_, offset, len)| &moov[offset..offset + len])
        .expect("the movie header carries a track");
    let mut current = trak;
    for kind in [b"mdia", b"minf", b"stbl"] {
        current = find(current, kind).expect("the track carries its media boxes");
    }
    let stsz = find(current, b"stsz").expect("the track carries a sample size table");
    u64::from(u32::from_be_bytes(stsz[8..12].try_into().unwrap()))
}

/// A delivery that runs to completion is a standard faststart file: the type
/// box first, the movie header ahead of the media data, and no fragments.
#[test]
fn a_finished_delivery_is_a_standard_faststart_file() {
    let dir = scratch("crash-safe-finished");
    let source = generate_source(&dir, "source.m2v", 60);
    let output = dir.join("delivery.mp4");
    let receipt = cli(
        &dir,
        &[
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "portable",
        ],
    );
    let pictures = receipt["pictures"]
        .as_u64()
        .expect("the receipt counts pictures");
    assert_eq!(pictures, 60, "{receipt}");

    let bytes = fs::read(&output).unwrap();
    let kinds = top_kinds(&bytes, true);
    assert_eq!(kinds[0], *b"ftyp", "the type box leads the file: {kinds:?}");
    let moov_at = kinds
        .iter()
        .position(|kind| *kind == *b"moov")
        .expect("the finished file carries a movie header");
    let mdat_at = kinds
        .iter()
        .position(|kind| *kind == *b"mdat")
        .expect("the finished file carries media data");
    assert!(moov_at < mdat_at, "the movie header precedes the media");
    assert!(
        !kinds.contains(&*b"moof"),
        "a finished delivery holds no fragments: {kinds:?}"
    );
    assert_eq!(first_track_samples(&bytes), pictures);

    let decoded = dir.join("decoded.mp4");
    let verified = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &output, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        verified["frames"]
            .as_u64()
            .expect("the decode leg counts frames"),
        pictures
    );
}

/// A recording interrupted mid-run leaves durable fragments behind; the
/// crash_safe_recover operation finishes them into a standard file, leaves
/// every bystander alone, and is idempotent on a second pass.
#[test]
fn an_interrupted_delivery_is_finished_by_the_operation() {
    let dir = scratch("crash-safe-interrupted");

    // A finished recording stands beside the interrupted one: the directory
    // scan must report it truthfully and leave it exactly as it is.
    let bystander_source = generate_source(&dir, "bystander-source.m2v", 12);
    let bystander = dir.join("bystander.mp4");
    let bystander_receipt = cli(
        &dir,
        &[
            "--pipeline",
            bystander_source.to_str().unwrap(),
            bystander.to_str().unwrap(),
            "portable",
        ],
    );
    assert!(
        bystander_receipt["pictures"].as_u64().unwrap_or(0) > 0,
        "{bystander_receipt}"
    );
    let bystander_before = fs::read(&bystander).unwrap();
    fs::write(dir.join("notes.txt"), "not a recording\n").unwrap();

    // A long run, interrupted by killing the process while it is still
    // delivering pictures.
    let source = generate_source(&dir, "long.m2v", 600);
    let interrupted = dir.join("interrupted.mp4");
    let mut child = process(&dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            interrupted.to_str().unwrap(),
            "portable",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let mut transcript: Vec<String> = Vec::new();
    let mut deliveries = 0u64;
    let mut killed = false;
    while {
        line.clear();
        reader.read_line(&mut line).unwrap() > 0
    } {
        transcript.push(line.clone());
        if line.contains("Delivering the pictures") {
            deliveries += 1;
            if deliveries >= KILL_AFTER_DELIVERIES {
                killed = true;
                break;
            }
        }
    }
    assert!(
        killed,
        "the run ended after {deliveries} pictures without reaching the kill point; \
         the transcript ends: {:?}",
        transcript.iter().rev().take(5).collect::<Vec<_>>()
    );
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(
        !status.success(),
        "the process was expected to die mid-run, not finish on its own"
    );

    // The interrupted file is a hybrid file: its type box leads, and the
    // flushed groups of pictures sit behind it as fragments.
    let bytes = fs::read(&interrupted).unwrap();
    let kinds = top_kinds(&bytes, false);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the interrupted file keeps its type box"
    );
    let fragments = kinds.iter().filter(|kind| **kind == *b"moof").count();
    assert!(
        fragments >= 1,
        "the interrupted run left no fragments among {} boxes: {kinds:?}",
        kinds.len()
    );

    // The operation finishes the directory's recordings and reports each.
    let receipt = cli(
        &dir,
        &["--crash-safe-recover", &json!({"path": &dir}).to_string()],
    );
    assert_eq!(
        receipt["recovered"]
            .as_u64()
            .expect("the receipt counts recovered files"),
        1,
        "{receipt}"
    );
    let files = receipt["files"]
        .as_array()
        .expect("the receipt lists the recordings");
    assert_eq!(files.len(), 2, "{receipt}");
    assert!(
        files[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("bystander.mp4"),
        "{receipt}"
    );
    assert_eq!(files[0]["recovered"].as_bool(), Some(false));
    assert_eq!(files[0]["fragments"].as_u64(), Some(0));
    assert!(
        files[1]["path"]
            .as_str()
            .unwrap()
            .ends_with("interrupted.mp4"),
        "{receipt}"
    );
    assert_eq!(files[1]["recovered"].as_bool(), Some(true));
    assert!(
        files[1]["fragments"].as_u64().unwrap_or(0) >= 1,
        "{receipt}"
    );
    let samples = files[1]["tracks"][0]["samples"]
        .as_u64()
        .expect("the recovered recording holds pictures");
    assert!(samples >= 1, "{receipt}");
    assert!(
        files[1]["tracks"][0]["keyframes"].as_u64().unwrap_or(0) >= 1,
        "{receipt}"
    );

    // The bystander and the note file were left alone.
    assert_eq!(
        fs::read(&bystander).unwrap(),
        bystander_before,
        "the finished bystander was left exactly as it was"
    );
    assert_eq!(
        fs::read_to_string(dir.join("notes.txt")).unwrap(),
        "not a recording\n"
    );

    // The recovered file is a standard faststart file holding every sample
    // recovery carried forward.
    let recovered = fs::read(&interrupted).unwrap();
    let kinds = top_kinds(&recovered, true);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the recovered file leads with its type box"
    );
    assert!(
        !kinds.contains(&*b"moof"),
        "the recovered file holds no fragments: {kinds:?}"
    );
    let moov_at = kinds
        .iter()
        .position(|kind| *kind == *b"moov")
        .expect("the recovered file carries a movie header");
    let mdat_at = kinds
        .iter()
        .position(|kind| *kind == *b"mdat")
        .expect("the recovered file carries media data");
    assert!(moov_at < mdat_at, "the movie header precedes the media");
    assert_eq!(first_track_samples(&recovered), samples);

    // A second pass finds nothing left to recover and changes no bytes.
    let second = cli(
        &dir,
        &["--crash-safe-recover", &json!({"path": &dir}).to_string()],
    );
    assert_eq!(second["recovered"].as_u64(), Some(0), "{second}");
    let files = second["files"]
        .as_array()
        .expect("the receipt lists the recordings");
    assert_eq!(files.len(), 2, "{second}");
    assert_eq!(files[0]["recovered"].as_bool(), Some(false));
    assert_eq!(files[0]["fragments"].as_u64(), Some(0));
    assert_eq!(files[1]["recovered"].as_bool(), Some(false));
    assert_eq!(files[1]["fragments"].as_u64(), Some(0));
    assert_eq!(
        fs::read(&interrupted).unwrap(),
        recovered,
        "the second pass changed no bytes"
    );

    // The recovered recording decodes through the shipped picture path.
    let decoded = dir.join("recovered-decoded.mp4");
    let verified = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &interrupted, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        verified["frames"]
            .as_u64()
            .expect("the decode leg counts frames"),
        samples
    );
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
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

    fn call(&self, name: &str, arguments: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let res = self.call(name, arguments);
        assert_eq!(res["isError"], false, "RPC {name} failed: {res}");
        res["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn write_test_wav(path: &Path, seconds: u32) {
    let sample_rate = 8_000u32;
    let total_samples = sample_rate * seconds;
    let data_bytes = total_samples * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total_samples {
        let s =
            ((i as f32 * 440.0 * std::f32::consts::TAU / sample_rate as f32).sin() * 8000.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, wav).unwrap();
}

/// First video track duration in milliseconds, read from `mdhd`.
fn first_track_duration_ms(data: &[u8]) -> u64 {
    let moov = find(data, b"moov").expect("moov");
    let trak = box_walk(moov, false)
        .into_iter()
        .find(|(kind, _, _)| *kind == *b"trak")
        .map(|(_, offset, len)| &moov[offset..offset + len])
        .expect("trak");
    let mdia = find(trak, b"mdia").expect("mdia");
    let mdhd = find(mdia, b"mdhd").expect("mdhd");
    if mdhd[0] == 1 {
        let timescale = u32::from_be_bytes(mdhd[20..24].try_into().unwrap()) as u64;
        let duration = u64::from_be_bytes(mdhd[24..32].try_into().unwrap());
        duration * 1000 / timescale.max(1)
    } else {
        let timescale = u32::from_be_bytes(mdhd[12..16].try_into().unwrap()) as u64;
        let duration = u32::from_be_bytes(mdhd[16..20].try_into().unwrap()) as u64;
        duration * 1000 / timescale.max(1)
    }
}

/// P1: Growing replay retention preserves saved `replay.budget_bytes` and active
/// Basic/Professional mode, and `replay.retention_seconds` / `replay.budget_bytes`
/// live-adjust via both `--settings-set` and `--serve` RPC without clobbering each other.
#[test]
fn replay_retention_growth_preserves_budget_and_mode_and_live_settings_adjust() {
    let dir = scratch("replay-p1-settings");
    let wav = dir.join("tone.wav");
    write_test_wav(&wav, 2);

    cli(&dir, &["--settings-set", "capture.mode=basic"]);
    cli(&dir, &["--settings-set", "replay.budget_bytes=8388608"]);
    cli(&dir, &["--settings-set", "replay.retention_seconds=5"]);

    let got_sec = cli(&dir, &["--settings-get", "replay.retention_seconds"]);
    assert_eq!(got_sec["value"], json!(5), "{got_sec}");
    let got_ms = cli(&dir, &["--settings-get", "replay.retention_ms"]);
    assert_eq!(got_ms["value"], json!(5000), "{got_ms}");
    let got_budget = cli(&dir, &["--settings-get", "replay.budget_bytes"]);
    assert_eq!(got_budget["value"], json!(8_388_608), "{got_budget}");

    let server = Serve::start(&dir);
    let initial = server.structured("studio_status", json!({}));
    assert_eq!(
        initial["replay"]["mode"],
        json!("Standard Mode"),
        "{initial}"
    );
    assert_eq!(initial["replay"]["retention_ms"], json!(5_000), "{initial}");
    assert_eq!(
        initial["replay"]["retention_seconds"],
        json!(5),
        "{initial}"
    );
    assert_eq!(
        initial["replay"]["budget_bytes"],
        json!(8_388_608),
        "{initial}"
    );

    // Growing retention via replay_save must preserve Basic mode and 8 MiB budget.
    let saved = server.structured(
        "replay_save",
        json!({"duration_seconds": 12, "name": "grow-basic", "source_wav": wav}),
    );
    assert_eq!(saved["retention_grown"], json!(true), "{saved}");
    assert_eq!(saved["mode"], json!("Standard Mode"), "{saved}");

    let after_grow = server.structured("studio_status", json!({}));
    assert_eq!(
        after_grow["replay"]["mode"],
        json!("Standard Mode"),
        "{after_grow}"
    );
    assert_eq!(
        after_grow["replay"]["budget_bytes"],
        json!(8_388_608),
        "{after_grow}"
    );
    assert_eq!(
        after_grow["replay"]["retention_ms"],
        json!(12_000),
        "{after_grow}"
    );

    // Live-adjusting budget via CLI `--settings-set` must not clobber grown retention or mode.
    cli(&dir, &["--settings-set", "replay.budget_bytes=4194304"]);
    let after_cli_budget = server.structured("studio_status", json!({}));
    assert_eq!(
        after_cli_budget["replay"]["mode"],
        json!("Standard Mode"),
        "{after_cli_budget}"
    );
    assert_eq!(
        after_cli_budget["replay"]["budget_bytes"],
        json!(4_194_304),
        "{after_cli_budget}"
    );
    assert_eq!(
        after_cli_budget["replay"]["retention_ms"],
        json!(12_000),
        "{after_cli_budget}"
    );

    // Live-adjusting retention via RPC `settings_set` must not clobber budget or mode.
    let rpc_ret = server.structured(
        "settings_set",
        json!({"key": "replay.retention_seconds", "value": 6}),
    );
    assert_eq!(rpc_ret["value"], json!(6), "{rpc_ret}");
    let after_rpc_ret = server.structured("studio_status", json!({}));
    assert_eq!(
        after_rpc_ret["replay"]["mode"],
        json!("Standard Mode"),
        "{after_rpc_ret}"
    );
    assert_eq!(
        after_rpc_ret["replay"]["retention_ms"],
        json!(6_000),
        "{after_rpc_ret}"
    );
    assert_eq!(
        after_rpc_ret["replay"]["retention_seconds"],
        json!(6),
        "{after_rpc_ret}"
    );
    assert_eq!(
        after_rpc_ret["replay"]["budget_bytes"],
        json!(4_194_304),
        "{after_rpc_ret}"
    );

    // Live-adjusting budget via RPC `settings_set` must not clobber retention or mode.
    let rpc_budget = server.structured(
        "settings_set",
        json!({"key": "replay.budget_bytes", "value": 16_777_216}),
    );
    assert_eq!(rpc_budget["value"], json!(16_777_216), "{rpc_budget}");
    let after_rpc_budget = server.structured("studio_status", json!({}));
    assert_eq!(
        after_rpc_budget["replay"]["mode"],
        json!("Standard Mode"),
        "{after_rpc_budget}"
    );
    assert_eq!(
        after_rpc_budget["replay"]["budget_bytes"],
        json!(16_777_216),
        "{after_rpc_budget}"
    );
    assert_eq!(
        after_rpc_budget["replay"]["retention_ms"],
        json!(6_000),
        "{after_rpc_budget}"
    );

    // Switching to Professional mode and growing retention preserves the 16 MiB budget and Professional mode.
    server.structured("studio_set_mode", json!({"mode": "professional"}));
    let pro_grow = server.structured(
        "replay_save",
        json!({"duration_seconds": 20, "name": "grow-pro", "source_wav": wav}),
    );
    assert_eq!(pro_grow["retention_grown"], json!(true), "{pro_grow}");
    assert_eq!(pro_grow["mode"], json!("Professional Mode"), "{pro_grow}");
    let after_pro = server.structured("studio_status", json!({}));
    assert_eq!(
        after_pro["replay"]["mode"],
        json!("Professional Mode"),
        "{after_pro}"
    );
    assert_eq!(
        after_pro["replay"]["budget_bytes"],
        json!(16_777_216),
        "{after_pro}"
    );
    assert_eq!(
        after_pro["replay"]["retention_ms"],
        json!(20_000),
        "{after_pro}"
    );
}

/// P2: Saving replay clips from a long live recording trims tightly to the
/// requested window without doubling duration, and live retention shrinking trims the ring.
#[test]
fn replay_save_trims_live_capture_tightly_to_requested_window() {
    let dir = scratch("replay-p2-window");
    let server = Serve::start(&dir);

    server.structured(
        "scene_new",
        json!({"name": "Stage", "width": 64, "height": 64}),
    );
    server.structured(
        "source_switch",
        json!({"kind": "color", "id": "color", "layer": "Fill"}),
    );
    server.structured("capture_start", json!({"name": "long-run"}));

    // Wait until the live replay ring spans at least 6.5 seconds.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let status = server.structured("studio_status", json!({}));
        let span = status["replay"]["span_ms"].as_u64().unwrap_or(0);
        if span >= 6_500 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "replay ring did not reach 6.5 s span: {status}"
        );
        std::thread::sleep(Duration::from_millis(150));
    }
    server.structured("capture_stop", json!({}));

    // Save 3 s and 5 s clips from the ~6.5 s+ ring: both must be tightly aligned (never ~7-14 s).
    for (req_s, clip_name) in [(3u64, "clip-3s"), (5u64, "clip-5s")] {
        let receipt = server.structured(
            "replay_save",
            json!({"duration_seconds": req_s, "name": clip_name}),
        );
        let dur_ms = receipt["duration_ms"].as_u64().unwrap();
        let req_ms = req_s * 1000;
        assert!(
            dur_ms <= req_ms + 250 && dur_ms >= req_ms.saturating_sub(1_000),
            "requested {req_s} s clip overshot or undershot: {receipt}"
        );
        assert_eq!(receipt["starts_at_keyframe"], json!(true), "{receipt}");

        let saved_path = Path::new(receipt["saved"].as_str().unwrap());
        let bytes = fs::read(saved_path).unwrap();
        let mp4_dur_ms = first_track_duration_ms(&bytes);
        assert!(
            mp4_dur_ms <= req_ms + 400 && mp4_dur_ms >= req_ms.saturating_sub(1_000),
            "saved MP4 track duration {mp4_dur_ms} ms did not match {req_s} s request: {receipt}"
        );

        let decoded = dir.join(format!("{clip_name}-decoded.mp4"));
        let verified = cli(
            &dir,
            &[
                "--video-filters",
                &json!({"source": saved_path, "output": &decoded}).to_string(),
            ],
        );
        assert_eq!(
            verified["frames"], receipt["video_packet_count"],
            "{verified}"
        );
    }

    // Shrinking retention live via RPC must immediately enforce the tighter window on the ring.
    server.structured(
        "settings_set",
        json!({"key": "replay.retention_seconds", "value": 2}),
    );
    let shrunk = server.structured("studio_status", json!({}));
    assert_eq!(shrunk["replay"]["retention_ms"], json!(2_000), "{shrunk}");
    let shrunk_span = shrunk["replay"]["span_ms"].as_u64().unwrap_or(0);
    assert!(
        shrunk_span <= 4_500,
        "expected ring span to shrink near 2 s (+ at most one 2 s GOP), got {shrunk_span} ms: {shrunk}"
    );
}

/// P3: `crash_safe_recover` rejects unknown fields with exit 1 on CLI and
/// `isError: true` on `--serve` RPC (matching `replay_save`).
#[test]
fn crash_safe_recover_rejects_unknown_fields_on_cli_and_rpc() {
    let dir = scratch("crash-safe-p3-unknown");

    let cli_unknown = process(&dir)
        .args([
            "--crash-safe-recover",
            &json!({"path": &dir, "bogus_field": 1}).to_string(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        cli_unknown.status.code(),
        Some(1),
        "CLI must exit 1 on unknown field: {}",
        String::from_utf8_lossy(&cli_unknown.stderr)
    );
    assert!(
        String::from_utf8_lossy(&cli_unknown.stderr).contains("unknown field"),
        "{}",
        String::from_utf8_lossy(&cli_unknown.stderr)
    );

    // Persisted unknown field in studio.json must also be refused without mutating studio.json.
    let studio_path = dir.join("studio.json");
    let bad_studio = r#"{"overrides":{"crash_safe_recover":"{\"unknown_setting\":1}"}}"#;
    fs::write(&studio_path, bad_studio).unwrap();
    let bad_defaults = process(&dir)
        .args(["--crash-safe-recover", &json!({"path": &dir}).to_string()])
        .output()
        .unwrap();
    assert_eq!(bad_defaults.status.code(), Some(1));
    assert_eq!(fs::read_to_string(&studio_path).unwrap(), bad_studio);
    fs::remove_file(&studio_path).unwrap();

    let server = Serve::start(&dir);
    let rpc_recover = server.call(
        "crash_safe_recover",
        json!({"path": &dir, "bogus_field": 1}),
    );
    assert_eq!(rpc_recover["isError"], json!(true), "{rpc_recover}");
    let rpc_recover_text = rpc_recover.to_string();
    assert!(
        rpc_recover_text.contains("bogus_field")
            && (rpc_recover_text.contains("unknown field")
                || rpc_recover_text.contains("Unknown crash_safe_recover field")),
        "{rpc_recover}"
    );

    let rpc_recover_only = server.call("crash_safe_recover", json!({"bogus_field": 1}));
    assert_eq!(
        rpc_recover_only["isError"],
        json!(true),
        "{rpc_recover_only}"
    );
    let wrapped = server.call("crash_safe_recover", json!({"input": {"bogus_field": 1}}));
    assert_eq!(wrapped["isError"], true);
    assert_eq!(
        rpc_recover["content"][0]["text"],
        wrapped["content"][0]["text"]
    );
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    let direct = server.structured("crash_safe_recover", json!({"path": &empty}));
    assert_eq!(direct["files"], json!([]));
    assert_eq!(
        direct,
        server.structured("crash_safe_recover", json!({"input":{"path": &empty}}))
    );

    let rpc_replay = server.call(
        "replay_save",
        json!({"duration_seconds": 5, "bogus_field": 1}),
    );
    assert_eq!(rpc_replay["isError"], json!(true), "{rpc_replay}");
}
