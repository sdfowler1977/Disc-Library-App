//! End-to-end coverage of the crash recovery prompt and the unfinished-recording list.
//!
//! The product journals every recording the moment its container opens, and a
//! run killed mid-delivery leaves that journal naming the unfinished file.
//! Every leg here runs the shipped binary over a real MPEG-2 source built by
//! the product's own generator: the prompt lists the interrupted recording
//! over the command line and the served MCP surface alike, the decision the
//! user takes is carried out on the bytes, and the settings and declaration
//! that drive the prompt hold their shape. The product decodes the result.

use disc_library::dazzle_capture_studio_widgets::canonical_digest;
use serde_json::{json, Value};

#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

/// The pictures a killed run must have delivered before the process dies. The
/// portable profile flushes a durable fragment at every group of pictures, so
/// the first fragments are durable well before this count is reached.
const KILL_AFTER_DELIVERIES: u64 = 60;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("recovery-fixtures")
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
    command.current_dir(dir).env("DISC_LIBRARY_DATA", dir);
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

/// Run one command that must refuse, and return its stderr. The receipt goes
/// to stdout only when a command succeeds; a refusal names the reason on
/// stderr and leaves stdout empty.
fn cli_fail(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        !output.status.success(),
        "{args:?} was expected to refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output.stdout.is_empty(),
        "{args:?} gave a receipt on refusal: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read_json(path: &Path) -> Value {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// The prompt's list answer over the command line.
fn prompt_list(dir: &Path) -> Value {
    cli(
        dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "list"}).to_string(),
        ],
    )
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

/// The handler fourcc and the sample count of every track in the movie header.
fn trak_handlers(data: &[u8]) -> Vec<([u8; 4], u64)> {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    box_walk(moov, false)
        .into_iter()
        .filter(|(kind, _, _)| *kind == *b"trak")
        .map(|(_, offset, len)| {
            let trak = &moov[offset..offset + len];
            let mdia = find(trak, b"mdia").expect("the track carries its media header");
            let hdlr = find(mdia, b"hdlr").expect("the track carries its handler box");
            let handler: [u8; 4] = hdlr[8..12].try_into().unwrap();
            let mut current = mdia;
            for kind in [b"minf", b"stbl"] {
                current = find(current, kind).expect("the track carries its sample boxes");
            }
            let stsz = find(current, b"stsz").expect("the track carries a sample size table");
            let samples = u64::from(u32::from_be_bytes(stsz[8..12].try_into().unwrap()));
            (handler, samples)
        })
        .collect()
}

/// The sample count of the video track, read from its sample size table.
fn video_track_samples(data: &[u8]) -> u64 {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    box_walk(moov, false)
        .into_iter()
        .filter(|(kind, _, _)| *kind == *b"trak")
        .filter_map(|(_, offset, len)| {
            let trak = &moov[offset..offset + len];
            let mdia = find(trak, b"mdia")?;
            let hdlr = find(mdia, b"hdlr")?;
            if hdlr[8..12] != *b"vide" {
                return None;
            }
            let mut current = mdia;
            for kind in [b"minf", b"stbl"] {
                current = find(current, kind)?;
            }
            let stsz = find(current, b"stsz")?;
            Some(u64::from(u32::from_be_bytes(
                stsz[8..12].try_into().unwrap(),
            )))
        })
        .next()
        .expect("the file carries a video track")
}

/// Record a real delivery with a soundtrack and kill the process mid-run,
/// while it is still delivering pictures. The recording is interrupted with a
/// durable fragment or more already on disk and the journal naming it.
fn record_interrupted(dir: &Path, source: &Path, wav: &Path, output: &Path) {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut child = process(dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "portable",
            "--soundtrack",
            wav.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let mut deliveries = 0u64;
    let mut killed = false;
    while {
        line.clear();
        reader.read_line(&mut line).unwrap() > 0
    } {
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
        "the run ended after {deliveries} pictures without reaching the kill point"
    );
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(
        !status.success(),
        "the process was expected to die mid-run, not finish on its own"
    );
    assert!(output.is_file(), "the interrupted recording left no file");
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
            .current_dir(data)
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
        self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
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

/// A recording interrupted mid-delivery is named by the journal, listed with
/// its video and its declared audio track over the command line and the
/// served MCP surface alike, and recovery finishes it into a standard file
/// that keeps every audio track and decodes cleanly.
#[test]
fn an_interrupted_recording_is_listed_and_recovered() {
    let dir = scratch("recording-recovery-interrupted");
    let source = generate_source(&dir, "long.m2v", 600);
    let wav = dir.join("tone.wav");
    write_test_wav(&wav, 2);
    let rec = dir.join("rec").join("rec.mp4");

    record_interrupted(&dir, &source, &wav, &rec);

    // The journal named the recording the moment its container opened.
    let journal = read_json(&dir.join("recording-recovery").join("journal.json"));
    let entries = journal["entries"]
        .as_array()
        .expect("the journal holds entries");
    assert_eq!(entries.len(), 1, "{journal}");
    assert_eq!(entries[0]["path"].as_str(), Some(rec.to_str().unwrap()));
    assert_eq!(entries[0]["container"].as_str(), Some("mp4"));
    assert!(
        entries[0]["session"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "{journal}"
    );
    assert!(
        entries[0]["started_unix_ms"].as_u64().unwrap_or(0) > 0,
        "{journal}"
    );

    // The command line lists the unfinished recording with its tracks.
    let listed = prompt_list(&dir);
    assert_eq!(listed["action"].as_str(), Some("list"), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    assert_eq!(listed["prompt_enabled"].as_bool(), Some(true), "{listed}");
    assert_eq!(
        listed["scan_dirs"],
        json!([dir.to_string_lossy()]),
        "{listed}"
    );
    assert_eq!(
        listed["review_dir"].as_str(),
        Some(
            dir.join("recording-recovery")
                .join("review")
                .to_str()
                .unwrap()
        ),
        "{listed}"
    );
    let recording = &listed["recordings"][0];
    assert_eq!(
        recording["path"].as_str(),
        Some(rec.to_str().unwrap()),
        "{listed}"
    );
    assert_eq!(recording["container"].as_str(), Some("mp4"), "{listed}");
    assert_eq!(recording["state"].as_str(), Some("partial"), "{listed}");
    assert_eq!(recording["video_track"].as_bool(), Some(true), "{listed}");
    assert_eq!(recording["audio_tracks"].as_u64(), Some(1), "{listed}");
    assert_eq!(recording["orphan"].as_bool(), Some(false), "{listed}");
    assert!(
        recording["session"].as_str().is_some_and(|s| !s.is_empty()),
        "{listed}"
    );
    assert!(
        recording["size_bytes"].as_u64().unwrap_or(0) > 0,
        "{listed}"
    );
    assert!(
        recording["duration_ms"].as_u64().unwrap_or(0) > 0,
        "{listed}"
    );
    let tracks = recording["tracks"]
        .as_array()
        .expect("the listing carries tracks");
    assert_eq!(tracks.len(), 2, "{listed}");
    let video = tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("video"))
        .expect("the listing carries the video track");
    let audio = tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("audio"))
        .expect("the listing carries the declared audio track");
    assert_eq!(video["codec"].as_str(), Some("avc1"), "{listed}");
    assert!(video["samples"].as_u64().unwrap_or(0) > 0, "{listed}");
    assert_eq!(audio["codec"].as_str(), Some("mp4a"), "{listed}");
    assert_eq!(
        audio["samples"].as_u64(),
        Some(0),
        "the interrupted run reached no audio samples: {listed}"
    );
    let held_video_samples = video["samples"].as_u64().unwrap();

    // The interrupted file is a hybrid file: its type box leads, its movie
    // header is at the front, and the flushed groups sit behind it as fragments.
    let interrupted = fs::read(&rec).unwrap();
    let kinds = top_kinds(&interrupted, false);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the interrupted file keeps its type box"
    );
    assert!(
        kinds.iter().filter(|kind| **kind == *b"moof").count() >= 1,
        "the interrupted run left no fragments among {} boxes: {kinds:?}",
        kinds.len()
    );

    // The served MCP surface answers the same list through the same engine.
    let server = Serve::start(&dir);
    let rpc = server.structured(
        "recording_recovery_prompt",
        json!({"input": {"action": "list"}}),
    );
    assert_eq!(rpc, listed, "the served list differs from the command line");
    let direct = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(direct["count"].as_u64(), Some(1), "{direct}");
    assert_eq!(
        direct["recordings"][0]["state"].as_str(),
        Some("partial"),
        "{direct}"
    );
    drop(server);

    // Recovery finishes the recording into a standard file of its own container.
    let recovered = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": rec.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(recovered["action"].as_str(), Some("recover"), "{recovered}");
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["state"].as_str(),
        Some("finalized"),
        "{recovered}"
    );
    assert_eq!(recovered["container"].as_str(), Some("mp4"), "{recovered}");
    assert_eq!(
        recovered["video_track"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert_eq!(recovered["audio_tracks"].as_u64(), Some(1), "{recovered}");
    assert_eq!(
        recovered["journal_cleared"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert!(
        recovered["size_bytes"].as_u64().unwrap_or(0) > 0,
        "{recovered}"
    );
    let recovered_tracks = recovered["tracks"]
        .as_array()
        .expect("the receipt carries tracks");
    let recovered_audio = recovered_tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("audio"))
        .expect("recovery preserves the declared audio track");
    assert_eq!(
        recovered_audio["codec"].as_str(),
        Some("mp4a"),
        "{recovered}"
    );
    assert_eq!(recovered_audio["samples"].as_u64(), Some(0), "{recovered}");

    // The recovered file is a standard faststart file holding every sample the
    // fragments carried, and the declared audio track survives beside it.
    let bytes = fs::read(&rec).unwrap();
    let kinds = top_kinds(&bytes, true);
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
    let handlers = trak_handlers(&bytes);
    assert_eq!(
        handlers.len(),
        2,
        "the recovered file carries both tracks: {handlers:?}"
    );
    let video_samples = handlers
        .iter()
        .find(|(handler, _)| *handler == *b"vide")
        .map(|(_, samples)| *samples)
        .expect("the recovered file carries the video track");
    let audio_samples = handlers
        .iter()
        .find(|(handler, _)| *handler == *b"soun")
        .map(|(_, samples)| *samples)
        .expect("the recovered file carries the audio track");
    assert_eq!(video_samples, held_video_samples, "recovery lost pictures");
    assert_eq!(
        audio_samples, 0,
        "the audio track holds the samples it was given"
    );
    assert_eq!(video_track_samples(&bytes), held_video_samples);

    // Decode every recovered picture with the same reader used for editing.
    let decoded = dir.join("decoded.mp4");
    let result = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &rec, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        result["frames"].as_u64(),
        Some(held_video_samples),
        "{result}"
    );
    let filtered = fs::read(&decoded).unwrap();
    assert_eq!(video_track_samples(&filtered), held_video_samples);
    assert!(
        trak_handlers(&filtered)
            .iter()
            .all(|(kind, count)| kind != b"soun" || *count == 0),
        "decoding the pictures must not manufacture soundtrack samples"
    );
    assert_eq!(
        fs::read(&rec).unwrap(),
        bytes,
        "editing changed the recovered tracks"
    );
    assert!(recovered_tracks
        .iter()
        .any(|t| t["kind"] == "video" && t["codec"] == "avc1"));

    // The decision cleared the journal; the prompt offers nothing further.
    let after = prompt_list(&dir);
    assert_eq!(after["count"].as_u64(), Some(0), "{after}");
    let journal = read_json(&dir.join("recording-recovery").join("journal.json"));
    assert_eq!(journal["entries"].as_array().unwrap().len(), 0, "{journal}");
}

/// Keeping a partial file leaves its bytes exactly as they were and the prompt
/// does not ask about it again; discarding moves it into the configured review
/// area without deleting it, and restoring returns it to where it came from.
#[test]
fn keep_partial_freezes_and_discard_moves_for_restore() {
    let dir = scratch("recording-recovery-decisions");
    let source = generate_source(&dir, "long.m2v", 600);
    let wav = dir.join("tone.wav");
    write_test_wav(&wav, 2);

    // A kept partial file stays byte for byte as it was.
    let kept_file = dir.join("rec").join("kept.mp4");
    record_interrupted(&dir, &source, &wav, &kept_file);
    let before = fs::read(&kept_file).unwrap();
    let kept = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "keep_partial", "path": kept_file.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(kept["action"].as_str(), Some("keep_partial"), "{kept}");
    assert_eq!(kept["kept"].as_bool(), Some(true), "{kept}");
    assert_eq!(kept["state"].as_str(), Some("partial"), "{kept}");
    assert_eq!(
        kept["size_bytes"].as_u64(),
        Some(before.len() as u64),
        "{kept}"
    );
    assert_eq!(
        fs::read(&kept_file).unwrap(),
        before,
        "keeping a partial file changed its bytes"
    );
    let reviewed = read_json(&dir.join("recording-recovery").join("reviewed.json"));
    assert!(
        reviewed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|mark| mark["path"].as_str() == Some(kept_file.to_str().unwrap())),
        "the reviewed marker names the kept file: {reviewed}"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // A discarded recording moves into the configured review area, and the
    // move is recorded so it can be undone.
    let discarded_file = dir.join("discarded.mp4");
    record_interrupted(&dir, &source, &wav, &discarded_file);
    let before_discard = fs::read(&discarded_file).unwrap();
    let custom_review = dir.join("custom-review");
    cli(
        &dir,
        &[
            "--settings-set",
            &format!(
                "recording.recovery_review_dir={}",
                custom_review.to_str().unwrap()
            ),
        ],
    );
    let listed = prompt_list(&dir);
    assert_eq!(
        listed["review_dir"].as_str(),
        Some(custom_review.to_str().unwrap()),
        "the review directory setting is read live: {listed}"
    );
    let discarded = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "discard", "path": discarded_file.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(discarded["action"].as_str(), Some("discard"), "{discarded}");
    assert_eq!(discarded["moved"].as_bool(), Some(true), "{discarded}");
    let review_path = custom_review.join("discarded.mp4");
    assert_eq!(
        discarded["review_path"].as_str(),
        Some(review_path.to_str().unwrap()),
        "{discarded}"
    );
    assert!(
        review_path.is_file(),
        "the discarded recording was not moved"
    );
    assert!(
        !discarded_file.exists(),
        "the discarded recording stayed where it was"
    );
    assert_eq!(
        fs::read(&review_path).unwrap(),
        before_discard,
        "the move changed the recording's bytes"
    );
    let moves = read_json(&dir.join("recording-recovery").join("moves.json"));
    assert!(
        moves["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|move_entry| move_entry["path"].as_str()
                == Some(discarded_file.to_str().unwrap())
                && move_entry["review_path"].as_str() == Some(review_path.to_str().unwrap())),
        "the move is recorded: {moves}"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // Restoring returns the recording to where it came from, and the scan of
    // the recording directories names it again as an unfinished recording.
    let restored = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "restore", "path": review_path.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(restored["action"].as_str(), Some("restore"), "{restored}");
    assert_eq!(restored["restored"].as_bool(), Some(true), "{restored}");
    assert_eq!(
        restored["restored_to"].as_str(),
        Some(discarded_file.to_str().unwrap()),
        "{restored}"
    );
    assert!(discarded_file.is_file(), "the restore left no file");
    assert!(
        !review_path.exists(),
        "the review area kept a copy of the restored recording"
    );
    assert_eq!(
        fs::read(&discarded_file).unwrap(),
        before_discard,
        "the restore changed the recording's bytes"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let recording = &listed["recordings"][0];
    assert_eq!(
        recording["path"].as_str(),
        Some(discarded_file.to_str().unwrap()),
        "{listed}"
    );
    assert_eq!(recording["orphan"].as_bool(), Some(true), "{listed}");
    assert!(recording["session"].is_null(), "{listed}");
    assert_eq!(recording["state"].as_str(), Some("partial"), "{listed}");
}

/// The settings gate the prompt and are read live; the operation refuses
/// unknown fields, unknown actions and missing paths; and the operations
/// declaration carries the control with its canonical digest.
#[test]
fn overlap_malformed_state_and_restore_collisions_are_local() {
    let dir = scratch("recovery-scan");
    let path = dir.join("recording.ts");
    let state = dir.join("recording-recovery");
    fs::create_dir_all(&state).unwrap();
    let mut packets = vec![0u8; 376];
    packets[0] = 0x47;
    packets[188] = 0x47;
    fs::write(&path, &packets).unwrap();
    fs::write(dir.join("broken.flv"), b"FLV\x01").unwrap();
    fs::write(state.join("journal.json"), b"{").unwrap();
    cli(
        &dir,
        &[
            "--settings-set",
            &format!("recording.recovery_scan_dirs={0};{0}", dir.display()),
        ],
    );
    let list = prompt_list(&dir);
    assert_eq!(list["count"], 1, "{list}");
    assert_eq!(list["recordings"][0]["path"], path.to_str().unwrap());
    assert!(list["warnings"].as_array().unwrap().len() >= 2);
    fs::write(state.join("moves.json"), b"{").unwrap();
    let body = json!({"path":path}).to_string();
    cli_fail(&dir, &["--recording-recovery-prompt", "discard", &body]);
    assert_eq!(fs::read(&path).unwrap(), packets);
    fs::write(state.join("moves.json"), br#"{"entries":[]}"#).unwrap();
    let server = Serve::start(&dir);
    let moved = server.structured(
        "recording_recovery_prompt",
        json!({"action":"discard","path":path}),
    );
    let review = PathBuf::from(moved["review_path"].as_str().unwrap());
    assert_eq!(fs::read(&review).unwrap(), packets);
    fs::write(&path, b"new bytes").unwrap();
    let collision = server.call(
        "recording_recovery_prompt",
        json!({"action":"restore","path":review}),
    );
    assert_eq!(collision["isError"], true);
    assert_eq!(fs::read(&path).unwrap(), b"new bytes");
    assert_eq!(fs::read(&review).unwrap(), packets);
    fs::rename(&path, dir.join("new.ts")).unwrap();
    let restored = server.structured(
        "recording_recovery_prompt",
        json!({"input":{"action":"restore","path":review}}),
    );
    assert_eq!(restored["restored"], true);
    assert_eq!(fs::read(&path).unwrap(), packets);
    assert_eq!(
        server.structured("recording_recovery_prompt", json!({}))["count"],
        1
    );
}

#[test]
fn settings_rejections_and_the_declaration_hold() {
    let dir = scratch("recording-recovery-settings");
    // A stale optional widget must not disable CLI, MCP or settings.
    let widgets = dir.join("design/widgets");
    fs::create_dir_all(&widgets).unwrap();
    fs::write(
        widgets.join("widget.disc-library.capture-monitor-picker.dzv3"),
        b"{}",
    )
    .unwrap();

    // The three settings carry their built-in defaults.
    let enabled = cli(
        &dir,
        &["--settings-get", "recording.recovery_prompt_enabled"],
    );
    assert_eq!(
        enabled["key"].as_str(),
        Some("recording.recovery_prompt_enabled"),
        "{enabled}"
    );
    assert_eq!(enabled["default"].as_bool(), Some(true), "{enabled}");
    assert_eq!(enabled["value"].as_bool(), Some(true), "{enabled}");
    let scan_dirs = cli(&dir, &["--settings-get", "recording.recovery_scan_dirs"]);
    assert_eq!(scan_dirs["default"].as_str(), Some(""), "{scan_dirs}");
    let review_dir = cli(&dir, &["--settings-get", "recording.recovery_review_dir"]);
    assert_eq!(review_dir["default"].as_str(), Some(""), "{review_dir}");
    let listed = prompt_list(&dir);
    assert_eq!(listed["prompt_enabled"].as_bool(), Some(true), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // Persisting the setting changes the prompt's behavior.
    cli(
        &dir,
        &["--settings-set", "recording.recovery_prompt_enabled=false"],
    );
    let enabled = cli(
        &dir,
        &["--settings-get", "recording.recovery_prompt_enabled"],
    );
    assert_eq!(enabled["value"].as_bool(), Some(false), "{enabled}");
    let listed = prompt_list(&dir);
    assert_eq!(
        listed["prompt_enabled"].as_bool(),
        Some(false),
        "the disabled prompt still answers as enabled: {listed}"
    );
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // The operation refuses what it does not know.
    let refusal = cli_fail(
        &dir,
        &["--recording-recovery-prompt", r#"{"action":"bogus"}"#],
    );
    assert!(refusal.contains(r#"unknown action "bogus""#), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"list","bogus":1}"#,
        ],
    );
    assert!(refusal.contains(r#"unknown field "bogus""#), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &["--recording-recovery-prompt", r#"{"action":"recover"}"#],
    );
    assert!(refusal.contains("recover requires a path"), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"recover","path":"/no/such/recording.mp4"}"#,
        ],
    );
    assert!(
        refusal.contains("no recording at") && refusal.contains("recording.mp4"),
        "{refusal}"
    );
    // A path that holds something other than a recording is refused by name.
    let junk = dir.join("junk");
    fs::create_dir_all(&junk).unwrap();
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": junk.to_str().unwrap()}).to_string(),
        ],
    );
    assert!(refusal.contains("no recording at"), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"restore","path":"/no/such/recording.mp4"}"#,
        ],
    );
    assert!(refusal.contains("no recorded move"), "{refusal}");

    // An absent action is the list.
    let listed = cli(&dir, &["--recording-recovery-prompt", "{}"]);
    assert_eq!(listed["action"].as_str(), Some("list"), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // The served surface refuses the same things.
    let server = Serve::start(&dir);
    let catalog = server.rpc("tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "recording_recovery_prompt")
        .unwrap()["inputSchema"];
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["list", "recover", "keep_partial", "discard", "restore"])
    );
    assert_eq!(schema["additionalProperties"], false);
    let invalid = server.call("recording_recovery_prompt", json!({"bogus":1}));
    assert_eq!(invalid["isError"], true);
    assert!(invalid["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("unknown field \"bogus\""));
    let bad_action = server.call(
        "recording_recovery_prompt",
        json!({"input": {"action": "bogus"}}),
    );
    assert_eq!(bad_action["isError"].as_bool(), Some(true), "{bad_action}");
    assert!(
        bad_action["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("action")),
        "{bad_action}"
    );
    let bad_field = server.call(
        "recording_recovery_prompt",
        json!({"input": {"action": "list", "bogus": 1}}),
    );
    assert_eq!(bad_field["isError"].as_bool(), Some(true), "{bad_field}");
    assert!(
        bad_field["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("unknown field")),
        "{bad_field}"
    );
    let still_live = server.structured("recording_recovery_prompt", json!({"action":"list"}));
    assert_eq!(still_live, listed);
    let setting = server.structured(
        "settings_get",
        json!({"key":"recording.recovery_prompt_enabled"}),
    );
    assert_eq!(setting["value"], false);
    drop(server);
    assert_eq!(cli(&dir, &["--recording-recovery-prompt", "list"]), listed);
    let duplicate = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            "list",
            r#"{"action":"discard"}"#,
        ],
    );
    assert!(duplicate.contains("disagree"), "{duplicate}");
    cli_fail(
        &dir,
        &["--settings-set", r#"recording_recovery_prompt={"path":5}"#],
    );

    // The operations declaration carries the control, and the canonical digest
    // covers it.
    let ops_source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(ops_source).expect("the operations declaration parses");
    let control = &document["controls"]["recording_recovery_prompt"];
    assert_eq!(
        control["label"].as_str(),
        Some("Crash recovery prompt"),
        "{control}"
    );
    assert_eq!(
        control["actions"],
        json!(["list", "recover", "keep_partial", "discard", "restore"]),
        "{control}"
    );
    assert_eq!(control["fields"], json!(["path:path"]), "{control}");
    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries its digest");
    assert_eq!(
        canonical_digest(ops_source),
        stored,
        "the canonical digest does not cover the declaration"
    );
}
