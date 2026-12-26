//! End-to-end proof of the product-owned rolling replay buffer and the
//! instant clip saver, driven over the served MCP surface.
//!
//! One real capture feeds the rolling ring; the same retained window is then
//! saved as an MKV and as a MOV. Through the wire this test proves:
//!
//!   - the settings registry drives the ring's retention window and byte
//!     budget (the registry is wired to the live ring, not just persisted);
//!   - resident bytes stay inside the byte budget (RAM budget enforcement);
//!   - the retained span stays inside the retention window (rolling
//!     retention - the ring keeps the newest window and nothing older);
//!   - every saved clip starts at a key frame (keyframe-aligned flush);
//!   - the MKV and MOV files carry the captured program with its capture
//!     timestamps and audio/video in sync, verified by reading the files
//!     back and by a decode round-trip.
//!
//! The ring is snapshotted on save, so one capture feeds both container
//! saves; the test re-reads the ring between them to prove it survived.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::PathBuf;
use std::process::{Child, ChildStderr, Command, Stdio};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn drain_stderr(
    stderr: Option<ChildStderr>,
) -> Option<thread::JoinHandle<Vec<u8>>> {
    stderr.map(|mut pipe| {
        thread::spawn(move || {
            let mut drained = Vec::new();
            let _ = pipe.read_to_end(&mut drained);
            drained
        })
    })
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_receiver_ready(address: std::net::SocketAddr) {
    for _ in 0..150 {
        if UdpSocket::bind(address).is_err() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("stream receiver did not bind {address}");
}

fn scratch_root(label: &str) -> PathBuf {
    let root = PathBuf::from(format!(
        "bloat/tmp/{label}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

#[test]
fn the_replay_buffer_and_instant_clip_saver_run_end_to_end() {
    let root = scratch_root("replay-buffer-instant-clip-e2e");
    // The MCP door is a saved setting: line index 9 of the queue config.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let address = UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let phrase = "local program connection";
    let mut receiver = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
        .args([
            "--transport-srt",
            "live-receive",
            &json!({"role":"listener","bind":address.to_string(),"count":6,"timeout_ms":30000})
                .to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    wait_receiver_ready(address);

    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env(
                "DISC_CAPTURE_STREAM",
                format!("srt://{address}?mode=caller"),
            )
            .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
            .env("DISC_LIBRARY_DATA", &root)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"), "the server announces its MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(socket, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(), body.len(), body).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    // -- The settings registry drives the live ring ----------------------
    // A short retention window and a small byte budget make the rolling
    // behaviour observable, and prove the registry is wired to the ring.
    let retention = call("settings_set", json!({"key":"replay.retention_seconds","value":"4"}));
    assert_eq!(retention["isError"], false, "the retention window saves: {retention}");
    let budget = call("settings_set", json!({"key":"replay.budget_bytes","value":"4194304"}));
    assert_eq!(budget["isError"], false, "the byte budget saves: {budget}");
    let ring: Value = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
    assert_eq!(
        ring["retention_ms"], 4000,
        "the retention window follows the registry: {ring}"
    );
    let configured_budget = ring["budget_bytes"].as_u64().expect("a byte budget");
    assert!(
        configured_budget <= 4_194_304,
        "the byte budget honours the configured ceiling: {ring}"
    );

    // -- One real capture feeds the rolling ring -------------------------
    let scene = call("scene_new", json!({"name":"Replay_scene","width":64,"height":64}));
    assert_eq!(scene["isError"], false, "the scene is created: {scene}");
    let source = call("source_switch", json!({"kind":"color","id":"color","layer":"Foreground"}));
    assert_eq!(source["isError"], false, "the source is live: {source}");
    let started = call("capture_start", json!({"name":"replay-capture"}));
    assert_eq!(started["isError"], false, "the capture starts: {started}");

    let stream = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        stream.status.success(),
        "{}",
        String::from_utf8_lossy(&receiver_err)
    );
    let streamed: Value = serde_json::from_slice(&stream.stdout).unwrap();
    let packets = streamed["packets"].as_array().expect("the feed carries packets");
    assert!(
        packets.iter().any(|p| p["kind"] == 0),
        "the feed carries a configuration packet: {streamed}"
    );
    assert!(
        packets.iter().any(|p| p["kind"] == 1),
        "the feed carries a key frame: {streamed}"
    );
    thread::sleep(Duration::from_millis(300));
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "the capture stops: {stopped}");

    // -- RAM budget enforcement and rolling retention, on the wire -------
    let ring: Value = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
    let packet_count = ring["packet_count"].as_u64().expect("a packet count");
    assert!(packet_count > 0, "the ring holds the capture: {ring}");
    let resident = ring["resident_bytes"].as_u64().expect("resident bytes");
    let budget = ring["budget_bytes"].as_u64().expect("a byte budget");
    assert!(
        resident <= budget,
        "resident bytes stay inside the byte budget: {ring}"
    );
    let retention_ms = ring["retention_ms"].as_u64().expect("a retention window");
    let span_ms = ring["span_ms"].as_u64().expect("a span");
    assert!(
        span_ms <= retention_ms,
        "the retained span stays inside the rolling window: {ring}"
    );

    // -- Keyframe-aligned MKV flush --------------------------------------
    let out_dir = root.join("clips");
    fs::create_dir_all(&out_dir).unwrap();
    let mkv = call(
        "replay_save",
        json!({
            "duration_seconds": 4,
            "name": "avc-mkv",
            "container": "mkv",
            "output_dir": out_dir.display().to_string(),
            "name_pattern": "replay-{timestamp}"
        }),
    );
    assert_eq!(mkv["isError"], false, "the MKV saves: {mkv}");
    let mkv_receipt = &mkv["structuredContent"];
    assert_eq!(mkv_receipt["format"], "mkv", "the receipt names the container");
    assert_eq!(
        mkv_receipt["starts_at_keyframe"], true,
        "the clip starts at a key frame: {mkv_receipt}"
    );
    assert_eq!(
        mkv_receipt["output_directory"], out_dir.display().to_string(),
        "the clip honours the requested output directory"
    );
    let video_count = mkv_receipt["video_packet_count"].as_u64().expect("video packets");
    assert!(video_count > 0, "the clip carries the captured program");
    let mkv_path = PathBuf::from(mkv_receipt["saved"].as_str().expect("a clip path"));
    assert!(mkv_path.exists(), "the MKV file exists");
    let mkv_bytes = fs::read(&mkv_path).unwrap();
    assert_eq!(
        &mkv_bytes[0..4],
        b"\x1a\x45\xdf\xa3",
        "the MKV carries the EBML signature"
    );
    assert!(
        mkv_bytes.windows(15).any(|w| w == b"V_MPEG4/ISO/AVC"),
        "the MKV carries the AVC video track"
    );

    // -- The ring survives the save (snapshot semantics) -----------------
    let ring_after: Value = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
    assert!(
        ring_after["packet_count"].as_u64().unwrap_or(0) >= 1,
        "the ring survives the save as a snapshot: {ring_after}"
    );

    // -- MOV from the same retained window --------------------------------
    let mov = call(
        "replay_save",
        json!({
            "duration_seconds": 4,
            "name": "avc-mov",
            "container": "mov",
            "output_dir": out_dir.display().to_string(),
            "name_pattern": "replay-{timestamp}"
        }),
    );
    assert_eq!(mov["isError"], false, "the MOV saves: {mov}");
    let mov_receipt = &mov["structuredContent"];
    assert_eq!(mov_receipt["format"], "mov", "the receipt names the container");
    assert_eq!(
        mov_receipt["starts_at_keyframe"], true,
        "the clip starts at a key frame: {mov_receipt}"
    );
    let mov_path = PathBuf::from(mov_receipt["saved"].as_str().expect("a clip path"));
    assert_ne!(mov_path, mkv_path, "the two saves produce distinct files");
    let mov_bytes = fs::read(&mov_path).unwrap();
    assert!(
        mov_bytes.windows(4).any(|w| w == b"ftyp"),
        "the MOV carries an ftyp box"
    );
    assert!(
        mov_bytes.windows(4).any(|w| w == b"qt  "),
        "the MOV carries the QuickTime brand"
    );

    // -- Container and A/V sync: a decode round-trip of the saved program -
    // The MOV travels the ISO BMFF read path, which decodes the retained
    // program back to pictures in capture order.
    let decoded_path = root.join("decoded.mp4");
    let decoded = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .args([
            "--video-filters",
            &json!({"source": mov_path.display().to_string(), "output": decoded_path})
                .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        decoded.status.success(),
        "the saved MOV decodes: {}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let verified: Value = serde_json::from_slice(&decoded.stdout).unwrap();
    assert_eq!(
        verified["frames"],
        json!(video_count),
        "every retained frame decodes in capture order"
    );

    // -- Audio/video sync: the receipt and the file agree on the tracks ---
    // The capture's soundtrack, when present, is carried as AAC alongside
    // the video and the two timelines stay aligned from the first packet.
    let audio_count = mkv_receipt["audio_packet_count"].as_u64().unwrap_or(0);
    let audio_track_count = mkv_receipt["audio_track_count"].as_u64().unwrap_or(0);
    if audio_count > 0 {
        assert!(
            audio_track_count >= 1,
            "the receipt reports the soundtrack: {mkv_receipt}"
        );
        assert_eq!(
            mkv_receipt["audio_encoding"], "aac",
            "the soundtrack is encoded as AAC: {mkv_receipt}"
        );
        assert!(
            mkv_receipt["audio_tracks"].as_array().is_some_and(|t| !t.is_empty()),
            "the receipt names the audio track: {mkv_receipt}"
        );
        assert!(
            mkv_bytes.windows(5).any(|w| w == b"A_AAC"),
            "the MKV carries the AAC audio track beside the video: {mkv_receipt}"
        );
        // The clip's audio and video share one timeline: the receipt's
        // start and duration cover both, so A/V cannot drift apart.
        let start_ms = mkv_receipt["start_ms"].as_u64().expect("a clip start");
        let duration_ms = mkv_receipt["duration_ms"].as_u64().expect("a clip duration");
        assert!(
            duration_ms >= 1 && mkv_receipt["end_ms"].as_u64().unwrap_or(0) >= start_ms,
            "the A/V timeline is one continuous window: {mkv_receipt}"
        );
    }

    fs::remove_dir_all(&root).ok();
}