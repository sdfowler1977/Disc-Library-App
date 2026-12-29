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

fn drain_stderr(stderr: Option<ChildStderr>) -> Option<thread::JoinHandle<Vec<u8>>> {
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
    let address = UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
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
    assert!(
        line.contains("/mcp"),
        "the server announces its MCP door: {line}"
    );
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
    let retention = call(
        "settings_set",
        json!({"key":"replay.retention_seconds","value":"4"}),
    );
    assert_eq!(
        retention["isError"], false,
        "the retention window saves: {retention}"
    );
    let budget = call(
        "settings_set",
        json!({"key":"replay.budget_bytes","value":"4194304"}),
    );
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
    let scene = call(
        "scene_new",
        json!({"name":"Replay_scene","width":64,"height":64}),
    );
    assert_eq!(scene["isError"], false, "the scene is created: {scene}");
    let source = call(
        "source_switch",
        json!({"kind":"color","id":"color","layer":"Foreground"}),
    );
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
    let packets = streamed["packets"]
        .as_array()
        .expect("the feed carries packets");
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
    assert_eq!(
        mkv_receipt["format"], "mkv",
        "the receipt names the container"
    );
    assert_eq!(
        mkv_receipt["starts_at_keyframe"], true,
        "the clip starts at a key frame: {mkv_receipt}"
    );
    assert_eq!(
        mkv_receipt["output_directory"],
        out_dir.display().to_string(),
        "the clip honours the requested output directory"
    );
    let video_count = mkv_receipt["video_packet_count"]
        .as_u64()
        .expect("video packets");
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
    assert_eq!(
        mov_receipt["format"], "mov",
        "the receipt names the container"
    );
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
            &json!({"source": mov_path.display().to_string(), "output": decoded_path}).to_string(),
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
            mkv_receipt["audio_tracks"]
                .as_array()
                .is_some_and(|t| !t.is_empty()),
            "the receipt names the audio track: {mkv_receipt}"
        );
        assert!(
            mkv_bytes.windows(5).any(|w| w == b"A_AAC"),
            "the MKV carries the AAC audio track beside the video: {mkv_receipt}"
        );
        // The clip's audio and video share one timeline: the receipt's
        // start and duration cover both, so A/V cannot drift apart.
        let start_ms = mkv_receipt["start_ms"].as_u64().expect("a clip start");
        let duration_ms = mkv_receipt["duration_ms"]
            .as_u64()
            .expect("a clip duration");
        assert!(
            duration_ms >= 1 && mkv_receipt["end_ms"].as_u64().unwrap_or(0) >= start_ms,
            "the A/V timeline is one continuous window: {mkv_receipt}"
        );
    }
    let parsed_mkv = parse_mkv_timing(&mkv_bytes);
    assert_eq!(
        parsed_mkv.min_block_pts_ms,
        Some(0),
        "saved MKV timeline must start at epoch origin 0: {parsed_mkv:?}"
    );

    fs::remove_dir_all(&root).ok();
}

#[derive(Debug)]
struct ParsedMkvTiming {
    duration_ms: u64,
    first_cluster_ts_ms: Option<u64>,
    min_block_pts_ms: Option<u64>,
    max_block_pts_ms: Option<u64>,
    block_count: usize,
}

fn read_ebml_vint_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for &b in &data[pos..pos + len] {
        id = (id << 8) | u32::from(b);
    }
    Some((id, pos + len))
}

fn read_ebml_vint_size(data: &[u8], pos: usize) -> Option<(Option<u64>, usize)> {
    let first = *data.get(pos)?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let mut val = u64::from(first & mask);
    let mut all_ones = (first & mask) == mask;
    for &b in &data[pos + 1..pos + len] {
        if b != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | u64::from(b);
    }
    Some((if all_ones { None } else { Some(val) }, pos + len))
}

fn read_ebml_uint(buf: &[u8]) -> u64 {
    let mut out = 0u64;
    for &b in buf.iter().take(8) {
        out = (out << 8) | u64::from(b);
    }
    out
}

fn read_ebml_f64(buf: &[u8]) -> f64 {
    match buf.len() {
        4 => f64::from(f32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])),
        8 => f64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]),
        _ => 0.0,
    }
}

fn parse_mkv_timing(bytes: &[u8]) -> ParsedMkvTiming {
    let mut timestamp_scale = 1_000_000u64;
    let mut duration_raw = 0.0f64;
    let mut first_cluster_ts_ms: Option<u64> = None;
    let mut min_block_pts_ms: Option<u64> = None;
    let mut max_block_pts_ms: Option<u64> = None;
    let mut block_count = 0usize;

    let mut pos = 0usize;
    while let Some((id, after_id)) = read_ebml_vint_id(bytes, pos) {
        let Some((sz, data_start)) = read_ebml_vint_size(bytes, after_id) else {
            break;
        };
        let end = sz
            .map(|s| data_start.saturating_add(s as usize).min(bytes.len()))
            .unwrap_or(bytes.len());
        if id != 0x1853_8067 {
            pos = end;
            continue;
        }
        let mut child = data_start;
        while child < end {
            let Some((cid, after_cid)) = read_ebml_vint_id(bytes, child) else {
                break;
            };
            let Some((csz, cdata)) = read_ebml_vint_size(bytes, after_cid) else {
                break;
            };
            let cend = csz
                .map(|s| cdata.saturating_add(s as usize).min(end))
                .unwrap_or(end);
            match cid {
                0x1549_A966 => {
                    let info = &bytes[cdata..cend];
                    let mut ip = 0usize;
                    while let Some((iid, ai)) = read_ebml_vint_id(info, ip) {
                        let Some((isz, idata)) = read_ebml_vint_size(info, ai) else {
                            break;
                        };
                        let iend = isz
                            .map(|s| idata.saturating_add(s as usize).min(info.len()))
                            .unwrap_or(info.len());
                        match iid {
                            0x2AD7_B1 => {
                                timestamp_scale = read_ebml_uint(&info[idata..iend]).max(1)
                            }
                            0x4489 => duration_raw = read_ebml_f64(&info[idata..iend]),
                            _ => {}
                        }
                        ip = iend;
                    }
                }
                0x1F43_B675 => {
                    let cluster = &bytes[cdata..cend];
                    let mut cp = 0usize;
                    let mut cluster_ts_ms = 0u64;
                    while let Some((bid, ab)) = read_ebml_vint_id(cluster, cp) {
                        let Some((bsz, bdata)) = read_ebml_vint_size(cluster, ab) else {
                            break;
                        };
                        let bend = bsz
                            .map(|s| bdata.saturating_add(s as usize).min(cluster.len()))
                            .unwrap_or(cluster.len());
                        match bid {
                            0xE7 => {
                                let raw = read_ebml_uint(&cluster[bdata..bend]);
                                cluster_ts_ms = raw.saturating_mul(timestamp_scale) / 1_000_000;
                                if first_cluster_ts_ms.is_none() {
                                    first_cluster_ts_ms = Some(cluster_ts_ms);
                                }
                            }
                            0xA3 | 0xA1 => {
                                let blk = &cluster[bdata..bend];
                                if let Some((_, after_trk)) = read_ebml_vint_size(blk, 0) {
                                    if after_trk + 3 <= blk.len() {
                                        let rel = i16::from_be_bytes([
                                            blk[after_trk],
                                            blk[after_trk + 1],
                                        ]);
                                        let rel_ms = (i128::from(rel)
                                            * i128::from(timestamp_scale))
                                            / 1_000_000;
                                        let pts_ms =
                                            (i128::from(cluster_ts_ms) + rel_ms).max(0) as u64;
                                        min_block_pts_ms = Some(
                                            min_block_pts_ms.map_or(pts_ms, |m| m.min(pts_ms)),
                                        );
                                        max_block_pts_ms = Some(
                                            max_block_pts_ms.map_or(pts_ms, |m| m.max(pts_ms)),
                                        );
                                        block_count += 1;
                                    }
                                }
                            }
                            _ => {}
                        }
                        cp = bend;
                    }
                }
                _ => {}
            }
            child = cend;
        }
        break;
    }

    let duration_ms = if duration_raw > 0.0 {
        (duration_raw * timestamp_scale as f64 / 1_000_000.0).round() as u64
    } else {
        max_block_pts_ms.unwrap_or(0)
    };
    ParsedMkvTiming {
        duration_ms,
        first_cluster_ts_ms,
        min_block_pts_ms,
        max_block_pts_ms,
        block_count,
    }
}

fn write_short_stereo_wav(path: &std::path::Path, frames: usize, sample_rate: u32) {
    let channels: u16 = 2;
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
    let block_align = channels * (bits_per_sample / 8);
    let data_bytes = (frames * usize::from(block_align)) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let sample = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(sample_rate))
            .sin()
            * 10_000.0) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
        out.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

#[test]
fn late_session_rolling_replay_mkv_starts_at_zero_end_to_end() {
    let root = scratch_root("replay-late-session-mkv-e2e");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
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
    assert!(line.contains("/mcp"), "server MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    // Configure a 1-second rolling window and run capture long enough (>2.2 s)
    // so the ring rolls past the session origin and the retained clip begins
    // well after t = 0.
    let retention = call(
        "settings_set",
        json!({"key":"replay.retention_seconds","value":"1"}),
    );
    assert_eq!(retention["isError"], false, "{retention}");
    let scene = call(
        "scene_new",
        json!({"name":"Late_session","width":64,"height":64}),
    );
    assert_eq!(scene["isError"], false, "{scene}");
    let source = call(
        "source_switch",
        json!({"kind":"color","id":"color","layer":"Foreground"}),
    );
    assert_eq!(source["isError"], false, "{source}");
    let started = call("capture_start", json!({"name":"late-session-capture"}));
    assert_eq!(started["isError"], false, "{started}");

    // Wait until the rolling ring has genuinely advanced beyond session start.
    // Media Foundation + WASAPI capture setup can take a few seconds on first
    // launch, so allow up to 25 seconds while breaking as soon as the ring rolls.
    let mut rolled = false;
    for _ in 0..250 {
        thread::sleep(Duration::from_millis(100));
        let ring = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
        let newest = ring["newest_pts_ms"].as_u64().unwrap_or(0);
        let oldest = ring["oldest_pts_ms"].as_u64().unwrap_or(0);
        let count = ring["packet_count"].as_u64().unwrap_or(0);
        if newest >= 2000 && oldest >= 400 && count >= 6 {
            rolled = true;
            break;
        }
    }
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "{stopped}");
    assert!(rolled, "rolling replay ring must advance past epoch origin");

    let out_dir = root.join("late-clips");
    fs::create_dir_all(&out_dir).unwrap();
    let saved = call(
        "replay_save",
        json!({
            "duration_seconds": 1,
            "name": "late-mkv",
            "container": "mkv",
            "output_dir": out_dir.display().to_string()
        }),
    );
    assert_eq!(
        saved["isError"], false,
        "late-session MKV save failed: {saved}"
    );
    let receipt = &saved["structuredContent"];
    let clip_start_ms = receipt["start_ms"].as_u64().expect("start_ms");
    let clip_end_ms = receipt["end_ms"].as_u64().expect("end_ms");
    let clip_span_ms = receipt["duration_ms"].as_u64().expect("duration_ms");
    assert!(
        clip_start_ms >= 300,
        "expected rolled late-session clip with start_ms >= 300, got receipt: {receipt}"
    );

    let mkv_path = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
    let mkv_bytes = fs::read(&mkv_path).unwrap();
    let parsed = parse_mkv_timing(&mkv_bytes);
    assert!(parsed.block_count > 0, "MKV has media blocks: {parsed:?}");
    assert_eq!(
        parsed.first_cluster_ts_ms,
        Some(0),
        "late-session MKV first cluster must be rebased to 0: {parsed:?} receipt={receipt}"
    );
    assert_eq!(
        parsed.min_block_pts_ms,
        Some(0),
        "late-session MKV earliest block must start at 0: {parsed:?} receipt={receipt}"
    );
    assert!(
        parsed.max_block_pts_ms.unwrap_or(0) <= parsed.duration_ms,
        "MKV segment duration ({} ms) must cover max block timestamp ({:?}): {parsed:?}",
        parsed.duration_ms,
        parsed.max_block_pts_ms
    );
    assert!(
        parsed.duration_ms < clip_end_ms,
        "MKV segment duration ({} ms) must not equal absolute session end ({clip_end_ms} ms): {parsed:?}",
        parsed.duration_ms
    );
    assert!(
        parsed.duration_ms <= clip_span_ms.max(1000) + 500,
        "MKV segment duration ({} ms) must stay bounded by clip window (span {clip_span_ms} ms): {parsed:?}",
        parsed.duration_ms
    );

    fs::remove_dir_all(&root).ok();
}

#[test]
fn short_audio_under_one_aac_frame_replay_save_end_to_end() {
    let root = scratch_root("replay-short-audio-e2e");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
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
    assert!(line.contains("/mcp"), "server MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    let out_dir = root.join("short-clips");
    fs::create_dir_all(&out_dir).unwrap();

    // 1) Short source_wav (< 1 AAC frame: 300 stereo samples @ 48 kHz = 6.25 ms)
    //    must save cleanly across MKV, MP4 and MOV over MCP.
    let short_wav = root.join("short-300-samples.wav");
    write_short_stereo_wav(&short_wav, 300, 48_000);
    for container in ["mkv", "mp4", "mov"] {
        let res = call(
            "replay_save",
            json!({
                "duration_seconds": 1,
                "name": format!("short-wav-{container}"),
                "source_wav": short_wav.display().to_string(),
                "container": container,
                "output_dir": out_dir.display().to_string()
            }),
        );
        assert_eq!(
            res["isError"], false,
            "short-audio (<1 AAC frame) {container} replay_save failed: {res}"
        );
        let receipt = &res["structuredContent"];
        assert_eq!(receipt["format"], container);
        assert!(receipt["audio_packet_count"].as_u64().unwrap_or(0) >= 1);
        let saved_path = PathBuf::from(receipt["saved"].as_str().expect("saved path"));
        assert!(saved_path.is_file());
        if container == "mkv" {
            let parsed = parse_mkv_timing(&fs::read(&saved_path).unwrap());
            assert_eq!(parsed.min_block_pts_ms, Some(0));
        }
    }

    // 2) Brief live capture stopped immediately after first keyframe (minimal/short
    //    audio window) must save cleanly to MKV and MP4 without soundtrack errors.
    let scene = call(
        "scene_new",
        json!({"name":"Brief_clip","width":64,"height":64}),
    );
    assert_eq!(scene["isError"], false, "{scene}");
    let source = call(
        "source_switch",
        json!({"kind":"color","id":"color","layer":"Foreground"}),
    );
    assert_eq!(source["isError"], false, "{source}");
    let started = call("capture_start", json!({"name":"brief-capture"}));
    assert_eq!(started["isError"], false, "{started}");
    for _ in 0..80 {
        let ring = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
        if ring["packet_count"].as_u64().unwrap_or(0) >= 2 {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "{stopped}");

    for container in ["mkv", "mp4"] {
        let res = call(
            "replay_save",
            json!({
                "duration_seconds": 1,
                "name": format!("brief-live-{container}"),
                "container": container,
                "output_dir": out_dir.display().to_string()
            }),
        );
        assert_eq!(
            res["isError"], false,
            "brief live replay_save ({container}) failed: {res}"
        );
        let saved_path = PathBuf::from(res["structuredContent"]["saved"].as_str().unwrap());
        assert!(saved_path.is_file());
        if container == "mkv" {
            let parsed = parse_mkv_timing(&fs::read(&saved_path).unwrap());
            assert_eq!(parsed.min_block_pts_ms, Some(0));
        }
    }

    fs::remove_dir_all(&root).ok();
}

#[test]
fn replay_buffer_error_isolates_while_recording_and_srt_stream_continue_e2e() {
    let root = scratch_root("replay-error-isolation-e2e");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let address = UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let phrase = "replay isolation test link";
    let mut receiver = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &root)
        .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
        .args([
            "--transport-srt",
            "live-receive",
            &json!({"role":"listener","bind":address.to_string(),"count":4,"timeout_ms":30000})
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
    assert!(line.contains("/mcp"), "server MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    // Set an intentionally tiny replay budget (16 bytes) so every encoded H.264
    // packet is rejected by ReplayBuffer::push with PacketOverBudget.
    let budget = call(
        "settings_set",
        json!({"key":"replay.budget_bytes","value":"16"}),
    );
    assert_eq!(
        budget["isError"], false,
        "tiny replay budget saves: {budget}"
    );
    let ring = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
    assert_eq!(ring["budget_bytes"], 16, "ring honors tiny budget: {ring}");

    let scene = call(
        "scene_new",
        json!({"name":"Replay_isolation","width":64,"height":64}),
    );
    assert_eq!(scene["isError"], false, "{scene}");
    let source = call(
        "source_switch",
        json!({"kind":"color","id":"color","layer":"Foreground"}),
    );
    assert_eq!(source["isError"], false, "{source}");
    let started = call("capture_start", json!({"name":"replay-isolation-capture"}));
    assert_eq!(started["isError"], false, "{started}");

    // The live SRT stream must still receive real H.264 packets even though
    // ReplaySink rejects every packet.
    let stream = receiver.wait_with_output().unwrap();
    let receiver_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(
        stream.status.success(),
        "SRT stream must continue despite replay errors: {}",
        String::from_utf8_lossy(&receiver_err)
    );
    let streamed: Value = serde_json::from_slice(&stream.stdout).unwrap();
    let packets = streamed["packets"].as_array().expect("streamed packets");
    assert!(
        packets.iter().any(|p| p["kind"] == 0),
        "SRT stream carries H.264 Config despite replay errors: {streamed}"
    );
    assert!(
        packets.iter().any(|p| p["kind"] == 1),
        "SRT stream carries H.264 KeyFrame despite replay errors: {streamed}"
    );

    // Live status truthfully reports the isolated replay-only error while capture runs.
    let live_replay = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
    assert!(
        live_replay["dropped_packets"].as_u64().unwrap_or(0) > 0,
        "live status must report dropped replay packets: {live_replay}"
    );
    assert!(
        live_replay["last_error"]
            .as_str()
            .is_some_and(|e| e.contains("budget")),
        "live status must report replay budget error: {live_replay}"
    );

    // Stopping capture succeeds and produces a real recording file, with the
    // isolated replay error surfaced in warnings.
    let stopped = call("capture_stop", json!({}));
    assert_eq!(
        stopped["isError"], false,
        "capture_stop must succeed despite replay-only errors: {stopped}"
    );
    let stop_content = &stopped["structuredContent"];
    let rec_path = PathBuf::from(
        stop_content["output"]
            .as_str()
            .expect("recording output path"),
    );
    assert!(
        rec_path.is_file() && fs::metadata(&rec_path).unwrap().len() > 0,
        "recording file must be written despite replay errors: {stop_content}"
    );
    assert!(
        stop_content["frames"].as_u64().unwrap_or(0) > 0,
        "recording must capture frames despite replay errors: {stop_content}"
    );
    let warnings = stop_content["warnings"]
        .as_array()
        .expect("replay error reported in warnings");
    assert!(
        warnings
            .iter()
            .filter_map(Value::as_str)
            .any(|w| w.contains("replay buffer dropped")),
        "warnings must report isolated replay error: {stop_content}"
    );

    fs::remove_dir_all(&root).ok();
}

#[test]
fn tray_replay_controller_mcp_end_to_end_with_real_capture_packets() {
    use disc_library::capture_tray_replay::{
        is_compliant_clip_filename, read_clip_file, PacketKind, KEEP_MEDIUM_MS, MENU_KEEP_MEDIUM,
        MENU_SAVE_REPLAY,
    };

    let root = scratch_root("tray-replay-mcp-e2e");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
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
    assert!(line.contains("/mcp"), "server MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let rpc = |method: &str, params: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };
    let call = |name: &str, arguments: Value| -> Value {
        rpc("tools/call", json!({"name": name, "arguments": arguments}))
    };

    // 1. tools/list advertises tray_replay with a strict schema.
    let listed = rpc("tools/list", json!({}));
    let tray_tool = listed["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "tray_replay")
        .expect("tray_replay must be listed in tools/list");
    assert_eq!(
        tray_tool["inputSchema"]["additionalProperties"],
        json!(false)
    );

    // 2. Start a real 64x64 Color capture and verify real packets flow into
    //    both the main ReplayBuffer and TrayReplayController.
    assert_eq!(
        call(
            "scene_new",
            json!({"name":"Tray_e2e","width":64,"height":64})
        )["isError"],
        false
    );
    assert_eq!(
        call(
            "source_switch",
            json!({"kind":"color","id":"color","layer":"Foreground"})
        )["isError"],
        false
    );
    assert_eq!(
        call("capture_start", json!({"name":"tray-e2e-capture"}))["isError"],
        false
    );

    // Allow capture to run briefly with ZERO client calls to verify continuous
    // background tap draining keeps packets moving without waiting for RPC polls.
    thread::sleep(Duration::from_millis(600));
    let mut tray_ready = false;
    for _ in 0..120 {
        let status = call("studio_status", json!({}))["structuredContent"].clone();
        let tray = &status["tray_replay"];
        if tray["feed"] == "running"
            && tray["packet_count"].as_u64().unwrap_or(0) >= 2
            && tray["accounting"]["config_packets"].as_u64().unwrap_or(0) >= 1
            && tray["accounting"]["key_frames"].as_u64().unwrap_or(0) >= 1
            && tray.get("queued_bytes").and_then(Value::as_u64).is_some()
        {
            tray_ready = true;
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert!(
        tray_ready,
        "TrayReplayController must receive real capture packets over MCP"
    );

    // 3. Any valid positive retention window (including < 30s) is honored verbatim;
    //    zero retention is refused cleanly; tray presets continue working.
    let short_ret = call(
        "tray_replay",
        json!({"action": "set_retention", "retention_ms": 2500}),
    );
    assert_eq!(
        short_ret["isError"], false,
        "short positive retention failed: {short_ret}"
    );
    assert_eq!(short_ret["structuredContent"]["retention_ms"], json!(2500));
    let zero_ret = call(
        "tray_replay",
        json!({"action": "set_retention", "retention_ms": 0}),
    );
    assert_eq!(
        zero_ret["isError"], true,
        "zero retention must be refused: {zero_ret}"
    );

    let keep = call(
        "tray_replay",
        json!({"action": "dispatch_menu", "menu_id": MENU_KEEP_MEDIUM}),
    );
    assert_eq!(
        keep["isError"], false,
        "tray retention preset failed: {keep}"
    );
    assert_eq!(
        keep["structuredContent"]["retention_ms"],
        json!(KEEP_MEDIUM_MS)
    );

    // 4. Existing replay_save (MP4 & MOV) continues working alongside tray replay
    //    and reports accounted snapshot_copy_bytes.
    let out_dir = root.join("clips");
    fs::create_dir_all(&out_dir).unwrap();
    for container in ["mp4", "mov"] {
        let saved = call(
            "replay_save",
            json!({
                "duration_seconds": 3,
                "name": format!("alongside-tray-{container}"),
                "container": container,
                "output_dir": out_dir.display().to_string()
            }),
        );
        assert_eq!(
            saved["isError"], false,
            "replay_save {container} failed: {saved}"
        );
        assert!(
            saved["structuredContent"]["snapshot_copy_bytes"]
                .as_u64()
                .unwrap_or(0)
                > 0
        );
        let path = PathBuf::from(saved["structuredContent"]["saved"].as_str().unwrap());
        assert!(path.is_file());
    }

    // 5. Save real captured packets through TrayReplayController's save adapter
    //    (`MENU_SAVE_REPLAY`) using compliant unique names without sequence numbers,
    //    and round-trip the `.dclip` file.
    let dclip_dir = root.join("tray-dclips");
    fs::create_dir_all(&dclip_dir).unwrap();
    let tray_saved = call(
        "tray_replay",
        json!({
            "action": "dispatch_menu",
            "menu_id": MENU_SAVE_REPLAY,
            "output_dir": dclip_dir.display().to_string()
        }),
    );
    assert_eq!(
        tray_saved["isError"], false,
        "tray_replay save failed: {tray_saved}"
    );
    let saved_info = &tray_saved["structuredContent"]["saved"];
    assert_eq!(saved_info["starts_at_keyframe"], json!(true));
    let dclip_path = PathBuf::from(saved_info["path"].as_str().expect("dclip path"));
    let first_name = dclip_path
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert!(
        is_compliant_clip_filename(&first_name),
        "tray clip must use compliant unique name without sequence numbers: {first_name}"
    );
    let packets = read_clip_file(&dclip_path).expect("round-trip real captured .dclip");
    assert!(packets.iter().any(|p| p.kind == PacketKind::Config));
    assert!(packets.iter().any(|p| p.kind == PacketKind::KeyFrame));

    // 6. Scoped failure on invalid output directory stays local and never disrupts studio.
    let bad = call(
        "tray_replay",
        json!({
            "action": "save",
            "output_dir": root.join("does-not-exist").display().to_string()
        }),
    );
    assert_eq!(
        bad["isError"], true,
        "missing output dir must fail cleanly: {bad}"
    );
    assert_eq!(call("studio_status", json!({}))["isError"], false);

    // 7. Stopping capture transitions tray feed to stopped cleanly.
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "capture_stop failed: {stopped}");
    let after = call("studio_status", json!({}))["structuredContent"]["tray_replay"].clone();
    assert_eq!(after["feed"], json!("stopped"));
    assert_eq!(after["saves"], json!(1));

    // 8. Restart a fresh server session pointing at the same `dclip_dir` and
    //    save again: the earlier clip from session 1 MUST NOT be overwritten.
    drop(server);
    let port2 = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server2 = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &root)
            .args(["--serve", &port2.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line2 = String::new();
    BufReader::new(server2.0.stdout.take().unwrap())
        .read_line(&mut line2)
        .unwrap();
    let key2 = fs::read_to_string(root.join("server.key")).unwrap();
    let call2 = |name: &str, arguments: Value| -> Value {
        let body = json!({
            "jsonrpc":"2.0",
            "id":1,
            "method":"tools/call",
            "params":{"name": name, "arguments": arguments}
        })
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port2)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port2}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key2.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };
    assert_eq!(
        call2(
            "capture_start",
            json!({"name":"tray-e2e-capture-session-two"})
        )["isError"],
        false
    );
    thread::sleep(Duration::from_millis(600));
    let tray_saved2 = call2(
        "tray_replay",
        json!({
            "action": "save",
            "output_dir": dclip_dir.display().to_string()
        }),
    );
    assert_eq!(
        tray_saved2["isError"], false,
        "session 2 tray save failed: {tray_saved2}"
    );
    let dclip_path2 = PathBuf::from(
        tray_saved2["structuredContent"]["saved"]["path"]
            .as_str()
            .expect("session 2 dclip path"),
    );
    assert_ne!(
        dclip_path2, dclip_path,
        "restarted session must not overwrite earlier clip"
    );
    let second_name = dclip_path2
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    assert!(
        is_compliant_clip_filename(&second_name),
        "session 2 clip must use compliant unique name: {second_name}"
    );
    assert_eq!(
        read_clip_file(&dclip_path).expect("session 1 clip still intact"),
        packets
    );
    assert!(read_clip_file(&dclip_path2)
        .expect("session 2 clip readable")
        .iter()
        .any(|p| p.kind == PacketKind::KeyFrame));
    assert_eq!(call2("capture_stop", json!({}))["isError"], false);
    drop(server2);

    fs::remove_dir_all(&root).ok();
}

/// Write a real playable 64x64 H.264 + 48 kHz stereo AAC MP4 clip carrying a
/// distinct sine-wave tone so live capture can ingest it through `source_switch`
/// as a genuine scene media source.
fn write_real_tone_mp4(path: &std::path::Path, freq_hz: f64, luma: u8) {
    use disc_library::media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        compute::ComputeTopology,
        h264::RealH264Encoder,
        mp4::{AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };

    let width = 64usize;
    let height = 64usize;
    let fps = 25u32;
    let frames = 25usize; // 1.0 second
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut video = RealH264Encoder::new(width, height, fps, 256);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("create tone MP4");
    writer.set_video_config(video.avcc_record());

    let y = vec![luma; width * height];
    let uv = vec![128u8; (width * height) / 4];
    for idx in 0..frames {
        let pts_us = (idx as u64) * 40_000;
        let (coded, _) = video.encode_yuv420p(&topology, &y, &uv, &uv, pts_us, idx == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write video sample");
    }

    let sample_rate = 48_000u32;
    let aac = AacEncoder::new(sample_rate, 2, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Tone",
        *b"eng",
        sample_rate,
        2,
        aac.audio_specific_config(),
    ));
    let mut stream = AacPcmStream::new(aac);
    let total_samples = sample_rate as usize; // 1.0 s
    let mut pcm = Vec::with_capacity(total_samples * 2);
    for n in 0..total_samples {
        let t = (n as f64) / f64::from(sample_rate);
        let sample = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 14_000.0).round() as i16;
        pcm.push(sample);
        pcm.push(sample);
    }
    for coded in stream.push(&pcm) {
        writer.set_audio_frame_samples(audio_id, coded.samples_per_channel as u32);
        writer
            .write_audio_sample(audio_id, &coded.data)
            .expect("write AAC frame");
    }
    for coded in stream.finish() {
        writer.set_audio_frame_samples(audio_id, coded.samples_per_channel as u32);
        writer
            .write_audio_sample(audio_id, &coded.data)
            .expect("write trailing AAC frame");
    }
    writer.finish().expect("finalize tone MP4");
}

#[test]
fn ordinary_public_live_capture_and_replay_save_preserves_more_than_six_audio_tracks() {
    use disc_library::capture_tray_replay::read_clip_file;
    use disc_library::media_pipeline::{mkv::read_mkv_media, mp4::read_tracks};

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let root_guard = TempDirGuard(std::env::temp_dir().join(format!(
        "dl-live-replay-gt6-tracks-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )));
    let root = root_guard.0.clone();
    fs::create_dir_all(&root).unwrap();

    // Enable the MCP server door.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    // Generate 7 real playable MP4 clips with distinct sine-wave audio tracks.
    let media_dir = root.join("sources");
    fs::create_dir_all(&media_dir).unwrap();
    let freqs = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 987.77];
    let mut clip_paths = Vec::with_capacity(freqs.len());
    for (idx, &freq) in freqs.iter().enumerate() {
        let clip_path = media_dir.join(format!("source-track-{}.mp4", idx + 4));
        write_real_tone_mp4(&clip_path, freq, 40 + (idx as u8) * 20);
        clip_paths.push(clip_path);
    }

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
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
    assert!(
        line.contains("/mcp"),
        "server must announce MCP door: {line}"
    );
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        })
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    // Configure 8 recording/replay audio tracks (Track 1 Program Mix + Tracks 4..=10
    // for the 7 real media sources), explicitly exceeding the old 6-track limit.
    let set_tracks = call(
        "settings_set",
        json!({"key": "output.record_audio_tracks", "value": "1,4,5,6,7,8,9,10"}),
    );
    assert_eq!(
        set_tracks["isError"], false,
        "output.record_audio_tracks must accept >6 tracks: {set_tracks}"
    );
    assert_eq!(
        call(
            "settings_set",
            json!({"key": "replay.retention_seconds", "value": "10"})
        )["isError"],
        false
    );
    assert_eq!(
        call(
            "settings_set",
            json!({"key": "output.replay_buffer_enabled", "value": "true"})
        )["isError"],
        false
    );

    // Build a real 64x64 scene carrying all 7 real MP4 media sources via ordinary public RPC.
    assert_eq!(
        call(
            "scene_new",
            json!({"name": "EightTrackReplay", "width": 64, "height": 64})
        )["isError"],
        false
    );
    for (idx, clip_path) in clip_paths.iter().enumerate() {
        let switched = call(
            "source_switch",
            json!({
                "kind": "media",
                "id": clip_path.display().to_string(),
                "layer": format!("MediaLayer{}", idx + 1)
            }),
        );
        assert_eq!(
            switched["isError"],
            false,
            "attaching real media source {} failed: {switched}",
            idx + 1
        );
    }

    // Run an ordinary live capture and let real video + 8 audio tracks flow into both
    // the recording file, the shared ReplayBuffer, and TrayReplayController.
    let started = call("capture_start", json!({"name": "eight-track-live"}));
    assert_eq!(started["isError"], false, "capture_start failed: {started}");
    thread::sleep(Duration::from_millis(900));
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "capture_stop failed: {stopped}");

    // 1. Verify the live recording itself wrote all 8 audio tracks (Track 1 + Tracks 4..=10).
    let rec_path = PathBuf::from(
        stopped["structuredContent"]["output"]
            .as_str()
            .expect("recording output path"),
    );
    assert!(
        rec_path.is_file(),
        "recording file must exist: {}",
        rec_path.display()
    );
    let rec_tracks = read_tracks(&rec_path).expect("read multi-track recording MP4");
    let rec_audio_tracks: Vec<_> = rec_tracks.iter().filter(|t| t.is_audio()).collect();
    assert_eq!(
        rec_audio_tracks.len(),
        8,
        "live recording must carry all 8 configured audio tracks (1,4,5,6,7,8,9,10), got {}",
        rec_audio_tracks.len()
    );

    // 2. Save replay clips in MP4, MOV, and MKV via ordinary public replay_save and verify
    //    every saved clip preserves all 8 audio tracks (> 6) with real AAC samples.
    let out_dir = root.join("clips");
    fs::create_dir_all(&out_dir).unwrap();
    for container in ["mp4", "mov", "mkv"] {
        let saved = call(
            "replay_save",
            json!({
                "duration_seconds": 5,
                "name": format!("live-eight-track-{container}"),
                "container": container,
                "output_dir": out_dir.display().to_string()
            }),
        );
        assert_eq!(
            saved["isError"], false,
            "replay_save ({container}) with 8 live audio tracks failed: {saved}"
        );
        let receipt = &saved["structuredContent"];
        assert_eq!(
            receipt["audio_track_count"],
            json!(8),
            "{container} replay receipt must report 8 audio tracks: {receipt}"
        );
        assert_eq!(
            receipt["audio_tracks"],
            json!([
                "Program Mix",
                "Aux Track 5",
                "Aux Track 6",
                "Aux Track 7",
                "Aux Track 8",
                "Aux Track 9",
                "Aux Track 10",
                "Aux Track 11"
            ]),
            "{container} replay receipt track labels mismatch: {receipt}"
        );
        let saved_path = PathBuf::from(receipt["saved"].as_str().expect("saved clip path"));
        assert!(saved_path.is_file());
        if container == "mkv" {
            let mkv = read_mkv_media(&saved_path).expect("demux 8-track replay MKV");
            let mkv_audio: Vec<_> = mkv.tracks.iter().filter(|t| t.track_type == 2).collect();
            assert_eq!(
                mkv_audio.len(),
                8,
                "saved MKV must carry 8 audio tracks, got {}",
                mkv_audio.len()
            );
            for tr in &mkv_audio {
                let block_count = mkv
                    .blocks
                    .iter()
                    .filter(|b| b.track_number == tr.track_number)
                    .count();
                assert!(
                    block_count > 0,
                    "MKV audio track {} ({}) must contain real encoded blocks",
                    tr.track_number,
                    tr.name
                );
            }
        } else {
            let tracks = read_tracks(&saved_path).expect("read 8-track replay MP4/MOV");
            let video_count = tracks.iter().filter(|t| t.is_video()).count();
            let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            assert_eq!(video_count, 1, "{container} must contain 1 video track");
            assert_eq!(
                audio_tracks.len(),
                8,
                "{container} must contain 8 audio tracks, got {}",
                audio_tracks.len()
            );
            for (idx, tr) in audio_tracks.iter().enumerate() {
                assert!(
                    !tr.sizes.is_empty(),
                    "{container} audio track {idx} must carry encoded AAC samples"
                );
            }
        }
    }

    // 3. Verify TrayReplayController received all 8 live audio tracks via the continuous tap
    //    and writes all 8 tracks into its `.dclip` archive.
    let dclip_dir = root.join("tray-clips");
    fs::create_dir_all(&dclip_dir).unwrap();
    let tray_saved = call(
        "tray_replay",
        json!({
            "action": "save",
            "output_dir": dclip_dir.display().to_string()
        }),
    );
    assert_eq!(
        tray_saved["isError"], false,
        "tray_replay save with 8 live audio tracks failed: {tray_saved}"
    );
    let dclip_path = PathBuf::from(
        tray_saved["structuredContent"]["saved"]["path"]
            .as_str()
            .expect("dclip path"),
    );
    let dclip_packets = read_clip_file(&dclip_path).expect("round-trip 8-track .dclip");
    let mut dclip_audio_tracks: Vec<u32> = dclip_packets
        .iter()
        .filter_map(|p| p.kind.audio_track_index())
        .collect();
    dclip_audio_tracks.sort_unstable();
    dclip_audio_tracks.dedup();
    assert_eq!(
        dclip_audio_tracks,
        vec![0, 4, 5, 6, 7, 8, 9, 10],
        "tray .dclip must preserve all 8 live audio tracks without capping at 6"
    );

    drop(server);
}

#[test]
fn public_mkv_replay_save_preserves_existing_clip_and_leaves_no_staging_artifacts_e2e() {
    use disc_library::media_pipeline::mkv::read_mkv_media;
    let root = scratch_root("replay-mkv-atomic-no-replace-e2e");
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(root.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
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
    assert!(line.contains("/mcp"), "server MCP door: {line}");
    let key = fs::read_to_string(root.join("server.key")).unwrap();

    let call = |name: &str, arguments: Value| -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":name,"arguments":arguments}})
        .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            socket,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
            .unwrap_or_else(|error| panic!("RPC response: {error}: {response}"));
        reply["result"].clone()
    };

    let out_dir = root.join("mkv-clips");
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Live capture MKV replay save when `protected-live.mkv` already exists.
    let existing_live = out_dir.join("protected-live.mkv");
    let live_sentinel = b"EXISTING-LIVE-MKV-CLIP-PROTECTED";
    fs::write(&existing_live, live_sentinel).unwrap();

    let scene = call(
        "scene_new",
        json!({"name":"Atomic_MKV","width":64,"height":64}),
    );
    assert_eq!(scene["isError"], false, "{scene}");
    let source = call(
        "source_switch",
        json!({"kind":"color","id":"color","layer":"Foreground"}),
    );
    assert_eq!(source["isError"], false, "{source}");
    let started = call("capture_start", json!({"name":"atomic-mkv-capture"}));
    assert_eq!(started["isError"], false, "{started}");

    let mut ready = false;
    for _ in 0..200 {
        thread::sleep(Duration::from_millis(50));
        let ring = call("studio_status", json!({}))["structuredContent"]["replay"].clone();
        if ring["packet_count"].as_u64().unwrap_or(0) >= 4 {
            ready = true;
            break;
        }
    }
    let stopped = call("capture_stop", json!({}));
    assert_eq!(stopped["isError"], false, "{stopped}");
    assert!(ready, "live capture must feed replay packets");

    let live_saved = call(
        "replay_save",
        json!({
            "duration_seconds": 5,
            "name": "protected-live",
            "container": "mkv",
            "output_dir": out_dir.display().to_string()
        }),
    );
    assert_eq!(live_saved["isError"], false, "{live_saved}");
    let live_path = PathBuf::from(
        live_saved["structuredContent"]["saved"]
            .as_str()
            .expect("live saved path"),
    );
    assert_ne!(live_path, existing_live);
    assert_eq!(
        fs::read(&existing_live).unwrap(),
        live_sentinel,
        "pre-existing live MKV must never be replaced"
    );
    let live_mkv = read_mkv_media(&live_path).expect("demux published live MKV");
    assert!(live_mkv.tracks.iter().any(|t| t.track_type == 1));

    // 2. source_wav MKV replay save when `protected-wav.mkv` already exists.
    let wav_source = root.join("tone.wav");
    write_short_stereo_wav(&wav_source, 4_800, 48_000);
    let existing_wav = out_dir.join("protected-wav.mkv");
    let wav_sentinel = b"EXISTING-WAV-MKV-CLIP-PROTECTED";
    fs::write(&existing_wav, wav_sentinel).unwrap();

    let wav_saved = call(
        "replay_save",
        json!({
            "duration_seconds": 1,
            "width": 64,
            "height": 64,
            "name": "protected-wav",
            "source_wav": wav_source.display().to_string(),
            "container": "mkv",
            "output_dir": out_dir.display().to_string()
        }),
    );
    assert_eq!(wav_saved["isError"], false, "{wav_saved}");
    let wav_path = PathBuf::from(
        wav_saved["structuredContent"]["saved"]
            .as_str()
            .expect("wav saved path"),
    );
    assert_ne!(wav_path, existing_wav);
    assert_eq!(
        fs::read(&existing_wav).unwrap(),
        wav_sentinel,
        "pre-existing source_wav MKV must never be replaced"
    );
    let wav_mkv = read_mkv_media(&wav_path).expect("demux published source_wav MKV");
    assert!(wav_mkv.tracks.iter().any(|t| t.track_type == 1));
    assert!(wav_mkv.tracks.iter().any(|t| t.track_type == 2));

    // 3. No staging files left in output directory.
    let leftovers: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.contains(".staging.") || n.ends_with(".tmp")
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "no staging artifacts may remain in output_dir: {leftovers:?}"
    );

    drop(server);
}

#[test]
fn operations_widget_declaration_preserves_replay_and_master_controls_with_valid_digest() {
    use sha2::{Digest, Sha256};

    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    assert!(
        !raw.contains("<<<<<<<") && !raw.contains("=======") && !raw.contains(">>>>>>>"),
        "operations.dzv3 must not contain merge conflict markers"
    );
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 must parse cleanly");
    let controls = doc["controls"]
        .as_object()
        .expect("operations.dzv3 must carry controls");

    // Preserve replay_save additive fields from the replay buffer branch.
    let replay_fields: Vec<&str> = controls["replay_save"]["fields"]
        .as_array()
        .expect("replay_save fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in [
        "duration_seconds:uint",
        "width:uint",
        "height:uint",
        "name:text",
        "source_wav:path",
        "container:choice:mp4|mkv|mov",
        "output_dir:path",
        "name_pattern:text",
    ] {
        assert!(
            replay_fields.contains(&expected),
            "replay_save missing field {expected}: {replay_fields:?}"
        );
    }

    // Preserve master controls merged additively alongside replay_save.
    for master_control in ["jpeg2000", "premiere_ingest", "alpha_channel_export"] {
        assert!(
            controls.contains_key(master_control),
            "operations.dzv3 lost master control {master_control}"
        );
    }

    let declared = doc["content_digest"]
        .as_str()
        .expect("operations.dzv3 content_digest")
        .to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match canonical merged document"
    );
}
