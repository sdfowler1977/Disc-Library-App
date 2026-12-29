//! End-to-end verification for broadcast radio discovery, live/timed/parallel
//! station capture with automatic track splitting and playback-only tagging,
//! wish-list matching and deduplication, podcast discovery/subscription/sync,
//! one-time and weekly scheduled recording, independent stream vs recording
//! encoder settings, and operations widget digest integrity.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

struct Work(PathBuf);

impl Work {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "dl-broadcast-e2e-{}-{stamp}-{tag}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(dir.join("settings"), settings.join("\n")).unwrap();
        Self(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        c.current_dir(&self.0).env("DISC_LIBRARY_DATA", &self.0);
        c
    }

    fn cli(&self, args: &[&str]) -> Value {
        let out = self.cmd().args(args).output().unwrap();
        assert!(
            out.status.success(),
            "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "CLI {args:?} invalid JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    fn cli_fail(&self, args: &[&str]) -> String {
        let out = self.cmd().args(args).output().unwrap();
        assert!(
            !out.status.success(),
            "CLI {args:?} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        String::from_utf8_lossy(&out.stderr).into_owned()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct McpServer {
    child: Child,
    addr: String,
    key: String,
}

impl McpServer {
    fn start(work: &Work) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .cmd()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(line.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(work.file("server.key")).unwrap();
        Self { child, addr, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{}",
            self.addr,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn call_ok(&self, name: &str, args: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        assert!(reply.get("error").is_none(), "{name}: {reply}");
        assert_eq!(reply["result"]["isError"], false, "{name}: {reply}");
        reply["result"]["structuredContent"].clone()
    }

    fn call_fail(&self, name: &str, args: Value) -> String {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        if let Some(err) = reply.get("error") {
            return err.to_string();
        }
        assert_eq!(
            reply["result"]["isError"], true,
            "{name} expected error: {reply}"
        );
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_owned()
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Build a valid MPEG-1 Layer III frame payload (128 kbps, 44.1 kHz, stereo, 417 bytes per frame)
/// so audio detection, ID3v2 tagging, and decoding work on real MPEG audio bytes.
fn synthetic_mp3_bytes(frames: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(frames * 417);
    for i in 0..frames {
        out.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        for j in 0..413usize {
            out.push(((i.wrapping_mul(17) + j.wrapping_mul(3) + usize::from(seed)) & 0x7F) as u8);
        }
    }
    out
}

/// Encode an ICY metadata block (`StreamTitle='...';`) padded to a 16-byte multiple.
fn icy_meta_block(stream_title: &str) -> Vec<u8> {
    let payload = format!("StreamTitle='{stream_title}';");
    let padded_len = ((payload.len() + 15) / 16).max(1) * 16;
    let mut block = Vec::with_capacity(1 + padded_len);
    block.push((padded_len / 16) as u8);
    block.extend_from_slice(payload.as_bytes());
    block.resize(1 + padded_len, 0u8);
    block
}

/// Interleave raw audio segments with ICY metadata at exact `metaint` intervals.
fn build_icy_body(metaint: usize, tracks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (title, audio) in tracks {
        let mut offset = 0usize;
        let mut announced = false;
        while offset < audio.len() {
            let chunk_end = (offset + metaint).min(audio.len());
            let chunk = &audio[offset..chunk_end];
            out.extend_from_slice(chunk);
            if chunk.len() < metaint {
                out.resize(out.len() + (metaint - chunk.len()), 0u8);
            }
            if !announced {
                out.extend_from_slice(&icy_meta_block(title));
                announced = true;
            } else {
                out.push(0u8);
            }
            offset = chunk_end;
        }
    }
    out
}

struct LoopbackBroadcastServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LoopbackBroadcastServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let base_clone = base_url.clone();

        let stream_a = build_icy_body(
            512,
            &[
                ("Miles Davis - So What", synthetic_mp3_bytes(3, 1)),
                ("John Coltrane - Blue Train", synthetic_mp3_bytes(3, 2)),
            ],
        );
        let stream_b = build_icy_body(
            512,
            &[
                ("Bill Evans - Waltz for Debby", synthetic_mp3_bytes(3, 3)),
                ("Chet Baker - Almost Blue", synthetic_mp3_bytes(3, 4)),
            ],
        );
        let ep1_audio = synthetic_mp3_bytes(4, 10);
        let ep2_audio = synthetic_mp3_bytes(4, 20);

        let handle = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut conn, _)) => {
                        let base = base_clone.clone();
                        let sa = stream_a.clone();
                        let sb = stream_b.clone();
                        let e1 = ep1_audio.clone();
                        let e2 = ep2_audio.clone();
                        thread::spawn(move || {
                            let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
                            let mut buf = [0u8; 4096];
                            let n = conn.read(&mut buf).unwrap_or(0);
                            if n == 0 {
                                return;
                            }
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let path = req
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");

                            match path {
                                "/directory.json" => {
                                    let body = json!([
                                        {
                                            "name": "Blue Note FM",
                                            "url": format!("{base}/stream-a"),
                                            "genre": "Jazz",
                                            "country": "US",
                                            "language": "en",
                                            "codec": "mp3",
                                            "bitrate": 192
                                        },
                                        {
                                            "name": "Midnight Trio Radio",
                                            "url": format!("{base}/stream-b"),
                                            "genre": "Jazz",
                                            "country": "UK",
                                            "language": "en",
                                            "codec": "mp3",
                                            "bitrate": 128
                                        },
                                        {
                                            "name": "Low Bitrate News",
                                            "url": format!("{base}/stream-news"),
                                            "genre": "News",
                                            "country": "US",
                                            "language": "en",
                                            "codec": "mp3",
                                            "bitrate": 64
                                        }
                                    ])
                                    .to_string();
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(body.as_bytes());
                                }
                                "/stations.m3u" => {
                                    let body = format!(
                                        "#EXTM3U\n#EXTINF:-1,Vinyl Lounge\n{base}/stream-a\n"
                                    );
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: audio/x-mpegurl\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(body.as_bytes());
                                }
                                "/stream-a" => {
                                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Blue Note FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: 512\r\nConnection: close\r\n\r\n";
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(&sa);
                                }
                                "/stream-b" => {
                                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Midnight Trio Radio\r\nicy-genre: Jazz\r\nicy-br: 128\r\nicy-metaint: 512\r\nConnection: close\r\n\r\n";
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(&sb);
                                }
                                "/podcasts.opml" => {
                                    let body = format!(
                                        r#"<?xml version="1.0" encoding="UTF-8"?>
<opml version="2.0">
  <body>
    <outline text="Tape Engineering" type="rss" xmlUrl="{base}/podcast.xml" description="Archival mastering discussions" />
  </body>
</opml>"#
                                    );
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(body.as_bytes());
                                }
                                "/podcast.xml" => {
                                    let body = format!(
                                        r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Tape Engineering</title>
    <itunes:author>Studio Desk</itunes:author>
    <description>Archival audio and video craft</description>
    <item>
      <title>Episode 01 Calibration</title>
      <guid>ep-01</guid>
      <enclosure url="{base}/ep1.mp3" length="{}" type="audio/mpeg" />
    </item>
    <item>
      <title>Episode 02 Transfer</title>
      <guid>ep-02</guid>
      <enclosure url="{base}/ep2.mp3" length="{}" type="audio/mpeg" />
    </item>
  </channel>
</rss>"#,
                                        e1.len(),
                                        e2.len()
                                    );
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        body.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(body.as_bytes());
                                }
                                "/ep1.mp3" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        e1.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(&e1);
                                }
                                "/ep2.mp3" => {
                                    let hdr = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                        e2.len()
                                    );
                                    let _ = conn.write_all(hdr.as_bytes());
                                    let _ = conn.write_all(&e2);
                                }
                                _ => {
                                    let _ = conn.write_all(
                                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                    );
                                }
                            }
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for LoopbackBroadcastServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn broadcast_capture_radio_parallel_wishlist_podcast_and_schedules_cli_and_mcp() {
    let srv = LoopbackBroadcastServer::start();
    let work = Work::new("full");
    let out_dir = work.file("captures");

    // 1. Radio discovery over JSON directory with genre/bitrate filtering and catalog save
    let disc = work.cli(&[
        "--broadcast-capture",
        "radio_discover",
        &json!({
            "directory_url": format!("{}/directory.json", srv.base_url),
            "genre": "jazz",
            "min_bitrate_kbps": 128,
            "save_results": true
        })
        .to_string(),
    ]);
    assert_eq!(disc["action"], "radio_discover");
    assert_eq!(
        disc["count"], 2,
        "expected 2 jazz stations >= 128 kbps: {disc}"
    );
    let stations = disc["stations"].as_array().unwrap();
    let st_a_id = stations[0]["id"].as_str().unwrap().to_owned();
    let st_b_id = stations[1]["id"].as_str().unwrap().to_owned();

    // Also verify M3U playlist discovery
    let m3u = work.cli(&[
        "--broadcast-capture",
        "radio_discover",
        &json!({"directory_url": format!("{}/stations.m3u", srv.base_url)}).to_string(),
    ]);
    assert_eq!(m3u["count"], 1, "{m3u}");

    // 2. Register a wish-list rule BEFORE recording so parallel capture fulfills it automatically
    let wl = work.cli(&[
        "--broadcast-capture",
        "wishlist_add",
        &json!({"artist": "Miles Davis", "title": "So What"}).to_string(),
    ]);
    assert_eq!(wl["action"], "wishlist_add");
    assert_eq!(wl["total_rules"], 1);

    // 3. Parallel multi-station live ICY recording with auto track splitting, playback-only ID3v2
    //    tagging, JSON track sheets, and automatic wish-list matching
    let par = work.cli(&[
        "--broadcast-capture",
        "radio_record_parallel",
        &json!({
            "station_ids": [st_a_id, st_b_id],
            "output_dir": out_dir,
            "duration_seconds": 5,
            "auto_split": true,
            "write_tags": true,
            "track_sheet": true,
            "apply_wishlist": true
        })
        .to_string(),
    ]);
    assert_eq!(par["action"], "radio_record_parallel", "{par}");
    assert_eq!(par["stations_recorded"], 2, "{par}");
    assert_eq!(
        par["tracks_saved"], 4,
        "2 tracks per station = 4 total: {par}"
    );
    assert_eq!(
        par["wishlist_matches"].as_array().map(|a| a.len()),
        Some(1),
        "Miles Davis - So What must match wishlist: {par}"
    );

    // Verify playback-only ID3v2 tags on written MP3 tracks (zero provenance / brand trail)
    let first_track_path = PathBuf::from(
        par["stations"][0]["tracks"][0]["path"]
            .as_str()
            .expect("first track path"),
    );
    let raw_track = fs::read(&first_track_path).unwrap();
    assert_eq!(
        &raw_track[..3],
        b"ID3",
        "MP3 track must carry ID3v2 playback tags"
    );
    assert!(
        raw_track.windows(4).any(|w| w == b"TIT2"),
        "missing TIT2 title tag"
    );
    assert!(
        raw_track.windows(4).any(|w| w == b"TPE1"),
        "missing TPE1 artist tag"
    );
    let raw_lower = String::from_utf8_lossy(&raw_track).to_ascii_lowercase();
    for forbidden in ["disc-library", "127.0.0.1", "localhost", "users\\"] {
        assert!(
            !raw_lower.contains(forbidden),
            "recorded audio track leaked forbidden provenance string {forbidden:?}"
        );
    }
    let sheet_path = PathBuf::from(
        par["stations"][0]["track_sheet"]
            .as_str()
            .expect("track sheet path"),
    );
    assert!(sheet_path.is_file(), "JSON track sheet must be written");

    // Verify wishlist_match query matches rule AND re-recording deduplicates fulfilled track
    let wl_q = work.cli(&[
        "--broadcast-capture",
        "wishlist_match",
        &json!({"artist": "Miles Davis", "title": "So What"}).to_string(),
    ]);
    assert_eq!(
        wl_q["matched"], true,
        "wishlist_match must match registered rule: {wl_q}"
    );
    let par_dup = work.cli(&[
        "--broadcast-capture",
        "radio_record",
        &json!({
            "station_id": st_a_id,
            "output_dir": out_dir,
            "duration_seconds": 5,
            "auto_split": true,
            "write_tags": true,
            "apply_wishlist": true
        })
        .to_string(),
    ]);
    assert_eq!(
        par_dup["wishlist_matches"].as_array().map(|a| a.len()),
        Some(0),
        "duplicate wish-list track must be skipped on subsequent capture: {par_dup}"
    );

    // 4. Podcast discovery (OPML), subscription (RSS), episode download + deduplicated sync via MCP
    let server = McpServer::start(&work);
    let tools = server.rpc("tools/list", json!({}))["result"]["tools"]
        .as_array()
        .unwrap()
        .clone();
    let bc_tool = tools
        .iter()
        .find(|t| t["name"] == "broadcast_capture")
        .expect("broadcast_capture tool must be published on MCP tools/list");
    assert_eq!(bc_tool["inputSchema"]["additionalProperties"], false);

    let pod_disc = server.call_ok(
        "broadcast_capture",
        json!({"action": "podcast_discover", "directory_url": format!("{}/podcasts.opml", srv.base_url)}),
    );
    assert_eq!(pod_disc["count"], 1, "{pod_disc}");

    let sub = server.call_ok(
        "broadcast_capture",
        json!({"action": "podcast_subscribe", "feed_url": format!("{}/podcast.xml", srv.base_url)}),
    );
    assert_eq!(sub["available_episodes"], 2, "{sub}");
    let pod_id = sub["subscription"]["id"].as_str().unwrap().to_owned();

    let sync1 = server.call_ok(
        "broadcast_capture",
        json!({"action": "podcast_sync", "podcast_id": pod_id, "output_dir": out_dir, "max_episodes": 5}),
    );
    assert_eq!(sync1["downloaded"], 2, "{sync1}");
    let ep_path = PathBuf::from(
        sync1["shows"][0]["episodes"][0]["path"]
            .as_str()
            .expect("episode file path"),
    );
    let ep_bytes = fs::read(&ep_path).unwrap();
    assert_eq!(
        &ep_bytes[..3],
        b"ID3",
        "downloaded podcast episode must carry ID3v2 playback tags"
    );

    // Second sync skips both already-downloaded episodes cleanly
    let sync2 = server.call_ok(
        "broadcast_capture",
        json!({"action": "podcast_sync", "podcast_id": pod_id, "output_dir": out_dir}),
    );
    assert_eq!(sync2["downloaded"], 0, "{sync2}");
    assert_eq!(sync2["skipped_existing"], 2, "{sync2}");

    // 5. Auto-started background schedule runner + unattended execution + future-clock schedule_run_due via MCP
    //    McpServer (--serve) automatically starts the unattended background schedule runner!
    let sched_status = server.call_ok("broadcast_capture", json!({"action": "schedule_status"}));
    assert_eq!(
        sched_status["continuation_mode"], "background-worker",
        "served host must report background-worker continuation mode: {sched_status}"
    );
    assert_eq!(sched_status["scheduler"]["running"], true, "{sched_status}");

    // Tune fast poll interval and add a real wall-clock due schedule (now + 1s).
    // NEVER call schedule_run_due for this schedule — prove the background runner fires it unattended!
    let restarted = server.call_ok(
        "broadcast_capture",
        json!({"action": "schedule_start", "poll_interval_ms": 100}),
    );
    assert_eq!(restarted["scheduler"]["running"], true);
    let now_wall = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let unattended_dir = work.file("unattended-captures");
    let unattended = server.call_ok(
        "broadcast_capture",
        json!({
            "action": "schedule_add",
            "name": "Unattended Jazz Timer",
            "station_id": st_a_id,
            "schedule_kind": "once",
            "start_epoch_sec": now_wall + 1,
            "duration_seconds": 2,
            "output_dir": unattended_dir
        }),
    );
    let unattended_id = unattended["schedule"]["id"].as_str().unwrap().to_owned();
    assert_eq!(unattended["continuation_mode"], "background-worker");

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut fired_unattended = false;
    while std::time::Instant::now() < deadline {
        let listed = server.call_ok("broadcast_capture", json!({"action": "schedule_list"}));
        if let Some(entry) = listed["schedules"]
            .as_array()
            .and_then(|a| a.iter().find(|s| s["id"] == unattended_id))
        {
            if entry["run_count"].as_u64() == Some(1) && entry["enabled"] == false {
                fired_unattended = true;
                break;
            }
        }
        thread::sleep(Duration::from_millis(120));
    }
    assert!(
        fired_unattended,
        "background schedule runner inside --serve did not execute due schedule unattended"
    );
    let after_auto = server.call_ok("broadcast_capture", json!({"action": "schedule_status"}));
    assert!(
        after_auto["scheduler"]["auto_executed_count"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "scheduler must report auto_executed_count >= 1: {after_auto}"
    );
    let unattended_track = unattended_dir
        .join("Radio")
        .join("Unattended Jazz Timer")
        .join("Miles Davis")
        .join("01 - So What.mp3");
    assert!(
        unattended_track.is_file(),
        "unattended schedule must write tagged track at {}",
        unattended_track.display()
    );

    // Stop runner to verify truthful continuation_mode transition to one-shot-cli, then restart.
    let stopped_sched = server.call_ok("broadcast_capture", json!({"action": "schedule_stop"}));
    assert_eq!(stopped_sched["continuation_mode"], "one-shot-cli");
    assert_eq!(stopped_sched["scheduler"]["running"], false);

    // Explicit future-clock one-time and weekly schedule_run_due evaluation (deterministic, no race)
    let future_base = now_wall + 7_200;
    let one_time = server.call_ok(
        "broadcast_capture",
        json!({
            "action": "schedule_add",
            "name": "One-Time Jazz Special",
            "station_id": st_a_id,
            "schedule_kind": "once",
            "start_epoch_sec": future_base,
            "duration_seconds": 3,
            "output_dir": out_dir
        }),
    );
    assert_eq!(one_time["schedule"]["schedule_kind"], "once");

    let weekly = server.call_ok(
        "broadcast_capture",
        json!({
            "action": "schedule_add",
            "name": "Weekly Midnight Jazz",
            "station_id": st_b_id,
            "schedule_kind": "weekly",
            "weekdays": ["mon", "fri"],
            "time_of_day": "20:00",
            "now_epoch_sec": future_base,
            "duration_seconds": 3,
            "output_dir": out_dir
        }),
    );
    assert_eq!(weekly["schedule"]["schedule_kind"], "weekly");
    let weekly_next = weekly["schedule"]["next_run_epoch_sec"].as_u64().unwrap();
    assert!(weekly_next > future_base);

    // Run due schedules at a future timestamp after both triggers
    let ran = server.call_ok(
        "broadcast_capture",
        json!({
            "action": "schedule_run_due",
            "now_epoch_sec": weekly_next + 60,
            "output_dir": out_dir
        }),
    );
    assert_eq!(
        ran["executed_count"], 2,
        "both one-time and weekly schedules must execute: {ran}"
    );
    let listed = server.call_ok("broadcast_capture", json!({"action": "schedule_list"}));
    let scheds = listed["schedules"].as_array().unwrap();
    let once_after = scheds
        .iter()
        .find(|s| s["name"] == "One-Time Jazz Special")
        .unwrap();
    assert_eq!(
        once_after["enabled"], false,
        "one-time schedule disables after firing"
    );
    let weekly_after = scheds
        .iter()
        .find(|s| s["name"] == "Weekly Midnight Jazz")
        .unwrap();
    assert_eq!(
        weekly_after["enabled"], true,
        "weekly schedule stays enabled"
    );
    assert!(
        weekly_after["next_run_epoch_sec"].as_u64().unwrap() > weekly_next,
        "weekly schedule must advance to its next future occurrence"
    );

    // 6. Scoped failure isolation (invalid action, unknown field, traversal path, non-HTTP URL)
    for bad in [
        json!({"action": "nonexistent"}),
        json!({"action": "status", "unexpected_field": 1}),
        json!({"action": "radio_record", "stream_url": "file:///etc/passwd"}),
        json!({"action": "status", "output_dir": "../escape"}),
    ] {
        let err = server.call_fail("broadcast_capture", bad.clone());
        assert!(!err.is_empty(), "expected scoped failure for {bad}");
    }
    // Subsequent valid call still succeeds cleanly
    let status = server.call_ok("broadcast_capture", json!({"action": "status"}));
    assert_eq!(status["stations_count"], 2);
    assert_eq!(status["podcasts_count"], 1);
    assert_eq!(status["schedules_count"], 3);
}

fn rtmp_amf0_str(s: &str) -> Vec<u8> {
    let mut out = vec![0x02];
    out.extend_from_slice(&(s.len() as u16).to_be_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

fn rtmp_amf0_num(n: f64) -> Vec<u8> {
    let mut out = vec![0x00];
    out.extend_from_slice(&n.to_be_bytes());
    out
}

fn rtmp_amf0_obj(fields: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0x03];
    for (k, v) in fields {
        out.extend_from_slice(&(k.len() as u16).to_be_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(v);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x09]);
    out
}

fn rtmp_chunk_pkt(csid: u8, msg_type: u8, stream_id: u32, payload: &[u8]) -> Vec<u8> {
    let len = payload.len() as u32;
    let mut out = vec![
        csid & 0x3F,
        0,
        0,
        0,
        (len >> 16) as u8,
        (len >> 8) as u8,
        len as u8,
        msg_type,
    ];
    out.extend_from_slice(&stream_id.to_le_bytes());
    for (idx, block) in payload.chunks(128).enumerate() {
        if idx > 0 {
            out.push(0xC0 | (csid & 0x3F));
        }
        out.extend_from_slice(block);
    }
    out
}

fn find_amf0_number(payload: &[u8], key: &str) -> Option<f64> {
    let kb = key.as_bytes();
    let klen = (kb.len() as u16).to_be_bytes();
    let mut needle = Vec::with_capacity(2 + kb.len() + 1);
    needle.extend_from_slice(&klen);
    needle.extend_from_slice(kb);
    needle.push(0x00); // AMF0 number marker
    let pos = payload
        .windows(needle.len())
        .position(|w| w == needle.as_slice())?;
    let start = pos + needle.len();
    if start + 8 > payload.len() {
        return None;
    }
    Some(f64::from_be_bytes(
        payload[start..start + 8].try_into().ok()?,
    ))
}

struct RtmpWireVerify {
    video_datarate_kbps: Option<f64>,
    audio_datarate_kbps: Option<f64>,
    video_packets: usize,
    audio_packets: usize,
}

fn spawn_rtmp_metadata_listener() -> (u16, thread::JoinHandle<RtmpWireVerify>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback RTMP");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept RTMP client");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut c0c1 = vec![0u8; 1537];
        stream.read_exact(&mut c0c1).expect("read C0+C1");
        let mut s1 = vec![0u8; 8];
        s1.extend_from_slice(&[0x5Au8; 1528]);
        let mut s0s1s2 = vec![3u8];
        s0s1s2.extend_from_slice(&s1);
        s0s1s2.extend_from_slice(&c0c1[1..]);
        stream.write_all(&s0s1s2).expect("write S0+S1+S2");
        let mut c2 = vec![0u8; 1536];
        stream.read_exact(&mut c2).expect("read C2");

        #[derive(Clone, Copy)]
        struct Hdr {
            len: usize,
            msg_type: u8,
        }
        let mut chunk_size = 128usize;
        let mut headers: std::collections::HashMap<u32, Hdr> = std::collections::HashMap::new();
        let mut video_datarate_kbps = None;
        let mut audio_datarate_kbps = None;
        let mut video_packets = 0usize;
        let mut audio_packets = 0usize;

        let read_basic = |s: &mut TcpStream| -> Option<(u8, u32)> {
            let mut b = [0u8; 1];
            s.read_exact(&mut b).ok()?;
            let fmt = b[0] >> 6;
            let low = (b[0] & 0x3F) as u32;
            let csid = if low == 0 {
                let mut x = [0u8; 1];
                s.read_exact(&mut x).ok()?;
                u32::from(x[0]) + 64
            } else if low == 1 {
                let mut x = [0u8; 2];
                s.read_exact(&mut x).ok()?;
                u32::from(u16::from_le_bytes(x)) + 64
            } else {
                low
            };
            Some((fmt, csid))
        };

        while let Some((fmt, csid)) = read_basic(&mut stream) {
            let prev = headers.get(&csid).copied();
            let hdr = match fmt {
                0 => {
                    let mut raw = [0u8; 11];
                    if stream.read_exact(&mut raw).is_err() {
                        break;
                    }
                    if [raw[0], raw[1], raw[2]] == [0xFF, 0xFF, 0xFF] {
                        let mut ext = [0u8; 4];
                        let _ = stream.read_exact(&mut ext);
                    }
                    Hdr {
                        len: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                        msg_type: raw[6],
                    }
                }
                1 => {
                    let mut raw = [0u8; 7];
                    if stream.read_exact(&mut raw).is_err() {
                        break;
                    }
                    Hdr {
                        len: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                        msg_type: raw[6],
                    }
                }
                2 => {
                    let mut raw = [0u8; 3];
                    if stream.read_exact(&mut raw).is_err() {
                        break;
                    }
                    prev.unwrap()
                }
                _ => prev.unwrap(),
            };
            headers.insert(csid, hdr);
            let mut payload = Vec::with_capacity(hdr.len);
            while payload.len() < hdr.len {
                if !payload.is_empty() && read_basic(&mut stream).is_none() {
                    break;
                }
                let want = (hdr.len - payload.len()).min(chunk_size);
                let mut part = vec![0u8; want];
                if stream.read_exact(&mut part).is_err() {
                    break;
                }
                payload.extend_from_slice(&part);
            }
            match hdr.msg_type {
                0x01 if payload.len() >= 4 => {
                    chunk_size =
                        (u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                            & 0x7FFF_FFFF) as usize;
                }
                0x14 => {
                    if payload.windows(7).any(|w| w == b"connect") {
                        let mut reply = rtmp_amf0_str("_result");
                        reply.extend_from_slice(&rtmp_amf0_num(1.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&rtmp_amf0_obj(&[(
                            "code",
                            rtmp_amf0_str("NetConnection.Connect.Success"),
                        )]));
                        let _ = stream.write_all(&rtmp_chunk_pkt(3, 0x14, 0, &reply));
                    } else if payload.windows(12).any(|w| w == b"createStream") {
                        let mut reply = rtmp_amf0_str("_result");
                        reply.extend_from_slice(&rtmp_amf0_num(2.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&rtmp_amf0_num(1.0));
                        let _ = stream.write_all(&rtmp_chunk_pkt(3, 0x14, 0, &reply));
                    } else if payload.windows(7).any(|w| w == b"publish") {
                        let mut reply = rtmp_amf0_str("onStatus");
                        reply.extend_from_slice(&rtmp_amf0_num(0.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&rtmp_amf0_obj(&[
                            ("level", rtmp_amf0_str("status")),
                            ("code", rtmp_amf0_str("NetStream.Publish.Start")),
                        ]));
                        let _ = stream.write_all(&rtmp_chunk_pkt(5, 0x14, 1, &reply));
                    }
                }
                0x12 => {
                    if let Some(v) = find_amf0_number(&payload, "videodatarate") {
                        video_datarate_kbps = Some(v);
                    }
                    if let Some(a) = find_amf0_number(&payload, "audiodatarate") {
                        audio_datarate_kbps = Some(a);
                    }
                }
                0x09 => video_packets += 1,
                0x08 => audio_packets += 1,
                _ => {}
            }
        }
        RtmpWireVerify {
            video_datarate_kbps,
            audio_datarate_kbps,
            video_packets,
            audio_packets,
        }
    });
    (port, handle)
}

#[test]
fn independent_stream_vs_record_settings_6_tracks_replay_hotkey_and_widget_digest() {
    let work = Work::new("settings-parity");

    // Configure streaming encoder/bitrate/rate-control independently from recording output
    work.cli(&["--settings-set", "stream.video_encoder=h264"]);
    work.cli(&["--settings-set", "stream.rate_control=cbr"]);
    work.cli(&["--settings-set", "stream.video_bitrate_kbps=2500"]);
    work.cli(&["--settings-set", "stream.video_max_bitrate_kbps=2500"]);
    work.cli(&["--settings-set", "stream.audio_bitrate_kbps=96"]);
    work.cli(&["--settings-set", "stream.keyframe_interval_sec=3"]);

    work.cli(&["--settings-set", "output.video_encoder=hevc"]);
    work.cli(&["--settings-set", "output.rate_control=vbr"]);
    work.cli(&["--settings-set", "output.video_bitrate_kbps=24000"]);
    work.cli(&["--settings-set", "output.video_max_bitrate_kbps=35000"]);
    work.cli(&["--settings-set", "output.audio_bitrate_kbps=320"]);
    work.cli(&["--settings-set", "output.keyframe_interval_sec=1"]);

    // Verify complete independence between stream.* and output.*
    assert_eq!(
        work.cli(&["--settings-get", "stream.video_encoder"])["value"],
        "h264"
    );
    assert_eq!(
        work.cli(&["--settings-get", "output.video_encoder"])["value"],
        "hevc"
    );
    assert_eq!(
        work.cli(&["--settings-get", "stream.rate_control"])["value"],
        "cbr"
    );
    assert_eq!(
        work.cli(&["--settings-get", "output.rate_control"])["value"],
        "vbr"
    );
    assert_eq!(
        work.cli(&["--settings-get", "stream.video_bitrate_kbps"])["value"],
        2500
    );
    assert_eq!(
        work.cli(&["--settings-get", "output.video_bitrate_kbps"])["value"],
        24000
    );
    assert_eq!(
        work.cli(&["--settings-get", "stream.audio_bitrate_kbps"])["value"],
        96
    );
    assert_eq!(
        work.cli(&["--settings-get", "output.audio_bitrate_kbps"])["value"],
        320
    );

    // Start a REAL loopback RTMP live stream WITHOUT per-target bitrate/keyframe overrides
    // and prove that `stream.*` encoder settings (NOT `output.*` recording settings) drive
    // BOTH the live encoder negotiation AND wire-level RTMP onMetaData + media packets!
    let (rtmp_port, rtmp_srv) = spawn_rtmp_metadata_listener();
    let _added = work.cli(&[
        "--streaming-outputs",
        &json!({
            "action": "add",
            "id": "live-stream",
            "name": "live-stream",
            "url": format!("rtmp://127.0.0.1:{rtmp_port}/live"),
            "stream_key": "sk_stream_parity_test",
            "width": 320,
            "height": 180,
            "frame_rate": 30,
            "audio_tracks": 1
        })
        .to_string(),
    ]);
    let fanout = work.cli(&[
        "--streaming-outputs",
        &json!({
            "action": "fanout",
            "targets": ["live-stream"],
            "frames": 3,
            "test_pattern": true
        })
        .to_string(),
    ]);
    let target = &fanout["targets"][0];
    assert_eq!(
        target["state"], "live",
        "stream target must go live: {fanout}"
    );
    assert_eq!(
        target["codec"], "h264",
        "stream must use stream.video_encoder=h264, not output=hevc: {fanout}"
    );
    assert_eq!(
        target["rate_control"], "cbr",
        "stream must use stream.rate_control=cbr, not output=vbr: {fanout}"
    );
    assert_eq!(
        target["video_bitrate_kbps"], 2500,
        "stream must use stream.video_bitrate_kbps=2500: {fanout}"
    );
    assert_eq!(
        target["video_max_bitrate_kbps"], 2500,
        "stream must use stream.video_max_bitrate_kbps=2500: {fanout}"
    );
    assert_eq!(
        target["audio_bitrate_kbps"], 96,
        "stream must use stream.audio_bitrate_kbps=96, not output=320: {fanout}"
    );
    assert_eq!(
        target["keyframe_interval_seconds"], 3,
        "stream must use stream.keyframe_interval_sec=3, not output=1: {fanout}"
    );

    let wire = rtmp_srv.join().expect("RTMP loopback listener finished");
    assert_eq!(
        wire.video_datarate_kbps,
        Some(2500.0),
        "wire RTMP onMetaData videodatarate must reflect stream.video_bitrate_kbps=2500"
    );
    assert_eq!(
        wire.audio_datarate_kbps,
        Some(96.0),
        "wire RTMP onMetaData audiodatarate must reflect stream.audio_bitrate_kbps=96"
    );
    assert!(
        wire.video_packets >= 3,
        "expected >= 3 RTMP video packets, got {}",
        wire.video_packets
    );
    assert!(
        wire.audio_packets >= 1,
        "expected >= 1 RTMP audio packet, got {}",
        wire.audio_packets
    );

    // Verify 6 recording audio tracks and replay-buffer hotkey defaults
    assert_eq!(
        work.cli(&["--settings-get", "output.record_audio_tracks"])["value"],
        "1,2,3,4,5,6"
    );
    assert_eq!(
        work.cli(&["--settings-get", "hotkeys.save_replay"])["value"],
        "Ctrl+Shift+B"
    );

    // Verify invalid settings are refused cleanly
    let bad = work.cli_fail(&["--settings-set", "stream.video_bitrate_kbps=0"]);
    assert!(!bad.is_empty());

    // Verify widget.disc-library.operations.dzv3 declares broadcast_capture with valid canonical digest
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let doc: Value = serde_json::from_str(&fs::read_to_string(&widget_path).unwrap()).unwrap();
    let bc = doc["controls"]
        .get("broadcast_capture")
        .expect("operations.dzv3 missing broadcast_capture control");
    let actions = bc["actions"].as_array().unwrap();
    assert!(actions.iter().any(|a| a == "radio_record_parallel"));
    assert!(actions.iter().any(|a| a == "podcast_sync"));
    assert!(actions.iter().any(|a| a == "schedule_run_due"));
    assert!(actions.iter().any(|a| a == "schedule_start"));
    assert!(actions.iter().any(|a| a == "schedule_stop"));
    assert!(actions.iter().any(|a| a == "schedule_status"));
    let fields = bc["fields"].as_array().unwrap();
    assert!(fields.iter().any(|f| f == "poll_interval_ms:uint"));
    let declared = doc["content_digest"].as_str().unwrap();
    let mut body = doc.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let computed = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&body).unwrap().as_bytes())
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );
}
