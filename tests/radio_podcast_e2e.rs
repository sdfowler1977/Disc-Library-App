//! End-to-end coverage of internet radio recording, scheduled radio capture,
//! multi-station parallel capture, ICY track splitting, wishlist archival,
//! and podcast subscription/download/scheduled polling across CLI and served MCP.

use disc_library::audio_track_splitter::audio_codecs::PcmTrack;
use disc_library::audio_track_splitter::stream::write_wav;
use disc_library::capture_studio_widgets::canonical_digest;
use serde_json::{json, Value};

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("radio-podcast-fixtures")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.current_dir(dir).env("DISC_LIBRARY_DATA", dir);
    cmd
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let out = process(dir).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "{args:?} failed:\nstderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{args:?} invalid JSON: {e}"))
}

fn cli_fail(dir: &Path, args: &[&str]) -> String {
    let out = process(dir).args(args).output().unwrap();
    assert!(
        !out.status.success(),
        "{args:?} unexpectedly succeeded: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn synth_wav(freq_hz: f32, duration_ms: usize) -> Vec<u8> {
    let sr = 16_000u32;
    let frames = (sr as usize * duration_ms) / 1000;
    let mut samples = Vec::with_capacity(frames);
    for i in 0..frames {
        let s = (i as f32 * freq_hz * std::f32::consts::TAU / sr as f32).sin() * 0.4;
        samples.push(s);
    }
    let pcm = PcmTrack::new(sr, 1, samples);
    write_wav(&pcm).unwrap()
}

fn build_icy_stream_body(metaint: usize, tracks: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (index, &(title, audio)) in tracks.iter().enumerate() {
        // ICY title changes apply to the following audio interval. Announce
        // each change before the next WAV header so both tracks can decode.
        let mut intervals = audio.chunks(metaint).peekable();
        while let Some(chunk) = intervals.next() {
            let first = out.is_empty();
            out.extend_from_slice(chunk);
            out.resize(out.len() + metaint - chunk.len(), 0);
            let announcement = if first {
                Some(title)
            } else if intervals.peek().is_none() {
                tracks.get(index + 1).map(|(next, _)| *next)
            } else {
                None
            };
            if let Some(title) = announcement {
                let raw = format!("StreamTitle='{title}';");
                let blocks = u8::try_from(raw.len().div_ceil(16)).unwrap();
                out.push(blocks);
                out.extend_from_slice(raw.as_bytes());
                out.resize(out.len() + (usize::from(blocks) * 16 - raw.len()), 0);
            } else {
                out.push(0);
            }
        }
    }
    out
}

/// Spawn a lightweight local HTTP server serving both Icecast/Shoutcast radio
/// streams (`/radio1`, `/radio2`) and a live RSS 2.0 podcast feed (`/podcast.xml`,
/// `/ep1.wav`, `/ep2.wav`) whose feed XML can be updated mid-test.
struct MockMediaServer {
    base_url: String,
    feed_xml: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockMediaServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let base_url = format!("http://127.0.0.1:{port}");

        let ep1_wav = Arc::new(synth_wav(440.0, 400));
        let ep2_wav = Arc::new(synth_wav(660.0, 400));
        let r1_t1 = synth_wav(330.0, 250);
        let r1_t2 = synth_wav(550.0, 250);
        let radio1_body = Arc::new(build_icy_stream_body(
            2048,
            &[
                ("Miles Quartet - Blue Horizon", &r1_t1),
                ("Nina Trio - Midnight Rain", &r1_t2),
            ],
        ));
        let r2_t1 = synth_wav(720.0, 250);
        let radio2_body = Arc::new(build_icy_stream_body(
            2048,
            &[("Orion Ensemble - Solar Drift", &r2_t1)],
        ));

        let initial_feed = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal Craft Podcast</title>
    <itunes:author>Broadcast Desk</itunes:author>
    <language>en-us</language>
    <description>Technical audio production and broadcast workflows.</description>
    <item>
      <guid>ep-001</guid>
      <title>Episode One - Reference Tone</title>
      <pubDate>Fri, 25 Dec 2026 12:00:00 GMT</pubDate>
      <itunes:duration>00:01</itunes:duration>
      <enclosure url="{base_url}/ep1.wav" length="{}" type="audio/wav"/>
    </item>
  </channel>
</rss>"#,
            ep1_wav.len()
        );
        let feed_xml = Arc::new(Mutex::new(initial_feed));
        let stop = Arc::new(AtomicBool::new(false));

        let feed_clone = Arc::clone(&feed_xml);
        let stop_clone = Arc::clone(&stop);
        let ep1_c = Arc::clone(&ep1_wav);
        let ep2_c = Arc::clone(&ep2_wav);
        let r1_c = Arc::clone(&radio1_body);
        let r2_c = Arc::clone(&radio2_body);

        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        match path {
                            "/radio1" => {
                                let hdr = format!(
                                    "ICY 200 OK\r\nContent-Type: audio/wav\r\nicy-name: Jazz Horizon FM\r\nicy-genre: Jazz\r\nicy-br: 256\r\nicy-metaint: 2048\r\nConnection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&r1_c);
                            }
                            "/radio2" => {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nicy-name: Ambient Orbit\r\nicy-genre: Ambient\r\nicy-br: 192\r\nicy-metaint: 2048\r\nConnection: close\r\n\r\n"
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&r2_c);
                            }
                            "/podcast.xml" => {
                                let xml = feed_clone.lock().unwrap().clone();
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    xml.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(xml.as_bytes());
                            }
                            "/ep1.wav" => {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    ep1_c.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&ep1_c);
                            }
                            "/ep2.wav" => {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    ep2_c.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(&ep2_c);
                            }
                            "/live_endless" => {
                                let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nicy-name: Endless Live FM\r\nicy-genre: Live\r\nicy-br: 192\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(hdr.as_bytes());
                                let chunk = &ep1_c[..ep1_c.len().min(2048)];
                                let start = std::time::Instant::now();
                                // Stream continuously until client stops at max_duration (safety cap 10s).
                                while start.elapsed() < Duration::from_secs(10) {
                                    if stream.write_all(chunk).is_err() {
                                        break;
                                    }
                                    thread::sleep(Duration::from_millis(40));
                                }
                            }
                            _ => {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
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
            feed_xml,
            stop,
            handle: Some(handle),
        }
    }

    fn publish_episode_two(&self) {
        let ep1_len = synth_wav(440.0, 400).len();
        let ep2_len = synth_wav(660.0, 400).len();
        let updated = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal Craft Podcast</title>
    <itunes:author>Broadcast Desk</itunes:author>
    <language>en-us</language>
    <item>
      <guid>ep-002</guid>
      <title>Episode Two - Scheduled Auto Download</title>
      <pubDate>Sat, 26 Dec 2026 12:00:00 GMT</pubDate>
      <enclosure url="{0}/ep2.wav" length="{ep2_len}" type="audio/wav"/>
    </item>
    <item>
      <guid>ep-001</guid>
      <title>Episode One - Reference Tone</title>
      <pubDate>Fri, 25 Dec 2026 12:00:00 GMT</pubDate>
      <enclosure url="{0}/ep1.wav" length="{ep1_len}" type="audio/wav"/>
    </item>
  </channel>
</rss>"#,
            self.base_url
        );
        *self.feed_xml.lock().unwrap() = updated;
    }
}

impl Drop for MockMediaServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct ServedMcp {
    child: Child,
    port: u16,
    token: String,
    req_id: AtomicUsize,
}

impl ServedMcp {
    fn start(dir: &Path) -> Self {
        Self::start_with_poll(dir, None)
    }

    fn start_with_poll(dir: &Path, poll_ms: Option<u64>) -> Self {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let mut cmd = process(dir);
        if let Some(ms) = poll_ms {
            cmd.env("DISC_LIBRARY_SCHEDULE_POLL_MS", ms.to_string());
        }
        let mut child = cmd
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let mut ready = false;
        for _ in 0..20 {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            if line.starts_with("http://127.0.0.1:")
                || line.contains("/mcp")
                || line.contains("listening")
                || line.contains(&port.to_string())
            {
                ready = true;
                break;
            }
        }
        if !ready {
            let mut err_buf = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_buf);
            }
            panic!("serve failed to start on port {port}: stdout={line:?} stderr={err_buf:?}");
        }
        let token = fs::read_to_string(dir.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self {
            child,
            port,
            token,
            req_id: AtomicUsize::new(1),
        }
    }

    fn call_tool(&self, name: &str, args: Value) -> (bool, Value) {
        let id = self.req_id.fetch_add(1, Ordering::Relaxed);
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        })
        .to_string();
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.token,
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        let _ = s.read_to_end(&mut raw);
        let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let payload: Value = serde_json::from_slice(&raw[sep + 4..]).unwrap();
        if let Some(err) = payload.get("error") {
            return (false, err.clone());
        }
        let result = &payload["result"];
        let is_err = result["isError"].as_bool().unwrap_or(false);
        let text = result["content"][0]["text"].as_str().unwrap_or("{}");
        let parsed = serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }));
        (!is_err, parsed)
    }
}

impl Drop for ServedMcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn decimal_radio_slugs_and_numeric_store_ids_remain_distinct_across_cli_and_rpc() {
    let dir = scratch("radio-removal");
    let mcp = ServedMcp::start(&dir);
    let radio =
        |action: &str, args: Value| cli(&dir, &["--radio-recorder", action, &args.to_string()]);
    let legacy = radio(
        "wishlist_add",
        json!({"store_path": dir.join("radio_schedules.json"), "title": "Evening show"}),
    );
    let number = legacy["entry"]["id"].as_u64().unwrap();
    let slug = number.to_string();
    for id in [&slug, "0042"] {
        let item = radio("wishlist_add", json!({"id": id, "query": "Morning show"}));
        assert_eq!(item["item"]["id"], id);
    }
    let (ok, removed) = mcp.call_tool(
        "radio_recorder",
        json!({"action":"wishlist_remove", "id":slug}),
    );
    assert!(ok, "{removed}");
    assert_eq!(removed["removed_id"], slug);
    let (ok, missing) = mcp.call_tool(
        "radio_recorder",
        json!({"action":"wishlist_remove", "id":slug}),
    );
    assert!(
        !ok && missing.to_string().contains("not found"),
        "{missing}"
    );
    let (ok, status) = mcp.call_tool("podcast_manager", json!({"action":"status"}));
    assert!(ok, "{status}");
    assert_eq!(status["action"], "status");
    let numeric = radio("wishlist_remove", json!({"id":number}));
    assert_eq!(numeric["removed"], true, "{numeric}");
    let remaining = radio("wishlist_list", json!({}));
    assert_eq!(remaining["count"], 1);
    assert_eq!(remaining["items"][0]["id"], "0042");

    radio(
        "station_add",
        json!({"id":"station", "name":"News", "url":"http://127.0.0.1:9/stream"}),
    );
    let schedule = radio(
        "schedule_add",
        json!({
            "id":"42", "name":"News", "station_id":"station", "start_utc":"2040-01-01T00:00:00Z"
        }),
    );
    assert_eq!(schedule["schedule"]["id"], "42");
    let (ok, removed) = mcp.call_tool(
        "radio_recorder",
        json!({"action":"schedule_remove", "id":"42"}),
    );
    assert!(ok, "{removed}");
    assert_eq!(removed["removed_id"], "42");
    assert_eq!(radio("schedule_list", json!({}))["schedules"], json!([]));
    drop(mcp);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn radio_recording_multi_station_wishlist_and_schedules_work_end_to_end() {
    let dir = scratch("radio-e2e");
    let server = MockMediaServer::start();

    // 1. Add two stations via CLI.
    let s1 = cli(
        &dir,
        &[
            "--radio-recorder",
            "station_add",
            &json!({
                "id": "jazz-horizon",
                "name": "Jazz Horizon FM",
                "url": format!("{}/radio1", server.base_url),
                "genre": "Jazz",
                "country": "US"
            })
            .to_string(),
        ],
    );
    assert_eq!(s1["station"]["id"], "jazz-horizon");

    let s2 = cli(
        &dir,
        &[
            "--radio-recorder",
            "station_add",
            &json!({
                "id": "ambient-orbit",
                "name": "Ambient Orbit",
                "url": format!("{}/radio2", server.base_url),
                "genre": "Ambient",
                "country": "UK"
            })
            .to_string(),
        ],
    );
    assert_eq!(s2["stations_count"], 2);

    // 2. Add a wishlist item matching "Blue Horizon".
    let wl = cli(
        &dir,
        &[
            "--radio-recorder",
            "wishlist_add",
            &json!({"query": "Blue Horizon", "artist": "Miles Quartet"}).to_string(),
        ],
    );
    assert_eq!(wl["count"], 1);

    // 3. Record station 1 with ICY StreamTitle splitting + wishlist capture.
    let out_dir = dir.join("radio_out");
    let rec = cli(
        &dir,
        &[
            "--radio-recorder",
            "record_station",
            &json!({
                "station_id": "jazz-horizon",
                "output_dir": out_dir,
                "duration_seconds": 3,
                "split_on_metadata": true,
                "write_tags": true
            })
            .to_string(),
        ],
    );
    assert_eq!(
        rec["tracks_written"], 2,
        "must split both ICY StreamTitle tracks: {rec}"
    );
    assert_eq!(
        rec["wishlist_matches"], 1,
        "wishlist must match Blue Horizon: {rec}"
    );
    assert!(rec["total_audio_bytes"].as_u64().unwrap() > 1000);
    for t in rec["tracks"].as_array().unwrap() {
        let p = Path::new(t["path"].as_str().unwrap());
        assert!(p.is_file(), "split track missing on disk: {}", p.display());
        assert!(fs::metadata(p).unwrap().len() > 100);
    }
    let wl_copy = Path::new(rec["tracks"][0]["wishlist_copy"].as_str().unwrap());
    assert!(wl_copy.is_file(), "wishlist copy missing on disk");

    // 4. Simultaneous multi-station parallel capture.
    let multi = cli(
        &dir,
        &[
            "--radio-recorder",
            "record_multi",
            &json!({
                "station_ids": ["jazz-horizon", "ambient-orbit"],
                "output_dir": dir.join("multi_out"),
                "duration_seconds": 3,
                "max_parallel_stations": 2
            })
            .to_string(),
        ],
    );
    assert_eq!(multi["requested"], 2);
    assert_eq!(
        multi["succeeded"], 2,
        "both parallel stations must succeed: {multi}"
    );
    assert_eq!(multi["failed"], 0);

    // 5. Scheduled radio recording (daily recurrence + one-shot) & due execution.
    let sched_daily = cli(
        &dir,
        &[
            "--radio-recorder",
            "schedule_add",
            &json!({
                "id": "daily-jazz",
                "name": "Morning Jazz",
                "station_id": "jazz-horizon",
                "start_utc": "2026-12-26T08:00:00Z",
                "duration_seconds": 2,
                "recurrence": "daily",
                "output_dir": dir.join("sched_out")
            })
            .to_string(),
        ],
    );
    assert_eq!(sched_daily["schedule"]["recurrence"], "daily");

    let sched_once = cli(
        &dir,
        &[
            "--radio-recorder",
            "schedule_add",
            &json!({
                "id": "once-ambient",
                "name": "Special Ambient",
                "station_id": "ambient-orbit",
                "start_utc": "2026-12-26T08:30:00Z",
                "duration_seconds": 2,
                "recurrence": "once",
                "output_dir": dir.join("sched_out")
            })
            .to_string(),
        ],
    );
    assert_eq!(sched_once["schedule"]["recurrence"], "once");

    let ran = cli(
        &dir,
        &[
            "--radio-recorder",
            "schedule_run_due",
            &json!({"now_utc": "2026-12-26T09:00:00Z"}).to_string(),
        ],
    );
    assert_eq!(
        ran["executed_count"], 2,
        "both due schedules must execute: {ran}"
    );
    assert_eq!(ran["succeeded"], 2);
    assert_eq!(ran["runs"][0]["next_run_utc"], "2026-12-27T08:00:00Z");
    assert_eq!(ran["runs"][0]["enabled"], true);
    assert_eq!(
        ran["runs"][1]["enabled"], false,
        "one-shot schedule disables after run"
    );

    // 6. History records captured tracks.
    let hist = cli(&dir, &["--radio-recorder", "history"]);
    assert!(hist["count"].as_u64().unwrap() >= 4);

    // 7. Strict rejection of unknown fields & bad actions.
    let err = cli_fail(
        &dir,
        &[
            "--radio-recorder",
            r#"{"action":"status","bogus_field":123}"#,
        ],
    );
    assert!(err.contains("bogus_field") || err.contains("unknown field"));
    let bad_act = cli_fail(&dir, &["--radio-recorder", r#"{"action":"fly_to_moon"}"#]);
    assert!(bad_act.contains("unknown action"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn podcast_subscriptions_transcode_scheduled_poll_and_mcp_parity_work_end_to_end() {
    let dir = scratch("podcast-e2e");
    let server = MockMediaServer::start();

    // 1. Subscribe via CLI.
    let sub = cli(
        &dir,
        &[
            "--podcast-manager",
            "subscribe",
            &json!({
                "feed_url": format!("{}/podcast.xml", server.base_url),
                "output_dir": dir.join("podcasts"),
                "output_format": "flac",
                "poll_interval_minutes": 30,
                "auto_download": true
            })
            .to_string(),
        ],
    );
    let sub_id = sub["subscription_id"].as_str().unwrap().to_owned();
    assert_eq!(sub["title"], "Signal Craft Podcast");
    assert_eq!(sub["episodes_count"], 1);

    // 2. Download episode 0 and transcode WAV -> FLAC via owned Rust FLAC encoder!
    let dl = cli(
        &dir,
        &[
            "--podcast-manager",
            "download_episode",
            &json!({
                "subscription_id": sub_id,
                "episode_index": 0,
                "output_format": "flac",
                "write_tags": true
            })
            .to_string(),
        ],
    );
    let ep1_path = PathBuf::from(dl["path"].as_str().unwrap());
    assert!(ep1_path.is_file());
    let ep1_bytes = fs::read(&ep1_path).unwrap();
    assert_eq!(
        &ep1_bytes[..4],
        b"fLaC",
        "transcoded podcast episode must be real FLAC"
    );

    // 3. Publish episode 2 on the server, advance time past poll interval, run scheduled poll!
    server.publish_episode_two();
    let sched_run = cli(
        &dir,
        &[
            "--podcast-manager",
            "schedule_run_due",
            &json!({"now_utc": "2030-01-01T00:00:00Z"}).to_string(),
        ],
    );
    assert_eq!(sched_run["executed_count"], 1);
    assert_eq!(sched_run["runs"][0]["new_episodes_discovered"], 1);
    assert_eq!(sched_run["total_downloaded"], 1);

    // 4. Verify served MCP RPC parity & strict schema enforcement!
    let mcp = ServedMcp::start(&dir);
    let (ok_list, mcp_subs) =
        mcp.call_tool("podcast_manager", json!({"action": "list_subscriptions"}));
    assert!(ok_list, "MCP list_subscriptions failed: {mcp_subs}");
    assert_eq!(mcp_subs["count"], 1);
    assert_eq!(mcp_subs["subscriptions"][0]["episodes_count"], 2);
    assert_eq!(mcp_subs["subscriptions"][0]["downloaded_count"], 2);

    let (ok_radio, mcp_radio) = mcp.call_tool("radio_recorder", json!({"action": "status"}));
    assert!(ok_radio, "MCP radio_recorder status failed: {mcp_radio}");
    assert_eq!(mcp_radio["action"], "status");

    let (ok_bad, _) = mcp.call_tool(
        "podcast_manager",
        json!({"action": "status", "unexpected_prop": true}),
    );
    assert!(!ok_bad, "MCP must reject unknown fields on podcast_manager");

    // 5. Unsubscribe removes subscription while preserving downloaded audio files (R2/R14).
    let unsub = cli(
        &dir,
        &[
            "--podcast-manager",
            "unsubscribe",
            &json!({"subscription_id": sub_id}).to_string(),
        ],
    );
    assert_eq!(unsub["files_preserved"], true);
    assert!(
        ep1_path.is_file(),
        "unsubscribe must preserve downloaded files"
    );

    // 6. Verify operations widget declaration digest & presence of both operations.
    let dzv3 = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .unwrap();
    let doc: Value = serde_json::from_str(&dzv3).unwrap();
    assert!(doc["controls"]["radio_recorder"].is_object());
    assert!(doc["controls"]["podcast_manager"].is_object());
    assert_eq!(
        doc["content_digest"].as_str().unwrap(),
        canonical_digest(&dzv3),
        "operations widget content_digest must match canonical digest"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unattended_server_scheduler_yolo_caps_and_non_sequence_collisions_work_end_to_end() {
    let dir = scratch("radio-unattended-yolo-e2e");
    let server = MockMediaServer::start();

    // 1. Verify Standard vs YOLO byte caps via CLI and `--memory-budget-mode yolo`.
    let std_rec = cli(
        &dir,
        &[
            "--radio-recorder",
            "record_station",
            &json!({
                "name": "Jazz Horizon FM",
                "url": format!("{}/radio1", server.base_url),
                "output_dir": dir.join("cap_out"),
                "duration_seconds": 2,
                "max_bytes": 1_073_741_824u64,
                "resource_mode": "standard"
            })
            .to_string(),
        ],
    );
    assert_eq!(std_rec["resource_mode"], "standard");
    assert_eq!(std_rec["software_io_caps_lifted"], false);
    assert_eq!(
        std_rec["effective_max_bytes"].as_u64(),
        Some(512 * 1024 * 1024),
        "Standard mode must keep 512 MiB ceiling: {std_rec}"
    );

    // Second recording into the EXACT same output_dir exercises F-07 collision naming AND F-06 YOLO cap lifting!
    let yolo_rec = cli(
        &dir,
        &[
            "--radio-recorder",
            "record_station",
            &json!({
                "name": "Jazz Horizon FM",
                "url": format!("{}/radio1", server.base_url),
                "output_dir": dir.join("cap_out"),
                "duration_seconds": 2,
                "max_bytes": 1_073_741_824u64,
                "resource_mode": "yolo"
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_rec["resource_mode"], "yolo");
    assert_eq!(yolo_rec["software_io_caps_lifted"], true);
    assert_eq!(
        yolo_rec["effective_max_bytes"].as_u64(),
        Some(1_073_741_824),
        "YOLO mode must lift 512 MiB ceiling: {yolo_rec}"
    );
    for t in yolo_rec["tracks"].as_array().unwrap() {
        let p = t["path"].as_str().unwrap();
        assert!(
            !p.contains("(2)") && !p.contains("(3)"),
            "collision output name must not use sequence suffixes: {p}"
        );
        assert!(Path::new(p).is_file(), "collision track missing: {p}");
    }

    // YOLO with omitted max_bytes lifts the cap completely (effective_max_bytes = null).
    let yolo_uncapped = cli(
        &dir,
        &[
            "--memory-budget-mode",
            "yolo",
            "--radio-recorder",
            "record_station",
            &json!({
                "name": "Endless Live FM",
                "url": format!("{}/live_endless", server.base_url),
                "output_dir": dir.join("live_out"),
                "duration_seconds": 1
            })
            .to_string(),
        ],
    );
    assert_eq!(yolo_uncapped["resource_mode"], "yolo");
    assert_eq!(yolo_uncapped["software_io_caps_lifted"], true);
    assert!(
        yolo_uncapped["effective_max_bytes"].is_null(),
        "YOLO mode with omitted max_bytes must lift cap completely: {yolo_uncapped}"
    );
    assert!(yolo_uncapped["total_audio_bytes"].as_u64().unwrap() > 1000);

    // 2. Prepare a due radio schedule + a due podcast refresh BEFORE starting `--serve`,
    //    then start `--serve` and verify BOTH execute unattended WITHOUT calling `schedule_run_due`!
    cli(
        &dir,
        &[
            "--radio-recorder",
            "station_add",
            &json!({
                "id": "unattended-fm",
                "name": "Unattended FM",
                "url": format!("{}/radio2", server.base_url),
                "genre": "Ambient"
            })
            .to_string(),
        ],
    );
    let auto_radio_dir = dir.join("unattended_radio");
    cli(
        &dir,
        &[
            "--radio-recorder",
            "schedule_add",
            &json!({
                "id": "unattended-radio-job",
                "name": "Unattended Radio Capture",
                "station_id": "unattended-fm",
                "start_utc": "2020-01-01T00:00:00Z",
                "duration_seconds": 1,
                "recurrence": "once",
                "output_dir": auto_radio_dir
            })
            .to_string(),
        ],
    );

    let auto_pod_dir = dir.join("unattended_podcasts");
    let sub = cli(
        &dir,
        &[
            "--podcast-manager",
            "subscribe",
            &json!({
                "feed_url": format!("{}/podcast.xml", server.base_url),
                "output_dir": auto_pod_dir,
                "output_format": "flac",
                "poll_interval_minutes": 5,
                "auto_download": true
            })
            .to_string(),
        ],
    );
    let sub_id = sub["subscription_id"].as_str().unwrap().to_owned();
    // Set `next_refresh_utc` in the past via schedule_set + now_utc so the podcast poll is due now.
    cli(
        &dir,
        &[
            "--podcast-manager",
            "schedule_set",
            &json!({
                "subscription_id": sub_id,
                "poll_interval_minutes": 5,
                "auto_download": true,
                "schedule_enabled": true,
                "now_utc": "2020-01-01T00:00:00Z"
            })
            .to_string(),
        ],
    );
    server.publish_episode_two();

    // Launch real headless server (`--serve`); DO NOT call `schedule_run_due`!
    let mcp = ServedMcp::start_with_poll(&dir, Some(150));
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut radio_done = false;
    let mut podcast_done = false;
    while std::time::Instant::now() < deadline && !(radio_done && podcast_done) {
        let (ok_r, scheds) = mcp.call_tool("radio_recorder", json!({"action": "schedule_list"}));
        if ok_r {
            if let Some(arr) = scheds["schedules"].as_array() {
                if arr.iter().any(|s| {
                    s["id"] == "unattended-radio-job"
                        && s["last_status"] == "completed"
                        && s["run_count"].as_u64().unwrap_or(0) >= 1
                }) {
                    radio_done = true;
                }
            }
        }
        let (ok_p, subs) =
            mcp.call_tool("podcast_manager", json!({"action": "list_subscriptions"}));
        if ok_p {
            if let Some(arr) = subs["subscriptions"].as_array() {
                if arr.iter().any(|s| {
                    s["id"] == sub_id
                        && s["episodes_count"].as_u64().unwrap_or(0) >= 2
                        && s["downloaded_count"].as_u64().unwrap_or(0) >= 1
                }) {
                    podcast_done = true;
                }
            }
        }
        if !(radio_done && podcast_done) {
            thread::sleep(Duration::from_millis(100));
        }
    }
    assert!(
        radio_done,
        "unattended server must run due radio schedule without manual Run due"
    );
    assert!(
        podcast_done,
        "unattended server must run due podcast poll without manual Run due"
    );

    // Verify truthful scheduler status telemetry on both operations.
    let (ok_rs, rs) = mcp.call_tool("radio_recorder", json!({"action": "status"}));
    assert!(ok_rs, "radio status failed: {rs}");
    assert_eq!(rs["scheduler"]["active"], true, "{rs}");
    assert_eq!(rs["scheduler"]["owner"], "headless_server", "{rs}");
    assert_eq!(rs["scheduler"]["startup_scan_completed"], true, "{rs}");
    assert!(rs["scheduler"]["ticks"].as_u64().unwrap_or(0) >= 1, "{rs}");

    let (ok_ps, ps) = mcp.call_tool("podcast_manager", json!({"action": "status"}));
    assert!(ok_ps, "podcast status failed: {ps}");
    assert_eq!(ps["scheduler"]["active"], true, "{ps}");
    assert!(
        ps["scheduler"]["podcast_runs_executed"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "{ps}"
    );

    // Explicit manual `schedule_run_due` still works cleanly too.
    let (ok_manual, manual_res) =
        mcp.call_tool("radio_recorder", json!({"action": "schedule_run_due"}));
    assert!(
        ok_manual,
        "manual schedule_run_due must remain operational: {manual_res}"
    );
    assert_eq!(manual_res["executed_count"], 0);

    drop(mcp);
    let _ = fs::remove_dir_all(&dir);
}

fn assert_m4b_audio(path: &Path, source_frames: usize) {
    use disc_library::audio_track_splitter::stream::{decode_input, detect_format};
    assert_eq!(
        path.extension().and_then(|e| e.to_str()),
        Some("m4b"),
        "{path:?}"
    );
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.get(4..12), Some(b"ftypM4B ".as_slice()), "{path:?}");
    let format = detect_format(&bytes).expect("unrecognized M4B container");
    let pcm = decode_input(format, &bytes, path).expect("M4B must decode cleanly");
    assert_eq!((pcm.sample_rate, pcm.channels), (16_000, 1));
    assert!(
        pcm.frames() >= source_frames,
        "{path:?} has only {} frames",
        pcm.frames()
    );
    assert!(
        pcm.samples.iter().any(|s| s.abs() > 0.01),
        "{path:?} is silent"
    );
}

#[test]
fn m4b_output_format_works_end_to_end_for_radio_and_podcast_settings_and_operations() {
    let dir = scratch("radio-podcast-m4b-e2e");
    let server = MockMediaServer::start();

    // Persist `m4b` through the shared radio/podcast settings that engine_cli injects
    // into `radio_recorder` and `podcast_manager`.
    let set_radio = process(&dir)
        .args(["--settings-set", "radio.output_format=m4b"])
        .output()
        .unwrap();
    assert!(
        set_radio.status.success(),
        "--settings-set radio.output_format=m4b failed: {}",
        String::from_utf8_lossy(&set_radio.stderr)
    );
    let set_podcast = process(&dir)
        .args(["--settings-set", "podcast.output_format=m4b"])
        .output()
        .unwrap();
    assert!(
        set_podcast.status.success(),
        "--settings-set podcast.output_format=m4b failed: {}",
        String::from_utf8_lossy(&set_podcast.stderr)
    );

    // 1. Radio status reports `m4b` as both active output_format and supported_formats.
    for operation in ["--radio-recorder", "--podcast-manager"] {
        let error = cli_fail(
            &dir,
            &[operation, "status", r#"{"output_format":"invalid"}"#],
        );
        assert!(error.contains("Unsupported audio output format"), "{error}");
    }
    let r_status = cli(&dir, &["--radio-recorder", "status"]);
    assert_eq!(r_status["output_format"], "m4b", "{r_status}");
    assert!(
        r_status["supported_formats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "m4b"),
        "radio supported_formats must include m4b: {r_status}"
    );

    // 2. Radio station_add, schedule_add, and record_station inherit `radio.output_format=m4b`
    // and emit a real M4B (`ftyp` + `M4B ` major brand) container with decodable AAC-LC audio.
    cli(
        &dir,
        &[
            "--radio-recorder",
            "station_add",
            &json!({
                "id": "m4b-jazz",
                "name": "M4B Jazz FM",
                "url": format!("{}/radio1", server.base_url),
                "genre": "Jazz"
            })
            .to_string(),
        ],
    );
    let r_sched = cli(
        &dir,
        &[
            "--radio-recorder",
            "schedule_add",
            &json!({
                "name": "Morning M4B",
                "station_id": "m4b-jazz",
                "start_utc": "2026-12-27T08:00:00Z",
                "duration_seconds": 10
            })
            .to_string(),
        ],
    );
    assert_eq!(r_sched["schedule"]["output_format"], "m4b", "{r_sched}");

    let radio_out_dir = dir.join("radio_m4b");
    let rec = cli(
        &dir,
        &[
            "--radio-recorder",
            "record_station",
            &json!({
                "station_id": "m4b-jazz",
                "output_dir": radio_out_dir,
                "duration_seconds": 2
            })
            .to_string(),
        ],
    );
    let radio_files = rec["tracks"].as_array().expect("radio tracks array");
    assert_eq!(
        radio_files.len(),
        2,
        "both ICY tracks must be converted: {rec}"
    );
    for entry in radio_files {
        assert_eq!(entry["format"], "m4b", "{entry}");
        assert_m4b_audio(Path::new(entry["path"].as_str().unwrap()), 4_000);
    }

    // The hub shares the encoder. A non-audio response must never be saved
    // under the requested extension or prevent a later recording.
    let hub_dir = dir.join("hub_m4b");
    let hub_request = |endpoint: &str| {
        json!({
            "stream_url": format!("{}/{endpoint}", server.base_url),
            "output_dir": hub_dir,
            "output_format": "m4b",
            "split_songs": false
        })
        .to_string()
    };
    let bad = cli_fail(
        &dir,
        &["--radio-hub", "record_stream", &hub_request("podcast.xml")],
    );
    assert!(bad.contains("Cannot identify radio audio"), "{bad}");
    assert!(fs::read_dir(&hub_dir).unwrap().next().is_none());
    let hub = cli(
        &dir,
        &["--radio-hub", "record_stream", &hub_request("ep1.wav")],
    );
    assert_m4b_audio(Path::new(hub["tracks"][0]["path"].as_str().unwrap()), 6_400);

    // 3. Podcast status, subscribe, schedule_set, and download_episode inherit
    // `podcast.output_format=m4b` and produce a real decodable M4B file.
    let p_status = cli(&dir, &["--podcast-manager", "status"]);
    assert_eq!(p_status["output_format"], "m4b", "{p_status}");
    assert!(
        p_status["supported_formats"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "m4b"),
        "podcast supported_formats must include m4b: {p_status}"
    );

    let pod_out_dir = dir.join("podcast_m4b");
    let sub = cli(
        &dir,
        &[
            "--podcast-manager",
            "subscribe",
            &json!({
                "feed_url": format!("{}/podcast.xml", server.base_url),
                "output_dir": pod_out_dir
            })
            .to_string(),
        ],
    );
    let sub_id = sub["subscription_id"].as_str().unwrap().to_owned();
    assert_eq!(sub["output_format"], "m4b", "{sub}");

    let p_sched = cli(
        &dir,
        &[
            "--podcast-manager",
            "schedule_set",
            &json!({
                "subscription_id": sub_id,
                "poll_interval_minutes": 15,
                "auto_download": false,
                "schedule_enabled": true
            })
            .to_string(),
        ],
    );
    assert_eq!(p_sched["output_format"], "m4b", "{p_sched}");

    let dl = cli(
        &dir,
        &[
            "--podcast-manager",
            "download_episode",
            &json!({
                "subscription_id": sub_id,
                "guid": "ep-001"
            })
            .to_string(),
        ],
    );
    assert_eq!(dl["format"], "m4b", "{dl}");
    assert_m4b_audio(Path::new(dl["path"].as_str().unwrap()), 6_400);

    let mcp = ServedMcp::start(&dir);
    let (ok, multi) = mcp.call_tool(
        "radio_recorder",
        json!({
            "action": "record_multi",
            "station_ids": ["m4b-jazz"],
            "output_dir": dir.join("multi_m4b"),
            "duration_seconds": 2
        }),
    );
    assert!(ok, "{multi}");
    assert_eq!(multi["succeeded"], 1, "{multi}");
    let tracks = multi["results"][0]["receipt"]["tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 2, "{multi}");
    for track in tracks {
        assert_eq!(track["format"], "m4b", "{track}");
        assert_m4b_audio(Path::new(track["path"].as_str().unwrap()), 4_000);
    }
    for tool in ["radio_recorder", "podcast_manager"] {
        let (ok, status) = mcp.call_tool(tool, json!({"action": "status", "output_format": "m4b"}));
        assert!(ok, "{tool}: {status}");
        assert_eq!(status["output_format"], "m4b", "{tool}: {status}");
        let (ok, _) = mcp.call_tool(
            tool,
            json!({"action": "status", "output_format": "invalid"}),
        );
        assert!(!ok, "{tool} accepted an invalid format");
        let (ok, status) = mcp.call_tool(tool, json!({"action": "status"}));
        assert!(ok, "{tool}: {status}");
        assert_eq!(status["output_format"], "m4b", "{tool}: {status}");
    }
    drop(mcp);
    let _ = fs::remove_dir_all(&dir);
}
