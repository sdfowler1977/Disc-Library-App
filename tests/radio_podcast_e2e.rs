//! End-to-end tests for Internet Radio (Icecast/SHOUTcast ICY) capture,
//! wishlist recording plans, and RSS 2.0 / Atom podcast subscriptions.
//!
//! Uses real loopback `TcpListener` HTTP/ICY servers and drives the real
//! `disc-library` binary via both CLI (`--radio-podcast`) and `--serve` MCP RPC.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::audio_codecs::mpeg_audio::encode_mp3;
use disc_library::audio_codecs::PcmTrack;
use disc_library::audio_track_splitter::tags::parse_id3v2;
use serde_json::{json, Value};

static NEXT_WORK: AtomicUsize = AtomicUsize::new(1);

struct Work {
    dir: PathBuf,
}

impl Work {
    fn new(tag: &str) -> Self {
        let seq = NEXT_WORK.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("radio-podcast-e2e-{tag}-{}-{seq}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut settings = [""; 16];
        settings[9] = "true";
        let settings = format!("{}\nadv.serve_acp=true\nadv.serve_a2a=true", settings.join("\n"));
        fs::write(dir.join("settings"), settings).unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn cli(&self, payload: &Value) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(["--radio-podcast", &payload.to_string()])
            .output()
            .expect("run disc-library");
        assert!(
            out.status.success(),
            "radio_podcast failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("JSON receipt")
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn synth_mp3(freq_hz: f64, frames: usize) -> Vec<u8> {
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = ((2.0 * std::f64::consts::PI * freq_hz * i as f64 / 44_100.0).sin() * 0.4) as f32;
        samples.push(s);
        samples.push(s);
    }
    let track = PcmTrack::new(44_100, 2, samples);
    encode_mp3(&track, 128).expect("encode MP3 fixture")
}

fn icy_meta_block(title: &str) -> Vec<u8> {
    let raw = format!("StreamTitle='{title}';");
    let blocks = raw.len().div_ceil(16).max(1);
    let mut out = Vec::with_capacity(1 + blocks * 16);
    out.push(blocks as u8);
    out.extend_from_slice(raw.as_bytes());
    out.resize(1 + blocks * 16, 0);
    out
}

fn build_icy_payload(metaint: usize, tracks: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut audio_since_meta = 0usize;

    for (title, audio) in tracks {
        // Queue title announcement at the next metadata boundary.
        let mut pending_meta = Some(icy_meta_block(title));
        let mut pos = 0usize;
        while pos < audio.len() {
            let need = metaint - audio_since_meta;
            let take = need.min(audio.len() - pos);
            out.extend_from_slice(&audio[pos..pos + take]);
            pos += take;
            audio_since_meta += take;
            if audio_since_meta == metaint {
                if let Some(meta) = pending_meta.take() {
                    out.extend_from_slice(&meta);
                } else {
                    out.push(0);
                }
                audio_since_meta = 0;
            }
        }
    }
    if audio_since_meta > 0 {
        // Pad final chunk to metaint so the last StreamTitle is cleanly flushed.
        let pad = metaint - audio_since_meta;
        out.extend(std::iter::repeat_n(0u8, pad));
        out.push(0);
    }
    out
}

fn spawn_icy_station(
    station_name: &str,
    genre: &str,
    metaint: usize,
    payload: Vec<u8>,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let name = station_name.to_owned();
    let genre = genre.to_owned();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 2048];
            let _ = stream.read(&mut req_buf);
            let hdr = format!(
                "ICY 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {name}\r\nicy-genre: {genre}\r\nicy-br: 128\r\nicy-metaint: {metaint}\r\n\r\n"
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&payload);
            let _ = stream.flush();
        }
    });
    (format!("http://127.0.0.1:{port}/stream"), handle)
}

#[test]
fn captures_and_splits_live_icy_radio_tracks_with_tags_and_flac_transcode() {
    let work = Work::new("icy-capture");
    let song1 = synth_mp3(440.0, 22_050);
    let song2 = synth_mp3(660.0, 22_050);
    let metaint = 2048usize;
    let payload = build_icy_payload(
        metaint,
        &[
            ("Blue Horizon - Dawn Signal", &song1),
            ("Velvet Echo - Night Drive", &song2),
        ],
    );

    // 1. Source passthrough with ID3v2.4 metadata tagging.
    let (url1, h1) = spawn_icy_station("Studio FM", "Electronic", metaint, payload.clone());
    let out_dir = work.path("captured");
    let receipt = work.cli(&json!({
        "action": "capture_radio",
        "url": url1,
        "output_dir": out_dir,
        "output_format": "source",
        "write_tags": true,
        "max_tracks": 4,
        "max_duration_seconds": 5,
    }));
    h1.join().unwrap();

    let result = &receipt["result"];
    assert_eq!(result["station"], "Studio FM", "{receipt}");
    assert_eq!(result["icy_metaint"], metaint, "{receipt}");
    assert_eq!(result["tracks_written"], 2, "must split both ICY songs: {receipt}");

    let t0_path = PathBuf::from(result["tracks"][0]["path"].as_str().unwrap());
    let t1_path = PathBuf::from(result["tracks"][1]["path"].as_str().unwrap());
    assert!(t0_path.exists() && t1_path.exists());
    let t0_tags = parse_id3v2(&fs::read(&t0_path).unwrap()).expect("track 1 ID3v2 tags");
    assert_eq!(t0_tags.artist.as_deref(), Some("Blue Horizon"));
    assert_eq!(t0_tags.title.as_deref(), Some("Dawn Signal"));
    assert_eq!(t0_tags.album.as_deref(), Some("Studio FM"));

    // 2. Pure-Rust FLAC transcode from live ICY MP3 stream.
    let (url2, h2) = spawn_icy_station("Studio FM Lossless", "Electronic", metaint, payload);
    let flac_dir = work.path("captured-flac");
    let flac_receipt = work.cli(&json!({
        "action": "capture_radio",
        "url": url2,
        "output_dir": flac_dir,
        "output_format": "flac",
        "skip_duplicates": false,
        "write_tags": true,
        "max_tracks": 4,
        "max_duration_seconds": 5,
    }));
    h2.join().unwrap();
    assert_eq!(flac_receipt["result"]["tracks_written"], 2, "{flac_receipt}");
    let flac_path = PathBuf::from(flac_receipt["result"]["tracks"][0]["path"].as_str().unwrap());
    let flac_bytes = fs::read(&flac_path).unwrap();
    assert_eq!(&flac_bytes[..4], b"fLaC", "FLAC magic header must be valid");
}

#[test]
fn wishlist_recording_plan_runs_concurrent_multi_station_mass_capture() {
    let work = Work::new("plan-mass");
    let song_a = synth_mp3(440.0, 22_050);
    let song_b = synth_mp3(554.0, 22_050);
    let song_c = synth_mp3(660.0, 22_050);
    let metaint = 2048usize;

    let (u1, h1) = spawn_icy_station(
        "Station Alpha",
        "Synthwave",
        metaint,
        build_icy_payload(
            metaint,
            &[
                ("Target Artist - Starlight", &song_a),
                ("Other Band - Filler", &song_b),
            ],
        ),
    );
    let (u2, h2) = spawn_icy_station(
        "Station Beta",
        "Synthwave",
        metaint,
        build_icy_payload(
            metaint,
            &[
                ("Target Artist - Horizon", &song_c),
                ("Another Group - Skip Me", &song_b),
            ],
        ),
    );

    let out_dir = work.path("wishlist-out");
    let added = work.cli(&json!({
        "action": "plan_add",
        "name": "Target Artist Wishlist",
        "stations": [u1, u2],
        "artist_filter": "Target Artist",
        "genre_filter": "Synthwave",
        "output_dir": out_dir,
        "output_format": "source",
        "max_tracks": 4,
        "max_duration_seconds": 5,
    }));
    let plan_id = added["plan"]["id"].as_str().unwrap().to_owned();

    let listed = work.cli(&json!({"action": "plan_list"}));
    assert_eq!(listed["plans"].as_array().unwrap().len(), 1);

    let ran = work.cli(&json!({"action": "plan_run", "plan_id": plan_id}));
    h1.join().unwrap();
    h2.join().unwrap();
    assert_eq!(ran["stations_attempted"], 2, "{ran}");
    assert_eq!(
        ran["tracks_written"], 2,
        "wishlist filter must keep only the 2 matching Target Artist tracks across both stations: {ran}"
    );

    let removed = work.cli(&json!({"action": "plan_remove", "plan_id": plan_id}));
    assert_eq!(removed["removed"], true);
}

#[test]
fn subscribes_refreshes_and_downloads_rss_podcast_episodes_via_cli_and_rpc() {
    let work = Work::new("podcast");
    let ep1_mp3 = synth_mp3(440.0, 22_050);
    let ep2_mp3 = synth_mp3(523.25, 22_050);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let ep1_clone = ep1_mp3.clone();
    let ep2_clone = ep2_mp3.clone();
    let server_handle = thread::spawn(move || {
        // Serve 5 requests: subscribe feed, download ep1, refresh feed, download ep2, done.
        for _ in 0..4 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            let (ct, body): (&str, Vec<u8>) = if path == "/feed.xml" {
                let xml = format!(
                    r#"<?xml version="1.0" encoding="UTF-8"?>
                    <rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
                      <channel>
                        <title>Mastering Lab Podcast</title>
                        <itunes:author>Shawn Studio</itunes:author>
                        <description>Audio engineering deep dives</description>
                        <item>
                          <title>Episode 01 - Loudness Targets</title>
                          <guid>mastering-ep-01</guid>
                          <itunes:duration>15:00</itunes:duration>
                          <enclosure url="http://127.0.0.1:{port}/ep1.mp3" length="{}" type="audio/mpeg" />
                        </item>
                        <item>
                          <title>Episode 02 - Analog Tape Calibration</title>
                          <guid>mastering-ep-02</guid>
                          <itunes:duration>22:30</itunes:duration>
                          <enclosure url="http://127.0.0.1:{port}/ep2.mp3" length="{}" type="audio/mpeg" />
                        </item>
                      </channel>
                    </rss>"#,
                    ep1_clone.len(),
                    ep2_clone.len()
                );
                ("application/rss+xml", xml.into_bytes())
            } else if path == "/ep1.mp3" {
                ("audio/mpeg", ep1_clone.clone())
            } else if path == "/ep2.mp3" {
                ("audio/mpeg", ep2_clone.clone())
            } else {
                ("text/plain", b"not found".to_vec())
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        }
    });

    let out_dir = work.path("podcasts-out");
    let feed_url = format!("http://127.0.0.1:{port}/feed.xml");
    let sub = work.cli(&json!({
        "action": "podcast_subscribe",
        "feed_url": feed_url,
        "output_dir": out_dir,
    }));
    let sub_id = sub["subscription"]["id"].as_str().unwrap().to_owned();
    assert_eq!(sub["subscription"]["title"], "Mastering Lab Podcast");
    assert_eq!(sub["subscription"]["episode_count"], 2);

    // Download Episode 1 as FLAC (transcoded + tagged).
    let dl1 = work.cli(&json!({
        "action": "podcast_download",
        "subscription_id": sub_id,
        "guid": "mastering-ep-01",
        "output_format": "flac",
    }));
    assert_eq!(dl1["downloaded_count"], 1, "{dl1}");
    let ep1_file = PathBuf::from(dl1["downloads"][0]["path"].as_str().unwrap());
    assert_eq!(&fs::read(&ep1_file).unwrap()[..4], b"fLaC");

    // Re-requesting the same GUID without overwrite skips it cleanly (no duplicate download).
    let dup = work.cli(&json!({
        "action": "podcast_download",
        "subscription_id": sub_id,
        "guid": "mastering-ep-01",
    }));
    assert_eq!(dup["downloaded_count"], 0);
    assert_eq!(dup["skipped_count"], 1);

    // Refresh + download Episode 2 via `--serve` MCP RPC to prove served parity!
    let rpc_port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut child: Child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work.dir)
        .args(["--serve", &rpc_port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    for _ in 0..3 {
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
    }
    let key = fs::read_to_string(work.path("server.key")).unwrap().trim().to_owned();

    let call_mcp = |body: Value| -> Value {
        let mut s = TcpStream::connect(("127.0.0.1", rpc_port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let payload = body.to_string();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{rpc_port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).unwrap();
        let text = String::from_utf8_lossy(&resp);
        let idx = text.find("\r\n\r\n").map(|i| i + 4).unwrap_or(text.len());
        serde_json::from_str(text[idx..].trim()).unwrap()
    };

    let ref_reply = call_mcp(json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "radio_podcast", "arguments": {"action": "podcast_refresh", "subscription_id": sub_id}}
    }));
    assert_eq!(ref_reply["result"]["isError"], false, "{ref_reply}");

    let dl2_reply = call_mcp(json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "radio_podcast", "arguments": {"action": "podcast_download", "subscription_id": sub_id, "max_episodes": 1}}
    }));
    assert_eq!(dl2_reply["result"]["isError"], false, "{dl2_reply}");
    let dl2_text = dl2_reply["result"]["content"][0]["text"].as_str().unwrap();
    let dl2_json: Value = serde_json::from_str(dl2_text).unwrap();
    assert_eq!(dl2_json["downloaded_count"], 1, "{dl2_json}");
    assert_eq!(dl2_json["downloads"][0]["guid"], "mastering-ep-02");
    assert!(Path::new(dl2_json["downloads"][0]["path"].as_str().unwrap()).exists());

    let _ = child.kill();
    let _ = child.wait();
    server_handle.join().unwrap();

    let unsub = work.cli(&json!({"action": "podcast_unsubscribe", "subscription_id": sub_id}));
    assert_eq!(unsub["removed"], true);
}

#[test]
fn directory_wishlist_and_durable_scheduler_automate_radio_and_podcasts() {
    let work = Work::new("dir-wish-sched");

    // 1. Built-in curated directory search + genre listing + custom import (M3U + PLS).
    let genres = work.cli(&json!({"action": "directory_genres"}));
    assert!(
        genres["genres"].as_array().is_some_and(|g| g.len() >= 10),
        "built-in directory must offer broad genres: {genres}"
    );
    let search = work.cli(&json!({"action": "directory_search", "genre": "Jazz", "limit": 20}));
    assert!(
        search["total_matches"].as_u64().unwrap_or(0) >= 1,
        "built-in directory search must find Jazz stations: {search}"
    );

    let song1 = synth_mp3(440.0, 22_050);
    let song2 = synth_mp3(587.33, 22_050);
    let metaint = 2048usize;
    let payload = build_icy_payload(
        metaint,
        &[
            ("Nocturne Trio - Blue Velvet", &song1),
            ("Other Group - Skip", &song2),
        ],
    );
    let (station_url, h_wish) = spawn_icy_station("Midnight Jazz Lab", "Jazz", metaint, payload.clone());

    let m3u_file = work.path("stations.m3u");
    fs::write(
        &m3u_file,
        format!("#EXTM3U\n#EXTINF:-1 group-title=\"Jazz\",Midnight Jazz Lab\n{station_url}\n"),
    )
    .unwrap();
    let imported = work.cli(&json!({
        "action": "directory_import",
        "import_source": m3u_file,
    }));
    assert_eq!(imported["imported_count"], 1, "{imported}");
    let found = work.cli(&json!({"action": "directory_search", "query": "Midnight Jazz Lab"}));
    let station_id = found["stations"][0]["id"].as_str().unwrap().to_owned();

    // 2. Multi-rule wishlist matching via station_ids resolved from the directory.
    let wish_out = work.path("wishlist-matched");
    let wish = work.cli(&json!({
        "action": "wishlist_add",
        "name": "Nocturne Jazz Hunt",
        "artist_filters": ["Nocturne Trio"],
        "genre_filters": ["Jazz"],
        "station_ids": [station_id],
        "output_dir": wish_out,
        "output_format": "source",
        "max_tracks": 2,
        "max_duration_seconds": 5,
    }));
    let wishlist_id = wish["wishlist"]["id"].as_str().unwrap().to_owned();
    let wish_run = work.cli(&json!({"action": "wishlist_run", "wishlist_id": wishlist_id}));
    h_wish.join().unwrap();
    assert_eq!(wish_run["tracks_written"], 1, "{wish_run}");

    // 3. Durable timed radio plan + auto-refresh/auto-download podcast driven by scheduler_tick.
    let (sched_station_url, h_sched) =
        spawn_icy_station("Scheduled FM", "Ambient", metaint, payload);
    let sched_out = work.path("sched-radio");
    let now_unix = 1_800_000_000u64;
    let plan = work.cli(&json!({
        "action": "plan_add",
        "name": "Hourly Ambient Show",
        "stations": [sched_station_url],
        "output_dir": sched_out,
        "output_format": "source",
        "max_tracks": 2,
        "max_duration_seconds": 5,
        "cadence_seconds": 3600,
        "start_at_unix": now_unix - 10,
    }));
    assert_eq!(plan["plan"]["cadence_seconds"], 3600, "{plan}");

    // Local RSS + MP3 enclosure server for scheduled auto-refresh + auto-download.
    let ep_mp3 = synth_mp3(523.25, 22_050);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let ep_clone = ep_mp3.clone();
    let pod_server = thread::spawn(move || {
        for _ in 0..3 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut req_buf = [0u8; 4096];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            let (ct, body): (&str, Vec<u8>) = if path == "/auto-feed.xml" {
                let xml = format!(
                    r#"<?xml version="1.0" encoding="UTF-8"?>
                    <rss version="2.0"><channel>
                      <title>Scheduled Audio Journal</title>
                      <item>
                        <title>Issue 10</title>
                        <guid>journal-10</guid>
                        <enclosure url="http://127.0.0.1:{port}/issue10.mp3" length="{}" type="audio/mpeg" />
                      </item>
                    </channel></rss>"#,
                    ep_clone.len()
                );
                ("application/rss+xml", xml.into_bytes())
            } else {
                ("audio/mpeg", ep_clone.clone())
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        }
    });

    let pod_dir = work.path("auto-podcasts");
    let sub = work.cli(&json!({
        "action": "podcast_subscribe",
        "feed_url": format!("http://127.0.0.1:{port}/auto-feed.xml"),
        "output_dir": pod_dir,
        "auto_refresh": true,
        "refresh_interval_seconds": 60,
        "auto_download": true,
        "max_auto_episodes": 2,
    }));
    assert_eq!(sub["subscription"]["auto_refresh"], true, "{sub}");
    assert_eq!(sub["subscription"]["auto_download"], true, "{sub}");

    let tick = work.cli(&json!({
        "action": "scheduler_tick",
        "now_unix": now_unix + 120,
    }));
    h_sched.join().unwrap();
    pod_server.join().unwrap();
    assert_eq!(
        tick["plans_executed"].as_array().map(|a| a.len()),
        Some(1),
        "timed radio plan must execute on tick: {tick}"
    );
    assert_eq!(
        tick["podcasts_refreshed"].as_array().map(|a| a.len()),
        Some(1),
        "auto-refresh podcast must refresh on tick: {tick}"
    );
    assert_eq!(
        tick["podcast_downloads"].as_array().map(|a| a.len()),
        Some(1),
        "auto-download podcast must fetch new episode on tick: {tick}"
    );

    let status = work.cli(&json!({"action": "scheduler_status", "now_unix": now_unix + 121}));
    assert_eq!(
        status["plans"][0]["due_now"], false,
        "executed plan must advance next_run_unix: {status}"
    );
    assert_eq!(
        status["podcasts"][0]["due_now"], false,
        "refreshed podcast must advance next_refresh_unix: {status}"
    );
}

#[test]
fn bare_local_path_limit_scoped_failure_isolation_and_artifact_free_execution() {
    let work = Work::new("limits-isolation");

    // 1. Seed a valid directory entry first to prove later failures never corrupt state.
    let added = work.cli(&json!({
        "action": "directory_add",
        "name": "Clean Preservation FM",
        "url": "http://127.0.0.1:9/stream",
        "genre": "Classical",
    }));
    assert!(added["station"]["id"].as_str().is_some(), "{added}");

    // 2. Oversized bare local file passed as podcast feed must fail cleanly without OOM or state corruption.
    let oversized_feed = work.path("huge-feed.xml");
    let big_bytes = vec![b'x'; 256 * 1024];
    fs::write(&oversized_feed, &big_bytes).unwrap();
    let bad = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work.dir)
        .args([
            "--radio-podcast",
            &json!({
                "action": "podcast_subscribe",
                "feed_url": oversized_feed,
                "max_bytes": 4096,
            })
            .to_string(),
        ])
        .output()
        .expect("run oversized bare path");
    assert!(
        !bad.status.success(),
        "oversized bare local feed exceeding max_bytes must fail cleanly"
    );

    // 3. Scoped-failure isolation: immediately subsequent valid operation succeeds and state is intact.
    let check = work.cli(&json!({"action": "directory_search", "query": "Clean Preservation"}));
    assert_eq!(
        check["total_matches"], 1,
        "failed request must not corrupt existing persisted directory state: {check}"
    );

    // 4. Artifact-free ordinary execution: no leftover .tmp files in data dir.
    let stray: Vec<_> = fs::read_dir(&work.dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.ends_with(".tmp") || n.contains(".part")
        })
        .collect();
    assert!(stray.is_empty(), "ordinary execution must leave zero stray temp files: {stray:?}");
}
