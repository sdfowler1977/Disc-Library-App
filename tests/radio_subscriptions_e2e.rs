//! End-to-end verification of the Internet Radio & Podcast operation
//! (`--radio-podcast` CLI and `--serve` MCP) over real loopback HTTP servers.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = std::env::temp_dir().join(format!(
            "radio-podcast-e2e-{label}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = [""; 16];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd.current_dir(&self.0);
        cmd
    }

    fn radio(&self, req: Value) -> Value {
        let out = self
            .command()
            .args(["--radio-podcast", &req.to_string()])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(
            out.status.success(),
            "disc-library --radio-podcast failed: {}{stdout}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("Invalid JSON ({e}): {stdout}"))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Rpc {
    server: Child,
    addr: String,
    key: String,
}

impl Drop for Rpc {
    fn drop(&mut self) {
        let _ = self.server.kill();
        let _ = self.server.wait();
    }
}

impl Rpc {
    fn start(scratch: &Scratch) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let server = scratch
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut rpc = Self {
            server,
            addr: format!("127.0.0.1:{port}"),
            key: String::new(),
        };
        let mut reader = BufReader::new(rpc.server.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line.trim(), format!("http://{}/mcp", rpc.addr));
        rpc.key = fs::read_to_string(scratch.path("server.key")).unwrap();
        rpc
    }

    fn call(&self, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let envelope: Value = serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }
}

fn build_icy_wire_payload(metaint: usize, tracks: &[(&str, &[u8])]) -> Vec<u8> {
    let mut raw_audio = Vec::new();
    let mut meta_schedule: Vec<(usize, String)> = Vec::new();
    for (title, data) in tracks {
        meta_schedule.push((raw_audio.len(), format!("StreamTitle='{title}';")));
        raw_audio.extend_from_slice(data);
    }
    let mut wire = Vec::new();
    let mut pos = 0usize;
    let mut next_meta_idx = 0usize;
    while pos < raw_audio.len() {
        let end = (pos + metaint).min(raw_audio.len());
        wire.extend_from_slice(&raw_audio[pos..end]);
        pos = end;
        if pos % metaint == 0 {
            if next_meta_idx < meta_schedule.len() && meta_schedule[next_meta_idx].0 < pos {
                let mut m = meta_schedule[next_meta_idx].1.as_bytes().to_vec();
                next_meta_idx += 1;
                let blocks = m.len().div_ceil(16);
                m.resize(blocks * 16, 0);
                wire.push(blocks as u8);
                wire.extend_from_slice(&m);
            } else {
                wire.push(0u8);
            }
        }
    }
    wire
}

fn start_icy_loopback_server(
    metaint: usize,
    wire_body: Vec<u8>,
    max_requests: usize,
) -> (String, std::thread::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut served = 0usize;
        while served < max_requests && std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut req_buf = [0u8; 4096];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req_text = String::from_utf8_lossy(&req_buf[..n]);
                    assert!(
                        req_text.to_ascii_lowercase().contains("icy-metadata: 1"),
                        "client must request Icy-MetaData: 1, got {req_text}"
                    );
                    let hdr = format!(
                        "ICY 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Jazz Loopback FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\n\r\n"
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&wire_body);
                    let _ = stream.flush();
                    served += 1;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
        served
    });
    (format!("http://{addr}/live.mp3"), handle)
}

fn synth_wav_bytes(sample_rate: u32, frames: usize, freq_hz: f32) -> Vec<u8> {
    let data_bytes = (frames * 4) as u32;
    let mut raw = Vec::with_capacity(44 + data_bytes as usize);
    raw.extend_from_slice(b"RIFF");
    raw.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    raw.extend_from_slice(b"WAVEfmt ");
    raw.extend_from_slice(&16u32.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&2u16.to_le_bytes());
    raw.extend_from_slice(&sample_rate.to_le_bytes());
    raw.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(b"data");
    raw.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let s = (((i as f32 / sample_rate as f32) * freq_hz * std::f32::consts::TAU).sin()
            * 12_000.0) as i16;
        raw.extend_from_slice(&s.to_le_bytes());
        raw.extend_from_slice(&s.to_le_bytes());
    }
    raw
}

#[test]
fn radio_directory_icy_recording_track_split_tagging_wishlist_and_schedule_work_e2e() {
    let scratch = Scratch::new("radio-icy");

    // 1. Curated station discovery + search + playlist import (.m3u & .pls).
    let search = scratch.radio(json!({"action": "station_search", "genre": "jazz"}));
    assert!(search["count"].as_u64().unwrap() >= 2);

    let m3u_path = scratch.path("stations.m3u");
    fs::write(
        &m3u_path,
        "#EXTM3U\n#EXTINF:-1,Late Night Vinyl\nhttp://127.0.0.1:9999/vinyl.mp3\n",
    )
    .unwrap();
    let imported = scratch.radio(json!({
        "action": "playlist_import",
        "source": m3u_path,
        "genre": "vinyl"
    }));
    assert_eq!(imported["imported_count"], 1);

    // 2. Start loopback Icecast server with 2 distinct ICY tracks (metaint = 64).
    let track1 = vec![0xFF, 0xFB, 0x90, 0x64].repeat(32); // 128 bytes
    let track2 = vec![0xFF, 0xFB, 0x90, 0x00].repeat(32); // 128 bytes
    let wire = build_icy_wire_payload(
        64,
        &[
            ("Miles Davis - So What", &track1),
            ("Bill Evans - Waltz for Debby", &track2),
        ],
    );
    let (stream_url, server_thread) = start_icy_loopback_server(64, wire, 2);

    let added = scratch.radio(json!({
        "action": "station_add",
        "id": "jazz-loopback",
        "name": "Jazz Loopback FM",
        "url": stream_url,
        "genre": "jazz",
        "bitrate_kbps": 192
    }));
    assert_eq!(added["station"]["id"], "jazz-loopback");

    // 3. Configure a Radio Wishlist matching artist "Bill Evans".
    let wl = scratch.radio(json!({
        "action": "wishlist_add",
        "name": "Bill Evans Favorites",
        "artist": "Bill Evans"
    }));
    assert_eq!(wl["wishlist_count"], 1);

    // 4. Record live ICY stream: must demux metadata, split 2 tracks, embed ID3 tags, and save wishlist match.
    let out_dir = scratch.path("recordings");
    let rec = scratch.radio(json!({
        "action": "record_station",
        "station_id": "jazz-loopback",
        "output_dir": out_dir,
        "max_seconds": 5,
        "write_tags": true
    }));
    assert_eq!(rec["station_name"], "Jazz Loopback FM");
    assert_eq!(rec["icy_metaint"], 64);
    assert_eq!(rec["split_mode"], "icy_metadata");
    assert_eq!(rec["track_count"], 2, "{rec}");
    let tracks = rec["tracks"].as_array().unwrap();
    assert_eq!(tracks[0]["artist"], "Miles Davis");
    assert_eq!(tracks[0]["title"], "So What");
    assert_eq!(tracks[1]["artist"], "Bill Evans");
    assert_eq!(tracks[1]["title"], "Waltz for Debby");
    for tr in tracks {
        let p = Path::new(tr["path"].as_str().unwrap());
        assert!(p.is_file());
        let bytes = fs::read(p).unwrap();
        assert!(
            bytes.starts_with(b"ID3"),
            "recorded MP3 track must carry ID3v2 tags"
        );
        assert_eq!(tr["sha256"].as_str().unwrap().len(), 64);
    }
    assert_eq!(rec["wishlist_match_count"], 1, "{rec}");
    let wl_path = Path::new(rec["wishlist_matches"][0]["saved_path"].as_str().unwrap());
    assert!(
        wl_path.is_file(),
        "wishlist match must be saved automatically"
    );

    // 5. Scheduled radio recording: add daily schedule and run schedule_due with execute=true.
    let sched_dir = scratch.path("scheduled-rec");
    let sched = scratch.radio(json!({
        "action": "schedule_add",
        "name": "Evening Jazz Hour",
        "station_id": "jazz-loopback",
        "start_unix": 1_700_000_000u64,
        "duration_seconds": 5,
        "recurrence": "daily",
        "output_dir": sched_dir
    }));
    assert_eq!(sched["schedule"]["recurrence"], "daily");

    let due = scratch.radio(json!({
        "action": "schedule_due",
        "now_unix": 1_700_000_100u64,
        "execute": true
    }));
    assert_eq!(due["due_count"], 1);
    assert_eq!(due["executions"][0]["status"], "completed", "{due}");
    assert_eq!(due["executions"][0]["recording"]["track_count"], 2);

    // Daily recurrence must have advanced next_run_unix by +86400s.
    let after_list = scratch.radio(json!({"action": "schedule_list"}));
    assert_eq!(after_list["schedules"][0]["run_count"], 1);
    assert_eq!(
        after_list["schedules"][0]["next_run_unix"],
        1_700_000_100u64 + 86_400
    );
    let _ = server_thread.join();

    // 6. R2 review archive on remove.
    let removed = scratch.radio(json!({"action": "wishlist_remove", "id": "bill-evans-favorites"}));
    assert!(Path::new(removed["archived_to"].as_str().unwrap()).is_file());
}

#[test]
fn podcast_rss_and_atom_subscriptions_auto_save_deduplicate_and_expose_mcp() {
    let scratch = Scratch::new("podcast-rss-atom");
    let wav_ep1 = synth_wav_bytes(48_000, 12_000, 440.0);
    let wav_ep2 = synth_wav_bytes(48_000, 12_000, 660.0);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let rss_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Signal Craft</title>
    <description>Pure audio engineering podcast</description>
    <language>en</language>
    <item>
      <title>Episode 1 - Lossless Tape</title>
      <guid>signal-ep-1</guid>
      <enclosure url="{base}/ep1.wav" type="audio/wav" length="{}"/>
    </item>
  </channel>
</rss>"#,
        wav_ep1.len()
    );
    let atom_xml = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Studio Dispatch</title>
  <entry>
    <id>atom-ep-2</id>
    <title>Episode 2 - Broadcast Audio</title>
    <link rel="enclosure" type="audio/wav" href="{base}/ep2.wav"/>
  </entry>
</feed>"#
    );

    let ep1_clone = wav_ep1.clone();
    let ep2_clone = wav_ep2.clone();
    let rss_clone = rss_xml.clone();
    let atom_clone = atom_xml.clone();
    listener.set_nonblocking(true).unwrap();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = stop.clone();
    let server = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !stop_srv.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut req_buf = [0u8; 4096];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&req_buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let (ct, body): (&str, &[u8]) = match path {
                        "/rss.xml" => ("application/rss+xml", rss_clone.as_bytes()),
                        "/atom.xml" => ("application/atom+xml", atom_clone.as_bytes()),
                        "/ep1.wav" => ("audio/wav", &ep1_clone),
                        "/ep2.wav" => ("audio/wav", &ep2_clone),
                        _ => ("text/plain", b"not found"),
                    };
                    let status = if body == b"not found" {
                        "404 Not Found"
                    } else {
                        "200 OK"
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // 1. Subscribe to RSS 2.0 feed with auto-save to FLAC.
    let pod_dir = scratch.path("podcasts-lib");
    let sub = scratch.radio(json!({
        "action": "podcast_subscribe",
        "url": format!("{base}/rss.xml"),
        "output_dir": pod_dir,
        "output_format": "flac",
        "auto_save": true
    }));
    assert_eq!(sub["podcast"]["title"], "Signal Craft");
    assert_eq!(sub["episode_count"], 1);

    // 2. Refresh auto-saves episode 1 as genuine verified FLAC in Podcasts/Signal Craft/.
    let first_ref = scratch.radio(json!({"action": "podcast_refresh"}));
    assert_eq!(first_ref["total_auto_saved"], 1, "{first_ref}");
    let saved = &first_ref["podcasts"][0]["auto_saved"][0];
    assert_eq!(saved["format"], "flac");
    assert_eq!(saved["sha256"].as_str().unwrap().len(), 64);
    let flac_path = Path::new(saved["path"].as_str().unwrap());
    assert!(flac_path.is_file());
    assert!(fs::read(flac_path).unwrap().starts_with(b"fLaC"));

    // 3. Second refresh deduplicates already-downloaded GUID cleanly.
    let second_ref = scratch.radio(json!({"action": "podcast_refresh"}));
    assert_eq!(second_ref["total_auto_saved"], 0);

    // 4. Verify live --serve MCP tool catalog & Atom 1.0 subscription + auto-save via MCP.
    let rpc = Rpc::start(&scratch);
    let tools = rpc.call("tools/list", json!({}));
    assert!(
        tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "radio_podcast"),
        "radio_podcast must be exposed in MCP tools/list"
    );
    let atom_sub = rpc.call(
        "tools/call",
        json!({
            "name": "radio_podcast",
            "arguments": {
                "action": "podcast_subscribe",
                "url": format!("{base}/atom.xml"),
                "output_dir": pod_dir,
                "auto_save": true
            }
        }),
    );
    assert_eq!(atom_sub["isError"], false, "{atom_sub}");
    assert_eq!(
        atom_sub["structuredContent"]["podcast"]["title"],
        "Studio Dispatch"
    );

    let atom_ref = rpc.call(
        "tools/call",
        json!({
            "name": "radio_podcast",
            "arguments": {
                "action": "podcast_refresh",
                "podcast_id": "studio-dispatch"
            }
        }),
    );
    assert_eq!(atom_ref["isError"], false, "{atom_ref}");
    assert_eq!(atom_ref["structuredContent"]["total_auto_saved"], 1);
    let ep2_path = Path::new(
        atom_ref["structuredContent"]["podcasts"][0]["auto_saved"][0]["path"]
            .as_str()
            .unwrap(),
    );
    assert!(ep2_path.is_file());
    assert!(fs::read(ep2_path).unwrap().starts_with(b"RIFF"));

    drop(rpc);
    stop.store(true, Ordering::Relaxed);
    let _ = server.join();
}
