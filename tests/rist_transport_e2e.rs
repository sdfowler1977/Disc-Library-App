//! End-to-end integration tests for RIST (Reliable Internet Stream Transport)
//! across CLI (`--transport-rist`, `--streaming-outputs`), RPC/MCP (`--serve`),
//! settings registry (`rist.*`), streaming fan-out outputs (real H.264 + AAC
//! over encrypted Main Profile RIST), stream ingest (`rist://` MPEG-TS capture
//! with RTCP NACK packet loss recovery), and Operations widget contract.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine as _;
use disc_library::stream_ingest::{self, StreamIngestConfig};
use disc_library::transport_rist::{
    RistConfig, RistEncryption, RistLivePacket, RistProfile, RistReceiver, RistRole, RistSender,
    RTP_PT_MPEG_TS,
};
use serde_json::{json, Value};

struct Scratch(PathBuf);
static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &'static str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "disc-library-rist-e2e-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let d = self.0.join("data");
        fs::create_dir_all(&d).expect("create data dir");
        d
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.current_dir(data);
    for var in [
        "DISC_LIBRARY_DATA",
        "DISC_LIVE_HOME",
        "DISC_NODE_HOME",
        "DISC_CLIENT_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "HOME",
    ] {
        cmd.env_remove(var);
    }
    cmd.env("DISC_LIBRARY_DATA", data);
    cmd
}

fn seed_cpu_settings(data: &Path) {
    fs::create_dir_all(data).unwrap();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let out = command(data).args(args).output().expect("run disc-library");
    assert!(
        out.status.success(),
        "CLI failed for {args:?}: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI output not JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn post_mcp(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).unwrap();
    let mut length = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                length = v.trim().parse::<usize>().ok();
            }
        }
    }
    let mut bytes = vec![0u8; length.unwrap_or(0)];
    reader.read_exact(&mut bytes).unwrap();
    serde_json::from_slice(&bytes).expect("parse MCP JSON")
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = command(data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected serve banner: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key"))
            .expect("server.key")
            .trim()
            .to_string();
        Self { port, key, child }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let resp = post_mcp(
            self.port,
            &self.key,
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
        );
        assert!(resp.get("error").is_none(), "RPC error on {method}: {resp}");
        resp["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let res = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            res["isError"],
            json!(false),
            "{name} failed: {}",
            res["content"][0]["text"]
        );
        res["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let res = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            res["isError"],
            json!(true),
            "{name} unexpectedly succeeded for {arguments}: {res}"
        );
        res["content"][0]["text"].as_str().unwrap_or("").to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

static NEXT_E2E_PORT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(26000);

fn reserve_even_udp_port() -> u16 {
    let pid_offset = ((std::process::id() as u16).wrapping_mul(19) % 8000) & !1;
    for _ in 0..500u16 {
        let step = NEXT_E2E_PORT.fetch_add(2, Ordering::Relaxed);
        let even = 20000 + ((step.wrapping_add(pid_offset)) % 16000) & !1;
        if let Ok(a) = UdpSocket::bind(("127.0.0.1", even)) {
            if let Ok(b) = UdpSocket::bind(("127.0.0.1", even + 1)) {
                drop(b);
                drop(a);
                return even;
            }
        }
    }
    panic!("could not reserve even UDP port pair");
}

// ---------------------------------------------------------------------------
// 1. CLI --transport-rist (inspect, Simple live-send/receive, Main encrypted file)
// ---------------------------------------------------------------------------

#[test]
fn cli_transport_rist_runs_inspect_simple_live_and_main_encrypted_file_transfer() {
    let scratch = Scratch::new("cli");
    let data = scratch.data();
    let secret = "sk_rist_cli_never_leak_98765";

    // 1. Inspect URL with Main profile + encryption — passphrase must NEVER leak.
    let inspected = cli_json(
        &data,
        &[
            "--transport-rist",
            "inspect",
            &json!({
                "url": format!("rist://127.0.0.1:1968/broadcast?profile=main&buffer=150&encryption=aes256&secret={secret}&tunnel=ipv4_udp&nack=both")
            })
            .to_string(),
        ],
    );
    assert_eq!(inspected["protocol"], json!("rist"));
    assert_eq!(inspected["config"]["profile"], json!("main"));
    assert_eq!(inspected["config"]["encryption"], json!("aes256"));
    assert_eq!(inspected["config"]["passphrase_configured"], json!(true));
    assert_eq!(inspected["config"]["buffer_ms"], json!(150));
    assert_eq!(inspected["config"]["tunnel_mode"], json!("ipv4_udp"));
    assert_eq!(inspected["config"]["nack_mode"], json!("both"));
    assert!(!inspected.to_string().contains(secret));

    // 2. Simple profile live-send + live-receive between two real compiled CLI processes.
    let simple_port = reserve_even_udp_port();
    let simple_bind = format!("127.0.0.1:{simple_port}");
    let data_rx = data.clone();
    let bind_rx = simple_bind.clone();
    let rx_handle = thread::spawn(move || {
        cli_json(
            &data_rx,
            &[
                "--transport-rist",
                "live-receive",
                &json!({
                    "role": "listener",
                    "profile": "simple",
                    "bind": bind_rx,
                    "count": 2,
                    "buffer_ms": 40,
                    "timeout_ms": 15000
                })
                .to_string(),
            ],
        )
    });
    thread::sleep(Duration::from_millis(80));
    let payload_a = base64::engine::general_purpose::STANDARD.encode(b"simple-profile-keyframe");
    let payload_b = base64::engine::general_purpose::STANDARD.encode(b"simple-profile-audio");
    let tx_reply = cli_json(
        &data,
        &[
            "--transport-rist",
            "live-send",
            &json!({
                "role": "caller",
                "profile": "simple",
                "peer": simple_bind,
                "buffer_ms": 40,
                "timeout_ms": 15000,
                "packets": [
                    {"kind": 1, "pts_ms": 0, "payload_base64": payload_a},
                    {"kind": 3, "pts_ms": 33, "payload_base64": payload_b}
                ]
            })
            .to_string(),
        ],
    );
    let rx_reply = rx_handle.join().expect("simple live-receive thread");
    assert_eq!(tx_reply["count"], json!(2));
    assert_eq!(rx_reply["count"], json!(2));
    assert_eq!(rx_reply["packets"][0]["kind"], json!(1));
    assert_eq!(rx_reply["packets"][0]["payload_base64"], json!(payload_a));
    assert_eq!(rx_reply["packets"][1]["kind"], json!(3));
    assert_eq!(rx_reply["packets"][1]["payload_base64"], json!(payload_b));

    // 3. Main profile AES-256 encrypted file send + listen between two CLI processes.
    let main_port = reserve_even_udp_port();
    let main_addr = format!("127.0.0.1:{main_port}");
    let src_file = scratch.0.join("media_clip.ts");
    let dst_file = scratch.0.join("media_clip_received.ts");
    let raw_bytes: Vec<u8> = (0..64_000usize)
        .map(|i| if i % 188 == 0 { 0x47 } else { (i % 251) as u8 })
        .collect();
    fs::write(&src_file, &raw_bytes).unwrap();

    let data_listen = data.clone();
    let addr_listen = main_addr.clone();
    let dst_listen = dst_file.clone();
    let listen_handle = thread::spawn(move || {
        cli_json(
            &data_listen,
            &[
                "--transport-rist",
                "listen",
                &json!({
                    "role": "listener",
                    "profile": "main",
                    "bind": addr_listen,
                    "output": dst_listen,
                    "encryption": "aes256",
                    "passphrase": secret,
                    "pbkdf2_iterations": 64,
                    "buffer_ms": 50,
                    "timeout_ms": 15000
                })
                .to_string(),
            ],
        )
    });
    thread::sleep(Duration::from_millis(80));
    let send_reply = cli_json(
        &data,
        &[
            "--transport-rist",
            "send",
            &json!({
                "role": "caller",
                "profile": "main",
                "peer": main_addr,
                "source": src_file,
                "encryption": "aes256",
                "passphrase": secret,
                "pbkdf2_iterations": 64,
                "buffer_ms": 50,
                "timeout_ms": 15000
            })
            .to_string(),
        ],
    );
    let listen_reply = listen_handle.join().expect("main listen thread");
    assert_eq!(send_reply["bytes"], json!(raw_bytes.len()));
    assert_eq!(listen_reply["bytes"], json!(raw_bytes.len()));
    assert!(!send_reply.to_string().contains(secret));
    assert!(!listen_reply.to_string().contains(secret));
    assert_eq!(fs::read(&dst_file).unwrap(), raw_bytes);
}

// ---------------------------------------------------------------------------
// 2. Streaming Outputs Fan-Out over Real Encrypted Main Profile RIST
// ---------------------------------------------------------------------------

#[test]
fn streaming_outputs_publishes_real_encoded_h264_and_aac_over_encrypted_rist() {
    let scratch = Scratch::new("streaming-rist");
    let data = scratch.data();
    seed_cpu_settings(&data);
    let rist_secret = "sk_rist_fanout_secret_4411aa";

    let mut rx_cfg = RistConfig::default();
    rx_cfg.profile = RistProfile::Main;
    rx_cfg.encryption = RistEncryption::Aes256;
    rx_cfg.passphrase = rist_secret.to_string();
    rx_cfg.buffer_ms = 30;
    let mut receiver = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        rx_cfg,
    )
    .expect("open loopback RIST receiver");
    let port = receiver.local_addr().unwrap().port();

    let rx_thread = thread::spawn(move || {
        let mut live_packets = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            for (_id, _ts, msg) in receiver
                .receive_messages(Duration::from_millis(20))
                .unwrap()
            {
                if let Ok(pkt) = RistLivePacket::decode(&msg) {
                    live_packets.push(pkt);
                }
            }
            if receiver.peer_sent_bye() {
                break;
            }
        }
        (live_packets, receiver.stats())
    });

    // Add a RIST destination via `--streaming-outputs` CLI.
    let added = cli_json(
        &data,
        &[
            "--streaming-outputs",
            "add",
            &json!({
                "id": "rist_main",
                "name": "RIST Main Broadcast",
                "protocol": "rist",
                "url": format!("rist://127.0.0.1:{port}?profile=main&buffer=40&encryption=aes256"),
                "stream_key": rist_secret,
                "bitrate_kbps": 1500,
                "width": 160,
                "height": 120,
                "frame_rate": 30,
                "codec": "h264",
                "audio_tracks": 2
            })
            .to_string(),
        ],
    );
    assert_eq!(added["target"]["protocol"], json!("rist"));
    assert!(
        !added.to_string().contains(rist_secret),
        "stream_key must be redacted"
    );

    // Run real fan-out encoding 3 H.264 frames + 2 AAC-LC audio tracks onto the RIST wire!
    let fanout = cli_json(
        &data,
        &[
            "--streaming-outputs",
            "fanout",
            &json!({
                "targets": ["rist_main"],
                "frames": 3
            })
            .to_string(),
        ],
    );
    assert_eq!(fanout["published"], json!(3));
    assert!(fanout["refused"].as_array().unwrap().is_empty());
    assert_eq!(fanout["targets"][0]["codec"], json!("h264"));
    assert_eq!(fanout["targets"][0]["audio_tracks_transmitted"], json!(2));

    let (packets, stats) = rx_thread.join().expect("RIST receiver thread");
    assert!(
        !packets.is_empty(),
        "RIST receiver must receive real encoded packets"
    );
    let has_config = packets.iter().any(|p| p.kind == 0 && !p.payload.is_empty());
    let has_keyframe = packets
        .iter()
        .any(|p| p.kind == 1 && p.payload.starts_with(&[0, 0, 0, 1]));
    let has_primary_audio = packets.iter().any(|p| p.kind == 3 && !p.payload.is_empty());
    let has_aux_audio = packets
        .iter()
        .any(|p| p.kind == 0x81 && !p.payload.is_empty());
    assert!(
        has_config,
        "RIST receiver must receive H.264 decoder config"
    );
    assert!(
        has_keyframe,
        "RIST receiver must receive real H.264 Annex-B keyframe"
    );
    assert!(
        has_primary_audio,
        "RIST receiver must receive primary AAC audio track"
    );
    assert!(
        has_aux_audio,
        "RIST receiver must receive auxiliary AAC audio track 1"
    );
    assert_eq!(stats.auth_failures, 0);
}

// ---------------------------------------------------------------------------
// 3. Stream Ingest (`rist://...`) Captures Real MPEG-TS Over RIST With Loss Recovery
// ---------------------------------------------------------------------------

#[test]
fn stream_ingest_captures_mpegts_over_rist_with_rtcp_nack_recovery() {
    let scratch = Scratch::new("ingest-rist");
    let lib_root = scratch.0.join("library");
    fs::create_dir_all(&lib_root).unwrap();

    let port = reserve_even_udp_port();
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();

    let pass = "rist-ingest-mpegts-secret";
    let url = format!(
        "rist://127.0.0.1:{}?profile=main&buffer=100&encryption=aes128&secret={pass}",
        addr.port()
    );
    assert_eq!(
        stream_ingest::StreamProtocol::detect(&url).unwrap(),
        stream_ingest::StreamProtocol::Rist
    );

    let stop = Arc::new(AtomicBool::new(false));
    let stop_ingest = stop.clone();
    let lib_clone = lib_root.clone();
    let ingest_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_clone, "Broadcast Feed");
        cfg.timeout = Duration::from_secs(10);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&url, &cfg, &stop_ingest)
    });

    thread::sleep(Duration::from_millis(80));

    // Test-only UDP middlebox proxy drops the 4th and 5th MPEG-TS data packets on the real wire
    // (payload is 188 B MPEG-TS + 12 B RTP + 8 B VSF/UDP + 12 B GRE = 220 B, > keepalive/RTCP).
    let proxy_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    proxy_sock.set_nonblocking(true).unwrap();
    let proxy_addr = proxy_sock.local_addr().unwrap();
    let proxy_stop = Arc::new(AtomicBool::new(false));
    let proxy_stop_bg = proxy_stop.clone();
    let proxy_thread = thread::spawn(move || {
        let mut drops = std::collections::BTreeSet::from([4usize, 5usize]);
        let mut client = None;
        let mut data_seen = 0usize;
        let mut buf = [0u8; 65_535];
        while !proxy_stop_bg.load(Ordering::Relaxed) {
            let mut active = false;
            while let Ok((n, from)) = proxy_sock.recv_from(&mut buf) {
                active = true;
                if from == addr {
                    if let Some(c) = client {
                        let _ = proxy_sock.send_to(&buf[..n], c);
                    }
                } else {
                    client = Some(from);
                    let drop_it = if n >= 200 {
                        data_seen += 1;
                        drops.remove(&data_seen)
                    } else {
                        false
                    };
                    if !drop_it {
                        let _ = proxy_sock.send_to(&buf[..n], addr);
                    }
                }
            }
            if !active {
                thread::sleep(Duration::from_millis(1));
            }
        }
    });

    // Stream 12 real 188-byte unscrambled MPEG-TS packets with 2 dropped on the real wire.
    let mut tx_cfg = RistConfig::default();
    tx_cfg.profile = RistProfile::Main;
    tx_cfg.encryption = RistEncryption::Aes128;
    tx_cfg.passphrase = pass.to_string();
    tx_cfg.buffer_ms = 100;
    tx_cfg.nack_interval_ms = 15;
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(proxy_addr),
        tx_cfg,
    )
    .unwrap();

    let mut expected_ts = Vec::new();
    for i in 1..=12u8 {
        let mut ts = vec![0xFFu8; 188];
        ts[0] = 0x47; // MPEG-TS sync byte
        ts[1] = 0x40; // PUSI=1, PID=0x0010
        ts[2] = 0x10;
        ts[3] = 0x10 | (i & 0x0F); // unscrambled (TSC=00), payload only, continuity counter
        ts[4] = i;
        expected_ts.extend_from_slice(&ts);
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == 12, &ts)
            .unwrap();
        thread::sleep(Duration::from_millis(12));
        sender.pump().unwrap();
    }
    sender.drain(Duration::from_millis(300)).unwrap();

    let summary = ingest_handle
        .join()
        .expect("ingest thread")
        .expect("RIST stream ingest succeeded");
    proxy_stop.store(true, Ordering::Relaxed);
    let _ = proxy_thread.join();
    assert_eq!(summary.protocol, stream_ingest::StreamProtocol::Rist);
    assert_eq!(summary.output_files.len(), 1);
    let captured = fs::read(&summary.output_files[0]).expect("read captured .ts");
    assert_eq!(
        captured, expected_ts,
        "RIST stream ingest must recover dropped MPEG-TS packets in exact order"
    );
    assert!(sender.stats().retransmitted_packets >= 2);
}

fn build_mpegts_packet(index: u8) -> Vec<u8> {
    let mut ts = vec![0xFFu8; 188];
    ts[0] = 0x47; // MPEG-TS sync byte
    ts[1] = 0x40; // PUSI=1, PID=0x0010
    ts[2] = 0x10;
    ts[3] = 0x10 | (index & 0x0F); // unscrambled (TSC=00), payload only, continuity counter
    ts[4] = index;
    ts
}

fn wait_for_main_listener(sender: &mut RistSender, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        let _ = sender.send_keepalive();
        let _ = sender.pump();
        if sender.stats().keepalives_received > 0 || sender.stats().rtcp_received > 0 {
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out waiting for RIST Main Profile listener handshake");
}

#[test]
fn stream_ingest_rist_errors_without_publishing_empty_output_when_no_media_arrives() {
    let scratch = Scratch::new("ingest-rist-empty");
    let lib_root = scratch.0.join("library");
    fs::create_dir_all(&lib_root).unwrap();

    // 1. Timeout with no sender must return a scoped error and publish no output file.
    let timeout_port = reserve_even_udp_port();
    let timeout_url = format!("rist://127.0.0.1:{timeout_port}?profile=main&buffer=40");
    let expected_silent = stream_ingest::plan_organized_output(&lib_root, "Silent Feed", 0, "ts");
    let mut timeout_cfg = StreamIngestConfig::new(lib_root.clone(), "Silent Feed");
    timeout_cfg.timeout = Duration::from_millis(120);
    timeout_cfg.episode_auto_split = false;
    let stop = AtomicBool::new(false);
    let err = stream_ingest::capture_stream(&timeout_url, &timeout_cfg, &stop)
        .expect_err("silent RIST ingest must return an error instead of publishing empty output");
    assert!(
        err.contains("without receiving media"),
        "unexpected timeout error: {err}"
    );
    assert!(
        !expected_silent.exists(),
        "empty RIST output must not be published on timeout: {}",
        expected_silent.display()
    );

    // 2. Stopping before any media arrives must return a scoped error and publish no output file.
    let stop_port = reserve_even_udp_port();
    let stop_url = format!("rist://127.0.0.1:{stop_port}?profile=simple&buffer=40");
    let expected_stopped = stream_ingest::plan_organized_output(&lib_root, "Stopped Feed", 0, "ts");
    let mut stop_cfg = StreamIngestConfig::new(lib_root.clone(), "Stopped Feed");
    stop_cfg.timeout = Duration::from_secs(2);
    stop_cfg.episode_auto_split = false;
    let pre_stopped = AtomicBool::new(true);
    let stop_err = stream_ingest::capture_stream(&stop_url, &stop_cfg, &pre_stopped)
        .expect_err("stopped RIST ingest with no media must return an error");
    assert!(
        stop_err.contains("before receiving media"),
        "unexpected stop error: {stop_err}"
    );
    assert!(
        !expected_stopped.exists(),
        "empty RIST output must not be published when stopped before media: {}",
        expected_stopped.display()
    );

    // 3. Peer sending RTCP BYE without transmitting media must error without publishing empty output.
    let bye_port = reserve_even_udp_port();
    let bye_addr: std::net::SocketAddr = format!("127.0.0.1:{bye_port}").parse().unwrap();
    let bye_url = format!("rist://127.0.0.1:{bye_port}?profile=main&buffer=40");
    let expected_bye = stream_ingest::plan_organized_output(&lib_root, "Bye Only Feed", 0, "ts");
    let lib_bye = lib_root.clone();
    let bye_stop = Arc::new(AtomicBool::new(false));
    let bye_stop_bg = bye_stop.clone();
    let bye_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_bye, "Bye Only Feed");
        cfg.timeout = Duration::from_secs(5);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&bye_url, &cfg, &bye_stop_bg)
    });
    let mut bye_tx_cfg = RistConfig::default();
    bye_tx_cfg.profile = RistProfile::Main;
    bye_tx_cfg.buffer_ms = 40;
    let mut bye_sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(bye_addr),
        bye_tx_cfg,
    )
    .unwrap();
    wait_for_main_listener(&mut bye_sender, Duration::from_secs(2));
    // Even an empty-payload RTP packet followed by RTCP BYE must not publish an empty file.
    bye_sender
        .send_rtp_payload(RTP_PT_MPEG_TS, 3_000, false, &[])
        .unwrap();
    bye_sender.drain(Duration::from_millis(20)).unwrap();
    let bye_err = bye_handle
        .join()
        .expect("bye ingest thread")
        .expect_err("BYE-only RIST ingest must return an error");
    assert!(
        bye_err.contains("RTCP BYE") && bye_err.contains("without receiving media"),
        "unexpected BYE-only error: {bye_err}"
    );
    assert!(
        !expected_bye.exists(),
        "empty RIST output must not be published on BYE without media: {}",
        expected_bye.display()
    );

    // 4. Mismatched PSK passphrase (authentication failures, zero media) must error, redact secrets,
    //    and publish no output file.
    let auth_port = reserve_even_udp_port();
    let auth_addr: std::net::SocketAddr = format!("127.0.0.1:{auth_port}").parse().unwrap();
    let rx_secret = "rist-rx-secret-never-leak";
    let tx_secret = "rist-wrong-tx-secret-never-leak";
    let auth_url = format!(
        "rist://127.0.0.1:{auth_port}?profile=main&buffer=40&encryption=aes128&secret={rx_secret}"
    );
    let expected_auth = stream_ingest::plan_organized_output(&lib_root, "Auth Fail Feed", 0, "ts");
    let lib_auth = lib_root.clone();
    let auth_stop = Arc::new(AtomicBool::new(false));
    let auth_stop_bg = auth_stop.clone();
    let auth_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_auth, "Auth Fail Feed");
        cfg.timeout = Duration::from_millis(500);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&auth_url, &cfg, &auth_stop_bg)
    });
    let mut bad_tx_cfg = RistConfig::default();
    bad_tx_cfg.profile = RistProfile::Main;
    bad_tx_cfg.encryption = RistEncryption::Aes128;
    bad_tx_cfg.passphrase = tx_secret.to_string();
    bad_tx_cfg.buffer_ms = 40;
    let mut bad_sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(auth_addr),
        bad_tx_cfg,
    )
    .unwrap();
    for i in 1..=10u8 {
        let ts_pkt = build_mpegts_packet(i);
        bad_sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == 10, &ts_pkt)
            .unwrap();
        thread::sleep(Duration::from_millis(30));
    }
    let auth_err = auth_handle
        .join()
        .expect("auth-fail ingest thread")
        .expect_err("wrong-passphrase RIST ingest must return an error");
    assert!(
        auth_err.contains("authentication/decryption failure"),
        "unexpected auth-failure error: {auth_err}"
    );
    assert!(
        !auth_err.contains(rx_secret) && !auth_err.contains(tx_secret),
        "auth-failure error must never leak secrets: {auth_err}"
    );
    assert!(
        !expected_auth.exists(),
        "empty RIST output must not be published on auth failure: {}",
        expected_auth.display()
    );

    // 5. Scoped failure isolation: retrying the same title ("Silent Feed") once media actually
    //    streams must succeed cleanly because the failed attempt did not leave an empty file behind.
    let retry_port = reserve_even_udp_port();
    let retry_addr: std::net::SocketAddr = format!("127.0.0.1:{retry_port}").parse().unwrap();
    let retry_url = format!("rist://127.0.0.1:{retry_port}?profile=main&buffer=40");
    let lib_retry = lib_root.clone();
    let retry_stop = Arc::new(AtomicBool::new(false));
    let retry_stop_bg = retry_stop.clone();
    let retry_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_retry, "Silent Feed");
        cfg.timeout = Duration::from_secs(5);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&retry_url, &cfg, &retry_stop_bg)
    });
    let mut retry_tx_cfg = RistConfig::default();
    retry_tx_cfg.profile = RistProfile::Main;
    retry_tx_cfg.buffer_ms = 40;
    let mut retry_sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(retry_addr),
        retry_tx_cfg,
    )
    .unwrap();
    wait_for_main_listener(&mut retry_sender, Duration::from_secs(2));
    let mut expected_retry_bytes = Vec::new();
    for i in 1..=4u8 {
        let ts = build_mpegts_packet(i);
        expected_retry_bytes.extend_from_slice(&ts);
        retry_sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, i == 4, &ts)
            .unwrap();
        thread::sleep(Duration::from_millis(8));
    }
    retry_sender.drain(Duration::from_millis(120)).unwrap();
    let summary = retry_handle
        .join()
        .expect("retry ingest thread")
        .expect("retry after empty ingest failure must succeed");
    assert_eq!(summary.protocol, stream_ingest::StreamProtocol::Rist);
    assert_eq!(summary.output_files, vec![expected_silent.clone()]);
    assert_eq!(summary.segments_captured, 4);
    assert_eq!(summary.bytes_written, expected_retry_bytes.len() as u64);
    assert_eq!(fs::read(&expected_silent).unwrap(), expected_retry_bytes);
}

#[test]
fn stream_ingest_rist_preserves_partial_capture_containing_media() {
    let scratch = Scratch::new("ingest-rist-partial");
    let lib_root = scratch.0.join("library");
    fs::create_dir_all(&lib_root).unwrap();

    // 1. Mid-stream stop before peer sends RTCP BYE must preserve all received media.
    let stop_port = reserve_even_udp_port();
    let stop_addr: std::net::SocketAddr = format!("127.0.0.1:{stop_port}").parse().unwrap();
    let stop_url = format!("rist://127.0.0.1:{stop_port}?profile=main&buffer=80");
    let lib_stop = lib_root.clone();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_bg = stop_flag.clone();
    let stop_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_stop, "Partial Stop Feed");
        cfg.timeout = Duration::from_secs(5);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&stop_url, &cfg, &stop_bg)
    });
    let mut tx_cfg = RistConfig::default();
    tx_cfg.profile = RistProfile::Main;
    tx_cfg.buffer_ms = 80;
    let mut sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(stop_addr),
        tx_cfg,
    )
    .unwrap();
    wait_for_main_listener(&mut sender, Duration::from_secs(2));
    let mut expected_partial = Vec::new();
    for i in 1..=4u8 {
        let ts = build_mpegts_packet(i);
        expected_partial.extend_from_slice(&ts);
        sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, false, &ts)
            .unwrap();
        thread::sleep(Duration::from_millis(8));
    }
    // Wait briefly so packets enter the receiver, then stop without sending RTCP BYE.
    thread::sleep(Duration::from_millis(120));
    stop_flag.store(true, Ordering::Relaxed);
    let summary = stop_handle
        .join()
        .expect("partial stop ingest thread")
        .expect("partial RIST capture stopped mid-stream must be preserved");
    assert_eq!(summary.protocol, stream_ingest::StreamProtocol::Rist);
    assert_eq!(summary.output_files.len(), 1);
    assert_eq!(summary.segments_captured, 4);
    assert_eq!(summary.bytes_written, expected_partial.len() as u64);
    assert_eq!(
        fs::read(&summary.output_files[0]).unwrap(),
        expected_partial
    );

    // 2. Timeout expiring while partial media is still buffered in the jitter buffer (no BYE)
    //    must flush and preserve the received media rather than discarding it.
    let buf_port = reserve_even_udp_port();
    let buf_addr: std::net::SocketAddr = format!("127.0.0.1:{buf_port}").parse().unwrap();
    let buf_url = format!("rist://127.0.0.1:{buf_port}?profile=main&buffer=1200");
    let lib_buf = lib_root.clone();
    let buf_stop = Arc::new(AtomicBool::new(false));
    let buf_stop_bg = buf_stop.clone();
    let buf_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_buf, "Partial Buffered Timeout Feed");
        cfg.timeout = Duration::from_millis(500);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&buf_url, &cfg, &buf_stop_bg)
    });
    let mut buf_tx_cfg = RistConfig::default();
    buf_tx_cfg.profile = RistProfile::Main;
    buf_tx_cfg.buffer_ms = 1200;
    let mut buf_sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(buf_addr),
        buf_tx_cfg,
    )
    .unwrap();
    wait_for_main_listener(&mut buf_sender, Duration::from_millis(400));
    let mut expected_buffered = Vec::new();
    for i in 1..=3u8 {
        let ts = build_mpegts_packet(i + 10);
        expected_buffered.extend_from_slice(&ts);
        buf_sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, false, &ts)
            .unwrap();
        thread::sleep(Duration::from_millis(5));
    }
    let buffered_summary = buf_handle
        .join()
        .expect("partial buffered timeout ingest thread")
        .expect("partial RIST capture buffered at timeout must be flushed and preserved");
    assert_eq!(
        buffered_summary.protocol,
        stream_ingest::StreamProtocol::Rist
    );
    assert_eq!(buffered_summary.output_files.len(), 1);
    assert_eq!(buffered_summary.segments_captured, 3);
    assert_eq!(
        buffered_summary.bytes_written,
        expected_buffered.len() as u64
    );
    assert_eq!(
        fs::read(&buffered_summary.output_files[0]).unwrap(),
        expected_buffered
    );

    // 3. Main Profile peer disconnect (`D=1`) after partial media (no RTCP BYE) must flush
    //    and preserve the partial capture promptly.
    let disc_port = reserve_even_udp_port();
    let disc_addr: std::net::SocketAddr = format!("127.0.0.1:{disc_port}").parse().unwrap();
    let disc_url = format!("rist://127.0.0.1:{disc_port}?profile=main&buffer=80");
    let lib_disc = lib_root.clone();
    let disc_stop = Arc::new(AtomicBool::new(false));
    let disc_stop_bg = disc_stop.clone();
    let disc_handle = thread::spawn(move || {
        let mut cfg = StreamIngestConfig::new(lib_disc, "Partial Disconnect Feed");
        cfg.timeout = Duration::from_secs(5);
        cfg.episode_auto_split = false;
        stream_ingest::capture_stream(&disc_url, &cfg, &disc_stop_bg)
    });
    let mut disc_tx_cfg = RistConfig::default();
    disc_tx_cfg.profile = RistProfile::Main;
    disc_tx_cfg.buffer_ms = 80;
    let mut disc_sender = RistSender::open(
        RistRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(disc_addr),
        disc_tx_cfg,
    )
    .unwrap();
    wait_for_main_listener(&mut disc_sender, Duration::from_secs(2));
    let mut expected_disc = Vec::new();
    for i in 1..=3u8 {
        let ts = build_mpegts_packet(i + 20);
        expected_disc.extend_from_slice(&ts);
        disc_sender
            .send_rtp_payload(RTP_PT_MPEG_TS, u32::from(i) * 3_000, false, &ts)
            .unwrap();
        thread::sleep(Duration::from_millis(8));
    }
    let _ = disc_sender.send_disconnect();
    let disc_summary = disc_handle
        .join()
        .expect("partial disconnect ingest thread")
        .expect("partial RIST capture ending with disconnect must be preserved");
    assert_eq!(disc_summary.protocol, stream_ingest::StreamProtocol::Rist);
    assert_eq!(disc_summary.output_files.len(), 1);
    assert_eq!(disc_summary.segments_captured, 3);
    assert_eq!(disc_summary.bytes_written, expected_disc.len() as u64);
    assert_eq!(
        fs::read(&disc_summary.output_files[0]).unwrap(),
        expected_disc
    );
}

// ---------------------------------------------------------------------------
// 4. RPC / MCP (`--serve`), Settings (`rist.*`), and Operations Widget Contract
// ---------------------------------------------------------------------------

#[test]
fn serve_mcp_exposes_transport_rist_settings_streaming_outputs_and_source_switch() {
    let scratch = Scratch::new("mcp");
    let data = scratch.data();
    seed_cpu_settings(&data);
    let srv = Server::start(&data);

    // 1. Verify MCP tools/list exposes transport_rist + rist protocol in streaming_outputs.
    let tools_list = srv.rpc("tools/list", json!({}));
    let tools = tools_list["tools"].as_array().expect("tools array");
    let rist_tool = tools
        .iter()
        .find(|t| t["name"] == "transport_rist")
        .expect("transport_rist registered in MCP tools/list");
    let rist_props = &rist_tool["inputSchema"]["properties"];
    assert_eq!(rist_props["passphrase"]["writeOnly"], json!(true));
    assert_eq!(rist_props["rtcp_interval_ms"]["minimum"], json!(1));
    assert_eq!(rist_props["rtcp_interval_ms"]["maximum"], json!(100));
    assert_eq!(rist_props["keepalive_ms"]["minimum"], json!(1000));
    assert_eq!(rist_props["keepalive_ms"]["maximum"], json!(10000));
    assert_eq!(rist_props["keepalive_startup_burst"]["minimum"], json!(3));
    assert_eq!(rist_props["keepalive_startup_burst"]["maximum"], json!(10));
    assert_eq!(rist_props["drain_ms"]["minimum"], json!(0));
    assert!(
        rist_props["drain_ms"].get("maximum").is_none(),
        "drain_ms must have no artificial upper cap in MCP schema"
    );
    let so_tool = tools
        .iter()
        .find(|t| t["name"] == "streaming_outputs")
        .expect("streaming_outputs in tools/list");
    let protocols = so_tool["inputSchema"]["properties"]["protocol"]["enum"]
        .as_array()
        .unwrap();
    assert!(
        protocols.contains(&json!("rist")),
        "streaming_outputs MCP schema must accept rist protocol: {protocols:?}"
    );

    // 2. Runtime-configure rist.* settings via MCP settings_set (including uncapped values).
    let default_rtcp = srv.call("settings_get", json!({"key": "rist.rtcp_interval_ms"}));
    assert_eq!(default_rtcp["value"], json!(50));
    srv.call(
        "settings_set",
        json!({"key": "rist.profile", "value": "main"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.buffer_ms", "value": 350}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.encryption", "value": "aes128"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.tunnel_mode", "value": "ipv4_udp"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.tunnel_src_ip", "value": "192.0.2.10"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.tunnel_dst_ip", "value": "198.51.100.20"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.keepalive_startup_burst", "value": 4}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.keepalive_startup_interval_ms", "value": 75}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.peer_idle_timeout_ms", "value": 45000}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.reassembly_max_bytes", "value": 4194304}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.reassembly_timeout_ms", "value": 3000}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.drain_ms", "value": 3500}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.nack_mode", "value": "both"}),
    );
    srv.call(
        "settings_set",
        json!({"key": "rist.bandwidth_kbps", "value": 250000}),
    );
    srv.call(
        "settings_set",
        json!({"key": "stream.protocol", "value": "rist"}),
    );

    // Nonconformant TR-06-1 / TR-06-2 timing & startup burst values are refused in settings_set
    // and in transport_rist RPC calls, while valid boundary values are accepted.
    let _ = srv.fails(
        "settings_set",
        json!({"key": "rist.rtcp_interval_ms", "value": 101}),
    );
    let _ = srv.fails(
        "settings_set",
        json!({"key": "rist.keepalive_ms", "value": 999}),
    );
    let _ = srv.fails(
        "settings_set",
        json!({"key": "rist.keepalive_ms", "value": 10001}),
    );
    let _ = srv.fails(
        "settings_set",
        json!({"key": "rist.keepalive_startup_burst", "value": 2}),
    );
    let _ = srv.fails(
        "settings_set",
        json!({"key": "rist.keepalive_startup_burst", "value": 11}),
    );
    let _ = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "rtcp_interval_ms": 101}),
    );
    let _ = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "keepalive_ms": 999}),
    );
    let _ = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "keepalive_ms": 10001}),
    );
    let _ = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "keepalive_startup_burst": 2}),
    );
    let _ = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "keepalive_startup_burst": 11}),
    );

    let got_buf = srv.call("settings_get", json!({"key": "rist.buffer_ms"}));
    assert_eq!(got_buf["value"], json!(350));
    let got_drain = srv.call("settings_get", json!({"key": "rist.drain_ms"}));
    assert_eq!(got_drain["value"], json!(3500));
    let got_proto = srv.call("settings_get", json!({"key": "stream.protocol"}));
    assert_eq!(got_proto["value"], json!("rist"));

    // 3. Call transport_rist inspect via MCP — inherits saved rist.* settings!
    let secret = "mcp-rist-secret-key-xyz";
    let inspected = srv.call(
        "transport_rist",
        json!({"action": "inspect", "passphrase": secret}),
    );
    assert_eq!(inspected["config"]["profile"], json!("main"));
    assert_eq!(inspected["config"]["buffer_ms"], json!(350));
    assert_eq!(inspected["config"]["encryption"], json!("aes128"));
    assert_eq!(inspected["config"]["tunnel_mode"], json!("ipv4_udp"));
    assert_eq!(inspected["config"]["tunnel_src_ip"], json!("192.0.2.10"));
    assert_eq!(inspected["config"]["tunnel_dst_ip"], json!("198.51.100.20"));
    assert_eq!(inspected["config"]["keepalive_startup_burst"], json!(4));
    assert_eq!(
        inspected["config"]["keepalive_startup_interval_ms"],
        json!(75)
    );
    assert_eq!(inspected["config"]["peer_idle_timeout_ms"], json!(45000));
    assert_eq!(inspected["config"]["reassembly_max_bytes"], json!(4194304));
    assert_eq!(inspected["config"]["reassembly_timeout_ms"], json!(3000));
    assert_eq!(inspected["config"]["drain_ms"], json!(3500));
    assert_eq!(inspected["config"]["effective_drain_ms"], json!(3500));
    assert_eq!(inspected["config"]["nack_mode"], json!("both"));
    assert_eq!(inspected["config"]["bandwidth_kbps"], json!(250000));
    assert!(!inspected.to_string().contains(secret));

    // When drain_ms is 0 (auto), a configured retry horizon above the old caps is preserved.
    let retry_inspected = srv.call(
        "transport_rist",
        json!({
            "action": "inspect",
            "passphrase": secret,
            "buffer_ms": 200,
            "nack_interval_ms": 500,
            "max_retransmits": 6,
            "drain_ms": 0
        }),
    );
    assert_eq!(retry_inspected["config"]["drain_ms"], json!(0));
    assert_eq!(retry_inspected["config"]["effective_drain_ms"], json!(3000));

    // 4. Scoped failure isolation: invalid URL redacts whole userinfo & secret, Simple + AES fails cleanly, server stays healthy!
    let url_secret = "mcp-url-secret-must-redact-999";
    let bad_url_err = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "url": format!("http://127.0.0.1:1968?secret={url_secret}")}),
    );
    assert!(
        !bad_url_err.contains(url_secret),
        "MCP invalid RIST URL error must redact secret: {bad_url_err}"
    );
    let userinfo_err = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "url": "rist://audit_operator:RIST_AUDIT_SECRET_543@127.0.0.1:1968"}),
    );
    assert!(
        !userinfo_err.contains("audit_operator") && !userinfo_err.contains("RIST_AUDIT_SECRET_543"),
        "MCP invalid RIST URL error must redact entire userinfo (username and password): {userinfo_err}"
    );
    let err = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "profile": "simple", "encryption": "aes256", "passphrase": "abc"}),
    );
    assert!(err.contains("Main profile"), "unexpected error: {err}");
    // Unknown field is rejected by strict MCP operation schema.
    let typo_err = srv.fails(
        "transport_rist",
        json!({"action": "inspect", "bogus_rist_field": 1}),
    );
    assert!(
        typo_err.contains("bogus_rist_field"),
        "unexpected typo error: {typo_err}"
    );

    // Truthful stats before any transport session has run: observations="none", quality_percent=null.
    let empty_stats = srv.call("transport_rist", json!({"action": "stats"}));
    assert_eq!(empty_stats["observations"], json!("none"));
    assert!(empty_stats["stats"]["quality_percent"].is_null());
    assert_eq!(empty_stats["stats"]["quality_status"], json!("unknown"));

    // Real live UDP probe via MCP against an encrypted Main Profile listener!
    let mut probe_rx_cfg = RistConfig::default();
    probe_rx_cfg.profile = RistProfile::Main;
    probe_rx_cfg.encryption = RistEncryption::Aes128;
    probe_rx_cfg.passphrase = secret.to_string();
    probe_rx_cfg.pbkdf2_iterations = 64;
    let mut probe_listener = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        probe_rx_cfg,
    )
    .unwrap();
    let probe_addr = probe_listener.local_addr().unwrap();
    let probe_stop = Arc::new(AtomicBool::new(false));
    let probe_stop_bg = probe_stop.clone();
    let probe_thread = thread::spawn(move || {
        while !probe_stop_bg.load(Ordering::Relaxed) {
            let _ = probe_listener.receive_rtp(Duration::from_millis(15));
        }
    });
    let probed = srv.call(
        "transport_rist",
        json!({
            "action": "probe",
            "profile": "main",
            "peer": probe_addr.to_string(),
            "encryption": "aes128",
            "passphrase": secret,
            "pbkdf2_iterations": 64,
            "timeout_ms": 2000
        }),
    );
    probe_stop.store(true, Ordering::Relaxed);
    probe_thread.join().unwrap();
    assert_eq!(
        probed["reachable"],
        json!(true),
        "MCP probe must reach live peer: {probed}"
    );
    assert!(probed["rtt_ms"].as_f64().is_some());
    assert!(!probed.to_string().contains(secret));

    // After the live probe, MCP stats reflects real measured session telemetry!
    let live_stats = srv.call("transport_rist", json!({"action": "stats"}));
    assert_eq!(live_stats["observations"], json!("measured"));
    assert!(live_stats["completed_sessions"].as_u64().unwrap_or(0) >= 1);

    // 5. Switch Studio scene source to a RIST capture input via MCP source_switch.
    let switched = srv.call(
        "source_switch",
        json!({"kind": "rist", "id": "rist://127.0.0.1:1968?profile=main", "layer": "RIST_Feed"}),
    );
    let rist_layer = switched["layers"]
        .as_array()
        .expect("layers array")
        .iter()
        .find(|l| l["name"] == "RIST_Feed")
        .expect("RIST_Feed layer added");
    assert_eq!(rist_layer["kind"], json!("rist"));
    assert_eq!(
        rist_layer["source"],
        json!("rist://127.0.0.1:1968?profile=main")
    );

    // 6. Verify operations widget declaration includes transport_rist, rist choices, and valid canonical digest.
    let ops_src = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(ops_src).expect("parse operations dzv3");
    {
        use sha2::{Digest, Sha256};
        let declared = ops["content_digest"].as_str().expect("content_digest");
        let mut body = ops.clone();
        body.as_object_mut().unwrap().remove("content_digest");
        let canon = serde_json::to_string(&body).unwrap();
        let computed = format!(
            "sha256:{}",
            Sha256::digest(canon.as_bytes())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        assert_eq!(
            declared, computed,
            "operations.dzv3 content_digest mismatch"
        );
    }
    assert!(ops["controls"]["transport_rist"].is_object());
    assert!(ops["controls"]["transport_rist"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f.as_str() == Some("drain_ms:uint")));
    assert!(
        ops["controls"]["premiere_ingest"].is_object(),
        "merged operations widget must preserve master premiere_ingest control alongside transport_rist"
    );
    assert!(ops["controls"]["per_app_audio"].is_object());
    assert!(ops["controls"]["streaming_outputs"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f
            .as_str()
            .is_some_and(|s| s.starts_with("protocol:choice:") && s.contains("rist"))));
    assert!(ops["controls"]["source_switch"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f
            .as_str()
            .is_some_and(|s| s.starts_with("kind:choice:") && s.contains("rist"))));
}
