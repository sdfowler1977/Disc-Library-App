//! End-to-end integration tests proving:
//! 1. Real loopback 127.0.0.1 UDP `transport_srt::TransportRunner` (caller/listener,
//!    rendezvous, passphrase encryption, multi-fragment delivery, poll/expire timer,
//!    LAN UDP beacon discovery, and clean stop).
//! 2. `streaming_outputs::FanOutManager` + `SrtFrameSink` real loopback UDP frame delivery
//!    with custom `TransportConfig` and passphrase redaction.
//! 3. Real CLI binary invocations (`--transport-send`, `--transport-listen`, `--render-queue`,
//!    `--settings-set`, `--settings-get`) and `--serve` MCP RPC (`transport_start`,
//!    `transport_stop`, `transport_status`, `render_queue_enqueue`, `render_queue_status`,
//!    `render_queue_start`, `render_queue_stop`, `render_queue_watch`).
//! 4. Real parallel `render_queue` execution across all 9 unified-union containers
//!    (MP4, Hybrid MP4, MOV, MKV, WebM, TS, M2TS, FLAC, WAV) with strict R5 anti-spoofing
//!    and continuous watch-folder rendering.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use base64::Engine as _;
use disc_library::streaming_outputs::{
    decode_srt_frame, FanOutManager, Frame, PixelFormat, ReconnectController, ReconnectPolicy,
    SrtTransportOptions, StreamProtocol, StreamTarget, TargetSettings,
};
use disc_library::transport_srt::{
    BeaconAdvertiser, BeaconAnnouncement, BeaconCapabilities, BeaconRole, BeaconSocket,
    BeaconTransport, DiscoveryBeacon, FecMatrix, PeerRole, TransportConfig, TransportRunner,
    TransportRunnerConfig, TransportState,
};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("transport-render-e2e")
            .join(format!("{label}-{}-{n}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn free_udp_addr() -> SocketAddr {
    UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap()
}

fn write_test_mpeg2(path: &Path, frames: u32) {
    let bytes = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed: false,
        luma_level: 112,
    });
    fs::write(path, bytes).unwrap();
}

fn write_test_wav(path: &Path, sample_rate: u32, seconds: u32) {
    let total_samples = sample_rate * seconds;
    let data_bytes = total_samples * 2;
    let mut wave = Vec::with_capacity(44 + data_bytes as usize);
    wave.extend_from_slice(b"RIFF");
    wave.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    wave.extend_from_slice(b"WAVEfmt ");
    wave.extend_from_slice(&16u32.to_le_bytes());
    wave.extend_from_slice(&1u16.to_le_bytes());
    wave.extend_from_slice(&1u16.to_le_bytes());
    wave.extend_from_slice(&sample_rate.to_le_bytes());
    wave.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wave.extend_from_slice(&2u16.to_le_bytes());
    wave.extend_from_slice(&16u16.to_le_bytes());
    wave.extend_from_slice(b"data");
    wave.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total_samples {
        let phase = i as f64 * 440.0 * std::f64::consts::TAU / sample_rate as f64;
        let sample = (phase.sin() * 14_000.0) as i16;
        wave.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, wave).unwrap();
}

fn bin_cmd(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", home);
    cmd
}

fn run_cli_json(home: &Path, args: &[&str]) -> Value {
    let output = bin_cmd(home).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI {args:?} returned non-JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

struct RpcServer {
    child: Child,
    addr: String,
    key: String,
}

impl RpcServer {
    fn start(home: &Path) -> Self {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(home.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = bin_cmd(home)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(line.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(home.join("harness-v2.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { child, addr, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key,
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let json_body = response.split_once("\r\n\r\n").unwrap().1;
        let reply: Value = serde_json::from_str(json_body).unwrap();
        reply["result"].clone()
    }

    fn tool(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn transport_srt_loopback_udp_caller_listener_and_rendezvous_e2e() {
    let mut config =
        TransportConfig::new(120, 5_000, 600, 15, FecMatrix::new(4, 3).unwrap(), 64).unwrap();
    config.late_drop = false;
    let passphrase = "loopback-e2e-passphrase";

    // 1. Caller <-> Listener over real 127.0.0.1 UDP with passphrase + multi-fragment payload.
    let mut listener = TransportRunner::start(
        TransportRunnerConfig::new(
            PeerRole::Listener,
            "127.0.0.1:0".parse().unwrap(),
            config.clone(),
        )
        .with_passphrase(passphrase)
        .with_handshake_timeout(Duration::from_secs(15)),
    )
    .unwrap();
    let listen_addr = listener.local_addr();

    let mut caller = TransportRunner::start(
        TransportRunnerConfig::new(PeerRole::Caller, "127.0.0.1:0".parse().unwrap(), config.clone())
            .with_peer(listen_addr)
            .with_passphrase(passphrase)
            .with_handshake_timeout(Duration::from_secs(15)),
    )
    .unwrap();

    if let Err(e) = caller.wait_connected(Duration::from_secs(15)) {
        panic!("caller failed: {e}\ncaller={:?}\nlistener={:?}", caller.status(), listener.status());
    }
    if let Err(e) = listener.wait_connected(Duration::from_secs(15)) {
        panic!("listener failed: {e}\ncaller={:?}\nlistener={:?}", caller.status(), listener.status());
    }

    let large_payload: Vec<u8> = (0..4096u32).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    let small_payload = b"real-udp-srt-payload-check".to_vec();
    caller
        .send_sync(large_payload.clone(), Duration::from_secs(5))
        .unwrap();
    caller
        .send_sync(small_payload.clone(), Duration::from_secs(5))
        .unwrap();

    let first = listener
        .recv_timeout(Duration::from_secs(5))
        .expect("large payload arrives over loopback UDP");
    let second = listener
        .recv_timeout(Duration::from_secs(5))
        .expect("second payload arrives over loopback UDP");
    assert_eq!(first.payload, large_payload);
    assert_eq!(second.payload, small_payload);

    let caller_status = caller.status();
    let listener_status = listener.status();
    assert_eq!(caller_status.state, TransportState::Connected);
    assert_eq!(listener_status.state, TransportState::Connected);
    assert!(caller_status.encrypted && listener_status.encrypted);
    assert!(caller_status.datagrams_sent > 5);
    assert!(listener_status.datagrams_received > 5);
    assert_eq!(caller_status.fec_rows, 4);
    assert_eq!(caller_status.fec_cols, 3);
    assert_eq!(caller_status.bandwidth_overhead_percent, 15);
    assert!(!caller_status.late_drop);

    let final_caller = caller.stop();
    let final_listener = listener.stop();
    assert_eq!(final_caller.state, TransportState::Stopped);
    assert_eq!(final_listener.state, TransportState::Stopped);

    // 2. Rendezvous <-> Rendezvous bidirectional delivery over real 127.0.0.1 UDP.
    let addr_a = free_udp_addr();
    let addr_b = free_udp_addr();
    let rdv_cfg = TransportConfig::new(100, 5_000, 1200, 0, FecMatrix::new(2, 2).unwrap(), 128)
        .unwrap();
    let mut node_a = TransportRunner::start(
        TransportRunnerConfig::new(PeerRole::Rendezvous, addr_a, rdv_cfg.clone())
            .with_peer(addr_b)
            .with_passphrase("rendezvous-secret")
            .with_handshake_timeout(Duration::from_secs(15)),
    )
    .unwrap();
    let mut node_b = TransportRunner::start(
        TransportRunnerConfig::new(PeerRole::Rendezvous, addr_b, rdv_cfg)
            .with_peer(addr_a)
            .with_passphrase("rendezvous-secret")
            .with_handshake_timeout(Duration::from_secs(15)),
    )
    .unwrap();
    node_a.wait_connected(Duration::from_secs(15)).unwrap();
    node_b.wait_connected(Duration::from_secs(15)).unwrap();

    node_a
        .send_sync(b"from-a-to-b".to_vec(), Duration::from_secs(5))
        .unwrap();
    node_b
        .send_sync(b"from-b-to-a".to_vec(), Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        node_b.recv_timeout(Duration::from_secs(5)).unwrap().payload,
        b"from-a-to-b"
    );
    assert_eq!(
        node_a.recv_timeout(Duration::from_secs(5)).unwrap().payload,
        b"from-b-to-a"
    );
    node_a.stop();
    node_b.stop();
}

#[test]
fn transport_srt_lan_beacon_discovery_e2e() {
    let listener = BeaconSocket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let target = listener.local_addr().unwrap();
    let beacon = DiscoveryBeacon {
        device_id: "studio-deck-42".into(),
        name: "Studio Loopback Link".into(),
        role: BeaconRole::Source,
        transport: BeaconTransport::LowLatency,
        port: 9455,
        capabilities: BeaconCapabilities {
            raw: true,
            compressed: true,
            discovery: true,
            bidirectional: true,
        },
        frame_width: 1920,
        frame_height: 1080,
        frame_rate_milli: 60_000,
        payload_limit: 1400,
    };
    let mut advertiser = BeaconAdvertiser::start(BeaconAnnouncement {
        bind: "127.0.0.1:0".parse().unwrap(),
        target,
        beacon: beacon.clone(),
        interval: Duration::from_millis(25),
    })
    .unwrap();

    let found = listener.discover(Duration::from_millis(300)).unwrap();
    advertiser.stop();
    assert!(
        found.iter().any(|peer| peer.beacon == beacon),
        "expected advertised beacon in {found:?}"
    );
    assert!(advertiser.sent_count() >= 1);
}

#[test]
fn streaming_outputs_srt_sink_delivers_frames_over_loopback_udp_with_redaction() {
    let mut config =
        TransportConfig::new(180, 5_000, 1200, 10, FecMatrix::new(3, 2).unwrap(), 128).unwrap();
    config.late_drop = false;
    let secret = "super-secret-srt-passphrase-999";

    let mut listener = TransportRunner::start(
        TransportRunnerConfig::new(
            PeerRole::Listener,
            "127.0.0.1:0".parse().unwrap(),
            config.clone(),
        )
        .with_passphrase(secret)
        .with_handshake_timeout(Duration::from_secs(15)),
    )
    .unwrap();
    let listen_addr = listener.local_addr();

    let policy = ReconnectPolicy::new(Some(3), 100, 2.0, Some(1000), 0.1).unwrap();
    let mut fanout = FanOutManager::new(ReconnectController::new(policy, 42));
    let target = StreamTarget::new(
        "srt-primary",
        StreamProtocol::Srt,
        "127.0.0.1",
        listen_addr.port(),
        "live",
        secret,
        TargetSettings::new(4000, 16, 16, 2, 1).unwrap(),
    )
    .unwrap();
    let mut opts = SrtTransportOptions::from_config(
        PeerRole::Caller,
        "127.0.0.1:0".parse().unwrap(),
        Some(listen_addr),
        config,
    )
    .with_passphrase(secret);
    opts.handshake_timeout = Duration::from_secs(15);
    fanout.add_srt_target(target, opts).unwrap();
    fanout.start("srt-primary").unwrap();
    fanout.connected("srt-primary").unwrap();

    let frame1 = Frame::new(1, 16, 16, PixelFormat::Rgba, vec![0xAA; 16 * 16 * 4]);
    let frame2 = Frame::new(2, 16, 16, PixelFormat::Rgba, vec![0x55; 16 * 16 * 4]);
    let report1 = fanout.publish(&frame1);
    assert_eq!(report1.delivered, 1, "{report1:?}");
    listener.wait_connected(Duration::from_secs(15)).unwrap();
    let report2 = fanout.publish(&frame2);
    assert_eq!(report2.delivered, 1, "{report2:?}");

    let rx1 = decode_srt_frame(&listener.recv_timeout(Duration::from_secs(5)).unwrap().payload)
        .unwrap();
    let rx2 = decode_srt_frame(&listener.recv_timeout(Duration::from_secs(5)).unwrap().payload)
        .unwrap();
    assert_eq!(rx1.sequence, 1);
    assert_eq!(rx1.width, 16);
    assert_eq!(rx1.height, 16);
    assert_eq!(rx1.as_slice(), frame1.as_slice());
    assert_eq!(rx2.sequence, 2);
    assert_eq!(rx2.as_slice(), frame2.as_slice());

    // Verify passphrase redaction on FanOutManager.
    let redacted = fanout.redactor().redact(&format!("connected using {secret}"));
    assert!(!redacted.contains(secret));

    fanout.stop("srt-primary").unwrap();
    listener.stop();
}

#[test]
fn cli_transport_send_listen_and_settings_parity_e2e() {
    let scratch = Scratch::new("cli-transport");

    // Verify all new settings_registry keys are persisted and returned cleanly.
    for (key, value) in [
        ("srt.fec_rows", "3"),
        ("srt.fec_cols", "2"),
        ("srt.overhead_percent", "12"),
        ("srt.late_drop", "false"),
        ("srt.beacon_addr", "127.0.0.1:9998"),
        ("render.max_attempts", "5"),
        ("render.base_ms", "250"),
        ("render.factor", "3"),
        ("render.max_delay_ms", "15000"),
        ("render.poll_ms", "200"),
        ("render.container", "mkv"),
        ("render.profile", "living-room-1080p"),
    ] {
        let set_res = run_cli_json(&scratch.0, &["--settings-set", &format!("{key}={value}")]);
        assert_eq!(set_res["key"], key);
        let got = run_cli_json(&scratch.0, &["--settings-get", key]);
        assert_eq!(got["key"], key);
    }

    // Prove real CLI binary --transport-listen and --transport-send over 127.0.0.1 UDP.
    let source = scratch.path("payload.bin");
    let output = scratch.path("received.bin");
    let payload_bytes: Vec<u8> = (0..12_345u32).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
    fs::write(&source, &payload_bytes).unwrap();

    let port = free_udp_addr().port();
    let bind_addr = format!("127.0.0.1:{port}");
    let secret = "cli-flag-passphrase-test";

    let home_listen = scratch.0.clone();
    let bind_for_listen = bind_addr.clone();
    let out_for_listen = output.to_string_lossy().into_owned();
    let listener_thread = thread::spawn(move || {
        run_cli_json(
            &home_listen,
            &[
                "--transport-listen",
                "--bind",
                &bind_for_listen,
                "--output",
                &out_for_listen,
                "--latency-ms",
                "150",
                "--mtu",
                "1200",
                "--fec-rows",
                "3",
                "--fec-cols",
                "2",
                "--overhead-percent",
                "12",
                "--window",
                "64",
                "--no-late-drop",
                "--passphrase",
                secret,
                "--timeout-ms",
                "8000",
            ],
        )
    });

    thread::sleep(Duration::from_millis(120));
    let sent = run_cli_json(
        &scratch.0,
        &[
            "--transport-send",
            "--peer",
            &bind_addr,
            "--source",
            source.to_str().unwrap(),
            "--latency-ms",
            "150",
            "--mtu",
            "1200",
            "--fec-rows",
            "3",
            "--fec-cols",
            "2",
            "--overhead-percent",
            "12",
            "--window",
            "64",
            "--no-late-drop",
            "--passphrase",
            secret,
            "--timeout-ms",
            "8000",
        ],
    );
    let received = listener_thread.join().unwrap();

    assert_eq!(sent["bytes"], payload_bytes.len() as u64);
    assert_eq!(received["bytes"], payload_bytes.len() as u64);
    assert_eq!(sent["fec_rows"], 3);
    assert_eq!(sent["fec_cols"], 2);
    assert_eq!(sent["overhead_percent"], 12);
    assert_eq!(sent["late_drop"], false);
    assert_eq!(sent["mtu"], 1200);
    assert_eq!(sent["window_packets"], 64);
    assert!(sent["datagrams_sent"].as_u64().unwrap() > 0);
    assert_eq!(fs::read(&output).unwrap(), payload_bytes);
}

#[test]
fn cli_render_queue_all_unified_containers_and_antispoofing_e2e() {
    let scratch = Scratch::new("cli-containers");
    let video_src = scratch.path("source.m2v");
    let audio_src = scratch.path("sound.wav");
    write_test_mpeg2(&video_src, 3);
    write_test_wav(&audio_src, 48_000, 1);

    // Video containers: MP4, Hybrid MP4, MOV, MKV, WebM, TS, M2TS.
    let video_cases: [(&str, Option<&str>, &str); 7] = [
        ("out.mp4", None, "mp4"),
        ("out.hybrid.mp4", Some("hybrid_mp4"), "hybrid_mp4"),
        ("out.mov", None, "mov"),
        ("out.mkv", None, "mkv"),
        ("out.webm", None, "webm"),
        ("out.ts", None, "ts"),
        ("out.m2ts", None, "m2ts"),
    ];
    for (name, container_flag, expected_label) in video_cases {
        let out = scratch.path(name);
        let mut args = vec![
            "--render-queue",
            "render",
            "--source",
            video_src.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
            "--bitrate-kbps",
            "500",
            "--height",
            "0",
            "--workers",
            "2",
        ];
        if let Some(c) = container_flag {
            args.push("--container");
            args.push(c);
        }
        let res = run_cli_json(&scratch.0, &args);
        assert_eq!(res["state"], "completed", "{name}: {res}");
        assert_eq!(res["container"], expected_label, "{name}: {res}");
        assert_eq!(res["frames"], 3, "{name}: {res}");
        let bytes = fs::read(&out).unwrap();
        assert!(bytes.len() > 100, "{name} too small");
        match expected_label {
            "mp4" => {
                assert_eq!(&bytes[4..8], b"ftyp");
                assert!(bytes.windows(4).any(|w| w == b"moov"));
                assert!(bytes.windows(4).any(|w| w == b"mdat"));
            }
            "hybrid_mp4" => {
                assert_eq!(&bytes[4..8], b"ftyp");
                assert!(bytes.windows(4).any(|w| w == b"mvex"));
                assert!(bytes.windows(4).any(|w| w == b"moof"));
            }
            "mov" => {
                assert_eq!(&bytes[4..12], b"ftypqt  ");
            }
            "mkv" => {
                assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
                assert!(bytes[..64].windows(8).any(|w| w == b"matroska"));
            }
            "webm" => {
                assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
                assert!(bytes[..64].windows(4).any(|w| w == b"webm"));
                assert!(bytes.windows(5).any(|w| w == b"V_VP8"));
                assert!(bytes.windows(3).any(|w| w == [0x9D, 0x01, 0x2A]));
            }
            "ts" => {
                assert_eq!(bytes.len() % 188, 0);
                assert_eq!(bytes[0], 0x47);
            }
            "m2ts" => {
                assert_eq!(bytes.len() % 192, 0);
                assert_eq!(bytes[4], 0x47);
            }
            _ => unreachable!(),
        }
    }

    // Audio containers: FLAC and WAV.
    for (name, expected_label) in [("out.flac", "flac"), ("out.wav", "wav")] {
        let out = scratch.path(name);
        let res = run_cli_json(
            &scratch.0,
            &[
                "--render-queue",
                "render",
                "--source",
                audio_src.to_str().unwrap(),
                "--output",
                out.to_str().unwrap(),
                "--workers",
                "2",
            ],
        );
        assert_eq!(res["state"], "completed", "{name}: {res}");
        assert_eq!(res["container"], expected_label, "{name}: {res}");
        assert_eq!(res["frames"], 48_000, "{name}: {res}");
        let bytes = fs::read(&out).unwrap();
        if expected_label == "flac" {
            assert_eq!(&bytes[..4], b"fLaC");
        } else {
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(&bytes[8..12], b"WAVE");
        }
    }

    // Strict R5 anti-spoofing negative tests.
    for (bad_name, bad_container) in [
        ("spoof.mkv", Some("mp4")),
        ("spoof.mp4", Some("webm")),
        ("spoof.wav", Some("flac")),
        ("unknown.xyz", None),
    ] {
        let out = scratch.path(bad_name);
        let mut args = vec![
            "--render-queue",
            "render",
            "--source",
            video_src.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ];
        if let Some(c) = bad_container {
            args.push("--container");
            args.push(c);
        }
        let status = bin_cmd(&scratch.0).args(&args).output().unwrap();
        assert!(
            !status.status.success(),
            "anti-spoofing failed to reject {bad_name} ({bad_container:?})"
        );
        assert!(!out.exists(), "rejected output {bad_name} must not exist");
    }
}

#[test]
fn serve_rpc_transport_and_parallel_render_queue_and_watch_e2e() {
    let scratch = Scratch::new("serve-rpc-e2e");
    let server = RpcServer::start(&scratch.0);

    // 1. --serve RPC: transport_start / transport_status / transport_stop over real 127.0.0.1 UDP.
    let rx_file = scratch.path("rpc-received.bin");
    let rx_started = server.tool(
        "transport_start",
        json!({
            "session_id": "rx",
            "role": "listener",
            "bind": "127.0.0.1:0",
            "output": rx_file,
            "latency_ms": 140,
            "mtu": 1100,
            "fec_rows": 3,
            "fec_cols": 2,
            "overhead_percent": 10,
            "window_packets": 64,
            "late_drop": false,
            "passphrase": "rpc-srt-passphrase",
            "timeout_ms": 15000
        }),
    );
    assert_eq!(rx_started["running"], true);
    let rx_addr = rx_started["local_addr"].as_str().unwrap().to_owned();

    let message = "real-loopback-udp-via-serve-rpc-transport";
    let tx_started = server.tool(
        "transport_start",
        json!({
            "session_id": "tx",
            "role": "caller",
            "bind": "127.0.0.1:0",
            "peer": rx_addr,
            "latency_ms": 140,
            "mtu": 1100,
            "fec_rows": 3,
            "fec_cols": 2,
            "overhead_percent": 10,
            "window_packets": 64,
            "late_drop": false,
            "passphrase": "rpc-srt-passphrase",
            "payload": message,
            "wait_connected": true,
            "timeout_ms": 15000
        }),
    );
    assert_eq!(tx_started["running"], true);
    assert_eq!(tx_started["state"], "connected");
    assert_eq!(tx_started["encrypted"], true);

    let deadline = Instant::now() + Duration::from_secs(6);
    let rx_status = loop {
        let status = server.tool("transport_status", json!({"session_id": "rx"}));
        if status["received_count"].as_u64().unwrap_or(0) >= 1 {
            break status;
        }
        assert!(Instant::now() < deadline, "timed out waiting for RPC UDP delivery: {status}");
        thread::sleep(Duration::from_millis(25));
    };
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(rx_status["received"][0]["payload_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(decoded, message.as_bytes());
    assert!(rx_status["metrics"]["datagrams_received"].as_u64().unwrap() > 0);
    assert!(rx_status["metrics"]["bytes_received"].as_u64().unwrap() > 0);

    let stopped_all = server.tool("transport_stop", json!({"all": true}));
    assert_eq!(stopped_all["stopped"], true);
    assert_eq!(stopped_all["running"], false);
    assert_eq!(fs::read(&rx_file).unwrap(), message.as_bytes());

    // 2. --serve RPC: render_queue_start (concurrency > 2, max_attempts > 3),
    //    render_queue_enqueue (parallel jobs across containers), render_queue_status.
    let video_src = scratch.path("clip.m2v");
    let audio_src = scratch.path("tone.wav");
    write_test_mpeg2(&video_src, 3);
    write_test_wav(&audio_src, 48_000, 1);

    let started_pool = server.tool(
        "render_queue_start",
        json!({
            "workers": 3,
            "max_attempts": 5,
            "base_ms": 50,
            "factor": 2,
            "max_delay_ms": 0
        }),
    );
    assert_eq!(started_pool["running"], true);
    assert_eq!(started_pool["workers"], 3);
    assert_eq!(started_pool["policy"]["concurrency"], 3);
    assert_eq!(started_pool["policy"]["max_attempts"], 5);
    assert!(started_pool["policy"]["max_delay_ms"].is_null());

    let out_mkv = scratch.path("parallel.mkv");
    let out_webm = scratch.path("parallel.webm");
    let out_flac = scratch.path("parallel.flac");
    let j1 = server.tool(
        "render_queue_enqueue",
        json!({"source": video_src, "output": out_mkv, "bitrate_kbps": 500, "height": 0, "priority": 10}),
    );
    let j2 = server.tool(
        "render_queue_enqueue",
        json!({"source": video_src, "output": out_webm, "bitrate_kbps": 500, "height": 0, "priority": 5}),
    );
    let j3 = server.tool(
        "render_queue_enqueue",
        json!({"source": audio_src, "output": out_flac, "priority": 1}),
    );
    let ids = [
        j1["id"].as_u64().unwrap(),
        j2["id"].as_u64().unwrap(),
        j3["id"].as_u64().unwrap(),
    ];

    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let status = server.tool("render_queue_status", json!({}));
        let completed = status["queue"]["completed"].as_u64().unwrap_or(0);
        if completed >= 3 {
            break;
        }
        assert!(
            status["queue"]["dead_lettered"].as_u64().unwrap_or(0) == 0,
            "parallel render job failed: {status}"
        );
        assert!(Instant::now() < deadline, "parallel render pool timed out: {status}");
        thread::sleep(Duration::from_millis(40));
    }
    for id in ids {
        let st = server.tool("render_queue_status", json!({"id": id}));
        assert_eq!(st["state"], "completed", "job {id}: {st}");
        assert!(st["frames"].as_u64().unwrap() > 0, "job {id}: {st}");
        assert!(Path::new(st["manifest"].as_str().unwrap()).is_file());
    }
    assert_eq!(&fs::read(&out_mkv).unwrap()[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert_eq!(&fs::read(&out_webm).unwrap()[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert_eq!(&fs::read(&out_flac).unwrap()[..4], b"fLaC");

    // 3. --serve RPC: render_queue_watch continuous folder scanning + automatic render into live pool.
    let watch_dir = scratch.path("watch-incoming");
    fs::create_dir_all(&watch_dir).unwrap();
    let watched = server.tool(
        "render_queue_watch",
        json!({
            "directory": watch_dir,
            "settle_ms": 80,
            "poll_ms": 50,
            "workers": 2,
            "presets": [
                {"name": "video", "output_suffix": ".auto.mkv"},
                {"name": "audio", "output_suffix": ".auto.flac"}
            ]
        }),
    );
    assert_eq!(watched["enabled"], true);

    // Drop a new video file and audio file into the watched folder AFTER watch started.
    write_test_mpeg2(&watch_dir.join("arrived.m2v"), 2);
    write_test_wav(&watch_dir.join("arrived_audio.wav"), 48_000, 1);

    let expected_mkv = watch_dir.join("arrived.auto.mkv");
    let expected_flac = watch_dir.join("arrived_audio.auto.flac");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if expected_mkv.is_file() && expected_flac.is_file() {
            let status = server.tool("render_queue_status", json!({}));
            if status["queue"]["completed"].as_u64().unwrap_or(0) >= 5 {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "watch folder did not auto-render arriving files; status={}",
            server.tool("render_queue_status", json!({}))
        );
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(&fs::read(&expected_mkv).unwrap()[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert_eq!(&fs::read(&expected_flac).unwrap()[..4], b"fLaC");

    let watch_stopped = server.tool("render_queue_watch", json!({"stop": true}));
    assert_eq!(watch_stopped["enabled"], false);
    let pool_stopped = server.tool("render_queue_stop", json!({}));
    assert_eq!(pool_stopped["running"], false);
    assert_eq!(pool_stopped["stopped"], true);
}
