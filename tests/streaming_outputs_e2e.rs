//! End-to-end coverage for multi-destination live streaming outputs:
//! real loopback RTMP, SRT (`disc-library --transport-srt` `LiveLink`) and WHIP
//! network listeners verify wire-level handshakes and H.264 access units;
//! CLI, `--serve` MCP/RPC (`additionalProperties: false`), `--studio`, and all
//! three settings write surfaces enforce strict input validation; stream keys
//! never leak into responses or error messages; and the operations widget
//! declaration matches the runtime contract.

#[path = "support/whip_loopback.rs"]
mod whip_loopback;

use base64::Engine as _;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

struct Scratch(PathBuf);

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &'static str) -> Self {
        let id = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp");
        let dir = root.join(format!(
            "streaming-outputs-e2e-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is made");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data directory is made");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(data);
    command.env_remove("DISC_LIBRARY_DATA");
    command.env_remove("DISC_LIVE_HOME");
    command.env_remove("DISC_NODE_HOME");
    command.env_remove("DISC_CLIENT_HOME");
    command.env_remove("XDG_CONFIG_HOME");
    command.env_remove("XDG_DATA_HOME");
    command.env_remove("HOME");
    command.env("DISC_LIBRARY_DATA", data);
    command
}

fn cli_ok(data: &Path, request: Value) -> Value {
    let output = command(data)
        .args(["--streaming-outputs", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the command line refused a valid request {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "the reply parses: {e}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_err(data: &Path, request: Value) -> String {
    let output = command(data)
        .args(["--streaming-outputs", &request.to_string()])
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the command line accepted an invalid request {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

fn cli_args_err(data: &Path, args: &[&str]) -> String {
    let output = command(data).args(args).output().expect("the product runs");
    assert!(
        !output.status.success(),
        "the command line accepted invalid args {args:?}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn read_exact<R: Read>(reader: &mut R, len: usize) -> Vec<u8> {
    let mut out = vec![0_u8; len];
    reader.read_exact(&mut out).expect("the whole body arrives");
    out
}

fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server listens");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("the request is written");
    let mut reader = BufReader::new(stream);
    let mut status = String::new();
    reader
        .read_line(&mut status)
        .expect("the status line arrives");
    let mut length = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).expect("a header line arrives");
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok();
            }
        }
    }
    let bytes = read_exact(&mut reader, length.unwrap_or(0));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("the reply parses: {e}"))
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn raw_rpc(&self, method: &str, params: Value) -> Value {
        post(
            self.port,
            &self.key,
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
        )
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let response = self.raw_rpc(method, params);
        assert!(
            response.get("error").is_none(),
            "unexpected JSON-RPC error on {method}: {response}"
        );
        response["result"].clone()
    }

    fn tools(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(true),
            "the {name} call must fail for {arguments}: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn server(data: &Path) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let mut child = command(data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product serves");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server announces its address");
    let address = line.trim().to_string();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "the server did not serve on loopback: {address:?}"
    );
    let key = fs::read_to_string(data.join("server.key"))
        .unwrap_or_else(|e| panic!("the bearer key is written: {e}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

fn seed_settings(data: &Path) {
    fs::create_dir_all(data).unwrap();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// Real loopback RTMP, SRT (disc-library --transport-srt) and WHIP listeners
// ---------------------------------------------------------------------------

struct RtmpCapture {
    app: String,
    tc_url: String,
    published_key: String,
    connect_has_fourcc: bool,
    connect_payload: Vec<u8>,
    video_messages: Vec<(u32, u32, Vec<u8>)>,
    audio_messages: Vec<(u32, u32, Vec<u8>)>,
}

fn amf0_str(s: &str) -> Vec<u8> {
    let mut out = vec![0x02];
    out.extend_from_slice(&(s.len() as u16).to_be_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

fn amf0_num(n: f64) -> Vec<u8> {
    let mut out = vec![0x00];
    out.extend_from_slice(&n.to_be_bytes());
    out
}

fn amf0_obj(fields: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0x03];
    for (k, v) in fields {
        out.extend_from_slice(&(k.len() as u16).to_be_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(v);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x09]);
    out
}

fn rtmp_chunk(
    csid: u8,
    msg_type: u8,
    stream_id: u32,
    chunk_size: usize,
    payload: &[u8],
) -> Vec<u8> {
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
    for (idx, block) in payload.chunks(chunk_size).enumerate() {
        if idx > 0 {
            out.push(0xC0 | (csid & 0x3F));
        }
        out.extend_from_slice(block);
    }
    out
}

fn decode_amf0_strings(payload: &[u8]) -> Vec<String> {
    let mut strings = Vec::new();
    let mut i = 0usize;
    while i < payload.len() {
        match payload[i] {
            0x00 => i += 9,
            0x01 => i += 2,
            0x02 => {
                if i + 3 > payload.len() {
                    break;
                }
                let len = u16::from_be_bytes([payload[i + 1], payload[i + 2]]) as usize;
                if i + 3 + len > payload.len() {
                    break;
                }
                strings.push(String::from_utf8_lossy(&payload[i + 3..i + 3 + len]).to_string());
                i += 3 + len;
            }
            0x05 | 0x06 => i += 1,
            0x03 => {
                i += 1;
                while i + 2 <= payload.len() {
                    let klen = u16::from_be_bytes([payload[i], payload[i + 1]]) as usize;
                    i += 2;
                    if klen == 0 {
                        if payload.get(i) == Some(&0x09) {
                            i += 1;
                        }
                        break;
                    }
                    let key = String::from_utf8_lossy(&payload[i..i + klen]).to_string();
                    i += klen;
                    if payload.get(i) == Some(&0x02) && i + 3 <= payload.len() {
                        let vlen = u16::from_be_bytes([payload[i + 1], payload[i + 2]]) as usize;
                        let val =
                            String::from_utf8_lossy(&payload[i + 3..i + 3 + vlen]).to_string();
                        strings.push(format!("{key}={val}"));
                        i += 3 + vlen;
                    } else if payload.get(i) == Some(&0x00) {
                        i += 9;
                    } else if payload.get(i) == Some(&0x01) {
                        i += 2;
                    } else {
                        break;
                    }
                }
            }
            _ => break,
        }
    }
    strings
}

fn spawn_loopback_rtmp_server(assigned_stream_id: u32) -> (u16, thread::JoinHandle<RtmpCapture>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback RTMP");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept RTMP client");
        // Fan-out keeps this socket idle while negotiating the other targets.
        // Use the same allowance as the loopback listener and RPC client.
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        let mut c0c1 = vec![0u8; 1537];
        stream.read_exact(&mut c0c1).expect("read C0+C1");
        assert_eq!(c0c1[0], 3, "RTMP version 3");
        let mut s1 = vec![0u8; 8];
        s1.extend_from_slice(&[0x5Au8; 1528]);
        let mut s0s1s2 = vec![3u8];
        s0s1s2.extend_from_slice(&s1);
        s0s1s2.extend_from_slice(&c0c1[1..]);
        stream.write_all(&s0s1s2).expect("write S0+S1+S2");
        let mut c2 = vec![0u8; 1536];
        stream.read_exact(&mut c2).expect("read C2");
        assert_eq!(c2, s1, "C2 echoes S1");

        #[derive(Clone, Copy)]
        struct Hdr {
            ts: u32,
            len: usize,
            msg_type: u8,
            stream_id: u32,
        }
        let mut chunk_size = 128usize;
        let mut headers: HashMap<u32, Hdr> = HashMap::new();
        let mut app = String::new();
        let mut tc_url = String::new();
        let mut published_key = String::new();
        let mut connect_has_fourcc = false;
        let mut connect_payload = Vec::new();
        let mut video_messages = Vec::new();
        let mut audio_messages = Vec::new();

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
                    let mut ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                    if ts == 0x00FF_FFFF {
                        let mut ext = [0u8; 4];
                        stream.read_exact(&mut ext).unwrap();
                        ts = u32::from_be_bytes(ext);
                    }
                    Hdr {
                        ts,
                        len: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                        msg_type: raw[6],
                        stream_id: u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
                    }
                }
                1 => {
                    let mut raw = [0u8; 7];
                    if stream.read_exact(&mut raw).is_err() {
                        break;
                    }
                    let prev = prev.expect("prior fmt 0 header");
                    Hdr {
                        ts: u32::from_be_bytes([0, raw[0], raw[1], raw[2]]),
                        len: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                        msg_type: raw[6],
                        stream_id: prev.stream_id,
                    }
                }
                2 => {
                    let mut raw = [0u8; 3];
                    if stream.read_exact(&mut raw).is_err() {
                        break;
                    }
                    let prev = prev.expect("prior header");
                    Hdr {
                        ts: u32::from_be_bytes([0, raw[0], raw[1], raw[2]]),
                        ..prev
                    }
                }
                _ => prev.expect("prior header"),
            };
            headers.insert(csid, hdr);
            let mut payload = Vec::with_capacity(hdr.len);
            while payload.len() < hdr.len {
                if !payload.is_empty() && read_basic(&mut stream).is_none() {
                    break;
                }
                let want = (hdr.len - payload.len()).min(chunk_size);
                let mut part = vec![0u8; want];
                stream.read_exact(&mut part).expect("read chunk payload");
                payload.extend_from_slice(&part);
            }
            match hdr.msg_type {
                0x01 if payload.len() >= 4 => {
                    chunk_size =
                        (u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                            & 0x7FFF_FFFF) as usize;
                }
                0x14 => {
                    let tokens = decode_amf0_strings(&payload);
                    let cmd = tokens.first().map(String::as_str).unwrap_or("");
                    match cmd {
                        "connect" => {
                            connect_has_fourcc = payload
                                .windows(b"fourCcList".len())
                                .any(|w| w == b"fourCcList");
                            connect_payload = payload.clone();
                            for tok in &tokens {
                                if let Some(v) = tok.strip_prefix("app=") {
                                    app = v.to_string();
                                } else if let Some(v) = tok.strip_prefix("tcUrl=") {
                                    tc_url = v.to_string();
                                }
                            }
                            let mut reply = amf0_str("_result");
                            reply.extend_from_slice(&amf0_num(1.0));
                            reply.push(0x05);
                            reply.extend_from_slice(&amf0_obj(&[(
                                "code",
                                amf0_str("NetConnection.Connect.Success"),
                            )]));
                            let wire = rtmp_chunk(3, 0x14, 0, 128, &reply);
                            stream.write_all(&wire).unwrap();
                        }
                        "createStream" => {
                            let mut reply = amf0_str("_result");
                            reply.extend_from_slice(&amf0_num(2.0));
                            reply.push(0x05);
                            reply.extend_from_slice(&amf0_num(f64::from(assigned_stream_id)));
                            let wire = rtmp_chunk(3, 0x14, 0, 128, &reply);
                            stream.write_all(&wire).unwrap();
                        }
                        "publish" => {
                            if let Some(name) = tokens.get(1) {
                                published_key = name.clone();
                            }
                            let mut reply = amf0_str("onStatus");
                            reply.extend_from_slice(&amf0_num(0.0));
                            reply.push(0x05);
                            reply.extend_from_slice(&amf0_obj(&[
                                ("level", amf0_str("status")),
                                ("code", amf0_str("NetStream.Publish.Start")),
                            ]));
                            let wire = rtmp_chunk(5, 0x14, assigned_stream_id, 128, &reply);
                            stream.write_all(&wire).unwrap();
                        }
                        _ => {}
                    }
                }
                0x08 => {
                    audio_messages.push((hdr.stream_id, hdr.ts, payload));
                }
                0x09 => {
                    video_messages.push((hdr.stream_id, hdr.ts, payload));
                }
                _ => {}
            }
        }
        RtmpCapture {
            app,
            tc_url,
            published_key,
            connect_has_fourcc,
            connect_payload,
            video_messages,
            audio_messages,
        }
    });
    (port, handle)
}

/// Spawn the compiled `disc-library --transport-srt` `live-receive` listener
/// subprocess over a real loopback UDP socket (`src/stream.rs` `LiveLink`).
fn spawn_srt_binary_listener(data: &Path, passphrase: &str, packet_count: usize) -> (u16, Child) {
    let sock = UdpSocket::bind("127.0.0.1:0").expect("reserve UDP port");
    let port = sock.local_addr().unwrap().port();
    drop(sock);
    let req = json!({
        "action": "live-receive",
        "role": "listener",
        "bind": format!("127.0.0.1:{port}"),
        "passphrase": passphrase,
        "count": packet_count,
        "timeout_ms": 120000
    });
    let child = command(data)
        .args(["--transport-srt", &req.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn disc-library --transport-srt listener");
    let deadline = Instant::now() + Duration::from_secs(10);
    while UdpSocket::bind(("127.0.0.1", port)).is_ok() {
        assert!(
            Instant::now() < deadline,
            "SRT binary listener did not bind UDP port {port}"
        );
        thread::sleep(Duration::from_millis(5));
    }
    (port, child)
}

const ACTIONS: [&str; 11] = [
    "add",
    "remove",
    "list",
    "status",
    "fanout",
    "rate_step",
    "reconnect",
    "record_template",
    "vcam",
    "hotkey",
    "failover",
];

const ACTION_FIELDS: [&[&str]; 11] = [
    &[
        "id",
        "name",
        "url",
        "protocol",
        "stream_key",
        "backup_url",
        "backup_stream_key",
        "enabled",
        "bitrate_kbps",
        "width",
        "height",
        "frame_rate",
        "codec",
        "keyframe_interval_seconds",
        "audio_tracks",
    ],
    &["id", "name"],
    &[],
    &["id"],
    &[
        "targets",
        "frames",
        "max_frames",
        "yolo",
        "source",
        "test_pattern",
        "media_source",
    ],
    &[
        "direction",
        "rung",
        "rtt_ms",
        "packet_loss_percent",
        "send_buffer_percent",
    ],
    &["id", "outcome", "now_ms"],
    &[
        "name",
        "pattern",
        "remove",
        "render",
        "date",
        "time",
        "scene_name",
        "profile",
        "title",
        "ext",
    ],
    &[
        "width",
        "height",
        "frame_rate",
        "buffer_frames",
        "preferred_format",
        "supported_formats",
        "publish",
        "source",
        "test_pattern",
        "media_source",
        "yolo",
    ],
    &[
        "chord", "binding", "focus", "remove", "trigger", "focused", "pressed",
    ],
    &[
        "id",
        "command",
        "failback",
        "promote_after_failures",
        "hold_ms",
    ],
];

#[test]
fn cli_drives_real_loopback_rtmp_srt_and_whip_fanout_and_redacts_secrets() {
    let scratch = Scratch::new("cli-loopback-fanout");
    let data = scratch.data();
    // Avoid debug-build CPU encoding latency/jitter under parallel test load
    // triggering mid-stream ABR SPS/avcC refreshes during this fixed-packet-count
    // wire-format loopback check (ABR step-down is tested in stream_health_e2e).
    for setting in [
        "stream_health.rtt_step_down_ms=60000",
        "stream_health.jitter_step_down_ms=60000",
        "stream_health.packet_loss_step_down_percent=100",
        "stream_health.send_buffer_step_down_percent=100",
    ] {
        let out = command(&data)
            .args(["--settings-set", setting])
            .output()
            .expect("configure stream_health threshold");
        assert!(
            out.status.success(),
            "{setting}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let rtmp_key = "sk_rtmp_live_9f3a7c1e5b";
    let srt_key = "sk_srt_backup_2d8e4a";
    let whip_key = "sk_whip_webrtc_7711bc";

    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["action"], json!("list"));
    assert_eq!(listing["count"], json!(0));
    assert_eq!(listing["targets"], json!([]));

    let (rtmp_port, rtmp_server) = spawn_loopback_rtmp_server(7);
    // 1 avcC config + 3 H.264 video (1 IDR + 2 P) + 4 Track 0 AAC-LC (kind 3)
    // + 4 Track 1 AAC-LC (kind 0x81) = 12 packets for audio_tracks=2!
    let (srt_port, srt_child) = spawn_srt_binary_listener(&data, srt_key, 12);
    let (whip_port, whip_server) = whip_loopback::spawn_loopback_whip_server(3);

    // 1. Add RTMP destination (320x180, audio_tracks: 2) pointing at the real loopback RTMP listener.
    let added = cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "main",
            "name": "main",
            "url": format!("rtmp://127.0.0.1:{rtmp_port}/live"),
            "stream_key": rtmp_key,
            "width": 320,
            "height": 180,
            "bitrate_kbps": 2500,
            "frame_rate": 30,
            "audio_tracks": 2
        }),
    );
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["target"]["id"], json!("main"));
    assert_eq!(added["target"]["protocol"], json!("rtmp"));
    assert_eq!(added["target"]["stream_key"], json!("[redacted]"));
    assert_eq!(added["target"]["has_stream_key"], json!(true));
    assert_eq!(added["target"]["state"], json!("disconnected"));
    assert_eq!(added["count"], json!(1));
    assert!(!added.to_string().contains(rtmp_key));

    // 2. Add SRT destination at a DISTINCT resolution (160x120) via two-argument CLI form
    //    pointing at the real `disc-library --transport-srt` UDP listener.
    let two_arg = command(&data)
        .args([
            "--streaming-outputs",
            "add",
            &json!({
                "id": "backup",
                "name": "backup",
                "url": format!("srt://127.0.0.1:{srt_port}"),
                "stream_key": srt_key,
                "width": 160,
                "height": 120,
                "frame_rate": 30,
                "audio_tracks": 2
            })
            .to_string(),
        ])
        .output()
        .expect("two-arg CLI runs");
    assert!(
        two_arg.status.success(),
        "{}",
        String::from_utf8_lossy(&two_arg.stderr)
    );
    let second: Value = serde_json::from_slice(&two_arg.stdout).unwrap();
    assert_eq!(second["target"]["id"], json!("backup"));
    assert_eq!(second["target"]["protocol"], json!("srt"));
    assert_eq!(second["count"], json!(2));
    assert!(!String::from_utf8_lossy(&two_arg.stdout).contains(srt_key));

    // 3. Add WHIP destination pointing at the real RFC 9725 loopback WHIP server.
    let third = cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "webrtc",
            "name": "webrtc",
            "url": format!("whip://127.0.0.1:{whip_port}/ingest"),
            "stream_key": whip_key,
            "width": 320,
            "height": 180,
            "frame_rate": 30,
            "audio_tracks": 2
        }),
    );
    assert_eq!(third["target"]["id"], json!("webrtc"));
    assert_eq!(third["target"]["protocol"], json!("whip"));
    assert_eq!(third["count"], json!(3));
    assert!(!third.to_string().contains(whip_key));

    // P0-1 security contract: studio.json, --settings-get, and --settings-describe
    // MUST NEVER contain plaintext stream keys; secrets live exclusively in the
    // owner-only secrets/streaming_outputs.keys store.
    let studio = fs::read_to_string(data.join("studio.json")).expect("state persisted");
    assert!(
        !studio.contains(rtmp_key) && !studio.contains(srt_key) && !studio.contains(whip_key),
        "studio.json leaked plaintext stream keys!"
    );
    let secret_file = data.join("secrets").join("streaming_outputs.keys");
    assert!(secret_file.is_file(), "owner-only secret store must exist");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&secret_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "secret store permissions must be 0600, got {:o}",
            mode
        );
    }
    let get_out = command(&data)
        .args(["--settings-get", "streaming_outputs"])
        .output()
        .expect("--settings-get runs");
    assert!(get_out.status.success());
    let get_text = String::from_utf8_lossy(&get_out.stdout);
    assert!(
        !get_text.contains(rtmp_key) && !get_text.contains(srt_key) && !get_text.contains(whip_key),
        "--settings-get leaked plaintext stream key!"
    );
    let desc_out = command(&data)
        .args(["--settings-describe"])
        .output()
        .expect("--settings-describe runs");
    assert!(desc_out.status.success());
    let desc_text = String::from_utf8_lossy(&desc_out.stdout);
    assert!(
        !desc_text.contains(rtmp_key)
            && !desc_text.contains(srt_key)
            && !desc_text.contains(whip_key),
        "--settings-describe leaked plaintext stream key!"
    );

    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(listing["count"], json!(3));
    let listing_str = listing.to_string();
    assert!(
        !listing_str.contains(rtmp_key)
            && !listing_str.contains(srt_key)
            && !listing_str.contains(whip_key)
    );

    // R5: Headless fan-out with no live studio frame, no media source, and
    // no explicit `test_pattern: true` MUST be refused instead of silently
    // broadcasting a synthetic test pattern!
    let no_source_err = cli_err(
        &data,
        json!({
            "action": "fanout",
            "targets": ["main"],
            "frames": 1
        }),
    );
    assert!(
        no_source_err.contains("test_pattern") || no_source_err.contains("No live studio"),
        "headless fanout without a source must truthfully refuse: {no_source_err}"
    );
    let no_vcam_source_err = cli_err(
        &data,
        json!({
            "action": "vcam",
            "width": 320,
            "height": 180,
            "publish": true
        }),
    );
    assert!(
        no_vcam_source_err.contains("test_pattern")
            || no_vcam_source_err.contains("No live studio"),
        "headless vcam publish without a source must truthfully refuse: {no_vcam_source_err}"
    );

    // 4. Fan-out 3 diagnostic frames simultaneously across ALL THREE real loopback sockets
    //    with distinct per-destination resolutions (320x180, 160x120, 320x180)!
    let big_frame_bytes = 320u64 * 180 * 3 / 2;
    let small_frame_bytes = 160u64 * 120 * 3 / 2;
    let fanout = cli_ok(
        &data,
        json!({
            "action": "fanout",
            "targets": ["main", {"id": "backup"}, "webrtc"],
            "frames": 3,
            "test_pattern": true
        }),
    );
    assert_eq!(fanout["action"], json!("fanout"));
    assert_eq!(fanout["video_source"], json!("test_pattern"));
    assert_eq!(fanout["diagnostic_test_pattern"], json!(true));
    assert_eq!(fanout["frames"], json!(3));
    assert_eq!(fanout["published"], json!(9), "{fanout}");
    assert_eq!(fanout["coverage_percent"], json!(100.0));
    assert_eq!(fanout["refused"], json!([]));
    assert_eq!(
        fanout["bytes"],
        json!(3 * big_frame_bytes + 3 * small_frame_bytes + 3 * big_frame_bytes)
    );
    assert!(fanout["wire_bytes"].as_u64().unwrap() > 0);
    assert_eq!(fanout["frames_published"], json!(9));
    assert_eq!(fanout["telemetry"]["samples"], json!(3));
    assert_eq!(fanout["targets"][0]["state"], json!("live"));
    assert_eq!(fanout["targets"][0]["frames_sent"], json!(3));
    assert_eq!(
        fanout["targets"][0]["bytes_sent"],
        json!(3 * big_frame_bytes)
    );
    assert_eq!(fanout["targets"][0]["codec"], json!("h264"));
    assert_eq!(
        fanout["targets"][0]["audio_source"],
        json!("digital_silence")
    );
    assert_eq!(fanout["targets"][0]["audio_tracks_configured"], json!(2));
    assert_eq!(fanout["targets"][0]["audio_tracks_transmitted"], json!(2));
    assert_eq!(fanout["targets"][1]["state"], json!("live"));
    assert_eq!(fanout["targets"][1]["frames_sent"], json!(3));
    assert_eq!(
        fanout["targets"][1]["bytes_sent"],
        json!(3 * small_frame_bytes)
    );
    assert_eq!(fanout["targets"][1]["audio_tracks_configured"], json!(2));
    assert_eq!(fanout["targets"][1]["audio_tracks_transmitted"], json!(2));
    assert_eq!(fanout["targets"][2]["state"], json!("live"));
    assert_eq!(fanout["targets"][2]["frames_sent"], json!(3));
    assert_eq!(
        fanout["targets"][2]["bytes_sent"],
        json!(3 * big_frame_bytes)
    );
    assert_eq!(fanout["targets"][2]["audio_tracks_configured"], json!(2));
    assert_eq!(fanout["targets"][2]["audio_tracks_transmitted"], json!(1));
    let fanout_str = fanout.to_string();
    assert!(
        !fanout_str.contains(rtmp_key)
            && !fanout_str.contains(srt_key)
            && !fanout_str.contains(whip_key)
    );

    // Verify wire bytes received by the loopback RTMP server (real H.264 IDR + P-frames + AAC-LC audio)!
    let rtmp_cap = rtmp_server.join().expect("RTMP server thread finishes");
    assert_eq!(rtmp_cap.app, "live");
    assert!(
        rtmp_cap.tc_url.starts_with("rtmp://127.0.0.1:"),
        "RTMP connect tcUrl must carry rtmp:// scheme: {}",
        rtmp_cap.tc_url
    );
    assert_eq!(
        rtmp_cap.published_key, rtmp_key,
        "RTMP publish command carried the real stream key on the wire"
    );
    assert_eq!(
        rtmp_cap.video_messages.len(),
        4,
        "1 AVC sequence header + 3 real H.264 coded video frames"
    );
    assert_eq!(rtmp_cap.video_messages[0].0, 7, "assigned RTMP stream id");
    assert_eq!(
        &rtmp_cap.video_messages[0].2[..2],
        &[0x17, 0x00],
        "FLV AVC sequence header"
    );
    assert_eq!(
        rtmp_cap.video_messages[0].2[5], 0x01,
        "AVCDecoderConfigurationRecord v1"
    );
    assert_eq!(
        &rtmp_cap.video_messages[1].2[..2],
        &[0x17, 0x01],
        "Frame 0 must be FLV AVC IDR keyframe"
    );
    assert_eq!(
        rtmp_cap.video_messages[1].2[9] & 0x1F,
        5,
        "Frame 0 must carry H.264 IDR slice NAL type 5"
    );
    for msg in &rtmp_cap.video_messages[2..] {
        assert_eq!(msg.0, 7);
        assert!(
            matches!(&msg.2[..2], &[0x17, 0x01] | &[0x27, 0x01]),
            "RealH264Encoder emits valid AVC IDR or inter P-frame FLV tag"
        );
        let nal_type = msg.2[9] & 0x1F;
        assert!(
            nal_type == 1 || nal_type == 5,
            "Expected H.264 coded slice NAL type 1 (P) or 5 (IDR), got {nal_type}"
        );
    }
    assert!(
        rtmp_cap.audio_messages.len() >= 4,
        "RTMP stream with audio_tracks=2 must carry Track 0 AAC + Track 1 Enhanced RTMP v2 multitrack AAC, got {}",
        rtmp_cap.audio_messages.len()
    );
    assert!(
        rtmp_cap.connect_has_fourcc && rtmp_cap.connect_payload.windows(4).any(|w| w == b"mp4a"),
        "RTMP connect with audio_tracks=2 must announce mp4a in fourCcList"
    );
    assert_eq!(
        &rtmp_cap.audio_messages[0].2[..2],
        &[0xAF, 0x00],
        "FLV AAC AudioSpecificConfig (Track 0)"
    );
    assert_eq!(
        &rtmp_cap.audio_messages[1].2[..2],
        &[0xAF, 0x01],
        "FLV AAC-LC raw frame (Track 0)"
    );
    assert!(
        rtmp_cap.audio_messages.iter().any(|(_, _, p)| {
            p.len() >= 7 && p[0] == 0x95 && p[1] == 0x00 && &p[2..6] == b"mp4a" && p[6] == 1
        }),
        "RTMP stream with audio_tracks=2 must emit Enhanced RTMP v2 Multitrack SequenceStart for track 1"
    );
    assert!(
        rtmp_cap.audio_messages.iter().any(|(_, _, p)| {
            p.len() >= 7 && p[0] == 0x95 && p[1] == 0x01 && &p[2..6] == b"mp4a" && p[6] == 1
        }),
        "RTMP stream with audio_tracks=2 must emit Enhanced RTMP v2 Multitrack CodedFrames for track 1"
    );

    // Verify wire packets received by `disc-library --transport-srt` `LiveLink`!
    let srt_out = srt_child
        .wait_with_output()
        .expect("SRT listener binary exits");
    assert!(
        srt_out.status.success(),
        "SRT binary listener failed: {}",
        String::from_utf8_lossy(&srt_out.stderr)
    );
    let srt_json: Value = serde_json::from_slice(&srt_out.stdout).expect("SRT receipt JSON");
    let srt_packets = srt_json["packets"].as_array().expect("SRT packets array");
    assert_eq!(
        srt_packets.len(),
        12,
        "1 avcC + 3 H.264 video + 4 Track 0 AAC-LC + 4 Track 1 AAC-LC packets"
    );
    assert_eq!(srt_packets[0]["kind"], json!(0));
    let avcc = base64::engine::general_purpose::STANDARD
        .decode(srt_packets[0]["payload_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(avcc[0], 0x01, "AVCDecoderConfigurationRecord version 1");
    let srt_video_pkts: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(1) || p["kind"] == json!(2))
        .collect();
    let srt_audio_t0_pkts: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(3))
        .collect();
    let srt_audio_t1_pkts: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(0x81))
        .collect();
    assert_eq!(srt_video_pkts.len(), 3, "3 H.264 Annex-B video packets");
    assert_eq!(srt_audio_t0_pkts.len(), 4, "4 Track 0 AAC-LC audio packets");
    assert_eq!(
        srt_audio_t1_pkts.len(),
        4,
        "4 Track 1 auxiliary AAC-LC audio packets"
    );
    let first_srt_vid = base64::engine::general_purpose::STANDARD
        .decode(srt_video_pkts[0]["payload_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(&first_srt_vid[..4], &[0, 0, 0, 1], "Annex-B start code");
    assert_eq!(first_srt_vid[4] & 0x1F, 7, "Keyframe starts with SPS NAL");
    assert!(
        first_srt_vid
            .windows(5)
            .any(|w| w[..4] == [0, 0, 0, 1] && (w[4] & 0x1F) == 8),
        "Annex-B PPS present"
    );
    assert!(
        first_srt_vid
            .windows(5)
            .any(|w| w[..4] == [0, 0, 0, 1] && (w[4] & 0x1F) == 5),
        "Annex-B IDR slice present"
    );

    // Verify wire RFC 9725 WHIP handshake (chunked SDP answer + ICE/STUN + DTLS 1.2 + SRTP + DELETE)!
    let whip_cap = whip_server.join().expect("WHIP server thread finishes");
    assert_eq!(whip_cap.offer_auth, format!("Bearer {whip_key}"));
    assert!(
        whip_cap.offer_sdp.contains("a=ice-ufrag:"),
        "RFC 9725 SDP offer carries ICE ufrag"
    );
    assert!(
        whip_cap.offer_sdp.contains("a=fingerprint:sha-256 "),
        "RFC 9725 SDP offer carries DTLS fingerprint"
    );
    assert!(whip_cap.offer_sdp.contains("a=rtpmap:96 H264/90000"));
    assert!(whip_cap.offer_sdp.contains("a=rtpmap:111 opus/48000/2"));
    assert!(
        whip_cap.video_rtp_packets.len() >= 3,
        "RFC 9725 WHIP server decrypted {} H.264 SRTP video packets",
        whip_cap.video_rtp_packets.len()
    );
    assert!(
        !whip_cap.audio_rtp_packets.is_empty(),
        "RFC 9725 WHIP server must decrypt Opus SRTP audio packets"
    );
    assert!(
        whip_cap.deleted,
        "WHIP session sent RFC 9725 DELETE teardown"
    );

    // 5. Partial-failure isolation vs all-unreachable refusal (zero fake success!).
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_port = closed_listener.local_addr().unwrap().port();
    drop(closed_listener);
    let dead_key = "sk_dead_secret_0099";
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "dead",
            "name": "dead",
            "url": format!("rtmp://127.0.0.1:{closed_port}/live"),
            "stream_key": dead_key,
            "width": 320,
            "height": 180
        }),
    );
    let all_dead_err = cli_err(
        &data,
        json!({"action": "fanout", "targets": ["dead"], "frames": 2, "test_pattern": true}),
    );
    assert!(
        all_dead_err.contains("delivered 0 frames"),
        "unreachable single destination must fail instead of faking success: {all_dead_err}"
    );
    assert!(
        !all_dead_err.contains(dead_key),
        "error output must redact stream key: {all_dead_err}"
    );

    let (rtmp_port_2, rtmp_server_2) = spawn_loopback_rtmp_server(3);
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "live2",
            "name": "live2",
            "url": format!("rtmp://127.0.0.1:{rtmp_port_2}/live"),
            "stream_key": rtmp_key,
            "width": 320,
            "height": 180
        }),
    );
    let partial = cli_ok(
        &data,
        json!({"action": "fanout", "targets": ["live2", "dead"], "frames": 2, "test_pattern": true}),
    );
    assert_eq!(partial["published"], json!(2));
    assert_eq!(partial["coverage_percent"], json!(50.0));
    assert_eq!(partial["refused"].as_array().unwrap().len(), 1);
    assert_eq!(partial["refused"][0]["id"], json!("dead"));
    assert!(!partial.to_string().contains(dead_key));
    let cap2 = rtmp_server_2.join().unwrap();
    assert_eq!(cap2.video_messages.len(), 3, "1 seq header + 2 IDR frames");

    // 6. Rate ladder, reconnect backoff, recording template, virtual camera, and hotkeys.
    let status = cli_ok(&data, json!({"action": "status"}));
    assert_eq!(status["count"], json!(5));
    assert_eq!(status["ladder"]["rungs"], json!([1000, 2000, 4000, 8000]));
    // The dead destination's refusal marked the last fan-out congested, so
    // the automatic adaptation already walked the ladder down to the bottom
    // rung before any manual rate_step runs.
    assert_eq!(status["ladder"]["rung"], json!(0));
    assert_eq!(status["reconnect"]["max_attempts"], json!(null));
    assert_eq!(status["reconnect"]["initial_delay_ms"], json!(1000));
    assert_eq!(status["reconnect"]["growth"], json!(2.0));

    let one = cli_ok(&data, json!({"action": "status", "id": "main"}));
    assert_eq!(one["target"]["id"], json!("main"));
    assert_eq!(one["target"]["frames_sent"], json!(3));

    let down = cli_ok(&data, json!({"action": "rate_step", "direction": "down"}));
    assert_eq!(down["previous_rung"], json!(0));
    assert_eq!(down["rung"], json!(0));
    assert_eq!(down["bitrate_kbps"], json!(1000));
    assert_eq!(down["decision"]["decision"], json!("unchanged"));

    let up = cli_ok(&data, json!({"action": "rate_step", "direction": "up"}));
    assert_eq!(up["rung"], json!(1));
    assert_eq!(up["bitrate_kbps"], json!(2000));
    assert_eq!(up["decision"]["decision"], json!("stepped_up"));

    let sampled = cli_ok(
        &data,
        json!({
            "action": "rate_step",
            "rtt_ms": 420,
            "packet_loss_percent": 7.5,
            "send_buffer_percent": 85.0
        }),
    );
    assert_eq!(sampled["rung"], json!(0));
    assert_eq!(sampled["decision"]["decision"], json!("stepped_down"));

    let pinned = cli_ok(&data, json!({"action": "rate_step", "rung": 3}));
    assert_eq!(pinned["rung"], json!(3));
    assert_eq!(pinned["bitrate_kbps"], json!(8000));

    let failed_1 = cli_ok(
        &data,
        json!({"action": "reconnect", "id": "main", "outcome": "failure", "now_ms": 5000}),
    );
    assert_eq!(failed_1["state"], json!("reconnecting"));
    assert_eq!(failed_1["attempts"], json!(1));
    let delay_1 = failed_1["delay_ms"].as_u64().unwrap();
    assert!((800..=1000).contains(&delay_1), "delay_1={delay_1}");
    assert_eq!(failed_1["at_ms"], json!(5000 + delay_1));

    let failed_2 = cli_ok(
        &data,
        json!({"action": "reconnect", "id": "main", "outcome": "failure", "now_ms": 7000}),
    );
    assert_eq!(failed_2["attempts"], json!(2));
    let delay_2 = failed_2["delay_ms"].as_u64().unwrap();
    assert!((1600..=2000).contains(&delay_2), "delay_2={delay_2}");

    let recovered = cli_ok(
        &data,
        json!({"action": "reconnect", "id": "main", "outcome": "success"}),
    );
    assert_eq!(recovered["state"], json!("live"));
    assert_eq!(recovered["attempts"], json!(0));

    let saved = cli_ok(
        &data,
        json!({
            "action": "record_template",
            "name": "show",
            "pattern": "{date}_{scene}_{profile}.{ext}"
        }),
    );
    assert_eq!(saved["template"]["name"], json!("show"));
    assert_eq!(saved["count"], json!(1));

    let rendered = cli_ok(
        &data,
        json!({
            "action": "record_template",
            "name": "show",
            "render": true,
            "date": "2026-12-21",
            "scene_name": "launch",
            "profile": "1080p",
            "ext": "mp4"
        }),
    );
    assert_eq!(rendered["rendered"], json!("2026-12-21_launch_1080p.mp4"));

    let camera = cli_ok(
        &data,
        json!({
            "action": "vcam",
            "width": 1280,
            "height": 720,
            "frame_rate": 25,
            "supported_formats": ["i420", {"format": "nv12"}],
            "publish": true,
            "test_pattern": true
        }),
    );
    assert_eq!(camera["published"], json!(true));
    assert_eq!(camera["accepted"], json!(true));
    assert!(camera["ring_depth"].as_u64().unwrap() >= 1);
    assert!(camera["frames_published"].as_u64().unwrap() >= 1);
    assert!(camera["sink_kind"].as_str().is_some());
    assert!(camera["sink_status"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    assert!(camera["os_sink_active"].is_boolean());
    assert_eq!(camera["vcam"]["width"], json!(1280));
    assert_eq!(camera["vcam"]["height"], json!(720));

    // P1-3: focus:"focused" hotkey succeeds on focused trigger with real state change,
    // and truthfully refuses when focused:false.
    let bound = cli_ok(
        &data,
        json!({
            "action": "hotkey",
            "chord": "F13",
            "binding": "toggle-record",
            "focus": "focused"
        }),
    );
    assert_eq!(bound["bound"]["chord"], json!("f13"));
    assert_eq!(bound["bound"]["focus"], json!("focused"));
    assert_eq!(bound["count"], json!(1));

    let triggered = cli_ok(
        &data,
        json!({"action": "hotkey", "chord": "F13", "trigger": true}),
    );
    assert_eq!(triggered["acted"], json!(true));
    assert_eq!(triggered["focused"], json!(true));
    assert_eq!(triggered["dispatched"]["recording_active"], json!(true));

    let blocked = cli_ok(
        &data,
        json!({"action": "hotkey", "chord": "F13", "trigger": true, "focused": false}),
    );
    assert_eq!(blocked["acted"], json!(false));
    assert_eq!(blocked["focused"], json!(false));
    assert_eq!(blocked["blocked_by_focus"], json!(true));

    let unbound = cli_ok(
        &data,
        json!({"action": "hotkey", "chord": "F13", "remove": true}),
    );
    assert_eq!(unbound["count"], json!(0));

    let removed = cli_ok(&data, json!({"action": "remove", "name": "dead"}));
    assert_eq!(removed["removed"]["id"], json!("dead"));
    assert_eq!(removed["count"], json!(4));
}

#[test]
fn the_whips_scheme_opens_tls_even_on_loopback_non_443_port() {
    let scratch = Scratch::new("whips-tls");
    let data = scratch.data();
    seed_settings(&data);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("the product connects");
        let mut head = [0u8; 5];
        let read = stream.read(&mut head).unwrap_or(0);
        head[..read].to_vec()
    });

    let token = "sk_whips_tls_token_8822";
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "secure-whip",
            "name": "secure-whip",
            "url": format!("whips://127.0.0.1:{port}/ingest"),
            "stream_key": token,
            "width": 160,
            "height": 120
        }),
    );
    let err = cli_err(
        &data,
        json!({"action": "fanout", "targets": ["secure-whip"], "frames": 1, "test_pattern": true}),
    );
    assert!(err.contains("delivered 0 frames"), "{err}");
    assert!(!err.contains(token), "token must be redacted: {err}");
    let head = peer.join().expect("peer thread");
    assert!(head.len() >= 3, "sent {} bytes", head.len());
    assert_eq!(
        head[0], 0x16,
        "whips:// must open TLS handshake record even on loopback non-443: {head:?}"
    );
    assert_eq!(head[1], 0x03, "TLS version byte: {head:?}");
}

#[test]
fn concurrent_streaming_outputs_add_and_fanout_do_not_clobber_studio_state() {
    let scratch = Scratch::new("concurrent-lock");
    let data = scratch.data();
    seed_settings(&data);

    let (rtmp_port, rtmp_server) = spawn_loopback_rtmp_server(11);
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "live0",
            "name": "live0",
            "url": format!("rtmp://127.0.0.1:{rtmp_port}/live"),
            "stream_key": "sk_concurrent_live0",
            "width": 160,
            "height": 120,
            "audio_tracks": 0
        }),
    );

    let data_f = data.clone();
    let fanout_handle = thread::spawn(move || {
        cli_ok(
            &data_f,
            json!({"action": "fanout", "targets": ["live0"], "frames": 2, "test_pattern": true}),
        )
    });

    let mut add_handles = Vec::new();
    for idx in 1..=4 {
        let d = data.clone();
        add_handles.push(thread::spawn(move || {
            cli_ok(
                &d,
                json!({
                    "action": "add",
                    "id": format!("peer{idx}"),
                    "name": format!("peer{idx}"),
                    "url": format!("rtmp://127.0.0.1:{}/live", 19000 + idx),
                    "stream_key": format!("sk_concurrent_peer_{idx}")
                }),
            )
        }));
    }

    let fanout = fanout_handle.join().expect("fanout thread");
    assert_eq!(fanout["published"], json!(2));
    for h in add_handles {
        let added = h.join().expect("add thread");
        assert_eq!(added["action"], json!("add"));
    }
    let _ = rtmp_server.join().unwrap();

    // Every single concurrent addition plus live0's fanout counters must survive!
    let listing = cli_ok(&data, json!({"action": "list"}));
    assert_eq!(
        listing["count"],
        json!(5),
        "all 5 destinations must survive concurrent add + fanout: {listing}"
    );
    let live0 = cli_ok(&data, json!({"action": "status", "id": "live0"}));
    assert_eq!(live0["target"]["frames_sent"], json!(2));

    let studio_text = fs::read_to_string(data.join("studio.json")).unwrap();
    assert!(!studio_text.contains("sk_concurrent_"));
}

#[test]
fn the_rtmps_transport_opens_a_tls_session_with_the_peer() {
    let scratch = Scratch::new("rtmps-tls");
    let data = scratch.data();
    seed_settings(&data);

    // A plain TCP peer that records the first bytes the product sends. It is
    // not a TLS server, so the handshake can never complete; the bytes it
    // sees prove that RTMPS opened a TLS session rather than a clear-text
    // socket.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let peer = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("the product connects");
        let mut head = [0u8; 5];
        let read = stream.read(&mut head).unwrap_or(0);
        head[..read].to_vec()
    });

    let key = "sk_rtmps_secret_4471";
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "secure",
            "name": "secure",
            "url": format!("rtmps://127.0.0.1:{port}/live"),
            "stream_key": key,
            "width": 320,
            "height": 180
        }),
    );

    let err = cli_err(
        &data,
        json!({"action": "fanout", "targets": ["secure"], "frames": 1, "test_pattern": true}),
    );
    assert!(
        err.contains("delivered 0 frames"),
        "a peer that is not a TLS server cannot take the picture: {err}"
    );
    assert!(
        !err.contains("refuses unencrypted TCP fallback"),
        "RTMPS is no longer refused as a transport the product cannot carry: {err}"
    );
    assert!(
        !err.contains(key),
        "error output must redact the stream key: {err}"
    );

    let head = peer.join().expect("the peer thread finishes");
    assert!(
        head.len() >= 3,
        "the product sent {} bytes to the peer",
        head.len()
    );
    assert_eq!(
        head[0], 0x16,
        "the product opened a TLS handshake record, not a clear-text RTMP handshake: {head:?}"
    );
    assert_eq!(
        head[1], 0x03,
        "the TLS record carries the legacy version byte: {head:?}"
    );
}

#[test]
fn the_served_surface_and_the_studio_client_drive_real_loopback_streams() {
    let scratch = Scratch::new("served-loopback");
    let data = scratch.data();
    seed_settings(&data);
    let server = server(&data);
    let port = server.port;

    // 1. Served schema enforces additionalProperties: false at top-level and nested rows.
    let tools = server.tools();
    let operation = tools["tools"]
        .as_array()
        .expect("catalogue list")
        .iter()
        .find(|tool| tool["name"] == "streaming_outputs")
        .expect("streaming_outputs is served");
    let schema = &operation["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("action enum");
    assert_eq!(actions.len(), ACTIONS.len());
    for (position, action) in ACTIONS.iter().enumerate() {
        assert_eq!(actions[position], json!(action));
    }
    assert_eq!(schema["properties"]["stream_key"]["type"], json!("string"));
    assert_eq!(schema["properties"]["stream_key"]["writeOnly"], json!(true));
    assert_eq!(
        schema["properties"]["targets"]["items"]["additionalProperties"],
        json!(false)
    );
    assert_eq!(
        schema["properties"]["supported_formats"]["items"]["additionalProperties"],
        json!(false)
    );

    // 2. Real loopback RTMP + SRT fan-out driven across CLI, MCP tools/call, direct JSON-RPC, and --studio!
    let (rtmp_port, rtmp_server) = spawn_loopback_rtmp_server(9);
    let srt_secret = "sk_served_srt_91aa";
    let (srt_port, srt_child) = spawn_srt_binary_listener(&data, srt_secret, 3);

    let added = cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "main",
            "name": "main",
            "url": format!("rtmp://127.0.0.1:{rtmp_port}/live"),
            "stream_key": "sk_served_71ab",
            "width": 160,
            "height": 120
        }),
    );
    assert_eq!(added["count"], json!(1));

    let second = server.call(
        "streaming_outputs",
        json!({"input": {
            "action": "add",
            "id": "backup",
            "name": "backup",
            "url": format!("srt://127.0.0.1:{srt_port}"),
            "stream_key": srt_secret,
            "width": 160,
            "height": 120,
            "audio_tracks": 0
        }}),
    );
    assert_eq!(second["count"], json!(2));
    assert!(!second.to_string().contains(srt_secret));

    // Verify P0-1 redaction across MCP settings_get, JSON-RPC settings.get & settings.describe!
    let mcp_get = server.call("settings_get", json!({"key": "streaming_outputs"}));
    assert!(!mcp_get.to_string().contains("sk_served_71ab"));
    assert!(!mcp_get.to_string().contains(srt_secret));
    let rpc_get = server.rpc("settings.get", json!({"key": "streaming_outputs"}));
    assert!(!rpc_get.to_string().contains("sk_served_71ab"));
    assert!(!rpc_get.to_string().contains(srt_secret));
    let rpc_desc = server.rpc("settings.describe", json!({}));
    assert!(!rpc_desc.to_string().contains("sk_served_71ab"));
    assert!(!rpc_desc.to_string().contains(srt_secret));

    // Verify P1-3 live studio hotkey dispatch via MCP!
    server.call(
        "streaming_outputs",
        json!({"action": "hotkey", "chord": "F14", "binding": "push-to-mute", "focus": "focused"}),
    );
    let hk_live = server.call(
        "streaming_outputs",
        json!({"action": "hotkey", "chord": "F14", "trigger": true}),
    );
    assert_eq!(hk_live["acted"], json!(true));
    assert_eq!(hk_live["live_studio"], json!(true));
    assert_eq!(hk_live["audio_state"]["muted"], json!(true));
    let hk_rel = server.call(
        "streaming_outputs",
        json!({"action": "hotkey", "chord": "F14", "trigger": true, "pressed": false}),
    );
    assert_eq!(hk_rel["acted"], json!(true));
    assert_eq!(hk_rel["audio_state"]["muted"], json!(false));

    // Verify P1-3 persistent live vcam publish over MCP retains frames across calls!
    let vc1 = server.call(
        "streaming_outputs",
        json!({"action": "vcam", "width": 320, "height": 180, "frame_rate": 30, "publish": true, "test_pattern": true}),
    );
    assert_eq!(vc1["published"], json!(true));
    assert_eq!(vc1["ring_depth"], json!(1));
    thread::sleep(Duration::from_millis(50));
    let vc2 = server.call(
        "streaming_outputs",
        json!({"action": "vcam", "publish": true, "test_pattern": true}),
    );
    assert_eq!(vc2["published"], json!(true));
    assert_eq!(
        vc2["ring_depth"],
        json!(2),
        "persistent vcam ring must retain frames across calls"
    );
    assert_eq!(vc2["frames_published"], json!(2));

    // Avoid debug-build CPU encoding latency/jitter under parallel test load
    // triggering mid-stream ABR SPS/avcC refreshes during this fixed-packet-count
    // loopback check (ABR step-down is tested in stream_health_e2e).
    server.call(
        "settings_set",
        json!({"key": "stream_health.rtt_step_down_ms", "value": 60000.0}),
    );
    server.call(
        "settings_set",
        json!({"key": "stream_health.jitter_step_down_ms", "value": 60000.0}),
    );
    server.call(
        "settings_set",
        json!({"key": "stream_health.packet_loss_step_down_percent", "value": 100.0}),
    );
    server.call(
        "settings_set",
        json!({"key": "stream_health.send_buffer_step_down_percent", "value": 100.0}),
    );

    // Direct JSON-RPC method call ("method": "streaming_outputs") fans out 2 real frames!
    let direct_fanout = server.rpc(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["main", "backup"], "frames": 2, "test_pattern": true}),
    );
    assert_eq!(direct_fanout["published"], json!(4), "{direct_fanout}");
    assert_eq!(direct_fanout["coverage_percent"], json!(100.0));
    assert!(!direct_fanout.to_string().contains("sk_served_71ab"));
    assert!(!direct_fanout.to_string().contains(srt_secret));

    let rtmp_cap = rtmp_server.join().unwrap();
    assert_eq!(rtmp_cap.published_key, "sk_served_71ab");
    assert_eq!(rtmp_cap.video_messages.len(), 3);

    let srt_out = srt_child.wait_with_output().unwrap();
    assert!(srt_out.status.success());
    let srt_json: Value = serde_json::from_slice(&srt_out.stdout).unwrap();
    assert_eq!(srt_json["packets"].as_array().unwrap().len(), 3);

    // The --studio client drives the same operation over the same server.
    let connection = data.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{}\n", server.key)).unwrap();
    let studio = command(&data)
        .args([
            "--studio",
            connection.to_str().unwrap(),
            "streaming_outputs",
            r#"{"action":"status"}"#,
        ])
        .output()
        .expect("studio client runs");
    assert!(
        studio.status.success(),
        "{}",
        String::from_utf8_lossy(&studio.stderr)
    );
    let status: Value = serde_json::from_slice(&studio.stdout).unwrap();
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["count"], json!(2));
    assert_eq!(status["live_count"], json!(2));
    assert!(!String::from_utf8_lossy(&studio.stdout).contains("sk_served_71ab"));

    for id in ["main", "backup"] {
        let removed = server.call("streaming_outputs", json!({"action": "remove", "id": id}));
        assert_eq!(removed["removed"]["id"], json!(id));
    }
    assert_eq!(cli_ok(&data, json!({"action": "list"}))["count"], json!(0));
}

#[test]
fn strict_validation_rejects_bad_inputs_across_cli_mcp_and_settings() {
    let scratch = Scratch::new("strict-validation");
    let data = scratch.data();
    seed_settings(&data);
    let server = server(&data);

    // Seed one valid destination and one valid template so action-level negative checks
    // run against populated state and we can verify state is never mutated on refusal.
    cli_ok(
        &data,
        json!({
            "action": "add",
            "id": "main",
            "name": "main",
            "url": "rtmp://127.0.0.1:1935/live",
            "stream_key": "sk_valid_seed"
        }),
    );
    cli_ok(
        &data,
        json!({
            "action": "record_template",
            "name": "clip",
            "pattern": "{date}_{title}.{ext}"
        }),
    );
    let baseline_state = fs::read_to_string(data.join("studio.json")).unwrap();

    // 1. Unknown top-level fields, per-action disallowed fields, mixed input+direct, and null/unknown actions.
    let direct_bogus = server.fails("streaming_outputs", json!({"action": "list", "bogus": 1}));
    assert!(
        direct_bogus.contains("Unknown streaming_outputs field") && direct_bogus.contains("bogus"),
        "{direct_bogus}"
    );

    let rpc_bogus = server.raw_rpc("streaming_outputs", json!({"action": "list", "bogus": 1}));
    assert_eq!(rpc_bogus["error"]["code"], json!(-32602), "{rpc_bogus}");

    let mixed_err = server.fails(
        "streaming_outputs",
        json!({"input": {"action": "list"}, "id": "main"}),
    );
    assert!(
        mixed_err.contains("Use either input or direct operation arguments"),
        "{mixed_err}"
    );

    let per_action_err = server.fails(
        "streaming_outputs",
        json!({"action": "list", "url": "rtmp://127.0.0.1:1935/live"}),
    );
    assert!(
        per_action_err.contains("does not read the field(s) 'url'"),
        "{per_action_err}"
    );

    let wrapped_bogus = server.fails(
        "streaming_outputs",
        json!({"input": {"action": "list", "bogus": 1}}),
    );
    assert!(
        wrapped_bogus.contains("does not read the field(s) 'bogus'"),
        "{wrapped_bogus}"
    );

    for null_action in [
        cli_err(&data, json!({"action": null})),
        server.fails("streaming_outputs", json!({"action": null})),
        server.fails("streaming_outputs", json!({"input": {"action": null}})),
    ] {
        assert!(
            null_action.to_ascii_lowercase().contains("action"),
            "{null_action}"
        );
    }

    // 2. Reject unknown nested JSON fields in request arrays (fanout.targets & vcam.supported_formats),
    //    out-of-range/negative/zero/odd/fractional numbers, protocol mismatches, and '..' path traversal!
    let bad_requests = [
        // Unknown nested object fields
        json!({"action": "fanout", "targets": [{"id": "main", "extra": 1}]}),
        json!({"action": "fanout", "targets": [{"id": 123}]}),
        json!({"action": "fanout", "targets": []}),
        json!({"action": "vcam", "supported_formats": [{"format": "i420", "extra": true}]}),
        json!({"action": "vcam", "supported_formats": [{"format": 99}]}),
        json!({"action": "vcam", "supported_formats": []}),
        // Out-of-range, negative, zero, odd, or fractional numbers (never silently clamped!)
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "bitrate_kbps": 0}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "bitrate_kbps": -500}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "bitrate_kbps": 5_000_000}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "width": 0, "height": 1080}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "width": -1920, "height": 1080}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "width": 1921, "height": 1080}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "width": 1920}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "width": 65536, "height": 65536}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "frame_rate": 0}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:1935/live", "frame_rate": 5000}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:0/live"}),
        json!({"action": "add", "name": "bad1", "url": "rtmp://127.0.0.1:99999/live"}),
        json!({"action": "add", "name": "bad1", "url": "srt://127.0.0.1:9000", "protocol": "rtmp"}),
        json!({"action": "fanout", "targets": ["main"], "frames": 0}),
        json!({"action": "fanout", "targets": ["main"], "frames": -1}),
        json!({"action": "fanout", "targets": ["main"], "frames": 50_000}),
        json!({"action": "rate_step", "rung": -1}),
        json!({"action": "rate_step", "rung": 99}),
        json!({"action": "rate_step", "rtt_ms": -10, "packet_loss_percent": 1.0, "send_buffer_percent": 10.0}),
        json!({"action": "rate_step", "rtt_ms": 12.5, "packet_loss_percent": 1.0, "send_buffer_percent": 10.0}),
        json!({"action": "rate_step", "rtt_ms": 50, "packet_loss_percent": -0.1, "send_buffer_percent": 10.0}),
        json!({"action": "rate_step", "rtt_ms": 50, "packet_loss_percent": 100.5, "send_buffer_percent": 10.0}),
        json!({"action": "rate_step", "rtt_ms": 50, "packet_loss_percent": 1.0, "send_buffer_percent": -5.0}),
        json!({"action": "rate_step", "rtt_ms": 50, "packet_loss_percent": 1.0, "send_buffer_percent": 120.0}),
        json!({"action": "reconnect", "id": "main", "now_ms": -1}),
        json!({"action": "vcam", "width": -640}),
        json!({"action": "vcam", "width": 641}),
        json!({"action": "vcam", "frame_rate": 0}),
        json!({"action": "vcam", "buffer_frames": 0}),
        json!({"action": "vcam", "buffer_frames": -4}),
        json!({"action": "vcam", "buffer_frames": 99999}),
        // Non-string values on optional text fields
        json!({"action": "status", "id": 123}),
        json!({"action": "remove", "id": true}),
        json!({"action": "hotkey", "chord": 42}),
        json!({"action": "record_template", "name": 42}),
        json!({"action": "record_template", "name": "clip", "render": true, "title": 99}),
        // '..' path traversal across templates, tokens, names, ids, and URLs
        json!({"action": "record_template", "name": "evil", "pattern": ".."}),
        json!({"action": "record_template", "name": "evil", "pattern": "../{title}.{ext}"}),
        json!({"action": "record_template", "name": "evil", "pattern": "{title}..{ext}"}),
        json!({"action": "record_template", "name": "evil", "pattern": "C:{title}.{ext}"}),
        json!({"action": "record_template", "name": "../evil", "pattern": "{title}.{ext}"}),
        json!({"action": "record_template", "name": "clip", "render": true, "date": "2026-12-21", "title": ".."}),
        json!({"action": "record_template", "name": "clip", "render": true, "date": "2026-12-21", "title": "../escape"}),
        json!({"action": "record_template", "name": "clip", "render": true, "date": "2026-12-21", "title": "..\\escape"}),
        json!({"action": "add", "id": "../escape", "name": "ok", "url": "rtmp://127.0.0.1:1935/live"}),
        json!({"action": "add", "id": "ok2", "name": "../escape", "url": "rtmp://127.0.0.1:1935/live"}),
        json!({"action": "add", "id": "ok2", "name": "ok2", "url": "rtmp://127.0.0.1:1935/live/../secret"}),
        json!({"action": "add", "id": "ok2", "name": "ok2", "url": "whip://127.0.0.1:8080/whip/../../admin"}),
    ];

    for bad in &bad_requests {
        let cli_msg = cli_err(&data, bad.clone());
        assert!(!cli_msg.trim().is_empty(), "CLI must reject {bad}");
        let mcp_direct = server.fails("streaming_outputs", bad.clone());
        assert!(
            !mcp_direct.trim().is_empty(),
            "MCP direct must reject {bad}"
        );
        let mcp_wrapped = server.fails("streaming_outputs", json!({"input": bad}));
        assert!(
            !mcp_wrapped.trim().is_empty(),
            "MCP wrapped must reject {bad}"
        );
    }

    // Raw JSON with NaN/Infinity tokens is also rejected on CLI and wrapped JSON-text MCP.
    for non_finite in [
        r#"{"action":"rate_step","rtt_ms":10,"packet_loss_percent":NaN,"send_buffer_percent":10.0}"#,
        r#"{"action":"rate_step","rtt_ms":10,"packet_loss_percent":Infinity,"send_buffer_percent":10.0}"#,
        r#"{"action":"rate_step","rtt_ms":10,"packet_loss_percent":1.0,"send_buffer_percent":-Infinity}"#,
    ] {
        let err = cli_args_err(&data, &["--streaming-outputs", non_finite]);
        assert!(!err.trim().is_empty(), "CLI must reject {non_finite}");
        let mcp_err = server.fails("streaming_outputs", json!({"input": non_finite}));
        assert!(!mcp_err.trim().is_empty(), "MCP must reject {non_finite}");
    }

    // 3. Existing-file and symlink (including dangling symlink!) overwrite rejection on record_template!
    let existing_target = data.join("2026-12-21_existing.mp4");
    fs::write(&existing_target, b"protected media bytes").unwrap();
    let overwrite_err = cli_err(
        &data,
        json!({
            "action": "record_template",
            "name": "clip",
            "render": true,
            "date": "2026-12-21",
            "title": "existing",
            "ext": "mp4"
        }),
    );
    assert!(
        overwrite_err.contains("already exists"),
        "existing recording output must be refused: {overwrite_err}"
    );
    assert_eq!(
        fs::read(&existing_target).unwrap(),
        b"protected media bytes"
    );

    #[cfg(unix)]
    {
        let dangling_link = data.join("2026-12-21_dangling.mp4");
        std::os::unix::fs::symlink(data.join("nonexistent-target.mp4"), &dangling_link).unwrap();
        let symlink_err = server.fails(
            "streaming_outputs",
            json!({
                "action": "record_template",
                "name": "clip",
                "render": true,
                "date": "2026-12-21",
                "title": "dangling",
                "ext": "mp4"
            }),
        );
        assert!(
            symlink_err.contains("symbolic link") || symlink_err.contains("already exists"),
            "dangling symlink must be refused: {symlink_err}"
        );
    }

    // 4. Settings registry validation across ALL THREE write surfaces:
    //    CLI --settings-set, MCP settings_set, and dotted JSON-RPC settings.set!
    let bad_state_docs = [
        "not-json",
        "",
        "[]",
        r#"{"bogus":1}"#,
        r#"{"version":2}"#,
        r#"{"next_id":0}"#,
        r#"{"next_id":-1}"#,
        r#"{"targets":[{"id":"a","name":"a","url":"rtmp://127.0.0.1:1935/live","unknown_nested":1}]}"#,
        r#"{"targets":[{"id":"a","name":"a","url":"rtmp://127.0.0.1:1935/live","stream_key":"sk_forbidden_plaintext"}]}"#,
        r#"{"targets":[{"id":"../a","name":"a","url":"rtmp://127.0.0.1:1935/live"}]}"#,
        r#"{"targets":[{"id":"a","name":"a","url":"rtmp://127.0.0.1:1935/live/../evil"}]}"#,
        r#"{"targets":[{"id":"a","name":"a","url":"rtmp://127.0.0.1:1935/live","width":1921,"height":1080}]}"#,
        r#"{"templates":[{"name":"t","pattern":"{title}.{ext}","extra":true}]}"#,
        r#"{"templates":[{"name":"t","pattern":"../{title}.{ext}"}]}"#,
        r#"{"vcam":{"width":640,"height":480,"bogus":1}}"#,
        r#"{"vcam":{"buffer_frames":0}}"#,
        r#"{"vcam":{"buffer_frames":-2}}"#,
        r#"{"vcam":{"published":"yes"}}"#,
        r#"{"hotkeys":[{"chord":"f13","binding":"toggle-record","extra":1}]}"#,
        r#"{"hotkeys":[{"chord":"f13","binding":"not-an-action"}]}"#,
        r#"{"ladder":{"bogus":1}}"#,
        r#"{"ladder":{"congested_rtt_ms":-5}}"#,
        r#"{"ladder":{"congested_loss_percent":120.0}}"#,
        r#"{"ladder":{"clear_loss_percent":-1.0}}"#,
        r#"{"ladder":{"rungs":[0,2000]}}"#,
        r#"{"ladder":{"rung":9}}"#,
        r#"{"reconnect":{"bogus":1}}"#,
        r#"{"reconnect":{"growth":1.0}}"#,
        r#"{"reconnect":{"jitter_ratio":1.5}}"#,
        r#"{"reconnect":{"max_attempts":0}}"#,
        r#"{"fanout":{"bogus":1}}"#,
        r#"{"fanout":{"frames_published":-1}}"#,
    ];

    for bad_doc in bad_state_docs {
        let cli_set_err = cli_args_err(
            &data,
            &["--settings-set", &format!("streaming_outputs={bad_doc}")],
        );
        assert!(
            !cli_set_err.trim().is_empty(),
            "CLI --settings-set must reject {bad_doc}"
        );
        let mcp_set_err = server.fails(
            "settings_set",
            json!({"key": "streaming_outputs", "value": bad_doc}),
        );
        assert!(
            !mcp_set_err.trim().is_empty(),
            "MCP settings_set must reject {bad_doc}"
        );
        let dotted = server.raw_rpc(
            "settings.set",
            json!({"key": "streaming_outputs", "value": bad_doc}),
        );
        assert_eq!(
            dotted["error"]["code"],
            json!(-32602),
            "dotted settings.set must reject {bad_doc}: {dotted}"
        );
    }

    // Verify none of the rejected operations or settings writes altered studio.json!
    assert_eq!(
        fs::read_to_string(data.join("studio.json")).unwrap(),
        baseline_state,
        "rejected calls must leave persisted state untouched"
    );
    let got = server.call("settings_get", json!({"key": "streaming_outputs"}));
    assert!(got["value"].as_str().unwrap().contains("\"id\":\"main\""));
    assert!(
        !got.to_string().contains("sk_valid_seed"),
        "MCP settings_get must never leak plaintext stream_key"
    );
    let rpc_got = server.rpc("settings.get", json!({"key": "streaming_outputs"}));
    assert!(
        !rpc_got.to_string().contains("sk_valid_seed"),
        "JSON-RPC settings.get must never leak plaintext stream_key"
    );
    let rpc_desc = server.rpc("settings.describe", json!({}));
    assert!(
        !rpc_desc.to_string().contains("sk_valid_seed"),
        "JSON-RPC settings.describe must never leak plaintext stream_key"
    );
}

fn canonical_digest(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut document: Value = serde_json::from_str(text).expect("the declaration parses");
    if let Value::Object(map) = &mut document {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&document).expect("the document serializes");
    let digest = Sha256::digest(canonical.as_bytes());
    format!(
        "sha256:{}",
        digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

#[test]
fn the_operations_widget_carries_the_streaming_contract() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(source).expect("the operations declaration parses");
    let control = document["controls"]["streaming_outputs"]
        .as_object()
        .expect("the declaration carries the streaming_outputs control");

    let actions = control["actions"]
        .as_array()
        .expect("the control carries its actions");
    assert_eq!(actions.len(), ACTIONS.len());
    for (position, action) in ACTIONS.iter().enumerate() {
        assert_eq!(
            actions[position],
            json!(action),
            "the panel action {position} drifted from the operation"
        );
    }

    let declared: Vec<String> = control["fields"]
        .as_array()
        .expect("the control carries its fields")
        .iter()
        .map(|field| {
            field
                .as_str()
                .expect("the field is text")
                .split(':')
                .next()
                .expect("the field carries a name")
                .to_string()
        })
        .collect();
    let mut expected: Vec<&str> = Vec::new();
    for fields in ACTION_FIELDS {
        for field in fields {
            if !expected.contains(field) {
                expected.push(field);
            }
        }
    }
    expected.sort();
    let mut sorted_declared = declared.clone();
    sorted_declared.sort();
    sorted_declared.dedup();
    assert_eq!(
        sorted_declared, expected,
        "the declared fields drifted from the operation's fields"
    );

    let fields = control["fields"]
        .as_array()
        .expect("the control carries its fields");
    assert!(fields.contains(&json!("stream_key:secret")));
    assert!(fields.contains(&json!("targets:list:id.text")));
    assert!(fields.contains(&json!("supported_formats:list:format.text")));
    assert!(fields.contains(&json!("scene_name:text")));
    assert!(!fields
        .iter()
        .any(|field| field.as_str().expect("the field is text") == "scene:text"));

    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries a digest");
    assert_eq!(
        canonical_digest(source),
        stored,
        "the declaration digest is stale"
    );
}

#[test]
fn audit_remediation_codec_negotiation_mcp_ext_parity_and_secret_pruning() {
    let scratch = Scratch::new("audit-remediation");
    let data = scratch.data();
    seed_settings(&data); // enc.device = cpu
    let server = server(&data);

    // -----------------------------------------------------------------------
    // P1-2: MCP `ext` enum matches backend `RECORDING_EXTENSIONS` 1:1 (including
    // `m4a` and rejecting `webm`/`m4v`/`avi`), and every advertised enum succeeds.
    // -----------------------------------------------------------------------
    let tools = server.tools();
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "streaming_outputs")
        .expect("streaming_outputs tool");
    let ext_enum: Vec<String> = tool["inputSchema"]["properties"]["ext"]["enum"]
        .as_array()
        .expect("ext enum")
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let expected_exts = ["mp4", "mkv", "mov", "flv", "ts", "wav", "flac", "m4a"];
    assert_eq!(
        ext_enum, expected_exts,
        "MCP ext enum must match backend 1:1"
    );

    server.call(
        "streaming_outputs",
        json!({"action": "record_template", "name": "rec", "pattern": "{title}.{ext}"}),
    );
    for ext in expected_exts {
        let res = server.call(
            "streaming_outputs",
            json!({
                "action": "record_template",
                "name": "rec",
                "render": true,
                "title": format!("clip_{ext}"),
                "ext": ext
            }),
        );
        assert_eq!(res["rendered"], json!(format!("clip_{ext}.{ext}")));
    }
    for unsupported in ["webm", "m4v", "avi"] {
        let err = server.fails(
            "streaming_outputs",
            json!({
                "action": "record_template",
                "name": "rec",
                "render": true,
                "title": "bad",
                "ext": unsupported
            }),
        );
        assert!(
            !err.is_empty(),
            "MCP must reject unsupported ext {unsupported}"
        );
    }

    // -----------------------------------------------------------------------
    // P1-1: Configured `hevc`/`av1` NEVER silently streams legacy H.264.
    // Under enc.device=cpu, HEVC/AV1 truthfully refuses while sibling H.264
    // target in the same fan-out still succeeds (scoped failure isolation).
    // -----------------------------------------------------------------------
    let (rtmp_h264_port, rtmp_h264_srv) = spawn_loopback_rtmp_server(5);
    let unused_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let unused_port = unused_listener.local_addr().unwrap().port();
    drop(unused_listener);

    server.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "hevc_probe",
            "name": "hevc_probe",
            "url": format!("rtmp://127.0.0.1:{unused_port}/live"),
            "stream_key": "sk_hevc_secret_11",
            "codec": "hevc",
            "width": 320,
            "height": 180,
            "audio_tracks": 1
        }),
    );
    server.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "av1_probe",
            "name": "av1_probe",
            "url": format!("rtmp://127.0.0.1:{unused_port}/live"),
            "stream_key": "sk_av1_secret_22",
            "codec": "av1",
            "width": 320,
            "height": 180,
            "audio_tracks": 1
        }),
    );
    server.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "h264_ok",
            "name": "h264_ok",
            "url": format!("rtmp://127.0.0.1:{rtmp_h264_port}/live"),
            "stream_key": "sk_h264_secret_33",
            "codec": "h264",
            "width": 320,
            "height": 180,
            "audio_tracks": 1
        }),
    );

    let hevc_only_err = server.fails(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["hevc_probe"], "frames": 1, "test_pattern": true}),
    );
    assert!(
        hevc_only_err.contains("hevc") && hevc_only_err.contains("delivered 0 frames"),
        "HEVC must truthfully fail instead of sending H.264: {hevc_only_err}"
    );
    assert!(!hevc_only_err.contains("sk_hevc_secret_11"));

    let av1_only_err = server.fails(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["av1_probe"], "frames": 1, "test_pattern": true}),
    );
    assert!(
        av1_only_err.contains("av1") && av1_only_err.contains("delivered 0 frames"),
        "AV1 must truthfully fail instead of sending H.264: {av1_only_err}"
    );

    // Mixed fan-out: hevc_probe fails locally while h264_ok delivers all frames cleanly!
    let mixed = server.call(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["hevc_probe", "h264_ok"], "frames": 2, "test_pattern": true}),
    );
    assert_eq!(mixed["published"], json!(2));
    assert_eq!(mixed["refused"].as_array().unwrap().len(), 1);
    assert_eq!(mixed["refused"][0]["id"], json!("hevc_probe"));
    let h264_target = mixed["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == "h264_ok")
        .unwrap();
    assert_eq!(h264_target["codec"], json!("h264"));
    assert_eq!(h264_target["audio_tracks_configured"], json!(1));
    assert_eq!(h264_target["audio_tracks_transmitted"], json!(1));
    assert_eq!(h264_target["audio_source"], json!("digital_silence"));
    let cap = rtmp_h264_srv.join().unwrap();
    assert!(
        !cap.connect_has_fourcc,
        "1-track H.264 RTMP uses standard legacy connect"
    );
    assert_eq!(cap.video_messages.len(), 3, "1 AVC seq header + 2 frames");
    // 1-track RTMP must NOT emit Enhanced RTMP v2 multitrack audio (0x95).
    assert!(
        cap.audio_messages.iter().all(|(_, _, p)| p[0] == 0xAF),
        "audio_tracks=1 RTMP must carry only Track 0 AAC-LC"
    );

    // -----------------------------------------------------------------------
    // P2-1: MCP `settings_set` prunes orphaned secrets from
    // `secrets/streaming_outputs.keys` identically to CLI `--settings-set`.
    // On Windows the store is encrypted at rest via DPAPI (`CryptProtectData`).
    // -----------------------------------------------------------------------
    let read_secret_store = |path: &Path| -> Value {
        let raw = fs::read(path).expect("read secret store bytes");
        #[cfg(windows)]
        let plain = {
            let lossy = String::from_utf8_lossy(&raw);
            assert!(
                !lossy.contains("sk_h264_secret_33")
                    && !lossy.contains("sk_hevc_secret_11")
                    && !lossy.contains("sk_av1_secret_22"),
                "Windows DPAPI secret store must not contain plaintext stream keys on disk"
            );
            disc_os_ffi::platform_win::dpapi_unprotect(&raw)
                .expect("Windows DPAPI decrypts streaming_outputs secret store")
        };
        #[cfg(not(windows))]
        let plain = raw;
        serde_json::from_slice(&plain).expect("parse secret store JSON")
    };
    let secret_file = data.join("secrets").join("streaming_outputs.keys");
    let before_keys = read_secret_store(&secret_file);
    assert_eq!(before_keys.as_object().unwrap().len(), 3);

    // Partial prune via MCP settings_set keeping only h264_ok:
    let partial_doc = json!({
        "targets": [{
            "id": "h264_ok",
            "name": "h264_ok",
            "protocol": "rtmp",
            "url": format!("rtmp://127.0.0.1:{rtmp_h264_port}/live"),
            "has_stream_key": true
        }]
    })
    .to_string();
    server.call(
        "settings_set",
        json!({"key": "streaming_outputs", "value": partial_doc}),
    );
    let mid_keys = read_secret_store(&secret_file);
    let mid_map = mid_keys.as_object().unwrap();
    assert_eq!(
        mid_map.len(),
        1,
        "MCP settings_set must prune removed targets: {mid_map:?}"
    );
    assert!(mid_map.contains_key("h264_ok"));

    // Full clear via MCP settings_set ("{}"):
    server.call(
        "settings_set",
        json!({"key": "streaming_outputs", "value": "{}"}),
    );
    let after_keys = read_secret_store(&secret_file);
    assert!(
        after_keys.as_object().unwrap().is_empty(),
        "MCP settings_set '{{}}' must prune all orphaned stream keys, found {after_keys}"
    );
}

fn server_with_args(data: &Path, extra_args: &[&str]) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    let port_str = port.to_string();
    let mut args = Vec::with_capacity(extra_args.len() + 2);
    args.extend_from_slice(extra_args);
    args.push("--serve");
    args.push(&port_str);
    let mut child = command(data)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the product serves");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server announces its address");
    let address = line.trim().to_string();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "the server did not serve on loopback: {address:?}"
    );
    let key = fs::read_to_string(data.join("server.key"))
        .unwrap_or_else(|e| panic!("the bearer key is written: {e}"));
    Server {
        port,
        key: key.trim().to_string(),
        child,
    }
}

fn streaming_outputs_schema(srv: &Server) -> Value {
    srv.tools()["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "streaming_outputs")
        .expect("streaming_outputs tool")
        .clone()
}

#[test]
fn runtime_configurable_streaming_limits_and_yolo_uncapped_across_cli_rpc_settings() {
    let scratch = Scratch::new("configurable-limits-yolo");
    let data = scratch.data();
    seed_settings(&data);

    // 1. Default safe limits: 10,000 fanout frames and 1,024 buffer_frames across
    //    CLI, status, and MCP tools/list schema.
    let srv = server(&data);
    let default_schema = streaming_outputs_schema(&srv);
    assert_eq!(
        default_schema["inputSchema"]["properties"]["frames"]["maximum"],
        json!(10_000)
    );
    assert_eq!(
        default_schema["inputSchema"]["properties"]["buffer_frames"]["maximum"],
        json!(1_024)
    );
    let default_status = srv.call("streaming_outputs", json!({"action": "status"}));
    assert_eq!(default_status["limits"]["max_fanout_frames"], json!(10_000));
    assert_eq!(
        default_status["limits"]["effective_max_fanout_frames"],
        json!(10_000)
    );
    assert_eq!(default_status["limits"]["max_buffer_frames"], json!(1_024));
    assert_eq!(
        default_status["limits"]["effective_max_buffer_frames"],
        json!(1_024)
    );
    assert_eq!(default_status["limits"]["yolo"], json!(false));

    // Default rejects buffer_frames > 1,024 and frames > 10,000 across MCP and CLI.
    assert!(!srv
        .fails(
            "streaming_outputs",
            json!({"action": "vcam", "buffer_frames": 2_048})
        )
        .trim()
        .is_empty());
    let cli_vcam_err = cli_err(&data, json!({"action": "vcam", "buffer_frames": 2_048}));
    assert!(
        cli_vcam_err.contains("out of range") || cli_vcam_err.contains("1024"),
        "CLI must reject buffer_frames=2048 under default 1024 cap, got: {cli_vcam_err}"
    );

    // 2. Lowered custom caps via MCP settings_set take effect immediately in
    //    tools/list schema and enforce real loopback fan-out limits.
    srv.call(
        "settings_set",
        json!({"key": "stream.max_fanout_frames", "value": 2}),
    );
    srv.call(
        "settings_set",
        json!({"key": "stream.max_buffer_frames", "value": 16}),
    );
    let lowered_schema = streaming_outputs_schema(&srv);
    assert_eq!(
        lowered_schema["inputSchema"]["properties"]["frames"]["maximum"],
        json!(2)
    );
    assert_eq!(
        lowered_schema["inputSchema"]["properties"]["buffer_frames"]["maximum"],
        json!(16)
    );

    // Spawn a real loopback RTMP ingest server and verify frames=3 is refused
    // under stream.max_fanout_frames=2 while frames=2 succeeds with real H.264 frames.
    let (rtmp_port, rtmp_srv) = spawn_loopback_rtmp_server(5);
    srv.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "live_cap",
            "name": "Live Cap",
            "url": format!("rtmp://127.0.0.1:{rtmp_port}/live"),
            "width": 64,
            "height": 48,
            "frame_rate": 24,
            "bitrate_kbps": 400,
            "audio_tracks": 1
        }),
    );
    let refused_above_cap = srv.fails(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["live_cap"], "frames": 3}),
    );
    assert!(
        !refused_above_cap.trim().is_empty(),
        "MCP must refuse frames=3 under stream.max_fanout_frames=2"
    );
    let cli_refused_above_cap = cli_err(
        &data,
        json!({"action": "fanout", "targets": ["live_cap"], "frames": 3}),
    );
    assert!(
        cli_refused_above_cap.contains("out of range")
            || cli_refused_above_cap.contains("between 1 and 2"),
        "expected lowered cap error on CLI, got: {cli_refused_above_cap}"
    );
    let ok_at_cap = srv.call(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["live_cap"], "frames": 2, "test_pattern": true}),
    );
    assert_eq!(ok_at_cap["frames"], json!(2));
    assert_eq!(ok_at_cap["published"], json!(2));
    let cap = rtmp_srv.join().unwrap();
    assert_eq!(
        cap.video_messages.len(),
        3,
        "1 AVC seq header + 2 encoded frames"
    );

    // 3. CLI flags --max-fanout-frames and --max-buffer-frames override persisted
    //    settings for a single CLI invocation, raising buffer_frames above 1,024.
    let cli_vcam_out = command(&data)
        .args([
            "--max-buffer-frames",
            "2048",
            "--streaming-outputs",
            &json!({"action": "vcam", "buffer_frames": 2048, "publish": true, "test_pattern": true}).to_string(),
        ])
        .output()
        .expect("cli runs");
    assert!(
        cli_vcam_out.status.success(),
        "CLI --max-buffer-frames 2048 must accept buffer_frames=2048: {}",
        String::from_utf8_lossy(&cli_vcam_out.stderr)
    );
    let cli_vcam_json: Value = serde_json::from_slice(&cli_vcam_out.stdout).unwrap();
    assert_eq!(cli_vcam_json["vcam"]["buffer_frames"], json!(2048));
    assert_eq!(cli_vcam_json["published"], json!(true));

    // Persisted buffer_frames=2048 does not lock out status under lower settings.
    let status_after = srv.call("streaming_outputs", json!({"action": "status"}));
    assert_eq!(status_after["vcam"]["buffer_frames"], json!(2048));

    // 4. Setting 0 lifts the ceiling in schema and validation (no `maximum`).
    srv.call(
        "settings_set",
        json!({"key": "stream.max_fanout_frames", "value": 0}),
    );
    srv.call(
        "settings_set",
        json!({"key": "stream.max_buffer_frames", "value": 0}),
    );
    let zero_schema = streaming_outputs_schema(&srv);
    assert!(
        zero_schema["inputSchema"]["properties"]["frames"]
            .get("maximum")
            .is_none(),
        "0 must omit frames maximum: {zero_schema}"
    );
    assert!(
        zero_schema["inputSchema"]["properties"]["buffer_frames"]
            .get("maximum")
            .is_none(),
        "0 must omit buffer_frames maximum: {zero_schema}"
    );
    let uncapped_vcam = srv.call(
        "streaming_outputs",
        json!({"action": "vcam", "buffer_frames": 50_000, "publish": true, "test_pattern": true}),
    );
    assert_eq!(uncapped_vcam["vcam"]["buffer_frames"], json!(50_000));
    assert_eq!(uncapped_vcam["published"], json!(true));

    // 5. YOLO mode lifts all software ceilings even while finite limits are set!
    srv.call(
        "settings_set",
        json!({"key": "stream.max_fanout_frames", "value": 2}),
    );
    srv.call(
        "settings_set",
        json!({"key": "stream.max_buffer_frames", "value": 16}),
    );
    srv.call(
        "settings_set",
        json!({"key": "memory_budget.mode", "value": "yolo"}),
    );
    let yolo_schema = streaming_outputs_schema(&srv);
    assert!(
        yolo_schema["inputSchema"]["properties"]["frames"]
            .get("maximum")
            .is_none(),
        "YOLO must omit frames maximum: {yolo_schema}"
    );
    assert!(
        yolo_schema["inputSchema"]["properties"]["buffer_frames"]
            .get("maximum")
            .is_none(),
        "YOLO must omit buffer_frames maximum: {yolo_schema}"
    );
    let yolo_status = srv.call("streaming_outputs", json!({"action": "status"}));
    assert_eq!(yolo_status["limits"]["yolo"], json!(true));
    assert!(yolo_status["limits"]["effective_max_fanout_frames"].is_null());
    assert!(yolo_status["limits"]["effective_max_buffer_frames"].is_null());

    // Under YOLO, frames=3 succeeds over a real loopback RTMP server even though
    // stream.max_fanout_frames is still 2!
    let (rtmp_yolo_port, rtmp_yolo_srv) = spawn_loopback_rtmp_server(5);
    srv.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "yolo_live",
            "name": "Yolo Live",
            "url": format!("rtmp://127.0.0.1:{rtmp_yolo_port}/live"),
            "width": 64,
            "height": 48,
            "frame_rate": 24,
            "bitrate_kbps": 400,
            "audio_tracks": 1
        }),
    );
    let yolo_fanout = srv.call(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["yolo_live"], "frames": 3, "test_pattern": true}),
    );
    assert_eq!(yolo_fanout["frames"], json!(3));
    assert_eq!(yolo_fanout["published"], json!(3));
    let yolo_cap = rtmp_yolo_srv.join().unwrap();
    assert_eq!(
        yolo_cap.video_messages.len(),
        4,
        "1 AVC seq header + 3 encoded frames under YOLO"
    );

    // Under YOLO, frames=15_000 (above the old 10,000 cap) passes fanout
    // validation and reaches real transport connection (refused by closed port,
    // NOT by a cap error).
    let closed_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed_port = closed_listener.local_addr().unwrap().port();
    drop(closed_listener);
    srv.call(
        "streaming_outputs",
        json!({
            "action": "add",
            "id": "yolo_unreachable",
            "name": "Yolo Unreachable",
            "url": format!("rtmp://127.0.0.1:{closed_port}/live"),
            "width": 64,
            "height": 48
        }),
    );
    let high_frames_err = srv.fails(
        "streaming_outputs",
        json!({"action": "fanout", "targets": ["yolo_unreachable"], "frames": 15_000, "test_pattern": true}),
    );
    assert!(
        !high_frames_err.contains("between 1 and")
            && high_frames_err.contains("delivered 0 frames"),
        "YOLO must pass frames=15_000 past validation to transport connect, got: {high_frames_err}"
    );

    // Zero is still refused in YOLO mode across MCP and CLI.
    assert!(!srv
        .fails(
            "streaming_outputs",
            json!({"action": "fanout", "targets": ["yolo_live"], "frames": 0})
        )
        .trim()
        .is_empty());
    assert!(!srv
        .fails(
            "streaming_outputs",
            json!({"action": "vcam", "buffer_frames": 0})
        )
        .trim()
        .is_empty());
    let cli_zero_fanout = cli_err(
        &data,
        json!({"action": "fanout", "targets": ["yolo_live"], "frames": 0}),
    );
    assert!(
        cli_zero_fanout.contains("out of range") || cli_zero_fanout.contains("at least 1"),
        "CLI must still reject frames=0 in YOLO mode, got: {cli_zero_fanout}"
    );
    let cli_zero_vcam = cli_err(&data, json!({"action": "vcam", "buffer_frames": 0}));
    assert!(
        cli_zero_vcam.contains("out of range") || cli_zero_vcam.contains("at least 1"),
        "CLI must still reject buffer_frames=0 in YOLO mode, got: {cli_zero_vcam}"
    );
    drop(srv);

    // 6. Startup --serve --yolo CLI flag also omits schema maxima cleanly.
    let scratch_yolo = Scratch::new("serve-yolo-schema");
    let data_yolo = scratch_yolo.data();
    seed_settings(&data_yolo);
    let srv_yolo = server_with_args(&data_yolo, &["--yolo"]);
    let srv_yolo_schema = streaming_outputs_schema(&srv_yolo);
    assert!(srv_yolo_schema["inputSchema"]["properties"]["frames"]
        .get("maximum")
        .is_none());
    assert!(
        srv_yolo_schema["inputSchema"]["properties"]["buffer_frames"]
            .get("maximum")
            .is_none()
    );
}
