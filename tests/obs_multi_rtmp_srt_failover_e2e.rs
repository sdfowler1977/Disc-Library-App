//! Simultaneous multi-destination streaming with automatic failover, end to
//! end. One program fans out to several RTMP endpoints, an SRT listener and a
//! WHIP ingest at once; a destination whose primary endpoint refuses the
//! connection fails over to its backup without stopping the recording; the
//! operator promotes and fails back by command; the bitrate ladder adapts to
//! congestion on its own. Every destination, error and parity check below is
//! driven through the shipped CLI and `--serve` surfaces against local
//! fixtures only: a capturing RTMP fake that survives several fan-outs, the
//! compiled `disc-library --transport-srt` live-receive listener, and the
//! loopback WHIP server from the repository's test support.

use disc_library::{simulcast_failover, streaming_outputs};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[path = "support/whip_loopback.rs"]
mod whip_loopback;

use whip_loopback::spawn_loopback_whip_server;

// ---------------------------------------------------------------------------
// CLI and --serve harnesses
// ---------------------------------------------------------------------------

struct Scratch {
    root: PathBuf,
    data: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let unique = format!(
            "{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("the clock is set")
                .as_nanos(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        );
        let root = std::env::temp_dir().join(format!("disc-library-{tag}-{unique}"));
        let data = root.join("data");
        fs::create_dir_all(&data).expect("the scratch data directory exists");
        fs::create_dir_all(root.join("home")).expect("the scratch home directory exists");
        Self { root, data }
    }

    fn data(&self) -> &Path {
        &self.data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn command(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .current_dir(data)
        .env_remove("DISC_SETTINGS_FILE")
        .env_remove("DISC_SECRETS_FILE")
        .env_remove("DISC_SERVE_PORT")
        .stdin(Stdio::null());
    for key in [
        "DISC_LIBRARY_HOME",
        "DISC_LIBRARY_SETTINGS",
        "DISC_LIBRARY_SECRETS",
        "DISC_LIBRARY_DATA",
        "DISC_LIBRARY_CONFIG",
        "DISC_LIBRARY_CACHE",
        "DISC_LIBRARY_STATE",
        "DISC_LIBRARY_RUNTIME",
        "DISC_LIVE_HOME",
        "DISC_NODE_HOME",
        "DISC_CLIENT_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "HOME",
    ] {
        command.env_remove(key);
    }
    // The product resolves its data home through DISC_LIBRARY_DATA first, so
    // the seeded settings, the bearer key and the studio.json state all land
    // inside the scratch directory the test reads back.
    command.env("DISC_LIBRARY_DATA", data);
    command
}

fn cli_ok(data: &Path, request: Value) -> Value {
    let request = request.to_string();
    let output = command(data)
        .args(["--streaming-outputs", &request])
        .output()
        .expect("the product runs");
    assert!(
        output.status.success(),
        "the CLI accepted the request: {}\nstdout:\n{}\nstderr:\n{}",
        request,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the CLI returns JSON")
}

fn cli_err(data: &Path, request: Value) -> String {
    let request = request.to_string();
    let output = command(data)
        .args(["--streaming-outputs", &request])
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the CLI refused the request: {request}\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(!stderr.trim().is_empty(), "the refusal names the problem: {request}");
    stderr
}

fn cli_args_err(data: &Path, args: &[&str]) -> String {
    let output = command(data)
        .args(args)
        .output()
        .expect("the product runs");
    assert!(
        !output.status.success(),
        "the CLI refused the arguments: {args:?}\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    assert!(
        !stderr.trim().is_empty(),
        "the refusal names the problem: {args:?}"
    );
    stderr
}

fn post(port: u16, key: &str, body: Value) -> Value {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server listens");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("the read timeout is set");
    stream
        .write_all(
            format!(
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .expect("the request is written");
    stream.shutdown(std::net::Shutdown::Write).expect("the request is complete");
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .expect("the response is read");
    let raw = String::from_utf8_lossy(&raw).to_string();
    let (_, body) = raw.split_once("\r\n\r\n").expect("the response carries headers");
    serde_json::from_str(body).unwrap_or_else(|e| panic!("the response is JSON: {e}\n{raw}"))
}

struct Server {
    child: Child,
    key: String,
    port: u16,
}

impl Server {
    fn raw_rpc(&mut self, request: Value) -> Value {
        post(self.port, &self.key, request)
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        let response = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": format!("{method}-{params}"),
            "method": method,
            "params": params,
        }));
        assert!(
            response["error"].is_null(),
            "the RPC succeeded: {response}"
        );
        response["result"].clone()
    }

    fn tools(&mut self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&mut self, tool: &str, arguments: Value) -> Value {
        let response = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": format!("{tool}-{arguments}"),
            "method": "tools/call",
            "params": {
                "name": tool,
                "arguments": arguments,
            }
        }));
        assert!(
            response["error"].is_null(),
            "the MCP call succeeded: {response}"
        );
        response["result"].clone()
    }

    fn fails(&mut self, method: &str, params: Value) -> String {
        let response = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": format!("{method}-invalid"),
            "method": method,
            "params": params,
        }));
        let error = response["error"].clone();
        assert!(!error.is_null(), "the RPC reports an error: {response}");
        let message = error["message"].as_str().unwrap_or_default().to_string();
        assert!(
            !message.trim().is_empty(),
            "the error names the problem: {response}"
        );
        message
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
    let mut stdout = std::io::BufReader::new(child.stdout.take().expect("stdout"));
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
// A capturing RTMP fake that survives several fan-outs
// ---------------------------------------------------------------------------

/// One reassembled RTMP message: its chunk-header fields and its body.
#[derive(Clone)]
struct RtmpMessage {
    stream_id: u32,
    ts: u32,
    payload: Vec<u8>,
}

/// Everything one fake RTMP ingest observed across every connection the test
/// drives against it.
#[derive(Clone, Default)]
struct RtmpCapture {
    peers: Vec<String>,
    app: String,
    tc_url: String,
    published_key: String,
    connect_has_fourcc: bool,
    video_messages: Vec<RtmpMessage>,
    audio_messages: Vec<RtmpMessage>,
    data_messages: Vec<RtmpMessage>,
}

/// A fake RTMP ingest server. It answers every connect and publish, records
/// the credentials each connection presents and captures every media message,
/// across as many connections as the test drives. The test stops it with
/// [`RtmpFake::stop_and_join`] once it holds the capture it wants.
struct RtmpFake {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<RtmpCapture>>,
}

impl RtmpFake {
    fn stop_and_join(mut self) -> RtmpCapture {
        self.stop.store(true, Ordering::Relaxed);
        self.handle
            .take()
            .expect("the fake server runs")
            .join()
            .expect("the fake server thread is not poisoned")
    }
}

fn spawn_rtmp_fake(listener: TcpListener) -> RtmpFake {
    let port = listener.local_addr().expect("the address is read").port();
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        listener
            .set_nonblocking(true)
            .expect("the listener is nonblocking");
        let mut capture = RtmpCapture::default();
        loop {
            if thread_stop.load(Ordering::Relaxed) {
                break;
            }
            match listener.accept() {
                Ok((stream, peer)) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(10)))
                        .expect("the read timeout is set");
                    serve_rtmp_connection(stream, peer.to_string(), &mut capture);
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
        capture
    });
    RtmpFake {
        port,
        stop,
        handle: Some(handle),
    }
}

/// Read one chunk basic header: the format and the chunk stream id it carries.
fn read_basic(stream: &mut TcpStream) -> Option<(u8, u32)> {
    let mut b = [0u8; 1];
    stream.read_exact(&mut b).ok()?;
    let fmt = b[0] >> 6;
    let low = (b[0] & 0x3F) as u32;
    let csid = if low == 0 {
        let mut x = [0u8; 1];
        stream.read_exact(&mut x).ok()?;
        u32::from(x[0]) + 64
    } else if low == 1 {
        let mut x = [0u8; 2];
        stream.read_exact(&mut x).ok()?;
        u32::from(u16::from_le_bytes(x)) + 64
    } else {
        low
    };
    Some((fmt, csid))
}

/// Serve one RTMP connection the way a real ingest server does: the version 3
/// handshake, then every command and media message the product's client sends,
/// answering connect, createStream and publish so the client keeps flowing.
/// Everything the connection carries is folded into `capture`, so one fake can
/// survive several fan-outs against the same destination.
fn serve_rtmp_connection(mut stream: TcpStream, peer: String, capture: &mut RtmpCapture) {
    capture.peers.push(peer);
    let mut c0c1 = [0u8; 1537];
    if stream.read_exact(&mut c0c1).is_err() || c0c1[0] != 3 {
        return;
    }
    let mut s1 = vec![0u8; 8];
    s1.extend_from_slice(&[0x5Au8; 1528]);
    let mut s0s1s2 = vec![3u8];
    s0s1s2.extend_from_slice(&s1);
    s0s1s2.extend_from_slice(&c0c1[1..]);
    if stream.write_all(&s0s1s2).is_err() {
        return;
    }
    let mut c2 = vec![0u8; 1536];
    if stream.read_exact(&mut c2).is_err() || c2 != s1 {
        return;
    }

    #[derive(Clone, Copy)]
    struct Hdr {
        ts: u32,
        len: usize,
        msg_type: u8,
        stream_id: u32,
    }
    // The stream id this ingest assigns; the product publishes under it and
    // carries every media message under it.
    let assigned_stream_id = 7u32;
    let mut chunk_size = 128usize;
    let mut headers: HashMap<u32, Hdr> = HashMap::new();

    while let Some((fmt, csid)) = read_basic(&mut stream) {
        let prev = headers.get(&csid).copied();
        let hdr = match fmt {
            0 => {
                let mut raw = [0u8; 11];
                if stream.read_exact(&mut raw).is_err() {
                    return;
                }
                let mut ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                if ts == 0x00FF_FFFF {
                    let mut ext = [0u8; 4];
                    if stream.read_exact(&mut ext).is_err() {
                        return;
                    }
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
                    return;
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
                    return;
                }
                let prev = prev.expect("prior header");
                Hdr {
                    ts: u32::from_be_bytes([0, raw[0], raw[1], raw[2]]),
                    ..prev
                }
            }
            _ => match prev {
                Some(hdr) => hdr,
                None => return,
            },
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
                return;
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
                let tokens = decode_amf0_strings(&payload);
                let cmd = tokens.first().map(String::as_str).unwrap_or("");
                match cmd {
                    "connect" => {
                        capture.connect_has_fourcc = payload
                            .windows(b"fourCcList".len())
                            .any(|w| w == b"fourCcList");
                        for tok in &tokens {
                            if let Some(v) = tok.strip_prefix("app=") {
                                capture.app = v.to_string();
                            } else if let Some(v) = tok.strip_prefix("tcUrl=") {
                                capture.tc_url = v.to_string();
                            }
                        }
                        let mut reply = amf0_str("_result");
                        reply.extend_from_slice(&amf0_num(1.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&amf0_obj(&[(
                            "code",
                            amf0_str("NetConnection.Connect.Success"),
                        )]));
                        let _ = stream.write_all(&rtmp_chunk(3, 0x14, 0, 128, &reply));
                    }
                    "createStream" => {
                        let mut reply = amf0_str("_result");
                        reply.extend_from_slice(&amf0_num(2.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&amf0_num(f64::from(assigned_stream_id)));
                        let _ = stream.write_all(&rtmp_chunk(3, 0x14, 0, 128, &reply));
                    }
                    "publish" => {
                        if let Some(name) = tokens.get(1) {
                            capture.published_key = name.clone();
                        }
                        let mut reply = amf0_str("onStatus");
                        reply.extend_from_slice(&amf0_num(0.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&amf0_obj(&[
                            ("level", amf0_str("status")),
                            ("code", amf0_str("NetStream.Publish.Start")),
                        ]));
                        let _ = stream
                            .write_all(&rtmp_chunk(5, 0x14, assigned_stream_id, 128, &reply));
                    }
                    _ => {}
                }
            }
            0x08 => capture.audio_messages.push(RtmpMessage {
                stream_id: hdr.stream_id,
                ts: hdr.ts,
                payload,
            }),
            0x09 => capture.video_messages.push(RtmpMessage {
                stream_id: hdr.stream_id,
                ts: hdr.ts,
                payload,
            }),
            0x12 => capture.data_messages.push(RtmpMessage {
                stream_id: hdr.stream_id,
                ts: hdr.ts,
                payload,
            }),
            _ => {}
        }
    }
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

/// Collect every AMF0 string a command payload carries. ECMA-style objects
/// contribute their `key=value` pairs so the fake can read app and tcUrl the
/// way a real server does.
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

fn spawn_loopback_rtmp_fake() -> RtmpFake {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    spawn_rtmp_fake(listener)
}

fn spawn_rtmp_fake_on(port: u16) -> RtmpFake {
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("the port is free");
    spawn_rtmp_fake(listener)
}


// ---------------------------------------------------------------------------
// The compiled SRT listener and the loopback WHIP server
// ---------------------------------------------------------------------------

/// Spawn the compiled `disc-library --transport-srt` `live-receive` listener
/// on an ephemeral UDP port. It collects the announced number of live packets
/// and exits zero when the sender delivers all of them.
fn spawn_srt_binary_listener(data: &Path, passphrase: &str, expected_packets: usize) -> (u16, Child) {
    let socket = UdpSocket::bind("127.0.0.1:0").expect("reserve UDP port");
    let port = socket.local_addr().expect("the address is read").port();
    drop(socket);
    let request = json!({
        "action": "live-receive",
        "role": "listener",
        "bind": format!("127.0.0.1:{port}"),
        "passphrase": passphrase,
        "count": expected_packets,
        "latency_ms": 20,
        "mtu": 1400,
        "window_packets": 256,
        "timeout_ms": 30000,
    });
    let child = command(data)
        .args(["--transport-srt", &request.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn disc-library --transport-srt listener");
    // The listener owns the port; wait until the product has bound it so the
    // caller's first connect cannot race the bind.
    let deadline = Instant::now() + Duration::from_secs(30);
    while UdpSocket::bind(("127.0.0.1", port)).is_ok() {
        assert!(
            Instant::now() < deadline,
            "SRT binary listener did not bind UDP port {port}"
        );
        thread::sleep(Duration::from_millis(20));
    }
    (port, child)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn target_by_id(response: &Value, id: &str) -> Value {
    response["targets"]
        .as_array()
        .unwrap_or_else(|| panic!("the response carries target rows: {response}"))
        .iter()
        .find(|target| target["id"].as_str() == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("the response carries the destination '{id}': {response}"))
}

fn add_rtmp(data: &Path, id: &str, port: u16, key: &str) -> Value {
    cli_ok(
        data,
        json!({
            "action": "add",
            "id": id,
            "name": id,
            "url": format!("rtmp://127.0.0.1:{port}/live"),
            "protocol": "rtmp",
            "stream_key": key,
            "width": 320,
            "height": 180,
        }),
    )
}

/// Reserve an ephemeral port and release it so nothing listens on it: a
/// primary endpoint that refuses every connection.
fn reserve_dead_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    port
}

// ---------------------------------------------------------------------------
// The simultaneous fan-out fails a destination over to its backup
// ---------------------------------------------------------------------------

#[test]
fn simultaneous_multi_destination_fanout_fails_over_to_a_backup_without_stopping_the_program() {
    let scratch = Scratch::new("obs-failover-fanout");
    let data = scratch.data();
    seed_settings(data);
    let main_key = "sk_obs_main_71ab";
    let srt_key = "sk_obs_srt_91aa";
    let whip_key = "sk_obs_whip_7711";
    let primary_key = "sk_obs_primary_5c2d";
    let backup_key = "sk_obs_backup_e8f4";

    // One healthy RTMP server for the first destination, one healthy RTMP
    // server for the failover destination's backup, one compiled SRT listener
    // and one loopback WHIP ingest. The failover destination's primary is a
    // port nothing listens on.
    let rtmp_a = spawn_loopback_rtmp_fake();
    let rtmp_b = spawn_loopback_rtmp_fake();
    let (srt_port, srt_child) = spawn_srt_binary_listener(data, srt_key, 12);
    let (whip_port, whip_server) = spawn_loopback_whip_server(3);
    let dead_port = reserve_dead_port();

    for (id, url, key) in [
        (
            "main",
            format!("rtmp://127.0.0.1:{}/live", rtmp_a.port),
            main_key,
        ),
        (
            "srt-out",
            format!("srt://127.0.0.1:{srt_port}"),
            srt_key,
        ),
        (
            "whip-out",
            format!("whip://127.0.0.1:{whip_port}/ingest"),
            whip_key,
        ),
    ] {
        let added = cli_ok(
            data,
            json!({
                "action": "add",
                "id": id,
                "name": id,
                "url": url,
                "stream_key": key,
                "width": 320,
                "height": 180,
            }),
        );
        assert_eq!(added["action"], "add");
        assert_eq!(added["target"]["id"], id);
        assert_eq!(added["target"]["protocol"], match id {
            "main" => "rtmp",
            "srt-out" => "srt",
            _ => "whip",
        });
    }
    let added = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "fail-over",
            "name": "fail-over",
            "url": format!("rtmp://127.0.0.1:{dead_port}/live"),
            "stream_key": primary_key,
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_b.port),
            "backup_stream_key": backup_key,
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(added["target"]["backup_url"], format!("rtmp://127.0.0.1:{}/live", rtmp_b.port));
    assert_eq!(added["target"]["has_backup_stream_key"], true);
    assert_eq!(
        added["target"]["backup_stream_key_ref"],
        "secret:streaming_outputs/fail-over.backup"
    );
    assert_eq!(added["target"]["failover_policy"], json!({
        "promote_after_failures": 1,
        "failback": "auto",
        "hold_ms": 5000,
    }));
    assert_eq!(added["target"]["failover"]["active"], "primary");
    assert_eq!(added["target"]["failover"]["failovers"], 0);

    // One fan-out drives every destination at once. The failover destination
    // finds its primary refusing and moves onto its backup inside the same
    // fan-out; the recording keeps flowing the whole time.
    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["main", "srt-out", "whip-out", "fail-over"],
            "frames": 3,
        }),
    );
    assert_eq!(fanout["published"], 12, "every destination took every frame");
    assert_eq!(fanout["coverage_percent"], 100.0);
    assert_eq!(fanout["refused"], json!([]));
    for id in ["main", "srt-out", "whip-out"] {
        let target = target_by_id(&fanout, id);
        assert_eq!(target["state"], "live", "{id} publishes");
        assert_eq!(target["endpoint"], "primary");
        assert_eq!(target["failover"]["active"], "primary");
        assert_eq!(target["dropped_frames"], 0);
    }
    let failover_target = target_by_id(&fanout, "fail-over");
    assert_eq!(
        failover_target["state"], "live",
        "the failover destination keeps publishing through its backup"
    );
    assert_eq!(failover_target["endpoint"], "backup");
    assert_eq!(failover_target["failover"]["active"], "backup");
    assert_eq!(failover_target["failover"]["failovers"], 1);
    assert_eq!(failover_target["failover"]["failbacks"], 0);
    assert!(
        failover_target["failover_event"]
            .as_str()
            .is_some_and(|event| event.starts_with("failed over:")),
        "the fan-out reports the move: {failover_target}"
    );
    assert_eq!(failover_target["dropped_frames"], 0);
    assert!(
        failover_target["rtt_ms"].is_number(),
        "the RTT is reported for every destination"
    );
    // The first clean fan-out has not yet reached the ladder's step-up
    // threshold, so no adaptation moves the bitrate.
    assert_eq!(fanout["rate_adaptation"], json!(null));

    // Neither secret survives the response.
    let fanout_text = fanout.to_string();
    for secret in [main_key, srt_key, whip_key, primary_key, backup_key] {
        assert!(
            !fanout_text.contains(secret),
            "the fan-out response redacts {secret}: {fanout_text}"
        );
    }

    // The first RTMP server took the first destination's program under the
    // first destination's own key: one AVC sequence header plus three
    // pictures, an AAC sequence header plus four frames for each of the two
    // audio tracks, and the program metadata, all under the stream id the
    // ingest assigned.
    let rtmp_a_port = rtmp_a.port;
    let capture_a = rtmp_a.stop_and_join();
    assert_eq!(capture_a.app, "live", "the connect names the live app");
    assert_eq!(
        capture_a.tc_url,
        format!("rtmp://127.0.0.1:{rtmp_a_port}/live"),
        "the connect carries the full tcUrl"
    );
    assert!(
        capture_a.connect_has_fourcc,
        "the multitrack connect negotiates the mp4a fourcc"
    );
    assert_eq!(capture_a.published_key, main_key);
    assert_eq!(
        capture_a.video_messages.len(),
        4,
        "the sequence header plus three pictures"
    );
    assert_eq!(
        capture_a.audio_messages.len(),
        12,
        "both audio tracks reach the server, never dropped"
    );
    assert_eq!(capture_a.data_messages.len(), 1, "the program metadata");
    let first_video = &capture_a.video_messages[0];
    assert_eq!(first_video.stream_id, 7, "media rides the assigned stream id");
    assert_eq!(
        &first_video.payload[..5],
        &[0x17, 0x00, 0x00, 0x00, 0x00],
        "the program opens with an AVC sequence header"
    );
    assert!(
        capture_a
            .video_messages
            .windows(2)
            .all(|pair| pair[0].ts <= pair[1].ts),
        "the video timestamps never run backwards: {:?}",
        capture_a
            .video_messages
            .iter()
            .map(|message| message.ts)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        &capture_a.audio_messages[0].payload[..2],
        &[0xAF, 0x00],
        "the first audio message is the AAC sequence header"
    );

    // The second RTMP server took the failover destination's program under
    // the destination's own independent backup key.
    let capture_b = rtmp_b.stop_and_join();
    assert_eq!(capture_b.published_key, backup_key);
    assert_eq!(
        capture_b.video_messages.len(),
        4,
        "the backup server took the same program"
    );
    assert_eq!(capture_b.audio_messages.len(), 12);

    // The SRT listener received the second destination's program: decoder
    // configuration, three video pictures and both audio tracks.
    let srt_output = srt_child.wait_with_output().expect("the listener is waited");
    assert!(
        srt_output.status.success(),
        "the SRT listener completed: {}\n{}",
        String::from_utf8_lossy(&srt_output.stdout),
        String::from_utf8_lossy(&srt_output.stderr)
    );
    let srt_report: Value =
        serde_json::from_slice(&srt_output.stdout).expect("the listener reports JSON");
    let srt_packets = srt_report["packets"]
        .as_array()
        .expect("the listener reports the packets");
    assert_eq!(srt_packets.len(), 12, "the SRT destination received every packet");
    let srt_video: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(1) || p["kind"] == json!(2))
        .collect();
    assert_eq!(srt_video.len(), 3, "three H.264 pictures reached SRT");
    let srt_audio_t0 = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(3))
        .count();
    let srt_audio_t1 = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(0x81))
        .count();
    assert_eq!(srt_audio_t0, 4, "the first audio track is never dropped");
    assert_eq!(srt_audio_t1, 4, "the second audio track is never dropped");
    use base64::Engine as _;
    // The decoder configuration record: one AVCC header describing the
    // stream exactly as the H.264 encoder wrote it.
    let srt_config: Vec<&Value> = srt_packets.iter().filter(|p| p["kind"] == json!(0)).collect();
    assert_eq!(
        srt_config.len(),
        1,
        "the SRT destination received the configuration record"
    );
    let cfg = base64::engine::general_purpose::STANDARD
        .decode(srt_config[0]["payload_base64"].as_str().expect("config payload"))
        .expect("config payload decodes");
    assert!(cfg.len() >= 11, "the AVCC record carries its SPS and PPS");
    assert_eq!(cfg[0], 1, "AVCC configuration version 1");
    assert_eq!(cfg[4], 0xFF, "the record uses four-byte NAL lengths");
    assert_eq!(cfg[5], 0xE1, "the record carries one SPS");
    let sps_len = u16::from_be_bytes([cfg[6], cfg[7]]) as usize;
    assert_eq!(cfg[8] & 0x1F, 7, "the SPS NAL unit type");
    assert_eq!(cfg[8 + sps_len], 1, "the record carries one PPS");
    let pps_len = u16::from_be_bytes([cfg[9 + sps_len], cfg[10 + sps_len]]) as usize;
    assert_eq!(cfg[11 + sps_len] & 0x1F, 8, "the PPS NAL unit type");
    assert_eq!(
        cfg.len(),
        11 + sps_len + pps_len,
        "the configuration record is exactly sized"
    );
    // The pictures: Annex-B start codes, and the first keyframe packet
    // carries the IDR NAL alongside its parameter sets.
    let srt_first_video = base64::engine::general_purpose::STANDARD
        .decode(srt_video[0]["payload_base64"].as_str().expect("video payload"))
        .expect("video payload decodes");
    assert_eq!(
        &srt_first_video[..4],
        &[0u8, 0, 0, 1],
        "the SRT video carries Annex-B start codes"
    );
    assert!(
        srt_first_video
            .windows(5)
            .any(|w| w[..4] == [0, 0, 0, 1] && (w[4] & 0x1F) == 5),
        "the first SRT picture carries an IDR keyframe NAL"
    );

    // The WHIP ingest received the third destination's program and the
    // fan-out's clean shutdown deleted the session.
    let whip_capture = whip_server.join().expect("the WHIP server thread is not poisoned");
    assert!(whip_capture.video_rtp_packets.len() >= 3);
    assert!(whip_capture.deleted, "WHIP DELETE ran on shutdown");
    assert_eq!(whip_capture.offer_auth, format!("Bearer {whip_key}"));
    assert!(
        whip_capture.offer_sdp.contains("a=ice-ufrag:"),
        "the WHIP offer carries the ICE ufrag: {}",
        whip_capture.offer_sdp
    );
    assert!(
        whip_capture.offer_sdp.contains("a=rtpmap:96 H264/90000"),
        "the WHIP offer describes the H.264 video track"
    );
    assert!(
        whip_capture.offer_sdp.contains("a=rtpmap:111 opus/48000/2"),
        "the WHIP offer describes the Opus audio track"
    );
    assert!(
        !whip_capture.audio_rtp_packets.is_empty(),
        "the WHIP ingest decrypted audio packets; no audio was dropped"
    );

    // The status surface reports the failover state, the per-destination
    // health and the encoder-sharing plan.
    let status = cli_ok(data, json!({"action": "status"}));
    assert_eq!(status["count"], 4);
    assert_eq!(status["live_count"], 4);
    let failover_status = target_by_id(&status, "fail-over");
    assert_eq!(failover_status["failover"]["active"], "backup");
    assert_eq!(failover_status["failover"]["failovers"], 1);
    assert_eq!(failover_status["dropped_frames"], 0);
    assert!(failover_status["rtt_ms"].is_number());
    assert_eq!(
        failover_status["backup_stream_key_ref"],
        "secret:streaming_outputs/fail-over.backup"
    );
    assert_eq!(failover_status["failover_policy"]["promote_after_failures"], 1);
    let sharing = &status["encoder_sharing"];
    assert_eq!(sharing["destinations"], 4);
    assert_eq!(sharing["encoders"], 1, "one shared encoder serves the whole program");
    assert_eq!(sharing["saved_encoders"], 3);
    assert_eq!(sharing["groups"][0]["members"].as_array().expect("members").len(), 4);

    // The operator commands: status, then a manual failback.
    let reported = cli_ok(data, json!({"action": "failover", "id": "fail-over"}));
    assert_eq!(reported["action"], "failover");
    assert_eq!(reported["command"], "status");
    assert_eq!(reported["endpoint"], "backup");
    assert_eq!(reported["endpoint_label"], "backup endpoint");
    assert_eq!(reported["has_backup"], true);
    assert_eq!(reported["changed"], false);
    assert_eq!(reported["failovers"], 1);

    let failed_back = cli_ok(
        data,
        json!({"action": "failover", "id": "fail-over", "command": "failback"}),
    );
    assert_eq!(failed_back["endpoint"], "primary");
    assert_eq!(failed_back["changed"], true);
    assert_eq!(failed_back["failbacks"], 1);
    assert_eq!(failed_back["failovers"], 1);
    assert!(
        failed_back["event"]
            .as_str()
            .is_some_and(|event| event.starts_with("failed back:")),
        "the failback reports the move: {failed_back}"
    );

    // Failing a destination that is already on its primary is refused.
    let refused = cli_err(
        data,
        json!({"action": "failover", "id": "fail-over", "command": "failback"}),
    );
    assert!(
        refused.contains("already publishes through its primary endpoint"),
        "the refusal names the state: {refused}"
    );

    let final_status = cli_ok(data, json!({"action": "status", "id": "fail-over"}));
    assert_eq!(final_status["target"]["failover"]["active"], "primary");
    assert_eq!(final_status["target"]["failover"]["failbacks"], 1);
    assert_eq!(final_status["target"]["failover"]["failovers"], 1);
}

// ---------------------------------------------------------------------------
// Invalid failover input is refused with a non-zero exit
// ---------------------------------------------------------------------------

#[test]
fn failover_invalid_input_is_refused_with_a_non_zero_exit() {
    let scratch = Scratch::new("obs-failover-invalid");
    let data = scratch.data();
    seed_settings(data);
    let dead_port = reserve_dead_port();
    let rtmp = spawn_loopback_rtmp_fake();

    let added = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "guarded",
            "name": "guarded",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "stream_key": "sk_obs_guarded_11aa",
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(added["target"]["id"], "guarded");

    // A missing id, an unknown command, an unknown destination, an unknown
    // field, a promote without a backup and a failback that is not needed
    // are all refused.
    let missing_id = cli_err(data, json!({"action": "failover"}));
    assert!(missing_id.contains("needs a 'id'"), "{missing_id}");
    let unknown_command = cli_err(
        data,
        json!({"action": "failover", "id": "guarded", "command": "bogus"}),
    );
    assert!(
        unknown_command.contains("is not known; use 'promote', 'failback' or 'status'"),
        "{unknown_command}"
    );
    let unknown_id = cli_err(
        data,
        json!({"action": "failover", "id": "ghost", "command": "status"}),
    );
    assert!(unknown_id.contains("no destination named 'ghost'"), "{unknown_id}");
    let unknown_field = cli_err(
        data,
        json!({"action": "failover", "id": "guarded", "command": "status", "bogus": true}),
    );
    assert!(unknown_field.contains("does not read"), "{unknown_field}");
    let no_backup = cli_err(
        data,
        json!({"action": "failover", "id": "guarded", "command": "promote"}),
    );
    assert!(
        no_backup.contains("carries no backup endpoint to promote"),
        "{no_backup}"
    );

    // Invalid add-time failover fields are refused: a backup transport that
    // does not match the protocol, an unknown failback policy, a promote
    // threshold outside one to sixty-four and a hold past one hour.
    let mismatched = cli_err(
        data,
        json!({
            "action": "add",
            "id": "mismatched",
            "name": "mismatched",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "backup_url": format!("srt://127.0.0.1:{dead_port}"),
        }),
    );
    assert!(
        mismatched.contains("does not match protocol"),
        "{mismatched}"
    );
    let bad_failback = cli_err(
        data,
        json!({
            "action": "add",
            "id": "bad-failback",
            "name": "bad-failback",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "failback": "sometimes",
        }),
    );
    assert!(bad_failback.contains("is not known; use 'auto' or 'manual'"), "{bad_failback}");
    let zero_promote = cli_err(
        data,
        json!({
            "action": "add",
            "id": "zero-promote",
            "name": "zero-promote",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "promote_after_failures": 0,
        }),
    );
    assert!(
        zero_promote.contains("must be between 1 and 64"),
        "{zero_promote}"
    );
    let huge_promote = cli_err(
        data,
        json!({
            "action": "add",
            "id": "huge-promote",
            "name": "huge-promote",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "promote_after_failures": 65,
        }),
    );
    assert!(
        huge_promote.contains("must be between 1 and 64"),
        "{huge_promote}"
    );
    let long_hold = cli_err(
        data,
        json!({
            "action": "add",
            "id": "long-hold",
            "name": "long-hold",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "hold_ms": 3600001,
        }),
    );
    assert!(long_hold.contains("must not exceed 3600000"), "{long_hold}");

    // The invalid policy updates on a held destination are refused too.
    let bad_policy_update = cli_err(
        data,
        json!({
            "action": "failover",
            "id": "guarded",
            "command": "status",
            "failback": "whenever",
        }),
    );
    assert!(bad_policy_update.contains("is not known; use 'auto' or 'manual'"), "{bad_policy_update}");
    let bad_hold_update = cli_err(
        data,
        json!({
            "action": "failover",
            "id": "guarded",
            "command": "status",
            "hold_ms": 7200000,
        }),
    );
    assert!(bad_hold_update.contains("must not exceed 3600000"), "{bad_hold_update}");

    // Raw JSON carrying non-finite numbers is refused before the operation
    // ever runs: the CLI exits non-zero on malformed argument text and the
    // refusal never stores a partial destination.
    let non_finite = cli_args_err(
        data,
        &[
            "--streaming-outputs",
            r#"{"action":"add","id":"nan","name":"nan","url":"rtmp://127.0.0.1:1/live","bitrate_kbps":NaN}"#,
        ],
    );
    assert!(
        !non_finite.trim().is_empty(),
        "the CLI refuses the NaN argument: {non_finite}"
    );

    // The operation never stored a partial destination: only the valid one
    // is held.
    let listed = cli_ok(data, json!({"action": "list"}));
    assert_eq!(listed["count"], 1);
    assert_eq!(listed["targets"][0]["id"], "guarded");

    let _ = rtmp.stop_and_join();
}

// ---------------------------------------------------------------------------
// Automatic failback when the primary recovers
// ---------------------------------------------------------------------------

#[test]
fn automatic_failback_returns_the_stream_when_the_primary_recovers() {
    let scratch = Scratch::new("obs-failover-failback");
    let data = scratch.data();
    seed_settings(data);
    let primary_key = "sk_obs_rec_primary_3f1b";
    let backup_key = "sk_obs_rec_backup_9d2e";

    // A primary port nothing listens on, then a healthy backup.
    let dead_port = reserve_dead_port();
    let rtmp_backup = spawn_loopback_rtmp_fake();
    let added = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "recover",
            "name": "recover",
            "url": format!("rtmp://127.0.0.1:{dead_port}/live"),
            "stream_key": primary_key,
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_backup.port),
            "backup_stream_key": backup_key,
            "hold_ms": 0,
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(added["target"]["failover_policy"]["hold_ms"], 0);
    assert_eq!(added["target"]["failover_policy"]["failback"], "auto");

    // The primary refuses; the destination fails over to the backup and the
    // recording continues there.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["recover"], "frames": 3}),
    );
    assert_eq!(fanout["published"], 3);
    let target = target_by_id(&fanout, "recover");
    assert_eq!(target["state"], "live");
    assert_eq!(target["endpoint"], "backup");
    assert_eq!(target["failover"]["failovers"], 1);
    assert_eq!(target["failover"]["active"], "backup");

    let capture_backup = rtmp_backup.stop_and_join();
    assert_eq!(capture_backup.published_key, backup_key);
    assert_eq!(
        capture_backup.video_messages.len(),
        4,
        "the backup server took the sequence header plus three pictures"
    );
    assert_eq!(
        capture_backup.audio_messages.len(),
        12,
        "both audio tracks reached the backup"
    );

    // The primary comes back up on the very port that refused before.
    let rtmp_primary = spawn_rtmp_fake_on(dead_port);

    // The next fan-out probes the primary first (the hold has elapsed), the
    // primary accepts, and the destination fails back on its own.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["recover"], "frames": 3}),
    );
    let target = target_by_id(&fanout, "recover");
    assert_eq!(target["state"], "live");
    assert_eq!(
        target["endpoint"], "primary",
        "the stream returned to the recovered primary: {target}"
    );
    assert_eq!(target["failover"]["active"], "primary");
    assert_eq!(target["failover"]["failbacks"], 1);
    assert_eq!(target["failover"]["failovers"], 1);
    assert!(
        target["failover_event"]
            .as_str()
            .is_some_and(|event| event.starts_with("failed back:")),
        "the fan-out reports the failback: {target}"
    );
    assert_eq!(fanout["published"], 3);

    let capture_primary = rtmp_primary.stop_and_join();
    assert_eq!(capture_primary.published_key, primary_key);
    assert_eq!(
        capture_primary.video_messages.len(),
        4,
        "the recovered primary took the sequence header plus three pictures"
    );
    assert_eq!(
        capture_primary.audio_messages.len(),
        12,
        "both audio tracks reached the recovered primary"
    );

    let status = cli_ok(data, json!({"action": "status", "id": "recover"}));
    assert_eq!(status["target"]["failover"]["active"], "primary");
    assert_eq!(status["target"]["failover"]["failbacks"], 1);
    assert_eq!(status["target"]["failover"]["failovers"], 1);
}

// ---------------------------------------------------------------------------
// The promote threshold gates the move; manual failback holds the backup
// ---------------------------------------------------------------------------

#[test]
fn promote_threshold_gates_the_move_and_manual_failback_holds_it() {
    let scratch = Scratch::new("obs-failover-threshold");
    let data = scratch.data();
    seed_settings(data);
    let companion_key = "sk_obs_companion_44aa";
    let gate_primary_key = "sk_obs_gate_primary_77cd";
    let gate_backup_key = "sk_obs_gate_backup_12ef";

    let dead_port = reserve_dead_port();
    let rtmp_companion = spawn_loopback_rtmp_fake();
    let rtmp_gate_backup = spawn_loopback_rtmp_fake();

    // The companion keeps the fan-out alive so the gated destination's
    // failure count persists across fan-outs.
    add_rtmp(data, "companion", rtmp_companion.port, companion_key);
    let added = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "gate",
            "name": "gate",
            "url": format!("rtmp://127.0.0.1:{dead_port}/live"),
            "stream_key": gate_primary_key,
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_gate_backup.port),
            "backup_stream_key": gate_backup_key,
            "promote_after_failures": 2,
            "failback": "manual",
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(added["target"]["failover_policy"]["promote_after_failures"], 2);
    assert_eq!(added["target"]["failover_policy"]["failback"], "manual");

    // First refusal: one failure is below the threshold of two, so the
    // destination stays on its primary and the fan-out reports it refused.
    // The congestion step-down moves the ladder down with it.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3}),
    );
    assert_eq!(fanout["published"], 3, "only the companion delivered");
    assert_eq!(fanout["coverage_percent"], 50.0);
    let refused = fanout["refused"].as_array().expect("the refusal is reported");
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0]["id"], "gate");
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["endpoint"], "primary");
    assert_eq!(gate["failover"]["active"], "primary");
    assert_eq!(gate["failover"]["primary_failures"], 1);
    assert_eq!(gate["failover"]["failovers"], 0);
    assert_eq!(
        fanout["rate_adaptation"],
        json!({"direction": "down", "rung": 0, "bitrate_kbps": 1000}),
        "congestion steps the ladder down"
    );

    // Second refusal: the threshold is reached and the destination moves to
    // its backup inside the fan-out; the recording never stopped.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3}),
    );
    assert_eq!(fanout["published"], 6);
    assert_eq!(fanout["coverage_percent"], 100.0);
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["state"], "live");
    assert_eq!(gate["endpoint"], "backup");
    assert_eq!(gate["failover"]["failovers"], 1);
    assert_eq!(gate["failover"]["active"], "backup");
    assert_eq!(
        gate["failover_event"]
            .as_str()
            .is_some_and(|event| event.starts_with("failed over:")),
        true,
        "the move is reported: {gate}"
    );

    // The manual policy holds the destination on the backup: the next
    // fan-out probes the backup first and never fails back on its own.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3}),
    );
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["state"], "live");
    assert_eq!(gate["endpoint"], "backup");
    assert_eq!(gate["failover"]["failovers"], 1, "no second failover");
    assert_eq!(gate["failover"]["failbacks"], 0, "manual failback holds");

    // The operator fails the destination back by command.
    let failed_back = cli_ok(
        data,
        json!({"action": "failover", "id": "gate", "command": "failback"}),
    );
    assert_eq!(failed_back["endpoint"], "primary");
    assert_eq!(failed_back["changed"], true);
    assert_eq!(failed_back["failbacks"], 1);

    // With the failback count reset by the move, one fresh refusal is below
    // the threshold again; the second refusal moves it back to the backup.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3}),
    );
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["endpoint"], "primary");
    assert_eq!(gate["failover"]["primary_failures"], 1);
    assert_eq!(gate["failover"]["failovers"], 1);
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3}),
    );
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["state"], "live");
    assert_eq!(gate["endpoint"], "backup");
    assert_eq!(gate["failover"]["failovers"], 2);

    let status = cli_ok(data, json!({"action": "status", "id": "gate"}));
    assert_eq!(status["target"]["failover_policy"], json!({
        "promote_after_failures": 2,
        "failback": "manual",
        "hold_ms": 5000,
    }));
    assert_eq!(status["target"]["failover"]["active"], "backup");
    assert_eq!(status["target"]["failover"]["failovers"], 2);
    assert_eq!(status["target"]["failover"]["failbacks"], 1);

    // The companion kept the fan-out alive across all five fan-outs: five
    // connections, each carrying the sequence header plus three pictures and
    // both audio tracks.
    let capture_companion = rtmp_companion.stop_and_join();
    assert_eq!(capture_companion.published_key, companion_key);
    assert_eq!(
        capture_companion.video_messages.len(),
        20,
        "five fan-outs, each a sequence header plus three pictures"
    );
    assert_eq!(
        capture_companion.audio_messages.len(),
        60,
        "both audio tracks reached the companion every time"
    );
    // The gated destination reached its backup on the three fan-outs that
    // promoted it.
    let capture_backup = rtmp_gate_backup.stop_and_join();
    assert_eq!(capture_backup.published_key, gate_backup_key);
    assert_eq!(
        capture_backup.video_messages.len(),
        12,
        "three fan-outs reached the backup, each a sequence header plus three pictures"
    );
    assert_eq!(
        capture_backup.audio_messages.len(),
        36,
        "both audio tracks reached the backup every time"
    );
}

// ---------------------------------------------------------------------------
// CLI and --serve reach the same failover verdicts
// ---------------------------------------------------------------------------

#[test]
fn cli_and_serve_reach_the_same_failover_verdicts() {
    let scratch = Scratch::new("obs-failover-parity");
    let data = scratch.data();
    seed_settings(data);
    let dead_port = reserve_dead_port();
    let rtmp_backup = spawn_loopback_rtmp_fake();

    let added = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "parity",
            "name": "parity",
            "url": format!("rtmp://127.0.0.1:{dead_port}/live"),
            "stream_key": "sk_obs_parity_88bb",
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_backup.port),
            "backup_stream_key": "sk_obs_parity_backup_23cc",
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(added["target"]["id"], "parity");

    let mut server = server(data);

    // The served tool schema carries the failover action and every new field.
    let tools = server.tools();
    let tool = tools["tools"]
        .as_array()
        .expect("the server lists tools")
        .iter()
        .find(|tool| tool["name"] == "streaming_outputs")
        .cloned()
        .expect("the streaming_outputs tool is served");
    let schema = &tool["inputSchema"];
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum is listed");
    for action in streaming_outputs::ACTIONS {
        assert!(
            actions.contains(&json!(action)),
            "the served schema lists the '{action}' action: {schema}"
        );
    }
    for property in [
        "backup_url",
        "backup_stream_key",
        "failback",
        "promote_after_failures",
        "hold_ms",
        "command",
    ] {
        assert!(
            schema["properties"][property].is_object(),
            "the served schema describes the '{property}' field: {schema}"
        );
    }
    assert_eq!(
        schema["properties"]["failback"]["enum"],
        json!(simulcast_failover::FAILBACK_POLICIES)
    );
    assert_eq!(
        schema["properties"]["command"]["enum"],
        json!(simulcast_failover::FAILOVER_COMMANDS)
    );
    assert_eq!(
        schema["properties"]["promote_after_failures"]["maximum"],
        json!(simulcast_failover::MAX_PROMOTE_AFTER_FAILURES)
    );
    assert_eq!(
        schema["properties"]["hold_ms"]["maximum"],
        json!(simulcast_failover::MAX_FAILOVER_HOLD_MS)
    );

    // The status command reaches the same verdict over the CLI and over both
    // RPC spellings.
    let status_request = json!({"action": "failover", "id": "parity"});
    let cli_status = cli_ok(data, status_request.clone());
    let rpc_status = server.rpc("streaming_outputs", status_request.clone());
    let mcp_result = server.call(
        "streaming_outputs",
        json!({"input": status_request.clone()}),
    );
    assert_eq!(
        mcp_result["isError"],
        json!(false),
        "the wrapped MCP call succeeds: {mcp_result}"
    );
    let mcp_status = mcp_result["structuredContent"].clone();
    assert_eq!(rpc_status, cli_status, "the direct RPC matches the CLI");
    assert_eq!(mcp_status, cli_status, "the MCP call matches the CLI");
    assert_eq!(cli_status["endpoint"], "primary");
    assert_eq!(cli_status["has_backup"], true);

    // The direct operation spelling is accepted and reaches the same verdict,
    // while mixing the input envelope with direct arguments is refused.
    let direct = server.call("streaming_outputs", status_request.clone());
    assert_eq!(
        direct["isError"],
        json!(false),
        "the direct MCP spelling succeeds: {direct}"
    );
    assert_eq!(
        direct["structuredContent"], cli_status,
        "the direct MCP call matches the CLI"
    );
    let mixed = server.call(
        "streaming_outputs",
        json!({"input": status_request.clone(), "id": "parity"}),
    );
    assert_eq!(
        mixed["isError"],
        json!(true),
        "the MCP surface refuses a mixed call: {mixed}"
    );

    // Promote moves the destination to its backup over the CLI, and the
    // served surface reloads the persisted state on its next read.
    let promote_request = json!({"action": "failover", "id": "parity", "command": "promote"});
    let cli_promote = cli_ok(data, promote_request.clone());
    assert_eq!(cli_promote["endpoint"], "backup");
    assert_eq!(cli_promote["changed"], true);
    let after_promote = cli_ok(data, status_request.clone());
    let served_after_promote = server.rpc("streaming_outputs", status_request.clone());
    assert_eq!(
        served_after_promote, after_promote,
        "the served surface reloads the promoted state from disk"
    );
    assert_eq!(after_promote["endpoint"], "backup");

    // A second promote on either surface is an idempotent no-change verdict
    // and both surfaces agree on it.
    let rpc_promote = server.rpc("streaming_outputs", promote_request.clone());
    let cli_promote_again = cli_ok(data, promote_request.clone());
    assert_eq!(
        rpc_promote, cli_promote_again,
        "the redundant promote verdicts match"
    );
    assert_eq!(rpc_promote["endpoint"], "backup");
    assert_eq!(rpc_promote["changed"], false);

    // Failback over the RPC returns the destination to its primary and the
    // CLI sees the same state.
    let failback_request = json!({"action": "failover", "id": "parity", "command": "failback"});
    let rpc_failback = server.rpc("streaming_outputs", failback_request.clone());
    assert_eq!(rpc_failback["endpoint"], "primary");
    assert_eq!(rpc_failback["changed"], true);
    let cli_after_failback = cli_ok(data, status_request.clone());
    assert_eq!(cli_after_failback["endpoint"], "primary");

    // An invalid command is refused over both surfaces: the engine names the
    // unknown command on the CLI, while the wire schema refuses it before the
    // engine ever sees it over the RPC.
    let invalid_request = json!({"action": "failover", "id": "parity", "command": "bogus"});
    let cli_error = cli_err(data, invalid_request.clone());
    let rpc_error = server.fails("streaming_outputs", invalid_request);
    assert!(
        cli_error.contains("is not known"),
        "the CLI names the unknown command: {cli_error}"
    );
    assert!(
        rpc_error.contains("Invalid command"),
        "the wire schema refuses the unknown command: {rpc_error}"
    );

    let _ = rtmp_backup.stop_and_join();
}

// ---------------------------------------------------------------------------
// The operations widget carries the failover contract
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_carries_the_failover_contract() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = fs::read_to_string(root.join("design/widgets/widget.disc-library.operations.dzv3"))
        .expect("the operations widget declaration is read");
    let doc: Value = serde_json::from_str(&text).expect("the declaration is JSON");

    // The stored digest still matches the declaration.
    let mut body = doc.as_object().expect("the declaration is an object").clone();
    let stored = body
        .remove("content_digest")
        .and_then(|value| value.as_str().map(str::to_string))
        .expect("the declaration carries its digest");
    let canonical = canonical(&Value::Object(body));
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(canonical.as_bytes());
    assert_eq!(
        stored,
        format!("sha256:{:x}", digest.finalize()),
        "the declaration's digest is fresh"
    );

    let control = doc["controls"]["streaming_outputs"]
        .as_object()
        .expect("the streaming outputs control is declared");

    // The widget's action list matches the operation's own list exactly and
    // in order, failover included.
    let actions = control["actions"].as_array().expect("the control lists actions");
    assert_eq!(actions.len(), streaming_outputs::ACTIONS.len());
    for (index, action) in actions.iter().enumerate() {
        assert_eq!(
            action.as_str(),
            Some(streaming_outputs::ACTIONS[index]),
            "the widget action at {index} matches the operation"
        );
    }
    assert!(actions.contains(&json!("failover")));

    // The failover fields the operation accepts are all declared, typed the
    // way the operations panel renders them.
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control lists fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for field in [
        "backup_url:text",
        "backup_stream_key:secret",
        "failback:choice:auto|manual",
        "promote_after_failures:uint",
        "hold_ms:uint",
        "command:choice:promote|failback|status",
    ] {
        assert!(fields.contains(&field), "the widget declares '{field}': {fields:?}");
    }
    let command_field = format!(
        "command:choice:{}",
        simulcast_failover::FAILOVER_COMMANDS.join("|")
    );
    assert!(
        fields.contains(&command_field.as_str()),
        "the widget declares the command choices from the operation: {fields:?}"
    );
    let failback_field = format!(
        "failback:choice:{}",
        simulcast_failover::FAILBACK_POLICIES.join("|")
    );
    assert!(
        fields.contains(&failback_field.as_str()),
        "the widget declares the failback choices from the operation: {fields:?}"
    );
}

fn canonical(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            let mut first = true;
            for key in keys {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&serde_json::to_string(key).expect("the key is JSON"));
                out.push(':');
                out.push_str(&canonical(&map[key]));
            }
            out.push('}');
            out
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&canonical(item));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).expect("the value is JSON"),
    }
}