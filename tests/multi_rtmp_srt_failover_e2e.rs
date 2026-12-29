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
    assert!(
        !stderr.trim().is_empty(),
        "the refusal names the problem: {request}"
    );
    stderr
}

fn cli_args_err(data: &Path, args: &[&str]) -> String {
    let output = command(data).args(args).output().expect("the product runs");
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
    stream
        .shutdown(std::net::Shutdown::Write)
        .expect("the request is complete");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("the response is read");
    let raw = String::from_utf8_lossy(&raw).to_string();
    let (_, body) = raw
        .split_once("\r\n\r\n")
        .expect("the response carries headers");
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
        assert!(response["error"].is_null(), "the RPC succeeded: {response}");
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
    spawn_rtmp_fake_with_limit(listener, None)
}

fn spawn_rtmp_fake_dropping_after(max_video_messages: usize) -> RtmpFake {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port is reserved");
    spawn_rtmp_fake_with_limit(listener, Some(max_video_messages))
}

fn spawn_rtmp_fake_with_limit(listener: TcpListener, drop_after_video: Option<usize>) -> RtmpFake {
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
                    // On Windows (Winsock), accepted sockets inherit the
                    // listener's non-blocking mode; restore blocking mode
                    // explicitly before reading the RTMP handshake.
                    stream
                        .set_nonblocking(false)
                        .expect("accepted socket is blocking");
                    stream
                        .set_read_timeout(Some(Duration::from_secs(60)))
                        .expect("the read timeout is set");
                    serve_rtmp_connection(stream, peer.to_string(), &mut capture, drop_after_video);
                    if drop_after_video.is_some() {
                        // Drop the listening socket as well so reconnect attempts
                        // to this dead primary fail immediately instead of re-entering.
                        break;
                    }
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

/// Write a real, playable H.264 + AAC-LC `.mp4` media fixture on disk using
/// the product's own pure-Rust encoder and MP4 muxer (zero synthetic SMPTE
/// fallback, zero external tools).
fn write_real_mp4_fixture(
    dir: &Path,
    name: &str,
    width: usize,
    height: usize,
    frames: usize,
) -> PathBuf {
    use disc_library::media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RealH264Encoder},
        mp4::{AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };
    let path = dir.join(name);
    let fps = 30u32;
    let mut cfg = H264EncoderConfig::new(width, height, fps, 1_500);
    cfg.keyframe_interval = 30;
    cfg.b_frames = 0;
    let mut enc = RealH264Encoder::with_config(cfg);
    enc.set_frame_rate(fps, 1);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let mut aac = AacPcmStream::new(AacEncoder::new(48_000, 2, 128));
    let asc = aac.audio_specific_config();

    let mut writer = Mp4Writer::create(
        &path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("real MP4 fixture writer creates");
    writer.set_video_config(enc.avcc_record());
    let audio_track = writer.add_audio(AudioTrackSpec::aac("Program", *b"und", 48_000, 2, asc));

    let uv_w = width / 2;
    let uv_h = height / 2;
    for f in 0..frames {
        let mut y = vec![0u8; width * height];
        let mut u = vec![128u8; uv_w * uv_h];
        let mut v = vec![128u8; uv_w * uv_h];
        for row in 0..height {
            for col in 0..width {
                let luma = (32 + ((col * 2 + row + f * 17) * 180) / (width + height).max(1))
                    .clamp(16, 235) as u8;
                y[row * width + col] = luma;
            }
        }
        for row in 0..uv_h {
            for col in 0..uv_w {
                u[row * uv_w + col] = (96 + ((col + f * 5) % 64)).clamp(16, 240) as u8;
                v[row * uv_w + col] = (140 + ((row + f * 7) % 64)).clamp(16, 240) as u8;
            }
        }
        let pts_us = (f as u64).saturating_mul(1_000_000) / u64::from(fps);
        let (compressed, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, f == 0);
        writer
            .write_video_sample(&compressed.avcc_sample, compressed.keyframe)
            .expect("real MP4 video sample writes");

        // Real 48 kHz stereo PCM audio (distinct L/R harmonic chord) encoded to AAC-LC.
        let samples_per_frame = 48_000 / fps as usize;
        let mut pcm = Vec::with_capacity(samples_per_frame * 2);
        for s in 0..samples_per_frame {
            let t = ((f * samples_per_frame + s) as f64) / 48_000.0;
            let l = ((t * 2.0 * std::f64::consts::PI * 523.25).sin() * 12_000.0) as i16;
            let r = ((t * 2.0 * std::f64::consts::PI * 659.25).sin() * 11_000.0) as i16;
            pcm.push(l);
            pcm.push(r);
        }
        for af in aac.push(&pcm) {
            writer
                .write_audio_sample(audio_track, &af.data)
                .expect("real MP4 audio sample writes");
        }
    }
    for af in aac.finish() {
        writer
            .write_audio_sample(audio_track, &af.data)
            .expect("real MP4 trailing audio writes");
    }
    writer.finish().expect("real MP4 fixture finalizes");
    path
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
fn serve_rtmp_connection(
    mut stream: TcpStream,
    peer: String,
    capture: &mut RtmpCapture,
    drop_after_video: Option<usize>,
) {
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
                chunk_size = (u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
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
                        let _ =
                            stream.write_all(&rtmp_chunk(5, 0x14, assigned_stream_id, 128, &reply));
                    }
                    _ => {}
                }
            }
            0x08 => capture.audio_messages.push(RtmpMessage {
                stream_id: hdr.stream_id,
                ts: hdr.ts,
                payload,
            }),
            0x09 => {
                capture.video_messages.push(RtmpMessage {
                    stream_id: hdr.stream_id,
                    ts: hdr.ts,
                    payload,
                });
                if drop_after_video.is_some_and(|limit| capture.video_messages.len() >= limit) {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return;
                }
            }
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
fn spawn_srt_binary_listener(
    data: &Path,
    passphrase: &str,
    expected_packets: usize,
) -> (u16, Child) {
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
    let scratch = Scratch::new("failover-fanout");
    let data = scratch.data();
    seed_settings(data);
    let main_key = "sk_main_71ab";
    let srt_key = "sk_srt_91aa";
    let whip_key = "sk_whip_7711";
    let primary_key = "sk_primary_5c2d";
    let backup_key = "sk_backup_e8f4";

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
        ("srt-out", format!("srt://127.0.0.1:{srt_port}"), srt_key),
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
        assert_eq!(
            added["target"]["protocol"],
            match id {
                "main" => "rtmp",
                "srt-out" => "srt",
                _ => "whip",
            }
        );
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
    assert_eq!(
        added["target"]["backup_url"],
        format!("rtmp://127.0.0.1:{}/live", rtmp_b.port)
    );
    assert_eq!(added["target"]["has_backup_stream_key"], true);
    assert_eq!(
        added["target"]["backup_stream_key_ref"],
        "secret:streaming_outputs/fail-over.backup"
    );
    assert_eq!(
        added["target"]["failover_policy"],
        json!({
            "promote_after_failures": 1,
            "failback": "auto",
            "hold_ms": 5000,
        })
    );
    assert_eq!(added["target"]["failover"]["active"], "primary");
    assert_eq!(added["target"]["failover"]["failovers"], 0);

    let real_media = write_real_mp4_fixture(data, "program_real.mp4", 320, 180, 4);

    // One fan-out drives every destination at once using REAL H.264+AAC media.
    // The failover destination finds its primary refusing and moves onto its
    // backup inside the same fan-out; the recording keeps flowing the whole time.
    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["main", "srt-out", "whip-out", "fail-over"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(
        fanout["published"], 12,
        "every destination took every frame"
    );
    assert_eq!(fanout["coverage_percent"], 100.0);
    assert_eq!(fanout["refused"], json!([]));
    assert_eq!(
        fanout["video_source"],
        json!("media_file"),
        "fan-out must truthfully report real media source: {fanout}"
    );
    assert_eq!(
        fanout["audio_source"],
        json!("media_file"),
        "fan-out must truthfully report real media audio source: {fanout}"
    );
    // Actual encoder sharing: 4 identical 320x180 destinations start on 1 real
    // opened encoder instance. If per-destination ABR steps any destination
    // (such as loopback SRT under jitter) to a different bitrate mid-fan-out,
    // that diverging destination detaches into its own tracked encoder while
    // every non-diverging destination keeps sharing the original encoder.
    let target_ids = ["main", "srt-out", "whip-out", "fail-over"];
    let mut bitrate_to_enc_id: std::collections::BTreeMap<u64, u64> =
        std::collections::BTreeMap::new();
    let mut enc_id_counts: std::collections::BTreeMap<u64, usize> =
        std::collections::BTreeMap::new();
    for id in target_ids {
        let t = target_by_id(&fanout, id);
        let enc_id = t["encoder_instance_id"]
            .as_u64()
            .expect("encoder_instance_id reported");
        assert!(
            enc_id >= 1,
            "{id} must report positive encoder_instance_id: {t}"
        );
        let applied_br = t["applied_bitrate_kbps"]
            .as_u64()
            .expect("applied_bitrate_kbps reported");
        if let Some(&expected_id) = bitrate_to_enc_id.get(&applied_br) {
            assert_eq!(
                enc_id, expected_id,
                "{id} at {applied_br} kbps must share encoder {expected_id}: {fanout}"
            );
        } else {
            bitrate_to_enc_id.insert(applied_br, enc_id);
        }
        *enc_id_counts.entry(enc_id).or_insert(0) += 1;
    }
    let distinct_encoders = enc_id_counts.len();
    assert_eq!(
        distinct_encoders,
        bitrate_to_enc_id.len(),
        "distinct bitrates must map 1:1 to distinct encoder instances: {fanout}"
    );
    // Every destination must truthfully report whether its final encoder is
    // shared with at least one sibling destination.
    for id in target_ids {
        let t = target_by_id(&fanout, id);
        let enc_id = t["encoder_instance_id"].as_u64().unwrap();
        let expected_shared = enc_id_counts[&enc_id] > 1;
        assert_eq!(
            t["shared_encoder"],
            json!(expected_shared),
            "{id} shared_encoder must match active group size: {fanout}"
        );
    }
    // The three stable destinations (main, whip-out, fail-over) must share one
    // encoder instance.
    let shared_enc_id = target_by_id(&fanout, "main")["encoder_instance_id"]
        .as_u64()
        .expect("encoder_instance_id reported");
    for id in ["main", "whip-out", "fail-over"] {
        let t = target_by_id(&fanout, id);
        assert_eq!(
            t["encoder_instance_id"],
            json!(shared_enc_id),
            "{id} shares encoder"
        );
        assert_eq!(
            t["shared_encoder"],
            json!(true),
            "{id} reports shared_encoder"
        );
    }
    assert_eq!(
        fanout["encoder_sharing"]["actual_encoders_opened"],
        json!(distinct_encoders),
        "actual_encoders_opened must match every opened encoder including ABR-detached encoders: {fanout}"
    );
    assert_eq!(
        fanout["encoder_sharing"]["actual_saved_encoders"],
        json!(target_ids.len() - distinct_encoders),
        "actual_saved_encoders must subtract every opened encoder: {fanout}"
    );
    assert_eq!(
        fanout["encoder_sharing"]["encoders"],
        json!(distinct_encoders),
        "encoder_sharing plan count must match actual distinct encoders: {fanout}"
    );
    assert_eq!(
        fanout["encoder_sharing"]["saved_encoders"],
        json!(target_ids.len() - distinct_encoders),
        "encoder_sharing plan saved_encoders must match actual saved encoders: {fanout}"
    );
    let actual_calls = fanout["encoder_sharing"]["actual_encode_calls"]
        .as_u64()
        .expect("actual_encode_calls reported");
    if distinct_encoders == 1 {
        assert_eq!(
            actual_calls, 3,
            "3 frames across 4 matching destinations with no ABR divergence must execute only 3 encodes: {fanout}"
        );
    } else {
        // Frame 0 always shares 1 encoder; each detached encoder can encode at
        // most the remaining (3 - 1) = 2 frames, strictly fewer than 12 unshared encodes.
        let max_expected_calls = 3 + 2 * (distinct_encoders as u64 - 1);
        assert!(
            (3..=max_expected_calls).contains(&actual_calls),
            "3 frames with {distinct_encoders} encoders (post-ABR detach) must execute 3..={max_expected_calls} encodes, got {actual_calls}: {fanout}"
        );
    }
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
    assert_eq!(
        capture_a.data_messages.len(),
        1,
        "the program metadata (peers={:?})",
        capture_a.peers
    );
    let first_video = &capture_a.video_messages[0];
    assert_eq!(
        first_video.stream_id, 7,
        "media rides the assigned stream id"
    );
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
    let srt_output = srt_child
        .wait_with_output()
        .expect("the listener is waited");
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
    assert_eq!(
        srt_packets.len(),
        12,
        "the SRT destination received every packet"
    );
    let srt_video: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(1) || p["kind"] == json!(2))
        .collect();
    assert_eq!(srt_video.len(), 3, "three H.264 pictures reached SRT");
    let srt_audio_t0 = srt_packets.iter().filter(|p| p["kind"] == json!(3)).count();
    let srt_audio_t1 = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(0x81))
        .count();
    assert_eq!(srt_audio_t0, 4, "the first audio track is never dropped");
    assert_eq!(srt_audio_t1, 4, "the second audio track is never dropped");
    use base64::Engine as _;
    // The decoder configuration record: one AVCC header describing the
    // stream exactly as the H.264 encoder wrote it.
    let srt_config: Vec<&Value> = srt_packets
        .iter()
        .filter(|p| p["kind"] == json!(0))
        .collect();
    assert_eq!(
        srt_config.len(),
        1,
        "the SRT destination received the configuration record"
    );
    let cfg = base64::engine::general_purpose::STANDARD
        .decode(
            srt_config[0]["payload_base64"]
                .as_str()
                .expect("config payload"),
        )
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
        .decode(
            srt_video[0]["payload_base64"]
                .as_str()
                .expect("video payload"),
        )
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
    let whip_capture = whip_server
        .join()
        .expect("the WHIP server thread is not poisoned");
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
    assert_eq!(
        failover_status["failover_policy"]["promote_after_failures"],
        1
    );
    let sharing = &status["encoder_sharing"];
    assert_eq!(sharing["destinations"], 4);
    assert_eq!(
        sharing["encoders"], 1,
        "one shared encoder serves the whole program"
    );
    assert_eq!(sharing["saved_encoders"], 3);
    assert_eq!(
        sharing["groups"][0]["members"]
            .as_array()
            .expect("members")
            .len(),
        4
    );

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
    let scratch = Scratch::new("failover-invalid");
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
            "stream_key": "sk_guarded_11aa",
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
        unknown_command.contains("Invalid command")
            || unknown_command.contains("is not known; use 'promote', 'failback' or 'status'"),
        "{unknown_command}"
    );
    let unknown_id = cli_err(
        data,
        json!({"action": "failover", "id": "ghost", "command": "status"}),
    );
    assert!(
        unknown_id.contains("no destination named 'ghost'"),
        "{unknown_id}"
    );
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
    assert!(
        bad_failback.contains("Invalid failback")
            || bad_failback.contains("is not known; use 'auto' or 'manual'"),
        "{bad_failback}"
    );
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
        zero_promote.contains("must be at least 1")
            || zero_promote.contains("out of range")
            || zero_promote.contains("Invalid promote_after_failures"),
        "{zero_promote}"
    );

    // Uncapped runtime policy values above the old artificial caps (64 refusals
    // and 3600000 ms hold) MUST be accepted!
    let uncapped_add = cli_ok(
        data,
        json!({
            "action": "add",
            "id": "uncapped",
            "name": "uncapped",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "promote_after_failures": 250,
            "hold_ms": 86_400_000,
        }),
    );
    assert_eq!(
        uncapped_add["target"]["failover_policy"]["promote_after_failures"],
        250
    );
    assert_eq!(
        uncapped_add["target"]["failover_policy"]["hold_ms"],
        86_400_000
    );
    let uncapped_update = cli_ok(
        data,
        json!({
            "action": "failover",
            "id": "uncapped",
            "command": "status",
            "promote_after_failures": 500,
            "hold_ms": 172_800_000,
        }),
    );
    assert_eq!(uncapped_update["policy"]["promote_after_failures"], 500);
    assert_eq!(uncapped_update["policy"]["hold_ms"], 172_800_000);
    let _ = cli_ok(data, json!({"action": "remove", "id": "uncapped"}));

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
    assert!(
        bad_policy_update.contains("Invalid failback")
            || bad_policy_update.contains("is not known; use 'auto' or 'manual'"),
        "{bad_policy_update}"
    );
    let bad_promote_update = cli_err(
        data,
        json!({
            "action": "failover",
            "id": "guarded",
            "command": "status",
            "promote_after_failures": 0,
        }),
    );
    assert!(
        bad_promote_update.contains("must be at least 1")
            || bad_promote_update.contains("out of range")
            || bad_promote_update.contains("Invalid promote_after_failures"),
        "{bad_promote_update}"
    );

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
    let scratch = Scratch::new("failover-failback");
    let data = scratch.data();
    seed_settings(data);
    let primary_key = "sk_rec_primary_3f1b";
    let backup_key = "sk_rec_backup_9d2e";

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

    let real_media = write_real_mp4_fixture(data, "failback_real.mp4", 320, 180, 4);

    // The primary refuses; the destination fails over to the backup and the
    // recording continues there.
    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["recover"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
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
        json!({
            "action": "fanout",
            "targets": ["recover"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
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
    let scratch = Scratch::new("failover-threshold");
    let data = scratch.data();
    seed_settings(data);
    let companion_key = "sk_companion_44aa";
    let gate_primary_key = "sk_gate_primary_77cd";
    let gate_backup_key = "sk_gate_backup_12ef";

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
    assert_eq!(
        added["target"]["failover_policy"]["promote_after_failures"],
        2
    );
    assert_eq!(added["target"]["failover_policy"]["failback"], "manual");

    let real_media = write_real_mp4_fixture(data, "threshold_real.mp4", 320, 180, 4);
    let real_media_str = real_media.to_string_lossy().to_string();

    // First refusal: one failure is below the threshold of two, so the
    // destination stays on its primary and the fan-out reports it refused.
    // The congestion step-down moves the ladder down with it.
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3, "source": &real_media_str}),
    );
    assert_eq!(fanout["published"], 3, "only the companion delivered");
    assert_eq!(fanout["coverage_percent"], 50.0);
    let refused = fanout["refused"]
        .as_array()
        .expect("the refusal is reported");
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
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3, "source": &real_media_str}),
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
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3, "source": &real_media_str}),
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
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3, "source": &real_media_str}),
    );
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["endpoint"], "primary");
    assert_eq!(gate["failover"]["primary_failures"], 1);
    assert_eq!(gate["failover"]["failovers"], 1);
    let fanout = cli_ok(
        data,
        json!({"action": "fanout", "targets": ["gate", "companion"], "frames": 3, "source": &real_media_str}),
    );
    let gate = target_by_id(&fanout, "gate");
    assert_eq!(gate["state"], "live");
    assert_eq!(gate["endpoint"], "backup");
    assert_eq!(gate["failover"]["failovers"], 2);

    let status = cli_ok(data, json!({"action": "status", "id": "gate"}));
    assert_eq!(
        status["target"]["failover_policy"],
        json!({
            "promote_after_failures": 2,
            "failback": "manual",
            "hold_ms": 5000,
        })
    );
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
    let scratch = Scratch::new("failover-parity");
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
            "stream_key": "sk_parity_88bb",
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_backup.port),
            "backup_stream_key": "sk_parity_backup_23cc",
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
        schema["properties"]["promote_after_failures"]["minimum"],
        json!(1)
    );
    assert!(
        schema["properties"]["promote_after_failures"]
            .get("maximum")
            .is_none(),
        "promote_after_failures must carry no artificial upper cap: {schema}"
    );
    assert_eq!(schema["properties"]["hold_ms"]["minimum"], json!(0));
    assert!(
        schema["properties"]["hold_ms"].get("maximum").is_none(),
        "hold_ms must carry no artificial upper cap: {schema}"
    );
    for property in ["source", "test_pattern", "media_source"] {
        assert!(
            schema["properties"][property].is_object(),
            "the served schema describes '{property}': {schema}"
        );
    }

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
        cli_error.contains("Invalid command") || cli_error.contains("is not known"),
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
    let mut body = doc
        .as_object()
        .expect("the declaration is an object")
        .clone();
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
    let actions = control["actions"]
        .as_array()
        .expect("the control lists actions");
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
        "max_frames:uint",
        "yolo:bool",
    ] {
        assert!(
            fields.contains(&field),
            "the widget declares '{field}': {fields:?}"
        );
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

// ---------------------------------------------------------------------------
// Finding #2: Sole destination persists refusal counts on 0-frame failure path
// ---------------------------------------------------------------------------

#[test]
fn sole_destination_persists_refusal_count_and_reaches_promotion_threshold_on_real_media() {
    let scratch = Scratch::new("failover-sole-persist");
    let data = scratch.data();
    seed_settings(data);
    let real_media = write_real_mp4_fixture(data, "sole_real.mp4", 320, 180, 4);
    let real_media_str = real_media.to_string_lossy().to_string();

    let dead_port = reserve_dead_port();
    let rtmp_backup = spawn_loopback_rtmp_fake();
    let backup_key = "sk_sole_backup_99ab";

    cli_ok(
        data,
        json!({
            "action": "add",
            "id": "sole",
            "name": "sole",
            "url": format!("rtmp://127.0.0.1:{dead_port}/live"),
            "stream_key": "sk_sole_primary_11cd",
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_backup.port),
            "backup_stream_key": backup_key,
            "promote_after_failures": 2,
            "width": 320,
            "height": 180,
        }),
    );

    // Fan-out #1: sole destination hits dead primary (1 < threshold 2) -> 0
    // frames published -> CLI exits non-zero truthfully, AND MUST STILL
    // persist `primary_failures = 1`!
    let err1 = cli_err(
        data,
        json!({
            "action": "fanout",
            "targets": ["sole"],
            "frames": 3,
            "source": &real_media_str,
        }),
    );
    assert!(
        err1.contains("delivered 0 frames"),
        "zero-frame fanout must return truthful error: {err1}"
    );
    let status_after_first = cli_ok(data, json!({"action": "status", "id": "sole"}));
    assert_eq!(
        status_after_first["target"]["failover"]["primary_failures"],
        json!(1),
        "primary_failures must persist even when 0 frames published: {status_after_first}"
    );
    assert_eq!(
        status_after_first["target"]["failover"]["active"],
        json!("primary")
    );
    assert_eq!(
        status_after_first["target"]["failover"]["failovers"],
        json!(0)
    );

    // Fan-out #2: loads persisted `primary_failures = 1`, primary refuses a
    // second time -> reaches threshold 2 -> promotes to backup and streams all
    // 3 real-media frames!
    let fanout2 = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["sole"],
            "frames": 3,
            "source": &real_media_str,
        }),
    );
    assert_eq!(fanout2["published"], json!(3));
    assert_eq!(fanout2["video_source"], json!("media_file"));
    assert_eq!(fanout2["audio_source"], json!("media_file"));
    let sole = target_by_id(&fanout2, "sole");
    assert_eq!(sole["state"], json!("live"));
    assert_eq!(sole["endpoint"], json!("backup"));
    assert_eq!(sole["failover"]["active"], json!("backup"));
    assert_eq!(sole["failover"]["failovers"], json!(1));

    let cap_backup = rtmp_backup.stop_and_join();
    assert_eq!(cap_backup.published_key, backup_key);
    assert_eq!(cap_backup.video_messages.len(), 4);
    assert!(!cap_backup.audio_messages.is_empty());
}

// ---------------------------------------------------------------------------
// Finding #3: No silent synthetic media substitution; explicit choice only
// ---------------------------------------------------------------------------

#[test]
fn no_silent_synthetic_media_substitution_and_explicit_test_pattern_reporting() {
    let scratch = Scratch::new("failover-source-truth");
    let data = scratch.data();
    seed_settings(data);
    let real_media = write_real_mp4_fixture(data, "truth_real.mp4", 160, 120, 3);
    let rtmp = spawn_loopback_rtmp_fake();

    cli_ok(
        data,
        json!({
            "action": "add",
            "id": "truth",
            "name": "truth",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "stream_key": "sk_truth_1122",
            "width": 160,
            "height": 120,
        }),
    );

    // 1. Without a live studio frame, a media `source`, or explicit
    //    `test_pattern: true`, fanout MUST refuse truthfully instead of
    //    silently streaming SMPTE color bars.
    let silent_fanout_err = cli_err(
        data,
        json!({"action": "fanout", "targets": ["truth"], "frames": 2}),
    );
    assert!(
        silent_fanout_err.contains("no live studio program frame")
            && silent_fanout_err.contains("test_pattern"),
        "missing live studio frame must refuse truthfully: {silent_fanout_err}"
    );

    // 2. Same for virtual camera publish without live studio / source / test_pattern.
    let silent_vcam_err = cli_err(
        data,
        json!({"action": "vcam", "width": 160, "height": 120, "publish": true}),
    );
    assert!(
        silent_vcam_err.contains("no live studio program frame"),
        "vcam publish without live studio frame must refuse truthfully: {silent_vcam_err}"
    );

    // 3. Explicit `test_pattern: true` succeeds and identifies `test_pattern`.
    let pattern_fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["truth"],
            "frames": 2,
            "test_pattern": true,
        }),
    );
    assert_eq!(pattern_fanout["published"], json!(2));
    assert_eq!(pattern_fanout["video_source"], json!("test_pattern"));
    assert_eq!(pattern_fanout["audio_source"], json!("digital_silence"));

    // 4. Real media file `source` succeeds and identifies `media_file` for both
    //    video and audio, and works for `vcam` publish too.
    let media_fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["truth"],
            "frames": 2,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(media_fanout["published"], json!(2));
    assert_eq!(media_fanout["video_source"], json!("media_file"));
    assert_eq!(media_fanout["audio_source"], json!("media_file"));

    let media_vcam = cli_ok(
        data,
        json!({
            "action": "vcam",
            "width": 160,
            "height": 120,
            "publish": true,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(media_vcam["published"], json!(true));
    assert_eq!(media_vcam["source"], json!("media_file"));

    let _ = rtmp.stop_and_join();
}

// ---------------------------------------------------------------------------
// Finding #1: Established RTMP destination switches to backup mid-stream
// ---------------------------------------------------------------------------

#[test]
fn established_rtmp_destination_fails_over_to_backup_mid_stream_on_real_media() {
    let scratch = Scratch::new("failover-midstream-rtmp");
    let data = scratch.data();
    seed_settings(data);
    // Larger frame size (640x360) with 24 frames so once primary drops after
    // 2 video messages (config + frame 0), subsequent frames reliably fill the
    // OS loopback buffer / observe TCP RST mid-stream and trigger failover.
    let real_media = write_real_mp4_fixture(data, "midstream_real.mp4", 640, 360, 6);

    let rtmp_primary = spawn_rtmp_fake_dropping_after(2);
    let rtmp_backup = spawn_loopback_rtmp_fake();
    let primary_key = "sk_mid_primary_33aa";
    let backup_key = "sk_mid_backup_77bb";

    cli_ok(
        data,
        json!({
            "action": "add",
            "id": "live-mid",
            "name": "live-mid",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp_primary.port),
            "stream_key": primary_key,
            "backup_url": format!("rtmp://127.0.0.1:{}/live", rtmp_backup.port),
            "backup_stream_key": backup_key,
            "bitrate_kbps": 8000,
            "width": 640,
            "height": 360,
            "audio_tracks": 1,
        }),
    );

    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["live-mid"],
            "frames": 24,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(fanout["video_source"], json!("media_file"));
    assert_eq!(fanout["audio_source"], json!("media_file"));
    let target = target_by_id(&fanout, "live-mid");
    assert_eq!(
        target["endpoint"],
        json!("backup"),
        "established RTMP destination must switch to backup mid-stream: {fanout}"
    );
    assert_eq!(target["failover"]["active"], json!("backup"));
    assert_eq!(target["failover"]["failovers"], json!(1));
    assert!(
        target["failover_event"]
            .as_str()
            .is_some_and(|ev| ev.starts_with("failed over:")),
        "mid-stream failover event must be reported: {target}"
    );
    assert_eq!(
        fanout["published"],
        json!(24),
        "all 24 frames delivered across failover"
    );

    let cap_primary = rtmp_primary.stop_and_join();
    assert_eq!(cap_primary.published_key, primary_key);
    assert_eq!(
        cap_primary.video_messages.len(),
        2,
        "primary accepted config + initial frame before dropping mid-stream"
    );

    let cap_backup = rtmp_backup.stop_and_join();
    assert_eq!(cap_backup.published_key, backup_key);
    assert!(
        cap_backup.video_messages.len() >= 2,
        "backup took over mid-stream with sequence header + remaining frames (got {})",
        cap_backup.video_messages.len()
    );
    assert_eq!(
        &cap_backup.video_messages[0].payload[..5],
        &[0x17, 0x00, 0x00, 0x00, 0x00],
        "backup stream opens with AVC sequence header"
    );
    assert!(
        !cap_backup.audio_messages.is_empty(),
        "backup stream carries real media audio after mid-stream failover"
    );
}

// ---------------------------------------------------------------------------
// Findings #4 & #5: Runtime failover defaults + actual mixed encoder sharing
// ---------------------------------------------------------------------------

#[test]
fn encoder_sharing_opens_one_encoder_per_matching_group_and_honors_runtime_failover_defaults() {
    let scratch = Scratch::new("failover-enc-share");
    let data = scratch.data();
    seed_settings(data);
    let real_media = write_real_mp4_fixture(data, "share_real.mp4", 320, 180, 4);

    // Runtime-configurable failover defaults (uncapped: 100 refusals, 7200000 ms
    // hold = 2 hours, manual failback) apply automatically when adding a target.
    for setting in [
        "stream.failover_promote_after_failures=100",
        "stream.failover_hold_ms=7200000",
        "stream.failover_failback=manual",
    ] {
        let out = command(data)
            .args(["--settings-set", setting])
            .output()
            .expect("settings-set runs");
        assert!(
            out.status.success(),
            "settings-set {setting} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let rtmp_1 = spawn_loopback_rtmp_fake();
    let rtmp_2 = spawn_loopback_rtmp_fake();
    let rtmp_3 = spawn_loopback_rtmp_fake();

    // Two matching 320x180@2000kbps destinations + one differing 160x90@1000kbps destination.
    for (id, port, w, h, br) in [
        ("match-a", rtmp_1.port, 320, 180, 2000),
        ("match-b", rtmp_2.port, 320, 180, 2000),
        ("other-c", rtmp_3.port, 160, 90, 1000),
    ] {
        let added = cli_ok(
            data,
            json!({
                "action": "add",
                "id": id,
                "name": id,
                "url": format!("rtmp://127.0.0.1:{port}/live"),
                "stream_key": format!("sk_share_{id}"),
                "width": w,
                "height": h,
                "bitrate_kbps": br,
            }),
        );
        assert_eq!(
            added["target"]["failover_policy"]["promote_after_failures"],
            100
        );
        assert_eq!(added["target"]["failover_policy"]["hold_ms"], 7_200_000);
        assert_eq!(added["target"]["failover_policy"]["failback"], "manual");
    }

    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["match-a", "match-b", "other-c"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(fanout["published"], json!(9));
    assert_eq!(fanout["video_source"], json!("media_file"));
    assert_eq!(fanout["audio_source"], json!("media_file"));

    let sharing = &fanout["encoder_sharing"];
    assert_eq!(sharing["destinations"], json!(3));
    assert_eq!(sharing["encoders"], json!(2));
    assert_eq!(sharing["saved_encoders"], json!(1));
    assert_eq!(
        sharing["actual_encoders_opened"],
        json!(2),
        "must actually open 2 encoders for 2 distinct groups (not 3): {sharing}"
    );
    assert_eq!(sharing["actual_saved_encoders"], json!(1));
    assert_eq!(
        sharing["actual_encode_calls"],
        json!(6),
        "3 frames x 2 groups = 6 actual encode calls (not 9): {sharing}"
    );

    let a = target_by_id(&fanout, "match-a");
    let b = target_by_id(&fanout, "match-b");
    let c = target_by_id(&fanout, "other-c");
    assert_eq!(a["encoder_instance_id"], b["encoder_instance_id"]);
    assert_eq!(a["shared_encoder"], json!(true));
    assert_eq!(b["shared_encoder"], json!(true));
    assert_ne!(a["encoder_instance_id"], c["encoder_instance_id"]);
    assert_eq!(c["shared_encoder"], json!(false));

    let cap1 = rtmp_1.stop_and_join();
    let cap2 = rtmp_2.stop_and_join();
    let cap3 = rtmp_3.stop_and_join();
    assert_eq!(cap1.video_messages.len(), 4);
    assert_eq!(cap2.video_messages.len(), 4);
    assert_eq!(cap3.video_messages.len(), 4);
}

// ---------------------------------------------------------------------------
// Public-path SRT mid-stream failover on real playable MP4 media
// ---------------------------------------------------------------------------

/// Loopback SRT listener backed by `disc_library::transport_srt::SocketLink`
/// that stays open until `stop_and_join()` is called, capturing every live
/// packet `(kind, pts_ms, payload)` delivered over the authenticated SRT wire
/// protocol.
struct LoopbackSrtCapture {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<Vec<(u8, u64, Vec<u8>)>>>,
}

impl LoopbackSrtCapture {
    fn stop_and_join(mut self) -> Vec<(u8, u64, Vec<u8>)> {
        self.stop.store(true, Ordering::SeqCst);
        self.handle
            .take()
            .expect("srt listener thread")
            .join()
            .expect("srt listener joined cleanly")
    }
}

fn spawn_loopback_srt_listener(passphrase: &str) -> LoopbackSrtCapture {
    use disc_library::transport_srt::{
        FecMatrix, PeerRole, SocketLink, SocketOptions, TransportConfig,
    };
    let probe = UdpSocket::bind("127.0.0.1:0").expect("reserve loopback udp port");
    let addr = probe.local_addr().expect("loopback udp addr");
    let port = addr.port();
    drop(probe);

    let pass = passphrase.to_string();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        let cfg = TransportConfig::new(
            120,
            60_000,
            1_400,
            0,
            FecMatrix::new(2, 2).expect("fec matrix"),
            256,
        )
        .expect("srt config");
        let opts = SocketOptions::new(PeerRole::Listener, addr, 0x51A7_0001, 0x51A7_0002);
        let mut link = SocketLink::bind(opts, cfg).expect("srt listener bind");
        link.handshake(Duration::from_secs(60))
            .expect("srt handshake");
        link.negotiate_passphrase(&pass, Duration::from_secs(60))
            .expect("srt passphrase");
        let mut packets = Vec::new();
        while !stop_flag.load(Ordering::SeqCst) {
            match link.receive(Duration::from_millis(20)) {
                Ok(batch) => {
                    for msg in batch {
                        if msg.payload.len() >= 9 {
                            let kind = msg.payload[0];
                            let pts_ms = u64::from_be_bytes(
                                msg.payload[1..9].try_into().expect("pts bytes"),
                            );
                            packets.push((kind, pts_ms, msg.payload[9..].to_vec()));
                        }
                    }
                }
                Err(_) => break,
            }
        }
        packets
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    while UdpSocket::bind(addr).is_ok() {
        assert!(
            Instant::now() < deadline,
            "loopback SRT listener did not bind {addr}"
        );
        thread::sleep(Duration::from_millis(5));
    }

    LoopbackSrtCapture {
        port,
        stop,
        handle: Some(handle),
    }
}

#[test]
fn established_srt_destination_fails_over_to_backup_mid_stream_on_real_media() {
    let scratch = Scratch::new("failover-midstream-srt");
    let data = scratch.data();
    seed_settings(data);
    // Tighten SRT idle timeout so even if ICMP reset is delayed, peer loss
    // is detected cleanly mid-stream.
    let status = command(data)
        .args(["--settings-set", "srt.timeout_ms=500"])
        .status()
        .expect("set srt.timeout_ms");
    assert!(status.success());

    let real_media = write_real_mp4_fixture(data, "midstream_srt_real.mp4", 640, 360, 6);
    let primary_key = "sk_srt_mid_primary_11aa";
    let backup_key = "sk_srt_mid_backup_99zz";

    // Primary SRT listener is the compiled disc-library binary: it accepts
    // config + first video frame (2 packets), then exits and closes its UDP
    // socket mid-stream.
    let (primary_port, primary_child) = spawn_srt_binary_listener(data, primary_key, 2);
    // Backup SRT listener stays open for the entire 24-frame run so every
    // frame after failover delivers cleanly without premature socket close.
    let backup_srt = spawn_loopback_srt_listener(backup_key);

    cli_ok(
        data,
        json!({
            "action": "add",
            "id": "srt-mid",
            "name": "srt-mid",
            "url": format!("srt://127.0.0.1:{primary_port}"),
            "stream_key": primary_key,
            "backup_url": format!("srt://127.0.0.1:{}", backup_srt.port),
            "backup_stream_key": backup_key,
            "bitrate_kbps": 4000,
            "width": 640,
            "height": 360,
            "audio_tracks": 1,
        }),
    );

    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["srt-mid"],
            "frames": 24,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(fanout["video_source"], json!("media_file"));
    assert_eq!(fanout["audio_source"], json!("media_file"));
    let target = target_by_id(&fanout, "srt-mid");
    assert_eq!(
        target["endpoint"],
        json!("backup"),
        "established SRT destination must switch to backup mid-stream: {fanout}"
    );
    assert_eq!(target["failover"]["active"], json!("backup"));
    assert_eq!(target["failover"]["failovers"], json!(1));
    assert!(
        target["failover_event"]
            .as_str()
            .is_some_and(|ev| ev.starts_with("failed over:")),
        "mid-stream SRT failover event must be reported: {target}"
    );
    assert_eq!(
        fanout["published"],
        json!(24),
        "all 24 real-media frames delivered across SRT mid-stream failover"
    );

    let primary_out = primary_child
        .wait_with_output()
        .expect("primary SRT listener exits cleanly");
    assert!(
        primary_out.status.success(),
        "primary SRT listener exited cleanly: {}\n{}",
        String::from_utf8_lossy(&primary_out.stdout),
        String::from_utf8_lossy(&primary_out.stderr)
    );
    let primary_report: Value =
        serde_json::from_slice(&primary_out.stdout).expect("primary SRT report JSON");
    assert!(
        primary_report["packets"]
            .as_array()
            .is_some_and(|p| p.len() >= 2),
        "primary SRT listener received initial packets before dropping: {primary_report}"
    );

    let backup_packets = backup_srt.stop_and_join();
    assert!(
        backup_packets.len() >= 6,
        "backup SRT listener captured config + video + audio after failover (got {})",
        backup_packets.len()
    );
    assert!(
        backup_packets
            .iter()
            .any(|(kind, _, payload)| *kind == 0 && payload.len() >= 11 && payload[0] == 1),
        "backup SRT stream opens with valid AVCC config packet"
    );
    assert!(
        backup_packets.iter().any(|(kind, _, _)| *kind == 1),
        "backup SRT stream carries an H.264 IDR keyframe after failover"
    );
    assert!(
        backup_packets.iter().any(|(kind, _, _)| *kind == 2),
        "backup SRT stream carries subsequent H.264 delta frames after failover"
    );
    assert!(
        backup_packets.iter().any(|(kind, _, _)| *kind == 3),
        "backup SRT stream carries real media audio after failover"
    );
}

// ---------------------------------------------------------------------------
// Runtime-configurable fan-out frame limit + uncapped default + YOLO override
// and runtime memory-budget enforcement on real media
// ---------------------------------------------------------------------------

#[test]
fn fanout_frame_limit_and_media_memory_budget_are_runtime_configurable_and_lifted_by_yolo() {
    let scratch = Scratch::new("failover-frame-limit-yolo");
    let data = scratch.data();
    seed_settings(data);
    let real_media = write_real_mp4_fixture(data, "limit_real.mp4", 160, 120, 6);

    // 1. Default planning accepts > 10,000 frames (no fixed 10,000-frame ceiling).
    let mut state = streaming_outputs::OperationState::from_value(&json!({
        "targets": [{
            "id": "uncapped-check",
            "name": "uncapped-check",
            "url": "rtmp://127.0.0.1:1935/live",
            "protocol": "rtmp",
            "has_stream_key": true,
            "enabled": true,
            "bitrate_kbps": 2000,
            "width": 160,
            "height": 120,
            "frame_rate": 30,
            "codec": "h264",
            "keyframe_interval_seconds": 2,
            "audio_tracks": 1
        }]
    }))
    .expect("state parsed");
    state.targets[0].stream_key = "sk_check".to_string();
    let health = disc_library::stream_health::StreamHealthState::default();
    let plan = streaming_outputs::prepare_fanout_with_policy(
        &json!({
            "action": "fanout",
            "targets": ["uncapped-check"],
            "frames": 25_000,
            "source": real_media.to_string_lossy(),
        }),
        &state,
        &health,
        None,
        false,
    )
    .expect("fanout above 10,000 frames must be allowed when uncapped");
    assert_eq!(plan.frames, 25_000);
    assert_eq!(plan.max_frames_limit, None);

    // 2. Public CLI: configure stream.fanout_max_frames=2 and verify refusal,
    //    per-request YOLO override, per-request max_frames=0 override, and global YOLO.
    let rtmp = spawn_loopback_rtmp_fake();
    cli_ok(
        data,
        json!({
            "action": "add",
            "id": "cfg-limit",
            "name": "cfg-limit",
            "url": format!("rtmp://127.0.0.1:{}/live", rtmp.port),
            "stream_key": "sk_cfg_limit",
            "width": 160,
            "height": 120,
            "audio_tracks": 1,
        }),
    );

    let set_limit = command(data)
        .args(["--settings-set", "stream.fanout_max_frames=2"])
        .status()
        .expect("set stream.fanout_max_frames");
    assert!(set_limit.success());

    let refused = cli_err(
        data,
        json!({
            "action": "fanout",
            "targets": ["cfg-limit"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert!(
        refused.contains("exceeds the configured frame limit (2)"),
        "configured stream.fanout_max_frames=2 must refuse 3 frames: {refused}"
    );

    // Per-request yolo=true lifts the configured frame limit.
    let with_yolo = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["cfg-limit"],
            "frames": 3,
            "yolo": true,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(with_yolo["published"], json!(3));

    // Per-request max_frames=0 lifts the configured frame limit explicitly.
    let with_zero = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["cfg-limit"],
            "frames": 3,
            "max_frames": 0,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(with_zero["published"], json!(3));

    // Tight runtime memory_budget.ceiling_bytes refuses Standard-mode media
    // loading truthfully, and yolo=true lifts it on the same public path.
    let set_mem = command(data)
        .args(["--settings-set", "memory_budget.ceiling_bytes=4096"])
        .status()
        .expect("set memory_budget.ceiling_bytes");
    assert!(set_mem.success());
    let mem_refused = cli_err(
        data,
        json!({
            "action": "fanout",
            "targets": ["cfg-limit"],
            "frames": 2,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert!(
        mem_refused.to_ascii_lowercase().contains("memory"),
        "tight memory ceiling must refuse media fan-out truthfully: {mem_refused}"
    );

    // Global YOLO mode lifts BOTH stream.fanout_max_frames and memory_budget ceiling.
    let set_yolo = command(data)
        .args(["--settings-set", "memory_budget.mode=yolo"])
        .status()
        .expect("set memory_budget.mode=yolo");
    assert!(set_yolo.success());
    let global_yolo_ok = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["cfg-limit"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(global_yolo_ok["published"], json!(3));
    assert_eq!(global_yolo_ok["video_source"], json!("media_file"));
    assert_eq!(global_yolo_ok["audio_source"], json!("media_file"));

    let _ = rtmp.stop_and_join();
}

#[test]
fn adaptive_bitrate_detach_reports_actual_opened_encoders_on_real_media() {
    let scratch = Scratch::new("abr-detach-encoder-telemetry");
    let data = scratch.data();
    seed_settings(data);

    let real_media = write_real_mp4_fixture(data, "abr_detach_real.mp4", 320, 180, 4);
    let rtmp_a = spawn_loopback_rtmp_fake();
    let rtmp_b = spawn_loopback_rtmp_fake();
    let rtmp_c = spawn_loopback_rtmp_fake();

    // Add three identical 320x180@2000kbps destinations so all three start on
    // the exact same shared encoder instance.
    for (id, port) in [
        ("stable-a", rtmp_a.port),
        ("stable-b", rtmp_b.port),
        ("adapt-c", rtmp_c.port),
    ] {
        let added = cli_ok(
            data,
            json!({
                "action": "add",
                "id": id,
                "name": id,
                "url": format!("rtmp://127.0.0.1:{port}/live"),
                "stream_key": format!("sk_abr_{id}"),
                "width": 320,
                "height": 180,
                "bitrate_kbps": 2000,
            }),
        );
        assert_eq!(added["target"]["id"], json!(id));
    }

    // Watch `adapt-c` with a 4-rung ladder ending at 2000 kbps (matching its
    // siblings initially) and a tight RTT step-down threshold so real loopback
    // TCP RTT deterministically steps `adapt-c` down mid-fan-out, detaching it
    // from the shared encoder on frame 0 and adapting its detached encoder in
    // place on frame 1 (without opening a third encoder).
    let watch_out = command(data)
        .args([
            "--stream-health",
            &json!({
                "action": "watch",
                "destination": "adapt-c",
                "protocol": "rtmp",
                "url": format!("rtmp://127.0.0.1:{}/live", rtmp_c.port),
                "rungs": [400, 800, 1500, 2000],
            })
            .to_string(),
        ])
        .output()
        .expect("watch adapt-c");
    assert!(
        watch_out.status.success(),
        "watch adapt-c failed: {}",
        String::from_utf8_lossy(&watch_out.stderr)
    );
    let thresh_out = command(data)
        .args([
            "--stream-health",
            &json!({
                "action": "thresholds",
                "destination": "adapt-c",
                "thresholds": {
                    "rtt_step_down_ms": 0.0001,
                    "rtt_step_up_ms": 0.00001,
                    "jitter_step_down_ms": 0.0,
                    "jitter_step_up_ms": 0.0,
                    "packet_loss_step_down_percent": 0.0,
                    "packet_loss_step_up_percent": 0.0,
                    "dropped_frames_step_down": 0,
                    "dropped_frames_step_up": 0,
                    "send_buffer_step_down_percent": 0.0,
                    "send_buffer_step_up_percent": 0.0,
                    "stable_samples_before_step_up": 100
                }
            })
            .to_string(),
        ])
        .output()
        .expect("configure adapt-c thresholds");
    assert!(
        thresh_out.status.success(),
        "thresholds adapt-c failed: {}",
        String::from_utf8_lossy(&thresh_out.stderr)
    );

    let fanout = cli_ok(
        data,
        json!({
            "action": "fanout",
            "targets": ["stable-a", "stable-b", "adapt-c"],
            "frames": 3,
            "source": real_media.to_string_lossy(),
        }),
    );
    assert_eq!(fanout["published"], json!(9));
    assert_eq!(fanout["video_source"], json!("media_file"));
    assert_eq!(fanout["audio_source"], json!("media_file"));

    let stable_a = target_by_id(&fanout, "stable-a");
    let stable_b = target_by_id(&fanout, "stable-b");
    let adapt_c = target_by_id(&fanout, "adapt-c");

    assert_eq!(stable_a["bitrate_adapted"], json!(false));
    assert_eq!(stable_b["bitrate_adapted"], json!(false));
    assert_eq!(
        adapt_c["bitrate_adapted"],
        json!(true),
        "adapt-c must step down: {fanout}"
    );
    assert!(
        adapt_c["applied_bitrate_kbps"].as_u64().unwrap_or(2000) < 2000,
        "adapt-c bitrate must step down below 2000 kbps: {adapt_c}"
    );
    assert!(
        adapt_c["stream_health"]["step_downs"].as_u64().unwrap_or(0) >= 1,
        "adapt-c must record ABR step_downs: {adapt_c}"
    );

    // Siblings `stable-a` and `stable-b` keep sharing encoder #1 while
    // `adapt-c` detached into encoder #2.
    let shared_id = stable_a["encoder_instance_id"]
        .as_u64()
        .expect("stable-a encoder_instance_id");
    let detached_id = adapt_c["encoder_instance_id"]
        .as_u64()
        .expect("adapt-c encoder_instance_id");
    assert!(shared_id >= 1);
    assert_ne!(
        detached_id, shared_id,
        "detached adapt-c must run on a distinct encoder instance: {fanout}"
    );
    assert_eq!(stable_b["encoder_instance_id"], json!(shared_id));
    assert_eq!(stable_a["shared_encoder"], json!(true));
    assert_eq!(stable_b["shared_encoder"], json!(true));
    assert_eq!(adapt_c["shared_encoder"], json!(false));

    // Telemetry must count BOTH the original shared encoder AND the detached
    // encoder opened on ABR divergence (and NOT a 3rd encoder on subsequent
    // in-place step-downs of the already-unshared encoder).
    let sharing = &fanout["encoder_sharing"];
    assert_eq!(
        sharing["actual_encoders_opened"],
        json!(2),
        "actual_encoders_opened must include the detached ABR encoder: {sharing}"
    );
    assert_eq!(
        sharing["actual_saved_encoders"],
        json!(1),
        "actual_saved_encoders must equal 3 destinations - 2 opened encoders: {sharing}"
    );
    assert_eq!(sharing["encoders"], json!(2));
    assert_eq!(sharing["saved_encoders"], json!(1));
    let calls = sharing["actual_encode_calls"]
        .as_u64()
        .expect("actual_encode_calls");
    assert!(
        (4..=5).contains(&calls),
        "3 frames with 1 shared group + 1 post-frame-0 detached encoder must execute 4..=5 encodes (not 9): {sharing}"
    );

    let cap_a = rtmp_a.stop_and_join();
    let cap_b = rtmp_b.stop_and_join();
    let cap_c = rtmp_c.stop_and_join();
    assert_eq!(cap_a.video_messages.len(), 4);
    assert_eq!(cap_b.video_messages.len(), 4);
    let c_seq_headers = cap_c
        .video_messages
        .iter()
        .filter(|m| m.payload.len() >= 2 && m.payload[1] == 0x00)
        .count();
    let c_coded_frames = cap_c
        .video_messages
        .iter()
        .filter(|m| m.payload.len() >= 2 && m.payload[1] == 0x01)
        .count();
    assert_eq!(
        c_coded_frames, 3,
        "detached adapt-c must still deliver all 3 coded H.264 frames"
    );
    assert!(
        c_seq_headers >= 2,
        "detached adapt-c must emit updated AVC sequence header(s) after bitrate adaptation, got {c_seq_headers}"
    );
}
