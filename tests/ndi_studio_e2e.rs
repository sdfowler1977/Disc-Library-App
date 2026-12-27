//!
//! End-to-end checks for the native NDI studio input and output.
//!
//! Covers:
//! - CLI (`--ndi-studio`): start, case-insensitive action/name normalization,
//!   strict field rejection, YOLO mode reporting, discovery receipts.
//! - MCP `--serve`: strict tool schema (`additionalProperties: false`), a
//!   live Studio program (colour scene through the real capture engine)
//!   streamed to an independent wire-level NDI receiver (handshake, SHQ2
//!   video header, scene dimensions, packet continuity), the production MCP
//!   receiver session decoding the same feed, endpoint session reporting,
//!   non-destructive restart, and YOLO R16 memory budget restoration on
//!   `stop`.
//! - Operations widget `.dzv3`: digest parity and strict action/field contract.
//! - Relocated binary execution from an empty foreign working directory.
//!
//! The wire-level receiver in this file is deliberately independent of the
//! production module: it carries its own port of the NDI scrambler and packet
//! framing, so a defect in the product codec cannot hide behind a mirrored
//! test implementation.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime},
};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "dl-ndi-e2e-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir);
    command
}

fn relocated(binary: &Path, dir: &Path, cwd: &Path) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(cwd);
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir);
    command
}

fn run_cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let (ok, stdout, stderr) = run_cli(dir, args);
    assert!(ok, "{args:?} failed: {stderr}");
    serde_json::from_str(&stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}\n{stdout}"))
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

fn seed_settings(data: &Path) {
    let mut lines = vec!["0".to_string(); 16];
    lines[9] = "true".to_string();
    let text = lines.join("\n") + "\n";
    fs::write(data.join("settings"), text).unwrap();
}

struct Serve {
    child: Child,
    address: String,
    key: String,
}

impl Serve {
    fn start(data: PathBuf) -> Self {
        seed_settings(&data);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = process(&data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let address = loop {
            line.clear();
            let read = reader.read_line(&mut line).unwrap();
            if read > 0 && line.contains("127.0.0.1") {
                break line
                    .split_whitespace()
                    .find(|part| part.contains("127.0.0.1"))
                    .unwrap()
                    .to_string();
            }
            assert!(Instant::now() < deadline, "server did not announce its address");
            std::thread::sleep(Duration::from_millis(20));
        };
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(10);
        let key = loop {
            if let Ok(key) = fs::read_to_string(&key_path) {
                if !key.trim().is_empty() {
                    break key.trim().to_string();
                }
            }
            assert!(Instant::now() < deadline, "server did not write its bearer key");
            std::thread::sleep(Duration::from_millis(20));
        };
        let address = address
            .trim_end_matches("/mcp")
            .trim_end_matches('/')
            .to_string();
        Serve {
            child,
            address,
            key,
        }
    }

    fn post(&self, body: &Value) -> (u16, Vec<u8>) {
        let host = self
            .address
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.key,
            payload.len()
        );
        let mut stream = TcpStream::connect(host).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("an HTTP response has headers");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, raw[split + 4..].to_vec())
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
        let (status, bytes) = self.post(&body);
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        serde_json::from_slice(&bytes).unwrap()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(reply.get("error").is_none(), "transport error for {name}: {reply}");
        reply["result"].clone()
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], json!(false), "{name} failed: {result}");
        result["structuredContent"].clone()
    }

    fn wait_capture(
        &self,
        label: &str,
        mut predicate: impl FnMut(&Value) -> bool,
    ) -> Value {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let status = self.ok("studio_status", json!({}));
            if predicate(&status["capture"]) {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for studio capture readiness ({label}): {}",
                status["capture"]
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// An independent wire-level NDI receiver (no production code shared).
// ---------------------------------------------------------------------------

const W_VIDEO: u16 = 0;
const W_AUDIO: u16 = 1;
const W_TEXT: u16 = 2;
const W_VERSION_TEXT: u16 = 1;

fn wire_scramble_type1(buf: &mut [u8], seed: u32, do_scramble: bool) {
    let len = buf.len();
    let seed64 = ((seed as u64) << 32) | seed as u64;
    let mut seed1 = seed64 ^ 0xb711674bd24f4b24;
    let mut seed2 = seed64 ^ 0xb080d84f1fe3bf44;
    if len >= 8 {
        for chunk in buf.chunks_exact_mut(8) {
            let mut blob = u64::from_ne_bytes(chunk.try_into().unwrap());
            let mut temp = seed1;
            seed1 = seed2;
            temp ^= temp << 23;
            temp = ((seed1 >> 9 ^ temp) >> 17) ^ temp ^ seed1;
            if do_scramble {
                seed2 = temp ^ blob;
                blob ^= temp.wrapping_add(seed1);
            } else {
                blob ^= temp.wrapping_add(seed1);
                seed2 = temp ^ blob;
            }
            chunk.copy_from_slice(&blob.to_ne_bytes());
        }
    }
    let remainder = &mut buf[len - len % 8..];
    if !remainder.is_empty() {
        let mut padded = remainder.to_vec();
        padded.resize(8, 0);
        let mut blob = u64::from_ne_bytes(padded.try_into().unwrap());
        seed1 ^= seed1 << 23;
        seed1 = ((seed2 >> 9 ^ seed1) >> 17) ^ seed1 ^ seed2;
        blob ^= seed1.wrapping_add(seed2);
        remainder.copy_from_slice(&blob.to_ne_bytes()[..remainder.len()]);
    }
}

fn wire_scramble_type2(buf: &mut [u8], mut seed: u32, do_scramble: bool) {
    const XOR_TABLE: &[u8] = &[
        0x4e, 0x44, 0x49, 0xae, 0x2c, 0x20, 0xa9, 0x32, 0x30, 0x31, 0x37, 0x20, 0x4e, 0x65, 0x77,
        0x54, 0x65, 0x6b, 0x2c, 0x20, 0x50, 0x72, 0x6f, 0x70, 0x72, 0x69, 0x65, 0x74, 0x79, 0x20,
        0x61, 0x6e, 0x64, 0x20, 0x43, 0x6f, 0x6e, 0x66, 0x69, 0x64, 0x65, 0x6e, 0x74, 0x69, 0x61,
        0x6c, 0x2e, 0x20, 0x59, 0x6f, 0x75, 0x20, 0x61, 0x72, 0x65, 0x20, 0x69, 0x6e, 0x20, 0x76,
        0x69, 0x6f, 0x6c, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x20, 0x6f, 0x66, 0x20, 0x74, 0x68, 0x65,
        0x20, 0x4e, 0x44, 0x49, 0xae, 0x20, 0x53, 0x44, 0x4b, 0x20, 0x6c, 0x69, 0x63, 0x65, 0x6e,
        0x73, 0x65, 0x20, 0x61, 0x74, 0x20, 0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x65,
        0x77, 0x2e, 0x74, 0x6b, 0x2f, 0x6e, 0x64, 0x69, 0x73, 0x64, 0x6b, 0x5f, 0x6c, 0x69, 0x63,
        0x65, 0x6e, 0x73, 0x65, 0x2f, 0x00, 0x00, 0x00,
    ];
    let len = buf.len();
    if do_scramble {
        for (idx, byte) in buf.iter_mut().enumerate().take(len.min(XOR_TABLE.len())) {
            *byte ^= XOR_TABLE[idx];
        }
    }
    if len >= 8 {
        for chunk in buf.chunks_exact_mut(8) {
            let mut blob = u64::from_le_bytes(chunk.try_into().unwrap());
            let temp = seed as i64;
            let key = (temp
                .wrapping_mul(len as i64)
                .wrapping_mul(-0x61c8864680b583eb) as u64)
                .wrapping_add(0xc42bd7dee6270f1b);
            if do_scramble {
                blob = blob.wrapping_sub(0x2daa8c593b1b4591);
                blob = (blob as i64).wrapping_mul(-0x61c8864680b583eb) as u64;
                blob ^= key;
                seed = (blob & 0xffffffff) as u32;
            } else {
                seed = (blob & 0xffffffff) as u32;
                blob ^= key;
                blob = (blob as i64).wrapping_mul(-0xe217c1e66c88cc3) as u64;
                blob = blob.wrapping_add(0x2daa8c593b1b4591);
            }
            chunk.copy_from_slice(&blob.to_le_bytes());
        }
    }
    if !do_scramble {
        for (idx, byte) in buf.iter_mut().enumerate().take(len.min(XOR_TABLE.len())) {
            *byte ^= XOR_TABLE[idx];
        }
    }
}

fn wire_text_packet(version: u16, xml: &str) -> Vec<u8> {
    let mut block = Vec::with_capacity(9 + xml.len());
    block.extend_from_slice(&[0u8; 8]);
    block.extend_from_slice(xml.as_bytes());
    block.push(0);
    let seed = block.len() as u32;
    wire_scramble_type1(&mut block, seed, true);
    let mut packet = Vec::with_capacity(12 + block.len());
    packet.extend_from_slice(&(version | 0x8000).to_le_bytes());
    packet.extend_from_slice(&W_TEXT.to_le_bytes());
    packet.extend_from_slice(&8u32.to_le_bytes());
    packet.extend_from_slice(&((block.len() - 8) as u32).to_le_bytes());
    packet.extend_from_slice(&block);
    packet
}

struct WirePacket {
    kind: u16,
    header: Vec<u8>,
    payload: Vec<u8>,
}

fn read_wire_packet(stream: &mut TcpStream) -> std::io::Result<WirePacket> {
    let mut head = [0u8; 12];
    stream.read_exact(&mut head)?;
    let version = u16::from_le_bytes([head[0], head[1]]) & 0x7fff;
    let kind = u16::from_le_bytes([head[2], head[3]]);
    let header_size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    let payload_size = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
    let mut block = vec![0u8; header_size + payload_size];
    stream.read_exact(&mut block)?;
    let seed = block.len() as u32;
    let header_end = if kind == W_TEXT { block.len() } else { header_size };
    if version > 2 {
        wire_scramble_type2(&mut block[..header_end], seed, false);
    } else {
        wire_scramble_type1(&mut block[..header_end], seed, false);
    }
    Ok(WirePacket {
        kind,
        header: block[..header_size].to_vec(),
        payload: block[header_size..].to_vec(),
    })
}

fn wire_xml_attr(xml: &str, element: &str, attr: &str) -> Option<String> {
    let start = xml.find(&format!("<{element}"))?;
    let tag = &xml[start..];
    let end = tag.find('>')?;
    let tag = &tag[..end];
    let key = format!("{attr}=\"");
    let from = tag.find(&key)? + key.len();
    let rest = &tag[from..];
    let quote = rest.find('"')?;
    Some(rest[..quote].to_string())
}

/// Connect to an NDI source, greet it, and collect the greeting plus the
/// first two video packets. Returns the source identify name, the video
/// header geometry of the first packet, the video and audio packet counts
/// collected, and the still-open receiver connection so the source keeps
/// listing the session.
fn wire_receive(
    port: u16,
    expected_width: u32,
    expected_height: u32,
) -> (String, (u32, u32), usize, usize, TcpStream) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts");
    stream.set_nodelay(true).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    // Greet the source exactly as an NDI receiver does.
    stream
        .write_all(&wire_text_packet(
            W_VERSION_TEXT,
            "<ndi_version text=\"3\" video=\"5\" audio=\"4\" sdk=\"e2e\" platform=\"LINUX\"/>",
        ))
        .unwrap();
    stream
        .write_all(&wire_text_packet(
            W_VERSION_TEXT,
            "<ndi_identify name=\"E2E WIRE RECEIVER\"/>",
        ))
        .unwrap();
    stream
        .write_all(&wire_text_packet(
            W_VERSION_TEXT,
            "<ndi_video quality=\"high\"/>",
        ))
        .unwrap();
    stream
        .write_all(&wire_text_packet(
            W_VERSION_TEXT,
            "<ndi_enabled_streams text=\"true\" video=\"true\" audio=\"true\"/>",
        ))
        .unwrap();

    let mut source_name = String::new();
    let mut geometry: Option<(u32, u32)> = None;
    let mut video_packets = 0usize;
    let mut audio_packets = 0usize;
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if geometry.is_some() && video_packets >= 2 {
            break;
        }
        let packet = match read_wire_packet(&mut stream) {
            Ok(packet) => packet,
            Err(error) => panic!("the wire receiver read a packet: {error}"),
        };
        match packet.kind {
            W_TEXT => {
                let end = packet
                    .payload
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(packet.payload.len());
                let xml = String::from_utf8_lossy(&packet.payload[..end]).into_owned();
                if source_name.is_empty() {
                    if let Some(name) = wire_xml_attr(&xml, "ndi_identify", "name") {
                        source_name = name;
                    }
                }
            }
            W_VIDEO => {
                assert!(
                    packet.header.len() >= 57,
                    "the video header carries {} bytes",
                    packet.header.len()
                );
                assert_eq!(&packet.header[..4], b"SHQ2", "the payload is SpeedHQ 4:2:2");
                let width = u32::from_le_bytes(packet.header[4..8].try_into().unwrap());
                let height = u32::from_le_bytes(packet.header[8..12].try_into().unwrap());
                assert_eq!(
                    (width, height),
                    (expected_width, expected_height),
                    "the program frame carries the scene geometry"
                );
                assert!(
                    !packet.payload.is_empty(),
                    "the SpeedHQ payload is not empty"
                );
                video_packets += 1;
                if geometry.is_none() {
                    geometry = Some((width, height));
                }
            }
            W_AUDIO => {
                assert!(
                    packet.header.len() >= 16,
                    "the audio header carries {} bytes",
                    packet.header.len()
                );
                assert_eq!(&packet.header[..4], b"sowt", "the program audio is PCM sowt");
                let samples = u32::from_le_bytes(packet.header[4..8].try_into().unwrap());
                let channels = u32::from_le_bytes(packet.header[8..12].try_into().unwrap());
                assert!(
                    (1..=16).contains(&channels),
                    "the audio header declares {channels} channels"
                );
                assert_eq!(
                    packet.payload.len(),
                    samples as usize * channels as usize * 2,
                    "the sowt payload holds whole sample frames"
                );
                audio_packets += 1;
            }
            other => panic!("unexpected packet kind {other}"),
        }
    }
    assert!(!source_name.is_empty(), "the source greeted with an identify name");
    assert!(
        geometry.is_some(),
        "the source streamed a video packet of the scene geometry"
    );
    assert!(video_packets >= 2, "the program streams continuously");
    (
        source_name,
        geometry.unwrap(),
        video_packets,
        audio_packets,
        stream,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn ndi_studio_command_line_normalizes_actions_and_refuses_unknown_fields() {
    let data = scratch("ndi-cli");

    let receipt = cli(
        &data,
        &[
            "--ndi-studio",
            "start",
            r#"{"name":"cam-ndi","bind":"127.0.0.1","port":0}"#,
        ],
    );
    assert_eq!(receipt["endpoint"], "cam-ndi");
    assert_eq!(receipt["state"], "listening");
    assert!(receipt["port"].as_u64().unwrap_or(0) > 0);
    assert_eq!(receipt["program"], json!(false));
    assert_eq!(receipt["resource_mode"], "standard");

    // Case-insensitive action and trimmed name work identically in validator and executor (P2-4).
    let upper = cli(
        &data,
        &[
            "--ndi-studio",
            r#"{"action":"START","name":"  cam-upper  ","bind":"127.0.0.1","port":0,"yolo":true}"#,
        ],
    );
    assert_eq!(upper["endpoint"], "cam-upper");
    assert_eq!(upper["state"], "listening");
    assert_eq!(upper["resource_mode"], "yolo");

    let status = cli(&data, &["--ndi-studio", "status"]);
    assert_eq!(status["state"], "absent");
    assert_eq!(status["sessions"], json!([]));
    assert!(status["resource_mode"].is_string());

    // Strict field rejection refuses unknown fields and bad actions.
    let (ok, _, stderr) = run_cli(
        &data,
        &["--ndi-studio", "start", r#"{"name":"cam1","unknown_field":1}"#],
    );
    assert!(!ok, "an unknown field is refused");
    assert!(stderr.contains("unknown_field"), "{stderr}");

    let (ok, _, stderr) = run_cli(&data, &["--ndi-studio", "rewind"]);
    assert!(!ok, "an unknown action is refused");
    assert!(
        stderr.contains("discover, start, stop, status, sessions, connect or disconnect"),
        "{stderr}"
    );

    // connect requires a source target.
    let (ok, _, stderr) = run_cli(&data, &["--ndi-studio", "connect"]);
    assert!(!ok, "connect without a url is refused");
    assert!(stderr.contains("connect requires an NDI source target"), "{stderr}");

    // Discovery produces a valid receipt; every entry carries its address.
    let discover = cli(
        &data,
        &["--ndi-studio", r#"{"action":"discover","timeout_ms":1500}"#],
    );
    assert!(discover["count"].as_u64().is_some(), "{discover}");
    let sources = discover["sources"].as_array().expect("sources array");
    assert_eq!(sources.len(), discover["count"].as_u64().unwrap() as usize);
    for source in sources {
        assert!(source["name"].as_str().is_some(), "{source}");
        assert!(source["host"].as_str().is_some(), "{source}");
        assert!(source["port"].as_u64().unwrap_or(0) > 0, "{source}");
    }

    let _ = fs::remove_dir_all(&data);
}

#[test]
fn ndi_studio_mcp_streams_the_live_program_to_a_wire_level_receiver() {
    let data = scratch("ndi-mcp");
    let server = Serve::start(data.clone());

    let tools = server.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == "ndi_studio")
        .cloned()
        .expect("the NDI studio tool is published");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"].as_object().expect("schema properties");
    for field in ["action", "name", "url", "bind", "port", "timeout_ms", "yolo"] {
        assert!(
            properties.contains_key(field),
            "the schema exposes {field}: {properties:?}"
        );
    }
    assert_eq!(
        properties["action"]["enum"],
        json!(["discover", "start", "stop", "status", "sessions", "connect", "disconnect"])
    );

    // 1. Start the source endpoint with YOLO mode enabled.
    let port = free_port();
    let started = server.ok(
        "ndi_studio",
        json!({
            "action": "start",
            "name": "ndi-e2e-src",
            "bind": "127.0.0.1",
            "port": port,
            "yolo": true,
        }),
    );
    assert_eq!(started["state"], "listening");
    assert_eq!(started["port"], json!(port));
    assert_eq!(started["resource_mode"], "yolo");

    // 2. Drive the real Studio capture engine with a deterministic colour
    //    scene so the program feed carries real SHQ2-encoded frames.
    server.ok("scene_new", json!({"name":"ndi-e2e","width":320,"height":180}));
    server.ok("scene_switch", json!({"scene":"ndi-e2e"}));
    server.ok("source_switch", json!({"kind":"color","id":"c1","layer":"backdrop"}));
    let capture = server.ok("capture_start", json!({"name":"ndi-live"}));
    assert_eq!(capture["running"], json!(true));
    server.wait_capture("the program publishes frames", |cap| {
        cap["running"] == json!(true) && cap["frames"].as_u64().unwrap_or(0) >= 3
    });

    // 3. An independent wire-level receiver performs the NDI handshake and
    //    reads the live program: identify name, SHQ2 geometry, continuity.
    //    The returned stream stays open so the source keeps its session.
    let (source_name, geometry, video_packets, audio_packets, wire_stream) =
        wire_receive(port, 320, 180);
    assert!(
        source_name.contains("ndi-e2e-src"),
        "the source identify names the endpoint: {source_name}"
    );
    assert_eq!(geometry, (320, 180));
    assert!(video_packets >= 2);
    assert!(audio_packets >= 1, "the program streams its mixed audio");

    // 4. The production MCP receiver session decodes the same feed.
    let connected = server.ok(
        "ndi_studio",
        json!({
            "action": "connect",
            "name": "ndi-e2e-view",
            "url": format!("127.0.0.1:{port}"),
        }),
    );
    assert_eq!(connected["role"], "receiver");
    let deadline = Instant::now() + Duration::from_secs(30);
    let view_status = loop {
        let status = server.ok("ndi_studio", json!({"action": "status", "name": "ndi-e2e-view"}));
        if status["frames"].as_u64().unwrap_or(0) >= 1 {
            break status;
        }
        assert!(Instant::now() < deadline, "the MCP receiver decoded no frame: {status}");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(view_status["state"], "connected");
    assert!(
        view_status["source"]
            .as_str()
            .unwrap_or("")
            .contains("ndi-e2e-src"),
        "{view_status}"
    );
    assert!(view_status["video_packets"].as_u64().unwrap_or(0) >= 1);

    // 5. The endpoint reports both receivers with real packet counts.
    let status = server.ok("ndi_studio", json!({"action": "status", "name": "ndi-e2e-src"}));
    assert_eq!(status["state"], "listening");
    assert_eq!(status["program"], json!(true));
    assert_eq!(status["resource_mode"], "yolo");
    let sessions = status["sessions"].as_array().expect("endpoint sessions");
    assert!(sessions.len() >= 2, "both receivers are listed: {sessions:?}");
    let video_total: u64 = sessions
        .iter()
        .map(|session| session["video_packets"].as_u64().unwrap_or(0))
        .sum();
    assert!(video_total >= 2, "the endpoint streamed real video: {sessions:?}");

    let listed = server.ok("ndi_studio", json!({"action": "sessions", "name": "ndi-e2e-src"}));
    assert!(
        listed["sessions"].as_array().map(Vec::len).unwrap_or(0) >= 2,
        "{listed}"
    );

    // The wire receiver's session leaves the list once its connection closes.
    drop(wire_stream);
    let deadline = Instant::now() + Duration::from_secs(10);
    let remaining = loop {
        let after = server.ok("ndi_studio", json!({"action": "sessions", "name": "ndi-e2e-src"}));
        let count = after["sessions"].as_array().map(Vec::len).unwrap_or(0);
        if count < 2 {
            break count;
        }
        assert!(
            Instant::now() < deadline,
            "the closed wire session stays listed: {after}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(remaining, 1, "only the MCP receiver stays connected");

    // 6. Stop the capture, disconnect, and stop the endpoint: the YOLO R16
    //    budget is restored once the last YOLO session ends (P2-5).
    server.ok("capture_stop", json!({}));
    let disconnected = server.ok(
        "ndi_studio",
        json!({"action": "disconnect", "name": "ndi-e2e-view"}),
    );
    assert_eq!(disconnected["state"], "disconnected");

    let stopped = server.ok("ndi_studio", json!({"action": "stop", "name": "ndi-e2e-src"}));
    assert_eq!(stopped["state"], "stopped");
    assert_eq!(stopped["resource_mode"], "standard");

    drop(server);
    let _ = fs::remove_dir_all(&data);
}

#[test]
fn ndi_studio_operations_widget_declares_the_control_with_valid_digest() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("the operations widget ships");
    let declaration: Value = serde_json::from_str(&raw).expect("the widget is JSON");
    let digest = declaration["content_digest"]
        .as_str()
        .expect("the widget carries its digest")
        .to_string();
    let mut body = declaration.as_object().unwrap().clone();
    body.remove("content_digest");
    let recomputed = format!("sha256:{}", {
        let canonical = serde_json::to_string(&Value::Object(body)).unwrap();
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        sha2::Digest::update(&mut hasher, canonical.as_bytes());
        let out = sha2::Digest::finalize(hasher);
        out.iter().map(|b| format!("{b:02x}")).collect::<String>()
    });
    assert_eq!(digest, recomputed, "the widget digest matches its content");

    let controls = declaration["controls"]
        .as_object()
        .expect("the widget has controls");
    assert!(controls.contains_key("whep_studio"));
    let control = controls
        .get("ndi_studio")
        .expect("the NDI studio control is declared");
    assert_eq!(control["label"], "NDI studio source");
    assert_eq!(
        control["actions"],
        json!(["discover", "start", "stop", "status", "sessions", "connect", "disconnect"])
    );
    assert_eq!(
        control["fields"],
        json!([
            "name:text",
            "url:text",
            "bind:text",
            "port:uint",
            "timeout_ms:uint",
            "yolo:bool"
        ])
    );
}

#[test]
fn ndi_studio_relocated_binary_starts_and_stops_from_a_foreign_directory() {
    let root = scratch("ndi-relocated");
    let data = root.join("data");
    let install = root.join("install");
    let outside = root.join("outside");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&install).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let source = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let binary = install.join(source.file_name().unwrap());
    fs::copy(source, &binary).unwrap();

    let output = relocated(&binary, &data, &outside)
        .args([
            "--ndi-studio",
            "start",
            r#"{"name":"rel-ndi","bind":"127.0.0.1","port":0}"#,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the relocated command line failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).expect("the receipt is JSON");
    assert_eq!(receipt["state"], "listening");
    assert!(receipt["port"].as_u64().unwrap_or(0) > 0);

    seed_settings(&data);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let mut child = relocated(&binary, &data, &outside)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    let address = loop {
        line.clear();
        let read = reader.read_line(&mut line).unwrap();
        if read > 0 && line.contains("127.0.0.1") {
            break line
                .split_whitespace()
                .find(|part| part.contains("127.0.0.1"))
                .unwrap()
                .to_string();
        }
        assert!(Instant::now() < deadline, "server did not announce its address");
        std::thread::sleep(Duration::from_millis(20));
    };
    let key_path = data.join("server.key");
    let deadline = Instant::now() + Duration::from_secs(10);
    let key = loop {
        if let Ok(key) = fs::read_to_string(&key_path) {
            if !key.trim().is_empty() {
                break key.trim().to_string();
            }
        }
        assert!(Instant::now() < deadline, "server did not write its bearer key");
        std::thread::sleep(Duration::from_millis(20));
    };
    let address = address.trim_end_matches("/mcp").trim_end_matches('/').to_string();
    let host = address
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .to_string();

    let post = |body: &Value| -> Value {
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let mut stream = TcpStream::connect(&host).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("an HTTP response has headers");
        let body = &raw[split + 4..];
        serde_json::from_slice(body).unwrap_or_else(|error| {
            panic!("bad MCP response body ({error}): {}", String::from_utf8_lossy(&raw))
        })
    };
    let call = |name: &str, arguments: Value| -> Value {
        let reply = post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}}));
        assert_eq!(reply["result"]["isError"], json!(false), "{name} failed: {reply}");
        reply["result"]["structuredContent"].clone()
    };

    let stream_port = free_port();
    let started = call(
        "ndi_studio",
        json!({
            "action": "start",
            "name": "rel-ndi",
            "bind": "127.0.0.1",
            "port": stream_port,
        }),
    );
    assert_eq!(started["state"], "listening");
    assert_eq!(started["port"], json!(stream_port));

    let status = call("ndi_studio", json!({"action": "status", "name": "rel-ndi"}));
    assert_eq!(status["state"], "listening");

    let stopped = call("ndi_studio", json!({"action": "stop", "name": "rel-ndi"}));
    assert_eq!(stopped["state"], "stopped");

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&root);
}