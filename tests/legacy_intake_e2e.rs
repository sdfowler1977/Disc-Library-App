//! End-to-end coverage for the legacy tape and container intake vertical:
//! real DV/DIF, FLV and AVI fixtures probed, demuxed and converted through
//! the command line, the served RPC surface, the settings registry and the
//! operations widget declaration.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[path = "support/tls12_loopback.rs"]
mod tls12_loopback;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
const DIF_BLOCK_SIZE: usize = 80;
const DV_PACK_TIMECODE: u8 = 0x13;
const AUDIO_PAYLOAD: &[u8] = &[
    0x10, 0x20, 0x30, 0x40, 0x11, 0x21, 0x31, 0x41, 0x12, 0x22, 0x32, 0x42, 0x13, 0x23, 0x33, 0x43,
    0x14, 0x24, 0x34, 0x44, 0x15, 0x25, 0x35, 0x45, 0x16, 0x26, 0x36, 0x46, 0x17, 0x27, 0x37, 0x47,
    0x18, 0x28, 0x38, 0x48, 0x19, 0x29, 0x39, 0x49,
];

struct Scratch {
    path: PathBuf,
    created: bool,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let root = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..1024 {
            let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
            let path = root.join(format!("intake-{label}-{pid}-{nanos}-{seq}"));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Scratch {
                        path,
                        created: true,
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("the scratch folder is created at {}: {err}", path.display()),
            }
        }
        panic!("could not allocate a unique scratch directory for {label}");
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn data(&self) -> PathBuf {
        let data = self.path.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.created {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .current_dir(data)
        .args(args)
        .env("DISC_LIBRARY_DATA", data);
    command
}

fn cli_ok_env(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let mut cmd = command(data, args);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let output = cmd.output().expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails_env(data: &Path, args: &[&str], remove_envs: &[&str]) -> String {
    let mut cmd = command(data, args);
    for k in remove_envs {
        cmd.env_remove(k);
    }
    let output = cmd.output().expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn intake_cli(data: &Path, input: Value) -> Value {
    let text = input.to_string();
    cli_ok(data, &["--legacy-intake", &text])
}

fn intake_cli_fails(data: &Path, input: Value) -> String {
    let text = input.to_string();
    cli_fails(data, &["--legacy-intake", &text])
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        Self::start_with_env(data, &[])
    }

    fn start_with_env(data: &Path, envs: &[(&str, &str)]) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut cmd = command(data, &["--serve", &port.to_string()]);
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let child = cmd
            .stdout(Stdio::piped())
            .spawn()
            .expect("the server starts");
        // Own the child before checking startup so a failed assertion also stops it.
        let mut server = Server {
            port,
            key: String::new(),
            child,
        };
        let mut stdout = BufReader::new(
            server
                .child
                .stdout
                .take()
                .expect("the server prints its address"),
        );
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        assert_eq!(line.trim(), format!("http://127.0.0.1:{port}/mcp"));
        server.key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts")
            .trim()
            .to_owned();
        server
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "legacy-intake-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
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

// ---------------------------------------------------------------------------
// Real synthetic legacy fixtures
// ---------------------------------------------------------------------------

fn build_dv(pal: bool, frames: u64, timecode: Option<(u8, u8, u8, u8, bool)>) -> Vec<u8> {
    let difsegs = if pal { 12 } else { 10 };
    let mut out = Vec::new();
    let picture_block = vec![0x96; DIF_BLOCK_SIZE];
    let sound_block = vec![0x76; DIF_BLOCK_SIZE];
    for _ in 0..frames {
        for _ in 0..difsegs {
            for _ in 0..108 {
                out.extend_from_slice(&picture_block);
            }
            for _ in 0..16 {
                out.extend_from_slice(&sound_block);
            }
            let mut subcode = vec![0x3F; DIF_BLOCK_SIZE];
            if let Some((hours, minutes, seconds, frame_count, drop_frame)) = timecode {
                subcode[1] = DV_PACK_TIMECODE;
                subcode[4] = if drop_frame { 0x80 } else { 0x00 };
                subcode[5] = hours;
                subcode[6] = minutes;
                subcode[7] = seconds;
                subcode[8] = frame_count;
            }
            out.extend_from_slice(&subcode);
        }
    }
    if pal {
        out[2] = 0x40;
    }
    out
}

fn flv_tag(kind: u8, timestamp_ms: u32, body: &[u8]) -> Vec<u8> {
    let mut out = vec![kind];
    out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&timestamp_ms.to_be_bytes()[1..]);
    out.push(0);
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(body);
    out
}

fn flv_header() -> Vec<u8> {
    let mut out = b"FLV\x01\x05".to_vec();
    out.extend_from_slice(&9u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

fn build_metadata(duration: f64, width: u32, height: u32, framerate: f64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&10u16.to_be_bytes());
    out.extend_from_slice(b"onMetaData");
    out.push(0x08);
    out.extend_from_slice(&4u32.to_be_bytes());
    for (key, value) in [
        ("duration", duration),
        ("width", width as f64),
        ("height", height as f64),
        ("framerate", framerate),
    ] {
        out.extend_from_slice(&(key.len() as u16).to_be_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(0x00);
        out.extend_from_slice(&value.to_be_bytes());
    }
    out
}

fn build_flv() -> Vec<u8> {
    let mut out = flv_header();
    out.extend_from_slice(&flv_tag(18, 0, &build_metadata(1000.0, 320, 240, 25.0)));
    out.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x12, 0x10]));
    out.extend_from_slice(&flv_tag(
        9,
        0,
        &[0x17, 0x01, 0x00, 0x00, 0x00, 0x11, 0x22, 0x33, 0x44],
    ));
    out.extend_from_slice(&flv_tag(8, 23, &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24]));
    out.extend_from_slice(&flv_tag(
        9,
        40,
        &[0x27, 0x01, 0x00, 0x00, 0x00, 0x55, 0x66, 0x77, 0x88],
    ));
    out
}

fn riff_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = kind.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff_list(kind: &[u8; 4], chunks: &[u8]) -> Vec<u8> {
    let mut out = b"LIST".to_vec();
    let size = chunks.len() + 4;
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(chunks);
    if size % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff_index_entry(ckid: &[u8; 4], keyframe: bool, offset: u32, size: u32) -> Vec<u8> {
    let mut out = ckid.to_vec();
    out.extend_from_slice(&(if keyframe { 0x10u32 } else { 0x00u32 }).to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out
}

/// A real interleaved file whose movi list carries two picture payloads and
/// one PCM sound payload, with the index pointing at those actual bytes.
fn build_avi() -> Vec<u8> {
    let mut video_payloads = [
        b"\xFF\xD8\xFF\xE0MJPG-FRAME-ONE-0123456789ABCDEF".to_vec(),
        b"\xFF\xD8\xFF\xE0MJPG-FRAME-TWO-0123456789ABCDEF".to_vec(),
    ];
    // The second raw index offset exceeds the entire header. It is still
    // relative to movi, just like the zero offset for the first picture.
    video_payloads[0].resize(1024, 0x42);
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&320u32.to_le_bytes());
    avih.extend_from_slice(&240u32.to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]);
    let mut video_strh = b"vids".to_vec();
    video_strh.extend_from_slice(b"MJPG");
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&1u32.to_le_bytes());
    video_strh.extend_from_slice(&25u32.to_le_bytes());
    video_strh.extend_from_slice(&[0u8; 28]);
    let mut video_strf = Vec::new();
    video_strf.extend_from_slice(&40u32.to_le_bytes());
    video_strf.extend_from_slice(&320u32.to_le_bytes());
    video_strf.extend_from_slice(&240u32.to_le_bytes());
    video_strf.extend_from_slice(&1u16.to_le_bytes());
    video_strf.extend_from_slice(&24u16.to_le_bytes());
    video_strf.extend_from_slice(b"MJPG");
    video_strf.extend_from_slice(&[0u8; 20]);
    let mut audio_strh = b"auds".to_vec();
    audio_strh.extend_from_slice(b"PCM ");
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strh.extend_from_slice(&1u32.to_le_bytes());
    audio_strh.extend_from_slice(&[0u8; 28]);
    let mut audio_strf = Vec::new();
    audio_strf.extend_from_slice(&1u16.to_le_bytes());
    audio_strf.extend_from_slice(&2u16.to_le_bytes());
    audio_strf.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&96_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&4u16.to_le_bytes());
    audio_strf.extend_from_slice(&16u16.to_le_bytes());
    audio_strf.extend_from_slice(&0u16.to_le_bytes());
    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
    let mut video_strl = Vec::new();
    video_strl.extend_from_slice(&riff_chunk(b"strh", &video_strh));
    video_strl.extend_from_slice(&riff_chunk(b"strf", &video_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &video_strl));
    let mut audio_strl = Vec::new();
    audio_strl.extend_from_slice(&riff_chunk(b"strh", &audio_strh));
    audio_strl.extend_from_slice(&riff_chunk(b"strf", &audio_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &audio_strl));

    let mut movi_data = Vec::new();
    let mut index = Vec::new();
    let mut offset = 0u32;
    for (index_at, payload) in video_payloads.iter().enumerate() {
        index.extend_from_slice(&riff_index_entry(
            b"00dc",
            index_at == 0,
            offset,
            payload.len() as u32,
        ));
        movi_data.extend_from_slice(payload);
        offset += payload.len() as u32;
    }
    index.extend_from_slice(&riff_index_entry(
        b"01wb",
        false,
        offset,
        AUDIO_PAYLOAD.len() as u32,
    ));
    movi_data.extend_from_slice(AUDIO_PAYLOAD);

    let mut body = Vec::new();
    body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
    body.extend_from_slice(&riff_list(b"movi", &movi_data));
    body.extend_from_slice(&riff_list(b"idx1", &index));
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"AVI ");
    out.extend_from_slice(&body);
    out
}

fn write_fixtures(scratch: &Scratch) -> (PathBuf, PathBuf, PathBuf) {
    let dv = scratch.path().join("tape.dv");
    fs::write(&dv, build_dv(true, 2, Some((1, 2, 3, 4, false))))
        .expect("the DV fixture is written");
    let flv = scratch.path().join("flash.flv");
    fs::write(&flv, build_flv()).expect("the FLV fixture is written");
    let avi = scratch.path().join("interleaved.avi");
    fs::write(&avi, build_avi()).expect("the AVI fixture is written");
    (dv, flv, avi)
}

// ---------------------------------------------------------------------------
// CLI vertical
// ---------------------------------------------------------------------------

#[test]
fn cli_probes_demuxes_and_converts_legacy_fixtures() {
    let scratch = Scratch::new("cli");
    let data = scratch.data();
    let (dv, flv, avi) = write_fixtures(&scratch);

    // DV/DIF with subcode timecode pack 0x13.
    let probe = intake_cli(
        &data,
        json!({ "action": "probe", "source": dv.display().to_string() }),
    );
    assert_eq!(probe["action"], json!("probe"));
    assert_eq!(probe["family"], json!("dv"));
    assert_eq!(probe["video"]["codec"], json!("dv"));
    assert_eq!(probe["video"]["width"], json!(720));
    assert_eq!(probe["video"]["height"], json!(576));
    assert_eq!(probe["video"]["fps"], json!("25/1"));
    assert_eq!(probe["timecode"]["hours"], json!(1));
    assert_eq!(probe["timecode"]["minutes"], json!(2));
    assert_eq!(probe["timecode"]["seconds"], json!(3));
    assert_eq!(probe["timecode"]["frames"], json!(4));
    assert_eq!(probe["frames"], json!(2));
    assert_eq!(probe["packets"], json!(2));
    assert_eq!(probe["video_packets"], json!(2));
    assert_eq!(probe["tv_system"], json!("pal"));

    let inspect = intake_cli(
        &data,
        json!({ "action": "inspect", "source": dv.display().to_string() }),
    );
    let listed = inspect["packet_list"]
        .as_array()
        .expect("inspect lists packets");
    assert_eq!(listed.len(), 2);
    assert!(listed.iter().all(|packet| packet["kind"] == json!("video")));
    assert!(listed
        .iter()
        .all(|packet| packet["size"].as_u64().unwrap_or(0) > 0));

    let dv_demux_dir = scratch.path().join("dv-demux");
    let demuxed = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": dv.display().to_string(),
            "output_dir": dv_demux_dir.display().to_string(),
        }),
    );
    assert_eq!(demuxed["video_packets"], json!(2));
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(demuxed["manifest"].as_str().unwrap())
            .expect("the manifest is written"),
    )
    .expect("the manifest is JSON");
    assert_eq!(manifest["family"], json!("dv"));
    assert_eq!(manifest["timecode"]["hours"], json!(1));
    assert_eq!(manifest["packets"].as_array().unwrap().len(), 2);
    for name in ["video_000000.bin", "video_000001.bin"] {
        let file = dv_demux_dir.join(name);
        let bytes = fs::read(&file).expect("a demuxed packet exists");
        assert!(!bytes.is_empty(), "{name} carries bytes");
    }

    // DV native container conversion.
    let mp4 = scratch.path().join("tape.mp4");
    let converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": mp4.display().to_string(),
        }),
    );
    assert_eq!(converted["container"], json!("mp4"));
    assert_eq!(converted["video_packets"], json!(2));
    let mp4_bytes = fs::read(&mp4).expect("the MP4 is written");
    assert_eq!(&mp4_bytes[4..8], b"ftyp");
    assert_eq!(converted["output_bytes"], json!(mp4_bytes.len()));

    let mkv = scratch.path().join("tape.mkv");
    let remuxed = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": dv.display().to_string(),
            "output": mkv.display().to_string(),
        }),
    );
    assert_eq!(remuxed["container"], json!("mkv"));
    let mkv_bytes = fs::read(&mkv).expect("the MKV is written");
    assert_eq!(&mkv_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(mkv_bytes.windows(8).any(|window| window == b"matroska"));

    let mov = scratch.path().join("tape.mov");
    let quicktime = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": mov.display().to_string(),
        }),
    );
    assert_eq!(quicktime["container"], json!("mov"));
    let mov_bytes = fs::read(&mov).expect("the MOV is written");
    assert_eq!(&mov_bytes[4..8], b"ftyp");
    assert_eq!(&mov_bytes[8..12], b"qt  ");

    let webm = scratch.path().join("tape.webm");
    intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": webm.display().to_string(),
        }),
    );
    let webm_bytes = fs::read(&webm).expect("the WebM is written");
    assert_eq!(&webm_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(webm_bytes.windows(4).any(|window| window == b"webm"));

    // FLV with video frames and real AAC audio packets.
    let flv_probe = intake_cli(
        &data,
        json!({ "action": "probe", "source": flv.display().to_string() }),
    );
    assert_eq!(flv_probe["family"], json!("flv"));
    assert_eq!(flv_probe["video"]["codec"], json!("h264"));
    assert_eq!(flv_probe["video"]["width"], json!(320));
    assert_eq!(flv_probe["video"]["height"], json!(240));
    assert_eq!(flv_probe["audio"][0]["codec"], json!("aac"));
    assert_eq!(flv_probe["audio"][0]["sample_rate"], json!(44100));
    assert_eq!(flv_probe["audio"][0]["channels"], json!(2));
    assert_eq!(flv_probe["frames"], json!(2));
    assert_eq!(flv_probe["video_packets"], json!(2));
    assert_eq!(flv_probe["audio_packets"], json!(2));

    let flv_demux_dir = scratch.path().join("flv-demux");
    let flv_demux = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": flv.display().to_string(),
            "output_dir": flv_demux_dir.display().to_string(),
        }),
    );
    assert_eq!(flv_demux["video_packets"], json!(2));
    assert_eq!(flv_demux["audio_packets"], json!(2));
    let audio_zero = flv_demux_dir.join("audio_t0_000000.bin");
    let audio_one = flv_demux_dir.join("audio_t0_000001.bin");
    let audio_zero_bytes = fs::read(&audio_zero).expect("the first audio packet exists");
    let audio_one_bytes = fs::read(&audio_one).expect("the second audio packet exists");
    assert!(!audio_zero_bytes.is_empty());
    assert!(audio_one_bytes.ends_with(&[0x21, 0x22, 0x23, 0x24]));
    for name in ["video_000000.bin", "video_000001.bin"] {
        let bytes = fs::read(flv_demux_dir.join(name)).expect("a video packet exists");
        assert!(!bytes.is_empty());
    }

    let flv_mp4 = scratch.path().join("flash.mp4");
    let flv_converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv.display().to_string(),
            "output": flv_mp4.display().to_string(),
        }),
    );
    assert_eq!(flv_converted["container"], json!("mp4"));
    assert_eq!(flv_converted["video_packets"], json!(2));
    assert_eq!(flv_converted["audio_packets"], json!(1));
    assert_eq!(
        &fs::read(&flv_mp4).expect("the FLV MP4 is written")[4..8],
        b"ftyp"
    );

    let flv_mkv = scratch.path().join("flash.mkv");
    let flv_mkv_result = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv.display().to_string(),
            "output": flv_mkv.display().to_string(),
        }),
    );
    assert_eq!(flv_mkv_result["audio_packets"], json!(1));
    assert_eq!(
        &fs::read(&flv_mkv).expect("the FLV MKV is written")[..4],
        &[0x1A, 0x45, 0xDF, 0xA3]
    );

    // WAV/FLAC require real PCM audio, so AAC FLV refuses rather than faking.
    let fake_wav = scratch.path().join("flash.wav");
    let refused = intake_cli_fails(
        &data,
        json!({
            "action": "convert",
            "source": flv.display().to_string(),
            "output": fake_wav.display().to_string(),
        }),
    );
    assert!(refused.contains("WAV/FLAC output requires PCM audio"));

    // AVI with two MJPG frames and a real PCM audio stream.
    let avi_probe = intake_cli(
        &data,
        json!({ "action": "probe", "source": avi.display().to_string() }),
    );
    assert_eq!(avi_probe["family"], json!("avi"));
    assert_eq!(avi_probe["video"]["codec"], json!("mjpeg"));
    assert_eq!(avi_probe["video"]["width"], json!(320));
    assert_eq!(avi_probe["video"]["height"], json!(240));
    assert_eq!(avi_probe["video"]["fps"], json!("25/1"));
    assert_eq!(avi_probe["audio"][0]["codec"], json!("pcm"));
    assert_eq!(avi_probe["audio"][0]["sample_rate"], json!(48000));
    assert_eq!(avi_probe["audio"][0]["channels"], json!(2));
    assert_eq!(avi_probe["packets"], json!(3));
    assert_eq!(avi_probe["video_packets"], json!(2));
    assert_eq!(avi_probe["audio_packets"], json!(1));
    let index = intake_cli(&data, json!({"action":"inspect","source":avi}));
    let audio_offset = index["packet_list"][2]["offset"].as_u64().unwrap() as usize;
    let bytes = fs::read(&avi).unwrap();
    assert_eq!(
        &bytes[audio_offset..audio_offset + AUDIO_PAYLOAD.len()],
        AUDIO_PAYLOAD
    );

    let avi_demux_dir = scratch.path().join("avi-demux");
    let avi_demux = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": avi.display().to_string(),
            "output_dir": avi_demux_dir.display().to_string(),
        }),
    );
    assert_eq!(avi_demux["video_packets"], json!(2));
    assert_eq!(avi_demux["audio_packets"], json!(1));
    let demuxed_audio =
        fs::read(avi_demux_dir.join("audio_t0_000000.bin")).expect("the AVI audio packet exists");
    assert_eq!(demuxed_audio, AUDIO_PAYLOAD);
    for name in ["video_000000.bin", "video_000001.bin"] {
        assert!(!fs::read(avi_demux_dir.join(name))
            .expect("a video packet exists")
            .is_empty());
    }

    let avi_wav = scratch.path().join("interleaved.wav");
    let wav_converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": avi.display().to_string(),
            "output": avi_wav.display().to_string(),
        }),
    );
    assert_eq!(wav_converted["container"], json!("wav"));
    assert_eq!(wav_converted["video_packets"], json!(0));
    assert_eq!(wav_converted["audio_packets"], json!(1));
    let wav_bytes = fs::read(&avi_wav).expect("the WAV is written");
    assert_eq!(&wav_bytes[..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(
        &wav_bytes[wav_bytes.len() - AUDIO_PAYLOAD.len()..],
        AUDIO_PAYLOAD
    );

    let avi_flac = scratch.path().join("interleaved.flac");
    let flac_converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": avi.display().to_string(),
            "output": avi_flac.display().to_string(),
        }),
    );
    assert_eq!(flac_converted["container"], json!("flac"));
    let flac_bytes = fs::read(&avi_flac).expect("the FLAC is written");
    assert_eq!(&flac_bytes[..4], b"fLaC");
    assert!(flac_bytes.len() > 42);
    let decoded = disc_library::audio_codecs::flac::decode_flac(&flac_bytes).unwrap();
    assert_eq!(decoded.channels, 2);
    let audio: Vec<_> = decoded
        .samples
        .iter()
        .flat_map(|s| ((*s * 32768.0).round() as i16).to_le_bytes())
        .collect();
    assert_eq!(audio, AUDIO_PAYLOAD);

    let avi_mp4 = scratch.path().join("interleaved.mp4");
    let avi_mp4_converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": avi.display().to_string(),
            "output": avi_mp4.display().to_string(),
        }),
    );
    assert_eq!(avi_mp4_converted["container"], json!("mp4"));
    assert_eq!(avi_mp4_converted["video_packets"], json!(2));
    assert_eq!(avi_mp4_converted["audio_packets"], json!(1));
    assert_eq!(
        &fs::read(&avi_mp4).expect("the AVI MP4 is written")[4..8],
        b"ftyp"
    );

    // The action form of the CLI flag goes through the same operation path.
    let action_form = cli_ok(
        &data,
        &[
            "--legacy-intake",
            "probe",
            &json!({ "source": dv.display().to_string() }).to_string(),
        ],
    );
    assert_eq!(action_form["action"], json!("probe"));
    assert_eq!(action_form["family"], json!("dv"));

    // The pre-existing survey flag still answers with its files array.
    let legacy_cli = cli_ok(&data, &["--legacy-intake", dv.to_str().unwrap()]);
    assert_eq!(legacy_cli["files"][0]["family"], json!("dv"));
    assert_eq!(legacy_cli["files"][0]["packets"], json!(2));
}

// ---------------------------------------------------------------------------
// Errors and anti-spoofing
// ---------------------------------------------------------------------------

#[test]
fn cli_rejects_missing_corrupt_spoofed_and_unknown_inputs() {
    let scratch = Scratch::new("errors");
    let data = scratch.data();
    let (dv, flv, _avi) = write_fixtures(&scratch);

    let missing = cli_fails(
        &data,
        &[
            "--legacy-intake",
            &json!({
                "action": "probe",
                "source": scratch.path().join("absent.dv").display().to_string(),
            })
            .to_string(),
        ],
    );
    assert!(missing.contains("Cannot read the file") || missing.contains("No such file"));

    let corrupt = scratch.path().join("corrupt.dv");
    fs::write(&corrupt, vec![0x41u8; 4096]).expect("the corrupt fixture is written");
    let corrupt_error = intake_cli_fails(
        &data,
        json!({ "action": "probe", "source": corrupt.display().to_string() }),
    );
    assert!(corrupt_error.contains("not one of the legacy containers"));

    // A truncated tape stream is refused under strict header validation.
    let mut truncated_bytes = build_dv(true, 2, Some((0, 0, 1, 0, false)));
    truncated_bytes.truncate(truncated_bytes.len() - 4000);
    let truncated = scratch.path().join("truncated.dv");
    fs::write(&truncated, &truncated_bytes).expect("the truncated tape is written");
    let truncated_error = intake_cli_fails(
        &data,
        json!({ "action": "demux", "source": truncated.display().to_string(), "output_dir": scratch.path().join("trunc").display().to_string() }),
    );
    assert!(truncated_error.contains("Truncated tape stream"));

    // Format spoofing: an FLV payload named .dv is rejected.
    let spoofed = scratch.path().join("spoofed.dv");
    fs::copy(&flv, &spoofed).expect("the spoofed fixture is copied");
    let spoof_error = intake_cli_fails(
        &data,
        json!({ "action": "probe", "source": spoofed.display().to_string() }),
    );
    assert!(spoof_error.contains("does not match"));

    // Container/extension spoofing is rejected on output too.
    let spoof_out = scratch.path().join("tape.mp4");
    let mismatch = intake_cli_fails(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": spoof_out.display().to_string(),
            "container": "mkv",
        }),
    );
    assert!(mismatch.contains("anti-spoofing"));
    assert!(!spoof_out.exists());

    let mp3_out = scratch.path().join("tape.mp3");
    let mp3_error = intake_cli_fails(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": mp3_out.display().to_string(),
        }),
    );
    assert!(mp3_error.contains("Unsupported output extension"));
    assert!(!mp3_out.exists());

    // Unknown fields and invalid actions are rejected honestly.
    let unknown = intake_cli_fails(
        &data,
        json!({
            "action": "probe",
            "source": dv.display().to_string(),
            "surprise": true,
        }),
    );
    assert!(unknown.contains("Unknown legacy_intake field \"surprise\""));
    let wrong_type = intake_cli_fails(
        &data,
        json!({
            "action": "probe",
            "source": dv.display().to_string(),
            "preserve_timecode": "yes",
        }),
    );
    assert!(
        wrong_type.contains("must be a boolean")
            || wrong_type.contains("Invalid preserve_timecode"),
        "expected preserve_timecode type rejection, got: {wrong_type}"
    );
    let bad_action = intake_cli_fails(
        &data,
        json!({
            "action": "transmogrify",
            "source": dv.display().to_string(),
        }),
    );
    assert!(
        bad_action.contains("Unknown legacy_intake action")
            || bad_action.contains("Invalid action"),
        "expected unknown action rejection, got: {bad_action}"
    );
    let no_source = cli_fails(&data, &["--legacy-intake", "{}"]);
    assert!(no_source.contains("requires a source path"));
}

// ---------------------------------------------------------------------------
// Served RPC and runtime settings
// ---------------------------------------------------------------------------

#[test]
fn served_rpc_and_settings_runtime_effects() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    let (dv, flv, avi) = write_fixtures(&scratch);
    let server = Server::start(&data);
    let listed = server.handshake();
    let names = listed["tools"]
        .as_array()
        .expect("tools/list lists tools")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect::<Vec<_>>();
    assert!(names.contains(&"legacy_intake"));
    let legacy_tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("legacy_intake"))
        .expect("the legacy intake tool is registered");
    assert_eq!(
        legacy_tool["inputSchema"]["additionalProperties"],
        json!(false)
    );

    // Direct RPC arguments.
    let probe = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": dv.display().to_string() }),
    );
    assert_eq!(probe["family"], json!("dv"));
    assert_eq!(probe["timecode"]["text"], json!("01:02:03:04"));

    // Wrapped input form reaches the same real path.
    let wrapped = server.call(
        "legacy_intake",
        json!({
            "input": {
                "action": "inspect",
                "source": avi.display().to_string(),
            }
        }),
    );
    assert_eq!(wrapped["family"], json!("avi"));
    assert_eq!(wrapped["packet_list"].as_array().unwrap().len(), 3);

    let rpc_demux_dir = scratch.path().join("rpc-demux");
    let demuxed = server.call(
        "legacy_intake",
        json!({
            "action": "demux",
            "source": avi.display().to_string(),
            "output_dir": rpc_demux_dir.display().to_string(),
        }),
    );
    assert_eq!(demuxed["audio_packets"], json!(1));
    assert_eq!(
        fs::read(rpc_demux_dir.join("audio_t0_000000.bin")).expect("the audio packet exists"),
        AUDIO_PAYLOAD
    );

    // Unknown RPC fields are rejected both by the schema and the engine.
    let schema_refusal = server.fails(
        "legacy_intake",
        json!({
            "action": "probe",
            "source": dv.display().to_string(),
            "surprise": true,
        }),
    );
    assert!(
        schema_refusal.contains("Unknown legacy_intake field \"surprise\""),
        "{schema_refusal}"
    );
    let engine_refusal = server.fails(
        "legacy_intake",
        json!({
            "input": {
                "action": "probe",
                "source": dv.display().to_string(),
                "surprise": true,
            }
        }),
    );
    assert!(engine_refusal.contains("Unknown legacy_intake field"));
    let bad_action = server.fails(
        "legacy_intake",
        json!({
            "action": "transmogrify",
            "source": dv.display().to_string(),
        }),
    );
    assert!(bad_action.contains("Invalid action"));
    let corrupt_refusal = server.fails(
        "legacy_intake",
        json!({
            "action": "probe",
            "source": scratch.path().join("missing.dv").display().to_string(),
        }),
    );
    assert!(
        corrupt_refusal.contains("Cannot read the file")
            || corrupt_refusal.contains("No such file")
    );

    // Settings are registered with types, defaults and validation.
    let default_container = server.call(
        "settings_get",
        json!({ "key": "legacy_intake.default_output_container" }),
    );
    assert_eq!(default_container["value"], json!("mp4"));
    let strict = server.call(
        "settings_get",
        json!({ "key": "legacy_intake.strict_header_validation" }),
    );
    assert_eq!(strict["value"], json!(true));
    let tv = server.call(
        "settings_get",
        json!({ "key": "legacy_intake.default_tv_system" }),
    );
    assert_eq!(tv["value"], json!("auto"));
    let invalid_choice = server.fails(
        "settings_set",
        json!({ "key": "legacy_intake.default_output_container", "value": "avi" }),
    );
    assert!(!invalid_choice.is_empty());

    // default_output_container drives an extensionless directory output.
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.default_output_container", "value": "mkv" }),
    );
    let default_dir = scratch.path().join("default-container");
    fs::create_dir_all(&default_dir).expect("the output folder is created");
    let default_convert = server.call(
        "legacy_intake",
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": default_dir.display().to_string(),
        }),
    );
    assert_eq!(default_convert["container"], json!("mkv"));
    let default_path = PathBuf::from(default_convert["output"].as_str().unwrap());
    assert_eq!(
        default_path.extension().and_then(|e| e.to_str()),
        Some("mkv")
    );
    assert_eq!(
        &fs::read(&default_path).expect("the default MKV is written")[..4],
        &[0x1A, 0x45, 0xDF, 0xA3]
    );

    // preserve_timecode=false clears the timecode in probe output.
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.preserve_timecode", "value": false }),
    );
    let without_timecode = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": dv.display().to_string() }),
    );
    assert!(without_timecode["timecode"].is_null());
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.preserve_timecode", "value": true }),
    );
    let with_timecode = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": dv.display().to_string() }),
    );
    assert_eq!(with_timecode["timecode"]["hours"], json!(1));

    // strict_header_validation=false admits a partial trailing frame.
    let mut truncated_bytes = build_dv(true, 2, Some((0, 0, 1, 0, false)));
    truncated_bytes.truncate(truncated_bytes.len() - 4000);
    let truncated = scratch.path().join("truncated-serve.dv");
    fs::write(&truncated, &truncated_bytes).expect("the truncated tape is written");
    let strict_error = server.fails(
        "legacy_intake",
        json!({ "action": "probe", "source": truncated.display().to_string() }),
    );
    assert!(strict_error.contains("Truncated tape stream"));
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.strict_header_validation", "value": false }),
    );
    let relaxed = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": truncated.display().to_string() }),
    );
    assert_eq!(relaxed["family"], json!("dv"));
    assert_eq!(relaxed["strict_header_validation"], json!(false));

    // demux_extract_audio=false refuses to silently drop audio streams.
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.demux_extract_audio", "value": false }),
    );
    let audio_refusal = server.fails(
        "legacy_intake",
        json!({
            "action": "demux",
            "source": avi.display().to_string(),
            "output_dir": scratch.path().join("audio-off").display().to_string(),
        }),
    );
    assert!(audio_refusal.contains("refusing to drop the source audio streams"));
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.demux_extract_audio", "value": true }),
    );

    // default_tv_system overrides the DV-detected system.
    server.call(
        "settings_set",
        json!({ "key": "legacy_intake.default_tv_system", "value": "ntsc" }),
    );
    let forced_tv = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": dv.display().to_string() }),
    );
    assert_eq!(forced_tv["tv_system"], json!("ntsc"));

    // FLV audio survives an RPC conversion into both MP4 and MKV.
    let flv_mp4 = scratch.path().join("rpc-flash.mp4");
    let flv_mp4_result = server.call(
        "legacy_intake",
        json!({
            "action": "convert",
            "source": flv.display().to_string(),
            "output": flv_mp4.display().to_string(),
        }),
    );
    assert_eq!(flv_mp4_result["audio_packets"], json!(1));
    assert_eq!(
        &fs::read(&flv_mp4).expect("the RPC MP4 is written")[4..8],
        b"ftyp"
    );
    let flv_mkv = scratch.path().join("rpc-flash.mkv");
    let flv_mkv_result = server.call(
        "legacy_intake",
        json!({
            "action": "remux",
            "source": flv.display().to_string(),
            "output": flv_mkv.display().to_string(),
        }),
    );
    assert_eq!(flv_mkv_result["audio_packets"], json!(1));
    assert_eq!(
        &fs::read(&flv_mkv).expect("the RPC MKV is written")[..4],
        &[0x1A, 0x45, 0xDF, 0xA3]
    );
}

// ---------------------------------------------------------------------------
// Operations UI declaration and canonical digest
// ---------------------------------------------------------------------------

#[test]
fn transport_demux_extracts_elementary_payloads_for_both_packet_sizes() {
    fn packet(pid: u16, payload: &[u8]) -> [u8; 188] {
        let mut bytes = [0xff; 188];
        bytes[..6].copy_from_slice(&[
            0x47,
            0x40 | (pid >> 8) as u8,
            pid as u8,
            0x30,
            (183 - payload.len()) as u8,
            0,
        ]);
        bytes[188 - payload.len()..].copy_from_slice(payload);
        bytes
    }
    let scratch = Scratch::new("transport");
    let data = scratch.data();
    let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
    let pmt = [
        0, 2, 0xb0, 23, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 2, 0xe1, 1, 0xf0, 0, 0x0f, 0xe1, 2,
        0xf0, 0, 0, 0, 0, 0,
    ];
    let picture = [0, 0, 1, 0xb3, 0x2d, 1, 0xe0, 0x34, 0x00, 0, 0x20, 0];
    let audio = [0xff, 0xf1, 0x50, 0x80, 0x01, 0x5f, 0xfc, 1, 2, 3];
    let mut video_pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0];
    video_pes.extend_from_slice(&picture);
    let mut audio_pes = vec![0, 0, 1, 0xc0, 0, 0, 0x80, 0, 0];
    audio_pes.extend_from_slice(&audio);
    for ext in ["ts", "m2ts"] {
        let mut bytes = Vec::new();
        for part in [
            packet(0, &pat),
            packet(256, &pmt),
            packet(257, &video_pes),
            packet(258, &audio_pes),
        ] {
            if ext == "m2ts" {
                bytes.extend_from_slice(&[0; 4]);
            }
            bytes.extend_from_slice(&part);
        }
        let source = scratch.path().join(format!("clip.{ext}"));
        let out = scratch.path().join(ext);
        fs::write(&source, bytes).unwrap();
        intake_cli(
            &data,
            json!({"action":"demux","source":source,"output_dir":out}),
        );
        assert_eq!(fs::read(out.join("video_000000.bin")).unwrap(), picture);
        assert_eq!(fs::read(out.join("audio_t0_000000.bin")).unwrap(), audio);
    }
}

#[test]
fn iec_dv_keeps_frame_geometry_and_extracts_audio_in_sample_order() {
    let scratch = Scratch::new("iec");
    let data = scratch.data();
    for (standard, sequences, audio_frames) in [("pal", 12, 1896), ("ntsc", 10, 1580)] {
        let mut frame = vec![0u8; sequences * 12_000];
        for segment in frame.chunks_exact_mut(12_000) {
            segment[..2].copy_from_slice(&[0x1f, 0x07]);
            segment[3] = if standard == "pal" { 0x80 } else { 0 };
            segment[80] = 0x3f;
            segment[240] = 0x56;
            segment[480] = 0x76;
            segment[483] = 0x50;
            segment[488..490].copy_from_slice(&1234i16.to_be_bytes());
        }
        let source = scratch.path().join(format!("{standard}.dv"));
        fs::write(&source, &frame).unwrap();
        let result = intake_cli(&data, json!({"action":"inspect","source":source}));
        assert_eq!(result["tv_system"], standard);
        assert_eq!(result["frames"], 1);
        assert_eq!(result["audio_packets"], 1);
        let out = scratch.path().join(standard);
        intake_cli(
            &data,
            json!({"action":"demux","source":source,"output_dir":out}),
        );
        let audio = fs::read(out.join("audio_t0_000000.bin")).unwrap();
        assert_eq!(audio.len(), audio_frames * 4);
        assert_eq!(&audio[..2], &1234i16.to_le_bytes());
        let wav = out.join("sound.wav");
        intake_cli(
            &data,
            json!({"action":"convert","source":source,"output":wav}),
        );
        assert_eq!(&fs::read(wav).unwrap()[44..], audio);
        frame.pop();
        fs::write(&source, &frame).unwrap();
        intake_cli_fails(&data, json!({"action":"probe","source":source}));
    }
}

#[test]
fn action_arguments_and_request_preferences_override_defaults() {
    let scratch = Scratch::new("defaults");
    let data = scratch.data();
    let (dv, _, _) = write_fixtures(&scratch);
    cli_ok(
        &data,
        &["--settings-set", "legacy_intake.default_tv_system=ntsc"],
    );
    let positional = cli_ok(&data, &["--legacy-intake", dv.to_str().unwrap()]);
    assert_eq!(positional["files"][0]["tv_system"], "ntsc");
    let single = intake_cli(&data, json!({"source":dv}));
    assert_eq!(single["family"], single["files"][0]["survey"]["family"]);
    assert_eq!(single["packets"], single["files"][0]["demux"]["packets"]);
    let explicit = json!({"source":dv,"action":"probe","tv_system":"auto"});
    let text = explicit.to_string();
    let answer = cli_ok(&data, &["--legacy-intake", "probe", &text]);
    assert_eq!(answer["tv_system"], "pal");
    cli_fails(&data, &["--legacy-intake", "convert", &text]);
    let output = command(
        &data,
        &[
            "--legacy-intake",
            "inspect",
            &json!({"source":dv}).to_string(),
        ],
    )
    .env("DISC_LIBRARY_LEGACY_INTAKE_DEFAULT_TV_SYSTEM", "pal")
    .output()
    .unwrap();
    assert!(output.status.success(), "{}", combined(&output));
    let inspected: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(inspected["tv_system"], "pal");
    assert_eq!(inspected["packet_list"].as_array().unwrap().len(), 2);
}

#[test]
fn batch_intake_preserves_good_files_and_recovers_after_refusal() {
    let scratch = Scratch::new("batch");
    let data = scratch.data();
    let (dv, _, avi) = write_fixtures(&scratch);
    let missing = scratch.path().join("missing.dv");
    // Stale design files in a working directory cannot disable media intake
    // or keep the local interoperability server from starting.
    let widgets = data.join("design/widgets");
    fs::create_dir_all(&widgets).unwrap();
    fs::write(widgets.join("widget.disc-library.vhs-restore.dzv3"), "{}").unwrap();
    let request = json!({"action":"inspect", "source":dv, "sources":[missing, avi]});
    let survey = intake_cli(&data, request.clone());
    assert_eq!(survey["sources"], 3);
    assert_eq!(survey["files"][0]["survey"]["family"], "dv");
    assert!(survey["files"][1]["error"].is_string());
    assert_eq!(survey["files"][2]["demux"]["audio_packets"], 1);
    assert_eq!(
        survey["files"][2]["demux"]["packet_list"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let server = Server::start(&data);
    server.handshake();
    let bad = server.rpc(
        "tools/call",
        json!({"name":"legacy_intake","arguments":{"source":missing}}),
    );
    assert_eq!(bad["isError"], true);
    assert_eq!(server.call("legacy_intake", request), survey);
    assert_eq!(
        server.call("legacy_intake", json!({"input": {"source": dv}}))["files"][0]["demux"]
            ["packets"],
        2
    );
    assert!(server.call("get_capabilities", json!({}))["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool == "vhs_restore"));
}

#[test]
fn intake_writes_are_exclusive_and_never_redirect_a_batch() {
    let scratch = Scratch::new("output");
    let data = scratch.data();
    let (dv, _, avi) = write_fixtures(&scratch);
    let output = scratch.path().join("keep.mp4");
    fs::write(&output, b"keep").unwrap();
    intake_cli_fails(
        &data,
        json!({"action":"convert","source":dv,"output":output}),
    );
    assert_eq!(fs::read(&output).unwrap(), b"keep");
    let packet = scratch.path().join("video_000000.bin");
    fs::write(&packet, b"clip").unwrap();
    intake_cli_fails(
        &data,
        json!({"action":"demux","source":avi,"output_dir":scratch.path()}),
    );
    assert_eq!(fs::read(&packet).unwrap(), b"clip");
    assert!(!scratch.path().join("manifest.json").exists());
    let target = scratch.path().join("batch.mov");
    intake_cli_fails(
        &data,
        json!({"action":"remux","source":avi,"sources":[dv],"output":target}),
    );
    assert!(!target.exists());
    let answer = intake_cli(
        &data,
        json!({"action":"remux","source_path":avi,"destination":target}),
    );
    assert_eq!(answer["action"], "remux");
    assert_eq!(answer["output_bytes"], fs::metadata(target).unwrap().len());
}

#[test]
fn operations_widget_declares_legacy_intake_with_valid_digest() {
    let text = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut document: Value = serde_json::from_str(text).expect("the operations widget is JSON");
    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries its digest")
        .to_owned();
    let control = document["controls"]
        .get("legacy_intake")
        .cloned()
        .expect("legacy_intake is declared as an operations control");
    assert_eq!(control["label"], json!("Legacy intake"));
    let actions = control["actions"].as_array().expect("actions are listed");
    for action in ["probe", "inspect", "demux", "convert", "remux"] {
        assert!(
            actions.iter().any(|value| value == action),
            "action {action} is declared"
        );
    }
    let fields = control["fields"].as_array().expect("fields are listed");
    assert!(fields
        .iter()
        .any(|field| field.as_str().unwrap_or("").starts_with("source:path")));
    assert!(fields
        .iter()
        .any(|field| field.as_str().unwrap_or("").starts_with("output:path")));
    assert!(fields.iter().any(|field| field
        .as_str()
        .unwrap_or("")
        .starts_with("container:choice:")));
    assert!(fields
        .iter()
        .any(|field| field.as_str().unwrap_or("") == "preserve_timecode:bool"));

    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("the canonical JSON encodes");
    let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
    assert_eq!(stored, computed);

    let radio = document["controls"]
        .get("radio_podcast")
        .expect("radio_podcast is declared in operations widget");
    assert_eq!(radio["label"], json!("Radio and podcasts"));
}

// ---------------------------------------------------------------------------
// Blocker 1-5 E2E verification (memory budget, strict codecs, MP4 precision,
// Premiere 2-pass VBR/CRF/mezzanine, Audials radio/podcast/wishlist/scheduler)
// ---------------------------------------------------------------------------

fn find_iso_boxes<'a>(data: &'a [u8], target: &[u8; 4]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as u64;
        let kind = &data[pos + 4..pos + 8];
        let (hdr, size) = if size32 == 1 && pos + 16 <= data.len() {
            let s64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, s64 as usize)
        } else if size32 >= 8 {
            (8usize, size32 as usize)
        } else {
            break;
        };
        if pos + size > data.len() {
            break;
        }
        let body = &data[pos + hdr..pos + size];
        if kind == target {
            out.push(body);
        }
        if matches!(
            kind,
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts"
        ) {
            out.extend(find_iso_boxes(body, target));
        }
        pos += size;
    }
    out
}

#[test]
fn blocker1_aggregate_memory_budget_refuses_cleanly_and_yolo_succeeds() {
    let scratch = Scratch::new("mem-budget");
    let data = scratch.data();
    let (dv, _, _) = write_fixtures(&scratch);

    // Configure an explicit Standard ceiling smaller than a single 120 KiB DV frame.
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "standard",
                "ceiling_bytes": 32_768
            })
            .to_string(),
        ],
    );
    let refused_out = scratch.path().join("over-budget.mp4");
    let err = intake_cli_fails(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": refused_out.display().to_string(),
        }),
    );
    assert!(
        err.contains("ceiling") || err.contains("budget"),
        "expected truthful memory budget error, got: {err}"
    );
    assert!(
        !refused_out.exists(),
        "over-budget failure must never leave a partial output file behind"
    );

    // Switching explicitly to YOLO lifts the software ceiling and succeeds cleanly.
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({
                "action": "configure",
                "mode": "yolo"
            })
            .to_string(),
        ],
    );
    let yolo_out = scratch.path().join("yolo-ok.mp4");
    let ok = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": yolo_out.display().to_string(),
        }),
    );
    assert_eq!(ok["container"], json!("mp4"));
    assert!(yolo_out.exists());
    assert_eq!(
        ok["output_bytes"],
        json!(fs::metadata(&yolo_out).unwrap().len())
    );
}

#[test]
fn blocker2_strict_codec_validation_refuses_fake_webm_and_unknown_codecs() {
    let scratch = Scratch::new("strict-codecs");
    let data = scratch.data();
    let (dv, _, avi) = write_fixtures(&scratch);

    // WebM remux MUST refuse non-VP8/VP9/AV1 sources (DV and MJPEG/PCM).
    let bad_dv_webm = scratch.path().join("bad-dv-remux.webm");
    let dv_refused = intake_cli_fails(
        &data,
        json!({
            "action": "remux",
            "source": dv.display().to_string(),
            "output": bad_dv_webm.display().to_string(),
        }),
    );
    assert!(
        dv_refused.contains("WebM"),
        "expected WebM refusal: {dv_refused}"
    );
    assert!(
        !bad_dv_webm.exists(),
        "refused remux must not leave output file"
    );

    let bad_avi_webm = scratch.path().join("bad-avi-remux.webm");
    let avi_refused = intake_cli_fails(
        &data,
        json!({
            "action": "remux",
            "source": avi.display().to_string(),
            "output": bad_avi_webm.display().to_string(),
        }),
    );
    assert!(
        avi_refused.contains("WebM"),
        "expected WebM refusal: {avi_refused}"
    );
    assert!(!bad_avi_webm.exists());

    // WebM convert on DV MUST transcode to genuine V_VP8 with VP8 start code 9D 01 2A.
    let real_webm = scratch.path().join("real-vp8.webm");
    let converted = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": real_webm.display().to_string(),
        }),
    );
    assert_eq!(converted["transcoded"], json!(true));
    assert_eq!(converted["video_codec"], json!("vp8"));
    let webm_bytes = fs::read(&real_webm).expect("webm written");
    assert!(
        webm_bytes.windows(5).any(|w| w == b"V_VP8"),
        "must carry V_VP8 CodecID"
    );
    assert!(
        !webm_bytes.windows(15).any(|w| w == b"V_MS/VFW/FOURCC"),
        "WebM must never contain V_MS/VFW/FOURCC"
    );
    assert!(
        webm_bytes.windows(3).any(|w| w == [0x9D, 0x01, 0x2A]),
        "WebM payload must carry real VP8 keyframe start code"
    );

    // Unknown/unidentified FourCC AVI must be refused on MP4, MOV, MKV, WebM.
    let mut unknown_avi_bytes = fs::read(&avi).unwrap();
    for pos in 0..unknown_avi_bytes.len().saturating_sub(4) {
        if &unknown_avi_bytes[pos..pos + 4] == b"MJPG" {
            unknown_avi_bytes[pos..pos + 4].copy_from_slice(b"XXXX");
        }
    }
    let unknown_avi = scratch.path().join("unknown_codec.avi");
    fs::write(&unknown_avi, &unknown_avi_bytes).unwrap();
    for ext in ["mp4", "mov", "mkv", "webm"] {
        let out = scratch.path().join(format!("refused_unknown.{ext}"));
        let _err = intake_cli_fails(
            &data,
            json!({
                "action": "remux",
                "source": unknown_avi.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        assert!(!out.exists(), "unknown codec .{ext} must not write a file");
    }
}

#[test]
fn blocker3_mp4_exact_ntsc_rational_clock_mvhd_duration_and_audio_resync_elst() {
    let scratch = Scratch::new("mp4-timing");
    let data = scratch.data();
    let (_, flv, _) = write_fixtures(&scratch);

    // 5-frame NTSC (30000/1001) DV stream -> MP4.
    let ntsc_dv = scratch.path().join("ntsc5.dv");
    fs::write(&ntsc_dv, build_dv(false, 5, Some((0, 0, 10, 0, true)))).unwrap();
    let ntsc_mp4 = scratch.path().join("ntsc5.mp4");
    let res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": ntsc_dv.display().to_string(),
            "output": ntsc_mp4.display().to_string(),
        }),
    );
    assert_eq!(res["video_packets"], json!(5));
    let bytes = fs::read(&ntsc_mp4).unwrap();

    // Verify mvhd uses 90000 timescale and exact 5-frame total duration (5 * 3003 = 15015),
    // NOT single-frame duration (which was the old bug!).
    let mvhds = find_iso_boxes(&bytes, b"mvhd");
    assert_eq!(mvhds.len(), 1);
    let mvhd = mvhds[0];
    assert_eq!(mvhd[0], 0, "v0 mvhd");
    let mvhd_timescale = u32::from_be_bytes([mvhd[12], mvhd[13], mvhd[14], mvhd[15]]);
    let mvhd_duration = u32::from_be_bytes([mvhd[16], mvhd[17], mvhd[18], mvhd[19]]);
    assert_eq!(mvhd_timescale, 90_000);
    assert_eq!(
        mvhd_duration, 15_015,
        "5 NTSC frames at 30000/1001 must total 15015 ticks at 90 kHz"
    );

    // Verify mdhd uses exact 30000 timescale and stts delta == 1001 (zero truncation drift).
    let mdhds = find_iso_boxes(&bytes, b"mdhd");
    assert_eq!(mdhds.len(), 1);
    let mdhd = mdhds[0];
    let mdhd_timescale = u32::from_be_bytes([mdhd[12], mdhd[13], mdhd[14], mdhd[15]]);
    let mdhd_duration = u32::from_be_bytes([mdhd[16], mdhd[17], mdhd[18], mdhd[19]]);
    assert_eq!(mdhd_timescale, 30_000);
    assert_eq!(mdhd_duration, 5_005);

    let sttss = find_iso_boxes(&bytes, b"stts");
    assert_eq!(sttss.len(), 1);
    let stts = sttss[0];
    let sample_count = u32::from_be_bytes([stts[8], stts[9], stts[10], stts[11]]);
    let sample_delta = u32::from_be_bytes([stts[12], stts[13], stts[14], stts[15]]);
    assert_eq!(sample_count, 5);
    assert_eq!(sample_delta, 1001);

    // FLV with real AVC sequence header (avcC) + 44100 Hz AAC sequence header +
    // Premiere-style +120 ms audio resync -> MP4.
    let flv_with_avcc = scratch.path().join("flv_avcc.flv");
    let mut flv_stream = flv_header();
    flv_stream.extend_from_slice(&flv_tag(18, 0, &build_metadata(1.0, 320, 240, 25.0)));
    let mut avc_seq_tag = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    let avcc_bytes =
        disc_library::media_pipeline::h264::RealH264Encoder::new(320, 240, 25, 2000).avcc_record();
    avc_seq_tag.extend_from_slice(&avcc_bytes);
    flv_stream.extend_from_slice(&flv_tag(9, 0, &avc_seq_tag));
    flv_stream.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x12, 0x10]));
    flv_stream.extend_from_slice(&flv_tag(
        9,
        50,
        &[
            0x17, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x65, 0x88,
        ],
    ));
    flv_stream.extend_from_slice(&flv_tag(8, 50, &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24]));
    flv_stream.extend_from_slice(&flv_tag(
        9,
        90,
        &[
            0x27, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x41, 0x9A,
        ],
    ));
    fs::write(&flv_with_avcc, &flv_stream).unwrap();

    let flv_mp4 = scratch.path().join("flv-resync.mp4");
    let flv_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv_with_avcc.display().to_string(),
            "output": flv_mp4.display().to_string(),
            "audio_resync_ms": 120,
        }),
    );
    assert_eq!(flv_res["audio_resync_ms"], json!(120));
    let flv_bytes = fs::read(&flv_mp4).unwrap();
    assert!(
        flv_bytes.windows(4).any(|w| w == b"avcC"),
        "H.264 track must carry avcC"
    );
    assert!(
        flv_bytes.windows(4).any(|w| w == b"esds"),
        "AAC track must carry esds"
    );
    let elsts = find_iso_boxes(&flv_bytes, b"elst");
    assert!(
        elsts.len() >= 2,
        "non-zero start PTS and audio_resync_ms must emit ISO-BMFF edts/elst for both tracks"
    );
    // Audio track mdhd timescale must be exact sample_rate (44100) and stts delta == 1024.
    let flv_mdhds = find_iso_boxes(&flv_bytes, b"mdhd");
    assert!(
        flv_mdhds
            .iter()
            .any(|m| { u32::from_be_bytes([m[12], m[13], m[14], m[15]]) == 44_100 }),
        "AAC track mdhd timescale must equal exact 44100 Hz"
    );
    let flv_sttss = find_iso_boxes(&flv_bytes, b"stts");
    assert!(
        flv_sttss
            .iter()
            .any(|s| { s.len() >= 16 && u32::from_be_bytes([s[12], s[13], s[14], s[15]]) == 1024 }),
        "AAC track stts delta must be exact 1024 samples"
    );
    let _ = flv;
}

#[test]
fn blocker4_premiere_2pass_vbr_crf_intra_and_prores_dnxhr_mezzanine_roundtrip() {
    let scratch = Scratch::new("premiere");
    let data = scratch.data();
    let (dv, _, _) = write_fixtures(&scratch);

    // 1. Real 2-pass VBR H.264 with target + max bitrate + CFR.
    let vbr2_mp4 = scratch.path().join("vbr2pass.mp4");
    let vbr2 = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": vbr2_mp4.display().to_string(),
            "video_codec": "h264",
            "rate_control": "vbr_2pass",
            "bitrate_kbps": 2500,
            "max_bitrate_kbps": 4000,
            "vbr_passes": 2,
            "cfr": true,
        }),
    );
    assert_eq!(vbr2["transcoded"], json!(true));
    assert_eq!(vbr2["rate_control"], json!("vbr_2pass"));
    assert_eq!(vbr2["vbr_passes"], json!(2));
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&vbr2_mp4).unwrap();
    let vtrack = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("H.264 video track");
    assert_eq!(vtrack.codec, "avc1");
    assert_eq!(vtrack.sizes.len(), 2);
    let mp4_raw = fs::read(&vbr2_mp4).unwrap();
    let mut dec =
        disc_library::media_pipeline::h264::BaselineH264Decoder::from_avcc(&vtrack.avcc_record)
            .expect("valid avcC");
    for (&off, &sz) in vtrack.offsets.iter().zip(vtrack.sizes.iter()) {
        let sample = &mp4_raw[off as usize..(off as usize + sz as usize)];
        let pic = dec
            .decode_avcc_sample(sample)
            .expect("2-pass H.264 frame decodes");
        assert_eq!(pic.y.len(), 720 * 576);
    }

    // 2. H.264 All-Intra with perceptual CRF.
    let intra_mp4 = scratch.path().join("intra_crf.mp4");
    let intra = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": intra_mp4.display().to_string(),
            "video_codec": "h264_intra",
            "rate_control": "crf",
            "crf": 22,
        }),
    );
    assert_eq!(intra["video_codec"], json!("h264_intra"));
    assert_eq!(intra["rate_control"], json!("crf"));

    // 3. Apple ProRes 422 (.mov) -> decode back to 720x576 pixels!
    let prores_mov = scratch.path().join("master_prores.mov");
    let prores = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": prores_mov.display().to_string(),
            "video_codec": "prores_422",
        }),
    );
    assert_eq!(prores["video_codec"], json!("prores_422"));
    assert_eq!(prores["container"], json!("mov"));
    let prores_bytes = fs::read(&prores_mov).unwrap();
    assert!(
        prores_bytes.windows(4).any(|w| w == b"apcn"),
        "ProRes 422 fourcc"
    );
    assert!(
        prores_bytes.windows(4).any(|w| w == b"colr"),
        "ProRes colr atom"
    );
    let pr_tracks = disc_library::media_pipeline::mp4::read_tracks(&prores_mov).unwrap();
    let pr_v = pr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(pr_v.sizes.len(), 2);
    let pr_frame0 =
        &prores_bytes[pr_v.offsets[0] as usize..pr_v.offsets[0] as usize + pr_v.sizes[0] as usize];
    let pr_dec = disc_library::media_pipeline::mezzanine::decode_frame_yuv420p(
        disc_library::media_pipeline::mezzanine::MezzanineCodec::ProRes422,
        pr_frame0,
    )
    .expect("ProRes 422 frame decodes back to YUV420p");
    assert_eq!((pr_dec.width, pr_dec.height), (720, 576));

    // 4. Avid DNxHR HQ (.mov) -> verify ACLR/APRG/ARES atoms + decode back to pixels!
    let dnx_mov = scratch.path().join("master_dnxhr.mov");
    let dnx = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": dnx_mov.display().to_string(),
            "video_codec": "dnxhr_hq",
        }),
    );
    assert_eq!(dnx["video_codec"], json!("dnxhr_hq"));
    let dnx_bytes = fs::read(&dnx_mov).unwrap();
    assert!(
        dnx_bytes.windows(4).any(|w| w == b"AVdn"),
        "DNxHR AVdn fourcc"
    );
    assert!(
        dnx_bytes.windows(4).any(|w| w == b"ACLR"),
        "DNxHR ACLR atom"
    );
    assert!(
        dnx_bytes.windows(4).any(|w| w == b"ARES"),
        "DNxHR ARES atom"
    );
    let dnx_tracks = disc_library::media_pipeline::mp4::read_tracks(&dnx_mov).unwrap();
    let dnx_v = dnx_tracks.iter().find(|t| t.is_video()).unwrap();
    let dnx_frame0 =
        &dnx_bytes[dnx_v.offsets[0] as usize..dnx_v.offsets[0] as usize + dnx_v.sizes[0] as usize];
    let dnx_dec = disc_library::media_pipeline::mezzanine::decode_frame_yuv420p(
        disc_library::media_pipeline::mezzanine::MezzanineCodec::DnxHrHq,
        dnx_frame0,
    )
    .expect("DNxHR HQ frame decodes back to YUV420p");
    assert_eq!((dnx_dec.width, dnx_dec.height), (720, 576));

    // 5. hw_encoder_tuning reports explicit 2-pass VBR + peak bitrate.
    let tuned = cli_ok(
        &data,
        &[
            "--hw-encoder-tuning",
            &json!({
                "codec": "h264",
                "rate_control": "vbr_2pass",
                "bitrate_kbps": 10000,
                "max_bitrate_kbps": 16000
            })
            .to_string(),
        ],
    );
    assert_eq!(tuned["rate"]["passes"], json!(2));
    assert_eq!(tuned["rate"]["two_pass"], json!(true));
    assert_eq!(tuned["rate"]["max_bitrate_kbps"], json!(16000));
}

#[test]
fn blocker5_radio_podcast_wishlist_and_scheduler_work_via_cli_and_mcp() {
    let scratch = Scratch::new("radio-podcast");
    let data = scratch.data();

    // Build an Icecast ICY stream payload with 2 songs separated by StreamTitle metadata.
    fn make_icy_response(station: &str, song1: &str, song2: &str) -> Vec<u8> {
        let metaint = 512usize;
        let meta_block = |title: &str| -> Vec<u8> {
            let s = format!("StreamTitle='{title}';");
            let blocks = s.len().div_ceil(16);
            let mut out = vec![blocks as u8];
            out.extend_from_slice(s.as_bytes());
            out.resize(1 + blocks * 16, 0);
            out
        };
        let mut resp = format!(
            "ICY 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {station}\r\nicy-genre: Electronic\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\n\r\n"
        )
        .into_bytes();
        // Fake MP3 sync frames (0xFF 0xFB 0x90 0x00 ...)
        let mut chunk1 = vec![0xAAu8; metaint];
        chunk1[0] = 0xFF;
        chunk1[1] = 0xFB;
        let mut chunk2 = vec![0xBBu8; metaint];
        chunk2[0] = 0xFF;
        chunk2[1] = 0xFB;
        let mut chunk3 = vec![0xCCu8; metaint];
        chunk3[0] = 0xFF;
        chunk3[1] = 0xFB;
        resp.extend_from_slice(&chunk1);
        resp.extend_from_slice(&meta_block(song1));
        resp.extend_from_slice(&chunk2);
        resp.extend_from_slice(&meta_block(song2));
        resp.extend_from_slice(&chunk3);
        resp
    }

    let spawn_once_server = |body: Vec<u8>, hits: usize| -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            for _ in 0..hits {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut req = [0u8; 1024];
                    let _ = stream.read(&mut req);
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
            }
        });
        (port, handle)
    };

    let (st1_port, h1) = spawn_once_server(
        make_icy_response("Synth FM", "Aurora - Midnight Pulse", "Vektor - Neon Drift"),
        3,
    );
    let (st2_port, h2) = spawn_once_server(
        make_icy_response(
            "Jazz Lounge",
            "Miles - Blue Horizon",
            "Coltrane - Starlight",
        ),
        1,
    );

    let episode_audio = b"\xFF\xFB\x90\x00PODCAST-EPISODE-AUDIO-PAYLOAD-1234567890".to_vec();
    let ep_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ep_port = ep_listener.local_addr().unwrap().port();
    let ep_audio_clone = episode_audio.clone();
    let h_pod = std::thread::spawn(move || {
        let rss = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><rss version=\"2.0\"><channel><title>Rust Audio Cast</title><item><title>Episode 01</title><enclosure url=\"http://127.0.0.1:{ep_port}/ep1.mp3\" length=\"{}\" type=\"audio/mpeg\"/></item></channel></rss>",
            ep_audio_clone.len()
        );
        for _ in 0..3 {
            if let Ok((mut stream, _)) = ep_listener.accept() {
                let mut req = [0u8; 2048];
                let n = stream.read(&mut req).unwrap_or(0);
                let head = String::from_utf8_lossy(&req[..n]);
                if head.contains("GET /ep1.mp3") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        ep_audio_clone.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(&ep_audio_clone);
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rss}",
                        rss.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                let _ = stream.flush();
            }
        }
    });

    // 1. Add wishlist rule via CLI.
    let wl = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "wishlist_add",
                "id": "wish-1",
                "artist": "Vektor",
                "title": "Neon Drift"
            })
            .to_string(),
        ],
    );
    assert_eq!(wl["wishlist_count"], json!(1));

    // 2. Capture single ICY station via CLI with automatic splitting + ID3v2.3 tags.
    let radio_dir = scratch.path().join("radio-out");
    let cap = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_station",
                "url": format!("http://127.0.0.1:{st1_port}/stream"),
                "output_dir": radio_dir.display().to_string(),
                "split_on_metadata": true,
                "write_tags": true
            })
            .to_string(),
        ],
    );
    let tracks = cap["report"]["tracks"].as_array().unwrap();
    assert!(
        tracks.len() >= 2,
        "must split into separate song tracks: {cap}"
    );
    let matched_track = tracks
        .iter()
        .find(|t| t["title"] == "Neon Drift")
        .expect("wishlist track captured");
    let mp3_bytes = fs::read(matched_track["path"].as_str().unwrap()).unwrap();
    assert_eq!(
        &mp3_bytes[..3],
        b"ID3",
        "MP3 track must carry real ID3v2.3 tag"
    );
    assert!(mp3_bytes.windows(10).any(|w| w == b"Neon Drift"));

    // Confirm wishlist fulfillment was persisted.
    let wl_list = cli_ok(&data, &["--radio-podcast", r#"{"action":"wishlist_list"}"#]);
    assert_eq!(wl_list["wishlist"][0]["fulfilled_count"], json!(1));

    // 3. Parallel multi-station capture via served MCP JSON-RPC!
    let server = Server::start(&data);
    server.handshake();
    let par_dir = scratch.path().join("parallel-out");
    let par = server.call(
        "radio_podcast",
        json!({
            "action": "capture_parallel",
            "output_dir": par_dir.display().to_string(),
            "stations": [
                {"url": format!("http://127.0.0.1:{st1_port}/s1"), "station": "Synth FM"},
                {"url": format!("http://127.0.0.1:{st2_port}/s2"), "station": "Jazz Lounge"}
            ]
        }),
    );
    assert_eq!(par["stations_captured"], json!(2));
    assert!(par["total_tracks"].as_u64().unwrap() >= 4);

    // 4. Podcast RSS probe + download via MCP!
    let pod_probe = server.call(
        "radio_podcast",
        json!({
            "action": "podcast_probe",
            "url": format!("http://127.0.0.1:{ep_port}/feed.xml")
        }),
    );
    assert_eq!(pod_probe["show"], json!("Rust Audio Cast"));
    assert_eq!(pod_probe["episode_count"], json!(1));

    let pod_dir = scratch.path().join("podcasts-out");
    let pod_dl = server.call(
        "radio_podcast",
        json!({
            "action": "podcast_download",
            "url": format!("http://127.0.0.1:{ep_port}/feed.xml"),
            "output_dir": pod_dir.display().to_string(),
            "max_episodes": 1
        }),
    );
    assert_eq!(pod_dl["episodes_downloaded"], json!(1));
    let ep_path = pod_dl["episodes"][0]["path"].as_str().unwrap();
    assert_eq!(fs::read(ep_path).unwrap(), episode_audio);

    // Stop the live MCP server (whose unattended background scheduler would otherwise
    // claim due jobs automatically) before testing offline CLI schedule_add + schedule_run.
    drop(server);

    // 5. Scheduled radio recording via CLI.
    let sched_dir = scratch.path().join("sched-out");
    let _ = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "schedule_add",
                "id": "sched-1",
                "label": "Nightly Synth",
                "kind": "radio",
                "url": format!("http://127.0.0.1:{st1_port}/sched"),
                "output_dir": sched_dir.display().to_string(),
                "start_epoch_secs": 100
            })
            .to_string(),
        ],
    );
    let ran = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "schedule_run",
                "now_epoch_secs": 200
            })
            .to_string(),
        ],
    );
    assert_eq!(ran["executed"], json!(1));
    assert_eq!(ran["runs"][0]["status"], json!("completed"));

    let _ = h1.join();
    let _ = h2.join();
    let _ = h_pod.join();
}

#[test]
fn p1_01_cfr_resampling_duplicates_and_drops_vfr_frames_and_measures_premiere_bitrates() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
        mezzanine::{verify_dnxhr_st2019_frame, verify_prores_rdd36_frame},
        types::MemoryPolicy,
    };

    let scratch = Scratch::new("cfr-premiere");
    let data = scratch.data();
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

    // Build a real VFR H.264-in-FLV clip with 5 visually distinct solid-luma frames
    // (Y = 40, 80, 120, 160, 200) at timestamps 0, 40, 160, 170, 200 ms (nominal 25 fps / 40 ms):
    // - 120 ms gap after frame 1 (40 -> 160 ms): CFR must duplicate frame 1 twice (at 80, 120 ms)
    // - 10 ms burst at frame 3 (160 -> 170 -> 200 ms): CFR must drop frame 3
    let (w, h) = (128usize, 96usize);
    let mut enc_cfg = H264EncoderConfig::new(w, h, 25, 2_000);
    enc_cfg.rate_control = RateControlMode::Cqp { qp: 14 };
    enc_cfg.keyframe_interval = 1;
    let mut enc = RealH264Encoder::with_config(enc_cfg);
    let avcc = enc.avcc_record();
    let lumas = [40u8, 80, 120, 160, 200];
    let pts_list = [0u32, 40, 160, 170, 200];
    let uv = vec![128u8; (w / 2) * (h / 2)];

    let vfr_flv = scratch.path().join("vfr_source.flv");
    let mut flv = flv_header();
    flv.extend_from_slice(&flv_tag(
        18,
        0,
        &build_metadata(0.24, w as u32, h as u32, 25.0),
    ));
    let mut seq_tag = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq_tag.extend_from_slice(&avcc);
    flv.extend_from_slice(&flv_tag(9, 0, &seq_tag));
    flv.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x12, 0x10]));
    for (&luma, &pts_ms) in lumas.iter().zip(pts_list.iter()) {
        let y = vec![luma; w * h];
        let (cf, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, u64::from(pts_ms) * 1_000, true);
        let mut tag_body = vec![0x17, 0x01, 0x00, 0x00, 0x00];
        tag_body.extend_from_slice(&cf.avcc_sample);
        flv.extend_from_slice(&flv_tag(9, pts_ms, &tag_body));
    }
    flv.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24]));
    fs::write(&vfr_flv, &flv).unwrap();

    // 1. action=remux with cfr=true on VFR input must refuse honestly.
    let remux_out = scratch.path().join("remux_refused.mp4");
    let remux_err = intake_cli_fails(
        &data,
        json!({
            "action": "remux",
            "source": vfr_flv.display().to_string(),
            "output": remux_out.display().to_string(),
            "cfr": true,
        }),
    );
    assert!(
        remux_err.contains("convert"),
        "remux with cfr=true on VFR must direct caller to convert: {remux_err}"
    );
    assert!(!remux_out.exists());

    // 2. action=convert with ONLY cfr=true (no video_codec!) MUST trigger real CFR resampling.
    let cfr_mp4 = scratch.path().join("conformed_cfr.mp4");
    let cfr_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_flv.display().to_string(),
            "output": cfr_mp4.display().to_string(),
            "cfr": true,
        }),
    );
    assert_eq!(cfr_res["transcoded"], json!(true));
    assert_eq!(cfr_res["cfr"], json!(true));
    assert_eq!(cfr_res["cfr_applied"], json!(true));
    assert_eq!(cfr_res["source_vfr"], json!(true));
    assert_eq!(cfr_res["frames_in"], json!(5));
    assert_eq!(cfr_res["frames_out"], json!(6));
    assert_eq!(cfr_res["frames_duplicated"], json!(2));
    assert_eq!(cfr_res["frames_dropped"], json!(1));
    assert!(cfr_res["achieved_bitrate_kbps"].as_u64().unwrap() > 0);

    // Inspect raw MP4 boxes: strictly 1 stts entry (constant 1000-tick delta @ 25000 Hz = exact 25 fps).
    let cfr_bytes = fs::read(&cfr_mp4).unwrap();
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&cfr_mp4).unwrap();
    let vtrack = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("CFR video track");
    assert_eq!(vtrack.timescale, 25_000);
    assert_eq!(vtrack.sizes.len(), 6);
    assert_eq!(vtrack.sample_durations, vec![1000u32; 6]);
    let stts_boxes = find_iso_boxes(&cfr_bytes, b"stts");
    let vid_stts = stts_boxes[0];
    let entry_count = u32::from_be_bytes([vid_stts[4], vid_stts[5], vid_stts[6], vid_stts[7]]);
    assert_eq!(
        entry_count, 1,
        "CFR video track must have a single constant stts entry"
    );

    // Decode all 6 output frames and verify exact visual duplication & drop cadence!
    let mut dec = BaselineH264Decoder::from_avcc(&vtrack.avcc_record).expect("valid avcC");
    let mut mean_lumas = Vec::new();
    for (&off, &sz) in vtrack.offsets.iter().zip(vtrack.sizes.iter()) {
        let sample = &cfr_bytes[off as usize..off as usize + sz as usize];
        let pic = dec.decode_avcc_sample(sample).expect("CFR frame decodes");
        let mean = pic.y.iter().map(|&p| u64::from(p)).sum::<u64>() / (pic.y.len() as u64);
        mean_lumas.push(mean as i64);
    }
    let expected_lumas = [40i64, 80, 80, 80, 120, 200];
    for (idx, (&got, &exp)) in mean_lumas.iter().zip(expected_lumas.iter()).enumerate() {
        assert!(
            (got - exp).abs() <= 14,
            "CFR frame {idx} luma mismatch: got {got}, expected ~{exp} (full={mean_lumas:?})"
        );
    }

    // 3. action=convert with cfr=false preserves real VFR stts deltas and reports cfr=false truthfully.
    let vfr_mp4 = scratch.path().join("preserved_vfr.mp4");
    let vfr_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_flv.display().to_string(),
            "output": vfr_mp4.display().to_string(),
            "video_codec": "h264",
            "cfr": false,
        }),
    );
    assert_eq!(vfr_res["cfr"], json!(false));
    assert_eq!(vfr_res["cfr_applied"], json!(false));
    assert_eq!(vfr_res["source_vfr"], json!(true));
    assert_eq!(vfr_res["frames_in"], json!(5));
    assert_eq!(vfr_res["frames_out"], json!(5));
    let vfr_tracks = disc_library::media_pipeline::mp4::read_tracks(&vfr_mp4).unwrap();
    let vfr_vt = vfr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vfr_vt.timescale, 90_000);
    assert_eq!(vfr_vt.sample_durations[0], 3_600); // 40 ms
    assert_eq!(vfr_vt.sample_durations[1], 10_800); // 120 ms
    assert_eq!(vfr_vt.sample_durations[2], 900); // 10 ms
    assert_eq!(vfr_vt.sample_durations[3], 2_700); // 30 ms

    // 4. target_fps="30000/1001" produces exact NTSC 29.97 CFR rational clock.
    let ntsc_mp4 = scratch.path().join("conformed_ntsc.mp4");
    let ntsc_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_flv.display().to_string(),
            "output": ntsc_mp4.display().to_string(),
            "cfr": true,
            "target_fps": "30000/1001",
        }),
    );
    assert_eq!(ntsc_res["cfr"], json!(true));
    assert_eq!(ntsc_res["fps"], json!("30000/1001"));
    let ntsc_tracks = disc_library::media_pipeline::mp4::read_tracks(&ntsc_mp4).unwrap();
    let ntsc_vt = ntsc_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(ntsc_vt.timescale, 30_000);
    assert!(ntsc_vt.sample_durations.iter().all(|&d| d == 1001));

    // 5. Premiere rate control modes (VBR 1-pass, VBR 2-pass, CBR, CRF, CQP) + measured bitrates
    //    and independent SMPTE RDD 36 / ST 2019 mezzanine verification.
    let raw_yuv = scratch.path().join("moving_160x96_25f.yuv");
    let (mw, mh) = (160usize, 96usize);
    let mut yuv_data = Vec::new();
    for f in 0..25usize {
        for r in 0..mh {
            for c in 0..mw {
                yuv_data.push(((c * 3 + r * 5 + f * 17) % 200 + 24) as u8);
            }
        }
        yuv_data.extend(std::iter::repeat_n(128u8, (mw / 2) * (mh / 2) * 2));
    }
    fs::write(&raw_yuv, &yuv_data).unwrap();
    // Wrap raw YUV frames into a real H.264 MP4 fixture (25 frames @ 25 fps = 1.0 s).
    let mut src_enc = RealH264Encoder::new(mw, mh, 25, 3_000);
    let src_avcc = src_enc.avcc_record();
    let src_flv = scratch.path().join("moving_1s.flv");
    let mut mflv = flv_header();
    mflv.extend_from_slice(&flv_tag(
        18,
        0,
        &build_metadata(1.0, mw as u32, mh as u32, 25.0),
    ));
    let mut mseq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    mseq.extend_from_slice(&src_avcc);
    mflv.extend_from_slice(&flv_tag(9, 0, &mseq));
    let y_sz = mw * mh;
    let uv_sz = (mw / 2) * (mh / 2);
    let f_sz = y_sz + uv_sz * 2;
    for f in 0..25usize {
        let base = f * f_sz;
        let (cf, _) = src_enc.encode_yuv420p(
            &topo,
            &yuv_data[base..base + y_sz],
            &yuv_data[base + y_sz..base + y_sz + uv_sz],
            &yuv_data[base + y_sz + uv_sz..base + f_sz],
            (f as u64) * 40_000,
            f == 0,
        );
        let mut body = vec![
            if cf.keyframe { 0x17 } else { 0x27 },
            0x01,
            0x00,
            0x00,
            0x00,
        ];
        body.extend_from_slice(&cf.avcc_sample);
        mflv.extend_from_slice(&flv_tag(9, (f * 40) as u32, &body));
    }
    fs::write(&src_flv, &mflv).unwrap();

    let vbr2_out = scratch.path().join("rc_vbr2.mp4");
    let vbr2 = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": vbr2_out.display().to_string(),
            "video_codec": "h264",
            "rate_control": "vbr_2pass",
            "bitrate_kbps": 1200,
            "max_bitrate_kbps": 2400,
            "vbr_passes": 2,
            "cfr": true,
        }),
    );
    let vbr2_tracks = disc_library::media_pipeline::mp4::read_tracks(&vbr2_out).unwrap();
    let vbr2_vt = vbr2_tracks.iter().find(|t| t.is_video()).unwrap();
    let actual_bytes: u64 = vbr2_vt.sizes.iter().map(|&s| u64::from(s)).sum();
    let expected_kbps = (actual_bytes * 8 + 500) / 1000;
    assert_eq!(vbr2["achieved_bitrate_kbps"], json!(expected_kbps));
    assert!(vbr2["peak_1s_bitrate_kbps"].as_u64().unwrap() >= expected_kbps);

    let crf_hi = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": scratch.path().join("rc_crf18.mp4").display().to_string(),
            "video_codec": "h264",
            "rate_control": "crf",
            "crf": 18,
            "cfr": true,
        }),
    );
    let crf_lo = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": scratch.path().join("rc_crf36.mp4").display().to_string(),
            "video_codec": "h264",
            "rate_control": "crf",
            "crf": 36,
            "cfr": true,
        }),
    );
    assert!(
        crf_hi["achieved_bitrate_kbps"].as_u64().unwrap()
            > crf_lo["achieved_bitrate_kbps"].as_u64().unwrap(),
        "CRF 18 must achieve higher bitrate than CRF 36 ({} vs {})",
        crf_hi["achieved_bitrate_kbps"],
        crf_lo["achieved_bitrate_kbps"]
    );

    let cqp_hi = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": scratch.path().join("rc_cqp18.mp4").display().to_string(),
            "video_codec": "h264",
            "rate_control": "cqp",
            "qp": 18,
            "cfr": true,
        }),
    );
    let cqp_lo = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": scratch.path().join("rc_cqp36.mp4").display().to_string(),
            "video_codec": "h264",
            "rate_control": "cqp",
            "qp": 36,
            "cfr": true,
        }),
    );
    assert!(
        cqp_hi["achieved_bitrate_kbps"].as_u64().unwrap()
            > cqp_lo["achieved_bitrate_kbps"].as_u64().unwrap(),
        "CQP 18 must achieve higher bitrate than CQP 36"
    );

    let cbr = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_flv.display().to_string(),
            "output": scratch.path().join("rc_cbr.mp4").display().to_string(),
            "video_codec": "h264",
            "rate_control": "cbr",
            "bitrate_kbps": 1000,
            "cfr": true,
        }),
    );
    assert_eq!(cbr["rate_control"], json!("cbr"));
    assert!(cbr["achieved_bitrate_kbps"].as_u64().unwrap() > 0);

    // Independent structural spec verification on ProRes 422 and DNxHR HQ QuickTime MOV outputs.
    let pr_mov = scratch.path().join("spec_prores.mov");
    let _ = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_flv.display().to_string(),
            "output": pr_mov.display().to_string(),
            "video_codec": "prores_422",
            "cfr": true,
        }),
    );
    let pr_raw = fs::read(&pr_mov).unwrap();
    assert!(
        pr_raw.windows(16).any(|w| w == b"Apple ProRes 422"),
        "QuickTime compressorname"
    );
    assert!(
        pr_raw.windows(4).any(|w| w == b"fiel"),
        "QuickTime fiel atom"
    );
    let pr_tracks = disc_library::media_pipeline::mp4::read_tracks(&pr_mov).unwrap();
    let pr_vt = pr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        pr_vt.sizes.len(),
        6,
        "CFR ProRes output must also carry 6 conformed frames"
    );
    let pr_sample0 =
        &pr_raw[pr_vt.offsets[0] as usize..pr_vt.offsets[0] as usize + pr_vt.sizes[0] as usize];
    let pr_spec = verify_prores_rdd36_frame(pr_sample0).expect("SMPTE RDD 36 spec check passes");
    assert_eq!((pr_spec.width, pr_spec.height), (128, 96));
    assert!(pr_spec.has_luma_qmat && pr_spec.has_chroma_qmat);

    let dnx_mov = scratch.path().join("spec_dnxhr.mov");
    let _ = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_flv.display().to_string(),
            "output": dnx_mov.display().to_string(),
            "video_codec": "dnxhr_hq",
            "cfr": true,
        }),
    );
    let dnx_raw = fs::read(&dnx_mov).unwrap();
    assert!(dnx_raw.windows(4).any(|w| w == b"fiel"));
    assert!(dnx_raw.windows(4).any(|w| w == b"ACLR"));
    assert!(dnx_raw.windows(4).any(|w| w == b"APRG"));
    assert!(dnx_raw.windows(4).any(|w| w == b"ARES"));
    let dnx_tracks = disc_library::media_pipeline::mp4::read_tracks(&dnx_mov).unwrap();
    let dnx_vt = dnx_tracks.iter().find(|t| t.is_video()).unwrap();
    let dnx_sample0 =
        &dnx_raw[dnx_vt.offsets[0] as usize..dnx_vt.offsets[0] as usize + dnx_vt.sizes[0] as usize];
    let dnx_spec = verify_dnxhr_st2019_frame(dnx_sample0).expect("SMPTE ST 2019 spec check passes");
    assert_eq!(dnx_spec.compression_id, 1272);
    assert_eq!((dnx_spec.width, dnx_spec.height), (128, 96));
}

#[test]
fn p1_02_https_radio_icy_redirect_podcast_and_untrusted_cert_rejection() {
    let scratch = Scratch::new("https-radio");
    let data = scratch.data();
    let identity = tls12_loopback::TlsCertIdentity::generate_localhost();
    let ca_path = scratch.path().join("loopback-ca.pem");
    fs::write(&ca_path, &identity.cert_pem).unwrap();
    let ca_str = ca_path.display().to_string();

    fn make_https_icy(station: &str, s1: &str, s2: &str) -> Vec<u8> {
        let metaint = 512usize;
        let meta = |t: &str| {
            let s = format!("StreamTitle='{t}';");
            let blocks = s.len().div_ceil(16);
            let mut out = vec![blocks as u8];
            out.extend_from_slice(s.as_bytes());
            out.resize(1 + blocks * 16, 0);
            out
        };
        let mut resp = format!(
            "ICY 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {station}\r\nicy-genre: Synth\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\n\r\n"
        )
        .into_bytes();
        let mut c1 = vec![0xAAu8; metaint];
        c1[0] = 0xFF;
        c1[1] = 0xFB;
        let mut c2 = vec![0xBBu8; metaint];
        c2[0] = 0xFF;
        c2[1] = 0xFB;
        let mut c3 = vec![0xCCu8; metaint];
        c3[0] = 0xFF;
        c3[1] = 0xFB;
        resp.extend_from_slice(&c1);
        resp.extend_from_slice(&meta(s1));
        resp.extend_from_slice(&c2);
        resp.extend_from_slice(&meta(s2));
        resp.extend_from_slice(&c3);
        resp
    }

    let episode_audio = b"\xFF\xFB\x90\x00HTTPS-PODCAST-EPISODE-BYTES-9876543210".to_vec();
    let tls_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let tls_port = tls_listener.local_addr().unwrap().port();
    let id_clone = identity.clone();
    let ep_clone = episode_audio.clone();
    // Expect 6 connections: (1) untrusted rejection handshake, (2) verified HTTPS radio,
    // (3) HTTP->HTTPS redirect radio, (4) HTTPS podcast probe, (5) HTTPS podcast download feed,
    // (6) HTTPS podcast download enclosure.
    let tls_thread = std::thread::spawn(move || {
        let icy_body = make_https_icy("Secure FM", "Aurora - Solar Wind", "Vektor - Crystal Pulse");
        let rss = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><rss version=\"2.0\"><channel><title>Secure Audio Show</title><item><title>TLS Episode 01</title><enclosure url=\"https://localhost:{tls_port}/ep1.mp3\" length=\"{}\" type=\"audio/mpeg\"/></item></channel></rss>",
            ep_clone.len()
        );
        for _ in 0..6 {
            if let Ok((stream, _)) = tls_listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
                let icy_ref = &icy_body;
                let rss_ref = &rss;
                let ep_ref = &ep_clone;
                let _ = tls12_loopback::serve_https_once(stream, &id_clone, |req| {
                    if req.starts_with("GET /live ") {
                        icy_ref.clone()
                    } else if req.starts_with("GET /ep1.mp3 ") {
                        let mut out = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            ep_ref.len()
                        )
                        .into_bytes();
                        out.extend_from_slice(ep_ref);
                        out
                    } else {
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rss_ref}",
                            rss_ref.len()
                        )
                        .into_bytes()
                    }
                });
            }
        }
    });

    // Plain HTTP redirector -> HTTPS radio station.
    let redir_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let redir_port = redir_listener.local_addr().unwrap().port();
    let redir_thread = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = redir_listener.accept() {
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req);
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: https://localhost:{tls_port}/live\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    // 1. Untrusted self-signed cert MUST fail when SSL_CERT_FILE is absent.
    let untrusted_dir = scratch.path().join("untrusted-out");
    let err = cli_fails_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_station",
                "url": format!("https://localhost:{tls_port}/live"),
                "output_dir": untrusted_dir.display().to_string(),
            })
            .to_string(),
        ],
        &["SSL_CERT_FILE"],
    );
    assert!(
        !err.is_empty(),
        "untrusted HTTPS certificate must be rejected"
    );

    // 2. Trusted HTTPS ICY capture with wishlist matching & ID3v2.3 tagging.
    let _ = cli_ok_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "wishlist_add",
                "id": "wl-https",
                "artist": "Vektor",
                "title": "Crystal Pulse"
            })
            .to_string(),
        ],
        &[("SSL_CERT_FILE", &ca_str)],
    );
    let https_dir = scratch.path().join("https-radio-out");
    let cap = cli_ok_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_station",
                "url": format!("https://localhost:{tls_port}/live"),
                "output_dir": https_dir.display().to_string(),
                "split_on_metadata": true,
                "write_tags": true,
            })
            .to_string(),
        ],
        &[("SSL_CERT_FILE", &ca_str)],
    );
    let tracks = cap["report"]["tracks"].as_array().unwrap();
    assert!(
        tracks.len() >= 2,
        "HTTPS ICY capture must split songs: {cap}"
    );
    let matched = tracks
        .iter()
        .find(|t| t["title"] == "Crystal Pulse")
        .expect("HTTPS wishlist song captured");
    let mp3 = fs::read(matched["path"].as_str().unwrap()).unwrap();
    assert_eq!(&mp3[..3], b"ID3");

    // 3. HTTP -> HTTPS redirect transparently upgrades to verified TLS.
    let redir_dir = scratch.path().join("redir-https-out");
    let redir_cap = cli_ok_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_station",
                "url": format!("http://127.0.0.1:{redir_port}/redirect"),
                "output_dir": redir_dir.display().to_string(),
            })
            .to_string(),
        ],
        &[("SSL_CERT_FILE", &ca_str)],
    );
    assert_eq!(redir_cap["report"]["station"], json!("Secure FM"));
    assert!(redir_cap["report"]["tracks"].as_array().unwrap().len() >= 2);

    // 4. HTTPS Podcast RSS probe + HTTPS enclosure download.
    let probe = cli_ok_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "podcast_probe",
                "url": format!("https://localhost:{tls_port}/feed.xml"),
            })
            .to_string(),
        ],
        &[("SSL_CERT_FILE", &ca_str)],
    );
    assert_eq!(probe["show"], json!("Secure Audio Show"));
    assert_eq!(probe["episode_count"], json!(1));

    let pod_dir = scratch.path().join("https-podcast-out");
    let dl = cli_ok_env(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "podcast_download",
                "url": format!("https://localhost:{tls_port}/feed.xml"),
                "output_dir": pod_dir.display().to_string(),
                "max_episodes": 1,
            })
            .to_string(),
        ],
        &[("SSL_CERT_FILE", &ca_str)],
    );
    assert_eq!(dl["episodes_downloaded"], json!(1));
    let ep_path = dl["episodes"][0]["path"].as_str().unwrap();
    assert_eq!(fs::read(ep_path).unwrap(), episode_audio);

    let _ = redir_thread.join();
    let _ = tls_thread.join();
}

#[test]
fn p1_03_unattended_background_scheduler_executes_due_radio_and_podcast_without_manual_run() {
    let scratch = Scratch::new("unattended-sched");
    let data = scratch.data();
    let identity = tls12_loopback::TlsCertIdentity::generate_localhost();
    let ca_path = scratch.path().join("sched-ca.pem");
    fs::write(&ca_path, &identity.cert_pem).unwrap();
    let ca_str = ca_path.display().to_string();

    // HTTPS radio station served to the unattended scheduler.
    let tls_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let tls_port = tls_listener.local_addr().unwrap().port();
    let id_clone = identity.clone();
    let radio_thread = std::thread::spawn(move || {
        if let Ok((stream, _)) = tls_listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
            let _ = tls12_loopback::serve_https_once(stream, &id_clone, |_req| {
                let mut body = b"ICY 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Auto FM\r\nicy-metaint: 256\r\n\r\n".to_vec();
                let mut c1 = vec![0xAAu8; 256];
                c1[0] = 0xFF;
                c1[1] = 0xFB;
                let title = b"StreamTitle='Auto Artist - Night Signal';";
                let blocks = title.len().div_ceil(16);
                let mut meta = vec![blocks as u8];
                meta.extend_from_slice(title);
                meta.resize(1 + blocks * 16, 0);
                let mut c2 = vec![0xBBu8; 256];
                c2[0] = 0xFF;
                c2[1] = 0xFB;
                body.extend_from_slice(&c1);
                body.extend_from_slice(&meta);
                body.extend_from_slice(&c2);
                body
            });
        }
    });

    // HTTP podcast server for recurring unattended download.
    let ep_bytes = b"\xFF\xFB\x90\x00UNATTENDED-PODCAST-AUDIO-OK".to_vec();
    let pod_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let pod_port = pod_listener.local_addr().unwrap().port();
    let ep_clone = ep_bytes.clone();
    let pod_thread = std::thread::spawn(move || {
        let rss = format!(
            "<?xml version=\"1.0\"?><rss version=\"2.0\"><channel><title>Auto Pod</title><item><title>Auto Ep</title><enclosure url=\"http://127.0.0.1:{pod_port}/ep.mp3\" length=\"{}\" type=\"audio/mpeg\"/></item></channel></rss>",
            ep_clone.len()
        );
        for _ in 0..2 {
            if let Ok((mut stream, _)) = pod_listener.accept() {
                let mut req = [0u8; 1024];
                let n = stream.read(&mut req).unwrap_or(0);
                let head = String::from_utf8_lossy(&req[..n]);
                if head.contains("GET /ep.mp3") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        ep_clone.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(&ep_clone);
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{rss}",
                        rss.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
                let _ = stream.flush();
            }
        }
    });

    // Start real headless `--serve` server: background scheduler MUST auto-start!
    let server = Server::start_with_env(&data, &[("SSL_CERT_FILE", &ca_str)]);
    server.handshake();

    let status = server.call("radio_podcast", json!({"action": "status"}));
    assert_eq!(status["https_supported"], json!(true));
    assert_eq!(
        status["scheduler"]["running"],
        json!(true),
        "headless server must auto-start unattended recording scheduler: {status}"
    );

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let radio_out = scratch.path().join("auto-radio");
    let pod_out = scratch.path().join("auto-pod");

    // Schedule both jobs 1 second in the future; NEVER call schedule_run!
    let added_radio = server.call(
        "radio_podcast",
        json!({
            "action": "schedule_add",
            "id": "auto-radio-https",
            "label": "Auto FM",
            "kind": "radio",
            "url": format!("https://localhost:{tls_port}/stream"),
            "output_dir": radio_out.display().to_string(),
            "start_epoch_secs": now + 1,
            "interval_minutes": 0,
        }),
    );
    assert_eq!(added_radio["scheduler_running"], json!(true));

    let _ = server.call(
        "radio_podcast",
        json!({
            "action": "schedule_add",
            "id": "auto-podcast-rec",
            "label": "Auto Pod",
            "kind": "podcast",
            "url": format!("http://127.0.0.1:{pod_port}/feed.xml"),
            "output_dir": pod_out.display().to_string(),
            "start_epoch_secs": now + 1,
            "interval_minutes": 60,
        }),
    );

    // Wait for unattended background execution (NO manual schedule_run!).
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut both_done = false;
    let mut final_list = Value::Null;
    while Instant::now() < deadline {
        let list = server.call("radio_podcast", json!({"action": "schedule_list"}));
        let arr = list["schedules"].as_array().cloned().unwrap_or_default();
        let r_done = arr
            .iter()
            .any(|s| s["id"] == "auto-radio-https" && s["run_count"] == 1);
        let p_done = arr
            .iter()
            .any(|s| s["id"] == "auto-podcast-rec" && s["run_count"] == 1);
        if r_done && p_done {
            both_done = true;
            final_list = list;
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    assert!(
        both_done,
        "scheduled jobs did not run unattended within timeout; last status: {}",
        server.call("radio_podcast", json!({"action": "schedule_list"}))
    );

    let scheds = final_list["schedules"].as_array().unwrap();
    let r_sched = scheds
        .iter()
        .find(|s| s["id"] == "auto-radio-https")
        .unwrap();
    assert_eq!(r_sched["last_status"], json!("completed"));
    assert_eq!(
        r_sched["enabled"],
        json!(false),
        "one-shot schedule disables after unattended completion"
    );

    let p_sched = scheds
        .iter()
        .find(|s| s["id"] == "auto-podcast-rec")
        .unwrap();
    assert_eq!(p_sched["last_status"], json!("completed"));
    assert_eq!(
        p_sched["enabled"],
        json!(true),
        "recurring schedule stays enabled"
    );
    assert!(p_sched["next_run_epoch_secs"].as_u64().unwrap() >= now + 3500);

    let sstat = server.call("radio_podcast", json!({"action": "scheduler_status"}));
    assert_eq!(sstat["scheduler"]["running"], json!(true));
    assert!(
        sstat["scheduler"]["unattended_runs_completed"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert!(sstat["scheduler"]["recent_runs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["trigger"] == "unattended" && r["status"] == "completed"));

    // Verify captured audio files actually exist on disk.
    let radio_files: Vec<_> = fs::read_dir(&radio_out)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        !radio_files.is_empty(),
        "unattended radio capture wrote MP3 track(s)"
    );
    let pod_ep = pod_out
        .join("Podcasts")
        .join("Auto Pod")
        .join("Auto Ep.mp3");
    assert_eq!(fs::read(&pod_ep).unwrap(), ep_bytes);

    // Exercise explicit stop & restart controls.
    let stopped = server.call("radio_podcast", json!({"action": "scheduler_stop"}));
    assert_eq!(stopped["scheduler"]["running"], json!(false));
    let restarted = server.call(
        "radio_podcast",
        json!({"action": "scheduler_start", "poll_interval_ms": 500}),
    );
    assert_eq!(restarted["scheduler"]["running"], json!(true));
    assert_eq!(restarted["scheduler"]["poll_interval_ms"], json!(500));

    let _ = radio_thread.join();
    let _ = pod_thread.join();
}

#[test]
fn p2_02_widget_modules_are_wired_into_production_cli_and_mcp() {
    let scratch = Scratch::new("widget-wiring");
    let data = scratch.data();

    // 1. codec_widgets wired live via CLI & MCP.
    let cli_cw = cli_ok(&data, &["--codec-widgets", "{}"]);
    assert_eq!(
        cli_cw["operation"],
        json!("codec_widgets"),
        "CLI --codec-widgets must return codec_widgets payload: {cli_cw}"
    );
    assert_eq!(
        cli_cw["state"]["widget.disc-library.encoder-telemetry"]["state"],
        json!("measured"),
        "CLI --codec-widgets must expose measured encoder telemetry: {cli_cw}"
    );
    assert!(
        cli_cw["encoder"]["measured_bitrate_kbps"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "CLI --codec-widgets must report measured bitrate: {cli_cw}"
    );
    let server = Server::start(&data);
    server.handshake();
    let mcp_cw = server.call("codec_widgets", json!({}));
    assert_eq!(
        mcp_cw["operation"],
        json!("codec_widgets"),
        "MCP codec_widgets response: {mcp_cw}"
    );
    assert_eq!(
        mcp_cw["state"]["widget.disc-library.encoder-telemetry"]["state"],
        json!("measured"),
        "MCP codec_widgets encoder telemetry state: {mcp_cw}"
    );

    // 2. audio_sub_widgets (SubtitlesChaptersSurface) wired live via --scene-chapters.
    let m2v = disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
        &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 10,
            aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        },
    );
    let clip_m2v = scratch.path().join("chap_src.m2v");
    fs::write(&clip_m2v, &m2v).unwrap();
    let chaps = cli_ok(
        &data,
        &[
            "--scene-chapters",
            &clip_m2v.display().to_string(),
            "--frames",
            "10",
        ],
    );
    assert_eq!(
        chaps["widget"]["widget"],
        json!("widget.disc-library.subtitles-chapters"),
        "--scene-chapters must populate audio_sub_widgets SubtitlesChaptersSurface view: {chaps}"
    );
    assert_eq!(chaps["widget"]["contract"], json!("disc-library.chapters"));
}

// ---------------------------------------------------------------------------
// Audit blocker E2E tests (P1-01..P1-06, P2-01, P2-02)
// ---------------------------------------------------------------------------

fn mp4_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    out
}

fn mp4_full_box(kind: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut full = Vec::with_capacity(4 + body.len());
    full.push(version);
    full.push(((flags >> 16) & 0xFF) as u8);
    full.push(((flags >> 8) & 0xFF) as u8);
    full.push((flags & 0xFF) as u8);
    full.extend_from_slice(body);
    mp4_box(kind, &full)
}

/// Build a real standards-compliant ISO-BMFF MP4 video track with explicit `stts`
/// sample durations and optional `ctts` (v0 unsigned or v1 signed) composition offsets.
fn build_h264_mp4_with_ctts(
    width: u16,
    height: u16,
    timescale: u32,
    avcc: &[u8],
    samples: &[Vec<u8>],
    durations: &[u32],
    ctts_offsets: Option<(u8, &[i32])>,
) -> Vec<u8> {
    assert_eq!(samples.len(), durations.len());
    let total_dur: u32 = durations.iter().copied().sum();
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isomavc1mp41");

    let mut mdat_body = Vec::new();
    let mut sample_rel_offsets = Vec::with_capacity(samples.len());
    for s in samples {
        sample_rel_offsets.push(mdat_body.len() as u32);
        mdat_body.extend_from_slice(s);
    }

    let build_moov = |mdat_data_offset: u32| -> Vec<u8> {
        let mut mvhd = Vec::new();
        mvhd.extend_from_slice(&0u32.to_be_bytes()); // creation
        mvhd.extend_from_slice(&0u32.to_be_bytes()); // mod
        mvhd.extend_from_slice(&timescale.to_be_bytes());
        mvhd.extend_from_slice(&total_dur.to_be_bytes());
        mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
        mvhd.extend_from_slice(&0x0100u16.to_be_bytes()); // volume
        mvhd.extend_from_slice(&[0u8; 10]);
        for &m in &[0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
            mvhd.extend_from_slice(&m.to_be_bytes());
        }
        mvhd.extend_from_slice(&[0u8; 24]);
        mvhd.extend_from_slice(&2u32.to_be_bytes()); // next_track_id
        let mvhd_box = mp4_full_box(b"mvhd", 0, 0, &mvhd);

        let mut tkhd = Vec::new();
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&1u32.to_be_bytes()); // track_id
        tkhd.extend_from_slice(&0u32.to_be_bytes());
        tkhd.extend_from_slice(&total_dur.to_be_bytes());
        tkhd.extend_from_slice(&[0u8; 8]);
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        tkhd.extend_from_slice(&0u16.to_be_bytes());
        for &m in &[0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
            tkhd.extend_from_slice(&m.to_be_bytes());
        }
        tkhd.extend_from_slice(&((u32::from(width)) << 16).to_be_bytes());
        tkhd.extend_from_slice(&((u32::from(height)) << 16).to_be_bytes());
        let tkhd_box = mp4_full_box(b"tkhd", 0, 3, &tkhd);

        let mut mdhd = Vec::new();
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        mdhd.extend_from_slice(&0u32.to_be_bytes());
        mdhd.extend_from_slice(&timescale.to_be_bytes());
        mdhd.extend_from_slice(&total_dur.to_be_bytes());
        mdhd.extend_from_slice(&0x55C4u16.to_be_bytes()); // und
        mdhd.extend_from_slice(&0u16.to_be_bytes());
        let mdhd_box = mp4_full_box(b"mdhd", 0, 0, &mdhd);

        let mut hdlr = Vec::new();
        hdlr.extend_from_slice(&0u32.to_be_bytes());
        hdlr.extend_from_slice(b"vide");
        hdlr.extend_from_slice(&[0u8; 12]);
        hdlr.extend_from_slice(b"VideoHandler\0");
        let hdlr_box = mp4_full_box(b"hdlr", 0, 0, &hdlr);

        let vmhd_box = mp4_full_box(b"vmhd", 0, 1, &[0u8; 8]);
        let url_box = mp4_full_box(b"url ", 0, 1, &[]);
        let mut dref_body = 1u32.to_be_bytes().to_vec();
        dref_body.extend_from_slice(&url_box);
        let dinf_box = mp4_box(b"dinf", &mp4_full_box(b"dref", 0, 0, &dref_body));

        let mut avc1 = Vec::new();
        avc1.extend_from_slice(&[0u8; 6]);
        avc1.extend_from_slice(&1u16.to_be_bytes());
        avc1.extend_from_slice(&[0u8; 16]);
        avc1.extend_from_slice(&width.to_be_bytes());
        avc1.extend_from_slice(&height.to_be_bytes());
        avc1.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1.extend_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1.extend_from_slice(&0u32.to_be_bytes());
        avc1.extend_from_slice(&1u16.to_be_bytes());
        avc1.extend_from_slice(&[0u8; 32]);
        avc1.extend_from_slice(&0x0018u16.to_be_bytes());
        avc1.extend_from_slice(&(-1i16).to_be_bytes());
        avc1.extend_from_slice(&mp4_box(b"avcC", avcc));
        let mut stsd_body = 1u32.to_be_bytes().to_vec();
        stsd_body.extend_from_slice(&mp4_box(b"avc1", &avc1));
        let stsd_box = mp4_full_box(b"stsd", 0, 0, &stsd_body);

        let mut stts_body = (durations.len() as u32).to_be_bytes().to_vec();
        for &d in durations {
            stts_body.extend_from_slice(&1u32.to_be_bytes());
            stts_body.extend_from_slice(&d.to_be_bytes());
        }
        let stts_box = mp4_full_box(b"stts", 0, 0, &stts_body);

        let ctts_box = ctts_offsets.map(|(ver, offs)| {
            let mut body = (offs.len() as u32).to_be_bytes().to_vec();
            for &o in offs {
                body.extend_from_slice(&1u32.to_be_bytes());
                if ver == 0 {
                    body.extend_from_slice(&(o as u32).to_be_bytes());
                } else {
                    body.extend_from_slice(&o.to_be_bytes());
                }
            }
            mp4_full_box(b"ctts", ver, 0, &body)
        });

        let mut stsc_body = 1u32.to_be_bytes().to_vec();
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        let stsc_box = mp4_full_box(b"stsc", 0, 0, &stsc_body);

        let mut stsz_body = 0u32.to_be_bytes().to_vec();
        stsz_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        for s in samples {
            stsz_body.extend_from_slice(&(s.len() as u32).to_be_bytes());
        }
        let stsz_box = mp4_full_box(b"stsz", 0, 0, &stsz_body);

        let mut stco_body = 1u32.to_be_bytes().to_vec();
        stco_body.extend_from_slice(&mdat_data_offset.to_be_bytes());
        let stco_box = mp4_full_box(b"stco", 0, 0, &stco_body);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd_box);
        stbl_body.extend_from_slice(&stts_box);
        if let Some(ctts) = ctts_box {
            stbl_body.extend_from_slice(&ctts);
        }
        stbl_body.extend_from_slice(&stsc_box);
        stbl_body.extend_from_slice(&stsz_box);
        stbl_body.extend_from_slice(&stco_box);
        let stbl_box = mp4_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd_box);
        minf_body.extend_from_slice(&dinf_box);
        minf_body.extend_from_slice(&stbl_box);
        let minf_box = mp4_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd_box);
        mdia_body.extend_from_slice(&hdlr_box);
        mdia_body.extend_from_slice(&minf_box);
        let mdia_box = mp4_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd_box);
        trak_body.extend_from_slice(&mdia_box);
        let trak_box = mp4_box(b"trak", &trak_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd_box);
        moov_body.extend_from_slice(&trak_box);
        mp4_box(b"moov", &moov_body)
    };

    let probe_moov = build_moov(0);
    let mdat_data_offset = (ftyp.len() + probe_moov.len() + 8) as u32;
    let final_moov = build_moov(mdat_data_offset);
    let mdat = mp4_box(b"mdat", &mdat_body);
    let mut out = Vec::with_capacity(ftyp.len() + final_moov.len() + mdat.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&final_moov);
    out.extend_from_slice(&mdat);
    out
}

#[test]
fn audit_p1_01_mp4_ctts_reordering_and_sub_ms_timing_e2e() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
        types::MemoryPolicy,
    };

    let scratch = Scratch::new("mp4-ctts-subms");
    let data = scratch.data();
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (w, h) = (128usize, 96usize);
    let mut enc_cfg = H264EncoderConfig::new(w, h, 30, 2_000);
    enc_cfg.rate_control = RateControlMode::Cqp { qp: 14 };
    enc_cfg.keyframe_interval = 1;
    let mut enc = RealH264Encoder::with_config(enc_cfg);
    let avcc = enc.avcc_record();
    let uv = vec![128u8; (w / 2) * (h / 2)];

    // Encode 4 visually distinct solid-luma frames [40, 100, 160, 220], then pack them
    // into an ISO-BMFF MP4 in B-frame decode order [0, 3, 1, 2] with exact 29.97 fps
    // 90 kHz stts delta (3003 ticks = 33.3666... ms) and signed v1 ctts offsets:
    //   decode 0 (luma  40): dts=0,    ctts=0     -> pts=0
    //   decode 1 (luma 220): dts=3003, ctts=+6006 -> pts=9009
    //   decode 2 (luma 100): dts=6006, ctts=-3003 -> pts=3003
    //   decode 3 (luma 160): dts=9009, ctts=-3003 -> pts=6006
    let decode_lumas = [40u8, 220, 100, 160];
    let mut samples = Vec::new();
    for (idx, &luma) in decode_lumas.iter().enumerate() {
        let y = vec![luma; w * h];
        let (cf, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, idx as u64 * 33_367, true);
        samples.push(cf.avcc_sample);
    }
    let durations = [3003u32; 4];
    let ctts_offs = [0i32, 6006, -3003, -3003];
    let src_mp4 = scratch.path().join("reordered_ntsc_ctts.mp4");
    fs::write(
        &src_mp4,
        build_h264_mp4_with_ctts(
            w as u16,
            h as u16,
            90_000,
            &avcc,
            &samples,
            &durations,
            Some((1, &ctts_offs)),
        ),
    )
    .unwrap();

    // 1. Remux preserves exact ctts offsets, 90 kHz stts deltas, and does NOT falsely classify as VFR!
    let remux_mp4 = scratch.path().join("remuxed_ctts.mp4");
    let remux_res = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": src_mp4.display().to_string(),
            "output": remux_mp4.display().to_string(),
            "cfr": true
        }),
    );
    assert_eq!(
        remux_res["source_vfr"],
        json!(false),
        "29.97 fps ctts stream must not be flagged VFR: {remux_res}"
    );
    let remux_bytes = fs::read(&remux_mp4).unwrap();
    assert!(
        !find_iso_boxes(&remux_bytes, b"ctts").is_empty(),
        "remuxed MP4 must preserve ISO-BMFF ctts box"
    );
    let remux_tracks = disc_library::media_pipeline::mp4::read_tracks(&remux_mp4).unwrap();
    let rvt = remux_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(rvt.timescale, 90_000);
    assert_eq!(rvt.sample_durations, vec![3003u32; 4]);
    assert_eq!(rvt.composition_offsets, vec![0i64, 6006, -3003, -3003]);

    // 2. Convert with cfr=true reorders frames into exact presentation order [40, 100, 160, 220]!
    let conv_mp4 = scratch.path().join("converted_presentation_order.mp4");
    let conv_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": src_mp4.display().to_string(),
            "output": conv_mp4.display().to_string(),
            "video_codec": "h264",
            "cfr": true,
            "target_fps": "30000/1001"
        }),
    );
    assert_eq!(conv_res["frames_out"], json!(4), "{conv_res}");
    let conv_bytes = fs::read(&conv_mp4).unwrap();
    let conv_tracks = disc_library::media_pipeline::mp4::read_tracks(&conv_mp4).unwrap();
    let cvt = conv_tracks.iter().find(|t| t.is_video()).unwrap();
    let mut dec = BaselineH264Decoder::from_avcc(&cvt.avcc_record).expect("valid avcC");
    let mut got_lumas = Vec::new();
    for (&off, &sz) in cvt.offsets.iter().zip(cvt.sizes.iter()) {
        let pic = dec
            .decode_avcc_sample(&conv_bytes[off as usize..off as usize + sz as usize])
            .expect("decode converted frame");
        let mean = pic.y.iter().map(|&p| u64::from(p)).sum::<u64>() / (pic.y.len() as u64);
        got_lumas.push(mean as i64);
    }
    for (idx, (&got, &exp)) in got_lumas
        .iter()
        .zip([40i64, 100, 160, 220].iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() <= 14,
            "presentation-order frame {idx} mismatch: got {got}, expected ~{exp} (all={got_lumas:?})"
        );
    }

    // 3. Sub-ms VFR MP4 converted with cfr=false preserves sub-millisecond 90 kHz stts ticks!
    // (3003 = 33.367ms, 4504 = 50.044ms, 1501 = 16.678ms, 3003 = 33.367ms — none are integer ms multiples of 90!)
    let vfr_subms_mp4 = scratch.path().join("vfr_subms_src.mp4");
    fs::write(
        &vfr_subms_mp4,
        build_h264_mp4_with_ctts(
            w as u16,
            h as u16,
            90_000,
            &avcc,
            &samples,
            &[3003, 4504, 1501, 3003],
            None,
        ),
    )
    .unwrap();
    let vfr_out = scratch.path().join("vfr_subms_out.mp4");
    let vfr_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_subms_mp4.display().to_string(),
            "output": vfr_out.display().to_string(),
            "video_codec": "h264",
            "cfr": false
        }),
    );
    assert_eq!(vfr_res["source_vfr"], json!(true), "{vfr_res}");
    let vfr_tracks = disc_library::media_pipeline::mp4::read_tracks(&vfr_out).unwrap();
    let vvt = vfr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vvt.timescale, 90_000);
    assert_eq!(
        vvt.sample_durations[0..3],
        [3003, 4504, 1501],
        "sub-millisecond 90 kHz deltas must be preserved without integer-ms rounding"
    );
}

#[test]
fn audit_p1_02_corrupt_design_dir_does_not_block_production_cli_or_codec_ops() {
    let scratch = Scratch::new("no-closure-gates");
    let data = scratch.data();
    let bad_cwd = scratch.path().join("corrupt_cwd");
    let bad_widgets = bad_cwd.join("design").join("widgets");
    fs::create_dir_all(&bad_widgets).unwrap();
    // Place deliberately broken widget declarations in cwd/design/widgets.
    for name in [
        "widget.disc-library.hdr-color.dzv3",
        "widget.disc-library.encoder-telemetry.dzv3",
        "widget.disc-library.capture-studio.dzv3",
        "widget.disc-library.drive-health.dzv3",
    ] {
        fs::write(bad_widgets.join(name), "{ broken declaration json").unwrap();
    }

    for args in [
        vec!["--codec-widgets", "{}"],
        vec!["--settings-get", "capture.mode"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&bad_cwd)
            .env("DISC_LIBRARY_DATA", &data)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args(&args)
            .output()
            .expect("spawn disc-library");
        assert!(
            out.status.success(),
            "ordinary CLI {:?} must NOT be blocked by corrupt design/: stderr={}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn audit_p1_03_pure_tls_verifies_ca_transfers_https_and_rejects_untrusted() {
    let scratch = Scratch::new("pure-tls");
    let expected_body = b"PURE-RUST-TLS-ICY-PAYLOAD-OK";
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        expected_body.len()
    );
    let mut full_resp = resp.into_bytes();
    full_resp.extend_from_slice(expected_body);

    let identity = tls12_loopback::TlsCertIdentity::generate_localhost();
    let other_ca = tls12_loopback::TlsCertIdentity::generate_localhost();
    let ca_pem = scratch.path().join("pure-tls-ca.pem");
    let wrong_ca_pem = scratch.path().join("wrong-ca.pem");
    fs::write(&ca_pem, &identity.cert_pem).unwrap();
    fs::write(&wrong_ca_pem, &other_ca.cert_pem).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv_id = identity;
    let srv_resp = full_resp;
    let srv_thread = std::thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((stream, _)) = listener.accept() {
                let r = srv_resp.clone();
                let _ = tls12_loopback::serve_https_once(stream, &srv_id, move |_req| r.clone());
            }
        }
    });

    // 1. Certificate signed by an untrusted CA MUST be rejected with trust failure.
    let prev = std::env::var_os("SSL_CERT_FILE");
    std::env::set_var("SSL_CERT_FILE", &wrong_ca_pem);
    let untrusted = disc_os_ffi::pure_tls::PureTlsStream::connect(
        "127.0.0.1",
        port,
        Duration::from_secs(15),
        false,
    );
    assert!(
        untrusted
            .as_ref()
            .err()
            .is_some_and(|e| e.to_ascii_lowercase().contains("trusted")),
        "pure_tls must reject untrusted certificates with trust error, got: {:?}",
        untrusted.err()
    );

    // 2. Trusted CA via SSL_CERT_FILE succeeds and transfers encrypted payload cleanly.
    std::env::set_var("SSL_CERT_FILE", &ca_pem);
    let mut stream = disc_os_ffi::pure_tls::PureTlsStream::connect(
        "127.0.0.1",
        port,
        Duration::from_secs(15),
        false,
    )
    .expect("pure_tls handshake with trusted CA succeeds");
    stream
        .write_all(b"GET /stream HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .expect("write HTTP request over pure TLS");
    let mut got = Vec::new();
    let _ = stream.read_to_end(&mut got);
    assert!(
        got.ends_with(expected_body),
        "pure_tls received unexpected response: {:?}",
        String::from_utf8_lossy(&got)
    );

    if let Some(old) = prev {
        std::env::set_var("SSL_CERT_FILE", old);
    } else {
        std::env::remove_var("SSL_CERT_FILE");
    }
    let _ = srv_thread.join();
}

#[test]
fn audit_p1_04_bounded_radio_concurrency_and_schedule_admission_cap_e2e() {
    let scratch = Scratch::new("bounded-radio");
    let data = scratch.data();

    let status = cli_ok(&data, &["--radio-podcast", r#"{"action":"status"}"#]);
    let max_workers = status["max_workers"].as_u64().unwrap_or(0);
    let schedule_limit = status["schedule_limit"].as_u64().unwrap_or(0);
    assert!(
        max_workers >= 1,
        "radio max_workers must be reported and >= 1: {status}"
    );
    assert!(
        schedule_limit >= 1,
        "Standard mode must expose a finite schedule admission limit: {status}"
    );
    assert_eq!(
        status["resource_mode"]
            .as_str()
            .map(|s| s.to_ascii_lowercase()),
        Some("standard".to_owned()),
        "{status}"
    );

    // Spawn 4 local radio stations and capture them in parallel via bounded worker pool.
    let mut threads = Vec::new();
    let mut stations = Vec::new();
    for idx in 0..4u32 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = s.read(&mut req);
                let mp3 = vec![0xFFu8, 0xFB, 0x90, 0x64, (idx as u8) + 1, 0x22, 0x33, 0x44];
                let hdr = format!(
                    "ICY 200 OK\r\nicy-name: Bounded Station {idx}\r\nicy-genre: Ambient\r\nContent-Type: audio/mpeg\r\n\r\n"
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&mp3);
                let _ = s.flush();
            }
        });
        threads.push(handle);
        stations.push(json!({
            "url": format!("http://127.0.0.1:{port}/live"),
            "name": format!("Bounded Station {idx}")
        }));
    }
    let par_dir = scratch.path().join("bounded-par");
    let res = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_parallel",
                "stations": stations,
                "output_dir": par_dir.display().to_string(),
                "max_bytes": 16_384,
                "timeout_ms": 5_000
            })
            .to_string(),
        ],
    );
    assert_eq!(res["stations_captured"], json!(4), "{res}");
    assert!(
        res["workers_used"].as_u64().unwrap_or(999) <= res["worker_limit"].as_u64().unwrap_or(0),
        "workers_used must never exceed worker_limit bound: {res}"
    );
    for t in threads {
        let _ = t.join();
    }
}

#[test]
fn audit_p1_05_p2_01_standard_mode_and_crf_distinct_from_cqp_e2e() {
    let scratch = Scratch::new("standard-crf");
    let data = scratch.data();

    // 1. Default product mode is Standard Mode ("standard").
    let mode = cli_ok(&data, &["--settings-get", "capture.mode"]);
    assert_eq!(
        mode["value"],
        json!("standard"),
        "default mode must be standard: {mode}"
    );

    // 2. Professional encoder rate control (including CRF distinct from CQP) is accessible in Standard Mode.
    let set_crf = cli_ok(&data, &["--settings-set", "output.rate_control=crf"]);
    assert_eq!(set_crf["value"], json!("crf"));
    let enc_crf = cli_ok(&data, &["--settings-set", "enc.rate_control=crf"]);
    assert_eq!(enc_crf["value"], json!("crf"));
    let got_rc = cli_ok(&data, &["--settings-get", "output.rate_control"]);
    assert_eq!(
        got_rc["value"],
        json!("crf"),
        "output.rate_control=crf must not collapse to cqp"
    );

    // 3. Switch to Professional and migrate legacy "basic" cleanly back to "standard".
    let pro = cli_ok(&data, &["--settings-set", "capture.mode=professional"]);
    assert_eq!(pro["value"], json!("professional"));
    let migrated = cli_ok(&data, &["--settings-set", "capture.mode=basic"]);
    assert_eq!(migrated["value"], json!("standard"));
}

#[test]
fn audit_p1_06_radio_station_catalog_search_browse_import_probe_and_capture_e2e() {
    let scratch = Scratch::new("radio-catalog");
    let data = scratch.data();

    // 1. Built-in taxonomy & search work offline out of the box.
    let genres = cli_ok(
        &data,
        &["--radio-podcast", r#"{"action":"catalog_genres"}"#],
    );
    assert!(
        genres["total_stations"].as_u64().unwrap_or(0) >= 30,
        "built-in station catalog must ship curated stations: {genres}"
    );
    let search = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({"action": "catalog_search", "genre": "Jazz", "min_bitrate_kbps": 128})
                .to_string(),
        ],
    );
    assert!(
        search["returned"].as_u64().unwrap_or(0) >= 1,
        "catalog_search for Jazz >= 128 kbps must return matches: {search}"
    );

    // 2. Serve a local ICY station + M3U directory, import, probe, and capture by station_id!
    let radio_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let radio_port = radio_listener.local_addr().unwrap().port();
    let radio_thread = std::thread::spawn(move || {
        for _ in 0..2 {
            if let Ok((mut s, _)) = radio_listener.accept() {
                let mut req = [0u8; 1024];
                let _ = s.read(&mut req);
                let hdr = "ICY 200 OK\r\nicy-name: Catalog Live FM\r\nicy-genre: Electronic\r\nicy-br: 192\r\nicy-metaint: 16\r\nContent-Type: audio/mpeg\r\n\r\n";
                let _ = s.write_all(hdr.as_bytes());
                let audio = [
                    0xFFu8, 0xFB, 0x90, 0x64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                ];
                let _ = s.write_all(&audio);
                let meta = b"StreamTitle='Nova - Catalog Signal';";
                let blocks = (meta.len() + 15) / 16;
                let mut padded = vec![0u8; blocks * 16];
                padded[..meta.len()].copy_from_slice(meta);
                let _ = s.write_all(&[blocks as u8]);
                let _ = s.write_all(&padded);
                let _ = s.write_all(&audio);
                let _ = s.flush();
            }
        }
    });

    let m3u_body =
        format!("#EXTM3U\r\n#EXTINF:-1,Catalog Live FM\r\nhttp://127.0.0.1:{radio_port}/live\r\n");
    let m3u_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let m3u_port = m3u_listener.local_addr().unwrap().port();
    let m3u_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = m3u_listener.accept() {
            let mut req = [0u8; 1024];
            let _ = s.read(&mut req);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: audio/x-mpegurl\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                m3u_body.len(),
                m3u_body
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.flush();
        }
    });

    let imp = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "catalog_import",
                "url": format!("http://127.0.0.1:{m3u_port}/stations.m3u")
            })
            .to_string(),
        ],
    );
    assert_eq!(imp["imported"], json!(1), "{imp}");
    let station_id = imp["stations"][0]["id"].as_str().unwrap().to_owned();

    let probed = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({"action": "catalog_probe", "station_id": station_id}).to_string(),
        ],
    );
    assert_eq!(probed["probe"]["reachable"], json!(true), "{probed}");
    assert_eq!(probed["probe"]["station"], json!("Catalog Live FM"));
    assert_eq!(probed["probe"]["bitrate_kbps"], json!(192));
    assert_eq!(
        probed["probe"]["current_title"],
        json!("Nova - Catalog Signal")
    );

    let out_dir = scratch.path().join("catalog-cap");
    let cap = cli_ok(
        &data,
        &[
            "--radio-podcast",
            &json!({
                "action": "capture_station",
                "station_id": station_id,
                "output_dir": out_dir.display().to_string(),
                "max_bytes": 16_384,
                "max_tracks": 1
            })
            .to_string(),
        ],
    );
    assert!(
        cap["report"]["tracks"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0)
            >= 1,
        "{cap}"
    );
    let _ = m3u_thread.join();
    let _ = radio_thread.join();
}

#[test]
fn audit_p1_06_studio_browser_game_image_text_sources_mcp_e2e() {
    let scratch = Scratch::new("studio-sources-mcp");
    let data = scratch.data();

    // Create a valid 8x8 24-bit BMP image file on disk for the Image source.
    let img_path = scratch.path().join("badge.bmp");
    let (w, h) = (8u32, 8u32);
    let row_bytes = w * 3;
    let img_bytes = row_bytes * h;
    let mut bmp = Vec::with_capacity(54 + img_bytes as usize);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&(54 + img_bytes).to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&(w as i32).to_le_bytes());
    bmp.extend_from_slice(&(h as i32).to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&img_bytes.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 16]);
    for _ in 0..(w * h) {
        bmp.extend_from_slice(&[20, 200, 240]); // BGR
    }
    fs::write(&img_path, &bmp).unwrap();

    let server = Server::start(&data);
    server.handshake();

    let g = server.call(
        "source_switch",
        json!({"kind": "game_capture", "id": "game_capture:any_fullscreen", "layer": "game"}),
    );
    assert_eq!(
        g["layers"].as_array().unwrap().last().unwrap()["kind"],
        json!("game_capture"),
        "{g}"
    );

    let i = server.call(
        "source_switch",
        json!({"kind": "image", "id": img_path.display().to_string(), "layer": "badge"}),
    );
    assert_eq!(
        i["layers"].as_array().unwrap().last().unwrap()["kind"],
        json!("image"),
        "{i}"
    );

    let t = server.call(
        "source_switch",
        json!({"kind": "text", "id": "text:ON AIR", "layer": "banner"}),
    );
    assert_eq!(
        t["layers"].as_array().unwrap().last().unwrap()["kind"],
        json!("text"),
        "{t}"
    );

    let b = server.call(
        "source_switch",
        json!({"kind": "browser", "id": "html:<div style=\"background:#224488\">Alert</div>", "layer": "overlay"}),
    );
    assert_eq!(
        b["layers"].as_array().unwrap().last().unwrap()["kind"],
        json!("browser"),
        "{b}"
    );

    let status = server.call("studio_status", json!({}));
    assert!(
        status["scene"]["scenes"][0]["layers"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0)
            >= 4,
        "studio_status should reflect all 4 added source layers: {status}"
    );
}

#[test]
fn repair_mkv_demux_flv_bframe_ctts_and_ts_multiframe_h264_e2e() {
    use disc_library::media_pipeline::{
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::read_tracks,
    };
    let scratch = Scratch::new("repair-e2e");
    let data = scratch.data();
    let (dv, _, _) = write_fixtures(&scratch);

    // 1. Matroska (.mkv) full round-trip via shipping CLI: DV -> H.264 MKV -> demux + remux MP4.
    let mkv_path = scratch.path().join("clip.mkv");
    let mkv_enc = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": dv.display().to_string(),
            "output": mkv_path.display().to_string(),
            "video_codec": "h264",
        }),
    );
    assert_eq!(mkv_enc["container"], json!("mkv"));
    assert_eq!(mkv_enc["video_packets"], json!(2));

    let mkv_demux_dir = scratch.path().join("mkv-demux");
    let mkv_demux = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": mkv_path.display().to_string(),
            "output_dir": mkv_demux_dir.display().to_string(),
        }),
    );
    assert_eq!(mkv_demux["family"], json!("mkv"));
    assert_eq!(mkv_demux["video_packets"], json!(2));

    let mkv_remux_mp4 = scratch.path().join("from-mkv.mp4");
    let mkv_remux = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": mkv_path.display().to_string(),
            "output": mkv_remux_mp4.display().to_string(),
        }),
    );
    assert_eq!(mkv_remux["video_packets"], json!(2));
    let remux_tracks = read_tracks(&mkv_remux_mp4).expect("read MKV->MP4 tracks");
    assert!(remux_tracks.iter().any(|t| t.is_video()
        && t.codec == "avc1"
        && !t.avcc_record.is_empty()
        && t.sizes.len() == 2));

    // 2. Standard AMF0 0x02+0x03 FLV with 48 kHz mono AAC AudioSpecificConfig and B-frame CTO -> MP4.
    let avcc = RealH264Encoder::new(160, 96, 25, 1000).avcc_record();
    let mut amf = vec![0x02];
    amf.extend_from_slice(&10u16.to_be_bytes());
    amf.extend_from_slice(b"onMetaData");
    amf.push(0x03);
    for (k, v) in [("duration", 0.16f64), ("framerate", 25.0)] {
        amf.extend_from_slice(&(k.len() as u16).to_be_bytes());
        amf.extend_from_slice(k.as_bytes());
        amf.push(0x00);
        amf.extend_from_slice(&v.to_be_bytes());
    }
    amf.extend_from_slice(&[0x00, 0x00, 0x09]);
    let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq.extend_from_slice(&avcc);
    let mk_nalu = |key: bool, cto_ms: i32| -> Vec<u8> {
        let c = (cto_ms as u32) & 0x00FF_FFFF;
        vec![
            if key { 0x17 } else { 0x27 },
            0x01,
            ((c >> 16) & 0xFF) as u8,
            ((c >> 8) & 0xFF) as u8,
            (c & 0xFF) as u8,
            0x00,
            0x00,
            0x00,
            0x02,
            0x65,
            0x88,
        ]
    };
    let mut flv_bytes = flv_header();
    flv_bytes.extend_from_slice(&flv_tag(18, 0, &amf));
    flv_bytes.extend_from_slice(&flv_tag(9, 0, &seq));
    flv_bytes.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x11, 0x88])); // 48 kHz mono AAC
    flv_bytes.extend_from_slice(&flv_tag(9, 0, &mk_nalu(true, 0)));
    flv_bytes.extend_from_slice(&flv_tag(9, 40, &mk_nalu(false, 80)));
    flv_bytes.extend_from_slice(&flv_tag(9, 80, &mk_nalu(false, -40)));
    flv_bytes.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24]));
    let flv_path = scratch.path().join("std_bframes.flv");
    fs::write(&flv_path, &flv_bytes).unwrap();

    let flv_probe = intake_cli(
        &data,
        json!({"action": "probe", "source": flv_path.display().to_string()}),
    );
    assert_eq!(flv_probe["video"]["width"], json!(160));
    assert_eq!(flv_probe["video"]["height"], json!(96));
    assert_eq!(flv_probe["audio"][0]["sample_rate"], json!(48_000));
    assert_eq!(flv_probe["audio"][0]["channels"], json!(1));

    let flv_mp4 = scratch.path().join("std_bframes.mp4");
    let _flv_remux = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": flv_path.display().to_string(),
            "output": flv_mp4.display().to_string(),
        }),
    );
    let flv_tracks = read_tracks(&flv_mp4).expect("read FLV->MP4 tracks");
    let fv = flv_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("FLV video track");
    assert_eq!(fv.sample_durations, vec![3600, 3600, 3600]);
    assert_eq!(fv.composition_offsets, vec![0, 7200, -3600]);
    let fa = flv_tracks
        .iter()
        .find(|t| &t.handler == b"soun")
        .expect("FLV audio track");
    assert_eq!(fa.timescale, 48_000);

    // 3. MPEG-TS containing a 3-frame H.264 Annex-B elementary stream -> convert MP4 decodes ALL 3 frames.
    let (w, h) = (64usize, 48usize);
    let mut cfg = H264EncoderConfig::new(w, h, 25, 1000);
    cfg.rate_control = RateControlMode::Cqp { qp: 22 };
    cfg.keyframe_interval = 1;
    let mut enc = RealH264Encoder::with_config(cfg);
    let topo = disc_library::media_pipeline::active_topology(false);
    let mut annexb = Vec::new();
    let avcc_rec = enc.avcc_record();
    // Emit SPS and PPS from avcC as Annex-B NAL units.
    let sps_len = u16::from_be_bytes([avcc_rec[6], avcc_rec[7]]) as usize;
    annexb.extend_from_slice(&[0, 0, 0, 1]);
    annexb.extend_from_slice(&avcc_rec[8..8 + sps_len]);
    let pps_off = 8 + sps_len + 1;
    let pps_len = u16::from_be_bytes([avcc_rec[pps_off], avcc_rec[pps_off + 1]]) as usize;
    annexb.extend_from_slice(&[0, 0, 0, 1]);
    annexb.extend_from_slice(&avcc_rec[pps_off + 2..pps_off + 2 + pps_len]);
    for i in 0..3u8 {
        let y = vec![40u8 + i * 40; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, u64::from(i) * 40_000, true);
        let mut p = 0usize;
        while p + 4 <= cf.avcc_sample.len() {
            let nlen = u32::from_be_bytes([
                cf.avcc_sample[p],
                cf.avcc_sample[p + 1],
                cf.avcc_sample[p + 2],
                cf.avcc_sample[p + 3],
            ]) as usize;
            p += 4;
            annexb.extend_from_slice(&[0, 0, 0, 1]);
            annexb.extend_from_slice(&cf.avcc_sample[p..p + nlen]);
            p += nlen;
        }
    }
    let mut ts_bytes = Vec::new();
    let pat = [
        0u8, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0,
    ];
    // Stream type 0x1B = H.264/AVC on PID 0x0101.
    let pmt = [
        0u8, 2, 0xb0, 18, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0, 0, 0, 0,
    ];
    let push_ts = |out: &mut Vec<u8>, pid: u16, pusi: bool, cc: &mut u8, payload: &[u8]| {
        let mut pkt = [0xFFu8; 188];
        let adapt_len = 184 - payload.len();
        pkt[0] = 0x47;
        pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = pid as u8;
        if adapt_len == 0 {
            pkt[3] = 0x10 | (*cc & 0x0F);
            pkt[4..].copy_from_slice(payload);
        } else {
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = (adapt_len - 1) as u8;
            if adapt_len >= 2 {
                pkt[5] = 0x00;
            }
            pkt[4 + adapt_len..].copy_from_slice(payload);
        }
        *cc = (*cc + 1) & 0x0F;
        out.extend_from_slice(&pkt);
    };
    let (mut cc_pat, mut cc_pmt, mut cc_vid) = (0u8, 0u8, 0u8);
    push_ts(&mut ts_bytes, 0, true, &mut cc_pat, &pat);
    push_ts(&mut ts_bytes, 256, true, &mut cc_pmt, &pmt);
    let mut pes = vec![0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x00, 0x00];
    pes.extend_from_slice(&annexb);
    for (idx, chunk) in pes.chunks(184).enumerate() {
        push_ts(&mut ts_bytes, 257, idx == 0, &mut cc_vid, chunk);
    }
    let ts_path = scratch.path().join("h264_multi.ts");
    fs::write(&ts_path, &ts_bytes).unwrap();
    let ts_mp4 = scratch.path().join("h264_multi.mp4");
    let ts_conv = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": ts_path.display().to_string(),
            "output": ts_mp4.display().to_string(),
            "video_codec": "h264",
        }),
    );
    assert_eq!(ts_conv["transcoded"], json!(true));
    assert_eq!(
        ts_conv["video_packets"],
        json!(3),
        "TS H.264 Annex-B transcode must decode all 3 frames, not just frame 0: {ts_conv}"
    );
}

#[test]
fn bar_audit_88_flv1_conversion_mp4_mov_mkv_webm_and_remux_safety_e2e() {
    use disc_library::media_pipeline::flv1::{encode_flv1_inter_frame, encode_flv1_intra_frame};
    use disc_library::media_pipeline::h264::BaselineH264Decoder;
    use disc_library::media_pipeline::metadata::verify_clean_metadata;
    use disc_library::media_pipeline::mkv;
    use disc_library::media_pipeline::mp4::read_tracks;

    let scratch = Scratch::new("bar88-flv1");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    seed_settings(&data);

    // Build a real Sorenson Spark (FLV1, codec ID 2, version 1) 64x48 stream with
    // NO onMetaData dimensions so width/height MUST come from the FLV1 picture header!
    let (w, h) = (64usize, 48usize);
    let mut y = vec![0u8; w * h];
    for row in 0..h {
        for col in 0..w {
            y[row * w + col] = if col < 32 { 64 } else { 192 };
        }
    }
    let u = vec![96u8; (w / 2) * (h / 2)];
    let v = vec![160u8; (w / 2) * (h / 2)];

    let f0 = encode_flv1_intra_frame(w, h, &y, &u, &v, 1, 0, 8);
    let f1 = encode_flv1_inter_frame(w, h, 1, 1, 8, 0, 0, 4); // P-frame with TCOEF escape residual
    let f2 = encode_flv1_inter_frame(w, h, 1, 2, 8, 0, 0, 0); // Skipped P-frame

    let mut flv = flv_header();
    for (idx, (key, payload)) in [(true, &f0), (false, &f1), (false, &f2)].iter().enumerate() {
        let mut tag = Vec::with_capacity(1 + payload.len());
        tag.push(if *key { 0x12 } else { 0x22 }); // FLV1 (codec ID 2)
        tag.extend_from_slice(payload);
        flv.extend_from_slice(&flv_tag(9, (idx as u32) * 40, &tag));
    }
    // Add 44.1 kHz 16-bit mono PCM audio tags (FLV sound format 3 = little-endian PCM).
    let pcm_chunk: Vec<u8> = (0..1764i16)
        .flat_map(|i| ((i.wrapping_mul(197) % 12000) as i16).to_le_bytes())
        .collect();
    for idx in 0..3u32 {
        let mut atag = Vec::with_capacity(1 + pcm_chunk.len());
        atag.push(0x3E); // format=3 (PCM LE), rate=3 (44.1kHz), size=1 (16-bit), mono=0
        atag.extend_from_slice(&pcm_chunk);
        flv.extend_from_slice(&flv_tag(8, idx * 40, &atag));
    }

    let flv_path = scratch.path().join("sorenson_spark.flv");
    fs::write(&flv_path, &flv).unwrap();

    // 1. Probe MUST report codec="flv1" (NOT "h263") and exact 64x48 dimensions (NOT 0x0).
    let probe = intake_cli(
        &data,
        json!({"action": "probe", "source": flv_path.display().to_string()}),
    );
    assert_eq!(
        probe["video"]["codec"],
        json!("flv1"),
        "FLV codec 2 must probe as flv1: {probe}"
    );
    assert_eq!(
        probe["video"]["width"],
        json!(64),
        "FLV1 width must come from picture header: {probe}"
    );
    assert_eq!(
        probe["video"]["height"],
        json!(48),
        "FLV1 height must come from picture header: {probe}"
    );

    // 2. Remux FLV1 -> MP4 and MOV MUST be refused cleanly (never mislabeled as s263).
    for ext in ["mp4", "mov"] {
        let out = scratch.path().join(format!("remux_refused.{ext}"));
        let err = intake_cli_fails(
            &data,
            json!({
                "action": "remux",
                "source": flv_path.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        assert!(
            err.to_ascii_lowercase().contains("flv1") || err.to_ascii_lowercase().contains("s263"),
            "FLV1 remux to {ext} must explain refusal honestly: {err}"
        );
        assert!(
            !out.exists(),
            "refused FLV1 remux must not leave a file behind"
        );
    }

    // 3. Remux FLV1 -> MKV MUST use V_MS/VFW/FOURCC with FLV1 BITMAPINFOHEADER (NOT V_MPEG4/ISO/ASP) and 64x48!
    let remux_mkv = scratch.path().join("flv1_remux.mkv");
    let _remux_res = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": flv_path.display().to_string(),
            "output": remux_mkv.display().to_string(),
        }),
    );
    let remux_mkv_bytes = fs::read(&remux_mkv).unwrap();
    verify_clean_metadata(&remux_mkv_bytes).expect("FLV1 remux MKV must have clean metadata");
    let parsed_remux = mkv::read_mkv_media(&remux_mkv).expect("parse FLV1 remux MKV");
    let rv = parsed_remux
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    assert_eq!(
        rv.codec_id, "V_MS/VFW/FOURCC",
        "MKV remux must NOT mislabel FLV1 as V_MPEG4/ISO/ASP"
    );
    assert_eq!(rv.codec_private.get(16..20), Some(b"FLV1".as_slice()));
    assert_eq!((rv.width, rv.height), (64, 48));

    // 4. Convert FLV1 -> MP4, MOV, MKV, and WebM MUST transcode cleanly into decodable 64x48 bitstreams!
    for ext in ["mp4", "mov"] {
        let out = scratch.path().join(format!("flv1_conv.{ext}"));
        let res = intake_cli(
            &data,
            json!({
                "action": "convert",
                "source": flv_path.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        assert_eq!(
            res["transcoded"],
            json!(true),
            "FLV1 convert to {ext} must transcode: {res}"
        );
        assert_eq!(res["video_packets"], json!(3));
        let bytes = fs::read(&out).unwrap();
        verify_clean_metadata(&bytes).expect("FLV1 converted ISO output must have clean metadata");
        assert!(
            !bytes.windows(4).any(|w| w == b"s263"),
            "{ext} must never carry s263 for FLV1"
        );
        let tracks = read_tracks(&out).expect("read converted ISO tracks");
        let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(vt.codec, "avc1");
        assert_eq!((vt.width, vt.height), (64, 48));
        assert_eq!(vt.sizes.len(), 3);
        let mut dec = BaselineH264Decoder::from_avcc(&vt.avcc_record)
            .expect("converted FLV1 avcC must initialize H.264 decoder");
        let mut decoded_luma0 = Vec::new();
        for (&off, &sz) in vt.offsets.iter().zip(vt.sizes.iter()) {
            let sample = &bytes[off as usize..(off as usize + sz as usize)];
            let pic = dec
                .decode_avcc_sample(sample)
                .expect("every transcoded FLV1 H.264 sample must decode cleanly");
            assert_eq!((dec.width(), dec.height()), (64, 48));
            decoded_luma0.push(pic.y[0]);
            assert!(
                pic.y[40] > pic.y[0] + 60,
                "left/right luma gradient must survive FLV1->H.264 decode: left={} right={}",
                pic.y[0],
                pic.y[40]
            );
        }
        assert!(
            decoded_luma0[1] > decoded_luma0[0] + 4,
            "P-frame residual brightening must survive FLV1->H.264 transcode: {decoded_luma0:?}"
        );
    }

    // MKV convert -> H.264
    let conv_mkv = scratch.path().join("flv1_conv.mkv");
    let mkv_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv_path.display().to_string(),
            "output": conv_mkv.display().to_string(),
        }),
    );
    assert_eq!(mkv_res["transcoded"], json!(true));
    assert_eq!(mkv_res["video_packets"], json!(3));
    let mkv_bytes = fs::read(&conv_mkv).unwrap();
    verify_clean_metadata(&mkv_bytes).expect("FLV1 converted MKV must have clean metadata");
    let parsed_mkv = mkv::read_mkv_media(&conv_mkv).expect("parse converted MKV");
    let mv = parsed_mkv
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    assert_eq!(mv.codec_id, "V_MPEG4/ISO/AVC");
    assert_eq!((mv.width, mv.height), (64, 48));
    let mut mdec = BaselineH264Decoder::from_avcc(&mv.codec_private).expect("MKV avcC");
    let vblocks: Vec<_> = parsed_mkv
        .blocks
        .iter()
        .filter(|b| b.track_number == mv.track_number)
        .collect();
    assert_eq!(vblocks.len(), 3);
    for blk in &vblocks {
        mdec.decode_avcc_sample(&blk.data)
            .expect("MKV converted FLV1 sample must decode cleanly");
    }

    // WebM convert -> VP8 + Vorbis
    let conv_webm = scratch.path().join("flv1_conv.webm");
    let webm_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv_path.display().to_string(),
            "output": conv_webm.display().to_string(),
        }),
    );
    assert_eq!(webm_res["transcoded"], json!(true));
    assert_eq!(webm_res["video_packets"], json!(3));
    let webm_bytes = fs::read(&conv_webm).unwrap();
    verify_clean_metadata(&webm_bytes).expect("FLV1 converted WebM must have clean metadata");
    let parsed_webm = mkv::read_mkv_media(&conv_webm).expect("parse converted WebM");
    let wv = parsed_webm
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("WebM video track");
    assert_eq!(wv.codec_id, "V_VP8");
    assert_eq!((wv.width, wv.height), (64, 48));
    let wblocks: Vec<_> = parsed_webm
        .blocks
        .iter()
        .filter(|b| b.track_number == wv.track_number)
        .collect();
    assert_eq!(wblocks.len(), 3);
    for blk in &wblocks {
        assert!(
            blk.data.len() >= 10,
            "VP8 keyframe must carry 10-byte uncompressed header"
        );
        assert_eq!(
            &blk.data[3..6],
            &[0x9D, 0x01, 0x2A],
            "VP8 keyframe sync code"
        );
        let vp8_w = u16::from_le_bytes([blk.data[6], blk.data[7]]) & 0x3FFF;
        let vp8_h = u16::from_le_bytes([blk.data[8], blk.data[9]]) & 0x3FFF;
        assert_eq!(
            (vp8_w, vp8_h),
            (64, 48),
            "VP8 frame header dimensions must match 64x48"
        );
    }
}

#[test]
fn bar_audit_88_h264_flv_bframes_preserve_all_frames_and_monotonic_pts_e2e() {
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::mkv;
    use disc_library::media_pipeline::mp4::read_tracks;

    let scratch = Scratch::new("bar88-flv-bframes");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    seed_settings(&data);

    // 10-frame 30 fps H.264 FLV with 2-frame B-frame reorder delay (identical to x264 -bf 2):
    //   DTS (ms): [0, 33, 67, 100, 133, 167, 200, 233, 267, 300]
    //   CTO (ms): [67, 133, 33, 33, 133, 33, 33, 133, 33, 33]
    //   PTS (ms): [67, 167, 100, 133, 267, 200, 233, 367, 300, 333]
    // Previously, MP4/MOV emitted an empty edit of 67ms + media_time=0..333ms which DROPPED
    // the last 2 frames (PTS 333ms and 367ms), and MKV wrote DTS [0, 33, 67...] instead of PTS!
    let schedule_dts_cto: [(u32, i32, bool); 10] = [
        (0, 67, true),
        (33, 133, false),
        (67, 33, false),
        (100, 33, false),
        (133, 133, false),
        (167, 33, false),
        (200, 33, false),
        (233, 133, false),
        (267, 33, false),
        (300, 33, false),
    ];
    let expected_pts_ms: Vec<u64> = schedule_dts_cto
        .iter()
        .map(|&(dts, cto, _)| (i64::from(dts) + i64::from(cto)) as u64)
        .collect();

    let avcc = RealH264Encoder::new(160, 96, 30, 1500).avcc_record();
    let mut flv = flv_header();
    flv.extend_from_slice(&flv_tag(18, 0, &build_metadata(0.333, 160, 96, 30.0)));
    let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq.extend_from_slice(&avcc);
    flv.extend_from_slice(&flv_tag(9, 0, &seq));
    flv.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x11, 0x88])); // 48 kHz mono AAC

    for (idx, &(dts, cto, key)) in schedule_dts_cto.iter().enumerate() {
        let c = (cto as u32) & 0x00FF_FFFF;
        let payload = vec![
            if key { 0x17 } else { 0x27 },
            0x01,
            ((c >> 16) & 0xFF) as u8,
            ((c >> 8) & 0xFF) as u8,
            (c & 0xFF) as u8,
            0x00,
            0x00,
            0x00,
            0x03,
            if key { 0x65 } else { 0x41 },
            0x88,
            idx as u8,
        ];
        flv.extend_from_slice(&flv_tag(9, dts, &payload));
    }
    for aidx in 0..4u32 {
        flv.extend_from_slice(&flv_tag(
            8,
            aidx * 21,
            &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24],
        ));
    }

    let flv_path = scratch.path().join("h264_bframes_10.flv");
    fs::write(&flv_path, &flv).unwrap();

    // 1. MP4 and MOV: all 10 frames preserved, valid ctts, and elst window covers ALL 10 frames
    //    (including the final 2 reordered frames at PTS 333ms and 367ms) with monotonic PTS!
    for ext in ["mp4", "mov"] {
        let out = scratch.path().join(format!("bframes_10.{ext}"));
        let res = intake_cli(
            &data,
            json!({
                "action": "convert",
                "source": flv_path.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        assert_eq!(
            res["video_packets"],
            json!(10),
            "{ext} must preserve all 10 frames: {res}"
        );
        let bytes = fs::read(&out).unwrap();
        let tracks = read_tracks(&out).expect("read ISO tracks");
        let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(
            vt.sizes.len(),
            10,
            "{ext} stsz must have all 10 video frames"
        );
        assert_eq!(
            vt.composition_offsets.len(),
            10,
            "{ext} ctts must cover all 10 frames"
        );
        let expected_ctts: Vec<i64> = schedule_dts_cto
            .iter()
            .map(|&(_, cto, _)| i64::from(cto) * 90)
            .collect();
        assert_eq!(vt.composition_offsets, expected_ctts);

        // Parse video elst box body (find_iso_boxes strips the 8-byte size+type header:
        // body[0] = version, body[4..8] = entry_count, then v1 entries of 8+8+4 bytes).
        let elsts = find_iso_boxes(&bytes, b"elst");
        assert!(
            !elsts.is_empty(),
            "{ext} must write elst to align positive B-frame ctts"
        );
        let elst = elsts[0];
        let version = elst[0];
        let entry_count = u32::from_be_bytes([elst[4], elst[5], elst[6], elst[7]]);
        assert_eq!(
            entry_count, 1,
            "{ext} with DTS=0 and positive B-frame ctts must emit 1 media edit (no bogus empty edit)"
        );
        let (seg_dur, media_time) = if version == 1 {
            (
                u64::from_be_bytes(elst[8..16].try_into().unwrap()),
                i64::from_be_bytes(elst[16..24].try_into().unwrap()),
            )
        } else {
            (
                u64::from(u32::from_be_bytes(elst[8..12].try_into().unwrap())),
                i64::from(i32::from_be_bytes(elst[12..16].try_into().unwrap())),
            )
        };
        assert_eq!(
            media_time,
            67 * 90,
            "{ext} elst media_time must equal min_pts (67ms @ 90kHz)"
        );

        // Verify ALL 10 frames' media PTS fall strictly inside [media_time, media_time + seg_dur),
        // proving ZERO frames are dropped at the end!
        let mut dts_ticks: i64 = 0;
        let mut presented_pts: Vec<i64> = Vec::with_capacity(10);
        for (&dur, &ctts) in vt
            .sample_durations
            .iter()
            .zip(vt.composition_offsets.iter())
        {
            let pts = dts_ticks + i64::from(ctts);
            assert!(
                pts >= media_time && pts < media_time + seg_dur as i64,
                "{ext} frame PTS {pts} fell outside elst window [{media_time}, {}) (dropped frame!)",
                media_time + seg_dur as i64
            );
            presented_pts.push(pts - media_time);
            dts_ticks += i64::from(dur);
        }
        presented_pts.sort();
        assert_eq!(presented_pts.len(), 10);
        assert_eq!(
            presented_pts[0], 0,
            "{ext} first displayed frame must map to movie PTS 0"
        );
        for win in presented_pts.windows(2) {
            assert!(
                win[1] > win[0],
                "{ext} presentation PTS must be strictly monotonic: {presented_pts:?}"
            );
        }
    }

    // 2. MKV: all 10 frames preserved in decode order AND SimpleBlock timestamps carry PTS (not DTS),
    //    yielding strictly monotonic presentation timestamps once reordered!
    let out_mkv = scratch.path().join("bframes_10.mkv");
    let mkv_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": flv_path.display().to_string(),
            "output": out_mkv.display().to_string(),
        }),
    );
    assert_eq!(mkv_res["video_packets"], json!(10));
    let mkv_bytes = fs::read(&out_mkv).unwrap();
    disc_library::media_pipeline::metadata::verify_clean_metadata(&mkv_bytes)
        .expect("B-frame MKV must have clean metadata");
    let parsed = mkv::read_mkv_media(&out_mkv).expect("parse B-frame MKV");
    let vt = parsed
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    let vblocks: Vec<_> = parsed
        .blocks
        .iter()
        .filter(|b| b.track_number == vt.track_number)
        .collect();
    assert_eq!(vblocks.len(), 10, "MKV must preserve all 10 video frames");
    let block_ts: Vec<u64> = vblocks.iter().map(|b| b.pts_ms).collect();
    assert_eq!(
        block_ts, expected_pts_ms,
        "MKV SimpleBlock timestamps MUST carry presentation PTS (not decode-time DTS)"
    );
    // Verify decode-order payload tags stayed intact (0..10) so H.264 decoder sees decode order!
    let payload_ids: Vec<u8> = vblocks.iter().map(|b| *b.data.last().unwrap()).collect();
    assert_eq!(payload_ids, (0..10u8).collect::<Vec<_>>());
    // Sorted presentation timestamps are 10 unique strictly monotonic values.
    let mut sorted_pts = block_ts.clone();
    sorted_pts.sort();
    for win in sorted_pts.windows(2) {
        assert!(
            win[1] > win[0],
            "MKV reordered PTS must be strictly monotonic: {sorted_pts:?}"
        );
    }
}

#[test]
fn bar_audit_88_mjpeg_lavc_strip_and_radio_podcast_defaults_e2e() {
    use disc_library::media_pipeline::metadata::verify_clean_metadata;
    use disc_library::media_pipeline::mkv;
    use disc_library::media_pipeline::mp4::read_tracks;

    let scratch = Scratch::new("bar88-mjpeg-radio");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    seed_settings(&data);

    // 1. Construct an AVI with MJPEG frames carrying a JPEG COM (0xFF 0xFE) "Lavc60.31.102" leak.
    let lavc_comment = b"Lavc60.31.102\0";
    let mut dirty_jpeg = vec![0xFF, 0xD8]; // SOI
    dirty_jpeg.extend_from_slice(&[0xFF, 0xFE]); // COM marker
    dirty_jpeg.extend_from_slice(&((lavc_comment.len() + 2) as u16).to_be_bytes());
    dirty_jpeg.extend_from_slice(lavc_comment);
    // Minimal APP0 + SOS + EOI so the JPEG structure is valid and identifiable.
    dirty_jpeg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
    dirty_jpeg.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    dirty_jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);
    dirty_jpeg.extend_from_slice(&[0x12, 0x34, 0x56, 0x78, 0xFF, 0xD9]);

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&40_000u32.to_le_bytes()); // 25 fps
    avih[16..20].copy_from_slice(&2u32.to_le_bytes()); // 2 frames
    avih[24..28].copy_from_slice(&1u32.to_le_bytes()); // 1 stream
    avih[32..36].copy_from_slice(&64u32.to_le_bytes()); // width
    avih[36..40].copy_from_slice(&48u32.to_le_bytes()); // height
    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"MJPG");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes()); // scale
    strh[24..28].copy_from_slice(&25u32.to_le_bytes()); // rate
    strh[32..36].copy_from_slice(&2u32.to_le_bytes()); // length
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&64i32.to_le_bytes());
    strf[8..12].copy_from_slice(&48i32.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());
    strf[16..20].copy_from_slice(b"MJPG");
    let mut strl_body = Vec::new();
    strl_body.extend_from_slice(&riff_chunk(b"strh", &strh));
    strl_body.extend_from_slice(&riff_chunk(b"strf", &strf));
    let mut hdrl_body = Vec::new();
    hdrl_body.extend_from_slice(&riff_chunk(b"avih", &avih));
    hdrl_body.extend_from_slice(&riff_list(b"strl", &strl_body));

    let mut movi_body = Vec::new();
    let mut idx1_body = Vec::new();
    for _ in 0..2 {
        let rel_off = (movi_body.len() + 4) as u32;
        movi_body.extend_from_slice(&riff_chunk(b"00dc", &dirty_jpeg));
        idx1_body.extend_from_slice(&riff_index_entry(
            b"00dc",
            true,
            rel_off,
            dirty_jpeg.len() as u32,
        ));
    }
    let mut avi_body = Vec::new();
    avi_body.extend_from_slice(b"AVI ");
    avi_body.extend_from_slice(&riff_list(b"hdrl", &hdrl_body));
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));
    avi_body.extend_from_slice(&riff_chunk(b"idx1", &idx1_body));
    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    avi.extend_from_slice(&avi_body);

    let avi_path = scratch.path().join("mjpeg_lavc.avi");
    fs::write(&avi_path, &avi).unwrap();
    assert!(
        avi.windows(4).any(|w| w == b"Lavc"),
        "test fixture must contain Lavc COM metadata before intake"
    );

    for ext in ["mp4", "mov", "mkv"] {
        let out = scratch.path().join(format!("mjpeg_clean.{ext}"));
        let _res = intake_cli(
            &data,
            json!({
                "action": "convert",
                "source": avi_path.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        let bytes = fs::read(&out).unwrap();
        verify_clean_metadata(&bytes)
            .unwrap_or_else(|e| panic!("MJPEG -> {ext} leaked forbidden metadata: {e}"));
        assert!(
            !bytes.windows(2).any(|w| w == [0xFF, 0xFE]),
            "MJPEG -> {ext} must strip JPEG COM (0xFF 0xFE) segments"
        );
        if ext == "mkv" {
            let parsed = mkv::read_mkv_media(&out).expect("parse cleaned MJPEG MKV");
            assert_eq!(parsed.blocks.len(), 2);
            for blk in &parsed.blocks {
                assert!(blk.data.starts_with(&[0xFF, 0xD8]) && blk.data.ends_with(&[0xFF, 0xD9]));
            }
        } else {
            let tracks = read_tracks(&out).expect("read cleaned MJPEG ISO tracks");
            let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
            assert_eq!(vt.sizes.len(), 2);
            for (&off, &sz) in vt.offsets.iter().zip(vt.sizes.iter()) {
                let sample = &bytes[off as usize..(off as usize + sz as usize)];
                assert!(sample.starts_with(&[0xFF, 0xD8]) && sample.ends_with(&[0xFF, 0xD9]));
            }
        }
    }

    // 2. Validate radio_podcast persisted defaults via both direct API and CLI settings path.
    assert!(disc_library::radio_podcast::validate_defaults(&json!({
        "split_on_metadata": true,
        "write_tags": true,
        "timeout_ms": 15_000,
        "kind": "radio",
        "min_bitrate_kbps": 128,
    }))
    .is_ok());
    assert!(disc_library::radio_podcast::validate_defaults(
        &json!({"url": "http://127.0.0.1/live"})
    )
    .is_err());
    assert!(
        disc_library::radio_podcast::validate_defaults(&json!({"output_dir": "/tmp/out"})).is_err()
    );
    assert!(disc_library::radio_podcast::validate_defaults(&json!({"unknown_key": 1})).is_err());
    assert!(disc_library::radio_podcast::validate_defaults(&json!({"timeout_ms": 0})).is_err());

    // CLI settings write must accept valid radio_podcast defaults and reject invalid ones!
    let _ok = cli_ok(
        &data,
        &[
            "--settings-set",
            r#"radio_podcast={"split_on_metadata":true,"write_tags":true,"timeout_ms":15000}"#,
        ],
    );
    let err = cli_fails(
        &data,
        &[
            "--settings-set",
            r#"radio_podcast={"url":"http://127.0.0.1/evil"}"#,
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("saved default")
            || err.to_ascii_lowercase().contains("url"),
        "CLI settings must reject request-only radio_podcast default url: {err}"
    );
    let err2 = cli_fails(
        &data,
        &["--settings-set", r#"radio_podcast={"unknown_field":42}"#],
    );
    assert!(
        err2.to_ascii_lowercase().contains("unknown"),
        "CLI settings must reject unknown radio_podcast defaults: {err2}"
    );
}

fn encode_pes_timestamp_90khz(ts: u64, marker: u8) -> [u8; 5] {
    let t = ts & ((1u64 << 33) - 1);
    [
        (marker << 4) | (((t >> 30) as u8 & 0x07) << 1) | 1,
        ((t >> 22) & 0xFF) as u8,
        ((((t >> 15) & 0x7F) as u8) << 1) | 1,
        ((t >> 7) & 0xFF) as u8,
        (((t & 0x7F) as u8) << 1) | 1,
    ]
}

#[test]
fn legacy_intake_program_stream_dts_and_mpeg_ts_timing_and_fallback_fps_e2e() {
    use disc_library::media_pipeline::h264::{
        BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
    };
    use disc_library::media_pipeline::mp4::read_tracks;
    use disc_library::media_pipeline::mpeg2::{
        generate_mpeg2_clip, picture_starts, Mpeg2ClipSpec, VideoAspect,
    };

    let scratch = Scratch::new("ps-dts-ts-timing-e2e");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Program Stream (.vob) with explicit PES PTS and DTS (B-frame reordering):
    //    CLI demux exposes dts_ticks/pts_ticks/composition_offset, and CLI remux
    //    to MP4 writes exact 90 kHz stts DTS durations and ctts offsets.
    let mpeg2 = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 4,
        telecined: false,
        letterboxed: false,
        luma_level: 112,
    });
    let starts = picture_starts(&mpeg2);
    assert_eq!(starts.len(), 4);
    let pack = || -> Vec<u8> {
        let mut p = vec![0x00, 0x00, 0x01, 0xBA];
        p.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
        p
    };
    let ps_timings: [(u64, Option<u64>); 4] = [
        (96_006, Some(90_000)),
        (93_003, None),
        (102_012, Some(96_006)),
        (99_009, None),
    ];
    let mut vob = Vec::new();
    for (i, &(pts, dts)) in ps_timings.iter().enumerate() {
        let seg_start = if i == 0 { 0 } else { starts[i].0 };
        let seg_end = starts.get(i + 1).map_or(mpeg2.len(), |s| s.0);
        let payload = &mpeg2[seg_start..seg_end];
        let hdr_extra = if dts.is_some() { 10usize } else { 5usize };
        vob.extend_from_slice(&pack());
        vob.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
        vob.extend_from_slice(&((3 + hdr_extra + payload.len()) as u16).to_be_bytes());
        vob.push(0x80);
        vob.push(if dts.is_some() { 0xC0 } else { 0x80 });
        vob.push(hdr_extra as u8);
        if let Some(d) = dts {
            vob.extend_from_slice(&encode_pes_timestamp_90khz(pts, 3));
            vob.extend_from_slice(&encode_pes_timestamp_90khz(d, 1));
        } else {
            vob.extend_from_slice(&encode_pes_timestamp_90khz(pts, 2));
        }
        vob.extend_from_slice(payload);
    }
    let vob_path = scratch.path().join("reordered_dts.vob");
    fs::write(&vob_path, &vob).unwrap();

    let vob_demux_dir = scratch.path().join("vob_demux");
    let vob_demux = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": vob_path.display().to_string(),
            "output_dir": vob_demux_dir.display().to_string(),
        }),
    );
    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(vob_demux["manifest"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(manifest["packets"][0]["dts_ticks"], json!(90_000));
    assert_eq!(manifest["packets"][0]["pts_ticks"], json!(96_006));
    assert_eq!(manifest["packets"][0]["composition_offset"], json!(6_006));
    assert_eq!(manifest["packets"][1]["dts_ticks"], json!(93_003));
    assert_eq!(manifest["packets"][1]["pts_ticks"], json!(93_003));

    let vob_mp4 = scratch.path().join("reordered_dts.mp4");
    let vob_remux = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": vob_path.display().to_string(),
            "output": vob_mp4.display().to_string(),
        }),
    );
    assert_eq!(vob_remux["video_packets"], json!(4));
    let vob_tracks = read_tracks(&vob_mp4).unwrap();
    let vt = vob_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("VOB video track");
    assert_eq!(vt.timescale, 90_000);
    assert_eq!(vt.sample_durations, vec![3003, 3003, 3003, 3003]);
    assert_eq!(vt.composition_offsets, vec![6006, 0, 6006, 0]);

    // 2. Real 30 fps H.264 MPEG-TS with PES PTS/DTS (including B-frame ordering):
    //    CLI probe derives 30/1 (never hardcoded 25 fps), CLI remux to MP4 preserves
    //    avcC + stts + ctts + decodable samples, and CLI convert decodes all 4 frames.
    let pat = [
        0u8, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0,
    ];
    let pmt = [
        0u8, 2, 0xb0, 18, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0, 0, 0, 0,
    ];
    let push_ts = |out: &mut Vec<u8>, pid: u16, pusi: bool, cc: &mut u8, payload: &[u8]| {
        let mut pkt = [0xFFu8; 188];
        let adapt_len = 184 - payload.len();
        pkt[0] = 0x47;
        pkt[1] = (if pusi { 0x40 } else { 0 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = pid as u8;
        if adapt_len == 0 {
            pkt[3] = 0x10 | (*cc & 0x0F);
            pkt[4..].copy_from_slice(payload);
        } else {
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = (adapt_len - 1) as u8;
            if adapt_len >= 2 {
                pkt[5] = 0x00;
            }
            pkt[4 + adapt_len..].copy_from_slice(payload);
        }
        *cc = (*cc + 1) & 0x0F;
        out.extend_from_slice(&pkt);
    };

    let (w, h) = (64usize, 48usize);
    let mut cfg = H264EncoderConfig::new(w, h, 30, 1000);
    cfg.rate_control = RateControlMode::Cqp { qp: 22 };
    cfg.keyframe_interval = 1;
    let mut enc = RealH264Encoder::with_config(cfg);
    let topo = disc_library::media_pipeline::active_topology(false);
    let avcc_rec = enc.avcc_record();
    let sps_len = u16::from_be_bytes([avcc_rec[6], avcc_rec[7]]) as usize;
    let sps_nal = &avcc_rec[8..8 + sps_len];
    let pps_off = 8 + sps_len + 1;
    let pps_len = u16::from_be_bytes([avcc_rec[pps_off], avcc_rec[pps_off + 1]]) as usize;
    let pps_nal = &avcc_rec[pps_off + 2..pps_off + 2 + pps_len];

    // 30 fps (3000 ticks/frame @ 90 kHz) with B-frame reordering:
    let ts_timings: [(u64, Option<u64>); 4] = [
        (6_000, Some(0)),
        (3_000, None),
        (12_000, Some(6_000)),
        (9_000, None),
    ];
    let mut ts_bytes = Vec::new();
    let (mut cc_pat, mut cc_pmt, mut cc_vid) = (0u8, 0u8, 0u8);
    push_ts(&mut ts_bytes, 0, true, &mut cc_pat, &pat);
    push_ts(&mut ts_bytes, 256, true, &mut cc_pmt, &pmt);
    for (i, &(pts, dts)) in ts_timings.iter().enumerate() {
        let y = vec![32u8 + (i as u8) * 40; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (cf, _) = enc.encode_yuv420p(&topo, &y, &u, &v, (i as u64) * 33_333, true);
        let mut au = Vec::new();
        if i == 0 {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(sps_nal);
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(pps_nal);
        }
        let mut p = 0usize;
        while p + 4 <= cf.avcc_sample.len() {
            let nlen = u32::from_be_bytes([
                cf.avcc_sample[p],
                cf.avcc_sample[p + 1],
                cf.avcc_sample[p + 2],
                cf.avcc_sample[p + 3],
            ]) as usize;
            p += 4;
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(&cf.avcc_sample[p..p + nlen]);
            p += nlen;
        }
        let hdr_extra = if dts.is_some() { 10u8 } else { 5u8 };
        let mut pes = vec![
            0x00,
            0x00,
            0x01,
            0xE0,
            0x00,
            0x00,
            0x80,
            if dts.is_some() { 0xC0 } else { 0x80 },
            hdr_extra,
        ];
        if let Some(d) = dts {
            pes.extend_from_slice(&encode_pes_timestamp_90khz(pts, 3));
            pes.extend_from_slice(&encode_pes_timestamp_90khz(d, 1));
        } else {
            pes.extend_from_slice(&encode_pes_timestamp_90khz(pts, 2));
        }
        pes.extend_from_slice(&au);
        for (cidx, chunk) in pes.chunks(184).enumerate() {
            push_ts(&mut ts_bytes, 257, cidx == 0, &mut cc_vid, chunk);
        }
    }
    let ts_path = scratch.path().join("timed_30fps.ts");
    fs::write(&ts_path, &ts_bytes).unwrap();

    let ts_probe = intake_cli(
        &data,
        json!({
            "action": "probe",
            "source": ts_path.display().to_string(),
        }),
    );
    assert_eq!(ts_probe["video"]["fps"], json!("30/1"));
    assert_eq!(ts_probe["frames"], json!(4));

    let ts_remux_mp4 = scratch.path().join("timed_30fps_remux.mp4");
    let ts_remux = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": ts_path.display().to_string(),
            "output": ts_remux_mp4.display().to_string(),
        }),
    );
    assert_eq!(ts_remux["video_packets"], json!(4));
    let ts_mp4_bytes = fs::read(&ts_remux_mp4).unwrap();
    let ts_tracks = read_tracks(&ts_remux_mp4).unwrap();
    let tv = ts_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("TS video track");
    assert_eq!(tv.timescale, 90_000);
    assert_eq!(tv.sample_durations, vec![3000, 3000, 3000, 3000]);
    assert_eq!(tv.composition_offsets, vec![6000, 0, 6000, 0]);
    let mut dec = BaselineH264Decoder::from_avcc(&tv.avcc_record).expect("valid TS avcC");
    for (&off, &sz) in tv.offsets.iter().zip(tv.sizes.iter()) {
        dec.decode_avcc_sample(&ts_mp4_bytes[off as usize..(off as usize + sz as usize)])
            .expect("remuxed TS H.264 sample decodes cleanly");
    }

    // 3. Untimed H.264 TS (no PES PTS/DTS, no SPS VUI timing) honors runtime-configurable
    //    `legacy_intake.fallback_fps` setting and per-request `fallback_fps` override.
    let untimed_sps: [u8; 7] = [0x67, 0x42, 0xC0, 0x14, 0xF4, 0x23, 0x88];
    let untimed_pps: [u8; 4] = [0x68, 0xCE, 0x38, 0x80];
    let mut untimed_es = Vec::new();
    untimed_es.extend_from_slice(&[0, 0, 0, 1]);
    untimed_es.extend_from_slice(&untimed_sps);
    untimed_es.extend_from_slice(&[0, 0, 0, 1]);
    untimed_es.extend_from_slice(&untimed_pps);
    untimed_es.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00]);
    let mut untimed_ts = Vec::new();
    let (mut cc_p2, mut cc_m2, mut cc_v2) = (0u8, 0u8, 0u8);
    push_ts(&mut untimed_ts, 0, true, &mut cc_p2, &pat);
    push_ts(&mut untimed_ts, 256, true, &mut cc_m2, &pmt);
    let mut untimed_pes = vec![0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x00, 0x00];
    untimed_pes.extend_from_slice(&untimed_es);
    push_ts(&mut untimed_ts, 257, true, &mut cc_v2, &untimed_pes);
    let untimed_path = scratch.path().join("untimed_h264.ts");
    fs::write(&untimed_path, &untimed_ts).unwrap();

    let _set = cli_ok(
        &data,
        &["--settings-set", "legacy_intake.fallback_fps=24000/1001"],
    );
    let probed_from_setting = intake_cli(
        &data,
        json!({
            "action": "probe",
            "source": untimed_path.display().to_string(),
        }),
    );
    assert_eq!(probed_from_setting["video"]["fps"], json!("24000/1001"));

    let probed_from_override = intake_cli(
        &data,
        json!({
            "action": "probe",
            "source": untimed_path.display().to_string(),
            "fallback_fps": "59.94",
        }),
    );
    assert_eq!(probed_from_override["video"]["fps"], json!("60000/1001"));

    // Invalid fallback_fps must be rejected cleanly by settings CLI.
    let bad_set = cli_fails(&data, &["--settings-set", "legacy_intake.fallback_fps=0"]);
    assert!(
        bad_set.to_ascii_lowercase().contains("frame rate")
            || bad_set.to_ascii_lowercase().contains("zero"),
        "unexpected error for zero fallback_fps: {bad_set}"
    );
}

#[test]
fn uncapped_intake_limits_preserve_valid_media_across_cli_rpc_and_yolo_policy() {
    let scratch = Scratch::new("uncapped-intake");
    let data = scratch.data();

    // 1. FLV with >1,024 metadata entries + nested 0x0A strict array (>4,096 items) +
    //    nested 0x08 ECMA array (>4,096 items) parses completely via CLI and served MCP/RPC.
    let mut amf = Vec::new();
    amf.push(0x02);
    amf.extend_from_slice(&10u16.to_be_bytes());
    amf.extend_from_slice(b"onMetaData");
    amf.push(0x08);
    amf.extend_from_slice(&1_250u32.to_be_bytes());
    let write_key = |buf: &mut Vec<u8>, k: &str| {
        buf.extend_from_slice(&(k.len() as u16).to_be_bytes());
        buf.extend_from_slice(k.as_bytes());
    };
    write_key(&mut amf, "keyframes");
    amf.push(0x03);
    write_key(&mut amf, "times");
    amf.push(0x0A);
    amf.extend_from_slice(&4_500u32.to_be_bytes());
    for i in 0..4_500u32 {
        amf.push(0x00);
        amf.extend_from_slice(&f64::from(i).to_be_bytes());
    }
    write_key(&mut amf, "nested_map");
    amf.push(0x08);
    amf.extend_from_slice(&4_200u32.to_be_bytes());
    for i in 0..4_200u32 {
        let k = format!("k{i}");
        write_key(&mut amf, &k);
        amf.push(0x00);
        amf.extend_from_slice(&f64::from(i).to_be_bytes());
    }
    amf.extend_from_slice(&[0x00, 0x00, 0x09]); // end nested_map
    amf.extend_from_slice(&[0x00, 0x00, 0x09]); // end keyframes
    for i in 0..1_100u32 {
        let k = format!("prop_{i}");
        write_key(&mut amf, &k);
        amf.push(0x01);
        amf.push(1);
    }
    for (k, v) in [
        ("duration", 1234.5f64),
        ("width", 1920.0),
        ("height", 1080.0),
        ("framerate", 25.0),
    ] {
        write_key(&mut amf, k);
        amf.push(0x00);
        amf.extend_from_slice(&v.to_be_bytes());
    }
    amf.extend_from_slice(&[0x00, 0x00, 0x09]);

    let avcc =
        disc_library::media_pipeline::h264::RealH264Encoder::new(64, 64, 25, 800).avcc_record();
    let mut avc_seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    avc_seq.extend_from_slice(&avcc);

    let big_meta_flv = scratch.path().join("big_meta.flv");
    let mut flv_bytes = flv_header();
    flv_bytes.extend_from_slice(&flv_tag(18, 0, &amf));
    flv_bytes.extend_from_slice(&flv_tag(9, 0, &avc_seq));
    flv_bytes.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x00, 0x11, 0x90])); // AAC 48 kHz stereo
    flv_bytes.extend_from_slice(&flv_tag(
        9,
        0,
        &[
            0x17, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x65, 0x88,
        ],
    ));
    flv_bytes.extend_from_slice(&flv_tag(8, 0, &[0xAF, 0x01, 0x21, 0x22, 0x23, 0x24]));
    fs::write(&big_meta_flv, &flv_bytes).unwrap();

    let cli_probe = intake_cli(
        &data,
        json!({ "action": "probe", "source": big_meta_flv.display().to_string() }),
    );
    assert_eq!(cli_probe["duration_ms"], json!(1_234_500));
    assert_eq!(cli_probe["video"]["fps"], json!("25000/1000"));

    // 2. audio_resync_ms beyond +-600,000 ms (+900,000 ms and -900,000 ms) works across
    //    CLI, MCP tool schema, and served RPC, writing exact 64-bit ISO-BMFF elst ticks.
    let resync_pos_mp4 = scratch.path().join("resync_pos_900s.mp4");
    let resync_pos = intake_cli(
        &data,
        json!({
            "action": "remux",
            "source": big_meta_flv.display().to_string(),
            "output": resync_pos_mp4.display().to_string(),
            "audio_resync_ms": 900_000,
        }),
    );
    assert_eq!(resync_pos["audio_resync_ms"], json!(900_000));
    let pos_bytes = fs::read(&resync_pos_mp4).unwrap();
    let pos_elsts = find_iso_boxes(&pos_bytes, b"elst");
    assert!(
        pos_elsts.iter().any(|elst| {
            // v1 elst: version/flags(4) + entry_count(4) + segment_duration(8) + media_time(8)
            elst.len() >= 24
                && u64::from_be_bytes([
                    elst[8], elst[9], elst[10], elst[11], elst[12], elst[13], elst[14], elst[15],
                ]) == 81_000_000
        }),
        "MP4 elst must record exact 81,000,000 movie ticks (900,000 ms * 90 kHz)"
    );

    let server = Server::start(&data);
    let tools = server.handshake();
    let intake_tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("legacy_intake"))
        .expect("legacy_intake tool listed");
    let resync_schema = &intake_tool["inputSchema"]["properties"]["audio_resync_ms"];
    assert_eq!(resync_schema["type"], json!("integer"));
    assert!(
        resync_schema.get("minimum").is_none() && resync_schema.get("maximum").is_none(),
        "MCP schema for audio_resync_ms must not impose a +-600,000 ms cap: {resync_schema}"
    );
    let rpc_probe = server.call(
        "legacy_intake",
        json!({ "action": "probe", "source": big_meta_flv.display().to_string() }),
    );
    assert_eq!(rpc_probe["duration_ms"], json!(1_234_500));

    let resync_neg_mp4 = scratch.path().join("resync_neg_900s.mp4");
    let rpc_resync = server.call(
        "legacy_intake",
        json!({
            "action": "remux",
            "source": big_meta_flv.display().to_string(),
            "output": resync_neg_mp4.display().to_string(),
            "audio_resync_ms": -900_000,
        }),
    );
    assert_eq!(rpc_resync["audio_resync_ms"], json!(-900_000));
    drop(server);

    // 3. VFR FLV with a 650-second gap (> 600 s old clamp) conformed to CFR at 1/10 fps
    //    must preserve the full 650-second span (66 frames), NOT clamp to 600 s (61 frames).
    let mut enc = disc_library::media_pipeline::h264::RealH264Encoder::new(64, 64, 1, 400);
    let topo = disc_library::media_pipeline::active_topology(false);
    let y = vec![128u8; 64 * 64];
    let uv = vec![128u8; 32 * 32];
    let (f0, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, 0, true);
    let (f1, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, 650_000_000, true);
    let mut vfr_flv = flv_header();
    let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq.extend_from_slice(&enc.avcc_record());
    vfr_flv.extend_from_slice(&flv_tag(9, 0, &seq));
    let mut pkt0 = vec![0x17, 0x01, 0x00, 0x00, 0x00];
    pkt0.extend_from_slice(&f0.avcc_sample);
    vfr_flv.extend_from_slice(&flv_tag(9, 0, &pkt0));
    let mut pkt1 = vec![0x17, 0x01, 0x00, 0x00, 0x00];
    pkt1.extend_from_slice(&f1.avcc_sample);
    vfr_flv.extend_from_slice(&flv_tag(9, 650_000, &pkt1));
    let vfr_path = scratch.path().join("gap_650s.flv");
    fs::write(&vfr_path, &vfr_flv).unwrap();

    let cfr_out = scratch.path().join("gap_650s_cfr.mp4");
    let cfr_res = intake_cli(
        &data,
        json!({
            "action": "convert",
            "source": vfr_path.display().to_string(),
            "output": cfr_out.display().to_string(),
            "video_codec": "h264",
            "cfr": true,
            "target_fps": "1/10",
        }),
    );
    assert_eq!(cfr_res["cfr"], json!(true));
    assert_eq!(cfr_res["cfr_applied"], json!(true));
    assert_eq!(
        cfr_res["frames_out"],
        json!(66),
        "650 s VFR gap at 1/10 fps must emit 66 CFR frames (never clamped at 600 s)"
    );

    // 4. Multi-page AVI index (> 64 KiB): O(1) probe succeeds under a tight Standard
    //    memory budget, demux refuses truthfully under the tight budget, and YOLO mode
    //    demuxes all frames cleanly without truncation.
    let avi_frames = 5_000u32;
    let jpeg = [0xFF, 0xD8, 0xFF, 0xD9];
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_le_bytes());
    avih.extend_from_slice(&[0u8; 12]);
    avih.extend_from_slice(&avi_frames.to_le_bytes());
    avih.extend_from_slice(&[0u8; 12]);
    avih.extend_from_slice(&320u32.to_le_bytes());
    avih.extend_from_slice(&240u32.to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]);
    let mut strh = b"vids".to_vec();
    strh.extend_from_slice(b"MJPG");
    strh.extend_from_slice(&[0u8; 12]);
    strh.extend_from_slice(&1u32.to_le_bytes());
    strh.extend_from_slice(&25u32.to_le_bytes());
    strh.extend_from_slice(&[0u8; 28]);
    let mut strf = Vec::new();
    strf.extend_from_slice(&40u32.to_le_bytes());
    strf.extend_from_slice(&320u32.to_le_bytes());
    strf.extend_from_slice(&240u32.to_le_bytes());
    strf.extend_from_slice(&1u16.to_le_bytes());
    strf.extend_from_slice(&24u16.to_le_bytes());
    strf.extend_from_slice(b"MJPG");
    strf.extend_from_slice(&[0u8; 20]);
    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
    let mut strl = Vec::new();
    strl.extend_from_slice(&riff_chunk(b"strh", &strh));
    strl.extend_from_slice(&riff_chunk(b"strf", &strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &strl));
    let mut movi = Vec::new();
    let mut idx1 = Vec::new();
    let mut off = 4u32;
    for _ in 0..avi_frames {
        let c = riff_chunk(b"00dc", &jpeg);
        idx1.extend_from_slice(&riff_index_entry(b"00dc", true, off, jpeg.len() as u32));
        movi.extend_from_slice(&c);
        off += c.len() as u32;
    }
    let mut body = Vec::new();
    body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
    body.extend_from_slice(&riff_list(b"movi", &movi));
    body.extend_from_slice(&riff_chunk(b"idx1", &idx1));
    let mut avi_bytes = b"RIFF".to_vec();
    avi_bytes.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    avi_bytes.extend_from_slice(b"AVI ");
    avi_bytes.extend_from_slice(&body);
    let large_avi = scratch.path().join("indexed_5000.avi");
    fs::write(&large_avi, &avi_bytes).unwrap();

    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "standard", "ceiling_bytes": 16_384 })
                .to_string(),
        ],
    );
    let tight_err = intake_cli_fails(
        &data,
        json!({ "action": "probe", "source": large_avi.display().to_string() }),
    );
    assert!(
        tight_err.contains("AVI frame index") || tight_err.contains("ceiling"),
        "tight Standard budget must refuse cleanly when demuxing 5,000-entry index: {tight_err}"
    );
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "yolo" }).to_string(),
        ],
    );
    let yolo_probe = intake_cli(
        &data,
        json!({ "action": "probe", "source": large_avi.display().to_string() }),
    );
    assert_eq!(yolo_probe["video_packets"], json!(5_000));
}

#[test]
fn parallel_batch_intake_honors_workers_cli_settings_rpc_and_uncapped_yolo() {
    let scratch = Scratch::new("parallel-batch-e2e");
    let data = scratch.data();
    let (dv, flv, avi) = write_fixtures(&scratch);
    let missing = scratch.path().join("missing.dv");
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let yolo_workers = host_cores.saturating_add(2).max(4);
    let mut sources = Vec::with_capacity(yolo_workers);
    for idx in 0..yolo_workers {
        match idx {
            0 => sources.push(dv.display().to_string()),
            1 => sources.push(missing.display().to_string()),
            2 => sources.push(flv.display().to_string()),
            _ if idx % 2 == 1 => sources.push(avi.display().to_string()),
            _ => sources.push(dv.display().to_string()),
        }
    }

    // 1. Settings registry exposes `legacy_intake.workers` (default 0 = auto)
    //    and validates non-negative counts with no artificial cap.
    let default_workers = cli_ok(&data, &["--settings-get", "legacy_intake.workers"]);
    assert_eq!(default_workers["value"], json!(0));
    let _ = cli_ok(&data, &["--settings-set", "legacy_intake.workers=1"]);
    let one_worker = intake_cli(&data, json!({ "action": "probe", "sources": sources }));
    assert_eq!(one_worker["sources"], json!(yolo_workers));
    assert_eq!(one_worker["workers"], json!(1));
    assert_eq!(one_worker["resource_mode"], json!("standard"));
    assert_eq!(one_worker["files"][0]["survey"]["family"], json!("dv"));
    assert!(one_worker["files"][1]["error"].is_string());
    assert_eq!(one_worker["files"][2]["survey"]["family"], json!("flv"));
    assert_eq!(one_worker["files"][3]["survey"]["family"], json!("avi"));

    // 2. Environment variable overrides persisted setting; per-request `workers`
    //    overrides both, and Standard mode bounds workers to host_cores.
    let _ = cli_ok(&data, &["--settings-set", "legacy_intake.workers=0"]);
    let env_out = command(
        &data,
        &[
            "--legacy-intake",
            "probe",
            &json!({ "sources": sources }).to_string(),
        ],
    )
    .env("DISC_LIBRARY_LEGACY_INTAKE_WORKERS", "2")
    .output()
    .unwrap();
    assert!(env_out.status.success(), "{}", combined(&env_out));
    let env_json: Value = serde_json::from_slice(&env_out.stdout).unwrap();
    assert_eq!(env_json["workers"], json!(host_cores.min(2)));
    assert_eq!(env_json["files"], one_worker["files"]);

    let std_bounded = intake_cli(
        &data,
        json!({ "action": "probe", "sources": sources, "workers": yolo_workers }),
    );
    assert_eq!(std_bounded["workers"], json!(host_cores.min(yolo_workers)));
    assert_eq!(std_bounded["files"], one_worker["files"]);

    // 3. YOLO mode lifts the CPU-core worker cap for both JSON CLI and
    //    positional `--legacy-intake --workers N FILE ...`.
    let yolo_json = cli_ok(
        &data,
        &[
            "--yolo",
            "--legacy-intake",
            "probe",
            &json!({ "sources": sources, "workers": yolo_workers }).to_string(),
        ],
    );
    assert_eq!(yolo_json["resource_mode"], json!("yolo"));
    assert_eq!(yolo_json["workers"], json!(yolo_workers));
    assert_eq!(yolo_json["files"], one_worker["files"]);

    let mut pos_args: Vec<String> = vec![
        "--yolo".into(),
        "--legacy-intake".into(),
        "--workers".into(),
        yolo_workers.to_string(),
    ];
    pos_args.extend(sources.iter().cloned());
    let pos_refs: Vec<&str> = pos_args.iter().map(String::as_str).collect();
    let pos_json = cli_ok(&data, &pos_refs);
    assert_eq!(pos_json["resource_mode"], json!("yolo"));
    assert_eq!(pos_json["workers"], json!(yolo_workers));
    assert_eq!(pos_json["files"][0]["family"], json!("dv"));
    assert!(pos_json["files"][1]["error"].is_string());
    assert_eq!(pos_json["files"][2]["family"], json!("flv"));

    // 4. MCP/RPC exposes `workers` in tools/list schema, honors `workers` and
    //    saved YOLO mode via tools/call, and keeps scoped failures isolated.
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "yolo" }).to_string(),
        ],
    );
    let server = Server::start(&data);
    server.handshake();
    let tools = server.rpc("tools/list", json!({}));
    let intake_tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "legacy_intake")
        .expect("legacy_intake tool listed");
    assert_eq!(
        intake_tool["inputSchema"]["properties"]["workers"]["type"],
        json!("integer")
    );
    let rpc_batch = server.call(
        "legacy_intake",
        json!({ "action": "probe", "sources": sources, "workers": yolo_workers }),
    );
    assert_eq!(rpc_batch["resource_mode"], json!("yolo"));
    assert_eq!(rpc_batch["workers"], json!(yolo_workers));
    assert_eq!(rpc_batch["files"], one_worker["files"]);
    let bad = server.rpc(
        "tools/call",
        json!({ "name": "legacy_intake", "arguments": { "action": "probe", "source": missing } }),
    );
    assert_eq!(bad["isError"], json!(true));
    let recovered = server.call(
        "legacy_intake",
        json!({ "action": "probe", "sources": [dv, avi], "workers": 2 }),
    );
    assert_eq!(recovered["sources"], json!(2));
    assert_eq!(recovered["workers"], json!(2));
    drop(server);

    // 5. Concurrent default Performance batches over live MCP/RPC share the
    //    process compute coordinator cleanly without deadlocking and preserve
    //    exact deterministic input ordering and scoped failure isolation.
    let _ = cli_ok(
        &data,
        &[
            "--memory-budget",
            &json!({ "action": "configure", "mode": "performance" }).to_string(),
        ],
    );
    let perf_server = Server::start(&data);
    perf_server.handshake();
    let start_barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
    let expected_perf_workers = host_cores.min(sources.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..3 {
            let srv = &perf_server;
            let batch_sources = sources.clone();
            let barrier = std::sync::Arc::clone(&start_barrier);
            handles.push(scope.spawn(move || {
                barrier.wait();
                srv.call(
                    "legacy_intake",
                    json!({ "action": "probe", "sources": batch_sources, "workers": 0 }),
                )
            }));
        }
        for handle in handles {
            let res = handle.join().expect("concurrent RPC batch completes");
            assert_eq!(res["resource_mode"], json!("performance"));
            assert_eq!(res["workers"], json!(expected_perf_workers));
            assert_eq!(res["files"], one_worker["files"]);
        }
    });
}

#[test]
fn mjpeg_exif_gps_stripped_across_remux_convert_and_demux_e2e() {
    use disc_library::media_pipeline::metadata::verify_clean_metadata;
    use disc_library::media_pipeline::mkv;
    use disc_library::media_pipeline::mp4::read_tracks;

    let scratch = Scratch::new("mjpeg-exif-gps-e2e");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    seed_settings(&data);

    // Valid playable 8x8 baseline DCT JPEG core.
    let mut core_jpeg = Vec::new();
    core_jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    core_jpeg.extend_from_slice(&[16u8; 64]);
    core_jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
    ]);
    core_jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    core_jpeg.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    core_jpeg.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x3F, 0xFF, 0xD9,
    ]);

    // Real APP1 EXIF segment carrying TIFF GPS IFD + GPSLatitude/GPSLongitude,
    // plus APP1 XMP GPS and COM comment.
    let mut exif_payload = b"Exif\0\0II\x2A\x00\x08\x00\x00\x00".to_vec();
    exif_payload.extend_from_slice(
        b"\x01\x00\x25\x88\x04\x00\x01\x00\x00\x00\x1A\x00\x00\x00\x00\x00\x00\x00",
    );
    exif_payload.extend_from_slice(b"GPSLatitude=37.7749;GPSLongitude=-122.4194\0");
    let xmp_payload =
        b"http://ns.adobe.com/xap/1.0/\0<exif:GPSLatitude>37,46.5N</exif:GPSLatitude><exif:GPSLongitude>122,25.17W</exif:GPSLongitude>";

    let mut dirty_jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
    dirty_jpeg.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    dirty_jpeg.extend_from_slice(&[0xFF, 0xE1]);
    dirty_jpeg.extend_from_slice(&((exif_payload.len() + 2) as u16).to_be_bytes());
    dirty_jpeg.extend_from_slice(&exif_payload);
    dirty_jpeg.extend_from_slice(&[0xFF, 0xE1]);
    dirty_jpeg.extend_from_slice(&((xmp_payload.len() + 2) as u16).to_be_bytes());
    dirty_jpeg.extend_from_slice(xmp_payload);
    dirty_jpeg.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x10]);
    dirty_jpeg.extend_from_slice(b"Lavc60.31.102\0");
    dirty_jpeg.extend_from_slice(&core_jpeg);

    let mut expected_clean = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
    expected_clean.extend_from_slice(b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00");
    expected_clean.extend_from_slice(&core_jpeg);

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&40_000u32.to_le_bytes());
    avih[16..20].copy_from_slice(&2u32.to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes());
    avih[32..36].copy_from_slice(&8u32.to_le_bytes());
    avih[36..40].copy_from_slice(&8u32.to_le_bytes());
    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"MJPG");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&25u32.to_le_bytes());
    strh[32..36].copy_from_slice(&2u32.to_le_bytes());
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&8i32.to_le_bytes());
    strf[8..12].copy_from_slice(&8i32.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());
    strf[16..20].copy_from_slice(b"MJPG");
    let mut strl_body = Vec::new();
    strl_body.extend_from_slice(&riff_chunk(b"strh", &strh));
    strl_body.extend_from_slice(&riff_chunk(b"strf", &strf));
    let mut hdrl_body = Vec::new();
    hdrl_body.extend_from_slice(&riff_chunk(b"avih", &avih));
    hdrl_body.extend_from_slice(&riff_list(b"strl", &strl_body));
    let mut movi_body = Vec::new();
    let mut idx1_body = Vec::new();
    for _ in 0..2 {
        let rel_off = (movi_body.len() + 4) as u32;
        movi_body.extend_from_slice(&riff_chunk(b"00dc", &dirty_jpeg));
        idx1_body.extend_from_slice(&riff_index_entry(
            b"00dc",
            true,
            rel_off,
            dirty_jpeg.len() as u32,
        ));
    }
    let mut avi_body = Vec::new();
    avi_body.extend_from_slice(b"AVI ");
    avi_body.extend_from_slice(&riff_list(b"hdrl", &hdrl_body));
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));
    avi_body.extend_from_slice(&riff_chunk(b"idx1", &idx1_body));
    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    avi.extend_from_slice(&avi_body);

    let avi_path = scratch.path().join("gps_tagged_mjpeg.avi");
    fs::write(&avi_path, &avi).unwrap();
    assert!(avi.windows(11).any(|w| w == b"GPSLatitude"));
    assert!(avi.windows(12).any(|w| w == b"GPSLongitude"));

    for (action, ext) in [
        ("remux", "mkv"),
        ("remux", "mp4"),
        ("remux", "mov"),
        ("convert", "mkv"),
        ("convert", "mp4"),
        ("convert", "mov"),
    ] {
        let out = scratch.path().join(format!("{action}_gps_clean.{ext}"));
        let res = intake_cli(
            &data,
            json!({
                "action": action,
                "source": avi_path.display().to_string(),
                "output": out.display().to_string(),
            }),
        );
        assert_eq!(res["video_packets"], json!(2));
        let bytes = fs::read(&out).unwrap();
        verify_clean_metadata(&bytes)
            .unwrap_or_else(|e| panic!("{action} MJPEG -> {ext} leaked forbidden metadata: {e}"));
        for needle in [
            &b"Exif\0"[..],
            &b"GPSLatitude"[..],
            &b"GPSLongitude"[..],
            &b"xap/1.0"[..],
            &[0xFF, 0xE1][..],
            &[0xFF, 0xFE][..],
        ] {
            assert!(
                !bytes.windows(needle.len()).any(|w| w == needle),
                "{action} MJPEG -> {ext} retained non-playback payload {needle:?}"
            );
        }
        if ext == "mkv" {
            let parsed = mkv::read_mkv_media(&out).expect("parse cleaned MKV");
            assert_eq!(parsed.blocks.len(), 2);
            for blk in &parsed.blocks {
                assert_eq!(blk.data, expected_clean);
            }
        } else {
            let tracks = read_tracks(&out).expect("parse cleaned ISO");
            let vt = tracks.iter().find(|t| t.is_video()).expect("video track");
            assert_eq!(vt.sizes.len(), 2);
            for (&off, &sz) in vt.offsets.iter().zip(vt.sizes.iter()) {
                assert_eq!(
                    &bytes[off as usize..(off as usize + sz as usize)],
                    expected_clean.as_slice()
                );
            }
        }
    }

    // Demux path via CLI also strips EXIF/GPS while preserving exact playable frames,
    // and its persisted manifest.json sidecar omits the full source filesystem path.
    let demux_dir = scratch.path().join("demux_gps_clean");
    let demux_res = intake_cli(
        &data,
        json!({
            "action": "demux",
            "source": avi_path.display().to_string(),
            "output_dir": demux_dir.display().to_string(),
        }),
    );
    assert_eq!(demux_res["video_packets"], json!(2));
    for idx in 0..2 {
        let pkt = fs::read(demux_dir.join(format!("video_{idx:06}.bin"))).unwrap();
        assert_eq!(pkt, expected_clean);
    }
    let manifest_raw = fs::read_to_string(demux_res["manifest"].as_str().unwrap())
        .expect("read demux manifest.json");
    let manifest_json: Value = serde_json::from_str(&manifest_raw).expect("parse manifest.json");
    assert!(
        manifest_json.get("source").is_none(),
        "persisted demux sidecar must not carry a source field: {manifest_raw}"
    );
    assert!(
        !manifest_raw.contains(&avi_path.display().to_string())
            && !manifest_raw.contains("gps_tagged_mjpeg.avi"),
        "persisted demux sidecar must not leak source filesystem path: {manifest_raw}"
    );
    assert_eq!(manifest_json["family"], json!("avi"));
    assert_eq!(manifest_json["extracted_video_packets"], json!(2));
}
