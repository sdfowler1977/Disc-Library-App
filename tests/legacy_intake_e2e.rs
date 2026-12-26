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
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
const DIF_BLOCK_SIZE: usize = 80;
const DV_PACK_TIMECODE: u8 = 0x13;
const AUDIO_PAYLOAD: &[u8] = &[
    0x10, 0x20, 0x30, 0x40, 0x11, 0x21, 0x31, 0x41, 0x12, 0x22, 0x32, 0x42, 0x13, 0x23, 0x33,
    0x43, 0x14, 0x24, 0x34, 0x44, 0x15, 0x25, 0x35, 0x45, 0x16, 0x26, 0x36, 0x46, 0x17, 0x27,
    0x37, 0x47, 0x18, 0x28, 0x38, 0x48, 0x19, 0x29, 0x39, 0x49,
];

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join(format!("intake-{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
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
    command.current_dir(data).args(args).env("DISC_LIBRARY_DATA", data);
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("the product binary runs")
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
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        Server { port, key: key.trim().to_string(), child }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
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
        result["content"][0]["text"].as_str().unwrap_or("").to_string()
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
    out.extend_from_slice(&flv_tag(
        18,
        0,
        &build_metadata(1000.0, 320, 240, 25.0),
    ));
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
    fs::write(&dv, build_dv(true, 2, Some((1, 2, 3, 4, false)))).expect("the DV fixture is written");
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
    let listed = inspect["packet_list"].as_array().expect("inspect lists packets");
    assert_eq!(listed.len(), 2);
    assert!(listed.iter().all(|packet| packet["kind"] == json!("video")));
    assert!(listed.iter().all(|packet| packet["size"].as_u64().unwrap_or(0) > 0));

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
        &fs::read_to_string(demuxed["manifest"].as_str().unwrap()).expect("the manifest is written"),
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
    assert_eq!(&fs::read(&flv_mp4).expect("the FLV MP4 is written")[4..8], b"ftyp");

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
    assert_eq!(&bytes[audio_offset..audio_offset + AUDIO_PAYLOAD.len()], AUDIO_PAYLOAD);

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
        assert!(!fs::read(avi_demux_dir.join(name)).expect("a video packet exists").is_empty());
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
    assert_eq!(&wav_bytes[wav_bytes.len() - AUDIO_PAYLOAD.len()..], AUDIO_PAYLOAD);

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
    let audio: Vec<_> = decoded.samples.iter()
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
    assert_eq!(&fs::read(&avi_mp4).expect("the AVI MP4 is written")[4..8], b"ftyp");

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
    let legacy_cli = cli_ok(
        &data,
        &["--legacy-intake", dv.to_str().unwrap()],
    );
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
    assert!(wrong_type.contains("must be a boolean"));
    let bad_action = intake_cli_fails(
        &data,
        json!({
            "action": "transmogrify",
            "source": dv.display().to_string(),
        }),
    );
    assert!(bad_action.contains("Unknown legacy_intake action"));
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
    assert_eq!(legacy_tool["inputSchema"]["additionalProperties"], json!(false));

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
    assert!(schema_refusal.contains("Unknown legacy_intake field \"surprise\""), "{schema_refusal}");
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
    assert!(corrupt_refusal.contains("Cannot read the file") || corrupt_refusal.contains("No such file"));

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
    assert_eq!(default_path.extension().and_then(|e| e.to_str()), Some("mkv"));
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
    assert_eq!(&fs::read(&flv_mp4).expect("the RPC MP4 is written")[4..8], b"ftyp");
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
        bytes[..6].copy_from_slice(&[0x47, 0x40 | (pid >> 8) as u8, pid as u8, 0x30,
            (183 - payload.len()) as u8, 0]);
        bytes[188 - payload.len()..].copy_from_slice(payload);
        bytes
    }
    let scratch = Scratch::new("transport");
    let data = scratch.data();
    let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
    let pmt = [0, 2, 0xb0, 23, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0,
        2, 0xe1, 1, 0xf0, 0, 0x0f, 0xe1, 2, 0xf0, 0, 0, 0, 0, 0];
    let picture = [0, 0, 1, 0xb3, 0x2d, 1, 0xe0, 0x34, 0x00, 0, 0x20, 0];
    let audio = [0xff, 0xf1, 0x50, 0x80, 0x01, 0x5f, 0xfc, 1, 2, 3];
    let mut video_pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0];
    video_pes.extend_from_slice(&picture);
    let mut audio_pes = vec![0, 0, 1, 0xc0, 0, 0, 0x80, 0, 0];
    audio_pes.extend_from_slice(&audio);
    for ext in ["ts", "m2ts"] {
        let mut bytes = Vec::new();
        for part in [packet(0, &pat), packet(256, &pmt), packet(257, &video_pes), packet(258, &audio_pes)] {
            if ext == "m2ts" {
                bytes.extend_from_slice(&[0; 4]);
            }
            bytes.extend_from_slice(&part);
        }
        let source = scratch.path().join(format!("clip.{ext}"));
        let out = scratch.path().join(ext);
        fs::write(&source, bytes).unwrap();
        intake_cli(&data, json!({"action":"demux","source":source,"output_dir":out}));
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
        intake_cli(&data, json!({"action":"demux","source":source,"output_dir":out}));
        let audio = fs::read(out.join("audio_t0_000000.bin")).unwrap();
        assert_eq!(audio.len(), audio_frames * 4);
        assert_eq!(&audio[..2], &1234i16.to_le_bytes());
        let wav = out.join("sound.wav");
        intake_cli(&data, json!({"action":"convert","source":source,"output":wav}));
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
    cli_ok(&data, &["--settings-set", "legacy_intake.default_tv_system=ntsc"]);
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
    let output = command(&data, &["--legacy-intake", "inspect", &json!({"source":dv}).to_string()])
        .env("DISC_LIBRARY_LEGACY_INTAKE_DEFAULT_TV_SYSTEM", "pal")
        .output().unwrap();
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
    assert_eq!(survey["files"][2]["demux"]["packet_list"].as_array().unwrap().len(), 3);
    let server = Server::start(&data);
    server.handshake();
    let bad = server.rpc("tools/call", json!({"name":"legacy_intake","arguments":{"source":missing}}));
    assert_eq!(bad["isError"], true);
    assert_eq!(server.call("legacy_intake", request), survey);
    assert_eq!(server.call("legacy_intake", json!({"input": {"source": dv}}))["files"][0]["demux"]["packets"], 2);
    assert!(server.call("get_capabilities", json!({}))["tools"].as_array().unwrap()
        .iter().any(|tool| tool == "vhs_restore"));
}

#[test]
fn intake_writes_are_exclusive_and_never_redirect_a_batch() {
    let scratch = Scratch::new("output");
    let data = scratch.data();
    let (dv, _, avi) = write_fixtures(&scratch);
    let output = scratch.path().join("keep.mp4");
    fs::write(&output, b"keep").unwrap();
    intake_cli_fails(&data, json!({"action":"convert","source":dv,"output":output}));
    assert_eq!(fs::read(&output).unwrap(), b"keep");
    let packet = scratch.path().join("video_000000.bin");
    fs::write(&packet, b"clip").unwrap();
    intake_cli_fails(&data, json!({"action":"demux","source":avi,"output_dir":scratch.path()}));
    assert_eq!(fs::read(&packet).unwrap(), b"clip");
    assert!(!scratch.path().join("manifest.json").exists());
    let target = scratch.path().join("batch.mov");
    intake_cli_fails(&data, json!({"action":"remux","source":avi,"sources":[dv],"output":target}));
    assert!(!target.exists());
    let answer = intake_cli(&data, json!({"action":"remux","source_path":avi,"destination":target}));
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
        assert!(actions.iter().any(|value| value == action), "action {action} is declared");
    }
    let fields = control["fields"].as_array().expect("fields are listed");
    assert!(fields.iter().any(|field| field.as_str().unwrap_or("").starts_with("source:path")));
    assert!(fields.iter().any(|field| field.as_str().unwrap_or("").starts_with("output:path")));
    assert!(fields
        .iter()
        .any(|field| field.as_str().unwrap_or("").starts_with("container:choice:")));
    assert!(fields.iter().any(|field| field.as_str().unwrap_or("") == "preserve_timecode:bool"));

    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("the canonical JSON encodes");
    let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
    assert_eq!(stored, computed);
}
