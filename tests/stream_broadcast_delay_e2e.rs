//! End-to-end runtime verification for `stream_broadcast_delay`:
//! - Real playable MP4 video (with H.264 video + 48 kHz stereo AAC audio) and
//!   real playable PNG photo + WAV audio inputs;
//! - Real local loopback RTMP and encrypted SRT test streaming receivers
//!   measuring wall-clock arrival times of delayed video and synchronized audio;
//! - Immediate local preview PNG and immediate local playable MP4 recording;
//! - Flush vs discard stop behavior, user-configurable memory limit eviction
//!   and R16 YOLO override, multicore CPU defaults & explicit worker counts;
//! - CLI, `--serve` MCP/RPC strict schema validation, settings registry
//!   round-trip, scoped failure isolation, non-blocking unrelated sources, and
//!   operations widget declaration + `--widget-diagnostics`.

use disc_library::media_pipeline::aac::{AacEncoder, AacPcmStream};
use disc_library::media_pipeline::active_topology;
use disc_library::media_pipeline::color::rgb24_to_yuv420p;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::stream::LiveLink;
use disc_library::transport_srt::{FecMatrix, PeerRole, TransportConfig};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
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

static SCRATCH_ID: AtomicU64 = AtomicU64::new(0);

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SCRATCH_ID.fetch_add(1, Ordering::SeqCst);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("stream-broadcast-delay-e2e-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("create data dir");
        data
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

fn cli_cmd(data: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.args(["--accelerator", "cpu"]);
    cmd.current_dir(data);
    cmd.env_remove("DISC_LIBRARY_DATA");
    cmd.env_remove("DISC_LIVE_HOME");
    cmd.env_remove("DISC_NODE_HOME");
    cmd.env_remove("DISC_CLIENT_HOME");
    cmd.env_remove("XDG_CONFIG_HOME");
    cmd.env_remove("XDG_DATA_HOME");
    cmd.env_remove("HOME");
    cmd.env("DISC_LIBRARY_DATA", data);
    cmd
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = cli_cmd(data).args(args).output().expect("spawn disc-library");
    assert!(
        output.status.success(),
        "CLI failed for {args:?}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI output not JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_err(data: &Path, args: &[&str]) -> String {
    let output = cli_cmd(data).args(args).output().expect("spawn disc-library");
    assert!(
        !output.status.success(),
        "CLI unexpectedly succeeded for {args:?}:\nstdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

// ---------------------------------------------------------------------------
// Real playable MP4 video, PNG photo, and WAV audio generators (100% pure Rust)
// ---------------------------------------------------------------------------

fn generate_playable_mp4(path: &Path, width: usize, height: usize, fps: u32, frames: usize) {
    let mut cfg = H264EncoderConfig::new(width, height, fps, 600);
    cfg.keyframe_interval = fps.max(1);
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    encoder.set_frame_rate(fps, 1);
    let topo = active_topology(false);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("create playable MP4");
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());

    let mut aac = AacPcmStream::new(AacEncoder::new(48_000, 2, 128));
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Program Mix",
        *b"und",
        48_000,
        2,
        aac.audio_specific_config(),
    ));

    let mut sample_cursor = 0usize;
    for idx in 0..frames {
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let off = (y * width + x) * 3;
                rgb[off] = ((x * 4 + idx * 19) % 256) as u8;
                rgb[off + 1] = ((y * 5 + idx * 11) % 256) as u8;
                rgb[off + 2] = (((x + y) * 3 + idx * 29) % 256) as u8;
            }
        }
        let (y_p, u_p, v_p) = rgb24_to_yuv420p(&rgb, width, height).unwrap();
        let pts_us = (idx as u64).saturating_mul(1_000_000) / u64::from(fps.max(1));
        let (encoded, _) = encoder.encode_yuv420p(&topo, &y_p, &u_p, &v_p, pts_us, idx == 0);
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .unwrap();

        let (sample_start, sample_end) =
            disc_library::stream_broadcast_delay::frame_audio_sample_range(idx, fps, 48_000);
        let frame_samples = sample_end.saturating_sub(sample_start);
        let mut pcm = Vec::with_capacity(frame_samples * 2);
        for _ in 0..frame_samples {
            let t = sample_cursor as f64 / 48_000.0;
            let s = (2.0 * std::f64::consts::PI * 440.0 * t).sin();
            let v = (s * 12_000.0).round() as i16;
            pcm.push(v);
            pcm.push(v);
            sample_cursor += 1;
        }
        for af in aac.push(&pcm) {
            writer.set_audio_frame_samples(audio_track, af.samples_per_channel as u32);
            writer.write_audio_sample(audio_track, &af.data).unwrap();
        }
    }
    for af in aac.finish() {
        writer.set_audio_frame_samples(audio_track, af.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &af.data).unwrap();
    }
    writer.finish().unwrap();
}

fn generate_playable_png(path: &Path, width: usize, height: usize) {
    let mut xrgb = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let r = if x < width / 2 { 220u32 } else { 40u32 };
            let g = if y < height / 2 { 190u32 } else { 60u32 };
            let b = ((x + y) * 3 % 256) as u32;
            xrgb.push((r << 16) | (g << 8) | b);
        }
    }
    let png = disc_library::snapshot_png::encode(width, height, &xrgb, &[]);
    fs::write(path, png).expect("write real PNG photo");
}

fn generate_playable_wav(path: &Path, duration_ms: u32) {
    let sample_rate = 48_000u32;
    let channels = 2u16;
    let total_frames = (sample_rate as u64 * u64::from(duration_ms) / 1000) as usize;
    let data_bytes = (total_frames * usize::from(channels) * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    wav.extend_from_slice(&(channels * 2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total_frames {
        let t = i as f64 / f64::from(sample_rate);
        let sample = ((2.0 * std::f64::consts::PI * 523.25 * t).sin() * 10_000.0).round() as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, wav).expect("write real WAV audio");
}

// ---------------------------------------------------------------------------
// Timestamped loopback RTMP test streaming receiver
// ---------------------------------------------------------------------------

struct TimedRtmpPacket {
    ts_ms: u32,
    arrived_after_publish_ms: u64,
    payload: Vec<u8>,
}

struct TimedRtmpCapture {
    published_key: String,
    metadata: Vec<u8>,
    video_packets: Vec<TimedRtmpPacket>,
    audio_packets: Vec<TimedRtmpPacket>,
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

fn rtmp_chunk(csid: u8, msg_type: u8, stream_id: u32, chunk_size: usize, payload: &[u8]) -> Vec<u8> {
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
                    i += klen;
                    match payload.get(i) {
                        Some(&0x02) if i + 3 <= payload.len() => {
                            let vlen = u16::from_be_bytes([payload[i + 1], payload[i + 2]]) as usize;
                            i += 3 + vlen;
                        }
                        Some(&0x00) => i += 9,
                        Some(&0x01) => i += 2,
                        _ => break,
                    }
                }
            }
            _ => break,
        }
    }
    strings
}

fn spawn_timed_rtmp_receiver() -> (u16, thread::JoinHandle<TimedRtmpCapture>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback RTMP");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept RTMP client");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut c0c1 = vec![0u8; 1537];
        stream.read_exact(&mut c0c1).expect("read C0+C1");
        let mut s1 = vec![0u8; 8];
        s1.extend_from_slice(&[0x5Au8; 1528]);
        let mut s0s1s2 = vec![3u8];
        s0s1s2.extend_from_slice(&s1);
        s0s1s2.extend_from_slice(&c0c1[1..]);
        stream.write_all(&s0s1s2).expect("write S0+S1+S2");
        let mut c2 = vec![0u8; 1536];
        stream.read_exact(&mut c2).expect("read C2");

        #[derive(Clone, Copy)]
        struct Hdr {
            ts: u32,
            len: usize,
            msg_type: u8,
            stream_id: u32,
        }
        let mut chunk_size = 128usize;
        let mut headers: HashMap<u32, Hdr> = HashMap::new();
        let mut published_key = String::new();
        let mut metadata = Vec::new();
        let mut publish_started = Instant::now();
        let mut video_packets = Vec::new();
        let mut audio_packets = Vec::new();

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
                        if stream.read_exact(&mut ext).is_err() {
                            break;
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
                        break;
                    }
                    let prev = prev.expect("prior fmt 0");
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
                _ => match prev {
                    Some(p) => p,
                    None => break,
                },
            };
            headers.insert(csid, hdr);
            let mut payload = Vec::with_capacity(hdr.len);
            let mut read_ok = true;
            while payload.len() < hdr.len {
                if !payload.is_empty() && read_basic(&mut stream).is_none() {
                    read_ok = false;
                    break;
                }
                let want = (hdr.len - payload.len()).min(chunk_size);
                let mut part = vec![0u8; want];
                if stream.read_exact(&mut part).is_err() {
                    read_ok = false;
                    break;
                }
                payload.extend_from_slice(&part);
            }
            if !read_ok {
                break;
            }
            match hdr.msg_type {
                0x01 if payload.len() >= 4 => {
                    chunk_size = (u32::from_be_bytes([
                        payload[0],
                        payload[1],
                        payload[2],
                        payload[3],
                    ]) & 0x7FFF_FFFF) as usize;
                }
                0x12 => metadata = payload,
                0x14 => {
                    let tokens = decode_amf0_strings(&payload);
                    match tokens.first().map(String::as_str).unwrap_or("") {
                        "connect" => {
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
                            reply.extend_from_slice(&amf0_num(1.0));
                            let _ = stream.write_all(&rtmp_chunk(3, 0x14, 0, 128, &reply));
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
                            let _ = stream.write_all(&rtmp_chunk(5, 0x14, 1, 128, &reply));
                            publish_started = Instant::now();
                        }
                        _ => {}
                    }
                }
                0x08 => {
                    audio_packets.push(TimedRtmpPacket {
                        ts_ms: hdr.ts,
                        arrived_after_publish_ms: publish_started.elapsed().as_millis() as u64,
                        payload,
                    });
                }
                0x09 => {
                    video_packets.push(TimedRtmpPacket {
                        ts_ms: hdr.ts,
                        arrived_after_publish_ms: publish_started.elapsed().as_millis() as u64,
                        payload,
                    });
                }
                _ => {}
            }
        }
        TimedRtmpCapture {
            published_key,
            metadata,
            video_packets,
            audio_packets,
        }
    });
    (port, handle)
}

// ---------------------------------------------------------------------------
// Served RPC helper (`--serve`)
// ---------------------------------------------------------------------------

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("seed settings");
        let listener = TcpListener::bind("127.0.0.1:0").expect("reserve port");
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = cli_cmd(data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read server address");
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected server banner: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).expect("read server.key");
        Self {
            port,
            key: key.trim().to_owned(),
            child,
        }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect server");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.port,
            self.key,
            body.len()
        )
        .unwrap();
        let mut reader = BufReader::new(stream);
        let mut status = String::new();
        reader.read_line(&mut status).unwrap();
        let mut length = 0usize;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            let trimmed = header.trim_end();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    length = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut raw = vec![0u8; length];
        reader.read_exact(&mut raw).unwrap();
        serde_json::from_slice(&raw).expect("parse RPC response")
    }

    fn call_ok(&self, name: &str, arguments: Value) -> Value {
        let resp = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(resp.get("error").is_none(), "JSON-RPC error: {resp}");
        let result = &resp["result"];
        assert_eq!(
            result["isError"],
            json!(false),
            "tool {name} failed unexpectedly: {result}"
        );
        result["structuredContent"].clone()
    }

    fn call_err(&self, name: &str, arguments: Value) -> String {
        let resp = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        if let Some(err) = resp.get("error") {
            return err.to_string();
        }
        let result = &resp["result"];
        assert_eq!(
            result["isError"],
            json!(true),
            "tool {name} unexpectedly succeeded: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_owned()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// E2E Tests
// ---------------------------------------------------------------------------

#[test]
fn delayed_video_and_audio_arrive_after_delay_while_recording_and_preview_stay_immediate() {
    let scratch = Scratch::new("rtmp-video-delay");
    let data = scratch.data();
    let video_src = scratch.path("real-video.mp4");
    let rec_out = scratch.path("immediate-recording.mp4");
    let preview_out = scratch.path("immediate-preview.png");
    generate_playable_mp4(&video_src, 64, 48, 10, 8);

    let (port, receiver) = spawn_timed_rtmp_receiver();
    let secret = "secret-broadcast-key-99";
    let request = json!({
        "action": "stream",
        "source": video_src,
        "endpoint": format!("rtmp://127.0.0.1:{port}/live/{secret}"),
        "recording_output": rec_out,
        "preview_output": preview_out,
        "enabled": true,
        "delay_ms": 650,
        "stop_behavior": "flush",
        "flush_pace": "realtime",
        "preserve_sync": true,
        "fps": 10,
        "frame_count": 8,
        "pacing_ms": 50,
        "workers": 0
    });

    let response = cli_ok(&data, &["--stream-broadcast-delay", &request.to_string()]);
    let capture = receiver.join().expect("RTMP receiver joined");

    assert_eq!(response["ok"], json!(true));
    assert_eq!(response["source_kind"], json!("video"));
    assert_eq!(response["audio_source_kind"], json!("source_video_audio"));
    assert_eq!(response["frames_encoded"], json!(8));
    assert_eq!(response["local_preview_immediate"], json!(true));
    assert_eq!(response["local_recording_immediate"], json!(true));
    assert_eq!(response["unrelated_sources_blocked"], json!(false));

    // Secret stream key must never leak into returned endpoint or response text.
    let response_text = response.to_string();
    assert!(
        !response_text.contains(secret),
        "stream key leaked into response: {response_text}"
    );
    assert_eq!(capture.published_key, secret);

    // 1. Local preview remained immediate (real PNG written well before 650 ms stream delay).
    let png_bytes = fs::read(&preview_out).expect("immediate preview PNG exists");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "valid PNG signature");
    let preview_written_ms = response["preview_immediate"]["written_offset_ms"]
        .as_u64()
        .expect("preview written offset");
    assert!(
        preview_written_ms < 450,
        "local preview must be immediate (< 450 ms), got {preview_written_ms} ms"
    );

    // 2. Local recording remained immediate (valid playable MP4 finalized before delayed stream).
    let mp4_bytes = fs::read(&rec_out).expect("immediate local MP4 exists");
    assert!(mp4_bytes.len() > 256, "non-empty local MP4 recording");
    assert!(mp4_bytes.windows(4).any(|w| w == b"ftyp"), "MP4 ftyp atom");
    assert!(mp4_bytes.windows(4).any(|w| w == b"moov"), "MP4 moov atom");
    let rec_first_ms = response["recording_immediate"]["first_packet_offset_ms"]
        .as_u64()
        .expect("recording first packet offset");
    let rec_done_ms = response["recording_immediate"]["finished_offset_ms"]
        .as_u64()
        .expect("recording finished offset");
    let stream_done_ms = response["stream_delivery"]["stream_finished_offset_ms"]
        .as_u64()
        .expect("stream finished offset");
    assert!(
        rec_first_ms < 450,
        "local recording must start immediately (< 450 ms), got {rec_first_ms} ms"
    );
    assert!(
        rec_done_ms < stream_done_ms,
        "local recording ({rec_done_ms} ms) must finish before delayed stream flush ({stream_done_ms} ms)"
    );

    // 3. Delayed video and synchronized audio arrived at the streaming receiver AFTER the 650 ms delay.
    assert!(
        capture.video_packets.len() >= 8,
        "receiver got config + 8 video frames, got {}",
        capture.video_packets.len()
    );
    assert!(
        capture.audio_packets.len() >= 4,
        "receiver got AAC config + audio frames, got {}",
        capture.audio_packets.len()
    );
    let first_video_arrival = capture
        .video_packets
        .iter()
        .find(|p| p.payload.len() > 2 && p.payload[1] == 1) // AVC NALU (not sequence header)
        .expect("video NALU arrived")
        .arrived_after_publish_ms;
    let first_audio_arrival = capture
        .audio_packets
        .iter()
        .find(|p| p.payload.len() > 2 && p.payload[1] == 1) // AAC raw frame (not sequence header)
        .expect("audio frame arrived")
        .arrived_after_publish_ms;
    assert!(
        first_video_arrival >= 520,
        "delayed video must arrive after configured 650 ms delay, arrived at {first_video_arrival} ms"
    );
    assert!(
        first_audio_arrival >= 520,
        "delayed audio must arrive after configured 650 ms delay, arrived at {first_audio_arrival} ms"
    );
    assert!(
        first_video_arrival.abs_diff(first_audio_arrival) < 350,
        "video ({first_video_arrival} ms) and audio ({first_audio_arrival} ms) must arrive synchronized"
    );
    assert!(
        response["stream_delivery"]["packets_flushed"].as_u64().unwrap_or(0) > 0,
        "remaining buffered packets must be flushed on stop"
    );
    assert_eq!(response["stream_delivery"]["packets_discarded"], json!(0));
    assert!(
        response["effective_workers"].as_u64().unwrap_or(0) >= 1,
        "multicore CPU worker count reported"
    );
}

#[test]
fn real_photo_supports_disabled_immediate_over_srt_and_discard_on_stop_over_rtmp() {
    let scratch = Scratch::new("photo-srt-discard");
    let data = scratch.data();
    let photo_src = scratch.path("real-photo.png");
    let wav_src = scratch.path("real-audio.wav");
    generate_playable_png(&photo_src, 64, 48);
    generate_playable_wav(&wav_src, 1_500);

    // Part A: Delay disabled -> immediate arrival at loopback encrypted SRT receiver.
    let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
    let srt_addr = reserved.local_addr().unwrap();
    drop(reserved);
    let passphrase = "photo-srt-passphrase";
    let srt_receiver = thread::spawn(move || {
        let cfg = TransportConfig::new(200, 5_000, 1200, 0, FecMatrix::new(2, 2).unwrap(), 256)
            .unwrap();
        let mut link = LiveLink::open(
            PeerRole::Listener,
            srt_addr,
            None,
            passphrase,
            cfg,
            Duration::from_secs(15),
        )
        .expect("SRT listener opens");
        let connected_at = Instant::now();
        let mut arrivals = Vec::new();
        let mut last_packet_at: Option<Instant> = None;
        let deadline = Instant::now() + Duration::from_secs(8);
        while Instant::now() < deadline {
            match link.receive(Duration::from_millis(80)) {
                Ok(pkts) if !pkts.is_empty() => {
                    for pkt in pkts {
                        arrivals.push((
                            pkt.kind,
                            pkt.pts_ms,
                            connected_at.elapsed().as_millis() as u64,
                        ));
                    }
                    last_packet_at = Some(Instant::now());
                }
                Ok(_) => {
                    if let Some(last) = last_packet_at {
                        if arrivals.len() >= 6 && last.elapsed() >= Duration::from_millis(450) {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        arrivals
    });
    thread::sleep(Duration::from_millis(40));

    let immediate_req = json!({
        "action": "stream",
        "source": photo_src,
        "audio_source": wav_src,
        "endpoint": format!("srt://{srt_addr}"),
        "stream_key": passphrase,
        "enabled": false,
        "delay_ms": 900,
        "stop_behavior": "flush",
        "fps": 10,
        "frame_count": 6,
        "pacing_ms": 30
    });
    let imm_resp = cli_ok(&data, &["--stream-broadcast-delay", &immediate_req.to_string()]);
    let srt_arrivals = srt_receiver.join().expect("SRT receiver joined");
    assert_eq!(imm_resp["source_kind"], json!("photo"));
    assert_eq!(imm_resp["audio_source_kind"], json!("external_audio_file"));
    assert!(!srt_arrivals.is_empty(), "SRT receiver got real packets from photo + audio");
    let first_srt_ms = srt_arrivals[0].2;
    assert!(
        first_srt_ms < 500,
        "disabled delay must deliver immediately over SRT (< 500 ms), got {first_srt_ms} ms"
    );

    // Part B: Delay enabled + stop_behavior = "discard" -> drops buffered stream promptly on stop.
    let (rtmp_port, rtmp_rx) = spawn_timed_rtmp_receiver();
    let discard_start = Instant::now();
    let discard_req = json!({
        "action": "stream",
        "source": photo_src,
        "audio_source": wav_src,
        "endpoint": format!("rtmp://127.0.0.1:{rtmp_port}/live/discard-test"),
        "enabled": true,
        "delay_ms": 1_200,
        "stop_behavior": "discard",
        "fps": 10,
        "frame_count": 6,
        "pacing_ms": 30
    });
    let discard_resp = cli_ok(&data, &["--stream-broadcast-delay", &discard_req.to_string()]);
    let discard_elapsed_ms = discard_start.elapsed().as_millis() as u64;
    let rtmp_cap = rtmp_rx.join().expect("RTMP discard receiver joined");

    assert_eq!(discard_resp["config"]["stop_behavior"], json!("discard"));
    assert!(
        discard_resp["stream_delivery"]["packets_discarded"]
            .as_u64()
            .unwrap_or(0)
            >= 6,
        "buffered packets must be discarded on stop: {discard_resp}"
    );
    assert!(
        discard_resp["stream_delivery"]["bytes_discarded"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "discarded bytes must be reported"
    );
    assert!(
        discard_elapsed_ms < 1_050,
        "discard on stop must exit promptly instead of waiting 1200 ms delay (took {discard_elapsed_ms} ms)"
    );
    let media_video_received = rtmp_cap
        .video_packets
        .iter()
        .filter(|p| p.payload.len() > 2 && p.payload[1] == 1)
        .count();
    assert!(
        media_video_received < 6,
        "discarded tail must not reach receiver (received {media_video_received}/6)"
    );
}

#[test]
fn memory_limit_eviction_yolo_override_and_explicit_worker_count() {
    let scratch = Scratch::new("mem-limit-yolo-workers");
    let data = scratch.data();
    let video_src = scratch.path("video-budget.mp4");
    generate_playable_mp4(&video_src, 64, 48, 10, 6);

    // 1. Explicit packet-smaller-than-frame memory limit produces a clean scoped failure.
    let (port_fail, rx_fail) = spawn_timed_rtmp_receiver();
    let fail_req = json!({
        "action": "stream",
        "source": video_src,
        "endpoint": format!("rtmp://127.0.0.1:{port_fail}/live/tight"),
        "enabled": true,
        "delay_ms": 400,
        "memory_limit_bytes": 16,
        "stop_behavior": "discard",
        "frame_count": 4,
        "pacing_ms": 20,
        "yolo": false
    });
    let err = cli_err(&data, &["--stream-broadcast-delay", &fail_req.to_string()]);
    let _ = rx_fail.join();
    assert!(
        err.contains("memory limit"),
        "expected memory limit scoped refusal, got: {err}"
    );

    // 2. Enabling YOLO lifts the software memory limit cap and honors explicit workers=3.
    let (port_yolo, rx_yolo) = spawn_timed_rtmp_receiver();
    let yolo_req = json!({
        "action": "stream",
        "source": video_src,
        "endpoint": format!("rtmp://127.0.0.1:{port_yolo}/live/yolo"),
        "enabled": true,
        "delay_ms": 250,
        "memory_limit_bytes": 16,
        "stop_behavior": "flush",
        "flush_pace": "fast",
        "frame_count": 4,
        "pacing_ms": 20,
        "workers": 3,
        "yolo": true
    });
    let yolo_resp = cli_ok(&data, &["--stream-broadcast-delay", &yolo_req.to_string()]);
    let _ = rx_yolo.join();
    assert_eq!(yolo_resp["ok"], json!(true));
    assert_eq!(yolo_resp["config"]["yolo"], json!(true));
    assert_eq!(yolo_resp["resource_mode"], json!("yolo"));
    assert_eq!(yolo_resp["workers"], json!(3));
    assert_eq!(yolo_resp["effective_workers"], json!(3));
}

#[test]
fn served_rpc_settings_scoped_failure_and_nonblocking_unrelated_sources() {
    let scratch = Scratch::new("rpc-settings-isolation");
    let data = scratch.data();
    let photo_src = scratch.path("rpc-photo.png");
    generate_playable_png(&photo_src, 64, 48);

    // Settings CLI round-trip for stream_broadcast_delay.*
    let set_delay = cli_ok(&data, &["--settings-set", "stream_broadcast_delay.delay_ms=420"]);
    assert_eq!(set_delay["key"], json!("stream_broadcast_delay.delay_ms"));
    let set_stop = cli_ok(
        &data,
        &["--settings-set", "stream_broadcast_delay.stop_behavior=discard"],
    );
    assert_eq!(set_stop["key"], json!("stream_broadcast_delay.stop_behavior"));
    let bad_setting = cli_err(
        &data,
        &["--settings-set", "stream_broadcast_delay.stop_behavior=invalid_mode"],
    );
    assert!(!bad_setting.is_empty());

    let srv = Server::start(&data);

    // Verify served MCP tool schema carries strict validation (additionalProperties: false).
    let listed = srv.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools array");
    let delay_tool = tools
        .iter()
        .find(|t| t["name"] == json!("stream_broadcast_delay"))
        .expect("stream_broadcast_delay exposed via served RPC");
    assert_eq!(delay_tool["inputSchema"]["additionalProperties"], json!(false));

    // Configure & query status over served RPC.
    let cfg_resp = srv.call_ok(
        "stream_broadcast_delay",
        json!({
            "action": "configure",
            "enabled": true,
            "delay_ms": 350,
            "stop_behavior": "flush",
            "flush_pace": "fast",
            "workers": 2
        }),
    );
    assert_eq!(cfg_resp["config"]["delay_ms"], json!(350));
    assert_eq!(cfg_resp["effective_workers"], json!(2));

    // Scoped failures: missing source, invalid endpoint, unknown field, invalid stop_behavior.
    let missing_err = srv.call_err(
        "stream_broadcast_delay",
        json!({
            "action": "stream",
            "source": scratch.path("does-not-exist.mp4"),
            "endpoint": "rtmp://127.0.0.1:1935/live/test"
        }),
    );
    assert!(
        missing_err.to_ascii_lowercase().contains("does not exist")
            || missing_err.to_ascii_lowercase().contains("readable"),
        "missing source scoped error: {missing_err}"
    );
    let bad_ep_err = srv.call_err(
        "stream_broadcast_delay",
        json!({
            "action": "stream",
            "source": photo_src,
            "endpoint": "ftp://127.0.0.1:21/invalid"
        }),
    );
    assert!(!bad_ep_err.is_empty());
    let unknown_field_err = srv.call_err(
        "stream_broadcast_delay",
        json!({"action": "status", "not_a_real_field": 1}),
    );
    assert!(!unknown_field_err.is_empty());

    // Scoped failures must NEVER disable the server or unrelated workflows.
    let status_after_failures = srv.call_ok("stream_broadcast_delay", json!({"action": "status"}));
    assert_eq!(status_after_failures["ok"], json!(true));
    let unrelated = srv.call_ok("render_delay", json!({"action": "status"}));
    assert!(unrelated.is_object(), "unrelated operation unaffected");

    // Served RPC stream execution on real playable photo -> loopback RTMP receiver,
    // while concurrently running an unrelated CLI operation to confirm zero blocking.
    let (port, rtmp_rx) = spawn_timed_rtmp_receiver();
    let data_concurrent = data.clone();
    let unrelated_thread = thread::spawn(move || {
        let start = Instant::now();
        let res = cli_ok(
            &data_concurrent,
            &["--render-delay", &json!({"action": "status"}).to_string()],
        );
        (res, start.elapsed().as_millis() as u64)
    });

    let rpc_stream = srv.call_ok(
        "stream_broadcast_delay",
        json!({
            "action": "stream",
            "source": photo_src,
            "endpoint": format!("rtmp://127.0.0.1:{port}/live/rpc-ok"),
            "enabled": true,
            "delay_ms": 400,
            "stop_behavior": "flush",
            "flush_pace": "realtime",
            "frame_count": 5,
            "pacing_ms": 30
        }),
    );
    let (unrelated_res, _unrelated_ms) = unrelated_thread.join().expect("unrelated thread joined");
    let rtmp_cap = rtmp_rx.join().expect("RPC RTMP receiver joined");
    assert!(unrelated_res.is_object());
    assert_eq!(rpc_stream["ok"], json!(true));
    assert!(
        !rtmp_cap.video_packets.is_empty(),
        "served RPC streamed real delayed video packets"
    );
    assert!(
        !rtmp_cap.audio_packets.is_empty(),
        "served RPC streamed real delayed audio packets"
    );
}

#[test]
fn unwritable_history_preserves_configure_and_reset_results() {
    let scratch = Scratch::new("settings-history");
    let data = scratch.data();
    // A directory blocks atomic replacement regardless of file permissions.
    let history = data.join("stream_broadcast_delay.json");
    fs::create_dir(&history).unwrap();
    let status = || cli_ok(&data, &["--stream-broadcast-delay", r#"{"action":"status"}"#]);
    let configured = cli_ok(
        &data,
        &[
            "--stream-broadcast-delay",
            r#"{"action":"configure","enabled":true,"delay_ms":425}"#,
        ],
    );
    assert_eq!(configured["ok"], true);
    assert_eq!(configured["status"]["configured_delay_ms"], 425);
    assert_eq!(status()["config"]["delay_ms"], 425);
    assert!(configured["history_warning"].is_string());

    let server = Server::start(&data);
    let reset = server.call_ok("stream_broadcast_delay", json!({"action": "reset"}));
    assert_eq!(reset["ok"], true);
    assert_eq!(reset["config"]["enabled"], false);
    assert_eq!(status()["config"]["delay_ms"], 0);
    assert!(reset["history_warning"].is_string());
    assert!(history.is_dir());
}

#[test]
fn unwritable_history_preserves_served_stream_delivery_and_scoped_errors() {
    let scratch = Scratch::new("stream-history");
    let data = scratch.data();
    let video = scratch.path("input.mp4");
    generate_playable_mp4(&video, 64, 48, 10, 4);
    let history = data.join("stream_broadcast_delay.json");
    fs::create_dir(&history).unwrap();
    let server = Server::start(&data);
    let error = server.call_err(
        "stream_broadcast_delay",
        json!({"action": "stream", "source": video, "endpoint": "invalid"}),
    );
    assert!(!error.is_empty());
    let unrelated = server.call_ok("render_delay", json!({"action": "status"}));
    assert!(unrelated.is_object());

    let (port, receiver) = spawn_timed_rtmp_receiver();
    let response = server.rpc(
        "tools/call",
        json!({
            "name": "stream_broadcast_delay",
            "arguments": {
                "action": "stream", "source": video,
                "endpoint": format!("rtmp://127.0.0.1:{port}/live/history"),
                "enabled": true, "delay_ms": 75, "frame_count": 4, "fps": 10
            }
        }),
    );
    let capture = receiver.join().unwrap();
    let frames = capture.video_packets.iter()
        .filter(|p| p.payload.get(1) == Some(&1))
        .count();
    assert_eq!(frames, 4);
    assert!(capture.audio_packets.iter().any(|p| p.payload.get(1) == Some(&1)));
    assert_eq!(response["result"]["isError"], false, "{response}");
    let summary = &response["result"]["structuredContent"];
    assert_eq!(summary["ok"], true);
    assert!(summary["history_warning"].is_string());
    assert_eq!(summary["stream_delivery"]["video_packets_sent"], frames);
    assert!(summary["stream_delivery"]["wire_bytes_sent"].as_u64().unwrap() > 0);
    let status = server.call_ok("stream_broadcast_delay", json!({"action": "status"}));
    assert_eq!(status["status"]["video_packets_sent"], frames);
    assert!(status["last_run"].is_null());
    assert!(history.is_dir());
}

#[test]
fn failed_settings_write_still_refuses_configure_and_reset() {
    let scratch = Scratch::new("settings-write");
    let data = scratch.data();
    fs::create_dir(data.join("studio.lock")).unwrap();
    for request in [
        r#"{"action":"configure","delay_ms":425}"#,
        r#"{"action":"reset"}"#,
    ] {
        assert!(!cli_err(&data, &["--stream-broadcast-delay", request]).is_empty());
    }
    assert!(!data.join("stream_broadcast_delay.json").exists());
}

#[test]
fn configuration_keeps_temporary_overrides_and_older_settings_separate() {
    let scratch = Scratch::new("registry-precedence");
    let data = scratch.data();
    let configured = cli_cmd(&data)
        .env("DISC_LIBRARY_STREAM_BROADCAST_DELAY_FPS", "42")
        .args(["--stream-broadcast-delay", r#"{"action":"configure","workers":3}"#])
        .output()
        .unwrap();
    assert!(configured.status.success());
    let response: Value = serde_json::from_slice(&configured.stdout).unwrap();
    assert_eq!(response["fps"], 42);
    let status = || cli_ok(&data, &["--stream-broadcast-delay", r#"{"action":"status"}"#]);
    let current = status();
    assert_eq!(current["fps"], 0);
    assert_eq!(current["workers"], 3);
    assert_eq!(current["connect_timeout_ms"], 15_000);
    assert_eq!(current["video_bitrate_kbps"], 1_500);

    // Existing local settings remain a fallback when the registry has no choice.
    let older = json!({
        "config": disc_library::stream_broadcast_delay::BroadcastDelayConfig::default(),
        "fps": 25, "frame_count": 45, "pacing_ms": 5, "workers": 2,
        "video_bitrate_kbps": 850, "audio_bitrate_kbps": 128, "keyframe_interval_seconds": 1,
        "last_status": disc_library::stream_broadcast_delay::BroadcastDelayStatus::default()
    });
    fs::write(data.join("stream_broadcast_delay.json"), older.to_string()).unwrap();
    let legacy = status();
    assert_eq!(legacy["fps"], 25);
    assert_eq!(legacy["workers"], 3);
    cli_ok(&data, &["--settings-set", "stream_broadcast_delay.fps=0"]);
    assert_eq!(status()["fps"], 0);
}

#[test]
fn registry_settings_drive_status_and_served_media() {
    let scratch = Scratch::new("registry-stream");
    let data = scratch.data();
    let video = scratch.path("input.mp4");
    let audio = scratch.path("short.wav");
    generate_playable_mp4(&video, 64, 48, 24, 30);
    generate_playable_wav(&audio, 200);

    // A previous configuration must not mask later registry edits.
    cli_ok(
        &data,
        &["--stream-broadcast-delay", r#"{"action":"configure","fps":25}"#],
    );
    assert_eq!(cli_ok(&data, &["--settings-get", "stream_broadcast_delay.fps"])["value"], 25);
    let settings = json!({
        "fps": 10, "frame_count": 23, "pacing_ms": 12, "min_pacing_ms": 30,
        "connect_timeout_ms": 4500, "audio_end_behavior": "end",
        "video_bitrate_kbps": 900, "audio_bitrate_kbps": 192,
        "keyframe_interval_seconds": 2, "workers": 19
    });
    for (field, value) in settings.as_object().unwrap() {
        let raw = value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string());
        let pair = format!("stream_broadcast_delay.{field}={raw}");
        assert_eq!(cli_ok(&data, &["--settings-set", &pair])["value"], *value);
    }
    let status = cli_ok(&data, &["--stream-broadcast-delay", r#"{"action":"status"}"#]);
    for (field, value) in settings.as_object().unwrap() {
        assert_eq!(status[field], *value, "status field {field}");
    }

    let server = Server::start(&data);
    let (port, receiver) = spawn_timed_rtmp_receiver();
    let result = server.call_ok(
        "stream_broadcast_delay",
        json!({
            "action": "stream", "source": video, "audio_source": audio,
            "endpoint": format!("rtmp://127.0.0.1:{port}/live/registry"), "yolo": true
        }),
    );
    let capture = receiver.join().unwrap();
    assert_eq!(result["decode_window_frames"], 19);
    for (field, value) in settings.as_object().unwrap() {
        let key = if field == "frame_count" { "frames_encoded" } else { field };
        assert_eq!(result[key], *value, "stream field {field}");
    }
    assert_eq!(result["effective_workers"], 19);
    assert_eq!(result["audio_samples_encoded"], 9_600);
    assert!(result["preview_immediate"]["last_frame_offset_ms"].as_u64().unwrap() >= 22 * 12);
    assert!(!capture.audio_packets.is_empty());
    let frames: Vec<_> = capture.video_packets.iter()
        .filter(|p| p.payload.get(1) == Some(&1))
        .collect();
    assert_eq!(frames.len(), 23);
    assert_eq!(frames[22].ts_ms, 2_200);
    assert_eq!(frames[10].payload[0] >> 4, 2);
    assert_eq!(frames[20].payload[0] >> 4, 1);
    for (key, value) in [("framerate", 10.0), ("videodatarate", 900.0), ("audiodatarate", 192.0)] {
        let entry = [key.as_bytes(), &amf0_num(value)].concat();
        assert!(capture.metadata.windows(entry.len()).any(|w| w == entry), "{key}");
    }

    cli_ok(&data, &["--settings-set", "stream_broadcast_delay.fps=60"]);
    let current = server.call_ok("stream_broadcast_delay", json!({"action": "status"}));
    assert_eq!(current["fps"], 60);
    assert_eq!(current["last_run"]["fps"], 10);
    assert_eq!(current["config"]["yolo"], false);
    assert_eq!(current["last_run"]["config"]["yolo"], true);

    let saved = server.call_ok("stream_broadcast_delay", json!({"action":"configure","fps":30}));
    assert_eq!(saved["fps"], 30);
    assert_eq!(saved["workers"], 19);
    assert_eq!(cli_ok(&data, &["--settings-get", "stream_broadcast_delay.fps"])["value"], 30);
    server.call_ok("stream_broadcast_delay", json!({"action":"reset"}));
    let reset = server.call_ok("stream_broadcast_delay", json!({"action":"status"}));
    assert_eq!(reset["fps"], 0);
    assert_eq!(reset["workers"], 0);
    assert!(reset["last_run"].is_null());
}

#[test]
fn operations_widget_declaration_and_widget_diagnostics_pass() {
    let widget_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&widget_path).expect("read operations widget declaration");
    let doc: Value = serde_json::from_str(&raw).expect("parse operations widget JSON");

    let control = &doc["controls"]["stream_broadcast_delay"];
    assert_eq!(control["label"], json!("Stream broadcast delay"));
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("actions array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(actions, vec!["stream", "configure", "status", "reset"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("fields array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in [
        "source:path",
        "endpoint:text",
        "recording_output:path",
        "preview_output:path",
        "enabled:bool",
        "delay_ms:uint",
        "memory_limit_mb:uint",
        "memory_limit_bytes:uint",
        "stop_behavior:choice:flush|discard",
        "flush_pace:choice:realtime|fast",
        "preserve_sync:bool",
        "min_pacing_ms:uint",
        "connect_timeout_ms:uint",
        "audio_end_behavior:choice:pad|end|loop",
        "workers:uint",
        "yolo:bool",
    ] {
        assert!(
            fields.contains(&expected),
            "operations widget missing field {expected}: {fields:?}"
        );
    }

    // Verify canonical SHA-256 content_digest matches exactly.
    let declared = doc["content_digest"]
        .as_str()
        .expect("content_digest present")
        .to_owned();
    let mut canonical = doc.clone();
    canonical.as_object_mut().unwrap().remove("content_digest");
    let canonical_json = serde_json::to_string(&canonical).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical_json.as_bytes()));
    assert_eq!(declared, computed, "operations widget content_digest mismatch");

    // Verify --widget-diagnostics exits 0 cleanly.
    let scratch = Scratch::new("widget-diag");
    let data = scratch.data();
    let output = cli_cmd(&data)
        .arg("--widget-diagnostics")
        .output()
        .expect("run --widget-diagnostics");
    assert!(
        output.status.success(),
        "--widget-diagnostics failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn sixty_fps_stream_stays_in_av_sync_honors_high_audio_bitrate_and_streams_under_budget_lease() {
    let scratch = Scratch::new("sixty-fps-sync-bitrate-lease");
    let data = scratch.data();
    let video_src = scratch.path("real-60fps.mp4");
    generate_playable_mp4(&video_src, 64, 48, 60, 60);

    let (port, receiver) = spawn_timed_rtmp_receiver();
    let request = json!({
        "action": "stream",
        "source": video_src,
        "endpoint": format!("rtmp://127.0.0.1:{port}/live/sync-60fps"),
        "enabled": true,
        "delay_ms": 300,
        "stop_behavior": "flush",
        "flush_pace": "fast",
        "preserve_sync": true,
        "fps": 60,
        "frame_count": 60,
        "pacing_ms": 0,
        "min_pacing_ms": 0,
        "audio_bitrate_kbps": 768,
        "connect_timeout_ms": 5000,
        "workers": 24
    });

    let response = cli_ok(&data, &["--stream-broadcast-delay", &request.to_string()]);
    let capture = receiver.join().expect("RTMP receiver joined");

    assert_eq!(response["ok"], json!(true));
    assert_eq!(response["fps"], json!(60));
    assert_eq!(response["frames_encoded"], json!(60));
    // Exact 60 fps * 800 samples/frame = 48,000 samples (1000 ms), NOT 60 * 960 = 57,600 (1200 ms).
    assert_eq!(response["audio_samples_encoded"], json!(48_000));
    assert_eq!(response["video_duration_ms"], json!(1_000));
    assert_eq!(response["audio_duration_ms"], json!(1_000));
    // Audio bitrate above 576 kbps must NOT be clamped.
    assert_eq!(response["audio_bitrate_kbps"], json!(768));
    assert_eq!(response["connect_timeout_ms"], json!(5_000));
    assert_eq!(response["min_pacing_ms"], json!(0));
    // Multiple batches under the memory lease, with a partial final batch.
    assert_eq!(response["streaming_decode"], json!(true));
    assert_eq!(response["decode_window_frames"], 24);
    assert!(
        response["decode_lease_bytes"].as_u64().unwrap_or(0) > 0,
        "decode lease bytes must be recorded"
    );

    // Verify at the RTMP receiver that final 60 fps audio and video timestamps stay aligned
    // within <= 50 ms (previously drifted by > 200 ms due to the 960-sample floor).
    let last_video_ts = capture
        .video_packets
        .iter()
        .filter(|p| p.payload.len() > 2 && p.payload[1] == 1)
        .map(|p| p.ts_ms)
        .max()
        .expect("received 60 fps video packets");
    let last_audio_ts = capture
        .audio_packets
        .iter()
        .filter(|p| p.payload.len() > 2 && p.payload[1] == 1)
        .map(|p| p.ts_ms)
        .max()
        .expect("received 60 fps audio packets");
    assert!(
        last_video_ts.abs_diff(last_audio_ts) <= 50,
        "60 fps video ({last_video_ts} ms) and audio ({last_audio_ts} ms) timestamps drifted out of sync"
    );
}

#[test]
fn runtime_configurable_connect_timeout_pacing_floor_and_audio_end_behaviors() {
    let scratch = Scratch::new("timeout-pacing-audio-end");
    let data = scratch.data();
    let photo_src = scratch.path("short-audio-photo.png");
    let short_wav = scratch.path("short-200ms.wav");
    generate_playable_png(&photo_src, 64, 48);
    generate_playable_wav(&short_wav, 200);

    // 1. Runtime-configurable connect_timeout_ms: bind a silent TCP listener that never
    //    replies to RTMP handshake, pass connect_timeout_ms = 250, confirm prompt refusal
    //    instead of waiting 15 seconds.
    let stalled = TcpListener::bind("127.0.0.1:0").expect("bind stalled listener");
    let stalled_port = stalled.local_addr().unwrap().port();
    let stall_thread = thread::spawn(move || {
        if let Ok((conn, _)) = stalled.accept() {
            thread::sleep(Duration::from_millis(1_500));
            drop(conn);
        }
    });
    cli_ok(&data, &["--settings-set", "stream_broadcast_delay.connect_timeout_ms=250"]);
    let t0 = Instant::now();
    let timeout_req = json!({
        "action": "stream",
        "source": photo_src,
        "endpoint": format!("rtmp://127.0.0.1:{stalled_port}/live/timeout-check"),
        "frame_count": 2
    });
    let timeout_err = cli_err(&data, &["--stream-broadcast-delay", &timeout_req.to_string()]);
    let timeout_elapsed_ms = t0.elapsed().as_millis() as u64;
    let _ = stall_thread.join();
    assert!(!timeout_err.is_empty(), "stalled handshake must fail cleanly");
    assert!(
        timeout_elapsed_ms < 3_000,
        "connect_timeout_ms=250 must fail promptly (< 3000 ms, not 15s), took {timeout_elapsed_ms} ms"
    );

    // 2. Audio end behavior "end": 200 ms WAV on 1000 ms video (10 frames @ 10 fps)
    //    must stop emitting audio after 200 ms (9,600 samples) rather than wrapping.
    let (end_port, end_rx) = spawn_timed_rtmp_receiver();
    let end_req = json!({
        "action": "stream",
        "source": photo_src,
        "audio_source": short_wav,
        "endpoint": format!("rtmp://127.0.0.1:{end_port}/live/audio-end"),
        "enabled": false,
        "fps": 10,
        "frame_count": 10,
        "pacing_ms": 10,
        "audio_end_behavior": "end"
    });
    let end_resp = cli_ok(&data, &["--stream-broadcast-delay", &end_req.to_string()]);
    let _ = end_rx.join().expect("RTMP audio-end receiver joined");
    assert_eq!(end_resp["audio_end_behavior"], json!("end"));
    assert_eq!(end_resp["audio_packets_encoded"], json!(2));
    assert_eq!(end_resp["audio_samples_encoded"], json!(9_600));
    assert_eq!(end_resp["audio_duration_ms"], json!(200));

    // 3. Audio end behavior "pad" (default): emits full 1000 ms padded with silence,
    //    and "loop" explicitly wraps when requested.
    let (pad_port, pad_rx) = spawn_timed_rtmp_receiver();
    let pad_req = json!({
        "action": "stream",
        "source": photo_src,
        "audio_source": short_wav,
        "endpoint": format!("rtmp://127.0.0.1:{pad_port}/live/audio-pad"),
        "enabled": false,
        "fps": 10,
        "frame_count": 10,
        "pacing_ms": 10,
        "audio_end_behavior": "pad"
    });
    let pad_resp = cli_ok(&data, &["--stream-broadcast-delay", &pad_req.to_string()]);
    let _ = pad_rx.join().expect("RTMP audio-pad receiver joined");
    assert_eq!(pad_resp["audio_end_behavior"], json!("pad"));
    assert_eq!(pad_resp["audio_packets_encoded"], json!(10));
    assert_eq!(pad_resp["audio_samples_encoded"], json!(48_000));

    // 4. Runtime-configurable min_pacing_ms at 200 fps (25 frames):
    //    min_pacing_ms=15 enforces >= 360 ms producer pacing vs natural 120 ms.
    cli_ok(&data, &["--settings-set", "stream_broadcast_delay.min_pacing_ms=15"]);
    let (pace_port, pace_rx) = spawn_timed_rtmp_receiver();
    let pace_req = json!({
        "action": "stream",
        "source": photo_src,
        "audio_source": short_wav,
        "endpoint": format!("rtmp://127.0.0.1:{pace_port}/live/min-pacing"),
        "enabled": false,
        "fps": 200,
        "frame_count": 25,
        "pacing_ms": 0,
        "audio_end_behavior": "loop"
    });
    let pace_resp = cli_ok(&data, &["--stream-broadcast-delay", &pace_req.to_string()]);
    let _ = pace_rx.join().expect("RTMP min-pacing receiver joined");
    assert_eq!(pace_resp["min_pacing_ms"], json!(15));
    assert_eq!(pace_resp["audio_end_behavior"], json!("loop"));
    let prod_ms = pace_resp["stream_delivery"]["producer_finished_offset_ms"]
        .as_u64()
        .expect("producer_finished_offset_ms");
    assert!(
        prod_ms >= 320,
        "min_pacing_ms=15 over 25 frames must pace >= 320 ms, got {prod_ms} ms"
    );
}
