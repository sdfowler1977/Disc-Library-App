//! End-to-end verification of OBS-style desktop audio loopback across core,
//! streaming WAV/RF64 output, R16 resource modes (including uncapped YOLO),
//! session lifecycle, Windows device metadata, CLI, served MCP/JSON-RPC,
//! settings registry, and the operations widget contract.

use disc_library::desktop_audio_loopback::{
    capture_to_file, clear_studio_source, parse_wav_header, resolve_chunk_frames,
    resolve_queue_limit_samples, resolve_write_buffer_bytes, session_status, start_with_source,
    stop_session, CaptureRequest, CaptureSource, StreamingWavWriter, WavFormatMode,
};
use disc_library::memory_budget::ResourceMode;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(windows)]
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Test-only deterministic audio source for offline writer/RF64/session-lifecycle tests.
/// Production builds never expose a synthetic capture source.
struct TestToneSource {
    buffer: Vec<f32>,
    rate: u32,
    channels: u16,
    position: AtomicUsize,
    captured_frames: AtomicU64,
    chunk_frames: usize,
    sample_limit: AtomicUsize,
    description: String,
}

impl TestToneSource {
    fn tone(seconds: f32, rate: u32, channels: u16, frequency: f32, amplitude: f32) -> Self {
        let frames = (rate as f32 * seconds).round().max(1.0) as usize;
        let mut buffer = Vec::with_capacity(frames * channels as usize);
        for frame in 0..frames {
            let t = frame as f32 / rate as f32;
            let value = (2.0 * std::f32::consts::PI * frequency * t).sin() * amplitude;
            for _ in 0..channels {
                buffer.push(value);
            }
        }
        Self {
            buffer,
            rate,
            channels,
            position: AtomicUsize::new(0),
            captured_frames: AtomicU64::new(0),
            chunk_frames: 1_024,
            sample_limit: AtomicUsize::new(0),
            description: format!("test tone ({channels} ch @ {rate} Hz)"),
        }
    }

    fn multichannel_tones(
        seconds: f32,
        rate: u32,
        channels: u16,
        base_frequency: f32,
        amplitude: f32,
    ) -> Self {
        let ch = channels.max(1) as usize;
        let frames = (rate as f32 * seconds).round().max(1.0) as usize;
        let mut buffer = Vec::with_capacity(frames * ch);
        for frame in 0..frames {
            let t = frame as f32 / rate as f32;
            for c in 0..ch {
                let freq = base_frequency * (c + 1) as f32;
                let scale = amplitude * (1.0 - (c as f32 * 0.08)).max(0.2);
                buffer.push((2.0 * std::f32::consts::PI * freq * t).sin() * scale);
            }
        }
        Self {
            buffer,
            rate,
            channels: channels.max(1),
            position: AtomicUsize::new(0),
            captured_frames: AtomicU64::new(0),
            chunk_frames: 1_024,
            sample_limit: AtomicUsize::new(0),
            description: format!("test multichannel ({} ch @ {rate} Hz)", channels.max(1)),
        }
    }

    fn with_chunk_frames(mut self, chunk_frames: usize) -> Self {
        self.chunk_frames = chunk_frames.max(1);
        self
    }
}

impl CaptureSource for TestToneSource {
    fn read(&self) -> Result<Vec<f32>, String> {
        let channels = usize::from(self.channels.max(1));
        let total_frames = self.buffer.len() / channels;
        let mut out = Vec::with_capacity(self.chunk_frames * channels);
        for _ in 0..self.chunk_frames {
            let index = self.position.fetch_add(1, Ordering::Relaxed) % total_frames;
            out.extend_from_slice(&self.buffer[index * channels..(index + 1) * channels]);
        }
        let limit = self.sample_limit.load(Ordering::Acquire);
        if limit > 0 && out.len() > limit {
            return Err("desktop audio queue overflow".into());
        }
        self.captured_frames
            .fetch_add(self.chunk_frames as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn frames_captured(&self) -> u64 {
        self.captured_frames.load(Ordering::Relaxed)
    }
    fn is_running(&self) -> bool {
        true
    }
    fn sample_rate(&self) -> u32 {
        self.rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }
    fn describe(&self) -> String {
        self.description.clone()
    }
    fn queue_limit_samples(&self) -> Option<usize> {
        match self.sample_limit.load(Ordering::Acquire) {
            0 => None,
            n => Some(n),
        }
    }
    fn set_queue_limit_samples(&self, limit: Option<usize>) {
        let encoded = limit
            .map(|n| n.max(usize::from(self.channels.max(1))))
            .unwrap_or(0);
        self.sample_limit.store(encoded, Ordering::Release);
    }
}

#[cfg(any(windows, target_os = "linux"))]
fn decode_wav_f32_samples(
    raw: &[u8],
) -> (
    disc_library::desktop_audio_loopback::WavHeaderSummary,
    Vec<f32>,
) {
    let hdr = parse_wav_header(raw).expect("valid WAV/RF64 header");
    let end = (hdr.data_offset + hdr.data_size as usize).min(raw.len());
    let pcm = &raw[hdr.data_offset..end];
    let mut out = Vec::new();
    match hdr.bit_depth {
        16 => {
            out.reserve(pcm.len() / 2);
            for chunk in pcm.chunks_exact(2) {
                out.push(i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32_768.0);
            }
        }
        24 => {
            out.reserve(pcm.len() / 3);
            for chunk in pcm.chunks_exact(3) {
                let s = ((chunk[0] as i32)
                    | ((chunk[1] as i32) << 8)
                    | ((chunk[2] as i8 as i32) << 16)) as f32
                    / 8_388_608.0;
                out.push(s);
            }
        }
        32 if hdr.format_tag == 3 => {
            out.reserve(pcm.len() / 4);
            for chunk in pcm.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        _ => panic!(
            "unsupported WAV format: tag={} bits={}",
            hdr.format_tag, hdr.bit_depth
        ),
    }
    (hdr, out)
}

#[cfg(any(windows, target_os = "linux"))]
fn goertzel_power(
    samples: &[f32],
    channels: usize,
    channel: usize,
    rate: u32,
    freq_hz: f32,
) -> f64 {
    let n = samples.len() / channels;
    if n == 0 {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * (freq_hz as f64) / (rate as f64);
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0f64;
    let mut s_prev2 = 0.0f64;
    for frame in 0..n {
        let x = samples[frame * channels + channel] as f64;
        let s = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    let power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    power / ((n as f64) * (n as f64))
}

#[cfg(windows)]
fn spawn_real_dual_tone_player(stop: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
    let handle = std::thread::spawn(move || {
        let mut sink = disc_os_ffi::audio_out::AudioOutputSink::open(48_000, true);
        let chunk_frames = 960usize;
        let mut buf = vec![0i16; chunk_frames * 2];
        let mut frame_idx = 0u64;
        let mut signaled = false;
        while !stop.load(Ordering::Acquire) {
            for f in 0..chunk_frames {
                let t = (frame_idx + f as u64) as f32 / 48_000.0;
                buf[f * 2] =
                    ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.18 * 32_767.0) as i16;
                buf[f * 2 + 1] =
                    ((2.0 * std::f32::consts::PI * 880.0 * t).sin() * 0.18 * 32_767.0) as i16;
            }
            frame_idx += chunk_frames as u64;
            sink.write_pcm_i16(&buf, 48_000, 2);
            if !signaled && frame_idx >= (chunk_frames as u64) * 3 {
                signaled = true;
                let _ = tx.send(());
            }
            std::thread::sleep(Duration::from_millis(12));
        }
        if !signaled {
            let _ = tx.send(());
        }
    });
    let _ = rx.recv_timeout(Duration::from_secs(3));
    handle
}

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir()
            .join("desktop-audio-loopback-e2e-scratch")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create scratch dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data_dir(&self) -> PathBuf {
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

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

struct LiveServer {
    child: Child,
    port: u16,
    token: String,
    _scratch: Scratch,
}

impl LiveServer {
    fn start(label: &str) -> Self {
        let scratch = Scratch::new(label);
        let data = scratch.data_dir();
        let settings =
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(data.join("settings"), settings).expect("seed settings");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind free port");
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");

        let mut stdout = BufReader::new(child.stdout.take().expect("server stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("server address line");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("disc-library --serve failed to listen: {address:?} {err}");
        }
        let token = fs::read_to_string(data.join("server.key"))
            .expect("read server.key")
            .trim()
            .to_string();
        Self {
            child,
            port,
            token,
            _scratch: scratch,
        }
    }

    fn post_rpc(&self, body: &Value) -> (u16, Value) {
        let payload = serde_json::to_vec(body).unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect server");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.token,
            payload.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.write_all(&payload).unwrap();
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).unwrap();
        let code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line == "\n" || line.is_empty() {
                break;
            }
        }
        let mut body_bytes = Vec::new();
        reader.read_to_end(&mut body_bytes).unwrap();
        let parsed = if body_bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body_bytes).unwrap_or_else(|e| {
                panic!(
                    "non-JSON response ({code}): {e}: {}",
                    String::from_utf8_lossy(&body_bytes)
                )
            })
        };
        (code, parsed)
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn operations_widget_preserves_both_dvd_remote_and_desktop_audio_loopback_with_valid_digest() {
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let doc: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let controls = doc["controls"].as_object().unwrap();

    // Both origin/master's dvd_remote and this lane's desktop_audio_loopback must be preserved.
    assert!(
        controls.contains_key("dvd_remote"),
        "origin/master dvd_remote control must be preserved"
    );
    let loopback = controls
        .get("desktop_audio_loopback")
        .expect("desktop_audio_loopback control must be present");
    let actions: Vec<&str> = loopback["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in ["list", "select", "start", "stop", "status"] {
        assert!(actions.contains(&expected), "missing action {expected}");
    }
    let fields: Vec<&str> = loopback["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in [
        "device:text",
        "native_format:bool",
        "queue_limit_ms:uint",
        "chunk_frames:uint",
        "write_buffer_bytes:uint",
        "poll_interval_ms:uint",
        "resource_mode:choice:auto|standard|performance|yolo",
        "wav_format:choice:auto|wav|rf64",
    ] {
        assert!(fields.contains(&expected), "missing field {expected}");
    }

    let declared = doc["content_digest"].as_str().unwrap();
    let mut body = doc.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 digest mismatch");
}

#[test]
fn streaming_capture_rf64_resource_modes_and_native_multichannel_e2e() {
    let scratch = Scratch::new("streaming-rf64-native");

    // 1. Native 96 kHz 8-channel (7.1) 32-bit float capture streamed to RF64.
    let rf64_path = scratch.path().join("native_7_1_96k.rf64.wav");
    let source =
        TestToneSource::multichannel_tones(0.5, 96_000, 8, 180.0, 0.7).with_chunk_frames(1_200);
    let mut req = CaptureRequest::simple(rf64_path.clone(), 0, 0, 32, 0.0, "e2e-7-1");
    req.native_format = true;
    req.wav_format = WavFormatMode::Rf64;
    req.resource_mode = Some(ResourceMode::Yolo);
    req.chunk_frames = Some(1_024);
    req.write_buffer_bytes = Some(32_768);
    let report = capture_to_file(
        &source,
        &req,
        Some(Duration::from_millis(125)),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(report.sample_rate, 96_000);
    assert_eq!(report.channels, 8);
    assert_eq!(report.native_sample_rate, 96_000);
    assert_eq!(report.native_channels, 8);
    assert_eq!(report.frames, 12_000);
    assert_eq!(report.wav_format, "rf64");
    assert_eq!(report.resource_mode, "yolo");
    assert_eq!(
        report.queue_limit_samples, None,
        "YOLO must keep queue uncapped"
    );

    let raw = fs::read(&rf64_path).unwrap();
    let hdr = parse_wav_header(&raw).unwrap();
    assert!(hdr.is_rf64);
    assert_eq!(hdr.sample_rate, 96_000);
    assert_eq!(hdr.channels, 8);
    assert_eq!(hdr.bit_depth, 32);
    assert_eq!(hdr.data_size, 12_000 * 8 * 4);
    assert_eq!(hdr.sample_count, Some(12_000));

    // 2. Auto RF64 in-place promotion above size threshold (simulates >4 GiB without writing 4 GiB).
    let auto_rf64 = scratch.path().join("auto_promoted.wav");
    let mut writer = StreamingWavWriter::create_with_threshold(
        &auto_rf64,
        48_000,
        2,
        16,
        WavFormatMode::Auto,
        8_192,
        128,
    )
    .unwrap();
    writer.write_samples(&vec![0.1f32; 500 * 2]).unwrap();
    let (_, fmt) = writer.finalize().unwrap();
    assert_eq!(fmt, "rf64");
    let promoted = parse_wav_header(&fs::read(&auto_rf64).unwrap()).unwrap();
    assert!(promoted.is_rf64);
    assert_eq!(promoted.data_size, 500 * 2 * 2);

    // 3. Resource-mode queue budgets scale Standard < Performance and leave YOLO uncapped.
    let (_, std_lim) = resolve_queue_limit_samples(48_000, 6, None, Some(ResourceMode::Standard));
    let (_, perf_lim) =
        resolve_queue_limit_samples(48_000, 6, None, Some(ResourceMode::Performance));
    let (_, yolo_lim) = resolve_queue_limit_samples(48_000, 6, None, Some(ResourceMode::Yolo));
    assert!(std_lim.is_some());
    assert!(perf_lim.unwrap() >= std_lim.unwrap());
    assert_eq!(yolo_lim, None);
}

#[test]
fn session_lifecycle_handles_timed_completion_and_duplicate_label_replacement() {
    let scratch = Scratch::new("session-lifecycle");
    let label = format!("e2e-session-{}", std::process::id());

    // Start timed session and confirm status flips to running=false with final report.
    let out1 = scratch.path().join("timed.wav");
    let req1 = CaptureRequest::simple(out1.clone(), 48_000, 2, 16, 0.0, label.clone());
    start_with_source(
        label.clone(),
        req1,
        Box::new(TestToneSource::tone(0.5, 48_000, 2, 440.0, 0.5)),
        Some(Duration::from_millis(80)),
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = session_status(&label).unwrap();
        if st["running"] == json!(false) {
            assert_eq!(st["report"]["running"], json!(false));
            assert_eq!(st["report"]["frames"], json!(3_840));
            let frozen_elapsed = st["elapsed_ms"].as_u64().unwrap();
            std::thread::sleep(Duration::from_millis(25));
            let st2 = session_status(&label).unwrap();
            assert_eq!(
                st2["elapsed_ms"].as_u64().unwrap(),
                frozen_elapsed,
                "elapsed_ms must stay frozen after timed session completes"
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed session stayed running: {st}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    // Start active session, then start a second with the SAME label -> first worker is stopped & finalized.
    let out2 = scratch.path().join("first_active.wav");
    let req2 = CaptureRequest::simple(out2.clone(), 48_000, 2, 16, 0.0, label.clone());
    start_with_source(
        label.clone(),
        req2,
        Box::new(TestToneSource::tone(0.5, 48_000, 2, 440.0, 0.4)),
        None,
    )
    .unwrap();
    let write_deadline = Instant::now() + Duration::from_secs(5);
    while session_status(&label)
        .ok()
        .and_then(|st| st["frames"].as_u64())
        .unwrap_or(0)
        == 0
    {
        assert!(
            Instant::now() < write_deadline,
            "first session never wrote audio frames"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // A second writer or a rejected replacement must leave the original live.
    for (other, path) in [
        (format!("{label}-other"), out2.clone()),
        (label.clone(), scratch.path().to_path_buf()),
    ] {
        let request = CaptureRequest::simple(path, 48_000, 2, 16, 0.0, other.clone());
        let source = TestToneSource::tone(0.1, 48_000, 2, 660.0, 0.5);
        assert!(start_with_source(other, request, Box::new(source), None).is_err());
        assert_eq!(session_status(&label).unwrap()["running"], true);
    }
    let out3 = scratch.path().join("second_replacement.wav");
    let req3 = CaptureRequest::simple(out3.clone(), 48_000, 2, 16, 0.0, label.clone());
    start_with_source(
        label.clone(),
        req3,
        Box::new(TestToneSource::tone(0.5, 48_000, 2, 880.0, 0.6)),
        None,
    )
    .unwrap();

    let hdr2 = parse_wav_header(&fs::read(&out2).unwrap()).unwrap();
    assert!(
        hdr2.data_size > 0,
        "first session must finalize before replacement"
    );

    std::thread::sleep(Duration::from_millis(30));
    let report3 = stop_session(&label).unwrap();
    assert!(!report3.running);
    assert!(report3.frames > 0);
    assert!(session_status(&label).is_err());
}

#[test]
fn cli_and_served_mcp_execute_desktop_audio_loopback_and_studio_source_switch_e2e() {
    let scratch = Scratch::new("cli-mcp-e2e");
    let data = scratch.data_dir();

    // 1. CLI: status, select, and list (on Windows verifies non-zero device metadata).
    let status_out = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--desktop-audio-loopback", "status"])
        .output()
        .expect("run CLI status");
    assert!(
        status_out.status.success(),
        "CLI status failed: {}",
        String::from_utf8_lossy(&status_out.stderr)
    );
    let status_json: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert!(status_json["sessions"].is_array());
    assert!(status_json["studio_selection"].is_object());

    let select_out = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--desktop-audio-loopback",
            "select",
            r#"{"device":"{0.0.0.00000000}.{11111111-2222-3333-4444-555555555555}","device_name":"Studio Monitors","kind":"monitor","sync_offset_ms":15.0,"resource_mode":"yolo"}"#,
        ])
        .output()
        .expect("run CLI select");
    assert!(
        select_out.status.success(),
        "CLI select failed: {}",
        String::from_utf8_lossy(&select_out.stderr)
    );
    let select_json: Value = serde_json::from_slice(&select_out.stdout).unwrap();
    assert_eq!(select_json["selected"], json!(true));
    assert_eq!(
        select_json["studio_selection"]["resource_mode"],
        json!("yolo")
    );

    // Confirm select persisted audio.desktop_device_1 into studio settings.
    let saved_settings: Value =
        serde_json::from_str(&fs::read_to_string(data.join("studio.json")).unwrap()).unwrap();
    assert_eq!(
        saved_settings["overrides"]["audio.desktop_device_1"],
        json!("{0.0.0.00000000}.{11111111-2222-3333-4444-555555555555}")
    );

    #[cfg(windows)]
    {
        let list_out = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args(["--desktop-audio-loopback", "list"])
            .output()
            .expect("run CLI list");
        assert!(
            list_out.status.success(),
            "CLI list failed on Windows: {}",
            String::from_utf8_lossy(&list_out.stderr)
        );
        let list_json: Value = serde_json::from_slice(&list_out.stdout).unwrap();
        let devices = list_json["devices"].as_array().unwrap();
        for dev in devices {
            assert!(
                dev["sample_rate"].as_u64().unwrap_or(0) > 0,
                "Windows device missing sample_rate: {dev}"
            );
            assert!(
                dev["channels"].as_u64().unwrap_or(0) > 0,
                "Windows device missing channels: {dev}"
            );
        }
    }

    // 2. Scoped failure isolation: invalid bit_depth is refused without breaking subsequent status.
    let bad_out = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--desktop-audio-loopback",
            "start",
            r#"{"bit_depth":8,"output":"bad.wav"}"#,
        ])
        .output()
        .expect("run CLI invalid bit_depth");
    assert!(!bad_out.status.success(), "bit_depth=8 must be refused");

    // 3. Served MCP/JSON-RPC: tools/list + desktop_audio_loopback + source_switch for audio_output/app_audio.
    let server = LiveServer::start("mcp-desktop-audio");
    let (code, _) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": { "name": "e2e-test", "version": "1.0" }
        }
    }));
    assert_eq!(code, 200);
    let _ = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));

    let (code, tools_resp) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }));
    assert_eq!(code, 200);
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    let loopback_tool = tools
        .iter()
        .find(|t| t["name"] == "desktop_audio_loopback")
        .expect("desktop_audio_loopback registered in MCP tools/list");
    let props = loopback_tool["inputSchema"]["properties"]
        .as_object()
        .unwrap();
    for expected in [
        "action",
        "device",
        "native_format",
        "queue_limit_ms",
        "resource_mode",
        "wav_format",
    ] {
        assert!(
            props.contains_key(expected),
            "MCP schema missing {expected}"
        );
    }

    let (code, call_select) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": {
                "action": "select",
                "device": "Default",
                "resource_mode": "performance"
            }
        }
    }));
    assert_eq!(code, 200, "{call_select}");
    assert_ne!(
        call_select["result"]["isError"],
        json!(true),
        "{call_select}"
    );

    // A refused capture leaves this server, the selection and scene tools usable.
    let (code, failed) = server.post_rpc(&json!({
        "jsonrpc": "2.0", "id": 30, "method": "tools/call",
        "params": {"name": "desktop_audio_loopback", "arguments": {
            "action": "start", "device": "missing-audio-endpoint-for-test",
            "label": "missing", "output": scratch.path().join("missing.wav")
        }}
    }));
    assert!(
        code >= 400 || failed["result"]["isError"] == true || failed.get("error").is_some(),
        "{failed}"
    );
    assert!(!scratch.path().join("missing.wav").exists());
    let (code, recovered) = server.post_rpc(&json!({
        "jsonrpc": "2.0", "id": 31, "method": "tools/call",
        "params": {"name": "desktop_audio_loopback", "arguments": {"action": "status"}}
    }));
    assert_eq!(code, 200, "{recovered}");
    let status: Value =
        serde_json::from_str(recovered["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(status["studio_selection"]["resource_mode"], "performance");
    assert_eq!(status["sessions"], json!([]));

    // A missing application selector must not publish an unusable layer.
    let (code, missing) = server.post_rpc(&json!({
        "jsonrpc": "2.0", "id": 32, "method": "tools/call",
        "params": {"name": "source_switch", "arguments": {
            "kind": "app_audio", "layer": "MissingAudio"
        }}
    }));
    assert!(
        code >= 400 || missing["result"]["isError"] == true || missing.get("error").is_some(),
        "{missing}"
    );

    // Both endpoint IDs and application selectors must survive scene publication.
    let (code, sw_resp) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "source_switch",
            "arguments": {
                "kind": "audio_output",
                "id": "{0.0.0.00000000}.{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}",
                "layer": "DesktopLoopback"
            }
        }
    }));
    assert_eq!(code, 200, "{sw_resp}");
    assert_ne!(sw_resp["result"]["isError"], json!(true), "{sw_resp}");

    let scene: Value =
        serde_json::from_str(sw_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let layers = scene["layers"].as_array().unwrap();
    assert!(!layers.iter().any(|layer| layer["name"] == "MissingAudio"));
    assert!(
        layers.iter().any(|layer| layer["name"] == "DesktopLoopback"
            && layer["kind"] == "audio_output"
            && layer["source"] == "{0.0.0.00000000}.{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}"),
        "{scene}"
    );
    let (code, app_resp) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "source_switch",
            "arguments": {
                "kind": "app_audio",
                "id": format!("pid:{}", std::process::id()),
                "layer": "GameAudio"
            }
        }
    }));
    assert_eq!(code, 200, "{app_resp}");
    assert_ne!(app_resp["result"]["isError"], json!(true), "{app_resp}");

    let scene: Value =
        serde_json::from_str(app_resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        scene["layers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|layer| layer["name"] == "GameAudio"
                && layer["kind"] == "app_audio"
                && layer["source"] == format!("pid:{}", std::process::id())),
        "{scene}"
    );

    // Windows per-process loopback E2E via CLI & served MCP:
    // - dead PID surfaces an explicit error (never silently falls back to desktop monitor)
    // - live current PID starts, captures a real WAV file with unlimited queue_limit_ms=0,
    //   accounts & reports actual memory used, and stops cleanly.
    #[cfg(windows)]
    {
        let dead_start = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--desktop-audio-loopback",
                "start",
                r#"{"kind":"application","device":"pid:4294967292","output":"dead.wav"}"#,
            ])
            .output()
            .expect("run CLI dead PID start");
        assert!(
            !dead_start.status.success(),
            "nonexistent Windows PID must fail explicitly"
        );

        let stop_play = Arc::new(AtomicBool::new(false));
        let player = spawn_real_dual_tone_player(stop_play.clone());
        std::thread::sleep(Duration::from_millis(60));

        let app_wav = scratch.path().join("app_process_loopback.wav");
        let app_label = format!("e2e-win-pid-{}", std::process::id());
        let (code, start_resp) = server.post_rpc(&json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "desktop_audio_loopback",
                "arguments": {
                    "action": "start",
                    "kind": "application",
                    "device": format!("pid:{}", std::process::id()),
                    "output": app_wav.to_string_lossy(),
                    "native_format": true,
                    "bit_depth": 32,
                    "queue_limit_ms": 0,
                    "resource_mode": "standard",
                    "label": app_label
                }
            }
        }));
        assert_eq!(code, 200, "{start_resp}");
        assert_ne!(start_resp["result"]["isError"], json!(true), "{start_resp}");
        let start_text = start_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        let start_val: Value = serde_json::from_str(start_text).unwrap();
        assert_eq!(start_val["queue_unlimited"], json!(true));
        assert!(start_val["queue_limit_samples"].is_null());
        assert!(
            start_val["source"]
                .as_str()
                .unwrap_or("")
                .contains("wasapi application audio loopback"),
            "unexpected Windows app source: {start_val}"
        );

        let poll_start = Instant::now();
        while poll_start.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(60));
            let (st_code, st_resp) = server.post_rpc(&json!({
                "jsonrpc": "2.0",
                "id": 70,
                "method": "tools/call",
                "params": {
                    "name": "desktop_audio_loopback",
                    "arguments": {
                        "action": "status",
                        "label": app_label
                    }
                }
            }));
            if st_code == 200 {
                let st_text = st_resp["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap_or("");
                if let Ok(st_val) = serde_json::from_str::<Value>(st_text) {
                    if st_val["frames"].as_u64().unwrap_or(0) >= 6_000
                        && st_val["peak"].as_f64().unwrap_or(0.0) > 0.02
                    {
                        break;
                    }
                }
            }
        }
        let (code, stop_resp) = server.post_rpc(&json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "desktop_audio_loopback",
                "arguments": {
                    "action": "stop",
                    "label": app_label
                }
            }
        }));
        stop_play.store(true, Ordering::Release);
        let _ = player.join();

        assert_eq!(code, 200, "{stop_resp}");
        assert_ne!(stop_resp["result"]["isError"], json!(true), "{stop_resp}");
        let stop_text = stop_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("");
        let stop_val: Value = serde_json::from_str(stop_text).unwrap();
        assert_eq!(stop_val["queue_unlimited"], json!(true));
        assert!(
            stop_val["peak_memory_bytes"].as_u64().unwrap_or(0) > 0,
            "unlimited queue capture must still report non-zero peak_memory_bytes: {stop_val}"
        );
        assert!(
            stop_val["reserved_memory_bytes"].as_u64().unwrap_or(0) > 0,
            "unlimited queue capture must still report non-zero reserved_memory_bytes: {stop_val}"
        );
        assert!(
            app_wav.exists(),
            "Windows per-process loopback WAV must be written"
        );
        let raw_wav = fs::read(&app_wav).unwrap();
        let (parsed, decoded) = decode_wav_f32_samples(&raw_wav);
        assert!(parsed.sample_rate >= 8_000);
        assert!(parsed.channels >= 2);
        let ch = usize::from(parsed.channels);
        assert!(
            decoded.len() >= ch * 2_000,
            "per-process WAV captured too few frames: {}",
            decoded.len() / ch
        );
        let peak = decoded.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak > 0.02,
            "per-process WAV captured near-silence instead of real audio (peak={peak})"
        );
        let p_ch0_440 = goertzel_power(&decoded, ch, 0, parsed.sample_rate, 440.0);
        let p_ch0_off = goertzel_power(&decoded, ch, 0, parsed.sample_rate, 1750.0);
        let p_ch1_880 = goertzel_power(&decoded, ch, 1, parsed.sample_rate, 880.0);
        let p_ch1_off = goertzel_power(&decoded, ch, 1, parsed.sample_rate, 1750.0);
        assert!(
            p_ch0_440 > p_ch0_off * 10.0,
            "per-process WAV ch0 missing 440 Hz tone (440={p_ch0_440}, 1750={p_ch0_off})"
        );
        assert!(
            p_ch1_880 > p_ch1_off * 10.0,
            "per-process WAV ch1 missing 880 Hz tone (880={p_ch1_880}, 1750={p_ch1_off})"
        );
    }

    clear_studio_source();
}

#[cfg(windows)]
#[test]
fn real_windows_desktop_and_per_process_multichannel_capture_e2e() {
    let scratch = Scratch::new("real-win-multich-e2e");
    let server = LiveServer::start("mcp-real-multich");
    let (code, _) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": { "name": "e2e-multich", "version": "1.0" }
        }
    }));
    assert_eq!(code, 200);
    let _ = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));

    let stop_play = Arc::new(AtomicBool::new(false));
    let player = spawn_real_dual_tone_player(stop_play.clone());
    std::thread::sleep(Duration::from_millis(60));

    // 1. Real Windows per-process 6-channel (5.1) multichannel capture via served MCP.
    let proc_6ch_wav = scratch.path().join("real_proc_6ch.wav");
    let label_6ch = format!("e2e-real-proc-6ch-{}", std::process::id());
    let (code, start_6ch) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": {
                "action": "start",
                "kind": "application",
                "device": format!("pid:{}", std::process::id()),
                "output": proc_6ch_wav.to_string_lossy(),
                "channels": 6,
                "sample_rate": 48000,
                "bit_depth": 32,
                "queue_limit_ms": 0,
                "resource_mode": "standard",
                "label": label_6ch
            }
        }
    }));
    assert_eq!(code, 200, "{start_6ch}");
    assert_ne!(start_6ch["result"]["isError"], json!(true), "{start_6ch}");
    let start_6ch_val: Value =
        serde_json::from_str(start_6ch["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(start_6ch_val["native_channels"], json!(6));
    assert_eq!(start_6ch_val["channels"], json!(6));

    std::thread::sleep(Duration::from_millis(300));
    let (code, stop_6ch) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": { "action": "stop", "label": label_6ch }
        }
    }));
    assert_eq!(code, 200, "{stop_6ch}");
    assert_ne!(stop_6ch["result"]["isError"], json!(true), "{stop_6ch}");
    let (hdr_6ch, samples_6ch) = decode_wav_f32_samples(&fs::read(&proc_6ch_wav).unwrap());
    assert_eq!(hdr_6ch.channels, 6);
    assert_eq!(hdr_6ch.sample_rate, 48_000);
    assert_eq!(hdr_6ch.bit_depth, 32);
    assert!(samples_6ch.len() >= 6 * 2_000);
    let peak_6ch = samples_6ch.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak_6ch > 0.01,
        "real 6ch per-process WAV was silent: peak={peak_6ch}"
    );
    let p_fl_440 = goertzel_power(&samples_6ch, 6, 0, 48_000, 440.0);
    let p_fl_off = goertzel_power(&samples_6ch, 6, 0, 48_000, 1750.0);
    assert!(
        p_fl_440 > p_fl_off * 5.0,
        "6ch per-process WAV FL channel missing 440 Hz tone (440={p_fl_440}, 1750={p_fl_off})"
    );

    // 2. Real Windows per-process 8-channel (7.1) multichannel capture via served MCP.
    let proc_8ch_wav = scratch.path().join("real_proc_8ch.wav");
    let label_8ch = format!("e2e-real-proc-8ch-{}", std::process::id());
    let (code, start_8ch) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": {
                "action": "start",
                "kind": "application",
                "device": format!("pid:{}", std::process::id()),
                "output": proc_8ch_wav.to_string_lossy(),
                "channels": 8,
                "sample_rate": 48000,
                "bit_depth": 32,
                "queue_limit_ms": 0,
                "resource_mode": "standard",
                "label": label_8ch
            }
        }
    }));
    assert_eq!(code, 200, "{start_8ch}");
    assert_ne!(start_8ch["result"]["isError"], json!(true), "{start_8ch}");
    let start_8ch_val: Value =
        serde_json::from_str(start_8ch["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(start_8ch_val["native_channels"], json!(8));
    assert_eq!(start_8ch_val["channels"], json!(8));

    std::thread::sleep(Duration::from_millis(300));
    let (code, stop_8ch) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": { "action": "stop", "label": label_8ch }
        }
    }));
    assert_eq!(code, 200, "{stop_8ch}");
    assert_ne!(stop_8ch["result"]["isError"], json!(true), "{stop_8ch}");
    let (hdr_8ch, samples_8ch) = decode_wav_f32_samples(&fs::read(&proc_8ch_wav).unwrap());
    assert_eq!(hdr_8ch.channels, 8);
    assert_eq!(hdr_8ch.sample_rate, 48_000);
    assert_eq!(hdr_8ch.bit_depth, 32);
    assert!(samples_8ch.len() >= 8 * 2_000);
    let peak_8ch = samples_8ch.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak_8ch > 0.01,
        "real 8ch per-process WAV was silent: peak={peak_8ch}"
    );

    // 3. Real Windows desktop monitor multichannel capture via served MCP.
    let desktop_6ch_wav = scratch.path().join("real_desktop_6ch.wav");
    let label_desk = format!("e2e-real-desktop-6ch-{}", std::process::id());
    let (code, start_desk) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": {
                "action": "start",
                "kind": "monitor",
                "device": "Default",
                "output": desktop_6ch_wav.to_string_lossy(),
                "channels": 6,
                "sample_rate": 48000,
                "bit_depth": 32,
                "queue_limit_ms": 0,
                "resource_mode": "standard",
                "label": label_desk
            }
        }
    }));
    assert_eq!(code, 200, "{start_desk}");
    assert_ne!(start_desk["result"]["isError"], json!(true), "{start_desk}");

    std::thread::sleep(Duration::from_millis(300));
    let (code, stop_desk) = server.post_rpc(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "desktop_audio_loopback",
            "arguments": { "action": "stop", "label": label_desk }
        }
    }));
    stop_play.store(true, Ordering::Release);
    let _ = player.join();

    assert_eq!(code, 200, "{stop_desk}");
    assert_ne!(stop_desk["result"]["isError"], json!(true), "{stop_desk}");
    let (hdr_desk, samples_desk) = decode_wav_f32_samples(&fs::read(&desktop_6ch_wav).unwrap());
    assert_eq!(hdr_desk.channels, 6);
    assert_eq!(hdr_desk.sample_rate, 48_000);
    assert_eq!(hdr_desk.bit_depth, 32);
    assert!(samples_desk.len() >= 6 * 2_000);
    let peak_desk = samples_desk.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak_desk > 0.01,
        "real desktop monitor 6ch WAV was silent: peak={peak_desk}"
    );
    let p_desk_440 = goertzel_power(&samples_desk, 6, 0, 48_000, 440.0);
    let p_desk_off = goertzel_power(&samples_desk, 6, 0, 48_000, 1750.0);
    assert!(
        p_desk_440 > p_desk_off * 5.0,
        "real desktop monitor 6ch WAV missing 440 Hz tone (440={p_desk_440}, 1750={p_desk_off})"
    );
}

#[test]
fn unlimited_queue_and_twelve_channel_native_format_e2e() {
    let scratch = Scratch::new("unlimited-and-12ch");
    let path = scratch.path().join("atmos_12ch_96k.wav");

    // 12-channel 96 kHz source with large 120,000-sample chunks (> 48 kHz stereo 1s cap)
    // captured under Standard mode with queue_limit_ms=0 (unlimited queue, still memory-accounted).
    let burst_frames = 10_000usize;
    let channels = 12u16;
    let source = TestToneSource::multichannel_tones(0.5, 96_000, channels, 120.0, 0.5)
        .with_chunk_frames(burst_frames);
    let mut req = CaptureRequest::simple(path.clone(), 0, 0, 32, 0.0, "e2e-12ch-unlimited");
    req.native_format = true;
    req.resource_mode = Some(ResourceMode::Standard);
    req.queue_limit_ms = Some(0);
    let report = capture_to_file(
        &source,
        &req,
        Some(Duration::from_millis(125)),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(report.sample_rate, 96_000);
    assert_eq!(report.channels, 12);
    assert_eq!(report.queue_limit_samples, None);
    assert!(report.queue_unlimited);
    let min_burst_bytes = (burst_frames * usize::from(channels) * 4) as u64;
    let write_buffer_bytes =
        resolve_write_buffer_bytes(req.write_buffer_bytes, Some(ResourceMode::Standard)) as u64;
    let chunk_frames = resolve_chunk_frames(req.chunk_frames, Some(ResourceMode::Standard)) as u64;
    let expected_base =
        write_buffer_bytes + (u64::from(channels) * 4) + (chunk_frames * u64::from(channels) * 4);
    let expected_exact_peak = expected_base + min_burst_bytes;
    assert_eq!(
        report.peak_memory_bytes, expected_exact_peak,
        "peak_memory_bytes={} must count burst exactly once (expected {expected_exact_peak})",
        report.peak_memory_bytes
    );
    assert_eq!(
        report.reserved_memory_bytes, expected_exact_peak,
        "reserved_memory_bytes={} must match single-counted peak ({expected_exact_peak})",
        report.reserved_memory_bytes
    );
    let parsed = parse_wav_header(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(parsed.sample_rate, 96_000);
    assert_eq!(parsed.channels, 12);
    assert_eq!(parsed.bit_depth, 32);
}

#[test]
fn cli_select_persists_sample_rate_and_uncapped_channels_across_processes() {
    let scratch = Scratch::new("cli-select-format");
    let data = scratch.data_dir();

    // 1. Standard 5.1 layout + 96 kHz persists into both studio.json and cross-process status.
    let sel_6ch = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--desktop-audio-loopback",
            "select",
            r#"{"device":"Default","sample_rate":96000,"channels":6,"sync_offset_ms":25.375,"resource_mode":"yolo"}"#,
        ])
        .output()
        .expect("run CLI select 6ch");
    assert!(
        sel_6ch.status.success(),
        "CLI select 6ch failed: {}",
        String::from_utf8_lossy(&sel_6ch.stderr)
    );
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(data.join("studio.json")).unwrap()).unwrap();
    assert_eq!(saved["overrides"]["audio.sample_rate_hz"], json!(96000));
    assert_eq!(saved["overrides"]["audio.channels"], json!("surround_5_1"));
    assert!(saved["overrides"]["audio.sync_offset_ms"].is_null());
    let selected: Value =
        serde_json::from_slice(&fs::read(data.join("desktop_audio_selection.json")).unwrap())
            .unwrap();
    assert_eq!(selected["sync_offset_ms"], json!(25.375));

    // 2. Above-8-channel selection (12 channels @ 96 kHz) persists cleanly without capping at 8.
    let sel_12ch = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--desktop-audio-loopback",
            "select",
            r#"{"device":"Default","sample_rate":96000,"channels":12,"resource_mode":"yolo"}"#,
        ])
        .output()
        .expect("run CLI select 12ch");
    assert!(
        sel_12ch.status.success(),
        "CLI select 12ch failed: {}",
        String::from_utf8_lossy(&sel_12ch.stderr)
    );
    let status_out = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--desktop-audio-loopback", "status"])
        .output()
        .expect("run CLI status after select");
    assert!(
        status_out.status.success(),
        "CLI status failed: {}",
        String::from_utf8_lossy(&status_out.stderr)
    );
    let status_json: Value = serde_json::from_slice(&status_out.stdout).unwrap();
    assert_eq!(status_json["studio_selection"]["sample_rate"], json!(96000));
    assert_eq!(status_json["studio_selection"]["channels"], json!(12));
}

#[cfg(windows)]
#[test]
fn cli_one_shot_start_completes_real_capture_and_never_fakes_success() {
    let scratch = Scratch::new("cli-oneshot-real");
    let data = scratch.data_dir();

    // 1. One-shot CLI `start` with duration_ms on live Windows WASAPI monitor
    //    must wait until completion, write & finalize the real WAV on disk,
    //    and report running=false with real non-zero frames and bytes.
    let stop_play = Arc::new(AtomicBool::new(false));
    let player = spawn_real_dual_tone_player(stop_play.clone());

    let out_wav = scratch.path().join("cli_oneshot_live.wav");
    let args_json = json!({
        "duration_ms": 400,
        "queue_limit_ms": 0,
        "bit_depth": 32,
        "native_format": true,
        "output": out_wav.to_string_lossy(),
    })
    .to_string();
    let started = Instant::now();
    let cli = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--desktop-audio-loopback", "start", &args_json])
        .output()
        .expect("run one-shot CLI start");
    let elapsed = started.elapsed();
    stop_play.store(true, Ordering::Release);
    let _ = player.join();

    assert!(
        cli.status.success(),
        "one-shot CLI start failed: {}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let report: Value = serde_json::from_slice(&cli.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI start did not emit JSON ({e}): {}",
            String::from_utf8_lossy(&cli.stdout)
        )
    });
    assert_eq!(
        report["running"],
        json!(false),
        "one-shot CLI start must complete before returning instead of reporting running=true: {report}"
    );
    assert!(
        report["frames"].as_u64().unwrap_or(0) > 0,
        "one-shot CLI start must report captured frames: {report}"
    );
    assert!(
        report["bytes"].as_u64().unwrap_or(0) > 44,
        "one-shot CLI start must report finalized WAV bytes: {report}"
    );
    assert!(
        elapsed >= Duration::from_millis(250),
        "one-shot CLI start returned prematurely in {elapsed:?}"
    );
    assert!(
        out_wav.is_file(),
        "one-shot CLI start must produce the requested WAV on disk"
    );
    let (hdr, decoded) = decode_wav_f32_samples(&fs::read(&out_wav).unwrap());
    assert!(hdr.sample_rate >= 8_000);
    assert!(hdr.channels >= 2);
    let ch = usize::from(hdr.channels);
    assert!(
        decoded.len() >= ch * 4_000,
        "one-shot CLI WAV has too few frames: {}",
        decoded.len() / ch
    );
    let peak = decoded.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(
        peak > 0.01,
        "one-shot CLI WAV captured silence instead of live desktop tone (peak={peak})"
    );
    let p_440 = goertzel_power(&decoded, ch, 0, hdr.sample_rate, 440.0);
    let p_off = goertzel_power(&decoded, ch, 0, hdr.sample_rate, 1750.0);
    assert!(
        p_440 > p_off * 5.0,
        "one-shot CLI WAV missing live 440 Hz tone (440={p_440}, 1750={p_off})"
    );

    // 2. Idle-desktop one-shot CLI start (no tone playing) must still complete cleanly
    //    and produce a valid finalized WAV with non-zero frames via WASAPI silent keepalive.
    let idle_wav = scratch.path().join("cli_oneshot_idle.wav");
    let idle_args = json!({
        "duration_ms": 250,
        "queue_limit_ms": 0,
        "output": idle_wav.to_string_lossy(),
    })
    .to_string();
    let idle_cli = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--desktop-audio-loopback", "start", &idle_args])
        .output()
        .expect("run idle one-shot CLI start");
    assert!(
        idle_cli.status.success(),
        "idle one-shot CLI start failed: {}",
        String::from_utf8_lossy(&idle_cli.stderr)
    );
    let idle_report: Value = serde_json::from_slice(&idle_cli.stdout).unwrap();
    assert_eq!(idle_report["running"], json!(false));
    assert!(
        idle_report["frames"].as_u64().unwrap_or(0) > 0,
        "{idle_report}"
    );
    assert!(
        idle_report["bytes"].as_u64().unwrap_or(0) > 44,
        "{idle_report}"
    );
    assert!(idle_wav.is_file());
    let idle_hdr = parse_wav_header(&fs::read(&idle_wav).unwrap()).unwrap();
    assert!(idle_hdr.data_size > 0);

    // 3. Failure path: an existing directory as output path cannot be opened as a WAV file;
    //    one-shot CLI start must exit non-zero and never report success.
    let bad_output = scratch.path().join("existing_dir_not_a_file");
    fs::create_dir_all(&bad_output).unwrap();
    let bad_args = json!({
        "duration_ms": 100,
        "output": bad_output.to_string_lossy(),
    })
    .to_string();
    let bad_cli = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--desktop-audio-loopback", "start", &bad_args])
        .output()
        .expect("run unwritable CLI start");
    assert!(
        !bad_cli.status.success(),
        "unwritable output path must fail, got stdout={} stderr={}",
        String::from_utf8_lossy(&bad_cli.stdout),
        String::from_utf8_lossy(&bad_cli.stderr)
    );
    assert!(bad_output.is_dir());
}

#[cfg(target_os = "linux")]
#[test]
fn real_linux_pipewire_sink_monitor_captures_audio_and_publishes_wav_e2e() {
    use std::os::unix::fs::PermissionsExt;

    struct ChildGuard(Vec<Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            for child in self.0.iter_mut().rev() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let scratch = Scratch::new("pw-sink-mon-e2e");
    let data = scratch.data_dir();
    let rt = scratch.path().join("rt");
    let state_dir = scratch.path().join("state");
    let cfg_dir = scratch.path().join("cfg");
    fs::create_dir_all(&rt).expect("create pipewire runtime dir");
    fs::create_dir_all(&state_dir).expect("create state dir");
    fs::create_dir_all(&cfg_dir).expect("create config dir");
    fs::set_permissions(&rt, fs::Permissions::from_mode(0o700)).expect("chmod 700 runtime dir");

    // Relative runtime paths keep every Unix domain socket well below Linux's
    // 108-byte sockaddr_un sun_path limit regardless of TMPDIR depth.
    let dbus_addr = "unix:path=./dbus.sock";
    let mut guards = ChildGuard(Vec::new());

    let dbus = Command::new("dbus-daemon")
        .current_dir(&rt)
        .args([
            "--session",
            "--nopidfile",
            "--nofork",
            &format!("--address={dbus_addr}"),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn lane-local dbus-daemon");
    guards.0.push(dbus);

    let dbus_deadline = Instant::now() + Duration::from_secs(5);
    while !rt.join("dbus.sock").exists() {
        assert!(
            Instant::now() < dbus_deadline,
            "lane-local dbus-daemon socket never appeared"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    let pw = Command::new("pipewire")
        .current_dir(&rt)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .env("XDG_STATE_HOME", &state_dir)
        .env("XDG_CONFIG_HOME", &cfg_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn lane-local pipewire");
    guards.0.push(pw);

    let pw_deadline = Instant::now() + Duration::from_secs(5);
    while !rt.join("pipewire-0").exists() {
        assert!(
            Instant::now() < pw_deadline,
            "lane-local pipewire-0 socket never appeared"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    let wp = Command::new("wireplumber")
        .current_dir(&rt)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .env("XDG_STATE_HOME", &state_dir)
        .env("XDG_CONFIG_HOME", &cfg_dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn lane-local wireplumber");
    guards.0.push(wp);

    // Give wireplumber a moment to attach its session-manager scripts.
    std::thread::sleep(Duration::from_millis(700));

    let sink_name = "dl-loopback-e2e-sink";
    let create_sink = Command::new("pw-cli")
        .current_dir(&rt)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args([
            "create-node",
            "adapter",
            &format!(
                "{{ factory.name=support.null-audio-sink node.name={sink_name} node.description=\"DL Loopback E2E Sink\" media.class=Audio/Sink object.linger=true audio.channels=2 audio.position=[FL,FR] monitor.channel-volumes=true }}"
            ),
        ])
        .output()
        .expect("create PipeWire null-audio-sink");
    assert!(
        create_sink.status.success(),
        "pw-cli create-node failed: {}",
        String::from_utf8_lossy(&create_sink.stderr)
    );

    // Wait until wireplumber exposes the null sink's monitor/playback ports and
    // record the sink's object.serial so we can verify target.object matching.
    let sink_serial: String = {
        let ready_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let dump = Command::new("pw-dump")
                .current_dir(&rt)
                .env("XDG_RUNTIME_DIR", ".")
                .env("PIPEWIRE_RUNTIME_DIR", ".")
                .output()
                .expect("run pw-dump");
            if dump.status.success() {
                if let Ok(objs) = serde_json::from_slice::<Vec<Value>>(&dump.stdout) {
                    if let Some(node) = objs.iter().find(|o| {
                        o["type"] == "PipeWire:Interface:Node"
                            && o["info"]["props"]["node.name"] == sink_name
                            && o["info"]["n-output-ports"].as_u64().unwrap_or(0) >= 2
                            && o["info"]["n-input-ports"].as_u64().unwrap_or(0) >= 2
                    }) {
                        break node["info"]["props"]["object.serial"]
                            .as_u64()
                            .map(|s| s.to_string())
                            .or_else(|| {
                                node["info"]["props"]["object.serial"]
                                    .as_str()
                                    .map(str::to_owned)
                            })
                            .expect("null sink must have object.serial");
                    }
                }
            }
            assert!(
                Instant::now() < ready_deadline,
                "null-audio-sink {sink_name} never activated its monitor ports"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    };

    // 1. Enumerate through the product CLI and confirm our sink monitor appears.
    let list_out = Command::new(binary())
        .current_dir(&rt)
        .env("DISC_LIBRARY_DATA", &data)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args(["--desktop-audio-loopback", "list"])
        .output()
        .expect("run CLI list against PipeWire");
    assert!(
        list_out.status.success(),
        "CLI list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_json: Value = serde_json::from_slice(&list_out.stdout).expect("list JSON");
    let devices = list_json["devices"].as_array().expect("devices array");
    assert!(
        devices
            .iter()
            .any(|d| d["name"] == sink_name && d["kind"] == "monitor"),
        "expected monitor device {sink_name} in CLI list: {list_json}"
    );

    // 2. Write a real 3.5-second stereo dual-tone WAV (440 Hz L, 880 Hz R) and
    //    play it continuously to the null-audio-sink via pw-play.
    let tone_path = scratch.path().join("input_dual_tone.wav");
    {
        let rate = 48_000u32;
        let frames = (rate as usize) * 4;
        let mut samples = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let t = f as f32 / rate as f32;
            samples.push((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.45);
            samples.push((2.0 * std::f32::consts::PI * 880.0 * t).sin() * 0.45);
        }
        let mut writer =
            StreamingWavWriter::create(&tone_path, rate, 2, 16, WavFormatMode::Wav, 64 * 1024)
                .expect("create input tone WAV");
        writer
            .write_samples(&samples)
            .expect("write input tone WAV");
        writer.finalize().expect("finalize input tone WAV");
    }

    let player = Command::new("pw-play")
        .current_dir(&rt)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args(["--target", sink_name, &tone_path.to_string_lossy()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn pw-play to null-audio-sink");
    guards.0.push(player);
    std::thread::sleep(Duration::from_millis(250));

    // 3. Capture real sink-monitor audio via the product CLI and verify live
    //    PipeWire stream properties (`stream.capture.sink=true`, `target.object=<serial>`).
    let captured_wav = scratch.path().join("captured_pipewire_monitor.wav");
    let start_args = json!({
        "device": sink_name,
        "kind": "monitor",
        "duration_ms": 1100,
        "native_format": true,
        "bit_depth": 32,
        "queue_limit_ms": 0,
        "output": captured_wav.to_string_lossy(),
        "label": "pw-sink-monitor-e2e"
    })
    .to_string();

    let capture_child = Command::new(binary())
        .current_dir(&rt)
        .env("DISC_LIBRARY_DATA", &data)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args(["--desktop-audio-loopback", "start", &start_args])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CLI desktop audio loopback start");

    let mut observed_stream_props = false;
    let poll_deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < poll_deadline {
        if let Ok(dump) = Command::new("pw-dump")
            .current_dir(&rt)
            .env("XDG_RUNTIME_DIR", ".")
            .env("PIPEWIRE_RUNTIME_DIR", ".")
            .output()
        {
            if dump.status.success() {
                if let Ok(objs) = serde_json::from_slice::<Vec<Value>>(&dump.stdout) {
                    if let Some(stream) = objs.iter().find(|o| {
                        o["type"] == "PipeWire:Interface:Node"
                            && o["info"]["props"]["media.class"] == "Stream/Input/Audio"
                            && (o["info"]["props"]["media.name"] == "Desktop audio"
                                || o["info"]["props"]["node.name"] == "Desktop audio")
                    }) {
                        let props = &stream["info"]["props"];
                        let capture_sink =
                            props["stream.capture.sink"].as_bool().unwrap_or_else(|| {
                                props["stream.capture.sink"].as_str() == Some("true")
                            });
                        let target_obj = props["target.object"]
                            .as_u64()
                            .map(|v| v.to_string())
                            .or_else(|| props["target.object"].as_str().map(str::to_owned));
                        assert!(
                            capture_sink,
                            "live PipeWire sink-monitor stream must set stream.capture.sink=true: {props}"
                        );
                        assert_eq!(
                            target_obj.as_deref(),
                            Some(sink_serial.as_str()),
                            "live PipeWire sink-monitor stream must select target via target.object={sink_serial}: {props}"
                        );
                        assert!(
                            props["node.target"].is_null(),
                            "live PipeWire stream must not use deprecated node.target: {props}"
                        );
                        observed_stream_props = true;
                        break;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    let capture_out = capture_child
        .wait_with_output()
        .expect("wait for CLI capture");
    assert!(
        capture_out.status.success(),
        "real PipeWire sink-monitor capture failed: stdout={} stderr={}",
        String::from_utf8_lossy(&capture_out.stdout),
        String::from_utf8_lossy(&capture_out.stderr)
    );
    assert!(
        observed_stream_props,
        "never observed live Desktop audio stream in pw-dump during capture"
    );

    let report: Value = serde_json::from_slice(&capture_out.stdout).expect("capture JSON report");
    assert_eq!(report["running"], json!(false), "{report}");
    assert!(
        report["frames"].as_u64().unwrap_or(0) >= 20_000,
        "expected >=20,000 captured frames: {report}"
    );
    assert!(
        report["bytes"].as_u64().unwrap_or(0) > 44,
        "expected finalized WAV bytes: {report}"
    );
    assert!(
        report["peak"].as_f64().unwrap_or(0.0) > 0.05,
        "expected real non-silent audio peak: {report}"
    );
    assert!(
        captured_wav.is_file(),
        "published WAV missing at {}",
        captured_wav.display()
    );

    // 4. Verify the published WAV header and spectral content on real captured audio.
    let raw_wav = fs::read(&captured_wav).expect("read published WAV");
    let (hdr, samples) = decode_wav_f32_samples(&raw_wav);
    assert_eq!(hdr.sample_rate, 48_000);
    assert_eq!(hdr.channels, 2);
    assert_eq!(hdr.bit_depth, 32);
    assert!(
        samples.len() >= 2 * 20_000,
        "too few samples: {}",
        samples.len()
    );

    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    assert!(peak > 0.05, "captured WAV is silent (peak={peak})");

    let p_ch0_440 = goertzel_power(&samples, 2, 0, hdr.sample_rate, 440.0);
    let p_ch0_880 = goertzel_power(&samples, 2, 0, hdr.sample_rate, 880.0);
    let p_ch0_off = goertzel_power(&samples, 2, 0, hdr.sample_rate, 1750.0);
    let p_ch1_880 = goertzel_power(&samples, 2, 1, hdr.sample_rate, 880.0);
    let p_ch1_440 = goertzel_power(&samples, 2, 1, hdr.sample_rate, 440.0);
    let p_ch1_off = goertzel_power(&samples, 2, 1, hdr.sample_rate, 1750.0);
    assert!(
        p_ch0_440 > p_ch0_off * 10.0 && p_ch0_440 > p_ch0_880 * 5.0,
        "left channel missing 440 Hz tone from sink monitor (440={p_ch0_440}, 880={p_ch0_880}, 1750={p_ch0_off})"
    );
    assert!(
        p_ch1_880 > p_ch1_off * 10.0 && p_ch1_880 > p_ch1_440 * 5.0,
        "right channel missing 880 Hz tone from sink monitor (880={p_ch1_880}, 440={p_ch1_440}, 1750={p_ch1_off})"
    );

    // 5. Scoped failure isolation: missing sink fails cleanly without creating a WAV,
    //    and subsequent list on the same PipeWire session still succeeds.
    let missing_wav = scratch.path().join("missing_sink.wav");
    let bad_args = json!({
        "device": "no-such-pipewire-sink",
        "kind": "monitor",
        "duration_ms": 200,
        "output": missing_wav.to_string_lossy()
    })
    .to_string();
    let bad_capture = Command::new(binary())
        .current_dir(&rt)
        .env("DISC_LIBRARY_DATA", &data)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args(["--desktop-audio-loopback", "start", &bad_args])
        .output()
        .expect("run missing-sink CLI start");
    assert!(
        !bad_capture.status.success(),
        "missing PipeWire sink must fail explicitly"
    );
    assert!(
        !missing_wav.exists(),
        "failed PipeWire capture must not publish a WAV file"
    );

    let list_after = Command::new(binary())
        .current_dir(&rt)
        .env("DISC_LIBRARY_DATA", &data)
        .env("XDG_RUNTIME_DIR", ".")
        .env("PIPEWIRE_RUNTIME_DIR", ".")
        .env("DBUS_SESSION_BUS_ADDRESS", dbus_addr)
        .args(["--desktop-audio-loopback", "list"])
        .output()
        .expect("run CLI list after scoped failure");
    assert!(list_after.status.success());
}
