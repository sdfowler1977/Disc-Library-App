//! End-to-end coverage for per-application audio capture and speaker mute.
//!
//! Every case drives the real shipped binary over the command line and over
//! the served JSON-RPC MCP surface. Where this machine runs an audio session,
//! a child process plays a known tone through the real session API and the
//! product records that process's audio per-node; the test then reads the
//! recording back off the filesystem and decodes it: RIFF/WAVE magic bytes,
//! the fmt and data chunk fields, the frame count against the requested
//! length, non-silent samples, and a Goertzel measurement that the recorded
//! audio is the tone that was played and not the other process's tone. Where
//! no audio session answers, the same requests must report the honest
//! unavailable error and write nothing.
//!
//! Nothing is mocked: the tones are written by this test, the child players
//! are real processes, and the recordings are the product's own files.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

/// Coordinates access to the shared host PipeWire graph and default speaker
/// mute across parallel test threads. Always lock `LIVE_GRAPH` before
/// `SPEAKER_MUTE` to prevent deadlock.
static LIVE_GRAPH: RwLock<()> = RwLock::new(());
static SPEAKER_MUTE: Mutex<()> = Mutex::new(());

struct LiveGuard {
    _mute: Option<MutexGuard<'static, ()>>,
    _graph_read: Option<RwLockReadGuard<'static, ()>>,
    _graph_write: Option<RwLockWriteGuard<'static, ()>>,
}

fn live_graph_shared(mutes_speakers: bool) -> LiveGuard {
    let graph_read = LIVE_GRAPH.read().unwrap_or_else(|e| e.into_inner());
    let mute = mutes_speakers.then(|| SPEAKER_MUTE.lock().unwrap_or_else(|e| e.into_inner()));
    LiveGuard {
        _mute: mute,
        _graph_read: Some(graph_read),
        _graph_write: None,
    }
}

fn live_graph_exclusive(mutes_speakers: bool) -> LiveGuard {
    let graph_write = LIVE_GRAPH.write().unwrap_or_else(|e| e.into_inner());
    let mute = mutes_speakers.then(|| SPEAKER_MUTE.lock().unwrap_or_else(|e| e.into_inner()));
    LiveGuard {
        _mute: mute,
        _graph_read: None,
        _graph_write: Some(graph_write),
    }
}

/// The operation the per-app audio surface is reached through everywhere.
const OPERATION: &str = "per_app_audio";

/// The ADTS sampling frequency index table, in index order.
const ADTS_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// One scratch folder: a data folder for the product's settings, a
/// recordings folder the captures land in, and the tone files beside them.
struct Scratch {
    root: PathBuf,
    data: PathBuf,
    recordings: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "disc-library-per-app-audio-e2e-{}-{}",
            std::process::id(),
            SCRATCHES.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&root).expect("the scratch root is created");
        let data = root.join("data");
        let recordings = root.join("recordings");
        for dir in [&data, &recordings] {
            fs::create_dir_all(dir).expect("every scratch folder is created");
        }
        Self {
            root,
            data,
            recordings,
        }
    }

    /// The environment every run of the shipped binary sees: an empty
    /// environment plus this scratch data folder and the live session's
    /// runtime directory, so no setting from the live home reaches the test.
    fn command(&self) -> Command {
        self.command_with(&runtime_dir())
    }

    fn command_with(&self, runtime: &Path) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", &self.data)
            .env("HOME", &self.data)
            .env("XDG_RUNTIME_DIR", runtime);
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(val) = std::env::var_os(key) {
                    command.env(key, val);
                }
            }
            command.env("USERPROFILE", &self.data);
        }
        command.current_dir(&self.data);
        command
    }

    fn operation(&self, input: Value) -> Value {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "the operation failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("the operation reports JSON")
    }

    fn operation_error(&self, input: Value) -> String {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            !output.status.success(),
            "the operation was expected to be refused"
        );
        String::from_utf8_lossy(&output.stderr).trim().to_owned()
    }

    fn try_operation(&self, input: Value) -> Result<Value, String> {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        if output.status.success() {
            serde_json::from_slice(&output.stdout)
                .map_err(|error| format!("the operation stdout is not JSON: {error}"))
        } else {
            Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
        }
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_PER_APP_AUDIO_E2E").is_none() {
            self.cleanup();
        }
    }
}

/// The session runtime directory this test process lives in. PipeWire
/// places its server socket there, so the shipped binary must see it.
fn runtime_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(output) = Command::new("id").arg("-u").output() {
        if output.status.success() {
            let uid = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            let dir = PathBuf::from(format!("/run/user/{uid}"));
            if dir.is_dir() {
                return dir;
            }
        }
    }
    PathBuf::from("/run/user/0")
}

/// The real `pw-cat` player, when this machine ships one.
fn pw_cat_path() -> Option<PathBuf> {
    let output = Command::new("which").arg("pw-cat").output().ok()?;
    if output.status.success() {
        let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

/// True only when the shipped binary can actually reach an audio session
/// and a real player is available to put audio through it.
fn live_audio_available(scratch: &Scratch) -> bool {
    pw_cat_path().is_some()
        && scratch
            .try_operation(json!({"action": "list_sessions"}))
            .is_ok_and(|value| value["status"] == json!("ok"))
}

/// The error a machine without an audio session must report, whichever
/// honest form this build takes.
fn assert_honest_error(stderr: &str) {
    assert!(
        stderr.contains("could not connect to a PipeWire server")
            || stderr.contains("requires PipeWire")
            || stderr.contains("Audio device enumerator")
            || stderr.contains("Process loopback"),
        "the no-session error is honest: {stderr}"
    );
}

/// When live player synthesis (`pw-cat`) is unavailable on this host, verify
/// that `list_sessions` either returns a valid session listing (e.g. Windows
/// WASAPI without `pw-cat`) or fails with an honest unavailable-session error.
fn verify_without_live_player(scratch: &Scratch) {
    #[cfg(target_os = "linux")]
    {
        assert_honest_error(&scratch.operation_error(json!({"action": "list_sessions"})));
    }
    #[cfg(not(target_os = "linux"))]
    {
        match scratch.try_operation(json!({"action": "list_sessions"})) {
            Ok(value) => {
                assert_eq!(value["status"], json!("ok"));
                assert!(value["count"].as_u64().is_some());
                assert!(value["sessions"].is_array());
            }
            Err(err) => assert_honest_error(&err),
        }
    }
}

/// A real stereo WAV file carrying one sine tone, written by this test for
/// the child player to play.
fn write_tone(path: &Path, frequency_hz: f32, seconds: f32) {
    let sample_rate: u32 = 48_000;
    let channels: u16 = 2;
    let frames = (seconds * sample_rate as f32).round() as usize;
    let mut body = Vec::with_capacity(frames * usize::from(channels) * 2);
    for frame in 0..frames {
        let value = (2.0 * std::f32::consts::PI * frequency_hz * frame as f32 / sample_rate as f32)
            .sin()
            * 0.8;
        let sample = (value * 32767.0).round() as i16;
        for _ in 0..channels {
            body.extend_from_slice(&sample.to_le_bytes());
        }
    }
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let mut document = Vec::with_capacity(44 + body.len());
    document.extend_from_slice(b"RIFF");
    document.extend_from_slice(&((36 + body.len()) as u32).to_le_bytes());
    document.extend_from_slice(b"WAVE");
    document.extend_from_slice(b"fmt ");
    document.extend_from_slice(&16u32.to_le_bytes());
    document.extend_from_slice(&1u16.to_le_bytes());
    document.extend_from_slice(&channels.to_le_bytes());
    document.extend_from_slice(&sample_rate.to_le_bytes());
    document.extend_from_slice(&byte_rate.to_le_bytes());
    document.extend_from_slice(&((u32::from(channels) * 2) as u16).to_le_bytes());
    document.extend_from_slice(&16u16.to_le_bytes());
    document.extend_from_slice(b"data");
    document.extend_from_slice(&(body.len() as u32).to_le_bytes());
    document.extend_from_slice(&body);
    fs::write(path, document).expect("the tone file is written");
}

/// A real multichannel WAV file where each channel carries its own sine tone.
fn write_multichannel_tones(
    path: &Path,
    sample_rate: u32,
    channel_frequencies: &[f32],
    seconds: f32,
) {
    let channels = channel_frequencies.len() as u16;
    let frames = (seconds * sample_rate as f32).round() as usize;
    let mut body = Vec::with_capacity(frames * usize::from(channels) * 2);
    for frame in 0..frames {
        for &frequency_hz in channel_frequencies {
            let value = (2.0 * std::f32::consts::PI * frequency_hz * frame as f32
                / sample_rate as f32)
                .sin()
                * 0.7;
            let sample = (value * 32767.0).round() as i16;
            body.extend_from_slice(&sample.to_le_bytes());
        }
    }
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let mut document = Vec::with_capacity(44 + body.len());
    document.extend_from_slice(b"RIFF");
    document.extend_from_slice(&((36 + body.len()) as u32).to_le_bytes());
    document.extend_from_slice(b"WAVE");
    document.extend_from_slice(b"fmt ");
    document.extend_from_slice(&16u32.to_le_bytes());
    document.extend_from_slice(&1u16.to_le_bytes());
    document.extend_from_slice(&channels.to_le_bytes());
    document.extend_from_slice(&sample_rate.to_le_bytes());
    document.extend_from_slice(&byte_rate.to_le_bytes());
    document.extend_from_slice(&((u32::from(channels) * 2) as u16).to_le_bytes());
    document.extend_from_slice(&16u16.to_le_bytes());
    document.extend_from_slice(b"data");
    document.extend_from_slice(&(body.len() as u32).to_le_bytes());
    document.extend_from_slice(&body);
    fs::write(path, document).expect("the multichannel tone file is written");
}

/// A child process that plays a tone until the test ends it, whatever the
/// test does in between.
struct ChildGuard {
    child: Child,
    pid: u32,
}

impl ChildGuard {
    fn spawn(tone: &Path) -> Self {
        let pw_cat = pw_cat_path().expect("pw-cat is on this machine");
        let child = Command::new(pw_cat)
            .arg("-p")
            .arg(tone)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("the tone child starts");
        let pid = child.id();
        Self { child, pid }
    }

    fn spawn_with_format(tone: &Path, rate: u32, channels: u16, channel_map: &str) -> Self {
        let pw_cat = pw_cat_path().expect("pw-cat is on this machine");
        let child = Command::new(pw_cat)
            .arg("-p")
            .arg("--target=0")
            .arg("--rate")
            .arg(rate.to_string())
            .arg("--channels")
            .arg(channels.to_string())
            .arg("--channel-map")
            .arg(channel_map)
            .arg(tone)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("the formatted tone child starts");
        let pid = child.id();
        Self { child, pid }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Polls `list_sessions` until the child process appears as an audio
/// session, then hands back the full report.
fn wait_for_session(scratch: &Scratch, pid: u32) -> Value {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(value) = scratch.try_operation(json!({"action": "list_sessions"})) {
            let found = value["sessions"].as_array().is_some_and(|sessions| {
                sessions.iter().any(|session| session["pid"] == json!(pid))
            });
            if found {
                return value;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the child process (pid {pid}) never appeared as an audio session"
        );
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// The decoded fields of one WAV file the product wrote.
struct WavFile {
    pcm_format: u16,
    channels: u16,
    sample_rate: u32,
    byte_rate: u32,
    block_align: u16,
    bits_per_sample: u16,
    channel_mask: u32,
    data_size: usize,
    samples: Vec<f32>,
}

/// Reads a WAV file back: asserts the RIFF/WAVE magic, walks the chunks,
/// and decodes 16-bit, 24-bit integer, or 32-bit float PCM payloads.
fn parse_wav(bytes: &[u8]) -> WavFile {
    assert!(bytes.len() > 12, "the recording is not truncated");
    assert_eq!(
        &bytes[0..4],
        b"RIFF",
        "the recording carries RIFF magic bytes"
    );
    assert_eq!(
        &bytes[8..12],
        b"WAVE",
        "the recording carries the WAVE form"
    );
    let mut offset = 12usize;
    let mut header: Option<(u16, u16, u32, u32, u16, u16, u32)> = None;
    let mut raw_data: Option<(usize, &[u8])> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .expect("size bytes"),
        ) as usize;
        let body = offset + 8;
        match id {
            b"fmt " if header.is_none() => {
                let le16 = |at: usize| {
                    u16::from_le_bytes(bytes[body + at..body + at + 2].try_into().expect("bytes"))
                };
                let le32 = |at: usize| {
                    u32::from_le_bytes(bytes[body + at..body + at + 4].try_into().expect("bytes"))
                };
                let fmt_tag = le16(0);
                let mask = if fmt_tag == 0xFFFE && size >= 40 {
                    le32(20)
                } else {
                    0
                };
                header = Some((fmt_tag, le16(2), le32(4), le32(8), le16(12), le16(14), mask));
            }
            b"data" if raw_data.is_none() => {
                let end = (body + size).min(bytes.len());
                raw_data = Some((size, &bytes[body..end]));
            }
            _ => {}
        }
        offset = body + size + (size & 1);
    }
    let (pcm_format, channels, sample_rate, byte_rate, block_align, bits, channel_mask) =
        header.expect("the recording carries a fmt chunk");
    let (data_size, payload) = raw_data.expect("the recording carries a data chunk");
    let samples = match bits {
        16 => payload
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.0)
            .collect(),
        24 => payload
            .chunks_exact(3)
            .map(|p| {
                let sign = if p[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                i32::from_le_bytes([p[0], p[1], p[2], sign]) as f32 / 8_388_608.0
            })
            .collect(),
        32 => payload
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect(),
        other => panic!("unexpected WAV bit depth {other}"),
    };
    WavFile {
        pcm_format,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample: bits,
        channel_mask,
        data_size,
        samples,
    }
}

/// The Goertzel magnitude of one frequency in a sample stream, normalised
/// by the sample count so streams of different lengths compare directly.
fn tone_magnitude(samples: &[f32], sample_rate: u32, frequency: f32) -> f32 {
    let count = samples.len() as f32;
    if count < 1.0 {
        return 0.0;
    }
    let delta = 2.0 * std::f32::consts::PI * frequency / sample_rate as f32;
    let coefficient = 2.0 * delta.cos();
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for &sample in samples {
        let s0 = sample + coefficient * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = s1 * s1 + s2 * s2 - coefficient * s1 * s2;
    power.max(0.0).sqrt() / count
}

/// The fields of one ADTS-framed AAC file, walked frame by frame.
struct AdtsStream {
    frames: usize,
    profile: u8,
    sampling_frequency_index: u8,
    channel_configuration: u8,
}

/// Walks every ADTS frame in the file and asserts the frames tile it
/// exactly, so a truncated or padded file cannot pass.
fn parse_adts(bytes: &[u8]) -> AdtsStream {
    assert!(!bytes.is_empty(), "the AAC recording is not empty");
    let mut offset = 0usize;
    let mut frames = 0usize;
    let mut profile = None;
    let mut frequency_index = None;
    let mut channels = None;
    while offset + 7 <= bytes.len() {
        assert_eq!(bytes[offset], 0xFF, "the ADTS syncword at {offset}");
        assert_eq!(
            bytes[offset + 1] & 0xF0,
            0xF0,
            "the ADTS syncword tail at {offset}"
        );
        let protection_absent = bytes[offset + 1] & 0x01;
        let frame_profile = (bytes[offset + 2] >> 6) & 0x03;
        let frame_frequency = (bytes[offset + 2] >> 2) & 0x0F;
        // Channel configuration is three bits: the low bit of byte 2 is its
        // high bit, and the high two bits of byte 3 are its low two.
        let frame_channels = ((bytes[offset + 2] & 0x01) << 2) | ((bytes[offset + 3] >> 6) & 0x03);
        // Frame length is thirteen bits: the low two of byte 3, all eight of
        // byte 4, and the high three of byte 5.
        let frame_length = (((bytes[offset + 3] & 0x03) as usize) << 11)
            | ((bytes[offset + 4] as usize) << 3)
            | ((bytes[offset + 5] >> 5) as usize);
        assert!(
            frame_length >= 7,
            "the ADTS frame length at {offset} is sane"
        );
        assert!(
            offset + frame_length <= bytes.len(),
            "the ADTS frame at {offset} fits the file"
        );
        profile = Some(frame_profile);
        frequency_index = Some(frame_frequency);
        channels = Some(frame_channels);
        offset += frame_length + usize::from(protection_absent == 0) * 2;
        frames += 1;
    }
    assert_eq!(offset, bytes.len(), "the ADTS frames tile the file exactly");
    AdtsStream {
        frames,
        profile: profile.expect("the first frame carries a profile"),
        sampling_frequency_index: frequency_index.expect("the first frame carries a rate"),
        channel_configuration: channels.expect("the first frame carries a layout"),
    }
}

/// A real served process speaking the product's own request protocol.
struct LiveServer {
    child: Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(root: &Path) -> Self {
        let data = root.join("data");
        let port = free_port();
        // The served surface only starts once the shipped settings turn MCP
        // on, exactly as the Connections panel does.
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).expect("the MCP switch is written");
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", &data)
            .env("HOME", &data)
            .env("XDG_RUNTIME_DIR", runtime_dir())
            .arg("--serve")
            .arg(port.to_string())
            .current_dir(&data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(val) = std::env::var_os(key) {
                    command.env(key, val);
                }
            }
            command.env("USERPROFILE", &data);
        }
        #[cfg(unix)]
        reset_default_interrupt_signals(&mut command);
        let mut child = command.spawn().expect("the served process starts");
        let stdout = child.stdout.as_mut().expect("the served stdout");
        let mut lines = BufReader::new(stdout);
        let mut banner = String::new();
        lines.read_line(&mut banner).expect("the served banner");
        let endpoint = banner
            .split_whitespace()
            .find(|word| word.contains("/mcp"))
            .unwrap_or_else(|| panic!("the served banner names an endpoint: {banner}"))
            .to_owned();
        assert!(endpoint.contains("127.0.0.1"), "the endpoint is local");
        assert!(endpoint.contains(&port.to_string()));
        let key_path = data.join("server.key");
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(text) = fs::read_to_string(&key_path) {
                key = text.trim().to_owned();
                if !key.is_empty() {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(!key.is_empty(), "the served key was written");
        Self { child, port, key }
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the port answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Authorization: Bearer {key}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {len}\r\n\
             Connection: close\r\n\
             \r\n\
             {body}",
            port = self.port,
            key = self.key,
            len = body.len(),
        )
        .expect("the request is written");
        stream.flush().expect("the request is flushed");
        let mut raw = Vec::new();
        BufReader::new(stream)
            .read_to_end(&mut raw)
            .expect("the response is read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let split = text
            .find("\r\n\r\n")
            .expect("the served surface answers with a header block");
        let head = &text[..split];
        let body = &text[split + 4..];
        assert!(
            head.contains("200"),
            "the served surface refused the request: {head}"
        );
        serde_json::from_str(body).expect("the response is JSON")
    }

    fn call(&self, tool: &str, input: Value) -> Value {
        let response = self.request(
            "tools/call",
            json!({"name": tool, "arguments": {"input": input}}),
        );
        assert!(
            response["result"]["isError"] != true,
            "the served call was refused: {response}"
        );
        let content = &response["result"]["structuredContent"];
        assert!(
            content.is_object(),
            "the served call reports structured content: {response}"
        );
        content.clone()
    }

    fn call_error(&self, tool: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_eq!(
            response["result"]["isError"],
            json!(true),
            "expected MCP isError: true for {arguments}, got: {response}"
        );
        response
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is reserved");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}

/// Every malformed request the operation can be handed is refused with an
/// explanation, never clamped, and no refused request ever writes a file.
/// The refusals happen before the audio session is touched, so this holds
/// with or without one.
#[test]
fn strict_validation_refuses_malformed_requests() {
    let scratch = Scratch::new();
    let output = scratch.recordings.join("never-written.wav");
    let wrong_extension = scratch.recordings.join("wrong-extension.mp3");
    let start = |extra: Value| {
        let mut value = json!({
            "action": "start",
            "pid": 790,
            "audio_source": "per_application",
            "format": "wav",
            "output": output.display().to_string(),
            "mute_speakers": true,
            "duration_ms": 100,
        });
        if let (Some(map), Some(extra_map)) = (value.as_object_mut(), extra.as_object()) {
            for (key, item) in extra_map {
                map.insert(key.clone(), item.clone());
            }
        }
        value
    };
    let cases: Vec<(Value, &str)> = vec![
        (json!({"pid": 1}), "needs an action"),
        (json!({"action": 7}), "must be text"),
        (json!({"action": "record"}), "has no record action"),
        (json!({"action": "status", "bogus": 1}), "unknown field"),
        (
            json!({"action": "list_sessions", "pid": 1}),
            "unknown field",
        ),
        (start(json!({"pid": Value::Null})), "needs a pid"),
        (start(json!({"pid": 0})), "between 1 and 4294967295"),
        (start(json!({"pid": -5})), "between 1 and 4294967295"),
        (
            start(json!({"pid": "7"})),
            "The pid must be a whole number.",
        ),
        (
            start(json!({"format": "mp3"})),
            "Unsupported per-app audio format",
        ),
        (
            start(json!({"output": wrong_extension.display().to_string()})),
            "must end in .wav",
        ),
        (start(json!({"output": ""})), "must not be blank"),
        (start(json!({"duration_ms": 0})), "at least 1"),
        (start(json!({"bitrate_kbps": 15})), "bitrate_kbps"),
        (start(json!({"bitrate_kbps": 4609})), "bitrate_kbps"),
        (
            start(json!({
                "format": "aac",
                "output": scratch.recordings.join("stereo-over.aac").display().to_string(),
                "sample_rate": 48000,
                "channels": 2,
                "bitrate_kbps": 577,
            })),
            "bitrate_kbps",
        ),
        (start(json!({"sample_rate": 0})), "sample_rate"),
        (start(json!({"channels": 0})), "channels"),
        (start(json!({"channels": 65})), "channels"),
        (
            start(json!({"channel_layout": "surround_9_9"})),
            "channel_layout",
        ),
        (
            start(json!({"channels": 2, "channel_layout": "surround_5_1"})),
            "conflicts",
        ),
        (start(json!({"channel_map": ["INVALID"]})), "channel_map"),
        (
            start(json!({
                "format": "flac",
                "output": scratch.recordings.join("too-wide.flac").display().to_string(),
                "channels": 10,
            })),
            "FLAC supports 1 to 8 channels",
        ),
        (
            start(json!({
                "format": "aac",
                "output": scratch.recordings.join("too-fast.aac").display().to_string(),
                "sample_rate": 192000,
            })),
            "AAC-LC ADTS",
        ),
        (
            start(json!({
                "format": "aac",
                "output": scratch.recordings.join("seven-ch.aac").display().to_string(),
                "channels": 7,
            })),
            "AAC-LC supports",
        ),
        (start(json!({"bit_depth": 20})), "bit_depth"),
        (start(json!({"window": "title:class:exe"})), "exactly one"),
        (
            start(json!({"match_priority": "unknown"})),
            "match_priority",
        ),
        (start(json!({"overwrite": "yes"})), "truth value"),
        (
            start(json!({"duration_ms": 2.5})),
            "whole number of milliseconds",
        ),
        (
            start(json!({"mute_speakers": "yes"})),
            "must be a truth value",
        ),
        (start(json!({"mute_speakers": 1})), "must be a truth value"),
        // The mode and audio source fields are refused like every other field.
        (
            start(json!({"mode": "whole_tree"})),
            "Unsupported per-app audio mode",
        ),
        (start(json!({"mode": 7})), "The mode must be text."),
        (
            start(json!({"audio_source": "monitor"})),
            "Unsupported capture audio source",
        ),
        (
            start(json!({"audio_source": 7})),
            "The audio source must be text.",
        ),
    ];
    for (input, expected) in cases {
        let error = scratch.operation_error(input.clone());
        assert!(
            error.contains(expected),
            "the refusal for {input} mentions {expected:?}: {error}"
        );
    }
    assert!(!output.exists(), "no refused request wrote the recording");
    assert!(
        !wrong_extension.exists(),
        "no refused request wrote the mislabelled recording"
    );
}

/// With no audio session answering, every surface of the operation reports
/// the honest unavailable error and writes nothing at all.
#[cfg(target_os = "linux")]
#[test]
fn without_an_audio_server_the_operation_reports_an_honest_error() {
    let scratch = Scratch::new();
    let empty_runtime = scratch.root.join("empty-runtime");
    fs::create_dir_all(&empty_runtime).expect("the empty runtime folder is created");

    let listed = scratch
        .command_with(&empty_runtime)
        .arg(format!("--{OPERATION}"))
        .arg(json!({"action": "list_sessions"}).to_string())
        .output()
        .expect("the shipped binary runs");
    assert!(
        !listed.status.success(),
        "list_sessions refuses without a server"
    );
    assert_honest_error(&String::from_utf8_lossy(&listed.stderr));

    let ghost = scratch.recordings.join("ghost.wav");
    let started = scratch
        .command_with(&empty_runtime)
        .arg(format!("--{OPERATION}"))
        .arg(
            json!({
                "action": "start",
                "pid": 1,
                "audio_source": "per_application",
                "format": "wav",
                "output": ghost.display().to_string(),
                "mute_speakers": true,
                "duration_ms": 100,
            })
            .to_string(),
        )
        .output()
        .expect("the shipped binary runs");
    assert!(!started.status.success(), "start refuses without a server");
    assert_honest_error(&String::from_utf8_lossy(&started.stderr));
    assert!(!ghost.exists(), "the refused recording writes nothing");
}

/// A running child player appears in `list_sessions` under its own pid and
/// node, and a process that produces no audio is refused honestly with the
/// speakers restored even on that failure path.
#[test]
fn list_sessions_reports_a_live_child_and_a_silent_pid_is_refused() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    let listed = wait_for_session(&scratch, child.pid);
    assert_eq!(listed["status"], json!("ok"));
    let sessions = listed["sessions"].as_array().expect("the session report");
    assert_eq!(listed["count"], json!(sessions.len()));
    let entry = sessions
        .iter()
        .find(|session| session["pid"] == json!(child.pid))
        .expect("the child is listed among the sessions");
    assert!(
        entry["node_id"].as_i64().is_some_and(|node| node > 0),
        "the session carries a real node id: {entry}"
    );
    assert!(
        entry["name"]
            .as_str()
            .is_some_and(|name| !name.trim().is_empty()),
        "the session carries the process name: {entry}"
    );

    // This test process itself produces no audio: the start action must
    // refuse it honestly, and the mute guard must restore the speakers on
    // that failure path.
    let ghost = scratch.recordings.join("silent-pid.wav");
    let failed = scratch.try_operation(json!({
        "action": "start",
        "pid": std::process::id(),
        "audio_source": "per_application",
        "format": "wav",
        "output": ghost.display().to_string(),
        "mute_speakers": true,
        "duration_ms": 100,
    }));
    let error = failed.expect_err("a process with no audio stream is refused");
    assert!(
        error.contains("has no audio output stream"),
        "the refusal is honest: {error}"
    );
    assert!(!ghost.exists(), "the refused recording writes nothing");
}

/// The full recording leg: a known tone played by a child process is
/// captured per-node into a real WAV file whose magic bytes, header fields,
/// frame count, duration, loudness and spectrum all match what was played,
/// and the speakers come back exactly as they were.
#[test]
fn a_known_tone_is_captured_to_a_real_wav_file() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let output = scratch.recordings.join("capture.wav");
    let recorded = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "wav",
        "output": output.display().to_string(),
        "mute_speakers": true,
        "duration_ms": 2000,
    }));
    assert_eq!(recorded["status"], json!("stopped"));
    assert_eq!(recorded["pid"], json!(child.pid));
    assert_eq!(recorded["mode"], json!("single_pid"));
    assert_eq!(recorded["format"], json!("wav"));
    assert_eq!(recorded["sample_rate"], json!(48000));
    assert_eq!(recorded["channels"], json!(2));
    assert_eq!(recorded["muted_speakers"], json!(true));
    assert_eq!(
        recorded["restored_mute"], recorded["previous_mute"],
        "the previous mute state always comes back"
    );

    let frames = recorded["frames"].as_u64().expect("the frame count");
    assert!(
        (67_200..=124_800).contains(&frames),
        "the recorded frame count matches the requested length: {frames}"
    );
    let duration = recorded["duration_seconds"].as_f64().expect("the duration");
    assert!(
        (1.4..=2.6).contains(&duration),
        "the recorded duration matches the request: {duration}"
    );

    let bytes = fs::read(&output).expect("the recording landed on disk");
    assert_eq!(
        recorded["bytes"].as_u64(),
        Some(bytes.len() as u64),
        "the reported size is the real file size"
    );
    let wav = parse_wav(&bytes);
    assert_eq!(wav.pcm_format, 1, "the container holds uncompressed PCM");
    assert_eq!(wav.channels, 2, "the recording is stereo");
    assert_eq!(wav.sample_rate, 48000);
    assert_eq!(wav.bits_per_sample, 16);
    assert_eq!(wav.block_align, 4);
    assert_eq!(
        wav.byte_rate,
        48000 * 2 * 2,
        "the byte rate matches the format"
    );
    assert_eq!(
        wav.data_size,
        frames as usize * 2 * 2,
        "the data chunk holds exactly the reported frames"
    );
    assert_eq!(
        bytes.len(),
        82 + wav.data_size,
        "the file is one header plus exactly that payload"
    );

    let mono: Vec<f32> = wav
        .samples
        .iter()
        .step_by(wav.channels as usize)
        .copied()
        .collect();
    let peak = mono
        .iter()
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    assert!(peak > 0.05, "the recording is not silent: peak {peak}");
    let near = tone_magnitude(&mono, wav.sample_rate, 440.0);
    let far = tone_magnitude(&mono, wav.sample_rate, 880.0);
    assert!(near > 0.05, "the captured audio carries the tone: {near}");
    assert!(
        near > 20.0 * far,
        "the captured audio is the 440 Hz tone that was played: near {near}, far {far}"
    );
}

#[cfg(unix)]
fn reset_default_interrupt_signals(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;
    // SAFETY: signal() with SIG_DFL is async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            signal(SIGINT, SIG_DFL);
            signal(SIGTERM, SIG_DFL);
            Ok(())
        });
    }
}

/// An interrupt signal ends a self-contained recording early: the file is
/// written with what was captured, the recording stops well before its full
/// requested length, and under a known default disposition the process exits
/// on the re-raised signal after finalizing the recording.
#[test]
fn an_interrupt_finalizes_the_recording_early() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let output = scratch.recordings.join("interrupted.wav");
    let mut command = scratch.command();
    command
        .arg(format!("--{OPERATION}"))
        .arg(
            json!({
                "action": "start",
                "pid": child.pid,
                "audio_source": "per_application",
                "format": "wav",
                "output": output.display().to_string(),
                "mute_speakers": true,
                "duration_ms": 3_600_001,
            })
            .to_string(),
        )
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    reset_default_interrupt_signals(&mut command);
    let mut recorder = command.spawn().expect("the recording process starts");

    // Let the recording run, then interrupt it well before its full length.
    std::thread::sleep(Duration::from_millis(2500));
    let delivered = Command::new("kill")
        .arg("-INT")
        .arg(recorder.id().to_string())
        .status()
        .expect("kill delivers the interrupt");
    assert!(delivered.success(), "the interrupt signal was delivered");

    let deadline = Instant::now() + Duration::from_secs(10);
    let _status = loop {
        if let Some(status) = recorder.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = recorder.kill();
            let _ = recorder.wait();
            panic!("the recording did not finalize after interruption");
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            _status.signal(),
            Some(2),
            "with SIG_DFL restored, the recorder must exit by SIGINT after finalizing: {_status:?}"
        );
    }

    let bytes = fs::read(&output).expect("the interrupted recording landed on disk");
    let wav = parse_wav(&bytes);
    let frames = wav.data_size / (wav.channels as usize * 2);
    assert!(
        frames > 0,
        "the interrupted recording still holds its capture"
    );
    assert!(
        frames < 9 * 48000,
        "the recording requested for over an hour should end promptly: {frames} frames"
    );
    let mono: Vec<f32> = wav
        .samples
        .iter()
        .step_by(wav.channels as usize)
        .copied()
        .collect();
    let near = tone_magnitude(&mono, wav.sample_rate, 440.0);
    assert!(
        near > 0.05,
        "the interrupted recording carries the tone: {near}"
    );
}

/// Under a known default disposition, both SIGINT and SIGTERM finalize an
/// active per-application recording and then terminate the process via the
/// restored disposition — both for one-shot CLI recordings (exiting on the
/// re-raised signal) and for the headless server (restoring its shutdown
/// handler so the server exits cleanly after finalizing).
#[cfg(unix)]
#[test]
fn default_disposition_sigint_and_sigterm_finalize_and_exit_the_process() {
    use std::os::unix::process::ExitStatusExt;

    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440-signals.wav");
    write_tone(&tone, 440.0, 20.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    for (flag, signo, tag) in [("-INT", 2, "sigint"), ("-TERM", 15, "sigterm")] {
        // 1. One-shot CLI recording with known SIG_DFL must finalize and exit on `signo`.
        let cli_out = scratch.recordings.join(format!("cli-{tag}.wav"));
        let mut command = scratch.command();
        command
            .arg(format!("--{OPERATION}"))
            .arg(
                json!({
                    "action": "start",
                    "pid": child.pid,
                    "audio_source": "per_application",
                    "format": "wav",
                    "output": cli_out.display().to_string(),
                    "mute_speakers": false,
                    "duration_ms": 3_600_001,
                })
                .to_string(),
            )
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        reset_default_interrupt_signals(&mut command);
        let mut recorder = command.spawn().expect("the CLI recorder starts");

        std::thread::sleep(Duration::from_millis(1800));
        let delivered = Command::new("kill")
            .arg(flag)
            .arg(recorder.id().to_string())
            .status()
            .expect("kill delivers the signal");
        assert!(delivered.success(), "kill {flag} succeeded");

        let deadline = Instant::now() + Duration::from_secs(10);
        let status = loop {
            if let Some(status) = recorder.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = recorder.kill();
                let _ = recorder.wait();
                panic!("CLI recorder did not exit after {tag}");
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        assert_eq!(
            status.signal(),
            Some(signo),
            "CLI recorder with SIG_DFL must terminate via {tag} ({signo}), got {status:?}"
        );
        let bytes = fs::read(&cli_out).expect("CLI recording finalized on disk");
        let wav = parse_wav(&bytes);
        assert!(
            wav.data_size > 0,
            "CLI recording carries audio frames for {tag}"
        );
        let mono: Vec<f32> = wav
            .samples
            .iter()
            .step_by(wav.channels as usize)
            .copied()
            .collect();
        let near = tone_magnitude(&mono, wav.sample_rate, 440.0);
        assert!(
            near > 0.05,
            "CLI recording carries the 440 Hz tone for {tag}: {near}"
        );

        // 2. Headless server with an active recording must finalize the file and exit
        //    once the prior shutdown handler is restored and the signal is re-raised.
        let srv_out = scratch.recordings.join(format!("serve-{tag}.wav"));
        let mut server = LiveServer::start(&scratch.root);
        let started = server.call(
            OPERATION,
            json!({
                "action": "start",
                "pid": child.pid,
                "audio_source": "per_application",
                "format": "wav",
                "output": srv_out.display().to_string(),
                "mute_speakers": false,
            }),
        );
        assert_eq!(started["status"], json!("recording"));

        std::thread::sleep(Duration::from_millis(1500));
        let delivered = Command::new("kill")
            .arg(flag)
            .arg(server.child.id().to_string())
            .status()
            .expect("kill delivers the signal to server");
        assert!(delivered.success(), "kill {flag} to server succeeded");

        let deadline = Instant::now() + Duration::from_secs(10);
        let srv_status = loop {
            if let Some(status) = server.child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = server.child.kill();
                let _ = server.child.wait();
                panic!("headless server stayed alive after {tag} instead of exiting");
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        assert!(
            srv_status.success() || srv_status.signal() == Some(signo),
            "headless server must exit cleanly or by {tag}, got {srv_status:?}"
        );
        let bytes = fs::read(&srv_out).expect("server recording finalized on disk");
        let wav = parse_wav(&bytes);
        assert!(
            wav.data_size > 0,
            "server recording carries audio frames for {tag}"
        );
    }
}

/// An interrupt signal ends an active recording without any further request:
/// the recording's watcher finalizes it - the file lands on disk - and
/// restoring the server's prior shutdown handler lets the served process exit
/// after finalizing.
#[test]
fn an_interrupt_ends_an_active_recording_without_a_request() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let output = scratch.recordings.join("active-interrupted.wav");
    let mut server = LiveServer::start(&scratch.root);
    let started = server.call(
        OPERATION,
        json!({
            "action": "start",
            "pid": child.pid,
            "audio_source": "per_application",
            "format": "wav",
            "output": output.display().to_string(),
            "mute_speakers": true,
        }),
    );
    assert_eq!(started["status"], json!("recording"));

    // Interrupt the served process itself; the recording's watcher ends it.
    std::thread::sleep(Duration::from_millis(1500));
    let delivered = Command::new("kill")
        .arg("-INT")
        .arg(server.child.id().to_string())
        .status()
        .expect("kill delivers the interrupt");
    assert!(delivered.success(), "the interrupt signal was delivered");

    // The watcher finalizes the recording: the file lands on disk before the
    // prior shutdown handler is restored and the signal is re-raised.
    let deadline = Instant::now() + Duration::from_secs(10);
    let _status = loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = server.child.kill();
            let _ = server.child.wait();
            panic!("the served process did not exit after finalizing the interrupted recording");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert!(
            _status.success() || _status.signal() == Some(2),
            "the served process exited cleanly or by SIGINT: {_status:?}"
        );
    }
    let bytes = fs::read(&output).expect("the interrupted recording landed on disk");
    let wav = parse_wav(&bytes);
    assert!(wav.data_size > 0, "the file holds the capture");
}

/// The other two containers carry their real magic bytes and real encoded
/// audio: a fLaC stream for FLAC and ADTS-framed AAC-LC for AAC, whose
/// frame walk tiles the file and matches the reported duration.
#[test]
fn flac_and_aac_outputs_carry_their_real_magic() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let flac = scratch.recordings.join("capture.flac");
    let flac_result = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "flac",
        "output": flac.display().to_string(),
        "mute_speakers": true,
        "duration_ms": 1200,
    }));
    assert_eq!(flac_result["status"], json!("stopped"));
    assert_eq!(flac_result["restored_mute"], flac_result["previous_mute"]);
    let flac_bytes = fs::read(&flac).expect("the FLAC recording landed");
    assert_eq!(
        flac_result["bytes"].as_u64(),
        Some(flac_bytes.len() as u64),
        "the reported FLAC size is the real file size"
    );
    assert_eq!(&flac_bytes[0..4], b"fLaC", "the FLAC magic bytes");
    assert!(
        flac_bytes.len() > 1000,
        "the FLAC file carries real encoded audio: {} bytes",
        flac_bytes.len()
    );

    let aac = scratch.recordings.join("capture.aac");
    let aac_result = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "aac",
        "bitrate_kbps": 320,
        "output": aac.display().to_string(),
        "mute_speakers": true,
        "duration_ms": 1200,
    }));
    assert_eq!(aac_result["status"], json!("stopped"));
    assert_eq!(aac_result["bitrate_kbps"], 320);
    assert_eq!(aac_result["restored_mute"], aac_result["previous_mute"]);
    let aac_bytes = fs::read(&aac).expect("the AAC recording landed");
    assert_eq!(
        aac_result["bytes"].as_u64(),
        Some(aac_bytes.len() as u64),
        "the reported AAC size is the real file size"
    );
    let stream = parse_adts(&aac_bytes);
    assert_eq!(stream.profile, 1, "the stream is AAC-LC");
    assert_eq!(stream.sampling_frequency_index, 3, "the stream is 48 kHz");
    assert_eq!(stream.channel_configuration, 2, "the stream is stereo");
    let adts_rate = ADTS_RATES[stream.sampling_frequency_index as usize];
    let adts_duration = stream.frames as f64 * 1024.0 / adts_rate as f64;
    let reported = aac_result["duration_seconds"]
        .as_f64()
        .expect("the duration");
    assert!(
        (1.0..=1.6).contains(&reported),
        "the AAC duration matches the request: {reported}"
    );
    assert!(
        (adts_duration - reported).abs() < 0.25,
        "the ADTS frames tile the reported duration: {adts_duration} vs {reported}"
    );
}

/// Two processes play two different tones at once. Recording one captures
/// its tone and excludes the other's: the per-node capture follows the
/// target process, not the mixed speakers.
#[test]
fn a_second_process_audio_is_excluded() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone_low = scratch.root.join("tone-440.wav");
    let tone_high = scratch.root.join("tone-880.wav");
    write_tone(&tone_low, 440.0, 12.0);
    write_tone(&tone_high, 880.0, 12.0);
    let low = ChildGuard::spawn(&tone_low);
    let high = ChildGuard::spawn(&tone_high);
    wait_for_session(&scratch, low.pid);
    wait_for_session(&scratch, high.pid);
    // Let both streams settle into the session before recording one.
    std::thread::sleep(Duration::from_millis(300));

    let output = scratch.recordings.join("excluded.wav");
    let recorded = scratch.operation(json!({
        "action": "start",
        "pid": low.pid,
        "audio_source": "per_application",
        "format": "wav",
        "output": output.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1500,
    }));
    assert_eq!(recorded["status"], json!("stopped"));
    assert_eq!(recorded["pid"], json!(low.pid));
    assert_eq!(recorded["muted_speakers"], json!(false));

    let bytes = fs::read(&output).expect("the recording landed on disk");
    let wav = parse_wav(&bytes);
    let mono: Vec<f32> = wav
        .samples
        .iter()
        .step_by(wav.channels as usize)
        .copied()
        .collect();
    let peak = mono
        .iter()
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    assert!(peak > 0.05, "the target process is captured: peak {peak}");
    let near = tone_magnitude(&mono, wav.sample_rate, 440.0);
    let far = tone_magnitude(&mono, wav.sample_rate, 880.0);
    assert!(near > 0.05, "the target tone is present: {near}");
    assert!(
        near > 20.0 * far,
        "the other process's audio is excluded: near {near}, far {far}"
    );
}

/// The served MCP surface registers the operation with a strict schema and
/// runs it for real: listing, an idle status, an honest refusal of stop
/// while idle, strict field rejection, and an active recording that lives
/// in the served process and spans separate requests.
#[test]
fn the_served_mcp_surface_runs_the_operation() {
    let _live = live_graph_shared(true);
    let scratch = Scratch::new();
    let mut server = LiveServer::start(&scratch.root);

    let listed = server.request("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().expect("the tool list");
    let tool = tools
        .iter()
        .find(|tool| tool["name"].as_str() == Some(OPERATION))
        .expect("per_app_audio is registered on the served surface");
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(properties["pid"]["minimum"], 1);
    assert_eq!(properties["pid"]["maximum"], u32::MAX);
    assert_eq!(properties["duration_ms"]["minimum"], 1);
    assert!(properties["duration_ms"].get("maximum").is_none());
    assert_eq!(properties["output"]["minLength"], 1);
    assert_eq!(properties["bit_depth"]["enum"], json!([16, 24, 32]));
    assert_eq!(
        properties["match_priority"]["enum"],
        json!(["class", "executable", "title"])
    );
    assert_eq!(properties["sample_rate"]["minimum"], 1);
    assert_eq!(properties["sample_rate"]["maximum"], u32::MAX);
    assert_eq!(properties["channels"]["minimum"], 1);
    assert_eq!(properties["channels"]["maximum"], 64);
    assert_eq!(properties["bitrate_kbps"]["minimum"], 16);
    assert_eq!(properties["bitrate_kbps"]["maximum"], 4608);
    assert_eq!(
        properties["channel_layout"]["enum"],
        json!([
            "source",
            "mono",
            "stereo",
            "surround_2_1",
            "surround_3_0",
            "surround_4_0",
            "surround_5_0",
            "surround_5_1",
            "surround_7_1"
        ])
    );
    assert_eq!(properties["channel_map"]["type"], json!("array"));
    assert_eq!(properties["channel_map"]["maxItems"], 64);
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the per-app audio schema enforces strict fields"
    );
    for prop in [
        "input",
        "action",
        "pid",
        "mode",
        "audio_source",
        "format",
        "output",
        "mute_speakers",
        "duration_ms",
    ] {
        assert!(
            tool["inputSchema"]["properties"].get(prop).is_some(),
            "the per-app audio MCP schema is missing property {prop}: {tool}"
        );
    }
    assert_eq!(
        tool["inputSchema"]["properties"]["action"]["enum"],
        json!(["list_sessions", "start", "stop", "status"]),
        "the action enum names every operation action"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["format"]["enum"],
        json!(["wav", "flac", "aac"]),
        "the format enum names every supported format"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["mode"]["enum"],
        json!([
            "single_pid",
            "include_tree",
            "exclude_from_system_mix",
            "exclude_tree"
        ]),
        "the mode enum names all process selection modes"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["audio_source"]["enum"],
        json!(["system_loopback", "per_application"]),
        "the audio source enum names both sources"
    );

    if !live_audio_available(&scratch) {
        #[cfg(target_os = "linux")]
        {
            let refused =
                server.call_error(OPERATION, json!({"input": {"action": "list_sessions"}}));
            assert_honest_error(
                refused["result"]["content"][0]["text"]
                    .as_str()
                    .expect("the refusal carries text"),
            );
        }
        #[cfg(not(target_os = "linux"))]
        {
            let sessions = server.call(OPERATION, json!({"action": "list_sessions"}));
            assert_eq!(sessions["status"], json!("ok"));
            assert!(sessions["count"].as_u64().is_some());

            let idle = server.call(OPERATION, json!({"action": "status"}));
            assert_eq!(idle["status"], json!("idle"));
            assert_eq!(idle["recording"], json!(false));

            let stop_refused = server.call_error(OPERATION, json!({"action": "stop"}));
            assert!(
                stop_refused["result"]["content"][0]["text"]
                    .as_str()
                    .expect("the refusal carries text")
                    .contains("No per-app audio recording is active"),
                "stopping an idle server is refused honestly: {stop_refused}"
            );

            let strict_refused = server.call_error(
                OPERATION,
                json!({"input": {"action": "status", "bogus": 1}}),
            );
            let strict_text = strict_refused["result"]["content"][0]["text"]
                .as_str()
                .expect("the refusal carries text");
            assert!(
                strict_text.to_ascii_lowercase().contains("unknown")
                    && strict_text.contains("bogus"),
                "unknown fields are refused on the served surface: {strict_refused}"
            );
        }
        server.stop();
        scratch.cleanup();
        return;
    }

    let sessions = server.call(OPERATION, json!({"action": "list_sessions"}));
    assert_eq!(sessions["status"], json!("ok"));
    assert!(
        sessions["count"].as_u64().is_some(),
        "the served listing counts the sessions: {sessions}"
    );

    let idle = server.call(OPERATION, json!({"action": "status"}));
    assert_eq!(idle["status"], json!("idle"));
    assert_eq!(idle["recording"], json!(false));

    let stop_refused = server.call_error(OPERATION, json!({"action": "stop"}));
    assert!(
        stop_refused["result"]["content"][0]["text"]
            .as_str()
            .expect("the refusal carries text")
            .contains("No per-app audio recording is active"),
        "stopping an idle server is refused honestly: {stop_refused}"
    );

    let strict_refused = server.call_error(
        OPERATION,
        json!({"input": {"action": "status", "bogus": 1}}),
    );
    let strict_text = strict_refused["result"]["content"][0]["text"]
        .as_str()
        .expect("the refusal carries text");
    assert!(
        strict_text.to_ascii_lowercase().contains("unknown") && strict_text.contains("bogus"),
        "unknown fields are refused on the served surface: {strict_refused}"
    );

    // The active recording lives in the served process and spans requests.
    let tone = scratch.root.join("tone-serve.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let output = scratch.recordings.join("served.wav");
    let started = server.call(
        OPERATION,
        json!({
            "action": "start",
            "pid": child.pid,
            "audio_source": "per_application",
            "format": "wav",
            "output": output.display().to_string(),
            "mute_speakers": true,
        }),
    );
    assert_eq!(started["status"], json!("recording"));
    assert_eq!(started["pid"], json!(child.pid));
    assert_eq!(started["mode"], json!("single_pid"));
    assert_eq!(started["muted_speakers"], json!(true));

    std::thread::sleep(Duration::from_millis(1500));

    let status = server.call(OPERATION, json!({"action": "status"}));
    assert_eq!(status["status"], json!("recording"));
    assert_eq!(status["pid"], json!(child.pid));
    assert_eq!(status["mode"], json!("single_pid"));
    assert!(
        status["frames_captured"].as_u64().unwrap_or(0) > 0,
        "frames accrue while the served recording runs: {status}"
    );
    assert!(
        status["elapsed_ms"].as_u64().unwrap_or(0) >= 1000,
        "the served status reports real elapsed time: {status}"
    );

    let stopped = server.call(OPERATION, json!({"action": "stop"}));
    assert_eq!(stopped["status"], json!("stopped"));
    assert_eq!(stopped["restored_mute"], stopped["previous_mute"]);
    assert!(stopped["frames"].as_u64().unwrap_or(0) > 0);

    let bytes = fs::read(&output).expect("the served recording landed");
    let wav = parse_wav(&bytes);
    assert_eq!(wav.pcm_format, 1);
    assert_eq!(wav.channels, 2);
    assert_eq!(wav.sample_rate, 48000);
    assert_eq!(wav.bits_per_sample, 16);
    let peak = wav
        .samples
        .iter()
        .step_by(wav.channels as usize)
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    assert!(
        peak > 0.05,
        "the served recording is not silent: peak {peak}"
    );

    server.stop();
    scratch.cleanup();
}

/// The capture audio source gate: a valid start that does not name the
/// per_application source - and one that names the standing system
/// loopback source explicitly - is refused with an explanation, while an
/// unknown source is refused by name. The gate runs before any capture, so
/// this holds with or without an audio session, and nothing is written.
#[test]
fn the_audio_source_gate_is_honest() {
    let scratch = Scratch::new();
    let output = scratch.recordings.join("gate.wav");
    let base = |audio_source: Value| {
        json!({
            "action": "start",
            "pid": 4242,
            "audio_source": audio_source,
            "format": "wav",
            "output": output.display().to_string(),
            "duration_ms": 100,
        })
    };

    let implicit = scratch
        .try_operation(json!({
            "action": "start",
            "pid": 4242,
            "format": "wav",
            "output": output.display().to_string(),
            "duration_ms": 100,
        }))
        .expect_err("a start without the per_application source is refused");
    assert!(
        implicit.contains("system loopback"),
        "the refusal names the standing source: {implicit}"
    );
    assert!(
        implicit.contains("per_application"),
        "the refusal names the source that records: {implicit}"
    );

    let explicit = scratch
        .try_operation(base(json!("system_loopback")))
        .expect_err("the explicit system_loopback source is refused too");
    assert!(
        explicit.contains("system loopback"),
        "the explicit refusal is honest: {explicit}"
    );

    let bogus = scratch
        .try_operation(base(json!("monitor")))
        .expect_err("an unknown audio source is refused");
    assert!(
        bogus.contains("Unsupported capture audio source"),
        "the unknown source is refused by name: {bogus}"
    );

    assert!(!output.exists(), "the refused recordings write nothing");
}

/// The saved capture preferences fill the request fields the caller omits:
/// with `capture.audio_source`, `capture.per_app_audio_mode`,
/// `capture.mute_speakers_while_recording` and
/// `capture.per_app_audio_format` saved, a start that names none of them
/// still records - in the saved format, mode and mute state - and writes a
/// real file in that format.
#[test]
fn saved_capture_preferences_fill_omitted_request_fields() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    for pair in [
        "capture.audio_source=per_application",
        "capture.per_app_audio_mode=include_tree",
        "capture.mute_speakers_while_recording=false",
        "capture.per_app_audio_format=flac",
        "capture.per_app_audio_bit_depth=24",
    ] {
        let (key, value) = pair
            .split_once('=')
            .expect("the pair carries a key and a value");
        let output = scratch
            .command()
            .arg("--settings-set")
            .arg(pair)
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "--settings-set {pair} succeeds: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(
            report.contains(key) && report.contains(value),
            "--settings-set {pair} reports the saved row: {report}"
        );
    }

    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    let output = scratch.recordings.join("filled.flac");
    let recorded = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "output": output.display().to_string(),
        "duration_ms": 1500,
    }));
    assert_eq!(recorded["status"], json!("stopped"));
    assert_eq!(recorded["bit_depth"], 24);
    assert_eq!(
        recorded["format"],
        json!("flac"),
        "the saved format fills the omitted request field"
    );
    assert_eq!(
        recorded["mode"],
        json!("include_tree"),
        "the saved mode fills the omitted request field"
    );
    assert_eq!(
        recorded["muted_speakers"],
        json!(false),
        "the saved mute preference fills the omitted request field"
    );
    assert!(
        recorded["frames"].as_u64().unwrap_or(0) > 0,
        "the filled request still records: {recorded}"
    );
    let bytes = fs::read(&output).expect("the recording landed");
    assert_eq!(
        &bytes[0..4],
        b"fLaC",
        "the filled format wrote a real FLAC file"
    );
}

/// `include_tree` captures the whole process tree: a shell that plays no
/// audio itself but owns a playing child records the child's tone, which
/// the same target under `single_pid` cannot reach - the shell has no
/// output stream of its own.
#[test]
fn include_tree_captures_a_child_processes_audio() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let pw_cat = pw_cat_path().expect("pw-cat is on this machine");
    let tone = scratch.root.join("tone-440.wav");
    write_tone(&tone, 440.0, 12.0);
    let pid_file = scratch.root.join("player.pid");
    // The shell plays nothing itself; the tone player is its child.
    let mut shell = Command::new("sh")
        .arg("-c")
        .arg(format!(
            "{} -p {} & echo $! > {}; wait",
            pw_cat.display(),
            tone.display(),
            pid_file.display()
        ))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("the shell child starts");
    let shell_pid = shell.id();
    let deadline = Instant::now() + Duration::from_secs(30);
    let player_pid = loop {
        if let Ok(text) = fs::read_to_string(&pid_file) {
            if let Ok(pid) = text.trim().parse::<u32>() {
                if pid > 0 {
                    break pid;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "the shell child wrote its player pid"
        );
        std::thread::sleep(Duration::from_millis(100));
    };
    wait_for_session(&scratch, player_pid);

    // The same target under single_pid has no output stream of its own.
    let alone = scratch.try_operation(json!({
        "action": "start",
        "pid": shell_pid,
        "audio_source": "per_application",
        "mode": "single_pid",
        "format": "wav",
        "output": scratch.recordings.join("shell-alone.wav").display().to_string(),
        "mute_speakers": false,
        "duration_ms": 300,
    }));
    let error = alone.expect_err("the shell alone produces no audio");
    assert!(
        error.contains("has no audio output stream"),
        "the single_pid refusal is honest: {error}"
    );
    assert!(
        !scratch.recordings.join("shell-alone.wav").exists(),
        "the refused recording writes nothing"
    );

    let output = scratch.recordings.join("tree.wav");
    let recorded = scratch.operation(json!({
        "action": "start",
        "pid": shell_pid,
        "audio_source": "per_application",
        "mode": "include_tree",
        "format": "wav",
        "output": output.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1500,
    }));
    assert_eq!(recorded["status"], json!("stopped"));
    assert_eq!(recorded["mode"], json!("include_tree"));
    assert!(
        recorded["frames"].as_u64().unwrap_or(0) > 0,
        "the tree recording carries frames: {recorded}"
    );

    let bytes = fs::read(&output).expect("the tree recording landed");
    let wav = parse_wav(&bytes);
    let mono: Vec<f32> = wav
        .samples
        .iter()
        .step_by(wav.channels as usize)
        .copied()
        .collect();
    let peak = mono
        .iter()
        .fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    assert!(
        peak > 0.05,
        "the child's tone is captured through the tree: peak {peak}"
    );
    let near = tone_magnitude(&mono, wav.sample_rate, 440.0);
    assert!(
        near > 0.05,
        "the captured audio is the child's 440 Hz tone: {near}"
    );

    // Best effort: the player also ends on its own when its tone does.
    let _ = Command::new("kill").arg(player_pid.to_string()).output();
    let _ = shell.kill();
    let _ = shell.wait();
}

#[test]
fn destination_preflight_rejects_overwrite_traversal_and_symlinks_before_audio() {
    let scratch = Scratch::new();
    let sentinel = b"existing file must be preserved";
    for format in ["wav", "aac", "flac"] {
        let existing = scratch.recordings.join(format!("existing.{format}"));
        fs::write(&existing, sentinel).unwrap();
        let reject = |path: &Path, overwrite: bool, expected: &str| {
            let result = scratch
                .command_with(&scratch.root.join("no-audio-server"))
                .arg("--per_app_audio")
                .arg(
                    json!({"action":"start","pid":1,"audio_source":"per_application",
                    "format":format,"output":path,"mute_speakers":true,"duration_ms":3_600_001,
                    "overwrite":overwrite})
                    .to_string(),
                )
                .output()
                .unwrap();
            assert!(!result.status.success());
            let error = String::from_utf8_lossy(&result.stderr);
            assert!(
                error.contains(expected),
                "{path:?} failed at wrong boundary: {error}"
            );
            assert_eq!(fs::read(&existing).unwrap(), sentinel);
        };
        reject(&existing, false, "already exists");
        for component in [".", ".."] {
            let path = scratch
                .recordings
                .join(component)
                .join(format!("escape.{format}"));
            reject(&path, true, "traversal");
            assert!(!path.exists());
        }
        reject(
            &scratch.recordings.join(format!("missing/new.{format}")),
            false,
            "directory",
        );
        #[cfg(unix)]
        {
            let link = scratch.recordings.join(format!("link.{format}"));
            std::os::unix::fs::symlink(&existing, &link).unwrap();
            reject(&link, true, "symlink");
            reject(&link, false, "symlink");
            let parent = scratch.root.join(format!("link-{format}"));
            std::os::unix::fs::symlink(&scratch.recordings, &parent).unwrap();
            reject(&parent.join(format!("escape.{format}")), true, "symlink");
        }
        // The duration makes it through to device discovery even beyond one hour.
        #[cfg(windows)]
        reject(&existing, true, "Cannot monitor the target audio process");
        #[cfg(not(windows))]
        reject(&existing, true, "PipeWire");
    }
    assert!(!fs::read_dir(&scratch.recordings)
        .unwrap()
        .flatten()
        .any(|entry| entry.path().extension().is_some_and(|ext| ext == "part")));
    assert_eq!(
        scratch.operation(json!({"action":"status"}))["recording"],
        false
    );
}

#[test]
fn two_live_labels_are_independent_and_system_exclusion_omits_selected_tree() {
    let _live = live_graph_exclusive(true);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }
    let mut server = LiveServer::start(&scratch.root);
    let start_player = |hz| {
        let path = scratch.root.join(format!("{hz}.wav"));
        write_tone(&path, hz, 20.0);
        let player = ChildGuard::spawn(&path);
        wait_for_session(&scratch, player.pid);
        player
    };
    let first = start_player(440.0);
    let _second = start_player(880.0);
    let path_a = scratch.recordings.join("first.wav");
    let path_b = scratch.recordings.join("other.wav");
    fs::write(&path_b, b"old contents").unwrap();
    for (name, path, mode, replace) in [
        ("First", &path_a, "single_pid", false),
        ("Other", &path_b, "exclude_from_system_mix", true),
    ] {
        let result = server.call(
            OPERATION,
            json!({"action":"start","label":name,
            "pid":first.pid,"mode":mode,"audio_source":"per_application",
            "output":path,"overwrite":replace,"mute_speakers":true}),
        );
        assert_eq!(result["label"], name);
        assert_eq!(result["mode"], mode);
        assert!(result["queue_limit_samples"].as_u64().unwrap() > 0);
    }
    std::thread::sleep(Duration::from_millis(1300));
    assert!(!path_a.exists());
    assert_eq!(fs::read(&path_b).unwrap(), b"old contents");
    let status = server.call(OPERATION, json!({"action":"status"}));
    let tracks = status["tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 2);
    assert!(tracks
        .iter()
        .all(|t| t["frames_captured"].as_u64().unwrap() > 0));
    let done = server.call(OPERATION, json!({"action":"stop","label":"First"}));
    assert_eq!(done["mute_held_by_other_track"], true);
    assert_eq!(
        server.call(OPERATION, json!({"action":"status"}))["label"],
        "Other"
    );
    let done = server.call(OPERATION, json!({"action":"stop","label":"Other"}));
    assert_eq!(done["mute_held_by_other_track"], false);
    assert_eq!(done["previous_mute"], done["restored_mute"]);
    for (path, keep, omit) in [(&path_a, 440.0, 880.0), (&path_b, 880.0, 440.0)] {
        let wav = parse_wav(&fs::read(path).unwrap());
        let mono: Vec<_> = wav.samples.iter().step_by(2).copied().collect();
        let near = tone_magnitude(&mono, wav.sample_rate, keep);
        let far = tone_magnitude(&mono, wav.sample_rate, omit);
        assert!(
            near > 0.04 && far < near * 0.1,
            "{path:?} wanted {near}, leakage {far}"
        );
    }
    assert_eq!(
        server.call(OPERATION, json!({"action":"status"}))["recording"],
        false
    );
    server.stop();
}

#[cfg(target_os = "linux")]
#[test]
fn an_executable_subscription_reattaches_after_a_player_restart() {
    let _live = live_graph_exclusive(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }
    let mut server = LiveServer::start(&scratch.root);
    let tone = scratch.root.join("restart.wav");
    write_tone(&tone, 523.25, 12.0);
    let first = ChildGuard::spawn(&tone);
    let listing = wait_for_session(&scratch, first.pid);
    let exe = fs::read_link(format!("/proc/{}/exe", first.pid)).unwrap();
    assert!(listing["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["pid"] == first.pid
            && s["executable"] == exe.file_name().unwrap().to_string_lossy().as_ref()));
    let out = scratch.recordings.join("restart.wav");
    let started = server.call(
        OPERATION,
        json!({"action":"start","executable":exe,
        "audio_source":"per_application","mute_speakers":false,"output":out,"bit_depth":24}),
    );
    assert_eq!(started["pid"], first.pid);
    let wait = |pid: Option<u32>| {
        let deadline = Instant::now() + Duration::from_secs(8);
        loop {
            let status = server.call(OPERATION, json!({"action":"status"}));
            let matched = match pid {
                Some(p) => status["pid"] == p && status["attached"] == true,
                None => status["attached"] == false,
            };
            if matched {
                break status["frames_captured"].as_u64().unwrap();
            }
            assert!(Instant::now() < deadline, "expected {pid:?}, got {status}");
            std::thread::sleep(Duration::from_millis(50));
        }
    };
    std::thread::sleep(Duration::from_millis(550));
    drop(first);
    let before = wait(None);
    assert!(before > 0);
    let second = ChildGuard::spawn(&tone);
    wait(Some(second.pid));
    std::thread::sleep(Duration::from_millis(600));
    let done = server.call(OPERATION, json!({"action":"stop"}));
    assert!(done["frames"].as_u64().unwrap() > before + 1024);
    let bytes = fs::read(&out).unwrap();
    assert_eq!(u16::from_le_bytes(bytes[70..72].try_into().unwrap()), 24);
    server.stop();
}

#[cfg(target_os = "linux")]
#[test]
fn recording_obeys_shared_memory_policy_and_streams_before_publication() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }
    let tone = scratch.root.join("realtime.wav");
    write_tone(&tone, 370.0, 20.0);
    let player = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, player.pid);
    let path = scratch.recordings.join("performance.wav");
    let request = json!({"action":"start","pid":player.pid,"audio_source":"per_application",
        "output":path,"format":"wav","mute_speakers":false,"duration_ms":6500,"bit_depth":32});
    let mut recorder = scratch
        .command()
        .arg(format!("--{OPERATION}"))
        .arg(request.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lengths = Vec::new();
    let mut resident_kib = Vec::new();
    while recorder.try_wait().unwrap().is_none() {
        if let Some(bytes) = fs::read_dir(&scratch.recordings)
            .unwrap()
            .flatten()
            .find(|e| e.path().extension().is_some_and(|ext| ext == "part"))
            .and_then(|e| e.metadata().ok())
            .map(|meta| meta.len())
            .filter(|&len| len > 1024)
        {
            lengths.push(bytes);
            if let Ok(status) = fs::read_to_string(format!("/proc/{}/status", recorder.id())) {
                if let Some(rss) = status
                    .lines()
                    .find(|line| line.starts_with("VmRSS:"))
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<usize>().ok())
                {
                    resident_kib.push(rss);
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let finished = recorder.wait_with_output().unwrap();
    assert!(
        finished.status.success(),
        "{}",
        String::from_utf8_lossy(&finished.stderr)
    );
    let result: Value = serde_json::from_slice(&finished.stdout).unwrap();
    let limit = result["queue_limit_samples"].as_u64().unwrap();
    assert!(limit > 0 && result["frames"].as_u64().unwrap() * 2 > limit);
    assert!(
        lengths.windows(2).any(|pair| pair[0] < pair[1]),
        "{lengths:?}"
    );
    eprintln!("live WAV staging bytes {lengths:?}, recorder RSS KiB {resident_kib:?}");
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        result["bytes"].as_u64().unwrap()
    );
    assert_eq!(fs::read_dir(&scratch.recordings).unwrap().count(), 1);

    let set = scratch
        .command()
        .args(["--settings-set", "memory_budget.ceiling_bytes=8192"])
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let mut small = request;
    small["output"] = json!(scratch.recordings.join("uncapped.wav"));
    small["duration_ms"] = json!(550);
    let refusal = scratch.operation_error(small.clone());
    assert!(refusal.contains("memory budget"), "{refusal}");
    assert_eq!(fs::read_dir(&scratch.recordings).unwrap().count(), 1);
    let uncapped = scratch
        .command()
        .args(["--yolo", &format!("--{OPERATION}"), &small.to_string()])
        .output()
        .unwrap();
    assert!(
        uncapped.status.success(),
        "{}",
        String::from_utf8_lossy(&uncapped.stderr)
    );
    let result: Value = serde_json::from_slice(&uncapped.stdout).unwrap();
    assert_eq!(result.get("queue_limit_samples"), Some(&Value::Null));
    assert!(result["frames"].as_u64().unwrap() > 0);
}

#[cfg(target_os = "linux")]
#[test]
fn multichannel_5_1_source_layout_and_rate_are_preserved_end_to_end() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    // 5.1 surround at 96 kHz with six distinct per-channel frequencies.
    let freqs = [330.0f32, 440.0, 550.0, 110.0, 660.0, 770.0];
    let tone = scratch.root.join("surround-51-96k.wav");
    write_multichannel_tones(&tone, 96_000, &freqs, 25.0);
    let child = ChildGuard::spawn_with_format(&tone, 96_000, 6, "surround-51");
    let listed = wait_for_session(&scratch, child.pid);
    let session = listed["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["pid"] == json!(child.pid))
        .expect("5.1 session listed");
    assert_eq!(session["sample_rate"], json!(96_000), "session={session}");
    assert_eq!(session["channels"], json!(6), "session={session}");
    assert_eq!(
        session["channel_layout"],
        json!("surround_5_1"),
        "session={session}"
    );
    assert_eq!(
        session["channel_map"],
        json!(["FL", "FR", "FC", "LFE", "SL", "SR"]),
        "session={session}"
    );

    // 1. Default recording ("source" layout & native sample rate) into 24-bit WAV.
    let wav_path = scratch.recordings.join("surround.wav");
    let wav_report = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "wav",
        "bit_depth": 24,
        "output": wav_path.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1400,
    }));
    assert_eq!(wav_report["sample_rate"], json!(96_000));
    assert_eq!(wav_report["channels"], json!(6));
    assert_eq!(wav_report["channel_layout"], json!("surround_5_1"));
    assert_eq!(
        wav_report["channel_map"],
        json!(["FL", "FR", "FC", "LFE", "SL", "SR"])
    );
    let wav_bytes = fs::read(&wav_path).unwrap();
    let wav = parse_wav(&wav_bytes);
    assert_eq!(
        wav.pcm_format, 0xFFFE,
        "multichannel WAV uses WAVE_FORMAT_EXTENSIBLE"
    );
    assert_eq!(wav.channels, 6);
    assert_eq!(wav.sample_rate, 96_000);
    assert_eq!(wav.bits_per_sample, 24);
    assert_eq!(wav.channel_mask, 0x0000_060F);
    for (ch, &want_hz) in freqs.iter().enumerate() {
        let ch_samples: Vec<f32> = wav.samples.iter().skip(ch).step_by(6).copied().collect();
        let wanted = tone_magnitude(&ch_samples, wav.sample_rate, want_hz);
        let neighbor = tone_magnitude(&ch_samples, wav.sample_rate, freqs[(ch + 1) % 6]);
        assert!(
            wanted > 0.04 && wanted > 10.0 * neighbor,
            "WAV channel {ch} expected {want_hz} Hz ({wanted}) over neighbor ({neighbor})"
        );
    }

    // 2. Default recording into 24-bit FLAC preserves 96 kHz, 6 channels and mask metadata.
    let flac_path = scratch.recordings.join("surround.flac");
    let flac_report = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "flac",
        "bit_depth": 24,
        "output": flac_path.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1200,
    }));
    assert_eq!(flac_report["sample_rate"], json!(96_000));
    assert_eq!(flac_report["channels"], json!(6));
    let flac_bytes = fs::read(&flac_path).unwrap();
    assert_eq!(
        flac_bytes[42], 0x84,
        "FLAC multichannel stream must carry VORBIS_COMMENT"
    );
    let comment_len = ((flac_bytes[43] as usize) << 16)
        | ((flac_bytes[44] as usize) << 8)
        | (flac_bytes[45] as usize);
    let comment_body = &flac_bytes[46..46 + comment_len];
    let vendor_len = u32::from_le_bytes(comment_body[0..4].try_into().unwrap());
    assert_eq!(
        vendor_len, 0,
        "FLAC VORBIS_COMMENT vendor string must be empty"
    );
    assert!(
        !flac_bytes
            .windows(b"disc-library".len())
            .any(|w| w.eq_ignore_ascii_case(b"disc-library")),
        "FLAC recording must not embed an encoder/vendor string"
    );
    let header_text = String::from_utf8_lossy(comment_body);
    assert!(
        header_text.contains("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x0000060F"),
        "FLAC header missing multichannel mask"
    );
    let decoded_flac = disc_library::audio_codecs::flac::decode_flac(&flac_bytes).unwrap();
    assert_eq!(
        (decoded_flac.sample_rate, decoded_flac.channels),
        (96_000, 6)
    );
    for (ch, &want_hz) in freqs.iter().enumerate() {
        let ch_samples: Vec<f32> = decoded_flac
            .samples
            .iter()
            .skip(ch)
            .step_by(6)
            .copied()
            .collect();
        let wanted = tone_magnitude(&ch_samples, decoded_flac.sample_rate, want_hz);
        let neighbor = tone_magnitude(&ch_samples, decoded_flac.sample_rate, freqs[(ch + 1) % 6]);
        assert!(
            wanted > 0.04 && wanted > 10.0 * neighbor,
            "FLAC channel {ch} expected {want_hz} Hz ({wanted}) over neighbor ({neighbor})"
        );
    }

    // 3. Multichannel 96 kHz 5.1 AAC-LC ADTS at 768 kbps (above old stereo 576 kbps cap).
    let aac_path = scratch.recordings.join("surround.aac");
    let aac_report = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "aac",
        "bitrate_kbps": 768,
        "output": aac_path.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1200,
    }));
    assert_eq!(aac_report["sample_rate"], json!(96_000));
    assert_eq!(aac_report["channels"], json!(6));
    assert_eq!(aac_report["bitrate_kbps"], json!(768));
    let adts = parse_adts(&fs::read(&aac_path).unwrap());
    assert_eq!(adts.profile, 1);
    assert_eq!(adts.sampling_frequency_index, 0, "ADTS index 0 = 96 kHz");
    assert_eq!(adts.channel_configuration, 6, "ADTS config 6 = 5.1");
}

#[cfg(target_os = "linux")]
#[test]
fn configurable_sample_rate_and_channel_layout_work_via_cli_mcp_and_settings() {
    let _live = live_graph_shared(false);
    let scratch = Scratch::new();
    if !live_audio_available(&scratch) {
        verify_without_live_player(&scratch);
        return;
    }

    let tone = scratch.root.join("stereo-48k.wav");
    write_tone(&tone, 440.0, 25.0);
    let child = ChildGuard::spawn(&tone);
    wait_for_session(&scratch, child.pid);

    // 1. CLI explicit override: 44.1 kHz mono.
    let mono_path = scratch.recordings.join("mono-44k.wav");
    let mono = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "audio_source": "per_application",
        "format": "wav",
        "sample_rate": 44_100,
        "channel_layout": "mono",
        "output": mono_path.display().to_string(),
        "mute_speakers": false,
        "duration_ms": 1200,
    }));
    assert_eq!(mono["sample_rate"], json!(44_100));
    assert_eq!(mono["channels"], json!(1));
    assert_eq!(mono["channel_layout"], json!("mono"));
    let mono_wav = parse_wav(&fs::read(&mono_path).unwrap());
    assert_eq!((mono_wav.sample_rate, mono_wav.channels), (44_100, 1));
    assert!(
        tone_magnitude(&mono_wav.samples, mono_wav.sample_rate, 440.0) > 0.04,
        "resampled mono capture carries the 440 Hz tone"
    );

    // 2. Served MCP explicit override: 96 kHz 7.1 surround.
    let mut server = LiveServer::start(&scratch.root);
    let srv_path = scratch.recordings.join("served-71-96k.wav");
    let started = server.call(
        OPERATION,
        json!({
            "action": "start",
            "pid": child.pid,
            "audio_source": "per_application",
            "format": "wav",
            "sample_rate": 96_000,
            "channel_layout": "surround_7_1",
            "output": srv_path.display().to_string(),
            "mute_speakers": false,
        }),
    );
    assert_eq!(started["sample_rate"], json!(96_000));
    assert_eq!(started["channels"], json!(8));
    assert_eq!(started["channel_layout"], json!("surround_7_1"));
    std::thread::sleep(Duration::from_millis(900));
    let stopped = server.call(OPERATION, json!({"action": "stop"}));
    assert_eq!(stopped["sample_rate"], json!(96_000));
    assert_eq!(stopped["channels"], json!(8));
    let wav71 = parse_wav(&fs::read(&srv_path).unwrap());
    assert_eq!(wav71.pcm_format, 0xFFFE);
    assert_eq!((wav71.sample_rate, wav71.channels), (96_000, 8));
    assert_eq!(wav71.channel_mask, 0x0000_063F);
    server.stop();

    // 3. Saved settings fill omitted sample_rate and channel_layout.
    for pair in [
        "capture.audio_source=per_application",
        "capture.mute_speakers_while_recording=false",
        "capture.per_app_audio_sample_rate_hz=44100",
        "capture.per_app_audio_channel_layout=surround_4_0",
    ] {
        let out = scratch
            .command()
            .args(["--settings-set", pair])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{pair}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let quad_path = scratch.recordings.join("saved-quad-44k.wav");
    let quad = scratch.operation(json!({
        "action": "start",
        "pid": child.pid,
        "output": quad_path.display().to_string(),
        "duration_ms": 1100,
    }));
    assert_eq!(quad["sample_rate"], json!(44_100));
    assert_eq!(quad["channels"], json!(4));
    assert_eq!(quad["channel_layout"], json!("surround_4_0"));
    let quad_wav = parse_wav(&fs::read(&quad_path).unwrap());
    assert_eq!(quad_wav.pcm_format, 0xFFFE);
    assert_eq!((quad_wav.sample_rate, quad_wav.channels), (44_100, 4));
    assert_eq!(quad_wav.channel_mask, 0x0000_0033);
}

/// Settings, CLI, and served MCP accept WAV sample rates above FLAC's 655,350 Hz
/// ceiling while retaining actual FLAC, AAC-LC ADTS, and WAV 32-bit byte-rate limits.
#[test]
fn sample_rate_settings_cli_and_mcp_enforce_actual_format_limits() {
    let scratch = Scratch::new();

    // 1. Settings accept sample rates above 655,350 Hz (no artificial ceiling).
    let set_out = scratch
        .command()
        .args([
            "--settings-set",
            "capture.per_app_audio_sample_rate_hz=768000",
        ])
        .output()
        .unwrap();
    assert!(
        set_out.status.success(),
        "settings must accept 768000 Hz for WAV: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );
    let get_out = scratch
        .command()
        .args(["--settings-get", "capture.per_app_audio_sample_rate_hz"])
        .output()
        .unwrap();
    assert!(get_out.status.success());
    assert!(
        String::from_utf8_lossy(&get_out.stdout).contains("768000"),
        "saved 768000 Hz sample rate must persist: {}",
        String::from_utf8_lossy(&get_out.stdout)
    );

    // 2. FLAC rejects 768,000 Hz at validation time with its actual 655,350 Hz limit.
    let flac_err = scratch.operation_error(json!({
        "action": "start",
        "pid": 999_999,
        "audio_source": "per_application",
        "format": "flac",
        "sample_rate": 768_000,
        "output": scratch.recordings.join("too-high.flac").display().to_string(),
        "mute_speakers": false,
    }));
    assert!(
        flac_err.contains("655350"),
        "FLAC must enforce its 655,350 Hz limit: {flac_err}"
    );

    // 3. AAC rejects 192,000 Hz at validation time with its ADTS table limit.
    let aac_err = scratch.operation_error(json!({
        "action": "start",
        "pid": 999_999,
        "audio_source": "per_application",
        "format": "aac",
        "sample_rate": 192_000,
        "output": scratch.recordings.join("too-high.aac").display().to_string(),
        "mute_speakers": false,
    }));
    assert!(
        aac_err.contains("ADTS") || aac_err.contains("96000"),
        "AAC must enforce its ADTS sample-rate table: {aac_err}"
    );

    // 4. WAV rejects rates that overflow the 32-bit RIFF/RF64 fmt header byte rate.
    let wav_overflow_err = scratch.operation_error(json!({
        "action": "start",
        "pid": 999_999,
        "audio_source": "per_application",
        "format": "wav",
        "bit_depth": 32,
        "channels": 2,
        "sample_rate": 700_000_000,
        "output": scratch.recordings.join("overflow.wav").display().to_string(),
        "mute_speakers": false,
    }));
    assert!(
        wav_overflow_err.contains("byte rate") || wav_overflow_err.contains("32-bit"),
        "WAV must enforce 32-bit fmt byte-rate range: {wav_overflow_err}"
    );

    // 5. Served MCP schema advertises full u32 sample_rate range and accepts 768,000 Hz WAV
    //    past schema & format validation (failing only at process lookup, not sample-rate range).
    let mut server = LiveServer::start(&scratch.root);
    let listed = server.request("tools/list", json!({}));
    let tool = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"].as_str() == Some(OPERATION))
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["sample_rate"]["minimum"],
        1
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["sample_rate"]["maximum"],
        u32::MAX
    );

    let mcp_flac_err = server.call_error(
        OPERATION,
        json!({
            "action": "start",
            "pid": 999_999,
            "audio_source": "per_application",
            "format": "flac",
            "sample_rate": 768_000,
            "output": scratch.recordings.join("mcp-over.flac").display().to_string(),
            "mute_speakers": false,
        }),
    );
    let mcp_flac_text = mcp_flac_err["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        mcp_flac_text.contains("655350"),
        "MCP FLAC must retain 655,350 Hz limit: {mcp_flac_text}"
    );

    let mcp_wav_resp = server.call_error(
        OPERATION,
        json!({
            "action": "start",
            "pid": 999_999,
            "audio_source": "per_application",
            "format": "wav",
            "bit_depth": 24,
            "channels": 6,
            "sample_rate": 768_000,
            "output": scratch.recordings.join("mcp-dxd.wav").display().to_string(),
            "mute_speakers": false,
        }),
    );
    let mcp_wav_text = mcp_wav_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        !mcp_wav_text.contains("655350") && !mcp_wav_text.contains("out of range"),
        "MCP WAV must accept 768,000 Hz past schema and format checks: {mcp_wav_text}"
    );
    server.stop();
}

include!("support/application_recording.rs");
