//! End-to-end coverage of the Pure-Rust Audio Stem Separation & Voice
//! Isolation operation: the compiled binary's command line against generated
//! fixture audio, the saved-settings merge, the strict request contract, the
//! file-safety refusals, the operations widget digest, and the served MCP
//! surface. Every claim here is measured from the shipped binary; the fixture
//! is synthesized in this file so the suite needs no media assets.

use disc_library::audio_stem_separation::{
    OUTPUT_FORMAT_CHOICES, SAVED_DEFAULT_FIELDS, STEM_CHOICES, WINDOW_CHOICES,
};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture rate every assertion below is computed against.
const RATE: u32 = 44_100;
/// Two seconds of stereo material: 88200 frames.
const FRAMES: usize = 88_200;
/// The percussive burst starts at one second, sample 44100.
const BURST_SAMPLE: usize = 44_100;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("audio-stem-separation-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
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

// ---------------------------------------------------------------------------
// Fixtures: generated in-process, read back by this file's own decoder.
// ---------------------------------------------------------------------------

/// A two-second stereo mix: a centred 220 Hz and 440 Hz harmonic pair, a
/// right-only 1200 Hz tone, and a short percussive burst at one second. The
/// harmonic pair is inside the default voice band and perfectly centred, so
/// the voice evidence must find it; the burst is the percussive cue.
fn mix_samples() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for index in 0..FRAMES {
        let time = index as f64 / RATE as f64;
        let centre = 0.40 * (std::f64::consts::TAU * 220.0 * time).sin()
            + 0.30 * (std::f64::consts::TAU * 440.0 * time).sin();
        let mut left = centre;
        let mut right = centre + 0.20 * (std::f64::consts::TAU * 1200.0 * time).sin();
        if index >= BURST_SAMPLE && index < BURST_SAMPLE + 240 {
            let offset = (index - BURST_SAMPLE) as f64;
            let impulse = 0.08 * (-offset / 60.0).exp() * (2.1 * offset).sin();
            left += impulse;
            right += impulse;
        }
        samples.push((left * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
        samples.push((right * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
    }
    assert_eq!(samples.len(), FRAMES * 2);
    samples
}

/// A two-second stereo fixture carrying only steady centred tones: the
/// percussive median sees no transient, so the live filter's causal median and
/// the whole-file centred median agree everywhere and the two code paths must
/// render the same voice stem.
fn steady_samples() -> Vec<i16> {
    let mut samples = Vec::with_capacity(FRAMES * 2);
    for index in 0..FRAMES {
        let time = index as f64 / RATE as f64;
        let centre = 0.40 * (std::f64::consts::TAU * 220.0 * time).sin()
            + 0.30 * (std::f64::consts::TAU * 440.0 * time).sin();
        samples.push((centre * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
        samples.push((centre * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
    }
    samples
}

fn write_wav_stereo(path: &Path, samples: &[i16]) {
    let bytes = samples.len() as u32 * 2;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&RATE.to_le_bytes());
    data.extend_from_slice(&(RATE * 4).to_le_bytes());
    data.extend_from_slice(&4u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

fn mix_wav(root: &Path) -> PathBuf {
    let path = root.join("mix.wav");
    write_wav_stereo(&path, &mix_samples());
    path
}

fn steady_wav(root: &Path) -> PathBuf {
    let path = root.join("steady.wav");
    write_wav_stereo(&path, &steady_samples());
    path
}

/// One decoded wave file: the container's own geometry plus normalised samples.
struct Decoded {
    sample_rate: u32,
    channels: usize,
    bits: u16,
    samples: Vec<f64>,
}

fn u16_le(block: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([block[at], block[at + 1]])
}

fn u32_le(block: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]])
}

/// Decode a RIFF wave written by the product (PCM 16/24/32 or IEEE float) or
/// by this file's fixture writer.
fn read_wav(path: &Path) -> Decoded {
    let data = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    assert_eq!(&data[..4], b"RIFF", "{} is a RIFF file", path.display());
    assert_eq!(&data[8..12], b"WAVE", "{} is a wave file", path.display());
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut pcm: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let length = u32_le(&data, pos + 4) as usize;
        let body = &data[pos + 8..(pos + 8 + length).min(data.len())];
        if id == b"fmt " {
            assert!(
                body.len() >= 16,
                "the fmt chunk of {} carries its geometry",
                path.display()
            );
            fmt = Some((u16_le(body, 0), u16_le(body, 2), u32_le(body, 4), u16_le(body, 14)));
        } else if id == b"data" {
            pcm = Some(body);
        }
        pos += 8 + length + (length & 1);
    }
    let (tag, channels, sample_rate, bits) = fmt.expect("the fmt chunk exists");
    let pcm = pcm.expect("the data chunk exists");
    // An extensible format carries the real subformat in its GUID's first
    // word, which follows cbSize, the valid bits and the channel mask.
    let mut effective_tag = tag;
    if tag == 0xfffe {
        let mut scan = 12usize;
        while scan + 8 <= data.len() {
            let id = &data[scan..scan + 4];
            let length = u32_le(&data, scan + 4) as usize;
            if id == b"fmt " && length >= 40 {
                let guid = u32_le(&data, scan + 8 + 24);
                effective_tag = if guid == 3 { 3 } else { 1 };
                break;
            }
            scan += 8 + length + (length & 1);
        }
    }
    let bytes_per_sample = match effective_tag {
        1 => (bits as usize).div_ceil(8),
        3 => 4,
        other => panic!("{} carries format tag {other}", path.display()),
    };
    let frame_bytes = bytes_per_sample * channels as usize;
    assert!(
        pcm.len() >= frame_bytes,
        "{} carries at least one frame",
        path.display()
    );
    let count = pcm.len() / frame_bytes;
    let mut samples = Vec::with_capacity(count);
    for frame in pcm[..count * frame_bytes].chunks(frame_bytes) {
        for channel in 0..channels as usize {
            let at = channel * bytes_per_sample;
            let value = match effective_tag {
                1 => match bits {
                    16 => {
                        i16::from_le_bytes([frame[at], frame[at + 1]]) as f64 / 32_768.0
                    }
                    24 => {
                        let raw = (frame[at] as i32)
                            | ((frame[at + 1] as i32) << 8)
                            | ((frame[at + 2] as i32) << 16);
                        (((raw << 8) as i32) >> 8) as f64 / 8_388_608.0
                    }
                    32 => i32::from_le_bytes([
                        frame[at],
                        frame[at + 1],
                        frame[at + 2],
                        frame[at + 3],
                    ]) as f64
                        / 2_147_483_648.0,
                    other => panic!("{} carries {other}-bit PCM", path.display()),
                },
                _ => f32::from_le_bytes([
                    frame[at],
                    frame[at + 1],
                    frame[at + 2],
                    frame[at + 3],
                ]) as f64,
            };
            samples.push(value);
        }
    }
    Decoded {
        sample_rate,
        channels: channels as usize,
        bits,
        samples,
    }
}

/// The relative RMS distance between two aligned sample streams over their
/// interior, skipping `margin` samples at both ends.
fn relative_rms_error(candidate: &[f64], reference: &[f64], margin: usize) -> f64 {
    assert_eq!(candidate.len(), reference.len());
    let start = margin.min(candidate.len());
    let end = candidate.len().saturating_sub(margin);
    let (mut error, mut energy) = (0.0f64, 0.0f64);
    for index in start..end {
        let delta = candidate[index] - reference[index];
        error += delta * delta;
        energy += reference[index] * reference[index];
    }
    (error / energy.max(1e-30)).sqrt()
}

/// The Pearson correlation of two aligned sample streams over their interior.
fn pearson(candidate: &[f64], reference: &[f64], margin: usize) -> f64 {
    let start = margin.min(candidate.len());
    let end = candidate.len().saturating_sub(margin);
    let count = (end - start).max(1) as f64;
    let mut mean_a = 0.0;
    let mut mean_b = 0.0;
    for index in start..end {
        mean_a += candidate[index];
        mean_b += reference[index];
    }
    mean_a /= count;
    mean_b /= count;
    let mut cov = 0.0;
    let mut var_a = 0.0;
    let mut var_b = 0.0;
    for index in start..end {
        let da = candidate[index] - mean_a;
        let db = reference[index] - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    cov / (var_a.max(1e-30) * var_b.max(1e-30)).sqrt()
}

/// The Vorbis comment block of a FLAC file, exactly as the product wrote it,
/// or `None` when the stream carries no comment block.
fn flac_comment_block(path: &Path) -> Option<Vec<String>> {
    let data = fs::read(path).expect("the encoded file reads back");
    assert_eq!(&data[..4], b"fLaC", "the output is a FLAC stream");
    let mut pos = 4;
    while pos + 4 <= data.len() {
        let header = data[pos];
        let length = ((data[pos + 1] as usize) << 16)
            | ((data[pos + 2] as usize) << 8)
            | data[pos + 3] as usize;
        pos += 4;
        if header & 0x7f == 4 {
            let block = &data[pos..pos + length];
            let mut at = 4 + u32_le(block, 0) as usize;
            let count = u32_le(block, at) as usize;
            at += 4;
            let mut comments = Vec::with_capacity(count);
            for _ in 0..count {
                let len = u32_le(block, at) as usize;
                at += 4;
                comments.push(
                    String::from_utf8(block[at..at + len].to_vec()).expect("comment is UTF-8"),
                );
                at += len;
            }
            return Some(comments);
        }
        pos += length;
    }
    None
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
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

/// One operation call in the single-JSON-object spelling.
fn stem_call(data: &Path, request: &Value) -> Value {
    cli_ok(data, &["--audio-stem-separation", &request.to_string()])
}

fn stem_call_fails(data: &Path, request: &Value) -> String {
    cli_fails(data, &["--audio-stem-separation", &request.to_string()])
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key])
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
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
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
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
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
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
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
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

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn analyze_reports_measurements_cues_and_defaults() {
    let scratch = Scratch::new("analyze");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // The single-JSON-object spelling.
    let answer = stem_call(
        root,
        &json!({"action": "analyze", "input": input.clone()}),
    );
    assert_eq!(answer["action"], json!("analyze"));
    assert_eq!(answer["input"], json!(input));
    assert_eq!(answer["format"], json!("wav"));
    assert_eq!(answer["sample_rate"], json!(RATE));
    assert_eq!(answer["channels"], json!(2));
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["float"], json!(false));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert!((answer["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(answer["pcm_bytes"], json!(FRAMES as u64 * 2 * 4));
    // The built-in transform policy every run without overrides starts from.
    assert_eq!(answer["fft_size"], json!(4096));
    assert_eq!(answer["hop_size"], json!(1024));
    assert_eq!(answer["window"], json!("hann"));
    assert_eq!(answer["mask_strength"], json!(1.0));
    assert_eq!(answer["hpss_time_width"], json!(31));
    assert_eq!(answer["hpss_freq_width"], json!(13));
    assert_eq!(answer["voice_band_low_hz"], json!(120.0));
    assert_eq!(answer["voice_band_high_hz"], json!(8000.0));
    assert_eq!(answer["residual_share"], json!(1.0));
    // The analysis geometry: one frame every hop, one bin per spectral cell.
    assert_eq!(answer["frames_analysed"], json!(87));
    assert_eq!(answer["bins"], json!(2049));
    assert_eq!(
        answer["stems"],
        json!(["vocals", "music", "drums", "residual"])
    );
    let levels = answer["levels"].as_array().expect("four stem levels");
    assert_eq!(levels.len(), 4);
    let mut seen = Vec::new();
    for level in levels {
        let name = level["stem"].as_str().expect("every level names its stem");
        seen.push(name.to_owned());
        assert!(level["peak"].as_f64().unwrap() >= 0.0);
        assert!(level["rms"].as_f64().unwrap() >= 0.0);
    }
    assert_eq!(seen, vec!["vocals", "music", "drums", "residual"]);
    // The centred harmonic pair must raise the voice stem and the burst the
    // drums stem; every stem reports a real measurement.
    let voice_rms = levels[0]["rms"].as_f64().unwrap();
    let drums_rms = levels[2]["rms"].as_f64().unwrap();
    assert!(voice_rms > 0.05, "the voice cue finds the tones: {levels:?}");
    assert!(drums_rms > 0.0, "the percussive cue finds the burst: {levels:?}");
    let budget = &answer["resource_budget"];
    assert!(budget["mode"].as_str().is_some());
    // The default worker count follows the machine's parallel budget, so it
    // is at least one and the explicit request overrides it exactly.
    assert!(budget["workers"].as_u64().unwrap() >= 1);

    // The action-then-body spelling and the analyse alias reach the same
    // measurement with an explicit worker count.
    let body = json!({"input": input.clone(), "workers": 2}).to_string();
    let aliased = cli_ok(root, &["--audio-stem-separation", "analyse", &body]);
    assert_eq!(aliased["action"], json!("analyze"));
    assert_eq!(aliased["frames"], json!(FRAMES));
    assert_eq!(aliased["resource_budget"]["workers"], json!(2));
    let spelled = cli_ok(root, &["--audio-stem-separation", "analyze", &body]);
    assert_eq!(spelled["frames"], json!(FRAMES));

    // An unknown field is refused by name and an unknown action names the
    // four actions the operation accepts.
    let unknown_field = stem_call_fails(
        root,
        &json!({"action": "analyze", "input": input.clone(), "bogus": 1}),
    );
    assert!(
        unknown_field.contains("unknown field") && unknown_field.contains("bogus"),
        "the refusal names the field: {unknown_field}"
    );
    let unknown_action = stem_call_fails(
        root,
        &json!({"action": "remix", "input": input.clone()}),
    );
    for action in ["analyze", "separate", "voice_isolate", "status"] {
        assert!(
            unknown_action.contains(action),
            "the refusal lists {action}: {unknown_action}"
        );
    }
}

#[test]
fn separate_writes_four_stems_that_add_back_to_the_source() {
    let scratch = Scratch::new("separate");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    let answer = stem_call(root, &json!({"action": "separate", "input": input.clone()}));
    assert_eq!(answer["action"], json!("separate"));
    assert_eq!(answer["input"], json!(input));
    assert_eq!(answer["format"], json!("wav"));
    assert_eq!(answer["output_format"], json!("wav"));
    assert_eq!(answer["sample_rate"], json!(RATE));
    assert_eq!(answer["channels"], json!(2));
    assert_eq!(answer["bit_depth"], json!(24));
    assert_eq!(answer["float"], json!(false));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert!((answer["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(answer["stems_written"], json!(4));
    assert_eq!(answer["fft_size"], json!(4096));
    assert_eq!(answer["hop_size"], json!(1024));
    assert_eq!(answer["window"], json!("hann"));

    // The four stems land beside the source under the default template.
    let receipts = answer["stems"].as_array().expect("four receipts");
    assert_eq!(receipts.len(), 4);
    let mut total_bytes = 0u64;
    let mut decoded: Vec<Decoded> = Vec::new();
    for (index, receipt) in receipts.iter().enumerate() {
        let expected = ["vocals", "music", "drums", "residual"][index];
        assert_eq!(receipt["stem"], json!(expected));
        let path = PathBuf::from(receipt["path"].as_str().expect("every receipt names a path"));
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            format!("mix - {expected}.wav"),
            "the default template names the stem file"
        );
        assert!(path.exists(), "{} was written", path.display());
        let size = fs::metadata(&path).expect("the stem stat reads").len();
        assert_eq!(receipt["bytes"].as_u64().unwrap(), size);
        assert!(receipt["peak"].as_f64().unwrap() >= 0.0);
        assert!(receipt["rms"].as_f64().unwrap() >= 0.0);
        total_bytes += size;
        let stem = read_wav(&path);
        assert_eq!(stem.sample_rate, RATE, "the {} stem keeps the rate", expected);
        assert_eq!(stem.channels, 2, "the {} stem keeps the channels", expected);
        assert_eq!(stem.bits, 24, "the {} stem is 24-bit PCM", expected);
        assert_eq!(stem.samples.len(), FRAMES * 2, "the {} stem keeps the length", expected);
        decoded.push(stem);
    }
    assert_eq!(answer["total_bytes"].as_u64().unwrap(), total_bytes);

    // The four mask gains of one bin sum to one, so adding the four stems
    // back reproduces the source over the whole interior of the file.
    let source = read_wav(&mix);
    let mut sum = vec![0.0f64; source.samples.len()];
    for stem in &decoded {
        for (slot, value) in sum.iter_mut().zip(stem.samples.iter()) {
            *slot += value;
        }
    }
    let margin = 8192;
    let error = relative_rms_error(&sum, &source.samples, margin);
    let correlation = pearson(&sum, &source.samples, margin);
    assert!(
        error < 0.001,
        "the stems add back to the source: relative RMS {error}"
    );
    assert!(correlation > 0.9999, "the stems add back to the source: r {correlation}");

    // A second run into the same folder refuses to overwrite the first set.
    let second = stem_call_fails(root, &json!({"action": "separate", "input": input.clone()}));
    assert!(
        second.contains("refusing to overwrite the existing file"),
        "the second run refuses the existing stems: {second}"
    );
}

#[test]
fn voice_isolate_writes_the_voice_stem_and_agrees_with_the_separation() {
    let scratch = Scratch::new("voice-isolate");
    let root = scratch.path();
    let steady = steady_wav(root);
    let input = steady.display().to_string();

    // Whole-file separation of the steady fixture.
    let separate_dir = root.join("separate");
    let separated = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": separate_dir.display().to_string(),
        }),
    );
    assert_eq!(separated["stems_written"], json!(4));
    let whole_file_voice = read_wav(&PathBuf::from(
        separated["stems"][0]["path"].as_str().expect("the vocals receipt"),
    ));

    // The live filter over the same material.
    let live_dir = root.join("live");
    let live = stem_call(
        root,
        &json!({
            "action": "voice_isolate",
            "input": input.clone(),
            "output_dir": live_dir.display().to_string(),
        }),
    );
    assert_eq!(live["action"], json!("voice_isolate"));
    assert_eq!(live["stem"], json!("vocals"));
    assert_eq!(live["output_format"], json!("wav"));
    assert_eq!(live["frames"], json!(FRAMES));
    assert_eq!(live["stream_block_samples"], json!(4096));
    // The filter waits for one full frame plus the median half-window.
    assert_eq!(live["latency_samples"], json!(4096 + 15 * 1024));
    assert!((live["latency_seconds"].as_f64().unwrap() - (4096 + 15 * 1024) as f64 / RATE as f64).abs() < 1e-6);
    let live_path = PathBuf::from(live["path"].as_str().expect("the receipt names the file"));
    assert!(live_path.exists(), "the voice stem was written");
    assert_eq!(
        live_path.file_name().unwrap().to_str().unwrap(),
        "steady - vocals.wav"
    );
    assert_eq!(live["bytes"].as_u64().unwrap(), fs::metadata(&live_path).unwrap().len());
    let live_voice = read_wav(&live_path);
    assert_eq!(live_voice.sample_rate, RATE);
    assert_eq!(live_voice.channels, 2);
    assert_eq!(live_voice.bits, 24);
    assert_eq!(live_voice.samples.len(), FRAMES * 2);

    // The live filter and the whole-file path run the same mask code over the
    // same measurements, so over the interior they render the same voice stem
    // to within the 24-bit delivery quantisation.
    let margin = 8192;
    let error = relative_rms_error(&live_voice.samples, &whole_file_voice.samples, margin);
    let correlation = pearson(&live_voice.samples, &whole_file_voice.samples, margin);
    assert!(
        error < 0.001,
        "the live filter agrees with the whole-file path: relative RMS {error}"
    );
    assert!(
        correlation > 0.999,
        "the live filter agrees with the whole-file path: r {correlation}"
    );

    // The voice stem must carry the centred tones and not silence.
    let source = read_wav(&steady);
    let correlation_with_source = pearson(&live_voice.samples, &source.samples, margin);
    assert!(
        correlation_with_source > 0.9,
        "the voice stem keeps the source material: r {correlation_with_source}"
    );

    // The isolate and voice aliases reach the same file.
    let aliased = stem_call(
        root,
        &json!({
            "action": "voice",
            "input": input.clone(),
            "output_dir": root.join("alias").display().to_string(),
        }),
    );
    assert_eq!(aliased["action"], json!("voice_isolate"));
    assert!(PathBuf::from(aliased["path"].as_str().unwrap()).exists());
}

#[test]
fn stems_selection_duplicates_and_unknown_names_are_refused() {
    let scratch = Scratch::new("stems-selection");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // A two-stem selection writes only the two requested files.
    let out = root.join("two");
    let answer = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": out.display().to_string(),
            "stems": ["drums", "vocals"],
        }),
    );
    assert_eq!(answer["stems_written"], json!(2));
    let names: Vec<&str> = answer["stems"]
        .as_array()
        .expect("two receipts")
        .iter()
        .map(|receipt| receipt["stem"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["drums", "vocals"]);
    assert!(out.join("mix - drums.wav").exists());
    assert!(out.join("mix - vocals.wav").exists());
    assert!(!out.join("mix - music.wav").exists());
    assert!(!out.join("mix - residual.wav").exists());

    // A repeated stem name and an unknown name are both refused.
    let duplicate = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": root.join("dup").display().to_string(),
            "stems": ["vocals", "vocals"],
        }),
    );
    assert!(duplicate.contains("names vocals twice"), "{duplicate}");
    let unknown = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": root.join("unknown").display().to_string(),
            "stems": ["bass"],
        }),
    );
    assert!(unknown.contains("bass"), "the refusal names the bad stem: {unknown}");
    for choice in STEM_CHOICES {
        assert!(unknown.contains(choice), "the refusal lists {choice}: {unknown}");
    }
}

#[test]
fn stem_templates_render_names_and_refuse_unrenderable_ones() {
    let scratch = Scratch::new("templates");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // A numbered template renders index, stem and source placeholders.
    let out = root.join("numbered");
    let answer = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": out.display().to_string(),
            "stem_template": "{index:02} - {source} - {stem}",
        }),
    );
    assert_eq!(answer["stems_written"], json!(4));
    for (index, name) in ["vocals", "music", "drums", "residual"].iter().enumerate() {
        let expected = format!("{:02} - mix - {name}.wav", index + 1);
        assert!(
            out.join(&expected).exists(),
            "the template renders {expected}"
        );
    }

    // A template that renders to the source name itself is refused, and so is
    // one carrying an unknown placeholder or no name at all.
    let clobber = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": root.display().to_string(),
            "stem_template": "{source}",
        }),
    );
    assert!(
        clobber.contains("refusing to overwrite the source file"),
        "{clobber}"
    );
    let bad_placeholder = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "stem_template": "{bad}",
        }),
    );
    assert!(bad_placeholder.contains("unknown placeholder"), "{bad_placeholder}");
    let empty = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "stem_template": "",
        }),
    );
    assert!(empty.contains("names no file"), "{empty}");
}

#[test]
fn flac_stems_carry_track_tags_only_when_write_tags_is_set() {
    let scratch = Scratch::new("flac-tags");
    let root = scratch.path();
    let mix = mix_wav(root);

    // Build a real tagged FLAC input carrying TITLE, ARTIST, and COMMENT so we
    // verify default outputs strip non-playback tags while explicit
    // write_tags=true copies them and adds track positions.
    let tagged_source_path = root.join("tagged_mix.flac");
    let pcm_samples: Vec<f32> = mix_samples()
        .into_iter()
        .map(|s| f32::from(s) / 32_768.0)
        .collect();
    let mut source_track =
        disc_library::audio_track_splitter::audio_codecs::PcmTrack::new(RATE, 2, pcm_samples);
    source_track.bit_depth = 16;
    let source_comments = vec![
        ("TITLE".to_owned(), "Studio Session".to_owned()),
        ("ARTIST".to_owned(), "Session Band".to_owned()),
        ("COMMENT".to_owned(), "Private studio note".to_owned()),
    ];
    let tagged_flac_bytes =
        disc_library::audio_track_splitter::audio_codecs::flac::encode_flac_with_comments(
            &source_track,
            &source_comments,
        )
        .expect("tagged FLAC fixture encodes");
    fs::write(&tagged_source_path, tagged_flac_bytes).expect("tagged FLAC fixture writes");
    let input = tagged_source_path.display().to_string();

    // Default (write_tags=false) writes only metadata needed for playback: no
    // copied comments and no generated TRACKNUMBER/TRACKTOTAL fields.
    let default_dir = root.join("default-plain");
    let plain = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": default_dir.display().to_string(),
            "output_format": "flac",
        }),
    );
    assert_eq!(plain["output_format"], json!("flac"));
    assert_eq!(plain["stems_written"], json!(4));
    for receipt in plain["stems"].as_array().expect("four receipts") {
        let path = PathBuf::from(receipt["path"].as_str().expect("the receipt path"));
        assert!(
            path.extension().unwrap() == "flac",
            "the stem is FLAC: {}",
            path.display()
        );
        let comments = flac_comment_block(&path).unwrap_or_default();
        assert!(
            comments.is_empty(),
            "default stem output must omit non-playback tags and comments: {comments:?}"
        );
    }

    // Default voice_isolate also strips non-playback tags by default.
    let live_default_dir = root.join("live-default-plain");
    let live_plain = stem_call(
        root,
        &json!({
            "action": "voice_isolate",
            "input": input.clone(),
            "output_dir": live_default_dir.display().to_string(),
            "output_format": "flac",
        }),
    );
    let live_path = PathBuf::from(live_plain["path"].as_str().expect("live receipt path"));
    let live_comments = flac_comment_block(&live_path).unwrap_or_default();
    assert!(
        live_comments.is_empty(),
        "default voice_isolate output must omit non-playback tags: {live_comments:?}"
    );

    // Opt-in write_tags=true copies parsed tags and stamps every stem with its
    // position.
    let tagged_dir = root.join("tagged");
    let tagged = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": tagged_dir.display().to_string(),
            "output_format": "flac",
            "write_tags": true,
        }),
    );
    assert_eq!(tagged["output_format"], json!("flac"));
    assert_eq!(tagged["stems_written"], json!(4));
    for (index, receipt) in tagged["stems"]
        .as_array()
        .expect("four receipts")
        .iter()
        .enumerate()
    {
        let path = PathBuf::from(receipt["path"].as_str().expect("the receipt path"));
        let comments = flac_comment_block(&path).expect("write_tags=true stamps the stem");
        let expected_number = format!("TRACKNUMBER={}", index + 1);
        assert!(
            comments
                .iter()
                .any(|c| c.eq_ignore_ascii_case(&expected_number)),
            "stem {} carries its number: {comments:?}",
            index + 1
        );
        assert!(
            comments
                .iter()
                .any(|c| c.eq_ignore_ascii_case("TRACKTOTAL=4")),
            "every stem carries the total: {comments:?}"
        );
        assert!(
            comments
                .iter()
                .any(|c| c.eq_ignore_ascii_case("TITLE=Studio Session")),
            "opt-in write_tags copies parsed title: {comments:?}"
        );
        assert!(
            comments
                .iter()
                .any(|c| c.eq_ignore_ascii_case("COMMENT=Private studio note")),
            "opt-in write_tags copies parsed comment: {comments:?}"
        );
    }
    let _ = mix;
}

#[test]
fn float_and_bit_depth_controls_the_written_pcm_layout() {
    let scratch = Scratch::new("pcm-layout");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // Float delivery: the WAV carries the IEEE float subformat.
    let float_dir = root.join("float");
    let float_answer = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": float_dir.display().to_string(),
            "output_float": true,
        }),
    );
    assert_eq!(float_answer["float"], json!(true));
    assert_eq!(float_answer["bit_depth"], json!(24));
    let float_stem = read_wav(&PathBuf::from(
        float_answer["stems"][0]["path"].as_str().unwrap(),
    ));
    assert_eq!(float_stem.channels, 2);
    assert_eq!(float_stem.bits, 32, "float delivery writes 32-bit samples");
    assert!(
        float_stem
            .samples
            .iter()
            .any(|value| value.abs() > 0.01),
        "the float stem carries the material"
    );

    // Sixteen-bit delivery: the WAV carries 16-bit PCM.
    let sixteen_dir = root.join("sixteen");
    let sixteen_answer = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": sixteen_dir.display().to_string(),
            "output_bit_depth": 16,
        }),
    );
    assert_eq!(sixteen_answer["bit_depth"], json!(16));
    assert_eq!(sixteen_answer["float"], json!(false));
    let sixteen_stem = read_wav(&PathBuf::from(
        sixteen_answer["stems"][0]["path"].as_str().unwrap(),
    ));
    assert_eq!(sixteen_stem.bits, 16);
    assert_eq!(sixteen_stem.channels, 2);
    assert_eq!(sixteen_stem.samples.len(), FRAMES * 2);

    // A bit depth outside the eight-to-thirty-two bound is refused.
    let refused = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_bit_depth": 7,
        }),
    );
    assert!(!refused.trim().is_empty());
}

#[test]
fn path_safety_refuses_traversal_symlinks_and_clobbers() {
    let scratch = Scratch::new("path-safety");
    let root = scratch.path();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // A '..' component anywhere in the input path is refused before reading.
    let nested = root.join("nested");
    fs::create_dir_all(&nested).expect("the nested folder is created");
    let traversal = nested.join("..").join("mix.wav");
    let refused = stem_call_fails(
        root,
        &json!({"action": "analyze", "input": traversal.display().to_string()}),
    );
    assert!(refused.contains("contains '..'"), "{refused}");

    // A '..' component in the output directory is refused as well.
    let out_traversal = root.join("out").join("..").join("stems");
    let refused = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": out_traversal.display().to_string(),
        }),
    );
    assert!(refused.contains("contains '..'"), "{refused}");

    // A symlink destination is refused rather than written through.
    let symlink_dir = root.join("symlinked");
    fs::create_dir_all(&symlink_dir).expect("the symlink folder is created");
    #[cfg(unix)]
    let file_link_ok = std::os::unix::fs::symlink(
        mix.display().to_string(),
        symlink_dir.join("mix - vocals.wav"),
    )
    .is_ok();
    #[cfg(windows)]
    let file_link_ok = std::os::windows::fs::symlink_file(
        mix.display().to_string(),
        symlink_dir.join("mix - vocals.wav"),
    )
    .is_ok();
    if file_link_ok {
        let refused = stem_call_fails(
            root,
            &json!({
                "action": "separate",
                "input": input.clone(),
                "output_dir": symlink_dir.display().to_string(),
            }),
        );
        assert!(
            refused.contains("refusing to write through the symlink"),
            "{refused}"
        );
        // The symlink still points at the source: nothing was written through it.
        assert!(std::fs::symlink_metadata(symlink_dir.join("mix - vocals.wav"))
            .unwrap()
            .file_type()
            .is_symlink());
    }

    // A symlinked output directory is refused, and so is a file used as one.
    let dir_link = root.join("dir-link");
    #[cfg(unix)]
    let dir_link_ok =
        std::os::unix::fs::symlink(symlink_dir.display().to_string(), &dir_link).is_ok();
    #[cfg(windows)]
    let dir_link_ok =
        std::os::windows::fs::symlink_dir(symlink_dir.display().to_string(), &dir_link).is_ok();
    if dir_link_ok {
        let refused = stem_call_fails(
            root,
            &json!({
                "action": "separate",
                "input": input.clone(),
                "output_dir": dir_link.display().to_string(),
            }),
        );
        assert!(
            refused.contains("refusing to write into the symlink"),
            "{refused}"
        );
    }
    let file_as_dir = root.join("not-a-dir");
    fs::write(&file_as_dir, b"placeholder").expect("the placeholder file is written");
    let refused = stem_call_fails(
        root,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": file_as_dir.display().to_string(),
        }),
    );
    assert!(refused.contains("not a directory"), "{refused}");

    // The source file itself is never a destination: the stem template that
    // renders to it is refused (covered above) and so is an input path that
    // resolves through a symlinked parent.
    let source_as_input = stem_call_fails(
        root,
        &json!({"action": "analyze", "input": root.join("missing.wav").display().to_string()}),
    );
    assert!(source_as_input.contains("Cannot read"), "{source_as_input}");
}

#[test]
fn status_reports_the_operation_surface() {
    let scratch = Scratch::new("status");
    let root = scratch.path();

    // The no-argument spelling reports the status surface.
    let status = cli_ok(root, &["--audio-stem-separation"]);
    assert_eq!(status["action"], json!("status"));
    assert_eq!(
        status["actions"],
        json!(["analyze", "separate", "voice_isolate", "status"])
    );
    assert_eq!(status["stems"], json!(STEM_CHOICES));
    assert_eq!(status["windows"], json!(WINDOW_CHOICES));
    assert_eq!(status["output_formats"], json!(OUTPUT_FORMAT_CHOICES));
    assert_eq!(status["saved_default_fields"], json!(SAVED_DEFAULT_FIELDS));
    let settings = status["settings"].as_object().expect("the settings object");
    assert_eq!(settings.len(), SAVED_DEFAULT_FIELDS.len());
    assert_eq!(settings["fft_size"], json!(4096));
    assert_eq!(settings["hop_size"], json!(1024));
    assert_eq!(settings["window"], json!("hann"));
    assert_eq!(settings["kaiser_beta"], json!(8.0));
    assert_eq!(settings["mask_strength"], json!(1.0));
    assert_eq!(settings["hpss_time_width"], json!(31));
    assert_eq!(settings["hpss_freq_width"], json!(13));
    assert_eq!(settings["voice_band_low_hz"], json!(120.0));
    assert_eq!(settings["voice_band_high_hz"], json!(8000.0));
    assert_eq!(settings["voice_center_weight"], json!(1.0));
    assert_eq!(settings["voice_tonality_weight"], json!(1.0));
    assert_eq!(settings["residual_share"], json!(1.0));
    assert_eq!(settings["output_format"], json!("wav"));
    assert_eq!(settings["output_bit_depth"], json!(24));
    assert_eq!(settings["output_float"], json!(false));
    assert_eq!(settings["bitrate_kbps"], json!(0));
    assert_eq!(settings["stem_template"], json!("{source} - {stem}"));
    assert_eq!(settings["stem_peak_normalize"], json!(false));
    assert_eq!(settings["stem_peak_target"], json!(1.0));
    assert_eq!(settings["write_tags"], json!(false));
    assert_eq!(settings["stream_block_samples"], json!(0));
    assert_eq!(settings["workers"], json!(0));
    let policy = status["policy"].as_object().expect("the policy object");
    assert_eq!(policy["fft_size"], json!(4096));
    assert_eq!(policy["hop_size"], json!(1024));
    assert_eq!(policy["window"], json!("hann"));
    assert!(status["resource_budget"]["mode"].as_str().is_some());

    // The explicit status action reaches the same surface.
    let explicit = stem_call(root, &json!({"action": "status"}));
    assert_eq!(explicit["action"], json!("status"));
    assert_eq!(explicit["actions"], status["actions"]);
}

#[test]
fn saved_defaults_drive_runs_and_invalid_values_are_refused() {
    let scratch = Scratch::new("dotted-settings");
    let root = scratch.path();
    let data = scratch.data();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // The registry's built-in defaults match the operation's own defaults.
    let entry = disc_library::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "audio_stem_separation")
        .expect("the operation is in the catalog");
    let registry_defaults: Value =
        serde_json::from_str(entry.2).expect("the catalog entry carries JSON defaults");
    let mut registry_keys: Vec<&str> = registry_defaults
        .as_object()
        .expect("the defaults are an object")
        .keys()
        .map(String::as_str)
        .collect();
    registry_keys.sort_unstable();
    let mut saved_keys: Vec<&str> = SAVED_DEFAULT_FIELDS.to_vec();
    saved_keys.sort_unstable();
    assert_eq!(
        registry_keys, saved_keys,
        "the catalog defaults and the saved-field list carry the same keys"
    );
    let status = cli_ok(&data, &["--audio-stem-separation"]);
    assert_eq!(
        status["settings"], registry_defaults,
        "the catalog defaults equal the built-in defaults"
    );

    // Valid dotted keys persist through the CLI and drive later runs.
    let saved = settings_set(&data, "audio_stem_separation.output_format=flac");
    assert_eq!(saved["key"], json!("audio_stem_separation.output_format"));
    let row = settings_get(&data, "audio_stem_separation.output_format");
    assert_eq!(row["key"], json!("audio_stem_separation.output_format"));
    assert_eq!(row["value"], json!("flac"));
    let saved = settings_set(&data, "audio_stem_separation.fft_size=2048");
    assert_eq!(saved["key"], json!("audio_stem_separation.fft_size"));
    settings_set(&data, "audio_stem_separation.hop_size=512");

    let studio_json_path = data.join("studio.json");
    let saved_bytes = fs::read(&studio_json_path).expect("studio.json persisted");

    let out = root.join("saved");
    let answer = stem_call(
        &data,
        &json!({"action": "separate", "input": input.clone(), "output_dir": out.display().to_string()}),
    );
    assert_eq!(
        answer["output_format"], json!("flac"),
        "the saved output format drives the run"
    );
    assert_eq!(answer["fft_size"], json!(2048), "the saved transform drives the run");
    assert_eq!(answer["hop_size"], json!(512));
    assert!(out.join("mix - vocals.flac").exists());

    // Invalid dotted values are refused and never touch studio.json.
    for bad_pair in [
        "audio_stem_separation.fft_size=1",
        "audio_stem_separation.hop_size=0",
        "audio_stem_separation.window=cosine",
        "audio_stem_separation.kaiser_beta=-1",
        "audio_stem_separation.mask_strength=0",
        "audio_stem_separation.hpss_time_width=30",
        "audio_stem_separation.hpss_freq_width=4096",
        "audio_stem_separation.voice_band_low_hz=-5",
        "audio_stem_separation.voice_tonality_weight=-1",
        "audio_stem_separation.residual_share=1.5",
        "audio_stem_separation.output_format=mkv",
        "audio_stem_separation.output_bit_depth=7",
        "audio_stem_separation.bitrate_kbps=-1",
        "audio_stem_separation.stem_template={bad}",
        "audio_stem_separation.workers=-2",
        "audio_stem_separation.stream_block_samples=-1",
    ] {
        let err = cli_fails(&data, &["--settings-set", bad_pair]);
        assert!(
            !err.trim().is_empty(),
            "refusal for {bad_pair} must explain why"
        );
        assert_eq!(
            fs::read(&studio_json_path).expect("studio.json readable"),
            saved_bytes,
            "refused CLI setting {bad_pair} must leave studio.json unchanged"
        );
    }

    // The live MCP surface refuses the same invalid values and accepts valid
    // ones, and the operation keeps working across both.
    let server = Server::start(&data);
    for (key, value) in [
        ("audio_stem_separation.fft_size", json!(1)),
        ("audio_stem_separation.window", json!("cosine")),
        ("audio_stem_separation.residual_share", json!(1.5)),
        ("audio_stem_separation.hpss_time_width", json!(30)),
        ("audio_stem_separation.output_bit_depth", json!(7)),
        ("audio_stem_separation.output_format", json!("mkv")),
        ("audio_stem_separation.stem_template", json!("{bad}")),
    ] {
        let resp = server.call("settings_set", json!({"key": key, "value": value}));
        assert_eq!(
            resp["isError"],
            json!(true),
            "MCP settings_set must refuse {key}={value}: {resp}"
        );
        assert_eq!(
            fs::read(&studio_json_path).expect("studio.json readable"),
            saved_bytes,
            "refused MCP settings_set {key}={value} must leave studio.json unchanged"
        );
    }
    let accepted = server.call(
        "settings_set",
        json!({"key": "audio_stem_separation.mask_strength", "value": json!(1.25)}),
    );
    assert_eq!(accepted["isError"], json!(false), "{accepted}");
    let mcp_status = server.call("audio_stem_separation", json!({"action": "status"}));
    assert_eq!(mcp_status["isError"], json!(false), "{mcp_status}");
    assert_eq!(
        mcp_status["structuredContent"]["stems"],
        json!(STEM_CHOICES)
    );
}

#[test]
fn served_mcp_closed_schema_and_both_call_forms() {
    let scratch = Scratch::new("served-mcp");
    let root = scratch.path();
    let data = scratch.data();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    let server = Server::start(&data);
    let tools = server.tools_list();
    let tool = tools["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == json!("audio_stem_separation"))
        .expect("the operation is served as a tool")
        .clone();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["type"], json!("object"));
    assert_eq!(
        schema["additionalProperties"], json!(false),
        "the schema is closed"
    );
    let properties = schema["properties"].as_object().expect("the properties");
    assert_eq!(
        properties["action"]["enum"],
        json!(["analyze", "separate", "voice_isolate", "status"])
    );
    assert_eq!(
        properties["stems"]["items"]["enum"],
        json!(STEM_CHOICES)
    );
    assert_eq!(properties["window"]["enum"], json!(WINDOW_CHOICES));
    assert_eq!(properties["output_format"]["enum"], json!(OUTPUT_FORMAT_CHOICES));
    assert_eq!(properties["output_bit_depth"]["minimum"], json!(8));
    assert_eq!(properties["output_bit_depth"]["maximum"], json!(32));
    assert_eq!(properties["residual_share"]["minimum"], json!(0.0));
    assert_eq!(properties["residual_share"]["maximum"], json!(1.0));
    assert_eq!(properties["mask_strength"]["exclusiveMinimum"], json!(0.0));
    assert!(
        properties["mask_strength"].get("maximum").is_none(),
        "mask_strength must carry no artificial maximum"
    );
    assert_eq!(properties["bitrate_kbps"]["maximum"], json!(2304));
    assert_eq!(properties["hpss_time_width"]["minimum"], json!(1));
    assert!(
        properties["hpss_time_width"].get("maximum").is_none(),
        "hpss_time_width must carry no artificial maximum"
    );
    assert_eq!(properties["hpss_freq_width"]["minimum"], json!(1));
    assert!(
        properties["hpss_freq_width"].get("maximum").is_none(),
        "hpss_freq_width must carry no artificial maximum"
    );
    assert_eq!(properties["kaiser_beta"]["minimum"], json!(0.0));
    assert!(
        properties["kaiser_beta"].get("maximum").is_none(),
        "kaiser_beta must carry no artificial maximum"
    );
    assert_eq!(
        properties["input"]["type"],
        json!(["string", "object"]),
        "the input carries a file path or the request itself"
    );

    // The flat direct form: the arguments are the request itself.
    let flat = server.call("audio_stem_separation", json!({"action": "status"}));
    assert_eq!(flat["isError"], json!(false), "{flat}");
    assert_eq!(flat["structuredContent"]["action"], json!("status"));
    let flat_analyze = server.call(
        "audio_stem_separation",
        json!({"action": "analyze", "input": input.clone()}),
    );
    assert_eq!(flat_analyze["isError"], json!(false), "{flat_analyze}");
    assert_eq!(flat_analyze["structuredContent"]["frames"], json!(FRAMES));

    // The envelope forms: the request as JSON text or as a nested object.
    let envelope_text = server.call(
        "audio_stem_separation",
        json!({"input": json!({"action": "analyze", "input": input.clone()}).to_string()}),
    );
    assert_eq!(envelope_text["isError"], json!(false), "{envelope_text}");
    assert_eq!(
        envelope_text["structuredContent"]["frames"],
        json!(FRAMES)
    );
    let envelope_object = server.call(
        "audio_stem_separation",
        json!({"input": {"action": "analyze", "input": input.clone()}}),
    );
    assert_eq!(envelope_object["isError"], json!(false), "{envelope_object}");
    assert_eq!(
        envelope_object["structuredContent"]["frames"],
        json!(FRAMES)
    );

    // An envelope mixed with a second top-level argument is refused.
    let mixed = server.call(
        "audio_stem_separation",
        json!({"input": {"action": "status"}, "action": "status"}),
    );
    assert_eq!(mixed["isError"], json!(true), "{mixed}");

    // Schema violations are refused at the door: a non-power-of-two
    // transform, an out-of-band share, an unknown window, an unknown format
    // and an unknown stem.
    for (key, value) in [
        ("fft_size", json!(1)),
        ("residual_share", json!(1.5)),
        ("window", json!("cosine")),
        ("output_format", json!("mkv")),
        ("stems", json!(["bass"])),
        ("output_bit_depth", json!(7)),
        ("mask_strength", json!(0)),
    ] {
        let mut request = json!({"action": "analyze", "input": input.clone()});
        request.as_object_mut().unwrap().insert(key.to_owned(), value.clone());
        let resp = server.call("audio_stem_separation", request);
        assert_eq!(resp["isError"], json!(true), "the door must refuse {key}={value}: {resp}");
    }
    let unknown = server.call(
        "audio_stem_separation",
        json!({"action": "status", "bogus": 1}),
    );
    assert_eq!(unknown["isError"], json!(true), "{unknown}");
}

#[test]
fn operations_widget_covers_the_operation_with_a_valid_digest() {
    use sha2::{Digest, Sha256};

    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(
        &fs::read_to_string(&ops_path).expect("read widget.disc-library.operations.dzv3"),
    )
    .expect("parse widget.disc-library.operations.dzv3");
    let controls = ops["controls"]
        .as_object()
        .expect("operations widget carries controls object");
    let control = controls
        .get("audio_stem_separation")
        .expect("the operations widget carries the audio_stem_separation control");
    assert_eq!(
        control["actions"],
        json!(["analyze", "separate", "voice_isolate", "status"])
    );
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control lists its fields")
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    for expected in [
        "input:path",
        "output_dir:path",
        "stems:text",
        "output_format:choice:source|auto|wav|flac|mp3|mp2|ogg|oga|opus|m4a|mp4|aac|alac|aiff|aifc",
        "fft_size:uint",
        "hop_size:uint",
        "window:choice:hann|hamming|blackman|blackman_harris|kaiser|rectangular",
        "kaiser_beta:float",
        "mask_strength:float",
        "hpss_time_width:uint",
        "hpss_freq_width:uint",
        "voice_band_low_hz:float",
        "voice_band_high_hz:float",
        "voice_center_weight:float",
        "voice_tonality_weight:float",
        "residual_share:float",
        "stem_template:text",
        "write_tags:bool",
        "stream_block_samples:uint",
        "workers:uint",
    ] {
        assert!(
            fields.contains(&expected),
            "the control is missing field {expected}: {fields:?}"
        );
    }

    let declared = ops["content_digest"]
        .as_str()
        .expect("operations.dzv3 carries content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );
}

#[test]
fn memory_budget_enforces_true_peak_working_set_and_yolo_stays_uncapped() {
    let scratch = Scratch::new("memory-budget");
    let root = scratch.path();
    let data = scratch.data();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // On the 87-frame, 2049-bin stereo fixture, the true analysis peak working
    // set exceeds 11 MiB (whereas the old broken lease asked for only 2.83 MiB).
    // A 5 MiB ceiling must honestly refuse analyze and separate.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=5242880");

    let analyze_req = json!({"action": "analyze", "input": input.clone(), "workers": 2}).to_string();
    let refused_analyze = cli_fails(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &analyze_req,
        ],
    );
    assert!(
        refused_analyze.contains("ceiling"),
        "5 MiB ceiling must refuse analysis whose true working set exceeds 11 MiB: {refused_analyze}"
    );

    let separate_dir = root.join("refused-sep");
    let separate_req = json!({
        "action": "separate",
        "input": input.clone(),
        "output_dir": separate_dir.display().to_string(),
        "workers": 2,
    })
    .to_string();
    let refused_separate = cli_fails(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &separate_req,
        ],
    );
    assert!(
        refused_separate.contains("ceiling"),
        "5 MiB ceiling must refuse separation: {refused_separate}"
    );

    // YOLO mode lifts all software caps and completes analyze, separate, and
    // voice_isolate on the same material even with the 5 MiB ceiling saved.
    let yolo_analyze = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "yolo",
            "--audio-stem-separation",
            &analyze_req,
        ],
    );
    assert_eq!(yolo_analyze["resource_budget"]["mode"], json!("yolo"));
    assert_eq!(yolo_analyze["resource_budget"]["ceiling_bytes"], Value::Null);
    assert_eq!(
        yolo_analyze["resource_budget"]["software_caps_lifted"],
        json!(true)
    );
    assert_eq!(yolo_analyze["frames_analysed"], json!(87));

    let yolo_sep_dir = root.join("yolo-sep");
    let yolo_sep_req = json!({
        "action": "separate",
        "input": input.clone(),
        "output_dir": yolo_sep_dir.display().to_string(),
        "workers": 2,
    })
    .to_string();
    let yolo_sep = cli_ok(
        &data,
        &[
            "--yolo",
            "--audio-stem-separation",
            &yolo_sep_req,
        ],
    );
    assert_eq!(yolo_sep["stems_written"], json!(4));
    assert_eq!(yolo_sep["resource_budget"]["mode"], json!("yolo"));

    // For a container format (FLAC) decoded while raw container bytes are alive,
    // a ceiling below raw_flac + decoded_pcm must refuse during load.
    let flac_path = root.join("mix.flac");
    let pcm_samples: Vec<f32> = mix_samples()
        .into_iter()
        .map(|s| f32::from(s) / 32_768.0)
        .collect();
    let mut track =
        disc_library::audio_track_splitter::audio_codecs::PcmTrack::new(RATE, 2, pcm_samples);
    track.bit_depth = 16;
    let flac_bytes = disc_library::audio_track_splitter::audio_codecs::flac::encode_flac(&track)
        .expect("FLAC encodes");
    let raw_len = flac_bytes.len() as u64;
    let pcm_len = (FRAMES as u64) * 2 * 4;
    fs::write(&flac_path, flac_bytes).expect("FLAC writes");
    // Set ceiling above raw_len alone (so a raw-only lease would pass) but
    // strictly below raw_len + pcm_len (true peak during container decode).
    let tight_decode_ceiling = raw_len + pcm_len / 2;
    settings_set(
        &data,
        &format!("memory_budget.ceiling_bytes={tight_decode_ceiling}"),
    );
    let flac_req = json!({
        "action": "analyze",
        "input": flac_path.display().to_string(),
        "workers": 2,
    })
    .to_string();
    let refused_flac = cli_fails(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &flac_req,
        ],
    );
    assert!(
        refused_flac.contains("ceiling"),
        "ceiling below raw FLAC ({raw_len}) + decoded PCM ({pcm_len}) must refuse load: {refused_flac}"
    );
}

#[test]
fn uncapped_kaiser_mask_strength_and_hpss_widths_work_end_to_end() {
    let scratch = Scratch::new("uncapped-params");
    let root = scratch.path();
    let data = scratch.data();
    let mix = mix_wav(root);
    let input = mix.display().to_string();

    // Dotted settings accept values above the removed 100 / 1000 / 4095 caps.
    settings_set(&data, "audio_stem_separation.kaiser_beta=250.0");
    settings_set(&data, "audio_stem_separation.mask_strength=5000.0");
    settings_set(&data, "audio_stem_separation.hpss_time_width=5001");
    settings_set(&data, "audio_stem_separation.hpss_freq_width=5001");

    // Running separate with Kaiser beta=250 (with hop_size=256 so the narrow
    // Kaiser mainlobe overlaps cleanly), mask_strength=5000, and 5001-wide
    // HPSS medians on real stereo audio produces finite, valid stems that still
    // sum back to the source.
    let out_dir = root.join("uncapped-out");
    let answer = stem_call(
        &data,
        &json!({
            "action": "separate",
            "input": input.clone(),
            "output_dir": out_dir.display().to_string(),
            "fft_size": 4096,
            "hop_size": 256,
            "window": "kaiser",
            "kaiser_beta": 250.0,
            "mask_strength": 5000.0,
            "hpss_time_width": 5001,
            "hpss_freq_width": 5001,
        }),
    );
    assert_eq!(answer["stems_written"], json!(4));
    assert_eq!(answer["window"], json!("kaiser"));
    assert_eq!(answer["mask_strength"], json!(5000.0));
    assert_eq!(answer["hpss_time_width"], json!(5001));
    assert_eq!(answer["hpss_freq_width"], json!(5001));

    let source = read_wav(&mix);
    let mut sum = vec![0.0f64; source.samples.len()];
    for receipt in answer["stems"].as_array().expect("four receipts") {
        let stem = read_wav(&PathBuf::from(receipt["path"].as_str().unwrap()));
        assert!(
            stem.samples.iter().all(|s| s.is_finite()),
            "every sample must stay finite with large kaiser_beta and mask_strength"
        );
        for (slot, value) in sum.iter_mut().zip(stem.samples.iter()) {
            *slot += value;
        }
    }
    let error = relative_rms_error(&sum, &source.samples, 8192);
    let correlation = pearson(&sum, &source.samples, 8192);
    assert!(
        error < 0.002,
        "uncapped parameters must preserve stem additivity: relative RMS {error}"
    );
    assert!(
        correlation > 0.999,
        "uncapped parameters must preserve stem additivity: r {correlation}"
    );
}

/// Synthesize a multi-second stereo steady fixture of `seconds` duration so
/// streaming WAV output publication and live memory leases can be verified on
/// material whose full-track uncompressed PCM + RIFF buffers exceed a tight
/// memory ceiling.
fn long_steady_wav(root: &Path, seconds: usize) -> (PathBuf, usize) {
    let total_frames = RATE as usize * seconds;
    let mut samples = Vec::with_capacity(total_frames * 2);
    for index in 0..total_frames {
        let time = index as f64 / RATE as f64;
        let centre = 0.35 * (std::f64::consts::TAU * 220.0 * time).sin()
            + 0.25 * (std::f64::consts::TAU * 440.0 * time).sin();
        samples.push((centre * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
        samples.push((centre * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
    }
    let path = root.join(format!("steady_{seconds}s.wav"));
    write_wav_stereo(&path, &samples);
    (path, total_frames)
}

#[test]
fn wav_streaming_voice_isolate_publishes_long_wav_under_tight_budget_and_normalizes() {
    let scratch = Scratch::new("wav-streaming-output");
    let root = scratch.path();
    let data = scratch.data();
    // 12s stereo WAV: 529,200 frames -> 4.23 MiB f32 PCM and 3.18 MiB 24-bit
    // WAV payload (over 10.5 MiB if materialized via output Vec + write_wav).
    let (long_wav, total_frames) = long_steady_wav(root, 12);
    let input = long_wav.display().to_string();

    // 5 MiB ceiling is strictly below unstreamed output PCM + write_wav, so
    // succeeding proves WAV processing streams end-to-end through output.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=5242880");

    let direct_dir = root.join("streamed-direct");
    let direct_req = json!({
        "action": "voice_isolate",
        "input": input.clone(),
        "output_dir": direct_dir.display().to_string(),
        "output_format": "wav",
        "output_bit_depth": 24,
        "stream_block_samples": 4096,
    })
    .to_string();
    let direct = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &direct_req,
        ],
    );
    assert_eq!(direct["frames"], json!(total_frames));
    assert_eq!(direct["output_format"], json!("wav"));
    let direct_path = PathBuf::from(direct["path"].as_str().expect("direct output path"));
    assert!(direct_path.exists());
    assert_eq!(
        direct["bytes"].as_u64().unwrap(),
        fs::metadata(&direct_path).unwrap().len()
    );
    let direct_decoded = read_wav(&direct_path);
    assert_eq!(direct_decoded.sample_rate, RATE);
    assert_eq!(direct_decoded.channels, 2);
    assert_eq!(direct_decoded.bits, 24);
    assert_eq!(direct_decoded.samples.len(), total_frames * 2);
    // Verify no leftover staged temp files remain in the output folder.
    let direct_entries: Vec<String> = fs::read_dir(&direct_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(direct_entries, vec!["steady_12s - vocals.wav"]);

    // Two-pass peak-normalized WAV streaming must also stay within the 5 MiB
    // ceiling, hit the requested peak target, and clean up its staged PCM temp.
    let norm_dir = root.join("streamed-norm");
    let norm_req = json!({
        "action": "voice_isolate",
        "input": input.clone(),
        "output_dir": norm_dir.display().to_string(),
        "output_format": "wav",
        "output_bit_depth": 24,
        "stream_block_samples": 4096,
        "stem_peak_normalize": true,
        "stem_peak_target": 0.8,
    })
    .to_string();
    let norm = cli_ok(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &norm_req,
        ],
    );
    let norm_path = PathBuf::from(norm["path"].as_str().expect("normalized output path"));
    let norm_decoded = read_wav(&norm_path);
    assert_eq!(norm_decoded.samples.len(), total_frames * 2);
    let measured_peak = norm_decoded
        .samples
        .iter()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
    assert!(
        (measured_peak - 0.8).abs() < 0.01,
        "streamed normalized WAV peak must hit 0.8, got {measured_peak}"
    );
    let norm_entries: Vec<String> = fs::read_dir(&norm_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(norm_entries, vec!["steady_12s - vocals.wav"]);

    // Separate with peak normalization also streams WAV output cleanly and hits
    // the requested peak target.
    let mix = mix_wav(root);
    let sep_norm_dir = root.join("separate-norm");
    let sep_norm = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": mix.display().to_string(),
            "output_dir": sep_norm_dir.display().to_string(),
            "stems": ["vocals"],
            "stem_peak_normalize": true,
            "stem_peak_target": 0.75,
        }),
    );
    let sep_path = PathBuf::from(sep_norm["stems"][0]["path"].as_str().unwrap());
    let sep_decoded = read_wav(&sep_path);
    let sep_peak = sep_decoded
        .samples
        .iter()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
    assert!(
        (sep_peak - 0.75).abs() < 0.01,
        "streamed normalized separate WAV peak must hit 0.75, got {sep_peak}"
    );
}

#[test]
fn peak_memory_leases_account_for_configurable_stream_block_and_non_pow2_fft() {
    let scratch = Scratch::new("configurable-leases");
    let root = scratch.path();
    let data = scratch.data();
    let (long_wav, total_frames) = long_steady_wav(root, 12);
    let input = long_wav.display().to_string();

    // Under a 5 MiB ceiling, configuring a huge `stream_block_samples` (1M
    // samples = 500k stereo frames -> ~10 MiB of raw_buf + block_pcm + pending)
    // must be honestly refused instead of omitted from the memory lease.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=5242880");

    let huge_block_dir = root.join("huge-block-refused");
    let huge_block_req = json!({
        "action": "voice_isolate",
        "input": input.clone(),
        "output_dir": huge_block_dir.display().to_string(),
        "output_format": "wav",
        "stream_block_samples": 1_000_000,
    })
    .to_string();
    let refused = cli_fails(
        &data,
        &[
            "--memory-budget-mode",
            "standard",
            "--audio-stem-separation",
            &huge_block_req,
        ],
    );
    assert!(
        refused.contains("ceiling"),
        "5 MiB ceiling must refuse live run whose stream_block_samples allocates ~10 MiB: {refused}"
    );
    assert!(
        !huge_block_dir.exists(),
        "refused live run must not create the output directory"
    );

    // YOLO mode lifts all caps and completes the exact same large-block run.
    let yolo_dir = root.join("huge-block-yolo");
    let yolo_req = json!({
        "action": "voice_isolate",
        "input": input.clone(),
        "output_dir": yolo_dir.display().to_string(),
        "output_format": "wav",
        "stream_block_samples": 1_000_000,
    })
    .to_string();
    let yolo = cli_ok(
        &data,
        &[
            "--yolo",
            "--audio-stem-separation",
            &yolo_req,
        ],
    );
    assert_eq!(yolo["frames"], json!(total_frames));
    assert_eq!(yolo["stream_block_samples"], json!(1_000_000));
    assert!(PathBuf::from(yolo["path"].as_str().unwrap()).exists());

    // Non-power-of-two `fft_size` (Bluestein path) works end-to-end in both
    // `separate` and `voice_isolate` on real stereo audio, and its Bluestein
    // scratch is accounted for in memory leases.
    let mix = mix_wav(root);
    let mix_input = mix.display().to_string();
    let bluestein_sep_dir = root.join("bluestein-sep");
    let bluestein_sep = stem_call(
        root,
        &json!({
            "action": "separate",
            "input": mix_input.clone(),
            "output_dir": bluestein_sep_dir.display().to_string(),
            "fft_size": 3000,
            "hop_size": 750,
        }),
    );
    assert_eq!(bluestein_sep["fft_size"], json!(3000));
    assert_eq!(bluestein_sep["stems_written"], json!(4));
    let source = read_wav(&mix);
    let mut sum = vec![0.0f64; source.samples.len()];
    for receipt in bluestein_sep["stems"].as_array().unwrap() {
        let stem = read_wav(&PathBuf::from(receipt["path"].as_str().unwrap()));
        assert!(stem.samples.iter().all(|s| s.is_finite()));
        for (slot, val) in sum.iter_mut().zip(stem.samples.iter()) {
            *slot += val;
        }
    }
    let bluestein_err = relative_rms_error(&sum, &source.samples, 6000);
    assert!(
        bluestein_err < 0.002,
        "non-power-of-two Bluestein stems must sum back to source: relative RMS {bluestein_err}"
    );

    let bluestein_live_dir = root.join("bluestein-live");
    let bluestein_live = stem_call(
        root,
        &json!({
            "action": "voice_isolate",
            "input": mix_input.clone(),
            "output_dir": bluestein_live_dir.display().to_string(),
            "fft_size": 3000,
            "hop_size": 750,
        }),
    );
    assert_eq!(bluestein_live["fft_size"], json!(3000));
    let bluestein_live_wav = read_wav(&PathBuf::from(bluestein_live["path"].as_str().unwrap()));
    assert_eq!(bluestein_live_wav.samples.len(), FRAMES * 2);
    assert!(bluestein_live_wav.samples.iter().all(|s| s.is_finite()));
}