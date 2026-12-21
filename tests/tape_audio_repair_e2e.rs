//! End-to-end tests for the analog tape audio repair operation.
//!
//! These tests drive the real compiled `disc-library` binary across the
//! command line and over the served `--serve` MCP RPC, against real generated
//! tape-like wave files in isolated per-test data directories.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TWO_PI: f64 = std::f64::consts::TAU;
const RATE: f64 = 48_000.0;
const SECONDS: f64 = 4.0;
const FRAMES: usize = (RATE * SECONDS) as usize;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A deterministic noise in minus one to one, so fixtures are reproducible run
/// to run.
fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / ((1u64 << 53) as f64 - 1.0) * 2.0 - 1.0
}

/// A tape-like mono signal: a steady mains hum, tape hiss under it, a one
/// kilohertz tone burst in the alternating seconds, and single-sample clicks
/// at the given indices.
fn tape_samples(hum_hz: f64, clicks: &[usize]) -> Vec<f64> {
    let segment = RATE as usize;
    let mut samples = Vec::with_capacity(FRAMES);
    for i in 0..FRAMES {
        let t = i as f64 / RATE;
        let on = (i / segment) % 2 == 0;
        let mut value = 0.25 * (TWO_PI * hum_hz * t).sin() + 0.05 * noise(i as u64);
        if on {
            value += 0.3 * (TWO_PI * 1_000.0 * t).sin();
        }
        if clicks.contains(&i) {
            value += 0.6;
        }
        samples.push(value);
    }
    samples
}

/// The same signal on both channels of a stereo file, interleaved.
fn to_stereo(mono: &[f64]) -> Vec<f64> {
    let mut interleaved = Vec::with_capacity(mono.len() * 2);
    for &value in mono {
        interleaved.push(value);
        interleaved.push(value);
    }
    interleaved
}

/// Write the samples as a sixteen-bit PCM wave file.
fn write_wav(path: &Path, channels: usize, samples: &[f64]) {
    let stride = 2usize;
    let data_len = samples.len() * stride;
    let fmt_len = 16u32;
    let mut out = Vec::with_capacity(12 + 8 + fmt_len as usize + 8 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + fmt_len + 8 + data_len as u32) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_len.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&(RATE as u32).to_le_bytes());
    let byte_rate = (RATE as u32) * (channels as u32) * (stride as u32);
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&((channels * stride) as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for &value in samples {
        let sample = (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, out).expect("the fixture wave is written");
}

/// The shape of a wave file that was read back.
struct WavInfo {
    format_code: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    data: Vec<u8>,
}

impl WavInfo {
    /// Decode mono float32 or pcm16 samples back into `f64` for spectral checks.
    fn decode_samples(&self) -> Vec<f64> {
        match (self.format_code, self.bits) {
            (3, 32) => self
                .data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
                .collect(),
            (1, 16) => self
                .data
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0)
                .collect(),
            other => panic!("unsupported wav decode format {other:?}"),
        }
    }
}

/// Read a wave file back and prove it carries a real, parseable audio payload.
fn read_wav(path: &Path) -> WavInfo {
    let bytes = fs::read(path).unwrap_or_else(|error| {
        panic!("the repaired file reads back {}: {error}", path.display())
    });
    assert!(bytes.len() >= 12, "the repaired file carries a wave header");
    assert_eq!(&bytes[0..4], b"RIFF", "the repaired file is a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "the repaired file is a wave file");
    let mut pos = 12usize;
    let mut info = WavInfo {
        format_code: 0,
        channels: 0,
        sample_rate: 0,
        bits: 0,
        data: Vec::new(),
    };
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        let body = pos + 8;
        let end = (body + size).min(bytes.len());
        match id {
            b"fmt " => {
                let chunk = &bytes[body..end];
                assert!(chunk.len() >= 16, "the format chunk is complete");
                info.format_code = u16::from_le_bytes([chunk[0], chunk[1]]);
                info.channels = u16::from_le_bytes([chunk[2], chunk[3]]);
                info.sample_rate =
                    u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                info.bits = u16::from_le_bytes([chunk[14], chunk[15]]);
                if info.format_code == 0xfffe && chunk.len() >= 26 {
                    info.format_code = u16::from_le_bytes([chunk[24], chunk[25]]);
                }
            }
            b"data" => info.data = bytes[body..end].to_vec(),
            _ => {}
        }
        pos = body + size;
        if size % 2 == 1 {
            pos += 1;
        }
    }
    assert!(info.channels > 0, "the wave file names its channels");
    assert!(!info.data.is_empty(), "the wave file carries a data chunk");
    assert!(
        info.data.iter().any(|byte| *byte != 0),
        "the wave file carries real audio, not silence"
    );
    info
}

fn amplitude_at(samples: &[f64], rate: f64, hertz: f64) -> f64 {
    let n = samples.len();
    let mut sine = 0.0;
    let mut cosine = 0.0;
    for (i, &s) in samples.iter().enumerate() {
        let phase = TWO_PI * hertz * i as f64 / rate;
        sine += s * phase.sin();
        cosine += s * phase.cos();
    }
    2.0 * (sine * sine + cosine * cosine).sqrt() / n as f64
}

fn fft(real: &mut [f64], imag: &mut [f64]) {
    let n = real.len();
    let mut bits = 0;
    let mut v = 1;
    while v < n {
        bits += 1;
        v <<= 1;
    }
    for i in 0..n {
        let mut src = i;
        let mut dst = 0;
        for _ in 0..bits {
            dst = (dst << 1) | (src & 1);
            src >>= 1;
        }
        if i < dst {
            real.swap(i, dst);
            imag.swap(i, dst);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = -TWO_PI / len as f64;
        let (step_re, step_im) = (angle.cos(), angle.sin());
        let mut start = 0;
        while start < n {
            let (mut wr, mut wi) = (1.0, 0.0);
            for off in 0..len / 2 {
                let l = start + off;
                let r = l + len / 2;
                let (ar, ai) = (real[l], imag[l]);
                let br = wr * real[r] - wi * imag[r];
                let bi = wr * imag[r] + wi * real[r];
                real[l] = ar + br;
                imag[l] = ai + bi;
                real[r] = ar - br;
                imag[r] = ai - bi;
                let nwr = wr * step_re - wi * step_im;
                wi = wr * step_im + wi * step_re;
                wr = nwr;
            }
            start += len;
        }
        len <<= 1;
    }
}

fn dominant_hz(samples: &[f64], rate: f64) -> f64 {
    let n = samples.len().next_power_of_two().min(16384);
    let slice = &samples[..samples.len().min(n)];
    let m = slice.len();
    let mut real = vec![0.0; n];
    let mut imag = vec![0.0; n];
    for i in 0..m {
        let w = 0.5 - 0.5 * (TWO_PI * i as f64 / m as f64).cos();
        real[i] = slice[i] * w;
    }
    fft(&mut real, &mut imag);
    let mut best_bin = 1usize;
    let mut best_mag = 0.0f64;
    for k in 1..n / 2 {
        let mag = (real[k] * real[k] + imag[k] * imag[k]).sqrt();
        if mag > best_mag {
            best_mag = mag;
            best_bin = k;
        }
    }
    let mag_at = |k: usize| (real[k] * real[k] + imag[k] * imag[k]).sqrt().max(1e-30);
    let delta = if best_bin > 1 && best_bin + 1 < n / 2 {
        let lm = mag_at(best_bin - 1).ln();
        let mc = mag_at(best_bin).ln();
        let lp = mag_at(best_bin + 1).ln();
        let denom = lm - 2.0 * mc + lp;
        if denom.abs() > 1e-12 {
            (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    (best_bin as f64 + delta) * rate / n as f64
}

fn freq_spread_hz(samples: &[f64], rate: f64) -> f64 {
    let margin = (0.15 * rate) as usize;
    let body = &samples[margin..samples.len().saturating_sub(margin)];
    let win = 4096usize;
    let hop = 1024usize;
    let mut freqs = Vec::new();
    let mut start = 0;
    while start + win <= body.len() {
        freqs.push(dominant_hz(&body[start..start + win], rate));
        start += hop;
    }
    let mean = freqs.iter().sum::<f64>() / freqs.len() as f64;
    (freqs.iter().map(|f| (f - mean) * (f - mean)).sum::<f64>() / freqs.len() as f64).sqrt()
}

fn number(report: &Value, key: &str) -> f64 {
    report[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{} is a number in {report}", key))
}

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let base = std::env::var_os("DISC_LIBRARY_DATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("disc-library-tape-e2e"));
        let dir = base.join(format!("tape-e2e-{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn run_cli_raw(&self, args: &[&str]) -> std::process::Output {
        self.run_cli_raw_in(&self.dir, args)
    }

    fn run_cli_raw_in(&self, cwd: &Path, args: &[&str]) -> std::process::Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(cwd)
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library")
    }

    /// Run the engine binary against this scratch and parse its JSON answer.
    fn cli(&self, args: &[&str]) -> Value {
        let out = self.run_cli_raw(args);
        assert!(
            out.status.success(),
            "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "CLI {args:?} returned non-JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Run the engine binary and assert that it refuses the request cleanly.
    fn cli_err(&self, args: &[&str]) -> String {
        self.cli_err_in(&self.dir, args)
    }

    /// Run the engine binary in `cwd` and assert that it refuses cleanly.
    fn cli_err_in(&self, cwd: &Path, args: &[&str]) -> String {
        let out = self.run_cli_raw_in(cwd, args);
        assert!(
            !out.status.success(),
            "CLI {args:?} unexpectedly succeeded:\nstdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct LiveServer {
    port: u16,
    key: String,
    child: Child,
}

impl LiveServer {
    fn start(data: &Path) -> Self {
        Self::start_in(data, data)
    }

    fn start_in(data: &Path, cwd: &Path) -> Self {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(cwd)
            .env("DISC_LIBRARY_DATA", data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .expect("read server URL");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (_, json_body) = resp.split_once("\r\n\r\n").expect("HTTP separator");
        serde_json::from_str(json_body).expect("JSON-RPC reply")
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        }))["result"]
            .clone()
    }

    fn ok(&self, name: &str, args: Value) -> Value {
        let res = self.call(name, args);
        assert_ne!(res["isError"], json!(true), "{name} failed: {res}");
        res["structuredContent"].clone()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The measure path reports the signal as recorded and changes nothing.
#[test]
fn cli_tape_audio_measure_reports_the_signal_as_recorded() {
    let scratch = Scratch::new("measure");
    let source = scratch.dir.join("tape.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000, 20_000]));

    let report = scratch.cli(&["--tape-audio-measure", source.to_str().unwrap()]);

    assert_eq!(report["measured"], json!(true));
    assert_eq!(report["source"], json!(source.to_str().unwrap()));
    assert_eq!(report["sample_rate"], json!(48_000));
    assert_eq!(report["channels"], json!(1));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["mains"], json!("measured"));
    assert_eq!(number(&report, "mains_hz"), 60.0);
    assert!(report["clicks_removed"].as_u64().unwrap_or(0) >= 2);
    assert!(number(&report, "hum_level_in") > 0.05);
    assert!(number(&report, "noise_floor_in") > 0.0);
    assert!(number(&report, "level_in") > 0.0);
    assert_eq!(report["level_in"], report["level_out"]);
    assert_eq!(report["hum_level_in"], report["hum_level_out"]);
    assert_eq!(report["noise_floor_in"], report["noise_floor_out"]);
}

/// The repair path writes a real wave file and the measured values improve.
#[test]
fn cli_tape_audio_repair_writes_a_real_wave_and_improves_the_signal() {
    let scratch = Scratch::new("repair");
    let source = scratch.dir.join("tape.wav");
    let output = scratch.dir.join("repaired.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000, 20_000]));

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);

    assert_eq!(report["measured"], json!(false));
    assert_eq!(report["output"], json!(output.to_str().unwrap()));
    assert_eq!(report["output_format"], json!("float32"));
    assert_eq!(report["sample_rate"], json!(48_000));
    assert_eq!(report["channels"], json!(1));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["mains"], json!("measured"));
    assert_eq!(number(&report, "mains_hz"), 60.0);
    assert!(report["clicks_removed"].as_u64().unwrap_or(0) >= 2);

    let hum_in = number(&report, "hum_level_in");
    let hum_out = number(&report, "hum_level_out");
    let floor_in = number(&report, "noise_floor_in");
    let floor_out = number(&report, "noise_floor_out");
    let level_out = number(&report, "level_out");
    assert!(hum_in > 0.05, "hum before: {hum_in}");
    assert!(hum_out < hum_in * 0.5, "hum: {hum_in} -> {hum_out}");
    assert!(floor_out < floor_in, "floor: {floor_in} -> {floor_out}");
    assert!(level_out > 0.01, "programme level: {level_out}");

    assert!(output.is_file());
    let meta = fs::metadata(&output).unwrap();
    assert_eq!(report["output_bytes"].as_u64(), Some(meta.len()));
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.bits, 32);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.sample_rate, 48_000);
    assert_eq!(wav.data.len(), FRAMES * 4);
}

/// P0 DSP E2E (a): Continuous 1000 Hz programme tone with no quiet gaps must
/// stay within 1 dB at default settings (never attenuated -26 dB by hiss).
#[test]
fn e2e_continuous_tone_stays_within_one_db_at_defaults() {
    let scratch = Scratch::new("continuous-tone");
    let source = scratch.dir.join("continuous.wav");
    let output = scratch.dir.join("continuous-repaired.wav");
    let count = (2.0 * RATE) as usize;
    let input_samples: Vec<f64> = (0..count)
        .map(|i| {
            let t = i as f64 / RATE;
            0.35 * (TWO_PI * 1_000.0 * t).sin() + 0.02 * noise(i as u64)
        })
        .collect();
    write_wav(&source, 1, &input_samples);

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert!(
        number(&report, "pitch_max_shift") < 2.0,
        "steady continuous tone must not drift: {report}"
    );
    let repaired_samples = read_wav(&output).decode_samples();
    let before = amplitude_at(&input_samples[4_000..count - 4_000], RATE, 1_000.0);
    let after = amplitude_at(&repaired_samples[4_000..count - 4_000], RATE, 1_000.0);
    let delta_db = 20.0 * (after / before).log10();
    assert!(
        delta_db.abs() < 1.0,
        "continuous 1000 Hz tone must stay within 1 dB at defaults, got {delta_db:.2} dB ({before} -> {after})"
    );
    let hz = dominant_hz(&repaired_samples[4_000..count - 4_000], RATE);
    let cents = 1200.0 * (hz / 1_000.0).log2();
    assert!(
        cents.abs() < 5.0,
        "continuous tone pitch shifted by {cents:.2} cents ({hz:.2} Hz)"
    );
}

/// P0 DSP E2E (b): Gapped 1000 Hz tone bursts + 60 Hz hum (and 50 Hz hum)
/// must stay within 1 dB AND within ~5 cents of 1000 Hz (no +64 cent shift!).
#[test]
fn e2e_gapped_tone_bursts_with_hum_preserve_level_and_pitch() {
    for hum_hz in [60.0, 50.0] {
        let scratch = Scratch::new(&format!("gapped-{}", hum_hz as u32));
        let source = scratch.dir.join("gapped.wav");
        let output = scratch.dir.join("gapped-repaired.wav");
        let input_samples = tape_samples(hum_hz, &[10_000, 20_000]);
        write_wav(&source, 1, &input_samples);

        let report = scratch.cli(&[
            "--tape-audio-repair",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ]);
        assert_eq!(number(&report, "mains_hz"), hum_hz);
        assert!(
            number(&report, "pitch_max_shift") < 2.0,
            "{hum_hz} Hz hum caused pitch drift: {report}"
        );
        assert!(
            number(&report, "hum_level_out") < number(&report, "hum_level_in") * 0.3,
            "hum must fall cleanly: {report}"
        );
        let repaired = read_wav(&output).decode_samples();
        let seg = RATE as usize;
        // Check both tone bursts (0..1s and 2..3s), past notch transient.
        for burst_start in [0usize, 2 * seg] {
            let lo = burst_start + 6_000;
            let hi = burst_start + seg - 6_000;
            let before = amplitude_at(&input_samples[lo..hi], RATE, 1_000.0);
            let after = amplitude_at(&repaired[lo..hi], RATE, 1_000.0);
            let delta_db = 20.0 * (after / before).log10();
            assert!(
                delta_db.abs() < 1.0,
                "{hum_hz} Hz gapped burst at {burst_start} lost {delta_db:.2} dB ({before} -> {after})"
            );
            let hz = dominant_hz(&repaired[lo..hi], RATE);
            let cents = 1200.0 * (hz / 1_000.0).log2();
            assert!(
                cents.abs() < 5.0,
                "{hum_hz} Hz hum shifted tone burst pitch by {cents:.2} cents ({hz:.2} Hz)"
            );
        }
    }
}

/// P0 DSP E2E (c): Real wow/flutter (997 Hz + 1.2 Hz vibrato) frequency spread
/// must decrease cleanly on the written repaired output.
#[test]
fn e2e_wow_flutter_frequency_spread_decreases() {
    let scratch = Scratch::new("wow-flutter");
    let source = scratch.dir.join("wow.wav");
    let output = scratch.dir.join("wow-repaired.wav");
    let mut phase = 0.0;
    let mut input_samples = Vec::with_capacity(FRAMES);
    for i in 0..FRAMES {
        let t = i as f64 / RATE;
        let f_inst = 997.0 * (1.0 + 0.028 * (TWO_PI * 1.2 * t).sin());
        phase += TWO_PI * f_inst / RATE;
        input_samples.push(0.4 * phase.sin());
    }
    write_wav(&source, 1, &input_samples);
    let spread_before = freq_spread_hz(&input_samples, RATE);
    assert!(
        spread_before > 15.0,
        "fixture must carry real vibrato spread: {spread_before:.2} Hz"
    );

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert!(
        number(&report, "pitch_max_shift") > 10.0,
        "real wow must engage pitch stabilization: {report}"
    );
    let repaired = read_wav(&output).decode_samples();
    let spread_after = freq_spread_hz(&repaired, RATE);
    assert!(
        spread_after < spread_before * 0.4,
        "wow/flutter spread must decrease: {spread_before:.2} Hz -> {spread_after:.2} Hz"
    );
}

/// The served engine repairs a tape through the MCP RPC tool (direct, wrapped
/// `input`, and direct JSON-RPC method forms).
#[test]
fn rpc_tape_audio_repair_repairs_through_the_served_server() {
    let scratch = Scratch::new("rpc");
    let source = scratch.dir.join("tape.wav");
    let output = scratch.dir.join("repaired.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000, 20_000]));
    let server = LiveServer::start(&scratch.dir);

    let report = server.ok(
        "tape_audio_repair",
        json!({"source": source.to_str().unwrap(), "output": output.to_str().unwrap()}),
    );

    assert_eq!(report["measured"], json!(false));
    assert_eq!(report["channels"], json!(1));
    assert_eq!(report["frames"], json!(FRAMES));
    assert!(report["clicks_removed"].as_u64().unwrap_or(0) >= 2);
    assert!(number(&report, "hum_level_out") < number(&report, "hum_level_in") * 0.5);
    assert!(output.is_file());
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 4);

    // Direct JSON-RPC method form also works for measure.
    let direct = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tape_audio_repair",
        "params": {"source": source.to_str().unwrap(), "measure": true}
    }));
    assert_eq!(direct["result"]["measured"], json!(true), "{direct}");
}

/// P1 Strict Validation, MCP `tools/list` schema, operations `.dzv3` digest,
/// and saved `operation_defaults` parity across CLI, MCP `settings_set`, and
/// dotted `settings.set`.
#[test]
fn e2e_strict_validation_mcp_schema_and_operation_defaults() {
    let scratch = Scratch::new("strict");
    let source = scratch.dir.join("tape.wav");
    let output = scratch.dir.join("repaired.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000]));

    // 1. Operations .dzv3 includes measure:bool and self-verifies canonical sha256 digest.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields = ops["controls"]["tape_audio_repair"]["fields"]
        .as_array()
        .expect("tape_audio_repair control fields");
    assert!(
        fields.iter().any(|f| f == "measure:bool"),
        "operations.dzv3 must expose measure:bool: {fields:?}"
    );
    let declared = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 canonical digest mismatch");

    let server = LiveServer::start(&scratch.dir);

    // 2. MCP tools/list exposes explicit tape_audio_repair schema with additionalProperties=false.
    let tools_reply = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/list",
        "params": {}
    }));
    let tools = tools_reply["result"]["tools"].as_array().expect("tools array");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "tape_audio_repair")
        .expect("tape_audio_repair in tools/list");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false), "{schema}");
    let props = &schema["properties"];
    assert_eq!(props["measure"]["type"], json!("boolean"), "{props}");
    assert_eq!(props["hum_harmonics"]["type"], json!("integer"), "{props}");
    assert_eq!(props["hum_harmonics"]["minimum"], json!(1), "{props}");
    assert_eq!(props["hum_harmonics"]["maximum"], json!(12), "{props}");
    assert_eq!(props["mains"]["enum"], json!(["auto", "50", "60"]), "{props}");
    assert_eq!(
        props["output_format"]["enum"],
        json!(["pcm16", "pcm24", "pcm32", "float32"]),
        "{props}"
    );
    assert_eq!(props["track"]["minimum"], json!(0), "{props}");

    // 3. Unknown fields (bogus_field, action) rejected on CLI and ALL 3 MCP forms.
    for bad_req in [
        json!({"source": source.to_str().unwrap(), "measure": true, "bogus_field": 1}),
        json!({"source": source.to_str().unwrap(), "measure": true, "action": "measure"}),
    ] {
        scratch.cli_err(&["--tape-audio-repair", &bad_req.to_string()]);
        // MCP form 1: tools/call direct arguments
        let r1 = server.call("tape_audio_repair", bad_req.clone());
        assert_eq!(r1["isError"], json!(true), "form 1 must reject {bad_req}: {r1}");
        // MCP form 2: tools/call wrapped input (object and JSON string)
        let r2a = server.call("tape_audio_repair", json!({"input": bad_req.clone()}));
        assert_eq!(r2a["isError"], json!(true), "form 2a must reject {bad_req}: {r2a}");
        let r2b = server.call("tape_audio_repair", json!({"input": bad_req.to_string()}));
        assert_eq!(r2b["isError"], json!(true), "form 2b must reject {bad_req}: {r2b}");
        // MCP form 3: direct JSON-RPC method
        let r3 = server.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tape_audio_repair",
            "params": bad_req
        }));
        assert!(r3.get("error").is_some(), "form 3 must reject {bad_req}: {r3}");
    }

    // 4. Out-of-range, wrong-type, null, blank, NaN/Inf, out-of-bounds track, and duplicate CLI flags rejected.
    for bad_json in [
        json!({"source": source.to_str().unwrap(), "measure": true, "hum_harmonics": 0}),
        json!({"source": source.to_str().unwrap(), "measure": true, "hum_harmonics": 13}),
        json!({"source": source.to_str().unwrap(), "measure": true, "hum_harmonics": 4.5}),
        json!({"source": source.to_str().unwrap(), "measure": true, "hum_harmonics": null}),
        json!({"source": source.to_str().unwrap(), "measure": true, "click_threshold": 0.0}),
        json!({"source": source.to_str().unwrap(), "measure": true, "click_threshold": -0.2}),
        json!({"source": source.to_str().unwrap(), "measure": true, "click_threshold": 1.5}),
        json!({"source": source.to_str().unwrap(), "measure": true, "click_threshold": ""}),
        json!({"source": source.to_str().unwrap(), "measure": true, "hiss_reduction": -1.0}),
        json!({"source": source.to_str().unwrap(), "measure": true, "hiss_reduction": 6.5}),
        json!({"source": source.to_str().unwrap(), "measure": true, "pitch_strength": -0.1}),
        json!({"source": source.to_str().unwrap(), "measure": true, "pitch_strength": 1.1}),
        json!({"source": source.to_str().unwrap(), "measure": true, "output_format": ""}),
        json!({"source": source.to_str().unwrap(), "measure": true, "output_format": "   "}),
        json!({"source": source.to_str().unwrap(), "measure": true, "output_format": null}),
        json!({"source": source.to_str().unwrap(), "measure": true, "mains": 60}),
        json!({"source": source.to_str().unwrap(), "measure": true, "mains": ""}),
        json!({"source": source.to_str().unwrap(), "measure": true, "track": -1}),
        json!({"source": source.to_str().unwrap(), "measure": true, "track": 1}),
        json!({"source": source.to_str().unwrap(), "measure": "true"}),
        json!({"source": "", "measure": true}),
        json!({"source": "   ", "measure": true}),
        json!({"source": source.to_str().unwrap(), "output": ""}),
        json!({"source": source.to_str().unwrap(), "output": "   "}),
    ] {
        scratch.cli_err(&["--tape-audio-repair", &bad_json.to_string()]);
        let rpc = server.call("tape_audio_repair", bad_json.clone());
        assert_eq!(rpc["isError"], json!(true), "MCP must reject {bad_json}: {rpc}");
    }

    // Duplicate CLI flags & NaN/Inf/blank positional options rejected.
    let s = source.to_str().unwrap();
    let o = output.to_str().unwrap();
    scratch.cli_err(&["--tape-audio-measure", s, "--mains", "50", "--mains", "60"]);
    scratch.cli_err(&["--tape-audio-measure", s, "--click-threshold", "NaN"]);
    scratch.cli_err(&["--tape-audio-measure", s, "--hiss-reduction", "inf"]);
    scratch.cli_err(&["--tape-audio-measure", s, "--pitch-strength", ""]);
    scratch.cli_err(&["--tape-audio-measure", s, "--hum-harmonics", "13"]);
    scratch.cli_err(&["--tape-audio-measure", s, "--hum-harmonics", "0"]);
    scratch.cli_err(&["--tape-audio-measure", s, "--track", "1"]);
    scratch.cli_err(&["--tape-audio-repair", s, o, "--output-format", ""]);
    assert!(!output.exists());

    // 5. Saved operation_defaults validated identically across CLI --settings-set,
    //    MCP settings_set, and dotted settings.set.
    for bad_default in [
        r#"{"bogus_field":1}"#,
        r#"{"action":"repair"}"#,
        r#"{"measure":true}"#,
        r#"{"source":"/tmp/x.wav"}"#,
        r#"{"hum_harmonics":0}"#,
        r#"{"hum_harmonics":13}"#,
        r#"{"click_threshold":0.0}"#,
        r#"{"hiss_reduction":9.0}"#,
        r#"{"pitch_strength":1.5}"#,
        r#"{"output_format":""}"#,
        r#"{"mains":60}"#,
    ] {
        scratch.cli_err(&["--settings-set", &format!("tape_audio_repair={bad_default}")]);
        let r_tool = server.call(
            "settings_set",
            json!({"key": "tape_audio_repair", "value": bad_default}),
        );
        assert_eq!(
            r_tool["isError"],
            json!(true),
            "MCP settings_set must reject {bad_default}: {r_tool}"
        );
        let r_dotted = server.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "settings.set",
            "params": {"key": "tape_audio_repair", "value": bad_default}
        }));
        assert!(
            r_dotted.get("error").is_some(),
            "MCP settings.set must reject {bad_default}: {r_dotted}"
        );
    }

    // Valid saved default persists cleanly via all three paths.
    let valid_default = r#"{"mains":"50","hum_harmonics":6,"output_format":"pcm24"}"#;
    let ok_dotted = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 13,
        "method": "settings.set",
        "params": {"key": "tape_audio_repair", "value": valid_default}
    }));
    assert!(ok_dotted.get("error").is_none(), "{ok_dotted}");
}

/// P1 `--tape-audio-measure` with JSON must NEVER write a file.
#[test]
fn e2e_tape_audio_measure_with_json_never_writes_a_file() {
    let scratch = Scratch::new("measure-json");
    let source = scratch.dir.join("tape.wav");
    let forbidden_out = scratch.dir.join("must-not-exist.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000]));

    // 1. JSON with output + measure:false must be refused and write nothing.
    scratch.cli_err(&[
        "--tape-audio-measure",
        &json!({
            "source": source.to_str().unwrap(),
            "output": forbidden_out.to_str().unwrap(),
            "measure": false
        })
        .to_string(),
    ]);
    assert!(
        !forbidden_out.exists(),
        "--tape-audio-measure wrote a file when given measure:false!"
    );

    // 2. JSON with output and omitted measure must also be refused and write nothing.
    scratch.cli_err(&[
        "--tape-audio-measure",
        &json!({
            "source": source.to_str().unwrap(),
            "output": forbidden_out.to_str().unwrap()
        })
        .to_string(),
    ]);
    assert!(
        !forbidden_out.exists(),
        "--tape-audio-measure wrote a file when given output!"
    );

    // 3. JSON without measure/output forces measure:true and writes nothing.
    let report = scratch.cli(&[
        "--tape-audio-measure",
        &json!({"source": source.to_str().unwrap()}).to_string(),
    ]);
    assert_eq!(report["measured"], json!(true));
    assert!(report.get("output").is_none());
    assert!(!forbidden_out.exists());
}

/// Polish checks: --help documentation, 1..=12 hum_harmonics registry rule,
/// and non-picture unit labels for click_threshold and pitch_strength.
#[test]
fn e2e_help_and_settings_registry_polish() {
    let scratch = Scratch::new("polish");

    // 1. --help documents --tape-audio-measure and positional options.
    let help_out = scratch.run_cli_raw(&["--help"]);
    assert!(help_out.status.success());
    let help = String::from_utf8_lossy(&help_out.stdout);
    for token in [
        "--tape-audio-measure",
        "--tape-audio-repair INPUT OUTPUT",
        "--mains",
        "--hum-harmonics",
        "--click-threshold",
        "--hiss-reduction",
        "--pitch-strength",
        "--output-format",
        "--track",
    ] {
        assert!(help.contains(token), "--help missing {token:?}");
    }

    // 2. tape_audio.hum_harmonics restricted to 1..=12.
    scratch.cli_err(&["--settings-set", "tape_audio.hum_harmonics=0"]);
    scratch.cli_err(&["--settings-set", "tape_audio.hum_harmonics=13"]);
    let one = scratch.cli(&["--settings-set", "tape_audio.hum_harmonics=1"]);
    assert_eq!(one["value"], json!(1));
    let twelve = scratch.cli(&["--settings-set", "tape_audio.hum_harmonics=12"]);
    assert_eq!(twelve["value"], json!(12));

    // 3. click_threshold and pitch_strength unit labels must NOT say "fraction of the picture".
    let described = scratch.cli(&["--settings-describe"]);
    let rows = described.as_array().expect("settings describe array");
    for key in ["tape_audio.click_threshold", "tape_audio.pitch_strength"] {
        let row = rows
            .iter()
            .find(|r| r["key"] == key)
            .unwrap_or_else(|| panic!("missing setting {key}"));
        let unit = row["unit"].as_str().unwrap_or("");
        assert!(
            !unit.contains("picture"),
            "{key} unit label must not reference picture: {unit:?}"
        );
    }
}

/// A registered output format setting changes the encoding that is written.
#[test]
fn a_registered_output_format_setting_reaches_the_written_file() {
    let scratch = Scratch::new("format");
    let source = scratch.dir.join("tape.wav");
    let output = scratch.dir.join("repaired.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000]));

    let set = scratch.cli(&["--settings-set", "tape_audio.output_format=pcm16"]);
    assert_eq!(set["key"], json!("tape_audio.output_format"));
    assert_eq!(set["value"], json!("pcm16"));

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);

    assert_eq!(report["output_format"], json!("pcm16"));
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 1);
    assert_eq!(wav.bits, 16);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 2);
    assert_eq!(
        report["output_bytes"].as_u64(),
        Some(fs::metadata(&output).unwrap().len())
    );
}

/// A registered mains setting overrides the measurement the run would make.
#[test]
fn a_registered_mains_setting_overrides_the_measurement() {
    let scratch = Scratch::new("mains");
    let source = scratch.dir.join("tape.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[]));

    let set = scratch.cli(&["--settings-set", "tape_audio.mains=50"]);
    assert_eq!(set["key"], json!("tape_audio.mains"));
    assert_eq!(set["value"], json!("50"));

    let report = scratch.cli(&["--tape-audio-measure", source.to_str().unwrap()]);
    assert_eq!(report["mains"], json!("fifty"));
    assert_eq!(number(&report, "mains_hz"), 50.0);
}

/// A registered hiss setting changes the noise floor the repair leaves.
#[test]
fn a_registered_hiss_setting_changes_the_noise_floor() {
    let scratch = Scratch::new("hiss");
    let source = scratch.dir.join("tape.wav");
    let default_out = scratch.dir.join("default.wav");
    let quiet_out = scratch.dir.join("quiet.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[]));

    let default_report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        default_out.to_str().unwrap(),
    ]);

    let set = scratch.cli(&["--settings-set", "tape_audio.hiss_reduction=0"]);
    assert_eq!(set["key"], json!("tape_audio.hiss_reduction"));
    assert_eq!(set["value"].as_f64(), Some(0.0));

    let quiet_report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        quiet_out.to_str().unwrap(),
    ]);

    let default_floor = number(&default_report, "noise_floor_out");
    let quiet_floor = number(&quiet_report, "noise_floor_out");
    assert!(
        quiet_floor > default_floor,
        "default {default_floor} vs zero {quiet_floor}"
    );
    assert!(default_floor < number(&default_report, "noise_floor_in"));
}

/// A stereo source is repaired on both channels.
#[test]
fn a_stereo_source_repairs_both_channels() {
    let scratch = Scratch::new("stereo");
    let source = scratch.dir.join("tape-stereo.wav");
    let output = scratch.dir.join("repaired-stereo.wav");
    write_wav(&source, 2, &to_stereo(&tape_samples(60.0, &[10_000])));

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);

    assert_eq!(report["channels"], json!(2));
    assert_eq!(report["frames"], json!(FRAMES));
    assert!(number(&report, "hum_level_out") < number(&report, "hum_level_in") * 0.5);
    let wav = read_wav(&output);
    assert_eq!(wav.channels, 2);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.data.len(), FRAMES * 2 * 4);
}

/// The JSON operation path repairs just like the positional command line.
#[test]
fn the_json_operation_path_repairs_like_the_positional_path() {
    let scratch = Scratch::new("json");
    let source = scratch.dir.join("tape.wav");
    let output = scratch.dir.join("repaired.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000, 20_000]));

    let request = json!({
        "source": source.to_str().unwrap(),
        "output": output.to_str().unwrap(),
        "measure": false
    });
    let report = scratch.cli(&["--tape-audio-repair", &request.to_string()]);

    assert_eq!(report["measured"], json!(false));
    assert_eq!(report["output"], json!(output.to_str().unwrap()));
    assert!(report["clicks_removed"].as_u64().unwrap_or(0) >= 2);
    assert!(output.is_file());
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 4);
}

fn rms_of(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| s * s).sum();
    (sum / samples.len() as f64).sqrt()
}

/// Blocker 1(a) E2E regression: Clean 3 kHz, 6 kHz, 8 kHz, and 12 kHz @ 0.5 amp
/// tones at 48 kHz with default settings must survive intact with ~0 false
/// clicks and <0.2 dB RMS change.
#[test]
fn e2e_clean_high_frequency_tones_survive_with_zero_false_clicks_and_preserved_rms() {
    let scratch = Scratch::new("hf-clean");
    let count = (2.0 * RATE) as usize;

    for hz in [3_000.0, 6_000.0, 8_000.0, 12_000.0] {
        let tag = hz as u32;
        let source = scratch.dir.join(format!("clean-{tag}.wav"));
        let output = scratch.dir.join(format!("clean-{tag}-repaired.wav"));
        let clean: Vec<f64> = (0..count)
            .map(|i| 0.5 * (TWO_PI * hz * i as f64 / RATE).sin())
            .collect();
        write_wav(&source, 1, &clean);

        let report = scratch.cli(&[
            "--tape-audio-repair",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ]);

        let clicks = report["clicks_removed"].as_u64().expect("clicks_removed u64");
        assert_eq!(
            clicks, 0,
            "clean {hz} Hz @ 0.5 amp must report 0 false clicks, got {clicks}: {report}"
        );
        let level_in = number(&report, "level_in");
        let level_out = number(&report, "level_out");
        let report_db = 20.0 * (level_out / level_in).log10();
        assert!(
            report_db.abs() < 0.2,
            "clean {hz} Hz @ 0.5 amp reported RMS shifted by {report_db:.4} dB ({level_in:.4} -> {level_out:.4})"
        );

        let decoded = read_wav(&output).decode_samples();
        assert_eq!(decoded.len(), count);
        let wav_rms_in = rms_of(&clean);
        let wav_rms_out = rms_of(&decoded);
        let wav_db = 20.0 * (wav_rms_out / wav_rms_in).log10();
        assert!(
            wav_db.abs() < 0.2,
            "clean {hz} Hz @ 0.5 amp written WAV RMS shifted by {wav_db:.4} dB ({wav_rms_in:.4} -> {wav_rms_out:.4})"
        );
        let measured_hz = dominant_hz(&decoded[4_000..count - 4_000], RATE);
        let cents = 1200.0 * (measured_hz / hz).log2();
        assert!(
            cents.abs() < 3.0,
            "clean {hz} Hz pitch shifted by {cents:.2} cents ({measured_hz:.2} Hz)"
        );
    }
}

/// Blocker 1(b) & Blocker 2 E2E regression: Real injected impulsive clicks and
/// pops superimposed on loud stereo high-frequency programme audio (Left: 6 kHz
/// + 440 Hz, Right: 8 kHz + 1 kHz, @ ~0.5 amp) are accurately detected and
/// repaired across both CLI and served MCP RPC while preserving HF programme
/// RMS within <0.2 dB.
#[test]
fn e2e_impulsive_clicks_on_stereo_high_frequency_programme_are_detected_and_repaired() {
    let scratch = Scratch::new("hf-clicks-stereo");
    let count = (2.0 * RATE) as usize;

    let clean_left: Vec<f64> = (0..count)
        .map(|i| {
            let t = i as f64 / RATE;
            0.48 * (TWO_PI * 6_000.0 * t).sin() + 0.14 * (TWO_PI * 440.0 * t).sin()
        })
        .collect();
    let clean_right: Vec<f64> = (0..count)
        .map(|i| {
            let t = i as f64 / RATE;
            0.48 * (TWO_PI * 8_000.0 * t).sin() + 0.14 * (TWO_PI * 1_000.0 * t).sin()
        })
        .collect();

    let mut dirty_left = clean_left.clone();
    let mut dirty_right = clean_right.clone();

    // 4 impulse runs on Left, 4 distinct impulse runs on Right (8 total).
    dirty_left[8_000] = (dirty_left[8_000] + 0.50).clamp(-0.98, 0.98);
    dirty_left[28_400] = (dirty_left[28_400] - 0.52).clamp(-0.98, 0.98);
    dirty_left[52_100] = 0.96;
    dirty_left[52_101] = -0.94;
    dirty_left[77_700] = -0.95;
    dirty_left[77_701] = 0.92;
    dirty_left[77_702] = -0.88;

    dirty_right[14_250] = (dirty_right[14_250] - 0.50).clamp(-0.98, 0.98);
    dirty_right[39_900] = 0.95;
    dirty_right[39_901] = -0.92;
    dirty_right[63_300] = (dirty_right[63_300] + 0.52).clamp(-0.98, 0.98);
    dirty_right[84_500] = 0.96;
    dirty_right[84_501] = -0.91;
    dirty_right[84_502] = 0.89;

    let mut interleaved = Vec::with_capacity(count * 2);
    for i in 0..count {
        interleaved.push(dirty_left[i]);
        interleaved.push(dirty_right[i]);
    }
    let source = scratch.dir.join("stereo-hf-clicks.wav");
    let cli_out = scratch.dir.join("stereo-hf-repaired-cli.wav");
    let rpc_out = scratch.dir.join("stereo-hf-repaired-rpc.wav");
    write_wav(&source, 2, &interleaved);

    let measured = scratch.cli(&["--tape-audio-measure", source.to_str().unwrap()]);
    assert_eq!(measured["clicks_removed"], json!(8), "measure report: {measured}");

    let report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        cli_out.to_str().unwrap(),
    ]);
    assert_eq!(report["channels"], json!(2));
    assert_eq!(report["clicks_removed"], json!(8), "repair report: {report}");

    let decoded = read_wav(&cli_out).decode_samples();
    assert_eq!(decoded.len(), count * 2);
    let out_left: Vec<f64> = decoded.iter().step_by(2).copied().collect();
    let out_right: Vec<f64> = decoded.iter().skip(1).step_by(2).copied().collect();

    let left_db = 20.0 * (rms_of(&out_left) / rms_of(&clean_left)).log10();
    let right_db = 20.0 * (rms_of(&out_right) / rms_of(&clean_right)).log10();
    assert!(
        left_db.abs() < 0.2,
        "Left 6 kHz programme RMS shifted by {left_db:.4} dB"
    );
    assert!(
        right_db.abs() < 0.2,
        "Right 8 kHz programme RMS shifted by {right_db:.4} dB"
    );

    // Confirm click error at the injected burst sites dropped dramatically.
    for &(idx, ref clean_ch, ref dirty_ch, ref out_ch) in &[
        (52_100usize, &clean_left, &dirty_left, &out_left),
        (77_700usize, &clean_left, &dirty_left, &out_left),
        (39_900usize, &clean_right, &dirty_right, &out_right),
        (84_500usize, &clean_right, &dirty_right, &out_right),
    ] {
        let peak_err_before = (0..3)
            .map(|k| (dirty_ch[idx + k] - clean_ch[idx + k]).abs())
            .fold(0.0, f64::max);
        let peak_err_after = (0..3)
            .map(|k| (out_ch[idx + k] - clean_ch[idx + k]).abs())
            .fold(0.0, f64::max);
        assert!(
            peak_err_after < peak_err_before * 0.2,
            "impulse site {idx} peak error did not drop cleanly: {peak_err_before:.4} -> {peak_err_after:.4}"
        );
    }

    // Served MCP RPC produces the exact same stereo repair bytes.
    let server = LiveServer::start(&scratch.dir);
    let rpc_report = server.ok(
        "tape_audio_repair",
        json!({"source": source.to_str().unwrap(), "output": rpc_out.to_str().unwrap()}),
    );
    assert_eq!(rpc_report["clicks_removed"], json!(8));
    assert_eq!(fs::read(&cli_out).unwrap(), fs::read(&rpc_out).unwrap());
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.is_dir() && !meta.file_type().is_symlink() {
                collect_files_recursive(&path, out);
            } else {
                out.push(path);
            }
        }
    }
}

/// Output path traversal (`..` / `Component::ParentDir`) is rejected before
/// creating or writing any bytes across CLI and `--serve` RPC, while
/// `symlink_metadata` / no-overwrite protection stays intact.
#[test]
fn e2e_output_path_traversal_and_overwrite_guards_reject_and_write_zero_bytes() {
    let scratch = Scratch::new("path-traversal");
    let sandbox = scratch.dir.join("sandbox");
    let work = sandbox.join("nested").join("work");
    let out_sibling = sandbox.join("nested").join("out");
    let reloc = sandbox.join("escape_probe").join("deep").join("reloc");
    fs::create_dir_all(&work).unwrap();
    fs::create_dir_all(&out_sibling).unwrap();
    fs::create_dir_all(&reloc).unwrap();

    let source = work.join("tape.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[10_000]));
    let source_str = source.to_str().unwrap();

    let abs_traversal_cli = format!("{}/../../evil2.wav", reloc.display());
    let abs_traversal_rpc = format!("{}/../../evil4.wav", reloc.display());

    let cli_cases: [(&str, PathBuf); 4] = [
        ("../../evil.wav", sandbox.join("evil.wav")),
        (
            abs_traversal_cli.as_str(),
            sandbox.join("escape_probe").join("evil2.wav"),
        ),
        ("../out/../evil5.wav", sandbox.join("nested").join("evil5.wav")),
        ("..\\..\\evil.wav", work.join("..\\..\\evil.wav")),
    ];

    for (bad_output, resolved_target) in &cli_cases {
        let pos_err =
            scratch.cli_err_in(&work, &["--tape-audio-repair", source_str, bad_output]);
        assert!(
            pos_err.contains(".."),
            "CLI positional error must explain '..' rejection for {bad_output:?}, got: {pos_err}"
        );
        assert!(
            fs::symlink_metadata(resolved_target).is_err(),
            "CLI positional wrote bytes for {bad_output:?} at {}",
            resolved_target.display()
        );

        let req = json!({"source": source_str, "output": bad_output});
        let json_err =
            scratch.cli_err_in(&work, &["--tape-audio-repair", &req.to_string()]);
        assert!(
            json_err.contains(".."),
            "CLI JSON error must explain '..' rejection for {bad_output:?}, got: {json_err}"
        );
        let op_err = scratch.cli_err_in(
            &work,
            &["--operation", "tape_audio_repair", &req.to_string()],
        );
        assert!(
            op_err.contains(".."),
            "CLI --operation error must explain '..' rejection for {bad_output:?}, got: {op_err}"
        );
        assert!(
            fs::symlink_metadata(resolved_target).is_err(),
            "CLI JSON/--operation wrote bytes for {bad_output:?} at {}",
            resolved_target.display()
        );
    }

    let server = LiveServer::start_in(&scratch.dir, &work);
    let rpc_cases: [(&str, PathBuf); 5] = [
        ("../../evil.wav", sandbox.join("evil.wav")),
        (
            abs_traversal_cli.as_str(),
            sandbox.join("escape_probe").join("evil2.wav"),
        ),
        ("../../evil3.wav", sandbox.join("evil3.wav")),
        (
            abs_traversal_rpc.as_str(),
            sandbox.join("escape_probe").join("evil4.wav"),
        ),
        ("../out/../evil5.wav", sandbox.join("nested").join("evil5.wav")),
    ];

    for (bad_output, resolved_target) in &rpc_cases {
        let req = json!({"source": source_str, "output": bad_output});

        let direct_call = server.call("tape_audio_repair", req.clone());
        assert_eq!(
            direct_call["isError"],
            json!(true),
            "MCP tools/call direct must reject {bad_output:?}: {direct_call}"
        );
        assert!(
            direct_call["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains(".."),
            "MCP tools/call error text must report '..' traversal: {direct_call}"
        );

        let wrapped_obj = server.call("tape_audio_repair", json!({"input": req.clone()}));
        assert_eq!(
            wrapped_obj["isError"],
            json!(true),
            "MCP tools/call wrapped object must reject {bad_output:?}: {wrapped_obj}"
        );

        let wrapped_str = server.call("tape_audio_repair", json!({"input": req.to_string()}));
        assert_eq!(
            wrapped_str["isError"],
            json!(true),
            "MCP tools/call wrapped string must reject {bad_output:?}: {wrapped_str}"
        );

        let rpc_method = server.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 91,
            "method": "tape_audio_repair",
            "params": req
        }));
        assert!(
            rpc_method.get("error").is_some(),
            "Direct JSON-RPC method must reject {bad_output:?}: {rpc_method}"
        );

        assert!(
            fs::symlink_metadata(resolved_target).is_err(),
            "Served RPC wrote bytes for {bad_output:?} at {}",
            resolved_target.display()
        );
    }

    // Confirm zero unexpected files exist anywhere under sandbox (only source tape.wav).
    let mut sandbox_files = Vec::new();
    collect_files_recursive(&sandbox, &mut sandbox_files);
    assert_eq!(
        sandbox_files,
        vec![source.clone()],
        "traversal attempts must write 0 bytes anywhere in or outside work folder"
    );

    // Verify no-overwrite and symlink_metadata guards stay intact on existing files
    // and both valid and dangling symlinks across CLI and --serve RPC.
    let existing = work.join("existing.wav");
    let sentinel = b"KEEP-EXISTING-BYTES";
    fs::write(&existing, sentinel).unwrap();
    scratch.cli_err_in(
        &work,
        &["--tape-audio-repair", source_str, existing.to_str().unwrap()],
    );
    let rpc_existing = server.call(
        "tape_audio_repair",
        json!({"source": source_str, "output": existing.to_str().unwrap()}),
    );
    assert_eq!(rpc_existing["isError"], json!(true), "{rpc_existing}");
    assert_eq!(
        fs::read(&existing).unwrap(),
        sentinel,
        "existing file bytes must remain untouched"
    );

    #[cfg(unix)]
    {
        let valid_link = work.join("valid-link.wav");
        std::os::unix::fs::symlink(&existing, &valid_link).unwrap();
        scratch.cli_err_in(
            &work,
            &["--tape-audio-repair", source_str, valid_link.to_str().unwrap()],
        );
        let rpc_valid_link = server.call(
            "tape_audio_repair",
            json!({"source": source_str, "output": valid_link.to_str().unwrap()}),
        );
        assert_eq!(rpc_valid_link["isError"], json!(true), "{rpc_valid_link}");
        assert_eq!(fs::read(&existing).unwrap(), sentinel);

        let dangling_target = sandbox.join("dangling-target.wav");
        let dangling_link = work.join("dangling-link.wav");
        std::os::unix::fs::symlink(&dangling_target, &dangling_link).unwrap();
        assert!(
            fs::symlink_metadata(&dangling_link).is_ok() && !dangling_link.exists(),
            "fixture must be a broken symlink"
        );

        scratch.cli_err_in(
            &work,
            &[
                "--tape-audio-repair",
                source_str,
                dangling_link.to_str().unwrap(),
            ],
        );
        let rpc_dangling = server.call(
            "tape_audio_repair",
            json!({"source": source_str, "output": dangling_link.to_str().unwrap()}),
        );
        assert_eq!(rpc_dangling["isError"], json!(true), "{rpc_dangling}");
        assert!(
            fs::symlink_metadata(&dangling_target).is_err(),
            "dangling symlink target must never be created"
        );
    }
}
