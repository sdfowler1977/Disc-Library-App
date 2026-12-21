//! End-to-end tests for the analog tape audio repair operation.
//!
//! These tests drive the real compiled `disc-library` binary across the
//! command line and over the served `--serve` MCP RPC, against real generated
//! tape-like wave files: a steady mains hum, tape hiss underneath it, tone
//! bursts that leave quiet gaps, and single-sample head-switching clicks. Each
//! test runs against an isolated `DISC_LIBRARY_DATA`.
//!
//! They prove the whole user-facing loop with no test-only shortcuts: the
//! operation reads real audio, runs the real de-click, pitch, hum-notch and
//! hiss stages, writes genuine valid wave bytes, re-reads those bytes to prove
//! they parse, and reports measured before and after values. The registered
//! settings are changed at runtime with `--settings-set` and the repair is
//! shown to run with the changed values.

use serde_json::{json, Value};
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

/// A deterministic noise in minus one to one, the same hash the product's own
/// measurements are pinned against, so the fixture is reproducible run to run.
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
/// at the given indices. The tone bursts leave quiet gaps, which is what the
/// noise floor is measured from.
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

/// Write the samples as a sixteen bit pulse code modulated wave file. The
/// samples are the full interleaved buffer: just the channel for mono, or
/// left and right alternating for stereo.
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

fn number(report: &Value, key: &str) -> f64 {
    report[key].as_f64().unwrap_or_else(|| panic!("{} is a number in {report}", key))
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
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("tape-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// Run the engine binary against this scratch and parse its JSON answer.
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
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
        // Row nine of the settings file is the MCP server toggle; the served
        // engine refuses to start without it.
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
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

    fn call(&self, name: &str, args: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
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
        let parsed: Value = serde_json::from_str(json_body).expect("JSON-RPC reply");
        parsed["result"].clone()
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

    assert_eq!(report["measured"], json!(true), "the measure path says so");
    assert_eq!(report["source"], json!(source.to_str().unwrap()));
    assert_eq!(report["sample_rate"], json!(48_000));
    assert_eq!(report["channels"], json!(1));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(
        report["mains"],
        json!("measured"),
        "the mains frequency was measured, not chosen"
    );
    assert_eq!(
        number(&report, "mains_hz"),
        60.0,
        "the sixty hertz hum is what gets measured"
    );
    assert!(
        report["clicks_removed"].as_u64().unwrap_or(0) >= 2,
        "the injected clicks are counted: {report}"
    );
    assert!(
        number(&report, "hum_level_in") > 0.05,
        "the hum is present to measure: {report}"
    );
    assert!(
        number(&report, "noise_floor_in") > 0.0,
        "the noise floor is measured: {report}"
    );
    assert!(
        number(&report, "level_in") > 0.0,
        "the signal has level: {report}"
    );
    // A measure repairs nothing, so before and after are the same signal.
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
    assert_eq!(
        report["output_format"],
        json!("float32"),
        "the default encoding is IEEE float"
    );
    assert_eq!(report["sample_rate"], json!(48_000));
    assert_eq!(report["channels"], json!(1));
    assert_eq!(report["frames"], json!(FRAMES));
    assert_eq!(report["mains"], json!("measured"));
    assert_eq!(number(&report, "mains_hz"), 60.0);
    assert!(
        report["clicks_removed"].as_u64().unwrap_or(0) >= 2,
        "the clicks are removed: {report}"
    );

    let hum_in = number(&report, "hum_level_in");
    let hum_out = number(&report, "hum_level_out");
    let floor_in = number(&report, "noise_floor_in");
    let floor_out = number(&report, "noise_floor_out");
    let level_out = number(&report, "level_out");
    assert!(hum_in > 0.05, "the hum is present before: {hum_in}");
    assert!(
        hum_out < hum_in * 0.5,
        "the hum falls from {hum_in} to {hum_out}"
    );
    assert!(
        floor_out < floor_in,
        "the noise floor falls from {floor_in} to {floor_out}"
    );
    assert!(level_out > 0.01, "the programme survives at {level_out}");

    // The output file is a real wave file of the reported format and size.
    assert!(output.is_file(), "the repaired file exists");
    let meta = fs::metadata(&output).expect("the repaired file is statable");
    assert!(meta.len() > 0, "the repaired file is not empty");
    assert_eq!(
        report["output_bytes"].as_u64(),
        Some(meta.len()),
        "the report names the real byte count"
    );
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3, "the output is IEEE float");
    assert_eq!(wav.bits, 32);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.sample_rate, 48_000);
    assert_eq!(wav.data.len(), FRAMES * 4, "every frame is written as float32");
}

/// The served engine repairs a tape through the MCP RPC tool.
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
    assert!(
        report["clicks_removed"].as_u64().unwrap_or(0) >= 2,
        "the served repair removes the clicks: {report}"
    );
    let hum_in = number(&report, "hum_level_in");
    let hum_out = number(&report, "hum_level_out");
    assert!(
        hum_out < hum_in * 0.5,
        "the served repair removes the hum: {hum_in} to {hum_out}"
    );
    assert!(output.is_file(), "the served repair writes the file");
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 4);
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

    assert_eq!(
        report["output_format"],
        json!("pcm16"),
        "the registered setting names the encoding the run uses"
    );
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 1, "the output is pulse code modulation");
    assert_eq!(wav.bits, 16, "the output is sixteen bit");
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 2, "every frame is written as pcm16");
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

    assert_eq!(
        report["mains"],
        json!("fifty"),
        "the registered setting chooses the mains the run uses"
    );
    assert_eq!(
        number(&report, "mains_hz"),
        50.0,
        "the run works at fifty hertz even though the tape hums at sixty"
    );
}

/// A registered hiss setting changes the noise floor the repair leaves.
#[test]
fn a_registered_hiss_setting_changes_the_noise_floor() {
    let scratch = Scratch::new("hiss");
    let source = scratch.dir.join("tape.wav");
    let default_out = scratch.dir.join("default.wav");
    let quiet_out = scratch.dir.join("quiet.wav");
    write_wav(&source, 1, &tape_samples(60.0, &[]));

    // The default over-subtraction reduces the hiss.
    let default_report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        default_out.to_str().unwrap(),
    ]);

    // Zero over-subtraction leaves the hiss alone.
    let set = scratch.cli(&["--settings-set", "tape_audio.hiss_reduction=0"]);
    assert_eq!(set["key"], json!("tape_audio.hiss_reduction"));
    assert_eq!(
        set["value"].as_f64(),
        Some(0.0),
        "the hiss reduction is stored as zero: {set}"
    );

    let quiet_report = scratch.cli(&[
        "--tape-audio-repair",
        source.to_str().unwrap(),
        quiet_out.to_str().unwrap(),
    ]);

    let default_floor = number(&default_report, "noise_floor_out");
    let quiet_floor = number(&quiet_report, "noise_floor_out");
    assert!(
        quiet_floor > default_floor,
        "turning the hiss reduction off leaves a higher floor: \
         default {default_floor} vs zero {quiet_floor}"
    );
    assert!(
        default_floor < number(&default_report, "noise_floor_in"),
        "the default reduction lowers the floor below the input"
    );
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

    assert_eq!(report["channels"], json!(2), "both channels are repaired");
    assert_eq!(report["frames"], json!(FRAMES));
    let hum_in = number(&report, "hum_level_in");
    let hum_out = number(&report, "hum_level_out");
    assert!(
        hum_out < hum_in * 0.5,
        "the hum is removed on the stereo file: {hum_in} to {hum_out}"
    );
    let wav = read_wav(&output);
    assert_eq!(wav.channels, 2, "the output is stereo");
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.data.len(), FRAMES * 2 * 4, "both channels are written");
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
    assert!(
        report["clicks_removed"].as_u64().unwrap_or(0) >= 2,
        "the JSON path removes the clicks too: {report}"
    );
    assert!(output.is_file());
    let wav = read_wav(&output);
    assert_eq!(wav.format_code, 3);
    assert_eq!(wav.channels, 1);
    assert_eq!(wav.data.len(), FRAMES * 4);
}