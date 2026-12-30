//! End-to-end checks of the DTS core decoder.
//!
//! The fixtures are core streams that the in-house encoder of the product
//! writes, so the checks run without any third-party program.  The decoded
//! sound is measured against the tone the fixture carries, so the decoder is
//! measured against what was encoded and not against itself.

use disc_library::media_pipeline::dts_encoder;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("dts-e2e-{tag}-{}-{seq}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn bin(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd
    }

    fn run_cli(&self, args: &[&str]) -> String {
        let out = self.bin().args(args).output().expect("run disc-library");
        assert!(
            out.status.success(),
            "CLI {:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn run_cli_json(&self, args: &[&str]) -> Value {
        let stdout = self.run_cli(args);
        serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("invalid JSON from {args:?}: {e}\nraw: {stdout}"))
    }

    fn run_cli_failing(&self, args: &[&str]) -> String {
        let out = self.bin().args(args).output().expect("run disc-library");
        assert!(
            !out.status.success(),
            "CLI {:?} must fail:\nstdout: {}",
            args,
            String::from_utf8_lossy(&out.stdout)
        );
        String::from_utf8_lossy(&out.stderr).into_owned()
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RpcServer {
    child: Child,
    port: u16,
    token: String,
}

impl RpcServer {
    fn start(work: &WorkDir) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .bin()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert!(ready.contains("/mcp"), "unexpected server banner: {ready}");
        let token = fs::read_to_string(work.path("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { child, port, token }
    }

    fn call_tool(&self, name: &str, input: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": { "input": input.to_string() }
            }
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.token,
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (_, payload) = response
            .split_once("\r\n\r\n")
            .expect("HTTP body separator");
        let rpc: Value = serde_json::from_str(payload).expect("valid RPC JSON");
        assert_eq!(rpc["result"]["isError"], false, "RPC error: {rpc}");
        let text = rpc["result"]["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool JSON result")
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The rate the fixtures were recorded at.
const RATE: u32 = 48_000;

/// The number of sample blocks of a frame of the fixtures.
const BLOCKS: u32 = 16;

/// The number of samples of a channel that a frame of the fixtures carries.
const SAMPLES_PER_FRAME: usize = BLOCKS as usize * 32;

/// The tone the fixtures carry in their lowest subband.
const TONE: f64 = 100.0;

/// Write a core stream that carries a tone in its lowest subband.
///
/// Every channel of the stream carries the same tone, so the sound of the
/// stream can be measured against the tone that was written into it.
fn make_core(path: &Path, channels: usize, has_lfe: bool, frames: usize) -> Vec<u8> {
    let stream = dts_encoder::encode_tone_stream(
        RATE, channels, has_lfe, BLOCKS, frames, TONE, 1.0, false,
    )
    .expect("the fixture must encode");
    fs::write(path, &stream).expect("the fixture must be written");
    stream
}

/// Write a core stream whose frames announce an extension substream.
///
/// The extension itself belongs to DTS-HD and is written as a header of its
/// own, whose checksum the decoder verifies.
fn make_core_with_extension(path: &Path, frames: usize) -> Vec<u8> {
    let mut stream = Vec::new();
    for frame in 0..frames {
        let mut plan = dts_encoder::tone_plan(
            RATE,
            2,
            false,
            BLOCKS,
            TONE,
            1.0,
            dts_encoder::tone_phase(RATE, TONE, frame * BLOCKS as usize),
        );
        plan.ext_audio_id = 1;
        plan.ext_audio = true;
        stream.extend_from_slice(
            &dts_encoder::encode_core_frame(&plan).expect("the frame must encode"),
        );
    }
    stream.extend_from_slice(
        &dts_encoder::encode_extension_header(16, 16).expect("the header must encode"),
    );
    fs::write(path, &stream).expect("the fixture must be written");
    stream
}

/// The sound the decoder wrote, as interleaved 16 bit samples.
fn wave_pcm(path: &Path) -> Vec<i16> {
    let bytes = fs::read(path).expect("the wave file must exist");
    assert_eq!(&bytes[0..4], b"RIFF", "the wave file must start with RIFF");
    assert_eq!(&bytes[8..12], b"WAVE", "the wave file must carry WAVE");
    let mut offset = 12usize;
    let mut channels = 0usize;
    let mut rate = 0u32;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body = offset + 8;
        if id == b"fmt " {
            channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]) as usize;
            rate = u32::from_le_bytes([
                bytes[body + 4],
                bytes[body + 5],
                bytes[body + 6],
                bytes[body + 7],
            ]);
        }
        if id == b"data" {
            assert!(channels > 0, "the wave file must name its channels");
            assert_eq!(rate, RATE, "the wave file must hold the rate of the stream");
            let body = &bytes[body..body + size];
            return body
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
        }
        offset = body + size + (size % 2);
    }
    panic!("the wave file carries no data chunk");
}

/// The channel of an interleaved sound.
fn channel(samples: &[i16], index: usize, channels: usize) -> Vec<i16> {
    samples
        .iter()
        .skip(index)
        .step_by(channels)
        .copied()
        .collect()
}

/// The power of the sound at a frequency.
///
/// The power is the share of the energy of the sound that a sinusoid of the
/// frequency explains.
fn tone_power(samples: &[i16], frequency: f64, rate: u32) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let omega = 2.0 * std::f64::consts::PI * frequency / f64::from(rate);
    let (mut real, mut imaginary) = (0.0f64, 0.0f64);
    for (index, sample) in samples.iter().enumerate() {
        let phase = omega * index as f64;
        real += f64::from(*sample) * phase.cos();
        imaginary += f64::from(*sample) * phase.sin();
    }
    let count = samples.len() as f64;
    2.0 * (real * real + imaginary * imaginary) / (count * count)
}

/// The energy of the sound.
fn energy(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / samples.len() as f64
}

/// The share of the sound that the tone of the frequency explains.
fn tone_share(samples: &[i16], frequency: f64, rate: u32) -> f64 {
    let total = energy(samples);
    if total <= 0.0 {
        return 0.0;
    }
    tone_power(samples, frequency, rate) / total
}

#[test]
fn the_status_reports_the_core_and_the_extension() {
    let work = WorkDir::new("status");
    let report = work.run_cli_json(&["--dts-decode", "status"]);
    assert_eq!(report["codec"], "dts");
    assert_eq!(
        report["specification"],
        "ETSI TS 102 114 Coherent Acoustics core"
    );
    assert_eq!(report["actions"], json!(["status", "inspect", "decode"]));
    assert_eq!(report["modes"], json!(["decode", "passthrough"]));
    assert!(report["does_not_decode"]
        .as_str()
        .unwrap_or_default()
        .contains("DTS-HD"));
    assert!(report["checksum"]
        .as_str()
        .unwrap_or_default()
        .contains("never tested"));
}

#[test]
fn the_inspect_reports_the_layout_of_a_core_stream() {
    let work = WorkDir::new("inspect");
    let source = work.path("stereo.dts");
    make_core(&source, 2, false, 4);
    let report = work.run_cli_json(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert_eq!(report["sample_rate"], 48_000);
    assert_eq!(report["channels"], 2);
    assert_eq!(report["speakers"], json!(["L", "R"]));
    assert_eq!(report["has_lfe"], false);
    assert_eq!(report["extension"], "none");
    assert_eq!(report["frames"], 4);
    assert_eq!(report["core_crc"], false);
    assert_eq!(report["truncated_bytes"], 0);
    assert!(report["duration_seconds"].as_f64().unwrap_or(0.0) > 0.0);
}

#[test]
fn the_decode_writes_the_sound_of_the_core() {
    let work = WorkDir::new("decode");
    let source = work.path("stereo.dts");
    make_core(&source, 2, false, 4);
    let output = work.path("decoded.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(report["mode"], "decode");
    assert_eq!(report["sample_rate"], 48_000);
    assert_eq!(report["channels"], 2);
    assert_eq!(report["speakers"], json!(["L", "R"]));
    assert!(report["peak"].as_i64().unwrap_or(0) > 0);

    let decoded = wave_pcm(&output);
    assert_eq!(decoded.len(), 4 * SAMPLES_PER_FRAME * 2);
    // The fixture carries a tone of a hundred hertz in its lowest subband,
    // so the decoded sound is that tone.
    for index in 0..2 {
        let plane = channel(&decoded, index, 2);
        assert!(
            tone_share(&plane, TONE, RATE) > 0.6,
            "the channel {index} does not carry the tone of the fixture"
        );
    }
}

#[test]
fn a_stream_of_several_frames_decodes_into_one_sound() {
    let work = WorkDir::new("frames");
    let source = work.path("stream.dts");
    make_core(&source, 2, false, 8);
    let output = work.path("decoded.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(report["frames"], 8);
    assert_eq!(report["samples"], 8 * SAMPLES_PER_FRAME);

    let decoded = wave_pcm(&output);
    assert_eq!(decoded.len(), 8 * SAMPLES_PER_FRAME * 2);
    // The tone runs through the frames without a break, so the sound of the
    // whole stream is still the tone of the fixture.
    let left = channel(&decoded, 0, 2);
    assert!(
        tone_share(&left, TONE, RATE) > 0.6,
        "the frames do not join into one tone"
    );
    // The tone of the fixture is the loudest of the tones around it.
    let quiet = [50.0, 200.0, 400.0, 800.0]
        .iter()
        .map(|frequency| tone_power(&left, *frequency, RATE))
        .fold(0.0f64, f64::max);
    assert!(
        tone_power(&left, TONE, RATE) > quiet,
        "the tone of the fixture is not the loudest of the sound"
    );
}

#[test]
fn a_frame_that_carries_the_optional_checksums_decodes_into_the_same_sound() {
    let work = WorkDir::new("checksum");
    let source = work.path("core.dts");
    let stream = dts_encoder::encode_tone_stream(RATE, 2, false, BLOCKS, 4, TONE, 1.0, true)
        .expect("the fixture must encode");
    fs::write(&source, &stream).unwrap();

    let report = work.run_cli_json(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert_eq!(report["core_crc"], true);
    assert_eq!(report["frames"], 4);

    let output = work.path("decoded.wav");
    work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    let decoded = wave_pcm(&output);
    assert_eq!(decoded.len(), 4 * SAMPLES_PER_FRAME * 2);
    let left = channel(&decoded, 0, 2);
    assert!(
        tone_share(&left, TONE, RATE) > 0.6,
        "a frame that carries the checksums does not decode into the tone"
    );
}

#[test]
fn a_truncated_frame_is_reported_and_the_rest_is_decoded() {
    let work = WorkDir::new("truncated");
    let source = work.path("stream.dts");
    let mut stream = make_core(&source, 2, false, 4);
    let frame_bytes = stream.len() / 4;
    // The last frame is cut in half.
    stream.truncate(stream.len() - frame_bytes / 2);
    fs::write(&source, &stream).unwrap();

    let report = work.run_cli_json(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert_eq!(report["frames"], 3);
    assert_eq!(report["truncated_bytes"], frame_bytes / 2);

    let output = work.path("decoded.wav");
    let decoded = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(decoded["truncated_bytes"], frame_bytes / 2);
    let sound = wave_pcm(&output);
    assert_eq!(sound.len(), 3 * SAMPLES_PER_FRAME * 2);
}

#[test]
fn a_frame_with_an_invalid_header_is_refused() {
    let work = WorkDir::new("invalid");
    let source = work.path("frame.dts");
    let mut stream = make_core(&source, 2, false, 1);
    // The deficit samples of the frame header sit in bits 33 to 37, which
    // are in the fifth byte of the frame.  A frame that names another number
    // of deficit samples is not a frame of the standard.
    stream[4] = (stream[4] & 0x80) | 0x0e;
    fs::write(&source, &stream).unwrap();

    let stderr = work.run_cli_failing(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert!(
        stderr.contains("DTS"),
        "the failure must name the codec: {stderr}"
    );
}

#[test]
fn a_surround_stream_is_decoded_into_six_channels() {
    let work = WorkDir::new("surround");
    let source = work.path("surround.dts");
    make_core(&source, 5, true, 4);
    let output = work.path("decoded.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(report["channels"], 6);
    assert_eq!(report["speakers"], json!(["L", "R", "C", "Lfe", "Ls", "Rs"]));
    assert_eq!(report["has_lfe"], true);

    let decoded = wave_pcm(&output);
    assert_eq!(decoded.len(), 4 * SAMPLES_PER_FRAME * 6);
    // Every channel but the one of the low frequency effects carries the
    // tone of the fixture.
    for index in [0, 1, 2, 4, 5] {
        let plane = channel(&decoded, index, 6);
        assert!(
            tone_share(&plane, TONE, RATE) > 0.6,
            "the channel {index} does not carry the tone of the fixture"
        );
    }
}

#[test]
fn the_sound_is_mixed_down_to_the_channels_the_user_asks_for() {
    let work = WorkDir::new("downmix");
    let source = work.path("surround.dts");
    make_core(&source, 5, true, 4);

    let stereo = work.path("stereo.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        &json!({
            "action": "decode",
            "source": source.display().to_string(),
            "output": stereo.display().to_string(),
            "channels": 2
        })
        .to_string(),
    ]);
    assert_eq!(report["channels"], 2);
    let stereo_pcm = wave_pcm(&stereo);
    assert_eq!(stereo_pcm.len(), 4 * SAMPLES_PER_FRAME * 2);
    assert!(
        stereo_pcm.iter().any(|sample| *sample != 0),
        "the stereo mix must carry the sound of the stream"
    );

    let mono = work.path("mono.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        &json!({
            "action": "decode",
            "source": source.display().to_string(),
            "output": mono.display().to_string(),
            "channels": 1
        })
        .to_string(),
    ]);
    assert_eq!(report["channels"], 1);
    let mono_pcm = wave_pcm(&mono);
    assert_eq!(mono_pcm.len(), 4 * SAMPLES_PER_FRAME);
    assert!(
        mono_pcm.iter().any(|sample| *sample != 0),
        "the mono mix must carry the sound of the stream"
    );
}

#[test]
fn the_worker_count_the_user_asks_for_is_used_and_the_sound_is_the_same() {
    let work = WorkDir::new("workers");
    let source = work.path("surround.dts");
    make_core(&source, 5, true, 4);

    let mut sounds = Vec::new();
    // More workers than the channels of the stream divide evenly are a case
    // of their own, so the count of four is used beside the smaller ones.
    for workers in [1usize, 3, 4] {
        let output = work.path(&format!("decoded-{workers}.wav"));
        let report = work.run_cli_json(&[
            "--dts-decode",
            &json!({
                "action": "decode",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "workers": workers
            })
            .to_string(),
        ]);
        assert_eq!(report["workers_requested"], workers);
        // The workers are bound by the channels of the stream, so no more
        // workers are used than there are channels to decode.
        assert!(
            report["workers"].as_u64().unwrap_or(0) >= 1
                && report["workers"].as_u64().unwrap_or(0) <= 5,
            "unexpected worker count: {report}"
        );
        sounds.push(wave_pcm(&output));
    }
    // The worker count is a matter of speed, not of sound.
    assert_eq!(sounds[0], sounds[1], "the worker count changed the sound");
}

#[test]
fn a_passthrough_keeps_the_original_stream() {
    let work = WorkDir::new("passthrough");
    let source = work.path("stereo.dts");
    make_core(&source, 2, false, 4);
    let output = work.path("passthrough.wav");
    let report = work.run_cli_json(&[
        "--dts-decode",
        &json!({
            "action": "decode",
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "mode": "passthrough"
        })
        .to_string(),
    ]);
    assert_eq!(report["mode"], "passthrough");
    assert_eq!(report["frames"], 4);
    assert!(
        !output.exists(),
        "a passthrough must not write a decoded wave file"
    );
}

#[test]
fn a_stream_with_an_extension_reports_the_core_and_the_extension() {
    let work = WorkDir::new("extension");
    let source = work.path("core.dts");
    make_core_with_extension(&source, 4);
    let report = work.run_cli_json(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert_eq!(report["extension"], "frequency (X96)");
    assert_eq!(report["extension_substream"], true);
    assert_eq!(report["extension_bytes"], 16);
    assert_eq!(report["extension_crc"], true);
    assert_eq!(report["frames"], 4);
    assert!(report["note"]
        .as_str()
        .unwrap_or_default()
        .contains("the core was decoded and the extension was not"));

    // The core of the stream still decodes into the same sound.
    let output = work.path("decoded.wav");
    let decoded = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(decoded["channels"], 2);
    let sound = wave_pcm(&output);
    assert_eq!(sound.len(), 4 * SAMPLES_PER_FRAME * 2);
    let left = channel(&sound, 0, 2);
    assert!(
        tone_share(&left, TONE, RATE) > 0.6,
        "the core of a stream with an extension must decode into the tone"
    );
}

#[test]
fn an_extension_whose_checksum_is_broken_is_reported() {
    let work = WorkDir::new("broken");
    let source = work.path("core.dts");
    let mut stream = make_core_with_extension(&source, 4);
    // The checksum of the header covers the bytes of the header, so a byte
    // of the header that is not part of the checksum word breaks it.
    let last = stream.len();
    stream[last - 4] ^= 0x40;
    fs::write(&source, &stream).unwrap();

    let report = work.run_cli_json(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert_eq!(report["extension_crc"], false);
    assert!(report["note"]
        .as_str()
        .unwrap_or_default()
        .contains("checksum does not match"));

    // The core of the stream still decodes.
    let output = work.path("decoded.wav");
    let decoded = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(decoded["channels"], 2);
    let sound = wave_pcm(&output);
    assert_eq!(sound.len(), 4 * SAMPLES_PER_FRAME * 2);
}

#[test]
fn the_settings_of_the_product_choose_the_mode_and_the_channel_count() {
    let work = WorkDir::new("settings");
    let source = work.path("surround.dts");
    make_core(&source, 5, true, 4);
    let output = work.path("decoded.wav");
    fs::write(
        work.path("studio.json"),
        json!({"overrides": {"dts.mode": "passthrough", "dts.channels": 2}}).to_string(),
    )
    .unwrap();

    // The passthrough mode of the settings keeps the stream unchanged.
    let report = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(report["mode"], "passthrough");
    assert!(!output.exists());

    // The decode mode of the settings mixes the sound down to two channels.
    fs::write(
        work.path("studio.json"),
        json!({"overrides": {"dts.mode": "decode", "dts.channels": 2}}).to_string(),
    )
    .unwrap();
    let report = work.run_cli_json(&[
        "--dts-decode",
        "decode",
        &source.display().to_string(),
        &output.display().to_string(),
    ]);
    assert_eq!(report["mode"], "decode");
    assert_eq!(report["channels"], 2);
}

#[test]
fn the_served_rpc_exposes_the_dts_decoder() {
    let work = WorkDir::new("rpc");
    let source = work.path("stereo.dts");
    make_core(&source, 2, false, 4);
    let server = RpcServer::start(&work);

    let report = server.call_tool(
        "dts_decode",
        json!({
            "action": "inspect",
            "source": source.display().to_string(),
            "workers": 2
        }),
    );
    assert_eq!(report["sample_rate"], 48_000);
    assert_eq!(report["channels"], 2);
    assert_eq!(report["speakers"], json!(["L", "R"]));
    assert_eq!(report["frames"], 4);
}

#[test]
fn a_source_that_is_not_a_dts_stream_is_reported_as_such() {
    let work = WorkDir::new("notdts");
    let source = work.path("noise.bin");
    fs::write(&source, vec![0x11u8; 4096]).unwrap();
    let stderr = work.run_cli_failing(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert!(
        stderr.contains("DTS"),
        "the failure must name the codec: {stderr}"
    );
}

#[test]
fn a_source_that_carries_only_an_extension_is_reported_as_such() {
    let work = WorkDir::new("onlyextension");
    let source = work.path("extension.dts");
    let mut stream =
        dts_encoder::encode_extension_header(16, 16).expect("the header must encode");
    // The substream of an extension carries a body of its own.
    stream.extend_from_slice(&[0u8; 32]);
    fs::write(&source, &stream).unwrap();
    let stderr = work.run_cli_failing(&["--dts-decode", "inspect", &source.display().to_string()]);
    assert!(
        stderr.contains("DTS") && stderr.contains("extension"),
        "the failure must name the extension: {stderr}"
    );
}
