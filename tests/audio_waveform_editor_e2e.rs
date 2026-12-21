//! End-to-end tests for the audio waveform editor.
//!
//! These drive the compiled `disc-library` binary over the CLI and the
//! `--serve` RPC against real audio files on disk, in an isolated
//! `DISC_LIBRARY_DATA` directory, verify container internals natively, and
//! decode-verify every exported format with external `ffprobe` and
//! `ffmpeg -v error -xerror -i <out> -f null -`.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const RATE: u32 = 48_000;

/// Isolated temporary directory cleaned up automatically on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "disc-library-audio-waveform-e2e-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// Run the CLI and require success, returning the parsed result.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Run the CLI and report whether it succeeded, with both streams.
fn cli_status(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn operation(dir: &Path, input: Value) -> Value {
    cli(dir, &["--audio-waveform", &input.to_string()])
}

/// Verify an exported audio file with external `ffprobe` and strict
/// `ffmpeg -v error -xerror -i <path> -f null -` full decode.
fn verify_with_ffprobe_and_ffmpeg(
    path: &Path,
    expected_format_substr: &str,
    expected_codec: &str,
    expected_sample_rate: u32,
    expected_channels: usize,
    min_duration_seconds: f64,
) -> Value {
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("ffprobe must be installed to verify exported audio");
    let probe_err = String::from_utf8_lossy(&probe.stderr);
    assert!(
        probe.status.success(),
        "ffprobe failed on {}: {probe_err}",
        path.display()
    );
    assert!(
        probe_err.trim().is_empty(),
        "ffprobe emitted errors on {}: {probe_err}",
        path.display()
    );
    let info: Value = serde_json::from_slice(&probe.stdout)
        .unwrap_or_else(|e| panic!("invalid ffprobe JSON for {}: {e}", path.display()));

    let format_name = info["format"]["format_name"]
        .as_str()
        .unwrap_or_else(|| panic!("ffprobe missing format_name for {}", path.display()));
    assert!(
        format_name.contains(expected_format_substr),
        "{}: expected format containing {expected_format_substr:?}, got {format_name:?}",
        path.display()
    );

    let stream = info["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "audio"))
        .unwrap_or_else(|| panic!("ffprobe found no audio stream in {}", path.display()));
    assert_eq!(
        stream["codec_name"].as_str(),
        Some(expected_codec),
        "{}: unexpected codec in ffprobe stream {stream}",
        path.display()
    );
    let probed_rate: u32 = stream["sample_rate"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    assert_eq!(
        probed_rate,
        expected_sample_rate,
        "{}: unexpected sample_rate in {stream}",
        path.display()
    );
    assert_eq!(
        stream["channels"].as_u64(),
        Some(expected_channels as u64),
        "{}: unexpected channels in {stream}",
        path.display()
    );

    let probed_dur: f64 = stream["duration"]
        .as_str()
        .or_else(|| info["format"]["duration"].as_str())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    assert!(
        probed_dur.is_finite() && probed_dur >= min_duration_seconds,
        "{}: expected duration >= {min_duration_seconds}, got {probed_dur}",
        path.display()
    );

    let decode = Command::new("ffmpeg")
        .args(["-v", "error", "-xerror", "-i"])
        .arg(path)
        .args(["-f", "null", "-"])
        .output()
        .expect("ffmpeg must be installed to decode-verify exported audio");
    let decode_err = String::from_utf8_lossy(&decode.stderr);
    assert!(
        decode.status.success(),
        "ffmpeg -v error -xerror failed on {}: {decode_err}",
        path.display()
    );
    assert!(
        decode_err.trim().is_empty(),
        "ffmpeg decode emitted errors on {}: {decode_err}",
        path.display()
    );
    info
}

// ---------------------------------------------------------------------------
// Fixtures: real audio bytes written to real files.
// ---------------------------------------------------------------------------

/// A tone of the given frequency, amplitude and length, quantised to 16 bit.
fn tone(freq: f64, frames: usize, amplitude: f32) -> Vec<i16> {
    tone_at_rate(freq, frames, amplitude, RATE)
}

fn tone_at_rate(freq: f64, frames: usize, amplitude: f32, rate: u32) -> Vec<i16> {
    (0..frames)
        .map(|index| {
            let angle = 2.0 * std::f64::consts::PI * freq * index as f64 / rate as f64;
            let sample = (angle.sin() * f64::from(amplitude)) as f32;
            (sample * 32767.0).round() as i16
        })
        .collect()
}

fn silence(frames: usize) -> Vec<i16> {
    vec![0i16; frames]
}

/// Five seconds: silence, loud 440 Hz, silence, quiet 880 Hz, silence, loud
/// 660 Hz, silence. Half a second of silence each side, one second of tone.
fn voice_samples() -> Vec<i16> {
    let mut out = Vec::with_capacity(240_000);
    out.extend(silence(24_000));
    out.extend(tone(440.0, 48_000, 0.8));
    out.extend(silence(24_000));
    out.extend(tone(880.0, 48_000, 0.003));
    out.extend(silence(24_000));
    out.extend(tone(660.0, 48_000, 0.8));
    out.extend(silence(24_000));
    assert_eq!(out.len(), 240_000);
    out
}

/// Ten seconds of a single 500 Hz tone at half scale.
fn tone_samples() -> Vec<i16> {
    tone(500.0, 480_000, 0.5)
}

/// Write sixteen bit interleaved PCM wave bytes for any sample rate & channel count.
fn write_wav16_pcm(path: &Path, samples: &[i16], channels: u16, sample_rate: u32) {
    let bytes = samples.len() * 2;
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let mut data = Vec::with_capacity(bytes + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&((bytes + 36) as u32).to_le_bytes());
    data.extend_from_slice(b"WAVE");
    data.extend_from_slice(b"fmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&channels.to_le_bytes());
    data.extend_from_slice(&sample_rate.to_le_bytes());
    data.extend_from_slice(&byte_rate.to_le_bytes());
    data.extend_from_slice(&block_align.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&(bytes as u32).to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).unwrap();
}

/// Write sixteen bit monaural 48 kHz PCM wave bytes.
fn write_wav16(path: &Path, samples: &[i16]) {
    write_wav16_pcm(path, samples, 1, RATE);
}

/// Multi-channel interleaved sine tones at a given sample rate.
fn multichannel_tone(channels: usize, sample_rate: u32, frames: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        for ch in 0..channels {
            let freq = 330.0 + (ch as f64) * 110.0;
            let angle = 2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate as f64;
            out.push(((angle.sin() * 0.45) * 32767.0).round() as i16);
        }
    }
    out
}

/// Generate a genuine MPEG-1 Layer III (.mp3) fixture via ffmpeg (test setup only).
fn write_real_mp3_fixture(path: &Path, duration_secs: u32) {
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency=440:sample_rate=44100:duration={duration_secs}"),
            "-ac",
            "2",
            "-b:a",
            "128k",
            "-write_xing",
            "0",
            "-id3v2_version",
            "0",
        ])
        .arg(path)
        .output()
        .expect("ffmpeg must be installed to generate MP3 test fixture");
    assert!(
        out.status.success(),
        "failed to generate MP3 fixture: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Four hundred MPEG-1 layer III frame headers (44.1 kHz, 128 kbps, stereo, 417 bytes).
fn mpeg_frames(count: usize) -> Vec<u8> {
    let header: u32 = 0xFFE0_0000
        | (0b11 << 19) // MPEG-1
        | (0b01 << 17) // layer III
        | (1 << 16) // no CRC
        | (9 << 12) // 128 kbit per second
        | (0 << 10) // 44.1 kHz
        | (0 << 6); // stereo
    let mut out = Vec::with_capacity(count * 417);
    for index in 0..count {
        out.extend_from_slice(&header.to_be_bytes());
        for byte in 0..413 {
            out.push(((index * 7 + byte) % 251) as u8);
        }
    }
    out
}

/// The bytes a written wave holds: each sample as a little endian float.
fn f32_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for sample in samples {
        out.extend_from_slice(&((*sample as f32) / 32768.0).to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Reading the outputs back natively.
// ---------------------------------------------------------------------------

struct WavFile {
    code: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    data: Vec<u8>,
}

fn read_wav_out(path: &Path) -> WavFile {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF", "{} is not a wave file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE", "{} holds no wave", path.display());
    let mut at = 12;
    let mut header: Option<(u16, u16, u32, u16)> = None;
    let mut data: Vec<u8> = Vec::new();
    while at + 8 <= bytes.len() {
        let kind = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..at + 8 + size];
        match kind {
            b"fmt " => {
                assert!(size >= 16);
                header = Some((
                    u16::from_le_bytes(body[0..2].try_into().unwrap()),
                    u16::from_le_bytes(body[2..4].try_into().unwrap()),
                    u32::from_le_bytes(body[4..8].try_into().unwrap()),
                    u16::from_le_bytes(body[14..16].try_into().unwrap()),
                ));
            }
            b"data" => data = body.to_vec(),
            _ => {}
        }
        at += 8 + size + (size % 2);
    }
    let (code, channels, rate, bits) = header.expect("the wave holds no format");
    WavFile {
        code,
        channels,
        rate,
        bits,
        data,
    }
}

fn child_box<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        assert!(size >= 8 && at + size <= bytes.len(), "a box at {at} is malformed");
        if &bytes[at + 4..at + 8] == kind {
            return Some(&bytes[at + 8..at + size]);
        }
        at += size;
    }
    None
}

fn child_box_size(bytes: &[u8], kind: &[u8; 4]) -> Option<usize> {
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        assert!(size >= 8 && at + size <= bytes.len(), "a box at {at} is malformed");
        if &bytes[at + 4..at + 8] == kind {
            return Some(size);
        }
        at += size;
    }
    None
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(bytes[at..at + 2].try_into().unwrap())
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

#[test]
fn analyze_measures_a_real_decoded_file() {
    let dir = ScratchDir::new("analyze");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let result = operation(dir.path(), json!({"action": "analyze", "source": source}));
    assert_eq!(result["operation"], "audio_waveform");
    assert_eq!(result["action"], "analyze");
    assert_eq!(result["carrier"], "decoded");
    assert_eq!(result["sample_format"], "Float32");
    assert_eq!(result["sample_rate"], RATE);
    assert_eq!(result["channels"], 1);
    assert_eq!(result["frames"], 240_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 5.0).abs() < 1e-6);

    let measurement = &result["measurement"];
    for key in [
        "integrated_lufs",
        "max_momentary_lufs",
        "max_short_term_lufs",
        "true_peak_dbfs",
        "sample_peak_dbfs",
        "rms_dbfs",
    ] {
        let value = measurement[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key} is absent"));
        assert!(value.is_finite(), "{key} is not finite");
    }
    let peak = measurement["sample_peak_dbfs"].as_f64().unwrap();
    assert!(peak > -2.5 && peak < -1.5, "the peak reads {peak} dB");
}

#[test]
fn analyze_reports_the_frame_structure_of_mpeg_audio() {
    let dir = ScratchDir::new("analyze-mpeg");
    let source = dir.join("tone.mp3");
    fs::write(&source, mpeg_frames(400)).unwrap();

    let result = operation(dir.path(), json!({"action": "analyze", "source": source}));
    assert_eq!(result["carrier"], "mpeg_audio");
    assert_eq!(result["sample_rate"], 44_100);
    assert_eq!(result["channels"], 2);
    assert_eq!(result["mp3_frames"], 400);
    assert_eq!(result["frames"], 400 * 1152);
    assert_eq!(result["bytes"], 400 * 417);
    assert!((result["duration_seconds"].as_f64().unwrap() - 10.448_979_6).abs() < 1e-3);
    assert!(result.get("sample_format").is_none());
    assert!(result.get("measurement").is_none());
}

#[test]
fn regions_find_the_sound_and_the_silence() {
    let dir = ScratchDir::new("regions");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let result = operation(dir.path(), json!({"action": "regions", "source": source}));
    assert_eq!(result["settings"]["silence_threshold_db"], -40.0);
    assert_eq!(result["settings"]["min_silence_ms"], 120.0);
    assert_eq!(result["settings"]["keep_padding_ms"], 25.0);

    let sound = result["sound_regions"].as_array().unwrap();
    assert_eq!(sound.len(), 2, "the sound regions are {sound:?}");
    for region in sound {
        let duration = region["duration_seconds"].as_f64().unwrap();
        assert!((duration - 1.0).abs() < 5e-3, "a sound region holds {duration} s");
    }

    let kept = result["kept_regions"].as_array().unwrap();
    assert_eq!(kept.len(), 8, "the kept regions are {kept:?}");
    let kept_frames: u64 = kept
        .iter()
        .map(|part| (part["duration_seconds"].as_f64().unwrap() * RATE as f64).round() as u64)
        .sum();
    assert!(
        (kept_frames as f64 / RATE as f64 - 2.15).abs() < 5e-3,
        "the kept sound holds {kept_frames} frames"
    );
    assert_eq!(kept[0]["start_seconds"].as_f64().unwrap(), 0.0);
    assert!((kept[kept.len() - 1]["end_seconds"].as_f64().unwrap() - 5.0).abs() < 5e-3);
}

#[test]
fn the_threshold_setting_changes_what_counts_as_sound() {
    let dir = ScratchDir::new("threshold");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let rejected = cli_status(
        dir.path(),
        &["--settings-set", "audio_waveform.silence_threshold_db=5"],
    );
    assert!(!rejected.0);
    assert!(
        rejected.2.contains("the level must not be above full scale"),
        "the rejection reads {:?}",
        rejected.2
    );

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.silence_threshold_db=-60"],
    );
    let held = cli(
        dir.path(),
        &["--settings-get", "audio_waveform.silence_threshold_db"],
    );
    assert_eq!(held["value"].as_f64().unwrap(), -60.0);

    let result = operation(dir.path(), json!({"action": "regions", "source": source}));
    assert_eq!(result["settings"]["silence_threshold_db"], -60.0);
    let sound = result["sound_regions"].as_array().unwrap();
    assert!(sound.len() > 100, "only {} sound regions were found", sound.len());
    let in_the_middle = sound
        .iter()
        .filter(|part| {
            part["start_seconds"].as_f64().unwrap() < 3.0
                && part["end_seconds"].as_f64().unwrap() > 2.0
        })
        .count();
    assert!(in_the_middle > 0, "no sound was found in the quiet tone");
    let loud_tones = sound
        .iter()
        .filter(|part| part["duration_seconds"].as_f64().unwrap() > 0.9)
        .count();
    assert_eq!(loud_tones, 2, "the loud tones are no longer single regions");

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.silence_threshold_db=0"],
    );
    let silent = operation(dir.path(), json!({"action": "regions", "source": source}));
    assert_eq!(silent["sound_regions"].as_array().unwrap().len(), 0);
}

#[test]
fn the_min_silence_setting_changes_what_gets_trimmed() {
    let dir = ScratchDir::new("min-silence");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let rejected = cli_status(
        dir.path(),
        &["--settings-set", "audio_waveform.min_silence_ms=-1"],
    );
    assert!(!rejected.0);
    assert!(
        rejected.2.contains("the value must not be below zero"),
        "the rejection reads {:?}",
        rejected.2
    );

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.min_silence_ms=3000"],
    );
    let regions = operation(dir.path(), json!({"action": "regions", "source": source}));
    assert_eq!(regions["settings"]["min_silence_ms"], 3000.0);
    let kept = regions["kept_regions"].as_array().unwrap();
    assert_eq!(kept.len(), 5, "the kept regions are {kept:?}");
    let kept_seconds: f64 = kept
        .iter()
        .map(|part| part["duration_seconds"].as_f64().unwrap())
        .sum();
    assert!(
        (kept_seconds - 5.0).abs() < 5e-3,
        "the kept sound holds {kept_seconds} s"
    );

    let output = dir.join("kept.wav");
    let result = operation(
        dir.path(),
        json!({"action": "trim_silence", "source": source, "output": output}),
    );
    assert_eq!(result["removed_frames"], 0);
    assert_eq!(result["removed_seconds"], 0.0);
    assert_eq!(result["frames"], 240_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 5.0).abs() < 1e-6);

    let written = read_wav_out(&output);
    assert_eq!(written.code, 3);
    assert_eq!(written.channels, 1);
    assert_eq!(written.rate, RATE);
    assert_eq!(written.bits, 32);
    assert_eq!(written.data, f32_bytes(&voice_samples()));
    verify_with_ffprobe_and_ffmpeg(&output, "wav", "pcm_f32le", RATE, 1, 4.99);
}

#[test]
fn trim_silence_writes_exactly_the_kept_sound() {
    let dir = ScratchDir::new("trim");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);
    let output = dir.join("trimmed.wav");

    let result = operation(
        dir.path(),
        json!({"action": "trim_silence", "source": source, "output": output}),
    );
    assert_eq!(result["removed_frames"], 136_798);
    assert!((result["removed_seconds"].as_f64().unwrap() - 2.849_958_3).abs() < 1e-4);
    assert_eq!(result["frames"], 103_202);
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.150_041_7).abs() < 1e-4);
    assert_eq!(result["codec"], "pcm-float32");
    assert_eq!(result["sample_rate"], RATE);
    assert_eq!(result["channels"], 1);

    let written = read_wav_out(&output);
    assert_eq!(written.code, 3);
    assert_eq!(written.channels, 1);
    assert_eq!(written.rate, RATE);
    assert_eq!(written.bits, 32);
    assert_eq!(written.data.len(), 103_202 * 4);

    let kept: &[(usize, usize)] = &[
        (0, 1_200),
        (22_800, 24_000),
        (24_000, 72_001),
        (72_001, 73_201),
        (166_800, 168_000),
        (168_000, 216_001),
        (216_001, 217_201),
        (238_800, 240_000),
    ];
    let expected: Vec<i16> = kept
        .iter()
        .flat_map(|(start, end)| samples[*start..*end].iter().copied())
        .collect();
    assert_eq!(expected.len(), 103_202);
    assert_eq!(written.data, f32_bytes(&expected));
    verify_with_ffprobe_and_ffmpeg(&output, "wav", "pcm_f32le", RATE, 1, 2.14);
}

#[test]
fn cut_takes_a_real_span_of_time() {
    let dir = ScratchDir::new("cut");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);
    let output = dir.join("cut.wav");

    let result = operation(
        dir.path(),
        json!({
            "action": "cut",
            "source": source,
            "output": output,
            "start_seconds": 1.0,
            "end_seconds": 2.0,
        }),
    );
    assert_eq!(result["start_seconds"], 1.0);
    assert_eq!(result["end_seconds"], 2.0);
    assert_eq!(result["frames"], 48_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    assert_eq!(result["codec"], "pcm-float32");

    let written = read_wav_out(&output);
    assert_eq!(written.code, 3);
    assert_eq!(written.data.len(), 48_000 * 4);
    assert_eq!(written.data, f32_bytes(&samples[48_000..96_000]));
    verify_with_ffprobe_and_ffmpeg(&output, "wav", "pcm_f32le", RATE, 1, 0.99);
}

#[test]
fn ringtone_cuts_the_window_the_settings_ask_for() {
    let dir = ScratchDir::new("ringtone");
    let source = dir.join("tone.wav");
    let samples = tone_samples();
    write_wav16(&source, &samples);

    let whole = dir.join("whole.wav");
    let result = operation(
        dir.path(),
        json!({"action": "ringtone", "source": source, "output": whole}),
    );
    assert_eq!(result["frames"], 480_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(result["window"]["start_seconds"], 0.0);
    assert!((result["window"]["duration_seconds"].as_f64().unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(read_wav_out(&whole).data, f32_bytes(&samples));
    verify_with_ffprobe_and_ffmpeg(&whole, "wav", "pcm_f32le", RATE, 1, 9.99);

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.ringtone_seconds=2"],
    );
    let short = dir.join("short.wav");
    let result = operation(
        dir.path(),
        json!({"action": "ringtone", "source": source, "output": short}),
    );
    assert_eq!(result["frames"], 96_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    let start = result["window"]["start_seconds"].as_f64().unwrap();
    let start_frame = (start * RATE as f64).round() as usize;
    assert!(start_frame + 96_000 <= samples.len());
    assert_eq!(
        read_wav_out(&short).data,
        f32_bytes(&samples[start_frame..start_frame + 96_000])
    );
    verify_with_ffprobe_and_ffmpeg(&short, "wav", "pcm_f32le", RATE, 1, 1.99);
}

/// Export writes a real MP4/M4A holding a real AAC-LC track that passes both
/// native box inspection (`ftyp`/`moov`/`trak`/`mdia`/`minf`/`dinf`/`dref`/`url `/`stbl`/`mp4a`/`esds`/`mdat`)
/// AND external `ffprobe` + `ffmpeg -v error -xerror`.
#[test]
fn export_writes_a_real_m4a_with_aac_sound() {
    let dir = ScratchDir::new("export-m4a");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let output = dir.join("voice.m4a");

    let result = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": output,
            "output_format": "m4a",
        }),
    );
    assert_eq!(result["container"], "m4a");
    assert_eq!(result["codec"], "aac-lc");
    let frames = result["frames"].as_u64().unwrap();
    assert!(frames >= 234 * 1024, "the track holds {frames} frames");
    let duration = result["duration_seconds"].as_f64().unwrap();
    assert!((duration - frames as f64 / RATE as f64).abs() < 1e-6);

    let bytes = fs::read(&output).unwrap();
    let ftyp = child_box(&bytes, b"ftyp").expect("the file holds no ftyp");
    assert_eq!(&ftyp[0..4], b"M4A ");
    let moov_size = child_box_size(&bytes, b"moov").unwrap();
    let mdat = child_box(&bytes, b"mdat").expect("the file holds no mdat");
    assert!(!mdat.is_empty());

    let trak = child_box(child_box(&bytes, b"moov").unwrap(), b"trak").expect("no track");
    let mdia = child_box(trak, b"mdia").unwrap();
    let handler = child_box(mdia, b"hdlr").expect("the media holds no handler");
    assert_eq!(&handler[8..12], b"soun");
    let minf = child_box(mdia, b"minf").unwrap();
    let dinf = child_box(minf, b"dinf").expect("minf must wrap dref inside dinf");
    let dref = child_box(dinf, b"dref").expect("dinf must contain dref");
    assert_eq!(u32_at(dref, 0), 0, "dref version/flags");
    assert_eq!(u32_at(dref, 4), 1, "dref entry_count");
    let url = child_box(&dref[8..], b"url ").expect("dref must contain url box directly");
    assert_eq!(u32_at(url, 0), 1, "url self-contained flag");

    let stbl = child_box(minf, b"stbl").expect("the media holds no sample table");
    let stsd = child_box(stbl, b"stsd").unwrap();
    assert_eq!(u32_at(stsd, 4), 1);
    let entry = &stsd[8..];
    assert_eq!(u32_at(entry, 0) as usize, entry.len());
    assert_eq!(&entry[4..8], b"mp4a");
    let entry_body = &entry[8..];
    assert_eq!(u16_at(entry_body, 16), 1, "the track is not monaural");
    assert_eq!(u16_at(entry_body, 18), 16);
    assert_eq!(u32_at(entry_body, 24) >> 16, RATE);
    let esds = &entry_body[28..];
    assert_eq!(&esds[4..8], b"esds");
    assert!(
        esds.windows(2).any(|pair| pair == [0x11, 0x88]),
        "the esds holds no AAC configuration"
    );

    let stsz = child_box(stbl, b"stsz").unwrap();
    let count = u32_at(stsz, 8) as usize;
    assert_eq!(count as u64 * 1024, frames);
    let sizes: u64 = stsz[12..12 + 4 * count]
        .chunks_exact(4)
        .map(|size| u32_at(size, 0) as u64)
        .sum();
    assert_eq!(sizes, mdat.len() as u64);

    let stco = child_box(stbl, b"stco").unwrap();
    let mdat_offset = (child_box_size(&bytes, b"ftyp").unwrap() + moov_size + 8) as u32;
    assert_eq!(u32_at(stco, 8), mdat_offset);

    // External oracle verification: ffprobe + strict ffmpeg full decode.
    verify_with_ffprobe_and_ffmpeg(&output, "mp4", "aac", RATE, 1, 4.9);
}

/// AAC-LC M4A export works across stereo, 5.1, 44.1 kHz, 32 kHz, and 96 kHz,
/// and every output passes external ffprobe + ffmpeg -v error -xerror.
#[test]
fn export_m4a_aac_across_rates_and_channels_passes_ffprobe_and_ffmpeg() {
    let dir = ScratchDir::new("export-m4a-matrix");
    for (label, rate, channels) in [
        ("stereo-44k1", 44_100u32, 2usize),
        ("mono-32k", 32_000u32, 1usize),
        ("surround-48k", 48_000u32, 6usize),
        ("stereo-96k", 96_000u32, 2usize),
    ] {
        let src = dir.join(&format!("{label}.wav"));
        let out = dir.join(&format!("{label}.m4a"));
        let frames = (rate as usize) * 2;
        let pcm = multichannel_tone(channels, rate, frames);
        write_wav16_pcm(&src, &pcm, channels as u16, rate);

        let result = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": src,
                "output": out,
                "output_format": "m4a",
            }),
        );
        assert_eq!(result["codec"], "aac-lc", "{label}: {result}");
        verify_with_ffprobe_and_ffmpeg(&out, "mp4", "aac", rate, channels, 1.9);
    }
}

/// Extended channel counts (4ch) and sample rates outside AAC (192 kHz) encode
/// as lossless ALAC in M4A and pass external ffprobe + ffmpeg -v error -xerror.
#[test]
fn export_m4a_alac_for_extended_channels_and_rates_passes_ffprobe_and_ffmpeg() {
    let dir = ScratchDir::new("export-m4a-alac");
    for (label, rate, channels) in [
        ("quad-48k", 48_000u32, 4usize),
        ("stereo-192k", 192_000u32, 2usize),
    ] {
        let src = dir.join(&format!("{label}.wav"));
        let out = dir.join(&format!("{label}.m4a"));
        let frames = rate as usize;
        let pcm = multichannel_tone(channels, rate, frames);
        write_wav16_pcm(&src, &pcm, channels as u16, rate);

        let result = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": src,
                "output": out,
                "output_format": "m4a",
            }),
        );
        assert_eq!(result["codec"], "alac", "{label}: {result}");
        verify_with_ffprobe_and_ffmpeg(&out, "mp4", "alac", rate, channels, 0.95);
    }
}

/// M4R ringtone export writes a genuine ISO BMFF AAC-LC container verified by
/// ffprobe and ffmpeg -v error -xerror.
#[test]
fn export_and_ringtone_m4r_passes_ffprobe_and_ffmpeg() {
    let dir = ScratchDir::new("export-m4r");
    let source = dir.join("tone.wav");
    write_wav16(&source, &tone_samples());

    let ring = dir.join("ring.m4r");
    let res = operation(
        dir.path(),
        json!({
            "action": "ringtone",
            "source": source,
            "output": ring,
            "ringtone_seconds": 3.0,
            "output_format": "m4r",
        }),
    );
    assert_eq!(res["container"], "m4r");
    assert_eq!(res["codec"], "aac-lc");
    verify_with_ffprobe_and_ffmpeg(&ring, "mp4", "aac", RATE, 1, 2.9);

    let full = dir.join("full.m4r");
    let res2 = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": source,
            "output": full,
            "output_format": "m4r",
        }),
    );
    assert_eq!(res2["container"], "m4r");
    assert_eq!(res2["codec"], "aac-lc");
    verify_with_ffprobe_and_ffmpeg(&full, "mp4", "aac", RATE, 1, 9.9);
}

/// FLAC and Ogg FLAC exports write genuine RFC 9639 / RFC 3533 streams verified
/// by external ffprobe and strict ffmpeg -v error -xerror full decoding.
#[test]
fn export_flac_and_ogg_pass_ffprobe_and_ffmpeg() {
    let dir = ScratchDir::new("export-flac-ogg");
    let mono_src = dir.join("voice.wav");
    write_wav16(&mono_src, &voice_samples());

    let stereo_src = dir.join("stereo.wav");
    let stereo_pcm = multichannel_tone(2, 44_100, 44_100 * 2);
    write_wav16_pcm(&stereo_src, &stereo_pcm, 2, 44_100);

    let mono_flac = dir.join("voice.flac");
    let flac_res = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": mono_src,
            "output": mono_flac,
            "output_format": "flac",
        }),
    );
    assert_eq!(flac_res["container"], "flac");
    assert_eq!(flac_res["codec"], "flac");
    assert_eq!(&fs::read(&mono_flac).unwrap()[..4], b"fLaC");
    verify_with_ffprobe_and_ffmpeg(&mono_flac, "flac", "flac", RATE, 1, 4.99);

    let stereo_flac = dir.join("stereo.flac");
    let flac_res2 = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": stereo_src,
            "output": stereo_flac,
            "output_format": "flac",
        }),
    );
    assert_eq!(flac_res2["codec"], "flac");
    verify_with_ffprobe_and_ffmpeg(&stereo_flac, "flac", "flac", 44_100, 2, 1.99);

    let mono_ogg = dir.join("voice.ogg");
    let ogg_res = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": mono_src,
            "output": mono_ogg,
            "output_format": "ogg",
        }),
    );
    assert_eq!(ogg_res["container"], "ogg");
    assert_eq!(ogg_res["codec"], "ogg-flac");
    assert_eq!(&fs::read(&mono_ogg).unwrap()[..4], b"OggS");
    verify_with_ffprobe_and_ffmpeg(&mono_ogg, "ogg", "flac", RATE, 1, 4.99);

    let stereo_ogg = dir.join("stereo.ogg");
    let ogg_res2 = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": stereo_src,
            "output": stereo_ogg,
            "output_format": "ogg",
        }),
    );
    assert_eq!(ogg_res2["codec"], "ogg-flac");
    verify_with_ffprobe_and_ffmpeg(&stereo_ogg, "ogg", "flac", 44_100, 2, 1.99);
}

#[test]
fn the_folder_and_format_settings_move_and_choose_the_output() {
    let dir = ScratchDir::new("folder");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let folder = dir.join("made");

    cli(
        dir.path(),
        &[
            "--settings-set",
            &format!("audio_waveform.output_folder={}", folder.display()),
        ],
    );
    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.output_format=m4a"],
    );

    let mismatched = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "export", "source": source, "output": dir.join("bad.wav")})
                .to_string(),
        ],
    );
    assert!(!mismatched.0);
    assert!(
        mismatched.2.contains("must name a m4a file"),
        "the rejection reads {:?}",
        mismatched.2
    );
    assert!(!dir.join("bad.wav").exists());

    let output = dir.join("voice.m4a");
    let result = operation(
        dir.path(),
        json!({"action": "export", "source": source, "output": output}),
    );
    assert_eq!(result["codec"], "aac-lc");
    let moved = folder.join("voice.m4a");
    assert!(moved.exists(), "the file was not moved into the folder");
    assert!(!output.exists(), "the file was left beside the source");
    verify_with_ffprobe_and_ffmpeg(&moved, "mp4", "aac", RATE, 1, 4.9);
}

/// Real ffmpeg-encoded MP3 is cut, ringtoned, and exported frame-for-frame,
/// and every output passes ffprobe and ffmpeg -v error -xerror.
#[test]
fn mpeg_audio_is_cut_frame_for_frame_and_verified_by_ffmpeg() {
    let dir = ScratchDir::new("mpeg");
    let source = dir.join("tone.mp3");
    write_real_mp3_fixture(&source, 6);
    let bytes = fs::read(&source).unwrap();

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.output_format=mp3"],
    );
    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.ringtone_seconds=2"],
    );

    // Regions and trim need decoded samples, which MPEG Layer III does not hold.
    let regions = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "regions", "source": source}).to_string(),
        ],
    );
    assert!(!regions.0);
    assert!(
        regions.2.contains("holds no decoded samples"),
        "the rejection reads {:?}",
        regions.2
    );

    let cut = dir.join("cut.mp3");
    let result = operation(
        dir.path(),
        json!({
            "action": "cut",
            "source": source,
            "output": cut,
            "start_seconds": 1.0,
            "end_seconds": 3.0,
        }),
    );
    assert_eq!(result["container"], "mp3");
    assert_eq!(result["codec"], "mpeg_audio");
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 0.06);
    verify_with_ffprobe_and_ffmpeg(&cut, "mp3", "mp3", 44_100, 2, 1.95);

    let ring = dir.join("ring.mp3");
    let ring_res = operation(
        dir.path(),
        json!({"action": "ringtone", "source": source, "output": ring}),
    );
    assert!((ring_res["window"]["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 0.06);
    verify_with_ffprobe_and_ffmpeg(&ring, "mp3", "mp3", 44_100, 2, 1.95);

    let whole = dir.join("whole.mp3");
    operation(
        dir.path(),
        json!({"action": "export", "source": source, "output": whole}),
    );
    assert_eq!(fs::read(&whole).unwrap(), bytes);
    verify_with_ffprobe_and_ffmpeg(&whole, "mp3", "mp3", 44_100, 2, 5.9);

    // Exporting an MPEG source under any non-mp3 format is strictly refused.
    for (fmt, ext) in [
        ("wav", "wav"),
        ("m4a", "m4a"),
        ("m4r", "m4r"),
        ("flac", "flac"),
        ("ogg", "ogg"),
    ] {
        let bad = dir.join(&format!("refused.{ext}"));
        let refused = cli_status(
            dir.path(),
            &[
                "--audio-waveform",
                &json!({
                    "action": "export",
                    "source": source,
                    "output": bad,
                    "output_format": fmt,
                })
                .to_string(),
            ],
        );
        assert!(!refused.0, "MP3 -> {fmt} must be refused");
        assert!(refused.2.contains("must be mp3"), "{:?}", refused.2);
        assert!(!bad.exists(), "refused output {} must not exist", bad.display());
    }
}

/// Strict R5 anti-spoofing: NEVER write bytes of one container under another
/// extension, and honestly refuse unsupported or unencoded output formats.
#[test]
fn anti_spoofing_refuses_mismatched_extensions_and_unencoded_formats() {
    let dir = ScratchDir::new("anti-spoof");
    let wav = dir.join("voice.wav");
    write_wav16(&wav, &voice_samples());

    // Decoded WAV -> MP3 must be honestly refused (no WAV bytes under .mp3!).
    let spoof_mp3 = dir.join("spoof.mp3");
    let res = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "export",
                "source": wav,
                "output": spoof_mp3,
                "output_format": "mp3",
            })
            .to_string(),
        ],
    );
    assert!(!res.0, "WAV -> mp3 must be refused");
    assert!(!spoof_mp3.exists());

    // Extension mismatches for every format must be refused with no file created.
    for (fmt, wrong_ext) in [
        ("wav", "flac"),
        ("wav", "ogg"),
        ("wav", "m4a"),
        ("wav", "m4r"),
        ("wav", "mp3"),
        ("m4a", "wav"),
        ("m4a", "flac"),
        ("m4a", "ogg"),
        ("m4a", "mp3"),
        ("m4r", "m4a"),
        ("m4r", "wav"),
        ("flac", "wav"),
        ("flac", "ogg"),
        ("flac", "m4a"),
        ("ogg", "wav"),
        ("ogg", "flac"),
        ("ogg", "m4a"),
    ] {
        let bad_out = dir.join(&format!("mismatch_{fmt}.{wrong_ext}"));
        let status = cli_status(
            dir.path(),
            &[
                "--audio-waveform",
                &json!({
                    "action": "export",
                    "source": wav,
                    "output": bad_out,
                    "output_format": fmt,
                })
                .to_string(),
            ],
        );
        assert!(!status.0, "{fmt} -> .{wrong_ext} must be refused");
        assert!(!bad_out.exists(), "{} must not be written", bad_out.display());
    }

    // Unsupported formats must be refused with no file created.
    for unknown in ["opus", "wma", "aiff"] {
        let bad_out = dir.join(&format!("unsupported.{unknown}"));
        let status = cli_status(
            dir.path(),
            &[
                "--audio-waveform",
                &json!({
                    "action": "export",
                    "source": wav,
                    "output": bad_out,
                    "output_format": unknown,
                })
                .to_string(),
            ],
        );
        assert!(!status.0, "unsupported format {unknown} must be refused");
        assert!(!bad_out.exists());
    }

    // All-silence trim_silence must refuse cleanly without writing an empty file.
    let quiet = dir.join("quiet.wav");
    write_wav16(&quiet, &silence(48_000));
    let empty_out = dir.join("empty_trimmed.wav");
    let empty_res = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "trim_silence",
                "source": quiet,
                "output": empty_out,
                "min_silence_ms": 100,
                "keep_padding_ms": 0,
            })
            .to_string(),
        ],
    );
    assert!(!empty_res.0, "empty trim output must be refused");
    assert!(!empty_out.exists());
}

/// The serve endpoint runs the same operation over MCP RPC, verifies exported
/// files with ffprobe/ffmpeg, and isolates scoped failures cleanly.
#[test]
fn the_serve_endpoint_runs_the_same_operation() {
    let dir = ScratchDir::new("serve");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);

    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr = format!("127.0.0.1:{port}");
    let mut server = Server(
        process(dir.path())
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    let rpc = |method: &str, params: Value| {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        reply["result"].clone()
    };

    let tools = rpc("tools/list", json!({}));
    let declared = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "audio_waveform");
    assert!(declared, "the operation is not declared over RPC");

    let source_text = source.to_str().unwrap();
    let analyzed = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({"action": "analyze", "source": source_text}).to_string()}}),
    );
    assert_eq!(analyzed["isError"], false);
    assert_eq!(analyzed["structuredContent"]["carrier"], "decoded");
    assert_eq!(analyzed["structuredContent"]["frames"], 240_000);

    let output = dir.join("served.wav");
    let cut = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "cut",
            "source": source_text,
            "output": output,
            "start_seconds": 0.5,
            "end_seconds": 1.5,
        }).to_string()}}),
    );
    assert_eq!(cut["isError"], false);
    assert_eq!(cut["structuredContent"]["frames"], 48_000);
    assert_eq!(
        read_wav_out(&output).data,
        f32_bytes(&samples[24_000..72_000])
    );
    verify_with_ffprobe_and_ffmpeg(&output, "wav", "pcm_f32le", RATE, 1, 0.99);

    // Scoped failure: missing source and format mismatch must fail locally
    // without breaking subsequent valid calls on the same server.
    let missing = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({"action": "analyze", "source": dir.join("absent.wav").to_str().unwrap()}).to_string()}}),
    );
    assert_eq!(missing["isError"], true);

    let bad_fmt = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "export",
            "source": source_text,
            "output": dir.join("spoof.mp3"),
            "output_format": "mp3",
        }).to_string()}}),
    );
    assert_eq!(bad_fmt["isError"], true);

    // Subsequent valid exports over the same server still work cleanly.
    let served_m4a = dir.join("served.m4a");
    let m4a_rpc = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "export",
            "source": source_text,
            "output": served_m4a,
            "output_format": "m4a",
        }).to_string()}}),
    );
    assert_eq!(m4a_rpc["isError"], false);
    assert_eq!(m4a_rpc["structuredContent"]["codec"], "aac-lc");
    verify_with_ffprobe_and_ffmpeg(&served_m4a, "mp4", "aac", RATE, 1, 4.9);

    let served_flac = dir.join("served.flac");
    let flac_rpc = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "export",
            "source": source_text,
            "output": served_flac,
            "output_format": "flac",
        }).to_string()}}),
    );
    assert_eq!(flac_rpc["isError"], false);
    assert_eq!(flac_rpc["structuredContent"]["codec"], "flac");
    verify_with_ffprobe_and_ffmpeg(&served_flac, "flac", "flac", RATE, 1, 4.99);

    server.0.kill().unwrap();
    let _ = server.0.wait();
}

#[test]
fn the_cli_refuses_bad_requests() {
    let dir = ScratchDir::new("refusals");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let source_text = source.to_str().unwrap();

    let unknown = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "bogus", "source": source_text}).to_string(),
        ],
    );
    assert!(!unknown.0);
    assert!(
        unknown.2.contains("Unknown action bogus"),
        "the rejection reads {:?}",
        unknown.2
    );

    let no_output = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "cut", "source": source_text, "start_seconds": 0.0, "end_seconds": 1.0})
                .to_string(),
        ],
    );
    assert!(!no_output.0);
    assert!(
        no_output.2.contains("Missing output"),
        "the rejection reads {:?}",
        no_output.2
    );

    let no_source = cli_status(
        dir.path(),
        &["--audio-waveform", &json!({"action": "analyze"}).to_string()],
    );
    assert!(!no_source.0);
    assert!(
        no_source.2.contains("Missing source"),
        "the rejection reads {:?}",
        no_source.2
    );

    let same_path = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "cut", "source": source_text, "output": source_text}).to_string(),
        ],
    );
    assert!(!same_path.0);
    assert!(
        same_path.2.contains("distinct from the source"),
        "the rejection reads {:?}",
        same_path.2
    );
}

#[test]
fn operations_widget_declares_audio_waveform_with_valid_canonical_digest() {
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&ops_path).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let controls = doc["controls"].as_object().unwrap();
    assert_eq!(controls.len(), 39, "expected 38 base controls + audio_waveform");
    let wf = controls
        .get("audio_waveform")
        .expect("audio_waveform control declared");
    let fields = wf["fields"].as_array().unwrap();
    assert!(
        fields
            .iter()
            .any(|f| f.as_str() == Some("output_format:choice:wav|mp3|m4a|m4r|flac|ogg")),
        "expected all 6 formats in widget fields: {fields:?}"
    );
    let declared = doc["content_digest"].as_str().unwrap();
    let mut body = doc.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
