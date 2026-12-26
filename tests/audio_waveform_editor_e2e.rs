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
    let bins = result["waveform"].as_array().unwrap();
    assert_eq!(bins.len(), 512);
    assert_eq!(bins[0], json!([0.0, 0.0]));
    assert_eq!(bins.last().unwrap(), &json!([0.0, 0.0]));
    assert!(bins[100][0].as_f64().unwrap() < -0.79);
    assert!(bins[100][1].as_f64().unwrap() > 0.79);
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
fn positional_action_and_mixed_case_tags_preserve_audio_without_development_files() {
    let dir = ScratchDir::new("waveform-cli");
    let wave = dir.join("source.wav");
    let flac = dir.join("track.flac");
    write_wav16(&wave, &voice_samples());
    let request = json!({"source":wave, "output":flac, "output_format":"flac"});
    let run = |action: &str, body: &str| {
        process(dir.path()).current_dir(dir.path())
            .args(["--audio-waveform", action, body]).output().unwrap()
    };
    for bad in [
        r#"{"source":"a","source":"b"}"#,
        r#"{"action":"cut","source":"a"}"#,
        r#"{"source":"a","output":"other.wav"}"#,
    ] {
        let result = run("analyze", bad);
        assert!(!result.status.success());
        assert!(!dir.join("other.wav").exists());
    }
    let export = run("export", &request.to_string());
    assert!(export.status.success(), "{}", String::from_utf8_lossy(&export.stderr));
    let tagged = dir.join("track.FLAC");
    let mut bytes = b"ID3\x04\0\0\0\0\0\0".to_vec();
    bytes.extend(fs::read(&flac).unwrap());
    fs::write(&tagged, &bytes).unwrap();
    let analysis = run("analyze", &json!({"source":tagged}).to_string());
    assert!(analysis.status.success(), "{}", String::from_utf8_lossy(&analysis.stderr));
    let parsed: Value = serde_json::from_slice(&analysis.stdout).unwrap();
    assert_eq!(parsed["frames"], 240_000);
    assert_eq!(parsed["waveform"], operation(dir.path(), json!({"action":"analyze","source":flac}))["waveform"]);
    // The same source must be readable by the shared media path, too.
    let restored = dir.join("restored.wav");
    let output = cli(dir.path(), &["--audio-restoration", &json!({
        "source":tagged, "output":restored
    }).to_string()]);
    assert!(restored.is_file(), "{output}");
}

#[test]
fn waveform_writers_publish_once_and_refuse_unsafe_requests() {
    let dir = ScratchDir::new("publication");
    let source = dir.join("input.wav");
    write_wav16(&source, &voice_samples());
    let output = dir.join("shared.wav");
    let request = json!({"action":"export","source":source,"output":output}).to_string();
    let mut writers: Vec<_> = (0..2).map(|_| process(dir.path())
        .args(["--audio-waveform", &request])
        .stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()).collect();
    let outcomes: Vec<_> = writers.iter_mut().map(|w| w.wait().unwrap().success()).collect();
    assert_eq!(outcomes.iter().filter(|&&ok| ok).count(), 1);
    let measured = operation(dir.path(), json!({"action":"analyze","source":output}));
    assert_eq!(measured["frames"], 240_000);
    assert!(!fs::read_dir(dir.path()).unwrap().flatten().any(|e| e.path().extension().is_some_and(|s| s == "part")));
    let dest = dir.join("bad.m4a");
    for extra in [json!({"aac_bitrate_kbps":u32::MAX}), json!({"output_folder":"out\nput"})] {
        let mut body = json!({"action":"export","source":source,"output":dest,"output_format":"m4a"});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        assert!(!cli_status(dir.path(), &["--audio-waveform", &body.to_string()]).0);
        assert!(!dest.exists());
    }
    #[cfg(unix)]
    {
        let link = dir.join("redirect");
        std::os::unix::fs::symlink(dir.path(), &link).unwrap();
        let body = json!({"action":"export","source":source,"output":link.join("new.wav")});
        assert!(!cli_status(dir.path(), &["--audio-waveform", &body.to_string()]).0);
        assert!(!dir.join("new.wav").exists());
    }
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
    assert_eq!(
        sound.len(),
        3,
        "at -60 dBFS all three 1 s tones should be 3 continuous regions, got {sound:?}"
    );
    for (idx, (expected_start, expected_end)) in
        [(0.5f64, 1.5f64), (2.0, 3.0), (3.5, 4.5)].iter().enumerate()
    {
        let start = sound[idx]["start_seconds"].as_f64().unwrap();
        let end = sound[idx]["end_seconds"].as_f64().unwrap();
        let dur = sound[idx]["duration_seconds"].as_f64().unwrap();
        assert!(
            (start - expected_start).abs() < 5e-3,
            "region {idx} start {start} vs {expected_start}"
        );
        assert!(
            (end - expected_end).abs() < 5e-3,
            "region {idx} end {end} vs {expected_end}"
        );
        assert!(
            (dur - 1.0).abs() < 6e-3,
            "region {idx} duration {dur} vs 1.0"
        );
    }

    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.silence_threshold_db=0"],
    );
    let silent = operation(dir.path(), json!({"action": "regions", "source": source}));
    assert_eq!(silent["sound_regions"].as_array().unwrap().len(), 0);
}

#[test]
fn regions_continuous_six_second_stereo_tone_reports_one_sound_region() {
    let dir = ScratchDir::new("regions-continuous-6s");
    let source = dir.join("continuous_440_880.wav");
    let frames = RATE as usize * 6;
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(RATE);
        let l = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.25 * 32767.0).round() as i16;
        let r = ((2.0 * std::f64::consts::PI * 880.0 * t).sin() * 0.25 * 32767.0).round() as i16;
        pcm.push(l);
        pcm.push(r);
    }
    write_wav16_pcm(&source, &pcm, 2, RATE);

    let result = operation(dir.path(), json!({"action": "regions", "source": source}));
    let sound = result["sound_regions"].as_array().unwrap();
    assert_eq!(
        sound.len(),
        1,
        "continuous 6 s 440/880 Hz stereo tone must be 1 sound region, got {sound:?}"
    );
    assert_eq!(sound[0]["start_seconds"].as_f64().unwrap(), 0.0);
    assert!((sound[0]["end_seconds"].as_f64().unwrap() - 6.0).abs() < 1e-6);
    assert!((sound[0]["duration_seconds"].as_f64().unwrap() - 6.0).abs() < 1e-6);

    let kept = result["kept_regions"].as_array().unwrap();
    assert_eq!(
        kept.len(),
        1,
        "continuous 6 s 440/880 Hz stereo tone must be 1 kept region, got {kept:?}"
    );
    assert!((kept[0]["duration_seconds"].as_f64().unwrap() - 6.0).abs() < 1e-6);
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

    let regions = operation(dir.path(), json!({"action": "regions", "source": source}));
    let kept_spans: Vec<(usize, usize)> = regions["kept_regions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| {
            let s = (part["start_seconds"].as_f64().unwrap() * f64::from(RATE)).round() as usize;
            let e = (part["end_seconds"].as_f64().unwrap() * f64::from(RATE)).round() as usize;
            (s, e)
        })
        .collect();
    assert_eq!(kept_spans.len(), 8, "kept spans: {kept_spans:?}");
    let expected: Vec<i16> = kept_spans
        .iter()
        .flat_map(|(start, end)| samples[*start..*end].iter().copied())
        .collect();
    let expected_frames = expected.len() as u64;
    assert!(
        (expected_frames as f64 / f64::from(RATE) - 2.15).abs() < 2e-3,
        "expected ~2.15 s kept, got {} frames",
        expected_frames
    );

    let result = operation(
        dir.path(),
        json!({"action": "trim_silence", "source": source, "output": output}),
    );
    assert_eq!(result["frames"].as_u64().unwrap(), expected_frames);
    assert_eq!(
        result["removed_frames"].as_u64().unwrap(),
        240_000 - expected_frames
    );
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.15).abs() < 2e-3);
    assert_eq!(result["codec"], "pcm-float32");
    assert_eq!(result["sample_rate"], RATE);
    assert_eq!(result["channels"], 1);

    let written = read_wav_out(&output);
    assert_eq!(written.code, 3);
    assert_eq!(written.channels, 1);
    assert_eq!(written.rate, RATE);
    assert_eq!(written.bits, 32);
    assert_eq!(written.data.len(), expected.len() * 4);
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
fn waveform_overrides_are_scoped_to_the_action_and_explicit_values_win() {
    let dir = ScratchDir::new("overrides");
    let source = dir.join("source.wav");
    let output = dir.join("clip.wav");
    write_wav16(&source, &voice_samples());
    let run = |request: Value| {
        process(dir.path())
            .env("DISC_LIBRARY_AUDIO_WAVEFORM_RINGTONE_SECONDS", "invalid")
            .args(["--audio-waveform", &request.to_string()])
            .output().unwrap()
    };
    let query = run(json!({"action":"analyze", "source":source}));
    assert!(query.status.success(), "{}", String::from_utf8_lossy(&query.stderr));
    let mut request = json!({"action":"ringtone", "source":source, "output":output});
    let rejected = run(request.clone());
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("RINGTONE_SECONDS"));
    assert!(!output.exists());
    request["ringtone_seconds"] = json!(1.0);
    let accepted = run(request);
    assert!(accepted.status.success(), "{}", String::from_utf8_lossy(&accepted.stderr));
    assert_eq!(serde_json::from_slice::<Value>(&accepted.stdout).unwrap()["frames"], RATE);
    assert_eq!(read_wav_out(&output).data.len(), RATE as usize * 4);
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

/// Decoded WAV and M4A sources export genuine pure-Rust MP3 files across
/// MPEG-1/2/2.5 sample rates and mono/stereo layouts, passing ffprobe,
/// ffmpeg -v error -xerror, non-silent RMS verification, zero Lavc/Lavf leaks,
/// and subsequent MP3-to-MP3 frame slicing.
#[test]
fn export_decoded_sources_to_mp3_passes_ffprobe_ffmpeg_and_is_non_silent() {
    let dir = ScratchDir::new("export-decoded-mp3");

    let verify_non_silent_mp3 =
        |path: &Path, expected_rate: u32, expected_ch: usize, min_dur: f64| {
            let bytes = fs::read(path).unwrap();
            assert!(
                !bytes.windows(4).any(|w| w == b"Lavc" || w == b"Lavf"),
                "{} leaked Lavc/Lavf encoder signature",
                path.display()
            );
            verify_with_ffprobe_and_ffmpeg(path, "mp3", "mp3", expected_rate, expected_ch, min_dur);

            let dec = Command::new("ffmpeg")
                .args(["-v", "error", "-xerror", "-i"])
                .arg(path)
                .args(["-f", "f32le", "pipe:1"])
                .output()
                .expect("ffmpeg decode to f32le");
            assert!(
                dec.status.success() && dec.stderr.is_empty(),
                "ffmpeg f32le decode failed on {}: {}",
                path.display(),
                String::from_utf8_lossy(&dec.stderr)
            );
            let pcm: Vec<f32> = dec
                .stdout
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert!(!pcm.is_empty(), "decoded PCM is empty");
            let rms = (pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
                / pcm.len() as f64)
                .sqrt();
            assert!(
                rms > 0.15,
                "{}: decoded MP3 audio is unexpectedly silent/attenuated (RMS={rms})",
                path.display()
            );
        };

    // Matrix across MPEG-1 (48k, 44.1k, 32k), MPEG-2 (24k, 16k), and MPEG-2.5 (8k).
    for (label, rate, channels) in [
        ("stereo-48k", 48_000u32, 2usize),
        ("stereo-44k1", 44_100, 2),
        ("mono-32k", 32_000, 1),
        ("stereo-24k", 24_000, 2),
        ("mono-16k", 16_000, 1),
        ("mono-8k", 8_000, 1),
    ] {
        let src = dir.join(&format!("{label}.wav"));
        let out = dir.join(&format!("{label}.mp3"));
        let pcm = multichannel_tone(channels, rate, rate as usize * 2);
        write_wav16_pcm(&src, &pcm, channels as u16, rate);

        let res = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": src,
                "output": out,
                "output_format": "mp3",
            }),
        );
        assert_eq!(res["container"], "mp3", "{label}: {res}");
        assert_eq!(res["codec"], "mp3", "{label}: {res}");
        assert_eq!(res["sample_rate"], rate);
        assert_eq!(res["channels"], channels);
        verify_non_silent_mp3(&out, rate, channels, 1.95);
    }

    // Decoded WAV -> cut / ringtone / trim_silence directly into MP3, plus
    // round-trip MP3-to-MP3 frame slicing on our own encoded MP3.
    let stereo_wav = dir.join("stereo-48k.wav");
    let cut_mp3 = dir.join("cut_from_wav.mp3");
    let cut_res = operation(
        dir.path(),
        json!({
            "action": "cut",
            "source": stereo_wav,
            "output": cut_mp3,
            "start_seconds": 0.25,
            "end_seconds": 1.5,
            "output_format": "mp3",
        }),
    );
    assert_eq!(cut_res["codec"], "mp3");
    verify_non_silent_mp3(&cut_mp3, 48_000, 2, 1.2);

    let ring_mp3 = dir.join("ring_from_wav.mp3");
    let ring_res = operation(
        dir.path(),
        json!({
            "action": "ringtone",
            "source": stereo_wav,
            "output": ring_mp3,
            "ringtone_seconds": 1.0,
            "output_format": "mp3",
        }),
    );
    assert_eq!(ring_res["codec"], "mp3");
    verify_non_silent_mp3(&ring_mp3, 48_000, 2, 0.95);

    // Export an M4A (AAC-LC) source -> MP3 to verify non-WAV decoded source -> MP3.
    let m4a_src = dir.join("source.m4a");
    operation(
        dir.path(),
        json!({
            "action": "export",
            "source": stereo_wav,
            "output": m4a_src,
            "output_format": "m4a",
        }),
    );
    let m4a_to_mp3 = dir.join("from_m4a.mp3");
    let m4a_mp3_res = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": m4a_src,
            "output": m4a_to_mp3,
            "output_format": "mp3",
        }),
    );
    assert_eq!(m4a_mp3_res["codec"], "mp3");
    verify_non_silent_mp3(&m4a_to_mp3, 48_000, 2, 1.95);

    // Frame-for-frame slice our own owned-encoder MP3 output.
    let resliced = dir.join("resliced.mp3");
    let reslice_res = operation(
        dir.path(),
        json!({
            "action": "cut",
            "source": dir.join("stereo-48k.mp3"),
            "output": resliced,
            "start_seconds": 0.5,
            "end_seconds": 1.5,
            "output_format": "mp3",
        }),
    );
    assert_eq!(reslice_res["codec"], "mpeg_audio");
    verify_non_silent_mp3(&resliced, 48_000, 2, 0.95);
}

/// Strict R5 anti-spoofing: NEVER write bytes of one container under another
/// extension, and honestly refuse unsupported formats and invalid MP3 layouts.
#[test]
fn anti_spoofing_refuses_mismatched_extensions_and_unencoded_formats() {
    let dir = ScratchDir::new("anti-spoof");
    let wav = dir.join("voice.wav");
    write_wav16(&wav, &voice_samples());

    // MP3 supports 1..=2 channels and standard MPEG sample rates only;
    // surround (6ch) and 96 kHz must be honestly refused with no file created.
    let surround_wav = dir.join("surround.wav");
    write_wav16_pcm(&surround_wav, &multichannel_tone(6, 48_000, 24_000), 6, 48_000);
    let bad_surround_mp3 = dir.join("surround.mp3");
    let res_ch = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "export",
                "source": surround_wav,
                "output": bad_surround_mp3,
                "output_format": "mp3",
            })
            .to_string(),
        ],
    );
    assert!(!res_ch.0, "6ch WAV -> mp3 must be refused");
    assert!(!bad_surround_mp3.exists());

    let hi_rate_wav = dir.join("hi96k.wav");
    write_wav16_pcm(&hi_rate_wav, &multichannel_tone(2, 96_000, 48_000), 2, 96_000);
    let bad_rate_mp3 = dir.join("hi96k.mp3");
    let res_sr = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "export",
                "source": hi_rate_wav,
                "output": bad_rate_mp3,
                "output_format": "mp3",
            })
            .to_string(),
        ],
    );
    assert!(!res_sr.0, "96 kHz WAV -> mp3 must be refused");
    assert!(!bad_rate_mp3.exists());

    // Extension mismatches for every format must be refused with no file created.
    for (fmt, wrong_ext) in [
        ("wav", "flac"),
        ("wav", "ogg"),
        ("wav", "m4a"),
        ("wav", "m4r"),
        ("wav", "mp3"),
        ("mp3", "wav"),
        ("mp3", "m4a"),
        ("mp3", "flac"),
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
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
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
    let direct = rpc("audio_waveform", json!({"action":"analyze","source":source_text}));
    assert_eq!(direct, analyzed["structuredContent"]);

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

    // Scoped failures: missing source, unknown fields, and negative cut range
    // must fail locally with isError:true without breaking subsequent valid calls.
    let missing = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({"action": "analyze", "source": dir.join("absent.wav").to_str().unwrap()}).to_string()}}),
    );
    assert_eq!(missing["isError"], true);

    for bad_payload in [
        json!({"action": "analyze", "source": source_text, "bogus_field": 1}),
        json!({"action": "export", "source": source_text, "output": dir.join("u1.wav"), "codec": "alac"}),
        json!({"action": "export", "source": source_text, "output": dir.join("u2.wav"), "channels": 2}),
        json!({"action": "export", "source": source_text, "output": dir.join("u3.wav"), "sample_rate": 48_000}),
    ] {
        let rej = rpc(
            "tools/call",
            json!({"name": "audio_waveform", "arguments": {"input": bad_payload.to_string()}}),
        );
        assert_eq!(rej["isError"], true, "unknown field must fail over MCP: {bad_payload}");
    }
    let mixed_args = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({"action": "analyze", "source": source_text}).to_string(), "bogus_field": 1}}),
    );
    assert_eq!(mixed_args["isError"], true, "sibling arg beside input must fail");

    let neg_cut_out = dir.join("mcp_neg_cut.wav");
    let neg_cut = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "cut",
            "source": source_text,
            "output": neg_cut_out,
            "start_seconds": -1.0,
            "end_seconds": 1.0,
        }).to_string()}}),
    );
    assert_eq!(neg_cut["isError"], true, "negative start_seconds must fail over MCP");
    assert!(!neg_cut_out.exists(), "refused MCP cut must write no output file");

    let inv_cut_out = dir.join("mcp_inv_cut.wav");
    let inv_cut = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "cut",
            "source": source_text,
            "output": inv_cut_out,
            "start_seconds": 3.0,
            "end_seconds": 1.0,
        }).to_string()}}),
    );
    assert_eq!(inv_cut["isError"], true, "inverted cut range must fail over MCP");
    assert!(!inv_cut_out.exists());

    // Subsequent valid exports (MP3, M4A, FLAC) over the same server still work cleanly.
    let served_mp3 = dir.join("served.mp3");
    let mp3_rpc = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({
            "action": "export",
            "source": source_text,
            "output": served_mp3,
            "output_format": "mp3",
        }).to_string()}}),
    );
    assert_eq!(mp3_rpc["isError"], false, "served MP3 export failed: {mp3_rpc}");
    assert_eq!(mp3_rpc["structuredContent"]["codec"], "mp3");
    verify_with_ffprobe_and_ffmpeg(&served_mp3, "mp3", "mp3", RATE, 1, 4.95);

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

    // Strict JSON field allowlist: unknown fields must fail with rc=1 and write no file.
    for (idx, payload) in [
        json!({"action": "analyze", "source": source_text, "bogus_field": 1}),
        json!({"action": "export", "source": source_text, "output": dir.join("bad_codec.m4a"), "output_format": "m4a", "codec": "alac"}),
        json!({"action": "export", "source": source_text, "output": dir.join("bad_ch.wav"), "channels": 2}),
        json!({"action": "export", "source": source_text, "output": dir.join("bad_sr.wav"), "sample_rate": 48_000}),
        json!({"action": "analyze", "source": source_text, "start_seconds": 1.0}),
    ]
    .iter()
    .enumerate()
    {
        let status = cli_status(dir.path(), &["--audio-waveform", &payload.to_string()]);
        assert!(!status.0, "case {idx} unknown field must fail: {payload}");
        assert!(
            status.2.contains("unknown field"),
            "case {idx} expected unknown field diagnostic, got {:?}",
            status.2
        );
    }
    assert!(!dir.join("bad_codec.m4a").exists());
    assert!(!dir.join("bad_ch.wav").exists());
    assert!(!dir.join("bad_sr.wav").exists());

    // Cut range validation: negative start/end, NaN/Inf, out-of-range, and inverted
    // ranges must fail with rc=1 and write NO output file on both WAV and MP3.
    let mp3_src = dir.join("source.mp3");
    write_real_mp3_fixture(&mp3_src, 4);
    let mp3_text = mp3_src.to_str().unwrap();

    for (name, payload, out_path) in [
        (
            "wav_neg_start",
            json!({"action": "cut", "source": source_text, "output": dir.join("c1.wav"), "start_seconds": -1.0, "end_seconds": 1.0}),
            dir.join("c1.wav"),
        ),
        (
            "wav_neg_small_start",
            json!({"action": "cut", "source": source_text, "output": dir.join("c2.wav"), "start_seconds": -0.001, "end_seconds": 1.0}),
            dir.join("c2.wav"),
        ),
        (
            "wav_neg_end",
            json!({"action": "cut", "source": source_text, "output": dir.join("c3.wav"), "start_seconds": 0.0, "end_seconds": -0.5}),
            dir.join("c3.wav"),
        ),
        (
            "wav_inverted",
            json!({"action": "cut", "source": source_text, "output": dir.join("c4.wav"), "start_seconds": 3.0, "end_seconds": 1.0}),
            dir.join("c4.wav"),
        ),
        (
            "wav_equal",
            json!({"action": "cut", "source": source_text, "output": dir.join("c5.wav"), "start_seconds": 2.0, "end_seconds": 2.0}),
            dir.join("c5.wav"),
        ),
        (
            "wav_start_past_end",
            json!({"action": "cut", "source": source_text, "output": dir.join("c6.wav"), "start_seconds": 10.0}),
            dir.join("c6.wav"),
        ),
        (
            "wav_end_past_end",
            json!({"action": "cut", "source": source_text, "output": dir.join("c7.wav"), "start_seconds": 1.0, "end_seconds": 10.0}),
            dir.join("c7.wav"),
        ),
        (
            "wav_nan_start",
            json!({"action": "cut", "source": source_text, "output": dir.join("c8.wav"), "start_seconds": "NaN", "end_seconds": 1.0}),
            dir.join("c8.wav"),
        ),
        (
            "wav_inf_end",
            json!({"action": "cut", "source": source_text, "output": dir.join("c9.wav"), "start_seconds": 0.0, "end_seconds": "Infinity"}),
            dir.join("c9.wav"),
        ),
        (
            "mp3_neg_start",
            json!({"action": "cut", "source": mp3_text, "output": dir.join("c10.mp3"), "output_format": "mp3", "start_seconds": -1.0, "end_seconds": 1.0}),
            dir.join("c10.mp3"),
        ),
        (
            "mp3_neg_end",
            json!({"action": "cut", "source": mp3_text, "output": dir.join("c11.mp3"), "output_format": "mp3", "start_seconds": 0.0, "end_seconds": -0.5}),
            dir.join("c11.mp3"),
        ),
        (
            "mp3_inverted",
            json!({"action": "cut", "source": mp3_text, "output": dir.join("c12.mp3"), "output_format": "mp3", "start_seconds": 3.0, "end_seconds": 1.0}),
            dir.join("c12.mp3"),
        ),
        (
            "mp3_end_past_end",
            json!({"action": "cut", "source": mp3_text, "output": dir.join("c13.mp3"), "output_format": "mp3", "start_seconds": 1.0, "end_seconds": 99.0}),
            dir.join("c13.mp3"),
        ),
        (
            "wav_ringtone_neg_start",
            json!({"action": "ringtone", "source": source_text, "output": dir.join("c14.wav"), "start_seconds": -1.0}),
            dir.join("c14.wav"),
        ),
        (
            "mp3_ringtone_neg_start",
            json!({"action": "ringtone", "source": mp3_text, "output": dir.join("c15.mp3"), "output_format": "mp3", "start_seconds": -1.0}),
            dir.join("c15.mp3"),
        ),
    ] {
        let status = cli_status(dir.path(), &["--audio-waveform", &payload.to_string()]);
        assert!(!status.0, "{name} must be refused: {payload}");
        assert!(
            !out_path.exists(),
            "{name} refused request must not write {}",
            out_path.display()
        );
    }
}

#[test]
fn output_path_safety_refuses_traversal_and_symlinks() {
    let dir = ScratchDir::new("output-safety");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let source_text = source.to_str().unwrap();
    let cwd = std::env::current_dir().unwrap();

    // 1. An output path carrying '..' is refused and writes nothing.
    let escape_name = format!(
        "disc-library-audio-waveform-e2e-escape-{}.wav",
        std::process::id()
    );
    let escape = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({"action": "cut", "source": source_text, "output": format!("../{escape_name}")})
                .to_string(),
        ],
    );
    assert!(!escape.0, "traversal output must be refused: {:?}", escape);
    assert!(
        escape.2.contains("contains '..'"),
        "the rejection reads {:?}",
        escape.2
    );
    assert!(
        !cwd.join(format!("../{escape_name}")).exists(),
        "a refused traversal output must not be written"
    );

    // 2. An output folder carrying '..' is refused too.
    let folder_name = format!(
        "disc-library-audio-waveform-e2e-escape-folder-{}",
        std::process::id()
    );
    let folder_escape = cli_status(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "cut",
                "source": source_text,
                "output": "kept.wav",
                "output_folder": format!("../{folder_name}"),
            })
            .to_string(),
        ],
    );
    assert!(!folder_escape.0, "traversal folder must be refused: {:?}", folder_escape);
    assert!(
        folder_escape.2.contains("contains '..'"),
        "the rejection reads {:?}",
        folder_escape.2
    );
    assert!(
        !cwd.join(format!("../{folder_name}/kept.wav")).exists(),
        "a refused traversal folder must not receive the output"
    );

    #[cfg(unix)]
    {
        // 3. A symlink destination is refused, even when the link dangles.
        let link = dir.join("linked.wav");
        std::os::unix::fs::symlink(dir.join("nowhere.wav"), &link).unwrap();
        let through_link = cli_status(
            dir.path(),
            &[
                "--audio-waveform",
                &json!({"action": "cut", "source": source_text, "output": link.to_str().unwrap()})
                    .to_string(),
            ],
        );
        assert!(
            !through_link.0,
            "symlink output must be refused: {:?}",
            through_link
        );
        assert!(
            through_link.2.contains("symlink"),
            "the rejection reads {:?}",
            through_link.2
        );
        assert!(
            !dir.join("nowhere.wav").exists(),
            "writing through the link must not create its target"
        );

        // 4. A symlinked output folder is refused.
        let real_folder = dir.join("real-folder");
        fs::create_dir(&real_folder).unwrap();
        let link_folder = dir.join("link-folder");
        std::os::unix::fs::symlink(&real_folder, &link_folder).unwrap();
        let through_folder = cli_status(
            dir.path(),
            &[
                "--audio-waveform",
                &json!({
                    "action": "cut",
                    "source": source_text,
                    "output": "kept.wav",
                    "output_folder": link_folder.to_str().unwrap(),
                })
                .to_string(),
            ],
        );
        assert!(
            !through_folder.0,
            "symlink folder output must be refused: {:?}",
            through_folder
        );
        assert!(
            through_folder.2.contains("symlink"),
            "the rejection reads {:?}",
            through_folder.2
        );
        assert!(
            !real_folder.join("kept.wav").exists(),
            "writing through the folder link must not land in the real folder"
        );
    }
}

#[test]
fn operations_widget_declares_audio_waveform_with_valid_canonical_digest() {
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&ops_path).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let controls = doc["controls"].as_object().unwrap();
    assert!(
        controls.len() >= 40
            && controls.contains_key("library_catalog")
            && controls.contains_key("audio_waveform"),
        "expected library_catalog and audio_waveform in operations.dzv3 (got {} controls)",
        controls.len()
    );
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

#[test]
fn flac_and_ogg_flac_sources_work_across_all_actions_on_cli_and_mcp() {
    let dir = ScratchDir::new("flac-ogg-sources-e2e");

    // 1. Build a wav with leading/trailing silence + speech-like tone bursts so regions & trim_silence
    // have real silent margins to detect and remove.
    let wav_src = dir.join("voice_src.wav");
    write_wav16(&wav_src, &voice_samples());

    // 2. Create ffmpeg-encoded .flac files:
    //    - 16-bit mono 48 kHz from voice_src.wav (LPC + Rice + SEEKTABLE + MD5)
    //    - 24-bit stereo 44.1 kHz tone (Mid-Side / Left-Side / Right-Side stereo decorrelation + 24-bit LPC)
    //    - 16-bit 6-channel 5.1 surround 48 kHz
    //    - ffmpeg-encoded Ogg FLAC (.ogg)
    let ff_mono_flac = dir.join("ffmpeg_voice_16b.flac");
    let st = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&wav_src)
        .args(["-c:a", "flac", "-compression_level", "8"])
        .arg(&ff_mono_flac)
        .output()
        .expect("ffmpeg create mono flac");
    assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));

    let ff_stereo24_flac = dir.join("ffmpeg_stereo_24b.flac");
    let st24 = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.45*sin(2*PI*440*t)|0.35*cos(2*PI*660*t):s=44100:d=3",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            "-compression_level",
            "12",
        ])
        .arg(&ff_stereo24_flac)
        .output()
        .expect("ffmpeg create 24-bit stereo flac");
    assert!(
        st24.status.success(),
        "{}",
        String::from_utf8_lossy(&st24.stderr)
    );

    let ff_surround_flac = dir.join("ffmpeg_5p1.flac");
    let wav6 = dir.join("src6.wav");
    write_wav16_pcm(&wav6, &multichannel_tone(6, 48_000, 48_000 * 2), 6, 48_000);
    let st6 = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&wav6)
        .args(["-c:a", "flac"])
        .arg(&ff_surround_flac)
        .output()
        .expect("ffmpeg create 6ch flac");
    assert!(st6.status.success(), "{}", String::from_utf8_lossy(&st6.stderr));

    let ff_ogg_flac = dir.join("ffmpeg_voice.ogg");
    let st_ogg = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&wav_src)
        .args(["-c:a", "flac"])
        .arg(&ff_ogg_flac)
        .output()
        .expect("ffmpeg create ogg flac");
    assert!(
        st_ogg.status.success(),
        "{}",
        String::from_utf8_lossy(&st_ogg.stderr)
    );

    // 3. Create Disc Library-written .flac and .ogg (Ogg FLAC) from voice_src.wav.
    let dl_flac = dir.join("dl_voice.flac");
    operation(
        dir.path(),
        json!({
            "action": "export",
            "source": wav_src,
            "output": dl_flac,
            "output_format": "flac",
        }),
    );
    let dl_ogg = dir.join("dl_voice.ogg");
    operation(
        dir.path(),
        json!({
            "action": "export",
            "source": wav_src,
            "output": dl_ogg,
            "output_format": "ogg",
        }),
    );

    // 4. Verify analyze, regions, trim_silence, cut, ringtone, and export (including MP3!)
    // across ffmpeg .flac, Disc Library .flac, Disc Library .ogg, and ffmpeg .ogg on CLI.
    for (tag, src) in [
        ("ff_flac", &ff_mono_flac),
        ("dl_flac", &dl_flac),
        ("dl_ogg", &dl_ogg),
        ("ff_ogg", &ff_ogg_flac),
    ] {
        let ana = operation(dir.path(), json!({"action": "analyze", "source": src}));
        assert_eq!(ana["carrier"], "decoded", "{tag}: {ana}");
        assert_eq!(ana["sample_rate"], RATE, "{tag}: {ana}");
        assert_eq!(ana["channels"], 1, "{tag}: {ana}");
        assert_eq!(ana["frames"], 240_000, "{tag}: {ana}");
        assert!(ana["measurement"]["integrated_lufs"].as_f64().unwrap().is_finite());

        let reg = operation(dir.path(), json!({"action": "regions", "source": src}));
        assert!(
            reg["sound_regions"].as_array().unwrap().len() >= 2,
            "{tag}: {reg}"
        );

        let trimmed = dir.join(&format!("{tag}_trimmed.wav"));
        let tr = operation(
            dir.path(),
            json!({
                "action": "trim_silence",
                "source": src,
                "output": trimmed,
                "output_format": "wav",
            }),
        );
        assert!(tr["removed_frames"].as_u64().unwrap() > 40_000, "{tag}: {tr}");
        verify_with_ffprobe_and_ffmpeg(&trimmed, "wav", "pcm_f32le", RATE, 1, 1.5);

        let cut_out = dir.join(&format!("{tag}_cut.flac"));
        let cut_res = operation(
            dir.path(),
            json!({
                "action": "cut",
                "source": src,
                "output": cut_out,
                "start_seconds": 0.5,
                "end_seconds": 1.5,
                "output_format": "flac",
            }),
        );
        assert_eq!(cut_res["codec"], "flac");
        verify_with_ffprobe_and_ffmpeg(&cut_out, "flac", "flac", RATE, 1, 0.99);

        let ring_out = dir.join(&format!("{tag}_ring.m4r"));
        let ring_res = operation(
            dir.path(),
            json!({
                "action": "ringtone",
                "source": src,
                "output": ring_out,
                "ringtone_seconds": 1.0,
                "output_format": "m4r",
            }),
        );
        assert_eq!(ring_res["container"], "m4r");
        verify_with_ffprobe_and_ffmpeg(&ring_out, "mp4", "aac", RATE, 1, 0.95);

        let mp3_out = dir.join(&format!("{tag}_export.mp3"));
        let mp3_res = operation(
            dir.path(),
            json!({
                "action": "export",
                "source": src,
                "output": mp3_out,
                "output_format": "mp3",
            }),
        );
        assert_eq!(mp3_res["container"], "mp3");
        assert_eq!(mp3_res["codec"], "mp3");
        verify_with_ffprobe_and_ffmpeg(&mp3_out, "mp3", "mp3", RATE, 1, 4.95);
    }

    // Verify 24-bit stereo ffmpeg FLAC -> MP3 & Ogg FLAC, and 6ch 5.1 FLAC -> M4A (ALAC).
    let st24_mp3 = dir.join("stereo24_to.mp3");
    let st24_res = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": ff_stereo24_flac,
            "output": st24_mp3,
            "output_format": "mp3",
        }),
    );
    assert_eq!(st24_res["codec"], "mp3");
    verify_with_ffprobe_and_ffmpeg(&st24_mp3, "mp3", "mp3", 44_100, 2, 2.95);

    let sur_m4a = dir.join("surround6_to.m4a");
    let sur_res = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": ff_surround_flac,
            "output": sur_m4a,
            "output_format": "m4a",
        }),
    );
    assert_eq!(sur_res["channels"], 6);
    verify_with_ffprobe_and_ffmpeg(&sur_m4a, "mp4", "aac", 48_000, 6, 1.95);

    // 5. Verify --serve MCP RPC handles both .flac and .ogg across analyze, ringtone, and MP3 export.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir.path())
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let rpc_call = |args: Value| -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "audio_waveform", "arguments": args},
        })
        .to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let parsed: Value = serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap();
        parsed["result"].clone()
    };

    let mcp_ana = rpc_call(json!({"action": "analyze", "source": ff_stereo24_flac}));
    assert_eq!(mcp_ana["isError"], false, "{mcp_ana}");
    assert_eq!(mcp_ana["structuredContent"]["sample_rate"], 44_100);
    assert_eq!(mcp_ana["structuredContent"]["channels"], 2);

    let mcp_ogg_mp3 = dir.join("mcp_ogg_to.mp3");
    let mcp_exp = rpc_call(json!({
        "action": "export",
        "source": dl_ogg,
        "output": mcp_ogg_mp3,
        "output_format": "mp3",
    }));
    assert_eq!(mcp_exp["isError"], false, "{mcp_exp}");
    assert_eq!(mcp_exp["structuredContent"]["codec"], "mp3");
    verify_with_ffprobe_and_ffmpeg(&mcp_ogg_mp3, "mp3", "mp3", RATE, 1, 4.95);
}

#[test]
fn ringtone_out_of_range_is_refused_on_cli_and_mcp_without_writing_file() {
    let dir = ScratchDir::new("ringtone-out-of-range");

    // 6-second WAV and 6-second MP3
    let wav6 = dir.join("six.wav");
    write_wav16(&wav6, &tone(440.0, RATE as usize * 6, 0.5));
    let mp3_6 = dir.join("six.mp3");
    write_real_mp3_fixture(&mp3_6, 6);

    for (label, payload, out_file) in [
        (
            "wav_5_plus_3_on_6s",
            json!({
                "action": "ringtone",
                "source": wav6,
                "output": dir.join("bad_wav_5_3.wav"),
                "start_seconds": 5.0,
                "ringtone_seconds": 3.0,
                "output_format": "wav",
            }),
            dir.join("bad_wav_5_3.wav"),
        ),
        (
            "wav_start_at_duration",
            json!({
                "action": "ringtone",
                "source": wav6,
                "output": dir.join("bad_wav_6_1.wav"),
                "start_seconds": 6.0,
                "ringtone_seconds": 1.0,
                "output_format": "wav",
            }),
            dir.join("bad_wav_6_1.wav"),
        ),
        (
            "mp3_5_plus_3_on_6s",
            json!({
                "action": "ringtone",
                "source": mp3_6,
                "output": dir.join("bad_mp3_5_3.mp3"),
                "start_seconds": 5.0,
                "ringtone_seconds": 3.0,
                "output_format": "mp3",
            }),
            dir.join("bad_mp3_5_3.mp3"),
        ),
        (
            "mp3_start_past_duration",
            json!({
                "action": "ringtone",
                "source": mp3_6,
                "output": dir.join("bad_mp3_7_1.mp3"),
                "start_seconds": 7.0,
                "ringtone_seconds": 1.0,
                "output_format": "mp3",
            }),
            dir.join("bad_mp3_7_1.mp3"),
        ),
    ] {
        let status = cli_status(dir.path(), &["--audio-waveform", &payload.to_string()]);
        assert!(!status.0, "{label} must fail on CLI: {status:?}");
        assert!(
            !out_file.exists(),
            "{label} must write nothing on CLI: {}",
            out_file.display()
        );
    }

    // Verify exact same refusal over --serve MCP RPC.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir.path())
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let rpc_call = |args: Value| -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "audio_waveform", "arguments": args},
        })
        .to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let parsed: Value = serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap();
        parsed["result"].clone()
    };

    let mcp_wav_out = dir.join("mcp_bad_5_3.wav");
    let mcp_wav_res = rpc_call(json!({
        "action": "ringtone",
        "source": wav6,
        "output": mcp_wav_out,
        "start_seconds": 5.0,
        "ringtone_seconds": 3.0,
        "output_format": "wav",
    }));
    assert_eq!(mcp_wav_res["isError"], true, "{mcp_wav_res}");
    assert!(!mcp_wav_out.exists());

    let mcp_mp3_out = dir.join("mcp_bad_5_3.mp3");
    let mcp_mp3_res = rpc_call(json!({
        "action": "ringtone",
        "source": mp3_6,
        "output": mcp_mp3_out,
        "start_seconds": 5.0,
        "ringtone_seconds": 3.0,
        "output_format": "mp3",
    }));
    assert_eq!(mcp_mp3_res["isError"], true, "{mcp_mp3_res}");
    assert!(!mcp_mp3_out.exists());
}

#[test]
fn mp3_slicing_with_xing_or_info_header_reports_actual_sliced_duration_in_ffprobe() {
    let dir = ScratchDir::new("mp3-xing-info-slice");

    // Default ffmpeg CBR MP3 (includes Info/LAME header frame) and VBR MP3 (includes Xing/LAME header frame).
    let cbr6 = dir.join("cbr_with_info.mp3");
    let st_cbr = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=6",
            "-ac",
            "2",
            "-b:a",
            "128k",
        ])
        .arg(&cbr6)
        .output()
        .unwrap();
    assert!(st_cbr.status.success());

    let vbr6 = dir.join("vbr_with_xing.mp3");
    let st_vbr = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=6",
            "-ac",
            "2",
            "-q:a",
            "2",
        ])
        .arg(&vbr6)
        .output()
        .unwrap();
    assert!(st_vbr.status.success());

    for (tag, src) in [("cbr", &cbr6), ("vbr", &vbr6)] {
        let cut2 = dir.join(&format!("{tag}_cut_0_2.mp3"));
        let cut_res = operation(
            dir.path(),
            json!({
                "action": "cut",
                "source": src,
                "output": cut2,
                "start_seconds": 0.0,
                "end_seconds": 2.0,
                "output_format": "mp3",
            }),
        );
        assert!((cut_res["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 0.06);
        let probe_cut = verify_with_ffprobe_and_ffmpeg(&cut2, "mp3", "mp3", 44_100, 2, 1.95);
        let probed_cut_dur: f64 = probe_cut["format"]["duration"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (probed_cut_dur - 2.0).abs() < 0.08,
            "{tag} cut 0..2s ffprobe duration should be ~2.0s, got {probed_cut_dur}"
        );

        let ring2 = dir.join(&format!("{tag}_ring_0_2.mp3"));
        let ring_res = operation(
            dir.path(),
            json!({
                "action": "ringtone",
                "source": src,
                "output": ring2,
                "start_seconds": 0.0,
                "ringtone_seconds": 2.0,
                "output_format": "mp3",
            }),
        );
        assert!((ring_res["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 0.06);
        let probe_ring = verify_with_ffprobe_and_ffmpeg(&ring2, "mp3", "mp3", 44_100, 2, 1.95);
        let probed_ring_dur: f64 = probe_ring["format"]["duration"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (probed_ring_dur - 2.0).abs() < 0.08,
            "{tag} ringtone 0..2s ffprobe duration should be ~2.0s, got {probed_ring_dur}"
        );
    }

    // Also verify audio_waveform.aac_bitrate_kbps description notes both AAC and MP3.
    let described = cli(dir.path(), &["--settings-describe"]);
    let entry = described
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == "audio_waveform.aac_bitrate_kbps")
        .expect("audio_waveform.aac_bitrate_kbps descriptor");
    let desc = entry["description"]
        .as_str()
        .or_else(|| entry["label"].as_str())
        .unwrap_or("");
    assert!(
        desc.contains("AAC") && desc.contains("MP3"),
        "expected AAC and MP3 in bitrate setting description, got {entry}"
    );
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn strict_mcp_schema_three_surface_defaults_and_null_parameter_refusals_e2e() {
    let dir = ScratchDir::new("strict-schema-defaults-nulls");
    let source = dir.join("tone.wav");
    write_wav16(&source, &tone(440.0, RATE as usize * 3, 0.5));
    let source_text = source.to_str().unwrap();

    // Seed studio.json with a baseline setting so we can prove rejected writes leave it untouched.
    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.ringtone_seconds=2"],
    );
    let studio_path = dir.join("studio.json");
    let baseline_bytes = fs::read(&studio_path).expect("studio.json created");

    let invalid_defaults = [
        r#"{"output_format":"bogus"}"#,
        r#"{"output_format":"WAV"}"#,
        r#"{"output_format":""}"#,
        r#"{"output_format":"   "}"#,
        r#"{"output_format":null}"#,
        r#"{"output_format":123}"#,
        r#"{"ringtone_seconds":0}"#,
        r#"{"ringtone_seconds":-5}"#,
        r#"{"ringtone_seconds":600.01}"#,
        r#"{"ringtone_seconds":1e20}"#,
        r#"{"ringtone_seconds":1e308}"#,
        r#"{"ringtone_seconds":"15"}"#,
        r#"{"ringtone_seconds":null}"#,
        r#"{"aac_bitrate_kbps":0}"#,
        r#"{"aac_bitrate_kbps":-128}"#,
        r#"{"aac_bitrate_kbps":128.5}"#,
        r#"{"aac_bitrate_kbps":5000000000}"#,
        r#"{"aac_bitrate_kbps":"192"}"#,
        r#"{"aac_bitrate_kbps":null}"#,
        r#"{"min_silence_ms":-1}"#,
        r#"{"min_silence_ms":"120"}"#,
        r#"{"min_silence_ms":null}"#,
        r#"{"silence_threshold_db":0.1}"#,
        r#"{"silence_threshold_db":5}"#,
        r#"{"silence_threshold_db":"-40"}"#,
        r#"{"silence_threshold_db":null}"#,
        r#"{"keep_padding_ms":-1}"#,
        r#"{"keep_padding_ms":"25"}"#,
        r#"{"keep_padding_ms":null}"#,
        r#"{"bogus":1}"#,
        r#"{"source":"/tmp/a.wav"}"#,
        r#"{"output":"/tmp/b.wav"}"#,
        r#"{"output_folder":"/tmp/out"}"#,
        r#"{"action":"analyze"}"#,
        r#"{"start_seconds":0.5}"#,
        r#"{"end_seconds":1.5}"#,
        "null",
        "[]",
        "",
        "   ",
        "not-json",
    ];

    // 1. Surface 1: CLI `--settings-set` rejects every invalid saved default without mutating studio.json.
    for bad in invalid_defaults {
        let status = cli_status(
            dir.path(),
            &["--settings-set", &format!("audio_waveform={bad}")],
        );
        assert!(
            !status.0,
            "CLI --settings-set should reject audio_waveform={bad:?}, got stdout={:?}",
            status.1
        );
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            baseline_bytes,
            "CLI --settings-set mutated studio.json on rejected audio_waveform={bad:?}"
        );
    }

    // Start live `--serve` instance to verify MCP tools/list, MCP settings_set, dotted settings.set,
    // and explicit null/blank parameter refusals over HTTP JSON-RPC.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir.path())
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let raw_rpc = |method: &str, params: Value| -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    // 2. MCP `tools/list` schema for `audio_waveform`: additionalProperties == false + all 5 omitted fields.
    let tools_resp = raw_rpc("tools/list", json!({}));
    let wf_tool = tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_waveform")
        .expect("audio_waveform present in tools/list");
    let schema = &wf_tool["inputSchema"];
    assert_eq!(
        schema["additionalProperties"], false,
        "audio_waveform inputSchema must set additionalProperties: false: {schema}"
    );
    let props = schema["properties"].as_object().expect("properties object");
    for required_prop in [
        "input",
        "action",
        "source",
        "output",
        "start_seconds",
        "end_seconds",
        "ringtone_seconds",
        "silence_threshold_db",
        "min_silence_ms",
        "keep_padding_ms",
        "aac_bitrate_kbps",
        "output_format",
        "output_folder",
    ] {
        assert!(
            props.contains_key(required_prop),
            "tools/list audio_waveform schema missing {required_prop}: {props:?}"
        );
    }
    assert_eq!(props["ringtone_seconds"]["type"], "number");
    assert_eq!(props["ringtone_seconds"]["exclusiveMinimum"], 0);
    assert_eq!(props["ringtone_seconds"]["maximum"], 600);
    assert_eq!(props["silence_threshold_db"]["type"], "number");
    assert_eq!(props["silence_threshold_db"]["maximum"], 0);
    assert_eq!(props["min_silence_ms"]["type"], "number");
    assert_eq!(props["min_silence_ms"]["minimum"], 0);
    assert_eq!(props["keep_padding_ms"]["type"], "number");
    assert_eq!(props["keep_padding_ms"]["minimum"], 0);
    assert_eq!(props["aac_bitrate_kbps"]["type"], "integer");
    assert_eq!(props["aac_bitrate_kbps"]["minimum"], 1);
    assert_eq!(props["output_folder"]["type"], "string");
    assert_eq!(props["output_folder"]["minLength"], 1);

    // 3. Surface 2 (MCP `settings_set`) and Surface 3 (dotted `settings.set`) reject all invalid defaults
    // including raw JSON null and [] without mutating studio.json.
    for bad in invalid_defaults {
        let mcp_res = raw_rpc(
            "tools/call",
            json!({"name": "settings_set", "arguments": {"key": "audio_waveform", "value": bad}}),
        );
        assert_eq!(
            mcp_res["result"]["isError"], true,
            "MCP settings_set should reject audio_waveform={bad:?}: {mcp_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_bytes);

        let dotted_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform", "value": bad}),
        );
        assert!(
            dotted_res.get("error").is_some(),
            "dotted settings.set should reject audio_waveform={bad:?}: {dotted_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_bytes);
    }
    // Raw JSON null and [] are not objects and are refused by both MCP surfaces
    // without mutating studio.json.
    for non_str in [json!(null), json!([])] {
        let mcp_res = raw_rpc(
            "tools/call",
            json!({"name": "settings_set", "arguments": {"key": "audio_waveform", "value": non_str}}),
        );
        assert_eq!(
            mcp_res["result"]["isError"], true,
            "MCP settings_set should reject non-object {non_str}: {mcp_res}"
        );
        let dotted_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform", "value": non_str}),
        );
        assert!(
            dotted_res.get("error").is_some(),
            "dotted settings.set should reject non-object {non_str}: {dotted_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_bytes);
    }

    // Operation keys additionally accept a JSON object as the saved-defaults form on both
    // MCP surfaces: an object whose contents fail operation-default validation is refused,
    // and a valid object is accepted and persisted.
    for bad_obj in [json!({"bogus": 1}), json!({"ringtone_seconds": 0})] {
        let mcp_res = raw_rpc(
            "tools/call",
            json!({"name": "settings_set", "arguments": {"key": "audio_waveform", "value": bad_obj}}),
        );
        assert_eq!(
            mcp_res["result"]["isError"], true,
            "MCP settings_set should reject invalid object default {bad_obj}: {mcp_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_bytes);
        let dotted_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform", "value": bad_obj}),
        );
        assert!(
            dotted_res.get("error").is_some(),
            "dotted settings.set should reject invalid object default {bad_obj}: {dotted_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_bytes);
    }
    let obj_res = raw_rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "audio_waveform", "value": json!({"output_format": "mp3"})}}),
    );
    assert_eq!(
        obj_res["result"]["isError"], false,
        "MCP settings_set should accept a valid object default: {obj_res}"
    );
    let obj_dotted_res = raw_rpc(
        "settings.set",
        json!({"key": "audio_waveform", "value": json!({"output_format": "flac"})}),
    );
    assert!(
        obj_dotted_res.get("result").is_some(),
        "dotted settings.set should accept a valid object default: {obj_dotted_res}"
    );
    let persisted = fs::read_to_string(&studio_path).unwrap();
    assert!(
        persisted.contains("output_format"),
        "the accepted object default must be persisted: {persisted}"
    );

    // Valid saved defaults work across all 3 write surfaces.
    let valid_cli = r#"{"output_format":"flac","silence_threshold_db":-35.0,"min_silence_ms":150,"keep_padding_ms":20,"ringtone_seconds":2.5,"aac_bitrate_kbps":192}"#;
    cli(
        dir.path(),
        &["--settings-set", &format!("audio_waveform={valid_cli}")],
    );
    let valid_mcp = r#"{"output_format":"ogg","aac_bitrate_kbps":160}"#;
    let set_mcp_ok = raw_rpc(
        "tools/call",
        json!({"name": "settings_set", "arguments": {"key": "audio_waveform", "value": valid_mcp}}),
    );
    assert_eq!(set_mcp_ok["result"]["isError"], false, "{set_mcp_ok}");
    let set_dotted_ok = raw_rpc("settings.set", json!({"key": "audio_waveform", "value": "{}"}));
    assert!(set_dotted_ok.get("result").is_some(), "{set_dotted_ok}");

    // 4. Explicit `output_format: null` and `output_folder: null`/blank refused on CLI and all 3 MCP call forms.
    for (idx, bad_req) in [
        json!({"action": "export", "source": source_text, "output": dir.join("n1.wav"), "output_format": null}),
        json!({"action": "export", "source": source_text, "output": dir.join("n2.wav"), "output_format": ""}),
        json!({"action": "export", "source": source_text, "output": dir.join("n3.wav"), "output_format": "   "}),
        json!({"action": "export", "source": source_text, "output": dir.join("n4.wav"), "output_folder": null}),
        json!({"action": "export", "source": source_text, "output": dir.join("n5.wav"), "output_folder": ""}),
        json!({"action": "export", "source": source_text, "output": dir.join("n6.wav"), "output_folder": "   "}),
        json!({"action": "cut", "source": source_text, "output": dir.join("n7.wav"), "start_seconds": 0.0, "end_seconds": 1.0, "output_format": null}),
        json!({"action": "ringtone", "source": source_text, "output": dir.join("n8.wav"), "ringtone_seconds": 1.0, "output_folder": null}),
        json!({"action": "trim_silence", "source": source_text, "output": dir.join("n9.wav"), "output_folder": " \t "}),
    ]
    .into_iter()
    .enumerate()
    {
        let out_file = PathBuf::from(bad_req["output"].as_str().unwrap());
        let st = cli_status(dir.path(), &["--audio-waveform", &bad_req.to_string()]);
        assert!(!st.0, "case {idx} must fail on CLI: {bad_req}");
        assert!(!out_file.exists(), "case {idx} wrote output on CLI refusal");

        for mcp_args in [
            bad_req.clone(),
            json!({"input": bad_req}),
            json!({"input": bad_req.to_string()}),
        ] {
            let mcp_err = raw_rpc(
                "tools/call",
                json!({"name": "audio_waveform", "arguments": mcp_args}),
            );
            assert_eq!(
                mcp_err["result"]["isError"], true,
                "case {idx} must fail on MCP ({mcp_args}): {mcp_err}"
            );
            assert!(!out_file.exists(), "case {idx} wrote output on MCP refusal");
        }
    }

    // Direct MCP arguments using the newly exposed schema fields succeed cleanly.
    let sub_folder = dir.join("direct_mcp_folder");
    let direct_out = dir.join("direct_trimmed.mp3");
    let direct_ok = raw_rpc(
        "tools/call",
        json!({
            "name": "audio_waveform",
            "arguments": {
                "action": "trim_silence",
                "source": source_text,
                "output": direct_out,
                "silence_threshold_db": -45.0,
                "min_silence_ms": 100,
                "keep_padding_ms": 15,
                "aac_bitrate_kbps": 160,
                "output_format": "mp3",
                "output_folder": sub_folder,
            }
        }),
    );
    assert_eq!(direct_ok["result"]["isError"], false, "{direct_ok}");
    let landed = sub_folder.join("direct_trimmed.mp3");
    assert!(landed.is_file(), "expected output in output_folder");
    verify_with_ffprobe_and_ffmpeg(&landed, "mp3", "mp3", RATE, 1, 2.9);
}

#[test]
fn ringtone_seconds_upper_bound_and_blank_dotted_output_folder_refused_e2e() {
    let dir = ScratchDir::new("ringtone-upper-bound-and-blank-folder");
    let source = dir.join("tone.wav");
    write_wav16(&source, &tone(440.0, RATE as usize * 3, 0.5));
    let source_text = source.to_str().unwrap();

    // Generate a pure-Rust MP3 fixture via the product's own exporter so this test runs on any host.
    let mp3_source = dir.join("tone_src.mp3");
    cli(
        dir.path(),
        &[
            "--audio-waveform",
            &json!({
                "action": "export",
                "source": source_text,
                "output": mp3_source,
                "output_format": "mp3",
            })
            .to_string(),
        ],
    );
    assert!(mp3_source.is_file());
    let mp3_source_text = mp3_source.to_str().unwrap();

    // Seed studio.json with valid boundary settings so rejected writes can be proven non-mutating.
    cli(
        dir.path(),
        &["--settings-set", "audio_waveform.ringtone_seconds=600"],
    );
    let valid_folder = dir.join("configured_out_folder");
    cli(
        dir.path(),
        &[
            "--settings-set",
            &format!("audio_waveform.output_folder={}", valid_folder.display()),
        ],
    );
    cli(
        dir.path(),
        &["--settings-set", r#"audio_waveform={"ringtone_seconds":600}"#],
    );
    let studio_path = dir.join("studio.json");
    let guarded_studio_bytes = fs::read(&studio_path).expect("studio.json created");

    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir.path())
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut ready = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let raw_rpc = |method: &str, params: Value| -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    // 1. MCP `tools/list` advertises `ringtone_seconds` `exclusiveMinimum: 0, maximum: 600`.
    let tools_resp = raw_rpc("tools/list", json!({}));
    let wf_tool = tools_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_waveform")
        .expect("audio_waveform present in tools/list");
    let ring_prop = &wf_tool["inputSchema"]["properties"]["ringtone_seconds"];
    assert_eq!(ring_prop["type"], "number");
    assert_eq!(ring_prop["exclusiveMinimum"], 0);
    assert_eq!(ring_prop["maximum"], 600);

    // 2. JSON `operation_defaults.audio_waveform` across all 3 settings write surfaces
    //    (CLI `--settings-set`, MCP `settings_set`, dotted `settings.set`) rejects 600.01 / 1e20 / 1e308.
    for bad_json_default in [
        r#"{"ringtone_seconds":600.01}"#,
        r#"{"ringtone_seconds":1e20}"#,
        r#"{"ringtone_seconds":1e308}"#,
    ] {
        let cli_res = cli_status(
            dir.path(),
            &["--settings-set", &format!("audio_waveform={bad_json_default}")],
        );
        assert!(
            !cli_res.0 && !cli_res.2.contains("panicked at"),
            "CLI --settings-set must reject audio_waveform={bad_json_default}: {cli_res:?}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let mcp_res = raw_rpc(
            "tools/call",
            json!({
                "name": "settings_set",
                "arguments": {"key": "audio_waveform", "value": bad_json_default}
            }),
        );
        assert_eq!(
            mcp_res["result"]["isError"], true,
            "MCP settings_set must reject audio_waveform={bad_json_default}: {mcp_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let dotted_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform", "value": bad_json_default}),
        );
        assert!(
            dotted_res.get("error").is_some(),
            "dotted settings.set must reject audio_waveform={bad_json_default}: {dotted_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);
    }

    // 3. Dotted `audio_waveform.ringtone_seconds` across all 3 settings write surfaces
    //    rejects 0 / -5 / 600.01 / 1e20 / 1e308 / NaN / inf / -inf without mutating studio.json.
    for bad_ring_str in ["0", "-5", "600.01", "1e20", "1e308", "NaN", "inf", "-inf"] {
        let cli_res = cli_status(
            dir.path(),
            &[
                "--settings-set",
                &format!("audio_waveform.ringtone_seconds={bad_ring_str}"),
            ],
        );
        assert!(
            !cli_res.0 && !cli_res.2.contains("panicked at"),
            "CLI --settings-set must cleanly reject audio_waveform.ringtone_seconds={bad_ring_str}: {cli_res:?}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let mcp_str_res = raw_rpc(
            "tools/call",
            json!({
                "name": "settings_set",
                "arguments": {"key": "audio_waveform.ringtone_seconds", "value": bad_ring_str}
            }),
        );
        assert_eq!(
            mcp_str_res["result"]["isError"], true,
            "MCP settings_set (string) must reject audio_waveform.ringtone_seconds={bad_ring_str}: {mcp_str_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);
    }

    for bad_ring_num in [json!(0), json!(-5), json!(600.01), json!(1e20), json!(1e308)] {
        let mcp_num_res = raw_rpc(
            "tools/call",
            json!({
                "name": "settings_set",
                "arguments": {"key": "audio_waveform.ringtone_seconds", "value": bad_ring_num}
            }),
        );
        assert_eq!(
            mcp_num_res["result"]["isError"], true,
            "MCP settings_set (number) must reject audio_waveform.ringtone_seconds={bad_ring_num}: {mcp_num_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let dotted_num_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform.ringtone_seconds", "value": bad_ring_num}),
        );
        assert!(
            dotted_num_res.get("error").is_some(),
            "dotted settings.set must reject audio_waveform.ringtone_seconds={bad_ring_num}: {dotted_num_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);
    }

    // 4. Blank / whitespace dotted `audio_waveform.output_folder` rejected across all 3 surfaces.
    for blank_folder in ["", " ", "   ", "\t", " \t\n "] {
        let cli_res = cli_status(
            dir.path(),
            &[
                "--settings-set",
                &format!("audio_waveform.output_folder={blank_folder}"),
            ],
        );
        assert!(
            !cli_res.0 && !cli_res.2.contains("panicked at"),
            "CLI --settings-set must reject blank audio_waveform.output_folder={blank_folder:?}: {cli_res:?}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let mcp_res = raw_rpc(
            "tools/call",
            json!({
                "name": "settings_set",
                "arguments": {"key": "audio_waveform.output_folder", "value": blank_folder}
            }),
        );
        assert_eq!(
            mcp_res["result"]["isError"], true,
            "MCP settings_set must reject blank audio_waveform.output_folder={blank_folder:?}: {mcp_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);

        let dotted_res = raw_rpc(
            "settings.set",
            json!({"key": "audio_waveform.output_folder", "value": blank_folder}),
        );
        assert!(
            dotted_res.get("error").is_some(),
            "dotted settings.set must reject blank audio_waveform.output_folder={blank_folder:?}: {dotted_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), guarded_studio_bytes);
    }

    // Reset ringtone_seconds to 1.5s for operation runs.
    let reset_json_ok = raw_rpc(
        "settings.set",
        json!({"key": "audio_waveform", "value": "{}"}),
    );
    assert!(reset_json_ok.get("result").is_some(), "{reset_json_ok}");
    let set_ring_ok = raw_rpc(
        "settings.set",
        json!({"key": "audio_waveform.ringtone_seconds", "value": 1.5}),
    );
    assert!(set_ring_ok.get("result").is_some(), "{set_ring_ok}");

    // 5. Direct CLI `--audio-waveform` and `--serve` RPC (`tools/call` direct, `input` object,
    //    `input` JSON string, and direct method `audio_waveform`) with `ringtone_seconds: 1e20`,
    //    `1e308`, `600.01`, and `start_seconds: 1e20` / `1e308` on both WAV and MP3 sources
    //    return clean refusals with ZERO panics and write no output files.
    for (idx, bad_op) in [
        json!({"action": "ringtone", "source": source_text, "output": dir.join("ov1.wav"), "ringtone_seconds": 1e20}),
        json!({"action": "ringtone", "source": source_text, "output": dir.join("ov2.wav"), "ringtone_seconds": 1e308}),
        json!({"action": "ringtone", "source": source_text, "output": dir.join("ov3.wav"), "ringtone_seconds": 600.01}),
        json!({"action": "ringtone", "source": mp3_source_text, "output": dir.join("ov4.mp3"), "output_format": "mp3", "ringtone_seconds": 1e20}),
        json!({"action": "ringtone", "source": mp3_source_text, "output": dir.join("ov5.mp3"), "output_format": "mp3", "ringtone_seconds": 1e308}),
        json!({"action": "ringtone", "source": source_text, "output": dir.join("ov6.wav"), "start_seconds": 1e20, "ringtone_seconds": 1.0}),
        json!({"action": "ringtone", "source": mp3_source_text, "output": dir.join("ov7.mp3"), "output_format": "mp3", "start_seconds": 1e308, "ringtone_seconds": 1.0}),
    ]
    .into_iter()
    .enumerate()
    {
        let out_name = Path::new(bad_op["output"].as_str().unwrap())
            .file_name()
            .unwrap()
            .to_owned();
        let landed_candidate = valid_folder.join(&out_name);
        let direct_candidate = PathBuf::from(bad_op["output"].as_str().unwrap());

        let cli_st = cli_status(dir.path(), &["--audio-waveform", &bad_op.to_string()]);
        assert!(
            !cli_st.0 && !cli_st.2.contains("panicked at"),
            "overflow case {idx} must fail cleanly on CLI without panic: {cli_st:?}"
        );
        assert!(!direct_candidate.exists() && !landed_candidate.exists());

        for mcp_args in [
            bad_op.clone(),
            json!({"input": bad_op}),
            json!({"input": bad_op.to_string()}),
        ] {
            let mcp_err = raw_rpc(
                "tools/call",
                json!({"name": "audio_waveform", "arguments": mcp_args}),
            );
            assert_eq!(
                mcp_err["result"]["isError"], true,
                "overflow case {idx} must fail cleanly on MCP ({mcp_args}): {mcp_err}"
            );
            assert!(!direct_candidate.exists() && !landed_candidate.exists());
        }

        let method_err = raw_rpc("audio_waveform", bad_op.clone());
        assert!(
            method_err.get("error").is_some(),
            "overflow case {idx} must fail cleanly on direct RPC method: {method_err}"
        );
        assert!(!direct_candidate.exists() && !landed_candidate.exists());
    }

    // Confirm `--serve` survived all overflow refusals and cuts a valid ringtone cleanly.
    let survive_out = dir.join("survived_ringtone.wav");
    let survive_ok = raw_rpc(
        "tools/call",
        json!({
            "name": "audio_waveform",
            "arguments": {
                "action": "ringtone",
                "source": source_text,
                "output": survive_out,
                "ringtone_seconds": 1.5,
                "output_format": "wav",
            }
        }),
    );
    assert_eq!(survive_ok["result"]["isError"], false, "{survive_ok}");
    let written_ringtone = valid_folder.join("survived_ringtone.wav");
    assert!(written_ringtone.is_file());
    let analyzed = operation(
        dir.path(),
        json!({"action": "analyze", "source": written_ringtone}),
    );
    assert_eq!(analyzed["sample_rate"], RATE);
    assert!((analyzed["duration_seconds"].as_f64().unwrap() - 1.5).abs() < 0.05);
}
