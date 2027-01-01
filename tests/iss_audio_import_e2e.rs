//! End-to-end coverage for the Interactive Sound System import operation.
//!
//! Everything here drives the shipped binary, so the command line, the
//! decoder, the shared audio writers and the receipt are exercised together.
//! The ADPCM fixtures are encoded with the same IMA tables the decoder
//! expands, which keeps the expected audio independent of the product.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// IMA ADPCM step sizes, one per step index 0..=88.
const STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// Step-index adjustment per nibble.
const INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&root).unwrap();
        let dir = root.join(format!(
            "iss-import-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn command(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> Value {
        let output = self.command(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn fail(&self, args: &[&str], expected: &str) {
        let output = self.command(args);
        let error = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            !output.status.success() && error.contains(expected),
            "{args:?}: {error}"
        );
    }

    fn import(&self, fields: &Value) -> Value {
        self.ok(&["--iss-audio-import", &fields.to_string()])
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

/// Encode mono samples as IMA adaptive differential pulse-code modulation,
/// the packet encoding the decoder expands. The first sample is the anchor.
fn adpcm(samples: &[i16]) -> Vec<u8> {
    let mut out = vec![0u8; 4 + samples.len()];
    out[0..2].copy_from_slice(&(samples[0] as u16).to_le_bytes());
    out[2..4].copy_from_slice(&0u16.to_le_bytes());
    let mut predictor = i32::from(samples[0]);
    let mut index = 0usize;
    let mut cursor = 4;
    let mut pending: Option<u8> = None;
    for &sample in &samples[1..] {
        let step = STEP_TABLE[index];
        let diff = i32::from(sample) - predictor;
        let sign = if diff < 0 { 8u8 } else { 0u8 };
        let mut magnitude = 0usize;
        let mut best = i64::MAX;
        for candidate in 0..8usize {
            let delta = i64::from(((candidate as i32 * 2 + 1) * step) >> 3);
            let error = (i64::from(diff).abs() - delta).abs();
            if error < best {
                best = error;
                magnitude = candidate;
            }
        }
        let nibble = magnitude as u8 | sign;
        let delta = ((magnitude as i32 * 2 + 1) * step) >> 3;
        predictor = (predictor + if sign != 0 { -delta } else { delta }).clamp(-32768, 32767);
        index = (index as i32 + i32::from(INDEX_TABLE[nibble as usize])).clamp(0, 88) as usize;
        match pending {
            None => pending = Some(nibble),
            Some(low) => {
                out[cursor] = low | (nibble << 4);
                cursor += 1;
                pending = None;
            }
        }
    }
    if let Some(low) = pending {
        out.push(low);
        cursor += 1;
    }
    out.truncate(cursor);
    out
}

/// Wrap a payload in the ten-field textual header. `out_length` is the
/// declared number of frames; zero keeps everything the decoders produce.
fn stream(identifier: &str, channels: usize, rate_divisor: u32, block_size: usize, out_length: usize, payload: &[u8]) -> Vec<u8> {
    let mut bytes = format!(
        "{identifier} {block_size} 010203\x00 {out_length} {} 2 {rate_divisor} 0 1.000 {} ",
        if channels == 1 { 0 } else { 1 },
        payload.len()
    )
    .into_bytes();
    bytes.extend_from_slice(payload);
    bytes
}

/// A short mono tone as sixteen-bit samples.
fn tone(frames: usize) -> Vec<i16> {
    (0..frames)
        .map(|frame| {
            (12_000.0
                * (std::f64::consts::TAU * frame as f64 * 440.0 / 22_050.0).sin()) as i16
        })
        .collect()
}

fn adpcm_stream(frames: usize, out_length: usize) -> Vec<u8> {
    let samples = tone(frames);
    let payload = adpcm(&samples);
    stream(
        "IMA_ADPCM_Sound",
        1,
        2,
        payload.len().max(4),
        out_length,
        &payload,
    )
}

fn pcm_stream(samples: &[i16], out_length: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    stream("PCM_Sound", 1, 2, payload.len().max(4), out_length, &payload)
}

/// Read the samples of a RIFF wave, converting whatever depth it carries.
fn wave(path: &Path) -> (u32, u16, Vec<f32>) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF", "{} is not a wave", path.display());
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut position = 12usize;
    let mut header: Option<(u16, u16, u32)> = None;
    let mut data: &[u8] = &[];
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size = u32::from_le_bytes(bytes[position + 4..position + 8].try_into().unwrap())
            as usize;
        let body = &bytes[position + 8..(position + 8 + size).min(bytes.len())];
        if id == b"fmt " {
            let format = u16::from_le_bytes(body[0..2].try_into().unwrap());
            let channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            header = Some((format, channels, rate));
        } else if id == b"data" {
            data = body;
        }
        position += 8 + size + (size % 2);
    }
    let (format, channels, rate) = header.expect("no fmt chunk");
    let samples: Vec<f32> = match format {
        3 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        1 => data
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes(b.try_into().unwrap())) / 32768.0)
            .collect(),
        other => panic!("unsupported wave format {other}"),
    };
    (rate, channels, samples)
}

#[test]
fn imports_an_adpcm_stream_through_the_library_pipeline() {
    let dir = Scratch::new("adpcm");
    let source = dir.path("voice.iss");
    fs::write(&source, adpcm_stream(512, 512)).unwrap();

    let receipt = dir.import(&json!({"source": "voice.iss", "output": "voice.wav"}));
    assert_eq!(receipt["operation"], "iss_audio_import");
    assert_eq!(receipt["count"], 1);
    let import = &receipt["imports"][0];
    assert_eq!(import["identifier"], "IMA_ADPCM_Sound");
    assert_eq!(import["channels"], 1);
    assert_eq!(import["sample_rate"], 22050);
    assert_eq!(import["format"], "wav");
    assert_eq!(import["imported_frames"], 512);
    assert_eq!(import["source_pcm_bits"], 16);
    assert!(import["bytes"].as_u64().unwrap() > 1024);

    let (rate, channels, samples) = wave(&dir.path("voice.wav"));
    assert_eq!((rate, channels), (22050, 1));
    assert_eq!(samples.len(), 512);
    // Adaptive coding is lossy, but it tracks the tone closely.
    let error: f64 = samples
        .iter()
        .zip(tone(512))
        .map(|(actual, expected)| {
            (f64::from(*actual) - f64::from(expected) / 32768.0).abs()
        })
        .sum();
    let mean_error = error / samples.len() as f64;
    assert!(mean_error < 0.02, "mean error {mean_error}");
}

#[test]
fn a_pcm_stream_imports_sample_for_sample() {
    let dir = Scratch::new("pcm");
    let samples: Vec<i16> = (0..256i16).map(|value| value.wrapping_mul(97)).collect();
    let mut payload = Vec::new();
    for sample in &samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(
        dir.path("raw.iss"),
        stream("PCM_Sound", 1, 2, payload.len(), 256, &payload),
    )
    .unwrap();

    let receipt = dir.import(&json!({"source": "raw.iss", "output": "raw.wav"}));
    assert_eq!(receipt["imports"][0]["identifier"], "PCM_Sound");
    assert_eq!(receipt["imports"][0]["imported_frames"], 256);

    let (_, _, decoded) = wave(&dir.path("raw.wav"));
    assert_eq!(decoded.len(), samples.len());
    for (actual, expected) in decoded.iter().zip(&samples) {
        assert_eq!(
            *actual,
            f32::from(*expected) / 32768.0,
            "the sixteen-bit sample did not survive the import"
        );
    }
}

#[test]
fn a_folder_imports_every_stream_it_holds() {
    let dir = Scratch::new("folder");
    fs::create_dir(dir.path("inbox")).unwrap();
    for (name, frames) in [("b-second.iss", 64usize), ("a-first.iss", 96)] {
        fs::write(dir.path("inbox").join(name), adpcm_stream(frames, frames)).unwrap();
    }
    fs::write(dir.path("inbox").join("notes.txt"), b"not a stream").unwrap();

    let receipt = dir.import(&json!({
        "source": "inbox",
        "output": "library",
        "format": "wav",
    }));
    assert_eq!(receipt["count"], 2);
    // The receipt names the destination the way this filesystem does.
    let names: Vec<String> = receipt["imports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|import| import["output"].as_str().unwrap().replace('\\', "/"))
        .collect();
    assert_eq!(names, vec!["library/a-first.wav", "library/b-second.wav"]);
    for name in ["a-first.wav", "b-second.wav"] {
        let (rate, _, samples) = wave(&dir.path("library").join(name));
        assert_eq!(rate, 22050);
        assert!(!samples.is_empty());
    }
}

#[test]
fn an_existing_destination_is_kept_unless_replacement_is_requested() {
    let dir = Scratch::new("overwrite");
    fs::write(dir.path("voice.iss"), adpcm_stream(128, 128)).unwrap();
    fs::write(dir.path("voice.wav"), b"a file already here").unwrap();

    dir.fail(
        &[
            "--iss-audio-import",
            "voice.iss",
            "voice.wav",
        ],
        "already exists",
    );
    assert_eq!(fs::read(dir.path("voice.wav")).unwrap(), b"a file already here");

    let receipt = dir.ok(&[
        "--iss-audio-import",
        "voice.iss",
        "voice.wav",
        "--overwrite",
    ]);
    assert_eq!(receipt["count"], 1);
    let (rate, _, samples) = wave(&dir.path("voice.wav"));
    assert_eq!((rate, samples.len()), (22050, 128));
}

#[test]
fn the_frame_window_and_the_declared_length_are_honoured() {
    let dir = Scratch::new("window");
    // The decoders append padding past the declared length; trimming it away
    // is the default and disabling it keeps every decoded frame.
    fs::write(dir.path("voice.iss"), adpcm_stream(256, 128)).unwrap();
    let trimmed = dir.import(&json!({"source": "voice.iss", "output": "trimmed.wav"}));
    assert_eq!(trimmed["imports"][0]["imported_frames"], 128);
    assert!(trimmed["imports"][0]["trimmed_frames"].as_u64().unwrap_or_default() > 0);

    let full = dir.import(&json!({
        "source": "voice.iss",
        "output": "full.wav",
        "trim_to_declared": false,
    }));
    assert_eq!(full["imports"][0]["imported_frames"], 256);
    assert_eq!(full["imports"][0]["trimmed_frames"], 0);

    let window = dir.import(&json!({
        "source": "voice.iss",
        "output": "window.wav",
        "start_frame": 10,
        "end_frame": 40,
        "trim_to_declared": false,
    }));
    assert_eq!(window["imports"][0]["imported_frames"], 30);
    assert_eq!(window["imports"][0]["start_frame"], 10);
    assert_eq!(window["imports"][0]["end_frame"], 40);

    let (_, _, samples) = wave(&dir.path("window.wav"));
    assert_eq!(samples.len(), 30);
}

#[test]
fn malformed_and_truncated_streams_are_reported_not_decoded() {
    let dir = Scratch::new("malformed");
    fs::write(dir.path("broken.iss"), b"RIFFxxxxWAVEfmt ").unwrap();
    dir.fail(
        &["--iss-audio-import", "broken.iss", "broken.wav"],
        "IMA_ADPCM_Sound",
    );

    fs::write(dir.path("short.iss"), b"IMA_ADPCM_Sound 8 010203\x00 4 0 1 1 0 1.000 64 ").unwrap();
    dir.fail(
        &["--iss-audio-import", "short.iss", "short.wav"],
        "truncated",
    );

    fs::write(dir.path("odd.iss"), pcm_stream(&[1, 2, 3], 3)).unwrap();
    dir.fail(
        &["--iss-audio-import", "odd.iss", "odd.wav"],
        "odd count",
    );

    dir.fail(
        &["--iss-audio-import", "missing.iss", "missing.wav"],
        "Cannot read source",
    );
    assert!(!dir.path("missing.wav").exists());
}

#[test]
fn the_command_line_carries_every_operational_parameter() {
    let dir = Scratch::new("cli");
    fs::write(dir.path("voice.iss"), adpcm_stream(128, 128)).unwrap();
    let receipt = dir.ok(&[
        "--iss-audio-import",
        "voice.iss",
        "voice.wav",
        "--format",
        "wav",
        "--start-frame",
        "0",
        "--end-frame",
        "128",
        "--trim-to-declared",
        "true",
        "--workers",
        "2",
        "--resource-mode",
        "standard",
    ]);
    assert_eq!(receipt["workers"], 2);
    assert_eq!(receipt["resource_mode"], "standard");
    assert_eq!(receipt["trim_to_declared"], true);
    assert!(receipt["workers_used"].as_u64().unwrap() >= 1);

    dir.fail(
        &["--iss-audio-import", "voice.iss", "voice.wav", "--workers", "many"],
        "Invalid number",
    );
    dir.fail(
        &["--iss-audio-import", "voice.iss", "voice.wav", "--colour", "blue"],
        "Unknown iss_audio_import option",
    );
}

#[test]
fn a_lossy_bitrate_is_refused_for_a_lossless_destination() {
    let dir = Scratch::new("bitrate");
    fs::write(dir.path("voice.iss"), adpcm_stream(64, 64)).unwrap();
    dir.fail(
        &[
            "--iss-audio-import",
            "voice.iss",
            "voice.wav",
            "--bitrate-kbps",
            "192",
        ],
        "bitrate_kbps",
    );
    let receipt = dir.ok(&[
        "--iss-audio-import",
        "voice.iss",
        "voice.mp3",
        "--bitrate-kbps",
        "192",
    ]);
    assert_eq!(receipt["imports"][0]["format"], "mp3");
    assert_eq!(receipt["bitrate_kbps"], 192);
}

#[test]
fn the_published_contract_and_the_saved_preferences_agree() {
    let dir = Scratch::new("contract");
    let help = dir.command(&["--help"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&help.stdout),
        String::from_utf8_lossy(&help.stderr)
    );
    assert!(
        text.contains("--iss-audio-import"),
        "the operation is missing from the command line help"
    );

    // A saved default carries tuning, never a path or a permission.
    let saved = |body: &str| dir.ok(&["--settings-set", &format!("iss_audio_import={body}")]);
    saved(r#"{"format":"wav","workers":4,"trim_to_declared":false}"#);
    dir.fail(
        &["--settings-set", r#"iss_audio_import={"source":"voice.iss"}"#],
        "Cannot save source",
    );
    dir.fail(
        &["--settings-set", r#"iss_audio_import={"overwrite":true}"#],
        "Cannot save overwrite",
    );
    dir.fail(
        &["--settings-set", r#"iss_audio_import={"format":"silk"}"#],
        "Invalid ISS import preference format",
    );

    // The saved tuning is applied when the operation runs.
    fs::write(dir.path("voice.iss"), adpcm_stream(128, 128)).unwrap();
    let receipt = dir.import(&json!({"source": "voice.iss", "output": "saved.wav"}));
    assert_eq!(receipt["workers"], 4);
    assert_eq!(receipt["trim_to_declared"], false);
}