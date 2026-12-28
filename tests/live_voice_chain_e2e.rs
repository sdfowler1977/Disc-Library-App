//! The live voice chain over a real file.
//!
//! The shipped binary reads a programme, runs the chain over it and writes
//! the programme back. The test measures the file that came out, so the
//! chain is measured by what it did and not by what it says about itself.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

const RATE: u32 = 48_000;
const CHANNELS: usize = 1;
// The ride of a preset follows its target with a time constant of its own,
// so the fixture runs long enough for the ride to settle before the stretch
// the test measures.
const SECONDS: f64 = 9.0;

/// The level of the room the talker sits in.
const ROOM_TONE: f64 = 0.001;

/// The level of the talker's voice.
const VOICE: f64 = 0.08;

/// The phrases the talker speaks, in seconds from the start of the file. The
/// last one runs to the end, so the stretch the test measures holds the
/// voice and not the room.
const PHRASES: [(f64, f64); 4] = [(0.60, 1.45), (1.75, 2.60), (2.90, 3.75), (4.05, SECONDS)];

/// The stretch of room the file opens with, in seconds.
const LEAD_IN: (f64, f64) = (0.05, 0.55);

/// The stretch of voice the file ends with, in seconds.
const SPEECH: (f64, f64) = (4.05, 4.95);

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join("live-voice-chain-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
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
// The fixture: a talker in a room, written as a wave the product can read.
// ---------------------------------------------------------------------------

/// A generator that gives the same numbers on every run, so the room is the
/// same room on every machine.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }

    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// The talker's voice: a stack of harmonics under a syllable envelope.
fn voice(time: f64) -> f64 {
    const HARMONICS: [(usize, f64); 7] = [
        (1, 1.0),
        (2, 0.5),
        (3, 0.33),
        (4, 0.25),
        (5, 0.2),
        (6, 0.16),
        (7, 0.12),
    ];
    let mut value = 0.0;
    for (harmonic, weight) in HARMONICS {
        value += weight * (std::f64::consts::TAU * 180.0 * harmonic as f64 * time).sin();
    }
    value * (0.55 + 0.45 * (std::f64::consts::TAU * 4.0 * time).sin())
}

/// The programme: a talker in a room, in the order the talker speaks.
fn programme() -> Vec<f64> {
    let frames = (RATE as usize) * SECONDS as usize;
    let mut noise = Lcg::new(0x5eed_1234_9abc_def0);
    let mut samples = Vec::with_capacity(frames);
    for index in 0..frames {
        let time = index as f64 / RATE as f64;
        let mut value = noise.next() * ROOM_TONE;
        if PHRASES.iter().any(|(from, to)| time >= *from && time < *to) {
            value += VOICE * voice(time);
        }
        samples.push(value);
    }
    samples
}

/// Write the programme as a wave the product reads back.
fn write_wav(path: &Path, samples: &[f64]) {
    write_wav_at_rate(path, samples, RATE);
}

fn write_wav_at_rate(path: &Path, samples: &[f64], rate: u32) {
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * CHANNELS as u32 * 2).to_le_bytes());
    data.extend_from_slice(&(CHANNELS as u16 * 2).to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        data.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

/// Read the wave the product wrote: the rate, the channels and the samples.
fn read_wav(path: &Path) -> (u32, usize, Vec<f64>) {
    let bytes = fs::read(path).expect("the output wave is written");
    assert_eq!(&bytes[0..4], b"RIFF", "the output is a wave file");
    assert_eq!(&bytes[8..12], b"WAVE", "the output is a wave file");
    let mut rate = 0u32;
    let mut channels = 0usize;
    let mut bits = 0u16;
    let mut format = 0u16;
    let mut body: Option<(usize, usize)> = None;
    let mut cursor = 12usize;
    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let start = cursor + 8;
        let end = start + size;
        match id {
            b"fmt " => {
                format = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
                channels = u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]) as usize;
                rate = u32::from_le_bytes([
                    bytes[start + 4],
                    bytes[start + 5],
                    bytes[start + 6],
                    bytes[start + 7],
                ]);
                bits = u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]);
            }
            b"data" => body = Some((start, end)),
            _ => {}
        }
        cursor = end + (end & 1);
    }
    let (start, end) = body.expect("the output wave carries its samples");
    assert_eq!(format, 3, "the output wave is a float wave");
    assert_eq!(bits, 32, "the output wave carries float samples");
    let mut samples = Vec::with_capacity((end - start) / 4);
    let mut at = start;
    while at + 4 <= end {
        let bits = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        samples.push(f32::from_bits(bits) as f64);
        at += 4;
    }
    (rate, channels, samples)
}

/// The level of a stretch of the programme, in decibels.
fn level_db(samples: &[f64], from: f64, to: f64) -> f64 {
    let start = (from * RATE as f64).round() as usize;
    let end = (to * RATE as f64).round() as usize;
    let start = start.min(samples.len());
    let end = end.min(samples.len()).max(start);
    let stretch = &samples[start..end];
    let sum: f64 = stretch.iter().map(|sample| sample * sample).sum();
    let rms = (sum / stretch.len().max(1) as f64).sqrt();
    20.0 * rms.max(1e-12).log10()
}

// ---------------------------------------------------------------------------
// The chain itself.
// ---------------------------------------------------------------------------

/// Run the chain over the fixture with the given preset and hand back what
/// the binary answered and what it wrote.
fn run(scratch: &Scratch, preset: &str) -> (Value, (u32, usize, Vec<f64>)) {
    let source = scratch.path().join("talk.wav");
    let output = scratch.path().join(format!("talk-{preset}.wav"));
    write_wav(&source, &programme());
    let request = serde_json::json!({
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "format": "wav",
        "voice_preset": preset,
    });
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .arg("--live-voice-chain")
        .arg(request.to_string())
        .env("DISC_LIBRARY_DATA", scratch.data());
    let result = command.output().expect("the chain runs");
    assert!(
        result.status.success(),
        "the chain must run, it answered: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let answer: Value =
        serde_json::from_slice(&result.stdout).expect("the answer the binary gave is json");
    let wave = read_wav(&output);
    (answer, wave)
}

#[test]
fn the_chain_takes_the_room_out_and_keeps_the_voice() {
    let scratch = Scratch::new("room");
    let input = programme();
    let (answer, (rate, channels, output)) = run(&scratch, "podcast");

    assert_eq!(rate, RATE, "the programme keeps its rate");
    assert_eq!(channels, CHANNELS, "the programme keeps its channels");
    assert_eq!(
        answer["frames"].as_u64(),
        Some(input.len() as u64),
        "the programme keeps its length, so it stays in step with the picture"
    );
    assert_eq!(output.len(), input.len(), "the output holds every frame");

    let room_in = level_db(&input, LEAD_IN.0, LEAD_IN.1);
    let room_out = level_db(&output, LEAD_IN.0, LEAD_IN.1);
    assert!(
        room_out < room_in - 6.0,
        "the room must come down, it went from {room_in:.1} dB to {room_out:.1} dB"
    );

    let voice_in = level_db(&input, SPEECH.0, SPEECH.1);
    let voice_out = level_db(&output, SPEECH.0, SPEECH.1);
    assert!(
        voice_out > voice_in - 1.0,
        "the voice must stay, it went from {voice_in:.1} dB to {voice_out:.1} dB"
    );

    // The signal to noise ratio is what the chain is for.
    let before = voice_in - room_in;
    let after = voice_out - room_out;
    assert!(
        after > before + 6.0,
        "the voice must stand clear of the room, the ratio went from {before:.1} dB to {after:.1} dB"
    );
}

#[test]
fn the_chain_holds_the_ceiling_of_the_preset() {
    let scratch = Scratch::new("ceiling");
    let (answer, (_, _, output)) = run(&scratch, "podcast");

    let ceiling = 10f64.powf(-1.0 / 20.0);
    let peak = output.iter().fold(0.0f64, |peak, s| peak.max(s.abs()));
    assert!(
        peak <= ceiling * 1.02,
        "the ceiling must hold, the loudest sample was {peak:.4} against a ceiling of {ceiling:.4}"
    );

    let track = &answer["detail"]["tracks"][0];
    let measured = track["true_peak_dbtp"]
        .as_f64()
        .expect("the answer names the true peak");
    assert!(
        measured <= -0.9,
        "the answer must state the peak of the programme, it stated {measured:.1} dBTP"
    );
}

#[test]
fn the_answer_names_what_the_chain_did() {
    let scratch = Scratch::new("answer");
    let (answer, _) = run(&scratch, "podcast");

    let detail = &answer["detail"];
    assert_eq!(detail["voice_preset"], "podcast");
    assert_eq!(detail["target_lufs"], -16.0);
    assert_eq!(detail["ceiling_dbtp"], -1.0);
    assert_eq!(detail["suppression_enabled"], true);
    assert_eq!(detail["de_esser_enabled"], true);
    assert_eq!(detail["loudness_enabled"], true);

    let tracks = detail["tracks"]
        .as_array()
        .expect("the answer names the tracks it ran on");
    assert_eq!(tracks.len(), 1, "the fixture holds one track");
    let track = &tracks[0];
    for field in [
        "noise_floor_db",
        "noise_reduction_db",
        "momentary_lufs",
        "short_term_lufs",
        "ride_db",
        "limiter_db",
        "true_peak_dbtp",
        "limiter_peak_dbtp",
        "sibilance_db",
        "latency_samples",
    ] {
        assert!(track[field].is_number(), "the answer must name {field}");
    }

    let lufs = track["short_term_lufs"]
        .as_f64()
        .expect("the answer names the loudness");
    assert!(
        (lufs + 16.0).abs() < 2.0,
        "the programme must be ridden to the target of the preset, it sits at {lufs:.1} LUFS"
    );
    let reduction = track["noise_reduction_db"]
        .as_f64()
        .expect("the answer names the reduction");
    assert!(
        reduction > 0.0,
        "the answer must state how much room was taken out, it stated {reduction:.1} dB"
    );
}

#[test]
fn every_preset_rides_the_programme_to_its_own_loudness() {
    let scratch = Scratch::new("presets");
    let mut levels: Vec<(String, f64)> = Vec::new();
    for preset in ["podcast", "streaming", "broadcast"] {
        let (answer, (_, _, output)) = run(&scratch, preset);
        let track = &answer["detail"]["tracks"][0];
        let lufs = track["short_term_lufs"]
            .as_f64()
            .expect("the answer names the loudness");
        let target = answer["detail"]["target_lufs"]
            .as_f64()
            .expect("the answer names the target");
        assert!(
            (lufs - target).abs() < 2.0,
            "the {preset} preset must ride the programme to {target:.1} LUFS, it sits at {lufs:.1}"
        );
        levels.push((preset.to_owned(), level_db(&output, SPEECH.0, SPEECH.1)));
    }

    let podcast = levels
        .iter()
        .find(|(preset, _)| preset == "podcast")
        .expect("the podcast preset ran")
        .1;
    let broadcast = levels
        .iter()
        .find(|(preset, _)| preset == "broadcast")
        .expect("the broadcast preset ran")
        .1;
    let difference = podcast - broadcast;
    assert!(
        (difference - 7.0).abs() < 2.0,
        "the broadcast preset must sit seven decibels under the podcast preset, it sits {difference:.1} decibels under it"
    );
}

#[test]
fn bypass_preserves_the_wave_and_reports_its_actual_peak() {
    let scratch = Scratch::new("bypass");
    let (answer, (rate, channels, output)) = run(&scratch, "off");
    assert_eq!((rate, channels), (RATE, CHANNELS));
    let input = programme();
    assert_eq!(output.len(), input.len());
    for (actual, value) in output.iter().zip(input) {
        assert!((actual - (value * 32767.0).round() / 32768.0).abs() < 1.0e-6);
    }
    let measured = answer["detail"]["tracks"][0]["true_peak_dbtp"]
        .as_f64()
        .unwrap();
    let sample_peak = output.iter().copied().map(f64::abs).fold(0.0, f64::max);
    assert!(measured < -1.0 && measured >= 20.0 * sample_peak.log10() - 1e-8);
}

#[test]
fn isolated_binary_handles_narrowband_speech_after_a_scoped_failure() {
    let scratch = Scratch::new("narrowband");
    let isolated = scratch.path().join("program");
    fs::create_dir(&isolated).unwrap();
    let built = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let binary = isolated.join(built.file_name().unwrap());
    fs::copy(built, &binary).unwrap();
    let source = scratch.path().join("speech.wav");
    let output = scratch.path().join("processed.wav");
    let rate = 8_000;
    let speech: Vec<_> = (0..rate)
        .map(|i| VOICE * voice(f64::from(i) / f64::from(rate)))
        .collect();
    write_wav_at_rate(&source, &speech, rate);
    let run = |operation: &str, fields: Value| {
        Command::new(&binary)
            .current_dir(&isolated)
            .env("DISC_LIBRARY_DATA", scratch.data())
            .arg(operation)
            .arg(fields.to_string())
            .output()
            .unwrap()
    };
    let request = serde_json::json!({"source": source, "output": output, "voice_preset":"podcast"});
    let mut invalid = request.clone();
    invalid["voice_de_esser_split_hz"] = 5_500.into();
    let refused = run("--live-voice-chain", invalid);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("voice_de_esser_split_hz"));
    assert!(!output.exists());
    let measured = scratch.path().join("loudness.wav");
    let other = run(
        "--audio-loudness",
        serde_json::json!({"source":source, "output":measured}),
    );
    assert!(
        other.status.success(),
        "{}",
        String::from_utf8_lossy(&other.stderr)
    );
    assert_eq!(read_wav(&measured).2.len(), speech.len());
    let result = run("--live-voice-chain", request);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let answer: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(answer["detail"]["tracks"][0]["de_esser_split_hz"], 3_000.0);
    let (actual_rate, channels, samples) = read_wav(&output);
    assert_eq!(
        (actual_rate, channels, samples.len()),
        (rate, 1, speech.len())
    );
    assert!(samples.iter().all(|s| s.is_finite()));
    assert!(samples.iter().any(|s| s.abs() > 0.01));
}

#[test]
fn the_chain_refuses_a_field_it_does_not_take() {
    let scratch = Scratch::new("refusal");
    let source = scratch.path().join("talk.wav");
    let output = scratch.path().join("talk-refused.wav");
    write_wav(&source, &programme());
    let request = serde_json::json!({
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "voice_preset": "podcast",
        "voice_nonsense": 1,
    });
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .arg("--live-voice-chain")
        .arg(request.to_string())
        .env("DISC_LIBRARY_DATA", scratch.data());
    let result = command.output().expect("the chain runs");
    assert!(
        !result.status.success(),
        "the chain must refuse a field it does not take"
    );
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        message.contains("voice_nonsense"),
        "the refusal must name the field, it said: {message}"
    );
    assert!(
        !output.exists(),
        "the chain must not write a file it refused to make"
    );
}
