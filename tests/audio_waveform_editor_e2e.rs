//! End-to-end tests for the audio waveform editor.
//!
//! These drive the compiled `disc-library` binary over the CLI and the
//! `--serve` RPC against real audio files on disk, in an isolated
//! `DISC_LIBRARY_DATA` directory, and check the bytes of the real output
//! files. The fixtures are generated here: a five second monaural wave with
//! two loud tones and a quiet tone between silence, a ten second tone, and
//! four hundred MPEG audio frames. Nothing is mocked and no test-only
//! shortcut reaches into the product.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const RATE: u32 = 48_000;

/// A fresh data directory for one test, so settings never leak between tests.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!("audio-waveform-e2e-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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

// ---------------------------------------------------------------------------
// Fixtures: real audio bytes written to real files.
// ---------------------------------------------------------------------------

/// A tone of the given frequency, amplitude and length, quantised to 16 bit.
fn tone(freq: f64, frames: usize, amplitude: f32) -> Vec<i16> {
    (0..frames)
        .map(|index| {
            let angle = 2.0 * std::f64::consts::PI * freq * index as f64 / RATE as f64;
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

/// Write sixteen bit monaural PCM wave bytes.
fn write_wav16(path: &Path, samples: &[i16]) {
    let bytes = samples.len() * 2;
    let mut data = Vec::with_capacity(bytes + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&((bytes + 36) as u32).to_le_bytes());
    data.extend_from_slice(b"WAVE");
    data.extend_from_slice(b"fmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&RATE.to_le_bytes());
    data.extend_from_slice(&(RATE * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&(bytes as u32).to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).unwrap();
}

/// Four hundred MPEG-1 layer III frames: 44.1 kHz, 128 kbit, stereo, 417
/// bytes each. The product reads them frame for frame, so the payload is
/// filler; the headers are the real thing.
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

/// Parse a wave file the way a player would: the format of the sound and
/// the sound itself.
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

/// The body of the first box of the given kind at this level of a file.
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

/// The size of the first box of the given kind at this level of a file.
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

/// Analyze measures a real decoded file: the rate, the channels, the frames
/// and the loudness of the sound that is really there.
#[test]
fn analyze_measures_a_real_decoded_file() {
    let dir = scratch("analyze");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let result = operation(&dir, json!({"action": "analyze", "source": source}));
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
        let value = measurement[key].as_f64().unwrap_or_else(|| panic!("{key} is absent"));
        assert!(value.is_finite(), "{key} is not finite");
    }
    // The loudest sample is the 0.8 tone, near -1.94 dB full scale.
    let peak = measurement["sample_peak_dbfs"].as_f64().unwrap();
    assert!(peak > -2.5 && peak < -1.5, "the peak reads {peak} dB");
}

/// Analyze reports the frame structure of MPEG audio, which holds no
/// decoded samples to measure.
#[test]
fn analyze_reports_the_frame_structure_of_mpeg_audio() {
    let dir = scratch("analyze-mpeg");
    let source = dir.join("tone.mp3");
    fs::write(&source, mpeg_frames(400)).unwrap();

    let result = operation(&dir, json!({"action": "analyze", "source": source}));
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

/// Regions finds the two loud tones and keeps the silence around them with
/// the padding the settings name.
#[test]
fn regions_find_the_sound_and_the_silence() {
    let dir = scratch("regions");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let result = operation(&dir, json!({"action": "regions", "source": source}));
    assert_eq!(result["settings"]["silence_threshold_db"], -40.0);
    assert_eq!(result["settings"]["min_silence_ms"], 120.0);
    assert_eq!(result["settings"]["keep_padding_ms"], 25.0);

    let sound = result["sound_regions"].as_array().unwrap();
    // The quiet 880 Hz tone sits below the -40 dB threshold, so only the two
    // loud tones carry sound.
    assert_eq!(sound.len(), 2, "the sound regions are {sound:?}");
    for region in sound {
        let duration = region["duration_seconds"].as_f64().unwrap();
        assert!((duration - 1.0).abs() < 5e-3, "a sound region holds {duration} s");
    }

    // Eight kept parts: the two tones and the six one-sided margins of the
    // four silence spans, each margin the 25 ms the settings name.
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

/// The silence threshold setting changes what counts as sound: at -60 dB the
/// quiet tone becomes sound, and at full scale nothing is sound at all.
#[test]
fn the_threshold_setting_changes_what_counts_as_sound() {
    let dir = scratch("threshold");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let rejected = cli_status(&dir, &["--settings-set", "audio_waveform.silence_threshold_db=5"]);
    assert!(!rejected.0);
    assert!(
        rejected.2.contains("the level must not be above full scale"),
        "the rejection reads {:?}",
        rejected.2
    );

    cli(&dir, &["--settings-set", "audio_waveform.silence_threshold_db=-60"]);
    let held = cli(&dir, &["--settings-get", "audio_waveform.silence_threshold_db"]);
    assert_eq!(held["value"].as_f64().unwrap(), -60.0);

    let result = operation(&dir, json!({"action": "regions", "source": source}));
    assert_eq!(result["settings"]["silence_threshold_db"], -60.0);
    let sound = result["sound_regions"].as_array().unwrap();
    // The quiet tone now carries sound, broken into many short runs by its
    // own zero crossings; the two loud tones remain single regions.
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

    cli(&dir, &["--settings-set", "audio_waveform.silence_threshold_db=0"]);
    let silent = operation(&dir, json!({"action": "regions", "source": source}));
    assert_eq!(silent["sound_regions"].as_array().unwrap().len(), 0);
}

/// The minimum silence setting changes what gets trimmed: with three
/// seconds of minimum silence no span is long enough to remove.
#[test]
fn the_min_silence_setting_changes_what_gets_trimmed() {
    let dir = scratch("min-silence");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());

    let rejected = cli_status(&dir, &["--settings-set", "audio_waveform.min_silence_ms=-1"]);
    assert!(!rejected.0);
    assert!(
        rejected.2.contains("the value must not be below zero"),
        "the rejection reads {:?}",
        rejected.2
    );

    cli(&dir, &["--settings-set", "audio_waveform.min_silence_ms=3000"]);
    let regions = operation(&dir, json!({"action": "regions", "source": source}));
    assert_eq!(regions["settings"]["min_silence_ms"], 3000.0);
    let kept = regions["kept_regions"].as_array().unwrap();
    assert_eq!(kept.len(), 5, "the kept regions are {kept:?}");
    let kept_seconds: f64 = kept
        .iter()
        .map(|part| part["duration_seconds"].as_f64().unwrap())
        .sum();
    assert!((kept_seconds - 5.0).abs() < 5e-3, "the kept sound holds {kept_seconds} s");

    let output = dir.join("kept.wav");
    let result = operation(
        &dir,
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
}

/// Trim silence removes the long silences and keeps the padding, and the
/// output holds exactly the samples the kept regions name.
#[test]
fn trim_silence_writes_exactly_the_kept_sound() {
    let dir = scratch("trim");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);
    let output = dir.join("trimmed.wav");

    let result = operation(
        &dir,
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

    // The kept parts: the 25 ms margins around each silence span and the two
    // loud tones, each stretched one frame by the three frame window.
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
}

/// Cut takes a real span of time out of the file and writes those samples.
#[test]
fn cut_takes_a_real_span_of_time() {
    let dir = scratch("cut");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);
    let output = dir.join("cut.wav");

    let result = operation(
        &dir,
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
}

/// The ringtone cuts the window the settings ask for, from the real file.
#[test]
fn ringtone_cuts_the_window_the_settings_ask_for() {
    let dir = scratch("ringtone");
    let source = dir.join("tone.wav");
    let samples = tone_samples();
    write_wav16(&source, &samples);

    // The default length is longer than the source, so the whole sound is
    // the ringtone.
    let whole = dir.join("whole.wav");
    let result = operation(
        &dir,
        json!({"action": "ringtone", "source": source, "output": whole}),
    );
    assert_eq!(result["frames"], 480_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(result["window"]["start_seconds"], 0.0);
    assert!((result["window"]["duration_seconds"].as_f64().unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(read_wav_out(&whole).data, f32_bytes(&samples));

    // The setting shortens the window to two seconds.
    cli(&dir, &["--settings-set", "audio_waveform.ringtone_seconds=2"]);
    let short = dir.join("short.wav");
    let result = operation(
        &dir,
        json!({"action": "ringtone", "source": source, "output": short}),
    );
    assert_eq!(result["frames"], 96_000);
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    let start = result["window"]["start_seconds"].as_f64().unwrap();
    let start_frame = (start * RATE as f64).round() as usize;
    assert!(start_frame + 96_000 <= samples.len());
    assert_eq!(read_wav_out(&short).data, f32_bytes(&samples[start_frame..start_frame + 96_000]));
}

/// Export writes a real MP4 holding a real low-complexity AAC track.
#[test]
fn export_writes_a_real_m4a_with_aac_sound() {
    let dir = scratch("export-m4a");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let output = dir.join("voice.m4a");

    let result = operation(
        &dir,
        json!({
            "action": "export",
            "source": source,
            "output": output,
            "output_format": "m4a",
        }),
    );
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
    // Walk the track the way a player does.
    let mdia = child_box(trak, b"mdia").unwrap();
    let handler = child_box(mdia, b"hdlr").expect("the media holds no handler");
    assert_eq!(&handler[8..12], b"soun");
    let minf = child_box(mdia, b"minf").unwrap();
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
    // The low-complexity configuration of a 48 kHz monaural track.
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
}

/// The output folder and output format settings move the file and choose the
/// container, and the extension must name the container.
#[test]
fn the_folder_and_format_settings_move_and_choose_the_output() {
    let dir = scratch("folder");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let folder = dir.join("made");

    cli(&dir, &["--settings-set", &format!("audio_waveform.output_folder={}", folder.display())]);
    cli(&dir, &["--settings-set", "audio_waveform.output_format=m4a"]);

    let mismatched = cli_status(
        &dir,
        &[
            "--audio-waveform",
            &json!({"action": "export", "source": source, "output": dir.join("bad.wav")}).to_string(),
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
        &dir,
        json!({"action": "export", "source": source, "output": output}),
    );
    assert_eq!(result["codec"], "aac-lc");
    let moved = folder.join("voice.m4a");
    assert!(moved.exists(), "the file was not moved into the folder");
    assert!(!output.exists(), "the file was left beside the source");
    let bytes = fs::read(&moved).unwrap();
    assert!(child_box(&bytes, b"ftyp").is_some());
    assert!(child_box(&bytes, b"mdat").is_some());
}

/// MPEG audio is cut frame for frame: the cut, the ringtone and the export
/// all carry whole frames, and the export carries the source exactly.
#[test]
fn mpeg_audio_is_cut_frame_for_frame() {
    let dir = scratch("mpeg");
    let source = dir.join("tone.mp3");
    let bytes = mpeg_frames(400);
    fs::write(&source, &bytes).unwrap();
    cli(&dir, &["--settings-set", "audio_waveform.output_format=mp3"]);
    cli(&dir, &["--settings-set", "audio_waveform.ringtone_seconds=2"]);

    // Regions and trim need decoded samples, which MPEG audio does not hold.
    let regions = cli_status(
        &dir,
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

    // The cut takes whole frames: 1.0 s to 3.0 s is frames 38 to 114.
    let cut = dir.join("cut.mp3");
    let result = operation(
        &dir,
        json!({
            "action": "cut",
            "source": source,
            "output": cut,
            "start_seconds": 1.0,
            "end_seconds": 3.0,
        }),
    );
    assert_eq!(result["frames"], 77 * 1152);
    assert!((result["duration_seconds"].as_f64().unwrap() - 2.011_428_6).abs() < 1e-4);
    assert!((result["start_seconds"].as_f64().unwrap() - 0.992_653_1).abs() < 1e-4);
    let cut_bytes = fs::read(&cut).unwrap();
    assert_eq!(cut_bytes.len(), 77 * 417);
    assert_eq!(&cut_bytes[0..4], &bytes[38 * 417..38 * 417 + 4]);
    // Every byte of the output is a real frame of the same stream.
    let mut at = 0;
    let mut held = 0;
    while at < cut_bytes.len() {
        let frame = audio_waveform_frame(&cut_bytes[at..]);
        assert!(frame.is_some(), "a frame at {at} is malformed");
        at += frame.unwrap();
        held += 1;
    }
    assert_eq!(held, 77);

    // The ringtone is the first two seconds, frame for frame.
    let ring = dir.join("ring.mp3");
    let result = operation(&dir, json!({"action": "ringtone", "source": source, "output": ring}));
    assert_eq!(result["frames"], 77 * 1152);
    assert!((result["window"]["duration_seconds"].as_f64().unwrap() - 2.011_428_6).abs() < 1e-4);
    assert_eq!(fs::read(&ring).unwrap(), bytes[0..77 * 417]);

    // The export carries the whole source, byte for byte.
    let whole = dir.join("whole.mp3");
    operation(&dir, json!({"action": "export", "source": source, "output": whole}));
    assert_eq!(fs::read(&whole).unwrap(), bytes);

    // An MPEG source under a wave format is refused: the frame-for-frame
    // export writes mp3 only.
    cli(&dir, &["--settings-set", "audio_waveform.output_format=wav"]);
    let refused = cli_status(
        &dir,
        &[
            "--audio-waveform",
            &json!({"action": "export", "source": source, "output": dir.join("whole.wav")}).to_string(),
        ],
    );
    assert!(!refused.0);
    assert!(
        refused.2.contains("must be mp3"),
        "the rejection reads {:?}",
        refused.2
    );
}

/// The serve endpoint runs the same operation over RPC, with the same
/// settings and the same real output bytes.
#[test]
fn the_serve_endpoint_runs_the_same_operation() {
    let dir = scratch("serve");
    let source = dir.join("voice.wav");
    let samples = voice_samples();
    write_wav16(&source, &samples);

    // The headless server starts only when MCP is enabled in the saved
    // configuration, which Config reads from the tenth line of the settings
    // file. A fresh directory holds none, so write one that turns it on.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let addr = format!("127.0.0.1:{port}");
    let mut server = Server(
        process(&dir)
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
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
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
    assert_eq!(read_wav_out(&output).data, f32_bytes(&samples[24_000..72_000]));

    let missing = rpc(
        "tools/call",
        json!({"name": "audio_waveform", "arguments": {"input": json!({"action": "analyze", "source": dir.join("absent.wav").to_str().unwrap()}).to_string()}}),
    );
    assert_eq!(missing["isError"], true);

    server.0.kill().unwrap();
    let _ = server.0.wait();
}

/// The CLI refuses bad requests before any file is read.
#[test]
fn the_cli_refuses_bad_requests() {
    let dir = scratch("refusals");
    let source = dir.join("voice.wav");
    write_wav16(&source, &voice_samples());
    let source_text = source.to_str().unwrap();

    let unknown = cli_status(
        &dir,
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
        &dir,
        &[
            "--audio-waveform",
            &json!({"action": "cut", "source": source_text, "start_seconds": 0.0, "end_seconds": 1.0}).to_string(),
        ],
    );
    assert!(!no_output.0);
    assert!(
        no_output.2.contains("Missing output"),
        "the rejection reads {:?}",
        no_output.2
    );

    let no_source = cli_status(&dir, &["--audio-waveform", &json!({"action": "analyze"}).to_string()]);
    assert!(!no_source.0);
    assert!(
        no_source.2.contains("Missing source"),
        "the rejection reads {:?}",
        no_source.2
    );

    let same_path = cli_status(
        &dir,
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

/// One frame of an MPEG stream: its length, or None when it is malformed.
fn audio_waveform_frame(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 4 || bytes[0] != 0xFF || (bytes[1] & 0xE0) != 0xE0 {
        return None;
    }
    let header = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let bitrate = ((header >> 12) & 0xF) as usize;
    let rate = ((header >> 10) & 0x3) as usize;
    if bitrate == 0 || bitrate == 15 || rate == 3 {
        return None;
    }
    const BITRATES: [u32; 14] = [
        32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ];
    const RATES: [u32; 3] = [44_100, 48_000, 32_000];
    let length = (144 * BITRATES[bitrate - 1] * 1000 / RATES[rate]) as usize
        + (((header >> 9) & 1) as usize);
    if length == 0 || length > bytes.len() {
        return None;
    }
    Some(length)
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}