//! End-to-end subtitle alignment against real media.
//!
//! The fixtures are real WAV programmes written by this file and real
//! subtitle documents, the alignment is driven through the command line, the
//! settings and the served RPC surface, and the written files are taken apart
//! by the product's own caption parsers, so the delivered files are proved to
//! carry the timing that went in rather than merely reported to. Every run
//! also proves the source media and the source subtitle file are left exactly
//! as they arrived.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use disc_library::captions_engine::{parse_mcc, parse_scc, parse_srt, parse_vtt};

const RATE: u64 = 48_000;

// ---------------------------------------------------------------------------
// The scratch folder, the command line, and the shapes of the fixtures.
// ---------------------------------------------------------------------------

/// A fresh folder inside the build tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("subtitle-alignment-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// A private settings store for one test.
    fn data(&self) -> PathBuf {
        let dir = self.0.join("data");
        fs::create_dir_all(&dir).expect("the data folder is created");
        dir
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(label: &str) -> Scratch {
    Scratch::new(label)
}

/// The product binary against one settings store, on CPU only.
fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .env("XDG_DATA_HOME", data.join("xdg-data"))
        .env("XDG_CONFIG_HOME", data.join("xdg-config"))
        .env("XDG_CACHE_HOME", data.join("xdg-cache"))
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("LIBVA_DRIVERS_PATH", "/nonexistent");
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Run one alignment request and answer with its JSON summary.
fn operation(data: &Path, request: Value) -> Value {
    let output = command(data, &["--subtitle-alignment", &request.to_string()])
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the request {} succeeds: {}",
        request,
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the request answers with JSON: {e}: {text}"))
}

/// Run one alignment request that must fail, and answer with what it said.
fn operation_fails(data: &Path, request: Value) -> String {
    let output = command(data, &["--subtitle-alignment", &request.to_string()])
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the request {} fails: {}",
        request,
        combined(&output)
    );
    combined(&output)
}

/// Write a little-endian PCM WAV file.
fn write_wav(path: &Path, samples: &[i16], channels: u16, rate: u32) {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    bytes.extend_from_slice(&(channels * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).expect("the fixture WAV is written");
}

/// Synthesize deterministic formant-structured voiced speech (Fant 1960 /
/// Klatt 1980 source-filter model with Peterson & Barney 1952 vowel formants
/// at 680, 1480, and 2580 Hz) into `samples` at sample rate `rate`.
fn fill_voiced_speech_i16(samples: &mut [i16], rate: u32, start_sample: usize, rms_target: f64) {
    let fs = f64::from(rate);
    let biquad = |freq_hz: f64, bw_hz: f64| -> (f64, f64, f64) {
        let r = (-std::f64::consts::PI * bw_hz / fs).exp();
        let a1 = -2.0 * r * (2.0 * std::f64::consts::PI * freq_hz / fs).cos();
        let a2 = r * r;
        (1.0 - r, a1, a2)
    };
    let formants = [
        biquad(680.0, 90.0),
        biquad(1_480.0, 130.0),
        biquad(2_580.0, 180.0),
    ];
    let mut st = [(0.0f64, 0.0f64); 3];
    let mut phase = 0.0f64;
    let mut rng: u64 =
        0x9E37_79B9_7F4A_7C15u64 ^ (start_sample as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut sum_sq = 0.0f64;
    let mut raw = Vec::with_capacity(samples.len());
    for i in 0..samples.len() {
        let t = (start_sample + i) as f64 / fs;
        let f0 = 130.0 + 12.0 * (2.0 * std::f64::consts::PI * 3.5 * t).sin();
        phase += f0 / fs;
        let glottal = if phase >= 1.0 {
            phase -= 1.0;
            1.0
        } else if phase < 0.08 {
            -0.25
        } else {
            0.0
        };
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let noise = (((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5) * 0.25;
        let exc = glottal + noise;
        let mut y = 0.0f64;
        for (k, &(g, a1, a2)) in formants.iter().enumerate() {
            let (y1, y2) = st[k];
            let out = g * exc - a1 * y1 - a2 * y2;
            st[k] = (out, y1);
            y += out;
        }
        sum_sq += y * y;
        raw.push(y);
    }
    let rms = (sum_sq / (samples.len().max(1) as f64)).sqrt().max(1.0e-12);
    let scale = rms_target * 32_767.0 / rms;
    for (dst, val) in samples.iter_mut().zip(raw) {
        *dst = (val * scale).clamp(-32_767.0, 32_767.0).round() as i16;
    }
}

/// A mono programme: silence carrying formant-synthesized voiced speech bursts
/// at the given millisecond spans. Every span starts and ends on a 20 ms
/// analysis frame boundary so controlled synthetic timing fixtures test exact
/// offset, drift, and piecewise alignment math alongside real spoken-audio E2E tests.
fn burst_wav(path: &Path, total_ms: u64, bursts: &[(u64, u64)]) {
    let total = (total_ms * RATE / 1000) as usize;
    let mut samples = vec![0i16; total];
    for (from_ms, to_ms) in bursts {
        let from = (*from_ms * RATE / 1000) as usize;
        let to = ((*to_ms * RATE / 1000) as usize).min(total);
        fill_voiced_speech_i16(&mut samples[from..to], RATE as u32, from, 0.35);
    }
    write_wav(path, &samples, 1, RATE as u32);
}

/// A mono programme carrying pure 440 Hz sinewave bursts (non-speech test fixture).
fn tone_burst_wav(path: &Path, total_ms: u64, bursts: &[(u64, u64)]) {
    let total = (total_ms * RATE / 1000) as usize;
    let mut samples = vec![0i16; total];
    for (from_ms, to_ms) in bursts {
        let from = (*from_ms * RATE / 1000) as usize;
        let to = ((*to_ms * RATE / 1000) as usize).min(total);
        for (index, sample) in samples[from..to].iter_mut().enumerate() {
            let t = (from + index) as f64 / RATE as f64;
            *sample = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 16_384.0).round() as i16;
        }
    }
    write_wav(path, &samples, 1, RATE as u32);
}

/// A silent programme of the same length.
fn silent_wav(path: &Path, total_ms: u64) {
    write_wav(
        path,
        &vec![0i16; (total_ms * RATE / 1000) as usize],
        1,
        RATE as u32,
    );
}

/// One millisecond as the `HH:MM:SS,mmm` time an SRT block carries.
fn srt_time(ms: u64) -> String {
    format!(
        "{:02}:{:02}:{:02},{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1_000 % 60,
        ms % 1_000
    )
}

/// A subtitle document from (start, end, text) cues.
fn srt_text(cues: &[(u64, u64, &str)]) -> String {
    let mut text = String::new();
    for (index, (start, end, line)) in cues.iter().enumerate() {
        text.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            index + 1,
            srt_time(*start),
            srt_time(*end),
            line
        ));
    }
    text
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// The fixtures: real media and real subtitle documents whose true timing this
// file knows, so the delivered files are measured against the truth and not
// against the operation's own report of itself.
// ---------------------------------------------------------------------------

/// A programme whose speech sits 250 ms behind a two-cue subtitle file: the
/// cues are late, so the alignment must find a constant -250 ms offset.
fn constant_offset_pair(dir: &Path) -> (PathBuf, PathBuf) {
    let media = dir.join("movie.wav");
    let subtitles = dir.join("movie.srt");
    burst_wav(&media, 5_000, &[(1_000, 1_300), (3_000, 3_300)]);
    fs::write(
        &subtitles,
        srt_text(&[(1_250, 1_550, "First line"), (3_250, 3_550, "Second line")]),
    )
    .expect("the subtitle fixture is written");
    (media, subtitles)
}

/// A programme whose speech runs one percent slower than its subtitles: the
/// authoring rate was one hundred frames over ninety nine, and the alignment
/// must detect and correct the drift.
fn drift_pair(dir: &Path) -> (PathBuf, PathBuf) {
    let media = dir.join("drift.wav");
    let subtitles = dir.join("drift.srt");
    burst_wav(
        &media,
        10_000,
        &[
            (2_020, 2_320),
            (4_040, 4_340),
            (6_060, 6_360),
            (8_080, 8_380),
        ],
    );
    fs::write(
        &subtitles,
        srt_text(&[
            (2_000, 2_300, "Line one"),
            (4_000, 4_300, "Line two"),
            (6_000, 6_300, "Line three"),
            (8_000, 8_300, "Line four"),
        ]),
    )
    .expect("the subtitle fixture is written");
    (media, subtitles)
}

/// A programme with five seconds of material inserted between two aligned
/// passages: the first four cues sit on their speech, the last four sit five
/// seconds ahead of theirs, and the timeline must split into two segments.
fn two_segment_pair(dir: &Path) -> (PathBuf, PathBuf) {
    let media = dir.join("insertion.wav");
    let subtitles = dir.join("insertion.srt");
    burst_wav(
        &media,
        14_000,
        &[
            (1_000, 1_300),
            (2_000, 2_300),
            (3_000, 3_300),
            (4_000, 4_300),
            (10_000, 10_300),
            (11_000, 11_300),
            (12_000, 12_300),
            (13_000, 13_300),
        ],
    );
    fs::write(
        &subtitles,
        srt_text(&[
            (1_000, 1_300, "One"),
            (2_000, 2_300, "Two"),
            (3_000, 3_300, "Three"),
            (4_000, 4_300, "Four"),
            (5_000, 5_300, "Five"),
            (6_000, 6_300, "Six"),
            (7_000, 7_300, "Seven"),
            (8_000, 8_300, "Eight"),
        ]),
    )
    .expect("the subtitle fixture is written");
    (media, subtitles)
}

// ---------------------------------------------------------------------------
// The command line: analyze, apply, mux.
// ---------------------------------------------------------------------------

#[test]
fn a_short_source_only_counts_workers_with_complete_frames() {
    let dir = scratch("short-source");
    let data = dir.data();
    let source = dir.join("short.wav");
    let subtitles = dir.join("short.srt");
    // Four complete frames. The attack crosses the middle of the recording.
    burst_wav(&source, 89, &[(20, 60)]);
    fs::write(&subtitles, srt_text(&[(30, 70, "Short")])).unwrap();
    let mut request = json!({
        "source": source, "subtitles": subtitles, "min_speech_ms": 40,
    });
    let automatic = operation(&data, request.clone());
    request["workers"] = json!(1);
    let serial = operation(&data, request.clone());
    request["workers"] = json!(65_536);
    let wide = operation(&data, request);
    assert_eq!(serial["workers"], 1);
    assert_eq!(serial["files"][0]["preview"][0]["new_start_ms"], 20);
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let auto_used = automatic["workers"].as_u64().unwrap() as usize;
    assert!(
        (cores.min(2)..=cores.min(4)).contains(&auto_used),
        "{automatic}"
    );
    assert_eq!(automatic["files"], serial["files"]);
    let wide_used = wide["workers"].as_u64().unwrap() as usize;
    assert_eq!(
        wide_used, 4,
        "explicit workers bounded by complete frames: {wide}"
    );
    assert_eq!(wide["files"], serial["files"]);
}

#[test]
fn long_alignment_intervals_reach_the_detector_and_matcher() {
    let dir = scratch("long-intervals");
    let data = dir.data();
    let source = dir.join("speech.wav");
    let subtitles = dir.join("late.srt");
    burst_wav(&source, 20_000, &[(1_000, 13_000)]);
    fs::write(&subtitles, srt_text(&[(90_001_000, 90_013_000, "Late")])).unwrap();
    let settings = json!({
        "frame_ms": 125, "min_speech_ms": 11_000, "min_gap_ms": 12_000,
        "min_segment_cues": 10_001, "segment_gap_ms": 700_000,
        "max_offset_ms": 91_000_000, "search_window_ms": 91_000_000,
    });
    let saved = settings_set(&data, &settings.to_string());
    assert!(saved.status.success(), "{}", combined(&saved));
    let output = dir.join("aligned.srt");
    let result = operation(
        &data,
        json!({
            "action": "apply", "source": source, "subtitles": subtitles, "output": output,
        }),
    );
    assert_eq!(result["files"][0]["offset_ms"], -90_000_000.0);
    let cues = parse_srt(&fs::read_to_string(output).unwrap()).unwrap();
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (1_000, 13_000));
}

#[test]
fn repeated_insertions_align_every_passage_in_the_written_file() {
    let dir = scratch("insertions");
    let source = dir.join("insertions.wav");
    let subtitles = dir.join("insertions.srt");
    let output = dir.join("aligned.srt");
    let mut cues = Vec::new();
    let mut bursts = Vec::new();
    for index in 0..24 {
        let start = (index + 1) * 1_000;
        let onset = start + (index / 2) * 1_000;
        cues.push((start, start + 200, "Line"));
        bursts.push((onset, onset + 200));
    }
    burst_wav(&source, 36_000, &bursts);
    fs::write(&subtitles, srt_text(&cues)).unwrap();
    let result = operation(
        &dir.data(),
        json!({
            "action": "apply", "source": source, "subtitles": subtitles, "output": output,
            "detect_drift": false, "min_segment_cues": 2,
        }),
    );
    assert_eq!(result["files"][0]["segments"].as_array().unwrap().len(), 12);
    let written = parse_srt(&fs::read_to_string(output).unwrap()).unwrap();
    let times: Vec<_> = written
        .iter()
        .map(|cue| (cue.start_ms, cue.end_ms))
        .collect();
    assert_eq!(times, bursts);
}

#[test]
fn the_cli_analyzes_a_real_pair_and_reports_the_offset() {
    let dir = scratch("analyze");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let media_before = sha256_hex(&fs::read(&media).expect("the media reads"));
    let subtitles_before = sha256_hex(&fs::read(&subtitles).expect("the subtitles read"));
    let report = dir.join("alignment-report.json");

    let summary = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "report": report.to_string_lossy(),
        }),
    );

    assert_eq!(summary["action"], json!("analyze"));
    assert_eq!(summary["processed"], json!(1));
    assert!(
        summary["resource_mode"].is_string(),
        "the summary names the resource policy it ran under"
    );
    assert!(summary["workers"].as_u64().expect("workers read") >= 1);

    let file = &summary["files"][0];
    assert_eq!(file["action"], json!("analyze"));
    assert!(file["source"]
        .as_str()
        .expect("the source reads")
        .ends_with("movie.wav"));
    assert!(file["subtitles"]
        .as_str()
        .expect("the subtitles read")
        .ends_with("movie.srt"));
    assert_eq!(file["format"], json!("srt"), "the document is read as SRT");
    assert_eq!(file["cues"], json!(2));
    assert_eq!(file["matched"], json!(2), "every cue finds its speech");
    assert_eq!(file["unmatched"], json!(0));
    assert_eq!(
        file["speech_segments"],
        json!(2),
        "both bursts are detected"
    );
    // 2 matched cues have insufficient sample size for "high" confidence (requires >= 5, 2^-5 < 0.05).
    assert_eq!(file["confidence"], json!("medium"));
    assert!(
        (file["offset_ms"].as_f64().expect("the offset reads") + 250.0).abs() <= 25.0,
        "the fitted offset is the -250 ms the fixture carries: {file}"
    );
    assert!(
        (file["scale"].as_f64().expect("the scale reads") - 1.0).abs() <= 0.005,
        "no drift is invented where there is none: {file}"
    );
    assert_eq!(file["drift_detected"], json!(false));
    assert_eq!(file["manual_offset_ms"], json!(0.0));

    let segments = file["speech_segment_list"]
        .as_array()
        .expect("the speech segment list reads");
    assert_eq!(segments.len(), 2);
    assert!((segments[0]["start_ms"].as_u64().expect("a start reads") as i64 - 1_000).abs() <= 25);
    assert!((segments[1]["start_ms"].as_u64().expect("a start reads") as i64 - 3_000).abs() <= 25);

    let preview = file["preview"].as_array().expect("the preview reads");
    assert_eq!(preview.len(), 2, "both cues are previewed");
    assert!(
        (preview[0]["new_start_ms"]
            .as_u64()
            .expect("a preview reads") as i64
            - 1_000)
            .abs()
            <= 25,
        "the preview lands the first cue on its speech: {preview:?}"
    );
    assert!(
        (preview[1]["new_start_ms"]
            .as_u64()
            .expect("a preview reads") as i64
            - 3_000)
            .abs()
            <= 25,
        "the preview lands the second cue on its speech: {preview:?}"
    );
    assert_eq!(preview[0]["matched"], json!(true));

    // The analysis writes its report and no subtitle file of its own.
    let written: Value =
        serde_json::from_str(&fs::read_to_string(&report).expect("the report reads"))
            .expect("the report is JSON");
    assert_eq!(written["action"], json!("analyze"));
    assert_eq!(written["processed"], json!(1));
    assert_eq!(written["files"][0]["cues"], json!(2));
    assert!(
        !dir.join("movie_aligned.srt").exists(),
        "an analysis writes no subtitle file"
    );

    assert_eq!(
        sha256_hex(&fs::read(&media).expect("the media reads")),
        media_before,
        "the analysis leaves the source media untouched"
    );
    assert_eq!(
        sha256_hex(&fs::read(&subtitles).expect("the subtitles read")),
        subtitles_before,
        "the analysis leaves the source subtitles untouched"
    );
}

#[test]
fn the_apply_action_writes_aligned_subtitles_and_leaves_the_sources_alone() {
    let dir = scratch("apply");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let media_before = fs::read(&media).expect("the media reads");
    let subtitles_before = fs::read(&subtitles).expect("the subtitles read");
    let aligned = dir.join("aligned.srt");

    let summary = operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": aligned.to_string_lossy(),
        }),
    );

    assert_eq!(summary["action"], json!("apply"));
    assert!(aligned.exists(), "the aligned file is written");
    assert!(summary["files"][0]["output"]
        .as_str()
        .expect("the output path reads")
        .ends_with("aligned.srt"));
    assert!(summary["files"][0]["bytes"].as_u64().expect("bytes read") > 0);

    // The delivered file is taken apart by the product's own SRT parser and
    // measured against the speech the fixture wrote.
    let written = parse_srt(&fs::read_to_string(&aligned).expect("the output reads"))
        .expect("the aligned SRT parses");
    assert_eq!(written.len(), 2, "both cues survive the alignment");
    assert_eq!(written[0].text, "First line", "the text is carried through");
    assert_eq!(written[1].text, "Second line");
    assert!(
        (written[0].start_ms as i64 - 1_000).abs() <= 25,
        "the first cue lands on its speech: {:?}",
        written[0]
    );
    assert!(
        (written[1].start_ms as i64 - 3_000).abs() <= 25,
        "the second cue lands on its speech: {:?}",
        written[1]
    );
    for cue in &written {
        assert!(cue.end_ms > cue.start_ms, "the cue keeps a duration");
    }

    assert_eq!(fs::read(&media).expect("the media reads"), media_before);
    assert_eq!(
        fs::read(&subtitles).expect("the subtitles read"),
        subtitles_before
    );
}

#[test]
fn the_format_override_and_the_name_template_choose_the_destination() {
    let dir = scratch("destination");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());

    let summary = operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output_directory": dir.to_string_lossy(),
            "name_template": "{name}_aligned",
            "format": "vtt",
        }),
    );

    let written_path = dir.join("movie_aligned.vtt");
    assert!(
        written_path.exists(),
        "the templated destination is written: {summary}"
    );
    assert!(summary["files"][0]["output"]
        .as_str()
        .expect("the output path reads")
        .contains("movie_aligned.vtt"));
    let text = fs::read_to_string(&written_path).expect("the output reads");
    assert!(
        text.starts_with("WEBVTT"),
        "the output is a WebVTT document"
    );
    let written = parse_vtt(&text).expect("the aligned WebVTT parses");
    assert_eq!(written.len(), 2);
    assert!(
        (written[0].start_ms as i64 - 1_000).abs() <= 25,
        "the WebVTT cue lands on its speech: {:?}",
        written[0]
    );
}

#[test]
fn the_alignment_detects_framerate_drift_and_corrects_it() {
    let dir = scratch("drift");
    let data = dir.data();
    let (media, subtitles) = drift_pair(dir.path());

    let summary = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let file = &summary["files"][0];
    assert_eq!(file["matched"], json!(4));
    assert_eq!(
        file["drift_detected"],
        json!(true),
        "the one percent drift is detected: {file}"
    );
    assert!(
        (file["scale"].as_f64().expect("the scale reads") - 1.01).abs() <= 0.005,
        "the fitted scale is the one percent drift: {file}"
    );

    let aligned = dir.join("drift_aligned.srt");
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": aligned.to_string_lossy(),
        }),
    );
    let written = parse_srt(&fs::read_to_string(&aligned).expect("the output reads"))
        .expect("the aligned SRT parses");
    assert_eq!(written.len(), 4);
    let expected = [2_020u64, 4_040, 6_060, 8_080];
    for (cue, speech_ms) in written.iter().zip(expected) {
        assert!(
            (cue.start_ms as i64 - speech_ms as i64).abs() <= 40,
            "the drift-corrected cue lands on its speech at {speech_ms} ms: {:?}",
            cue
        );
    }
}

#[test]
fn a_content_insertion_splits_the_timeline_into_segments() {
    let dir = scratch("segments");
    let data = dir.data();
    let (media, subtitles) = two_segment_pair(dir.path());

    let summary = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let file = &summary["files"][0];
    assert_eq!(file["matched"], json!(8), "every cue finds its speech");
    assert_eq!(
        file["speech_segments"],
        json!(8),
        "all eight bursts are detected"
    );

    let segments = file["segments"].as_array().expect("the segments read");
    assert_eq!(
        segments.len(),
        2,
        "the five second insertion splits the timeline: {file}"
    );
    assert_eq!(segments[0]["first_cue"], json!(1));
    assert_eq!(segments[0]["last_cue"], json!(4));
    assert_eq!(segments[0]["pairs"], json!(4));
    assert!(
        segments[0]["offset_ms"]
            .as_f64()
            .expect("an offset reads")
            .abs()
            <= 25.0,
        "the first passage needs no shift: {segments:?}"
    );
    assert_eq!(segments[1]["first_cue"], json!(5));
    assert_eq!(segments[1]["last_cue"], json!(8));
    assert_eq!(segments[1]["pairs"], json!(4));
    assert!(
        (segments[1]["offset_ms"].as_f64().expect("an offset reads") - 5_000.0).abs() <= 25.0,
        "the second passage shifts by the five seconds that were inserted: {segments:?}"
    );

    let aligned = dir.join("insertion_aligned.srt");
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": aligned.to_string_lossy(),
        }),
    );
    let written = parse_srt(&fs::read_to_string(&aligned).expect("the output reads"))
        .expect("the aligned SRT parses");
    assert_eq!(written.len(), 8);
    let expected = [
        1_000u64, 2_000, 3_000, 4_000, 10_000, 11_000, 12_000, 13_000,
    ];
    for (cue, speech_ms) in written.iter().zip(expected) {
        assert!(
            (cue.start_ms as i64 - speech_ms as i64).abs() <= 40,
            "every cue lands on its own speech at {speech_ms} ms: {:?}",
            cue
        );
    }
}

#[test]
fn a_manual_offset_shifts_every_segment() {
    let dir = scratch("manual-offset");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());

    // The fixture's speech sits 250 ms behind its cues; a manual +250 ms
    // offset cancels the fitted correction and lands every cue exactly where
    // it was written, which is only true if the manual offset reaches every
    // segment.
    let summary = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "offset_ms": 250,
        }),
    );
    let file = &summary["files"][0];
    assert_eq!(file["manual_offset_ms"], json!(250.0));
    assert!(
        (file["offset_ms"].as_f64().expect("the offset reads") + 250.0).abs() <= 25.0,
        "the fitted offset is still measured and reported: {file}"
    );
    let preview = file["preview"].as_array().expect("the preview reads");
    assert!(
        (preview[0]["new_start_ms"]
            .as_u64()
            .expect("a preview reads") as i64
            - 1_250)
            .abs()
            <= 1,
        "the manual offset moves the first cue back to where it was written: {preview:?}"
    );
    assert!(
        (preview[1]["new_start_ms"]
            .as_u64()
            .expect("a preview reads") as i64
            - 3_250)
            .abs()
            <= 1,
        "the manual offset moves the second cue back to where it was written: {preview:?}"
    );

    let aligned = dir.join("manual_aligned.srt");
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": aligned.to_string_lossy(),
            "offset_ms": 250,
        }),
    );
    let written = parse_srt(&fs::read_to_string(&aligned).expect("the output reads"))
        .expect("the aligned SRT parses");
    assert!(
        (written[0].start_ms as i64 - 1_250).abs() <= 1
            && (written[1].start_ms as i64 - 3_250).abs() <= 1,
        "the delivered file carries the manual offset: {:?}",
        written
    );
}

#[test]
fn a_batch_aligns_every_source_against_its_own_audio() {
    let dir = scratch("batch");
    let data = dir.data();

    // Two programmes whose speech sits at different places, and one subtitle
    // file: each source must be fitted against its own audio, not against the
    // first source's fit.
    let first = dir.join("movie_a.wav");
    let second = dir.join("movie_b.wav");
    burst_wav(&first, 5_000, &[(1_000, 1_300), (3_000, 3_300)]);
    burst_wav(&second, 6_000, &[(2_000, 2_300), (4_000, 4_300)]);
    let subtitles = dir.join("shared.srt");
    fs::write(
        &subtitles,
        srt_text(&[(1_250, 1_550, "First line"), (3_250, 3_550, "Second line")]),
    )
    .expect("the subtitle fixture is written");
    let out = dir.join("batch");

    let summary = operation(
        &data,
        json!({
            "action": "apply",
            "sources": [first.to_string_lossy(), second.to_string_lossy()],
            "subtitles": subtitles.to_string_lossy(),
            "output_directory": out.to_string_lossy(),
        }),
    );

    assert_eq!(summary["processed"], json!(2), "both sources are processed");
    let files = summary["files"].as_array().expect("the files read");
    assert_eq!(files.len(), 2);
    assert!(
        files[0]["source"]
            .as_str()
            .expect("the source reads")
            .ends_with("movie_a.wav"),
        "the batch keeps the request order: {files:?}"
    );
    assert!(files[1]["source"]
        .as_str()
        .expect("the source reads")
        .ends_with("movie_b.wav"));
    assert_eq!(files[0]["matched"], json!(2));
    assert_eq!(files[1]["matched"], json!(2));

    let first_out =
        parse_srt(&fs::read_to_string(out.join("movie_a.srt")).expect("the first output reads"))
            .expect("the first aligned SRT parses");
    assert!(
        (first_out[0].start_ms as i64 - 1_000).abs() <= 25
            && (first_out[1].start_ms as i64 - 3_000).abs() <= 25,
        "the first source is aligned against its own audio: {:?}",
        first_out
    );
    let second_out =
        parse_srt(&fs::read_to_string(out.join("movie_b.srt")).expect("the second output reads"))
            .expect("the second aligned SRT parses");
    assert!(
        (second_out[0].start_ms as i64 - 2_000).abs() <= 25
            && (second_out[1].start_ms as i64 - 4_000).abs() <= 25,
        "the second source is aligned against its own audio: {:?}",
        second_out
    );
}

#[test]
fn the_mux_writes_a_new_media_file_and_leaves_the_source_alone() {
    let dir = scratch("mux");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let media_before = fs::read(&media).expect("the media reads");
    let subtitles_before = fs::read(&subtitles).expect("the subtitles read");
    let muxed = dir.join("aligned.mp4");

    let summary = operation(
        &data,
        json!({
            "action": "mux",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "media_output": muxed.to_string_lossy(),
        }),
    );

    assert_eq!(summary["action"], json!("mux"));
    assert!(muxed.exists(), "the muxed media is written");
    assert!(
        summary["files"][0]["media_bytes"]
            .as_u64()
            .expect("bytes read")
            > 0
    );
    assert_eq!(
        summary["files"][0]["subtitle_samples"],
        json!(2),
        "both aligned cues ride the new media"
    );
    let bytes = fs::read(&muxed).expect("the muxed media reads");
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "the delivery is an ISO base media file"
    );

    // The new media re-measured by the product itself: its audio survived,
    // and the subtitles still align against it.
    let replay = operation(
        &data,
        json!({
            "action": "analyze",
            "source": muxed.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let file = &replay["files"][0];
    assert_eq!(
        file["speech_segments"],
        json!(2),
        "the muxed media carries its audio"
    );
    assert_eq!(file["matched"], json!(2));

    assert_eq!(fs::read(&media).expect("the media reads"), media_before);
    assert_eq!(
        fs::read(&subtitles).expect("the subtitles read"),
        subtitles_before
    );
}

// ---------------------------------------------------------------------------
// The settings registry: the operation's own defaults, saved and merged.
// ---------------------------------------------------------------------------

fn settings_set(data: &Path, value: &str) -> Output {
    command(
        data,
        &["--settings-set", &format!("subtitle_alignment={value}")],
    )
    .output()
    .expect("the product binary runs")
}

fn settings_get(data: &Path) -> Value {
    let output = command(data, &["--settings-get", "subtitle_alignment"])
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the registry reads the setting: {}",
        combined(&output)
    );
    serde_json::from_slice(&output.stdout).expect("the registry answers with JSON")
}

#[test]
fn speech_attack_is_saved_and_an_explicit_request_can_shorten_it() {
    let dir = scratch("attack");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(&dir);
    let defaults: Value =
        serde_json::from_str(settings_get(&data)["value"].as_str().unwrap()).unwrap();
    assert_eq!(defaults["attack_ms"], 30);
    let saved = settings_set(&data, r#"{"attack_ms":301}"#);
    assert!(saved.status.success(), "{}", combined(&saved));
    let invalid = settings_set(&data, r#"{"attack_ms":0}"#);
    assert!(!invalid.status.success());
    assert!(combined(&invalid).contains("attack_ms"));
    let mut request = json!({"source": media, "subtitles": subtitles});
    let error = operation_fails(&data, request.clone());
    assert!(error.contains("no detectable speech"), "{error}");
    request["attack_ms"] = json!(300);
    let explicit = operation(&data, request);
    assert_eq!(explicit["files"][0]["matched"], 2);
}

#[test]
fn the_saved_settings_reach_later_requests_and_the_request_outranks_them() {
    let dir = scratch("registry");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());

    // An untouched install carries the operation's own defaults.
    let untouched = settings_get(&data);
    let defaults: Value = serde_json::from_str(
        untouched["value"]
            .as_str()
            .expect("the untouched default reads"),
    )
    .expect("the built-in default is JSON");
    assert!(
        defaults.get("offset_ms").is_some(),
        "the registry ships the operation's own defaults: {untouched}"
    );

    // Saved defaults reach later requests.
    let saved = settings_set(&data, r#"{"offset_ms":250}"#);
    assert!(
        saved.status.success(),
        "the save succeeds: {}",
        combined(&saved)
    );
    let stored = settings_get(&data);
    assert_eq!(stored["origin"], json!("user override"));
    assert_eq!(stored["value"], json!(r#"{"offset_ms":250}"#));

    let shifted = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let file = &shifted["files"][0];
    assert_eq!(
        file["manual_offset_ms"],
        json!(250.0),
        "the saved offset reaches the request that does not name one: {file}"
    );

    // A request field still outranks the saved default.
    let explicit = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "offset_ms": 0,
        }),
    );
    assert_eq!(
        explicit["files"][0]["manual_offset_ms"],
        json!(0.0),
        "the request outranks the saved default"
    );

    // A saved default the operation cannot read is refused where it is saved,
    // and the store keeps the value it already held.
    let bad = settings_set(&data, r#"{"bogus":1}"#);
    assert_eq!(bad.status.code(), Some(1));
    let text = combined(&bad);
    assert!(
        text.contains("Unknown subtitle_alignment"),
        "the refusal names the operation and the field: {text}"
    );
    assert_eq!(settings_get(&data)["value"], json!(r#"{"offset_ms":250}"#));

    // And the product still runs.
    let after = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(after["files"][0]["manual_offset_ms"], json!(250.0));
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

/// A served surface, started by the product itself on a port of its choosing.
struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        let reply: Value =
            serde_json::from_slice(&response[split + 4..]).expect("the server answers with JSON");
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn tools_list(&self) -> Vec<Value> {
        let result = self.rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        result["tools"]
            .as_array()
            .expect("the tools list reads")
            .clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_publishes_and_runs_the_operation() {
    let dir = scratch("serve");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let server = Serve::start_in(&data);

    let tools = server.tools_list();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("subtitle_alignment"))
        .unwrap_or_else(|| {
            panic!(
                "the served surface publishes subtitle_alignment among {:?}",
                tools.iter().map(|t| t["name"].clone()).collect::<Vec<_>>()
            )
        });

    // The published schema carries the operation's own fields, its actions
    // and its choices, taken from the operations widget declaration.
    let schema = &tool["inputSchema"];
    let props = &schema["properties"];
    assert_eq!(
        props["action"]["enum"],
        json!(["analyze", "apply", "mux"]),
        "the served surface publishes the actions of the operation"
    );
    assert_eq!(
        props["format"]["enum"],
        json!(["auto", "srt", "vtt", "ass", "ttml", "scc", "mcc"]),
        "the served surface publishes the format choices"
    );
    assert_eq!(
        props["resource_mode"]["enum"],
        json!(["auto", "standard", "performance", "yolo"]),
        "the served surface publishes the resource modes"
    );
    assert_eq!(props["offset_ms"]["type"], json!("number"));
    assert_eq!(props["attack_ms"]["type"], json!("number"));
    assert_eq!(props["detect_drift"]["type"], json!("boolean"));
    for key in [
        "min_drift_scale",
        "max_drift_scale",
        "drift_threshold",
        "high_confidence_ratio",
        "high_confidence_mad_ms",
        "medium_confidence_ratio",
        "medium_confidence_mad_ms",
    ] {
        assert_eq!(props[key]["type"], json!("number"), "{key}");
    }
    assert_eq!(props["min_segment_cues"]["type"], json!("integer"));
    assert_eq!(props["min_segment_cues"]["minimum"], json!(0));
    for key in [
        "max_candidates_per_cue",
        "offset_pair_budget",
        "offset_sample_cues",
        "max_offset_peaks",
        "passage_offset_peaks",
        "max_piecewise_peaks",
    ] {
        assert_eq!(props[key]["type"], json!("integer"), "{key}");
        assert_eq!(props[key]["minimum"], json!(0), "{key}");
    }
    assert_eq!(props["source"]["type"], json!("string"));
    assert_eq!(props["sources"]["type"], json!("array"));

    // A real analysis over the wire.
    let analyzed = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(analyzed["action"], json!("analyze"));
    assert_eq!(analyzed["processed"], json!(1));
    assert_eq!(analyzed["files"][0]["matched"], json!(2));
    assert_eq!(analyzed["files"][0]["confidence"], json!("medium"));

    let output = dir.join("unmatched.srt");
    let rejected = server.call(
        "subtitle_alignment",
        json!({
            "action": "apply", "source": media, "subtitles": subtitles,
            "attack_ms": 300.5, "output": output,
        }),
    );
    assert_eq!(rejected["isError"], true, "{rejected}");
    assert!(rejected.to_string().contains("no detectable speech"));
    assert!(!output.exists());
    let measured = dir.join("measured.wav");
    server.structured(
        "audio_loudness",
        json!({"source": media, "output": measured}),
    );
    assert!(fs::metadata(measured).unwrap().len() > 44);

    // A request the operation does not carry is refused over the wire, and
    // the server remains healthy afterwards.
    let refused = server.call(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "subtitle": 1,
        }),
    );
    let text = refused.to_string();
    assert!(
        text.contains("Unknown subtitle_alignment field"),
        "the refusal says what is wrong: {text}"
    );
    let after = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "attack_ms": 300,
            "min_segment_cues": 10_001,
            "search_window_ms": 90_000_000,
        }),
    );
    assert_eq!(after["processed"], json!(1), "the server is still healthy");
}

// ---------------------------------------------------------------------------
// The control surface: the operations widget, measured against the operation.
// ---------------------------------------------------------------------------

/// The digest of the widget document, which is its own content hash.
fn widget_digest(document: &Value) -> String {
    let mut canonical = document
        .as_object()
        .expect("a widget is a document")
        .clone();
    canonical.remove("content_digest");
    let encoded = serde_json::to_string(&canonical).expect("the document is encoded");
    format!("sha256:{:x}", Sha256::digest(encoded.as_bytes()))
}

/// A value of the shape one of the operation's fields carries.
fn sample_value(name: &str) -> Value {
    match name {
        "sources" => json!(["/tmp/subtitle-alignment-probe"]),
        "detect_drift" | "detect_segments" | "overwrite" => json!(true),
        "format" | "resource_mode" => json!("auto"),
        "name_template" => json!("{name}"),
        "min_drift_scale"
        | "max_drift_scale"
        | "drift_threshold"
        | "high_confidence_ratio"
        | "medium_confidence_ratio" => json!(0.8),
        "offset_ms"
        | "source_fps"
        | "target_fps"
        | "segment_gap_ms"
        | "max_offset_ms"
        | "search_window_ms"
        | "frame_ms"
        | "speech_margin_db"
        | "attack_ms"
        | "min_speech_ms"
        | "min_gap_ms"
        | "high_confidence_mad_ms"
        | "medium_confidence_mad_ms" => json!(4),
        "min_segment_cues"
        | "max_candidates_per_cue"
        | "offset_pair_budget"
        | "offset_sample_cues"
        | "max_offset_peaks"
        | "passage_offset_peaks"
        | "max_piecewise_peaks"
        | "track"
        | "workers" => json!(2),
        _ => json!("/tmp/subtitle-alignment-probe"),
    }
}

/// Whether the command line refuses a field, which is the operation's own
/// field gate reached through the command line: a control surface measured
/// against it is measured against the product and not against a description
/// of it.
fn cli_refuses_field(data: &Path, action: &str, field: &str) -> bool {
    let mut request = serde_json::Map::new();
    request.insert("action".to_owned(), json!(action));
    request.insert(field.to_owned(), sample_value(field));
    let output = command(data, &["--subtitle-alignment", &json!(request).to_string()])
        .output()
        .expect("the product binary runs");
    combined(&output).contains(&format!("Unknown subtitle_alignment field '{field}'"))
}

#[test]
fn the_operations_widget_carries_the_control_and_a_valid_digest() {
    let dir = scratch("widget");
    let data = dir.data();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design")
        .join("widgets")
        .join("widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("the widget reads")).expect("JSON");

    let control = &document["controls"]["subtitle_alignment"];
    assert!(
        control.is_object(),
        "the operations widget carries the subtitle alignment control"
    );
    assert_eq!(control["label"], json!("Subtitle alignment"));
    assert_eq!(
        control["actions"],
        json!(["analyze", "apply", "mux"]),
        "the control offers the three actions of the operation"
    );

    let declared: Vec<String> = control["fields"]
        .as_array()
        .expect("the control declares its fields")
        .iter()
        .map(|field| field.as_str().expect("a field is text").to_owned())
        .collect();
    let offered = |name: &str| {
        declared
            .iter()
            .any(|field| field.split(':').next() == Some(name))
    };

    // Every field the operation reads is offered by the control, and every
    // field the control offers is read by the operation for at least one of
    // its actions.
    for field in &declared {
        let name = field.split(':').next().expect("a field carries a name");
        assert!(
            ["analyze", "apply", "mux"]
                .iter()
                .any(|action| !cli_refuses_field(&data, action, name)),
            "the control offers {field}, which no action of the operation reads"
        );
    }
    for candidate in [
        "source",
        "sources",
        "subtitles",
        "output",
        "output_directory",
        "media_output",
        "name_template",
        "report",
        "offset_ms",
        "source_fps",
        "target_fps",
        "detect_drift",
        "min_drift_scale",
        "max_drift_scale",
        "drift_threshold",
        "detect_segments",
        "segment_gap_ms",
        "min_segment_cues",
        "max_offset_ms",
        "search_window_ms",
        "max_candidates_per_cue",
        "offset_pair_budget",
        "offset_sample_cues",
        "max_offset_peaks",
        "passage_offset_peaks",
        "max_piecewise_peaks",
        "frame_ms",
        "speech_margin_db",
        "attack_ms",
        "min_speech_ms",
        "min_gap_ms",
        "high_confidence_ratio",
        "high_confidence_mad_ms",
        "medium_confidence_ratio",
        "medium_confidence_mad_ms",
        "track",
        "format",
        "overwrite",
        "workers",
        "resource_mode",
    ] {
        assert!(
            offered(candidate),
            "the operation reads {candidate} but the control does not offer it"
        );
        assert!(
            !cli_refuses_field(&data, "analyze", candidate),
            "the control offers {candidate}, which the operation does not read"
        );
    }
    // The action itself is offered through the actions array rather than
    // through a field, and a field the operation does not read is refused.
    assert!(
        control["actions"]
            .as_array()
            .expect("the actions read")
            .iter()
            .any(|action| action == "analyze"),
        "the control offers the analyze action"
    );
    assert!(
        cli_refuses_field(&data, "analyze", "subtitle"),
        "a field the operation does not read is refused"
    );

    // The format and resource-mode choices are exactly the ones the operation
    // carries, in the order the widget publishes them.
    let choice = |name: &str| {
        let prefix = format!("{name}:choice:");
        declared
            .iter()
            .find_map(|field| field.strip_prefix(&prefix).map(str::to_owned))
            .unwrap_or_else(|| panic!("the control does not offer a choice for {name}"))
    };
    assert_eq!(choice("format"), "auto|srt|vtt|ass|ttml|scc|mcc");
    assert_eq!(choice("resource_mode"), "auto|standard|performance|yolo");

    // The digest is the hash of the document without it, so the control is
    // part of what is signed rather than sitting beside the signature.
    assert_eq!(
        document["content_digest"],
        json!(widget_digest(&document)),
        "the widget digest covers its own control"
    );
}

// ---------------------------------------------------------------------------
// The scoped failures: the operation says what it will not do, and writes
// nothing.
// ---------------------------------------------------------------------------

#[test]
fn a_scoped_failure_names_what_it_will_not_do_and_writes_nothing() {
    let dir = scratch("failures");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());

    // A field the operation does not read.
    let error = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "subtitle": 1,
        }),
    );
    assert!(
        error.contains("Unknown subtitle_alignment field"),
        "the refusal names the field: {error}"
    );

    // A request without a source, and one without subtitles.
    let error = operation_fails(&data, json!({"subtitles": subtitles.to_string_lossy()}));
    assert!(
        error.contains("no source"),
        "the refusal names the missing source: {error}"
    );
    let error = operation_fails(&data, json!({"source": media.to_string_lossy()}));
    assert!(
        error.contains("no subtitle file"),
        "the refusal names the missing subtitle file: {error}"
    );

    // An apply that names nowhere to write.
    let aligned = dir.join("never.srt");
    let error = operation_fails(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert!(
        error.contains("output file or an output_directory"),
        "the refusal names what the apply needs: {error}"
    );
    assert!(!aligned.exists(), "a refused apply writes no file");

    // A mux delivery that is not a media container.
    let wav_delivery = dir.join("delivery.wav");
    let error = operation_fails(
        &data,
        json!({
            "action": "mux",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "media_output": wav_delivery.to_string_lossy(),
        }),
    );
    assert!(
        error.contains("MP4, MOV, or MKV"),
        "the refusal names the containers the mux writes: {error}"
    );
    assert!(!wav_delivery.exists(), "a refused mux writes no file");

    // A programme with no speech in it.
    let silent = dir.join("silent.wav");
    silent_wav(&silent, 3_000);
    let error = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": silent.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert!(
        error.contains("carries no detectable speech"),
        "the refusal names the silent media: {error}"
    );
    assert!(silent.exists(), "the silent fixture itself is intact");

    // A subtitle file that carries no cues.
    let empty = dir.join("empty.srt");
    fs::write(&empty, "\n\n").expect("the empty fixture is written");
    let error = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": empty.to_string_lossy(),
        }),
    );
    assert!(
        error.contains("carries no cues"),
        "the refusal names the empty subtitle file: {error}"
    );

    // Speech and subtitles that never meet inside the search bound.
    let error = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "max_offset_ms": 100,
        }),
    );
    assert!(
        error.contains("beyond the 100 ms bound") || error.contains("No subtitle cue matched"),
        "the refusal names the departure: {error}"
    );

    // An existing output is refused until the request says to replace it.
    let stale = dir.join("stale.srt");
    fs::write(&stale, "stale\n").expect("the stale output is written");
    let error = operation_fails(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": stale.to_string_lossy(),
        }),
    );
    assert!(
        error.contains("already exists"),
        "the refusal names the existing output: {error}"
    );
    assert_eq!(
        fs::read_to_string(&stale).expect("the stale output reads"),
        "stale\n",
        "the refused apply leaves the stale file alone"
    );
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": stale.to_string_lossy(),
            "overwrite": true,
        }),
    );
    let replaced = fs::read_to_string(&stale).expect("the output reads");
    assert!(
        replaced.contains("First line"),
        "the overwrite replaces the stale file: {replaced}"
    );

    // And the product still works after every refusal.
    let healthy = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(healthy["files"][0]["matched"], json!(2));
}

#[test]
fn resource_mode_auto_works_across_cli_settings_and_served_rpc() {
    let dir = scratch("resource-mode-auto");
    let data = dir.data();
    let media = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    assert!(media.exists(), "real spoken English MP3 fixture exists");
    let subtitles = dir.join("spoken.srt");
    fs::write(&subtitles, srt_text(&[(1_000, 2_000, "Real speech line")])).unwrap();

    // 1. CLI accepts "auto" and resolves it to the active global policy ("standard").
    let cli_auto = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "auto",
        }),
    );
    assert_eq!(cli_auto["resource_mode"], json!("standard"));
    assert_eq!(cli_auto["files"][0]["matched"], json!(1));
    assert_eq!(cli_auto["files"][0]["confidence"], json!("low"));

    // 2. Settings registry accepts saving {"resource_mode":"auto"}.
    let saved_auto = settings_set(&data, r#"{"resource_mode":"auto"}"#);
    assert!(
        saved_auto.status.success(),
        "saving resource_mode=auto succeeds: {}",
        combined(&saved_auto)
    );
    let after_saved_auto = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(after_saved_auto["resource_mode"], json!("standard"));

    // 3. Explicit "auto" overrides a saved "yolo" default back to active global policy.
    let saved_yolo = settings_set(&data, r#"{"resource_mode":"yolo"}"#);
    assert!(
        saved_yolo.status.success(),
        "saving resource_mode=yolo succeeds: {}",
        combined(&saved_yolo)
    );
    let from_saved_yolo = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(from_saved_yolo["resource_mode"], json!("yolo"));

    let overridden_to_auto = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "auto",
        }),
    );
    assert_eq!(overridden_to_auto["resource_mode"], json!("standard"));

    // 4. Served MCP RPC accepts the advertised "auto" enum value and stays healthy.
    let rpc_data = dir.join("rpc-data");
    let server = Serve::start_in(&rpc_data);
    let rpc_auto = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "auto",
        }),
    );
    assert_eq!(rpc_auto["resource_mode"], json!("standard"));
    assert_eq!(rpc_auto["files"][0]["matched"], json!(1));
    assert_eq!(rpc_auto["files"][0]["confidence"], json!("low"));

    // Invalid resource_mode stays a clean scoped error on CLI and RPC without harming subsequent calls.
    let cli_bad = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "bogus",
        }),
    );
    assert!(
        cli_bad.contains("resource_mode") && cli_bad.contains("bogus"),
        "{cli_bad}"
    );

    let rpc_bad = server.call(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "bogus",
        }),
    );
    assert_eq!(rpc_bad["isError"], json!(true), "{rpc_bad}");
    assert!(rpc_bad.to_string().contains("resource_mode"), "{rpc_bad}");

    let rpc_after = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(rpc_after["resource_mode"], json!("yolo"));
}

#[test]
fn dense_speech_on_real_spoken_audio_recovers_true_global_offset() {
    let dir = scratch("dense-speech");
    let data = dir.data();

    // Part 1: Real spoken English MP3 fixture with 15 real speech segments.
    let media = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let probe_srt = dir.join("probe.srt");
    fs::write(&probe_srt, srt_text(&[(1_000, 2_000, "Probe")])).unwrap();
    let probe = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": probe_srt.to_string_lossy(),
        }),
    );
    let speech = probe["files"][0]["speech_segment_list"]
        .as_array()
        .expect("real speech segments detected");
    assert!(
        speech.len() >= 8,
        "expected dense speech segments in english_speech.mp3, got {}",
        speech.len()
    );

    // Build subtitles from real interior speech segments shifted earlier by 3,500 ms
    // (larger than half the inter-speech spacing in the recording).
    let shift_ms: u64 = 3_500;
    let selected: Vec<(u64, u64)> = speech
        .iter()
        .filter_map(|seg| {
            let start = seg["start_ms"].as_u64()?;
            let end = seg["end_ms"].as_u64()?;
            (start > shift_ms + 500).then_some((start, end))
        })
        .take(8)
        .collect();
    assert!(selected.len() >= 6, "enough shifted real speech segments");

    let shifted_cues: Vec<(u64, u64, String)> = selected
        .iter()
        .enumerate()
        .map(|(i, &(start, end))| {
            (
                start - shift_ms,
                end - shift_ms,
                format!("Real spoken cue {}", i + 1),
            )
        })
        .collect();
    let shifted_refs: Vec<(u64, u64, &str)> = shifted_cues
        .iter()
        .map(|(s, e, t)| (*s, *e, t.as_str()))
        .collect();
    let shifted_srt = dir.join("english_shifted_dense.srt");
    fs::write(&shifted_srt, srt_text(&shifted_refs)).unwrap();

    let aligned_srt = dir.join("english_aligned_dense.srt");
    let applied = operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": shifted_srt.to_string_lossy(),
            "output": aligned_srt.to_string_lossy(),
            "resource_mode": "auto",
        }),
    );
    let file = &applied["files"][0];
    assert_eq!(file["matched"], json!(selected.len()));
    assert_eq!(file["confidence"], json!("high"), "{file}");
    assert!(
        (file["offset_ms"].as_f64().unwrap() - shift_ms as f64).abs() <= 40.0,
        "recovered true +3500 ms global offset on real speech: {file}"
    );
    assert!(
        file["residual_ms"]["mad"].as_f64().unwrap() <= 40.0,
        "low residual MAD on dense real speech: {file}"
    );
    let written = parse_srt(&fs::read_to_string(&aligned_srt).unwrap()).unwrap();
    assert_eq!(written.len(), selected.len());
    for (cue, &(true_start, _)) in written.iter().zip(&selected) {
        assert!(
            (cue.start_ms as i64 - true_start as i64).abs() <= 40,
            "cue landed on true speech onset {true_start} ms: {cue:?}"
        );
    }

    // Part 2: Dense WAV bursts spaced 600..900 ms apart with a +2,600 ms shift.
    let dense_wav = dir.join("dense.wav");
    let bursts: Vec<(u64, u64)> = [
        600u64, 1_240, 1_960, 2_580, 3_340, 3_960, 4_820, 5_460, 6_360, 7_020, 7_900, 8_640, 9_300,
        10_220, 10_860, 11_780,
    ]
    .iter()
    .map(|&s| (s, s + 240))
    .collect();
    burst_wav(&dense_wav, 13_000, &bursts);
    let dense_cues: Vec<(u64, u64, String)> = bursts[5..13]
        .iter()
        .enumerate()
        .map(|(i, &(s, e))| (s - 2_600, e - 2_600, format!("Dense line {}", i + 1)))
        .collect();
    let dense_refs: Vec<(u64, u64, &str)> = dense_cues
        .iter()
        .map(|(s, e, t)| (*s, *e, t.as_str()))
        .collect();
    let dense_srt = dir.join("dense.srt");
    fs::write(&dense_srt, srt_text(&dense_refs)).unwrap();
    let dense_out = dir.join("dense_aligned.srt");
    let dense_res = operation(
        &data,
        json!({
            "action": "apply",
            "source": dense_wav.to_string_lossy(),
            "subtitles": dense_srt.to_string_lossy(),
            "output": dense_out.to_string_lossy(),
        }),
    );
    let dense_file = &dense_res["files"][0];
    assert_eq!(dense_file["matched"], json!(8));
    assert_eq!(dense_file["confidence"], json!("high"), "{dense_file}");
    assert!(
        (dense_file["offset_ms"].as_f64().unwrap() - 2_600.0).abs() <= 25.0,
        "recovered +2600 ms offset on dense bursts: {dense_file}"
    );
    let dense_written = parse_srt(&fs::read_to_string(&dense_out).unwrap()).unwrap();
    for (cue, &(true_start, _)) in dense_written.iter().zip(&bursts[5..13]) {
        assert!(
            (cue.start_ms as i64 - true_start as i64).abs() <= 25,
            "dense cue landed on true burst {true_start} ms: {cue:?}"
        );
    }
}

#[test]
fn yolo_honors_explicit_worker_count_above_cpu_cores_on_real_media() {
    let dir = scratch("yolo-workers-real");
    let data = dir.data();
    let media = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let subtitles = dir.join("spoken.srt");
    fs::write(&subtitles, srt_text(&[(1_000, 2_000, "Real speech line")])).unwrap();

    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let requested = cores + 2;

    let yolo_explicit = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "yolo",
            "workers": requested,
        }),
    );
    assert_eq!(yolo_explicit["resource_mode"], json!("yolo"));
    assert_eq!(
        yolo_explicit["workers"],
        json!(requested),
        "YOLO must honor explicit worker requests above cpu_cores: {yolo_explicit}"
    );
    assert_eq!(yolo_explicit["files"][0]["matched"], json!(1));
    assert_eq!(yolo_explicit["files"][0]["confidence"], json!("low"));

    let yolo_auto = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "resource_mode": "yolo",
        }),
    );
    assert_eq!(yolo_auto["resource_mode"], json!("yolo"));
    assert_eq!(
        yolo_auto["workers"],
        json!(cores),
        "YOLO without explicit workers uses all available CPU cores: {yolo_auto}"
    );
    assert_eq!(yolo_auto["files"], yolo_explicit["files"]);
}

#[test]
fn alignment_search_parameters_are_configurable_across_cli_settings_and_rpc() {
    let dir = scratch("search-params");
    let data = dir.data();
    let media = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let subtitles = dir.join("spoken.srt");
    fs::write(
        &subtitles,
        srt_text(&[(1_000, 2_000, "Line one"), (3_000, 4_000, "Line two")]),
    )
    .unwrap();

    // Save custom search parameters including 0 (uncapped) and values above the legacy caps.
    let saved = settings_set(
        &data,
        r#"{"max_candidates_per_cue":0,"offset_pair_budget":0,"offset_sample_cues":0,"max_offset_peaks":24,"passage_offset_peaks":12,"max_piecewise_peaks":20}"#,
    );
    assert!(saved.status.success(), "{}", combined(&saved));

    let cli_res = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "max_candidates_per_cue": 64,
            "offset_pair_budget": 500_000,
            "offset_sample_cues": 1_000,
            "max_offset_peaks": 0,
            "passage_offset_peaks": 0,
            "max_piecewise_peaks": 0,
        }),
    );
    assert_eq!(cli_res["processed"], json!(1));
    assert!(cli_res["files"][0]["matched"].as_u64().unwrap() >= 1);

    let server = Serve::start_in(&dir.join("rpc-data"));
    let rpc_res = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "max_candidates_per_cue": 0,
            "offset_pair_budget": 0,
            "offset_sample_cues": 0,
            "max_offset_peaks": 0,
            "passage_offset_peaks": 0,
            "max_piecewise_peaks": 0,
        }),
    );
    assert_eq!(rpc_res["processed"], json!(1));
    assert!(rpc_res["files"][0]["matched"].as_u64().unwrap() >= 1);
}

#[test]
fn the_mux_writes_matroska_with_embedded_subtitles_and_preserved_audio() {
    let dir = scratch("mux-mkv");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let media_before = fs::read(&media).expect("the media reads");
    let subtitles_before = fs::read(&subtitles).expect("the subtitles read");
    let muxed = dir.join("aligned.mkv");

    let summary = operation(
        &data,
        json!({
            "action": "mux",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "media_output": muxed.to_string_lossy(),
        }),
    );

    assert_eq!(summary["action"], json!("mux"));
    assert!(muxed.exists(), "the muxed MKV is written");
    assert!(
        summary["files"][0]["media_bytes"]
            .as_u64()
            .expect("bytes read")
            > 0
    );
    assert_eq!(summary["files"][0]["subtitle_samples"], json!(2));

    let bytes = fs::read(&muxed).expect("the muxed MKV reads");
    assert_eq!(
        &bytes[..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "EBML Matroska header"
    );
    assert!(
        bytes
            .windows(b"S_TEXT/UTF8".len())
            .any(|w| w == b"S_TEXT/UTF8"),
        "MKV carries S_TEXT/UTF8 subtitle track"
    );
    assert!(
        bytes
            .windows(b"First line".len())
            .any(|w| w == b"First line")
            && bytes
                .windows(b"Second line".len())
                .any(|w| w == b"Second line"),
        "MKV carries aligned subtitle text payloads"
    );

    // Re-analyze the delivered MKV through the CLI to prove audio survived intact.
    let replay = operation(
        &data,
        json!({
            "action": "analyze",
            "source": muxed.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(replay["files"][0]["speech_segments"], json!(2));
    assert_eq!(replay["files"][0]["matched"], json!(2));
    assert_eq!(replay["files"][0]["confidence"], json!("medium"));

    // Also mux real spoken MP3 into MKV.
    let real_mp3 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let one_cue = dir.join("one.srt");
    fs::write(
        &one_cue,
        srt_text(&[(1_000, 2_000, "Spoken dialogue line")]),
    )
    .unwrap();
    let real_mkv = dir.join("english_aligned.mkv");
    let real_summary = operation(
        &data,
        json!({
            "action": "mux",
            "source": real_mp3.to_string_lossy(),
            "subtitles": one_cue.to_string_lossy(),
            "media_output": real_mkv.to_string_lossy(),
        }),
    );
    assert!(real_mkv.exists());
    assert_eq!(real_summary["files"][0]["confidence"], json!("low"));
    assert_eq!(real_summary["files"][0]["subtitle_samples"], json!(1));
    let real_bytes = fs::read(&real_mkv).unwrap();
    assert_eq!(&real_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(real_bytes
        .windows(b"Spoken dialogue line".len())
        .any(|w| w == b"Spoken dialogue line"));

    assert_eq!(fs::read(&media).expect("the media reads"), media_before);
    assert_eq!(
        fs::read(&subtitles).expect("the subtitles read"),
        subtitles_before
    );
}

#[test]
fn every_speech_segment_and_preview_cue_is_returned_without_truncation() {
    let dir = scratch("no-truncation");
    let data = dir.data();
    let media = dir.join("eighty_bursts.wav");
    let subtitles = dir.join("eighty_bursts.srt");

    // 80 distinct speech bursts spaced 600 ms apart (past the old 64-segment truncation).
    let count = 80u64;
    let bursts: Vec<(u64, u64)> = (0..count)
        .map(|i| {
            let start = (i + 1) * 600;
            (start, start + 200)
        })
        .collect();
    burst_wav(&media, (count + 2) * 600, &bursts);

    // 20 cues (past the old 12-cue preview truncation) shifted by +100 ms.
    let cue_count = 20usize;
    let cue_owned: Vec<(u64, u64, String)> = bursts
        .iter()
        .take(cue_count)
        .enumerate()
        .map(|(i, &(s, e))| (s + 100, e + 100, format!("Cue {}", i + 1)))
        .collect();
    let cue_refs: Vec<(u64, u64, &str)> = cue_owned
        .iter()
        .map(|(s, e, t)| (*s, *e, t.as_str()))
        .collect();
    fs::write(&subtitles, srt_text(&cue_refs)).unwrap();

    let summary = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let file = &summary["files"][0];
    assert_eq!(file["speech_segments"], json!(count));
    let seg_list = file["speech_segment_list"]
        .as_array()
        .expect("speech_segment_list reads");
    assert_eq!(
        seg_list.len() as u64,
        count,
        "all 80 speech segments must be returned without truncating at 64"
    );
    assert!(
        (seg_list[(count - 1) as usize]["start_ms"].as_u64().unwrap() as i64
            - (count * 600) as i64)
            .abs()
            <= 25
    );
    let preview = file["preview"].as_array().expect("preview reads");
    assert_eq!(
        preview.len(),
        cue_count,
        "all 20 cue previews must be returned without truncating at 12"
    );
    assert_eq!(preview[cue_count - 1]["index"], json!(cue_count));
}

#[test]
fn drift_and_confidence_settings_are_configurable_across_cli_settings_and_rpc() {
    let dir = scratch("drift-confidence");
    let data = dir.data();

    // 1. Wide drift (1.35x) recovers automatically under default uncapped drift bounds
    //    (min_drift_scale=0, max_drift_scale=0) without manual widening.
    let wide_media = dir.join("wide_drift.wav");
    let wide_srt = dir.join("wide_drift.srt");
    let cue_starts = [1_000u64, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000];
    let bursts: Vec<(u64, u64)> = cue_starts
        .iter()
        .map(|&t| {
            let onset = ((t as f64 * 1.35).round() as u64 / 20) * 20;
            (onset, onset + 220)
        })
        .collect();
    burst_wav(&wide_media, 13_000, &bursts);
    let wide_cues: Vec<(u64, u64, &str)> = cue_starts
        .iter()
        .map(|&t| (t, t + 220, "Drifted line"))
        .collect();
    fs::write(&wide_srt, srt_text(&wide_cues)).unwrap();

    let automatic_wide = operation(
        &data,
        json!({
            "action": "analyze",
            "source": wide_media.to_string_lossy(),
            "subtitles": wide_srt.to_string_lossy(),
            "detect_segments": false,
        }),
    );
    let wf = &automatic_wide["files"][0];
    assert_eq!(wf["matched"], json!(8));
    assert_eq!(wf["drift_detected"], json!(true), "{wf}");
    assert!(
        (wf["scale"].as_f64().unwrap() - 1.35).abs() <= 0.01,
        "recovered 1.35x drift automatically with uncapped default drift bounds: {wf}"
    );

    // Raising drift_threshold above 0.35 flips drift_detected to false on the same media.
    let high_thresh = operation(
        &data,
        json!({
            "action": "analyze",
            "source": wide_media.to_string_lossy(),
            "subtitles": wide_srt.to_string_lossy(),
            "detect_segments": false,
            "drift_threshold": 0.5,
        }),
    );
    assert_eq!(high_thresh["files"][0]["drift_detected"], json!(false));

    // 2. Runtime-configurable confidence thresholds reclassify the same real-speech alignment.
    let real_media = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let probe_srt = dir.join("probe.srt");
    fs::write(&probe_srt, srt_text(&[(1_000, 2_000, "Probe")])).unwrap();
    let probe = operation(
        &data,
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": probe_srt.to_string_lossy(),
        }),
    );
    let segs = probe["files"][0]["speech_segment_list"]
        .as_array()
        .expect("real speech segments");
    assert_eq!(
        segs.len() as u64,
        probe["files"][0]["speech_segments"].as_u64().unwrap()
    );
    // Build 8 cues: 5 aligned to real speech segments + 3 unmatched far beyond search_window_ms -> 62.5% match ratio (5 matched >= 5).
    let mut mixed_cues: Vec<(u64, u64, String)> = segs
        .iter()
        .take(5)
        .enumerate()
        .map(|(i, seg)| {
            (
                seg["start_ms"].as_u64().unwrap(),
                seg["end_ms"].as_u64().unwrap(),
                format!("Real speech {}", i + 1),
            )
        })
        .collect();
    mixed_cues.push((90_000, 91_000, "Unmatched far cue 1".to_owned()));
    mixed_cues.push((92_000, 93_000, "Unmatched far cue 2".to_owned()));
    mixed_cues.push((94_000, 95_000, "Unmatched far cue 3".to_owned()));
    let mixed_refs: Vec<(u64, u64, &str)> = mixed_cues
        .iter()
        .map(|(s, e, t)| (*s, *e, t.as_str()))
        .collect();
    let mixed_srt = dir.join("mixed.srt");
    fs::write(&mixed_srt, srt_text(&mixed_refs)).unwrap();

    // Default thresholds (high >= 0.75, medium >= 0.5) classify 5/8 = 0.625 as "medium".
    let default_cls = operation(
        &data,
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "search_window_ms": 2_000,
        }),
    );
    assert_eq!(default_cls["files"][0]["matched"], json!(5));
    assert_eq!(default_cls["files"][0]["confidence"], json!("medium"));

    // Save stricter thresholds in settings registry so 0.625 classifies as "low".
    let saved = settings_set(
        &data,
        r#"{"high_confidence_ratio":0.95,"medium_confidence_ratio":0.85,"min_drift_scale":0.7,"max_drift_scale":1.4}"#,
    );
    assert!(saved.status.success(), "{}", combined(&saved));
    let from_saved = operation(
        &data,
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "search_window_ms": 2_000,
        }),
    );
    assert_eq!(from_saved["files"][0]["confidence"], json!("low"));

    // Request overrides outrank saved defaults: lowering high_confidence_ratio to 0.6 yields "high".
    let overridden = operation(
        &data,
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "search_window_ms": 2_000,
            "high_confidence_ratio": 0.6,
            "medium_confidence_ratio": 0.4,
        }),
    );
    assert_eq!(overridden["files"][0]["confidence"], json!("high"));

    // 3. Served RPC honors runtime confidence & drift settings and rejects inverted bounds cleanly.
    let server = Serve::start_in(&dir.join("rpc-data"));
    let rpc_high = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "search_window_ms": 2_000,
            "high_confidence_ratio": 0.6,
            "medium_confidence_ratio": 0.4,
        }),
    );
    assert_eq!(rpc_high["files"][0]["confidence"], json!("high"));

    let rpc_bad = server.call(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "min_drift_scale": 1.4,
            "max_drift_scale": 0.8,
        }),
    );
    assert_eq!(rpc_bad["isError"], json!(true), "{rpc_bad}");
    assert!(rpc_bad.to_string().contains("min_drift_scale"), "{rpc_bad}");

    // Server remains completely healthy after the scoped validation error.
    let rpc_after = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": real_media.to_string_lossy(),
            "subtitles": mixed_srt.to_string_lossy(),
            "search_window_ms": 2_000,
        }),
    );
    assert_eq!(rpc_after["files"][0]["confidence"], json!("medium"));
}

#[test]
fn cli_refuses_input_overwrites_batch_collisions_and_converts_scc_mcc_outputs() {
    let dir = scratch("audit-repairs-e2e");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());
    let media_before = fs::read(&media).expect("media reads");
    let subs_before = fs::read(&subtitles).expect("subtitles read");

    // 1. Overwriting inputs via apply/mux (even with overwrite=true) or report (even without overwrite) is refused.
    let err = operation_fails(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": subtitles.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert!(err.contains("would overwrite"), "{err}");

    let err = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "report": subtitles.to_string_lossy(),
        }),
    );
    assert!(err.contains("would overwrite"), "{err}");

    let err = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "report": media.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert!(err.contains("would overwrite"), "{err}");

    assert_eq!(fs::read(&media).unwrap(), media_before);
    assert_eq!(fs::read(&subtitles).unwrap(), subs_before);

    // 2. Batch collisions (explicit single output and colliding stems in output_directory) are refused.
    let dir_a = dir.join("reel_a");
    let dir_b = dir.join("reel_b");
    let out_dir = dir.join("batch_out");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    fs::create_dir_all(&out_dir).unwrap();
    let wav_a = dir_a.join("scene.wav");
    let wav_b = dir_b.join("scene.wav");
    fs::copy(&media, &wav_a).unwrap();
    fs::copy(&media, &wav_b).unwrap();

    let err = operation_fails(
        &data,
        json!({
            "action": "apply",
            "sources": [wav_a.to_string_lossy(), wav_b.to_string_lossy()],
            "subtitles": subtitles.to_string_lossy(),
            "output": out_dir.join("one.srt").to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert!(err.contains("cannot share one output file"), "{err}");

    let err = operation_fails(
        &data,
        json!({
            "action": "mux",
            "sources": [wav_a.to_string_lossy(), wav_b.to_string_lossy()],
            "subtitles": subtitles.to_string_lossy(),
            "media_output": out_dir.join("one.mp4").to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert!(err.contains("cannot share one media_output file"), "{err}");

    let err = operation_fails(
        &data,
        json!({
            "action": "apply",
            "sources": [wav_a.to_string_lossy(), wav_b.to_string_lossy()],
            "subtitles": subtitles.to_string_lossy(),
            "output_directory": out_dir.to_string_lossy(),
            "overwrite": true,
        }),
    );
    assert!(err.contains("Batch output collision"), "{err}");
    assert_eq!(fs::read_dir(&out_dir).unwrap().count(), 0);

    // 3. Applying SRT subtitles to .scc and .mcc output paths produces genuine SCC and MCC files.
    let scc_out = dir.join("aligned.scc");
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": scc_out.to_string_lossy(),
        }),
    );
    let scc_text = fs::read_to_string(&scc_out).expect("aligned.scc reads");
    assert!(
        scc_text.starts_with("Scenarist_SCC"),
        "expected SCC format, got: {scc_text}"
    );
    let scc_cues = parse_scc(&scc_text).expect("aligned.scc parses as SCC");
    assert_eq!(scc_cues.len(), 2);
    assert!((scc_cues[0].start_ms as i64 - 1_000).abs() <= 45);
    assert!((scc_cues[1].start_ms as i64 - 3_000).abs() <= 45);

    let mcc_out = dir.join("aligned.mcc");
    operation(
        &data,
        json!({
            "action": "apply",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "output": mcc_out.to_string_lossy(),
        }),
    );
    let mcc_text = fs::read_to_string(&mcc_out).expect("aligned.mcc reads");
    assert!(
        mcc_text.starts_with("File Format=MacCaption_MCC"),
        "expected MCC format, got: {mcc_text}"
    );
    let mcc_cues = parse_mcc(&mcc_text).expect("aligned.mcc parses as MCC");
    assert_eq!(mcc_cues.len(), 2);
    assert!((mcc_cues[0].start_ms as i64 - 1_000).abs() <= 45);
    assert!((mcc_cues[1].start_ms as i64 - 3_000).abs() <= 45);

    // Sources remain untouched throughout.
    assert_eq!(fs::read(&media).unwrap(), media_before);
    assert_eq!(fs::read(&subtitles).unwrap(), subs_before);
}

#[test]
fn anti_phase_stereo_wav_aligns_identically_to_mono_via_cli() {
    let dir = scratch("anti-phase-stereo-cli");
    let data = dir.data();
    let mono_wav = dir.join("mono.wav");
    let stereo_wav = dir.join("anti_phase_stereo.wav");
    let subtitles = dir.join("subtitles.srt");

    // 48 kHz mono speech bursts at 1000..1300 ms and 3000..3300 ms, plus exact anti-phase stereo (L = +s, R = -s).
    let total = (5_000 * RATE / 1_000) as usize;
    let mut mono_samples = vec![0i16; total];
    for (from_ms, to_ms) in [(1_000u64, 1_300u64), (3_000u64, 3_300u64)] {
        let from = (from_ms * RATE / 1_000) as usize;
        let to = (to_ms * RATE / 1_000) as usize;
        fill_voiced_speech_i16(&mut mono_samples[from..to], RATE as u32, from, 0.35);
    }
    let mut stereo_samples = Vec::with_capacity(total * 2);
    for &s in &mono_samples {
        stereo_samples.push(s);
        stereo_samples.push(s.saturating_neg());
    }
    write_wav(&mono_wav, &mono_samples, 1, RATE as u32);
    write_wav(&stereo_wav, &stereo_samples, 2, RATE as u32);
    fs::write(
        &subtitles,
        srt_text(&[(1_250, 1_550, "First line"), (3_250, 3_550, "Second line")]),
    )
    .unwrap();

    let mono_res = operation(
        &data,
        json!({
            "action": "analyze",
            "source": mono_wav.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    let stereo_res = operation(
        &data,
        json!({
            "action": "analyze",
            "source": stereo_wav.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(mono_res["files"][0]["matched"], json!(2));
    assert_eq!(mono_res["files"][0]["confidence"], json!("medium"));
    assert_eq!(stereo_res["files"][0]["matched"], json!(2));
    assert_eq!(stereo_res["files"][0]["confidence"], json!("medium"));
    assert_eq!(
        stereo_res["files"][0]["offset_ms"],
        mono_res["files"][0]["offset_ms"]
    );
    assert_eq!(
        stereo_res["files"][0]["speech_segment_list"],
        mono_res["files"][0]["speech_segment_list"]
    );
    assert!(stereo_res["vector_kernel"].as_str().is_some());
}

#[test]
fn fractional_vad_durations_and_uncapped_offsets_work_across_cli_settings_and_rpc() {
    let dir = scratch("fractional-vad-e2e");
    let data = dir.data();
    let (media, subtitles) = constant_offset_pair(dir.path());

    // 1. Fractional frame_ms, min_speech_ms, and min_gap_ms save in settings and run via CLI.
    let saved = settings_set(
        &data,
        r#"{"frame_ms":12.5,"min_speech_ms":62.5,"min_gap_ms":200.5}"#,
    );
    assert!(saved.status.success(), "{}", combined(&saved));
    let cli_res = operation(
        &data,
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(cli_res["files"][0]["matched"], json!(2));
    assert_eq!(cli_res["files"][0]["confidence"], json!("medium"));
    assert!(
        (cli_res["files"][0]["offset_ms"].as_f64().unwrap() + 250.0).abs() <= 15.0,
        "offset {}",
        cli_res["files"][0]["offset_ms"]
    );

    // 2. Served RPC accepts fractional frame_ms, min_speech_ms, and min_gap_ms directly.
    let server = Serve::start_in(&dir.join("rpc-data"));
    let rpc_res = server.structured(
        "subtitle_alignment",
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": subtitles.to_string_lossy(),
            "frame_ms": 12.5,
            "min_speech_ms": 62.5,
            "min_gap_ms": 200.5,
        }),
    );
    assert_eq!(rpc_res["files"][0]["matched"], json!(2));
    assert_eq!(rpc_res["files"][0]["confidence"], json!("medium"));
    assert!(rpc_res["vector_kernel"].as_str().is_some());

    // 3. Uncapped defaults align a >10 minute offset without configuring max_offset_ms or search_window_ms.
    let far_subtitles = dir.join("far.srt");
    fs::write(
        &far_subtitles,
        srt_text(&[
            (751_000, 751_300, "Far line one"),
            (753_000, 753_300, "Far line two"),
        ]),
    )
    .unwrap();
    let far_res = operation(
        &dir.join("fresh-data"),
        json!({
            "action": "analyze",
            "source": media.to_string_lossy(),
            "subtitles": far_subtitles.to_string_lossy(),
        }),
    );
    assert_eq!(far_res["files"][0]["matched"], json!(2));
    assert_eq!(far_res["files"][0]["confidence"], json!("medium"));
    assert!(
        (far_res["files"][0]["offset_ms"].as_f64().unwrap() + 750_000.0).abs() <= 20.0,
        "offset {}",
        far_res["files"][0]["offset_ms"]
    );
}

#[test]
fn continuous_speech_small_frame_fps_ratio_and_sources_type_guards_end_to_end() {
    let dir = scratch("audit-repairs-e2e");
    let data = dir.data();

    // 1. Continuous near-uniform voiced speech (no silent quintile) succeeds for analyze, apply, and mux.
    let rate = RATE as u32;
    let total = rate as usize * 3;
    let mut continuous_samples = vec![0i16; total];
    fill_voiced_speech_i16(&mut continuous_samples, rate, 0, 0.25);
    let continuous_wav = dir.join("continuous.wav");
    write_wav(&continuous_wav, &continuous_samples, 1, rate);
    let cont_sub = dir.join("continuous.srt");
    fs::write(&cont_sub, srt_text(&[(400, 2_000, "Continuous dialogue")])).unwrap();

    let analyzed = operation(
        &data,
        json!({
            "action": "analyze",
            "source": continuous_wav.to_string_lossy(),
            "subtitles": cont_sub.to_string_lossy(),
        }),
    );
    assert_eq!(analyzed["files"][0]["matched"], json!(1));
    assert_eq!(analyzed["files"][0]["speech_segments"], json!(1));

    let applied_srt = dir.join("continuous_aligned.srt");
    let applied = operation(
        &data,
        json!({
            "action": "apply",
            "source": continuous_wav.to_string_lossy(),
            "subtitles": cont_sub.to_string_lossy(),
            "output": applied_srt.to_string_lossy(),
        }),
    );
    assert!(applied_srt.exists());
    assert_eq!(applied["files"][0]["matched"], json!(1));

    let muxed_mkv = dir.join("continuous_aligned.mkv");
    let muxed = operation(
        &data,
        json!({
            "action": "mux",
            "source": continuous_wav.to_string_lossy(),
            "subtitles": cont_sub.to_string_lossy(),
            "media_output": muxed_mkv.to_string_lossy(),
        }),
    );
    assert!(muxed_mkv.exists());
    assert_eq!(muxed["files"][0]["subtitle_samples"], json!(1));

    // 2. Small frame_ms (0.5 ms -> hop = 24 samples) succeeds via streaming VAD without rejection.
    let mut speech_bursts = vec![0i16; rate as usize * 3];
    for (s_ms, e_ms) in [(500usize, 800usize), (1_700usize, 2_000usize)] {
        let a = s_ms * rate as usize / 1_000;
        let b = e_ms * rate as usize / 1_000;
        fill_voiced_speech_i16(&mut speech_bursts[a..b], rate, a, 0.35);
    }
    let burst_wav = dir.join("speech_bursts.wav");
    write_wav(&burst_wav, &speech_bursts, 1, rate);
    let burst_sub = dir.join("speech_bursts.srt");
    fs::write(
        &burst_sub,
        srt_text(&[(750, 1_050, "First"), (1_950, 2_250, "Second")]),
    )
    .unwrap();
    let tiny_frame_res = operation(
        &data,
        json!({
            "action": "analyze",
            "source": burst_wav.to_string_lossy(),
            "subtitles": burst_sub.to_string_lossy(),
            "frame_ms": 0.5,
        }),
    );
    assert_eq!(tiny_frame_res["files"][0]["matched"], json!(2));
    assert_eq!(tiny_frame_res["files"][0]["confidence"], json!("medium"));
    assert!(
        (tiny_frame_res["files"][0]["offset_ms"].as_f64().unwrap() + 250.0).abs() <= 10.0,
        "offset {}",
        tiny_frame_res["files"][0]["offset_ms"]
    );

    // 3. Overflowing and underflowing finite source_fps / target_fps ratios are rejected before writing.
    let blocked_out = dir.join("blocked_fps.srt");
    for (src_fps, tgt_fps) in [(1e308, 1e-308), (1e-308, 1e308)] {
        let err = operation_fails(
            &data,
            json!({
                "action": "apply",
                "source": burst_wav.to_string_lossy(),
                "subtitles": burst_sub.to_string_lossy(),
                "output": blocked_out.to_string_lossy(),
                "source_fps": src_fps,
                "target_fps": tgt_fps,
            }),
        );
        assert!(err.contains("positive finite scale"), "{err}");
        assert!(!blocked_out.exists());
    }

    // 4. Non-array sources value returns a type error even when a valid source is also present.
    for malformed in [json!(burst_wav.to_string_lossy()), json!(42), json!(true)] {
        let err = operation_fails(
            &data,
            json!({
                "action": "analyze",
                "source": burst_wav.to_string_lossy(),
                "sources": malformed,
                "subtitles": burst_sub.to_string_lossy(),
            }),
        );
        assert!(
            err.contains("sources") || err.contains("not a list of paths"),
            "expected sources type error for {malformed}, got: {err}"
        );
    }
}

#[test]
fn pure_tones_are_rejected_and_independent_real_speech_captions_align_accurately() {
    let dir = scratch("tone-reject-and-real-captions");
    let data = dir.data();

    // 1. Pure 440 Hz tone bursts must be rejected as non-speech (never aligned with high confidence).
    let tone_wav = dir.join("tone_440hz.wav");
    tone_burst_wav(&tone_wav, 5_000, &[(1_000, 1_300), (3_000, 3_300)]);
    let tone_sub = dir.join("tone.srt");
    fs::write(
        &tone_sub,
        srt_text(&[(1_250, 1_550, "Tone 1"), (3_250, 3_550, "Tone 2")]),
    )
    .unwrap();
    let tone_err = operation_fails(
        &data,
        json!({
            "action": "analyze",
            "source": tone_wav.to_string_lossy(),
            "subtitles": tone_sub.to_string_lossy(),
        }),
    );
    assert!(
        tone_err.contains("no detectable speech"),
        "440 Hz sine bursts must be refused as non-speech: {tone_err}"
    );

    // 2. Default uncapped drift recovers ITU-R BT.709 60/24 = 2.5x and 24/60 = 0.4x automatically.
    for (label, scale, total_ms) in [
        ("bt709-250pct", 2.5f64, 30_000u64),
        ("bt709-40pct", 0.4, 8_000),
    ] {
        let cue_starts = [1_000u64, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000];
        let bursts: Vec<(u64, u64)> = cue_starts
            .iter()
            .map(|&t| {
                let onset = (((t as f64 * scale + 300.0).round() as u64) / 20) * 20;
                (onset, onset + 180)
            })
            .collect();
        let wav = dir.join(format!("{label}.wav"));
        let srt = dir.join(format!("{label}.srt"));
        burst_wav(&wav, total_ms, &bursts);
        let cues: Vec<(u64, u64, &str)> = cue_starts
            .iter()
            .map(|&t| (t, t + 180, "BT.709 drift"))
            .collect();
        fs::write(&srt, srt_text(&cues)).unwrap();
        let res = operation(
            &data,
            json!({
                "action": "analyze",
                "source": wav.to_string_lossy(),
                "subtitles": srt.to_string_lossy(),
                "detect_segments": false,
            }),
        );
        let file = &res["files"][0];
        assert_eq!(file["matched"], json!(8), "{label}: {file}");
        assert_eq!(file["drift_detected"], json!(true), "{label}: {file}");
        assert_eq!(file["confidence"], json!("high"), "{label}: {file}");
        assert!(
            (file["scale"].as_f64().unwrap() - scale).abs() <= 0.015,
            "{label}: expected scale {scale}, got {file}"
        );
    }

    // 3. Independent human-timed captions on real spoken English audiobook recording
    //    (`tests/fixtures/spoken_language/english_speech_alt.mp3`) — zero peeking at
    //    `speech_segment_list`! Ground-truth timings are the actual spoken sentence starts
    //    spotted directly from the recording; we apply a known -2,800 ms shift (subtitles
    //    2.8 s early) and verify default CLI `apply` recovers the true +2,800 ms offset
    //    and lands every cue on the real spoken sentences.
    let audiobook_mp3 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech_alt.mp3");
    let audiobook_truth: &[(u64, u64, &str)] = &[
        (
            9_400,
            16_500,
            "He had learned to make his tall, bony body to seem all loose-jointed relaxation, no matter how he felt.",
        ),
        (
            17_600,
            25_500,
            "But the oversized hands in his pockets were clenched so tightly that the nails were cutting into his palms.",
        ),
        (
            26_800,
            31_600,
            "Every tick of the old-fashioned clock sent a throb racing through his brain.",
        ),
        (
            32_500,
            37_900,
            "Every rustle of the pages seemed to release a fresh shot of adrenaline into his bloodstream.",
        ),
        (
            38_900,
            43_900,
            "This time, his mind was pleading, it has to be right this time.",
        ),
        (
            45_900,
            49_200,
            "Jordan finished his reading and shoved the folder back.",
        ),
        (
            50_150,
            54_200,
            "He reached for his pipe, sighed, and then nodded slowly.",
        ),
        (
            55_550,
            59_900,
            "A nice job of researching, Phillips, and it might make a good feature for the paper.",
        ),
    ];
    let shift_ms: u64 = 2_800;
    let shifted_audiobook: Vec<(u64, u64, &str)> = audiobook_truth
        .iter()
        .map(|&(s, e, text)| (s - shift_ms, e - shift_ms, text))
        .collect();
    let audiobook_in_srt = dir.join("audiobook_early.srt");
    let audiobook_out_srt = dir.join("audiobook_aligned.srt");
    fs::write(&audiobook_in_srt, srt_text(&shifted_audiobook)).unwrap();

    let audiobook_res = operation(
        &data,
        json!({
            "action": "apply",
            "source": audiobook_mp3.to_string_lossy(),
            "subtitles": audiobook_in_srt.to_string_lossy(),
            "output": audiobook_out_srt.to_string_lossy(),
        }),
    );
    let ab_file = &audiobook_res["files"][0];
    assert_eq!(
        ab_file["matched"],
        json!(audiobook_truth.len()),
        "all 8 independent audiobook captions matched real speech: {ab_file}"
    );
    assert_eq!(
        ab_file["confidence"],
        json!("high"),
        "independent real audiobook alignment reaches high confidence: {ab_file}"
    );
    assert!(
        (ab_file["offset_ms"].as_f64().unwrap() - shift_ms as f64).abs() <= 100.0,
        "recovered true +2800 ms offset on independent real audiobook captions: {ab_file}"
    );
    let ab_written = parse_srt(&fs::read_to_string(&audiobook_out_srt).unwrap()).unwrap();
    assert_eq!(ab_written.len(), audiobook_truth.len());
    for (aligned, &(truth_start, _, line)) in ab_written.iter().zip(audiobook_truth) {
        assert_eq!(aligned.text, line);
        assert!(
            (aligned.start_ms as i64 - truth_start as i64).abs() <= 150,
            "aligned cue {aligned:?} landed within 150 ms of independent human-timed onset {truth_start} ms"
        );
    }

    // 4. Independent human-timed captions on real spoken English Shakespeare recording
    //    (`tests/fixtures/spoken_language/english_speech.mp3`), shifted +3,200 ms late,
    //    aligned under full default configuration.
    let henry_mp3 = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let henry_truth: &[(u64, u64, &str)] = &[
        (
            600,
            4_500,
            "But when the blast of war blows in our ears, then imitate the action of the tiger:",
        ),
        (
            5_050,
            9_600,
            "Stiffen the sinews, conjure up the blood, disguise fair nature with hard-favoured rage:",
        ),
        (10_550, 12_500, "Then lend the eye a terrible aspect;"),
        (
            13_100,
            15_800,
            "Let it pry through the portage of the head like the brass cannon;",
        ),
        (
            16_800,
            25_200,
            "Let the brow o'erwhelm it as fearfully as doth a galled rock o'erhang and jutty his confounded base.",
        ),
        (
            26_750,
            32_300,
            "Now set the teeth and stretch the nostril wide, hold hard the breath and bend up every spirit.",
        ),
        (
            33_500,
            37_300,
            "On, on, you noble English, whose blood is fet from fathers of war-proof!",
        ),
        (
            38_400,
            45_400,
            "Fathers that, like so many Alexanders, have in these parts from morn till even fought.",
        ),
        (
            46_500,
            51_000,
            "Dishonour not your mothers; now attest that those whom you called fathers did beget you.",
        ),
        (
            52_000,
            55_100,
            "Be copy now to men of grosser blood, and teach them how to war.",
        ),
    ];
    let late_shift_ms: u64 = 3_200;
    let shifted_henry: Vec<(u64, u64, &str)> = henry_truth
        .iter()
        .map(|&(s, e, text)| (s + late_shift_ms, e + late_shift_ms, text))
        .collect();
    let henry_in_srt = dir.join("henry_late.srt");
    let henry_out_srt = dir.join("henry_aligned.srt");
    fs::write(&henry_in_srt, srt_text(&shifted_henry)).unwrap();

    let henry_res = operation(
        &data,
        json!({
            "action": "apply",
            "source": henry_mp3.to_string_lossy(),
            "subtitles": henry_in_srt.to_string_lossy(),
            "output": henry_out_srt.to_string_lossy(),
        }),
    );
    let h_file = &henry_res["files"][0];
    assert!(
        h_file["matched"].as_u64().unwrap() >= 8,
        "independent Henry V captions matched real speech: {h_file}"
    );
    assert!(
        (h_file["offset_ms"].as_f64().unwrap() + late_shift_ms as f64).abs() <= 150.0,
        "recovered true -3200 ms offset on independent real Shakespeare captions: {h_file}"
    );
    assert!(
        h_file["residual_ms"]["mad"].as_f64().unwrap() <= 90.0,
        "residual MAD on independent Shakespeare captions stays within ITU-R BT.1359-1 90 ms acceptability: {h_file}"
    );
    let h_written = parse_srt(&fs::read_to_string(&henry_out_srt).unwrap()).unwrap();
    assert_eq!(h_written.len(), henry_truth.len());
    for (aligned, &(truth_start, _, line)) in h_written.iter().zip(henry_truth) {
        assert_eq!(aligned.text, line);
        assert!(
            (aligned.start_ms as i64 - truth_start as i64).abs() <= 250,
            "aligned cue {aligned:?} landed within 250 ms of independent human-timed onset {truth_start} ms"
        );
    }

    // 5. Report write failure into a file-parent path reports the report error explicitly
    //    while preserving the aligned output on disk.
    let blocker = dir.join("file_not_dir");
    fs::write(&blocker, b"existing file").unwrap();
    let bad_report = blocker.join("report.json");
    let preserved_out = dir.join("preserved_aligned.srt");
    let report_err = operation_fails(
        &data,
        json!({
            "action": "apply",
            "source": audiobook_mp3.to_string_lossy(),
            "subtitles": audiobook_in_srt.to_string_lossy(),
            "output": preserved_out.to_string_lossy(),
            "report": bad_report.to_string_lossy(),
        }),
    );
    assert!(
        report_err.contains("Aligned output preserved") && report_err.contains("report"),
        "report write failure must remain visible and mention preserved output: {report_err}"
    );
    assert!(preserved_out.is_file(), "aligned output preserved on disk");
    let preserved_cues = parse_srt(&fs::read_to_string(&preserved_out).unwrap()).unwrap();
    assert_eq!(preserved_cues.len(), audiobook_truth.len());
}
