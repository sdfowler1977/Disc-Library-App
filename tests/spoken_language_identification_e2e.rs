//! End-to-end tests for spoken-language identification over real recorded
//! speech across twenty modeled languages plus an unsupported-language speech
//! fixture through the shipped binary: CLI, `--serve` RPC, settings registry,
//! and the operations panel.
//!
//! All audio fixtures under `tests/fixtures/spoken_language` are real held-out
//! speech recordings decoded by the same in-house decoder the detector runs in
//! production. There are no mocks and no external programs beyond the binary
//! under test itself.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

/// A scratch directory inside the lane's own tree, as the location rule
/// requires of every disposable file a test writes.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-spoken-language-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// One of the recorded speech fixtures.
fn fixture(name: &str) -> PathBuf {
    Path::new("tests/fixtures/spoken_language").join(name)
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Read one track of the report.
fn track_of(report: &Value, source: usize, track: usize) -> &Value {
    &report["sources"][source]["tracks"][track]
}

/// Original fourteen cross-domain held-out public-domain read speech clips
/// across seven languages (two clips per language).
const CORE_SPEECH: &[(&str, &str)] = &[
    ("english_speech.mp3", "eng"),
    ("english_speech_alt.mp3", "eng"),
    ("spanish_speech.mp3", "spa"),
    ("spanish_speech_alt.mp3", "spa"),
    ("french_speech.mp3", "fra"),
    ("french_speech_alt.mp3", "fra"),
    ("german_speech.mp3", "deu"),
    ("german_speech_alt.mp3", "deu"),
    ("italian_speech.mp3", "ita"),
    ("italian_speech_alt.mp3", "ita"),
    ("portuguese_speech.mp3", "por"),
    ("portuguese_speech_alt.mp3", "por"),
    ("russian_speech.mp3", "rus"),
    ("russian_speech_alt.mp3", "rus"),
];

/// Expanded held-out real speech fixtures spanning nine additional languages
/// in the twenty-language catalog.
const EXPANDED_SPEECH: &[(&str, &str)] = &[
    ("arabic_speech.mp3", "ara"),
    ("hindi_speech.mp3", "hin"),
    ("japanese_speech.mp3", "jpn"),
    ("korean_speech.mp3", "kor"),
    ("dutch_speech.mp3", "nld"),
    ("polish_speech.mp3", "pol"),
    ("turkish_speech.mp3", "tur"),
    ("vietnamese_speech.mp3", "vie"),
    ("mandarin_speech.mp3", "zho"),
];

/// Every language modeled by the embedded acoustic detector.
const KNOWN: &[&str] = &[
    "ara", "ces", "deu", "ell", "eng", "fin", "fra", "hin", "ita", "jpn", "kor", "nld", "pol",
    "por", "rus", "spa", "swe", "tur", "vie", "zho",
];

/// Accuracy floors across held-out real speech clips.
const CORE_READ_CORRECTLY: usize = 11;
const EXPANDED_READ_CORRECTLY: usize = 8;

/// The reasons the detector may give for a reading.
const REASONS: &[&str] = &[
    "identified",
    "low_confidence",
    "close_candidates",
    "unsupported_language",
    "not_enough_speech",
    "mostly_not_speech",
];

/// Whether a reading may be trusted to speak for the audio.
fn is_trusted(reading: &Value, floor: f64) -> bool {
    reading["uncertain"] == json!(false)
        && reading["detected"] != json!("und")
        && reading["confidence"].as_f64().unwrap_or(0.0) >= floor
}

/// The language is read from the audio itself, and the reading carries the
/// evidence behind it.
#[test]
fn real_speech_is_read_from_the_audio_and_the_answer_carries_its_evidence() {
    let dir = scratch("languages");
    for (file, _) in CORE_SPEECH.iter().chain(EXPANDED_SPEECH.iter()) {
        let report = cli(
            &dir,
            &[
                "--spoken-language",
                &json!({"source": fixture(file)}).to_string(),
            ],
        );
        assert_eq!(report["supported_languages"], json!(KNOWN.len()), "{report}");
        let track = track_of(&report, 0, 0);

        let detected = track["detected"].as_str().expect("a detected language");
        assert!(KNOWN.contains(&detected), "{file} named {detected}: {report}");
        assert_eq!(
            track["language_name"],
            json!(models_name(detected)),
            "{file}: {report}"
        );

        let confidence = track["confidence"].as_f64().expect("a confidence");
        assert!(confidence > 0.0, "{file}: {report}");
        assert!(confidence <= 1.0, "{file}: {report}");

        let reason = track["reason"].as_str().expect("a reason");
        assert!(REASONS.contains(&reason), "{file}: {report}");
        assert_eq!(
            track["uncertain"],
            json!(reason != "identified"),
            "{file}: {report}"
        );

        assert!(
            track["speech_seconds"].as_f64().unwrap_or(0.0) > 5.0,
            "{file} carried no speech: {report}"
        );
        assert!(
            track["syllables"].as_u64().unwrap_or(0) > 10,
            "{file} carried no syllables: {report}"
        );

        let candidates = track["candidates"].as_array().expect("candidates");
        assert!(candidates.len() >= 2, "{file}: {report}");
        assert_eq!(candidates[0]["language"], json!(detected), "{file}: {report}");
        let mut previous = 1.0;
        for candidate in candidates {
            let share = candidate["confidence"].as_f64().expect("a share");
            assert!(share <= previous + 1e-9, "{file}: {report}");
            previous = share;
        }
    }
}

/// Regression test for Blocker 1: real English speech must be identified as
/// English with high confidence rather than mislabeled as German, and held-out
/// accuracy across both the fourteen original fixtures and the expanded
/// twenty-language suite must clear high floors.
#[test]
fn the_detector_reads_the_languages_it_is_held_to() {
    let dir = scratch("accuracy");
    let mut core_readings = Vec::new();
    for (file, expected) in CORE_SPEECH {
        let report = cli(
            &dir,
            &[
                "--spoken-language",
                &json!({"source": fixture(file)}).to_string(),
            ],
        );
        let track = track_of(&report, 0, 0);
        if *file == "english_speech.mp3" {
            assert_eq!(
                track["detected"],
                json!("eng"),
                "real English speech must be identified as English: {report}"
            );
            assert_eq!(track["language_name"], json!("English"), "{report}");
            assert_eq!(track["uncertain"], json!(false), "{report}");
            assert_eq!(track["reason"], json!("identified"), "{report}");
            assert!(
                track["confidence"].as_f64().unwrap_or(0.0) >= 0.85,
                "{report}"
            );
        }
        core_readings.push((
            *file,
            *expected,
            track["detected"].as_str().unwrap_or("").to_string(),
        ));
    }
    let core_correct = core_readings
        .iter()
        .filter(|(_, expected, detected)| *expected == detected.as_str())
        .count();
    assert!(
        core_correct >= CORE_READ_CORRECTLY,
        "only {core_correct} of {} core spoken fixtures matched (floor {CORE_READ_CORRECTLY}): {core_readings:?}",
        CORE_SPEECH.len()
    );

    let mut expanded_readings = Vec::new();
    for (file, expected) in EXPANDED_SPEECH {
        let report = cli(
            &dir,
            &[
                "--spoken-language",
                &json!({"source": fixture(file)}).to_string(),
            ],
        );
        let track = track_of(&report, 0, 0);
        expanded_readings.push((
            *file,
            *expected,
            track["detected"].as_str().unwrap_or("").to_string(),
        ));
    }
    let expanded_correct = expanded_readings
        .iter()
        .filter(|(_, expected, detected)| *expected == detected.as_str())
        .count();
    assert!(
        expanded_correct >= EXPANDED_READ_CORRECTLY,
        "only {expanded_correct} of {} expanded fixtures matched (floor {EXPANDED_READ_CORRECTLY}): {expanded_readings:?}",
        EXPANDED_SPEECH.len()
    );
}

/// Regression test for Blocker 2: real speech in an unmodeled language
/// (Swahili) must produce an explicit `unsupported_language` result rather
/// than forcing a confident label from the modeled set.
#[test]
fn unsupported_language_speech_is_explicitly_reported() {
    let dir = scratch("unsupported");
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("swahili_speech.mp3")}).to_string(),
        ],
    );
    assert_eq!(report["supported_languages"], json!(20), "{report}");
    let track = track_of(&report, 0, 0);
    assert_eq!(track["detected"], json!("und"), "{report}");
    assert_eq!(track["language_name"], json!("Unsupported language"), "{report}");
    assert_eq!(track["uncertain"], json!(true), "{report}");
    assert_eq!(track["supported_language"], json!(false), "{report}");
    assert_eq!(track["reason"], json!("unsupported_language"), "{report}");
    assert!(
        track["speech_seconds"].as_f64().unwrap_or(0.0) > 5.0,
        "Swahili fixture must contain real speech: {report}"
    );
    assert!(
        !track["candidates"].as_array().expect("candidates").is_empty(),
        "closest modeled candidates are still reported for transparency: {report}"
    );
}

/// Regression test for Blocker 3: short spoken clips under WINDOW_SECONDS
/// (10s and 5s of real English speech) must be identified rather than
/// discarded with `not_enough_speech` and empty candidates.
#[test]
fn short_real_speech_is_identified_rather_than_discarded() {
    let dir = scratch("short_speech");
    for seconds in [10.0, 5.0] {
        let report = cli(
            &dir,
            &[
                "--spoken-language",
                &json!({
                    "source": fixture("english_speech.mp3"),
                    "analysis_seconds": seconds,
                })
                .to_string(),
            ],
        );
        let track = track_of(&report, 0, 0);
        assert_eq!(
            track["detected"],
            json!("eng"),
            "{seconds}s English clip was not identified: {report}"
        );
        assert_eq!(track["language_name"], json!("English"), "{report}");
        assert_eq!(track["uncertain"], json!(false), "{report}");
        assert_eq!(track["reason"], json!("identified"), "{report}");
        assert!(
            track["speech_seconds"].as_f64().unwrap_or(0.0) >= 2.0,
            "{report}"
        );
        let candidates = track["candidates"].as_array().expect("candidates");
        assert!(!candidates.is_empty(), "{seconds}s clip had no candidates: {report}");
        assert_eq!(candidates[0]["language"], json!("eng"), "{report}");
        let segments = track["segments"].as_array().expect("segments");
        assert!(!segments.is_empty(), "{seconds}s clip had no segments: {report}");
    }
}

/// Regression test for Blocker 4 and R16: multi-source and multi-track
/// parallel analysis produces deterministic identical results across worker
/// counts, honors explicit user-requested worker counts without clamping, and
/// uses all available host cores in YOLO mode without an explicit worker count.
#[test]
fn multicore_dispatch_is_deterministic_and_honors_workers_and_yolo() {
    let dir = scratch("multicore");
    let container = dir.join("multi.mkv");
    build_container(
        &container,
        &[
            ("english_speech.mp3", *b"eng"),
            ("french_speech.mp3", *b"fra"),
            ("spanish_speech.mp3", *b"spa"),
        ],
    );

    let serial = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "sources": [container, fixture("german_speech_alt.mp3")],
                "analysis_seconds": 15.0,
                "workers": 1,
            })
            .to_string(),
        ],
    );
    let parallel = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "sources": [container, fixture("german_speech_alt.mp3")],
                "analysis_seconds": 15.0,
                "workers": 4,
            })
            .to_string(),
        ],
    );
    assert_eq!(serial["workers"], json!(1), "{serial}");
    assert_eq!(parallel["workers"], json!(4), "{parallel}");
    assert_eq!(
        serial["sources"], parallel["sources"],
        "parallel multicore dispatch must match single-worker output deterministically"
    );

    // Explicit user-requested worker count above host cores must not be clamped (R16).
    let high_workers = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": fixture("english_speech.mp3"),
                "analysis_seconds": 8.0,
                "workers": 64,
            })
            .to_string(),
        ],
    );
    assert_eq!(high_workers["workers"], json!(64), "{high_workers}");

    // YOLO without explicit workers uses all available CPU cores.
    let yolo = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": fixture("english_speech.mp3"),
                "analysis_seconds": 8.0,
                "resource_mode": "yolo",
            })
            .to_string(),
        ],
    );
    let host_cpus = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1);
    assert_eq!(yolo["workers"], json!(host_cpus), "{yolo}");
}

/// The stretches of the source that carry the language are named.
#[test]
fn the_stretches_that_carry_the_language_are_named() {
    let dir = scratch("segments");
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3")}).to_string(),
        ],
    );
    let track = track_of(&report, 0, 0);
    let segments = track["segments"].as_array().expect("segments");
    assert!(!segments.is_empty(), "{report}");
    let mut previous_end = 0u64;
    for segment in segments {
        let start = segment["start_ms"].as_u64().expect("a start");
        let end = segment["end_ms"].as_u64().expect("an end");
        assert!(end > start, "a segment does not move: {report}");
        assert!(start >= previous_end, "segments overlap: {report}");
        let language = segment["language"].as_str().expect("a language");
        assert!(KNOWN.contains(&language), "{report}");
        let confidence = segment["confidence"].as_f64().expect("a confidence");
        assert!(confidence > 0.0 && confidence <= 1.0, "{report}");
        previous_end = end;
    }
    let analyzed_ms = (track["analyzed_seconds"].as_f64().unwrap_or(0.0) * 1000.0) as u64;
    assert!(
        previous_end <= analyzed_ms,
        "a segment runs past the audio: {report}"
    );
    assert_eq!(
        segments[0]["start_ms"],
        json!(0),
        "the reading does not start at the beginning of the audio: {report}"
    );
}

/// A clip that changes language halfway is not presented as one confident
/// language.
#[test]
fn a_clip_that_changes_language_is_not_presented_as_one_language() {
    let dir = scratch("mixed");
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("mixed_speech.mp3")}).to_string(),
        ],
    );
    let track = track_of(&report, 0, 0);
    let segments = track["segments"].as_array().expect("segments");
    let mut languages: Vec<&str> = segments
        .iter()
        .filter_map(|segment| segment["language"].as_str())
        .collect();
    languages.sort_unstable();
    languages.dedup();
    assert!(
        languages.len() > 1 || track["uncertain"] == json!(true),
        "a clip that changes language was read as one confident language: {report}"
    );
}

/// Silence and music carry no language, and are not given one.
#[test]
fn silence_and_music_are_not_given_a_language() {
    let dir = scratch("nomusic");
    for file in ["silence.mp3", "instrumental_audio.mp3"] {
        let report = cli(
            &dir,
            &[
                "--spoken-language",
                &json!({"source": fixture(file)}).to_string(),
            ],
        );
        let track = track_of(&report, 0, 0);
        assert_eq!(track["uncertain"], json!(true), "{file}: {report}");
        assert_eq!(track["detected"], json!("und"), "{file}: {report}");
        assert!(
            track["confidence"].as_f64().unwrap_or(1.0) < 0.5,
            "{file} was named with confidence: {report}"
        );
        assert!(
            !track["reason"].as_str().unwrap_or("").is_empty(),
            "{file} gave no reason: {report}"
        );
    }
}

/// The report is written where the request asked for it, and holds what the
/// operation returned.
#[test]
fn the_report_is_written_where_it_was_asked_for() {
    let dir = scratch("report");
    let report_path = dir.join("spoken-language.json");
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": fixture("spanish_speech.mp3"),
                "report": report_path,
            })
            .to_string(),
        ],
    );
    let written: Value = serde_json::from_str(
        &fs::read_to_string(&report_path).expect("the report is written"),
    )
    .expect("the report is one JSON document");
    assert_eq!(written, report, "the written report differs from the answer");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": fixture("spanish_speech.mp3"),
                "report": report_path,
            })
            .to_string(),
        ],
    );
    assert!(error.contains("already exists"), "{error}");
}

/// Build a real Matroska file holding one audio track per speech, each
/// tagged with the language the container claims for it.
fn build_container(path: &Path, tracks: &[(&str, [u8; 3])]) {
    let mut audio = Vec::new();
    for (index, (file, language)) in tracks.iter().enumerate() {
        let bytes = fs::read(fixture(file)).expect("the fixture is there");
        let mut pcm = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&bytes)
            .expect("the fixture decodes");
        pcm.language = *language;
        pcm.name = (*file).to_string();
        let (codec_private, frames) =
            disc_library::audio_codecs::flac::encode_flac_packets(&pcm).expect("the speech encodes");
        let rate = u64::from(pcm.sample_rate.max(1));
        let mut position = 0u64;
        let mut packets = Vec::with_capacity(frames.len());
        for (data, samples) in frames {
            let timestamp_ms = (position * 1000) / rate;
            let duration_ms = ((u64::from(samples) * 1000) / rate).max(1);
            position += u64::from(samples);
            packets.push(disc_library::media_pipeline::mkv::MkvPacket {
                timestamp_ms,
                duration_ms,
                keyframe: true,
                data,
            });
        }
        audio.push(disc_library::media_pipeline::mkv::MkvAudioTrack {
            codec_id: "A_FLAC".to_owned(),
            codec_private,
            sample_rate: pcm.sample_rate,
            channels: pcm.channels,
            bit_depth: 24,
            language: *language,
            name: (*file).to_string(),
            default_track: index == 0,
            codec_delay_ns: 0,
            packets,
        });
    }
    disc_library::media_pipeline::mkv::write_mkv(path, None, &audio)
        .expect("the container is written");
}

/// Every track of a disc is read on its own, and the tag the container
/// carries is reported beside the reading.
#[test]
fn every_track_of_a_disc_is_read_on_its_own() {
    let dir = scratch("tracks");
    let container = dir.join("disc.mkv");
    build_container(
        &container,
        &[
            ("english_speech.mp3", *b"eng"),
            ("spanish_speech.mp3", *b"spa"),
        ],
    );

    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": container}).to_string(),
        ],
    );
    let tracks = report["sources"][0]["tracks"].as_array().expect("tracks");
    assert_eq!(tracks.len(), 2, "{report}");
    assert_eq!(tracks[0]["declared"], json!("eng"), "{report}");
    assert_eq!(tracks[0]["detected"], json!("eng"), "{report}");
    assert_eq!(tracks[1]["declared"], json!("spa"), "{report}");
    assert_eq!(tracks[1]["detected"], json!("spa"), "{report}");
    for track in tracks {
        assert!(
            track["speech_seconds"].as_f64().unwrap_or(0.0) > 5.0,
            "a track carried no speech: {report}"
        );
        assert!(
            !track["candidates"].as_array().expect("candidates").is_empty(),
            "{report}"
        );
    }
}

/// A track whose speech is in another language than its tag is named, and
/// a track is never chosen silently in a language the user did not ask for.
#[test]
fn a_track_in_the_wrong_language_is_never_chosen_silently() {
    let dir = scratch("mismatch");
    let container = dir.join("mistagged.mkv");
    build_container(
        &container,
        &[
            ("english_speech.mp3", *b"spa"),
            ("spanish_speech.mp3", *b"eng"),
        ],
    );

    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": container}).to_string(),
        ],
    );
    let tracks = report["sources"][0]["tracks"].as_array().expect("tracks");
    assert_eq!(tracks.len(), 2, "{report}");
    let floor = report["minimum_confidence"].as_f64().unwrap_or(0.0);

    let mismatched = report["sources"][0]["mismatched_tracks"]
        .as_array()
        .expect("mismatched tracks");
    assert_eq!(mismatched, &vec![json!(0), json!(1)], "{report}");
    for track in mismatched {
        let track = track.as_u64().expect("a track number") as usize;
        let reading = &tracks[track];
        assert!(
            is_trusted(reading, floor),
            "a reading that was not trusted was called a disagreement: {report}"
        );
        assert_ne!(reading["detected"], reading["declared"], "{report}");
    }

    for policy in ["preserve_all", "prefer_detected", "keep_tagged"] {
        for wanted in ["spa", "eng"] {
            let report = cli(
                &dir,
                &[
                    "--spoken-language",
                    &json!({
                        "source": container,
                        "preferred_languages": wanted,
                        "mismatch_policy": policy,
                    })
                    .to_string(),
                ],
            );
            let source = &report["sources"][0];
            let leading = source["leading_track"].as_u64().expect("a leading track") as usize;
            let reading = &source["tracks"][leading];
            if source["may_truncate"] != json!(true) {
                continue;
            }
            if is_trusted(reading, floor) {
                assert_eq!(
                    reading["detected"],
                    json!(wanted),
                    "the delivery was cut down to a track that speaks another language: {report}"
                );
            } else {
                assert_eq!(
                    reading["declared"],
                    json!(wanted),
                    "the delivery was cut down to a track that was not known to speak what was asked for: {report}"
                );
            }
        }
    }

    let wanted = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": container,
                "preferred_languages": "spa",
                "mismatch_policy": "prefer_detected",
            })
            .to_string(),
        ],
    );
    let source = &wanted["sources"][0];
    let leading = source["leading_track"].as_u64().expect("a leading track") as usize;
    let reading = &source["tracks"][leading];
    assert_eq!(leading, 1, "{wanted}");
    assert_eq!(reading["detected"], json!("spa"), "{wanted}");
    assert_eq!(source["matches_preference"], json!(true), "{wanted}");
}

/// A track in the wrong language is never dropped without being said.
#[test]
fn a_mistagged_track_is_kept_and_the_mismatch_is_said() {
    let dir = scratch("keepall");
    let container = dir.join("mistagged.mkv");
    build_container(
        &container,
        &[
            ("english_speech.mp3", *b"spa"),
            ("spanish_speech.mp3", *b"eng"),
        ],
    );

    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({
                "source": container,
                "mismatch_policy": "preserve_all",
            })
            .to_string(),
        ],
    );
    assert_eq!(report["mismatch_policy"], json!("preserve_all"), "{report}");
    let tracks = report["sources"][0]["tracks"].as_array().expect("tracks");
    assert_eq!(tracks.len(), 2, "a track was dropped: {report}");
    assert!(
        !report["sources"][0]["reason"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "no reason was given: {report}"
    );
    assert_eq!(
        report["sources"][0]["order"],
        json!([0, 1]),
        "the tracks were reordered: {report}"
    );
}

/// Values that cannot be honoured are refused, and the operation still works
/// afterwards.
#[test]
fn impossible_values_are_refused_and_the_operation_still_runs() {
    let dir = scratch("refusals");
    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "minimum_confidence": 2.0})
                .to_string(),
        ],
    );
    assert!(error.contains("minimum_confidence"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "analysis_seconds": -1.0})
                .to_string(),
        ],
    );
    assert!(error.contains("analysis_seconds"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "window_seconds": 0.0}).to_string(),
        ],
    );
    assert!(error.contains("window_seconds"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "mismatch_policy": "guess"})
                .to_string(),
        ],
    );
    assert!(error.contains("mismatch_policy"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "resource_mode": "turbo_bogus"})
                .to_string(),
        ],
    );
    assert!(error.contains("resource_mode"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "zzz_bogus": 1}).to_string(),
        ],
    );
    assert!(error.contains("zzz_bogus"), "{error}");

    let error = cli_error(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": dir.join("missing.mp3")}).to_string(),
        ],
    );
    assert!(error.contains("missing.mp3"), "{error}");

    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3")}).to_string(),
        ],
    );
    let track = track_of(&report, 0, 0);
    assert_eq!(track["detected"], json!("eng"), "{report}");
    assert!(
        track["confidence"].as_f64().unwrap_or(0.0) > 0.0,
        "{report}"
    );
}

/// Every knob of the reading is a runtime setting, and a saved setting
/// reaches the operation.
#[test]
fn saved_settings_reach_the_operation() {
    let dir = scratch("settings");

    let described = cli(&dir, &["--settings-describe"]);
    let text = described.to_string();
    for key in [
        "disc.spoken_language_minimum_confidence",
        "disc.spoken_language_analysis_seconds",
        "disc.spoken_language_window_seconds",
        "disc.spoken_language_window_hop_seconds",
        "disc.spoken_language_min_speech_seconds",
        "disc.spoken_language_min_speech_share",
        "disc.spoken_language_workers",
        "disc.spoken_language_resource_mode",
        "disc.spoken_language_mismatch_policy",
        "disc.spoken_language_check",
    ] {
        assert!(text.contains(key), "the registry does not publish {key}");
    }

    cli(
        &dir,
        &["--settings-set", "disc.spoken_language_minimum_confidence=0.75"],
    );
    cli(
        &dir,
        &["--settings-set", "disc.spoken_language_window_seconds=12.0"],
    );
    cli(
        &dir,
        &["--settings-set", "disc.spoken_language_workers=3"],
    );
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3")}).to_string(),
        ],
    );
    assert_eq!(report["minimum_confidence"], json!(0.75), "{report}");
    assert_eq!(report["window_seconds"], json!(12.0), "{report}");
    assert_eq!(report["workers"], json!(3), "{report}");

    cli(
        &dir,
        &[
            "--settings-set",
            r#"spoken_language={"minimum_confidence":0.25,"analysis_seconds":12.5,"window_hop_seconds":6.0}"#,
        ],
    );
    let report = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3")}).to_string(),
        ],
    );
    assert_eq!(report["minimum_confidence"], json!(0.25), "{report}");
    assert_eq!(report["analysis_seconds"], json!(12.5), "{report}");
    assert_eq!(report["window_hop_seconds"], json!(6.0), "{report}");

    let error = cli_error(
        &dir,
        &["--settings-set", "disc.spoken_language_minimum_confidence=4"],
    );
    assert!(error.contains("minimum_confidence"), "{error}");
}

/// The demand for certainty belongs to the caller: the same speech is read
/// the same way, and a stricter demand only makes the reading uncertain.
#[test]
fn the_demand_for_certainty_is_the_callers_own() {
    let dir = scratch("floor");
    let lax = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "minimum_confidence": 0.0})
                .to_string(),
        ],
    );
    let strict = cli(
        &dir,
        &[
            "--spoken-language",
            &json!({"source": fixture("english_speech.mp3"), "minimum_confidence": 0.999})
                .to_string(),
        ],
    );
    assert_eq!(lax["minimum_confidence"], json!(0.0), "{lax}");
    assert_eq!(strict["minimum_confidence"], json!(0.999), "{strict}");

    let lax_track = track_of(&lax, 0, 0);
    let strict_track = track_of(&strict, 0, 0);
    assert_eq!(lax_track["detected"], strict_track["detected"], "{lax}");
    assert_eq!(lax_track["confidence"], strict_track["confidence"], "{lax}");
    assert_eq!(
        lax_track["candidates"],
        strict_track["candidates"],
        "{lax}"
    );

    assert_eq!(strict_track["uncertain"], json!(true), "{strict}");
    assert!(
        ["low_confidence", "close_candidates"]
            .contains(&strict_track["reason"].as_str().unwrap_or("")),
        "{strict}"
    );
    assert_ne!(lax_track["reason"], json!("low_confidence"), "{lax}");
}

/// The served tool carries the same closed contract, reproduces the CLI
/// reading, and keeps scoped failures local without disrupting unrelated tools.
#[test]
fn the_served_tool_is_strict_and_reproduces_the_cli_result() {
    let dir = scratch("served");
    let mut endpoint = serve(&dir);
    let tools = endpoint.rpc("tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "spoken_language")
        .unwrap_or_else(|| panic!("spoken_language is missing from tools/list"));
    let properties = tool["inputSchema"]["properties"].as_object().unwrap();
    for key in [
        "source",
        "sources",
        "track",
        "report",
        "minimum_confidence",
        "analysis_seconds",
        "window_seconds",
        "window_hop_seconds",
        "min_speech_seconds",
        "min_speech_share",
        "workers",
        "resource_mode",
        "preferred_languages",
        "mismatch_policy",
    ] {
        assert!(
            properties.contains_key(key),
            "the served schema does not publish {key}"
        );
    }
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema is not closed"
    );
    assert!(
        tool["inputSchema"]["properties"].get("zzz_bogus").is_none(),
        "the served schema publishes an unpublished field"
    );

    let input = json!({
        "source": fixture("german_speech_alt.mp3"),
        "minimum_confidence": 0.4,
    });
    let served = endpoint.call("spoken_language", json!({"input": input.to_string()}));
    assert_eq!(served["isError"], false, "{served}");

    let expected = cli(&dir, &["--spoken-language", &input.to_string()]);
    let served_output = &served["structuredContent"];
    assert_eq!(
        served_output["sources"][0]["tracks"][0]["detected"],
        expected["sources"][0]["tracks"][0]["detected"],
        "{served}"
    );
    assert_eq!(
        served_output["sources"][0]["tracks"][0]["confidence"],
        expected["sources"][0]["tracks"][0]["confidence"],
        "{served}"
    );

    // Scoped failure on a nonexistent source must not disrupt subsequent unrelated RPC work.
    let missing_input = json!({"source": dir.join("nonexistent_audio.mp3")});
    let failed = endpoint.call("spoken_language", json!({"input": missing_input.to_string()}));
    assert_eq!(failed["isError"], true, "{failed}");

    let ok_after = endpoint.call(
        "spoken_language",
        json!({"input": json!({"source": fixture("english_speech.mp3"), "analysis_seconds": 8.0}).to_string()}),
    );
    assert_eq!(ok_after["isError"], false, "{ok_after}");
    assert_eq!(
        ok_after["structuredContent"]["sources"][0]["tracks"][0]["detected"],
        json!("eng"),
        "{ok_after}"
    );

    let _ = endpoint.child.kill();
    endpoint.child.wait().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

/// The operations panel declares the whole surface and still verifies.
#[test]
fn the_operations_widget_carries_the_contract_with_a_valid_digest() {
    use sha2::{Digest, Sha256};

    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut document: Value = serde_json::from_str(raw).expect("the operations widget parses");
    let declared = document["content_digest"]
        .as_str()
        .expect("the widget carries a content digest")
        .to_owned();
    document
        .as_object_mut()
        .unwrap()
        .remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );

    let control = &document["controls"]["spoken_language"];
    let fields = control["fields"].as_array().expect("spoken_language fields");
    let flat: Vec<&str> = fields.iter().filter_map(|f| f.as_str()).collect();
    for key in [
        "source:path",
        "sources:list:source.path",
        "track:uint",
        "report:path",
        "minimum_confidence:float",
        "analysis_seconds:float",
        "window_seconds:float",
        "window_hop_seconds:float",
        "min_speech_seconds:float",
        "min_speech_share:float",
        "workers:uint",
        "resource_mode:choice:auto|standard|performance|yolo",
        "preferred_languages:text",
        "mismatch_policy:choice:preserve_all|prefer_detected|keep_tagged",
    ] {
        assert!(flat.contains(&key), "operations.dzv3 is missing {key}");
    }
    assert_eq!(
        control["label"],
        json!("Spoken language reading"),
        "{control}"
    );
}

/// The English name of a language the detector knows.
fn models_name(code: &str) -> &'static str {
    match code {
        "ara" => "Arabic",
        "ces" => "Czech",
        "deu" => "German",
        "ell" => "Greek",
        "eng" => "English",
        "fin" => "Finnish",
        "fra" => "French",
        "hin" => "Hindi",
        "ita" => "Italian",
        "jpn" => "Japanese",
        "kor" => "Korean",
        "nld" => "Dutch",
        "pol" => "Polish",
        "por" => "Portuguese",
        "rus" => "Russian",
        "spa" => "Spanish",
        "swe" => "Swedish",
        "tur" => "Turkish",
        "vie" => "Vietnamese",
        "zho" => "Mandarin Chinese",
        _ => "",
    }
}

struct Endpoint {
    child: Child,
    addr: String,
    key: String,
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Endpoint {
    fn raw_body(&self, body: &str) -> Value {
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        self.raw_body(&body)["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

/// The headless server answers only when MCP is enabled, and it announces its
/// endpoint on stdout once it is listening, so the endpoint line is the
/// readiness signal.
fn serve(dir: &Path) -> Endpoint {
    fs::write(
        dir.join("settings"),
        ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
    )
    .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = process(dir)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut endpoint_line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut endpoint_line)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint_line.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    Endpoint { child, addr, key }
}
