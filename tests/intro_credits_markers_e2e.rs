//! End-to-end coverage of the intro, recap, preview, and end-credits marker
//! operation: the compiled binary's command line against fixture episodes
//! this file encodes with the product's own H.264 and AAC encoders — one
//! episode with a silence boundary, a dark fade and credit-text visuals, and
//! a two-episode batch that shares an opening theme and a credits song —
//! plus the saved and dotted settings merge, the hand-made marker edits, the
//! chapter and sidecar exports, and the strict request contract. Every claim
//! is measured from the shipped binary; no media asset is read from the
//! repository.
//!
//! The fixture geometry is derived from the detector's own arithmetic: at
//! 25 fps sampled at 2 fps the picture stride is thirteen pictures, so the
//! sampled frames of the dark span are pictures 117, 130, 143 and 156 at
//! 4720, 5240, 5760 and 6280 ms, and the credit-text span runs from picture
//! 221 (8880 ms) to picture 338 (13560 ms). The AAC encoder primes 1024
//! samples, so the decoded first silence starts inside block 26 and the
//! intro boundary the detector reads is 5200 ms.

use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture picture size: four macroblocks wide, so one 16-pixel block
/// is one macroblock and every block measurement is exact.
const WIDTH: usize = 64;
const HEIGHT: usize = 64;
const FPS: u32 = 25;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("intro-markers-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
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
// Command line helpers.
// ---------------------------------------------------------------------------

/// The environment names that can seed this operation's fields.
fn operation_envs() -> [&'static str; 20] {
    [
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_SAMPLE_FPS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_BLACK_THRESHOLD",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_BLACK_SPREAD",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_BLACK_MIN_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_SILENCE_THRESHOLD_DB",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_SILENCE_MIN_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_AUDIO_BLOCK_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_MATCH_THRESHOLD",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_MATCH_MIN_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_MATCH_STEP_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_REPEAT_SEARCH_SECONDS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_INTRO_MIN_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_CREDITS_EDGE_DENSITY",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_CREDITS_MIN_MS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_CREDITS_TAIL_SHARE",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_MIN_CONFIDENCE",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_MAX_FRAMES",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_WORKERS",
        "DISC_LIBRARY_INTRO_CREDITS_MARKERS_AUTO_SKIP",
    ]
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in operation_envs() {
        command.env_remove(name);
    }
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// One request through the operation's own command line flag.
fn markers_op(data: &Path, request: &Value) -> Value {
    let text = request.to_string();
    cli_ok(data, &["--intro-credits-markers", text.as_str()])
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key])
}

fn array_of(answer: &Value, key: &str) -> Vec<Value> {
    answer[key]
        .as_array()
        .unwrap_or_else(|| panic!("the answer carries {key}: {answer}"))
        .clone()
}

// ---------------------------------------------------------------------------
// The fixtures: real H.264 pictures and real AAC sound, encoded in-house.
// ---------------------------------------------------------------------------

/// Builds one mono 48 kHz PCM track from `(frequency hertz, sample count)`
/// segments. The phase runs on from the absolute sample index, so two
/// episodes with the same segment layout carry bit-identical spans.
fn pcm_track(segments: &[(f32, usize)]) -> Vec<i16> {
    let mut pcm = Vec::new();
    let mut n = 0usize;
    for &(frequency, count) in segments {
        for _ in 0..count {
            let sample = (2.0 * std::f32::consts::PI * frequency * (n as f32) / 48_000.0).sin()
                * 8192.0;
            pcm.push(sample as i16);
            n += 1;
        }
    }
    pcm
}

/// A checkerboard picture: the harshest possible stand-in for credit text,
/// which sits high on the per-block sparkle metric the detector reads.
fn checkerboard() -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .map(|index| {
            let column = index % WIDTH;
            let row = index / WIDTH;
            if (row + column) % 2 == 0 {
                0
            } else {
                255
            }
        })
        .collect()
}

/// Encodes `frames` pictures — one luma plane per picture from `luma_at` —
/// plus one mono AAC track, as a real H.264 + AAC MP4. Every picture is a
/// keyframe in lossless mode, so the decoded picture is the picture asked
/// for and the sampled-frame timings are exact.
fn write_fixture(path: &Path, frames: usize, luma_at: &dyn Fn(usize) -> Vec<u8>, audio: &[i16]) -> PathBuf {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, FPS, 2_000);
    config.rate_control = RateControlMode::Lossless;
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let frame_us = 1_000_000 / u64::from(FPS);
    let mut writer =
        Mp4Writer::create(path, WIDTH as u32, HEIGHT as u32, FPS, &MediaTags::default(), &[])
            .expect("the fixture is created");
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48_000, 1, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let chroma = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for index in 0..frames {
        let luma = luma_at(index);
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            (index as u64) * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "picture {index} is coded");
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("the video sample is written");
        }
    }
    for encoded in aac.encode_pcm(audio, 0) {
        writer
            .write_audio_sample(audio_id, &encoded.data)
            .expect("the audio sample is written");
    }
    writer.finish().expect("the fixture is finished");
    path.to_path_buf()
}

/// The single-episode fixture every assertion below is computed against:
/// 350 pictures at 25 fps (14 s). Pictures 0..106 are flat 235, 107..162
/// are black, 163..219 are flat 128, and 220..349 are a checkerboard. The
/// mono audio carries a 440 Hz opening, a silence, a 220 Hz bridge, a
/// second silence, and a 300 Hz credits theme, in block-aligned segments
/// totalling 672768 samples (657 whole AAC frames).
fn single_episode_fixture(root: &Path) -> PathBuf {
    let path = root.join("single_episode.mp4");
    let audio = pcm_track(&[
        (440.0, 240_000), // [0, 5000) ms: the opening theme
        (0.0, 76_800),    // [5000, 6600) ms: the first silence
        (220.0, 19_200),  // [6600, 7000) ms: the bridge
        (0.0, 67_200),    // [7000, 8400) ms: the second silence
        (300.0, 269_568), // [8400, 14016) ms: the credits theme
    ]);
    assert_eq!(audio.len(), 672_768);
    write_fixture(
        &path,
        350,
        &|index| {
            if index < 107 {
                vec![235; WIDTH * HEIGHT]
            } else if index < 163 {
                vec![0; WIDTH * HEIGHT]
            } else if index < 220 {
                vec![128; WIDTH * HEIGHT]
            } else {
                checkerboard()
            }
        },
        &audio,
    )
}

/// Two 300-picture (12 s) episodes that share an opening theme (440 Hz over
/// [0, 4000) ms) and a credits song (660 Hz over [9000, 12010) ms) but
/// carry different bridge tones (220 Hz against 180 Hz) — exactly the shape
/// a season has. The batch detector must group the openings and the closings
/// across files; each episode's 3-second credit-text span is too short for
/// the single-file fallback, so only the cross-episode match can find it.
fn batch_fixtures(root: &Path) -> (PathBuf, PathBuf) {
    let dir = root.join("batch");
    fs::create_dir_all(&dir).expect("the batch folder is created");
    let luma_at = |index: usize| -> Vec<u8> {
        if index < 100 {
            vec![235; WIDTH * HEIGHT]
        } else if index < 225 {
            vec![128; WIDTH * HEIGHT]
        } else {
            checkerboard()
        }
    };
    let audio_a = pcm_track(&[(440.0, 192_000), (220.0, 240_000), (660.0, 144_512)]);
    let audio_b = pcm_track(&[(440.0, 192_000), (180.0, 240_000), (660.0, 144_512)]);
    assert_eq!(audio_a.len(), 576_512);
    assert_eq!(audio_b.len(), 576_512);
    let a = write_fixture(&dir.join("ep-a.mp4"), 300, &luma_at, &audio_a);
    let b = write_fixture(&dir.join("ep-b.mp4"), 300, &luma_at, &audio_b);
    (a, b)
}

// ---------------------------------------------------------------------------
// IM-01: the single episode carries an intro and an end-credits marker.
// ---------------------------------------------------------------------------

#[test]
fn the_single_episode_fixture_yields_intro_and_end_credits_markers() {
    let scratch = Scratch::new("single");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    let report = markers_op(&root, &json!({ "action": "analyze", "source": source }));
    assert_eq!(report["operation"], json!("intro_credits_markers"));
    assert_eq!(report["action"], json!("analyze"));

    let episodes = array_of(&report, "episodes");
    assert_eq!(episodes.len(), 1, "one episode: {report}");
    let episode = &episodes[0];
    let duration_ms = episode["duration_ms"].as_u64().expect("the duration is probed");
    assert!(
        (14_000..=14_030).contains(&duration_ms),
        "the duration is 14 s: {duration_ms}"
    );
    assert_eq!(episode["audio"]["rate"], json!(8_000));
    assert_eq!(episode["audio"]["block_ms"], json!(200));
    assert_eq!(episode["audio"]["blocks"], json!(70));
    // The 25 fps picture sampled at 2 fps: every thirteenth picture, 27 of them.
    assert_eq!(episode["video"]["frames_sampled"], json!(27));

    // The dark span: sampled pictures 117, 130, 143, 156.
    let black = array_of(&episode["video"], "black_runs");
    assert_eq!(black.len(), 1, "one dark span: {black:?}");
    assert_eq!(black[0]["start_ms"], json!(4_720));
    assert_eq!(black[0]["end_ms"], json!(6_280));
    // The credit-text span: sampled pictures 221 through 338.
    let credits = array_of(&episode["video"], "credit_runs");
    assert_eq!(credits.len(), 1, "one credit-like span: {credits:?}");
    assert_eq!(credits[0]["start_ms"], json!(8_880));
    assert_eq!(credits[0]["end_ms"], json!(13_560));
    // Both silences are found: blocks 26..32 and 36..41.
    let silences = array_of(&episode["audio"], "silence_runs");
    assert_eq!(silences.len(), 2, "two quiet spans: {silences:?}");
    assert_eq!(silences[0]["start_ms"], json!(5_200));
    assert_eq!(silences[0]["end_ms"], json!(6_600));
    assert_eq!(silences[1]["start_ms"], json!(7_200));
    assert_eq!(silences[1]["end_ms"], json!(8_400));

    let markers = array_of(episode, "markers");
    assert_eq!(
        markers.len(),
        2,
        "an intro and an end-credits marker: {markers:?}"
    );
    let intro = &markers[0];
    assert_eq!(intro["kind"], json!("intro"));
    assert_eq!(intro["start_ms"], json!(0));
    assert_eq!(intro["end_ms"], json!(5_200));
    assert_eq!(intro["source"], json!("detected"));
    assert_eq!(intro["confidence"], json!(0.85));
    let intro_evidence = array_of(intro, "evidence");
    assert!(
        intro_evidence.contains(&json!("silence_boundary:5200")),
        "{intro_evidence:?}"
    );
    assert!(intro_evidence.contains(&json!("dark_boundary")), "{intro_evidence:?}");
    assert!(
        intro_evidence.contains(&json!("theme_self_match:1.000")),
        "{intro_evidence:?}"
    );

    let ending = &markers[1];
    assert_eq!(ending["kind"], json!("end_credits"));
    assert_eq!(ending["start_ms"], json!(8_880));
    assert_eq!(ending["end_ms"], json!(duration_ms));
    assert_eq!(ending["confidence"], json!(0.95));
    let ending_evidence = array_of(ending, "evidence");
    assert!(
        ending_evidence.contains(&json!("credit_visual_run:8880-13560")),
        "{ending_evidence:?}"
    );
    assert!(
        ending_evidence.contains(&json!("theme_self_match:1.000")),
        "{ending_evidence:?}"
    );
    assert!(ending_evidence.contains(&json!("quiet_boundary")), "{ending_evidence:?}");

    // The report echoes the effective settings of the run.
    assert_eq!(report["settings"]["match_threshold"], json!(0.82));
    assert_eq!(report["settings"]["auto_skip"], json!(false));
    assert!(report["batch"].is_null(), "a single file is not a batch");
}

// ---------------------------------------------------------------------------
// IM-02: a batch groups the shared opening and the shared credits song.
// ---------------------------------------------------------------------------

#[test]
fn a_batch_of_episodes_matches_shared_intro_and_credits_across_files() {
    let scratch = Scratch::new("batch");
    let root = scratch.data();
    let (a, b) = batch_fixtures(scratch.path());
    let dir = a.parent().expect("the batch folder").to_path_buf();

    // A directory is a batch: every video file it holds, sorted by name.
    let report = markers_op(&root, &json!({ "action": "analyze", "source": dir, "save": true }));
    let episodes = array_of(&report, "episodes");
    assert_eq!(episodes.len(), 2, "the season folder holds two episodes: {report}");
    assert_eq!(episodes[0]["source"], json!(a.to_string_lossy().as_ref()));
    assert_eq!(episodes[1]["source"], json!(b.to_string_lossy().as_ref()));

    for (index, episode) in episodes.iter().enumerate() {
        let duration_ms = episode["duration_ms"].as_u64().expect("the duration is probed");
        assert!(
            (12_000..=12_030).contains(&duration_ms),
            "episode {index} is 12 s: {duration_ms}"
        );
        let markers = array_of(episode, "markers");
        assert_eq!(markers.len(), 2, "episode {index} markers: {markers:?}");

        // Measured on this fixture: the two independent encodes decode to
        // bit-identical samples through block 18 — the in-house AAC decoder
        // reproduces the encoder's priming exactly — yet the shared opening
        // is found as blocks 5..20, [1000, 4000) ms, at score 0.998. The
        // fingerprint vectors' squared norms land near 6e-10, so the 1e-12
        // floor inside the L2 normalisation is no rounding detail: even a
        // perfectly identical window scores 0.9983, never 1.000. Block 0 —
        // the decoder's priming — holds four times less band energy than the
        // settled theme (self-similarity 0.9928 against 0.9983), which drags
        // the 0..14 window to 0.9979 and hands the win to the clean 5..19
        // window at 0.9983. The two-episode consensus (score x (0.7 + 0.3 x
        // 1.0)) then clamps the confidence at 0.98.
        let intro = &markers[0];
        assert_eq!(intro["kind"], json!("intro"));
        assert_eq!(intro["start_ms"], json!(1_000));
        assert_eq!(intro["end_ms"], json!(4_000));
        assert_eq!(intro["confidence"], json!(0.98));
        let intro_evidence = array_of(intro, "evidence");
        assert!(
            intro_evidence
                .iter()
                .any(|item| item.as_str().is_some_and(|text| text.starts_with("audio_repeat:"))),
            "{intro_evidence:?}"
        );

        // Measured on this fixture: a perfect self-match is structurally
        // unreachable — the head window carries the 440 Hz theme while the
        // tail window carries the 220 Hz bridge end and the 660 Hz credits
        // song, and different content never scores 1.0; the log-compressed
        // band vectors of different tones still share most of their energy,
        // which is why the self-match lands near 0.92 rather than near zero.
        // The strongest measured match decides each episode: episode 0 keeps
        // its own theme_self_match (0.925, tail block 39 = 7800 ms) over the
        // cross-episode credits_repeat (0.908), while episode 1's own match
        // (0.907) loses to the repeat, which starts at tail block 44
        // (8800 ms). The confidence is 0.45 + 0.35 x score + 0.1, clamped to
        // 0.95 and rounded to three decimals by the marker serializer.
        let ending = &markers[1];
        assert_eq!(ending["kind"], json!("end_credits"));
        assert_eq!(ending["end_ms"], json!(duration_ms));
        let (start_ms, confidence) = match index {
            0 => (7_800, 0.874),
            _ => (8_800, 0.868),
        };
        assert_eq!(
            ending["start_ms"],
            json!(start_ms),
            "episode {index} credits start"
        );
        assert_eq!(
            ending["confidence"],
            json!(confidence),
            "episode {index} credits confidence"
        );
        let ending_evidence = array_of(ending, "evidence");
        assert!(
            ending_evidence.iter().any(|item| item
                .as_str()
                .is_some_and(|text| text.starts_with("credits_repeat:"))),
            "{ending_evidence:?}"
        );
        assert!(
            ending_evidence.iter().any(|item| item
                .as_str()
                .is_some_and(|text| text.starts_with("theme_self_match:"))),
            "episode {index} carries the shared-theme evidence: {ending_evidence:?}"
        );
    }

    let batch = &report["batch"];
    assert_eq!(batch["episodes"], json!(2));
    assert_eq!(batch["intro_group_size"], json!(2));
    assert_eq!(batch["recap_preview_matches"], json!(0));
    assert_eq!(array_of(batch, "matches").len(), 0);

    // The saved sidecars sit beside each episode and carry the markers.
    let sidecars = array_of(&report, "sidecars");
    assert_eq!(sidecars.len(), 2, "both sidecars are written: {sidecars:?}");
    for sidecar in &sidecars {
        let path = Path::new(sidecar["sidecar"].as_str().expect("the sidecar path"));
        assert!(path.is_file(), "{} exists", path.display());
        let document: Value =
            serde_json::from_str(&fs::read_to_string(path).expect("the sidecar reads"))
                .expect("the sidecar is JSON");
        assert_eq!(document["format"], json!("disc-library.intro-markers/1"));
        assert_eq!(array_of(&document, "markers").len(), 2);
    }
}

// ---------------------------------------------------------------------------
// IM-03: the hand-made markers can be listed, added, edited and removed.
// ---------------------------------------------------------------------------

#[test]
fn markers_can_be_listed_added_edited_and_removed_by_hand() {
    let scratch = Scratch::new("crud");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    // Detection writes the sidecar first.
    let report = markers_op(&root, &json!({ "action": "analyze", "source": source, "save": true }));
    let episodes = array_of(&report, "episodes");
    assert_eq!(array_of(&episodes[0], "markers").len(), 2);
    let sidecar = scratch.path().join("single_episode.intro-markers.json");
    assert!(sidecar.is_file(), "the sidecar is written beside the media");

    // A hand-made marker is added from top-level fields and sorted by start.
    let added = markers_op(
        &root,
        &json!({
            "action": "markers",
            "action_value": "add",
            "source": source,
            "kind": "preview",
            "start_ms": 7_000,
            "end_ms": 8_000,
            "note": "trailer",
        }),
    );
    assert_eq!(added["action"], json!("markers"));
    assert_eq!(added["result"]["action"], json!("add"));
    let store = array_of(&added["store"], "markers");
    assert_eq!(store.len(), 3, "the hand-made marker joins the store: {store:?}");
    assert_eq!(store[1]["kind"], json!("preview"));
    assert_eq!(store[1]["start_ms"], json!(7_000));
    assert_eq!(store[1]["end_ms"], json!(8_000));
    assert_eq!(store[1]["source"], json!("manual"));
    assert_eq!(store[1]["confidence"], json!(1.0));
    assert_eq!(store[1]["note"], json!("trailer"));

    // The listing reads the same store back.
    let listed = markers_op(
        &root,
        &json!({ "action": "markers", "action_value": "list", "source": source }),
    );
    assert_eq!(listed["result"]["action"], json!("list"));
    assert_eq!(array_of(&listed["store"], "markers").len(), 3);

    // The hand-made marker is edited in place.
    let edited = markers_op(
        &root,
        &json!({
            "action": "markers",
            "action_value": "edit",
            "source": source,
            "index": 1,
            "note": "trailer, revised",
        }),
    );
    assert_eq!(edited["result"]["action"], json!("edit"));
    assert_eq!(edited["result"]["index"], json!(1));
    let store = array_of(&edited["store"], "markers");
    assert_eq!(store[1]["note"], json!("trailer, revised"));

    // And removed again, leaving the two detected markers.
    let removed = markers_op(
        &root,
        &json!({ "action": "markers", "action_value": "remove", "source": source, "index": 1 }),
    );
    assert_eq!(removed["result"]["action"], json!("remove"));
    let store = array_of(&removed["store"], "markers");
    assert_eq!(store.len(), 2, "the detected markers survive: {store:?}");
    assert_eq!(store[0]["kind"], json!("intro"));
    assert_eq!(store[1]["kind"], json!("end_credits"));

    // The sidecar on disk carries the final state.
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("the sidecar reads"))
            .expect("the sidecar is JSON");
    assert_eq!(array_of(&document, "markers").len(), 2);
}

// ---------------------------------------------------------------------------
// IM-04: the markers export as chapters and as sidecar metadata.
// ---------------------------------------------------------------------------

#[test]
fn export_renders_chapters_and_sidecar_files() {
    let scratch = Scratch::new("export");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    markers_op(&root, &json!({ "action": "analyze", "source": source, "save": true }));
    let base = scratch.path().join("exported");

    let report = markers_op(
        &root,
        &json!({
            "action": "export",
            "source": source,
            "formats": ["chapters", "sidecar"],
            "output": base,
        }),
    );
    assert_eq!(report["action"], json!("export"));
    assert_eq!(report["markers"], json!(2));
    let duration_ms = report["duration_ms"].as_u64().expect("the duration is probed");
    assert!(
        (14_000..=14_030).contains(&duration_ms),
        "the export horizon is the media duration: {duration_ms}"
    );
    let written = array_of(&report, "written");
    assert_eq!(written.len(), 3, "chapters text, chapters JSON, sidecar: {written:?}");

    // The chapter text renders the marker spans and the gap between them.
    let txt = fs::read_to_string(base.with_extension("chapters.txt")).expect("the chapters text");
    assert!(txt.contains("# Disc Library intro/credits chapter markers"), "{txt}");
    assert!(txt.contains("[00:00:00.000] --> [00:00:05.200]  Intro"), "{txt}");
    assert!(txt.contains("[00:00:05.200] --> [00:00:08.880]  Main feature"), "{txt}");
    assert!(txt.contains("End credits"), "{txt}");

    // The chapter JSON carries the format tag and the complete chapter map.
    let chapters: Value =
        serde_json::from_str(&fs::read_to_string(base.with_extension("chapters.json")).expect("the chapters JSON"))
            .expect("the chapters JSON parses");
    assert_eq!(chapters["format"], json!("disc-library.chapters/1"));
    assert_eq!(chapters["duration_ms"], json!(duration_ms));
    let chapter_list = array_of(&chapters, "chapters");
    assert_eq!(chapter_list.len(), 3, "{chapter_list:?}");
    assert_eq!(chapter_list[0]["kind"], json!("intro"));
    assert_eq!(chapter_list[1]["kind"], json!("feature"));
    assert_eq!(chapter_list[2]["kind"], json!("end_credits"));

    // The sidecar export copies the marker document.
    let sidecar = base.with_file_name("exported.intro-markers.json");
    assert!(sidecar.is_file(), "the sidecar export is written");
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("the sidecar reads"))
            .expect("the sidecar is JSON");
    assert_eq!(document["format"], json!("disc-library.intro-markers/1"));
    assert_eq!(array_of(&document, "markers").len(), 2);
}

// ---------------------------------------------------------------------------
// IM-05: the saved and dotted settings reach the operation and the report.
// ---------------------------------------------------------------------------

#[test]
fn saved_and_dotted_settings_reach_the_operation() {
    let scratch = Scratch::new("settings");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    // A dotted setting is saved, read back, and used by the next run.
    settings_set(&root, "intro_credits_markers.match_threshold=0.9");
    assert_eq!(
        settings_get(&root, "intro_credits_markers.match_threshold")["value"],
        json!(0.9)
    );
    let report = markers_op(&root, &json!({ "action": "analyze", "source": source }));
    assert_eq!(report["settings"]["match_threshold"], json!(0.9));

    // A request field outranks the saved setting.
    let report = markers_op(
        &root,
        &json!({ "action": "analyze", "source": source, "match_threshold": 0.6 }),
    );
    assert_eq!(report["settings"]["match_threshold"], json!(0.6));

    // The whole-operation document is a setting too, and the operation reads
    // it. The specific dotted field above still names match_threshold, so the
    // document carries a different knob to show that it lands as well.
    settings_set(&root, r#"intro_credits_markers={"black_threshold":32}"#);
    let saved: Value = serde_json::from_str(
        settings_get(&root, "intro_credits_markers")["value"]
            .as_str()
            .expect("the saved document is text"),
    )
    .expect("the saved document parses");
    assert_eq!(saved["black_threshold"], json!(32));
    let report = markers_op(&root, &json!({ "action": "analyze", "source": source }));
    assert_eq!(report["settings"]["black_threshold"], json!(32));

    // The player's skip policy is a saved knob, off by default.
    assert_eq!(
        settings_get(&root, "intro_credits_markers.auto_skip")["value"],
        json!(false)
    );
    settings_set(&root, "intro_credits_markers.auto_skip=true");
    assert_eq!(
        settings_get(&root, "intro_credits_markers.auto_skip")["value"],
        json!(true)
    );

    // An out-of-range knob is refused at the moment it is saved.
    let failure = cli_fails(&root, &["--settings-set", "intro_credits_markers.black_threshold=999"]);
    assert!(failure.contains("black_threshold"), "{failure}");
}

// ---------------------------------------------------------------------------
// IM-06: the strict request contract refuses bad input with clear errors.
// ---------------------------------------------------------------------------

#[test]
fn scoped_bad_requests_are_refused_with_clear_errors() {
    let scratch = Scratch::new("refusals");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    // An unknown field cannot silently do nothing.
    let failure = cli_fails(
        &root,
        &["--intro-credits-markers", r#"{"action":"analyze","source":"/x.mp4","colour":"red"}"#],
    );
    assert!(failure.contains("Unknown intro_credits_markers field 'colour'"), "{failure}");

    // An out-of-range knob is refused by the published operation contract.
    let failure = cli_fails(
        &root,
        &["--intro-credits-markers", r#"{"action":"analyze","match_threshold":1.5}"#],
    );
    assert!(
        failure.contains(
            "Invalid match_threshold: match_threshold 1.5 is out of range (intro_credits_markers.match_threshold)"
        ),
        "{failure}"
    );

    // A marker needs a kind. The sidecar path is resolved before the marker
    // fields are checked, so these requests carry the real fixture source.
    // Serialize the request with serde_json so Windows backslashes are escaped.
    let real = source.to_string_lossy().into_owned();
    let add_missing_kind = json!({
        "action": "markers",
        "action_value": "add",
        "source": real,
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &add_missing_kind]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(
        failure.contains("The add action needs a marker object or a kind"),
        "{failure}"
    );

    // An unknown marker kind is refused by the published operation contract,
    // whose kind enum carries the four marker kinds and nothing else.
    let add_unknown_kind = json!({
        "action": "markers",
        "action_value": "add",
        "source": real,
        "kind": "cold_open",
        "start_ms": 0,
        "end_ms": 1,
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &add_unknown_kind]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(
        failure.contains("Invalid kind: \"cold_open\" (intro_credits_markers.kind)"),
        "{failure}"
    );

    // A marker that ends at or before its start is refused.
    let add_zero_length = json!({
        "action": "markers",
        "action_value": "add",
        "source": real,
        "kind": "intro",
        "start_ms": 500,
        "end_ms": 500,
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &add_zero_length]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(failure.contains("not after its"), "{failure}");

    // An export over a sidecar with no markers is refused.
    let failure = cli_fails(
        &root,
        &["--intro-credits-markers", r#"{"action":"export","sidecar":"/definitely/not/here.intro-markers.json"}"#],
    );
    assert!(failure.contains("carries no markers to export"), "{failure}");

    // A source that carries no media is refused.
    let plain = root.join("notes.txt");
    fs::write(&plain, "not media").expect("the plain file is written");
    let analyze_plain = json!({
        "action": "analyze",
        "source": plain.to_string_lossy(),
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &analyze_plain]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(failure.contains(&plain.to_string_lossy().into_owned()), "{failure}");

    // A folder with no video file is refused.
    let empty = root.join("empty-folder");
    fs::create_dir_all(&empty).expect("the empty folder is created");
    let analyze_empty = json!({
        "action": "analyze",
        "source": empty.to_string_lossy(),
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &analyze_empty]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(failure.contains("holds no video file"), "{failure}");

    // A marker index outside the store is refused. The sidecar written by the
    // analysis above holds two markers, so index 9 is out of range.
    markers_op(&root, &json!({ "action": "analyze", "source": source, "save": true }));
    let edit_out_of_range = json!({
        "action": "markers",
        "action_value": "edit",
        "source": source.to_string_lossy(),
        "index": 9,
    })
    .to_string();
    let failure = cli_fails(&root, &["--intro-credits-markers", &edit_out_of_range]);
    assert!(!failure.contains("invalid escape"), "{failure}");
    assert!(failure.contains("outside the"), "{failure}");
}

#[test]
fn explicit_workers_above_256_are_honored_without_clamping() {
    let scratch = Scratch::new("workers-unbounded");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());

    // Saving a worker count above 256 through the settings registry succeeds
    // and is not clamped to 256.
    settings_set(&root, "intro_credits_markers.workers=512");
    assert_eq!(
        settings_get(&root, "intro_credits_markers.workers")["value"],
        json!(512)
    );

    // Running real-media analysis with workers > 256 succeeds and preserves the
    // requested count in the report.
    let report = markers_op(
        &root,
        &json!({
            "action": "analyze",
            "source": source,
            "workers": 512
        }),
    );
    assert_eq!(report["settings"]["workers"], json!(512));
    assert_eq!(report["episodes"].as_array().unwrap().len(), 1);

    // Negative worker counts remain refused on both surfaces.
    let failure = cli_fails(&root, &["--settings-set", "intro_credits_markers.workers=-1"]);
    assert!(failure.contains("workers") || failure.contains("zero"), "{failure}");
}

struct ServedRpc {
    child: Child,
    port: u16,
    key: String,
}

impl ServedRpc {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the server data dir is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("server settings are seeded");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().expect("ephemeral addr").port();
        drop(listener);

        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", data);
        for key in operation_envs() {
            command.env_remove(key);
        }
        let mut child = command
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().expect("server stdout"))
            .read_line(&mut line)
            .expect("read server banner");
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).expect("read server.key");
        Self { child, port, key }
    }

    fn rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect loopback");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("set read timeout");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .expect("write HTTP request");
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).expect("read HTTP response");
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }
}

impl Drop for ServedRpc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn served_rpc_analyzes_real_media_honors_workers_above_256_and_isolates_refusals() {
    let scratch = Scratch::new("served-rpc");
    let root = scratch.data();
    let source = single_episode_fixture(scratch.path());
    let server = ServedRpc::start(&root);

    // 1. tools/list exposes intro_credits_markers with no artificial 256 cap on workers.
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    }));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools array");
    let tool = tools
        .iter()
        .find(|t| t["name"] == json!("intro_credits_markers"))
        .expect("intro_credits_markers is listed");
    assert!(
        tool["inputSchema"]["properties"]["workers"]
            .get("maximum")
            .is_none(),
        "served RPC schema must not cap workers: {}",
        tool["inputSchema"]["properties"]["workers"]
    );

    // 2. Ordinary real-media analysis over RPC with explicit workers > 256 succeeds.
    let ok_reply = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "intro_credits_markers",
            "arguments": {
                "action": "analyze",
                "source": source,
                "workers": 512
            }
        }
    }));
    assert!(ok_reply.get("error").is_none(), "protocol error: {ok_reply}");
    let ok_result = &ok_reply["result"];
    assert_eq!(ok_result["isError"], json!(false), "{ok_result}");
    let report = &ok_result["structuredContent"];
    assert_eq!(report["settings"]["workers"], json!(512));
    let episodes = array_of(report, "episodes");
    assert_eq!(episodes.len(), 1);
    assert_eq!(array_of(&episodes[0], "markers").len(), 2);

    // 3. A scoped bad request returns isError=true without degrading the server.
    let err_reply = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "intro_credits_markers",
            "arguments": {
                "action": "markers",
                "action_value": "add",
                "source": source,
                "kind": "intro",
                "start_ms": 500,
                "end_ms": 500
            }
        }
    }));
    assert!(err_reply.get("error").is_none(), "protocol error: {err_reply}");
    let err_result = &err_reply["result"];
    assert_eq!(err_result["isError"], json!(true), "{err_result}");
    let err_text = err_result["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(err_text.contains("not after its"), "{err_result}");

    // 4. Unrelated capability queries still succeed after the scoped failure.
    let caps_reply = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "get_capabilities",
            "arguments": {}
        }
    }));
    assert!(caps_reply.get("error").is_none(), "protocol error: {caps_reply}");
    assert_eq!(caps_reply["result"]["isError"], json!(false), "{caps_reply}");
}
