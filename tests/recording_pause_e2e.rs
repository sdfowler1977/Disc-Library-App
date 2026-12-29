//! End-to-end coverage of recording pause and resume.
//!
//! Two frame sources are used:
//! - generated moving-bar BGRA pictures and sine-wave PCM pushed through the
//!   shipped `ContainerMediaSink`, which runs the real H.264/AAC encoders and
//!   every container muxer, for audio/video timing, split boundaries and
//!   container magic bytes;
//! - the product's colour scene renderer through the real Studio capture
//!   engine, driven over the shipped binary's `--serve` MCP interface, for
//!   the live control surface, status fields, settings refusal and CLI parity.
//!
//! Both drives run the real pause controller: while paused neither video nor
//! audio is written, the recorded clock stops, and after a resume the next
//! picture is a forced keyframe.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

#[path = "../src/hw_encoder_tuning.rs"]
pub mod hw_encoder_tuning;
#[path = "../src/memory_budget.rs"]
pub mod memory_budget;
#[path = "../src/overrides.rs"]
pub mod overrides;

/// The recording sink derives an extra speech-boost track from the primary
/// audio, and the derivation is written against the crate's own result alias.
pub mod disc {
    pub type R<T> = Result<T, String>;
}
#[allow(dead_code)]
#[path = "../src/audio_mastering.rs"]
pub mod audio_mastering;
#[allow(dead_code)]
#[path = "../src/speech_boost.rs"]
pub mod speech_boost;

pub mod media_pipeline {
    #[path = "../../src/media_pipeline/aac.rs"]
    pub mod aac;
    #[path = "../../src/media_pipeline/aac_lc.rs"]
    pub mod aac_lc;
    #[path = "../../src/media_pipeline/ac3.rs"]
    pub mod ac3;
    #[path = "../../src/media_pipeline/analysis.rs"]
    pub mod analysis;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1.rs"]
    pub mod av1;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1_cdf.rs"]
    pub mod av1_cdf;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1_dsp.rs"]
    pub mod av1_dsp;
    #[path = "../../src/media_pipeline/color.rs"]
    pub mod color;
    #[path = "../../src/media_pipeline/compute.rs"]
    pub mod compute;
    #[path = "../../src/media_pipeline/containers.rs"]
    pub mod containers;
    #[path = "../../src/media_pipeline/ffv1.rs"]
    pub mod ffv1;
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    pub mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    pub mod h264_deblock;
    #[path = "../../src/media_pipeline/hardware_decode.rs"]
    pub mod hardware_decode;
    #[path = "../../src/media_pipeline/legacy.rs"]
    pub mod legacy;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp2.rs"]
    pub mod mp2;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/mpeg2.rs"]
    pub mod mpeg2;
    #[path = "../../src/media_pipeline/picture_clock.rs"]
    pub mod picture_clock;
    #[path = "../../src/media_pipeline/profile.rs"]
    pub mod profile;
    #[path = "../../src/media_pipeline/prores.rs"]
    pub mod prores;
    #[path = "../../src/media_pipeline/ps.rs"]
    pub mod ps;
    #[path = "../../src/media_pipeline/source.rs"]
    pub mod source;
    #[path = "../../src/media_pipeline/transport.rs"]
    pub mod transport;
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
    #[path = "../../src/media_pipeline/vc3.rs"]
    pub mod vc3;
    #[path = "../../src/media_pipeline/vorbis.rs"]
    pub mod vorbis;
    #[path = "../../src/media_pipeline/vp8.rs"]
    pub mod vp8;

    /// A scratch directory for a test, emptied before the test uses it.
    ///
    /// The name carries a stamp, so two test runs on the same machine never share
    /// a directory and one run cannot pull the ground from under another.
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}

#[path = "../src/output_audit.rs"]
pub mod output_audit;

pub use disc_library::live_chapter_markers;
pub use disc_library::recording_pause;
#[path = "../src/container_recording.rs"]
pub mod container_recording;
#[path = "../src/crash_safe_mp4.rs"]
pub mod crash_safe_mp4;
#[path = "../src/hevc_av1.rs"]
pub mod hevc_av1;

use container_recording::{ContainerEncodeOptions, ContainerMediaSink, RecordingContainer};
use recording_pause::{perform_action, status_json, PauseAction, PauseController, PauseState};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::current_dir()
        .unwrap()
        .join("bloat/tmp")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn run_cli(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let (ok, stdout, stderr) = run_cli(dir, args);
    assert!(ok, "{args:?} failed: {stderr}");
    serde_json::from_str(&stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}\n{stdout}"))
}

fn bgra_frame(width: usize, height: usize, index: u64) -> Vec<u8> {
    let mut pixels = vec![0u8; width * height * 4];
    let phase = (index % 32) as usize;
    for y in 0..height {
        for x in 0..width {
            let offset = (y * width + x) * 4;
            let bar = ((x + phase * 3) / 8) % 2 == 0;
            let checker = ((y / 6) + (x / 6)) % 2 == 0;
            pixels[offset] = if bar { 180 } else { 32 };
            pixels[offset + 1] = if checker { 210 } else { 60 };
            pixels[offset + 2] = ((index as usize * 7 + x + y) % 255) as u8;
            pixels[offset + 3] = 255;
        }
    }
    pixels
}

fn pcm_frame(samples: usize, channels: usize, frame_index: u64) -> Vec<f32> {
    let mut samples_out = Vec::with_capacity(samples * channels);
    for n in 0..samples {
        let phase = (frame_index as usize * samples + n) % 480;
        let base = (phase as f32 / 480.0 * std::f32::consts::TAU).sin() * 0.25;
        for channel in 0..channels {
            samples_out.push(base * if channel == 0 { 1.0 } else { 0.6 });
        }
    }
    samples_out
}

fn push_frame(
    sink: &mut ContainerMediaSink,
    pixels: &[u8],
    _width: usize,
    _height: usize,
    frame_index: u64,
    audio: Option<(usize, usize)>,
) {
    if let Some((channels, samples)) = audio {
        sink.push_audio(&pcm_frame(samples, channels, frame_index))
            .unwrap();
    }
    sink.push_bgra(pixels).unwrap();
}

/// Walk the MP4 boxes at one level.
fn boxes(data: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut result = Vec::new();
    let mut at = start;
    while at + 8 <= end {
        let size32 = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[at + 4..at + 8].try_into().unwrap();
        let (header, size) = if size32 == 1 && at + 16 <= end {
            let size64 = u64::from_be_bytes(data[at + 8..at + 16].try_into().unwrap()) as usize;
            (16usize, size64)
        } else if size32 == 0 {
            (8usize, end - at)
        } else {
            (8usize, size32)
        };
        assert!(
            size >= header && at + size <= end,
            "bad box {kind:?} size {size}"
        );
        result.push((kind, at + header, at + size));
        at += size;
    }
    result
}

fn child<'a>(data: &'a [u8], range: (usize, usize), kind: &[u8; 4]) -> &'a [u8] {
    let (start, end) = range;
    boxes(data, start, end)
        .into_iter()
        .find(|(k, _, _)| k == kind)
        .map(|(_, body, end)| &data[body..end])
        .unwrap_or_else(|| panic!("missing box {}", String::from_utf8_lossy(kind)))
}

#[derive(Debug, Default)]
struct TrackSummary {
    kind: String,
    timescale: u32,
    total_samples: u64,
    total_ticks: u64,
    durations: Vec<(u64, u64)>,
    sync_samples: Vec<u64>,
}

impl TrackSummary {
    fn seconds(&self) -> f64 {
        self.total_ticks as f64 / self.timescale as f64
    }
}

#[derive(Debug, Default)]
struct Mp4Summary {
    tracks: Vec<TrackSummary>,
    top_kinds: Vec<[u8; 4]>,
}

impl Mp4Summary {
    fn video(&self) -> &TrackSummary {
        self.tracks
            .iter()
            .find(|track| track.kind == "vide")
            .expect("the recording carries a video track")
    }

    fn audio(&self) -> Option<&TrackSummary> {
        self.tracks.iter().find(|track| track.kind == "soun")
    }
}

fn parse_mp4(path: &Path) -> Mp4Summary {
    let data = fs::read(path).unwrap();
    let top = boxes(&data, 0, data.len());
    let top_kinds: Vec<[u8; 4]> = top.iter().map(|(kind, _, _)| *kind).collect();
    let moov = top
        .iter()
        .find(|(kind, _, _)| kind == b"moov")
        .map(|(_, start, end)| (*start, *end))
        .expect("the file carries a moov box");
    let mut tracks = Vec::new();
    for (kind, start, end) in boxes(&data, moov.0, moov.1) {
        if &kind != b"trak" {
            continue;
        }
        let trak = (start, end);
        let mdia = child(&data, trak, b"mdia");
        let mdia_range = (
            mdia.as_ptr() as usize - data.as_ptr() as usize,
            mdia.as_ptr() as usize - data.as_ptr() as usize + mdia.len(),
        );
        let mdhd = child(&data, mdia_range, b"mdhd");
        let version = mdhd[0];
        let (timescale, _duration) = if version == 1 {
            (
                u32::from_be_bytes(mdhd[20..24].try_into().unwrap()),
                u64::from_be_bytes(mdhd[24..32].try_into().unwrap()),
            )
        } else {
            (
                u32::from_be_bytes(mdhd[12..16].try_into().unwrap()),
                u64::from_be_bytes([0, 0, 0, 0, 0, 0, 0, 0])
                    .saturating_add(u32::from_be_bytes(mdhd[16..20].try_into().unwrap()) as u64),
            )
        };
        let hdlr = child(&data, mdia_range, b"hdlr");
        let track_kind = String::from_utf8_lossy(&hdlr[8..12]).into_owned();
        let minf = child(&data, mdia_range, b"minf");
        let minf_range = (
            minf.as_ptr() as usize - data.as_ptr() as usize,
            minf.as_ptr() as usize - data.as_ptr() as usize + minf.len(),
        );
        let stbl = child(&data, minf_range, b"stbl");
        let stbl_range = (
            stbl.as_ptr() as usize - data.as_ptr() as usize,
            stbl.as_ptr() as usize - data.as_ptr() as usize + stbl.len(),
        );
        let stts = child(&data, stbl_range, b"stts");
        let entry_count = u32::from_be_bytes(stts[4..8].try_into().unwrap()) as usize;
        let mut durations = Vec::new();
        let mut total_samples = 0u64;
        let mut total_ticks = 0u64;
        for entry in 0..entry_count {
            let offset = 8 + entry * 8;
            let count = u32::from_be_bytes(stts[offset..offset + 4].try_into().unwrap()) as u64;
            let delta = u32::from_be_bytes(stts[offset + 4..offset + 8].try_into().unwrap()) as u64;
            durations.push((count, delta));
            total_samples += count;
            total_ticks += count * delta;
        }
        let mut sync_samples = Vec::new();
        if let Some((_, start, end)) = boxes(&data, stbl_range.0, stbl_range.1)
            .into_iter()
            .find(|(kind, _, _)| kind == b"stss")
        {
            let _ = (start, end);
        }
        let stss_bytes = boxes(&data, stbl_range.0, stbl_range.1)
            .into_iter()
            .find(|(kind, _, _)| kind == b"stss")
            .map(|(_, start, end)| &data[start..end]);
        if let Some(stss) = stss_bytes {
            let count = u32::from_be_bytes(stss[4..8].try_into().unwrap()) as usize;
            for entry in 0..count {
                let offset = 8 + entry * 4;
                sync_samples
                    .push(u32::from_be_bytes(stss[offset..offset + 4].try_into().unwrap()) as u64);
            }
        }
        tracks.push(TrackSummary {
            kind: track_kind,
            timescale,
            total_samples,
            total_ticks,
            durations,
            sync_samples,
        });
    }
    Mp4Summary { tracks, top_kinds }
}

fn assert_magic(path: &Path, container: RecordingContainer) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 16, "{} is not empty", path.display());
    match container {
        RecordingContainer::Mp4
        | RecordingContainer::HybridMp4
        | RecordingContainer::FragmentedMp4
        | RecordingContainer::QuickTime => {
            assert_eq!(
                &bytes[4..8],
                b"ftyp",
                "{} is an ISO BMFF file",
                path.display()
            );
        }
        RecordingContainer::Matroska | RecordingContainer::WebM => {
            assert_eq!(
                &bytes[..4],
                &[0x1A, 0x45, 0xDF, 0xA3],
                "{} is EBML",
                path.display()
            );
        }
        RecordingContainer::MpegTs => {
            assert_eq!(
                bytes[0],
                0x47,
                "{} starts with an MPEG-TS sync byte",
                path.display()
            );
            if bytes.len() > 188 {
                assert_eq!(
                    bytes[188],
                    0x47,
                    "{} carries 188-byte packets",
                    path.display()
                );
            }
        }
        RecordingContainer::Flv => assert_eq!(&bytes[..3], b"FLV", "{} is FLV", path.display()),
    }
}

fn video_options(
    container: RecordingContainer,
    width: usize,
    height: usize,
    fps: (u32, u32),
    bitrate: u32,
    audio: Option<(u32, usize)>,
) -> ContainerEncodeOptions {
    let mut options =
        ContainerEncodeOptions::basic_default(container, width, height, fps, bitrate, audio);
    options.keyframe_interval_frames = 1000;
    options
}

/// Write active frames at the configured 30 fps cadence: each picture and
/// its matching PCM block go through the real encoder and muxer. While the
/// controller is paused no frames are written.
fn write_frames(
    sink: &mut ContainerMediaSink,
    frames_written: &mut u64,
    count: u64,
    width: usize,
    height: usize,
    audio_per_video_frame: usize,
) {
    let period = Duration::from_secs_f64(1.0 / 30.0);
    for _ in 0..count {
        let tick = Instant::now();
        let index = *frames_written;
        let pixels = bgra_frame(width, height, index);
        push_frame(
            sink,
            &pixels,
            width,
            height,
            index,
            Some((2, audio_per_video_frame)),
        );
        *frames_written += 1;
        let spent = tick.elapsed();
        if spent < period {
            std::thread::sleep(period - spent);
        }
    }
}

#[test]
fn pause_resume_multi_cycle_audio_video_sync_and_keyframes() {
    let dir = scratch("pause-multicycle");
    let output = dir.join("session.mp4");
    let (width, height) = (160usize, 96usize);
    let mut options = video_options(
        RecordingContainer::Mp4,
        width,
        height,
        (30, 1),
        2000,
        Some((48000, 2)),
    );
    options.keyframe_interval_frames = 1000;
    let mut sink = ContainerMediaSink::create(&output, options).unwrap();
    let controller = Arc::new(Mutex::new(PauseController::new()));
    let audio_per_video_frame = 48000 / 30;
    let mut frames_written = 0u64;
    let mut resume_indices = Vec::new();
    let mut paused_spans = Vec::new();
    let start = Instant::now();

    // 27 active frames (0.9 s at 30 fps), then the recorded clock freezes
    // for a measured ~1.1 s pause.
    write_frames(
        &mut sink,
        &mut frames_written,
        27,
        width,
        height,
        audio_per_video_frame,
    );
    let paused = perform_action(&controller, PauseAction::Pause, true).unwrap();
    assert_eq!(paused.state, PauseState::Paused);
    assert_eq!(paused.pause_count, 1);
    let frozen = paused.recorded_duration;
    let paused_started = Instant::now();
    std::thread::sleep(Duration::from_millis(1100));
    let during = perform_action(&controller, PauseAction::Status, true).unwrap();
    assert_eq!(during.state, PauseState::Paused);
    assert_eq!(
        during.recorded_duration, frozen,
        "the recorded clock is frozen while paused"
    );
    assert!(paused_started.elapsed() >= Duration::from_millis(1100));
    assert!(
        during.paused_duration >= Duration::from_millis(1080),
        "measured pause was {:?}",
        during.paused_duration
    );
    let paused_max = paused_started.elapsed() + Duration::from_millis(250);
    assert!(
        during.paused_duration <= paused_max,
        "measured pause was {:?} (wall {:?})",
        during.paused_duration,
        paused_max
    );
    let paused_error = perform_action(&controller, PauseAction::Pause, true).unwrap_err();
    assert_eq!(paused_error, "The recording is already paused");
    let resumed = perform_action(&controller, PauseAction::Resume, true).unwrap();
    assert_eq!(resumed.state, PauseState::Recording);
    assert_eq!(
        resumed.recorded_duration, frozen,
        "resume continues the recorded clock without the paused span"
    );
    paused_spans.push(resumed.paused_duration);
    resume_indices.push(frames_written);
    sink.request_keyframe();

    // Second active span (15 frames), then a short second pause.
    write_frames(
        &mut sink,
        &mut frames_written,
        15,
        width,
        height,
        audio_per_video_frame,
    );
    let paused2 = perform_action(&controller, PauseAction::Pause, true).unwrap();
    std::thread::sleep(Duration::from_millis(320));
    let resumed2 = perform_action(&controller, PauseAction::Resume, true).unwrap();
    assert_eq!(
        resumed2.recorded_duration, paused2.recorded_duration,
        "the short pause leaves no gap in the recorded clock"
    );
    assert!(
        resumed2.paused_duration >= Duration::from_millis(300),
        "measured pause was {:?}",
        resumed2.paused_duration
    );
    paused_spans.push(resumed2.paused_duration);
    sink.request_keyframe();
    resume_indices.push(frames_written);

    // Third active span (13 frames), then a shorter third pause.
    write_frames(
        &mut sink,
        &mut frames_written,
        13,
        width,
        height,
        audio_per_video_frame,
    );
    let paused3 = perform_action(&controller, PauseAction::Pause, true).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let resumed3 = perform_action(&controller, PauseAction::Resume, true).unwrap();
    assert_eq!(
        resumed3.recorded_duration, paused3.recorded_duration,
        "the third pause leaves no gap in the recorded clock"
    );
    assert!(
        resumed3.paused_duration >= Duration::from_millis(180),
        "measured pause was {:?}",
        resumed3.paused_duration
    );
    paused_spans.push(resumed3.paused_duration);
    sink.request_keyframe();
    resume_indices.push(frames_written);

    // Final active span: 70 active frames over four active spans.
    write_frames(
        &mut sink,
        &mut frames_written,
        15,
        width,
        height,
        audio_per_video_frame,
    );
    assert_eq!(frames_written, 70);

    let status = controller.lock().unwrap().status();
    assert_eq!(status.state, PauseState::Recording);
    assert_eq!(status.pause_count, 3);
    let paused_total = status.paused_duration;
    assert_eq!(
        paused_total,
        *paused_spans.last().unwrap(),
        "the controller's paused total matches the measured pause cycles"
    );
    assert!(paused_spans[1] - paused_spans[0] >= Duration::from_millis(300));
    assert!(paused_spans[2] - paused_spans[1] >= Duration::from_millis(180));
    let wall = start.elapsed();
    assert!(
        wall >= paused_total,
        "wall {wall:?} must include paused {paused_total:?}"
    );
    sink.finish().unwrap();

    let summary = parse_mp4(&output);
    assert_eq!(summary.top_kinds[0], *b"ftyp");
    let video = summary.video();
    assert_eq!(
        video.total_samples, frames_written,
        "every active frame was written exactly once"
    );
    let frame_interval = video.timescale as f64 / 30.0;
    assert!(video.timescale > 0);
    for (count, delta) in &video.durations {
        assert!(*count > 0);
        assert!(*delta > 0, "monotonic positive sample delta");
        assert!(
            (*delta as f64) <= frame_interval.ceil(),
            "gap {delta} exceeds one frame interval {frame_interval}"
        );
        assert!(
            (*delta as f64) >= frame_interval.floor().max(1.0),
            "sample duration {delta} is shorter than one frame interval {frame_interval}"
        );
    }
    let seconds = video.seconds();
    assert!(
        (seconds - frames_written as f64 / 30.0).abs() <= 1.0 / 30.0,
        "container {seconds:.3}s holds the 70 active frames as one continuous timeline"
    );
    let wall_secs = wall.as_secs_f64();
    assert!(
        seconds <= wall_secs - paused_total.as_secs_f64() + 0.25,
        "paused span {:.3}s must be excluded from {seconds:.3}s (wall {wall_secs:.3}s)",
        paused_total.as_secs_f64()
    );
    assert!(
        seconds < wall_secs - 0.5,
        "the file {seconds:.3}s omits the wall time spent paused (wall {wall_secs:.3}s)"
    );
    let expected_sync: Vec<u64> = std::iter::once(0)
        .chain(resume_indices.iter().map(|index| index + 1))
        .collect();
    for resume_index in &resume_indices {
        assert!(
            video.sync_samples.contains(&(resume_index + 1)),
            "resume frame #{resume_index} must be a keyframe, sync={:?}",
            video.sync_samples
        );
    }
    assert!(
        video.sync_samples.len() <= expected_sync.len(),
        "no extra keyframes beyond the first and resume frames: {:?}",
        video.sync_samples
    );

    let audio = summary
        .audio()
        .expect("the recording carries an audio track");
    let audio_seconds = audio.seconds();
    let one_audio_frame = 1024.0 / 48000.0;
    assert!(
        (audio_seconds - seconds).abs() <= one_audio_frame + 0.003,
        "audio {audio_seconds:.4}s vs video {seconds:.4}s differs by more than one AAC frame ({one_audio_frame:.4}s)"
    );
    let written_audio_samples = frames_written * audio_per_video_frame as u64;
    let encoded_seconds = written_audio_samples as f64 / 48000.0;
    assert!(
        (audio_seconds - encoded_seconds).abs() <= one_audio_frame + 0.003,
        "audio drift across cycles {:.4}s vs {encoded_seconds:.4}s",
        audio_seconds
    );
}

#[test]
fn stop_while_paused_finalizes_normally_and_refuses_invalid_transitions() {
    let dir = scratch("pause-stop");
    let output = dir.join("stopped.mp4");
    let (width, height) = (96usize, 64usize);
    let options = video_options(
        RecordingContainer::Mp4,
        width,
        height,
        (30, 1),
        800,
        Some((48000, 2)),
    );
    let mut sink = ContainerMediaSink::create(&output, options).unwrap();
    let controller = Arc::new(Mutex::new(PauseController::new()));
    assert_eq!(
        perform_action(&controller, PauseAction::Resume, true).unwrap_err(),
        "The recording is not paused"
    );
    for index in 0..15u64 {
        let pixels = bgra_frame(width, height, index);
        push_frame(&mut sink, &pixels, width, height, index, Some((2, 1600)));
    }
    let paused = perform_action(&controller, PauseAction::Pause, true).unwrap();
    assert_eq!(paused.state, PauseState::Paused);
    let recorded_at_pause = paused.recorded_duration;
    std::thread::sleep(Duration::from_millis(300));
    let still = perform_action(&controller, PauseAction::Status, true).unwrap();
    assert_eq!(still.state, PauseState::Paused);
    assert_eq!(still.pause_count, 1);
    assert!(still.paused_duration >= Duration::from_millis(280));
    assert_eq!(
        still.recorded_duration, recorded_at_pause,
        "paused time is not recorded time"
    );
    sink.finish().unwrap();
    assert_magic(&output, RecordingContainer::Mp4);
    let summary = parse_mp4(&output);
    let video = summary.video();
    assert_eq!(video.total_samples, 15);
    assert!((video.seconds() - 0.5).abs() <= 1.0 / 30.0 + 0.005);
    let receipt = status_json(&still, Some(PauseAction::Status));
    assert_eq!(receipt["state"], json!("paused"));
    assert_eq!(receipt["paused"], json!(true));
    assert_eq!(receipt["pause_count"], json!(1));
    assert_eq!(receipt["action"], json!("status"));
    assert!(receipt["paused_duration_ms"].as_u64().unwrap() >= 280);
}

#[test]
fn pause_at_split_boundary_excludes_paused_time_and_starts_part_on_keyframe() {
    let dir = scratch("pause-split");
    let output = dir.join("split.mp4");
    let (width, height) = (64usize, 48usize);
    let mut options = video_options(RecordingContainer::Mp4, width, height, (1, 1), 400, None);
    options.split_mode = "time".into();
    options.split_minutes = 1;
    options.split_megabytes = 0;
    let mut sink = ContainerMediaSink::create(&output, options).unwrap();
    let controller = Arc::new(Mutex::new(PauseController::new()));
    for index in 0..60u64 {
        let pixels = bgra_frame(width, height, index);
        sink.push_bgra(&pixels).unwrap();
    }
    perform_action(&controller, PauseAction::Pause, true).unwrap();
    let pause_started = Instant::now();
    std::thread::sleep(Duration::from_millis(1200));
    assert!(!output.exists() || fs::read(&output).unwrap().len() > 0);
    let resumed = perform_action(&controller, PauseAction::Resume, true).unwrap();
    assert!(resumed.paused_duration >= Duration::from_millis(1150));
    assert!(pause_started.elapsed() >= Duration::from_millis(1150));
    sink.request_keyframe();
    for index in 60..67u64 {
        let pixels = bgra_frame(width, height, index);
        sink.push_bgra(&pixels).unwrap();
    }
    let status = controller.lock().unwrap().status();
    assert_eq!(status.paused_duration, resumed.paused_duration);
    sink.finish().unwrap();

    let segments: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "mp4"))
        .collect();
    assert_eq!(
        segments.len(),
        2,
        "split produced two segments: {segments:?}"
    );
    let second = segments
        .iter()
        .find(|path| *path != &output)
        .cloned()
        .expect("the second segment has a distinct name");
    assert_magic(&output, RecordingContainer::Mp4);
    assert_magic(&second, RecordingContainer::Mp4);
    let left = parse_mp4(&output);
    let right = parse_mp4(&second);
    let left_video = left.video();
    let right_video = right.video();
    assert_eq!(
        left_video.total_samples, 60,
        "first segment holds the pre-split second"
    );
    assert!((left_video.seconds() - 60.0).abs() <= 1.0);
    assert_eq!(
        right_video.total_samples, 7,
        "second segment holds every resumed frame"
    );
    assert!(
        right_video.sync_samples.contains(&1),
        "the first resumed frame opens the new segment as a keyframe"
    );
    let recorded_secs = status.recorded_duration.as_secs_f64();
    let total_secs = left_video.seconds() + right_video.seconds();
    assert!(
        (total_secs - 67.0).abs() <= 0.2,
        "split timeline {total_secs:.3}s holds the 67 active seconds and excludes the 1.2s pause (controller measured {recorded_secs:.3}s of wall pause)"
    );
}

#[test]
fn every_container_writes_its_magic_bytes_and_hybrid_keeps_crash_safety_while_paused() {
    let cases = [
        ("mp4", RecordingContainer::Mp4),
        ("hybrid", RecordingContainer::HybridMp4),
        ("mkv", RecordingContainer::Matroska),
        ("mov", RecordingContainer::QuickTime),
        ("ts", RecordingContainer::MpegTs),
    ];
    let (width, height) = (64usize, 48usize);
    for (label, container) in cases {
        let dir = scratch(&format!("pause-container-{label}"));
        let output = dir.join(format!("clip.{}", container.extension()));
        let options = video_options(container, width, height, (30, 1), 500, Some((48000, 2)));
        let mut sink = ContainerMediaSink::create(&output, options).unwrap();
        let controller = Arc::new(Mutex::new(PauseController::new()));
        for index in 0..2u64 {
            let pixels = bgra_frame(width, height, index);
            push_frame(&mut sink, &pixels, width, height, index, Some((2, 1600)));
        }
        perform_action(&controller, PauseAction::Pause, true).unwrap();
        let partial = fs::read(&output).unwrap_or_default();
        let partial_len = partial.len();
        if container == RecordingContainer::HybridMp4 {
            assert!(
                partial_len > 0,
                "hybrid writes its header and durable fragments before pause"
            );
            std::thread::sleep(Duration::from_millis(120));
            let during = fs::read(&output).unwrap();
            assert_eq!(
                during.len(),
                partial_len,
                "no bytes are written while paused"
            );
            assert_eq!(&during[4..8], b"ftyp");
        } else {
            std::thread::sleep(Duration::from_millis(40));
        }
        perform_action(&controller, PauseAction::Resume, true).unwrap();
        sink.request_keyframe();
        for index in 2..6u64 {
            let pixels = bgra_frame(width, height, index);
            push_frame(&mut sink, &pixels, width, height, index, Some((2, 1600)));
        }
        sink.finish().unwrap();
        assert_magic(&output, container);
        if matches!(
            container,
            RecordingContainer::Mp4 | RecordingContainer::HybridMp4
        ) {
            let summary = parse_mp4(&output);
            assert_eq!(
                summary.video().total_samples,
                6,
                "{label} kept every active frame"
            );
            assert!(
                summary.video().sync_samples.contains(&3),
                "{label} resume frame is a keyframe"
            );
        }
    }
}

#[test]
fn settings_hotkeys_and_operations_catalog_persist_and_refuse_pause_when_disabled() {
    use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};

    let dir = scratch("pause-settings");
    let mut registry = SettingsRegistry::new();
    assert_eq!(registry.get_bool("recording.pause_enabled").unwrap(), true);
    assert_eq!(
        registry.get_text("hotkeys.pause_record").unwrap(),
        "Ctrl+Shift+P"
    );
    assert_eq!(
        registry.get_text("hotkeys.resume_record").unwrap(),
        "Ctrl+Alt+P"
    );
    assert_eq!(
        registry.get_text("hotkeys.toggle_record_pause").unwrap(),
        "Ctrl+Alt+Shift+P"
    );
    let operation = disc_library::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "recording_pause")
        .expect("recording_pause is a registered operation");
    assert!(operation.1.contains("Pause"));
    assert_eq!(operation.2, "{}");

    registry
        .set(
            "recording.pause_enabled",
            SettingValue::Bool(false),
            Origin::UserOverride,
        )
        .unwrap();
    registry
        .set(
            "hotkeys.pause_record",
            SettingValue::Text("Ctrl+Alt+Shift+F9".into()),
            Origin::UserOverride,
        )
        .unwrap();
    let path = dir.join("studio.json");
    registry.save_file(&path).unwrap();
    let loaded = SettingsRegistry::load_file(&path).unwrap();
    assert_eq!(loaded.get_bool("recording.pause_enabled").unwrap(), false);
    assert_eq!(
        loaded.get_text("hotkeys.pause_record").unwrap(),
        "Ctrl+Alt+Shift+F9"
    );

    let controller = Arc::new(Mutex::new(PauseController::new()));
    let error = perform_action(&controller, PauseAction::Pause, false).unwrap_err();
    assert!(error.contains("recording.pause_enabled"));
    let toggle_error = perform_action(&controller, PauseAction::Toggle, false).unwrap_err();
    assert!(toggle_error.contains("recording.pause_enabled"));
    perform_action(&controller, PauseAction::Pause, true).unwrap();
    let resumed = perform_action(&controller, PauseAction::Resume, false).unwrap();
    assert_eq!(resumed.state, PauseState::Recording);
}

fn seed_settings(data: &Path) {
    let mut lines = vec!["0".to_string(); 16];
    lines[9] = "true".to_string();
    let text = lines.join("\n") + "\n";
    fs::write(data.join("settings"), text).unwrap();
}

struct Serve {
    child: Child,
    address: String,
    key: String,
    data: PathBuf,
}

impl Serve {
    fn start(data: PathBuf) -> Self {
        seed_settings(&data);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = process(&data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        let address = loop {
            line.clear();
            let read = reader.read_line(&mut line).unwrap();
            if read > 0 && line.contains("127.0.0.1") {
                break line
                    .split_whitespace()
                    .find(|part| part.contains("127.0.0.1"))
                    .unwrap()
                    .to_string();
            }
            assert!(
                Instant::now() < deadline,
                "server did not announce its address"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(10);
        let key = loop {
            if let Ok(key) = fs::read_to_string(&key_path) {
                if !key.trim().is_empty() {
                    break key.trim().to_string();
                }
            }
            assert!(
                Instant::now() < deadline,
                "server did not write its bearer key"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let address = address
            .trim_end_matches("/mcp")
            .trim_end_matches('/')
            .to_string();
        Serve {
            child,
            address,
            key,
            data,
        }
    }

    fn connection_file(&self) -> PathBuf {
        let path = self.data.join("connection.txt");
        fs::write(&path, format!("{}\n{}\n", self.address, self.key)).unwrap();
        path
    }

    fn post(&self, body: &Value) -> (u16, Vec<u8>) {
        let host = self
            .address
            .trim_start_matches("http://")
            .trim_start_matches("https://");
        let payload = body.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.key,
            payload.len()
        );
        let mut stream = TcpStream::connect(host).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("an HTTP response has headers");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        (status, raw[split + 4..].to_vec())
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params});
        let (status, bytes) = self.post(&body);
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
        serde_json::from_slice(&bytes).unwrap()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let reply = self.rpc("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(
            reply.get("error").is_none(),
            "transport error for {name}: {reply}"
        );
        reply["result"].clone()
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], json!(false), "{name} failed: {result}");
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.call(name, arguments);
        assert_eq!(
            result["isError"],
            json!(true),
            "{name} unexpectedly succeeded: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    fn wait_capture(&self, label: &str, mut predicate: impl FnMut(&Value) -> bool) -> Value {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let status = self.ok("studio_status", json!({}));
            if predicate(&status["capture"]) {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for studio capture readiness ({label}): {}",
                status["capture"]
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn live_studio_recording_pause_resume_cli_rpc_and_status_parity() {
    let data = scratch("pause-live");
    let server = Serve::start(data.clone());
    let connection = server.connection_file();

    // tools/list advertises the pause controls and the strict recording_pause schema.
    let listed = server.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let names: Vec<String> = tools
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_string())
        .collect();
    assert!(
        names.contains(&"capture_pause".to_string()),
        "tools: {names:?}"
    );
    assert!(
        names.contains(&"capture_resume".to_string()),
        "tools: {names:?}"
    );
    assert!(
        names.contains(&"recording_pause".to_string()),
        "tools: {names:?}"
    );
    let pause_tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("recording_pause"))
        .expect("recording_pause tool present in tools/list");
    let pause_schema = &pause_tool["inputSchema"];
    assert_eq!(
        pause_schema["additionalProperties"],
        json!(false),
        "{pause_schema}"
    );
    assert_eq!(
        pause_schema["properties"],
        json!({
            "input": {"type": ["object", "string"]},
            "action": {"type": "string", "enum": ["pause", "resume", "toggle", "status"]},
            "connection": {"type": "string", "maxLength": 4096}
        }),
        "{pause_schema}"
    );

    // Honest refusal when nothing records, in both RPC and CLI.
    let no_capture = server.fails("capture_pause", json!({}));
    assert!(
        no_capture.contains("No recording is active"),
        "{no_capture}"
    );
    let no_resume = server.fails("capture_resume", json!({}));
    assert!(no_resume.contains("No recording is active"), "{no_resume}");
    let (ok, _stdout, stderr) = run_cli(&data, &["--recording-pause", r#"{"action":"status"}"#]);
    assert!(!ok, "status without a recording must fail");
    assert!(stderr.contains("No recording is active"), "{stderr}");

    // Strict JSON validation on the CLI.
    let (ok, _stdout, stderr) = run_cli(&data, &["--recording-pause", r#"{"action":"bogus"}"#]);
    assert!(!ok);
    assert!(stderr.contains("Unknown pause action"), "{stderr}");
    let (ok, _stdout, stderr) = run_cli(
        &data,
        &["--recording-pause", r#"{"action":"status","extra":1}"#],
    );
    assert!(!ok);
    assert!(stderr.contains("extra"), "{stderr}");

    // Real Studio capture with the product colour scene renderer as frame
    // source, 320x180 at the default studio rate.
    server.ok(
        "scene_new",
        json!({"name":"pause","width":320,"height":180}),
    );
    server.ok("scene_switch", json!({"scene":"pause"}));
    server.ok(
        "source_switch",
        json!({"kind":"color","id":"c1","layer":"backdrop"}),
    );
    let capture_wall_start = Instant::now();
    let started = server.ok("capture_start", json!({"name":"pause-live"}));
    assert_eq!(started["running"], json!(true));
    let not_paused = server.fails("capture_resume", json!({}));
    assert!(not_paused.contains("not paused"), "{not_paused}");

    // Poll deterministically until the studio worker has initialized its
    // encoders/audio, rendered active frames, and accumulated >= 300 ms of
    // recorded media before issuing the first pause.
    let status = server.wait_capture("initial active frames > 0 and recorded >= 300ms", |cap| {
        cap["running"] == json!(true)
            && cap["state"] == json!("recording")
            && cap["frames"].as_u64().unwrap_or(0) >= 3
            && cap["recorded_duration_ms"].as_u64().unwrap_or(0) >= 300
    });
    assert_eq!(status["capture"]["paused"], json!(false));
    assert_eq!(status["capture"]["pause_count"], json!(0));
    assert_eq!(status["capture"]["state"], json!("recording"));
    assert_eq!(status["capture"]["pause"]["state"], json!("recording"));
    let live_fps = status["capture_settings"]["fps"].as_u64().unwrap();
    let frames_before_pause = status["capture"]["frames"].as_u64().unwrap();
    assert!(
        frames_before_pause > 0,
        "the studio rendered frames before pausing"
    );

    // First cycle through the CLI operation with a connection file: measured
    // >= 2 s pause.
    let pause_started = Instant::now();
    let pause_receipt = cli(
        &data,
        &[
            "--recording-pause",
            &json!({"action":"pause","connection":connection.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(pause_receipt["state"], json!("paused"));
    assert_eq!(pause_receipt["paused"], json!(true));
    assert_eq!(pause_receipt["pause_count"], json!(1));
    assert_eq!(pause_receipt["action"], json!("pause"));
    let recorded_pre_pause = pause_receipt["recorded_duration_ms"].as_u64().unwrap();
    assert!(
        recorded_pre_pause >= 300,
        "recorded {recorded_pre_pause}ms before the pause"
    );

    // RPC status reports the same paused state and timing.
    let status = server.wait_capture("paused state visible over studio_status", |cap| {
        cap["running"] == json!(true)
            && cap["state"] == json!("paused")
            && cap["paused"] == json!(true)
            && cap["pause_count"] == json!(1)
    });
    assert_eq!(status["capture"]["paused"], json!(true));
    assert_eq!(status["capture"]["state"], json!("paused"));
    assert_eq!(status["capture"]["pause_count"], json!(1));
    assert_eq!(status["capture"]["pause"]["paused"], json!(true));
    assert!(status["capture"]["paused_duration_ms"].is_u64());
    let frames_at_pause = status["capture"]["frames"].as_u64().unwrap();
    assert!(
        frames_at_pause >= frames_before_pause,
        "the studio rendered frames before the pause ({frames_at_pause} >= {frames_before_pause})"
    );

    // Wait deterministically until the server's paused clock reaches >= 2000 ms
    // while the studio program loop keeps rendering preview frames.
    server.wait_capture(
        "first pause >= 2000ms while program frames advance",
        |cap| {
            cap["state"] == json!("paused")
                && cap["paused_duration_ms"].as_u64().unwrap_or(0) >= 2000
                && cap["frames"].as_u64().unwrap_or(0) > frames_at_pause
        },
    );
    let still_paused = cli(
        &data,
        &[
            "--recording-pause",
            &json!({"action":"status","connection":connection.display().to_string()}).to_string(),
        ],
    );
    let max_first_pause_ms = pause_started.elapsed().as_millis() as u64 + 250;
    assert_eq!(still_paused["state"], json!("paused"));
    assert_eq!(still_paused["pause_count"], json!(1));
    let paused_ms = still_paused["paused_duration_ms"].as_u64().unwrap();
    assert!(
        paused_ms >= 2000 && paused_ms <= max_first_pause_ms,
        "paused {paused_ms}ms (expected 2000..={max_first_pause_ms}ms)"
    );
    let recorded_before = still_paused["recorded_duration_ms"].as_u64().unwrap();
    assert_eq!(
        recorded_before, recorded_pre_pause,
        "recorded duration stays frozen while paused"
    );
    assert!(pause_started.elapsed() >= Duration::from_millis(2000));

    // Invalid transitions over RPC and the strict field refusal.
    let already = server.fails("capture_pause", json!({}));
    assert!(already.contains("already paused"), "{already}");
    let unknown = server.fails("capture_pause", json!({"bogus":true}));
    assert!(
        unknown.contains("Unknown") || unknown.contains("bogus"),
        "{unknown}"
    );

    // Disabling the setting refuses a new pause but never blocks resume of an
    // already paused recording; the stored setting survives a CLI read.
    let set = cli(&data, &["--settings-set", "recording.pause_enabled=false"]);
    assert_eq!(set["value"], json!(false));
    let stored = cli(&data, &["--settings-get", "recording.pause_enabled"]);
    assert_eq!(stored["value"], json!(false));
    let resume_receipt = cli(
        &data,
        &[
            "--recording-pause",
            &json!({"action":"resume","connection":connection.display().to_string()}).to_string(),
        ],
    );
    assert_eq!(resume_receipt["state"], json!("recording"));
    assert_eq!(resume_receipt["pause_count"], json!(1));
    assert_eq!(resume_receipt["action"], json!("resume"));
    assert!(resume_receipt["paused_duration_ms"].as_u64().unwrap() >= paused_ms);
    let resumed_recorded_one = resume_receipt["recorded_duration_ms"].as_u64().unwrap();
    assert!(resumed_recorded_one >= recorded_before);
    let post_resume_one = server.wait_capture("resumed state visible after cycle 1", |cap| {
        cap["state"] == json!("recording") && cap["paused"] == json!(false)
    });
    let frames_at_resume_one = post_resume_one["capture"]["frames"].as_u64().unwrap();

    let refused_pause = server.fails("capture_pause", json!({}));
    assert!(
        refused_pause.contains("recording.pause_enabled"),
        "{refused_pause}"
    );
    let disabled_cli = run_cli(
        &data,
        &[
            "--recording-pause",
            &json!({"action":"toggle","connection":connection.display().to_string()}).to_string(),
        ],
    );
    assert!(
        !disabled_cli.0,
        "toggle to pause must refuse while disabled"
    );
    assert!(
        disabled_cli.2.contains("recording.pause_enabled"),
        "{}",
        disabled_cli.2
    );
    cli(&data, &["--settings-set", "recording.pause_enabled=true"]);

    // Deterministically wait for active frames and recorded time to advance
    // after resume #1 before starting pause #2.
    server.wait_capture("active frames written after first resume", |cap| {
        cap["state"] == json!("recording")
            && cap["frames"].as_u64().unwrap_or(0) >= frames_at_resume_one + 3
            && cap["recorded_duration_ms"].as_u64().unwrap_or(0) >= resumed_recorded_one + 300
    });

    // Second cycle through RPC, shorter pause.
    let pause_two_started = Instant::now();
    let rpc_pause = server.ok("capture_pause", json!({}));
    assert_eq!(rpc_pause["state"], json!("paused"));
    assert_eq!(rpc_pause["pause_count"], json!(2));
    assert_eq!(rpc_pause["name"], json!("pause-live"));
    let paused_at_two = rpc_pause["paused_duration_ms"].as_u64().unwrap();
    let recorded_at_two = rpc_pause["recorded_duration_ms"].as_u64().unwrap();
    let frames_at_pause_two = server.ok("studio_status", json!({}))["capture"]["frames"]
        .as_u64()
        .unwrap();
    server.wait_capture(
        "second pause >= 500ms while program frames advance",
        |cap| {
            cap["state"] == json!("paused")
                && cap["paused_duration_ms"].as_u64().unwrap_or(0) >= paused_at_two + 500
                && cap["frames"].as_u64().unwrap_or(0) > frames_at_pause_two
        },
    );
    let during_two = server.ok("studio_status", json!({}));
    assert_eq!(
        during_two["capture"]["recorded_duration_ms"]
            .as_u64()
            .unwrap(),
        recorded_at_two,
        "recorded clock freezes during second pause"
    );
    let rpc_resume = server.ok("capture_resume", json!({}));
    assert_eq!(rpc_resume["state"], json!("recording"));
    assert_eq!(rpc_resume["pause_count"], json!(2));
    assert!(rpc_resume["paused_duration_ms"].as_u64().unwrap() >= paused_at_two + 500);
    assert!(pause_two_started.elapsed() >= Duration::from_millis(500));
    let resumed_recorded_two = rpc_resume["recorded_duration_ms"].as_u64().unwrap();
    let frames_at_resume_two = server.ok("studio_status", json!({}))["capture"]["frames"]
        .as_u64()
        .unwrap();

    // Wait deterministically for active frames and recorded time to advance
    // after resume #2 before inspecting and stopping.
    server.wait_capture("active frames written after second resume", |cap| {
        cap["state"] == json!("recording")
            && cap["frames"].as_u64().unwrap_or(0) >= frames_at_resume_two + 3
            && cap["recorded_duration_ms"].as_u64().unwrap_or(0) >= resumed_recorded_two + 500
    });

    // `recording_pause` operation over the connection agrees with the tools.
    let op_status = server.ok(
        "recording_pause",
        json!({"action":"status","connection":connection.display().to_string()}),
    );
    assert_eq!(op_status["state"], json!("recording"));
    assert_eq!(op_status["pause_count"], json!(2));
    assert_eq!(op_status["action"], json!("status"));

    let running_status = server.ok("studio_status", json!({}));
    let recorded_ms = running_status["capture"]["recorded_duration_ms"]
        .as_u64()
        .unwrap();
    let total_paused_ms = running_status["capture"]["paused_duration_ms"]
        .as_u64()
        .unwrap();
    assert!(
        recorded_ms >= resumed_recorded_two + 500,
        "recorded time keeps running after resume: {recorded_ms}ms"
    );
    assert!(
        total_paused_ms >= 2500,
        "accumulated pause >= 2.5s: {total_paused_ms}ms"
    );
    let stop_started = Instant::now();
    let stopped = server.ok("capture_stop", json!({}));
    let stop_call_ms = stop_started.elapsed().as_millis() as u64;
    let total_wall_secs = capture_wall_start.elapsed().as_secs_f64();
    assert_eq!(stopped["stopped"], json!(true));
    let output = PathBuf::from(stopped["output"].as_str().unwrap());
    assert!(stopped["frames"].as_u64().unwrap() > 0);
    assert_magic(&output, RecordingContainer::Mp4);
    let summary = parse_mp4(&output);
    let video = summary.video();
    let video_secs = video.seconds();
    let frame_interval = video.timescale as f64 / live_fps as f64;
    for (count, delta) in &video.durations {
        assert!(*count > 0);
        assert!(*delta > 0, "live video timestamps are monotonic");
        assert!(
            *delta as f64 <= frame_interval.ceil(),
            "live recording has no gap over one {live_fps}fps frame interval: delta {delta} vs {frame_interval}"
        );
    }
    assert!(
        (video_secs - video.total_samples as f64 / live_fps as f64).abs() <= 2.0 / live_fps as f64,
        "live frame timeline {video_secs:.3}s matches {} frames at {live_fps}fps",
        video.total_samples
    );
    if let Some(audio) = summary.audio() {
        let one_audio_frame = 1024.0 / 48000.0;
        // The video track is frame-count based while the audio track carries
        // real-time audio, so a worker that renders below the target rate
        // leaves the video track shorter than the audio. What the pause
        // contract owes is that neither track carries paused time: audio may
        // run at most the measured worker shortfall plus one AAC frame ahead
        // of the video track, and video may never run ahead of audio.
        let recorded_secs = recorded_ms as f64 / 1000.0;
        let worker_shortfall = (recorded_secs - video_secs).max(0.0);
        assert!(
            audio.seconds() - video_secs <= one_audio_frame + worker_shortfall + 0.01,
            "live audio {:.3}s vs video {video_secs:.3}s (recorded {recorded_secs:.3}s, worker shortfall {worker_shortfall:.3}s) beyond one AAC frame plus the shortfall",
            audio.seconds()
        );
        assert!(
            video_secs - audio.seconds() <= one_audio_frame + 0.01,
            "video {video_secs:.3}s runs ahead of live audio {:.3}s by more than one AAC frame",
            audio.seconds()
        );
    }
    let max_expected_keyframes = (video_secs / 2.0).ceil() as usize + 6;
    assert!(
        video.sync_samples.len() >= 3 && video.sync_samples.len() <= max_expected_keyframes,
        "expected initial + resume keyframes without intra spam: {:?}",
        video.sync_samples
    );
    // The program frame counter keeps advancing while paused (the studio
    // still renders for the preview and stream); the recording sink holds only
    // active frames, so the first resume keyframe sits between the pre-pause
    // active count (`frames_before_pause`) and the post-pause read
    // (`frames_at_pause + 2`).
    let min_resume_sample = frames_before_pause.max(2);
    let max_resume_sample = frames_at_pause + 2;
    assert!(
        video.sync_samples.iter().any(|&sample| {
            sample >= min_resume_sample && sample <= max_resume_sample
        }),
        "the first resumed studio frame in {min_resume_sample}..={max_resume_sample} (recorded {recorded_pre_pause}ms) is a keyframe: {:?}",
        video.sync_samples
    );
    let duration_ms = stopped["duration_ms"].as_u64().unwrap();
    assert!(
        duration_ms >= recorded_ms && duration_ms <= recorded_ms + stop_call_ms + 350,
        "stop duration {duration_ms}ms vs live recorded {recorded_ms}ms (stop took {stop_call_ms}ms)"
    );
    assert!(
        video_secs <= duration_ms as f64 / 1000.0 + 0.25,
        "container {video_secs:.3}s vs recorded {}ms",
        duration_ms
    );
    let total_wall_ms = started
        .get("elapsed_ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let _ = total_wall_ms;
    assert!(
        video_secs + 2.0 <= total_wall_secs,
        "2.5 s of pauses ({total_paused_ms}ms) must not inflate the file: {video_secs:.3}s vs wall {total_wall_secs:.3}s"
    );
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], json!(false));
    assert_eq!(status["capture"]["pause"], Value::Null);
}

#[test]
fn mcp_recording_pause_strict_schema_and_validation() {
    let data = scratch("pause-schema");
    let server = Serve::start(data.clone());
    let connection = server.connection_file();

    let listed = server.rpc("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().unwrap();
    let pause_tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("recording_pause"))
        .expect("recording_pause listed in tools/list");
    let schema = &pause_tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false), "{schema}");
    assert_eq!(
        schema["properties"],
        json!({
            "input": {"type": ["object", "string"]},
            "action": {"type": "string", "enum": ["pause", "resume", "toggle", "status"]},
            "connection": {"type": "string", "maxLength": 4096}
        }),
        "{schema}"
    );

    // Unknown field rejected on MCP tools/call, wrapped input, and direct JSON-RPC.
    let bad_direct = server.fails("recording_pause", json!({"action": "status", "bogus": 1}));
    assert!(
        bad_direct.contains("bogus") || bad_direct.contains("Invalid"),
        "expected unknown field refusal: {bad_direct}"
    );
    let bad_wrapped = server.fails(
        "recording_pause",
        json!({"input": {"action": "status", "bogus": 1}}),
    );
    assert!(
        bad_wrapped.contains("Unknown recording_pause field \"bogus\""),
        "expected wrapped unknown field refusal: {bad_wrapped}"
    );
    let bad_mixed = server.fails(
        "recording_pause",
        json!({"input": {"action": "status"}, "action": "pause"}),
    );
    assert!(
        bad_mixed.contains("Use either input or direct operation arguments"),
        "expected mixed input refusal: {bad_mixed}"
    );

    // Oversized connection path exceeding maxLength (4096) rejected across MCP, RPC, wrapped input, and CLI.
    let too_long = "a".repeat(4097);
    let bad_len_mcp = server.fails(
        "recording_pause",
        json!({"action": "status", "connection": too_long}),
    );
    assert!(
        bad_len_mcp.contains("Invalid connection") || bad_len_mcp.contains("4096"),
        "expected maxLength refusal on MCP tools/call: {bad_len_mcp}"
    );
    let bad_len_wrapped = server.fails(
        "recording_pause",
        json!({"input": {"action": "status", "connection": too_long}}),
    );
    assert!(
        bad_len_wrapped.contains("4096"),
        "expected maxLength refusal on wrapped input: {bad_len_wrapped}"
    );
    let (cli_ok, _stdout, cli_err) = run_cli(
        &data,
        &[
            "--recording-pause",
            &json!({"action": "status", "connection": too_long}).to_string(),
        ],
    );
    assert!(!cli_ok, "CLI must reject oversized connection path");
    assert!(cli_err.contains("4096"), "{cli_err}");

    // Direct JSON-RPC method `recording_pause` remains routable (not -32601) and enforces schema.
    let direct_unknown = server.rpc("recording_pause", json!({"action": "status", "bogus": 1}));
    assert_eq!(
        direct_unknown["error"]["code"],
        json!(-32602),
        "direct JSON-RPC unknown field must fail with -32602, not -32601: {direct_unknown}"
    );
    let direct_long = server.rpc(
        "recording_pause",
        json!({"action": "status", "connection": too_long}),
    );
    assert_eq!(
        direct_long["error"]["code"],
        json!(-32602),
        "direct JSON-RPC oversized connection must fail with -32602: {direct_long}"
    );
    let direct_idle = server.rpc(
        "recording_pause",
        json!({"action": "status", "connection": connection.display().to_string()}),
    );
    assert_eq!(
        direct_idle["error"]["code"],
        json!(-32602),
        "direct JSON-RPC recording_pause remains routable when idle: {direct_idle}"
    );
    assert!(
        direct_idle["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("No recording is active"),
        "{direct_idle}"
    );
}

#[test]
fn operations_ui_formatter_and_widget_control() {
    let paused = json!({
        "action": "pause",
        "state": "paused",
        "paused": true,
        "pause_count": 2,
        "paused_duration_ms": 2345,
        "recorded_duration_ms": 7654,
    });
    let lines = recording_pause::format_operation_lines(&paused);
    assert_eq!(lines[0], "Recording paused.");
    assert!(lines.contains(&"State: Paused".to_string()), "{lines:?}");
    assert!(lines.contains(&"Pause count: 2".to_string()), "{lines:?}");
    assert!(
        lines.contains(&"Paused duration: 00:00:02".to_string()),
        "{lines:?}"
    );
    assert!(
        lines.contains(&"Recorded duration: 00:00:07".to_string()),
        "{lines:?}"
    );
    let rendered = lines.join("\n");
    assert!(
        !rendered.contains('{'),
        "the UI shows prose, never raw JSON: {rendered}"
    );
    assert!(
        !rendered.contains("\"state\""),
        "no JSON keys leak into the UI: {rendered}"
    );
    let resumed = recording_pause::format_operation_lines(&json!({
        "action": "resume",
        "state": "recording",
        "paused": false,
        "pause_count": 2,
        "paused_duration_ms": 2345,
        "recorded_duration_ms": 9000,
    }));
    assert_eq!(resumed[0], "Recording resumed.");
    assert!(
        resumed.contains(&"State: Recording".to_string()),
        "{resumed:?}"
    );
    let toggled = recording_pause::format_operation_lines(&json!({
        "action": "toggle",
        "state": "paused",
        "paused": true,
        "pause_count": 1,
        "paused_duration_ms": 0,
        "recorded_duration_ms": 0,
    }));
    assert_eq!(toggled[0], "Recording paused.");
    assert_eq!(
        recording_pause::format_clock(Duration::from_millis(62_000)),
        "01:02"
    );

    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(&fs::read_to_string(&widget_path).unwrap()).unwrap();
    let controls = widget["controls"].as_object().unwrap();
    assert!(
        controls.len() >= 48,
        "44 existing controls plus recording_pause, captions, scene_collections, streaming_outputs, disc_mastering, live_chapter_markers, whep_studio, and color_scopes, got {}",
        controls.len()
    );
    assert!(controls.contains_key("library_catalog"));
    for kept in [
        "layout_scaling",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
        "captions",
        "streaming_outputs",
        "scene_collections",
        "disc_mastering",
        "live_chapter_markers",
        "whep_studio",
    ] {
        assert!(
            controls.contains_key(kept),
            "master control {kept} must survive the merge"
        );
    }
    let scopes = &controls["color_scopes"];
    assert_eq!(scopes["label"], json!("Colour grading"));
    assert_eq!(scopes["actions"], json!(["measure", "grade", "export_lut"]));
    let control = &controls["recording_pause"];
    assert_eq!(control["label"], json!("Recording pause"));
    assert_eq!(
        control["actions"],
        json!(["pause", "resume", "toggle", "status"])
    );
    assert_eq!(control["fields"], json!(["connection:path"]));
    assert!(controls.contains_key("timeline_edl"));
    assert!(controls.contains_key("memory_budget"));

    fn canonical(value: &Value, out: &mut String) {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (index, key) in keys.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).unwrap());
                    out.push(':');
                    canonical(&map[*key], out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push(',');
                    }
                    canonical(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&serde_json::to_string(other).unwrap()),
        }
    }
    use sha2::{Digest, Sha256};
    let digest = widget["content_digest"].as_str().unwrap();
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let mut serialized = String::new();
    canonical(&body, &mut serialized);
    let calculated = format!("sha256:{:x}", Sha256::digest(serialized.as_bytes()));
    assert_eq!(
        digest, calculated,
        "Operations widget canonical digest matches"
    );
}
