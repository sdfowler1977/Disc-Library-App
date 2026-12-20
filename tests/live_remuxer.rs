//! Lane checks for the live recording splitter and the remuxer.
//!
//! These checks drive the live recorders over a scratch directory and prove
//! the whole path end to end: a truncated tail leaves every complete movie
//! fragment parseable and reports what did not survive, an automatic split
//! lands on a keyframe in both the fragmented movie and the Matroska
//! writer, chapter markers survive and come back from both containers, a
//! lossless Matroska to movie remux preserves every sample byte, timestamp
//! and key flag and writes playback-only metadata, and a cut Matroska file
//! keeps every complete cluster.

#[path = "../src/live_remuxer.rs"]
mod live_remuxer;

use live_remuxer::{
    read_mkv, recover_recording, remux_mkv_to_mp4, verify_remux, LiveRecorder, MkvRecorder,
    SplitPolicy, TrackSpec,
};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A unique scratch directory inside the project work tree, under the build
/// directory. The directory removes itself when the guard drops.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn scratch_directory(label: &str) -> Scratch {
    let root = Path::new(option_env!("CARGO_MANIFEST_DIR").unwrap_or("."));
    let path = root
        .join("target")
        .join("live-remuxer-scratch")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
    std::fs::create_dir_all(&path).expect("the scratch directory creates");
    Scratch { path }
}

/// Deterministic sample bytes for one sample of one track.
fn sample_bytes(track: usize, index: usize) -> Vec<u8> {
    (0..64)
        .map(|byte| {
            (byte as u32 * 31 + track as u32 * 7 + index as u32 * 13) as u8
        })
        .collect()
}

/// The complete `esds` configuration box of a one channel AAC track at
/// forty-four thousand one hundred hertz: the element stream descriptor, the
/// decoder configuration descriptor and the audio specific configuration
/// inside it.
fn aac_config() -> Vec<u8> {
    let body: Vec<u8> = vec![
        0x03, 0x16, // the element stream descriptor, twenty-two bytes
        0x00, 0x01, 0x00, // the descriptor identifier and the stream flags
        0x04, 0x11, // the decoder configuration descriptor, seventeen bytes
        0x40, 0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xF4, 0x00, 0x00, 0x01, 0xDA,
        0x05, 0x02, // the decoder specific descriptor, two bytes
        0x12, 0x08, // the audio specific configuration: AAC LC, one channel
    ];
    let mut bytes = Vec::with_capacity(8 + body.len());
    bytes.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    bytes.extend_from_slice(b"esds");
    bytes.extend_from_slice(&body);
    bytes
}

/// A picture track: three hundred and twenty by two hundred and forty, one
/// thousand time units per second so a time unit is a millisecond.
fn video_track() -> TrackSpec {
    TrackSpec::picture(320, 240, 1000, *b"eng", &[0x01, 0x64, 0x00, 0x1F, 0xFF])
}

/// A sound track: one channel AAC at forty-four thousand one hundred hertz.
fn audio_track() -> TrackSpec {
    TrackSpec::sound(*b"mp4a", 44_100, 1, *b"eng", &aac_config())
}

/// The length of one segment file.
fn file_length(path: &Path) -> u64 {
    std::fs::metadata(path)
        .unwrap_or_else(|e| panic!("the segment file at {} reads: {e}", path.display()))
        .len()
}

/// Cut a segment file to a length, as an interruption would.
fn truncate(path: &Path, length: u64) {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap_or_else(|e| panic!("the segment file at {} opens: {e}", path.display()));
    file.set_len(length)
        .unwrap_or_else(|e| panic!("the segment file at {} truncates: {e}", path.display()));
}

/// A truncated tail leaves every complete fragment parseable.
///
/// The recording flushes five fragments and is cut in two ways: exactly at
/// the end of the fourth fragment, where every complete fragment survives
/// and nothing is dropped, and part-way through the fifth fragment, where
/// recovery keeps the first four fragments whole and reports the bytes that
/// did not survive.
#[test]
fn a_truncated_tail_leaves_every_complete_fragment() {
    let directory = scratch_directory("truncated-tail");

    // The first recording: cut at the boundary of the fourth fragment.
    let mut boundary = LiveRecorder::start(
        directory.path(),
        "boundary",
        SplitPolicy::unbounded(),
        &[video_track(), audio_track()],
    )
    .expect("the recording starts");
    let mut video: Vec<(u64, Vec<u8>, bool)> = Vec::new();
    let mut audio: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut lengths: Vec<u64> = Vec::new();
    for fragment in 0..5u32 {
        for step in 0..2u32 {
            let index = fragment * 2 + step;
            let timestamp = 40 * u64::from(index);
            let data = sample_bytes(0, index as usize);
            let is_key = index % 5 == 0;
            boundary
                .add_sample(0, &data, timestamp, 40, is_key)
                .expect("the picture sample admits");
            video.push((timestamp, data, is_key));
        }
        let timestamp = 1764 * u64::from(fragment);
        let data = sample_bytes(1, fragment as usize);
        boundary
            .add_sample(1, &data, timestamp, 1764, false)
            .expect("the sound sample admits");
        audio.push((timestamp, data));
        boundary.flush_fragment().expect("the fragment is durable");
        let path = boundary.segment_paths().last().cloned().expect("a segment");
        lengths.push(file_length(&path));
    }

    // Cut exactly at the end of the fourth fragment.
    let path = directory.path().join("boundary.mp4");
    truncate(&path, lengths[3]);
    let recovered = recover_recording(&path).expect("the cut recording recovers");
    assert_eq!(recovered.fragments.len(), 4, "the four complete fragments survive");
    assert_eq!(recovered.dropped_bytes, 0, "nothing was dropped");
    for (index, fragment) in recovered.fragments.iter().enumerate() {
        assert_eq!(fragment.sequence, index as u32 + 1);
        assert_eq!(fragment.per_track, vec![2, 1]);
        assert!(!fragment.torn);
    }
    assert_eq!(recovered.tracks.len(), 2);
    for (sample_index, sample) in recovered.tracks[0].samples.iter().enumerate() {
        let (timestamp, data, is_key) = &video[sample_index];
        assert_eq!(sample.timestamp, *timestamp, "the picture timestamp survives");
        assert_eq!(&sample.data, data, "the picture bytes survive");
        assert_eq!(sample.is_key, *is_key, "the key flag survives");
    }
    for (sample_index, sample) in recovered.tracks[1].samples.iter().enumerate() {
        let (timestamp, data) = &audio[sample_index];
        assert_eq!(sample.timestamp, *timestamp, "the sound timestamp survives");
        assert_eq!(&sample.data, data, "the sound bytes survive");
    }

    // The second recording: cut part-way through the fifth fragment.
    let mut mid = LiveRecorder::start(
        directory.path(),
        "mid-fragment",
        SplitPolicy::unbounded(),
        &[video_track(), audio_track()],
    )
    .expect("the recording starts");
    for fragment in 0..5u32 {
        for step in 0..2u32 {
            let index = fragment * 2 + step;
            mid.add_sample(
                0,
                &sample_bytes(0, index as usize),
                40 * u64::from(index),
                40,
                index % 5 == 0,
            )
            .expect("the picture sample admits");
        }
        mid.add_sample(
            1,
            &sample_bytes(1, fragment as usize),
            1764 * u64::from(fragment),
            1764,
            false,
        )
        .expect("the sound sample admits");
        mid.flush_fragment().expect("the fragment is durable");
    }
    let path = directory.path().join("mid-fragment.mp4");
    let cut = lengths[3] + (lengths[4] - lengths[3]) / 2;
    truncate(&path, cut);
    let recovered = recover_recording(&path).expect("the cut recording recovers");
    assert!(
        (4..=5).contains(&recovered.fragments.len()),
        "the fifth fragment is either torn or absent, got {}",
        recovered.fragments.len()
    );
    if recovered.fragments.len() == 5 {
        assert!(recovered.fragments[4].torn, "the fifth fragment is torn");
    }
    assert!(recovered.tracks[0].samples.len() >= 8, "the first four fragments survive");
    for (sample_index, sample) in recovered.tracks[0].samples.iter().take(8).enumerate() {
        let (timestamp, data, is_key) = &video[sample_index];
        assert_eq!(sample.timestamp, *timestamp);
        assert_eq!(&sample.data, data);
        assert_eq!(sample.is_key, *is_key);
    }
    assert!(
        recovered.dropped_bytes > 0,
        "the recovery reports the bytes that did not survive"
    );
}

/// A split lands on a keyframe in both writers.
///
/// The split policy caps a segment at one hundred milliseconds; a sample
/// every forty milliseconds with a keyframe every fifth sample makes three
/// segments of five samples in each writer, and every segment after the
/// first starts on the keyframe the policy was waiting for.
#[test]
fn a_split_lands_on_a_keyframe_in_both_recorders() {
    let directory = scratch_directory("keyframe-split");
    let policy = SplitPolicy::new(Some(Duration::from_millis(100)), None);
    let tracks = [video_track()];

    // The movie side.
    let mut movie = LiveRecorder::start(directory.path(), "movie-split", policy.clone(), &tracks)
        .expect("the recording starts");
    let mut expected: Vec<(u64, Vec<u8>, bool)> = Vec::new();
    for index in 0..15u32 {
        let timestamp = 40 * u64::from(index);
        let data = sample_bytes(0, index as usize);
        let is_key = index % 5 == 0;
        movie
            .add_sample(0, &data, timestamp, 40, is_key)
            .expect("the sample admits");
        expected.push((timestamp, data, is_key));
    }
    let summary = movie.finish().expect("the recording finishes");
    assert_eq!(summary.segments.len(), 3, "the recording splits into three segments");
    let mut seen = 0usize;
    for (segment_index, segment) in summary.segments.iter().enumerate() {
        let recovered = recover_recording(&segment.path)
            .unwrap_or_else(|e| panic!("segment {segment_index} recovers: {e}"));
        assert_eq!(recovered.fragments.len(), 1, "one fragment per segment");
        assert!(!recovered.fragments[0].torn);
        assert_eq!(
            recovered.tracks[0].samples.len(),
            5,
            "segment {segment_index} holds five samples"
        );
        for (sample_index, sample) in recovered.tracks[0].samples.iter().enumerate() {
            let (timestamp, data, is_key) = &expected[seen + sample_index];
            assert_eq!(sample.timestamp, *timestamp);
            assert_eq!(&sample.data, data);
            assert_eq!(sample.is_key, *is_key);
        }
        if segment_index > 0 {
            assert!(
                recovered.tracks[0].samples[0].is_key,
                "segment {segment_index} starts on a keyframe"
            );
        }
        seen += 5;
    }
    assert_eq!(seen, 15, "every sample survived the splits");

    // The Matroska side.
    let mut mkv = MkvRecorder::start(directory.path(), "mkv-split", policy, &tracks)
        .expect("the recording starts");
    for index in 0..15u32 {
        mkv.add_sample(
            0,
            &sample_bytes(0, index as usize),
            40 * u64::from(index),
            40,
            index % 5 == 0,
        )
        .expect("the sample admits");
    }
    let mkv_summary = mkv.finish().expect("the recording finishes");
    assert_eq!(
        mkv_summary.segments.len(),
        3,
        "the Matroska recording splits into three segments"
    );
    let mut seen = 0usize;
    for (segment_index, segment) in mkv_summary.segments.iter().enumerate() {
        let recording = read_mkv(&segment.path)
            .unwrap_or_else(|e| panic!("Matroska segment {segment_index} reads: {e}"));
        assert_eq!(
            recording.samples.len(),
            5,
            "Matroska segment {segment_index} holds five blocks"
        );
        for (sample_index, block) in recording.samples.iter().enumerate() {
            let (timestamp, data, is_key) = &expected[seen + sample_index];
            assert_eq!(block.timestamp, *timestamp);
            assert_eq!(&block.data, data);
            assert_eq!(block.is_key, *is_key);
        }
        if segment_index > 0 {
            assert!(
                recording.samples[0].is_key,
                "Matroska segment {segment_index} starts on a keyframe"
            );
        }
        seen += 5;
    }
    assert_eq!(seen, 15, "every sample survived the Matroska splits");
}

/// Chapter markers survive and come back from both containers.
///
/// Markers set mid-recording are durable the moment they are set, the
/// recording clock stamps them, and both the movie recovery and the
/// Matroska reader hand them back with their timestamps and titles.
#[test]
fn chapter_markers_survive_and_come_back() {
    let directory = scratch_directory("chapters");
    let tracks = [video_track(), audio_track()];

    // The movie side.
    let mut movie =
        LiveRecorder::start(directory.path(), "chaptered", SplitPolicy::unbounded(), &tracks)
            .expect("the recording starts");
    for index in 0..10u32 {
        movie
            .add_sample(
                0,
                &sample_bytes(0, index as usize),
                40 * u64::from(index),
                40,
                index % 5 == 0,
            )
            .expect("the picture sample admits");
        movie
            .add_sample(
                1,
                &sample_bytes(1, index as usize),
                1764 * u64::from(index),
                1764,
                false,
            )
            .expect("the sound sample admits");
    }
    let first = movie.add_chapter("First").expect("the first marker sets");
    assert_eq!(first.timestamp_ms, 400, "the marker stamps the recording clock");
    for index in 10..15u32 {
        movie
            .add_sample(
                0,
                &sample_bytes(0, index as usize),
                40 * u64::from(index),
                40,
                index % 5 == 0,
            )
            .expect("the picture sample admits");
        movie
            .add_sample(
                1,
                &sample_bytes(1, index as usize),
                1764 * u64::from(index),
                1764,
                false,
            )
            .expect("the sound sample admits");
    }
    let second = movie.add_chapter("Second").expect("the second marker sets");
    assert_eq!(second.timestamp_ms, 600, "the marker stamps the recording clock");
    assert_eq!(
        movie.chapters().len(),
        2,
        "the recorder reports both markers while it records"
    );
    assert_eq!(movie.chapters()[0], first);
    assert_eq!(movie.chapters()[1], second);
    movie.flush_fragment().expect("the fragment is durable");
    let summary = movie.finish().expect("the recording finishes");
    assert_eq!(summary.chapters.len(), 2);
    assert_eq!(summary.chapters[0], first);
    assert_eq!(summary.chapters[1], second);
    let recovered = recover_recording(&summary.segments[0].path)
        .expect("the recording recovers");
    assert_eq!(recovered.chapters.len(), 2, "both markers come back");
    assert_eq!(recovered.chapters[0], first);
    assert_eq!(recovered.chapters[1], second);

    // The Matroska side.
    let mut mkv =
        MkvRecorder::start(directory.path(), "mkv-chaptered", SplitPolicy::unbounded(), &tracks)
            .expect("the recording starts");
    for index in 0..10u32 {
        mkv.add_sample(
            0,
            &sample_bytes(0, index as usize),
            40 * u64::from(index),
            40,
            index % 5 == 0,
        )
        .expect("the picture sample admits");
        mkv.add_sample(
            1,
            &sample_bytes(1, index as usize),
            1764 * u64::from(index),
            1764,
            false,
        )
        .expect("the sound sample admits");
    }
    let mkv_first = mkv.add_chapter("First").expect("the first marker sets");
    assert_eq!(mkv_first.timestamp_ms, 400, "the marker stamps the recording clock");
    for index in 10..15u32 {
        mkv.add_sample(
            0,
            &sample_bytes(0, index as usize),
            40 * u64::from(index),
            40,
            index % 5 == 0,
        )
        .expect("the picture sample admits");
        mkv.add_sample(
            1,
            &sample_bytes(1, index as usize),
            1764 * u64::from(index),
            1764,
            false,
        )
        .expect("the sound sample admits");
    }
    let mkv_second = mkv.add_chapter("Second").expect("the second marker sets");
    assert_eq!(mkv_second.timestamp_ms, 600, "the marker stamps the recording clock");
    assert_eq!(
        mkv.chapters().len(),
        2,
        "the Matroska recorder reports both markers while it records"
    );
    assert_eq!(mkv.chapters()[0], mkv_first);
    assert_eq!(mkv.chapters()[1], mkv_second);
    let mkv_summary = mkv.finish().expect("the recording finishes");
    assert_eq!(mkv_summary.chapters.len(), 2);
    let mkv_recovered = read_mkv(&mkv_summary.segments[0].path)
        .expect("the Matroska recording reads");
    assert_eq!(mkv_recovered.chapters.len(), 2, "both markers come back");
    assert_eq!(mkv_recovered.chapters[0], mkv_first);
    assert_eq!(mkv_recovered.chapters[1], mkv_second);
}

/// A lossless Matroska to movie remux.
///
/// The remux carries every sample byte, timestamp and key flag across
/// without re-encoding, the verification stands on its own, and the
/// destination holds playback-only metadata: the sample tables are whole and
/// there is not a movie fragment in the file.
#[test]
fn a_remux_is_lossless_and_plays_clean() {
    let directory = scratch_directory("remux");
    let tracks = [video_track(), audio_track()];
    let mut mkv =
        MkvRecorder::start(directory.path(), "source", SplitPolicy::unbounded(), &tracks)
            .expect("the recording starts");
    let mut video: Vec<(u64, Vec<u8>, bool)> = Vec::new();
    let mut audio: Vec<(u64, Vec<u8>)> = Vec::new();
    for index in 0..10u32 {
        let timestamp = 40 * u64::from(index);
        let data = sample_bytes(0, index as usize);
        let is_key = index % 5 == 0;
        mkv.add_sample(0, &data, timestamp, 40, is_key)
            .expect("the picture sample admits");
        video.push((timestamp, data, is_key));
        let timestamp = 1764 * u64::from(index);
        let data = sample_bytes(1, index as usize);
        mkv.add_sample(1, &data, timestamp, 1764, false)
            .expect("the sound sample admits");
        audio.push((timestamp, data));
    }
    let marker = mkv.add_chapter("Opening").expect("the marker sets");
    let summary = mkv.finish().expect("the recording finishes");
    assert_eq!(summary.segments.len(), 1);
    assert_eq!(summary.chapters, vec![marker]);

    let destination = directory.path().join("remuxed.mp4");
    let remuxed = remux_mkv_to_mp4(&summary.segments[0].path, &destination)
        .expect("the remux runs");
    assert_eq!(remuxed.segments.len(), 1);
    assert_eq!(remuxed.segments[0].samples, 20, "every sample crossed");
    assert_eq!(remuxed.chapters, summary.chapters, "the marker crossed");

    // The verification stands on its own.
    verify_remux(&summary.segments[0].path, &destination)
        .expect("the verification holds");

    // The destination holds playback-only metadata.
    let recovered = recover_recording(&destination).expect("the destination recovers");
    assert!(
        recovered.fragments.is_empty(),
        "the remuxed file carries no movie fragment"
    );
    assert_eq!(recovered.tracks.len(), 2);
    assert_eq!(recovered.tracks[0].handler, *b"vide");
    assert_eq!(recovered.tracks[0].codec, *b"avc1");
    assert_eq!(recovered.tracks[0].timescale, 1000);
    assert_eq!(recovered.tracks[1].handler, *b"soun");
    assert_eq!(recovered.tracks[1].codec, *b"mp4a");
    assert_eq!(recovered.tracks[1].timescale, 44_100);
    for (sample_index, sample) in recovered.tracks[0].samples.iter().enumerate() {
        let (timestamp, data, is_key) = &video[sample_index];
        assert_eq!(sample.timestamp, *timestamp, "the picture timestamp is exact");
        assert_eq!(&sample.data, data, "the picture bytes are exact");
        assert_eq!(sample.duration, 40, "the picture duration is exact");
        assert_eq!(sample.is_key, *is_key, "the key flag is exact");
    }
    for (sample_index, sample) in recovered.tracks[1].samples.iter().enumerate() {
        let (timestamp, data) = &audio[sample_index];
        assert_eq!(sample.timestamp, *timestamp, "the sound timestamp is exact");
        assert_eq!(&sample.data, data, "the sound bytes are exact");
        assert_eq!(sample.duration, 1764, "the sound duration is exact");
        assert!(!sample.is_key);
    }
}

/// A cut Matroska file keeps its complete clusters.
///
/// The recording flushes four clusters and is cut part-way through the
/// fourth. The reader hands back the three complete clusters in full, the
/// blocks of the cut cluster that fit, the torn flag, and the tracks and
/// timestamp scale that survived.
#[test]
fn a_cut_matroska_file_keeps_its_complete_clusters() {
    let directory = scratch_directory("mkv-torn");
    let tracks = [video_track()];
    let mut mkv =
        MkvRecorder::start(directory.path(), "torn", SplitPolicy::unbounded(), &tracks)
            .expect("the recording starts");
    let mut samples: Vec<(u64, Vec<u8>, bool)> = Vec::new();
    let mut boundaries: Vec<u64> = Vec::new();
    for cluster in 0..4u32 {
        for step in 0..3u32 {
            let index = cluster * 3 + step;
            let timestamp = 40 * u64::from(index);
            let data = sample_bytes(0, index as usize);
            let is_key = step == 0;
            mkv.add_sample(0, &data, timestamp, 40, is_key)
                .expect("the sample admits");
            samples.push((timestamp, data, is_key));
        }
        mkv.flush().expect("the cluster is durable");
        let path = mkv.segment_paths().last().cloned().expect("a segment");
        boundaries.push(file_length(&path));
    }

    // Cut part-way through the fourth cluster.
    let path = directory.path().join("torn.mkv");
    let cut = boundaries[2] + (boundaries[3] - boundaries[2]) / 2;
    truncate(&path, cut);
    let recording = read_mkv(&path).expect("the cut file reads");
    assert!(recording.torn_tail, "the cut is reported");
    assert_eq!(recording.timestamp_scale, 1_000_000, "the scale survives");
    assert_eq!(recording.tracks.len(), 1, "the track survives");
    assert_eq!(recording.tracks[0].codec_id, b"V_MPEG4/ISO/AVC");
    assert_eq!(recording.tracks[0].track_type, 1);
    assert!(
        recording.samples.len() >= 9,
        "the three complete clusters survive, got {}",
        recording.samples.len()
    );
    for (sample_index, block) in recording.samples.iter().take(9).enumerate() {
        let (timestamp, data, is_key) = &samples[sample_index];
        assert_eq!(block.timestamp, *timestamp);
        assert_eq!(&block.data, data);
        assert_eq!(block.is_key, *is_key);
    }
}