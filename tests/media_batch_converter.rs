//! Checks for the batch media converter: the conversion matrix and the
//! conversion plan, the job queue with its concurrency, retry and recovery
//! behaviour, the tag preservation plan, the post-queue actions including
//! the executed checksum verification, the crash-safe checkpoint round trip,
//! and the A/B compare preview planner with its PSNR, SSIM and loudness
//! metrics.
//!
//! The checks prove: every format round-trips through its identifier and
//! extension and the matrix states which codecs and tags each format carries;
//! the planner derives a repack, a transcode or an extraction from the
//! declared facts and the target profile and refuses the combinations the
//! matrix does not carry; a zero is an invalid value, not a ceiling, and no
//! stated limit is capped; the queue enforces the configured concurrency,
//! counts attempts, reschedules failures through the retry backoff, recovers
//! interrupted work on restart and quarantines a checkpoint it cannot read;
//! the checkpoint is written atomically behind a readable format marker,
//! ignores unknown extra fields and carries no identity field; the tag plan
//! carries what the target holds, renames through the configured mapping and
//! reports every drop with its reason; the post-queue actions fire per job
//! and once for the queue, and the checksum action verifies the output file
//! itself; and the A/B planner aligns windows across the declared offset and
//! the metrics measure the known difference between two clips.
//!
//! The module is included by path so it is tested standalone, exactly as it
//! ships, without the product's module tree.

#[path = "../src/media_batch_converter.rs"]
mod media_batch_converter;

use media_batch_converter::{
    plan_ab_windows, plan_conversion, plan_tag_preservation, compare_ab, compare_clips,
    file_checksum, loudness_lufs, psnr_db, sha256_of, ssim, ActionReport, AudioCodec,
    AudioSelection, AudioStream, CarriedTag, CHECKPOINT_FORMAT, CompletionReport,
    ConversionKind, ConverterQueue, DropReason, EnqueueRequest, JobPhase, MediaFormat,
    PostAction, PowerAction, QueuePolicy, RetryPolicy, SourceMedia, StreamAction,
    TargetProfile, TagMap, TagSet, VideoCodec, VideoStream, VideoTarget, AbClip, AbPlanRequest,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Scratch directories
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("media-batch-converter-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn checkpoint(&self) -> PathBuf {
        self.path.join("converter.json")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fixed_time(seconds: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(seconds)
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn video(codec: VideoCodec) -> VideoStream {
    VideoStream {
        codec,
        width: 1920,
        height: 1080,
        bitrate_kbps: Some(8000),
    }
}

fn audio(track: u32, codec: AudioCodec) -> AudioStream {
    AudioStream {
        track,
        codec,
        sample_rate: 48000,
        channels: 2,
        bitrate_kbps: Some(256),
    }
}

fn source_mp4() -> SourceMedia {
    SourceMedia::new(MediaFormat::Mp4)
        .with_video(video(VideoCodec::H264))
        .with_audio(audio(0, AudioCodec::Aac))
}

fn source_mkv_vp9_opus() -> SourceMedia {
    SourceMedia::new(MediaFormat::Mkv)
        .with_video(video(VideoCodec::Vp9))
        .with_audio(audio(0, AudioCodec::Opus))
        .with_audio(audio(1, AudioCodec::Opus))
}

fn source_wav() -> SourceMedia {
    SourceMedia::new(MediaFormat::Wav).with_audio(audio(0, AudioCodec::Pcm))
}

fn request(facts: SourceMedia, target: TargetProfile) -> EnqueueRequest {
    EnqueueRequest {
        title: "a conversion".to_owned(),
        source: PathBuf::from("input.mkv"),
        facts,
        target,
        tags: TagSet::new(),
        priority: 0,
        post: Vec::new(),
    }
}

fn audio_target(format: MediaFormat, codec: AudioCodec) -> TargetProfile {
    TargetProfile {
        format,
        video: None,
        audio_codec: codec,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    }
}

fn policy() -> QueuePolicy {
    QueuePolicy::new(
        2,
        RetryPolicy::new(
            Duration::from_secs(1),
            2,
            Duration::from_secs(60),
            3,
            0,
        ),
    )
}

fn digest_of(text: &str) -> String {
    sha256_of(text.as_bytes())
}

fn open_queue(dir: &TempDir) -> ConverterQueue {
    ConverterQueue::open_with(&dir.checkpoint(), policy()).expect("the queue opens")
}

// ---------------------------------------------------------------------------
// The format matrix
// ---------------------------------------------------------------------------

#[test]
fn format_ids_round_trip() {
    let formats = [
        MediaFormat::Mp4,
        MediaFormat::Mov,
        MediaFormat::Mkv,
        MediaFormat::Mp3,
        MediaFormat::Aac,
        MediaFormat::Flac,
        MediaFormat::Wav,
        MediaFormat::Alac,
        MediaFormat::Opus,
    ];
    for format in formats {
        assert_eq!(MediaFormat::from_id(format.id()), Some(format));
        // The path round trip goes through the file extension, which is not
        // always the identifier: the lossless codec in the MP4 container is
        // named by its container extension.
        assert_eq!(
            MediaFormat::from_path(&Path::new("x").with_extension(format.file_extension())),
            Some(format)
        );
    }
    assert_eq!(MediaFormat::from_id("mp4").unwrap().file_extension(), "mp4");
    assert_eq!(MediaFormat::Alac.file_extension(), "m4a");
    assert_eq!(MediaFormat::from_id(" MP4 ").unwrap(), MediaFormat::Mp4);
}

#[test]
fn format_extension_detection() {
    assert_eq!(MediaFormat::from_path(Path::new("movie.mp4")), Some(MediaFormat::Mp4));
    assert_eq!(MediaFormat::from_path(Path::new("movie.M4V")), Some(MediaFormat::Mp4));
    assert_eq!(MediaFormat::from_path(Path::new("movie.m4a")), Some(MediaFormat::Alac));
    assert_eq!(MediaFormat::from_path(Path::new("song.mp3")), Some(MediaFormat::Mp3));
    assert_eq!(MediaFormat::from_path(Path::new("stream.aac")), Some(MediaFormat::Aac));
    assert_eq!(MediaFormat::from_path(Path::new("stream.ADTS")), Some(MediaFormat::Aac));
    assert_eq!(MediaFormat::from_path(Path::new("album.flac")), Some(MediaFormat::Flac));
    assert_eq!(MediaFormat::from_path(Path::new("track.wav")), Some(MediaFormat::Wav));
    assert_eq!(MediaFormat::from_path(Path::new("clip.opus")), Some(MediaFormat::Opus));
    assert_eq!(MediaFormat::from_path(Path::new("movie.mkv")), Some(MediaFormat::Mkv));
    assert_eq!(MediaFormat::from_path(Path::new("movie.mov")), Some(MediaFormat::Mov));
    assert_eq!(MediaFormat::from_path(Path::new("movie.webm")), Some(MediaFormat::WebM));
    assert_eq!(MediaFormat::from_path(Path::new("noextension")), None);
    assert_eq!(MediaFormat::from_id("webm"), Some(MediaFormat::WebM));
}

#[test]
fn format_carries_tables() {
    assert!(MediaFormat::Mp4.carries_video());
    assert!(MediaFormat::Mov.carries_video());
    assert!(MediaFormat::Mkv.carries_video());
    for format in [
        MediaFormat::Mp3,
        MediaFormat::Aac,
        MediaFormat::Flac,
        MediaFormat::Wav,
        MediaFormat::Alac,
        MediaFormat::Opus,
    ] {
        assert!(!format.carries_video(), "{} carries no video", format.id());
        assert!(format.carries_audio(), "{} carries audio", format.id());
    }
    // The extraction targets each carry exactly their own codec.
    assert_eq!(MediaFormat::Mp3.audio_codecs(), &[AudioCodec::Mp3]);
    assert_eq!(MediaFormat::Aac.audio_codecs(), &[AudioCodec::Aac]);
    assert_eq!(MediaFormat::Flac.audio_codecs(), &[AudioCodec::Flac, AudioCodec::Pcm]);
    assert_eq!(MediaFormat::Wav.audio_codecs(), &[AudioCodec::Pcm]);
    assert_eq!(MediaFormat::Alac.audio_codecs(), &[AudioCodec::Alac]);
    assert_eq!(MediaFormat::Opus.audio_codecs(), &[AudioCodec::Opus]);
    // Matroska carries every audio codec and every modern video codec.
    for codec in [
        AudioCodec::Pcm,
        AudioCodec::Mp3,
        AudioCodec::Aac,
        AudioCodec::Flac,
        AudioCodec::Alac,
        AudioCodec::Opus,
    ] {
        assert!(MediaFormat::Mkv.audio_codecs().contains(&codec));
    }
    for codec in [
        VideoCodec::H264,
        VideoCodec::Hevc,
        VideoCodec::Av1,
        VideoCodec::Vp9,
        VideoCodec::Mpeg2,
    ] {
        assert!(MediaFormat::Mkv.video_codecs().contains(&codec));
    }
    // The MPEG-4 container does not carry VP9.
    assert!(!MediaFormat::Mp4.video_codecs().contains(&VideoCodec::Vp9));
    assert!(!MediaFormat::Mov.video_codecs().contains(&VideoCodec::Vp9));
    // The sound-only formats carry no video codec at all.
    assert!(MediaFormat::Mp3.video_codecs().is_empty());
}

#[test]
fn codec_ids_round_trip() {
    for codec in [
        AudioCodec::Pcm,
        AudioCodec::Mp3,
        AudioCodec::Aac,
        AudioCodec::Flac,
        AudioCodec::Alac,
        AudioCodec::Opus,
    ] {
        assert_eq!(AudioCodec::from_id(codec.id()), Some(codec));
    }
    for codec in [
        VideoCodec::H264,
        VideoCodec::Hevc,
        VideoCodec::Av1,
        VideoCodec::Vp9,
        VideoCodec::Mpeg2,
    ] {
        assert_eq!(VideoCodec::from_id(codec.id()), Some(codec));
    }
    assert_eq!(VideoCodec::from_id("h265"), Some(VideoCodec::Hevc));
    assert_eq!(VideoCodec::from_id("avc"), Some(VideoCodec::H264));
    assert_eq!(VideoCodec::from_id("h266"), None);
    assert_eq!(AudioCodec::from_id("vorbis"), None);
}

// ---------------------------------------------------------------------------
// The conversion plan
// ---------------------------------------------------------------------------

#[test]
fn plan_repack_keeps_every_codec() {
    let target = TargetProfile {
        format: MediaFormat::Mkv,
        video: Some(VideoTarget {
            codec: Some(VideoCodec::H264),
            bitrate_kbps: None,
            width: None,
            height: None,
        }),
        audio_codec: AudioCodec::Aac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_mp4(), &target).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Repack);
    let video = plan.video.expect("the target keeps video");
    assert_eq!(video.action, StreamAction::Copy);
    assert_eq!(video.source_codec, VideoCodec::H264);
    assert_eq!(video.target_codec, VideoCodec::H264);
    assert_eq!(video.width, 1920);
    assert_eq!(video.height, 1080);
    assert_eq!(plan.audio.len(), 1);
    assert_eq!(plan.audio[0].action, StreamAction::Copy);
    assert_eq!(plan.audio[0].sample_rate, 48000);
    assert_eq!(plan.audio[0].channels, 2);
}

#[test]
fn plan_extraction_drops_the_video() {
    let target = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Mp3,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: Some(320),
        sample_rate: Some(44100),
        channels: Some(2),
    };
    let plan = plan_conversion(&source_mp4(), &target).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Extract);
    assert!(plan.video.is_none());
    assert_eq!(plan.audio.len(), 1);
    assert_eq!(plan.audio[0].action, StreamAction::Transcode);
    assert_eq!(plan.audio[0].source_codec, AudioCodec::Aac);
    assert_eq!(plan.audio[0].target_codec, AudioCodec::Mp3);
    assert_eq!(plan.audio[0].bitrate_kbps, Some(320));
    assert_eq!(plan.audio[0].sample_rate, 44100);
    assert_eq!(plan.audio[0].channels, 2);
}

#[test]
fn plan_extraction_to_lossless_targets() {
    for (format, codec) in [
        (MediaFormat::Flac, AudioCodec::Flac),
        (MediaFormat::Wav, AudioCodec::Pcm),
        (MediaFormat::Opus, AudioCodec::Opus),
    ] {
        let target = TargetProfile {
            format,
            video: None,
            audio_codec: codec,
            audio_tracks: AudioSelection::All,
            audio_bitrate_kbps: None,
            sample_rate: None,
            channels: None,
        };
        let plan = plan_conversion(&source_mkv_vp9_opus(), &target).expect("the plan derives");
        assert_eq!(plan.kind, ConversionKind::Extract, "{format:?}");
        assert!(plan.video.is_none());
        // The Opus source extracts to Opus unchanged, and to the other two
        // codecs it transcodes.
        let expected = if codec == AudioCodec::Opus {
            StreamAction::Copy
        } else {
            StreamAction::Transcode
        };
        assert_eq!(plan.audio[0].action, expected, "{format:?}");
        assert_eq!(plan.audio[0].target_codec, codec);
        // The rates the caller does not state stay at the source's.
        assert_eq!(plan.audio[0].sample_rate, 48000);
        assert_eq!(plan.audio[0].channels, 2);
    }
}

#[test]
fn plan_transcode_changes_codecs() {
    let target = TargetProfile {
        format: MediaFormat::Mp4,
        video: Some(VideoTarget {
            codec: Some(VideoCodec::Hevc),
            bitrate_kbps: Some(4000),
            width: None,
            height: None,
        }),
        audio_codec: AudioCodec::Aac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_mkv_vp9_opus(), &target).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Transcode);
    let video = plan.video.expect("the target keeps video");
    assert_eq!(video.action, StreamAction::Transcode);
    assert_eq!(video.source_codec, VideoCodec::Vp9);
    assert_eq!(video.target_codec, VideoCodec::Hevc);
    assert_eq!(video.bitrate_kbps, Some(4000));
    assert_eq!(plan.audio[0].action, StreamAction::Transcode);
    assert_eq!(plan.audio[1].action, StreamAction::Transcode);
}

#[test]
fn plan_video_copy_requires_target_support() {
    // A video kept unchanged must be one the target format carries.
    let target = TargetProfile {
        format: MediaFormat::Mp4,
        video: Some(VideoTarget {
            codec: None,
            bitrate_kbps: None,
            width: None,
            height: None,
        }),
        audio_codec: AudioCodec::Aac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let error = plan_conversion(&source_mkv_vp9_opus(), &target)
        .expect_err("the MPEG-4 container cannot carry VP9 unchanged");
    assert!(error.contains("vp9"), "{error}");
    // Matroska carries it, and keeping the sound codec means every stream
    // copies: the same job repacks.
    let target = TargetProfile {
        format: MediaFormat::Mkv,
        audio_codec: AudioCodec::Opus,
        ..target.clone()
    };
    let plan = plan_conversion(&source_mkv_vp9_opus(), &target).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Repack);
}

#[test]
fn plan_audio_only_source() {
    // A waveform source into a sound-only target with a different codec is a
    // transcode; into the same codec it is a repack; and a video target over
    // a source with no video is refused.
    let mp3 = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Mp3,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_wav(), &mp3).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Transcode);
    assert_eq!(plan.audio[0].action, StreamAction::Transcode);

    let flac = TargetProfile {
        format: MediaFormat::Flac,
        video: None,
        audio_codec: AudioCodec::Pcm,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_wav(), &flac).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Repack);
    assert_eq!(plan.audio[0].action, StreamAction::Copy);

    let mp4 = TargetProfile::new(MediaFormat::Mp4, AudioCodec::Aac);
    let error = plan_conversion(&source_wav(), &mp4)
        .expect_err("the source carries no video for a video target");
    assert!(error.contains("no video"), "{error}");
}

#[test]
fn plan_target_must_carry_the_audio_codec() {
    let target = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Flac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let error = plan_conversion(&source_mp4(), &target)
        .expect_err("an MPEG-3 stream cannot carry FLAC");
    assert!(error.contains("flac"), "{error}");
    let target = TargetProfile {
        format: MediaFormat::Wav,
        video: None,
        audio_codec: AudioCodec::Opus,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    assert!(plan_conversion(&source_mp4(), &target).is_err());
}

#[test]
fn plan_audio_selection() {
    let target = TargetProfile {
        format: MediaFormat::Mkv,
        video: Some(VideoTarget {
            codec: None,
            bitrate_kbps: None,
            width: None,
            height: None,
        }),
        audio_codec: AudioCodec::Opus,
        audio_tracks: AudioSelection::Tracks(vec![1]),
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_mkv_vp9_opus(), &target).expect("the plan derives");
    assert_eq!(plan.audio.len(), 1);
    assert_eq!(plan.audio[0].track, 1);
    // A track the source does not carry is refused.
    let target = TargetProfile {
        audio_tracks: AudioSelection::Tracks(vec![7]),
        ..target.clone()
    };
    let error = plan_conversion(&source_mkv_vp9_opus(), &target)
        .expect_err("track 7 does not exist");
    assert!(error.contains("track 7"), "{error}");
    // An empty selection names no tracks.
    let target = TargetProfile {
        audio_tracks: AudioSelection::Tracks(vec![]),
        ..target.clone()
    };
    assert!(target.validate().is_err());
}

#[test]
fn plan_zero_values_are_invalid_not_ceilings() {
    let mut facts = source_mp4();
    facts.audio[0].sample_rate = 0;
    assert!(facts.validate().is_err());
    let mut facts = source_mp4();
    facts.video.as_mut().unwrap().width = 0;
    assert!(facts.validate().is_err());
    let target = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Mp3,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: Some(0),
        sample_rate: None,
        channels: None,
    };
    assert!(target.validate().is_err());
    let target = TargetProfile {
        sample_rate: Some(0),
        ..TargetProfile {
            format: MediaFormat::Mp3,
            video: None,
            audio_codec: AudioCodec::Mp3,
            audio_tracks: AudioSelection::All,
            audio_bitrate_kbps: None,
            sample_rate: None,
            channels: None,
        }
    };
    assert!(target.validate().is_err());
    // A rate above any small ceiling is still a rate: nothing is capped.
    let target = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Mp3,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: Some(1_000_000),
        sample_rate: Some(192_000),
        channels: Some(8),
    };
    let plan = plan_conversion(&source_mp4(), &target).expect("the plan derives");
    assert_eq!(plan.audio[0].bitrate_kbps, Some(1_000_000));
    assert_eq!(plan.audio[0].sample_rate, 192_000);
    assert_eq!(plan.audio[0].channels, 8);
}

#[test]
fn plan_source_facts_must_agree() {
    // A waveform format does not carry an Opus stream.
    let facts = SourceMedia::new(MediaFormat::Wav).with_audio(audio(0, AudioCodec::Opus));
    assert!(facts.validate().is_err());
    // An empty file carries nothing.
    assert!(SourceMedia::new(MediaFormat::Mp4).validate().is_err());
    // A duplicate track number is refused.
    let facts = SourceMedia::new(MediaFormat::Mkv)
        .with_audio(audio(0, AudioCodec::Opus))
        .with_audio(audio(0, AudioCodec::Flac));
    assert!(facts.validate().is_err());
}

#[test]
fn plan_extraction_into_a_video_container() {
    // An extraction can also land in a container that holds video: the
    // target simply keeps no video stream.
    let target = TargetProfile {
        format: MediaFormat::Mkv,
        video: None,
        audio_codec: AudioCodec::Flac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let plan = plan_conversion(&source_mp4(), &target).expect("the plan derives");
    assert_eq!(plan.kind, ConversionKind::Extract);
    assert!(plan.video.is_none());
    assert_eq!(plan.audio[0].target_codec, AudioCodec::Flac);
    assert_eq!(plan.audio[0].action, StreamAction::Transcode);
}

// ---------------------------------------------------------------------------
// Tag preservation and mapping
// ---------------------------------------------------------------------------

#[test]
fn tag_vocabularies() {
    assert!(MediaFormat::Aac.tag_vocabulary().is_empty());
    assert_eq!(MediaFormat::Wav.tag_vocabulary().len(), 7);
    assert!(!MediaFormat::Wav.tag_vocabulary().contains(&"composer"));
    assert_eq!(MediaFormat::Mp3.tag_vocabulary().len(), 11);
    assert!(MediaFormat::Mp3.tag_vocabulary().contains(&"album_artist"));
    assert_eq!(MediaFormat::Flac.tag_vocabulary(), MediaFormat::Mp3.tag_vocabulary());
}

#[test]
fn tag_preservation_carries_and_drops() {
    let mut tags = TagSet::new();
    for key in MediaFormat::Mp3.tag_vocabulary() {
        tags.insert(*key, format!("the {key}"));
    }
    assert!(tags.contains("title"));
    assert!(!tags.is_empty());
    assert_eq!(tags.len(), 11);
    assert_eq!(tags.as_map().len(), 11);
    let map = TagMap::new();
    // Into a format that holds every tag, every tag is carried.
    let plan = plan_tag_preservation(&tags, MediaFormat::Mkv, &map);
    assert_eq!(plan.carried.len(), 11);
    assert!(plan.dropped.is_empty());
    // Into the waveform container, the tags it does not hold are dropped.
    let plan = plan_tag_preservation(&tags, MediaFormat::Wav, &map);
    assert_eq!(plan.carried.len(), 7);
    assert_eq!(plan.dropped.len(), 4);
    let mut dropped_keys: Vec<&str> = plan.dropped.iter().map(|d| d.source_key.as_str()).collect();
    dropped_keys.sort();
    assert_eq!(
        dropped_keys,
        vec!["album_artist", "composer", "disc", "lyrics"]
    );
    for dropped in &plan.dropped {
        assert_eq!(dropped.reason, DropReason::NotSupported);
        assert_eq!(dropped.value, format!("the {}", dropped.source_key));
    }
    // Into the raw adaptive-stream format, every tag is dropped.
    let plan = plan_tag_preservation(&tags, MediaFormat::Aac, &map);
    assert!(plan.carried.is_empty());
    assert_eq!(plan.dropped.len(), 11);
}

#[test]
fn tag_alias_mapping() {
    let mut tags = TagSet::new();
    tags.insert("albumartist", "a band");
    tags.insert("title", "a song");
    let mut map = TagMap::new();
    map.alias("albumartist", "album_artist");
    let plan = plan_tag_preservation(&tags, MediaFormat::Mp3, &map);
    assert_eq!(plan.carried.len(), 2);
    let carried: Vec<&CarriedTag> = plan.carried.iter().collect();
    assert!(carried.iter().any(|tag| tag.source_key == "albumartist"
        && tag.target_key == "album_artist"
        && tag.value == "a band"));
    // An alias onto a name the target does not hold is reported dropped.
    let plan = plan_tag_preservation(&tags, MediaFormat::Wav, &map);
    assert_eq!(plan.carried.len(), 1);
    assert_eq!(plan.dropped.len(), 1);
    assert_eq!(plan.dropped[0].reason, DropReason::NotSupported);
}

#[test]
fn tag_alias_collision_first_wins() {
    let mut tags = TagSet::new();
    tags.insert("b_artist", "second");
    tags.insert("a_artist", "first");
    let mut map = TagMap::new();
    map.alias("a_artist", "artist");
    map.alias("b_artist", "artist");
    let plan = plan_tag_preservation(&tags, MediaFormat::Mp3, &map);
    assert_eq!(plan.carried.len(), 1);
    assert_eq!(plan.carried[0].source_key, "a_artist");
    assert_eq!(plan.carried[0].value, "first");
    assert_eq!(plan.dropped.len(), 1);
    assert_eq!(plan.dropped[0].source_key, "b_artist");
    assert_eq!(plan.dropped[0].reason, DropReason::AliasCollision);
    // An alias that names nothing is reported invalid.
    let mut map = TagMap::new();
    map.alias("title", "   ");
    let mut tags = TagSet::new();
    tags.insert("title", "a song");
    let plan = plan_tag_preservation(&tags, MediaFormat::Mp3, &map);
    assert!(plan.carried.is_empty());
    assert_eq!(plan.dropped[0].reason, DropReason::InvalidAlias);
}

// ---------------------------------------------------------------------------
// The retry schedule and the queue policy
// ---------------------------------------------------------------------------

#[test]
fn retry_delay_grows_and_caps() {
    let retry = RetryPolicy::new(
        Duration::from_secs(10),
        3,
        Duration::from_secs(100),
        5,
        0,
    );
    assert_eq!(retry.delay_after(1), Duration::from_secs(10));
    assert_eq!(retry.delay_after(2), Duration::from_secs(30));
    assert_eq!(retry.delay_after(3), Duration::from_secs(90));
    // The growth stops at the stated ceiling and stays there.
    assert_eq!(retry.delay_after(4), Duration::from_secs(100));
    assert_eq!(retry.delay_after(50), Duration::from_secs(100));
    assert!(retry.can_retry(4));
    assert!(!retry.can_retry(5));
}

#[test]
fn retry_jitter_is_bounded_and_deterministic() {
    let retry = RetryPolicy::new(
        Duration::from_secs(100),
        2,
        Duration::from_secs(3600),
        5,
        25,
    );
    let first = retry.jittered_delay("job-a", 2);
    let again = retry.jittered_delay("job-a", 2);
    assert_eq!(first, again, "the same job and attempt give the same delay");
    let delay = retry.delay_after(2);
    let floor = Duration::from_millis(delay.as_millis() as u64 * 75 / 100);
    assert!(first >= floor && first <= delay, "{first:?} not in {floor:?}..{delay:?}");
    // A zero jitter share leaves the delay untouched.
    let plain = RetryPolicy::new(
        Duration::from_secs(10),
        2,
        Duration::from_secs(60),
        5,
        0,
    );
    assert_eq!(plain.jittered_delay("job-a", 3), plain.delay_after(3));
}

#[test]
fn retry_validation() {
    let retry = RetryPolicy::new(Duration::from_secs(1), 0, Duration::from_secs(60), 3, 0);
    assert!(retry.validate().is_err());
    let retry = RetryPolicy::new(Duration::from_secs(1), 2, Duration::from_secs(60), 0, 0);
    assert!(retry.validate().is_err());
    let retry = RetryPolicy::new(Duration::from_secs(1), 2, Duration::from_secs(60), 3, 101);
    assert!(retry.validate().is_err());
    let retry = RetryPolicy::new(Duration::from_secs(1), 1, Duration::from_secs(60), 1, 100);
    assert!(retry.validate().is_ok());
}

#[test]
fn retry_has_no_ceiling() {
    // A large attempt budget and a large delay ceiling are honoured, not
    // capped: the module states no limit of its own.
    let retry = RetryPolicy::new(
        Duration::from_secs(1),
        2,
        Duration::from_secs(86_400 * 365),
        10_000,
        0,
    );
    retry.validate().expect("the schedule is valid");
    assert!(retry.can_retry(9_999));
    assert!(!retry.can_retry(10_000));
    assert_eq!(
        retry.delay_after(10_000),
        Duration::from_secs(86_400 * 365)
    );
}

#[test]
fn concurrency_has_no_ceiling() {
    let policy = QueuePolicy::new(
        1_000_000,
        RetryPolicy::new(Duration::from_secs(1), 2, Duration::from_secs(60), 3, 0),
    );
    policy.validate().expect("the policy is valid");
    assert_eq!(policy.concurrency, 1_000_000);
    let zero = QueuePolicy::new(0, policy.retry.clone());
    assert!(zero.validate().is_err());
}

// ---------------------------------------------------------------------------
// The queue lifecycle
// ---------------------------------------------------------------------------

#[test]
fn enqueue_validates_and_computes_the_plan() {
    let dir = TempDir::new("enqueue");
    let mut queue = open_queue(&dir);
    // An empty name is refused.
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.title = "   ".to_owned();
    assert!(queue.enqueue(&req).is_err());
    // An empty source path is refused.
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.source = PathBuf::new();
    assert!(queue.enqueue(&req).is_err());
    // A target the matrix does not carry is refused.
    let bad = TargetProfile {
        format: MediaFormat::Mp3,
        video: None,
        audio_codec: AudioCodec::Flac,
        audio_tracks: AudioSelection::All,
        audio_bitrate_kbps: None,
        sample_rate: None,
        channels: None,
    };
    let error = queue
        .enqueue(&request(source_mp4(), bad))
        .expect_err("the matrix refuses the target");
    assert!(error.contains("flac"), "{error}");
    // A valid request is admitted with its derived plan.
    let job = queue
        .enqueue(&request(source_mp4(), TargetProfile::new(MediaFormat::Mkv, AudioCodec::Aac)))
        .expect("the job is admitted");
    assert_eq!(job.plan.kind, ConversionKind::Repack);
    assert_eq!(job.phase, JobPhase::Queued);
    assert_eq!(job.attempts, 0);
    assert!(!job.id.is_empty());
}

#[test]
fn the_default_entries_carry_a_replaceable_policy() {
    let dir = TempDir::new("default-open");
    // The plain open carries the default policy, which is a starting point,
    // not a ceiling.
    let mut queue = ConverterQueue::open(&dir.checkpoint()).expect("the queue opens");
    assert_eq!(queue.path(), dir.checkpoint().as_path());
    assert!(queue.policy().concurrency >= 1);
    // The consumer replaces it.
    queue
        .set_policy(QueuePolicy::new(
            4,
            RetryPolicy::new(Duration::from_secs(5), 2, Duration::from_secs(120), 7, 10),
        ))
        .expect("the policy is accepted");
    assert_eq!(queue.policy().concurrency, 4);
    assert_eq!(queue.policy().retry.max_attempts, 7);
    // A replacement is validated, not capped.
    let bad = QueuePolicy::new(0, queue.policy().retry.clone());
    assert!(queue.set_policy(bad).is_err());
    // The plain reset open does the same, with nothing to quarantine.
    let (queue, note) = ConverterQueue::open_or_reset(&dir.checkpoint()).expect("the queue opens");
    assert!(note.is_none());
    assert!(queue.jobs().is_empty());
}

#[test]
fn enqueue_writes_a_checkpoint() {
    let dir = TempDir::new("checkpoint-write");
    let mut queue = open_queue(&dir);
    queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job is admitted");
    let text = fs::read_to_string(dir.checkpoint()).expect("the checkpoint exists");
    let document: Value = serde_json::from_str(&text).expect("the checkpoint parses");
    assert_eq!(document["format"].as_str(), Some(CHECKPOINT_FORMAT));
    assert_eq!(document["jobs"].as_array().map(Vec::len), Some(1));
    // No identity field: nothing ties the record to a user, host or author.
    for forbidden in ["user", "host", "machine", "author", "created_by"] {
        assert!(
            document.get(forbidden).is_none(),
            "the checkpoint carries a {forbidden} field"
        );
    }
    // The temporary file is gone: the write landed.
    let leftovers: Vec<PathBuf> = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().contains(".tmp-"))
                .unwrap_or(false)
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn dispatch_order_is_priority_then_age() {
    let dir = TempDir::new("dispatch-order");
    let mut queue = open_queue(&dir);
    let first = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the first job");
    let second = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the second job");
    // The older job is offered first at equal priority.
    match queue.next(fixed_time(1000)) {
        media_batch_converter::Dispatch::Ready { job } => assert_eq!(job.id, first.id),
        other => panic!("expected a ready job, got {other:?}"),
    }
    // The higher priority job is offered first once stated.
    queue
        .set_priority(&second.id, 5)
        .expect("the priority is set");
    match queue.next(fixed_time(1000)) {
        media_batch_converter::Dispatch::Ready { job } => assert_eq!(job.id, second.id),
        other => panic!("expected a ready job, got {other:?}"),
    }
    // A paused queue offers nothing.
    queue.pause().expect("the queue pauses");
    assert!(matches!(queue.next(fixed_time(1000)), media_batch_converter::Dispatch::Paused));
    queue.resume().expect("the queue resumes");
    // An empty queue is idle.
    let dir = TempDir::new("dispatch-idle");
    let queue = open_queue(&dir);
    assert!(matches!(queue.next(fixed_time(1000)), media_batch_converter::Dispatch::Idle));
}

#[test]
fn start_counts_an_attempt_and_enforces_concurrency() {
    let dir = TempDir::new("concurrency");
    let mut queue = open_queue(&dir);
    let first = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the first job");
    let second = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the second job");
    // The policy admits two jobs at once.
    queue.start(&first.id, fixed_time(1000)).expect("the first starts");
    queue.start(&second.id, fixed_time(1001)).expect("the second starts");
    let error = queue
        .enqueue(&request(source_wav(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .and_then(|third| queue.start(&third.id, fixed_time(1002)).map(|_| third))
        .expect_err("the concurrency limit is full");
    assert!(error.contains("concurrency"), "{error}");
    assert_eq!(queue.job(&first.id).unwrap().attempts, 1);
    assert_eq!(queue.job(&first.id).unwrap().phase, JobPhase::Running);
    // A job that is not running cannot start again.
    assert!(queue.start(&first.id, fixed_time(1003)).is_err());
}

#[test]
fn start_refuses_while_paused() {
    let dir = TempDir::new("paused-start");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.pause().expect("the queue pauses");
    let error = queue
        .start(&job.id, fixed_time(1000))
        .expect_err("a paused queue starts nothing");
    assert!(error.contains("paused"), "{error}");
    queue.resume().expect("the queue resumes");
    queue.start(&job.id, fixed_time(1001)).expect("the job starts");
}

#[test]
fn complete_records_the_output() {
    let dir = TempDir::new("complete");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("output.mp3");
    fs::write(&output, b"encoded sound").expect("the output writes");
    let report = CompletionReport {
        output_path: output.clone(),
        size_bytes: 13,
        sha256: digest_of("encoded sound"),
    };
    // A malformed digest is refused.
    let mut bad = report.clone();
    bad.sha256 = "not-a-digest".to_owned();
    assert!(queue.complete(&job.id, &bad, fixed_time(1001)).is_err());
    let outcome = queue.complete(&job.id, &report, fixed_time(1002)).expect("the job completes");
    assert_eq!(outcome.phase, JobPhase::Done);
    assert!(outcome.checksum.is_none(), "the job carries no checksum action");
    let job = queue.job(&job.id).unwrap();
    assert_eq!(job.phase, JobPhase::Done);
    assert_eq!(job.progress, 1.0);
    let recorded = job.output.as_ref().expect("the output is recorded");
    assert_eq!(recorded.path, output);
    assert_eq!(recorded.size_bytes, 13);
    assert_eq!(recorded.sha256, digest_of("encoded sound"));
    assert_eq!(queue.telemetry().done, 1);
    assert_eq!(queue.telemetry().output_bytes, 13);
    // A job that is not running cannot complete.
    let id = job.id.clone();
    assert!(queue.complete(&id, &report, fixed_time(1003)).is_err());
}

#[test]
fn fail_reschedules_then_exhausts() {
    let dir = TempDir::new("fail-retry");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    // The retry schedule allows three attempts with a one second base delay.
    let now = fixed_time(1000);
    queue.start(&job.id, now).expect("the first attempt starts");
    for attempt in 1..=2 {
        let phase = queue
            .fail(&job.id, "the encoder failed", false, now + Duration::from_secs(5))
            .expect("the failure is recorded");
        assert_eq!(phase, JobPhase::Waiting, "attempt {attempt}");
        // The deadline is the failure time plus the backoff delay, which
        // doubles per further failure.
        let deadline = queue.job(&job.id).unwrap().retry_after_ms.unwrap();
        let expected = 1_005_000 + 1_000 * (1u64 << (attempt as u32 - 1));
        assert_eq!(deadline, expected, "the retry deadline after attempt {attempt}");
        // The job cannot start before its deadline.
        assert!(queue.start(&job.id, now).is_err(), "too early after attempt {attempt}");
        // At the deadline the retry starts and counts its attempt.
        queue
            .start(&job.id, UNIX_EPOCH + Duration::from_millis(deadline))
            .expect("the retry starts");
        assert_eq!(queue.job(&job.id).unwrap().attempts, attempt + 1);
    }
    // The third attempt exhausts the budget: the failure is terminal.
    let phase = queue
        .fail(&job.id, "the encoder failed", false, now + Duration::from_secs(5))
        .expect("the failure is recorded");
    assert_eq!(phase, JobPhase::Failed);
    assert_eq!(queue.job(&job.id).unwrap().attempts, 3);
    // The budget is spent: a further start is refused.
    assert!(queue.start(&job.id, fixed_time(2000)).is_err());
}

#[test]
fn fail_permanent_ends_the_job() {
    let dir = TempDir::new("fail-permanent");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let phase = queue
        .fail(&job.id, "the source is unreadable", true, fixed_time(1001))
        .expect("the failure is recorded");
    assert_eq!(phase, JobPhase::Failed);
    let job = queue.job(&job.id).unwrap();
    assert_eq!(job.last_error, "the source is unreadable");
    assert_eq!(queue.telemetry().failed, 1);
}

#[test]
fn progress_is_clamped() {
    let dir = TempDir::new("progress");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    queue.progress(&job.id, 1.5).expect("the progress records");
    assert_eq!(queue.job(&job.id).unwrap().progress, 1.0);
    queue.progress(&job.id, -0.5).expect("the progress records");
    assert_eq!(queue.job(&job.id).unwrap().progress, 0.0);
}

#[test]
fn hold_and_release() {
    let dir = TempDir::new("hold");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.hold(&job.id).expect("the job is held");
    assert_eq!(queue.job(&job.id).unwrap().phase, JobPhase::Held);
    // Dispatch skips a held job.
    assert!(matches!(queue.next(fixed_time(1000)), media_batch_converter::Dispatch::Idle));
    assert!(queue.start(&job.id, fixed_time(1000)).is_err());
    // A held job cannot be held twice, and a queued job cannot be released.
    assert!(queue.hold(&job.id).is_err());
    queue.release(&job.id).expect("the job is released");
    assert_eq!(queue.job(&job.id).unwrap().phase, JobPhase::Queued);
    assert!(queue.release(&job.id).is_err());
    assert!(matches!(
        queue.next(fixed_time(1000)),
        media_batch_converter::Dispatch::Ready { .. }
    ));
}

#[test]
fn remove_and_clear_finished() {
    let dir = TempDir::new("remove");
    let mut queue = open_queue(&dir);
    let kept = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the kept job");
    let removed = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the removed job");
    queue.start(&kept.id, fixed_time(1000)).expect("the kept job starts");
    // A running job cannot be removed.
    assert!(queue.remove(&kept.id).is_err());
    queue
        .fail(&kept.id, "gone", true, fixed_time(1001))
        .expect("the kept job fails");
    queue.remove(&removed.id).expect("the finished job is removed");
    assert!(queue.job(&removed.id).is_none());
    let cleared = queue.clear_finished().expect("the finished jobs clear");
    assert_eq!(cleared, 1);
    assert!(queue.job(&kept.id).is_none());
    assert_eq!(queue.telemetry().done + queue.telemetry().failed, 0);
}

#[test]
fn dispatch_reports_waiting_until_the_deadline_passes() {
    let dir = TempDir::new("dispatch-waiting");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    queue
        .fail(&job.id, "transient", false, fixed_time(1001))
        .expect("the failure is recorded");
    let deadline = queue.job(&job.id).unwrap().retry_after_ms.unwrap();
    // Before the deadline, dispatch reports the instant the job becomes due.
    match queue.next(UNIX_EPOCH + Duration::from_millis(deadline - 1)) {
        media_batch_converter::Dispatch::Waiting { at } => {
            assert_eq!(at, UNIX_EPOCH + Duration::from_millis(deadline));
        }
        other => panic!("expected a waiting dispatch, got {other:?}"),
    }
    // At the deadline the job is offered.
    assert!(matches!(
        queue.next(UNIX_EPOCH + Duration::from_millis(deadline)),
        media_batch_converter::Dispatch::Ready { .. }
    ));
    // The earliest deadline is reported for the queue.
    assert_eq!(
        queue.next_retry(),
        Some(UNIX_EPOCH + Duration::from_millis(deadline))
    );
}

// ---------------------------------------------------------------------------
// The crash-safe checkpoint and the recovery it enables
// ---------------------------------------------------------------------------

#[test]
fn restart_reschedules_interrupted_work() {
    let dir = TempDir::new("recover");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    queue.progress(&job.id, 0.4).expect("the progress records");
    drop(queue);
    // The restart finds the job running and reschedules it through the
    // retry machinery, keeping the attempts it spent and the progress it
    // recorded.
    let reopened = open_queue(&dir);
    let job = reopened.job(&job.id).expect("the job survives the restart");
    assert_eq!(job.phase, JobPhase::Waiting);
    assert_eq!(job.attempts, 1);
    assert!(job.retry_after_ms.is_some());
    assert_eq!(job.last_error, "interrupted by the restart");
    assert_eq!(job.progress, 0.4);
    // The rescheduled job is offered once its deadline passes.
    let deadline = job.retry_after_ms.unwrap();
    assert!(matches!(
        reopened.next(UNIX_EPOCH + Duration::from_millis(deadline)),
        media_batch_converter::Dispatch::Ready { .. }
    ));
}

#[test]
fn restart_exhausts_an_interrupted_budget() {
    let dir = TempDir::new("recover-exhaust");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    let now = fixed_time(1000);
    queue.start(&job.id, now).expect("the first attempt starts");
    queue
        .fail(&job.id, "failed", false, now + Duration::from_secs(5))
        .expect("the failure is recorded");
    let deadline = queue.job(&job.id).unwrap().retry_after_ms.unwrap();
    queue
        .start(&job.id, UNIX_EPOCH + Duration::from_millis(deadline))
        .expect("the retry starts");
    queue
        .fail(&job.id, "failed again", false, now + Duration::from_secs(5))
        .expect("the failure is recorded");
    let deadline = queue.job(&job.id).unwrap().retry_after_ms.unwrap();
    queue
        .start(&job.id, UNIX_EPOCH + Duration::from_millis(deadline))
        .expect("the second retry starts");
    assert_eq!(queue.job(&job.id).unwrap().attempts, 3);
    drop(queue);
    // The restart finds the job running with its budget spent: the failure
    // becomes terminal instead of being rescheduled.
    let reopened = open_queue(&dir);
    let job = reopened.job(&job.id).expect("the job survives the restart");
    assert_eq!(job.phase, JobPhase::Failed);
    assert_eq!(job.attempts, 3);
    assert_eq!(reopened.telemetry().failed, 1);
}

#[test]
fn a_corrupt_checkpoint_is_quarantined() {
    let dir = TempDir::new("quarantine");
    fs::write(dir.checkpoint(), "{ not json").expect("the corrupt checkpoint writes");
    // A plain open refuses the checkpoint it cannot read.
    let error = ConverterQueue::open_with(&dir.checkpoint(), policy())
        .expect_err("the checkpoint cannot be read");
    assert!(error.contains("recover"), "{error}");
    // The reset open quarantines it and starts fresh.
    let (queue, note) = ConverterQueue::open_or_reset_with(&dir.checkpoint(), policy())
        .expect("the queue opens fresh");
    let note = note.expect("the quarantine is reported");
    assert!(note.contains("quarantined"), "{note}");
    assert!(queue.jobs().is_empty());
    let telemetry = queue.telemetry();
    assert_eq!(telemetry.queued + telemetry.done + telemetry.failed, 0);
    // The corrupt file survives under its quarantine name, unread by the
    // fresh queue.
    let quarantined: Vec<PathBuf> = fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().contains(".corrupt-"))
                .unwrap_or(false)
        })
        .collect();
    assert_eq!(quarantined.len(), 1, "{quarantined:?}");
    assert_eq!(fs::read_to_string(&quarantined[0]).unwrap(), "{ not json");
}

#[test]
fn an_unknown_marker_is_refused() {
    let dir = TempDir::new("unknown-marker");
    let document = json!({
        "format": "disc-some-other-marker",
        "paused": false,
        "next_id": 0,
        "jobs": [],
    });
    fs::write(dir.checkpoint(), document.to_string()).expect("the checkpoint writes");
    let error = ConverterQueue::open_with(&dir.checkpoint(), policy())
        .expect_err("the marker is refused");
    assert!(error.contains("unrecognized format marker"), "{error}");
}

#[test]
fn unknown_extra_fields_are_ignored() {
    let dir = TempDir::new("extra-fields");
    let mut queue = open_queue(&dir);
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    drop(queue);
    // Fields the module does not write are tolerated, including fields that
    // look like identity: the reader takes what it knows and skips the rest.
    let text = fs::read_to_string(dir.checkpoint()).expect("the checkpoint reads");
    let mut document: Value = serde_json::from_str(&text).expect("the checkpoint parses");
    document["author"] = json!("someone");
    document["host"] = json!("a machine");
    document["jobs"][0]["note"] = json!("an extra field");
    document["jobs"][0]["progress_percent"] = json!(42);
    fs::write(dir.checkpoint(), document.to_string()).expect("the edited checkpoint writes");
    let reopened = open_queue(&dir);
    let job = reopened.job(&job.id).expect("the job survives");
    assert_eq!(job.phase, JobPhase::Queued);
    assert_eq!(job.title, "a conversion");
}

#[test]
fn checkpoint_round_trip_preserves_state() {
    let dir = TempDir::new("round-trip");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.priority = 3;
    req.post = vec![PostAction::Notify];
    req.tags.insert("title", "a song");
    let first = queue.enqueue(&req).expect("the first job");
    let second = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Flac, AudioCodec::Flac)))
        .expect("the second job");
    queue
        .set_global_actions(vec![PostAction::VerifyChecksum])
        .expect("the global actions set");
    queue.start(&first.id, fixed_time(1000)).expect("the first starts");
    let output = dir.file("first.mp3");
    fs::write(&output, b"first output").expect("the output writes");
    queue
        .complete(
            &first.id,
            &CompletionReport {
                output_path: output.clone(),
                size_bytes: 12,
                sha256: digest_of("first output"),
            },
            fixed_time(1001),
        )
        .expect("the first completes");
    queue.start(&second.id, fixed_time(1002)).expect("the second starts");
    queue.pause().expect("the queue pauses");
    drop(queue);
    let mut reopened = open_queue(&dir);
    // Both jobs survive with their state: the finished one keeps its output
    // and its tags, the interrupted one is rescheduled through recovery.
    assert_eq!(reopened.jobs().len(), 2);
    let first = reopened.job(&first.id).expect("the first job");
    assert_eq!(first.phase, JobPhase::Done);
    assert_eq!(first.priority, 3);
    assert_eq!(first.tags.get("title"), Some("a song"));
    assert_eq!(first.post, vec![PostAction::Notify]);
    let recorded = first.output.as_ref().expect("the output is recorded");
    assert_eq!(recorded.path, output);
    assert_eq!(recorded.size_bytes, 12);
    assert_eq!(recorded.sha256, digest_of("first output"));
    let second = reopened.job(&second.id).expect("the second job");
    assert_eq!(second.phase, JobPhase::Waiting);
    assert_eq!(second.attempts, 1);
    assert_eq!(second.last_error, "interrupted by the restart");
    // The pause flag, the global actions and the pending job action all
    // survive the restart.
    assert!(reopened.paused());
    assert_eq!(reopened.global_actions(), &[PostAction::VerifyChecksum]);
    let pending = reopened.pending_actions();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].job.as_deref(), Some(first.id.as_str()));
    assert_eq!(pending[0].action, PostAction::Notify);
    // The surviving pending action is carried out after the restart.
    let delivered = reopened.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 1);
    match &delivered[0].report {
        ActionReport::Notification { title, detail } => {
            assert_eq!(title, "a conversion");
            assert!(detail.contains("converted to"), "{detail}");
        }
        other => panic!("expected a notification, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The post-queue actions
// ---------------------------------------------------------------------------

#[test]
fn per_job_actions_fire_in_order_on_terminal() {
    let dir = TempDir::new("job-actions");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![
        PostAction::None,
        PostAction::Notify,
        PostAction::PowerHook(PowerAction::Suspend),
    ];
    let job = queue.enqueue(&req).expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    // While the job runs, nothing is due.
    assert!(queue.pending_actions().is_empty());
    let output = dir.file("out.mp3");
    fs::write(&output, b"x").expect("the output writes");
    queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output,
                size_bytes: 1,
                sha256: digest_of("x"),
            },
            fixed_time(1001),
        )
        .expect("the job completes");
    // The actions become due in the order the job states them; the none
    // action is skipped.
    let pending = queue.pending_actions();
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].action, PostAction::Notify);
    assert_eq!(pending[1].action, PostAction::PowerHook(PowerAction::Suspend));
    assert!(pending
        .iter()
        .all(|pending| pending.job.as_deref() == Some(job.id.as_str())));
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 2);
    match &delivered[0].report {
        ActionReport::Notification { title, detail } => {
            assert_eq!(title, "a conversion");
            assert!(detail.contains("converted to"), "{detail}");
        }
        other => panic!("expected a notification, got {other:?}"),
    }
    assert!(matches!(
        &delivered[1].report,
        ActionReport::Power(PowerAction::Suspend)
    ));
    // The drain is carried: nothing is delivered twice.
    assert!(queue.pending_actions().is_empty());
    assert!(queue.take_actions().expect("the drain is empty").is_empty());
}

#[test]
fn global_actions_fire_once_when_drained() {
    let dir = TempDir::new("global-actions");
    let mut queue = open_queue(&dir);
    queue
        .set_global_actions(vec![PostAction::None, PostAction::Notify])
        .expect("the actions set");
    let job = queue
        .enqueue(&request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the job");
    // Not every job is terminal yet: no global action is due.
    assert!(queue.pending_actions().is_empty());
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("out.mp3");
    fs::write(&output, b"y").expect("the output writes");
    queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output,
                size_bytes: 1,
                sha256: digest_of("y"),
            },
            fixed_time(1001),
        )
        .expect("the job completes");
    // The queue is drained: the global action becomes due once.
    let pending = queue.pending_actions();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].job, None);
    assert_eq!(pending[0].action, PostAction::Notify);
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 1);
    match &delivered[0].report {
        ActionReport::Notification { title, detail } => {
            assert_eq!(title, "conversion queue");
            assert!(detail.contains("1 jobs completed"), "{detail}");
        }
        other => panic!("expected a notification, got {other:?}"),
    }
    // Once taken, the global actions never fire again, not even when a
    // later job finishes.
    assert!(queue.take_actions().expect("the drain is empty").is_empty());
    let second = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Flac, AudioCodec::Flac)))
        .expect("the second job");
    queue.start(&second.id, fixed_time(1002)).expect("the second starts");
    let output = dir.file("second.flac");
    fs::write(&output, b"z").expect("the output writes");
    queue
        .complete(
            &second.id,
            &CompletionReport {
                output_path: output,
                size_bytes: 1,
                sha256: digest_of("z"),
            },
            fixed_time(1003),
        )
        .expect("the second completes");
    assert!(queue.pending_actions().is_empty());
}

#[test]
fn checksum_action_verifies_the_output_file() {
    let dir = TempDir::new("checksum-action");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![PostAction::VerifyChecksum];
    let job = queue.enqueue(&req).expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("out.mp3");
    fs::write(&output, b"encoded").expect("the output writes");
    // The completion verifies the file it was given: a matching digest
    // completes the job with a matching report.
    let outcome = queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output.clone(),
                size_bytes: 7,
                sha256: digest_of("encoded"),
            },
            fixed_time(1001),
        )
        .expect("the job completes");
    assert_eq!(outcome.phase, JobPhase::Done);
    let report = outcome.checksum.expect("the verification ran");
    assert!(report.matched);
    assert_eq!(report.expected, digest_of("encoded"));
    assert_eq!(
        report.actual.as_deref(),
        Some(digest_of("encoded").as_str()),
        "the module's own checksum agrees"
    );
    assert_eq!(file_checksum(&output).unwrap(), digest_of("encoded"));
    // The job-level action reports the same verification.
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 1);
    assert_eq!(delivered[0].job.as_deref(), Some(job.id.as_str()));
    match &delivered[0].report {
        ActionReport::Checksum(report) => assert!(report.matched),
        other => panic!("expected a checksum report, got {other:?}"),
    }
}

#[test]
fn checksum_mismatch_sends_the_job_to_its_retry_path() {
    let dir = TempDir::new("checksum-mismatch");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![PostAction::VerifyChecksum];
    let job = queue.enqueue(&req).expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("out.mp3");
    fs::write(&output, b"encoded").expect("the output writes");
    // The recorded digest does not belong to the file: the job goes back
    // through the retry machinery with the mismatch recorded.
    let outcome = queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output.clone(),
                size_bytes: 7,
                sha256: digest_of("something else"),
            },
            fixed_time(1001),
        )
        .expect("the completion is reported");
    assert_eq!(outcome.phase, JobPhase::Waiting);
    let report = outcome.checksum.expect("the verification ran");
    assert!(!report.matched);
    assert_eq!(report.expected, digest_of("something else"));
    assert_eq!(report.actual.as_deref(), Some(digest_of("encoded").as_str()));
    let job = queue.job(&job.id).expect("the job");
    assert_eq!(job.phase, JobPhase::Waiting);
    assert!(job.retry_after_ms.is_some());
    assert!(job.output.is_some(), "the mismatched output is still recorded");
    assert!(
        job.last_error.contains("checksum does not match"),
        "{}",
        job.last_error
    );
    assert!(
        job.last_error.contains(&digest_of("something else")),
        "{}",
        job.last_error
    );
    assert!(
        job.last_error.contains(&digest_of("encoded")),
        "{}",
        job.last_error
    );
    // The action is due again once the job reaches a terminal phase.
    assert!(queue.pending_actions().is_empty());
    let (deadline, id) = {
        let job = queue.job(&job.id).expect("the job");
        (job.retry_after_ms.expect("the deadline"), job.id.clone())
    };
    queue
        .start(&id, UNIX_EPOCH + Duration::from_millis(deadline))
        .expect("the retry starts");
    assert!(file_checksum(&output).is_ok());
}

#[test]
fn verify_reports_a_missing_output_as_unmatched() {
    let dir = TempDir::new("checksum-missing");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![PostAction::VerifyChecksum];
    let job = queue.enqueue(&req).expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("gone.mp3");
    fs::write(&output, b"data").expect("the output writes");
    queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output.clone(),
                size_bytes: 4,
                sha256: digest_of("data"),
            },
            fixed_time(1001),
        )
        .expect("the job completes");
    // The output disappears before the action is carried out.
    fs::remove_file(&output).expect("the output is removed");
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 1);
    match &delivered[0].report {
        ActionReport::Checksum(report) => {
            assert!(!report.matched);
            assert_eq!(report.actual, None, "a missing file reads no digest");
            assert_eq!(report.expected, digest_of("data"));
        }
        other => panic!("expected a checksum report, got {other:?}"),
    }
}

#[test]
fn global_verify_reports_every_finished_output() {
    let dir = TempDir::new("global-verify");
    let mut queue = open_queue(&dir);
    queue
        .set_global_actions(vec![PostAction::VerifyChecksum])
        .expect("the action set");
    let mut first_req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    first_req.title = "the first".to_owned();
    let first = queue.enqueue(&first_req).expect("the first job");
    let second = queue
        .enqueue(&request(source_mkv_vp9_opus(), audio_target(MediaFormat::Flac, AudioCodec::Flac)))
        .expect("the second job");
    let third = queue
        .enqueue(&request(source_wav(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3)))
        .expect("the third job");
    let first_output = dir.file("first.mp3");
    fs::write(&first_output, b"first").expect("the output writes");
    queue.start(&first.id, fixed_time(1000)).expect("the first starts");
    queue
        .complete(
            &first.id,
            &CompletionReport {
                output_path: first_output.clone(),
                size_bytes: 5,
                sha256: digest_of("first"),
            },
            fixed_time(1001),
        )
        .expect("the first completes");
    let second_output = dir.file("second.flac");
    fs::write(&second_output, b"second").expect("the output writes");
    queue.start(&second.id, fixed_time(1002)).expect("the second starts");
    queue
        .complete(
            &second.id,
            &CompletionReport {
                output_path: second_output.clone(),
                size_bytes: 6,
                sha256: digest_of("second"),
            },
            fixed_time(1003),
        )
        .expect("the second completes");
    queue.start(&third.id, fixed_time(1004)).expect("the third starts");
    queue
        .fail(&third.id, "unreadable", true, fixed_time(1005))
        .expect("the third fails");
    // Every job is terminal: the global verification is due. It reports one
    // result per finished output, and nothing for the failed job.
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 2);
    for (delivered, expected) in delivered.iter().zip([
        (first.id.clone(), first_output.clone(), "first"),
        (second.id.clone(), second_output.clone(), "second"),
    ]) {
        assert_eq!(delivered.job.as_deref(), Some(expected.0.as_str()));
        match &delivered.report {
            ActionReport::Checksum(report) => {
                assert!(report.matched);
                assert_eq!(report.expected, digest_of(expected.2));
                assert_eq!(file_checksum(&expected.1).unwrap(), digest_of(expected.2));
            }
            other => panic!("expected a checksum report, got {other:?}"),
        }
    }
}

#[test]
fn open_folder_reports_output_directories() {
    let dir = TempDir::new("open-folder");
    let mut queue = open_queue(&dir);
    let mut req = request(source_mp4(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![PostAction::OpenFolder];
    let job = queue.enqueue(&req).expect("the job");
    queue.start(&job.id, fixed_time(1000)).expect("the job starts");
    let output = dir.file("out.mp3");
    fs::write(&output, b"data").expect("the output writes");
    queue
        .complete(
            &job.id,
            &CompletionReport {
                output_path: output.clone(),
                size_bytes: 4,
                sha256: digest_of("data"),
            },
            fixed_time(1001),
        )
        .expect("the job completes");
    let delivered = queue.take_actions().expect("the actions drain");
    assert_eq!(delivered.len(), 1);
    match &delivered[0].report {
        ActionReport::Folder { path } => assert_eq!(path, dir.path()),
        other => panic!("expected a folder, got {other:?}"),
    }
    // A finished job with no output reports no folder rather than naming one
    // it did not find.
    let mut req = request(source_mkv_vp9_opus(), audio_target(MediaFormat::Mp3, AudioCodec::Mp3));
    req.post = vec![PostAction::OpenFolder];
    let silent = queue.enqueue(&req).expect("the second job");
    queue.start(&silent.id, fixed_time(1002)).expect("the second starts");
    queue
        .fail(&silent.id, "no output written", true, fixed_time(1003))
        .expect("the second fails");
    let delivered = queue.take_actions().expect("the actions drain");
    assert!(
        delivered.is_empty(),
        "a failed job with no output reports nothing: {delivered:?}"
    );
}

// ---------------------------------------------------------------------------
// The A/B compare preview planner
// ---------------------------------------------------------------------------

fn ab_request() -> AbPlanRequest {
    AbPlanRequest {
        source_duration_ms: 10_000,
        target_duration_ms: 10_000,
        offset_ms: 0,
        window_ms: 2_000,
        stride_ms: 2_000,
        source_frame_rate: 30.0,
        target_frame_rate: 30.0,
        source_sample_rate: 48_000,
        target_sample_rate: 48_000,
    }
}

fn clip(luma_level: u8, samples: Vec<f64>, bitrate_bps: u64) -> AbClip {
    AbClip {
        bitrate_bps,
        width: 8,
        height: 8,
        luma: vec![luma_level; 64],
        samples,
        channels: 2,
        sample_rate: 48_000,
    }
}

fn tone(amplitude: f64, frames: usize) -> Vec<f64> {
    // A two-channel one-kilohertz tone at the stated amplitude, at the
    // forty-eight kilohertz rate the clips are measured at.
    let mut samples = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let value = (frame as f64 * 2.0 * PI * 1000.0 / 48_000.0).sin() * amplitude;
        samples.push(value);
        samples.push(value);
    }
    samples
}

const PI: f64 = std::f64::consts::PI;

#[test]
fn ab_windows_align_at_zero_offset() {
    let plan = plan_ab_windows(&ab_request()).expect("the plan is planned");
    assert_eq!(plan.windows.len(), 5);
    assert_eq!(plan.covered_ms, 10_000);
    assert_eq!(plan.source_ms, 10_000);
    assert_eq!(plan.target_ms, 10_000);
    for (index, window) in plan.windows.iter().enumerate() {
        assert_eq!(window.index, index as u32);
        assert!(window.covered, "window {index}");
        assert_eq!(window.source.start_ms, (index as u64) * 2_000);
        assert_eq!(window.source.end_ms, (index as u64 + 1) * 2_000);
        assert_eq!(window.target, window.source);
    }
    // The frame and sample ranges are counted at the stated rates: thirty
    // frames per second over two seconds is sixty frames, forty-eight
    // kilohertz over two seconds is ninety-six thousand samples.
    let first = &plan.windows[0];
    assert_eq!((first.source.start_frame, first.source.end_frame), (0, 60));
    assert_eq!((first.source.start_sample, first.source.end_sample), (0, 96_000));
    assert_eq!(first.source.sample_rate, 48_000);
    assert_eq!(first.target.sample_rate, 48_000);
}

#[test]
fn ab_offset_shifts_the_target_windows() {
    let mut request = ab_request();
    // A positive offset shifts the target later: the last window no longer
    // fits inside the target and is reported uncovered.
    request.offset_ms = 500;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    assert_eq!(plan.windows.len(), 5);
    assert!(plan.windows[0].covered);
    assert!(!plan.windows[4].covered);
    assert_eq!(plan.covered_ms, 8_000);
    // The target window of the second pair is the source window shifted by
    // the declared offset.
    let window = &plan.windows[1];
    assert_eq!(window.source.start_ms, 2_000);
    assert_eq!(window.target.start_ms, 2_500);
    assert_eq!(window.target.end_ms, 4_500);
    assert!(window.covered);
    // A negative offset uncovers the first window instead; its target range
    // is clamped into the target.
    request.offset_ms = -500;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    assert!(!plan.windows[0].covered);
    assert!(plan.windows[1].covered);
    assert!(plan.windows[4].covered);
    assert_eq!(plan.covered_ms, 8_000);
    let window = &plan.windows[0];
    assert_eq!(window.target.start_ms, 0);
    assert_eq!(window.target.end_ms, 1_500);
}

#[test]
fn ab_a_trailing_partial_window_is_uncovered() {
    let mut request = ab_request();
    request.source_duration_ms = 9_500;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    // Windows are planned across the source timeline; the last one is cut
    // to the source's end and reported uncovered.
    assert_eq!(plan.windows.len(), 5);
    assert!(plan.windows[0].covered);
    assert!(!plan.windows[4].covered);
    assert_eq!(plan.windows[4].source.start_ms, 8_000);
    assert_eq!(plan.windows[4].source.end_ms, 9_500);
    assert_eq!(plan.covered_ms, 8_000);
}

#[test]
fn ab_frame_and_sample_ranges_follow_the_rates() {
    let mut request = ab_request();
    request.source_duration_ms = 2_000;
    request.target_duration_ms = 2_000;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    assert_eq!(plan.windows.len(), 1);
    let window = &plan.windows[0];
    assert_eq!(window.source.start_frame, 0);
    assert_eq!(window.source.end_frame, 60);
    assert_eq!(window.source.start_sample, 0);
    assert_eq!(window.source.end_sample, 96_000);
    assert_eq!(window.target.start_frame, 0);
    assert_eq!(window.target.end_frame, 60);
    assert_eq!(window.target.end_sample, 96_000);
    // A different rate counts different ranges.
    request.target_frame_rate = 25.0;
    request.target_sample_rate = 44_100;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    let window = &plan.windows[0];
    assert_eq!(window.target.start_frame, 0);
    assert_eq!(window.target.end_frame, 50);
    assert_eq!(window.target.end_sample, 88_200);
}

#[test]
fn ab_validation() {
    let mut request = ab_request();
    request.window_ms = 0;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.stride_ms = 0;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.source_frame_rate = 0.0;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.target_frame_rate = f64::NAN;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.source_sample_rate = 0;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.target_sample_rate = 0;
    assert!(plan_ab_windows(&request).is_err());
    let mut request = ab_request();
    request.source_duration_ms = 0;
    request.target_duration_ms = 0;
    assert!(plan_ab_windows(&request).is_err());
    // A target of zero length is a statement, not an error: no window is
    // covered.
    let mut request = ab_request();
    request.target_duration_ms = 0;
    let plan = plan_ab_windows(&request).expect("the plan is planned");
    assert_eq!(plan.windows.len(), 5);
    assert!(plan.windows.iter().all(|window| !window.covered));
    assert_eq!(plan.covered_ms, 0);
}

#[test]
fn identical_clips_measure_no_difference() {
    let samples = tone(0.1, 48_000);
    let source = clip(128, samples.clone(), 8_000_000);
    let target = clip(128, samples, 8_000_000);
    let metrics = compare_clips(&source, &target).expect("the clips compare");
    assert_eq!(metrics.bitrate_delta_bps, 0.0);
    assert!(metrics.psnr_db.is_infinite());
    assert!((metrics.ssim - 1.0).abs() < 1e-12, "{}", metrics.ssim);
    assert_eq!(metrics.loudness_delta_lu, 0.0);
}

#[test]
fn loudness_delta_measures_the_gain_change() {
    let frames = 48_000;
    let source = clip(128, tone(0.1, frames), 8_000_000);
    let target = clip(128, tone(0.2, frames), 8_000_000);
    // Doubling the amplitude quadruples the weighted power: six point zero
    // two zero six loudness units.
    let metrics = compare_clips(&source, &target).expect("the clips compare");
    assert!(
        (metrics.loudness_delta_lu - 6.0206).abs() < 0.01,
        "{}",
        metrics.loudness_delta_lu
    );
    // The absolute reading sits where a one-tenth tone reads.
    let measured = loudness_lufs(&source.samples, source.channels, source.sample_rate)
        .expect("the measurement runs")
        .expect("the clip is not silent");
    assert!(measured > -40.0 && measured < 0.0, "{measured}");
}

#[test]
fn bitrate_delta_is_signed_target_minus_source() {
    let samples = tone(0.1, 4800);
    let source = clip(128, samples.clone(), 8_000_000);
    let cheaper = clip(128, samples.clone(), 6_000_000);
    let pricier = clip(128, samples, 10_000_000);
    assert_eq!(
        compare_clips(&source, &cheaper).expect("the clips compare").bitrate_delta_bps,
        -2_000_000.0
    );
    assert_eq!(
        compare_clips(&source, &pricier).expect("the clips compare").bitrate_delta_bps,
        2_000_000.0
    );
}

#[test]
fn psnr_measures_a_known_step() {
    // Every pixel one code value brighter: the root mean square difference
    // is one and the ratio is twenty times the logarithm of two hundred and
    // fifty-five.
    let source: Vec<u8> = vec![127; 64];
    let target: Vec<u8> = vec![128; 64];
    let measured = psnr_db(&source, &target);
    assert!(
        (measured - 20.0 * 255.0f64.log10()).abs() < 1e-9,
        "{measured}"
    );
    // Identical planes are infinite.
    assert!(psnr_db(&source, &source).is_infinite());
}

#[test]
fn ssim_drops_with_noise() {
    // A gradient reference and a noisy copy: the similarity falls below one
    // but stays above minus one.
    let mut reference = Vec::with_capacity(64 * 64);
    for y in 0..64u8 {
        for x in 0..64u8 {
            reference.push(x.wrapping_mul(2).wrapping_add(y));
        }
    }
    let mut noisy = reference.clone();
    for value in noisy.iter_mut() {
        *value = value.wrapping_add(31);
    }
    let measured = ssim(&reference, &noisy, 64, 64);
    assert!(measured < 1.0, "{measured}");
    assert!(measured > -1.0, "{measured}");
    // Identical planes read one.
    assert!((ssim(&reference, &reference, 64, 64) - 1.0).abs() < 1e-12);
    // A plane smaller than one measurement window reads zero.
    assert_eq!(ssim(&[0u8; 25], &[0u8; 25], 5, 5), 0.0);
}

#[test]
fn clip_comparison_refuses_mismatched_clips() {
    let samples = tone(0.1, 4800);
    let source = clip(128, samples.clone(), 8_000_000);
    // A different geometry.
    let mut smaller = clip(128, samples.clone(), 8_000_000);
    smaller.width = 4;
    smaller.height = 8;
    smaller.luma = vec![128; 32];
    let error = compare_clips(&source, &smaller).expect_err("the geometry refuses");
    assert!(error.contains("geometry"), "{error}");
    // A different channel count.
    let mut mono = clip(128, samples.clone(), 8_000_000);
    mono.channels = 1;
    let error = compare_clips(&source, &mono).expect_err("the channels refuse");
    assert!(error.contains("channel count"), "{error}");
    // A different sample count.
    let shorter = clip(128, tone(0.1, 2400), 8_000_000);
    let error = compare_clips(&source, &shorter).expect_err("the length refuses");
    assert!(error.contains("same number of samples"), "{error}");
    // One silent clip against one that carries sound is refused.
    let silent_source = clip(128, vec![0.0; 9600], 8_000_000);
    let loud_target = clip(128, tone(0.1, 4800), 8_000_000);
    let error = compare_clips(&silent_source, &loud_target).expect_err("the silence refuses");
    assert!(error.contains("silent"), "{error}");
    // Two silent clips read no difference.
    let quiet = clip(128, vec![0.0; 9600], 8_000_000);
    let metrics = compare_clips(&quiet, &quiet).expect("the silence compares");
    assert_eq!(metrics.loudness_delta_lu, 0.0);
    assert!(metrics.psnr_db.is_infinite());
}

#[test]
fn compare_ab_combines_the_plan_and_the_metrics() {
    let request = ab_request();
    let samples = tone(0.1, 48_000);
    let source = clip(128, samples.clone(), 8_000_000);
    let target = clip(129, samples, 9_000_000);
    let comparison = compare_ab(&request, &source, &target).expect("the comparison runs");
    assert_eq!(comparison.plan.windows.len(), 5);
    assert_eq!(comparison.plan.covered_ms, 10_000);
    assert_eq!(comparison.metrics.bitrate_delta_bps, 1_000_000.0);
    // One luma step: a finite, known ratio.
    assert!(comparison.metrics.psnr_db.is_finite());
    assert!(comparison.metrics.ssim <= 1.0);
    assert_eq!(comparison.metrics.loudness_delta_lu, 0.0);
}
