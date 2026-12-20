//! The batch media converter: the conversion matrix, the job queue, the
//! A/B compare preview planner, the tag preservation planner, and the
//! post-queue actions for converting media files and pulling the soundtrack
//! out of a video.
//!
//! The conversion matrix states, for every container the product writes,
//! which audio and video codecs it carries and which tags it holds. A
//! conversion request declares the source's measured streams and the target
//! profile; the planner decides whether the job is a repack (every stream
//! keeps its codec and only the container changes), a transcode (one or more
//! streams change codec), or an extraction (the video stream is dropped and
//! the target keeps sound only), and it records the per-stream action, codec
//! and rate for every stream the job keeps. A zero is an invalid value, not
//! a ceiling: bitrate, sample rate and channel counts are optional and take
//! whatever the caller states, and no limit inside the module caps them.
//!
//! The queue is a single-owner state machine, the same shape the product's
//! batch queue runs. One consumer owns a queue at a time and drives it.
//! Jobs carry a priority and an enqueue order; dispatch offers the
//! highest-priority job whose retry deadline has passed, and starting a job
//! counts one attempt and is admitted only while the configured concurrency
//! still has room. Concurrency, the retry schedule and every bitrate are
//! caller settings; the module enforces none of its own and caps nothing.
//!
//! Every state transition is checkpointed before it is reported as
//! successful, and a checkpoint is written atomically: a temporary file
//! beside the checkpoint is written, flushed, renamed over the checkpoint,
//! and the directory entry is synced. A crash at any point leaves either the
//! previous checkpoint or the new one on disk, never a partial one. The
//! checkpoint carries a readable format marker; a file that carries no
//! recognizable marker is refused rather than guessed at, and unknown extra
//! fields are ignored so a newer file still loads. A checkpoint written
//! before the marker was shortened still loads, so work already on disk is
//! never stranded, and saving it again writes the current marker.
//!
//! Opening a queue recovers it. Jobs that were running when the process died
//! are treated as interrupted attempts: they are rescheduled through the same
//! retry machinery as any other failure, with their attempt count preserved,
//! and become terminal failures when the attempt budget is exhausted. Held
//! jobs stay held, completed jobs stay completed, and the pause state and
//! pending post-queue actions survive the restart.
//!
//! Post-queue actions fire per job and once for the whole queue. A job's
//! actions become due when it reaches a terminal state; the queue's actions
//! become due when every job is terminal. A checksum action is executed by
//! the queue itself: it reads the output file, recomputes its digest, and
//! reports whether it matches the recorded one. A per-job checksum gates
//! completion, a queue-level checksum reports the result for every finished
//! output. The other actions are handed to the consumer with everything they
//! need to carry them out: the notification text, the folder to open, the
//! power action to perform.
//!
//! The A/B compare preview planner aligns a source window against the
//! matching window of the converted output across a declared timeline offset,
//! so both sides describe the same programme moment in frames and samples.
//! The compare metrics are the product's own measurements: the peak signal to
//! noise ratio of the two pictures, the structural similarity of the two
//! luma planes, the bitrate difference, and the difference of the two gated
//! K-weighted loudness measurements.
//!
//! Tag preservation plans which tags survive a conversion: every tag the
//! target format holds is carried, a configured alias renames a tag first,
//! and everything else is reported dropped with the reason. The raw
//! adaptive-stream format carries no tags at all, so a job into it drops
//! every tag and says so.
//!
//! The module is self-contained: it reaches no `crate::` path, starts no
//! external program, holds no thread, and carries no unsafe. Checkpoints and
//! output checksums are the only files it touches. The queue record carries
//! no user, host, machine or author field, so nothing in it ties an output
//! back to whoever queued the work.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    cmp::Reverse,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The readable format marker of a checkpoint file. A file that carries no
/// other marker is refused rather than guessed at.
///
/// A checkpoint that carries [`LEGACY_CHECKPOINT_FORMAT`] is read as well, so
/// a file written before the marker was shortened is not stranded; saving that
/// queue writes this marker, which retires the old one.
pub const CHECKPOINT_FORMAT: &str = "media-batch-checkpoint";

/// The format marker a checkpoint written before the marker was shortened
/// carries. Such a file is still read - the work in it is real - and the
/// queue that is saved again writes the current marker, so the trail the
/// old name left is cleared by the next save rather than carried forward.
pub const LEGACY_CHECKPOINT_FORMAT: &str = "disc-media-batch-checkpoint";

const PI: f64 = std::f64::consts::PI;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn ms_of(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

fn time_of(ms: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_millis(ms)
}

/// A counter that keeps every temporary name unique inside the process.
static TEMPORARY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn temporary_sequence() -> u64 {
    TEMPORARY_SEQUENCE.fetch_add(1, Ordering::Relaxed)
}

/// A deterministic fraction in [0, 1) derived from the job identity and the
/// attempt count, so retry jitter never depends on a random source.
fn hash_fraction(job_id: &str, attempt: u32) -> f64 {
    let mut hash = Sha256::new();
    hash.update(job_id.as_bytes());
    hash.update([b':']);
    hash.update(attempt.to_be_bytes());
    let sum = hash.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&sum[..8]);
    u64::from_be_bytes(bytes) as f64 / u64::MAX as f64
}

/// The SHA-256 of a byte slice, in lowercase hexadecimal.
pub fn sha256_of(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The SHA-256 of one file, in lowercase hexadecimal.
pub fn file_checksum(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(sha256_of(&bytes))
}

// ---------------------------------------------------------------------------
// Formats, codecs and the conversion matrix
// ---------------------------------------------------------------------------

/// The media formats the converter writes and reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaFormat {
    /// MPEG-4 container.
    Mp4,
    /// QuickTime movie container.
    Mov,
    /// Matroska container.
    Mkv,
    /// WebM container, the Matroska profile carrying the web video codecs.
    WebM,
    /// MPEG transport stream.
    TransportStream,
    /// Flash video container.
    Flv,
    /// RIFF audio video interleave container.
    Avi,
    /// Advanced Systems Format container, the Windows Media movie container.
    Wmv,
    /// MPEG audio stream.
    Mp3,
    /// Advanced Audio Coding stream.
    Aac,
    /// Free Lossless Audio Codec stream.
    Flac,
    /// Waveform audio container.
    Wav,
    /// Apple Lossless Audio in an MPEG-4 container.
    Alac,
    /// Opus stream.
    Opus,
    /// MPEG program stream, the container a disc rip carries.
    ProgramStream,
    /// MPEG video elementary stream.
    Mpeg2Elementary,
}

impl MediaFormat {
    /// The neutral identifier of the format.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::WebM => "webm",
            Self::TransportStream => "ts",
            Self::Flv => "flv",
            Self::Avi => "avi",
            Self::Wmv => "wmv",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Alac => "alac",
            Self::Opus => "opus",
            Self::ProgramStream => "mpeg",
            Self::Mpeg2Elementary => "m2v",
        }
    }

    /// The file extension the format is written with.
    pub fn file_extension(&self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mkv => "mkv",
            Self::WebM => "webm",
            Self::TransportStream => "ts",
            Self::Flv => "flv",
            Self::Avi => "avi",
            Self::Wmv => "wmv",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Alac => "m4a",
            Self::Opus => "opus",
            Self::ProgramStream => "mpg",
            Self::Mpeg2Elementary => "m2v",
        }
    }

    /// The format a neutral identifier names.
    pub fn from_id(id: &str) -> Option<Self> {
        let id = id.trim().to_ascii_lowercase();
        match id.as_str() {
            "mp4" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "mkv" => Some(Self::Mkv),
            "webm" => Some(Self::WebM),
            "ts" => Some(Self::TransportStream),
            "flv" => Some(Self::Flv),
            "avi" => Some(Self::Avi),
            "wmv" => Some(Self::Wmv),
            "mp3" => Some(Self::Mp3),
            "aac" => Some(Self::Aac),
            "flac" => Some(Self::Flac),
            "wav" => Some(Self::Wav),
            "alac" => Some(Self::Alac),
            "opus" => Some(Self::Opus),
            "mpeg" => Some(Self::ProgramStream),
            "m2v" => Some(Self::Mpeg2Elementary),
            _ => None,
        }
    }

    /// The format a file extension names. The detection is case-insensitive
    /// and knows the aliases the product's library carries: `m4v` is an
    /// MPEG-4 movie and `m4a` is Apple Lossless in an MPEG-4 container.
    pub fn from_extension(extension: &str) -> Option<Self> {
        let extension = extension.trim().to_ascii_lowercase();
        match extension.as_str() {
            "mp4" | "m4v" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "mkv" => Some(Self::Mkv),
            "webm" => Some(Self::WebM),
            "ts" | "m2ts" | "mts" => Some(Self::TransportStream),
            "flv" => Some(Self::Flv),
            "avi" => Some(Self::Avi),
            "wmv" | "asf" => Some(Self::Wmv),
            "mp3" => Some(Self::Mp3),
            "aac" | "adts" => Some(Self::Aac),
            "flac" => Some(Self::Flac),
            "wav" => Some(Self::Wav),
            "m4a" => Some(Self::Alac),
            "opus" => Some(Self::Opus),
            "mpg" | "mpeg" | "vob" | "evo" => Some(Self::ProgramStream),
            "m2v" | "mpv" => Some(Self::Mpeg2Elementary),
            _ => None,
        }
    }

    /// The format a file path names, read from its extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|extension| extension.to_str())
            .and_then(Self::from_extension)
    }

    /// True when the format holds a video stream.
    pub fn carries_video(&self) -> bool {
        matches!(
            self,
            Self::Mp4
                | Self::Mov
                | Self::Mkv
                | Self::WebM
                | Self::TransportStream
                | Self::Flv
                | Self::Avi
                | Self::Wmv
        )
    }

    /// True when the format holds a sound stream. Every format the converter
    /// writes holds sound; the extraction targets are sound-only formats.
    pub fn carries_audio(&self) -> bool {
        true
    }

    /// The audio codecs the format carries.
    pub fn audio_codecs(&self) -> &'static [AudioCodec] {
        match self {
            Self::Mp4 => &[
                AudioCodec::Aac,
                AudioCodec::Ac3,
                AudioCodec::Alac,
                AudioCodec::Mp3,
            ],
            Self::Mov => &[
                AudioCodec::Aac,
                AudioCodec::Ac3,
                AudioCodec::Alac,
                AudioCodec::Mp3,
                AudioCodec::Pcm,
            ],
            Self::Mkv => &[
                AudioCodec::Pcm,
                AudioCodec::Mp3,
                AudioCodec::Aac,
                AudioCodec::Ac3,
                AudioCodec::Flac,
                AudioCodec::Alac,
                AudioCodec::Opus,
            ],
            Self::WebM => &[AudioCodec::Opus],
            Self::TransportStream => &[
                AudioCodec::Aac,
                AudioCodec::Ac3,
                AudioCodec::Mp3,
                AudioCodec::Pcm,
            ],
            Self::Flv => &[AudioCodec::Aac, AudioCodec::Mp3],
            Self::Avi => &[
                AudioCodec::Pcm,
                AudioCodec::Mp3,
                AudioCodec::Aac,
                AudioCodec::Ac3,
            ],
            Self::Wmv => &[
                AudioCodec::Pcm,
                AudioCodec::Mp3,
                AudioCodec::Aac,
                AudioCodec::Ac3,
            ],
            Self::Mp3 => &[AudioCodec::Mp3],
            Self::Aac => &[AudioCodec::Aac],
            Self::Flac => &[AudioCodec::Flac, AudioCodec::Pcm],
            Self::Wav => &[AudioCodec::Pcm],
            Self::Alac => &[AudioCodec::Alac],
            Self::Opus => &[AudioCodec::Opus],
            Self::ProgramStream => &[AudioCodec::Ac3, AudioCodec::Mp3, AudioCodec::Pcm],
            Self::Mpeg2Elementary => &[],
        }
    }

    /// The video codecs the format carries.
    pub fn video_codecs(&self) -> &'static [VideoCodec] {
        match self {
            Self::Mp4 => &[VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1],
            Self::Mov => &[
                VideoCodec::H264,
                VideoCodec::Hevc,
                VideoCodec::Av1,
                VideoCodec::Mpeg2,
            ],
            Self::Mkv => &[
                VideoCodec::H264,
                VideoCodec::Hevc,
                VideoCodec::Av1,
                VideoCodec::Vp9,
                VideoCodec::Mpeg2,
            ],
            Self::WebM => &[VideoCodec::Vp9, VideoCodec::Av1],
            Self::TransportStream => {
                &[VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Mpeg2]
            }
            Self::Flv => &[VideoCodec::H264],
            Self::Avi => &[VideoCodec::H264, VideoCodec::Mpeg2],
            Self::Wmv => &[VideoCodec::H264, VideoCodec::Mpeg2],
            // A program stream and an MPEG video elementary stream carry the
            // two pictures the product's demuxer names and the converter can
            // describe.
            Self::ProgramStream => &[VideoCodec::H264, VideoCodec::Mpeg2],
            Self::Mpeg2Elementary => &[VideoCodec::Mpeg2],
            _ => &[],
        }
    }

    /// The tags the format holds. The raw adaptive-stream format carries no
    /// tags at all; the waveform container holds only the tags of its info
    /// chunk; every other format holds the full playback set.
    pub fn tag_vocabulary(&self) -> &'static [&'static str] {
        const FULL: &[&str] = &[
            "album",
            "album_artist",
            "artist",
            "comment",
            "composer",
            "date",
            "disc",
            "genre",
            "lyrics",
            "title",
            "track",
        ];
        const INFO: &[&str] = &[
            "album", "artist", "comment", "date", "genre", "title", "track",
        ];
        match self {
            Self::Aac => &[],
            Self::Wav => INFO,
            _ => FULL,
        }
    }
}

/// The audio codecs the converter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioCodec {
    /// Uncompressed pulse-code modulation.
    Pcm,
    /// MPEG audio.
    Mp3,
    /// Advanced Audio Coding.
    Aac,
    /// Digital Audio Coding 3, the sound a DVD rip carries.
    Ac3,
    /// Free Lossless Audio Codec.
    Flac,
    /// Apple Lossless Audio.
    Alac,
    /// Opus.
    Opus,
}

impl AudioCodec {
    /// The neutral identifier of the codec.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Pcm => "pcm",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Ac3 => "ac3",
            Self::Flac => "flac",
            Self::Alac => "alac",
            Self::Opus => "opus",
        }
    }

    /// The codec a neutral identifier names. `ac-3` names Digital Audio
    /// Coding 3, the spelling the product's media pipeline reports.
    pub fn from_id(id: &str) -> Option<Self> {
        let id = id.trim().to_ascii_lowercase();
        match id.as_str() {
            "pcm" => Some(Self::Pcm),
            "mp3" => Some(Self::Mp3),
            "aac" => Some(Self::Aac),
            "ac3" | "ac-3" => Some(Self::Ac3),
            "flac" => Some(Self::Flac),
            "alac" => Some(Self::Alac),
            "opus" => Some(Self::Opus),
            _ => None,
        }
    }
}

/// The video codecs the converter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    Hevc,
    /// AV1.
    Av1,
    /// VP9.
    Vp9,
    /// MPEG-2.
    Mpeg2,
}

impl VideoCodec {
    /// The neutral identifier of the codec.
    pub fn id(&self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
            Self::Vp9 => "vp9",
            Self::Mpeg2 => "mpeg2",
        }
    }

    /// The codec a neutral identifier names. `h265` names HEVC and `avc`
    /// names H.264, the two aliases the product's library carries, and
    /// `mpeg2video` names MPEG-2, the spelling the product's demuxer reports.
    pub fn from_id(id: &str) -> Option<Self> {
        let id = id.trim().to_ascii_lowercase();
        match id.as_str() {
            "h264" | "avc" => Some(Self::H264),
            "hevc" | "h265" => Some(Self::Hevc),
            "av1" => Some(Self::Av1),
            "vp9" => Some(Self::Vp9),
            "mpeg2" | "mpeg2video" => Some(Self::Mpeg2),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Declared source and target facts
// ---------------------------------------------------------------------------

/// One video stream as the product's media pipeline measured it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoStream {
    /// The codec the stream is encoded with.
    pub codec: VideoCodec,
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The stream bitrate in kilobits per second, when it is known.
    pub bitrate_kbps: Option<u64>,
}

/// One sound stream as the product's media pipeline measured it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioStream {
    /// The track number the stream carries.
    pub track: u32,
    /// The codec the stream is encoded with.
    pub codec: AudioCodec,
    /// The sample rate in hertz.
    pub sample_rate: u32,
    /// The channel count.
    pub channels: u32,
    /// The stream bitrate in kilobits per second, when it is known.
    pub bitrate_kbps: Option<u64>,
}

/// The measured facts of one source file: its format and its streams. The
/// consumer probes the file through the product's media pipeline and states
/// what it found; the converter plans from the stated facts and never guesses
/// at a stream the facts do not name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMedia {
    /// The format the file is in.
    pub format: MediaFormat,
    /// The video stream, when the file carries one.
    pub video: Option<VideoStream>,
    /// The sound streams, in track order.
    pub audio: Vec<AudioStream>,
}

impl SourceMedia {
    /// A source with the stated format and no streams.
    pub fn new(format: MediaFormat) -> Self {
        Self {
            format,
            video: None,
            audio: Vec::new(),
        }
    }

    /// Adds a video stream.
    pub fn with_video(mut self, video: VideoStream) -> Self {
        self.video = Some(video);
        self
    }

    /// Adds a sound stream.
    pub fn with_audio(mut self, audio: AudioStream) -> Self {
        self.audio.push(audio);
        self
    }

    /// Checks that the stated facts agree with each other and with the
    /// format: every stream's codec is one the format carries, every picture
    /// dimension and sound rate is above zero, the track numbers are unique,
    /// and the file carries at least one stream. A zero is an invalid value,
    /// not a ceiling.
    pub fn validate(&self) -> Result<(), String> {
        if self.video.is_none() && self.audio.is_empty() {
            return Err("the source file carries no streams".to_owned());
        }
        if let Some(video) = &self.video {
            if video.width == 0 || video.height == 0 {
                return Err("a source video stream needs a picture above zero".to_owned());
            }
            if !self.format.video_codecs().contains(&video.codec) {
                return Err(format!(
                    "the {} format does not carry the {} video stream",
                    self.format.id(),
                    video.codec.id()
                ));
            }
        }
        let mut seen: BTreeMap<u32, ()> = BTreeMap::new();
        for audio in &self.audio {
            if audio.sample_rate == 0 || audio.channels == 0 {
                return Err("a source sound stream needs a rate and channels above zero".to_owned());
            }
            if !self.format.audio_codecs().contains(&audio.codec) {
                return Err(format!(
                    "the {} format does not carry the {} sound stream",
                    self.format.id(),
                    audio.codec.id()
                ));
            }
            if seen.insert(audio.track, ()).is_some() {
                return Err(format!(
                    "the source carries track {} twice",
                    audio.track
                ));
            }
        }
        Ok(())
    }
}

/// Which sound tracks a job keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioSelection {
    /// Every track the source carries.
    All,
    /// The named tracks only, by track number.
    Tracks(Vec<u32>),
}

/// The video the target profile asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoTarget {
    /// The codec to encode to. None keeps the source codec, which remuxes
    /// the video stream instead of transcoding it.
    pub codec: Option<VideoCodec>,
    /// The video bitrate in kilobits per second, when the caller states one.
    pub bitrate_kbps: Option<u64>,
    /// The picture width in pixels, when the caller states one.
    pub width: Option<u32>,
    /// The picture height in pixels, when the caller states one.
    pub height: Option<u32>,
}

/// The target of one conversion: the format, the video and sound the target
/// holds, and the rates the caller states. Every rate is optional; a rate the
/// caller does not state is left at the source's. A zero is an invalid value,
/// not a ceiling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetProfile {
    /// The format to write.
    pub format: MediaFormat,
    /// The video the target holds. None asks for an extraction: the video
    /// stream is dropped and the target keeps sound only.
    pub video: Option<VideoTarget>,
    /// The audio codec to write.
    pub audio_codec: AudioCodec,
    /// Which sound tracks to keep.
    pub audio_tracks: AudioSelection,
    /// The audio bitrate in kilobits per second, when the caller states one.
    pub audio_bitrate_kbps: Option<u64>,
    /// The sample rate in hertz, when the caller states one.
    pub sample_rate: Option<u32>,
    /// The channel count, when the caller states one.
    pub channels: Option<u32>,
}

impl TargetProfile {
    /// A target profile for the stated format and audio codec, keeping the
    /// source video unchanged and every sound track.
    pub fn new(format: MediaFormat, audio_codec: AudioCodec) -> Self {
        Self {
            format,
            video: Some(VideoTarget {
                codec: None,
                bitrate_kbps: None,
                width: None,
                height: None,
            }),
            audio_codec,
            audio_tracks: AudioSelection::All,
            audio_bitrate_kbps: None,
            sample_rate: None,
            channels: None,
        }
    }

    /// Checks the profile against the format it names: the format carries
    /// the audio codec, a video ask is one the format can hold, and every
    /// stated rate is above zero. A zero is an invalid value, not a ceiling.
    pub fn validate(&self) -> Result<(), String> {
        if !self.format.audio_codecs().contains(&self.audio_codec) {
            return Err(format!(
                "the {} format does not carry the {} audio codec",
                self.format.id(),
                self.audio_codec.id()
            ));
        }
        if let Some(video) = &self.video {
            if !self.format.carries_video() {
                return Err(format!(
                    "the {} format carries no video stream",
                    self.format.id()
                ));
            }
            if let Some(codec) = video.codec {
                if !self.format.video_codecs().contains(&codec) {
                    return Err(format!(
                        "the {} format does not carry the {} video codec",
                        self.format.id(),
                        codec.id()
                    ));
                }
            }
        }
        if self.audio_bitrate_kbps == Some(0) {
            return Err("an audio bitrate of zero is not a rate".to_owned());
        }
        if video_bitrate_is_zero(self) {
            return Err("a video bitrate of zero is not a rate".to_owned());
        }
        if let Some(video) = &self.video {
            if video.width == Some(0) || video.height == Some(0) {
                return Err("a video dimension of zero is not a size".to_owned());
            }
            if video.width.is_some_and(|w| w % 2 != 0) || video.height.is_some_and(|h| h % 2 != 0) {
                return Err("a video dimension must be even for 4:2:0 encoding".to_owned());
            }
        }
        if self.sample_rate == Some(0) {
            return Err("a sample rate of zero is not a rate".to_owned());
        }
        if self.channels == Some(0) {
            return Err("a channel count of zero is not a count".to_owned());
        }
        if let AudioSelection::Tracks(tracks) = &self.audio_tracks {
            if tracks.is_empty() {
                return Err("the audio selection names no tracks".to_owned());
            }
            let mut seen: BTreeMap<u32, ()> = BTreeMap::new();
            for track in tracks {
                if seen.insert(*track, ()).is_some() {
                    return Err(format!("the audio selection names track {track} twice"));
                }
            }
        }
        Ok(())
    }
}

fn video_bitrate_is_zero(profile: &TargetProfile) -> bool {
    profile
        .video
        .as_ref()
        .and_then(|video| video.bitrate_kbps)
        == Some(0)
}

// ---------------------------------------------------------------------------
// The conversion plan
// ---------------------------------------------------------------------------

/// What a conversion does to the media: every stream keeps its codec and
/// only the container changes (repack), one or more streams change codec
/// (transcode), or the video stream is dropped and the target keeps sound
/// only (extraction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConversionKind {
    /// Every stream keeps its codec; only the container changes.
    Repack,
    /// One or more streams change codec.
    Transcode,
    /// The video stream is dropped; the target keeps sound only.
    Extract,
}

/// What happens to one stream: it is copied as it is, or it is transcoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamAction {
    /// The stream keeps its codec and is copied.
    Copy,
    /// The stream is encoded to the target codec.
    Transcode,
}

/// The video plan of one conversion: the codec the stream arrives in, the
/// codec it leaves in, the action, and the picture the job writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoPlan {
    /// The codec the source stream is in.
    pub source_codec: VideoCodec,
    /// The codec the target stream is in.
    pub target_codec: VideoCodec,
    /// What happens to the stream.
    pub action: StreamAction,
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The video bitrate in kilobits per second, when the caller states one.
    pub bitrate_kbps: Option<u64>,
}

/// The sound plan of one conversion for one track: the codec the stream
/// arrives in, the codec it leaves in, the action, and the rates the job
/// writes. The rates are the target's, resolved against the source's where
/// the caller states none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioPlan {
    /// The track number the stream arrives on.
    pub track: u32,
    /// The codec the source stream is in.
    pub source_codec: AudioCodec,
    /// The codec the target stream is in.
    pub target_codec: AudioCodec,
    /// What happens to the stream.
    pub action: StreamAction,
    /// The sample rate in hertz the job writes.
    pub sample_rate: u32,
    /// The channel count the job writes.
    pub channels: u32,
    /// The audio bitrate in kilobits per second, when the caller states one.
    pub bitrate_kbps: Option<u64>,
}

/// The plan one conversion runs: what it does to the media, the video plan
/// when the target keeps a video stream, and the sound plan of every track
/// the job keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversionPlan {
    /// The format the source is in.
    pub source_format: MediaFormat,
    /// The format the target is written in.
    pub target_format: MediaFormat,
    /// What the conversion does to the media.
    pub kind: ConversionKind,
    /// The video plan, when the target keeps a video stream.
    pub video: Option<VideoPlan>,
    /// The sound plan of every kept track, in track order.
    pub audio: Vec<AudioPlan>,
}

/// Plans one conversion from the source's measured facts and the target
/// profile. The plan is refused when the source carries no video for a video
/// target, when a stream the job copies is one the target format cannot
/// carry unchanged, or when the audio selection names a track the source does
/// not carry.
pub fn plan_conversion(
    source: &SourceMedia,
    target: &TargetProfile,
) -> Result<ConversionPlan, String> {
    source.validate()?;
    target.validate()?;

    let video_source = source.video.as_ref();
    let video_target = target.video.as_ref();

    if video_target.is_some() && video_source.is_none() {
        return Err("the source carries no video stream for a video target".to_owned());
    }

    // The video plan: dropped, copied, or transcoded.
    let video_plan = match (video_source, video_target) {
        // A video target over a source that carries no video was refused
        // above, so the last arm is unreachable; it is covered so the match
        // stays total.
        (None, None) | (Some(_), None) | (None, Some(_)) => None,
        (Some(stream), Some(ask)) => {
            let width = ask.width.unwrap_or(stream.width);
            let height = ask.height.unwrap_or(stream.height);
            let action = if ask.codec.is_some_and(|codec| codec != stream.codec)
                || width != stream.width
                || height != stream.height
                || ask.bitrate_kbps.is_some()
            {
                StreamAction::Transcode
            } else {
                StreamAction::Copy
            };
            if action == StreamAction::Copy
                && !target.format.video_codecs().contains(&stream.codec)
            {
                return Err(format!(
                    "the {} format cannot carry the {} video stream unchanged",
                    target.format.id(),
                    stream.codec.id()
                ));
            }
            Some(VideoPlan {
                source_codec: stream.codec,
                target_codec: ask.codec.unwrap_or(stream.codec),
                action,
                width,
                height,
                bitrate_kbps: ask.bitrate_kbps,
            })
        }
    };

    // The sound plans: one per kept track, in track order.
    let kept: Vec<&AudioStream> = match &target.audio_tracks {
        AudioSelection::All => source.audio.iter().collect(),
        AudioSelection::Tracks(tracks) => {
            let mut kept = Vec::with_capacity(tracks.len());
            for track in tracks {
                let stream = source
                    .audio
                    .iter()
                    .find(|stream| stream.track == *track)
                    .ok_or_else(|| {
                        format!(
                            "the audio selection names track {track}, which the source does not carry"
                        )
                    })?;
                kept.push(stream);
            }
            kept
        }
    };
    let audio_plan: Vec<AudioPlan> = kept
        .into_iter()
        .map(|stream| {
            let sample_rate = target.sample_rate.unwrap_or(stream.sample_rate);
            let channels = target.channels.unwrap_or(stream.channels);
            let action = if stream.codec != target.audio_codec
                || sample_rate != stream.sample_rate
                || channels != stream.channels
                || target.audio_bitrate_kbps.is_some()
            {
                StreamAction::Transcode
            } else {
                StreamAction::Copy
            };
            AudioPlan {
                track: stream.track,
                source_codec: stream.codec,
                target_codec: target.audio_codec,
                action,
                sample_rate,
                channels,
                bitrate_kbps: target.audio_bitrate_kbps,
            }
        })
        .collect();

    // The kind: an extraction drops the video of a source that carries one;
    // otherwise the job repacks when every kept stream keeps its codec, and
    // transcodes when any of them changes.
    let every_copy = audio_plan.iter().all(|plan| plan.action == StreamAction::Copy)
        && video_plan
            .as_ref()
            .map_or(true, |plan| plan.action == StreamAction::Copy);
    let kind = if video_source.is_some() && video_target.is_none() {
        ConversionKind::Extract
    } else if every_copy {
        ConversionKind::Repack
    } else {
        ConversionKind::Transcode
    };

    Ok(ConversionPlan {
        source_format: source.format,
        target_format: target.format,
        kind,
        video: video_plan,
        audio: audio_plan,
    })
}

// ---------------------------------------------------------------------------
// Tag preservation and mapping
// ---------------------------------------------------------------------------

/// The tags one file carries: playback metadata keyed by tag name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagSet(BTreeMap<String, String>);

impl TagSet {
    /// An empty tag set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets one tag.
    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.0.insert(key.into(), value.into());
    }

    /// Reads one tag.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    /// True when the set carries the named tag.
    pub fn contains(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    /// The number of tags the set carries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// True when the set carries no tags.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Every tag, in key order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &String)> {
        self.0.iter()
    }

    /// The backing map.
    pub fn as_map(&self) -> &BTreeMap<String, String> {
        &self.0
    }
}

impl From<BTreeMap<String, String>> for TagSet {
    fn from(map: BTreeMap<String, String>) -> Self {
        Self(map)
    }
}

/// The tag names a conversion renames, keyed by the name the source carries
/// and valued with the canonical name the target holds. The mapping is a
/// caller setting; an empty mapping preserves every tag under its own name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagMap {
    /// The renames the caller configures.
    pub aliases: BTreeMap<String, String>,
}

impl TagMap {
    /// An empty mapping.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures one rename.
    pub fn alias(&mut self, from: impl Into<String>, to: impl Into<String>) {
        self.aliases.insert(from.into(), to.into());
    }
}

/// Why one tag does not survive a conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DropReason {
    /// The target format holds no tag of that name.
    NotSupported,
    /// Another tag already renamed onto the same name; the first name in
    /// key order keeps it.
    AliasCollision,
    /// The configured rename names nothing.
    InvalidAlias,
}

/// One tag the conversion carries into the target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CarriedTag {
    /// The name the source carries.
    pub source_key: String,
    /// The name the target holds.
    pub target_key: String,
    /// The value, unchanged.
    pub value: String,
}

/// One tag the conversion does not carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DroppedTag {
    /// The name the source carries.
    pub source_key: String,
    /// The value, unchanged.
    pub value: String,
    /// Why the tag does not survive.
    pub reason: DropReason,
}

/// The tag preservation plan of one conversion: the tags carried into the
/// target and the tags dropped, each with its reason.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TagPreservation {
    /// The tags carried, in target-key order.
    pub carried: Vec<CarriedTag>,
    /// The tags dropped, in source-key order.
    pub dropped: Vec<DroppedTag>,
}

/// Plans which tags survive a conversion into the target format.
///
/// Every tag whose name the target format holds is carried under that name;
/// a configured alias renames the tag first; when two source tags rename
/// onto one name the first in key order keeps it and the rest are reported
/// as collisions. Everything else is reported dropped with the reason. The
/// raw adaptive-stream format holds no tags, so a job into it drops every
/// tag.
pub fn plan_tag_preservation(
    source: &TagSet,
    target: MediaFormat,
    map: &TagMap,
) -> TagPreservation {
    let vocabulary = target.tag_vocabulary();
    let mut carried: BTreeMap<String, CarriedTag> = BTreeMap::new();
    let mut dropped: Vec<DroppedTag> = Vec::new();
    for (key, value) in source.iter() {
        let canonical = map.aliases.get(key.as_str()).cloned().unwrap_or_else(|| key.clone());
        if canonical.trim().is_empty() {
            dropped.push(DroppedTag {
                source_key: key.clone(),
                value: value.clone(),
                reason: DropReason::InvalidAlias,
            });
            continue;
        }
        if !vocabulary.contains(&canonical.as_str()) {
            dropped.push(DroppedTag {
                source_key: key.clone(),
                value: value.clone(),
                reason: DropReason::NotSupported,
            });
            continue;
        }
        match carried.get(&canonical) {
            Some(_) => dropped.push(DroppedTag {
                source_key: key.clone(),
                value: value.clone(),
                reason: DropReason::AliasCollision,
            }),
            None => {
                carried.insert(
                    canonical.clone(),
                    CarriedTag {
                        source_key: key.clone(),
                        target_key: canonical.clone(),
                        value: value.clone(),
                    },
                );
            }
        }
    }
    TagPreservation {
        carried: carried.into_values().collect(),
        dropped,
    }
}

// ---------------------------------------------------------------------------
// Post-queue actions
// ---------------------------------------------------------------------------

/// The power action a power hook hands to the platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PowerAction {
    /// Suspend the machine.
    Suspend,
    /// Hibernate the machine.
    Hibernate,
    /// Shut the machine down.
    Shutdown,
}

impl PowerAction {
    /// The neutral identifier of the power action.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Suspend => "suspend",
            Self::Hibernate => "hibernate",
            Self::Shutdown => "shutdown",
        }
    }

    /// The power action a neutral identifier names.
    pub fn from_id(id: &str) -> Option<Self> {
        let id = id.trim().to_ascii_lowercase();
        match id.as_str() {
            "suspend" => Some(Self::Suspend),
            "hibernate" => Some(Self::Hibernate),
            "shutdown" => Some(Self::Shutdown),
            _ => None,
        }
    }
}

/// One post-queue action. A job's actions become due when it reaches a
/// terminal state; the queue's actions become due when every job is
/// terminal.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PostAction {
    /// Do nothing.
    None,
    /// Report the outcome to the operator.
    Notify,
    /// Open the folder that holds the output.
    OpenFolder,
    /// Recompute the output's checksum and compare it with the recorded one.
    VerifyChecksum,
    /// Hand a power action to the platform.
    PowerHook(PowerAction),
}

impl PostAction {
    /// The neutral identifier of the action, as it is written into a
    /// checkpoint. A power hook carries its power action after the action
    /// name.
    pub fn id(&self) -> String {
        match self {
            Self::None => "none".to_owned(),
            Self::Notify => "notify".to_owned(),
            Self::OpenFolder => "open-folder".to_owned(),
            Self::VerifyChecksum => "verify-checksum".to_owned(),
            Self::PowerHook(power) => format!("power-hook:{}", power.id()),
        }
    }

    /// The action a checkpoint identifier names.
    pub fn from_id(id: &str) -> Result<Self, String> {
        let id = id.trim();
        match id {
            "none" => Ok(Self::None),
            "notify" => Ok(Self::Notify),
            "open-folder" => Ok(Self::OpenFolder),
            "verify-checksum" => Ok(Self::VerifyChecksum),
            _ => {
                let (name, power) = id
                    .split_once(':')
                    .ok_or_else(|| format!("unknown post-queue action {id:?}"))?;
                if name != "power-hook" {
                    return Err(format!("unknown post-queue action {id:?}"));
                }
                PowerAction::from_id(power)
                    .map(Self::PowerHook)
                    .ok_or_else(|| format!("unknown post-queue action {id:?}"))
            }
        }
    }
}

/// The result of carrying out one post-queue action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionReport {
    /// The notification text, ready to display.
    Notification { title: String, detail: String },
    /// The folder to open.
    Folder { path: PathBuf },
    /// A checksum verification result.
    Checksum(ChecksumReport),
    /// The power action for the platform to perform.
    Power(PowerAction),
}

/// The outcome of one checksum verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChecksumReport {
    /// True when the recomputed digest matches the recorded one.
    pub matched: bool,
    /// The digest the job recorded for its output.
    pub expected: String,
    /// The digest recomputed from the output file, when the file could be
    /// read. None when the file is gone or unreadable.
    pub actual: Option<String>,
}

/// One post-queue action that became due, named by the job it serves. A
/// queue-level action carries no job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingAction {
    /// The job the action serves, when it serves one.
    pub job: Option<String>,
    /// The action.
    pub action: PostAction,
}

/// One post-queue action as it was carried out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveredAction {
    /// The job the action served, when it served one.
    pub job: Option<String>,
    /// The result of carrying it out.
    pub report: ActionReport,
}

// ---------------------------------------------------------------------------
// The retry schedule and the queue policy
// ---------------------------------------------------------------------------

/// The retry schedule for failed jobs. Every field is a caller setting; the
/// module caps none of them.
#[derive(Clone, Debug)]
pub struct RetryPolicy {
    /// The delay after the first failure.
    pub base_delay: Duration,
    /// The multiplier applied per further failure.
    pub factor: u32,
    /// The ceiling on any single delay.
    pub max_delay: Duration,
    /// The total attempts allowed, including the first.
    pub max_attempts: u32,
    /// The share of each delay that jitter may remove, in percent.
    pub jitter_percent: u32,
}

impl Default for RetryPolicy {
    /// A starting point the consumer may replace. None of these values is a
    /// ceiling: the consumer states its own.
    fn default() -> Self {
        RetryPolicy {
            base_delay: Duration::from_secs(30),
            factor: 2,
            max_delay: Duration::from_secs(30 * 60),
            max_attempts: 5,
            jitter_percent: 25,
        }
    }
}

impl RetryPolicy {
    /// A retry schedule with every value stated.
    pub fn new(
        base_delay: Duration,
        factor: u32,
        max_delay: Duration,
        max_attempts: u32,
        jitter_percent: u32,
    ) -> Self {
        Self {
            base_delay,
            factor,
            max_delay,
            max_attempts,
            jitter_percent,
        }
    }

    /// Checks the schedule: the multiplier is at least one, the attempt
    /// budget is at least one, and the jitter share is at most one hundred
    /// percent. A zero is an invalid value, not a ceiling.
    pub fn validate(&self) -> Result<(), String> {
        if self.factor < 1 {
            return Err("a retry multiplier below one does not grow".to_owned());
        }
        if self.max_attempts < 1 {
            return Err("a retry budget of zero attempts nothing".to_owned());
        }
        if self.jitter_percent > 100 {
            return Err("a jitter share above one hundred percent is not a share".to_owned());
        }
        Ok(())
    }

    /// The delay that follows `attempts` failures, before jitter. The delay
    /// grows by `factor` per failure and never exceeds `max_delay`.
    pub fn delay_after(&self, attempts: u32) -> Duration {
        let mut delay = self.base_delay;
        let mut remaining = attempts.saturating_sub(1);
        while remaining > 0 && delay < self.max_delay {
            delay = delay.saturating_mul(self.factor.max(1));
            remaining -= 1;
        }
        delay.min(self.max_delay)
    }

    /// The delay that follows `attempts` failures for one job, with the
    /// bounded jitter applied. The jitter is derived from the job identity
    /// and the attempt count, so the same job and attempt always produce the
    /// same delay, and the delay stays within
    /// `[delay * (100 - jitter_percent) / 100, delay]`.
    pub fn jittered_delay(&self, job_id: &str, attempts: u32) -> Duration {
        let delay = self.delay_after(attempts);
        if self.jitter_percent == 0 {
            return delay;
        }
        let percent = self.jitter_percent.min(100) as u64;
        let millis = delay.as_millis() as u64;
        let cut = millis * percent / 100;
        let share = (hash_fraction(job_id, attempts) * cut as f64) as u64;
        Duration::from_millis(millis.saturating_sub(share))
    }

    /// True when `attempts` failures leave the job retryable.
    pub fn can_retry(&self, attempts: u32) -> bool {
        attempts < self.max_attempts
    }
}

/// The queue policy: how many jobs run at once and how failures are retried.
/// Both are caller settings; the module caps neither.
#[derive(Clone, Debug)]
pub struct QueuePolicy {
    /// How many jobs run at once.
    pub concurrency: usize,
    /// The retry schedule for failed jobs.
    pub retry: RetryPolicy,
}

impl Default for QueuePolicy {
    /// A starting point the consumer may replace. The default concurrency is
    /// the measured usable parallelism of the machine, so more than one core
    /// is used by default when the machine exposes them; it is a measurement,
    /// not a ceiling.
    fn default() -> Self {
        QueuePolicy {
            concurrency: std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1),
            retry: RetryPolicy::default(),
        }
    }
}

impl QueuePolicy {
    /// A policy with the concurrency and the retry schedule stated.
    pub fn new(concurrency: usize, retry: RetryPolicy) -> Self {
        Self { concurrency, retry }
    }

    /// Checks the policy: the concurrency is at least one job and the retry
    /// schedule is valid. A zero is an invalid value, not a ceiling.
    pub fn validate(&self) -> Result<(), String> {
        if self.concurrency < 1 {
            return Err("a queue runs at least one job".to_owned());
        }
        self.retry.validate()
    }
}

// ---------------------------------------------------------------------------
// Atomic checkpoint writing
// ---------------------------------------------------------------------------

/// Write `data` to `path` atomically: a temporary file beside the target is
/// written and flushed, renamed over the target, and the directory entry is
/// synced. A crash at any point leaves either the old target or the new one.
fn write_atomic(path: &Path, data: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = temporary_path(path);
    let result = (|| -> Result<(), String> {
        let mut file = File::create_new(&tmp)
            .map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(data.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("checkpoint {}: {e}", path.display()))?;
        sync_directory(path.parent().unwrap_or(Path::new(".")));
        Ok(())
    })();
    if result.is_err() {
        // A checkpoint that did not land leaves no half-written file behind:
        // the temporary is removed, so the next attempt can create it again
        // even within the same millisecond.
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn temporary_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    path.with_file_name(format!(
        "{name}.tmp-{}-{}-{}",
        now_ms(),
        std::process::id(),
        temporary_sequence()
    ))
}

fn sync_directory(dir: &Path) {
    // Best effort: the rename above is the atomicity guarantee; the directory
    // sync makes the entry itself durable where the platform supports it.
    if let Ok(file) = File::open(dir) {
        let _ = file.sync_all();
    }
}

fn clean_stale_temporaries(path: &Path) {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return;
    };
    let prefix = format!("{}.tmp-", name.to_string_lossy());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let child = entry.path();
        let stale = child
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with(&prefix));
        if stale {
            let _ = fs::remove_file(child);
        }
    }
}

fn quarantine_file(path: &Path) -> Result<PathBuf, String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    let moved = path.with_file_name(format!(
        "{name}.corrupt-{}-{}-{}",
        now_ms(),
        std::process::id(),
        temporary_sequence()
    ));
    fs::rename(path, &moved).map_err(|e| format!("quarantine {}: {e}", path.display()))?;
    sync_directory(path.parent().unwrap_or(Path::new(".")));
    Ok(moved)
}

// ---------------------------------------------------------------------------
// The queue
// ---------------------------------------------------------------------------

/// The phase one conversion job is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum JobPhase {
    /// Waiting for dispatch.
    #[default]
    Queued,
    /// Held by the consumer; dispatch skips it until it is released.
    Held,
    /// Running on the consumer.
    Running,
    /// Failed one or more attempts; waiting for its retry deadline.
    Waiting,
    /// Completed successfully.
    Done,
    /// Failed with the attempt budget spent.
    Failed,
}

impl JobPhase {
    /// The neutral identifier of the phase, as it is written into a
    /// checkpoint and reported to the consumer.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Held => "held",
            Self::Running => "running",
            Self::Waiting => "waiting",
            Self::Done => "done",
            Self::Failed => "failed",
        }
    }

    fn from_str(value: &str) -> Result<Self, String> {
        match value {
            "queued" => Ok(Self::Queued),
            "held" => Ok(Self::Held),
            "running" => Ok(Self::Running),
            "waiting" => Ok(Self::Waiting),
            "done" => Ok(Self::Done),
            "failed" => Ok(Self::Failed),
            other => Err(format!("unknown job phase {other:?}")),
        }
    }

    /// True for the phases a finished job is in.
    fn terminal(&self) -> bool {
        matches!(self, Self::Done | Self::Failed)
    }
}

/// The output one finished job produced, as the consumer reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobOutput {
    /// The path the output was written to.
    pub path: PathBuf,
    /// The size of the output in bytes.
    pub size_bytes: u64,
    /// The SHA-256 of the output, in lowercase hexadecimal.
    pub sha256: String,
}

/// One conversion job: the request the consumer stated, the plan the
/// conversion matrix derived from it, and the state the queue keeps while
/// the job runs.
#[derive(Clone, Debug, PartialEq)]
pub struct ConversionJob {
    /// The job identity, assigned by the queue.
    pub id: String,
    /// The name the consumer gave the job.
    pub title: String,
    /// The file the job converts.
    pub source: PathBuf,
    /// The measured facts of the source file.
    pub facts: SourceMedia,
    /// The target profile the job converts to.
    pub target: TargetProfile,
    /// The tags the job writes into its output.
    pub tags: TagSet,
    /// The dispatch priority; higher runs first.
    pub priority: i32,
    /// The post-queue actions the job fires when it finishes.
    pub post: Vec<PostAction>,
    /// The plan the conversion matrix derived from the facts and the target.
    pub plan: ConversionPlan,
    /// The phase the job is in.
    pub phase: JobPhase,
    /// The attempts the job has spent, including the running one.
    pub attempts: u32,
    /// The time the job was enqueued, in milliseconds since the epoch.
    pub enqueued_ms: u64,
    /// The time the running attempt started, when the job is running.
    pub active_since_ms: Option<u64>,
    /// The time the job reached a terminal phase, when it has.
    pub finished_ms: Option<u64>,
    /// The time the retry becomes due, when the job is waiting.
    pub retry_after_ms: Option<u64>,
    /// The message of the last failure, when there was one.
    pub last_error: String,
    /// The progress of the running attempt, as a fraction.
    pub progress: f32,
    /// The output the job produced, when it completed.
    pub output: Option<JobOutput>,
}

/// The request one enqueue carries.
#[derive(Clone, Debug)]
pub struct EnqueueRequest {
    /// The name to give the job.
    pub title: String,
    /// The file to convert.
    pub source: PathBuf,
    /// The measured facts of the source file.
    pub facts: SourceMedia,
    /// The target profile to convert to.
    pub target: TargetProfile,
    /// The tags to write into the output.
    pub tags: TagSet,
    /// The dispatch priority; higher runs first.
    pub priority: i32,
    /// The post-queue actions the job fires when it finishes.
    pub post: Vec<PostAction>,
}

/// The result the consumer reports when a running job completes.
#[derive(Clone, Debug)]
pub struct CompletionReport {
    /// The path the output was written to.
    pub output_path: PathBuf,
    /// The size of the output in bytes.
    pub size_bytes: u64,
    /// The SHA-256 of the output, in lowercase hexadecimal.
    pub sha256: String,
}

/// What one completion found.
#[derive(Clone, Debug, PartialEq)]
pub struct CompletionOutcome {
    /// The phase the job reached.
    pub phase: JobPhase,
    /// The checksum verification, when the job carries a checksum action.
    pub checksum: Option<ChecksumReport>,
}

/// What dispatch offers at one instant.
#[derive(Clone, Debug)]
pub enum Dispatch {
    /// The queue is paused.
    Paused,
    /// No job is ready.
    Idle,
    /// The only candidates are waiting for their retry deadline.
    Waiting { at: SystemTime },
    /// The highest-priority job that is ready to run.
    Ready { job: ConversionJob },
}

/// The counts the queue keeps over its jobs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Telemetry {
    /// Jobs waiting for dispatch.
    pub queued: usize,
    /// Jobs held by the consumer.
    pub held: usize,
    /// Jobs running.
    pub running: usize,
    /// Jobs waiting for their retry deadline.
    pub waiting: usize,
    /// Jobs that completed.
    pub done: usize,
    /// Jobs that failed for good.
    pub failed: usize,
    /// The bytes of every completed output.
    pub output_bytes: u64,
}

/// The conversion queue: the single-owner state machine that admits, runs,
/// retries, finishes and records conversion jobs.
#[derive(Debug)]
pub struct ConverterQueue {
    path: PathBuf,
    policy: QueuePolicy,
    jobs: BTreeMap<String, ConversionJob>,
    next_id: u64,
    paused: bool,
    global_actions: Vec<PostAction>,
    global_actions_taken: bool,
    pending: Vec<PendingAction>,
}

impl ConverterQueue {
    /// Open the queue at `path` with the default policy, recovering any
    /// checkpoint that survived.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_inner(path, QueuePolicy::default(), false).map(|(queue, _)| queue)
    }

    /// Open the queue at `path` with an explicit policy.
    pub fn open_with(path: &Path, policy: QueuePolicy) -> Result<Self, String> {
        Self::open_inner(path, policy, false).map(|(queue, _)| queue)
    }

    /// Open the queue at `path`, quarantining a checkpoint that cannot be
    /// read and starting fresh when that happens. The returned note
    /// describes the quarantined file, if any.
    pub fn open_or_reset(path: &Path) -> Result<(Self, Option<String>), String> {
        Self::open_inner(path, QueuePolicy::default(), true)
    }

    /// Open the queue at `path` with an explicit policy, quarantining an
    /// unreadable checkpoint and starting fresh when that happens.
    pub fn open_or_reset_with(
        path: &Path,
        policy: QueuePolicy,
    ) -> Result<(Self, Option<String>), String> {
        Self::open_inner(path, policy, true)
    }

    fn open_inner(
        path: &Path,
        policy: QueuePolicy,
        quarantine: bool,
    ) -> Result<(Self, Option<String>), String> {
        policy.validate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        clean_stale_temporaries(path);
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("read {}: {e}", path.display())),
        };
        if text.trim().is_empty() {
            return Ok((empty_queue(path.to_path_buf(), policy), None));
        }
        let mut queue = match from_checkpoint(&text, policy.clone()) {
            Ok(queue) => queue,
            Err(e) => {
                if !quarantine {
                    return Err(format!("recover {}: {e}", path.display()));
                }
                let moved = quarantine_file(path)?;
                return Ok((
                    empty_queue(path.to_path_buf(), policy),
                    Some(format!("quarantined {}: {e}", moved.display())),
                ));
            }
        };
        queue.path = path.to_path_buf();
        queue.recover(SystemTime::now());
        Ok((queue, None))
    }

    /// Reschedule work that was interrupted by the last crash. An interrupted
    /// attempt counts as one attempt and is rescheduled through the retry
    /// machinery; a job that has already spent its attempt budget becomes a
    /// terminal failure.
    fn recover(&mut self, now: SystemTime) {
        let now_ms = ms_of(now);
        for job in self.jobs.values_mut() {
            if job.phase != JobPhase::Running {
                continue;
            }
            job.active_since_ms = None;
            job.finished_ms = Some(now_ms);
            job.last_error = "interrupted by the restart".to_owned();
            if self.policy.retry.can_retry(job.attempts) {
                job.phase = JobPhase::Waiting;
                job.retry_after_ms = Some(
                    now_ms
                        + self
                            .policy
                            .retry
                            .jittered_delay(&job.id, job.attempts)
                            .as_millis() as u64,
                );
            } else {
                job.phase = JobPhase::Failed;
                job.retry_after_ms = None;
            }
        }
        self.refresh_global_actions();
    }

    fn empty_queue(path: PathBuf, policy: QueuePolicy) -> Self {
        Self {
            path,
            policy,
            jobs: BTreeMap::new(),
            next_id: 0,
            paused: false,
            global_actions: Vec::new(),
            global_actions_taken: false,
            pending: Vec::new(),
        }
    }

    /// The checkpoint path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The policy in force.
    pub fn policy(&self) -> &QueuePolicy {
        &self.policy
    }

    /// Replace the policy. The policy is not part of the checkpoint; it comes
    /// from the consumer's settings on every open.
    pub fn set_policy(&mut self, policy: QueuePolicy) -> Result<(), String> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Whether the queue is paused.
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// The queue-level post-queue actions.
    pub fn global_actions(&self) -> &[PostAction] {
        &self.global_actions
    }

    /// Set the queue-level post-queue actions. They become due when every
    /// job is terminal, once.
    pub fn set_global_actions(&mut self, actions: Vec<PostAction>) -> Result<(), String> {
        self.global_actions = actions;
        self.global_actions_taken = false;
        self.checkpoint()
    }

    /// Every job, in identity order.
    pub fn jobs(&self) -> Vec<&ConversionJob> {
        self.jobs.values().collect()
    }

    /// One job, by identity.
    pub fn job(&self, id: &str) -> Option<&ConversionJob> {
        self.jobs.get(id)
    }

    /// The counts over every job.
    pub fn telemetry(&self) -> Telemetry {
        let mut telemetry = Telemetry::default();
        for job in self.jobs.values() {
            match job.phase {
                JobPhase::Queued => telemetry.queued += 1,
                JobPhase::Held => telemetry.held += 1,
                JobPhase::Running => telemetry.running += 1,
                JobPhase::Waiting => telemetry.waiting += 1,
                JobPhase::Done => telemetry.done += 1,
                JobPhase::Failed => telemetry.failed += 1,
            }
            if let Some(output) = &job.output {
                telemetry.output_bytes = telemetry.output_bytes.saturating_add(output.size_bytes);
            }
        }
        telemetry
    }

    /// The earliest retry deadline among the waiting jobs.
    pub fn next_retry(&self) -> Option<SystemTime> {
        self.jobs
            .values()
            .filter(|job| job.phase == JobPhase::Waiting)
            .filter_map(|job| job.retry_after_ms)
            .min()
            .map(time_of)
    }

    /// Add a job to the queue. The request is checked against the
    /// conversion matrix before it is admitted: the source facts must agree
    /// with each other and with their format, the target profile must be
    /// valid, and the plan must derive. The derived plan is recorded with
    /// the job.
    pub fn enqueue(&mut self, request: &EnqueueRequest) -> Result<ConversionJob, String> {
        let title = request.title.trim();
        if title.is_empty() {
            return Err("give the conversion job a name".to_owned());
        }
        if request.source.as_os_str().is_empty() {
            return Err("name the source file of the job".to_owned());
        }
        request.facts.validate()?;
        request.target.validate()?;
        let plan = plan_conversion(&request.facts, &request.target)?;
        let id = format!("{}-{}", now_ms(), self.next_id);
        self.next_id += 1;
        let job = ConversionJob {
            id: id.clone(),
            title: title.to_owned(),
            source: request.source.clone(),
            facts: request.facts.clone(),
            target: request.target.clone(),
            tags: request.tags.clone(),
            priority: request.priority,
            post: request.post.clone(),
            plan,
            phase: JobPhase::Queued,
            attempts: 0,
            enqueued_ms: now_ms(),
            active_since_ms: None,
            finished_ms: None,
            retry_after_ms: None,
            last_error: String::new(),
            progress: 0.0,
            output: None,
        };
        self.jobs.insert(id, job.clone());
        self.checkpoint()?;
        Ok(job)
    }

    /// What dispatch offers at `now`: the highest-priority job whose retry
    /// deadline has passed, or the truthful state that prevents a dispatch.
    pub fn next(&self, now: SystemTime) -> Dispatch {
        if self.paused {
            return Dispatch::Paused;
        }
        let now_ms = ms_of(now);
        let mut future: Option<u64> = None;
        let mut candidates: Vec<&ConversionJob> = Vec::new();
        for job in self.jobs.values() {
            match job.phase {
                JobPhase::Queued => candidates.push(job),
                JobPhase::Waiting => match job.retry_after_ms {
                    Some(deadline) if deadline > now_ms => {
                        future = Some(future.map_or(deadline, |best| best.min(deadline)));
                    }
                    _ => candidates.push(job),
                },
                _ => {}
            }
        }
        if candidates.is_empty() {
            return match future {
                Some(at) => Dispatch::Waiting { at: time_of(at) },
                None => Dispatch::Idle,
            };
        }
        candidates.sort_by(|left, right| {
            (Reverse(left.priority), left.enqueued_ms, &left.id).cmp(&(
                Reverse(right.priority),
                right.enqueued_ms,
                &right.id,
            ))
        });
        Dispatch::Ready {
            job: candidates[0].clone(),
        }
    }

    /// Start a job: it leaves the dispatch pool, counts one attempt, and is
    /// admitted only while the configured concurrency still has room.
    pub fn start(&mut self, id: &str, now: SystemTime) -> Result<(), String> {
        let job = self
            .jobs
            .get(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        if self.paused {
            return Err("the queue is paused".to_owned());
        }
        let now_ms = ms_of(now);
        let eligible = job.phase == JobPhase::Queued
            || (job.phase == JobPhase::Waiting
                && job
                    .retry_after_ms
                    .is_some_and(|deadline| deadline <= now_ms));
        if !eligible {
            return Err(format!("job {id:?} is not ready to start"));
        }
        let running = self
            .jobs
            .values()
            .filter(|job| job.phase == JobPhase::Running)
            .count();
        if running >= self.policy.concurrency {
            return Err(format!(
                "the concurrency limit of {} jobs is full",
                self.policy.concurrency
            ));
        }
        let job = self.jobs.get_mut(id).expect("checked above");
        job.phase = JobPhase::Running;
        job.attempts += 1;
        job.active_since_ms = Some(now_ms);
        job.retry_after_ms = None;
        job.last_error.clear();
        self.checkpoint()
    }

    /// Record a running job's progress, as a fraction clamped to [0, 1].
    /// Progress is checkpointed with the rest of the queue, so a restart
    /// shows the last sample.
    pub fn progress(&mut self, id: &str, fraction: f32) -> Result<(), String> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        job.progress = fraction.clamp(0.0, 1.0);
        self.checkpoint()
    }

    /// Finish a running job successfully. The output is recorded, the job's
    /// post-queue actions become due, and a checksum action the job carries
    /// is executed here: the output file is read, its digest recomputed, and
    /// a mismatch sends the job back through the retry machinery with the
    /// mismatch recorded.
    pub fn complete(
        &mut self,
        id: &str,
        report: &CompletionReport,
        now: SystemTime,
    ) -> Result<CompletionOutcome, String> {
        if report.output_path.as_os_str().is_empty() {
            return Err("name the output file of the job".to_owned());
        }
        {
            let job = self
                .jobs
                .get(id)
                .ok_or_else(|| format!("no conversion job {id:?}"))?;
            if job.phase != JobPhase::Running {
                return Err(format!("job {id:?} is not running"));
            }
        }
        let sha256 = report.sha256.trim().to_ascii_lowercase();
        validate_digest(&sha256)?;
        let output = JobOutput {
            path: report.output_path.clone(),
            size_bytes: report.size_bytes,
            sha256,
        };
        let carries_checksum = self
            .jobs
            .get(id)
            .expect("checked above")
            .post
            .contains(&PostAction::VerifyChecksum);
        let mut checksum = None;
        if carries_checksum {
            let actual = file_checksum(&report.output_path).ok();
            let matched = actual.as_deref() == Some(output.sha256.as_str());
            checksum = Some(ChecksumReport {
                matched,
                expected: output.sha256.clone(),
                actual,
            });
        }
        let now_ms = ms_of(now);
        let mut phase = JobPhase::Done;
        {
            let job = self.jobs.get_mut(id).expect("checked above");
            job.output = Some(output);
            job.progress = 1.0;
            job.active_since_ms = None;
            job.finished_ms = Some(now_ms);
            if let Some(report) = &checksum {
                if !report.matched {
                    phase = if self.policy.retry.can_retry(job.attempts) {
                        job.retry_after_ms = Some(
                            now_ms
                                + self
                                    .policy
                                    .retry
                                    .jittered_delay(id, job.attempts)
                                    .as_millis() as u64,
                        );
                        job.last_error = format!(
                            "the output checksum does not match: expected {} found {}",
                            report.expected,
                            report
                                .actual
                                .as_deref()
                                .unwrap_or("no readable file")
                        );
                        JobPhase::Waiting
                    } else {
                        job.retry_after_ms = None;
                        job.last_error = format!(
                            "the output checksum does not match: expected {} found {}",
                            report.expected,
                            report
                                .actual
                                .as_deref()
                                .unwrap_or("no readable file")
                        );
                        JobPhase::Failed
                    };
                }
            }
            job.phase = phase;
        }
        if phase.terminal() {
            self.queue_job_actions(id);
        }
        self.refresh_global_actions();
        self.checkpoint()?;
        Ok(CompletionOutcome { phase, checksum })
    }

    /// Fail a running job. A permanent failure ends it; a retryable failure
    /// is rescheduled through the retry backoff until the attempt budget is
    /// spent, and the job's post-queue actions become due when it ends.
    pub fn fail(
        &mut self,
        id: &str,
        message: &str,
        permanent: bool,
        now: SystemTime,
    ) -> Result<JobPhase, String> {
        let now_ms = ms_of(now);
        let phase = {
            let job = self
                .jobs
                .get_mut(id)
                .ok_or_else(|| format!("no conversion job {id:?}"))?;
            if job.phase != JobPhase::Running {
                return Err(format!("job {id:?} is not running"));
            }
            job.active_since_ms = None;
            job.last_error = message.to_owned();
            if permanent || !self.policy.retry.can_retry(job.attempts) {
                job.phase = JobPhase::Failed;
                job.retry_after_ms = None;
                job.finished_ms = Some(now_ms);
                JobPhase::Failed
            } else {
                job.retry_after_ms = Some(
                    now_ms
                        + self
                            .policy
                            .retry
                            .jittered_delay(id, job.attempts)
                            .as_millis() as u64,
                );
                job.phase = JobPhase::Waiting;
                JobPhase::Waiting
            }
        };
        if phase == JobPhase::Failed {
            self.queue_job_actions(id);
        }
        self.refresh_global_actions();
        self.checkpoint()?;
        Ok(phase)
    }

    /// Hold a queued job; dispatch skips it until it is released.
    pub fn hold(&mut self, id: &str) -> Result<(), String> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        if job.phase != JobPhase::Queued {
            return Err(format!("job {id:?} is not queued"));
        }
        job.phase = JobPhase::Held;
        self.checkpoint()
    }

    /// Release a held job back to the dispatch pool.
    pub fn release(&mut self, id: &str) -> Result<(), String> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        if job.phase != JobPhase::Held {
            return Err(format!("job {id:?} is not held"));
        }
        job.phase = JobPhase::Queued;
        self.checkpoint()
    }

    /// Pause the queue: dispatch offers nothing and no job starts.
    pub fn pause(&mut self) -> Result<(), String> {
        self.paused = true;
        self.checkpoint()
    }

    /// Resume the queue.
    pub fn resume(&mut self) -> Result<(), String> {
        self.paused = false;
        self.checkpoint()
    }

    /// Set a job's dispatch priority; higher runs first.
    pub fn set_priority(&mut self, id: &str, priority: i32) -> Result<(), String> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        job.priority = priority;
        self.checkpoint()
    }

    /// Remove one job and the actions still pending for it. A running job
    /// cannot be removed.
    pub fn remove(&mut self, id: &str) -> Result<(), String> {
        let job = self
            .jobs
            .get(id)
            .ok_or_else(|| format!("no conversion job {id:?}"))?;
        if job.phase == JobPhase::Running {
            return Err(format!("job {id:?} is running"));
        }
        self.jobs.remove(id);
        self.pending
            .retain(|pending| pending.job.as_deref() != Some(id));
        self.refresh_global_actions();
        self.checkpoint()
    }

    /// Remove every finished job and the actions still pending for them.
    /// Returns how many jobs were removed.
    pub fn clear_finished(&mut self) -> Result<usize, String> {
        let finished: Vec<String> = self
            .jobs
            .iter()
            .filter(|(_, job)| job.phase.terminal())
            .map(|(id, _)| id.clone())
            .collect();
        let count = finished.len();
        for id in &finished {
            self.jobs.remove(id);
            self.pending
                .retain(|pending| pending.job.as_deref() != Some(id));
        }
        self.refresh_global_actions();
        self.checkpoint()?;
        Ok(count)
    }

    /// The post-queue actions that are due and have not been carried out,
    /// in the order they became due.
    pub fn pending_actions(&self) -> Vec<PendingAction> {
        self.pending.clone()
    }

    /// Carry out every due post-queue action and report the result of each.
    ///
    /// A checksum action is executed here: the output file is read and its
    /// digest recomputed against the recorded one. A notification carries the
    /// text to display. A folder action reports one folder per distinct
    /// output directory; a job with no output reports none. A power hook
    /// reports the power action for the platform to perform. The drain is
    /// checkpointed.
    pub fn take_actions(&mut self) -> Result<Vec<DeliveredAction>, String> {
        let due = std::mem::take(&mut self.pending);
        let mut delivered: Vec<DeliveredAction> = Vec::new();
        for pending in due {
            let report = match &pending.action {
                PostAction::None => continue,
                PostAction::Notify => {
                    let (title, detail) = match pending.job.as_deref() {
                        Some(id) => {
                            let job = self
                                .jobs
                                .get(id)
                                .ok_or_else(|| format!("no conversion job {id:?}"))?;
                            let detail = match job.phase {
                                JobPhase::Done => {
                                    let output = job
                                        .output
                                        .as_ref()
                                        .map(|output| output.path.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| "no output".to_owned());
                                    format!("{} converted to {output}", job.source.display())
                                }
                                _ => {
                                    if job.last_error.trim().is_empty() {
                                        format!("{} failed", job.source.display())
                                    } else {
                                        format!("{} failed: {}", job.source.display(), job.last_error)
                                    }
                                }
                            };
                            (job.title.clone(), detail)
                        }
                        None => {
                            let telemetry = self.telemetry();
                            (
                                "conversion queue".to_owned(),
                                format!(
                                    "{} jobs completed, {} failed, {} bytes of output",
                                    telemetry.done, telemetry.failed, telemetry.output_bytes
                                ),
                            )
                        }
                    };
                    ActionReport::Notification { title, detail }
                }
                PostAction::OpenFolder => {
                    let mut folders: Vec<PathBuf> = Vec::new();
                    match pending.job.as_deref() {
                        Some(id) => {
                            let job = self
                                .jobs
                                .get(id)
                                .ok_or_else(|| format!("no conversion job {id:?}"))?;
                            if let Some(output) = &job.output {
                                if let Some(parent) = output.path.parent() {
                                    folders.push(parent.to_path_buf());
                                }
                            }
                        }
                        None => {
                            for job in self.jobs.values() {
                                if job.phase != JobPhase::Done {
                                    continue;
                                }
                                if let Some(output) = &job.output {
                                    if let Some(parent) = output.path.parent() {
                                        let parent = parent.to_path_buf();
                                        if !folders.contains(&parent) {
                                            folders.push(parent);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    folders.sort();
                    // One report per distinct output directory. A job with no
                    // output, or a queue with no finished output, has no
                    // folder to open: the action reports nothing rather than
                    // naming a folder it did not find.
                    if folders.is_empty() {
                        continue;
                    }
                    for path in folders {
                        delivered.push(DeliveredAction {
                            job: pending.job.clone(),
                            report: ActionReport::Folder { path },
                        });
                    }
                    continue;
                }
                PostAction::VerifyChecksum => {
                    // A job-level action reports the one job; a queue-level
                    // action reports every finished output, one report each.
                    let jobs: Vec<&ConversionJob> = match pending.job.as_deref() {
                        Some(id) => self.jobs.get(id).into_iter().collect(),
                        None => self
                            .jobs
                            .values()
                            .filter(|job| job.phase == JobPhase::Done)
                            .collect(),
                    };
                    for job in jobs {
                        delivered.push(self.verify_job(job));
                    }
                    continue;
                }
                PostAction::PowerHook(power) => ActionReport::Power(*power),
            };
            delivered.push(DeliveredAction {
                job: pending.job.clone(),
                report,
            });
        }
        self.checkpoint()?;
        Ok(delivered)
    }

    fn verify_job(&self, job: &ConversionJob) -> DeliveredAction {
        let expected = job
            .output
            .as_ref()
            .map(|output| output.sha256.clone())
            .unwrap_or_default();
        let actual = job
            .output
            .as_ref()
            .and_then(|output| file_checksum(&output.path).ok());
        let matched = actual.is_some() && actual.as_deref() == Some(expected.as_str());
        DeliveredAction {
            job: Some(job.id.clone()),
            report: ActionReport::Checksum(ChecksumReport {
                matched,
                expected,
                actual,
            }),
        }
    }

    /// Queue the post-queue actions of one job that reached a terminal
    /// phase, in the order the job states them.
    fn queue_job_actions(&mut self, id: &str) {
        let Some(job) = self.jobs.get(id) else {
            return;
        };
        if !job.phase.terminal() {
            return;
        }
        for action in &job.post {
            if *action == PostAction::None {
                continue;
            }
            self.pending.push(PendingAction {
                job: Some(id.to_owned()),
                action: action.clone(),
            });
        }
    }

    /// Queue the queue-level actions once every job is terminal and at least
    /// one job has been in the queue.
    fn refresh_global_actions(&mut self) {
        if self.global_actions_taken || self.global_actions.is_empty() {
            return;
        }
        if self.jobs.is_empty() {
            return;
        }
        let drained = self.jobs.values().all(|job| job.phase.terminal());
        if !drained {
            return;
        }
        self.global_actions_taken = true;
        for action in &self.global_actions {
            if *action == PostAction::None {
                continue;
            }
            self.pending.push(PendingAction {
                job: None,
                action: action.clone(),
            });
        }
    }

    /// Write the current state to the checkpoint atomically.
    pub fn checkpoint(&mut self) -> Result<(), String> {
        write_atomic(&self.path, &self.to_json().to_string())
    }

    fn to_json(&self) -> Value {
        json!({
            "format": CHECKPOINT_FORMAT,
            "paused": self.paused,
            "next_id": self.next_id,
            "global_actions": self.global_actions.iter().map(|action| json!(action.id())).collect::<Vec<_>>(),
            "global_actions_taken": self.global_actions_taken,
            "pending": self.pending.iter().map(|pending| json!({
                "job": pending.job,
                "action": pending.action.id(),
            })).collect::<Vec<_>>(),
            "jobs": self.jobs.values().map(job_to_json).collect::<Vec<_>>(),
        })
    }
}

fn validate_digest(digest: &str) -> Result<(), String> {
    let digest = digest.trim();
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("the output checksum is not a sixty-four digit hexadecimal digest".to_owned());
    }
    Ok(())
}

fn empty_queue(path: PathBuf, policy: QueuePolicy) -> ConverterQueue {
    ConverterQueue::empty_queue(path, policy)
}

// ---------------------------------------------------------------------------
// Checkpoint serialization
// ---------------------------------------------------------------------------

/// One job as the neutral JSON the checkpoint and the consumer share.
pub fn job_to_json(job: &ConversionJob) -> Value {
    json!({
        "id": job.id,
        "title": job.title,
        "source": job.source.to_string_lossy(),
        "priority": job.priority,
        "phase": job.phase.as_str(),
        "attempts": job.attempts,
        "enqueued_ms": job.enqueued_ms,
        "active_since_ms": job.active_since_ms,
        "finished_ms": job.finished_ms,
        "retry_after_ms": job.retry_after_ms,
        "last_error": job.last_error,
        "progress": job.progress,
        "facts": facts_to_json(&job.facts),
        "target": target_to_json(&job.target),
        "tags": tags_to_json(&job.tags),
        "post": job.post.iter().map(|action| json!(action.id())).collect::<Vec<_>>(),
        "output": job.output.as_ref().map(|output| json!({
            "path": output.path.to_string_lossy(),
            "size_bytes": output.size_bytes,
            "sha256": output.sha256,
        })),
    })
}

/// The measured facts of a source as the neutral JSON the checkpoint and the
/// consumer share.
pub fn facts_to_json(facts: &SourceMedia) -> Value {
    json!({
        "format": facts.format.id(),
        "video": facts.video.as_ref().map(|video| json!({
            "codec": video.codec.id(),
            "width": video.width,
            "height": video.height,
            "bitrate_kbps": video.bitrate_kbps,
        })),
        "audio": facts.audio.iter().map(|audio| json!({
            "track": audio.track,
            "codec": audio.codec.id(),
            "sample_rate": audio.sample_rate,
            "channels": audio.channels,
            "bitrate_kbps": audio.bitrate_kbps,
        })).collect::<Vec<_>>(),
    })
}

fn target_to_json(target: &TargetProfile) -> Value {
    json!({
        "format": target.format.id(),
        "video": target.video.as_ref().map(|video| json!({
            "codec": video.codec.map(|codec| codec.id()),
            "bitrate_kbps": video.bitrate_kbps,
            "width": video.width,
            "height": video.height,
        })),
        "audio_codec": target.audio_codec.id(),
        "audio_tracks": match &target.audio_tracks {
            AudioSelection::All => json!({ "all": true }),
            AudioSelection::Tracks(tracks) => json!({ "tracks": tracks }),
        },
        "audio_bitrate_kbps": target.audio_bitrate_kbps,
        "sample_rate": target.sample_rate,
        "channels": target.channels,
    })
}

fn tags_to_json(tags: &TagSet) -> Value {
    let mut map = Map::new();
    for (key, value) in tags.iter() {
        map.insert(key.clone(), json!(value));
    }
    Value::Object(map)
}

fn from_checkpoint(text: &str, policy: QueuePolicy) -> Result<ConverterQueue, String> {
    let document: Value =
        serde_json::from_str(text).map_err(|e| format!("parse the checkpoint: {e}"))?;
    let format = document
        .get("format")
        .and_then(Value::as_str)
        .ok_or("the checkpoint carries no format marker")?;
    if format != CHECKPOINT_FORMAT && format != LEGACY_CHECKPOINT_FORMAT {
        return Err(format!(
            "the checkpoint carries the unrecognized format marker {format:?}"
        ));
    }
    let paused = document
        .get("paused")
        .and_then(Value::as_bool)
        .ok_or("the checkpoint carries no pause state")?;
    let next_id = as_u64(document.get("next_id"), "the next identity")?;
    let global_actions = read_actions(document.get("global_actions"))?;
    let global_actions_taken = document
        .get("global_actions_taken")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let pending = read_pending(document.get("pending"))?;
    let jobs_value = document
        .get("jobs")
        .and_then(Value::as_array)
        .ok_or("the checkpoint carries no jobs array")?;
    let mut jobs: BTreeMap<String, ConversionJob> = BTreeMap::new();
    for value in jobs_value {
        let job = job_from_json(value)?;
        if jobs.insert(job.id.clone(), job).is_some() {
            return Err("the checkpoint carries two jobs with one identity".to_owned());
        }
    }
    Ok(ConverterQueue {
        path: PathBuf::new(),
        policy,
        jobs,
        next_id,
        paused,
        global_actions,
        global_actions_taken,
        pending,
    })
}

fn read_actions(value: Option<&Value>) -> Result<Vec<PostAction>, String> {
    let Some(Value::Array(entries)) = value else {
        return Ok(Vec::new());
    };
    let mut actions = Vec::with_capacity(entries.len());
    for entry in entries {
        let id = entry
            .as_str()
            .ok_or("a post-queue action is not a name")?;
        actions.push(PostAction::from_id(id)?);
    }
    Ok(actions)
}

fn read_pending(value: Option<&Value>) -> Result<Vec<PendingAction>, String> {
    let Some(Value::Array(entries)) = value else {
        return Ok(Vec::new());
    };
    let mut pending = Vec::with_capacity(entries.len());
    for entry in entries {
        let job = match entry.get("job") {
            None | Some(Value::Null) => None,
            Some(job) => Some(
                job.as_str()
                    .ok_or("a pending action names no job")?
                    .to_owned(),
            ),
        };
        let action = entry
            .get("action")
            .and_then(Value::as_str)
            .ok_or("a pending action carries no action")?;
        pending.push(PendingAction {
            job,
            action: PostAction::from_id(action)?,
        });
    }
    Ok(pending)
}

fn job_from_json(value: &Value) -> Result<ConversionJob, String> {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .ok_or("a job record carries no identity")?
        .to_owned();
    let title = value
        .get("title")
        .and_then(Value::as_str)
        .ok_or("a job record carries no name")?
        .to_owned();
    let source = PathBuf::from(
        value
            .get("source")
            .and_then(Value::as_str)
            .ok_or("a job record carries no source")?,
    );
    let priority = as_i64(value.get("priority"), "a job's priority")? as i32;
    let phase = JobPhase::from_str(
        value
            .get("phase")
            .and_then(Value::as_str)
            .ok_or("a job record carries no phase")?,
    )?;
    let attempts = as_u64(value.get("attempts"), "a job's attempts")? as u32;
    let enqueued_ms = as_u64(value.get("enqueued_ms"), "a job's enqueue time")?;
    let active_since_ms = optional_u64(value.get("active_since_ms"), "a job's start time")?;
    let finished_ms = optional_u64(value.get("finished_ms"), "a job's finish time")?;
    let retry_after_ms = optional_u64(value.get("retry_after_ms"), "a job's retry deadline")?;
    let last_error = value
        .get("last_error")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let progress = value
        .get("progress")
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let facts = facts_from_json(value.get("facts").ok_or("a job record carries no source facts")?)?;
    let target =
        target_from_json(value.get("target").ok_or("a job record carries no target")?)?;
    let tags = tags_from_json(
        value
            .get("tags")
            .ok_or("a job record carries no tags object")?,
    )?;
    let post = read_actions(value.get("post"))?;
    let output = match value.get("output") {
        None | Some(Value::Null) => None,
        Some(output) => Some(JobOutput {
            path: PathBuf::from(
                output
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("a job output carries no path")?,
            ),
            size_bytes: as_u64(output.get("size_bytes"), "a job output's size")?,
            sha256: output
                .get("sha256")
                .and_then(Value::as_str)
                .ok_or("a job output carries no checksum")?
                .to_owned(),
        }),
    };
    let plan = plan_conversion(&facts, &target)?;
    Ok(ConversionJob {
        id,
        title,
        source,
        facts,
        target,
        tags,
        priority,
        post,
        plan,
        phase,
        attempts,
        enqueued_ms,
        active_since_ms,
        finished_ms,
        retry_after_ms,
        last_error,
        progress,
        output,
    })
}

/// The measured facts the neutral JSON of a source record states.
pub fn facts_from_json(value: &Value) -> Result<SourceMedia, String> {
    let format = MediaFormat::from_id(
        value
            .get("format")
            .and_then(Value::as_str)
            .ok_or("a source record carries no format")?,
    )
    .ok_or("a source record carries an unknown format")?;
    let video = match value.get("video") {
        None | Some(Value::Null) => None,
        Some(video) => Some(VideoStream {
            codec: VideoCodec::from_id(
                video
                    .get("codec")
                    .and_then(Value::as_str)
                    .ok_or("a video stream carries no codec")?,
            )
            .ok_or("a video stream carries an unknown codec")?,
            width: as_u64(video.get("width"), "a video stream's width")? as u32,
            height: as_u64(video.get("height"), "a video stream's height")? as u32,
            bitrate_kbps: optional_u64(video.get("bitrate_kbps"), "a video stream's bitrate")?,
        }),
    };
    let audio_value = value
        .get("audio")
        .and_then(Value::as_array)
        .ok_or("a source record carries no audio array")?;
    let mut audio = Vec::with_capacity(audio_value.len());
    for entry in audio_value {
        audio.push(AudioStream {
            track: as_u64(entry.get("track"), "a sound stream's track")? as u32,
            codec: AudioCodec::from_id(
                entry
                    .get("codec")
                    .and_then(Value::as_str)
                    .ok_or("a sound stream carries no codec")?,
            )
            .ok_or("a sound stream carries an unknown codec")?,
            sample_rate: as_u64(entry.get("sample_rate"), "a sound stream's rate")? as u32,
            channels: as_u64(entry.get("channels"), "a sound stream's channels")? as u32,
            bitrate_kbps: optional_u64(entry.get("bitrate_kbps"), "a sound stream's bitrate")?,
        });
    }
    let facts = SourceMedia { format, video, audio };
    facts.validate()?;
    Ok(facts)
}

/// The target profile the neutral JSON of a job record states.
pub fn target_from_json(value: &Value) -> Result<TargetProfile, String> {
    let format = MediaFormat::from_id(
        value
            .get("format")
            .and_then(Value::as_str)
            .ok_or("a target record carries no format")?,
    )
    .ok_or("a target record carries an unknown format")?;
    let video = match value.get("video") {
        None | Some(Value::Null) => {
            if format.carries_video() {
                Some(VideoTarget {
                    codec: None,
                    bitrate_kbps: None,
                    width: None,
                    height: None,
                })
            } else {
                None
            }
        }
        Some(video) => {
            let (mut width, mut height) = match video.get("resolution") {
                None | Some(Value::Null) => (None, None),
                Some(Value::String(text)) => parse_resolution_text(text)?,
                Some(Value::Array(items)) if items.len() == 2 => {
                    let w = items[0].as_u64().ok_or("a resolution width is not a whole number")?;
                    let h = items[1].as_u64().ok_or("a resolution height is not a whole number")?;
                    (Some(w as u32), Some(h as u32))
                }
                Some(Value::Object(object)) => (
                    optional_u64(object.get("width"), "a resolution width")?.map(|v| v as u32),
                    optional_u64(object.get("height"), "a resolution height")?.map(|v| v as u32),
                ),
                Some(_) => return Err("a video ask carries an unknown resolution".to_owned()),
            };
            if let Some(w) = optional_u64(video.get("width"), "a video ask's width")? {
                width = Some(w as u32);
            }
            if let Some(h) = optional_u64(video.get("height"), "a video ask's height")? {
                height = Some(h as u32);
            }
            Some(VideoTarget {
                codec: match video.get("codec") {
                    None | Some(Value::Null) => None,
                    Some(codec) => Some(
                        VideoCodec::from_id(codec.as_str().ok_or("a video ask carries no codec")?)
                            .ok_or("a video ask carries an unknown codec")?,
                    ),
                },
                bitrate_kbps: optional_u64(video.get("bitrate_kbps"), "a video ask's bitrate")?,
                width,
                height,
            })
        }
    };
    let audio_codec = AudioCodec::from_id(
        value
            .get("audio_codec")
            .and_then(Value::as_str)
            .ok_or("a target record carries no audio codec")?,
    )
    .ok_or("a target record carries an unknown audio codec")?;
    let audio_tracks = match value.get("audio_tracks") {
        Some(Value::Object(selection)) => {
            if selection.get("all").and_then(Value::as_bool) == Some(true) {
                AudioSelection::All
            } else {
                let tracks = selection
                    .get("tracks")
                    .and_then(Value::as_array)
                    .ok_or("a target record carries no audio selection")?;
                let mut numbers = Vec::with_capacity(tracks.len());
                for track in tracks {
                    numbers.push(as_u64(Some(track), "an audio track number")? as u32);
                }
                AudioSelection::Tracks(numbers)
            }
        }
        _ => return Err("a target record carries no audio selection".to_owned()),
    };
    let target = TargetProfile {
        format,
        video,
        audio_codec,
        audio_tracks,
        audio_bitrate_kbps: optional_u64(value.get("audio_bitrate_kbps"), "an audio bitrate")?,
        sample_rate: optional_u64(value.get("sample_rate"), "a sample rate")?
            .map(|rate| rate as u32),
        channels: optional_u64(value.get("channels"), "a channel count")?
            .map(|count| count as u32),
    };
    target.validate()?;
    Ok(target)
}

/// The tag set the neutral JSON of a record states.
pub fn tags_from_json(value: &Value) -> Result<TagSet, String> {
    let Value::Object(entries) = value else {
        return Err("a tags object is not an object".to_owned());
    };
    let mut tags = TagSet::new();
    for (key, entry) in entries {
        tags.insert(
            key.clone(),
            entry
                .as_str()
                .ok_or("a tag value is not a string")?
                .to_owned(),
        );
    }
    Ok(tags)
}

fn as_u64(value: Option<&Value>, what: &str) -> Result<u64, String> {
    value
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{what} is missing or not a whole number"))
}

fn optional_u64(value: Option<&Value>, what: &str) -> Result<Option<u64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(as_u64(Some(value), what)?)),
    }
}

fn parse_resolution_text(text: &str) -> Result<(Option<u32>, Option<u32>), String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok((None, None));
    }
    let (w, h) = trimmed
        .split_once(['x', 'X', '*', '×'])
        .ok_or("a resolution is written WIDTHxHEIGHT")?;
    let width = w
        .trim()
        .parse::<u32>()
        .map_err(|_| "a resolution width is not a whole number")?;
    let height = h
        .trim()
        .parse::<u32>()
        .map_err(|_| "a resolution height is not a whole number")?;
    Ok((Some(width), Some(height)))
}

fn as_i64(value: Option<&Value>, what: &str) -> Result<i64, String> {
    value
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("{what} is missing or not a whole number"))
}

// ---------------------------------------------------------------------------
// The A/B compare preview planner
// ---------------------------------------------------------------------------

/// One window of time on one side of a comparison, named in time, frames and
/// samples. The frame and sample ranges are the indices the window holds:
/// the frame at an instant is the whole number of seconds times the frame
/// rate, truncated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeWindow {
    /// The window start in milliseconds.
    pub start_ms: u64,
    /// The window end in milliseconds.
    pub end_ms: u64,
    /// The first frame index the window holds.
    pub start_frame: u64,
    /// The frame index one past the last frame the window holds.
    pub end_frame: u64,
    /// The first sample index the window holds.
    pub start_sample: u64,
    /// The sample index one past the last sample the window holds.
    pub end_sample: u64,
    /// The sample rate the samples are counted at.
    pub sample_rate: u32,
}

/// One aligned pair of windows: the same programme moment on the source side
/// and on the target side, shifted by the declared offset. A window that does
/// not fit entirely inside both media is reported uncovered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedWindow {
    /// The position of the pair in the plan.
    pub index: u32,
    /// The source window.
    pub source: TimeWindow,
    /// The target window.
    pub target: TimeWindow,
    /// True when the window fits entirely inside both media.
    pub covered: bool,
}

/// The request one A/B compare plan is planned from. The offset shifts the
/// target timeline against the source: a positive offset means the target
/// starts later than the source, as an encoder delay does.
#[derive(Clone, Debug, PartialEq)]
pub struct AbPlanRequest {
    /// The length of the source in milliseconds.
    pub source_duration_ms: u64,
    /// The length of the target in milliseconds.
    pub target_duration_ms: u64,
    /// The shift of the target timeline against the source, in milliseconds.
    pub offset_ms: i64,
    /// The length of one comparison window, in milliseconds.
    pub window_ms: u64,
    /// The spacing between window starts, in milliseconds.
    pub stride_ms: u64,
    /// The source frame rate, in frames per second.
    pub source_frame_rate: f64,
    /// The target frame rate, in frames per second.
    pub target_frame_rate: f64,
    /// The source sample rate, in hertz.
    pub source_sample_rate: u32,
    /// The target sample rate, in hertz.
    pub target_sample_rate: u32,
}

/// One A/B compare plan: the aligned window pairs, how much of the source
/// they cover entirely, and the two media lengths.
#[derive(Clone, Debug, PartialEq)]
pub struct AbPlan {
    /// The aligned window pairs, in start order.
    pub windows: Vec<AlignedWindow>,
    /// The milliseconds of fully covered window time.
    pub covered_ms: u64,
    /// The source length in milliseconds.
    pub source_ms: u64,
    /// The target length in milliseconds.
    pub target_ms: u64,
}

fn frame_at(milliseconds: u64, rate: f64) -> u64 {
    ((milliseconds as f64 / 1000.0) * rate).floor() as u64
}

fn sample_at(milliseconds: u64, rate: u32) -> u64 {
    ((milliseconds as f64 / 1000.0) * rate as f64).floor() as u64
}

/// Plans the A/B compare windows: one pair per stride step across the source
/// timeline, the target window shifted by the declared offset, and the frame
/// and sample ranges of each side. A window is covered only when it fits
/// entirely inside both media. A zero window or stride is an invalid value,
/// not a ceiling, and a rate of zero is not a rate.
pub fn plan_ab_windows(request: &AbPlanRequest) -> Result<AbPlan, String> {
    if request.window_ms == 0 {
        return Err("a comparison window of zero milliseconds is not a window".to_owned());
    }
    if request.stride_ms == 0 {
        return Err("a comparison stride of zero milliseconds is not a stride".to_owned());
    }
    if !request.source_frame_rate.is_finite() || request.source_frame_rate <= 0.0 {
        return Err("the source frame rate must be above zero".to_owned());
    }
    if !request.target_frame_rate.is_finite() || request.target_frame_rate <= 0.0 {
        return Err("the target frame rate must be above zero".to_owned());
    }
    if request.source_sample_rate == 0 {
        return Err("the source sample rate must be above zero".to_owned());
    }
    if request.target_sample_rate == 0 {
        return Err("the target sample rate must be above zero".to_owned());
    }
    if request.source_duration_ms == 0 && request.target_duration_ms == 0 {
        return Err("there is nothing to compare".to_owned());
    }

    let source_duration = request.source_duration_ms;
    // The target length is worked in signed milliseconds so the offset can
    // push a window past either end; the cast is guarded against a length
    // too large for the signed range.
    let target_duration = request.target_duration_ms.min(i64::MAX as u64) as i64;
    let mut windows: Vec<AlignedWindow> = Vec::new();
    let mut covered_ms = 0u64;
    let mut start = 0u64;
    while start < source_duration {
        let source_end = start.saturating_add(request.window_ms).min(source_duration);
        let t_start_raw = (start as i64).saturating_add(request.offset_ms);
        let t_end_raw = t_start_raw.saturating_add(request.window_ms as i64);
        let t_start = t_start_raw.clamp(0, target_duration);
        let t_end = t_end_raw.clamp(t_start, target_duration);
        let covered = start.saturating_add(request.window_ms) <= source_duration
            && t_start_raw >= 0
            && t_end_raw <= target_duration;
        if covered {
            covered_ms = covered_ms.saturating_add(request.window_ms);
        }
        windows.push(AlignedWindow {
            index: windows.len() as u32,
            source: TimeWindow {
                start_ms: start,
                end_ms: source_end,
                start_frame: frame_at(start, request.source_frame_rate),
                end_frame: frame_at(source_end, request.source_frame_rate),
                start_sample: sample_at(start, request.source_sample_rate),
                end_sample: sample_at(source_end, request.source_sample_rate),
                sample_rate: request.source_sample_rate,
            },
            target: TimeWindow {
                start_ms: t_start as u64,
                end_ms: t_end as u64,
                start_frame: frame_at(t_start as u64, request.target_frame_rate),
                end_frame: frame_at(t_end as u64, request.target_frame_rate),
                start_sample: sample_at(t_start as u64, request.target_sample_rate),
                end_sample: sample_at(t_end as u64, request.target_sample_rate),
                sample_rate: request.target_sample_rate,
            },
            covered,
        });
        start = start.saturating_add(request.stride_ms);
    }
    Ok(AbPlan {
        windows,
        covered_ms,
        source_ms: source_duration,
        target_ms: request.target_duration_ms,
    })
}

/// One decoded clip of a comparison: the picture and the sound the A/B
/// metrics are measured over, and the bitrate the clip reports.
#[derive(Clone, Debug, PartialEq)]
pub struct AbClip {
    /// The bitrate the clip reports, in bits per second.
    pub bitrate_bps: u64,
    /// The picture width in pixels.
    pub width: usize,
    /// The picture height in pixels.
    pub height: usize,
    /// The luma plane, row by row.
    pub luma: Vec<u8>,
    /// The interleaved sound samples.
    pub samples: Vec<f64>,
    /// The channel count the samples are interleaved at.
    pub channels: usize,
    /// The sample rate in hertz.
    pub sample_rate: u32,
}

/// The measured difference between two aligned clips.
#[derive(Clone, Debug, PartialEq)]
pub struct AbMetrics {
    /// The bitrate difference, target minus source, in bits per second.
    pub bitrate_delta_bps: f64,
    /// The peak signal to noise ratio of the two pictures, in decibels.
    /// Infinite when the pictures are identical.
    pub psnr_db: f64,
    /// The structural similarity of the two luma planes.
    pub ssim: f64,
    /// The loudness difference, target minus source, in loudness units.
    pub loudness_delta_lu: f64,
}

/// An A/B comparison: the aligned window plan and the measured difference of
/// the two clips.
#[derive(Clone, Debug, PartialEq)]
pub struct AbComparison {
    /// The aligned window plan.
    pub plan: AbPlan,
    /// The measured difference of the two clips.
    pub metrics: AbMetrics,
}

/// Plan an A/B comparison and measure the two clips over it.
pub fn compare_ab(
    request: &AbPlanRequest,
    source: &AbClip,
    target: &AbClip,
) -> Result<AbComparison, String> {
    let plan = plan_ab_windows(request)?;
    let metrics = compare_clips(source, target)?;
    Ok(AbComparison { plan, metrics })
}

/// Measure the difference between two aligned clips: the bitrate difference,
/// the peak signal to noise ratio of the pictures, the structural similarity
/// of the luma planes, and the difference of the gated loudness measurements
/// of the sound.
///
/// The two clips must describe the same programme moment: the same picture
/// geometry and the same number of samples, interleaved at the same channel
/// count. The sample rates may differ, because loudness is measured at each
/// clip's own rate. A clip that carries no sound at all has no loudness, and
/// a comparison of one silent clip against one that carries sound is refused
/// rather than reported as an infinite difference.
pub fn compare_clips(source: &AbClip, target: &AbClip) -> Result<AbMetrics, String> {
    if source.width == 0 || source.height == 0 || target.width == 0 || target.height == 0 {
        return Err("a comparison picture must have a width and a height above zero".to_owned());
    }
    if source.width != target.width || source.height != target.height {
        return Err("the two clips do not have the same picture geometry".to_owned());
    }
    let pixels = source.width * source.height;
    if source.luma.len() != pixels || target.luma.len() != pixels {
        return Err("a luma plane does not hold its picture".to_owned());
    }
    if source.channels == 0 || target.channels == 0 {
        return Err("a clip needs at least one channel".to_owned());
    }
    if source.channels != target.channels {
        return Err("the two clips do not have the same channel count".to_owned());
    }
    if source.samples.is_empty() || target.samples.is_empty() {
        return Err("the two clips do not hold sound to compare".to_owned());
    }
    if source.samples.len() % source.channels != 0 || target.samples.len() % target.channels != 0 {
        return Err("the samples do not form whole frames".to_owned());
    }
    if source.samples.len() != target.samples.len() {
        return Err("the two clips do not hold the same number of samples".to_owned());
    }

    let bitrate_delta_bps = target.bitrate_bps as f64 - source.bitrate_bps as f64;
    let psnr_db = psnr_db(&source.luma, &target.luma);
    let ssim = ssim(&source.luma, &target.luma, source.width, source.height);
    let source_loudness = loudness_lufs(&source.samples, source.channels, source.sample_rate)?;
    let target_loudness = loudness_lufs(&target.samples, target.channels, target.sample_rate)?;
    let loudness_delta_lu = match (source_loudness, target_loudness) {
        (Some(source), Some(target)) => target - source,
        (None, None) => 0.0,
        _ => {
            return Err(
                "one clip is silent and the other carries sound; the loudness difference is not defined".to_owned(),
            )
        }
    };
    Ok(AbMetrics {
        bitrate_delta_bps,
        psnr_db,
        ssim,
        loudness_delta_lu,
    })
}

/// The peak signal to noise ratio of the difference between two luma planes,
/// in decibels. The ratio is infinite when the planes are identical.
pub fn psnr_db(source: &[u8], target: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    for (a, b) in source.iter().zip(target.iter()) {
        let difference = f64::from(*a) - f64::from(*b);
        sum += difference * difference;
    }
    let root = (sum / source.len() as f64).sqrt();
    if root <= 0.0 {
        return f64::INFINITY;
    }
    20.0 * (255.0f64 / root).log10()
}

/// The structural similarity of two luma planes.
///
/// The windows are eight by eight with a step of four, the constants are the
/// ones of Wang and his co-authors, and the result is the mean over every
/// window. A plane smaller than one measurement window reports zero.
pub fn ssim(reference: &[u8], test: &[u8], width: usize, height: usize) -> f64 {
    const C1: f64 = (0.01f64 * 255.0) * (0.01f64 * 255.0);
    const C2: f64 = (0.03f64 * 255.0) * (0.03f64 * 255.0);
    if reference.len() != test.len() || width < 8 || height < 8 {
        return 0.0;
    }
    let mut total = 0.0;
    let mut count = 0usize;
    let mut by = 0usize;
    while by + 8 <= height {
        let mut bx = 0usize;
        while bx + 8 <= width {
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_xx = 0.0;
            let mut sum_yy = 0.0;
            let mut sum_xy = 0.0;
            for y in by..by + 8 {
                for x in bx..bx + 8 {
                    let a = f64::from(reference[y * width + x]);
                    let b = f64::from(test[y * width + x]);
                    sum_x += a;
                    sum_y += b;
                    sum_xx += a * a;
                    sum_yy += b * b;
                    sum_xy += a * b;
                }
            }
            let n = 64.0;
            let mu_x = sum_x / n;
            let mu_y = sum_y / n;
            let var_x = (sum_xx / n) - mu_x * mu_x;
            let var_y = (sum_yy / n) - mu_y * mu_y;
            let cov = (sum_xy / n) - mu_x * mu_y;
            let numerator = (2.0 * mu_x * mu_y + C1) * (2.0 * cov + C2);
            let denominator = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            total += numerator / denominator;
            count += 1;
            bx += 4;
        }
        by += 4;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

// ---------------------------------------------------------------------------
// Loudness measurement
// ---------------------------------------------------------------------------

/// The high shelf of the loudness weighting: the published corner, resonance
/// and gain of the recommendation.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The low-frequency removal of the loudness weighting: the published corner
/// and resonance.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The offset every loudness reading carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The weight a surround channel carries in a loudness measurement.
const SURROUND_WEIGHT: f64 = 1.41;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the gated average.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The published coefficients of the weighting filter at forty-eight kHz.
/// The derived coefficients at any other rate are close to these but not
/// exact, so the published pair is held for the rate it was published at.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];
const PUBLISHED_RUMBLE: [f64; 5] = [
    1.0,
    -2.0,
    1.0,
    -1.99004745483398,
    0.99007225036621,
];

/// One two-pole section of the weighting filter, in direct form one.
struct TwoPole {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl TwoPole {
    fn new(coefficients: [f64; 5]) -> Self {
        Self {
            b0: coefficients[0],
            b1: coefficients[1],
            b2: coefficients[2],
            a1: coefficients[3],
            a2: coefficients[4],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The coefficients of the high shelf at one sample rate: the published
/// analog shelf, bilinear-transformed with the corner prewarped onto the
/// digital frequency.
fn shelf_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * SHELF_CUTOFF / sample_rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The coefficients of the low-frequency removal at one sample rate. The
/// published filter holds a double zero at zero frequency, so the numerator
/// is held and only the poles come from the bilinear transform.
fn rumble_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * RUMBLE_CUTOFF / sample_rate).tan();
    let share = tangent / RUMBLE_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        1.0,
        -2.0,
        1.0,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The weighting filter coefficients at one sample rate. The published pair
/// is held at forty-eight kHz; every other rate is derived from the published
/// constants.
fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == 48000 {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = sample_rate as f64;
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// The K-weighting filter: the high shelf followed by the low-frequency
/// removal.
struct KWeighting {
    shelf: TwoPole,
    rumble: TwoPole,
}

impl KWeighting {
    fn new(sample_rate: u32) -> Self {
        let (shelf, rumble) = k_weighting_coefficients(sample_rate);
        Self {
            shelf: TwoPole::new(shelf),
            rumble: TwoPole::new(rumble),
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The part one channel plays in a measurement, by the number of channels the
/// soundtrack carries. A front channel counts once, a surround channel counts
/// at the published surround weight and the low-frequency effects channel
/// counts not at all.
fn measurement_weights(channels: usize) -> Vec<f64> {
    match channels {
        1 => vec![1.0],
        2 => vec![1.0, 1.0],
        3 => vec![1.0, 1.0, 0.0],
        4 => vec![1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        6 => vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        _ => vec![1.0; channels],
    }
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * mean_square.log10()
}

/// The two-stage gate of the integrated loudness.
///
/// The absolute gate drops every block below the published floor. The
/// relative gate sits ten loudness units below the average of the survivors,
/// and every block below it is dropped too. What survives is averaged.
fn gated_integrated(groups: &[f64]) -> Option<f64> {
    let passing: Vec<f64> = groups
        .iter()
        .copied()
        .filter(|&mean_square| loudness_of(mean_square) >= ABSOLUTE_GATE)
        .collect();
    if passing.is_empty() {
        return None;
    }
    let mean = passing.iter().sum::<f64>() / passing.len() as f64;
    let gate = loudness_of(mean) - RELATIVE_GATE_STEP;
    let kept: Vec<f64> = passing
        .into_iter()
        .filter(|&mean_square| loudness_of(mean_square) >= gate)
        .collect();
    if kept.is_empty() {
        return None;
    }
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    Some(loudness_of(mean))
}

/// Measure the gated integrated loudness of one interleaved soundtrack, in
/// loudness units.
///
/// The measurement follows the published recommendation for the K-weighting
/// filter and the two-stage gating of the integrated loudness: every channel
/// is weighted, the weighted mean squares are combined over tenth-of-a-second
/// blocks, the blocks are gated, and the survivors are averaged. A soundtrack
/// whose every block falls below the absolute gate is silent and reads no
/// loudness.
pub fn loudness_lufs(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
) -> Result<Option<f64>, String> {
    if channels == 0 {
        return Err("a soundtrack needs at least one channel".to_owned());
    }
    if sample_rate < 8000 {
        return Err(format!(
            "a sample rate of {sample_rate} hertz is too low to measure"
        ));
    }
    if samples.is_empty() {
        return Err("the soundtrack is empty".to_owned());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "{} samples do not form whole frames of {channels} channels",
            samples.len()
        ));
    }
    let weights = measurement_weights(channels);
    let frames = samples.len() / channels;
    let block_len = (sample_rate as usize / 10).max(1);
    let mut weighting = KWeighting::new(sample_rate);
    let mut sums = vec![0.0f64; channels];
    let mut counts = vec![0usize; channels];
    let mut combined: Vec<f64> = Vec::new();
    for frame in 0..frames {
        for channel in 0..channels {
            let value = samples[frame * channels + channel];
            let weighted = weighting.process(value);
            sums[channel] += weighted * weighted;
            counts[channel] += 1;
        }
        if counts[0] == block_len {
            let mut block = 0.0;
            for channel in 0..channels {
                block += weights[channel] * sums[channel] / counts[channel] as f64;
                sums[channel] = 0.0;
                counts[channel] = 0;
            }
            combined.push(block);
        }
    }
    if counts[0] > 0 {
        let mut block = 0.0;
        for channel in 0..channels {
            block += weights[channel] * sums[channel] / counts[channel] as f64;
        }
        combined.push(block);
    }
    // Group the tenth-of-a-second blocks into four-tenths-of-a-second gate
    // blocks. A trailing partial group is averaged over the blocks it holds.
    let mut groups: Vec<f64> = Vec::new();
    let mut chunk: Vec<f64> = Vec::with_capacity(4);
    for &mean_square in &combined {
        chunk.push(mean_square);
        if chunk.len() == 4 {
            groups.push(chunk.iter().sum::<f64>() / 4.0);
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        groups.push(chunk.iter().sum::<f64>() / chunk.len() as f64);
    }
    Ok(gated_integrated(&groups))
}
