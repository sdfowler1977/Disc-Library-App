//! The multichannel sound stems the ingest pre-work writes.
//!
//! A stem is one sound track of the source, cut against the picture
//! timeline so that a sample at the start of a stem is the sample that
//! belongs with the first picture of the mezzanine.
//!
//! Audio is decoded, timeline-aligned at exact media-tick / sample precision,
//! and written to MOV renditions and 24-bit WAV stems in bounded streaming
//! chunks governed by the active R16 memory budget.

use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::media_pipeline::aac_lc::{self, AacLcStreamDecoder};
use crate::media_pipeline::ac3::Ac3StreamDecoder;
use crate::media_pipeline::mp2::{self, Mp2Decoder};
use crate::media_pipeline::mp4::{
    read_sample_into, read_tracks, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth, PcmFormat,
    PcmOrder,
};
use crate::memory_budget::{BudgetPolicy, DispatchLease, ResourceMode};

use super::cfr;
use super::legacy_source::{detect_ingest_kind, IngestSourceKind, LegacyAudioStream, LegacyIndex};
use super::mkv_source::{
    read_frame_into, read_frame_slice_into, IndexedMkvFrame, IndexedMkvTrack, MkvIndex,
};
use super::{IngestRequest, R};

/// Default streaming block length in audio frames per channel.
///
/// Matches `Mp4Writer::write_pcm_samples`'s 4096-frame packetisation so MOV
/// sample framing stays identical while keeping per-track working memory to
/// O(channels) (~320 KiB for 8 channels even on 4h+ long-form tracks).
pub const STREAM_BLOCK_FRAMES: usize = 4_096;

/// Smallest streaming block length when headroom under a tight configured
/// Standard/Performance ceiling is small.
const MIN_STREAM_BLOCK_FRAMES: usize = 256;

/// How the stems are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StemLayout {
    /// One file per sound track, keeping every channel of that track.
    Track,
    /// One file per channel of every sound track.
    Channel,
}

impl StemLayout {
    /// The catalog key of the layout.
    pub fn key(self) -> &'static str {
        match self {
            Self::Track => "track",
            Self::Channel => "channel",
        }
    }

    /// The name of the layout as it is shown.
    pub fn label(self) -> &'static str {
        match self {
            Self::Track => "One file per sound track",
            Self::Channel => "One file per channel",
        }
    }
}

/// Read a layout name, or explain why it cannot be read.
pub fn resolve_layout(raw: Option<&str>) -> R<Option<StemLayout>> {
    match raw {
        None => Ok(None),
        Some(text) => match text.trim().to_ascii_lowercase().as_str() {
            "track" | "tracks" => Ok(Some(StemLayout::Track)),
            "channel" | "channels" => Ok(Some(StemLayout::Channel)),
            other => Err(format!(
                "premiere_ingest: unknown stem layout {other:?}; expected track or channel"
            )),
        },
    }
}

/// The layouts the ingest pre-work offers.
pub fn layout_catalog() -> Value {
    json!([
        {
            "key": "track",
            "label": "One file per sound track",
            "note": "Every channel of the track stays in one file, which is what an editor wants from a multichannel stem.",
        },
        {
            "key": "channel",
            "label": "One file per channel",
            "note": "Every channel is written on its own, which is what a mix or a re-record wants.",
        }
    ])
}

// ---------------------------------------------------------------------------
// Exact rational media-tick / sample-precision AV start alignment (F6)
// ---------------------------------------------------------------------------

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rational {
    num: i128,
    den: i128,
}

impl Rational {
    fn from_ticks(ticks: u64, scale: u32) -> Self {
        if ticks == 0 || scale == 0 {
            return Self { num: 0, den: 1 };
        }
        let n = u128::from(ticks);
        let d = u128::from(scale);
        let g = gcd_u128(n, d);
        Self {
            num: (n / g) as i128,
            den: (d / g) as i128,
        }
    }

    fn sub(self, other: Self) -> Self {
        let g = gcd_u128(self.den as u128, other.den as u128) as i128;
        let a_scale = other.den / g;
        let b_scale = self.den / g;
        let num = self.num * a_scale - other.num * b_scale;
        let den = (self.den / g) * other.den;
        if num == 0 {
            return Self { num: 0, den: 1 };
        }
        let g2 = gcd_u128(num.unsigned_abs(), den as u128) as i128;
        Self {
            num: num / g2,
            den: den / g2,
        }
    }

    fn round_scaled(self, scale: u32) -> i64 {
        let scaled = self.num * i128::from(scale.max(1));
        let half = self.den / 2;
        let rounded = if scaled >= 0 {
            (scaled + half) / self.den
        } else {
            -((-scaled + half) / self.den)
        };
        rounded.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }
}

/// Compute the exact source audio-to-picture start offset in audio samples
/// using full rational media-tick / edit-list precision without intermediate
/// millisecond rounding.
///
/// Positive return values mean audio starts later than picture (insert leading
/// silence); negative values mean audio starts earlier than picture (drop
/// leading audio samples).
pub fn exact_offset_samples(
    audio_delay_ticks: u64,
    audio_delay_scale: u32,
    audio_media_start: u64,
    audio_media_scale: u32,
    video_delay_ticks: u64,
    video_delay_scale: u32,
    sample_rate: u32,
) -> i64 {
    let audio_delay = Rational::from_ticks(audio_delay_ticks, audio_delay_scale);
    let video_delay = Rational::from_ticks(video_delay_ticks, video_delay_scale);
    let media_trim = Rational::from_ticks(audio_media_start, audio_media_scale);
    audio_delay
        .sub(video_delay)
        .sub(media_trim)
        .round_scaled(sample_rate)
}

/// Compute the rounded millisecond representation of the exact AV offset for
/// human-readable status/stem reports.
pub fn exact_offset_ms(
    audio_delay_ticks: u64,
    audio_delay_scale: u32,
    audio_media_start: u64,
    audio_media_scale: u32,
    video_delay_ticks: u64,
    video_delay_scale: u32,
) -> i64 {
    let audio_delay = Rational::from_ticks(audio_delay_ticks, audio_delay_scale);
    let video_delay = Rational::from_ticks(video_delay_ticks, video_delay_scale);
    let media_trim = Rational::from_ticks(audio_media_start, audio_media_scale);
    audio_delay
        .sub(video_delay)
        .sub(media_trim)
        .round_scaled(1_000)
}

// ---------------------------------------------------------------------------
// R16 memory budget helpers (F2)
// ---------------------------------------------------------------------------

/// Compute the bounded working-set bytes required to stream-decode, align, and
/// write one audio track in `block_frames`-frame chunks.
pub fn audio_streaming_working_bytes(
    channels: usize,
    block_frames: usize,
    layout: Option<StemLayout>,
    movie_count: usize,
    packet_bytes: usize,
) -> u64 {
    let ch = channels.max(1) as u64;
    let frames = block_frames.max(1) as u64;
    // TimelineAligner pending buffer + decoded interleaved chunk buffer (f32).
    let pcm_buffers = frames
        .saturating_mul(ch)
        .saturating_mul(4)
        .saturating_mul(2);
    // MOV PCM encoding scratch (up to 3 bytes/sample).
    let mov_scratch = if movie_count > 0 {
        frames.saturating_mul(ch).saturating_mul(3)
    } else {
        0
    };
    // Streaming 24-bit WAV staging buffers.
    let wav_buffers = match layout {
        Some(StemLayout::Track) => frames.saturating_mul(ch).saturating_mul(3),
        Some(StemLayout::Channel) => frames.saturating_mul(3).saturating_mul(2),
        None => 0,
    };
    // Compressed packet buffer + stateful decoder overlap-add (~64 KiB).
    pcm_buffers
        .saturating_add(mov_scratch)
        .saturating_add(wav_buffers)
        .saturating_add(packet_bytes as u64)
        .saturating_add(64 * 1024)
}

/// Reserve `host_bytes` against `policy` in Standard/Performance modes while
/// lifting software budget caps in YOLO mode (R16).
pub(super) fn reserve_for_policy(
    policy: &BudgetPolicy,
    host_bytes: u64,
    context: &str,
) -> R<Option<DispatchLease>> {
    if policy.mode.is_yolo() {
        return Ok(None);
    }
    let ceiling = policy.system_ceiling();
    if host_bytes > ceiling {
        return Err(format!(
            "premiere_ingest: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if host_bytes != 0
        && policy.capacity.system_available != 0
        && host_bytes > policy.capacity.system_available
    {
        return Err(format!(
            "premiere_ingest: {context} requires {host_bytes} bytes which exceeds currently available memory ({} bytes)",
            policy.capacity.system_available
        ));
    }
    // When a per-request Performance mode is more permissive than the process's
    // Standard default, do not let `shared_config()` silently clamp it down to
    // Standard's 50% ceiling; still record a ledger lease whenever it fits.
    match crate::memory_budget::reserve_dispatch(policy, host_bytes, None) {
        Ok(lease) => Ok(Some(lease)),
        Err(err) => {
            let shared_mode = crate::memory_budget::shared_config().mode;
            if policy.mode == ResourceMode::Performance
                && shared_mode == ResourceMode::Standard
                && host_bytes <= ceiling
            {
                Ok(None)
            } else {
                Err(format!(
                    "premiere_ingest: {context} exceeds {} memory budget: {err}",
                    policy.mode.key()
                ))
            }
        }
    }
}

fn negotiate_audio_stream_reservation(
    policy: &BudgetPolicy,
    channels: usize,
    layout: Option<StemLayout>,
    movie_count: usize,
    packet_bytes: usize,
) -> R<(usize, Option<DispatchLease>)> {
    let mut candidates: Vec<usize> = vec![STREAM_BLOCK_FRAMES];
    if movie_count == 0 {
        candidates.push(1_024);
        candidates.push(MIN_STREAM_BLOCK_FRAMES);
    }
    let mut last_err = String::new();
    for block_frames in candidates {
        let working = audio_streaming_working_bytes(
            channels,
            block_frames,
            layout,
            movie_count,
            packet_bytes,
        );
        match reserve_for_policy(policy, working, "audio streaming") {
            Ok(lease) => return Ok((block_frames, lease)),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

/// One decoded sound track of the source.
#[derive(Debug, Clone)]
pub struct DecodedTrack {
    /// The track name as the container carries it.
    pub name: String,
    /// The language code, such as `eng`.
    pub language: String,
    /// The sound codec the track was coded in.
    pub codec: String,
    /// Preserve integer precision when writing a MOV rendition.
    pub depth: PcmDepth,
    /// The rate the sound was recorded at.
    pub sample_rate: u32,
    /// The number of channels.
    pub channels: usize,
    /// Exact start delay numerator in `start_delay_timescale` ticks.
    pub start_delay_ticks: u64,
    /// Clock (ticks per second) for `start_delay_ticks`.
    pub start_delay_timescale: u32,
    /// First presented media tick (edit-list trim or codec delay) in `media_timescale`.
    pub media_start_ticks: u64,
    /// Clock (ticks per second) for `media_start_ticks`.
    pub media_timescale: u32,
    /// How far the sound starts after the beginning of the file.
    pub start_delay_ms: u64,
    /// The samples of every channel, one plane per channel.
    pub planes: Vec<Vec<f32>>,
}

impl DecodedTrack {
    /// The language code as the container writes it.
    pub fn language_code(&self) -> [u8; 3] {
        language_bytes(&self.language)
    }

    /// The number of samples every channel holds.
    pub fn sample_count(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    /// The samples of the track on the picture's timeline, aligned by an exact
    /// sample offset (positive inserts leading silence; negative drops leading
    /// source samples).
    pub fn on_picture_timeline_samples(
        &self,
        offset_samples: i64,
        samples_per_channel: usize,
    ) -> Vec<f32> {
        let channels = self.channels.max(1);
        let mut out = vec![0.0f32; samples_per_channel * channels];
        let silence = offset_samples.max(0) as usize;
        let source_start = (-offset_samples).max(0) as usize;
        let copy = samples_per_channel.saturating_sub(silence);

        for channel in 0..channels {
            let plane = self.planes.get(channel).map(Vec::as_slice).unwrap_or(&[]);
            for index in 0..copy {
                let source = source_start + index;
                if source >= plane.len() {
                    break;
                }
                let target = (silence + index) * channels + channel;
                if target < out.len() {
                    out[target] = plane[source];
                }
            }
        }
        out
    }

    /// The samples of the track on the picture's timeline using a millisecond
    /// offset (retained for backwards compatibility; prefer
    /// `on_picture_timeline_samples` for exact media-tick / sample precision).
    pub fn on_picture_timeline(&self, offset_ms: i64, samples_per_channel: usize) -> Vec<f32> {
        let offset_samples = (i128::from(offset_ms) * i128::from(self.sample_rate.max(1))
            + if offset_ms >= 0 { 500 } else { -500 })
            / 1_000;
        self.on_picture_timeline_samples(offset_samples as i64, samples_per_channel)
    }
}

fn language_bytes(language: &str) -> [u8; 3] {
    let bytes = language.as_bytes();
    if bytes.len() >= 3 && bytes.iter().all(|byte| byte.is_ascii_alphabetic()) {
        [
            bytes[0].to_ascii_lowercase(),
            bytes[1].to_ascii_lowercase(),
            bytes[2].to_ascii_lowercase(),
        ]
    } else {
        *b"und"
    }
}

// ---------------------------------------------------------------------------
// Bounded full-track decode helper (guarded by R16 memory budget)
// ---------------------------------------------------------------------------

/// Decode every sound track of a source file (QuickTime/MP4 or Matroska) into
/// memory while enforcing the active R16 memory budget ceiling.
pub fn decode_tracks(path: &Path) -> R<Vec<DecodedTrack>> {
    let policy = crate::memory_budget::shared_system_policy();
    decode_tracks_with_policy(path, &policy)
}

/// Decode every sound track of a source file into memory against an explicit
/// `BudgetPolicy`, refusing cleanly if full-track materialization would exceed
/// the policy's ceiling.
pub fn decode_tracks_with_policy(path: &Path, policy: &BudgetPolicy) -> R<Vec<DecodedTrack>> {
    let mkv_limit = super::resolve_mkv_metadata_limit(policy.mode, None);
    decode_tracks_with_policy_and_limit(path, policy, mkv_limit)
}

/// Decode every sound track of a source file into memory against an explicit
/// `BudgetPolicy` and Matroska metadata read limit.
pub fn decode_tracks_with_policy_and_limit(
    path: &Path,
    policy: &BudgetPolicy,
    mkv_metadata_limit_bytes: Option<u64>,
) -> R<Vec<DecodedTrack>> {
    let kind = detect_ingest_kind(path)?;
    match kind {
        IngestSourceKind::Mp4 => {
            let tracks = read_tracks(path)?;
            let mut file =
                File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
            let mut decoded = Vec::new();
            let mut accumulated_bytes = 0u64;
            for track in tracks.iter().filter(|track| track.is_audio()) {
                let mut stream = Mp4AudioStream::open(track, path)?;
                let tr = collect_stream_within_budget(
                    &mut file,
                    &mut stream,
                    policy,
                    &mut accumulated_bytes,
                )?;
                decoded.push(tr);
            }
            Ok(decoded)
        }
        IngestSourceKind::Matroska => {
            let index = MkvIndex::open_with_limit(path, mkv_metadata_limit_bytes)?;
            let mut file =
                File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
            let mut decoded = Vec::new();
            let mut accumulated_bytes = 0u64;
            for track in index.audio_tracks() {
                let frames = index.track_frames(track.track_number);
                let mut stream = MkvAudioStream::open(track, frames, path)?;
                let tr = collect_stream_within_budget(
                    &mut file,
                    &mut stream,
                    policy,
                    &mut accumulated_bytes,
                )?;
                decoded.push(tr);
            }
            Ok(decoded)
        }
        legacy => {
            let index = LegacyIndex::open(path, legacy)?;
            let mut file =
                File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
            let mut decoded = Vec::new();
            let mut accumulated_bytes = 0u64;
            for idx in 0..index.audio_track_count() {
                let mut stream = LegacyAudioStream::open(&index, idx, path, &mut file)?;
                let tr = collect_stream_within_budget(
                    &mut file,
                    &mut stream,
                    policy,
                    &mut accumulated_bytes,
                )?;
                decoded.push(tr);
            }
            Ok(decoded)
        }
    }
}

fn collect_stream_within_budget<S: AudioChunkStream>(
    file: &mut File,
    stream: &mut S,
    policy: &BudgetPolicy,
    accumulated_bytes: &mut u64,
) -> R<DecodedTrack> {
    let meta = stream.metadata();
    let channels = meta.channels.max(1);
    let mut planes = vec![Vec::<f32>::new(); channels];
    let mut chunk = Vec::<f32>::new();
    let ceiling = policy.system_ceiling();
    while stream.next_chunk(file, &mut chunk)? {
        let added_bytes = (chunk.len() as u64).saturating_mul(4);
        let next_total = accumulated_bytes.saturating_add(added_bytes);
        if !policy.mode.is_yolo() && next_total > ceiling {
            return Err(format!(
                "premiere_ingest: decoding full audio track {:?} exceeds the {} memory ceiling ({next_total} > {ceiling} bytes)",
                meta.name,
                policy.mode.key()
            ));
        }
        let per_ch = chunk.len() / channels;
        for plane in &mut planes {
            plane
                .try_reserve(per_ch)
                .map_err(|_| "premiere_ingest: unable to allocate audio sample plane".to_owned())?;
        }
        for (idx, &sample) in chunk.iter().enumerate() {
            planes[idx % channels].push(sample);
        }
        *accumulated_bytes = next_total;
        chunk.clear();
    }
    let meta = stream.metadata();
    Ok(DecodedTrack {
        name: meta.name,
        language: meta.language,
        codec: meta.codec,
        depth: meta.depth,
        sample_rate: meta.sample_rate.max(1),
        channels: meta.channels.max(1),
        start_delay_ticks: meta.start_delay_ticks,
        start_delay_timescale: meta.start_delay_timescale,
        media_start_ticks: meta.media_start_ticks,
        media_timescale: meta.media_timescale,
        start_delay_ms: meta.start_delay_ms,
        planes,
    })
}

// ---------------------------------------------------------------------------
// Streaming audio decoders (MP4/MOV & Matroska)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) struct AudioTrackMeta {
    pub name: String,
    pub language: String,
    pub codec: String,
    pub depth: PcmDepth,
    pub sample_rate: u32,
    pub channels: usize,
    pub start_delay_ticks: u64,
    pub start_delay_timescale: u32,
    pub media_start_ticks: u64,
    pub media_timescale: u32,
    pub start_delay_ms: u64,
    pub max_packet_bytes: usize,
}

pub(super) trait AudioChunkStream {
    fn metadata(&self) -> AudioTrackMeta;
    /// Decode the next bounded chunk of interleaved `f32` samples into `out`.
    /// Returns `Ok(true)` if samples were produced, or `Ok(false)` at EOF.
    fn next_chunk(&mut self, file: &mut File, out: &mut Vec<f32>) -> R<bool>;
}

enum Mp4AudioDecoderKind {
    Pcm {
        format: PcmFormat,
        channels: usize,
        frame_bytes: usize,
        sample_idx: usize,
        byte_offset_in_sample: usize,
    },
    Aac {
        decoder: AacLcStreamDecoder,
        sample_idx: usize,
    },
    Ac3 {
        decoder: Ac3StreamDecoder,
        sample_idx: usize,
        finished: bool,
    },
    Mp2 {
        decoder: Mp2Decoder,
        pending: Vec<u8>,
        sample_idx: usize,
    },
    Mp3 {
        sample_idx: usize,
        path: PathBuf,
    },
}

struct Mp4AudioStream<'a> {
    track: &'a Mp4Track,
    meta: AudioTrackMeta,
    kind: Mp4AudioDecoderKind,
    packet: Vec<u8>,
}

impl<'a> Mp4AudioStream<'a> {
    fn open(track: &'a Mp4Track, path: &Path) -> R<Self> {
        let name = if track.name.trim().is_empty() {
            format!("Sound track {}", String::from_utf8_lossy(&track.language))
        } else {
            track.name.clone()
        };
        let language = String::from_utf8_lossy(&track.language).to_string();
        let max_packet_bytes = track.sizes.iter().copied().max().unwrap_or(0) as usize;
        let media_timescale = if track.timescale > 0 {
            track.timescale
        } else {
            track.sample_rate.max(1)
        };

        if track.is_ac3 {
            let sr = if track.sample_rate == 0 {
                48_000
            } else {
                track.sample_rate
            };
            let ch = usize::from(track.channels.max(1));
            let meta = AudioTrackMeta {
                name,
                language,
                codec: "ac-3".to_owned(),
                depth: PcmDepth::Bits16,
                sample_rate: sr,
                channels: ch,
                start_delay_ticks: track.start_delay_ticks,
                start_delay_timescale: track.start_delay_timescale,
                media_start_ticks: track.media_start,
                media_timescale,
                start_delay_ms: track.start_delay_ms,
                max_packet_bytes: max_packet_bytes.min(64 * 1024),
            };
            return Ok(Self {
                track,
                meta,
                kind: Mp4AudioDecoderKind::Ac3 {
                    decoder: Ac3StreamDecoder::new(),
                    sample_idx: 0,
                    finished: false,
                },
                packet: Vec::new(),
            });
        }

        if let Some(format) = track.pcm {
            let channels = usize::from(track.channels.max(1));
            let width = usize::from(format.depth.bits() / 8);
            let frame_bytes = channels * width;
            let meta = AudioTrackMeta {
                name,
                language,
                codec: "pcm".to_owned(),
                depth: format.depth,
                sample_rate: track.sample_rate.max(1),
                channels,
                start_delay_ticks: track.start_delay_ticks,
                start_delay_timescale: track.start_delay_timescale,
                media_start_ticks: track.media_start,
                media_timescale,
                start_delay_ms: track.start_delay_ms,
                max_packet_bytes: (STREAM_BLOCK_FRAMES * frame_bytes)
                    .min(max_packet_bytes.max(frame_bytes)),
            };
            return Ok(Self {
                track,
                meta,
                kind: Mp4AudioDecoderKind::Pcm {
                    format,
                    channels,
                    frame_bytes,
                    sample_idx: 0,
                    byte_offset_in_sample: 0,
                },
                packet: Vec::new(),
            });
        }

        match track.codec.as_str() {
            "mp4a" => {
                let asc = track.aac_config();
                let (sample_rate, channels) = if asc == [0, 0] {
                    let rate = if track.sample_rate == 0 {
                        48_000
                    } else {
                        track.sample_rate
                    };
                    (rate, track.channels.max(1))
                } else {
                    aac_lc::validate_aac_lc_config(asc)?
                };
                let decoder = AacLcStreamDecoder::new(usize::from(channels), sample_rate)?;
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "aac".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate,
                    channels: usize::from(channels),
                    start_delay_ticks: track.start_delay_ticks,
                    start_delay_timescale: track.start_delay_timescale,
                    media_start_ticks: track.media_start,
                    media_timescale,
                    start_delay_ms: track.start_delay_ms,
                    max_packet_bytes,
                };
                Ok(Self {
                    track,
                    meta,
                    kind: Mp4AudioDecoderKind::Aac {
                        decoder,
                        sample_idx: 0,
                    },
                    packet: Vec::new(),
                })
            }
            ".mp2" => {
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: ".mp2".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: track.sample_rate.max(1),
                    channels: usize::from(track.channels.max(1)),
                    start_delay_ticks: track.start_delay_ticks,
                    start_delay_timescale: track.start_delay_timescale,
                    media_start_ticks: track.media_start,
                    media_timescale,
                    start_delay_ms: track.start_delay_ms,
                    max_packet_bytes,
                };
                Ok(Self {
                    track,
                    meta,
                    kind: Mp4AudioDecoderKind::Mp2 {
                        decoder: Mp2Decoder::new(),
                        pending: Vec::new(),
                        sample_idx: 0,
                    },
                    packet: Vec::new(),
                })
            }
            ".mp3" => {
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: ".mp3".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: track.sample_rate.max(1),
                    channels: usize::from(track.channels.max(1)),
                    start_delay_ticks: track.start_delay_ticks,
                    start_delay_timescale: track.start_delay_timescale,
                    media_start_ticks: track.media_start,
                    media_timescale,
                    start_delay_ms: track.start_delay_ms,
                    max_packet_bytes,
                };
                Ok(Self {
                    track,
                    meta,
                    kind: Mp4AudioDecoderKind::Mp3 {
                        sample_idx: 0,
                        path: path.to_path_buf(),
                    },
                    packet: Vec::new(),
                })
            }
            other => Err(format!(
                "premiere_ingest: {} holds sound in {other:?}, which the product does not decode",
                path.display()
            )),
        }
    }

    /// Probe the first compressed frame if header metadata omitted sample rate or channels.
    fn prime_header(&mut self, file: &mut File) -> R<()> {
        match &self.kind {
            Mp4AudioDecoderKind::Ac3 { .. } => {
                if let Some(&size) = self.track.sizes.first() {
                    let take = (size as usize).min(16);
                    if let Some(&offset) = self.track.offsets.first() {
                        if take >= 7 {
                            file.seek(SeekFrom::Start(offset))
                                .map_err(|e| format!("Seek AC-3 header: {e}"))?;
                            let mut hdr = vec![0u8; take];
                            file.read_exact(&mut hdr)
                                .map_err(|e| format!("Read AC-3 header: {e}"))?;
                            if let Some(info) = crate::media_pipeline::ac3::parse_frame_header(&hdr)
                            {
                                self.meta.sample_rate = info.sample_rate.max(1);
                                self.meta.channels = usize::from(info.channels.max(1));
                            }
                        }
                    }
                }
            }
            Mp4AudioDecoderKind::Mp2 { .. } => {
                if let Some(&size) = self.track.sizes.first() {
                    let take = (size as usize).min(16);
                    if let Some(&offset) = self.track.offsets.first() {
                        if take >= 4 {
                            file.seek(SeekFrom::Start(offset))
                                .map_err(|e| format!("Seek MP2 header: {e}"))?;
                            let mut hdr = vec![0u8; take];
                            file.read_exact(&mut hdr)
                                .map_err(|e| format!("Read MP2 header: {e}"))?;
                            if let Some(info) = mp2::parse_frame_header(&hdr) {
                                self.meta.sample_rate = info.sample_rate.max(1);
                                self.meta.channels = usize::from(info.channels.max(1));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl AudioChunkStream for Mp4AudioStream<'_> {
    fn metadata(&self) -> AudioTrackMeta {
        self.meta.clone()
    }

    fn next_chunk(&mut self, file: &mut File, out: &mut Vec<f32>) -> R<bool> {
        out.clear();
        let total_samples = self.track.sizes.len();
        match &mut self.kind {
            Mp4AudioDecoderKind::Pcm {
                format,
                channels,
                frame_bytes,
                sample_idx,
                byte_offset_in_sample,
            } => {
                let max_bytes = STREAM_BLOCK_FRAMES * *frame_bytes;
                while *sample_idx < total_samples && out.is_empty() {
                    let pkt_size = self.track.sizes[*sample_idx] as usize;
                    let pkt_offset = self.track.offsets[*sample_idx];
                    if *byte_offset_in_sample >= pkt_size {
                        *sample_idx += 1;
                        *byte_offset_in_sample = 0;
                        continue;
                    }
                    let rem = pkt_size - *byte_offset_in_sample;
                    let take = if rem > max_bytes {
                        (max_bytes / *frame_bytes).max(1) * *frame_bytes
                    } else {
                        rem
                    };
                    file.seek(SeekFrom::Start(pkt_offset + *byte_offset_in_sample as u64))
                        .map_err(|e| format!("Cannot seek PCM audio packet: {e}"))?;
                    self.packet.resize(take, 0);
                    file.read_exact(&mut self.packet)
                        .map_err(|e| format!("Cannot read PCM audio packet: {e}"))?;
                    format.decode(&self.packet, *channels, out)?;
                    *byte_offset_in_sample += take;
                    if *byte_offset_in_sample >= pkt_size {
                        *sample_idx += 1;
                        *byte_offset_in_sample = 0;
                    }
                }
                Ok(!out.is_empty())
            }
            Mp4AudioDecoderKind::Aac {
                decoder,
                sample_idx,
            } => {
                if *sample_idx >= total_samples {
                    return Ok(false);
                }
                read_sample_into(file, self.track, *sample_idx, &mut self.packet)?;
                *sample_idx += 1;
                decoder.decode_frame(&self.packet, out)?;
                Ok(!out.is_empty())
            }
            Mp4AudioDecoderKind::Ac3 {
                decoder,
                sample_idx,
                finished,
            } => {
                while out.is_empty() {
                    if *sample_idx < total_samples {
                        read_sample_into(file, self.track, *sample_idx, &mut self.packet)?;
                        *sample_idx += 1;
                        decoder.decode_chunk(&self.packet, out)?;
                        if let Some(sr) = decoder.sample_rate() {
                            self.meta.sample_rate = sr;
                        }
                        if let Some(ch) = decoder.channels() {
                            self.meta.channels = ch;
                        }
                    } else if !*finished {
                        *finished = true;
                        decoder.finish()?;
                        return Ok(false);
                    } else {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Mp4AudioDecoderKind::Mp2 {
                decoder,
                pending,
                sample_idx,
            } => {
                while out.is_empty() {
                    if *sample_idx >= total_samples {
                        return Ok(false);
                    }
                    read_sample_into(file, self.track, *sample_idx, &mut self.packet)?;
                    *sample_idx += 1;
                    pending.extend_from_slice(&self.packet);
                    let split = mp2::split_syncframes(pending);
                    if !split.frames.is_empty() {
                        for frame in &split.frames {
                            let info = decoder.decode_frame(frame, out)?;
                            self.meta.sample_rate = info.sample_rate.max(1);
                            self.meta.channels = usize::from(info.channels.max(1));
                        }
                        pending.drain(..split.consumed);
                    }
                }
                Ok(!out.is_empty())
            }
            Mp4AudioDecoderKind::Mp3 { sample_idx, path } => {
                while out.is_empty() {
                    if *sample_idx >= total_samples {
                        return Ok(false);
                    }
                    read_sample_into(file, self.track, *sample_idx, &mut self.packet)?;
                    *sample_idx += 1;
                    if let Ok(decoded) =
                        crate::disc_mastering::mp3_dec::decode_mp3_bytes(&self.packet, path)
                    {
                        self.meta.sample_rate = decoded.sample_rate.max(1);
                        self.meta.channels = decoded.channels.max(1);
                        out.extend_from_slice(&decoded.samples);
                    } else {
                        let decoded = mp2::decode_pcm(&self.packet)?;
                        self.meta.sample_rate = decoded.sample_rate.max(1);
                        self.meta.channels = decoded.channels.max(1);
                        out.extend_from_slice(&decoded.samples);
                    }
                }
                Ok(!out.is_empty())
            }
        }
    }
}

enum MkvPcmMode {
    Int16Le,
    Int16Be,
    Int24Le,
    Int24Be,
    Float32Le,
}

impl MkvPcmMode {
    fn bytes_per_sample(&self) -> usize {
        match self {
            Self::Int16Le | Self::Int16Be => 2,
            Self::Int24Le | Self::Int24Be => 3,
            Self::Float32Le => 4,
        }
    }

    fn depth(&self) -> PcmDepth {
        match self {
            Self::Int16Le | Self::Int16Be => PcmDepth::Bits16,
            Self::Int24Le | Self::Int24Be | Self::Float32Le => PcmDepth::Bits24,
        }
    }

    fn decode(&self, raw: &[u8], channels: usize, out: &mut Vec<f32>) -> R<()> {
        let width = self.bytes_per_sample();
        if channels == 0 || raw.len() % (channels * width) != 0 {
            return Err("Matroska PCM data ends in a partial sample frame".into());
        }
        match self {
            Self::Int16Le => PcmFormat {
                entry: b"sowt",
                depth: PcmDepth::Bits16,
                order: PcmOrder::Little,
            }
            .decode(raw, channels, out),
            Self::Int16Be => PcmFormat {
                entry: b"twos",
                depth: PcmDepth::Bits16,
                order: PcmOrder::Big,
            }
            .decode(raw, channels, out),
            Self::Int24Le => PcmFormat {
                entry: b"in24",
                depth: PcmDepth::Bits24,
                order: PcmOrder::Little,
            }
            .decode(raw, channels, out),
            Self::Int24Be => PcmFormat {
                entry: b"in24",
                depth: PcmDepth::Bits24,
                order: PcmOrder::Big,
            }
            .decode(raw, channels, out),
            Self::Float32Le => {
                out.extend(
                    raw.chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                );
                Ok(())
            }
        }
    }
}

enum MkvAudioDecoderKind {
    Pcm {
        mode: MkvPcmMode,
        channels: usize,
        frame_bytes: usize,
        frame_idx: usize,
        byte_offset_in_frame: usize,
    },
    Aac {
        decoder: AacLcStreamDecoder,
        frame_idx: usize,
    },
    Ac3 {
        decoder: Ac3StreamDecoder,
        frame_idx: usize,
        finished: bool,
    },
    Mp2 {
        decoder: Mp2Decoder,
        pending: Vec<u8>,
        frame_idx: usize,
    },
    Mp3 {
        frame_idx: usize,
        path: PathBuf,
    },
}

struct MkvAudioStream<'a> {
    frames: &'a [IndexedMkvFrame],
    meta: AudioTrackMeta,
    kind: MkvAudioDecoderKind,
    packet: Vec<u8>,
}

impl<'a> MkvAudioStream<'a> {
    fn open(track: &IndexedMkvTrack, frames: &'a [IndexedMkvFrame], path: &Path) -> R<Self> {
        let name = if track.name.trim().is_empty() {
            format!("Sound track {}", String::from_utf8_lossy(&track.language))
        } else {
            track.name.clone()
        };
        let language = String::from_utf8_lossy(&track.language).to_string();
        let first_pts_ns = frames.iter().map(|f| f.pts_ns).min().unwrap_or(0);
        let max_packet_bytes = frames
            .iter()
            .map(|f| f.byte_len as usize)
            .max()
            .unwrap_or(0);

        match track.codec_id.as_str() {
            "A_PCM/INT/LIT" => {
                let mode = match track.bit_depth {
                    0 | 16 => MkvPcmMode::Int16Le,
                    24 => MkvPcmMode::Int24Le,
                    other => {
                        return Err(format!(
                            "premiere_ingest: unsupported Matroska little-endian PCM bit depth {other} in {}",
                            path.display()
                        ))
                    }
                };
                let channels = usize::from(track.channels.max(1));
                let frame_bytes = channels * mode.bytes_per_sample();
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "pcm".to_owned(),
                    depth: mode.depth(),
                    sample_rate: track.sample_rate.max(1),
                    channels,
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes: (STREAM_BLOCK_FRAMES * frame_bytes).min(max_packet_bytes.max(frame_bytes)),
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Pcm {
                        mode,
                        channels,
                        frame_bytes,
                        frame_idx: 0,
                        byte_offset_in_frame: 0,
                    },
                    packet: Vec::new(),
                })
            }
            "A_PCM/INT/BIG" => {
                let mode = match track.bit_depth {
                    0 | 16 => MkvPcmMode::Int16Be,
                    24 => MkvPcmMode::Int24Be,
                    other => {
                        return Err(format!(
                            "premiere_ingest: unsupported Matroska big-endian PCM bit depth {other} in {}",
                            path.display()
                        ))
                    }
                };
                let channels = usize::from(track.channels.max(1));
                let frame_bytes = channels * mode.bytes_per_sample();
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "pcm".to_owned(),
                    depth: mode.depth(),
                    sample_rate: track.sample_rate.max(1),
                    channels,
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes: (STREAM_BLOCK_FRAMES * frame_bytes).min(max_packet_bytes.max(frame_bytes)),
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Pcm {
                        mode,
                        channels,
                        frame_bytes,
                        frame_idx: 0,
                        byte_offset_in_frame: 0,
                    },
                    packet: Vec::new(),
                })
            }
            "A_PCM/FLOAT/IEEE" => {
                let mode = MkvPcmMode::Float32Le;
                let channels = usize::from(track.channels.max(1));
                let frame_bytes = channels * mode.bytes_per_sample();
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "pcm".to_owned(),
                    depth: mode.depth(),
                    sample_rate: track.sample_rate.max(1),
                    channels,
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes: (STREAM_BLOCK_FRAMES * frame_bytes).min(max_packet_bytes.max(frame_bytes)),
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Pcm {
                        mode,
                        channels,
                        frame_bytes,
                        frame_idx: 0,
                        byte_offset_in_frame: 0,
                    },
                    packet: Vec::new(),
                })
            }
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                let (sample_rate, channels) = if track.codec_private.len() >= 2 {
                    aac_lc::validate_aac_lc_config(&track.codec_private)?
                } else {
                    (track.sample_rate.max(1), track.channels.max(1))
                };
                let decoder = AacLcStreamDecoder::new(usize::from(channels), sample_rate)?;
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "aac".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate,
                    channels: usize::from(channels),
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes,
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Aac {
                        decoder,
                        frame_idx: 0,
                    },
                    packet: Vec::new(),
                })
            }
            "A_AC3" => {
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: "ac-3".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: track.sample_rate.max(1),
                    channels: usize::from(track.channels.max(1)),
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes: max_packet_bytes.min(64 * 1024),
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Ac3 {
                        decoder: Ac3StreamDecoder::new(),
                        frame_idx: 0,
                        finished: false,
                    },
                    packet: Vec::new(),
                })
            }
            "A_MPEG/L2" => {
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: ".mp2".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: track.sample_rate.max(1),
                    channels: usize::from(track.channels.max(1)),
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes,
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Mp2 {
                        decoder: Mp2Decoder::new(),
                        pending: Vec::new(),
                        frame_idx: 0,
                    },
                    packet: Vec::new(),
                })
            }
            "A_MPEG/L3" => {
                let meta = AudioTrackMeta {
                    name,
                    language,
                    codec: ".mp3".to_owned(),
                    depth: PcmDepth::Bits16,
                    sample_rate: track.sample_rate.max(1),
                    channels: usize::from(track.channels.max(1)),
                    start_delay_ticks: first_pts_ns,
                    start_delay_timescale: 1_000_000_000,
                    media_start_ticks: track.codec_delay_ns,
                    media_timescale: 1_000_000_000,
                    start_delay_ms: (first_pts_ns + 500_000) / 1_000_000,
                    max_packet_bytes,
                };
                Ok(Self {
                    frames,
                    meta,
                    kind: MkvAudioDecoderKind::Mp3 {
                        frame_idx: 0,
                        path: path.to_path_buf(),
                    },
                    packet: Vec::new(),
                })
            }
            other => Err(format!(
                "premiere_ingest: {} holds Matroska sound in {other:?}, which the product does not decode",
                path.display()
            )),
        }
    }
}

impl AudioChunkStream for MkvAudioStream<'_> {
    fn metadata(&self) -> AudioTrackMeta {
        self.meta.clone()
    }

    fn next_chunk(&mut self, file: &mut File, out: &mut Vec<f32>) -> R<bool> {
        out.clear();
        let total = self.frames.len();
        match &mut self.kind {
            MkvAudioDecoderKind::Pcm {
                mode,
                channels,
                frame_bytes,
                frame_idx,
                byte_offset_in_frame,
            } => {
                let max_bytes = STREAM_BLOCK_FRAMES * *frame_bytes;
                while *frame_idx < total && out.is_empty() {
                    let frame = &self.frames[*frame_idx];
                    let pkt_size = frame.byte_len as usize;
                    if *byte_offset_in_frame >= pkt_size {
                        *frame_idx += 1;
                        *byte_offset_in_frame = 0;
                        continue;
                    }
                    let rem = pkt_size - *byte_offset_in_frame;
                    let take = if rem > max_bytes {
                        (max_bytes / *frame_bytes).max(1) * *frame_bytes
                    } else {
                        rem
                    };
                    read_frame_slice_into(
                        file,
                        frame,
                        *byte_offset_in_frame,
                        take,
                        &mut self.packet,
                    )?;
                    mode.decode(&self.packet, *channels, out)?;
                    *byte_offset_in_frame += take;
                    if *byte_offset_in_frame >= pkt_size {
                        *frame_idx += 1;
                        *byte_offset_in_frame = 0;
                    }
                }
                Ok(!out.is_empty())
            }
            MkvAudioDecoderKind::Aac { decoder, frame_idx } => {
                if *frame_idx >= total {
                    return Ok(false);
                }
                read_frame_into(file, &self.frames[*frame_idx], &mut self.packet)?;
                *frame_idx += 1;
                decoder.decode_frame(&self.packet, out)?;
                Ok(!out.is_empty())
            }
            MkvAudioDecoderKind::Ac3 {
                decoder,
                frame_idx,
                finished,
            } => {
                while out.is_empty() {
                    if *frame_idx < total {
                        read_frame_into(file, &self.frames[*frame_idx], &mut self.packet)?;
                        *frame_idx += 1;
                        decoder.decode_chunk(&self.packet, out)?;
                        if let Some(sr) = decoder.sample_rate() {
                            self.meta.sample_rate = sr;
                        }
                        if let Some(ch) = decoder.channels() {
                            self.meta.channels = ch;
                        }
                    } else if !*finished {
                        *finished = true;
                        decoder.finish()?;
                        return Ok(false);
                    } else {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            MkvAudioDecoderKind::Mp2 {
                decoder,
                pending,
                frame_idx,
            } => {
                while out.is_empty() {
                    if *frame_idx >= total {
                        return Ok(false);
                    }
                    read_frame_into(file, &self.frames[*frame_idx], &mut self.packet)?;
                    *frame_idx += 1;
                    pending.extend_from_slice(&self.packet);
                    let split = mp2::split_syncframes(pending);
                    if !split.frames.is_empty() {
                        for frame in &split.frames {
                            let info = decoder.decode_frame(frame, out)?;
                            self.meta.sample_rate = info.sample_rate.max(1);
                            self.meta.channels = usize::from(info.channels.max(1));
                        }
                        pending.drain(..split.consumed);
                    }
                }
                Ok(!out.is_empty())
            }
            MkvAudioDecoderKind::Mp3 { frame_idx, path } => {
                while out.is_empty() {
                    if *frame_idx >= total {
                        return Ok(false);
                    }
                    read_frame_into(file, &self.frames[*frame_idx], &mut self.packet)?;
                    *frame_idx += 1;
                    let decoded =
                        crate::disc_mastering::mp3_dec::decode_mp3_bytes(&self.packet, path)?;
                    self.meta.sample_rate = decoded.sample_rate.max(1);
                    self.meta.channels = decoded.channels.max(1);
                    out.extend_from_slice(&decoded.samples);
                }
                Ok(!out.is_empty())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded streaming timeline aligner and streaming 24-bit WAV writer
// ---------------------------------------------------------------------------

struct TimelineAligner {
    channels: usize,
    target_frames: u64,
    emitted_frames: u64,
    skip_source_frames: u64,
    leading_silence_frames: u64,
    block_frames: usize,
    pending: Vec<f32>,
}

impl TimelineAligner {
    fn new(channels: usize, target_frames: u64, offset_samples: i64, block_frames: usize) -> Self {
        let channels = channels.max(1);
        let block_frames = block_frames.max(1);
        let leading_silence_frames = (offset_samples.max(0) as u64).min(target_frames);
        let skip_source_frames = (-offset_samples).max(0) as u64;
        Self {
            channels,
            target_frames,
            emitted_frames: 0,
            skip_source_frames,
            leading_silence_frames,
            block_frames,
            pending: Vec::with_capacity(block_frames * channels),
        }
    }

    fn remaining_frames(&self) -> u64 {
        let pending_frames = (self.pending.len() / self.channels) as u64;
        self.target_frames
            .saturating_sub(self.emitted_frames.saturating_add(pending_frames))
    }

    fn emit_leading_silence(&mut self, sink: &mut impl FnMut(&[f32]) -> R<()>) -> R<()> {
        let mut silence = self.leading_silence_frames;
        self.leading_silence_frames = 0;
        let zeros = vec![0.0f32; self.block_frames * self.channels];
        while silence > 0 {
            let take = silence.min(self.block_frames as u64) as usize;
            self.push_ready(&zeros[..take * self.channels], sink)?;
            silence -= take as u64;
        }
        Ok(())
    }

    fn push_source(
        &mut self,
        interleaved: &[f32],
        sink: &mut impl FnMut(&[f32]) -> R<()>,
    ) -> R<()> {
        let mut src_frames = interleaved.len() / self.channels;
        if src_frames == 0 || self.remaining_frames() == 0 {
            return Ok(());
        }
        let mut start_frame = 0usize;
        if self.skip_source_frames > 0 {
            let drop = self.skip_source_frames.min(src_frames as u64) as usize;
            self.skip_source_frames -= drop as u64;
            start_frame = drop;
            src_frames -= drop;
        }
        if src_frames == 0 {
            return Ok(());
        }
        let keep = (src_frames as u64).min(self.remaining_frames()) as usize;
        let slice = &interleaved[start_frame * self.channels..(start_frame + keep) * self.channels];
        self.push_ready(slice, sink)
    }

    fn finish(&mut self, sink: &mut impl FnMut(&[f32]) -> R<()>) -> R<()> {
        let mut pad = self.remaining_frames();
        if pad > 0 {
            let zeros = vec![0.0f32; self.block_frames * self.channels];
            while pad > 0 {
                let take = pad.min(self.block_frames as u64) as usize;
                self.push_ready(&zeros[..take * self.channels], sink)?;
                pad -= take as u64;
            }
        }
        if !self.pending.is_empty() {
            let frames = (self.pending.len() / self.channels) as u64;
            sink(&self.pending)?;
            self.emitted_frames += frames;
            self.pending.clear();
        }
        Ok(())
    }

    fn push_ready(&mut self, mut slice: &[f32], sink: &mut impl FnMut(&[f32]) -> R<()>) -> R<()> {
        let block_samples = self.block_frames * self.channels;
        while !slice.is_empty() {
            let space = block_samples.saturating_sub(self.pending.len());
            let take = space.min(slice.len());
            self.pending.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.pending.len() == block_samples {
                sink(&self.pending)?;
                self.emitted_frames += self.block_frames as u64;
                self.pending.clear();
            }
        }
        Ok(())
    }
}

/// Maximum PCM payload bytes that fit inside a classic 32-bit RIFF WAVE
/// container (`36 + data_bytes + pad <= u32::MAX`). Stems above this size
/// automatically use EBU Tech 3306 RF64 (`RF64` + `ds64`).
pub const MAX_RIFF_DATA_BYTES: u64 = u32::MAX as u64 - 37;

/// Build a 24-bit uncompressed PCM WAV header, automatically promoting to
/// EBU Tech 3306 RF64 (`RF64`/`ds64`) when the PCM payload exceeds the 32-bit
/// RIFF limit. Returns `(header_bytes, total_file_bytes, is_rf64)`.
pub fn build_wav_header(
    sample_rate: u32,
    channels: usize,
    samples_per_channel: u64,
) -> R<(Vec<u8>, u64, bool)> {
    build_wav_header_with_riff_limit(
        sample_rate,
        channels,
        samples_per_channel,
        MAX_RIFF_DATA_BYTES,
    )
}

/// Build a 24-bit WAV header using an explicit RIFF payload threshold so large
/// RF64 promotion can be exercised directly without writing >4 GiB in tests.
pub fn build_wav_header_with_riff_limit(
    sample_rate: u32,
    channels: usize,
    samples_per_channel: u64,
    riff_limit: u64,
) -> R<(Vec<u8>, u64, bool)> {
    let channels_u16 = u16::try_from(channels.max(1))
        .map_err(|_| "premiere_ingest: stem channel count exceeds WAV header range".to_owned())?;
    let bytes_per_sample = 3u64;
    let data_bytes = samples_per_channel
        .checked_mul(u64::from(channels_u16))
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or_else(|| {
            "premiere_ingest: stem payload size overflows 64-bit addressing".to_owned()
        })?;
    let pad = data_bytes & 1;
    let block_align = u16::try_from(u32::from(channels_u16) * 3)
        .map_err(|_| "premiere_ingest: stem block align exceeds WAV header range".to_owned())?;
    let sr = sample_rate.max(1);
    let byte_rate = (u64::from(sr) * u64::from(block_align)).min(u64::from(u32::MAX)) as u32;
    let effective_limit = riff_limit.min(MAX_RIFF_DATA_BYTES);

    if data_bytes <= effective_limit {
        let riff_size = (36u64 + data_bytes + pad) as u32;
        let total_bytes = 44u64
            .checked_add(data_bytes)
            .and_then(|n| n.checked_add(pad))
            .ok_or_else(|| "premiere_ingest: stem file size overflow".to_owned())?;
        let mut header = Vec::with_capacity(44);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&riff_size.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&channels_u16.to_le_bytes());
        header.extend_from_slice(&sr.to_le_bytes());
        header.extend_from_slice(&byte_rate.to_le_bytes());
        header.extend_from_slice(&block_align.to_le_bytes());
        header.extend_from_slice(&24u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        Ok((header, total_bytes, false))
    } else {
        // EBU Tech 3306 RF64:
        //   0..12:  "RF64" | 0xFFFFFFFF | "WAVE"
        //  12..48:  "ds64" | 28 | riffSize(u64) | dataSize(u64) | sampleCount(u64) | tableLen(0u32)
        //  48..72:  "fmt " | 16 | PCM(1) | ch | sr | byteRate | blockAlign | 24
        //  72..80:  "data" | 0xFFFFFFFF
        let riff_size_64 = 72u64
            .checked_add(data_bytes)
            .and_then(|n| n.checked_add(pad))
            .ok_or_else(|| {
                "premiere_ingest: RF64 RIFF size overflows 64-bit addressing".to_owned()
            })?;
        let total_bytes = 8u64.checked_add(riff_size_64).ok_or_else(|| {
            "premiere_ingest: RF64 file size overflows 64-bit addressing".to_owned()
        })?;
        let mut header = Vec::with_capacity(80);
        header.extend_from_slice(b"RF64");
        header.extend_from_slice(&u32::MAX.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"ds64");
        header.extend_from_slice(&28u32.to_le_bytes());
        header.extend_from_slice(&riff_size_64.to_le_bytes());
        header.extend_from_slice(&data_bytes.to_le_bytes());
        header.extend_from_slice(&samples_per_channel.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&channels_u16.to_le_bytes());
        header.extend_from_slice(&sr.to_le_bytes());
        header.extend_from_slice(&byte_rate.to_le_bytes());
        header.extend_from_slice(&block_align.to_le_bytes());
        header.extend_from_slice(&24u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&u32::MAX.to_le_bytes());
        Ok((header, total_bytes, true))
    }
}

pub struct StreamingWavWriter {
    path: PathBuf,
    file: File,
    channels: usize,
    total_bytes: u64,
    is_rf64: bool,
    pad: u64,
    staging: Vec<u8>,
}

impl StreamingWavWriter {
    pub fn create(
        path: PathBuf,
        sample_rate: u32,
        channels: usize,
        samples_per_channel: u64,
    ) -> R<Self> {
        Self::create_with_riff_limit(
            path,
            sample_rate,
            channels,
            samples_per_channel,
            MAX_RIFF_DATA_BYTES,
        )
    }

    pub fn create_with_riff_limit(
        path: PathBuf,
        sample_rate: u32,
        channels: usize,
        samples_per_channel: u64,
        riff_limit: u64,
    ) -> R<Self> {
        let channels = channels.max(1);
        let bytes_per_sample = 3usize;
        let (header, total_bytes, is_rf64) = build_wav_header_with_riff_limit(
            sample_rate,
            channels,
            samples_per_channel,
            riff_limit,
        )?;
        let data_bytes = samples_per_channel * channels as u64 * bytes_per_sample as u64;
        let pad = data_bytes & 1;

        let mut file = File::create(&path)
            .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;
        file.write_all(&header)
            .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;

        Ok(Self {
            path,
            file,
            channels,
            total_bytes,
            is_rf64,
            pad,
            staging: Vec::with_capacity(bytes_per_sample * 4096),
        })
    }

    pub fn write_interleaved(&mut self, samples: &[f32]) -> R<()> {
        self.staging.clear();
        for &sample in samples {
            let value = PcmDepth::Bits24.quantize(sample);
            self.staging.extend_from_slice(&value.to_le_bytes()[..3]);
            if self.staging.len() >= 3 * 4096 {
                self.file.write_all(&self.staging).map_err(|e| {
                    format!("premiere_ingest: cannot write {}: {e}", self.path.display())
                })?;
                self.staging.clear();
            }
        }
        if !self.staging.is_empty() {
            self.file.write_all(&self.staging).map_err(|e| {
                format!("premiere_ingest: cannot write {}: {e}", self.path.display())
            })?;
            self.staging.clear();
        }
        Ok(())
    }

    fn write_channel_from_interleaved(
        &mut self,
        interleaved: &[f32],
        total_channels: usize,
        channel: usize,
    ) -> R<()> {
        let _ = self.channels;
        self.staging.clear();
        for frame in interleaved.chunks_exact(total_channels) {
            let value = PcmDepth::Bits24.quantize(frame[channel]);
            self.staging.extend_from_slice(&value.to_le_bytes()[..3]);
            if self.staging.len() >= 3 * 4096 {
                self.file.write_all(&self.staging).map_err(|e| {
                    format!("premiere_ingest: cannot write {}: {e}", self.path.display())
                })?;
                self.staging.clear();
            }
        }
        if !self.staging.is_empty() {
            self.file.write_all(&self.staging).map_err(|e| {
                format!("premiere_ingest: cannot write {}: {e}", self.path.display())
            })?;
            self.staging.clear();
        }
        Ok(())
    }

    pub fn finish(mut self) -> R<(PathBuf, u64, bool)> {
        if self.pad != 0 {
            self.file
                .write_all(&[0])
                .map_err(|e| format!("Cannot pad WAV: {e}"))?;
        }
        self.file
            .flush()
            .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", self.path.display()))?;
        drop(self.file);
        let actual_bytes = super::mezzanine::verified_output_bytes(&self.path, "stem output")?;
        if actual_bytes != self.total_bytes {
            return Err(format!(
                "premiere_ingest: stem {} size mismatch after finish (expected {} bytes, wrote {} bytes)",
                self.path.display(),
                self.total_bytes,
                actual_bytes
            ));
        }
        Ok((self.path, actual_bytes, self.is_rf64))
    }
}

enum StemSinks {
    None,
    Track(StreamingWavWriter),
    Channels(Vec<StreamingWavWriter>),
}

impl StemSinks {
    fn open(
        stems: Option<(&Path, StemLayout)>,
        stem_name: &str,
        track_index: usize,
        sample_rate: u32,
        channels: usize,
        samples_per_channel: u64,
    ) -> R<Self> {
        let Some((directory, layout)) = stems else {
            return Ok(Self::None);
        };
        match layout {
            StemLayout::Track => {
                let path = directory.join(format!("{stem_name}_track{}.wav", track_index + 1));
                Ok(Self::Track(StreamingWavWriter::create(
                    path,
                    sample_rate,
                    channels,
                    samples_per_channel,
                )?))
            }
            StemLayout::Channel => {
                let mut writers = Vec::with_capacity(channels);
                for ch in 0..channels {
                    let path = directory.join(format!(
                        "{stem_name}_track{}_ch{}.wav",
                        track_index + 1,
                        ch + 1
                    ));
                    writers.push(StreamingWavWriter::create(
                        path,
                        sample_rate,
                        1,
                        samples_per_channel,
                    )?);
                }
                Ok(Self::Channels(writers))
            }
        }
    }

    fn write_chunk(&mut self, interleaved: &[f32], channels: usize) -> R<()> {
        match self {
            Self::None => Ok(()),
            Self::Track(writer) => writer.write_interleaved(interleaved),
            Self::Channels(writers) => {
                for (ch, writer) in writers.iter_mut().enumerate() {
                    writer.write_channel_from_interleaved(interleaved, channels, ch)?;
                }
                Ok(())
            }
        }
    }

    fn finish(
        self,
        track_index: usize,
        meta: &AudioTrackMeta,
        samples_per_channel: u64,
        offset_ms: i64,
        offset_samples: i64,
        written: &mut Vec<Value>,
    ) -> R<()> {
        match self {
            Self::None => Ok(()),
            Self::Track(writer) => {
                let (path, bytes, is_rf64) = writer.finish()?;
                written.push(json!({
                    "file": path.display().to_string(),
                    "track": track_index + 1,
                    "name": meta.name,
                    "language": meta.language,
                    "codec": meta.codec,
                    "wav_format": if is_rf64 { "rf64" } else { "riff" },
                    "sample_rate": meta.sample_rate,
                    "channels": meta.channels,
                    "samples_per_channel": samples_per_channel,
                    "offset_ms": offset_ms,
                    "offset_samples": offset_samples,
                    "bytes": bytes,
                }));
                Ok(())
            }
            Self::Channels(writers) => {
                for (ch, writer) in writers.into_iter().enumerate() {
                    let (path, bytes, is_rf64) = writer.finish()?;
                    written.push(json!({
                        "file": path.display().to_string(),
                        "track": track_index + 1,
                        "channel": ch + 1,
                        "name": meta.name,
                        "language": meta.language,
                        "codec": meta.codec,
                        "wav_format": if is_rf64 { "rf64" } else { "riff" },
                        "sample_rate": meta.sample_rate,
                        "channels": 1,
                        "samples_per_channel": samples_per_channel,
                        "offset_ms": offset_ms,
                        "offset_samples": offset_samples,
                        "bytes": bytes,
                    }));
                }
                Ok(())
            }
        }
    }
}

/// Core bounded-memory streaming audio align + write driver shared by both
/// QuickTime/MP4 and Matroska sources.
#[allow(clippy::too_many_arguments)]
fn stream_one_track<S: AudioChunkStream>(
    file: &mut File,
    stream: &mut S,
    track_index: usize,
    stem_name: &str,
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    policy: &BudgetPolicy,
    movies: &mut [&mut Mp4Writer],
    stems: Option<(&Path, StemLayout)>,
    written: &mut Vec<Value>,
) -> R<Value> {
    let meta = stream.metadata();
    let sample_rate = meta.sample_rate.max(1);
    let channels = meta.channels.max(1);
    let frames = (plan.output_frames as u128)
        .checked_mul(u128::from(rate.den))
        .and_then(|v| v.checked_mul(u128::from(sample_rate)))
        .ok_or_else(|| "premiere_ingest: audio duration overflow".to_owned())?;
    let samples_per_channel =
        u64::try_from((frames.saturating_add(u128::from(rate.num / 2))) / u128::from(rate.num))
            .map_err(|_| "premiere_ingest: audio duration overflow")?;
    let offset_samples = exact_offset_samples(
        meta.start_delay_ticks,
        meta.start_delay_timescale,
        meta.media_start_ticks,
        meta.media_timescale,
        timing.start_delay_ticks,
        timing.start_delay_timescale,
        sample_rate,
    );
    let offset_ms = exact_offset_ms(
        meta.start_delay_ticks,
        meta.start_delay_timescale,
        meta.media_start_ticks,
        meta.media_timescale,
        timing.start_delay_ticks,
        timing.start_delay_timescale,
    );

    let (block_frames, _lease) = negotiate_audio_stream_reservation(
        policy,
        channels,
        stems.map(|(_, l)| l),
        movies.len(),
        meta.max_packet_bytes,
    )?;

    let mut movie_indices = Vec::with_capacity(movies.len());
    for movie in movies.iter_mut() {
        let spec = AudioTrackSpec::pcm(
            &meta.name,
            language_bytes(&meta.language),
            sample_rate,
            channels as u16,
            meta.depth,
        );
        movie_indices.push(movie.add_audio(spec));
    }
    let mut stem_sinks = StemSinks::open(
        stems,
        stem_name,
        track_index,
        sample_rate,
        channels,
        samples_per_channel,
    )?;

    let mut aligner =
        TimelineAligner::new(channels, samples_per_channel, offset_samples, block_frames);
    let mut chunk = Vec::<f32>::with_capacity(block_frames * channels);

    {
        let mut emit = |block: &[f32]| -> R<()> {
            for (movie, &audio_index) in movies.iter_mut().zip(&movie_indices) {
                movie.write_pcm_samples(audio_index, block)?;
            }
            stem_sinks.write_chunk(block, channels)
        };
        aligner.emit_leading_silence(&mut emit)?;
        while aligner.remaining_frames() > 0 && stream.next_chunk(file, &mut chunk)? {
            aligner.push_source(&chunk, &mut emit)?;
        }
        aligner.finish(&mut emit)?;
    }

    stem_sinks.finish(
        track_index,
        &meta,
        samples_per_channel,
        offset_ms,
        offset_samples,
        written,
    )?;

    Ok(json!({
        "tracks": timing.audio_tracks.len(),
        "name": meta.name,
        "codec": meta.codec,
        "sample_rate": sample_rate,
        "channels": channels,
        "samples": samples_per_channel,
        "bits": meta.depth.bits(),
        "start_delay_ms": timing.start_delay_ms,
        "offset_samples": offset_samples,
        "note": "The sound starts with the first picture and runs for as long as the picture does.",
    }))
}

/// Write the stems of a source file (QuickTime/MP4, Matroska, or legacy intake formats).
pub fn split(request: &IngestRequest) -> R<Value> {
    let input = super::input_path(request)?;
    let layout = resolve_layout(request.stem_layout.as_deref())?.unwrap_or(StemLayout::Track);
    let mode = super::resolve_resource_mode(request.resource_mode.as_deref())?;
    let mkv_limit = super::resolve_mkv_metadata_limit(mode, request.mkv_metadata_limit_bytes);
    let policy = crate::memory_budget::system_policy_for(mode);
    let directory = output_directory(request, &input)?;
    let kind = detect_ingest_kind(&input)?;
    match kind {
        IngestSourceKind::Mp4 => {
            let tracks = read_tracks(&input)?;
            let (timing, _) = cfr::analyze_mp4(&input, &tracks)?;
            let rate = match request.frame_rate.as_deref() {
                Some(raw) => cfr::resolve_rate(raw)?,
                None => timing.nominal_rate,
            };
            let plan = cfr::plan_constant_rate(&timing, rate)?;
            let file =
                File::open(&input).map_err(|e| format!("Cannot open {}: {e}", input.display()))?;
            let (_, stems) = write_tracks_with_policy(
                file,
                &input,
                &tracks,
                &timing,
                rate,
                &plan,
                &policy,
                &mut [],
                Some((&directory, layout)),
            )?;
            Ok(stems)
        }
        IngestSourceKind::Matroska => {
            let index = MkvIndex::open_with_limit(&input, mkv_limit)?;
            let timing = cfr::analyze_matroska_index(&input, &index)?;
            let rate = match request.frame_rate.as_deref() {
                Some(raw) => cfr::resolve_rate(raw)?,
                None => timing.nominal_rate,
            };
            let plan = cfr::plan_constant_rate(&timing, rate)?;
            let file =
                File::open(&input).map_err(|e| format!("Cannot open {}: {e}", input.display()))?;
            let (_, stems) = write_mkv_tracks_with_policy(
                file,
                &input,
                &index,
                &timing,
                rate,
                &plan,
                &policy,
                &mut [],
                Some((&directory, layout)),
            )?;
            Ok(stems)
        }
        legacy => {
            let index = LegacyIndex::open(&input, legacy)?;
            let timing = index.timing();
            let rate = match request.frame_rate.as_deref() {
                Some(raw) => cfr::resolve_rate(raw)?,
                None => timing.nominal_rate,
            };
            let plan = cfr::plan_constant_rate(&timing, rate)?;
            let file =
                File::open(&input).map_err(|e| format!("Cannot open {}: {e}", input.display()))?;
            let (_, stems) = write_legacy_tracks_with_policy(
                file,
                &input,
                &index,
                &timing,
                rate,
                &plan,
                &policy,
                &mut [],
                Some((&directory, layout)),
            )?;
            Ok(stems)
        }
    }
}

/// Stream-decode and align MP4/MOV sound tracks one at a time under the
/// process's active R16 memory budget.
#[allow(clippy::too_many_arguments, dead_code)]
pub(super) fn write_tracks(
    file: File,
    input: &Path,
    tracks: &[Mp4Track],
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    movies: &mut [&mut Mp4Writer],
    stems: Option<(&Path, StemLayout)>,
) -> R<(Value, Value)> {
    let policy = crate::memory_budget::shared_system_policy();
    write_tracks_with_policy(
        file, input, tracks, timing, rate, plan, &policy, movies, stems,
    )
}

/// Stream-decode and align MP4/MOV sound tracks one at a time under an explicit
/// `BudgetPolicy`. All MOV and WAV outputs share the exact same aligned sample
/// stream and rational picture end in O(chunk) memory.
#[allow(clippy::too_many_arguments)]
pub fn write_tracks_with_policy(
    mut file: File,
    input: &Path,
    tracks: &[Mp4Track],
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    policy: &BudgetPolicy,
    movies: &mut [&mut Mp4Writer],
    stems: Option<(&Path, StemLayout)>,
) -> R<(Value, Value)> {
    if !tracks.iter().any(Mp4Track::is_audio) {
        if stems.is_some() && movies.is_empty() {
            return Err(format!(
                "premiere_ingest: {} holds no sound to cut into stems",
                input.display()
            ));
        }
        return Ok((
            json!({"tracks": 0, "note": "The source holds no sound."}),
            Value::Null,
        ));
    }
    if let Some((directory, _)) = stems {
        std::fs::create_dir_all(directory).map_err(|e| {
            format!(
                "premiere_ingest: cannot create the stem directory {}: {e}",
                directory.display()
            )
        })?;
    }
    let stem_name = input
        .file_stem()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_owned());

    let mut written: Vec<Value> = Vec::new();
    let mut sound = Value::Null;
    for (index, source) in tracks.iter().filter(|t| t.is_audio()).enumerate() {
        let mut stream = Mp4AudioStream::open(source, input)?;
        stream.prime_header(&mut file)?;
        let report = stream_one_track(
            &mut file,
            &mut stream,
            index,
            &stem_name,
            timing,
            rate,
            plan,
            policy,
            movies,
            stems,
            &mut written,
        )?;
        if index == 0 {
            sound = report;
        }
    }

    finalize_split_report(input, timing, rate, plan, stems, sound, written)
}

/// Stream-decode and align Matroska sound tracks one at a time under an
/// explicit `BudgetPolicy`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_mkv_tracks_with_policy(
    mut file: File,
    input: &Path,
    index: &MkvIndex,
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    policy: &BudgetPolicy,
    movies: &mut [&mut Mp4Writer],
    stems: Option<(&Path, StemLayout)>,
) -> R<(Value, Value)> {
    let audio_tracks: Vec<&IndexedMkvTrack> = index.audio_tracks().collect();
    if audio_tracks.is_empty() {
        if stems.is_some() && movies.is_empty() {
            return Err(format!(
                "premiere_ingest: {} holds no sound to cut into stems",
                input.display()
            ));
        }
        return Ok((
            json!({"tracks": 0, "note": "The source holds no sound."}),
            Value::Null,
        ));
    }
    if let Some((directory, _)) = stems {
        std::fs::create_dir_all(directory).map_err(|e| {
            format!(
                "premiere_ingest: cannot create the stem directory {}: {e}",
                directory.display()
            )
        })?;
    }
    let stem_name = input
        .file_stem()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_owned());

    let mut written: Vec<Value> = Vec::new();
    let mut sound = Value::Null;
    for (idx, source) in audio_tracks.iter().enumerate() {
        let frames = index.track_frames(source.track_number);
        let mut stream = MkvAudioStream::open(source, frames, input)?;
        let report = stream_one_track(
            &mut file,
            &mut stream,
            idx,
            &stem_name,
            timing,
            rate,
            plan,
            policy,
            movies,
            stems,
            &mut written,
        )?;
        if idx == 0 {
            sound = report;
        }
    }

    finalize_split_report(input, timing, rate, plan, stems, sound, written)
}

/// Stream-decode and align legacy-container sound tracks one at a time under
/// an explicit `BudgetPolicy`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_legacy_tracks_with_policy(
    mut file: File,
    input: &Path,
    index: &LegacyIndex,
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    policy: &BudgetPolicy,
    movies: &mut [&mut Mp4Writer],
    stems: Option<(&Path, StemLayout)>,
) -> R<(Value, Value)> {
    let track_count = index.audio_track_count();
    if track_count == 0 {
        if stems.is_some() && movies.is_empty() {
            return Err(format!(
                "premiere_ingest: {} holds no sound to cut into stems",
                input.display()
            ));
        }
        return Ok((
            json!({"tracks": 0, "note": "The source holds no sound."}),
            Value::Null,
        ));
    }
    if let Some((directory, _)) = stems {
        std::fs::create_dir_all(directory).map_err(|e| {
            format!(
                "premiere_ingest: cannot create the stem directory {}: {e}",
                directory.display()
            )
        })?;
    }
    let stem_name = input
        .file_stem()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_owned());

    let mut written: Vec<Value> = Vec::new();
    let mut sound = Value::Null;
    for idx in 0..track_count {
        let mut stream = LegacyAudioStream::open(index, idx, input, &mut file)?;
        let report = stream_one_track(
            &mut file,
            &mut stream,
            idx,
            &stem_name,
            timing,
            rate,
            plan,
            policy,
            movies,
            stems,
            &mut written,
        )?;
        if idx == 0 {
            sound = report;
        }
    }

    finalize_split_report(input, timing, rate, plan, stems, sound, written)
}

fn finalize_split_report(
    input: &Path,
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
    stems: Option<(&Path, StemLayout)>,
    sound: Value,
    written: Vec<Value>,
) -> R<(Value, Value)> {
    let Some((directory, layout)) = stems else {
        return Ok((sound, Value::Null));
    };
    Ok((
        sound,
        json!({
            "action": "split",
            "input": input.display().to_string(),
            "output_dir": directory.display().to_string(),
            "layout": layout.key(),
            "layout_label": layout.label(),
            "frame_rate": rate.key(),
            "duration_ms": plan.output_duration_ms,
            "picture_start_ms": timing.start_delay_ms,
            "tracks": timing.audio_tracks.len(),
            "files": written,
            "note": "Every stem starts with the first picture of the mezzanine and runs for as long as the picture does.",
        }),
    ))
}

/// The directory the stems are written to.
pub(super) fn output_directory(request: &IngestRequest, input: &Path) -> R<PathBuf> {
    match request.output_dir.as_deref() {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if path.as_os_str().is_empty() {
                return Err("premiere_ingest: the output directory is empty".to_owned());
            }
            Ok(path)
        }
        None => Ok(input
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))),
    }
}
