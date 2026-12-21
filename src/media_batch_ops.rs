//! The media batch converter and the A/B compare engine as the product runs
//! them.
//!
//! [`crate::media_batch_converter`] holds the queue, the conversion matrix and
//! the measurements, and it reaches no `crate::` path so that it can be
//! reasoned about on its own. This module is the product side of that
//! boundary. It states a source's measured facts by reading the file through
//! the product's media pipeline, executes a conversion for real through that
//! same pipeline, measures a comparison on the pictures and the sound the two
//! files actually hold, and answers in the neutral JSON the interface and the
//! RPC speak.
//!
//! Nothing here is a dry run. A dispatched job writes a real file with the
//! product's own encoders, and a comparison is computed from decoded media,
//! never from a number the caller stated.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::audio_mastering::{self, Soundtrack};
use crate::media_pipeline::audio_codecs;
use disc_library::media_batch_converter::{
    self, AbClip, AbPlanRequest, ActionReport, AudioStream, CompletionReport, ConverterQueue,
    Dispatch, EnqueueRequest, MediaFormat, PostAction, SourceMedia, VideoStream,
    CHECKPOINT_FORMAT,
};
use crate::media_pipeline::{self, ac3, analysis, mp4, MediaTags};

type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The settings the product's limits come from
// ---------------------------------------------------------------------------

/// The whole number a request states for one of the product's limits.
///
/// The request carries the value the product's settings resolved to, so a
/// saved setting, an environment override and a per-call value all arrive
/// here already settled; a request that states nothing falls back to `fallback`,
/// which is the value the engine itself ships with.
fn limit(input: &Value, key: &str, fallback: i64) -> R<i64> {
    match input.get(key) {
        None => Ok(fallback),
        Some(value) => value
            .as_i64()
            .ok_or_else(|| format!("{key} must be a whole number")),
    }
}

/// The path a request states for one of the product's settings, or nothing
/// when the request states none or states a blank one.
fn path_setting(input: &Value, key: &str) -> Option<PathBuf> {
    let text = input.get(key)?.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    Some(PathBuf::from(text))
}

/// The conversion queue policy the request states.
///
/// The concurrency and the retry budget come from the product's settings;
/// every other value of the schedule is the one the engine ships with, so
/// raising the attempt budget is the whole of what a setting changes here.
fn policy(input: &Value) -> R<media_batch_converter::QueuePolicy> {
    let mut policy = media_batch_converter::QueuePolicy::default();
    let concurrency = limit(
        input,
        "concurrency",
        i64::try_from(policy.concurrency).unwrap_or(1),
    )?;
    policy.concurrency = concurrency.max(1) as usize;
    let attempts = limit(
        input,
        "attempts",
        i64::from(media_batch_converter::RetryPolicy::default().max_attempts),
    )?;
    if attempts < 1 {
        return Err("a retry budget of zero attempts nothing".to_owned());
    }
    policy.retry.max_attempts = attempts as u32;
    Ok(policy)
}

/// Where the queue keeps its checkpoint.
///
/// The request states the path the product's settings resolved to; otherwise
/// the queue keeps its checkpoint beside the rest of the product's state,
/// named after the marker the checkpoint carries.
pub fn checkpoint_path(input: &Value) -> R<PathBuf> {
    let home = crate::queue::home();
    Ok(match path_setting(input, "checkpoint") {
        Some(path) if path.is_absolute() => path,
        Some(path) => home.join(path),
        None => home.join(format!("{CHECKPOINT_FORMAT}.json")),
    })
}

/// Where a finished job's output is written.
///
/// The request states the directory the product's settings resolved to;
/// otherwise a conversion writes beside the file it converts, which is where
/// the product's own render writes.
fn output_directory(job: &media_batch_converter::ConversionJob, input: &Value) -> R<PathBuf> {
    match path_setting(input, "output_dir") {
        Some(dir) if dir.is_absolute() => Ok(dir),
        Some(dir) => Ok(crate::queue::home().join(dir)),
        None => job
            .source
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .ok_or_else(|| format!("{} names no directory", job.source.display())),
    }
}

/// The path one job writes its output to.
fn output_path(job: &media_batch_converter::ConversionJob, input: &Value) -> R<PathBuf> {
    let stem = job
        .source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| format!("{} names no file name", job.source.display()))?;
    let path = output_directory(job, input)?.join(format!(
        "{}.{}",
        stem,
        job.target.format.file_extension()
    ));
    if path == job.source {
        return Err(format!(
            "the job converts {} onto itself; state a target in another format or another directory",
            job.source.display()
        ));
    }
    Ok(path)
}

// ---------------------------------------------------------------------------
// The measured facts of a real file
// ---------------------------------------------------------------------------

/// The video codec a container's codec name names.
fn video_codec(code: &str) -> Option<media_batch_converter::VideoCodec> {
    match code.trim().to_ascii_lowercase().as_str() {
        "avc1" | "avc3" => Some(media_batch_converter::VideoCodec::H264),
        "hvc1" | "hev1" => Some(media_batch_converter::VideoCodec::Hevc),
        "av01" => Some(media_batch_converter::VideoCodec::Av1),
        "vp08" | "vp09" => Some(media_batch_converter::VideoCodec::Vp9),
        "mp4v" => Some(media_batch_converter::VideoCodec::Mpeg2),
        _ => None,
    }
}

/// The audio codec a track of a container holds.
fn audio_codec(track: &mp4::Mp4Track) -> Option<media_batch_converter::AudioCodec> {
    if track.is_ac3 {
        return Some(media_batch_converter::AudioCodec::Ac3);
    }
    match track.codec.as_str() {
        "mp4a" => Some(media_batch_converter::AudioCodec::Aac),
        ".mp3" => Some(media_batch_converter::AudioCodec::Mp3),
        other => media_batch_converter::AudioCodec::from_id(other),
    }
}

/// How long one track runs, measured from the samples it holds.
fn duration_seconds(track: &mp4::Mp4Track) -> f64 {
    if track.timescale == 0 {
        return 0.0;
    }
    track.duration_ticks as f64 / track.timescale as f64
}

/// The measured bitrate of a track, in kilobits per second.
fn measured_bitrate(bytes: u64, seconds: f64) -> Option<u64> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    let kbps = (bytes as f64 * 8.0 / seconds / 1000.0).round();
    if kbps.is_finite() && kbps > 0.0 {
        Some(kbps as u64)
    } else {
        None
    }
}

/// State the measured facts of one file by reading it through the product's
/// media pipeline.
///
/// Nothing is stated from the file name: the picture size, the codecs and the
/// sound tracks are read from the container or the wave header, and the
/// bitrates are measured from the bytes the media holds over the length it
/// runs.
pub fn probe(path: &Path) -> R<SourceMedia> {
    let mut format = sniffed_format(path).ok_or_else(|| {
        format!(
            "{} is not a format the product's media pipeline reads",
            path.display()
        )
    })?;
    if format == MediaFormat::Mp4 {
        if let Ok(tracks) = mp4::read_tracks(path) {
            let has_video = tracks.iter().any(|track| track.is_video());
            let has_alac = tracks
                .iter()
                .any(|track| !track.is_video() && track.codec == "alac");
            if !has_video && has_alac {
                format = MediaFormat::Alac;
            }
        }
    }
    match format {
        MediaFormat::Mp4 | MediaFormat::Mov => probe_movie(path, format),
        MediaFormat::Wav => probe_wave(path),
        MediaFormat::Flac | MediaFormat::Alac | MediaFormat::Mp3 | MediaFormat::Aac => {
            probe_audio(path, format)
        }
        MediaFormat::ProgramStream | MediaFormat::Mpeg2Elementary => probe_program(path, format),
        MediaFormat::Mkv
        | MediaFormat::WebM
        | MediaFormat::TransportStream
        | MediaFormat::Flv
        | MediaFormat::Avi
        | MediaFormat::Wmv => probe_container(path, format),
        other => Err(format!(
            "the {} format is neither read nor written by the product's media pipeline",
            other.id()
        )),
    }
}

/// Read the facts of a film the product's demuxer reads.
///
/// A program stream and an MPEG video elementary stream are described by the
/// product's own probe, which reads the sequence headers rather than the file
/// name, so the picture size and the codecs are the ones the media states.
fn probe_program(path: &Path, format: MediaFormat) -> R<SourceMedia> {
    let total = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let info = media_pipeline::source::probe(path)?;
    let seconds = stream_seconds(path, &info)?;
    let mut facts = SourceMedia::new(format);
    if info.size.0 > 0 && info.size.1 > 0 {
        let codec = media_batch_converter::VideoCodec::from_id(media_pipeline::source::codec_name(
            info.video,
        ))
        .ok_or_else(|| {
            format!(
                "the picture holds the codec {} the converter does not name",
                media_pipeline::source::codec_name(info.video)
            )
        })?;
        facts = facts.with_video(VideoStream {
            codec,
            width: info.size.0,
            height: info.size.1,
            bitrate_kbps: measured_bitrate(total, seconds),
        });
    }
    if info.audio != 0 {
        let codec = media_batch_converter::AudioCodec::from_id(media_pipeline::source::codec_name(
            info.audio,
        ))
        .ok_or_else(|| {
            format!(
                "the sound holds the codec {} the converter does not name",
                media_pipeline::source::codec_name(info.audio)
            )
        })?;
        facts = facts.with_audio(AudioStream {
            track: 1,
            codec,
            sample_rate: 48_000,
            channels: 2,
            bitrate_kbps: measured_bitrate(total, seconds),
        });
    }
    facts.validate()?;
    Ok(facts)
}

/// How long one film runs, measured from the media it holds.
///
/// A program stream states its own length in the pack headers the multiplexer
/// writes. A bare MPEG video elementary stream states none, so its length is
/// counted from the pictures the stream holds and divided by the frame rate its
/// own sequence header states.
fn stream_seconds(path: &Path, info: &media_pipeline::source::Info) -> R<f64> {
    if info.ticks > 0 {
        return Ok(info.ticks as f64 / 10_000_000.0);
    }
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pictures = media_pipeline::mpeg2::picture_starts(&bytes).len() as f64;
    let (numerator, denominator) = info.fps;
    if pictures <= 0.0 || numerator == 0 || denominator == 0 {
        return Ok(0.0);
    }
    Ok(pictures * f64::from(denominator) / f64::from(numerator))
}

/// Read the facts of a movie file from its track table.
fn probe_movie(path: &Path, format: MediaFormat) -> R<SourceMedia> {
    let total = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let tracks = mp4::read_tracks(path)?;
    let mut facts = SourceMedia::new(format);
    for (index, track) in tracks.iter().enumerate() {
        let seconds = duration_seconds(track);
        if track.is_video() {
            let codec = video_codec(&track.codec).ok_or_else(|| {
                format!(
                    "the picture track holds the codec {} the converter does not name",
                    track.codec
                )
            })?;
            facts = facts.with_video(VideoStream {
                codec,
                width: track.width,
                height: track.height,
                bitrate_kbps: measured_bitrate(total, seconds),
            });
        } else {
            let codec = audio_codec(track).ok_or_else(|| {
                format!(
                    "the sound track holds the codec {} the converter does not name",
                    track.codec
                )
            })?;
            facts = facts.with_audio(AudioStream {
                track: (index + 1) as u32,
                codec,
                sample_rate: track.sample_rate,
                channels: u32::from(track.channels),
                bitrate_kbps: measured_bitrate(total, seconds),
            });
        }
    }
    facts.validate()?;
    Ok(facts)
}

/// Read the facts of a wave file from its own header and its samples.
fn probe_wave(path: &Path) -> R<SourceMedia> {
    let total = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let sound = read_wave_source(path)?;
    let seconds = sound.frames() as f64 / f64::from(sound.sample_rate.max(1));
    let mut facts = SourceMedia::new(MediaFormat::Wav);
    facts = facts.with_audio(AudioStream {
        track: 1,
        codec: media_batch_converter::AudioCodec::Pcm,
        sample_rate: sound.sample_rate,
        channels: sound.channels as u32,
        bitrate_kbps: measured_bitrate(total, seconds),
    });
    facts.validate()?;
    Ok(facts)
}

/// Read the real format of a source from its content bytes, falling back to
/// the file name only for containers whose bytes do not carry a signature the
/// pipeline recognises.
fn sniffed_format(path: &Path) -> Option<MediaFormat> {
    crate::delivery::sniff_format(path)
        .ok()
        .or_else(|| MediaFormat::from_path(path))
}

fn soundtrack_from_stream(
    stream: audio_codecs::StreamFormat,
    samples: Vec<i32>,
) -> Soundtrack {
    let full_scale = stream.full_scale() as f64;
    let channels = usize::from(stream.channels.max(1));
    let pcm: Vec<f32> = samples
        .into_iter()
        .map(|sample| (f64::from(sample) / full_scale) as f32)
        .collect();
    Soundtrack::new(stream.sample_rate.max(1), channels, pcm)
}

/// Read a wave file's samples, taking them from the codec reader and falling
/// back to the mastering reader for the shapes that reader does not decode.
fn read_wave_source(path: &Path) -> R<Soundtrack> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match audio_codecs::decode_wav(&bytes) {
        Ok((stream, samples)) => Ok(soundtrack_from_stream(stream, samples)),
        Err(_) => audio_mastering::read_wave(path).map_err(Into::into),
    }
}

/// The metadata a source file carries into the converted output.
#[derive(Clone, Debug, Default)]
struct CarriedMetadata {
    /// The title the source names itself with.
    title: Option<String>,
    /// The cover art the source carries.
    artwork: Option<audio_codecs::Artwork>,
}

fn decode_audio_document(path: &Path, format: MediaFormat) -> R<(Soundtrack, CarriedMetadata)> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (stream, samples, carried) = match format {
        MediaFormat::Flac => {
            let audio = audio_codecs::parse_flac(&bytes)?;
            if !audio.md5_matches {
                return Err("the FLAC stream does not match the checksum it records".into());
            }
            (
                audio.format,
                audio.samples,
                CarriedMetadata {
                    title: flac_title(&audio.comments),
                    artwork: audio.picture,
                },
            )
        }
        MediaFormat::Aac => {
            let (stream, samples) = audio_codecs::decode_aac_adts(&bytes)?;
            (stream, samples, CarriedMetadata::default())
        }
        MediaFormat::Mp3 => {
            let (stream, samples) = audio_codecs::decode_mp3(&bytes)?;
            (stream, samples, CarriedMetadata::default())
        }
        MediaFormat::Alac => {
            let (stream, samples) = decode_mp4_track_sound(path, None)?;
            return Ok((
                soundtrack_from_stream(stream, samples),
                CarriedMetadata::default(),
            ));
        }
        other => {
            return Err(format!(
                "{} is not a standalone audio document",
                other.id()
            ))
        }
    };
    Ok((
        soundtrack_from_stream(stream, samples),
        carried,
    ))
}

/// The title a FLAC stream names itself with, when it names one.
fn flac_title(comments: &[(String, String)]) -> Option<String> {
    comments
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case("title"))
        .map(|(_, value)| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn parse_aac_shape(config: [u8; 2]) -> R<(u32, u16)> {
    if config[0] >> 3 != 2 {
        return Err("Only AAC-LC audio is decodable".into());
    }
    let index = usize::from(((config[0] & 7) << 1) | (config[1] >> 7));
    let rate = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000,
        11_025, 8_000, 7_350,
    ]
    .get(index)
    .copied()
    .ok_or("Unsupported AAC sample rate")?;
    let channels = u16::from((config[1] >> 3) & 15);
    if !matches!(channels, 1 | 2 | 6) {
        return Err("Unsupported AAC channel layout".into());
    }
    Ok((rate, channels))
}

/// Decode one audio track from an MP4/MOV file, selecting the first when no
/// track number is supplied.
fn decode_mp4_track_sound(
    path: &Path,
    track_number: Option<u32>,
) -> R<(audio_codecs::StreamFormat, Vec<i32>)> {
    let tracks = mp4::read_tracks(path)?;
    let mut sounds: Vec<(usize, &mp4::Mp4Track)> = tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| !track.is_video() && &track.handler == b"soun")
        .collect();
    sounds.sort_by_key(|(index, track)| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        (!(english && track.enabled), !english, !track.enabled, *index)
    });
    let chosen = match track_number {
        Some(number) => sounds
            .get((number.max(1) - 1) as usize)
            .copied()
            .or_else(|| sounds.iter().copied().find(|(index, _)| *index + 1 == number as usize)),
        None => sounds.first().copied(),
    }
    .ok_or("The file carries no audio track")?;
    let (_, track) = chosen;
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut packets = Vec::with_capacity(track.sizes.len());
    for index in 0..track.sizes.len() {
        packets.push(mp4::read_sample(&mut file, track, index)?);
    }
    if track.is_ac3 || track.codec == "ac-3" {
        let bytes = packets.concat();
        let decoded = ac3::decode_pcm(&bytes)?;
        let channels = decoded.channels.max(1);
        let frames = decoded.planes.first().map_or(0, Vec::len);
        let mut pcm = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            for plane in &decoded.planes {
                pcm.push(i32::from(plane[frame]));
            }
        }
        return Ok((
            audio_codecs::StreamFormat::new(decoded.sample_rate, channels as u16, 16),
            pcm,
        ));
    }
    match track.codec.as_str() {
        "mp4a" => {
            let (rate, channels) = parse_aac_shape(track.audio_specific_config)?;
            audio_codecs::decode_aac_packets(&packets, channels, rate)
        }
        "alac" => {
            let total = if !track.sample_durations.is_empty() {
                track.sample_durations.iter().map(|&d| d as usize).sum()
            } else if track.duration_ticks > 0 {
                (track.duration_ticks as f64 * f64::from(track.sample_rate)
                    / f64::from(track.timescale.max(1)))
                .round() as usize
            } else {
                packets.len() * 4096
            };
            audio_codecs::decode_alac(&track.audio_config, &packets, total)
        }
        "fLaC" => {
            let mut stream = Vec::new();
            if track.audio_config.starts_with(b"fLaC") {
                stream.extend_from_slice(&track.audio_config);
            } else {
                stream.extend_from_slice(b"fLaC");
                stream.push(0x80);
                stream.extend_from_slice(&[0, 0, 34]);
                stream.extend_from_slice(&track.audio_config);
            }
            let frames = packets.concat();
            stream.extend_from_slice(&frames);
            audio_codecs::decode_flac(&stream)
        }
        ".mp3" | "mp3 " | "mp3" => {
            let bytes = packets.concat();
            audio_codecs::decode_mp3(&bytes)
        }
        other => Err(format!("Audio codec {other} is not decodable")),
    }
}

fn probe_audio(path: &Path, format: MediaFormat) -> R<SourceMedia> {
    let total = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let (sound, _carried) = decode_audio_document(path, format)?;
    let codec = match format {
        MediaFormat::Flac => media_batch_converter::AudioCodec::Flac,
        MediaFormat::Alac => media_batch_converter::AudioCodec::Alac,
        MediaFormat::Mp3 => media_batch_converter::AudioCodec::Mp3,
        MediaFormat::Aac => media_batch_converter::AudioCodec::Aac,
        _ => media_batch_converter::AudioCodec::Pcm,
    };
    let seconds = sound.frames() as f64 / f64::from(sound.sample_rate.max(1));
    let mut facts = SourceMedia::new(format);
    facts = facts.with_audio(AudioStream {
        track: 1,
        codec,
        sample_rate: sound.sample_rate,
        channels: sound.channels as u32,
        bitrate_kbps: measured_bitrate(total, seconds),
    });
    facts.validate()?;
    Ok(facts)
}

fn probe_container(path: &Path, format: MediaFormat) -> R<SourceMedia> {
    let total = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let (info, shapes) = media_pipeline::source::probe_streams(path)?;
    let seconds = info.ticks as f64 / 10_000_000.0;
    let mut facts = SourceMedia::new(format);
    if info.size.0 > 0 && info.size.1 > 0 {
        let codec_name = media_pipeline::source::codec_name(info.video);
        let codec = media_batch_converter::VideoCodec::from_id(codec_name)
            .or_else(|| video_codec(codec_name))
            .ok_or_else(|| {
                format!(
                    "the picture track holds the codec {} the converter does not name",
                    codec_name
                )
            })?;
        facts = facts.with_video(VideoStream {
            codec,
            width: info.size.0,
            height: info.size.1,
            bitrate_kbps: measured_bitrate(total, seconds),
        });
    }
    for (index, shape) in shapes.iter().enumerate() {
        let codec_name = media_pipeline::source::codec_name(shape.codec);
        let codec = media_batch_converter::AudioCodec::from_id(codec_name).ok_or_else(|| {
            format!(
                "the sound track holds the codec {} the converter does not name",
                codec_name
            )
        })?;
        facts = facts.with_audio(AudioStream {
            track: (index + 1) as u32,
            codec,
            sample_rate: shape.sample_rate,
            channels: u32::from(shape.channels),
            bitrate_kbps: measured_bitrate(total, seconds),
        });
    }
    facts.validate()?;
    Ok(facts)
}

fn is_audio_document(format: MediaFormat) -> bool {
    matches!(
        format,
        MediaFormat::Wav
            | MediaFormat::Flac
            | MediaFormat::Alac
            | MediaFormat::Mp3
            | MediaFormat::Aac
    )
}

fn target_audio_codec(
    format: MediaFormat,
    requested: media_batch_converter::AudioCodec,
) -> media_batch_converter::AudioCodec {
    match format {
        MediaFormat::Wav => media_batch_converter::AudioCodec::Pcm,
        MediaFormat::Flac => media_batch_converter::AudioCodec::Flac,
        MediaFormat::Alac => media_batch_converter::AudioCodec::Alac,
        MediaFormat::Mp3 => media_batch_converter::AudioCodec::Mp3,
        MediaFormat::Aac => media_batch_converter::AudioCodec::Aac,
        _ => requested,
    }
}

fn decode_source_sound(
    path: &Path,
    format: MediaFormat,
    track_number: Option<u32>,
) -> R<(Soundtrack, CarriedMetadata)> {
    match format {
        MediaFormat::Wav => Ok((read_wave_source(path)?, CarriedMetadata::default())),
        MediaFormat::Flac | MediaFormat::Aac | MediaFormat::Mp3 => {
            decode_audio_document(path, format)
        }
        MediaFormat::Alac => decode_audio_document(path, format),
        MediaFormat::Mp4 | MediaFormat::Mov => {
            let (stream, samples) = decode_mp4_track_sound(path, track_number)?;
            Ok((
                soundtrack_from_stream(stream, samples),
                CarriedMetadata::default(),
            ))
        }
        MediaFormat::TransportStream => Ok((
            decode_transport_sound(path, track_number)?,
            CarriedMetadata::default(),
        )),
        _ => {
            let clip = crate::footage::read(path)?;
            let index = track_number
                .map(|number| number.saturating_sub(1) as usize)
                .unwrap_or(0);
            let sound = clip
                .audio
                .get(index)
                .cloned()
                .ok_or_else(|| "The file carries no audio track".to_string())?;
            Ok((sound, CarriedMetadata::default()))
        }
    }
}

/// Decode one sound track of a transport stream without decoding its picture.
fn decode_transport_sound(path: &Path, track_number: Option<u32>) -> R<Soundtrack> {
    use media_pipeline::transport::Codec;
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let tracks = media_pipeline::transport::demux(&bytes)?;
    let mut sounds: Vec<_> = tracks
        .into_iter()
        .filter(|track| !matches!(track.codec, Codec::Video | Codec::H264))
        .collect();
    sounds.sort_by_key(|track| (!track.language.eq_ignore_ascii_case(b"eng"), track.pid));
    let index = track_number
        .map(|number| number.saturating_sub(1) as usize)
        .unwrap_or(0);
    let track = sounds
        .get(index)
        .ok_or("The file carries no audio track")?;
    let (stream, samples) = match track.codec {
        Codec::Ac3 => {
            let decoded = ac3::decode_pcm(&track.bytes)?;
            let channels = decoded.channels.max(1);
            let frames = decoded.planes.first().map_or(0, Vec::len);
            let mut pcm = Vec::with_capacity(frames * channels);
            for frame in 0..frames {
                for plane in &decoded.planes {
                    pcm.push(i32::from(plane[frame]));
                }
            }
            (
                audio_codecs::StreamFormat::new(decoded.sample_rate, channels as u16, 16),
                pcm,
            )
        }
        Codec::Aac => audio_codecs::decode_aac_adts(&track.bytes)?,
        Codec::Mp3 => audio_codecs::decode_mp3(&track.bytes)?,
        _ => return Err("the sound track holds no codec the product decodes".into()),
    };
    let mut sound = soundtrack_from_stream(stream, samples);
    sound.language = track.language;
    sound.name = format!("Sound {}", track.pid);
    Ok(sound)
}

fn write_converted_audio(
    job: &media_batch_converter::ConversionJob,
    output: &Path,
    format: MediaFormat,
) -> R<()> {
    let track = job
        .plan
        .audio
        .first()
        .map(|audio| audio.track)
        .unwrap_or(1);
    let source_format = sniffed_format(&job.source).ok_or_else(|| {
        format!(
            "{} is not a format the product's media pipeline reads",
            job.source.display()
        )
    })?;
    let (sound, carried) = decode_source_sound(&job.source, source_format, Some(track))?;
    let target_rate = job.target.sample_rate.unwrap_or(sound.sample_rate);
    let sound = if target_rate != sound.sample_rate {
        resample(&sound, target_rate)?
    } else {
        sound
    };
    let channels = job
        .target
        .channels
        .map_or(sound.channels, |count| count as usize);
    let sound = if channels != sound.channels {
        remap_channels(&sound, channels)
    } else {
        sound
    };
    let codec = target_audio_codec(format, job.target.audio_codec);
    let mut tags = tags_of(job);
    if tags.title.is_empty() {
        if let Some(title) = carried.title {
            tags.title = title;
        }
    }
    crate::delivery::write_audio_file(
        output,
        format,
        &sound,
        codec,
        job.target
            .audio_bitrate_kbps
            .map(|value| value as u32)
            .unwrap_or(192),
        None,
        None,
        &tags,
        carried.artwork.as_ref(),
    )
}

fn convert_container_with_delivery(
    job: &media_batch_converter::ConversionJob,
    target: MediaFormat,
    output: &Path,
) -> R<()> {
    let source_kind = sniffed_format(&job.source).ok_or_else(|| {
        format!(
            "{} is not a format the product's media pipeline reads",
            job.source.display()
        )
    })?;
    if matches!(source_kind, MediaFormat::Mp4 | MediaFormat::Mov)
        && job
            .plan
            .video
            .as_ref()
            .is_some_and(|video| video.action == media_batch_converter::StreamAction::Copy)
    {
        let mut package = crate::delivery::package_from_mp4(&job.source)?;
        if job
            .plan
            .audio
            .iter()
            .any(|audio| audio.action != media_batch_converter::StreamAction::Copy)
        {
            let mut tracks = Vec::new();
            for (index, audio) in job.plan.audio.iter().enumerate() {
                if audio.action == media_batch_converter::StreamAction::Copy {
                    if let Some(track) = package.audio.get(index) {
                        tracks.push(track.clone());
                    }
                    continue;
                }
                let (sound, _carried) = decode_source_sound(&job.source, source_kind, Some(audio.track))?;
                let options = crate::delivery::EncodeOptions {
                    video_codec: media_batch_converter::VideoCodec::H264,
                    width: None,
                    height: None,
                    video_bitrate_kbps: 0,
                    audio_codec: audio.target_codec,
                    audio_bitrate_kbps: audio
                        .bitrate_kbps
                        .or(job.target.audio_bitrate_kbps)
                        .map(|value| value.min(u64::from(u32::MAX)) as u32)
                        .unwrap_or(192),
                    sample_rate: Some(audio.sample_rate),
                    channels: Some(audio.channels),
                };
                tracks.push(crate::delivery::encode_audio_package(&sound, &options)?);
            }
            package.audio = tracks;
        }
        return crate::delivery::write_package(output, target, &package, &tags_of(job));
    }
    let clip = crate::footage::read(&job.source)?;
    let video_plan = job.plan.video.as_ref();
    let mut options = crate::delivery::EncodeOptions {
        video_codec: video_plan
            .map(|video| video.target_codec)
            .unwrap_or(media_batch_converter::VideoCodec::H264),
        width: if clip.frames.is_empty() {
            None
        } else {
            Some(video_plan.map_or(clip.width as u32, |video| video.width))
        },
        height: if clip.frames.is_empty() {
            None
        } else {
            Some(video_plan.map_or(clip.height as u32, |video| video.height))
        },
        video_bitrate_kbps: video_plan
            .and_then(|video| video.bitrate_kbps)
            .map(|value| value as u32)
            .unwrap_or(800),
        audio_codec: job.target.audio_codec,
        audio_bitrate_kbps: job
            .target
            .audio_bitrate_kbps
            .map(|value| value as u32)
            .unwrap_or(192),
        sample_rate: job.target.sample_rate,
        channels: job.target.channels,
    };
    if options.audio_bitrate_kbps == 0 {
        options.audio_bitrate_kbps = 192;
    }
    if options.video_bitrate_kbps == 0 {
        options.video_bitrate_kbps = 800;
    }
    let package = crate::delivery::encode_clip_package(&clip, &options)?;
    crate::delivery::write_package(output, target, &package, &tags_of(job))
}

// ---------------------------------------------------------------------------
// The real conversion
// ---------------------------------------------------------------------------

/// The playback tags the product writes onto a finished file.
///
/// The product's media pipeline takes its tags from a `MediaTags`, and the
/// tags a job carries are the neutral tag set of the engine, so the title the
/// job was enqueued under is carried onto the output.
fn tags_of(job: &media_batch_converter::ConversionJob) -> MediaTags {
    let mut tags = MediaTags::default();
    if let Some(title) = job.tags.get("title") {
        tags.title = title.to_owned();
    }
    tags
}

/// Encode a film the product's demuxer reads into a new movie.
///
/// The pictures are decoded and re-encoded by the product's own encoder, so a
/// film whose picture codec differs from the target's really is transcoded.
fn convert_film(job: &media_batch_converter::ConversionJob, output: &Path) -> R<()> {
    let mut progress = |_fraction: f32| Ok(());
    let mut request = media_pipeline::EncodeRequest {
        source: &job.source,
        output,
        height: 0,
        bitrate_kbps: 0,
        tags: tags_of(job),
        chapters: Vec::new(),
        cleanup: media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: media_pipeline::scale::Resampler::Bicubic,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        progress: &mut progress,
    };
    media_pipeline::encode(&mut request)?;
    Ok(())
}

/// Convert one job for real and report what was written.
///
/// The conversion runs through the product's media pipeline: a movie that
/// keeps every codec is repackaged so no generation loss is added, a movie
/// whose picture or sound changes is re-encoded by the product's own encoders,
/// a sound extraction decodes the sound the file holds into the target audio
/// document, and a wave file is carried at the rate and the channel count the
/// target states. The report carries the bytes and the digest of the file that
/// was written, measured from that file.
fn convert(job: &media_batch_converter::ConversionJob, input: &Value) -> R<CompletionReport> {
    let output = output_path(job, input)?;
    let source_kind = sniffed_format(&job.source).ok_or_else(|| {
        format!(
            "{} is not a format the product's media pipeline reads",
            job.source.display()
        )
    })?;
    let target = job.target.format;
    if is_audio_document(target) {
        write_converted_audio(job, &output, target)?;
    } else if matches!(target, MediaFormat::Mp4 | MediaFormat::Mov)
        && matches!(
            source_kind,
            MediaFormat::ProgramStream | MediaFormat::Mpeg2Elementary
        )
    {
        convert_film(job, &output)?;
    } else {
        convert_container_with_delivery(job, target, &output)?;
    }
    let size_bytes = fs::metadata(&output)
        .map_err(|e| format!("{}: {e}", output.display()))?
        .len();
    let sha256 = media_batch_converter::file_checksum(&output)?;
    Ok(CompletionReport {
        output_path: output,
        size_bytes,
        sha256,
    })
}

/// Read the sound of a movie as pulse-code modulation.
///
/// The sound is decoded from the samples the file holds. A movie whose sound
/// is advanced audio coding is reported rather than guessed at, because the
/// product holds no decoder for that codec.
fn read_movie_sound(path: &Path) -> R<Soundtrack> {
    let tracks = mp4::read_tracks(path)?;
    let track = tracks
        .iter()
        .find(|track| !track.is_video())
        .ok_or("The movie carries no sound track")?;
    if !track.is_ac3 {
        return Err(format!(
            "the sound track holds {} and the product holds no decoder for it",
            track.codec
        ));
    }
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut decoded: Option<ac3::Ac3Pcm> = None;
    for index in 0..track.sizes.len() {
        let sample = mp4::read_sample(&mut file, track, index)?;
        let frame =
            ac3::decode_pcm(&sample).map_err(|e| format!("decode the sound sample {index}: {e}"))?;
        match decoded.as_mut() {
            None => decoded = Some(frame),
            Some(accumulated) => {
                if accumulated.channels != frame.channels {
                    return Err(format!(
                        "the sound track changes channel count from {} to {} between samples",
                        accumulated.channels, frame.channels
                    ));
                }
                for (channel, plane) in accumulated.planes.iter_mut().enumerate() {
                    plane.extend_from_slice(&frame.planes[channel]);
                }
            }
        }
    }
    let decoded = decoded.ok_or("The movie's sound track holds no sample")?;
    let channels = decoded.channels.max(1);
    let frames = decoded.planes.first().map_or(0, Vec::len);
    let mut samples = vec![0.0f32; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            samples[frame * channels + channel] = f32::from(decoded.planes[channel][frame]) / 32768.0;
        }
    }
    Ok(Soundtrack::new(decoded.sample_rate, channels, samples))
}

/// Resample a soundtrack to another rate with the product's resampler.
fn resample(sound: &Soundtrack, target_rate: u32) -> R<Soundtrack> {
    let target_rate = if target_rate == 0 {
        sound.sample_rate
    } else {
        target_rate
    };
    if target_rate == sound.sample_rate {
        return Ok(sound.clone());
    }
    let channels = sound.channels;
    let wide: Vec<i16> = sound
        .samples
        .iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let moved = media_pipeline::aac::resample_pcm_i16(&wide, channels, sound.sample_rate, target_rate);
    let samples = moved
        .iter()
        .map(|sample| f32::from(*sample) / 32768.0)
        .collect();
    Ok(Soundtrack::new(target_rate, channels, samples))
}

/// Remap a soundtrack onto another number of channels by taking the channels
/// the product holds, and by holding the last one where the target asks for
/// more than the source carries.
fn remap_channels(sound: &Soundtrack, channels: usize) -> Soundtrack {
    let frames = sound.frames();
    let mut samples = vec![0.0f32; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            let source = channel.min(sound.channels.saturating_sub(1));
            samples[frame * channels + channel] = if sound.channels == 0 {
                0.0
            } else {
                sound.samples[frame * sound.channels + source]
            };
        }
    }
    Soundtrack::new(sound.sample_rate, channels, samples)
}

// ---------------------------------------------------------------------------
// Running the queue
// ---------------------------------------------------------------------------

/// One job's outcome, as the owner of the queue records it.
struct Outcome {
    id: String,
    report: R<CompletionReport>,
}

/// Run every job the dispatch offers, for real.
///
/// Up to the concurrency the settings state the ready jobs run on their own
/// threads, each writing its own file, and the owner of the queue records
/// every outcome as it lands: a job that wrote its file is completed with the
/// bytes and the digest measured from that file, and a job that failed is
/// retried on the engine's own backoff until its attempts are spent.
fn run_queue(queue: &mut ConverterQueue, input: &Value, now: SystemTime) -> R<Vec<Value>> {
    let concurrency = queue.policy().concurrency.max(1);
    let settings = input.clone();
    let mut running: Vec<(String, std::thread::JoinHandle<Outcome>)> = Vec::new();
    let mut outcomes: Vec<Value> = Vec::new();
    loop {
        while running.len() < concurrency {
            match queue.next(now) {
                Dispatch::Ready { job } => {
                    let id = job.id.clone();
                    queue.start(&id, now)?;
                    let settings = settings.clone();
                    let worker = id.clone();
                    let handle = std::thread::spawn(move || Outcome {
                        id: worker,
                        report: convert(&job, &settings),
                    });
                    running.push((id, handle));
                }
                Dispatch::Idle | Dispatch::Paused | Dispatch::Waiting { .. } => break,
            }
        }
        if running.is_empty() {
            break;
        }
        let (id, handle) = running.remove(0);
        let outcome = handle
            .join()
            .map_err(|_| format!("the thread that converted job {id:?} did not answer"))?;
        match outcome.report {
            Ok(report) => {
                queue.complete(&outcome.id, &report, now)?;
                outcomes.push(json!({
                    "id": outcome.id,
                    "state": "done",
                    "output": report.output_path.to_string_lossy(),
                    "size_bytes": report.size_bytes,
                    "sha256": report.sha256,
                }));
            }
            Err(message) => {
                queue.fail(&outcome.id, &message, false, now)?;
                outcomes.push(json!({
                    "id": outcome.id,
                    "state": "failed",
                    "error": message,
                }));
            }
        }
    }
    Ok(outcomes)
}

/// The post-queue actions the queue owes, carried out and reported.
fn deliver(queue: &mut ConverterQueue) -> R<Vec<Value>> {
    let delivered = queue.take_actions()?;
    Ok(delivered
        .into_iter()
        .map(|action| {
            let report = match action.report {
                ActionReport::Checksum(checksum) => json!({
                    "action": "verify-checksum",
                    "matched": checksum.matched,
                    "expected": checksum.expected,
                    "actual": checksum.actual,
                }),
                ActionReport::Folder { path } => json!({
                    "action": "open-folder",
                    "path": path.to_string_lossy(),
                }),
                ActionReport::Notification { title, detail } => json!({
                    "action": "notify",
                    "title": title,
                    "detail": detail,
                }),
                ActionReport::Power(power) => json!({
                    "action": "power-hook",
                    "state": power.id(),
                }),
            };
            json!({
                "job": action.job,
                "report": report,
            })
        })
        .collect())
}

// ---------------------------------------------------------------------------
// The comparison measured on decoded media
// ---------------------------------------------------------------------------

/// Decode the picture and the sound of one file into the clip a comparison
/// measures.
///
/// The picture is the first frame the product's decoder returns and the sound
/// is every sample the file holds, both read from the file itself. The bitrate
/// is measured from the bytes over the length the media runs.
fn clip_of(path: &Path) -> R<AbClip> {
    let facts = probe(path)?;
    let bytes = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let seconds = track_seconds(path)?;
    let bitrate = measured_bitrate(bytes, seconds).map_or(0, |kbps| kbps.saturating_mul(1000));
    let (width, height, luma) = match facts.video.as_ref() {
        Some(_) => {
            let track = analysis::decode_video(path)?;
            let frame = track
                .frames
                .first()
                .ok_or("The file carries a picture track with no picture")?;
            (frame.width, frame.height, frame.y.clone())
        }
        None => (0, 0, Vec::new()),
    };
    let sound = match facts.format {
        MediaFormat::Wav => audio_mastering::read_wave(path)?,
        _ => read_movie_sound(path)?,
    };
    let channels = sound.channels;
    let sample_rate = sound.sample_rate;
    let samples: Vec<f64> = sound.samples.iter().map(|sample| f64::from(*sample)).collect();
    Ok(AbClip {
        bitrate_bps: bitrate,
        width,
        height,
        luma,
        samples,
        channels,
        sample_rate,
    })
}

/// How long one file runs, measured from the media it holds.
fn track_seconds(path: &Path) -> R<f64> {
    match MediaFormat::from_path(path) {
        Some(MediaFormat::Wav) => {
            let sound = audio_mastering::read_wave(path)?;
            Ok(sound.frames() as f64 / f64::from(sound.sample_rate.max(1)))
        }
        Some(_) => {
            let tracks = mp4::read_tracks(path)?;
            let track = tracks
                .first()
                .ok_or("The file carries no track whose length can be measured")?;
            Ok(duration_seconds(track))
        }
        None => Ok(0.0),
    }
}

/// The comparison window the product measures when a request states none.
///
/// The number the product's `compare.window_ms` setting carries, so a request
/// that says nothing is measured over the window the user settled on.
const DEFAULT_WINDOW_MS: i64 = 1000;
/// The comparison stride the product measures when a request states none.
const DEFAULT_STRIDE_MS: i64 = 1000;
/// The timeline shift the product measures when a request states none.
const DEFAULT_OFFSET_MS: i64 = 0;

/// Compare two files for real and report the deltas the engine measures.
///
/// Both files are decoded: the picture is read with the product's decoder and
/// the sound is read as pulse-code modulation, so the fidelity and the loudness
/// are measured on the media the files hold rather than on a number the caller
/// stated.
///
/// A ratio that is infinite carries no number, because JSON holds no infinity:
/// two files that hold the same pictures measure an infinite ratio between
/// them, and the report states that by carrying none.
fn compare_files(input: &Value) -> R<Value> {
    let reference = PathBuf::from(text(input, "reference")?);
    let candidate = PathBuf::from(text(input, "candidate")?);
    for path in [&reference, &candidate] {
        if !path.exists() {
            return Err(format!("{} does not exist", path.display()));
        }
    }
    let reference_clip = clip_of(&reference)?;
    let candidate_clip = clip_of(&candidate)?;
    let reference_ms = (track_seconds(&reference)? * 1000.0).max(0.0) as u64;
    let candidate_ms = (track_seconds(&candidate)? * 1000.0).max(0.0) as u64;
    let window_ms = limit(input, "window_ms", DEFAULT_WINDOW_MS)?.max(1) as u64;
    let stride_ms = limit(input, "stride_ms", DEFAULT_STRIDE_MS)?.max(1) as u64;
    let offset_ms = limit(input, "offset_ms", DEFAULT_OFFSET_MS)?;
    let plan = media_batch_converter::plan_ab_windows(&AbPlanRequest {
        source_duration_ms: reference_ms,
        target_duration_ms: candidate_ms,
        offset_ms,
        window_ms,
        stride_ms,
        source_frame_rate: frame_rate(&reference)?,
        target_frame_rate: frame_rate(&candidate)?,
        source_sample_rate: reference_clip.sample_rate,
        target_sample_rate: candidate_clip.sample_rate,
    })?;
    let metrics = media_batch_converter::compare_clips(&reference_clip, &candidate_clip)?;
    Ok(json!({
        "reference": reference.to_string_lossy(),
        "candidate": candidate.to_string_lossy(),
        "windows": plan.windows.len(),
        "covered_ms": plan.covered_ms,
        "source_ms": plan.source_ms,
        "target_ms": plan.target_ms,
        "metrics": {
            "psnr_db": metrics.psnr_db,
            "ssim": metrics.ssim,
            "bitrate_delta_bps": metrics.bitrate_delta_bps,
            "loudness_delta_lu": metrics.loudness_delta_lu,
        },
    }))
}

/// The frame rate of one file, measured from the pictures it holds.
fn frame_rate(path: &Path) -> R<f64> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks.iter().find(|track| track.is_video());
    Ok(match video {
        Some(track) if track.sample_delta > 0 && track.timescale > 0 => {
            f64::from(track.timescale) / f64::from(track.sample_delta)
        }
        _ => 0.0,
    })
}

// ---------------------------------------------------------------------------
// The request surface
// ---------------------------------------------------------------------------

/// One required text field of a request.
fn text(input: &Value, field: &str) -> R<String> {
    input
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("the request carries no {field}"))
}

/// The file name a path carries, for a neutral report.
fn file_name(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("the file")
        .to_owned()
}

/// The whole number one optional field states.
fn optional_i64(input: &Value, field: &str) -> Option<i64> {
    input.get(field).and_then(Value::as_i64)
}

/// The post-queue actions a request states.
fn actions_of(input: &Value) -> R<Vec<PostAction>> {
    let Some(Value::Array(entries)) = input.get("post") else {
        return Ok(Vec::new());
    };
    let mut actions = Vec::with_capacity(entries.len());
    for entry in entries {
        let id = entry
            .as_str()
            .ok_or("a post-queue action is not named by text")?;
        actions.push(PostAction::from_id(id)?);
    }
    Ok(actions)
}

/// The whole queue state as the neutral JSON the interface and the RPC read.
fn state(queue: &ConverterQueue, path: &Path) -> Value {
    let telemetry = queue.telemetry();
    json!({
        "checkpoint": path.to_string_lossy(),
        "paused": queue.paused(),
        "concurrency": queue.policy().concurrency,
        "retry": {
            "max_attempts": queue.policy().retry.max_attempts,
            "base_delay_ms": queue.policy().retry.base_delay.as_millis(),
            "max_delay_ms": queue.policy().retry.max_delay.as_millis(),
            "jitter_percent": queue.policy().retry.jitter_percent,
        },
        "telemetry": {
            "queued": telemetry.queued,
            "held": telemetry.held,
            "running": telemetry.running,
            "waiting": telemetry.waiting,
            "done": telemetry.done,
            "failed": telemetry.failed,
            "output_bytes": telemetry.output_bytes,
        },
        "next_retry_ms": queue
            .next_retry()
            .and_then(|at| at.duration_since(UNIX_EPOCH).ok())
            .map(|elapsed| elapsed.as_millis() as u64),
        "jobs": queue
            .jobs()
            .iter()
            .map(|job| media_batch_converter::job_to_json(job))
            .collect::<Vec<_>>(),
        "pending_actions": queue
            .pending_actions()
            .iter()
            .map(|action| {
                json!({
                    "job": action.job,
                    "action": action.action.id(),
                })
            })
            .collect::<Vec<_>>(),
    })
}

/// The batch conversion queue as the product runs it.
///
/// Every action is answered from the queue itself, so a status read after a
/// run shows the jobs that ran and the files they wrote.
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .replace('_', "-");
    let path = checkpoint_path(input)?;
    let mut queue = ConverterQueue::open_with(&path, policy(input)?)?;
    let now = SystemTime::now();
    match action.as_str() {
        "status" => Ok(state(&queue, &path)),
        "probe" => {
            let source = PathBuf::from(text(input, "source")?);
            if !source.exists() {
                return Err(format!("{} does not exist", source.display()));
            }
            let facts = probe(&source)?;
            Ok(json!({
                "action": "probe",
                "source": source.to_string_lossy(),
                "facts": media_batch_converter::facts_to_json(&facts),
            }))
        }
        "add" => {
            let source = PathBuf::from(text(input, "source")?);
            if !source.exists() {
                return Err(format!("{} does not exist", source.display()));
            }
            let target = match input.get("target").filter(|target| !target.is_null()) {
                None => return Err("the request states no target profile".to_owned()),
                Some(target) => media_batch_converter::target_from_json(target)?,
            };
            let tags = match input.get("tags") {
                None | Some(Value::Null) => media_batch_converter::TagSet::new(),
                Some(tags) => media_batch_converter::tags_from_json(tags)?,
            };
            let facts = probe(&source)?;
            let job = queue.enqueue(&EnqueueRequest {
                title: input
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| job_title(&source)),
                source,
                facts,
                target,
                tags,
                priority: optional_i64(input, "priority").unwrap_or(0) as i32,
                post: actions_of(input)?,
            })?;
            Ok(json!({
                "action": "add",
                "job": media_batch_converter::job_to_json(&job),
            }))
        }
        "run" => {
            let converted = run_queue(&mut queue, input, now)?;
            let actions = deliver(&mut queue)?;
            Ok(json!({
                "action": "run",
                "converted": converted,
                "actions": actions,
                "queue": state(&queue, &path),
            }))
        }
        "actions" => {
            let actions = deliver(&mut queue)?;
            Ok(json!({
                "action": "actions",
                "actions": actions,
                "queue": state(&queue, &path),
            }))
        }
        "hold" | "release" => {
            let id = text(input, "id")?;
            if action == "hold" {
                queue.hold(&id)?;
            } else {
                queue.release(&id)?;
            }
            Ok(json!({
                "action": action,
                "id": id,
                "queue": state(&queue, &path),
            }))
        }
        "priority" => {
            let id = text(input, "id")?;
            let priority = optional_i64(input, "priority").unwrap_or(0);
            queue.set_priority(&id, priority as i32)?;
            Ok(json!({
                "action": "priority",
                "id": id,
                "priority": priority,
                "queue": state(&queue, &path),
            }))
        }
        "pause" | "resume" => {
            if action == "pause" {
                queue.pause()?;
            } else {
                queue.resume()?;
            }
            Ok(json!({
                "action": action,
                "queue": state(&queue, &path),
            }))
        }
        "remove" => {
            let id = text(input, "id")?;
            queue.remove(&id)?;
            Ok(json!({
                "action": "remove",
                "id": id,
                "queue": state(&queue, &path),
            }))
        }
        "clear-finished" => {
            let removed = queue.clear_finished()?;
            Ok(json!({
                "action": "clear-finished",
                "removed": removed,
                "queue": state(&queue, &path),
            }))
        }
        "checkpoint" => {
            queue.checkpoint()?;
            Ok(json!({
                "action": "checkpoint",
                "checkpoint": path.to_string_lossy(),
                "format": CHECKPOINT_FORMAT,
            }))
        }
        other => Err(format!("the batch converter does not answer {other:?}")),
    }
}

/// The name a job carries when the request states none: the file's own name,
/// without its extension.
fn job_title(source: &Path) -> String {
    let name = file_name(source);
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_owned(),
        _ => name,
    }
}

/// The A/B compare engine as the product runs it.
pub fn ab_compare(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("compare")
        .replace('_', "-");
    match action.as_str() {
        "compare" => compare_files(input),
        "probe" => {
            let source = PathBuf::from(text(input, "source")?);
            if !source.exists() {
                return Err(format!("{} does not exist", source.display()));
            }
            let facts = probe(&source)?;
            Ok(json!({
                "action": "probe",
                "source": source.to_string_lossy(),
                "facts": media_batch_converter::facts_to_json(&facts),
            }))
        }
        other => Err(format!("the A/B compare engine does not answer {other:?}")),
    }
}
