//! The multichannel sound stems the ingest pre-work writes.
//!
//! A stem is one sound track of the source, cut against the picture
//! timeline so that a sample at the start of a stem is the sample that
//! belongs with the first picture of the mezzanine.

use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::disc_mastering::aac_dec::decode_aac_lc_track;
use crate::media_pipeline::mp4::{
    read_sample, read_tracks, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth,
};

use super::cfr;
use super::{IngestRequest, R};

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
    /// How far the sound starts after the beginning of the file.
    pub start_delay_ms: u64,
    /// The samples of every channel, one plane per channel.
    pub planes: Vec<Vec<f32>>,
}

impl DecodedTrack {
    /// The language code as the container writes it.
    pub fn language_code(&self) -> [u8; 3] {
        let bytes = self.language.as_bytes();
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

    /// The number of samples every channel holds.
    pub fn sample_count(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    /// The samples of the track on the picture's timeline.
    ///
    /// A track that starts later than the picture is held back by silence; a
    /// track that starts earlier has its first samples dropped. The result
    /// runs for exactly `samples_per_channel` samples of every channel.
    pub fn on_picture_timeline(&self, offset_ms: i64, samples_per_channel: usize) -> Vec<f32> {
        let channels = self.channels.max(1);
        let mut out = vec![0.0f32; samples_per_channel * channels];
        let offset_samples = (offset_ms * i64::from(self.sample_rate.max(1))) / 1_000;
        // A track that starts later is held back by silence; a track that
        // starts earlier has its first samples dropped.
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
}

/// Decode every sound track of a source file.
///
/// The tracks are decoded with the product's own decoders, so nothing is
/// re-encoded on the way in.
pub fn decode_tracks(path: &Path) -> R<Vec<DecodedTrack>> {
    let tracks = read_tracks(path)?;
    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut decoded = Vec::new();
    for track in tracks.iter().filter(|track| track.is_audio()) {
        decoded.push(decode_track(&mut file, track, path)?);
    }
    Ok(decoded)
}

/// Decode one sound track.
pub(super) fn decode_track(file: &mut File, track: &Mp4Track, path: &Path) -> R<DecodedTrack> {
    let name = if track.name.trim().is_empty() {
        format!("Sound track {}", String::from_utf8_lossy(&track.language))
    } else {
        track.name.clone()
    };
    let language = String::from_utf8_lossy(&track.language).to_string();

    if track.is_ac3 {
        let mut raw = Vec::new();
        for index in 0..track.sizes.len() {
            raw.extend_from_slice(&read_sample(file, track, index)?);
        }
        let decoded = crate::media_pipeline::ac3::decode_pcm(&raw)?;
        let planes = decoded
            .planes
            .iter()
            .map(|plane| {
                plane
                    .iter()
                    .map(|value| f32::from(*value) / 32_768.0)
                    .collect()
            })
            .collect();
        return Ok(DecodedTrack {
            name,
            language,
            codec: "ac-3".to_owned(),
            depth: PcmDepth::Bits16,
            sample_rate: decoded.sample_rate.max(track.sample_rate).max(1),
            channels: decoded.channels.max(1),
            start_delay_ms: track.start_delay_ms,
            planes,
        });
    }

    if let Some(format) = track.pcm {
        let channels = usize::from(track.channels);
        let samples = track.read_pcm_samples(file)?;
        return Ok(DecodedTrack {
            name,
            language,
            codec: "pcm".to_owned(),
            depth: format.depth,
            sample_rate: track.sample_rate.max(1),
            channels,
            start_delay_ms: track.start_delay_ms,
            planes: split_channels(&samples, channels),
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
                crate::media_pipeline::aac_lc::validate_aac_lc_config(asc)?
            };
            let mut access_units = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                access_units.push(read_sample(file, track, index)?);
            }
            let samples = decode_aac_lc_track(&access_units, sample_rate, usize::from(channels))?;
            let planes = split_channels(&samples, usize::from(channels));
            Ok(DecodedTrack {
                name,
                language,
                codec: "aac".to_owned(),
                depth: PcmDepth::Bits16,
                sample_rate,
                channels: usize::from(channels),
                start_delay_ms: track.start_delay_ms,
                planes,
            })
        }
        ".mp2" | ".mp3" => {
            let mut raw = Vec::new();
            for index in 0..track.sizes.len() {
                raw.extend_from_slice(&read_sample(file, track, index)?);
            }
            let decoded = crate::media_pipeline::mp2::decode_pcm(&raw)?;
            let planes = split_channels(&decoded.samples, decoded.channels);
            Ok(DecodedTrack {
                name,
                language,
                codec: track.codec.clone(),
                depth: PcmDepth::Bits16,
                sample_rate: decoded.sample_rate.max(1),
                channels: decoded.channels.max(1),
                start_delay_ms: track.start_delay_ms,
                planes,
            })
        }
        other => Err(format!(
            "premiere_ingest: {} holds sound in {other:?}, which the product does not decode",
            path.display()
        )),
    }
}

/// The samples of every channel, one plane per channel.
fn split_channels(samples: &[f32], channels: usize) -> Vec<Vec<f32>> {
    let channels = channels.max(1);
    let mut planes = vec![Vec::with_capacity(samples.len() / channels); channels];
    for (index, sample) in samples.iter().enumerate() {
        planes[index % channels].push(*sample);
    }
    planes
}

/// Write the stems of a source file.
pub fn split(request: &IngestRequest) -> R<Value> {
    let input = super::input_path(request)?;
    let layout = resolve_layout(request.stem_layout.as_deref())?.unwrap_or(StemLayout::Track);
    let tracks = read_tracks(&input)?;
    let (timing, _) = cfr::analyze_mp4(&input, &tracks)?;
    let rate = match request.frame_rate.as_deref() {
        Some(raw) => cfr::resolve_rate(raw)?,
        None => timing.nominal_rate,
    };
    let plan = cfr::plan_constant_rate(&timing, rate)?;
    let directory = output_directory(request, &input)?;
    let file = File::open(&input).map_err(|e| format!("Cannot open {}: {e}", input.display()))?;
    let (_, stems) = write_tracks(
        file,
        &input,
        &tracks,
        &timing,
        rate,
        &plan,
        &mut [],
        Some((&directory, layout)),
    )?;
    Ok(stems)
}

/// Decode and align one track at a time. All MOV and WAV outputs share
/// exactly the same interleaved sample frames and rational picture end.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_tracks(
    mut file: File,
    input: &Path,
    tracks: &[Mp4Track],
    timing: &cfr::SourceTiming,
    rate: cfr::FrameRate,
    plan: &cfr::RatePlan,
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
        let track = decode_track(&mut file, source, input)?;
        let sample_rate = track.sample_rate.max(1);
        let channels = track.channels.max(1);
        let frames = plan.output_frames as u128 * u128::from(rate.den) * u128::from(sample_rate);
        let samples_per_channel =
            usize::try_from((frames + u128::from(rate.num / 2)) / u128::from(rate.num))
                .map_err(|_| "premiere_ingest: audio duration overflow")?;
        let offset_ms = track.start_delay_ms as i64 - timing.start_delay_ms as i64;
        let aligned = track.on_picture_timeline(offset_ms, samples_per_channel);

        for movie in movies.iter_mut() {
            let spec = AudioTrackSpec::pcm(
                &track.name,
                track.language_code(),
                sample_rate,
                channels as u16,
                track.depth,
            );
            let audio_index = movie.add_audio(spec);
            movie.write_pcm_samples(audio_index, &aligned)?;
        }
        if index == 0 {
            sound = json!({
                "tracks": timing.audio_tracks.len(),
                "name": track.name,
                "codec": track.codec,
                "sample_rate": sample_rate,
                "channels": channels,
                "samples": samples_per_channel,
                "bits": track.depth.bits(),
                "start_delay_ms": timing.start_delay_ms,
                "note": "The sound starts with the first picture and runs for as long as the picture does.",
            });
        }
        let Some((directory, layout)) = stems else {
            continue;
        };
        match layout {
            StemLayout::Track => {
                let path = directory.join(format!("{stem_name}_track{}.wav", index + 1));
                let bytes = write_wav(&path, sample_rate, channels, &aligned)?;
                written.push(json!({
                    "file": path.display().to_string(),
                    "track": index + 1,
                    "name": track.name,
                    "language": track.language,
                    "codec": track.codec,
                    "sample_rate": sample_rate,
                    "channels": channels,
                    "samples_per_channel": samples_per_channel,
                    "offset_ms": offset_ms,
                    "bytes": bytes,
                }));
            }
            StemLayout::Channel => {
                for channel in 0..channels {
                    let mut single = Vec::with_capacity(samples_per_channel);
                    for sample in 0..samples_per_channel {
                        single.push(aligned[sample * channels + channel]);
                    }
                    let path = directory.join(format!(
                        "{stem_name}_track{}_ch{}.wav",
                        index + 1,
                        channel + 1
                    ));
                    let bytes = write_wav(&path, sample_rate, 1, &single)?;
                    written.push(json!({
                        "file": path.display().to_string(),
                        "track": index + 1,
                        "channel": channel + 1,
                        "name": track.name,
                        "language": track.language,
                        "codec": track.codec,
                        "sample_rate": sample_rate,
                        "channels": 1,
                        "samples_per_channel": samples_per_channel,
                        "offset_ms": offset_ms,
                        "bytes": bytes,
                    }));
                }
            }
        }
    }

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

/// Write the samples as a 24 bit uncompressed wave file.
///
/// The samples are written as they are decoded, so a stem holds what the
/// source held.
fn write_wav(path: &Path, sample_rate: u32, channels: usize, samples: &[f32]) -> R<u64> {
    let channels = channels.max(1);
    let bytes_per_sample = 3usize;
    let data_bytes = samples
        .len()
        .checked_mul(bytes_per_sample)
        .filter(|&n| n <= u32::MAX as usize - 37)
        .ok_or("premiere_ingest: stem exceeds the RIFF size limit")?;
    let pad = data_bytes % 2;
    let byte_rate = sample_rate.max(1) as usize * channels * bytes_per_sample;
    let block_align = channels * bytes_per_sample;

    let mut file = File::create(path)
        .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;
    let mut header: Vec<u8> = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&((36 + data_bytes + pad) as u32).to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&(channels as u16).to_le_bytes());
    header.extend_from_slice(&sample_rate.max(1).to_le_bytes());
    header.extend_from_slice(&(byte_rate as u32).to_le_bytes());
    header.extend_from_slice(&(block_align as u16).to_le_bytes());
    header.extend_from_slice(&24u16.to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    file.write_all(&header)
        .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;

    let mut payload: Vec<u8> = Vec::with_capacity(bytes_per_sample * 4096);
    for sample in samples {
        let value = PcmDepth::Bits24.quantize(*sample);
        payload.extend_from_slice(&value.to_le_bytes()[..3]);
        if payload.len() >= bytes_per_sample * 4096 {
            file.write_all(&payload)
                .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;
            payload.clear();
        }
    }
    if !payload.is_empty() {
        file.write_all(&payload)
            .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;
    }
    if pad != 0 {
        file.write_all(&[0])
            .map_err(|e| format!("Cannot pad WAV: {e}"))?;
    }
    file.flush()
        .map_err(|e| format!("premiere_ingest: cannot write {}: {e}", path.display()))?;
    Ok((44 + data_bytes + pad) as u64)
}
