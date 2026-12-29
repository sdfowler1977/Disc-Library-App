//! Cutting one music video out of a recording.
//!
//! The cut copies the encoded samples of the recording into a new file, so
//! the clip carries the same picture and the same sound the recording held
//! and nothing is re-encoded on the way. Every track the recording carries
//! is carried over: the picture, every sound track in the order it was in,
//! the subtitles and the chapters.
//!
//! A copy can only begin where the recording can be entered without
//! decoding what came before, so the picture of a clip begins at the last
//! key frame at or before the boundary that was asked for. The sound of a
//! clip begins at the moment the picture begins and is held back by the
//! fraction of a frame that lies between the two, so the sound and the
//! picture stay together. The boundaries that were actually used are
//! reported, so the caller learns where the clip really begins.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use super::R;
use crate::audio_track_splitter::audio_codecs::{flac, mpeg_audio, ogg, opus, resample_f32};
use crate::audio_track_splitter::mkv_audio;
use crate::audio_track_splitter::stream::InputFormat;
use crate::audio_track_splitter::tags::TrackTags;
use crate::media_pipeline::aac::AacEncoder;
use crate::media_pipeline::mkv::{self, MkvAttachment};
use crate::media_pipeline::mp4::{self, Mp4Track};
use crate::media_pipeline::profile::Colour;
use crate::media_pipeline::types::{MarkerSpan, MediaTags};
use crate::memory_budget::BudgetPolicy;

/// The container a clip is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    /// An ISO base media file.
    Mp4,
    /// A Matroska file.
    Mkv,
}

impl Container {
    /// The suffix a file of this container carries.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
        }
    }

    /// The container a name states.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mp4" | "m4v" | "iso" => Some(Self::Mp4),
            "mkv" | "matroska" => Some(Self::Mkv),
            _ => None,
        }
    }

    /// The name this container reports in results.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
        }
    }
}

/// What one cut produced.
#[derive(Clone, Debug, PartialEq)]
pub struct CutOutcome {
    /// Where the clip was written.
    pub path: PathBuf,
    /// Where the clip really begins, in milliseconds from the start of the
    /// recording.
    pub start_ms: u64,
    /// Where the clip ends, in milliseconds from the start of the recording.
    pub end_ms: u64,
    /// The size of the clip on disk.
    pub bytes: u64,
    /// The number of pictures the clip carries.
    pub video_samples: usize,
    /// The number of sound tracks the clip carries.
    pub audio_tracks: usize,
    /// The number of subtitle tracks the clip carries.
    pub subtitle_tracks: usize,
    /// The container the clip was written in.
    pub container: Container,
    /// Whether cover artwork was actually written into the output container.
    pub cover_written: bool,
    /// What the cut had to say about the recording.
    pub notes: Vec<String>,
    /// Truthful video execution receipt when the clip was re-encoded.
    pub execution_receipt: Option<super::reencode::VideoEncodeReceipt>,
}

/// Cut one clip out of a recording.
///
/// The recording is read as it is and the clip is written as it was: the
/// encoded samples are copied, so nothing is re-encoded on the way.
pub fn cut(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
) -> R<CutOutcome> {
    let policy = crate::memory_budget::shared_system_policy();
    cut_with_options(
        source,
        target,
        start_ms,
        end_ms,
        container,
        super::DEFAULT_AUDIO_BITRATE_KBPS,
        media_tags,
        track_tags,
        false,
        &policy,
    )
}

/// Cut one clip out of a recording with explicit overwrite policy, fallback
/// audio conversion bitrate, and R16 memory-budget accounting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_with_options(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    match super::detect_file_format(source) {
        Some(InputFormat::Mkv) => cut_mkv(
            source,
            target,
            start_ms,
            end_ms,
            container,
            None,
            audio_bitrate_kbps,
            media_tags,
            track_tags,
            overwrite,
            policy,
            None,
        ),
        _ => cut_mp4(
            source, target, start_ms, end_ms, container, media_tags, track_tags, overwrite, policy,
        ),
    }
}

/// Cut one clip out of an ISO base media recording.
#[allow(clippy::too_many_arguments)]
fn cut_mp4(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    let tracks = super::mp4_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The recording carries no picture")?;
    let times = sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, cut_start_ms) = video_range(&video.sync_samples, &times, start_ms, end_ms);
    let cut_end_ms = times
        .get(last)
        .copied()
        .unwrap_or_else(|| end_ms.max(cut_start_ms));

    let chapters = clip_chapters(source, cut_start_ms, cut_end_ms)?;
    let mut notes = Vec::new();
    if cut_start_ms != start_ms {
        notes.push(format!(
            "The picture begins at {cut_start_ms} ms, the last key frame at or before the boundary at {start_ms} ms."
        ));
    }

    if container == Container::Mkv {
        return cut_mp4_into_mkv(
            source,
            target,
            &tracks,
            first,
            last,
            cut_start_ms,
            cut_end_ms,
            &chapters,
            media_tags,
            track_tags,
            notes,
            policy,
        );
    }

    let max_sample = tracks
        .iter()
        .flat_map(|t| t.sizes.iter().copied())
        .max()
        .unwrap_or(0) as u64;
    let ilst_body = if track_tags.is_empty() {
        Vec::new()
    } else {
        crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags)
    };
    let work_bytes = max_sample
        .saturating_add(ilst_body.len() as u64)
        .saturating_add(128 * 1024);
    let _lease = super::acquire_budget(policy, "cut_mp4", work_bytes)?;

    let fps = picture_rate(video);
    let mut writer = if overwrite {
        mp4::Mp4Writer::create(
            target,
            video.width,
            video.height,
            fps,
            media_tags,
            &chapters,
        )?
    } else {
        mp4::Mp4Writer::create_exclusive(
            target,
            video.width,
            video.height,
            fps,
            media_tags,
            &chapters,
        )?
    };
    writer.set_yolo(policy.mode.is_yolo())?;
    writer.set_video_config(video.avcc_record.clone());
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }

    let mut file =
        File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let mut sample_buf = Vec::new();
    let base_offset = video.composition_offset_frames(first);
    for index in first..last {
        mp4::read_sample_into(&mut file, video, index, &mut sample_buf)?;
        let keyframe = is_key_frame(&video.sync_samples, index);
        let offset = video.composition_offset_frames(index) - base_offset;
        writer.write_video_sample_at(&sample_buf, keyframe, offset)?;
    }
    let durations: Vec<u32> = (first..last)
        .map(|index| {
            video
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(video.sample_delta.max(1))
        })
        .collect();
    writer.set_video_durations(&durations)?;

    let mut audio_tracks = 0usize;
    for track in tracks.iter().filter(|track| track.is_audio()) {
        let index = writer.add_audio(audio_spec(track));
        let track_times =
            sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, audio_start_ms) =
            audio_range(&track_times, cut_start_ms, cut_end_ms);
        let lead_ms = cut_start_ms.saturating_sub(audio_start_ms);
        if lead_ms > 0 {
            writer.set_audio_lead_ms(index, lead_ms);
        }
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)?;
            let duration = sample_duration(track, sample_index);
            writer.write_audio_sample_with_duration(index, &sample_buf, duration)?;
        }
        audio_tracks += 1;
    }

    let subtitle_tracks = copy_mp4_subtitles(
        &mut writer,
        &mut file,
        &tracks,
        video,
        cut_start_ms,
        cut_end_ms,
    )?;

    writer.finish()?;

    let cover_written = track_tags
        .cover
        .as_ref()
        .is_some_and(|cover| !cover.data.is_empty());
    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms: cut_start_ms,
        end_ms: cut_end_ms,
        bytes: bytes_written,
        video_samples: last - first,
        audio_tracks,
        subtitle_tracks,
        container: Container::Mp4,
        cover_written,
        notes,
        execution_receipt: None,
    })
}

/// Clip both ends of each cue on the original clock. Hold only the current
/// payload, including when a recording has a bitmap subtitle track.
pub(super) fn copy_mp4_subtitles(
    writer: &mut mp4::Mp4Writer,
    file: &mut File,
    tracks: &[Mp4Track],
    video: &Mp4Track,
    start_ms: u64,
    end_ms: u64,
) -> R<usize> {
    let mut count = 0;
    let mut data = Vec::new();
    for track in tracks.iter().filter(|t| t.is_subtitle()) {
        let spec = subtitle_spec(track, video);
        let output = match track.codec.as_str() {
            "tx3g" | "text" => writer.add_text_subtitle(spec),
            "mp4s" => writer.add_subtitle(spec),
            codec => return Err(format!("Cannot preserve {codec} subtitles in MP4")),
        };
        let mut ticks = 0u64;
        let scale = u64::from(track.timescale.max(1));
        let mut wrote = false;
        for (sample, &duration) in track.sample_durations.iter().enumerate() {
            let pts = ticks.saturating_mul(1000) / scale;
            ticks = ticks.saturating_add(u64::from(duration));
            let until = (ticks.saturating_mul(1000) / scale).min(end_ms);
            if pts >= end_ms {
                break;
            }
            if until <= start_ms {
                continue;
            }
            mp4::read_sample_into(file, track, sample, &mut data)?;
            if data.is_empty() || data == [0, 0] {
                continue;
            }
            writer.write_subtitle_sample(
                output,
                pts.saturating_sub(start_ms),
                until.saturating_sub(pts.max(start_ms)).max(1),
                &data,
            )?;
            wrote = true;
        }
        if !wrote {
            writer.write_subtitle_sample(output, 0, end_ms.saturating_sub(start_ms), &[0, 0])?;
        }
        count += 1;
    }
    Ok(count)
}

pub(super) fn add_subtitle_spec(specs: &mut Vec<mkv::MkvTrackSpec>, track: &Mp4Track) -> R<u64> {
    let codec = match track.codec.as_str() {
        "tx3g" | "text" => "S_TEXT/UTF8",
        "mp4s" => "S_VOBSUB",
        other => return Err(format!("Cannot preserve {other} subtitles in Matroska")),
    };
    let number = specs.len() as u64 + 1;
    specs.push(mkv::MkvTrackSpec {
        track_number: number,
        codec_id: codec.into(),
        codec_private: Vec::new(),
        language: track.language,
        name: if track.name.trim().is_empty() {
            "Subtitles".into()
        } else {
            track.name.clone()
        },
        default_track: false,
        kind: mkv::MkvTrackKind::Subtitle,
    });
    Ok(number)
}

/// Merge tracks in timestamp order with one cursor per track. Decode order
/// within each track is retained even with signed video composition offsets.
pub(super) fn mux_samples(
    file: &mut File,
    writer: &mut mkv::MkvWriter,
    tracks: &[Mp4Track],
    map: &[(usize, u64)],
    video_range: std::ops::Range<usize>,
    start: u64,
    end: u64,
) -> R<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut queue = BinaryHeap::new();
    for &(idx, number) in map {
        let track = &tracks[idx];
        let mut ticks = 0u64;
        let scale = u64::from(track.timescale.max(1));
        for (sample, &duration) in track.sample_durations.iter().enumerate() {
            let next = ticks.saturating_add(u64::from(duration));
            let begins = if track.is_video() {
                sample == video_range.start
            } else {
                next.saturating_mul(1000) / scale > start
            };
            if begins {
                queue.push(Reverse((
                    ticks.saturating_mul(1000) / scale,
                    number,
                    idx,
                    sample,
                    ticks,
                )));
                break;
            }
            ticks = next;
        }
    }
    let mut video_samples = 0;
    let mut data = Vec::new();
    while let Some(Reverse((time, number, idx, sample, ticks))) = queue.pop() {
        let track = &tracks[idx];
        if time >= end || (track.is_video() && sample >= video_range.end) {
            continue;
        }
        let scale = u64::from(track.timescale.max(1));
        let next = ticks.saturating_add(u64::from(track.sample_durations[sample]));
        let until = next.saturating_mul(1000) / scale;
        if sample + 1 < track.sample_durations.len() {
            queue.push(Reverse((until, number, idx, sample + 1, next)));
        }
        mp4::read_sample_into(file, track, sample, &mut data)?;
        let pts = time.saturating_sub(start);
        if track.is_subtitle() {
            if data.is_empty() || data == [0, 0] {
                continue;
            }
            let text;
            let payload = if track.codec == "mp4s" {
                &data
            } else {
                text = decode_tx3g_text(&data);
                &text
            };
            writer.write_subtitle(
                number,
                pts,
                until.min(end).saturating_sub(time.max(start)),
                payload,
            )?;
        } else {
            let mut timestamp = pts;
            if track.is_video() {
                let offset = track
                    .composition_offsets
                    .get(sample)
                    .copied()
                    .unwrap_or_default();
                let base = track
                    .composition_offsets
                    .get(video_range.start)
                    .copied()
                    .unwrap_or_default();
                let delta = (i128::from(offset) - i128::from(base)) * 1000 / i128::from(scale);
                timestamp = (i128::from(pts) + delta).clamp(0, i128::from(u64::MAX)) as u64;
                video_samples += 1;
            }
            writer.write_block(
                number,
                timestamp,
                is_key_frame(&track.sync_samples, sample),
                &data,
            )?;
        }
    }
    Ok(video_samples)
}

/// The description of one subtitle track of the recording.
fn subtitle_spec(
    track: &Mp4Track,
    video: &Mp4Track,
) -> crate::media_pipeline::mp4::SubtitleTrackSpec {
    crate::media_pipeline::mp4::SubtitleTrackSpec {
        name: if track.name.trim().is_empty() {
            "Subtitles".to_owned()
        } else {
            track.name.clone()
        },
        language_iso639_2: track.language,
        width: video.width,
        height: video.height,
        palette_yuv: [0u8; 64],
        enabled: true,
    }
}

/// The sound a track of the recording carries, as the writer holds it.
fn audio_spec(track: &Mp4Track) -> crate::media_pipeline::mp4::AudioTrackSpec {
    let name = if track.name.trim().is_empty() {
        "Audio".to_owned()
    } else {
        track.name.clone()
    };
    let rate = track.sample_rate.max(1);
    let channels = track.channels.max(1);
    if track.is_ac3 {
        crate::media_pipeline::mp4::AudioTrackSpec::ac3(name, track.language, rate, channels)
    } else if track.codec == "alac" {
        crate::media_pipeline::mp4::AudioTrackSpec::alac(
            name,
            track.language,
            rate,
            channels,
            track.alac_cookie.clone(),
        )
    } else {
        crate::media_pipeline::mp4::AudioTrackSpec::aac(
            name,
            track.language,
            rate,
            channels,
            aac_config_bytes(track),
        )
    }
}

/// The audio configuration a sound track of the recording carries.
///
/// The writer holds the two bytes every AAC track states: the object type,
/// the sample rate and the channel layout.
fn aac_config_bytes(track: &Mp4Track) -> [u8; 2] {
    let config = track.aac_config();
    [
        config.first().copied().unwrap_or(0),
        config.get(1).copied().unwrap_or(0),
    ]
}

/// The length one sample of a track lasts, in the clock of the output.
///
/// The clock of the output is the sample rate, so the length of the sample
/// is carried over into it.
fn sample_duration(track: &Mp4Track, index: usize) -> u32 {
    let source = track
        .sample_durations
        .get(index)
        .copied()
        .unwrap_or(track.sample_delta.max(1));
    let source_scale = u64::from(track.timescale.max(1));
    let output_scale = u64::from(track.sample_rate.max(1));
    if source_scale == output_scale {
        return source.max(1);
    }
    let carried = (u64::from(source) * output_scale + source_scale / 2) / source_scale;
    carried.clamp(1, u64::from(u32::MAX)) as u32
}

/// The rate the pictures of a track are shown at.
pub fn picture_rate(video: &Mp4Track) -> u32 {
    let numerator = u64::from(video.timescale.max(1));
    let denominator = u64::from(video.sample_delta.max(1));
    ((numerator + denominator / 2) / denominator).max(1) as u32
}

/// The moment every sample of a track starts at, in milliseconds.
pub fn sample_times_ms(timescale: u32, durations: &[u32], fallback_delta: u32) -> Vec<u64> {
    let scale = u128::from(timescale.max(1));
    let mut out = Vec::with_capacity(durations.len());
    let mut ticks = 0u128;
    for index in 0..durations.len() {
        out.push(((ticks * 1000) / scale) as u64);
        ticks += u128::from(durations[index]);
    }
    let _ = fallback_delta;
    out
}

/// True when a sample of a track may be entered without what came before.
fn is_key_frame(sync_samples: &[u32], index: usize) -> bool {
    sync_samples.is_empty() || sync_samples.contains(&((index + 1) as u32))
}

/// The pictures of the clip, and the moment the clip really begins.
///
/// The clip begins at the last key frame at or before the boundary, because
/// a copy cannot begin in the middle of a picture without decoding what came
/// before it.
pub fn video_range(
    sync_samples: &[u32],
    times: &[u64],
    start_ms: u64,
    end_ms: u64,
) -> (usize, usize, u64) {
    let mut syncs: Vec<usize> = sync_samples
        .iter()
        .map(|sample| (*sample as usize).saturating_sub(1))
        .collect();
    syncs.sort_unstable();
    syncs.dedup();
    // ISO BMFF omits stss when every sample is a sync sample.
    let mut first = if syncs.is_empty() {
        times
            .partition_point(|&pts| pts <= start_ms)
            .saturating_sub(1)
    } else {
        0
    };
    for index in syncs {
        if times.get(index).copied().unwrap_or(u64::MAX) <= start_ms {
            first = index;
        } else {
            break;
        }
    }
    let mut last = times.len();
    for index in first..times.len() {
        if times[index] >= end_ms {
            last = index;
            break;
        }
    }
    if last <= first {
        last = (first + 1).min(times.len());
    }
    (first, last, times.get(first).copied().unwrap_or(0))
}

/// The actual `(start_ms, end_ms)` bounds a stream-copy cut of `[start_ms, end_ms)`
/// will use on an MP4 or Matroska recording.
pub fn clip_bounds_ms(source: &Path, start_ms: u64, end_ms: u64) -> R<(u64, u64)> {
    match super::detect_file_format(source) {
        Some(InputFormat::Mkv) => {
            let cut_start = mkv_keyframe_start_ms(source, start_ms)?;
            Ok((cut_start, end_ms.max(cut_start)))
        }
        _ => {
            let tracks = super::mp4_tracks(source)?;
            let video = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The recording carries no picture")?;
            let times =
                sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
            let (_, last, cut_start_ms) =
                video_range(&video.sync_samples, &times, start_ms, end_ms);
            let cut_end_ms = times
                .get(last)
                .copied()
                .unwrap_or_else(|| end_ms.max(cut_start_ms));
            Ok((cut_start_ms, cut_end_ms))
        }
    }
}

/// The moment a clip cut at a boundary really begins.
///
/// A cut that copies the pictures of a recording begins at the last key
/// frame at or before the boundary, because a copy cannot begin in the
/// middle of a picture. The words of the song are moved back by the moment
/// the clip really begins, so a line is sung when the clip plays it.
pub fn clip_start_ms(source: &Path, start_ms: u64) -> R<u64> {
    clip_bounds_ms(source, start_ms, u64::MAX).map(|(start, _)| start)
}

/// Stream a Matroska file's video block headers up to `start_ms` to find the
/// last video key frame at or before `start_ms` without reading the file into
/// memory.
fn mkv_keyframe_start_ms(source: &Path, start_ms: u64) -> R<u64> {
    let meta = mkv::read_mkv_metadata(source)?;
    let video_track = meta
        .tracks
        .iter()
        .find(|track| track.track_type == 1)
        .ok_or("The recording carries no picture")?
        .track_number;
    let mut best_keyframe: Option<u64> = None;
    let mut first_video_pts: Option<u64> = None;
    mkv::stream_mkv_blocks(source, |_meta, blk| {
        if blk.track_number != video_track {
            return Ok(true);
        }
        if first_video_pts.is_none() {
            first_video_pts = Some(blk.pts_ms);
        }
        if blk.pts_ms <= start_ms {
            if blk.keyframe {
                best_keyframe = Some(blk.pts_ms);
            }
            Ok(true)
        } else {
            // Video blocks passed start_ms; stop scanning immediately.
            Ok(false)
        }
    })?;
    Ok(best_keyframe.or(first_video_pts).unwrap_or(0))
}

/// The sound of the clip, and the moment the sound begins.
pub fn audio_range(times: &[u64], start_ms: u64, end_ms: u64) -> (usize, usize, u64) {
    let mut first = 0usize;
    for index in 0..times.len() {
        if times[index] <= start_ms {
            first = index;
        } else {
            break;
        }
    }
    let mut last = times.len();
    for index in first..times.len() {
        if times[index] >= end_ms {
            last = index;
            break;
        }
    }
    if last <= first {
        last = (first + 1).min(times.len());
    }
    (first, last, times.get(first).copied().unwrap_or(0))
}

/// The chapters of the recording that fall inside the clip.
pub fn clip_chapters(source: &Path, start_ms: u64, end_ms: u64) -> R<Vec<MarkerSpan>> {
    let chapters = if matches!(super::detect_file_format(source), Some(InputFormat::Mkv)) {
        mkv::read_mkv_metadata(source)?.chapters
    } else {
        mp4::read_chapters(source)?
    };
    let mut out = Vec::new();
    for chapter in chapters {
        if chapter.end_ms <= start_ms || chapter.start_ms >= end_ms {
            continue;
        }
        out.push(MarkerSpan {
            start_ms: chapter.start_ms.saturating_sub(start_ms),
            end_ms: chapter
                .end_ms
                .saturating_sub(start_ms)
                .min(end_ms.saturating_sub(start_ms)),
            kind: chapter.kind,
            label: chapter.label,
        });
    }
    Ok(out)
}

/// Write the tags the writer itself does not hold into a finished file.
pub fn apply_mp4_tags(target: &Path, tags: &TrackTags) -> R<()> {
    use crate::audio_track_splitter::mp4_audio::{patched_movie_header, rebase_moof_box};
    use std::io::{Read, Seek, SeekFrom, Write};

    if tags.is_empty() {
        return Ok(());
    }
    super::check_output_target(target, true)?;
    let io = |e: std::io::Error| format!("Cannot update {}: {e}", target.display());
    let mut source = File::open(target).map_err(io)?;
    let len = source.metadata().map_err(io)?.len();
    let atoms = mp4::scan_top_level_atoms(&mut source, len)?;
    if atoms.last().map(|a| a.pos + a.size) != Some(len) {
        return Err("Incomplete MP4 box at end of file".into());
    }
    let movie = atoms
        .iter()
        .find(|a| a.tag == *b"moov")
        .ok_or("Missing movie header")?;
    let policy = crate::memory_budget::shared_system_policy();
    let art = tags
        .cover
        .as_ref()
        .map_or(0, |image| image.data.len() as u64);
    let fragment = atoms
        .iter()
        .filter(|a| a.tag == *b"moof")
        .map(|a| a.size)
        .max()
        .unwrap_or(0);
    let working = movie
        .size
        .saturating_add(art)
        .saturating_mul(6)
        .saturating_add(fragment.saturating_mul(4));
    let _lease = super::acquire_budget(&policy, "mp4_metadata", working)?;
    let body = mp4::top_level_box(target, b"moov")?;
    let end = movie.pos + movie.size;
    let (header, delta) = patched_movie_header(&body, tags, len, movie.pos, end)?;
    let staged = super::StagedOutput::new(target)?;
    let mut out = File::create_new(&staged.path).map_err(io)?;
    for atom in &atoms {
        if atom.pos == movie.pos {
            out.write_all(&header).map_err(io)?;
            continue;
        }
        source.seek(SeekFrom::Start(atom.pos)).map_err(io)?;
        if atom.tag == *b"moof" && atom.pos >= end && delta != 0 {
            let size = usize::try_from(atom.size).map_err(|_| "MP4 fragment header too large")?;
            let mut raw = vec![0; size];
            source.read_exact(&mut raw).map_err(io)?;
            let rebased = rebase_moof_box(
                &raw,
                &raw[atom.header_len as usize..],
                len,
                movie.pos,
                end,
                delta,
            )?;
            out.write_all(&rebased).map_err(io)?;
        } else if std::io::copy(&mut (&mut source).take(atom.size), &mut out).map_err(io)?
            != atom.size
        {
            return Err("Recording changed during tag update".into());
        }
    }
    out.sync_all().map_err(io)?;
    drop(out);
    drop(source);
    staged.publish(target, true)
}

/// Cut one clip out of an ISO base media recording and write it as
/// Matroska.
#[allow(clippy::too_many_arguments)]
fn cut_mp4_into_mkv(
    source: &Path,
    target: &Path,
    tracks: &[Mp4Track],
    first: usize,
    last: usize,
    cut_start_ms: u64,
    cut_end_ms: u64,
    chapters: &[MarkerSpan],
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    notes: Vec<String>,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Err("The recording carries no picture".into());
    };
    let default_duration_ns = if video.timescale > 0 && video.sample_delta > 0 {
        (1_000_000_000u64 * u64::from(video.sample_delta)) / u64::from(video.timescale)
    } else {
        41_708_333
    };
    let mut specs = Vec::new();
    let mut map: Vec<(usize, u64)> = Vec::new();
    let mut subtitle_tracks = 0;
    for (index, track) in tracks.iter().enumerate() {
        let number = (specs.len() + 1) as u64;
        if track.is_video() {
            specs.push(mkv::MkvTrackSpec {
                track_number: number,
                codec_id: "V_MPEG4/ISO/AVC".into(),
                codec_private: track.avcc_record.clone(),
                language: *b"und",
                name: "Video".into(),
                default_track: true,
                kind: mkv::MkvTrackKind::Video {
                    width: track.width,
                    height: track.height,
                    default_duration_ns,
                    colour: Colour {
                        space: Some("bt709".into()),
                        ..Colour::default()
                    },
                    bits_per_channel: 8,
                },
            });
            map.push((index, number));
        } else if track.is_audio() {
            let (codec_id, private) = if track.is_ac3 {
                ("A_AC3".into(), Vec::new())
            } else if track.codec == "alac" && !track.alac_cookie.is_empty() {
                ("A_ALAC".into(), track.alac_cookie.clone())
            } else if track.codec == "mp4a" {
                ("A_AAC".into(), track.aac_config().to_vec())
            } else {
                return Err(format!(
                    "music_video_rip: cannot copy MP4 audio track {} ({:?}) into Matroska without dropping it; use container \"mp4\" to keep every source track",
                    index + 1,
                    track.codec
                ));
            };
            specs.push(mkv::MkvTrackSpec {
                track_number: number,
                codec_id,
                codec_private: private,
                language: track.language,
                name: if track.name.trim().is_empty() {
                    "Audio".into()
                } else {
                    track.name.clone()
                },
                default_track: number == 2,
                kind: mkv::MkvTrackKind::Audio {
                    sample_rate: track.sample_rate.max(1),
                    channels: track.channels.max(1),
                },
            });
            map.push((index, number));
        } else if track.is_subtitle() {
            let number = add_subtitle_spec(&mut specs, track)?;
            map.push((index, number));
            subtitle_tracks += 1;
        }
    }

    let tags = matroska_tags(media_tags, track_tags);
    let attachments = matroska_cover_attachments(track_tags);
    let cover_written = !attachments.is_empty();
    let att_bytes: u64 = attachments.iter().map(|a| a.data.len() as u64).sum();
    let max_sample = tracks
        .iter()
        .flat_map(|t| t.sizes.iter().copied())
        .max()
        .unwrap_or(0) as u64;
    let _lease = super::acquire_budget(
        policy,
        "cut_mp4_into_mkv",
        max_sample
            .saturating_mul(4)
            .saturating_add(att_bytes.saturating_mul(4))
            .saturating_add(mkv::WRITER_BUFFER_BYTES),
    )?;

    let title = media_tags.title.clone();
    let mut writer = mkv::MkvWriter::create_with_tags_and_attachments(
        target,
        &title,
        &specs,
        &tags,
        &attachments,
    )?;
    let mut file =
        File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let video_samples = mux_samples(
        &mut file,
        &mut writer,
        tracks,
        &map,
        first..last,
        cut_start_ms,
        cut_end_ms,
    )?;
    let duration_ms = cut_end_ms.saturating_sub(cut_start_ms);
    writer.finish_with_chapters(Some(duration_ms), chapters)?;

    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms: cut_start_ms,
        end_ms: cut_end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks: map
            .iter()
            .filter(|(index, _)| tracks[*index].is_audio())
            .count(),
        subtitle_tracks,
        container: Container::Mkv,
        cover_written,
        notes,
        execution_receipt: None,
    })
}

/// Timestamp of a frame within a laced block. BlockDuration covers the whole lace.
pub(crate) fn frame_time_ms(
    block: &mkv::MkvStreamBlock<'_>,
    track: &mkv::MkvDemuxTrack,
    index: usize,
) -> u64 {
    let offset = match block.duration_ms {
        Some(ms) if ms > 0 => ms.saturating_mul(index as u64) / block.frames.len().max(1) as u64,
        _ => track.default_duration_ns.saturating_mul(index as u64) / 1_000_000,
    };
    block.pts_ms.saturating_add(offset)
}

/// Cut one clip out of a Matroska recording by streaming blocks without
/// loading the entire file into memory.
#[allow(clippy::too_many_arguments)]
pub(super) fn cut_mkv(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    video_bitrate: Option<u32>,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
    topology: Option<crate::media_pipeline::compute::ComputeTopology>,
) -> R<CutOutcome> {
    let resolved_topology = topology.unwrap_or_else(super::reencode::active_reencode_topology);
    match cut_mkv_attempt(
        source,
        target,
        start_ms,
        end_ms,
        container,
        video_bitrate,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        overwrite,
        policy,
        resolved_topology.clone(),
        None,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(super::reencode::EncodeStepError::HwFallback(reason)) => {
            let _ = std::fs::remove_file(target);
            cut_mkv_attempt(
                source,
                target,
                start_ms,
                end_ms,
                container,
                video_bitrate,
                audio_bitrate_kbps,
                media_tags,
                track_tags,
                overwrite,
                policy,
                resolved_topology,
                Some(reason),
            )
            .map_err(|err| match err {
                super::reencode::EncodeStepError::HwFallback(msg)
                | super::reencode::EncodeStepError::Fatal(msg) => msg,
            })
        }
        Err(super::reencode::EncodeStepError::Fatal(err)) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
fn cut_mkv_attempt(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    video_bitrate: Option<u32>,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
    topology: crate::media_pipeline::compute::ComputeTopology,
    forced_cpu_fallback_reason: Option<String>,
) -> Result<CutOutcome, super::reencode::EncodeStepError> {
    use super::reencode::EncodeStepError;

    let meta = mkv::read_mkv_metadata(source).map_err(EncodeStepError::Fatal)?;
    let Some(video) = meta
        .tracks
        .iter()
        .find(|track| track.track_type == 1)
        .cloned()
    else {
        return Err(EncodeStepError::Fatal(
            "The recording carries no picture".into(),
        ));
    };
    let mut encoder = video_bitrate
        .map(|rate| {
            super::reencode::PictureEncoder::new(
                &video,
                rate,
                policy,
                topology.clone(),
                forced_cpu_fallback_reason.clone(),
            )
        })
        .transpose()
        .map_err(EncodeStepError::Fatal)?;
    let cut_start_ms = if encoder.is_some() {
        start_ms
    } else {
        mkv_keyframe_start_ms(source, start_ms).map_err(EncodeStepError::Fatal)?
    };
    let cut_end_ms = end_ms.max(cut_start_ms);
    let mut notes = Vec::new();
    if cut_start_ms != start_ms {
        notes.push(format!(
            "The picture begins at {cut_start_ms} ms, the last key frame at or before the boundary at {start_ms} ms."
        ));
    }
    let chapters: Vec<MarkerSpan> = meta
        .chapters
        .iter()
        .filter(|c| c.end_ms > cut_start_ms && c.start_ms < cut_end_ms)
        .map(|c| MarkerSpan {
            start_ms: c.start_ms.saturating_sub(cut_start_ms),
            end_ms: c
                .end_ms
                .saturating_sub(cut_start_ms)
                .min(cut_end_ms.saturating_sub(cut_start_ms)),
            kind: c.kind,
            label: c.label.clone(),
        })
        .collect();

    if container == Container::Mp4 {
        return cut_mkv_into_mp4(
            source,
            target,
            &meta,
            &video,
            encoder,
            cut_start_ms,
            cut_end_ms,
            audio_bitrate_kbps,
            &chapters,
            media_tags,
            track_tags,
            overwrite,
            notes,
            policy,
        );
    }

    let mut specs = Vec::new();
    let mut map: BTreeMap<u64, u64> = BTreeMap::new();
    let mut sound = BTreeMap::new();
    for track in &meta.tracks {
        let number = (specs.len() + 1) as u64;
        let kind = if track.track_type == 1 {
            mkv::MkvTrackKind::Video {
                width: track.width,
                height: track.height,
                default_duration_ns: track.default_duration_ns,
                colour: Colour {
                    space: Some("bt709".into()),
                    ..Colour::default()
                },
                bits_per_channel: 8,
            }
        } else if track.track_type == 2 {
            mkv::MkvTrackKind::Audio {
                sample_rate: track.sample_rate.max(1),
                channels: track.channels.max(1),
            }
        } else {
            mkv::MkvTrackKind::Subtitle
        };
        let mut private = track.codec_private.clone();
        if let Some(ref video_encoder) = encoder {
            if track.track_number == video.track_number {
                if let Some(cfg) = video_encoder.config() {
                    private = cfg;
                }
            } else if track.track_type == 2 && track.codec_id == "A_AAC" {
                let audio = super::reencode::SoundEncoder::new(track, audio_bitrate_kbps, policy)
                    .map_err(EncodeStepError::Fatal)?;
                private = audio.config();
                sound.insert(number, audio);
            } else {
                notes.push(format!(
                    "Preserved track {} ({}) without recoding.",
                    track.track_number, track.codec_id
                ));
            }
        }
        specs.push(mkv::MkvTrackSpec {
            track_number: number,
            codec_id: track.codec_id.clone(),
            codec_private: private,
            language: track.language,
            name: track.name.clone(),
            default_track: number == 1,
            kind,
        });
        map.insert(track.track_number, number);
    }

    let tags = matroska_tags(media_tags, track_tags);
    let attachments = matroska_cover_attachments(track_tags);
    let cover_written = !attachments.is_empty();
    let att_bytes: u64 = attachments.iter().map(|a| a.data.len() as u64).sum();
    let _lease = super::acquire_budget(
        policy,
        "cut_mkv",
        att_bytes
            .saturating_mul(4)
            .saturating_add(mkv::WRITER_BUFFER_BYTES),
    )
    .map_err(EncodeStepError::Fatal)?;

    let title = media_tags.title.clone();
    let video_out_num = map.get(&video.track_number).copied();
    let defer_writer = encoder.as_ref().is_some_and(|enc| enc.config().is_none());
    let mut writer: Option<mkv::MkvWriter> = if defer_writer {
        None
    } else {
        Some(
            mkv::MkvWriter::create_with_tags_and_attachments(
                target,
                &title,
                &specs,
                &tags,
                &attachments,
            )
            .map_err(EncodeStepError::Fatal)?,
        )
    };
    enum DeferredMkvEvent {
        Video(u64, u64, bool, Vec<u8>),
        AudioEnc(u64, u64, Vec<u8>),
        Subtitle(u64, u64, u64, Vec<u8>),
        Block(u64, u64, bool, Vec<u8>),
    }
    let mut deferred_events: Vec<DeferredMkvEvent> = Vec::new();
    let mut video_samples = 0usize;
    let mut submitted_video = 0usize;
    let mut hw_fallback: Option<String> = None;

    let open_deferred_writer = |writer: &mut Option<mkv::MkvWriter>,
                                specs: &mut [mkv::MkvTrackSpec],
                                sound: &mut BTreeMap<u64, super::reencode::SoundEncoder>,
                                deferred: &mut Vec<DeferredMkvEvent>,
                                avcc: &[u8]|
     -> R<()> {
        if writer.is_some() {
            return Ok(());
        }
        if let Some(vnum) = video_out_num {
            if let Some(spec) = specs.iter_mut().find(|s| s.track_number == vnum) {
                spec.codec_private = avcc.to_vec();
            }
        }
        let mut w = mkv::MkvWriter::create_with_tags_and_attachments(
            target,
            &title,
            specs,
            &tags,
            &attachments,
        )?;
        for event in deferred.drain(..) {
            match event {
                DeferredMkvEvent::Video(num, pts, kf, data) => {
                    w.write_block(num, pts, kf, &data)?;
                }
                DeferredMkvEvent::AudioEnc(num, rel, data) => {
                    if let Some(audio) = sound.get_mut(&num) {
                        audio.push(&mut w, num, rel, &data)?;
                    }
                }
                DeferredMkvEvent::Subtitle(num, rel, dur, data) => {
                    w.write_subtitle(num, rel, dur, &data)?;
                }
                DeferredMkvEvent::Block(num, rel, kf, data) => {
                    w.write_block(num, rel, kf, &data)?;
                }
            }
        }
        *writer = Some(w);
        Ok(())
    };

    // Preserve the physical decode order, including B pictures. The muxer accepts
    // presentation timestamps out of order. Pass each borrowed frame straight
    // through instead of sorting and copying a queue of compressed payloads.
    let mut payload =
        super::acquire_budget(policy, "mkv_block", 0).map_err(EncodeStepError::Fatal)?;
    let stream_res = mkv::stream_mkv_blocks(source, |_meta, blk| {
        let Some(&out_num) = map.get(&blk.track_number) else {
            return Ok(true);
        };
        let track = &meta.tracks[out_num as usize - 1];
        for (idx, frame) in blk.frames.iter().enumerate() {
            let pts = frame_time_ms(blk, track, idx);
            if Some(out_num) == video_out_num {
                if let Some(ref mut enc) = encoder {
                    payload.grow(policy, "mkv_block", (frame.len() as u64).saturating_mul(4))?;
                    let is_first = submitted_video == 0;
                    if pts >= cut_start_ms && pts < cut_end_ms {
                        submitted_video += 1;
                    }
                    let units = match enc.picture(frame, pts, cut_start_ms, cut_end_ms, is_first) {
                        Ok(u) => u,
                        Err(EncodeStepError::HwFallback(reason)) => {
                            hw_fallback = Some(reason);
                            return Ok(false);
                        }
                        Err(EncodeStepError::Fatal(err)) => return Err(err),
                    };
                    for coded in units {
                        if writer.is_none() {
                            if let Some(cfg) = coded
                                .avcc_record
                                .as_deref()
                                .filter(|c| !c.is_empty())
                                .map(|c| c.to_vec())
                                .or_else(|| enc.config())
                            {
                                open_deferred_writer(
                                    &mut writer,
                                    &mut specs,
                                    &mut sound,
                                    &mut deferred_events,
                                    &cfg,
                                )?;
                            }
                        }
                        if let Some(ref mut w) = writer {
                            w.write_block(
                                out_num,
                                coded.pts_ms,
                                coded.keyframe,
                                &coded.avcc_sample,
                            )?;
                        } else {
                            deferred_events.push(DeferredMkvEvent::Video(
                                out_num,
                                coded.pts_ms,
                                coded.keyframe,
                                coded.avcc_sample,
                            ));
                        }
                        video_samples += 1;
                    }
                    continue;
                }
            }
            if pts >= cut_end_ms
                || (pts < cut_start_ms
                    && (track.track_type != 17
                        || pts.saturating_add(blk.duration_ms.unwrap_or(0)) <= cut_start_ms))
            {
                continue;
            }
            payload.grow(policy, "mkv_block", (frame.len() as u64).saturating_mul(4))?;
            let relative = pts.saturating_sub(cut_start_ms);
            if let Some(ref mut w) = writer {
                if let Some(audio) = sound.get_mut(&out_num) {
                    audio.push(w, out_num, relative, frame)?;
                } else if track.track_type == 17 && blk.duration_ms.is_some() {
                    let until = pts
                        .saturating_add(blk.duration_ms.unwrap_or_default())
                        .min(cut_end_ms);
                    w.write_subtitle(
                        out_num,
                        relative,
                        until.saturating_sub(pts.max(cut_start_ms)),
                        frame,
                    )?;
                } else {
                    w.write_block(out_num, relative, blk.keyframe, frame)?;
                }
            } else if sound.contains_key(&out_num) {
                deferred_events.push(DeferredMkvEvent::AudioEnc(
                    out_num,
                    relative,
                    frame.to_vec(),
                ));
            } else if track.track_type == 17 && blk.duration_ms.is_some() {
                let until = pts
                    .saturating_add(blk.duration_ms.unwrap_or_default())
                    .min(cut_end_ms);
                deferred_events.push(DeferredMkvEvent::Subtitle(
                    out_num,
                    relative,
                    until.saturating_sub(pts.max(cut_start_ms)),
                    frame.to_vec(),
                ));
            } else {
                deferred_events.push(DeferredMkvEvent::Block(
                    out_num,
                    relative,
                    blk.keyframe,
                    frame.to_vec(),
                ));
            }
            if Some(out_num) == video_out_num && !frame.is_empty() {
                video_samples += 1;
            }
        }
        Ok(true)
    });
    if let Some(reason) = hw_fallback {
        return Err(EncodeStepError::HwFallback(reason));
    }
    stream_res.map_err(EncodeStepError::Fatal)?;

    if let Some(ref mut enc) = encoder {
        let flushed = enc.flush()?;
        if let Some(vnum) = video_out_num {
            for coded in flushed {
                if writer.is_none() {
                    if let Some(cfg) = coded
                        .avcc_record
                        .as_deref()
                        .filter(|c| !c.is_empty())
                        .map(|c| c.to_vec())
                        .or_else(|| enc.config())
                    {
                        open_deferred_writer(
                            &mut writer,
                            &mut specs,
                            &mut sound,
                            &mut deferred_events,
                            &cfg,
                        )
                        .map_err(EncodeStepError::Fatal)?;
                    }
                }
                if let Some(ref mut w) = writer {
                    w.write_block(vnum, coded.pts_ms, coded.keyframe, &coded.avcc_sample)
                        .map_err(EncodeStepError::Fatal)?;
                } else {
                    deferred_events.push(DeferredMkvEvent::Video(
                        vnum,
                        coded.pts_ms,
                        coded.keyframe,
                        coded.avcc_sample,
                    ));
                }
                video_samples += 1;
            }
        }
        if submitted_video > 0 && (writer.is_none() || video_samples == 0) && enc.is_hardware() {
            return Err(EncodeStepError::HwFallback(
                "Hardware H.264 encoder returned no decodable Matroska output; executed on multicore CPU"
                    .to_owned(),
            ));
        }
    }

    let Some(mut writer) = writer else {
        return Err(EncodeStepError::Fatal(
            "The requested interval contains no video samples".into(),
        ));
    };
    for (number, audio) in &mut sound {
        audio
            .flush(&mut writer, *number)
            .map_err(EncodeStepError::Fatal)?;
    }
    if video_samples == 0 {
        return Err(EncodeStepError::Fatal(
            "The requested interval contains no video samples".into(),
        ));
    }

    let execution_receipt = encoder
        .as_ref()
        .map(super::reencode::PictureEncoder::receipt);
    let duration_ms = cut_end_ms.saturating_sub(cut_start_ms);
    writer
        .finish_with_chapters(Some(duration_ms), &chapters)
        .map_err(EncodeStepError::Fatal)?;
    let bytes_written = super::output_size(target).map_err(EncodeStepError::Fatal)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms: cut_start_ms,
        end_ms: cut_end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks: meta
            .tracks
            .iter()
            .filter(|track| track.track_type == 2)
            .count(),
        subtitle_tracks: meta
            .tracks
            .iter()
            .filter(|track| track.track_type == 17)
            .count(),
        container: Container::Mkv,
        cover_written,
        notes,
        execution_receipt,
    })
}

/// Standard ISO/IEC 14496-3 AAC-LC sampling rates.
const AAC_STANDARD_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

fn nearest_aac_rate(rate: u32) -> u32 {
    if AAC_STANDARD_RATES.contains(&rate) {
        return rate;
    }
    AAC_STANDARD_RATES
        .iter()
        .copied()
        .min_by_key(|&r| r.abs_diff(rate))
        .unwrap_or(48_000)
}

fn is_supported_aac_channels(ch: usize) -> bool {
    matches!(ch, 1 | 2 | 3 | 4 | 5 | 6 | 8)
}

/// Encode UTF-8 text into a 3GPP / QuickTime `tx3g` timed-text sample
/// (`[u16 big-endian length][UTF-8 bytes]`).
fn encode_tx3g_text(text: &str) -> Vec<u8> {
    let trimmed = text.trim_matches(|c| c == '\0' || c == '\r' || c == '\n');
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut end = trimmed.len().min(usize::from(u16::MAX));
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let bytes = &trimmed.as_bytes()[..end];
    let mut out = Vec::with_capacity(2 + bytes.len());
    out.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(bytes);
    out
}

/// Extract plain UTF-8 bytes from a `tx3g` timed-text sample.
fn decode_tx3g_text(sample: &[u8]) -> Vec<u8> {
    if sample.len() < 2 {
        return Vec::new();
    }
    let len = usize::from(u16::from_be_bytes([sample[0], sample[1]]));
    let end = (2 + len).min(sample.len());
    sample[2..end].to_vec()
}

/// Convert one Matroska `S_TEXT/ASS` or `S_TEXT/SSA` dialogue block payload
/// into plain UTF-8 text suitable for MP4 `tx3g`.
fn ass_block_to_plain_text(raw: &str) -> String {
    // Matroska ASS block format:
    // ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
    let mut body = raw;
    let mut commas = 0usize;
    for (idx, ch) in raw.char_indices() {
        if ch == ',' {
            commas += 1;
            if commas == 8 {
                body = &raw[idx + 1..];
                break;
            }
        }
    }
    let mut out = String::with_capacity(body.len());
    let mut in_brace = false;
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => in_brace = true,
            '}' if in_brace => in_brace = false,
            _ if in_brace => {}
            '\\' => match chars.peek().copied() {
                Some('N') | Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('h') => {
                    chars.next();
                    out.push(' ');
                }
                _ => out.push('\\'),
            },
            other => out.push(other),
        }
    }
    out
}

/// Parse an optional VobSub 16-entry RGB hex palette from Matroska `S_VOBSUB`
/// CodecPrivate (`palette: RRGGBB, ...`) into the 64-byte YUV palette `Mp4Writer`
/// expects.
fn parse_vobsub_palette_yuv(codec_private: &[u8]) -> [u8; 64] {
    let mut yuv = [0u8; 64];
    let text = String::from_utf8_lossy(codec_private);
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("palette:")
            .or_else(|| trimmed.strip_prefix("PALETTE:"))
        {
            for (idx, entry) in rest.split(',').take(16).enumerate() {
                let hex = entry.trim();
                if let Ok(rgb) = u32::from_str_radix(hex, 16) {
                    let r = ((rgb >> 16) & 0xFF) as f64;
                    let g = ((rgb >> 8) & 0xFF) as f64;
                    let b = (rgb & 0xFF) as f64;
                    let y = (0.299 * r + 0.587 * g + 0.114 * b)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let u = (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let v = (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    yuv[idx * 4] = 0;
                    yuv[idx * 4 + 1] = y;
                    yuv[idx * 4 + 2] = u;
                    yuv[idx * 4 + 3] = v;
                }
            }
            break;
        }
    }
    yuv
}

/// Stream-cut one clip from a Matroska source and remux it into MP4 while
/// preserving every source track (copying compatible streams, converting
/// decodable audio and text subtitle tracks where needed, and refusing
/// truthfully before writing output if any source track cannot be preserved).
#[allow(clippy::too_many_arguments)]
fn cut_mkv_into_mp4(
    source: &Path,
    target: &Path,
    meta: &mkv::MkvMetadata,
    video: &mkv::MkvDemuxTrack,
    mut encoder: Option<super::reencode::PictureEncoder>,
    cut_start_ms: u64,
    cut_end_ms: u64,
    audio_bitrate_kbps: u32,
    chapters: &[MarkerSpan],
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    mut notes: Vec<String>,
    policy: &BudgetPolicy,
) -> Result<CutOutcome, super::reencode::EncodeStepError> {
    use super::reencode::EncodeStepError;

    let mut hw_fallback: Option<String> = None;
    let res: R<CutOutcome> = (|| {
        if video.codec_id != "V_MPEG4/ISO/AVC" {
            return Err(format!(
            "Stream-copying Matroska video codec {:?} into MP4 is not supported; use container \"mkv\" or cut_mode \"reencode\"",
            video.codec_id
        ));
        }
        let video_track_count = meta.tracks.iter().filter(|t| t.track_type == 1).count();
        if video_track_count > 1 {
            return Err(format!(
            "music_video_rip: Matroska source carries {video_track_count} video tracks and MP4 output carries one; use container \"mkv\" to preserve every video track"
        ));
        }
        for tr in &meta.tracks {
            if !matches!(tr.track_type, 1 | 2 | 17) {
                return Err(format!(
                "music_video_rip: cannot preserve Matroska track {} (type {}, codec {:?}) in MP4 output; use container \"mkv\" to keep every source track",
                tr.track_number, tr.track_type, tr.codec_id
            ));
            }
        }

        enum MkvAudioDecoder {
            Aac(crate::media_pipeline::aac_lc::AacLcStreamDecoder),
            Opus(Option<opus::OpusStreamDecoder>),
            Vorbis {
                decoder: Option<ogg::VorbisStreamDecoder>,
                headers: Vec<Vec<u8>>,
            },
            Flac(flac::FlacPacketDecoder),
            Mpeg(mpeg_audio::MpegAudioStreamDecoder),
            Pcm {
                is_float: bool,
                big_endian: bool,
            },
        }

        struct MkvTranscodeAudio {
            mp4_index: usize,
            src_rate: u32,
            dst_rate: u32,
            channels: usize,
            encoder: crate::media_pipeline::aac::AacPcmStream,
            decoder: MkvAudioDecoder,
            pcm_buf: Vec<f32>,
        }

        enum MkvAudioHandler {
            Copy(usize),
            Transcode(Box<MkvTranscodeAudio>),
        }

        enum MkvSubMode {
            Utf8,
            Ass,
            VobSub,
        }

        struct MkvSubHandler {
            mp4_index: usize,
            mode: MkvSubMode,
            wrote_any: bool,
        }

        // Plan and validate EVERY audio and subtitle track BEFORE opening the
        // output MP4 writer so unsupported codecs return a clean error without
        // creating partial output files.
        enum AudioPlan {
            CopySpec {
                track_number: u64,
                spec: mp4::AudioTrackSpec,
            },
            TranscodeSpec {
                track_number: u64,
                codec_id: String,
                name: String,
                language: [u8; 3],
                src_rate: u32,
                dst_rate: u32,
                channels: usize,
                decoder: MkvAudioDecoder,
            },
        }

        let mut audio_plans: Vec<AudioPlan> = Vec::new();
        for tr in meta.tracks.iter().filter(|t| t.track_type == 2) {
            let name = if tr.name.trim().is_empty() {
                "Audio".to_owned()
            } else {
                tr.name.clone()
            };
            let rate = tr.sample_rate.max(1);
            let ch = tr.channels.max(1);
            match tr.codec_id.as_str() {
                "A_AC3" => {
                    audio_plans.push(AudioPlan::CopySpec {
                        track_number: tr.track_number,
                        spec: mp4::AudioTrackSpec::ac3(name, tr.language, rate, ch),
                    });
                }
                "A_AAC" if encoder.is_some() => {
                    use crate::media_pipeline::aac_lc;
                    let (rate, ch) = if tr.codec_private.is_empty() {
                        (rate, ch)
                    } else {
                        aac_lc::validate_aac_lc_config(&tr.codec_private)?
                    };
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: rate,
                        dst_rate: rate,
                        channels: usize::from(ch),
                        decoder: MkvAudioDecoder::Aac(aac_lc::AacLcStreamDecoder::new(
                            usize::from(ch),
                            rate,
                        )?),
                    });
                }
                "A_AAC" => {
                    let asc = [
                        tr.codec_private.first().copied().unwrap_or(0x11),
                        tr.codec_private.get(1).copied().unwrap_or(0x90),
                    ];
                    audio_plans.push(AudioPlan::CopySpec {
                        track_number: tr.track_number,
                        spec: mp4::AudioTrackSpec::aac(name, tr.language, rate, ch, asc),
                    });
                }
                "A_ALAC" => {
                    let cookie = if tr.codec_private.len() == 24 {
                        tr.codec_private.clone()
                    } else if tr.codec_private.len() >= 28 {
                        tr.codec_private[tr.codec_private.len() - 24..].to_vec()
                    } else {
                        return Err(format!(
                        "music_video_rip: Matroska ALAC audio track {} is missing its 24-byte ALAC magic cookie",
                        tr.track_number
                    ));
                    };
                    audio_plans.push(AudioPlan::CopySpec {
                        track_number: tr.track_number,
                        spec: mp4::AudioTrackSpec::alac(name, tr.language, rate, ch, cookie),
                    });
                }
                "A_OPUS" => {
                    let (decoder, dec_ch) = if tr.codec_private.starts_with(b"OpusHead") {
                        let dec = opus::OpusStreamDecoder::new(&tr.codec_private).map_err(|e| {
                            format!(
                                "music_video_rip: cannot initialize Opus decoder for track {}: {e}",
                                tr.track_number
                            )
                        })?;
                        let c = dec.channels();
                        (Some(dec), c)
                    } else {
                        (None, usize::from(ch))
                    };
                    if !is_supported_aac_channels(dec_ch) {
                        return Err(format!(
                        "music_video_rip: cannot convert {dec_ch}-channel Matroska Opus track {} to MP4 AAC-LC; use container \"mkv\" to preserve every source stream",
                        tr.track_number
                    ));
                    }
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: 48_000,
                        dst_rate: 48_000,
                        channels: dec_ch,
                        decoder: MkvAudioDecoder::Opus(decoder),
                    });
                }
                "A_VORBIS" => {
                    let (decoder, dec_rate, dec_ch) = if let Some(hdrs) =
                        mkv_audio::xiph_lace_packets(&tr.codec_private).filter(|h| h.len() >= 3)
                    {
                        let dec =
                            ogg::VorbisStreamDecoder::from_headers(hdrs[0], hdrs[1], hdrs[2])
                                .map_err(|e| {
                                    format!(
                                        "music_video_rip: cannot initialize Vorbis decoder for track {}: {e}",
                                        tr.track_number
                                    )
                                })?;
                        let r = dec.sample_rate();
                        let c = dec.channels();
                        (Some(dec), r, c)
                    } else {
                        (None, rate, usize::from(ch))
                    };
                    if !is_supported_aac_channels(dec_ch) {
                        return Err(format!(
                        "music_video_rip: cannot convert {dec_ch}-channel Matroska Vorbis track {} to MP4 AAC-LC; use container \"mkv\" to preserve every source stream",
                        tr.track_number
                    ));
                    }
                    let dst_rate = nearest_aac_rate(dec_rate);
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: dec_rate,
                        dst_rate,
                        channels: dec_ch,
                        decoder: MkvAudioDecoder::Vorbis {
                            decoder,
                            headers: Vec::with_capacity(3),
                        },
                    });
                }
                "A_FLAC" => {
                    let dec =
                        flac::FlacPacketDecoder::from_header(&tr.codec_private).map_err(|e| {
                            format!(
                                "music_video_rip: cannot initialize FLAC decoder for track {}: {e}",
                                tr.track_number
                            )
                        })?;
                    let dec_rate = dec.sample_rate();
                    let dec_ch = dec.channels();
                    if !is_supported_aac_channels(dec_ch) {
                        return Err(format!(
                        "music_video_rip: cannot convert {dec_ch}-channel Matroska FLAC track {} to MP4 AAC-LC; use container \"mkv\" to preserve every source stream",
                        tr.track_number
                    ));
                    }
                    let dst_rate = nearest_aac_rate(dec_rate);
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: dec_rate,
                        dst_rate,
                        channels: dec_ch,
                        decoder: MkvAudioDecoder::Flac(dec),
                    });
                }
                "A_MPEG/L3" | "A_MPEG/L2" => {
                    let dec_ch = usize::from(ch);
                    if !is_supported_aac_channels(dec_ch) {
                        return Err(format!(
                        "music_video_rip: cannot convert {dec_ch}-channel Matroska MPEG audio track {} to MP4 AAC-LC; use container \"mkv\" to preserve every source stream",
                        tr.track_number
                    ));
                    }
                    let dst_rate = nearest_aac_rate(rate);
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: rate,
                        dst_rate,
                        channels: dec_ch,
                        decoder: MkvAudioDecoder::Mpeg(mpeg_audio::MpegAudioStreamDecoder::new()),
                    });
                }
                "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
                    let dec_ch = usize::from(ch);
                    if !is_supported_aac_channels(dec_ch) {
                        return Err(format!(
                        "music_video_rip: cannot convert {dec_ch}-channel Matroska PCM track {} to MP4 AAC-LC; use container \"mkv\" to preserve every source stream",
                        tr.track_number
                    ));
                    }
                    let dst_rate = nearest_aac_rate(rate);
                    audio_plans.push(AudioPlan::TranscodeSpec {
                        track_number: tr.track_number,
                        codec_id: tr.codec_id.clone(),
                        name,
                        language: tr.language,
                        src_rate: rate,
                        dst_rate,
                        channels: dec_ch,
                        decoder: MkvAudioDecoder::Pcm {
                            is_float: tr.codec_id == "A_PCM/FLOAT/IEEE",
                            big_endian: tr.codec_id == "A_PCM/INT/BIG",
                        },
                    });
                }
                other => {
                    return Err(format!(
                    "music_video_rip: cannot copy or convert Matroska audio track {} ({other:?}) into MP4 without dropping it; use container \"mkv\" to preserve every source stream",
                    tr.track_number
                ));
                }
            }
        }

        struct SubPlan {
            track_number: u64,
            codec_id: String,
            spec: mp4::SubtitleTrackSpec,
            mode: MkvSubMode,
        }

        let mut sub_plans: Vec<SubPlan> = Vec::new();
        for tr in meta.tracks.iter().filter(|t| t.track_type == 17) {
            let name = if tr.name.trim().is_empty() {
                "Subtitles".to_owned()
            } else {
                tr.name.clone()
            };
            let (mode, palette_yuv) = match tr.codec_id.as_str() {
                "S_TEXT/UTF8" | "S_TEXT/WEBVTT" | "D_WEBVTT/SUBTITLES" => {
                    (MkvSubMode::Utf8, [0u8; 64])
                }
                "S_TEXT/ASS" | "S_TEXT/SSA" => (MkvSubMode::Ass, [0u8; 64]),
                "S_VOBSUB" => (
                    MkvSubMode::VobSub,
                    parse_vobsub_palette_yuv(&tr.codec_private),
                ),
                other => {
                    return Err(format!(
                    "music_video_rip: cannot copy or convert Matroska subtitle track {} ({other:?}) into MP4 without dropping it; use container \"mkv\" to preserve every source stream",
                    tr.track_number
                ));
                }
            };
            sub_plans.push(SubPlan {
                track_number: tr.track_number,
                codec_id: tr.codec_id.clone(),
                spec: mp4::SubtitleTrackSpec {
                    name,
                    language_iso639_2: tr.language,
                    width: video.width.max(16),
                    height: video.height.max(16),
                    palette_yuv,
                    enabled: true,
                },
                mode,
            });
        }

        let ilst_body = if track_tags.is_empty() {
            Vec::new()
        } else {
            crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags)
        };
        let transcode_count = audio_plans
            .iter()
            .filter(|p| matches!(p, AudioPlan::TranscodeSpec { .. }))
            .count() as u64;
        let work_bytes = (ilst_body.len() as u64)
            .saturating_add(256 * 1024)
            .saturating_add(transcode_count.saturating_mul(256 * 1024));
        let _lease = super::acquire_budget(policy, "cut_mkv_into_mp4", work_bytes)?;

        let fps = if video.default_duration_ns > 0 {
            ((1_000_000_000u64 + video.default_duration_ns / 2) / video.default_duration_ns).max(1)
                as u32
        } else {
            24
        };
        let mut writer = if overwrite {
            mp4::Mp4Writer::create(
                target,
                video.width.max(16),
                video.height.max(16),
                fps,
                media_tags,
                chapters,
            )?
        } else {
            mp4::Mp4Writer::create_exclusive(
                target,
                video.width.max(16),
                video.height.max(16),
                fps,
                media_tags,
                chapters,
            )?
        };
        writer.set_yolo(policy.mode.is_yolo())?;
        let mut avcc = video.codec_private.clone();
        let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
            let nls = usize::from((avcc[4] & 0x03) + 1);
            avcc[4] |= 0x03;
            nls
        } else {
            4
        };
        if let Ok(delta) = u32::try_from(video.default_duration_ns) {
            if delta > 0 {
                writer.set_picture_rate(1_000_000_000, delta)?;
            }
        }
        let mut config_written = false;
        if let Some(ref enc) = encoder {
            if let Some(cfg) = enc.config() {
                writer.set_video_config(cfg);
                config_written = true;
            }
        } else {
            writer.set_video_config(avcc);
            config_written = true;
        }
        if !ilst_body.is_empty() {
            writer.set_custom_ilst_body(ilst_body);
        }

        let mut audio_handlers: BTreeMap<u64, MkvAudioHandler> = BTreeMap::new();
        for plan in audio_plans {
            match plan {
                AudioPlan::CopySpec { track_number, spec } => {
                    let idx = writer.add_audio(spec);
                    audio_handlers.insert(track_number, MkvAudioHandler::Copy(idx));
                }
                AudioPlan::TranscodeSpec {
                    track_number,
                    codec_id,
                    name,
                    language,
                    src_rate,
                    dst_rate,
                    channels,
                    decoder,
                } => {
                    let encoder = AacEncoder::new(dst_rate, channels as u16, audio_bitrate_kbps);
                    let idx = writer.add_audio(mp4::AudioTrackSpec::aac(
                        name,
                        language,
                        dst_rate,
                        channels as u16,
                        encoder.audio_specific_config(),
                    ));
                    notes.push(format!(
                    "Converted Matroska audio track {track_number} ({codec_id}) to AAC-LC for MP4 output."
                ));
                    audio_handlers.insert(
                        track_number,
                        MkvAudioHandler::Transcode(Box::new(MkvTranscodeAudio {
                            mp4_index: idx,
                            src_rate,
                            dst_rate,
                            channels,
                            encoder: crate::media_pipeline::aac::AacPcmStream::new(encoder),
                            decoder,
                            pcm_buf: Vec::with_capacity(16 * 1024 * channels),
                        })),
                    );
                }
            }
        }

        let mut sub_handlers: BTreeMap<u64, MkvSubHandler> = BTreeMap::new();
        for plan in sub_plans {
            let idx = match plan.mode {
                MkvSubMode::VobSub => writer.add_subtitle(plan.spec),
                MkvSubMode::Utf8 | MkvSubMode::Ass => {
                    notes.push(format!(
                        "Converted Matroska subtitle track {} ({}) to MP4 timed text (tx3g).",
                        plan.track_number, plan.codec_id
                    ));
                    writer.add_text_subtitle(plan.spec)
                }
            };
            sub_handlers.insert(
                plan.track_number,
                MkvSubHandler {
                    mp4_index: idx,
                    mode: plan.mode,
                    wrote_any: false,
                },
            );
        }

        let flush_aac = |writer: &mut mp4::Mp4Writer,
                         state: &mut MkvTranscodeAudio,
                         final_flush: bool|
         -> R<()> {
            let frame_samples = 1024 * state.channels;
            if state.pcm_buf.is_empty() {
                return Ok(());
            }
            let emit_len = if final_flush {
                let rem = state.pcm_buf.len() % frame_samples;
                if rem != 0 {
                    state
                        .pcm_buf
                        .resize(state.pcm_buf.len() + (frame_samples - rem), 0.0);
                }
                state.pcm_buf.len()
            } else {
                (state.pcm_buf.len() / frame_samples) * frame_samples
            };
            if emit_len == 0 {
                return Ok(());
            }
            let frames = state.encoder.push_f32(&state.pcm_buf[..emit_len]);
            for frame in &frames {
                writer.write_audio_sample_with_duration(
                    state.mp4_index,
                    &frame.data,
                    frame.samples_per_channel.max(1),
                )?;
            }
            state.pcm_buf.drain(..emit_len);
            Ok(())
        };

        let mut video_samples = 0usize;
        let mut submitted_video = 0usize;
        let mut pcm_chunk = Vec::new();
        mkv::stream_mkv_blocks(source, |_meta, blk| {
            if blk.track_number == video.track_number {
                for (idx, frame) in blk.frames.iter().enumerate() {
                    let pts = frame_time_ms(blk, video, idx);
                    if let Some(ref mut enc) = encoder {
                        let is_first = submitted_video == 0;
                        if pts >= cut_start_ms && pts < cut_end_ms {
                            submitted_video += 1;
                        }
                        let units =
                            match enc.picture(frame, pts, cut_start_ms, cut_end_ms, is_first) {
                                Ok(u) => u,
                                Err(EncodeStepError::HwFallback(reason)) => {
                                    hw_fallback = Some(reason);
                                    return Ok(false);
                                }
                                Err(EncodeStepError::Fatal(err)) => return Err(err),
                            };
                        for coded in units {
                            if !config_written {
                                if let Some(cfg) = coded.avcc_record.filter(|c| !c.is_empty()) {
                                    writer.set_video_config(cfg);
                                    config_written = true;
                                }
                            }
                            writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
                            video_samples += 1;
                        }
                    } else {
                        if pts < cut_start_ms || pts >= cut_end_ms {
                            continue;
                        }
                        let norm = mkv::normalize_video_nal_lengths(frame, nal_len_size);
                        writer.write_video_sample(&norm, blk.keyframe && idx == 0)?;
                        video_samples += 1;
                    }
                }
                return Ok(true);
            }
            if let Some(handler) = audio_handlers.get_mut(&blk.track_number) {
                let track = meta
                    .tracks
                    .iter()
                    .find(|t| t.track_number == blk.track_number)
                    .ok_or("Missing Matroska audio track")?;
                match handler {
                    MkvAudioHandler::Copy(audio_idx) => {
                        for (i, frame) in blk.frames.iter().enumerate() {
                            let pts = frame_time_ms(blk, track, i);
                            if pts < cut_start_ms || pts >= cut_end_ms {
                                continue;
                            }
                            writer.write_audio_sample(*audio_idx, frame)?;
                        }
                    }
                    MkvAudioHandler::Transcode(state) => {
                        for (i, frame) in blk.frames.iter().enumerate() {
                            let pts = frame_time_ms(blk, track, i);
                            let in_window = pts >= cut_start_ms && pts < cut_end_ms;
                            pcm_chunk.clear();
                            match &mut state.decoder {
                                MkvAudioDecoder::Aac(dec) => {
                                    if in_window {
                                        dec.decode_frame(frame, &mut pcm_chunk)?;
                                    }
                                }
                                MkvAudioDecoder::Opus(dec_opt) => {
                                    if dec_opt.is_none() {
                                        *dec_opt = Some(opus::OpusStreamDecoder::new(frame)?);
                                        continue;
                                    }
                                    if in_window {
                                        if let Some(dec) = dec_opt.as_mut() {
                                            dec.decode_packet(frame, &mut pcm_chunk)?;
                                        }
                                    }
                                }
                                MkvAudioDecoder::Vorbis { decoder, headers } => {
                                    if decoder.is_none() {
                                        headers.push(frame.to_vec());
                                        if headers.len() == 3 {
                                            let dec = ogg::VorbisStreamDecoder::from_headers(
                                                &headers[0],
                                                &headers[1],
                                                &headers[2],
                                            )?;
                                            state.src_rate = dec.sample_rate();
                                            *decoder = Some(dec);
                                            headers.clear();
                                        }
                                        continue;
                                    }
                                    if in_window {
                                        if let Some(dec) = decoder.as_mut() {
                                            dec.decode_packet(frame, &mut pcm_chunk)?;
                                        }
                                    }
                                }
                                MkvAudioDecoder::Flac(dec) => {
                                    if in_window {
                                        dec.decode_packet(frame, &mut pcm_chunk)?;
                                    }
                                }
                                MkvAudioDecoder::Mpeg(dec) => {
                                    if in_window {
                                        dec.push_bytes(frame, &mut pcm_chunk)?;
                                        if dec.sample_rate() != 0 {
                                            state.src_rate = dec.sample_rate();
                                        }
                                    }
                                }
                                MkvAudioDecoder::Pcm {
                                    is_float,
                                    big_endian,
                                } => {
                                    if in_window {
                                        if *is_float {
                                            for raw in frame.chunks_exact(4) {
                                                pcm_chunk.push(f32::from_le_bytes([
                                                    raw[0], raw[1], raw[2], raw[3],
                                                ]));
                                            }
                                        } else {
                                            for raw in frame.chunks_exact(2) {
                                                let v = if *big_endian {
                                                    i16::from_be_bytes([raw[0], raw[1]])
                                                } else {
                                                    i16::from_le_bytes([raw[0], raw[1]])
                                                };
                                                pcm_chunk.push(f32::from(v) / 32768.0);
                                            }
                                        }
                                    }
                                }
                            }
                            if in_window && !pcm_chunk.is_empty() {
                                if state.src_rate != state.dst_rate {
                                    let resampled = resample_f32(
                                        &pcm_chunk,
                                        state.channels,
                                        state.src_rate,
                                        state.dst_rate,
                                    );
                                    state.pcm_buf.extend_from_slice(&resampled);
                                } else {
                                    state.pcm_buf.extend_from_slice(&pcm_chunk);
                                }
                                if state.pcm_buf.len() >= 16 * 1024 * state.channels {
                                    flush_aac(&mut writer, state, false)?;
                                }
                            }
                        }
                    }
                }
                return Ok(true);
            }
            if let Some(sub) = sub_handlers.get_mut(&blk.track_number) {
                let cue_dur = blk.duration_ms.unwrap_or(2_000).max(1);
                let cue_end = blk.pts_ms.saturating_add(cue_dur);
                if cue_end <= cut_start_ms || blk.pts_ms >= cut_end_ms {
                    return Ok(true);
                }
                let rel_start = blk.pts_ms.saturating_sub(cut_start_ms);
                let rel_end = cue_end.min(cut_end_ms).saturating_sub(cut_start_ms);
                let rel_dur = rel_end.saturating_sub(rel_start).max(1);
                for frame in &blk.frames {
                    let sample = match sub.mode {
                        MkvSubMode::Utf8 => encode_tx3g_text(&String::from_utf8_lossy(frame)),
                        MkvSubMode::Ass => {
                            let plain = ass_block_to_plain_text(&String::from_utf8_lossy(frame));
                            encode_tx3g_text(&plain)
                        }
                        MkvSubMode::VobSub => frame.to_vec(),
                    };
                    if !sample.is_empty() {
                        writer.write_subtitle_sample(sub.mp4_index, rel_start, rel_dur, &sample)?;
                        sub.wrote_any = true;
                    }
                }
            }
            Ok(true)
        })?;

        if hw_fallback.is_some() {
            return Err("hardware fallback".into());
        }
        if let Some(ref mut enc) = encoder {
            let flushed = match enc.flush() {
                Ok(units) => units,
                Err(EncodeStepError::HwFallback(reason)) => {
                    hw_fallback = Some(reason);
                    return Err("hardware fallback".into());
                }
                Err(EncodeStepError::Fatal(err)) => return Err(err),
            };
            for coded in flushed {
                if !config_written {
                    if let Some(cfg) = coded.avcc_record.filter(|c| !c.is_empty()) {
                        writer.set_video_config(cfg);
                        config_written = true;
                    }
                }
                writer.write_video_sample(&coded.avcc_sample, coded.keyframe)?;
                video_samples += 1;
            }
            if !config_written {
                if let Some(cfg) = enc.config() {
                    writer.set_video_config(cfg);
                    config_written = true;
                }
            }
            if submitted_video > 0 && (video_samples == 0 || !config_written) && enc.is_hardware() {
                hw_fallback = Some(
                "Hardware H.264 encoder returned no decodable output; executed on multicore CPU"
                    .to_owned(),
            );
                return Err("hardware fallback".into());
            }
        }

        for handler in audio_handlers.values_mut() {
            if let MkvAudioHandler::Transcode(state) = handler {
                flush_aac(&mut writer, state, true)?;
            }
        }
        if video_samples == 0 {
            return Err("The requested interval contains no video samples".into());
        }
        let execution_receipt = encoder
            .as_ref()
            .map(super::reencode::PictureEncoder::receipt);
        let clip_dur_ms = cut_end_ms.saturating_sub(cut_start_ms).max(1);
        for sub in sub_handlers.values() {
            if !sub.wrote_any {
                // Write a single valid empty clear sample so the preserved subtitle
                // track remains structurally valid in MP4 even on clips with no cues.
                writer.write_subtitle_sample(sub.mp4_index, 0, clip_dur_ms, &[0x00, 0x00])?;
            }
        }

        writer.finish()?;
        let cover_written = track_tags
            .cover
            .as_ref()
            .is_some_and(|cover| !cover.data.is_empty());
        let bytes_written = super::output_size(target)?;
        Ok(CutOutcome {
            path: target.to_path_buf(),
            start_ms: cut_start_ms,
            end_ms: cut_end_ms,
            bytes: bytes_written,
            video_samples,
            audio_tracks: audio_handlers.len(),
            subtitle_tracks: sub_handlers.len(),
            container: Container::Mp4,
            cover_written,
            notes,
            execution_receipt,
        })
    })();
    if let Some(reason) = hw_fallback {
        return Err(EncodeStepError::HwFallback(reason));
    }
    res.map_err(EncodeStepError::Fatal)
}

/// Build Matroska cover-art attachments when the caller requested a cover.
pub(crate) fn matroska_cover_attachments(track_tags: &TrackTags) -> Vec<MkvAttachment> {
    let Some(cover) = track_tags.cover.as_ref() else {
        return Vec::new();
    };
    if cover.data.is_empty() {
        return Vec::new();
    }
    let mime = if cover.mime.trim().is_empty() {
        "image/jpeg"
    } else {
        cover.mime.trim()
    };
    let file_name = if mime.eq_ignore_ascii_case("image/png") {
        "cover.png"
    } else {
        "cover.jpg"
    };
    vec![MkvAttachment {
        file_name: file_name.to_owned(),
        mime_type: mime.to_owned(),
        description: Some("Cover".to_owned()),
        data: cover.data.clone(),
    }]
}

/// The tags a Matroska file carries.
pub(crate) fn matroska_tags(
    media_tags: &MediaTags,
    track_tags: &TrackTags,
) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    let mut push = |name: &str, value: Option<&str>| {
        if let Some(value) = value.map(str::trim).filter(|value| !value.is_empty()) {
            tags.push((name.to_owned(), value.to_owned()));
        }
    };
    push("TITLE", Some(media_tags.title.as_str()));
    push("ARTIST", track_tags.artist.as_deref());
    push("ALBUM", track_tags.album.as_deref());
    push("GENRE", track_tags.genre.as_deref());
    if let Some(year) = track_tags.year {
        push("DATE_CREATED", Some(&format!("{year:04}")));
    }
    push("LYRICS", track_tags.lyrics.as_deref());
    push("COMMENT", track_tags.comment.as_deref());
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_moment_of_every_sample_is_measured() {
        let times = sample_times_ms(1000, &[1000, 1000, 1000, 1000], 1000);
        assert_eq!(times, vec![0, 1000, 2000, 3000]);
    }

    #[test]
    fn a_clip_begins_at_the_last_key_frame_before_the_boundary() {
        let times: Vec<u64> = (0..10).map(|index| index * 1000).collect();
        let (first, last, start) = video_range(&[1, 6], &times, 7000, 9000);
        assert_eq!(first, 5);
        assert_eq!(start, 5000);
        assert_eq!(last, 9);
    }

    #[test]
    fn an_all_sync_track_can_start_on_any_picture() {
        let times: Vec<u64> = (0..10).map(|index| index * 1000).collect();
        let (first, _, _) = video_range(&[], &times, 7000, 9000);
        assert_eq!(first, 7);
    }

    #[test]
    fn the_sound_of_a_clip_begins_at_the_moment_the_picture_begins() {
        let times: Vec<u64> = (0..10).map(|index| index * 1000).collect();
        let (first, last, start) = audio_range(&times, 5000, 8000);
        assert_eq!(first, 5);
        assert_eq!(start, 5000);
        assert_eq!(last, 8);
    }

    #[test]
    fn a_container_is_read_from_its_name() {
        assert_eq!(Container::from_name("MP4"), Some(Container::Mp4));
        assert_eq!(Container::from_name("mkv"), Some(Container::Mkv));
        assert_eq!(Container::from_name("wav"), None);
        assert_eq!(Container::Mp4.extension(), "mp4");
    }
}
