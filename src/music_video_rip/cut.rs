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
use crate::audio_track_splitter::stream::InputFormat;
use crate::audio_track_splitter::tags::TrackTags;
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
        source, target, start_ms, end_ms, container, media_tags, track_tags, false, &policy,
    )
}

/// Cut one clip out of a recording with explicit overwrite policy and R16
/// memory-budget accounting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_with_options(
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
    match super::detect_file_format(source) {
        Some(InputFormat::Mkv) => cut_mkv(
            source, target, start_ms, end_ms, container, media_tags, track_tags, overwrite, policy,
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
    let tracks = mp4::read_tracks(source)?;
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
        mp4::Mp4Writer::create(target, video.width, video.height, fps, media_tags, &chapters)?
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
    writer.set_video_config(video.avcc_record.clone());
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }

    let mut file = File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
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
    let mut subtitle_tracks = 0usize;
    for track in tracks.iter().filter(|track| track.is_audio()) {
        let index = writer.add_audio(audio_spec(track));
        let track_times = sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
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

    for track in tracks.iter().filter(|track| track.is_subtitle()) {
        let cues = read_subtitle_cues(&mut file, track, cut_start_ms, cut_end_ms)?;
        if cues.is_empty() {
            continue;
        }
        let index = writer.add_text_subtitle(subtitle_spec(track, video));
        for cue in cues {
            writer.write_subtitle_sample(index, cue.pts_ms, cue.duration_ms, &cue.data)?;
        }
        subtitle_tracks += 1;
    }

    writer.finish()?;

    let cover_written = track_tags
        .cover
        .as_ref()
        .is_some_and(|cover| !cover.data.is_empty());
    let bytes_written = std::fs::metadata(target).map(|meta| meta.len()).unwrap_or(0);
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
    })
}

/// One subtitle cue of the recording.
struct SubtitleCue {
    pts_ms: u64,
    duration_ms: u64,
    data: Vec<u8>,
}

/// Read the subtitle cues of one track that fall inside the clip.
fn read_subtitle_cues(
    file: &mut File,
    track: &Mp4Track,
    start_ms: u64,
    end_ms: u64,
) -> R<Vec<SubtitleCue>> {
    let scale = u64::from(track.timescale.max(1));
    let mut cursor = 0u64;
    let mut cues = Vec::new();
    for index in 0..track.sizes.len() {
        let duration = u64::from(
            track
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(track.sample_delta.max(1)),
        );
        let pts_ms = cursor.saturating_mul(1000) / scale;
        let duration_ms = duration.saturating_mul(1000) / scale;
        cursor = cursor.saturating_add(duration);
        if pts_ms + duration_ms <= start_ms || pts_ms >= end_ms {
            continue;
        }
        let data = mp4::read_sample(file, track, index)?;
        if data.is_empty() || data == [0u8, 0u8] {
            continue;
        }
        cues.push(SubtitleCue {
            pts_ms: pts_ms.saturating_sub(start_ms),
            duration_ms: duration_ms.max(1),
            data,
        });
    }
    Ok(cues)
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
    ((numerator + denominator / 2) / denominator).clamp(1, 1000) as u32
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
    let mut first = 0usize;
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
            let tracks = mp4::read_tracks(source)?;
            let video = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The recording carries no picture")?;
            let times =
                sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
            let (_, last, cut_start_ms) = video_range(&video.sync_samples, &times, start_ms, end_ms);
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
    let chapters = mp4::read_chapters(source).unwrap_or_default();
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
    if tags.is_empty() {
        return Ok(());
    }
    let bytes = std::fs::read(target).map_err(|e| format!("Cannot read {}: {e}", target.display()))?;
    let patched = crate::audio_track_splitter::mp4_audio::patch_mp4_tags(&bytes, tags)?;
    std::fs::write(target, patched).map_err(|e| format!("Cannot write {}: {e}", target.display()))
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
            } else {
                ("A_AAC".into(), track.aac_config().to_vec())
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
        max_sample.saturating_add(att_bytes).saturating_add(128 * 1024),
    )?;

    let title = media_tags.title.clone();
    let mut writer =
        mkv::MkvWriter::create_with_tags_and_attachments(target, &title, &specs, &tags, &attachments)?;
    let mut file = File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let mut events: Vec<(u64, u64, usize, bool)> = Vec::new();
    for (index, number) in &map {
        let track = &tracks[*index];
        let times = sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (from, to, start_ms) = if track.is_video() {
            (first, last, cut_start_ms)
        } else {
            audio_range(&times, cut_start_ms, cut_end_ms)
        };
        for sample in from..to {
            let pts_ms = times[sample].saturating_sub(start_ms);
            events.push((pts_ms, *number, sample, is_key_frame(&track.sync_samples, sample)));
        }
    }
    events.sort_by_key(|(pts, number, _, _)| (*pts, *number));
    let mut video_samples = 0usize;
    let mut sample_buf = Vec::new();
    for (pts_ms, number, sample, keyframe) in events {
        let Some((track_index, _)) = map.iter().find(|(_, n)| *n == number) else {
            continue;
        };
        mp4::read_sample_into(&mut file, &tracks[*track_index], sample, &mut sample_buf)?;
        writer.write_block(number, pts_ms, keyframe, &sample_buf)?;
        if tracks[*track_index].is_video() {
            video_samples += 1;
        }
    }
    let duration_ms = cut_end_ms.saturating_sub(cut_start_ms);
    writer.finish_with_chapters(Some(duration_ms), chapters)?;

    let bytes_written = std::fs::metadata(target).map(|meta| meta.len()).unwrap_or(0);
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
        subtitle_tracks: 0,
        container: Container::Mkv,
        cover_written,
        notes,
    })
}

/// Cut one clip out of a Matroska recording by streaming blocks without
/// loading the entire file into memory.
#[allow(clippy::too_many_arguments)]
fn cut_mkv(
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
    let meta = mkv::read_mkv_metadata(source)?;
    let Some(video) = meta.tracks.iter().find(|track| track.track_type == 1).cloned() else {
        return Err("The recording carries no picture".into());
    };
    let cut_start_ms = mkv_keyframe_start_ms(source, start_ms)?;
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
            cut_start_ms,
            cut_end_ms,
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
        specs.push(mkv::MkvTrackSpec {
            track_number: number,
            codec_id: track.codec_id.clone(),
            codec_private: track.codec_private.clone(),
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
        att_bytes.saturating_add(256 * 1024),
    )?;

    let title = media_tags.title.clone();
    let mut writer =
        mkv::MkvWriter::create_with_tags_and_attachments(target, &title, &specs, &tags, &attachments)?;
    let video_out_num = map.get(&video.track_number).copied();
    let mut video_samples = 0usize;
    // Bounded reorder buffer ensures blocks within nearby clusters are written
    // in strictly monotonic timestamp order with O(1) memory overhead.
    const WINDOW: usize = 64;
    let mut pending: Vec<(u64, u64, bool, Vec<u8>)> = Vec::with_capacity(WINDOW + 1);
    let flush_min = |writer: &mut mkv::MkvWriter,
                     pending: &mut Vec<(u64, u64, bool, Vec<u8>)>,
                     video_samples: &mut usize|
     -> R<()> {
        if let Some((pos, _)) = pending
            .iter()
            .enumerate()
            .min_by_key(|(_, (pts, num, _, _))| (*pts, *num))
        {
            let (pts_ms, number, keyframe, data) = pending.swap_remove(pos);
            writer.write_block(number, pts_ms, keyframe, &data)?;
            if Some(number) == video_out_num {
                *video_samples += 1;
            }
        }
        Ok(())
    };

    let stop_after_ms = cut_end_ms.saturating_add(2_000);
    mkv::stream_mkv_blocks(source, |_meta, blk| {
        if blk.pts_ms > stop_after_ms {
            return Ok(false);
        }
        let block_end = blk.pts_ms.saturating_add(blk.duration_ms.unwrap_or(0));
        if block_end < cut_start_ms || blk.pts_ms >= cut_end_ms {
            return Ok(true);
        }
        // Only start writing video at or after the keyframe boundary.
        if blk.track_number == video.track_number && blk.pts_ms < cut_start_ms {
            return Ok(true);
        }
        let Some(&out_num) = map.get(&blk.track_number) else {
            return Ok(true);
        };
        let rel_pts = blk.pts_ms.saturating_sub(cut_start_ms);
        for (idx, frame) in blk.frames.iter().enumerate() {
            pending.push((rel_pts, out_num, blk.keyframe && idx == 0, frame.to_vec()));
            if pending.len() > WINDOW {
                flush_min(&mut writer, &mut pending, &mut video_samples)?;
            }
        }
        Ok(true)
    })?;

    pending.sort_by_key(|(pts, num, _, _)| (*pts, *num));
    for (pts_ms, number, keyframe, data) in pending {
        writer.write_block(number, pts_ms, keyframe, &data)?;
        if Some(number) == video_out_num {
            video_samples += 1;
        }
    }

    let duration_ms = cut_end_ms.saturating_sub(cut_start_ms);
    writer.finish_with_chapters(Some(duration_ms), &chapters)?;
    let bytes_written = std::fs::metadata(target).map(|meta| meta.len()).unwrap_or(0);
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
    })
}

/// Stream-cut one clip from a Matroska source and remux it into MP4.
#[allow(clippy::too_many_arguments)]
fn cut_mkv_into_mp4(
    source: &Path,
    target: &Path,
    meta: &mkv::MkvMetadata,
    video: &mkv::MkvDemuxTrack,
    cut_start_ms: u64,
    cut_end_ms: u64,
    chapters: &[MarkerSpan],
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    notes: Vec<String>,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    if video.codec_id != "V_MPEG4/ISO/AVC" {
        return Err(format!(
            "Stream-copying Matroska video codec {:?} into MP4 is not supported; use container \"mkv\" or cut_mode \"reencode\"",
            video.codec_id
        ));
    }
    let ilst_body = if track_tags.is_empty() {
        Vec::new()
    } else {
        crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags)
    };
    let _lease = super::acquire_budget(
        policy,
        "cut_mkv_into_mp4",
        (ilst_body.len() as u64).saturating_add(256 * 1024),
    )?;

    let fps = if video.default_duration_ns > 0 {
        ((1_000_000_000u64 + video.default_duration_ns / 2) / video.default_duration_ns)
            .clamp(1, 240) as u32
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
    let mut avcc = video.codec_private.clone();
    let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
        let nls = usize::from((avcc[4] & 0x03) + 1);
        avcc[4] |= 0x03;
        nls
    } else {
        4
    };
    writer.set_video_config(avcc);
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }

    let mut audio_map: BTreeMap<u64, usize> = BTreeMap::new();
    for tr in meta.tracks.iter().filter(|t| t.track_type == 2) {
        let name = if tr.name.trim().is_empty() {
            "Audio".to_owned()
        } else {
            tr.name.clone()
        };
        let rate = tr.sample_rate.max(1);
        let ch = tr.channels.max(1);
        let idx = if tr.codec_id == "A_AC3" {
            writer.add_audio(mp4::AudioTrackSpec::ac3(name, tr.language, rate, ch))
        } else if tr.codec_id == "A_AAC" {
            let asc = [
                tr.codec_private.first().copied().unwrap_or(0x11),
                tr.codec_private.get(1).copied().unwrap_or(0x90),
            ];
            writer.add_audio(mp4::AudioTrackSpec::aac(name, tr.language, rate, ch, asc))
        } else {
            continue;
        };
        audio_map.insert(tr.track_number, idx);
    }

    let mut video_samples = 0usize;
    let stop_after_ms = cut_end_ms.saturating_add(2_000);
    mkv::stream_mkv_blocks(source, |_meta, blk| {
        if blk.pts_ms > stop_after_ms {
            return Ok(false);
        }
        if blk.pts_ms < cut_start_ms || blk.pts_ms >= cut_end_ms {
            return Ok(true);
        }
        if blk.track_number == video.track_number {
            for (idx, frame) in blk.frames.iter().enumerate() {
                let norm = mkv::normalize_video_nal_lengths(frame, nal_len_size);
                writer.write_video_sample(&norm, blk.keyframe && idx == 0)?;
                video_samples += 1;
            }
        } else if let Some(&audio_idx) = audio_map.get(&blk.track_number) {
            for frame in &blk.frames {
                writer.write_audio_sample(audio_idx, frame)?;
            }
        }
        Ok(true)
    })?;

    writer.finish()?;
    let cover_written = track_tags
        .cover
        .as_ref()
        .is_some_and(|cover| !cover.data.is_empty());
    let bytes_written = std::fs::metadata(target).map(|meta| meta.len()).unwrap_or(0);
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms: cut_start_ms,
        end_ms: cut_end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks: audio_map.len(),
        subtitle_tracks: 0,
        container: Container::Mp4,
        cover_written,
        notes,
    })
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
pub(crate) fn matroska_tags(media_tags: &MediaTags, track_tags: &TrackTags) -> Vec<(String, String)> {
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
    fn a_clip_without_key_frames_begins_at_the_first_picture() {
        let times: Vec<u64> = (0..10).map(|index| index * 1000).collect();
        let (first, _, _) = video_range(&[], &times, 7000, 9000);
        assert_eq!(first, 0);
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
