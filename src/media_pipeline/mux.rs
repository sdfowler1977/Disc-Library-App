//! Container muxing of a delivery file.
//!
//! The picture track of an encoded title is joined with its sound tracks and
//! its chapters into one file. Every sample is copied as it stands, so the
//! picture keeps the pictures the encoder made and the sound keeps the sound
//! the disc held. The file is written with playback-only metadata, so it
//! carries no trace of the tools that made it.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use std::path::Path;

use super::ac3;
pub use super::mp4::SubtitleFormat;
use super::mp4::{self, AudioTrackSpec, Mp4Writer, SubtitleTrackSpec};
use super::types::{MarkerSpan, MediaTags};

type R<T> = Result<T, String>;

/// One timed DVD VobSub (`mp4s`) subtitle cue.
#[derive(Debug, Clone)]
pub struct SubtitleSample {
    pub pts_ms: u64,
    pub duration_ms: u64,
    pub data: Vec<u8>,
}

/// One selectable DVD VobSub (`subp` / `mp4s`) subtitle track to mux into MP4.
#[derive(Debug, Clone)]
pub struct SubtitleTrack {
    pub name: String,
    pub language: [u8; 3],
    pub width: u32,
    pub height: u32,
    pub palette_yuv: [u8; 64],
    pub enabled: bool,
    /// The kind of subtitle the track holds: a picture track or a timed-text
    /// track.
    pub format: SubtitleFormat,
    pub samples: Vec<SubtitleSample>,
}

/// One sound track to place in the delivery file.
pub struct AudioTrack<'a> {
    /// The name a player shows.
    pub name: &'a str,
    /// The language of the track, as three lowercase letters.
    pub language: [u8; 3],
    /// The file holding the track. An AC-3 elementary stream is placed in the
    /// file unchanged.
    pub path: &'a Path,
}

/// What to mux and where.
pub struct MuxRequest<'a> {
    /// The encoded file holding the picture track.
    pub video: &'a Path,
    /// The sound tracks to place beside it.
    pub audio: Vec<AudioTrack<'a>>,
    /// Optional selectable DVD VobSub (`mp4s`) subtitle tracks to place beside it.
    pub subtitles: Vec<SubtitleTrack>,
    /// The chapters to place in it.
    pub chapters: Vec<MarkerSpan>,
    /// The playback-only tags to place in it.
    pub tags: MediaTags,
    /// The file to write.
    pub output: &'a Path,
    /// The sound that comes with the encoded file is held back by this many
    /// milliseconds, so a picture that starts without sound stays with the
    /// picture it belongs to.
    pub audio_lead_ms: u64,
    /// The name the sound track of the encoded file is given.
    pub audio_name: &'a str,
    /// The language the sound track of the encoded file is given.
    pub audio_language: [u8; 3],
    /// The places where the picture clock and the field clock of the title
    /// meet, as the number of the picture and the time it ends at in
    /// microseconds.
    ///
    /// A title whose clock changes while it runs is written with the times
    /// the disc was recorded at, so it plays at the right speed. The list is
    /// empty for a title whose clock never changes.
    pub timing: Vec<(u64, u64)>,
    /// Whether the sound already inside the file is left out.
    ///
    /// A repair gives a finished film a new soundtrack, so the sound that is
    /// already there is replaced by the tracks in `audio` instead of being
    /// kept beside them.
    pub replace_sound: bool,
}

/// The time each picture of a title ends at, in microseconds.
///
/// The anchors are the places where the picture clock and the field clock
/// meet. Between two anchors the time runs evenly, which is the way the
/// disc was recorded.
fn picture_times(timing: &[(u64, u64)], count: usize) -> Vec<u64> {
    (0..=count as u64).map(|index| picture_time(timing, index)).collect()
}

/// The time one picture of a title ends at, in microseconds.
fn picture_time(timing: &[(u64, u64)], index: u64) -> u64 {
    let Some((first, rest)) = timing.split_first() else {
        return 0;
    };
    if index <= first.0 {
        return first.1;
    }
    let mut previous = *first;
    for &next in rest {
        if index <= next.0 {
            let span = next.0 - previous.0;
            if span == 0 {
                return next.1;
            }
            return previous.1 + next.1.saturating_sub(previous.1) * (index - previous.0) / span;
        }
        previous = next;
    }
    previous.1
}

/// The time each picture lasts, in the units of the media clock.
///
/// The list holds one time for every picture of the title.
fn picture_durations(timing: &[(u64, u64)], count: usize, timescale: u32) -> R<Vec<u32>> {
    if timing.is_empty() {
        return Ok(Vec::new());
    }
    let times = picture_times(timing, count);
    let mut out = Vec::with_capacity(count);
    // Round the time at each picture boundary, then take the difference. A
    // per-frame floor would lose most of a tick on every picture and make a
    // feature end seconds before the disc clock says it does.
    let boundary = |time: u64| -> u128 {
        (u128::from(time) * u128::from(timescale) + 500_000) / 1_000_000
    };
    let mut previous = boundary(times[0]);
    for &time in &times[1..] {
        let tick = boundary(time).max(previous + 1);
        let span = (tick - previous).min(u128::from(u32::MAX));
        out.push(span as u32);
        previous += span;
    }
    Ok(out)
}

/// Whether a file holds a sound track of its own.
///
/// The tracks are read from the sample table of the file, so nothing is
/// decoded to answer the question.
pub fn carries_sound(path: &Path) -> bool {
    mp4::read_tracks(path)
        .map(|tracks| tracks.iter().any(|track| track.is_audio()))
        .unwrap_or(false)
}

/// Join a picture track, its sound tracks and its chapters into one file.
///
/// The picture track is copied as it stands and every sound track is carried
/// across unchanged, so nothing is decoded and no generation of loss is
/// added. The finished file is checked against the playback-only metadata
/// rule before it is accepted.
pub fn mux_delivery(request: &MuxRequest) -> R<String> {
    let tracks = mp4::read_tracks(request.video)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The encoded file has no picture track")?;
    if video.codec != "avc1" {
        return Err("The encoded file does not hold H.264 video".into());
    }
    if !request.replace_sound {
        for track in tracks.iter().filter(|t| t.is_audio()) {
            if track.codec == "mp4a" {
                super::aac_lc::validate_aac_lc_config(track.aac_config())?;
            }
        }
    }
    let fps = if video.sample_delta == 0 {
        25
    } else {
        (video.timescale / video.sample_delta.max(1)).max(1)
    };
    let tags = super::metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        video.width,
        video.height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_video_config(video.avcc_record.clone());
    if video.timescale != 0 && video.sample_delta != 0 {
        writer.set_picture_rate(video.timescale, video.sample_delta)?;
    }

    // A sound track already inside the encoded file keeps its place at the
    // front, so a stereo track stays the track a player picks first. A file
    // that is given a new soundtrack keeps no sound of its own.
    let mut sound_tracks = Vec::new();
    if !request.replace_sound {
        for track in tracks.iter().filter(|t| t.is_audio()) {
            let spec = if track.is_ac3 {
                AudioTrackSpec::ac3(
                    request.audio_name,
                    request.audio_language,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                )
            } else {
                AudioTrackSpec::aac(
                    request.audio_name,
                    request.audio_language,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    track.audio_specific_config,
                )
            };
            sound_tracks.push((writer.add_audio(spec), track.clone()));
        }
    }

    let mut file = std::fs::File::open(request.video)
        .map_err(|e| format!("Cannot read the encoded file: {e}"))?;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let keyframe = video.sync_samples.is_empty()
            || video.sync_samples.contains(&((index + 1) as u32));
        writer.write_video_sample_at(&sample, keyframe, video.composition_offset_frames(index))?;
    }
    // Preserve exact per-frame durations from mixed-cadence encodes (e.g.
    // 120,000 Hz 29.97i + 23.976p NTSC discs) when no timing override is
    // supplied, or when the encoded file already carries exact 120 kHz
    // per-GOP durations agreeing with the requested timing clock.
    let source_has_vfr = video.sample_durations.len() == video.sizes.len()
        && video.sample_durations.iter().any(|&d| d != video.sample_delta);
    let preserve_exact_120k = source_has_vfr
        && video.timescale == 120_000
        && request.timing.last().is_some_and(|&(_, end_us)| {
            let total_ticks: u128 = video.sample_durations.iter().map(|&d| u128::from(d)).sum();
            let total_us = ((total_ticks * 1_000_000 + 60_000) / 120_000) as u64;
            total_us.abs_diff(end_us) <= 50_000
        });
    if preserve_exact_120k || (request.timing.is_empty() && source_has_vfr) {
        writer.set_video_durations(&video.sample_durations)?;
    } else {
        let durations = picture_durations(&request.timing, video.sizes.len(), video.timescale)?;
        if !durations.is_empty() {
            writer.set_video_durations(&durations)?;
        }
    }
    for (track_index, track) in &sound_tracks {
        let samples_per_frame = if track.is_ac3 {
            1536
        } else {
            track.sample_delta.max(1)
        };
        for index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, index)?;
            writer.set_audio_frame_samples(*track_index, samples_per_frame);
            writer.write_audio_sample(*track_index, &sample)?;
        }
        writer.set_audio_lead_ms(*track_index, request.audio_lead_ms);
    }

    let mut placed = 0usize;
    for track in &request.audio {
        let data = std::fs::read(track.path)
            .map_err(|e| format!("Cannot read the sound track: {e}"))?;
        let split = ac3::split_syncframes(&data);
        if split.frames.is_empty() {
            return Err("The sound track holds no AC-3 frames".into());
        }
        let info = ac3::parse_frame_header(&split.frames[0])
            .ok_or("The sound track holds no AC-3 frames")?;
        let index = writer.add_audio(AudioTrackSpec::ac3(
            track.name,
            track.language,
            info.sample_rate.max(1),
            info.channels.max(1),
        ));
        for frame in &split.frames {
            writer.set_audio_frame_samples(index, 1536);
            writer.write_audio_sample(index, frame)?;
        }
        writer.set_audio_lead_ms(index, request.audio_lead_ms);
        placed += 1;
    }

    for sub in &request.subtitles {
        if sub.samples.is_empty() {
            continue;
        }
        let spec = SubtitleTrackSpec {
            name: sub.name.clone(),
            language_iso639_2: sub.language,
            width: sub.width,
            height: sub.height,
            palette_yuv: sub.palette_yuv,
            enabled: sub.enabled,
        };
        let sub_idx = match sub.format {
            SubtitleFormat::Tx3g => writer.add_text_subtitle(spec),
            SubtitleFormat::VobSub => writer.add_subtitle(spec),
        };
        for cue in &sub.samples {
            writer.write_subtitle_sample(sub_idx, cue.pts_ms, cue.duration_ms, &cue.data)?;
        }
    }

    writer.finish()?;
    Ok(format!(
        "{} × {}   ·   {} picture track, {} sound tracks   ·   in process",
        video.width,
        video.height,
        video.sizes.len(),
        sound_tracks.len() + placed
    ))
}

/// Join the parts of one film into a single file.
///
/// The picture track and the sound track of every part are copied across as
/// they stand, so nothing is re-encoded and the joins carry no generation
/// loss. The parts must hold the same picture size and the same codecs.
pub fn concat(parts: &[&Path], output: &Path, tags: &MediaTags) -> R<String> {
    concat_with_subtitles(parts, &[], output, tags)
}

pub fn concat_with_subtitles(
    parts: &[&Path],
    subtitles: &[SubtitleTrack],
    output: &Path,
    tags: &MediaTags,
) -> R<String> {
    concat_with_tracks(parts, "Stereo", *b"eng", &[], subtitles, output, tags)
}

/// Join the parts of one film into a single file, carrying primary audio
/// metadata, optional alternate AC-3 soundtracks, and selectable subtitle tracks.
pub fn concat_with_tracks(
    parts: &[&Path],
    primary_audio_label: &str,
    primary_audio_lang: [u8; 3],
    extra_audio: &[AudioTrack<'_>],
    subtitles: &[SubtitleTrack],
    output: &Path,
    tags: &MediaTags,
) -> R<String> {
    if parts.is_empty() {
        return Err("There are no parts to join".into());
    }
    let mut part_tracks_list: Vec<Vec<mp4::Mp4Track>> = Vec::with_capacity(parts.len());
    for part in parts {
        part_tracks_list.push(mp4::read_tracks(part)?);
    }
    let tracks = &part_tracks_list[0];
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The part has no picture track")?;
    if video.codec != "avc1" {
        return Err("The part does not hold H.264 video".into());
    }
    let sound = tracks.iter().find(|t| t.is_audio());
    if let Some(track) = sound {
        if track.codec == "mp4a" {
            super::aac_lc::validate_aac_lc_config(track.aac_config())?;
        }
    }
    let fps = if video.sample_delta == 0 {
        25
    } else {
        ((video.timescale + video.sample_delta / 2) / video.sample_delta.max(1)).max(1)
    };
    // Detect whether all parts share a single uniform (timescale, sample_delta)
    // or if any part uses mixed-cadence / distinct timescales (e.g. joining a
    // 23.976p section with a mixed 29.97i + 23.976p section).
    let mut all_uniform_same = true;
    let mut all_divide_120k = true;
    for pt in &part_tracks_list {
        let pv = pt
            .iter()
            .find(|t| t.is_video())
            .ok_or("A part has no picture track")?;
        if pv.timescale == 0 || 120_000 % pv.timescale != 0 {
            all_divide_120k = false;
        }
        let part_is_vfr = !pv.sample_durations.is_empty()
            && pv.sample_durations.iter().any(|&d| d != video.sample_delta);
        if pv.timescale != video.timescale || pv.sample_delta != video.sample_delta || part_is_vfr {
            all_uniform_same = false;
        }
    }
    let out_timescale = if all_uniform_same {
        video.timescale
    } else if all_divide_120k {
        120_000u32
    } else {
        90_000u32
    };
    let out_nominal_delta = if all_uniform_same {
        video.sample_delta
    } else if video.timescale > 0 && video.sample_delta > 0 {
        ((u64::from(video.sample_delta) * u64::from(out_timescale) + u64::from(video.timescale) / 2)
            / u64::from(video.timescale))
        .max(1) as u32
    } else {
        (out_timescale / fps.max(1)).max(1)
    };
    let mut writer = Mp4Writer::create(
        output,
        video.width,
        video.height,
        fps,
        &super::metadata::playback_tags(tags),
        &[],
    )?;
    if out_timescale > 0 && out_nominal_delta > 0 {
        writer.set_picture_rate(out_timescale, out_nominal_delta)?;
    }
    writer.set_video_config(video.avcc_record.clone());
    let sound_index = match sound {
        Some(track) => {
            let spec = if track.is_ac3 {
                AudioTrackSpec::ac3(
                    primary_audio_label,
                    primary_audio_lang,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                )
            } else {
                AudioTrackSpec::aac(
                    primary_audio_label,
                    primary_audio_lang,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    track.audio_specific_config,
                )
            };
            Some(writer.add_audio(spec))
        }
        None => None,
    };
    let mut pictures = 0usize;
    let mut sounds = 0usize;
    let mut combined_video_durations: Vec<u32> = Vec::new();
    for (part, part_tracks) in parts.iter().zip(part_tracks_list.iter()) {
        let part_video = part_tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("A part has no picture track")?;
        if part_video.width != video.width || part_video.height != video.height {
            return Err("The parts do not share a picture size".into());
        }
        let part_sound = part_tracks.iter().find(|t| t.is_audio());
        let mut file = std::fs::File::open(part)
            .map_err(|e| format!("Cannot read the part: {e}"))?;
        let part_scale = u64::from(part_video.timescale.max(1));
        let mut src_ticks_acc = 0u64;
        let mut dst_ticks_acc = 0u64;
        for index in 0..part_video.sizes.len() {
            let sample = mp4::read_sample(&mut file, part_video, index)?;
            let keyframe = part_video.sync_samples.is_empty()
                || part_video.sync_samples.contains(&((index + 1) as u32));
            writer.write_video_sample(&sample, keyframe)?;
            pictures += 1;
            if !all_uniform_same {
                let d = part_video
                    .sample_durations
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| part_video.sample_delta.max(1));
                if u64::from(out_timescale) % part_scale == 0 {
                    let mul = (u64::from(out_timescale) / part_scale) as u32;
                    combined_video_durations.push(d.saturating_mul(mul).max(1));
                } else {
                    src_ticks_acc += u64::from(d);
                    let target = ((u128::from(src_ticks_acc) * u128::from(out_timescale)
                        + u128::from(part_scale) / 2)
                        / u128::from(part_scale)) as u64;
                    let step = target.saturating_sub(dst_ticks_acc).max(1);
                    dst_ticks_acc += step;
                    combined_video_durations.push(step.min(u64::from(u32::MAX)) as u32);
                }
            }
        }
        if let (Some(index), Some(track)) = (sound_index, part_sound) {
            let samples_per_frame = if track.is_ac3 {
                1536
            } else {
                track.sample_delta.max(1)
            };
            for sample in 0..track.sizes.len() {
                let bytes = mp4::read_sample(&mut file, track, sample)?;
                writer.set_audio_frame_samples(index, samples_per_frame);
                writer.write_audio_sample(index, &bytes)?;
                sounds += 1;
            }
        }
    }
    if !all_uniform_same && !combined_video_durations.is_empty() {
        writer.set_video_durations(&combined_video_durations)?;
    }
    for extra in extra_audio {
        let data = std::fs::read(extra.path)
            .map_err(|e| format!("Cannot read alternate sound track: {e}"))?;
        let split = ac3::split_syncframes(&data);
        if split.frames.is_empty() {
            continue;
        }
        let Some(info) = ac3::parse_frame_header(&split.frames[0]) else {
            continue;
        };
        let index = writer.add_audio(AudioTrackSpec::ac3(
            extra.name,
            extra.language,
            info.sample_rate.max(1),
            info.channels.max(1),
        ));
        for frame in &split.frames {
            writer.set_audio_frame_samples(index, 1536);
            writer.write_audio_sample(index, frame)?;
        }
    }
    for sub in subtitles {
        if sub.samples.is_empty() {
            continue;
        }
        let sub_idx = writer.add_subtitle(SubtitleTrackSpec {
            name: sub.name.clone(),
            language_iso639_2: sub.language,
            width: sub.width,
            height: sub.height,
            palette_yuv: sub.palette_yuv,
            enabled: sub.enabled,
        });
        for cue in &sub.samples {
            writer.write_subtitle_sample(sub_idx, cue.pts_ms, cue.duration_ms, &cue.data)?;
        }
    }
    writer.finish()?;
    Ok(format!(
        "{pictures} pictures  ·   {sounds} sound frames  ·   in process"
    ))
}

