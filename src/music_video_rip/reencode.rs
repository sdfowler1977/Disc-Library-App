//! Writing a clip again from what the recording held.
//!
//! A copy can only begin where the recording can be entered without decoding
//! what came before, so a copy of a clip begins at a key frame and the
//! boundary the caller asked for moves to the key frame before it. When the
//! clip must begin at the exact moment that was asked for, the recording is
//! decoded and written again with the product's own encoders: the pictures
//! are read and coded afresh, and the sound is read and coded afresh.
//!
//! Nothing outside the product is used. The pictures are read by the
//! product's own decoder and coded by the product's own encoder, and the
//! sound is read by the product's own decoder and coded by the product's own
//! encoder.

use std::fs::File;
use std::path::Path;

use crate::audio_track_splitter::tags::TrackTags;
use super::R;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{self, Mp4Track};
use crate::media_pipeline::types::{MarkerSpan, MediaTags, MemoryPolicy};

use super::cut::{Container, CutOutcome};
use super::cut;

/// Write one clip out of an ISO base media recording by coding it again.
pub fn cut_mp4_reencoded(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
) -> R<CutOutcome> {
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The recording carries no picture")?;
    let times = cut::sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, _) = cut::video_range(&video.sync_samples, &times, start_ms, end_ms);

    let chapters = cut::clip_chapters(source, start_ms, end_ms)?;
    let fps = cut::picture_rate(video);
    let mut writer = mp4::Mp4Writer::create_exclusive(
        target,
        video.width,
        video.height,
        fps,
        media_tags,
        &chapters,
    )?;
    writer.set_picture_rate(video.timescale, video.sample_delta)?;

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let config = H264EncoderConfig::new(
        video.width.max(2) as usize,
        video.height.max(2) as usize,
        fps,
        video_bitrate_kbps,
    );
    let mut encoder = RealH264Encoder::with_config(config);
    writer.set_video_config(encoder.avcc_record());

    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)
        .map_err(|e| format!("The picture of the recording cannot be read: {e}"))?;
    let mut file = File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;

    let mut video_samples = 0usize;
    for index in first..last {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let picture = decoder
            .decode_avcc_sample(&sample)
            .map_err(|e| format!("The picture at {index} cannot be read: {e}"))?;
        let pts_us = times
            .get(index)
            .copied()
            .unwrap_or(0)
            .saturating_sub(start_ms)
            * 1000;
        let (frame, _receipt) = encoder
            .try_encode_yuv420p(
                &topology,
                &picture.y,
                &picture.u,
                &picture.v,
                pts_us,
                video_samples == 0,
            )
            .map_err(|e| format!("The picture at {index} cannot be coded: {e}"))?;
        writer.write_video_sample_at(
            &frame.avcc_sample,
            frame.keyframe,
            frame.composition_offset_frames,
        )?;
        video_samples += 1;
    }

    let mut audio_tracks = 0usize;
    for track in tracks.iter().filter(|track| track.is_audio()) {
        let track_times =
            cut::sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, _) =
            cut::audio_range(&track_times, start_ms, end_ms);
        let mut units = Vec::with_capacity(audio_last - audio_first);
        for index in audio_first..audio_last {
            units.push(mp4::read_sample(&mut file, track, index)?);
        }
        if units.is_empty() {
            continue;
        }
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let pcm = if track.codec == "mp4a" {
            crate::media_pipeline::aac_lc::decode_audio_with_rate(&units, channels, rate)?
        } else {
            return Err(format!(
                "The sound of the recording is in {} and cannot be coded again",
                track.codec
            ));
        };
        let sound = crate::media_pipeline::aac::AacEncoder::new(rate, track.channels.max(1), audio_bitrate_kbps);
        let frames = sound.encode_pcm_f32(&pcm, 0);
        let index = writer.add_audio(mp4::AudioTrackSpec::aac(
            if track.name.trim().is_empty() {
                "Audio".to_owned()
            } else {
                track.name.clone()
            },
            track.language,
            rate,
            track.channels.max(1),
            sound.audio_specific_config(),
        ));
        for frame in &frames {
            let duration = ((u64::from(frame.samples_per_channel) * 1000) / u64::from(rate)) as u32;
            writer.write_audio_sample_with_duration(index, &frame.data, duration.max(1))?;
        }
        audio_tracks += 1;
    }

    writer.finish()?;
    cut::apply_mp4_tags(target, track_tags)?;

    let bytes_written = std::fs::metadata(target).map(|meta| meta.len()).unwrap_or(0);
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks: 0,
        container: Container::Mp4,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
    })
}

/// The chapters of the recording that fall inside the clip, for callers that
/// build the clip themselves.
pub fn chapters_of(source: &Path, start_ms: u64, end_ms: u64) -> R<Vec<MarkerSpan>> {
    cut::clip_chapters(source, start_ms, end_ms)
}

/// The sound track of a recording, for callers that read the recording.
pub fn sound_tracks(tracks: &[Mp4Track]) -> Vec<&Mp4Track> {
    tracks.iter().filter(|track| track.is_audio()).collect()
}
