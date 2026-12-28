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

use super::cut::{self, Container, CutOutcome};
use super::R;
use crate::audio_track_splitter::stream::InputFormat;
use crate::audio_track_splitter::tags::TrackTags;
use crate::media_pipeline::aac_lc::{self, AacLcStreamDecoder};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mkv;
use crate::media_pipeline::mp4::{self, Mp4Track};
use crate::media_pipeline::profile::Colour;
use crate::media_pipeline::types::{MarkerSpan, MediaTags};
use crate::memory_budget::BudgetPolicy;

/// Write one clip out of an ISO base media recording by coding it again.
#[allow(clippy::too_many_arguments)]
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
    let policy = crate::memory_budget::shared_system_policy();
    cut_mp4_reencoded_with_options(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        false,
        &policy,
    )
}

/// Write one re-encoded clip from an MP4 or Matroska recording into MP4 or
/// Matroska under the active R16 resource policy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_reencoded_with_options(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    if matches!(super::detect_file_format(source), Some(InputFormat::Mkv)) {
        return cut_mkv_reencoded(
            source,
            target,
            start_ms,
            end_ms,
            container,
            video_bitrate_kbps,
            audio_bitrate_kbps,
            media_tags,
            track_tags,
            overwrite,
            policy,
        );
    }
    if container == Container::Mkv {
        return cut_mp4_reencoded_to_mkv(
            source,
            target,
            start_ms,
            end_ms,
            video_bitrate_kbps,
            audio_bitrate_kbps,
            media_tags,
            track_tags,
            policy,
        );
    }
    cut_mp4_reencoded_with_options(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        overwrite,
        policy,
    )
}

/// Write one re-encoded clip under the active R16 resource policy with
/// streaming video and audio decoding/encoding and single-pass MP4 tagging.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_mp4_reencoded_with_options(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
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
    let times = cut::sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, _) = cut::video_range(&video.sync_samples, &times, start_ms, end_ms);

    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    let ilst_body = if track_tags.is_empty() {
        Vec::new()
    } else {
        crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags)
    };
    let work_bytes = frame_bytes
        .saturating_mul(4)
        .saturating_add(ilst_body.len() as u64)
        .saturating_add(256 * 1024);
    let _lease = super::acquire_budget(policy, "reencode_mp4", work_bytes)?;

    let chapters = cut::clip_chapters(source, start_ms, end_ms)?;
    let fps = cut::picture_rate(video);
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
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }

    let topology = ComputeTopology::discover(super::active_memory_policy(), false);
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
    let mut sample_buf = Vec::new();

    let mut video_samples = 0usize;
    for index in first..last {
        mp4::read_sample_into(&mut file, video, index, &mut sample_buf)?;
        let picture = decoder
            .decode_avcc_sample(&sample_buf)
            .map_err(|e| format!("The picture at {index} cannot be read: {e}"))?;
        // Decode from the preceding sync sample only to warm the decoder.
        if times[index] < start_ms {
            continue;
        }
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

    if video_samples == 0 {
        return Err("The requested interval contains no video samples".into());
    }
    writer.set_video_durations(&video.sample_durations[last - video_samples..last])?;

    let mut audio_tracks = 0usize;
    for track in tracks.iter().filter(|track| track.is_audio()) {
        let track_times =
            cut::sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, _) = cut::audio_range(&track_times, start_ms, end_ms);
        if audio_last <= audio_first {
            continue;
        }
        if track.codec != "mp4a" {
            return Err(format!(
                "The sound of the recording is in {} and cannot be coded again",
                track.codec
            ));
        }
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let mut aac_dec = AacLcStreamDecoder::new(channels, rate)?;
        let sound =
            crate::media_pipeline::aac::AacEncoder::new(rate, track.channels.max(1), audio_bitrate_kbps);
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
        // Stream-decode and re-encode audio in small bounded chunks (16 AAC
        // frames ≈ 16,384 samples/ch) so the whole clip's PCM is never held.
        let mut pcm_batch = Vec::with_capacity(16 * 1024 * channels);
        let mut pts_us = 0u64;
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)?;
            aac_dec.decode_frame(&sample_buf, &mut pcm_batch)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = sound.encode_pcm_f32(&pcm_batch, pts_us);
                for frame in &frames {
                    let duration = frame.samples_per_channel;
                    writer.write_audio_sample_with_duration(index, &frame.data, duration.max(1))?;
                    pts_us = pts_us.saturating_add(
                        u64::from(frame.samples_per_channel) * 1_000_000 / u64::from(rate),
                    );
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    writer.finish()?;
    let cover_written = track_tags
        .cover
        .as_ref()
        .is_some_and(|cover| !cover.data.is_empty());
    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks: 0,
        container: Container::Mp4,
        cover_written,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
    })
}

/// Re-encode one clip from an MP4 source directly into Matroska with tags and
/// cover art attachment.
#[allow(clippy::too_many_arguments)]
fn cut_mp4_reencoded_to_mkv(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    let tracks = super::mp4_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The recording carries no picture")?;
    let times = cut::sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, _) = cut::video_range(&video.sync_samples, &times, start_ms, end_ms);
    let chapters = cut::clip_chapters(source, start_ms, end_ms)?;
    let fps = cut::picture_rate(video);
    let default_duration_ns = if video.timescale > 0 && video.sample_delta > 0 {
        (1_000_000_000u64 * u64::from(video.sample_delta)) / u64::from(video.timescale)
    } else {
        1_000_000_000 / u64::from(fps.max(1))
    };

    let attachments = cut::matroska_cover_attachments(track_tags);
    let cover_written = !attachments.is_empty();
    let att_bytes: u64 = attachments.iter().map(|a| a.data.len() as u64).sum();
    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    let _lease = super::acquire_budget(
        policy,
        "reencode_mp4_to_mkv",
        frame_bytes
            .saturating_mul(4)
            .saturating_add(att_bytes.saturating_mul(4))
            .saturating_add(mkv::WRITER_BUFFER_BYTES),
    )?;

    let topology = ComputeTopology::discover(super::active_memory_policy(), false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        video.width.max(2) as usize,
        video.height.max(2) as usize,
        fps,
        video_bitrate_kbps,
    ));
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)
        .map_err(|e| format!("The picture of the recording cannot be read: {e}"))?;

    let mut specs = vec![mkv::MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: encoder.avcc_record(),
        language: *b"und",
        name: "Video".into(),
        default_track: true,
        kind: mkv::MkvTrackKind::Video {
            width: video.width,
            height: video.height,
            default_duration_ns,
            colour: Colour {
                space: Some("bt709".into()),
                ..Colour::default()
            },
            bits_per_channel: 8,
        },
    }];
    let mut audio_tracks_info = Vec::new();
    for track in tracks.iter().filter(|t| t.is_audio()) {
        if track.codec != "mp4a" {
            return Err(format!(
                "The sound of the recording is in {} and cannot be coded again",
                track.codec
            ));
        }
        let rate = track.sample_rate.max(1);
        let ch = track.channels.max(1);
        let enc = crate::media_pipeline::aac::AacEncoder::new(rate, ch, audio_bitrate_kbps);
        let num = (specs.len() + 1) as u64;
        specs.push(mkv::MkvTrackSpec {
            track_number: num,
            codec_id: "A_AAC".into(),
            codec_private: enc.audio_specific_config().to_vec(),
            language: track.language,
            name: if track.name.trim().is_empty() {
                "Audio".into()
            } else {
                track.name.clone()
            },
            default_track: num == 2,
            kind: mkv::MkvTrackKind::Audio {
                sample_rate: rate,
                channels: ch,
            },
        });
        audio_tracks_info.push((track, num, enc));
    }

    let tags = cut::matroska_tags(media_tags, track_tags);
    let mut writer = mkv::MkvWriter::create_with_tags_and_attachments(
        target,
        &media_tags.title,
        &specs,
        &tags,
        &attachments,
    )?;
    let mut file = File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let mut sample_buf = Vec::new();
    let mut video_samples = 0usize;
    for index in first..last {
        mp4::read_sample_into(&mut file, video, index, &mut sample_buf)?;
        let picture = decoder
            .decode_avcc_sample(&sample_buf)
            .map_err(|e| format!("The picture at {index} cannot be read: {e}"))?;
        // Decode from the preceding sync sample only to warm the decoder.
        if times[index] < start_ms {
            continue;
        }
        let pts_ms = times
            .get(index)
            .copied()
            .unwrap_or(0)
            .saturating_sub(start_ms);
        let (frame, _receipt) = encoder
            .try_encode_yuv420p(
                &topology,
                &picture.y,
                &picture.u,
                &picture.v,
                pts_ms * 1000,
                video_samples == 0,
            )
            .map_err(|e| format!("The picture at {index} cannot be coded: {e}"))?;
        writer.write_block(1, pts_ms, frame.keyframe, &frame.avcc_sample)?;
        video_samples += 1;
    }

    if video_samples == 0 {
        return Err("The requested interval contains no video samples".into());
    }
    let mut audio_tracks = 0usize;
    for (track, track_num, sound) in &audio_tracks_info {
        let track_times =
            cut::sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, _) = cut::audio_range(&track_times, start_ms, end_ms);
        if audio_last <= audio_first {
            continue;
        }
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let mut aac_dec = AacLcStreamDecoder::new(channels, rate)?;
        let mut pcm_batch = Vec::with_capacity(16 * 1024 * channels);
        let mut pts_us = 0u64;
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)?;
            aac_dec.decode_frame(&sample_buf, &mut pcm_batch)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = sound.encode_pcm_f32(&pcm_batch, pts_us);
                for frame in &frames {
                    writer.write_block(*track_num, pts_us / 1000, true, &frame.data)?;
                    pts_us = pts_us.saturating_add(
                        u64::from(frame.samples_per_channel) * 1_000_000 / u64::from(rate),
                    );
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    writer.finish_with_chapters(Some(end_ms.saturating_sub(start_ms)), &chapters)?;
    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks: 0,
        container: Container::Mkv,
        cover_written,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
    })
}

/// Re-encode one clip from a Matroska source into either MP4 or Matroska.
#[allow(clippy::too_many_arguments)]
fn cut_mkv_reencoded(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
) -> R<CutOutcome> {
    let meta = mkv::read_mkv_metadata(source)?;
    let Some(video) = meta.tracks.iter().find(|t| t.track_type == 1).cloned() else {
        return Err("The recording carries no picture".into());
    };
    if video.codec_id != "V_MPEG4/ISO/AVC" || video.codec_private.is_empty() {
        return Err(format!(
            "Re-encoding Matroska video codec {:?} is not supported",
            video.codec_id
        ));
    }
    let fps = if video.default_duration_ns > 0 {
        ((1_000_000_000u64 + video.default_duration_ns / 2) / video.default_duration_ns)
            .max(1) as u32
    } else {
        24
    };
    let mut avcc = video.codec_private.clone();
    let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
        let nls = usize::from((avcc[4] & 0x03) + 1);
        avcc[4] |= 0x03;
        nls
    } else {
        4
    };
    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    let _lease = super::acquire_budget(
        policy,
        "reencode_mkv",
        frame_bytes.saturating_mul(4).saturating_add(if container == Container::Mkv {
            mkv::WRITER_BUFFER_BYTES
        } else {
            256 * 1024
        }),
    )?;

    let topology = ComputeTopology::discover(super::active_memory_policy(), false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        video.width.max(2) as usize,
        video.height.max(2) as usize,
        fps,
        video_bitrate_kbps,
    ));
    let mut decoder = BaselineH264Decoder::from_avcc(&avcc)
        .map_err(|e| format!("The picture of the recording cannot be read: {e}"))?;

    let audio_track = meta.tracks.iter().find(|t| t.track_type == 2).cloned();
    let audio_setup = if let Some(ref tr) = audio_track {
        if tr.codec_id == "A_AAC" {
            let (rate, ch) = if !tr.codec_private.is_empty() {
                aac_lc::validate_aac_lc_config(&tr.codec_private)
                    .unwrap_or((tr.sample_rate.max(1), tr.channels.max(1)))
            } else {
                (tr.sample_rate.max(1), tr.channels.max(1))
            };
            let dec = AacLcStreamDecoder::new(usize::from(ch.max(1)), rate)?;
            let enc = crate::media_pipeline::aac::AacEncoder::new(rate, ch.max(1), audio_bitrate_kbps);
            Some((tr.track_number, tr.language, tr.name.clone(), rate, ch.max(1), dec, enc))
        } else {
            None
        }
    } else {
        None
    };

    let chapters: Vec<MarkerSpan> = meta
        .chapters
        .iter()
        .filter(|c| c.end_ms > start_ms && c.start_ms < end_ms)
        .map(|c| MarkerSpan {
            start_ms: c.start_ms.saturating_sub(start_ms),
            end_ms: c
                .end_ms
                .saturating_sub(start_ms)
                .min(end_ms.saturating_sub(start_ms)),
            kind: c.kind,
            label: c.label.clone(),
        })
        .collect();

    let mut mp4_writer = if container == Container::Mp4 {
        let mut w = if overwrite {
            mp4::Mp4Writer::create(target, video.width.max(16), video.height.max(16), fps, media_tags, &chapters)?
        } else {
            mp4::Mp4Writer::create_exclusive(target, video.width.max(16), video.height.max(16), fps, media_tags, &chapters)?
        };
        if let Ok(delta) = u32::try_from(video.default_duration_ns) {
            if delta > 0 {
                w.set_picture_rate(1_000_000_000, delta)?;
            }
        }
        w.set_video_config(encoder.avcc_record());
        if !track_tags.is_empty() {
            w.set_custom_ilst_body(crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags));
        }
        let a_idx = audio_setup.as_ref().map(|(_, lang, name, rate, ch, _, enc)| {
            w.add_audio(mp4::AudioTrackSpec::aac(
                if name.trim().is_empty() { "Audio".into() } else { name.clone() },
                *lang,
                *rate,
                *ch,
                enc.audio_specific_config(),
            ))
        });
        Some((w, a_idx))
    } else {
        None
    };

    let (mut mkv_writer, cover_written) = if container == Container::Mkv {
        let mut specs = vec![mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: encoder.avcc_record(),
            language: video.language,
            name: if video.name.trim().is_empty() { "Video".into() } else { video.name.clone() },
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: video.width,
                height: video.height,
                default_duration_ns: video.default_duration_ns,
                colour: Colour {
                    space: Some("bt709".into()),
                    ..Colour::default()
                },
                bits_per_channel: 8,
            },
        }];
        if let Some((_, lang, name, rate, ch, _, enc)) = audio_setup.as_ref() {
            specs.push(mkv::MkvTrackSpec {
                track_number: 2,
                codec_id: "A_AAC".into(),
                codec_private: enc.audio_specific_config().to_vec(),
                language: *lang,
                name: if name.trim().is_empty() { "Audio".into() } else { name.clone() },
                default_track: true,
                kind: mkv::MkvTrackKind::Audio {
                    sample_rate: *rate,
                    channels: *ch,
                },
            });
        }
        let tags = cut::matroska_tags(media_tags, track_tags);
        let attachments = cut::matroska_cover_attachments(track_tags);
        let cw = !attachments.is_empty();
        let w = mkv::MkvWriter::create_with_tags_and_attachments(
            target,
            &media_tags.title,
            &specs,
            &tags,
            &attachments,
        )?;
        (Some(w), cw)
    } else {
        (
            None,
            track_tags
                .cover
                .as_ref()
                .is_some_and(|cover| !cover.data.is_empty()),
        )
    };

    let mut video_samples = 0usize;
    let mut audio_setup = audio_setup;
    let mut pcm_batch: Vec<f32> = Vec::new();
    let mut audio_pts_us = 0u64;
    let mut wrote_audio = false;
    mkv::stream_mkv_blocks(source, |_meta, blk| {
        if blk.track_number == video.track_number {
            for raw in &blk.frames {
                let norm = mkv::normalize_video_nal_lengths(raw, nal_len_size);
                let picture = decoder
                    .decode_avcc_sample(&norm)
                    .map_err(|e| format!("The picture cannot be read: {e}"))?;
                if blk.pts_ms >= start_ms && blk.pts_ms < end_ms {
                    let rel_ms = blk.pts_ms.saturating_sub(start_ms);
                    let (frame, _receipt) = encoder
                        .try_encode_yuv420p(
                            &topology,
                            &picture.y,
                            &picture.u,
                            &picture.v,
                            rel_ms * 1000,
                            video_samples == 0,
                        )
                        .map_err(|e| format!("The picture cannot be coded: {e}"))?;
                    if let Some((ref mut w, _)) = mp4_writer {
                        w.write_video_sample_at(
                            &frame.avcc_sample,
                            frame.keyframe,
                            frame.composition_offset_frames,
                        )?;
                    } else if let Some(ref mut w) = mkv_writer {
                        w.write_block(1, rel_ms, frame.keyframe, &frame.avcc_sample)?;
                    }
                    video_samples += 1;
                }
            }
        } else if let Some((a_num, _, _, rate, ch, ref mut dec, ref enc)) = audio_setup {
            if blk.track_number == a_num && blk.pts_ms >= start_ms && blk.pts_ms < end_ms {
                let channels = usize::from(ch);
                for raw in &blk.frames {
                    dec.decode_frame(raw, &mut pcm_batch)?;
                    if pcm_batch.len() >= 16 * 1024 * channels {
                        let frames = enc.encode_pcm_f32(&pcm_batch, audio_pts_us);
                        for frame in &frames {
                            let duration = frame.samples_per_channel;
                            if let Some((ref mut w, Some(idx))) = mp4_writer {
                                w.write_audio_sample_with_duration(idx, &frame.data, duration.max(1))?;
                            } else if let Some(ref mut w) = mkv_writer {
                                w.write_block(2, audio_pts_us / 1000, true, &frame.data)?;
                            }
                            audio_pts_us = audio_pts_us.saturating_add(
                                u64::from(frame.samples_per_channel) * 1_000_000 / u64::from(rate),
                            );
                            wrote_audio = true;
                        }
                        pcm_batch.clear();
                    }
                }
            }
        }
        Ok(true)
    })?;

    if !pcm_batch.is_empty() {
        if let Some((_, _, _, rate, _, _, ref enc)) = audio_setup {
            let frames = enc.encode_pcm_f32(&pcm_batch, audio_pts_us);
            for frame in &frames {
                let duration = frame.samples_per_channel;
                if let Some((ref mut w, Some(idx))) = mp4_writer {
                    w.write_audio_sample_with_duration(idx, &frame.data, duration.max(1))?;
                } else if let Some(ref mut w) = mkv_writer {
                    w.write_block(2, audio_pts_us / 1000, true, &frame.data)?;
                }
                audio_pts_us = audio_pts_us.saturating_add(
                    u64::from(frame.samples_per_channel) * 1_000_000 / u64::from(rate),
                );
                wrote_audio = true;
            }
        }
    }

    if video_samples == 0 {
        return Err("The requested interval contains no video samples".into());
    }
    if let Some((w, _)) = mp4_writer {
        w.finish()?;
    } else if let Some(w) = mkv_writer {
        w.finish_with_chapters(Some(end_ms.saturating_sub(start_ms)), &chapters)?;
    }

    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks: usize::from(wrote_audio),
        subtitle_tracks: 0,
        container,
        cover_written,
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
