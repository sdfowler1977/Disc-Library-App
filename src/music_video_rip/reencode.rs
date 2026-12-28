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
use crate::media_pipeline::aac::AacPcmStream;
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
        return cut::cut_mkv(
            source,
            target,
            start_ms,
            end_ms,
            container,
            Some(video_bitrate_kbps),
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
    writer.set_yolo(policy.mode.is_yolo())?;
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
        // Direct YUV encoding emits one frame in display order. Only the
        // encoder's reorder queue supplies meaningful composition offsets.
        writer.write_video_sample(&frame.avcc_sample, frame.keyframe)?;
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
        let mut stream = AacPcmStream::new(sound);
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)?;
            aac_dec.decode_frame(&sample_buf, &mut pcm_batch)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = stream.push_f32(&pcm_batch);
                for frame in &frames {
                    let duration = frame.samples_per_channel;
                    writer.write_audio_sample_with_duration(index, &frame.data, duration.max(1))?;
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    let subtitle_tracks = cut::copy_mp4_subtitles(&mut writer, &mut file, &tracks, video, start_ms, end_ms)?;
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
        subtitle_tracks,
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
        audio_tracks_info.push((track, num, AacPcmStream::new(enc)));
    }

    let mut subtitles = Vec::new();
    for (idx, track) in tracks.iter().enumerate().filter(|(_, t)| t.is_subtitle()) {
        subtitles.push((idx, cut::add_subtitle_spec(&mut specs, track)?));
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
    for (track, track_num, mut sound) in audio_tracks_info {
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
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)?;
            aac_dec.decode_frame(&sample_buf, &mut pcm_batch)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = sound.push_f32(&pcm_batch);
                for frame in &frames {
                    writer.write_block(track_num, frame.pts_us / 1000, true, &frame.data)?;
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    cut::mux_samples(&mut file, &mut writer, &tracks, &subtitles, first..last, start_ms, end_ms)?;
    writer.finish_with_chapters(Some(end_ms.saturating_sub(start_ms)), &chapters)?;
    let bytes_written = super::output_size(target)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks: subtitles.len(),
        container: Container::Mkv,
        cover_written,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
    })
}

/// Decoder state is kept per track. Both container writers share the same
/// frame clock and decode preroll, even when audio or subtitle tracks differ.
pub(super) struct PictureEncoder {
    decoder: BaselineH264Decoder,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    nal_len_size: usize,
    _lease: super::BudgetLease,
}

impl PictureEncoder {
    pub(super) fn new(video: &mkv::MkvDemuxTrack, bitrate: u32, policy: &BudgetPolicy) -> R<Self> {
        if video.codec_id != "V_MPEG4/ISO/AVC" || video.codec_private.is_empty() {
            return Err(format!("Cannot re-encode Matroska video codec {:?}", video.codec_id));
        }
        let frames = u64::from(video.width.max(16)) * u64::from(video.height.max(16));
        let lease = super::acquire_budget(policy, "reencode_mkv", frames.saturating_mul(6))?;
        let mut avcc = video.codec_private.clone();
        let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
            let n = usize::from((avcc[4] & 3) + 1);
            avcc[4] |= 3;
            n
        } else { 4 };
        let fps = if video.default_duration_ns > 0 {
            ((1_000_000_000 + video.default_duration_ns / 2) / video.default_duration_ns).max(1) as u32
        } else { 24 };
        Ok(Self {
            decoder: BaselineH264Decoder::from_avcc(&avcc)?,
            encoder: RealH264Encoder::with_config(H264EncoderConfig::new(
                video.width as usize, video.height as usize, fps, bitrate,
            )),
            topology: ComputeTopology::discover(super::active_memory_policy(), false),
            nal_len_size,
            _lease: lease,
        })
    }

    pub(super) fn config(&self) -> Vec<u8> {
        self.encoder.avcc_record()
    }

    pub(super) fn picture(
        &mut self, raw: &[u8], pts: u64, start: u64, end: u64, first: bool,
    ) -> R<Option<crate::media_pipeline::h264::CompressedFrame>> {
        if pts >= end { return Ok(None); }
        let sample = mkv::normalize_video_nal_lengths(raw, self.nal_len_size);
        let picture = self.decoder.decode_avcc_sample(&sample)?;
        if pts < start { return Ok(None); }
        let (frame, _) = self.encoder.try_encode_yuv420p(
            &self.topology, &picture.y, &picture.u, &picture.v,
            (pts - start).saturating_mul(1000), first,
        )?;
        Ok(Some(frame))
    }
}

/// One bounded audio buffer per AAC track, with an independent sample clock.
pub(super) struct SoundEncoder {
    decoder: AacLcStreamDecoder,
    encoder: AacPcmStream,
    samples: Vec<f32>,
    channels: usize,
    first_ms: Option<u64>,
    _lease: super::BudgetLease,
}

impl SoundEncoder {
    pub(super) fn new(track: &mkv::MkvDemuxTrack, bitrate: u32, policy: &BudgetPolicy) -> R<Self> {
        let (rate, channels) = if track.codec_private.is_empty() {
            (track.sample_rate, track.channels)
        } else {
            aac_lc::validate_aac_lc_config(&track.codec_private)?
        };
        let lease = super::acquire_budget(policy, "reencode_audio", u64::from(channels) * 16 * 1024 * 8)?;
        Ok(Self {
            decoder: AacLcStreamDecoder::new(usize::from(channels), rate)?,
            encoder: AacPcmStream::new(crate::media_pipeline::aac::AacEncoder::new(rate, channels, bitrate)),
            channels: usize::from(channels), samples: Vec::new(),
            first_ms: None, _lease: lease,
        })
    }

    pub(super) fn config(&self) -> Vec<u8> {
        self.encoder.audio_specific_config().to_vec()
    }

    pub(super) fn push(&mut self, out: &mut mkv::MkvWriter, number: u64, pts: u64, raw: &[u8]) -> R<()> {
        self.first_ms.get_or_insert(pts);
        self.decoder.decode_frame(raw, &mut self.samples)?;
        if self.samples.len() >= self.channels * 16 * 1024 {
            self.flush(out, number)?;
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, out: &mut mkv::MkvWriter, number: u64) -> R<()> {
        if self.samples.is_empty() { return Ok(()); }
        let base = self.first_ms.unwrap_or_default();
        for frame in self.encoder.push_f32(&self.samples) {
            out.write_block(number, base + frame.pts_us / 1000, true, &frame.data)?;
        }
        self.samples.clear();
        Ok(())
    }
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
