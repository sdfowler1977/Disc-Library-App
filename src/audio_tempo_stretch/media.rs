//! Audio and picture clocks for tempo changes. Compressed pictures are
//! remuxed in decode order. Rounding absolute boundaries avoids frame drift.
use super::{check_cancel, R};
use crate::audio_io::{self, CompressedVideo, DecodedVideo, MediaProgram};
use crate::audio_mastering::{channel_mask, decode_wave_precise, Soundtrack};
use crate::conversion_resources;
use crate::media_pipeline::{
    color,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mkv::{self, MkvPacket, MkvTimeline, MkvTrackKind, MkvTrackSpec},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::{MediaTags, MemoryPolicy},
};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub(super) struct Program {
    pub media: MediaProgram,
    pub defaults: Vec<bool>,
    iso: Vec<Mp4Track>,
    matroska: Option<mkv::MkvStreamIndex>,
}

fn scale(ticks: u64, tempo: f64) -> R<u64> {
    let value = (ticks as f64 / tempo).round();
    if !value.is_finite() || value >= u64::MAX as f64 {
        return Err("Tempo exceeds the media clock range".into());
    }
    Ok(value as u64)
}

impl Program {
    pub fn read(source: &Path) -> R<Self> {
        let mut head = [0; 12];
        File::open(source)
            .and_then(|mut file| file.read_exact(&mut head))
            .map_err(|e| format!("Cannot read {}: {e}", source.display()))?;
        if &head[8..] == b"WAVE" && matches!(&head[..4], b"RIFF" | b"RF64") {
            let sound = decode_wave_precise(&conversion_resources::read(source)?)?;
            return Ok(Self {
                media: MediaProgram::audio_only(vec![sound]),
                defaults: vec![true],
                iso: vec![],
                matroska: None,
            });
        }
        if !matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
        ) {
            let matroska = head[..4] == [0x1A, 0x45, 0xDF, 0xA3];
            let (media, defaults) = if matroska {
                audio_io::read_matroska_program(source, false, true)?
            } else {
                audio_io::read_media_container_order(source)?
            };
            let index = matroska.then(|| mkv::index_mkv_media(source)).transpose()?;
            if let Some(info) = &index {
                if info.tracks.iter().filter(|t| t.track_type == 1).count()
                    != usize::from(media.has_video())
                {
                    return Err("Cannot preserve all Matroska picture tracks".into());
                }
            }
            return Ok(Self {
                media,
                defaults,
                iso: vec![],
                matroska: index,
            });
        }
        let iso = mp4::read_tracks(source)?;
        let (mut media, defaults) = audio_io::read_iso_program(source, &iso, false, true)?;
        if iso.iter().filter(|t| t.is_video()).count() != usize::from(media.has_video()) {
            return Err("Cannot preserve all picture tracks in this movie".into());
        }
        // Decoder priming and edit-list trims precede the playback
        // timeline. Remove those samples before detecting any attacks.
        for (tr, spec) in media
            .audio
            .iter_mut()
            .zip(iso.iter().filter(|t| t.is_audio()))
        {
            if spec.timescale == 0 {
                return Err("Invalid audio clock".into());
            }
            let frame = |ticks: u64| {
                ((ticks as f64 * f64::from(tr.sample_rate) / f64::from(spec.timescale)).round()
                    as usize)
                    .min(tr.frames())
            };
            let start = frame(spec.media_start) * tr.channels;
            let end = frame(spec.duration_ticks) * tr.channels;
            if end <= start {
                return Err("Audio track has no playable samples".into());
            }
            tr.samples.truncate(end);
            tr.samples.drain(..start);
            if let Some(exact) = &mut tr.source_f64_samples {
                exact.truncate(end);
                exact.drain(..start);
            }
        }
        Ok(Self {
            media,
            defaults,
            iso,
            matroska: None,
        })
    }

    pub fn write(
        &mut self,
        source: &Path,
        path: &Path,
        format: AudioFormat,
        bitrate: u32,
        tempo: f64,
        video_tempo: f64,
        cancel: Option<&AtomicBool>,
    ) -> R<Value> {
        let has_video = self.media.has_video()
            && format.supports_video()
            && !path
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("mka"));
        if !has_video {
            self.media.video_compressed = None;
            self.media.video_decoded = None;
        }
        if let Some(decoded) = self.media.video_decoded.take() {
            self.media.video_compressed = Some(encode_picture(decoded, cancel)?);
        }
        let mut video = Value::Null;
        let mut offsets = Vec::new();
        let mut lead_ms = 0;
        if let Some(v) = self.media.video_compressed.as_mut() {
            if format == AudioFormat::Mkv && v.mkv_codec_id.is_empty() {
                return Err("Choose MOV to preserve this picture format".into());
            }
            let original = self.iso.iter().find(|t| t.is_video());
            if let Some(spec) = original.filter(|t| t.edit_delay_ticks != 0) {
                lead_ms = scale(spec.start_delay_ms, video_tempo)?;
            } else if let Some(stamps) = &mut v.pts_ms {
                // Split off the empty edit before calculating signed offsets.
                let first = stamps.iter().copied().min().unwrap_or(0);
                lead_ms = scale(first, video_tempo)?;
                for stamp in stamps {
                    *stamp -= first;
                }
            }
            offsets = picture_clock(v, original, video_tempo, format == AudioFormat::Mkv)?;
            if let Some(stamps) = &mut v.pts_ms {
                for stamp in stamps {
                    *stamp = stamp
                        .checked_add(lead_ms)
                        .ok_or("Video timestamp overflow")?;
                }
            }
            let ticks: u64 = v.durations.iter().map(|&x| u64::from(x)).sum();
            video = json!({
                "frames":v.samples.len(), "width":v.width, "height":v.height,
                "timescale":v.timescale, "duration_ticks":ticks, "start_delay_ms":lead_ms,
                "duration_seconds":ticks as f64 / f64::from(v.timescale),
            });
        }
        check_cancel(cancel)?;
        match format {
            AudioFormat::Wav => {
                if self.media.audio.len() != 1 {
                    return Err("Choose a multitrack container to preserve every soundtrack".into());
                }
                write_wave(path, &self.media.audio[0], cancel)?;
            }
            AudioFormat::Mp4
            | AudioFormat::Mov
            | AudioFormat::M4a
            | AudioFormat::Alac
            | AudioFormat::Mkv => {
                let clock = if has_video { video_tempo } else { tempo };
                let timing = self.timeline(source, format, tempo, clock, cancel)?;
                if format == AudioFormat::Mkv {
                    audio_io::write_matroska(
                        path,
                        self.media.video_compressed.as_ref(),
                        &self.media.audio,
                        Some(&self.defaults),
                        Some(&timing),
                    )?;
                } else {
                    self.write_movie(
                        source, path, format, bitrate, &timing, lead_ms, &offsets, cancel,
                    )?;
                }
            }
            _ => {
                audio_io::write_media_preserving_order(
                    path,
                    &self.media,
                    &self.defaults,
                    None,
                    bitrate,
                )?;
                return Ok(video);
            }
        }
        check_cancel(cancel)?;
        audio_io::verify_output_file(path, format, has_video, self.media.audio.len())?;
        Ok(video)
    }

    // A track delay belongs to the presentation clock, outside the samples
    // passed to the stretcher. Chapters and captions follow the picture.
    fn timeline(
        &self,
        source: &Path,
        format: AudioFormat,
        tempo: f64,
        clock: f64,
        cancel: Option<&AtomicBool>,
    ) -> R<MkvTimeline> {
        let mut timing = MkvTimeline::default();
        let mkv_output = format == AudioFormat::Mkv;
        let picture = self.media.has_video();
        if let Some(index) = &self.matroska {
            timing.chapters = index.chapters.clone();
            for track in &index.tracks {
                let mut blocks = index
                    .blocks
                    .iter()
                    .filter(|b| b.track_number == track.track_number);
                if track.track_type == 1 {
                    timing.color_nclx = track.color_nclx;
                } else if track.track_type == 2 {
                    let first = blocks.next().ok_or("Missing Matroska audio packets")?;
                    timing.audio_lead_ms.push(scale(first.pts_ms, tempo)?);
                } else if track.track_type == 17 && picture {
                    if !mkv_output && track.codec_id != "S_TEXT/UTF8" {
                        return Err("Choose MKV to retain this subtitle format".into());
                    }
                    let mut file = File::open(source).map_err(|e| e.to_string())?;
                    let mut packets = Vec::new();
                    let mut cues = blocks.peekable();
                    while let Some(block) = cues.next() {
                        check_cancel(cancel)?;
                        let mut data = Vec::new();
                        mkv::read_mkv_block_span(&mut file, block, &mut data)?;
                        let start = scale(block.pts_ms, clock)?;
                        let end = match block.duration_ms {
                            Some(n) => block.pts_ms.saturating_add(n),
                            None => cues.peek().map_or(index.duration_ms, |b| b.pts_ms),
                        };
                        if !mkv_output {
                            let len = u16::try_from(data.len())
                                .map_err(|_| "Caption exceeds timed text size")?;
                            data.splice(0..0, len.to_be_bytes());
                        }
                        packets.push(MkvPacket {
                            timestamp_ms: start,
                            duration_ms: scale(end, clock)?.saturating_sub(start).max(1),
                            keyframe: block.keyframe,
                            data,
                        });
                    }
                    timing.subtitles.push((
                        MkvTrackSpec {
                            track_number: track.track_number,
                            codec_id: track.codec_id.clone(),
                            codec_private: track.codec_private.clone(),
                            language: track.language,
                            name: track.name.clone(),
                            default_track: track.default_track,
                            kind: MkvTrackKind::Subtitle,
                        },
                        packets,
                    ));
                }
            }
        } else if !self.iso.is_empty() {
            timing.chapters = mp4::read_chapters(source)?;
            for track in &self.iso {
                if track.is_audio() {
                    timing
                        .audio_lead_ms
                        .push(scale(track.start_delay_ms, tempo)?);
                } else if track.is_video() {
                    timing.color_nclx = track.color_nclx;
                } else if picture && track.codec == "tx3g" {
                    let mut file = File::open(source).map_err(|e| e.to_string())?;
                    let mut ticks = 0u64;
                    let ms = |n: u64| scale(n, f64::from(track.timescale) * clock / 1000.0);
                    let lead = scale(track.start_delay_ms, clock)?;
                    let mut packets = Vec::new();
                    for (i, &duration) in track.sample_durations.iter().enumerate() {
                        check_cancel(cancel)?;
                        let start = ms(ticks)?;
                        ticks += u64::from(duration);
                        let mut data = mp4::read_sample(&mut file, track, i)?;
                        if data.is_empty() {
                            continue;
                        }
                        if mkv_output {
                            let prefix = data.get(..2).ok_or("Incomplete timed text")?;
                            let length = usize::from(u16::from_be_bytes([prefix[0], prefix[1]]));
                            if length == 0 {
                                continue;
                            }
                            data = data
                                .get(2..2 + length)
                                .ok_or("Truncated timed text")?
                                .to_vec();
                            std::str::from_utf8(&data)
                                .map_err(|_| "Choose MOV to retain this text encoding")?;
                        }
                        packets.push(MkvPacket {
                            timestamp_ms: lead
                                .checked_add(start)
                                .ok_or("Caption timestamp overflow")?,
                            duration_ms: ms(ticks)? - start,
                            keyframe: true,
                            data,
                        });
                    }
                    timing.subtitles.push((
                        MkvTrackSpec {
                            track_number: 0,
                            codec_id: "S_TEXT/UTF8".into(),
                            codec_private: Vec::new(),
                            language: track.language,
                            name: track.name.clone(),
                            default_track: track.enabled,
                            kind: MkvTrackKind::Subtitle,
                        },
                        packets,
                    ));
                }
            }
        }
        for chapter in &mut timing.chapters {
            chapter.start_ms = scale(chapter.start_ms, clock)?;
            chapter.end_ms = scale(chapter.end_ms, clock)?;
        }
        Ok(timing)
    }

    fn write_movie(
        &self,
        source: &Path,
        path: &Path,
        format: AudioFormat,
        bitrate: u32,
        timing: &MkvTimeline,
        lead_ms: u64,
        offsets: &[i32],
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        let video = self.media.video_compressed.as_ref();
        let (width, height) = video.map_or((0, 0), |v| (v.width, v.height));
        let mut tags = MediaTags::default();
        if !self.iso.is_empty() {
            let metadata = mp4::read_mp4_metadata(source)?;
            tags.title = metadata.title.unwrap_or_default();
            tags.genre = metadata.genre;
            tags.year = metadata.year.and_then(|y| u32::try_from(y).ok());
        }
        let mut writer =
            Mp4Writer::create_exclusive(path, width, height, 1, &tags, &timing.chapters)?;
        writer.set_yolo(crate::memory_budget::effective_config().mode.is_yolo())?;
        writer.set_independent_timing()?;
        writer.set_brand(match format {
            AudioFormat::Mov => Mp4Brand::QuickTime,
            AudioFormat::Mp4 => Mp4Brand::Isom,
            _ => Mp4Brand::M4a,
        });
        if let Some(v) = video {
            if v.sample_fourcc == [0; 4] {
                return Err("Choose MKV to preserve this picture codec".into());
            }
            if let Some(spec) = self.iso.iter().find(|t| t.is_video()) {
                writer.set_hdr_boxes(spec.hdr_boxes.clone());
                writer.copy_picture_layout(source)?;
            }
            if let Some((p, t, m, full)) = timing.color_nclx {
                writer.set_color_info(p, t, m, full);
            }
            writer.set_video_delay_ms(lead_ms)?;
            writer.set_picture_rate(v.timescale, v.durations[0])?;
            writer.set_video_codec(v.sample_fourcc, v.config_fourcc, v.config_record.clone());
            for (i, data) in v.samples.iter().enumerate() {
                check_cancel(cancel)?;
                writer.write_video_sample_at(data, v.keyframes[i], offsets[i])?;
            }
            writer.set_video_durations(&v.durations)?;
            for (sub, packets) in &timing.subtitles {
                let id = writer.add_text_subtitle(SubtitleTrackSpec {
                    name: sub.name.clone(),
                    language_iso639_2: sub.language,
                    width,
                    height,
                    palette_yuv: [0; 64],
                    enabled: sub.default_track,
                });
                for packet in packets {
                    check_cancel(cancel)?;
                    writer.write_subtitle_sample(
                        id,
                        packet.timestamp_ms,
                        packet.duration_ms,
                        &packet.data,
                    )?;
                }
            }
        }
        if format == AudioFormat::Mov {
            for (track, &default) in self.media.audio.iter().zip(&self.defaults) {
                let depth = if track.source_f64_samples.is_some() {
                    PcmDepth::Float64
                } else {
                    PcmDepth::Float32
                };
                let index = writer.add_audio(AudioTrackSpec::pcm(
                    &track.name,
                    track.language,
                    track.sample_rate,
                    u16::try_from(track.channels).map_err(|_| "Too many audio channels")?,
                    depth,
                ));
                writer.set_audio_default(index, default);
                if let Some(samples) = &track.source_f64_samples {
                    writer.write_pcm_samples_f64(index, samples)?;
                } else {
                    writer.write_pcm_samples(index, &track.samples)?;
                }
            }
        } else {
            // Lossless packets have an exact short final frame. A requested
            // bitrate selects AAC for compatible playback containers.
            audio_io::write_iso_audio(
                &mut writer,
                &self.media.audio,
                Some(&self.defaults),
                bitrate == 0,
                bitrate,
                true,
            )?;
        }
        for (i, &delay) in timing.audio_lead_ms.iter().enumerate() {
            writer.set_audio_lead_ms(i, delay);
        }
        check_cancel(cancel)?;
        writer.finish()
    }
}

// Legacy readers supply only decoded pictures. Keep the original rational
// clock (including 1001 rates) and encode the converted planes losslessly.
fn encode_picture(vid: DecodedVideo, cancel: Option<&AtomicBool>) -> R<CompressedVideo> {
    let (num, den) = vid.fps;
    if num == 0 || den == 0 {
        return Err("Invalid source picture rate".into());
    }
    let mut config = H264EncoderConfig::new(vid.width, vid.height, num.div_ceil(den), 0);
    config.set_frame_rate(num, den);
    config.rate_control = RateControlMode::Lossless;
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut samples = Vec::with_capacity(vid.frames.len());
    let mut keyframes = Vec::with_capacity(vid.frames.len());
    for (i, rgb) in vid.frames.into_iter().enumerate() {
        check_cancel(cancel)?;
        let (y, u, v) = color::rgb24_to_yuv420p(&rgb, vid.width, vid.height)?;
        let pts = u64::try_from(i as u128 * 1_000_000 * u128::from(den) / u128::from(num))
            .map_err(|_| "Picture timestamp overflow")?;
        let (frame, _) = encoder.try_encode_yuv420p(&topology, &y, &u, &v, pts, i == 0)?;
        samples.push(frame.avcc_sample);
        keyframes.push(frame.keyframe);
    }
    Ok(CompressedVideo {
        sample_fourcc: *b"avc1",
        config_fourcc: *b"avcC",
        mkv_codec_id: "V_MPEG4/ISO/AVC".into(),
        config_record: encoder.avcc_record(),
        width: vid.width as u32,
        height: vid.height as u32,
        timescale: num,
        fps: vid.fps,
        durations: vec![den; samples.len()],
        composition_offsets: vec![0; samples.len()],
        samples,
        keyframes,
        pts_ms: None,
    })
}

fn picture_clock(
    v: &mut CompressedVideo,
    original: Option<&Mp4Track>,
    tempo: f64,
    matroska: bool,
) -> R<Vec<i32>> {
    if v.timescale == 0
        || v.samples.is_empty()
        || v.samples.len() != v.durations.len()
        || v.samples.len() != v.keyframes.len()
    {
        return Err("Missing picture samples or clock".into());
    }
    let old = v.timescale;
    // Changing the timescale alone preserves every interval exactly when
    // the new clock is integral. Otherwise round cumulative endpoints.
    let scaled = f64::from(old) * tempo;
    let clock = if matroska {
        1000
    } else if scaled.fract() == 0.0 && scaled <= f64::from(u32::MAX) {
        scaled as u32
    } else {
        old.max(1_000_000)
    };
    let ratio = scaled / f64::from(clock);
    let mut src = 0u64;
    let mut dst = 0u64;
    let mut offsets = Vec::with_capacity(v.samples.len());
    let mut timestamps = Vec::with_capacity(v.samples.len());
    for (i, duration) in v.durations.iter_mut().enumerate() {
        let pts = if let Some(spec) = original {
            let offset = spec.composition_offsets.get(i).copied().unwrap_or_default();
            src as f64 + offset as f64 - spec.media_start as f64
        } else if let Some(stamps) = &v.pts_ms {
            stamps[i] as f64 * f64::from(old) / 1000.0
        } else {
            src as f64
        };
        let stamp = (pts / ratio).round();
        let offset = stamp - dst as f64;
        if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&offset) {
            return Err("Picture presentation offset exceeds the container clock".into());
        }
        offsets.push(offset as i32);
        timestamps.push(stamp.max(0.0) as u64);
        src += u64::from(*duration);
        let end = scale(src, ratio)?;
        *duration = u32::try_from(end - dst)
            .ok()
            .filter(|n| *n > 0)
            .ok_or("Picture interval is not representable at this tempo")?;
        dst = end;
    }
    v.timescale = clock;
    if matroska {
        v.pts_ms = Some(timestamps);
        let fps = v.samples.len() as f64 * f64::from(clock) / dst as f64;
        v.fps = ((fps * 1_000_000.0).round() as u32, 1_000_000);
    }
    Ok(offsets)
}

// Preserve extended speaker assignments and all source precision, including
// float headroom. Use RF64 for a data chunk larger than a RIFF file.
fn write_wave(path: &Path, track: &Soundtrack, cancel: Option<&AtomicBool>) -> R<()> {
    let wide = track.source_f64_samples.is_some();
    let bits = if wide { 64u16 } else { 32 };
    let channels = u16::try_from(track.channels).map_err(|_| "WAVE channel count overflow")?;
    let align = channels
        .checked_mul(bits / 8)
        .ok_or("WAVE block alignment overflow")?;
    let rate = track.sample_rate;
    let byte_rate = rate
        .checked_mul(u32::from(align))
        .ok_or("WAVE byte rate overflow")?;
    let data = track.frames() as u64 * u64::from(align);
    let extended = channels > 2 || track.channel_mask.is_some();
    let fmt = if extended { 40u32 } else { 16 };
    let riff = 20 + u64::from(fmt) + data;
    let mut header = Vec::new();
    let size = if riff > u64::from(u32::MAX) {
        header.extend_from_slice(b"RF64\xff\xff\xff\xffWAVEds64");
        header.extend_from_slice(&28u32.to_le_bytes());
        header.extend_from_slice(&(riff + 36).to_le_bytes());
        header.extend_from_slice(&data.to_le_bytes());
        header.extend_from_slice(&(track.frames() as u64).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        u32::MAX
    } else {
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&(riff as u32).to_le_bytes());
        header.extend_from_slice(b"WAVE");
        data as u32
    };
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&fmt.to_le_bytes());
    header.extend_from_slice(&(if extended { 0xfffeu16 } else { 3 }).to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&align.to_le_bytes());
    header.extend_from_slice(&bits.to_le_bytes());
    if extended {
        header.extend_from_slice(&22u16.to_le_bytes());
        header.extend_from_slice(&bits.to_le_bytes());
        header.extend_from_slice(
            &track
                .channel_mask
                .unwrap_or_else(|| channel_mask(track.channels))
                .to_le_bytes(),
        );
        header.extend_from_slice(&[3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    }
    header.extend_from_slice(b"data");
    header.extend_from_slice(&size.to_le_bytes());
    let mut writer = BufWriter::new(File::create_new(path).map_err(|e| e.to_string())?);
    conversion_resources::write(&mut writer, &header)?;
    let block = writer.capacity() / usize::from(bits / 8);
    let mut bytes = Vec::with_capacity(writer.capacity());
    for (index, chunk) in track.samples.chunks(block).enumerate() {
        check_cancel(cancel)?;
        bytes.clear();
        if let Some(exact) = &track.source_f64_samples {
            for sample in &exact[index * block..index * block + chunk.len()] {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        } else {
            for sample in chunk {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        conversion_resources::write(&mut writer, &bytes)?;
    }
    writer.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::h264::BaselineH264Decoder;

    #[test]
    fn decoded_picture_rate_keeps_the_fraction_and_absolute_rounding() {
        let input = DecodedVideo {
            width: 32,
            height: 24,
            fps: (30000, 1001),
            frames: (0..9).map(|i| vec![i * 18; 32 * 24 * 3]).collect(),
        };
        let mut video = encode_picture(input, None).unwrap();
        assert_eq!(video.timescale, 30000);
        assert_eq!(video.durations, vec![1001; 9]);
        let mut decoder = BaselineH264Decoder::from_avcc(&video.config_record).unwrap();
        for packet in &video.samples {
            decoder.decode_avcc_sample(packet).unwrap();
        }
        let ratio = 1.234567;
        let offsets = picture_clock(&mut video, None, ratio, false).unwrap();
        assert_eq!(offsets, vec![0; 9]);
        let mut ticks = 0u64;
        for (i, d) in video.durations.iter().enumerate() {
            ticks += u64::from(*d);
            let expected =
                ((i + 1) as f64 * 1001.0 * f64::from(video.timescale) / (30000.0 * ratio)).round();
            assert_eq!(ticks, expected as u64);
        }
    }
}
