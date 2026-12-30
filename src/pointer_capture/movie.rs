//! Ordered sample delivery. Replays retain the presentation clock and copy
//! audio access units without decoding or changing their duration.
use super::{pixels, File, Follow, Job, Path, Rect, Value, R};
use crate::footage::PrecisionHeader;
use crate::media_pipeline::{
    h264::{EncoderPreference, H264EncoderConfig, RateControlMode, RealH264Encoder},
    hevc::HevcPrecisionIntraEncoder,
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth, PcmOrder},
    types::MediaTags,
};
use crate::memory_budget::AccountedVec;
use crate::time_remap::{ChromaSubsampling as Chroma, ColorMetadata, YuvPicture};
use serde_json::json;
use std::sync::atomic::Ordering;

enum Codec {
    Avc(Box<RealH264Encoder>),
    Hevc(Box<HevcPrecisionIntraEncoder>),
    Png { alpha: bool },
}

pub(super) struct Movie {
    pub writer: Mp4Writer,
    codec: Codec,
    format: pixels::Format,
    scale: u32,
    factor: u32,
    durations: AccountedVec<u32>,
    frames: u64,
    threads: usize,
    pub sound_tracks: usize,
}

impl Movie {
    pub fn open(
        job: &Job,
        part: &Path,
        file: File,
        source: Option<(&Path, &Mp4Track, &PrecisionHeader)>,
    ) -> R<Self> {
        let s = job.options;
        let (w, h) = s.size();
        let header = source.map(|(_, _, h)| h);
        let color = header.map_or_else(ColorMetadata::bt709, |h| h.color);
        let source_depth = header.map_or(8, |h| h.bit_depth);
        let alpha = header.is_some_and(|h| h.has_alpha);
        let (num, den) = header.map_or((s.fps, 1), |h| h.fps);
        let fps = ((u64::from(num) + u64::from(den) / 2) / u64::from(den)).max(1) as u32;
        let mov = part.extension().is_some_and(|ext| ext == "mov");
        let avc_ok = source_depth == 8 && !alpha && w >= 16 && h >= 16 && w % 2 == 0 && h % 2 == 0;
        let codec = match s.codec.as_str() {
            "auto" if alpha || source_depth > 12 => "png",
            "auto" if avc_ok && header.is_none_or(|v| v.chroma == Chroma::Yuv420) => "h264",
            "auto" => "hevc",
            name => name,
        };
        let mut tags = MediaTags::default();
        let mut chapters = Vec::new();
        if let Some((path, _, _)) = source {
            tags.title = mp4::read_mp4_title(path)?.unwrap_or_default();
            chapters = mp4::read_chapters(path)?;
        }
        let mut writer = Mp4Writer::create_with_file(part, file, w, h, fps, &tags, &chapters)?;
        writer.set_yolo(job.yolo())?;
        let mut scale = desktop_clock(s.fps);
        let mut factor = 1;
        if let Some((_, video, header)) = source {
            let delay = video.start_delay_ms;
            let rate = mp4::delayed_rate(video.timescale, 1, delay)?;
            factor = rate.1;
            scale = rate.0;
            writer.set_picture_rate(video.timescale, 1)?;
            writer.set_video_delay_ms(delay)?;
            if let Some(icc) = &header.icc_profile {
                writer.set_color_icc(icc.clone());
            }
            writer.set_hdr_boxes(video.hdr_boxes.clone());
        } else {
            writer.set_picture_rate(scale, (scale / s.fps).max(1))?;
        }
        let rgb = codec == "png";
        let depth = if rgb { 16 } else { source_depth };
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            if rgb { 0 } else { color.matrix_coefficients },
            rgb || color.full_range,
        );
        let mode = if s.bitrate_kbps == 0 {
            RateControlMode::Lossless
        } else {
            RateControlMode::Vbr
        };
        let codec = match codec {
            "h264" if avc_ok => {
                let mut config = H264EncoderConfig::new(w as usize, h as usize, fps, s.bitrate_kbps);
                config.frame_rate = Some((num, den));
                config.encoder_preference = EncoderPreference::ForceSoftware;
                config.rate_control = mode;
                config.color_primaries = u8::try_from(color.primaries).ok();
                config.transfer_characteristics = u8::try_from(color.transfer_characteristics).ok();
                config.matrix_coefficients = u8::try_from(color.matrix_coefficients).ok();
                config.full_range = color.full_range;
                let encoder = RealH264Encoder::with_config(config);
                writer.set_video_config(encoder.avcc_record());
                Codec::Avc(Box::new(encoder))
            }
            "h264" => return Err("H.264 needs opaque 8-bit video and even dimensions of at least 16 × 16. Choose auto to retain this picture".into()),
            "hevc" if !alpha => {
                let encoder = HevcPrecisionIntraEncoder::with_rate_control(
                    w as usize, h as usize, (num, den), depth, Chroma::Yuv444, color, s.bitrate_kbps, None, mode,
                )?;
                writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
                Codec::Hevc(Box::new(encoder))
            }
            "png" if mov && s.bitrate_kbps == 0 => {
                writer.set_video_codec(*b"png ", [0; 4], Vec::new());
                writer.set_video_sample_depth(if alpha { 64 } else { 48 });
                Codec::Png { alpha }
            }
            _ => return Err("For PNG, alpha or 16-bit input choose MOV with auto or png and bitrate_kbps 0".into()),
        };
        Ok(Self {
            writer,
            codec,
            format: pixels::Format { depth, rgb, color },
            scale,
            factor,
            durations: AccountedVec::new(super::NAME, job.yolo()),
            frames: 0,
            threads: 0,
            sound_tracks: 0,
        })
    }

    pub fn duration(&mut self, ticks: u64) -> R<()> {
        let d = u32::try_from(ticks)
            .ok()
            .and_then(|v| v.checked_mul(self.factor))
            .filter(|v| *v > 0)
            .ok_or("Picture interval is outside the movie clock")?;
        self.durations.push(d)
    }

    pub fn frame(
        &mut self,
        job: &Job,
        source: pixels::Source<'_>,
        rect: Rect,
        follow: &Follow,
        time_ms: f64,
    ) -> R<()> {
        let (pixels, threads) = pixels::render(job, source, rect, follow, time_ms, self.format)?;
        self.threads = self.threads.max(threads);
        job.check()?;
        let (width, height) = job.options.size();
        let color = self.format.color;
        let (sample, key) = match &mut self.codec {
            Codec::Avc(encoder) => {
                let w = width as usize;
                let y: Vec<_> = pixels.iter().map(|p| p[0] as u8).collect();
                let mut u = Vec::with_capacity(pixels.len() / 4);
                let mut v = Vec::with_capacity(pixels.len() / 4);
                for rows in pixels.chunks_exact(2 * w) {
                    for x in (0..w).step_by(2) {
                        let mean = |c: usize| {
                            ((rows[x][c]
                                + rows[x + 1][c]
                                + rows[x + w][c]
                                + rows[x + w + 1][c]
                                + 2)
                                / 4) as u8
                        };
                        u.push(mean(1));
                        v.push(mean(2));
                    }
                }
                let (frame, _) = encoder.try_encode_yuv420p(
                    &job.topology,
                    &y,
                    &u,
                    &v,
                    (time_ms * 1000.0).round() as u64,
                    self.frames == 0,
                )?;
                (frame.avcc_sample, frame.keyframe)
            }
            Codec::Hevc(encoder) => {
                let plane = |i: usize| pixels.iter().map(|p| p[i]).collect();
                let yuv = YuvPicture::new(
                    width,
                    height,
                    self.format.depth,
                    Chroma::Yuv444,
                    color,
                    plane(0),
                    plane(1),
                    plane(2),
                    None,
                )
                .map_err(|e| e.to_string())?;
                (encoder.encode_idr_hvcc_rc(&yuv)?.0, true)
            }
            Codec::Png { alpha } => (
                crate::color_scopes::encode_samples16_png(
                    width,
                    height,
                    |i| pixels[i],
                    *alpha,
                    Some(color.primaries),
                    Some(color.transfer_characteristics),
                )?,
                true,
            ),
        };
        job.check()?;
        self.writer.write_video_sample(&sample, key)?;
        self.frames += 1;
        if let Some(progress) = job.progress {
            progress.frames.store(self.frames, Ordering::Release);
        }
        Ok(())
    }

    pub fn copy_sound(&mut self, job: &Job, source: &Path, tracks: &[Mp4Track]) -> R<()> {
        let mut input = File::open(source).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        let mut lease = job.reserve(0)?;
        for track in tracks.iter().filter(|t| t.is_audio()) {
            let (rate, channels) = (track.sample_rate, track.channels);
            let (name, lang) = (&track.name, track.language);
            if rate == 0
                || channels == 0
                || track.timescale != rate
                || track.sizes.len() != track.sample_durations.len()
            {
                return Err("Invalid or unsupported audio sample clock".into());
            }
            let spec = match track.codec.as_str() {
                "mp4a" => {
                    AudioTrackSpec::aac(name, lang, rate, channels, track.audio_specific_config)
                }
                "ac-3" => AudioTrackSpec::ac3(name, lang, rate, channels),
                "alac" => {
                    AudioTrackSpec::alac(name, lang, rate, channels, track.alac_cookie.clone())
                }
                _ if track.pcm.is_some() => {
                    AudioTrackSpec::pcm(name, lang, rate, channels, track.pcm.unwrap().depth)
                }
                _ => {
                    return Err(format!(
                        "Cannot preserve {} audio in this movie",
                        track.codec
                    ))
                }
            };
            let index = self.writer.add_audio(spec);
            if track.codec == "mp4a" {
                self.writer.set_aac_config(index, track.aac_config())?;
            }
            self.writer.set_audio_default(index, track.enabled);
            self.writer.set_audio_lead_ms(index, track.start_delay_ms);
            self.writer
                .set_audio_media_start(index, track.media_start)?;
            for (i, &duration) in track.sample_durations.iter().enumerate() {
                job.check()?;
                if track.sizes[i] as u64 > lease.reserved_bytes() {
                    lease.resize(super::NAME, track.sizes[i] as u64, job.yolo())?;
                }
                mp4::read_sample_into(&mut input, track, i, &mut bytes)?;
                if let Some(pcm) = track.pcm {
                    if (pcm.depth == PcmDepth::Bits16) != (pcm.order == PcmOrder::Little) {
                        for value in bytes.chunks_exact_mut(usize::from(pcm.depth.bits() / 8)) {
                            value.reverse();
                        }
                    }
                }
                self.writer
                    .write_audio_sample_with_duration(index, &bytes, duration)?;
            }
            self.sound_tracks += 1;
        }
        Ok(())
    }

    pub fn finish(mut self, job: &Job, part: &Path) -> R<Value> {
        if self.frames == 0 || self.durations.len() as u64 != self.frames {
            return Err("Capture did not deliver a timed video".into());
        }
        let ticks = self.durations.iter().map(|&t| u64::from(t)).sum::<u64>();
        let (durations, lease) = self.durations.into_parts();
        self.writer
            .take_video_durations(durations, lease, job.yolo())?;
        self.writer.finish()?;
        job.check()?;
        let tracks = mp4::read_tracks_budgeted(part, job.yolo())?;
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("No video in finished recording")?;
        if video.sizes.len() as u64 != self.frames
            || video.timescale != self.scale
            || video.duration_ticks != ticks
            || (video.width, video.height) != job.options.size()
            || tracks.iter().filter(|t| t.is_audio()).count() != self.sound_tracks
        {
            return Err("Recording dimensions, tracks or timing changed during delivery".into());
        }
        Ok(
            json!({"frames":self.frames,"width":video.width,"height":video.height,
            "codec":video.codec,"bit_depth":self.format.depth,"audio_tracks":self.sound_tracks,
            "duration_ms":ticks as f64 * 1000.0 / f64::from(self.scale),
            "timescale":self.scale,"duration_ticks":ticks,"threads_used":self.threads,
            "resource_mode":crate::memory_budget::shared_mode().key()}),
        )
    }
}

// Use a microsecond clock for wall time, or a finer one if the requested
// frame rate would otherwise collapse distinct samples into the same tick.
pub(super) fn desktop_clock(fps: u32) -> u32 {
    fps.max(1_000_000)
}
