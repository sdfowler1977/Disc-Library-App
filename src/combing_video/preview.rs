//! Render only the regions retained by duration filtering. The second pass
//! avoids keeping the entire movie in memory while a run is still open.
use super::*;
use crate::engine_cli::scope_movie::{self, IntraFormat};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{Mp4Brand, Mp4Writer},
};
use crate::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};
use std::fs::File;
use std::io::Write;

pub(super) struct Export<'a> {
    pub source: &'a Path,
    pub header: &'a PrecisionHeader,
    pub clock: &'a Clock,
    pub frames: &'a [Vec<Finding>],
    pub workers: usize,
    pub outline: usize,
    pub cancelled: &'a dyn Fn() -> bool,
    pub progress: Option<&'a Progress>,
}

fn color(kind: Artifact) -> Colour {
    match kind {
        Artifact::Combing => Colour::new(65535, 0, 0),
        Artifact::BlendedFields => Colour::new(0, 65535, 65535),
    }
}

fn border(region: Region, width: usize, mut point: impl FnMut(usize, usize)) {
    for row in 0..region.height {
        let x = region.x;
        let y = region.y + row;
        if row < width || region.height - row <= width || region.width <= width.saturating_mul(2) {
            for col in 0..region.width {
                point(x + col, y);
            }
        } else {
            for col in 0..width {
                point(x + col, y);
                point(x + region.width - 1 - col, y);
            }
        }
    }
}

fn annotated_yuv(picture: YuvPicture, boxes: &[Finding], thickness: usize) -> R<YuvPicture> {
    if boxes.is_empty() {
        return Ok(picture);
    }
    let (mut y, mut u, mut v) = (
        picture.y().to_vec(),
        picture.cb().to_vec(),
        picture.cr().to_vec(),
    );
    let mono = picture.chroma() == ChromaSubsampling::Yuv400;
    let (sx, sy) = match picture.chroma() {
        ChromaSubsampling::Yuv400 => (1, 1),
        ChromaSubsampling::Yuv420 => (2, 2),
        ChromaSubsampling::Yuv422 => (2, 1),
        ChromaSubsampling::Yuv444 => (1, 1),
    };
    let stride = picture.chroma_dimensions().0 as usize;
    for kind in [Artifact::Combing, Artifact::BlendedFields] {
        let ink = YuvPicture::from_picture(
            &Picture::solid(2, 2, color(kind)),
            picture.bit_depth(),
            picture.chroma(),
            picture.color(),
        );
        for finding in boxes.iter().filter(|f| f.artifact == kind) {
            border(finding.region, thickness, |x, row| {
                y[row * picture.width() as usize + x] = ink.y()[0];
                if !mono {
                    let i = (row / sy) * stride + x / sx;
                    u[i] = ink.cb()[0];
                    v[i] = ink.cr()[0];
                }
            });
        }
    }
    YuvPicture::new(
        picture.width(),
        picture.height(),
        picture.bit_depth(),
        picture.chroma(),
        picture.color(),
        y,
        u,
        v,
        picture.alpha().map(<[_]>::to_vec),
    )
    .map_err(|e| e.to_string())
}

enum Encoder {
    Avc(Box<RealH264Encoder>, ComputeTopology, BudgetLease),
    Hevc(Box<HevcPrecisionIntraEncoder>),
    Yuv16,
    Rgba,
}

impl Export<'_> {
    fn encoder(&self) -> R<(Encoder, IntraFormat)> {
        let h = self.header;
        let (w, height) = (h.width, h.height);
        if w > u16::MAX as usize || height > u16::MAX as usize {
            return Err("Movie dimensions exceed the visual sample entry".into());
        }
        let mut format = IntraFormat {
            dimensions: (w as u32, height as u32, 24),
            codec: *b"avc1",
            config: None,
            color: None,
            extensions: Vec::new(),
        };
        let encoder = if h.has_alpha
            || (!h.is_native_yuv && h.bit_depth > 8)
            || w % 2 != 0
            || height % 2 != 0
        {
            format.codec = *b"b64a";
            format.dimensions.2 = 64;
            Encoder::Rgba
        } else if h.bit_depth == 16 {
            format.codec = footage::yuv16_fourcc(h.chroma);
            Encoder::Yuv16
        } else if h.bit_depth > 8 || h.chroma != ChromaSubsampling::Yuv420 || w < 16 || height < 16
        {
            let encoder =
                HevcPrecisionIntraEncoder::new(w, height, h.fps, h.bit_depth, h.chroma, h.color)?;
            format.codec = *b"hvc1";
            format.config = Some((*b"hvcC", encoder.hvcc()));
            Encoder::Hevc(Box::new(encoder))
        } else {
            let mut config = H264EncoderConfig::new_rational(w, height, h.fps.0, h.fps.1, 0);
            config.rate_control = RateControlMode::Lossless;
            config.all_intra = true;
            config.color_primaries = h.color.primaries.try_into().ok();
            config.transfer_characteristics = h.color.transfer_characteristics.try_into().ok();
            config.matrix_coefficients = h.color.matrix_coefficients.try_into().ok();
            config.full_range = h.color.full_range;
            let mut topology = crate::media_pipeline::active_topology(false);
            topology.default_workers = self.workers;
            let lease = BudgetLease::reserve(
                "combing_detection:preview",
                RealH264Encoder::streaming_working_bytes(&config, &topology)?,
                memory_budget::shared_mode().is_yolo(),
            )?;
            let encoder = RealH264Encoder::with_config(config);
            format.config = Some((*b"avcC", encoder.avcc_record()));
            Encoder::Avc(Box::new(encoder), topology, lease)
        };
        Ok((encoder, format))
    }

    fn sample(
        &self,
        encoder: &mut Encoder,
        reader: &mut PrecisionVideoReader,
        i: usize,
    ) -> R<Vec<u8>> {
        check(self.cancelled)?;
        let frame = reader.load_frame(i)?;
        let boxes = &self.frames[i];
        let h = self.header;
        if let Some(p) = self.progress {
            p.completed
                .store(self.frames.len() + i + 1, Ordering::Relaxed);
        }
        if matches!(encoder, Encoder::Rgba) {
            let mut frame = match frame {
                PrecisionFrame::Rgb16(rgb) => rgb,
                PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
            };
            for f in boxes {
                border(f.region, self.outline, |x, y| {
                    frame.set(x as u32, y as u32, color(f.artifact));
                });
            }
            return Ok(footage::pack_b64a(&frame));
        }
        let picture = match frame {
            PrecisionFrame::Yuv(yuv) => yuv,
            PrecisionFrame::Rgb16(rgb) => {
                YuvPicture::from_picture(&rgb, h.bit_depth, h.chroma, h.color)
            }
        };
        if picture.width() as usize != h.width || picture.height() as usize != h.height {
            return Err("Source dimensions changed during preview".into());
        }
        let picture = annotated_yuv(picture, boxes, self.outline)?;
        match encoder {
            Encoder::Avc(encoder, topology, _lease) => {
                let (y, u, v) = picture.to_yuv420p8();
                let pts = (self.clock.ms(0, i) * 1000.0).round() as u64;
                let (sample, _) =
                    encoder.encode_yuv420p_checked(topology, &y, &u, &v, pts, true)?;
                if !sample.keyframe {
                    return Err("Preview sample is not independently decodable".into());
                }
                Ok(sample.avcc_sample)
            }
            Encoder::Hevc(encoder) => encoder.encode_idr_hvcc(&picture),
            Encoder::Yuv16 => Ok(footage::pack_yuv16(&picture)?.1),
            Encoder::Rgba => unreachable!(),
        }
    }

    fn audio(
        &self,
        reader: &mut PrecisionVideoReader,
        writer: &mut Mp4Writer,
        matroska: bool,
    ) -> R<()> {
        if self.header.audio_tracks == 0 {
            return Ok(());
        }
        let yolo = memory_budget::shared_mode().is_yolo();
        if matroska {
            let bytes = self
                .header
                .audio_track_compressed_bytes
                .iter()
                .copied()
                .fold(0u64, u64::saturating_add);
            let _lease = BudgetLease::reserve(
                "combing_detection:audio_packets",
                bytes.saturating_mul(2),
                yolo,
            )?;
            if let Some(tracks) = crate::legacy_footage::matroska_compressed_audio(self.source)? {
                let delay = tracks.iter().map(|t| t.video_delay_ms).max().unwrap_or(0);
                writer.set_video_delay_ms(delay)?;
                for track in tracks {
                    let id = writer.add_audio(track.spec);
                    writer.set_audio_lead_ms(id, delay - track.video_delay_ms);
                    writer.set_audio_media_start(id, track.media_start)?;
                    if track.samples.len() != track.durations.len() {
                        return Err("Incomplete audio timing".into());
                    }
                    for (sample, duration) in track.samples.iter().zip(track.durations) {
                        check(self.cancelled)?;
                        writer.write_audio_sample_with_duration(id, sample, duration)?;
                    }
                }
                return Ok(());
            }
        }
        for i in 0..self.header.audio_tracks {
            check(self.cancelled)?;
            let peak = self.header.audio_track_decode_peak_bytes[i];
            let _lease = BudgetLease::reserve("combing_detection:audio", peak, yolo)?;
            let (track, _) = reader.read_audio_track(i, None)?;
            scope_movie::write_sound(writer, &[track], self.cancelled)?;
        }
        Ok(())
    }

    pub fn write(
        &self,
        reader: &mut PrecisionVideoReader,
        stage: &Stage<'_>,
        out: &mut File,
        iso: bool,
        matroska: bool,
    ) -> R<String> {
        let mov = stage
            .target
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mov"));
        let (mut encoder, format) = self.encoder()?;
        let codec = String::from_utf8_lossy(&format.codec).into_owned();
        if iso {
            scope_movie::rewrite_iso(self.source, out, mov, self.cancelled, |_, out, count| {
                if count != self.frames.len() {
                    return Err("Source frame count changed".into());
                }
                let mut sizes = Vec::with_capacity(count);
                for i in 0..count {
                    let bytes = self.sample(&mut encoder, reader, i)?;
                    sizes.push(
                        u32::try_from(bytes.len()).map_err(|_| "Preview sample exceeds 4 GiB")?,
                    );
                    out.write_all(&bytes).map_err(|e| e.to_string())?;
                }
                Ok((format, sizes))
            })?;
        } else {
            let h = self.header;
            let mut writer = Mp4Writer::create_with_file(
                &stage.path,
                out.try_clone().map_err(|e| e.to_string())?,
                h.width as u32,
                h.height as u32,
                h.fps.0.div_ceil(h.fps.1),
                &Default::default(),
                &[],
            )?;
            writer.set_brand(if mov {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            });
            writer.set_yolo(memory_budget::shared_mode().is_yolo())?;
            let (tag, bytes) = format.config.unwrap_or_default();
            writer.set_video_codec(format.codec, tag, bytes);
            writer.set_video_sample_depth(format.dimensions.2);
            writer.set_color_info(
                h.color.primaries,
                h.color.transfer_characteristics,
                h.color.matrix_coefficients,
                h.color.full_range,
            );
            if let Some(icc) = &h.icc_profile {
                writer.set_color_icc(icc.clone());
            }
            // Use an exact common divisor of the intervals and clock so a
            // nanosecond time base can represent long still frames in stts.
            let mut divisor = u64::from(self.clock.scale);
            for pair in self.clock.ticks.windows(2) {
                let mut n = pair[1] - pair[0];
                while n != 0 {
                    (divisor, n) = (n, divisor % n);
                }
            }
            let durations: Vec<_> = self
                .clock
                .ticks
                .windows(2)
                .map(|p| {
                    u32::try_from((p[1] - p[0]) / divisor)
                        .map_err(|_| "Frame interval exceeds movie timing precision")
                })
                .collect::<Result<_, _>>()?;
            writer.set_picture_rate(self.clock.scale / divisor as u32, durations[0])?;
            self.audio(reader, &mut writer, matroska)?;
            for i in 0..self.frames.len() {
                let bytes = self.sample(&mut encoder, reader, i)?;
                writer.write_video_sample(&bytes, true)?;
            }
            writer.set_video_durations(&durations)?;
            writer.finish()?;
        }
        Ok(codec)
    }

    pub fn verify(&self, path: &Path) -> R<()> {
        let tracks = mp4::read_tracks_budgeted(path, memory_budget::shared_mode().is_yolo())?;
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("Preview video missing")?;
        if video.width as usize != self.header.width
            || video.height as usize != self.header.height
            || video.sizes.len() != self.frames.len()
            || video.sizes.contains(&0)
            || tracks.iter().filter(|t| &t.handler == b"soun").count() != self.header.audio_tracks
            || video.timescale == 0
            || video.sample_durations.len() != self.frames.len()
        {
            return Err("Preview picture or sound tracks do not match the source".into());
        }
        for (pair, &duration) in self.clock.ticks.windows(2).zip(&video.sample_durations) {
            if u128::from(pair[1] - pair[0]) * u128::from(video.timescale)
                != u128::from(duration) * u128::from(self.clock.scale)
            {
                return Err("Preview timing does not match the source".into());
            }
        }
        Ok(())
    }
}
