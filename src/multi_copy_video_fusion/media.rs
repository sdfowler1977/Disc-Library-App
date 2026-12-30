//! Plane-preserving conversion at the media boundary and no-clobber publication.
use super::*;
use crate::footage::{pack_yuv16, yuv16_fourcc, PrecisionFrame};
use crate::media_pipeline::{
    hevc::HevcPrecisionIntraEncoder,
    mp4::{self, sample_edits::PictureReplacement, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
    source::{self, SourceKind},
    types::MediaTags,
};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use fusion::{Pixel, Raster};
use std::fs;
use std::path::Path;

pub(super) struct Format {
    pub width: usize,
    pub height: usize,
    yuv: bool,
    depth: u8,
    chroma: ChromaSubsampling,
    color: ColorMetadata,
}

impl Format {
    pub fn new(h: &PrecisionHeader) -> Self {
        Self {
            width: h.width,
            height: h.height,
            yuv: h.is_native_yuv && !h.has_alpha,
            depth: h.bit_depth,
            chroma: h.chroma,
            color: h.color,
        }
    }

    pub fn raster(&self, frame: PrecisionFrame) -> R<Raster> {
        let (w, h, raw) = if self.yuv {
            let p = match frame {
                PrecisionFrame::Yuv(p) if p.color() == self.color => p,
                PrecisionFrame::Yuv(p) => YuvPicture::from_picture(
                    &p.to_picture16(),
                    16,
                    ChromaSubsampling::Yuv444,
                    self.color,
                ),
                PrecisionFrame::Rgb16(p) => {
                    YuvPicture::from_picture(&p, 16, ChromaSubsampling::Yuv444, self.color)
                }
            };
            let (w, h) = (p.width() as usize, p.height() as usize);
            let (cw, ch) = p.chroma_dimensions();
            let (sx, sy) = (w.div_ceil(cw as usize), h.div_ceil(ch as usize));
            let shift = 16 - p.bit_depth();
            let pixels = (0..w * h)
                .map(|i| {
                    let j = (i / w / sy) * cw as usize + (i % w / sx);
                    [
                        p.y()[i] << shift,
                        p.cb()[j] << shift,
                        p.cr()[j] << shift,
                        u16::MAX,
                    ]
                })
                .collect::<Vec<_>>();
            (w, h, pixels)
        } else {
            let p = match frame {
                PrecisionFrame::Rgb16(p) => p,
                PrecisionFrame::Yuv(p) => p.to_picture16(),
            };
            let raw = p
                .pixels()
                .iter()
                .enumerate()
                .map(|(i, c)| [c.r, c.g, c.b, p.alpha().map_or(u16::MAX, |a| a[i])])
                .collect();
            (p.width() as usize, p.height() as usize, raw)
        };
        if w == 0 || h == 0 {
            return Err("Empty video picture".into());
        }
        let pixels = if (w, h) == (self.width, self.height) {
            raw
        } else {
            // Resample pixel centres into the reference coordinate system.
            let mut scaled = Vec::with_capacity(self.width * self.height);
            for y in 0..self.height {
                let v = ((y as f64 + 0.5) * h as f64 / self.height as f64 - 0.5)
                    .clamp(0., (h - 1) as f64);
                for x in 0..self.width {
                    let u = ((x as f64 + 0.5) * w as f64 / self.width as f64 - 0.5)
                        .clamp(0., (w - 1) as f64);
                    let i = v as usize * w + u as usize;
                    let dx = usize::from(u.fract() != 0.);
                    let dy = w * usize::from(v.fract() != 0.);
                    scaled.push(std::array::from_fn(|c| {
                        let row = |j: usize| {
                            raw[j][c] as f64 * (1. - u.fract()) + raw[j + dx][c] as f64 * u.fract()
                        };
                        (row(i) * (1. - v.fract()) + row(i + dy) * v.fract()).round() as u16
                    }));
                }
            }
            scaled
        };
        let light = pixels
            .iter()
            .map(|p| {
                if !self.yuv {
                    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32) / 65535.
                } else if self.color.full_range {
                    p[0] as f32 / 65535.
                } else {
                    ((p[0] as f32 - 4096.) / 56064.).clamp(0., 1.)
                }
            })
            .collect();
        Ok(Raster {
            width: self.width,
            height: self.height,
            pixels,
            light,
        })
    }

    fn planes(&self, pixels: &[Pixel]) -> R<YuvPicture> {
        let (w, h) = (self.width, self.height);
        let (cw, ch) = self.chroma.chroma_dimensions(w as u32, h as u32);
        let (sx, sy) = (w.div_ceil(cw as usize), h.div_ceil(ch as usize));
        let scale = 1u32 << (16 - self.depth);
        let reduce = |v: u32| ((v + scale / 2) / scale).min((1u32 << self.depth) - 1) as u16;
        let luma = pixels.iter().map(|p| reduce(u32::from(p[0]))).collect();
        let mut cb = Vec::with_capacity(cw as usize * ch as usize);
        let mut cr = Vec::with_capacity(cb.capacity());
        for y in (0..h).step_by(sy) {
            for x in (0..w).step_by(sx) {
                let (mut u, mut v, mut count) = (0, 0, 0);
                for j in y..(y + sy).min(h) {
                    for p in &pixels[j * w + x..j * w + (x + sx).min(w)] {
                        u += p[1] as u32;
                        v += p[2] as u32;
                        count += 1;
                    }
                }
                cb.push(reduce((u + count / 2) / count));
                cr.push(reduce((v + count / 2) / count));
            }
        }
        YuvPicture::new(
            w as u32,
            h as u32,
            self.depth,
            self.chroma,
            self.color,
            luma,
            cb,
            cr,
            None,
        )
        .map_err(|e| e.to_string())
    }
}

pub(super) fn destination(name: &str) -> R<PathBuf> {
    let path = PathBuf::from(name);
    if !matches!(
        path.extension()
            .and_then(|v| v.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("mp4" | "mov" | "m4v")
    ) {
        return Err("Choose an MP4 or MOV output path".into());
    }
    match fs::symlink_metadata(&path) {
        Ok(_) => Err(format!("Output already exists: {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(format!("Cannot inspect output: {e}")),
    }
}

pub(super) struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
impl Stage {
    pub fn publish(self, path: &Path) -> R<()> {
        fs::hard_link(&self.0, path).map_err(|e| format!("Cannot publish {}: {e}", path.display()))
    }
}

enum Sink {
    Replacement(PictureReplacement),
    Movie(Box<Mp4Writer>),
}

pub(super) struct Movie {
    sink: Sink,
    encoder: Option<HevcPrecisionIntraEncoder>,
    fourcc: [u8; 4],
    stage: Stage,
}

impl Movie {
    pub fn new(path: &Path, f: &Format, h: &PrecisionHeader, source: &Path) -> R<Self> {
        let brand = if path.extension().unwrap().eq_ignore_ascii_case("mov") {
            Mp4Brand::QuickTime
        } else {
            Mp4Brand::Isom
        };
        let encoder = if f.yuv && f.depth < 16 {
            Some(HevcPrecisionIntraEncoder::new(
                f.width, f.height, h.fps, f.depth, f.chroma, f.color,
            )?)
        } else {
            None
        };
        let (fourcc, config) = if let Some(e) = &encoder {
            (*b"hvc1", e.hvcc())
        } else if f.yuv {
            (yuv16_fourcc(f.chroma), Vec::new())
        } else {
            (*b"b64a", Vec::new())
        };
        let (stage, file) = mp4::open_unique_scratch_file(path, "fusion")?;
        let stage = Stage(stage);
        let sink = if matches!(source::detect(source), Ok(SourceKind::Mp4)) {
            Sink::Replacement(PictureReplacement::new(file, brand, fourcc, config)?)
        } else {
            let mut writer = Mp4Writer::create_with_file(
                &stage.0,
                file,
                f.width as u32,
                f.height as u32,
                (h.fps.0 / h.fps.1).max(1),
                &MediaTags::default(),
                &[],
            )?;
            writer.set_yolo(shared_mode().is_yolo())?;
            writer.set_brand(brand);
            writer.set_color_info(
                f.color.primaries,
                f.color.transfer_characteristics,
                f.color.matrix_coefficients,
                f.color.full_range,
            );
            if let Some(icc) = &h.icc_profile {
                writer.set_color_icc(icc.clone());
            }
            writer.set_video_codec(
                fourcc,
                if encoder.is_some() { *b"hvcC" } else { [0; 4] },
                config,
            );
            writer.set_picture_rate(h.fps.0, h.fps.1)?;
            Sink::Movie(Box::new(writer))
        };
        Ok(Self {
            sink,
            encoder,
            fourcc,
            stage,
        })
    }

    pub fn codec(&self) -> String {
        String::from_utf8_lossy(&self.fourcc).into_owned()
    }

    pub fn write(&mut self, f: &Format, pixels: Vec<Pixel>) -> R<()> {
        let bytes = if let Some(e) = &self.encoder {
            e.encode_idr_hvcc(&f.planes(&pixels)?)?
        } else if f.yuv {
            pack_yuv16(&f.planes(&pixels)?)?.1
        } else {
            let mut data = Vec::with_capacity(pixels.len() * 8);
            for [r, g, b, a] in pixels {
                for v in [a, r, g, b] {
                    data.extend(v.to_be_bytes());
                }
            }
            data
        };
        match &mut self.sink {
            Sink::Replacement(writer) => writer.picture(&bytes),
            Sink::Movie(writer) => writer.write_video_sample(&bytes, true),
        }
    }

    pub fn finish(self, reference: &mut Input, job: &Job) -> R<Stage> {
        let h = reference.reader.header().clone();
        let yolo = shared_mode().is_yolo();
        job.check()?;
        match self.sink {
            Sink::Replacement(writer) => {
                writer.finish(&reference.spec.path, yolo, || job.check())?
            }
            Sink::Movie(mut writer) => {
                if let Some(times) = h.presentation_ns() {
                    if times.len() != h.frame_count + 1 {
                        return Err("Incomplete reference timestamps".into());
                    }
                    let deltas = times
                        .windows(2)
                        .map(|pair| {
                            pair[1]
                                .checked_sub(pair[0])
                                .filter(|&d| d > 0)
                                .ok_or("Invalid reference timestamps")
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let gcd = |mut a: u64, mut b: u64| {
                        while b != 0 {
                            (a, b) = (b, a % b);
                        }
                        a
                    };
                    let unit = deltas.iter().copied().fold(1_000_000_000, gcd);
                    let ticks = deltas
                        .iter()
                        .map(|d| {
                            u32::try_from(d / unit)
                                .map_err(|_| "Reference interval exceeds the movie clock")
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    writer.set_picture_rate((1_000_000_000 / unit) as u32, ticks[0])?;
                    writer.set_video_durations(&ticks)?;
                }
                for i in 0..h.audio_tracks {
                    job.check()?;
                    let bytes = h.audio_track_decode_peak_bytes[i];
                    let _memory = BudgetLease::reserve("fusion audio", bytes, yolo)?;
                    let (sound, _) = reference.reader.read_audio_track(i, None)?;
                    let channels =
                        u16::try_from(sound.channels).map_err(|_| "Invalid audio layout")?;
                    if channels == 0
                        || sound.sample_rate == 0
                        || sound.samples.len() % sound.channels != 0
                    {
                        return Err("Invalid reference audio".into());
                    }
                    let index = writer.add_audio(AudioTrackSpec::pcm(
                        "Audio",
                        sound.language,
                        sound.sample_rate,
                        channels,
                        PcmDepth::Float32,
                    ));
                    for samples in sound
                        .samples
                        .chunks(sound.sample_rate as usize * sound.channels)
                    {
                        job.check()?;
                        writer.write_pcm_samples(index, samples)?;
                    }
                }
                writer.finish()?;
            }
        }
        job.check()?;
        let tracks = mp4::read_tracks_budgeted(&self.stage.0, yolo)?;
        let video = tracks
            .tracks()
            .iter()
            .find(|t| t.is_video())
            .ok_or("Movie lacks a picture track")?;
        if video.sizes.len() != h.frame_count
            || video.width as usize != h.width
            || video.height as usize != h.height
            || tracks.tracks().iter().filter(|t| t.is_audio()).count() != h.audio_tracks
        {
            return Err("Movie does not match the reference tracks".into());
        }
        fs::OpenOptions::new()
            .write(true)
            .open(&self.stage.0)
            .and_then(|file| file.sync_all())
            .map_err(|e| format!("Cannot save movie: {e}"))?;
        Ok(self.stage)
    }
}
