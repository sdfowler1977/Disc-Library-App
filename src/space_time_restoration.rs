//! Joint reconstruction of picture samples at an arbitrary position and time.
//! Motion is measured in source pixels once per interval. The same visible
//! source samples contribute both to intermediate pictures and to fine detail
//! at the original presentation instants.
mod clock;
mod motion;
mod reconstruction;

use crate::media_pipeline::compute::{parallel_map_workers, ComputeTopology};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
pub use clock::{Rate, Timeline};
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Auto,
    H264,
    Yuv16,
    Rgba16,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub output_width: u32,
    pub output_height: u32,
    pub rate: Rate,
    pub detail_strength: f32,
    pub scene_cut_threshold: f32,
    pub occlusion_threshold: f32,
    pub search_radius: u32,
    pub block_size: u32,
    pub workers: usize,
    pub video_codec: Codec,
    pub bitrate_kbps: u32,
    pub keyframe_interval: u32,
}

impl Options {
    /// The same parser serves partial saved settings and complete requests.
    /// The media adapter additionally requires both paths at execution.
    pub fn parse(fields: &Map<String, Value>) -> Result<Self, String> {
        let mut options = Self {
            output_width: 0,
            output_height: 0,
            rate: Rate::Double,
            detail_strength: 0.65,
            scene_cut_threshold: 0.2,
            occlusion_threshold: 0.12,
            search_radius: 0,
            block_size: 8,
            workers: 0,
            video_codec: Codec::Auto,
            bitrate_kbps: 0,
            keyframe_interval: 0,
        };
        for (key, value) in fields {
            let invalid = || format!("Invalid space_time_restoration.{key}");
            let count = || {
                value
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(invalid)
            };
            let ratio = || {
                value
                    .as_f64()
                    .filter(|n| (0.0..=1.0).contains(n))
                    .map(|v| v as f32)
                    .ok_or_else(invalid)
            };
            match key.as_str() {
                "source" | "source_path" | "output" => {
                    value
                        .as_str()
                        .filter(|v| !v.trim().is_empty() && !v.chars().any(char::is_control))
                        .ok_or_else(invalid)?;
                }
                "output_width" => options.output_width = count()?,
                "output_height" => options.output_height = count()?,
                "target_fps" => {
                    options.rate = match value {
                        Value::String(s) => Rate::parse(s)?,
                        Value::Number(n) => Rate::parse(&n.to_string())?,
                        _ => return Err(invalid()),
                    }
                }
                "detail_strength" => options.detail_strength = ratio()?,
                "scene_cut_threshold" => options.scene_cut_threshold = ratio()?,
                "occlusion_threshold" => options.occlusion_threshold = ratio()?,
                "search_radius" => options.search_radius = count()?,
                "block_size" => {
                    options.block_size = count()?;
                    if options.block_size == 0 {
                        return Err(invalid());
                    }
                }
                "workers" => {
                    options.workers = value
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(invalid)?
                }
                "video_codec" => {
                    options.video_codec = match value.as_str() {
                        Some("auto") => Codec::Auto,
                        Some("h264") => Codec::H264,
                        Some("yuv16") => Codec::Yuv16,
                        Some("rgba16") => Codec::Rgba16,
                        _ => return Err(invalid()),
                    }
                }
                "bitrate_kbps" => options.bitrate_kbps = count()?,
                "keyframe_interval" => options.keyframe_interval = count()?,
                _ => return Err(format!("Unknown space_time_restoration field {key}")),
            }
        }
        if fields
            .get("source")
            .zip(fields.get("source_path"))
            .is_some_and(|(a, b)| a != b)
        {
            return Err("Conflicting source and source_path".into());
        }
        Ok(options)
    }

    pub fn dimensions(&self, width: usize, height: usize) -> Result<(u32, u32), String> {
        if width == 0 || height == 0 {
            return Err("Empty source geometry".into());
        }
        let (w, h) = (width as u128, height as u128);
        let (ow, oh) = match (self.output_width, self.output_height) {
            (0, 0) => (w * 2, h * 2),
            (x, 0) => (x.into(), (u128::from(x) * h + w / 2) / w),
            (0, y) => ((u128::from(y) * w + h / 2) / h, y.into()),
            (x, y) => (x.into(), y.into()),
        };
        if ow == 0 || oh == 0 || ow > u16::MAX.into() || oh > u16::MAX.into() {
            return Err(
                "Output dimensions must fit the movie's 16-bit width and height fields".into(),
            );
        }
        Ok((ow as u32, oh as u32))
    }
}

/// Full-precision components. YUV stays in code-value space to avoid clipping
/// headroom, footroom or wide-gamut samples during repeated colour conversions.
pub struct Frame {
    width: usize,
    height: usize,
    pixels: Vec<[u16; 4]>,
    yuv: bool,
    alpha: bool,
}

impl Frame {
    pub fn rgb(picture: &Picture) -> Self {
        let pixels = picture
            .pixels()
            .iter()
            .enumerate()
            .map(|(i, c)| [c.r, c.g, c.b, picture.alpha().map_or(u16::MAX, |p| p[i])])
            .collect();
        Self {
            width: picture.width() as usize,
            height: picture.height() as usize,
            pixels,
            yuv: false,
            alpha: picture.has_alpha(),
        }
    }

    pub fn yuv(picture: &YuvPicture) -> Self {
        let p = picture.convert(16, ChromaSubsampling::Yuv444);
        let pixels = (0..p.y().len())
            .map(|i| {
                [
                    p.y()[i],
                    p.cb()[i],
                    p.cr()[i],
                    p.alpha().map_or(u16::MAX, |a| a[i]),
                ]
            })
            .collect();
        Self {
            width: p.width() as usize,
            height: p.height() as usize,
            pixels,
            yuv: true,
            alpha: p.alpha().is_some(),
        }
    }

    fn alpha_plane(&self) -> Option<Vec<u16>> {
        self.alpha
            .then(|| self.pixels.iter().map(|c| c[3]).collect())
    }

    pub fn to_picture(&self, color: ColorMetadata) -> Result<Picture, String> {
        if self.yuv {
            return Ok(self.to_yuv(color)?.to_picture16());
        }
        let pixels = self
            .pixels
            .iter()
            .map(|c| Colour::new(c[0], c[1], c[2]))
            .collect();
        Picture::with_alpha(
            self.width as u32,
            self.height as u32,
            pixels,
            self.alpha_plane(),
        )
        .map_err(|e| e.to_string())
    }

    pub fn to_yuv(&self, color: ColorMetadata) -> Result<YuvPicture, String> {
        let chroma = ChromaSubsampling::Yuv444;
        if !self.yuv {
            return Ok(YuvPicture::from_picture(
                &self.to_picture(color)?,
                16,
                chroma,
                color,
            ));
        }
        let plane = |index: usize| self.pixels.iter().map(|p| p[index]).collect();
        YuvPicture::new(
            self.width as u32,
            self.height as u32,
            16,
            chroma,
            color,
            plane(0),
            plane(1),
            plane(2),
            self.alpha_plane(),
        )
        .map_err(|e| e.to_string())
    }
}

#[derive(Default, Debug)]
pub struct Measurements {
    pub motion_pairs: usize,
    pub scene_cuts: usize,
    pub occluded_samples: u64,
    pub workers_used: usize,
}

pub struct Engine<'a> {
    topology: &'a ComputeTopology,
    pub options: &'a Options,
    pub measurements: Measurements,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl<'a> Engine<'a> {
    pub fn new(
        options: &'a Options,
        topology: &'a ComputeTopology,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Self {
        Self {
            topology,
            options,
            measurements: Measurements::default(),
            cancelled,
        }
    }

    pub fn workers(&self) -> usize {
        if self.options.workers == 0 {
            self.topology.default_workers
        } else {
            self.options.workers
        }
    }

    fn check(&self) -> Result<(), String> {
        if (self.cancelled)() {
            Err("Space-time restoration cancelled".into())
        } else {
            Ok(())
        }
    }

    // Partition the flattened grid, so even a short image can keep an
    // explicit pool busy. Each range owns its results, concatenated in order.
    fn map<T: Send>(
        &mut self,
        len: usize,
        f: impl Fn(usize) -> T + Sync,
    ) -> Result<Vec<T>, String> {
        self.check()?;
        let workers = self.workers();
        let tasks = workers.min(len);
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(tasks)
            .map_err(|_| "Cannot allocate restoration jobs")?;
        starts.extend(0..tasks);
        let cancelled = self.cancelled;
        let (parts, receipt) = parallel_map_workers(
            self.topology,
            "space_time_restoration",
            workers,
            self.options.workers != 0,
            &starts,
            |&task| -> Result<Vec<T>, String> {
                let boundary = |k: usize| (len / tasks) * k + k.min(len % tasks);
                let (start, end) = (boundary(task), boundary(task + 1));
                let mut part = Vec::new();
                part.try_reserve_exact(end - start)
                    .map_err(|_| "Cannot allocate restoration samples")?;
                for i in start..end {
                    if (i - start) % 256 == 0 && cancelled() {
                        return Err("Space-time restoration cancelled".into());
                    }
                    part.push(f(i));
                }
                Ok(part)
            },
        );
        self.measurements.workers_used = self.measurements.workers_used.max(receipt.threads);
        self.check()?;
        if self.options.workers != 0 && receipt.threads < tasks {
            return Err(format!(
                "Only {} of {tasks} requested restoration workers could start",
                receipt.threads
            ));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(len)
            .map_err(|_| "Cannot assemble restoration samples")?;
        for part in parts {
            result.extend(part?);
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Default)]
struct Vector {
    x: f32,
    y: f32,
}

#[derive(Clone, Copy)]
struct Track {
    offset: Vector,
    confidence: f32,
}

/// One visibility field in each direction. A cut has no cross-shot tracks.
pub struct Interval<'a> {
    first: &'a Frame,
    second: &'a Frame,
    tracks: Option<Vec<Track>>,
}

impl Interval<'_> {
    pub fn is_cut(&self) -> bool {
        self.tracks.is_none()
    }
}

#[cfg(test)]
mod tests;
