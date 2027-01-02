//! Joint reconstruction of picture samples at an arbitrary position and time.
//! Multi-frame continuous trajectories are estimated once per interval with
//! structure-aware sub-pixel refinement and default accelerator dispatch, then
//! fused with residual iterative back-projection onto the output grid.
mod clock;
mod compute;
mod motion;
mod reconstruction;

use crate::media_pipeline::compute::{parallel_map_workers, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use crate::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
pub use clock::{Rate, Timeline};
pub use compute::{
    AcceleratorMode, ComputeBackend, DeviceReceipt, NativeComputeBackend, Stage, StageReceipt,
};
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
    pub accelerator: AcceleratorMode,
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
            accelerator: AcceleratorMode::Auto,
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
                "accelerator" => {
                    let raw = value.as_str().ok_or_else(invalid)?;
                    options.accelerator = AcceleratorMode::parse(raw)?;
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
#[derive(Clone)]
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

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixels(&self) -> &[[u16; 4]] {
        &self.pixels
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

#[derive(Default, Debug, Clone)]
pub struct Measurements {
    pub motion_pairs: usize,
    pub scene_cuts: usize,
    pub occluded_samples: u64,
    pub workers_used: usize,
    pub motion_workers_used: usize,
    pub reconstruction_workers_used: usize,
    pub motion_cpu_dispatches: u64,
    pub reconstruction_cpu_dispatches: u64,
    pub multi_frame_windows: usize,
    pub ibp_iterations: usize,
    pub frames_rendered: usize,
}

enum BackendRef<'a> {
    Owned(NativeComputeBackend),
    Borrowed(&'a dyn ComputeBackend),
}

impl BackendRef<'_> {
    fn as_dyn(&self) -> &dyn ComputeBackend {
        match self {
            Self::Owned(b) => b,
            Self::Borrowed(b) => *b,
        }
    }
}

pub struct Engine<'a> {
    topology: &'a ComputeTopology,
    pub options: &'a Options,
    pub measurements: Measurements,
    backend: BackendRef<'a>,
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl<'a> Engine<'a> {
    pub fn new(
        options: &'a Options,
        topology: &'a ComputeTopology,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Self {
        let yolo = topology.memory.policy == MemoryPolicy::Yolo;
        let native =
            NativeComputeBackend::new(options.accelerator, topology.accelerators_enabled, yolo);
        Self {
            topology,
            options,
            measurements: Measurements::default(),
            backend: BackendRef::Owned(native),
            cancelled,
        }
    }

    pub fn with_backend(
        options: &'a Options,
        topology: &'a ComputeTopology,
        backend: &'a dyn ComputeBackend,
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Self {
        Self {
            topology,
            options,
            measurements: Measurements::default(),
            backend: BackendRef::Borrowed(backend),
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

    pub fn motion_receipt(&self) -> StageReceipt {
        self.backend.as_dyn().stage_receipt(
            Stage::Motion,
            self.measurements.motion_workers_used,
            self.measurements.motion_cpu_dispatches,
            self.measurements.motion_pairs > 0,
        )
    }

    pub fn reconstruction_receipt(&self) -> StageReceipt {
        self.backend.as_dyn().stage_receipt(
            Stage::Reconstruction,
            self.measurements.reconstruction_workers_used,
            self.measurements.reconstruction_cpu_dispatches,
            self.measurements.frames_rendered > 0,
        )
    }

    pub fn discovered_accelerators(&self) -> Vec<String> {
        self.backend.as_dyn().discovered_devices()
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
    fn map_stage<T: Send>(
        &mut self,
        stage: Stage,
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
        match stage {
            Stage::Motion => {
                self.measurements.motion_workers_used =
                    self.measurements.motion_workers_used.max(receipt.threads);
                self.measurements.motion_cpu_dispatches = self
                    .measurements
                    .motion_cpu_dispatches
                    .saturating_add(1);
            }
            Stage::Reconstruction => {
                self.measurements.reconstruction_workers_used = self
                    .measurements
                    .reconstruction_workers_used
                    .max(receipt.threads);
                self.measurements.reconstruction_cpu_dispatches = self
                    .measurements
                    .reconstruction_cpu_dispatches
                    .saturating_add(1);
            }
        }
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

    /// Execute a signed 3x3 CHW convolution (`[in_c][h][w]` -> `[out_c][h][w]`,
    /// OIHW weights `[out_c][in_c][3][3]`) on an eligible accelerator for
    /// `stage`, falling back deterministically to the multicore CPU scheduler.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convolve_stage(
        &mut self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
        in_channels: usize,
        out_channels: usize,
        weights: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.check()?;
        let plane = width
            .checked_mul(height)
            .ok_or("Convolution dimensions overflow")?;
        let out_len = plane
            .checked_mul(out_channels)
            .ok_or("Convolution output overflow")?;
        if let Some(accelerated) = self.backend.as_dyn().convolve(
            stage,
            pixels,
            width,
            height,
            in_channels,
            out_channels,
            weights,
        ) {
            if accelerated.len() == out_len && accelerated.iter().all(|v| v.is_finite()) {
                return Ok(accelerated);
            }
        }
        // Deterministic multicore CPU fallback matching exact zero-padded 3x3 CHW semantics.
        self.map_stage(stage, out_len, |idx| {
            let oc = idx / plane;
            let p = idx % plane;
            let y = p / width;
            let x = p % width;
            let mut sum = 0.0f32;
            for ic in 0..in_channels {
                let in_base = ic * plane;
                let w_base = (oc * in_channels + ic) * 9;
                for ky in 0..3usize {
                    let sy = y as isize + ky as isize - 1;
                    if sy < 0 || sy >= height as isize {
                        continue;
                    }
                    let row = in_base + sy as usize * width;
                    for kx in 0..3usize {
                        let sx = x as isize + kx as isize - 1;
                        if sx < 0 || sx >= width as isize {
                            continue;
                        }
                        sum += pixels[row + sx as usize] * weights[w_base + ky * 3 + kx];
                    }
                }
            }
            sum
        })
    }

    pub(crate) fn resample_2x_stage(
        &mut self,
        stage: Stage,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Option<Vec<f32>> {
        self.backend
            .as_dyn()
            .resample_2x(stage, pixels, width, height)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Vector {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Track {
    pub offset: Vector,
    pub confidence: f32,
}

/// Owned bidirectional correspondence field for one adjacent source interval.
/// Separating the motion field from frame borrows allows a zero-copy 4-frame
/// sliding window in the streaming adapter without redundant motion passes.
pub struct MotionField {
    pub(crate) tracks: Option<Vec<Track>>,
}

impl MotionField {
    pub fn is_cut(&self) -> bool {
        self.tracks.is_none()
    }
}

/// One visibility field in each direction. A cut has no cross-shot tracks.
pub struct Interval<'a> {
    pub(crate) first: &'a Frame,
    pub(crate) second: &'a Frame,
    pub(crate) tracks: Option<Vec<Track>>,
}

impl<'a> Interval<'a> {
    pub fn from_field(first: &'a Frame, second: &'a Frame, field: &'a MotionField) -> IntervalRef<'a> {
        IntervalRef {
            first,
            second,
            tracks: field.tracks.as_deref(),
        }
    }

    pub fn as_ref(&'a self) -> IntervalRef<'a> {
        IntervalRef {
            first: self.first,
            second: self.second,
            tracks: self.tracks.as_deref(),
        }
    }

    pub fn is_cut(&self) -> bool {
        self.tracks.is_none()
    }

    pub fn into_field(self) -> MotionField {
        MotionField {
            tracks: self.tracks,
        }
    }

    /// Confidence and offset of track `index` (`0..n` forward, `n..2*n` backward).
    pub fn track_summary(&self, index: usize) -> Option<(f32, f32, f32)> {
        self.tracks
            .as_ref()
            .and_then(|t| t.get(index))
            .map(|tr| (tr.offset.x, tr.offset.y, tr.confidence))
    }
}

/// Borrowed view over an adjacent source pair and its optional tracks.
#[derive(Clone, Copy)]
pub struct IntervalRef<'a> {
    pub(crate) first: &'a Frame,
    pub(crate) second: &'a Frame,
    pub(crate) tracks: Option<&'a [Track]>,
}

impl IntervalRef<'_> {
    pub fn is_cut(&self) -> bool {
        self.tracks.is_none()
    }
}
