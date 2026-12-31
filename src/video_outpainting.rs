//! Canvas extension in the source's sample space. Neighbours are always original
//! pictures. Only the immediately preceding result may provide a synthetic prior.
use crate::halftone_print::AcceleratorMode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub type Pixel = [u16; 4];
type R<T> = Result<T, String>;
pub type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extension {
    Both,
    Before,
    After,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub aspect_ratio: Option<(u32, u32)>,
    pub horizontal: Extension,
    pub vertical: Extension,
    pub patch_size: usize,
    pub candidates: usize,
    pub blend: f64,
    pub feather: usize,
    pub protect_source: bool,
    pub temporal_radius: usize,
    pub temporal_strength: f64,
    pub search_radius: usize,
    pub scene_cut_threshold: f64,
    pub workers: usize,
    /// Selects whole-clip reference frames in addition to the short local
    /// window, so semantic content stays consistent across the entire
    /// timeline instead of only across a few adjacent frames.
    pub long_range: bool,
    /// Spacing of whole-clip reference frames. Every `stride`-th frame in the
    /// source is a long-range reference candidate.
    pub long_range_stride: usize,
    /// Fits the coarse global guidance field first and then refines it on the
    /// residual, so the global plan survives long shots and camera moves.
    pub coarse_to_fine: bool,
    /// The compute accelerator preference the device-dispatch path honours.
    pub accelerator: crate::halftone_print::AcceleratorMode,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            aspect_ratio: None,
            horizontal: Extension::Both,
            vertical: Extension::Both,
            patch_size: 16,
            candidates: 48,
            blend: 0.8,
            feather: 8,
            protect_source: true,
            temporal_radius: 2,
            temporal_strength: 1.0,
            search_radius: 24,
            scene_cut_threshold: 0.16,
            workers: 0,
            long_range: true,
            long_range_stride: 4,
            coarse_to_fine: true,
            accelerator: crate::halftone_print::AcceleratorMode::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub left: usize,
    pub top: usize,
    pub source_width: usize,
    pub source_height: usize,
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        if self.patch_size == 0 || self.candidates == 0 {
            return Err("patch_size and candidates must be positive".into());
        }
        for (field, value) in [
            ("blend", self.blend),
            ("temporal_strength", self.temporal_strength),
            ("scene_cut_threshold", self.scene_cut_threshold),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{field} must be a fraction between 0 and 1"));
            }
        }
        if self.width == Some(0) || self.height == Some(0) {
            return Err("Canvas dimensions must be positive".into());
        }
        if let Some((x, y)) = self.aspect_ratio {
            if x == 0 || y == 0 || self.width.is_some() || self.height.is_some() {
                return Err("Choose a positive aspect_ratio or explicit width and height".into());
            }
        }
        Ok(())
    }

    pub fn worker_count(&self) -> usize {
        if self.workers == 0 {
            crate::memory_budget::host_cpu_cores()
        } else {
            self.workers
        }
    }

    pub fn radius(&self) -> usize {
        if self.temporal_strength == 0.0 {
            0
        } else {
            self.temporal_radius
        }
    }

    /// Fit the smallest *exact* whole-pixel ratio without cropping or resampling.
    pub fn canvas(&self, source_width: usize, source_height: usize) -> R<Canvas> {
        self.validate()?;
        if source_width == 0 || source_height == 0 {
            return Err("The source picture is empty".into());
        }
        let w = u32::try_from(source_width).map_err(|_| "Source width overflow")?;
        let h = u32::try_from(source_height).map_err(|_| "Source height overflow")?;
        let (width, height) = if let Some((x, y)) = self.aspect_ratio {
            let (mut a, mut b) = (x, y);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            let (x, y) = (x / a, y / a);
            let scale = w.div_ceil(x).max(h.div_ceil(y));
            (
                x.checked_mul(scale).ok_or("Canvas width overflow")?,
                y.checked_mul(scale).ok_or("Canvas height overflow")?,
            )
        } else {
            if self.width.is_none() && self.height.is_none() {
                return Err("Choose an aspect_ratio, width or height".into());
            }
            (self.width.unwrap_or(w), self.height.unwrap_or(h))
        };
        if width < w || height < h {
            return Err(
                "The canvas must contain the entire source at its original resolution".into(),
            );
        }
        if width == w && height == h {
            return Err("The requested canvas does not extend the source".into());
        }
        let offset = |extra: u32, side| match side {
            Extension::Before => extra,
            Extension::After => 0,
            Extension::Both => extra / 2,
        } as usize;
        let layout = Canvas {
            width: width as usize,
            height: height as usize,
            left: offset(width - w, self.horizontal),
            top: offset(height - h, self.vertical),
            source_width,
            source_height,
        };
        layout.len()?;
        Ok(layout)
    }
}

impl Canvas {
    fn len(self) -> R<usize> {
        self.width
            .checked_mul(self.height)
            .filter(|&n| n <= isize::MAX as usize / size_of::<Pixel>())
            .ok_or_else(|| "Canvas exceeds addressable memory".into())
    }

    fn inside(self, x: usize, y: usize) -> bool {
        (self.left..self.left + self.source_width).contains(&x)
            && (self.top..self.top + self.source_height).contains(&y)
    }
}

fn check(stop: Stop<'_>) -> R<()> {
    if stop() {
        Err("Video outpainting cancelled".into())
    } else {
        Ok(())
    }
}

fn buffer<T: Clone>(len: usize, value: T) -> R<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Canvas allocation failed: {e}"))?;
    data.resize(len, value);
    Ok(data)
}

#[derive(Default)]
struct RenderMeter {
    cpu_workers: AtomicUsize,
    cpu_vector_calls: AtomicUsize,
    cpu_vector_samples: AtomicUsize,
    cpu_vector_backend: Mutex<Option<&'static str>>,
}

impl RenderMeter {
    fn parallel(&self, workers: usize) {
        self.cpu_workers.fetch_max(workers, Ordering::Relaxed);
    }

    fn vector(&self, backend: &'static str, samples: usize) {
        if backend == "cpu_scalar" {
            return;
        }
        self.cpu_vector_calls.fetch_add(1, Ordering::Relaxed);
        self.cpu_vector_samples
            .fetch_add(samples, Ordering::Relaxed);
        let mut selected = self
            .cpu_vector_backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if selected.is_none() {
            *selected = Some(backend);
        }
    }

    fn vector_backend(&self) -> Option<&'static str> {
        *self
            .cpu_vector_backend
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

// Share the product compute pool for bounded multicore scheduling, preserve
// deterministic input-order assembly, and keep explicit worker requests intact.
fn parallel<T: Send>(
    jobs: usize,
    requested_workers: usize,
    explicit_workers: bool,
    topology: &crate::media_pipeline::compute::ComputeTopology,
    meter: &RenderMeter,
    work: impl Fn(usize) -> R<T> + Sync,
) -> R<Vec<T>> {
    if jobs == 0 {
        return Ok(Vec::new());
    }
    let workers = if explicit_workers {
        requested_workers
    } else {
        topology.cpu_cores.max(1)
    };
    let mut items = Vec::new();
    items
        .try_reserve_exact(jobs)
        .map_err(|e| format!("Outpainting dispatch allocation failed: {e}"))?;
    items.extend(0..jobs);
    let (results, receipt) = crate::media_pipeline::compute::parallel_map_workers(
        topology,
        "video_outpainting",
        workers,
        explicit_workers,
        &items,
        |job| work(*job),
    );
    meter.parallel(receipt.threads);
    results.into_iter().collect()
}

fn mix(a: Pixel, b: Pixel, weight: f64) -> Pixel {
    std::array::from_fn(|i| {
        let x = f64::from(a[i]);
        (x + (f64::from(b[i]) - x) * weight).round() as u16
    })
}

fn error(a: Pixel, b: Pixel) -> u64 {
    (0..4).map(|i| u64::from(a[i].abs_diff(b[i]))).sum()
}

fn rgba_distance(
    a: &[Pixel],
    b: &[Pixel],
    allow_simd: bool,
    squared: bool,
    meter: &RenderMeter,
) -> u128 {
    let (rgb, backend) =
        disc_os_ffi::simd_kernels::diff_metrics_rgba16_pixels_with_backend(a, b, allow_simd);
    meter.vector(backend, a.len());
    if squared {
        rgb.sq_sum_16
            + a.iter()
                .zip(b)
                .map(|(left, right)| {
                    let delta = u128::from(left[3].abs_diff(right[3]));
                    delta * delta
                })
                .sum::<u128>()
    } else {
        rgb.abs_sum_16
            + a.iter()
                .zip(b)
                .map(|(left, right)| u128::from(left[3].abs_diff(right[3])))
                .sum::<u128>()
    }
}

/// A global, low-frequency scene model for the unseen canvas. The six-term
/// quadratic surface captures broad lighting and curvature while its measured
/// fit confidence keeps textured or moving regions under exemplar control.
#[derive(Clone, Copy)]
struct GlobalGuidance {
    coefficients: [[f64; 6]; 4],
    confidence: [f64; 4],
    width: usize,
    height: usize,
}

impl GlobalGuidance {
    fn basis(x: f64, y: f64) -> [f64; 6] {
        [1.0, x, y, x * x, x * y, y * y]
    }

    fn coordinates(x: f64, y: f64, width: usize, height: usize) -> (f64, f64) {
        let sx = width.saturating_sub(1).max(1) as f64;
        let sy = height.saturating_sub(1).max(1) as f64;
        (2.0 * x / sx - 1.0, 2.0 * y / sy - 1.0)
    }

    fn fit(
        pixels: &[Pixel],
        width: usize,
        height: usize,
        spacing: usize,
        stop: Stop<'_>,
    ) -> R<Self> {
        Self::fit_field(
            |x, y| {
                let pixel = pixels[y * width + x];
                [
                    f64::from(pixel[0]),
                    f64::from(pixel[1]),
                    f64::from(pixel[2]),
                    f64::from(pixel[3]),
                ]
            },
            width,
            height,
            spacing,
            stop,
        )
    }

    /// Fit the quadratic surface through a sampled value field. `fit` samples
    /// 16-bit pictures directly; the coarse-to-fine path samples block
    /// averages and residuals through the same deterministic solver.
    fn fit_field(
        value: impl Fn(usize, usize) -> [f64; 4] + Copy,
        width: usize,
        height: usize,
        spacing: usize,
        stop: Stop<'_>,
    ) -> R<Self> {
        let mut normal = [[0.0; 6]; 6];
        let mut rhs = [[0.0; 4]; 6];
        let mut means = [0.0; 4];
        let mut squares = [0.0; 4];
        let spacing = spacing.div_ceil(2).max(1);
        let mut samples = 0usize;
        for top in (0..height).step_by(spacing) {
            check(stop)?;
            let bottom = top.saturating_add(spacing).min(height);
            let y = top + (bottom - top - 1) / 2;
            for left in (0..width).step_by(spacing) {
                let right = left.saturating_add(spacing).min(width);
                let x = left + (right - left - 1) / 2;
                let sampled = value(x, y);
                let (x, y) = Self::coordinates(x as f64, y as f64, width, height);
                let terms = Self::basis(x, y);
                for row in 0..6 {
                    for column in 0..6 {
                        normal[row][column] += terms[row] * terms[column];
                    }
                    for channel in 0..4 {
                        rhs[row][channel] += terms[row] * sampled[channel];
                    }
                }
                for channel in 0..4 {
                    means[channel] += sampled[channel];
                    squares[channel] += sampled[channel] * sampled[channel];
                }
                samples += 1;
            }
        }
        let count = samples.max(1) as f64;
        means.iter_mut().for_each(|mean| *mean /= count);

        // A ridge smaller than one sample's least-significant squared unit
        // makes degenerate one-row and one-column images well-defined without
        // changing a full-rank fit at 16-bit sample precision.
        for (index, row) in normal.iter_mut().enumerate().skip(1) {
            row[index] += 1.0e-8;
        }
        let mut augmented = [[0.0; 10]; 6];
        for row in 0..6 {
            augmented[row][..6].copy_from_slice(&normal[row]);
            augmented[row][6..].copy_from_slice(&rhs[row]);
        }
        let mut solved =
            samples >= 6 && width.div_ceil(spacing) >= 3 && height.div_ceil(spacing) >= 3;
        for pivot in 0..6 {
            if !solved {
                break;
            }
            let best = (pivot..6).max_by(|&a, &b| {
                augmented[a][pivot]
                    .abs()
                    .total_cmp(&augmented[b][pivot].abs())
            });
            let Some(best) = best else {
                solved = false;
                break;
            };
            if augmented[best][pivot].abs() < 1.0e-12 {
                solved = false;
                break;
            }
            augmented.swap(pivot, best);
            let divisor = augmented[pivot][pivot];
            for column in pivot..10 {
                augmented[pivot][column] /= divisor;
            }
            for row in 0..6 {
                if row == pivot {
                    continue;
                }
                let factor = augmented[row][pivot];
                for column in pivot..10 {
                    augmented[row][column] -= factor * augmented[pivot][column];
                }
            }
        }

        let mut coefficients = [[0.0; 6]; 4];
        if solved {
            for term in 0..6 {
                for channel in 0..4 {
                    coefficients[channel][term] = augmented[term][6 + channel];
                }
            }
        }
        let confidence = if solved {
            let mut residual = [0.0; 4];
            for top in (0..height).step_by(spacing) {
                check(stop)?;
                let bottom = top.saturating_add(spacing).min(height);
                let y = top + (bottom - top - 1) / 2;
                for left in (0..width).step_by(spacing) {
                    let right = left.saturating_add(spacing).min(width);
                    let x = left + (right - left - 1) / 2;
                    let sampled = value(x, y);
                    let (x, y) = Self::coordinates(x as f64, y as f64, width, height);
                    let terms = Self::basis(x, y);
                    for channel in 0..4 {
                        let predicted = coefficients[channel]
                            .iter()
                            .zip(terms)
                            .map(|(coefficient, term)| coefficient * term)
                            .sum::<f64>();
                        let error = sampled[channel] - predicted;
                        residual[channel] += error * error;
                    }
                }
            }
            std::array::from_fn(|channel| {
                let variance = squares[channel] - count * means[channel] * means[channel];
                if variance <= f64::EPSILON {
                    if residual[channel] <= f64::EPSILON {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    (1.0 - residual[channel] / variance).clamp(0.0, 1.0)
                }
            })
        } else {
            [0.0; 4]
        };
        Ok(Self {
            coefficients,
            confidence,
            width,
            height,
        })
    }

    /// The coarse-to-fine global fit. A 4×4 block average carries the coarse
    /// scene plan; the full-resolution residual against that plan is fitted
    /// on top; the combined field keeps the long-range structure while
    /// following the picture more closely than one full-resolution fit. A
    /// picture too small for the block pass keeps the single full fit.
    fn fit_coarse_to_fine(
        pixels: &[Pixel],
        width: usize,
        height: usize,
        spacing: usize,
        stop: Stop<'_>,
    ) -> R<Self> {
        const BLOCK: usize = 4;
        if width < 2 * BLOCK || height < 2 * BLOCK {
            return Self::fit(pixels, width, height, spacing, stop);
        }
        let cw = width / BLOCK;
        let ch = height / BLOCK;
        let coarse = |cx: usize, cy: usize| -> [f64; 4] {
            let mut sum = [0.0; 4];
            for dy in 0..BLOCK {
                for dx in 0..BLOCK {
                    let pixel = pixels[(cy * BLOCK + dy) * width + cx * BLOCK + dx];
                    for channel in 0..4 {
                        sum[channel] += f64::from(pixel[channel]);
                    }
                }
            }
            std::array::from_fn(|channel| sum[channel] / (BLOCK * BLOCK) as f64)
        };
        let base = Self::fit_field(coarse, cw, ch, spacing.div_ceil(BLOCK).max(1), stop)?;
        let fine = Self::fit_field(
            |x, y| {
                // The coarse fit normalizes over its own (cw-1, ch-1) grid,
                // so map the full-resolution position onto that grid before
                // evaluating the plan: the internal normalization then lands
                // on the same point the fine fit normalizes to, and the two
                // coefficient sets share one basis.
                let prediction = base.at(
                    x as f64 * (cw - 1) as f64 / (width - 1).max(1) as f64,
                    y as f64 * (ch - 1) as f64 / (height - 1).max(1) as f64,
                );
                let pixel = pixels[y * width + x];
                std::array::from_fn(|channel| f64::from(pixel[channel]) - prediction[channel])
            },
            width,
            height,
            spacing,
            stop,
        )?;
        let coefficients = std::array::from_fn(|channel| {
            std::array::from_fn(|term| {
                base.coefficients[channel][term] + fine.coefficients[channel][term]
            })
        });
        let confidence = Self::measure_confidence(
            |x, y| {
                let pixel = pixels[y * width + x];
                [
                    f64::from(pixel[0]),
                    f64::from(pixel[1]),
                    f64::from(pixel[2]),
                    f64::from(pixel[3]),
                ]
            },
            width,
            height,
            spacing,
            stop,
            &coefficients,
        )?;
        Ok(Self {
            coefficients,
            confidence,
            width,
            height,
        })
    }

    /// Re-measure the R² confidence of a coefficient set against sampled
    /// picture values on the same grid the fit samples.
    fn measure_confidence(
        value: impl Fn(usize, usize) -> [f64; 4] + Copy,
        width: usize,
        height: usize,
        spacing: usize,
        stop: Stop<'_>,
        coefficients: &[[f64; 6]; 4],
    ) -> R<[f64; 4]> {
        let spacing = spacing.div_ceil(2).max(1);
        let mut means = [0.0; 4];
        let mut squares = [0.0; 4];
        let mut residual = [0.0; 4];
        let mut samples = 0usize;
        for top in (0..height).step_by(spacing) {
            check(stop)?;
            let bottom = top.saturating_add(spacing).min(height);
            let y = top + (bottom - top - 1) / 2;
            for left in (0..width).step_by(spacing) {
                let right = left.saturating_add(spacing).min(width);
                let x = left + (right - left - 1) / 2;
                let sampled = value(x, y);
                let (x, y) = Self::coordinates(x as f64, y as f64, width, height);
                let terms = Self::basis(x, y);
                for channel in 0..4 {
                    let predicted: f64 = coefficients[channel]
                        .iter()
                        .zip(terms)
                        .map(|(coefficient, term)| coefficient * term)
                        .sum();
                    let error = sampled[channel] - predicted;
                    residual[channel] += error * error;
                    means[channel] += sampled[channel];
                    squares[channel] += sampled[channel] * sampled[channel];
                }
                samples += 1;
            }
        }
        let count = samples.max(1) as f64;
        Ok(std::array::from_fn(|channel| {
            let mean = means[channel] / count;
            let variance = squares[channel] - count * mean * mean;
            if variance <= f64::EPSILON {
                if residual[channel] <= f64::EPSILON {
                    1.0
                } else {
                    0.0
                }
            } else {
                (1.0 - residual[channel] / variance).clamp(0.0, 1.0)
            }
        }))
    }

    fn at(self, x: f64, y: f64) -> [f64; 4] {
        let (x, y) = Self::coordinates(x, y, self.width, self.height);
        let terms = Self::basis(x, y);
        std::array::from_fn(|channel| {
            self.coefficients[channel]
                .iter()
                .zip(terms)
                .map(|(coefficient, term)| coefficient * term)
                .sum()
        })
    }

    fn delta(self, from: (f64, f64), to: (f64, f64)) -> [f64; 4] {
        let a = self.at(from.0, from.1);
        let b = self.at(to.0, to.1);
        std::array::from_fn(|channel| b[channel] - a[channel])
    }

    fn mean_confidence(self) -> f64 {
        self.confidence.iter().sum::<f64>() / self.confidence.len() as f64
    }
}

fn smooth(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A common local coordinate system for the four growing edges. Increasing
/// depth always points out of the picture. Vertical passes include the newly
/// quilted side strips, so the corner textures have context on both axes.
#[derive(Clone, Copy)]
struct Edge {
    base: usize,
    along: usize,
    normal: isize,
    span: usize,
    extent: usize,
    extra: usize,
}

impl Edge {
    fn at(self, t: usize, d: isize) -> usize {
        (self.base + t * self.along)
            .checked_add_signed(self.normal * d)
            .unwrap()
    }

    fn strip(
        self,
        input: &[Pixel],
        start: usize,
        size: usize,
        opt: &Settings,
        layout: Canvas,
        guidance: &GlobalGuidance,
        allow_simd: bool,
        meter: &RenderMeter,
        stop: Stop<'_>,
    ) -> R<Vec<Pixel>> {
        let mut strip = buffer(size * self.extra, [0; 4])?;
        let context = opt.patch_size.div_ceil(4).min((self.extent / 2).max(1));
        let reach = opt.patch_size.min((self.extent - context).max(1));
        // A translated donor would introduce a sawtooth on a colour ramp.
        // Test the original samples once per scan line, independently for
        // each channel. Do not infer a new slope from already clipped output.
        let mut ramps = buffer(size, [None; 4])?;
        let mut known_samples = buffer(size, [0; 4])?;
        let mut donor_samples = buffer(size, [0; 4])?;
        let support = self.extent.min(opt.patch_size.max(4));
        if support >= 4 {
            for (t, channels) in ramps.iter_mut().enumerate() {
                check(stop)?;
                let at = |d: usize| input[self.at(start + t, -(d as isize))];
                let (last, previous) = (at(1), at(2));
                for c in 0..4 {
                    let base = i64::from(last[c]);
                    let step = base - i64::from(previous[c]);
                    if (3..=support).all(|d| i64::from(at(d)[c]) == base - (d - 1) as i64 * step) {
                        channels[c] = Some((base, step));
                    }
                }
            }
        }
        let mut depth = 0;
        while depth < self.extra {
            check(stop)?;
            let run = reach.min(self.extra - depth);
            let (history, upcoming) = strip.split_at_mut(depth * size);
            let known = |t: usize, back: usize| {
                if back > depth {
                    input[self.at(start + t, depth as isize - back as isize)]
                } else {
                    history[(depth - back) * size + t]
                }
            };
            // Compare the already known overlap with candidate interiors. The
            // first candidates follow the same scan lines to continue stripes.
            let normals = (self.extent - run).saturating_sub(context) + 1;
            let tangents = self.span - size + 1;
            let count = opt.candidates.min(normals * tangents);
            let mut best = (u128::MAX, 0, 0);
            let mut state = (start as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ depth as u64;
            let mut draw = |range: usize| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((u128::from(state) * range as u128) >> 64) as usize
            };
            for i in 0..count {
                if i % 64 == 0 {
                    check(stop)?;
                }
                let (offset, distance) = if i < normals && (i == 0 || i < count.div_ceil(2)) {
                    (start, run + i)
                } else if count == normals * tangents {
                    ((start + i / normals) % tangents, run + i % normals)
                } else {
                    (draw(tangents), run + draw(normals))
                };
                let mut cost = 0u128;
                for j in 1..=context {
                    if j % 64 == 0 {
                        check(stop)?;
                    }
                    let d = (distance + j).min(self.extent);
                    for t in 0..size {
                        known_samples[t] = known(t, j);
                        donor_samples[t] = input[self.at(offset + t, -(d as isize))];
                    }
                    cost += rgba_distance(&known_samples, &donor_samples, allow_simd, true, meter);
                    if cost >= best.0 {
                        break;
                    }
                }
                if cost < best.0 {
                    best = (cost, offset, distance);
                }
                if cost == 0 {
                    break;
                }
            }
            let (_, offset, distance) = best;
            for t in 0..size {
                if t % 64 == 0 {
                    check(stop)?;
                }
                let last = known(t, 1);
                let previous = known(t, 2.min(self.extent));
                let third = known(t, 3.min(self.extent));
                let prior = input[self.at(offset + t, -((distance + 1).min(self.extent) as isize))];
                // Translate the patch by its seam residual. On a smooth ramp,
                // continue the local slope. Curvature suppresses extrapolation
                // on texture boundaries and prevents high-contrast streaks.
                let slope: [f64; 4] = std::array::from_fn(|c| {
                    let a = f64::from(last[c]) - f64::from(previous[c]);
                    let b = f64::from(previous[c]) - f64::from(third[c]);
                    let agreement = 1.0 - (a - b).abs() / (a.abs() + b.abs() + 1.0);
                    a * agreement * agreement
                });
                let edge_index = self.at(
                    start + t,
                    if depth == 0 { -1 } else { (depth - 1) as isize },
                );
                let edge_point = (
                    (edge_index % layout.width) as isize - layout.left as isize,
                    (edge_index / layout.width) as isize - layout.top as isize,
                );
                for j in 0..run {
                    let donor = input[self.at(offset + t, -((distance - j) as isize))];
                    let destination_index = self.at(start + t, (depth + j) as isize);
                    let destination_point = (
                        (destination_index % layout.width) as isize - layout.left as isize,
                        (destination_index / layout.width) as isize - layout.top as isize,
                    );
                    let global_delta = guidance.delta(
                        (edge_point.0 as f64, edge_point.1 as f64),
                        (destination_point.0 as f64, destination_point.1 as f64),
                    );
                    let corrected = std::array::from_fn(|c| {
                        let residual = f64::from(last[c]) - f64::from(prior[c]);
                        let local_trend = slope[c] * (j + 1) as f64;
                        let trend = local_trend * (1.0 - guidance.confidence[c])
                            + global_delta[c] * guidance.confidence[c];
                        let prediction = f64::from(last[c]) + trend;
                        let variation = f64::from(donor[c]) - f64::from(prior[c]);
                        let gain = (variation - local_trend).abs();
                        let local_confidence = 1.0 / (1.0 + gain / (slope[c].abs() + 1.0));
                        let confidence = local_confidence * (1.0 - guidance.confidence[c])
                            + guidance.confidence[c];
                        let shifted = f64::from(donor[c]) + residual;
                        (shifted + (prediction - shifted) * confidence).round() as u16
                    });
                    let blend = opt.blend * smooth(1.0 - j as f64 / (opt.feather.max(1) as f64));
                    let mut sample = if opt.feather == 0 {
                        donor
                    } else {
                        mix(donor, corrected, blend)
                    };
                    for (c, ramp) in ramps[t].iter().enumerate() {
                        if let Some((base, step)) = ramp {
                            let prediction = base + (depth + j + 1) as i64 * step;
                            sample[c] = prediction.clamp(0, i64::from(u16::MAX)) as u16;
                        }
                    }
                    upcoming[j * size + t] = sample;
                }
            }
            depth += run;
        }
        Ok(strip)
    }
}

fn quilt(
    canvas: &mut [Pixel],
    edges: [Edge; 2],
    layout: Canvas,
    guidance: &GlobalGuidance,
    opt: &Settings,
    topology: &crate::media_pipeline::compute::ComputeTopology,
    meter: &RenderMeter,
    stop: Stop<'_>,
) -> R<()> {
    let overlap = opt.patch_size / 3;
    let step = opt.patch_size - overlap;
    let count = |e: Edge| {
        if e.extra == 0 {
            0
        } else {
            1 + e.span.saturating_sub(opt.patch_size).div_ceil(step)
        }
    };
    let first = count(edges[0]);
    let jobs = first + count(edges[1]);
    if jobs == 0 {
        return Ok(());
    }
    let strips = parallel(
        jobs,
        opt.worker_count(),
        opt.workers != 0,
        topology,
        meter,
        |job| {
            let (edge, k) = if job < first {
                (edges[0], job)
            } else {
                (edges[1], job - first)
            };
            let start = k * step;
            let size = (edge.span - start).min(opt.patch_size);
            Ok((
                edge,
                start,
                size,
                edge.strip(
                    canvas,
                    start,
                    size,
                    opt,
                    layout,
                    guidance,
                    topology.accelerators_enabled,
                    meter,
                    stop,
                )?,
            ))
        },
    )?;
    for (edge, start, size, pixels) in strips {
        check(stop)?;
        for (j, row) in pixels.chunks_exact(size).enumerate() {
            for (t, &px) in row.iter().enumerate() {
                let idx = edge.at(start + t, j as isize);
                canvas[idx] = if start > 0 && t < overlap {
                    mix(
                        canvas[idx],
                        px,
                        smooth((t + 1) as f64 / (overlap + 1) as f64),
                    )
                } else {
                    px
                };
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    dx: isize,
    dy: isize,
    cost: f64,
}

impl Motion {
    fn key(self) -> (f64, usize) {
        (self.cost, self.dx.unsigned_abs() + self.dy.unsigned_abs())
    }
}

#[derive(Clone, Copy)]
struct Match<'a> {
    layout: Canvas,
    current: &'a [Pixel],
    neighbour: &'a [Pixel],
    opt: &'a Settings,
    allow_simd: bool,
    meter: &'a RenderMeter,
}

impl Match<'_> {
    // The grid is in source space. Only compare the intersection of both
    // views. Penalise poor coverage so that a single coincident pixel at a
    // distant corner cannot win the camera motion estimate.
    fn score(
        self,
        dx: isize,
        dy: isize,
        region: (usize, usize, usize, usize),
        step: usize,
    ) -> Motion {
        let (x, y, right, bottom) = region;
        let w = self.layout.source_width;
        let h = self.layout.source_height;
        let x0 = x.max((-dx).max(0) as usize);
        let y0 = y.max((-dy).max(0) as usize);
        let x1 = right.min(w.saturating_sub(dx.max(0) as usize)).max(x0);
        let y1 = bottom.min(h.saturating_sub(dy.max(0) as usize)).max(y0);
        let mut sum = 0u128;
        let mut count = 0u64;
        if step == 1 {
            for row in y0..y1 {
                let a = row * w + x0;
                let b = (row as isize + dy) as usize * w + (x0 as isize + dx) as usize;
                let length = x1 - x0;
                sum += rgba_distance(
                    &self.current[a..a + length],
                    &self.neighbour[b..b + length],
                    self.allow_simd,
                    false,
                    self.meter,
                );
                count += length as u64;
            }
        } else {
            for row in (y0..y1).step_by(step) {
                let a = row * w;
                let b = (row as isize + dy) as usize * w;
                for col in (x0..x1).step_by(step) {
                    sum += u128::from(error(
                        self.current[a + col],
                        self.neighbour[b + (col as isize + dx) as usize],
                    ));
                    count += 1;
                }
            }
        }
        let coverage = (x1.saturating_sub(x0) * y1.saturating_sub(y0)) as f64
            / ((right - x) * (bottom - y)) as f64;
        let cost = if count == 0 {
            f64::INFINITY
        } else {
            sum as f64 / (count as f64 * 3.0 * 65535.0 * coverage)
        };
        Motion { dx, dy, cost }
    }

    fn limits(self) -> (isize, isize) {
        let c = self.layout;
        (
            self.opt.search_radius.min(c.source_width - 1) as isize,
            self.opt.search_radius.min(c.source_height - 1) as isize,
        )
    }

    fn global(self, stop: Stop<'_>) -> R<Motion> {
        let c = self.layout;
        let area = (0, 0, c.source_width, c.source_height);
        let spacing = c
            .source_width
            .min(c.source_height)
            .div_ceil(self.opt.patch_size);
        let (rx, ry) = self.limits();
        let mut best = self.score(0, 0, area, spacing);
        if best.cost == 0.0 {
            return Ok(best);
        }
        // Search the full displacement window for typical pans. Larger
        // searches use successively finer lattices around the best match.
        let mut step = (rx.max(ry) as usize / self.opt.patch_size).max(1);
        let mut bounds = (-rx, rx, -ry, ry);
        loop {
            for dy in (bounds.2..=bounds.3).step_by(step) {
                check(stop)?;
                for dx in (bounds.0..=bounds.1).step_by(step) {
                    let m = self.score(dx, dy, area, spacing);
                    if m.key() < best.key() {
                        best = m;
                    }
                }
            }
            if step == 1 {
                return Ok(best);
            }
            let d = step as isize;
            bounds = (
                (best.dx - d).max(-rx),
                (best.dx + d).min(rx),
                (best.dy - d).max(-ry),
                (best.dy + d).min(ry),
            );
            step = step.div_ceil(2);
        }
    }

    // Refine the camera estimate near the visible boundary. Prefer the
    // coherent camera field in flat regions and reject occluded blocks.
    fn local(self, x: usize, y: usize, global: Motion) -> Motion {
        let c = self.layout;
        let p = self.opt.patch_size;
        let region = (
            x.saturating_sub(p),
            y.saturating_sub(p),
            x.saturating_add(p).min(c.source_width),
            y.saturating_add(p).min(c.source_height),
        );
        let mut best = self.score(global.dx, global.dy, region, 1);
        if best.cost == 0.0 {
            return best;
        }
        let (rx, ry) = self.limits();
        let mut step = (p.min(rx.max(ry) as usize) / 2).max(1) as isize;
        loop {
            let center = best;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    let u = (center.dx + dx).clamp(-rx, rx);
                    let v = (center.dy + dy).clamp(-ry, ry);
                    let m = self.score(u, v, region, 1);
                    if m.cost < best.cost {
                        best = m;
                    }
                }
            }
            if step == 1 {
                break;
            }
            step = (step + 1) / 2;
        }
        best
    }
}

#[derive(Default, Debug)]
pub struct Metrics {
    pub revealed_pixels: u64,
    pub propagated_pixels: u64,
    pub excluded_neighbours: usize,
    pub cpu_workers: usize,
    pub cpu_vector_backend: Option<&'static str>,
    pub cpu_vector_calls: usize,
    pub cpu_vector_samples: usize,
    pub cpu_vector_accelerators_enabled: bool,
    pub global_guidance_confidence: f64,
    /// Reference frames drawn from outside the local temporal window.
    pub long_range_references: usize,
    /// Motion-aligned absolute error against the previous picture's canvas,
    /// summed over the extended region. Divide by `long_range_error_samples`
    /// for the mean; zero samples leave the consistency error at zero.
    pub long_range_error_sum: f64,
    pub long_range_error_samples: u64,
    /// What the accelerator dispatch path actually did for this render.
    pub accelerator: AcceleratorReceipt,
}

/// The honest record of one accelerator dispatch decision. A dispatched
/// device names itself and the bytes it moved; a deterministic CPU fallback
/// says why the device did not run.
#[derive(Clone, Debug)]
pub struct AcceleratorReceipt {
    /// The preference the operation requested.
    pub requested: &'static str,
    /// The device that ran the operation, `cpu:0` when the CPU ran it.
    pub device_id: String,
    /// `gpu`, `npu` or `cpu`/`simd` for the deterministic path.
    pub backend: String,
    /// The device name, or the deterministic path's name.
    pub device_name: String,
    /// How many devices of the chosen backend the probe found.
    pub device_count: usize,
    /// Bytes moved between host and device; zero on unified memory.
    pub transfer_bytes: u64,
    /// True when a device ran the operation.
    pub dispatch_used: bool,
    /// True when the deterministic CPU path completed instead.
    pub fallback: bool,
    /// Why the dispatch landed where it did.
    pub reason: String,
}

impl Default for AcceleratorReceipt {
    fn default() -> Self {
        Self {
            requested: "auto",
            device_id: "cpu:0".to_owned(),
            backend: "cpu".to_owned(),
            device_name: "deterministic CPU".to_owned(),
            device_count: 0,
            transfer_bytes: 0,
            dispatch_used: false,
            fallback: false,
            reason: String::new(),
        }
    }
}

struct Reference<'a> {
    pair: Match<'a>,
    motion: Motion,
    distance: usize,
    previous: bool,
}

impl Settings {
    fn confidence(&self, cost: f64) -> f64 {
        if cost == 0.0 {
            1.0
        } else if cost >= self.scene_cut_threshold {
            0.0
        } else {
            1.0 - smooth(cost / self.scene_cut_threshold)
        }
    }

    fn temporal(
        &self,
        c: Canvas,
        canvas: &mut [Pixel],
        frames: &[(usize, &[Pixel])],
        center: usize,
        prior: Option<&[Pixel]>,
        topology: &crate::media_pipeline::compute::ComputeTopology,
        meter: &RenderMeter,
        stop: Stop<'_>,
    ) -> R<Metrics> {
        let mut stats = Metrics::default();
        let center_frame = frames
            .iter()
            .find(|(g, _)| *g == center)
            .map(|(_, frame)| *frame)
            .ok_or_else(|| "Frame window does not match the canvas".to_owned())?;
        // Whole-clip reference selection: every stride-th picture of the
        // source is a candidate beyond the short local window, so semantic
        // content can stay consistent across the entire timeline instead of
        // only across a few adjacent frames. Scene-cut confidence still
        // breaks the reference chain where the story changes.
        let stride = self.long_range_stride.max(1);
        let mut pairs: Vec<(usize, Match)> = frames
            .iter()
            .filter(|(g, _)| {
                *g != center
                    && (g.abs_diff(center) <= self.radius()
                        || (self.long_range
                            && self.temporal_strength > 0.0
                            && *g % stride == stride / 2))
            })
            .map(|(g, other)| {
                (
                    *g,
                    Match {
                        layout: c,
                        current: center_frame,
                        neighbour: other,
                        opt: self,
                        allow_simd: topology.accelerators_enabled,
                        meter,
                    },
                )
            })
            .collect();
        pairs.sort_by_key(|(g, _)| *g);
        if pairs.is_empty() {
            return Ok(stats);
        }
        let motions = parallel(
            pairs.len(),
            self.worker_count(),
            self.workers != 0,
            topology,
            meter,
            |i| pairs[i].1.global(stop),
        )?;
        let mut refs = Vec::new();
        for past in [true, false] {
            let mut side = pairs
                .iter()
                .zip(&motions)
                .filter(|((g, _), _)| (*g < center) == past)
                .collect::<Vec<_>>();
            if past {
                side.reverse();
            }
            for ((g, pair), &motion) in side {
                if self.confidence(motion.cost) == 0.0 {
                    break;
                }
                refs.push(Reference {
                    pair: *pair,
                    motion,
                    distance: g.abs_diff(center),
                    previous: past && *g + 1 == center,
                });
            }
        }
        stats.long_range_references = refs.iter().filter(|r| r.distance > self.radius()).count();
        stats.excluded_neighbours = pairs.len() - refs.len();
        if refs.is_empty() {
            return Ok(stats);
        }
        // Cache the motion of each boundary patch once, even for very wide extensions.
        let p = self.patch_size;
        let cols = c.source_width.div_ceil(p);
        let rows = c.source_height.div_ceil(p);
        let mut blocks = Vec::new();
        for by in 0..rows {
            if by == 0 || by + 1 == rows {
                blocks.extend((0..cols).map(|bx| (bx, by)));
            } else {
                blocks.push((0, by));
                if cols > 1 {
                    blocks.push((cols - 1, by));
                }
            }
        }
        let offsets = parallel(
            blocks.len(),
            self.worker_count(),
            self.workers != 0,
            topology,
            meter,
            |i| {
                check(stop)?;
                let (bx, by) = blocks[i];
                let x = (bx * p + p / 2).min(c.source_width - 1);
                let y = (by * p + p / 2).min(c.source_height - 1);
                Ok(refs
                    .iter()
                    .map(|r| r.pair.local(x, y, r.motion))
                    .collect::<Vec<_>>())
            },
        )?;
        let mut index = std::collections::BTreeMap::new();
        for (pos, field) in blocks.into_iter().zip(offsets) {
            index.insert(pos, field);
        }
        let strips = parallel(
            c.height,
            self.worker_count(),
            self.workers != 0,
            topology,
            meter,
            |row| {
                check(stop)?;
                let y = row as isize - c.top as isize;
                let by = (y.clamp(0, c.source_height as isize - 1) as usize) / p;
                let mut results = Vec::new();
                for col in 0..c.width {
                    if c.inside(col, row) {
                        continue;
                    }
                    let x = col as isize - c.left as isize;
                    let bx = (x.clamp(0, c.source_width as isize - 1) as usize) / p;
                    let field = &index[&(bx, by)];
                    let mut seen = [0.0; 4];
                    let mut total = 0.0;
                    let mut confidence = 0.0_f64;
                    let mut history = None;
                    for (r, m) in refs.iter().zip(field) {
                        let trust = self.confidence(m.cost);
                        if trust == 0.0 {
                            continue;
                        }
                        let (u, v) = (x + m.dx, y + m.dy);
                        if (0..c.source_width as isize).contains(&u)
                            && (0..c.source_height as isize).contains(&v)
                        {
                            let observed =
                                r.pair.neighbour[v as usize * c.source_width + u as usize];
                            let weight = trust / r.distance as f64;
                            for i in 0..4 {
                                seen[i] += f64::from(observed[i]) * weight;
                            }
                            total += weight;
                            confidence = confidence.max(trust);
                        } else if r.previous {
                            if let Some(old) = prior {
                                let (px, py) = (u + c.left as isize, v + c.top as isize);
                                if (0..c.width as isize).contains(&px)
                                    && (0..c.height as isize).contains(&py)
                                {
                                    history =
                                        Some((old[py as usize * c.width + px as usize], trust));
                                }
                            }
                        }
                    }
                    let at = row * c.width + col;
                    let current = canvas[at];
                    if total > 0.0 {
                        results.push((
                            at,
                            mix(
                                current,
                                seen.map(|s| (s / total).round() as u16),
                                self.temporal_strength * confidence,
                            ),
                            true,
                        ));
                    } else if let Some((old, trust)) = history {
                        // A finite window's worth of history, with a fresh spatial
                        // contribution on every picture (no indefinite freeze).
                        let weight = refs.len() as f64 / (refs.len() + 1) as f64;
                        results.push((
                            at,
                            mix(current, old, self.temporal_strength * trust * weight),
                            false,
                        ));
                    }
                }
                Ok(results)
            },
        )?;
        for (at, value, revealed) in strips.into_iter().flatten() {
            canvas[at] = value;
            if revealed {
                stats.revealed_pixels += 1;
            } else {
                stats.propagated_pixels += 1;
            }
        }
        // Long-range consistency measure: compare the extended region against
        // the previous picture's canvas at the motion-aligned location. A
        // lower mean error means the synthesis stays closer to what the
        // timeline already shows, which is what whole-clip references exist
        // to protect.
        if let Some(old) = prior {
            if let Some(r) = refs
                .iter()
                .find(|r| r.previous && self.confidence(r.motion.cost) > 0.0)
            {
                let mut sum = 0.0;
                let mut samples = 0u64;
                for row in (0..c.height).step_by(2) {
                    check(stop)?;
                    for col in (0..c.width).step_by(2) {
                        if c.inside(col, row) {
                            continue;
                        }
                        let u = col as isize + r.motion.dx;
                        let v = row as isize + r.motion.dy;
                        if (0..c.width as isize).contains(&u)
                            && (0..c.height as isize).contains(&v)
                        {
                            let aligned = old[v as usize * c.width + u as usize];
                            let current = canvas[row * c.width + col];
                            for channel in 0..4 {
                                sum += (f64::from(current[channel])
                                    - f64::from(aligned[channel]))
                                    .abs();
                                samples += 1;
                            }
                        }
                    }
                }
                stats.long_range_error_sum = sum;
                stats.long_range_error_samples = samples;
            }
        }
        Ok(stats)
    }

    /// Input frames are chronological, with `center` identifying the frame to
    /// extend. All four channels retain their full original precision.
    pub fn render(
        &self,
        width: usize,
        height: usize,
        frames: &[&[Pixel]],
        center: usize,
        previous_canvas: Option<&[Pixel]>,
        stop: Stop<'_>,
    ) -> R<(Vec<Pixel>, Metrics)> {
        let topology =
            crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
        self.render_with_topology(
            width,
            height,
            frames,
            center,
            previous_canvas,
            &topology,
            stop,
        )
    }

    /// Render with the already measured operation topology. Media adapters
    /// can share one topology across every frame rather than rediscovering it.
    /// Frames are indexed by their position in this slice; the whole-clip
    /// form is [`Settings::render_with_context`].
    pub fn render_with_topology(
        &self,
        width: usize,
        height: usize,
        frames: &[&[Pixel]],
        center: usize,
        previous_canvas: Option<&[Pixel]>,
        topology: &crate::media_pipeline::compute::ComputeTopology,
        stop: Stop<'_>,
    ) -> R<(Vec<Pixel>, Metrics)> {
        let context: Vec<(usize, &[Pixel])> =
            frames.iter().enumerate().map(|(index, frame)| (index, *frame)).collect();
        self.render_with_context(
            width,
            height,
            &context,
            center,
            previous_canvas,
            topology,
            stop,
        )
    }

    /// Render a frame identified by its whole-clip index. `frames` carries
    /// (global index, pixels) pairs so the temporal path can select whole-clip
    /// references by their real timeline positions rather than by window
    /// slots. The centre frame owns the source pixels; neighbours only supply
    /// motion and reference evidence.
    pub fn render_with_context(
        &self,
        width: usize,
        height: usize,
        frames: &[(usize, &[Pixel])],
        center: usize,
        previous_canvas: Option<&[Pixel]>,
        topology: &crate::media_pipeline::compute::ComputeTopology,
        stop: Stop<'_>,
    ) -> R<(Vec<Pixel>, Metrics)> {
        check(stop)?;
        let meter = RenderMeter::default();
        let c = self.canvas(width, height)?;
        let len = c.len()?;
        if !frames.iter().any(|(index, _)| *index == center)
            || frames.iter().any(|(_, f)| f.len() != width * height)
            || previous_canvas.is_some_and(|f| f.len() != len)
        {
            return Err("Frame window does not match the canvas".into());
        }
        let center_frame = frames
            .iter()
            .find(|(index, _)| *index == center)
            .map(|(_, frame)| *frame)
            .expect("the centre frame was checked above");
        let guidance = if self.coarse_to_fine {
            GlobalGuidance::fit_coarse_to_fine(center_frame, width, height, self.patch_size, stop)?
        } else {
            GlobalGuidance::fit(center_frame, width, height, self.patch_size, stop)?
        };
        let mut out = buffer(len, [0; 4])?;
        let origin = c.top * c.width + c.left;
        for (y, row) in center_frame.chunks_exact(width).enumerate() {
            let at = origin + y * c.width;
            out[at..at + width].copy_from_slice(row);
        }
        let sides = Edge {
            base: origin.saturating_sub(1),
            along: c.width,
            normal: -1,
            span: height,
            extent: width,
            extra: c.left,
        };
        quilt(
            &mut out,
            [
                sides,
                Edge {
                    base: origin + width,
                    normal: 1,
                    extra: c.width - c.left - width,
                    ..sides
                },
            ],
            c,
            &guidance,
            self,
            topology,
            &meter,
            stop,
        )?;
        let ends = Edge {
            base: c.top.saturating_sub(1) * c.width,
            along: 1,
            normal: -(c.width as isize),
            span: c.width,
            extent: height,
            extra: c.top,
        };
        quilt(
            &mut out,
            [
                ends,
                Edge {
                    base: (c.top + height) * c.width,
                    normal: c.width as isize,
                    extra: c.height - c.top - height,
                    ..ends
                },
            ],
            c,
            &guidance,
            self,
            topology,
            &meter,
            stop,
        )?;
        let (prior, receipt) = self.dispatch_history(c, previous_canvas, stop)?;
        let mut stats = self.temporal(
            c,
            &mut out,
            frames,
            center,
            prior.as_deref(),
            topology,
            &meter,
            stop,
        )?;
        stats.accelerator = receipt;
        if !self.protect_source && self.feather > 0 && self.blend > 0.0 {
            for y in 0..height {
                check(stop)?;
                for x in 0..width {
                    let at = origin + y * c.width + x;
                    let mut nearest = (usize::MAX, at);
                    if c.left > 0 {
                        nearest = nearest.min((x, at - x - 1));
                    }
                    if c.left + width < c.width {
                        nearest = nearest.min((width - 1 - x, at + width - x));
                    }
                    if c.top > 0 {
                        nearest = nearest.min((y, at - (y + 1) * c.width));
                    }
                    if c.top + height < c.height {
                        nearest = nearest.min((height - 1 - y, at + (height - y) * c.width));
                    }
                    if nearest.0 < self.feather {
                        let weight =
                            self.blend * smooth(1.0 - nearest.0 as f64 / self.feather as f64) / 2.0;
                        out[at] = mix(out[at], out[nearest.1], weight);
                    }
                }
            }
        }
        check(stop)?;
        stats.cpu_workers = meter.cpu_workers.load(Ordering::Relaxed);
        stats.cpu_vector_backend = meter.vector_backend();
        stats.cpu_vector_calls = meter.cpu_vector_calls.load(Ordering::Relaxed);
        stats.cpu_vector_samples = meter.cpu_vector_samples.load(Ordering::Relaxed);
        stats.cpu_vector_accelerators_enabled = topology.accelerators_enabled;
        stats.global_guidance_confidence = guidance.mean_confidence();
        Ok((out, stats))
    }

    /// The deterministic zero-padded 3×3 box average at one canvas position.
    /// This is the reference every device result is verified against.
    fn box_reference(c: Canvas, prior: &[Pixel], at: usize) -> [f64; 4] {
        let (row, col) = (at / c.width, at % c.width);
        let mut sum = [0.0; 4];
        let mut count = 0.0;
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let x = col as i32 + dx;
                let y = row as i32 + dy;
                if (0..c.width as i32).contains(&x) && (0..c.height as i32).contains(&y) {
                    let pixel = prior[y as usize * c.width + x as usize];
                    for channel in 0..4 {
                        sum[channel] += f64::from(pixel[channel]);
                    }
                    count += 1.0;
                }
            }
        }
        std::array::from_fn(|channel| sum[channel] / count)
    }

    /// Smooth the history canvas with the deterministic reference, keeping the
    /// source region untouched so the operation can never rewrite the picture
    /// the timeline already owns.
    fn smooth_history(c: Canvas, prior: &[Pixel]) -> Vec<Pixel> {
        let mut out = prior.to_vec();
        for at in 0..c.width * c.height {
            let (row, col) = (at / c.width, at % c.width);
            if c.inside(col, row) {
                continue;
            }
            let reference = Self::box_reference(c, prior, at);
            out[at] = std::array::from_fn(|channel| reference[channel].round() as u16);
        }
        out
    }

    /// Smooth the history canvas through the preferred accelerator. A device
    /// runs a verified 3×3 box convolution on the whole-clip reference data;
    /// when no device can take the operation, the deterministic CPU reference
    /// completes it and the receipt says exactly why. Tensors are scaled to
    /// the device's binary16-safe range before dispatch and scaled back after
    /// the readback, so the same picture reaches either path.
    fn dispatch_history(
        &self,
        c: Canvas,
        prior: Option<&[Pixel]>,
        stop: Stop<'_>,
    ) -> R<(Option<Vec<Pixel>>, AcceleratorReceipt)> {
        let mut receipt = AcceleratorReceipt {
            requested: self.accelerator.key(),
            ..AcceleratorReceipt::default()
        };
        let Some(old) = prior else {
            receipt.reason = "There is no history canvas to dispatch".into();
            return Ok((None, receipt));
        };
        if self.radius() == 0 {
            receipt.reason = "Temporal propagation is off; the history canvas is unused".into();
            return Ok((Some(old.to_vec()), receipt));
        }
        let cpu = Self::smooth_history(c, old);
        match self.accelerator {
            AcceleratorMode::Cpu => {
                receipt.backend = "cpu".into();
                receipt.reason = "cpu mode runs the deterministic CPU path".into();
                return Ok((Some(cpu), receipt));
            }
            AcceleratorMode::Simd => {
                receipt.backend = "simd".into();
                receipt.reason = "simd mode runs the CPU vector kernels".into();
                return Ok((Some(cpu), receipt));
            }
            AcceleratorMode::Auto | AcceleratorMode::Gpu | AcceleratorMode::Npu => {}
        }
        if crate::halftone_print::gpu_masked_by_env() {
            receipt.fallback = true;
            receipt.reason = "GPU devices are masked by the environment".into();
            return Ok((Some(cpu), receipt));
        }
        let report = match self.accelerator {
            AcceleratorMode::Gpu => disc_os_ffi::compute::probe_gpu_only(),
            _ => disc_os_ffi::compute::probe(),
        };
        check(stop)?;
        let want = match self.accelerator {
            AcceleratorMode::Gpu => "gpu",
            AcceleratorMode::Npu => "npu",
            _ => "",
        };
        let acceptable = |backend: &str| want.is_empty() || backend == want;
        let policy = crate::memory_budget::shared_system_policy();
        let capacity = policy.capacity.accelerator_total;
        let budget = if policy.mode.is_yolo() {
            u64::MAX
        } else if policy.accelerator_ceiling() < capacity {
            policy.accelerator_ceiling()
        } else {
            capacity
        };
        let device_count = report.devices.iter().filter(|d| acceptable(&d.backend)).count();
        let Some(device) = report.devices.iter().find(|device| {
            acceptable(&device.backend) && device.dedicated_bytes.unwrap_or(0) <= budget
        }) else {
            receipt.fallback = true;
            let label = if want.is_empty() { "gpu or npu" } else { want };
            receipt.reason = if device_count == 0 {
                format!("No {label} device is present or verified")
            } else {
                format!("No {label} device fits the memory budget")
            };
            return Ok((Some(cpu), receipt));
        };
        let id = format!("{}:{}", device.backend, device.id);
        let len = c.width * c.height;
        let input_len = len * 4;
        // Scale to the device's binary16-safe range: 16-bit pictures exceed
        // the device carry, [0, 1] does not.
        let mut input = vec![0.0f32; input_len];
        for (index, pixel) in old.iter().enumerate() {
            for channel in 0..4 {
                input[channel * len + index] = f64::from(pixel[channel]) as f32 / 65535.0;
            }
        }
        // A 3×3 box that keeps each channel: the deterministic smoothing the
        // readback is verified against.
        let mut weights = [0.0f32; 4 * 4 * 9];
        for output in 0..4 {
            for input_channel in 0..4 {
                if input_channel == output {
                    for tap in 0..9 {
                        weights[output * 36 + input_channel * 9 + tap] = 1.0 / 9.0;
                    }
                }
            }
        }
        struct RestoreDevice(Option<String>);
        impl Drop for RestoreDevice {
            fn drop(&mut self) {
                disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
            }
        }
        let _restore =
            RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
        let output = disc_os_ffi::compute::convolve(
            device.backend == "npu",
            &input,
            c.width,
            c.height,
            4,
            4,
            &weights,
        );
        let output = match output {
            Ok(output) => output,
            Err(fault) => {
                receipt.fallback = true;
                receipt.reason = format!("The device convolution failed: {fault}");
                return Ok((Some(cpu), receipt));
            }
        };
        let step = (len / 64).max(1);
        let diverged = output.len() != input_len
            || output.iter().any(|value| !value.is_finite())
            || (0..len).step_by(step).any(|index| {
                let reference = Self::box_reference(c, old, index);
                (0..4).any(|channel| {
                    (f64::from(output[channel * len + index]) - reference[channel] / 65535.0)
                        .abs()
                        > 2e-3 + 2e-3 * reference[channel].abs() / 65535.0
                })
            });
        if diverged {
            receipt.fallback = true;
            receipt.reason =
                "The device readback diverged from the deterministic reference".into();
            return Ok((Some(cpu), receipt));
        }
        let unified = device.dedicated_bytes.unwrap_or(0) == 0;
        let transferred = if unified {
            0
        } else {
            ((input_len + len) * std::mem::size_of::<f32>()) as u64
        };
        let lease = match crate::memory_budget::reserve_dispatch(
            &policy,
            len as u64 * std::mem::size_of::<f32>() as u64,
            None,
        ) {
            Ok(lease) => lease,
            Err(fault) => {
                receipt.fallback = true;
                receipt.reason =
                    format!("The dispatch budget refused the device readback: {fault}");
                return Ok((Some(cpu), receipt));
            }
        };
        let mut smoothed = cpu;
        for at in 0..len {
            let (row, col) = (at / c.width, at % c.width);
            if c.inside(col, row) {
                continue;
            }
            smoothed[at] = std::array::from_fn(|channel| {
                (output[channel * len + at] * 65535.0).round().clamp(0.0, 65535.0) as u16
            });
        }
        receipt.backend = device.backend.clone();
        receipt.device_name = format!("{} ({})", device.name, id);
        receipt.device_id = id;
        receipt.device_count = device_count;
        receipt.transfer_bytes = transferred;
        receipt.dispatch_used = true;
        receipt.reason = "The device box smoothing matched the deterministic reference".into();
        drop(lease);
        Ok((Some(smoothed), receipt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panorama(left: usize) -> Vec<Pixel> {
        (0..24 * 12)
            .map(|i| {
                let (x, y) = (left + i % 24, i / 24);
                [
                    ((x * 13231 + y * 7291) % 65536) as u16,
                    (x * 1307) as u16,
                    (y * 4444) as u16,
                    65535,
                ]
            })
            .collect()
    }

    #[test]
    fn aspect_is_reduced_and_covering_with_directional_placement() {
        let mut opt = Settings {
            aspect_ratio: Some((32, 18)),
            vertical: Extension::Before,
            horizontal: Extension::After,
            ..Settings::default()
        };
        let c = opt.canvas(31, 15).unwrap();
        assert_eq!((c.width, c.height, c.left, c.top), (32, 18, 0, 3));
        opt.width = Some(32);
        assert!(opt.canvas(31, 15).is_err());
        opt.aspect_ratio = None;
        assert!(opt.canvas(33, 10).is_err());
        assert!(opt.canvas(32, 10).is_err());
        opt.width = Some(u32::MAX);
        opt.height = Some(u32::MAX);
        assert!(opt.canvas(1, 1).is_err());
    }

    #[test]
    fn pan_recovers_observations_from_both_directions_and_rejects_cuts() {
        let opt = Settings {
            width: Some(30),
            workers: 3,
            search_radius: 5,
            patch_size: 6,
            ..Settings::default()
        };
        let (a, b, c) = (panorama(0), panorama(3), panorama(6));
        let (pixels, stats) = opt
            .render(24, 12, &[&a, &b, &c], 1, None, &|| false)
            .unwrap();
        assert_eq!(stats.revealed_pixels, 6 * 12);
        for y in 0..12 {
            assert_eq!(&pixels[y * 30..y * 30 + 3], &a[y * 24..y * 24 + 3]);
            assert_eq!(
                &pixels[y * 30 + 27..y * 30 + 30],
                &c[y * 24 + 21..y * 24 + 24]
            );
        }
        let cut = vec![[65535; 4]; 24 * 12];
        let (alone, _) = opt.render(24, 12, &[&b], 0, None, &|| false).unwrap();
        let (after, stats) = opt
            .render(24, 12, &[&a, &cut, &b], 2, Some(&pixels), &|| false)
            .unwrap();
        assert_eq!(after, alone);
        assert_eq!(stats.excluded_neighbours, 2);
    }

    #[test]
    fn temporal_prior_is_warped_only_outside_source_and_can_be_disabled() {
        let mut opt = Settings {
            width: Some(40),
            workers: 2,
            search_radius: 4,
            ..Settings::default()
        };
        let (a, b) = (panorama(0), panorama(3));
        let old = vec![[65535; 4]; 40 * 12];
        let (out, stats) = opt
            .render(24, 12, &[&a, &b], 1, Some(&old), &|| false)
            .unwrap();
        assert!(stats.propagated_pixels > 0 && stats.revealed_pixels > 0);
        opt.temporal_strength = 0.0;
        let (spatial, stats) = opt
            .render(24, 12, &[&a, &b], 1, Some(&old), &|| false)
            .unwrap();
        assert_eq!(stats.propagated_pixels + stats.revealed_pixels, 0);
        assert_ne!(out, spatial);
        for y in 0..12 {
            assert_eq!(&out[40 * y + 8..40 * y + 32], &b[y * 24..y * 24 + 24]);
        }
    }

    #[test]
    fn protected_samples_and_corners_are_independent_of_worker_count() {
        let input = panorama(2);
        let mut opt = Settings {
            width: Some(67),
            height: Some(39),
            workers: 1,
            patch_size: 5,
            feather: 2,
            ..Settings::default()
        };
        let run = |s: &Settings| s.render(24, 12, &[&input], 0, None, &|| false).unwrap().0;
        let single = run(&opt);
        assert!(single.iter().all(|p| p[3] == 65535));
        let c = opt.canvas(24, 12).unwrap();
        for y in 0..12 {
            let origin = (c.top + y) * 67 + c.left;
            assert_eq!(&single[origin..origin + 24], &input[y * 24..y * 24 + 24]);
        }
        opt.workers = 37;
        assert_eq!(opt.worker_count(), 37);
        assert_eq!(single, run(&opt));
        opt.workers = 2;
        opt.protect_source = false;
        let blended = run(&opt);
        assert_ne!(blended, single);
        for y in 2..10 {
            let start = (c.top + y) * 67 + c.left + 2;
            assert_eq!(blended[start..start + 20], single[start..start + 20]);
        }
        opt.protect_source = true;
        opt.blend = 0.0;
        assert_ne!(single, run(&opt));
    }

    #[test]
    fn smooth_gradients_continue_through_multiple_patches_and_corners() {
        let opt = Settings {
            width: Some(53),
            height: Some(42),
            workers: 3,
            patch_size: 6,
            ..Settings::default()
        };
        let c = opt.canvas(14, 13).unwrap();
        let ramp = |x: usize, y: usize| {
            [
                (x * 251 + y * 397) as u16,
                (49152 - x * 709) as u16,
                (y * 1025) as u16,
                65535,
            ]
        };
        let input: Vec<_> = (0..14 * 13)
            .map(|i| ramp(i % 14 + c.left, i / 14 + c.top))
            .collect();
        let (pixels, _) = opt.render(14, 13, &[&input], 0, None, &|| false).unwrap();
        for (i, &pixel) in pixels.iter().enumerate() {
            assert_eq!(pixel, ramp(i % c.width, i / c.width));
        }
    }

    #[test]
    fn global_quadratic_guidance_preserves_curved_fields_across_large_margins() {
        let width = 16;
        let height = 12;
        let field = |x: f64, y: f64| {
            let nx = 2.0 * x / (width - 1) as f64 - 1.0;
            let ny = 2.0 * y / (height - 1) as f64 - 1.0;
            [
                (30_000.0 + 7_000.0 * nx + 2_500.0 * nx * nx + 5_000.0 * ny - 1_200.0 * nx * ny
                    + 1_600.0 * ny * ny)
                    .round() as u16,
                (28_000.0 - 4_000.0 * nx + 1_300.0 * nx * nx - 6_000.0 * ny
                    + 800.0 * nx * ny
                    + 1_100.0 * ny * ny)
                    .round() as u16,
                (25_000.0 + 2_000.0 * nx - 1_000.0 * nx * nx + 3_500.0 * ny + 1_500.0 * nx * ny
                    - 900.0 * ny * ny)
                    .round() as u16,
                65_535,
            ]
        };
        let source = (0..width * height)
            .map(|index| field((index % width) as f64, (index / width) as f64))
            .collect::<Vec<_>>();
        let settings = Settings {
            width: Some(56),
            height: Some(40),
            workers: 1,
            patch_size: 4,
            candidates: 24,
            blend: 1.0,
            feather: usize::MAX,
            ..Settings::default()
        };
        let layout = settings.canvas(width, height).unwrap();
        let guidance =
            GlobalGuidance::fit(&source, width, height, settings.patch_size, &|| false).unwrap();
        assert!(guidance.confidence[..3].iter().all(|&score| score > 0.999));
        let (output, metrics) = settings
            .render(width, height, &[&source], 0, None, &|| false)
            .unwrap();
        assert!(metrics.global_guidance_confidence > 0.74);
        for y in 0..layout.height {
            for x in 0..layout.width {
                let expected = field(
                    (x as isize - layout.left as isize) as f64,
                    (y as isize - layout.top as isize) as f64,
                );
                let actual = output[y * layout.width + x];
                for channel in 0..3 {
                    assert!(
                        actual[channel].abs_diff(expected[channel]) <= 8,
                        "channel {channel} at {x},{y}: {} != {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn global_guidance_reduces_its_weight_for_texture_without_a_scene_wide_field() {
        let width = 64;
        let height = 48;
        let texture = (0..width * height)
            .map(|index| {
                let x = index % width;
                let y = index / width;
                let channel = |salt: u64| {
                    let mut value = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                        ^ salt;
                    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    (value ^ (value >> 31)) as u16
                };
                [channel(1), channel(2), channel(3), channel(4)]
            })
            .collect::<Vec<_>>();
        let guidance = GlobalGuidance::fit(&texture, width, height, 16, &|| false).unwrap();
        assert!(guidance.mean_confidence() < 0.2);
    }

    #[test]
    fn global_guidance_observes_cancellation_during_fit() {
        let input = panorama(0);
        let settings = Settings {
            width: Some(40),
            patch_size: 2,
            ..Settings::default()
        };
        let checks = AtomicUsize::new(0);
        let stop = || checks.fetch_add(1, Ordering::Relaxed) >= 2;
        let error = settings
            .render(24, 12, &[&input], 0, None, &stop)
            .unwrap_err();
        assert!(error.contains("cancelled"));
    }

    #[test]
    fn render_receipt_reports_actual_cpu_vector_and_worker_execution() {
        let settings = Settings {
            width: Some(72),
            workers: 3,
            patch_size: 4,
            candidates: 16,
            ..Settings::default()
        };
        let first = panorama(0);
        let second = panorama(2);
        let topology = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            true,
        );
        let (_, metrics) = settings
            .render_with_topology(24, 12, &[&first, &second], 0, None, &topology, &|| false)
            .unwrap();
        assert!(metrics.cpu_workers > 0);
        assert_eq!(metrics.cpu_workers, settings.workers);
        if let Some(backend) = metrics.cpu_vector_backend {
            assert_ne!(backend, "cpu_scalar");
            assert!(metrics.cpu_vector_calls > 0);
            assert!(metrics.cpu_vector_samples > 0);
        } else {
            assert_eq!(metrics.cpu_vector_calls, 0);
            assert_eq!(metrics.cpu_vector_samples, 0);
        }
        let cpu_only = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );
        let (_, fallback) = settings
            .render_with_topology(24, 12, &[&first, &second], 0, None, &cpu_only, &|| false)
            .unwrap();
        assert!(!fallback.cpu_vector_accelerators_enabled);
        assert_eq!(fallback.cpu_vector_backend, None);
        assert_eq!(fallback.cpu_vector_calls, 0);
        assert!(fallback.cpu_workers > 0);
    }

    #[test]
    fn large_search_and_patch_sizes_use_the_available_motion_support() {
        let opt = Settings {
            width: Some(26),
            workers: 1,
            patch_size: usize::MAX,
            search_radius: usize::MAX,
            ..Settings::default()
        };
        let current = panorama(3);
        let mut neighbour = panorama(4);
        for p in &mut neighbour {
            p[0] ^= 1;
        }
        let (_, stats) = opt
            .render(24, 12, &[&current, &neighbour], 0, None, &|| false)
            .unwrap();
        assert_eq!(stats.revealed_pixels, 12);
    }

    #[test]
    fn small_sources_and_large_patches_do_not_wrap_or_read_unwritten_samples() {
        for (w, h) in [(1, 1), (1, 7), (9, 1), (3, 2)] {
            for patch_size in [1, 2, 3, 16, 1024] {
                let opt = Settings {
                    width: Some(14),
                    height: Some(11),
                    workers: 1,
                    patch_size,
                    ..Settings::default()
                };
                let sample = [13, 567, 12355, 41654];
                let src = vec![sample; w * h];
                let (pixels, _) = opt.render(w, h, &[&src], 0, None, &|| false).unwrap();
                assert!(pixels.iter().all(|p| *p == sample));
            }
        }
        let opt = Settings {
            width: Some(30),
            ..Settings::default()
        };
        assert!(opt
            .render(24, 12, &[&panorama(0)], 0, None, &|| true)
            .unwrap_err()
            .contains("cancelled"));
    }

    fn whole_clip_context() -> Vec<(usize, Vec<Pixel>)> {
        (0..8).map(|g| (g, panorama(g))).collect()
    }

    fn discover_topology() -> crate::media_pipeline::compute::ComputeTopology {
        crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            true,
        )
    }

    #[test]
    fn long_range_references_anchor_late_frames_to_the_whole_clip() {
        let opt = Settings {
            width: Some(40),
            workers: 2,
            search_radius: 6,
            patch_size: 6,
            ..Settings::default()
        };
        let frames = whole_clip_context();
        let context: Vec<(usize, &[Pixel])> =
            frames.iter().map(|(g, f)| (*g, f.as_slice())).collect();
        let old = vec![[65535; 4]; 40 * 12];
        let topology = discover_topology();
        let (pixels, stats) = opt
            .render_with_context(24, 12, &context, 7, Some(&old), &topology, &|| false)
            .unwrap();
        // Stride 4 selects frames 2 and 6; frame 2 sits five frames from the
        // centre, beyond the local window of two, and stays a reference.
        assert!(stats.long_range_references >= 1);
        assert!(stats.long_range_error_samples > 0);
        assert!(stats.long_range_error_sum >= 0.0);
        let (again, _) = opt
            .render_with_context(24, 12, &context, 7, Some(&old), &topology, &|| false)
            .unwrap();
        assert_eq!(pixels, again);
        let off = Settings {
            long_range: false,
            ..opt
        };
        let (_, stats) = off
            .render_with_context(24, 12, &context, 7, Some(&old), &topology, &|| false)
            .unwrap();
        assert_eq!(stats.long_range_references, 0);
    }

    #[test]
    fn coarse_to_fine_matches_the_direct_fit_below_the_block_gate() {
        let mut opt = Settings {
            width: Some(16),
            workers: 1,
            patch_size: 4,
            coarse_to_fine: false,
            ..Settings::default()
        };
        let src = vec![[1000u16, 2000, 3000, 65535]; 6 * 6];
        let direct = opt.render(6, 6, &[&src], 0, None, &|| false).unwrap().0;
        opt.coarse_to_fine = true;
        let coarse = opt.render(6, 6, &[&src], 0, None, &|| false).unwrap().0;
        assert_eq!(direct, coarse);
    }

    #[test]
    fn coarse_to_fine_preserves_a_smooth_field_across_large_margins() {
        let width = 16;
        let height = 12;
        let field = |x: f64, y: f64| {
            let nx = 2.0 * x / (width - 1) as f64 - 1.0;
            let ny = 2.0 * y / (height - 1) as f64 - 1.0;
            [
                (30_000.0 + 7_000.0 * nx + 2_500.0 * nx * nx + 5_000.0 * ny
                    - 1_200.0 * nx * ny + 1_600.0 * ny * ny)
                    .round() as u16,
                (28_000.0 - 4_000.0 * nx + 1_300.0 * nx * nx - 6_000.0 * ny
                    + 800.0 * nx * ny + 1_100.0 * ny * ny)
                    .round() as u16,
                (25_000.0 + 2_000.0 * nx - 1_000.0 * nx * nx + 3_500.0 * ny
                    + 1_500.0 * nx * ny - 900.0 * ny * ny)
                    .round() as u16,
                65_535,
            ]
        };
        let source = (0..width * height)
            .map(|index| field((index % width) as f64, (index / width) as f64))
            .collect::<Vec<_>>();
        let settings = Settings {
            width: Some(56),
            height: Some(40),
            workers: 1,
            patch_size: 4,
            candidates: 24,
            blend: 1.0,
            feather: usize::MAX,
            coarse_to_fine: true,
            ..Settings::default()
        };
        let layout = settings.canvas(width, height).unwrap();
        let (output, metrics) = settings
            .render(width, height, &[&source], 0, None, &|| false)
            .unwrap();
        assert!(metrics.global_guidance_confidence > 0.74);
        for y in 0..layout.height {
            for x in 0..layout.width {
                let expected = field(
                    (x as isize - layout.left as isize) as f64,
                    (y as isize - layout.top as isize) as f64,
                );
                let actual = output[y * layout.width + x];
                for channel in 0..3 {
                    assert!(
                        actual[channel].abs_diff(expected[channel]) <= 8,
                        "channel {channel} at {x},{y}: {} != {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn accelerator_receipts_report_the_dispatch_truthfully() {
        let frames = whole_clip_context();
        let context: Vec<(usize, &[Pixel])> =
            frames.iter().map(|(g, f)| (*g, f.as_slice())).collect();
        let old = vec![[65535; 4]; 40 * 12];
        let topology = discover_topology();
        let mut opt = Settings {
            width: Some(40),
            workers: 1,
            search_radius: 4,
            patch_size: 6,
            accelerator: AcceleratorMode::Cpu,
            ..Settings::default()
        };
        let (cpu, stats) = opt
            .render_with_context(24, 12, &context, 1, Some(&old), &topology, &|| false)
            .unwrap();
        assert_eq!(stats.accelerator.requested, "cpu");
        assert_eq!(stats.accelerator.backend, "cpu");
        assert!(!stats.accelerator.dispatch_used);
        assert!(!stats.accelerator.fallback);
        assert!(stats.accelerator.reason.contains("deterministic CPU path"));
        opt.accelerator = AcceleratorMode::Simd;
        let (simd, stats) = opt
            .render_with_context(24, 12, &context, 1, Some(&old), &topology, &|| false)
            .unwrap();
        assert_eq!(cpu, simd);
        assert_eq!(stats.accelerator.backend, "simd");
        let (_, stats) = opt
            .render_with_context(24, 12, &context, 1, None, &topology, &|| false)
            .unwrap();
        assert!(stats.accelerator
            .reason
            .contains("no history canvas to dispatch"));
        opt.accelerator = AcceleratorMode::Auto;
        let (_, stats) = opt
            .render_with_context(24, 12, &context, 1, Some(&old), &topology, &|| false)
            .unwrap();
        assert_eq!(stats.accelerator.requested, "auto");
        if stats.accelerator.dispatch_used {
            assert!(stats.accelerator.device_id.contains(':'));
            assert!(matches!(stats.accelerator.backend.as_str(), "gpu" | "npu"));
            assert!(!stats.accelerator.fallback);
            assert!(!stats.accelerator.reason.is_empty());
        } else {
            assert!(stats.accelerator.fallback);
            assert!(!stats.accelerator.reason.is_empty());
        }
    }
}
